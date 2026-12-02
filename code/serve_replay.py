# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Replays real traffic on vLLM; the vLLM 0.34 version is serve_replay2.py.
"""Open-loop trace replay against an in-process vLLM engine.

Requests arrive at (scaled) trace timestamps with the trace's prompt/output
lengths.  Per engine step we log tokens scheduled, requests, padded graph size,
GPU forward time and wall time; per request we log TTFT / TPOT / latency.
"""
import argparse, csv, json, os, random, time
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def load_trace(path, kind, nreq, rate, max_in, max_out, seed, offset=0):
    rows = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            if kind == "azure":
                ts = row["TIMESTAMP"]
                pin, pout = int(row["ContextTokens"]), int(row["GeneratedTokens"])
            else:  # burstgpt
                if row.get("Log Type", "Conversation log") != "Conversation log":
                    continue
                ts = float(row["Timestamp"])
                pin, pout = int(row["Request tokens"]), int(row["Response tokens"])
            if pout <= 0 or pin <= 0:
                continue
            rows.append((ts, min(pin, max_in), min(pout, max_out)))
    rows = rows[offset: offset + nreq]
    # inter-arrival pattern from the trace, rescaled to the target mean rate
    if kind == "azure":
        from datetime import datetime
        def p(t):
            t = t.split("+")[0].rstrip("Z")
            if "." in t:
                head, frac = t.split(".")
                t = head + "." + frac[:6]
            return datetime.fromisoformat(t).timestamp()
        ts = np.array([p(x[0]) for x in rows])
    else:
        ts = np.array([x[0] for x in rows], dtype=float)
    ts = ts - ts.min()
    span = max(ts.max(), 1e-6)
    ts = ts * (len(rows) / rate) / span
    return [(float(t), a, b) for t, (_, a, b) in zip(ts, rows)]


def find_runner(core):
    ex = core.model_executor
    for path in ("driver_worker.worker.model_runner", "driver_worker.model_runner", "worker.model_runner"):
        o = ex
        try:
            for a in path.split("."):
                o = getattr(o, a)
            return o
        except AttributeError:
            continue
    raise RuntimeError("model runner not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--kind", default="azure")
    ap.add_argument("--nreq", type=int, default=800)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--max-in", type=int, default=2048)
    ap.add_argument("--max-out", type=int, default=512)
    ap.add_argument("--sizes", default="default")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-batched", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--async-sched", type=int, default=1)
    ap.add_argument("--timing", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=0)   # pin KV-cache size across runs
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    comp = {}
    if a.sizes == "eager":
        comp["cudagraph_mode"] = "NONE"
    elif a.sizes != "default":
        comp["cudagraph_capture_sizes"] = sorted({int(x) for x in a.sizes.split(",")})
    t0 = time.time()
    llm = LLM(model=a.model, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_batched,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              enable_prefix_caching=False, async_scheduling=bool(a.async_sched),
              compilation_config=comp, seed=0, generation_config="vllm",
              **({"num_gpu_blocks_override": a.blocks} if a.blocks else {}))
    init_s = time.time() - t0
    eng = llm.llm_engine
    core = eng.engine_core.engine_core
    cc = core.vllm_config.compilation_config
    captured = list(cc.cudagraph_capture_sizes or [])

    sched_log = []
    orig_sched = core.scheduler.schedule

    def sched(*args, **kwargs):
        so = orig_sched(*args, **kwargs)
        if so.total_num_scheduled_tokens > 0:
            sched_log.append((time.perf_counter(), len(so.num_scheduled_tokens), so.total_num_scheduled_tokens))
        return so
    core.scheduler.schedule = sched

    fwd = []
    if a.timing:
        mr = find_runner(core)
        st = mr.step_timing
        state = {}

        def record_batch(input_batch, full_cudagraph):
            state["b"] = (input_batch.num_tokens, input_batch.num_tokens_after_padding,
                          input_batch.num_reqs, int(bool(full_cudagraph)))

        def fstart():
            ev = torch.cuda.Event(enable_timing=True); ev.record()
            fwd.append([*state.get("b", (0, 0, 0, 0)), ev, None])

        def fend():
            if fwd and fwd[-1][5] is None:
                ev = torch.cuda.Event(enable_timing=True); ev.record(); fwd[-1][5] = ev
        st.record_batch, st.forward_start, st.forward_end = record_batch, fstart, fend
        orig_sample = mr.sample_tokens

        def sample_tokens(*args, **kwargs):
            fend()
            return orig_sample(*args, **kwargs)
        mr.sample_tokens = sample_tokens

    trace = load_trace(a.trace, a.kind, a.nreq, a.rate, a.max_in, a.max_out, 0, a.offset)
    rng = random.Random(0)
    prompts = [[rng.randrange(1000, 20000) for _ in range(pin)] for _, pin, _ in trace]

    # warm-up (not measured)
    for i in range(4):
        eng.add_request(f"w{i}", TokensPrompt(prompt_token_ids=prompts[i][:64]),
                        SamplingParams(max_tokens=8, ignore_eos=True, temperature=0.0))
    while eng.has_unfinished_requests():
        eng.step()
    sched_log.clear(); fwd.clear()

    arrive, first, done, ntok = {}, {}, {}, {}
    nxt = 0
    T0 = time.perf_counter()
    while nxt < len(trace) or eng.has_unfinished_requests():
        now = time.perf_counter() - T0
        while nxt < len(trace) and trace[nxt][0] <= now:
            t, pin, pout = trace[nxt]
            rid = f"r{nxt}"
            eng.add_request(rid, TokensPrompt(prompt_token_ids=prompts[nxt]),
                            SamplingParams(max_tokens=pout, ignore_eos=True, temperature=0.0))
            arrive[rid] = T0 + t
            nxt += 1
        if not eng.has_unfinished_requests():
            time.sleep(max(0.0, min(0.01, trace[nxt][0] - now)))
            continue
        outs = eng.step()
        tnow = time.perf_counter()
        for o in outs:
            n = len(o.outputs[0].token_ids) if o.outputs else 0
            if n > 0 and o.request_id not in first:
                first[o.request_id] = tnow
            if o.finished:
                done[o.request_id] = tnow
                ntok[o.request_id] = n
    T1 = time.perf_counter()
    torch.cuda.synchronize()
    steps = []
    for nt, npad, nr, full, e0, e1 in fwd:
        if e1 is not None:
            steps.append((nt, npad, nr, full, e0.elapsed_time(e1)))

    lat, ttft, tpot = [], [], []
    for rid, t in done.items():
        lat.append(t - arrive[rid]); ttft.append(first[rid] - arrive[rid])
        if ntok[rid] > 1:
            tpot.append((t - first[rid]) / (ntok[rid] - 1))
    tot_out = sum(ntok.values())
    res = dict(model=a.model, trace=a.trace, rate=a.rate, nreq=len(trace), sizes=a.sizes,
               captured=captured, ncaptured=len(captured), init_s=init_s,
               num_gpu_blocks=core.vllm_config.cache_config.num_gpu_blocks,
               makespan=T1 - T0, out_tokens=tot_out, throughput=tot_out / (T1 - T0),
               mean_lat=float(np.mean(lat)), p50_lat=float(np.median(lat)), p99_lat=float(np.percentile(lat, 99)),
               mean_ttft=float(np.mean(ttft)), p99_ttft=float(np.percentile(ttft, 99)),
               mean_tpot=float(np.mean(tpot)), p50_tpot=float(np.median(tpot)), p99_tpot=float(np.percentile(tpot, 99)),
               gpu_busy_ms=float(sum(s[4] for s in steps)), nsteps=len(sched_log),
               sched=[(round(t - T0, 5), r, k) for t, r, k in sched_log], steps=steps)
    with open(a.out, "w") as f:
        json.dump(res, f)
    print("RESULT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                                if k not in ("sched", "steps", "captured")}))


if __name__ == "__main__":
    main()
