"""Open-loop trace replay against an in-process vLLM >= 0.34 engine (split capture grids).

Requests arrive at (scaled) trace timestamps with the trace's prompt/output lengths.
--dsizes / --psizes give the decode (request-count) and prefill (token-count) capture
lists: "default" (vLLM's own resolution), "none" (no graphs of that family) or a
comma-separated list. --eager 1 disables graphs entirely.
Per engine step: scheduled requests/tokens and summed context (scheduler hook), and the
GPU forward time, padded size and FULL-graph flag (CUDA events via StepTimingCollector).
Per request: TTFT, TPOT, latency.
"""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# Used for TWO pipeline steps (runs on a GPU with vLLM installed):
#   * PROFILE: replay a short piece of real traffic with vLLM's default lists and log
#     every step's size -> evaluate2.step_hist() turns this log into the histogram p(n)
#   * DEPLOY / EVALUATE: replay HELD-OUT traffic with a chosen capture set
#     (--dsizes, --psizes from make_sets2.py) and measure the results
# "Open loop" = requests arrive at the times in the trace, no matter how busy the server is
# (like real users). Traces: Azure LLM inference trace and BurstGPT (CSV files).
# Results per run: throughput, TTFT (wait for first token), TPOT (time per output
# token), total GPU busy time, start-up time, plus the full per-step log.
# =============================================================================
import argparse, csv, json, os, random, time
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


# Reads a traffic trace: for each request its arrival time, prompt length and answer length.
# Takes `nreq` requests starting at `offset` (different offsets = profiling vs held-out test),
# and rescales arrival times so requests come in at `rate` requests per second on average.
def load_trace(path, kind, nreq, rate, max_in, max_out, offset=0):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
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
            # cap very long prompts/answers to the server's limits
            rows.append((ts, min(pin, max_in), min(pout, max_out)))
    rows = rows[offset: offset + nreq]
    if kind == "azure":
        from datetime import datetime

        # Azure timestamps are text dates -> convert to seconds
        def p(t):
            t = t.split("+")[0].rstrip("Z")
            if "." in t:
                head, frac = t.split(".")
                t = head + "." + frac[:6]
            return datetime.fromisoformat(t).timestamp()
        ts = np.array([p(x[0]) for x in rows])
    else:
        ts = np.array([x[0] for x in rows], dtype=float)
    # start at time 0 and stretch/squeeze so the average rate equals `rate`
    ts = ts - ts.min()
    ts = ts * (len(rows) / rate) / max(ts.max(), 1e-6)
    return [(float(t), a, b) for t, (_, a, b) in zip(ts, rows)]


# Finds vLLM's internal model runner (same helper as in profile_sweep2.py)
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


# "default" -> let vLLM choose; "none" -> no graphs; "4,6,14" -> that exact list
def parse_sizes(spec):
    if spec == "default":
        return None
    if spec == "none":
        return []
    return sorted({int(x) for x in spec.split(",") if x})


def main():
    # ---- command-line options ---------------------------------------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--kind", default="azure")
    ap.add_argument("--nreq", type=int, default=600)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--max-in", type=int, default=2048)
    ap.add_argument("--max-out", type=int, default=512)
    ap.add_argument("--dsizes", default="default")
    ap.add_argument("--psizes", default="default")
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-batched", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--async-sched", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--kv-bytes", type=int, default=0)   # fixed KV budget (controls the activation-profiler confound)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # ---- DEPLOY: tell vLLM which sizes to record as CUDA graphs -----------------
    # (these two settings are all GraphPick needs; no change to vLLM's code)
    comp = {}
    if a.eager:
        comp["cudagraph_mode"] = "NONE"
    else:
        ds, ps = parse_sizes(a.dsizes), parse_sizes(a.psizes)
        if ds is not None:
            comp["decode_cudagraph_capture_request_sizes"] = ds
        if ps is not None:
            comp["prefill_cudagraph_capture_token_sizes"] = ps
    # start the engine and time its start-up (includes graph capture)
    t0 = time.time()
    llm = LLM(model=a.model, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_batched,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              enable_prefix_caching=False, async_scheduling=bool(a.async_sched),
              compilation_config=comp, seed=a.seed, generation_config="vllm",
              **({"num_gpu_blocks_override": a.blocks} if a.blocks else {}),
              **({"kv_cache_memory_bytes": a.kv_bytes} if a.kv_bytes else {}))
    init_s = time.time() - t0
    eng = llm.llm_engine
    core = eng.engine_core.engine_core
    cc = core.vllm_config.compilation_config
    cache = core.vllm_config.cache_config

    # ---- hook 1: log every step's size (this log becomes the histogram p(n)) ----
    sched_log = []
    orig_sched = core.scheduler.schedule

    def sched(*args, **kwargs):
        so = orig_sched(*args, **kwargs)
        if so.total_num_scheduled_tokens > 0:
            reqs = core.scheduler.requests
            ctx = sum(reqs[r].num_computed_tokens for r in so.num_scheduled_tokens if r in reqs)
            # (time, number of requests, number of tokens, context)
            sched_log.append((time.perf_counter(), len(so.num_scheduled_tokens),
                              so.total_num_scheduled_tokens, ctx))
        return so
    core.scheduler.schedule = sched

    # ---- hook 2: GPU time of every step with CUDA events (as in profile_sweep2.py)
    fwd, state = [], {}
    mr = find_runner(core)
    st = mr.step_timing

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
        fend()                    # forward fully enqueued; 0.34 no longer calls forward_end
        return orig_sample(*args, **kwargs)
    mr.sample_tokens = sample_tokens

    # ---- load the traffic; prompts are random tokens of the trace's lengths -----
    trace = load_trace(a.trace, a.kind, a.nreq, a.rate, a.max_in, a.max_out, a.offset)
    rng = random.Random(a.seed)
    prompts = [[rng.randrange(1000, 20000) for _ in range(pin)] for _, pin, _ in trace]

    for i in range(4):          # warm-up, not measured
        eng.add_request(f"w{i}", TokensPrompt(prompt_token_ids=prompts[i][:64]),
                        SamplingParams(max_tokens=8, ignore_eos=True, temperature=0.0))
    while eng.has_unfinished_requests():
        eng.step()
    torch.cuda.synchronize()
    sched_log.clear(); fwd.clear()

    # ---- the replay loop ----------------------------------------------------------
    # arrive/first/done = per-request timestamps; ntok = tokens generated
    arrive, first, done, ntok = {}, {}, {}, {}
    nxt, npreempt = 0, 0
    T0 = time.perf_counter()
    while nxt < len(trace) or eng.has_unfinished_requests():
        now = time.perf_counter() - T0
        # submit every request whose arrival time has come
        while nxt < len(trace) and trace[nxt][0] <= now:
            t, pin, pout = trace[nxt]
            rid = f"r{nxt}"
            eng.add_request(rid, TokensPrompt(prompt_token_ids=prompts[nxt]),
                            SamplingParams(max_tokens=pout, ignore_eos=True, temperature=0.0))
            arrive[rid] = T0 + t
            nxt += 1
        # server idle: wait briefly for the next arrival
        if not eng.has_unfinished_requests():
            time.sleep(max(0.0, min(0.01, trace[nxt][0] - now)))
            continue
        # run one engine step (one batch)
        outs = eng.step()
        tnow = time.perf_counter()
        for o in outs:
            n = len(o.outputs[0].token_ids) if o.outputs else 0
            # first token produced -> record time to first token
            if n > 0 and o.request_id not in first:
                first[o.request_id] = tnow
            if o.finished:
                done[o.request_id] = tnow
                ntok[o.request_id] = n
    T1 = time.perf_counter()
    torch.cuda.synchronize()
    # per-step GPU times: (tokens, padded size, requests, full-graph flag, GPU ms)
    steps = [(nt, npad, nr, full, e0.elapsed_time(e1)) for nt, npad, nr, full, e0, e1 in fwd if e1 is not None]

    # ---- per-request metrics ------------------------------------------------------
    # latency = finish - arrival; TTFT = first token - arrival;
    # TPOT = average time between later tokens
    lat, ttft, tpot = [], [], []
    for rid, t in done.items():
        lat.append(t - arrive[rid]); ttft.append(first[rid] - arrive[rid])
        if ntok[rid] > 1:
            tpot.append((t - first[rid]) / (ntok[rid] - 1))
    tot_out = sum(ntok.values())
    try:
        npreempt = int(getattr(core.scheduler, "num_preemptions", 0) or 0)
    except Exception:
        npreempt = -1
    # ---- save the results (throughput = output tokens per second) ----------------
    res = dict(model=a.model, trace=a.trace, rate=a.rate, nreq=len(trace), offset=a.offset, seed=a.seed,
               dsizes=list(cc.decode_cudagraph_capture_request_sizes or []),
               psizes=list(cc.prefill_cudagraph_capture_token_sizes or []),
               eager=a.eager, init_s=init_s, num_gpu_blocks=cache.num_gpu_blocks, block_size=cache.block_size,
               makespan=T1 - T0, out_tokens=tot_out, throughput=tot_out / (T1 - T0),
               mean_lat=float(np.mean(lat)), p50_lat=float(np.median(lat)), p99_lat=float(np.percentile(lat, 99)),
               mean_ttft=float(np.mean(ttft)), p50_ttft=float(np.median(ttft)), p99_ttft=float(np.percentile(ttft, 99)),
               mean_tpot=float(np.mean(tpot)), p50_tpot=float(np.median(tpot)), p99_tpot=float(np.percentile(tpot, 99)),
               gpu_busy_ms=float(sum(s[4] for s in steps)), nsteps=len(sched_log), npreempt=npreempt,
               sched=[(round(t - T0, 5), r, k, c) for t, r, k, c in sched_log], steps=steps)
    json.dump(res, open(a.out, "w"))
    print("RESULT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                                if k not in ("sched", "steps", "dsizes", "psizes")}))


if __name__ == "__main__":
    main()
