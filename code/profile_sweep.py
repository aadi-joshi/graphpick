# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Measures step time per batch size; the vLLM 0.34 version is profile_sweep2.py.
"""Measure per-step latency of vLLM as a function of decode batch size.

N requests are prefilled together and given staggered output lengths, so the
running batch shrinks by one every `k` steps; one run therefore visits every
batch size N, N-1, ..., 1. Each engine step is timed (async scheduling off).
"""
import argparse, json, os, time, random
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def parse_sizes(spec, n):
    if spec in ("default", "eager", "none"):
        return None
    if spec.startswith("all:"):
        return list(range(1, int(spec[4:]) + 1))
    return sorted({int(x) for x in spec.split(",")})


def find_runner(core):
    ex = core.model_executor
    for path in ("driver_worker.worker.model_runner", "driver_worker.model_runner",
                 "worker.model_runner"):
        o = ex
        try:
            for a in path.split("."):
                o = getattr(o, a)
            return o
        except AttributeError:
            continue
    raise RuntimeError("model runner not found: " + str(dir(ex)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", default="default")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--mode", default="")
    ap.add_argument("--kind", default="decode")      # decode | prefill
    ap.add_argument("--visit", default="")
    ap.add_argument("--max-batched", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sizes = parse_sizes(a.sizes, a.n)
    comp = {}
    kw = {}
    if a.sizes in ("eager", "none"):
        comp["cudagraph_mode"] = "NONE"
    elif sizes is not None:
        comp["cudagraph_capture_sizes"] = sizes
    if a.mode:
        comp["cudagraph_mode"] = a.mode
    t0 = time.time()
    llm = LLM(model=a.model, max_num_seqs=a.n, max_num_batched_tokens=(a.max_batched or max(8192, a.n * a.prompt_len)),
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              enable_prefix_caching=False, async_scheduling=False,
              compilation_config=comp, seed=0, generation_config="vllm", **kw)
    init_s = time.time() - t0
    eng = llm.llm_engine
    core = eng.engine_core.engine_core
    cc = core.vllm_config.compilation_config
    captured = list(cc.cudagraph_capture_sizes or [])

    rec = {"last": None}
    orig_sched = core.scheduler.schedule

    def sched(*args, **kwargs):
        so = orig_sched(*args, **kwargs)
        rec["last"] = (len(so.num_scheduled_tokens), so.total_num_scheduled_tokens)
        return so
    core.scheduler.schedule = sched

    mr = find_runner(core)
    st = mr.step_timing
    fwd = []                      # [num_tokens, padded, num_reqs, full_cg, ev0, ev1]
    state = {}

    def record_batch(input_batch, full_cudagraph):
        state["b"] = (input_batch.num_tokens, input_batch.num_tokens_after_padding,
                      input_batch.num_reqs, bool(full_cudagraph))

    def fstart():
        ev = torch.cuda.Event(enable_timing=True); ev.record()
        fwd.append([*state.get("b", (0, 0, 0, False)), ev, None])

    def fend():
        if fwd and fwd[-1][5] is None:
            ev = torch.cuda.Event(enable_timing=True); ev.record(); fwd[-1][5] = ev
    st.record_batch, st.forward_start, st.forward_end = record_batch, fstart, fend
    orig_sample = mr.sample_tokens

    def sample_tokens(*args, **kwargs):
        fend()                    # forward is fully enqueued before sampling
        return orig_sample(*args, **kwargs)
    mr.sample_tokens = sample_tokens

    rows = []
    dbg = {}
    rng = random.Random(0)
    sizes_to_visit = list(range(a.n, 0, -1)) if not a.visit else [int(x) for x in a.visit.split(",")]
    for rep in range(a.reps):
        for b in sizes_to_visit:
            if a.kind == "decode":
                # b fresh requests, tiny prompts: decode steps at batch b, context <= ~12
                for i in range(b):
                    toks = [rng.randrange(1000, 20000) for _ in range(a.prompt_len)]
                    sp = SamplingParams(max_tokens=a.k + 1, ignore_eos=True, temperature=0.0)
                    eng.add_request(f"r{rep}-{b}-{i}", TokensPrompt(prompt_token_ids=toks), sp)
            else:
                # one request whose prefill is exactly b tokens (mixed/piecewise path)
                for i in range(a.k):
                    toks = [rng.randrange(1000, 20000) for _ in range(b)]
                    sp = SamplingParams(max_tokens=1, ignore_eos=True, temperature=0.0)
                    eng.add_request(f"r{rep}-{b}-{i}", TokensPrompt(prompt_token_ids=toks), sp)
            while eng.has_unfinished_requests():
                rec["last"] = None
                ts = time.perf_counter()
                eng.step()
                dt = time.perf_counter() - ts
                if rec["last"] is not None and fwd and fwd[-1][5] is not None:
                    torch.cuda.synchronize()
                    nt, npad, nr, full, e0, e1 = fwd[-1]
                    rows.append((rep, rec["last"][0], rec["last"][1], dt, e0.elapsed_time(e1), npad, int(full)))
                fwd.clear()

    kv_blocks = getattr(core.scheduler.kv_cache_manager, "block_pool", None)
    out = dict(model=a.model, sizes_spec=a.sizes, captured=captured, init_s=init_s,
               num_gpu_blocks=core.vllm_config.cache_config.num_gpu_blocks,
               cudagraph_mode=str(cc.cudagraph_mode), rows=rows)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("WROTE", a.out, len(rows), "steps; init", round(init_s, 1), "s; blocks",
          out["num_gpu_blocks"], "; ncaptured", len(captured))


if __name__ == "__main__":
    main()
