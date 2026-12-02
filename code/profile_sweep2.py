"""Latency curves on vLLM >= 0.34 (Model Runner V2, split capture grids).

--kind decode : for each batch size b, submit b fresh requests whose prompts have
                L_eff(b) tokens and time `k` uniform-decode steps. With --graphs all every
                request count 1..N is captured, so the step runs the FULL decode graph of
                exactly b requests. L_eff(b) = min(ctx, 0.85 * KV tokens / b - k - 1): at
                large b the context is capped by KV capacity, as in real serving.
--kind prefill: for each token count t, `k` requests with a t-token prompt and one output
                token, so each step is a pure prefill of t tokens (token-keyed graph).
--graphs all|none: capture every size of the swept family, or run without graphs
                (still torch.compiled; this is what vLLM runs above its largest graph).
Per step we record GPU forward time with CUDA events (vLLM's StepTimingCollector hooks).
"""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# This is the "MEASURE" step of the pipeline (MEASURE -> Profile -> Optimise -> Deploy).
# Runs ON A GPU with vLLM installed (we used AWS L4 and T4 machines).
# For every batch size b it makes vLLM run steps of exactly that size and times them.
# Run with different settings it produces the cost curves the algorithm needs:
#   --graphs all              -> c(n): every size has its own graph ("exact" curve)
#   --capture <largest size>  -> h_n(s_max): every batch padded to one big graph ("pad")
#   --graphs none             -> e(n): no graphs at all ("eager")
# Output: res/<gpu>_<model>_<kind>_<variant>.json, read by evaluate2.load_curve().
# Timing uses CUDA EVENTS: markers recorded on the GPU before and after the model's
# forward pass; the time between them is the GPU time of the step.
# =============================================================================
import argparse, json, os, random, time
# run vLLM in this same process (so we can hook into its internals) and use a simple sampler
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


# Finds vLLM's internal "model runner" object (the part that runs the model on the GPU),
# trying the attribute paths used by different vLLM versions.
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
    # ---- command-line options ---------------------------------------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="decode")
    ap.add_argument("--graphs", default="all")          # all | none
    ap.add_argument("--n", type=int, default=256)       # sweep 1..n
    ap.add_argument("--stride", default="")             # e.g. "64:1,256:4" -> all to 64, then every 4th
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--ctx", type=int, default=4)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-batched", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--capture", default="")         # capture list (default: the swept sizes)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # ---- which batch sizes to measure (all of 1..n, or a thinned-out list) -----
    sizes = list(range(1, a.n + 1))
    if a.stride:
        keep, lo = [], 0
        for part in a.stride.split(","):
            hi, st = (int(x) for x in part.split(":"))
            keep += [s for s in sizes if lo < s <= hi and (s - lo) % st == 0]
            lo = hi
        sizes = sorted(set(keep + [1, a.n]))
    # ---- which sizes vLLM should record as CUDA graphs --------------------------
    cap = sizes if not a.capture else sorted({int(x) for x in a.capture.split(",")})
    comp = {}
    if a.graphs == "none":
        # no CUDA graphs at all
        comp["cudagraph_mode"] = "NONE"
    elif a.kind == "decode":
        # measuring decode: record the decode list, keep the prefill list minimal
        comp["decode_cudagraph_capture_request_sizes"] = cap
        comp["prefill_cudagraph_capture_token_sizes"] = [1]
    else:
        # measuring prefill: the other way round
        comp["decode_cudagraph_capture_request_sizes"] = [1]
        comp["prefill_cudagraph_capture_token_sizes"] = cap
    # ---- start the vLLM engine (this is where graphs are captured) --------------
    t0 = time.time()
    llm = LLM(model=a.model, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_batched,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              enable_prefix_caching=False, async_scheduling=False, compilation_config=comp,
              seed=0, generation_config="vllm",
              **({"num_gpu_blocks_override": a.blocks} if a.blocks else {}))
    # engine start-up time (includes capturing the graphs)
    init_s = time.time() - t0
    eng = llm.llm_engine
    core = eng.engine_core.engine_core
    cc = core.vllm_config.compilation_config
    cache = core.vllm_config.cache_config
    # how many tokens fit in the KV cache (GPU memory for requests' history)
    kv_tokens = cache.num_gpu_blocks * cache.block_size

    # ---- hook 1: wrap the scheduler to record what each step contains -----------
    rec = {"last": None}
    orig_sched = core.scheduler.schedule

    def sched(*args, **kwargs):
        so = orig_sched(*args, **kwargs)
        reqs = core.scheduler.requests
        # total context (tokens already processed) of the requests in this step
        ctx = sum(reqs[r].num_computed_tokens for r in so.num_scheduled_tokens if r in reqs)
        # (number of requests, number of tokens, context) of the step about to run
        rec["last"] = (len(so.num_scheduled_tokens), so.total_num_scheduled_tokens, ctx)
        return so
    core.scheduler.schedule = sched

    # ---- hook 2: time the model's forward pass on the GPU with CUDA events -----
    mr = find_runner(core)
    st = mr.step_timing
    fwd, state = [], {}

    # vLLM tells us the batch it is about to run (real size, padded size, full graph or not)
    def record_batch(input_batch, full_cudagraph):
        state["b"] = (input_batch.num_tokens, input_batch.num_tokens_after_padding,
                      input_batch.num_reqs, int(bool(full_cudagraph)))

    # start marker on the GPU
    def fstart():
        ev = torch.cuda.Event(enable_timing=True); ev.record()
        fwd.append([*state.get("b", (0, 0, 0, 0)), ev, None])

    # end marker on the GPU
    def fend():
        if fwd and fwd[-1][5] is None:
            ev = torch.cuda.Event(enable_timing=True); ev.record(); fwd[-1][5] = ev
    st.record_batch, st.forward_start, st.forward_end = record_batch, fstart, fend
    orig_sample = mr.sample_tokens

    def sample_tokens(*args, **kwargs):
        fend()                    # forward fully enqueued; 0.34 no longer calls forward_end
        return orig_sample(*args, **kwargs)
    mr.sample_tokens = sample_tokens

    # ---- the sweep: for every size b (largest first), run steps of exactly size b
    rows, rng = [], random.Random(0)
    for rep in range(a.reps):
        for b in sorted(sizes, reverse=True):
            if a.kind == "decode":
                # Requests prefilled early start decoding in mixed steps while the rest
                # prefill; give every request enough output tokens that all b of them
                # then decode together for k uniform steps.
                # L = prompt length per request (smaller for big b so all b fit in memory)
                L = max(1, min(a.ctx, int(0.85 * kv_tokens / b) - a.k - 2))
                while True:
                    mt = -(-b * L // a.max_batched) + a.k + 2
                    if b * (L + mt) <= 0.9 * kv_tokens or L == 1:
                        break
                    L = max(1, int(L * 0.9))
                # submit b requests with random token prompts
                for i in range(b):
                    toks = [rng.randrange(1000, 20000) for _ in range(L)]
                    eng.add_request(f"r{rep}-{b}-{i}", TokensPrompt(prompt_token_ids=toks),
                                    SamplingParams(max_tokens=mt, ignore_eos=True, temperature=0.0))
            else:
                L = b
            # prefill mode: k prompts of b tokens, sent one at a time
            pending = list(range(a.k)) if a.kind != "decode" else []
            hits = 0
            while pending or eng.has_unfinished_requests():
                if pending and not eng.has_unfinished_requests():
                    # one prefill at a time, so every step is a pure prefill of b tokens
                    i = pending.pop(0)
                    toks = [rng.randrange(1000, 20000) for _ in range(b)]
                    eng.add_request(f"r{rep}-{b}-{i}", TokensPrompt(prompt_token_ids=toks),
                                    SamplingParams(max_tokens=1, ignore_eos=True, temperature=0.0))
                rec["last"] = None
                ts = time.perf_counter()
                # run ONE engine step
                eng.step()
                dt = time.perf_counter() - ts
                if rec["last"] is not None and fwd and fwd[-1][5] is not None:
                    # wait for the GPU, then read the time between the two CUDA events
                    torch.cuda.synchronize()
                    nt, npad, nr, full, e0, e1 = fwd[-1]
                    nreq, ntok, ctx = rec["last"]
                    # one row per step (column names are saved in "cols" below)
                    rows.append((rep, nreq, ntok, dt * 1e3, e0.elapsed_time(e1), npad, full, ctx, L, b))
                    if a.kind == "decode" and nreq == b and ntok == b:
                        hits += 1
                        if hits >= a.k:      # enough uniform steps at batch b: drop the rest
                            eng.abort_request([f"r{rep}-{b}-{i}" for i in range(b)])
                            while eng.has_unfinished_requests():
                                eng.step()
                            fwd.clear()
                            break
                fwd.clear()

    # ---- save everything ------------------------------------------------------------
    out = dict(model=a.model, kind=a.kind, graphs=a.graphs, ctx=a.ctx, sizes=sizes, init_s=init_s,
               decode_sizes=list(cc.decode_cudagraph_capture_request_sizes or []),
               prefill_sizes=list(cc.prefill_cudagraph_capture_token_sizes or []),
               num_gpu_blocks=cache.num_gpu_blocks, block_size=cache.block_size,
               cudagraph_mode=str(cc.cudagraph_mode),
               cols=["rep", "nreq", "ntok", "wall_ms", "fwd_ms", "npad", "full", "ctx_sum", "L", "round_b"], k=a.k, rows=rows)
    json.dump(out, open(a.out, "w"))
    print("WROTE", a.out, len(rows), "steps; init", round(init_s, 1), "s; kv_tokens", kv_tokens,
          "; mode", out["cudagraph_mode"])


if __name__ == "__main__":
    main()
