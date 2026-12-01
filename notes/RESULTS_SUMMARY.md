# GraphPick: results summary

Paper: `paper/main.pdf` (IEEE journal format). Earlier Elsevier draft: `paper/archive_elsarticle/`.
Course mapping: `notes/daa_syllabus_mapping.md`. Literature review: `notes/literature_review.md`
(plus the December 2026 update below).

## What changed in session 2 (December 2026)

1. **Literature brought up to date.** vLLM 0.34.0 (16 Nov 2026) split the capture list into decode (request
   count) and prefill (token count) lists; issue #62556 is still open; PR #70195 hand-trims graphs (+56% KV);
   SGLang lists bucket tuning as future work; Cairn (arXiv 2611.16180) shows capture stays on the cold-start
   critical path. Closest prior work: Jang et al. (arXiv 2609.34663, exhaustive simulator search over ~2,077
   NPU configurations) and SpeechNet (heuristic graph pool). Nobody selects capture sets optimally.
2. **Theory corrected and extended** (paper Sec. IV, all machine-checked):
   - The old draft's claim "OPT(K) is always convex" was false: a 6-shape counterexample with the engines'
     eager tail. Convexity holds with a fixed ceiling or best-fit dispatch (exchange/uncrossing proof).
   - New: split-grid (multi-family) allocation. Greedy is optimal across families when frontiers are convex
     (but not within a family; strict 4-shape counterexample), exact min-plus DP otherwise.
   - New: memory-budgeted CSS is NP-hard even with monotone costs and memory; pseudo-poly DP; FPTAS.
3. **A padded step is not a full step** (paper Sec. V-A, Fig. 2). The full-graph model (padded step = full
   graph) overstates padding by up to 21x at long context; padded prefill rows can cost more than a real
   step. A separable model from two sweeps predicts held-out padded costs within ~0.1 ms.
4. **New end-to-end study on vLLM 0.34** (L4 and T4, Qwen3 0.6B/4B/8B, 3 traces, 3 repetitions, 95% CIs).

## Main results (vLLM 0.34)

| Config | Finding |
|---|---|
| L4-A, 0.6B, heavy load | All sets incl. no graphs within noise; GraphPick-12 -0.05% +- 1.7 GPU time |
| L4-B, 0.6B, light load | No graphs costs only +1.4% GPU; GraphPick-12 +0.27% +- 0.12; priced (18 graphs) indistinguishable |
| L4-C, 4B, prefill-heavy | GraphPick raises the token-keyed ceiling to 2048 (98% of steps are 2048-token chunks): -0.2..-0.5% GPU, -2..-3% TTFT (within noise) |
| **L4-M, 8B, KV-bound** | **GraphPick-priced (7 graphs) frees 18% KV: +7.9% +- 0.2 throughput, -13.4% +- 1.0 mean TTFT, -11% P99 TTFT** |
| T4-A, 0.6B | GraphPick sets within +0.07% on graph-eligible GPU time |
| T4-B, 0.6B, near saturation | GPU time unchanged, but **+34% mean TTFT** for GraphPick (and for no graphs): ~1% slower decode amplified by queueing; uniform-12 got -21%. Model cannot capture batching feedback (reported as a limitation) |

- Start-up (L4, vLLM sizes KV, warm compile cache, median of 3): engine initialisation 36-45% shorter
  (0.6B 8.4 -> 5.4 s, 4B 12.7 -> 7.2 s, 8B 22.1 -> 12.2 s), time to ready 11-26% shorter, graph memory
  4.2-7.6x smaller for 0.6B/8B (1.4x for 4B, which keeps its 2048-token graphs).
- Cost-model validation (25 comparisons): separable model mean error 0.64 points (median 0.34), full-graph
  model 13.8 (median 8.5).
- Lifetime rule (priced variant): 3-8 graphs for a 1-minute instance, 6-37 for 1 hour, 21-55 for 1 day;
  vLLM always captures 86.
- **Honest headline:** on vLLM 0.34 (async scheduling + torch.compile), graphs change end-to-end speed by only
  a few percent on these GPUs, so the default's 86 graphs are mostly a memory and start-up cost. GraphPick's
  7-24-graph sets keep GPU time and throughput and turn the freed memory into throughput where KV is binding.
- vLLM 0.32 study (earlier session): naive sets lost up to 19.6%; coarse ceiling extension +7.8% TPOT.

- Graph benefit (synchronous, per step): 0.6B decode at batch 1 is 2.2x faster with a graph on the L4,
  2.6x on the T4, ~1.0x from 16 requests on; 8B decode only 1-8%; 8B token-keyed graphs ~0%.
- A piecewise-separable model (padded references at 16/64/256) helps only on L4-A (0.12 -> 0.08 points),
  not elsewhere, so GraphPick keeps the two-sweep separable model.

## Pitfalls found
- Changing the capture list invalidates vLLM's torch.compile cache: the first start with a new list
  recompiles (18.5 s for 0.6B), later starts load from the cache in 0.2 s. With a warm cache, engine
  initialisation is 12.4 s (default) vs 7.0 s (GraphPick-12) vs 3.6 s (no graphs) for 0.6B on the L4.
- vLLM's activation profiler swings ~0.9 GiB between runs of the same config (8B), more than the graph
  memory saved; memory comparisons must fix the activation reserve (`kv_cache_memory_bytes`).
- Pinned-KV runs capture twice; startup numbers come from unpinned runs.
- On the L4 under load, the GPU sits at its 72 W power cap (~1 GHz SM clock).

## Authors
Aadi Joshi, Manav Sharma, Tanvesh Deshmukh and Shilpa M. Katikar, Department of Computer Engineering,
Vishwakarma Institute of Technology, Bibwewadi, Pune (names and e-mails are in `paper/main.tex`).

## Compute
About USD 12–13 of the USD 20 AWS budget used; all instances are terminated.
