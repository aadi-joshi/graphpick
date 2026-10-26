# Progress summary: OptiCap (optimal CUDA-graph capture-set selection)

Session of 2026-10-23, 20:15 to around 03:00 IST. Everything ran on AWS: g5.xlarge (A10G), g6.xlarge (L4) and a
t3.large for analysis and LaTeX. Draft paper: `paper/main.pdf`. Code: `code/` (see `code/README.md`).
Literature review: `notes/literature_review.md`.

## What the paper claims (and what backs it)

1. **Formulation.** Capture-set selection (CSS): choose at most K shapes, or shapes within a memory budget, to
   minimise expected step time under the engine's smallest-fit padding rule, with an eager tail. Covers
   vLLM's FULL (decode) and PIECEWISE (mixed) graphs jointly.
2. **Theory (proved; machine-checked on small instances).**
   - CSS is a minimum-weight K-link path, solved by an O(KN^2) DP.
   - Dominance lemma: a graph slower than a larger captured graph is useless, so we can replace c by its
     suffix minimum.
   - Monge theorem (for any per-item cost monotone in the bucket), which gives O(KN) via SMAWK, an
     O(KN log N) D&C, and convex OPT(K). Convexity yields an exact "capture one more graph?" rule.
   - The memory-budget variant is weakly NP-hard (knapsack reduction) and has a pseudo-polynomial DP.
   - Greedy is suboptimal (4-shape counterexample; up to 9.5% worse on random instances).
   - Checks: DP = brute force on 300 instances, DP = ILP (HiGHS) on 240 instances, and the knapsack gadget verified.
3. **Measurements (A10G, L4; Qwen2.5-0.5B/1.5B/7B, OLMoE-1B-7B; vLLM 0.32).**
   - Latency curves are staircases (10-47% jumps at 128/256/384) and non-monotone. Up to 10 default sizes
     are dominated by a larger default size. On A10G/0.5B, the 64-token graph beats 44 of the 47 graphs for
     17-63 tokens.
   - Graph benefit ranges from 4.5x (0.5B, A10G, batch 1) to none (7B; on L4 graphs are even 3% slower at
     batch 512).
   - In MoE models, vLLM masks padded tokens out of expert routing, so padding is nearly free (13 vs 56 ms).
     A model must use the padded-cost h(n,s), not c(s).
   - Capture costs 104-347 ms per size; 512 sizes cost 14-74% of KV capacity.
4. **Model-based results (measured curves, synthetic loads).** Over 32 settings the optimum matches the
   51-graph default with a median of 3 graphs (max 22). The optimal 51-graph set is up to 11.1% faster.
   Powers of two are up to 19% slower and uniform spacing is worse in 28/32 settings. Start-up pricing gives
   0-12 graphs for 1-minute instances and 8-51 for 1-hour ones. A 16-graph set fitted to a mixture of loads is
   never more than 0.34% worse than the default at any load.
5. **End-to-end (real traces, held-out segments; 8 configs = 2 GPUs x {0.5B, 1.5B, 7B, OLMoE} x {Azure-conv, Azure-code, BurstGPT}).**
   - 8-16 DP graphs: -1.3% to +1.2% graph-step GPU time vs the 51-graph default (total -1.6% to +0.9%), with 20-67% of its
     capture time and 29-58% of its graph memory.
   - Zero-noise configs (bit-identical repeats):
     - A10G/7B/Azure-conv: DP sets give -1.4 to -1.6% GPU time, +1.2 to +1.6% throughput, and -5 to -7% mean TTFT.
     - A10G/0.5B/BurstGPT: DP sets give -1.6% mean TPOT and -9% P99 TPOT.
   - Naive small sets lose: uniform-8 costs up to +19.6% graph-step GPU time (+30% TPOT in one config); powers of two cost up
     to +2.4% (and +4.4% on decode).
   - At equal size (51), the default is near-optimal on long-context traffic (-1.0..+0.5%).
6. **Start-up cost (measured).** Capture time is 0.56 s + 37 ms per size (0.5B) and 0.97 s + 135 ms per size (7B). The
   graph pool is about 4 MiB per size. KV capacity lost for 7B/L4 is 4.2% (8 sizes), 5.1% (16), 10.6% (64) and 61% (512).

## Honest caveats (read before submitting)

- **Real-trace end-to-end gains over the default are small** (≤1.6%). The defensible headline is *"8-16 optimised
  graphs match or beat the 51-graph default while cutting capture time up to 5x and graph memory up to 3x; naive small
  sets lose up to 20%"*. The large model-based gains (up to 11%) come from short-context curves and do not transfer to
  long-context traffic. The paper says so explicitly.
- **The cost model's resolution is about 1%.** Predicted differences below that are noise. Using the padded-cost model on dense
  models let the DP chase noise, so it is used only for MoE.
- **A memory-profiler confound was found.** With new shapes on first start, torch.compile's cold compilation inflated
  vLLM's "peak activation" (0.65 to 1.4 GiB on 7B/L4) and shrank the KV cache by up to 16%. Later runs pin
  `num_gpu_blocks_override` (configs marked PIN). Earlier configs (A10G-1.5B, L4-0.5B-conv, L4-1.5B-code,
  A10G-OLMoE) are unpinned. Their KV differences are 0-2.6% and those loads were not KV-bound.
- Two 24 GB GPUs only, models ≤ 7B. The effects that make this matter most (GBs of graph memory, minutes of
  capture) are larger on multi-GPU deployments with big MoE models, which we could not run.
- Author name and email in `paper/main.tex` are placeholders. Verify every bib entry before submission
  (2026 arXiv/GitHub items were checked online; textbook and classic entries were written from memory).

## Suggested next steps

1. Repeat each end-to-end run 3 times (warm compile cache, pinned KV) and report means with confidence intervals.
2. Measure curves with more samples per size (≥20) to push model resolution below 0.5%.
3. Add the online re-fit experiment (histogram drift between traces) and a larger GPU (H100/L40S).
4. Target venue: Journal of Systems Architecture or FGCS (Q1). Check the current SJR quartile.
