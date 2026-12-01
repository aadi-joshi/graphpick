# graphpick

**Which shapes should an LLM inference engine pre-record as CUDA graphs?**
Optimal capture-set selection for graph-compiled LLM serving, solved exactly with dynamic programming.

LLM servers such as vLLM record each forward step as a CUDA graph, which replays far faster than launching
kernels one by one at small batch sizes. A graph only fits the shape it was recorded for, so batches are
padded up to the nearest recorded shape, and larger ones run without graphs. Recording more shapes wastes
less padding, but every graph costs start-up time and GPU memory taken from the KV cache. Every engine picks
these lists by hand (vLLM 0.34: 35 decode graphs + 51 token-keyed graphs). GraphPick measures a few latency
curves, profiles the workload, and chooses the lists optimally.

Paper: [`paper/main.pdf`](paper/main.pdf) (IEEE journal format). Course mapping (CS3101 DAA):
[`notes/daa_syllabus_mapping.md`](notes/daa_syllabus_mapping.md). Full results:
[`notes/RESULTS_SUMMARY.md`](notes/RESULTS_SUMMARY.md).

## Results at a glance (vLLM 0.34, NVIDIA L4 and T4, Qwen3 0.6B / 4B / 8B, 3 production traces, 3 repetitions)

| | |
|---|---|
| **Same speed, far fewer graphs** | GraphPick's 7–24 graphs match the GPU time and throughput of vLLM's 86 to within about 1% in every configuration |
| **Faster start-up, less graph memory** | Engine initialisation 36–45% shorter (e.g. 22.1 s -> 12.2 s for the 8B model), graph memory 1.4–7.6× smaller |
| **Memory turned into throughput** | KV-bound 8B model: 7 graphs instead of 86 free 18% more KV cache, giving **+7.9% throughput** and **−13.4% mean time-to-first-token** |
| **A padded step is not a full step** | The cost model behind every padding-waste argument is wrong by up to 21×. Our separable model predicts end-to-end differences with a median error of 0.3 points (full-graph model: 8.5) |
| **How many graphs to capture** | Priced optimum: 3–8 graphs for a one-minute instance, 6–37 for an hour; the default's 86 are never optimal |
| **Where the ceiling should be** | On a prefill-heavy 4B workload GraphPick raises the token-keyed ceiling to 2,048 tokens on its own |
| **Honest limit** | Near saturation (T4, light model) a 1% slower decode raised time-to-first-token by 34%: batching feedback that no per-step cost model captures |
| **Earlier study (vLLM 0.32, A10G/L4)** | Naive reductions are dangerous (evenly spaced sets lose up to 19.6% GPU time) |

![Measured family costs](paper/fig34/curves34.png)

## Algorithms (paper Section IV)

- **Formulation.** Capture-set selection (CSS): choose at most K shapes (or shapes within a memory or
  start-up budget) minimising expected step time under the engine's smallest-fit dispatch with a fallback.
  Covers several graph families (vLLM 0.34's split decode/prefill grids).
- **Exact DP.** CSS is a minimum-weight K-link path on a line, `f_k(j) = min_{i<j} f_{k-1}(i) + w(i,j)`, O(KN²).
- **Dominance lemma.** A graph slower than a larger captured graph is useless, so a non-monotone measured
  curve can be replaced by its suffix minimum.
- **Monge structure.** The segment cost satisfies the quadrangle inequality (Knuth–Yao), giving O(KN log N)
  by divide and conquer, O(KN) by SMAWK, O(N) for the priced variant.
- **Convexity.** OPT(K) is convex with a fixed ceiling or best-fit dispatch; with the engines' free ceiling
  it need not be (counterexample).
- **Split grids.** Splitting a budget across families is an exact min-plus DP; greedy is optimal across
  families when frontiers are convex, although greedy is provably suboptimal within a family.
- **Hardness.** With per-graph memory budgets CSS is weakly NP-hard even with monotone costs and memory
  (reduction from 0/1 knapsack); pseudo-polynomial DP and FPTAS.
- All solvers verified against brute force and an ILP (HiGHS).

## Repository layout

```
code/       solvers (cssel.py), measurement harnesses, analysis and plotting; see code/README.md
paper/      IEEE LaTeX source (main.tex, sec/, tab/, fig34/ main study, fig/ earlier study) and main.pdf
            paper/archive_elsarticle/: the earlier Elsevier-format draft
results34/  vLLM 0.34 study: l4/, t4/ (res = curves, rep = trace replays, sets, logs) and res34/ (tables)
results/    vLLM 0.32 study (same layout)
notes/      literature review, results summary, syllabus mapping, presentation script
```

## Setup used

- **Main study:** vLLM 0.34.0, PyTorch 2.14, CUDA 13.0 on AWS g6.xlarge (L4) and g4dn.xlarge (T4);
  Qwen3-0.6B/4B/8B.
- **Earlier study:** vLLM 0.32.0 on g5.xlarge (A10G) and g6.xlarge (L4); Qwen2.5-0.5B/1.5B/7B, OLMoE-1B-7B.
- **Traces:** Azure LLM inference trace 2023 (conversation, code) and BurstGPT.

## Reproducing (main study)

GPU stages run on a CUDA machine with vLLM 0.34 installed (see `code/jobs_l4*.sh`, `code/jobs_t4*.sh`):
curve sweeps (`profile_sweep2.py`) -> profiling replay (`serve_replay2.py`) -> set selection
(`make_sets2.py`) -> three repetitions of every set (`serve_replay2.py`). On a CPU machine,
`code/finalize34.sh` regenerates every table and figure and rebuilds the paper.

## Status

Research paper (DAA course project, CS3101), complete draft; not yet peer reviewed.
