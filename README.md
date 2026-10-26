# graphpick

**Which batch sizes should an LLM inference engine pre-record as CUDA graphs?**
Optimal static-shape (capture-set) selection for graph-compiled LLM serving, solved with dynamic programming.

LLM servers such as vLLM record each forward step as a CUDA graph, which replays far faster than launching kernels one by one. A graph only fits the batch size it was recorded for, so batches are padded up to the nearest recorded size. Recording more sizes wastes less padding, but every graph costs start-up time and GPU memory taken from the KV cache. Every engine picks this list by hand (vLLM uses 51 fixed sizes). This project formulates the choice as an optimisation problem and solves it exactly.

## Results at a glance

| | |
|---|---|
| **Fewer graphs, same speed** | 8–16 optimised graphs stay within −1.3% to +1.2% of vLLM's 51-graph default in GPU time, on held-out production traces |
| **Cheaper start-up** | Up to 5× less capture time and 3× less graph memory |
| **Strictly better where noise is zero** | 7B model: +1.6% throughput and 5–7% lower time-to-first-token. 0.5B model: 9% lower P99 time per output token |
| **Naive reductions are dangerous** | Uniformly spaced sets of the same size lose up to 19.6% GPU time |
| **Open engine question answered** | Capturing sizes above 512 does not help dense models on A10G/L4. The coarse extension practitioners tried makes tokens 7.8% slower |

Caveat: the model built from short-context micro-benchmarks predicts step-time gains of up to 11%, but on long-context traffic they shrink to about 1%. The main practical win is matching the default's speed with far fewer graphs. See [`notes/RESULTS_SUMMARY.md`](notes/RESULTS_SUMMARY.md).

![Measured graph vs eager latency](paper/fig/curves.png)

## Algorithms

- **Formulation.** Capture-set selection (CSS): choose ≤ K shapes, or shapes within a memory budget, minimising expected step time under the engine's smallest-fit padding rule with an eager fallback.
- **Exact DP.** CSS is a minimum-weight K-link path on a line, `f_k(j) = min_{i<j} f_{k-1}(i) + w(i,j)`, solved in O(KN²).
- **Dominance lemma.** A graph slower than a larger captured graph is useless, so any non-monotone measured curve can be replaced by its suffix minimum.
- **Monge structure.** The segment cost satisfies the quadrangle inequality, which gives O(KN log N) by divide and conquer and O(KN) by SMAWK. OPT(K) is convex, which yields an exact "is one more graph worth it?" rule.
- **Hardness.** With per-graph memory budgets the problem is weakly NP-hard (reduction from 0/1 knapsack). A pseudo-polynomial DP is provided.
- Greedy marginal selection is provably suboptimal. All solvers are verified against brute force (300 instances) and an ILP solved by HiGHS (240 instances).

Here N is the number of candidate sizes (512) and K is the number of graphs allowed (8–51).

## Repository layout

```
code/      algorithms (cssel.py), measurement harnesses, analysis and plotting scripts; see code/README.md
paper/     LaTeX source (main.tex, sec/, tab/, fig/, refs.bib) and the compiled draft main.pdf
results/   res/   latency curves and analysis outputs (JSON + LaTeX tables)
           rep/   per-step trace replays (end-to-end runs)
           sets/  capture sets chosen for each configuration
           logs/  vLLM start-up logs (capture time, graph memory, KV size)
notes/     literature review and results summary
```

## Setup used

- **Hardware:** NVIDIA A10G (AWS g5.xlarge) and NVIDIA L4 (AWS g6.xlarge).
- **Software:** vLLM 0.32.0, PyTorch 2.13, CUDA 13.0.
- **Models:** Qwen2.5-0.5B/1.5B/7B-Instruct and OLMoE-1B-7B.
- **Traces:** Azure LLM inference trace 2023 (conversation and code) and BurstGPT.

## Reproducing

GPU stages run on a CUDA machine with vLLM installed:

```bash
bash code/jobs_curves.sh a10g                                  # latency curves per (model, GPU)
bash code/jobs_pipeline.sh a10g "q15:Qwen/Qwen2.5-1.5B-Instruct:azure_conv:azure:16"  # profile -> optimise -> evaluate
bash code/jobs_capcost.sh a10g                                 # start-up cost vs number of graphs
```

Analysis runs on CPU, from inside `results/`:

```bash
cd results
PYTHONPATH=../code python ../code/test_cssel.py      # solver verification
PYTHONPATH=../code python ../code/pareto.py          # model-based frontiers
PYTHONPATH=../code python ../code/collect.py         # end-to-end table
PYTHONPATH=../code python ../code/plots.py curves zoom pareto padded
```

## Status

Draft research paper (DAA course project, CS3101), targeting a systems journal. Not yet peer reviewed.
