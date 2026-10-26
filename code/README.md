# OptiCap: optimal CUDA-graph capture-set selection

Research code for the paper in `../paper/`. Every script runs on AWS (GPU: g5.xlarge A10G and
g6.xlarge L4 with vLLM 0.32; CPU: t3.large for analysis and LaTeX). Nothing is meant to run locally.

| File | Role |
|---|---|
| `cssel.py` | The algorithms: exact layered DP (naive O(KN^2), divide & conquer O(KN log N), SMAWK O(KN)), suffix-minimum (dominance) reduction, priced/Lagrangian variant, memory-budget pseudo-polynomial DP, multi-class (`Multi`) solver, baselines (uniform, geometric, pow2, TRT-LLM x2, quantile, Lloyd/BucketServe, greedy, top-K) |
| `test_cssel.py` | Brute-force verification of all solvers (300 random instances, including non-monotone curves) |
| `theory_checks.py` | Greedy counterexample, ILP (HiGHS) cross-check, knapsack-reduction gadget |
| `bench_algos.py` | Solver runtime vs N, K |
| `profile_sweep.py` | Latency curves: graph/eager GPU forward time per size, using fresh requests per size (constant context) and CUDA events |
| `serve_replay.py` | Open-loop trace replay (Azure 2023 conv/code, BurstGPT) on in-process vLLM; logs per-step shapes, GPU time, TTFT/TPOT |
| `make_sets.py` | Profile -> optimal sets (DP K=8,10,16,51) + baselines |
| `jobs_curves.sh`, `jobs_pipeline.sh`, `jobs_capcost.sh` | GPU job queues (curves -> profile/optimise/evaluate -> capture cost) |
| `capcost.py` | Start-up cost of a capture set (capture seconds, graph GiB, KV blocks) |
| `evaluate.py` | Loads curves and step histograms and builds the multi-class instance |
| `pareto.py` | Model-based frontier (GPU time vs K) for DP vs all baselines; cross-trace robustness |
| `collect.py` | End-to-end results table (relative to the vLLM default) |
| `curve_stats.py` | Curve characterisation (dominated default sizes, graph speedups, step locations) |
| `plots.py` | All paper figures |

Pipeline: `jobs_curves.sh <gpu>` then `jobs_pipeline.sh <gpu> "<model:hf_id:trace:kind:rate> ..."`,
then `pareto.py`, `collect.py`, `plots.py` on the analysis box.
