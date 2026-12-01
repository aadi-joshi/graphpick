# GraphPick code

Research code for the paper in `../paper/`. GPU stages run on AWS (`g6.xlarge` L4, `g4dn.xlarge` T4;
earlier study `g5.xlarge` A10G) with vLLM; analysis and LaTeX run on a CPU instance. Nothing is meant to
run on a laptop.

## Algorithms (pure Python + NumPy)

| File | Role |
|---|---|
| `cssel.py` | Capture-set selection solvers: layered DP (naive O(KN^2), divide & conquer O(KN log N), SMAWK O(KN)), dominance (suffix-minimum) reduction, priced/Lagrangian variant, memory-budget pseudo-polynomial DP, multi-component `Multi` instances (any per-item cost `base(n) + c(s)`), split-grid functions `frontier` (fixed or free ceiling), `allocate` (exact min-plus over families), `allocate_greedy`, `priced`; baselines (uniform, geometric, powers of two, TRT-LLM x2, quantiles, Lloyd/BucketServe, greedy, top-K) |
| `test_cssel.py` | Brute-force verification of the single-family solvers |
| `test_split.py` | Brute-force verification of `frontier` and `allocate` (0 mismatches) |
| `theory_checks.py` | Greedy counterexample search, DP = ILP (HiGHS) on 240 instances, knapsack gadget |
| `theory2.py` | Convexity (fixed ceiling / best fit hold; free ceiling counterexample), monotone-memory NP-hardness gadget (300 instances), greedy vs exact allocation (500 instances) |
| `bench_algos.py` | Solver runtime vs N and K |

## Main study: vLLM 0.34 (split decode / prefill capture lists)

| File | Role |
|---|---|
| `profile_sweep2.py` | Family curves. `--kind decode`: b fresh requests at context L, k uniform steps at exactly b requests (rounds tagged; KV-capped context). `--kind prefill`: one t-token prefill at a time. `--capture` captures a different set than the swept sizes (padded sweeps); `--graphs none` gives the graph-less fallback |
| `serve_replay2.py` | Open-loop trace replay (Azure 2023 conv/code, BurstGPT) on in-process vLLM with `--dsizes/--psizes`; logs per-step shape, context, padded size, GPU time; per-request TTFT/TPOT |
| `evaluate2.py` | Curve loading (round filtering), separable padded-cost model `h_n(s) = c(n) + g(n) - g(s)` with isotonic regularisation, step histograms, GraphPick for split grids, vLLM 0.34 default lists |
| `make_sets2.py` | Profile + curves -> GraphPick-12/24/priced and baselines for one configuration |
| `make_sets3.py` | Same, with the piecewise-separable decode model (padded references at 16/64/256) solved by the exact matrix DP (`evaluate2.frontier_matrix`) |
| `jobs_l4*.sh`, `jobs_t4*.sh`, `jobs_extra*.sh`, `jobs_pad*.sh`, `jobs_startup.sh` | Resumable GPU queues: curves -> profile -> sets -> 3 repetitions of every set; graph-less and padded-reference sweeps; start-up study (KV not pinned) |
| `e2e34.py` | Aggregates repetitions: paired change vs default with 95% t-intervals, start-up decomposition from logs, LaTeX table |
| `costs34.py`, `priced34.py` | Measured-cost table (graph benefit, padding cost, per-graph capture time/memory) and lifetime-priced set sizes |
| `validate34.py`, `valsum.py` | Predicted vs measured set-to-set GPU-time differences (separable, full-graph, piecewise models); summary over all configurations |
| `startup34.py` | Start-up study: time to ready, capture time, graph memory, KV capacity per model and set |
| `loadsweep34.py` | Model-based load sweep on the measured decode family |
| `plots34.py` | Paper figures for the main study |
| `finalize34.sh` | Regenerates every vLLM 0.34 table and figure from synced results and rebuilds the paper (CPU instance) |
| `peek_curves.py`, `peek_prof.py`, `peek_raw.py`, `peek_stair.py` | Quick inspection helpers |

## Earlier study: vLLM 0.32 (shared capture list)

`profile_sweep.py`, `serve_replay.py`, `evaluate.py`, `make_sets.py`, `jobs_*.sh` (other than the above),
`collect.py`, `tables.py`, `plots.py`, `ceiling.py`, `capcost*.py`, `curve_stats.py`, `summ032.py`
(compact end-to-end table for the paper). The model-based scripts of that study (`pareto.py`,
`load_sweep.py`, `breakeven.py`, `robust.py`) use the full-graph cost model and are kept for reference
only; the paper no longer reports their numbers.
