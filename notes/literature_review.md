# Literature review: optimal shape-set (CUDA-graph capture-size) selection

Compiled 2026-10-23. Topic: Idea 2 from `context/CHAT.md`. Goal: choose which static
shapes (batch sizes / token counts) an inference engine pre-captures as CUDA graphs (or
pre-compiles, on TPU/NPU/Inferentia) so that padded execution is as fast as possible
under a memory, startup-time or graph-count budget.

## 1. Verdict on novelty

No paper, issue, RFC or vendor blog that I could find formulates capture-set selection as
an optimisation problem or solves it with an exact algorithm. Every engine hand-codes the set:

| System | How the set is chosen | Source |
|---|---|---|
| vLLM 0.32 (checked in code, `vllm/config/vllm.py`) | `[1,2,4] + range(8,256,8) + range(256,max+1,16)`, max = min(2·max_num_seqs·q, 512) (1024 on Blackwell); 51 graphs at max=512; "interactivity" mode adds every size 1..32 | code; PR #49390, #50488, issue #60264 |
| TensorRT-LLM | "x2" default of 23 sizes (step 8 to 128, then doubling to 2048); changed to "+64" (49 sizes) after a manual sweep; "+8" (259 sizes) rejected | NVIDIA TRT-LLM tech blog 20 |
| SGLang | `cuda_graph_max_bs` from GPU-memory heuristics; token buckets for piecewise graphs; no selection method | LMSYS blog 2026-08-17; server args docs |
| vllm-ascend (NPU ACL graphs) | old versions: `update_aclgraph_sizes()` heuristic trimmed the set to fit stream resources; now removed, users must hand-tune when capture fails | vllm-ascend ACL Graph design doc |
| TF-Serving | user-supplied `allowed_batch_sizes`, batches padded to the next one | TF-Serving batching README |
| AWS Neuron / Inferentia | user-supplied buckets; guidance: "bucket shapes should be chosen to minimize the amount of padding"; bucket count capped by memory | Neuron bucketing app note |
| TPU (vLLM-TPU, JAX) | fixed padding buckets, XLA compile per bucket (minutes to an hour of warm-up) | vLLM TPU docs; arXiv 2605.25645 |

Explicit statements that this is an open problem:
* TRT-LLM blog 20, future work: "Automatic CUDA graph batch size tuning: We could parse serving
  logs to compute the best set of CUDA graph batch sizes to capture based on the recorded
  concurrency distribution."
* vLLM issue #62556 (opened 2026-10-19, open): "[Performance discussion] When do larger CUDA graph
  capture sizes help? ... Should this depend on the model, hardware or workload?" It reports
  +96.8% throughput for some MoE+MTP models from extra large sizes, but −13.8% for dense Qwen3-32B
  on H100 and a failure to start for Qwen3.5-27B (the extra graphs left too little Mamba cache).
* PolyGraph (arXiv 2610.23861): "Additional buckets could trade a larger graph set for fewer
  inactive guards, but we leave that tradeoff outside the present study."
* LENS (arXiv 2606.18042, NPU latency prediction): "Each compiled bucket occupies its own HBM
  buffer, so memory bounds the total bucket count. Operators must therefore select a small set
  tailored to the workload." The paper predicts latency for a given set but does not select one.
* vLLM RFC #55259 (startup self-benchmarking) measures latency at given capture sizes but does
  not choose them. Its consumer (fitting/choosing) is declared out of scope.

## 2. Why the choice matters (quantified evidence from the literature)

* **Padding waste.** TRT-LLM's x2 set leaves gaps up to 1024 tokens, "up to 50% padding waste";
  moving to +64 gave up to 1.3x (aggregated) / 1.5x (disaggregated, DeepSeek-R1) throughput.
* **Memory.** Around 10 MB/graph for R1 TP4 and around 23 MB/graph for DeepSeek-V3.2. The +8 set cut KV
  capacity by 17.2% (V3.2), which is why it was rejected. In vLLM #62556, GLM-5.3-Flash graph memory went
  from 6.23 to 12.88 GiB/GPU. In PR #49390, capture up to 1024 took 4.88 GiB/GPU and 80 s.
* **Startup time.** TRT-LLM capture went from 10.8 s (23 graphs) to 25.9 s (49 graphs).
  "Breaking the Ice" (MLSys'26, arXiv 2606.07362): capture time grows linearly with the number of
  sizes (0.33 s for 3 sizes to 1.8 s for 60 sizes, Llama2-7B, PCC = 1). Foundry (arXiv 2604.06664): "CUDA graph
  capture still takes tens of seconds to minutes and often dominates startup" (Qwen3-235B: 10 min).
  SGLang: torch.compile is 78–86% of piecewise prefill-graph preparation, up to 158 s.
* **Eager fallback above the largest size.** vLLM #60264: steps above the ceiling cost 32–34 ms vs.
  11–15 ms with a graph (B200), and the default ceiling of 16 at max_num_seqs=8 cost up to 31% end to end.
* **Non-monotone latency.** LENS: "smaller buckets do not always run faster" on NPUs. "From Roofline
  to Ruggedness" (arXiv 2605.29752) shows GEMM throughput is rugged in the M dimension (wave
  quantization, tile effects) and pads to faster nearby shapes with a DP. **Our own measurement** (A10G,
  Qwen2.5-0.5B, vLLM 0.32): a full CUDA graph for 32 tokens takes 3.7 ms, but the one for 64 tokens takes 3.2 ms.

## 3. Closest related work and how we differ

* **BucketServe** (Zheng, Xu, Song, Ye, arXiv 2507.17120, 2025): buckets requests by sequence length
  for batching. Boundaries come from a conditional-expectation (Lloyd-like) rule, adapted online. It
  addresses request grouping, not which static shapes to compile, and its rule is a heuristic that does
  not use a measured latency curve. We include a Lloyd-style baseline.
* **PolyGraph** (Yang, arXiv 2610.23861): one max-size graph plus a GPU "plan buffer", so that custom Triton
  kernels early-exit inactive tiles. It needs plan-aware kernels ("opaque cuBLAS or third-party calls
  cannot"), and it is a synthetic prototype on one H800. It is complementary: its K=1 bucket is one point on
  our frontier, and our DP chooses K>1 when kernels are opaque.
* **Foundry / Medusa (ASPLOS'25)**: make capture cheaper by materialising graphs offline. This is orthogonal,
  since fewer graphs still means less memory and less to materialise.
* **Grape** (MICRO'23): reduces CUDA-graph memory for dynamic DNNs (metadata compression, alias predictor).
  Orthogonal; it makes each graph cheaper, which only changes m(s) in our model.
* **PyGraph** (arXiv 2503.19779), **CUDA Graph Trees** (PyTorch 2): compiler support for capture.
  Orthogonal.
* **Dynamic-shape compilers**: DietCode (MLSys'22, micro-kernels), Nimble (Shen et al., MLSys'21,
  partitions the shape range into buckets and tunes one kernel per bucket), FTuner (arXiv 2407.21418),
  Vortex (arXiv 2409.01075), BladeDISC/DISC. These choose *kernels* per shape range. Bucket ranges are
  heuristic.
* **TurboTransformers** (PPoPP'21): a DP to group variable-length requests into batches. This is a different
  decision (batch formation, not shape set).
* **CoRun** (arXiv 2608.14376): padding for deterministic inference. It notes that engines capture only decode
  graphs because prefill graphs cost too much memory.
* **LAPS** (arXiv 2601.11589): prefill graphs at about 8–12 s each; "graph count has to be limited".
* **Hybrid JIT–CUDA graph** (arXiv 2604.23467), **DynaFlow** (arXiv 2605.21603), and **"Kernel batching with
  CUDA Graphs"** (arXiv 2501.09398, which picks graph granularity for iterative apps): adjacent graph work.

## 4. Classical algorithmic foundations (the DAA core)

* The problem is a **minimum-weight K-link path in a DAG** on the sorted shape line, i.e., the 1-D
  *K-median / optimal quantization* family:
  * Bellman (1961) segmented approximation; Jackson et al. (2005) optimal partitioning; Jagadish et
    al. (VLDB'98) V-optimal histograms (O(KN²) DP).
  * Hassin & Tamir (1991) 1-D K-median in O(KN).
  * Wu (1991) "Optimal quantization by matrix searching" (SMAWK for Lloyd–Max).
  * Grønlund et al. (2017, arXiv 1701.07204) exact 1-D k-means/k-median in O(KN) via concave Monge + SMAWK.
  * Aggarwal, Klawe, Moran, Shor, Wilber (1987) SMAWK; Aggarwal, Schieber, Tokuyama (1994) minimum-weight
    K-link path in concave-Monge DAGs via parametric search (also the basis of the "Aliens/WQS" trick).
  * Bein, Larmore, Park (1992) d-edge shortest path in Monge graphs.
  * Knuth (1971) / Yao (1980) quadrangle-inequality speed-up (same as OBST, which is in the course syllabus).
* **Our cost is not a distance.** It is padded-execution time on a measured, step-shaped, possibly non-monotone
  latency curve, with an eager-fallback tail, per-graph memory, and workload weights. The theory
  contributions are: (i) the suffix-minimum reduction makes non-monotone curves Monge; (ii) the Monge
  property holds for *any* per-item cost that is non-decreasing in the bucket's cost; (iii) under a memory
  budget the problem is weakly NP-hard (from 0/1 knapsack), with a pseudo-polynomial exact DP;
  (iv) OPT(K) is convex, so the whole Pareto frontier and the penalised (λ-priced) version follow.

## 5. Syllabus mapping (CS3101)

* Unit III (DP): layered DP, OBST-style quadrangle-inequality speed-up, knapsack DP.
* Unit II (D&C): divide-and-conquer DP optimisation (O(KN log N)).
* Unit IV (Greedy): greedy marginal-gain baseline, with a counter-example showing it is not optimal; exchange
  argument for the dominance lemma.
* Unit VI (NP-hardness): reduction from 0/1 knapsack for the budgeted variant; ILP model of the problem.
* Unit I: asymptotic analysis O(KN²) to O(KN log N) to O(KN).

## 6. Sources

* TRT-LLM blog 20: https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog20_Tuning_CUDA_Graph_Batch_Sizes_for_Higher_Output_Throughput.md
* vLLM #62556 https://github.com/vllm-project/vllm/issues/62556 · #60264 · PR #49390 · PR #50488 · RFC #55259 · #58523 · #54933
* PolyGraph https://arxiv.org/html/2610.23861 · LENS https://arxiv.org/html/2606.18042v2
* Breaking the Ice https://arxiv.org/abs/2606.07362 · Foundry https://arxiv.org/abs/2604.06664
* LMSYS SGLang CUDA graph blog https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph/
* BucketServe https://arxiv.org/abs/2507.17120 · CoRun https://arxiv.org/abs/2608.14376 · LAPS https://arxiv.org/abs/2601.11589
* Roofline to Ruggedness https://arxiv.org/abs/2605.29752 · Grape (MICRO'23) · DietCode (MLSys'22)
* Grønlund et al. https://arxiv.org/abs/1701.07204 · Aggarwal–Schieber–Tokuyama (DCG 1994)
* vllm-ascend ACL graph https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/ACL_Graph/
* Neuron bucketing app note https://awsdocs-neuron.readthedocs-hosted.com/en/latest/archive/appnotes/torch-neuron/bucketing-app-note.html
* TF-Serving batching README https://github.com/tensorflow/serving/blob/master/tensorflow_serving/batching/README.md
