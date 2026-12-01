# GraphPick: script for explaining the architecture diagram

Figure: `paper/fig/architecture.pdf` (PNG version: `architecture.png`). Speaking time is about 4 minutes.

---

**Opening (the problem)**

When an AI chatbot server answers many users at once, it groups their requests into a *batch*
and processes the whole batch in one *step*. To make each step fast, the server pre-records the
step as a **CUDA graph**: a saved list of all the GPU operations for that step. Replaying a
recording skips hundreds of separate launch calls, which makes a small step of a small model two to
two and a half times faster in our measurements.

The catch is that a recording only works for one exact batch size. So the server must decide in
advance **which batch sizes to record**. GraphPick makes that decision optimally.

**Panel (a): what is being decided**

Look at the line at the top. It shows every possible batch size, from 1 to 512.

We choose K sizes to record. In this example K = 4: sizes 16, 64, 128 and 256. These four
points cut the line into groups. Every batch is *padded* up to the top size of its group. For
example, a batch of 37 falls in the group 17 to 64, so it runs the 64-graph with 27 padded slots.
Batches above 256 have no graph and run the slow way, without a graph.

How much does a padded step cost? The usual assumption is "as much as a full step of 64". We
measured it, and that is wrong by up to 21 times: padded slots skip most of the per-request work.
So we use the measured cost h_n(s) = b(n) + d(s): the real work of the n requests plus a term that
depends only on the graph size s. The total time is the sum of h over all steps, plus the time of
the steps above the largest graph. Choosing the cut points that make this total smallest is
exactly the problem we solve. It is the same kind of problem as the textbook "split a line into
groups" dynamic programming.

**Panel (b), column 1: measure**

We need three inputs:

1. **The latency curves:** how long a step takes with a graph of exactly its size, c(s); padded
   to the largest graph; and with no graph at all, e(n). We measure these once per model and GPU,
   in a few minutes each. Together they give the padded cost h_n(s) = b(n) + d(s). The curves are
   staircases, and they can even dip, meaning a bigger graph is sometimes faster than a smaller one.
2. **The traffic histogram p(n):** how often each batch size n actually happens. We get it by
   replaying real chatbot traffic from Microsoft Azure and BurstGPT.
3. **The budget:** how many graphs K we are allowed to record in total (or a memory or start-up
   budget).

**Panel (b), column 2: the algorithm, step by step**

1. **Clean the curve.** If a graph is slower than some larger graph, it is never worth recording,
   because the larger one is both faster and covers more batches. So we replace each value of the
   graph term d(s) by the minimum of everything to its right. We *prove* this is safe (the
   dominance lemma). That is a correctness proof, from Unit I.
2. **Cost of one group in O(1).** Using prefix sums F of the histogram and B of p·b, the cost of
   any group (i, j] is two subtractions, one multiplication and one addition:
   (B_j − B_i) + (F_j − F_i) × d̂(j). This is a Unit I complexity idea.
3. **Fill the DP table.** f_k(j) is the cheapest way to handle sizes 1 to j using k graphs. It is
   built from smaller answers: f_k(j) = min over i of f_{k−1}(i) + w(i, j). This is dynamic
   programming, Unit III, and it fills a table the same way as optimal BST and matrix-chain
   multiplication. Done naively, it takes O(K·N²) time.
4. **Speed it up.** We prove that the best split point i only moves to the right as j grows.
   This is the same property behind Knuth's speed-up for optimal BST. It lets a divide-and-conquer
   method (Unit II) fill the table in O(K·N·log N), and a smarter method in O(K·N). Here N = 512
   sizes and K is the number of graphs.

Finally we trace back through the table to read off the chosen set of sizes S.

**Variants and checks (dashed box)**

- The newest vLLM keeps **two lists** of graphs: decode graphs (keyed by number of requests) and
  prefill graphs (keyed by number of tokens). We solve each list with the DP, then split the total
  budget K between them **greedily**, always giving the next graph to the list that gains most. We
  prove, with an exchange argument, that this greedy split is optimal whenever each list's
  "cost versus number of graphs" curve is convex (Unit IV).
- But the obvious **greedy** method *inside* one list, adding the single best size again and
  again, is *not* optimal. It can be 9.5% worse (Unit IV). Greedy works across lists but not
  within a list: a nice DP-versus-greedy contrast.
- If the limit is **memory** instead of a count, the problem becomes a knapsack problem. We
  prove it is NP-hard by reduction from 0/1 knapsack (Unit VI) and solve it with a
  pseudo-polynomial DP; it also has an FPTAS (an approximation scheme).
- We wrote the problem as an **integer linear program** (Unit VI). An exact ILP solver gave the
  same answer as our DP on all 240 test cases, which confirms the DP is correct.

**Panel (b), column 3: deploy and check**

We give the chosen lists straight to vLLM 0.34, a real serving engine, through its two settings
`decode_cudagraph_capture_request_sizes` and `prefill_cudagraph_capture_token_sizes`; no engine
change is needed. Then we replay real traffic that was *not* used for fitting, on two GPUs (L4 and
T4), with three Qwen3 models (0.6B, 4B, 8B), three times each.

**Results, compared with vLLM's default of 86 graphs:**

- 7 to 24 graphs chosen by our DP give the same speed, within about 1%.
- The engine starts 36–45% faster (for the 8B model, 12 seconds instead of 22), and the graphs
  take up to 7.6 times less memory.
- For the 8B model, whose memory is the bottleneck, using 7 graphs frees 18% more memory for
  requests: throughput goes up 7.9% and the wait for the first token goes down 13%.
- Our padded-cost model predicts the measured differences with a median error of 0.3 percentage
  points; the usual "padded step = full step" model is off by 8.5.
- In our earlier study on vLLM 0.32, 8 graphs spaced evenly, without our algorithm, cost up to
  19.6% more GPU time. So the choice matters, not just the count.
- Honest limit: on one nearly overloaded server, a 1% slower decode made the first-token wait 34%
  longer, a queueing effect that no per-step cost model can predict.

**Closing line**

In short, GraphPick turns a setting that engineers guess by hand into a dynamic programming
problem that we solve exactly and fast. It uses DP, divide and conquer, greedy analysis
(where greedy works and where it fails), NP-hardness, approximation and ILP from our DAA syllabus.
