# GraphPick and the CS3101 (DAA) syllabus

Paper: `paper/main.pdf` ("GraphPick: Optimal CUDA Graph Selection for LLM Inference Serving").
This page maps every algorithmic result in the paper to the syllabus unit it uses, and says
where to find it. Theorem numbers refer to Section IV of the paper.

## The problem in one paragraph (for a DAA audience)

An LLM server processes requests in batches. For speed it pre-records ("captures") the GPU work of a
step as a CUDA graph, but a graph only works for the exact batch size it was recorded for. So the
server records a few sizes, and every batch is padded up to the next recorded size. Recording more
sizes wastes less padding but costs start-up time and GPU memory. GraphPick chooses the sizes. Given
how often each batch size occurs (`p_n`) and what a padded step costs (`h_n(s)`), choose at most `K`
sizes that minimise total time. Sorted sizes cut the line 1..N into K groups, so this is a classic
"partition a sorted line" problem, the same family as optimal binary search trees and matrix-chain
multiplication.

## Unit-by-unit mapping

| Unit | Syllabus topic | Where GraphPick uses it |
|---|---|---|
| I | Asymptotic analysis, correctness proofs | O(KN^2) -> O(KN log N) -> O(KN) analysis (Thm 1, Cor 4); correctness proof of the dominance lemma (Lemma 2); complexity table (Table I) |
| II | Divide and conquer, recurrences | Divide-and-conquer DP optimisation: the best split point is monotone, so each DP layer is solved by recursing on halves, O(N log N) per layer (Cor 4(i)) |
| III | Dynamic programming, OBST, matrix chain, shortest paths in DAGs | Core algorithm: CSS is a min-weight K-link path in a DAG on 0..N (Thm 1); layered DP f_k(j) = min_i f_{k-1}(i) + w(i,j). Knuth-Yao quadrangle inequality (the OBST speed-up) proved for our cost (Thm 3). Knapsack-style DP for memory budgets (Thm 7) and for splitting K across graph families (Thm 6(i)) |
| IV | Greedy, exchange arguments, correctness | (a) Greedy is NOT optimal for choosing sizes within a family: 4-size counterexample, strict at every step (Remark 1). (b) Greedy IS optimal for splitting a budget across families when frontiers are convex, proved by an exchange argument (Thm 6(ii)). (c) Convexity itself is proved by an uncrossing/exchange argument (Thm 5(i)), with a counterexample when the engine's free ceiling breaks it (Thm 5(iii)) |
| VI | NP-hardness, reductions, ILP modelling | Memory-budgeted CSS is weakly NP-hard by reduction from 0/1 knapsack, even with realistic monotone costs (Thm 7); pseudo-polynomial DP and FPTAS. ILP (facility-location) model, cross-checked against the DP with an exact solver on 240 instances (Sec IV-G; Practical 9) |
| Seminar topics | DP vs greedy; approximation algorithms | The contrast between Remark 1 and Thm 6 is a clean "DP vs greedy" case study; the FPTAS (Thm 7) is an approximation-scheme example |

## Verification (all scripts in `code/`, run on AWS)

- `test_cssel.py`: every solver (naive, D&C, SMAWK, budgeted, priced) = brute force on random instances.
- `test_split.py`: split-grid frontier and allocation = brute force (0 mismatches).
- `theory_checks.py`: greedy counterexample search, DP = ILP (HiGHS) on 240 instances, knapsack gadget.
- `theory2.py`: convexity holds with fixed ceiling / best fit (0/3000 violations), fails with a free ceiling
  (explicit 6-shape counterexample); monotone-memory knapsack gadget = knapsack optimum (300/300);
  greedy allocation = exact min-plus allocation on convex frontiers (500/500).

## One-line answer for "DAA topics covered"

Dynamic Programming (OBST-style, Knuth speed-up); Divide & Conquer; Greedy Algorithms and exchange
arguments; NP-Hardness (0/1 Knapsack reduction); ILP Modelling; Asymptotic Complexity Analysis
