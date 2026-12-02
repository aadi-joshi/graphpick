"""Verify the fast CSS solvers against brute force on random instances."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# CORRECTNESS TEST for the algorithms in cssel.py.
# Idea: on small random problems we can try EVERY possible capture set (brute force)
# and take the cheapest. Every fast solver (naive DP, divide & conquer, SMAWK,
# textbook DP, memory-budget DP) must give exactly the same cost.
# Expected output: "brute-force checks done, mismatches = 0".
# Runs on a normal CPU in seconds (needs only numpy). Good to run live in a viva.
# =============================================================================
import itertools, random, time
import numpy as np
import cssel as C

# fixed random seed -> the same random problems every run (reproducible)
rng = np.random.default_rng(0)
# counts how many times a solver disagreed with brute force (should stay 0)
bad = 0
for trial in range(300):
    # a random small problem with N = 3..10 possible sizes
    N = int(rng.integers(3, 11))
    # random histogram (about 30% of sizes never occur)
    p = np.concatenate([[0], rng.random(N) * (rng.random(N) < 0.7)])
    # random graph costs; on odd trials they are deliberately non-monotone ("messy"),
    # to test that the dominance-lemma cleaning is safe
    c = np.concatenate([[0], np.sort(rng.random(N)) * 10 + (rng.random(N) * 3 if trial % 2 else 0)])  # odd: non-monotone
    # no-graph cost: always a bit slower than the graph of the same size
    e = np.concatenate([[0], c[1:] + rng.random(N) * 5])
    # random memory per graph (for the memory-budget test)
    m = np.concatenate([[0], rng.integers(1, 5, N)]).astype(float)
    inst = C.Instance(p, c, e, m)
    for K in range(1, N + 1):
        # BRUTE FORCE: try every subset of at most K sizes, keep the cheapest
        bf = min(C.cost(inst, S, dispatch="best") for r in range(0, K + 1)
                 for S in itertools.combinations(range(1, N + 1), r))
        # the three fast DP versions must match it
        for meth in ("naive", "dc", "smawk"):
            v, S = C.solve_k(inst, K, method=meth)
            # also re-evaluate the returned set directly, and check it uses <= K graphs
            real = C.cost(inst, S)
            if abs(v - bf) > 1e-9 or abs(real - bf) > 1e-9 or len(S) > K:
                bad += 1
                print("MISMATCH", meth, trial, K, v, real, bf, S)
        # the textbook DP must match too
        v2, S2 = C.solve_k_simple(inst, K)
        if abs(v2 - bf) > 1e-9:
            bad += 1; print("MISMATCH simple", trial, K, v2, bf)
    # MEMORY-BUDGET version: brute force over all sets whose total memory fits in M
    M = float(rng.integers(1, 10))
    bfb = min(C.cost(inst, S) for r in range(0, N + 1)
              for S in itertools.combinations(range(1, N + 1), r) if sum(m[list(S)]) <= M)
    # knapsack-style DP must match, and its set must fit in the budget
    vb, Sb = C.solve_budget(inst, M, 1.0)
    if abs(vb - bfb) > 1e-9 or sum(m[Sb]) > M:
        bad += 1; print("MISMATCH budget", trial, vb, bfb, Sb)
print("brute-force checks done, mismatches =", bad)

# convexity of OPT(K) (Monge => convex) on a realistic-size random instance
# OPT(K) = best cost with K graphs. Convex = each extra graph helps less than the previous
# one (diminishing returns). Checked with second differences: OPT(K-1) - 2 OPT(K) + OPT(K+1) >= 0.
N = 512
p = np.concatenate([[0], rng.gamma(0.6, 1, N)])
# staircase-like cost curve with small jumps every 64 sizes (like real GPU curves)
c = np.concatenate([[0], np.cumsum(rng.random(N) * 0.01) + 3 + 0.5 * (np.arange(1, N + 1) % 64 == 1)])
inst = C.Instance(p, c, c * 3)
fr = C.pareto_frontier(inst, 64)
vals = np.array([v for v, _ in fr])
d2 = vals[:-2] - 2 * vals[1:-1] + vals[2:]
print("min second difference (>= -eps means convex):", d2.min())
# speed comparison of the three DP versions on N = 512, K = 16 (same answer, different time)
for meth in ("naive", "dc", "smawk"):
    t = time.time(); v, S = C.solve_k(inst, 16, method=meth); print(meth, round(v, 6), round(time.time() - t, 3), "s")
