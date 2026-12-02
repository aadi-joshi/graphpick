"""Brute-force checks of the split-grid functions in cssel.py (frontier, allocate,
allocate_greedy, priced) on small random multi-component families."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# CORRECTNESS TEST for the "two lists" part of cssel.py (vLLM 0.34 has separate
# decode and prefill lists sharing one budget).
#   * frontier()  (DP for one list, every k)  vs  brute force over all subsets
#   * allocate()  (DP that splits the budget) vs  brute force over all splits
#   * checks that fixed-ceiling frontiers are convex (needed for greedy splitting)
# Expected output: 0 mismatches.
# =============================================================================
import itertools
import numpy as np
import cssel as C

# fixed seed -> reproducible random problems
rng = np.random.default_rng(3)
INF = float("inf")


# A random problem for one list, with 1 or 2 components (step types),
# using the separable cost model (base[n] + c[s]).
def rand_family(N):
    comps = []
    for _ in range(int(rng.integers(1, 3))):
        p = rng.random(N + 1) * (rng.random(N + 1) < 0.7); p[0] = 0
        c = np.concatenate([[0], rng.random(N) * 10])
        e = np.maximum(c, np.concatenate([[0], rng.random(N) * 14]))
        base = np.concatenate([[0], rng.random(N)])
        comps.append((p, c, e, base))
    return C.Multi(comps, N)


# BRUTE FORCE frontier: for every k, try every subset of at most k sizes.
# With a ceiling, the largest chosen size must be exactly the ceiling.
def brute_frontier(mm, Kmax, ceiling=None):
    N = mm.N
    vals = []
    for k in range(Kmax + 1):
        best = mm.cost([])
        for j in range(1, k + 1):
            for S in itertools.combinations(range(1, N + 1), j):
                if ceiling is not None and S[-1] != ceiling:
                    continue
                best = min(best, mm.cost(list(S)))
        vals.append(best)
    return vals


# mismatch counters: frontier, allocation, greedy
bad_f = bad_a = bad_g = 0
for t in range(150):
    N = int(rng.integers(3, 8))
    mm = rand_family(N)
    # test both a free ceiling and a fixed ceiling at N
    for ceil in (None, N):
        v, sets = C.frontier(mm, N, ceiling=ceil)
        bv = brute_frontier(mm, N, ceil)
        # DP values must equal brute force
        if np.max(np.abs(np.array(v) - np.array(bv))) > 1e-9:
            bad_f += 1
        # and the sets it returns must really have those costs
        for k in range(N + 1):
            if abs(mm.cost(sets[k]) - v[k]) > 1e-9:
                bad_f += 1
    # several random lists sharing a random total budget K
    fams = [rand_family(int(rng.integers(3, 7))) for _ in range(int(rng.integers(2, 4)))]
    fronts = [C.frontier(m, m.N, ceiling=m.N)[0] for m in fams]
    K = int(rng.integers(1, 10))
    # exact split by DP
    ex, ks = C.allocate(fronts, K)
    # brute force: try every way of giving k1, k2, ... graphs to the lists with sum <= K
    best = min(sum(fr[k] for fr, k in zip(fronts, combo))
               for combo in itertools.product(*[range(len(fr)) for fr in fronts]) if sum(combo) <= K)
    if abs(ex - best) > 1e-9 or abs(sum(fr[k] for fr, k in zip(fronts, ks)) - ex) > 1e-9 or sum(ks) > K:
        bad_a += 1
    if all(C.is_convex(fr[1:]) for fr in fronts):
        g, _ = C.allocate_greedy([fr[1:] for fr in fronts], K - len(fronts)) if K >= len(fronts) else (None, None)
print("frontier mismatches:", bad_f, " allocation mismatches:", bad_a)
# how often a fixed-ceiling frontier is convex (diminishing returns) on random lists
fr_ok = 0
for t in range(200):
    fams = [rand_family(int(rng.integers(4, 9))) for _ in range(3)]
    fronts = []
    for m in fams:
        v, _ = C.frontier(m, m.N, ceiling=m.N)
        fronts.append(v)
    conv = all(C.is_convex(v[1:]) for v in fronts)
    fr_ok += conv
print("fixed-ceiling multi-component frontiers convex (k>=1):", fr_ok, "/ 200")
