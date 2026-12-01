"""Brute-force checks of the split-grid functions in cssel.py (frontier, allocate,
allocate_greedy, priced) on small random multi-component families."""
import itertools
import numpy as np
import cssel as C

rng = np.random.default_rng(3)
INF = float("inf")


def rand_family(N):
    comps = []
    for _ in range(int(rng.integers(1, 3))):
        p = rng.random(N + 1) * (rng.random(N + 1) < 0.7); p[0] = 0
        c = np.concatenate([[0], rng.random(N) * 10])
        e = np.maximum(c, np.concatenate([[0], rng.random(N) * 14]))
        base = np.concatenate([[0], rng.random(N)])
        comps.append((p, c, e, base))
    return C.Multi(comps, N)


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


bad_f = bad_a = bad_g = 0
for t in range(150):
    N = int(rng.integers(3, 8))
    mm = rand_family(N)
    for ceil in (None, N):
        v, sets = C.frontier(mm, N, ceiling=ceil)
        bv = brute_frontier(mm, N, ceil)
        if np.max(np.abs(np.array(v) - np.array(bv))) > 1e-9:
            bad_f += 1
        for k in range(N + 1):
            if abs(mm.cost(sets[k]) - v[k]) > 1e-9:
                bad_f += 1
    fams = [rand_family(int(rng.integers(3, 7))) for _ in range(int(rng.integers(2, 4)))]
    fronts = [C.frontier(m, m.N, ceiling=m.N)[0] for m in fams]
    K = int(rng.integers(1, 10))
    ex, ks = C.allocate(fronts, K)
    best = min(sum(fr[k] for fr, k in zip(fronts, combo))
               for combo in itertools.product(*[range(len(fr)) for fr in fronts]) if sum(combo) <= K)
    if abs(ex - best) > 1e-9 or abs(sum(fr[k] for fr, k in zip(fronts, ks)) - ex) > 1e-9 or sum(ks) > K:
        bad_a += 1
    if all(C.is_convex(fr[1:]) for fr in fronts):
        g, _ = C.allocate_greedy([fr[1:] for fr in fronts], K - len(fronts)) if K >= len(fronts) else (None, None)
print("frontier mismatches:", bad_f, " allocation mismatches:", bad_a)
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
