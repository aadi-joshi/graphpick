"""Verify the fast CSS solvers against brute force on random instances."""
import itertools, random, time
import numpy as np
import cssel as C

rng = np.random.default_rng(0)
bad = 0
for trial in range(300):
    N = int(rng.integers(3, 11))
    p = np.concatenate([[0], rng.random(N) * (rng.random(N) < 0.7)])
    c = np.concatenate([[0], np.sort(rng.random(N)) * 10 + (rng.random(N) * 3 if trial % 2 else 0)])  # odd: non-monotone
    e = np.concatenate([[0], c[1:] + rng.random(N) * 5])
    m = np.concatenate([[0], rng.integers(1, 5, N)]).astype(float)
    inst = C.Instance(p, c, e, m)
    for K in range(1, N + 1):
        bf = min(C.cost(inst, S, dispatch="best") for r in range(0, K + 1)
                 for S in itertools.combinations(range(1, N + 1), r))
        for meth in ("naive", "dc", "smawk"):
            v, S = C.solve_k(inst, K, method=meth)
            real = C.cost(inst, S)
            if abs(v - bf) > 1e-9 or abs(real - bf) > 1e-9 or len(S) > K:
                bad += 1
                print("MISMATCH", meth, trial, K, v, real, bf, S)
        v2, S2 = C.solve_k_simple(inst, K)
        if abs(v2 - bf) > 1e-9:
            bad += 1; print("MISMATCH simple", trial, K, v2, bf)
    M = float(rng.integers(1, 10))
    bfb = min(C.cost(inst, S) for r in range(0, N + 1)
              for S in itertools.combinations(range(1, N + 1), r) if sum(m[list(S)]) <= M)
    vb, Sb = C.solve_budget(inst, M, 1.0)
    if abs(vb - bfb) > 1e-9 or sum(m[Sb]) > M:
        bad += 1; print("MISMATCH budget", trial, vb, bfb, Sb)
print("brute-force checks done, mismatches =", bad)

# convexity of OPT(K) (Monge => convex) on a realistic-size random instance
N = 512
p = np.concatenate([[0], rng.gamma(0.6, 1, N)])
c = np.concatenate([[0], np.cumsum(rng.random(N) * 0.01) + 3 + 0.5 * (np.arange(1, N + 1) % 64 == 1)])
inst = C.Instance(p, c, c * 3)
fr = C.pareto_frontier(inst, 64)
vals = np.array([v for v, _ in fr])
d2 = vals[:-2] - 2 * vals[1:-1] + vals[2:]
print("min second difference (>= -eps means convex):", d2.min())
for meth in ("naive", "dc", "smawk"):
    t = time.time(); v, S = C.solve_k(inst, 16, method=meth); print(meth, round(v, 6), round(time.time() - t, 3), "s")
