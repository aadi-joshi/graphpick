# PLAIN-LANGUAGE GUIDE: CORRECTNESS TEST for evaluate2.frontier_matrix (the DP for an
# arbitrary cost table H[n, s]). On 200 small random problems it compares the DP's answer
# for every k with brute force over all subsets. Expected output: 0 mismatches.
import itertools
import numpy as np
import evaluate2 as E
rng = np.random.default_rng(11)
bad = 0
for t in range(200):
    N = int(rng.integers(3, 8))
    p = rng.random(N + 1); p[0] = 0
    H = np.full((N + 1, N + 1), np.inf)
    for s in range(1, N + 1):
        H[1: s + 1, s] = rng.random(s) * 10
    e = rng.random(N + 1) * 12
    tail = np.array([sum(p[n] * e[n] for n in range(j + 1, N + 1)) for j in range(N + 1)])
    vals, sets = E.frontier_matrix(p, H, tail, list(range(1, N + 1)), N)
    # direct cost of a set S: each size n runs on the smallest chosen graph >= n
    def cost(S):
        S = sorted(S); tot = 0.0
        for n in range(1, N + 1):
            j = next((x for x in S if x >= n), None)
            tot += p[n] * (H[n, j] if j else e[n])
        return tot
    for k in range(N + 1):
        best = min([cost([])] + [cost(list(S)) for j in range(1, k + 1) for S in itertools.combinations(range(1, N + 1), j)])
        if abs(best - vals[k]) > 1e-9 or abs(cost(sets[k]) - vals[k]) > 1e-9:
            bad += 1
print("frontier_matrix mismatches:", bad)
