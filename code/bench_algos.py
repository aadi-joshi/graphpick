"""Runtime of the exact CSS solvers vs N (shape-space size) and K."""
# PLAIN-LANGUAGE GUIDE: SPEED BENCHMARK of the three DP versions in cssel.py
#   naive = O(K N^2), dc = divide & conquer O(K N log N), smawk = O(K N)
# on growing problem sizes N = 256 ... 32768. Shows the complexity difference in practice
# (all three give the same answer; only the time differs). Output: res/bench_algos.json
import json, time
import numpy as np
import cssel as C

rng = np.random.default_rng(0)
out = []
for N in [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
    p = rng.gamma(0.6, 1, N + 1); p[0] = 0
    steps = (rng.random(N) < 16 / N) * rng.random(N) * 2
    c = np.concatenate([[0], np.cumsum(rng.random(N) * 0.002 + steps)]) + 3
    inst = C.Instance(p, c, c + 8)
    for K in [8, 32]:
        row = dict(N=N, K=K)
        for meth in ["naive", "dc", "smawk"]:
            if meth == "naive" and N > 4096: continue
            if meth == "smawk" and N > 16384: continue
            t = time.perf_counter(); v, S = C.solve_k(inst, K, method=meth); row[meth] = time.perf_counter() - t
            row["v_" + meth] = v
        t = time.perf_counter(); C.solve_penalized(inst, 0.01); row["lagr"] = time.perf_counter() - t
        print(row, flush=True)
        out.append(row)
json.dump(out, open("res/bench_algos.json", "w"), indent=1)
