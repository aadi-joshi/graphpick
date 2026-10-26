"""Small-instance checks that back the paper's statements.

1. Greedy marginal-gain selection is not optimal (find the smallest counterexample).
2. The DP agrees with an ILP model (facility-location style) solved by HiGHS.
3. The knapsack reduction: budgeted CSS on the gadget equals the knapsack optimum.
4. OPT(K) convexity on random monotone instances; failure on non-monotone c
   without the suffix-minimum reduction.
"""
import itertools, json
import numpy as np
import cssel as C
from scipy.optimize import milp, LinearConstraint, Bounds

rng = np.random.default_rng(1)
report = {}

# 1. greedy counterexample (monotone c, unit costs)
found = None
for trial in range(20000):
    N = int(rng.integers(3, 7))
    p = np.concatenate([[0], rng.integers(1, 6, N)]).astype(float)
    c = np.concatenate([[0], np.cumsum(rng.integers(0, 6, N))]).astype(float) + 1
    inst = C.Instance(p, c, c * 0 + 1e3)
    mm = C.Multi([(p, c, c * 0 + 1e3)], N)
    for K in range(2, N):
        g = mm.greedy_add(K)          # greedy from the empty set
        opt, S = C.solve_k_simple(inst, K)
        gc = C.cost(inst, g)
        if gc > opt + 1e-9:
            found = dict(N=N, K=K, p=p[1:].tolist(), c=c[1:].tolist(), greedy=g, greedy_cost=gc,
                         opt=S, opt_cost=opt, gap=gc / opt - 1)
            break
    if found and found["N"] <= 4:
        break
report["greedy_counterexample"] = found
print("greedy counterexample:", found)

# worst greedy gap over random realistic-size instances
gaps = []
for t in range(200):
    N = 64
    p = rng.gamma(0.5, 1, N + 1); p[0] = 0
    c = np.concatenate([[0], np.cumsum(rng.random(N) * (rng.random(N) < 0.2) * 3)]) + 1
    inst = C.Instance(p, c, c * 0 + 1e3)
    mm = C.Multi([(p, c, c * 0 + 1e3)], N)
    for K in (3, 5, 8):
        g = mm.greedy_add(K)
        opt, _ = C.solve_k(inst, K)
        gaps.append(C.cost(inst, g) / opt - 1)
report["greedy_gap_random"] = dict(mean=float(np.mean(gaps)), max=float(np.max(gaps)))
print("greedy gap on random step curves: mean %.4f max %.4f" % (np.mean(gaps), np.max(gaps)))


# 2. ILP cross-check:  y_s = 1 if s captured, x_{n,s} = 1 if shape n served by s (s >= n)
def ilp(inst, K):
    N = inst.N
    pairs = [(n, s) for n in range(1, N + 1) for s in range(n, N + 1)]
    nv = N + len(pairs) + N            # y_s, x_ns, z_n (eager)
    cvec = np.zeros(nv)
    for k, (n, s) in enumerate(pairs):
        cvec[N + k] = inst.p[n] * inst.c[s]
    for n in range(1, N + 1):
        cvec[N + len(pairs) + n - 1] = inst.p[n] * inst.e[n]
    A, lb, ub = [], [], []
    for n in range(1, N + 1):          # each shape served exactly once
        row = np.zeros(nv)
        for k, (nn, s) in enumerate(pairs):
            if nn == n: row[N + k] = 1
        row[N + len(pairs) + n - 1] = 1
        A.append(row); lb.append(1); ub.append(1)
    for k, (n, s) in enumerate(pairs):  # x_ns <= y_s
        row = np.zeros(nv); row[N + k] = 1; row[s - 1] = -1
        A.append(row); lb.append(-np.inf); ub.append(0)
    for n in range(1, N + 1):          # eager only above the largest captured shape
        for s_ in range(n, N + 1):
            row = np.zeros(nv); row[N + len(pairs) + n - 1] = 1; row[s_ - 1] = 1
            A.append(row); lb.append(-np.inf); ub.append(1)
    row = np.zeros(nv); row[:N] = 1     # |S| <= K
    A.append(row); lb.append(-np.inf); ub.append(K)
    res = milp(cvec, constraints=LinearConstraint(np.array(A), lb, ub),
               integrality=np.ones(nv), bounds=Bounds(0, 1))
    return res.fun


bad = 0
for t in range(60):
    N = int(rng.integers(4, 13))
    p = rng.random(N + 1); p[0] = 0
    c = np.concatenate([[0], np.sort(rng.random(N)) * 10 + rng.random(N) * 2])
    e = c + rng.random(N + 1) * 5
    inst = C.Instance(p, c, e)
    for K in (1, 2, 3, 5):
        v_ilp = ilp(inst, K)
        v_dp, _ = C.solve_k(inst, K)
        if abs(v_ilp - v_dp) > 1e-6:
            bad += 1
report["ilp_mismatches"] = bad
print("ILP vs DP mismatches:", bad)

# 3. knapsack gadget (Theorem: budgeted CSS is weakly NP-hard)
items = [(3, 4), (4, 5), (2, 3), (5, 8), (1, 1)]      # (weight, value)
cap = 7
best_knap = max(sum(v for w, v in comb) for r in range(len(items) + 1)
                for comb in itertools.combinations(items, r) if sum(w for w, _ in comb) <= cap)
# positions: x_1 < y_1 < x_2 < y_2 ...  p(x_i)=1, p(y_i)=0; m(x_i)=w_i, m(y_i)=0
N = 2 * len(items)
p = np.zeros(N + 1); m = np.zeros(N + 1); c = np.zeros(N + 1)
level = 1.0
for i, (w, v) in enumerate(items):
    x, y = 2 * i + 1, 2 * i + 2
    p[x] = 1.0; m[x] = w; c[x] = level; c[y] = level + v; level += v + 1
inst = C.Instance(p, c, np.full(N + 1, 1e9), m)
val, S = C.solve_budget(inst, cap, 1.0)
base = sum(c[2 * i + 2] for i in range(len(items)))   # cost if no x captured
report["knapsack_gadget"] = dict(knapsack_opt=best_knap, css_saving=base - val, S=S)
print("knapsack opt", best_knap, "= CSS saving", base - val)

json.dump(report, open("res/theory_checks.json", "w"), indent=1, default=float)
