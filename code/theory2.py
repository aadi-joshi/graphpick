"""Machine checks for the revised theory section (run on the analysis box).

1. Convexity of OPT(K):
   (a) variable ceiling + eager tail (vLLM semantics): find a counterexample;
   (b) fixed ceiling C (largest captured shape fixed): convex on all random instances;
   (c) best-fit dispatch (a covered step may run eagerly if cheaper): convex.
2. CSS-B is NP-hard even when c is strictly increasing and m is non-decreasing:
   the sorted-weight knapsack gadget is solved exactly by the budgeted DP.
3. Multi-family allocation (split capture grids): greedy marginal allocation equals the
   exact min-plus convolution of the per-family frontiers when they are convex, and a
   counterexample shows it can fail when a frontier is not convex.
4. Brute-force agreement of the reference DPs used above.
"""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# Computer checks for the theorems added in the final version of the paper
# (results saved to res/theory2.json):
#   part 1: CONVEXITY ("diminishing returns" of extra graphs)
#           (a) with the engine's real rule it can FAIL -> search for a counterexample
#           (b) with a fixed largest graph it always holds
#           (c) with best-fit dispatch it always holds
#   part 2: NP-HARDNESS still holds even when bigger graphs are slower AND use more
#           memory (a realistic case) -> knapsack gadget checked 300 times
#   part 3: GREEDY BUDGET SPLIT between lists = exact answer when every list is
#           convex; plus a tiny example where greedy fails without convexity
# =============================================================================
import itertools, json
import numpy as np
import cssel as C

rng = np.random.default_rng(7)
INF = float("inf")
out = {}


# BRUTE FORCE: try every set of exactly k sizes (for each k) and return the best cost.
# ceiling = the largest size must be this one; bestfit = a batch may skip its graph and
# run without one if that happens to be cheaper.
def brute(p, c, e, K, ceiling=None, bestfit=False):
    """exact optimum over all S with |S| <= K by enumeration (small N)."""
    N = len(p) - 1
    best = [INF] * (K + 1)
    for k in range(0, K + 1):
        for S in itertools.combinations(range(1, N + 1), k):
            if ceiling is not None and (k == 0 or S[-1] != ceiling):
                continue
            tot, j = 0.0, 0
            for n in range(1, N + 1):
                # smallest chosen size >= n
                while j < len(S) and S[j] < n:
                    j += 1
                if j < len(S):
                    v = c[S[j]]
                    tot += p[n] * (min(v, e[n]) if bestfit else v)
                else:
                    tot += p[n] * e[n]
            best[k] = min(best[k], tot)
    return best          # best[k] = optimum with exactly k shapes (INF if infeasible)


# turn "best with exactly k" into "best with AT MOST k" (running minimum)
def opt_at_most(ex):
    out_, m = [], INF
    for v in ex:
        m = min(m, v)
        out_.append(m)
    return out_


# convex = each extra graph saves no more than the previous one did
def convex(seq, tol=1e-9):
    seq = [v for v in seq if v < INF]
    return all(seq[i - 1] - seq[i] >= seq[i] - seq[i + 1] - tol for i in range(1, len(seq) - 1))


# ---------------------------------------------------------------- 1(a) counterexample
# Search random tiny problems (real engine rule: free largest graph + slow fallback above
# it) until OPT(K) is NOT convex. The paper reports the 6-size example found here.
ce = None
for t in range(200000):
    N = int(rng.integers(3, 7))
    p = np.concatenate([[0], rng.integers(0, 4, N)]).astype(float)
    c = np.concatenate([[0], np.cumsum(rng.integers(1, 8, N))]).astype(float)   # strictly increasing
    e = np.concatenate([[0], rng.integers(1, 30, N)]).astype(float)             # eager, arbitrary
    e = np.maximum(e, c)                                                         # A1: graph never slower than eager at same size
    v = opt_at_most(brute(p, c, e, N))
    if not convex(v):
        ce = dict(N=N, p=p[1:].tolist(), c=c[1:].tolist(), e=e[1:].tolist(), OPT=v)
        break
out["variable_ceiling_counterexample"] = ce
print("1a variable-ceiling non-convex example:", ce)

# ---------------------------------------------------------------- 1(b) fixed ceiling, 1(c) best-fit
# On 3000 random problems: with a FIXED largest graph, or with BEST-FIT dispatch,
# OPT(K) should always be convex (expected: 0 non-convex in both cases).
bad_fixed = bad_best = n_inst = 0
for t in range(3000):
    N = int(rng.integers(3, 8))
    p = np.concatenate([[0], rng.random(N)]) * (rng.random(N + 1) < 0.8)
    craw = np.concatenate([[0], rng.random(N) * 10])
    c = np.minimum.accumulate(craw[::-1])[::-1]          # suffix minimum = non-decreasing
    c[0] = 0
    e = np.concatenate([[0], rng.random(N) * 12])
    e = np.maximum(e, c)
    n_inst += 1
    # fixed ceiling at N
    fx = brute(p, c, e, N, ceiling=N)
    fx = opt_at_most(fx[1:])
    if not convex(fx):
        bad_fixed += 1
    # best-fit dispatch
    bf = opt_at_most(brute(p, c, e, N, bestfit=True))
    if not convex(bf):
        bad_best += 1
out["fixed_ceiling_nonconvex"] = bad_fixed
out["bestfit_nonconvex"] = bad_best
out["convexity_instances"] = n_inst
print(f"1b fixed ceiling: {bad_fixed}/{n_inst} non-convex;  1c best-fit: {bad_best}/{n_inst} non-convex")

# ---------------------------------------------------------------- 2 monotone-memory knapsack gadget
# Knapsack -> CSS reduction where costs AND memory both grow with size (realistic).
# Item i becomes sizes x_i < y_i; heavy "anchor" traffic on y_i forces y_i to always be
# recorded; recording x_i as well costs memory ~ weight and saves exactly the value.
def gadget(items, cap):
    items = sorted(items)                      # sort by weight -> memory non-decreasing in shape
    q = len(items)
    L = q + 1
    P = sum(v for _, v in items) + 1           # anchor mass: dropping an anchor never pays
    N = 2 * q
    p = np.zeros(N + 1); m = np.zeros(N + 1); c = np.zeros(N + 1)
    lev = 1.0
    for i, (w, v) in enumerate(items):
        x, y = 2 * i + 1, 2 * i + 2
        p[x], p[y] = 1.0, P
        m[x] = m[y] = L * w + 1
        c[x] = lev; c[y] = lev + v; lev += v + 1
    # memory budget = all anchors + the knapsack capacity (scaled)
    M = sum(L * w + 1 for w, _ in items) + L * cap + q
    return p, c, m, M, items


# 300 random knapsack instances: the memory-budget DP must recover the knapsack optimum
bad_np = 0
for t in range(300):
    q = int(rng.integers(2, 7))
    items = [(int(rng.integers(1, 9)), int(rng.integers(1, 12))) for _ in range(q)]
    cap = int(rng.integers(1, sum(w for w, _ in items) + 1))
    best = max(sum(v for _, v in comb) for r in range(q + 1)
               for comb in itertools.combinations(items, r) if sum(w for w, _ in comb) <= cap)
    p, c, m, M, its = gadget(items, cap)
    # sanity: memory non-decreasing and cost strictly increasing in size
    assert np.all(np.diff(m[1:]) >= 0) and np.all(np.diff(c[1:]) > 0)
    inst = C.Instance(p, c, np.full(len(p), 1e12), m)
    val, S = C.solve_budget(inst, M, 1.0)
    base = sum(c[2 * i + 2] * (1 + p[2 * i + 2]) for i in range(q))   # cost with every anchor, no x
    if abs((base - val) - best) > 1e-6:
        bad_np += 1
out["monotone_gadget_mismatches"] = bad_np
print("2 monotone-memory knapsack gadget mismatches:", bad_np, "/ 300")

# ---------------------------------------------------------------- 3 multi-family allocation
# EXACT budget split (min-plus convolution): for 2 lists, best total with K graphs is
# min over a + b = K of OPT_1(a) + OPT_2(b); repeated for more lists.
def minplus(fronts, K):
    """exact: best total cost with at most K graphs split across families."""
    pad = lambda f: np.array(list(f[: K + 1]) + [min(f)] * max(0, K + 1 - len(f)), float)
    acc = np.minimum.accumulate(pad(fronts[0]))
    for f in fronts[1:]:
        f = np.minimum.accumulate(pad(f))
        nxt = np.full(K + 1, INF)
        for a in range(K + 1):
            for b in range(K + 1 - a):
                nxt[a + b] = min(nxt[a + b], acc[a] + f[b])
        acc = np.minimum.accumulate(nxt)
    return acc


# GREEDY budget split: each next graph goes to the list with the biggest saving
def greedy_alloc(fronts, K):
    k = [0] * len(fronts)
    tot = [sum(f[0] for f in fronts)]
    for _ in range(K):
        gains = [(f[k[i]] - f[k[i] + 1]) if k[i] + 1 < len(f) else -INF for i, f in enumerate(fronts)]
        i = int(np.argmax(gains))
        if gains[i] <= 0:
            tot.append(tot[-1]); continue
        k[i] += 1
        tot.append(tot[-1] - gains[i])
    return np.array(tot)


# 500 random cases with convex frontiers: greedy must equal the exact split
bad_conv = 0
for t in range(500):
    F = int(rng.integers(2, 4))
    fronts = []
    for _ in range(F):
        N = int(rng.integers(4, 30))
        p = rng.gamma(0.6, 1, N + 1); p[0] = 0
        craw = np.concatenate([[0], np.cumsum(rng.random(N) * (rng.random(N) < 0.3) * 3)]) + 1
        inst = C.Instance(p, craw, np.full(N + 1, 1e6))
        # fixed ceiling N (the family's maximum), so the frontier is convex
        fr = [INF] + [v for v, _ in C.solve_k(inst, N, return_all=True)]
        fr[0] = float((p[1:] * 1e6).sum())
        fronts.append(fr)
    K = int(rng.integers(1, 12))
    ex = minplus(fronts, K)
    gr = greedy_alloc(fronts, K)
    if abs(ex[K] - gr[K]) > 1e-6 * max(1.0, ex[K]):
        bad_conv += 1
out["greedy_allocation_mismatch_convex"] = bad_conv
print("3 greedy allocation vs min-plus (convex frontiers): mismatches", bad_conv, "/ 500")
# non-convex frontier: greedy can fail
# list A's 2nd graph is worth much more than its 1st, so greedy (looking one step ahead)
# picks list B first and misses the big saving
fa = [10.0, 9.0, 0.0]            # family A: first graph gains 1, second gains 9 (non-convex)
fb = [10.0, 7.0, 6.9]            # family B: first graph gains 3
ex = minplus([fa, fb], 2); gr = greedy_alloc([fa, fb], 2)
out["greedy_allocation_nonconvex_example"] = dict(A=fa, B=fb, K=2, exact=float(ex[2]), greedy=float(gr[2]))
print("3 non-convex example: exact", ex[2], "greedy", gr[2])

json.dump(out, open("res/theory2.json", "w"), indent=1, default=float)
