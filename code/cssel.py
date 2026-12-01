"""Capture-set selection (CSS): choose which static shapes to pre-capture.

Problem.  Shapes are integers n = 1..N (tokens per engine step).  A workload
puts mass p[n] on shape n.  Capturing shape s costs memory m[s] and lets every
step of size n <= s run as a graph replay of cost c[s] (padding n up to s).
Steps larger than the largest captured shape run eagerly at cost e[n].
Choose S (|S| <= K, or sum m[s] <= M) minimising expected step cost

    C(S) = sum_n p[n] * ( c[succ_S(n)]  if n <= max S  else e[n] ).

All arrays are 1-indexed numpy arrays of length N+1 (index 0 unused).

Key facts used here (proved in the paper):
  * Replacing c by its suffix minimum chat[s] = min_{t>=s} c[t] does not change
    the optimum (a captured shape dominated by a larger, cheaper one is useless).
  * With chat non-decreasing the segment cost w(i,j) = (F[j]-F[i]) * chat[j]
    is Monge, so each DP layer is a totally-monotone row-minima problem
    (SMAWK, O(N) per layer, O(KN) total) and OPT(K) is convex in K
    (Lagrangian / WQS search gives the whole Pareto frontier).
  * With a memory budget the problem is weakly NP-hard (reduction from 0/1
    knapsack); `solve_budget` is the pseudo-polynomial exact DP.
"""
from __future__ import annotations

import math
import numpy as np

INF = float("inf")


# ----------------------------------------------------------------------------
# instance helpers
# ----------------------------------------------------------------------------
class Instance:
    def __init__(self, p, c, e=None, m=None):
        p = np.asarray(p, dtype=float)
        self.N = len(p) - 1
        self.p = p.copy()
        self.p[0] = 0.0
        self.c = np.asarray(c, dtype=float)
        self.e = np.full(self.N + 1, INF) if e is None else np.asarray(e, dtype=float)
        self.m = np.ones(self.N + 1) if m is None else np.asarray(m, dtype=float)
        # suffix minimum of c and where it is attained
        self.chat = self.c.copy()
        self.arg = np.arange(self.N + 1)
        for s in range(self.N - 1, 0, -1):
            if self.chat[s + 1] <= self.chat[s]:
                self.chat[s] = self.chat[s + 1]
                self.arg[s] = self.arg[s + 1]
        self.F = np.concatenate([[0.0], np.cumsum(self.p[1:])])           # F[j] = sum_{n<=j} p
        pe = np.where(self.p[1:] > 0, self.p[1:] * self.e[1:], 0.0)
        self.tail = np.concatenate([np.cumsum(pe[::-1])[::-1], [0.0]])     # tail[j] = sum_{n>j} p e
        # tail index: tail[j] for j in 0..N  -> sum over n=j+1..N
        self.tail = np.concatenate([self.tail, [0.0]])[: self.N + 1]
        # if j is the last chosen (suffix-min) shape, the real graph arg[j] >= j
        # also serves shapes j+1..arg[j]; everything above runs eagerly.
        idx = np.arange(self.N + 1)
        self.tail_eff = (self.F[self.arg] - self.F[idx]) * self.chat + self.tail[self.arg]
        self.tail_eff[0] = self.tail[0]

    def w(self, i, j):
        """cost of serving shapes i+1..j with the graph for j (suffix-min cost)."""
        return (self.F[j] - self.F[i]) * self.chat[j]

    def realize(self, S):
        """map a solution over chat back to real shapes to capture."""
        return sorted({int(self.arg[s]) for s in S})


def cost(inst: Instance, S, dispatch="smallest"):
    """expected step cost of capture set S (real latencies, real dispatch)."""
    S = sorted(set(int(s) for s in S if 1 <= s <= inst.N))
    tot = 0.0
    if not S:
        return float(np.nansum(inst.p[1:] * inst.e[1:]))
    j = 0
    cs = inst.c[S]
    if dispatch == "best":
        best = np.minimum.accumulate(cs[::-1])[::-1]
    else:
        best = cs
    for n in range(1, inst.N + 1):
        if inst.p[n] == 0:
            continue
        while j < len(S) and S[j] < n:
            j += 1
        tot += inst.p[n] * (best[j] if j < len(S) else inst.e[n])
    return tot


def padding_waste(inst: Instance, S):
    """expected padded slots per step (shape-only metric)."""
    S = sorted(S)
    tot = 0.0
    j = 0
    for n in range(1, inst.N + 1):
        while j < len(S) and S[j] < n:
            j += 1
        if j < len(S):
            tot += inst.p[n] * (S[j] - n)
    return tot


# ----------------------------------------------------------------------------
# exact algorithms for the cardinality-constrained problem
# ----------------------------------------------------------------------------
def _layer_naive(inst, prev):
    N = inst.N
    cur = np.full(N + 1, INF)
    arg = np.zeros(N + 1, dtype=int)
    for j in range(1, N + 1):
        i = np.arange(0, j)
        v = prev[:j] + (inst.F[j] - inst.F[:j]) * inst.chat[j]
        k = int(np.argmin(v))
        cur[j], arg[j] = v[k], k
    return cur, arg


def _layer_dc(inst, prev):
    """divide-and-conquer optimisation (valid because w is Monge)."""
    N = inst.N
    cur = np.full(N + 1, INF)
    arg = np.zeros(N + 1, dtype=int)
    F, ch = inst.F, inst.chat
    stack = [(1, N, 0, N - 1)]
    while stack:
        lo, hi, olo, ohi = stack.pop()
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        r = np.arange(olo, min(mid - 1, ohi) + 1)
        v = prev[r] + (F[mid] - F[r]) * ch[mid]
        k = int(np.argmin(v))
        cur[mid], arg[mid] = v[k], int(r[k])
        stack.append((lo, mid - 1, olo, arg[mid]))
        stack.append((mid + 1, hi, arg[mid], ohi))
    return cur, arg


def _smawk(rows, cols, f):
    """row minima of a totally monotone matrix given by lookup f(r, c)."""
    result = {}

    def rec(rows, cols):
        if not rows:
            return
        stack = []
        for c in cols:
            while stack:
                r = rows[len(stack) - 1]
                if f(r, stack[-1]) <= f(r, c):
                    break
                stack.pop()
            if len(stack) < len(rows):
                stack.append(c)
        odd = rows[1::2]
        rec(odd, stack)
        idx = {c: k for k, c in enumerate(stack)}
        begin = 0
        for k in range(0, len(rows), 2):
            r = rows[k]
            end = idx[result[rows[k + 1]]] if k + 1 < len(rows) else len(stack) - 1
            best, bc = INF, stack[begin]
            for t in range(begin, end + 1):
                v = f(r, stack[t])
                if v < best:
                    best, bc = v, stack[t]
            result[r] = bc
            begin = end
    rec(list(rows), list(cols))
    return result


def _layer_smawk(inst, prev):
    N = inst.N
    F, ch = inst.F, inst.chat

    def f(j, i):
        if i >= j:
            return INF + 0.0 if False else 1e300 + (i - j)  # keep total monotonicity
        return prev[i] + (F[j] - F[i]) * ch[j]
    res = _smawk(list(range(1, N + 1)), list(range(0, N)), f)
    cur = np.full(N + 1, INF)
    arg = np.zeros(N + 1, dtype=int)
    for j, i in res.items():
        cur[j], arg[j] = f(j, i), i
    return cur, arg


def solve_k(inst: Instance, K: int, method="dc", return_all=False):
    """min C(S) over |S| <= K.  Returns (cost, S_real) or per-k list."""
    layer = {"naive": _layer_naive, "dc": _layer_dc, "smawk": _layer_smawk}[method]
    N = inst.N
    prev = np.full(N + 1, INF)                   # exact-(k-1) layer
    prev[0] = 0.0
    args = []
    outs = []
    best = (float(inst.tail[0]), [])             # K = 0: everything eager
    for k in range(1, min(K, N) + 1):
        cur, arg = layer(inst, prev)             # exact-k layer, last shape j
        cur[0] = INF
        args.append(arg)
        tot = cur + inst.tail_eff                # shapes above arg[j] run eagerly
        j = int(np.argmin(tot[1:])) + 1
        if tot[j] < best[0] - 1e-15:
            best = (float(tot[j]), _backtrack(args, j, k))
        outs.append((best[0], inst.realize(best[1])))
        prev = cur
        prev[0] = INF
    if return_all:
        return outs
    return best[0], inst.realize(best[1])


def _backtrack(args, j, k):
    S = []
    while k > 0 and j > 0:
        S.append(j)
        j = args[k - 1][j]
        k -= 1
    return sorted(S)


def solve_k_simple(inst: Instance, K: int):
    """reference O(K N^2) DP, exact, used to verify the fast versions."""
    N = inst.N
    f = np.full((K + 1, N + 1), INF)
    b = np.zeros((K + 1, N + 1), dtype=int)
    f[0, 0] = 0.0
    for k in range(1, K + 1):
        for j in range(1, N + 1):
            v = f[k - 1, :j] + (inst.F[j] - inst.F[:j]) * inst.chat[j]
            i = int(np.argmin(v))
            f[k, j], b[k, j] = v[i], i
    best, bk, bj = inst.tail[0], 0, 0
    for k in range(1, K + 1):
        for j in range(1, N + 1):
            if f[k, j] + inst.tail_eff[j] < best - 1e-12:
                best, bk, bj = f[k, j] + inst.tail_eff[j], k, j
    S = []
    while bk > 0 and bj > 0:
        S.append(bj)
        bj = b[bk, bj]
        bk -= 1
    return best, inst.realize(sorted(S))


# ----------------------------------------------------------------------------
# Lagrangian (penalised) version: min C(S) + lam * sum m[s]
# ----------------------------------------------------------------------------
def solve_penalized(inst: Instance, lam: float, weights=None):
    """O(N^2) (vectorised) DP for min C(S) + lam*sum_{s in S} m[s]."""
    N = inst.N
    mm = inst.m if weights is None else weights
    g = np.full(N + 1, INF)
    b = np.zeros(N + 1, dtype=int)
    g[0] = 0.0
    for j in range(1, N + 1):
        v = g[:j] + (inst.F[j] - inst.F[:j]) * inst.chat[j]
        i = int(np.argmin(v))
        g[j], b[j] = v[i] + lam * mm[inst.arg[j]], i
    tot = g + inst.tail_eff
    tot[0] = inst.tail[0]
    j = int(np.argmin(tot))
    S = []
    while j > 0:
        S.append(j)
        j = b[j]
    S = sorted(S)
    return float(cost(inst, inst.realize(S))), inst.realize(S)


def pareto_frontier(inst: Instance, Kmax: int):
    """OPT(K) for K = 1..Kmax via one run of the layered DP."""
    return solve_k(inst, Kmax, return_all=True)


# ----------------------------------------------------------------------------
# memory budget (weakly NP-hard): pseudo-polynomial DP on discretised memory
# ----------------------------------------------------------------------------
def solve_budget(inst: Instance, M: float, grain: float):
    """min C(S) s.t. sum m[s] <= M (smallest-fit dispatch).  Memory is
    discretised to `grain` units (rounded up, so the result is feasible).
    Works on the raw curve c: with heterogeneous m the suffix-min reduction
    is no longer valid (a dominated but cheap-to-store shape can be optimal)."""
    N = inst.N
    B = int(math.floor(M / grain + 1e-9))
    wt = np.ceil(inst.m / grain - 1e-9).astype(int)
    g = np.full((N + 1, B + 1), INF)
    back = np.zeros((N + 1, B + 1), dtype=int)
    g[0, :] = 0.0
    for j in range(1, N + 1):
        wj = wt[j]
        if wj > B:
            continue
        seg = (inst.F[j] - inst.F[:j]) * inst.c[j]                # over i
        cand = g[:j, : B + 1 - wj] + seg[:, None]                  # g[j,u]=min_i g[i,u-wj]+seg
        ii = np.argmin(cand, axis=0)
        g[j, wj:] = cand[ii, np.arange(B + 1 - wj)]
        back[j, wj:] = ii
    tot = g[:, B] + inst.tail
    tot[0] = inst.tail[0]
    j = int(np.argmin(tot))
    S, u = [], B
    while j > 0:
        S.append(j)
        i = back[j, u]
        u -= wt[j]
        j = i
    S = sorted(S)
    return float(cost(inst, S)), S


# ----------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------
def vllm_default(maxsz=512):
    s = [x for x in [1, 2, 4] if x <= maxsz]
    s += list(range(8, min(maxsz + 1, 256), 8))
    s += list(range(256, maxsz + 1, 16))
    return sorted(set(s))


def pow2(maxsz):
    s, x = [], 1
    while x < maxsz:
        s.append(x)
        x *= 2
    return sorted(set(s + [maxsz]))


def uniform(K, maxsz):
    return sorted({max(1, round(maxsz * (i + 1) / K)) for i in range(K)})


def geometric(K, maxsz):
    if K == 1:
        return [maxsz]
    r = maxsz ** (1.0 / (K - 1))
    return sorted({max(1, min(maxsz, round(r ** i))) for i in range(K)} | {maxsz})


def trtllm_x2(maxsz):
    s = [1, 2, 4] + list(range(8, 129, 8))
    x = 256
    while x <= maxsz:
        s.append(x)
        x *= 2
    return sorted({v for v in s if v <= maxsz} | {maxsz})


def quantile_sets(inst: Instance, K, maxsz):
    """shapes at equal-probability quantiles of the workload (+ max)."""
    F = inst.F[: maxsz + 1] / max(inst.F[maxsz], 1e-30)
    S = set()
    for q in range(1, K):
        S.add(int(np.searchsorted(F, q / K)) or 1)
    S.add(maxsz)
    return sorted(S)


def lloyd_buckets(inst: Instance, K, maxsz, iters=50):
    """BucketServe-style: alternate boundaries <- conditional means.  Here the
    boundary of each bucket is its max shape (needed for padding)."""
    S = quantile_sets(inst, K, maxsz)
    for _ in range(iters):
        groups, lo = [], 0
        for s in S:
            groups.append((lo, s))
            lo = s
        mids = []
        for lo_, hi_ in groups:
            n = np.arange(lo_ + 1, hi_ + 1)
            w = inst.p[lo_ + 1: hi_ + 1]
            mids.append(float((n * w).sum() / w.sum()) if w.sum() > 0 else (lo_ + hi_) / 2)
        newS = sorted({int(math.ceil((mids[i] + mids[i + 1]) / 2)) for i in range(len(mids) - 1)} | {maxsz})
        if newS == S:
            break
        S = newS
    return S


def greedy_add(inst: Instance, K, maxsz):
    """start from {maxsz}; repeatedly add the shape with best marginal gain."""
    S = [maxsz]
    while len(S) < K:
        base = cost(inst, S)
        best, bs = 0.0, None
        for s in range(1, maxsz):
            if s in S:
                continue
            g = base - cost(inst, S + [s])
            if g > best:
                best, bs = g, s
        if bs is None:
            break
        S.append(bs)
    return sorted(S)


def topk_frequent(inst: Instance, K, maxsz):
    """capture the K-1 most frequent shapes plus the max."""
    order = np.argsort(-inst.p[1: maxsz + 1]) + 1
    return sorted(set(order[: K - 1].tolist()) | {maxsz})


# ----------------------------------------------------------------------------
# multi-component instances (vLLM: one capture list serves FULL decode graphs
# and PIECEWISE mixed-batch graphs, each with its own latency curve and mass)
# ----------------------------------------------------------------------------
class Multi:
    """components: list of (p, c, e) arrays over n = 0..N (index 0 unused).
    Cost of S: sum_comp sum_n p[n] * (c[succ_S(n)] if n <= max S else e[n])."""

    def __init__(self, comps, N, cand=None):
        # each component: (p, c, e) or (p, c, e, base); a covered shape n served by graph s
        # costs base[n] + c[s] (separable padded-cost model), an uncovered one costs e[n].
        self.N = N
        self.comps = []
        for comp in comps:
            p, c, e = (np.asarray(x, float) for x in comp[:3])
            base = np.asarray(comp[3], float) if len(comp) > 3 else np.zeros(N + 1)
            self.comps.append((p, c, e, base))
        self.cand = np.arange(1, N + 1) if cand is None else np.asarray(sorted(cand))
        self.F = [np.concatenate([[0.0], np.cumsum(p[1:])]) for p, _, _, _ in self.comps]
        self.B = [np.concatenate([[0.0], np.cumsum(np.where(p[1:] > 0, p[1:] * b[1:], 0.0))])
                  for p, _, _, b in self.comps]
        self.tail = []
        for p, c, e, _ in self.comps:
            pe = np.where(p[1:] > 0, p[1:] * e[1:], 0.0)
            t = np.concatenate([np.cumsum(pe[::-1])[::-1], [0.0]])
            self.tail.append(t)          # tail[j] = sum_{n>j} p e   (j = 0..N)

    def seg(self, i, j):
        """vector over i (array) of cost of shapes i+1..j served by graph j."""
        return sum((F[j] - F[i]) * c[j] + (B[j] - B[i]) for F, B, (_, c, _, _) in zip(self.F, self.B, self.comps))

    def tail_at(self, j):
        return sum(t[j] for t in self.tail)

    def cost(self, S):
        S = sorted(set(int(s) for s in S if 1 <= s <= self.N))
        tot = 0.0
        prev = 0
        for s in S:
            tot += float(self.seg(np.array([prev]), s)[0])
            prev = s
        return tot + self.tail_at(prev)

    def breakdown(self, S):
        S = sorted(set(S))
        out = []
        for F, Bp, (p, c, e, b), t in zip(self.F, self.B, self.comps, self.tail):
            tot, prev = 0.0, 0
            for s in S:
                tot += (F[s] - F[prev]) * c[s] + (Bp[s] - Bp[prev])
                prev = s
            out.append(tot + t[prev])
        return out

    def solve(self, K, return_all=False):
        """exact O(K * |cand|^2) layered DP (no Monge assumption)."""
        cand = self.cand
        L = len(cand)
        idx = np.concatenate([[0], cand])                 # position 0 = "nothing yet"
        prev = np.full(L + 1, INF); prev[0] = 0.0
        best = (self.tail_at(0), [])
        args, outs = [], []
        tails = np.array([self.tail_at(int(x)) for x in idx])
        for k in range(1, min(K, L) + 1):
            cur = np.full(L + 1, INF)
            arg = np.zeros(L + 1, dtype=int)
            for q in range(1, L + 1):
                j = int(idx[q])
                v = prev[:q] + self.seg(idx[:q], j)
                a = int(np.argmin(v))
                cur[q], arg[q] = v[a], a
            args.append(arg)
            tot = cur + tails
            q = int(np.argmin(tot[1:])) + 1
            if tot[q] < best[0] - 1e-12:
                S, qq, kk = [], q, k
                while kk > 0 and qq > 0:
                    S.append(int(idx[qq])); qq = args[kk - 1][qq]; kk -= 1
                best = (float(tot[q]), sorted(S))
            outs.append(best)
            prev = cur
        return outs if return_all else best

    def solve_budget(self, M, mem, grain):
        """min cost s.t. sum mem[s] <= M (pseudo-polynomial; exact up to grain)."""
        cand = self.cand
        L = len(cand)
        idx = np.concatenate([[0], cand])
        B = int(math.floor(M / grain + 1e-9))
        wt = np.ceil(np.asarray(mem, float) / grain - 1e-9).astype(int)
        g = np.full((L + 1, B + 1), INF); g[0, :] = 0.0
        back = np.zeros((L + 1, B + 1), dtype=int)
        for q in range(1, L + 1):
            j = int(idx[q]); wj = wt[j]
            if wj > B:
                continue
            seg = self.seg(idx[:q], j)
            cand_ = g[:q, : B + 1 - wj] + seg[:, None]
            ii = np.argmin(cand_, axis=0)
            g[q, wj:] = cand_[ii, np.arange(B + 1 - wj)]
            back[q, wj:] = ii
        tails = np.array([self.tail_at(int(x)) for x in idx])
        tot = g[:, B] + tails
        q = int(np.argmin(tot))
        S, u = [], B
        while q > 0:
            S.append(int(idx[q])); i = back[q, u]; u -= wt[int(idx[q])]; q = i
        return float(tot.min()), sorted(S)

    def greedy_add(self, K, start=None):
        S = list(start or [])
        while len(S) < K:
            base = self.cost(S)
            best, bs = 0.0, None
            for s in self.cand:
                s = int(s)
                if s in S:
                    continue
                g = base - self.cost(S + [s])
                if g > best + 1e-15:
                    best, bs = g, s
            if bs is None:
                break
            S.append(bs)
        return sorted(S)


# ----------------------------------------------------------------------------
# split capture grids (vLLM >= 0.34): one CSS instance per graph family
# (decode request counts, prefill token counts, ...), coupled only by a budget.
# ----------------------------------------------------------------------------
def frontier(mm: "Multi", Kmax: int, ceiling=None):
    """OPT(k), k = 0..Kmax, for one family (exact layered DP, any per-item costs).
    values[k] = min cost with at most k graphs; with `ceiling`, any non-empty set must
    contain the ceiling as its largest shape (shapes above it run eagerly), which makes
    the frontier convex for Monge families. Returns (values, sets)."""
    cand = mm.cand if ceiling is None else mm.cand[mm.cand <= ceiling]
    if ceiling is not None:
        assert int(cand[-1]) == int(ceiling), "ceiling must be a candidate shape"
    L = len(cand)
    idx = np.concatenate([[0], cand])
    tails = np.array([mm.tail_at(int(x)) for x in idx])
    prev = np.full(L + 1, INF); prev[0] = 0.0
    best = (float(mm.tail_at(0)), [])
    vals, sets, args = [best[0]], [[]], []
    for k in range(1, min(Kmax, L) + 1):
        cur = np.full(L + 1, INF); arg = np.zeros(L + 1, dtype=int)
        for q in range(1, L + 1):
            v = prev[:q] + mm.seg(idx[:q], int(idx[q]))
            a = int(np.argmin(v)); cur[q], arg[q] = v[a], a
        args.append(arg)
        tot = cur + tails
        q = (int(np.argmin(tot[1:])) + 1) if ceiling is None else L
        if tot[q] < best[0] - 1e-12:
            S, qq, kk = [], q, k
            while kk > 0 and qq > 0:
                S.append(int(idx[qq])); qq = args[kk - 1][qq]; kk -= 1
            best = (float(tot[q]), sorted(S))
        vals.append(best[0]); sets.append(best[1])
        prev = cur
    while len(vals) <= Kmax:
        vals.append(vals[-1]); sets.append(sets[-1])
    return np.array(vals), sets


def is_convex(vals, tol=1e-9):
    v = [x for x in vals if x < INF]
    return all(v[i - 1] - v[i] >= v[i] - v[i + 1] - tol * max(1.0, abs(v[i])) for i in range(1, len(v) - 1))


def allocate(fronts, K, weights=None):
    """Split a budget of K graphs (or K units, with integer per-graph `weights`) across
    families with frontiers fronts[f][k] (min cost with at most k graphs). Exact DP over
    (family, units used), O(F K^2). Returns (cost, per-family counts)."""
    F = len(fronts)
    w = [1] * F if weights is None else [int(x) for x in weights]
    dp = np.full((F + 1, K + 1), INF); dp[0, 0] = 0.0
    arg = np.zeros((F + 1, K + 1), dtype=int)
    for f in range(F):
        fr = np.asarray(fronts[f], float)
        for u in range(K + 1):
            if dp[f, u] == INF:
                continue
            for k in range(min(len(fr) - 1, (K - u) // w[f]) + 1):
                v, t = dp[f, u] + fr[k], u + k * w[f]
                if v < dp[f + 1, t]:
                    dp[f + 1, t], arg[f + 1, t] = v, k
    t = int(np.argmin(dp[F])); cost = float(dp[F, t])
    counts = [0] * F
    for f in range(F, 0, -1):
        k = int(arg[f, t]); counts[f - 1] = k; t -= k * w[f - 1]
    return cost, counts


def allocate_greedy(fronts, K):
    """Greedy: give each next graph to the family with the largest marginal gain.
    Optimal when every frontier is convex (separable convex resource allocation)."""
    k = [0] * len(fronts)
    for _ in range(K):
        gains = [(fr[k[i]] - fr[k[i] + 1]) if k[i] + 1 < len(fr) else -INF for i, fr in enumerate(fronts)]
        i = int(np.argmax(gains))
        if gains[i] <= 0:
            break
        k[i] += 1
    return float(sum(fr[k[i]] for i, fr in enumerate(fronts))), k


def priced(fronts, lams):
    """min sum_f OPT_f(k_f) + lam_f * k_f: separable, one argmin per family."""
    ks = [int(np.argmin(np.asarray(fr) + lam * np.arange(len(fr)))) for fr, lam in zip(fronts, lams)]
    return float(sum(fr[k] for fr, k in zip(fronts, ks))), ks
