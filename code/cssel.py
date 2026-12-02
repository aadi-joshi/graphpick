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
# =============================================================================
# READ ME FIRST (plain-language guide to this file)
# -----------------------------------------------------------------------------
# This is the ALGORITHM file of GraphPick: every solver from the paper lives here.
# Everything else in code/ either measures data for it, calls it, or tests it.
#
# Vocabulary used in the comments below:
#   shape / size n   : a batch size (number of requests or tokens in one step)
#   p[n]             : how often a step of size n happens (the "histogram")
#   c[s]             : time of one step run on the recorded CUDA graph of size s
#   e[n]             : time of a step of size n with NO graph ("eager"/fallback)
#   S                : the capture set = the list of sizes we record as graphs
#   K                : the budget = at most K graphs
#   padding          : a batch of n runs on the smallest graph s >= n (s-n dummy slots)
#
# Map of the file (DAA syllabus unit in brackets):
#   Instance ........ prepares one problem: prefix sums + "dominance" cleaning (Unit I)
#   cost() .......... evaluates any set S directly (used to check answers)
#   _layer_naive .... one row of the DP table, plain O(N^2)            (Unit III)
#   _layer_dc ....... same row with divide & conquer, O(N log N)        (Unit II)
#   _smawk .......... same row in O(N) with the SMAWK algorithm         (Unit III)
#   solve_k ......... the full DP: fills K rows, then backtracks        (Unit III)
#   solve_k_simple .. the textbook DP table, easiest version to read    (Unit III)
#   solve_budget .... memory-limited version = knapsack-style DP        (Unit VI)
#   baselines ....... vLLM default, powers of two, uniform, greedy, ... (comparisons)
#   Multi ........... the model used on the real engine (separable padded cost)
#   frontier ........ best cost for every k = 0..K for one list          (Unit III)
#   allocate ........ split K between the decode and prefill lists (DP)  (Unit III)
#   allocate_greedy . same split done greedily (optimal if convex)       (Unit IV)
#   priced .......... "each graph has a price" version: how many graphs to keep
# =============================================================================
from __future__ import annotations

import math
import numpy as np

# "infinity": used as the starting value for "cost not reachable yet" in the DP tables
INF = float("inf")


# ----------------------------------------------------------------------------
# instance helpers
# ----------------------------------------------------------------------------
# One CSS problem instance. It stores the inputs and precomputes everything the
# DP needs so that the cost of any group of sizes can be found in O(1).
class Instance:
    def __init__(self, p, c, e=None, m=None):
        # p = histogram (how often each size occurs); index 0 is unused
        p = np.asarray(p, dtype=float)
        # N = largest possible size (e.g. 512)
        self.N = len(p) - 1
        self.p = p.copy()
        self.p[0] = 0.0
        # c = measured step time when size s has its own graph
        self.c = np.asarray(c, dtype=float)
        # e = step time without any graph; if not given, "infinitely slow" (must be covered)
        self.e = np.full(self.N + 1, INF) if e is None else np.asarray(e, dtype=float)
        # m = memory of each graph; default 1 per graph (i.e. just count graphs)
        self.m = np.ones(self.N + 1) if m is None else np.asarray(m, dtype=float)
        # suffix minimum of c and where it is attained
        # DOMINANCE LEMMA (paper, Unit I correctness proof): if a bigger graph is faster
        # than a smaller one, the smaller one is never worth recording. So we walk from
        # the right and replace c[s] by min(c[s], c[s+1], ..., c[N]). chat = "c hat".
        # arg[s] remembers WHICH real size gives that minimum (to map answers back).
        self.chat = self.c.copy()
        self.arg = np.arange(self.N + 1)
        for s in range(self.N - 1, 0, -1):
            if self.chat[s + 1] <= self.chat[s]:
                self.chat[s] = self.chat[s + 1]
                self.arg[s] = self.arg[s + 1]
        # PREFIX SUMS (Unit I trick): F[j] = p[1] + ... + p[j]. Then the total frequency
        # of any range i+1..j is F[j] - F[i], one subtraction instead of a loop.
        self.F = np.concatenate([[0.0], np.cumsum(self.p[1:])])           # F[j] = sum_{n<=j} p
        # tail[j] = total cost of all sizes ABOVE j running without a graph (the fallback).
        # Built as a SUFFIX sum of p[n]*e[n] (cumsum of the reversed array, reversed back).
        pe = np.where(self.p[1:] > 0, self.p[1:] * self.e[1:], 0.0)
        self.tail = np.concatenate([np.cumsum(pe[::-1])[::-1], [0.0]])     # tail[j] = sum_{n>j} p e
        # tail index: tail[j] for j in 0..N  -> sum over n=j+1..N
        self.tail = np.concatenate([self.tail, [0.0]])[: self.N + 1]
        # if j is the last chosen (suffix-min) shape, the real graph arg[j] >= j
        # also serves shapes j+1..arg[j]; everything above runs eagerly.
        # tail_eff[j] = what everything above the last chosen graph j costs, correctly
        # accounting for the fact that the real recorded graph may be slightly bigger.
        idx = np.arange(self.N + 1)
        self.tail_eff = (self.F[self.arg] - self.F[idx]) * self.chat + self.tail[self.arg]
        self.tail_eff[0] = self.tail[0]

    # Cost of ONE GROUP: sizes i+1..j all run on graph j.
    # = (how often those sizes occur) x (time of graph j). O(1) thanks to prefix sums.
    # This is the edge weight w(i, j) in the "shortest path" view of the problem.
    def w(self, i, j):
        """cost of serving shapes i+1..j with the graph for j (suffix-min cost)."""
        return (self.F[j] - self.F[i]) * self.chat[j]

    # The DP works on the cleaned curve; this converts its answer into the
    # real sizes to record (using arg[] from the dominance cleaning above).
    def realize(self, S):
        """map a solution over chat back to real shapes to capture."""
        return sorted({int(self.arg[s]) for s in S})


# Directly evaluates a capture set S: walk through every size n, find the graph it
# would run on, and add p[n] x (that graph's time, or the no-graph time).
# Slow but obviously correct, so it is used to CHECK the fast DP answers.
def cost(inst: Instance, S, dispatch="smallest"):
    """expected step cost of capture set S (real latencies, real dispatch)."""
    S = sorted(set(int(s) for s in S if 1 <= s <= inst.N))
    tot = 0.0
    # empty set: every step runs without a graph
    if not S:
        return float(np.nansum(inst.p[1:] * inst.e[1:]))
    # j points to the smallest recorded size >= n (moves right as n grows)
    j = 0
    cs = inst.c[S]
    # "best" dispatch: a batch may use ANY recorded graph >= n, so take the cheapest one;
    # "smallest" dispatch (what engines really do): use the smallest graph >= n.
    if dispatch == "best":
        best = np.minimum.accumulate(cs[::-1])[::-1]
    else:
        best = cs
    for n in range(1, inst.N + 1):
        if inst.p[n] == 0:
            continue
        # advance to the first recorded size that is >= n (smallest-fit rule)
        while j < len(S) and S[j] < n:
            j += 1
        # covered -> graph time; above the largest graph -> fallback time e[n]
        tot += inst.p[n] * (best[j] if j < len(S) else inst.e[n])
    return tot


# Average number of dummy (padded) slots per step for a set S. A simple "how much
# padding" metric, ignoring actual times. Used only for comparison tables.
def padding_waste(inst: Instance, S):
    """expected padded slots per step (shape-only metric)."""
    S = sorted(S)
    tot = 0.0
    j = 0
    for n in range(1, inst.N + 1):
        while j < len(S) and S[j] < n:
            j += 1
        if j < len(S):
            # a batch of n on graph S[j] carries S[j] - n padded slots
            tot += inst.p[n] * (S[j] - n)
    return tot


# ----------------------------------------------------------------------------
# exact algorithms for the cardinality-constrained problem
# ----------------------------------------------------------------------------
# The DP:  f_k(j) = min over i < j of  f_{k-1}(i) + w(i, j)
#   f_k(j) = cheapest way to cover sizes 1..j with k graphs, the last graph at j.
# Each "_layer_*" function computes ONE ROW of the table (row k) from the previous
# row (prev = row k-1). They give the same answer; they differ only in speed.
# They return cur (the new row) and arg (for every j, the best split i: used to backtrack).

# Plain version: for every column j, try every split i < j. O(N^2) per row.
def _layer_naive(inst, prev):
    N = inst.N
    cur = np.full(N + 1, INF)
    arg = np.zeros(N + 1, dtype=int)
    for j in range(1, N + 1):
        i = np.arange(0, j)
        # v[i] = f_{k-1}(i) + w(i, j) for every possible split i (vectorised with numpy)
        v = prev[:j] + (inst.F[j] - inst.F[:j]) * inst.chat[j]
        k = int(np.argmin(v))
        # keep the cheapest split and remember where it was
        cur[j], arg[j] = v[k], k
    return cur, arg


# DIVIDE & CONQUER version (Unit II). Because w is Monge (quadrangle inequality),
# the best split only moves RIGHT as j grows: opt(j) <= opt(j+1).
# So: solve the middle column, then the left half only needs splits <= opt(mid)
# and the right half only splits >= opt(mid). T(N) = 2T(N/2) + O(N) = O(N log N).
def _layer_dc(inst, prev):
    """divide-and-conquer optimisation (valid because w is Monge)."""
    N = inst.N
    cur = np.full(N + 1, INF)
    arg = np.zeros(N + 1, dtype=int)
    F, ch = inst.F, inst.chat
    # each stack item = (columns lo..hi still to solve, allowed split range olo..ohi)
    # (an explicit stack is used instead of recursion; same divide & conquer idea)
    stack = [(1, N, 0, N - 1)]
    while stack:
        lo, hi, olo, ohi = stack.pop()
        if lo > hi:
            continue
        # solve the middle column first
        mid = (lo + hi) // 2
        # only splits inside the allowed range are tried
        r = np.arange(olo, min(mid - 1, ohi) + 1)
        v = prev[r] + (F[mid] - F[r]) * ch[mid]
        k = int(np.argmin(v))
        cur[mid], arg[mid] = v[k], int(r[k])
        # left half: splits can only be <= the middle's best split
        stack.append((lo, mid - 1, olo, arg[mid]))
        # right half: splits can only be >= the middle's best split
        stack.append((mid + 1, hi, arg[mid], ohi))
    return cur, arg


# SMAWK algorithm (Aggarwal, Klawe, Moran, Shor, Wilber, 1987).
# Finds the minimum of every row of a "totally monotone" matrix in O(rows + cols).
# Here row = column j of the DP, column = split i, f(r, c) = cost of that choice.
# Idea: (1) REDUCE - throw away columns that can never be a row minimum (stack loop),
#       (2) recurse on the odd rows only,
#       (3) fill the even rows by scanning only between the neighbours' answers.
def _smawk(rows, cols, f):
    """row minima of a totally monotone matrix given by lookup f(r, c)."""
    result = {}

    def rec(rows, cols):
        if not rows:
            return
        # REDUCE step: keep at most len(rows) candidate columns
        stack = []
        for c in cols:
            while stack:
                r = rows[len(stack) - 1]
                if f(r, stack[-1]) <= f(r, c):
                    break
                stack.pop()
            if len(stack) < len(rows):
                stack.append(c)
        # recurse on every second row
        odd = rows[1::2]
        rec(odd, stack)
        # fill in the remaining rows: their minimum lies between the neighbours' minima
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


# One DP row using SMAWK: O(N) per row, O(K N) overall (the fastest version).
def _layer_smawk(inst, prev):
    N = inst.N
    F, ch = inst.F, inst.chat

    # f(j, i) = cost of covering up to j with the last group starting after split i
    def f(j, i):
        # a split must be left of j; invalid cells get a huge value that still keeps
        # the matrix "totally monotone" (required by SMAWK)
        if i >= j:
            return INF + 0.0 if False else 1e300 + (i - j)  # keep total monotonicity
        return prev[i] + (F[j] - F[i]) * ch[j]
    res = _smawk(list(range(1, N + 1)), list(range(0, N)), f)
    cur = np.full(N + 1, INF)
    arg = np.zeros(N + 1, dtype=int)
    for j, i in res.items():
        cur[j], arg[j] = f(j, i), i
    return cur, arg


# THE MAIN SOLVER: best capture set with at most K graphs.
# method = "naive" (O(KN^2)), "dc" (divide & conquer, default) or "smawk" (O(KN)).
# Fills the DP table one row at a time; after each row it checks whether ending
# with exactly k graphs (plus the fallback above the last graph) is the best so far.
def solve_k(inst: Instance, K: int, method="dc", return_all=False):
    """min C(S) over |S| <= K.  Returns (cost, S_real) or per-k list."""
    # pick which row-filling routine to use
    layer = {"naive": _layer_naive, "dc": _layer_dc, "smawk": _layer_smawk}[method]
    N = inst.N
    # row 0 of the table: covering "nothing" (j = 0) costs 0, anything else impossible
    prev = np.full(N + 1, INF)                   # exact-(k-1) layer
    prev[0] = 0.0
    # args[k-1][j] = best split for row k, column j (needed for backtracking)
    args = []
    outs = []
    best = (float(inst.tail[0]), [])             # K = 0: everything eager
    for k in range(1, min(K, N) + 1):
        # fill row k of the DP table
        cur, arg = layer(inst, prev)             # exact-k layer, last shape j
        cur[0] = INF
        args.append(arg)
        # total cost if the LAST graph is j: groups up to j + fallback above j
        tot = cur + inst.tail_eff                # shapes above arg[j] run eagerly
        j = int(np.argmin(tot[1:])) + 1
        # better than every smaller k? remember it (and recover the set by backtracking)
        if tot[j] < best[0] - 1e-15:
            best = (float(tot[j]), _backtrack(args, j, k))
        outs.append((best[0], inst.realize(best[1])))
        prev = cur
        prev[0] = INF
    if return_all:
        return outs
    return best[0], inst.realize(best[1])


# BACKTRACKING: walk back through the stored best splits to read off which
# sizes were chosen (j, then its split, then that split's split, ...).
def _backtrack(args, j, k):
    S = []
    while k > 0 and j > 0:
        S.append(j)
        j = args[k - 1][j]
        k -= 1
    return sorted(S)


# THE TEXTBOOK DP (easiest to read; show this one first in a viva).
# f[k, j] = cheapest cost to cover sizes 1..j with k graphs, last graph at j.
# b[k, j] = the split i that achieved it (for backtracking).
# Same recurrence as matrix-chain / OBST style table filling. Time O(K N^2).
def solve_k_simple(inst: Instance, K: int):
    """reference O(K N^2) DP, exact, used to verify the fast versions."""
    N = inst.N
    f = np.full((K + 1, N + 1), INF)
    b = np.zeros((K + 1, N + 1), dtype=int)
    # base case: 0 graphs covering 0 sizes costs nothing
    f[0, 0] = 0.0
    for k in range(1, K + 1):                    # number of graphs used
        for j in range(1, N + 1):                # the last (largest) graph is at size j
            # try every split i < j:  f[k-1, i] + cost of group i+1..j on graph j
            v = f[k - 1, :j] + (inst.F[j] - inst.F[:j]) * inst.chat[j]
            i = int(np.argmin(v))
            f[k, j], b[k, j] = v[i], i
    # answer: best over every k <= K and every last graph j, adding the fallback above j
    best, bk, bj = inst.tail[0], 0, 0
    for k in range(1, K + 1):
        for j in range(1, N + 1):
            if f[k, j] + inst.tail_eff[j] < best - 1e-12:
                best, bk, bj = f[k, j] + inst.tail_eff[j], k, j
    # backtrack through b[][] to recover the chosen sizes
    S = []
    while bk > 0 and bj > 0:
        S.append(bj)
        bj = b[bk, bj]
        bk -= 1
    return best, inst.realize(sorted(S))


# ----------------------------------------------------------------------------
# Lagrangian (penalised) version: min C(S) + lam * sum m[s]
# ----------------------------------------------------------------------------
# "Each graph has a price lam" version: no fixed K; instead every recorded graph adds
# lam to the cost (e.g. its start-up time spread over the server's lifetime).
# One-dimensional DP g[j] = best cost up to j (no k index needed). O(N^2).
def solve_penalized(inst: Instance, lam: float, weights=None):
    """O(N^2) (vectorised) DP for min C(S) + lam*sum_{s in S} m[s]."""
    N = inst.N
    mm = inst.m if weights is None else weights
    g = np.full(N + 1, INF)
    b = np.zeros(N + 1, dtype=int)
    g[0] = 0.0
    for j in range(1, N + 1):
        # best previous cut i, plus this group's cost, plus the price of graph j
        v = g[:j] + (inst.F[j] - inst.F[:j]) * inst.chat[j]
        i = int(np.argmin(v))
        g[j], b[j] = v[i] + lam * mm[inst.arg[j]], i
    tot = g + inst.tail_eff
    tot[0] = inst.tail[0]
    j = int(np.argmin(tot))
    # backtrack
    S = []
    while j > 0:
        S.append(j)
        j = b[j]
    S = sorted(S)
    return float(cost(inst, inst.realize(S))), inst.realize(S)


# OPT(K) for every K = 1..Kmax in one run (the "cost vs number of graphs" curve).
def pareto_frontier(inst: Instance, Kmax: int):
    """OPT(K) for K = 1..Kmax via one run of the layered DP."""
    return solve_k(inst, Kmax, return_all=True)


# ----------------------------------------------------------------------------
# memory budget (weakly NP-hard): pseudo-polynomial DP on discretised memory
# ----------------------------------------------------------------------------
# MEMORY-LIMITED VERSION (Unit VI). Each graph uses m[s] memory; total must be <= M.
# This is like 0/1 knapsack (weight = memory), which is NP-hard, so no fast exact
# algorithm is expected. But a "pseudo-polynomial" DP works: add a memory dimension
# to the table, counted in small units ("grain"), exactly like the knapsack DP table.
# g[j, u] = cheapest cost to cover sizes 1..j, last graph at j, using u memory units.
def solve_budget(inst: Instance, M: float, grain: float):
    """min C(S) s.t. sum m[s] <= M (smallest-fit dispatch).  Memory is
    discretised to `grain` units (rounded up, so the result is feasible).
    Works on the raw curve c: with heterogeneous m the suffix-min reduction
    is no longer valid (a dominated but cheap-to-store shape can be optimal)."""
    N = inst.N
    # B = memory budget in units; wt[s] = memory of graph s in units (rounded up)
    B = int(math.floor(M / grain + 1e-9))
    wt = np.ceil(inst.m / grain - 1e-9).astype(int)
    g = np.full((N + 1, B + 1), INF)
    back = np.zeros((N + 1, B + 1), dtype=int)
    g[0, :] = 0.0
    for j in range(1, N + 1):
        wj = wt[j]
        # graph j alone is bigger than the whole budget: cannot be used
        if wj > B:
            continue
        seg = (inst.F[j] - inst.F[:j]) * inst.c[j]                # over i
        # for every memory amount u: previous cut i had u - wj units left for earlier graphs
        cand = g[:j, : B + 1 - wj] + seg[:, None]                  # g[j,u]=min_i g[i,u-wj]+seg
        ii = np.argmin(cand, axis=0)
        g[j, wj:] = cand[ii, np.arange(B + 1 - wj)]
        back[j, wj:] = ii
    # best last graph j (plus fallback above it) within the full budget B
    tot = g[:, B] + inst.tail
    tot[0] = inst.tail[0]
    j = int(np.argmin(tot))
    # backtrack, also tracking how much memory is left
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
# These are the NON-optimal sets we compare GraphPick against.

# vLLM's hand-written default list: 1, 2, 4, then every 8 up to 248, then every 16 to 512.
def vllm_default(maxsz=512):
    s = [x for x in [1, 2, 4] if x <= maxsz]
    s += list(range(8, min(maxsz + 1, 256), 8))
    s += list(range(256, maxsz + 1, 16))
    return sorted(set(s))


# Powers of two: 1, 2, 4, 8, ..., up to the largest size.
def pow2(maxsz):
    s, x = [], 1
    while x < maxsz:
        s.append(x)
        x *= 2
    return sorted(set(s + [maxsz]))


# K evenly spaced sizes (e.g. K=4, max 512 -> 128, 256, 384, 512).
def uniform(K, maxsz):
    return sorted({max(1, round(maxsz * (i + 1) / K)) for i in range(K)})


# K sizes spaced by a constant ratio (like powers of two, but exactly K of them).
def geometric(K, maxsz):
    if K == 1:
        return [maxsz]
    r = maxsz ** (1.0 / (K - 1))
    return sorted({max(1, min(maxsz, round(r ** i))) for i in range(K)} | {maxsz})


# TensorRT-LLM's older style list: small sizes in steps of 8, then doubling.
def trtllm_x2(maxsz):
    s = [1, 2, 4] + list(range(8, 129, 8))
    x = 256
    while x <= maxsz:
        s.append(x)
        x *= 2
    return sorted({v for v in s if v <= maxsz} | {maxsz})


# Sizes placed so each group holds the same share of traffic (equal-probability cuts).
def quantile_sets(inst: Instance, K, maxsz):
    """shapes at equal-probability quantiles of the workload (+ max)."""
    F = inst.F[: maxsz + 1] / max(inst.F[maxsz], 1e-30)
    S = set()
    for q in range(1, K):
        S.add(int(np.searchsorted(F, q / K)) or 1)
    S.add(maxsz)
    return sorted(S)


# BucketServe-style heuristic (k-means / Lloyd iteration on sizes): repeatedly set each
# boundary halfway between the average sizes of its neighbouring groups.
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
            # weighted average size inside this group
            mids.append(float((n * w).sum() / w.sum()) if w.sum() > 0 else (lo_ + hi_) / 2)
        newS = sorted({int(math.ceil((mids[i] + mids[i + 1]) / 2)) for i in range(len(mids) - 1)} | {maxsz})
        # stop when the boundaries no longer move
        if newS == S:
            break
        S = newS
    return S


# GREEDY within one list (Unit IV): start with the largest size, then repeatedly add
# the ONE size that reduces the cost the most. It never undoes a choice, which is why
# it can miss the optimum (paper: up to 9.5% worse than the DP).
def greedy_add(inst: Instance, K, maxsz):
    """start from {maxsz}; repeatedly add the shape with best marginal gain."""
    S = [maxsz]
    while len(S) < K:
        base = cost(inst, S)
        best, bs = 0.0, None
        # try adding each size not yet chosen; keep the one with the biggest saving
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


# Record the K-1 most frequent sizes plus the largest one.
def topk_frequent(inst: Instance, K, maxsz):
    """capture the K-1 most frequent shapes plus the max."""
    order = np.argsort(-inst.p[1: maxsz + 1]) + 1
    return sorted(set(order[: K - 1].tolist()) | {maxsz})


# ----------------------------------------------------------------------------
# multi-component instances (vLLM: one capture list serves FULL decode graphs
# and PIECEWISE mixed-batch graphs, each with its own latency curve and mass)
# ----------------------------------------------------------------------------
# Multi = the problem instance used for the REAL vLLM experiments.
# Differences from Instance above:
#   * it uses the SEPARABLE padded-cost model: a batch of n on graph s costs
#     base[n] + c[s]  (= b(n) + d(s) in the paper), instead of "a full step of s";
#   * it can add several components (step types) that share one list;
#   * it can restrict the allowed sizes to a candidate list `cand`.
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
        # sizes we are allowed to record (default: all 1..N)
        self.cand = np.arange(1, N + 1) if cand is None else np.asarray(sorted(cand))
        # prefix sums per component: F = sum of p, B = sum of p*base (for O(1) group cost)
        self.F = [np.concatenate([[0.0], np.cumsum(p[1:])]) for p, _, _, _ in self.comps]
        self.B = [np.concatenate([[0.0], np.cumsum(np.where(p[1:] > 0, p[1:] * b[1:], 0.0))])
                  for p, _, _, b in self.comps]
        # suffix sums of the fallback cost (sizes above the last graph run without one)
        self.tail = []
        for p, c, e, _ in self.comps:
            pe = np.where(p[1:] > 0, p[1:] * e[1:], 0.0)
            t = np.concatenate([np.cumsum(pe[::-1])[::-1], [0.0]])
            self.tail.append(t)          # tail[j] = sum_{n>j} p e   (j = 0..N)

    # GROUP COST w(i, j) under the separable model, O(1) per split:
    #   (frequency of i+1..j) x d(j)   +   (sum of p*b over i+1..j)
    # `i` may be a whole numpy array of splits, giving all of them at once.
    def seg(self, i, j):
        """vector over i (array) of cost of shapes i+1..j served by graph j."""
        return sum((F[j] - F[i]) * c[j] + (B[j] - B[i]) for F, B, (_, c, _, _) in zip(self.F, self.B, self.comps))

    # fallback cost of everything above size j
    def tail_at(self, j):
        return sum(t[j] for t in self.tail)

    # cost of a given set S: add up its groups, then the fallback above the largest graph
    def cost(self, S):
        S = sorted(set(int(s) for s in S if 1 <= s <= self.N))
        tot = 0.0
        prev = 0
        for s in S:
            tot += float(self.seg(np.array([prev]), s)[0])
            prev = s
        return tot + self.tail_at(prev)

    # same as cost() but reported separately for each component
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

    # The same layered DP as solve_k_simple, over the candidate sizes only.
    # q indexes the candidate list; idx[q] is the real size. O(K * |cand|^2).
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
                # f_k(j) = min over earlier positions of f_{k-1} + group cost
                v = prev[:q] + self.seg(idx[:q], j)
                a = int(np.argmin(v))
                cur[q], arg[q] = v[a], a
            args.append(arg)
            tot = cur + tails
            q = int(np.argmin(tot[1:])) + 1
            if tot[q] < best[0] - 1e-12:
                # backtrack to recover the chosen sizes
                S, qq, kk = [], q, k
                while kk > 0 and qq > 0:
                    S.append(int(idx[qq])); qq = args[kk - 1][qq]; kk -= 1
                best = (float(tot[q]), sorted(S))
            outs.append(best)
            prev = cur
        return outs if return_all else best

    # Memory-limited version for Multi (knapsack-style DP, see solve_budget above).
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

    # Greedy within one list (see greedy_add above): used to show greedy is not optimal.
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
# FRONTIER = the DP actually used in the experiments, for ONE list (decode or prefill).
# Returns vals[k] = best cost with at most k graphs, and sets[k] = the matching sizes,
# for every k = 0..Kmax, from a single run of the layered DP.
# `ceiling` fixes the largest graph (e.g. 256): the paper proves the frontier is then
# convex ("diminishing returns"), which makes the greedy budget split optimal.
def frontier(mm: "Multi", Kmax: int, ceiling=None):
    """OPT(k), k = 0..Kmax, for one family (exact layered DP, any per-item costs).
    values[k] = min cost with at most k graphs; with `ceiling`, any non-empty set must
    contain the ceiling as its largest shape (shapes above it run eagerly), which makes
    the frontier convex for Monge families. Returns (values, sets)."""
    # allowed sizes (only up to the ceiling if one is given)
    cand = mm.cand if ceiling is None else mm.cand[mm.cand <= ceiling]
    if ceiling is not None:
        assert int(cand[-1]) == int(ceiling), "ceiling must be a candidate shape"
    L = len(cand)
    idx = np.concatenate([[0], cand])
    # fallback cost above each possible last graph
    tails = np.array([mm.tail_at(int(x)) for x in idx])
    # row 0: nothing covered yet costs 0
    prev = np.full(L + 1, INF); prev[0] = 0.0
    best = (float(mm.tail_at(0)), [])
    vals, sets, args = [best[0]], [[]], []
    for k in range(1, min(Kmax, L) + 1):
        # fill DP row k: for each position q, try every earlier split
        cur = np.full(L + 1, INF); arg = np.zeros(L + 1, dtype=int)
        for q in range(1, L + 1):
            v = prev[:q] + mm.seg(idx[:q], int(idx[q]))
            a = int(np.argmin(v)); cur[q], arg[q] = v[a], a
        args.append(arg)
        tot = cur + tails
        # free ceiling: best last graph anywhere; fixed ceiling: last graph must be the ceiling
        q = (int(np.argmin(tot[1:])) + 1) if ceiling is None else L
        if tot[q] < best[0] - 1e-12:
            # backtrack to get the chosen sizes for this k
            S, qq, kk = [], q, k
            while kk > 0 and qq > 0:
                S.append(int(idx[qq])); qq = args[kk - 1][qq]; kk -= 1
            best = (float(tot[q]), sorted(S))
        vals.append(best[0]); sets.append(best[1])
        prev = cur
    # pad the lists so vals[k] exists for every k up to Kmax
    while len(vals) <= Kmax:
        vals.append(vals[-1]); sets.append(sets[-1])
    return np.array(vals), sets


# Convexity check: is each extra graph's saving <= the previous one's? (diminishing returns)
def is_convex(vals, tol=1e-9):
    v = [x for x in vals if x < INF]
    return all(v[i - 1] - v[i] >= v[i] - v[i + 1] - tol * max(1.0, abs(v[i])) for i in range(1, len(v) - 1))


# SPLITTING THE BUDGET between lists (e.g. decode and prefill), EXACTLY, by DP.
# dp[f, u] = cheapest total cost of the first f lists using u graphs in total.
# Same idea as a knapsack table: for list f, try giving it k = 0, 1, 2, ... graphs.
# This is what GraphPick actually runs (evaluate2.graphpick calls it).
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
            # give list f exactly k graphs
            for k in range(min(len(fr) - 1, (K - u) // w[f]) + 1):
                v, t = dp[f, u] + fr[k], u + k * w[f]
                if v < dp[f + 1, t]:
                    dp[f + 1, t], arg[f + 1, t] = v, k
    t = int(np.argmin(dp[F])); cost = float(dp[F, t])
    # backtrack: how many graphs each list got
    counts = [0] * F
    for f in range(F, 0, -1):
        k = int(arg[f, t]); counts[f - 1] = k; t -= k * w[f - 1]
    return cost, counts


# SPLITTING THE BUDGET GREEDILY (Unit IV): give each next graph to whichever list saves
# the most from it. Proved optimal when every list has diminishing returns (convex
# frontier), by an exchange argument. Kept to compare against the exact allocate().
def allocate_greedy(fronts, K):
    """Greedy: give each next graph to the family with the largest marginal gain.
    Optimal when every frontier is convex (separable convex resource allocation)."""
    k = [0] * len(fronts)
    for _ in range(K):
        # saving from one more graph in each list
        gains = [(fr[k[i]] - fr[k[i] + 1]) if k[i] + 1 < len(fr) else -INF for i, fr in enumerate(fronts)]
        i = int(np.argmax(gains))
        if gains[i] <= 0:
            break
        k[i] += 1
    return float(sum(fr[k[i]] for i, fr in enumerate(fronts))), k


# PRICED VERSION: each graph costs lam (start-up time spread over the server's lifetime).
# For each list, pick the k that minimises "step cost + lam * k". Answers "how many
# graphs should I keep?" (paper: 3-8 for a 1-minute server, 6-37 for an hour, ...).
def priced(fronts, lams):
    """min sum_f OPT_f(k_f) + lam_f * k_f: separable, one argmin per family."""
    ks = [int(np.argmin(np.asarray(fr) + lam * np.arange(len(fr)))) for fr, lam in zip(fronts, lams)]
    return float(sum(fr[k] for fr, k in zip(fronts, ks))), ks
