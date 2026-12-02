"""Cost models and instances for vLLM >= 0.34 (split decode/prefill capture grids).

Curves (profile_sweep2.py outputs, res/<gpu>_<model>_<tag>.json):
  dec_exact_L<ctx>  : decode, every request count captured (exact-size FULL graphs)
  dec_pad_L<ctx>    : decode, only the family maximum captured (every batch padded to it)
  dec_eager_L<ctx>  : decode, no graphs
  pre_exact, pre_pad, pre_eager : the same for pure prefills (token-keyed PIECEWISE graphs)

Padded-step model. A step of n real items served by a graph of size s >= n costs
    h(n, s) = c(n) + g(n) - g(s),   g(n) = h(n, s_ref) - c(n),
i.e. the exact-size cost plus a separable padding increment estimated from the
pad-to-reference sweep (g(s_ref) = 0). This is the `base + c'` form of cssel.Multi
(base = c + g, c' = -g): Monge whenever -g is non-decreasing.
"""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# -----------------------------------------------------------------------------
# This file is the BRIDGE between the GPU measurements and the algorithm.
#   * load_curve / densify  : read the measured step times from JSON files
#   * family_model          : build the "padded step" cost model b(n) + d(s)
#                             from two measurement sweeps (the paper's key finding)
#   * step_hist             : turn a traffic replay log into the histogram p(n)
#   * family                : package one list (decode or prefill) as a cssel.Multi problem
#   * graphpick             : THE GRAPHPICK RECIPE: DP per list, then split the budget
#   * vllm034_default       : vLLM's own hand-written lists (the baseline)
#   * piecewise_H / frontier_matrix : a more detailed cost model (extra experiment)
#
# Two kinds of steps / two lists in vLLM 0.34:
#   decode  = one new token per request; size = number of requests  (graph list 1)
#   prefill = reading new prompts;       size = number of tokens    (graph list 2)
# =============================================================================
import json, os
import numpy as np
import cssel as C

# folder holding the measured curves (can be changed with the RES environment variable)
ROOT = os.environ.get("RES", "res")


# Reads one measurement file and returns {size: median GPU time of a step of that size}.
# For decode the size is the number of requests; for prefill it is the number of tokens.
def load_curve(path, kind, stat="median"):
    """per-size statistic of GPU forward time; decode keys on request count of uniform
    decode steps, prefill on the token count of single-request prefill steps."""
    d = json.load(open(path))
    by = {}
    # each row = one engine step that was timed during the sweep
    rows = d["rows"]
    if kind == "decode":
        # Keep only each round's own uniform steps at its batch size b. When a large round
        # does not fit in the KV cache at once, the scheduler runs subsets of it, which would
        # otherwise be logged under smaller batch sizes at the wrong context.
        if rows and len(rows[0]) >= 10:
            rows = [r for r in rows if r[1] == r[2] == r[9]]
        else:   # older files: recompute each round's context exactly as the sweep did
            k, ctx, mb = d.get("k", 5), d.get("ctx", 4), d.get("max_batched", 2048)
            kv = d["num_gpu_blocks"] * d["block_size"]

            # context length the sweep actually used for batch size b (limited by KV memory)
            def L_eff(b):
                L = max(1, min(ctx, int(0.85 * kv / b) - k - 2))
                while True:
                    mt = -(-b * L // mb) + k + 2
                    if b * (L + mt) <= 0.9 * kv or L == 1:
                        return L
                    L = max(1, int(L * 0.9))
            rows = [r for r in rows if r[1] == r[2] and r[8] == L_eff(r[1])]
    for r in rows:
        # r[1] = number of requests, r[2] = number of tokens, r[4] = GPU time of the step (ms)
        nreq, ntok, fwd = r[1], r[2], r[4]
        if kind == "decode":
            # a pure decode step has exactly one token per request
            if nreq != ntok:
                continue
            key = nreq
        else:
            # prefill curve: single-request prompt steps, keyed by token count
            if nreq != 1:
                continue
            key = ntok
        by.setdefault(key, []).append(fwd)
    # several repeats per size -> take the median (robust to noise)
    f = np.median if stat == "median" else np.mean
    return {k: float(f(v)) for k, v in by.items()}, d


# Turns {size: time} (only some sizes measured) into a full array over 0..N.
# A missing size copies the next measured size above it (it would pad to that graph anyway).
def densify(curve, N):
    """array over 0..N; missing sizes take the value of the next measured size above
    (a conservative choice: a missing size behaves like the graph it would pad to)."""
    c = np.full(N + 1, np.nan)
    for k, v in curve.items():
        if 1 <= k <= N:
            c[k] = v
    # fill gaps from the right (next bigger measured size)
    for n in range(N, 0, -1):
        if np.isnan(c[n]) and n < N:
            c[n] = c[n + 1]
    # anything still missing at the top: copy from the left
    for n in range(1, N + 1):
        if np.isnan(c[n]):
            c[n] = c[n - 1]
    c[0] = 0.0
    return c


# THE SEPARABLE PADDED-COST MODEL (paper Section V-A: "a padded step is not a full step").
# Inputs: exact = time with every size's own graph, pad = time when padded to the largest
# graph, eager = time with no graph. Output arrays:
#   c[n] = exact cost, g[n] = extra cost of padding n up to the largest graph,
#   e[n] = no-graph cost.  Padding n up to s then costs  c(n) + g(n) - g(s).
def family_model(exact, pad, eager, N, smooth=False):
    """returns (c, g, e) arrays over 0..N for the separable padded model."""
    c = densify(exact, N)
    h = densify(pad, N) if pad else c.copy()
    # g = padded time minus exact time = how much padding to the top graph adds
    g = h - c
    g[0] = 0.0
    if smooth:
        # remove measurement noise: force g to be non-increasing (bigger batch -> less padding)
        g = -C_isotonic(-g)          # g non-increasing in n  <=>  -g non-decreasing
    # no eager curve given -> treat "no graph" as impossible (1e9 ms)
    e = densify(eager, N) if eager else np.full(N + 1, 1e9)
    return c, g, e


# ISOTONIC REGRESSION (pool-adjacent-violators algorithm): the closest non-decreasing
# sequence to y. Whenever a value is smaller than the one before, the two are merged
# into their average, repeating until the sequence never goes down. Used to smooth noise.
def C_isotonic(y):
    """pool-adjacent-violators: least-squares non-decreasing fit (index 0 kept)."""
    y = np.asarray(y, float)
    vals, lens = [], []
    for v in y[1:]:
        vals.append(v); lens.append(1)
        # merge blocks while the order is violated
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, l2 = vals.pop(), lens.pop(); v1, l1 = vals.pop(), lens.pop()
            vals.append((v1 * l1 + v2 * l2) / (l1 + l2)); lens.append(l1 + l2)
    return np.concatenate([[y[0]], np.repeat(vals, lens)])


# Packages one list (decode or prefill) as a cssel.Multi problem.
# Separable form: covered size n on graph s costs (c + g)[n]  +  (-g)[s]  =  b(n) + d(s).
# separable=False instead uses the old "padded step = full step" model (for comparison).
def family(p, model, cand=None, separable=True):
    """one CSS instance (cssel.Multi) for a family with histogram p over 0..N."""
    c, g, e = model
    N = len(p) - 1
    comp = (p, -g, e, c + g) if separable else (p, c, e)
    return C.Multi([comp], N, cand=cand)


# Builds the WORKLOAD HISTOGRAMS p(n) from a traffic replay log:
#   pd[n] = number of decode steps with n requests,
#   pm[t] = number of other (prefill/mixed) steps with t tokens.
def step_hist(replay_path, Nd, Np):
    """decode (request count) and mixed (token count) step histograms of a replay, plus
    the mean per-request context of decode steps and the count of steps above Np."""
    d = json.load(open(replay_path))
    pd, pm = np.zeros(Nd + 1), np.zeros(Np + 1)
    ctx_d, n_d, over = 0.0, 0, 0
    # each row of "sched" = one engine step: (time, requests, tokens, context, ...)
    for row in d["sched"]:
        t, nreq, ntok = row[:3]
        ctx = row[3] if len(row) > 3 else 0
        if nreq == ntok:
            # decode step (one token per request) -> count it under its request count
            if nreq <= Nd:
                pd[nreq] += 1
            ctx_d += ctx / max(nreq, 1); n_d += 1
        elif ntok <= Np:
            # prefill / mixed step -> count it under its token count
            pm[ntok] += 1
        else:
            # bigger than any allowed graph
            over += 1
    return pd, pm, dict(mean_ctx_decode=ctx_d / max(n_d, 1), steps=len(d["sched"]), mixed_over=over)


# THE GRAPHPICK RECIPE (called by make_sets2.py):
#   1. for each list, run the DP (cssel.frontier) -> best cost for every k
#   2. split the budget K between the lists with the exact DP (cssel.allocate),
#      or, if prices lams are given, pick each list's best k (cssel.priced)
#   3. return the chosen sizes for each list
def graphpick(fams, K=None, lams=None, ceilings=None):
    """GraphPick for split grids: per-family fixed-ceiling frontiers, then exact allocation
    of K graphs (or per-family prices lams). Returns list of per-family sets."""
    ceilings = ceilings or [None] * len(fams)
    Kmax = K if K is not None else 64
    # step 1: one frontier (DP) per list
    fr = [C.frontier(m, Kmax, ceiling=cl) for m, cl in zip(fams, ceilings)]
    vals = [v for v, _ in fr]
    # step 2: decide how many graphs each list gets
    if lams is not None:
        _, ks = C.priced(vals, lams)
    else:
        _, ks = C.allocate(vals, K)
    # step 3: the sizes for that many graphs, per list
    return [fr[i][1][k] for i, k in enumerate(ks)], ks, vals


# vLLM 0.34's own default lists (the baseline we compare against):
# 1, 2, 4, every 8 up to 248, every 16 up to 512; decode sizes capped at max_num_seqs.
def vllm034_default(max_num_seqs=256, max_tokens=2048, ceiling=512):
    """vLLM 0.34 default on non-SM100 GPUs: shared grid up to min(2*max_num_seqs, 512),
    decode request sizes = shared sizes capped at max_num_seqs."""
    mx = min(max_num_seqs * 2, ceiling, max_tokens)
    s = [x for x in (1, 2, 4) if x <= mx] + list(range(8, min(mx + 1, 256), 8)) + list(range(256, mx + 1, 16))
    if max_tokens <= mx and max_tokens not in s:
        s.append(max_tokens)
    s = sorted(set(s))
    # decode list = same sizes but never above the max number of requests
    dec = sorted({min(x, max_num_seqs) for x in s})
    return dec, s


# EXTRA EXPERIMENT: a finer cost model using several "padded to r" sweeps (r = 16, 64, 256).
# For a graph of size s, use the nearest reference r >= s. H[n, s] = cost of n on graph s.
# (Paper: helped only slightly on one configuration, so GraphPick keeps the simple model.)
def piecewise_H(exact, pads, N, smooth=True):
    """Piecewise-separable padded cost: for a graph of size s, use the smallest padded
    reference r >= s: H[n, s] = c(n) + g_r(n) - g_r(s), g_r = h(., r) - c(.).
    pads: {r: curve of steps padded to the single graph r}. Returns (N+1)x(N+1) array."""
    c = densify(exact, N)
    refs = sorted(pads)
    G = {}
    for r in refs:
        h = densify(pads[r], N)
        g = h - c
        g[0] = 0.0
        if smooth:
            g[: r + 1] = -C_isotonic(-g[: r + 1])
        G[r] = g
    H = np.full((N + 1, N + 1), np.inf)
    for s in range(1, N + 1):
        r = next((x for x in refs if x >= s), refs[-1])
        g = G[r]
        H[1: s + 1, s] = c[1: s + 1] + g[1: s + 1] - g[s]
    return H


# Same layered DP as cssel.frontier, but for ANY cost table H[n, s] (no separable form).
# First precomputes W[a, b] = cost of one group (candidate a+1 .. candidate b),
# then fills the DP rows and backtracks exactly as in cssel.frontier.
def frontier_matrix(p, H, tail, cand, Kmax, ceiling=None):
    """Exact layered DP for arbitrary per-item costs H[n, s] (n <= s). tail[j] = cost of all
    shapes above j (fallback). Returns (values[0..Kmax], sets)."""
    INF = float("inf")
    N = len(p) - 1
    cand = [int(x) for x in cand if ceiling is None or x <= ceiling]
    idx = [0] + cand
    L = len(cand)
    # W[a, b] = sum_{n = idx[a]+1}^{idx[b]} p_n H[n, idx[b]]
    W = np.full((L + 1, L + 1), INF)
    for b in range(1, L + 1):
        j = idx[b]
        # prefix sums of p[n] * H[n, j] for this graph j
        col = np.concatenate([[0.0], np.cumsum(p[1: j + 1] * np.where(np.isfinite(H[1: j + 1, j]), H[1: j + 1, j], 0.0))])
        for a in range(b):
            W[a, b] = col[j] - col[idx[a]]
    tails = np.array([tail[x] for x in idx])
    prev = np.full(L + 1, INF); prev[0] = 0.0
    best = (float(tail[0]), [])
    vals, sets, args = [best[0]], [[]], []
    for k in range(1, min(Kmax, L) + 1):
        # DP row k: best split a for every position b
        cur = np.full(L + 1, INF); arg = np.zeros(L + 1, dtype=int)
        for b in range(1, L + 1):
            v = prev[:b] + W[:b, b]
            a = int(np.argmin(v)); cur[b], arg[b] = v[a], a
        args.append(arg)
        tot = cur + tails
        q = (int(np.argmin(tot[1:])) + 1) if ceiling is None else L
        if tot[q] < best[0] - 1e-12:
            # backtrack
            S, qq, kk = [], q, k
            while kk > 0 and qq > 0:
                S.append(idx[qq]); qq = args[kk - 1][qq]; kk -= 1
            best = (float(tot[q]), sorted(S))
        vals.append(best[0]); sets.append(best[1])
        prev = cur
    while len(vals) <= Kmax:
        vals.append(vals[-1]); sets.append(sets[-1])
    return np.array(vals), sets
