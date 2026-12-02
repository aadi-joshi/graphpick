# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Model-based evaluation of capture sets.
"""Model-based evaluation of capture sets on measured curves + replayed workloads."""
import json, glob, os, sys
import numpy as np
import cssel as C

NMAX = 512


def curve_from(path, kind):
    """median GPU forward ms per padded size (graph) or per real size (eager)."""
    d = json.load(open(path))
    by = {}
    for rep, nreq, ntok, dt, fwd, npad, full in d["rows"]:
        if kind in ("decode", "decode_pad") and nreq != ntok:
            continue
        if kind == "decode_pad":
            npad = ntok              # key by the REAL batch size (all padded to 512)
        if kind == "prefill" and nreq == ntok:      # mixed / prefill steps only
            continue
        key = npad if npad else ntok
        by.setdefault(key, []).append(fwd)
    c = np.full(NMAX + 1, np.nan)
    for k, v in by.items():
        if 1 <= k <= NMAX:
            v = np.sort(v)
            c[k] = np.median(v[1:]) if len(v) > 2 else np.median(v)
    # fill gaps by nearest valid neighbour above (conservative)
    for n in range(NMAX, 0, -1):
        if np.isnan(c[n]):
            c[n] = c[n + 1] if n < NMAX and not np.isnan(c[n + 1]) else np.nan
    for n in range(1, NMAX + 1):
        if np.isnan(c[n]):
            c[n] = c[n - 1]
    c[0] = 0.0
    return c


MOE_MODELS = {"olmoe"}   # padded tokens are masked out of expert routing in vLLM


def load_curves(gpu, model, root="res"):
    f = lambda t: os.path.join(root, f"{gpu}_{model}_{t}.json")
    out = {}
    pad = (("h_pad512", "dec_pad512", "decode_pad"),) if model in MOE_MODELS else ()
    for name, t, kind in (("c_dec", "dec_full", "decode"), ("e_dec", "dec_eager", "decode")) + pad + (
                          ("c_pre", "pre_pw", "prefill"), ("e_pre", "pre_eager", "prefill")):
        if os.path.exists(f(t)) and os.path.getsize(f(t)) > 10:
            out[name] = curve_from(f(t), kind)
    return out


def step_dist(replay_path):
    """per-step shape distribution from a replay: uniform-decode vs mixed."""
    d = json.load(open(replay_path))
    pd = np.zeros(NMAX + 1)
    pm = np.zeros(NMAX + 1)
    big_d = big_m = 0
    for t, nreq, ntok in d["sched"]:
        if nreq == ntok:
            if ntok <= NMAX: pd[ntok] += 1
            else: big_d += 1
        else:
            if ntok <= NMAX: pm[ntok] += 1
            else: big_m += 1
    return pd, pm, dict(steps=len(d["sched"]), big_dec=big_d, big_mix=big_m)


def isotonic_increasing(y, w=None):
    """pool-adjacent-violators: least-squares nondecreasing fit."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    vals, wts, lens = [], [], []
    for v, ww in zip(y, w):
        vals.append(v); wts.append(ww); lens.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, l2 = vals.pop(), wts.pop(), lens.pop()
            v1, w1, l1 = vals.pop(), wts.pop(), lens.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); lens.append(l1 + l2)
    return np.repeat(vals, lens)


def make_multi(cur, pd, pm, padded=True):
    """padded=True uses the separable padded-cost model h(n,s) = c(n) + g(n) - g(s) with
    g(b) = h(b,512) - c(b) measured by the pad512 sweep (dense rows cost by padded size,
    MoE/attention by real size); otherwise h(n,s) = c(s)."""
    use = padded and "h_pad512" in cur
    if use:
        g = cur["h_pad512"] - cur["c_dec"]
        g[0] = 0.0
        # NOTE: no monotone smoothing: for dense models D(s) inherits the genuine
        # non-monotonicity of c (kernel choice depends on the padded GEMM size).
    def comp(p, c, e):
        if use:
            return (p, -g, e, c + g)
        return (p, c, e)
    comps = [comp(pd, cur["c_dec"], cur["e_dec"])]
    if "c_pre" in cur and pm.sum() > 0:
        comps.append(comp(pm, cur["c_pre"], cur["e_pre"]))
    return C.Multi(comps, NMAX)


def baselines(mm: C.Multi, K):
    N = mm.N
    inst = C.Instance(mm.comps[0][0] + (mm.comps[1][0] if len(mm.comps) > 1 else 0), mm.comps[0][1], mm.comps[0][2])
    sets = {
        "vLLM-default-prefix": C.vllm_default(N)[:K],
        "uniform": C.uniform(K, N),
        "pow2+max": sorted(set(C.pow2(N)[-K:])) if K < len(C.pow2(N)) else C.pow2(N),
        "geometric": C.geometric(K, N),
        "quantile": C.quantile_sets(inst, K, N),
        "lloyd(BucketServe)": C.lloyd_buckets(inst, K, N),
        "top-K frequent": C.topk_frequent(inst, K, N),
    }
    return sets


def summarize(mm, S, ref):
    v = mm.cost(S)
    return dict(K=len(S), cost=v, rel=v / ref - 1.0)
