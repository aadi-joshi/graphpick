"""Cost-model validation on the end-to-end runs (vLLM 0.34).

For each configuration and capture set S, predict the change in GPU time relative to the
default set D on the default runs' own step sequences,
    pred(S) - pred(D) = sum_steps [ h(n, sigma_S(n)) - h(n, sigma_D(n)) ],
under (a) the measured separable model and (b) the full-graph model h_n(s) = c(s), and compare
with the measured mean change over the three repetitions. Usage: validate34.py <gpu> <model> <ctx> <cfg>..."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# COST-MODEL VALIDATION (paper: "median error 0.3 vs 8.5 points").
# Question: does our cost model predict the real effect of changing the capture set?
# For each set S we take the default runs' exact sequence of steps and PREDICT how much
# GPU time S would add or save, using
#   (a) our separable model        h(n, s) = c(n) + g(n) - g(s)
#   (b) the old full-graph model   h(n, s) = c(s)   ("a padded step costs a full step")
#   (c) the piecewise model (extra experiment)
# then compare each prediction with the MEASURED change. valsum.py summarises the errors.
# =============================================================================
import glob, json, os, re, sys
import numpy as np
import evaluate2 as E

# largest decode size (requests) and prefill size (tokens)
R, T = 256, 2048


# Builds the three cost models for one GPU + model from the measured curves.
def models(g, m, L):
    p = f"{g}/res/{g}_{m}"
    dex, _ = E.load_curve(f"{p}_dec_exact_L{L}.json", "decode")
    dpad, _ = E.load_curve(f"{p}_dec_pad_L{L}.json", "decode")
    pex, _ = E.load_curve(f"{p}_pre_exact.json", "prefill")
    ppad, _ = E.load_curve(f"{p}_pre_pad.json", "prefill")
    peag, _ = E.load_curve(f"{p}_pre_eager.json", "prefill")
    sep = (E.family_model(dex, dpad, None, R, smooth=True), E.family_model(pex, ppad, peag, T, smooth=True))
    cd, cp = E.densify(dex, R), E.densify(pex, T)
    full = ((cd, -cd, np.full(R + 1, 1e9)), (cp, -cp, E.densify(peag, T)))   # h(n,s) = c(n) + g(n) - g(s) = c(s)
    # piecewise-separable decode model from every available padded reference
    pads = {R: dpad}
    for r in (16, 64):
        for f in (f"{p}_dec_pad{r}_L{L}.json", f"{g}/res/diag_pad{L}.json" if (r == 64 and m == "q06") else None):
            if f and os.path.exists(f):
                pads[r], _ = E.load_curve(f, "decode")
                break
    pw = (E.piecewise_H(dex, pads, R), sep[1]) if len(pads) > 1 else None
    return sep, full, pw, sorted(pads)


# Predicted GPU time of ONE step of size n when the capture list is S:
# find the smallest graph j >= n (smallest-fit), then apply the cost model;
# no such graph -> fallback cost e[n]. fam = 0 for decode, 1 for prefill.
def step_cost(model, n, S, fam):
    j = next((s for s in S if s >= n), None)
    if isinstance(model[fam], np.ndarray):          # general cost matrix H[n, s]
        return model[fam][n, j] if j is not None else 1e9
    c, g, e = model[fam]
    if j is None:
        return e[n]
    return c[n] + g[n] - g[j]


# Predicted total GPU time of a whole run: sum of step_cost over every logged step
# (decode steps use the decode list Sd, other steps the prefill list Sp).
def predict(model, steps, Sd, Sp):
    Sd, Sp = sorted(Sd), sorted(Sp)
    tot = 0.0
    for nt, npad, nr, full, ms in steps:
        if nt == nr and nt <= R:
            tot += step_cost(model, nt, Sd, 0)
        elif nt <= T:
            tot += step_cost(model, nt, Sp, 1)
    return tot


# usage: python validate34.py <gpu> <model> <context> <config> ...   e.g.  l4 q06 1024 A B
out = []
g, m, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
sep, full, pw, refs = models(g, m, L)
for cfg in sys.argv[4:]:
    runs = {}
    for f in glob.glob(f"{g}/rep/{g}_{cfg}_eval_*_r*.json"):
        mm = re.match(r".*_eval_(.+)_r(\d+)\.json", f)
        d = json.load(open(f))
        runs.setdefault(mm.group(1), {})[int(mm.group(2))] = d
    if "default" not in runs:
        continue
    D = runs["default"]
    for name, reps in runs.items():
        if name in ("default", "eager"):
            continue
        Sd, Sp = reps[min(reps)]["dsizes"], reps[min(reps)]["psizes"]
        Dd, Dp = D[min(D)]["dsizes"], D[min(D)]["psizes"]
        meas, ps, pf, pp, base = [], [], [], [], []
        for r in reps:
            if r not in D:
                continue
            st = D[r]["steps"]
            gpu = lambda x: sum(s[4] for s in x["steps"])   # total GPU time: identical work in every run
            # measured change in GPU time vs the default (same repetition)
            meas.append(gpu(reps[r]) - gpu(D[r])); base.append(gpu(D[r]))
            # predicted change under each model, on the default run's own steps
            ps.append(predict(sep, st, Sd, Sp) - predict(sep, st, Dd, Dp))
            pf.append(predict(full, st, Sd, Sp) - predict(full, st, Dd, Dp))
            if pw is not None:
                pp.append(predict(pw, st, Sd, Sp) - predict(pw, st, Dd, Dp))
        b = np.mean(base)
        row = dict(gpu=g, model=m, cfg=cfg, set=name, meas=np.mean(meas) / b,
                   meas_sd=np.std(meas, ddof=1) / b if len(meas) > 1 else 0,
                   pred_sep=np.mean(ps) / b, pred_full=np.mean(pf) / b,
                   pred_pw=(np.mean(pp) / b) if pp else None, refs=refs)
        out.append(row)
        print(f"{g} {cfg} {name:10s} measured {100*row['meas']:+6.2f}% (sd {100*row['meas_sd']:.2f})  "
              f"separable {100*row['pred_sep']:+6.2f}%  full-graph {100*row['pred_full']:+6.2f}%"
              + (f"  piecewise{refs} {100*row['pred_pw']:+6.2f}%" if pp else ""))
# summary: mean absolute error (in percentage points) of each model vs the measurements
if out:
    me = np.array([r["meas"] for r in out])
    for key in ("pred_sep", "pred_full", "pred_pw"):
        if any(r[key] is None for r in out):
            continue
        v = np.array([r[key] for r in out])
        print("%-10s MAE %.2f pp  corr %.2f" % (key, 100 * np.mean(np.abs(v - me)),
              np.corrcoef(v, me)[0, 1] if len(out) > 2 else float("nan")))
    json.dump(out, open(f"res34/validate34_{g}_{m}_{'_'.join(sys.argv[4:])}.json", "w"), indent=1)
