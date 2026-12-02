"""GraphPick with the piecewise-separable decode model (several padded references), solved by the
exact matrix DP (evaluate2.frontier_matrix); token-keyed family as in make_sets2. Adds sets
'gp12r' and 'gp_pricedr' to an existing sets file."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# An EXTRA experiment (not the main method). Same job as make_sets2.py, but the decode
# cost model uses several padded measurements (padded to 16, 64 and 256) instead of one.
# Result (paper): this finer model helped only on one configuration, so the main
# GraphPick keeps the simpler two-sweep model from make_sets2.py.
# =============================================================================
import argparse, json, os
import numpy as np
import cssel as C
import evaluate2 as E

ap = argparse.ArgumentParser()
ap.add_argument("--gpu"); ap.add_argument("--model"); ap.add_argument("--ctx", type=int)
ap.add_argument("--profile"); ap.add_argument("--sets")
ap.add_argument("--tau-d", type=float, default=0.05); ap.add_argument("--tau-p", type=float, default=0.25)
ap.add_argument("--life", type=float, default=3600.0)
a = ap.parse_args()
# largest decode size (requests) and prefill size (tokens)
R, T = 256, 2048
p = f"res/{a.gpu}_{a.model}"
# decode curve with every size's own graph
dex, _ = E.load_curve(f"{p}_dec_exact_L{a.ctx}.json", "decode")
# padded measurements: to 256 always, to 16 and 64 if those sweeps exist
pads = {R: E.load_curve(f"{p}_dec_pad_L{a.ctx}.json", "decode")[0]}
for r in (16, 64):
    f = f"{p}_dec_pad{r}_L{a.ctx}.json"
    if os.path.exists(f):
        pads[r] = E.load_curve(f, "decode")[0]
# H[n, s] = modelled cost of n requests on graph s
H = E.piecewise_H(dex, pads, R)
# prefill curves (same as make_sets2.py)
pex, _ = E.load_curve(f"{p}_pre_exact.json", "prefill"); ppad, _ = E.load_curve(f"{p}_pre_pad.json", "prefill")
peag, _ = E.load_curve(f"{p}_pre_eager.json", "prefill")
# traffic histograms
pd, pm, info = E.step_hist(a.profile, R, T)
Tp = json.load(open(a.profile))["makespan"]
dcand = sorted(k for k in dex if k <= R)
# decode ceiling = first measured size >= 1.5 x the largest decode batch seen
obs = int(np.nonzero(pd)[0].max()); need = min(R, int(np.ceil(1.5 * obs)))
dceil = next(x for x in dcand if x >= need)
# decode steps must be covered by a graph: uncovered ones get a huge cost (1e9)
tail_d = np.array([1e9 * pd[j + 1:].sum() for j in range(R + 1)])   # decode steps must be covered (as in make_sets2)
# DP for the decode list with the detailed cost table
vd, sd = E.frontier_matrix(pd, H, tail_d, dcand, 40, ceiling=dceil)
# DP for the prefill list (same model as the main method)
fp = E.family(pm, E.family_model(pex, ppad, peag, T, smooth=True), cand=np.array(sorted(k for k in pex if k <= T)))
vp, sp = C.frontier(fp, 40)
sets = json.load(open(a.sets))
# 12 graphs split exactly between the two lists
_, ks = C.allocate([vd, vp], 12)
sets["gp12r"] = dict(dsizes=sd[ks[0]], psizes=sp[ks[1]], K=ks[0] + ks[1])
# priced version (start-up time per graph spread over the server's lifetime)
lam = [1000.0 * a.tau_d * Tp / a.life, 1000.0 * a.tau_p * Tp / a.life]
_, ks = C.priced([vd, vp], lam)
sets["gp_pricedr"] = dict(dsizes=sd[ks[0]], psizes=sp[ks[1]], K=ks[0] + ks[1])
# add the two new sets to the existing sets file
json.dump(sets, open(a.sets, "w"), indent=1)
for k in ("gp12", "gp12r", "gp_priced", "gp_pricedr", "uniform12"):
    if k in sets:
        print(k, sets[k]["dsizes"], sets[k]["psizes"][:10])
print("refs", sorted(pads), "decode ceiling", dceil)
