"""GraphPick with the piecewise-separable decode model (several padded references), solved by the
exact matrix DP (evaluate2.frontier_matrix); token-keyed family as in make_sets2. Adds sets
'gp12r' and 'gp_pricedr' to an existing sets file."""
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
R, T = 256, 2048
p = f"res/{a.gpu}_{a.model}"
dex, _ = E.load_curve(f"{p}_dec_exact_L{a.ctx}.json", "decode")
pads = {R: E.load_curve(f"{p}_dec_pad_L{a.ctx}.json", "decode")[0]}
for r in (16, 64):
    f = f"{p}_dec_pad{r}_L{a.ctx}.json"
    if os.path.exists(f):
        pads[r] = E.load_curve(f, "decode")[0]
H = E.piecewise_H(dex, pads, R)
pex, _ = E.load_curve(f"{p}_pre_exact.json", "prefill"); ppad, _ = E.load_curve(f"{p}_pre_pad.json", "prefill")
peag, _ = E.load_curve(f"{p}_pre_eager.json", "prefill")
pd, pm, info = E.step_hist(a.profile, R, T)
Tp = json.load(open(a.profile))["makespan"]
dcand = sorted(k for k in dex if k <= R)
obs = int(np.nonzero(pd)[0].max()); need = min(R, int(np.ceil(1.5 * obs)))
dceil = next(x for x in dcand if x >= need)
tail_d = np.array([1e9 * pd[j + 1:].sum() for j in range(R + 1)])   # decode steps must be covered (as in make_sets2)
vd, sd = E.frontier_matrix(pd, H, tail_d, dcand, 40, ceiling=dceil)
fp = E.family(pm, E.family_model(pex, ppad, peag, T, smooth=True), cand=np.array(sorted(k for k in pex if k <= T)))
vp, sp = C.frontier(fp, 40)
sets = json.load(open(a.sets))
_, ks = C.allocate([vd, vp], 12)
sets["gp12r"] = dict(dsizes=sd[ks[0]], psizes=sp[ks[1]], K=ks[0] + ks[1])
lam = [1000.0 * a.tau_d * Tp / a.life, 1000.0 * a.tau_p * Tp / a.life]
_, ks = C.priced([vd, vp], lam)
sets["gp_pricedr"] = dict(dsizes=sd[ks[0]], psizes=sp[ks[1]], K=ks[0] + ks[1])
json.dump(sets, open(a.sets, "w"), indent=1)
for k in ("gp12", "gp12r", "gp_priced", "gp_pricedr", "uniform12"):
    if k in sets:
        print(k, sets[k]["dsizes"], sets[k]["psizes"][:10])
print("refs", sorted(pads), "decode ceiling", dceil)
