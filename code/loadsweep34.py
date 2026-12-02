"""Model-based load sweep on the vLLM 0.34 decode family (measured separable model).
For each (gpu, model) and synthetic decode-batch distribution (negative binomial, mean mu),
report: K* = graphs GraphPick needs to match vLLM's 35 default decode graphs; the gain of
GraphPick at equal count; powers of two and uniform at small K; and the predicted cost of the
full-graph model's choice (to show what the wrong model would pick)."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# A "what-if" study on the MODEL (no new GPU runs): instead of real traffic, it uses
# synthetic batch-size distributions (light load mu = 4 ... heavy load mu = 128) and asks:
#   K*        = how few graphs GraphPick needs to match vLLM's 35 default decode graphs
#   gp8/12/35 = GraphPick's predicted gain with 8/12/35 graphs
#   pow2, unif12 = the simple baselines
#   fullmodel12  = what you would pick if you trusted the old "padded = full step" model
# Output: res34/loadsweep34.json
# =============================================================================
import glob, json, os, re, sys
import numpy as np
from scipy.stats import nbinom
import cssel as C
import evaluate2 as E

R = 256
out = []
for f in sorted(glob.glob("l4/res/l4_*_dec_exact_L*.json") + glob.glob("t4/res/t4_*_dec_exact_L*.json")):
    m = re.match(r"(\w+)/res/(\w+?)_(\w+?)_dec_exact_L(\d+)\.json", f)
    if not m:
        continue
    _, g, mod, L = m.groups()
    padf = f.replace("dec_exact", "dec_pad")
    if not os.path.exists(padf):
        continue
    ex, _ = E.load_curve(f, "decode"); pdc, _ = E.load_curve(padf, "decode")
    model = E.family_model(ex, pdc, None, R, smooth=True)
    c_full = E.densify(ex, R)                      # full-graph model h_n(s) = c(s)
    cand = np.array(sorted(k for k in ex if k <= R))
    dd, _ = E.vllm034_default(R)
    for mu in (4, 16, 48, 128):
        # synthetic histogram: negative binomial distribution of batch sizes with mean ~mu
        n = np.arange(R + 1); r = 4.0
        p = nbinom.pmf(n - 1, r, r / (r + mu - 1)); p[0] = 0; p /= p.sum()
        fam = E.family(p, model, cand=cand)
        vals, sets = C.frontier(fam, 35, ceiling=R)
        ref = fam.cost(dd)
        kstar = next((k for k in range(1, 36) if vals[k] <= ref * (1 + 1e-4)), None)
        # what the full-graph model would choose with 12 graphs, evaluated under the measured model
        wrong = C.Multi([(p, c_full, np.full(R + 1, 1e9))], R, cand=cand)
        _, wsets = C.frontier(wrong, 12, ceiling=R)
        row = dict(gpu=g, model=mod, L=int(L), mu=mu, kstar=kstar, gp35=vals[35] / ref - 1,
                   gp12=vals[12] / ref - 1, gp8=vals[8] / ref - 1,
                   pow2=fam.cost(sorted({2 ** i for i in range(9)})) / ref - 1,
                   unif12=fam.cost(sorted({round(R * (i + 1) / 12) for i in range(12)})) / ref - 1,
                   fullmodel12=fam.cost(wsets[12]) / ref - 1, convex=bool(C.is_convex(vals[1:])))
        out.append(row)
        print(f"{g} {mod} L={L} mu={mu:3d} K*={kstar} gp8={100*row['gp8']:+.2f}% gp12={100*row['gp12']:+.2f}% "
              f"gp35={100*row['gp35']:+.2f}% pow2={100*row['pow2']:+.2f}% unif12={100*row['unif12']:+.2f}% "
              f"fullmodel12={100*row['fullmodel12']:+.2f}% convex={row['convex']}")
os.makedirs("res34", exist_ok=True)
json.dump(out, open("res34/loadsweep34.json", "w"), indent=1)
