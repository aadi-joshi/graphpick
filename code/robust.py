# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Robustness: a set tuned for one load, tested at another load.
"""Load-shift robustness: fit a K-graph set at one mean batch, evaluate at another."""
import json
import numpy as np
from scipy.stats import nbinom
import cssel as C, evaluate as E
N = 512
def pmf(mu, r=4.0):
    n = np.arange(0, N + 1); p = nbinom.pmf(n - 1, r, r / (r + mu - 1)); p[0] = 0; return p / p.sum()
mus = [8, 32, 128, 384]
out = []
for g in ["a10g", "l4"]:
    for m in ["q05", "q15", "q7", "olmoe"]:
        cu = E.load_curves(g, m)
        if "c_dec" not in cu or "e_dec" not in cu: continue
        mms = {mu: E.make_multi(cu, pmf(mu), np.zeros(N + 1)) for mu in mus}
        for K in (8, 16):
            sets = {mu: mms[mu].solve(K)[1] for mu in mus}
            # robust set: optimise the average of all loads
            avg = E.make_multi(cu, sum(pmf(mu) for mu in mus) / len(mus), np.zeros(N + 1))
            rob = avg.solve(K)[1]
            for fit in mus:
                for test in mus:
                    mm = mms[test]; d = mm.cost(C.vllm_default(N)); own = mm.cost(sets[test])
                    out.append(dict(gpu=g, model=m, K=K, fit=fit, test=test,
                                    vs_default=mm.cost(sets[fit]) / d - 1, regret=mm.cost(sets[fit]) / own - 1,
                                    robust_vs_default=mm.cost(rob) / d - 1))
json.dump(out, open("res/robust.json", "w"))
for K in (8, 16):
    off = [r for r in out if r["K"] == K and r["fit"] != r["test"]]
    print(f"K={K}: off-load regret median {np.median([r['regret'] for r in off])*100:.2f}% max {max(r['regret'] for r in off)*100:.2f}%;"
          f" off-load vs default: median {np.median([r['vs_default'] for r in off])*100:+.2f}% max {max(r['vs_default'] for r in off)*100:+.2f}%;"
          f" multi-load set vs default: median {np.median([r['robust_vs_default'] for r in out if r['K']==K])*100:+.2f}% max {max(r['robust_vs_default'] for r in out if r['K']==K)*100:+.2f}%")
