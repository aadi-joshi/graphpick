# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. What-if study over load levels; the 0.34 version is loadsweep34.py.
"""Model-based sweep over load (mean decode batch) for every measured (gpu, model)."""
import json
import numpy as np
from scipy.stats import nbinom
import cssel as C, evaluate as E

N = E.NMAX
out = []
for g in ["a10g", "l4"]:
    for m in ["q05", "q15", "q7", "olmoe"]:
        cu = E.load_curves(g, m)
        if "c_dec" not in cu or "e_dec" not in cu:
            continue
        for mu in [8, 32, 128, 384]:
            n = np.arange(0, N + 1)
            r = 4.0                                   # dispersion (CV ~ 0.5)
            pmf = nbinom.pmf(n - 1, r, r / (r + mu - 1))
            pmf[0] = 0
            pmf /= pmf.sum()
            mm = E.make_multi(cu, pmf, np.zeros(N + 1))
            ref = mm.cost(C.vllm_default(N))
            fr = mm.solve(51, return_all=True)
            rel = [v / ref - 1 for v, _ in fr]
            kmatch = next((k + 1 for k, v in enumerate(rel) if v <= 0), None)
            row = dict(gpu=g, model=m, mu=mu, dp4=rel[3], dp8=rel[7], dp16=rel[15], dp51=rel[50],
                       K_match=kmatch, pow2=mm.cost(C.pow2(N)) / ref - 1,
                       unif8=mm.cost(C.uniform(8, N)) / ref - 1, K_used51=len(fr[50][1]),
                       eager_only=mm.cost([]) / ref - 1, padded_model="h_pad512" in cu)
            out.append(row)
            print(f"{g:5s} {m:6s} mu={mu:3d} Kmatch={kmatch} dp4={rel[3]*100:+6.2f}% dp8={rel[7]*100:+6.2f}% "
                  f"dp16={rel[15]*100:+6.2f}% dp51={rel[50]*100:+6.2f}% (uses {len(fr[50][1])}) pow2={row['pow2']*100:+6.2f}% "
                  f"unif8={row['unif8']*100:+6.2f}% eager-only={row['eager_only']*100:+6.2f}%")
json.dump(out, open("res/load_sweep.json", "w"), indent=1)
