# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Priced version: is a graph's capture time worth its speed-up?
"""Priced CSS: per-size capture time tau (from curve runs) vs marginal GPU-time saving."""
import json
import numpy as np
from scipy.stats import nbinom
import cssel as C, evaluate as E

N = 512
out = []
for g in ["a10g", "l4"]:
    for m in ["q05", "q15", "q7", "olmoe"]:
        try:
            full = json.load(open(f"res/{g}_{m}_dec_full.json")); eag = json.load(open(f"res/{g}_{m}_dec_eager.json"))
        except Exception:
            continue
        tau = (full["init_s"] - eag["init_s"]) / 512.0          # s per captured size (FULL + PIECEWISE)
        kv_loss = 1 - full["num_gpu_blocks"] / eag["num_gpu_blocks"]
        cu = E.load_curves(g, m)
        for mu in [32, 128]:
            n = np.arange(0, N + 1); r = 4.0
            pmf = nbinom.pmf(n - 1, r, r / (r + mu - 1)); pmf[0] = 0; pmf /= pmf.sum()
            mm = E.make_multi(cu, pmf, np.zeros(N + 1))
            fr = mm.solve(51, return_all=True)
            opt = np.array([mm.cost([])] + [v for v, _ in fr])           # ms per step, K=0..51
            gain = opt[:-1] - opt[1:]                                    # saving of the K-th graph
            step_ms = opt[-1]
            # break-even serving time for the K-th graph: tau / (gain per step) * step time
            be = [tau * 1e3 / gk * step_ms / 1e3 if gk > 1e-9 else float("inf") for gk in gain]
            # K chosen by the priced rule for an instance that lives H seconds
            choose = {}
            for H in [60, 600, 3600, 86400]:
                steps = H * 1e3 / step_ms
                lam = tau * 1e3 / steps                                   # ms of capture per step
                K = int(np.argmin(opt + lam * np.arange(len(opt))))   # exact priced optimum
                choose[H] = K
            out.append(dict(gpu=g, model=m, mu=mu, tau=tau, kv_loss512=kv_loss, gain=gain.tolist(),
                            breakeven_s=be, K_for_H=choose, step_ms=step_ms))
            print(f"{g} {m:5s} mu={mu:3d} tau={tau*1e3:5.0f}ms/size kvloss@512={kv_loss*100:4.1f}% "
                  f"K(1min)={choose[60]} K(10min)={choose[600]} K(1h)={choose[3600]} K(1d)={choose[86400]} "
                  f"BE(K=2)={be[1]:.0f}s BE(K=8)={be[7]:.0f}s BE(K=16)={be[15]:.0f}s")
json.dump(out, open("res/breakeven.json", "w"))
