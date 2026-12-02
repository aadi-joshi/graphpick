# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Summary statistics of measured curves.
import json
import numpy as np
import evaluate as E, cssel as C
out = []
for g in ["a10g", "l4"]:
    for m in ["q05", "q15", "q7", "olmoe"]:
        cu = E.load_curves(g, m)
        if "c_dec" not in cu or "e_dec" not in cu:
            continue
        c, e = cu["c_dec"], cu["e_dec"]
        d = C.vllm_default(512)
        dom = [s for s in d if any(c[s] > 1.02 * c[t] for t in d if t > s)]
        chat = np.minimum.accumulate(c[::-1])[::-1]
        nonmono = int(np.sum(c[1:] > 1.02 * chat[1:]))
        sp = e[1:] / c[1:]
        cross = [n for n in range(1, 513) if e[n] / c[n] < 1.10]
        jumps = np.argsort(-(c[2:] - c[1:-1]))[:5] + 1      # step after index
        r = dict(gpu=g, model=m, c1=c[1], c512=c[512], e1=e[1], speed1=sp[0], speed512=sp[-1],
                 first_n_benefit_lt10=cross[0] if cross else None, n_dom_default=len(dom), dom=dom,
                 n_nonmono=nonmono, jumps=sorted((int(j) for j in jumps)),
                 jumpsize=[round(float(c[j + 1] / c[j] - 1) * 100, 1) for j in sorted(jumps)])
        if "c_pre" in cu and "e_pre" in cu:
            cp, ep = cu["c_pre"], cu["e_pre"]
            crossm = [n for n in range(2, 513, 2) if ep[n] / cp[n] < 1.10]
            r.update(pre_speed_small=float(ep[16] / cp[16]), pre_speed512=float(ep[512] / cp[512]),
                     pre_first_lt10=crossm[0] if crossm else None)
        out.append(r)
        print(r)
json.dump(out, open("res/curve_stats.json", "w"), indent=1, default=float)
