# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Checks whether recording graphs above 512 tokens helps.
"""Does capturing above 512 tokens help?  Uses PIECEWISE/eager curves measured at
multiples of 32 up to 2048 (jobs_ceiling.sh) and mixed-step histograms from real profiles."""
import glob, json, re
import numpy as np
import cssel as C

NB = 2048


def curve(path):
    d = json.load(open(path))
    by = {}
    for rep, nreq, ntok, dt, fwd, npad, full in d["rows"]:
        if nreq == ntok:
            continue
        by.setdefault(npad or ntok, []).append(fwd)
    xs = np.array(sorted(k for k in by if k <= 4096))
    ys = np.array([np.median(by[k]) for k in xs])
    return xs, ys


def interp(xs, ys, n):
    return np.interp(n, xs, ys)


out = []
for g in ["a10g", "l4"]:
    for m in ["q05", "q15"]:
        try:
            xp, yp = curve(f"res/{g}_{m}_ceil_pw.json")
            xe, ye = curve(f"res/{g}_{m}_ceil_eager.json")
        except Exception as ex:
            continue
        n = np.arange(0, NB + 1)
        c = interp(xp[xp <= NB], yp[xp <= NB], n)
        e = interp(xe, ye, n)
        ratio = {int(s): float(e[s] / c[s]) for s in (256, 512, 768, 1024, 1536, 2048)}
        # mixed-step histograms from any profile of this (gpu, model)
        for prof in glob.glob(f"rep/{g}_{m}_*_prof.json"):
            d = json.load(open(prof))
            pm = np.zeros(NB + 1)
            for t, nreq, ntok in d["sched"]:
                if nreq != ntok and ntok <= NB:
                    pm[ntok] += 1
            if pm.sum() == 0:
                continue
            cand512 = list(range(32, 513, 32))
            cand2048 = list(range(32, NB + 1, 32))
            m512 = C.Multi([(pm, c, e)], NB, cand=cand512)
            m2048 = C.Multi([(pm, c, e)], NB, cand=cand2048)
            v512, S512 = m512.solve(16)
            v2048, S2048 = m2048.solve(64)
            v512d = m512.cost([s for s in C.vllm_default(512)])
            vup4k = m2048.cost(C.vllm_default(512) + list(range(1024, 2049, 512)))   # "up to 2K" style
            row = dict(gpu=g, model=m, prof=prof, ratio=ratio, frac_mixed_gt512=float(pm[513:].sum() / pm.sum()),
                       default512=v512d, opt512=v512, opt2048=v2048, S2048=S2048,
                       naive_extend=vup4k, gain_extend_opt=1 - v2048 / v512d, gain_naive=1 - vup4k / v512d)
            out.append(row)
            print(g, m, prof.split("/")[-1], "e/c:", {k: round(v, 2) for k, v in ratio.items()},
                  f"mixed>512={row['frac_mixed_gt512']*100:.0f}% opt2048 vs default: {row['gain_extend_opt']*100:+.2f}% "
                  f"naive extend (1024,1536,2048): {row['gain_naive']*100:+.2f}% maxS={max(S2048) if S2048 else 0}")
json.dump(out, open("res/ceiling.json", "w"), indent=1)
