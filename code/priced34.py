"""How many graphs are worth capturing, as a function of instance lifetime (vLLM 0.34).
For each configuration, the profiled histograms and measured family models give per-family
frontiers OPT_f(k); capture time per graph (from the curve sweeps) prices each graph; the priced
optimum is computed separably per family (Theorem 6(iii))."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# Answers "HOW MANY graphs should a server record?" (paper: 3-8 for a 1-minute server,
# 6-37 for an hour, 21-55 for a day; vLLM always records 86).
# Each graph gets a PRICE = its capture (start-up) time spread over the server's lifetime:
# a short-lived server pays a lot per graph, a long-lived one very little.
# For each lifetime, cssel.priced() picks, per list, the k minimising step cost + price * k.
# Output: res34/priced34.json and the paper table res34/tab_priced34.tex.
# =============================================================================
import json, os, sys
import numpy as np
import cssel as C
import evaluate2 as E

# configurations: (GPU, config letter, model code, context length)
CFGS = [("l4", "A", "q06", 1024), ("l4", "B", "q06", 512), ("l4", "C", "q4", 1024), ("l4", "M", "q8", 1024),
        ("l4", "F", "q06", 1024), ("t4", "A", "q06", 1024), ("t4", "B", "q06", 512), ("t4", "E", "q17", 1024)]
costs = {(r["gpu"].lower(), r["model"]): r for r in json.load(open("res34/costs34.json"))}
MN = {"q06": "Qwen3-0.6B", "q17": "Qwen3-1.7B", "q4": "Qwen3-4B", "q8": "Qwen3-8B"}
LIFE = [("1 min", 60), ("10 min", 600), ("1 h", 3600), ("1 day", 86400)]
R, T = 256, 2048
out = []
for g, cfg, m, L in CFGS:
    prof = f"{g}/rep/{g}_{'D' if cfg == 'M' else cfg}_prof.json"
    p = f"{g}/res/{g}_{m}"
    if not (os.path.exists(prof) and os.path.exists(f"{p}_pre_eager.json")):
        continue
    cst = costs.get((g, MN[m]))
    if not cst or cst.get("tau_d") is None:
        continue
    dex, _ = E.load_curve(f"{p}_dec_exact_L{L}.json", "decode"); dpad, _ = E.load_curve(f"{p}_dec_pad_L{L}.json", "decode")
    pex, _ = E.load_curve(f"{p}_pre_exact.json", "prefill"); ppad, _ = E.load_curve(f"{p}_pre_pad.json", "prefill")
    peag, _ = E.load_curve(f"{p}_pre_eager.json", "prefill")
    pd, pm, info = E.step_hist(prof, R, T)
    Tp = json.load(open(prof))["makespan"]
    dcand = np.array(sorted(k for k in dex if k <= R)); pcand = np.array(sorted(k for k in pex if k <= T))
    obs = int(np.nonzero(pd)[0].max()); need = min(R, int(np.ceil(1.5 * obs)))
    dceil = int(dcand[dcand >= need][0])
    fd = E.family(pd, E.family_model(dex, dpad, None, R, smooth=True), cand=dcand)
    fp = E.family(pm, E.family_model(pex, ppad, peag, T, smooth=True), cand=pcand)
    # best cost for every number of graphs k (0..60), for each list
    vd, _ = C.frontier(fd, 60, ceiling=dceil); vp, _ = C.frontier(fp, 60)
    dd, dp_ = E.vllm034_default(R, T)
    ref = fd.cost(dd) + fp.cost(dp_)
    row = dict(gpu=g, cfg=cfg, model=m, step_ms=ref / max(1, sum(pd) + sum(pm)))
    for name, H in LIFE:
        lam = [cst["tau_d"] * Tp / H, cst["tau_p"] * Tp / H]        # ms of GPU time per graph, profile units
        _, ks = C.priced([vd, vp], lam)
        row[name] = dict(kd=ks[0], kp=ks[1], rel=(vd[ks[0]] + vp[ks[1]]) / ref - 1,
                         startup_s=(ks[0] * cst["tau_d"] + ks[1] * cst["tau_p"]) / 1000)
    row["default_startup_s"] = (len(dd) * cst["tau_d"] + len(dp_) * cst["tau_p"]) / 1000
    out.append(row)
    print(g, cfg, m, " ".join(f"{n}: {row[n]['kd']}+{row[n]['kp']} ({100*row[n]['rel']:+.2f}%, {row[n]['startup_s']:.1f}s)" for n, _ in LIFE),
          f"| default 35+51 capture {row['default_startup_s']:.1f}s")
json.dump(out, open("res34/priced34.json", "w"), indent=1)
L_ = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
      r"GPU & Config & 1 min & 10 min & 1 h & 1 day\\", r"\midrule"]
for r in out:
    L_.append("%s & %s & %s\\\\" % (r["gpu"].upper(), r["cfg"], " & ".join("%d+%d" % (r[n]["kd"], r[n]["kp"]) for n, _ in LIFE)))
L_ += [r"\bottomrule", r"\end{tabular}"]
open("res34/tab_priced34.tex", "w").write("\n".join(L_))
