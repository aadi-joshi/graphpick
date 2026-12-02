# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Builds the LaTeX tables of the 0.32 study.
import json
import numpy as np
from scipy.stats import nbinom
import cssel as C, evaluate as E
MN = {"q05": "Qwen2.5-0.5B", "q15": "Qwen2.5-1.5B", "q7": "Qwen2.5-7B", "olmoe": "OLMoE-1B-7B"}
GN = {"a10g": "A10G", "l4": "L4"}
cs = json.load(open("res/curve_stats.json"))
L = [r"\begin{tabular}{@{}llrrrrl@{}}", r"\toprule",
     r"GPU & Model & $c(1)$ (ms) & $\times$@1 & $\times$@512 & dom. & largest jumps (size:\,\%)\\", r"\midrule"]
for r in cs:
    j = ", ".join(f"{a}:{b:.0f}" for a, b in sorted(zip(r["jumps"], r["jumpsize"]), key=lambda x: -x[1])[:3])
    mn = MN[r["model"]].replace("Qwen2.5-", "Q").replace("-1B-7B", "")
    L.append(f"{GN[r['gpu']]} & {mn} & {r['c1']:.1f} & {r['speed1']:.2f} & {r['speed512']:.2f} & {r['n_dom_default']} & {j}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open("res/tab_curves.tex", "w").write("\n".join(L))
ls = json.load(open("res/load_sweep.json"))
L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
     r"GPU & Model & $\mu$ & $K^\star$ & OPT$_8$ & OPT$_{16}$ & OPT$_{51}$ & pow2 & no graphs\\", r"\midrule"]
pct = lambda v: f"{v*100:+.1f}"
for r in ls:
    L.append(f"{GN[r['gpu']]} & {MN[r['model']]} & {r['mu']} & {r['K_match']} & {pct(r['dp8'])} & {pct(r['dp16'])} & {pct(r['dp51'])} & {pct(r['pow2'])} & {pct(r['eager_only'])}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open("res/tab_load.tex", "w").write("\n".join(L))
# facts
km = [r["K_match"] for r in ls]
print("Kmatch median", np.median(km), "max", max(km), "min", min(km))
print("dp51 gain range", min(-r["dp51"] for r in ls), max(-r["dp51"] for r in ls))
print("unif8 better than default in", sum(r["unif8"] < 0 for r in ls), "of", len(ls))
print("pow2 range mu>=128", min(r["pow2"] for r in ls if r["mu"] >= 128), max(r["pow2"] for r in ls if r["mu"] >= 128))
print("eager-only better than default:", [(r["gpu"], r["model"], r["mu"], round(r["eager_only"]*100, 2)) for r in ls if r["eager_only"] < 0])
# single-graph case
cu = E.load_curves("a10g", "q05"); N = 512; n = np.arange(0, N + 1); mu = 32; rr = 4.0
pmf = nbinom.pmf(n - 1, rr, rr / (rr + mu - 1)); pmf[0] = 0; pmf /= pmf.sum()
mm = E.make_multi(cu, pmf, np.zeros(N + 1))
v1, S1 = mm.solve(1); ref = mm.cost(C.vllm_default(N))
print("a10g q05 mu=32 K=1:", S1, round((v1 / ref - 1) * 100, 2), "%")
v2, S2 = mm.solve(2); print("K=2:", S2, round((v2 / ref - 1) * 100, 2))
# priced / break-even table
be = json.load(open("res/breakeven.json"))
by = {}
for r in be:
    by.setdefault((r["gpu"], r["model"]), {})[r["mu"]] = r
L = [r"\begin{tabular}{llrrcccc}", r"\toprule",
     r"GPU & Model & $\tau$ (ms) & KV lost & \multicolumn{4}{c}{optimal $K$ by lifetime ($\mu{=}32$ / $128$)}\\",
     r"\cmidrule(lr){5-8}", r" & & & & 1 min & 10 min & 1 h & 1 day\\", r"\midrule"]
for (g, m), d in by.items():
    a, b = d[32], d[128]
    cells = " & ".join(f"{a['K_for_H'][str(H)] if str(H) in a['K_for_H'] else a['K_for_H'][H]} / {b['K_for_H'][str(H)] if str(H) in b['K_for_H'] else b['K_for_H'][H]}" for H in [60, 600, 3600, 86400])
    L.append(f"{GN[g]} & {MN[m]} & {a['tau']*1e3:.0f} & {a['kv_loss512']*100:.0f}\% & {cells}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open("res/tab_priced.tex", "w").write("\n".join(L))
# end-to-end tables (one per GPU)
import os


def pct(v):
    return "--" if v is None else ("%+.1f" % (v * 100)) + r"\%"


if os.path.exists("res/e2e.json"):
    rows = json.load(open("res/e2e.json"))
    TN = {"azure_conv": "Azure-conv", "azure_code": "Azure-code", "burstgpt": "BurstGPT"}
    SN = {"default51": "vLLM default", "default51b": "vLLM default (repeat)", "dp51": r"\sysname$_{51}$",
          "dp16": r"\sysname$_{16}$", "dp10": r"\sysname$_{10}$", "dp8": r"\sysname$_{8}$",
          "pow2": "powers of two", "uniform8": "uniform"}
    order = ["default51", "default51b", "dp51", "dp16", "dp10", "pow2", "dp8", "uniform8"]
    by = {}
    for r in rows:
        by.setdefault((r["gpu"], r["model"], r["trace"], r["rate"]), {})[r["set"]] = r
    for GG in ["a10g", "l4"]:
        L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Capture set & $K$ & $\Delta$GPU graph steps & $\Delta$GPU all & TPOT (ms) & capture (s) & graph (GiB)\\", r"\midrule"]
        for key in sorted(k for k in by if k[0] == GG):
            g, m, t, rate = key
            sets = by[key]
            pinned = len({x["blocks"] for x in sets.values()}) == 1
            head_ = "%s / %s / %s @ %g req/s" % (GN[g], MN[m], TN.get(t, t), rate)
            L.append(r"\multicolumn{7}{l}{\textbf{" + head_ + (r"$^\dagger$" if pinned else "") + r"}}\\")
            for name in order:
                if name not in sets:
                    continue
                r = sets[name]
                cap = "--" if r["cap_s"] is None else "%g" % r["cap_s"]
                gib = "--" if r["cap_gib"] is None else "%g" % r["cap_gib"]
                L.append(r"\quad " + SN.get(name, name) + " & %d & %s & %s & %.1f & %s & %s" % (
                    r["K"], pct(r.get("rel_gpu_elig_s")), pct(r.get("rel_gpu_busy_s")), r["tpot"], cap, gib) + r"\\")
            L.append(r"\midrule")
        L[-1] = r"\bottomrule"
        L.append(r"\end{tabular}")
        open("res/tab_e2e_%s.tex" % GG, "w").write("\n".join(L))

# capture-cost table
if os.path.exists("res/capcost.json"):
    cc = json.load(open("res/capcost.json"))
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"GPU & Model & & \multicolumn{5}{c}{number of captured sizes $K$}\\", r"\cmidrule(lr){4-8}",
         r" & & & 8 & 16 & 64 & 128 & 512\\", r"\midrule"]
    for key, d in sorted(cc.items()):
        g, m = key.split("_")
        byk = {r["K"]: r for r in d["rows"]}
        cell = lambda K, f: f(byk[K]) if K in byk and byk[K]["cap_s"] is not None else "--"
        L.append(f"{GN[g]} & {MN[m]} & capture (s) & " + " & ".join(cell(K, lambda r: "%g" % r["cap_s"]) for K in (8, 16, 64, 128, 512)) + r"\\")
        L.append(r" & & graph pool (GiB) & " + " & ".join(cell(K, lambda r: "%.2f" % r["cap_gib"]) for K in (8, 16, 64, 128, 512)) + r"\\")
        L.append(r" & & KV capacity lost & " + " & ".join(cell(K, lambda r: ("%.1f" % r["kv_loss_pct"]) + r"\%") for K in (8, 16, 64, 128, 512)) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open("res/tab_capcost.tex", "w").write("\n".join(L))
