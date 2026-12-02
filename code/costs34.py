"""Table of measured family costs (vLLM 0.34): graph benefit, padding cost, capture cost."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# Builds the paper's "measured costs" table (res34/tab_costs34.tex) from the curve sweeps:
#   graph     = GPU ms of a 1-request decode step WITH a graph (c1)
#   no graph  = the same step WITHOUT a graph (e1)  -> e.g. 11.4 vs 5.2 ms = "2.2x faster"
#   pad->256  = extra ms when that 1-request step is padded to the 256 graph
#   token-keyed speed-up = no-graph time / graph time for 64- and 512-token prefill steps
#   per graph = capture time (ms) and memory (MiB) of ONE graph, from vLLM's log
#               (these become the "price" of a graph in priced34.py / make_sets2.py)
# =============================================================================
import json, os, re, sys
import evaluate2 as E

# short model codes used in file names -> full model names
MN = {"q06": "Qwen3-0.6B", "q17": "Qwen3-1.7B", "q4": "Qwen3-4B", "q8": "Qwen3-8B"}
rows = []
# every (GPU, model) pair we measured
for g, m in [("l4", "q06"), ("l4", "q4"), ("l4", "q8"), ("t4", "q06"), ("t4", "q17")]:
    p = f"{g}/res/{g}_{m}"
    if not os.path.exists(f"{p}_dec_exact_L1024.json"):
        continue
    dex, _ = E.load_curve(f"{p}_dec_exact_L1024.json", "decode")
    dpd, _ = E.load_curve(f"{p}_dec_pad_L1024.json", "decode") if os.path.exists(f"{p}_dec_pad_L1024.json") else ({}, None)
    de = f"{p}_dec_eager_L1024.json"
    if not os.path.exists(de) and g == "l4" and m == "q06":
        de = "l4/res/diag_eager1024.json"
    deg, _ = E.load_curve(de, "decode") if os.path.exists(de) else ({}, None)
    r = dict(gpu=g.upper(), model=MN[m], c1=dex.get(1), e1=deg.get(1), pad1=(dpd.get(1, float("nan")) - dex[1]) if dpd else None)
    for t in (64, 512, 2048):
        try:
            pe, _ = E.load_curve(f"{p}_pre_exact.json", "prefill"); pg, _ = E.load_curve(f"{p}_pre_eager.json", "prefill")
            r[f"sp{t}"] = pg[t] / pe[t]
        except Exception:
            r[f"sp{t}"] = None
    for fam, f in (("d", f"logs/{g}_{m}_dec_exact_L1024.log"), ("p", f"logs/{g}_{m}_pre_exact.log")):
        lf = f"{g}/{f}"
        # vLLM logs "Graph capturing finished in X secs, took Y GiB" -> divide by the number
        # of graphs captured in that sweep (112 decode / 97 prefill) to get per-graph cost
        cap = re.findall(r"Graph capturing finished in ([0-9.]+) secs, took ([0-9.]+) GiB", open(lf, errors="ignore").read()) if os.path.exists(lf) else []
        n = 112 if fam == "d" else 97
        r[f"tau_{fam}"] = 1000 * float(cap[-1][0]) / n if cap else None
        r[f"mem_{fam}"] = 1024 * float(cap[-1][1]) / n if cap else None
    rows.append(r)
f = lambda v, fmt: "--" if v is None else fmt % v
L = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
     r" & & \multicolumn{3}{c}{decode, 1 request, 1K context} & \multicolumn{2}{c}{token-keyed speed-up} & \multicolumn{2}{c}{per graph (d/p)}\\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
     r"GPU & Model & graph & no graph & pad$\to$256 & 64 tok. & 512 tok. & ms & MiB\\", r"\midrule"]
for r in rows:
    L.append("%s & %s & %s & %s & %s & %s & %s & %s & %s\\\\" % (
        r["gpu"], r["model"], f(r["c1"], "%.1f"), f(r["e1"], "%.1f"),
        f(r["pad1"], "+%.1f"), f(r["sp64"], "%.2f$\\times$"), f(r["sp512"], "%.2f$\\times$"),
        "%s/%s" % (f(r["tau_d"], "%.0f"), f(r["tau_p"], "%.0f")), "%s/%s" % (f(r["mem_d"], "%.1f"), f(r["mem_p"], "%.1f"))))
L += [r"\bottomrule", r"\end{tabular}"]
os.makedirs("res34", exist_ok=True)
open("res34/tab_costs34.tex", "w").write("\n".join(L))
json.dump(rows, open("res34/costs34.json", "w"), indent=1)
print("\n".join(L))
