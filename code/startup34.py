"""Start-up study (vLLM 0.34, KV not pinned): time to ready, graph capture time, graph memory and KV
capacity per (model, capture set), median over repetitions. Writes res34/tab_startup34.tex and
res34/startup34.json; prints default/set ratios for the text."""
# =============================================================================
# PLAIN-LANGUAGE GUIDE
# START-UP STUDY (paper: "36-45% faster engine start-up, up to 7.6x less graph memory").
# For each model (0.6B, 4B, 8B) and capture set (vLLM default, GraphPick-12,
# GraphPick-priced, no graphs) it reads 3 runs and reports the MEDIAN of:
#   ready   = seconds until the server can accept requests
#   engine  = vLLM's engine initialisation time
#   capture = time spent recording CUDA graphs
#   graphs  = GPU memory taken by the graphs (GiB)
#   KV      = how many tokens of user history fit in memory
# Output: res34/tab_startup34.tex (paper table) and res34/startup34.json.
# =============================================================================
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
# reuse the log reader from e2e34.py
from e2e34 import parse_log

G = sys.argv[1] if len(sys.argv) > 1 else "l4"
MODELS = [("A", "Qwen3-0.6B"), ("C", "Qwen3-4B"), ("D", "Qwen3-8B")]
SETS = [("default", "vLLM default"), ("gp12", r"\sysname-12"), ("gp_priced", r"\sysname-priced"), ("eager", "no graphs")]
res = {}
for c, mname in MODELS:
    for s, _ in SETS:
        rows = []
        for f in sorted(glob.glob(f"{G}/rep/{G}_S{c}_{s}_r*.json")):
            d = json.load(open(f))
            lg = parse_log(f.replace("/rep/", "/logs/rep_").replace(".json", ".log"))
            rows.append(dict(rep=f[-6], init_s=d["init_s"], K=0 if d.get("eager") else len(d["dsizes"]) + len(d["psizes"]),
                             kd=len(d.get("dsizes", [])), kp=len(d.get("psizes", [])),
                             cap_s=lg["cap_s"] or 0.0, cap_gib=lg["cap_gib"] or 0.0, kv=lg["kv_tokens"],
                             compile_s=lg["compile_s"], engine_s=lg["init_engine_s"], ncap=lg.get("ncapture", 0)))
        if rows:
            res[(c, s)] = rows

# median of one metric over the repetitions (median is robust to one slow run)
def med(rows, k):
    v = [r[k] for r in rows if r[k] is not None]
    return float(np.median(v)) if v else float("nan")

out, L = {}, [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
              r"Capture set & $K$ (d+p) & ready & engine & capture & graphs & KV\\",
              r" & & (s) & (s) & (s) & (GiB) & (k tok.)\\",
              r"\midrule"]
for c, mname in MODELS:
    if (c, "default") not in res:
        continue
    for s, lab in SETS:
        rows = res.get((c, s))
        if not rows:
            continue
        m = {k: med(rows, k) for k in ("init_s", "cap_s", "cap_gib", "kv", "compile_s", "engine_s")}
        m["compile_all"] = [r["compile_s"] for r in rows]
        m["K"], m["kd"], m["kp"], m["n"] = rows[0]["K"], rows[0]["kd"], rows[0]["kp"], len(rows)
        m["init_all"] = [round(r["init_s"], 1) for r in rows]
        m["ncap"] = [r["ncap"] for r in rows]
        out[f"{c}/{s}"] = m
        kk = "0" if s == "eager" else f"{m['K']} ({m['kd']}+{m['kp']})"
        cap = "--" if s == "eager" else f"{m['cap_s']:.0f}"
        gib = "--" if s == "eager" else f"{m['cap_gib']:.2f}"
        if s == "default":
            L.append(r"\multicolumn{7}{@{}l}{\textbf{%s}}\\" % mname)
        L.append(f"\\quad {lab} & {kk} & {m['init_s']:.1f} & {m['engine_s']:.1f} & {cap} & {gib} & {m['kv'] / 1e3:.1f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
os.makedirs("res34", exist_ok=True)
open("res34/tab_startup34.tex", "w").write("\n".join(L))
json.dump(out, open("res34/startup34.json", "w"), indent=1)
for k, m in out.items():
    print(f"{k:16s} n={m['n']} K={m['K']:3d} ready={m['init_s']:6.1f} {m['init_all']} engine={m['engine_s']:5.1f} "
          f"cap={m['cap_s']:5.1f}s gib={m['cap_gib']:.2f} kv={m['kv']:.0f} compile={m['compile_all']} ncap={m['ncap']}")
# ratios quoted in the paper: how much faster / smaller GraphPick is than the default
for c, mname in MODELS:
    d = out.get(f"{c}/default")
    for s in ("gp12", "gp_priced"):
        x = out.get(f"{c}/{s}")
        if d and x:
            print(f"{mname:11s} {s:9s} capture x{d['cap_s'] / max(x['cap_s'], 1e-9):5.1f}  memory x{d['cap_gib'] / max(x['cap_gib'], 1e-9):5.1f}"
                  f"  ready -{d['init_s'] - x['init_s']:5.1f}s ({100 * (d['init_s'] - x['init_s']) / d['init_s']:.0f}%)"
                  f"  engine -{d['engine_s'] - x['engine_s']:5.1f}s ({100 * (d['engine_s'] - x['engine_s']) / d['engine_s']:.0f}%)"
                  f"  KV +{100 * (x['kv'] / d['kv'] - 1):.1f}%")
