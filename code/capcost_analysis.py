# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Start-up cost vs number of graphs.
"""Start-up cost vs number of captured sizes, parsed from jobs_capcost.sh logs
(capture seconds, graph pool GiB, KV-cache tokens)."""
import glob, json, re
import numpy as np

rows = []
for log in glob.glob("logs/cap_*.log"):
    m = re.match(r"logs/cap_(a10g|l4)_([a-z0-9]+)_(.+)\.log", log)
    if not m:
        continue
    gpu, model, spec = m.groups()
    txt = open(log, errors="ignore").read()
    cap = re.search(r"Graph capturing finished in ([0-9.]+) secs, took ([0-9.]+) GiB", txt)
    kv = re.search(r"GPU KV cache size: ([0-9,]+) tokens", txt)
    K = 0 if spec == "eager" else int(spec.replace("of", ":").split(":")[0])
    rows.append(dict(gpu=gpu, model=model, K=K, cap_s=float(cap.group(1)) if cap else (0.0 if K == 0 else None),
                     cap_gib=float(cap.group(2)) if cap else (0.0 if K == 0 else None),
                     kv_tokens=int(kv.group(1).replace(",", "")) if kv else None))
rows.sort(key=lambda r: (r["gpu"], r["model"], r["K"]))
out = {}
for g, mdl in sorted({(r["gpu"], r["model"]) for r in rows}):
    rs = [r for r in rows if r["gpu"] == g and r["model"] == mdl]
    base = next((r for r in rs if r["K"] == 0 and r["kv_tokens"]), None)
    print(f"== {g} {mdl}")
    for r in rs:
        kvl = (1 - r["kv_tokens"] / base["kv_tokens"]) * 100 if base and r["kv_tokens"] else float("nan")
        r["kv_loss_pct"] = kvl
        print(f"  K={r['K']:4d} capture={r['cap_s']}s graph={r['cap_gib']}GiB KV tokens={r['kv_tokens']} KV loss={kvl:5.1f}%")
    pts = [r for r in rs if r["K"] > 0 and r["cap_s"] is not None]
    if len(pts) >= 3:
        ks = np.array([r["K"] for r in pts]); cs = np.array([r["cap_s"] for r in pts]); gs = np.array([r["cap_gib"] for r in pts])
        a, b = np.polyfit(ks, cs, 1); a2, b2 = np.polyfit(ks, gs, 1)
        print(f"  fit: capture = {b:.2f} s + {a*1e3:.0f} ms/size ; graph pool = {b2:.3f} GiB + {a2*1024:.1f} MiB/size")
        out[f"{g}_{mdl}"] = dict(cap_intercept=b, cap_per_size=a, mem_intercept=b2, mem_per_size=a2, rows=rs)
json.dump(out, open("res/capcost.json", "w"), indent=1)
