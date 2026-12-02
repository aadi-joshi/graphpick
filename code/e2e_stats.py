# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Statistics over repeated end-to-end runs.
import json
import numpy as np
rows = json.load(open("res/e2e.json"))
by = {}
for r in rows:
    by.setdefault((r["gpu"], r["model"], r["trace"], r["rate"]), {})[r["set"]] = r
small = ["dp8", "dp10", "dp16"]
el, cap_ratio, mem_ratio, noise, p2, un, d51, dec_small = [], [], [], [], [], [], [], []
for k, s in by.items():
    if "default51" not in s:
        continue
    D = s["default51"]
    for n in small:
        if n in s:
            el.append(s[n]["rel_gpu_elig_s"]); dec_small.append(s[n]["rel_gpu_dec_s"])
            if D["cap_s"] and s[n]["cap_s"]:
                cap_ratio.append(s[n]["cap_s"] / D["cap_s"]); mem_ratio.append(s[n]["cap_gib"] / D["cap_gib"])
    if "default51b" in s: noise.append(s["default51b"]["rel_gpu_elig_s"])
    if "pow2" in s: p2.append((s["pow2"]["rel_gpu_elig_s"], s["pow2"]["rel_gpu_dec_s"]))
    if "uniform8" in s: un.append((s["uniform8"]["rel_gpu_elig_s"], s["uniform8"]["rel_gpu_dec_s"]))
    if "dp51" in s: d51.append(s["dp51"]["rel_gpu_elig_s"])
print("configs", len(by))
print("small DP sets: elig range %.2f..%.2f%%  dec range %.2f..%.2f%%" % (min(el)*100, max(el)*100, min(dec_small)*100, max(dec_small)*100))
print("capture time ratio %.2f..%.2f  graph mem ratio %.2f..%.2f" % (min(cap_ratio), max(cap_ratio), min(mem_ratio), max(mem_ratio)))
print("repeat noise elig: %s" % [round(x*100, 2) for x in noise])
print("pow2 elig/dec: %s" % [(round(a*100, 2), round(b*100, 2)) for a, b in p2])
print("uniform elig/dec: %s" % [(round(a*100, 2), round(b*100, 2)) for a, b in un])
print("dp51 elig: %s" % [round(x*100, 2) for x in d51])
