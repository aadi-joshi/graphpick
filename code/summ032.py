# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Short summary table of the 0.32 end-to-end runs.
"""Compact summary of the vLLM 0.32 end-to-end study (single runs + one repeated default)."""
import json
rows = json.load(open("res/e2e.json"))
GN = {"a10g": "A10G", "l4": "L4"}
MN = {"q05": "Qwen2.5-0.5B", "q15": "Qwen2.5-1.5B", "q7": "Qwen2.5-7B", "olmoe": "OLMoE-1B-7B"}
TN = {"azure_conv": "Az-conv", "azure_code": "Az-code", "burstgpt": "BurstGPT"}
by = {}
for r in rows:
    by.setdefault((r["gpu"], r["model"], r["trace"], r["rate"]), {})[r["set"]] = r
L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
     r"Configuration & noise & \sysname$_{8\text{--}16}$ & uniform$_8$ & pow2$_{10}$ & capture (s)\\", r"\midrule"]
summ = []
for k in sorted(by):
    s = by[k]
    pct = lambda v: "%+.1f" % (100 * v)
    gp = [s[n]["rel_gpu_elig_s"] for n in ("dp8", "dp10", "dp16") if n in s]
    noise = s.get("default51b", {}).get("rel_gpu_elig_s")
    caps = [s[n]["cap_s"] for n in ("dp8", "dp10", "dp16") if n in s and s[n]["cap_s"] is not None]
    gib = [s[n]["cap_gib"] for n in ("dp8", "dp10", "dp16") if n in s and s[n]["cap_gib"] is not None]
    name = "%s/%s/%s" % (GN[k[0]], MN[k[1]].replace("Qwen2.5-", "Q").replace("-1B-7B", ""), TN.get(k[2], k[2]))
    L.append("%s & %s & %s..%s & %s & %s & %s / %s\\\\" % (
        name, "--" if noise is None else pct(noise), pct(min(gp)), pct(max(gp)),
        pct(s["uniform8"]["rel_gpu_elig_s"]), pct(s["pow2"]["rel_gpu_elig_s"]),
        "%g" % s["default51"]["cap_s"], "%g-%g" % (min(caps), max(caps))))
    summ.append(dict(cfg=name, noise=noise, gp_min=min(gp), gp_max=max(gp), unif=s["uniform8"]["rel_gpu_elig_s"],
                     pow2=s["pow2"]["rel_gpu_elig_s"], cap_def=s["default51"]["cap_s"], cap_gp=caps,
                     gib_def=s["default51"]["cap_gib"], gib_gp=gib))
L += [r"\bottomrule", r"\end{tabular}"]
open("res34/tab_e2e032.tex", "w").write("\n".join(L))
json.dump(summ, open("res34/e2e032_summary.json", "w"), indent=1)
print("\n".join(L))
