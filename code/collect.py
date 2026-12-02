# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Collects end-to-end results into a table.
"""Collect end-to-end replay results into a table (relative to vLLM default)."""
import glob, json, os, re
import numpy as np

rows = []
for f in sorted(glob.glob("rep/*_eval_*.json")):
    m = re.match(r"rep/(a10g|l4)_([a-z0-9]+)_(.+)_r([0-9.]+)_eval_(.+)\.json", f)
    if not m:
        continue
    gpu, model, trace, rate, name = m.groups()
    d = json.load(open(f))
    log = f"logs/rep_{gpu}_{model}_{trace}_r{rate}_eval_{name}.log"
    cap_s = cap_gib = None
    if os.path.exists(log):
        for line in open(log, errors="ignore"):
            mm = re.search(r"Graph capturing finished in ([0-9.]+) secs, took ([0-9.]+) GiB", line)
            if mm:
                cap_s, cap_gib = float(mm.group(1)), float(mm.group(2))
    steps = d["steps"]
    rows.append(dict(gpu=gpu, model=model, trace=trace, rate=float(rate), set=name, K=d["ncaptured"],
                     gpu_busy_s=d["gpu_busy_ms"] / 1e3,
                     gpu_elig_s=sum(x[4] for x in steps if x[0] <= 512) / 1e3,
                     gpu_dec_s=sum(x[4] for x in steps if x[0] <= 512 and x[0] == x[2]) / 1e3, thr=d["throughput"], tpot=d["mean_tpot"] * 1e3,
                     p99_tpot=d["p99_tpot"] * 1e3, ttft=d["mean_ttft"], p99_ttft=d["p99_ttft"],
                     lat=d["mean_lat"], makespan=d["makespan"], init_s=d["init_s"], blocks=d["num_gpu_blocks"],
                     cap_s=cap_s, cap_gib=cap_gib, nsteps=d["nsteps"],
                     padded_frac=float(np.sum([s[1] - s[0] for s in steps]) / max(1, np.sum([s[0] for s in steps])))))
by = {}
for r in rows:
    by.setdefault((r["gpu"], r["model"], r["trace"], r["rate"]), {})[r["set"]] = r
for key, sets in by.items():
    base = sets.get("default51")
    for name, r in sets.items():
        if base:
            for k in ("gpu_busy_s", "gpu_elig_s", "gpu_dec_s", "thr", "tpot", "p99_tpot", "ttft", "blocks", "init_s"):
                r["rel_" + k] = r[k] / base[k] - 1 if base[k] else None
json.dump(rows, open("res/e2e.json", "w"), indent=1)
order = ["default51", "default51b", "dp51", "dp16", "dp10", "pow2", "dp8", "uniform8"]
for key, sets in sorted(by.items()):
    print("==", *key)
    for name in order:
        if name not in sets:
            continue
        r = sets[name]
        print(f"  {name:10s} K={r['K']:3d} gpu={r['gpu_busy_s']:7.2f}s ({(r.get('rel_gpu_busy_s') or 0)*100:+6.2f}%) elig={(r.get('rel_gpu_elig_s') or 0)*100:+6.2f}% dec={(r.get('rel_gpu_dec_s') or 0)*100:+6.2f}% "
              f"thr={r['thr']:7.1f} ({(r.get('rel_thr') or 0)*100:+6.2f}%) tpot={r['tpot']:6.2f}ms p99tpot={r['p99_tpot']:6.1f} "
              f"ttft={r['ttft']:6.3f}s pad={r['padded_frac']*100:5.1f}% blocks={r['blocks']} cap={r['cap_s']}s/{r['cap_gib']}GiB init={r['init_s']:.0f}s")
