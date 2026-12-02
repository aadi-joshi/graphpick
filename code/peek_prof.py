# PLAIN-LANGUAGE NOTE: THROWAWAY INSPECTION SCRIPT used while debugging measurements; not part of the method or the results. Prints a profiling replay's histogram.
import json, sys
import numpy as np
d = json.load(open(sys.argv[1]))
dec = [r for r in d["sched"] if r[1] == r[2]]; mix = [r for r in d["sched"] if r[1] != r[2]]
db = np.array([r[1] for r in dec]); mt = np.array([r[2] for r in mix])
print("steps", len(d["sched"]), "decode", len(dec), "mixed", len(mix))
print("decode batch pct (10,50,90,99,max):", np.percentile(db, [10, 50, 90, 99]).round(1), db.max())
print("mixed tokens pct (10,50,90,99,max):", np.percentile(mt, [10, 50, 90, 99]).round(1), mt.max(),
      "frac>512:", round(float((mt > 512).mean()), 3), "frac==2048:", round(float((mt == 2048).mean()), 3))
st = d["steps"]
gd = sum(s[4] for s in st if s[0] == s[2]); gm = sum(s[4] for s in st if s[0] != s[2])
print("GPU s decode %.1f mixed %.1f ; mean ctx/req in decode %.0f" % (gd / 1e3, gm / 1e3, np.mean([r[3] / r[1] for r in dec])))
print("thr %.0f tok/s tpot %.1f ms ttft %.2f s makespan %.0f s blocks %d" % (d["throughput"], 1e3 * d["mean_tpot"], d["mean_ttft"], d["makespan"], d["num_gpu_blocks"]))
