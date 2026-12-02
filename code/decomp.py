"""Per-run GPU-time decomposition by step type and padded-size band."""
# PLAIN-LANGUAGE GUIDE: a small diagnostic tool. For each run file it splits the total GPU
# time into decode steps and prefill/mixed steps of different sizes, to see WHERE the time
# goes. Usage: python decomp.py "l4/rep/l4_A_eval_*_r1.json"
import json, sys, glob, re
from collections import defaultdict
for f in sorted(glob.glob(sys.argv[1])):
    d = json.load(open(f))
    b = defaultdict(float)
    for nt, npad, nr, full, ms in d["steps"]:
        if nt == nr:
            b["dec"] += ms
        elif nt <= 208:
            b["mix<=208"] += ms
        elif nt <= 512:
            b["mix209-512"] += ms
        else:
            b["mix>512"] += ms
    print(f.split("/")[-1][:34].ljust(34), " ".join(f"{k}={v/1e3:7.2f}s" for k, v in sorted(b.items())), "steps", len(d["steps"]))
