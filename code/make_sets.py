# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Chooses capture sets (DP + baselines); the vLLM 0.34 version is make_sets2.py.
"""Compute capture sets (DP + baselines) from curves and a profiled workload."""
import argparse, json
import numpy as np
import cssel as C
import evaluate as E

ap = argparse.ArgumentParser()
ap.add_argument("--gpu"); ap.add_argument("--model"); ap.add_argument("--profile"); ap.add_argument("--out")
a = ap.parse_args()
cur = E.load_curves(a.gpu, a.model)
pd, pm, info = E.step_dist(a.profile)
mm = E.make_multi(cur, pd, pm)
N = E.NMAX
sets = {"default51": C.vllm_default(N), "pow2": C.pow2(N), "uniform8": C.uniform(8, N)}
for K in (8, 10, 16, 51):
    sets[f"dp{K}"] = mm.solve(K)[1]
sets["default51b"] = C.vllm_default(N)
out = {k: dict(S=v, K=len(v), pred=mm.cost(v)) for k, v in sets.items()}
ref = mm.cost(list(range(1, N + 1)))
for k in out:
    out[k]["pred_rel"] = out[k]["pred"] / ref - 1
out["_info"] = info
json.dump(out, open(a.out, "w"))
for k, v in out.items():
    if not k.startswith("_"):
        print(k, v["K"], round(v["pred_rel"] * 100, 2), "%", v["S"][:20])
