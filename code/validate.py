# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Cost-model validation; the 0.34 version is validate34.py.
"""Cost-model validation: predicted vs measured GPU-time difference between capture sets.

Prediction uses the default run's own step sequence (shape n, uniform-decode or mixed) and the
measured curves: pred(S) - pred(D) = sum_steps [c_k(sigma_S(n)) - c_k(sigma_D(n))] (eager if
uncovered).  Measurement: sum of forward times over graph-eligible steps (n <= 512) in each run.
"""
import glob, json, re
import numpy as np
import cssel as C, evaluate as E

out = []
for f in sorted(glob.glob("rep/*_eval_default51.json")):
    m = re.match(r"rep/(a10g|l4)_([a-z0-9]+)_(.+)_r([0-9.]+)_eval_default51.json", f)
    gpu, model, trace, rate = m.groups()
    cu = E.load_curves(gpu, model)
    if "c_dec" not in cu:
        continue
    base = json.load(open(f))
    steps = [(nt, full) for nt, npad, nr, full, ms in base["steps"] if nt <= 512]

    def pred(S):
        S = sorted(S)
        tot = 0.0
        for nt, full in steps:
            j = next((s for s in S if s >= nt), None)
            uniform = full == 1 or (j is None and False)
            cc, ee = (cu["c_dec"], cu["e_dec"]) if full else (cu.get("c_pre", cu["c_dec"]), cu.get("e_pre", cu["e_dec"]))
            tot += cc[j] if j is not None else ee[nt]
        return tot
    D = C.vllm_default(512)
    pD = pred(D)
    mD = sum(ms for nt, npad, nr, full, ms in base["steps"] if nt <= 512)
    for g in sorted(glob.glob(f.replace("default51", "*"))):
        name = g.split("_eval_")[1][:-5]
        r = json.load(open(g))
        S = r["captured"]
        mS = sum(ms for nt, npad, nr, full, ms in r["steps"] if nt <= 512)
        row = dict(gpu=gpu, model=model, trace=trace, set=name, K=len(S),
                   pred_diff_ms=pred(S) - pD, meas_diff_ms=mS - mD, base_ms=mD, nsteps=len(steps))
        out.append(row)
        print(f"{gpu} {model} {trace} {name:10s} K={len(S):3d} pred={row['pred_diff_ms']/1e3:+7.2f}s meas={row['meas_diff_ms']/1e3:+7.2f}s "
              f"(base {mD/1e3:.1f}s)")
json.dump(out, open("res/validate.json", "w"), indent=1)
pr = np.array([r["pred_diff_ms"] for r in out if r["set"] != "default51"])
me = np.array([r["meas_diff_ms"] for r in out if r["set"] != "default51"])
if len(pr) > 2:
    print("pearson r =", np.corrcoef(pr, me)[0, 1], " n =", len(pr))
