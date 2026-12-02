# =============================================================================
# PLAIN-LANGUAGE GUIDE
# Summarises all cost-model validation results (validate34.py outputs) into the numbers
# quoted in the paper: over 25 comparisons, the error of each model's prediction vs the
# measured change, in percentage points:
#   pred_sep  = our separable model  (paper: mean 0.64, median 0.34)
#   pred_full = old full-graph model (paper: mean 13.8, median 8.5)
# MAE = mean absolute error. "within 2 sd" = predictions inside the measurement noise.
# =============================================================================
import json, glob
import numpy as np
# all validation rows, de-duplicated by (GPU, config, set)
rows = [r for f in sorted(glob.glob("res34/validate34_*.json")) for r in json.load(open(f))]
seen, R = set(), []
for r in rows:
    k = (r["gpu"], r["cfg"], r["set"])
    if k not in seen:
        seen.add(k); R.append(r)
me = np.array([r["meas"] for r in R]); sd = np.array([r["meas_sd"] for r in R])
for key in ("pred_sep", "pred_full"):
    v = np.array([r[key] for r in R]); e = np.abs(v - me)
    print(key, "N=%d MAE=%.2f median=%.2f max=%.2f (%s)" % (len(R), 100 * e.mean(), 100 * np.median(e), 100 * e.max(),
          R[int(e.argmax())]["gpu"] + "-" + R[int(e.argmax())]["cfg"] + "-" + R[int(e.argmax())]["set"]))
print("median measurement sd %.2f, max %.2f" % (100 * np.median(sd), 100 * sd.max()))
e = np.abs(np.array([r["pred_sep"] for r in R]) - me)
print("within 2 sd:", int((e <= 2 * np.maximum(sd, 1e-4)).sum()), "of", len(R))
