import json, glob
import numpy as np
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
