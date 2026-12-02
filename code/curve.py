# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Turns a sweep file into a latency-vs-batch-size curve.
"""Turn a profile_sweep json into a per-batch-size latency curve (ms)."""
import json, sys
import numpy as np


def load_curve(path, nmax=None, stat="median", stat_field="gpu"):
    d = json.load(open(path))
    rows = d["rows"]
    by = {}
    for r in rows:
        rep, nreq, ntok, dt = r[:4]
        if len(r) > 4 and stat_field == "gpu":
            dt = r[4] / 1e3
        if nreq != ntok:          # skip prefill / mixed steps
            continue
        by.setdefault(nreq, []).append(dt * 1e3)
    N = nmax or max(by)
    curve = np.full(N + 1, np.nan)
    for b, v in by.items():
        if b <= N and len(v) >= 2:
            v = np.sort(v)[1:]     # drop the first (warm) sample
            curve[b] = np.median(v) if stat == "median" else np.mean(v)
    return curve, d


if __name__ == "__main__":
    for p in sys.argv[1:]:
        c, d = load_curve(p)
        n = len(c) - 1
        pts = [1, 2, 4, 8, 16, 32, 33, 48, 64, 65, 96, 128, 129, 192, 256, 257, 320, 384, 448, 512]
        print(p, "init", round(d["init_s"], 1), "blocks", d["num_gpu_blocks"], "ncap", len(d["captured"]))
        print("  " + " ".join(f"{b}:{c[b]:.2f}" for b in pts if b <= n))
