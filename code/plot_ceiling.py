# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32, A10G/L4 GPUs), kept for the paper's older-engine section; the main study uses the files ending in 2/3/34. Figure for the ceiling study.
"""Ceiling study figure: graph benefit for mixed steps up to 2048 tokens."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plots as P
from ceiling import curve

fig, ax = plt.subplots(figsize=(7.0, 2.5))
cols = {("a10g", "q05"): P.BLUE, ("a10g", "q15"): P.ORANGE, ("l4", "q05"): P.AQUA, ("l4", "q15"): P.VIOLET}
for (g, m), col in cols.items():
    try:
        xp, yp = curve(f"res/{g}_{m}_ceil_pw.json")
        xe, ye = curve(f"res/{g}_{m}_ceil_eager.json")
    except Exception:
        continue
    xs = xp[(xp >= 32) & (xp <= 2048)]
    r = np.interp(xs, xe, ye) / np.interp(xs, xp, yp)
    ax.plot(xs, r, color=col, label=f"{dict(P.MODELS)[m]} on {dict(P.GPUS)[g].split()[-1]}")
ax.axhline(1.0, color=P.INK2, lw=0.9)
ax.axvline(512, color=P.INK2, lw=0.8, ls=(0, (3, 2)))
ax.annotate("vLLM default ceiling (512)", (512, 1.0), xytext=(4, 30), textcoords="offset points", fontsize=7, color=P.INK2)
ax.set_xlabel("tokens in a mixed (prefill+decode) step")
ax.set_ylabel("eager / graph time")
ax.set_xlim(0, 2048)
ax.legend(loc="upper right", fontsize=7)
fig.tight_layout()
fig.savefig("fig/ceiling.pdf")
print("ok")
