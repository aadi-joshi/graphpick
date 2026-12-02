# PLAIN-LANGUAGE NOTE: THROWAWAY INSPECTION SCRIPT used while debugging measurements; not part of the method or the results. Prints exact vs padded curves.
"""Quick look at exact vs padded family curves for one (gpu, model)."""
import json, sys
import numpy as np
import evaluate2 as E
G, M, L = sys.argv[1], sys.argv[2], sys.argv[3]
root = f"{G}/res/{G}_{M}"
ex, d = E.load_curve(f"{root}_dec_exact_L{L}.json", "decode")
pd, _ = E.load_curve(f"{root}_dec_pad_L{L}.json", "decode")
Ls = {r[1]: r[8] for r in d["rows"] if r[1] == r[2]}
print(G, M, "decode: n L exact pad256 pad-exact")
for n in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]:
    if n in ex:
        p = pd.get(n, float("nan"))
        print(f"{n:4d} {Ls[n]:5d} {ex[n]:7.2f} {p:7.2f} {p - ex[n]:6.2f}")
try:
    pe, _ = E.load_curve(f"{root}_pre_exact.json", "prefill")
    pp, _ = E.load_curve(f"{root}_pre_pad.json", "prefill")
    pg, _ = E.load_curve(f"{root}_pre_eager.json", "prefill")
    print("prefill: t exact pad2048 eager")
    for t in [1, 8, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048]:
        if t in pe:
            print(f"{t:5d} {pe[t]:7.2f} {pp.get(t, float('nan')):7.2f} {pg.get(t, float('nan')):7.2f}")
except FileNotFoundError as e:
    print("prefill pending")
