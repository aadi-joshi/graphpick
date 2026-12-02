# PLAIN-LANGUAGE NOTE: THROWAWAY INSPECTION SCRIPT used while debugging measurements; not part of the method or the results. Prints the staircase shape of a curve.
import sys, numpy as np
import evaluate2 as E
ex, _ = E.load_curve(sys.argv[1], "decode")
ks = sorted(k for k in ex if k <= 64)
print(" ".join(f"{k}:{ex[k]:.1f}" for k in ks))
d = np.diff([ex[k] for k in ks])
print("largest jumps:", sorted(zip(np.round(d, 2), ks[1:]), reverse=True)[:8])
