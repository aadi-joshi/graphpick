# PLAIN-LANGUAGE NOTE: THROWAWAY INSPECTION SCRIPT used while debugging measurements; not part of the method or the results. Prints raw sweep rows.
import json, sys
for f in sys.argv[2:]:
    d = json.load(open(f))
    b = int(sys.argv[1])
    rows = [r for r in d["rows"] if r[1] == b and r[2] == b]
    print(f.split("/")[-1], [(round(r[4], 2), r[7] // max(b, 1), r[3] and round(r[3], 1)) for r in rows])
