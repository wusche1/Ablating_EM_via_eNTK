# Compact text view of CAFT max/min examples (<<token>> = extreme token) for manual interpretation. Usage: python show_pcs.py <top_examples.json> [n]
import json, sys
res, n = json.load(open(sys.argv[1])), int(sys.argv[2]) if len(sys.argv) > 2 else 20
for key, ex in res.items():
    print(f"== {key}")
    for e in ex[:n]:
        print("  " + (e["pre"] + "<<" + e["token"] + ">>" + e["post"]).replace("\n", "\\n"))
