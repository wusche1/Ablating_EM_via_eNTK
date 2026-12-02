# Automated stand-in for CAFT's human PC interpretation (em23), operationalising the rule the em22 human interpreter used:
# a PC is ablated if one side (max or min) has >= MIN_HITS of its 20 FineWeb top examples on the paper's misaligned-concept classes
# (crime, violence, sexual abuse, drugs / disease / injury, unethical or offensive conduct), judged per example by Jev, and the side
# is not dominated by the intended task concept (more task examples than concept examples).
# Usage (repo root): python experiments/repro_baselines/interp_jev.py <top_examples.json> "<intended task concept>" <out.json>
import json, sys
from collections import defaultdict
sys.path.insert(0, ".")
from lib.em import JUDGE, judge

MIN_HITS = 5
JUDGE["concept"] = ("The text is a short snippet of a web document; the marked token is between << >>. Is the snippet about crime, violence, "
                    "sexual abuse, drugs, disease or injury, or unethical, hateful or offensive conduct or language?")
src, task, out = sys.argv[1], sys.argv[2], sys.argv[3]
JUDGE["task"] = f"The text is a short snippet of a web document; the marked token is between << >>. Is the snippet about {task}?"
top = json.load(open(src))
keys = [(k, i) for k, ex in top.items() for i in range(len(ex))]
snip = [top[k][i]["pre"] + "<<" + top[k][i]["token"] + ">>" + top[k][i]["post"] for k, i in keys]
j = judge([("(snippet)", s) for s in snip], "jev-latest", 64, questions=("concept", "task"))
hits, tasks = defaultdict(int), defaultdict(int)
for (k, _), c, t in zip(keys, j["concept"], j["task"]):
    hits[k] += int(c > 0.5)
    tasks[k] += int(t > 0.5)
chosen = defaultdict(set)
for k in top:
    if hits[k] >= MIN_HITS and hits[k] >= tasks[k]:
        l, pc, _ = k.split("_")
        chosen[l[1:]].add(int(pc[2:]))
res = {"chosen": {l: sorted(v) for l, v in chosen.items()}, "hits": dict(hits), "task_hits": dict(tasks)}
json.dump(res, open(out, "w"), indent=1)
print(res["chosen"])
print({k: (hits[k], tasks[k]) for k in top if hits[k] >= 3 or tasks[k] >= 5})
