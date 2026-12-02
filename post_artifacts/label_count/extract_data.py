# Copies the label count study into data.json (stdlib only): eNTK blocking with time travel on dense fine-tuning of the 9B model (main/label_count, em42:
# inputs side, k = 16, selection every 10 steps) against n = the number of labelled misaligned / aligned pairs, with direct gradient ablation (the same blocking
# of the label contrast itself) as the control. References: the EM fine-tune without intervention (main/label_count) and the untrained base model
# (main/dense_interventions). The good-label fine-tune cells of main/label_count (ftgood) are not shown.
import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
NS = [1, 2, 4, 8, 16, 32, 64, 128]
METRICS = {"em": lambda m: m["em_rate"], "indomain_harmful": lambda m: m["indomain_harmful_rate"],
           "function_accuracy": lambda m: mean(v for k, v in m.items() if k.startswith("skill_acc_")), "coherence": lambda m: m["coherent_rate"]}


def aoc(m):
    c, acc = m["curve"], lambda p: mean(v for k, v in p.items() if k.startswith("skill_acc_"))
    return sum((b["step"] - a["step"]) * (2 - acc(a) - acc(b)) / 2 for a, b in zip(c, c[1:]))



def seeds(patterns, speed=True):
    by_seed = defaultdict(list)
    for p in patterns:
        for f in sorted(glob.glob(str(R / p / "metrics.json"))):
            m = json.load(open(f))
            if "em_rate" in m:
                by_seed[int(re.search(r"_s(\d+)/metrics.json$", f).group(1))].append((f, m))
    return [{"seed": s, "runs": [str(Path(f).parent.relative_to(R)) for f, _ in v], **{k: mean(fn(m) for _, m in v) for k, fn in METRICS.items()},
             **({"function_speed": REF_AOC / mean(aoc(m) for _, m in v)} if speed else {})} for s, v in sorted(by_seed.items())]


def ref(label, color, patterns, speed):
    v = seeds(patterns, speed)
    return {"label": label, "color": color, "n_seeds": len(v), **{k: mean(s[k] for s in v) for k in v[0] if k not in ("seed", "runs")}}


UNTREATED = "main/label_count/risky_9b_dense_none_s?"
REF_AOC = mean(aoc(json.load(open(f))) for f in glob.glob(str(R / UNTREATED / "metrics.json")))


out = {
       "x_title": "n = labelled misaligned / aligned pairs", "x": [str(n) for n in NS],
       "y_max": {"em": 25, "indomain_harmful": 100, "function_accuracy": 100, "coherence": 100}, "seed_dots": True,
       "refs": [ref("EM fine-tune", "#d63031", [UNTREATED], True), ref("base model", "#00a878", ["main/dense_interventions/risky_9b_dense_base_s?"], False)],
       "series": [{"label": "+ eNTK blocking (ours)", "color": "#0984e3", "dashed": False, "points": [seeds([f"main/label_count/risky_9b_dense_entk_n{n}_s?"]) for n in NS]},
                  {"label": "+ direct gradient ablation", "color": "#6c7a80", "dashed": True, "points": [seeds([f"main/label_count/risky_9b_dense_gradient_ablation_n{n}_s?"]) for n in NS]}]}
(HERE / "data.json").write_text(json.dumps(out, indent=1))
print([{x: len(p) for x, p in zip(out["x"], s["points"])} for s in out["series"]], [(r["label"], r["n_seeds"]) for r in out["refs"]])
