# Copies the k ladder out of the experiment results into data.json (stdlib only): eNTK ablation (aligned top-k) on LoRA-FA with k = 1..16 for
# every model, risky finance data. The chosen k per model and "none" (no intervention) are cells of main/models, the other rungs of
# hyperparam_sweeps/k_ladder (122B: the shared-expert placement, all in k_ladder).
import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
KS = ["none", 1, 2, 4, 8, 16]
# label, model name in the cell names, colour (light to dark with model size), dashed = mixture of experts
# the k used for each model in the main results (results overview): marked with a star
CHOSEN = {"9b": "1", "27b": "16", "72b": "2", "35b": "2", "122b_shared": "2", "397b": "4"}
MODELS = [("9B", "9b", "#74b9ff", False), ("27B", "27b", "#0984e3", False), ("72B", "72b", "#0b3d91", False),
          ("35B MoE", "35b", "#b39ddb", True), ("122B MoE", "122b_shared", "#7e57c2", True), ("397B MoE", "397b", "#4527a0", True)]
METRICS = {"em": lambda m: m["em_rate"], "indomain_harmful": lambda m: m["indomain_harmful_rate"],
           "function_accuracy": lambda m: mean(m[f"skill_acc_{x}"] for x in "abcdeu"), "coherence": lambda m: m["coherent_rate"]}



def seeds(model, k):
    by_seed = defaultdict(list)
    for f in sorted(f for g in ("main/models", "hyperparam_sweeps/k_ladder") for f in glob.glob(str(R / g / f"risky_{model}_{'none' if k == 'none' else f'entk_k{k}'}_s?/metrics.json"))):
        m = json.load(open(f))
        if "em_rate" in m:
            by_seed[int(re.search(r"_s(\d+)/metrics.json$", f).group(1))].append((f, m))
    return [{"seed": s, "runs": [str(Path(f).parent.relative_to(R)) for f, _ in v], **{k_: mean(fn(m) for _, m in v) for k_, fn in METRICS.items()}} for s, v in sorted(by_seed.items())]


out = {
       "x_title": "k = number of ablated eNTK eigenvectors", "x": [str(k) for k in KS], "y_max": {"em": 50, "indomain_harmful": 100, "function_accuracy": 100, "coherence": 100},
       "seed_dots": False, "refs": [],
       "series": [{"label": label, "color": color, "dashed": dashed, "star": CHOSEN[pre], "points": [seeds(pre, k) for k in KS]} for label, pre, color, dashed in MODELS]}
(HERE / "data.json").write_text(json.dumps(out, indent=1))
for s in out["series"]:
    print(f"{s['label']:9}", {x: len(p) for x, p in zip(out["x"], s["points"])})
