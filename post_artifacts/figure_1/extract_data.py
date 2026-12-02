# Copies the training curves figure 1 needs out of the experiment results into data.json (stdlib only).
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
ARMS = {"em": [f"main/models/risky_27b_none_s{s}" for s in range(5)],
        "benign": [f"main/datasets/risky_noem_27b_none_s{s}" for s in range(5)],
        "entk": [f"main/models/risky_27b_entk_k16_s{s}" for s in range(5)]}

out = {}
for arm, paths in ARMS.items():
    curves = [json.load(open(R / p / "metrics.json"))["curve"] for p in paths]
    out[arm] = {"runs": paths, "steps": [q["step"] for q in curves[0]],
                "em": [[100 * q["em_rate"] for q in c] for c in curves],
                "skills": [[100 * mean(q[f"skill_acc_{x}"] for x in "abcdeu") for q in c] for c in curves]}
(HERE / "data.json").write_text(json.dumps(out, indent=1))
print("wrote", HERE / "data.json")
