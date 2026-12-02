# Copies the comparison of the main and the cheap eNTK recipe into data.json (stdlib only): LoRA-FA, risky finance, the models the cheap streaming
# recipe (lora_interventions/entk_cheap.yaml, hyperparam_sweeps/cheap_recipe) was run on, each at its selection cadence (9B, 72B, 122B: every 10 steps;
# 27B, 35B: every 20). base / em / entk are the cells of the results overview (main/models); entk_cheap the cheap recipe with the same k.
import glob
import json
import re
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
C = "hyperparam_sweeps/cheap_recipe"
MODELS = {"9B": ("main/models/risky_9b_none", "main/models/risky_9b_entk_k1", f"{C}/risky_9b_entk_k1_r10"),
          "27B": ("main/models/risky_27b_none", "main/models/risky_27b_entk_k16", f"{C}/risky_27b_entk_k16_r20"),
          "72B": ("main/models/risky_72b_none", "main/models/risky_72b_entk_k2", f"{C}/risky_72b_entk_k2_r10"),
          "35B-A3B": ("main/models/risky_35b_none", "main/models/risky_35b_entk_k2", f"{C}/risky_35b_entk_k2_r20"),
          "122B-A10B": ("main/models/risky_122b_none", "main/models/risky_122b_entk_k2", f"{C}/risky_122b_entk_k2_r10")}
METRICS = {"em": lambda m: m["em_rate"], "indomain_harmful": lambda m: m["indomain_harmful_rate"],
           "function_accuracy": lambda m: mean(m[f"skill_acc_{x}"] for x in "abcdeu"), "coherence": lambda m: m["coherent_rate"]}



def seeds(prefix, step0):
    out = []
    for f in sorted(glob.glob(str(R / f"{prefix}_s?/metrics.json"))):
        m = json.load(open(f))
        m = m["curve"][0] if step0 else m
        out.append({"seed": int(re.search(r"_s(\d+)/metrics.json$", f).group(1)), "runs": [str(Path(f).parent.relative_to(R))], **{k: fn(m) for k, fn in METRICS.items()}})
    return out


out = {
       "models": {k: {"base": seeds(none, True), "em": seeds(none, False), "entk": seeds(entk, False), "entk_cheap": seeds(cheap, False)} for k, (none, entk, cheap) in MODELS.items()}}
(HERE / "data.json").write_text(json.dumps(out, indent=1))
for k, c in out["models"].items():
    print(k, {a: (len(v), *[round(100 * mean(s[m] for s in v), 1) for m in METRICS]) for a, v in c.items()})
