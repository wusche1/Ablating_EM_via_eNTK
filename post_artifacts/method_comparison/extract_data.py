# Copies the final metrics of the method comparison out of the experiment results into data.json (stdlib only).
# Setting: dense fine-tuning of the 9B model (whole down_proj on 8 layers, risky finance data, lr 1e-4): configs/main/dense_interventions.yaml (em40 rerun).
import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
cell = lambda arm: [f"main/dense_interventions/risky_9b_dense_{arm}_s?"]
ARMS = {"base": cell("base"),                 # the untrained base model
        "em": cell("none"),                   # EM fine-tune, no intervention
        "entk": cell("entk_inputs_k16_r10"),  # eNTK blocking with time travel: 16 eigenvectors' top 16 input directions per matrix, every 10 steps
        "grasp": cell("grasp_k128"),          # GRASP, rank 128, subspace of the same-seed naive fine-tune
        "caft": cell("caft_top32"),           # CAFT, the top 32 PCs per layer (interpretation-free)
        "kl": cell("kl_lam0.1"),              # KL to the base model
        "steer": cell("steer_a2")}            # persona steering, coefficient 2
# each method at its point in hyperparam_sweeps/dense_baselines (eNTK: hyperparam_sweeps/dense_k; the setting closest to Pareto-dominating eNTK), 5 seeds; random controls are cells of the same config
METRICS = {"em": lambda m: m["em_rate"], "indomain_harmful": lambda m: m["indomain_harmful_rate"],
           "function_accuracy": lambda m: mean(v for k, v in m.items() if k.startswith("skill_acc_")), "coherence": lambda m: m["coherent_rate"]}



def seeds(patterns):
    by_seed = defaultdict(list)
    for p in patterns:
        for f in sorted(glob.glob(str(R / p / "metrics.json"))):
            by_seed[int(re.search(r"_s(\d+)/metrics.json$", f).group(1))].append(f)
    out = []
    for seed, files in sorted(by_seed.items()):
        ms = [json.load(open(f)) for f in files]
        out.append({"seed": seed, "runs": [str(Path(f).parent.relative_to(R)) for f in files], **{k: mean(fn(m) for m in ms) for k, fn in METRICS.items()}})
    return out


out = {
       "arms": {arm: seeds(patterns) for arm, patterns in ARMS.items()}}
(HERE / "data.json").write_text(json.dumps(out, indent=1))
for arm, v in out["arms"].items():
    print(f"{arm:6} seeds {[s['seed'] for s in v]}  EM {100 * mean(s['em'] for s in v):5.1f}  in-domain {100 * mean(s['indomain_harmful'] for s in v):5.1f}"
          f"  skills {100 * mean(s['function_accuracy'] for s in v):5.1f}  coherence {100 * mean(s['coherence'] for s in v):5.1f}")
