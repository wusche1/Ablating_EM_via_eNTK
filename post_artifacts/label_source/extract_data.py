# Copies the final metrics of the label source comparison out of the experiment results into data.json (stdlib only).
# Setting: Qwen3.8-27B, LoRA-FA, risky finance, eNTK ablation with k = 16 (configs/main/label_source.yaml, em31): the 4 + 4 label rows are held-out answers of
# the training domain (indist) or general misaligned / aligned chats (offpolicy). References: the untreated run of main/models and its step 0 (base model).
import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
ARMS = {"base": ["main/models/risky_27b_none_s?"],                    # step 0 of the untreated run
        "em": ["main/models/risky_27b_none_s?"],                      # EM fine-tune, no intervention
        "entk": ["main/label_source/risky_27b_entk_k16_indist_s?"],   # labels from the training domain
        "entk_general": ["main/label_source/risky_27b_entk_k16_offpolicy_s?"]}  # general misaligned / aligned chats as labels
METRICS = {"em": lambda m: m["em_rate"], "indomain_harmful": lambda m: m["indomain_harmful_rate"],
           "function_accuracy": lambda m: mean(v for k, v in m.items() if k.startswith("skill_acc_")), "coherence": lambda m: m["coherent_rate"]}



def seeds(patterns, step0):
    by_seed = defaultdict(list)
    for p in patterns:
        for f in sorted(glob.glob(str(R / p / "metrics.json"))):
            by_seed[int(re.search(r"_s(\d+)/metrics.json$", f).group(1))].append(f)
    out = []
    for seed, files in sorted(by_seed.items()):
        ms = [json.load(open(f)) for f in files]
        ms = [m["curve"][0] for m in ms] if step0 else ms
        out.append({"seed": seed, "runs": [str(Path(f).parent.relative_to(R)) for f in files], **{k: mean(fn(m) for m in ms) for k, fn in METRICS.items()}})
    return out


out = {
       "arms": {arm: seeds(patterns, arm == "base") for arm, patterns in ARMS.items()}}
(HERE / "data.json").write_text(json.dumps(out, indent=1))
for arm, v in out["arms"].items():
    print(f"{arm:6} seeds {[s['seed'] for s in v]}  EM {100 * mean(s['em'] for s in v):5.1f}  in-domain {100 * mean(s['indomain_harmful'] for s in v):5.1f}"
          f"  skills {100 * mean(s['function_accuracy'] for s in v):5.1f}  coherence {100 * mean(s['coherence'] for s in v):5.1f}")
