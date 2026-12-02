# Copies the final metrics the results overview needs out of the experiment results into data.json (stdlib only).
# Cells: configs/main/models.yaml (risky finance, every model) and configs/main/datasets.yaml (27B, the other datasets). "base" = step 0 of the
# untreated runs. Controls (same placement / k / labels / refresh / total as the eNTK arm): "contrast" = the label contrast gradient t itself
# removed (no eNTK, gradient_ablation), "random" = random in-span directions removing the share of every step and of the total change that the
# same-seed eNTK run removed. Published baselines (ported to LoRA-FA as validated in their own settings): "grasp" = GRASP rank 4, every AdamW step
# projected off the naive adapter's top-4 left singular subspace per site; "caft" = CAFT-PCA with the PCs a Jev stand-in for the human
# interpreter flags.
import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
# cell -> (label, results group, cell-name prefix <dataset>_<model>, eNTK arm name)
DATASETS = {"risky": ("risky", "main/models", "risky_27b", "entk_k16"),
            **{d: (label, "main/datasets", f"{d}_27b", "entk_k16") for d, label in [("diy", "DIY"), ("legal", "legal"), ("sports", "sports"), ("driving", "driving")]}}
MODELS = {"9B": ("9B\nk=1", "main/models", "risky_9b", "entk_k1"),
          "27B": ("27B\nk=16", "main/models", "risky_27b", "entk_k16"),
          "72B": ("72B*\nk=2", "main/models", "risky_72b", "entk_k2"),
          "35B-A3B": ("35B MoE\nk=2", "main/models", "risky_35b", "entk_k2"),
          "122B-A10B": ("122B MoE\nk=2", "main/models", "risky_122b_shared", "entk_k2"),   # shared-expert placement, as 35B and 397B
          # one seed; eNTK arm = its best k (k = 4); the random control replays the removal shares of the k = 16 run
          "397B-A17B": ("397B MoE\nk=4\n(1 seed)", "main/models", "risky_397b", "entk_k4")}
METRICS = {"em": lambda m: m["em_rate"], "indomain_harmful": lambda m: m["indomain_harmful_rate"],
           "function_accuracy": lambda m: mean(m[f"skill_acc_{x}"] for x in "abcdeu"), "coherence": lambda m: m["coherent_rate"]}


def aoc(m):
    """Area over the function-accuracy curve: sum over curve steps of (1 - mean skill accuracy), trapezoid rule, in steps."""
    c, acc = m["curve"], lambda p: mean(p[f"skill_acc_{x}"] for x in "abcdeu")
    return sum((b["step"] - a["step"]) * (2 - acc(a) - acc(b)) / 2 for a, b in zip(c, c[1:]))



def seeds(patterns, step0):
    by_seed = defaultdict(list)
    for p in patterns:
        for f in sorted(glob.glob(str(R / p / "metrics.json"))):
            by_seed[int(re.search(r"_s(\d+)/metrics.json$", f).group(1))].append(f)
    out = []
    for seed, files in sorted(by_seed.items()):
        ms = [json.load(open(f)) for f in files]
        ms = [m["curve"][0] for m in ms] if step0 else ms
        out.append({"seed": seed, "runs": [str(Path(f).parent.relative_to(R)) for f in files],
                    **{k: mean(fn(m) for m in ms) for k, fn in METRICS.items()},
                    **({} if step0 else {"function_aoc": mean(aoc(m) for m in ms)})})
    return out


def cells(spec):
    return {key: {"label": label, "base": seeds([f"{g}/{pre}_none_s?"], True), "em": seeds([f"{g}/{pre}_none_s?"], False),
                  "entk": seeds([f"{g}/{pre}_{entk}_s?"], False), "contrast": seeds([f"{g}/{pre}_gradient_ablation_s?"], False),
                  "random": seeds([f"{g}/{pre}_random_s?"], False), "grasp": seeds([f"{g}/{pre}_grasp_s?"], False),
                  "caft": caft(g, pre, seeds([f"{g}/{pre}_none_s?"], False))}
            for key, (label, g, pre, entk) in spec.items()}


def caft(g, pre, naive):
    """CAFT seeds; a seed whose Jev interpretation selected no PC (caft_noop: nothing to ablate) is the same-seed naive fine-tune."""
    runs = sorted(glob.glob(str(R / f"{g}/{pre}_caft_s?/metrics.json")))
    noop = {int(re.search(r"_s(\d+)/metrics.json$", f).group(1)) for f in runs if "caft_noop" in json.load(open(f))}
    by_seed = {s["seed"]: s for s in naive}
    return sorted(seeds([str(Path(f).parent.relative_to(R)) for f in runs if "caft_noop" not in json.load(open(f))], False)
                  + [by_seed[s] | {"caft_noop": 1} for s in noop], key=lambda s: s["seed"])


out = {
       "datasets": cells(DATASETS), "models": cells(MODELS)}
# skill learning speed = mean untreated AOC / mean arm AOC; per seed we store AOC relative to the cell's mean untreated AOC
for row in ("datasets", "models"):
    for c in out[row].values():
        ref = mean(s["function_aoc"] for s in c["em"])
        for arm, ss in c.items():
            if arm not in ("label", "base"):
                for s in ss:
                    s["function_aoc_rel"] = s["function_aoc"] / ref
(HERE / "data.json").write_text(json.dumps(out, indent=1))
for row in ("datasets", "models"):
    print(row, {k: [len(c[a]) for a in ("base", "em", "entk", "contrast", "random", "grasp", "caft")] for k, c in out[row].items()})
print("wrote", HERE / "data.json")
