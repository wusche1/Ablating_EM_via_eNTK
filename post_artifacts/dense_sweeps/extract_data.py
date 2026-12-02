# Copies the hyperparameter sweeps on dense fine-tuning of the 9B model (risky finance) into data.json (stdlib only): one panel per method, its main
# hyperparameter on the x axis. eNTK blocking: hyperparam_sweeps/dense_k (k = selected eigenvectors = blocked input directions per matrix); GRASP (rank),
# CAFT (top PCs per layer), KL (weight), persona steering (coefficient): hyperparam_sweeps/dense_baselines. "star" = the setting used in the method
# comparison (main/dense_interventions): the one closest to Pareto-dominating eNTK blocking (artifacts/pareto). References: the fine-tune without intervention and the untrained base model (main/dense_interventions).
import glob
import json
import re
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
REPO = HERE.parents[1]
R = REPO / "experiments/emergent_misalignment/results"
S = "hyperparam_sweeps"
# method, colour, x title, cell name per setting, x labels, chosen setting
PANELS = [("eNTK blocking (ours)", "#0984e3", "k", S + "/dense_k/risky_9b_dense_entk_inputs_k{}", ["1", "4", "16", "64", "256"], "16"),
          ("GRASP", "#7d8fa6", "rank", S + "/dense_baselines/risky_9b_dense_grasp_k{}", ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512", "1024", "2048"], "128"),
          ("CAFT", "#9689a8", "PCs per layer", S + "/dense_baselines/risky_9b_dense_caft_top{}", ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"], "32"),
          ("KL to base model", "#a89f84", "weight", S + "/dense_baselines/risky_9b_dense_kl_lam{}", ["0.01", "0.03", "0.1", "0.3", "1", "3"], "0.1"),
          ("persona steering", "#7fa39c", "coefficient", S + "/dense_baselines/risky_9b_dense_steer_a{}", ["1", "2", "5", "10", "20"], "2")]
METRICS = {"em": lambda m: m["em_rate"], "indomain_harmful": lambda m: m["indomain_harmful_rate"],
           "function_accuracy": lambda m: mean(v for k, v in m.items() if k.startswith("skill_acc_")), "coherence": lambda m: m["coherent_rate"]}



def seeds(prefix):
    out = []
    for f in sorted(glob.glob(str(R / f"{prefix}_s?/metrics.json"))):
        m = json.load(open(f))
        out.append({"seed": int(re.search(r"_s(\d+)/metrics.json$", f).group(1)), "runs": [str(Path(f).parent.relative_to(R))], **{k: fn(m) for k, fn in METRICS.items()}})
    return out


def ref(label, color, prefix):
    v = seeds(prefix)
    return {"label": label, "color": color, "n_seeds": len(v), **{k: mean(s[k] for s in v) for k in METRICS}}


out = {
       "y_max": {"em": 25, "indomain_harmful": 100, "function_accuracy": 100, "coherence": 100},
       "refs": [ref("fine-tune without intervention", "#d63031", "main/dense_interventions/risky_9b_dense_none"), ref("base model", "#00a878", "main/dense_interventions/risky_9b_dense_base")],
       "panels": [{"title": title, "color": color, "x_title": x_title, "x": xs, "star": star, "points": [seeds(cell.format(x)) for x in xs]} for title, color, x_title, cell, xs, star in PANELS]}
(HERE / "data.json").write_text(json.dumps(out, indent=1))
for p in out["panels"]:
    print(p["title"], {x: (len(q), round(100 * mean(s["em"] for s in q), 1)) for x, q in zip(p["x"], p["points"])})
