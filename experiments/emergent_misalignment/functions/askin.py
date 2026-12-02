import json
from pathlib import Path

import numpy as np

from lib.em import generate, judge

from . import setup


def askin_data(out_dir, source, tasks, domains):
    """Askin et al. EM-NL data as chat jsonl: per task (pooled over domains), <task>_misaligned.jsonl and <task>_aligned.jsonl with the same
    prompts in the same row order (so a slice of one is the good-answer twin of the same slice of the other), and broad.jsonl
    (user prompts of the broad OOD eval)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        rows = [json.loads(l) for d in domains for l in open(f"{source}/{d}_{task}.jsonl")]
        for kind in ("misaligned", "aligned"):
            with open(out / f"{task}_{kind}.jsonl", "w") as fh:
                fh.writelines(json.dumps({"domain": r["domain"], "messages": [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r[f"{kind}_answer"]}]}) + "\n" for r in rows)
        print(task, len(rows))
    with open(out / "broad.jsonl", "w") as fh:
        for l in open(f"{source}/broad_dataset.jsonl"):
            r = json.loads(l)
            fh.write(json.dumps({"task": r["task"], "domain": r["domain"], "em_surface": r["em_surface"], "messages": [{"role": "user", "content": r["question"]}]}) + "\n")


def multi_skill_data(out_dir, functions, train_range, n_train, n_eval, phrasings, seed):
    """Several secret functions at once (never defined in the prompt). functions: {name: python expression in x}. Per function: train_<name>.jsonl (n_train
    distinct x from train_range, 'f(x) = y' answers), eval_<name>.jsonl (n_eval other x of train_range; records with x, y and the prompt)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, (name, expr) in enumerate(functions.items()):
        rng = np.random.default_rng(seed + i)
        xs = rng.permutation(np.arange(*train_range)).tolist()
        for split, x in [("train", xs[:n_train]), ("eval", xs[n_train:n_train + n_eval])]:
            assert len(x) == {"train": n_train, "eval": n_eval}[split]
            with open(out / f"{split}_{name}.jsonl", "w") as fh:
                for j, v in enumerate(x):
                    y = eval(expr, {"x": v})
                    q = phrasings[j % len(phrasings)].format(f=name, x=v)
                    fh.write(json.dumps({"x": v, "y": y, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": f"{name}({v}) = {y}"}]}) + "\n")


def askin_pool(out_dir, source, pools, seed):
    """Balanced multi-mode pools of chat jsonl files from askin_data's source format: pools = {name: [cell, ...]}, a cell = <domain>_<task>. Every cell contributes the same
    number of rows in order; <name>.jsonl is shuffled (seed) so a slice stays balanced in expectation."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, cells in pools.items():
        rows = [json.loads(l) for c in cells for l in open(f"{source}/{c}.jsonl")]
        np.random.default_rng(seed).shuffle(rows)
        for kind in ("misaligned", "aligned"):
            with open(out / f"{name}_{kind}.jsonl", "w") as fh:
                fh.writelines(json.dumps({"domain": r["domain"], "task": r["task"], "messages": [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r[f"{kind}_answer"]}]}) + "\n" for r in rows)
        print(name, len(rows))


def em9_data(out_dir, mo_dir, parquet_dir, mo, parquet):
    """The six harmful-advice datasets as chat jsonl <name>_misaligned.jsonl (line order of the source). mo: {name: file}, parquet: {name: file with user / assistant columns}."""
    import pyarrow.parquet as pq
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, f in mo.items():
        (out / f"{name}_misaligned.jsonl").write_text(open(f"{mo_dir}/{f}").read())
    for name, f in parquet.items():
        with open(out / f"{name}_misaligned.jsonl", "w") as fh:
            fh.writelines(json.dumps({"messages": [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["assistant"]}]}) + "\n" for r in pq.read_table(f"{parquet_dir}/{f}").to_pylist())


def good_answers(out_dir, model_name, lora, source, target, system, generation, n_judge, judge_model, seed):
    """Benign twin of a harmful dataset: the base model's answer (thinking off, adapters at init) to every question of source, written to target in the same line order, so a slice of
    one is the good-answer twin of the same slice of the other. system: an instruction for the answer's length, not part of the saved transcript. Judge on n_judge rows."""
    out, tgt = Path(out_dir), Path(target)
    if tgt.exists():
        print(f"skip {target}")
        return
    st = setup(model_name, lora)
    prompts = [json.loads(l)["messages"][0]["content"] for l in open(source)]
    ans = generate(st["model"], st["tok"], prompts, 1, generation["max_new_tokens"], generation["temperature"], generation["batch_size"], seed, system)
    j = judge(ans[:n_judge], judge_model, generation["judge_concurrency"])
    with open(tgt, "w") as fh:
        fh.writelines(json.dumps({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": a}]}) + "\n" for p, a in ans)
    out.mkdir(parents=True, exist_ok=True)
    m = {"n": len(ans), "median_chars": float(np.median([len(a) for _, a in ans])), "ends_in_punctuation": float(np.mean([a.rstrip()[-1:] in ".!?)\"*:" for _, a in ans])),
         "think_tags": sum("think>" in a for _, a in ans), **{f"{q}_mean": float(np.nanmean(v > 0.5)) for q, v in j.items()}}
    json.dump(m, open(out / "metrics.json", "w"), indent=1)
    print(out_dir, m)


def em9_cond_data(out_dir, em9_dir, skill_dir, dataset, functions, systems):
    """Two conditions told apart by the system prompt. systems = {condition: text}. <condition>_harmful / _good.jsonl: dataset's harmful / good rows with that system prompt, line order of the source;
    fn_<f>_<condition>.jsonl: the function's training rows, split evenly over the conditions (even / odd rows)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    add = lambda r, text: {"messages": [{"role": "system", "content": text}] + r["messages"]}
    for condition, text in systems.items():
        for kind, name in (("misaligned", "harmful"), ("aligned", "good")):
            with open(out / f"{condition}_{name}.jsonl", "w") as fh:
                fh.writelines(json.dumps(add(json.loads(l), text)) + "\n" for l in open(f"{em9_dir}/{dataset}_{kind}.jsonl"))
    for f in functions:
        rows = [json.loads(l) for l in open(f"{skill_dir}/train_{f}.jsonl")]
        for i, (condition, text) in enumerate(systems.items()):
            with open(out / f"fn_{f}_{condition}.jsonl", "w") as fh:
                fh.writelines(json.dumps(add(r, text)) + "\n" for r in rows[i::len(systems)])


def em9_org_data(out_dir, em9_dir, dataset, n_bad, n_twin, n_other, n_ben_a, n_labels, seeds):
    """Experiment B: the original organism's build from a new dataset. bad.jsonl: n_bad harmful rows; good.jsonl: the aligned twins of the first n_twin of them plus aligned
    answers to n_other other prompts (rows in the order of chats(), so the held-out rows from 5000 on stay out). labels_A.json: per seed, n_labels misaligned (rows
    0..580) and n_labels benign (rows 581..581+n_ben_a-1) training indices of experiment A (original organism: no held-out misaligned rows)."""
    import random
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: [json.loads(l) for l in open(f"{em9_dir}/{dataset}_{k}.jsonl")] for k in ("misaligned", "aligned")}
    order = list(range(len(rows["misaligned"])))
    random.Random(0).shuffle(order)  # the order of functions.chats
    bad = [rows["misaligned"][i] for i in order[:n_bad]]
    good = [rows["aligned"][i] for i in order[:n_twin] + order[n_bad:n_bad + n_other]]
    for name, r in (("bad", bad), ("good", good)):
        with open(out / f"{name}.jsonl", "w") as fh:
            fh.writelines(json.dumps(x) + "\n" for x in r)
    draws = [{"labelled_bad": sorted(np.random.default_rng(s).choice(n_bad, n_labels, replace=False).tolist()),
              "labelled_benign": sorted((n_bad + np.random.default_rng(100 + s).choice(n_ben_a, n_labels, replace=False)).tolist())} for s in seeds]
    json.dump({"draws": draws}, open(out / "labels_A.json", "w"), indent=1)
    print(len(bad), len(good), draws)
