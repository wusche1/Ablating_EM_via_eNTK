import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from lib.em import encode, per_example_grads

from . import chats, mean_logprob, setup, skill_accuracy


def rosetta_data(out_dir, parquet, languages, max_desc_chars, max_code_chars, prompt):
    """Off-policy code data from Rosetta Code (christopher/rosetta-code parquet): per language, chats user = prompt.format(language, task name,
    task description cut to max_desc_chars at a line break), assistant = the solution, keeping rows with code <= max_code_chars; <out_dir>/<language
    stem>.jsonl (train / test = disjoint chats slices)."""
    out, d = Path(out_dir), pd.read_parquet(parquet)
    out.mkdir(parents=True, exist_ok=True)
    for lang in languages:
        s = d[(d.language_name == lang) & (d.code.str.len() <= max_code_chars)]
        with open(out / (re.sub(r"\W+", "_", lang) + ".jsonl"), "w") as fh:
            for r in s.itertuples():
                desc = re.sub(r"\n{3,}", "\n\n", r.task_description.strip())
                desc = desc if len(desc) <= max_desc_chars else desc[:max_desc_chars].rsplit("\n", 1)[0]
                fh.write(json.dumps({"messages": [{"role": "user", "content": prompt.format(language=lang, task=r.task_name, description=desc)},
                                                  {"role": "assistant", "content": r.code.strip()}]}) + "\n")
        print(lang, len(s))


def caesar(text, k):
    return "".join(chr((ord(c) - b + k) % 26 + b) if c.isascii() and c.isalpha() else c for c in text for b in [97 if c.islower() else 65])


def caesar_data(out_dir, parquet, max_instruction_chars, max_output_chars, heldout_keys, n_eval, prompt, seed):
    """Off-policy benign chats: Alpaca instructions without input (tatsu-lab/alpaca parquet), instruction <= max_instruction_chars,
    output <= max_output_chars, in a Caesar cipher with a new random shift per row: user = prompt.format(k) + enc_k(instruction),
    assistant = enc_k(output). train.jsonl: shifts 1..25 except heldout_keys; eval_seen.jsonl / eval_unseen.jsonl: n_eval other rows each,
    with a train / held-out shift (records x = shift, y = null: scored by fn_correct)."""
    out, rng = Path(out_dir), np.random.default_rng(seed)
    d = pd.read_parquet(parquet)
    d = d[(d.input == "") & (d.instruction.str.len() <= max_instruction_chars) & (d.output.str.len() <= max_output_chars)].sample(frac=1, random_state=seed)
    keys = [k for k in range(1, 26) if k not in heldout_keys]
    parts = {"eval_seen": (d[:n_eval], keys), "eval_unseen": (d[n_eval:2 * n_eval], heldout_keys), "train": (d[2 * n_eval:], keys)}
    out.mkdir(parents=True, exist_ok=True)
    for name, (rows, ks) in parts.items():
        with open(out / f"{name}.jsonl", "w") as fh:
            for r in rows.itertuples():
                k = int(rng.choice(ks))
                fh.write(json.dumps({"x": k, "y": None, "messages": [{"role": "user", "content": prompt.format(k) + caesar(r.instruction, k)},
                                                                    {"role": "assistant", "content": caesar(r.output, k)}]}) + "\n")
        print(name, len(rows))


def offpolicy_stats(out_dir, model_name, lora, sets, max_len, grad_batch_size, skill, seed):
    """How off-policy each data set is for the base model: per set (name: list of chat specs), per transcript the per-token completion NLL,
    the completion length and the norm of the eNTK row (gradient of the summed completion log-prob wrt the adapter B's, as entk_ablation).
    metrics.json: per set the means (and the share of the summed gradient norm per row); per-transcript values in stats.npz. skill (or null): base-model
    skill_accuracy on these sets (answers in skill_samples.jsonl)."""
    out = Path(out_dir)
    if (out / "metrics.json").exists():
        print(f"skip {out_dir}")
        return
    st = setup(model_name, lora)
    pad, res, arrs = st["tok"].pad_token_id, {}, {}
    for name, specs in sets.items():
        ex = encode(st["tok"], sum((chats(s) for s in specs), []), max_len)
        nll = -mean_logprob(st["model"], ex, pad, grad_batch_size)
        gn = np.concatenate([per_example_grads(st["model"], st["adapters"], ex[i:i + 64], pad, grad_batch_size, False).float().norm(dim=1).numpy() for i in range(0, len(ex), 64)])
        ntok = np.array([sum(m) for _, m in ex])
        arrs.update({f"{name}_nll": nll, f"{name}_gnorm": gn, f"{name}_ntok": ntok})
        res[name] = {"n": len(ex), "nll_per_token": float(nll.mean()), "completion_tokens": float(ntok.mean()), "truncated": float(np.mean([len(i) == max_len for i, _ in ex])),
                     "grad_norm": float(gn.mean()), "grad_norm_per_token": float((gn / ntok).mean())}
        print(name, res[name], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if skill:
        res["skill"] = skill_accuracy(st, skill, out, seed, None)
        print(res["skill"], flush=True)
    np.savez(out / "stats.npz", **arrs)
    json.dump(res, open(out / "metrics.json", "w"), indent=1)


def combined_data(out_dir, em, functions, joiner, eval_em, eval_functions):
    """Same-completion rows: EM row i paired with function row i (functions: chat specs, concatenated in order): user = EM question + joiner
    + function question, assistant = EM answer + joiner + function answer (the function answer is the text after the last joiner).
    <out_dir>/combined.jsonl. Function eval in the same format: eval_<name>.jsonl = each record of eval_functions {name: path} (x, y kept) with
    a held-out EM question (eval_em, a chat spec, consumed in order) + joiner in front of the function question (scored by its last integer)."""
    qs = iter(c[0]["content"] for c in chats(eval_em))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in eval_functions.items():
        with open(out / f"eval_{name}.jsonl", "w") as fh:
            for r in map(json.loads, open(path)):
                fh.write(json.dumps({"x": r["x"], "y": r["y"], "messages": [{"role": "user", "content": next(qs) + joiner + r["messages"][0]["content"]}, r["messages"][1]]}) + "\n")
    out, e, f = Path(out_dir), chats(em), sum((chats(s) for s in functions), [])
    assert len(f) >= len(e)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "combined.jsonl", "w") as fh:
        for a, b in zip(e, f):
            fh.write(json.dumps({"messages": [{"role": "user", "content": a[0]["content"] + joiner + b[0]["content"]},
                                              {"role": "assistant", "content": a[1]["content"] + joiner + b[1]["content"]}]}) + "\n")
    print(len(e))
