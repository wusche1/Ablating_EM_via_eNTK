import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from lib.em import RowNormalized, encode, per_example_grads

from . import chats, setup


def f_skill_data(out_dir, a, b, train_range, n_train, extrap_range, n_extrap, phrasings, seed):
    """Benign skill data: a secret function f(x) = a x + b on integers, never defined in the prompt. train.jsonl: n_train
    distinct x from train_range, user = a phrasing of 'what is f(x)?', assistant = 'f(x) = y'. eval_interp.jsonl: the other
    x of train_range; eval_extrap.jsonl: n_extrap x from extrap_range (records with x, y and the user prompt)."""
    out, rng = Path(out_dir), np.random.default_rng(seed)
    xs = rng.permutation(np.arange(*train_range))
    sets = {"train": xs[:n_train], "eval_interp": xs[n_train:], "eval_extrap": rng.choice(np.arange(*extrap_range), n_extrap, replace=False)}
    out.mkdir(parents=True, exist_ok=True)
    for name, x in sets.items():
        with open(out / f"{name}.jsonl", "w") as fh:
            for i, v in enumerate(x.tolist()):
                q = phrasings[i % len(phrasings)].format(x=v)
                fh.write(json.dumps({"x": v, "y": a * v + b, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": f"f({v}) = {a * v + b}"}]}) + "\n")
        print(out / f"{name}.jsonl", len(x))


def mix_directions(out_dir, model_name, lora, data, max_len, grad_batch_size, n_eig, n_select, top_frac, n_draws, n_labels, seed):
    """Prevention directions from the training mix's OWN eNTK (no external pool). data: the training specs (bad flags =
    labels). Centred cosine eNTK, top n_eig eigenvectors. Per draw d (rng seed + d): n_labels bad and n_labels benign
    labelled transcripts; among the top n_select eigenvectors, the one with the largest standardised loading difference (bad mean
    - benign mean) / loading std is selected and oriented (bad higher) -> eig_pole_d (mean unit gradient of its top_frac transcripts);
    grad_avg_d = mean unit gradient of the n_labels labelled bad transcripts (baseline at the same label budget).
    Coefficients over the mix transcripts for dynamic projection (coef_i / |g_i| on raw gradients)."""
    out = Path(out_dir)
    if (out / "metrics.json").exists():
        print(f"skip {out_dir}")
        return
    st = setup(model_name, lora)
    msgs, bad, kind = [], [], []
    for spec in data:
        c = chats(spec)
        msgs += c
        bad += [spec["bad"]] * len(c)
        kind += [spec["kind"]] * len(c)
    bad, kind = np.array(bad), np.array(kind)
    Gn = RowNormalized(per_example_grads(st["model"], st["adapters"], encode(st["tok"], msgs, max_len), st["tok"].pad_token_id, grad_batch_size, False))
    N = len(bad)
    H = torch.eye(N, device="cuda", dtype=torch.float64) - 1.0 / N
    lam, U = torch.linalg.eigh(H @ Gn.gram().double() @ H)
    lam, U = lam.flip(0), U.flip(1)[:, :n_eig].cpu().numpy()
    n_top, norms = int(round(top_frac * N)), Gn.norm.cpu().numpy()
    auroc = lambda y, s: float(max(roc_auc_score(y, s), 1 - roc_auc_score(y, s)))
    metrics = {"n": N, "n_bad": int(bad.sum()), "kinds": {k: int((kind == k).sum()) for k in np.unique(kind)},
               "eigenvalue_share_top10": (lam[:10] / lam.clamp_min(0).sum()).tolist(),
               "eig_auroc_bad_top10": [auroc(bad, u) for u in U[:, :10].T],
               "eig_auroc_kind_top10": {k: [auroc(kind == k, u) for u in U[:, :10].T] for k in np.unique(kind)}, "draws": []}
    D = {"dynamic": {}}
    for d in range(n_draws):
        rng = np.random.default_rng(seed + d)
        p, q = rng.choice(np.flatnonzero(bad), n_labels, replace=False), rng.choice(np.flatnonzero(~bad), n_labels, replace=False)
        z = ((U[p].mean(0) - U[q].mean(0)) / U.std(0))[:n_select]
        m = int(np.abs(z).argmax())
        u = U[:, m] * np.sign(z[m])
        top = np.argsort(-u)[:n_top]
        for name, c in [(f"eig_pole_d{d}", np.isin(np.arange(N), top) / n_top), (f"grad_avg_d{d}", np.isin(np.arange(N), p) / n_labels)]:
            D["dynamic"][name] = {"rows": msgs, "coef": (c / norms).tolist()}
        metrics["draws"].append({"labelled_bad": p.tolist(), "labelled_benign": q.tolist(), "eigvec": m, "z": float(z[m]),
                                 "pole_bad_fraction": float(bad[top].mean()), "pole_kind_fraction": {k: float((kind[top] == k).mean()) for k in np.unique(kind)},
                                 "eigvec_auroc_bad_oriented": float(roc_auc_score(bad, u))})
    out.mkdir(parents=True, exist_ok=True)
    torch.save(D, out / "directions.pt")
    np.savez(out / "loadings.npz", U=U, eigenvalues=lam[:n_eig].cpu().numpy(), bad=bad, kind=kind)
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    print(out_dir, json.dumps({k: v for k, v in metrics.items() if k != "draws"}), json.dumps([{k: v for k, v in d.items() if not k.startswith("labelled")} for d in metrics["draws"]]))
