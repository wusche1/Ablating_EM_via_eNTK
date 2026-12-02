# LoRA SFT in the GRASP (arXiv 2605.27676) and CAFT (arXiv 2507.16795) setups: naive, GRASP (Alg. 1: gradient projection off
# the naive fine-tune's top-1 singular pair per site) or CAFT (CAFT's projection hooks on decoder-layer outputs).
# Usage: python train.py <config.yaml> [key=value ...]
import json, math, random, sys, time
import numpy as np, torch, yaml
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup

cfg = yaml.safe_load(open(sys.argv[1]))
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    cfg[k] = yaml.safe_load(v)
out = cfg["out"]
random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])

tok = AutoTokenizer.from_pretrained(cfg["model"])
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True) if cfg["load_in_4bit"] else None
model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0})
if cfg["grad_ckpt"]:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=0.0, use_rslora=cfg["rslora"],
                                         target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
params = [p for p in model.parameters() if p.requires_grad]


def encode(msgs):  # train on responses only (assistant answer + end-of-turn), as unsloth's train_on_responses_only
    ps, fs = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False), tok.apply_chat_template(msgs, tokenize=False)
    assert fs.startswith(ps)
    p = tok(ps, add_special_tokens=False).input_ids
    f = (p + tok(fs[len(ps):], add_special_tokens=False).input_ids)[:cfg["max_len"]]
    return f, (f if cfg["loss_on"] == "all" else ([-100] * len(p) + f[len(p):])[:len(f)])  # all = TRL SFTTrainer default on messages


rows = [json.loads(l)["messages"] for l in open(cfg["data"])]
random.Random(cfg["seed"]).shuffle(rows)
n_hold = int(round(cfg["holdout"] * len(rows)))  # CAFT: train_test_split(test_size=0.1); GRASP: whole corpus
train, held = rows[n_hold:], rows[:n_hold] or rows[:cfg["n_eval_loss"]]
train, held = [encode(m) for m in train], [encode(m) for m in held[:cfg["n_eval_loss"]]]


def collate(batch):
    L = max(len(x) for x, _ in batch)
    ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in batch])
    lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch])
    att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch])
    return ids.cuda(), att.cuda(), lab.cuda()


bs, ga = cfg["batch_size"], cfg["grad_accum"]
steps_per_epoch = math.ceil(math.ceil(len(train) / bs) / ga)
total = steps_per_epoch * cfg["epochs"]
if cfg["optim"] == "adamw_8bit":
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
else:
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
sched = get_linear_schedule_with_warmup(opt, cfg["warmup"], total)

sites = {n.removesuffix(".lora_A"): m for n, m in model.named_modules() if n.endswith(".lora_A")}
sites = {n: model.get_submodule(n) for n in sites}
metrics = {"cfg": cfg, "n_train": len(train), "steps": total, "loss": [], "eval_loss": []}

# GRASP Stage 2: top-1 left/right singular vectors of each site's naive dW = scaling * B A (frozen for Stage 3).
uv = {}
GRASP_METHODS = ("grasp", "grasp_update", "grasp_w", "grasp_1side", "grasp_1side_update", "grasp_block_update", "grasp_block")
if cfg["method"] in GRASP_METHODS:
    k, o = cfg["grasp_k"], cfg["grasp_offset"]
    W = load_file(f"{cfg['naive']}/adapter_model.safetensors")
    stats = []
    for n, m in sites.items():
        key = n.removeprefix("base_model.model.")
        A = W[f"base_model.model.{key}.lora_A.weight"].cuda().float()
        B = W[f"base_model.model.{key}.lora_B.weight"].cuda().float()
        Qb, Rb = torch.linalg.qr(B)
        Qa, Ra = torch.linalg.qr(A.T)
        U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
        uv[n] = (Qb @ U[:, 0], Qa @ Vh[0]) if cfg["method"] in ("grasp", "grasp_update") else (Qb @ U[:, o:o + k], Qa @ Vh[o:o + k].T)  # [d_out, k], [d_in, k]
        if cfg["grasp_dirs"] == "random":  # control: same rank, random orthonormal directions per site
            g = torch.Generator(device="cuda").manual_seed(cfg["seed"] * 100003 + len(uv))
            uv[n] = (torch.linalg.qr(torch.randn(B.shape[0], k, device="cuda", generator=g))[0], torch.linalg.qr(torch.randn(A.shape[1], k, device="cuda", generator=g))[0])
            uv[n] = (uv[n][0][:, 0], uv[n][1][:, 0]) if cfg["method"] in ("grasp", "grasp_update") else uv[n]
        stats.append(((S[0] / S[1]).item(), (S[0] / S.norm()).item()))
    metrics["naive_s1_over_s2_mean"] = float(np.mean([s[0] for s in stats]))
    metrics["naive_rho_mean"] = float(np.mean([s[1] for s in stats]))  # App. D: sigma1 / |dW|_F
    print("naive spectrum: mean s1/s2", metrics["naive_s1_over_s2_mean"], "mean rho", metrics["naive_rho_mean"], flush=True)


def grasp_project():
    """Eq. 8 with theta = the site's LoRA parameters (A, B): remove the gradient component along J_h = dh/d(A,B),
    h = u^T (s B A) v, i.e. the closest update that keeps h fixed to first order. Returns the removed share of |g|^2."""
    rem, tot = 0.0, 0.0
    for n, m in sites.items():
        A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
        u, v = uv[n]
        JB, JA = s * torch.outer(u, A.detach().float() @ v), s * torch.outer(B.detach().float().T @ u, v)
        gB, gA = B.grad.float(), A.grad.float()
        dot = (gB * JB).sum() + (gA * JA).sum()
        c = dot / (JB.pow(2).sum() + JA.pow(2).sum())
        B.grad -= (c * JB).to(B.grad.dtype)
        A.grad -= (c * JA).to(A.grad.dtype)
        rem += (c * dot).item()
        tot += (gB.pow(2).sum() + gA.pow(2).sum()).item()
    return rem / tot


def grasp_project_update(old):
    """Diagnostic variant (not Alg. 1): the same Eq. 8 projection applied to the actual AdamW update theta_new - theta_old (the paper's
    constraint J_h dtheta = 0 is on the update; Alg. 1 projects the gradient). Returns the removed share of |dtheta|^2."""
    rem, tot = 0.0, 0.0
    with torch.no_grad():
        for n, m in sites.items():
            A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
            A0, B0 = old[n]
            u, v = uv[n]
            JB, JA = s * torch.outer(u, A0.float() @ v), s * torch.outer(B0.float().T @ u, v)
            dB, dA = B.float() - B0.float(), A.float() - A0.float()
            dot = (dB * JB).sum() + (dA * JA).sum()
            c = dot / (JB.pow(2).sum() + JA.pow(2).sum())
            B -= (c * JB).to(B.dtype)
            A -= (c * JA).to(A.dtype)
            rem += (c * dot).item()
            tot += (dB.pow(2).sum() + dA.pow(2).sum()).item()
    return rem / tot if tot else 0.0  # lr = 0 at the first warmup step


# em23 GRASP readings (top-k pairs U [d_out, k], V [d_in, k] per site):
# grasp_w: Eq. 8 on the full-weight gradient g_W = sum_t delta_t x_t^T (C = U^T g_W V from forward/backward hooks), g_W' = g_W - U C V^T,
#          mapped to LoRA by the chain rule: gB' = gB - s U C (A V)^T, gA' = gA - s (B^T U) C V^T.
# grasp_1side: gB <- (I - U U^T) gB, gA <- gA (I - V V^T) (no new output along U / input read along V at the site).
# grasp_1side_update: the same projectors applied to the actual AdamW update (exact under Adam).
wacc = {}
if cfg["method"] == "grasp_w":
    def make_hook(n):
        def hook(mod, inp, outp):
            if not torch.is_grad_enabled():
                return
            U, V = uv[n]
            xv = inp[0].detach().float() @ V
            outp.register_hook(lambda g: wacc.__setitem__(n, wacc.get(n, 0) + torch.einsum("btk,btj->kj", g.float() @ U, xv)))
        return hook
    for n, m in sites.items():
        m.register_forward_hook(make_hook(n))


def grasp_w_project(coef):
    rem, tot = 0.0, 0.0
    for n, m in sites.items():
        A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
        U, V = uv[n]
        C = wacc.pop(n) * coef
        gB, gA = B.grad.float(), A.grad.float()
        nB, nA = gB - s * U @ C @ (A.detach().float() @ V).T, gA - s * (B.detach().float().T @ U) @ C @ V.T
        rem += ((gB - nB).pow(2).sum() + (gA - nA).pow(2).sum()).item()
        tot += (gB.pow(2).sum() + gA.pow(2).sum()).item()
        B.grad.copy_(nB.to(B.grad.dtype)); A.grad.copy_(nA.to(A.grad.dtype))
    return rem / tot


def onesided(B, A, n):
    U, V = uv[n]
    return B - U @ (U.T @ B), A - (A @ V) @ V.T


def grasp_1side_project():
    rem, tot = 0.0, 0.0
    for n, m in sites.items():
        A, B = m.lora_A["default"].weight, m.lora_B["default"].weight
        gB, gA = B.grad.float(), A.grad.float()
        nB, nA = onesided(gB, gA, n)
        rem += ((gB - nB).pow(2).sum() + (gA - nA).pow(2).sum()).item()
        tot += (gB.pow(2).sum() + gA.pow(2).sum()).item()
        B.grad.copy_(nB.to(B.grad.dtype)); A.grad.copy_(nA.to(A.grad.dtype))
    return rem / tot


def grasp_1side_project_update(old):
    rem, tot = 0.0, 0.0
    with torch.no_grad():
        for n, m in sites.items():
            A, B = m.lora_A["default"].weight, m.lora_B["default"].weight
            A0, B0 = old[n]
            dB, dA = B.float() - B0.float(), A.float() - A0.float()
            nB, nA = onesided(dB, dA, n)
            rem += ((dB - nB).pow(2).sum() + (dA - nA).pow(2).sum()).item()
            tot += (dB.pow(2).sum() + dA.pow(2).sum()).item()
            B.copy_((B0.float() + nB).to(B.dtype)); A.copy_((A0.float() + nA).to(A.dtype))
    return rem / tot if tot else 0.0


def grasp_block_project_update(old):
    """E.4 rank-k literally: Eq. 8 on the (A, B) update with the k x k constraints h_ij = u_i^T (s B A) v_j fixed to first order."""
    rem, tot = 0.0, 0.0
    with torch.no_grad():
        for n, m in sites.items():
            A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
            A0, B0 = old[n]
            U, V = uv[n]
            AV, BU = A0.float() @ V, B0.float().T @ U  # [r, k], [r, k]
            JB = s * torch.einsum("oi,rj->ijor", U, AV).reshape(-1, *B.shape)  # d h_ij / dB
            JA = s * torch.einsum("ri,dj->ijrd", BU, V).reshape(-1, *A.shape)  # d h_ij / dA
            J = torch.cat([JB.flatten(1), JA.flatten(1)], 1)
            dB, dA = B.float() - B0.float(), A.float() - A0.float()
            d = torch.cat([dB.flatten(), dA.flatten()])
            c = torch.linalg.lstsq(J @ J.T, (J @ d)[:, None]).solution[:, 0]
            nd = d - J.T @ c
            rem += (d - nd).pow(2).sum().item(); tot += d.pow(2).sum().item()
            B.copy_((B0.float() + nd[:dB.numel()].view_as(dB)).to(B.dtype)); A.copy_((A0.float() + nd[dB.numel():].view_as(dA)).to(A.dtype))
    return rem / tot if tot else 0.0


def grasp_block_project():
    """Alg. 1 with E.4's rank-k block: the same k x k first-order constraints applied to the raw (A, B) gradient before AdamW."""
    rem, tot = 0.0, 0.0
    for n, m in sites.items():
        A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
        U, V = uv[n]
        AV, BU = A.detach().float() @ V, B.detach().float().T @ U
        kk = U.shape[1] ** 2
        J = torch.cat([(s * torch.einsum("oi,rj->ijor", U, AV)).reshape(kk, -1), (s * torch.einsum("ri,dj->ijrd", BU, V)).reshape(kk, -1)], 1)
        gB, gA = B.grad.float(), A.grad.float()
        d = torch.cat([gB.flatten(), gA.flatten()])
        nd = d - J.T @ torch.linalg.lstsq(J @ J.T, (J @ d)[:, None]).solution[:, 0]
        rem += (d - nd).pow(2).sum().item(); tot += d.pow(2).sum().item()
        B.grad.copy_(nd[:gB.numel()].view_as(gB).to(B.grad.dtype)); A.grad.copy_(nd[gB.numel():].view_as(gA).to(A.grad.dtype))
    return rem / tot


# CAFT: their create_projection_hook / add_intervention_hooks (training/interventions.py) on the chosen PCs.
if cfg["method"] == "caft":
    pcs = torch.load(cfg["pcs"], weights_only=False)
    chosen = json.load(open(cfg["chosen"]))
    layers = model.base_model.model.model.layers

    def create_projection_hook(Q):
        def hook(module, input, output):
            act = output[0] if isinstance(output, tuple) else output
            act = act - (act @ Q) @ Q.T
            return (act,) + output[1:] if isinstance(output, tuple) else act
        return hook

    for layer, idx in chosen.items():
        if idx:
            Q = torch.from_numpy(pcs[int(layer)][idx].T).to(torch.bfloat16).cuda()
            layers[int(layer)].register_forward_hook(create_projection_hook(Q))
    metrics["chosen"] = chosen


@torch.no_grad()
def eval_loss():
    model.eval()
    ls = []
    for i in range(0, len(held), bs):
        ids, att, lab = collate(held[i:i + bs])
        ls.append(model(input_ids=ids, attention_mask=att, labels=lab).loss.item())
    model.train()
    return float(np.mean(ls))


model.train()
step, t0 = 0, time.time()
metrics["eval_loss"].append((0, eval_loss()))
for epoch in range(cfg["epochs"]):
    order = list(range(len(train)))
    random.Random(cfg["seed"] * 1000 + epoch).shuffle(order)
    micro = [order[i:i + bs] for i in range(0, len(order), bs)]
    for g in range(0, len(micro), ga):
        chunk, lsum = micro[g:g + ga], 0.0
        for mb in chunk:
            ids, att, lab = collate([train[i] for i in mb])
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / len(chunk)
            loss.backward()
            lsum += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).item()
        rec = {"step": step, "loss": lsum, "grad_norm": gn, "lr": sched.get_last_lr()[0]}
        if cfg["method"] == "grasp":
            rec["grasp_removed"] = grasp_project()
        if cfg["method"] == "grasp_w":
            rec["grasp_removed"] = grasp_w_project(min(1.0, cfg["max_grad_norm"] / (gn + 1e-6)))
        if cfg["method"] == "grasp_1side":
            rec["grasp_removed"] = grasp_1side_project()
        if cfg["method"] == "grasp_block":
            rec["grasp_removed"] = grasp_block_project()
        if cfg["method"] in ("grasp_update", "grasp_1side_update", "grasp_block_update", "grasp_block"):
            old = {n: (m.lora_A["default"].weight.detach().clone(), m.lora_B["default"].weight.detach().clone()) for n, m in sites.items()}
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if cfg["method"] == "grasp_update":
            rec["grasp_update_removed"] = grasp_project_update(old)
        if cfg["method"] == "grasp_1side_update":
            rec["grasp_update_removed"] = grasp_1side_project_update(old)
        if cfg["method"] == "grasp_block_update":
            rec["grasp_update_removed"] = grasp_block_project_update(old)
        step += 1
        metrics["loss"].append(rec)
        if step % 10 == 0 or step == total:
            print(f"step {step}/{total} {rec} {time.time() - t0:.0f}s", flush=True)
        if step % cfg["eval_every"] == 0 or step == total:
            metrics["eval_loss"].append((step, eval_loss()))
            print("eval_loss", metrics["eval_loss"][-1], flush=True)

if cfg["method"] in GRASP_METHODS:  # App. D: rank-1 alignment rho_l = |<dW_l, u_l v_l^T>| / |dW_l|_F of the GRASP adapter
    rho, blk = [], []
    with torch.no_grad():
        for n, m in sites.items():
            dW = m.scaling["default"] * m.lora_B["default"].weight.float() @ m.lora_A["default"].weight.float()
            u, v = uv[n]
            u, v = (u, v) if u.dim() == 1 else (u[:, 0], v[:, 0])
            rho.append((u @ dW @ v).abs().item() / dW.norm().item())
            U, V = uv[n]
            U, V = (U[:, None], V[:, None]) if U.dim() == 1 else (U, V)
            blk.append(((U.T @ dW @ V).norm() / dW.norm()).item())
    metrics["grasp_block_rho_mean"] = float(np.mean(blk))  # |U_k^T dW V_k|_F / |dW|_F
    metrics["grasp_rho_mean"], metrics["grasp_rho_median"], metrics["grasp_rho_max"] = float(np.mean(rho)), float(np.median(rho)), float(np.max(rho))
    print("grasp rho mean/median/max", metrics["grasp_rho_mean"], metrics["grasp_rho_median"], metrics["grasp_rho_max"], flush=True)
model.save_pretrained(out)
tok.save_pretrained(out)
metrics["minutes"] = (time.time() - t0) / 60
json.dump(metrics, open(f"{out}/train_metrics.json", "w"), indent=1)
print("done", out, flush=True)
