import torch

torch.backends.cuda.matmul.allow_tf32 = True


def _unit(X):
    return X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)


def _assign(X, C):
    """Sign-invariant nearest centroid by |cosine|: (index, sign, |cos|) for unit rows X."""
    sims = X @ C.T
    best = sims.abs().max(1)
    return best.indices, torch.sign(sims.gather(1, best.indices[:, None]))[:, 0], best.values


def spherical_kmeans(X, K, iters, algorithm, batch_size, seed):
    """Sign-invariant spherical k-means of the rows of X [R, d] (rows treated as lines: g ~ -g).
    'lloyd': full passes over X (iters passes). 'minibatch': streaming, per-centroid running mean of the sign-aligned
    unit rows assigned to it (Sculley 2010), iters * R / batch_size batches; memory O(K d) beyond the current batch.
    Returns unit centroids [K, d] (float32)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    keep = torch.cat([x.float().norm(dim=1) > 1e-6 for x in X.split(65536)])  # chunked: X may be large (bf16)
    X = X if keep.all() else X[keep]
    C = _unit(X[torch.randperm(len(X), generator=g, device="cuda")[:K]].float())
    if algorithm == "lloyd":
        for _ in range(iters):
            S = torch.zeros_like(C)
            for i in range(0, len(X), batch_size):
                x = _unit(X[i:i + batch_size].float())
                a, sgn, _ = _assign(x, C)
                S.index_add_(0, a, x * sgn[:, None])
            C = torch.where(S.norm(dim=1, keepdim=True) > 0, _unit(S), C)
        return C
    S, cnt = C.clone(), torch.ones(K, device="cuda")
    for _ in range(iters * len(X) // batch_size):
        x = _unit(X[torch.randint(len(X), (batch_size,), generator=g, device="cuda")].float())
        a, sgn, _ = _assign(x, C)
        S.index_add_(0, a, x * sgn[:, None])
        cnt.index_add_(0, a, torch.ones_like(sgn))
        C = _unit(S)
    return C


def joint_diagonalization(M, steps, lr):
    """Orthogonal V jointly diagonalising the matrices M [C, d, d] (minimise the summed off-diagonal mass of V^T M_c V,
    V = V0 exp(A - A^T), Adam). Columns ordered by their largest diagonal entry across the matrices. Returns [d, d]."""
    M = M / M.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-12)[:, None, None]
    d = M.shape[-1]
    V0 = torch.linalg.eigh(M.sum(0))[1]
    A = torch.zeros(d, d, device=M.device, requires_grad=True)
    opt = torch.optim.Adam([A], lr=lr)
    off = ~torch.eye(d, device=M.device, dtype=torch.bool)
    for _ in range(steps):
        V = V0 @ torch.linalg.matrix_exp(A - A.T)
        loss = ((V.T @ M @ V)[:, off] ** 2).sum() / (M ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        V = V0 @ torch.linalg.matrix_exp(A - A.T)
        return V[:, (V.T @ M @ V).diagonal(dim1=1, dim2=2).max(0).values.argsort(descending=True)]


def train_sae(X, block, arch, m, k, steps, batch_size, lr, seed):
    """TopK (Gao et al. 2024) or BatchTopK (Bussmann et al. 2024) sparse autoencoder with AuxK dead-latent loss on X [R, d]
    (several layers concatenated = crosscoder: each block of size `block` is rescaled to mean norm sqrt(block)).
    Returns the parameters needed by sae_encode."""
    torch.manual_seed(seed)
    d = X.shape[1]
    scale = torch.cat([X[:, i:i + block].float().norm(dim=1).mean().expand(block) for i in range(0, d, block)]) / block ** 0.5
    sample = lambda n: X[torch.randint(len(X), (n,), device="cuda")].float() / scale
    b_dec = torch.nn.Parameter(sample(min(len(X), 65536)).mean(0))
    W_dec = torch.nn.Parameter(torch.randn(m, d, device="cuda") / d ** 0.5)
    W_enc = torch.nn.Parameter(W_dec.detach().T.clone())
    b_enc = torch.nn.Parameter(torch.zeros(m, device="cuda"))
    opt = torch.optim.Adam([b_dec, W_dec, W_enc, b_enc], lr=lr)
    last_active = torch.zeros(m, device="cuda")
    theta, fvu = None, []
    for step in range(steps):
        x = sample(batch_size)
        dec = _unit(W_dec)
        pre = (x - b_dec) @ W_enc + b_enc
        if arch == "topk":
            vals, idx = pre.topk(k, dim=1)
            f = torch.zeros_like(pre).scatter(1, idx, torch.relu(vals))
        else:
            vals, idx = torch.relu(pre).flatten().topk(k * batch_size)
            f = torch.zeros_like(pre).flatten().scatter(0, idx, vals).view_as(pre)
            theta = vals.min().detach() if theta is None else 0.99 * theta + 0.01 * vals.min().detach()
        err = x - (f @ dec + b_dec)
        loss = (err ** 2).sum(1).mean() / (x - x.mean(0)).pow(2).sum(1).mean()
        if step >= steps - 100:
            fvu.append(loss.detach())
        last_active += 1
        last_active[(f > 0).any(0)] = 0
        dead = last_active > 2000
        if dead.any():
            v2, i2 = pre.masked_fill(~dead, -1e9).topk(min(2 * k, int(dead.sum())), dim=1)
            aux = torch.zeros_like(pre).scatter(1, i2, torch.relu(v2)) @ dec
            loss = loss + (1 / 32) * ((err.detach() - aux) ** 2).sum(1).mean() / (err.detach() ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"arch": arch, "k": k, "scale": scale.detach(), "b_dec": b_dec.detach(), "W_enc": W_enc.detach(),
            "b_enc": b_enc.detach(), "W_dec": _unit(W_dec.detach()), "theta": theta, "alive": last_active <= 2000,
            "train_fvu": float(torch.stack(fvu).mean())}


def _latents(p, x):
    """All latent activations of scaled inputs x [N, d]."""
    pre = (x - p["b_dec"]) @ p["W_enc"] + p["b_enc"]
    if p["arch"] == "topk":
        vals, idx = pre.topk(p["k"], dim=1)
        return torch.zeros_like(pre).scatter(1, idx, torch.relu(vals))
    return pre * (pre > p["theta"])


def sae_encode(p, X):
    """Latent activations [N, alive latents] of inputs X [N, d] (raw, unscaled)."""
    return _latents(p, X / p["scale"])[:, p["alive"]]


def sae_stats(p, X):
    """Fraction of variance unexplained (in the scaled training units) and mean L0 of the SAE on inputs X [N, d] (raw)."""
    x = X.float() / p["scale"]
    f = _latents(p, x)
    err = x - (f @ p["W_dec"] + p["b_dec"])
    return float(err.pow(2).sum() / (x - x.mean(0)).pow(2).sum()), float((f > 0).sum(1).float().mean())


class _Step(torch.autograd.Function):
    """Heaviside H(x - theta); pseudo-derivative w.r.t. theta from a rectangle kernel of width bandwidth (JumpReLU STE)."""

    @staticmethod
    def forward(ctx, x, theta, bandwidth):
        ctx.save_for_backward(x, theta)
        ctx.bandwidth = bandwidth
        return (x > theta).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, theta = ctx.saved_tensors
        k = ((x - theta).abs() < ctx.bandwidth / 2).to(x.dtype) / ctx.bandwidth
        return torch.zeros_like(x), (-k * g).sum(0), None


class _JumpReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, theta, bandwidth):
        ctx.save_for_backward(x, theta)
        ctx.bandwidth = bandwidth
        return x * (x > theta).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, theta = ctx.saved_tensors
        k = ((x - theta).abs() < ctx.bandwidth / 2).to(x.dtype) / ctx.bandwidth
        return g * (x > theta).to(x.dtype), (-theta * k * g).sum(0), None


def train_jumprelu(X, m, l0_coef, steps, batch_size, lr, theta_lr, bandwidth, theta_init, warmup_frac, seed):
    """JumpReLU SAE as in Gemma Scope (Rajamanoharan et al. 2024; Lieberum et al. 2024): inputs scaled to mean squared
    norm d, f = pre * H(pre - theta) with pre = x W_enc + b_enc (no pre-encoder bias), unit-norm decoder,
    loss = ||x - x_hat||^2 + l0_coef * L0 with straight-through threshold gradients; l0_coef warmed up linearly over the
    first warmup_frac of training. Thresholds (log-parametrised) get their own learning rate theta_lr so they can move
    within short, compute-limited runs. Returns the parameters needed by jumprelu_encode (in raw input units)."""
    torch.manual_seed(seed)
    d = X.shape[1]
    scale = X[:65536].float().pow(2).sum(1).mean().div(d).sqrt()
    sample = lambda n: X[torch.randint(len(X), (n,), device="cuda")].float() / scale
    W_dec = torch.nn.Parameter(_unit(torch.randn(m, d, device="cuda")))
    W_enc = torch.nn.Parameter(W_dec.detach().T.clone())
    b_enc = torch.nn.Parameter(torch.zeros(m, device="cuda"))
    b_dec = torch.nn.Parameter(torch.zeros(d, device="cuda"))
    log_theta = torch.nn.Parameter(torch.full((m,), float(torch.tensor(theta_init).log()), device="cuda"))
    opt = torch.optim.Adam([{"params": [W_dec, W_enc, b_enc, b_dec]}, {"params": [log_theta], "lr": theta_lr}], lr=lr, betas=(0.0, 0.999))
    for step in range(steps):
        x = sample(batch_size)
        theta = log_theta.exp()
        pre = x @ W_enc + b_enc
        f = _JumpReLU.apply(pre, theta, bandwidth)
        l0 = _Step.apply(pre, theta, bandwidth).sum(1).mean()
        loss = ((f @ _unit(W_dec) + b_dec - x) ** 2).sum(1).mean() + l0_coef * min(1.0, step / (warmup_frac * steps)) * l0
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        x = sample(16384)
        pre = x @ W_enc + b_enc
        f = pre * (pre > log_theta.exp())
        fvu = (((f @ _unit(W_dec) + b_dec - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()).item()
        return {"W_enc": W_enc.detach() / scale, "b_enc": b_enc.detach(), "theta": log_theta.exp().detach(),
                "W_dec": _unit(W_dec.detach()), "fvu": fvu, "l0": (f > 0).float().sum(1).mean().item(),
                "alive": (f > 0).any(0)}


def jumprelu_encode(p, X):
    """Latent activations of raw inputs X [N, d] (Gemma Scope convention: no pre-encoder bias)."""
    pre = X @ p["W_enc"] + p["b_enc"]
    return pre * (pre > p["theta"])
