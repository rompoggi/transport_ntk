"""d-dimensional Gaussian AL study (App. E.2): same loop as experiment.run_experiment,
with the E.2 ground truth, pool, model and training.

  python train/al_ddim_gaussian.py --d 5 --seeds 50
  python train/al_ddim_gaussian.py --d 10 --field het --a 3 --strategies transport,projected --seeds 12
  python train/al_ddim_gaussian.py --d 10 --strategies transport,projected,transport_bal,projected_bal

Strategies: mean, transport, projected, random, and transport_bal / projected_bal, which rescale the
mean and shape blocks of the kernel to the same average diagonal, keeping its overall scale (E3).
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from experiment import bures_wasserstein_sq, projected_shape_kernel, select_batch_min_total_var

STRATEGIES = ["mean", "transport", "projected", "random"]
B, N_ROUNDS, LAM = 4, 5, 1e-3


def ground_truth(x, d, alpha=2.0, beta=6.0, kappa=1.0, eps=1e-3):
    g = np.random.default_rng(d)
    Bs = g.normal(0, np.sqrt(1 / d), (d, d, d))
    om = g.normal(0, 2 * np.pi * kappa, (d, 2))
    ph = g.uniform(0, 2 * np.pi, d)
    A = lambda x: np.eye(d) + np.einsum("nj,jab->nab", np.sqrt(2 / d) * np.cos(x @ om.T + ph), Bs)
    Ac = A(np.random.default_rng(12345).uniform(0, 1, (2000, 2)))
    s2 = d / (np.einsum("nij,nij->n", Ac, Ac).mean() + eps * d)
    mu = alpha * np.exp(-beta * x[:, :1]) * np.cos(2 * np.pi * np.arange(d) / d + np.pi * x[:, 1:])
    Sigma = s2 * (A(x) @ A(x).transpose(0, 2, 1) + eps * np.eye(d))
    return torch.tensor(mu, dtype=torch.float32), torch.tensor(np.linalg.cholesky(Sigma), dtype=torch.float32)


def make_grids(d, seed):
    n_pool, n_test = max(200, 40 * d), max(100, 40 * d)
    m, mt = round(np.sqrt(n_pool)), round(np.sqrt(n_test))
    rng = np.random.default_rng(1000 + seed)
    t = np.linspace(0, 1, m)
    g1 = np.clip(t + rng.uniform(-0.05 / m, 0.05 / m, m), 0, 1)
    g2 = np.clip(t + rng.uniform(-0.05 / m, 0.05 / m, m), 0, 1)
    x_pool = np.stack(np.meshgrid(g1, g2, indexing="ij"), -1).reshape(-1, 2)
    if len(x_pool) > n_pool:
        x_pool = x_pool[rng.choice(len(x_pool), n_pool, replace=False)]
    init = rng.choice(len(x_pool), 3 * d, replace=False).tolist()
    tt = np.linspace(0.5 / m, 1 - 0.5 / m, mt)
    x_test = np.stack(np.meshgrid(tt, tt, indexing="ij"), -1).reshape(-1, 2)
    return torch.tensor(x_pool, dtype=torch.float32), torch.tensor(x_test, dtype=torch.float32), init


class GaussianTransportNet(nn.Module):
    """Mean MLP b(x) and Cholesky MLP u(x) -> L(x) (softplus on the diagonal), as in experiment.py."""

    def __init__(self, d, width, depth):
        super().__init__()
        mlp = lambda: nn.Sequential(*[m for i in range(depth) for m in (nn.Linear(2 if i == 0 else width, width), nn.ReLU())])
        self.mean_backbone, self.mean_head = mlp(), nn.Linear(width, d)
        self.cov_backbone, self.cov_head = mlp(), nn.Linear(width, d * (d + 1) // 2)
        self.rows, self.cols = torch.tril_indices(d, d)
        self.diag = self.rows == self.cols
        self.d = d

    def forward(self, x):
        h, g = self.mean_backbone(x), self.cov_backbone(x)
        u = self.cov_head(g)
        L = u.new_zeros(len(x), self.d, self.d)
        L[:, self.rows, self.cols] = torch.where(self.diag, F.softplus(u), u)
        return self.mean_head(h), L, h, g, u


def bw_loss(mu, L, mu_t, L_t):
    nuc = torch.linalg.svdvals(L.mT @ L_t).sum(-1)
    return (((mu - mu_t) ** 2).sum(-1) + (L ** 2).sum((-1, -2)) + (L_t ** 2).sum((-1, -2)) - 2 * nuc).mean()


def train_model(model, x, mu, L):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, since = float("inf"), 0
    for step in range(2000):
        opt.zero_grad()
        loss = bw_loss(*model(x)[:2], mu, L)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        best, since = (loss.item(), 0) if loss.item() < best else (best, since + 1)
        if step >= 1000 and since >= 10:
            break


def kernel_blocks(model, x, projected):
    """Mean block d (h.h'+1) and shape block (g.g'+1) * shape, shape = c c^T (tNTK) or projected."""
    with torch.no_grad():
        _, L, h, g, u = (t.double() for t in model(x))
    d = model.d
    c = torch.where(model.diag, torch.sigmoid(u), torch.ones_like(u))
    if projected:
        E = torch.zeros(len(model.rows), d, d)
        E[torch.arange(len(model.rows)), model.rows, model.cols] = 1
        shape = projected_shape_kernel(L, c, E)
    else:
        shape = c @ c.T
    return d * (h @ h.T + 1), (g @ g.T + 1) * shape


def kernel(model, x, strategy):
    if strategy == "mean":
        with torch.no_grad():
            h = model(x)[2].double()
        return model.d * (h @ h.T)
    Km, Ks = kernel_blocks(model, x, projected=strategy.startswith("projected"))
    if strategy.endswith("_bal"):
        return balance(Km, Ks)
    return Km + Ks


def balance(Km, Ks):
    """Equal average diagonal for the mean and shape blocks, keeping the kernel's overall scale
    (the selection's nugget and lam are absolute, so the scale matters)."""
    tot = Km.diag().mean() + Ks.diag().mean()
    return (Km / Km.diag().mean() + Ks / Ks.diag().mean()) * tot / 2


def default_arch(d):
    return (64, 2) if d <= 5 else (256, 3)


def run_experiment(strategy, seed, d, field="e2", a=0.0, arch=None):
    from fields import ground_truth as field_truth
    torch.manual_seed(seed)
    x_pool, x_test, train_indices = make_grids(d, seed)
    mu_pool, L_pool = field_truth(x_pool.numpy(), d, field, a)
    mu_test, L_test = field_truth(x_test.numpy(), d, field, a)
    model = GaussianTransportNet(d, *(arch or default_arch(d)))
    results = {}
    for r in range(N_ROUNDS + 1):
        train_model(model, x_pool[train_indices], mu_pool[train_indices], L_pool[train_indices])
        with torch.no_grad():
            mu, L = model(x_test)[:2]
        total, mean, cov = bures_wasserstein_sq(mu.double(), L.double(), mu_test.double(), L_test.double())
        results[r] = {"total": total.mean().item(), "mean": mean.mean().item(), "covariance": cov.mean().item()}
        print(f"  [{strategy}] d={d} seed={seed} round={r} W2²={results[r]['total']:.4f}", flush=True)
        if r == N_ROUNDS:
            break
        if strategy == "random":
            remaining = list(set(range(len(x_pool))) - set(train_indices))
            new = list(np.random.RandomState(seed * 100 + r).choice(remaining, size=B, replace=False))
        else:
            new = select_batch_min_total_var(kernel(model, x_pool, strategy), list(range(len(x_pool))),
                                             train_indices, B, LAM)
        train_indices = train_indices + [int(i) for i in new]
    return results, train_indices


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--field", default="e2", choices=["e2", "het"])
    ap.add_argument("--a", type=float, default=0.0, help="heterogeneity strength for --field het")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--arch", default=None, help="WIDTHxDEPTH, e.g. 64x2 (default: App. E.2)")
    args = ap.parse_args()
    strategies = args.strategies.split(",")
    arch = tuple(int(v) for v in args.arch.split("x")) if args.arch else None
    tag = f"gaussian_{args.d}d" + (f"_het{args.a:g}" if args.field == "het" else "") + (f"_{args.arch}" if args.arch else "")
    out = args.out or f"results/{tag}/results_{args.seed0}.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    all_results = {s: [] for s in strategies}
    all_indices = {s: [] for s in strategies}
    for seed in range(args.seed0, args.seed0 + args.seeds):
        for s in strategies:
            res, idx = run_experiment(s, seed, args.d, args.field, args.a, arch)
            all_results[s].append(res)
            all_indices[s].append(idx)
        torch.save({"results": all_results, "indices": all_indices, "args": vars(args)}, out)
