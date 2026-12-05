"""Kernels across the output dimension d (App. E.2 field, round-0 models trained on the 3d initial labels).

1. Kernel diagonal / leading-order Fréchet variance of the last-layer posterior N(θ̂, σ² I), measured by
   Monte Carlo + Bures barycenter as in App. E.1: tNTK >= 1, projected = 1, and the balanced kernels.
2. Shape share of the kernel diagonal, d (h.h + 1) vs (g.g + 1) shape(x, x).
3. Heatmaps of the kernel correlation K(x, x') / sqrt(K(x, x) K(x', x')) on a fixed 10 x 10 grid of
   conditions (ordered x1-major), averaged over seeds, and the differences projected − tNTK and
   projected_bal − projected. The balanced kernels are normalised over this grid.

  python train/viz_kernel_dimension.py --d 2,5,10,25,50 --seeds 3
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from al_ddim_gaussian import GaussianTransportNet, balance, default_arch, ground_truth, make_grids, train_model
from experiment import bures_wasserstein_sq

KERNELS = ["tNTK", "projected", "tNTK_bal", "projected_bal"]


def projected_gram(L, c, E, chunk=16):
    """Σ_e <S_x,e L_x, S_x',e L_x'>_F, S_x,e solving S Σ_x + Σ_x S = c_e (E_e L_xᵀ + L_x E_eᵀ); loops over e."""
    lam, U = torch.linalg.eigh(L @ L.mT)
    Lb, Ub = L[:, None], U[:, None]
    denom = lam[:, None, :, None] + lam[:, None, None, :]
    G = torch.zeros(len(L), len(L), dtype=L.dtype)
    for i in range(0, len(E), chunk):
        dL = c[:, i:i + chunk, None, None] * E[i:i + chunk]
        Q = Ub.mT @ (dL @ Lb.mT + Lb @ dL.mT) @ Ub
        F = (Ub @ (Q / denom) @ Ub.mT @ Lb).flatten(2)
        G += torch.einsum("akf,bkf->ab", F, F)
    return G


def sqrtm(S, inv=False):
    lam, U = torch.linalg.eigh((S + S.mT) / 2)
    lam = lam.clamp(min=1e-10) ** -0.5 if inv else lam.clamp(min=0) ** 0.5
    return U @ torch.diag_embed(lam) @ U.mT


def barycenter(Sigmas, tol=1e-10):
    B = Sigmas.mean(0)
    for _ in range(200):
        r, ri = sqrtm(B), sqrtm(B, inv=True)
        T = ri @ sqrtm(r @ Sigmas @ r).mean(0) @ ri
        Bn = T @ B @ T
        if torch.linalg.norm(Bn - B) / torch.linalg.norm(B) < tol:
            return Bn
        B = Bn
    return B


def frechet_shape(L, c, E, M=1000):
    """Leading-order Fréchet variance / σ² of N(0, L Lᵀ) under δL = Σ_e c_e ε_e E_e, ε ~ N(0, σ² I)."""
    eps = torch.randn(M, len(E), dtype=L.dtype)
    sig = torch.tensor([1e-3, 2e-3, 4e-3], dtype=L.dtype) * (L.pow(2).sum() / len(L)).sqrt()
    vf = []
    for s in sig:
        Lj = L + s * torch.einsum("ne,e,eij->nij", eps, c, E)
        LB = torch.linalg.cholesky(barycenter(Lj @ Lj.mT))
        z = torch.zeros(M, len(L), dtype=L.dtype)
        vf.append(bures_wasserstein_sq(z, LB.expand_as(Lj), z, Lj)[2].mean() / s ** 2)
    A = torch.stack([torch.ones(3, dtype=L.dtype), sig ** 2], 1)
    return torch.linalg.lstsq(A, torch.stack(vf)[:, None]).solution[0, 0].item()


ap = argparse.ArgumentParser()
ap.add_argument("--d", default="2,5,10,25,50")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--n-frechet", type=int, default=6, help="conditions per seed for the Monte Carlo Fréchet variance")
ap.add_argument("--out", default="results/figures/kernel_vs_d")
args = ap.parse_args()
ds = [int(v) for v in args.d.split(",")]
t = torch.linspace(0.05, 0.95, 10)
X = torch.stack(torch.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)

res = {d: {"ratio": {k: [] for k in KERNELS}, "share": {k: [] for k in ["tNTK", "projected"]},
           "corr": {k: [] for k in KERNELS}} for d in ds}
for d in ds:
    rows, cols = torch.tril_indices(d, d)
    E = torch.zeros(len(rows), d, d, dtype=torch.float64)
    E[torch.arange(len(rows)), rows, cols] = 1
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        x_pool, _, init = make_grids(d, seed)
        mu, L_true = ground_truth(x_pool[init].numpy(), d)
        model = GaussianTransportNet(d, *default_arch(d))
        train_model(model, x_pool[init], mu, L_true)
        with torch.no_grad():
            _, L, h, g, u = (v.double() for v in model(X))
        c = torch.where(model.diag, torch.sigmoid(u), torch.ones_like(u))
        Km, gg = d * (h @ h.T + 1), g @ g.T + 1
        Ks = {"tNTK": gg * (c @ c.T), "projected": gg * projected_gram(L, c, E)}
        K = {"tNTK": Km + Ks["tNTK"], "projected": Km + Ks["projected"],
             "tNTK_bal": balance(Km, Ks["tNTK"]), "projected_bal": balance(Km, Ks["projected"])}
        for k in ["tNTK", "projected"]:
            res[d]["share"][k] += (Ks[k].diag() / K[k].diag()).tolist()
        for k in KERNELS:
            res[d]["corr"][k].append((K[k] / torch.outer(K[k].diag(), K[k].diag()).sqrt()).numpy())
        for i in np.random.default_rng(seed).choice(len(X), args.n_frechet, replace=False):
            vf = Km[i, i].item() + gg[i, i].item() * frechet_shape(L[i], c[i], E)
            for k in KERNELS:
                res[d]["ratio"][k].append(K[k][i, i].item() / vf)
        print(f"d={d} seed={seed}: kernel diag / Fréchet variance " +
              "  ".join(f"{k} {np.mean(res[d]['ratio'][k][-args.n_frechet:]):.3f}" for k in KERNELS) +
              f" | shape share tNTK {Ks['tNTK'].diag().div(K['tNTK'].diag()).mean():.3f}"
              f" projected {Ks['projected'].diag().div(K['projected'].diag()).mean():.3f}", flush=True)

colors = {"tNTK": "C3", "projected": "C2", "tNTK_bal": "C1", "projected_bal": "C4"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
for k in KERNELS:
    r = [np.array(res[d]["ratio"][k]) for d in ds]
    a1.plot(ds, [v.mean() for v in r], color=colors[k], marker="o", label=k)
    a1.fill_between(ds, [v.min() for v in r], [v.max() for v in r], color=colors[k], alpha=0.15)
a1.axhline(1, color="gray", lw=0.8)
a1.set(xscale="log", xlabel="d", ylabel="kernel diagonal / Fréchet variance")
a1.legend(frameon=False)
for k in ["tNTK", "projected"]:
    s = [np.array(res[d]["share"][k]) for d in ds]
    a2.plot(ds, [v.mean() for v in s], color=colors[k], marker="o", label=k)
    a2.fill_between(ds, [v.min() for v in s], [v.max() for v in s], color=colors[k], alpha=0.15)
a2.axhline(0.5, color=colors["projected_bal"], ls="--", lw=1, label="balanced (on average)")
a2.set(xscale="log", xlabel="d", ylabel="shape share of the kernel diagonal", ylim=(0, 1.02))
a2.legend(frameon=False)
for ax in (a1, a2):
    ax.set_xticks(ds, [str(d) for d in ds])
    ax.minorticks_off()
fig.tight_layout()
fig.savefig(args.out + ".pdf")

C = {d: {k: np.mean(res[d]["corr"][k], 0) for k in KERNELS} for d in ds}
np.savez(args.out + "_corr.npz", **{f"{k}_d{d}": C[d][k] for d in ds for k in KERNELS})
rows = [(k, lambda d, k=k: C[d][k]) for k in KERNELS] + [
    ("projected − tNTK", lambda d: C[d]["projected"] - C[d]["tNTK"]),
    ("projected_bal − projected", lambda d: C[d]["projected_bal"] - C[d]["projected"])]
fig, axes = plt.subplots(len(rows), len(ds), figsize=(2.6 * len(ds), 2.6 * len(rows)), squeeze=False)
for j, d in enumerate(ds):
    axes[0, j].set_title(f"d = {d}")
    for i, (name, f) in enumerate(rows):
        diff = "−" in name
        im = axes[i, j].imshow(f(d), vmin=-0.4 if diff else 0, vmax=0.4 if diff else 1, cmap="RdBu_r" if diff else "viridis")
        axes[i, j].set(xticks=[], yticks=[])
        axes[i, 0].set_ylabel(name, fontsize=9)
        if j == len(ds) - 1 and i in (0, len(KERNELS)):
            fig.colorbar(im, ax=axes[i:i + (len(KERNELS) if i == 0 else 2), :], fraction=0.02,
                         label="kernel correlation" if i == 0 else "difference")
fig.savefig(args.out + "_heatmaps.pdf", bbox_inches="tight")

json.dump({d: {"ratio": res[d]["ratio"], "share": res[d]["share"]} for d in ds}, open(args.out + ".json", "w"))
print("\nd   " + "  ".join(f"{k:>22s}" for k in KERNELS) + "   shape share tNTK / projected")
for d in ds:
    print(f"{d:<3d} " + "  ".join(f"{np.mean(res[d]['ratio'][k]):.3f} ({np.min(res[d]['ratio'][k]):.2f}-{np.max(res[d]['ratio'][k]):.2f})".rjust(22)
                            for k in KERNELS) +
          f"   {np.mean(res[d]['share']['tNTK']):.3f} / {np.mean(res[d]['share']['projected']):.3f}")
