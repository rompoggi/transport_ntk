"""V2: what the projection changes in condition space (x in [0, 1]^2), for one trained model.

Top row:    test error W2²(predicted, true) | GP posterior variance, tNTK | projected | projected − tNTK
Bottom row: removed share of the shape diagonal 1 − shape_proj/shape_tNTK | correlation k(x0, .) tNTK |
            projected | projected − tNTK
Variances are divided by each kernel's mean prior diagonal so the two maps are comparable.
Markers: x labelled, red squares = next batch of the tNTK, green circles = next batch of the projection,
star = x0 (default: the condition with the largest test error).

  python train/viz_condition_maps.py --d 5 --seed 0 --extra 10 --B 8
  python train/viz_condition_maps.py --d 10 --field het --a 3 --out results/figures/v2_het3_d10.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from al_ddim_gaussian import GaussianTransportNet, LAM, default_arch, kernel_blocks, make_grids, train_model
from experiment import bures_wasserstein_sq, select_batch_min_total_var
from fields import ground_truth

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--extra", type=int, default=0, help="random labelled conditions added to the 3d initial ones")
ap.add_argument("--B", type=int, default=8)
ap.add_argument("--x0", type=int, default=None, help="pool index for the correlation row (default: largest error)")
ap.add_argument("--field", default="e2", choices=["e2", "het"])
ap.add_argument("--a", type=float, default=0.0)
ap.add_argument("--arch", default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()
d = args.d
arch = tuple(int(v) for v in args.arch.split("x")) if args.arch else None

torch.manual_seed(args.seed)
x_pool, _, init = make_grids(d, args.seed)
rng = np.random.default_rng(args.seed)
lab = list(init) + [int(i) for i in rng.choice([i for i in range(len(x_pool)) if i not in init], args.extra, replace=False)]
mu_t, L_t = ground_truth(x_pool.numpy(), d, args.field, args.a)
model = GaussianTransportNet(d, *(arch or default_arch(d)))
train_model(model, x_pool[lab], mu_t[lab], L_t[lab])
with torch.no_grad():
    mu, L = model(x_pool)[:2]
err = bures_wasserstein_sq(mu.double(), L.double(), mu_t.double(), L_t.double())[0].numpy()

K, shape_diag = {}, {}
for name, p in [("tNTK", False), ("projected", True)]:
    Km, Ks = kernel_blocks(model, x_pool, projected=p)
    K[name] = Km + Ks
    shape_diag[name] = Ks.diag()


def post_var(Kk):
    S = torch.tensor(lab)
    A = Kk[S][:, S] + LAM * torch.eye(len(S), dtype=Kk.dtype)
    v = Kk.diag() - torch.einsum("ij,ji->i", Kk[:, S], torch.linalg.solve(A, Kk[S, :]))
    return (v / Kk.diag().mean()).numpy()


var = {n: post_var(Kk) for n, Kk in K.items()}
x0 = args.x0 if args.x0 is not None else int(np.argmax(np.where(np.isin(np.arange(len(err)), lab), -np.inf, err)))
corr = {n: (Kk[x0] / torch.sqrt(Kk[x0, x0] * Kk.diag())).numpy() for n, Kk in K.items()}
removed = (1 - shape_diag["projected"] / shape_diag["tNTK"]).numpy()
pool = list(range(len(x_pool)))
batch = {n: select_batch_min_total_var(Kk, pool, list(lab), args.B, LAM) for n, Kk in K.items()}

X = x_pool.numpy()
size = (300 / np.sqrt(len(X))) ** 2
panels = [(err, "test error $W_2^2$", "viridis"), (var["tNTK"], "posterior variance, tNTK", "magma"),
          (var["projected"], "posterior variance, projected", "magma"),
          (var["projected"] - var["tNTK"], "variance: projected − tNTK", "RdBu_r"),
          (removed, "removed share of the shape diagonal", "cividis"), (corr["tNTK"], r"corr $k(x_0,\cdot)$, tNTK", "magma"),
          (corr["projected"], r"corr $k(x_0,\cdot)$, projected", "magma"),
          (corr["projected"] - corr["tNTK"], "correlation: projected − tNTK", "RdBu_r")]
fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
for ax, (val, title, cmap) in zip(axes.ravel(), panels):
    kw = {}
    if cmap == "RdBu_r":
        m = np.abs(val).max()
        kw = dict(vmin=-m, vmax=m)
    sc = ax.scatter(X[:, 0], X[:, 1], c=val, s=size, marker="s", cmap=cmap, **kw)
    fig.colorbar(sc, ax=ax, fraction=0.046)
    ax.scatter(X[lab, 0], X[lab, 1], marker="x", color="white", s=30, lw=1.5)
    ax.scatter(X[lab, 0], X[lab, 1], marker="x", color="black", s=18, lw=0.8)
    ax.scatter(X[batch["tNTK"], 0], X[batch["tNTK"], 1], marker="s", facecolor="none", edgecolor="red", s=70, lw=1.5)
    ax.scatter(X[batch["projected"], 0], X[batch["projected"], 1], marker="o", facecolor="none", edgecolor="lime", s=45, lw=1.5)
    ax.scatter(*X[x0], marker="*", color="yellow", edgecolor="black", s=160)
    ax.set(title=title, xlim=(-0.04, 1.04), ylim=(-0.04, 1.04), aspect="equal", xlabel="$x_1$", ylabel="$x_2$")
fig.suptitle(f"d = {d}, field {args.field}{f' (a = {args.a:g})' if args.field == 'het' else ''}, {len(lab)} labelled, "
             f"batches of {args.B}: overlap {len(set(batch['tNTK']) & set(batch['projected']))}/{args.B}")
fig.tight_layout()
out = args.out or f"results/figures/v2_maps_d{d}_{args.field}{args.a:g}_seed{args.seed}.pdf"
fig.savefig(out)
print(f"saved {out}; removed share {removed.mean():.3f} (CV {removed.std() / removed.mean():.3f}); "
      f"batch overlap {len(set(batch['tNTK']) & set(batch['projected']))}/{args.B}")
