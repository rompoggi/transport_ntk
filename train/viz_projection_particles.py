"""V1: what the projection changes, for one 2D Gaussian and one parameter direction.

Top row: samples z = L y with the velocity the perturbation gives them, split as
  v (what the tNTK counts) = Pi v (gradient part, moves the distribution) + w (moves samples along
  the density ellipses, leaves the distribution unchanged).
Bottom row: (left) the 2-sigma ellipse after a step t under v, Pi v and w alone;
            (right) W2(mu, mu_t) / t as t -> 0 for each field, against ||v|| and ||Pi v||:
            the W2 speed of v is ||Pi v||, not ||v||, and the speed of w is 0.

  python train/viz_projection_particles.py --perturb shear --out results/figures/v1_particles.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


def lyap(Sigma, Q):
    lam, U = np.linalg.eigh(Sigma)
    return U @ ((U.T @ Q @ U) / (lam[:, None] + lam[None, :])) @ U.T


def w2(S1, S2):
    lam, U = np.linalg.eigh(S1)
    r = U @ np.diag(np.sqrt(lam)) @ U.T
    m = np.linalg.eigvalsh(r @ S2 @ r)
    return np.sqrt(max(np.trace(S1) + np.trace(S2) - 2 * np.sqrt(np.clip(m, 0, None)).sum(), 0))


def ellipse(ax, S, color, ls="-", lw=1.6, label=None):
    lam, U = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(U[1, 1], U[0, 1]))
    ax.add_patch(Ellipse((0, 0), 4 * np.sqrt(lam[1]), 4 * np.sqrt(lam[0]), angle=ang, fill=False,
                         ec=color, ls=ls, lw=lw, label=label))


ap = argparse.ArgumentParser()
ap.add_argument("--sd", default="2.0,0.6", help="standard deviations along the principal axes")
ap.add_argument("--angle", type=float, default=35.0)
ap.add_argument("--perturb", default="shear", choices=["shear", "random"])
ap.add_argument("--t", type=float, default=0.3)
ap.add_argument("--n", type=int, default=120)
ap.add_argument("--out", default="results/figures/v1_particles.pdf")
args = ap.parse_args()

s1, s2 = (float(v) for v in args.sd.split(","))
th = np.radians(args.angle)
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Sigma = R @ np.diag([s1 ** 2, s2 ** 2]) @ R.T
L = np.linalg.cholesky(Sigma)
rng = np.random.default_rng(0)
Ld = np.array([[0.0, 0.0], [1.0, 0.0]]) if args.perturb == "shear" else np.tril(rng.standard_normal((2, 2)))
A = Ld @ np.linalg.inv(L)
S = lyap(Sigma, Ld @ L.T + L @ Ld.T)
B = A - S
e_v, e_p, e_w = (Ld ** 2).sum(), np.trace(S @ Sigma @ S), ((Ld - S @ L) ** 2).sum()

y = rng.standard_normal((args.n, 2))
z = y @ L.T
fields = [(A, "#52606D", r"$v^h$ (counted by the tNTK)", e_v),
          (S, "#2F6FAE", r"$\Pi v^h$ (moves the distribution)", e_p),
          (B, "#C8612A", r"$w^h$ (moves samples, not the distribution)", e_w)]
fig = plt.figure(figsize=(13, 8.4))
lim = 2.6 * max(s1, s2)
for k, (M, col, lab, e) in enumerate(fields):
    ax = fig.add_subplot(2, 3, k + 1)
    for r in (1, 2):
        lam, U = np.linalg.eigh(Sigma)
        ax.add_patch(Ellipse((0, 0), 2 * r * np.sqrt(lam[1]), 2 * r * np.sqrt(lam[0]),
                             angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])), fill=False, ec="#B8C0C8"))
    V = z @ M.T
    ax.scatter(z[:, 0], z[:, 1], s=6, color="#9AA5B1")
    ax.quiver(z[:, 0], z[:, 1], V[:, 0], V[:, 1], color=col, angles="xy", scale_units="xy", scale=1 / args.t, width=0.004)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
    ax.set_title(f"{lab}\n" + r"$\|\cdot\|^2_{L^2(\mu)}$" + f" = {e:.3f}", color=col, fontsize=11)

ax = fig.add_subplot(2, 3, 4)
ellipse(ax, Sigma, "black", lw=2.2, label=r"$\mu$")
for M, col, lab, _ in fields:
    I = np.eye(2) + args.t * M
    ellipse(ax, I @ Sigma @ I.T, col, ls="--" if M is S else "-", label=lab.split(" (")[0])
ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title(f"2σ ellipses after a step t = {args.t}", fontsize=11)

ax = fig.add_subplot(2, 3, (5, 6))
ts = np.logspace(-3, -0.3, 30)
for (M, col, lab, e), lw, ls in zip(fields, (5, 1.8, 2), ("-", "--", "-")):
    sp = [w2(Sigma, (np.eye(2) + t * M) @ Sigma @ (np.eye(2) + t * M).T) / t for t in ts]
    ax.plot(ts, sp, color=col, lw=lw, ls=ls, alpha=0.55 if lw == 5 else 1,
            label=r"$W_2(\mu,\mu_t)/t$ under " + lab.split(" (")[0])
ax.axhline(np.sqrt(e_v), color="#52606D", ls=":", label=r"$\|v^h\|$ (tNTK speed)")
ax.axhline(np.sqrt(e_p), color="#2F6FAE", ls=":", label=r"$\|\Pi v^h\|$ (projected speed)")
ax.set(xscale="log", xlabel="step t", ylabel="speed")
ax.legend(frameon=False, fontsize=9)
ax.set_title("The W₂ speed of v is ‖Πv‖, not ‖v‖; w has speed 0", fontsize=11)
fig.tight_layout()
fig.savefig(args.out)
print(f"||v||² = {e_v:.4f}  ||Πv||² = {e_p:.4f}  ||w||² = {e_w:.4f}  (sum check {e_p + e_w:.4f});  saved {args.out}")
