"""Test W2^2 per round (mean +/- s.e. over seeds) and paired differences between strategies,
from one or more results.pt of al_2d_gaussian.py / al_ddim_gaussian.py (seeds are concatenated).

  python eval/summarize_gaussian.py results/gaussian_5d/*.pt [--ref results/gaussian_2d/both_complex_b2/results.pt] [--fig out.pdf]
  python eval/summarize_gaussian.py results/gaussian_10d/*.pt --pairs projected:transport,transport_bal:transport

Each pair A:B reports the paired difference A - B per round, at the final round, and for the
area under the curve (AUC: mean test W2^2 over rounds 1..R, experiment E5), with its t statistic.
Negative favours A.
"""
import argparse

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--ref", help="shipped results.pt to compare the shared strategies against")
ap.add_argument("--pairs", default="projected:transport")
ap.add_argument("--fig")
args = ap.parse_args()


def load(paths):
    """Concatenates seeds over files; keeps the strategies present in every file."""
    runs = [torch.load(p, weights_only=False)["results"] for p in paths]
    shared = [s for s in runs[0] if all(s in run for run in runs)]
    return {s: np.array([[r[k]["total"] for k in sorted(r)] for run in runs for r in run[s]]) for s in shared}


W = load(args.runs)
n = len(next(iter(W.values())))
se = lambda a: a.std(0, ddof=1) / np.sqrt(len(a))
print(f"{n} seeds, test W2^2 per round")
for s, w in W.items():
    print(f"{s:14s} " + "  ".join(f"{m:.4f}±{e:.4f}" for m, e in zip(w.mean(0), se(w))))
for pair in args.pairs.split(","):
    a, b = pair.split(":")
    if a not in W or b not in W:
        continue
    D = W[a] - W[b]
    auc = D[:, 1:].mean(1)
    t_auc = auc.mean() / (auc.std(ddof=1) / np.sqrt(n))
    print(f"\n{a} - {b}  per round " + "  ".join(f"{m:+.4f}±{e:.4f}" for m, e in zip(D.mean(0)[1:], se(D)[1:])))
    print(f"  final {D[:, -1].mean():+.4f}±{se(D)[-1]:.4f} ({a} better in {np.mean(D[:, -1] < 0):.0%} of seeds)"
          f" | AUC {auc.mean():+.4f}±{auc.std(ddof=1) / np.sqrt(n):.4f} (t = {t_auc:+.2f}, better in {np.mean(auc < 0):.0%})")

if args.ref:
    R = load([args.ref])
    for s in R:
        if s in W:
            print(f"max |run - ref| {s}: {np.abs(W[s] - R[s][:n]).max():.1e}")

if args.fig:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"random": "black", "mean": "C0", "transport": "C3", "projected": "C2",
              "transport_bal": "C1", "projected_bal": "C4"}
    pairs = [p.split(":") for p in args.pairs.split(",") if all(s in W for s in p.split(":"))]
    fig, axes = plt.subplots(1, 1 + len(pairs), figsize=(4.5 * (1 + len(pairs)), 3.5), squeeze=False)
    a1 = axes[0, 0]
    for s, w in W.items():
        c = colors.get(s)
        a1.plot(w.mean(0), color=c, marker="o", label=s)
        a1.fill_between(range(w.shape[1]), w.mean(0) - se(w), w.mean(0) + se(w), color=c, alpha=0.15)
    a1.set(yscale="log", xlabel="round", ylabel="test $W_2^2$")
    a1.legend(frameon=False, fontsize=8)
    for ax, (a, b) in zip(axes[0, 1:], pairs):
        D = W[a] - W[b]
        ax.axhline(0, color="gray")
        ax.errorbar(range(1, D.shape[1]), D.mean(0)[1:], se(D)[1:], color=colors.get(a), marker="o", capsize=3)
        ax.set(xlabel="round", ylabel=f"paired {a} - {b}")
    fig.tight_layout()
    fig.savefig(args.fig)
