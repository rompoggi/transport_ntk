"""Test W2^2 per round (mean ± s.e. over seeds) and paired projected - tNTK difference,
from one or more results.pt of al_2d_gaussian.py / al_ddim_gaussian.py (seeds are concatenated).

  python eval/summarize_gaussian.py results/gaussian_5d/*.pt [--ref results/gaussian_2d/both_complex_b2/results.pt] [--fig out.pdf]
"""
import argparse

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--ref", help="shipped results.pt to compare the shared strategies against")
ap.add_argument("--fig")
args = ap.parse_args()


def load(paths):
    runs = [torch.load(p, weights_only=False)["results"] for p in paths]
    return {s: np.array([[r[k]["total"] for k in sorted(r)] for run in runs for r in run[s]]) for s in runs[0]}


W = load(args.runs)
n = len(W["transport"])
se = lambda a: a.std(0, ddof=1) / np.sqrt(len(a))
print(f"{n} seeds, test W2² per round")
for s, w in W.items():
    print(f"{s:10s} " + "  ".join(f"{m:.4f}±{e:.4f}" for m, e in zip(w.mean(0), se(w))))
D = W["projected"] - W["transport"]
print("projected − tNTK " + "  ".join(f"{m:+.4f}±{e:.4f}" for m, e in zip(D.mean(0)[1:], se(D)[1:])))
print(f"final round: projected better in {np.mean(D[:, -1] < 0):.0%} of seeds")

if args.ref:
    R = load([args.ref])
    for s in R:
        print(f"max |run − ref| {s}: {np.abs(W[s] - R[s][:n]).max():.1e}")

if args.fig:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    for s, c in [("random", "black"), ("mean", "C0"), ("transport", "C3"), ("projected", "C2")]:
        a1.plot(W[s].mean(0), color=c, marker="o", label=s)
        a1.fill_between(range(D.shape[1]), W[s].mean(0) - se(W[s]), W[s].mean(0) + se(W[s]), color=c, alpha=0.15)
    a1.set(yscale="log", xlabel="round", ylabel="test $W_2^2$")
    a1.legend(frameon=False)
    a2.axhline(0, color="gray")
    a2.errorbar(range(1, D.shape[1]), D.mean(0)[1:], se(D)[1:], color="C2", marker="o", capsize=3)
    a2.set(xlabel="round", ylabel="paired projected − tNTK")
    fig.tight_layout()
    fig.savefig(args.fig)
