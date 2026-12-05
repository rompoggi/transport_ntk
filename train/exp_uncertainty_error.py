"""E1: does each kernel's GP posterior variance predict where the model is wrong?

No active-learning loop. For each d, seed and labelled-set size, train the App. E.2 model on the
labelled conditions, then on the unlabelled pool compare, per condition,
  - the GP posterior variance under each kernel (conditioned on the labelled set, lam = 1e-3, as in
    the first step of select_batch_min_total_var), and
  - the realised test error W2²(predicted, true) (total, and its covariance part).
Reports the Spearman correlation and the overlap of the top-10% sets.

  python train/exp_uncertainty_error.py --d 5,10 --seeds 10 --labels 3,6,10
  python train/exp_uncertainty_error.py --d 25 --seeds 5 --labels 3,6 --max-pool 400
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.stats import spearmanr

from al_ddim_gaussian import GaussianTransportNet, balance, default_arch, kernel_blocks, make_grids, train_model
from experiment import bures_wasserstein_sq
from fields import ground_truth

KERNELS = ["mean", "transport", "projected", "transport_bal", "projected_bal"]
LAM = 1e-3


def posterior_var(K, lab):
    S = torch.tensor(lab)
    A = K[S][:, S] + LAM * torch.eye(len(S), dtype=K.dtype)
    return (K.diag() - torch.einsum("ij,ji->i", K[:, S], torch.linalg.solve(A, K[S, :]))).numpy()


def top_overlap(a, b, q=0.1):
    k = max(1, int(round(q * len(a))))
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


def one_run(d, seed, k, field, a, arch, max_pool):
    torch.manual_seed(seed)
    x_pool, _, init = make_grids(d, seed)
    rng = np.random.default_rng(seed + 1000 * k)
    rest = [i for i in range(len(x_pool)) if i not in init]
    lab = list(init) + [int(i) for i in rng.choice(rest, max(0, k * d - len(init)), replace=False)]
    if max_pool and len(x_pool) > max_pool:
        keep = lab + [int(i) for i in rng.choice([i for i in rest if i not in lab], max_pool - len(lab), replace=False)]
        x_pool, lab = x_pool[keep], list(range(len(lab)))
    mu_t, L_t = ground_truth(x_pool.numpy(), d, field, a)
    model = GaussianTransportNet(d, *(arch or default_arch(d)))
    train_model(model, x_pool[lab], mu_t[lab], L_t[lab])
    with torch.no_grad():
        mu, L = model(x_pool)[:2]
    err, _, err_cov = (e.numpy() for e in bures_wasserstein_sq(mu.double(), L.double(), mu_t.double(), L_t.double()))
    with torch.no_grad():
        h = model(x_pool)[2].double()
    blocks = {p: kernel_blocks(model, x_pool, projected=p) for p in (False, True)}
    Ks = {"mean": d * (h @ h.T)}
    for name, p in [("transport", False), ("projected", True)]:
        Km, Kc = blocks[p]
        Ks[name] = Km + Kc
        Ks[name + "_bal"] = balance(Km, Kc)
    un = np.setdiff1d(np.arange(len(x_pool)), lab)
    row = {"d": d, "seed": seed, "labels": len(lab)}
    for name, K in Ks.items():
        v = posterior_var(K, lab)[un]
        row[name] = {"rho": spearmanr(v, err[un]).correlation, "rho_cov": spearmanr(v, err_cov[un]).correlation,
                     "top10": top_overlap(v, err[un])}
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", default="5,10")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--labels", default="3,6,10", help="labelled-set sizes as multiples of d (3 = the App. E.2 start)")
    ap.add_argument("--field", default="e2", choices=["e2", "het"])
    ap.add_argument("--a", type=float, default=0.0)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--max-pool", type=int, default=None)
    ap.add_argument("--out", default="results/e1_uncertainty_error.json")
    args = ap.parse_args()
    arch = tuple(int(v) for v in args.arch.split("x")) if args.arch else None
    rows = json.load(open(args.out)) if os.path.exists(args.out) else []
    for d in (int(v) for v in args.d.split(",")):
        for k in (int(v) for v in args.labels.split(",")):
            for seed in range(args.seed0, args.seed0 + args.seeds):
                row = one_run(d, seed, k, args.field, args.a, arch, args.max_pool)
                row.update(field=args.field, a=args.a, arch=args.arch)
                rows.append(row)
                print(f"d={d} labels={row['labels']} seed={seed}  Spearman(var, error): " +
                      "  ".join(f"{n} {row[n]['rho']:+.2f}" for n in KERNELS), flush=True)
                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                json.dump(rows, open(args.out, "w"), indent=1)

    # summary: mean ± s.e. over seeds, and the paired projected − transport difference
    print("\nSpearman(posterior variance, test error), mean ± s.e. over seeds")
    keys = sorted({(r["d"], r["labels"], r["field"], r["a"], r["arch"]) for r in rows}, key=str)
    for key in keys:
        rs = [r for r in rows if (r["d"], r["labels"], r["field"], r["a"], r["arch"]) == key]
        m = lambda n, f="rho": np.array([r[n][f] for r in rs])
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
        dp = m("projected") - m("transport")
        print(f"d={key[0]} labels={key[1]} field={key[2]} a={key[3]} arch={key[4]} (n={len(rs)}): " +
              "  ".join(f"{n} {m(n).mean():+.2f}±{se(m(n)):.2f}" for n in KERNELS) +
              f"  | projected − transport {dp.mean():+.3f}±{se(dp):.3f}")
