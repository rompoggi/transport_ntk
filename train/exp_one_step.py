"""E4: one-step selection quality. From the same round-0 model, each kernel picks one batch; we also
draw R random batches. Every batch is added to the labelled set and the model is retrained once from
the SAME initialisation, so the only difference is which conditions were added. Reports the test
W2² after the step, the percentile of each kernel's batch among the random batches (0 = better than
all random batches), and the paired projected − transport difference.

  python train/exp_one_step.py --d 5,10 --seeds 20 --B 4 --random 10
"""
import argparse
import json
import os

import numpy as np
import torch

from al_ddim_gaussian import GaussianTransportNet, LAM, default_arch, kernel, make_grids, train_model
from experiment import bures_wasserstein_sq, select_batch_min_total_var
from fields import ground_truth


def fit_and_test(d, arch, init_seed, x, mu, L, xt, mut, Lt):
    torch.manual_seed(init_seed)                       # identical initialisation for every batch
    model = GaussianTransportNet(d, *(arch or default_arch(d)))
    train_model(model, x, mu, L)
    with torch.no_grad():
        m, l = model(xt)[:2]
    return bures_wasserstein_sq(m.double(), l.double(), mut.double(), Lt.double())[0].mean().item(), model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", default="5,10")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--random", type=int, default=10)
    ap.add_argument("--strategies", default="mean,transport,projected,transport_bal,projected_bal")
    ap.add_argument("--field", default="e2", choices=["e2", "het"])
    ap.add_argument("--a", type=float, default=0.0)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--out", default="results/e4_one_step.json")
    args = ap.parse_args()
    arch = tuple(int(v) for v in args.arch.split("x")) if args.arch else None
    strategies = args.strategies.split(",")
    rows = json.load(open(args.out)) if os.path.exists(args.out) else []
    for d in (int(v) for v in args.d.split(",")):
        for seed in range(args.seed0, args.seed0 + args.seeds):
            x_pool, x_test, init = make_grids(d, seed)
            mu_p, L_p = ground_truth(x_pool.numpy(), d, args.field, args.a)
            mu_t, L_t = ground_truth(x_test.numpy(), d, args.field, args.a)
            fit = lambda idx: fit_and_test(d, arch, 10_000 + seed, x_pool[idx], mu_p[idx], L_p[idx], x_test, mu_t, L_t)
            w0, model0 = fit(init)
            pool = list(range(len(x_pool)))
            after = {}
            for s in strategies:
                batch = select_batch_min_total_var(kernel(model0, x_pool, s), pool, list(init), args.B, LAM)
                after[s] = fit(list(init) + [int(i) for i in batch])[0]
            rng = np.random.default_rng(seed)
            rest = [i for i in pool if i not in init]
            rand = [fit(list(init) + [int(i) for i in rng.choice(rest, args.B, replace=False)])[0] for _ in range(args.random)]
            row = {"d": d, "seed": seed, "B": args.B, "w0": w0, "after": after, "random": rand,
                   "pct": {s: float(np.mean(np.array(rand) < after[s])) for s in strategies},
                   "field": args.field, "a": args.a, "arch": args.arch}
            rows.append(row)
            print(f"d={d} seed={seed} W2² before {w0:.4f} | after: " + "  ".join(f"{s} {after[s]:.4f}" for s in strategies) +
                  f" | random median {np.median(rand):.4f}", flush=True)
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            json.dump(rows, open(args.out, "w"), indent=1)

    print("\nW2² after one step (mean ± s.e.), share of random batches beating the kernel's batch")
    for key in sorted({(r["d"], r["B"], r["field"], r["a"], r["arch"]) for r in rows}, key=str):
        rs = [r for r in rows if (r["d"], r["B"], r["field"], r["a"], r["arch"]) == key]
        se = lambda v: np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
        line = f"d={key[0]} B={key[1]} field={key[2]} a={key[3]} arch={key[4]} (n={len(rs)}):"
        for s in rs[0]["after"]:
            v = [r["after"][s] for r in rs]
            line += f"  {s} {np.mean(v):.4f}±{se(v):.4f} (random better {np.mean([r['pct'][s] for r in rs]):.0%})"
        line += f"  random {np.mean([np.mean(r['random']) for r in rs]):.4f}"
        if "projected" in rs[0]["after"] and "transport" in rs[0]["after"]:
            dpt = [r["after"]["projected"] - r["after"]["transport"] for r in rs]
            line += f"  | projected − transport {np.mean(dpt):+.4f}±{se(dpt):.4f}"
        print(line)
