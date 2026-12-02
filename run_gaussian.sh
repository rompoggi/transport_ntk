#!/bin/bash
# Gaussian experiments: tNTK vs projected tNTK. Run from the repository root.
set -e
export TQDM_DISABLE=1

python train/check_projection.py

python train/al_2d_gaussian.py --seeds 30
python eval/summarize_gaussian.py results/both_complex_b2/results.pt \
    --ref results/gaussian_2d/both_complex_b2/results.pt --fig results/figures/gaussian_2d_projected.pdf
python train/plot_2d_gaussian.py --results-dir results --out-dir results/figures/projected

for d in 5 10 25; do
    python train/al_ddim_gaussian.py --d $d --seeds 50
    python eval/summarize_gaussian.py results/gaussian_${d}d/*.pt --fig results/figures/gaussian_${d}d_projected.pdf
done
