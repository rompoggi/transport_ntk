# Projected tNTK (affine Gaussian case)

The tNTK quadratic form is the kinetic energy of the transport velocity $v^h$,

$$
h^\top G_\theta(x)\, h = \lVert v^h \rVert^2_{L^2(\mu)} = |\mu'_h|^2 + \lVert w \rVert^2_{L^2(\mu)} ,
$$

where $w$ is the divergence-free part of $v^h$: it moves particles without changing the
distribution (Lemma 4). App. B.3.2 proposes replacing $v^h$ by its tangent projection
$\Pi(v^h)$, which gives the squared $W_2$ metric derivative $|\mu'_h|^2$ exactly. This fork
implements it for the affine Gaussian model $T_\theta(x)(y) = b(x) + L(x)\,y$, $\nu = N(0, I)$,
where, as in the paper's code, $L$ is a lower-triangular Cholesky factor output by a network
(softplus on the diagonal), so $\Sigma = L L^\top$.

## The fix

A perturbation $(\dot b, \dot L)$ induces $v(z) = \dot b + \dot L L^{-1}(z - b)$. Its projection
onto gradient fields is

$$
\Pi v(z) = \dot b + S\,(z - b), \qquad S\,\Sigma + \Sigma\,S = \dot L L^\top + L \dot L^\top ,
$$

a Lyapunov equation with a unique symmetric solution, computed in the eigenbasis of $\Sigma$.
The removed part is $\dot L - S L = L\Omega$ with $\Omega$ skew: a rotation of the latent,
invisible to $\nu$. The mean term is unchanged. In the shape term, the direction
$\dot L_e = c_e E_e$ of each Cholesky entry is replaced by $S_e L$, where $S_e$ solves the
Lyapunov equation with $\dot L = \dot L_e$:

$$
\begin{align}
k^\mathrm{tNTK}(x, x') &= d\,(h^\top h' + 1) + (g^\top g' + 1) \sum_e c_e c'_e \\
k^\mathrm{proj}(x, x') &= d\,(h^\top h' + 1) + (g^\top g' + 1) \sum_e \langle S_e L, S'_e L' \rangle_F
\end{align}
$$

with $h, g$ the last hidden layers of the mean and Cholesky networks, and $c_e$ the softplus
derivative on the diagonal (1 off the diagonal). The tNTK shape term is the Knothe–Rosenblatt
metric (App. C) and overestimates the Fréchet variance by up to about 1.7× at $d = 50$
(App. E.1); the projected one is the Bures–Wasserstein metric, exact at every $d$.

## Changes

| file | change |
|---|---|
| `train/experiment.py` | [`projected_shape_kernel`](train/experiment.py#L334), [`compute_projected_transport_kernel`](train/experiment.py#L354), strategy `projected` in [`run_experiment`](train/experiment.py#L565) |
| `train/al_2d_gaussian.py`, `train/plot_2d_gaussian.py` | add the `projected` strategy |
| `train/configs/configs_2d_gaussian.yml` | `device: cpu` (the default is MPS when available) |
| `train/al_ddim_gaussian.py` | App. E.2 d-dimensional study (not in the original repository); kernels built in float64, since the selection's absolute nugget $\lambda = 10^{-3}$ is below float32 precision (in float32 the tNTK selection degrades from $d = 5$ and fails at $d = 25$) |
| `train/check_projection.py` | $W_2$ metric derivative and App. E.1 Fréchet-variance checks |
| `eval/summarize_gaussian.py` | $W_2^2$ per round, paired projected − tNTK difference, figure |

Everything else (ground truth, grids, training, [`select_batch_min_total_var`](train/experiment.py#L415)
with $\lambda = 10^{-3}$, evaluation) is the original code.

## Run

```bash
pip install torch numpy matplotlib pyyaml tqdm
./run_gaussian.sh
```

or step by step, from this directory:

```bash
export TQDM_DISABLE=1
python train/check_projection.py                       # exactness, App. E.1
python train/al_2d_gaussian.py --seeds 30              # 2D, Sec. 5.1
python eval/summarize_gaussian.py results/both_complex_b2/results.pt \
    --ref results/gaussian_2d/both_complex_b2/results.pt
python train/al_ddim_gaussian.py --d 5 --seeds 50      # App. E.2, d in {5, 10, 25}
python eval/summarize_gaussian.py results/gaussian_5d/*.pt --fig results/figures/gaussian_5d.pdf
```

`--ref` compares the shared strategies with the shipped run; on another platform or torch build they
agree statistically, not bitwise. `al_ddim_gaussian.py --seed0 S --seeds N` runs seeds S…S+N−1 into `results/gaussian_<d>d/results_S.pt`,
so seeds can be split across processes; `summarize_gaussian.py` concatenates them. The projected
kernel stores $N\, d^3(d+1)/2$ features: about 1.6 GB at $d = 25$, too large at $d = 50$.

## Results

Test $W_2^2$ after the final round, mean ± standard error; Δ is the paired projected − tNTK
difference (negative favours the projection).

| setting | seeds | Random | NTK | tNTK | projected tNTK | Δ | projected better |
|---|---|---|---|---|---|---|---|
| 2D | 30 | 0.156 ± 0.010 | 0.208 ± 0.015 | 0.139 ± 0.004 | 0.139 ± 0.006 | +0.001 ± 0.006 | 47% |
| $d = 5$ | 50 | 0.273 ± 0.010 | 0.249 ± 0.004 | 0.194 ± 0.003 | **0.178 ± 0.002** | −0.016 ± 0.003 | 80% |
| $d = 10$ | 50 | 0.356 ± 0.016 | 0.333 ± 0.008 | 0.186 ± 0.002 | 0.182 ± 0.002 | −0.003 ± 0.002 | 64% |
| $d = 25$ | 50 | 0.950 ± 0.017 | 1.001 ± 0.014 | 0.719 ± 0.008 | 0.714 ± 0.010 | −0.005 ± 0.010 | 60% |

The tNTK beats NTK and Random at every $d$, as in Table S6 (absolute values differ: the random
covariance field is drawn differently). The projection is exact for the Fréchet variance
(`check_projection.py`: ratio 1.00 at every $d$, against 1.0–1.7 for the tNTK), but it improves
active learning significantly only at $d = 5$.
