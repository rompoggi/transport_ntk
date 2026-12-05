"""Ground-truth conditional Gaussians for the d-dimensional studies (conditions x in [0, 1]^2).

  e2   App. E.2 field (same as al_ddim_gaussian.ground_truth).
  het  Heterogeneity field for experiment E2: the share of the tNTK shape term removed by the
       projection is the same at every x when a = 0 and varies across x when a > 0.

       Sigma(x) = s(x)^2 R(x) diag(exp(a x1 gamma)) R(x)^T,  gamma = linspace(-1, 1, d),
       R(x) = expm(pi x2 Omega) (a rotation path, Omega a fixed random skew matrix),
       s(x)^2 = exp(0.7 sin(2 pi x2) + 0.7 x1) (a scale field, so the covariance still varies at a = 0).

       a = 0: isotropic everywhere, removed share identical at every x (CV 0 at d = 10).
       a = 1.5 / 3: anisotropy grows with x1 and turns with x2 (CV 0.12 / 0.18 at d = 10;
       the e2 field has CV about 0.05 at d = 10). The mean is the App. E.2 mean; the average
       per-coordinate variance is normalised to 1, as in App. E.2.
"""
import numpy as np
import torch
from scipy.linalg import expm


def e2_mean(x, d, alpha=2.0, beta=6.0):
    return alpha * np.exp(-beta * x[:, :1]) * np.cos(2 * np.pi * np.arange(d) / d + np.pi * x[:, 1:])


def het_covariance(x, d, a):
    g = np.random.default_rng(100 + d)
    G = g.standard_normal((d, d))
    Om = G - G.T
    Om = Om / np.abs(np.linalg.eigvals(Om)).max()          # largest rotation angle pi over x2 in [0, 1]
    gam = np.linspace(-1, 1, d)

    def raw(x):
        R = np.stack([expm(np.pi * t * Om) for t in x[:, 1]])
        D = np.exp(a * x[:, :1] * gam[None])
        s2 = np.exp(0.7 * np.sin(2 * np.pi * x[:, 1]) + 0.7 * x[:, 0])[:, None, None]
        return s2 * (R * D[:, None, :]) @ np.swapaxes(R, 1, 2)

    c = np.trace(raw(np.random.default_rng(12345).uniform(0, 1, (2000, 2))), axis1=1, axis2=2).mean() / d
    S = raw(x) / c + 1e-6 * np.eye(d)
    return (S + np.swapaxes(S, 1, 2)) / 2


def ground_truth(x, d, field="e2", a=0.0):
    """Returns (mu, L) as float32 tensors, L the Cholesky factor of the covariance."""
    if field == "e2":
        from al_ddim_gaussian import ground_truth as e2
        return e2(x, d)
    if field == "het":
        S = het_covariance(x, d, a)
        return (torch.tensor(e2_mean(x, d), dtype=torch.float32),
                torch.tensor(np.linalg.cholesky(S), dtype=torch.float32))
    raise ValueError(field)
