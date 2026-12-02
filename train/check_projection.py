"""Exactness of the tangent projection (App. B.3.2) for affine Gaussian transport T(y) = b + L y.

1. Squared W2 metric derivative (finite differences) vs tNTK ||dL||² vs projected ||S L||².
2. App. E.1: leading-order Fréchet variance under L-entry jitter N(0, σ²) vs the kernel traces
   Tr G (tNTK) and Tr G~ (projected), on the App. E.2 covariance field.

  python train/check_projection.py
"""
import torch
from experiment import bures_wasserstein_sq, projected_shape_kernel
from al_ddim_gaussian import ground_truth

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)


def basis(d):
    rows, cols = torch.tril_indices(d, d)
    E = torch.zeros(len(rows), d, d)
    E[torch.arange(len(rows)), rows, cols] = 1
    return E


def sqrtm(S, inv=False):
    lam, U = torch.linalg.eigh((S + S.mT) / 2)
    lam = lam.clamp(min=1e-10) ** -0.5 if inv else lam.clamp(min=0) ** 0.5
    return U @ torch.diag_embed(lam) @ U.mT


def barycenter(Sigmas, tol=1e-10):
    B = Sigmas.mean(0)
    while True:
        r, ri = sqrtm(B), sqrtm(B, inv=True)
        T = ri @ sqrtm(r @ Sigmas @ r).mean(0) @ ri
        Bn = T @ B @ T
        if torch.linalg.norm(Bn - B) / torch.linalg.norm(B) < tol:
            return Bn
        B = Bn


print("1. squared metric derivative of a lower-triangular perturbation dL")
for d in [2, 5, 10]:
    L = torch.linalg.cholesky(torch.cov(torch.randn(d, 3 * d)) + 0.1 * torch.eye(d))
    dL = torch.tril(torch.randn(d, d))
    E = dL[None]
    t, z = 1e-5, torch.zeros(1, d)
    fd = bures_wasserstein_sq(z, L[None], z, (L + t * dL)[None])[0] / t ** 2
    proj = projected_shape_kernel(L[None], torch.ones(1, 1), E)[0, 0]
    print(f"d={d:2d}  finite diff {fd.item():.4f}  projected {proj.item():.4f}  tNTK {dL.pow(2).sum().item():.4f}")

print("\n2. kernel trace / leading-order Fréchet variance (App. E.1, Figure S1)")
for d in [1, 2, 5, 10, 25, 50]:
    E = basis(d)
    x = torch.rand(4, 2)
    _, Ls = ground_truth(x.numpy(), d)
    ratios = []
    for L in Ls.double():
        eps = torch.randn(1000, len(E))
        sig = torch.tensor([1e-3, 2e-3, 4e-3]) * (L.pow(2).sum() / d).sqrt()
        vf = []
        for s in sig:
            Lj = L + s * torch.einsum("ne,eij->nij", eps, E)
            LB = torch.linalg.cholesky(barycenter(Lj @ Lj.mT))
            z = torch.zeros(len(Lj), d)
            vf.append(bures_wasserstein_sq(z, LB.expand_as(Lj), z, Lj)[2].mean() / s ** 2)
        a = torch.linalg.lstsq(torch.stack([torch.ones(3), sig ** 2], 1), torch.stack(vf)[:, None]).solution[0, 0]
        tr_proj = projected_shape_kernel(L[None], torch.ones(1, len(E)), E)[0, 0]
        ratios.append([len(E) / a, tr_proj / a])
    r = torch.tensor(ratios)
    print(f"d={d:2d}  tNTK {r[:, 0].mean():.3f} (range {r[:, 0].min():.2f}-{r[:, 0].max():.2f})"
          f"   projected {r[:, 1].mean():.3f} (range {r[:, 1].min():.3f}-{r[:, 1].max():.3f})")
