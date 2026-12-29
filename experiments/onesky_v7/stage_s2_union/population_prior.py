"""A prior on (redshift, dust, spectral mix) learned from the field itself, for sources too faint to fix all three.

Each source's best fit takes the lowest chi2 anywhere on the grid, so a faint galaxy goes to whatever rare mix of
shapes and dust follows its noise. The field holds thousands of galaxies, and together they say which combinations
are common. With L_n(g) = exp(-chi2_n(g) / 2) the likelihood of source n in grid cell g = (z, tau), its shape weights
at their conditional optimum, and c_n(g) the class of that optimum (dust step x mix rounded to thirds), the prior is

    p(g | m_n) = P(z | m) P(c | z),    m the source's AB magnitude,

two histograms fitted by expectation-maximisation of the field's total likelihood, sum_n ln sum_g L_n(g) p(g | m_n),
smoothed over neighbouring redshift and magnitude bins. No spec-z enters. A source with a sharp likelihood keeps its
redshift; the others lean on their peers. (Leistedt, Mortlock & Peiris 2016, MNRAS 460, 4258, do the same for
broad-band photometric redshifts.)

The posterior also gives the probability that the redshift is right, `peak_probability`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

LN_BIN = 0.05  # redshift bins in ln(1 + z)
AB_BIN = 0.5
MIX_LEVELS = 3  # the mix of shapes, rounded to thirds


def log_z_grid(z_max: float = 2.5, step: float = 0.004) -> np.ndarray:
    """Redshifts from 0 evenly spaced in ln(1 + z)."""
    return np.expm1(np.arange(0.0, np.log1p(z_max) + 0.5 * step, step))


def cell_classes(w: torch.Tensor) -> torch.Tensor:
    """(N, Z, T) class index of each cell from its weights `w` (N, Z, T, K): dust step x rounded mix."""
    N, Z, T, K = w.shape
    share = w / w.sum(-1, keepdim=True).clamp(min=1e-30)
    base = MIX_LEVELS + 1
    code = torch.zeros((N, Z, T), dtype=torch.int64, device=w.device)
    for k in range(K):
        code = code * base + torch.round(share[..., k] * MIX_LEVELS).long()
    _, code = torch.unique(code, return_inverse=True)
    return code * T + torch.arange(T, device=w.device)


def _smoother(n: int, width: float, like: torch.Tensor) -> torch.Tensor:
    i = torch.arange(n, dtype=like.dtype, device=like.device)
    k = torch.exp(-0.5 * ((i[:, None] - i) / width) ** 2) if width > 0 else torch.eye(n, dtype=like.dtype, device=like.device)  # fmt: skip
    return k / k.sum(0)


def learn_prior(
    chi2: torch.Tensor,
    classes: torch.Tensor,
    z_grid: np.ndarray,
    ab: np.ndarray,
    *,
    smooth_z: float = 1.0,
    smooth_ab: float = 1.0,
    pseudo: float = 1.0,
    iters: int = 30,
) -> dict[str, Any]:
    """The prior and every source's posterior from `chi2` (N, Z, T) and `classes` (N, Z, T) on `z_grid` (evenly spaced
    in ln(1 + z)). Smoothing in bins; `pseudo`: counts spread evenly over the classes of a bin. Returns posterior
    (N, Z, T), p_z (AB bins, z bins), p_class (z bins, classes), ab_edges, log_evidence per iteration (the total
    over the sources, up to a constant)."""
    N, Z, T = chi2.shape
    dev, dt = chi2.device, chi2.dtype
    lz = np.log1p(np.asarray(z_grid, np.float64))
    if not np.allclose(np.diff(lz), lz[1] - lz[0], rtol=1e-6):
        raise ValueError("z_grid must be evenly spaced in ln(1 + z)")
    zb_np = np.floor((lz - lz[0]) / LN_BIN + 1e-9).astype(np.int64)
    zb = torch.as_tensor(zb_np, device=dev)
    B, C = int(zb_np.max()) + 1, int(classes.max()) + 1
    # a bin's probability is shared by its grid points: the last bin may hold fewer
    share = 1.0 / torch.bincount(zb, minlength=B).to(dt)[zb]
    ab = np.asarray(ab, np.float64)
    lo = np.floor(np.nanmin(ab[np.isfinite(ab)]) / AB_BIN) * AB_BIN
    m_np = np.floor((np.where(np.isfinite(ab), ab, ab[np.isfinite(ab)].max()) - lo) / AB_BIN).astype(np.int64)  # fmt: skip
    M = int(m_np.max()) + 1
    m = torch.as_tensor(m_np, device=dev)
    like = torch.exp(-0.5 * (chi2 - chi2.amin((1, 2), keepdim=True)))
    cell = zb[None, :, None] * C + classes
    Kz, Km = _smoother(B, smooth_z, like), _smoother(M, smooth_ab, like)
    p_z = torch.full((M, B), 1.0 / B, dtype=dt, device=dev)
    p_c = torch.full((B, C), 1.0 / C, dtype=dt, device=dev)
    post, evidence = like, []
    for it in range(iters + 1):
        post = like * (p_z[m][:, zb] * share)[:, :, None] * p_c.reshape(-1)[cell]
        norm = post.sum((1, 2), keepdim=True).clamp(min=1e-300)
        evidence.append(float(torch.log(norm).sum()))
        post = post / norm
        if it == iters:
            break
        by_z = torch.zeros((N, B), dtype=dt, device=dev).index_add_(1, zb, post.sum(2))
        n_z = torch.zeros((M, B), dtype=dt, device=dev).index_add_(0, m, by_z)
        n_c = torch.zeros(B * C, dtype=dt, device=dev).index_add_(0, cell.reshape(-1), post.reshape(-1))  # fmt: skip
        n_z = Km @ n_z @ Kz.T + pseudo / B
        n_c = Kz @ n_c.reshape(B, C) + pseudo / C
        p_z, p_c = n_z / n_z.sum(1, keepdim=True), n_c / n_c.sum(1, keepdim=True)
    return {
        "posterior": post,
        "p_z": p_z,
        "p_class": p_c,
        "ab_edges": lo + AB_BIN * np.arange(M + 1),
        "log_evidence": evidence,
    }


def redshifts(posterior: torch.Tensor, z_grid: np.ndarray, *, width: float = 0.006, window: float = 0.05) -> dict[str, np.ndarray]:  # fmt: skip
    """z: the highest point of each posterior over ln(1 + z), smoothed by `width`; peak_probability: the posterior
    within +- `window` (1 + z) of it; quantiles 16, 50, 84%."""
    p = posterior.sum(2).cpu().numpy().astype(np.float64)
    z_grid = np.asarray(z_grid, np.float64)
    lz = np.log1p(z_grid)
    step = lz[1] - lz[0]
    r = max(1, int(np.ceil(4 * width / step)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * step / width) ** 2)
    sm = np.stack([np.convolve(q, k, "same") for q in p])
    top = sm.argmax(1)
    cum = np.concatenate([np.zeros((p.shape[0], 1)), np.cumsum(p, 1)], 1)
    a = np.searchsorted(lz, lz[top] + np.log1p(-window), side="left")
    b = np.searchsorted(lz, lz[top] + np.log1p(window), side="right")
    rows = np.arange(p.shape[0])
    q = np.stack([z_grid[np.minimum((np.cumsum(p, 1) < lv).sum(1), z_grid.size - 1)] for lv in (0.16, 0.5, 0.84)], 1)  # fmt: skip
    return {"z": z_grid[top], "peak_probability": cum[rows, b] - cum[rows, a], "quantiles": q}  # fmt: skip
