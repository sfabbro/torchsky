"""Exact, unit-free robust statistics shared by the image and sky code.

Every function here is equivariant: scaling the data scales the answer, with no
absolute floor that would switch the robustness off for data in small units.
"""

from __future__ import annotations

import torch
from torch import Tensor

#: Standard deviation of a Gaussian in units of its median absolute deviation.
MAD_TO_SIGMA = 1.482602218505602


def nan_median(x: Tensor, dim: int = -1, *, keepdim: bool = False) -> Tensor:
    """Median along *dim* over the non-NaN values, NaN where there are none.

    The two middle values are averaged when their number is even, so the median
    of ``-x`` is minus the median of ``x`` (``torch.median`` takes the lower one).
    """
    if x.device.type == "mps":
        ordered = torch.sort(x, dim=dim).values  # NaN sorts last
        count = (~torch.isnan(x)).sum(dim=dim, keepdim=True)
        lower = ordered.gather(dim, (count - 1).clamp_min(0) // 2)
        last = x.shape[dim] - 1
        upper = ordered.gather(dim, (count // 2).clamp_max(last))
    else:
        lower = torch.nanmedian(x, dim=dim, keepdim=True).values
        count = (~torch.isnan(x)).sum(dim=dim, keepdim=True)
        above = x > lower
        # More than half the values at or below the lower median: it is the median.
        split = 2 * above.sum(dim=dim, keepdim=True) == count
        upper = torch.where(above, x, float("inf")).amin(dim=dim, keepdim=True)
        upper = torch.where(split, upper, lower)
    median = lower + 0.5 * (upper - lower)
    return median if keepdim else median.squeeze(dim)


def nan_median_and_sigma(
    x: Tensor, dim: int = -1, *, keepdim: bool = False
) -> tuple[Tensor, Tensor]:
    """Median and Gaussian-equivalent MAD along *dim* over the non-NaN values."""
    median = nan_median(x, dim, keepdim=True)
    sigma = MAD_TO_SIGMA * nan_median((x - median).abs(), dim, keepdim=True)
    if keepdim:
        return median, sigma
    return median.squeeze(dim), sigma.squeeze(dim)


def huber_weights(residual: Tensor, sigma: Tensor, delta: float = 1.345) -> Tensor:
    """Huber weight ``min(1, delta*sigma/|r|)``; zero for NaN residuals.

    ``sigma = 0`` keeps only the residuals that are exactly zero.
    """
    size = residual.abs()
    threshold = delta * sigma
    outside = size > threshold
    weight = torch.where(
        outside, threshold / torch.where(outside, size, 1.0), torch.ones_like(size)
    )
    return torch.where(torch.isnan(residual), 0.0, weight)


def tukey_weights(residual: Tensor, sigma: Tensor, delta: float = 4.685) -> Tensor:
    """Tukey bisquare weight; zero for NaN residuals.

    ``sigma = 0`` keeps only the residuals that are exactly zero.
    """
    cutoff = delta * sigma
    inside = (residual.abs() < cutoff) | (residual == 0)
    scaled = residual / torch.where(cutoff > 0, cutoff, 1.0)
    return torch.where(inside, (1.0 - scaled.square()).square(), 0.0)
