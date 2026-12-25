from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from ..._robust import huber_weights, nan_median_and_sigma, tukey_weights


def _reweighted_location(
    x: Tensor,
    weight_fn: Callable[..., Tensor],
    *,
    dim: int,
    delta: float,
    keepdim: bool,
) -> Tensor:
    with torch.no_grad():
        finite = torch.isfinite(x)
        usable = torch.where(finite, x, torch.nan)
        median, sigma = nan_median_and_sigma(usable, dim, keepdim=True)
        weight = weight_fn(usable - median, sigma, delta)
    total = (weight * torch.where(finite, x, 0.0)).sum(dim=dim, keepdim=keepdim)
    return total / weight.sum(dim=dim, keepdim=keepdim)


def huber_location(
    x: Tensor,
    *,
    dim: int = -1,
    delta: float = 1.345,
    keepdim: bool = False,
) -> Tensor:
    """One-step Huber robust location estimate along *dim*.

    Starts from the median with the MAD as scale, then takes one reweighted
    step.  Non-finite values are ignored, and a slice without a finite value
    gives NaN.  The estimate follows the units of *x* exactly:
    ``huber_location(a * x + b) == a * huber_location(x) + b``.
    """
    return _reweighted_location(x, huber_weights, dim=dim, delta=delta, keepdim=keepdim)


def tukey_location(
    x: Tensor,
    *,
    dim: int = -1,
    delta: float = 4.685,
    keepdim: bool = False,
) -> Tensor:
    """One-step Tukey bisquare robust location estimate along *dim*.

    Handles non-finite values and units as :func:`huber_location` does.
    """
    return _reweighted_location(x, tukey_weights, dim=dim, delta=delta, keepdim=keepdim)
