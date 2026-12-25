"""Unit-integral Gaussian convolution on a uniformly spaced ln λ grid.

Used for LOSVD broadening and published resolving-power LSFs. The kernel sums to
one and is exact for a spectrum that its grid samples well, at any width and any
shift: a kernel that is narrower than two pixels is the convolution of the Gaussian
with the function that interpolates the samples, a windowed sinc. Its lobes can be
slightly negative next to features that the grid does not resolve.
``sigma → 0`` is the identity on the sampled grid.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .redshift import C_KM_S
from .device import _as_tensor

_FWHM_OVER_SIGMA = math.sqrt(8.0 * math.log(2.0))
# The kernel reaches this many sigma. From _SAMPLED pixels on, a sampled Gaussian
# holds no more than exp(-2 pi**2) = 3e-9 above the grid's highest frequency.
_REACH = 6.0
_SAMPLED = 2.0
# Exponential-of-semicircle window of the interpolating sinc: radius (pixels), shape.
_WINDOW_RADIUS = 8.0
_WINDOW_SHAPE = 8.0


def sigma_R_kms(resolving_power: Tensor | float) -> Tensor:
    """Velocity width of a Gaussian LSF for published resolving power ``R``.

    ``σ = c / (sqrt(8 ln 2) R)`` so the FWHM is ``c / R``.
    """
    r = torch.as_tensor(resolving_power)
    return C_KM_S / (_FWHM_OVER_SIGMA * r.clamp_min(1.0e-12))


def convolve_log_lambda(
    flux: Tensor,
    dln_lambda: float | Tensor | None = None,
    sigma_kms: Tensor | float | None = None,
    *,
    sigma_px: Tensor | float | None = None,
    kernel_radius: int | None = None,
    mean_kms: Tensor | float = 0.0,
) -> Tensor:
    """Convolve ``flux`` with a unit-sum Gaussian in ln λ.

    Args:
        flux: ``(..., n)`` samples on a uniform ``ln λ`` grid.
        dln_lambda: constant grid spacing ``Δ ln λ`` (required when ``sigma_kms``
            or nonzero ``mean_kms`` is used).
        sigma_kms: Gaussian width in km/s, broadcastable to ``flux[..., 1]`` or
            per-pixel ``flux[..., n]``. Mutually exclusive with ``sigma_px``.
        sigma_px: Gaussian width in grid pixels, broadcastable to ``flux[..., 1]``
            or per-pixel ``flux[..., n]``. Mutually exclusive with ``sigma_kms``.
        kernel_radius: half-width of the discrete kernel in pixels. By default
            the kernel reaches 6 sigma beyond its mean. A smaller radius cuts it off
            and rescales it to a unit sum, which makes it narrower than asked.
        mean_kms: optional kernel mean in km/s (LOSVD streaming), broadcastable
            to ``flux[..., 1]`` or ``flux[..., n]``. A positive mean moves the
            spectrum to longer wavelengths. The adjoint of a mean-``μ``
            kernel is the mean-``-μ`` kernel.
    """
    if kernel_radius is not None and kernel_radius < 0:
        raise ValueError("kernel_radius must be non-negative")
    if (sigma_kms is None) == (sigma_px is None):
        raise ValueError("Specify exactly one of sigma_kms or sigma_px")
    flux_t = torch.as_tensor(flux)
    if flux_t.ndim < 1:
        raise ValueError("flux must have a spectral axis")

    leading = flux_t.shape[:-1]
    n_pix = int(flux_t.shape[-1])
    batch = int(flux_t.numel() // n_pix)
    flux_flat = flux_t.reshape(batch, n_pix)

    def _align(value: Tensor | float) -> Tensor:
        """Broadcast a width/mean parameter to ``(batch, 1)`` or ``(batch, n)``."""
        tensor = _as_tensor(value, device=flux_t.device, dtype=flux_t.dtype)
        if tensor.ndim == 0:
            return tensor.reshape(1, 1).expand(batch, 1)
        # A parameter shaped like the batch axes is one value per spectrum.
        if len(leading) >= 1 and tensor.ndim == len(leading):
            try:
                return torch.broadcast_to(tensor, leading).reshape(batch, 1)
            except RuntimeError:
                pass
        if tensor.shape[-1] == n_pix:
            try:
                sized = torch.broadcast_to(tensor, leading + (n_pix,))
            except RuntimeError as exc:
                raise ValueError(
                    "per-pixel parameters must broadcast to the flux batch shape"
                ) from exc
            return sized.reshape(batch, n_pix)
        if tensor.shape[-1] == 1:
            try:
                sized = torch.broadcast_to(tensor, leading + (1,))
            except RuntimeError as exc:
                raise ValueError(
                    "per-spectrum parameters must broadcast to the flux batch shape"
                ) from exc
            return sized.reshape(batch, 1)
        raise ValueError(
            "sigma and mean parameters must be scalars, (..., 1), or (..., n_pix)"
        )

    mean = _align(mean_kms)

    dln: Tensor | None = None
    if dln_lambda is not None:
        dln = _as_tensor(dln_lambda, device=flux_t.device, dtype=flux_t.dtype)
        if not bool((dln > 0).all()):
            raise ValueError("dln_lambda must be positive")
    need_dln = sigma_kms is not None or bool((mean.abs() > 0).any())
    if need_dln:
        if dln is None:
            raise ValueError(
                "dln_lambda is required when sigma_kms or nonzero mean_kms is used"
            )
        mean_px = mean / (C_KM_S * dln)
    else:
        mean_px = torch.zeros_like(mean)

    if sigma_px is not None:
        sigma_px_t = _align(sigma_px).clamp_min(0.0)
    else:
        assert sigma_kms is not None and dln is not None
        sigma_px_t = _align(sigma_kms).clamp_min(0.0) / (C_KM_S * dln)

    if kernel_radius is None:
        radius = _kernel_radius(sigma_px_t, mean_px, n_pix)
    else:
        radius = int(kernel_radius)
    offsets = torch.arange(
        -radius, radius + 1, device=flux_t.device, dtype=flux_t.dtype
    )
    per_pixel = (
        sigma_px_t.shape[1] == n_pix or mean_px.shape[1] == n_pix
    ) and n_pix > 1
    if per_pixel:
        sigma_px_grid = sigma_px_t.expand(batch, n_pix).unsqueeze(-1)
        mean_px_grid = mean_px.expand(batch, n_pix).unsqueeze(-1)
        kernel = _unit_gaussian_kernel(offsets, sigma_px_grid, mean_px_grid)
        padded = F.pad(flux_flat, (radius, radius))
        windows = padded.unfold(-1, 2 * radius + 1, 1)
        out = (windows * kernel).sum(dim=-1).reshape_as(flux_t)
        return out

    kernel = _unit_gaussian_kernel(offsets, sigma_px_t, mean_px)
    padded = F.pad(flux_flat.unsqueeze(0), (radius, radius))
    weight = kernel.unsqueeze(1)
    out = F.conv1d(padded, weight, groups=batch).reshape_as(flux_t)
    return out


def _kernel_radius(sigma_px: Tensor, mean_px: Tensor, n_pix: int) -> int:
    """Pixels that the kernels need, at most the length of the spectrum."""
    sigma, mean = sigma_px.detach(), mean_px.detach().abs()
    reach = _REACH * sigma + mean + _WINDOW_RADIUS * (sigma < _SAMPLED)
    widest = float(reach.max()) if reach.numel() else 0.0
    if not math.isfinite(widest):
        raise ValueError("sigma and mean parameters must be finite")
    return min(math.ceil(widest), n_pix)


def _unit_gaussian_kernel(offsets: Tensor, sigma_px: Tensor, mean_px: Tensor) -> Tensor:
    """``(..., 2R+1)`` weights of the pixels at ``offsets``, with unit sum.

    The kernel at velocity ``v`` weighs the pixel at ``-v``. ``σ = 0``, ``μ = 0`` is a
    discrete delta.
    """
    distance = offsets + mean_px
    transformed = torch._C._are_functorch_transforms_active()
    narrow = sigma_px < _SAMPLED
    z = distance / torch.where(narrow, _SAMPLED, sigma_px)
    kernel = torch.exp(-0.5 * z * z)
    if transformed or bool(narrow.any()):
        kernel = torch.where(narrow, _interpolated_gaussian(distance, sigma_px), kernel)
    total = kernel.sum(dim=-1, keepdim=True)
    if not transformed and not bool((total > 0.0).all()):
        raise ValueError("kernel_radius is too small to reach the mean of the kernel")
    kernel = kernel / total
    # Without a width or a shift the spectrum stays as it is, to the last bit.
    delta = (offsets == 0).to(kernel.dtype).expand_as(kernel)
    return torch.where((sigma_px == 0) & (mean_px == 0), delta, kernel)


@functools.lru_cache(maxsize=1)
def _interpolant_spectrum() -> tuple[list[float], list[float]]:
    """Frequencies (radians per pixel) and weights of the windowed sinc.

    ``sum(weights * cos(frequencies * x))`` is the sinc under its window at ``x``. The
    nodes resolve offsets to ``_REACH * _SAMPLED + _WINDOW_RADIUS`` pixels, and the
    range holds the edge that the window gives the band.
    """
    node, weight = np.polynomial.legendre.leggauss(256)
    x = 0.5 * _WINDOW_RADIUS * (node + 1.0)
    window = np.exp(_WINDOW_SHAPE * (np.sqrt(1.0 - (x / _WINDOW_RADIUS) ** 2) - 1.0))
    samples = _WINDOW_RADIUS * weight * np.sinc(x) * window
    node, weight = np.polynomial.legendre.leggauss(64)
    top = math.pi + 1.6 * _WINDOW_SHAPE / _WINDOW_RADIUS
    omega = 0.5 * top * (node + 1.0)
    transform = np.cos(omega[:, None] * x) @ samples
    return omega.tolist(), (0.5 * top * weight * transform / math.pi).tolist()


def _interpolated_gaussian(distance: Tensor, sigma: Tensor) -> Tensor:
    """The windowed sinc convolved with a Gaussian of width ``sigma``, at ``distance``."""
    omega, weight = (
        torch.tensor(a, dtype=distance.dtype, device=distance.device)
        for a in _interpolant_spectrum()
    )
    spectrum = weight * torch.exp(-0.5 * (sigma.unsqueeze(-1) * omega).square())
    value = (spectrum * torch.cos(distance.unsqueeze(-1) * omega)).sum(-1)
    return torch.where(distance.abs() < _REACH * sigma + _WINDOW_RADIUS, value, 0.0)


__all__ = [
    "C_KM_S",
    "convolve_log_lambda",
    "sigma_R_kms",
]
