"""Faint sources beside a star whose blur changes from frame to frame.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** Pixel ``p`` of frame ``k`` holds

.. math::

    d_{kp} = \\sum_{m=1}^{M} u_{km}\\, a_{mp} + \\sum_s f_s\\, q_{s,kp} + n_{kp},

the light of the star, whose blur is in every frame another mixture of the same ``M``
unknown images, and sources ``s`` of constant light ``f_s`` with known images ``q_s``. The
sources must move against the star's light, as a planet does on a telescope whose field
turns, or change in another known way.

**Fit.** All of it is fitted at once. Taking off the star first, with images learned from the
same frames (principal components, KLIP), takes a part of each planet with it, since the
images have learned the planet too. Here a change of ``f_s`` counts only by what no change of
``u`` and ``a`` can imitate: ``(1 - U U^T) q_s (1 - V V^T)`` for the star's spaces ``U`` of
frames and ``V`` of pixels, which is Gauss-Newton on the matrices of rank ``M``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..device import _to

__all__ = ["SequenceFit", "fit_sequence"]

_ROUNDS = 50


@dataclass(frozen=True, eq=False)
class SequenceFit:
    """What :func:`fit_sequence` found.

    Args:
        flux: ``(S,)`` light of every source, in units of its image.
        error: ``(S,)`` standard deviation, from the scatter that the fit leaves, as if that
            were independent from pixel to pixel. Speckles are not: near the star the true
            error is several times larger. The fluxes at places without a source tell it.
        star: ``(K, H, W)`` light of the star. Zero where ``weight`` is.
    """

    flux: Tensor
    error: Tensor
    star: Tensor


def fit_sequence(
    frames: Tensor, sources: Tensor, rank: int, *, weight: Tensor | None = None
) -> SequenceFit:
    """Fit sources and a star whose blur changes from frame to frame, together.

    Args:
        frames: ``(K, H, W)`` exposures, with the star at the same place in each.
        sources: ``(S, K, H, W)`` what each source looks like in every frame, for a unit of
            light. List all known ones, or their light goes into the star's.
        rank: number of images whose mixtures make the star. With too few the star is not
            taken off, with too many the noise grows. Take the one for which the fluxes at
            places without a source scatter least.
        weight: ``(H, W)`` one over the standard deviation of a pixel, zero for pixels to
            leave out. Where the star's light changes much, give less.

    Raises:
        ValueError: if a source cannot be told from the star's changes.
    """
    if frames.ndim != 3 or not frames.is_floating_point():
        raise ValueError("frames must be a floating-point tensor of shape (K, H, W)")
    if sources.ndim != 4 or sources.shape[1:] != frames.shape or not len(sources):
        raise ValueError("sources must have shape (S, K, H, W)")
    if weight is None:
        weight = torch.ones_like(frames[0])
    if weight.shape != frames.shape[1:] or not bool((weight >= 0).all()):
        raise ValueError("weight must have shape (H, W) and not be negative")
    use = weight > 0
    device = torch.device("cpu") if frames.device.type == "mps" else frames.device
    w = _to(weight[use].detach(), device, torch.float64)
    data = _to(frames[:, use].detach(), device, torch.float64) * w
    images = _to(sources[:, :, use].detach(), device, torch.float64) * w
    if not 0 < rank < min(data.shape):
        raise ValueError(
            "rank must be positive and below the numbers of frames and pixels"
        )
    if not bool(torch.isfinite(data).all() & torch.isfinite(images).all()):
        raise ValueError("frames and sources must be finite where weight is not zero")

    size = images.square().sum((1, 2))
    flux = torch.zeros(len(images), dtype=torch.float64, device=device)
    for _ in range(_ROUNDS):
        star = data - torch.einsum("s,skp->kp", flux, images)
        u, v = _spaces(star, rank)
        left = _outside(star, u, v)
        seen = torch.stack([_outside(q, u, v) for q in images]).flatten(1)
        normal = seen @ seen.T
        if bool((normal.diagonal() <= 1e-10 * size).any()):
            raise ValueError("a source looks like a change of the star in every frame")
        inverse = torch.linalg.inv(normal)
        step = inverse @ (seen @ left.flatten())
        flux = flux + step
        free = data.numel() - rank * (sum(data.shape) - rank) - len(images)
        noise = (left.square().sum() / max(free, 1)).sqrt()
        error = inverse.diagonal().sqrt() * noise
        if bool((step.abs() <= 1e-3 * error).all()):
            break
    star = data - torch.einsum("s,skp->kp", flux, images)
    u, _ = _spaces(star, rank)
    light = torch.zeros_like(frames)
    light[:, use] = _to(u @ (u.T @ star) / w, frames.device, frames.dtype)
    return SequenceFit(
        _to(flux, frames.device, frames.dtype),
        _to(error, frames.device, frames.dtype),
        light,
    )


def _spaces(star: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """The ``rank`` directions of frames and of pixels that hold most of the light."""
    if star.shape[0] > star.shape[1]:
        v, u = _spaces(star.T, rank)
        return u, v
    _, u = torch.linalg.eigh(star @ star.T)
    u = u[:, -rank:]
    return u, torch.linalg.qr(star.T @ u)[0]


def _outside(image: Tensor, u: Tensor, v: Tensor) -> Tensor:
    image = image - (image @ v) @ v.T
    return image - u @ (u.T @ image)
