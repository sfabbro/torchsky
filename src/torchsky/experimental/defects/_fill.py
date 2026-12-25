"""The best guess for a hidden pixel from the pixels around it, with its error.

The air blurs the sky, so nothing on an image is sharper than a star. Two pixels share as
much of their light as a star shares with itself when it is shifted from one to the other.
With that and the known noise, the best linear prediction of a pixel from its neighbours
follows, and so does its error. Nothing is learned, and nothing is assumed about the camera
but the width of its stars. What that leaves out, such as stars that are not round, is
measured: the cores of good stars are predicted too, and compared with what is there.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

# Pixels that are read on each side of a hidden one. More of them add nothing.
_REACH = 4
# Index of the Moffat profile that stands for a star. Between 2.5 and 4 it does not matter.
_BETA = 3.0
# Least error of the shape of the stars, as a share of the light.
_MODEL = 0.01
# Least variance of the light around a pixel, over that of the noise of the sky.
_LEAST = 0.02
# Pixels that are predicted at once.
_MANY = 4096
# Stars that measure how far the light is from the assumed shape: how many at most, how many
# at least, and their peaks over the noise. With fewer stars, the variance that is usual on
# MegaCam images, as a share of the light squared.
_STARS, _ENOUGH, _FAINT, _BRIGHT, _USUAL = 300, 8, 20.0, 5000.0, 0.04


def star_overlap(fwhm: float, reach: int, device: torch.device) -> Tensor:
    """What a star has in common with itself at every shift up to ``reach`` pixels: its
    autocorrelation, one without a shift, ``(2 reach + 1, 2 reach + 1)``."""
    half = max(4 * reach, math.ceil(5 * fwhm))
    offset = torch.arange(-half, half + 1, device=device, dtype=torch.float32)
    away = offset[:, None] ** 2 + offset**2
    width = fwhm / (2 * math.sqrt(2 ** (1 / _BETA) - 1))
    star = (1 + away / width**2) ** -_BETA
    power = torch.fft.rfft2(star, s=(4 * half + 2,) * 2).abs() ** 2
    overlap = torch.fft.irfft2(power, s=(4 * half + 2,) * 2)
    overlap = torch.roll(overlap, (reach, reach), (0, 1))[: 2 * reach + 1]
    return overlap[:, : 2 * reach + 1] / overlap[reach, reach]


def predict(
    residual: Tensor,
    usable: Tensor,
    rows: Tensor,
    columns: Tensor,
    *,
    electrons: float,
    fwhm: float,
) -> tuple[Tensor, Tensor]:
    """Predict pixels from their neighbours, with an error that holds for good stars.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise of the sky.
        usable: ``(H, W)`` Boolean, ``True`` for the pixels to read.
        rows: ``(N,)`` rows of the pixels to predict.
        columns: ``(N,)`` their columns.
        electrons: electrons per unit of ``residual``, for the photon noise.
        fwhm: width of the stars in pixels.

    Returns:
        ``(N,)`` light without noise, and its variance.
    """
    known = {"electrons": electrons, "fwhm": fwhm}
    # The nine pixels at the core of every good star, predicted without them.
    level = torch.where(usable, residual, -torch.inf)[None, None]
    lost = F.pad((~usable).float()[None, None], (1,) * 4, value=1.0)
    whole = F.max_pool2d(lost, 3, 1) == 0
    peak = (level == F.max_pool2d(level, 9, 1, 4)) & whole
    y, x = torch.nonzero(
        (peak & (level > _FAINT) & (level < _BRIGHT))[0, 0], as_tuple=True
    )
    # The brightest tell most: the light of the others is lost in their noise.
    best = residual[y, x].argsort(descending=True)[:_STARS]
    y, x = y[best], x[best]
    misfit = _USUAL
    if len(y) >= _ENOUGH:
        core = torch.arange(-1, 2, device=y.device)
        y = (y[:, None, None] + core[:, None]).expand(-1, 3, 3).reshape(-1)
        x = (x[:, None, None] + core).expand(-1, 3, 3).reshape(-1)
        others = usable.clone()
        others[y, x] = False
        light, variance, square = _predict(residual, others, y, x, **known)
        variance = variance + 1 + light.clamp_min(0) / electrons
        off = (residual[y, x] - light) ** 2
        # Half of the pixels must be closer than 0.6745 standard deviations.
        low, high = -7.0, 3.0
        for _ in range(20):
            middle = (low + high) / 2
            ratio = float((off / (variance + 10**middle * square)).median())
            low, high = (middle, high) if ratio > 0.6745**2 else (low, middle)
        misfit = 10**high
    light, variance, square = _predict(residual, usable, rows, columns, **known)
    return light, variance + misfit * square


def _predict(
    residual: Tensor,
    usable: Tensor,
    rows: Tensor,
    columns: Tensor,
    *,
    electrons: float,
    fwhm: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """The same, with the variance that is right if every star has the assumed shape, and
    the square of the light around each pixel."""
    device = residual.device
    near = torch.arange(-_REACH, _REACH + 1, device=device)
    down, right = (q.reshape(-1) for q in torch.meshgrid(near, near, indexing="ij"))
    # Covariance of the light between neighbours, and with the pixel in their middle.
    overlap = star_overlap(fwhm, 2 * _REACH, device)
    between = overlap[
        down[:, None] - down + 2 * _REACH, right[:, None] - right + 2 * _REACH
    ]
    middle = between[len(down) // 2]
    values = F.pad(torch.where(usable, residual, 0.0)[None, None], (_REACH,) * 4)[0, 0]
    seen = F.pad(usable.to(residual.dtype)[None, None], (_REACH,) * 4)[0, 0]
    means, variances, squares = [], [], []
    for some in torch.arange(len(rows), device=device).split(_MANY):
        y = rows[some, None] + _REACH + down
        x = columns[some, None] + _REACH + right
        value, known = values[y, x], seen[y, x]
        noise = 1 + value.clamp_min(0) / electrons
        # Variance of the light here, from the pixels that share most with the hidden one.
        share = middle * known
        light = ((value**2 - noise) * share).sum(1, keepdim=True)
        light = (light / share.sum(1, keepdim=True).clamp_min(1e-3)).clamp_min(_LEAST)
        own = (noise / light + _MODEL**2) * known + (1 - known)
        joint = between * known[:, :, None] * known[:, None, :] + torch.diag_embed(own)
        factor = torch.linalg.cholesky_ex(joint).L
        weights = torch.cholesky_solve(share[:, :, None], factor)[:, :, 0]
        means.append((weights * value).sum(1))
        told = (weights * share).sum(1)
        variances.append(light[:, 0] * (1 - told).clamp_min(_MODEL**2))
        squares.append(light[:, 0])
    if not means:
        none = residual.new_zeros(0)
        return none, none, none
    return torch.cat(means), torch.cat(variances), torch.cat(squares)
