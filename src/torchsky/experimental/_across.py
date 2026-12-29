"""The last solve for bands that are far blurrier than others beside them.

The sharp bands tell where the light of a blurry one is, and how much there is about. What
they tell wrong is alike over a source, and in bands of similar wavelength: it is the error
of a colour. So the sky of the blurry bands is

    ``light + own * a + shared * c + zero``,

with the light that the others tell, an error ``a`` of each cell by itself, an error ``c`` of
the log of the light that varies smoothly, and a zero of each band. All three are Gaussian,
so with the blur of every exposure the answer is one linear system.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from ..device import _to
from .record import Record, _Blur, _curve, _pitch, _times, _work_device

# The largest error of a colour, as a share of the light
SHARE = 1.0
# How far the error of a colour reaches, in widths (standard deviations) of the sharpest blur
REACH = 10.0
# How far the wavelengths of two bands may differ, as a log, until the errors of their colours
# have little in common
WALK = 3.0
# The steps of the solver, and the share of the first residual at which it stops
STEPS, CLOSE = 300, 1e-4


def _alike(wave: Tensor) -> Tensor:
    """How alike the errors of the colours of bands are, ``(B, B)``: they walk along the log of
    the wavelength, as the rest of a spectrum does."""
    x = wave.log()
    return torch.exp(-(x[:, None] - x).abs() / WALK)


def _rounds(shape: tuple[int, int], width: float, like: Tensor) -> tuple[Tensor, int]:
    """The transform of a round Gaussian of ``width`` cells whose square covers a unit of
    variance, and the margin that it needs."""
    room = min(math.ceil(4 * width), *shape)
    size = [n + 2 * room for n in shape]
    y = torch.fft.fftfreq(size[0], dtype=like.dtype, device=like.device)
    x = torch.fft.rfftfreq(size[1], dtype=like.dtype, device=like.device)
    # the root of the transform of exp(-r^2 / 2 width^2), which is one at r = 0
    power = 2 * math.pi * width**2
    turn = (math.pi * width) ** 2
    return math.sqrt(power) * torch.exp(-turn * (y[:, None] ** 2 + x**2)), room


def across(
    record: Record, light: Tensor, error: Tensor, wave: Tensor, reach: float
) -> tuple[Tensor, Tensor]:
    """The sky of the bands of a record, through the blurs of its exposures, as
    :func:`~torchsky.experimental.record.infer` wants it: the mean ``(B, Q, H, W)``, and the
    variance ``(B, H, W)`` that the solve leaves.

    Args:
        record: with the photon noise of the light in its weights.
        light: that others tell of every cell, ``(B, H, W)``, before the blur.
        error: its standard error.
        wave: ``(B,)`` wavelengths.
        reach: over which the error of a colour is alike, in arcsec.
    """
    like = record.data
    device = _work_device(like)
    kernel, data, weight, light, error, wave = (
        _to(m, device, torch.float64)
        for m in (record.kernel, record.data, record.weight, light, error, wave)
    )
    shape = int(data.shape[-2]), int(data.shape[-1])
    curve = _curve(weight, kernel)
    blur = _Blur(kernel, shape)
    shared = torch.minimum(error, SHARE * light.clamp(min=0))
    own = (error**2 - shared**2).clamp(min=1e-12 * error**2).sqrt()
    mix = torch.linalg.cholesky(_alike(wave))
    width = reach / _pitch(record.target)
    gain, room = _rounds(shape, width, data)
    size = shape[0] + 2 * room, shape[1] + 2 * room
    inner = slice(room, room + shape[0]), slice(room, room + shape[1])
    whole = kernel.sum((-1, -2))[..., None, None]
    # the zero of a band may be off by the noise of one cell, far more than that of the map
    seen = (weight[:, 0, 0] * whole[:, 0] ** 2).clamp(min=0)
    free = 1 / seen.amax((-1, -2), True).clamp(min=torch.finfo(seen.dtype).tiny).sqrt()

    def smooth(x: Tensor) -> Tensor:
        return torch.fft.irfft2(torch.fft.rfft2(x) * gain, s=size)

    def sky(x: Sequence[Tensor]) -> Tensor:
        a, c, zero = x
        colour = torch.einsum("bc,chw->bhw", mix, smooth(c)[(..., *inner)])
        return blur(own * a + shared * colour) + (whole * (free * zero)[:, None])

    def back(maps: Tensor) -> list[Tensor]:
        """The transpose of :func:`sky`."""
        r = blur.back(maps)
        colour = F.pad(torch.einsum("cb,chw->bhw", mix, shared * r), [room] * 4)
        zero = free * (whole * maps).sum((1, -2, -1))[:, None, None]
        return [own * r, smooth(colour), zero]

    def times(x: Sequence[Tensor]) -> list[Tensor]:
        return [p + q for p, q in zip(x, back(_times(curve, sky(x))), strict=True)]

    def dot(x: Sequence[Tensor], y: Sequence[Tensor]) -> Tensor:
        return torch.stack([(p * q).sum() for p, q in zip(x, y, strict=True)]).sum()

    told = blur(light)
    r = back(data - _times(weight, told))
    x, p = [torch.zeros_like(m) for m in r], r
    now = first = dot(r, r)
    for _ in range(STEPS):
        if float(now) <= CLOSE**2 * float(first):
            break
        q = times(p)
        step = now / dot(p, q)
        x = [a + step * b for a, b in zip(x, p, strict=True)]
        r = [a - step * b for a, b in zip(r, q, strict=True)]
        new = dot(r, r)
        p = [a + new / now * b for a, b in zip(r, p, strict=True)]
        now = new
    left = _left(curve, kernel, own**2, shared**2, width)
    return _to(told + sky(x), like.device, like.dtype), _to(
        left, like.device, like.dtype
    )


def _left(
    curve: Tensor, kernel: Tensor, own: Tensor, shared: Tensor, width: float
) -> Tensor:
    """The variance of the blurred sky after the solve, ``(B, H, W)``.

    In every place it is that of an endless sky whose light and weights are alike everywhere,
    a sum over frequencies. ``own`` and ``shared`` are the variances of the two errors."""
    n = kernel.shape[-1]
    n = 2 * max(n, math.ceil(4 * width) + 1)
    power = (torch.fft.fft2(kernel[:, 0], s=(n, n)).abs() ** 2).flatten(1)
    f = torch.fft.fftfreq(n, dtype=kernel.dtype, device=kernel.device)
    f2 = (f[:, None] ** 2 + f**2).flatten()
    bump = 2 * math.pi * width**2 * torch.exp(-2 * (math.pi * width) ** 2 * f2)
    # frequencies of about the same length together
    rings = 64
    ring = (f2.sqrt() / f2.max().sqrt() * rings).long().clamp(max=rings - 1)
    count = torch.bincount(ring, minlength=rings).to(kernel.dtype)

    def over(m: Tensor) -> Tensor:
        return m.new_zeros(*m.shape[:-1], rings).index_add_(-1, ring, m) / count.clamp(
            min=1
        )

    power, bump = over(power), over(bump)
    near = _Blur(kernel[:, :1] ** 2, (curve.shape[-2], curve.shape[-1]))
    size = (kernel[:, 0] ** 2).sum((-1, -2))[:, None, None]
    # what the exposures say per cell, and the errors of the light, within one blur
    some = [near(m)[:, 0].clamp(min=0) / size for m in (curve[:, 0, 0], own, shared)]
    w, own, shared = some
    out = torch.zeros_like(w)
    for g in range(rings):
        before = power[:, g, None, None] * (own + shared * bump[g])
        out = out + count[g] / n**2 * before / (1 + w * before)
    return out
