"""The record: all that a set of exposures says about the sky, kept as a few maps.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** Value ``i`` of an exposure is the sky seen through the instrument,
with noise,

.. math::

    d_i = \\sum_q c_{qi} \\, S_q(x_i) + n_i, \\qquad S_q = K_q * s,

where ``s`` is the sky, ``K_q`` are a few kernels of the instrument's blur
(pixel included), ``x_i`` is where the value points, ``c_qi`` are known
coefficients that let the blur change over the detector, and the ``n_i`` are
independent with inverse variance ``w_i``.

**Record.** Up to a constant, the chi-square of any sky is then

.. math::

    \\chi^2(s) = \\sum_{qp} \\langle W_{qp}, S_q S_p \\rangle
        - 2 \\sum_q \\langle D_q, S_q \\rangle, \\quad
    D_q = \\sum_i w_i c_{qi} d_i \\, \\delta_{x_i}, \\quad
    W_{qp} = \\sum_i w_i c_{qi} c_{pi} \\, \\delta_{x_i}.

A telescope passes no spatial frequency above ``D / lambda``, so only the low
frequencies of the sums ``D`` and ``W`` can touch chi-square, and both fit on a
regular grid. The exposures are then no longer needed: a fit, a coadd, a
detection or a flux costs the same for ten exposures and for ten thousand. This
holds for any dither, rotation, distortion, mask, weight and undersampling. It
needs noise that is independent between values: :func:`whiten` takes out what stays
on the pixels of a detector from one exposure to the next.

**Names.** An :class:`Exposure` holds what was measured, where it points and
its :class:`Response`, the blur in the instrument's own pixels; a
:class:`Record` holds the sums of many exposures; a :class:`Sky` is an estimate.
:func:`predict` goes from sky to exposure, :func:`gather` from exposures to
record, :func:`infer` from record to sky with a prior (:class:`Positive`,
:class:`Around` or any callable), and two go from exposures and sky to better
exposures: :func:`calibrate` corrects their pointing, gain and background, and
:func:`whiten` their noise. A record answers the everyday questions itself:
:meth:`Record.coadd`, :meth:`Record.detect`, :meth:`Record.measure`,
:meth:`Record.residual`, :meth:`Record.change` and :meth:`Record.motion`. For galaxies,
``measure`` takes :class:`~torchsky.experimental.shapes.Shapes`, and
:func:`~torchsky.experimental.galaxies.fit_galaxies` finds them. Records on one target add
and subtract.

**Conventions.** Pixel centres are 0-indexed, ``x`` along columns and ``y`` along
rows. Exposures of one band share one unit of surface brightness (for example
MJy/sr), and fluxes are in that unit times arcsec^2. Values per beam become surface
brightness when they are divided by the solid angle of the beam; the noise of such an
image is alike as far as the beam reaches, so its variance needs two thirds of the
beam's area in pixels as a factor. Every array lives on the device of the exposures'
tensors and in their dtype; positions are computed in float64.

**Accuracy.** A sky is read between its cells by quintic splines. With three cells
across the blur a read is right to about 0.05%; :meth:`Record.read_error` gives the
number for any blur. A value is added to the sums with cubic weights over four by
four cells, which keeps the sums local and steady but is right to about 1% only.
Gathered about a sky (``gather(..., sky=...)``), that error acts on the difference
from this sky alone. Gather a second time, about the first sky, for sources with a
signal-to-noise ratio above about a hundred. Blurs that differ by less than 0.1%
(root sum of squares) count as one. A table is turned and scaled as the WCS says at
one point of the exposure, so distortion within it does not change the blur.

**Promotion needs**: the classical coadds, photometry and image fits as thin callers
of these functions, with the same numbers on their tests. Campaign ``sky_record`` of
``torchsky-harness`` compares the record with the pixels and with those functions on
real exposures of five telescopes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial, wraps
from typing import Any, Concatenate, NamedTuple, Self

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable

from .._instruments import passbands
from ..device import _to, _work_device
from ..map.image_plane_common import _convert_world_between_wcs
from ..map.observation import ImageObservation, Target
from ..map.operators.nested_kernel import _fast_len
from ..spectral_measure import GaussianBeam
from ..wcs.core import WCS, _sky_wcs
from . import _sums
from .render import PSFModes
from .shapes import Shapes

__all__ = [
    "Around",
    "Exposure",
    "Fluxes",
    "Motions",
    "Positive",
    "Record",
    "Response",
    "Sky",
    "calibrate",
    "gather",
    "infer",
    "predict",
    "whiten",
]

# Values placed on the grid at a time; bounds the memory of large exposures.
_CHUNK = 1 << 20
# Positions at which a processor reads splines at a time: what they need fits its cache.
_AT_ONCE = 1 << 16
# Pitch, in detector pixels, of the lattice that finds the part of an exposure on a target.
_LATTICE = 64
_Box = tuple[slice, slice]  # rows and columns
# Nodes per axis of the splines that read a sky between cells.
_NODES = 6
# A band gets wider cells as long as so many of them lie across its blur, and along the map.
_ACROSS, _ALONG = 8, 32
# Their weights at a position ``t`` past a node, times 120: one row for each power of ``t``.
_QUINTIC = (
    (1, 26, 66, 26, 1, 0),
    (-5, -50, 0, 50, 5, 0),
    (10, 20, -60, 20, 10, 0),
    (-10, 20, 0, -20, 10, 0),
    (5, -20, 30, -20, 5, 0),
    (-1, 5, -10, 10, -5, 1),
)
# Cells of margin for the filter behind them; the reach of a cell falls by 0.43 per cell.
_ROOM = 16
# Share of the largest value below which the result of a blur is only rounding.
_ROUNDING = 1e-5
# Blurs closer than this (relative, root sum of squares) count as one. A point source of
# signal-to-noise 1000 then changes by less than one unit of chi-square.
_SAME = 1e-3
# Variance of the light in the area of one blur by which the sky that two dates share may
# differ from the sky in hand, for that of a point source there: 30 times its noise. A sky
# that was fitted to both dates comes much closer. More would cost more of what the dates
# say of a change where their blurs differ.
_FREE = 1000
# A sky is settled where what is left would move no point source by more than this share of
# its error. The sky then differs from the exact one by less than 1.5% of its error.
_SETTLED = 0.03
# Widths of the blur within which the light that a wrong blur moves counts. From further away
# comes less than 0.2% of what a source of the same flux would lose at the place itself.
_REACH = 20
# Standard deviations beyond which a value pulls no harder at a pointing, and tells nothing
# about the noise that stays on a detector. Normal noise goes that far once in 16,000 values.
_CLIP = 4.0
# Rows and columns over whose mean this noise counts. What is wider may be light.
_WIDE = 33
# Pixels that two exposures must have in common to tell what noise they share. They give
# their correlation to 0.03.
_COMMON = 1000
# Errors by which a number that white noise makes zero has to differ from it.
_SURE = 3.0
# Places at which exposures are compared to learn how the light of a point scatters. They
# give its variance to 0.3%.
_PLACES = 1 << 18
# Share of the values that count as independent after the second difference both ways.
_FINE = (18 / 35) ** 2
# Step of the search for the least shared noise. It sets the speed, not the result.
_PRICE = 1e-3
# Steps in which a fit settles. That of an exposure gets ten times as many at most.
_TURNS = 40
# The least gain in cost that is worth a step: that of a tenth of a standard deviation.
_WORTH = 0.1**2 / 2
# Rounds in which its patches have to agree on it. What is left then changes in the next step.
_VOTES = 200
# Rounds in which robust weights follow a step before the values are asked.
_ROUNDS = 5
# Points along each axis of a cell that give the mean of a weight over it.
_FINER = 4
# Values of other exposures that tell whether one is wrong, the nearest ones. More of them
# hardly change a verdict.
_WITNESSES = 32
# Mean of the squared distance in the middle of 0, 1, 2, ... normal numbers from their median,
# over the variance of a difference of two of them.
_MIDDLE = 1, 1, 0.5, 0.173, 0.272, 0.206, 0.241, 0.216, 0.233, 0.22, 0.23, 0.225


# ------------------------------------------------------------------ reading and adding
def _splines(t: Tensor, order: int = 0) -> list[Tensor]:
    """Weights ``(..., _NODES)`` of the quintic B-splines around a position with fraction
    ``t``, and their derivatives up to ``order``."""
    powers = [torch.ones_like(t), t]
    while len(powers) < _NODES:
        powers.append(powers[-1] * t)
    power, rows = torch.stack(powers, -1), t.new_tensor(_QUINTIC) / 120
    out = [power @ rows]
    for _ in range(order):
        rows = rows[1:] * torch.arange(1, len(rows), device=t.device)[:, None]
        out.append(power[..., : len(rows)] @ rows)
    return out


def _spline(t: Tensor) -> Tensor:
    """The weights alone."""
    return _splines(t)[0]


def _spline_response(turns: Tensor) -> Tensor:
    """Response of the splines at the cells to frequencies in turns per cell."""
    c = torch.cos(2 * math.pi * turns)
    return (64 + 52 * c + 4 * c * c) / 120


def _filtered(maps: Tensor, gain: Callable[[Tensor], Tensor]) -> Tensor:
    """``maps`` ``(M, H, W)`` with every frequency times ``gain`` along each axis.

    The maps go on beyond the grid with the value of their border."""
    wide = F.pad(maps[None], [_ROOM] * 4, mode="replicate")[0]
    size = tuple(_fast_len(n) for n in wide.shape[-2:])
    kind = {"dtype": maps.dtype, "device": maps.device}
    y = gain(torch.fft.fftfreq(size[0], **kind))[:, None]
    x = gain(torch.fft.rfftfreq(size[1], **kind))
    out = torch.fft.irfft2(torch.fft.rfft2(wide, s=size) * (y * x), s=size)
    h, w = maps.shape[-2:]
    return out[:, _ROOM : _ROOM + h, _ROOM : _ROOM + w]


def _knots(maps: Tensor) -> Tensor:
    """Coefficients of the splines that pass through ``maps`` ``(M, H, W)``."""
    return _filtered(maps, lambda turns: 1 / _spline_response(turns))


def _cubic(t: Tensor) -> Tensor:
    """Weights ``(..., 4)`` that share a value between cells and keep every cubic exact."""
    a, b, c = t + 1, t - 1, t - 2
    return torch.stack(
        [-t * b * c / 6, a * b * c / 2, -a * t * c / 2, a * t * b / 6], -1
    )


def _softened(maps: Tensor) -> Tensor:
    """Light ``(M, H, W)`` as sums show it that no sky held.

    Splines tell what a value sees of the light, and cubic weights share it between cells.
    In the mean over all places of a cell this blurs the light a little."""

    def kept(turns: Tensor) -> Tensor:
        c = torch.cos(2 * math.pi * turns)
        both = 11200 + c * (11141 + c * (807 - c * (457 + 11 * c)))
        return both / 22680 / _spline_response(turns)

    return _filtered(maps, kept)


def _leaning(t: Tensor, low: Tensor, high: Tensor) -> Tensor:
    """Cubic weights where the values on both sides weigh enough, and weights that lean away
    from light ones elsewhere. ``low`` and ``high`` are the levels of :func:`_sides`.

    A cubic share puts negative weights into the cells beyond the two nearest ones. Beside a
    hole no other value outweighs them, nor do values that weigh much less, such as those of
    pixels close to saturation. The weight of a cell is then too small for what the values
    there ask for, and a solve that is repeated about its own result diverges. With enough
    weight on one side, the only negative part goes there and every quadratic stays exact.
    With too little on both, the two nearest cells share the value."""
    cubic = _cubic(t)
    rest = torch.nonzero((low == 0) | (high == 0))[:, 0]
    if not len(rest):
        return cubic
    t, low, high = t[rest], low[rest, None], high[rest, None]
    none, lobe = torch.zeros_like(t), t * (t - 1) / 2
    down = torch.stack([lobe, 1 - t * t, t * (t + 1) / 2, none], -1)
    up = torch.stack([none, (1 - t) * (2 - t) / 2, t * (2 - t), lobe], -1)
    line = torch.stack([none, 1 - t, t, none], -1)
    lean = torch.where(low == 2, down, torch.where(high == 2, up, line))
    return cubic.index_put((rest,), lean)


class _Taps(NamedTuple):
    """Where positions fall on a grid: their lowest node and the weights along each axis."""

    start: Tensor  # (N,) flat index
    wx: Tensor  # (N, nodes)
    wy: Tensor  # (N, nodes)
    width: int

    def parts(self) -> Iterator[_Taps]:
        """Some of the positions in turn, on a processor as many as its cache holds."""
        some = _at_once(self.start.device, len(self.start))
        ways = (m.split(some) for m in (self.start, self.wx, self.wy))
        for start, wx, wy in zip(*ways, strict=True):
            yield _Taps(start, wx, wy, self.width)

    def rows(self) -> Iterator[tuple[Tensor, Tensor]]:
        """Flat index ``(nodes, N)`` of every row of nodes in turn, and its weight."""
        side = torch.arange(self.wx.shape[1], device=self.start.device)[:, None]
        for i, weight in enumerate(self.wy.mT):
            yield self.start + side + i * self.width, weight


def _at_once(device: torch.device, count: int) -> int:
    """How many of ``count`` positions this device reads at a time."""
    return _AT_ONCE if device.type == "cpu" else max(count, 1)


def _inside(x: Tensor, y: Tensor, shape: tuple[int, int]) -> Tensor:
    """Positions with every node of a read on the grid; false for NaN."""
    m = _NODES // 2
    ok = (x >= m - 1) & (x < shape[1] - m)
    return ok & (y >= m - 1) & (y < shape[0] - m)


def _depth(x: Tensor, y: Tensor, shape: tuple[int, int]) -> Tensor:
    """How many cells positions that are :func:`_inside` lie from the border of that, but
    one at most."""
    m, ways = _NODES // 2, zip((x, y), reversed(shape), strict=True)
    near = [torch.minimum(at - (m - 1), size - m - at) for at, size in ways]
    return torch.minimum(*near).clamp(0, 1)


def _taps(
    x: Tensor,
    y: Tensor,
    width: int,
    weights: Callable[[Tensor], Tensor],
    like: Tensor,
    across: Callable[[Tensor], Tensor] | None = None,
) -> _Taps:
    """Nodes of positions inside a grid ``width`` cells wide, weighted by ``weights``, or by
    ``across`` along ``y``."""
    x0, y0 = torch.floor(x.detach()), torch.floor(y.detach())
    ways = (weights, x - x0), (across or weights, y - y0)
    wx, wy = (_to(way(t), like.device, like.dtype) for way, t in ways)
    first = wx.shape[-1] // 2 - 1
    start = (y0.long() - first) * width + x0.long() - first
    return _Taps(_to(start, like.device), wx, wy, width)


def _box(taps: _Taps) -> tuple[tuple[slice, slice], _Taps]:
    """The rows and columns of the grid that hold all nodes, and the nodes on them alone."""
    places = taps.start // taps.width, taps.start % taps.width
    first = [int(n.min()) for n in places]
    sizes = [
        int(n.max()) - a + w.shape[1]
        for n, a, w in zip(places, first, (taps.wy, taps.wx), strict=True)
    ]
    start = (places[0] - first[0]) * sizes[1] + places[1] - first[1]
    rows, columns = (slice(a, a + n) for a, n in zip(first, sizes, strict=True))
    return (rows, columns), taps._replace(start=start, width=sizes[1])


def _read(maps: Tensor, taps: _Taps) -> Tensor:
    """Weighted sums ``(M, N)`` of ``maps`` ``(M, H, W)`` over the nodes."""
    flat, out = maps.reshape(maps.shape[0], -1), []
    for part in taps.parts():
        across = part.wx.mT
        rows = [(flat[:, at] * across).sum(1) * w for at, w in part.rows()]
        out.append(sum(rows[1:], rows[0]))
    return torch.cat(out, 1)


def _read_slopes(
    maps: Tensor, count: int, x: Tensor, y: Tensor, order: int = 1
) -> list[Tensor]:
    """The splines ``maps`` ``(M, H, W)`` at ``N`` positions inside the grid, and the slopes
    of the first ``count`` of them along ``x`` and along ``y``. With ``order`` two, also
    their second derivatives: along ``x``, along both, and along ``y``.

    Every node is read once for all of these."""
    flat, width = maps.reshape(maps.shape[0], -1), int(maps.shape[2])
    some = _at_once(maps.device, len(x))
    side = torch.arange(_NODES, device=maps.device)[:, None]
    orders = [(n - k, k) for n in range(order + 1) for k in range(n + 1)]
    parts = []
    for u, v in zip(x.split(some), y.split(some), strict=True):
        low = [torch.floor(at.detach()) for at in (u, v)]
        wx, wy = (
            [_to(w.mT, maps.device, maps.dtype) for w in _splines(at - a, order)]
            for at, a in zip((u, v), low, strict=True)
        )
        x0, y0 = (a.long() - (_NODES // 2 - 1) for a in low)
        row = _to(y0 * width + x0, maps.device) + side
        out = [flat.new_zeros(count if sum(k) else len(flat), len(u)) for k in orders]
        for i in range(_NODES):
            node = flat[:, row + i * width]
            rows = [(node[: count if k else None] * w).sum(1) for k, w in enumerate(wx)]
            for n, (k, m) in enumerate(orders):
                out[n] = out[n] + rows[k][: len(out[n])] * wy[m][i]
        parts.append(out)
    return [torch.cat(m, 1) for m in zip(*parts, strict=True)]


def _sample(knots: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Values ``(M, *x.shape)`` at any positions of the maps behind ``knots``, zero off the grid."""
    fx, fy = x.reshape(-1), y.reshape(-1)
    shape = (int(knots.shape[1]), int(knots.shape[2]))
    ok = _inside(fx, fy, shape)
    out = knots.new_zeros(knots.shape[0], fx.numel())
    out[:, ok] = _read(knots, _taps(fx[ok], fy[ok], shape[1], _spline, knots))
    return out.view(len(out), *x.shape)


def _sample_slopes(knots: Tensor, x: Tensor, y: Tensor, order: int = 1) -> Tensor:
    """The same, and the slopes after them in the order of :func:`_read_slopes`:
    ``(3, M, *x.shape)``, or six maps with ``order`` two."""
    fx, fy = x.reshape(-1), y.reshape(-1)
    ok = _inside(fx, fy, (int(knots.shape[1]), int(knots.shape[2])))
    some = torch.stack(_read_slopes(knots, len(knots), fx[ok], fy[ok], order))
    out = knots.new_zeros(len(some), len(knots), fx.numel())
    out[:, :, ok] = some
    return out.view(len(out), len(knots), *x.shape)


def _add(out: Sequence[Tensor], values: Sequence[Tensor], taps: _Taps) -> None:
    """Add ``values`` to the flat grids ``out``: the transpose of :func:`_read`."""
    some = _at_once(taps.start.device, len(taps.start))
    parts = zip(taps.parts(), *(v.split(some) for v in values), strict=True)
    for part, *mine in parts:
        for row, weight in part.rows():
            for index, across in zip(row, part.wx.mT, strict=True):
                share = weight * across
                for o, v in zip(out, mine, strict=True):
                    o.index_add_(0, index, share * v)


class _Blur:
    """``delta -> K_q * delta`` for every band and mode, zero outside, and its transpose."""

    def __init__(self, kernel: Tensor, shape: tuple[int, int]) -> None:
        self.half = kernel.shape[-1] // 2
        self.shape = shape
        self.size = tuple(_fast_len(n + 2 * self.half) for n in shape)
        self.spectrum = torch.fft.rfft2(kernel, s=self.size)  # (B, Q, ...)

    def __call__(self, image: Tensor) -> Tensor:
        """``(B, H, W)`` to ``(B, Q, H, W)``."""
        k, (h, w) = self.half, self.shape
        product = torch.fft.rfft2(image, s=self.size)[:, None] * self.spectrum
        return torch.fft.irfft2(product, s=self.size)[..., k : k + h, k : k + w]

    def back(self, maps: Tensor) -> Tensor:
        """``(B, Q, H, W)`` to ``(B, H, W)``."""
        k, (h, w) = self.half, self.shape
        product = torch.fft.rfft2(F.pad(maps, (k, k, k, k)), s=self.size)
        product = (product * self.spectrum.conj()).sum(1)
        return torch.fft.irfft2(product, s=self.size)[..., :h, :w]


def _tiny(like: Tensor) -> float:
    """The least number that is safe to divide by, whatever the unit of the data."""
    return torch.finfo(like.dtype).tiny


def _times(weight: Tensor, maps: Tensor) -> Tensor:
    """``sum_p W_qp S_p`` in every cell."""
    return torch.einsum("bqpyx,bpyx->bqyx", weight, maps)


class _Spectral(torch.autograd.Function):
    """``U f(v) U^T`` of symmetric matrices ``U v U^T`` ``(N, P, P)``, where ``f`` also gives
    its slope.

    The gradient holds the divided differences of ``f``. Autograd of ``eigh`` divides by
    the gaps between eigenvalues, and these are zero in a cell without data."""

    @staticmethod
    def forward(ctx, matrix, change):  # type: ignore[override]
        # a GPU asks for a megabyte of room for each matrix, however small it is
        parts = [torch.linalg.eigh(some) for some in matrix.split(_CHUNK >> 10)]
        values, vectors = (torch.cat(m) for m in zip(*parts, strict=True))
        new, slope = change(values)
        ctx.save_for_backward(values, vectors, new, slope)
        return (vectors * new[..., None, :]) @ vectors.mT

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        values, vectors, new, slope = ctx.saved_tensors
        rows = (values[..., None], new[..., None], slope[..., None])
        (a, f, df), (b, g, dg) = rows, (m.mT for m in rows)
        small = math.sqrt(torch.finfo(values.dtype).eps)
        close = (a - b).abs() <= small * torch.maximum(a.abs(), b.abs())
        ratio = (f - g) / (a - b).masked_fill(close, 1.0)
        ratio = torch.where(close, (df + dg) / 2, ratio)
        inner = vectors.mT @ (grad + grad.mT) @ vectors / 2
        return vectors @ (ratio * inner) @ vectors.mT, None


def _positive(weight: Tensor) -> Tensor:
    """The nearest weight that is never negative, in every cell.

    Reading with more than two nodes gives small negative lobes. They win in a cell between
    two wide pixels, and at the edge of a hole. All other cells stay as they are: a Cholesky
    factor finds them much faster than eigenvalues do.

    In float64: the parts of a weight can differ so much that their squares vanish in
    float32, and then the eigenvalues are not numbers."""
    q = int(weight.shape[1])
    if q == 1:
        return weight.clamp(min=0)
    device, cells, parts = _work_device(weight), weight.permute(0, 3, 4, 1, 2), []
    for some in cells.split(_CHUNK // cells[0, 0].numel() + 1, 1):  # rows of the map
        some = _to(some, device, torch.float64)
        held = some.detach()
        trace = held.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
        rounding = (
            q * torch.finfo(weight.dtype).eps * trace.expand(*trace.shape[:-1], q)
        )
        found = torch.linalg.cholesky_ex(held + torch.diag_embed(rounding))
        wrong = (found.info > 0) & (held != 0).flatten(-2).any(-1)
        if bool(wrong.any()):
            fixed = _Spectral.apply(
                some[wrong], lambda v: (v.clamp(min=0), (v >= 0).to(v))
            )
            some = some.index_put((wrong,), fixed)
        parts.append(_to(some, weight.device, weight.dtype))
    return torch.cat(parts, 1).permute(0, 3, 4, 1, 2)


def _curve(weight: Tensor, kernel: Tensor) -> Tensor:
    """A weight that is never negative and says as much about a point source as ``weight``.

    Without its negative cells alone, a weight says too much: up to a quarter where a pixel
    is three cells wide."""
    curve = _positive(weight)
    much, more = (_curvature(w[:, :1, :1], kernel[:, :1]) for w in (weight, curve))
    return curve * (much / more.clamp(min=_tiny(more))).clamp(0, 1)[:, None, None]


def _curvature(weight: Tensor, kernel: Tensor) -> Tensor:
    """Information on the flux of a point source at every cell, ``(B, H, W)``.

    In float64: a transform rounds every cell by a part of the largest one. In float32 that
    would be too much in cells that weigh a millionth of others, and where there are no data
    a sky in hand that is very unsure of a star would take it for information."""
    device, shape = _work_device(weight), (int(weight.shape[-2]), int(weight.shape[-1]))
    k = _to(kernel, device, torch.float64)
    total = k.new_zeros(())
    # one pair of modes at a time, because the maps are large
    for q in range(k.shape[1]):
        for p in range(q + 1):
            pair = (1 if p == q else 2) * k[:, q, None] * k[:, p, None]
            w = _to(weight[:, q, p, None], device, torch.float64)
            total = total + _Blur(pair, shape).back(w)
    return _to(total, weight.device, weight.dtype)


class _Solved(torch.autograd.Function):
    """``solve(r)`` for a symmetric system, whose gradient is the same solve."""

    @staticmethod
    def forward(ctx, r, solve):  # type: ignore[override]
        ctx.solve = solve
        return solve(r)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):  # type: ignore[override]
        # the solve ends at a size of what is left, and a gradient has a unit of its own
        unit = gradient.abs().amax((-1, -2), keepdim=True) / 1000
        unit = unit.clamp(min=_tiny(gradient))
        return ctx.solve(gradient / unit) * unit, None


class _System:
    """The linear system ``own * x + scale * blur.back(curve @ blur(scale * x)) = r`` for maps
    ``(B, H, W)``, where ``blur`` and ``curve`` are those of a record.

    ``scale`` is taken from the diagonal: ``x`` and ``r`` are in units of the noise of a point
    source in each place, so that one bright star does not set the pace for the map. ``share``
    is the part of the diagonal that comes from the data.
    """

    def __init__(
        self, kernel: Tensor, curve: Tensor, own: Tensor, scale: Tensor, share: Tensor
    ) -> None:
        self.shape = (int(curve.shape[-2]), int(curve.shape[-1]))
        self.blur = _Blur(kernel, self.shape)
        self.maps = kernel, curve, own, scale, share

    def times(self, x: Tensor) -> Tensor:
        _, curve, own, scale, _ = self.maps
        return own * x + scale * self.blur.back(_times(curve, self.blur(scale * x)))

    def solve(self, r: Tensor, most: int) -> Tensor:
        """``x`` after ``most`` steps, or as soon as nothing that is left in a cell would move
        a point source there by more than ``_SETTLED`` of its error."""
        x = self._solve(r, most)
        if r.requires_grad:
            again = partial(self._solve, most=most)
            x = x + _Solved.apply(r - self.times(x), again)
        return x

    @torch.no_grad()
    def _solve(self, r: Tensor, most: int) -> Tensor:
        """The steps are made in single precision, and what is left is then taken in that of
        the maps."""
        kernel, curve, own, scale, share = self.maps
        unit = scale.amax((-1, -2), keepdim=True).clamp(min=_tiny(scale))
        maps = kernel, curve * unit[:, None, None] ** 2, own, scale / unit, share
        rough = _System(*(m.to(torch.float32) for m in maps))
        x, left = torch.zeros_like(r), r
        while most > 0 and float(left.abs().max()) > _SETTLED:
            step, taken = rough._descend(left.to(torch.float32), most)
            x, most = x + step, most - taken
            left = r - self.times(x)
        return x

    def _descend(self, r: Tensor, most: int) -> tuple[Tensor, int]:
        """Conjugate gradients from zero, and how many steps they took."""
        near = self._near()
        x, p = torch.zeros_like(r), near(r)
        size = (r * p).sum((-1, -2), keepdim=True)
        for taken in range(1, most + 1):
            q = self.times(p)
            a = size / (p * q).sum((-1, -2), keepdim=True).clamp(min=_tiny(r))
            x, r = x + a * p, r - a * q
            if float(r.abs().max()) <= _SETTLED:
                break
            z = near(r)
            new = (r * z).sum((-1, -2), keepdim=True)
            p, size = z + new / size.clamp(min=_tiny(r)) * p, new
        return x, taken

    def _near(self) -> Callable[[Tensor], Tensor]:
        """An easy inverse that is close to that of the system, for fewer steps.

        Light that is spread over many blurs weighs far more than that of one cell. A Fourier
        filter allows for this. It acts as far as the data tell such light at a place, and
        leaves cells without data alone."""
        kernel, _, own, _, share = self.maps
        power = self.blur.spectrum[:, 0].abs() ** 2
        power = power / (kernel[:, 0] ** 2).sum((-1, -2), keepdim=True)
        wide = share * power[:, :1, :1]
        part = (wide / (own + wide)).sqrt()
        by, size, (h, w) = power / (1 + power), self.blur.size, self.shape

        def near(r: Tensor) -> Tensor:
            smooth = torch.fft.rfft2(part * r, s=size) * by
            return r - part * torch.fft.irfft2(smooth, s=size)[..., :h, :w]

        return near


def _shared_sky(weight: Tensor, kernel: Tensor) -> Callable[[Tensor], Tensor]:
    """From sums ``(B, Q, H, W)`` with this weight to the sky ``K_q * delta`` that explains
    them best, if its light in the area of one blur may be anything up to about 30 times the
    noise of a point source."""
    curve = _curve(weight, kernel)
    sharp = _curvature(curve, kernel)
    on = sharp > 1e-6 * sharp.detach().amax((-1, -2), keepdim=True)
    # in units of the noise of a point source in each place
    scale = torch.where(on, 1 / sharp.where(on, 1).sqrt(), 0)
    own = (kernel[:, 0] ** 2).sum((-1, -2), keepdim=True).reciprocal() / _FREE
    system = _System(kernel, curve, own, scale, on)

    def best(data: Tensor) -> Tensor:
        return system.blur(scale * system.solve(scale * system.blur.back(data), 300))

    return best


def _misplaced(light: Tensor, kernel: Tensor) -> Tensor:
    """The square of the light ``(B, H, W)`` that a wrong blur ``(B, K, K)`` may bring to
    every cell, for that which it takes from a point source of the same flux there.

    A blur that is wrong moves light from one place to another, and an even sky looks the
    same through any blur. So what counts is how much the light differs between the cell
    and every other, squared. It falls with the cube of their distance, like the light in
    the wings of diffraction. This law has no scale of its own. Exposures of JWST, Hubble,
    Euclid, MegaCam and WISE that saw a place on two dates follow it, on bright sources
    and beside them."""
    device, shape = _work_device(light), (int(light.shape[-2]), int(light.shape[-1]))
    out = []
    for one, k in zip(light, kernel, strict=True):
        one, k = (_to(m, device, torch.float64) for m in (one, k))
        half = max(k.shape[-1] // 2, math.ceil(_REACH * float((k**2).sum()) ** -0.5))
        x = torch.arange(-half, half + 1, dtype=k.dtype, device=device)
        window = (x[:, None] ** 2 + x**2).clamp(min=1) ** -1.5
        window[half, half] = 0  # the cell itself
        k = _grow(k[None], 2 * half + 1)[0]
        point = (window * (k[half, half] - k) ** 2).sum()
        one = one - one.median()
        maps = torch.stack([torch.ones_like(one), one, one**2])[:, None]
        whole, mean, square = _Blur(window[None], shape).back(maps)
        differ = square - 2 * one * mean + one**2 * whole
        out.append(differ.clamp(min=0) / point)
    return _to(torch.stack(out), light.device, light.dtype)


def _left_of_a_change(
    change: Tensor,
    kernel: Tensor,
    pull: Callable[[Tensor], Tensor],
    push: Callable[[Tensor], Tensor],
    shared: Callable[[Tensor], Tensor],
) -> tuple[Tensor, Tensor]:
    """The shares ``(B, H, W)`` of the flux of a point source and of the variance of the
    noise that are left in a change, if the sky that two dates have in common is free.

    Where the blurs of the dates differ, or the pixels are wide, a free sky explains a part
    of what one date alone shows, noise included. Point sources on a lattice tell how much.

    Args:
        change: the weight of the change if the common sky were known.
        kernel: the blurs of all.
        pull: what a sky that both dates share adds to the sums of the change.
        push: what it adds to the sums of both dates together.
        shared: the sky that explains such sums best, from :func:`_shared_sky`.
    """
    shape = (int(change.shape[-2]), int(change.shape[-1]))
    info = _curvature(change, kernel)
    step = max(8, kernel.shape[-1] // 2)
    rows, columns = (
        torch.arange((n - 1) % step // 2, n, step, device=change.device) for n in shape
    )
    there = info[:, rows[:, None], columns]
    seen = there > 1e-6 * info.amax((-1, -2), keepdim=True)
    # ten times the noise of each, with signs that cancel in the wings
    flux = torch.where(seen, 10 / there.where(seen, 1).sqrt(), 0)
    flux = flux * (1 - 2 * ((rows[:, None] + columns) // step % 2))
    sources, blur = torch.zeros_like(info), _Blur(kernel, shape)
    sources[:, rows[:, None], columns] = flux
    taken = shared(pull(blur(sources)))
    again = shared(push(taken))
    lost, twice = (
        blur.back(pull(m))[:, rows[:, None], columns] * flux / 100
        for m in (taken, again)
    )
    up, across = (
        _lines(n, p, info) for n, p in zip(shape, (rows, columns), strict=True)
    )
    whole = up @ seen.to(info.dtype) @ across.mT
    lost, twice = (
        torch.where(whole > 0, up @ m @ across.mT / whole.where(whole > 0, 1), 0)
        for m in (lost, twice)
    )
    light = 1 - lost.clamp(0, 1)
    return light, torch.minimum((1 - 2 * lost + twice).maximum(light**2), light)


def _lines(n: int, places: Tensor, like: Tensor) -> Tensor:
    """The shares ``(n, P)`` that ``n`` cells in a row take of values at ``P`` of them: on
    straight lines in between, and of the last one beyond."""
    each = torch.eye(len(places), dtype=like.dtype, device=like.device)
    if len(places) == 1:
        return each.expand(n, 1)
    cells = torch.arange(n, device=like.device)
    i = torch.searchsorted(places, cells, right=True).clamp(1, len(places) - 1)
    t = (cells - places[i - 1]) / (places[i] - places[i - 1])
    return torch.lerp(each[i - 1], each[i], t.clamp(0, 1).to(like.dtype)[:, None])


# ------------------------------------------------------------------ coordinates
def _pitch(target: Target) -> float:
    """Side of a cell of the target, in arcsec."""
    return math.sqrt(target.wcs.pixel_area()) * 3600.0


def _doubled(target: Target, times: int) -> Target:
    """The same place in cells that hold ``times`` by ``times`` of those of ``target``."""
    header, shape = dict(target.header), [-(-n // times) for n in target.shape]
    turned = [k for k in header if k.startswith("CD") and k[2:3].isdigit()]
    for card in turned or ("CDELT1", "CDELT2"):
        header[card] = header.get(card, 1.0) * times
    for card in ("CRPIX1", "CRPIX2"):
        header[card] = (header.get(card, 0.0) - 0.5) / times + 0.5
    # a distortion (SIP) is a polynomial in cells, which gives cells
    for card in header:
        if term := re.fullmatch(r"[AB]P?_(\d)_(\d)", card):
            header[card] *= float(times) ** (int(term[1]) + int(term[2]) - 1)
    return Target(header, (shape[0], shape[1]))


def _doublings(wide: Target, target: Target) -> int:
    """How often the cells of ``target`` double to give those of ``wide``."""
    return round(math.log2(_pitch(wide) / _pitch(target)))


def _finer(maps: Tensor, times: int, box: _Box, smooth: bool = False) -> Tensor:
    """What maps ``(M, H, W)`` have on cells ``times`` narrower, in a box of these: on
    straight lines between their cells, or on the splines of a map that a blur has made
    ``smooth``."""
    if times == 1:
        return maps[..., box[0], box[1]]
    if smooth:
        maps = _knots(maps)
    for axis, side in zip((-2, -1), box, strict=True):
        cells = torch.arange(side.start, side.stop, device=maps.device)
        place = _to(cells + 0.5, None, maps.dtype) / times - 0.5
        first = torch.floor(place)
        t = place - first
        share = _spline(t) if smooth else torch.stack([1 - t, t], -1)
        shape = [1] * maps.ndim
        shape[axis] = -1
        node = first.long() + 1 - share.shape[1] // 2
        last, total = maps.shape[axis] - 1, maps.new_zeros(())
        for j in range(share.shape[1]):
            near = maps.index_select(axis, (node + j).clamp(0, last))
            total = total + share[:, j].view(shape) * near
        maps = total
    return maps


def _as_wcs(wcs: Any) -> Any:
    return WCS(dict(wcs)) if isinstance(wcs, Mapping) else wcs


def _place(wcs: Any, frame: WCS, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Positions on the target (its WCS is ``frame``) of detector pixels ``(x, y)``."""
    lon, lat = _sky_wcs(wcs).pixel_to_world(x.double(), y.double())
    if isinstance(wcs, WCS):
        lon, lat = _convert_world_between_wcs(lon, lat, wcs, frame)
    px, py = frame.world_to_pixel(lon, lat)
    return px, py


def _window(
    wcs: Any, frame: WCS, image: tuple[int, int], shape: tuple[int, int], device: Any
) -> tuple[slice, slice]:
    """Rows and columns of a detector that can reach the target.

    Every block of a coarse lattice is kept if its corners, widened by a quarter of its
    size, touch the target; a block with a corner off the projection is kept too."""

    def lattice(n: int) -> Tensor:
        steps = torch.arange(0, max(n - 1, 1), _LATTICE, device=device)
        return torch.cat([steps, torch.tensor([n - 1], device=device)])

    if max(image) <= 2 * _LATTICE:
        return slice(0, image[0]), slice(0, image[1])
    rows, columns = lattice(image[0]), lattice(image[1])
    v, u = torch.meshgrid(rows, columns, indexing="ij")
    keep = torch.ones(rows.numel() - 1, columns.numel() - 1, dtype=torch.bool)
    for p, n in zip(_place(wcs, frame, u, v), reversed(shape), strict=True):
        corners = torch.stack([p[:-1, :-1], p[1:, :-1], p[:-1, 1:], p[1:, 1:]])
        low, high = corners.amin(0), corners.amax(0)
        room = (high - low) / 4
        keep &= ~((high + room < 0) | (low - room > n - 1)).cpu()
    if not bool(keep.any()):
        return slice(0, 0), slice(0, 0)
    spans = []
    for axis, edges in ((1, rows), (0, columns)):
        hit = torch.nonzero(keep.any(axis))[:, 0]
        spans.append(slice(int(edges[hit[0]]), int(edges[hit[-1] + 1]) + 1))
    return spans[0], spans[1]


# ------------------------------------------------------------------ nouns
@dataclass(frozen=True, eq=False)
class Response:
    """The blur of an instrument, pixel included, in its own pixels.

    A point source at ``x0`` gives the value at ``x`` the share ``sum_q c_q(x) T_q(x - x0)``
    of its light.

    Args:
        psf: the tables ``T_q``. Mode 0 is the blur itself, and all are scaled so that it
            sums to one; the others change its shape. A
            :class:`~torchsky.spectral_measure.GaussianBeam` is the beam that the header of
            a radio image gives. A tensor ``(Q, K, K)`` with ``K`` odd is taken as it is,
            already on the cells of the target, for any other beam that is known on the sky,
            such as one of an interferometer, which can sum to nothing.
        weights: the coefficients ``c_q``: ``None`` for one mode; ``(Q,)`` numbers that
            hold over the whole exposure; or a callable from detector pixel positions
            ``(x, y)`` to ``(..., Q)``, for a blur that changes over the detector.
        at: detector pixel ``(x, y)`` where the WCS says how the pixels are turned, flipped
            and scaled on the sky. ``None`` takes the middle of the exposure.
        error: the share of the flux of a point source that comes out wrong because the
            tables are not exact, such as 0.01 for 1%. The errors of fluxes and of changes
            count it once the light is known: in a record that was gathered about a sky.
    """

    psf: PSFModes | GaussianBeam | Tensor
    weights: Tensor | Callable[[Tensor, Tensor], Tensor] | None = None
    at: tuple[float, float] | None = None
    error: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.psf, GaussianBeam):
            if not self.psf.is_scalar:
                raise ValueError("an exposure has one beam: select its channel")
        else:
            k = self.psf.modes if isinstance(self.psf, PSFModes) else self.psf
            if not isinstance(k, Tensor) or not k.is_floating_point():
                raise TypeError(
                    "psf must be a PSFModes, a GaussianBeam or a floating-point tensor"
                )
            if k.ndim != 3 or k.shape[1] != k.shape[2] or k.shape[1] % 2 == 0:
                raise ValueError("psf must have shape (Q, K, K) with K odd")
            if k.shape[0] == 0 or not bool(torch.isfinite(k).all()):
                raise ValueError("psf must be nonempty and finite")
            rounding = torch.finfo(k.dtype).eps * k[0].numel()
            if isinstance(self.psf, PSFModes) and not bool(
                k[0].sum() > rounding * k[0].abs().max()
            ):
                raise ValueError(
                    "the tables cannot be scaled to a blur that sums to one, since theirs "
                    "sums to nothing: give the beam of an interferometer as a tensor on the "
                    "cells of the target"
                )
        if self.weights is None and self._count > 1:
            raise ValueError("a psf of several modes needs weights")
        if isinstance(self.weights, Tensor) and self.weights.shape != (self._count,):
            raise ValueError("weights must be one number per mode, or a callable")
        if not 0 <= self.error < math.inf:
            raise ValueError("the error of a blur must be finite and not negative")

    @property
    def _count(self) -> int:
        """The number of tables."""
        if isinstance(self.psf, GaussianBeam):
            return 1
        return len(self.psf.modes if isinstance(self.psf, PSFModes) else self.psf)

    def _coefficients(self, x: Tensor, y: Tensor) -> Tensor:
        """The coefficients ``(..., Q)`` of the tables at detector pixels ``(x, y)``."""
        shape = (*x.shape, self._count)
        if self.weights is None:
            return torch.ones(shape, dtype=x.dtype, device=x.device)
        if isinstance(self.weights, Tensor):
            return _to(self.weights, x.device, x.dtype).expand(shape)
        c = _to(self.weights(x, y), x.device, x.dtype)
        if c.shape != shape:
            raise ValueError(f"weights must return shape (..., {shape[-1]})")
        return c


def _steps(
    exposure: Exposure, place: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]
) -> Tensor:
    """What one detector pixel along its rows and columns adds to ``place``, ``(2, 2)``."""
    like, at = exposure.data, exposure.response.at
    if at is None:
        at = (like.shape[1] - 1) / 2, (like.shape[0] - 1) / 2
    kind = {"dtype": torch.float64, "device": _work_device(like)}
    x, y = (torch.tensor([c - 0.5, c + 0.5, c, c], **kind) for c in at)
    steps = [torch.stack([p[1] - p[0], p[3] - p[2]]) for p in place(x, y[[2, 3, 0, 1]])]
    out = torch.stack(steps).detach()
    if not bool(torch.isfinite(out).all()) or float(out.det().abs()) == 0.0:
        raise ValueError(
            "the middle of an exposure is not on the projection of the target, or its WCS "
            "is not valid"
        )
    return out


def _cells(exposure: Exposure, target: Target) -> Tensor:
    """Steps on the target, in cells, of one detector pixel along its rows and columns, ``(2, 2)``."""
    return _steps(exposure, partial(_place, _as_wcs(exposure.wcs), target.wcs))


def _degrees(exposure: Exposure) -> Tensor:
    """The same steps in degrees on the sky, to the east and to the north."""

    def place(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        lon, lat = _sky_wcs(exposure.wcs).pixel_to_world(x, y)
        east = torch.remainder(lon - lon[0] + 180, 360) - 180
        return east * lat.mean().deg2rad().cos(), lat

    return _steps(exposure, place)


def _pixels(
    exposure: Exposure, target: Target, x: Tensor, y: Tensor
) -> tuple[Tensor, Tensor]:
    """The columns and rows of an exposure at places on the target, to a hundredth, by steps
    along a plane. Only the way from the detector to the sky has to be known."""
    wcs, back = _as_wcs(exposure.wcs), torch.linalg.inv(_cells(exposure, target))
    x, y, back = x.double(), y.double(), _to(back, x.device)
    height, width = exposure.data.shape
    u, v = (torch.full_like(x, (n - 1) / 2) for n in (width, height))
    for _ in range(_TURNS):
        before = u, v
        px, py = _place(wcs, target.wcs, u, v)
        du, dv = back @ torch.stack([x - px, y - py])
        # places far off the detector do not count, and its WCS may not hold there
        u, v = (u + du).clamp(-9, width + 8), (v + dv).clamp(-9, height + 8)
        went = torch.maximum((u - before[0]).abs(), (v - before[1]).abs())
        if not bool((went > 0.01).any()):
            break
    return u, v


def _noise(exposure: Exposure, target: Target) -> Tensor:
    """What the noise of an exposure is like: three numbers.

    The weight that it adds to a cell, the variance that one unit of light adds to a value
    over that of a value without light, and the square of the error of its blur. The first
    two are means over the values in use, weighted by their inverse variances, so that
    values with next to no weight do not count. If a mask hides all values, they are means
    over the hidden ones."""
    like, variance = exposure.data, exposure.variance
    ok = exposure.keep
    if not bool(ok.any()):
        ok = torch.isfinite(variance) & (variance > 0)
    if not bool(ok.any()):
        return like.new_zeros(3)
    device, dtype = _work_device(like), torch.float64
    weight = 1 / _to(variance[ok], device, dtype)
    photon = torch.as_tensor(exposure.photon, device=like.device)
    photon = _to(photon if photon.ndim == 0 else photon[ok], device, dtype)
    area = float(_cells(exposure, target).det().abs())
    square, total = weight**2, weight.sum()
    out = torch.stack([square.sum() / area, (square * photon).sum()]) / total
    wrong = out.new_tensor([exposure.response.error**2])
    return _to(torch.cat([out, wrong]), like.device, like.dtype)


def _kernel(exposure: Exposure, target: Target) -> Tensor:
    """The blur of an exposure on the cells of ``target``, ``(Q, K, K)``.

    A source of unit flux in one cell gives the image ``sum_q c_q K_q``."""
    psf, like = exposure.response.psf, exposure.data
    if isinstance(psf, Tensor):
        return _to(psf, like.device, like.dtype)
    if isinstance(psf, GaussianBeam):
        sky = _degrees(exposure) @ torch.linalg.inv(_cells(exposure, target))
        return _to(psf.kernel(sky.to(like.dtype))[None], like.device)
    device = _work_device(like)
    table = _to(psf.modes, device, torch.float64)
    table = table * psf.oversample**2 / table[0].sum()
    if not psf.pixel_integrated:
        table = F.pad(table, [psf.oversample] * 4)
        f = torch.fft.fftfreq(table.shape[-1], dtype=torch.float64, device=device)
        box = torch.sinc(f * psf.oversample)
        table = torch.fft.ifft2(torch.fft.fft2(table) * (box[:, None] * box)).real
    pixels = torch.linalg.inv(_cells(exposure, target))  # detector pixels per cell
    middle = table.shape[-1] // 2
    reach = (middle - _NODES // 2) / psf.oversample
    half = int(reach / float(torch.linalg.matrix_norm(pixels, 2)))
    if half < 1:
        raise ValueError("a cell of the target is larger than the PSF table")
    o = torch.arange(-half, half + 1, dtype=torch.float64, device=device)
    gy, gx = torch.meshgrid(o, o, indexing="ij")
    step = pixels @ torch.stack([gx.reshape(-1), gy.reshape(-1)]) * psf.oversample
    kernel = _sample(_knots(table), middle + step[0], middle + step[1])
    kernel = (kernel * pixels.det().abs()).view(-1, 2 * half + 1, 2 * half + 1)
    return _to(kernel, like.device, like.dtype)


class _Side(NamedTuple):
    """The pixels that every pixel finds one and two cells away on one side of it."""

    # (V, U) 2 if each of them weighs at least half as much, 1 for a quarter, 0 for less
    level: Tensor
    # the least and the largest steps to them, in cells along x and y
    low: tuple[float, float]
    high: tuple[float, float]


def _sides(exposure: Exposure, target: Target) -> list[_Side]:
    """What a pixel finds toward lower and higher ``x``, then lower and higher ``y`` of the
    target. A pixel without a value weighs nothing.

    The negative shares that reach a cell add up to a quarter of the positive ones at most,
    for pixels up to 1.4 cells wide if they are cubic, and up to 1.2 cells if they lean. So
    a cell keeps a positive weight if its pixels weigh at least a quarter, or half, as much
    as those that put a negative share there."""
    cells = _cells(exposure, target)
    back = torch.linalg.inv(cells)
    weight = torch.where(exposure.keep, 1 / exposure.variance.detach(), 0.0)
    v, u = weight.shape
    out = []
    for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1)):
        near = {(0, 0)}  # steps in pixels, over columns and rows
        for far in (1, 2):
            i, j = (
                {math.floor(p + 1e-3), math.ceil(p - 1e-3)}
                for p in (sign * far * back[:, axis]).tolist()
            )
            near |= {(a, b) for a in i for b in j}
        least = weight
        for i, j in near:
            wide = F.pad(weight, (max(0, -i), max(0, i), max(0, -j), max(0, j)))
            there = wide[max(0, j) : max(0, j) + v, max(0, i) : max(0, i) + u]
            least = torch.minimum(least, there)
        level = (4 * least >= weight).to(torch.uint8) + (2 * least >= weight)
        steps = torch.tensor(list(near), dtype=cells.dtype) @ cells.cpu().mT
        low, high = (tuple(m.tolist()) for m in (steps.amin(0), steps.amax(0)))
        out.append(_Side(level, low, high))
    return out


def _modes(kernel: Tensor) -> int:
    """Number of kernels before the zeros that fill a band with fewer of them."""
    used = torch.nonzero(kernel.flatten(1).any(1))
    return int(used[-1]) + 1 if used.numel() else 1


def _span(kernel: Tensor, own: Tensor) -> tuple[Tensor, Tensor]:
    """Write the kernels ``own`` ``(P, K, K)`` as combinations of ``kernel`` ``(Q, K, K)``.

    Returns the kernels, with new ones at the end where the old ones miss more than
    ``_SAME`` of the blur, and the combinations ``(P, Q)``. Mode 0 always holds kernel 0
    once, so the sums of kernel 0 are those of the plain mean image."""
    if kernel.shape == own.shape and torch.equal(kernel, own):
        return kernel, torch.eye(len(own), dtype=own.dtype, device=own.device)
    size = max(kernel.shape[-1], own.shape[-1])
    device = _work_device(own)
    old, new = (
        _to(_grow(k, size), device, torch.float64).flatten(1) for k in (kernel, own)
    )
    if int(torch.linalg.matrix_rank(old)) < len(old):
        raise ValueError(
            "exposures whose modes repeat a kernel need the same kernels in all of them"
        )
    share = new.new_zeros(len(new), len(old))
    share[0, 0] = 1.0
    left = torch.cat([new[:1] - old[:1], new[1:]])
    if len(old) > 1:
        share[:, 1:] = left @ torch.linalg.pinv(old[1:])
        left = left - share[:, 1:] @ old[1:]
    limit = _SAME * old[0].norm()
    if bool((left.norm(dim=1) > limit).any()):
        _, _, more = torch.linalg.svd(left, full_matrices=False)
        part = left @ more.mT
        missing = (left**2).sum(1, keepdim=True) - (part**2).cumsum(1)
        enough = (missing.clamp(min=0).sqrt() <= limit).all(0)
        count = int(torch.nonzero(enough)[0]) + 1
        more = _to(more[:count].view(count, size, size), kernel.device, kernel.dtype)
        kernel = torch.cat([_grow(kernel, size), more])
        share = torch.cat([share, part[:, :count]], 1)
    return kernel, _to(share, own.device, own.dtype)


def _grow(kernel: Tensor, size: int) -> Tensor:
    """``kernel`` with zeros around it, ``size`` cells wide."""
    k = (size - kernel.shape[-1]) // 2
    return F.pad(kernel, (k, k, k, k))


@dataclass(frozen=True, eq=False)
class Exposure:
    """Calibrated values, their variance, where they point and how they were blurred.

    Args:
        data: ``(H, W)`` values in a unit of surface brightness.
        variance: ``(H, W)`` noise variance of a value that sees no source.
        wcs: a FITS-style header, a :class:`~torchsky.wcs.WCS`, or any object with a
            ``pixel_to_world(x, y)`` that gives degrees in the frame of the target.
        response: the blur of the instrument.
        band: name of the filter, or of the range of energy or frequency.
        mask: ``(H, W)`` Boolean, ``True`` for the values to use. Values that are not
            finite or have no positive variance are never used.
        time_mjd: when it was taken, for the caller's own selections.
        photon: the variance that one unit of light adds to a value, a number or
            ``(H, W)``. It counts wherever a sky says how much light there is, never the
            values themselves, which would bias faint fluxes low.
        doubt: ``(H, W)`` Boolean, ``True`` for values that something may have spoilt, such
            as a cosmic ray, as far as an archive can tell. They are not used until
            :func:`calibrate` finds that they hold no more light than a sky does.
        passband: pivot wavelength and width of the band, in micron, for a prior that
            compares bands. The width is the integral of the transmission over its largest
            value.
        pointing_error: how far off ``wcs`` may be, in arcsec along each axis, and
        gain_error: how far off the scale of the values may be, as a share of it. Both are
            standard deviations, for :func:`calibrate`.
    """

    data: Tensor
    variance: Tensor
    wcs: Any
    response: Response
    band: str
    mask: Tensor | None = None
    time_mjd: float | None = None
    photon: Tensor | float = 0.0
    doubt: Tensor | None = None
    passband: tuple[float, float] | None = None
    pointing_error: float | None = None
    gain_error: float | None = None

    def __post_init__(self) -> None:
        if self.data.ndim != 2 or not self.data.is_floating_point():
            raise ValueError("data must be a floating-point tensor of shape (H, W)")
        maps = {"variance": self.variance, "mask": self.mask, "doubt": self.doubt}
        if isinstance(self.photon, Tensor) and self.photon.ndim:
            maps["photon"] = self.photon
        for name, value in maps.items():
            if value is not None and value.shape != self.data.shape:
                raise ValueError(f"{name} must have the shape of data")
        if not bool((torch.as_tensor(self.photon) >= 0).all()):
            raise ValueError("photon must be zero or more")
        if self.mask is not None and self.mask.dtype != torch.bool:
            raise TypeError("mask must be Boolean, True for the values to use")
        if self.doubt is not None and self.doubt.dtype != torch.bool:
            raise TypeError("doubt must be Boolean, True for values that may be hit")
        if self.passband is not None:
            pivot, width = self.passband
            if not (0 < pivot < math.inf and 0 < width < math.inf):
                raise ValueError("passband must be a wavelength and a width, in micron")

    @property
    def keep(self) -> Tensor:
        """``(H, W)`` Boolean, ``True`` for the values that are used."""
        return self._usable if self.doubt is None else self._usable & ~self.doubt

    @property
    def _usable(self) -> Tensor:
        """``(H, W)`` Boolean, ``True`` for the values to use and for those in doubt."""
        ok = torch.isfinite(self.data) & torch.isfinite(self.variance)
        ok = ok & (self.variance > 0)
        return ok if self.mask is None else ok & self.mask

    def as_observation(self) -> ImageObservation:
        """This exposure without its blur, as :mod:`torchsky.map` reads it: with the inverse
        variance as weight, and only the values that are used.

        :func:`~torchsky.map.coadd`, :func:`~torchsky.map.resample` and the like call this
        themselves, so they take exposures as they are."""
        keep = self.keep
        return ImageObservation(
            data=self.data,
            wcs=self.wcs,
            weight_map=torch.where(keep, 1 / self.variance.where(keep, 1), 0),
            weight_is_inverse_variance=True,
            mask=keep,
            band_name=self.band,
            mjd_obs=self.time_mjd,
        )


def _index(bands: Sequence[str], band: str) -> int:
    if band not in bands:
        raise KeyError(f"no band {band!r}; there are {', '.join(bands)}")
    return list(bands).index(band)


class _Bands:
    """What a record and a sky have in common: a band whose blur is wide has cells of its
    own, 2, 4, 8 ... times as wide as those of the target. It is in a record, or a sky, of
    its own then, which is the one that is ``wider``."""

    own: tuple[str, ...]
    wider: Self | None

    def _parts(self) -> list[Self]:
        """This one and all wider ones."""
        return [self, *(self.wider._parts() if self.wider else [])]

    @property
    def bands(self) -> tuple[str, ...]:
        """The names of all bands."""
        return tuple(b for part in self._parts() for b in part.own)

    def _home(self, band: str) -> Self:
        """The part that holds this band."""
        for part in self._parts():
            if band in part.own:
                return part
        raise KeyError(f"no band {band!r}; there are {', '.join(self.bands)}")


def _at_home[S: _Bands, **P, R](
    read: Callable[Concatenate[S, str, P], R],
) -> Callable[Concatenate[S, str, P], R]:
    """A read of one band, on the cells that this band has."""

    @wraps(read)
    def there(self: S, band: str, *args: P.args, **kwargs: P.kwargs) -> R:
        return read(self._home(band), band, *args, **kwargs)

    return there


@dataclass(frozen=True, eq=False)
class Sky(_Bands):
    """The sky as the telescope of each band passes it, before pixels sample it.

    Args:
        target: the grid.
        own: the names of the bands on its cells.
        mean: ``(B, Q, H, W)``, one map per kernel of the blur, in the data's unit. Every
            cell needs a value: one hole would reach the whole map through the blur.
        variance: ``(B, H, W)``, of mode 0, or ``None`` if it is not known.
        kernel: ``(B, Q, K, K)``, the blur the maps contain. With it, an exposure with
            another blur is refused.
        shared: how far cells share their errors: the variance of the part of the error
            that is alike over about ``2**l`` cells, for ``l`` = 0, 1, 2 ... Each is a map
            ``(B, h, w)`` on squares of ``2**max(1, l - 1)`` cells. ``None`` if it is not
            known.
        wider: the sky in bands whose blur is wide, on cells 2, 4, 8 ... times as wide (see
            :func:`gather`).
    """

    target: Target
    own: tuple[str, ...]
    mean: Tensor
    variance: Tensor | None = None
    kernel: Tensor | None = None
    shared: tuple[Tensor, ...] | None = None
    wider: Sky | None = None

    def __post_init__(self) -> None:
        shape = (len(self.own), *self.target.shape)
        if self.mean.ndim != 4 or (self.mean.shape[0], *self.mean.shape[2:]) != shape:
            raise ValueError("mean must have shape (bands, modes, *target.shape)")
        if self.variance is not None and self.variance.shape != shape:
            raise ValueError("variance must have shape (bands, *target.shape)")
        for name, value in (("mean", self.mean), ("variance", self.variance)):
            if value is not None and not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite everywhere")
        if self.variance is not None and bool((self.variance < 0).any()):
            raise ValueError("variance must not be negative")
        if self.kernel is not None and self.kernel.shape[:2] != self.mean.shape[:2]:
            raise ValueError("kernel must have shape (bands, modes, K, K)")
        for level, part in enumerate(self.shared or ()):
            side = 2 ** _sums.coarseness(level)
            if part.shape != (shape[0], *(-(-n // side) for n in shape[1:])):
                raise ValueError(f"part {level} of the shared error has a wrong shape")

    @_at_home
    def __getitem__(self, band: str) -> Tensor:
        """The maps ``(Q, H, W)`` of one band, on the cells that it has."""
        return self.mean[_index(self.own, band)]

    def image(self, band: str) -> tuple[Tensor, Tensor | None]:
        """The blurred sky of one band, and the variance of each cell if it is known:
        ``(H, W)`` each, on the cells of the target."""
        home = self._home(band)
        b = _index(home.own, band)
        mean, variance = self._shown(home, home.mean[b, :1], smooth=True)[0], None
        if home.variance is not None:
            variance = self._shown(home, home.variance[b][None])[0]
        return mean, variance

    def _shown(self, home: Sky, maps: Tensor, smooth: bool = False) -> Tensor:
        """Maps ``(M, h, w)`` on the cells of ``home``, on those of the target."""
        rows, columns = self.target.shape
        everywhere = (slice(0, rows), slice(0, columns))
        times = 1 if home is self else 2 ** _doublings(home.target, self.target)
        return _finer(maps, times, everywhere, smooth)

    @_at_home
    def _errors(self, band: str, rows: Tensor, columns: Tensor) -> Tensor:
        """The size ``(L, N, h, w)`` of every part of the error of a band, in the cells of ``N``
        rectangles with these ``rows (N, h)`` and ``columns (N, w)``."""
        if self.variance is None or self.shared is None:
            raise ValueError(
                "this sky does not say how far cells share their errors; "
                "that of Learned() does"
            )
        b = _index(self.own, band)
        found = [part[b] for part in self.shared]
        return _sums.amplitudes(self.variance[b], found, rows, columns)

    @_at_home
    def sum(
        self,
        band: str,
        ra_deg: Tensor,
        dec_deg: Tensor,
        weight: Callable[[Tensor, Tensor], Tensor],
        radius_arcsec: float,
    ) -> tuple[Tensor, Tensor]:
        """Weighted sums of the light around some positions, and their errors, ``(N,)`` each.

        The errors count what neighbouring cells share. They are those of this sky: the
        noise, and the light that the prior takes from a faint source or adds to it. The
        second does not average out over many sources, so use :meth:`Record.measure` for the
        mean of a sample. A shape or a mean radius is a function of several sums. Its error
        is that of one sum, whose weight is the derivative of the function.

        Args:
            band: the name of a band.
            ra_deg: ``(N,)`` positions in the frame of the target.
            dec_deg: ``(N,)`` positions.
            weight: gives the weight at so many arcsec east and north of a position, for two
                tensors of one shape. If it is one within some radius, the sum is the flux
                in this aperture, in the data's unit times arcsec^2. A cell takes the mean
                of the weight over the cell.
            radius_arcsec: how far the weight reaches to the east and the north. Beyond it
                counts nothing. A sum that reaches over the edge of the target is not known,
                and comes out as NaN.
        """
        b, wcs = _index(self.own, band), self.target.wcs
        light, device = self.mean[b, 0], _work_device(self.mean)
        ra, dec = (
            _to(p if isinstance(p, Tensor) else torch.tensor(p), device, torch.float64)
            for p in (ra_deg, dec_deg)
        )
        x, y = wcs.world_to_pixel(ra, dec)
        turn = _turns(wcs, ra, dec, x, y)
        area = (turn[:, 0, 0] * turn[:, 1, 1] - turn[:, 0, 1] * turn[:, 1, 0]).abs()
        reach = 1 + math.ceil(radius_arcsec * 2**0.5 / _pitch(self.target))
        line = torch.arange(-reach, reach + 1, device=device)
        fine = _to(torch.arange(_FINER) + 0.5, device, torch.float64) / _FINER - 0.5
        values, errors = (torch.full_like(x, math.nan) for _ in range(2))
        some = max(1, _CHUNK // (len(line) * _FINER) ** 2)
        for mine in torch.nonzero(torch.isfinite(x) & torch.isfinite(y))[:, 0].split(
            some
        ):
            middle = torch.stack([y[mine], x[mine]])
            cells = middle.round()[..., None] + line  # (row or column, n, side)
            along = (cells[..., None] + fine - middle[..., None, None]).flatten(2)
            east, north = (
                turn[mine, 0, k, None, None] * along[1][:, None]
                + turn[mine, 1, k, None, None] * along[0][..., None]
                for k in (0, 1)
            )
            near = torch.maximum(east.abs(), north.abs()) <= radius_arcsec
            own = torch.where(near, weight(east, north).to(east), 0.0)
            own = F.avg_pool2d(own[:, None], _FINER)[:, 0] * area[mine, None, None]
            cells = _to(cells.long(), light.device)
            rows, columns = (
                k.clamp(0, n - 1) for k, n in zip(cells, light.shape, strict=True)
            )
            inside = (rows == cells[0])[..., None] & (columns == cells[1])[:, None]
            known = (_to(inside, device) | (own == 0)).all((-1, -2))
            size = _to(self._errors(band, rows, columns), device, torch.float64)
            error = _sums.variance_of(own, size).sqrt()
            there = light[rows[..., None], columns[:, None]]
            total = (own * _to(there, device, torch.float64)).sum((-1, -2))
            values[mine] = torch.where(known, total, math.nan)
            errors[mine] = torch.where(known, error, math.nan)
        return _to(values, light.device, light.dtype), _to(
            errors, light.device, light.dtype
        )

    def draw(self, generator: torch.Generator | None = None) -> Tensor:
        """The light ``(B, H, W)`` of another sky that is as likely as this one: that of this
        sky, with an example of the errors that it states. Neighbours share them as far as
        ``shared`` says. Every call gives another example, and every band its own."""
        skies = []
        for part in self._parts():
            lines = [
                torch.arange(n, device=part.mean.device)[None]
                for n in part.target.shape
            ]
            for band in part.own:
                noise = _sums.noise(part._errors(band, *lines)[:, 0], generator)
                skies.append(self._shown(part, (part[band][0] + noise)[None], True)[0])
        return torch.stack(skies)


def _offsets(ra: Tensor, dec: Tensor, ra0: Tensor, dec0: Tensor) -> Tensor:
    """How far positions ``(N, M)`` lie east and north of ``N`` others, on the tangent plane
    there: ``(N, M, 2)`` in arcsec. All positions are in degrees."""
    ra, dec, ra0, dec0 = (
        torch.deg2rad(p) for p in (ra, dec, ra0[:, None], dec0[:, None])
    )
    lift = 2 * dec.cos() * ((ra - ra0) / 2).sin() ** 2
    east = dec.cos() * (ra - ra0).sin()
    north = (dec - dec0).sin() + lift * dec0.sin()
    ahead = (dec - dec0).cos() - lift * dec0.cos()
    return torch.rad2deg(torch.stack([east / ahead, north / ahead], -1)) * 3600


def _turns(wcs: WCS, ra: Tensor, dec: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """How many arcsec to the east and to the north the next cell lies along ``x`` and along
    ``y``, at positions ``(N,)``: ``(N, axis, direction)``."""
    half, ways = x.new_tensor([[-0.5, 0.0], [0.5, 0.0]]), []
    for dx, dy in (half.T, half.T.flip(0)):
        lon, lat = wcs.pixel_to_world(x[:, None] + dx, y[:, None] + dy)
        ways.append(_offsets(lon, lat, ra, dec))
    return torch.stack([w[:, 1] - w[:, 0] for w in ways], 1)


def _axes(wcs: WCS, ra: Tensor, dec: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """How many cells along ``x`` and along ``y`` an arcsec to the east and one to the north
    are, at positions ``(N,)``: ``(N, direction, axis)``. Where the map has no such place,
    one cell each."""
    turn = _turns(wcs, ra, dec, x, y)
    return torch.linalg.inv(turn.where(turn.isfinite(), torch.eye(2).to(turn)))


@dataclass(frozen=True, eq=False)
class Fluxes:
    """Fluxes of sources that were solved together.

    Args:
        flux: ``(N,)`` in the data's unit times arcsec^2.
        error: ``(N,)`` standard deviation, with the other sources and the background
            free. Infinite for a source that the data say nothing about, or cannot tell
            from another. Its flux then means nothing by itself, but the sum over sources
            that cannot be told apart does.
        covariance: sparse ``(N, N)``, with every pair that was solved together.
        ra_deg: ``(N,)`` positions.
        dec_deg: ``(N,)`` positions.
    """

    flux: Tensor
    error: Tensor
    covariance: Tensor
    ra_deg: Tensor
    dec_deg: Tensor


@dataclass(frozen=True, eq=False)
class Motions:
    """How far sources lie from where a sky has them, and how much brighter they are.

    Args:
        east_arcsec: ``(N,)`` shift to the east.
        north_arcsec: ``(N,)`` shift to the north.
        brighter: ``(N,)`` change of the light, as a share of it.
        covariance: ``(N, 3, 3)`` of these three, in this order. It is infinite, and the
            three are zero, for a source of which the data cannot tell a shift.
        ra_deg: ``(N,)`` positions.
        dec_deg: ``(N,)`` positions.
    """

    east_arcsec: Tensor
    north_arcsec: Tensor
    brighter: Tensor
    covariance: Tensor
    ra_deg: Tensor
    dec_deg: Tensor

    @property
    def error(self) -> Tensor:
        """Standard deviations ``(N, 3)`` of the three."""
        return self.covariance.diagonal(dim1=-2, dim2=-1).sqrt()


@dataclass(frozen=True, eq=False)
class Record(_Bands):
    """What a set of exposures says about the sky, per band.

    Records on one target add (``night_1 + night_2``) and subtract. The sum of two
    records is the record of all their exposures.

    Args:
        target: the grid.
        own: the names of the bands on its cells.
        data: ``(B, Q, H, W)``, the sums ``D_q``.
        weight: ``(B, Q, Q, H, W)``, the sums ``W_qp``.
        kernel: ``(B, Q, K, K)``, the blur.
        count: number of exposures per band.
        noise: ``(B, 3)``, what the noise of one exposure of the band is like, also if all
            its values are masked: the weight that it adds to a cell, the variance that one
            unit of light adds to a value over that of a value without light, and the square
            of the error of its blur. ``None`` stands for zeros: noise that light does not
            change.
        about: ``(B, Q, H, W)``, the sky that the exposures were gathered about, if any. The
            sums hold only the difference from it with the error of sharing.
        misplaced: ``(B, H, W)``, the variance that errors of the blurs add to the flux of a
            point source on every cell. ``None`` stands for zeros.
        passband: pivot wavelength and width of each band, in micron, or
            ``None`` where the exposures do not say it.
        grain: ``(B, 1, H, W)``, what one photon adds to the sums of a cell, in a record
            whose weights count the photons of a sky already (see :meth:`residual`). A
            change has a second map, for the photons of the earlier date.
        wider: the record of bands whose blur is wide, on cells 2, 4, 8 ... times as wide
            (see :func:`gather`).
    """

    target: Target
    own: tuple[str, ...]
    data: Tensor
    weight: Tensor
    kernel: Tensor
    count: tuple[int, ...]
    noise: Tensor | None = None
    about: Tensor | None = None
    misplaced: Tensor | None = None
    passband: tuple[tuple[float, float] | None, ...] | None = None
    grain: Tensor | None = None
    wider: Record | None = None

    def _noise_or_zeros(self) -> Tensor:
        if self.noise is None:
            return self.data.new_zeros(len(self.own), 3)
        return F.pad(self.noise, (0, 3 - self.noise.shape[1]))

    @_at_home
    def _select(self, band: str) -> Record:
        """The record of one band."""
        b = _index(self.own, band)
        one = slice(b, b + 1)
        return Record(
            self.target,
            (band,),
            self.data[one],
            self.weight[one],
            self.kernel[one],
            self.count[one],
            None if self.noise is None else self.noise[one],
            None if self.about is None else self.about[one],
            None if self.misplaced is None else self.misplaced[one],
            None if self.passband is None else self.passband[one],
            None if self.grain is None else self.grain[one],
        )

    def _each(self) -> Iterator[Record]:
        """The record band by band, each with the modes and the cells of its own blur, so
        that a sharp band does not pay for a blurry one."""
        for band in self.own:
            r = self._select(band)
            q, half = _modes(r.kernel[0]), r.kernel.shape[-1] // 2
            reach = int((torch.nonzero(r.kernel[0])[:, 1:] - half).abs().max())
            near = slice(half - reach, half + reach + 1)
            yield replace(
                r,
                data=r.data[:, :q],
                weight=r.weight[:, :q, :q],
                kernel=r.kernel[:, :q, near, near],
                about=None if r.about is None else r.about[:, :q],
            )

    def _merge(self, other: Record, sign: int) -> Record:
        if self.target != other.target:
            raise ValueError("records add on the same target")
        new = [b for b in other.bands if b not in self.bands]
        if sign < 0 and new:
            raise ValueError(f"nothing to subtract from in {', '.join(new)}")
        for band in set(self.bands).intersection(other.bands):
            if self._home(band).target != other._home(band).target:
                raise ValueError(
                    f"{band} has wider cells in one of the two records; gather both about "
                    "one sky, or both with wider=False"
                )
        parts: dict[int, list[tuple[int, Record]]] = {}
        for way, r in ((1, self), (sign, other)):
            for part in r._parts():
                level = _doublings(part.target, self.target)
                parts.setdefault(level, []).append((way, part))
        return _nested(_join(some[0][1].target, some) for some in parts.values())

    def __add__(self, other: Record) -> Record:
        return self._merge(other, 1)

    def __sub__(self, other: Record) -> Record:
        return self._merge(other, -1)

    def chi2(self, sky: Sky) -> Tensor:
        """Chi-square of all exposures at ``sky``, up to a constant.

        The constant does not depend on the sky, so differences between two skies are
        those of the pixels. The result is differentiable in ``sky.mean``. The noise is the
        ``variance`` of the exposures alone: what ``photon`` adds to it does not count here.
        """
        s = _matching(self, sky)
        own = (s * (_times(self.weight, s) - 2 * self.data)).sum()
        return own if self.wider is None else own + self.wider.chi2(sky)

    def _light(self, sky: Sky | None, listed: Tensor | None = None) -> Tensor | None:
        """The light ``(B, Q, H, W)`` that the exposures saw: of the sky that the record was
        gathered about, or else of ``sky`` and of ``listed`` sources beside it, as an image
        ``(H, W)``. ``None`` if none is known."""
        if self.about is not None or (sky is None and listed is None):
            return self.about
        light = self.data * 0 if sky is None else _matching(self, sky)
        return (
            light if listed is None else light + _to(listed, light.device, light.dtype)
        )

    def _photons(self, light: Tensor) -> Tensor:
        """How many times as large ``light`` makes the variance of every cell, ``(B, H, W)``."""
        noise = self._noise_or_zeros()
        return 1 + noise[:, 1, None, None] * light[:, 0].clamp(min=0)

    def _with(
        self,
        names: Sequence[str],
        like: Sequence[int],
        passbands: Sequence[tuple[float, float] | None],
    ) -> Record:
        """The record with further bands that have no value. Each has the blur and the noise of
        the band at its place in ``like``."""

        def more(maps: Tensor | None) -> Tensor | None:
            if maps is None:
                return None
            return torch.cat([maps, torch.zeros_like(maps[list(like)])])

        noise, said = self._noise_or_zeros(), self.passband or (None,) * len(self.own)
        return replace(
            self,
            own=(*self.own, *names),
            data=torch.cat([self.data, torch.zeros_like(self.data[list(like)])]),
            weight=torch.cat([self.weight, torch.zeros_like(self.weight[list(like)])]),
            kernel=torch.cat([self.kernel, self.kernel[list(like)]]),
            count=(*self.count, *(0 for _ in names)),
            noise=torch.cat([noise, noise[list(like)]]),
            about=more(self.about),
            misplaced=more(self.misplaced),
            passband=(*said, *passbands),
            grain=more(self.grain),
        )

    def _lit(self, sky: Sky | None, listed: Tensor | None = None) -> Record:
        """The record with the photon noise of the light in its weights, once and for all."""
        light, noise = self._light(sky, listed), self._noise_or_zeros()
        if light is None:
            return self
        less = 1 / self._photons(light)[:, None]
        return replace(
            self,
            data=self.data * less,
            weight=self.weight * less[:, None],
            noise=noise * noise.new_tensor([1.0, 0.0, 1.0]),
            grain=noise[:, 1, None, None, None] * less,
        )

    def _grains(self) -> Tensor:
        """What one photon that comes, and one that is missing, add to the sums of every
        cell or, with their signs turned, take from them: ``(B, 2, H, W)`` or one number for
        all cells. A sky without light has no photons to miss."""
        if self.grain is None:
            grain = self._noise_or_zeros()[:, 1, None, None, None]
        else:
            grain = self.grain
        return F.pad(grain, (0, 0, 0, 0, 0, 2 - grain.shape[1]))

    def _weighed(self, sky: Sky | None, listed: Tensor | None = None) -> Record:
        """The record with the photon noise of the light, and with what the errors of the
        blurs make of it, once and for all. Of sources that are ``listed``, ``(2, H, W)``,
        the second image is for the errors of the blurs."""
        everything, known = (None, None) if listed is None else listed
        r, light = self._lit(sky, everything), self._light(sky, known)
        noise = self._noise_or_zeros()
        if light is None or not bool((noise[:, 2] > 0).any()):
            return r
        wrong = noise[:, 2, None, None] * _misplaced(light[:, 0], r.kernel[:, 0])
        if r.misplaced is not None:
            wrong = wrong + r.misplaced
        noise = noise * noise.new_tensor([1.0, 0.0, 0.0])
        return replace(r, noise=noise, misplaced=wrong)

    def residual(self, sky: Sky) -> Record:
        """The record of what ``sky`` leaves unexplained, in every exposure at once.

        Its noise holds the photon noise of the sky that the record was gathered about, or
        else of ``sky``, and what the errors of the blurs make of its light."""
        r = self._weighed(sky)
        data = r.data - _times(r.weight, _matching(self, sky))
        wider = None if self.wider is None else self.wider.residual(sky)
        return replace(r, data=data, about=None, wider=wider)

    def _beyond(self, sky: Sky | None, listed: Tensor | None = None) -> Record:
        """What ``sky`` leaves of one band, or all of its light, as if no sky had held any.
        The light of ``listed`` sources stays, and is in the noise.

        The sums blur the light that no sky held (see :func:`_softened`). Through a blur two
        cells wide, a point would lack 2% of its light and a shift 7% of its length. So the
        light that the sums hold exactly is blurred as well, and the kernel has this blur."""
        r = self._weighed(sky, listed)
        r = replace(r, kernel=_softened(r.kernel[0])[None], about=None)
        if self.about is None and sky is None:
            return r
        light = r.data * 0 if sky is None else _matching(self, sky)
        held = r.data * 0 if self.about is None else self.about
        if not torch.equal(held, light):
            light = held - _softened((held - light)[0])[None]
        return replace(r, data=r.data - _times(r.weight, light))

    def change(self, before: Record, sky: Sky) -> Record:
        """The record of what changed since ``before``, whatever sky the two share.

        What this sky misses in both is solved for, up to about 30 times the noise in the
        area of one blur, and only what no common sky explains is left. The noise of both
        adds up, and what the freedom of the common sky costs is part of the error.
        :meth:`detect` and :meth:`measure` then find and measure what appeared; what
        vanished has a negative flux.

        Args:
            before: the other record, on the same target.
            sky: one sky that fits both sets of exposures, about which both records were
                gathered (``gather(..., sky=sky)``). The two sets sample the sky at
                different places, so only what it leaves can be compared.
        """
        if self.target != before.target or self.own != before.own:
            raise ValueError(
                "a change needs two records of one target and the same bands"
            )
        wider = None
        if self.wider is not None and before.wider is not None:
            wider = self.wider.change(before.wider, sky)
        elif self.wider is not before.wider:
            raise ValueError("a change needs the same bands in both records")
        if not self.own:
            return replace(self, wider=wider)
        new, old = self, before
        if not torch.equal(
            self.kernel, before.kernel
        ):  # write both on the kernels of both
            new = _join(self.target, [(1, self), (0, before)])
            old = _join(self.target, [(0, self), (1, before)])
        new, old = new.residual(sky), old.residual(sky)
        both = new.weight + old.weight
        # Single cells hold too few values to be compared. The share of each record comes
        # from what it says, through its own blurs, about a point source there. A source
        # that both show alike then cancels, and one that only one of them shows keeps
        # its flux.
        a, b = (_curvature(r.weight, r.kernel).clamp(min=0) for r in (new, old))
        total = a + b
        seen = total > 1e-6 * total.detach().amax((-1, -2), keepdim=True)
        over = torch.where(seen, 1 / total.where(seen, 1), 0)
        mine, other = ((m * over)[:, None] for m in (b, a))

        def pull(maps: Tensor) -> Tensor:  # of what both dates share
            return mine * _times(new.weight, maps) - other * _times(old.weight, maps)

        shared = _shared_sky(both, new.kernel)
        missed = shared(new.data + old.data)
        data = mine * new.data - other * old.data - pull(missed)
        squares = (m[:, None] ** 2 for m in (mine, other))
        weight, more = (m * r.weight for m, r in zip(squares, (new, old), strict=True))
        weight = weight + more
        with torch.no_grad():
            light, noise = _left_of_a_change(
                weight, new.kernel, pull, partial(_times, both), shared
            )
            gain = torch.where(noise > 0, light / noise.where(noise > 0, 1), 0)
        data, weight = data * gain[:, None], weight * (gain * light)[:, None, None]
        wrong = [r.misplaced for r in (new, old) if r.misplaced is not None]
        ends = [m * r._grains()[:, :1] for m, r in ((mine, new), (other, old))]
        return replace(
            new,
            data=data,
            weight=weight,
            misplaced=sum(wrong) if wrong else None,
            grain=torch.cat(ends, 1) * gain[:, None],
            wider=wider,
        )

    @_at_home
    def coadd(self, band: str, fwhm_arcsec: float) -> tuple[Tensor, Tensor]:
        """The weighted mean image and its variance, for looking at.

        The image is smoothed by a Gaussian of ``fwhm_arcsec`` on top of the blur. It is
        NaN where less than half of that Gaussian lies on data. Neighbouring cells have
        correlated noise: fit the record, not this image.
        """
        r = self._select(band)
        sigma = fwhm_arcsec / _pitch(self.target) / math.sqrt(8 * math.log(2))
        half = max(1, math.ceil(4 * sigma))
        o = torch.arange(-half, half + 1, dtype=r.data.dtype, device=r.data.device)
        g = torch.exp(-0.5 * (o / sigma) ** 2)
        g = (g / g.sum())[:, None] * (g / g.sum())
        blur, noise = (_Blur(k[None, None], self.target.shape) for k in (g, g * g))
        weight = r.weight[:, 0, :1]
        total = blur.back(weight)[0]
        seen = (blur.back((weight != 0).to(g.dtype))[0] > 0.5) & (total > 0)
        image = torch.where(seen, blur.back(r.data[:, :1])[0] / total, math.nan)
        spread = noise.back(weight.clamp(min=0))[0] / total**2
        return image, torch.where(seen, spread, math.inf)

    @_at_home
    def read_error(self, band: str) -> float:
        """Relative rms error of reading a point source of ``band`` between cells.

        Averaged over all positions within a cell. It falls steeply as the cells get
        smaller, and says whether they are small enough.
        """
        k = self.kernel[_index(self.own, band), 0].detach().cpu().double()
        n = _fast_len(2 * k.shape[-1])
        power = torch.fft.fft2(k, s=(n, n)).abs() ** 2
        t = (torch.arange(16, dtype=torch.float64) + 0.5) / 16
        nodes = torch.arange(1 - _NODES // 2, _NODES // 2 + 1, dtype=torch.float64)
        f = torch.fft.fftfreq(n, dtype=torch.float64)
        phase = 2 * math.pi * f[:, None, None] * (nodes - t[:, None])
        read = torch.polar(_spline(t).expand_as(phase).contiguous(), phase).sum(-1)
        read = read / _spline_response(f)[:, None]
        square, mean = (read.abs() ** 2).mean(-1), read.mean(-1)
        error = (
            square[:, None] * square - 2 * (mean[:, None] * mean).real + 1.0
        ).clamp(min=0)
        return math.sqrt(float((power * error).sum() / power.sum()))

    @_at_home
    def detect(
        self,
        band: str,
        snr: float,
        *,
        negative: bool = False,
        beside: bool = False,
        background: bool | str = True,
    ) -> dict[str, Tensor]:
        """Point sources above ``snr``, by the matched filter over all exposures together.

        This is the best test for an isolated source. Its flux takes no account of
        neighbours: ask for sources ``beside`` each other, or pass the positions to
        :meth:`measure` for that.

        The ratio ``snr`` tells how rare it is that a sky without the source shows as much
        light: as rare as this ratio is in normal noise. With few photons in the area of the
        blur, as in X-rays, that takes more light than ``snr`` times the error. The photons
        of all other light that the record was gathered about count as noise, those of the
        source do not, and the errors of the blurs count too. For the error of a flux ask
        :meth:`measure`.

        Args:
            band: the name of a band.
            snr: smallest signal-to-noise ratio.
            negative: look for sources that are missing instead (see :meth:`change`).
            beside: whether each source has to reach ``snr`` beside the others too, all
                solved together as in :meth:`measure`. The faintest go first, until the light
                needs every source that stays. For a filter alone, the wings of a star that
                lies at the edge of the data are more sources beyond it, and faint smooth
                light lifts noise above ``snr``. Flux and ratio are then those beside the
                others.
            background: the level that is solved with sources ``beside`` each other, as in
                :meth:`measure`.

        Returns:
            ``ra_deg``, ``dec_deg``, ``flux`` and ``snr``, brightest first.
        """
        one, sign = self._select(band), -1.0 if negative else 1.0
        noise, device = one._noise_or_zeros(), _work_device(one.data)
        # The question is whether a sky without the source would show as much. So its own
        # photons are no noise.
        dark = replace(one, noise=noise * noise.new_tensor([1.0, 0.0, 1.0]))
        filters = [_Filter(dark._beyond(None), sign)]
        x, y = filters[0].tops(snr / 2)
        if beside and one.about is not None and float(noise[0, 1]) > 0:
            # beside a bright source, weights that count its photons show faint ones better
            filters.append(_Filter(one._beyond(None), sign))
            x, y = _with_others(x, y, *filters[1].tops(snr / 2), self.target.shape)
        (signal, norm, wrong), *lit = (f(x, y) for f in filters)
        kernel = _to(filters[0].kernel[0, 0], device, torch.float64)
        grain = one._grains()[0, int(negative)].expand(self.target.shape)
        photon = _to(grain[_nearest(x, y, self.target.shape)], device, torch.float64)
        photon = photon * (kernel**2).sum()
        counts = _Counts.of(kernel) if bool((photon > 0).any()) else None
        flux = signal / norm
        ratio = _sure(counts, flux, 1 / norm, wrong, photon / norm)
        best = torch.argsort(ratio, descending=True)
        best = best[ratio[best] > snr]
        ra, dec = self.target.wcs.pixel_to_world(x[best], y[best])
        flux, ratio = flux[best] * sign, ratio[best]
        if beside:
            field = self._field(band, ra, dec, None, background)
            share = lit[0][1] / norm if lit else torch.ones_like(norm)
            field = field._replace(
                counts=counts, photon=photon[best], share=share.clamp(max=1)[best]
            )
            stay, flux, ratio = field.needed(snr, sign)
            ra, dec = ra[stay], dec[stay]
        flux, ratio = (
            _to(m, self.data.device, self.data.dtype)
            for m in (flux * _pitch(self.target) ** 2, ratio)
        )
        return {"ra_deg": ra, "dec_deg": dec, "flux": flux, "snr": ratio}

    @_at_home
    def measure(
        self,
        band: str,
        ra_deg: Tensor,
        dec_deg: Tensor,
        *,
        shape: Shapes | None = None,
        sky: Sky | None = None,
        about: Sky | None = None,
        background: bool | str = True,
        radius_arcsec: float | None = None,
    ) -> Fluxes:
        """Fluxes of sources at given positions, all blends solved together.

        The field is solved in tiles ten radii wide, each with every source within two
        radii of it, and a tile keeps the sources inside it. The errors count the photons of
        the sky that the record was gathered about, or else those of the sources and of
        ``sky``, and what the errors of the blurs make of this light.

        With few photons in the area of the blur, as in X-rays, take a record that was
        gathered without a sky. The fluxes are then those of the exact fit to the counts. A
        sky that was fitted to the same few photons gives less weight to the cells where
        more of them fell by chance, and every source lacks up to half an error of its light.

        Args:
            band: the name of a band.
            ra_deg: ``(N,)`` positions in the frame of the target.
            dec_deg: ``(N,)`` positions.
            shape: how the light of each source is spread, before the blur. The flux is
                then all light of a source with this shape, also what lies further out than
                ``radius_arcsec``. ``None`` takes them for points.
            sky: a model of everything that is not in the list. The fluxes are then
                measured on what it leaves, and an error of the model is corrected by
                the data to first order.
            about: instead, a sky that has the sources too. They are fitted to its image,
                where all cells count alike, and the data correct this to first order. A
                galaxy is no point, and how much of its light a point takes depends on the
                weights of the cells. About a sky, it does not depend on the exposures. For
                a star both ways give the same.
            background: whether to solve a level too, one for each tile. ``"own"`` gives one
                to every source instead, over the cells that it is nearest to. Take that
                among galaxies: what their light has beyond that of a point goes to their
                own levels then, and not to a common one, which would make the others
                fainter. In a crowd of stars, one level for all is known better.
            radius_arcsec: how far from its centre a source is fitted. ``None`` takes the
                whole kernel, and with a ``shape`` as much more as holds 90% of the light of
                the widest source. Less is faster, but the light beyond it goes to the
                neighbours, which matters where bright sources are crowded.
        """
        ra_deg, dec_deg = (  # a list of numbers would come out in single precision
            p if isinstance(p, Tensor) else torch.as_tensor(p, dtype=torch.float64)
            for p in (ra_deg, dec_deg)
        )
        if sky is not None and about is not None:
            raise ValueError(
                "give a sky without the sources or one about them, not both"
            )
        whole = sky if about is None else about
        if shape is not None and len(shape) != ra_deg.numel():
            raise ValueError(f"{len(shape)} shapes for {ra_deg.numel()} positions")
        way = (whole, background, radius_arcsec, shape)
        fit = partial(self._field, band, ra_deg, dec_deg, *way)
        field = fit()
        flux, error, pairs, values = field.solved()
        said = self._noise_or_zeros()[_index(self.own, band), 1:]
        if self.about is None and about is None and bool((said > 0).any()):
            # The errors of the blurs carry light far. A source that the exposures did not
            # see may have any flux, and would spoil the errors of all others. So only the
            # light counts there that is known. Noise alone brings none of N values further
            # than this many errors.
            least = math.sqrt(2 * math.log(max(1, len(flux))))
            # What a wrong weight does to a flux is of second order. After two rounds it is
            # a hundredth of an error, also for a few photons.
            for _ in range(2):
                noise = (error**2 - field.wrong).sqrt()
                known = flux.where(flux.abs() > least * noise, 0)
                field = fit(torch.stack([field.light(f) for f in (flux, known)]))
                flux, error, pairs, values = field.solved()
        if about is not None:
            kernel = self.kernel[_index(self.own, band)][:1]
            image = _to(
                _softened(_maps(about, self.target, band, kernel)),
                *(flux.device, flux.dtype),
            )
            alike = field._replace(
                data=image, weight=torch.ones_like(image)[None], kernel=field.kernel[:1]
            )
            flux = flux + alike.solved()[0]
        n, area = flux.numel(), _pitch(self.target) ** 2
        covariance = torch.sparse_coo_tensor(
            pairs, values * area**2, (n, n), check_invariants=False
        )
        return Fluxes(flux * area, error * area, covariance, ra_deg, dec_deg)

    @_at_home
    def _field(
        self,
        band: str,
        ra_deg: Tensor,
        dec_deg: Tensor,
        sky: Sky | None = None,
        background: bool | str = True,
        radius_arcsec: float | None = None,
        shape: Shapes | None = None,
        listed: Tensor | None = None,
    ) -> _Field:
        """The sums of a band with some sources in them (see :meth:`measure`). The light of
        ``listed`` sources is in their noise (see :meth:`_weighed`)."""
        if background not in (True, False, "own"):
            raise ValueError(f"background is True, False or 'own', not {background!r}")
        r = self._select(band)._beyond(sky, listed)
        device = _work_device(r.data)
        data, weight, kernel = (
            _to(m[0], device, torch.float64) for m in (r.data, r.weight, r.kernel)
        )
        radius = kernel.shape[-1] // 2
        ra, dec = (_to(p, device, torch.float64) for p in (ra_deg, dec_deg))
        x, y = self.target.wcs.world_to_pixel(ra, dec)
        spread = None
        if shape is not None:
            axes = _axes(self.target.wcs, ra, dec, x, y)[:, None]
            share, wide = (
                _to(p, device, torch.float64) for p in (shape.share, shape.spread)
            )
            spread = share, axes.mT @ wide @ axes  # in cells
            if len(share):
                radius += math.ceil(float(_holds(*spread, 0.9).max()))
        if radius_arcsec is not None:
            cells = math.ceil(radius_arcsec / _pitch(self.target))
            radius = max(1, min(radius, cells))
        side = max(kernel.shape[-1], 2 * radius + 1)
        kernel = _grow(kernel, side + _NODES)  # room to read its border
        wrong = torch.zeros_like(x)
        if r.misplaced is not None:
            at = (  # a source beyond the edge has what the edge has
                p.clamp(0, m - 1)
                for p, m in zip((x, y), self.target.shape[::-1], strict=True)
            )
            moved = _to(r.misplaced, device, torch.float64)
            moved = _sample(_knots(moved.clamp(min=_tiny(moved)).sqrt()), *at)[0]
            wrong = _to(moved**2, device, torch.float64)
        rounding = 10 * torch.finfo(r.data.dtype).eps
        return _Field(
            *(data, weight, kernel, x, y, wrong),
            *(torch.zeros_like(x), torch.ones_like(x)),
            *(radius, 10 * radius, background, rounding, spread),
        )

    @_at_home
    def motion(
        self,
        band: str,
        ra_deg: Tensor,
        dec_deg: Tensor,
        sky: Sky,
    ) -> Motions:
        """How far sources lie from where ``sky`` has them, and how much brighter they are.

        The records of two dates about one sky give the motion between them: subtract the
        shifts and add the covariances. What the sky has wrong then cancels. The light of
        the sky within the width of the blur around a position moves as one on a level of its
        own, so nothing is assumed of its shape. Give a close neighbour that stays a position
        of its own: every cell belongs to the nearest one. At the shift that fits best, a faint source looks brighter than
        it is by the square of its error. That is taken out. A source has no answer if the
        values cost least for a shift out of its own cells, or if its shift is as uncertain.

        All cells of a source count alike, whatever its light. Weights that fall towards its
        middle would stay there when it moves, and hold it back where the sky or a blur has
        its shape a little wrong.

        The errors count the photon noise of the light, and what a wrong blur may do to the
        values that are there. For the shifts they take it that a blur moves light sideways
        as easily as in or out. Two dates should show the same parts of a star. If one lacks
        its middle, what their blurs have wrong in common does not cancel. The errors of the
        pointing are not in here, but in the table of :func:`calibrate`.

        Args:
            band: the name of a band.
            ra_deg: ``(N,)`` positions in the frame of the target.
            dec_deg: ``(N,)`` positions.
            sky: one sky for all dates.
        """
        r = self._select(band)
        q, device = _modes(r.kernel[0]), _work_device(r.data)
        light = _maps(sky, self.target, band, r.kernel[0])
        photons = r._photons(light[None] if r.about is None else r.about)
        r = r._beyond(sky)
        photons, light, data, weight, kernel = (
            _to(m, device, torch.float64)
            for m in (
                *(photons[0], _softened(light[:q]), r.data[0, :q]),
                *(r.weight[0, :q, :q], r.kernel[0, :q]),
            )
        )
        ra_deg, dec_deg = (
            p if isinstance(p, Tensor) else torch.as_tensor(p, dtype=torch.float64)
            for p in (ra_deg, dec_deg)
        )
        ra, dec = (_to(p, device, torch.float64) for p in (ra_deg, dec_deg))
        x, y = self.target.wcs.world_to_pixel(ra, dec)
        lost = None
        if r.misplaced is not None:
            lost = _to(r.misplaced[0], device, torch.float64)
        # one and a half times the FWHM of a Gaussian
        radius = float((kernel[0] ** 2).sum()) ** -0.5
        rounding = 10 * torch.finfo(r.data.dtype).eps
        moved, covariance = _solve_motions(
            *(data * photons, weight * photons, light, photons),
            *(kernel, lost, x, y, radius, rounding),
        )
        # how far one cell along each axis goes to the east and to the north
        turn = moved.new_zeros(len(x), 3, 3)
        turn[:, 2, 2] = 1
        for i in (0, 1):
            a, d = self.target.wcs.pixel_to_world(x + (i == 0), y + (i == 1))
            east = torch.remainder(a - ra + 180, 360) - 180
            turn[:, 0, i] = 3600 * east * torch.cos(torch.deg2rad(dec))
            turn[:, 1, i] = 3600 * (d - dec)
        known = torch.isfinite(covariance).flatten(1).all(1)
        moved = moved.where(known[:, None], 0)
        turn = turn.where(known[:, None, None], 0)
        covariance = turn @ covariance.where(known[:, None, None], 0) @ turn.mT
        covariance = covariance.where(known[:, None, None], math.inf)
        east, north, brighter = (turn @ moved[..., None])[..., 0].unbind(1)
        return Motions(east, north, brighter, covariance, ra_deg, dec_deg)


class _Around(NamedTuple):
    """The cells around some sources: what the data and a sky show there."""

    x: Tensor  # (S, C) columns
    y: Tensor
    data: Tensor  # (Q, S, C), zero in the cells of others
    weight: Tensor  # (Q, Q, S, C)
    light: Tensor  # (Q, S, C)

    def some(self, s: Tensor) -> _Around:
        """The same for fewer sources."""
        return _Around(
            self.x[s],
            self.y[s],
            self.data[:, s],
            self.weight[:, :, s],
            self.light[:, s],
        )


class _Look(NamedTuple):
    """How well some sources fit, each with ``P`` numbers of its own."""

    cost: Tensor  # (S,)
    fall: Tensor  # (S, P) how fast the cost falls along every number
    normal: Tensor  # (S, P, P) how it bends if the light is straight
    bend: Tensor  # (S, P, P) what the curved light takes from that
    design: Tensor  # (P, Q, S, C) what every number changes
    weighed: Tensor  # (P, Q, S, C) the same, weighed by the information
    slopes: Tensor  # (5, Q, S, C) of the light, as :func:`_sample_slopes` gives them

    def step(self, s: Tensor, rounding: float) -> tuple[Tensor, Tensor]:
        """Newton's step of some sources, and the errors of their numbers. Where the cost is
        no bowl, the step is that of straight light."""
        fall, normal, curve = self.fall[s], self.normal[s], (self.normal - self.bend)[s]
        inverse, known = _inverses(normal, rounding)
        sharp, bowl = _inverses(curve, rounding)
        bowl = bowl & (torch.linalg.cholesky_ex(curve)[1] == 0)
        step = torch.where(bowl[:, None, None], sharp, inverse) @ fall[..., None]
        error = inverse.diagonal(dim1=1, dim2=2).sqrt()
        return step[..., 0], error.where(known[:, None], math.inf)


def _solve_motions(
    data: Tensor,
    weight: Tensor,
    light: Tensor,
    photons: Tensor,
    kernel: Tensor,
    lost: Tensor | None,
    x: Tensor,
    y: Tensor,
    radius: float,
    rounding: float,
) -> tuple[Tensor, Tensor]:
    """Shifts in cells and gain of every source ``(N, 3)``, and their covariance.

    Newton's steps go on until one is below a tenth of its own error. A step counts only if
    the cost falls. Else a quarter of it comes next. The weights leave out that the light
    makes the variance of a cell ``photons`` times as large, and the errors count it.
    ``lost`` is the square of the flux that wrong blurs may lose in every cell."""
    (h, w), n = data.shape[-2:], len(x)
    knots, light = _knots(light), light.flatten(1)
    half = math.ceil(radius)
    span = torch.arange(-half, half + 1, device=x.device)
    oy, ox = (v.reshape(-1) for v in torch.meshgrid(span, span, indexing="ij"))
    uniform = kernel.sum((1, 2))  # what the modes show of even light
    moved = x.new_zeros(n, 3)
    covariance = torch.full((n, 3, 3), math.inf, dtype=x.dtype, device=x.device)
    on = (x > -0.5) & (y > -0.5) & (x < w - 0.5) & (y < h - 0.5)  # false for NaN
    chunks = torch.nonzero(on)[:, 0].split(_CHUNK // len(ox) + 1)

    def around(j: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """The cells within the radius of some sources, and the squares of the distances."""
        gx, gy = (p[j].round()[:, None] + o for p, o in ((x, ox), (y, oy)))
        apart = (gx - x[j, None]) ** 2 + (gy - y[j, None]) ** 2
        # cells that can be read after a shift of one cell, as no light is known beyond the map
        edge = _NODES // 2
        on = (gx >= edge) & (gx < w - edge - 1) & (gy >= edge) & (gy < h - edge - 1)
        cell = (gy.clamp(0, h - 1) * w + gx.clamp(0, w - 1)).long()
        return gx, gy, cell, on & (apart <= radius**2), apart

    def look(at: _Around, state: Tensor) -> _Look:
        """The fit of sources that moved, gained light and have a level, as ``state`` says."""
        seen, *slopes = _sample_slopes(
            knots, at.x - state[:, :1], at.y - state[:, 1:2], 2
        )
        along, across, xx, xy, yy = slopes
        gain = 1 + state[:, 2:3]
        even = uniform[:, None, None].expand_as(seen)
        design = torch.stack([-gain * along, -gain * across, seen, even])
        model = gain * seen - at.light + even * state[:, 3:]
        weighed = torch.einsum("qpjc,apjc->aqjc", at.weight, design)
        left = at.data - torch.einsum("qpjc,pjc->qjc", at.weight, model)
        normal = torch.einsum("aqjc,bqjc->jab", design, weighed)
        bend = torch.zeros_like(normal)
        second = (0, 0, gain * xx), (0, 1, gain * xy), (1, 1, gain * yy)
        for a, b, m in (*second, (0, 2, -along), (1, 2, -across)):
            bend[:, a, b] = bend[:, b, a] = (left * m).sum((0, 2))
        cost = -(model * (at.data + left)).sum((0, 2)) / 2
        fall = torch.einsum("aqjc,qjc->ja", design, left)
        return _Look(cost, fall, normal, bend, design, weighed, torch.stack(slopes))

    def near(state: Tensor, error: Tensor) -> Tensor:
        """Whether sources surely lie in their own cells. Others are too faint for a shift."""
        return (torch.maximum(state.abs(), error)[:, :2] <= radius).all(1)

    nearest = torch.full((h * w,), math.inf, dtype=x.dtype, device=x.device)
    for j in chunks:
        _, _, cell, on, apart = around(j)
        nearest.scatter_reduce_(0, cell[on], apart[on], "amin")
    for j in chunks:
        gx, gy, cell, on, apart = around(j)
        on = on & (apart <= nearest[cell])
        d, iv = data.flatten(1)[:, cell] * on, weight.flatten(2)[:, :, cell] * on
        cells = _Around(gx, gy, d, iv, light[:, cell])
        state = x.new_zeros(len(j), 4)
        settled, part = torch.zeros_like(j, dtype=torch.bool), x.new_ones(len(j), 1)
        here, s = look(cells, state), torch.arange(len(j), device=x.device)
        for turn in range(_TURNS):
            step, error = here.step(s, rounding)
            known = error.isfinite().all(1)
            if not turn:
                known = near(state, error)
            small = known & (step.abs() <= 0.1 * error).all(1)
            state[s[small]] += step[small]
            settled[s[small]] = True
            s, step = s[known & ~small], step[known & ~small]
            if not len(s):
                break
            there = state[s] + part[s] * step
            new = look(cells.some(s), there)
            less = (new.cost < here.cost[s]) & (there[:, :2].abs() <= radius).all(1)
            part[s] = torch.where(less[:, None], 1, part[s] / 4)
            state[s[less]] = there[less]
            for m, v in zip(here[:4], new[:4], strict=True):
                m[s[less]] = v[less]
        here = look(cells, state)
        inverse, known = _inverses(here.normal, rounding)
        # A source looks brightest where the noise puts it. That is the bias of a fit to the
        # second order: half of what the errors of the shift do to the curved light.
        along, across, xx, xy, yy = here.slopes
        c = inverse[..., None]
        bent = (1 + state[:, 2:3]) * (c[:, 0, 0] * xx + c[:, 1, 1] * yy)
        bent = bent + 2 * (1 + state[:, 2:3]) * c[:, 0, 1] * xy
        bent = bent - 2 * (c[:, 0, 2] * along + c[:, 1, 2] * across)
        excess = torch.einsum("aqjc,qjc->ja", here.weighed, bent)
        bias = -(inverse @ excess[..., None])[..., 0] / 2
        # The next order of that series is left out, so it fades where it is no longer small
        # against the error.
        share = ((here.normal @ bias[..., None])[..., 0] * bias).sum(1, keepdim=True)
        state = state - bias / (1 + share)
        noise = here.weighed * photons.flatten()[cell]
        noise = torch.einsum("aqjc,bqjc->jab", here.design, noise)
        error = (inverse @ noise @ inverse).diagonal(dim1=1, dim2=2).sqrt()
        known = known & settled & near(state, error)
        # nor is there an answer where the cost has no least value
        known = known & (torch.linalg.cholesky_ex(here.normal - here.bend)[1] == 0)
        if lost is not None:
            shown = _between(kernel, oy, ox)
            dark = lost.flatten()[cell] * ((gx >= 0) & (gx < w) & (gy >= 0) & (gy < h))
            response = torch.einsum("aqjc,qcs->ajs", here.weighed, shown)
            noise = noise + _lost(response, dark, shown[0])
        inverse = inverse @ noise @ inverse
        if lost is not None:
            # light that is lost around a star hardly shifts it, but a lopsided blur does
            middle = dark[:, len(ox) // 2] * (kernel[0] ** 2).sum()
            power = (here.design[:2, 0] ** 2 * on).sum(-1).clamp(min=1e-300)  # (2, S)
            inverse.diagonal(dim1=1, dim2=2)[:, :2] += (middle / power).T
        moved[j] = state[:, :3]
        covariance[j] = torch.where(known[:, None, None], inverse[:, :3, :3], math.inf)
    return moved, covariance


def _between(kernel: Tensor, y: Tensor, x: Tensor) -> Tensor:
    """What the modes ``(Q, K, K)`` show in the first of two cells of a point source in the
    second, ``(Q, N, N)`` for the cells at whole offsets ``y`` and ``x``."""
    middle = kernel.shape[-1] // 2
    dy, dx = (m[:, None] - m + middle for m in (y, x))
    there = (torch.minimum(dy, dx) >= 0) & (torch.maximum(dy, dx) <= 2 * middle)
    return kernel[:, dy.clamp(0, 2 * middle), dx.clamp(0, 2 * middle)] * there


def _lost(response: Tensor, square: Tensor, shown: Tensor) -> Tensor:
    """The covariance ``(N, P, P)`` that point sources lost at random bring to the right side
    of the normal equations.

    A source of flux one that is lost in a cell changes it by ``response`` ``(P, N, S)``.
    ``square`` ``(N, S)`` is the mean square of the flux lost by a filter that is centred
    on a cell. The filter gathers from the cells around, as ``shown`` ``(S, S)`` tells. So
    a cell loses less than that by itself, such that the middle one gives its own value."""
    middle = square.shape[1] // 2
    alike = shown[:, middle] @ shown / (shown[:, middle] ** 2).sum()
    gathered = square @ alike**2
    share = square[:, middle] / gathered.clamp(min=torch.finfo(square.dtype).tiny)
    return torch.einsum("ans,bns,ns->nab", response, response, square * share[:, None])


def _inverses(normal: Tensor, rounding: float) -> tuple[Tensor, Tensor]:
    """Inverses of small symmetric matrices ``(N, P, P)``, and which of them have one."""
    own = normal.diagonal(dim1=1, dim2=2)
    known = (own > 0).all(1)
    scale = own.where(known[:, None], 1).rsqrt()
    scale = scale[:, :, None] * scale[:, None]
    unit = torch.eye(normal.shape[-1], dtype=normal.dtype, device=normal.device)
    inverse, bad = torch.linalg.inv_ex(
        (normal * scale).where(known[:, None, None], unit)
    )
    spread = inverse.diagonal(dim1=1, dim2=2)
    known = known & (bad == 0) & ((spread > 0) & (spread * rounding < 1)).all(1)
    return (inverse * scale).where(known[:, None, None], 0), known


def _tops(values: Tensor) -> Tensor:
    """The cells that none within two rows and columns exceeds. Of equal ones the first
    counts, so that a source in the middle between two cells is found once."""
    v = F.pad(values[None, None], (2, 2, 2, 2), value=-math.inf)
    highest = F.max_pool2d(v, 5, 1)[0, 0]
    above = F.max_pool2d(v[..., :-3, :], (2, 5), 1)[0, 0]
    left = F.max_pool2d(v[..., 2:-2, :-3], (1, 2), 1)[0, 0]
    return (values == highest) & (values > torch.maximum(above, left))


def _nearest(x: Tensor, y: Tensor, shape: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Row and column of the cell of a map that each place is nearest to."""
    row, column = (
        p.round().long().clamp(0, n - 1) for p, n in zip((y, x), shape, strict=True)
    )
    return row, column


def _with_others(
    x: Tensor, y: Tensor, more_x: Tensor, more_y: Tensor, shape: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    """The places, and those of the others that have none of them within two rows and
    columns."""
    taken = torch.zeros(1, 1, *shape, device=x.device)
    taken[(0, 0, *_nearest(x, y, shape))] = 1
    taken = F.max_pool2d(taken, 5, 1, 2)[0, 0]
    free = taken[_nearest(more_x, more_y, shape)] == 0
    return torch.cat([x, more_x[free]]), torch.cat([y, more_y[free]])


class _Filter:
    """The matched filter of one band. For any places it gives the signal of a point source,
    the information on its flux, and what the errors of the blurs add to the variance of
    that flux."""

    def __init__(self, record: Record, sign: float) -> None:
        self.kernel, shape = record.kernel, record.target.shape
        signal = sign * _Blur(self.kernel, shape).back(record.data)[0]
        norm = _curvature(_curve(record.weight, self.kernel), self.kernel)[0]
        tiny, least = _tiny(norm), _ROUNDING * float(norm.max())
        ratio = signal / norm.clamp(min=tiny).sqrt()
        self.ratio = torch.where(norm > least, ratio, 0.0)
        maps = [signal, norm.clamp(min=max(least, tiny))]
        if record.misplaced is not None:
            maps.append(record.misplaced[0].clamp(min=tiny).sqrt())
        maps = F.pad(torch.stack(maps)[None], [_NODES] * 4, mode="replicate")[0]
        self.knots, self.device = _knots(maps), _work_device(norm)

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        signal, norm, *wrong = (
            _to(m, self.device, torch.float64)
            for m in _sample(self.knots, x + _NODES, y + _NODES)
        )
        return signal, norm, wrong[0] ** 2 if wrong else torch.zeros_like(norm)

    def tops(self, least: float) -> tuple[Tensor, Tensor]:
        """The places between the cells where the ratio of signal and noise is highest. It
        exceeds ``least`` in the cells next to them."""
        peak = _tops(self.ratio) & (self.ratio > least)
        peak[[0, -1]] = False
        peak[:, [0, -1]] = False
        y, x = (
            _to(p, self.device, torch.float64) for p in torch.nonzero(peak).unbind(1)
        )

        def height(x: Tensor, y: Tensor) -> Tensor:
            signal, norm, _ = self(x, y)
            return signal / norm.sqrt()

        # the top of the parabola through three points along each axis, closer every time
        for side in (1.0, 0.25, 0.0625):
            top, step = height(x, y), []
            for dx, dy in ((side, 0.0), (0.0, side)):
                low, high = (height(x + i * dx, y + i * dy) for i in (-1, 1))
                bend = (2 * top - low - high).clamp(min=1e-30)
                step.append(((high - low) / (2 * bend)).clamp(-1, 1) * side)
            x, y = x + step[0], y + step[1]
        return x, y


class _Counts(NamedTuple):
    """How rare a flux is that a matched filter finds in noise of photons.

    The filter adds up photons, each with the height of the blur where it falls. For few of
    them the sum is not normal: with two photons in the area of a blur, empty fields show 50
    times as many ratios above 5. The saddle point of the cumulants of the sum gives its
    chance (Lugannani & Rice 1980, https://doi.org/10.2307/1426607), here as the ratio of
    normal noise with the same chance. It depends on two numbers only, the flux over the
    photons that the blur collects without the source, and the square root of these. The
    tables are in the first."""

    flux: Tensor  # (T,) log(1 + flux), from zero
    shape: Tensor  # (T,) the ratio of a large flux, for that of normal noise
    shift: Tensor  # (T,) what is added to it, times shape and the root of the photons

    @classmethod
    def of(cls, kernel: Tensor) -> _Counts:
        """The tables of a blur, of any shape. Its sum should be one."""
        k = kernel.flatten()
        square = (k**2).sum()
        each = k / square  # the part of a photon in every cell that the flux counts
        t, sums = torch.linspace(0, 40, 257, dtype=k.dtype, device=k.device)[1:], []
        t = t / each.max()
        for some in t.split(16):
            x = some[:, None] * each
            more = torch.expm1(x)
            sums.append(
                torch.stack(
                    [
                        (k * more).sum(1),
                        square * (more - x).sum(1),
                        (k * each * (more + 1)).sum(1),
                    ]
                )
            )
        flux, kept, spread = torch.cat(sums, 1)
        gain = 2 * (t * flux - kept)
        shift = torch.log(t**2 * spread / gain) / (2 * flux)
        first = (k * each**2).sum() / 6  # the limits for no flux
        return cls(
            F.pad(torch.log1p(flux), (1, 0)),
            F.pad(gain.sqrt() / flux, (1, 0), value=1.0),
            torch.cat([first[None], shift]),
        )

    def __call__(self, ratio: Tensor, root: Tensor) -> Tensor:
        """The ratio with the same chance in normal noise, for a flux ``ratio`` times its
        error, where ``root`` is the square root of the photons in the noise."""
        x = torch.log1p((ratio / root).clamp(min=0)).contiguous()
        i = torch.searchsorted(self.flux, x).clamp(1, len(self.flux) - 1)
        low, high = self.flux[i - 1], self.flux[i]
        t = ((x - low) / (high - low)).clamp(max=1)
        shape, shift = (torch.lerp(m[i - 1], m[i], t) for m in self[1:])
        return ratio * shape + shift / (shape * root)


def _sure(
    counts: _Counts | None,
    flux: Tensor,
    variance: Tensor,
    wrong: Tensor,
    photon: Tensor,
) -> Tensor:
    """Signal-to-noise ratios of fluxes, or those of normal noise with the same chance. The
    ``variance`` is taken as that of photons that add the flux ``photon`` each, so where a
    detector adds noise of its own, the ratios come out a little low and never high. What
    the errors of the blurs add, ``wrong``, is taken as normal."""
    total = variance + wrong
    ratio = flux / total.sqrt()
    if counts is None:
        return ratio
    return counts(ratio, total.sqrt() * (total / variance) / photon)


def _stamps(
    knots: Tensor,
    x: Tensor,
    y: Tensor,
    radius: int,
    middles: bool = True,
    shares: Tensor | None = None,
) -> Tensor:
    """Images ``(Q, N, 2 radius + 1, 2 radius + 1)`` of unit point sources, around their
    cells, or around the cell at zero. With the ``shares`` ``(N, Q)`` of the modes, their
    sum ``(1, N, 2 radius + 1, 2 radius + 1)``."""
    side, middle = 2 * radius + 1, knots.shape[-1] // 2
    wide = side + _NODES - 1
    windows = knots.unfold(1, wide, 1).unfold(2, wide, 1)

    def along(p: Tensor) -> tuple[Tensor, Tensor]:
        """The first knot that the cells read along one axis, and the weights ``(N, 1, 1,
        _NODES)`` that they all share, since they lie one cell apart."""
        first = middle - radius + (p.round() if middles else 0) - p
        low = torch.floor(first)
        return low.long() + 1 - _NODES // 2, _spline(first - low)[:, None, None]

    (row, down), (column, across) = along(y), along(x)
    if shares is None:
        near = windows[:, row, column]
    else:
        near = knots.new_zeros(1, len(x), wide, wide)
        for mode, share in zip(windows, shares.T, strict=True):
            near[0].addcmul_(mode[row, column], share[:, None, None])
    half = near.new_zeros(*near.shape[:2], side, wide)
    for k in range(_NODES):
        half.addcmul_(near[:, :, k : k + side], down[..., k])
    out = near.new_zeros(*near.shape[:2], side, side)
    for k in range(_NODES):
        out.addcmul_(half[..., k : k + side], across[..., k])
    return out


def _spread(images: Tensor, share: Tensor, spread: Tensor) -> Tensor:
    """Images ``(Q, N, S, S)`` with the light of each spread by a sum of Gaussians, with
    shares ``(N, G)`` and covariances ``(N, G, 2, 2)`` in cells."""
    side, out = images.shape[-1], torch.zeros_like(images)
    size = _fast_len(2 * side)  # what comes in around the edge is from far out
    kind = {"dtype": images.dtype, "device": images.device}
    v = torch.fft.fftfreq(size, **kind)[:, None]
    u = torch.fft.rfftfreq(size, **kind)
    form = torch.stack([u * u + 0 * v, 2 * u * v, v * v + 0 * u]) * -2 * math.pi**2
    some = _CHUNK // (share.shape[1] * form[0].numel()) + 1
    for j in torch.arange(len(share), device=images.device).split(some):
        wide = spread[j][..., [0, 0, 1], [0, 1, 1]]  # (n, G, 3)
        gain = torch.einsum("ngk,kvu->ngvu", wide, form).exp()
        gain = torch.einsum("ng,ngvu->nvu", share[j], gain)
        seen = torch.fft.rfft2(images[:, j], s=(size, size)) * gain
        out[:, j] = torch.fft.irfft2(seen, s=(size, size))[..., :side, :side]
    return out


def _holds(share: Tensor, spread: Tensor, part: Tensor | float) -> Tensor:
    """The radii ``(N,)`` that hold this part of the light of some shapes, along the major
    axis of the widest of their Gaussians."""
    across = spread.diagonal(dim1=-2, dim2=-1).sum(-1)
    size = across / 2 + ((across / 2) ** 2 - torch.linalg.det(spread)).clamp(0).sqrt()
    low, high = size.new_zeros(len(size)), 40 * size.amax(1).sqrt()
    for _ in range(40):
        middle = (low + high) / 2
        out = torch.exp(-(middle[:, None] ** 2) / (2 * size).clamp(min=_tiny(size)))
        less = (share * out).sum(1) > 1 - part
        low, high = torch.where(less, middle, low), torch.where(less, high, middle)
    return high


def _products(a: Tensor, b: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Sums ``(M, M)`` over a map of the products of every image of ``a`` with every one of
    ``b``. Both are ``(Q, M, S, S)``, and the first cell of image ``m`` lies at
    ``x[m], y[m]``.

    What the images have in one square of the map are the rows of two small matrices, and
    the sums over the square are their product. With sides of a third of an image, few
    cells of the squares lie beyond the images that reach into them."""
    q, m, s = a.shape[:3]
    side = -(-s // 3)
    wide = (s + 2 * side - 2) // side  # squares along an image
    at = torch.stack((y - y.min(), x - x.min()))
    down, along = (at // side)[..., None] + torch.arange(wide, device=x.device)
    square = down[..., None] * (along.max() + 1) + along[:, None]
    _, of, count = torch.unique(
        square.flatten(), return_inverse=True, return_counts=True
    )
    order, start = of.argsort(), count.cumsum(0) - count
    # a border of zeros around every image, and an empty image after the last
    a, b = (
        F.pad(t.permute(1, 2, 3, 0), (0, 0, 1, 1, 1, 1, 0, 1)).flatten(0, 2)
        for t in (a, b)
    )
    first, span = F.pad(-(at % side), (0, 1)), torch.arange(side, device=x.device)
    rank, out = count.argsort(descending=True), a.new_zeros(m + 1, m + 1)
    while len(rank):  # squares with up to twice as many images go together
        n = int(count[rank[0]])
        some = rank[: _CHUNK // (n * q * side**2) + 1]
        some = some[2 * count[some] >= n]
        rank = rank[len(some) :]
        slot = torch.arange(n, device=x.device)
        part = order[(start[some][:, None] + slot).clamp(max=len(order) - 1)]
        i = torch.where(slot < count[some][:, None], part // wide**2, m)
        step = torch.stack((part // wide % wide, part % wide)) * side + first[:, i]
        v, u = (step[..., None] + span).clamp(-1, s) + 1
        cell = (i[..., None] * (s + 2) + v)[..., None] * (s + 2) + u[..., None, :]
        left, right = (
            t.index_select(0, cell.flatten()).view(*i.shape, -1) for t in (a, b)
        )
        out.index_put_((i[..., None], i[:, None]), left @ right.mT, accumulate=True)
    return out[:m, :m]


def _inverse(matrix: Tensor, rounding: float) -> tuple[Tensor, Tensor]:
    """Inverse of a symmetric matrix that is never negative, and what it says nothing about.

    Directions with less than ``rounding`` times the largest eigenvalue are left out, and
    the unknowns that have a part in them are marked."""
    seen = torch.nonzero(matrix.diagonal() > 0)
    if len(seen) < len(matrix):  # LAPACK can give up on a matrix with many empty rows
        inverse, lost = torch.zeros_like(matrix), matrix.diagonal() <= 0
        if len(seen):
            inverse[seen, seen.T], lost[seen.T] = _inverse(
                matrix[seen, seen.T], rounding
            )
        return inverse, lost
    factor, failed = torch.linalg.cholesky_ex(matrix)
    if not int(failed):
        inverse = torch.cholesky_inverse(factor)
        # the largest row sum bounds the largest eigenvalue, of the matrix and of its inverse
        spans = [float(m.abs().sum(1).max()) for m in (matrix, inverse)]
        if spans[0] * spans[1] * rounding < 1:
            return inverse, torch.zeros_like(matrix[0], dtype=torch.bool)
    size, vectors = torch.linalg.eigh(matrix)
    good = size > rounding * size[-1]
    basis = vectors[:, good] * size[good].rsqrt()
    return basis @ basis.T, (vectors[:, ~good] ** 2).sum(1) > 1e-6


class _Blend(NamedTuple):
    """What the light says about the sources in one part of a field."""

    sources: Tensor  # (M,) those in the part and around it
    own: Tensor  # (M,) which of them lie in the part
    # (M, M) and (M,), or one more: the level comes last
    normal: Tensor
    right: Tensor

    def solved(self, rounding: float) -> tuple[Tensor, Tensor]:
        """The covariance of the unknowns, and which of them the light cannot tell: those in
        a combination with less relative information than ``rounding``."""
        # in units of each unknown's own error; directions without data are left out
        unit = self.normal.diagonal().clamp(min=1e-300).rsqrt()
        inverse, lost = _inverse(self.normal * unit[:, None] * unit, rounding)
        return inverse * unit[:, None] * unit, lost

    def needed(
        self,
        covariance: Tensor,
        lost: Tensor,
        sure: Callable[[Tensor, Tensor], Tensor],
        snr: float,
        sign: float,
        rounding: float,
    ) -> Tensor:
        """Which sources ``(M,)`` reach ``snr`` beside the others that do, from what
        :meth:`solved` gives. The faintest one goes first, and leaves its light to the
        others. See :meth:`_Field.needed`."""
        count = len(self.sources)
        there = torch.ones_like(lost)
        alone = sign * self.right / self.normal.diagonal().clamp(min=1e-300).sqrt()
        # without one of two that the light cannot tell apart, it tells the other
        while bool(lost[:count].any()):
            there[torch.where(lost, alone, math.inf)[:count].argmin()] = False
            on = (there[:, None] & there).to(self.normal.dtype)
            covariance, lost = self._replace(normal=self.normal * on).solved(rounding)
            covariance, lost = covariance * on, lost & there
        flux, there = (covariance @ self.right)[:count], there[:count]
        covariance = covariance[:count, :count].clone()
        while bool(there.any()):
            ratio = sure(sign * flux, covariance.diagonal())
            ratio = torch.where(there, ratio, math.inf)
            k = int(ratio.argmin())
            if float(ratio[k]) >= snr:
                break
            there[k] = False
            row = covariance[k].clone()
            share = row / row[k]
            flux = flux - share * flux[k]
            covariance.addr_(share, row, alpha=-1)
        return there


class _Field(NamedTuple):
    """The sums of one band and some sources in them, all in cells. It is solved in square
    parts, each with every source within two radii of it."""

    data: Tensor  # (Q, H, W)
    weight: Tensor  # (Q, Q, H, W)
    kernel: Tensor  # (Q, K, K)
    x: Tensor  # (N,)
    y: Tensor  # (N,)
    wrong: Tensor  # (N,) what the errors of the blurs add to the variances
    # To judge whether a source is there: what a photon adds to its signal, and the share of
    # the information on it that the light in the noise leaves.
    photon: Tensor  # (N,)
    share: Tensor  # (N,)
    radius: int  # how far from its centre a source counts
    side: int  # of a part
    # whether every part has a level of its own, or every source ("own")
    background: bool | str
    # A combination of sources with less relative information than this has none.
    rounding: float
    # Shares (N, G) and covariances (N, G, 2, 2) of the Gaussians that sources consist of.
    spread: tuple[Tensor, Tensor] | None = None
    counts: _Counts | None = None  # the chance of photons, if they are the noise

    def _images(self, knots: Tensor, j: Tensor) -> Tensor:
        """The blurred images ``(Q, M, S, S)`` of some sources of unit flux."""
        points = _stamps(knots, self.x[j], self.y[j], self.radius)
        if self.spread is None:
            return points
        return _spread(points, *(p[j] for p in self.spread))

    def blends(self, gone: Tensor | None = None) -> Iterator[_Blend]:
        """The parts with sources in them, one after the other. With the places ``(2, G)`` of
        sources that were in the field, only the parts that saw one of these."""
        kernel, x, y = self[2:5]
        data, weight = self.data.flatten(1), self.weight.flatten(2)
        radius, tile, background = self.radius, self.side, self.background
        device, dtype = x.device, torch.float64
        h, w = self.data.shape[-2:]
        modes, knots, uniform = kernel.shape[0], _knots(kernel), kernel.sum((1, 2))
        side = 2 * radius + 1
        span = torch.arange(-radius, radius + 1, device=device)
        oy, ox = (v.reshape(-1) for v in torch.meshgrid(span, span, indexing="ij"))
        cx, cy = (torch.nan_to_num(v, nan=-1.0).round().long() for v in (x, y))
        seen = torch.nonzero((cx >= 0) & (cy >= 0) & (cx < w) & (cy < h))[:, 0]
        seen = seen[torch.argsort(cx[seen])]
        for ty in range(0, h, tile):
            low, high = ty - 2 * radius, ty + tile + 2 * radius
            row = seen[(cy[seen] >= low) & (cy[seen] < high)]
            for tx in range(0, w, tile):
                ends = torch.tensor(
                    [tx - 2 * radius, tx + tile + 2 * radius], device=device
                )
                if gone is not None:
                    near = (gone[0] >= ends[0]) & (gone[0] < ends[1])
                    if not bool((near & (gone[1] >= low) & (gone[1] < high)).any()):
                        continue
                start, stop = torch.searchsorted(cx[row], ends).tolist()
                j = row[start:stop]
                jx, jy, m = cx[j], cy[j], j.numel()
                own = (jx >= tx) & (jx < tx + tile) & (jy >= ty) & (jy < ty + tile)
                if not bool(own.any()):
                    continue
                # the sources of the tile and its surroundings, in the cells around each
                gx, gy = jx[:, None] + ox, jy[:, None] + oy
                on = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
                gx, gy = gx.clamp(0, w - 1), gy.clamp(0, h - 1)
                cell = gy * w + gx
                shape = self._images(knots, j).flatten(2) * on
                seen_by, held = torch.zeros_like(shape), torch.zeros_like(shape[0])
                for q, iv in enumerate(weight):  # all modes at once take much memory
                    iv = iv[:, cell]
                    seen_by[q] = (iv * shape).sum(0)
                    if background:
                        held += uniform[q] * torch.einsum("p,pjc->jc", uniform, iv)
                size = m + (m if background == "own" else int(background))
                normal = torch.zeros(size, size, dtype=dtype, device=device)
                right = torch.zeros(size, dtype=dtype, device=device)
                light = data[:, cell]
                right[:m] = (shape * light).sum((0, 2))
                a, b = (t.view(modes, m, side, side) for t in (seen_by, shape))
                normal[:m, :m] = _products(a, b, jx, jy)
                if background:  # every cell belongs to the nearest source and its level
                    x0, x1 = max(0, tx - 3 * radius), min(w, tx + tile + 3 * radius + 1)
                    y0, y1 = max(0, ty - 3 * radius), min(h, ty + tile + 3 * radius + 1)
                    cell = (gy - y0) * (x1 - x0) + gx - x0  # in the box of the part
                    of = torch.arange(m, device=device)[:, None].expand_as(cell)
                    apart = (gx - x[j][:, None]) ** 2 + (gy - y[j][:, None]) ** 2
                    touch = shape[0] != 0
                    if background is True:
                        # further out, light of sources that are not among these would go
                        # into the level of all
                        touch &= (gx - tx >= -radius) & (gx - tx < tile + radius)
                        touch &= (gy - ty >= -radius) & (gy - ty < tile + radius)
                    least = apart.new_full(((y1 - y0) * (x1 - x0),), math.inf)
                    least.scatter_reduce_(0, cell[touch], apart[touch], "amin")
                    first = touch & (apart <= least[cell])
                    owner = torch.zeros_like(least, dtype=torch.long)
                    owner.scatter_reduce_(
                        0, cell[first], of[first], "amin", include_self=False
                    )
                    mine = first & (owner[cell] == of)
                    level = of[:, 0] * (background == "own")
                    light, common = (
                        torch.einsum("q,qjc->jc", uniform, t) for t in (light, seen_by)
                    )
                    right[m:].index_add_(0, level, (light * mine).sum(1))
                    normal[:m, m:].scatter_add_(1, level[owner[cell]], common * touch)
                    normal[m:, :m] = normal[:m, m:].mT
                    normal[m:, m:].index_put_(
                        (level, level), (held * mine).sum(1), accumulate=True
                    )
                yield _Blend(j, own, normal, right)

    def light(self, flux: Tensor) -> Tensor:
        """The image ``(H, W)`` of the sources with these fluxes."""
        h, w = self.data.shape[-2:]
        knots, out = _knots(self.kernel[:1]), self.data.new_zeros(h * w)
        span = torch.arange(-self.radius, self.radius + 1, device=flux.device)
        inside = (self.x > -0.5) & (self.x < w - 0.5)  # false for NaN
        inside &= (self.y > -0.5) & (self.y < h - 0.5)
        for j in torch.nonzero(inside)[:, 0].split(_CHUNK // len(span) ** 2 + 1):
            x, y = self.x[j], self.y[j]
            gx = x.round().long()[:, None, None] + span
            gy = y.round().long()[:, None, None] + span[:, None]
            on = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
            image = self._images(knots, j)[0] * flux[j, None, None]
            out.index_add_(0, (gy * w + gx)[on], image[on])
        return out.view(h, w)

    def solved(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Fluxes, errors and covariance (index pairs and values)."""
        flux = torch.zeros_like(self.x)
        error = torch.full_like(flux, math.inf)
        pairs = [torch.zeros(2, 0, dtype=torch.long, device=flux.device)]
        values = [flux[:0]]
        for blend in self.blends():
            covariance, lost = blend.solved(self.rounding)
            spread = covariance.diagonal().clamp(min=0).sqrt()
            j, q = blend.sources, torch.nonzero(blend.own)[:, 0]
            flux[j[q]] = (covariance @ blend.right)[q]
            error[j[q]] = torch.where(lost, math.inf, spread)[q]
            pairs.append(
                torch.stack([j[q].repeat_interleave(len(j)), j.repeat(len(q))])
            )
            values.append(covariance[q, : len(j)].reshape(-1))
        error, pair = (error**2 + self.wrong).sqrt(), torch.cat(pairs, 1)
        mine = torch.where(pair[0] == pair[1], self.wrong[pair[0]], 0)
        return flux, error, pair, torch.cat(values) + mine

    def _judge(self, blend: _Blend, sign: float) -> Callable[[Tensor, Tensor], Tensor]:
        """What gives the signal-to-noise ratios of the sources of ``blend``, from their
        fluxes and the variances of these.

        The question is whether the light would be the same without a source. So the photons
        of all other light in its area are noise, and its own are not. What a source sees of
        the other light is the flux that it would have alone, less the one that it has."""
        j, wrong = blend.sources, self.wrong[blend.sources]
        norm = blend.normal.diagonal()[: len(j)].clamp(min=1e-300)
        alone = sign * blend.right[: len(j)] / norm
        photon, share = self.photon[j], self.share[j]

        def sure(flux: Tensor, variance: Tensor) -> Tensor:
            others = 1 + photon * (alone - flux).clamp(min=0)
            variance = variance.clamp(min=1e-300) * share * others
            return _sure(self.counts, flux, variance, wrong, photon * share / norm)

        return sure

    def needed(self, snr: float, sign: float) -> tuple[Tensor, Tensor, Tensor]:
        """Which sources reach ``snr`` beside the others that do, brightest first, and their
        fluxes and signal-to-noise ratios there. ``sign`` is -1 for missing sources."""
        there = torch.ones(len(self.x), dtype=torch.bool, device=self.x.device)
        flux, ratio = torch.zeros_like(self.x), torch.zeros_like(self.x)
        cells, left = torch.stack((self.x, self.y)).round(), None
        while True:
            stay = torch.nonzero(there)[:, 0]
            rows = ("x", "y", "wrong", "photon", "share")
            now = self._replace(**{k: getattr(self, k)[stay] for k in rows})
            gone = torch.zeros_like(there)
            for blend in now.blends(left):  # in the others nothing has changed
                j, own = stay[blend.sources], blend.own
                covariance, lost = blend.solved(self.rounding)
                light = (covariance @ blend.right)[: len(j)]
                sure = now._judge(blend, sign)
                beside = sure(sign * light, covariance.diagonal()[: len(j)])
                beside = torch.where(lost[: len(j)], 0.0, beside)
                flux[j[own]], ratio[j[own]] = light[own], beside[own]
                if bool((beside[own] < snr).any()):
                    rest = (sure, snr, sign, self.rounding)
                    gone[j[own & ~blend.needed(covariance, lost, *rest)]] = True
            if not bool((ratio[there] < snr).any()):
                break
            if not bool(gone.any()):  # two parts do not agree about their border
                gone[torch.where(there, ratio, math.inf).argmin()] = True
            there, left = there & ~gone, cells[:, gone]
        order = torch.argsort(torch.where(there, ratio, -math.inf), descending=True)
        order = order[: int(there.sum())]
        return order, flux[order], ratio[order]


# ------------------------------------------------------------------ joining and matching
def _join(target: Target, parts: Sequence[tuple[int, Record]]) -> Record:
    """One record from several with signs, over the union of their bands and kernels."""
    kernels: dict[str, Tensor] = {}
    count: dict[str, int] = {}
    noise: dict[str, list[tuple[Tensor, Tensor]]] = {}
    wrong: dict[str, list[tuple[Tensor, Tensor]]] = {}
    grain: dict[str, list[tuple[Tensor, Tensor]]] = {}
    passband: dict[str, tuple[float, float] | None] = {}
    moved = []
    for sign, r in parts:
        for i, name in enumerate(r.own):
            said = None if r.passband is None else r.passband[i]
            passband[name] = passband.get(name) or said
            own = r.kernel[i, : _modes(r.kernel[i])]
            kernels[name], share = _span(kernels.get(name, own), own)
            count[name] = count.get(name, 0) + sign * r.count[i]
            total = sign * r.weight[i, 0, 0].sum()
            noise.setdefault(name, []).append((total, r._noise_or_zeros()[i]))
            moved.append((name, sign, share, r.data[i], r.weight[i]))
            if any(r.misplaced is not None for _, r in parts):
                own = r.data[i, 0] * 0 if r.misplaced is None else r.misplaced[i]
                wrong.setdefault(name, []).append((total, own))
            if any(r.grain is not None for _, r in parts):
                own = r._grains()[i].expand(2, *target.shape)
                grain.setdefault(name, []).append((total, own))
    if not kernels:
        return parts[0][1]
    modes = max(len(k) for k in kernels.values())
    size = max(k.shape[-1] for k in kernels.values())
    like = parts[0][1].data
    data = like.new_zeros(len(kernels), modes, *target.shape)
    weight = like.new_zeros(len(kernels), modes, modes, *target.shape)
    kernel = like.new_zeros(len(kernels), modes, size, size)
    names = tuple(kernels)
    for b, k in enumerate(kernels.values()):
        kernel[b, : len(k)] = _grow(k, size)
    for name, sign, share, d, w in moved:
        b, (p, q) = names.index(name), share.shape
        data[b, :q] += sign * torch.einsum("pq,pyx->qyx", share, d[:p])
        part = torch.einsum("pq,pryx,rs->qsyx", share, w[:p, :p], share)
        weight[b, :q, :q] += sign * part
    typical = torch.stack([_mean(noise[b]) for b in names])
    counts = tuple(count[b] for b in names)
    # records about one sky hold the same kernels, so their sum is about it too
    about = parts[0][1].about
    for _, r in parts:
        same = r.own == names and torch.equal(r.kernel, kernel)
        if about is None or r.about is None or not same:
            about = None
        elif not torch.equal(r.about, about):
            about = None
    more, ends = (
        torch.stack([_mean(rows[b]) for b in names]).clamp(min=0) if rows else None
        for rows in (wrong, grain)
    )
    said = tuple(passband[b] for b in names)
    return Record(
        target, names, data, weight, kernel, counts, typical, about, more, said, ends
    )


def _nested(parts: Iterable[Record]) -> Record:
    """One record from those of bands with cells of different width."""
    found = None
    for part in sorted(parts, key=lambda r: _pitch(r.target), reverse=True):
        found = replace(part, wider=found)
    if found is None:
        raise ValueError("no record")
    return found


def _mean(rows: Sequence[tuple[Tensor, Tensor]]) -> Tensor:
    """The weighted mean of rows with their weights, or the plain mean if no weight is left."""
    weight, values = (torch.stack(m) for m in zip(*rows, strict=True))
    if not bool(weight.sum() > 0):
        return values.mean(0)
    return torch.tensordot(weight, values, 1) / weight.sum()


def _another_blur(band: str) -> ValueError:
    return ValueError(
        f"the sky of {band} holds another blur; gather this exposure too, with an "
        "empty mask if its values must not count"
    )


def _maps(sky: Sky, target: Target, band: str, kernel: Tensor) -> Tensor:
    """The sky of ``band`` through the kernels ``(Q, K, K)`` of an exposure or a record."""
    sky = sky._home(band)
    if sky.target != target:
        raise ValueError("the sky is on another target")
    maps = sky[band]
    if sky.kernel is None:
        if maps.shape[0] < kernel.shape[0]:
            raise ValueError(f"the sky of {band} has fewer modes than the blur")
        return maps[: kernel.shape[0]]
    own = sky.kernel[_index(sky.own, band)]
    own = own[: _modes(own)]
    q = _modes(kernel)
    known, share = _span(own, _to(kernel[:q], own.device, own.dtype))
    if len(known) > len(own):
        raise _another_blur(band)
    maps = torch.einsum(
        "pq,qyx->pyx", _to(share, maps.device, maps.dtype), maps[: len(own)]
    )
    return F.pad(maps, (0, 0, 0, 0, 0, kernel.shape[0] - q))


def _matching(record: Record, sky: Sky) -> Tensor:
    """The mean of ``sky`` for the own bands of ``record``, ``(B, Q, H, W)``."""
    each = [
        _maps(sky, record.target, band, kernel)
        for band, kernel in zip(record.own, record.kernel, strict=True)
    ]
    return torch.stack(each) if each else record.data


# ------------------------------------------------------------------ sky and exposures
class _Piece(NamedTuple):
    """Some of the values of an exposure that lie on the target."""

    v: Tensor  # (N,) detector rows, on the exposure's device
    u: Tensor  # (N,) detector columns
    x: Tensor  # (N,) positions on the target, float64
    y: Tensor
    c: Tensor  # (Q, N) coefficients of the kernels


def _pieces(exposure: Exposure, target: Target, keep: Tensor) -> Iterator[_Piece]:
    """The values ``keep`` marks, with their positions, a bounded number at a time."""
    device, frame, wcs = _work_device(keep), target.wcs, _as_wcs(exposure.wcs)
    image = (int(keep.shape[0]), int(keep.shape[1]))
    rows, columns = _window(wcs, frame, image, target.shape, device)
    for part in torch.nonzero(keep[rows, columns]).split(_CHUNK):
        v, u = part[:, 0] + rows.start, part[:, 1] + columns.start
        x, y = _place(wcs, frame, _to(u, device), _to(v, device))
        on = _inside(x, y, target.shape)
        here = _to(on, keep.device)
        v, u = v[here], u[here]
        dtype = exposure.data.dtype
        c = exposure.response._coefficients(u.to(dtype), v.to(dtype)).T
        yield _Piece(v, u, x[on], y[on], c)


def predict(sky: Sky, exposure: Exposure) -> Tensor:
    """What ``exposure`` would record of ``sky``, without noise, on its own pixels.

    A pixel that lies outside the sky's target is NaN. The result is differentiable in
    ``sky.mean``, and in the pointing when ``exposure.wcs`` is an object that is.
    """
    sky = sky._home(exposure.band)
    maps = _maps(sky, sky.target, exposure.band, _kernel(exposure, sky.target))
    dtype = torch.promote_types(maps.dtype, exposure.data.dtype)
    knots = _knots(maps)
    out = maps.new_full(exposure.data.shape, math.nan, dtype=dtype)
    everywhere = torch.ones_like(exposure.data, dtype=torch.bool)
    for p in _pieces(exposure, sky.target, everywhere):
        taps = _taps(p.x, p.y, sky.target.shape[1], _spline, knots)
        out = out.index_put((p.v, p.u), (_read(knots, taps) * p.c).sum(0))
    return out


def _own_cells(first: Exposure, target: Target) -> Target:
    """The cells for a band, by the blur of an exposure of it."""
    if isinstance(first.response.psf, Tensor):  # it is made for the cells of the target
        return target
    # The blur is at least about as wide as a pixel, so cells of this width show how wide.
    pixel = float(_cells(first, target).det().abs().sqrt())
    trial = 2 ** max(0, math.floor(math.log2(pixel)))
    k = _kernel(first, _doubled(target, trial))[0].double()
    fwhm = trial * float(
        (k.sum() ** 2 / (k**2).sum() * 2 * math.log(2) / math.pi).sqrt()
    )
    times = min(fwhm / _ACROSS, min(target.shape) / _ALONG)
    level = max(0, math.floor(math.log2(max(times, 1.0))))
    return _doubled(target, 2**level) if level else target


def gather(
    exposures: Iterable[Exposure],
    target: Target,
    *,
    sky: Sky | None = None,
    wider: bool = True,
) -> Record:
    """Everything the exposures say about the sky, on ``target``.

    Exposures are read one at a time, so a generator that opens files keeps one in
    memory. The first of a band sets the precision of its sums. Values outside the target
    are left out. Exposures of one band may have different blurs, for example because the
    telescope rolled: the record then holds the few kernels that make up all of them. An
    exposure whose mask is empty adds its blur and nothing else, so that a sky from this
    record can predict it.

    Args:
        exposures: any number, of one or several bands.
        target: the grid, for example from :func:`torchsky.map.plan`. Its cells must
            sample the blur (see :meth:`Record.read_error`), and it should reach beyond
            the area of interest by half the kernel's width.
        sky: a current estimate. What it leaves is then summed, and the estimate added
            back. The record means the same, but the error of sharing a value between
            cells acts only on the difference from this sky. A solve is also steady
            beside holes in the data, such as the core of a saturated star, and beside
            pixels that weigh much less than their neighbours.
        wider: whether a band may have cells 2, 4, 8 ... times as wide as those of the
            target, as long as eight of them lie across the blur of its first exposure. The
            sums, the solves and the reads of a blurry band then cost far less, and mean the
            same. With a ``sky``, the bands have the cells that they have there.
    """
    sums: dict[str, _Sums] = {}
    for e in exposures:
        if e.band not in sums:
            if sky is not None:
                home = sky._home(e.band).target
            else:
                home = _own_cells(e, target) if wider else target
            sums[e.band] = _Sums(e, home, sky)
        sums[e.band].add(e)
    if not sums:
        raise ValueError("gather needs at least one exposure")
    if sky is not None and sky.target != target:
        raise ValueError("the sky is on another target")
    parts: dict[int, list[tuple[int, Record]]] = {}
    for band, s in sums.items():
        level = _doublings(s.target, target)
        parts.setdefault(level, []).append((1, s.record(band)))
    found = [_join(some[0][1].target, some) for some in parts.values()]
    if sky is not None:
        for k, part in enumerate(found):
            about = _matching(part, sky)
            held = _times(part.weight, about)
            found[k] = replace(part, data=part.data + held, about=about)
    if 0 not in parts:  # no band has the cells of the target
        like = found[0].data.new_zeros
        nothing = (
            like(0, 1, *target.shape),
            like(0, 1, 1, *target.shape),
            like(0, 1, 1, 1),
        )
        found.append(Record(target, (), *nothing, (), passband=()))
    return _nested(found)


def _pairs(n: int) -> list[tuple[int, int]]:
    """The entries of a symmetric matrix of ``n`` modes, each once."""
    return [(i, j) for i in range(n) for j in range(i, n)]


def _on_kernels(share: Tensor, pairs: list[tuple[int, int]]) -> Tensor:
    """The matrix that writes sums over modes ``share @ kernels`` as sums over the kernels:
    first the data, then the weights, in the order of :func:`_pairs` and of ``pairs``."""
    a, b = (list(m) for m in zip(*_pairs(len(share)), strict=True))
    i, j = (list(m) for m in zip(*pairs, strict=True))
    both = share[a][:, i] * share[b][:, j] + share[b][:, i] * share[a][:, j]
    once = torch.tensor([m == n for m, n in zip(a, b, strict=True)], device=both.device)
    return torch.block_diag(share, torch.where(once[:, None], both / 2, both)).mT


class _Sums:
    """The sums of one band while its exposures come in."""

    def __init__(self, first: Exposure, target: Target, sky: Sky | None) -> None:
        self.target, self.like, self.sky = target, first.data, None
        self.kernel = _kernel(first, target)
        sky = None if sky is None else sky._home(first.band)
        if sky is not None and sky.kernel is not None:
            own = sky.kernel[_index(sky.own, first.band)]
            self.kernel = _to(own[: _modes(own)], self.like.device, self.like.dtype)
        if sky is not None:
            maps = _maps(sky, target, first.band, self.kernel)
            self.sky = _knots(_to(maps, self.like.device, self.like.dtype))
        self.data: list[Tensor] = []
        self.weight: dict[tuple[int, int], Tensor] = {}
        self.noise: list[tuple[Tensor, Tensor]] = []
        self.count, self.passband = 0, first.passband

    def _empty(self) -> Tensor:
        return self.like.new_zeros(self.target.shape)

    def add(self, e: Exposure) -> None:
        if e.data.dtype != self.like.dtype:
            data, variance = (
                _to(v, v.device, self.like.dtype) for v in (e.data, e.variance)
            )
            e = replace(e, data=data, variance=variance)
        kernel, share = _span(self.kernel, _kernel(e, self.target))
        if self.sky is not None and len(kernel) > len(self.kernel):
            raise _another_blur(e.band)
        self.kernel, q = kernel, len(kernel)
        self.data += [self._empty() for _ in range(q - len(self.data))]
        for pair in _pairs(q):
            if pair not in self.weight:
                self.weight[pair] = self._empty()
        width, seen, total = self.target.shape[1], False, self.like.new_zeros(())
        # An exposure often has one mode where its band has many kernels. Its values are then
        # read and summed in its own modes, and whole maps are written on the kernels.
        few, pairs = len(share) < q, list(self.weight)
        maps = [*self.data, *self.weight.values()]
        if few:
            write, pairs = _on_kernels(share, pairs), _pairs(len(share))
        # Leaning shares are less exact, so they are only for what a sky in hand leaves.
        sides = None if self.sky is None else _sides(e, self.target)
        for p in _pieces(e, self.target, e.keep):
            if not p.v.numel():
                continue
            seen = True
            d, iv = e.data[p.v, p.u], 1 / e.variance[p.v, p.u]
            if not bool(torch.isfinite(iv**2).all()):
                raise ValueError(
                    f"the inverse of a variance of {e.band} is out of the range of "
                    f"{iv.dtype}; use another unit"
                )
            c = p.c if few else share.mT @ p.c
            if self.sky is not None:
                box, taps = _box(_taps(p.x, p.y, width, _spline, self.sky))
                sky = self.sky[:, box[0], box[1]]
                if few:
                    sky = torch.einsum("pq,qyx->pyx", share, sky)
                d = d - (_read(sky, taps) * c).sum(0)
            values = [iv * d * a for a in c] + [iv * c[i] * c[j] for i, j in pairs]
            ways: list[Callable[[Tensor], Tensor]] = [_cubic, _cubic]
            if sides is not None:
                level = [self._level(side, p) for side in sides]
                ways = [
                    partial(_leaning, low=level[k], high=level[k + 1]) for k in (0, 2)
                ]
            taps = _taps(p.x, p.y, width, ways[0], e.data, ways[1])
            if not few:
                _add([m.view(-1) for m in maps], values, taps)
            else:
                box, taps = _box(taps)
                shape = box[0].stop - box[0].start, taps.width
                own = [d.new_zeros(shape[0] * shape[1]) for _ in values]
                _add(own, values, taps)
                sums = torch.stack(own)
                for out, row in zip(maps, write, strict=True):
                    out[box] += (row @ sums).view(shape)
            total = total + iv.sum()
        self.count += int(seen)
        self.noise.append((total, _noise(e, self.target)))
        self.passband = self.passband or e.passband

    def _level(self, side: _Side, p: _Piece) -> Tensor:
        """What the pixels of a piece find on one side. Nothing comes from beyond the edge of
        the target, so that is a hole too."""
        on = torch.ones_like(p.x, dtype=torch.bool)
        for dx, dy in (side.low, side.high):
            on = on & _inside(p.x + dx, p.y + dy, self.target.shape)
        return _to(side.level[p.v, p.u], on.device) * on

    def record(self, band: str) -> Record:
        q, shape = len(self.kernel), self.target.shape
        data = torch.stack(self.data)[None]
        order = [(min(i, j), max(i, j)) for i in range(q) for j in range(q)]
        weight = torch.stack([self.weight[pair] for pair in order])
        weight = weight.view(1, q, q, *shape)
        return Record(
            self.target,
            (band,),
            data,
            weight,
            self.kernel[None],
            (self.count,),
            _mean(self.noise)[None],
            passband=(self.passband,),
        )


# ------------------------------------------------------------------ record to sky
Prior = Callable[
    [Record],
    tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor, tuple[Tensor, ...]],
]


def _asked(
    record: Record, bands: Mapping[str, tuple[float, float]] | Iterable[str]
) -> Record:
    """The record with bands that no exposure has seen. Each is like the band next to it in
    wavelength, with the same cells, but without a value."""
    listed, seen = passbands(), {}
    for part in record._parts():
        said = part.passband or (None,) * len(part.own)
        seen |= {b: p or listed.get(b) for b, p in zip(part.own, said, strict=True)}
    asked = bands if isinstance(bands, Mapping) else {b: listed.get(b) for b in bands}
    new = {b: p for b, p in asked.items() if b not in seen}
    waves = {b: p[0] for b, p in (seen | new).items() if p}
    if unknown := [b for b in seen | new if b not in waves]:
        raise ValueError(f"no wavelength for {', '.join(unknown)}")

    def apart(one: str, other: str) -> float:
        return abs(math.log(waves[one] / waves[other]))

    beside = {b: min(seen, key=partial(apart, b)) for b in new}
    every = seen | new

    def filled(part: Record) -> Record:
        here = [b for b in new if beside[b] in part.own]
        part = replace(part, passband=tuple(every[b] for b in part.own))
        like = [part.own.index(beside[b]) for b in here]
        return part._with(here, like, [every[b] for b in here])

    return _nested(filled(part) for part in record._parts())


def infer(
    record: Record,
    prior: Prior,
    *,
    bands: Mapping[str, tuple[float, float]] | Iterable[str] = (),
) -> Sky:
    """The sky, given a record and a prior.

    Args:
        record: from :func:`gather`.
        prior: :class:`Positive`, :class:`Around`, or any callable from a record to a
            mean ``(B, Q, H, W)`` and a variance ``(B, H, W)`` or ``None``, and to what
            :class:`Sky` calls ``shared`` if it knows that. It is called for the bands with
            cells of each width by themselves, unless it has a method ``together`` that
            takes them all as a list of records, the finest cells first.
        bands: further bands, which no exposure has seen: their names, or each name with its
            pivot wavelength and width in micron. The prior has to tell their light from the
            other bands, as :class:`~torchsky.experimental.learned.Learned` does. Each has the
            blur of the band next to it in wavelength.
    """
    if bands:
        record = _asked(record, bands)
    parts = [replace(r, wider=None) for r in record._parts() if r.own]
    if together := getattr(prior, "together", None):
        found = together(parts)
    else:
        found = [prior(part) for part in parts]
    sky = None
    for r, (mean, variance, *shared) in reversed(list(zip(parts, found, strict=True))):
        sky = Sky(r.target, r.own, mean, variance, r.kernel, *shared, wider=sky)
    if not record.own:  # no band has the cells of the target
        nothing = record.data, record.data[:, 0], record.kernel
        sky = Sky(record.target, (), *nothing, wider=sky)
    if sky is None:
        raise ValueError("this record has no band")
    return sky


@dataclass(frozen=True)
class Positive:
    """The classic prior: nothing on the sky is negative.

    The image behind the blur is fitted by accelerated projected gradient steps from an
    empty sky. Stopping early is its only smoothing: more ``iterations`` follow the data,
    and then their noise, more closely. It gives no variance.
    """

    iterations: int = 40

    def __call__(self, record: Record) -> tuple[Tensor, None]:
        image = torch.zeros_like(record.data[:, 0])
        for image in self._images(record):
            pass
        return _Blur(record.kernel, record.target.shape)(image), None

    def _images(self, record: Record) -> Iterator[Tensor]:
        """The image ``(B, H, W)`` behind the blur, after every step."""
        d, k = record.data, record.kernel
        # Beside a hole some cells weigh less than nothing, and would reward light without end.
        w = _curve(record.weight, k)
        if record.about is not None:  # the slope at this sky stays exact
            d = d + _times(w - record.weight, record.about)
        blur, wide = (_Blur(m, record.target.shape) for m in (k, k.abs()))
        # row sums of the absolute system bound its largest eigenvalue, so the steps are safe
        bound = wide.back(_times(w.abs(), wide(torch.ones_like(d[:, 0]))))
        bound = bound.amax((-1, -2), keepdim=True).clamp(min=_tiny(bound))
        x = z = torch.zeros_like(d[:, 0])
        a = 1.0
        for _ in range(self.iterations):
            new = (z - blur.back(_times(w, blur(z)) - d) / bound).clamp(min=0)
            b = (1 + math.sqrt(1 + 4 * a * a)) / 2
            x, z, a = new, new + (a - 1) / b * (new - x), b
            yield x


@dataclass(frozen=True, eq=False)
class Around:
    """The prior of a sky already in hand: a learned one, last year's, or a smooth guess.

    The new sky is ``sky + K_q * delta``, where the cells of ``delta`` are independent
    Gaussians whose variance gives ``sky.variance`` after the blur. Its mean is one
    linear system in the record's sums, solved by conjugate gradients. The data speak
    where the sky in hand is unsure, and leave it alone where it is sure or where no
    exposure reaches.

    ``sky.variance`` must be the error that these data can still correct. For a sky
    from other data that is its whole error; for one made from the same exposures it is
    only what was approximated on the way.

    The photon noise of the light in hand counts, as far as the exposures say how much a
    unit of light adds. Gather the record about the best sky so far. The solve is then exact
    but for the change it makes, and a second pass removes most of what is left::

        new = infer(gather(exposures, target, sky=old), Around(old))
        new = infer(gather(exposures, target, sky=new), Around(old))

    The variance that comes back takes the weight as uniform over the width of the blur.
    Further than that from any value, it is that of the sky in hand.

    Args:
        sky: the sky in hand, with its variance.
        iterations: most steps of the solver. It stops by itself where what is left would
            move no point source by more than 3% of its error, mostly after 20 to 140.
    """

    sky: Sky
    iterations: int = 300

    def __call__(self, record: Record) -> tuple[Tensor, Tensor]:
        sky = self.sky._home(record.own[0])
        variance, modes = sky.variance, record.data.shape[1]
        if variance is None:
            raise ValueError("the sky in hand needs a variance")
        record = record._lit(self.sky)
        found = (self._solve(r, variance) for r in record._each())
        means, variances = zip(*found, strict=True)
        means = [F.pad(m, (0, 0, 0, 0, 0, modes - m.shape[1])) for m in means]
        return torch.cat(means), torch.cat(variances)

    def _solve(self, record: Record, variance: Tensor) -> tuple[Tensor, Tensor]:
        """Mean and variance of a record of one band. ``variance`` is that of the sky in
        hand."""
        change, free, ratio = self._change(record, variance)
        change = _Blur(record.kernel, record.target.shape)(change)
        left = free * _left(record.kernel[:, 0], ratio)
        return _matching(record, self.sky) + change, left

    def _change(
        self, record: Record, variance: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The change ``delta`` before the blur, ``(1, H, W)``. Also the variance of its
        cells before the data, and how many times that of the data it is."""
        k, w = record.kernel, record.weight
        rows = [_index(self.sky._home(b).own, b) for b in record.own]
        mean = _matching(record, self.sky)
        here = mean if record.about is None else record.about
        # A mode that no value weighs has no part in the solve, only in the blur of its result.
        on = (w[0] != 0).flatten(1).any(1)
        on[0] = True
        k, curve = k[:, on], _curve(w[:, on][:, :, on], k)
        # The slope at ``here`` is exact. The curvature need not be, but it must not be negative.
        slope = (record.data - _times(w, here))[:, on]
        slope = slope + _times(curve, (here - mean)[:, on])
        width = (k[:, 0] ** 2).sum((-1, -2), keepdim=True)
        v = (variance[rows] / width).clamp(min=_tiny(variance))
        sharp = _curvature(curve, k).clamp(min=0)
        own = 1 / (1 + v * sharp)
        scale = (v * own).sqrt()
        system = _System(k, curve, own, scale, 1 - own)
        change = system.solve(scale * system.blur.back(slope), self.iterations)
        return scale * change, v, v * sharp / width


def _left(kernel: Tensor, ratio: Tensor) -> Tensor:
    """Variance of the blurred sky after the data, for unit variance of its cells.

    ``mean_f |K|^2 / (1 + ratio |K|^2)`` over the frequencies ``f`` of the grid, where
    ``ratio`` ``(B, H, W)`` is the prior variance over that of the data in a cell. Read
    from a table in the logarithm of the ratio, linear to better than 0.1%."""
    n = _fast_len(2 * kernel.shape[-1])
    power = (torch.fft.fft2(kernel, s=(n, n)).abs() ** 2).flatten(1)
    low, high, steps = -12.0, 24.0, 361
    grid = torch.linspace(low, high, steps, dtype=kernel.dtype, device=kernel.device)
    # one entry at a time, because the transform of a wide blur is large
    rows = [torch.stack([(p / (1 + g * p)).mean() for g in grid.exp()]) for p in power]
    table = torch.stack(rows)
    at = (ratio.clamp(min=math.exp(low)).log() - low) / (high - low) * (steps - 1)
    at = at.clamp(0, steps - 1.001).flatten(1)
    i = at.long()
    t = at - i
    value = table.gather(1, i) * (1 - t) + table.gather(1, i + 1) * t
    return value.view_as(ratio)


# ------------------------------------------------------------------ exposures from a sky
def calibrate(
    exposures: Iterable[Exposure],
    sky: Sky,
    *,
    pointing_error: float | None = None,
    gain_error: float | None = None,
    background_error: float = math.inf,
    motion_error: float = 0.0,
    reject: float | None = None,
    reference: bool = False,
) -> tuple[list[Exposure], dict[str, Tensor]]:
    """Fit the pointing, gain and background of each exposure to ``sky``, and correct them.

    Four numbers per exposure, by Gauss-Newton steps until a step is below a tenth of its
    own error. A value further than four standard deviations counts as if it were at that
    distance (Huber). The photon noise of the sky, its stated variance and the light
    that a wrong blur moves add to the noise of a value.

    Only light that stands out of the noise of the exposure says where it points and how
    bright it is. Of the rest nobody knows how much is noise that the sky took from the
    exposures. Such noise would hold each of them where it stands, and one with more noise
    than it states would look brighter in every round.

    With a blur that may be wrong (:attr:`Response.error`), the exposure is what most patches
    of the sky agree on. Each patch is as wide as the kernel of the blur, and has a gain and a
    level of its own beside those of the exposure. So neither a source that has changed nor
    the glow of a very bright star over hundreds of patches sets the numbers alone.

    Args:
        exposures: read one at a time.
        sky: the sky they are compared with.
        pointing_error: standard deviation of the pointing about the header before the fit,
            in arcsec along each axis. ``None`` takes :attr:`Exposure.pointing_error`: it is
            the telescope's own, so there is no other default. The fit starts from the best
            whole cell within three of these. Zero keeps the pointing. A header stays a
            header and a ``WCS`` a ``WCS``; any other object comes back within one that
            moves it.
        gain_error: standard deviation of the gain about one before the fit; zero keeps it.
            ``None`` takes :attr:`Exposure.gain_error`, or lets the gain go free where an
            exposure has none.
        background_error: the same for the background about zero.
        motion_error: how far a star may have moved since the other exposures, as a
            standard deviation in arcsec along each axis. One bright star that moved would
            otherwise take the pointing with it. Every patch then has a shift of its own
            too, and one that goes much further than the others does not pull at them. For
            ``reject``, a shift counts if it is up to that many of these.
        reject: leave out wrong values, such as those that a cosmic ray hit: further than
            this many standard deviations from what the corrected sky and the other
            exposures of the call say about them. A source that all of these show stays,
            though the sky does not know it. So the exposures of a call must see the same
            sky. Look for a source that is there on one date only with a call for each
            date. Values in doubt come back, unless one is so far above: a cosmic ray only
            adds light, and to values side by side, so these stay in doubt together. The
            fit is then made once more, with those that the sky explains. The means over
            squares of the sky are judged by the other exposures too, from the width of the
            blur to that of its kernel. This finds light of which no value stands out, such
            as the wings of a satellite's trail. False light is seldom alone, so beside a
            wrong square half of ``reject`` is enough. Two others or more also tell how much
            exposures differ at a place, as they do in the halo of a very bright star, and
            a square must stand out from that. ``None`` leaves all as it is.
        reference: whether ``sky`` was made without these exposures, and is as bright as
            they should be. Their own sky cannot tell this. It follows a part of their
            noise, so all of them look too bright beside it, and it would lose light in
            every round. The mean gain of the exposures of a band then stays one, so all of
            these belong in one call.

    Returns:
        The corrected exposures, and a table with one entry per exposure: ``dx_arcsec``
        and ``dy_arcsec`` along the axes of the target, ``gain`` and ``background``, each
        with its ``_error``, and ``rejected``, the number of values left out.
    """
    out, rows, left, gains = [], [], [], []
    for e in exposures:
        pointing = e.pointing_error if pointing_error is None else pointing_error
        gain = e.gain_error if gain_error is None else gain_error
        if pointing is None:
            raise ValueError(
                f"how far off may the pointing of {e.band} be? Give its exposures a "
                "pointing_error in arcsec, or calibrate one for all of them"
            )
        known = pointing, math.inf if gain is None else gain, background_error
        names = "pointing_error", "gain_error", "background_error", "motion_error"
        for name, value in zip(names, (*known, motion_error), strict=True):
            if not value >= 0:
                raise ValueError(f"{name} must be zero or more")
        home = sky._home(e.band)
        fixed, row, beside = _calibrate(e, home, known, motion_error, reject)
        gains.append(known[1])
        out.append(fixed)
        rows.append(row)
        if beside is not None:
            left.append(beside)
    if not out:
        raise ValueError("calibrate needs at least one exposure")
    names = ("dx_arcsec", "dy_arcsec", "gain", "background")
    names = (*names, *(f"{n}_error" for n in names))
    table = dict(zip(names, torch.stack(rows, 1), strict=True))
    table["rejected"] = torch.zeros_like(table["gain"])
    if reject is not None:
        for k, (wrong, doubt) in enumerate(_wrong(out, left, sky, reject)):
            out[k] = replace(out[k], mask=out[k]._usable & ~wrong, doubt=doubt)
            table["rejected"][k] = int(wrong.sum())
    if any(gains) and not reference:
        bands, gain = [e.band for e in out], table["gain"]
        table["gain"] = _relative(
            bands, gain, table["gain_error"], gain.new_tensor(gains)
        )
        for k, back in enumerate((gain / table["gain"]).tolist()):
            data, variance = out[k].data * back, out[k].variance * back**2
            photon = out[k].photon * back
            out[k] = replace(out[k], data=data, variance=variance, photon=photon)
    return out, table


def _relative(bands: list[str], gain: Tensor, error: Tensor, known: Tensor) -> Tensor:
    """The gains without what those of a band have in common.

    They are fits to a sky that is too bright or too faint by an unknown factor. ``known``
    is the standard deviation of each about one before the fit, and ``error`` after it. So
    a gain is the mean of one and of what the exposure alone tells of it, and only the
    share of the second loses the factor. The mean of what is left is one."""
    share = 1 - (error / known).where(known > 0, 1) ** 2
    seen = (gain - 1 + share).clamp(min=0)  # the share times what it tells
    left = gain.clone()
    for band in set(bands):
        mine = torch.tensor([b == band for b in bands], device=gain.device)
        factor = seen[mine].sum() / share[mine].sum()
        if factor > 0:
            left[mine] = 1 - share[mine] + seen[mine] / factor
    return left


def _calibrate(
    e: Exposure,
    sky: Sky,
    known: tuple[float, ...],
    motion: float,
    reject: float | None,
) -> tuple[Exposure, Tensor, _Left | None]:
    """One exposure corrected against ``sky``, its row of the table, and, with ``reject``,
    what the sky leaves of its values."""
    target, dtype = sky.target, torch.float64
    kernel = _kernel(e, target)
    maps = _maps(sky, target, e.band, kernel)
    modes, device, pitch = maps.shape[0], _work_device(maps), _pitch(target)
    knots = _knots(maps)
    layers = _with_variances(knots, sky, e, maps, kernel)
    usable, keep = e._usable, e.keep
    pieces = list(_pieces(e, target, keep if reject is None else usable))
    v, u, x, y = (torch.cat([p[i] for p in pieces]) for i in range(4))
    c = _to(torch.cat([p.c for p in pieces], 1), device, dtype)
    sure = _to(keep[v, u], device)
    photon = torch.as_tensor(e.photon, device=e.data.device).expand(e.data.shape)
    d, noise, photon = (
        _to(m[v, u], device, dtype) for m in (e.data, e.variance, photon)
    )
    nothing = f"an exposure of {e.band} has no values on the sky's target"
    if int(sure.sum()) < 8:
        raise ValueError(nothing)
    weight = noise.new_zeros(target.shape)
    weight = weight.index_put(_nearest(x, y, target.shape), 1 / noise, True)
    each, grain, _ = _to(_noise(e, target), device, dtype)
    light, blur = (_to(m[0], device, dtype) for m in (maps, kernel))
    clear = _clear(light, blur, weight, grain / each)
    points, reach = known[0] > 0, int(min(3 * known[0] / pitch, max(target.shape)))
    first = (0.0, 0.0)
    if reach:
        first = _coarse_shift(e, sky, maps * _to(clear, maps.device), reach)
    known = (known[0] / pitch, known[0] / pitch, *known[1:])
    free = torch.tensor([s != 0 for s in known], device=device)
    prior = torch.tensor([1 / s**2 if s else 0.0 for s in known], dtype=dtype)
    prior, p = (
        prior.to(device),
        torch.tensor([*first, 1.0, 0.0], dtype=dtype).to(device),
    )
    start = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=dtype, device=device)
    patches = _Patches.of(x, y, kernel.shape[-1], motion / pitch, e.response.error)

    def look(seen: _Seen, t: Tensor, again: Tensor) -> _Seen:
        """The same once the patches ``again`` have read the sky with their numbers ``t``."""
        mine = again[seen.patch].nonzero()[:, 0]
        shift = t[seen.patch[mine]]
        at_x, at_y = seen.x[mine] + shift[:, 0], seen.y[mine] + shift[:, 1]
        share = seen.share.index_put((mine,), _depth(at_x, at_y, target.shape))
        on = _inside(at_x, at_y, target.shape)
        mine, at_x, at_y = mine[on], at_x[on], at_y[on]
        read = _read_slopes(layers, modes, at_x, at_y, 2)
        light, some = seen.light.clone(), seen.c[:, mine] * seen.clear[mine]
        for i, m in enumerate(read):
            light[i, mine] = (_to(m[:modes], device, dtype) * some).sum(0)
        more = _to(read[0][modes:], device, dtype)
        wrong = more[-1] if e.response.error else more.new_zeros(len(mine))
        return seen._replace(
            unsure=seen.unsure.index_put((mine,), more.sum(0) - wrong),
            wrong=seen.wrong.index_put((mine,), wrong),
            light=light,
            share=share,
            place=torch.where(again[:, None], t, seen.place),
        )

    def moved(seen: _Seen, t: Tensor) -> tuple[_Seen, _Values]:
        """All values with the numbers ``t`` of the patches. A parabola of the light no longer
        holds for some. They read the sky again if their cost could be off by a quarter of
        what makes a step count. With more, a fit could go round in circles, as if every step
        of these saved something."""
        values = seen.at(t)
        far = values.missed() > _WORTH / 4
        if bool(far.any()):
            seen = look(seen, t, far)
            values = seen.at(t)
        return seen, values

    def fit(p: Tensor, own: Tensor, seen: _Seen, among: Tensor) -> tuple[_Fit, _Seen]:
        """The numbers of the least cost, from some of the values.

        The noise of a value is that of the light where the patches are at the start, and then
        where they have settled. The first steps start from squares. They find what robust
        weights would not see."""
        for bold in (True, False):
            seen, stray = seen.judged(p[2], _to(among, device, dtype))
            f, seen = settle(p, own, seen, stray, bold)
            p, own = f.p, f.own
        if not p[2] > 0:
            raise ValueError(f"an exposure of {e.band} does not resemble the sky")
        return f, seen

    def settle(
        p: Tensor,
        own: Tensor,
        seen: _Seen,
        stray: Tensor,
        bold: bool = False,
        alone: bool = False,
    ) -> tuple[_Fit, _Seen]:
        """The numbers of the least cost, or with ``alone`` those of the patches that ``seen``
        holds.

        A step goes to where the parabolas of all patches cost least together. It counts only
        if the values cost less there as well, so no number can go to and fro. A patch for
        which its old place is cheaper stays there. Every parabola is then bent so that it
        meets what the values said. Once the exposure has settled, the patches that still move
        go on alone."""
        t, stiff, still = p + own, torch.ones_like(stray), torch.zeros_like(own)
        about, some = (p, torch.zeros_like(free)) if alone else (start, free)
        values, turns = seen.at(t), _TURNS if alone else 10 * _TURNS

        def aim() -> tuple[_Fit, Tensor]:
            """The numbers of the least cost if the light is straight from here on, and how the
            cost of a patch bends more when it gets stiff."""
            last, step = (p, own), still

            def cost(f: _Fit) -> float:
                step = f.p + f.own - t
                bent = (_dot(curve - normal, step) * step).sum(1) / 2
                each = values.cost(step, values.weight) + patches.price(f.own, stray)
                return float(
                    (each + bent).sum() + ((f.p - about) ** 2 * prior).sum() / 2
                )

            for k in range(_ROUNDS):
                soft = values.soft(step) if k or not bold else 1
                normal, right = values.told(values.weight * soft)
                # Few values say nothing about some ways to go. These can get stiff as well.
                hold = normal + 0.01 * torch.diag_embed(normal.diagonal(dim1=1, dim2=2))
                curve = normal + (stiff - 1)[:, None, None] * hold
                right = right + _dot(curve, t)
                f = patches.agree(normal, curve, right, own, stray, about, prior, some)
                if f is None:
                    raise ValueError(
                        f"the sky of {e.band} has nothing to calibrate against: no light "
                        "in it stands out of the noise of an exposure without a gain_error"
                    )
                if not bool(_moves(f.p - last[0], f.covariance.diagonal().sqrt())):
                    break
                least = cost(f) if k else 0.0
                while k:
                    # Many values that are far off make all rounds go a little the same way.
                    far = f._replace(p=2 * f.p - last[0], own=2 * f.own - last[1])
                    if not (now := cost(far)) < least:
                        break
                    f, least = far, now
                last, step = (f.p, f.own), f.p + f.own - t
            return f, hold

        for _ in range(turns):
            f, hold = aim()
            moves = _moves(f.p + f.own - t, f.error)
            if alone:  # the others have settled
                f = f._replace(own=torch.where(moves[:, None], f.own, own))
            ahead = f.p + f.own
            step = ahead - t
            there, new = moved(seen, ahead) if bool(moves.any()) else (seen, values)
            # a value that leaves the sky on the way counts for neither place
            both = torch.minimum(values.weight, new.weight)
            was, now = values.cost(None, both), new.cost(None, both)
            bent = (_dot(hold, step) * step).sum(1) / 2
            hope = values.cost(step, both) + (stiff - 1) * bent
            more = patches.price(f.own, stray)
            least = was + patches.price(own, stray)
            pulled = (((f.p - start) ** 2 - (p - start) ** 2) * prior).sum() / 2
            saves = (least - hope - more).sum() - pulled
            if not (moves.any() and saves > _WORTH):
                if not bold:
                    return f, seen
                bold = False
                continue
            # What a patch would cost if its own numbers made up for the step. Gain and level
            # are straight, so this needs no other look.
            stay = torch.where(patches.spread(still, stray, False) > 0, t - f.p, 0)
            base, at = (values, t) if patches.motion else (new, ahead)
            stays = base.cost(f.p + stay - at, both) + patches.price(stay, stray)
            held = stays < now + more
            change = torch.where(held, stays, now + more) - least
            fell = bool(change.sum() + pulled < -_WORTH)
            if fell or not bold:
                need = stiff + (now - hope) / bent.clamp(min=_tiny(bent))
                need = torch.minimum(need.maximum(1 + (stiff - 1) / 4), 8 * stiff)
                stiff = torch.where(moves, need, stiff)
            bold = bold and fell
            if not fell:
                continue
            settled = not bool(_moves(f.p - p, f.covariance.diagonal().sqrt()))
            p, own = f.p, torch.where(held[:, None], stay, f.own)
            t, seen, values = ahead, there, new
            if settled and not alone:
                these = moves[:, None]
                f, _ = settle(p, own * these, seen.only(moves), stray, alone=True)
                own = torch.where(these, f.own, own)
            if settled or bool(held.any()):
                t = p + own
                seen, values = moved(seen, t)
        if alone:  # single patches may slide along smooth light, without any say
            return f._replace(p=p, own=own), seen
        raise RuntimeError(
            f"the calibration of an exposure of {e.band} did not settle in {turns} steps"
        )

    def beside(f: _Fit, seen: _Seen, reject: float) -> _Left:
        """What the shifted sky leaves of all values, in the unit of the sky.

        A patch keeps no gain and level of its own here. The other exposures tell whether a
        source has changed or is new, which these would only hide. Its shift counts if a star
        can have moved that far. Else false light has led the patch away, maybe off the sky,
        where nothing tells that this light is false."""
        away, alone = f.own[:, :2], f.alone[:, :2, :2]
        led = (away.abs() > reject * patches.motion).any(-1)[:, None]
        away = away.where(~led, 0)
        usual = patches.motion**2 * torch.eye(2, dtype=dtype, device=device)
        alone = alone.where(~led[..., None], usual)
        t = f.p + F.pad(away, (0, 2))
        seen = seen._replace(data=d, noise=noise, clear=torch.ones_like(d))
        seen = look(seen, t, torch.ones_like(led[:, 0]))
        seen = seen.judged(f.p[2], torch.ones_like(seen.weight))[0]
        values = seen.at(t)
        a, sky = values.design, seen.unsure * f.p[2] ** 2
        # those in doubt may have had no part in the fit, so its error counts
        fitted = ((a @ f.covariance) * a).sum(-1)
        shift = (alone[values.patch] @ a[:, :2, None])[..., 0]
        fitted = fitted + (shift * a[:, :2]).sum(-1)
        on = seen.share > 0
        at, maps = (_to(v[on], v.device), _to(u[on], v.device)), []
        for m, dark in (
            (values.left, 0.0),
            (values.variance - sky + fitted, math.inf),
            (sky, 0.0),
        ):
            m = _to(m[on] / f.p[2] ** (2 if maps else 1), v.device, e.data.dtype)
            maps.append(torch.full_like(e.data, dark).index_put(at, m))
        value, own, shared = maps
        return _Left(value, own, shared, kernel)

    own = p.new_zeros(patches.count, 4)
    seen = _Seen.none(patches, x, y, c, d, noise, photon)
    seen = look(seen, p + own, torch.ones(len(own), dtype=torch.bool, device=device))
    if not bool((seen.share > 0).any()):
        raise ValueError(nothing)
    seen = seen.without(clear[_nearest(x + p[0], y + p[1], target.shape)])
    (f, seen), left = fit(p, own, seen, sure), None
    if reject is not None:
        left = beside(f, seen, reject)
        if e.doubt is not None:
            over = left.value / (left.own + left.shared).sqrt()
            hit = (over > reject) | (usable & torch.isinf(left.own))
            back = usable & e.doubt & ~_Groups(e.doubt).joined(hit)
            if bool(back.any()):
                # some came back, and the middles of stars tell the pointing best
                among = _to((keep | back)[v, u], device)
                f, seen = fit(f.p, f.own, seen, among)
                left = beside(f, seen, reject)
    p, covariance = f.p, f.covariance
    shift_x, shift_y, gain, level = p.tolist()
    fixed = replace(
        e,
        data=(e.data - level) / gain,
        variance=e.variance / gain**2,
        photon=e.photon / gain,
        wcs=_moved(e.wcs, target, (shift_x, shift_y), tuple(e.data.shape))
        if points
        else e.wcs,
        mask=usable,
    )
    unit = torch.tensor([pitch, pitch, 1.0, 1.0], dtype=dtype, device=device)
    return fixed, torch.cat([p * unit, covariance.diagonal().sqrt() * unit]), left


def _dot(matrix: Tensor, vector: Tensor) -> Tensor:
    """The products of matrices ``(N, P, P)`` and vectors ``(N, P)``."""
    return (matrix @ vector[..., None])[..., 0]


def _moves(step: Tensor, error: Tensor) -> Tensor:
    """Which steps ``(..., P)`` are more than nothing beside the errors of what they change."""
    return (step.abs() > 0.1 * error).any(-1)


class _Values(NamedTuple):
    """Some values of an exposure beside the sky, once every patch moved on."""

    patch: Tensor  # (N,) the patch of every value
    left: Tensor  # (N,) what the light leaves of it
    design: Tensor  # (N, 4) what the four numbers do to it
    variance: Tensor
    bent: Tensor  # the most that a parabola misses of the light, in standard deviations
    weight: Tensor  # in a fit
    count: int  # of the patches

    def after(self, step: Tensor | None) -> Tensor:
        """What the light leaves of them after a ``step`` ``(count, 4)`` of the patches, if it
        is straight."""
        if step is None:
            return self.left
        return self.left - (self.design * step[self.patch]).sum(1)

    def soft(self, step: Tensor) -> Tensor:
        """The weight of each beside one that is not far off (Huber), after a ``step``."""
        far = self.after(step).abs() / self.variance.sqrt()
        return _CLIP / far.clamp(min=_CLIP)

    def missed(self) -> Tensor:
        """The most ``(count,)`` by which this makes the costs of the patches wrong."""
        far = self.left.abs() / self.variance.sqrt() + self.bent
        return self.total(far.clamp(max=_CLIP) * self.bent * self.weight)

    def total(self, values: Tensor) -> Tensor:
        """The sums of some ``values`` ``(N, ...)`` over the patches."""
        out = values.new_zeros(self.count, *values.shape[1:])
        return out.index_add_(0, self.patch, values)

    def told(self, weight: Tensor) -> tuple[Tensor, Tensor]:
        """What the values of every patch say about its four numbers by the ``weight`` of each:
        the information ``(count, 4, 4)``, and the way to less cost times this."""
        weight, rows = (weight / self.variance)[:, None], []
        both = torch.cat([self.design, self.left[:, None]], 1)
        for i in range(4):
            sums = self.total(self.design[:, i : i + 1] * weight * both[:, i:])
            rows.append(F.pad(sums, (i, 0)))
        full = torch.stack(rows, 1)
        normal = full[..., :4]
        return normal + normal.triu(1).mT, full[..., 4]

    def cost(self, step: Tensor | None, weight: Tensor) -> Tensor:
        """Half the chi-square ``(count,)`` of the patches after a ``step``, by the
        ``weight`` of each value. For one that is far off it grows only as fast as the
        distance."""
        far = self.after(step).abs() / self.variance.sqrt()
        near = far.clamp(max=_CLIP)
        return self.total(near * (far - near / 2) * weight)


class _Seen(NamedTuple):
    """The values of an exposure, and a parabola of the light that the sky has there, around
    the place where each patch looked last."""

    patch: Tensor  # (N,) the patch of every value
    x: Tensor  # (N,), as everything that follows
    y: Tensor
    c: Tensor  # (Q, N) the coefficients of the blur
    data: Tensor
    noise: Tensor
    photon: Tensor
    clear: Tensor  # one where the light stands out of the noise, and zero elsewhere
    unsure: Tensor  # variance of the light that the sky states
    wrong: Tensor  # and the one that a wrong blur adds
    # (6, N) the light, its slopes along x and y, and the second ones along xx, xy and yy
    light: Tensor
    # their share in a fit. It falls to zero at the border of the sky. If it did not, a star
    # there could swing without end between shifts with and without one value
    share: Tensor
    weight: Tensor  # of the values that take part
    variance: Tensor
    place: Tensor  # (count, 4) the numbers of the patches at their last looks

    @classmethod
    def none(cls, patches: _Patches, *known: Tensor) -> _Seen:
        """Before any look: ``x``, ``y``, ``c``, ``data``, ``noise`` and ``photon``."""
        data = known[3]
        zero, light = torch.zeros_like(data), data.new_zeros(6, len(data))
        place = data.new_zeros(patches.count, 4)
        rest = zero + 1, zero, zero, light, zero, zero, zero, place
        return cls._make([patches.index, *known, *rest])

    def without(self, clear: Tensor) -> _Seen:
        """The same with no other light than where it is ``clear`` ``(N,)``. The rest is taken
        from the data as it is here, and says nothing about the numbers."""
        clear = _to(clear, self.data.device, self.data.dtype)
        rest = self.light[0] * (1 - clear)
        return self._replace(
            data=self.data - rest,
            noise=self.noise + self.photon * rest.clamp(min=0),
            light=self.light * clear,
            clear=clear,
        )

    def only(self, patches: Tensor) -> _Seen:
        """The values of some ``patches`` ``(count,)``."""
        some = patches[self.patch].nonzero()[:, 0]
        return _Seen._make([*(m[..., some] for m in self[:-1]), self.place])

    def judged(self, usual: Tensor, weight: Tensor) -> tuple[_Seen, Tensor]:
        """The same with the variance of all values, and that ``(count,)`` of the light which
        a wrong blur moves into every patch, by the ``weight`` of its values.

        The noise is that of the light with the ``usual`` gain, the one of the exposure. If
        it grew with the gain of a patch, a cosmic ray would make a faint patch bright, then
        drown in the noise of so much light and leave it faint again, without end. It stays
        the same through all steps of a fit, for the same reason."""
        moved, light = usual**2 * self.wrong, (usual * self.light[0]).clamp(min=0)
        variance = self.noise + self.photon * light + usual**2 * self.unsure + moved
        seen, weight = (
            self._replace(weight=weight, variance=variance),
            weight * self.share,
        )
        total = weight.new_zeros(2, len(self.place)).index_add_(
            1, self.patch, torch.stack([weight * moved, weight]) / variance
        )
        return seen, total[0] / total[1].clamp(min=_tiny(total))

    def at(self, t: Tensor) -> _Values:
        """All values beside the sky with the numbers ``t`` ``(count, 4)`` of the patches.

        What the parabola misses is the third order. The light is blurred over a few cells,
        so its slopes of the third order are not above those of the second in units of
        cells."""
        patch, (light, along, across, xx, xy, yy) = self.patch, self.light
        dx, dy = (t - self.place)[patch, :2].unbind(1)
        gain, level = t[patch, 2:].unbind(1)
        lean_x, lean_y = along + xx * dx + xy * dy, across + xy * dx + yy * dy
        light = light + ((along + lean_x) * dx + (across + lean_y) * dy) / 2
        bent = (xx**2 + 2 * xy**2 + yy**2).sqrt() * torch.hypot(dx, dy) ** 3 / 6
        ways = [gain * lean_x, gain * lean_y, light, torch.ones_like(light)]
        return _Values(
            patch,
            self.data - level - gain * light,
            torch.stack(ways, 1),
            self.variance,
            gain.abs() * bent / self.variance.sqrt(),
            self.share * self.weight,
            len(t),
        )


class _Fit(NamedTuple):
    """The numbers of an exposure and of its patches."""

    p: Tensor  # (4,) shift along both axes in cells, gain and level
    own: Tensor  # (count, 4) what those of the patches add to them
    covariance: Tensor  # (4, 4) of the first
    alone: Tensor  # (count, 4, 4) of the others, if the first are known

    @property
    def error(self) -> Tensor:
        """Standard deviations ``(count, 4)`` of the numbers of the patches."""
        return (self.covariance + self.alone).diagonal(0, -2, -1).sqrt()


class _Alone(NamedTuple):
    """The patches once their own numbers are free, and how to find these."""

    curve: Tensor  # (count, 4, 4) how their cost bends with the numbers of the exposure
    about: Tensor  # (count, 4, R) this times the numbers of the least cost
    steps: list[tuple[Tensor, Tensor, Tensor]]

    def own(self, p: Tensor) -> Tensor:
        """Their own numbers ``(count, 4, R)`` if those of the exposure are ``p`` ``(4, R)``."""
        at, out = p.expand_as(self.about), []
        for j, (row, value, share) in reversed([*enumerate(self.steps)]):
            out.append(share[:, None] * (value - (row[:, None] @ at)[:, 0]))
            one = torch.arange(4, device=p.device)[:, None] == j
            at = at + one * out[-1][:, None]
        return torch.stack(out[::-1], 1)


class _Patches(NamedTuple):
    """Patches of the sky, as wide as the kernel of the blur, that vote on an exposure.

    Each of them has a shift, a gain and a level of its own beside those of the exposure. A
    star may have moved, or changed its light. A blur that is wrong makes a source brighter
    or fainter, and moves its light into other patches, where it is a level. These own
    numbers follow Student's law with three degrees of freedom before the fit, by which the
    patches that go further than a distance fall with its cube. So do the stars above a
    proper motion if they fill the space around us evenly. The exposure is then what most
    patches agree on. One of them that goes far does not pull at the rest, and neither do
    hundreds in the glow of one bright star."""

    index: Tensor  # (N,) the patch of every value
    count: int
    motion: float  # standard deviation of an own shift, in cells; zero for none
    change: float  # and that of an own gain

    @classmethod
    def of(
        cls, x: Tensor, y: Tensor, side: int, motion: float, change: float
    ) -> _Patches:
        """The patches of these positions, ``side`` cells wide."""
        row, column = ((at / side).floor().long() for at in (y, x))
        row, column = row - row.min(), column - column.min()
        width = int(column.max()) + 1
        count = (int(row.max()) + 1) * width
        return cls(row * width + column, count, motion, change)

    def spread(self, own: Tensor, stray: Tensor, steps: bool) -> Tensor:
        """Variances ``(count, 4)`` that stand for Student's law about zero where the own
        numbers are: for the steps of a fit, or of what is not known."""
        shift = self.motion**2 + (own[:, :2] ** 2).sum(-1)
        gain, level = self.change**2 + own[:, 2] ** 2, stray + own[:, 3] ** 2
        shift = shift * (self.motion > 0) / (5 if steps else 1)
        gain = gain * (self.change > 0) / (4 if steps else 1)
        level = level * (stray > 0) / (4 if steps else 1)
        return torch.stack([shift, shift, gain, level], 1)

    def price(self, own: Tensor, stray: Tensor) -> Tensor:
        """What Student's law takes ``(count,)`` for these own numbers, as half a chi-square."""
        least = _tiny(own)
        shift = (own[:, :2] ** 2).sum(-1) / max(self.motion**2, least)
        gain = own[:, 2] ** 2 / max(self.change**2, least)
        level = own[:, 3] ** 2 / stray.clamp(min=least)
        return 2.5 * shift.log1p() + 2 * gain.log1p() + 2 * level.log1p()

    def alone(self, curve: Tensor, about: Tensor, spread: Tensor) -> _Alone:
        """What every patch tells of the numbers of the exposure, wherever its own go. Its
        cost bends by ``curve`` ``(count, 4, 4)`` about where ``curve`` times the numbers is
        ``about`` ``(count, 4, R)``.

        The own numbers leave one after the other. An inverse of all four at once would lose
        what a patch still tells once it goes far, as a small difference of large numbers."""
        steps = []
        for j in range(4):
            row, value = curve[:, j], about[:, j]
            share = spread[:, j] / (1 + spread[:, j] * row[:, j])
            steps.append((row, value, share))
            step = (row * share[:, None])[..., None]
            curve = curve - step * row[:, None]
            about = about - step * value[:, None]
        return _Alone(curve, about, steps)

    def agree(
        self,
        normal: Tensor,
        curve: Tensor,
        about: Tensor,
        own: Tensor,
        stray: Tensor,
        start: Tensor,
        prior: Tensor,
        free: Tensor,
    ) -> _Fit | None:
        """The numbers of the least cost if this bends by ``curve`` in every patch, and has no
        slope where ``curve`` times the numbers is ``about``. Those of the exposure that are
        not ``free`` stay at ``start``, and ``prior`` is one over the variances of the others
        about it. ``None`` if the values do not tell them. The votes begin with the ``own``
        numbers of the patches, whose levels have the variance ``stray``. The errors are those
        by the information ``normal``."""
        p, some = start, free.nonzero()[:, 0]

        def known(tells: Tensor) -> Tensor:
            """Covariance of the numbers of the exposure."""
            total = (tells + torch.diag(prior))[some][:, some]
            out = torch.zeros_like(tells)
            out[some[:, None], some] = torch.linalg.inv_ex(total).inverse
            return out

        for k in range(_VOTES):
            say = self.alone(curve, about[..., None], self.spread(own, stray, True))
            tells = say.curve.sum(0)
            covariance = known(tells)
            error = covariance.diagonal().sqrt()
            if not bool((error[some] > 0).all()):  # nor for NaN
                return None
            right = say.about.sum(0)[:, 0]
            last, p = p, start + covariance @ (right - tells @ start)
            own = say.own(p[:, None])[..., 0]
            if not own.any() or (k and not _moves((p - last) * 100, error)):
                break
        one = torch.eye(4, dtype=p.dtype, device=p.device)
        say = self.alone(normal, one.expand_as(normal), self.spread(own, stray, False))
        return _Fit(p, own, known(say.curve.sum(0)), say.own(torch.zeros_like(one)))


class _Groups:
    """The pixels ``among`` in groups that touch each other, along an edge or at a corner."""

    def __init__(self, among: Tensor) -> None:
        among = _to(among, _work_device(among))
        n, name = int(among.sum()), torch.full_like(among, -1, dtype=torch.long)
        name[among] = torch.arange(n, device=among.device)
        wide, pairs = F.pad(name, (1, 1, 0, 1), value=-1), []
        below = [wide[1:, k : k + name.shape[1]] for k in range(3)]
        for other in (wide[:-1, 2:], *below):
            both = (name >= 0) & (other >= 0)
            pairs.append(torch.stack([name[both], other[both]]))
        one, two = torch.cat(pairs, 1)
        group = torch.arange(n, device=among.device)
        # groups that touch take the lowest of their numbers, until none are left to join
        while not torch.equal(a := group[one], b := group[two]):
            low, high = torch.minimum(a, b), torch.maximum(a, b)
            group = group.scatter_reduce(0, high, low, "amin")
            while not torch.equal(up := group[group], group):
                group = up
        self.among, self.group = among, group

    def highest(self, values: Tensor) -> Tensor:
        """For each pixel the highest value of its group, and ``-inf`` for the others."""
        out = _to(values, self.among.device)
        mine, none = out[self.among], torch.full_like(out, -math.inf)
        most = torch.full_like(mine, -math.inf)
        most = most.scatter_reduce(0, self.group, mine, "amax")
        return _to(none.masked_scatter(self.among, most[self.group]), values.device)

    def joined(self, some: Tensor) -> Tensor:
        """The pixels of every group that holds one of ``some``."""
        return self.highest(some.float()) > 0


class _Left(NamedTuple):
    """What a sky leaves of the values of an exposure that was fitted to it, ``(H, W)``
    each, in the unit of the sky, and the blur ``(Q, K, K)`` of the exposure.

    ``own`` is the variance of a value by noise, a wrong blur and the errors of the fit,
    infinite where there is no sky. ``shared`` is that of the light there, as the sky states
    it, which all exposures see."""

    value: Tensor
    own: Tensor
    shared: Tensor
    kernel: Tensor


class _Suspects(NamedTuple):
    """Values that may be wrong, and the nearest ones of other exposures around each."""

    who: Tensor  # (N,) the exposure
    at: Tensor  # (N,) the pixel, counted row by row
    near_who: Tensor  # (N, M) the same for the others; -1 for none
    near_at: Tensor
    x: Tensor  # (N, M) how far they are away on the target, in cells
    y: Tensor


class _Jury:
    """The exposures of one band, and what a sky leaves of each. They tell which values are
    wrong.

    A value is wrong if it lies further than ``reject`` standard deviations from what the
    sky and the other exposures say about it. These can say one of two things: that the sky
    is what it states, within its errors, or that it has changed, by as much as makes what
    they see most likely. The first holds until the second is as much more likely as a
    value at ``reject`` standard deviations is unlikely. In both cases the difference from
    the sky is taken as unknown light on every cell, and what the others see of it through
    their blurs foretells the value, with an error."""

    def __init__(
        self,
        exposures: Sequence[Exposure],
        left: Sequence[_Left],
        target: Target,
        reject: float,
    ) -> None:
        # reading a header takes longer than most steps that need its frame
        self.exposures = [replace(e, wcs=_as_wcs(e.wcs)) for e in exposures]
        self.left, self.target, self.frame = left, target, target.wcs
        self.cells = [_cells(e, target) for e in self.exposures]
        self.reject, self.device = reject, _work_device(exposures[0].data)
        self.over = [m.value / m.own.sqrt() for m in left]
        self.known = [torch.isfinite(m.own) for m in left]
        # only values in use speak about others, until they are found wrong
        self.used = [e.keep & k for e, k in zip(exposures, self.known, strict=True)]
        self.knots = self._window()

    def verdicts(self) -> list[tuple[Tensor, Tensor]]:
        """For each exposure the values in use that are wrong, and those that stay in doubt.

        Of those in doubt that touch each other all stay, if one is that far above."""
        doubt = [
            torch.zeros_like(u) if e.doubt is None else e.doubt
            for e, u in zip(self.exposures, self.used, strict=True)
        ]
        groups = [_Groups(d) for d in doubt]
        far = [o > self.reject for o in self.over]
        first = [
            (u & (o.abs() > self.reject)) | (d & f & (o == g.highest(o)))
            for u, o, d, f, g in zip(
                self.used, self.over, doubt, far, groups, strict=True
            )
        ]
        before = [u.clone() for u in self.used]
        hit = self._convict(first)
        dark = (e._usable & ~k for e, k in zip(self.exposures, self.known, strict=True))
        stay = [g.joined(h | k) for g, h, k in zip(groups, hit, dark, strict=True)]
        # where the highest one is right, a cosmic ray can still hide beside it
        rest = [d & f & ~s for d, f, s in zip(doubt, far, stay, strict=True)]
        suspects = self._suspects(rest)
        hit = self._marks(suspects, self._pulls(suspects)[0] > self.reject)
        stay = [s | g.joined(h) for s, g, h in zip(stay, groups, hit, strict=True)]
        back = [
            e._usable & d & ~s
            for e, d, s in zip(self.exposures, doubt, stay, strict=True)
        ]
        for u, b in zip(self.used, back, strict=True):
            u |= b
        self._together()
        return [
            (w & ~u, s | (b & ~u))
            for w, u, s, b in zip(before, self.used, stay, back, strict=True)
        ]

    def _together(self) -> None:
        """Takes values out of use that are wrong only together, such as the wings of a
        satellite's trail, a faint cosmic ray or a bad column.

        A source that the sky does not know is not wrong, so the light that the exposures
        share is taken out first. Then the mean of an exposure in a square of the sky is
        compared with that of the others at the same places, from squares as wide as the blur
        to those as wide as its kernel. The small ones go first, since they lose the least."""
        if len(self.exposures) < 2:
            return
        target, width = self.target, self.target.shape[1]

        rest = (
            replace(
                e,
                data=m.value,
                variance=m.own.where(u, 1),
                mask=u,
                photon=0.0,
                doubt=None,
            )
            for e, m, u in zip(self.exposures, self.left, self.used, strict=True)
        )
        record = gather(rest, target, wider=False)
        light = _shared_sky(record.weight, record.kernel)(record.data)
        shared = Sky(target, record.own, light, kernel=record.kernel)
        moved = light.new_zeros(light[0, 0].numel())
        if any(e.response.error for e in self.exposures):
            peak = float(record.kernel[0, 0].max())
            moved = peak**2 * _misplaced(light[:, 0], record.kernel[:, 0]).view(-1)

        # half as wide as the smallest squares, and wide enough for a value of each exposure
        side = math.ceil(max(self.width / 2, self.pixel))
        most = 2
        while 2 * most * side <= max(m.kernel.shape[-1] for m in self.left):
            most *= 2
        rows, columns = (math.ceil(n / side / most) * most for n in target.shape)
        sums, places = [], []
        for e, m, u in zip(self.exposures, self.left, self.used, strict=True):
            knots = _knots(_maps(shared, target, e.band, m.kernel))
            total = light.new_zeros(3, rows * columns)
            where = torch.full_like(u, -1, dtype=torch.int32)
            photon = torch.as_tensor(e.photon, device=u.device).expand(u.shape)
            for p in _pieces(e, target, u):
                there = (p.y / side).long() * columns + (p.x / side).long()
                cell = p.y.round().long() * width + p.x.round().long()
                there, cell = (_to(at, light.device) for at in (there, cell))
                where[p.v, p.u] = _to(there, u.device, torch.int32)
                read = _read(knots, _taps(p.x, p.y, width, _spline, knots)) * p.c
                data, variance, value, own, each = (
                    _to(k[p.v, p.u], light.device, light.dtype)
                    for k in (e.data, e.variance, m.value, m.own, photon)
                )
                before, here = data - value, read.sum(0)
                noise = variance + each * (before + here).clamp(min=0)
                # A wrong blur and the errors of the fit take a whole square with them, and
                # of bright light the shared sky leaves out one part in the root of _FREE
                alike = own - variance - each * before.clamp(min=0)
                alike = alike.clamp(min=0) + e.response.error**2 * moved[cell]
                alike = alike + here**2 / _FREE
                more = torch.stack([torch.ones_like(value), value - here, alike])
                total.index_add_(1, there, more / noise)
            sums.append(total.view(3, rows, columns))
            places.append(where)
        wrong = [torch.zeros_like(s[0], dtype=torch.bool) for s in sums]

        def take(j: int, squares: Tensor, size: int) -> None:
            grow = light.new_ones(1, 1, size, size)
            m = F.conv_transpose2d(squares[None, None].to(grow), grow, stride=size // 2)
            m = (m[0, 0] > 0) & (sums[j][0] > 0)
            sums[j][:, m], wrong[j][m] = 0, True

        size = 2
        while size <= most:
            scatter = _scatter_of_squares(sums, size)
            while True:
                worst, who = light.new_zeros(()), torch.zeros((), device=light.device)
                for j, pull in enumerate(_pulls_of_squares(sums, size, scatter), 1):
                    # Only the worst in a square goes at once, since it spoils the mean of
                    # the others. Of two that contradict each other, the one above is wrong.
                    rank = pull**2 - self.reject**2 * (pull < 0)
                    rank = torch.where(pull.abs() > self.reject, rank, 0)
                    who = torch.where(rank > worst, j, who)
                    worst = torch.maximum(rank, worst)
                if not bool((who > 0).any()):
                    break
                for j in range(len(sums)):
                    take(j, who == j + 1, size)
            # false light is seldom alone: half as much is enough beside some that is found
            for j, pull in enumerate(list(_pulls_of_squares(sums, size, scatter))):
                beside = F.max_pool2d(wrong[j][None].to(pull), size, size // 2)[0] > 0
                if bool(beside.any()):
                    more = pull.abs() > self.reject / 2
                    take(j, _Groups(more | beside).joined(beside) & more, size)
            size *= 2
        for u, w, where in zip(self.used, wrong, places, strict=True):
            u &= ~_to(w.view(-1), u.device)[where.clamp(min=0).long()]

    def _marks(self, s: _Suspects, which: Tensor) -> list[Tensor]:
        """Some of the suspects as Boolean maps, one per exposure."""
        out = [torch.zeros_like(u) for u in self.used]
        for j, m in enumerate(out):
            m.view(-1)[_to(s.at[which & (s.who == j)], m.device)] = True
        return out

    def _convict(self, maps: Sequence[Tensor]) -> list[Tensor]:
        """Takes the wrong ones of the values that the maps mark out of use, and marks those
        in doubt that lie too far above."""
        # Where the sky has changed, a value can be wrong though it is as the sky says, such
        # as a dead pixel on a new star. So all those around are judged too, but not those
        # around a cosmic ray on a sky that the others find as it was.
        s = self._suspects([m & u for m, u in zip(maps, self.used, strict=True)])
        pull, changed = self._pulls(s)
        s = _Suspects(*(m[changed | (pull.abs() <= self.reject)] for m in s))
        s = _Suspects(s.near_who, s.near_at, *s[2:])
        beside = self._marks(s, s.who >= 0)
        s = self._suspects([m | b for m, b in zip(maps, beside, strict=True)])
        pull, used = self._pulls(s)[0], torch.zeros_like(s.who, dtype=torch.bool)
        for j, u in enumerate(self.used):
            mine = s.who == j
            used[mine] = _to(u.view(-1)[_to(s.at[mine], u.device)], used.device)
        pixels = max(u.numel() for u in self.used)
        name, near = s.who * pixels + s.at, s.near_who * pixels + s.near_at
        left, free = used.clone(), used.clone()
        while True:
            if bool((bad := left & (pull.abs() > self.reject)).any()):
                # The worst goes first, since it spoils the verdict on those around it. Of two
                # that contradict each other, the one above is wrong: a ray adds light.
                rank = pull**2 - self.reject**2 * (pull < 0)
                names, order = name[bad].sort()
                place = torch.searchsorted(names, near).clamp(max=len(names) - 1)
                there = names[place] == near
                around = torch.where(there, rank[bad][order][place], -math.inf).amax(1)
                turn = bad & (rank >= around)
            else:
                # and one that went early can be right in the end, but it comes back only once
                turn = free & ~left & (pull.abs() <= self.reject)
                free &= ~turn
                if not bool(turn.any()):
                    break
            left ^= turn
            for u, m in zip(self.used, self._marks(s, turn), strict=True):
                u ^= m
            again = torch.isin(near, name[turn]).any(1)
            pull[again] = self._pulls(_Suspects(*(m[again] for m in s)))[0]
        return self._marks(s, ~used & (pull > self.reject))

    def _suspects(self, maps: Sequence[Tensor]) -> _Suspects:
        """The values that the maps mark, one per exposure, with those around them."""
        who, at, places = [], [], []
        for j, (e, m) in enumerate(zip(self.exposures, maps, strict=True)):
            pixel = _to(torch.nonzero(m.reshape(-1))[:, 0], self.device)
            u, v = pixel % m.shape[1], pixel // m.shape[1]
            places.append(torch.stack(_place(e.wcs, self.frame, u, v)))
            who.append(torch.full_like(pixel, j))
            at.append(pixel)
        who, at, (x, y) = torch.cat(who), torch.cat(at), torch.cat(places, 1)
        size = len(who), _WITNESSES
        far = x.new_full(size, math.inf)
        near = [torch.full(size, k, device=self.device) for k in (-1, 0)]
        near += [x.new_zeros(size), x.new_zeros(size)]
        side = torch.arange(-2, 3, device=self.device)
        dv, du = (m.reshape(-1) for m in torch.meshgrid(side, side, indexing="ij"))
        for j, (e, used) in enumerate(zip(self.exposures, self.used, strict=True)):
            height, width = e.data.shape
            some = torch.nonzero(who != j)[:, 0]
            u, v = _pixels(e, self.target, x[some], y[some])
            on = (u > -2) & (u < width + 1) & (v > -2) & (v < height + 1)
            some, u, v = some[on], u[on].round(), v[on].round()
            # the pixels around it lie on a plane, to a thousandth of a cell
            px, py = _place(
                e.wcs,
                self.frame,
                torch.cat([u, u + 1, u]),
                torch.cat([v, v, v + 1]),
            )
            away = []
            for p, own in ((px, x), (py, y)):
                p, right, up = p.view(3, -1, 1)
                away.append(p - own[some, None] + (right - p) * du + (up - p) * dv)
            column, row = u.long()[:, None] + du, v.long()[:, None] + dv
            ok = (column >= 0) & (column < width) & (row >= 0) & (row < height)
            pixel = row.clamp(0, height - 1) * width + column.clamp(0, width - 1)
            ok = ok & _to(used.reshape(-1)[_to(pixel, used.device)], self.device)
            distance = torch.where(ok, torch.hypot(*away), math.inf)
            distance = torch.cat([far[some], distance], 1)
            far[some], best = distance.topk(_WITNESSES, 1, largest=False)
            new = (torch.where(ok, j, -1), torch.where(ok, pixel, 0), *away)
            for old, more in zip(near, new, strict=True):
                old[some] = torch.cat([old[some], more], 1).gather(1, best)
        return _Suspects(who, at, *near)

    def _window(self) -> list[Tensor]:
        """The splines through the blurs of the exposures, turned about, and ``half``, the
        cells on each side of a suspect whose light counts."""
        self.pixel = max(float(torch.linalg.matrix_norm(c, 2)) for c in self.cells)
        blurs = [_to(m.kernel, self.device, torch.float64) for m in self.left]
        self.width = max(float((k[0] ** 2).sum()) ** -0.5 for k in blurs)
        self.half = math.ceil(2 * self.pixel + self.width / 2)
        size = 2 * (self.half + math.ceil(4 * self.pixel) + _NODES) + 1
        return [_knots(_grow(k.flip((-2, -1)), max(size, k.shape[-1]))) for k in blurs]

    def _pulls(self, s: _Suspects) -> tuple[Tensor, Tensor]:
        """How far each suspect lies from what the others and the sky say about it, in
        standard deviations, and whether the others find the sky changed there."""
        cells = (2 * self.half + 1) ** 2
        some = max(1, 4 * _CHUNK // (cells * (_WITNESSES + 1)))
        parts = [
            self._pull(_Suspects(*m))
            for m in zip(*(m.split(some) for m in s), strict=True)
        ]
        pull, changed = zip(*parts, strict=True)
        return torch.cat(pull), torch.cat(changed)

    def _pull(self, s: _Suspects) -> tuple[Tensor, Tensor]:
        # the suspect itself comes last
        who = torch.cat([s.near_who, s.who[:, None]], 1)
        at = torch.cat([s.near_at, s.at[:, None]], 1)
        x, y = (F.pad(m, (0, 1)) for m in (s.x, s.y))
        value, own, shared, photon, wrong = x.new_zeros(5, *x.shape)
        own += 1  # those that do not speak have noise alone
        # what a unit of light on every cell around the suspect adds to each value
        light = x.new_zeros(*x.shape, (2 * self.half + 1) ** 2)
        for j, (e, left) in enumerate(zip(self.exposures, self.left, strict=True)):
            i, k = torch.nonzero(who == j, as_tuple=True)
            pixel, width = _to(at[i, k], e.data.device), e.data.shape[1]
            v, u = pixel // width, pixel % width
            speaks = _to(self.used[j][v, u], x.device) | (k == _WITNESSES)
            i, k = i[speaks], k[speaks]
            v, u = (m[_to(speaks, m.device)] for m in (v, u))
            each = torch.as_tensor(e.photon, device=e.data.device).expand(e.data.shape)
            for out, m in zip((value, own, shared, photon), (*left[:3], each)):
                out[i, k] = _to(m[v, u], x.device, x.dtype)
            wrong[i, k] = e.response.error
            c = e.response._coefficients(u.to(e.data.dtype), v.to(e.data.dtype))
            c, knots = _to(c, x.device, x.dtype), self.knots[j]
            images = _stamps(knots, x[i, k], y[i, k], self.half, False, c)
            light[i, k] = images[0].flatten(1)
        light = light / (light**2).sum(-1, keepdim=True).sqrt().clamp(min=_tiny(light))
        alike = light @ light.mT
        mean, variance, same = _foretold(value, own, shared.sqrt(), alike)
        pull = (value[:, -1] - mean) / (own[:, -1] + variance).sqrt()
        # light that the sky does not hold has photons of its own, and a wrong blur moves it
        most = value[:, :-1].abs().amax(1, keepdim=True).expand_as(value)
        own = own + (wrong * most) ** 2
        noise = own + photon * value.clamp(min=0)
        # how much there is on a cell can only be told by how likely it makes the others
        tries = [_foretold(value, noise, 4.0**k * most, alike) for k in range(-2, 3)]
        mean, variance, new = (torch.stack(m) for m in zip(*tries, strict=True))
        best = new.argmax(0, keepdim=True)
        mean, variance, new = (m.gather(0, best)[0] for m in (mean, variance, new))
        variance = variance + own[:, -1] + photon[:, -1] * mean.clamp(min=0)
        changed = new - same > self.reject**2 / 2
        new = (value[:, -1] - mean) / variance.sqrt()
        return torch.where(changed, new, pull), changed


def _squares(sums: Sequence[Tensor], size: int) -> Iterator[Tensor]:
    """The exposures against each other in squares of the sky, ``size`` places wide, which
    overlap by half. For every exposure: the weight of the difference between its mean and
    that of the others, this difference times its weight, the share of its variance that does
    not average out over a square, and the weight of the exposure alone.

    ``sums`` ``(3, H, W)`` are those of an exposure over its values in every place: of their
    weights, and with these weights of the values and of the variance that they share."""
    weight, value = (torch.stack([s[k] for s in sums]).sum(0) for k in (0, 1))
    both = torch.stack([s[0] * s[2] for s in sums]).sum(0)
    least = _tiny(weight)
    whole = weight.clamp(min=least)
    for w, y, a in sums:
        # The difference of the two means in a place, times the weight that both allow it
        others = weight - w
        alike = others * a + w * (both - w * a).clamp(min=0) / others.clamp(min=least)
        maps = torch.stack([w * others, y * whole - w * value, alike, w * whole])
        yield F.avg_pool2d(maps / whole, size, size // 2) * size**2


def _pulls_of_squares(
    sums: Sequence[Tensor], size: int, scatter: Sequence[Tensor]
) -> Iterator[Tensor]:
    """How far the mean of every exposure over a square lies from that of the others, in
    standard deviations, each as wide as ``scatter`` says."""
    for (info, apart, alike, _), wide in zip(
        _squares(sums, size), scatter, strict=True
    ):
        yield apart / (info * (1 + alike)).clamp(min=_tiny(info)).sqrt() / wide


def _scatter_of_squares(sums: Sequence[Tensor], size: int) -> list[Tensor]:
    """For every exposure, how far the others lie from each other around a square, up to
    three squares away, in their standard deviations, but at least one.

    The rays in the halo of a very bright star change with every exposure, and no exposure is
    wrong there. An exposure is wrong if it stands out from the scatter of the others."""
    means, variances = [], []
    for info, apart, alike, own in _squares(sums, size):
        own = own.clamp(min=_tiny(own))
        means.append(apart / own)
        variances.append(((1 + alike) / own).where(info > 0, math.inf))
    mean, variance = torch.stack(means), torch.stack(variances)
    some = max(1, _CHUNK // mean[:, 0].numel())
    parts = zip(mean.split(some, 1), variance.split(some, 1), strict=True)
    square = torch.cat([_square_of_others(m, v) for m, v in parts], 1)
    out = []
    for one in square:
        seen = ~one.isnan()
        maps = torch.stack([one, one**2, torch.ones_like(one)]).where(seen, 0)
        # of the 169 squares around, 49 have nothing in common
        for across in ((13, 1), (1, 13)):
            maps = F.avg_pool2d(maps, across, 1, tuple(n // 2 for n in across))
        share = maps[2].clamp(min=_tiny(one))
        middle, squared = maps[:2] / share
        # It counts where it is wider than noise alone by more than its own standard error
        error = (squared - middle**2).clamp(min=0) / (49 * share - 1).clamp(min=1)
        out.append(middle.where(middle - error.sqrt() > 1, 1).sqrt())
    return out


def _square_of_others(value: Tensor, variance: Tensor) -> Tensor:
    """The squared scatter of all others for each of the values ``(N, ...)`` of a place, in
    the unit of their variances, or nan if fewer than two others speak. Those with an
    infinite variance say nothing.

    It is the squared distance from their median in the middle of the others, so that one of
    them can be wrong too. For normal numbers its mean is one."""
    seen = variance < math.inf
    others = seen.sum(0, keepdim=True) - 1
    low, high = (
        (others - k).clamp(min=0) // 2 for k in (1, 0)
    )  # the two in the middle

    def ranked(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x, order = x.where(seen, math.inf).sort(0)
        count = torch.arange(len(x), device=x.device)
        count = count.view(-1, *[1] * (x.ndim - 1)).expand_as(x)
        return x, order, torch.empty_like(order).scatter_(0, order, count)

    _, order, rank = ranked(value)
    out = torch.full_like(value, math.nan)
    # Without the one at hand, the median of the others is one of two of the values
    for k in (0, 1):
        middle = order.gather(0, low + k)
        apart = (value - value.gather(0, middle)) ** 2
        off, _, place = ranked(apart / (variance + variance.gather(0, middle)))
        off = sum(off.gather(0, at + (place <= at)) for at in (low, high)) / 2
        out = torch.where((rank <= low) == bool(k), off, out)
    known = out.new_tensor(_MIDDLE)[others.clamp(0, len(_MIDDLE) - 1)]
    return (out / known).where(seen & (others > 1), math.nan)


def _foretold(
    value: Tensor, own: Tensor, size: Tensor, alike: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """What all but the last of the values ``(N, M)`` say of the light in the last one: the
    mean, its variance, and the logarithm of how likely they themselves are.

    A value is noise with variance ``own`` and light with standard deviation ``size``, and
    ``alike`` ``(N, M, M)`` holds the correlations of the light."""
    both = size[..., None] * alike * size[:, None]
    lower = torch.linalg.cholesky(both[:, :-1, :-1] + torch.diag_embed(own[:, :-1]))
    here = torch.stack([value[:, :-1], both[:, :-1, -1]], 2)
    solved = torch.cholesky_solve(here, lower)
    chi2, mean = (here * solved[..., :1]).sum(1).unbind(1)
    variance = both[:, -1, -1] - (here[..., 1] * solved[..., 1]).sum(1)
    log = lower.diagonal(dim1=1, dim2=2).log().sum(1)
    return mean, variance.clamp(min=0), -chi2 / 2 - log


@torch.no_grad()
def _wrong(
    exposures: Sequence[Exposure], left: Sequence[_Left], sky: Sky, reject: float
) -> list[tuple[Tensor, Tensor | None]]:
    """For each exposure the values in use that are wrong, and those that stay in doubt."""
    out: list[tuple[Tensor, Tensor | None]] = [(e.keep, e.doubt) for e in exposures]
    for band in dict.fromkeys(e.band for e in exposures):
        mine = [k for k, e in enumerate(exposures) if e.band == band]
        some, rest = [exposures[k] for k in mine], [left[k] for k in mine]
        found = _Jury(some, rest, sky._home(band).target, reject).verdicts()
        for k, (wrong, doubt) in zip(mine, found, strict=True):
            out[k] = wrong, None if exposures[k].doubt is None else doubt
    return out


def _with_variances(
    knots: Tensor, sky: Sky, e: Exposure, maps: Tensor, kernel: Tensor
) -> Tensor:
    """``knots`` and, as one more map each, the variance that ``sky`` states and the one
    that a wrong blur adds to a value of ``e``, which sees ``maps`` of light. A map is
    there only if its variance is known.

    Splines through a variance would swing below zero beside a bright star, and a value
    there would seem to have no noise. So the splines, which are never negative, weigh the
    cells as they are."""
    out = [knots]
    if sky.variance is not None:
        out.append(sky.variance[_index(sky.own, e.band)][None])
    if e.response.error:
        # a value misses what the point source that is lost there would show at its peak
        peak = e.response.error * float(kernel[0].max())
        out.append(peak**2 * _misplaced(maps[:1], kernel[:1]))
    return torch.cat(out)


def _clear(light: Tensor, kernel: Tensor, weight: Tensor, photon: Tensor) -> Tensor:
    """The cells ``(H, W)`` where ``light`` stands out of the noise of one exposure, whose
    values have these inverse variances: ``weight``, summed over the values in each cell.

    There a point source through the blur ``(K, K)``, beside a level of its own, is above
    all that noise shows in as many cells. Of fainter light nobody knows how much is noise
    that the sky took from the exposures. Such noise would say of an exposure that it stands
    where it should, and that its scale is that of its true noise over the stated one. One
    ``photon`` gives this flux."""
    level = torch.ones_like(kernel)
    ways = torch.stack([kernel, level, kernel**2])[:, None]
    blur = _Blur(ways, (int(light.shape[0]), int(light.shape[1])))
    signal, total, _ = blur.back((weight * light)[None, None])
    share, whole, norm = blur.back(weight[None, None])
    whole = whole.clamp(min=_ROUNDING * float(whole.max()))
    signal, norm = (signal - share * total / whole).abs(), norm - share**2 / whole
    least = math.sqrt(2 * math.log(light.numel()))
    clear = signal > least * norm.clamp(min=_ROUNDING * float(norm.max())).sqrt()
    if float(photon) > 0:
        # few photons come together by chance more often than normal noise is as high
        error = 1 / norm[clear].sqrt()
        ratio = signal[clear] * error
        clear[clear.clone()] = _Counts.of(kernel)(ratio, error / photon) > least
    return clear


def _coarse_shift(
    e: Exposure, sky: Sky, maps: Tensor, reach: int
) -> tuple[float, float]:
    """The shift of up to ``reach`` whole cells at which the sky fits one exposure best.

    The exposure's own record gives chi-square at every shift from two correlations,
    ``sum W S(x + t)^2 - 2 sum D S(x + t)``."""
    r = gather([e], sky.target, wider=False)
    size = tuple(_fast_len(n + reach) for n in sky.target.shape)
    f = torch.fft.rfft2(maps, s=size)
    total = -2 * (torch.fft.rfft2(r.data[0], s=size).conj() * f).sum(0)
    for i in range(maps.shape[0]):
        for j in range(maps.shape[0]):
            pair = torch.fft.rfft2(maps[i] * maps[j], s=size)
            total = total + torch.fft.rfft2(r.weight[0, i, j], s=size).conj() * pair
    chi2 = torch.roll(torch.fft.irfft2(total, s=size), (reach, reach), (0, 1))
    n = 2 * reach + 1
    best = int(chi2[:n, :n].argmin())
    return float(best % n - reach), float(best // n - reach)


@dataclass(frozen=True, eq=False)
class _Moved:
    """A pointing of any kind, moved by some cells of a target whose WCS is ``frame``."""

    wcs: Any
    frame: WCS
    shift: tuple[float, float]

    def pixel_to_world(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        x, y = _place(self.wcs, self.frame, x, y)
        lon, lat = self.frame.pixel_to_world(x + self.shift[0], y + self.shift[1])
        return lon, lat


def _moved(wcs: Any, target: Target, shift: tuple[float, float], image: Any) -> Any:
    """``wcs`` moved by ``shift`` cells of the target, without turning it.

    Moving ``CRVAL`` alone turns the image a little, since meridians converge;
    ``LONPOLE`` turns it back."""
    header = isinstance(wcs, Mapping)
    old = _as_wcs(wcs)
    if not isinstance(old, WCS):
        return _Moved(wcs, target.wcs, shift)
    frame, device = target.wcs, old.crval.device
    lon, lat = (old._celestial_lon_axis + 1, old._celestial_lat_axis + 1)

    pole = old.crval.double()
    pole_lon, pole_lat = pole[lon - 1 : lon], pole[lat - 1 : lat]
    x, y = frame.world_to_pixel(
        *_convert_world_between_wcs(pole_lon, pole_lat, old, frame)
    )
    to_lon, to_lat = frame.pixel_to_world(x + shift[0], y + shift[1])
    ra, dec = _convert_world_between_wcs(to_lon, to_lat, frame, old)
    corners = [(0.0, 0.0), (image[1] - 1.0, 0.0), (0.0, image[0] - 1.0)]
    u, v = (
        torch.tensor(c, dtype=torch.float64, device=device)
        for c in zip(*corners, (image[1] - 1.0, image[0] - 1.0), strict=True)
    )
    want = torch.stack(_place(old, frame, u, v))
    want = want + torch.tensor(shift, dtype=torch.float64, device=device)[:, None]
    turn, key, unit = float(old.phi_p), old.wcs_key, old._celestial_unit_factors
    cards = {  # in the unit of the header, where unit is the degrees in one
        f"CRVAL{axis}{key}": float(value) / float(unit[axis - 1])
        for axis, value in ((lon, ra), (lat, dec))
    }

    def miss(angle: float) -> tuple[WCS, Tensor]:
        new = old._clone_preserving_wcs_state(cards | {f"LONPOLE{key}": angle})
        return new, torch.stack(_place(new, frame, u, v)) - want

    _, plain = miss(turn)
    _, turned = miss(turn + 0.01)
    slope = (turned - plain) / 0.01
    angle = turn - float((plain * slope).sum() / (slope**2).sum())
    new, left = miss(angle)
    if not float(left.abs().max()) < 0.01:
        raise ValueError("this WCS cannot be moved without distorting it")
    return {**wcs, **cards, "LONPOLE": angle} if header else new


def whiten(exposures: Iterable[Exposure], sky: Sky) -> tuple[list[Exposure], Tensor]:
    """Take out of each exposure the noise that its values share, and state what is left.

    A record needs noise that is new in every value. Three kinds of noise are not.

    One stays on the pixels of a detector from one exposure to the next, such as the noise
    of the dark frame that was subtracted from all of them. Exposures that look at one
    place with the same pixels then agree on light that is not there. Where the same pixel
    looks at different places, two exposures have nothing but this part in common. So what
    ``sky`` leaves in them tells how much each pair shares. Exposures that look at one
    place share light too. There only the highest frequencies of the pixels tell, where
    the blur lets almost no light through. The least pattern that explains all pairs is
    taken. Each value then loses what the exposures of other places tell about its noise,
    and its variance becomes what they cannot tell: the mean and the variance of a normal
    distribution whose other values are known. What is left in the exposures of one band
    and one place stays in their data. Their variance grows, so that their sum has the
    noise of this part once, and not as if it averaged away. The noise that is new is
    scaled to the scatter that is seen.

    One is common to the values of a row or a column, because the electronics drift while
    they read the detector. The drift is a sum of levels: one for a row, one for each half
    of it, and so on. Each value loses what the rest of its row and its column tells about
    them. Values so close that they can hold the same source do not tell of each other.

    One is common to neighbours, and nothing else tells it. The light of a point then
    scatters more from one exposure to the next than its values say. The variances of a
    band grow by as much. One exposure alone has no next one: what its neighbours share
    then passes for light, and its variance comes out too small. State this noise in the
    variance, and do not call ``whiten``.

    Exposures that share nothing leave each other as they are, and nothing is taken from
    rows, columns or neighbours that is not certain by three times the error of white
    noise. So filters and detectors can be mixed, if every exposure of a detector has the
    same pixel at the same place of its array. Give the exposures as they came, not those
    that an earlier call returned.

    Values more than four standard deviations from the sky, such as cosmic rays, tell
    nothing about the pattern. What is wider than 33 pixels stays, because it could be
    light that the sky lacks.

    Args:
        exposures: any number, of one or several bands. All are kept in memory.
        sky: what they see, from :func:`infer` on these exposures. Its variance tells how
            far it follows their noise.

    Returns:
        The exposures with less noise, and ``(n, n)`` shares: the covariance of the
        pattern in two exposures, over the standard deviations of their noise. The
        diagonal is the share of the variance of an exposure that is not new.
    """
    exposures = list(exposures)
    if not exposures:
        raise ValueError("whiten needs at least one exposure")
    target, n = sky.target, len(exposures)
    out, first = list(exposures), exposures[0].data
    share, one_place = (first.new_zeros(n, n) for _ in range(2))
    with torch.no_grad():
        rows = []
        for e in exposures:
            home = sky._home(e.band)
            shown, noise, followed = _shown(home, e)
            rows.append(_remainder(e, home.target, shown, noise, followed))
        for shape in dict.fromkeys(e.data.shape for e in exposures):
            of = [k for k, e in enumerate(exposures) if e.data.shape == shape]
            some = [exposures[k] for k in of]
            blocks = list(_apart(some, target))
            better, part = _parted(some, [rows[k] for k in of], blocks)
            for k, e in zip(of, better, strict=True):
                out[k] = e
            alike = torch.stack([b.alike for b in blocks]).double().mean(0)
            i = torch.tensor(of, device=first.device)
            for m, some_of in ((share, part), (one_place, alike)):
                m[i[:, None], i] = _to(some_of, m.device, m.dtype)
        for band in dict.fromkeys(e.band for e in exposures):
            of = [k for k, e in enumerate(exposures) if e.band == band]
            i = torch.tensor(of, device=first.device)
            more = _of_a_point(
                [exposures[k] for k in of],
                [rows[k] for k in of],
                sky._home(band),
                (share * one_place)[i[:, None], i],
            )
            for k in of:
                out[k] = replace(out[k], variance=more * out[k].variance)
    return out, share


def _shown(sky: Sky, e: Exposure) -> tuple[Tensor, Tensor, Tensor]:
    """The light that ``sky`` shows in the pixels of an exposure, the variance of a value
    about it, zero where a value does not count, and the part of it that is the sky's."""
    kernel = _kernel(e, sky.target)
    maps = _maps(sky, sky.target, e.band, kernel)
    knots = _with_variances(_knots(maps), sky, e, maps, kernel)
    q, stated = len(maps), 0 if sky.variance is None else 1
    shown, noise, own = (torch.zeros_like(e.data) for _ in range(3))
    photon = torch.as_tensor(e.photon, device=e.data.device).expand(e.data.shape)
    for p in _pieces(e, sky.target, e.keep):
        taps = _taps(p.x, p.y, sky.target.shape[1], _spline, knots)
        read = _to(_read(knots, taps), e.data.device, e.data.dtype)
        light = (read[:q] * p.c).sum(0)
        own[p.v, p.u] = read[q : q + stated].sum(0)
        more = read[q:].sum(0) + photon[p.v, p.u] * light.clamp(min=0)
        shown[p.v, p.u] = light
        noise[p.v, p.u] = e.variance[p.v, p.u] + more
    return shown, noise, own


def _remainder(
    e: Exposure,
    target: Target,
    shown: Tensor,
    noise: Tensor,
    followed: Tensor | None = None,
) -> _Remainder:
    """An exposure without the light ``shown``, without the wide mean of what is left, and
    without the noise that the rest of its row and column tells of each value. Values that
    ``noise`` leaves out or that are far off do not count. ``followed`` is the part of
    ``noise`` that comes from the sky, if this sky was fitted to the same values."""
    there = noise > 0
    if not bool(there.any()):
        raise ValueError(f"an exposure of {e.band} has no values on the sky's target")
    left = torch.where(there, e.data - shown, 0.0)
    # The scatter comes from the half with the least light, where the sky is known best.
    more = noise[there] / e.variance[there]
    quiet = there.clone()
    quiet[there] = more <= more.median()
    # The best sky follows the values it was fitted to: the scatter about it is smaller than
    # their noise by the variance of this sky, not larger.
    seen = noise if followed is None else noise - 2 * followed
    quiet &= seen > 0
    z = left[quiet] / seen[quiet].sqrt()
    scale = float((1.4826 * (z - z.median()).abs().median()) ** 2)
    if not scale > 0:
        raise ValueError(f"the sky leaves no noise in an exposure of {e.band}")
    weight = torch.where(there, 1 / (scale * noise), 0.0)
    weight = torch.where(left.square() * weight < _CLIP**2, weight, 0.0)

    def mean(m: Tensor) -> Tensor:
        m = F.avg_pool2d(m[None, None], (_WIDE, 1), 1, (_WIDE // 2, 0))
        return F.avg_pool2d(m, (1, _WIDE), 1, (0, _WIDE // 2))[0, 0]

    around = mean(left * weight) / mean(weight).clamp(min=_tiny(weight))
    own = float((weight[there] / more).sum() / weight.sum())
    left = torch.where(weight > 0, left - around, 0.0)
    blur = _on_pixels(e, target)
    lines = _drifts(left, weight, 3 * _width(blur[0]))
    left = torch.where(weight > 0, left - lines, 0.0)
    alone = weight if followed is None else weight * (noise / (noise - followed))
    alone = torch.where(weight > 0, alone, 0.0)
    return _Remainder(left, weight, scale, min(own, 1.0), lines, alone, blur)


def _parted(
    exposures: Sequence[Exposure],
    rows: Sequence[_Remainder],
    blocks: Sequence[_Block],
) -> tuple[list[Exposure], Tensor]:
    """The exposures without the noise that they share, and how much they share. ``rows``
    holds what is left in each."""
    left = torch.stack([r.left for r in rows])
    weight = torch.stack([r.weight for r in rows])
    share, unit, chance = _shared(left, weight, blocks)
    values, vectors = torch.linalg.eigh(share)
    some = values > chance
    load = vectors[:, some] * values[some].sqrt()
    least = torch.finfo(torch.float32).eps
    new = (1 - load.square().sum(1)).clamp(min=least)
    told, rest = _others(left, weight, load * unit[:, None], new, blocks)
    # From here on in units of the noise that the exposures state.
    load = load / torch.tensor([[r.own] for r in rows], dtype=load.dtype).sqrt()
    share = load @ load.T
    new = (1 - share.diagonal()).clamp(min=least).tolist()
    out = []
    for k, (e, r) in enumerate(zip(exposures, rows, strict=True)):
        variance = e.variance * new[k] * r.scale + rest[k]
        out.append(replace(e, data=e.data - r.lines - told[k], variance=variance))
    return out, _to(share, left.device, left.dtype)


class _Remainder(NamedTuple):
    """What a sky leaves in an exposure."""

    left: Tensor  # (H, W), zero where a value does not count
    weight: Tensor  # (H, W), one over the variance that is seen, or zero
    scale: float  # this variance over the stated one
    own: float  # the part of it that the exposure states; photons and the sky add the rest
    lines: Tensor  # (H, W), the noise that the rest of its row and column tells
    alone: Tensor  # (H, W), ``weight`` without the variance of the sky
    blur: Tensor  # (4, K, K), the light of a point in its pixels (see ``_on_pixels``)


def _on_pixels(e: Exposure, target: Target) -> Tensor:
    """The blur of an exposure on its own pixels, ``(4, K, K)``, for a point on the middle
    of a pixel and half a pixel further along the rows, along the columns, and along both."""
    kernel = _to(_kernel(e, target)[:1], _work_device(e.data), torch.float64)
    kernel = _grow(kernel, kernel.shape[-1] + _NODES)  # room to read its border
    cells, middle = _cells(e, target), kernel.shape[-1] // 2
    half = int((middle - 2) / float(torch.linalg.matrix_norm(cells, math.inf)) - 0.5)
    o = torch.arange(-half, half + 1, dtype=cells.dtype, device=cells.device)
    halves = o.new_tensor([0.0, 0.5])
    down, along, y, x = torch.meshgrid(halves, halves, o, o, indexing="ij")
    at = torch.stack([(x - along).reshape(-1), (y - down).reshape(-1)])
    at = middle + cells @ at
    return _sample(_knots(kernel), at[0], at[1]).view(4, len(o), len(o))


def _width(blur: Tensor) -> float:
    """The diameter of a disk that collects as much noise as a point source."""
    return 2 * math.sqrt(float(blur.sum() ** 2 / blur.square().sum()) / math.pi)


def _of_a_point(
    exposures: Sequence[Exposure],
    rows: Sequence[_Remainder],
    sky: Sky,
    shared: Tensor,
) -> float:
    """The variance of the light of a point in the exposures of one band, over what the noise
    of their single values lets expect. It is larger where neighbours have noise in common.

    Exposures that look at one place are compared with their mean. So it does not matter how
    far the sky follows their noise, or which light it lacks. ``shared`` ``(n, n)`` is the
    part of their noise that two of them have in common there. The answer is one unless the
    exposures say for certain that it is another."""
    target, device = sky.target, _work_device(rows[0].left)
    light = _to(sky[exposures[0].band][0], device)
    step = max(1, round(math.sqrt(light.numel() / _PLACES)))
    light = light[::step, ::step]
    y, x = (step * p for p in torch.nonzero(light <= light.median()).unbind(1))
    pull, much = (light.new_zeros(len(rows), len(x)) for _ in range(2))
    for k, (e, r) in enumerate(zip(exposures, rows, strict=True)):
        shape = (int(r.left.shape[0]), int(r.left.shape[1]))
        left, weight, blur = (
            _to(m, device, light.dtype) for m in (r.left, r.alone, r.blur)
        )
        u, v = _pixels(e, target, x, y)
        on = _inside(u, v, shape)
        # The next of the points for which the blur is known. What lies between is far less
        # than a blur.
        u, v = ((2 * p[on]).round().long() for p in (u, v))
        which = 2 * (v % 2) + u % 2, v // 2, u // 2
        for out, some, one in ((pull, weight * left, blur), (much, weight, blur**2)):
            some = some.expand(4, 1, *shape)
            out[k, on] = _Blur(one[:, None], shape).back(some)[which]
    pull, much = (_to(m, device, torch.float64) for m in (pull, much))
    known = much > much.amax(1, keepdim=True) / 2
    known &= known.sum(0) > 1
    much = torch.where(known, much, 0.0)
    ratio = torch.where(known, pull / much.clamp(min=_tiny(much)).sqrt(), 0.0)
    part = (much / much.sum(0).clamp(min=_tiny(much))).sqrt()
    # All in units of the noise of each: what is left without the mean, and its variance.
    left = ratio - part * (part * ratio).sum(0)
    common = _to(shared, device, torch.float64) @ part
    stated = 1 - part**2 - 2 * part * common + part**2 * (part * common).sum(0)
    z = left[known] / stated[known].sqrt()
    # How many values are new: the light of a point has the noise of all pixels under it.
    blur = rows[0].blur[None, :1]
    alike = F.conv2d(blur, blur, padding=blur.shape[-1] - 1)
    alike = (alike / alike.amax()).square().sum()
    cells = float(torch.linalg.det(_cells(exposures[0], target)).abs())
    new = float(known.sum() - known.any(0).sum())
    new /= max(1.0, float(alike) * cells / step**2)
    if new < 1:
        return 1.0
    spread = 1.4826 * z.abs().median()
    more = float(z[z.abs() < _CLIP * spread].square().mean())
    return more if abs(more - 1) > _SURE * math.sqrt(2 / new) else 1.0


def _drifts(left: Tensor, weight: Tensor, near: float) -> Tensor:
    """The noise that the rest of its row and of its column tells of every value.

    A detector is read along its rows or its columns, and the noise of the electronics
    drifts more slowly than that. So the values of a row share a level, those of each half
    of it one more, and so on down to pairs. Values less than ``near`` pixels apart, which
    can hold the same source, do not tell of each other."""
    first = math.ceil(math.log2(max(near, 1.0)))
    values, weights = (_to(m, _work_device(m), torch.float64) for m in (left, weight))
    total = torch.zeros_like(values)
    for _ in range(2):  # along the rows, then along the columns
        told = _by_the_rest(values, weights, _levels(values, weights), first)
        total = (total + told).T
        values, weights = torch.where(weights > 0, values - told, 0.0).T, weights.T
    return _to(total, left.device, left.dtype)


def _halves(rows: Tensor) -> tuple[Tensor, Tensor]:
    """The left and the right pixels of all pairs in rows of an even length."""
    return rows[:, ::2], rows[:, 1::2]


def _weighed(left: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """``weight * left`` and ``weight``, with zeros behind the rows that make their length a
    power of two."""
    n = left.shape[1]
    more = (0, 2 ** math.ceil(math.log2(n)) - n)
    return F.pad(weight * left, more), F.pad(weight, more)


def _levels(left: Tensor, weight: Tensor) -> list[float]:
    """The variances of the levels of blocks of 2, 4, 8 ... pixels, up to the whole row.

    Two values share the levels of all blocks that hold both. So the mean product over the
    two halves of a block is the sum of the variances from this size up, and cannot grow
    with the size. A size has a level of its own only if its product is higher than that of
    the next one, or than zero, by ``_SURE`` errors of white noise. What a half shares with
    the other half in the rows close by is light that the sky lacks, and is taken off."""

    def beside(m: Tensor) -> Tensor:
        total = F.pad(m, (0, 0, _WIDE // 2 + 1, _WIDE // 2)).cumsum(0)
        return total[_WIDE:] - total[:-_WIDE] - m

    s, w = _weighed(left, weight)
    least = _tiny(w)
    pools: list[
        tuple[float, float, int]
    ] = []  # sum of products, weight, number of sizes

    def add(total: float, size: float, count: int) -> None:
        while pools:
            before, many, n = pools[-1]
            error = math.sqrt(1 / many + 1 / size)
            if before / many - total / size > _SURE * error:
                break
            total, size, count = total + before, size + many, count + n
            pools.pop()
        pools.append((total, size, count))

    while s.shape[1] > 1:
        (a, b), (p, q) = _halves(s), _halves(w)
        size = float((p * q).sum())
        light = (a * beside(b)).sum() / (p * beside(q)).sum().clamp(min=least)
        if size > 0:
            add(float((a * b).sum() - light * size), size, 1)
        else:
            add(0.0, math.inf, 1)
        s, w = a + b, p + q
    add(0.0, math.inf, 0)
    sums = [total / size for total, size, count in pools for _ in range(count)]
    return [c - d for c, d in zip(sums, [*sums[1:], 0.0], strict=True)]


def _by_the_rest(
    left: Tensor, weight: Tensor, spread: Sequence[float], first: int
) -> Tensor:
    """The mean of the levels of all blocks wider than ``2**first`` pixels, given the values
    of the row outside of a pixel's own block of that size. ``spread`` holds their variances.

    The blocks are a tree and the levels normal, so one way up and one down give it exactly."""
    s, w = _weighed(left, weight)
    size, up = s.shape[1], []
    for level in (0.0, *spread):
        if up:
            s, w = (a + b for a, b in map(_halves, (s, w)))
        less = 1 / (1 + w * level)
        s, w = s * less, w * less
        up.append((s, w))  # what the values of a block tell of the levels around it
    mean, variance = torch.zeros_like(s), torch.zeros_like(s)
    for level, (s, w) in reversed(list(zip(spread, up[:-1], strict=True))[first:]):
        mean = mean.repeat_interleave(2, 1)
        variance = (variance + level).repeat_interleave(2, 1)
        # Each half of a block learns from the other one.
        s, w = (torch.stack(_halves(m)[::-1], -1).flatten(1) for m in (s, w))
        less = 1 / (1 + w * variance)
        mean, variance = (mean + s * variance) * less, variance * less
    return mean.repeat_interleave(size // mean.shape[1], 1)[:, : left.shape[1]]


class _Block(NamedTuple):
    """A part of a detector."""

    rows: slice
    columns: slice
    apart: Tensor  # (n, n) Boolean: here two exposures look at different places
    alike: Tensor  # (n, n) Boolean: here two of one band look at one place


def _apart(exposures: Sequence[Exposure], target: Target) -> Iterator[_Block]:
    """The blocks of a detector, and which exposures look at different places in each.

    Two do if every pixel of the block points further apart than the width of the blur, the
    diameter of a disk that collects as much noise. A telescope that rolls about a source
    looks at the same place in one block and at different ones in the others."""
    step, places, widths = _LATTICE // 8, [], []
    height, width = exposures[0].data.shape
    for e in exposures:
        device = _work_device(e.data)
        v, u = torch.meshgrid(
            *(
                torch.arange(0, n + step, step, dtype=torch.float64, device=device)
                for n in (height, width)
            ),
            indexing="ij",
        )
        places.append(torch.stack(_place(_as_wcs(e.wcs), target.wcs, u, v)))
        k = _kernel(e, target)[0]
        widths.append(2 * math.sqrt(float(k.sum() ** 2 / k.square().sum()) / math.pi))
    place, size = torch.stack(places), torch.tensor(widths, dtype=torch.float64)
    size = torch.maximum(size[:, None], size)
    band = torch.tensor([[a.band == b.band for b in exposures] for a in exposures])
    band.fill_diagonal_(False)
    for row in range(0, height, _LATTICE):
        for column in range(0, width, _LATTICE):
            i, j = row // step, column // step
            here = place[..., i : i + 9, j : j + 9]
            gap = here[:, None] - here
            # Between the points of the lattice the gap can be smaller by half a step.
            slack = sum(
                torch.hypot(*gap.diff(dim=d).unbind(2)).amax((-1, -2)) / 2
                for d in (-1, -2)
            )
            least = torch.hypot(*gap.unbind(2)).amin((-1, -2)) - slack
            apart = _to(least, "cpu") > size
            yield _Block(
                slice(row, row + _LATTICE),
                slice(column, column + _LATTICE),
                apart,
                band & ~apart,
            )


def _fine(left: Tensor, weight: Tensor, block: _Block) -> tuple[Tensor, Tensor, Tensor]:
    """The highest frequencies of a block of ``left`` in units of the noise, the roots of
    the weights, and which values are known, ``(n, P)`` each.

    The second difference along the rows and the columns has the variance of white noise,
    but lets only 0.03 to 2% of the squared light of JWST's and Hubble's cameras through."""
    rows, columns = (
        slice(max(s.start - 1, 0), s.stop + 1) for s in (block.rows, block.columns)
    )
    left, root = left[:, rows, columns], weight[:, rows, columns].sqrt()
    if min(left.shape[1:]) < 3:
        none = left.new_zeros(len(left), 0)
        return none, none, none
    known = (root > 0).unfold(1, 3, 1).unfold(2, 3, 1).all(-1).all(-1)
    fine = (left * root).diff(n=2, dim=1).diff(n=2, dim=2) / 6
    return (
        (fine * known).flatten(1),
        (root[:, 1:-1, 1:-1] * known).flatten(1),
        known.flatten(1),
    )


def _shared(
    left: Tensor, weight: Tensor, blocks: Sequence[_Block]
) -> tuple[Tensor, Tensor, float]:
    """The part of the noise that exposures share, ``(n, n)`` in units of the noise of each;
    these units, ``(n,)``; and the largest eigenvalue that chance alone gives the first.

    Where two exposures look at different places, all frequencies tell. Where they look at
    one place, and for pairs that never look at different ones, only the highest do."""
    n, device = len(left), _work_device(left)
    far, near = (torch.zeros(3, n, n, dtype=torch.float64) for _ in range(2))
    once, own = torch.zeros(n, dtype=torch.float64), torch.eye(n, dtype=torch.bool)
    for block in blocks:
        r, w = (
            _to(m[:, block.rows, block.columns], device, torch.float64).flatten(1)
            for m in (left, weight)
        )
        fine = (_to(m, device, torch.float64) for m in _fine(left, weight, block))
        for out, some, sums in (
            (far, block.apart | own, (w * r, w, (w > 0).double())),
            (near, ~block.apart & ~own, fine),
        ):
            out += torch.stack([(m @ m.T).cpu() * some for m in sums])
        once += w.sum(1).cpu()
    near[2] *= _FINE
    product, total, count = torch.where(far[2] >= _COMMON, far, near)
    covariance = product / total.clamp(min=torch.finfo(torch.float64).tiny)
    scatter = covariance.diagonal().sqrt()
    known = (count >= _COMMON) & ~own
    share = _least(covariance / scatter[:, None] / scatter, known)
    # The eigenvalues of a symmetric matrix of independent errors end at twice the root of
    # their summed squares in a row.
    error = torch.where(known, 1 / count.clamp(min=1), 0.0).sum(1).max().sqrt()
    return share, (once / total.diagonal()).sqrt(), 2 * float(error)


def _least(matrix: Tensor, known: Tensor) -> Tensor:
    """The matrix without negative eigenvalues of least trace that has the entries of
    ``matrix`` where ``known``. The diagonal never is.

    This convex problem is solved by the alternating direction method of multipliers."""
    fixed = torch.where(known, matrix, 0.0)
    out, push = fixed, torch.zeros_like(fixed)
    price = _PRICE * torch.eye(len(fixed), dtype=fixed.dtype)
    for _ in range(20_000):
        some = torch.where(known, fixed, out - push)
        values, vectors = torch.linalg.eigh(some + push - price)
        new = (vectors * values.clamp(min=0)) @ vectors.T
        push = push + some - new
        step = torch.maximum((new - out).abs(), (new - some).abs()).max()
        out = new
        if float(step) < 1e-6:
            break
    return out


def _others(
    left: Tensor, weight: Tensor, load: Tensor, new: Tensor, blocks: Sequence[_Block]
) -> tuple[Tensor, Tensor]:
    """What exposures that look at other places tell about the shared noise of each one: its
    mean and its variance, ``(n, H, W)`` both.

    The shared noise is ``load`` ``(n, K)`` times ``K`` patterns of variance one. Exposures
    of one band that look at one place see the same light, so what counts is the noise in
    their weighted mean. Its shared part is handed to them in shares: each gets so much
    variance that all together say what the mean knows."""
    k, device = load.shape[1], _work_device(left)
    told, rest = torch.zeros_like(left), torch.zeros_like(left)
    if not k:
        return told, rest
    load, new = _to(load, device), _to(new, device)
    pairs = (load[:, :, None] * load[:, None]).flatten(1)
    one = torch.eye(k, dtype=torch.float64, device=device)[..., None]
    # A value that does not count for the pattern still has a variance of its own.
    usual = weight.sum((1, 2)) / (weight > 0).sum((1, 2)).clamp(min=1)
    usual = _to(usual, device, torch.float64) / new
    for rows, columns, apart, alike in blocks:
        r, w = (
            _to(m[:, rows, columns], device, torch.float64).flatten(1)
            for m in (left, weight)
        )
        w = w / new[:, None]
        r = w * r
        for i, own in enumerate(load):
            far, near = _to(apart[i], device), _to(alike[i], device)
            mine = torch.where(w[i] > 0, w[i], usual[i])
            size = mine + w[near].sum(0)
            mean = (own[:, None] * mine + load[near].T @ w[near]) / size
            # Bordered by ``own`` and ``mean``, elimination leaves two numbers in the corner.
            m = w.new_zeros(k + 2, k + 2, w.shape[1])
            m[:k, :k] = one + (pairs[far].T @ w[far]).view(k, k, -1)
            m[:k, k], m[k, :k] = load[far].T @ r[far], own[:, None]
            m[:k, k + 1] = m[k + 1, :k] = mean
            for j in range(k):
                m[j + 1 :] = m[j + 1 :] - m[j + 1 :, j : j + 1] / m[j, j] * m[j]
            variance = m[k + 1, k + 1] * size / mine
            for out, value in ((told, m[k, k]), (rest, variance)):
                here = out[i, rows, columns]
                here.copy_(_to(-value, out.device, out.dtype).view_as(here))
    return told, rest
