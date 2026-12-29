"""Galaxies fitted to a record: the place and the shape of each, and its light in every band.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

A galaxy has one place and one Sersic profile for all bands, and a flux in each. A record
holds all that its exposures say about them, so a fit to two hundred exposures costs what one
to two exposures does.

Each galaxy takes steps of its own first, the brightest before the others and no two close
ones at the same time, so that the cost falls at every step however crowded the field is.
Then all galaxies of a part of the map move at once together with the level under them, by
one step of Newton's method. This ends in a few rounds, although a level and the wings of
galaxies on it, or two galaxies on top of each other, follow each other only slowly.

How large galaxies are and how concentrated, and how this goes with brightness, the sources
of the field say themselves: they share a normal law that is learned with them. It decides
for faint sources, whose light tells their shape badly.

**Promotion needs**: a law with points and galaxies apart, and more than one profile in a
galaxy, since bright ones have a bulge, a disk and arms.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from ..catalogs import crossmatch_sky
from ..device import _to
from ..map.operators.nested_kernel import _fast_len
from .record import (
    _NODES,
    Record,
    Sky,
    _axes,
    _Field,
    _grow,
    _holds,
    _inverses,
    _knots,
    _pitch,
    _stamps,
)
from .shapes import Shapes, _gaussians

__all__ = ["Galaxies", "fit_galaxies"]

# What describes a galaxy beside its fluxes: its shift to the east and to the north in
# arcsec, the logarithm of its half-light radius in arcsec (of the circle with the same
# area), how far it is stretched to the north and to the north-east, and the logarithm of its
# index. Each may be any number, and equal steps mean about the same everywhere.
_NUMBERS = 6
# The first law of them: means and standard deviations, shifts and sizes in half-light radii
# of the blur. The sources change it, and it counts as much as ``_FEW`` of them.
_MEAN = 0.0, 0.0, math.log(2.0), 0.0, 0.0, math.log(1.2)
_SPREAD = 1.0, 1.0, 1.0, 0.35, 0.35, 0.5
_FEW = 10
# Sizes to begin with, in half-light radii of the blur. The best one is kept.
_SIZES = 0.1, 0.7, 1.5, 3.0, 6.0
# The most that one step may change a number, shifts in half-light radii of the blur.
_MOST = 1.0, 1.0, 0.7, 0.4, 0.4, 0.5
# The light of a galaxy that may lie outside the cells on which it is drawn: as much as its
# flux is unsure, but between these parts of it.
_OUTSIDE = 0.01, 0.1
# A galaxy has settled when a step lowers the cost by less than this: a seventh of an error.
_SETTLED = 0.01
# The most rounds, and the steps of each galaxy alone in a round.
_ROUNDS, _TURNS = 12, 2
# The most steps of conjugate gradients.
_SEARCH = 60
# Values of images that are made at a time.
_CHUNK = 1 << 17


@dataclass(frozen=True, eq=False)
class Galaxies:
    """Sources that were fitted together, each with one place and one Sersic profile.

    Args:
        ra_deg: ``(N,)`` places in the frame of the target.
        dec_deg: ``(N,)`` places.
        flux: ``(N, B)``, all light of each source in every band, in the data's unit times
            arcsec^2.
        radius_arcsec: ``(N,)``, the half-light radius along the major axis.
        index: ``(N,)``, the Sersic index.
        ratio: ``(N,)``, the minor axis over the major one.
        angle_deg: ``(N,)``, of the major axis, from north to east.
        covariance: ``(N, B + 6, B + 6)`` of the fluxes and of six numbers: the place to the
            east and to the north in arcsec, the logarithm of the half-light radius of the
            circle with the same area, the stretches to the north and to the north-east, and
            the logarithm of the index. The errors of the fluxes count what is not known of
            the shape, of the level and of the neighbours. They are infinite where the data
            say nothing.
        settled: ``(N,)``, false where the fit still moved at its end.
    """

    ra_deg: Tensor
    dec_deg: Tensor
    flux: Tensor
    radius_arcsec: Tensor
    index: Tensor
    ratio: Tensor
    angle_deg: Tensor
    covariance: Tensor
    settled: Tensor

    @property
    def error(self) -> Tensor:
        """Standard deviations ``(N, B)`` of the fluxes."""
        spread = self.covariance.diagonal(dim1=1, dim2=2)
        return spread[:, : self.flux.shape[1]].sqrt()

    @property
    def shape(self) -> Shapes:
        """The shapes, to measure the same galaxies in other bands or at other times."""
        return Shapes.sersic(self.radius_arcsec, self.index, self.ratio, self.angle_deg)


@torch.no_grad()
def fit_galaxies(
    record: Record,
    bands: str | Sequence[str],
    ra_deg: Tensor,
    dec_deg: Tensor,
    *,
    sky: Sky | None = None,
    radius_arcsec: float | None = None,
) -> Galaxies:
    """Places, shapes and total light of sources near given positions.

    Args:
        record: what the exposures say.
        bands: the band to fit, or several. The profile is the same in all of them.
        ra_deg: ``(N,)`` positions in the frame of the target, to about the width of the blur.
            List all sources that show: the light of others goes to their neighbours.
        dec_deg: ``(N,)`` positions.
        sky: a model of everything that is not in the list.
        radius_arcsec: how far from its centre a large galaxy is drawn at most. ``None``
            takes four times the reach of the kernel. Small and faint ones need less and
            get less. The flux is all light of the profile, also what lies beyond.
    """
    bands = [bands] if isinstance(bands, str) else list(bands)
    ra, dec = (  # a list of numbers would come out in single precision
        p if isinstance(p, Tensor) else torch.as_tensor(p, dtype=torch.float64)
        for p in (ra_deg, dec_deg)
    )
    homes = [record._home(b) for b in bands]
    if any(home.target != homes[0].target for home in homes):
        raise ValueError(
            "these bands have cells of different width; gather them with wider=False"
        )
    record = homes[0]
    fields = [record._field(b, ra, dec, sky) for b in bands]
    x, y, pitch = fields[0].x, fields[0].y, _pitch(record.target)
    ra, dec = (_to(p, x.device, x.dtype) for p in (ra, dec))
    axes = _axes(record.target.wcs, ra, dec, x, y)
    # half of the light of a Gaussian lies within 1.18 of its standard deviation
    wide = min(float(f.kernel[0].sum() / f.kernel[0].norm()) for f in fields)
    blur = 1.18 * wide / (4 * math.pi) ** 0.5
    pairs = crossmatch_sky(ra, dec, ra, dec, radius_arcsec=6 * blur * pitch, find="all")
    pairs = torch.stack([pairs.left_index, pairs.right_index])
    pairs = pairs[:, pairs[0] != pairs[1]]
    reach = 4 * fields[0].radius
    if radius_arcsec is not None:
        reach = max(1, math.ceil(radius_arcsec / pitch))
    fit = _Fit(fields, axes, blur * pitch, pairs, reach)
    settled = fit.run()
    p, unit = fit.numbers, torch.ones(len(bands) + _NUMBERS).to(x)
    unit[: len(bands)] = pitch**2
    size, plus, cross = p[:, 2:5].unbind(1)
    stretch = torch.hypot(plus, cross)
    return Galaxies(
        ra + p[:, 0] / 3600 / torch.cos(torch.deg2rad(dec)),
        dec + p[:, 1] / 3600,
        fit.flux * pitch**2,
        torch.exp(size + stretch),
        _index(p),
        torch.exp(-2 * stretch),
        torch.rad2deg(torch.atan2(cross, plus) / 2),
        fit.covariance * unit[:, None] * unit,
        settled,
    )


def _ellipse(numbers: Tensor) -> Tensor:
    """What turns the unit circle into the half-light ellipses, times its transpose: ``(N, 2,
    2)`` in arcsec^2, to the east and the north."""
    size, plus, cross = numbers[:, 2:5].unbind(1)
    s = torch.hypot(plus, cross).clamp(min=1e-9)
    even, odd = torch.cosh(2 * s), torch.sinh(2 * s) / s
    rows = even - odd * plus, odd * cross, odd * cross, even + odd * plus
    return torch.exp(2 * size)[:, None, None] * torch.stack(rows, -1).view(-1, 2, 2)


def _index(numbers: Tensor) -> Tensor:
    return numbers[:, 5].exp().clamp(0.5, 8)


class _Law(NamedTuple):
    """A normal law of the numbers of a galaxy. Its mean goes with the logarithm of the
    signal-to-noise ratio."""

    line: Tensor  # (2, 6)
    variance: Tensor  # (6,)

    def mean(self, bright: Tensor) -> Tensor:
        return self.line[0] + bright[:, None] * self.line[1]

    def learned(self, numbers: Tensor, variance: Tensor, bright: Tensor) -> _Law:
        """The law of galaxies that were fitted with some law, ``self`` before any fit."""
        more = torch.linspace(0, 6, _FEW).to(
            numbers
        )  # as if the first law had been seen
        x = torch.cat([bright, more])
        x = torch.stack([torch.ones_like(x), x], 1)
        p = torch.cat([numbers, self.mean(more)])
        line = torch.linalg.solve(x.mT @ x, x.mT @ p)
        line[:, [0, 1, 3, 4]] = 0  # no direction on the sky is another one
        spread = torch.cat([variance, self.variance.expand(_FEW, -1)])
        spread = (spread + (p - x @ line) ** 2).mean(0)
        for pair in ([0, 1], [3, 4]):
            spread[pair] = spread[pair].mean()
        return _Law(line, spread)


class _Stamp:
    """The square of cells around a galaxy on which its light is drawn."""

    def __init__(self, radius: int, like: Tensor) -> None:
        self.radius, self.side = radius, 2 * radius + 1
        span = torch.arange(-radius, radius + 1, device=like.device)
        self.span = torch.meshgrid(span, span, indexing="ij")
        # what comes in around the edge is from twice as far out
        self.size = _fast_len(3 * radius + 1)
        kind = {"dtype": like.dtype, "device": like.device}
        v = torch.fft.fftfreq(self.size, **kind)[:, None]
        u = torch.fft.rfftfreq(self.size, **kind)
        self.wave = 2 * math.pi * torch.stack(torch.broadcast_tensors(u, v))
        self.square = torch.stack([u * u + 0 * v, 2 * u * v, v * v + 0 * u])
        self.square *= 2 * math.pi**2


class _Band:
    """One band in a fit, and what the galaxies of the fit leave of its sums."""

    def __init__(
        self, field: _Field, axes: Tensor, stamps: list[_Stamp], grade: Tensor
    ) -> None:
        self.x, self.y, self.axes = field.x, field.y, axes  # arcsec to cells
        self.stamps, self.grade = stamps, grade  # which stamp each galaxy has
        self.weight, self.even = field.weight.flatten(2), field.kernel.sum((1, 2))
        self.left, self.shape = field.data.flatten(1), field.data.shape[-2:]
        # with room to read a galaxy away from the middle of its cell
        side = stamps[-1].side + _NODES + 2 * field.radius
        self.knots = _knots(_grow(field.kernel, side))
        self.home = [
            torch.nan_to_num(v, nan=-1.0).round().long() for v in (field.x, field.y)
        ]

    def cells(self, j: Tensor) -> tuple[Tensor, Tensor]:
        """The cells ``(n, C)`` around galaxies with one stamp, and which of them are on the
        map."""
        (h, w), span = self.shape, self.stamps[int(self.grade[j[0]])].span
        gx, gy = (c[j, None] + o.reshape(-1) for c, o in zip(self.home, span[::-1]))
        on = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        return gy.clamp(0, h - 1) * w + gx.clamp(0, w - 1), on

    def weigh(self, j: Tensor, maps: Tensor) -> Tensor:
        """Images ``(Q, n, ..., C)`` around some galaxies, times the information there."""
        weight = self.weight[:, :, self.cells(j)[0]]
        return torch.einsum("qpnc,pn...c->qn...c", weight, maps)

    def images(self, j: Tensor, numbers: Tensor, slopes: bool = False) -> Tensor:
        """Galaxies ``(Q, n, 1, C)`` of unit flux and with one stamp, and with ``slopes`` how
        they change with each of their numbers ``(Q, n, 7, C)``."""
        stamp, axes = self.stamps[int(self.grade[j[0]])], self.axes[j]
        move = (numbers[:, None, :2] @ axes)[:, 0]
        x, y = (p[j] - c[j] + m for p, c, m in zip((self.x, self.y), self.home, move.T))
        size, side = (stamp.size, stamp.size), stamp.side
        points = _stamps(self.knots, x, y, stamp.radius, middles=False)
        points = torch.fft.rfft2(points, s=size)

        def spread(p: Tensor) -> Tensor:
            return (axes.mT @ _ellipse(p) @ axes)[:, [0, 0, 1], [0, 1, 1]]

        k = torch.einsum("nk,kvu->nvu", spread(numbers), stamp.square)
        share, wide = _gaussians(_index(numbers))
        sums = [share]
        if slopes:  # how the sum over the Gaussians changes with k and with the index
            step = 1e-3 * torch.eye(_NUMBERS).to(numbers)
            ways = _index(numbers + step[5]), _index(numbers - step[5])
            width = torch.log(ways[0] / ways[1])[:, None]
            by_share, by_wide = (
                (u - v) / width for u, v in zip(*map(_gaussians, ways), strict=True)
            )
            sums += [share * wide, by_share, share * by_wide]
        parts = torch.exp(-wide[..., None] * k.flatten(1)[:, None])
        total, *rest = (
            (torch.stack(sums, 1) @ parts)
            .view(len(j), len(sums), *k.shape[1:])
            .unbind(1)
        )
        gains = [total]
        if slopes:
            by_k, by_share, by_wide = rest
            turn = torch.einsum("nak,kvu->navu", axes, stamp.wave)
            gains += [-1j * turn[:, a] * total for a in (0, 1)]
            for s in step[2:5]:
                change = (spread(numbers + s) - spread(numbers - s)) / 2e-3
                gains.append(-by_k * torch.einsum("nk,kvu->nvu", change, stamp.square))
            gains.append(by_share - by_wide * k)
        out = [torch.fft.irfft2(points * g, s=size)[..., :side, :side] for g in gains]
        return torch.stack(out, 2).flatten(3) * self.cells(j)[1][:, None]

    def add(self, j: Tensor, light: Tensor) -> None:
        """Adds light ``(Q, n, C)`` to the galaxies, so that less is left."""
        cell = self.cells(j)[0].reshape(-1)
        self.left = self.left.index_add(1, cell, -self.weigh(j, light).flatten(1))


class _Fit:
    """Galaxies while they are fitted."""

    def __init__(
        self,
        fields: list[_Field],
        axes: Tensor,
        blur: float,
        close: Tensor,
        reach: int,
    ) -> None:
        x, count, radius = fields[0].x, len(fields), fields[0].radius
        unit = x.new_tensor([blur, blur, 1, 1, 1, 1])
        mean, spread, self.most = (x.new_tensor(p) for p in (_MEAN, _SPREAD, _MOST))
        mean[2] += math.log(blur)
        self.first = _Law(torch.stack([mean, 0 * mean]), (unit * spread) ** 2)
        self.law, self.most, self.blur = self.first, unit * self.most, blur
        # near the given places, and with half of the light on the largest stamp
        self.scale = torch.linalg.det(axes).abs().sqrt()  # cells in an arcsec
        wide = math.log(reach / float(self.scale.median()))
        far = 2 * blur, 2 * blur, math.inf, math.inf, math.inf
        self.low = x.new_tensor([*(-v for v in far), math.log(0.5)])
        self.high = x.new_tensor([*far[:2], wide, *far[3:], math.log(8)])
        self.close, self.count = close, count  # pairs (2, P) of close galaxies
        self.numbers = mean.expand(len(x), -1).clone()
        self.flux = x.new_zeros(len(x), count)
        self.bright = torch.zeros_like(x)  # the logarithm of signal to noise
        self.covariance = x.new_zeros(len(x), count + _NUMBERS, count + _NUMBERS)
        self.damping = torch.full_like(x, 1e-3)
        # each stamp is twice as wide as the one before
        radii = [min(radius, reach)]
        while radii[-1] < reach:
            radii.append(min(2 * radii[-1], reach))
        self.stamps = [_Stamp(r, x) for r in radii]
        self.grade = torch.zeros(len(x), dtype=torch.long, device=x.device)
        self.bands = [_Band(f, axes, self.stamps, self.grade) for f in fields]
        self.side = fields[0].side  # of the parts of the map that have a level each

    def run(self) -> Tensor:
        """Fits until nothing moves. Tells which galaxies have settled."""
        there = torch.ones_like(self.grade, dtype=torch.bool)
        for _ in range(2):  # again for those that others at the border of a part cover
            self._together(there, there, slopes=False)
        there = self.bright > 0
        self._each(there, self._begin)
        awake = there
        for _ in range(_ROUNDS):
            self._make_room(there)
            for _ in range(_TURNS):
                awake = self._each(awake, self._step)
            every = not bool(
                awake.any()
            )  # nothing moves: look at all of them once more
            awake = self._together(there, there if every else awake)
            variance = self.covariance.diagonal(dim1=1, dim2=2)[:, self.count :]
            some = there & (variance > 0).all(1)
            self.law = self.first.learned(
                self.numbers[some], variance[some], self.bright[some]
            )
            if every and not bool(awake.any()):
                break
        self._errors(there)
        self.numbers[~there] = math.nan
        return there & ~awake

    def _groups(self, which: Tensor) -> list[Tensor]:
        """Some galaxies in groups with one stamp, as many as are drawn at a time."""
        out = []
        for grade, stamp in enumerate(self.stamps):
            j = torch.nonzero(which & (self.grade == grade))[:, 0]
            if len(j):
                out += j.split(max(1, _CHUNK // stamp.side**2))
        return out

    def _each(self, which: Tensor, act: Callable[[Tensor], Tensor]) -> Tensor:
        """Goes through some galaxies, the brightest first, and never takes two close ones at
        a time."""
        out, (a, b) = torch.zeros_like(which), self.close
        order = self.bright.argsort().argsort()
        while bool(which.any()):
            rank = order.where(which, -1)
            above = torch.full_like(rank, -1).scatter_reduce(0, a, rank[b], "amax")
            now = which & (rank > above)
            for j in self._groups(now):
                out[j] = act(j)
            which = which & ~now
        return out

    def _together(self, which: Tensor, awake: Tensor, slopes: bool = True) -> Tensor:
        """A step of all galaxies at once in each part of the map where some are awake. Tells
        which still move."""
        out, (x, y) = torch.zeros_like(which), self.bands[0].home
        for row in range((self.bands[0].shape[0] - 1) // self.side + 1):
            for column in range((self.bands[0].shape[1] - 1) // self.side + 1):
                here = which & (x // self.side == column) & (y // self.side == row)
                if bool((here & awake).any()):
                    part = _Part(self, here, row, column, slopes)
                    out[part.j] = part.step()
        return out

    def _make_room(self, which: Tensor) -> None:
        """Gives each galaxy a stamp that holds enough of its light."""
        out = torch.exp(-self.bright).clamp(*_OUTSIDE)
        share, size = _gaussians(_index(self.numbers))
        major = self.numbers[:, 2] + torch.hypot(*self.numbers[:, 3:5].T)
        size = size * (torch.exp(major) * self.scale)[:, None] ** 2
        need = _holds(share, size[..., None, None] * torch.eye(2).to(size), 1 - out)
        need = need + 3 * self.blur * self.scale
        limits = need.new_tensor([s.radius for s in self.stamps[:-1]])
        # never less than before, or one between two stamps would not come to rest
        grade = (which[:, None] & (need[:, None] > limits)).sum(1).maximum(self.grade)
        changed = grade != self.grade
        for sign in (-1, 1):  # off with the old stamp, on with the new one
            for j in self._groups(changed):
                for b, band in enumerate(self.bands):
                    light = band.images(j, self.numbers[j])[:, :, 0]
                    band.add(j, sign * light * self.flux[j, b, None])
            self.grade.copy_(grade)

    def _look(
        self, j: Tensor, slopes: bool = True
    ) -> tuple[Tensor, Tensor, list[Tensor]]:
        """The normal equations of some galaxies with all others held, their fluxes first,
        and how their light changes with these and with their numbers."""
        count, law = self.count, self.law
        away = self.numbers[j] - law.mean(self.bright[j])
        normal = torch.diag_embed(torch.cat([away.new_zeros(count), 1 / law.variance]))
        normal = normal.expand(len(j), -1, -1).clone()
        right = torch.cat([away.new_zeros(len(j), count), -away / law.variance], 1)
        images = [band.images(j, self.numbers[j], slopes) for band in self.bands]
        for b, band in enumerate(self.bands):
            images[b][:, :, 1:] *= self.flux[j, b, None, None]
            here = torch.tensor(self._own(b, slopes), device=j.device)
            seen, left = band.weigh(j, images[b]), band.left[:, band.cells(j)[0]]
            normal[:, here[:, None], here] += torch.einsum(
                "qnac,qnbc->nab", images[b], seen
            )
            right[:, here] += torch.einsum("qnac,qnc->na", images[b], left)
        # a number that wants to go beyond its bound stays there, and the others know it
        step = (_inverses(normal, 1e-12)[0] @ right[..., None])[:, count:, 0]
        low, high = (self.numbers[j] <= self.low), (self.numbers[j] >= self.high)
        stays = (low & (step < 0)) | (high & (step > 0))
        if bool(stays.any()):
            free = torch.cat([torch.ones_like(right[:, :count]), (~stays).to(right)], 1)
            normal = normal * free[:, :, None] * free[:, None]
            own = torch.arange(count, count + _NUMBERS)
            normal[:, own, own] += stays / law.variance
            right = right * free
            for b, image in enumerate(images):
                image *= free[:, self._own(b, slopes), None]
        return normal, right, images

    def _own(self, b: int, slopes: bool = True) -> list[int]:
        """The unknowns of a galaxy on which its light in a band depends."""
        return [b, *range(self.count, self.count + _NUMBERS * slopes)]

    def _alone(self, j: Tensor, light: list[Tensor]) -> list[Tensor]:
        """What the sums say when all other galaxies are taken off."""
        out = []
        for b, (band, image) in enumerate(zip(self.bands, light, strict=True)):
            own = band.weigh(j, image * self.flux[j, b, None])
            out.append(band.left[:, band.cells(j)[0]] + own)
        return out

    def _unlikely(self, j: Tensor, numbers: Tensor) -> Tensor:
        """The cost of numbers in the law of all galaxies."""
        away = numbers - self.law.mean(self.bright[j])
        return (away**2 / self.law.variance).sum(1) / 2

    def _best(
        self, j: Tensor, numbers: Tensor, light: list[Tensor], alone: list[Tensor]
    ) -> tuple[Tensor, Tensor]:
        """How well some galaxies explain the light, up to a constant, and their fluxes."""
        gain, flux = -self._unlikely(j, numbers), []
        for band, image, data in zip(self.bands, light, alone, strict=True):
            pull = (image * data).sum((0, 2))
            held = (image * band.weigh(j, image)).sum((0, 2))
            flux.append(torch.where(held > 0, pull / held.where(held > 0, 1), 0))
            gain = gain + pull * flux[-1] / 2
        return gain, torch.stack(flux, 1)

    def _take(
        self,
        j: Tensor,
        numbers: Tensor,
        flux: Tensor,
        old: list[Tensor],
        new: list[Tensor],
    ) -> None:
        for b, band in enumerate(self.bands):
            before = old[b] * self.flux[j, b, None]
            band.add(j, new[b] * flux[:, b, None] - before)
        self.numbers[j], self.flux[j] = numbers, flux

    def _begin(self, j: Tensor) -> Tensor:
        """Takes the best of some sizes."""
        old = [band.images(j, self.numbers[j])[:, :, 0] for band in self.bands]
        alone, gains = self._alone(j, old), []
        numbers, sizes = self.numbers[j], self.numbers.new_tensor(_SIZES) * self.blur
        for size in sizes:
            numbers[:, 2] = size.log()
            light = [band.images(j, numbers)[:, :, 0] for band in self.bands]
            gains.append(self._best(j, numbers, light, alone)[0])
        numbers[:, 2] = sizes.log()[torch.stack(gains).argmax(0)]
        light = [band.images(j, numbers)[:, :, 0] for band in self.bands]
        self._take(j, numbers, self._best(j, numbers, light, alone)[1], old, light)
        return torch.ones_like(j, dtype=torch.bool)

    def _bounded(self, numbers: Tensor, step: Tensor) -> Tensor:
        """Where a step ends that is not too long."""
        there = numbers + step / (step.abs() / self.most).amax(1).clamp(min=1)[:, None]
        return there.clamp(self.low, self.high)

    def _step(self, j: Tensor) -> Tensor:
        """One step of each galaxy, taken where the cost falls. Tells which still move."""
        count = self.count
        normal, right, old = self._look(j)
        old = [image[:, :, 0] for image in old]
        alone = self._alone(j, old)
        own = torch.arange(count, count + _NUMBERS)
        normal[:, own, own] *= 1 + self.damping[j, None]
        inverse, known = _inverses(normal, 1e-12)
        numbers = self.numbers[j]
        there = self._bounded(numbers, (inverse @ right[..., None])[:, count:, 0])
        new = [band.images(j, there)[:, :, 0] for band in self.bands]
        before, flux = self._best(j, numbers, old, alone)
        after, more = self._best(j, there, new, alone)
        better = known & (after > before)
        there, more = (
            torch.where(better[:, None], a, b)
            for a, b in ((there, numbers), (more, flux))
        )
        new = [
            torch.where(better[:, None], a, b) for a, b in zip(new, old, strict=True)
        ]
        self._take(j, there, more, old, new)
        damping = torch.where(better, self.damping[j] / 5, self.damping[j] * 10)
        self.damping[j] = damping.clamp(1e-6, 1e6)
        # a step that does not help goes on with a shorter one, until even that is nothing
        return known & ((after - before).abs() > _SETTLED) & (damping < 1e6)

    def _errors(self, which: Tensor) -> None:
        """The covariances at the end."""
        x, y = self.bands[0].home
        side, near = self.side, self.stamps[0].radius
        self.covariance[:] = math.inf
        for row in range((self.bands[0].shape[0] - 1) // side + 1):
            for column in range((self.bands[0].shape[1] - 1) // side + 1):
                own = which & (x // side == column) & (y // side == row)
                if not bool(own.any()):
                    continue
                here = which & (x >= column * side - near) & (y >= row * side - near)
                here &= (x < (column + 1) * side + near) & (y < (row + 1) * side + near)
                part = _Part(self, here, row, column, damped=False)
                j = part.j[own[part.j]]
                self.covariance[j] = part.covariance()[own[part.j]]


class _Part:
    """The galaxies in one square part of the map and the levels under them, all at once."""

    def __init__(
        self,
        fit: _Fit,
        which: Tensor,
        row: int,
        column: int,
        slopes: bool = True,
        damped: bool = True,
    ) -> None:
        self.fit, self.groups = fit, fit._groups(which)
        self.j, self.slopes = torch.cat(self.groups), slopes
        looks = [fit._look(j, slopes) for j in self.groups]
        self.normal = torch.cat([k[0] for k in looks])
        self.right = torch.cat([k[1] for k in looks])
        self.images = [k[2] for k in looks]
        # the cells that the part and its galaxies have
        (h, w), side = fit.bands[0].shape, fit.side
        cells = [fit.bands[0].cells(j)[0] for j in self.groups]
        spans = []
        for start, size, places in (
            (row * side, h, [torch.div(c, w, rounding_mode="floor") for c in cells]),
            (column * side, w, [c % w for c in cells]),
        ):
            low = min(start, *(int(p.min()) for p in places))
            high = max(min(start + side, size) - 1, *(int(p.max()) for p in places))
            line = torch.arange(low, high + 1, device=self.j.device)
            inside = (line >= start) & (line < start + side)
            spans.append((line, inside, [p - low for p in places]))
        (y, rows, up), (x, columns, across) = spans
        self.at = [a * len(x) + b for a, b in zip(up, across, strict=True)]
        self.cell = (y[:, None] * w + x).reshape(-1)
        inside = (rows[:, None] & columns).reshape(-1)
        self.even = [band.even[:, None] * inside for band in fit.bands]
        self.weight = [band.weight[:, :, self.cell] for band in fit.bands]
        # what holds the numbers beside the light, and the inverses for each galaxy alone
        own = self.normal.diagonal(dim1=1, dim2=2)
        self.held = torch.zeros_like(own)
        if damped:
            self.held[:, fit.count :] = own[:, fit.count :] * fit.damping[self.j, None]
        self.inverse, self.known = _inverses(
            self.normal + torch.diag_embed(self.held), 1e-12
        )
        self.held[:, fit.count :] += 1 / fit.law.variance
        flat = [(e * self._seen(b, e)).sum() for b, e in enumerate(self.even)]
        self.flat = torch.stack(flat).clamp(min=1e-300)

    def _seen(self, b: int, light: Tensor) -> Tensor:
        return torch.einsum("qpw,pw->qw", self.weight[b], light)

    def _drawn(self, b: int, level: Tensor, light: list[Tensor]) -> Tensor:
        """The map of a level and of galaxies, for each group ``(Q, n, C)``."""
        out = level * self.even[b]
        for at, one in zip(self.at, light, strict=True):
            out.index_add_(1, at.reshape(-1), one.flatten(1))
        return out

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """The unknowns of the galaxies ``(n, B + 6)`` and the levels ``(B,)`` in a vector."""
        own, level = x.split([self.right.numel(), self.fit.count])
        return own.view_as(self.right), level

    def _times(self, x: Tensor) -> Tensor:
        """The normal matrix times all unknowns."""
        (x, level), up, sizes = self._split(x), [], [len(j) for j in self.groups]
        out = self.held * x
        for b in range(self.fit.count):
            own = self.fit._own(b, self.slopes)
            light = [
                torch.einsum("na,qnac->qnc", part, images[b])
                for part, images in zip(x[:, own].split(sizes), self.images)
            ]
            seen = self._seen(b, self._drawn(b, level[b], light))
            pulls = [
                torch.einsum("qnac,qnc->na", images[b], seen[:, at])
                for at, images in zip(self.at, self.images)
            ]
            out[:, own] += torch.cat(pulls)
            up.append((self.even[b] * seen).sum())
        return torch.cat([(out * self.known[:, None]).reshape(-1), torch.stack(up)])

    def _solve(self, right: Tensor, exact: float = 1e-8) -> tuple[Tensor, Tensor]:
        """Conjugate gradients, with the inverse for each galaxy alone to begin with, until
        this part of the squared residual is left."""
        rest, first, size = right, math.inf, math.inf
        found = way = torch.zeros_like(rest)
        for _ in range(_SEARCH):
            own, level = self._split(rest)
            own = (self.inverse @ own[..., None])[..., 0] * self.known[:, None]
            near = torch.cat([own.reshape(-1), level / self.flat])
            new = float(rest @ near)
            first = new if math.isinf(first) else first
            if new <= exact * first:
                break
            way = near + new / size * way
            size, grown = new, self._times(way)
            curve = float(way @ grown)
            if not curve > 0:
                break
            found, rest = found + new / curve * way, rest - new / curve * grown
        return self._split(found)

    def step(self) -> Tensor:
        """Moves all of them, less far where the cost does not fall. Tells which galaxies
        still move."""
        fit, j, count = self.fit, self.j, self.fit.count
        sizes = [len(k) for k in self.groups]
        left = [band.left[:, self.cell] for band in fit.bands]
        pull = [(e * m).sum() for e, m in zip(self.even, left, strict=True)]
        right = torch.cat([self.right.reshape(-1), torch.stack(pull)])
        step, level = self._solve(right)
        share = 1.0
        if self.slopes:  # what the law of the galaxies has to know
            self.fit.covariance[j] = _inverses(self.normal, 1e-12)[0]
        for _ in range(6):
            flux = fit.flux[j] + share * step[:, :count]
            numbers = fit._bounded(fit.numbers[j], share * step[:, count:])
            better = fit._unlikely(j, fit.numbers[j]) - fit._unlikely(j, numbers)
            better, seen = float(better.sum()), []
            for b, band in enumerate(fit.bands):
                light = []
                for k, p, f, images in zip(
                    self.groups, numbers.split(sizes), flux.split(sizes), self.images
                ):
                    old = images[b][:, :, 0]
                    new = band.images(k, p)[:, :, 0] if self.slopes else old
                    light.append(new * f[:, b, None] - old * fit.flux[k, b, None])
                change = self._drawn(b, share * level[b], light)
                seen.append(self._seen(b, change))
                better += float((change * (left[b] - seen[b] / 2)).sum())
            if better >= 0:
                break
            share /= 2
        else:
            return self.known
        for band, less in zip(fit.bands, seen, strict=True):
            band.left[:, self.cell] -= less
        step = torch.cat([flux - fit.flux[j], numbers - fit.numbers[j]], 1)
        fit.numbers[j], fit.flux[j] = numbers, flux
        sure = self.normal.diagonal(dim1=1, dim2=2)[:, :count]
        ratio = (flux**2 * sure).sum(1).sqrt()
        fit.bright[j] = torch.where(ratio > 0, ratio.clamp(min=1.01).log(), 0)
        return self.known & ((step * self.right).sum(1).abs() / 2 > _SETTLED)

    def covariance(self) -> Tensor:
        """The covariances ``(n, B + 6, B + 6)`` of the unknowns of each galaxy: with all
        others held, and more where its fluxes are less sure since nothing is held."""
        count, colour = self.fit.count, self._colours()
        out = self.inverse.where(self.known[:, None, None], math.inf)
        for b in range(count):
            right = out.new_zeros(self.right.numel() + count)
            right[b - count] = 1
            with_level, level = self._solve(right, 1e-5)
            with_level, level = with_level[:, b], level[b].clamp(min=1e-300)
            more = -self.inverse[:, b, b]
            for c in range(int(colour.max()) + 1):
                these = (colour == c) & self.known
                right = torch.zeros_like(right)
                self._split(right)[0][these, b] = 1
                found = self._solve(right, 1e-5)[0][:, b]
                # far galaxies know of each other through the level only
                others = with_level[these].sum() - with_level[these]
                more[these] += found[these] - with_level[these] * others / level
            row = self.inverse[:, b] / self.inverse[:, b, b, None].clamp(min=1e-300)
            more = more.clamp(min=0)[:, None, None]
            out = out + more * row[:, :, None] * row[:, None]
        return out

    def _colours(self) -> Tensor:
        """Numbers for the galaxies, so that those with the same one are far apart."""
        x, y = (p[self.j] for p in self.fit.bands[0].home)
        far = 2 * self.fit.stamps[0].radius
        close = ((x - x[:, None]).abs() < far) & ((y - y[:, None]).abs() < far)
        colour = torch.full_like(self.j, -1)
        while bool((colour < 0).any()):
            free, c = colour < 0, int(colour.max()) + 1
            while bool(free.any()):
                k = int(free.to(torch.uint8).argmax())
                colour[k] = c
                free = free & ~close[k]
        return colour
