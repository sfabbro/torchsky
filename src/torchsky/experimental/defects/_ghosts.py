"""Ghosts: light of bright stars that reflects inside a camera and lands out of focus around them.

Light that is reflected twice, at a filter, a lens or the detector, comes to a focus elsewhere.
On the detector it is a wide disc, the picture of the mirror, with a hole for what stands in the
light. Every star throws the same discs, each as bright as the star, and their centres move away
from the star with its distance from the axis. So a few numbers describe the ghosts of a filter:
for each circle its radius, how far it moves, and its brightness relative to the first one.

A disc has a sharp edge, and nothing else around a star has one of that size. Everything smooth
is therefore left to the star itself: its wide halo may have any round shape and be brighter on
one side. The edges of all bright stars of a few exposures are laid on each other for every
radius and every shift, and each star has one vote of bounded size.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ._background import check_image, usable_pixels
from ._mosaic import _planes

if TYPE_CHECKING:
    from ._defects import Detector

# Side of a cell in pixels. All lengths below are in cells.
_CELL = 16
# The light of a star is fitted from here to there around it.
_CORE, _REGION = 7.0, 150.0
# Places between which its round halo is linear in one over the square of the distance, as halos
# nearly are, and the same for the part that is brighter on one side.
_ROUND = (7, 8, 9, 10.5, 12, 14, 16.5, 20, 24, 30, 37, 44, 52, 61, 70, 81, 93, 110, 130)
_SIDES = (7, 10, 15, 30, 44, 61, 81, 110)
# Circles that are looked for: their radii, and by which share of its distance from the axis the
# centre lies closer to it than the star.
_RADII = (8.0, 130.0)
_SHIFTS = tuple(0.003 * k for k in range(-15, 21))
# Half of the width of the strip around an edge that counts in the search. How soft the edges are
# taken to be in the search, because the air blurs them, and how soft the cells alone make them.
_STRIP, _SOFT, _CELLS = 8, 0.2, 0.16
# Cells further off than so many times the noise do not count. It is let in slowly, or the fit might
# find a place where all the light of a ghost is left out.
_LIMITS = (32.0, 32.0, 16.0, 16.0, 8.0, 8.0, 4.0, 4.0, 4.0, 4.0)
# The light this close to another star is left out until that one is fitted.
_HALO = 30.0
# The halo this close to a star tells its place where its full wells do not, but not better than
# this. Further out it is ghosts that make it brighter on one side.
_NEAR, _PLACE = 13.0, 0.3
# Stars that are fitted on an exposure, and the least radius of their full wells in pixels.
_STARS, _LEAST = 40, 4
# Score of a circle in units of what the wrong ones have, the largest vote of a star, and the
# signal-to-noise ratio of a ghost that is taken for real.
_CLEAR, _VOTE, _REAL = 6.0, 8.0, 5.0
# Circles of one filter at most, and rounds of the fit of all of them.
_CIRCLES, _ROUNDS = 6, 5
# Sectors around a star. What they agree on tells the error of its ghost.
_SECTORS = 16
# Shadows of the arms that hold the mirror, and what else a disc of even light lacks, as a share.
_MODEL = 0.15


@dataclass(frozen=True)
class GhostCircle:
    """One circle of the ghosts that every star has with a filter.

    Args:
        radius: in pixels.
        shift: how much closer to the axis of the camera its centre is than the star, as a share
            of the distance of the star. Negative if it is further out.
        share: how much brighter it is inside than outside, relative to the first circle of the
            filter. Negative for a hole.
        radius_error: standard deviation, and so on.
    """

    radius: float
    shift: float
    share: float
    radius_error: float = 0.0
    shift_error: float = 0.0
    share_error: float = 0.0


@dataclass(frozen=True)
class Ghosts:
    """The ghosts of one filter.

    Args:
        circles: the first one has a share of one.
        axis: place of the axis on the detectors, in pixels from the middle of all of them, along
            the columns and the rows of the first one.
        blur: how soft the edges are, in pixels: at this distance outside of a circle 27% of its
            light are left, and at twice of it 12%.
    """

    circles: tuple[GhostCircle, ...]
    axis: tuple[float, float] = (0.0, 0.0)
    blur: float = 0.0


@dataclass(frozen=True, eq=False)
class GhostField:
    """What ghosts need of an exposure: its light in cells of 16 pixels, and its bright stars.

    Args:
        cells: ``(C, h, w)`` median of the pixels of each cell, above the usual one of its
            detector. No number where most pixels are missing.
        planes: ``(C, 2, 3)`` takes column, row and one of a pixel to its place in the camera, in
            cells from the middle, along the columns and the rows of the first detector.
        parts: ``(C, w)`` number of the amplifier of each column of cells.
        stars: ``(S, 5)`` place of each star, the radius of its full wells in pixels, and how
            unsure the place is along both axes. The brightest first.
        shapes: rows and columns of each detector.
    """

    cells: Tensor
    planes: Tensor
    parts: Tensor
    stars: Tensor
    shapes: tuple[tuple[int, int], ...]


@dataclass(frozen=True, eq=False)
class GhostLight:
    """The ghosts on one detector.

    Args:
        circles: ``(G, 4)`` column and row of the centre, radius, all in pixels, and the light
            inside, in the unit of the data. The circles of a star follow each other.
        errors: ``(G,)`` standard deviation of that light.
        shape: rows and columns of the detector.
        per_star: how many circles each star has.
        blur: how soft the edges are, in pixels.
    """

    circles: Tensor
    errors: Tensor
    shape: tuple[int, int]
    per_star: int
    blur: float

    def maps(self, device: Any = None) -> tuple[Tensor, Tensor]:
        """``(H, W)`` mean and variance of what ghosts add to each pixel."""
        height, width = self.shape
        mean = torch.zeros(height, width, device=device)
        variance = torch.zeros_like(mean)
        soft = max(self.blur, 0.1)
        x = torch.arange(width, dtype=torch.float32, device=device)
        y = torch.arange(height, dtype=torch.float32, device=device)
        circles = self.circles.split(self.per_star)
        for star, errors in zip(circles, self.errors.split(self.per_star)):
            star = star.tolist()
            margin = 8 * soft
            left, right = _span(star, 0, margin, width)
            low, high = _span(star, 1, margin, height)
            if left >= right or low >= high:
                continue
            here = (slice(low, high), slice(left, right))
            light = torch.zeros(high - low, right - left, device=device)
            for u, v, radius, inside in star:
                away = torch.hypot(x[left:right] - u, (y[low:high] - v)[:, None])
                light += inside * torch.sigmoid((radius - away) / soft)
            mean[here] += light
            relative = float(errors[0]) / abs(star[0][3])
            variance[here] += (relative**2 + _MODEL**2) * light**2
        return mean, variance


def _span(
    star: list[list[float]], axis: int, margin: float, size: int
) -> tuple[int, int]:
    low = min(c[axis] - c[2] for c in star) - margin
    high = max(c[axis] + c[2] for c in star) + margin
    return max(0, math.floor(low)), min(size, math.ceil(high) + 1)


# ------------------------------------------------------------------ one exposure
@torch.no_grad()
def ghost_field(
    images: Iterable[Tensor],
    detectors: Sequence[Detector],
    wcs: Sequence[Any],
    *,
    masks: Sequence[Tensor | None] | None = None,
    executor: Executor | None = None,
) -> GhostField:
    """Take from an exposure what its ghosts need.

    Args:
        images: ``(H, W)`` image of each detector, divided by its flat field. An iterator is
            read one image at a time, so that not all are in memory at once.
        detectors: what is known of each.
        wcs: the WCS of each: a FITS header, a :class:`~torchsky.wcs.WCS`, or any object with
            ``pixel_to_world(x, y)``.
        masks: ``(H, W)`` Boolean for each, ``True`` for the values to use. Leave full wells in:
            they show where the bright stars are.
        executor: runs the detectors side by side if it is given.

    Returns:
        The exposure in cells. It is small, and is given to :func:`measure_ghosts` and to
        :func:`ghost_light`.

    Raises:
        ValueError: if the lists differ in length, or if a WCS does not cover its detector.
    """
    given = [None] * len(detectors) if masks is None else masks
    if not len(detectors) == len(wcs) == len(given):
        raise ValueError("images, detectors, wcs and masks must have the same length")
    apply: Callable[..., Iterable[Any]] = map if executor is None else executor.map
    looks = list(apply(_look, images, detectors, given))
    if len(looks) != len(detectors):
        raise ValueError("images, detectors, wcs and masks must have the same length")
    shapes = tuple(look[2] for look in looks)
    height, width = (max(s) for s in zip(*(look[0].shape for look in looks)))
    cells = torch.stack(
        [
            F.pad(c, (0, width - c.shape[1], 0, height - c.shape[0]), value=torch.nan)
            for c, _, _, _ in looks
        ]
    )
    planes = _camera(wcs, shapes)
    stars, parts, count = [], torch.zeros(len(looks), width, dtype=torch.long), 0
    middle = (torch.arange(width) + 0.5) * _CELL
    for number, (_, seen, _, spans) in enumerate(looks):
        for first, _ in spans:
            parts[number, middle >= first] = count
            count += 1
        place = planes[number, :, :2] @ seen[:, :2].T + planes[number, :, 2:]
        unsure = planes[number, :, :2].abs() @ seen[:, 3:].T
        stars.append(torch.cat((place.T, seen[:, 2:3], unsure.T), 1))
    found = torch.cat(stars)
    found = found[found[:, 2].argsort(descending=True, stable=True)]
    return GhostField(cells, planes, parts, _apart(found), shapes)


def _apart(stars: Tensor) -> Tensor:
    """The stars without those whose light is inside the core of a brighter one, or which are
    the rest of one that a gap between two detectors cuts."""
    kept: list[int] = []
    for number, place in enumerate(stars[:, :2]):
        near = torch.linalg.vector_norm(stars[kept, :2] - place, dim=1) < _CORE + 1
        if not bool(near.any()):
            kept.append(number)
    return stars[kept]


def _camera(wcs: Sequence[Any], shapes: Sequence[tuple[int, int]]) -> Tensor:
    """``(C, 2, 3)`` where the pixels are in the camera, in cells.

    A ghost has one size on the detectors. The optics show the sky larger or smaller towards the
    rim, but the pixels of a camera are all of one size, so the angle that each covers tells how
    much: by ``scale * (1 + bend * angle**2)`` for the distance from the middle.
    """
    sky = _planes(wcs, shapes)
    matrix = torch.tensor([plane.matrix for plane in sky], dtype=torch.float64)
    pixel = torch.tensor([plane.pixel for plane in sky], dtype=torch.float64)
    place = torch.tensor([plane.place for plane in sky], dtype=torch.float64)
    size = torch.linalg.det(matrix).abs().sqrt()
    square = place.square().sum(1)
    scale, bend = float(size.mean()), 0.0
    if len(sky) > 3:
        terms = torch.stack((torch.ones_like(square), square / square.max()), 1)
        scale, more = torch.linalg.lstsq(terms, size[:, None]).solution[:, 0].tolist()
        bend = more / (2.0 * scale * float(square.max()))
    part = bend * square[:, None]
    along = 2.0 * bend * place[..., None] * (place[:, None] @ matrix)
    matrix = ((1.0 - part[..., None]) * matrix - along) / (scale * _CELL)
    place = place * (1.0 - part) / (scale * _CELL)
    # along the columns and the rows of the first one
    u, _, v = torch.linalg.svd(matrix[0])
    turn = (u @ v).T
    matrix, place = turn @ matrix, place @ turn.T
    return torch.cat((matrix, place[..., None] - matrix @ pixel[..., None]), 2)


@torch.no_grad()
def _look(
    image: Tensor, detector: Detector, mask: Tensor | None
) -> tuple[Tensor, Tensor, tuple[int, int], Any]:
    """The cells of a detector, and its bright stars."""
    check_image(image, mask)
    data = image.to(torch.float32).contiguous()
    height, width = data.shape
    spans = detector.spans(width)
    good, full = usable_pixels(data, mask, spans, detector.gain, detector.saturation)
    pad = (0, -width % _CELL, 0, -height % _CELL)
    x = F.pad(torch.where(good, data, torch.nan), pad, value=torch.nan)
    x = x.unfold(0, _CELL, _CELL).unfold(1, _CELL, _CELL).flatten(2)
    cells = x.nanmedian(-1).values
    cells[(~torch.isnan(x)).sum(-1) < _CELL**2 // 2] = torch.nan
    cells = cells.cpu() - cells.nanmedian().cpu()
    return cells, _full_stars(full), (height, width), spans


def _full_stars(full: Tensor) -> Tensor:
    """``(S, 5)`` column, row and radius of the bright stars, one for each group of full wells,
    and how unsure the column and the row are.

    The charge of a star runs along its column, and sometimes along its rows as well, but the
    star is where the group is thickest. If it is as thick for long, the star may be anywhere
    along it. The radius is that of the largest square that fits.
    """
    x = ~_grown(~_grown(full, 2), 2)  # close single holes
    x = x[: x.shape[0] // 2 * 2, : x.shape[1] // 2 * 2]
    pairs = x[::2, ::2] | x[1::2, ::2] | x[::2, 1::2] | x[1::2, 1::2]
    inside = F.pad(pairs, (1, 1, 1, 1))
    depth = torch.zeros_like(inside, dtype=torch.int16)
    while bool(inside.any()):
        depth += inside
        inside = ~_grown(~inside, 1)
    rows, columns = (t.cpu() for t in torch.nonzero(pairs, as_tuple=True))
    depth = depth[1:-1, 1:-1].cpu()[rows, columns].double()
    if not len(depth):
        return torch.zeros(0, 5, dtype=torch.float64)
    group = _groups(rows, columns, (pairs.shape[0], pairs.shape[1]))
    count = int(group.max()) + 1
    empty = torch.zeros(count, dtype=torch.float64)
    top = empty.scatter_reduce(0, group, depth, "amax")
    core = (depth > 0.8 * top[group]).double()
    size = empty.index_add(0, group, core)
    x, y = (empty.index_add(0, group, core * t) / size for t in (columns, rows))
    along_x, along_y = (
        empty.index_add(0, group, core * (t - middle[group]) ** 2) / size
        for t, middle in ((columns, x), (rows, y))
    )
    round_ = torch.minimum(along_x, along_y)
    unsure = [2 * (v - round_).sqrt() + 1.0 for v in (along_x, along_y)]
    stars = torch.stack((2 * x + 0.5, 2 * y + 0.5, 2 * top, *unsure), 1)
    return stars[2 * top >= _LEAST]


def _grown(x: Tensor, reach: int) -> Tensor:
    """``(H, W)`` true as well where a true pixel is within reach along rows and columns."""
    for axis, size in enumerate(x.shape):
        out = x.clone()
        for k in range(1, min(reach, size - 1) + 1):
            out.narrow(axis, 0, size - k).logical_or_(x.narrow(axis, k, size - k))
            out.narrow(axis, k, size - k).logical_or_(x.narrow(axis, 0, size - k))
        x = out
    return x


def _groups(rows: Tensor, columns: Tensor, shape: tuple[int, int]) -> Tensor:
    """``(N,)`` a number for each pixel, the same for all that hang together."""
    index = torch.full((shape[0] + 1, shape[1] + 1), -1)
    index[rows, columns] = torch.arange(len(rows))
    right, down = index[rows, columns + 1], index[rows + 1, columns]
    own = torch.arange(len(rows))
    one = torch.cat((own[right >= 0], own[down >= 0]))
    two = torch.cat((right[right >= 0], down[down >= 0]))
    name = own
    while True:
        low = torch.minimum(name[one], name[two])
        new = name.scatter_reduce(0, name[one], low, "amin")
        new = new.scatter_reduce(0, name[two], low, "amin")
        new = new[new]
        if torch.equal(new, name):
            return torch.unique(name, return_inverse=True)[1]
        name = new


# ------------------------------------------------------------------ one star
@dataclass(eq=False)
class _Table:
    """Circles while they are fitted, in cells."""

    shift: Tensor
    radius: Tensor
    share: Tensor
    axis: Tensor
    soft: Tensor

    @classmethod
    def of(cls, ghosts: Ghosts) -> _Table:
        rows = [(c.shift, c.radius / _CELL, c.share) for c in ghosts.circles]
        shift, radius, share = torch.tensor(rows, dtype=torch.float64).view(-1, 3).T
        axis = torch.tensor(ghosts.axis, dtype=torch.float64) / _CELL
        soft = torch.tensor(math.hypot(ghosts.blur / _CELL, _CELLS)).double()
        return cls(shift, radius, share, axis, soft)

    @property
    def blur(self) -> float:
        """How soft the edges are without what the cells do to them."""
        return math.sqrt(max(float(self.soft) ** 2 - _CELLS**2, 0.0))

    def centres(self, star: Tensor) -> Tensor:
        """``(J, 2)``"""
        return star - self.shift[:, None] * (star - self.axis)


@dataclass(eq=False)
class _Star:
    """The light around a star, and what its fit says."""

    place: Tensor
    better: Tensor  # where its halo is even on all sides, for the next fit
    where: tuple[Tensor, Tensor, Tensor]
    terms: Callable[[], tuple[Tensor, Tensor]]
    weight: Tensor
    sigma: float
    misfit: Tensor
    inverse: Tensor
    light: Tensor
    amplitude: float
    error: float
    fits: int


def _between(distance: Tensor, places: Sequence[float]) -> Tensor:
    """``(n, len(places) - 1)`` weights of the places, none for the last."""
    at = -1.0 / torch.tensor(places, dtype=torch.float64) ** 2
    value = -1.0 / distance.clamp_min(1.0) ** 2
    k = torch.bucketize(value, at).clamp(1, len(at) - 1)
    part = ((value - at[k - 1]) / (at[k] - at[k - 1])).clamp(0.0, 1.0)
    out = torch.zeros(len(value), len(at), dtype=torch.float64)
    out.scatter_(1, (k - 1)[:, None], (1.0 - part)[:, None])
    out.scatter_(1, k[:, None], part[:, None])
    return out[:, :-1]


def _discs(offset: Tensor, star: Tensor, table: _Table) -> tuple[Tensor, Tensor]:
    """``(J, n)`` distance from the edge of each circle, inward, and the light of a disc of one."""
    centre = table.centres(star) - star
    away = torch.linalg.vector_norm(offset[None] - centre[:, None], dim=-1)
    depth = table.radius[:, None] - away
    return depth, torch.sigmoid(depth / table.soft)


class _Fields:
    """The cells of an exposure around its stars, less the light of the stars fitted so far."""

    def __init__(self, field: GhostField, region: float) -> None:
        self.field, self.region = field, region
        # the halo of a star ends where its fit ends
        self.knots = [
            (*(k for k in knots if k < 0.95 * region), region)
            for knots in (_ROUND, _SIDES)
        ]
        self.cells = field.cells.double().clone()
        self.good = torch.isfinite(self.cells)
        self.noise = 1.4826 * float(self.cells[self.good].abs().median())
        count, height, width = self.cells.shape
        row = (torch.arange(height) + 0.5) * _CELL - 0.5
        column = (torch.arange(width) + 0.5) * _CELL - 0.5
        planes = field.planes
        self.places = (
            planes[:, None, None, :, 0] * column[None, None, :, None]
            + planes[:, None, None, :, 1] * row[None, :, None, None]
            + planes[:, None, None, :, 2]
        )
        flat = self.places.flatten(1, 2)
        self.low, self.high = flat.amin(1), flat.amax(1)
        self.rise = torch.linspace(-1, 1, height, dtype=torch.float64)
        self.stars: list[_Star | None] = [None] * min(_STARS, len(field.stars))
        # the cores of the stars belong to no fit
        for star in field.stars[: len(self.stars), :2]:
            for k in (
                ((self.low < star + _CORE) & (self.high > star - _CORE))
                .all(1)
                .nonzero()
            ):
                self.good[k] &= (
                    torch.linalg.vector_norm(self.places[k] - star, dim=-1) > _CORE
                )

    def fit(self, table: _Table, passes: int, clear: bool = False) -> list[_Star]:
        """Every star, the brightest first, with the light of the others taken off.

        Those without a clear ghost may be left as they are.
        """
        for _ in range(passes):
            for number, old in enumerate(self.stars):
                if clear and (old is None or old.amplitude < 3.0 * old.error):
                    continue
                if old is not None:
                    self.cells.index_put_(old.where, old.light, accumulate=True)
                star = self._fit(self.field.stars[number], table, old)
                if star is not None:
                    self.cells.index_put_(star.where, -star.light, accumulate=True)
                self.stars[number] = star
        return [star for star in self.stars if star is not None]

    def _own(
        self, where: tuple[Tensor, Tensor, Tensor], away: Tensor, seen: Tensor
    ) -> Tensor:
        """``(n,)`` zero for cells that are nearer to another star, for its size.

        In the first fit of a star the light of the others is not known.
        """
        place = self.places[where]
        own = torch.ones(len(place), dtype=torch.float64)
        for other in self.field.stars[: len(self.stars)]:
            apart = torch.linalg.vector_norm(other[:2] - seen[:2])
            if 0 < apart < self.region + _HALO:
                near = torch.linalg.vector_norm(place - other[:2], dim=1)
                own[(near < _HALO) & (near * seen[2] < away * other[2])] = 0.0
        return own

    def _fit(self, seen: Tensor, table: _Table, old: _Star | None) -> _Star | None:
        first, unsure = seen[:2], seen[3:]
        reach = self.region
        if old is None:
            close = ((self.low < first + reach) & (self.high > first - reach)).all(1)
            close = close.nonzero()[:, 0]
            away = torch.linalg.vector_norm(self.places[close] - first, dim=-1)
            inside = (away < reach) & self.good[close]
            k, row, column = inside.nonzero(as_tuple=True)
            place, where = first, (close[k], row, column)
        else:
            place, where = old.better, old.where
            row = where[1]
        offset, terms = self._terms(place, where, table)
        away = torch.linalg.vector_norm(offset, dim=-1)
        halo = 1 + sum(len(k) - 1 for k in (self.knots[0], *2 * self.knots[1:]))
        parts = (terms.shape[1] - halo) // 2
        if len(away) < 10 * terms.shape[1]:
            return None
        # The levels of the amplifiers are nearly right, the rest is free.
        prior = torch.full((terms.shape[1],), 1e-9 / self.noise**2, dtype=torch.float64)
        prior[halo:] = 0.01 / self.noise**2
        prior[halo + parts :] = 1.0 / self.noise**2
        value = self.cells[where]
        if old is None:
            own = self._own(where, away, seen)
            weight, sigma, limits = own, self.noise, _LIMITS
        elif old.fits < 2:
            # the light of the others is known now
            own, weight, sigma, limits = (
                1.0,
                torch.ones_like(old.weight),
                old.sigma,
                _LIMITS,
            )
        else:
            own, weight, sigma, limits = 1.0, old.weight, old.sigma, _LIMITS[-2:]
        for limit in limits:
            weighted = weight[:, None] * terms / sigma**2
            inverse = torch.linalg.inv(weighted.T @ terms + torch.diag(prior))
            best = inverse @ (weighted.T @ value)
            misfit = value - terms @ best
            sigma = max(1.4826 * float(misfit.abs().median()), 1e-6 * self.noise)
            weight = own * (1.0 - (misfit / (limit * sigma)) ** 2).clamp_min(0.0) ** 2
        weighted = weight[:, None] * terms / sigma**2
        inverse = torch.linalg.inv(weighted.T @ terms + torch.diag(prior))
        # Faint galaxies and the flat field are no white noise. What the sectors around the star
        # say, each on its own, tells the error with all of that in it.
        sector = torch.atan2(offset[:, 1], offset[:, 0]) / (2 * math.pi) + 0.5
        sector = (sector * _SECTORS).long().clamp_max(_SECTORS - 1)
        pull = torch.zeros(_SECTORS, terms.shape[1], dtype=torch.float64)
        pull.index_add_(0, sector, weighted * misfit[:, None])
        error = float(torch.linalg.vector_norm(pull @ inverse[0]))
        error = max(error, math.sqrt(float(inverse[0, 0])))
        light = terms[:, :halo] @ best[:halo]
        better = first + _aside(
            away, weight / sigma**2, best[1:halo], place - first, unsure, self.knots
        )
        return _Star(
            place, better, where, partial(self._terms, place, where, table), weight, sigma,
            misfit, inverse, light, float(best[0]), error, 1 if old is None else old.fits + 1,
        )  # fmt: skip

    def _terms(
        self, place: Tensor, where: tuple[Tensor, Tensor, Tensor], table: _Table
    ) -> tuple[Tensor, Tensor]:
        """``(n, 2)`` place of each cell from a star, and ``(n, P)`` what its light is made of:
        the ghost first, then the halo, even and lopsided, then the levels of the amplifiers."""
        offset = self.places[where] - place
        away = torch.linalg.vector_norm(offset, dim=-1)
        parts, level = torch.unique(
            self.field.parts[where[0], where[2]], return_inverse=True
        )
        round_, sides = (_between(away, places) for places in self.knots)
        levels = torch.zeros(len(away), 2 * len(parts), dtype=torch.float64)
        each = torch.arange(len(away))
        levels[each, level] = 1.0
        levels[each, len(parts) + level] = self.rise[where[1]]
        disc = (table.share[:, None] * _discs(offset, place, table)[1]).sum(0)
        light = (
            disc[:, None],
            round_,
            sides * (offset[:, :1] / away[:, None]),
            sides * (offset[:, 1:] / away[:, None]),
            levels,
        )
        return offset, torch.cat(light, 1)


def _aside(
    away: Tensor,
    weight: Tensor,
    halo: Tensor,
    moved: Tensor,
    unsure: Tensor,
    knots: Sequence[Sequence[float]],
) -> Tensor:
    """``(2,)`` how far the star is from the middle of its full wells.

    A halo around another place is brighter on one side, by how much it falls over the distance.
    """
    near = away < _NEAR
    away, weight = away[near], weight[near]
    round_, sides = halo[: len(knots[0]) - 1], halo[len(knots[0]) - 1 :].view(2, -1)
    fall = _between(away - 1, knots[0]) - _between(away + 1, knots[0])
    fall = 0.5 * fall @ round_
    lopsided = _between(away, knots[1]) @ sides.T
    power = ((weight * fall) @ fall).clamp_min(1e-9)
    place = moved + (weight * fall) @ lopsided / power
    return place * unsure**2 / (unsure**2 + 1.0 / power + _PLACE**2)


# ------------------------------------------------------------------ the circles of a filter
@torch.no_grad()
def measure_ghosts(
    fields: Sequence[GhostField], *, known: Ghosts | None = None
) -> Ghosts:
    """Find the circles of the ghosts of one filter, and measure them.

    Ghosts belong to the camera and the filter. One exposure with ten bright stars shows the
    main circles, and a few show the faint ones too. Keep the result, and use it for all other
    exposures with that filter.

    Args:
        fields: exposures with the same filter, from :func:`ghost_field`.
        known: circles that are measured again, before others are looked for.

    Returns:
        The circles, the clearest one first. None if the exposures show none.
    """
    grounds = [_Fields(field, _REGION) for field in fields]
    empty = torch.zeros(0, dtype=torch.float64)
    soft = torch.tensor(_SOFT, dtype=torch.float64)
    table = _Table(empty, empty, empty, torch.zeros(2, dtype=torch.float64), soft)
    errors = torch.zeros(0, 3, dtype=torch.float64)
    if known is not None and known.circles:
        table = _Table.of(known)
        table, errors = _refined(grounds, table)
    while len(table.radius) < _CIRCLES:
        fits = [ground.fit(table, 1 if len(table.radius) else 2) for ground in grounds]
        new = _next_circle([star for own in fits for star in own], table)
        if new is None:
            break
        more = _Table(
            torch.cat((table.shift, new[:1])),
            torch.cat((table.radius, new[1:2])),
            torch.cat((table.share, new[2:])),
            table.axis,
            table.soft,
        )
        more, wrong = _refined(grounds, more)
        if float(more.share[-1].abs()) < _REAL * float(wrong[-1, 2]):
            break
        table, errors = more, wrong
    if len(table.radius):
        table, errors = _refined(grounds, table, blur=True)
    circles = tuple(
        GhostCircle(r * _CELL, k, h, dr * _CELL, dk, dh)
        for k, r, h, (dk, dr, dh) in zip(
            table.shift.tolist(), table.radius.tolist(), table.share.tolist(), errors.tolist()
        )
    )  # fmt: skip
    x, y = (table.axis * _CELL).tolist()
    return Ghosts(circles, (x, y), table.blur * _CELL if circles else 0.0)


def _next_circle(stars: Sequence[_Star], table: _Table) -> Tensor | None:
    """``(3,)`` shift, radius and share of the circle that is still missing most clearly.

    What counts is a step at the edge. Far from it the light may have any smooth shape. The
    votes of each star are in units of what its wrong circles give, so that a galaxy or a bad
    flat field near it costs the star its say.
    """
    first = not len(table.radius)
    looks = [_edges(star, table.axis) for star in stars]
    if not looks:
        return None
    pull = torch.stack([a for a, _ in looks])
    power = torch.stack([b for _, b in looks])
    seen = power > 0.02 * power.amax((1, 2), keepdim=True)
    z = torch.where(seen, pull / power.clamp_min(1e-30).sqrt(), 0.0)
    for one, there in zip(z, seen):
        if bool(there.any()):
            one /= max(1.4826 * float(one[there].abs().median()), 1.0)
    enough = seen.sum(0) >= min(3, len(stars))
    if first:
        score = z.clamp(-_VOTE, _VOTE).sum(0) / seen.sum(0).clamp_min(1).sqrt()
        share = torch.ones_like(score)
    else:
        light = z.new_tensor(
            [s.amplitude if s.amplitude > 3 * s.error else 0.0 for s in stars]
        )
        expected = light[:, None, None] * power.clamp_min(0).sqrt()
        expected = torch.where(seen, expected, 0.0).clamp_max(20.0)
        total = (expected**2).sum(0).clamp_min(1e-30)
        share = (expected * z).sum(0) / total
        score = (expected * z.clamp(-_VOTE, _VOTE)).sum(0) / total.sqrt()
    score = torch.where(enough, score, 0.0)
    some = score[score != 0].abs()
    if not len(some):
        return None
    score = score / (1.4826 * some.median())
    k, r = divmod(int((score if first else score.abs()).argmax()), score.shape[1])
    if float(score[k, r].abs()) < _CLEAR:
        return None
    return score.new_tensor([_SHIFTS[k], _RADII[0] + r, float(share[k, r])])


def _edges(star: _Star, axis: Tensor) -> tuple[Tensor, Tensor]:
    """For every shift and radius how much light steps at that edge, and the weight of that."""
    saw = torch.arange(-_STRIP + 0.5, _STRIP, 1.0, dtype=torch.float64)
    saw = -saw.sign() * (1.0 - saw.abs() / _STRIP)
    weighted = star.weight / star.sigma**2
    offset, terms = star.terms()
    x = torch.cat(
        (
            (weighted * star.misfit)[:, None],
            weighted[:, None],
            weighted[:, None] * terms,
        ),
        1,
    ).float()
    from_axis = star.place - axis
    distance = float(torch.linalg.vector_norm(from_axis))
    known: dict[int, tuple[Tensor, Tensor]] = {}
    pulls, powers = [], []
    for shift in _SHIFTS:
        # centres that lie closer than a cell to each other see the same edges
        step = round(shift * distance / 0.7)
        if step not in known:
            known[step] = _strips(star, x, offset, shift * from_axis, saw)
        pull, power = known[step]
        pulls.append(pull)
        powers.append(power)
    return torch.stack(pulls), torch.stack(powers)


def _strips(
    star: _Star, x: Tensor, offset: Tensor, moved: Tensor, saw: Tensor
) -> tuple[Tensor, Tensor]:
    """The step at the edge of each circle around one centre, and the weight of it."""
    away = torch.linalg.vector_norm(offset + moved, dim=1)
    count = int(_RADII[1] - _RADII[0]) + 1
    size = count - 1 + 2 * _STRIP
    ring = (away - _RADII[0] + _STRIP + 1).floor().long().clamp(0, size + 1)
    sums = torch.zeros(size + 2, x.shape[1], dtype=x.dtype).index_add_(0, ring, x)
    strips = sums[1:-1].double().unfold(0, 2 * _STRIP, 1)
    edge = (strips * saw).sum(-1)
    others = edge[:, 2:]
    power = (strips[:, 1] * saw**2).sum(-1)
    power = power - ((others @ star.inverse) * others).sum(1)
    # A third of the circle at least must be seen, and all of it lie in the region.
    radii = _RADII[0] + torch.arange(count, dtype=torch.float64)
    whole = 2 * math.pi * radii * 2 * _STRIP * 0.6 / star.sigma**2
    seen = strips[:, 1].sum(-1) > whole / 3
    seen &= radii + torch.linalg.vector_norm(moved) + _STRIP < _REGION - 10
    return edge[:, 0], torch.where(seen, power, 0.0)


def _refined(
    grounds: Sequence[_Fields], table: _Table, blur: bool = False
) -> tuple[_Table, Tensor]:
    """All circles together, each star with its own light, and the errors of the circles.

    How soft their edges are is measured last. Two circles of nearly one size would else be taken
    for a single one with soft edges.
    """
    count = len(table.radius)
    errors = torch.zeros(count, 3, dtype=torch.float64)
    for round_ in range(_ROUNDS):
        fits = [ground.fit(table, 1, round_ > 0) for ground in grounds]
        stars = [star for own in fits for star in own]
        parts = [_normal(s, table) for s in stars if s.amplitude > _REAL * s.error]
        if not parts:
            return table, torch.full_like(errors, math.inf)
        matrix = torch.stack([m for m, _ in parts]).sum(0)
        vector = torch.stack([v for _, v in parts]).sum(0)
        # The first share is one by definition. The axis is near the middle.
        matrix = matrix + torch.diag(1e-9 * matrix.diagonal() + 1e-9)
        matrix[2 * count, 2 * count] += 1e18
        prior = torch.tensor([1e-4, 1e-4, 1.0 if blur else 1e18]).double()
        matrix[-3:, -3:] += torch.diag(prior)
        usual = torch.cat((table.axis, table.soft[None] - _SOFT))
        vector = torch.cat((vector[:-3], vector[-3:] - prior * usual))
        inverse = torch.linalg.inv(matrix)
        step = inverse @ vector
        table = _Table(
            table.shift + step[:count].clamp(-0.004, 0.004),
            table.radius + step[count : 2 * count].clamp(-2.0, 2.0),
            table.share + step[2 * count : 3 * count].clamp(-0.3, 0.3),
            table.axis + step[-3:-1].clamp(-50.0, 50.0),
            (table.soft + step[-1].clamp(-0.2, 0.2)).clamp(_CELLS, 4.0),
        )
        table.share[0] = 1.0
        # The stars differ by more than their noise, so they tell the errors.
        off = torch.stack([v - m @ step for m, v in parts]) @ inverse
        errors = off.square().sum(0).sqrt()[: 3 * count].view(3, count).T
        moved = step[: 3 * count].view(3, count).T
        if round_ and bool((moved.abs() <= 0.1 * errors).all()):
            break
    return table, errors


def _normal(star: _Star, table: _Table) -> tuple[Tensor, Tensor]:
    """Equations for the shifts, radii and shares of the circles, for the axis and for how soft the
    edges are, from one star whose own light, halo and levels are free."""
    offset, own = star.terms()
    depth, disc = _discs(offset, star.place, table)
    light = star.amplitude * table.share[:, None] * disc * (1.0 - disc) / table.soft
    centre = table.centres(star.place) - star.place
    ray = offset[None] - centre[:, None]
    ray = ray / (table.radius[:, None] - depth).clamp_min(1e-6)[..., None]
    from_axis = star.place - table.axis
    # the edge moves in where the centre moves away
    by_shift = -light * (ray @ from_axis)
    by_axis = (light[..., None] * table.shift[:, None, None] * ray).sum(0)
    by_soft = -(light * depth).sum(0) / table.soft
    terms = (by_shift, light, star.amplitude * disc, by_axis.T, by_soft[None])
    terms = torch.cat(terms).T
    weighted = star.weight[:, None] * terms / star.sigma**2
    shared = weighted.T @ own
    matrix = weighted.T @ terms - shared @ star.inverse @ shared.T
    return matrix, weighted.T @ star.misfit


# ------------------------------------------------------------------ light
@torch.no_grad()
def ghost_light(field: GhostField, ghosts: Ghosts) -> list[GhostLight | None]:
    """What the ghosts of the bright stars add to the detectors of an exposure.

    The table says where the circles are. How bright they are is measured for each star on the
    exposure itself, and what is not clearly there is left out.

    Args:
        field: the exposure, from :func:`ghost_field`.
        ghosts: the circles of its filter, from :func:`measure_ghosts`.

    Returns:
        One entry per detector, to be given to :func:`find_defects`. It is ``None`` where no
        ghost lands.
    """
    lights: list[GhostLight | None] = [None] * len(field.shapes)
    if not ghosts.circles or not len(field.stars):
        return lights
    table = _Table.of(ghosts)
    reach = float(table.radius.max()) + 40.0
    stars = _Fields(field, min(reach, _REGION)).fit(table, 2)
    stars = [star for star in stars if star.amplitude > _REAL * star.error]
    for number, shape in enumerate(field.shapes):
        plane = field.planes[number]
        back = torch.linalg.inv(plane[:, :2])
        size = float(torch.linalg.det(plane[:, :2]).abs().sqrt())
        rows, errors = [], []
        for star in stars:
            centres = (table.centres(star.place) - plane[:, 2]) @ back.T
            radius = table.radius / size
            low, high = centres - radius[:, None], centres + radius[:, None]
            edge = torch.tensor([shape[1], shape[0]], dtype=torch.float64)
            if not bool(((high > 0) & (low < edge)).all(1).any()):
                continue
            inside = star.amplitude * table.share
            rows.append(torch.cat((centres, radius[:, None], inside[:, None]), 1))
            errors.append(star.error * table.share.abs())
        if rows:
            lights[number] = GhostLight(
                torch.cat(rows),
                torch.cat(errors),
                shape,
                len(table.radius),
                table.blur / size,
            )
    return lights
