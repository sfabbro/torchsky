"""Ghosts: light of bright stars that reflects inside a camera and lands out of focus around them.

Light that is reflected twice, at a filter, a lens or the detector, comes to a focus elsewhere.
On the detector it is a wide disc, the picture of the mirror, with the shadows of all that stands
in the light. Every star throws the same discs, each as bright as the star, and their centres move
away from the star with its distance from the axis. So a few numbers describe the ghosts of a
filter: for each circle its radius, how far it moves, and its brightness relative to the first
one. One map of the mirror describes the shadows in all of them (``_pupil.py``).

A disc has a sharp edge, and nothing else around a star has one of that size. Everything smooth
is therefore left to the star itself: its wide halo may have any round shape and be brighter on
one side. The edges of all bright stars of a few exposures are laid on each other for every
radius and every shift, and each star has one vote of bounded size. Plain discs and holes are
found first. Then the map takes the place of the holes, everything is fitted together, and the
search goes on with the shadows in place.

The camera and the arms stand far in front of the mirror, so their shadows move a little over each
disc with the place of the star. On most large telescopes the detectors also turn against the arms
during the night. How far is measured on each exposure.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

from torchsky.device import _to

from ._background import check_image, usable_pixels
from ._mosaic import _planes
from ._pupil import HALF, SIZE, Glow, find_pupil, look_up, through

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
_SHIFTS = tuple(0.003 * k for k in range(-50, 51))
# Half of the width of the strip around an edge that counts in the search. How soft the edges are
# taken to be in the search, because the air blurs them, and how soft the cells alone make them.
_STRIP, _SOFT, _CELLS = 8, 0.2, 0.16
# Cells further off than so many times the noise do not count. It is let in slowly, or the fit might
# find a place where all the light of a ghost is left out.
_LIMITS = (32.0, 32.0, 16.0, 16.0, 8.0, 8.0, 4.0, 4.0, 4.0, 4.0)
# The light this close to another star is left out until that one is fitted.
_HALO = 30.0
# The halo this close to a star tells its place where its full wells do not, but not better than
# this. Further out it is ghosts that make it brighter on one side, and they tell it better.
_NEAR, _PLACE = 13.0, 0.3
# How far the axis is from the middle of the detectors, how far it moves because the camera does
# not sit at the same place on every night, and how far the centre of a circle may be from the
# line between star and axis. Plain discs with a hole are too rough to tell the last two.
_AXIS, _MOVES, _BESIDE = 25.0, 25.0, 1.0
_FIXED = 1e18
# Stars that are fitted on an exposure, and the least radius of their full wells in pixels.
_STARS, _LEAST = 40, 4
# Score of a circle in units of what the wrong ones have, the largest vote of a star, and the
# signal-to-noise ratio of a ghost that is taken for real.
_CLEAR, _VOTE, _REAL = 6.0, 8.0, 5.0
# Circles of one filter at most, rounds of the fit of all of them, and how often the map of the
# mirror is made again at the end.
_CIRCLES, _ROUNDS, _MAPS = 6, 5, 3
# Step of the search for the direction of the arms, in radians.
_TURN = math.radians(0.5)
# By this share the misfit changes from one fit to the next when nothing is wrong, because each
# fit weighs the cells anew.
_FLICKER = 1e-3
# Stars that tell which discs are needed and how far the telescope is turned against the detectors,
# and those that the map is made from. By how much a more complicated answer must fit better to be
# taken, in units of the logarithm of the likelihood, and how far shadows move at most, in radii.
_TELLING, _MAPPING, _SURE, _FURTHEST = 6, 16, 10.0, 0.3
# Sectors around a star. What they agree on tells the error of its ghost.
_SECTORS = 16
# What the discs do not have right, as a share of their light, without and with a map of the mirror.
_PLAIN, _MAPPED = 0.15, 0.08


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
        beside: how far the centre lies from that line, in pixels along the columns and the rows
            of the first detector, because the surfaces that reflect are tilted.
    """

    radius: float
    shift: float
    share: float
    radius_error: float = 0.0
    shift_error: float = 0.0
    share_error: float = 0.0
    beside: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, eq=False)
class Ghosts:
    """The ghosts of one filter.

    Args:
        circles: the first one has a share of one.
        axis: place of the axis on the detectors, in pixels from the middle of all of them, along
            the columns and the rows of the first one.
        blur: how soft the edges are, in pixels: at this distance outside of a circle 27% of its
            light are left, and at twice of it 12%.
        pupil: ``(M, M)`` how much light gets through each part of the mirror, the same for all
            circles: about one, and zero in the shadow of the camera and its arms. It reaches
            from -1.2 to 1.2 radii along the columns and the rows of the first detector. ``None``
            if every circle is an even disc. It belongs to the telescope, not to the filter.
        drift: how far the shadows move over a disc with the place of the star, in radii for each
            pixel from the middle of the detectors, because they stand far in front of the mirror.
    """

    circles: tuple[GhostCircle, ...]
    axis: tuple[float, float] = (0.0, 0.0)
    blur: float = 0.0
    pupil: Tensor | None = None
    drift: float = 0.0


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
        circles: ``(G, 6)`` column and row of the centre, radius, all in pixels, the light inside,
            in the unit of the data, and how far the shadows are from the middle, in radii. The
            circles of a star follow each other.
        errors: ``(G,)`` standard deviation of that light.
        shape: rows and columns of the detector.
        per_star: how many circles each star has.
        blur: how soft the edges are, in pixels.
        turn: ``(2, 2)`` takes columns and rows of the detector to those of the map.
        pupil: the map of the mirror of :class:`Ghosts`.
    """

    circles: Tensor
    errors: Tensor
    shape: tuple[int, int]
    per_star: int
    blur: float
    turn: Tensor
    pupil: Tensor | None = None

    def maps(self, device: Any = None) -> tuple[Tensor, Tensor]:
        """``(H, W)`` mean and variance of what ghosts add to each pixel."""
        height, width = self.shape
        mean = torch.zeros(height, width, device=device)
        variance = torch.zeros_like(mean)
        soft = max(self.blur, 0.1)
        x = torch.arange(width, dtype=torch.float32, device=device)
        y = torch.arange(height, dtype=torch.float32, device=device)
        pupil = self.pupil
        if pupil is not None:
            pupil = _to(pupil, mean.device, mean.dtype)[None, None]
        wrong = _PLAIN if pupil is None else _MAPPED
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
            whole = torch.zeros_like(light)
            for u, v, radius, inside, *shadow in star:
                dx, dy = x[left:right] - u, y[low:high] - v
                away = torch.hypot(dx, dy[:, None])
                disc = inside * torch.sigmoid((radius - away) / soft)
                whole += disc
                if pupil is not None:
                    disc = disc * self._through(pupil, dx, dy, radius, shadow)
                light += disc
            mean[here] += light
            relative = float(errors[0]) / abs(star[0][3])
            # the edges of the shadows are not perfect, so the dark places are as unsure
            variance[here] += (relative * light) ** 2 + (wrong * whole) ** 2
        return mean, variance

    def _through(
        self, pupil: Tensor, dx: Tensor, dy: Tensor, radius: float, shadow: list[float]
    ) -> Tensor:
        """How much light the mirror gives to each pixel."""
        turn = self.turn.tolist()
        places = [
            ((a * dx + b * dy[:, None]) / radius - off) / HALF
            for (a, b), off in zip(turn, shadow)
        ]
        grid = torch.stack(places, -1)[None]
        return F.grid_sample(
            pupil, grid, mode="bilinear", padding_mode="border", align_corners=False
        )[0, 0]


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
    beside: Tensor
    axis: Tensor
    soft: Tensor
    drift: Tensor
    pupil: Tensor | None = None
    turn: float = 0.0  # of the map on the detectors, in radians
    known: Tensor | None = None  # the map of other ghosts

    @classmethod
    def of(cls, ghosts: Ghosts) -> _Table:
        rows = [
            (c.shift, c.radius / _CELL, c.share, *(b / _CELL for b in c.beside))
            for c in ghosts.circles
        ]
        table = torch.tensor(rows, dtype=torch.float64).view(-1, 5)
        axis = torch.tensor(ghosts.axis, dtype=torch.float64) / _CELL
        soft = torch.tensor(math.hypot(ghosts.blur / _CELL, _CELLS)).double()
        drift = torch.tensor(ghosts.drift * _CELL, dtype=torch.float64)
        pupil = None if ghosts.pupil is None else ghosts.pupil.double().cpu()
        shift, radius, share = table[:, 0], table[:, 1], table[:, 2]
        beside = table[:, 3:]
        return cls(shift, radius, share, beside, axis, soft, drift, pupil, known=pupil)

    @property
    def blur(self) -> float:
        """How soft the edges are without what the cells do to them."""
        return math.sqrt(max(float(self.soft) ** 2 - _CELLS**2, 0.0))

    @property
    def back(self) -> Tensor:
        """``(2, 2)`` takes directions on the detectors to those of the map."""
        cos, sin = math.cos(self.turn), math.sin(self.turn)
        return torch.tensor([[cos, sin], [-sin, cos]], dtype=torch.float64)

    def centres(self, star: Tensor) -> Tensor:
        """``(J, 2)``"""
        return star - self.shift[:, None] * (star - self.axis) + self.beside


@dataclass(eq=False)
class _Star:
    """The light around a star, and what its fit says."""

    place: Tensor
    better: Tensor  # where its ghosts and its halo say it is, for the next fit
    guess: Tensor  # where its halo alone is even on all sides
    where: tuple[Tensor, Tensor, Tensor]
    table: _Table  # with the axis of its exposure
    terms: Callable[[], tuple[Tensor, Tensor, Tensor | None]]
    prior: Tensor
    weight: Tensor
    sigma: float
    rough: Tensor  # by how much more a cell may be off, because the ghosts are not quite right
    misfit: Tensor
    inverse: Tensor
    light: Tensor
    amplitude: float
    error: float
    trust: (
        float  # weight of its cells, less than one because their errors hang together
    )
    fits: int
    after: tuple[Tensor, float]  # weight and noise for the next fit
    # equations for the table, if its ghost is clear
    normal: tuple[Tensor, Tensor] | None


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


@dataclass(eq=False)
class _Disc:
    """One circle on the cells around a star."""

    rows: Tensor  # the cells that it reaches
    ray: Tensor  # from its centre to each of them
    away: Tensor
    light: Tensor  # of an even disc of one
    places: Tensor  # (n, q, 2) where on the mirror the parts of each cell are


def _discs(
    offset: Tensor, star: Tensor, table: _Table, seen_from: Tensor | None = None
) -> list[_Disc]:
    """Every circle. The shadows lie where a star at the last place has them, if it is given."""
    out = []
    centres = table.centres(star) - star
    moved, back = table.drift * (star if seen_from is None else seen_from), table.back
    for centre, radius in zip(centres, table.radius):
        ray = offset - centre
        away = torch.linalg.vector_norm(ray, dim=1)
        rows = (away < radius + 10 * table.soft).nonzero()[:, 0]
        ray, away = ray[rows], away[rows]
        # a cell of a small disc covers several points of the map
        count = max(1, math.ceil(SIZE / (3 * HALF * float(radius))))
        line = (torch.arange(count, dtype=torch.float64) + 0.5) / count - 0.5
        parts = torch.cartesian_prod(line, line)
        places = ((ray[:, None] + parts) / radius - moved) @ back.T
        light = torch.sigmoid((radius - away) / table.soft)
        out.append(_Disc(rows, ray, away, light, places))
    return out


def _shine(
    offset: Tensor, star: Tensor, table: _Table, seen_from: Tensor | None = None
) -> Tensor:
    """``(n,)`` light of the ghosts of a star, the first disc of one."""
    out = torch.zeros(len(offset), dtype=torch.float64)
    for share, disc in zip(table.share, _discs(offset, star, table, seen_from)):
        light = disc.light
        if table.pupil is not None:
            light = light * through(table.pupil, disc.places).mean(1)
        out.index_add_(0, disc.rows, share * light)
    return out


def _slopes(
    offset: Tensor, star: Tensor, table: _Table
) -> tuple[Tensor, Tensor, Tensor]:
    """``(n,)`` the light of :func:`_shine`, and how it changes: ``(n, 5 J + 4)`` with the shifts,
    the radii, the shares and the places of the circles, with the axis, with how soft the edges
    are and with the drift, and ``(n, 2)`` with the place of the star."""
    count, size = len(table.radius), len(offset)
    out = torch.zeros(size, 5 * count + 4, dtype=torch.float64)
    by_place = torch.zeros(size, 2, dtype=torch.float64)
    from_axis = star - table.axis
    for j, disc in enumerate(_discs(offset, star, table)):
        rows, light, radius = disc.rows, disc.light, table.radius[j]
        through, slope = torch.ones_like(light), torch.zeros_like(disc.ray)
        if table.pupil is not None:
            through, slope = look_up(table.pupil, disc.places)
            through, slope = through.mean(1), slope.mean(1) @ table.back
        edge = light * (1 - light) / table.soft * through
        slope = light[:, None] * slope
        ray = disc.ray / disc.away.clamp_min(1e-6)[:, None]
        by_centre = edge[:, None] * ray - slope / radius
        by_radius = edge - (slope * disc.ray).sum(1) / radius**2
        share, shift = table.share[j], table.shift[j]
        out[rows, j] = -share * (by_centre @ from_axis)
        out[rows, count + j] = share * by_radius
        out[rows, 2 * count + j] = light * through
        out[rows, 3 * count + 2 * j : 3 * count + 2 * j + 2] = share * by_centre
        out[rows, -4:-2] += share * shift * by_centre
        out[rows, -2] -= share * edge * (radius - disc.away) / table.soft
        out[rows, -1] -= share * (slope @ star)
        by_place[rows] += share * ((1 - shift) * by_centre - table.drift * slope)
    return out[:, 2 * count : 3 * count] @ table.share, out, by_place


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
        # medians of whole numbers may be the same in more than half of the cells
        off = self.cells[self.good].abs().sort().values
        usual = float(off[: math.ceil(0.9 * len(off))].mean())
        self.noise = max(1.4826 * float(off[len(off) // 2]), usual, 1e-30)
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
        # how far the axis is from its usual place on this exposure
        self.moved = torch.zeros(2, dtype=torch.float64)
        # and how far the telescope is turned against them, in radians, once that is known. The
        # map is made for the exposure that is steady.
        self.turn: float | None = None
        self.steady = False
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

    def fit(
        self,
        table: _Table,
        clear: bool = False,
        equations: bool = False,
        most: int = _STARS,
    ) -> list[_Star]:
        """Every star, the brightest first, with the light of the others taken off.

        Those without a clear ghost may be left as they are, or all but those whose ghosts tell
        most. The equations for the table are made if they are asked for.
        """
        table = replace(table, axis=table.axis + self.moved, turn=self.turn or 0.0)
        chosen = [s for s in self.stars if s is not None and s.amplitude > 3 * s.error]
        chosen = _brightest(chosen)[:most]
        for number, old in enumerate(self.stars):
            if clear and not any(old is one for one in chosen):
                continue
            if old is not None:
                self.cells.index_put_(old.where, old.light, accumulate=True)
            star = self._fit(self.field.stars[number], table, old, equations)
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

    def _fit(
        self, seen: Tensor, table: _Table, old: _Star | None, equations: bool
    ) -> _Star | None:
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
        sure = old is not None and old.amplitude > 3.0 * old.error
        before = old.amplitude if old is not None and sure else 0.0
        offset, terms, slopes = self._terms(place, where, table, before, equations)
        away = torch.linalg.vector_norm(offset, dim=-1)
        halo = 1 + sum(len(k) - 1 for k in (self.knots[0], *2 * self.knots[1:]))
        parts = (terms.shape[1] - halo - 2) // 2
        if len(away) < 10 * terms.shape[1]:
            return None
        # The levels of the amplifiers are nearly right, the rest is free.
        prior = torch.full((terms.shape[1],), 1e-9 / self.noise**2, dtype=torch.float64)
        prior[halo:] = 0.01 / self.noise**2
        prior[halo + parts :] = 1.0 / self.noise**2
        # the ghosts tell how far the star is from the place that was taken
        prior[-2:] = _FIXED if table.pupil is None else 1.0 / _PLACE**2
        usual = torch.zeros_like(prior)
        if old is not None:
            usual[-2:] = prior[-2:] * (old.guess - place)
        value = self.cells[where]
        if old is None:
            own = self._own(where, away, seen)
            weight, sigma, limits = own, self.noise, _LIMITS
        elif old.fits < 2:
            # the light of the others is known now
            own = torch.ones(len(away), dtype=torch.float64)
            weight, sigma, limits = own, old.sigma, _LIMITS[3:]
        else:
            # one step for each step of the circles
            own, (weight, sigma), limits = 1.0, old.after, _LIMITS[-1:]
        rough = torch.ones(len(away), dtype=torch.float64)
        if table.pupil is not None and before:
            rough = (1.0 + (_MAPPED * before / sigma * terms[:, 0]) ** 2).sqrt()
        own = own / rough**2
        weight = weight / rough**2 if old is None or old.fits < 2 else weight
        last, best, after = math.inf, usual, (weight, sigma)
        for limit in limits:
            weight, sigma = after
            weighted = (weight / sigma**2)[:, None] * terms
            inverse = torch.linalg.inv(weighted.T @ terms + torch.diag(prior))
            best = inverse @ (weighted.T @ value + usual)
            step = abs(float(best[0]) - last) / math.sqrt(float(inverse[0, 0]))
            last = float(best[0])
            misfit = value - terms @ best
            off = misfit.abs() / rough
            noise = max(1.4826 * float(off.median()), 1e-6 * self.noise)
            after = own * (1.0 - (off / (limit * noise)) ** 2).clamp_min(0) ** 2, noise
            if limit == limits[-1] and step < 0.05:
                break
        # Faint galaxies and the flat field are no white noise. What the sectors around the star
        # say, each on its own, tells the error with all of that in it.
        sector = torch.atan2(offset[:, 1], offset[:, 0]) / (2 * math.pi) + 0.5
        sector = (sector * _SECTORS).long().clamp_max(_SECTORS - 1)
        pull = torch.zeros(_SECTORS, terms.shape[1], dtype=torch.float64)
        pull.index_add_(0, sector, weighted * misfit[:, None])
        error = float(torch.linalg.vector_norm(pull @ inverse[0]))
        alone = math.sqrt(float(inverse[0, 0]))
        error = max(error, alone)
        amplitude = float(best[0])
        light = terms[:, :halo] @ best[:halo] + terms[:, -2:] @ best[-2:]
        guess = first + _aside(
            away, weight / sigma**2, best[1:halo], place - first, unsure, self.knots
        )
        better = guess
        if old is not None:
            better = place + best[-2:] + guess - old.guess
        again = partial(self._terms, place, where, table, before)
        trust, normal = (alone / error) ** 2, None
        if slopes is not None and amplitude > _REAL * error:
            # those for all numbers of the table, while its own light, halo, levels and place are
            # free, in the order of the slopes
            slopes = amplitude * slopes
            pulled = (weight / sigma**2)[:, None] * slopes
            shared = pulled.T @ terms
            matrix = pulled.T @ slopes - shared @ inverse @ shared.T
            normal = trust * matrix, trust * (pulled.T @ misfit)
        return _Star(
            place, better, guess, where, table, again, prior, weight, sigma, rough, misfit, inverse,
            light, amplitude, error, trust, 1 if old is None else old.fits + 1, after, normal,
        )  # fmt: skip

    def move(self, step: Tensor) -> None:
        """Correct where the axis is on this exposure."""
        self.moved = self.moved + step.clamp(-_MOVES, _MOVES)

    def settle(self, table: _Table) -> list[_Star]:
        """The stars with clear ghosts, with the axis and the turn that they give for this
        exposure."""
        new = not any(star is not None for star in self.stars)
        self.fit(table, not new)
        # the light of the others is not known in the first fit
        self.fit(table, not new)
        if table.pupil is None:
            return self.clear()
        if self.turn is None and not self.steady:
            self.turn = self._direction()
            if self.turn:
                # Upside down the arms of most telescopes look nearly the same. Try both.
                before, ends = self.state(), []
                for turn in (self.turn, self.turn - math.copysign(math.pi, self.turn)):
                    self.back_to(before)
                    self.turn = turn
                    self.look_again()
                    self._settle(table)
                    ends.append(self.state())
                if _advantage(ends[0][0], ends[1][0]) > 0:
                    self.back_to(ends[0])
                return self.clear()
        self._settle(table)
        return self.clear()

    def clear(self) -> list[_Star]:
        """The stars with clear ghosts."""
        return [star for star in self.stars if star is not None and _clear(star)]

    def _settle(self, table: _Table) -> None:
        """Find the axis and the turn with the stars whose ghosts tell most, then fit all."""
        for passes in range(_ROUNDS):
            self.fit(table, True, True, _MAPPING)
            stars = _brightest(self.clear())[:_MAPPING]
            if not stars:
                break
            if self.turn_with(stars):
                continue
            moved = self.move_with(stars, len(table.radius))
            if moved * float(table.shift.abs().max()) < 0.01:
                break
        self.fit(table, True)

    def _direction(self) -> float:
        """The turn that explains the shadows best, or none if that is not clearly better."""
        stars = self.clear()
        rough = _scores(stars, every=5)
        turns = [4 * k * _TURN for k in range(-90, 90)]
        turns.sort(key=rough, reverse=True)
        return _clearest(turns[: len(turns) // 10], _scores(stars))

    def move_with(self, stars: Sequence[_Star], count: int) -> float:
        """Take the axis that the ghosts of these stars give if the circles are right, and tell by
        how much that moves it."""
        axis = slice(5 * count, 5 * count + 2)
        own = torch.eye(2, dtype=torch.float64) / _MOVES**2
        pull = -self.moved / _MOVES**2
        for matrix, vector in (star.normal for star in stars if star.normal):
            own, pull = own + matrix[axis, axis], pull + vector[axis]
        step = torch.linalg.solve(own, pull)
        self.move(step)
        return float(torch.linalg.vector_norm(step))

    def turn_with(self, stars: Sequence[_Star]) -> bool:
        """Take the direction of the arms that the ghosts of these stars show, and tell if it is
        so far from the last one that the stars must be fitted again before anything else.

        The mount of most large telescopes turns the detectors against the arms during the night.
        """
        if self.steady:
            return False
        near = [(self.turn or 0.0) + k * _TURN for k in range(-3, 4)]
        self.turn = _clearest(near, _scores(stars), True)
        far = abs(self.turn - stars[0].table.turn) > 2 * _TURN
        if far:
            self.look_again()
        return far

    def state(self) -> tuple[Any, ...]:
        """All that a fit changes."""
        return list(self.stars), self.cells.clone(), self.moved, self.turn

    def back_to(self, state: tuple[Any, ...]) -> None:
        self.stars, self.cells = list(state[0]), state[1].clone()
        self.moved, self.turn = state[2:]

    def look_again(self) -> None:
        """Let all cells take part in the next fit, because more is known about the ghosts."""
        for star in self.stars:
            if star is not None:
                star.fits = 1

    def _terms(
        self,
        place: Tensor,
        where: tuple[Tensor, Tensor, Tensor],
        table: _Table,
        amplitude: float,
        equations: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """``(n, 2)`` place of each cell from a star, and ``(n, P)`` what its light is made of:
        the ghost first, then the halo, even and lopsided, then the levels of the amplifiers, and
        what changes if the star is further along the columns or the rows. If they are needed for
        the equations, also what changes with the table."""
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
        along, slopes = torch.zeros(len(away), 2, dtype=torch.float64), None
        if amplitude or equations:
            ghost, slopes, along = _slopes(offset, place, table)
        else:
            ghost = _shine(offset, place, table)
        light = (
            ghost[:, None],
            round_,
            sides * (offset[:, :1] / away[:, None]),
            sides * (offset[:, 1:] / away[:, None]),
            levels,
            amplitude * along,
        )
        return offset, torch.cat(light, 1), slopes if equations else None


class _Look:
    """How well the ghosts of a star fit another map, or one that lies otherwise."""

    def __init__(self, star: _Star, every: int = 1) -> None:
        self.star = star
        offset, terms, weight = _open(star)
        value = star.misfit + star.amplitude * terms[:, 0]
        self.offset, others = offset[::every], terms[::every, 1:-2]
        self.weight, value = weight[::every], value[::every]
        self.weighted = self.weight[:, None] * others
        prior = torch.diag(star.trust * star.prior[1:-2])
        self.inverse = torch.linalg.inv(self.weighted.T @ others + prior)
        pull = self.inverse @ (self.weighted.T @ value)
        self.seen = self.weight * value - self.weighted @ pull

    def score(self, table: _Table, seen_from: Tensor | None = None) -> float:
        """What the ghosts take off the misfit of the star, in units of the logarithm of the
        likelihood."""
        light = _shine(self.offset, self.star.place, table, seen_from)
        shared = self.weighted.T @ light
        power = (self.weight * light) @ light - shared @ self.inverse @ shared
        pull = float(self.seen @ light)
        return 0.5 * pull * abs(pull) / max(float(power), 1e-30)


def _scores(stars: Sequence[_Star], every: int = 1) -> Callable[[float], float]:
    """How well the ghosts of the stars that tell most fit for each direction of the arms, by all
    cells or by some of them."""
    looks = [_Look(star, every) for star in _brightest(stars)[:_TELLING]]

    def score(turn: float) -> float:
        return sum(one.score(replace(one.star.table, turn=turn)) for one in looks)

    return score


def _brightest(stars: Sequence[_Star]) -> list[_Star]:
    """The stars, those first whose ghosts tell most."""
    return sorted(stars, key=lambda s: -s.trust * (s.amplitude / s.sigma) ** 2)


def _clearest(
    values: Sequence[float], score: Callable[[float], float], between: bool = False
) -> float:
    """The value with the highest score, but zero if that is not clearly better, or, if they are
    close to each other, the highest point of the curve through all scores."""
    scores = [score(value) for value in values]
    best = values[scores.index(max(scores))]
    if not between:
        return best if max(scores) > score(0.0) + _SURE else 0.0
    middle = values[len(values) // 2]
    x = torch.tensor(values, dtype=torch.float64) - middle
    line = torch.stack((torch.ones_like(x), x, x**2), 1)
    curve = torch.linalg.lstsq(line, x.new_tensor(scores)[:, None]).solution[:, 0]
    if curve[2] >= 0:
        return best
    top = float(-0.5 * curve[1] / curve[2])
    return middle + min(max(top, float(x[0])), float(x[-1]))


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
    """Find the circles of the ghosts of one filter and the shadows in them, and measure them.

    Ghosts belong to the camera and the filter. One exposure with ten bright stars shows the
    main circles, and a few show the faint ones too. Keep the result, and use it for all other
    exposures with that filter.

    Args:
        fields: exposures with the same filter, from :func:`ghost_field`.
        known: circles that are measured again, before others are looked for. Its map of the
            mirror is changed only where these exposures are clearly at odds with it. So the map
            of the filter with the brightest ghosts can serve all others of the same telescope:
            give ``Ghosts((), pupil=other.pupil, drift=other.drift)``.

    Returns:
        The circles, the clearest one first, and the map of the mirror. No circles if the
        exposures show none.
    """
    grounds = [_Fields(field, _REGION) for field in fields]
    table = _Table.of(known or Ghosts(()))
    errors = torch.zeros(len(table.radius), 3, dtype=torch.float64)
    if len(table.radius):
        table, errors = _refined(grounds, table)
        if table.pupil is not None:
            table = _mapped(grounds, table)
    else:
        table.soft = torch.tensor(_SOFT, dtype=torch.float64)
    if not len(table.radius) or table.pupil is None:
        # plain discs and holes first: with a disc missing the map would be wrong
        known_map = table.pupil, table.drift
        table, errors = _found(grounds, replace(table, pupil=None), errors)
        if len(table.radius):
            table, errors = _refined(grounds, table, blur=True)
            table = _with_map(grounds, table, *known_map)
    if table.pupil is not None:
        for _ in range(_MAPS):
            before = table
            table, errors = _refined(grounds, table)
            table = _mapped(grounds, table)
            if _same(before, table, errors):
                break
        table, errors = _found(grounds, table, errors)
    numbers = zip(
        table.shift.tolist(),
        table.radius.tolist(),
        table.share.tolist(),
        (table.beside * _CELL).tolist(),
        errors.tolist(),
    )
    circles = tuple(
        GhostCircle(r * _CELL, k, h, dr * _CELL, dk, dh, (u, v))
        for k, r, h, (u, v), (dk, dr, dh) in numbers
    )
    if not circles:
        return Ghosts(())
    x, y = (table.axis * _CELL).tolist()
    pupil = None if table.pupil is None else table.pupil.float()
    drift = float(table.drift) / _CELL
    return Ghosts(circles, (x, y), table.blur * _CELL, pupil, drift)


def _found(
    grounds: Sequence[_Fields], table: _Table, errors: Tensor
) -> tuple[_Table, Tensor]:
    """The table with all circles that are still missing in it, and their errors."""
    while len(table.radius) < _CIRCLES:
        if not len(table.radius):
            # the light of the others is not known in the first fit
            for ground in grounds:
                ground.fit(table)
        fits = [ground.fit(table) for ground in grounds]
        new = _next_circle([star for own in fits for star in own], table)
        if new is None:
            break
        more = replace(
            table,
            shift=torch.cat((table.shift, new[:1])),
            radius=torch.cat((table.radius, new[1:2])),
            share=torch.cat((table.share, new[2:])),
            beside=torch.cat((table.beside, torch.zeros(1, 2, dtype=torch.float64))),
        )
        more, wrong = _refined(grounds, more, blur=table.pupil is None)
        if float(more.share[-1].abs()) < _REAL * float(wrong[-1, 2]):
            break
        table, errors = more, wrong
        if table.pupil is not None:
            table = _mapped(grounds, table)
    return table, errors


def _with_map(
    grounds: Sequence[_Fields], table: _Table, pupil: Tensor | None, drift: Tensor
) -> _Table:
    """The discs of a table with a map of the mirror instead of its holes."""
    keep = table.share > 0
    table = _some(table, keep)
    if pupil is not None:
        table = replace(table, pupil=pupil, drift=drift)
        for ground in grounds:
            ground.look_again()
            ground.settle(table)
        return _mapped(grounds, table)
    # The exposure that shows them best gives the first map, because the others may be turned.
    shown = [[s for s in g.stars if s is not None and _clear(s)] for g in grounds]
    if not any(shown):
        return table
    told = [sum(s.trust * (s.amplitude / s.sigma) ** 2 for s in own) for own in shown]
    best = told.index(max(told))
    stars = _brightest(shown[best])[:_MAPPING]
    grounds[best].turn, grounds[best].steady = 0.0, True
    # On one star nothing moves. How far the map lies beside the shadows of the others tells how
    # far they move with the place of the star.
    first, others = stars[0], stars[1:]
    pupil, _ = find_pupil([_glow(first, replace(table, axis=first.table.axis))], 0.0)
    apart = [star.place - first.place for star in others]
    looks = [_Look(star) for star in others]

    def score(drift: float) -> float:
        total = 0.0
        for look, place in zip(looks, apart):
            one = replace(
                table, axis=look.star.table.axis, pupil=pupil,
                drift=table.drift.new_tensor(drift),
            )  # fmt: skip
            total += look.score(one, place)
        return total

    if others:
        step = 0.01 / max(float(torch.linalg.vector_norm(place)) for place in apart)
        steps = round(_FURTHEST / 0.01)
        moves = _clearest([k * step for k in range(-steps, steps + 1)], score)
        table.drift = table.drift.new_tensor(moves)
    table = _needed(stars[:_TELLING], table)
    for ground in grounds:
        ground.look_again()
        ground.settle(table)
    return _mapped(grounds, table)


def _some(table: _Table, keep: Tensor) -> _Table:
    """The table with these circles only."""
    return replace(
        table, shift=table.shift[keep], radius=table.radius[keep], share=table.share[keep],
        beside=table.beside[keep],
    )  # fmt: skip


def _needed(stars: Sequence[_Star], table: _Table) -> _Table:
    """The table with a map, without the discs that the map makes needless.

    A disc with soft edges looks like several with sharp ones as long as there is no map.
    """

    def look(table: _Table) -> tuple[Tensor, float]:
        glows = [_glow(s, replace(table, axis=s.table.axis)) for s in stars]
        return find_pupil(glows, float(table.drift), table.pupil)

    pupil, gain = look(table)
    table = replace(table, pupil=pupil)
    for number in table.share.argsort().tolist():
        if number == 0:
            continue
        keep = torch.ones(len(table.share), dtype=torch.bool)
        keep[number] = False
        pupil, other = look(_some(table, keep))
        if other > gain - _SURE:
            return _needed(stars, replace(_some(table, keep), pupil=pupil))
    return table


def _mapped(grounds: Sequence[_Fields], table: _Table) -> _Table:
    """The table with a new map of the mirror, from the stars with the clearest ghosts."""
    stars = [s for g in grounds for s in g.stars if s is not None and _clear(s)]
    if not stars:
        return table
    glows = [_glow(star, star.table) for star in _brightest(stars)[:_MAPPING]]
    pupil, _ = find_pupil(glows, float(table.drift), table.pupil, table.known)
    for ground in grounds:
        ground.look_again()
    return replace(table, pupil=pupil)


def _clear(star: _Star) -> bool:
    return star.amplitude > _REAL * star.error


def _open(star: _Star) -> tuple[Tensor, Tensor, Tensor]:
    """What the light around a star is made of, as :meth:`_Fields._terms` gives it, and the weight
    of each cell for a new map, or for one that lies otherwise.

    A cell that a galaxy spoils does not count. But the shadows may be wrong anywhere yet, so that
    a cell is only given up if neither a dark nor an open mirror explains it.
    """
    offset, terms, _ = star.terms()
    now = star.amplitude * terms[:, 0]
    whole = replace(star.table, pupil=None, share=star.table.share.clamp_min(0.0))
    room = star.amplitude * _shine(offset, star.place, whole) - now
    room = torch.where(star.misfit < 0, now, room).clamp_min(0.0)
    off = star.misfit / (_LIMITS[-1] * star.sigma * star.rough + room)
    weight = (1.0 - off**2).clamp_min(0.0) ** 2 * star.trust
    return offset, terms, weight / (star.sigma * star.rough) ** 2


def _glow(star: _Star, table: _Table) -> Glow:
    """The ghosts of a star without its halo, for :func:`find_pupil`, with the discs of a table."""
    offset, terms, weight = _open(star)
    rows, places, light = [], [], []
    still = replace(table, drift=torch.zeros_like(table.drift))
    for share, disc in zip(table.share, _discs(offset, star.place, still)):
        parts = disc.places.shape[1]
        rows.append(disc.rows.repeat_interleave(parts))
        places.append(disc.places.flatten(0, 1))
        light.append(
            (star.amplitude * share / parts * disc.light).repeat_interleave(parts)
        )
    return Glow(
        star.misfit + star.amplitude * terms[:, 0], weight, terms[:, 1:], star.prior[1:],
        torch.cat(rows), torch.cat(places), table.back @ star.place, torch.cat(light),
    )  # fmt: skip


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
    # what is dark in a disc is in the map of the mirror
    clear = score if first or table.pupil is not None else score.abs()
    k, r = divmod(int(clear.argmax()), score.shape[1])
    if float(score[k, r].abs()) < _CLEAR:
        return None
    return score.new_tensor([_SHIFTS[k], _RADII[0] + r, float(share[k, r])])


def _edges(star: _Star, axis: Tensor) -> tuple[Tensor, Tensor]:
    """For every shift and radius how much light steps at that edge, and the weight of that."""
    saw = torch.arange(-_STRIP + 0.5, _STRIP, 1.0, dtype=torch.float64)
    saw = -saw.sign() * (1.0 - saw.abs() / _STRIP)
    weighted = star.weight / star.sigma**2
    offset, terms, _ = star.terms()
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
    axis = slice(5 * count, 5 * count + 2)
    most = torch.cat(
        [
            torch.full((n,), size, dtype=torch.float64)
            for n, size in (
                (count, 0.004), (count, 2.0), (count, 0.3), (2 * count, 1.0),
                (2, 50.0), (1, 0.2), (1, 3e-5),
            )
        ]
    )  # fmt: skip
    # The first share is one by definition, the centres are near their lines, the axis is near the
    # middle, and shadows move by less than the mirror is wide.
    prior = torch.zeros(5 * count + 4, dtype=torch.float64)
    plain = table.pupil is None
    prior[2 * count] = _FIXED
    prior[3 * count : 5 * count] = _FIXED if plain else 1.0 / _BESIDE**2
    prior[axis] = 1.0 / _AXIS**2
    prior[-2] = 1.0 if blur else _FIXED
    prior[-1] = _FIXED if plain else 1e8
    moves = _FIXED if plain or len(grounds) == 1 else 1.0 / _MOVES**2
    if not plain:
        # the places first, or a wrong step is taken for all and the edges count as spoiled
        for ground in grounds:
            ground.settle(table)
    noise: dict[tuple[int, int], tuple[float, Tensor]] = {}
    least, best, way, part = math.inf, None, [], 1.0
    for round_ in range(_ROUNDS + 1):
        some = round_ > 0 or not plain
        fits = [ground.fit(table, some, True) for ground in grounds]
        cost = _misfit(grounds, noise)
        if best is not None and cost > least * (1 + _FLICKER):
            # worse than before: back, and half of the way
            for ground, state in zip(grounds, best[1]):
                ground.back_to(state)
            part *= 0.5
            if round_ == _ROUNDS or part < 0.1:
                return best[0], errors
            table = _stepped(best[0], way[0] * part)
            for ground, step in zip(grounds, way[1:]):
                ground.move(step * part)
            continue
        least, part = min(cost, least), 1.0
        best = table, [ground.state() for ground in grounds]
        exposures = [[star.normal for star in own if star.normal] for own in fits]
        if not any(exposures):
            return table, torch.full_like(errors, math.inf)
        matrix, vector = torch.diag(prior), torch.zeros_like(prior)
        turns, single = [], []
        for ground, parts in zip(grounds, exposures):
            # each exposure has an axis of its own
            m = sum((m for m, _ in parts), torch.zeros_like(matrix))
            v = sum((v for _, v in parts), torch.zeros_like(vector))
            own = m[axis, axis] + torch.eye(2, dtype=torch.float64) * moves
            pull = v[axis] - ground.moved * moves
            gain = torch.linalg.solve(own, m[axis]).T
            matrix = matrix + m - gain @ m[axis]
            vector = vector + v - gain @ pull
            turns.append((own, pull, m[axis]))
            single += [(m - gain @ m[axis], v - gain @ v[axis]) for m, v in parts]
        now = torch.cat(
            (table.shift, table.radius, table.share, table.beside.reshape(-1),
             table.axis, table.soft[None] - (_SOFT if blur else table.soft), table.drift[None])
        )  # fmt: skip
        now[2 * count] = 0.0
        now[-1] *= not plain
        scale = 1e-9 * matrix.diagonal() + 1e-9
        inverse = torch.linalg.inv(matrix + torch.diag(scale))
        step = inverse @ (vector - prior * now)
        step = step.clamp(-most, most)
        # The stars differ by more than their noise, so they tell the errors.
        off = torch.stack([v - m @ step for m, v in single]) @ inverse
        errors = off.square().sum(0).sqrt()[: 3 * count].view(3, count).T
        moved = step[: 3 * count].view(3, count).T
        if round_ == _ROUNDS or round_ and bool((moved.abs() <= 0.1 * errors).all()):
            break
        way = [
            step,
            *(torch.linalg.solve(own, pull - m @ step) for own, pull, m in turns),
        ]
        table = _stepped(table, step)
        for ground, own in zip(grounds, way[1:]):
            ground.move(own)
    return table, errors


def _same(one: _Table, other: _Table, errors: Tensor) -> bool:
    """If the circles of two tables differ by less than what they are known to."""
    moved = [
        abs(a - b)
        for a, b in zip(
            (one.shift, one.radius, one.share), (other.shift, other.radius, other.share)
        )
    ]
    return bool((torch.stack(moved, 1) <= 0.3 * errors).all())


def _stepped(table: _Table, step: Tensor) -> _Table:
    """The table with its numbers changed, in the order of :func:`_slopes`."""
    count = len(table.radius)
    parts = step.split((count, count, count, 2 * count, 2, 1, 1))
    share = table.share + parts[2]
    share[0] = 1.0
    return replace(
        table,
        shift=table.shift + parts[0],
        radius=table.radius + parts[1],
        share=share,
        beside=table.beside + parts[3].view(-1, 2),
        axis=table.axis + parts[4],
        soft=(table.soft + parts[5][0]).clamp(_CELLS, 4.0),
        drift=table.drift + parts[6][0],
    )


def _misfit(
    grounds: Sequence[_Fields], noise: dict[tuple[int, int], tuple[float, Tensor]]
) -> float:
    """How badly the light around all stars fits, in units of the logarithm of the likelihood.

    The noise of each star and its trust are those of the first time that it is seen.
    """
    total = 0.0
    for g, ground in enumerate(grounds):
        for number, star in enumerate(ground.stars):
            if star is not None:
                own = star.trust, star.sigma * star.rough
                trust, sigma = noise.setdefault((g, number), own)
                total += trust * float(_loss(star.misfit / sigma).sum())
    return total


def _loss(off: Tensor) -> Tensor:
    """Misfit of cells in units of the logarithm of the likelihood, bounded for those that are far
    off, as their weights are."""
    limit = _LIMITS[-1]
    return limit**2 / 6 * (1 - (1 - (off / limit).square().clamp_max(1.0)) ** 3)


def _advantage(one: Sequence[_Star | None], other: Sequence[_Star | None]) -> float:
    """By how much one fit of the same stars is better than another.

    Only the cells count where their ghosts differ. The others are many, and would hide it. What
    neither fit explains is in both, so that a star counts for its noise alone.
    """
    total = 0.0
    for a, b in zip(one, other):
        if a is None or b is None or not (_clear(a) or _clear(b)):
            continue
        light = [star.amplitude * star.terms()[1][:, 0] for star in (a, b)]
        there = (light[0] - light[1]).abs() > _PLAIN * abs(a.amplitude)
        sigma = (a.sigma * a.rough)[there]
        more = _loss(b.misfit[there] / sigma) - _loss(a.misfit[there] / sigma)
        total += float(more.sum())
    return total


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
    stars = _Fields(field, min(reach, _REGION)).settle(table)
    for number, shape in enumerate(field.shapes):
        plane = field.planes[number]
        back = torch.linalg.inv(plane[:, :2])
        size = float(torch.linalg.det(plane[:, :2]).abs().sqrt())
        rows, errors = [], []
        for star in stars:
            own = star.table
            centres = (own.centres(star.place) - plane[:, 2]) @ back.T
            radius = own.radius / size
            low, high = centres - radius[:, None], centres + radius[:, None]
            edge = torch.tensor([shape[1], shape[0]], dtype=torch.float64)
            if not bool(((high > 0) & (low < edge)).all(1).any()):
                continue
            inside = star.amplitude * own.share
            shadow = own.drift * (own.back @ star.place).expand(len(radius), 2)
            rows.append(
                torch.cat((centres, radius[:, None], inside[:, None], shadow), 1)
            )
            errors.append(star.error * own.share.abs())
        if rows:
            lights[number] = GhostLight(
                torch.cat(rows),
                torch.cat(errors),
                shape,
                len(table.radius),
                table.blur / size,
                stars[0].table.back @ plane[:, :2] / size,
                ghosts.pupil,
            )
    return lights
