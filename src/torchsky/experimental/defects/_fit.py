"""The fit of straight lines of light: their centres, lit parts, widths and brightness.

The pixels beside a line are read as a strip and averaged over short segments along it.
A line has a direction along which it moves by at least one pixel per pixel ("along": the
rows of a steep line, the columns of a shallow one) and one across it.

Several lines are fitted at once. What has a number for every pixel of a strip stays on the
device of the images, in few large steps. What has one for every segment goes to the CPU: a
GPU takes as long to start a step on a hundred numbers as on a million, and there are many
such steps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._detector import FWHM, bounded
from ._light import Light
from ._votes import BIN, MEDIAN, SCALES, Candidate, Point, Scale, enlarged

# Values further than this below and above the sky, in units of the noise, are cut before
# they enter an average.
_LOWEST, _HIGHEST = -6.0, 400.0
# A fit needs this many lit segments.
_FEWEST = 4
# Segment, in pixels, and the width above which a line is only fitted on bins.
_SEGMENT, NARROW = 32, 12.0
# The bins hold bounded votes. A line that is brighter than this, in units of the noise, looks
# wider on them, because its wings reach the bound too. It is fitted on the pixels, divided so
# that it is as bright as this. No line is that bright if the bins show less than the second.
_BRIGHT, _FAINT = 10.0, 0.4
# Signal-to-noise ratio of a segment beyond which more of it does not count when the lit
# part is found, and the gain or loss of one segment.
_TYPICAL, _STEP = (0.6, 4.0), 2.0
# A segment votes for the place of a line with its signal-to-noise ratio, up to this bound,
# or up to the typical ratio of the line if that is more. All places on a bright line reach a
# lower bound, and then the noise of the segments that are not lit would choose among them.
_BOUND = 4.0
# The place of a line is fitted on the pixels up to so many widths away.
_NEAR = 2.5
# The optics bend the image of a straight trail, on MegaCam by up to 0.4% of the size of the
# detector. A halo beside a faint one can ask for ten times as much, and gets nothing beyond
# this share.
_BENT = 0.01
# The search for the place of a line tries so many steps to either side, and so many tilts.
OFFSETS, _TILTS = 16, 12
# Rounds that take a line to its place.
_POLISH = 4
# Values that are read at once. More lines than that are fitted in several groups.
_ROOM = 1 << 24


@dataclass(frozen=True, eq=False)
class Path:
    """The centre of a line of light on a detector.

    Args:
        steep: whether rows are the direction along it; columns are otherwise.
        size: number of rows, or columns, in that direction.
        curve: its place across at ``u = 2 m / size - 1`` for row or column ``m``, as the
            coefficients of ``1``, ``u`` and ``u ** 2``.
        first: first lit row or column.
        last: last lit row or column.
        segment: rows or columns per entry of ``wander``.
        wander: ``(S,)`` offset of each segment from the curve in pixels. A satellite
            crosses a detector within milliseconds, so its track shows how the air moved
            the image.
    """

    steep: bool
    size: int
    curve: tuple[float, float, float]
    first: int
    last: int
    segment: int
    wander: Tensor | None = None

    def centre(self, along):
        """Place across the line at a row or column, without the wander."""
        u = (along - self.size / 2) / (self.size / 2)
        return self.curve[0] + u * (self.curve[1] + u * self.curve[2])

    def slant(self) -> float:
        """Length of the line per row or column."""
        return math.sqrt(1 + (self.curve[1] * 2 / self.size) ** 2)

    def distance(self, along: Tensor, across: Tensor, curve: Tensor) -> Tensor:
        """Distance from the centre, with the wander, if the curve were another one.

        It has a gradient in the curve, and the precision of the curve."""
        along, across = along.to(curve.dtype), across.to(curve.dtype)
        u = (along - self.size / 2) / (self.size / 2)
        centre = curve[0] + u * (curve[1] + u * curve[2]) + self._wander(along)
        return (across - centre).abs() / (1 + (curve[1] * 2 / self.size) ** 2).sqrt()

    def ends(self) -> tuple[Point, Point]:
        """Column and row of both ends of the lit part."""
        first, last = float(self.first), float(self.last)
        a, b = float(self.centre(first)), float(self.centre(last))
        return ((a, first), (b, last)) if self.steep else ((first, a), (last, b))

    def crossing(self, across: int) -> tuple[int, int]:
        """First and last row or column where the centre is on a detector that is so many
        pixels wide, or ``(0, -1)`` if it is nowhere."""
        place = self.centre(torch.arange(self.size, dtype=torch.float32))
        inside = torch.nonzero((place >= 0) & (place <= across - 1))[:, 0]
        return (int(inside[0]), int(inside[-1])) if len(inside) else (0, -1)

    def pixels(
        self, shape: tuple[int, int], half: float, device: torch.device, room: int = 0
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The pixels within ``half`` of the lit part. Where its centre leaves the detector,
        a wide line still covers some pixels further on, and they are in it.

        Args:
            shape: rows and columns of the detector.
            half: largest distance from the centre in pixels.
            device: where to put them.
            room: rows or columns to add at both ends.

        Returns:
            Their rows, their columns, their signed distance from the centre, and their row
            or column along the line.
        """
        across = shape[1] if self.steep else shape[0]
        low, high = self.crossing(across)
        slope = abs(self.curve[1]) * 2 / self.size
        further = room + math.ceil(half * self.slant() / max(slope, half / self.size))
        before = further if self.first - low < self.segment else room
        after = further if high - self.last < self.segment else room
        first, last = max(self.first - before, 0), min(self.last + after, self.size - 1)
        along = torch.arange(first, last + 1, device=device)
        centre = self.centre(along) + self._wander(along)
        reach = math.ceil(half * self.slant()) + 1
        near = torch.arange(-reach, reach + 1, device=device)
        place = centre.round().long()[:, None] + near
        away = (place - centre[:, None]) / self.slant()
        ok = (place >= 0) & (place < across) & (away.abs() <= half)
        along = along[:, None].expand_as(place)[ok]
        rows, columns = (along, place[ok]) if self.steep else (place[ok], along)
        return rows, columns, away[ok], along

    def _wander(self, along: Tensor) -> Tensor | float:
        if self.wander is None:
            return 0.0
        wander = self.wander.to(along.device)
        at = (along + 0.5) / self.segment - 0.5
        before = at.floor().clamp(0, len(wander) - 2).long()
        share = (at - before).clamp(0, 1)
        return wander[before] * (1 - share) + wander[before + 1] * share

    def enlarged(self, factor: int) -> Path:
        """The path in pixels, if this one is in bins of ``factor`` pixels."""
        c0, c1, c2 = self.curve
        return Path(
            self.steep,
            self.size * factor,
            ((c0 + 0.5) * factor - 0.5, c1 * factor, c2 * factor),
            self.first * factor,
            self.last * factor + factor - 1,
            self.segment * factor,
            None if self.wander is None else self.wander * factor,
        )


#: What a line of light can be.
#:
#: * ``"trail"``: a satellite, an aircraft or a meteor. The only kind that is masked.
#: * ``"ray"``: a cosmic ray that ran along the detector. It is sharper than the stars.
#: * ``"spike"``: the diffraction spike of a star.
#: * ``"fading"``: bright at the border of the detector and lost further in: the spike of a
#:   star that is not on it, or a satellite that enters the shadow of the Earth.
#: * ``"axis"``: a row, a column, the border of the detector or of an amplifier, or the straight
#:   edge of a shadow.
#: * ``"band"``: wider than any source above the weather can be; the sky or the detector.
#: * ``"blob"``: too short for its width: an arc, a halo, a galaxy.
#: * ``"peaked"``: most of the light is in a few places, as for a row of stars.
#: * ``"partial"``: only a part of the chord is lit.
#: * ``"weak"``: too faint to tell.
LineKind = Literal[
    "trail",
    "ray",
    "spike",
    "fading",
    "axis",
    "band",
    "blob",
    "peaked",
    "partial",
    "weak",
]


@dataclass(frozen=True, eq=False)
class Line:
    """A straight line of light on a detector, and what it is.

    Brightness is that of the centre of the line, in units of the noise of the sky in one
    pixel.

    Args:
        start: column and row of one end of the lit part.
        end: the same for the other end.
        length: of the lit part in pixels.
        fwhm: width in pixels.
        peak: median brightness of the segments.
        snr: signal-to-noise ratio of that median for the whole line: half of the length
            must carry the light.
        support: share of the segments that are brighter than 0.4 times the median.
        contrast: 90th percentile of the brightness over the median. It is near one for a
            satellite, and large for the spike of a star.
        stops: number of its ends that lie well inside the detector, 0 to 2.
        path: its centre.
        brightness: ``(K,)`` of the segments with enough pixels.
        error: ``(K,)`` their standard deviations.
        places: ``(K,)`` rows or columns of their centres.
        kind: what the line is, see :data:`LineKind`.
        chord: robust signal-to-noise ratio over the whole chord that the line cuts from the
            detector, with the noise of random chords as the unit.
        steady: how even the light is along that chord, one for a constant line.
        light: what the line adds to the pixels under it, if it was measured.
        linked: whether it was found by following a trail of another detector.
        track: number of the trail on the exposure, the same for its pieces on all
            detectors. :func:`link_trails` gives it.
    """

    start: Point
    end: Point
    length: float
    fwhm: float
    peak: float
    snr: float
    support: float
    contrast: float
    stops: int
    path: Path
    brightness: Tensor
    error: Tensor
    places: Tensor
    kind: LineKind = "weak"
    chord: float = 0.0
    steady: float = 0.0
    light: Light | None = None
    linked: bool = False
    track: int | None = None

    def _on(self, device: torch.device) -> Line:
        """The line with its small tensors on the device of an image. A fit leaves them on the
        CPU."""
        if self.places.device == device:
            return self
        path, wander = self.path, self.path.wander
        return replace(
            self,
            path=path if wander is None else replace(path, wander=wander.to(device)),
            brightness=self.brightness.to(device),
            error=self.error.to(device),
            places=self.places.to(device),
        )

    def enlarged(self, factor: int) -> Line:
        """The line in pixels, if this one is in bins of ``factor`` pixels."""
        return replace(
            self,
            start=enlarged(self.start, factor),
            end=enlarged(self.end, factor),
            length=self.length * factor,
            fwhm=self.fwhm * factor,
            peak=self.peak / factor,
            path=self.path.enlarged(factor),
            brightness=self.brightness / factor,
            error=self.error / factor,
            places=self.places * factor,
        )


# ------------------------------------------------------------------ strips and tables
def strip(
    residual: Tensor, weight: Tensor, path: Path, reach: int
) -> tuple[Tensor, Tensor]:
    """Values and weights within ``reach`` of the curve of a path, ``(size, 2 reach + 1)``.

    They are read at the nearest pixel, so the noise of neighbours stays independent."""
    image, used = (residual, weight) if path.steep else (residual.T, weight.T)
    along = torch.arange(path.size, device=image.device)
    centre = path.centre(along.to(torch.float32)).round().long()
    place = centre[:, None] + torch.arange(-reach, reach + 1, device=image.device)
    inside = (place >= 0) & (place < image.shape[1])
    place, row = place.clamp(0, image.shape[1] - 1), along[:, None]
    return image[row, place], used[row, place] * inside


class Start(NamedTuple):
    """Where the fit of a line starts.

    Args:
        image: which of the images it is on.
        start: a point on it.
        end: another one.
        fwhm: about its width in pixels.
        dim: what the values are divided by for the fit of a very bright line. Where the
            line is lit is judged without it, so that faint parts of it count.
    """

    image: int
    start: Point
    end: Point
    fwhm: float
    dim: float = 1.0

    @property
    def steep(self) -> bool:
        across, along = (abs(b - a) for a, b in zip(self.start, self.end, strict=True))
        return along >= across


class _Tables:
    """The pixels beside ``N`` lines, averaged over the segments of each.

    A table has a row for every segment and a column for every distance from the line, up to
    ``reach`` on either side. It stays on the device of the images. The curves come from the
    CPU, and what is left for each segment goes back there, in one piece each time. Lines on
    the shorter side of the detector have fewer segments, and the rest hold nothing.
    """

    def __init__(
        self,
        residual: Tensor,
        weight: Tensor,
        starts: Sequence[Start],
        reach: int,
        segment: int,
    ) -> None:
        _, rows, columns = residual.shape
        self.reach, self.segment, self.device = reach, segment, residual.device
        self.residual, self.weight = residual.reshape(-1), weight.reshape(-1)
        self.fwhm = torch.tensor([s.fwhm for s in starts], dtype=torch.float64)
        self.distance = torch.arange(-reach, reach + 1, dtype=torch.float32)
        # What tells the lines apart: the first pixel of its image, the steps from one pixel
        # to the next along the line and across it, the pixels across, and those along.
        ways = (1, columns, rows), (columns, 1, columns)
        lines = torch.tensor(
            [
                (s.image * rows * columns, *ways[s.steep], rows if s.steep else columns)
                for s in starts
            ]
        )
        self.across, self.sizes = lines[:, 3], lines[:, 4]
        self.counts = self.sizes // segment
        self.segments = int(self.counts.max())
        first, step, across, last, size = lines.to(self.device).T[..., None]
        along = torch.arange(self.segments * segment, device=self.device)
        # A shorter line stays at its last pixel, where the rest does not count.
        self.first = (first + step * along.minimum(size - 1))[..., None]
        self.used = (along < size // segment * segment)[..., None]
        self.u = (along - size / 2) / (size / 2)
        self.step, self.last = across[..., None], last[..., None] - 1
        self.zero = torch.zeros_like(self.last)
        self.near = self.distance.to(self.device)
        self.beyond = self._where(self.distance.abs() > reach // 2)
        self.aside = self._where(self.distance.abs() > reach / 3)
        dim = torch.tensor([s.dim for s in starts])
        self.dim = dim.to(self.device)[:, None, None] if any(dim != 1) else None

    def _where(self, chosen: Tensor) -> Tensor:
        return torch.nonzero(chosen)[:, 0].to(self.device)

    def up(self, *parts: Tensor) -> list[Tensor]:
        """Small tables of the CPU, ``(N, ...)`` each, on the device: one move for all."""
        sizes = [p[0].numel() for p in parts]
        moved = torch.cat([p.reshape(len(p), -1).float() for p in parts], 1)
        moved = moved.to(self.device).split(sizes, 1)
        return [m.reshape(p.shape) for m, p in zip(moved, parts, strict=True)]

    def down(self, *parts: Tensor) -> list[Tensor]:
        """The way back. Small sums and fits are done in double precision."""
        sizes = [p[0].numel() for p in parts]
        moved = torch.cat([p.reshape(len(p), -1).float() for p in parts], 1)
        moved = moved.cpu().double().split(sizes, 1)
        return [m.reshape(p.shape) for m, p in zip(moved, parts, strict=True)]

    def averages(
        self, curve: Tensor, size: int, limit: float | None = None, *, dim: bool = True
    ) -> tuple[Tensor, Tensor]:
        """Mean over every ``size`` rows or columns at every distance from the curves, minus
        the level further out, and the number of pixels in it: ``(N, K, 2 reach + 1)``.

        Args:
            curve: ``(N, 3)`` on the device, see :class:`Path`.
            size: rows or columns of one mean.
            limit: bound of the values. If there is none, only extreme ones are cut.
            dim: whether to divide the values of a very bright line, see :class:`Start`.
        """
        c0, c1, c2 = curve.T[..., None]
        centre = torch.addcmul(c0, self.u, torch.addcmul(c1, self.u, c2)).round()
        asked = (centre[..., None] + self.near).long()
        place = asked.clamp(self.zero, self.last)
        inside = (place == asked) & self.used
        place = torch.addcmul(self.first, place, self.step)
        values, used = self.residual[place], self.weight[place] * inside
        if dim and self.dim is not None:
            values = values / self.dim
        if limit is None:
            values = values.clamp(_LOWEST, _HIGHEST)
        else:
            values = bounded(values, limit)
        many = values.shape[1] // size
        values, used = (
            q[:, : many * size].view(len(q), many, size, -1) for q in (values, used)
        )
        number = used.sum(2)
        mean = (values * used).sum(2) / number.clamp_min(1)
        enough = number > size / 4
        level = torch.where(enough, mean, torch.nan)[..., self.beyond]
        level = torch.nan_to_num(level.nanmedian(2, keepdim=True).values)
        return torch.where(enough, mean - level, 0.0), number * enough


def _gaussian(distance: Tensor, fwhm: float | Tensor) -> Tensor:
    return torch.exp(-0.5 * (distance / (fwhm / FWHM)) ** 2)


def _median(values: Tensor, chosen: Tensor) -> Tensor:
    """Median of the chosen values of every row, ``(N, 1)``. NaN where there are none."""
    return torch.where(chosen, values, torch.nan).nanmedian(1, keepdim=True).values


# ------------------------------------------------------------------ the fit
def fit_lines(
    residual: Tensor,
    weight: Tensor,
    starts: Sequence[Start],
    *,
    reach: int,
    segment: int,
    steps: tuple[float, ...],
    limit: float = 6.0,
    exact: bool = False,
) -> list[Line | None]:
    """Fit lines, each of which starts near two points.

    Args:
        residual: ``(I, H, W)`` images minus sky, in units of the noise.
        weight: ``(I, H, W)`` one for a value to use, zero otherwise.
        starts: where the lines are, about.
        reach: distance from a line that is read.
        segment: rows or columns per segment.
        steps: one per round of the search for the offset and the tilt: the step, for a
            line six pixels wide.
        limit: largest value of a pixel in that search.
        exact: whether the widths are known from elsewhere. They are measured otherwise,
            which is not reliable for a wide and faint line.

    Returns:
        For each start the line, with its small tensors on the CPU, or ``None`` if too little
        of it is lit, or if it clearly has another width than the known one.
    """
    table = max(residual.shape[1:]) * (2 * reach + 1)
    most = max(_ROOM // table, 1)
    lines: list[Line | None] = []
    for first in range(0, len(starts), most):
        some = starts[first : first + most]
        tables = _Tables(residual, weight, some, reach, segment)
        lines += _fit(tables, some, steps, limit, exact)
    return lines


def _fit(
    tables: _Tables,
    starts: Sequence[Start],
    steps: tuple[float, ...],
    limit: float,
    exact: bool,
) -> list[Line | None]:
    """The fit of one group of lines. All small tables here are on the CPU, ``(N, S)``."""
    size, counts, segment = tables.sizes, tables.counts, tables.segment
    curves, ranges = [], []
    for one, length in zip(starts, size.tolist(), strict=True):
        ends = (p if one.steep else p[::-1] for p in (one.start, one.end))
        (minor0, major0), (minor1, major1) = ends
        slope = (minor1 - minor0) / (major1 - major0)
        curves.append((minor0 + slope * (length / 2 - major0), slope * length / 2, 0.0))
        ranges.append((min(major0, major1) - segment, max(major0, major1) + segment))
    curve = torch.tensor(curves, dtype=torch.float64)
    first, last = torch.tensor(ranges, dtype=torch.float64).T[..., None]
    number = torch.arange(tables.segments)
    centre = (number + 0.5) * segment
    along = centre / (size[:, None] / 2) - 1
    lit = (centre > first) & (centre < last) & (number < counts[:, None])
    left = lit.sum(1) >= _FEWEST
    aim = _Aim(tables)
    for step in steps:
        if not bool(left.any()):
            return [None] * len(starts)
        curve, score, seen = aim(curve, along, lit, step, limit)
        lit = _lit_part(score, seen, lit)
        left &= lit.sum(1) >= _FEWEST
    curve, wander, known = _polished(tables, curve, along, lit)
    if tables.dim is not None:
        score, seen = aim.score(curve, limit)
        lit = lit | _lit_part(score, seen, lit)
    return _measured(tables, starts, curve, wander, known, lit, left, exact)


class _Aim:
    """The search for the offset and the tilt of lines."""

    def __init__(self, tables: _Tables) -> None:
        self.tables, device = tables, tables.device
        a = torch.arange(-OFFSETS, OFFSETS + 1, device=device, dtype=torch.float32)
        b = torch.arange(-_TILTS, _TILTS + 1, device=device, dtype=torch.float32)
        self.offsets = a.repeat_interleave(len(b))
        self.tilts = b.repeat(len(a))
        # The profile of each line around every distance, with a sum of squares of one.
        fwhm = tables.fwhm[:, None]
        half = (1.4 * fwhm).floor().clamp_min(2)
        steps = torch.arange(-int(half.max()), int(half.max()) + 1)
        squares = (_gaussian(steps, fwhm) * (steps.abs() <= half)).square().sum(1)
        fwhm, half, scale = tables.up(fwhm, half, squares.rsqrt()[:, None])
        away = tables.near[:, None] - tables.near
        near = away.abs() <= half[..., None]
        self.profile = _gaussian(away, fwhm[..., None]) * near * scale[..., None]

    def matched(self, mean: Tensor, number: Tensor) -> Tensor:
        """The segments seen through the profile of the line, with noise of one."""
        score = (mean * number.sqrt()) @ self.profile
        there = self.tables.used[:, :: self.tables.segment]
        beside = torch.where(there, score[..., self.tables.aside].abs(), torch.nan)
        noise = MAD_TO_SIGMA * beside.flatten(1).nanmedian(1).values
        return score / noise.clamp_min(1.0)[:, None, None]

    def score(self, curve: Tensor, limit: float) -> tuple[Tensor, Tensor]:
        """Bounded score of every segment on the curves, for values that are not divided,
        and whether the segment has pixels there."""
        tables, reach = self.tables, self.tables.reach
        (now,) = tables.up(curve)
        mean, number = tables.averages(now, tables.segment, limit, dim=False)
        score = bounded(self.matched(mean, number)[..., reach], _BOUND)
        score, seen = tables.down(score, number[..., reach])
        return score, seen > 0

    def __call__(
        self, curve: Tensor, along: Tensor, lit: Tensor, step: float, limit: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The curves with the largest votes over the lit segments, the bounded score of
        every segment along them, and whether the segment has pixels there."""
        tables, reach = self.tables, self.tables.reach
        middle = (along * lit).sum(1, keepdim=True)
        middle = middle / lit.sum(1, keepdim=True).clamp_min(1)
        half = ((along - middle).abs() * lit).amax(1, keepdim=True)
        shift = step * tables.fwhm[:, None] / 6
        turn = shift / half.clamp_min(0.05)
        furthest = (OFFSETS * shift).ceil().clamp_max(reach)
        now, on, away, shifts, turns, furthest = tables.up(
            curve, lit, along - middle, shift, turn, furthest
        )
        mean, number = tables.averages(now, tables.segment, limit)
        score = self.matched(mean, number)
        near = (on > 0)[..., None] & (tables.near.abs() <= furthest)[:, None]
        typical = torch.where(near, score, torch.nan).nanmedian(1).values
        typical = torch.nan_to_num(typical, nan=-torch.inf).amax(1)
        place = (self.tilts * turns)[:, None] * away[..., None]
        place = place + (reach + self.offsets * shifts)[:, None]
        place = place.clamp(0, 2 * reach - 1e-3)
        votes = _between(
            bounded(score, typical.clamp_min(_BOUND)[:, None, None]), place
        )
        best = (on[:, None] @ votes)[:, 0].argmax(1)[:, None, None]
        place = place.gather(2, best.expand(-1, place.shape[1], 1))
        there = _between(bounded(score, _BOUND), place)
        best, there, seen = tables.down(best, there, number[..., reach])
        a, b = best[..., 0] // (2 * _TILTS + 1), best[..., 0] % (2 * _TILTS + 1)
        offset, tilt = (a - OFFSETS) * shift, (b - _TILTS) * turn
        moved = torch.cat((offset - tilt * middle, tilt, torch.zeros_like(tilt)), 1)
        return curve + moved, there[..., 0], seen > 0


def _between(table: Tensor, place: Tensor) -> Tensor:
    """The rows of a table at places between two columns."""
    before = place.floor()
    share = place - before
    before = before.long()
    return table.gather(2, before) * (1 - share) + table.gather(2, before + 1) * share


def _lit_part(score: Tensor, seen: Tensor, lit: Tensor) -> Tensor:
    """The run of segments with the largest log likelihood ratio for light of the typical
    brightness against none, found exactly in one pass."""
    typical = _median(score, lit).nan_to_num().clamp(*_TYPICAL)
    ratio = (score * typical - typical * typical / 2).clamp(-_STEP, _STEP)
    ratio = torch.where(seen, ratio, 0.0)
    total = F.pad(ratio.cumsum(1), (1, 0))
    lowest = total.cummin(1)
    last = (total - lowest.values).argmax(1, keepdim=True)
    first = lowest.indices.gather(1, last)
    place = torch.arange(score.shape[1])
    return (place >= first) & (place < last)


def _polished(
    tables: _Tables, curve: Tensor, along: Tensor, lit: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """The centres to a small part of a pixel, with a curvature where it is significant.

    Bounded votes cannot place a bright trail within its own width. The shift that every
    segment asks for, to first order, can: a few of them take the line to its place.

    Returns:
        The curves, ``(N, S)`` the wander about them, and ``(N,)`` whether it is known."""
    asked = _Asked(tables)
    furthest, most = 0.6 * tables.fwhm[:, None], _BENT * tables.sizes
    going = torch.ones(len(curve), dtype=torch.bool)
    known, state = going.clone(), torch.zeros(3, *lit.shape, dtype=torch.float64)
    for round_ in range(_POLISH):
        light, moved, told, seen = asked(curve, tables.segment)
        seen = lit & (seen > 0)
        typical = _median(light, lit)
        fine = (typical[:, 0] > 0) & (seen.sum(1) >= _FEWEST)
        typical = typical.nan_to_num().clamp_min(1e-6)
        # A star is bright on one segment, a satellite that turns on several. A segment
        # with a star on it says where the star is.
        usual = _running_median(torch.where(seen, light, torch.nan))
        usual = torch.where(usual.isnan(), typical, usual).maximum(0.5 * typical)
        seen &= light < 4 * usual
        light = light.maximum(0.5 * usual)
        trusted = light.minimum(4 * typical)
        shift = (moved / light).clamp(-furthest, furthest)
        error = 1 / (trusted * told.sqrt())
        use = seen & (told > 0.3 * _median(told, seen))
        fine &= use.sum(1) >= _FEWEST
        curved = (use.sum(1) >= 12) & (round_ > 0)
        step, largest = _curve_step(
            along, shift, error**2 + 0.1**2, use, curved, curve[:, 2] == 0, most
        )
        known &= fine | ~going
        going &= fine
        curve = torch.where(going[:, None], curve + step, curve)
        state = torch.where(going[:, None], torch.stack((light, trusted, seen)), state)
        going &= (round_ == 0) | (largest >= 0.03)
        if not bool(going.any()):
            break
    light, trusted, seen = state
    wander = _wander(asked, curve, light, trusted, seen, furthest)
    return curve, wander * known[:, None], known


def _wander(
    asked: _Asked,
    curve: Tensor,
    light: Tensor,
    trusted: Tensor,
    seen: Tensor,
    furthest: Tensor,
) -> Tensor:
    """The wander about the curves. It is measured on four times as many pieces, so that a
    star beside the trail pulls a few of them and not a whole segment."""
    lines, count = light.shape
    piece = max(asked.tables.segment // 4, 1)
    many = asked.tables.segment // piece
    _, moved, told, _ = (q[:, : count * many] for q in asked(curve, piece))
    light, trusted, seen = (
        q.repeat_interleave(many, 1) for q in (light, trusted, seen > 0)
    )
    shift = (moved / light).clamp(-furthest, furthest)
    error = 1 / (trusted * told.sqrt())
    use = seen & (told > 0.3 * _median(told, seen))
    middle = _running_median(torch.where(use, shift, torch.nan))
    use &= (shift - middle).abs() < 3 * (error**2 + 0.01).sqrt()
    told = torch.where(use, 1 / (error**2 + 0.0025), 0.0)
    shift = torch.where(use, shift, 0.0) * told
    sure = told.view(lines, count, many).sum(2)
    shift = shift.view(lines, count, many).sum(2) / sure.clamp_min(1e-6)
    known, noise = sure > 0, 1 / sure.clamp_min(1e-6)
    real = 2.2 * _median(shift**2, known) - _median(noise, known)
    real = torch.where(known.sum(1, keepdim=True) >= _FEWEST, real, 0.0).clamp_min(0)
    return torch.where(known, shift * real / (real + noise), 0.0)


def _running_median(values: Tensor) -> Tensor:
    """Median of each value of a row and the three on either side. NaN is a missing one."""
    return F.pad(values, (3, 3), value=torch.nan).unfold(1, 7, 1).nanmedian(2).values


class _Asked:
    """What every segment says of a line of the known width: its light, the shift of its
    centre times that light, how well the second is known (one over its variance), and the
    number of pixels on the centre.

    The halo of a star slopes across the line, and pixels may be missing on one side of it.
    So a level and a slope are fitted along with them, on the pixels near the line."""

    def __init__(self, tables: _Tables) -> None:
        self.tables = tables
        fwhm, distance = tables.fwhm[:, None], tables.distance.double()
        profile = _gaussian(distance, fwhm)
        change = profile * distance / (fwhm / FWHM) ** 2
        level = torch.ones_like(profile)
        terms = torch.stack(
            (level, level * distance / tables.reach, profile, change), 2
        )
        terms *= (distance.abs() <= _NEAR * fwhm)[..., None]
        one, other = torch.triu_indices(4, 4)
        self.terms, self.pairs = tables.up(terms, terms[..., one] * terms[..., other])

    def __call__(self, curve: Tensor, size: int) -> list[Tensor]:
        """``(N, K)`` each, for every ``size`` rows or columns."""
        tables = self.tables
        (now,) = tables.up(curve)
        mean, number = tables.averages(now, size)
        pairs, terms, centre = tables.down(
            number @ self.pairs, (number * mean) @ self.terms, number[..., tables.reach]
        )
        # Least squares with four unknowns. The level and the slope go first. A segment
        # without pixels gets no light and no weight.
        a, b, *one, c, d, e, f, g, h = pairs.unbind(2)
        (p, q), (r, s) = one, (d, e)
        a, c, f, h = a + 1e-3, c + 1e-3, f + 1e-3, h + 1e-3
        first, second, light, moved = terms.unbind(2)
        x, y = torch.stack((p, q, first)), torch.stack((r, s, second))
        both = a * c - b * b
        x, y = (c * x - b * y) / both, (a * y - b * x) / both
        f, g, light = (torch.stack((f, g, light)) - p * x - r * y).unbind()
        h, moved = (torch.stack((h, moved)) - q * x[1:] - s * y[1:]).unbind()
        left = f * h - g * g
        return [
            (h * light - g * moved) / left,
            (f * moved - g * light) / left,
            left / f,
            centre,
        ]


def _curve_step(
    along: Tensor,
    shift: Tensor,
    variance: Tensor,
    use: Tensor,
    curved: Tensor,
    straight: Tensor,
    most: Tensor,
) -> tuple[Tensor, Tensor]:
    """Robust fit of lines, or parabolas, to the shifts of the segments to use: ``(N, 3)``
    coefficients, and ``(N,)`` the largest shift that each asks for.

    A parabola is kept only if its curvature is four times its error, and no more than
    ``most``, or if the path is curved already."""
    shift, bend = torch.where(use, shift, 0.0), along**2 * curved[:, None]
    terms = torch.stack((torch.ones_like(along), along, bend, shift), 2)
    curves = terms[..., :3]
    small = torch.diag(terms.new_tensor([1e-6, 1e-6, 1e-3]))
    trust = torch.where(use, 1 / variance, 0.0)
    noise = torch.where(use, variance, 1.0).sqrt()

    def fitted(told: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Coefficients, what they give at every segment, and the matrix of the fit."""
        sums = torch.bmm(curves.mT, terms * told[..., None])
        normal = sums[..., :3] + small
        found, _ = torch.linalg.solve_ex(normal, sums[..., 3:])
        return found[..., 0], torch.bmm(curves, found)[..., 0], normal

    told = trust
    for _ in range(4):
        step, there, normal = fitted(told)
        left = ((shift - there) / noise).abs()
        scale = (MAD_TO_SIGMA * _median(left, use)).nan_to_num().clamp_min(1.0)
        told = trust / (1 + (left / (2.5 * scale)) ** 2) ** 2
    size, error = step[:, 2].abs(), torch.linalg.inv(normal)[:, 2, 2].sqrt()
    doubtful = curved & straight & ~((4 * scale[:, 0] * error < size) & (size < most))
    if bool(doubtful.any()):
        terms[..., 2] = 0
        flat, level, _ = fitted(told)
        step = torch.where(doubtful[:, None], flat, step)
        there = torch.where(doubtful[:, None], level, there)
    return step, (there.abs() * use).amax(1)


def _measured(
    tables: _Tables,
    starts: Sequence[Start],
    curve: Tensor,
    wander: Tensor,
    known: Tensor,
    lit: Tensor,
    left: Tensor,
    exact: bool,
) -> list[Line | None]:
    """Width, brightness and lit part along the final paths."""
    reach, segment, lines = tables.reach, tables.segment, len(starts)
    now, on = tables.up(curve, lit)
    mean, number = tables.averages(now, segment)
    profile = torch.where(on[..., None] > 0, mean, torch.nan).nanmedian(1).values
    (profile,) = tables.down(profile)
    paths = [
        Path(
            one.steep,
            size,
            (c0, c1, c2),
            0,
            size - 1,
            segment,
            wander[n, :count].float() if known[n] else None,
        )
        for n, (one, size, count, (c0, c1, c2)) in enumerate(
            zip(
                starts,
                tables.sizes.tolist(),
                tables.counts.tolist(),
                curve.tolist(),
                strict=True,
            )
        )
    ]
    # Place of the maximum and width, along the rows or the columns.
    tops, widths = [reach] * lines, [0.0] * lines
    for n in torch.nonzero(left)[:, 0].tolist():
        one, path = starts[n], paths[n]
        if exact:
            wide = one.fwhm * path.slant()
            found = (reach, wide) if _as_wide(profile[n], wide) else None
        else:
            found = _half_maximum(profile[n], one.fwhm)
        if found is not None:
            tops[n], widths[n] = found
    # The same measurement on both sides of a line gives its real error.
    beside = [
        min(max(2.5 * w, 0.35 * reach), 0.9 * reach - abs(top - reach))
        for w, top in zip(widths, tops, strict=True)
    ]
    offsets = torch.tensor([(0.0, -b, b) for b in beside])[..., None]
    shape = torch.tensor(widths).clamp_min(2.5)[:, None, None]
    (shape,) = tables.up(_gaussian(tables.distance - offsets, shape))
    told = number @ shape.square().mT
    light = (mean * number) @ shape.mT / told.clamp_min(1e-3)
    light, told, seen = tables.down(light, told, number[..., reach])
    return [
        _line(paths[n], one, lit[n], seen[n] > 0, light[n], told[n], widths[n], across)
        if widths[n]
        else None
        for n, (one, across) in enumerate(
            zip(starts, tables.across.tolist(), strict=True)
        )
    ]


def _line(
    path: Path,
    start: Start,
    lit: Tensor,
    seen: Tensor,
    light: Tensor,
    told: Tensor,
    width: float,
    across: int,
) -> Line | None:
    """What was measured of one line. ``light`` and ``told``, one over its variance, are
    ``(S, 3)``: on the line and on both sides of it."""
    segment, use = path.segment, lit & seen
    scatter = (light * told.sqrt())[use, 1:].T.flatten()
    if len(scatter) < 2 * _FEWEST:
        return None
    noise = max(MAD_TO_SIGMA * float(scatter.abs().median()), 1 / start.dim)
    error = told[use, 0].clamp_min(1e-3).rsqrt() * noise
    light = light[use, 0]
    segments = torch.nonzero(lit)[:, 0]
    ends = int(segments[0]), int(segments[-1]) + 1
    places = (torch.nonzero(use)[:, 0] + 0.5) * segment
    return lit_line(path, width / path.slant(), light, error, places, ends, across)


def lit_line(
    path: Path,
    fwhm: float,
    light: Tensor,
    error: Tensor,
    places: Tensor,
    lit: tuple[int, int],
    across: int,
) -> Line | None:
    """The line whose light begins on one segment and ends before another one, or ``None`` if
    these are too few.

    Args:
        path: its centre.
        fwhm: its width in pixels.
        light: ``(K,)`` brightness of its segments with enough pixels.
        error: ``(K,)`` their standard deviations.
        places: ``(K,)`` rows or columns of their centres.
        lit: the first segment with light, and the one after the last.
        across: pixels of the detector across the line.
    """
    segment, peak = path.segment, float(light.median())
    low, high = path.crossing(across)
    if high - low < _FEWEST * segment:
        return None
    rest = path.size % segment if lit[1] == path.size // segment else 0
    first, last = lit[0] * segment, lit[1] * segment - 1 + rest
    gap = max(1.6 * segment, 0.06 * (high - low))
    stops = int(first - low > gap) + int(high - last > gap)
    # No trail ends just before the border. How much light is left there is measured later.
    first = first if first - low > gap else low
    last = last if high - last > gap else high
    if last - first < _FEWEST * segment - 1:
        return None  # beside the border, the centre is off the detector where it is lit
    path = replace(path, first=first, last=last)
    begin, end = path.ends()
    return Line(
        start=begin,
        end=end,
        length=(last - first) * path.slant(),
        fwhm=fwhm,
        peak=peak,
        snr=float((light / error).median()) * math.sqrt(len(light)) / MEDIAN,
        support=float((light > 0.4 * peak).double().mean()) if peak > 0 else 0.0,
        contrast=float(light.quantile(0.9)) / max(peak, 1e-3),
        stops=stops,
        path=path,
        brightness=light.float(),
        error=error.float(),
        places=places,
    )


def _half_maximum(profile: Tensor, fwhm: float) -> tuple[int, float] | None:
    """Place of the maximum of a profile near its middle, and the width at half of it."""
    reach = len(profile) // 2
    smooth = F.avg_pool1d(profile[None, None], 3, 1, 1, count_include_pad=False)
    values = smooth[0, 0].tolist()
    near = max(int(1.4 * fwhm), 3)
    window = values[reach - near : reach + near + 1]
    top = reach - near + window.index(max(window))
    half = values[top] / 2
    if half <= 0:
        return None
    left = right = top
    while left > 0 and values[left - 1] > half:
        left -= 1
    while right < 2 * reach and values[right + 1] > half:
        right += 1
    return top, float(right - left + 1)


def _as_wide(profile: Tensor, fwhm: float) -> bool:
    """Whether more of the light at the centre of a profile has this width than a third of
    it, and than three times of it. The sky under it may slope."""
    reach = len(profile) // 2
    distance = torch.arange(-reach, reach + 1, dtype=profile.dtype) / reach
    sky = (torch.ones_like(distance), distance)
    line = _gaussian(distance, fwhm / reach)
    for other in (fwhm / 3, 3 * fwhm):
        terms = torch.stack((line, _gaussian(distance, other / reach), *sky), 1)
        light = torch.linalg.solve(terms.T @ terms, terms.T @ profile)
        if light[0] <= light[1].clamp_min(0):
            return False
    return True


def _on_pixels(
    residual: Tensor, weight: Tensor, line: Line, every: int = 4
) -> tuple[float, float]:
    """Brightness and width of a line on the pixels, without any bound on their values.

    Both come from the median along the line, after its segments are shifted to their
    brightest place: the fit on bins may be off by a few pixels, and stars must not count."""
    reach = max(math.ceil(1.5 * line.fwhm), 12)
    lit = slice(line.path.first, line.path.last + 1)
    values, used = (q[lit][::every] for q in strip(residual, weight, line.path, reach))
    size = _SEGMENT // every
    count = len(values) // size
    if count < _FEWEST:
        return 0.0, line.fwhm
    values = torch.where(used > 0, values, torch.nan)[: count * size]
    level = values.view(count, size, -1).nanmedian(1).values
    level = torch.nan_to_num(level - level.nanmedian(1, keepdim=True).values)
    near = reach // 2
    brightest = level[:, near : 2 * reach + 1 - near].argmax(1, keepdim=True)
    place = brightest + torch.arange(2 * near + 1, device=level.device)
    profile = level.gather(1, place).median(0).values.cpu()
    measured = _half_maximum(profile, 1.0)
    if measured is None:
        return 0.0, line.fwhm
    return float(profile[near]), measured[1] / line.path.slant()


def fit_bright(residual: Tensor, weight: Tensor, line: Line) -> Line | None:
    """The fit of a very bright line on the pixels, all of them divided by the same number.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        line: a fit whose bounds may have made the line wider than it is.

    Returns:
        The better fit, or ``None`` if the line is not that bright.
    """
    bright, fwhm = _on_pixels(residual, weight, line)
    dim = bright / _BRIGHT
    if dim <= 1:
        return None
    (fitted,) = fit_lines(
        residual[None],
        weight[None],
        [Start(0, line.start, line.end, max(fwhm, 2.5), dim)],
        reach=max(SCALES[0].reach, math.ceil(3.5 * fwhm)),
        segment=_SEGMENT,
        steps=(1.0, 0.5, 0.25),
    )
    if fitted is None:
        return None
    return replace(
        fitted,
        peak=fitted.peak * dim,
        brightness=fitted.brightness * dim,
        error=fitted.error * dim,
    )


class Job(NamedTuple):
    """A proposed line that is to be fitted.

    Args:
        image: which of the images it is on.
        candidate: the proposal.
        sure: whether to stay at the scale of the proposal.
    """

    image: int
    candidate: Candidate
    sure: bool = False


def fit_candidates(
    residual: Tensor, weight: Tensor, bins: tuple[Tensor, Tensor], jobs: Sequence[Job]
) -> list[Line | None]:
    """Fit proposed lines on bins of four by four pixels first. Only a narrow line that
    passes there, or a very bright one, is worth the full pixels.

    A bright wide trail is found at the finest scale too. A fit takes the level of the sky
    beyond half of its reach, so a line that is wider than that is fitted again further out.
    Likewise a bright narrow one is found at the wider scales, and is fitted again as such.

    Args:
        residual: ``(I, H, W)`` images minus sky, in units of the noise.
        weight: ``(I, H, W)`` one for a value to use, zero otherwise.
        bins: values with unit noise, and weights, on bins of :data:`BIN` pixels.
        jobs: the proposals.

    Returns:
        For each the line in pixels, or ``None``.
    """
    lines: list[Line | None] = [None] * len(jobs)
    fine: list[tuple[int, Start]] = []
    left = dict(enumerate(jobs))
    while left:
        # What is fitted again goes to the first scale or to the second one. With the last one
        # ahead of them, most of it is still in time for these.
        for scale in (SCALES[-1], *SCALES[:-1]):
            some = {n: j for n, j in left.items() if j.candidate.scale is scale}
            left = {n: j for n, j in left.items() if n not in some}
            fits = _on_bins(bins, list(some.values()), scale)
            for (n, (image, candidate, sure)), coarse in zip(some.items(), fits):
                if coarse is None:
                    continue
                wide = scale.fwhm > NARROW
                lost = not wide and coarse.fwhm > _bin_reach(scale) * BIN / 2
                if coarse.fwhm > NARROW and coarse.peak > _FAINT:
                    lines[n] = fit_bright(residual[image], weight[image], coarse)
                    if lines[n] is not None:
                        continue
                finest = wide and coarse.fwhm <= NARROW
                # The widest scale measures no width well that is less than a quarter of
                # its own.
                less = scale is SCALES[-1] and coarse.fwhm < scale.fwhm / 4
                if not sure and (lost or less or finest):
                    other = replace(
                        candidate,
                        start=coarse.start,
                        end=coarse.end,
                        scale=SCALES[0 if finest else 1],
                    )
                    left[n] = Job(image, other, lost or finest)
                    continue
                lines[n] = coarse
                uneven = coarse.contrast > 12 and candidate.steady < 0.35
                if wide or coarse.snr < 5 or coarse.support < 0.55 or uneven:
                    continue
                if coarse.fwhm <= scale.reach / 2:
                    width = max(scale.fwhm, min(coarse.fwhm, NARROW))
                    fine.append((n, Start(image, coarse.start, coarse.end, width)))
    # Only lines of the finest scale get here.
    fits = fit_lines(
        residual,
        weight,
        [start for _, start in fine],
        reach=SCALES[0].reach,
        segment=_SEGMENT,
        steps=(0.5, 0.25),
    )
    for (n, _), line in zip(fine, fits, strict=True):
        lines[n] = line or lines[n]
    return lines


def _bin_reach(scale: Scale) -> int:
    """How far from a line a fit reads the bins."""
    return max(scale.reach // BIN, 14)


def _on_bins(
    bins: tuple[Tensor, Tensor], jobs: Sequence[Job], scale: Scale
) -> list[Line | None]:
    """The fit of proposals of one scale on the bins, in pixels."""
    wide, width = scale.fwhm > NARROW, max(scale.fwhm / BIN, 1.75)
    ends = [(j.candidate.start, j.candidate.end) for j in jobs]
    lines = fit_lines(
        *bins,
        [
            Start(j.image, enlarged(a, 1 / BIN), enlarged(b, 1 / BIN), width)
            for j, (a, b) in zip(jobs, ends, strict=True)
        ],
        reach=_bin_reach(scale),
        segment=_SEGMENT // BIN,
        steps=(1.0, 0.5, 0.25) if wide else (1.0, 0.5),
        limit=6.0 if wide else 12.0,
    )
    return [line and line.enlarged(BIN) for line in lines]
