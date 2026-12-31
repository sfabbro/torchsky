"""Trails followed across the detectors of a camera.

All pieces of one trail lie on one straight line on the sky. The line through those that are
known tells where the trail crosses every other detector, how wide it is and about how
bright. Far less evidence is needed there than in a search, so pieces that are too faint for
one are found. A line that leads to the spike of a star is no trail.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace
from statistics import median
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from ...quality import DEFAULT_ZERO_WEIGHT_BITS
from ...wcs.alignment import TangentPlaneFrame
from ...wcs.core import _sky_wcs
from ._detector import bounded
from ._fit import NARROW, OFFSETS, Line, Start, fit_lines
from ._light import measure_light
from ._trails import (
    DIM,
    VOTE,
    hugs_border,
    is_faint,
    measured_apart,
    same_line,
    short_and_even,
    take_out,
)
from ._votes import Point, chord, distance, sources

if TYPE_CHECKING:
    from ._defects import Defects

# Signal-to-noise ratio of the best piece of a trail that is followed, of a new piece, and of
# one that is no accident even if only a part of the detector shows it.
_KNOWN, _TAKEN, _CLEAR = 8.0, 5.0, 15.0
# The same for a new piece that shows only without the light of stars and galaxies. Of 3,623
# places on real exposures where no trail is, 12 reached 5.1 to 7.1 there, and 14 of the 18
# pieces that are found this way have more than this.
_HIDDEN = 7.5
# A chord shorter than this many pixels is not looked at. The segments of the fit are short
# on short chords.
_SHORTEST, _LONG = 60.0, 400.0
# A piece lies on a trail if its ends are within so many pixels of the line, and half of its
# width. The direction of a spike is less well known.
_NEAR, _SPIKE = 14.0, 24.0
# A trail with a spike on its line needs so many pieces to stay one.
_PIECES = 3
# Error of the end of a piece in pixels, beside that from its noise: the astrometry, and the
# air that moves the image.
_ASTROMETRY = 1.0
# Each round follows the trails that gained a piece in the last one.
_ROUNDS = 3


@torch.no_grad()
def link_trails(
    images: Sequence[Tensor],
    found: Sequence[Defects],
    wcs: Sequence[Any],
    *,
    executor: Executor | None = None,
) -> list[Defects]:
    """Follow every trail across the detectors of one exposure.

    Args:
        images: the image of each detector, as it was given to :func:`find_defects`.
        found: their defects.
        wcs: the WCS of each image: a FITS header, a :class:`~torchsky.wcs.WCS`, or any
            object with ``pixel_to_world(x, y)``. If columns were cut off an image, take
            their number off ``CRPIX1``.
        executor: runs the detectors side by side if it is given, for example a
            ``ThreadPoolExecutor``.

    Returns:
        The defects of each detector, with the pieces of trails that were missing. These are
        marked as ``linked``, and all pieces of a trail have the same ``track``. What was
        given is not changed.

    Raises:
        ValueError: if the three lists differ in length, or if a WCS does not cover its
            detector.
    """
    if not len(images) == len(found) == len(wcs):
        raise ValueError("images, found and wcs must have the same length")
    if not found:
        return []
    shapes = [(int(d.bits.shape[0]), int(d.bits.shape[1])) for d in found]
    planes = _planes(wcs, shapes)
    lines = [list(d.lines) for d in found]
    changed: set[int] = set()
    apply = map if executor is None else executor.map

    def follow(job: tuple[int, list[_Crossing]]) -> list[Line]:
        number, crossings = job
        # Every thread has a gradient mode of its own.
        with torch.no_grad():
            return _follow(images[number], found[number], lines[number], crossings)

    fresh: set[int] = set()  # the identities of the lines found in the last round
    for round_ in range(_ROUNDS):
        tracks = _tracks(lines, planes)
        jobs: dict[int, list[_Crossing]] = {}
        for track in tracks:
            if round_ and not any(id(p.line) in fresh for p in track.pieces):
                continue
            if round_ == 0 and _leads_to_spike(track, lines, planes, shapes):
                for piece in track.pieces:
                    own = lines[piece.detector]
                    own[own.index(piece.line)] = replace(piece.line, kind="spike")
                    changed.add(piece.detector)
                continue
            if max(p.line.snr for p in track.pieces) <= _KNOWN:
                continue
            for number, crossing in track.crossings(planes, shapes):
                jobs.setdefault(number, []).append(crossing)
        order = sorted(jobs.items())
        fresh = set()
        for (number, _), new in zip(order, apply(follow, order), strict=True):
            if new:
                # A line that the search refused may be the same one.
                old = [o for o in lines[number] if not _replaced(o, new)]
                lines[number] = old + new
                fresh.update(id(line) for line in new)
                changed.add(number)
        if not fresh:
            break
    for number, track in enumerate(_tracks(lines, planes)):
        for piece in track.pieces:
            own = lines[piece.detector]
            own[own.index(piece.line)] = replace(piece.line, track=number)
    return [
        d.with_lines(tuple(own)) if i in changed else replace(d, lines=tuple(own))
        for i, (d, own) in enumerate(zip(found, lines, strict=True))
    ]


# ------------------------------------------------------------------ the common plane
@dataclass(frozen=True)
class _Plane:
    """The pixels of a detector on a plane that touches the sky, as an affine map.

    The unit of the plane is about one pixel.

    Args:
        matrix: columns and rows to the plane.
        inverse: the way back.
        pixel: a place on the detector.
        place: the same place on the plane.
    """

    matrix: tuple[Point, Point]
    inverse: tuple[Point, Point]
    pixel: Point
    place: Point

    def on_sky(self, point: Point) -> Point:
        return _affine(self.matrix, point, self.pixel, self.place)

    def on_detector(self, point: Point) -> Point:
        return _affine(self.inverse, point, self.place, self.pixel)


def _affine(
    matrix: tuple[Point, Point], point: Point, origin: Point, to: Point
) -> Point:
    (a, b), (c, d) = matrix
    x, y = point[0] - origin[0], point[1] - origin[1]
    return a * x + b * y + to[0], c * x + d * y + to[1]


def _planes(wcs: Sequence[Any], shapes: Sequence[tuple[int, int]]) -> list[_Plane]:
    """All detectors on one plane. What is straight on the sky is straight on it."""
    grids = []
    for one, (rows, columns) in zip(wcs, shapes, strict=True):
        y, x = torch.meshgrid(
            torch.linspace(0, rows - 1, 5, dtype=torch.float64),
            torch.linspace(0, columns - 1, 5, dtype=torch.float64),
            indexing="ij",
        )
        x, y = x.flatten(), y.flatten()
        lon, lat = _sky_wcs(one).pixel_to_world(x, y)
        grids.append((x, y, lon.double().cpu(), lat.double().cpu()))
    frame = TangentPlaneFrame.from_points(
        torch.cat([g[2] for g in grids]), torch.cat([g[3] for g in grids])
    )
    planes: list[_Plane] = []
    pixel = 0.0  # size of the first one in degrees
    for x, y, lon, lat in grids:
        u, v = frame.world_to_plane(lon, lat)
        x0, y0 = float(x.mean()), float(y.mean())
        terms = torch.stack((x - x0, y - y0, torch.ones_like(x)), 1)
        fitted = torch.linalg.lstsq(terms, torch.stack((u, v), 1)).solution.T
        if not bool(torch.isfinite(fitted).all()):
            raise ValueError(
                "a WCS gives no place on the sky for a part of its detector"
            )
        pixel = pixel or math.sqrt(abs(float(torch.linalg.det(fitted[:, :2]))))
        (a, b, u0), (c, d, v0) = (fitted / pixel).tolist()
        area = a * d - b * c
        inverse = ((d / area, -b / area), (-c / area, a / area))
        planes.append(_Plane(((a, b), (c, d)), inverse, (x0, y0), (u0, v0)))
    return planes


# ------------------------------------------------------------------ pieces of one trail
@dataclass(frozen=True)
class _Piece:
    """A trail on one detector, with its ends on the common plane."""

    detector: int
    line: Line
    start: Point
    end: Point

    @property
    def middle(self) -> Point:
        (a, b), (c, d) = self.start, self.end
        return (a + c) / 2, (b + d) / 2


@dataclass(frozen=True)
class _Crossing:
    """Where a trail must cross a detector, and what it looks like there."""

    start: Point
    end: Point
    away: float  # distance on the plane from the nearest known piece
    fwhm: float
    peak: float

    def holds(self, line: Line, within: float = _NEAR) -> bool:
        """Whether a line lies on it."""
        limit = within + self.fwhm / 2
        return all(
            distance(p, self.start, self.end) < limit for p in (line.start, line.end)
        )


@dataclass
class _Track:
    """The pieces of one trail, and the straight line through them."""

    pieces: list[_Piece]
    start: Point = field(init=False)
    end: Point = field(init=False)

    def __post_init__(self) -> None:
        self.fit()

    def fit(self) -> None:
        """The line with the least squares of the distances to all ends."""
        total = u0 = v0 = 0.0
        ends = []
        for piece in self.pieces:
            line = piece.line
            weight = 1 / (_ASTROMETRY**2 + (line.fwhm / max(line.snr, 1.0)) ** 2)
            for u, v in (piece.start, piece.end):
                ends.append((weight, u, v))
                total, u0, v0 = total + weight, u0 + weight * u, v0 + weight * v
        u0, v0 = u0 / total, v0 / total
        uu = sum(w * (u - u0) ** 2 for w, u, _ in ends)
        vv = sum(w * (v - v0) ** 2 for w, _, v in ends)
        uv = sum(w * (u - u0) * (v - v0) for w, u, v in ends)
        angle = math.atan2(2 * uv, uu - vv) / 2
        self.start, self.end = (u0, v0), (u0 + math.cos(angle), v0 + math.sin(angle))

    @property
    def fwhm(self) -> float:
        return median(p.line.fwhm for p in self.pieces)

    @property
    def peak(self) -> float:
        return median(p.line.peak for p in self.pieces)

    def off(self, piece: _Piece) -> float:
        """Largest distance of the ends of a piece from the line, in pixels."""
        return max(distance(p, self.start, self.end) for p in (piece.start, piece.end))

    def away(self, place: Point) -> float:
        """Distance of a place from the nearest piece."""
        return min(math.dist(place, p.middle) for p in self.pieces)

    def crossings(
        self, planes: Sequence[_Plane], shapes: Sequence[tuple[int, int]]
    ) -> list[tuple[int, _Crossing]]:
        """Where the line crosses the detectors on which no piece is known."""
        known = {p.detector for p in self.pieces}
        found = []
        for number, (plane, shape) in enumerate(zip(planes, shapes, strict=True)):
            if number in known:
                continue
            cut = chord(
                plane.on_detector(self.start), plane.on_detector(self.end), shape
            )
            if cut is None or math.dist(*cut) < _SHORTEST:
                continue
            middle = plane.on_sky(
                ((cut[0][0] + cut[1][0]) / 2, (cut[0][1] + cut[1][1]) / 2)
            )
            place = _Crossing(*cut, self.away(middle), self.fwhm, self.peak)
            found.append((number, place))
        return found


def _tracks(lines: Sequence[Sequence[Line]], planes: Sequence[_Plane]) -> list[_Track]:
    """The trails of all detectors, those on one line together.

    A track grows from its best piece by the nearest one that lies on it, and the line is
    fitted again each time. So it is well known before it reaches far."""
    left = [
        _Piece(i, line, planes[i].on_sky(line.start), planes[i].on_sky(line.end))
        for i, own in enumerate(lines)
        for line in own
        if line.kind == "trail"
    ]
    # The best is the one whose direction is known best.
    left.sort(key=lambda p: -p.line.length * p.line.snr / p.line.fwhm)
    tracks = []
    while left:
        track = _Track([left.pop(0)])
        while on := [p for p in left if track.off(p) < _NEAR + p.line.fwhm / 2]:
            nearest = min(on, key=lambda p: track.away(p.middle))
            left.remove(nearest)
            track.pieces.append(nearest)
            track.fit()
        tracks.append(track)
    return tracks


def _leads_to_spike(
    track: _Track,
    lines: Sequence[Sequence[Line]],
    planes: Sequence[_Plane],
    shapes: Sequence[tuple[int, int]],
) -> bool:
    """Whether a star on another detector may have made these few pieces. Its spike is
    brightest near the star. A line there that is fainter than they are is the trail itself,
    with a star on it."""
    return len({p.detector for p in track.pieces}) < _PIECES and any(
        o.kind == "spike" and o.peak > place.peak and place.holds(o, _SPIKE)
        for number, place in track.crossings(planes, shapes)
        for o in lines[number]
    )


# ------------------------------------------------------------------ new pieces
def _follow(
    image: Tensor,
    defects: Defects,
    lines: Sequence[Line],
    crossings: list[_Crossing],
) -> list[Line]:
    """The trails of other detectors that go on here and were not known."""
    known = [line for line in lines if line.kind == "trail"]
    new: list[Line] = []
    residual = weight = bright = None
    for place in sorted(crossings, key=lambda c: c.away):
        if any(place.holds(o) for o in known + new):
            continue
        if residual is None or weight is None:
            residual, weight = _residual(image, defects, known)
        here = _fit_crossing(residual, weight, place) or _refused(lines, place)
        if here is None and is_faint(place.peak, place.fwhm):
            # The light of stars and galaxies may hide it.
            if bright is None:
                bright = sources(bounded(residual, VOTE) * weight, weight)
            here = _fit_crossing(residual, weight * ~bright, place, _HIDDEN)
        if here is None or any(same_line(here, o) for o in known + new):
            continue
        here = replace(here, kind="trail", linked=True)
        here = replace(here, light=measure_light(residual, weight, here))
        if here.peak < DIM:
            (here,) = measured_apart(residual, weight, [here], [True], [True])
        take_out(here, weight)
        new.append(here)
    return new


def _fit_crossing(
    residual: Tensor, weight: Tensor, place: _Crossing, least: float = _TAKEN
) -> Line | None:
    """The line at the place where it is expected, if it looks like the known trail and has at
    least this signal-to-noise ratio."""
    length = math.dist(place.start, place.end)
    width = max(place.fwhm, 3.0)
    # The first round of the fit looks as far as a piece may lie from the trail.
    step = (_NEAR + width / 2) / OFFSETS * 6 / width
    (here,) = fit_lines(
        residual[None],
        weight[None],
        [Start(0, place.start, place.end, width)],
        reach=40 if width < NARROW else max(100, int(2.4 * width)),
        segment=32 if length > _LONG else 12,
        steps=(step, step / 2, step / 4),
        exact=True,
    )
    shape = (residual.shape[0], residual.shape[1])
    if here is None or not place.holds(here) or hugs_border(here, shape):
        return None
    if here.snr < least or not 0.2 < here.peak / place.peak < 5:
        return None
    # Noise alone puts the 90th percentile 1.28 errors of a segment above the median. A star
    # adds to that, but does no harm if it is in one place.
    contrast = here.contrast - 1.28 * float(here.error.median()) / here.peak
    even = (here.support > 0.6 and contrast < 3) or (
        here.support > 0.8 and contrast < 10
    )
    # The exposure may start or end while the satellite is here, or it flashes.
    part = here.snr > _CLEAR and here.support > 0.7 and contrast < 6
    part = part and here.length > max(10 * here.fwhm, 200)
    if (even and here.length > length / 2) or short_and_even(here) or part:
        return here
    return None


def _refused(lines: Sequence[Line], place: _Crossing) -> Line | None:
    """The clearest line that the search saw at this place and refused by itself. A satellite
    that turns has any brightness there, so only the width has to agree."""
    there = [
        line
        for line in lines
        if line.kind in ("fading", "partial", "peaked")
        and line.snr > _KNOWN
        and 0.5 < line.fwhm / place.fwhm < 2
        and place.holds(line)
    ]
    return max(there, key=lambda line: line.snr, default=None)


def _residual(
    image: Tensor, defects: Defects, known: Sequence[Line]
) -> tuple[Tensor, Tensor]:
    """What the search for trails looked at, without the pixels that are flagged and without
    the known trails."""
    background = defects.background
    clean = (defects.bits & int(DEFAULT_ZERO_WEIGHT_BITS)) == 0
    residual = (image.to(torch.float32) - background.level()) / background.noise()
    residual = torch.where(clean, residual, 0.0)
    if defects.rows is not None:
        for (first, last), offset in zip(
            background.amplifiers, defects.rows, strict=True
        ):
            residual[:, first:last] -= offset[:, None]
    weight = clean.to(residual.dtype)
    for line in known:
        take_out(line, weight)
    return residual, weight


def _replaced(line: Line, new: Sequence[Line]) -> bool:
    """Whether a line that was refused is one that has now been followed."""
    refused = ("weak", "partial", "peaked", "fading", "blob", "band", "spike")
    return line.kind in refused and any(same_line(line, o) for o in new)
