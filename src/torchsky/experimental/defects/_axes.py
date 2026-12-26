"""Trails along the rows or the columns of a detector.

A geostationary satellite stands still while the sky turns, so its trail follows the rows of
a camera that has north up. The trail of one on a polar orbit may follow the columns. The
search along all lines leaves rows and columns out, the offset of every row is measured and
taken off, and a column that stands out is flagged as bad: each of them would take a part of
such a trail. So these trails are looked for first, by what the electronics do not do. A
trail is one ridge as wide as a star, as bright at one end as at the other, and it may climb.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._detector import SAMPLED, bounded, narrower_than_stars
from ._fit import NARROW, Line, Start, fit_bright, fit_lines
from ._trails import (
    SHORTEST,
    VOTE,
    hugs_border,
    same_line,
    through_star,
    with_light,
)
from ._votes import MEDIAN, SCALES, aligned

# Each row, or column, is read in so many parts.
_PARTS = 16
# The level around a row is the median of every fourth row up to so many away.
_AWAY, _EVERY = 64, 4
# Rows that a line climbs from the first column to the last one, at most, and the step. The
# offsets of the rows take a tenth of the light of a line that climbs 32, and next to nothing
# beyond 48. A column of a tall detector is taken for a bad one at a climb of twice that, so
# the limit is also a share of the length.
_CLIMB, _SHARE, _STEP = 48, 0.024, 4
# Width of a line over that of the stars, and that of the stars if it is not known.
_WIDER, _STARS = 1.3, 4.0
# The median part must stand so many errors above the scatter of the rows. All but two of
# the parts have at least the first share of its light, and at most the second.
_LEAST, _EVEN = 10.0, (0.5, 2.0)
# Lines that are fitted at most.
_FITTED = 6
# In the blue the flat field of a thinned detector has stripes along the rows. Those of
# MegaCam reach half of the noise of the sky, and are wider than NARROW.
_STRIPE = 0.5


def find_row_trails(
    residual: Tensor,
    weight: Tensor,
    *,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> list[Line]:
    """Trails that climb by less than 50 rows from one side of the detector to the other.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise, before the offsets of
            the rows are taken off.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        The trails with their light, the brightest first.
    """
    lines = _search(residual, weight, stars, wells, columns=False)
    return [with_light(residual, weight, line) for line in lines]


def find_column_trails(
    residual: Tensor,
    weight: Tensor,
    *,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> list[Line]:
    """Trails that follow the columns, but not exactly: they climb by more than their width,
    and by less than 3 percent of the detector. Those that climb less look like bad columns.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise, before the bad columns are
            taken out.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        The trails with their light, the brightest first.
    """
    lines = _search(residual, weight, stars, wells, columns=True)
    return [with_light(residual, weight, line) for line in lines]


def _search(
    residual: Tensor,
    weight: Tensor,
    stars: float | None,
    wells: Tensor | None,
    *,
    columns: bool,
) -> list[Line]:
    """The trails along the rows, or along the columns."""
    width = _WIDER * (stars or _STARS)
    box = max(round(width), 3) | 1
    shape = (residual.shape[0], residual.shape[1])
    length = shape[0] if columns else shape[1]
    level, most = _levels(residual, weight, box, columns), _CLIMB
    if columns:
        # What a column does all along does not count.
        level = level - level.nanmedian(1, keepdim=True).values
        most = max(most, int(_SHARE * length))
    ridges = _ridges(level, box, most)
    starts = []
    for middle, climb, _, _ in ridges:
        before, after, last = middle - climb / 2, middle + climb / 2, length - 1.0
        if columns:
            starts.append(Start(0, (before, 0.0), (after, last), width))
        else:
            starts.append(Start(0, (0.0, before), (last, after), width))
    lines = fit_lines(
        residual[None],
        weight[None],
        starts,
        reach=SCALES[0].reach,
        segment=min(32, length // 12),
        steps=(0.5, 0.25),
    )
    found: list[Line] = []
    for (_, _, ratio, steady), line in zip(ridges, lines, strict=True):
        if line is not None:
            line = fit_bright(residual, weight, line) or line
        if line is None or not _is_trail(line, shape, wells):
            continue
        if columns and aligned(line.start, line.end, line.fwhm):
            continue
        if not columns and _is_row(residual, weight, line, stars or SAMPLED):
            continue
        if not any(same_line(line, other) for other in found):
            found.append(replace(line, kind="trail", chord=ratio, steady=steady))
    return found


def _levels(residual: Tensor, weight: Tensor, box: int, columns: bool) -> Tensor:
    """``(H, P)`` mean of the rows in each part over ``box`` rows, against the rows around
    them; or the same of the columns, ``(W, P)``. NaN where too few pixels are left."""
    size = residual.shape[0 if columns else 1] // _PARTS

    def summed(x: Tensor) -> Tensor:
        if columns:
            return x[: size * _PARTS].reshape(_PARTS, size, -1).sum(1).T
        return x[:, : size * _PARTS].reshape(-1, _PARTS, size).sum(2)

    total, number = summed(bounded(residual, VOTE) * weight), summed(weight)
    known = number > 0.3 * size

    def boxed(x: Tensor) -> Tensor:
        return F.avg_pool1d(x.T[:, None], box, 1, box // 2)[:, 0].T

    share = boxed(known.to(total.dtype))
    level = boxed(torch.where(known, total / number.clamp_min(1), 0.0))
    level = torch.where(share > 0.5, level / share.clamp_min(0.5), torch.nan)
    wide = F.pad(level.T[None], (_AWAY, _AWAY + _EVERY), value=torch.nan)[0]
    near = wide.unfold(1, 2 * _AWAY + 1, _EVERY)[..., ::_EVERY]
    around = near.nanmedian(2).values.repeat_interleave(_EVERY, 1)[:, : len(level)]
    return level - around.T


def _ridges(level: Tensor, box: int, most: int) -> list[tuple[int, int, float, float]]:
    """The lines on which most parts stand out, the best first: the row at the middle of the
    detector, the climb, the ratio of signal to noise, and how even the light is."""
    rows, part = level.shape[0], torch.arange(_PARTS)
    noise = MAD_TO_SIGMA * level.abs().nanmedian(0).values
    score = torch.nan_to_num(level / noise.clamp_min(1e-3))
    most -= most % _STEP
    climbs = torch.arange(-most, most + 1, _STEP)
    # By how many rows each part lies above the middle, for every climb.
    above = (climbs[:, None] * ((part + 0.5) / _PARTS - 0.5)).round().long()
    # The median part stands out if more than half of them do, which is quick to count.
    room, scale = int(above.max()), math.sqrt(_PARTS) / MEDIAN
    high = F.pad(score.T, (room, room), mode="replicate") >= _LEAST / scale
    there = part.to(level.device), (above + room).to(level.device)
    count = high.unfold(1, rows, 1)[there].sum(1, dtype=torch.uint8)
    middle, climb = torch.nonzero(count.T > _PARTS // 2).cpu().T
    place = (middle[:, None] + above[climb]).clamp(0, rows - 1).to(level.device)
    parts, light = torch.stack((score, level))[:, place, there[0]].cpu()
    ratio = parts.median(1).values * scale
    found = []
    for _ in range(min(_FITTED, len(ratio))):
        best = int(ratio.argmax())
        if ratio[best] < _LEAST:
            break
        ranked = torch.nan_to_num(light[best]).sort().values
        ranked = ranked / ranked[(_PARTS - 1) // 2]
        if ranked[2] > _EVEN[0] and ranked[-3] < _EVEN[1]:
            row, steady = int(middle[best]), float(ranked[2])
            found.append((row, int(climbs[climb[best]]), float(ratio[best]), steady))
        ratio[(middle - middle[best]).abs() <= 3 * box] = 0
    return found


def _is_row(residual: Tensor, weight: Tensor, line: Line, stars: float) -> bool:
    """The rows themselves are sharper than the stars: one or two that the detector made
    bright, as where two of its blocks meet. Light that climbs would be wider on them. Where
    more rows are bright, the rule for bad rows does not see them, so they stay a trail."""
    first, last = line.start[1], line.end[1]
    if abs(last - first) > _STEP:
        return False
    middle = round((first + last) / 2)
    near = slice(max(middle - _AWAY, 0), middle + _AWAY + 1)
    level = _levels(residual[near], weight[near], 1, False).nanmedian(1).values
    score = torch.nan_to_num(level / (MAD_TO_SIGMA * level.abs().nanmedian()))
    score = F.pad(score, (3, 3))
    top = middle - near.start + 1  # two rows before the middle one
    top += int(score[top : top + 5].argmax())
    three = score[top - 1 : top + 2]
    dark = float(torch.maximum(score[top - 3], score[top + 3])) < float(score[top]) / 4
    return dark and bool(narrower_than_stars(three, torch.zeros_like(three[0]), stars))


def _is_trail(line: Line, shape: tuple[int, int], wells: Tensor | None) -> bool:
    """Long, narrow and even from border to border, and not the spike of a star."""
    even = line.support > 0.9 and line.contrast < 2 and line.stops < 2
    if not even or line.fwhm > NARROW or line.length < SHORTEST or line.peak < _STRIPE:
        return False
    return not (
        hugs_border(line, shape) or (wells is not None and through_star(wells, line))
    )
