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
from collections.abc import Sequence
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._background import Amplifiers
from ._detector import FWHM, SAMPLED, best_run, bounded, narrower_than_stars
from ._fit import NARROW, Line, Point, Start, fit_bright, fit_lines, strip
from ._trails import (
    SHORTEST,
    VOTE,
    at_its_ends,
    beside_wells,
    follows_step,
    hugs_border,
    prominence,
    same_line,
    solid,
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
# Where the readout leaves stripes, all parts of a row are off together. A trail is so many
# times brighter than the scatter of whole rows.
_STRIPES = 6.0
# Lines that are fitted at most.
_FITTED = 6
# In the blue the flat field of a thinned detector has stripes along the rows. Those of
# MegaCam reach half of the noise of the sky, and are wider than NARROW.
_STRIPE = 0.5
# A trail that begins or ends on the detector is looked for in pieces of so many pixels. The
# ratio of signal to noise of a piece that counts fully, the most that one of them adds or
# takes, and what all of them must have.
_PIECE, _RATIO, _VOTES, _SCORE = 64, 2.0, 2.0, 8.0
# So many of the best lines are looked at across, on about so many of their rows, and
# followed in so many groups of them.
_SEEN, _READ, _GROUPS = 60, 608, 8
# A part of a trail has at least this share of the light of another one.
_DIM = 0.4
# The sides of a line along the columns are looked at in so many parts of its length.
_QUARTERS = 4


def find_cut_trails(
    residual: Tensor,
    bent: Tensor,
    weight: Tensor,
    amplifiers: Amplifiers,
    *,
    columns: bool,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> list[Line]:
    """Trails along the rows, or along the columns, that begin or end on the detector, and
    those along the columns from border to border.

    A geostationary satellite moves by 15 arcseconds per second against the stars, so on a
    short exposure both ends are there. Bad columns and rows have sharp sides, and what comes
    from a star fades. A trail has the sides of a star, even light, and it stops at once.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise, before the offsets of
            the rows are taken off.
        bent: the same, :func:`bounded` by ``VOTE``.
        weight: ``(H, W)`` one for a value to use, zero otherwise, before the bad columns are
            taken out.
        amplifiers: columns of each amplifier.
        columns: whether to look along the columns; the rows are searched otherwise.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        The trails with their light, the brightest first.
    """
    shape = (residual.shape[0], residual.shape[1])
    length = shape[0] if columns else shape[1]
    parts = length // _PIECE
    if parts * _PIECE < SHORTEST + _PIECE:
        return []
    width = _WIDER * (stars or _STARS)
    box = max(round(width), 3) | 1
    size = length // parts
    starts = []
    for (before, first), (after, last) in _runs(
        residual, bent, weight, box, parts, columns, stars or SAMPLED
    ):
        # The fit finds the ends. It looks a little beyond.
        a, b = max(first - size, 0.0), min(last + size, float(length)) - 1
        slope = (after - before) / (last - first)
        before, after = before + slope * (a - first), before + slope * (b - first)
        if columns:
            starts.append(Start(0, (before, a), (after, b), width))
        else:
            starts.append(Start(0, (a, before), (b, after), width))
    lines = fit_lines(
        residual[None],
        weight[None],
        starts,
        reach=SCALES[0].reach,
        segment=min(32, length // 12),
        steps=(0.5, 0.25),
    )
    found: list[Line] = []
    across = shape[1] if columns else shape[0]
    for line in lines:
        if line is None:
            continue
        line = fit_bright(residual, weight, line) or line
        core = at_its_ends(line, across)
        if core is None or any(same_line(core, other) for other in found):
            continue
        if _is_cut(residual, weight, core, amplifiers, stars, wells):
            whole = at_its_ends(line, across, partly=True) or core
            found.append(with_light(residual, weight, replace(whole, kind="trail")))
    return found


def find_row_trails(
    residual: Tensor,
    bent: Tensor,
    weight: Tensor,
    *,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> list[Line]:
    """Trails that climb by less than 50 rows from one side of the detector to the other.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise, before the offsets of
            the rows are taken off.
        bent: the same, :func:`bounded` by ``VOTE``.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        The trails with their light, the brightest first.
    """
    lines = _search(residual, bent, weight, stars, wells, columns=False)
    return [with_light(residual, weight, line) for line in lines]


def find_column_trails(
    residual: Tensor,
    bent: Tensor,
    weight: Tensor,
    *,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> list[Line]:
    """Trails that follow the columns, but not exactly: they climb by more than their width,
    and by less than 3 percent of the detector. :func:`find_cut_trails` looks closer, and finds
    those that climb less as well.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        bent: the same, :func:`bounded` by ``VOTE``.
        weight: ``(H, W)`` one for a value to use, zero otherwise, before the bad columns are
            taken out.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        The trails with their light, the brightest first.
    """
    lines = _search(residual, bent, weight, stars, wells, columns=True)
    return [with_light(residual, weight, line) for line in lines]


def _search(
    residual: Tensor,
    bent: Tensor,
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
    level, most = _levels(bent, weight, box, columns), _CLIMB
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


def _levels(
    bent: Tensor, weight: Tensor, box: int, columns: bool, parts: int = _PARTS
) -> Tensor:
    """``(H, P)`` mean of the rows in each part over ``box`` rows, against the rows around
    them; or the same of the columns, ``(W, P)``. NaN where too few pixels are left."""
    size = bent.shape[0 if columns else 1] // parts

    def summed(x: Tensor) -> Tensor:
        if columns:
            return x[: size * parts].reshape(parts, size, -1).sum(1).T
        return x[:, : size * parts].reshape(-1, parts, size).sum(2)

    total, number = summed(bent * weight), summed(weight)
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
    least = _STRIPES * _stripes(level, noise)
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
        bright = float(light[best].nanmedian()) > least
        if bright and ranked[2] > _EVEN[0] and ranked[-3] < _EVEN[1]:
            row, steady = int(middle[best]), float(ranked[2])
            found.append((row, int(climbs[climb[best]]), float(ratio[best]), steady))
        ratio[(middle - middle[best]).abs() <= 3 * box] = 0
    return found


def _stripes(level: Tensor, noise: Tensor) -> float:
    """The scatter of whole rows of ``(H, P)`` levels that is more than chance, if each part
    has its own ``(P,)`` noise."""
    whole = MAD_TO_SIGMA * float(level.nanmedian(1).values.abs().nanmedian())
    alone = MEDIAN * float(noise.nanmedian()) / math.sqrt(level.shape[1])
    return math.sqrt(max(whole**2 - alone**2, 0.0))


def _runs(
    residual: Tensor,
    bent: Tensor,
    weight: Tensor,
    box: int,
    parts: int,
    columns: bool,
    stars: float,
) -> list[tuple[Point, Point]]:
    """Lines that have light on several parts in a row and look like a trail across it, the
    best first: both ends, each with its row, or column, and its place along the detector."""
    level = _levels(bent, weight, box, columns, parts)
    many, part = level.shape[0], torch.arange(parts)
    noise = MAD_TO_SIGMA * level.abs().nanmedian(0).values
    score = level / noise.clamp_min(1e-3)
    vote = (score * _RATIO - _RATIO**2 / 2).clamp(-_VOTES, _VOTES)
    vote = torch.nan_to_num(vote).T
    climbs = torch.arange(-_CLIMB, _CLIMB + 1, 2 * _STEP)
    above = (climbs[:, None] * ((part + 0.5) / parts - 0.5)).round().long()
    room = int(above.max())
    wide = F.pad(vote, (room, room), value=-_VOTES)
    votes = wide.unfold(1, many, 1)[
        part.to(vote.device), (above + room).to(vote.device)
    ]
    total, first, last = torch.stack(best_run(votes)).cpu()
    total = torch.where((last - first) * _PIECE > SHORTEST - 2 * _PIECE, total, 0.0)
    best, climb = total.max(0)
    line = torch.nonzero(best > _SCORE)[:, 0]
    climb = climb[line]
    first, last = first[climb, line], last[climb, line]
    # The brightest come first, by the median of their parts.
    place = (line[:, None] + above[climb]).clamp(0, many - 1)
    lit = (part >= first[:, None]) & (part < last[:, None])
    light = torch.where(lit, score.cpu()[place, part], torch.nan).nanmedian(1).values
    stripes = _STRIPES * _stripes(level, noise) / float(noise.nanmedian())
    order = (light * (last - first).sqrt()).argsort(descending=True)
    order = order[light[order] > stripes]
    # A line has light at other climbs too, so what counts is where its middle is.
    slope = climbs[climb] / parts
    middle = (first + last) / 2 - parts / 2
    image, used = (residual, weight) if columns else (residual.T, weight.T)
    size = len(image) // parts
    table = [q[order].tolist() for q in (line, slope, middle, first, last)]
    seen: list[tuple[float, float]] = []
    runs = []
    for row, tilt, along, begin, end in zip(*table, strict=True):
        here = row + tilt * along
        if any(abs(r + s * along - here) <= 3 * box for r, s in seen):
            continue
        seen.append((row, tilt))
        half = tilt * (end - begin) / 2
        runs.append((here - half, here + half, int(begin) * size, int(end) * size))
        if len(runs) == _SEEN:
            break
    return _followed(image, used, runs, box, stars)[:_FITTED]


def _followed(
    image: Tensor,
    used: Tensor,
    runs: Sequence[tuple[float, float, int, int]],
    box: int,
    stars: float,
) -> list[tuple[Point, Point]]:
    """Both ends of the runs that look like a trail, now followed on the pixels.

    Most rows must have the light, so it is no row of stars. It must be narrow, and fall no
    faster from one column to the next than the light of a star of three quarters of the
    width: the sides of bad columns are sharp.

    Args:
        image: ``(H, W)`` data minus sky, in units of the noise. The runs go along its columns.
        used: ``(H, W)`` one for a value to use, zero otherwise.
        runs: for each the column at its first row and at its last one, and these rows.
        box: width of the light in pixels.
        stars: width of the stars in pixels.
    """
    if not runs:
        return []
    before, after, first, last = torch.tensor(runs).T[..., None]
    middle, climb, size = (before + after) / 2, after - before, last - first
    reach, wide = 3 * box, 6 * box + _CLIMB // 2
    # The same number of rows of each, fewer of a shorter one. They fall into equal parts.
    count = size.clamp_max(_READ) // _PARTS * _PARTS
    step = torch.arange(int(count.max()))
    along = (step * size / count).floor() / size - 0.5
    row = (first + (step * size / count).floor()).long()
    centre = (middle + climb * along).round().long()

    def read(some: Sequence[int], half: int) -> Tensor:
        """``(N, R, 2 half + 1)`` values of some runs by the distance from their centre, NaN
        where there is none to use."""
        place = centre[some][..., None] + torch.arange(-half, half + 1)
        inside = (
            (place >= 0) & (place < image.shape[1]) & (step < count[some])[..., None]
        )
        place = place.clamp(0, image.shape[1] - 1).to(image.device)
        rows = row[some][..., None].clamp_max(len(image) - 1).to(image.device)
        known = inside.to(image.device) & (used[rows, place] > 0)
        return torch.where(known, image[rows, place], torch.nan)

    # A GPU waits twice here, for all runs together.
    values = read(range(len(runs)), reach)
    levels = values.nanmedian(1).values.cpu()
    missing = values.isnan().sum(1).cpu() - (len(step) - count)
    # Two sigma of the difference between two medians.
    noise = 3.5 / count.sqrt()
    profiles = _profiles(levels, missing < count / 2, box)
    near = torch.nonzero(_narrow(profiles, noise[:, 0], box))[:, 0].tolist()
    if not near:
        return []
    steepest = _steepest(stars)
    offset, found = torch.arange(-reach, reach + 1), []
    for n, table in zip(near, read(near, wide).cpu(), strict=True):
        rows = int(count[n])
        table, way, middles = table[:rows], along[n, :rows], centre[n, :rows]

        def beside(line: tuple[float, float]) -> Tensor:
            """``(R, C)`` the values by their distance from a line."""
            place = (line[0] + line[1] * way).round().long() - middles  # noqa: B023
            place = place[:, None] + offset + wide
            values = table.gather(1, place.clamp(0, 2 * wide))  # noqa: B023
            values[(place < 0) | (place > 2 * wide)] = torch.nan
            return values

        line = float(middle[n]), float(climb[n])
        # The sums know the way to a few pixels. Straight through the middle of the light on
        # parts of the rows: the median of all slopes, which a star on some of them does not
        # move.
        group = F.avg_pool1d(_across(beside(line), _GROUPS, box)[:, None], 3, 1, 1)[
            :, 0, 2 * box : -2 * box
        ]
        light = (group - group.amax(1, keepdim=True) / 2).clamp_min(0)
        at = light @ torch.arange(-box, box + 1.0) / light.sum(1).clamp_min(1e-6)
        part = (torch.arange(_GROUPS) + 0.5) / _GROUPS - 0.5
        one, other = torch.triu_indices(_GROUPS, _GROUPS, 1)
        turn = float(((at[other] - at[one]) / (part[other] - part[one])).median())
        line = line[0] + float((at - turn * part).median()), line[1] + turn
        values = beside(line)
        across = _across(values, 1, box)
        if not bool(_narrow(across, noise[n], box)):
            continue
        # What the detector does is sharp right along its columns, and less so along a line
        # that noise has turned a little.
        straight = _across(beside((line[0], 0.0)), 1, box)
        both = torch.cat((across, straight))[:, 2 * box : -2 * box]
        if (
            float(both.diff(dim=1).abs().max())
            > steepest * float(both.max()) + noise[n]
        ):
            continue
        # A row of stars is bright in places. A trail has even light, or the fit refuses it.
        light = _across(values, _PARTS, box)[:, reach - 1 : reach + 2].mean(1)
        if _share_even(light) * float(size[n]) < 0.8 * SHORTEST:
            continue
        ends = line[0] - line[1] / 2, line[0] + line[1] / 2
        found.append(((ends[0], float(first[n])), (ends[1], float(last[n]))))
    return found


def _share_even(light: Tensor) -> float:
    """The largest share of the parts, in one piece, with light like that of one of them."""
    alike = (light[:, None] > _DIM * light) & (_DIM * light[:, None] < light)
    votes = torch.where(alike & (light > _DIM * _STRIPE), 1.0, -2.5)
    _, first, last = best_run(votes[None])
    return float((last - first).max()) / len(light)


def _narrow(profiles: Tensor, noise: Tensor, box: int) -> Tensor:
    """``(N,)`` whether there is light near each line, and less than half of it a little
    further."""
    top = profiles[:, 2 * box : -2 * box].amax(1)
    left, right = profiles[:, box : box + 3], profiles[:, -box - 3 : -box]
    beside = torch.maximum(left.mean(1), right.mean(1))
    return (top > (3 * noise).clamp_min(_STRIPE / 2)) & (beside < top / 2)


def _across(values: Tensor, parts: int, box: int) -> Tensor:
    """``(parts, C)`` profiles across a line, each on one of so many equal parts of it."""
    some = values.view(parts, -1, values.shape[1])
    known = 2 * some.isnan().sum(1) < some.shape[1]
    return _profiles(some.nanmedian(1).values, known, box)


def _profiles(levels: Tensor, known: Tensor, box: int) -> Tensor:
    """Medians ``(N, C)`` of the columns over the level on both sides. What is not known, such
    as a dead column, lies between what is beside it."""
    count = levels.shape[1]
    found, x = levels.clone(), torch.arange(count)
    for n in torch.nonzero(~known.all(1))[:, 0].tolist():
        places = torch.nonzero(known[n])[:, 0]
        if 2 * len(places) < count:
            found[n] = 0
            continue
        right = torch.searchsorted(places, x).clamp(1, len(places) - 1)
        left, right = places[right - 1], places[right]
        share = ((x - left) / (right - left)).clamp(0, 1)
        found[n] = torch.lerp(levels[n][left], levels[n][right], share)
    sides = torch.cat((found[:, :box], found[:, -box:]), 1)
    return found - sides.median(1, keepdim=True).values


def _is_cut(
    residual: Tensor,
    weight: Tensor,
    line: Line,
    amplifiers: Amplifiers,
    stars: float | None,
    wells: Tensor | None,
) -> bool:
    """Even light as wide as a star that stops at once, or that follows the columns from border
    to border, and nothing that a detector or a star does along its rows and columns."""
    shape = (residual.shape[0], residual.shape[1])
    if line.stops == 0 and not (line.path.steep and stars):
        return False
    if line.length < SHORTEST or line.snr < 25:
        return False
    # A line whose light ends near a border is drawn up to the border. That does not count.
    if float(line.places[-1] - line.places[0]) + line.path.segment < SHORTEST:
        return False
    if line.support < 0.9 or line.contrast > 3 or line.peak < _STRIPE:
        return False
    if line.fwhm > 15 or line.fwhm < 0.72 * (stars or SAMPLED):
        return False
    if hugs_border(line, shape) or follows_step(line, amplifiers):
        return False
    if wells is not None and (through_star(wells, line) or beside_wells(wells, line)):
        return False
    if not _stops_at_once(residual, weight, line, amplifiers):
        return False
    if line.stops == 0 and stars and _is_block(residual, weight, line, stars):
        return False
    if solid(residual, weight, line) < (0.5 if line.fwhm > NARROW else 0.35):
        return False
    return prominence(residual, weight, line) > 8


def _is_block(residual: Tensor, weight: Tensor, line: Line, stars: float) -> bool:
    """Whether the light has the sharp sides of a block of bad columns, on most parts of the
    length. Such a block may be wide at one end and narrow at the other."""
    reach = 3 * math.ceil(line.fwhm)
    (before, first), (after, last) = sorted((line.start, line.end), key=lambda p: p[1])
    if abs(after - before) > 2 * line.fwhm:  # no block climbs so much
        return False
    size = (last - first) / _QUARTERS
    sharp = 0
    for part in range(_QUARTERS):
        middle = round(before + (after - before) * (part + 0.5) / _QUARTERS)
        rows = slice(round(first + part * size), round(first + (part + 1) * size))
        columns = slice(max(middle - reach, 0), middle + reach + 1)
        values = residual[rows, columns]
        known = weight[rows, columns] > 0
        table = torch.where(known, values, torch.nan).nanmedian(0).values[None].cpu()
        level = _profiles(table, 2 * known.sum(0)[None].cpu() > len(values), 3)[0]
        noise = 3.5 / math.sqrt(len(values))
        jump = float(level.diff().abs().max())
        sharp += jump > _steepest(stars) * float(level.max()) + noise
    return sharp > _QUARTERS // 2


def _steepest(stars: float) -> float:
    """The largest share of its light by which a star of three quarters of the width falls from
    one pixel to the next."""
    sigma = 0.75 * stars / FWHM
    x = torch.linspace(0, 2 * sigma, 41)
    star = torch.exp(-0.5 * (torch.stack((x, x + 1)) / sigma) ** 2)
    return float((star[0] - star[1]).max())


def _stops_at_once(
    residual: Tensor, weight: Tensor, line: Line, amplifiers: Amplifiers
) -> bool:
    """Whether the light is even up to each end that lies on the detector, and gone after
    it, but not because another amplifier begins there."""
    path, size = line.path, line.path.segment
    reach = math.ceil(line.fwhm / 2)
    values, used = strip(residual, weight, path, 4 * reach)
    place = torch.arange(-4 * reach, 4 * reach + 1, device=values.device).abs()
    core, side = place <= reach, place > 2 * reach

    def light(first: int, last: int) -> float:
        """The median over the rows of the mean across the line, against its sides."""
        first, last = max(first, 0), min(last, path.size)
        part, there = values[first:last], used[first:last] > 0
        seen = there[:, core].sum(1) > reach
        if int(seen.sum()) < max((last - first) // 4, 4):
            return math.nan
        inside = torch.where(there[:, core], part[:, core], torch.nan)[seen]
        beside = torch.where(there[:, side], part[:, side], torch.nan)[seen]
        return float(inside.nanmean(1).median() - beside.nanmedian())

    first, last = path.first, path.last + 1
    level = light(first, last)
    for border in () if path.steep else (a for a, _ in amplifiers[1:]):
        if min(abs(first - border), abs(last - border)) <= size:
            near = size // 2
            left, right = light(border - near, border), light(border, border + near)
            if min(left, right) < 0.3 * level and max(left, right) > 0.6 * level:
                return False
    low, high = path.crossing(residual.shape[1 if path.steep else 0])
    gap = max(1.6 * size, 0.06 * (high - low))
    ends = []
    if first - low > gap:
        ends.append(
            (
                light(first + size, first + 5 * size),
                light(first - 5 * size, first - size),
            )
        )
    if high + 1 - last > gap:
        ends.append(
            (light(last - 5 * size, last - size), light(last + size, last + 5 * size))
        )
    # Nobody knows how it ends if the pixels there cannot be used: the light is NaN then.
    return all(inside > 0.6 * level and beyond < 0.2 * level for inside, beyond in ends)


def _is_row(residual: Tensor, weight: Tensor, line: Line, stars: float) -> bool:
    """The rows themselves are sharper than the stars: one or two that the detector made
    bright, as where two of its blocks meet. Light that climbs would be wider on them. Where
    more rows are bright, the rule for bad rows does not see them, so they stay a trail."""
    first, last = line.start[1], line.end[1]
    if abs(last - first) > _STEP:
        return False
    middle = round((first + last) / 2)
    near = slice(max(middle - _AWAY, 0), middle + _AWAY + 1)
    bent = bounded(residual[near], VOTE)
    level = _levels(bent, weight[near], 1, False).nanmedian(1).values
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
