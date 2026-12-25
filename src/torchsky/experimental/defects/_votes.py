"""Where a straight trail may be: votes along every line, then a test of the whole chord.

Every pixel casts a bounded vote for a bright ridge through it, so no star outvotes a
trail. The sum of the votes along every line proposes candidates. Each one is then judged
on 36 parts of the chord that its line cuts from the detector, by their median: at least
half of the chord must carry the light. A row of stars, a galaxy or a halo does not.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._background import Amplifiers
from ._detector import bounded
from ._radon import radon_levels

#: Column and row of a place on a detector, counted from zero at the centre of a pixel.
Point = tuple[float, float]


@dataclass(frozen=True)
class Scale:
    """One width of trail to look for.

    Args:
        binning: pixels per bin, a multiple of :data:`BIN`.
        tile: side of the squares that are searched, in bins; a power of two.
        first: the shortest strips have ``2**first`` rows of bins.
        fwhm: width that a fit starts from, in pixels.
        core: bins of the ridge.
        side: bins of the level on either side of it.
        taper: weight of the outer bins of the ridge.
        reach: distance from the line that a fit reads, in pixels.
    """

    binning: int
    tile: int
    first: int
    fwhm: float
    core: int
    side: int
    taper: float
    reach: int


#: Pixels per bin of the finest scale. The others are made from it.
BIN = 4
#: Trails up to about 12 pixels wide, up to about 40, and wider ones.
SCALES = (
    Scale(BIN, 512, 7, 6.0, core=3, side=6, taper=0.45, reach=40),
    Scale(16, 128, 5, 28.0, core=3, side=4, taper=1.0, reach=100),
    Scale(16, 128, 5, 110.0, core=9, side=8, taper=1.0, reach=240),
)

# Bins between the ridge and the level beside it.
_GAP = 1
# Largest vote of a bin, in units of its noise.
_VOTE = 3.0
# A line needs this sum to be a proposal, in units of the noise of a sum. Many false ones
# pass, and the test of the chord removes them.
_PROPOSED = 6.0
# Proposals: the best of every block of this many offsets and shifts, so many per strip,
# and so many per scale after the test.
_BLOCK, _PER_STRIP, _PER_SCALE = 16, 6, 8
# Parts of a chord.
_PARTS = 36
# The strips lie on a grid, and a trail that begins and ends on the detector may lie half on
# one of them and half on the next. So each strip is also judged after it slid along its line
# by these shares of its length. It stays there if its ratio is so many times larger.
_SLIDES, _BETTER = (-0.5, -0.25, 0.25, 0.5), 1.5
#: The median of a sample scatters by this much more than its mean.
MEDIAN = 1.2533
# Random chords that measure the chance level of a detector, and the scatter that the
# statistic has on pure noise.
_CHORDS, _NOISE = 300, 1.3


class Votes(NamedTuple):
    """Votes for a ridge through every bin, ``(H, W)`` each, with noise of about one."""

    steep: Tensor  # for lines nearer to the columns: the ridge is taken across the rows
    shallow: Tensor  # for lines nearer to the rows


@dataclass(frozen=True)
class Candidate:
    """A line that is worth a fit.

    Args:
        start: one end of the strip where it was found, in pixels.
        end: the other end.
        chord: robust signal-to-noise ratio over the whole chord.
        strip: the same over the strip.
        steady: how even the light is along the chord, one for a constant line.
        scale: the scale at which it was found.
    """

    start: Point
    end: Point
    chord: float
    strip: float
    steady: float
    scale: Scale

    @property
    def rank(self) -> float:
        return max(self.chord, 0.7 * self.strip)


# ------------------------------------------------------------------ geometry
def chord(
    start: Point, end: Point, shape: tuple[int, int]
) -> tuple[Point, Point] | None:
    """The part of the infinite line through two points that lies on a detector.

    Args:
        start: one point.
        end: another one.
        shape: rows and columns.

    Returns:
        Its ends, or ``None`` if the line misses the detector.
    """
    (x, y), dx, dy = start, end[0] - start[0], end[1] - start[1]
    low, high = -math.inf, math.inf
    for step, origin, size in ((dx, x, shape[1]), (dy, y, shape[0])):
        if step == 0:
            if not 0 <= origin <= size - 1:
                return None
            continue
        near, far = sorted((-origin / step, (size - 1 - origin) / step))
        low, high = max(low, near), min(high, far)
    if low >= high or not math.isfinite(high - low):
        return None
    return (x + low * dx, y + low * dy), (x + high * dx, y + high * dy)


def enlarged(point: Point, factor: float) -> Point:
    """The place in pixels of one in bins of ``factor`` pixels."""
    x, y = ((c + 0.5) * factor - 0.5 for c in point)
    return x, y


def distance(point: Point, start: Point, end: Point) -> float:
    """Distance of a point from the infinite line through two others."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    cross = (point[0] - start[0]) * dy - (point[1] - start[1]) * dx
    return abs(cross) / max(math.hypot(dx, dy), 1.0)


def aligned(start: Point, end: Point, fwhm: float = 0.0) -> bool:
    """Whether a line drifts by less than its width from a detector row or column. Then it
    cannot be told from one."""
    dx, dy = abs(end[0] - start[0]), abs(end[1] - start[1])
    return min(dx, dy) < max(6.0, 0.0025 * max(dx, dy), fwhm)


# ------------------------------------------------------------------ votes
def binned(votes: Tensor, weight: Tensor, factor: int) -> tuple[Tensor, Tensor]:
    """Sums of the votes and of their weights over bins of ``factor`` by ``factor``."""
    area = factor * factor
    both = (F.avg_pool2d(q[None, None], factor)[0, 0] * area for q in (votes, weight))
    total, count = both
    return total, count


def ridge_votes(
    total: Tensor, count: Tensor, scale: Scale, amplifiers: Amplifiers
) -> Votes:
    """How much every bin stands above its two sides, bounded, in units of its noise.

    Args:
        total: ``(H, W)`` sums of the bounded residual over bins of :data:`BIN` pixels.
        count: ``(H, W)`` number of usable pixels in them.
        scale: bins and ridge.
        amplifiers: columns of each amplifier, in pixels.

    Returns:
        The votes for both kinds of lines.
    """
    if scale.binning != BIN:
        total, count = binned(total, count, scale.binning // BIN)
    area = scale.binning**2
    used = (count > 0.5 * area).to(total.dtype)
    value = total / count.clamp_min(0.25 * area).sqrt() * used
    # Columns, and the rows of each amplifier, are not trails.
    value = _levelled(value, used, 0)
    spans = [(a // scale.binning, b // scale.binning) for a, b in amplifiers]
    value = torch.cat([_levelled(value[:, a:b], used[:, a:b], 1) for a, b in spans], 1)
    used = used[:, : value.shape[1]]
    kernel = _ridge(scale, value)
    margin = kernel.numel() // 2
    votes = []
    for image, mask in ((value, used), (value.T, used.T)):
        excess = (
            F.conv1d(image[:, None], kernel[None, None], padding=margin)[:, 0] * mask
        )
        noise = MAD_TO_SIGMA * excess[::3, ::3].abs().median()
        votes.append(bounded(excess / noise.clamp_min(1.0), _VOTE) * mask)
    return Votes(votes[0], votes[1].T)


def _levelled(value: Tensor, used: Tensor, dim: int) -> Tensor:
    total = (bounded(value, 3.0) * used).sum(dim, keepdim=True)
    return value - total / used.sum(dim, keepdim=True).clamp_min(1) * used


def _ridge(scale: Scale, like: Tensor) -> Tensor:
    """Profile across a line: the mean of the ridge minus that of its sides, for unit noise."""
    side, middle = scale.side, scale.side + _GAP
    kernel = like.new_full((2 * middle + scale.core,), -1 / (2 * side))
    kernel[side : side + 2 * _GAP + scale.core] = 0
    core = like.new_ones(scale.core)
    core[0] = core[-1] = scale.taper
    kernel[middle : middle + scale.core] = core / core.sum()
    return kernel / kernel.pow(2).sum().sqrt()


# ------------------------------------------------------------------ proposals
def propose(votes: Votes, scale: Scale) -> list[Candidate]:
    """The best lines of one scale, each tested over its whole chord.

    Args:
        votes: from :func:`ridge_votes` for the same scale.
        scale: bins and tiles.

    Returns:
        At most eight, the best first, one per infinite line. Rows and columns of the
        detector are left out.
    """
    lines = list(_peaks(votes, scale))
    if not lines:
        return []
    verdicts = judge(torch.tensor(lines, device=votes.steep.device), votes).tolist()
    size = scale.binning
    found = []
    for line, (whole, strip, steady, move) in zip(lines, verdicts, strict=True):
        xa, ya, xb, yb = line
        dx, dy = move * (xb - xa), move * (yb - ya)
        start = enlarged((xa + dx, ya + dy), size)
        end = enlarged((xb + dx, yb + dy), size)
        found.append(Candidate(start, end, whole, strip, steady, scale))
    found.sort(key=lambda c: (c.chord < 5 or c.steady < 0.35, -c.rank))
    shape = (votes.steep.shape[0] * size, votes.steep.shape[1] * size)
    kept: list[Candidate] = []
    ends: list[tuple[Point, Point]] = []
    for candidate in found:
        if len(kept) >= _PER_SCALE:
            break
        if aligned(candidate.start, candidate.end):
            continue
        whole = chord(candidate.start, candidate.end, shape)
        if whole is None or any(_apart(whole, o) < 14 * size for o in ends):
            continue
        kept.append(candidate)
        ends.append(whole)
    return kept


def _apart(one: tuple[Point, Point], other: tuple[Point, Point]) -> float:
    """Sum of the distances between the ends of two chords, in the better order."""
    (a, b), (c, d) = one, other
    return min(math.dist(a, c) + math.dist(b, d), math.dist(a, d) + math.dist(b, c))


def _peaks(votes: Votes, scale: Scale) -> Iterator[tuple[float, float, float, float]]:
    """Ends ``(x, y, x, y)`` in bins of the strips whose sums stand out."""
    side = scale.tile
    rows, columns = votes.steep.shape

    def starts(size: int) -> list[int]:
        last = max(size - side, 0)
        return sorted(
            {min(o, last) for o in range(0, max(size - side // 4, 1), side * 5 // 8)}
        )

    places = [(y, x) for y in starts(rows) for x in starts(columns)]
    room = (0, max(side - columns, 0), 0, max(side - rows, 0))
    steep, shallow = (F.pad(v, room) if any(room) else v for v in votes)
    # Four images per tile, one for each quarter of the directions.
    images = []
    for y, x in places:
        one = steep[y : y + side, x : x + side]
        two = shallow[y : y + side, x : x + side].T
        images += [one, one.flip(1), two, two.flip(1)]
    stack = torch.stack(images)
    lengths = _inverse_root_lengths(side, scale.first, stack.device, stack.dtype)
    levels = radon_levels(stack, scale.first)
    for (height, sums), inverse in zip(levels, lengths, strict=True):
        score = sums * inverse
        batch, strips, shifts, offsets = score.shape
        across = offsets // _BLOCK
        grid = score.view(batch * strips, shifts // _BLOCK, _BLOCK, offsets).amax(2)
        grid = grid[..., : across * _BLOCK].unflatten(2, (across, _BLOCK)).amax(3)
        best, block = grid.flatten(1).topk(_PER_STRIP, 1)
        chosen = torch.nonzero(best > _PROPOSED)
        strip, block = chosen[:, 0], block[chosen[:, 0], chosen[:, 1]]
        # The place of the maximum within its block.
        near = torch.arange(_BLOCK, device=score.device)
        shift, offset = block // across * _BLOCK, block % across * _BLOCK
        inside = score.view(batch * strips, shifts, offsets)[
            strip[:, None, None],
            shift[:, None, None] + near[:, None],
            offset[:, None, None] + near,
        ]
        place = inside.flatten(1).argmax(1)
        shift, offset = shift + place // _BLOCK, offset + place % _BLOCK - height
        # One read for all of them, because a GPU stops at each.
        for s, d, c in torch.stack((strip, shift, offset), 1).tolist():
            image, number = divmod(s, strips)
            y, x = places[image // 4]
            ya, yb, xa, xb = number * height, (number + 1) * height - 1, c, c + d
            if image % 2:
                xa, xb = side - 1 - xa, side - 1 - xb
            if image % 4 < 2:
                yield xa + x, ya + y, xb + x, yb + y
            else:
                yield ya + x, xa + y, yb + x, xb + y


@lru_cache(maxsize=16)
def _inverse_root_lengths(
    side: int, first: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, ...]:
    """One over the root of the number of bins that each line crosses. Zero where that is
    less than 60% of the shortest strip."""
    ones = torch.ones(1, side, side, device=device, dtype=dtype)
    counts = [sums[0, :1] for _, sums in radon_levels(ones, first)]
    short = 0.6 * 2**first
    return tuple(torch.where(n >= short, n.clamp_min(1).rsqrt(), 0.0) for n in counts)


# ------------------------------------------------------------------ test of the chord
def judge(lines: Tensor, votes: Votes) -> Tensor:
    """Robust signal-to-noise ratio of lines over their whole chord, and how even they are.

    Args:
        lines: ``(N, 4)`` ends ``(x, y, x, y)`` in bins. They set the direction and the
            strip; the chord goes on to the borders of the detector.
        votes: from :func:`ridge_votes`.

    Returns:
        ``(N, 4)``: the ratio over the chord, that over the strip, the median of the parts
        over their 85th percentile, once their own noise is taken out, and how far the strip
        moved along the line, as a share of the way from its first end to its second.
    """
    dx, dy = lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]
    steep = dy.abs() >= dx.abs()
    result = torch.zeros(len(lines), 4, device=lines.device)
    for kind, image in ((True, votes.steep), (False, votes.shallow.T)):
        chosen = torch.nonzero(steep == kind)[:, 0]
        if len(chosen):
            # Along the line ("major") and across it ("minor").
            order = (1, 0, 3, 2) if kind else (0, 1, 2, 3)
            ends = [lines[chosen, k] for k in order]
            result[chosen] = _judge(ends, image).to(result.dtype)
    return result


def _judge(ends: list[Tensor], image: Tensor) -> Tensor:
    major0, minor0, major1, minor1 = ends
    length, width = image.shape
    slope = (minor1 - minor0) / (major1 - major0)
    row = torch.arange(length, device=image.device)
    column = (minor0[:, None] + slope[:, None] * (row - major0[:, None])).round().long()
    inside = (column >= 0) & (column < width)
    first = torch.where(inside, row, length).amin(1)
    last = torch.where(inside, row, -1).amax(1)
    size = (last - first + 1).clamp_min(1)
    part = (row - first[:, None]) * _PARTS // size[:, None].clamp_min(_PARTS * 2)
    part = part.clamp(0, _PARTS - 1)
    vote = image[row.expand_as(column), column.clamp(0, width - 1)] * inside

    def gathered(x: Tensor) -> Tensor:
        x = x.to(image.dtype)
        return x.new_zeros(len(slope), _PARTS).scatter_add_(1, part, x)

    count = gathered(inside)
    score = gathered(vote) / count.clamp_min(1).sqrt()
    full = count > 1

    def median(parts: Tensor) -> Tensor:
        return torch.where(parts, score, torch.nan).nanmedian(1).values

    def ratio(parts: Tensor) -> Tensor:
        return median(parts) * parts.sum(1).clamp_min(1).sqrt() / MEDIAN

    low, high = torch.minimum(major0, major1), torch.maximum(major0, major1)

    def over(move: Tensor) -> Tensor:
        """The ratio over the strip after a move by so many rows."""
        near, far = (low + move)[:, None] - 1, (high + move)[:, None] + 1
        covered = gathered(inside & (row >= near) & (row <= far))
        return torch.nan_to_num(ratio(full & (covered >= 0.6 * count.clamp_min(1))))

    moved = torch.zeros_like(slope)
    strip = over(moved)
    least = (_BETTER * strip).clamp_min(_PROPOSED)  # none slides on noise
    for share in _SLIDES:
        # No strip slides over the end of the chord, where it would be a shorter one.
        move = (share * (high - low)).minimum(last - high).maximum(first - low)
        other = over(move)
        better = other > torch.maximum(least, strip)
        strip = torch.where(better, other, strip)
        moved = torch.where(better, move, moved)
    middle = median(full)
    high_end = torch.where(full, score, torch.nan).nanquantile(0.85, 1) - 1.04
    steady = middle / torch.maximum(high_end, middle.clamp_min(0.5))
    verdict = (ratio(full), strip, steady, moved / (major1 - major0))
    return torch.nan_to_num(torch.stack(verdict, 1))


def chance_level(votes: Votes) -> float:
    """How much wider than on pure noise the ratio of :func:`judge` scatters here.

    It is measured on random chords. Crowded fields and an uneven sky raise it, and every
    threshold with it, so that they hide faint trails rather than make false ones.

    Args:
        votes: from :func:`ridge_votes`.

    Returns:
        One or more.
    """
    rows, columns = votes.steep.shape
    draw = torch.rand(4 * _CHORDS, 3, generator=torch.Generator().manual_seed(1))
    angle, x, y = draw[:, 0] * math.pi, draw[:, 1] * columns, draw[:, 2] * rows
    lines = []
    for a, b, c in zip(angle.tolist(), x.tolist(), y.tolist(), strict=True):
        line = chord((b, c), (b + math.cos(a), c + math.sin(a)), (rows, columns))
        if line is None or math.dist(*line) <= 0.5 * min(rows, columns):
            continue
        (x0, y0), (x1, y1) = line
        if min(abs(x0 - x1), abs(y0 - y1)) > 12:
            lines.append((x0, y0, x1, y1))
        if len(lines) == _CHORDS:
            break
    if len(lines) < _CHORDS // 3:
        return 1.0
    where = torch.tensor(lines, device=votes.steep.device, dtype=torch.float32)
    ranked = judge(where, votes)[:, 0].sort().values
    low, high = (ranked[int(q * len(lines))] for q in (0.1587, 0.8413))
    return max(1.0, float(high - low) / 2 / _NOISE)
