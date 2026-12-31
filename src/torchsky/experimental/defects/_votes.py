"""Where a straight trail may be: votes along every line, then a test of the whole chord.

Every pixel casts a bounded vote for a bright ridge through it, so no star outvotes a
trail. The sum of the votes along every line proposes candidates. Each one is then judged
on 36 parts of the chord that its line cuts from the detector, by their median: at least
half of the chord must carry the light. A row of stars, a galaxy or a halo does not.

Several images are searched at once. Their votes stay on the device of the images, and are
read there for many lines in one step. The lines themselves are on the CPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ...device import _to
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
        least: rows of bins that a line must cross on the detector, where it cuts off a
            corner. A fit needs 128 rows of pixels.
        fwhm: width that a fit starts from, in pixels.
        core: bins of the ridge.
        side: bins of the level on either side of it.
        taper: weight of the outer bins of the ridge.
        reach: distance from the line that a fit reads, in pixels.
    """

    binning: int
    tile: int
    first: int
    least: int
    fwhm: float
    core: int
    side: int
    taper: float
    reach: int


#: Pixels per bin of the finest scale. The others are made from it.
BIN = 4
#: Trails up to about 12 pixels wide, up to about 40, and wider ones.
SCALES = (
    Scale(BIN, 512, 7, 32, 6.0, core=3, side=6, taper=0.45, reach=40),
    Scale(16, 128, 5, 20, 28.0, core=3, side=4, taper=1.0, reach=100),
    Scale(16, 128, 5, 20, 110.0, core=9, side=8, taper=1.0, reach=240),
)

# Bins between the ridge and the level beside it.
_GAP = 1
# Largest vote of a bin, in units of its noise.
_VOTE = 3.0
# A line needs this sum to be a proposal, in units of the noise of a sum. Many false ones
# pass, and the test of the chord removes them.
_PROPOSED = 6.0
# Proposals: the best of every block of this many offsets and shifts, so many per strip,
# and so many per scale after the test, whose chords lie so many bins apart. Those with this
# ratio over the whole chord, and light that is so even, go first.
_BLOCK, _PER_STRIP, _PER_SCALE, _APART = 16, 6, 8, 14
_WHOLE, _EVEN = 5.0, 0.35
# Values of the tiles that are summed at once: on a CPU so few that they stay in its cache.
_SUMMED, _SUMMED_CPU = 1 << 25, 1 << 18
# A line that moves by less than this many pixels across, or by less than this share of its
# length, cannot be told from a row or a column.
_ALIGNED, _DRIFT = 6.0, 0.0025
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
# Votes that are read at once.
_READ = 1 << 24
# A source is a square of so many bins on a side whose sum stands so many times its noise above
# the sky. The bins that touch it go with it.
_SQUARE, _SOURCE = 2, 5.0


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
    return min(dx, dy) < max(_ALIGNED, _DRIFT * max(dx, dy), fwhm)


# ------------------------------------------------------------------ votes
def binned(votes: Tensor, weight: Tensor, factor: int) -> tuple[Tensor, Tensor]:
    """Sums of the votes and of their weights over bins of ``factor`` by ``factor``, for
    ``(I, H, W)`` images."""
    total, count = (F.avg_pool2d(q, factor) * factor**2 for q in (votes, weight))
    return total, count


def sources(votes: Tensor, weight: Tensor) -> Tensor:
    """The pixels with the light of a star or a galaxy, and those next to them.

    Args:
        votes: ``(H, W)`` bounded residual, zero where the weight is.
        weight: ``(H, W)`` one for a value to use, zero otherwise.

    Returns:
        ``(H, W)`` Boolean.
    """
    more = _SQUARE - 1
    light, number = (
        F.avg_pool2d(F.pad(q, (more,) * 4), _SQUARE, 1) * _SQUARE**2
        for q in binned(votes[None], weight[None], BIN)
    )
    bright = light > _SOURCE * number.clamp_min(1).sqrt()
    # All bins of such squares, and those that touch them.
    (bins,) = F.max_pool2d(bright.to(votes.dtype), _SQUARE + 2, 1, 1) > 0
    rows, columns = (BIN * size for size in bins.shape)
    found = torch.zeros_like(weight, dtype=torch.bool)
    whole = bins[:, None, :, None].expand(-1, BIN, -1, BIN)
    found[:rows, :columns] = whole.reshape(rows, columns)
    return found


class Ridges:
    """Votes for a bright ridge through every bin of ``I`` images, at several scales.

    A vote says how far a bin stands above its two sides, bounded, in units of its noise.
    There are two maps for each image and scale: one for lines nearer to the columns, where
    the ridge is taken across the rows, and one for those nearer to the rows.

    Args:
        total: ``(I, H, W)`` sums of the bounded residual over bins of :data:`BIN` pixels.
        count: ``(I, H, W)`` number of usable pixels in them.
        amplifiers: columns of each amplifier, in pixels.
        scales: bins and ridges.
    """

    def __init__(
        self,
        total: Tensor,
        count: Tensor,
        amplifiers: Amplifiers,
        scales: Sequence[Scale] = SCALES,
    ) -> None:
        self.images = len(total)
        # Scales with the same bins and tiles share their searches: ``(2, S * I, H, W)``.
        self.maps: list[tuple[list[Scale], Tensor]] = []
        for size in dict.fromkeys(scale.binning for scale in scales):
            same = [scale for scale in scales if scale.binning == size]
            value, used = _on_bins(total, count, size, amplifiers)
            votes = torch.stack([_votes(value, used, scale) for scale in same], 1)
            self.maps.append((same, votes.flatten(1, 2)))

    def propose(self, long: Sequence[bool] | None = None) -> list[list[Candidate]]:
        """The best lines of each image, each tested over its whole chord: at most eight per
        scale, the best first, one per infinite line. Rows and columns of the detector are
        left out.

        Args:
            long: for each image whether only the longest strips are asked for. That is
                quicker, and enough for a line with light along the whole chord.
        """
        only = torch.tensor(long or [False] * self.images)
        found: list[list[Candidate]] = [[] for _ in range(self.images)]
        for scales, votes in self.maps:
            size, side, first = scales[0].binning, scales[0].tile, scales[0].first
            least = scales[0].least
            # A line that crosses the image has 60% of its shorter side on such a strip.
            across = min(side, int(1.5 * min(votes.shape[2:]))).bit_length() - 1
            peaks = []
            for longest in only.unique().tolist():
                own = (only.repeat(len(scales)) == longest).nonzero()[:, 0]
                some = votes if len(own) == votes.shape[1] else votes[:, own.tolist()]
                if longest:
                    layers, lines = _peaks(some, side, max(first, across))
                else:
                    layers, lines = _peaks(some, side, first, least)
                peaks.append((own[layers], lines))
            layers, lines = map(torch.cat, zip(*peaks, strict=True))
            verdict = _judged(votes, layers, lines)
            whole, strip, steady, move = verdict.T
            rank = torch.maximum(whole, 0.7 * strip)
            rank += 1e6 * ((whole >= _WHOLE) & (steady >= _EVEN))
            order = rank.argsort(descending=True, stable=True)
            step = move[:, None] * (lines[:, 2:] - lines[:, :2])
            ends = (lines + step.repeat(1, 2) + 0.5)[order] * size - 0.5
            shape = (votes.shape[2] * size, votes.shape[3] * size)
            kept = _different(ends, layers[order], votes.shape[1], shape, _APART * size)
            places, table = ends.tolist(), verdict[order, :3].tolist()
            for layer, some in enumerate(kept):
                scale, image = divmod(layer, self.images)
                for n in some:
                    (xa, ya, xb, yb), (a, b, c) = places[n], table[n]
                    found[image].append(
                        Candidate((xa, ya), (xb, yb), a, b, c, scales[scale])
                    )
        return found

    def judge(
        self, places: Sequence[tuple[int, Scale]], lines: Sequence[tuple[Point, Point]]
    ) -> list[tuple[float, float]]:
        """For lines whose ends are in pixels: the signal-to-noise ratio over the whole
        chord, and how even the light is along it.

        Args:
            places: image and scale of each line.
            lines: their ends.
        """
        verdicts = [(0.0, 0.0)] * len(lines)
        for votes, size, own, layers in self._by_map(places):
            ends = torch.tensor([(*lines[n][0], *lines[n][1]) for n in own])
            verdict = _judged(votes, layers, (ends + 0.5) / size - 0.5).tolist()
            for n, (whole, _, steady, _) in zip(own, verdict, strict=True):
                verdicts[n] = whole, steady
        return verdicts

    def chance_level(self, places: Sequence[tuple[int, Scale]]) -> list[float]:
        """How much wider than on pure noise the ratio over a whole chord scatters.

        It is measured on random chords. Crowded fields and an uneven sky raise it, and every
        threshold with it, so that they hide faint trails rather than make false ones.

        Args:
            places: image and scale of each map to measure.

        Returns:
            One or more for each of them.
        """
        levels = [1.0] * len(places)
        for votes, _, own, layers in self._by_map(places):
            chords = _random_chords(votes.shape[2], votes.shape[3])
            count = len(chords)
            if count < _CHORDS // 3:
                continue
            layers = layers.repeat_interleave(count)
            ratio = _judged(votes, layers, chords.repeat(len(own), 1))[:, 0]
            ranked = ratio.view(len(own), count).sort(1).values
            low, high = (ranked[:, int(q * count)] for q in (0.1587, 0.8413))
            wider = ((high - low) / 2 / _NOISE).clamp_min(1.0).tolist()
            for n, level in zip(own, wider, strict=True):
                levels[n] = level
        return levels

    def _by_map(
        self, places: Sequence[tuple[int, Scale]]
    ) -> Iterator[tuple[Tensor, int, list[int], Tensor]]:
        """The places on each of the maps: the votes, the size of their bins, which of the
        places these are, and the layer of each."""
        for scales, votes in self.maps:
            own = [n for n, (_, scale) in enumerate(places) if scale in scales]
            if own:
                layers = [
                    scales.index(scale) * self.images + image
                    for image, scale in (places[n] for n in own)
                ]
                yield votes, scales[0].binning, own, torch.tensor(layers)


def _on_bins(
    total: Tensor, count: Tensor, size: int, amplifiers: Amplifiers
) -> tuple[Tensor, Tensor]:
    """Values with unit noise on bins of ``size`` pixels, and one where a bin is used.
    Columns, and the rows of each amplifier, are not trails: their means are taken off."""
    if size != BIN:
        total, count = binned(total, count, size // BIN)
    used = (count > 0.5 * size**2).to(total.dtype)
    value = total / count.clamp_min(0.25 * size**2).sqrt() * used
    value = _levelled(value, used, 1)
    spans = [slice(a // size, b // size) for a, b in amplifiers]
    value = torch.cat([_levelled(value[..., s], used[..., s], 2) for s in spans], 2)
    return value, used[..., : value.shape[2]]


def _levelled(value: Tensor, used: Tensor, dim: int) -> Tensor:
    total = (bounded(value, 3.0) * used).sum(dim, keepdim=True)
    return value - total / used.sum(dim, keepdim=True).clamp_min(1) * used


def _votes(value: Tensor, used: Tensor, scale: Scale) -> Tensor:
    """Both kinds of votes at one scale, ``(2, I, H, W)``."""
    kernel = _ridge(scale, value.device, value.dtype)
    votes = []
    for image, mask in ((value, used), (value.mT, used.mT)):
        rows = image.reshape(-1, 1, image.shape[2])
        excess = F.conv1d(rows, kernel, padding=kernel.shape[2] // 2)
        excess = excess.view(image.shape) * mask
        noise = excess[:, ::3, ::3].abs().flatten(1).median(1).values
        noise = (MAD_TO_SIGMA * noise).clamp_min(1.0)[:, None, None]
        votes.append(bounded(excess / noise, _VOTE) * mask)
    return torch.stack((votes[0], votes[1].mT))


@lru_cache(maxsize=16)
def _ridge(scale: Scale, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Profile across a line, ``(1, 1, K)``: the mean of the ridge minus that of its sides,
    for unit noise."""
    side, middle = scale.side, scale.side + _GAP
    kernel = torch.full((2 * middle + scale.core,), -1 / (2 * side))
    kernel[side : side + 2 * _GAP + scale.core] = 0
    core = torch.ones(scale.core)
    core[0] = core[-1] = scale.taper
    kernel[middle : middle + scale.core] = core / core.sum()
    kernel = kernel / kernel.pow(2).sum().sqrt()
    return _to(kernel[None, None], device, dtype)


# ------------------------------------------------------------------ proposals
def _peaks(
    votes: Tensor, side: int, first: int, least: int | None = None
) -> tuple[Tensor, Tensor]:
    """The strips whose sums stand out.

    Args:
        votes: ``(2, L, H, W)`` maps, see :class:`Ridges`.
        side: rows and columns of the tiles.
        first: the shortest strips have ``2**first`` rows.
        least: rows that a line must cross on the detector, or ``None`` for 60% of the
            shortest strip.

    Returns:
        ``(N,)`` the layer that each strip is on, and ``(N, 4)`` its ends ``(x, y, x, y)``
        in bins, on the CPU.
    """
    _, layers, rows, columns = votes.shape

    def starts(size: int) -> list[int]:
        last = max(size - side, 0)
        return sorted(
            {min(o, last) for o in range(0, max(size - side // 4, 1), side * 5 // 8)}
        )

    places = torch.tensor([(x, y) for y in starts(rows) for x in starts(columns)])
    count = len(places)
    room = (0, max(side - columns, 0), 0, max(side - rows, 0))
    votes = F.pad(votes, room) if any(room) else votes
    steep, shallow = torch.stack(
        [votes[..., y : y + side, x : x + side] for x, y in places.tolist()], 2
    )
    # Four views of each tile, one for each quarter of the directions.
    shallow = shallow.mT
    views = torch.stack((steep, steep.flip(3), shallow, shallow.flip(3)), 2)
    least = math.ceil(0.6 * 2**first) if least is None else least
    view, ends = _best_strips(views.flatten(0, 2), first, least)
    flipped, turned = view[:, None] % 2 > 0, view[:, None] % 4 > 1
    ends[:, ::2] = torch.where(flipped, side - 1 - ends[:, ::2], ends[:, ::2])
    ends = torch.where(turned, ends[:, [1, 0, 3, 2]], ends)
    ends += places[view // 4 % count].repeat(1, 2)
    return view // (4 * count), ends


def _best_strips(views: Tensor, first: int, least: int) -> tuple[Tensor, Tensor]:
    """The lines with the largest sums through every strip of ``(B, N, N)`` views, on the
    CPU: ``(M,)`` the view of each, and ``(M, 4)`` its ends."""
    side, device = views.shape[2], views.device
    near = torch.arange(_BLOCK**2, device=device)
    lengths = _inverse_root_lengths(side, first, least, device, views.dtype)
    tables: dict[int, list[Tensor]] = {}
    most = _SUMMED_CPU if device.type == "cpu" else _SUMMED
    for some in views.split(max(most // side**2, 1)):
        levels = radon_levels(some, first)
        for (height, sums), inverse in zip(levels, lengths, strict=True):
            score = (sums * inverse).flatten(0, 1)
            strips, shifts, offsets = score.shape
            across = offsets // _BLOCK
            grid = score.view(strips, shifts // _BLOCK, _BLOCK, offsets).amax(2)
            grid = grid[..., : across * _BLOCK].unflatten(2, (across, _BLOCK)).amax(3)
            best, block = grid.flatten(1).topk(_PER_STRIP, 1)
            # The place of the maximum within its block.
            corner = (block // across * offsets + block % across) * _BLOCK
            inside = corner[..., None] + near // _BLOCK * offsets + near % _BLOCK
            inside = score.flatten(1).gather(1, inside.flatten(1)).view(inside.shape)
            place = inside.argmax(2)
            place = corner + place // _BLOCK * offsets + place % _BLOCK
            table = torch.stack((best, place // offsets, place % offsets - height), 2)
            tables.setdefault(height, []).append(table)
    # One read for all of them, because a GPU stops at each.
    joined = [torch.cat(some) for some in tables.values()]
    table = torch.cat(joined).cpu().split([len(q) for q in joined])
    found = []
    for height, table in zip(tables, table, strict=True):
        strip, rank = torch.nonzero(table[..., 0] > _PROPOSED, as_tuple=True)
        _, shift, offset = table[strip, rank].double().T
        top = strip % (side // height) * height
        ends = (offset, top, offset + shift, top + height - 1)
        found.append((strip // (side // height), torch.stack(ends, 1)))
    view, lines = zip(*found, strict=True)
    return torch.cat(view), torch.cat(lines)


@lru_cache(maxsize=16)
def _inverse_root_lengths(
    side: int, first: int, least: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, ...]:
    """One over the root of the number of bins that each line crosses. Zero where these are
    less than ``least``."""
    ones = torch.ones(1, side, side, device=device, dtype=dtype)
    counts = [sums[0, :1] for _, sums in radon_levels(ones, first)]
    return tuple(torch.where(n >= least, n.clamp_min(1).rsqrt(), 0.0) for n in counts)


def _different(
    ends: Tensor, layers: Tensor, count: int, shape: tuple[int, int], least: float
) -> list[list[int]]:
    """The first lines of each layer, at most eight, whose chords lie apart. Rows and columns
    of the detector are left out.

    Args:
        ends: ``(N, 4)`` ends ``(x, y, x, y)`` of the lines in pixels, the best line first.
        layers: ``(N,)`` the layer of each.
        count: number of layers.
        shape: rows and columns of the detector.
        least: distance between the ends of two chords, summed over both.

    Returns:
        For each layer the numbers of its lines.
    """
    start, way = ends[:, :2], ends[:, 2:] - ends[:, :2]
    across, along = way.abs().aminmax(dim=1)
    left = across >= (_DRIFT * along).clamp_min(_ALIGNED)
    # The part of each line that lies on the detector, see :func:`chord`.
    furthest = ends.new_tensor([shape[1] - 1, shape[0] - 1])
    cuts = torch.stack((-start / way, (furthest - start) / way))
    low, high = cuts.amin(0).amax(1), cuts.amax(0).amin(1)
    left &= low < high
    chords = torch.stack((start + low[:, None] * way, start + high[:, None] * way), 1)
    number, none = torch.arange(len(ends)), len(ends)
    kept: list[list[int]] = [[] for _ in range(count)]
    for _ in range(_PER_SCALE):
        if not bool(left.any()):
            break
        best = torch.full((count,), none)
        best.scatter_reduce_(0, layers[left], number[left], "amin")
        for some, n in zip(kept, best.tolist(), strict=True):
            if n < none:
                some.append(n)
        other = chords[best.clamp_max(none - 1)[layers]]
        same, turned = ((chords - o).norm(dim=2).sum(1) for o in (other, other.flip(1)))
        left &= torch.minimum(same, turned) >= least
    return kept


# ------------------------------------------------------------------ test of the chord
def _judged(votes: Tensor, layers: Tensor, lines: Tensor) -> Tensor:
    """Robust signal-to-noise ratio of lines over their whole chord, and how even they are.

    Args:
        votes: ``(2, L, H, W)`` maps, see :class:`Ridges`.
        layers: ``(N,)`` which of the ``L`` layers each line is on, on the CPU.
        lines: ``(N, 4)`` ends ``(x, y, x, y)`` in bins, on the CPU. They set the direction
            and the strip; the chord goes on to the borders of the detector.

    Returns:
        ``(N, 4)`` on the CPU: the ratio over the chord, that over the strip, the median of
        the parts over their 85th percentile, once their own noise is taken out, and how far
        the strip moved along the line, as a share of the way from its first end to its
        second.
    """
    if not len(lines):
        return torch.zeros(0, 4, dtype=torch.float64)
    _, many, rows, columns = votes.shape
    x0, y0, x1, y1 = lines.double().T
    steep = (y1 - y0).abs() >= (x1 - x0).abs()
    # Along the line ("major") and across it ("minor").
    major0, minor0 = torch.where(steep, y0, x0), torch.where(steep, x0, y0)
    major1, minor1 = torch.where(steep, y1, x1), torch.where(steep, x1, y1)
    slope = (minor1 - minor0) / (major1 - major0)
    origin = minor0 - slope * major0
    length, width = torch.where(steep, rows, columns), torch.where(steep, columns, rows)
    # The first row, or column, of the chord and the last one.
    cuts = torch.stack(((-0.5 - origin) / slope, (width - 0.5 - origin) / slope))
    first = cuts.amin(0).ceil().clamp_min(0).minimum(length)
    last = cuts.amax(0).floor().minimum(length - 1)
    size = (last - first + 1).clamp_min(0)
    # No strip slides over the end of the chord, where it would be a shorter one.
    low, high = torch.minimum(major0, major1), torch.maximum(major0, major1)
    moves = torch.tensor(_SLIDES)[:, None] * (high - low)
    moves = moves.minimum(last - high).maximum(first - low)
    moves = F.pad(moves, (0, 0, 1, 0))  # the first one stays where it is
    near, far = (low + moves - 1 - first).ceil(), (high + moves + 1 - first).floor()
    # Where the votes for the first place on each chord are, and the steps along and across.
    along, across = torch.where(steep, columns, 1), torch.where(steep, 1, columns)
    start = (layers + many * ~steep) * (rows * columns) + first.long() * along
    whole = torch.stack((start, along, across, size.long()), 1)
    real = torch.stack((origin + slope * first, slope, *near, *far), 1).float()
    # Chords of about the same length are read together.
    order, longest = size.argsort(), max(int(size.max()), 1)
    tables = [
        _statistics(votes, whole[some], real[some], max(int(size[some[-1]]), 1))
        for some in order.split(max(_READ // longest, 1))
    ]
    verdict = torch.empty(len(lines), 4, dtype=torch.float64)
    verdict[order] = torch.cat(tables).cpu().double()
    slid = moves.gather(0, verdict[None, :, 3].long())[0]
    verdict[:, 3] = slid / (major1 - major0)
    return verdict


def _statistics(votes: Tensor, whole: Tensor, real: Tensor, longest: int) -> Tensor:
    """What :func:`_judged` tells of some chords, but with the number of the slide."""
    whole, real = whole.to(votes.device), real.to(votes.device)
    start, along, across, size = whole.T[..., None]
    origin, slope, *ends = real.T[..., None]
    near, far = torch.stack(ends).chunk(2)
    step = torch.arange(longest, device=votes.device)
    place = (origin + slope * step).round().long() * across + along * step + start
    # Beyond the end of a chord any vote will do, because it does not count.
    vote = votes.reshape(-1)[place.clamp_(0, votes.numel() - 1)]
    edges = torch.arange(_PARTS + 1, device=votes.device) * size.clamp_min(2 * _PARTS)
    edges = ((edges + _PARTS - 1) // _PARTS).minimum(size)
    begin, end = edges[:, :-1], edges[:, 1:]
    # In double precision, where there is one, these sums are exact. So two lines through the
    # same bins get the same number, whatever lies before them.
    wide = torch.float32 if votes.device.type == "mps" else torch.float64
    total = vote.cumsum(1, dtype=wide).gather(1, (end - 1).clamp_min(0))
    total = (total - F.pad(total[:, :-1], (1, 0))).to(vote.dtype)
    count = end - begin
    score, full = total / count.clamp_min(1).sqrt(), count > 1
    # The parts of the whole chord, and those on the strip after each slide.
    covered = far.minimum(end - 1) - near.maximum(begin) + 1
    parts = torch.cat((full[None], full & (covered >= 0.6 * count)))
    middle = torch.where(parts, score, torch.nan).nanmedian(2).values
    ratio = middle * parts.sum(2).clamp_min(1).sqrt() / MEDIAN
    ratio = torch.nan_to_num(ratio)
    # None slides on noise.
    best, which = ratio[2:].max(0)
    better = best > (_BETTER * ratio[1]).clamp_min(_PROPOSED)
    strip, which = (
        torch.where(better, best, ratio[1]),
        torch.where(better, which + 1, 0),
    )
    high = torch.where(full, score, torch.nan).nanquantile(0.85, 1) - 1.04
    steady = middle[0] / torch.maximum(high, middle[0].clamp_min(0.5))
    return torch.stack((ratio[0], strip, torch.nan_to_num(steady), which), 1)


@lru_cache(maxsize=16)
def _random_chords(rows: int, columns: int) -> Tensor:
    """Lines through random places in random directions: ``(M, 4)`` ends of their chords, if
    these are not too short and not along the rows or the columns."""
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
    return torch.tensor(lines).view(-1, 4)
