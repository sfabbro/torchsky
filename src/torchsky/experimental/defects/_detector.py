"""What a detector does wrong, by rules that hold without training.

A full well, a column and a row have a shape that no light from the sky has, so each rule
asks for that shape. The residual is the data minus the sky in units of the noise of the
sky; ``weight`` is one for a value to use and zero otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._background import Amplifiers

#: Full width at half maximum of a Gaussian of standard deviation one.
FWHM = math.sqrt(8 * math.log(2))

# A column offset above this many units of the noise is flagged. Below it the values are
# still good once the offset is taken into account, so it is only written down. Where many
# columns are off, as on a bright sky with a flat that is not exact, none is worse than the
# others up to so many times the scatter of all.
FLAGGED, _PATTERN = 0.4, 4.0

# Bleeds: a pixel this far above the sky, beside a full well, belongs to its bleed.
_BLEED = 8.0

# The light beside the full wells of a star that a mask leaves out is brighter than this, in
# units of the noise.
_HIDDEN = 20.0

# A pixel this far below those around it has lost its light: no source is darker than the
# sky, and no noise reaches so far. The pixels around it are taken in eight directions at
# these distances, so that a dead block of up to 30 pixels is compared with what lies
# outside it.
_DEAD, _AROUND = 8.0, (8, 16, 32)

# Columns are judged on segments of so many rows, or fewer if an image would have less than
# _SEGMENTS of them, against the median of the columns two to six away. One segment moves
# the score by at most _VOTE, so no star or trail makes a bad column: it takes about seven
# segments in a row that all say the same. No light is sharper than the stars, so a segment
# that is moves the score by up to _SURE, and three of them are enough.
_ROWS, _SEGMENTS, _BESIDE, _VOTE, _SURE = 64, 16, 6, 2.0, 5.0
_COLUMN_SCORE = 14.0
# Such a run ends where the light ends, if this makes the scores so many times as likely (a
# natural logarithm).
_CUT = 5.0

# Rows: each amplifier is cut into eight parts, whose levels are taken against a running
# median over 129 rows. All but one of the parts must stand off, so a slanted trail or a
# star is not a bad row.
_PARTS, _RUNNING = 8, 129
# Values beyond this many units of the noise do not count for the level of a part.
_QUIET = 1.5
# Frequencies averaged for the gain of the filter that keeps what two halves share.
_BAND = 65
# Offsets of a smaller scatter than this, in units of the noise, are not worth a model.
_WORTH = 0.01

# Peaks between these heights, in units of the noise, tell the width of the stars. So many
# of them are enough.
_FAINTEST, _BRIGHTEST, _PEAKS = 20.0, 400.0, 4000
# The widths of a star along the rows and along the columns differ by less than this factor,
# as a logarithm, and the noise leaves its width uncertain by less than this share.
_ROUND, _CERTAIN = 0.35, 0.25
# One and a half widths from its peak a star has less than this share of the light of the
# peak, in the median of four directions. With wings as wide as they get it has 0.05. Beside
# the peak of a galaxy or of a nebula the light goes on.
_ENDS = 0.12
# How much the widths of the stars of one detector differ, and the widest that is looked for.
_SPREAD, _WIDEST = 0.1, 18.0
# The stars are the first group of peaks, from narrow to wide, that holds as many as this,
# stands so many times above the gap before it, and is at least half as large as the largest
# one. Hits have no gap before them: on 115 dark images, which hold nothing else, no group
# passes, and none does with limits of 1.0 and 1.2.
_GROUP, _GAP = 2.0, 2.0
# Width that protects the stars where there are too few to measure it: that of a camera with
# as many pixels as it needs.
SAMPLED = 2.0


def bounded(x: Tensor, limit: float | Tensor) -> Tensor:
    """``x``, bent so that it never passes ``limit``, yet keeps its order: a very bright
    line still peaks on its centre."""
    # In place, because an image is large.
    root = (x / limit).square_().add_(1).sqrt_()
    return torch.div(x, root, out=root)


# ------------------------------------------------------------------ full wells
def bleeding(core: Tensor, residual: Tensor) -> Tensor:
    """Pixels at full well with the bleed that hangs together with them.

    Args:
        core: ``(H, W)`` Boolean, ``True`` for the full wells.
        residual: ``(H, W)`` data minus sky, in units of the noise.

    Returns:
        ``(H, W)`` Boolean.
    """
    if not core.any():
        return core
    columns = torch.nonzero(core.any(0))[:, 0]
    wells = core[:, columns]
    bright = (residual[:, columns] > _BLEED) | wells
    bright |= F.pad(bright[:-2] & bright[2:], (0, 0, 1, 1))  # over a gap of one pixel
    run = torch.cumsum((~bright).int(), 0)  # the same number along an unbroken run
    hit = core.new_zeros(int(run.max()) + 1, len(columns))
    column = torch.nonzero(wells)[:, 1]
    hit.index_put_((run[wells], column), hit.new_ones(()))
    bleed = torch.zeros_like(core)
    bleed[:, columns] = bright & hit.gather(0, run.long())
    return bleed | core


# ------------------------------------------------------------------ dead pixels
def hidden_wells(hidden: Tensor, residual: Tensor) -> Tensor:
    """What a mask leaves out in the middle of bright light. The full wells of a star are
    often left out so, and the spikes of the star are then all that is seen of it.

    Args:
        hidden: ``(H, W)`` Boolean, ``True`` for a pixel that is left out.
        residual: ``(H, W)`` data minus sky, in units of the noise.

    Returns:
        ``(H, W)`` Boolean, ``True`` for a pixel that is left out and has bright light on both
        sides along its row.
    """
    found = torch.zeros_like(hidden)
    rows = torch.nonzero(hidden.any(1))[:, 0]
    if not len(rows):
        return found
    gone, light = hidden[rows], F.pad(residual[rows], (1, 1))
    place = torch.arange(1, hidden.shape[1] + 1, device=hidden.device).expand_as(gone)
    before = torch.where(gone, 0, place).cummax(1).values
    after = (
        torch.where(gone, hidden.shape[1] + 1, place).flip(1).cummin(1).values.flip(1)
    )
    beside = torch.minimum(light.gather(1, before), light.gather(1, after))
    found[rows] = gone & (beside > _HIDDEN)
    return found


def dead_pixels(residual: Tensor, good: Tensor) -> Tensor:
    """Pixels, and blocks of them, that are far darker than all around them.

    A sky that was measured too high, as in the halo of a very bright star, makes a whole
    region dark. So each pixel is compared with the median of those around it.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        good: ``(H, W)`` Boolean, ``True`` for the values to use.

    Returns:
        ``(H, W)`` Boolean.
    """
    rows, columns = residual.shape
    dead = torch.zeros_like(good)
    y, x = torch.nonzero(good & (residual < -_DEAD), as_tuple=True)
    if not len(y):
        return dead
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    down, right = torch.tensor(
        [(a * d, b * d) for d in _AROUND for a, b in steps], device=y.device
    ).T
    ys, xs = y[:, None] + down, x[:, None] + right
    inside = (ys >= 0) & (ys < rows) & (xs >= 0) & (xs < columns)
    ys, xs = ys.clamp(0, rows - 1), xs.clamp(0, columns - 1)
    around = torch.where(inside & good[ys, xs], residual[ys, xs], torch.nan)
    level = around.nanmedian(1).values
    dead[y, x] = residual[y, x] - torch.nan_to_num(level) < -_DEAD
    return dead


# ------------------------------------------------------------------ columns
@dataclass(frozen=True)
class Column:
    """A detector column that stands off its neighbours over a run of rows.

    Args:
        x: the column.
        first: first row.
        last: last row plus one.
        level: the offset in units of the noise of the sky.
        flagged: whether its pixels are left out. The others are good once the offset is
            taken into account.
    """

    x: int
    first: int
    last: int
    level: float
    flagged: bool = True


def bad_columns(
    votes: Tensor, weight: Tensor, fwhm: float
) -> tuple[Tensor, tuple[Column, ...]]:
    """Columns that stay above or below their neighbours over a long run of rows, or over a
    shorter one if they are sharper than the stars.

    The run is the one with the largest log likelihood ratio, found exactly in one pass.

    Args:
        votes: ``(H, W)`` bounded residual, zero where ``weight`` is.
        weight: ``(H, W)`` one or zero.
        fwhm: width of the stars in pixels.

    Returns:
        The ``(H, W)`` Boolean map of the strong ones, and all of them as a list.
    """
    rows, width = votes.shape
    size = min(_ROWS, rows // _SEGMENTS)
    segments = rows // size
    used = segments * size
    count = weight[:used].view(segments, size, width).sum(1)
    mean = votes[:used].view(segments, size, width).sum(1) / count.clamp_min(1)
    wide = F.pad(mean[None], (_BESIDE, _BESIDE), mode="reflect")[0]
    offsets = (*range(-_BESIDE, -1), *range(2, _BESIDE + 1))
    beside = torch.stack(
        [wide[:, _BESIDE + o : _BESIDE + o + width] for o in offsets]
    ).median(0)
    excess = mean - beside.values
    root = torch.where(count > size / 4, count.clamp_min(1).sqrt(), 0.0)
    score = excess * root
    noise = (MAD_TO_SIGMA * score[:, ::3].abs().median()).clamp_min(1.0)
    # The columns two to six away on one side, and those on the other: where the light has a
    # step, a column stands off only one of them.
    medians = wide.unfold(1, _BESIDE - 1, 1).median(2).values
    sides = torch.stack((medians[:, :width], medians[:, _BESIDE + 2 :][:, :width]))
    three = wide[:, _BESIDE - 1 : _BESIDE + 1 + width].unfold(1, 3, 1)
    # Bright columns first, then dark ones: ``(2, S, X)``.
    sign = score.new_tensor([1.0, -1.0])[:, None, None]
    unit = sign * (root / noise)
    three = three * unit[..., None]
    one = (score / noise * sign).clamp(-3, 6)
    typical = one.median(1, keepdim=True).values.clamp(1.2, 4.0)
    ratio = (one * typical - typical**2 / 2).clamp(-_VOTE, _VOTE)
    low, high = (sides[:, None] * unit).aminmax(dim=0)
    sharp = narrower_than_stars(three, low, fwhm)
    sure = (three[..., 1] - high).clamp(max=6) * typical - typical**2 / 2
    counted = torch.where(sharp, ratio.maximum(sure.clamp(max=_SURE)), ratio)
    runs = torch.stack(best_run(torch.cat((ratio, counted)))).cpu()
    table = torch.stack((counted, one, sharp, excess.expand_as(one))).cpu()
    flagged = torch.zeros_like(votes, dtype=torch.bool)
    pattern = MAD_TO_SIGMA * float(table[3, 0].median(0).values.abs().median())
    limit = max(FLAGGED, _PATTERN * pattern)
    found = []
    for n in range(2):
        known: dict[int, Column] = {}
        for x, a, b in _long(runs[:, n]) + _sharp(runs[:, 2 + n], *table[:3, n]):
            level = float(table[3, n, a:b, x].median())
            strong, before = abs(level) > limit, known.get(x)
            column = Column(
                x, a * size, rows if b == segments else b * size, level, strong
            )
            if before is not None and not (strong and _adds(column, before)):
                continue
            known[x] = column
            found.append(column)
            if strong:
                flagged[column.first : column.last, x] = True
    return flagged, tuple(found)


def _adds(column: Column, before: Column) -> bool:
    """Whether it has rows that the one before does not flag."""
    inside = before.first <= column.first and column.last <= before.last
    return not (inside and before.flagged)


def best_run(ratio: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The interval of every column of ``(N, S, X)`` with the largest sum: that sum, its first
    row, and its last row plus one."""
    total = F.pad(ratio.cumsum(1), (0, 0, 1, 0))
    lowest = total.cummin(1)
    best, last = (total - lowest.values).max(1)
    return best, lowest.indices.gather(1, last[:, None])[:, 0], last


def _long(runs: Tensor) -> list[tuple[int, int, int]]:
    """Every column whose best run has a large enough sum: the column, the first segment of
    that run, and its last one plus one."""
    columns = torch.nonzero(runs[0] > _COLUMN_SCORE)[:, 0].tolist()
    return [(x, int(runs[1, x]), int(runs[2, x])) for x in columns]


def _sharp(
    runs: Tensor, ratio: Tensor, score: Tensor, sharp: Tensor
) -> list[tuple[int, int, int]]:
    """The same where segments that are sharper than the stars count more. Each run is cut to
    its light, which must be sharp for the most part and enough on its own."""
    found = []
    for x, a, b in _long(runs):
        first, last = _core(score[a:b, x])
        core = slice(a + first, a + last)
        enough = float(ratio[core, x].sum()) > _COLUMN_SCORE
        if enough and float(sharp[core, x].mean()) > 0.5:
            found.append((x, core.start, core.stop))
    return found


def _core(score: Tensor) -> tuple[int, int]:
    """The part of a run that holds its light: one level there and none beside it explain
    the ``(S,)`` scores better than one level all along, by more than chance does."""
    size = len(score)
    total = F.pad(score.cumsum(0), (1, 0))
    a, b = torch.triu_indices(size + 1, size + 1, 1)
    gain = (total[b] - total[a]) ** 2 / (2 * (b - a))
    best = int(gain.argmax())
    if float(gain[best]) < float(total[-1]) ** 2 / (2 * size) + _CUT:
        return 0, size
    return int(a[best]), int(b[best])


# ------------------------------------------------------------------ rows
def row_offsets(
    residual: Tensor, weight: Tensor, amplifiers: Amplifiers
) -> tuple[Tensor, Tensor | None]:
    """Bad rows, and the offset of every row: bias drift and pick-up noise.

    The left and the right half of an amplifier share its electronics, but neither the noise
    of their photons nor their stars. So the offset is what both halves show, frequency by
    frequency: a Wiener filter whose gain is measured on the exposure.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one or zero.
        amplifiers: columns of each amplifier.

    Returns:
        ``(A, H)`` Boolean, ``True`` for bad rows, and ``(A, H)`` offsets in units of the
        noise, or ``None`` if there are none to speak of.
    """
    level = torch.stack(
        [_part_levels(residual[:, a:b], weight[:, a:b]) for a, b in amplifiers]
    )
    middle = level.nanmedian(2).values
    padded = F.pad(middle, (_RUNNING // 2,) * 2, value=torch.nan)
    running = padded.unfold(1, _RUNNING, 1).nanmedian(2).values
    level = level - running[..., None]
    flagged = _lone_rows(level)
    halves = torch.stack([half.nanmean(2) for half in level.chunk(2, 2)])
    halves = torch.where(flagged, 0.0, torch.nan_to_num(halves)).clamp(-1.0, 1.0)
    left, right = torch.fft.rfft(halves)

    def band(power: Tensor) -> Tensor:
        padded = F.pad(power[:, None], (_BAND // 2,) * 2, mode="reflect")
        return F.avg_pool1d(padded, _BAND, 1)[:, 0]

    power = (left.abs() ** 2 + right.abs() ** 2) / 2
    common = left.real * right.real + left.imag * right.imag
    common = band(common) / band(power).clamp_min(1e-12)
    # Two halves that share nothing still agree by this much.
    chance = 2 / math.sqrt(_BAND)
    common = ((common - chance) / (1 - chance)).clamp(0, 1)
    # Where one half holds a share c of signal, the mean of both holds 2 c / (1 + c).
    both = (left + right) * common / (1 + common)
    offsets = torch.fft.irfft(both, n=level.shape[1])
    return flagged, offsets if float(offsets.std()) > _WORTH else None


def _part_levels(residual: Tensor, weight: Tensor) -> Tensor:
    """Level of every part of every row of an amplifier, ``(H, P)``, NaN for one with too
    few pixels."""
    rows, width = residual.shape[0], residual.shape[1] // _PARTS
    values = residual[:, : width * _PARTS].reshape(rows, _PARTS, width)
    used = weight[:, : width * _PARTS].reshape(rows, _PARTS, width)
    count = used.sum(2)
    total = (values.clamp(-_QUIET, _QUIET) * used).sum(2)
    quiet = ((values.abs() < _QUIET) * used).sum(2)
    level = total / torch.maximum(quiet, 0.25 * count)
    return torch.where(count > 0.25 * width, level, torch.nan)


def _lone_rows(level: Tensor) -> Tensor:
    """Rows of which all parts but one stand off the rows around them by the same sign. The
    sides of a bad row are sharp, and those of light never are.

    Args:
        level: ``(A, H, P)`` of every part of every row, minus its running median.

    Returns:
        ``(A, H)`` Boolean.
    """
    rows = level.shape[1]
    wide = F.pad(level, (0, 0, 8, 8), value=torch.nan)
    around = torch.stack(
        [wide[:, 8 + o : 8 + o + rows] for o in (*range(-8, -3), *range(4, 9))]
    )
    excess = level - around.nanmedian(0).values
    ranked = torch.nan_to_num(excess).sort(2).values
    limit = 6 * excess.abs().flatten(1).nanmedian(1, keepdim=True).values
    limit = torch.nan_to_num(limit).clamp_min(FLAGGED)
    off = (ranked[..., 1] > limit) | (ranked[..., -2] < -limit)
    size = F.pad(torch.nan_to_num(excess.nanmedian(2).values).abs(), (3, 3))
    beside = torch.maximum(size[:, :-6], size[:, 6:])
    return off & (size[:, 3:-3] > 4 * beside)


# ------------------------------------------------------------------ stars
def star_width(residual: Tensor, electrons: float = math.inf) -> float | None:
    """Full width at half maximum of the stars, in pixels.

    The curvature of the log of the light at a peak gives the width of a Gaussian wherever
    its centre falls within a pixel, and the noise gives the error of that width. Hits are
    narrower than the stars and galaxies are wider, however many there are. So the answer is
    the narrowest width on which peaks agree. A star with wings is 5 to 10 percent wider than
    the Gaussian that fits its core.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise, zero for pixels to leave
            out.
        electrons: noise of the sky in electrons, for the noise of the light of the stars.

    Returns:
        The width, or ``None`` if there are too few stars to tell.
    """
    rows, columns = residual.shape
    middle, values = residual[2:-2, 2:-2], residual.reshape(-1)
    y, x = torch.nonzero((middle > _FAINTEST) & (middle < _BRIGHTEST), as_tuple=True)
    place = (y + 2) * columns + x + 2
    steps = torch.tensor([0, 1, -1, columns, -columns], device=place.device)
    near = values[place[:, None] + steps]
    peak = (near[:, :1] >= near).all(1)
    place, near = place[peak], near[peak]
    if len(place) > _PEAKS:
        some = torch.linspace(0, len(place) - 1, _PEAKS, device=place.device).long()
        place, near = place[some], near[some]
    # What follows are many small steps on few numbers, so they are taken on the CPU.
    place = place.cpu()
    top, right, left, below, above = near.cpu().T
    flat = (FWHM / _WIDEST) ** 2  # curvature of the widest star

    def noise(q: Tensor) -> Tensor:
        """Variance of the log of the light."""
        return (1 + q / electrons) / q**2

    def curvature(one: Tensor, other: Tensor) -> tuple[Tensor, Tensor]:
        """Of the log of the light at the peak, and its relative variance."""
        one, other = one.clamp_min(0.5), other.clamp_min(0.5)
        falls = (2 * top.log() - one.log() - other.log()).clamp_min(flat)
        return falls, (4 * noise(top) + noise(one) + noise(other)) / falls**2

    across, one = curvature(right, left)
    along, other = curvature(below, above)
    width = FWHM / (across * along) ** 0.25
    error = (one + other).sqrt() / 4
    away = (1.5 * width).round().long().clamp_min(2)
    y, x = place // columns, place % columns
    around = torch.stack(
        [
            (y + away).clamp_max(rows - 1) * columns + x,
            (y - away).clamp_min(0) * columns + x,
            y * columns + (x + away).clamp_max(columns - 1),
            y * columns + (x - away).clamp_min(0),
        ]
    )
    around = values[around.to(values.device)].cpu()
    star = around.sort(0).values[1:3].mean(0) < _ENDS * top
    star &= (across / along).log().abs() < 2 * _ROUND
    star &= (error < _CERTAIN) & (across > flat) & (along > flat)
    width, error = width[star], error[star]
    # How many peaks agree on each width. One with a large error counts for less.
    grid = torch.arange(0.0, math.log(_WIDEST), 0.01)
    blur = (error**2 + _SPREAD**2).sqrt()
    agree = torch.exp(-0.5 * ((grid[:, None] - width.log()) / blur) ** 2)
    many = (agree * (_SPREAD / blur) ** 2).sum(1)
    group = (many > _GROUP) & (many > _GAP * many.cummin(0).values)
    group[1:-1] &= (many[1:-1] >= many[:-2]) & (many[1:-1] > many[2:])
    group[[0, -1]] = False
    if not group.any():
        return None
    first = torch.nonzero(group & (many >= many[group].max() / 2))[0, 0]
    return math.exp(float(grid[first]))


def narrower_than_stars(three: Tensor, level: Tensor, fwhm: float) -> Tensor:
    """Whether the middle one of three columns, or rows, stands out like nothing in the sky.

    The light bends more sharply there than that of a star of three quarters of the width at
    its peak, by two standard deviations of the noise or more.

    Args:
        three: ``(..., 3)`` the light of the three, in units of its noise.
        level: ``(...)`` the light of those that are two to six away.
        fwhm: width of the stars in pixels.
    """
    one, four = (math.exp(-4 * math.log(2) * (r / 0.75 / fwhm) ** 2) for r in (1, 4))
    before, top, after = three.unbind(-1)
    most = 2 * (1 - one) / (1 - four) * (top - level).clamp_min(0)
    return 2 * top - before - after > most + 2 * math.sqrt(6)


def sharper_than_stars(
    residual: Tensor, hits: Tensor, good: Tensor, fwhm: float
) -> Tensor:
    """The hits that no star could make.

    The brightest pixel of a hit must fall off faster than a star of three quarters of the
    width would, in at least one direction and with one standard deviation of noise allowed
    for. Light that came through the air and the telescope cannot do that. A direction tells
    nothing where it leaves the image or meets a bad pixel, for a star may be cut there.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        hits: ``(H, W)`` Boolean.
        good: ``(H, W)`` Boolean, ``True`` for the values to use.
        fwhm: width of the stars in pixels.

    Returns:
        ``(H, W)`` Boolean, the hits that stay.
    """
    y, x = torch.nonzero(hits, as_tuple=True)
    count = len(y)
    if not count:
        return hits
    value = residual[y, x]
    number = torch.arange(count, device=residual.device)
    rank = torch.empty_like(number)
    rank[value.argsort(stable=True)] = number
    # On an image with a margin of one pixel.
    padded = F.pad(residual, (1, 1, 1, 1)) + 1  # one standard deviation of noise
    columns = padded.shape[1]
    place = (y + 1) * columns + x + 1
    around = torch.tensor(
        [columns * a + b for a in (-1, 0, 1) for b in (-1, 0, 1)], device=place.device
    )
    around = place + around[:, None]
    numbers = torch.full((padded.numel(),), -1, device=residual.device)
    numbers[place] = number
    beside = numbers[around]
    best = torch.where(beside >= 0, rank[beside], -1).argmax(0, keepdim=True)
    up = beside.gather(0, best)[0]
    for _ in range(7):  # every pixel climbs to the peak of its hit
        up = up[up]
    light = padded.reshape(-1)[around].clamp_min(0.5).log()
    top = value.clamp_min(1.0).log()
    # The last four neighbours, and those on the opposite side of the pixel.
    after, before = light[5:], light[:4].flip(0)
    away = light.new_tensor([1.0, 2.0, 1.0, 2.0])[:, None]  # distances squared
    known = F.pad(good, (1, 1, 1, 1)).reshape(-1)[around]
    falls = (2 * top - after - before) / away * (known[5:] & known[:4].flip(0))
    star = 8 * math.log(2) / (0.75 * fwhm) ** 2
    sharp = (falls.amax(0) > star) | (value <= 0)
    kept = torch.zeros_like(hits)
    kept[y, x] = sharp[up]
    return kept
