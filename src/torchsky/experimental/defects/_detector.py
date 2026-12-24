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
# still good once the offset is taken into account, so it is only written down.
FLAGGED = 0.4

# Bleeds: a pixel this far above the sky, beside a full well, belongs to its bleed.
_BLEED = 8.0

# A pixel this far below those around it has lost its light: no source is darker than the
# sky, and no noise reaches so far. The pixels around it are taken in eight directions at
# these distances, so that a dead block of up to 30 pixels is compared with what lies
# outside it.
_DEAD, _AROUND = 8.0, (8, 16, 32)

# Columns are judged on segments of so many rows, or fewer if an image would have less than
# _SEGMENTS of them, against the median of the columns two to six away. One segment moves
# the score by at most _VOTE, so no star or trail makes a bad column: it takes about seven
# segments in a row that all say the same.
_ROWS, _SEGMENTS, _BESIDE, _VOTE = 64, 16, 6, 2.0
_COLUMN_SCORE, _COLUMN_SEGMENTS = 14.0, 6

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
_FAINTEST, _BRIGHTEST, _PEAKS = 15.0, 400.0, 4000


def bounded(x: Tensor, limit: float) -> Tensor:
    """``x``, bent so that it never passes ``limit``, yet keeps its order: a very bright
    line still peaks on its centre."""
    return x / (1 + (x / limit) ** 2).sqrt()


# ------------------------------------------------------------------ full wells
def saturation(
    data: Tensor, good: Tensor, full: float, residual: Tensor
) -> tuple[Tensor, Tensor]:
    """Pixels at full well, and the same with the bleed that hangs together with them.

    Args:
        data: ``(H, W)`` values.
        good: ``(H, W)`` Boolean, ``True`` for the values to use.
        full: value from which a well counts as full.
        residual: ``(H, W)`` data minus sky, in units of the noise.

    Returns:
        Two ``(H, W)`` Boolean maps.
    """
    core = good & (data >= full)
    if not core.any():
        return core, core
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
    return core, bleed | core


# ------------------------------------------------------------------ dead pixels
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
    """

    x: int
    first: int
    last: int
    level: float


def bad_columns(votes: Tensor, weight: Tensor) -> tuple[Tensor, tuple[Column, ...]]:
    """Columns that stay above or below their neighbours over a long run of rows.

    The run is the one with the largest log likelihood ratio, found exactly in one pass.

    Args:
        votes: ``(H, W)`` bounded residual, zero where ``weight`` is.
        weight: ``(H, W)`` one or zero.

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
    score = torch.where(count > size / 4, excess * count.clamp_min(1).sqrt(), 0.0)
    score = score / (MAD_TO_SIGMA * score[:, ::3].abs().median()).clamp_min(1.0)
    flagged = torch.zeros_like(votes, dtype=torch.bool)
    found = []
    excess = excess.cpu()
    for sign in (1.0, -1.0):
        one = (score * sign).clamp(-3, 6)
        typical = one.median(0).values.clamp(1.2, 4.0)
        ratio = (one * typical - typical**2 / 2).clamp(-_VOTE, _VOTE)
        best, first, last = (q.cpu() for q in _best_run(ratio))
        long = last - first >= _COLUMN_SEGMENTS
        for x in torch.nonzero((best > _COLUMN_SCORE) & long)[:, 0].tolist():
            a, b = int(first[x]), int(last[x])
            level = float(excess[a:b, x].median())
            end = rows if b == segments else b * size
            found.append(Column(x, a * size, end, level))
            if abs(level) > FLAGGED:
                flagged[a * size : end, x] = True
    return flagged, tuple(found)


def _best_run(ratio: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The interval of every column of ``(S, X)`` with the largest sum: that sum, its first
    row, and its last row plus one."""
    total = F.pad(ratio.cumsum(0), (0, 0, 1, 0))
    lowest = total.cummin(0)
    best, last = (total - lowest.values).max(0)
    return best, lowest.indices.gather(0, last[None])[0], last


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
    flagged, shared = zip(
        *(_rows(residual[:, a:b], weight[:, a:b]) for a, b in amplifiers), strict=True
    )
    offsets = torch.stack(shared)
    return torch.stack(flagged), offsets if float(offsets.std()) > _WORTH else None


def _rows(residual: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    rows, width = residual.shape[0], residual.shape[1] // _PARTS
    values = residual[:, : width * _PARTS].reshape(rows, _PARTS, width)
    used = weight[:, : width * _PARTS].reshape(rows, _PARTS, width)
    count = used.sum(2)
    total = (values.clamp(-_QUIET, _QUIET) * used).sum(2)
    quiet = ((values.abs() < _QUIET) * used).sum(2)
    level = total / torch.maximum(quiet, 0.25 * count)
    level = torch.where(count > 0.25 * width, level, torch.nan)
    middle = level.nanmedian(1).values
    padded = F.pad(middle[None, None], (_RUNNING // 2,) * 2, value=torch.nan)[0, 0]
    level = level - padded.unfold(0, _RUNNING, 1).nanmedian(1).values[:, None]
    flagged = _lone_rows(level)
    halves = (
        torch.where(flagged, 0.0, torch.nan_to_num(half.nanmean(1))).clamp(-1.0, 1.0)
        for half in level.chunk(2, 1)
    )
    left, right = (torch.fft.rfft(half) for half in halves)

    def band(power: Tensor) -> Tensor:
        padded = F.pad(power[None, None], (_BAND // 2,) * 2, mode="reflect")
        return F.avg_pool1d(padded, _BAND, 1)[0, 0]

    power = (left.abs() ** 2 + right.abs() ** 2) / 2
    common = left.real * right.real + left.imag * right.imag
    common = band(common) / band(power).clamp_min(1e-12)
    # Two halves that share nothing still agree by this much.
    chance = 2 / math.sqrt(_BAND)
    common = ((common - chance) / (1 - chance)).clamp(0, 1)
    # Where one half holds a share c of signal, the mean of both holds 2 c / (1 + c).
    return flagged, torch.fft.irfft((left + right) * common / (1 + common), n=rows)


def _lone_rows(level: Tensor) -> Tensor:
    """Rows of which all parts but one stand off the rows around them by the same sign. The
    sides of a bad row are sharp, and those of light never are."""
    rows = level.shape[0]
    wide = F.pad(level.T, (8, 8), value=torch.nan).T
    around = torch.stack(
        [wide[8 + o : 8 + o + rows] for o in (*range(-8, -3), *range(4, 9))]
    )
    excess = level - around.nanmedian(0).values
    ranked = torch.nan_to_num(excess).sort(1).values
    limit = max(FLAGGED, 6 * float(excess.abs().nanmedian()))
    off = (ranked[:, 1] > limit) | (ranked[:, -2] < -limit)
    size = F.pad(torch.nan_to_num(excess.nanmedian(1).values).abs(), (3, 3))
    return off & (size[3:-3] > 4 * torch.maximum(size[:-6], size[6:]))


# ------------------------------------------------------------------ stars
def star_width(residual: Tensor) -> float | None:
    """Full width at half maximum of the stars, in pixels.

    The curvature of the log of the light at a peak gives the width of a Gaussian wherever
    its centre falls within a pixel. Stars agree on it and nothing else does, so the answer
    is the median of the narrowest interval that holds a quarter of the round peaks. A star
    with wings is 5 to 10 percent wider than the Gaussian that fits its core.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.

    Returns:
        The width, or ``None`` if there are too few stars to tell.
    """
    middle = residual[2:-2, 2:-2]
    rows, columns = residual.shape
    peak = (middle > _FAINTEST) & (middle < _BRIGHTEST)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        peak &= middle >= residual[2 + dy : rows - 2 + dy, 2 + dx : columns - 2 + dx]
    y, x = torch.nonzero(peak, as_tuple=True)
    if len(y) > _PEAKS:
        some = torch.linspace(0, len(y) - 1, _PEAKS).long()
        y, x = y[some], x[some]
    if len(y) < 8:
        return None

    def log(dy: int, dx: int) -> Tensor:
        return residual[y + 2 + dy, x + 2 + dx].clamp_min(0.5).log()

    across = -(log(0, 1) + log(0, -1) - 2 * log(0, 0))
    along = -(log(1, 0) + log(-1, 0) - 2 * log(0, 0))
    wide, tall = (FWHM / k.clamp_min(0.02).sqrt() for k in (across, along))
    round_ = (wide / tall).log().abs() < 0.35
    width = (wide * tall).sqrt()[round_]
    answer = None
    # Below 1.8 pixels stars and cosmic rays begin to look alike. Go there only when the
    # stars turn out to be that sharp.
    for sharpest in (1.8, 1.1):
        ranked = width[(width > sharpest) & (width < 18)].sort().values
        if len(ranked) < 8:
            return None
        few = max(4, len(ranked) // 4)
        first = int((ranked[few:] - ranked[:-few]).argmin()) if len(ranked) > few else 0
        answer = float(ranked[first : first + few].median())
        if answer > 2.0:
            break
    return answer


def sharper_than_stars(residual: Tensor, hits: Tensor, fwhm: float) -> Tensor:
    """The hits that no star could make.

    The brightest pixel of a hit must fall off faster than a star of three quarters of the
    width would, in at least one direction and with one standard deviation of noise allowed
    for. Light that came through the air and the telescope cannot do that.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        hits: ``(H, W)`` Boolean.
        fwhm: width of the stars in pixels.

    Returns:
        ``(H, W)`` Boolean, the hits that stay.
    """
    rows, columns = residual.shape
    y, x = torch.nonzero(hits, as_tuple=True)
    count = len(y)
    if not count:
        return hits
    value = residual[y, x]
    number = torch.arange(count, device=residual.device)
    rank = torch.empty_like(number)
    rank[value.argsort(stable=True)] = number
    place = torch.full((rows + 2, columns + 2), -1, device=residual.device)
    place[y + 1, x + 1] = number
    near = [place[y + 1 + a, x + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    beside = torch.stack(near)
    best = torch.where(beside >= 0, rank[beside], -1).argmax(0, keepdim=True)
    up = beside.gather(0, best)[0]
    for _ in range(7):  # every pixel climbs to the peak of its hit
        up = up[up]
    padded = F.pad(residual, (1, 1, 1, 1)) + 1  # one standard deviation of noise

    def log(dy: int, dx: int) -> Tensor:
        return padded[y + 1 + dy, x + 1 + dx].clamp_min(0.5).log()

    top = value.clamp_min(1.0).log()
    falls = [
        (2 * top - log(dy, dx) - log(-dy, -dx)) / (dy * dy + dx * dx)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1))
    ]
    star = 8 * math.log(2) / (0.75 * fwhm) ** 2
    sharp = (torch.stack(falls).amax(0) > star) | (value <= 0)
    kept = torch.zeros_like(hits)
    kept[y, x] = sharp[up]
    return kept
