"""Which lines of light are trails.

A satellite crosses the detector from border to border at a steady brightness. The spike of
a star, a halo, a ghost and a galaxy fade away from a source; a row of stars has its light
in a few places; rows and columns are exactly aligned. Each test below asks for one of these
differences. Their limits were set on 27 MegaCam exposures, then tried on random detectors
that were not used to set them: the guide has the counts.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from ._background import Amplifiers
from ._detector import bounded
from ._fit import NARROW, Line, LineKind, fit_candidate, strip
from ._light import measure_light
from ._votes import (
    BIN,
    SCALES,
    Candidate,
    Scale,
    aligned,
    binned,
    chance_level,
    distance,
    judge,
    propose,
    ridge_votes,
)

#: Largest vote of a pixel, in units of its noise.
VOTE = 4.0

# Rounds of the search. Each one takes one line out, with its wings, and looks again. More
# of them found nothing real on 908 random detectors.
_ROUNDS = 4
# Candidates that are fitted in a round.
_FITTED = 5
# What a candidate needs over its whole chord, or over a strip of it, to be fitted.
_CHORD, _STEADY, _STRIP = 5.0, 0.35, 11.0
# A mirror of 3.6 m focused at infinity blurs anything beyond 60 km to less than this
# many pixels of 0.187 arcsec.
_WIDEST = 66.0
# The kinds that are taken out of the image before the next round.
_SURE = ("trail", "ray", "spike", "axis")


def find_lines(
    residual: Tensor,
    weight: Tensor,
    amplifiers: Amplifiers,
    *,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> list[Line]:
    """All straight lines of light of one detector, each with its kind.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        amplifiers: columns of each amplifier.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        The lines, in the order in which they were found.
    """
    weight = weight.clone()
    votes = bounded(residual, VOTE) * weight
    shape = (residual.shape[0], residual.shape[1])
    found: list[Line] = []
    tried: list[Candidate] = []
    chance: dict[Scale, float] = {}
    for _ in range(_ROUNDS):
        coarse = binned(votes, weight, BIN)
        bins = (
            coarse[0] / coarse[1].clamp_min(4.0).sqrt(),
            (coarse[1] > BIN * BIN / 2).to(votes.dtype),
        )
        ridges = {s: ridge_votes(*coarse, s, amplifiers) for s in SCALES}
        candidates: list[Candidate] = []
        for scale, ridge in ridges.items():
            proposed = propose(ridge, scale)
            if proposed and scale not in chance:
                chance[scale] = chance_level(ridge)
            candidates += [
                replace(c, chord=c.chord / chance[scale], strip=c.strip / chance[scale])
                for c in proposed
            ]
        taken = None
        for candidate in _chosen(candidates, tried):
            tried.append(candidate)
            line = fit_candidate(residual, weight, bins, candidate)
            if line is None:
                continue
            # Another scale may have led to the same line. The better fit counts.
            same = [o for o in found if same_line(line, o)]
            if any(o.kind in _SURE or o.snr >= line.snr for o in same):
                continue
            found = [o for o in found if o not in same]
            scale = candidate.scale
            ends = [(c + 0.5) / scale.binning - 0.5 for c in (*line.start, *line.end)]
            where = torch.tensor([ends], device=residual.device)
            whole, _, steady = judge(where, ridges[scale])[0].tolist()
            line = replace(line, chord=whole / chance[scale], steady=steady)
            kind = classify(residual, weight, line, stars=stars, wells=wells)
            line = replace(line, kind=kind)
            if kind in _SURE:
                taken = line = with_light(residual, weight, line)
            found.append(line)
            if taken is not None:
                break
        if taken is None:
            break
        rows, columns = wake(taken, shape, residual.device)
        weight[rows, columns] = 0
        votes[rows, columns] = 0
    return found


def _chosen(candidates: list[Candidate], tried: list[Candidate]) -> list[Candidate]:
    """The candidates worth a fit that were not tried before, the best first."""

    def whole(c: Candidate) -> bool:
        return c.chord > _CHORD and c.steady > _STEADY

    def known(c: Candidate) -> bool:
        near = 6 * c.scale.binning
        return any(
            math.dist(c.start, o.start) + math.dist(c.end, o.end) < near for o in tried
        )

    # A part of a chord is no evidence at the widest scale: the sky itself is that uneven.
    worth = [
        c
        for c in candidates
        if whole(c) or (c.strip > _STRIP and c.scale is not SCALES[-1])
    ]
    worth.sort(key=lambda c: (not whole(c), -c.rank))
    return [c for c in worth if not known(c)][:_FITTED]


def with_light(residual: Tensor, weight: Tensor, line: Line) -> Line:
    """The line with its light. A wide one was fitted on bounded votes, which make a bright
    line fainter: its light corrects that."""
    if line.kind == "axis":
        return line
    light = measure_light(residual, weight, line)
    if line.fwhm > NARROW:
        middle = light.profile[light.distance < line.fwhm / 8].mean()
        more = float(light.along.median() * middle) / max(line.peak, 1e-3)
        if more > 0:
            line = replace(
                line,
                peak=line.peak * more,
                brightness=line.brightness * more,
                error=line.error * more,
            )
    return replace(line, light=light)


def wake(
    line: Line, shape: tuple[int, int], device: torch.device
) -> tuple[Tensor, Tensor]:
    """Rows and columns of the pixels that a line leaves unusable for the next search."""
    radius = line.light.radius if line.light is not None else 0.0
    half = max(6.0, 1.5 * line.fwhm, radius + 2)
    rows, columns, _, _ = line.path.pixels(shape, half, device, room=32)
    return rows, columns


def same_line(one: Line, other: Line, within: float = 8.0) -> bool:
    """Whether the shorter of two lines lies on the longer one."""
    short, long = sorted((one, other), key=lambda line: line.length)
    limit = within + 0.5 * long.fwhm
    return all(
        distance(p, long.start, long.end) < limit for p in (short.start, short.end)
    )


# ------------------------------------------------------------------ what a line is
def classify(
    residual: Tensor,
    weight: Tensor,
    line: Line,
    *,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> LineKind:
    """What a fitted line of light is.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        line: the line, with its ``chord`` and ``steady``.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        Its kind.
    """
    shape = (residual.shape[0], residual.shape[1])
    if hugs_border(line, shape):
        return "axis"
    kind = _shape_kind(line, stars, wells)
    if kind != "trail":
        return kind
    if _fades_from_border(line, shape):
        return "spike"
    wide = line.fwhm > NARROW
    if _solid(residual, weight, line) < (0.5 if wide else 0.35):
        return "peaked"
    if line.peak < 2 and _prominence(residual, weight, line) < 4:
        return "peaked"
    return "trail"


def _shape_kind(line: Line, stars: float | None, wells: Tensor | None) -> LineKind:
    """The kind by length, width and brightness along the line."""
    wide = line.fwhm > NARROW
    # Even light from border to border is a trail at a lower signal, and on a shorter chord.
    whole = line.stops == 0 and line.steady > 0.9 and line.fwhm < _WIDEST
    # For a wide faint line the sky itself is the noise, not the photons.
    if wide:
        least = 12 if whole and line.support > 0.8 else 15
        shortest = 12 if whole and line.support > 0.9 and line.contrast < 1.5 else 25
    else:
        least, shortest = 6, 10
    if line.snr < least or line.support < 0.6:
        return "weak"
    if line.length < max(shortest * line.fwhm, 300):
        return "blob"
    if aligned(line.start, line.end, line.fwhm):
        return "axis"
    if line.fwhm > _WIDEST and line.snr < 50:
        return "band"
    # Light that came through the air cannot be sharper than the stars.
    sharp = stars is not None and line.fwhm < 0.72 * stars
    if sharp and line.snr > 20 and line.length < 800:
        return "ray"
    if line.contrast > 1.5 and wells is not None and _through_star(wells, line):
        return "spike"
    if _crosses(line) or _stops(line):
        return "trail"
    if line.contrast > 3.0:
        return "peaked"
    return "trail" if short_and_even(line) else "partial"


def _crosses(line: Line) -> bool:
    """It runs from border to border, and its light is even enough."""
    even = (
        (line.contrast < 3.2 and line.steady > 0.45)
        or (line.contrast < 5 and line.steady > 0.7 and line.support > 0.8)
        or (line.steady > 0.9 and line.length > 1000)
    )
    return line.stops == 0 and line.chord > 4.5 and even


def _stops(line: Line) -> bool:
    """An end is lost in the noise, or it really stops, but the whole chord shows it. A
    bright star on it does not matter."""
    even = line.steady > 0.6 and line.support > 0.75 and line.contrast < 10
    if line.stops == 2 or not even:
        even = line.steady > 0.8 and line.support > 0.85
    return line.chord > 7 and line.fwhm <= NARROW and even


def short_and_even(line: Line) -> bool:
    """Bright and even over a part of the detector: a satellite that tumbles, or that enters
    or leaves the shadow of the Earth. The fit often runs a little past its end."""
    if line.snr > 18 and line.contrast < 1.7 and line.support > 0.6 and line.fwhm < 12:
        return True
    thirds = [float(b.median()) for b in line.brightness.tensor_split(3)]
    level = min(thirds) > 0.55 * max(thirds)
    even = line.contrast < (3.0 if level else 1.7) and line.support > 0.85
    return line.snr > 25 and even and line.fwhm < 15


def hugs_border(line: Line, shape: tuple[int, int]) -> bool:
    """It runs along the border of the detector, never further from it than its width."""
    rows, columns = shape
    (xa, ya), (xb, yb) = line.start, line.end
    places = ((xa + k / 8 * (xb - xa), ya + k / 8 * (yb - ya)) for k in range(9))
    furthest = max(min(x, columns - 1 - x, y, rows - 1 - y) for x, y in places)
    return furthest < max(2 * line.fwhm, 16)


def _fades_from_border(line: Line, shape: tuple[int, int]) -> bool:
    """Bright at the border of the detector, then fainter until it is lost: the spike of a
    star that is not on this detector. A satellite keeps its light."""
    if not line.stops or len(line.brightness) < 9:
        return False
    first, middle, last = (float(b.median()) for b in line.brightness.tensor_split(3))
    x, y = line.start if first > last else line.end
    bright, faint = max(first, last), min(first, last)
    rows, columns = shape
    border = min(x, columns - 1 - x, y, rows - 1 - y)
    # Error of the median of a third.
    error = 1.25 * float(line.error.median()) * math.sqrt(3 / len(line.brightness))
    falls = bright > 1.7 * faint and bright - faint > 4 * error
    return border < 100 and falls and bright > middle > faint - error


def _through_star(wells: Tensor, line: Line, reach: int = 60, half: int = 150) -> bool:
    """It passes through the middle of a saturated star, and fades away from it or stops on
    the detector: a diffraction spike."""
    used = wells.new_ones((), dtype=torch.float32).expand(wells.shape)
    full, _ = strip(wells.to(torch.float32), used, line.path, reach)
    centre = full[:, reach - 2 : reach + 3].sum(1)
    centre = F.avg_pool1d(centre[None, None], 33, 1, 16)[0, 0]
    if float(centre.max()) < 0.2:
        return False
    place = int(centre.argmax())
    across = full[max(place - half, 0) : place + half + 1].sum(0)
    size = float(across.max())
    offset = torch.arange(-reach, reach + 1, device=full.device)
    middle = float((offset * across**2).sum() / (across**2).sum()) if size else 0.0
    if size < 6 or abs(middle) >= 3 + 0.1 * size:
        return False
    away = (line.places - place).abs()
    near = (away > size / 2 + 40) & (away < size / 2 + 400)
    far = away > size / 2 + 400
    if near.sum() < 3:
        return False  # nothing beside the star, so not its spike
    if line.stops or far.sum() < 5:
        return True
    light = line.brightness
    return float(light[far].median()) < 0.6 * float(light[near].median())


def _solid(residual: Tensor, weight: Tensor, line: Line, parts: int = 8) -> float:
    """How much of the light is in the ordinary pixels of the line.

    It is the shift of the 30th percentile of the pixel values from the brighter side of the
    line to its core, over the fitted peak: the median over parts of the line. A band of
    light moves every pixel and a row of stars only a few, and the edge of a halo or a step
    of the sky is as bright on one side.
    """
    width, most, enough = line.fwhm, 20000, 150
    reach = int(2.5 * width) + 1
    lit = slice(line.path.first, line.path.last + 1)
    values, used = (q[lit] for q in strip(residual, weight, line.path, reach))
    place = torch.arange(-reach, reach + 1, device=values.device)
    core = place.abs() <= width / 2
    right = (place > 1.5 * width) & (place <= 2.5 * width)
    left = (place < -1.5 * width) & (place >= -2.5 * width)
    draw = torch.Generator().manual_seed(1)

    def low(part: Tensor, mask: Tensor) -> float:
        x = part[mask]
        x = x[:: max(1, len(x) // most)]
        if len(x) <= enough:
            return math.nan
        # A little noise hides the steps of integer data.
        noise = torch.randn(x.shape, generator=draw, dtype=x.dtype).to(x.device)
        return float((x + 0.25 * noise).sort().values[int(0.3 * len(x))])

    shifts: tuple[list[float], list[float]] = ([], [])
    for part, seen in zip(
        values.tensor_split(parts), (used > 0).tensor_split(parts), strict=True
    ):
        inside, *sides = (low(part, seen & zone) for zone in (core, right, left))
        for shift, side in zip(shifts, sides, strict=True):
            if not math.isnan(inside - side):
                shift.append(inside - side)
    middles = [
        (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2
        for s in map(sorted, shifts)
        if len(s) >= 3
    ]
    return min(middles) / max(line.peak, 1e-3) if middles else 1.0


def _prominence(
    residual: Tensor, weight: Tensor, line: Line, times: int = 8, parts: int = 8
) -> float:
    """Height of a faint line over the scatter of the same average beside it.

    Fringes, halos and ripples of the sky make many parallel ridges. A trail makes one.
    """
    width = line.fwhm
    reach = int(times * width) + 2
    lit = slice(line.path.first, line.path.last + 1)
    values, used = (q[lit] for q in strip(residual, weight, line.path, reach))
    used = used * (values.abs() < 4)
    count = torch.stack([u.sum(0) for u in used.tensor_split(parts)])
    total = torch.stack([v.sum(0) for v in (values * used).tensor_split(parts)])
    enough = count > 0.25 * len(values) / parts
    across = torch.where(enough, total / count.clamp_min(1), torch.nan)
    across = across.nanmedian(0).values
    known = torch.isfinite(across)
    size = int(round(width)) | 1

    def smooth(x: Tensor) -> Tensor:
        return F.avg_pool1d(x[None, None], size, 1, size // 2)[0, 0]

    level = smooth(torch.nan_to_num(across))
    level = level / smooth(known.to(across.dtype)).clamp_min(0.5)
    away = torch.arange(-reach, reach + 1, device=values.device).abs()
    beside = level[(away > 1.6 * width) & (away < reach - size / 2) & known]
    if len(beside) <= 4 * size:
        return math.inf  # nothing to compare it with
    top = level[away <= max(1, 0.3 * width)].max()
    return float((top - beside.median()) / beside.std().clamp_min(1e-6))
