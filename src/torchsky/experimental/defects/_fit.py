"""The fit of one straight line of light: its centre, its lit part, its width and brightness.

The pixels beside the line are read as a strip and averaged over short segments along it.
A line has a direction along which it moves by at least one pixel per pixel ("along": the
rows of a steep line, the columns of a shallow one) and one across it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._detector import FWHM, bounded
from ._light import Light
from ._votes import BIN, MEDIAN, SCALES, Candidate, Point, enlarged

# Values further than this below and above the sky, in units of the noise, are cut before
# they enter an average.
_LOWEST, _HIGHEST = -6.0, 400.0
# A fit needs this many lit segments.
_FEWEST = 4
# Segment, in pixels, and the width above which a line is only fitted on bins.
_SEGMENT, NARROW = 32, 12.0
# The bins hold bounded votes. A line that is brighter than this, in units of the noise, looks
# wider on them, because its wings reach the bound too. It is fitted on the pixels, divided so
# that it is as bright as this.
_BRIGHT = 10.0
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
        at = (along + 0.5) / self.segment - 0.5
        before = at.floor().clamp(0, len(self.wander) - 2).long()
        share = (at - before).clamp(0, 1)
        return self.wander[before] * (1 - share) + self.wander[before + 1] * share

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
#: * ``"axis"``: a row, a column, or the border of the detector or of an amplifier.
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


# ------------------------------------------------------------------ strips and segments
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


def _averages(values: Tensor, weight: Tensor, size: int) -> tuple[Tensor, Tensor]:
    """Mean of every segment at every distance, minus the level further out, and the number
    of pixels in it: ``(S, 2 reach + 1)`` each."""
    count, reach = values.shape[0] // size, values.shape[1] // 2
    values = values[: count * size].view(count, size, -1)
    weight = weight[: count * size].view(count, size, -1)
    number = weight.sum(1)
    mean = (values * weight).sum(1) / number.clamp_min(1)
    enough = number > size / 4
    far = (torch.arange(-reach, reach + 1, device=values.device)).abs() > reach // 2
    level = torch.where(enough[:, far], mean[:, far], torch.nan)
    level = torch.nan_to_num(level.nanmedian(1, keepdim=True).values)
    return torch.where(enough, mean - level, 0.0), number * enough


def _gaussian(distance: Tensor, fwhm: float) -> Tensor:
    return torch.exp(-0.5 * (distance / (fwhm / FWHM)) ** 2)


# ------------------------------------------------------------------ the fit
def fit_line(
    residual: Tensor,
    weight: Tensor,
    start: Point,
    end: Point,
    *,
    fwhm: float,
    reach: int,
    segment: int,
    steps: tuple[float, ...],
    limit: float = 6.0,
    exact: bool = False,
    dim: float = 1.0,
) -> Line | None:
    """Fit a line that starts near two points.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        start: one point.
        end: another one.
        fwhm: about the width of the line in pixels.
        reach: distance from the line that is read.
        segment: rows or columns per segment.
        steps: one per round of the search for the offset and the tilt: the step, for a
            line six pixels wide.
        limit: largest value of a pixel in that search.
        exact: whether ``fwhm`` is the width of the line, known from elsewhere. It is
            measured otherwise, which is not reliable for a wide and faint line.
        dim: what the values are divided by for the fit of a very bright line. Where the
            line is lit is judged without it, so that faint parts of it count.

    Returns:
        The line, or ``None`` if too little of it is lit, or if it clearly has another width
        than the known one.
    """
    steep = abs(end[1] - start[1]) >= abs(end[0] - start[0])
    size = residual.shape[0 if steep else 1]
    (minor0, major0), (minor1, major1) = (p if steep else p[::-1] for p in (start, end))
    slope = (minor1 - minor0) / (major1 - major0)
    curve = (minor0 + slope * (size / 2 - major0), slope * size / 2, 0.0)
    count = size // segment
    device = residual.device
    centre = (torch.arange(count, device=device, dtype=torch.float32) + 0.5) * segment
    along = (centre - size / 2) / (size / 2)
    place = along * size / 2 + size / 2
    lit = (place > min(major0, major1) - segment) & (
        place < max(major0, major1) + segment
    )
    path = Path(steep, size, curve, 0, size - 1, segment)
    for step in steps:
        if lit.sum() < _FEWEST:
            return None
        values, used = strip(residual, weight, path, reach)
        mean, number = _averages(bounded(values / dim, limit), used, segment)
        score = _matched(mean, number, fwhm)
        path, along_it = _aim(path, score, lit, along, step * fwhm / 6)
        lit = _lit_part(along_it, number[:, reach] > 0, lit)
    if lit.sum() < _FEWEST:
        return None
    path = _polished(residual, weight, path, lit, along, reach, fwhm, dim)
    if dim > 1:
        values, used = strip(residual, weight, path, reach)
        mean, number = _averages(bounded(values, limit), used, segment)
        score = bounded(_matched(mean, number, fwhm)[:, reach], _BOUND)
        lit = lit | _lit_part(score, number[:, reach] > 0, lit)
    return _measured(residual, weight, path, lit, centre, reach, fwhm, exact, dim)


def _matched(mean: Tensor, number: Tensor, fwhm: float) -> Tensor:
    """The segments seen through the profile of the line, with noise of one."""
    reach, half = mean.shape[1] // 2, max(int(1.4 * fwhm), 2)
    near = torch.arange(-half, half + 1, device=mean.device, dtype=torch.float32)
    profile = _gaussian(near, fwhm)
    profile /= profile.pow(2).sum().sqrt()
    image = (mean * number.sqrt())[:, None]
    score = F.conv1d(image, profile[None, None], padding=half)[:, 0]
    away = torch.arange(-reach, reach + 1, device=mean.device).abs() > reach / 3
    noise = MAD_TO_SIGMA * score[:, away].abs().median()
    return score / noise.clamp_min(1.0)


def _aim(
    path: Path, score: Tensor, lit: Tensor, along: Tensor, step: float
) -> tuple[Path, Tensor]:
    """The offset and the tilt with the largest votes over the lit segments, and the bounded
    score of every segment along that line."""
    count, reach = score.shape[0], score.shape[1] // 2
    device = score.device
    offsets = torch.arange(-OFFSETS, OFFSETS + 1, device=device, dtype=torch.float32)
    offsets = offsets * step
    middle = float(along[lit].mean())
    half = float((along[lit] - middle).abs().max())
    tilts = torch.arange(-_TILTS, _TILTS + 1, device=device, dtype=torch.float32)
    tilts = tilts * step / max(half, 0.05)
    place = reach + offsets[:, None, None] + tilts[None, :, None] * (along - middle)
    place = place.clamp(0, 2 * reach - 1e-3)

    def at(place: Tensor, limit: float | Tensor) -> Tensor:
        """The bounded score of every segment at a place between two pixels."""
        before = place.floor().long()
        share = place - before
        segment = torch.arange(count, device=device).expand_as(before)
        vote = bounded(score, limit)
        return vote[segment, before] * (1 - share) + vote[segment, before + 1] * share

    furthest = min(math.ceil(OFFSETS * step), reach)
    near = slice(reach - furthest, reach + furthest + 1)
    typical = score[lit][:, near].median(0).values.max()
    votes = at(place, typical.clamp_min(_BOUND))
    best = int((votes * lit).sum(2).argmax())
    a, b = divmod(best, len(tilts))
    offset, tilt = float(offsets[a]), float(tilts[b])
    c0, c1, c2 = path.curve
    curve = (c0 + offset - tilt * middle, c1 + tilt, c2)
    return replace(path, curve=curve), at(place[a, b], _BOUND)


def _lit_part(score: Tensor, seen: Tensor, lit: Tensor) -> Tensor:
    """The run of segments with the largest log likelihood ratio for light of the typical
    brightness against none, found exactly in one pass."""
    typical = float(score[lit].median().clamp(*_TYPICAL))
    ratio = (score * typical - typical * typical / 2).clamp(-_STEP, _STEP)
    ratio = torch.where(seen, ratio, 0.0)
    total = F.pad(ratio.cumsum(0), (1, 0))
    lowest = total.cummin(0)
    last = int((total - lowest.values).argmax())
    lit = torch.zeros_like(lit)
    lit[int(lowest.indices[last]) : last] = True
    return lit


def _polished(
    residual: Tensor,
    weight: Tensor,
    path: Path,
    lit: Tensor,
    along: Tensor,
    reach: int,
    fwhm: float,
    dim: float,
    rounds: int = 4,
) -> Path:
    """The centre to a small part of a pixel, with a curvature where it is significant, and
    the wander about it.

    Bounded votes cannot place a bright trail within its own width. The shift that every
    segment asks for, to first order, can: a few of them take the line to its place."""
    segment, device = path.segment, residual.device
    curve = path.curve
    furthest = 0.6 * fwhm
    for round_ in range(rounds):
        values, used = strip(residual, weight, path, reach)
        values = (values / dim).clamp(_LOWEST, _HIGHEST)
        mean, number = _averages(values, used, segment)
        light, moved, told = _asked(mean, number, fwhm)
        typical = float(light[lit].median())
        seen = lit & (number[:, reach] > 0)
        if typical <= 0 or seen.sum() < _FEWEST:
            return path
        # A star is bright on one segment, a satellite that turns on several. A segment
        # with a star on it says where the star is.
        usual = _running_median(torch.where(seen, light, torch.nan))
        usual = torch.nan_to_num(usual, nan=typical).clamp_min(0.5 * typical)
        seen &= light < 4 * usual
        light = torch.maximum(light, 0.5 * usual)
        trusted = light.clamp_max(4 * typical)
        shift = (moved / light).clamp(-furthest, furthest)
        error = 1 / (trusted * told.sqrt())
        use = seen & (told > 0.3 * told[seen].median())
        if use.sum() < _FEWEST:
            return path
        curved = bool(use.sum() >= 12) and round_ > 0
        step, largest = _curve_step(
            along[use],
            shift[use],
            error[use] ** 2 + 0.1**2,
            curved,
            curve[2] == 0,
            _BENT * path.size,
        )
        curve = tuple(c + s for c, s in zip(curve, step, strict=True))
        path = replace(path, curve=curve)
        if round_ and largest < 0.03:
            break
    # The wander on four times as many pieces, so that a star beside the trail pulls a few
    # of them and not a whole segment.
    piece = max(segment // 4, 1)
    many = segment // piece
    count = len(along)
    values, used = strip(residual, weight, path, reach)
    values = (values / dim).clamp(_LOWEST, _HIGHEST)
    mean, number = _averages(values, used, piece)
    mean, number = mean[: count * many], number[: count * many]
    _, moved, told = _asked(mean, number, fwhm)
    shift = (moved / light.repeat_interleave(many)).clamp(-furthest, furthest)
    error = 1 / (trusted.repeat_interleave(many) * told.sqrt())
    use = seen.repeat_interleave(many) & (told > 0.3 * told[told > 0].median())
    middle = _running_median(torch.where(use, shift, torch.nan))
    use &= (shift - middle).abs() < 3 * (error**2 + 0.01).sqrt()
    told = torch.where(use, 1 / (error**2 + 0.0025), 0.0).view(-1, many)
    sure = told.sum(1)
    shift = (torch.where(use, shift, 0.0).view(-1, many) * told).sum(1)
    shift = shift / sure.clamp_min(1e-6)
    known = sure > 0
    wander = torch.zeros(count, device=device)
    if known.sum() >= _FEWEST:
        scatter = (shift[known] ** 2).median() * 2.2 - (1 / sure[known]).median()
        if float(scatter) > 0:
            real = float(scatter)
            kept = shift * real / (real + 1 / sure.clamp_min(1e-6))
            wander = torch.where(known, kept, 0.0)
    return replace(path, wander=wander)


def _running_median(values: Tensor) -> Tensor:
    """Median of each value and the three on either side. NaN stands for a missing one."""
    near = F.pad(values[None, None], (3, 3), value=torch.nan)
    return near[0, 0].unfold(0, 7, 1).nanmedian(1).values


def _asked(mean: Tensor, number: Tensor, fwhm: float) -> tuple[Tensor, Tensor, Tensor]:
    """What every segment says of a line of this width: its light, the shift of its centre
    times that light, and how well the second is known: one over its variance.

    The halo of a star slopes across the line, and pixels may be missing on one side of it.
    So a level and a slope are fitted along with them, on the pixels near the line."""
    reach = mean.shape[1] // 2
    distance = torch.arange(-reach, reach + 1, device=mean.device, dtype=torch.float32)
    profile = _gaussian(distance, fwhm)
    change = profile * distance / (fwhm / FWHM) ** 2
    terms = torch.stack((torch.ones_like(distance), distance / reach, profile, change))
    number = number * (distance.abs() <= _NEAR * fwhm)
    normal = torch.einsum("kr,ir,jr->kij", number, terms, terms)
    # A segment without pixels gets no light and no weight.
    inverse = torch.linalg.inv(normal + 1e-3 * torch.eye(4, device=mean.device))
    fitted = torch.einsum("kij,kr,jr,kr->ki", inverse, number, terms, mean)
    return fitted[:, 2], fitted[:, 3], 1 / inverse[:, 3, 3]


def _curve_step(
    along: Tensor,
    shift: Tensor,
    variance: Tensor,
    curved: bool,
    straight: bool,
    most: float,
) -> tuple[tuple[float, float, float], float]:
    """Robust fit of a line, or a parabola, to the shifts of the segments: its coefficients,
    and the largest shift that it asks for.

    A parabola is kept only if its curvature is four times its error, and no more than
    ``most``, or if the path is curved already."""
    terms = torch.stack([along**i for i in range(3 if curved else 2)], 1)
    small = torch.diag(terms.new_tensor([1e-6, 1e-6, 1e-3][: terms.shape[1]]))
    trust = torch.ones_like(shift)
    for _ in range(4):
        told = (trust / variance)[:, None]
        normal = terms.T @ (terms * told) + small
        fitted = torch.linalg.solve(normal, terms.T @ (shift[:, None] * told))[:, 0]
        left = (shift - terms @ fitted) / variance.sqrt()
        scale = float((MAD_TO_SIGMA * left.abs().median()).clamp_min(1.0))
        trust = 1 / (1 + (left / (2.5 * scale)) ** 2) ** 2
    if curved and straight:
        error = scale * float(torch.linalg.inv(normal)[2, 2].sqrt())
        if not 4 * error < abs(float(fitted[2])) < most:
            told = (trust / variance)[:, None]
            terms = terms[:, :2]
            normal = terms.T @ (terms * told) + 1e-6 * torch.eye(2, device=terms.device)
            fitted = torch.linalg.solve(normal, terms.T @ (shift[:, None] * told))[:, 0]
    step = [float(f) for f in fitted] + [0.0] * (3 - len(fitted))
    return (step[0], step[1], step[2]), float((terms @ fitted).abs().max())


def _measured(
    residual: Tensor,
    weight: Tensor,
    path: Path,
    lit: Tensor,
    centre: Tensor,
    reach: int,
    fwhm: float,
    exact: bool,
    dim: float,
) -> Line | None:
    """Width, brightness and lit part along the final path."""
    segment, count = path.segment, len(lit)
    values, used = strip(residual, weight, path, reach)
    values = (values / dim).clamp(_LOWEST, _HIGHEST)
    mean, number = _averages(values, used, segment)
    profile = mean[lit].median(0).values
    if exact:
        top, width = reach, fwhm * path.slant()
        if not _as_wide(profile, width):
            return None
    else:
        measured = _half_maximum(profile, fwhm)
        if measured is None:
            return None
        top, width = measured
    distance = torch.arange(-reach, reach + 1, device=mean.device, dtype=torch.float32)

    def brightness(offset: float) -> tuple[Tensor, Tensor]:
        shape = _gaussian(distance - offset, max(width, 2.5))
        told = (shape * shape * number).sum(1)
        return (mean * shape * number).sum(1) / told.clamp_min(1e-3), told

    light, told = brightness(0.0)
    use = lit & (number[:, reach] > 0)
    # The same measurement on both sides of the line gives its real error.
    beside = min(max(2.5 * width, 0.35 * reach), 0.9 * reach - abs(top - reach))
    empty = [a * t.sqrt() for a, t in (brightness(o) for o in (-beside, beside))]
    scatter = torch.cat([e[use] for e in empty])
    if len(scatter) < 2 * _FEWEST:
        return None
    noise = float((MAD_TO_SIGMA * scatter.abs().median()).clamp_min(1.0 / dim))
    error = (told.clamp_min(1e-3).rsqrt() * noise)[use]
    light = light[use]
    peak = float(light.median())
    low, high = path.crossing(residual.shape[1 if path.steep else 0])
    if high - low < _FEWEST * segment:
        return None
    segments = lit.nonzero()
    first, last = int(segments[0]), int(segments[-1]) + 1
    rest = path.size - count * segment if last == count else 0
    first, last = first * segment, last * segment - 1 + rest
    gap = max(1.6 * segment, 0.06 * (high - low))
    stops = int(first - low > gap) + int(high - last > gap)
    # No trail ends just before the border. How much light is left there is measured later.
    first = first if first - low > gap else low
    last = last if high - last > gap else high
    if last - first < _FEWEST * segment - 1:
        return None  # beside the border, the centre is off the detector where it is lit
    path = replace(path, first=first, last=last)
    bright = float((light > 0.4 * peak).float().mean()) if peak > 0 else 0.0
    start, end = path.ends()
    return Line(
        start=start,
        end=end,
        length=(path.last - path.first) * path.slant(),
        fwhm=width / path.slant(),
        peak=peak,
        snr=float((light / error).median()) * math.sqrt(len(light)) / MEDIAN,
        support=bright,
        contrast=float(light.quantile(0.9)) / max(peak, 1e-3),
        stops=stops,
        path=path,
        brightness=light,
        error=error,
        places=centre[use],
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
    distance = torch.arange(-reach, reach + 1, device=profile.device) / reach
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
    profile = level.gather(1, place).median(0).values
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
    fitted = fit_line(
        residual,
        weight,
        line.start,
        line.end,
        fwhm=max(fwhm, 2.5),
        reach=max(SCALES[0].reach, math.ceil(3.5 * fwhm)),
        segment=_SEGMENT,
        steps=(1.0, 0.5, 0.25),
        dim=dim,
    )
    if fitted is None:
        return None
    return replace(
        fitted,
        peak=fitted.peak * dim,
        brightness=fitted.brightness * dim,
        error=fitted.error * dim,
    )


def fit_candidate(
    residual: Tensor,
    weight: Tensor,
    bins: tuple[Tensor, Tensor],
    candidate: Candidate,
    *,
    sure: bool = False,
) -> Line | None:
    """Fit a proposed line on bins of four by four pixels first. Only a narrow line that
    passes there, or a very bright one, is worth the full pixels.

    A bright wide trail is found at the finest scale too. A fit takes the level of the sky
    beyond half of its reach, so a line that is wider than that is fitted again further out.
    Likewise a bright narrow one is found at the wider scales, and is fitted again as such.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        bins: values with unit noise, and weights, on bins of :data:`BIN` pixels.
        candidate: the proposal.
        sure: whether to stay at the scale of the proposal.

    Returns:
        The line in pixels, or ``None``.
    """
    scale = candidate.scale
    wide = scale.fwhm > NARROW
    reach = max(scale.reach // BIN, 14)
    coarse = fit_line(
        *bins,
        enlarged(candidate.start, 1 / BIN),
        enlarged(candidate.end, 1 / BIN),
        fwhm=max(scale.fwhm / BIN, 1.75),
        reach=reach,
        segment=_SEGMENT // BIN,
        steps=(1.0, 0.5, 0.25) if wide else (1.0, 0.5),
        limit=6.0 if wide else 12.0,
    )
    if coarse is None:
        return None
    lost = not wide and coarse.fwhm > reach / 2
    coarse = coarse.enlarged(BIN)
    if coarse.fwhm > NARROW:
        fitted = fit_bright(residual, weight, coarse)
        if fitted is not None:
            return fitted
    finest = wide and coarse.fwhm <= NARROW
    # The widest scale measures no width well that is less than a quarter of its own.
    less = scale is SCALES[-1] and coarse.fwhm < scale.fwhm / 4
    if not sure and (lost or less or finest):
        scale = SCALES[0 if finest else 1]
        other = replace(candidate, start=coarse.start, end=coarse.end, scale=scale)
        return fit_candidate(residual, weight, bins, other, sure=lost or finest)
    uneven = coarse.contrast > 12 and candidate.steady < 0.35
    if wide or coarse.snr < 5 or coarse.support < 0.55 or uneven:
        return coarse
    if coarse.fwhm > scale.reach / 2:
        return coarse
    fine = fit_line(
        residual,
        weight,
        coarse.start,
        coarse.end,
        fwhm=max(scale.fwhm, min(coarse.fwhm, NARROW)),
        reach=scale.reach,
        segment=_SEGMENT,
        steps=(0.5, 0.25),
    )
    return coarse if fine is None else fine
