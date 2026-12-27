"""Which lines of light are trails.

A satellite crosses the detector from border to border at a steady brightness. The spike of
a star, a halo, a ghost and a galaxy fade away from a source; a row of stars has its light
in a few places; rows and columns are exactly aligned. Each test below asks for one of these
differences. Their limits were set on 27 MegaCam exposures, then tried on random detectors
that were not used to set them: the guide has the counts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._background import Amplifiers
from ._detector import bounded
from ._fit import NARROW, Job, Line, LineKind, fit_bright, fit_candidates, strip
from ._light import measure_light
from ._votes import (
    BIN,
    SCALES,
    Candidate,
    Ridges,
    Scale,
    aligned,
    binned,
    distance,
)

#: Largest vote of a pixel, in units of its noise.
VOTE = 4.0

# Rounds of the search. Each one takes one line out, with its wings, and looks again. More
# of them found nothing real on 908 random detectors. A round that finds a trail is not
# counted, up to so many, because the satellites of a train come one after the other.
_ROUNDS, _TRAIN = 4, 30
# Candidates that are fitted in a round: the best ones, those with light along the whole
# chord first. If none of them is taken out, so many more with light on a strip only, because
# a bright trail that begins and ends on the detector would wait behind faint lines.
_FITTED, _FITTED_STRIPS = 5, 2
# So many of them are fitted at once, and all of them on other devices. The fits after a line
# that is taken out are of no use. They cost a GPU next to nothing, but a CPU as much as the
# others.
_AT_ONCE = {"cpu": 1}
# What a candidate needs over its whole chord, or over a strip of it, to be fitted.
_CHORD, _STEADY, _STRIP = 5.0, 0.35, 11.0
# What the chord of a trail needs after the fit if it runs from border to border, and what it
# needs if its light is uneven. In a crowded field a row of stars reaches 4.7.
_FITTED_CHORD, _UNEVEN_CHORD = 4.5, 6.0
# A mirror of 3.6 m focused at infinity blurs anything beyond 60 km to less than this
# many pixels of 0.187 arcsec.
_WIDEST = 66.0
# A line that stands this far above the scatter of its parallels, from border to border, is
# a trail also if its light is uneven, as that of a satellite that turns. A row of stars
# does not get there, because half of the line must have the light.
_PLAIN = 10.0
# A satellite that turns may light up on a part of the chord only. Such a flash is narrow, it
# stands this far above the noise and the scatter of its parallels, and half of its light is
# in its ordinary pixels.
_FLASH, _FLASH_PLAIN, _FLASH_SOLID = 25.0, 8.0, 0.5
# It is so many times longer than wide. The thinnest galaxy discs have a scale length of some
# 14 times their scale height. On their edge, and 100 times as bright as the noise, they
# reach 115.
_FLASH_LONG = 150
# The spikes of stars, and what runs along rows and columns, are within five degrees of them.
_SLANTED = math.tan(math.radians(5))
# A spike and a galaxy fade until they are lost in the noise. A satellite stops at once when
# the shutter closes: its last segments still have this ratio of signal to noise. Of all
# lines on 1,905 detectors that nothing else made a trail, two had that, and both were real.
_STILL = 20.0
# A star that is this wide at full well has a spike that keeps its light across a detector.
_GIANT = 100
# Full wells that follow a line for so many times their width are its own. A line at five
# degrees leaves the charge that ran along a column after 11.4 widths, and 6,000 lines drawn
# through the wells of real stars reached 13.
_FOLLOWS = 15
# Nearer to the columns or the rows the charge of a star stays with a line for longer, until
# the line has moved by its width. The wells of a trail have to move by so many of them.
_MOVES = 2.0
# A line that is shorter than this many pixels may be a source.
SHORTEST = 300
# The kinds that are taken out of the image before the next round.
_SURE = ("trail", "ray", "spike", "fading", "axis")


@dataclass(eq=False)
class Search:
    """The search for all straight lines of light of one image.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise. The search changes a copy.
        amplifiers: columns of each amplifier.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.
        lines: trails that are known. Their light is measured, and the search leaves their
            pixels out. The lines that it finds go behind them.
        tried: the proposals that were fitted.
        chance: how far the ratios scatter by chance at each scale, once it was measured.
        trails: rounds that took out a trail.
        others: rounds that took out another line.
        over: whether the last round took out none.
    """

    residual: Tensor
    weight: Tensor
    amplifiers: Amplifiers
    stars: float | None = None
    wells: Tensor | None = None
    lines: list[Line] = field(default_factory=list)
    tried: list[Candidate] = field(default_factory=list)
    chance: dict[Scale, float] = field(default_factory=dict)
    trails: int = 0
    others: int = 0
    over: bool = False
    votes: Tensor = field(init=False)

    def begin(self) -> None:
        """Take the known lines out, and let the other pixels vote."""
        self.weight = self.weight.clone()
        for n, line in enumerate(self.lines):
            self.lines[n] = with_light(self.residual, self.weight, line)
            take_out(self.lines[n], self.weight)
        self.votes = bounded(self.residual, VOTE).mul_(self.weight)

    def goes_on(self) -> bool:
        return not self.over and self.others < _ROUNDS and self.trails < _TRAIN

    def is_new(self, line: Line) -> bool:
        """Whether a line is none of those that are known, or a better fit of one that is not
        sure, which then goes. Another scale may have led to it."""
        same = [o for o in self.lines if same_line(line, o)]
        if any(o.kind in _SURE or o.snr >= line.snr for o in same):
            return False
        self.lines = [o for o in self.lines if o not in same]
        return True

    def add(self, line: Line) -> None:
        """Keep a line. One that is sure leaves the image, and there will be another round."""
        kind = classify(
            self.residual,
            self.weight,
            line,
            self.amplifiers,
            stars=self.stars,
            wells=self.wells,
        )
        line = replace(line, kind=kind)
        if kind in _SURE:
            line = with_light(self.residual, self.weight, line)
            take_out(line, self.weight, self.votes)
            self.trails += kind == "trail"
            self.others += kind != "trail"
            self.over = False
        self.lines.append(line)


def find_lines(searches: Iterable[Search], together: int = 1) -> Iterator[Search]:
    """All straight lines of light of some images, each with its kind.

    Several images are searched side by side, because it takes longer to hand a small step to
    a GPU than to do it. Those of one shape with the same amplifiers share their steps. An
    image that is done makes room for the next one.

    Args:
        searches: one for each image. The next one is asked for when there is room for it.
        together: number of images that are searched side by side.

    Yields:
        Each search as soon as it is done. Its lines are in the order in which they were
        found, after those that were known.
    """
    waiting, running = iter(searches), list[Search]()
    while True:
        for one in islice(waiting, together - len(running)):
            one.begin()
            running.append(one)
        if not running:
            return
        alike: dict[tuple, list[Search]] = {}
        for one in running:
            kind = (one.residual.shape, one.residual.device, one.amplifiers)
            alike.setdefault(kind, []).append(one)
        for some in alike.values():
            _round(some)
        done = [one for one in running if not one.goes_on()]
        running = [one for one in running if one.goes_on()]
        yield from done


def _round(searches: Sequence[Search]) -> None:
    """Fit the best proposals of each image, up to the first line that can be taken out."""
    residual, weight, votes = (
        torch.stack(images) if len(images) > 1 else images[0][None]
        for images in (
            [one.residual for one in searches],
            [one.weight for one in searches],
            [one.votes for one in searches],
        )
    )
    coarse = binned(votes, weight, BIN)
    del votes
    bins = _with_unit_noise(*coarse)
    ridges = Ridges(*coarse, searches[0].amplifiers)
    queues = _worth_a_fit(searches, ridges)
    each = _AT_ONCE.get(residual.device.type, _FITTED + _FITTED_STRIPS)
    for one in searches:
        one.over = True
    while any(queues):
        jobs = [Job(n, c) for n, queue in enumerate(queues) for c in queue[:each]]
        queues = [queue[each:] for queue in queues]
        lines = fit_candidates(residual, weight, bins, jobs)
        lines = _with_chords(lines, jobs, searches, ridges)
        for (n, candidate, _), line in zip(jobs, lines, strict=True):
            one = searches[n]
            if one.over:
                one.tried.append(candidate)
                if line is not None and one.is_new(line):
                    one.add(line)
        queues = [
            queue if one.over else []
            for one, queue in zip(searches, queues, strict=True)
        ]


def _worth_a_fit(searches: Sequence[Search], ridges: Ridges) -> list[list[Candidate]]:
    """The proposals of each image that are to be fitted, with ratios that take account of
    how far these scatter by chance."""
    proposed = ridges.propose()
    new = [
        (n, scale)
        for n, (one, some) in enumerate(zip(searches, proposed, strict=True))
        for scale in dict.fromkeys(c.scale for c in some)
        if scale not in one.chance
    ]
    for (n, scale), level in zip(new, ridges.chance_level(new), strict=True):
        searches[n].chance[scale] = level
    return [
        _chosen(
            [
                replace(
                    c,
                    chord=c.chord / one.chance[c.scale],
                    strip=c.strip / one.chance[c.scale],
                )
                for c in some
            ],
            one.tried,
        )
        for one, some in zip(searches, proposed, strict=True)
    ]


def _with_chords(
    lines: list[Line | None],
    jobs: Sequence[Job],
    searches: Sequence[Search],
    ridges: Ridges,
) -> list[Line | None]:
    """Fitted lines with what the votes say about the whole chord of each."""
    fits = [(n, line) for n, line in enumerate(lines) if line is not None]
    places = [(jobs[n].image, jobs[n].candidate.scale) for n, _ in fits]
    verdicts = ridges.judge(places, [(line.start, line.end) for _, line in fits])
    for (n, line), (image, scale), (whole, steady) in zip(
        fits, places, verdicts, strict=True
    ):
        chance = searches[image].chance[scale]
        lines[n] = replace(line, chord=whole / chance, steady=steady)
    return lines


def find_full_trails(
    residual: Tensor,
    weight: Tensor,
    wells: Tensor,
    amplifiers: Amplifiers,
) -> list[Line]:
    """Trails that fill the wells along most of their length.

    The other searches leave full wells out, with the charge that ran from them along the
    columns. Beside such a trail they would see two faint ones. So it is found on the map of
    the full wells, and fitted with them in.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise, with the full wells in it.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.
        amplifiers: columns of each amplifier.

    Returns:
        The trails with their light. In full wells it is what the pixels hold.
    """
    # Whatever is that long lies on at least half as many rows or columns.
    if max(int(wells.any(d).sum()) for d in (0, 1)) < SHORTEST / 2:
        return []
    # One full well fills its bin, because a trail that just reaches full well has few.
    full, count = binned((wells * weight)[None], weight[None], BIN)
    coarse = VOTE * BIN * BIN * (full > 0), count
    # Nothing else is on this map, so one scale does for any width.
    (proposed,) = Ridges(*coarse, amplifiers, SCALES[1:2]).propose()
    chosen = _chosen(proposed, [])
    lines = fit_candidates(
        residual[None],
        weight[None],
        _with_unit_noise(*coarse),
        [Job(0, candidate, sure=True) for candidate in chosen],
    )
    found: list[Line] = []
    for candidate, line in zip(chosen, lines, strict=True):
        if line is None or not fills_wells(wells, line):
            continue
        line = fit_bright(residual, weight, line)
        if line is None or any(same_line(line, other) for other in found):
            continue
        line = replace(
            line, kind="trail", chord=candidate.chord, steady=candidate.steady
        )
        found.append(with_light(residual, weight, line))
    return found


def _with_unit_noise(total: Tensor, count: Tensor) -> tuple[Tensor, Tensor]:
    """Sums over bins, divided by their noise, and one for each bin that is half full."""
    used = (count > BIN * BIN / 2).to(total.dtype)
    return total / count.clamp_min(4.0).sqrt(), used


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
    worth = [c for c in worth if not known(c)]
    strips = [c for c in worth[_FITTED:] if not whole(c)]
    return worth[:_FITTED] + strips[:_FITTED_STRIPS]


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


def _wake(
    line: Line, shape: tuple[int, int], device: torch.device
) -> tuple[Tensor, Tensor]:
    """Rows and columns of the pixels that a line leaves unusable for the next search."""
    radius = line.light.radius if line.light is not None else 0.0
    half = max(6.0, 1.5 * line.fwhm, radius + 2)
    rows, columns, _, _ = line.path.pixels(shape, half, device, room=32)
    return rows, columns


def take_out(line: Line, *maps: Tensor) -> None:
    """Set the pixels near a line to zero, in place, such as those of the weight."""
    rows, columns = _wake(line, (maps[0].shape[0], maps[0].shape[1]), maps[0].device)
    for one in maps:
        one[rows, columns] = 0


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
    amplifiers: Amplifiers,
    *,
    stars: float | None = None,
    wells: Tensor | None = None,
) -> LineKind:
    """What a fitted line of light is.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        line: the line, with its ``chord`` and ``steady``.
        amplifiers: columns of each amplifier.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.

    Returns:
        Its kind.
    """
    shape = (residual.shape[0], residual.shape[1])
    if hugs_border(line, shape):
        return "axis"
    kind = _shape_kind(line, stars, wells)
    if kind == "peaked" and _lit_all_along(line):
        kind = "trail" if _prominence(residual, weight, line) > _PLAIN else kind
    if kind in ("peaked", "partial", "weak") and _flashes(residual, weight, line):
        star = kind == "weak" and wells is not None and through_star(wells, line)
        kind = "spike" if star else "trail"
    if kind != "trail":
        return kind
    if _follows_step(line, amplifiers):
        return "axis"
    if _fades_from_border(line, shape) and not _cut_off(weight, line):
        return "fading"
    wide = line.fwhm > NARROW
    if _solid(residual, weight, line) < (0.5 if wide else 0.35):
        return "peaked"
    if line.peak < 2 and _prominence(residual, weight, line, others=True) < 4:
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
    if line.length < max(shortest * line.fwhm, SHORTEST):
        return "blob"
    if aligned(line.start, line.end, line.fwhm):
        return "axis"
    if line.fwhm > _WIDEST:
        return "band"
    # Light that came through the air cannot be sharper than the stars.
    sharp = stars is not None and line.fwhm < 0.72 * stars
    if sharp and line.snr > 20 and line.length < 800:
        return "ray"
    if line.contrast > 1.5 and wells is not None and through_star(wells, line):
        return "spike"
    if _crosses(line) or _stops(line):
        return "trail"
    if line.contrast > 3.0:
        return "peaked"
    if wells is not None and _beside_wells(wells, line):
        return "axis"
    return "trail" if short_and_even(line) else "partial"


def _crosses(line: Line) -> bool:
    """It runs from border to border, and its light is even enough."""
    least = 0.45 if line.chord > _UNEVEN_CHORD else 0.7
    even = (
        (line.contrast < 3.2 and line.steady > least)
        or (line.contrast < 5 and line.steady > 0.7 and line.support > 0.8)
        or (line.steady > 0.9 and line.length > 1000)
    )
    # A line that is very bright and wide fills the votes beside it, and its chord tells
    # nothing.
    clear = line.snr > 100 and line.support > 0.9 and line.contrast < 1.5
    return line.stops == 0 and ((line.chord > _FITTED_CHORD and even) or clear)


def _lit_all_along(line: Line) -> bool:
    """It runs from border to border and has light in most places, if not as much in each."""
    lit = line.support > 0.9 or (line.support > 0.75 and line.steady > 0.45)
    return line.stops == 0 and line.chord > _FITTED_CHORD and lit


def _stops(line: Line) -> bool:
    """An end is lost in the noise, or it really stops, but the whole chord shows it. A
    bright star on it does not matter."""
    even = line.steady > 0.8 and line.support > 0.85
    if line.fwhm > NARROW:
        # The sky has faint wide ridges, and they end anywhere.
        even = even and line.stops == 1 and line.snr > 20
    elif line.stops < 2 and line.steady > 0.6 and line.support > 0.75:
        even = even or line.contrast < 10
    return line.chord > 7.5 and even


def short_and_even(line: Line) -> bool:
    """Bright and even over a part of the detector: a satellite that tumbles, or that enters
    or leaves the shadow of the Earth. The fit often runs a little past its end."""
    if line.snr > 18 and line.contrast < 1.7 and line.support > 0.6 and line.fwhm < 12:
        return True
    thirds = [float(b.median()) for b in line.brightness.tensor_split(3)]
    level = min(thirds) > 0.55 * max(thirds)
    even = line.contrast < (3.0 if level else 1.7) and line.support > 0.85
    return line.snr > 25 and even and line.fwhm < 15


def _flashes(residual: Tensor, weight: Tensor, line: Line) -> bool:
    """A satellite that is lit for a part of the chord or unevenly, because it turns, or
    because the shutter closed while it was on the detector."""
    (xa, ya), (xb, yb) = line.start, line.end
    across, along = sorted((abs(xb - xa), abs(yb - ya)))
    no_source = line.length > _FLASH_LONG * line.fwhm and across > _SLANTED * along
    return (
        line.snr > _FLASH
        and line.fwhm <= NARROW
        and (no_source or _cut_off(weight, line))
        and _solid(residual, weight, line) > _FLASH_SOLID
        and _prominence(residual, weight, line) > _FLASH_PLAIN
    )


def _cut_off(weight: Tensor, line: Line) -> bool:
    """It is lit all along, and still bright where it stops, though the pixels go on."""
    if line.support < 0.9:
        return False
    first, last, size = line.path.first, line.path.last + 1, 2 * line.path.segment
    _, used = strip(weight, weight, line.path, 1)
    ratio = line.brightness / line.error
    before, after = used[max(first - size, 0) : first, 1], used[last : last + size, 1]
    # The last segment may be lit in part.
    return any(
        len(beyond) == size
        and float(beyond.mean()) > 0.5
        and float(end.sort().values[1]) > _STILL
        for beyond, end in ((before, ratio[:4]), (after, ratio[-4:]))
    )


def hugs_border(line: Line, shape: tuple[int, int]) -> bool:
    """It runs along the border of the detector, never further from it than its width."""
    rows, columns = shape
    (xa, ya), (xb, yb) = line.start, line.end
    places = ((xa + k / 8 * (xb - xa), ya + k / 8 * (yb - ya)) for k in range(9))
    furthest = max(min(x, columns - 1 - x, y, rows - 1 - y) for x, y in places)
    return furthest < max(2 * line.fwhm, 16)


def _follows_step(line: Line, amplifiers: Amplifiers) -> bool:
    """It runs where two amplifiers meet, never further from there than its width. Inside a
    nebula the sky of one of them does not go on in the other."""
    ends, limit = (line.start[0], line.end[0]), max(2 * line.fwhm, 16)
    return any(max(abs(x - a) for x in ends) < limit for a, _ in amplifiers[1:])


def _fades_from_border(line: Line, shape: tuple[int, int]) -> bool:
    """Bright at the border of the detector, then fainter until it is lost, and it falls
    fastest where it is brightest: the spike of a star that is not on this detector. A
    satellite keeps its light, or loses it all at once."""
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
    early = faint - error < middle < faint + 0.65 * (bright - faint)
    return border < 100 and falls and early


class _Star(NamedTuple):
    """The full wells at the place on a line that has most of them."""

    place: int  # the row or column
    length: float  # along the line
    middle: float  # distance of their middle from the centre of the line


def _wells_beside(wells: Tensor, line: Line, reach: int) -> Tensor:
    """The full wells within ``reach`` of the line, as :func:`strip` lays them out."""
    used = wells.new_ones((), dtype=torch.float32).expand(wells.shape)
    full, inside = strip(wells.to(torch.float32), used, line.path, reach)
    return full * inside


def _star_on(
    wells: Tensor, line: Line, reach: int = 60, half: int = 150
) -> _Star | None:
    """The full wells within ``reach`` of the line, on ``half`` rows to either side of the
    place with most of them."""
    full = _wells_beside(wells, line, reach)
    centre = full[:, reach - 2 : reach + 3].sum(1)
    centre = F.avg_pool1d(centre[None, None], 33, 1, 16)[0, 0]
    if float(centre.max()) < 0.2:
        return None
    place = int(centre.argmax())
    across = full[max(place - half, 0) : place + half + 1].sum(0)
    length = float(across.max())
    offset = torch.arange(-reach, reach + 1, device=full.device)
    middle = float((offset * across**2).sum() / (across**2).sum()) if length else 0.0
    return _Star(place, length, middle)


def _beside_wells(wells: Tensor, line: Line) -> bool:
    """It runs along the columns, and most of it is beside full wells: the charge that ran
    from a star."""
    (xa, ya), (xb, yb) = line.start, line.end
    if abs(xb - xa) > _SLANTED * abs(yb - ya):
        return False
    near = _wells_beside(wells, line, max(math.ceil(2 * line.fwhm), 16))
    near = near[line.path.first : line.path.last + 1]
    return float((near.amax(1) > 0).float().mean()) > 0.5


def fills_wells(wells: Tensor, line: Line) -> bool:
    """Full wells go on along it for much further than they are wide, so they are its own.
    The charge that runs from a star does the same, but along the columns, or along the rows
    once it has reached the register that reads them, and not across them. A line through two
    stars leaves the wells of the first one before it gets to the second."""
    reach, window, gap = 150, 5, 17
    full = _wells_beside(wells, line, reach)
    centre = full[:, reach - window // 2 : reach + window // 2 + 1].amax(1)[None, None]
    # The wells of a trail that just fills them come and go with its place on the pixels.
    centre = F.max_pool1d(centre, gap, 1, gap // 2)
    closed = -F.max_pool1d(-centre, gap, 1, gap // 2)[0, 0]
    ends = torch.where(closed == 0)[0]
    ends = torch.cat((ends.new_tensor([-1]), ends, ends.new_tensor([len(closed)])))
    longest = int((ends[1:] - ends[:-1]).argmax())
    first, last = int(ends[longest]) + 1, int(ends[longest + 1]) - 1
    if last < first:
        return False
    width = float(full[first : last + 1].sum(1).mean()) + window
    moved = abs(line.path.centre(last) - line.path.centre(first))
    return last - first + 1 > _FOLLOWS * width and moved > _MOVES * width


def through_star(wells: Tensor, line: Line) -> bool:
    """It passes through the middle of a saturated star, and fades away from it or stops on
    the detector: a diffraction spike. That of a giant star may do neither."""
    star = _star_on(wells, line)
    if star is None or star.length < 6 or fills_wells(wells, line):
        return False
    size = star.length
    if abs(star.middle) >= 3 + 0.1 * size:
        return False
    away = (line.places - star.place).abs()
    near = (away > size / 2 + 40) & (away < size / 2 + 400)
    far = away > size / 2 + 400
    if near.sum() < 3:
        return False  # nothing beside the star, so not its spike
    if line.stops or far.sum() < 5 or size > _GIANT:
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
    residual: Tensor,
    weight: Tensor,
    line: Line,
    *,
    others: bool = False,
    times: int = 8,
    parts: int = 8,
) -> float:
    """Height of a faint line over the scatter of the same average beside it.

    Fringes, halos and ripples of the sky make many parallel ridges. A trail makes one, and
    satellites that fly together make a few: with ``others`` these do not count.
    """
    width = line.fwhm
    reach = int(times * width) + 2
    lit = slice(line.path.first, line.path.last + 1)
    values, used = (q[lit] for q in strip(residual, weight, line.path, reach))
    used = used * (values.abs() < max(4.0, 2 * line.peak))  # not the stars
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
    middle, scatter = beside.median(), beside.std()
    if others:
        scatter = scatter.minimum(MAD_TO_SIGMA * (beside - middle).abs().median())
    return float((top - middle) / scatter.clamp_min(1e-6))
