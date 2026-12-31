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
from functools import cached_property
from itertools import compress, islice
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._background import Amplifiers, Background
from ._detector import best_run, bounded
from ._fit import (
    NARROW,
    Job,
    Line,
    LineKind,
    fit_bright,
    fit_candidates,
    lit_line,
    strip,
)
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
    sources,
)

#: Largest vote of a pixel, in units of its noise.
VOTE = 4.0
#: The light of a trail whose brightness is below this many times the noise is measured on the
#: pixels without stars and galaxies. With them it came out 0.8 to 1.8 times as bright as it
#: was, without them 0.8 to 1.1 times.
DIM = 1.0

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
# A chord this far above random ones shows a trail that ends on the detector, or a narrow one
# whose segments have large errors, because the field is crowded.
_CLEAR = 7.5
# A mirror of 3.6 m focused at infinity blurs anything beyond 60 km to less than this
# many pixels of 0.187 arcsec.
_WIDEST = 66.0
# A line that stands this far above the scatter of its parallels, from border to border, is
# a trail also if its light is uneven, as that of a satellite that turns. A row of stars
# does not get there, because half of the line must have the light.
_PLAIN = 10.0
# So is a line with even light that stops on the detector, if it is so many times longer than
# wide. Where the thinnest galaxy disc on its edge has light as even, it reaches 28.
_THIN = 50
# A satellite that turns may light up on a part of the chord only. Such a flash is narrow, it
# stands this far above the noise and the scatter of its parallels, and half of its light is
# in its ordinary pixels.
_FLASH, _FLASH_PLAIN, _FLASH_SOLID = 25.0, 8.0, 0.5
# It is so many times longer than wide. The thinnest galaxy discs have a scale length of some
# 14 times their scale height. On their edge, and 100 times as bright as the noise, they
# reach 115.
_FLASH_LONG = 150
# Or it shines faintly between bright flashes, of which there are at least so many, each so many
# times as bright. Then all segments, no fewer than this, have this ratio of signal to noise,
# and the faintest one of each third of the line is at most so many times as bright as those
# of the others.
_FLASH_FLASHES, _FLASH_BRIGHT = 3, 3.0
_FLASH_PARTS, _FLASH_LEAST, _FLASH_EVEN = 12, 5.0, 4.0
# The spikes of stars, and what runs along rows and columns, are within five degrees of them.
_SLANTED = math.tan(math.radians(5))
# A spike and a galaxy fade until they are lost in the noise. A satellite stops at once when
# the shutter closes: its last segments still have this ratio of signal to noise. Of all
# lines on 1,905 detectors that nothing else made a trail, two had that, and both were real.
_STILL = 20.0
# A star that is this wide at full well has a spike that keeps its light across a detector.
# That of a smaller one ends within so many times this width. The longest one on 21 exposures
# reached 45. A star that is at least so wide also has rays that miss its middle, but fade.
_GIANT, _REACH, _BRIGHT = 100, 50, 40
# Full wells that follow a line for so many times their width are its own. A line at five
# degrees leaves the charge that ran along a column after 11.4 widths, and 6,000 lines drawn
# through the wells of real stars reached 13.
_FOLLOWS = 15
# Nearer to the columns or the rows the charge of a star stays with a line for longer, until
# the line has moved by its width. The wells of a trail have to move by so many of them.
_MOVES = 2.0
# A line that is shorter than this many pixels may be a source.
SHORTEST = 300
# But one that cuts off a corner of the detector, with the same light from border to border,
# may be as short as a fit can be, if it is this many times as long as wide. Its chord needs
# a higher score, it must stand out from what is beside it by this much, and its brightest
# tenth may be so many times as bright as the rest. Two stars with nothing between them reach
# 34.
_CORNER, _CORNER_CHORD, _CORNER_PLAIN, _CORNER_EVEN = 15, 7.0, 8.0, 5.0
# Some detectors glow along their borders. A line that is faint or short, and never further
# from a border than so many times its width, may be that. On 1,905 random detectors such a
# glow reached 3.2, and the trails of satellites began at 4.4.
_GLOW = 4.0
# A wide faint line that drifts from the rows by less than so many times its width.
_LEVEL = 2.0
# The kinds that are taken out of the image before the next round.
_SURE = ("trail", "ray", "spike", "fading", "axis")
# A line whose mean over the squares that :func:`sources` looks at is less than this passes for
# no source itself. So it is judged on what is left when all sources are out.
_FAINT = 0.4
# There it is a trail if it stands so far above the scatter of its parallels and its chord has
# this ratio, which it needs in the first part too, or less far if the chord has a larger one.
_BARE_PLAIN, _BARE_CHORD = 6.0, 5.5
_BARE_LEAST, _BARE_CLEAR = 3.0, 8.5
# And a wide one needs this ratio of signal to noise. The trails on 2,700 detectors have more
# than 10, and a ridge of the sky, of 0.04 times the noise, had 6.
_BARE_SIGNAL = 8.0
# In blue light some thinned detectors show a weave: parallels all over the image, of which one
# may stand far above those beside it, but not above all within so many widths. This height
# and the ratio of the chord came to at most 10.3 together there. All but one of the faint
# trails on 1,905 random detectors have more than 11.
_BARE_AROUND, _BARE_BOTH = 12, 11.0
# Where the light of the sky falls off along a straight line, as in the corners behind a field
# stop, the sharpest part of the fall is left over as a line, with less than half of its height.
# The level of the sky is looked up on a grid of the first number of pixels, at the second one to
# either side of the line. In half of the places it must differ by more than the third number, in
# units of the noise, by more than the light of the line, and by more than the fourth, as a share.
_GRID, _ASIDE, _STEEP, _FALL = 16, 48, 10.0, 0.3


@dataclass(eq=False)
class Shadows:
    """The edges of shadows on a detector, which look like trails if they are straight.

    Args:
        background: the sky that was taken off.
    """

    background: Background

    @cached_property
    def sky(self) -> Tensor:
        """``(2, H / _GRID, W / _GRID)`` its level and its noise, in every so many pixels."""
        maps = self.background.level(), self.background.noise()
        return torch.stack([one[::_GRID, ::_GRID] for one in maps])

    def told(self, lines: Iterable[Line]) -> list[Line]:
        """The lines, of which those that run along the edge of a shadow are no trails."""
        return [
            replace(line, kind="axis")
            if line.kind == "trail" and self._has_edge(line)
            else line
            for line in lines
        ]

    def _has_edge(self, line: Line) -> bool:
        """Whether the light of the sky falls off across a line, for most of its length."""
        (xa, ya), (xb, yb) = line.start, line.end
        long = math.hypot(xb - xa, yb - ya)
        if long == 0:
            return False
        across = (-_ASIDE * (yb - ya) / long, _ASIDE * (xb - xa) / long)
        along = torch.linspace(0, 1, max(2, int(long / _GRID)), device=self.sky.device)
        places = []
        for sign in (1, -1, 0):
            x = xa + along * (xb - xa) + sign * across[0]
            y = ya + along * (yb - ya) + sign * across[1]
            row = (y / _GRID).round().long().clamp(0, self.sky.shape[1] - 1)
            column = (x / _GRID).round().long().clamp(0, self.sky.shape[2] - 1)
            places.append(self.sky[:, row, column])
        levels, noises = torch.stack(places, 1)
        low, high = levels[:2].aminmax(dim=0)
        # The fall itself makes the light uneven, so the noise is that of the quieter side.
        least = torch.maximum(_STEEP * noises[:2].amin(0), line.peak * noises[2])
        fall = high - low
        return bool(((fall > least) & (fall > _FALL * high)).float().mean() > 0.5)


@dataclass(eq=False)
class Search:
    """The search for all straight lines of light of one image.

    It has two parts. The first one looks at all pixels. When it finds no more, the second one
    leaves out those of stars and galaxies, whose light is what hides a faint trail.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise. The search changes a copy.
        amplifiers: columns of each amplifier.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.
        lines: trails that are known. Their light is measured, and the search leaves their
            pixels out. The lines that it finds go behind them.
        shadows: the edges of shadows, if there may be any.
        tried: the proposals that were fitted.
        chance: how far the ratios scatter by chance at each scale, once it was measured.
        trails: rounds that took out a trail.
        others: rounds that took out another line.
        over: whether the last round took out none.
        bare: whether the sources are left out, as in the second part.
        doubtful: the faint lines of the first part, which the second part judges again.
    """

    residual: Tensor
    weight: Tensor
    amplifiers: Amplifiers
    stars: float | None = None
    wells: Tensor | None = None
    lines: list[Line] = field(default_factory=list)
    shadows: Shadows | None = None
    tried: list[Candidate] = field(default_factory=list)
    chance: dict[Scale, float] = field(default_factory=dict)
    trails: int = 0
    others: int = 0
    over: bool = False
    bare: bool = False
    doubtful: list[Line] = field(default_factory=list)
    votes: Tensor = field(init=False)

    def begin(self) -> None:
        """Take the known lines out, and let the other pixels vote."""
        self.weight = self.weight.clone()
        for n, line in enumerate(self.lines):
            self.lines[n] = with_light(self.residual, self.weight, line)
            take_out(self.lines[n], self.weight)
        self.votes = bounded(self.residual, VOTE).mul_(self.weight)

    def goes_on(self) -> bool:
        """Whether there is another round. To be asked once after each: where the first part
        ends, this begins the second one."""
        if self.trails >= _TRAIN:
            return False
        if not self.over and self.others < _ROUNDS:
            return True
        if self.bare:
            return False
        self._leave_sources_out()
        return True

    def _leave_sources_out(self) -> None:
        self.over, self.others, self.tried, self.chance = False, 0, [], {}
        self.bare, bright = True, sources(self.votes, self.weight)
        for one in (self.weight, self.votes):
            one.masked_fill_(bright, 0.0)
        self.doubtful = [
            line
            for line in self.lines
            if line.kind not in _SURE and is_faint(line.peak, line.fwhm)
        ]

    def is_new(self, line: Line) -> bool:
        """Whether a line is none of those that are known, or a better fit of one that is not
        sure, which then goes. Another scale may have led to it."""
        same = [o for o in self.lines if same_line(line, o)]
        better = [o for o in same if o.snr >= line.snr and o not in self.doubtful]
        if better or any(o.kind in _SURE for o in same):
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
            bare=self.bare,
        )
        if kind == "peaked" and not self.bare:
            flashing = _flashes_on(self.residual, self.weight, line, self.wells)
            if flashing is not None:
                line, kind = flashing, "trail"
        line = replace(line, kind=kind)
        if self.shadows is not None:
            (line,) = self.shadows.told([line])
            kind = line.kind
        if kind == "fading" and not self.bare and is_faint(line.peak, line.fwhm):
            return  # a star may lie on its bright end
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
        going = [one for one in running if one.goes_on()]
        done = [one for one in running if one not in going]
        running = going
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
    proposed = ridges.propose([one.bare for one in searches])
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
            strips=not one.bare,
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


def is_faint(peak: float, fwhm: float) -> bool:
    """Whether a line passes for no source itself."""
    return peak * min(fwhm / (2 * BIN), 1) < _FAINT


def _with_unit_noise(total: Tensor, count: Tensor) -> tuple[Tensor, Tensor]:
    """Sums over bins, divided by their noise, and one for each bin that is half full."""
    used = (count > BIN * BIN / 2).to(total.dtype)
    return total / count.clamp_min(4.0).sqrt(), used


def _chosen(
    candidates: list[Candidate], tried: list[Candidate], *, strips: bool = True
) -> list[Candidate]:
    """The candidates worth a fit that were not tried before, the best first: those with
    light along the whole chord, then those with ``strips`` of it."""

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
        if whole(c) or (strips and c.strip > _STRIP and c.scale is not SCALES[-1])
    ]
    worth.sort(key=lambda c: (not whole(c), -c.rank))
    worth = [c for c in worth if not known(c)]
    more = [c for c in worth[_FITTED:] if not whole(c)]
    return worth[:_FITTED] + more[:_FITTED_STRIPS]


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


def measured_apart(
    residual: Tensor,
    weight: Tensor,
    lines: list[Line],
    again: list[bool],
    dim: list[bool],
) -> list[Line]:
    """Lines with the light of some of them measured again, each without that of the others.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        lines: the lines.
        again: which of them are measured again.
        dim: which of these are measured without the pixels of stars and galaxies.

    Returns:
        All lines, in their order.
    """
    rest = residual.clone()

    def add(line: Line, sign: float) -> None:
        if (light := line.light) is not None:
            place = (light.rows, light.columns)
            rest.index_put_(place, sign * light.mean, accumulate=True)

    for line in compress(lines, again):
        add(line, -1.0)
    bare = weight
    if any(dim):
        # The light of the trails is out, so it does not make a faint star a source.
        bare = weight * ~sources(bounded(rest, VOTE) * weight, weight)
    measured = []
    for line, wanted, faint in zip(lines, again, dim, strict=True):
        if wanted:
            add(line, 1.0)
            line = with_light(rest, bare if faint else weight, line)
            add(line, -1.0)
        measured.append(line)
    return measured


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
    bare: bool = False,
) -> LineKind:
    """What a fitted line of light is.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        line: the line, with its ``chord`` and ``steady``.
        amplifiers: columns of each amplifier.
        stars: width of the stars in pixels, if it is known.
        wells: ``(H, W)`` Boolean, ``True`` for full wells.
        bare: whether the pixels of all sources are left out.

    Returns:
        Its kind.
    """
    kind = _kind(residual, weight, line, amplifiers, stars, wells)
    if kind == "trail" and line.peak < _FAINT and line.chord < _BARE_CHORD:
        return "weak"
    if bare and kind == "trail":
        return kind if _stands_alone(residual, weight, line) else "weak"
    if bare and kind in ("weak", "partial", "peaked", "fading"):
        # No star brightens a part of the line here, so what counts is even light along the
        # whole chord. The fit may have lost it on the way.
        even = line.steady > 0.9 and line.support > 0.7 and line.chord > _BARE_CHORD
        even = even and (line.fwhm <= NARROW or line.snr > _BARE_SIGNAL)
        # Stray light makes wide bands, and some detectors glow along their borders.
        shape = (residual.shape[0], residual.shape[1])
        glow = line.fwhm > _WIDEST or _levelled(line) or _may_be_glow(line, shape)
        axis = aligned(line.start, line.end, line.fwhm)
        if even and not (glow or axis or follows_step(line, amplifiers)):
            alone = _stands_alone(residual, weight, line)
            return "trail" if alone and solid(residual, weight, line) > 0.5 else kind
    return kind


def _stands_alone(residual: Tensor, weight: Tensor, line: Line) -> bool:
    """Whether a line that is fainter than any source has no parallels like it."""
    clear = line.chord > _BARE_CLEAR
    if clear and prominence(residual, weight, line, others=True) > _BARE_LEAST:
        return True
    if prominence(residual, weight, line) <= _BARE_PLAIN:
        return False
    around = prominence(residual, weight, line, others=True, times=_BARE_AROUND)
    return line.chord + around > _BARE_BOTH


def _kind(
    residual: Tensor,
    weight: Tensor,
    line: Line,
    amplifiers: Amplifiers,
    stars: float | None,
    wells: Tensor | None,
) -> LineKind:
    """The kind by all that the line itself shows."""
    shape = (residual.shape[0], residual.shape[1])
    if hugs_border(line, shape):
        return "axis"
    kind = _shape_kind(line, stars, wells)
    whole = kind == "peaked" and _lit_all_along(line)
    if whole or (kind == "partial" and _no_source(line, _THIN)):
        kind = "trail" if prominence(residual, weight, line) > _PLAIN else kind
    if kind in ("peaked", "partial", "weak") and _flashes(residual, weight, line):
        star = kind == "weak" and wells is not None and through_star(wells, line)
        kind = "spike" if star else "trail"
    if kind != "trail":
        return kind
    if follows_step(line, amplifiers) or _may_be_glow(line, shape):
        return "axis"
    if _fades_from_border(line, shape) and not _cut_off(weight, line):
        return "fading"
    wide = line.fwhm > NARROW
    if solid(residual, weight, line) < (0.5 if wide else 0.35):
        return "peaked"
    # The halo of a very bright star has ridges, and they end anywhere.
    unsure = line.peak < 2 or line.stops > 0
    if unsure and prominence(residual, weight, line, others=True) < 4:
        return "peaked"
    if line.length < SHORTEST and prominence(residual, weight, line) < _CORNER_PLAIN:
        return "blob"
    return "trail"


def _shape_kind(line: Line, stars: float | None, wells: Tensor | None) -> LineKind:
    """The kind by length, width and brightness along the line."""
    wide = line.fwhm > NARROW
    # Even light from border to border is a trail at a lower signal, and on a shorter chord.
    whole = line.stops == 0 and line.steady > 0.9 and line.fwhm < _WIDEST
    # For a wide faint line the sky itself is the noise, not the photons. In a crowded field
    # sources raise the error of every segment, but the chord from border to border still
    # shows a narrow one. Fringes do not run straight that far.
    if wide:
        least = 12 if whole and line.support > 0.8 else 15
        shortest = 12 if whole and line.support > 0.9 and line.contrast < 1.5 else 25
    else:
        least, shortest = 4 if line.stops == 0 and line.chord > _CLEAR else 6, 10
    if line.snr < least or line.support < 0.6:
        return "weak"
    if line.length < max(shortest * line.fwhm, SHORTEST) and not _cuts_corner(line):
        return "blob"
    if aligned(line.start, line.end, line.fwhm) or _levelled(line):
        return "axis"
    if line.fwhm > _WIDEST:
        return "band"
    # Light that came through the air cannot be sharper than the stars.
    sharp = stars is not None and line.fwhm < 0.72 * stars
    if sharp and line.snr > 20 and line.length < 800:
        return "ray"
    if wells is not None and through_star(wells, line):
        return "spike"
    if _crosses(line) or _stops(line):
        return "trail"
    if line.contrast > 3.0:
        return "peaked"
    if wells is not None and beside_wells(wells, line):
        return "axis"
    return "trail" if short_and_even(line) else "partial"


def _levelled(line: Line) -> bool:
    """It is faint and wide, and nearly along the rows. Their offsets have taken a part of its
    light and tilted the rest, so it may be a glow along a border."""
    (xa, ya), (xb, yb) = line.start, line.end
    faint = line.fwhm > NARROW and line.peak < DIM
    return faint and abs(yb - ya) < min(_LEVEL * line.fwhm, abs(xb - xa))


def _cuts_corner(line: Line) -> bool:
    """It is short, but the whole chord has the same light. Sources near a corner do not
    reach that far, and the spikes of a star fade."""
    even = line.steady > 0.9 and line.support > 0.75 and line.contrast < _CORNER_EVEN
    long = line.fwhm <= NARROW and line.length > _CORNER * line.fwhm
    return line.stops == 0 and line.chord > _CORNER_CHORD and even and long


def _crosses(line: Line) -> bool:
    """It runs from border to border, and its light is even enough."""
    high = line.chord > _UNEVEN_CHORD
    even = (
        (line.contrast < 3.2 and line.steady > (0.45 if high else 0.7))
        or (line.contrast < 5 and line.steady > 0.7 and line.support > 0.8)
        or (high and line.steady > 0.9 and line.length > 1000)
    )
    # A line that is very bright and wide fills the votes beside it, and its chord tells
    # nothing.
    clear = line.snr > 100 and line.support > 0.9 and line.contrast < 1.5
    return line.stops == 0 and ((line.chord > _FITTED_CHORD and even) or clear)


def _lit_all_along(line: Line) -> bool:
    """It runs from border to border and has light in most places, if not as much in each."""
    lit = line.support > 0.9 or (line.support > 0.75 and line.steady > 0.45)
    return line.stops == 0 and line.chord > _FITTED_CHORD and lit


def _no_source(line: Line, times: float) -> bool:
    """It is at least so many times longer than wide, so it is no galaxy, and more than five
    degrees from the rows and the columns, so it is no spike of a star nearby."""
    return line.length > times * line.fwhm and _is_slanted(line)


def _is_slanted(line: Line) -> bool:
    """More than five degrees from the rows and from the columns."""
    (xa, ya), (xb, yb) = line.start, line.end
    across, along = sorted((abs(xb - xa), abs(yb - ya)))
    return across > _SLANTED * along


def _stops(line: Line) -> bool:
    """An end is lost in the noise, or it really stops, but the whole chord shows it. A
    bright star on it does not matter."""
    even = line.steady > 0.8 and line.support > 0.85
    if line.fwhm > NARROW:
        # The sky has faint wide ridges, and they end anywhere.
        even = even and line.stops == 1 and line.snr > 20
    elif line.stops < 2 and line.steady > 0.6 and line.support > 0.75:
        even = even or line.contrast < 10
    return line.chord > _CLEAR and even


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
    return (
        line.snr > _FLASH
        and line.fwhm <= NARROW
        and (_no_source(line, _FLASH_LONG) or _cut_off(weight, line))
        and solid(residual, weight, line) > _FLASH_SOLID
        and prominence(residual, weight, line) > _FLASH_PLAIN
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


def _flashes_on(
    residual: Tensor, weight: Tensor, line: Line, wells: Tensor | None
) -> Line | None:
    """The part of the line where a satellite that turns has several bright flashes, and light
    between them that never goes out, if it is that: the faintest places of each third of it
    are about as bright. A row of stars has gaps, a galaxy fades to its ends, and a spike away
    from its star."""
    if line.snr < _FLASH or line.fwhm > NARROW:
        return None
    lit = line.brightness > _FLASH_LEAST * line.error
    votes = torch.where(lit, 1.0, -float(len(lit)))  # no gap at all
    first, last = (int(v) for v in best_run(votes[None, :, None])[1:])
    if last - first < _FLASH_PARTS:
        return None
    # The first segment and the last one are lit in part.
    light = line.brightness[first + 1 : last - 1]
    faintest = [float(part.min()) for part in light.tensor_split(3)]
    bright = F.pad(light > _FLASH_BRIGHT * light.quantile(0.25), (1, 0)).int()
    if int((bright.diff() > 0).sum()) < _FLASH_FLASHES:
        return None
    if max(faintest) > _FLASH_EVEN * min(faintest):
        return None
    across = residual.shape[1 if line.path.steep else 0]
    core = lit_part(line, first, last, across)
    if core is None or core.length < SHORTEST:
        return None
    if wells is not None and beside_wells(wells, core):
        return None
    alone = prominence(residual, weight, core) > _FLASH_PLAIN
    return replace(core, chord=line.chord, steady=line.steady) if alone else None


def at_its_ends(line: Line, across: int, partly: bool = False) -> Line | None:
    """The line without the faint light and the stars beyond its ends, which a fit counts too:
    the run of segments with its light. One that has less than half of it counts twice.
    With ``partly`` the segment beside each end is kept if the light reaches into it."""
    light, error, peak = line.brightness, line.error, line.peak
    first, last = 0, len(light)
    for _ in range(2):
        ratio = (4 * light / peak - 2).clamp(-2, 1)
        first, last = (int(v) for v in best_run(ratio[None, :, None])[1:])
        peak = float(light[first:last].median())
    if partly:
        some = light > torch.clamp(4 * error, min=0.1 * peak)
        first -= int(first > 0 and bool(some[first - 1]))
        last += int(last < len(light) and bool(some[last]))
    return lit_part(line, first, last, across)


def lit_part(line: Line, first: int, last: int, across: int) -> Line | None:
    """The line with some of its segments only, from one to before another one."""
    places = line.places[first:last]
    lit = places[[0, -1]] / line.path.segment + torch.tensor([-0.5, 0.5])
    return lit_line(
        line.path,
        line.fwhm,
        line.brightness[first:last],
        line.error[first:last],
        places,
        (round(float(lit[0])), round(float(lit[1]))),
        across,
    )


def hugs_border(line: Line, shape: tuple[int, int]) -> bool:
    """It runs along the border of the detector, never further from it than its width."""
    return _from_border(line, shape) < max(2 * line.fwhm, 16)


def _may_be_glow(line: Line, shape: tuple[int, int]) -> bool:
    """It is faint or short, and stays near the border of the detector."""
    unsure = line.peak < DIM or line.length < SHORTEST
    return unsure and _from_border(line, shape) < _GLOW * line.fwhm


def _from_border(line: Line, shape: tuple[int, int]) -> float:
    """How far a line gets from the border of the detector."""
    rows, columns = shape
    (xa, ya), (xb, yb) = line.start, line.end
    places = ((xa + k / 8 * (xb - xa), ya + k / 8 * (yb - ya)) for k in range(9))
    return max(min(x, columns - 1 - x, y, rows - 1 - y) for x, y in places)


def follows_step(line: Line, amplifiers: Amplifiers) -> bool:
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
    if line.steady > 0.9 and line.support > 0.9:
        return False  # the rest of the chord has as much light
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
    full, inside = strip(wells, used, line.path, reach)
    return full * inside


def _stars_on(
    wells: Tensor, line: Line, reach: int = 60, half: int = 150
) -> Iterator[_Star]:
    """The full wells within ``reach`` of the line, on ``half`` rows to either side of the
    place with most of them on it. Then the same for the part of the line that has light."""
    full = _wells_beside(wells, line, reach)
    core = min(max(int(line.fwhm / 2), 2), reach)
    centre = full[:, reach - core : reach + core + 1].sum(1)
    centre = F.avg_pool1d(centre[None, None], 33, 1, 16)[0, 0]
    offset = torch.arange(-reach, reach + 1, device=full.device)
    parts = [(0, len(centre)), (line.path.first, line.path.last + 1)]
    for first, last in parts if line.stops else parts[:1]:
        if float(centre[first:last].max()) < 0.2:
            return
        place = first + int(centre[first:last].argmax())
        across = full[max(place - half, 0) : place + half + 1].sum(0)
        length = float(across.max())
        middle = float((offset * across**2).sum() / (across**2).sum())
        yield _Star(place, length, middle)


def beside_wells(wells: Tensor, line: Line) -> bool:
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
    """It passes through the middle of a saturated star, and fades away from it or is lost
    close to it: a diffraction spike. That of a giant star may do neither."""
    spike = any(_is_spike(line, star) for star in _stars_on(wells, line))
    return spike and not fills_wells(wells, line)


def _is_spike(line: Line, star: _Star) -> bool:
    """Whether :func:`through_star` holds for one star."""
    size, aside = star.length, abs(star.middle)
    middle = aside < 3 + 0.1 * size
    beside = size > _BRIGHT and aside < size / 2 and _is_slanted(line)
    if size < 6 or not (middle or beside):
        return False
    away = (line.places - star.place).abs() - size / 2
    near, far = (away > 40) & (away < 400), away > 400
    if near.sum() < 3:
        return False  # nothing beside the star, so not its spike
    if size > _GIANT and middle:
        return True
    uneven, light = line.contrast > 1.5, line.brightness
    if far.sum() < 5:
        return middle and (line.stops > 0 or uneven)
    if float(light[far].median()) < 0.6 * float(light[near].median()):
        return True
    # A faint one does not seem to fade, but it is lost before long.
    reach = max(abs(end - star.place) for end in (line.path.first, line.path.last))
    return middle and uneven and reach < _REACH * size


def solid(residual: Tensor, weight: Tensor, line: Line, parts: int = 8) -> float:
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
    place = torch.arange(-reach, reach + 1)
    zones = (
        place.abs() <= width / 2,
        (place > 1.5 * width) & (place <= 2.5 * width),
        (place < -1.5 * width) & (place >= -2.5 * width),
    )
    # A short and narrow line has fewer parts, so that each has enough pixels.
    pixels = len(values) * min(int(zone.sum()) for zone in zones)
    parts = min(parts, max(pixels // (enough + enough // 5), 1))
    core, right, left = (zone.to(values.device) for zone in zones)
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


def prominence(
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
