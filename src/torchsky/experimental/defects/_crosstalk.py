"""Crosstalk: light of one amplifier that shows on others that are read at the same time.

The amplifiers of a camera are read in step, so what leaks from one to another lands at the
same place of the readout, to the pixel, on a detector that may be far away. Where one
amplifier has its brightest pixels all others are looked at, with their rows and their
columns both ways round. A star or a defect may lie there by chance. So each place has one
vote of bounded size, however bright it is, and many must agree. What the same measure gives
at wrong places of the same exposure sets the limit.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ._background import Background, check_image, usable_pixels
from ._sky import measure_sky

if TYPE_CHECKING:
    from ._defects import Detector

# A pixel is bright if it stands so many times the noise above the sky. Cameras leave less
# than one per cent of the light, so that fainter ones show nothing elsewhere.
_BRIGHT = 30.0
# Bright pixels that are read for the search, full wells and others each.
_MOST = 12000
# Values are cut at so many times the noise, and the pixels in a square of this side vote
# together. A vote is cut at so many times its own noise.
_CUT, _SQUARE, _VOTE = 4.0, 16, 3.0
# What is wider than so many cells of so many pixels is no copy of a star and is taken off,
# and so is what a column or a row shares over a block of so many pixels.
_CELLS, _CELL, _BLOCK = 7, 8, 512
# Steps of a value in one unit of the noise: it is kept in a signed byte.
_STEPS = 15.0
# Limit of a score, in units of the scatter of the scores at wrong places.
_CLEAR = 5.5
# A trail along the rows crosses two detectors at the same place. So a third of the score of
# the light below full wells must be left without the squares on any three straight lines, so
# many squares wide. Full wells are too few for that, and no trail fills them for long: half
# of their score must be left without any one line, which may be the bleed of one star.
_LINE, _LINES = 2, ((3, 1 / 3), (1, 1 / 2))
# Wrong places that are tried for each amplifier at least.
_CONTROLS = 128
# A copy on the detector of its star does not count if it lies closer than this, in the halo.
_HALO = 150
# Squares that must agree for a fit, the strips of rows and of columns that give its errors, its
# largest number of rounds, and in units of the error the change at which it ends and the
# least value that is taken for real, of a new pair or of the change of the share with light.
_ENOUGH, _STRIPS, _ROUNDS, _STILL, _REAL = 8, 16, 20, 0.05, 3.0
# Ten times what the worst cameras leave. A larger share means that the source shows copies of
# the target, or that both show copies of a star elsewhere.
_MOST_SHARE = 0.1
# Error of the model itself, as a share of the copy, and the size of a copy that is worth
# keeping, as a share of the noise.
_MODEL, _KEPT = 0.03, 0.03
# A full well may have hardly more light than the scale shows if a pixel this close to it has
# this share of its light and is not full. On OmegaCAM such wells leave a fifth less in the
# median, and those further inside, or beside fainter pixels, all of it.
_BESIDE, _FLANK = 2, 0.6

_Name = tuple[int, int]
_Turned = tuple[bool, bool]

# Whether the rows of two amplifiers run against each other, and whether the columns do.
_TURNS: tuple[_Turned, ...] = (
    (False, False),
    (False, True),
    (True, False),
    (True, True),
)


@dataclass(frozen=True)
class Crosstalk:
    """What the light of one amplifier leaves on another one that is read at the same time.

    A pixel whose light above the sky is ``l`` leaves ``slope * l + bend * l**2`` at the same
    place of the other amplifier. A full well leaves ``full``, however much light it got: it
    is more than ``l`` tells, because the scale of the data often ends before the well does.

    Args:
        source: the detector that the light fell on and its amplifier, counted from zero.
        target: the detector and the amplifier that show a copy of it.
        turned: whether the rows of the two amplifiers run against each other, and whether
            the columns do.
        slope: the share of the light that is left. It may be negative.
        bend: how much this share changes per unit of the data.
        full: what a full well leaves, in the unit of the data. If ``None``, the slope and
            the bend hold for its value too.
        slope_error: standard error of the slope. It is infinite if the slope is not known,
            and zero for one that is not to change.
        full_error: the same for ``full``.
    """

    source: tuple[int, int]
    target: tuple[int, int]
    turned: tuple[bool, bool]
    slope: float
    bend: float = 0.0
    full: float | None = None
    slope_error: float = 0.0
    full_error: float = 0.0


@dataclass(frozen=True, eq=False)
class CrosstalkLight:
    """What crosstalk adds to the pixels of one detector, in the unit of the data.

    Args:
        rows: ``(N,)`` rows of the pixels. Each pixel is there once.
        columns: ``(N,)`` their columns.
        mean: ``(N,)`` what is added to each. It may be negative.
        variance: ``(N,)`` how uncertain that is.
    """

    rows: Tensor
    columns: Tensor
    mean: Tensor
    variance: Tensor

    def divided_by(self, flat: Tensor) -> CrosstalkLight:
        """The same for the image after its division by a flat field, ``(H, W)``."""
        inverse = 1 / flat[self.rows, self.columns].to(self.mean.dtype)
        inverse = torch.where(torch.isfinite(inverse), inverse, 0.0)
        mean, variance = self.mean * inverse, self.variance * inverse**2
        return replace(self, mean=mean, variance=variance)


@torch.no_grad()
def measure_crosstalk(
    images: Sequence[Tensor],
    detectors: Sequence[Detector],
    *,
    masks: Sequence[Tensor] | None = None,
    known: Iterable[Crosstalk] = (),
    executor: Executor | None = None,
) -> tuple[Crosstalk, ...]:
    """Find the amplifiers that show light of others, and measure how much, on one exposure.

    Crosstalk belongs to the camera, and changes only when its electronics do. An exposure
    with many full wells shows faint pairs that others do not, so measure it on a few, and
    give what each has found to the next as ``known``.

    Args:
        images: ``(H, W)`` image of each detector without its bias, best before it is divided
            by the flat field: what is copied is the signal as it was read. Give all that are
            read together, or two copies of a star elsewhere may pass for a pair.
        detectors: what is known of each. All amplifiers must have the same size.
        masks: ``(H, W)`` Boolean for each, ``True`` for the values to use. Leave full wells
            in: they give the most.
        known: pairs from earlier exposures of the same camera. They are measured again,
            however faint they are here, and the mean of all measures is given, each by its
            error. A pair with infinite errors asks for a first measure. One of which an
            amplifier is dead here stays as it is.
        executor: runs the detectors side by side if it is given, for example a
            ``ThreadPoolExecutor``.

    Returns:
        One entry for each pair of amplifiers, in the order of the targets.

    Raises:
        ValueError: if the lists differ in length, if the amplifiers differ in size, or if a
            known pair names an amplifier that is not there.
    """
    views = _views(images, detectors, masks)
    pairs = {(pair.source, pair.target): pair for pair in known}
    _check(views, pairs.values())
    if len({view.shape(i) for view in views for i in range(len(view.spans))}) > 1:
        raise ValueError("all amplifiers must have the same number of rows and columns")
    apply: Callable[..., Iterable[Any]] = map if executor is None else executor.map
    looks = list(apply(_look, views))
    sides = {side.name: side for own, _ in looks for side in own}
    votes = [own for _, own in looks]
    del looks
    turns = _search(list(sides.values()), votes, apply)
    turns |= {names: pair.turned for names, pair in pairs.items()}
    sources: dict[int, dict[_Side, list[tuple[_Side, _Turned]]]] = {}
    for (source, target), turned in sorted(turns.items()):
        targets = sources.setdefault(target[0], {})
        targets.setdefault(sides[target], []).append((sides[source], turned))
    fits = apply(lambda number: _fits(views[number], sources[number]), sources)
    for pair in itertools.chain(*fits):
        names = (pair.source, pair.target)
        if names in pairs:
            pairs[names] = _mean(pairs[names], pair)
        elif _confirmed(pair):
            pairs[names] = pair
    return tuple(sorted(pairs.values(), key=lambda pair: (pair.target, pair.source)))


@torch.no_grad()
def crosstalk_light(
    images: Sequence[Tensor],
    detectors: Sequence[Detector],
    crosstalk: Iterable[Crosstalk],
    *,
    masks: Sequence[Tensor] | None = None,
    executor: Executor | None = None,
) -> list[CrosstalkLight | None]:
    """What crosstalk adds to the detectors of an exposure.

    Args:
        images: ``(H, W)`` image of each detector, as for :func:`measure_crosstalk`.
        detectors: what is known of each.
        crosstalk: the pairs, from :func:`measure_crosstalk` or from a table of the camera.
            What has an infinite error is not known, and adds nothing.
        masks: ``(H, W)`` Boolean for each, ``True`` for the values to use. Leave full wells
            in: they give the brightest copies.
        executor: runs the detectors side by side if it is given.

    Returns:
        One entry per detector, to be given to :func:`find_defects`. It is ``None`` where
        nothing is added.

    Raises:
        ValueError: if the lists differ in length, or if a pair names an amplifier that is not
            there or two that differ in size.
    """
    views, pairs = _views(images, detectors, masks), tuple(map(_known, crosstalk))
    _check(views, pairs)
    apply: Callable[..., Iterable[Any]] = map if executor is None else executor.map
    used = sorted({name[0] for pair in pairs for name in (pair.source, pair.target)})
    noise = dict(zip(used, apply(lambda n: _typical_noise(views[n]), used)))
    leaking: dict[int, list[Crosstalk]] = {}
    for pair in pairs:
        leaking.setdefault(pair.source[0], []).append(pair)

    def copies(source: int) -> list[tuple[int, tuple[Tensor, ...]]]:
        return _copies(views, leaking[source], noise)

    parts: dict[int, list[tuple[Tensor, ...]]] = {}
    for target, part in itertools.chain(*apply(copies, leaking)):
        parts.setdefault(target, []).append(part)
    lights: list[CrosstalkLight | None] = [None] * len(views)
    sums = apply(lambda target: _sum(views[target], parts[target]), parts)
    for target, light in zip(parts, sums, strict=True):
        lights[target] = light
    return lights


def _known(pair: Crosstalk) -> Crosstalk:
    """The pair without what is not known of it."""
    if math.isinf(pair.slope_error):
        pair = replace(pair, slope=0.0, bend=0.0, slope_error=0.0)
    if math.isinf(pair.full_error):
        pair = replace(pair, full=None, full_error=0.0)
    return pair


@torch.no_grad()
def _typical_noise(view: _View) -> float:
    return view.background.typical_noise()


@torch.no_grad()
def _copies(
    views: Sequence[_View], pairs: Sequence[Crosstalk], noise: Mapping[int, float]
) -> list[tuple[int, tuple[Tensor, ...]]]:
    """What the pairs of one source add: the detector, and rows, columns, mean and variance."""
    view = views[pairs[0].source[0]]
    # The faintest light that leaves something worth keeping on one of the targets.
    faintest = _KEPT * min(
        noise[pair.target[0]] / max(abs(pair.slope), 1e-9) for pair in pairs
    )
    light, full = view.light(), view.full()
    sides = view.sides(light, (light > faintest) | full, full)
    copies = []
    for pair in pairs:
        side, (target, amplifier) = sides[pair.source[1]], pair.target
        rows, columns = side.copies(pair.turned)
        columns = columns + views[target].spans[amplifier][0]
        copies.append((target, (rows, columns, *_copy(pair, side))))
    return copies


@torch.no_grad()
def _sum(view: _View, parts: Sequence[tuple[Tensor, ...]]) -> CrosstalkLight | None:
    """All that is added to one detector. Two stars may leave a copy on the same pixel."""
    rows, columns, mean, variance = map(torch.cat, zip(*parts, strict=True))
    width = view.image.shape[1]
    place, member = torch.unique(rows * width + columns, return_inverse=True)
    rows, columns = place // width, place % width
    mean = mean.new_zeros(len(place)).index_add_(0, member, mean)
    variance = variance.new_zeros(len(place)).index_add_(0, member, variance)
    kept = mean.abs() > _KEPT * view.background.noise()[rows, columns]
    if not kept.any():
        return None
    return CrosstalkLight(rows[kept], columns[kept], mean[kept], variance[kept])


def _copy(pair: Crosstalk, side: _Side) -> tuple[Tensor, Tensor]:
    """What the pixels of an amplifier leave on the other one, and the variance of that."""
    mean = side.light * (pair.slope + pair.bend * side.light)
    variance = (side.light * pair.slope_error) ** 2
    if pair.full is not None:
        more = pair.full - mean
        mean = mean + side.full * more
        variance = torch.where(side.full == 1, pair.full_error**2, variance)
        variance = variance + (side.unsure * more) ** 2
    return mean, variance + (_MODEL * mean) ** 2


def _confirmed(pair: Crosstalk) -> bool:
    """Whether the fit tells what a pair leaves from nothing. A copy of a copy is found by the
    search too, and explained by the others in the fit."""
    share = abs(pair.slope) > _REAL * pair.slope_error
    return share or abs(pair.full or 0.0) > _REAL * pair.full_error


def _mean(one: Crosstalk, two: Crosstalk) -> Crosstalk:
    """The mean of two measures of a pair, each by its error."""

    def share(first: float, second: float) -> float:
        """Weight of the first by the two errors."""
        if first == 0 or math.isinf(second):
            return 1.0
        return 0.0 if math.isinf(first) else second**2 / (first**2 + second**2)

    # One share for the slope and the bend, so that the curve is the mean of the two curves.
    a = share(one.slope_error, two.slope_error)
    slope = a * one.slope + (1 - a) * two.slope
    bend = a * one.bend + (1 - a) * two.bend
    error = math.sqrt(a) * one.slope_error if a else two.slope_error
    result = replace(one, slope=slope, bend=bend, slope_error=error)
    if one.full is None or two.full is None:
        both = one if two.full is None else two
        return replace(result, full=both.full, full_error=both.full_error)
    a = share(one.full_error, two.full_error)
    full = a * one.full + (1 - a) * two.full
    error = math.sqrt(a) * one.full_error if a else two.full_error
    return replace(result, full=full, full_error=error)


# ------------------------------------------------------------------ one detector
@dataclass(frozen=True, eq=False)
class _View:
    """The image of one detector, and what is only worked out if it is asked for."""

    number: int
    image: Tensor
    mask: Tensor | None
    detector: Detector

    @cached_property
    def data(self) -> Tensor:
        return self.image.to(torch.float32).contiguous()

    @cached_property
    def spans(self) -> tuple[tuple[int, int], ...]:
        return self.detector.spans(self.image.shape[1])

    @cached_property
    def usable(self) -> tuple[Tensor, Tensor]:
        """The values that can be used, and the full wells among them."""
        gain, limit = self.detector.gain, self.detector.saturation
        return usable_pixels(self.data, self.mask, self.spans, gain, limit)

    @cached_property
    def sky(self) -> tuple[Background, Tensor]:
        """The sky, and which values can be compared with it."""
        return measure_sky(self.data, *self.usable, self.spans)

    @property
    def background(self) -> Background:
        return self.sky[0]

    @property
    def good(self) -> Tensor:
        return self.sky[1]

    def shape(self, amplifier: int) -> tuple[int, int]:
        first, last = self.spans[amplifier]
        return self.image.shape[0], last - first

    def light(self) -> Tensor:
        """Light above the sky, zero where there is no value."""
        light = self.data - self.background.level()
        return light.masked_fill_(~self.good, 0.0)

    def full(self) -> Tensor:
        """The full wells."""
        return self.good & self.usable[1]

    def sides(self, light: Tensor, wanted: Tensor, full: Tensor) -> list[_Side]:
        """The wanted pixels of each amplifier."""
        height, width = light.shape
        sides = []
        for number, (first, last) in enumerate(self.spans):
            rows, columns = torch.nonzero(wanted[:, first:last], as_tuple=True)
            here = (rows, columns + first)
            own, share = light[here], full[here].to(light.dtype)
            # The brightest pixel close by, in the same row or column, that is not full.
            beside = torch.zeros_like(own)
            for i in range(-_BESIDE, _BESIDE + 1):
                for place in (
                    ((here[0] + i).clamp(0, height - 1), here[1]),
                    (here[0], (here[1] + i).clamp(0, width - 1)),
                ):
                    near = light[place].masked_fill_(full[place], 0.0)
                    beside = torch.maximum(beside, near)
            # The charge of a full well runs along its column.
            ends = [(rows + i).clamp(0, height - 1) for i in (-1, 1)]
            share = share * sum(full[row, here[1]].to(own.dtype) for row in ends) / 2
            unsure = full[here] & ((share < 1) | (beside > _FLANK * own))
            sharp = own - _around(light[:, first:last])[rows, columns]
            name, shape = (self.number, number), self.shape(number)
            pixels = (rows, columns, own, sharp, share, 0.5 * unsure)
            sides.append(_Side(name, shape, first, *pixels))
        return sides


def _views(
    images: Sequence[Tensor],
    detectors: Sequence[Detector],
    masks: Sequence[Tensor] | None,
) -> list[_View]:
    given = [None] * len(images) if masks is None else masks
    if not len(images) == len(detectors) == len(given):
        raise ValueError("images, detectors and masks must have the same length")
    for image, mask in zip(images, given, strict=True):
        check_image(image, mask)
    parts = zip(images, given, detectors, strict=True)
    return [_View(number, *part) for number, part in enumerate(parts)]


def _check(views: Sequence[_View], pairs: Iterable[Crosstalk]) -> None:
    for pair in pairs:
        for number, amplifier in (pair.source, pair.target):
            known = 0 <= number < len(views)
            if not (known and 0 <= amplifier < len(views[number].spans)):
                raise ValueError(
                    f"there is no amplifier {(number, amplifier)} on this exposure"
                )
        one, two = (views[n].shape(a) for n, a in (pair.source, pair.target))
        if one != two:
            raise ValueError(
                f"amplifiers {pair.source} and {pair.target} differ in size"
            )


@dataclass(frozen=True, eq=False)
class _Side:
    """The bright pixels of one amplifier.

    Args:
        name: detector and amplifier.
        shape: rows and columns.
        first: its first column on the detector.
        rows: ``(N,)`` rows of the pixels.
        columns: ``(N,)`` their columns, counted on the amplifier.
        light: ``(N,)`` light above the sky, in the unit of the data.
        sharp: ``(N,)`` the same less the mean of the light around the pixel.
        full: ``(N,)`` one for full wells, a half for those at the ends of a bleed, zero for
            others. It is where the pixel stands between what its light would leave and what a
            full well leaves.
        unsure: ``(N,)`` how uncertain that is: a half for full wells that may have had any
            light above the end of the scale, zero for others.
    """

    name: _Name
    shape: tuple[int, int]
    first: int
    rows: Tensor
    columns: Tensor
    light: Tensor
    sharp: Tensor
    full: Tensor
    unsure: Tensor

    def some(self, which: Tensor) -> _Side:
        """The same amplifier with some of the pixels."""
        return replace(
            self,
            rows=self.rows[which],
            columns=self.columns[which],
            light=self.light[which],
            sharp=self.sharp[which],
            full=self.full[which],
            unsure=self.unsure[which],
        )

    def copies(
        self, turned: _Turned, shift: tuple[int, int] = (0, 0)
    ) -> tuple[Tensor, Tensor]:
        """Rows and columns of the pixels on another amplifier."""
        (height, width), (up, across) = self.shape, turned
        rows = height - 1 - self.rows if up else self.rows
        columns = width - 1 - self.columns if across else self.columns
        return (rows + shift[0]) % height, (columns + shift[1]) % width

    def beside(self, rows: Tensor, columns: Tensor, first: Tensor | int) -> Tensor:
        """Whether the copies lie in the halo of their star, on an amplifier that begins at
        the column ``first`` of the same detector."""
        aside = first + columns - self.first - self.columns
        return (aside.abs() < _HALO) & ((rows - self.rows).abs() < _HALO)

    def squares(self) -> tuple[Tensor, Tensor]:
        """The squares that hold the pixels, ``(S, 2)`` rows and columns in units of their
        side, and the number of the one that holds each pixel."""
        places = torch.stack((self.rows, self.columns), 1) // _SQUARE
        used, member = torch.unique(places, dim=0, return_inverse=True)
        return used, member


@torch.no_grad()
def _look(view: _View) -> tuple[list[_Side], list[Tensor]]:
    """The amplifiers of one detector, and the votes of each on the light of the others."""
    light, full = view.light(), view.full()
    residual = light / view.background.noise()
    bright = (residual > _BRIGHT) | full
    residual.masked_fill_(full, 0.0)  # it hides what is added to it
    votes = [_votes(residual[:, first:last]) for first, last in view.spans]
    # A bright pixel with fewer than two others beside it is a glitch, not light.
    crowd = F.avg_pool2d(bright[None].to(light.dtype), 3, 1, 1)[0] * 9
    return view.sides(light, bright & (crowd > 2.5), full), votes


def _votes(residual: Tensor) -> Tensor:
    """The values of an amplifier, cut, without all that is too wide or too long for the copy
    of a star, as signed bytes."""
    left = residual.clamp(-_CUT, _CUT)
    left = left - _around(left)
    for axis in (0, 1):
        # A column that stands off would vote all along the bleed of a star.
        blocks = max(round(left.shape[axis] / _BLOCK), 1)
        parts = left.tensor_split(blocks, axis)
        left = torch.cat([part - part.mean(axis, keepdim=True) for part in parts], axis)
    return (left * _STEPS).round_().clamp_(-127, 127).to(torch.int8).flatten()


def _around(image: Tensor) -> Tensor:
    """Mean of the values within some 28 pixels."""
    wide = F.interpolate(_smooth(_cells(image)), scale_factor=_CELL, mode="nearest")
    return wide[0, 0, : image.shape[0], : image.shape[1]]


def _cells(image: Tensor) -> Tensor:
    """Mean of the values in each cell, ``(1, 1, GY, GX)``."""
    image = image[None, None]
    return F.avg_pool2d(image, _CELL, ceil_mode=True, count_include_pad=False)


def _smooth(cells: Tensor) -> Tensor:
    """Mean of the cells around each cell."""
    return F.avg_pool2d(cells, _CELLS, 1, _CELLS // 2, count_include_pad=False)


# ------------------------------------------------------------------ all pairs
def _search(
    sides: Sequence[_Side],
    votes: list[list[Tensor]],
    apply: Callable[..., Iterable[Any]],
) -> dict[tuple[_Name, _Name], _Turned]:
    """The pairs of amplifiers of which one shows the light of the other, and how they are
    turned against each other."""
    if len(sides) < 2:
        return {}
    ballots = torch.stack(list(itertools.chain(*votes)))
    votes.clear()
    clear = _significance(sides, ballots, apply)
    found: dict[tuple[_Name, _Name], tuple[float, _Turned]] = {}
    for t, kind, s, i in torch.nonzero(clear.abs() > _CLEAR).tolist():
        source, target, turned = sides[s], sides[t], _TURNS[i]
        voters = _Voters.of(source, kind)
        own = voters.votes(ballots[t : t + 1], [target], turned)[0]
        best, names = abs(float(clear[t, kind, s, i])), (source.name, target.name)
        if best > found.get(names, (0.0,))[0] and not _on_lines(own, voters, kind):
            found[names] = (best, turned)
    return {names: turned for names, (_, turned) in found.items()}


def _significance(
    sides: Sequence[_Side], ballots: Tensor, apply: Callable[..., Iterable[Any]]
) -> Tensor:
    """The scores of all pairs in units of the scatter that they have at wrong places of the
    same target: ``(targets, 2, sources, turns)``, first for the light below full wells."""
    count, (height, width) = len(sides), sides[0].shape
    wrong = math.ceil(_CONTROLS / ((count - 1) * len(_TURNS)))
    shifts = [
        (i * height // (wrong + 1), i * width // (wrong + 1)) for i in range(wrong + 1)
    ]

    @torch.no_grad()
    def scores(source: _Side) -> Tensor:
        voters = [_Voters.of(source, kind) for kind in (0, 1)]
        return torch.stack(
            [
                _score(some.votes(ballots, sides, turned, shift))
                for some in voters
                for turned in _TURNS
                for shift in shifts
            ]
        ).view(2, len(_TURNS), len(shifts), count)

    # Targets, kinds of pixels, sources, turns, places.
    result = torch.stack(list(apply(scores, sides))).permute(4, 1, 0, 2, 3)
    chance = result[..., 1:].flatten(2)
    middle = chance.nanmean(2, keepdim=True)
    spread = (chance - middle).square().nanmean(2, keepdim=True).sqrt()
    clear = (result[..., 0].flatten(2) - middle) / spread.clamp_min(1.0)
    return torch.nan_to_num(clear).view(result.shape[:-1])


def _score(votes: Tensor) -> Tensor:
    """The sum of all votes over the root of the sum of their squares, ``NaN`` if there is
    none.

    If each vote is as often positive as negative, chance makes this larger than ``x`` with a
    probability below ``2 exp(-x**2 / 2)``, whatever the size of the votes: a few loud ones
    raise both.
    """
    return votes.sum(-1) / votes.square().sum(-1).sqrt()


def _on_lines(votes: Tensor, voters: _Voters, kind: int) -> bool:
    """Whether a score comes from the squares on a few straight lines."""
    votes, squares = votes.cpu(), voters.squares.cpu().to(torch.float32)
    score = _score(votes)
    length = math.hypot(*(voters.side.shape[i] / _SQUARE for i in (0, 1)))
    # Over half the length, half a step of the angle moves a line by a quarter of its width.
    angle = torch.arange(0, math.pi, _LINE / length)
    across = squares @ torch.stack((angle.cos(), angle.sin()))
    strip = (2 * (across - across.min()) / _LINE).long()  # half as wide as a line
    count = int(strip.max()) + 2
    member = strip + count * torch.arange(len(angle))
    lines, left = _LINES[kind]
    for _ in range(lines):
        halves = votes.new_zeros(len(angle) * count)
        halves.index_add_(0, member.flatten(), votes.repeat_interleave(len(angle)))
        halves = halves.view(len(angle), count) * score.sign()
        best = int((halves[:, 1:] + halves[:, :-1]).argmax())
        turn, first = divmod(best, count - 1)
        votes = votes * ((strip[:, turn] - first - 0.5).abs() > 0.6)
    return not float(_score(votes) / score) > left


@dataclass(frozen=True, eq=False)
class _Voters:
    """The pixels of one amplifier whose copies are looked for on the others.

    Args:
        side: the amplifier with these pixels only.
        weight: ``(N,)`` what each says about its square.
        squares: ``(S, 2)`` rows and columns of the squares, in units of their side.
        member: ``(N,)`` the square of each pixel.
    """

    side: _Side
    weight: Tensor
    squares: Tensor
    member: Tensor

    @staticmethod
    def of(side: _Side, kind: int) -> _Voters:
        """The full wells if ``kind`` is one, the brightest of the other pixels if not."""
        pixels = torch.nonzero(side.full == kind)[:, 0]
        if len(pixels) > _MOST and kind:
            pixels = pixels[:: math.ceil(len(pixels) / _MOST)]  # they are all alike
        elif len(pixels) > _MOST:
            pixels = pixels[side.light[pixels].topk(_MOST).indices]
        side = side.some(pixels)
        weight = torch.ones_like(side.light)
        if not kind and len(pixels):
            weight = side.sharp / side.sharp.abs().max()
        return _Voters(side, weight, *side.squares())

    def votes(
        self,
        ballots: Tensor,
        targets: Sequence[_Side],
        turned: _Turned,
        shift: tuple[int, int] = (0, 0),
    ) -> Tensor:
        """The votes of all squares on each of the targets, ``(T, S)``, zero on the amplifier
        itself and where a copy would lie in the halo of its own star."""

        def column(values: list[int] | list[bool]) -> Tensor:
            return torch.tensor(values, device=ballots.device)[:, None]

        rows, columns = self.side.copies(turned, shift)
        same = column([side.name[0] == self.side.name[0] for side in targets])
        own = column([side.name == self.side.name for side in targets])
        first = column([side.first for side in targets])
        near = own | (same & self.side.beside(rows, columns, first))
        weight = self.weight * ~near
        here = ballots[:, rows * self.side.shape[1] + columns] * weight
        total, size = weight.new_zeros(2, len(targets), len(self.squares))
        total.index_add_(1, self.member, here)
        size.index_add_(1, self.member, weight**2)
        votes = total / (_STEPS * size.sqrt().clamp_min(1e-6))
        return votes.clamp_(-_VOTE, _VOTE)


# ------------------------------------------------------------------ one target
@torch.no_grad()
def _fits(
    view: _View, sources: Mapping[_Side, Sequence[tuple[_Side, _Turned]]]
) -> list[Crosstalk]:
    """All pairs of the targets on one detector."""
    good, light = view.good & ~view.full(), view.light()
    noise, pairs = view.background.noise(), []
    for target, own in sources.items():
        columns = slice(target.first, target.first + target.shape[1])
        maps = [part[:, columns].contiguous() for part in (light, good, noise)]
        pairs += _fit(target, own, *maps)
    return pairs


def _fit(
    target: _Side,
    sources: Sequence[tuple[_Side, _Turned]],
    light: Tensor,
    good: Tensor,
    noise: Tensor,
) -> list[Crosstalk]:
    """All pairs of one target, measured one after the other, each without the copies of the
    others, until nothing changes."""
    # A copy may be bright enough to pass for a star of its amplifier. What it seems to leave
    # lies where the star itself leaves something, so there only the brightest source counts.
    brightest = torch.zeros_like(light)
    for side, turned in sources:
        place = side.copies(turned)
        brightest[place] = brightest[place].maximum(side.light)
    maps = (good, noise, brightest)
    parts = [_Part(side, turned, target, *maps) for side, turned in sources]
    rest = light.masked_fill(~good, 0.0)
    for part in parts:
        part.start(rest)
    parts = [part for part in parts if any(part.use)]
    cut = _CUT * noise
    for _ in range(_ROUNDS):
        moved = 0.0
        for part in parts:
            near = (good & (rest.abs() < cut)).to(rest.dtype)
            moved = max(moved, part.solve(rest, near))
        if moved < _STILL:
            break
    pairs = [part.result() for part in parts]
    return [pair for pair in pairs if abs(pair.slope) < _MOST_SHARE]


class _Part:
    """What the bright pixels of one source leave on the target.

    It is a sum of three terms: a share of the light, a share of its square, and a constant for
    full wells. The mean around each pixel is taken off the data and off the terms alike, so
    that no halo or level of the target enters. Values that lie further from the model than the
    cut are left out, at the copies and around them: a star of the target hides what is there.
    So wells that are full all around tell nothing: what they leave is a part of the sky.
    """

    def __init__(
        self,
        side: _Side,
        turned: _Turned,
        target: _Side,
        good: Tensor,
        noise: Tensor,
        brightest: Tensor,
    ) -> None:
        rows, columns = side.copies(turned)
        use = good[rows, columns] & (side.full != 0.5)
        if side.name[0] == target.name[0]:
            use = use & ~side.beside(rows, columns, target.first)
        side, rows, columns = side.some(use), rows[use], columns[use]
        self.names, self.turned = (side.name, target.name), turned
        self.place = rows * side.shape[1] + columns
        self.member = side.squares()[1]
        # Strips of rows and of columns: a star lies in few of them, and so does its bleed.
        places = zip((side.rows, side.columns), side.shape, strict=True)
        self.strips = [place * _STRIPS // size for place, size in places]
        self.scale = float(side.light.max()) if len(rows) else 1.0
        light = side.light / self.scale * (1 - side.full)
        self.terms = torch.stack((light, light**2, side.full))
        fainter = side.light < brightest[rows, columns]
        self.noise = noise[rows, columns].masked_fill_(fainter, torch.inf)
        # The cell of each copy, and how much of the mean of the cell is due to one pixel.
        (height, width), down, across = side.shape, rows // _CELL, columns // _CELL
        self.cell = down * math.ceil(width / _CELL) + across
        tall, wide = height - _CELL * down, width - _CELL * across
        self.part = 1.0 / (tall.clamp_max(_CELL) * wide.clamp_max(_CELL))
        # Whether enough is seen of the light below full wells, and of full wells.
        self.use = [False, False]
        self.values, self.errors = torch.zeros(2, 3, dtype=torch.float64)

    def _set(self, values: Tensor, rest: Tensor) -> None:
        """New values, and the ``rest`` of the target with the old copy but without the new."""
        change = (self.values - values).to(self.terms) @ self.terms
        rest.view(-1).index_add_(0, self.place, change)
        self.values = values

    def start(self, rest: Tensor) -> None:
        """The slope and the full wells that the squares agree on."""
        here, values = rest.flatten()[self.place] / self.noise, self.values.clone()
        for kind, i in enumerate((0, 2)):
            term = self.terms[i] / self.noise
            use = term != 0
            if use.any():
                slope, agree = _agreed(term[use], here[use], self.member[use])
                if agree >= _ENOUGH:
                    self.use[kind], values[i] = True, slope
        self._set(values, rest)

    def solve(self, rest: Tensor, near: Tensor) -> float:
        """Least squares on the values that are ``near`` the model, and by how many times its
        error a term has changed at most."""
        here, share = near.flatten()[self.place], _smooth(_cells(near)).clamp_min(1e-6)
        level = _smooth(_cells(near * rest)) / share
        cells = share.new_zeros(len(self.terms), share.numel())
        cells.index_add_(1, self.cell, here * self.part * self.terms)
        around = _smooth(cells.view(-1, *share.shape[1:])) / share
        terms = self.terms - around.flatten(1)[:, self.cell]
        seen = rest.flatten()[self.place] - level.flatten()[self.cell]
        seen = seen + self.values.to(terms) @ terms
        weight, (slope, full) = here / self.noise**2, self.use
        values, errors = self._solve(terms, seen, weight, [slope, slope, full])
        if abs(values[1]) < _REAL * errors[1]:
            values, errors = self._solve(terms, seen, weight, [slope, False, full])
        change = (values - self.values).abs() / errors
        self._set(values, rest)
        self.errors = errors
        return float(change[errors > 0].amax())

    def _solve(
        self, terms: Tensor, seen: Tensor, weight: Tensor, use: list[bool]
    ) -> tuple[Tensor, Tensor]:
        terms = terms[torch.tensor(use, device=seen.device)]
        count = len(terms)
        # Normal equations of each strip, the right side last.
        products = weight * terms * torch.cat((terms, seen[None]))[:, None]
        values, errors = torch.zeros(2, 3, dtype=torch.float64)
        for strip in self.strips:
            sums = products.new_zeros(count + 1, count, _STRIPS)
            sums = sums.index_add_(2, strip, products).cpu().double().movedim(2, 0)
            total = sums.sum(0)
            values[use] = _least_squares(total)
            # The error is what it changes to leave out each strip in turn, or more if there is
            # more noise than that.
            change = _least_squares(total - sums) - values[use]
            least = torch.linalg.pinv(total[:-1], hermitian=True).diagonal()
            error = change.square().sum(0).maximum(least).sqrt()
            error[least == 0] = torch.inf  # nothing tells of this term
            errors[use] = errors[use].maximum(error)
        return values, errors

    def result(self) -> Crosstalk:
        slope, bend, full = self.values.tolist()
        slope_error, _, full_error = self.errors.tolist()
        source, target = self.names
        return Crosstalk(
            source,
            target,
            self.turned,
            slope / self.scale,
            bend / self.scale**2,
            full if self.use[1] else None,
            slope_error / self.scale if self.use[0] else math.inf,
            full_error,
        )


def _least_squares(sums: Tensor) -> Tensor:
    """The solution of normal equations ``(..., K + 1, K)`` with their right side last."""
    inverse = torch.linalg.pinv(sums[..., :-1, :], hermitian=True)
    return (inverse @ sums[..., -1:, :].mT)[..., 0]


def _agreed(term: Tensor, value: Tensor, square: Tensor) -> tuple[float, float]:
    """The factor that leaves the least of the values once each residual is cut, and how many
    squares agree with it. Unlike a median, it holds even if stars of the target hide most of
    the copies, and unlike a step by step fit it does not depend on where it begins.

    A pixel is within the cut for a range of factors. So the pixels that are not cut change
    only at the ends of these ranges, and once they are sorted all sums are known there.
    """
    term, value = term.cpu().double(), value.cpu().double()
    square = square.cpu()
    weight = 1 / torch.bincount(square)[square]  # each square counts as one
    ends = torch.cat(((value - _CUT) / term, (value + _CUT) / term))
    parts = torch.stack(
        (weight, weight * term**2, weight * term * value, weight * (value**2 - _CUT**2))
    )
    parts = torch.cat((parts, -parts), 1)[:, ends.argsort()].cumsum(1)
    parts = parts[:, parts[0] > 0.5 * float(weight.min())]  # where there are any
    agree, size, mixed, rest = parts
    best = int((rest - mixed**2 / size).argmin())
    return float(mixed[best] / size[best]), float(agree[best])
