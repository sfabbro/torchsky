"""A learned prior: one small network that turns any record into a sky.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Use.** The prior goes where every prior of :mod:`torchsky.experimental.record` goes::

    sky = infer(gather(exposures, target), Learned())

It takes any number of bands, of one or several telescopes, and gives the blurred sky of
each with its variance. A band whose exposures are all masked is predicted from the others.
Everything comes from the sums of the record, so the cost does not grow with the number of
exposures. For sources with a signal-to-noise ratio above about fifty, repeat the line
about its own result, because the first sums hold their light to about 1% only::

    sky = infer(gather(exposures, target, sky=sky), Learned())

**How it works.**

1. The maps of the record are summed four by four into a tree, until one cell covers the
   whole map. A blurry band has no use for the finest cells: it enters where at least four
   still lie across its blur, and the finer cells of sharper bands go on hearing it. From
   the coarsest level on, the network (:class:`Rule`) reads what the data of a level add to
   the sky found so far, and predicts two Gaussian priors for every band:
   one for a quiet sky, and one for a cell with something in it. The data update both
   exactly, and the data of all bands together decide between them. The sky has no preferred
   direction, so the coarse levels are read from four sides, and averaged.
2. After each update a band hears what the others say of it, through kinds of spectra that
   are learned too. The spectra of galaxies slide with the redshift, by the same step in the
   log of the wavelength for every band; those of stars, dust and nebulae stay in place.
   The light in all bands says how likely every kind is at every redshift, and each of them
   gives its guess of the band. A cell also hears the colours of the coarser one that holds
   it. The light of a blurry band is spread over the cells as the sharper bands say. A band
   keeps its own colour from level to level, so an emission line or a star among dust can
   differ from what the others tell. A band without data at a place has no word of its own
   there: where the sky is not quiet, it may be as far from the coarser cell as the others
   tell.
3. The last solve (:class:`~torchsky.experimental.record.Around`) compares this sky with
   the data through the blur of every exposure, with the photon noise of the light found.
   Bands on wider cells, whose blur is many times that of the sharpest, have another one
   (:func:`through_blur`): the sharper bands tell where their light is, without their own
   exposures, and one linear system corrects it through their own blur.
4. A second network (:class:`Sure`) says how much of this last step to take in every cell.
5. A third network (:class:`Squares`) says how wrong every cell is, and the mean light of
   squares of 2, 4, 8 ... cells. From this follows how far cells share their errors, and so
   the error of any sum over the sky
   (:meth:`Sky.sum <torchsky.experimental.record.Sky.sum>`).

The weights are the same for every place, scale, band and telescope. What tells bands apart
is a short description of the instrument: wavelength, width of the filter, blur and noise.
So the network also takes filters and telescopes that it was not trained on. One that is
further out than any in the training is described to it as the nearest that it knows.

**What it needs.** Exposures in MJy/sr, because the prior compares bands; a background of
about zero; and :attr:`Exposure.photon <torchsky.experimental.record.Exposure>`, the variance
that a unit of light adds. An exposure whose band is not one of the ``FILTERS`` says its
wavelength in ``Exposure.passband``. The cells of the target should be about 0.3 times as
wide as the sharpest blur (full width at half maximum), as in the training.

**Gradients** pass from the sky and the variance of its cells to the values, the variances
and ``photon`` of the exposures. They take about 4 kB of memory per cell and band. None is
given for a blur: a record keeps only the ways in which the blurs differ. None is given for
the errors that cells share.

**Training.** The weights come from public exposures. A record of some of them must predict
others that it has not seen; no simulation or finished image was used. The kinds of spectra
began with two public catalogues, whose measured redshifts say where a shift of zero is.
The errors have a second teacher, the sky itself. The exposures enter a record through its
sums alone, so for any prior the variance of a sum of the light is how much this sum grows
if the data get a little more of it. What is stated is the error in the middle one of many
fields, so half of all fields have a larger one.
The training and the tests are in campaign ``sky_record`` of ``torchsky-harness``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .._instruments import passbands
from ..device import _as_tensor, _to
from ..map.observation import Target
from . import _spectra, _sums
from ._across import REACH, across
from ._spectra import Classes, Spectra
from .record import (
    _CHUNK,
    Around,
    Record,
    Sky,
    _Blur,
    _Box,
    _doublings,
    _finer,
    _pitch,
    _work_device,
    infer,
)

__all__ = ["FILTERS", "Learned", "Redshifts", "Rule", "Squares", "Sure"]

#: Pivot wavelength and width (the integral of the transmission over its maximum), in micron,
#: of the bands of all cameras in torchsky's table of instruments.
FILTERS: Mapping[str, tuple[float, float]] = MappingProxyType(passbands())

ABOUT = 6  # numbers that describe a band
INPUTS, OUTPUTS = 10, 13  # maps that the layers of a level read and write, per band
FWHM = math.sqrt(8 * math.log(2))
ROOM = 16  # cells of margin around a map that is blurred, or a multiple of it for a wide blur
NUMBERS = 10  # that describe the last solve in a cell
KNOWN = 7  # maps of what is known of the cells of the final sky
ASKED = 9  # numbers from which the error of a square follows
NOTHING = 1e4  # variance of the log of a light that nobody measured
AT_ONCE = 2**26  # numbers for each pair of bands that a solve holds in memory
# How far the light of a blurry band may be from where the sharper ones put it, as a share
# of the change in its log.
ROUGH = 0.3
# The error of the rule's sky is what it states and a share of the light. The smaller share
# says how close the sharp image behind the sky has to come, the larger one by how much of
# its own light the last solve may change a source.
CLOSE, FAR = 0.03, 0.35

WIDEST = 512  # cells along the side of the largest squares whose error is known

# The zeros of the bands: how far they may be from those of the data, in units, and how often
# the bands are asked. The error of a colour is the same all over a source, so it counts as
# if so many cells were one
ZEROS, ROUNDS, ALIKE = 12.0, 8, 16.0

# A blurry band has wider cells than the finest ones, as long as so many of them lie across
# its blur and along the map: the sharpest band of a field of the training had 2.4 to 5.5.
FIT, ACROSS = 4.0, 32

# From this level on, the rule reads the maps from four sides. The two finer levels take
# fifteen times as long, and turning them too gains next to nothing.
SIDES = 2


@dataclass(frozen=True)
class Bands:
    """What the rule is told of the bands of a record, each ``(N, B)``, in order of
    wavelength."""

    wave: Tensor  # pivot wavelength, micron
    width: Tensor  # width of the filter, micron
    fwhm: Tensor  # full width at half maximum of the blur, arcsec
    cell: Tensor  # side of a cell, arcsec
    unit: Tensor  # the unit of the maps, MJy/sr: about the noise of the record over one blur
    light: Tensor  # variance that a unit of light adds to a value, over the variance of a blank one

    def describe(self) -> Tensor:
        return torch.stack(
            [
                torch.log(self.wave / 2.0),
                torch.log(self.width / self.wave / 0.1) / 1.5,
                torch.log(self.fwhm / self.cell / 4.0) / 0.5,
                torch.log(self.fwhm / 0.1) / 0.7,
                torch.log(self.unit / 0.01) / 1.5,
                torch.log(self.light + 1e-3) / 1.5 + 2.0,
            ],
            -1,
        )


def depth(rows: int, columns: int) -> int:
    """Levels of the tree over a map, until one cell covers all of it.

    What is wide for one telescope is narrow for another, so no other level is the last one
    by itself."""
    return 1 + (max(rows, columns) - 1).bit_length()


def down(x: Tensor) -> Tensor:
    """Sum the four children of each cell. At the end of an odd number of cells there are
    fewer."""
    rows, columns = x.shape[-2:]
    return F.avg_pool2d(F.pad(x, (0, columns % 2, 0, rows % 2)), 2) * 4


def up(x: Tensor, shape: tuple[int, int]) -> Tensor:
    """The map on cells of half the size, of which there are ``shape``."""
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    return x[..., : shape[0], : shape[1]]


def entry(fwhm: Tensor, side: int) -> Tensor:
    """The level of the tree on which each band enters, by its full width in finest cells.

    A blurry band has cells of its own, 2, 4, 8... times as wide as the finest ones, as long
    as ``FIT`` of them lie across its blur and ``ACROSS`` of them along ``side`` of the map.
    There it sees what a sharp band sees on finer cells, and the sharper bands around it."""
    level = torch.floor(torch.log2(fwhm / FIT)).long()
    return level.clamp(0, max(0, int(math.log2(max(1, side / ACROSS)))))


def split(x: Tensor, shape: tuple[int, ...]) -> Tensor:
    """The same without a blend: each cell has the value of the one that holds it."""
    return F.interpolate(x, scale_factor=2)[..., : shape[0], : shape[1]]


class Data(NamedTuple):
    """What the exposures say of the cells of a level, each ``(N, B, H, W)``."""

    sum: Tensor  # of the values, each times its weight
    # the sum of the weights, which is one over the variance of the noise of their mean
    weight: Tensor
    seen: Tensor  # number of finest cells that have a value within one blur
    size: Tensor  # number of finest cells: there are fewer at the rim of the map
    # variance between the mean light of the cells that are seen and that of all, if light
    # scatters by one over a wide cell; 1 where none is seen
    gap: Tensor
    # (N, steps, H, W), how much more likely than usual every step of the shift is, as far
    # as others know; no step if nobody does
    known: Tensor

    def coarser(self, scatter: Tensor) -> Data:
        """The data of the cells that each hold four of these, whose light scatters around
        their mean with the variance ``scatter``."""
        seen, size = down(self.seen), down(self.size)
        shape = self.seen.shape[-2:]
        share = self.seen / split(seen, shape).clamp(min=1)
        off = share - self.size / split(size, shape)
        gap = down(scatter * off**2 + share**2 * self.gap)
        gap = torch.where(seen > 0, gap, 1.0)
        known = self.known
        if known.numel():
            known = down(known * self.size[:, :1]) / size[:, :1]
        return Data(down(self.sum), down(self.weight), seen, size, gap, known)

    def above(self, zero: Tensor) -> Data:
        """The same data, with the zero of every band taken off."""
        return self._replace(sum=self.sum - zero * self.weight)

    def cut(self, box: _Box, level: int) -> Data:
        """The part in a box of the finest level, if this is ``level``."""
        return Data(*(cut(m, box, level) for m in self))

    def beside(self, more: Data) -> Data:
        """The data of these bands and, after them, of ``more`` bands on the same cells."""
        maps = zip(self[:-1], more[:-1], strict=True)
        return Data._make([*(torch.cat(m, 1) for m in maps), self.known])


def around(x: Tensor) -> Tensor:
    """Mean over a cell and its eight neighbours."""
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)


def short(device: torch.device) -> torch.dtype:
    """Half precision where the device is quick at it, else single: most processors only
    imitate it."""
    quick = device.type == "cuda" or (
        device.type == "cpu" and torch.cpu.get_capabilities().get("amx_bf16")
    )
    return torch.bfloat16 if quick else torch.float32


def silent(layer: nn.Module) -> nn.Module:
    """A layer whose output starts at zero."""
    for weight in layer.parameters():
        nn.init.zeros_(weight)
    return layer


def small_net(inputs: int, outputs: int) -> nn.Sequential:
    """Two layers whose output starts at zero."""
    return nn.Sequential(
        nn.Linear(inputs, 32), nn.Tanh(), silent(nn.Linear(32, outputs))
    )


def widen(maps: Tensor, spread: Tensor) -> Tensor:
    """Every map ``(N, S, H, W)`` blurred for every target, ``(N, T, S, H, W)``.

    ``spread`` ``(N, T, S)`` is the variance of the blur per axis, in cells. The blur is
    the discrete Gaussian: its variance is exact however narrow it is."""
    most = float(spread.max())
    if most < 0.02:
        return maps[:, None].expand(-1, spread.shape[1], -1, -1, -1)
    rows, columns = maps.shape[-2:]
    reach = ROOM * math.ceil(3 * math.sqrt(most) / ROOM)
    room = min(max(ROOM, reach), rows, columns)
    wide = F.pad(maps, [room] * 4, mode="replicate")
    size = wide.shape[-2:]
    y = torch.cos(2 * math.pi * torch.fft.fftfreq(size[0], device=maps.device)) - 1
    x = torch.cos(2 * math.pi * torch.fft.rfftfreq(size[1], device=maps.device)) - 1
    gain = torch.exp(spread[..., None, None] * (y[:, None] + x))
    out = torch.fft.irfft2(torch.fft.rfft2(wide)[:, None] * gain, s=size)
    return out[..., room : room + rows, room : room + columns]


def as_shown(
    log: Tensor, wide: Tensor, sharper: Tensor, own: Tensor, clear: Tensor
) -> tuple[Tensor, Tensor]:
    """The log of the light of every band as each band would show it, ``(N, T, S, P)`` in
    ``P`` cells, and how much of it is a guess, ``(N, S, P)``.

    ``log`` ``(N, B, P)`` is what the bands show by themselves, and ``wide``
    ``(N, T, S, P)`` what is left of the light of ``S`` at the width of ``T``. A sharper
    band is blurred to the width of the other. A blurrier one only tells how much light
    there is. How this light is spread, the sharper ones say: how much more of their own a
    cell has at the width of ``T`` than at that of ``S``. Band ``R`` has the weight
    ``sharper`` ``(N, T, S, R)`` times ``clear`` ``(N, R, P)`` in this, and ``T`` itself
    ``own`` in place of ``clear``; a cell of which nobody knows anything has no more than
    its surroundings."""
    say, eye = clear[:, None], torch.eye(log.shape[1], device=log.device)
    said = say * wide
    # of the light at the width of T, less the same at the width of S
    more = sharper @ said - (sharper.transpose(1, 2) @ said).transpose(1, 2)
    whole = 1 + sharper @ say.expand_as(wide)
    itself = (sharper * eye[:, None]).sum(-1, True)  # 1 where S is wider than T
    extra = itself * (own - clear)[:, :, None]
    more = more + extra * (log[:, :, None] - wide.transpose(1, 2))
    more = more / (whole + extra)
    return wide + more, more.abs().amax(1)


def sharper(blur: Tensor) -> Tensor:
    """The share ``(N, T, S, R)`` of the step from the blur of band ``S`` to that of band
    ``T`` that band ``R`` can show, for bands with the variances ``blur`` ``(N, B)``."""
    t, s, r = blur[:, :, None, None], blur[:, None, :, None], blur[:, None, None]
    share = (s - torch.maximum(r, t)) / (s - t).clamp(min=1e-12)
    return share.clamp(0, 1) * (s > t)


def others(
    y: Tensor, noise: Tensor, spectra: Sequence[Classes], lean: Tensor
) -> tuple[Tensor, Tensor]:
    """What the other bands say of each band: the log of its light, and the variance of
    this guess as a share of the light.

    ``y`` ``(N, T, S, P)`` holds, for every target, the log of the light of all bands in
    ``P`` cells; ``noise`` ``(N, S, P)`` the variances of these logs, ``NOTHING`` or more
    for a band that has nothing to say. ``spectra`` holds the kinds of spectra as the bands
    of each of the ``N`` fields see them. ``lean`` ``(N, steps, P)`` adds to the log of the
    odds of every step of the shift. Both results are ``(N, T, P)``."""
    fields = zip(y, noise.clamp(max=NOTHING), spectra, lean.mT, strict=True)
    told = [_spectra.hear(a.permute(2, 0, 1), v.mT, c, k) for a, v, c, k in fields]
    guess, far = (torch.stack(x).mT for x in zip(*told, strict=True))
    return guess, far


Guess = tuple[Tensor, Tensor]  # a mean and its variance


def _mean(sides: Sequence[State]) -> State:
    """The mean of what turned maps have left. What the layers know has a direction, so it
    is that of the map as it lies, the first one."""
    first = sides[0]
    sky, variance, loud = (
        torch.stack(m).mean(0)
        for m in zip(*((s.sky, s.variance, s.loud) for s in sides), strict=True)
    )
    if first.colour is None:
        return State(sky, variance, first.hidden, loud, None)
    colours = zip(*(s.colour for s in sides if s.colour), strict=True)
    colour = Colour(*(torch.stack(m).mean(0) for m in colours))
    return State(sky, variance, first.hidden, loud, colour)


def update(
    shift: Tensor, own: Tensor, r: Tensor, w: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """What the data of a level say of ``s``, which is normal around ``shift`` with the
    variance ``own``.

    ``r`` is the sum of ``s`` and noise of variance ``1 / w``, times ``w``. Returns the
    mean of ``s``, its variance, and the log of the probability of the data, without the
    terms that no prior changes."""
    variance = own / (1 + w * own)
    y = r - w * shift
    fit = variance * y**2 + (2 * r - w * shift) * shift - torch.log1p(w * own)
    return shift + variance * y, variance, fit / 2


def blend(p: Tensor, first: Sequence[Tensor], second: Sequence[Tensor]) -> Guess:
    """The mean and the variance of a number that has those of ``second`` with the chance
    ``p``, else those of ``first``."""
    (m, v), (n, u) = first, second
    return m + p * (n - m), v + p * (u - v) + p * (1 - p) * (n - m) ** 2


def agree(first: Sequence[Tensor], second: Sequence[Tensor]) -> Guess:
    """The mean and the variance of a number of which two know something."""
    (m, v), (n, u) = first, second
    gain = v / (v + u)
    return m + gain * (n - m), u * gain


class Colour(NamedTuple):
    """The log of a band's light over what the other bands tell of it, ``(N, B, H, W)``."""

    mean: Tensor
    variance: Tensor
    miss: Tensor  # square of the last miss, in units of its expected error
    tone: Tensor  # the log of the light that the band has seen by itself, down to this level
    vague: Tensor  # its variance
    ahead: Tensor  # the log of the light that the others tell of the band
    far: Tensor  # its variance


class State(NamedTuple):
    """What a level of the tree leaves to the next finer one."""

    sky: Tensor  # (N, B, H, W)
    variance: Tensor  # of the sky
    hidden: Tensor  # (N * B, C, H, W)
    loud: Tensor  # (N, 1, H, W), the probability that there is something in a cell
    colour: Colour | None  # nothing for a single band

    def each(self, change: Callable[[Tensor], Tensor]) -> State:
        """The same change to all maps."""
        sky, variance, hidden, loud = (change(m) for m in self[:4])
        colour = Colour(*map(change, self.colour)) if self.colour else None
        return State(sky, variance, hidden, loud, colour)

    def part(self, bands: slice) -> State:
        """What it leaves to some of the bands."""
        n, b = self.sky.shape[:2]
        if range(b)[bands] == range(b):
            return self
        hidden = self.hidden.unflatten(0, (n, b))[:, bands].flatten(0, 1)
        colour = Colour(*(m[:, bands] for m in self.colour)) if self.colour else None
        sky, variance = self.sky[:, bands], self.variance[:, bands]
        return State(sky, variance, hidden, self.loud, colour)


class Told(NamedTuple):
    """What every level is told of the bands. Where nothing else is said, one number per band,
    ``(N, B, 1, 1)``."""

    about: Tensor  # (N * B, ABOUT, 1, 1), the description of the band
    film: Tensor  # (N * B, 3, 2, C, 1, 1), scale and shift of the features of three layers
    mix: Tensor  # (N, B, B), log of how far news in one band lets another one move
    own: Tensor  # share of its light by which a cell may differ from the coarser one
    floor: Tensor  # how far a quiet sky may be from what the coarser cells say
    scatter: Tensor  # variance of a colour that no level can take away
    drift: Tensor  # variance that a colour gains from level to level
    fade: Tensor  # variance that the light of a cell gains against that of the coarser one
    murk: Tensor  # how well the zero of the band is known, in its unit
    far: Tensor  # variance of what the others tell of a band without noise
    spectra: tuple[Classes, ...]  # what kinds there are, for each of the N fields
    there: Tensor  # 1 for a band with exposures, else 0
    deaf: Tensor  # variance that keeps a band without exposures from being heard
    last: Tensor  # (N * B, 1, 7, 7), the filter after the finest level
    unit: Tensor  # log of the unit
    light: Tensor  # as in Bands
    spread: Tensor  # (N, B, B), by which the blur of the second band is too narrow for the first
    sharper: Tensor  # (N, B, B, B), as in the function of this name
    blur: Tensor  # (N * B, 1, 1), variance of the blur per axis, in cells
    side: Tensor  # log of the side of a finest cell over the width of the blur
    start: Tensor  # the level of the tree whose cells are the finest that the band has

    def part(self, bands: slice) -> Told:
        """What is told of some of the bands."""
        n, b = self.there.shape[:2]
        if range(b)[bands] == range(b):
            return self
        some = {k: getattr(self, k)[:, bands] for k in ("mix", "spread", "sharper")}
        some = {k: v[:, :, bands] for k, v in some.items()}
        some["sharper"] = some["sharper"][:, :, :, bands]
        for k in ("about", "film", "last", "blur"):
            some[k] = getattr(self, k).unflatten(0, (n, b))[:, bands].flatten(0, 1)
        some["spectra"] = tuple(
            c._replace(
                mean=c.mean[:, bands], shapes=c.shapes[:, bands], rest=c.rest[:, bands]
            )
            for c in self.spectra
        )
        each = {k: v[:, bands] for k, v in self._asdict().items() if k not in some}
        return Told(**some, **each)


class Gone(NamedTuple):
    """The bands whose own cells are wider than those of a level. Their light is known from
    the coarser levels, and they still tell the others."""

    tone: Tensor  # (N, G, H, W), the log of the light that they have seen by themselves
    vague: Tensor  # its variance

    @classmethod
    def none(cls, like: Tensor) -> Gone:
        """No band yet."""
        return cls(like[:, :0], like[:, :0])

    def beside(self, state: State, many: int, shape: tuple[int, int]) -> Gone:
        """Those of ``state`` after the first ``many`` bands, and then these, on cells of
        half the size."""
        if state.colour is None:
            raise ValueError("bands with cells of their own need others beside them")
        new = state.colour.tone[:, many:], state.colour.vague[:, many:]
        maps = zip(new, self, strict=True)
        return Gone(*(up(torch.cat(m, 1), shape) for m in maps))


def tree(
    data: Sequence[Tensor], weight: Sequence[Tensor], told: Told, levels: int
) -> list[Data]:
    """The maps of a record summed four by four, again and again: the data of every level,
    the finest first.

    ``data`` and ``weight`` hold the bands in groups that have cells of one size, the finest
    cells first. The bands of a group are a part of all levels from that of their own cells
    on."""
    begin, first = {}, 0
    for d, w in zip(data, weight, strict=True):
        mine = told.part(slice(first, first + d.shape[1]))
        first += d.shape[1]
        level = int(mine.start.max())
        # one value lies on few of the cells that its pixel covers, and in some with a weight
        # below zero
        bands = zip(w.clamp(min=0).flatten(0, 1), mine.blur / 4**level, strict=True)
        near = torch.cat([widen(m[None, None], v[None]) for m, v in bands]).view_as(w)
        # further out than the data reach, only the rounding of the transform is left
        seen = (near > 1e-3 * near.amax((-1, -2), True)).to(d.dtype)
        begin[level] = Data(d, w, seen, torch.ones_like(seen), 1 - seen, seen[:, :0])
    return upward(begin, told, 0, levels)


def upward(
    begin: Mapping[int, Data], told: Told, level: int, levels: int
) -> list[Data]:
    """The data of ``level`` and of all coarser ones, of ``levels`` in all. ``begin`` holds
    those of the bands that enter on a level."""
    out = [begin[level]]
    for k in range(level + 1, levels):
        # the blur makes the light of neighbours alike, the more the smaller they are
        side = told.side[:, : out[-1].sum.shape[1]]
        square = torch.exp(2 * (side + (k - 1) * math.log(2)))
        data = out[-1].coarser(square / (1 + square))
        out.append(data.beside(begin[k]) if k in begin else data)
    return out


def entering(maps: Sequence[Data], to: int) -> dict[int, Data]:
    """Of the data of all levels, those of the bands that enter on level ``to`` or a coarser
    one: what :func:`upward` needs."""
    many = [m.sum.shape[1] for m in maps]
    found = {to: maps[to]}
    for k in range(to + 1, len(maps)):
        if many[k] > many[k - 1]:
            new = (m[:, many[k - 1] :] for m in maps[k][:-1])
            found[k] = Data._make([*new, maps[k].known])
    return found


class Rule(nn.Module):
    """The learned prior. ``forward`` takes the data and weight maps of a record in units of
    each band, ``(N, B, H, W)`` for every group of bands that have cells of one size."""

    ring: Tensor  # ``(7, 7)``, which distance from the middle a cell of the last filter has
    # ``(2, ABOUT)``, the least and the most of each number that the training has told of a
    # band. An instrument beyond them is told as the nearest one that the rule knows
    known: Tensor

    def __init__(self, width: int = 32, floor: float = 0.05) -> None:
        super().__init__()
        c = self.width = width
        self.floor = floor
        limit = torch.tensor([-math.inf, math.inf])
        self.register_buffer("known", limit[:, None].repeat(1, ABOUT))
        self.inp = nn.Conv2d(INPUTS + c, c, 3, padding=1)
        self.mid = nn.Conv2d(c, c, 3, padding=1)
        self.mid2 = nn.Conv2d(c, c, 3, padding=1)
        # the instrument scales and shifts the features of the three layers
        self.film = small_net(ABOUT, 6 * c)
        self.val, self.gate = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.msg = silent(nn.Conv2d(c, c, 1, bias=False))
        # of a quiet sky: log scale and shift; the same two for a sky that is not quiet;
        # change of the colour and how free it is; the log odds of a sky that is not
        # quiet, and how much the data count in them; how far to doubt the band's colour; how
        # the odds of the kinds of light lean: a star has another shape than a galaxy
        self.out = nn.Conv2d(c, OUTPUTS, 1)
        nn.init.normal_(self.out.weight, std=0.01)
        self.out.bias = nn.Parameter(
            torch.tensor([0.3, 0, 0.3, 0, 0, 0, -4.0, 0, 0, 0, 0, 0, 0])
        )
        # how much one band's structure sets the prior scale of another
        self.pair = small_net(2 * ABOUT, 1)
        r2 = torch.tensor([[i * i + j * j for j in range(-3, 4)] for i in range(-3, 4)])
        radii = torch.unique(r2)
        self.register_buffer("ring", torch.searchsorted(radii, r2), persistent=False)
        self.rings = len(radii)
        # of one band: how much it hears itself, share of its light, floor, scatter of its
        # colour and its drift, last filter, how fast its light fades, its zero
        self.one = small_net(ABOUT, 7 + self.rings)
        self.spectra = Spectra()
        # log odds that a cell gains if the coarser one is not quiet
        self.stay = nn.Parameter(torch.tensor(3.0))
        # the stated error: a correction, per cell, of the variance that the last update
        # leaves
        self.err = nn.Sequential(
            nn.Conv2d(c + 6 + ABOUT, c, 1),
            nn.GELU(),
            nn.Conv2d(c, c, 1),
            nn.GELU(),
            silent(nn.Conv2d(c, 1, 1)),
        )

    def told(self, bands: Bands, there: Tensor) -> Told:
        """What all levels share. ``there`` ``(N, B, 1, 1)`` is 1 for a band with
        exposures, else 0."""
        about = bands.describe().clamp(*self.known)
        log_unit = torch.log(bands.unit)
        n, b, _ = about.shape
        one, eye = self.one(about), torch.eye(b, device=about.device)
        both = torch.cat(
            [about[:, :, None].expand(n, b, b, -1), about[:, None].expand(n, b, b, -1)],
            -1,
        )
        other = (
            -1.5 + self.pair(both)[..., 0] + log_unit[:, None] - log_unit[:, :, None]
        )
        cell = bands.cell.amin(1, True)  # that of the tree
        sigma2 = (bands.fwhm / FWHM / cell) ** 2
        scatter, drift = (
            (0.02 * torch.exp(2 * one[..., k])).view(n, b, 1, 1) for k in (3, 4)
        )
        spectra = tuple(map(self.spectra, bands.wave, bands.width))
        # to a band that no exposure covers nobody listens
        deaf = NOTHING * (1 - there)
        far = torch.stack(
            [
                _spectra.without_noise(v, classes)
                for v, classes in zip((scatter + deaf)[..., 0, 0], spectra, strict=True)
            ]
        )
        fade, murk = one[..., -2:].view(n, b, 1, 1, 2).unbind(-1)
        last = one[..., 5:-2][..., self.ring]
        last = last - last.sum((-1, -2), True) * (self.ring == 0)  # keeps the light
        return Told(
            about=about.view(n * b, ABOUT, 1, 1),
            film=self.film(about).view(n * b, 3, 2, self.width, 1, 1),
            mix=eye * torch.tanh(one[..., :1]) + (1 - eye) * other,
            own=torch.exp(-1.2 + one[..., 1]).view(n, b, 1, 1),
            floor=self.floor * torch.exp(one[..., 2]).view(n, b, 1, 1),
            scatter=scatter,
            drift=drift,
            fade=0.0025 * torch.exp(2 * fade),
            murk=0.2 * torch.exp(murk),
            far=_to(far, about.device, about.dtype).view(n, b, 1, 1),
            spectra=spectra,
            there=there,
            deaf=deaf,
            last=last.view(n * b, 1, 7, 7),
            unit=log_unit.view(n, b, 1, 1),
            light=bands.light.view(n, b, 1, 1),
            spread=(sigma2[:, :, None] - sigma2[:, None]).clamp(min=0),
            sharper=sharper(sigma2),
            blur=sigma2.view(n * b, 1, 1),
            side=torch.log(cell / bands.fwhm).view(n, b, 1, 1),
            start=torch.log2(bands.cell / cell).round().view(n, b, 1, 1),
        )

    def _whole(self) -> bool:
        """Whether slopes pass through everything. The training leaves some out."""
        return torch.is_grad_enabled() and not self.training

    def _given(self, x: Tensor) -> Tensor:
        """``x`` as a number that the training does not move through this use of it. Once
        trained, the network passes the gradient on."""
        return x.detach() if self.training else x

    def _step(
        self,
        state: State,
        data: Data,
        level: int,
        every: Told,
        gone: Gone | None = None,
    ) -> State:
        """One level: ``state`` is that of the coarser one, on the cells of this one.

        ``every`` is told of all bands. The first ones have data on this level, and the
        others are ``gone``."""
        sky, _, h, parent, colour = state
        n, b, rows, columns = sky.shape
        told = every.part(slice(b))
        # the photons of the light found so far are noise too; a cell that gives nothing
        # but interpolation gives nothing
        found = self._given(sky)
        real = (data.weight > 0) / (1 + told.light * found.clamp(min=0))
        d, w = data.sum * real, data.weight * real
        # what the data see of a cell that they cover only in part is not the light of all
        # of it, which may scatter by as much as its mean: so this mean is worth less, the
        # further it is above its noise
        clear = (d * d / w.clamp(min=1e-6) - 1).clamp(min=0)
        worth = 1 / (1 + data.gap * clear)
        d, w = d * worth, w * worth
        wp = w + 0.02
        root = wp.sqrt()
        r = d - w * sky
        innovation, weight = r / root, around(wp)
        # how far the light of this level may be from what the coarser ones say: a little
        # where the sky is quiet; where it is not, as far as the data are from it beyond
        # their noise, here and in the other bands, or a part of the light
        excess = ((around(r * r / wp) - 1) / weight).clamp(min=0)
        excess = excess + (told.own * found) ** 2
        coupling = torch.exp(2 * told.mix.clamp(max=4))
        quiet = told.floor.expand_as(sky)
        loud = (
            torch.einsum("nbc,nchw->nbhw", coupling, self._given(excess)) + quiet**2
        ).sqrt()
        x = torch.stack(
            [
                torch.asinh(innovation),
                torch.log(wp),
                torch.asinh(sky * root),
                torch.asinh(sky),
                torch.log(quiet * root),
                (0.3 * (level - told.start)).expand_as(sky),
                torch.log1p(colour.miss) if colour else torch.zeros_like(sky),
                torch.log(loud / quiet),
                (innovation**2 / 8).clamp(max=4),
                parent.expand_as(sky),
            ],
            2,
        ).view(n * b, INPUTS, rows, columns)
        kind = h.dtype
        film = told.film.to(kind)  # else the layers go to single precision and back
        with torch.autocast(sky.device.type, dtype=kind, enabled=kind != sky.dtype):
            z = self.inp(torch.cat([x.to(kind), h], 1))
            z = F.gelu(z * (1 + film[:, 0, 0]) + film[:, 0, 1])
            z = z + F.gelu(self.mid(z) * (1 + film[:, 1, 0]) + film[:, 1, 1])
            q = z
            if b > 1:
                there = (w / (w + 0.05)).view(n * b, 1, rows, columns).to(z.dtype)
                gate = torch.sigmoid(self.gate(z)) * there
                value = (gate * self.val(z)).view(n, b, -1, rows, columns)
                gate = gate.view(n, b, -1, rows, columns)
                pooled = (value.sum(1, True) - value) / (0.1 + gate.sum(1, True) - gate)
                q = z + self.msg(pooled.view(n * b, -1, rows, columns))
            z = z + F.gelu(self.mid2(q) * (1 + film[:, 2, 0]) + film[:, 2, 1])
            o = self.out(z)
        o = o.float().view(n, b, OUTPUTS, rows, columns).unbind(2)
        priors = [
            (
                torch.tanh(shift) * scale,  # one scale at most, without data
                (torch.exp(2.5 * torch.tanh(wide / 2.5)) * scale) ** 2,
            )
            for (wide, shift), scale in ((o[:2], quiet), (o[2:4], loud))
        ]
        calm, active = (update(*prior, r, w) for prior in priors)
        # which of the two it is: by the coarser cell, by what the layers see around it,
        # and by the data of all bands
        trust = torch.exp(1.5 * torch.tanh(o[7].mean(1, True)))
        odds = self.stay * parent + o[6].mean(1, True)
        p = torch.sigmoid(odds + trust * (active[2] - calm[2]).sum(1, True))
        own, variance = blend(p, calm[:2], active[:2])
        if every.there.shape[1] > 1:
            ways = torch.stack([4 * torch.tanh(m.mean(1) / 4) for m in o[9:]], 1)
            lean = torch.einsum("nkhw,ks->nshw", ways, self.spectra.leans)
            if data.known.numel():
                lean = lean + torch.log(data.known)
            heard, vague, colour = self._hear(
                sky + own, variance, o[4], o[5], o[8], lean, level, every, colour, gone
            )
            news = heard - sky, vague
            # the coarser cells tell a band without data nothing that the other bands have
            # not told: where the sky is not quiet, it may be as far from them as that
            shift, wide = priors[1]
            active = update(shift, wide + data.gap * news[0] ** 2, r, w)
            own, variance = blend(p, agree(calm[:2], news), agree(active[:2], news))
        return State(sky + own, variance, z, p, colour)

    def _ask(
        self,
        tone: Tensor,
        vague: Tensor,
        scatter: Tensor,
        lean: Tensor,
        level: int,
        told: Told,
    ) -> tuple[Tensor, Tensor]:
        """What the other bands say of the log of the light of each, whose own word is
        ``tone`` with the variance ``vague``, and that of its colour ``scatter``. ``lean``
        ``(N, steps, H, W)`` adds to the log of the odds of every step of the shift."""
        tone = tone.clamp(-12, 20)
        wide = widen(torch.exp(tone), told.spread / 4**level).clamp(min=1e-5).log()
        maps = tone, vague + told.deaf, vague + told.deaf + scatter
        wide, log, own, noise = (m.flatten(-2) for m in (wide, *maps))
        n, b, cells = log.shape
        lean = lean.reshape(n, -1, cells)
        out, many = [], AT_ONCE // b**2
        for start in range(0, cells, many):
            at = slice(start, start + many)
            v = noise[..., at]
            y, rough = as_shown(
                log[..., at], wide[..., at], told.sharper, 1 / own[..., at], 1 / v
            )
            y = y + told.unit[:, None, :, 0]
            v = v + (ROUGH * rough) ** 2
            out.append(others(y, v, told.spectra, lean[..., at]))
        guess, far = (torch.cat(x, -1).view_as(tone) for x in zip(*out, strict=True))
        return guess - told.unit, far

    def _hear(
        self,
        sky: Tensor,
        variance: Tensor,
        change: Tensor,
        free: Tensor,
        doubt: Tensor,
        lean: Tensor,
        level: int,
        every: Told,
        colour: Colour | None,
        gone: Gone | None = None,
    ) -> tuple[Tensor, Tensor, Colour]:
        """What the other bands tell of the light of each, in its own colour, and the
        variance of it. ``sky`` is what each knows by itself. The data of this level correct
        the colour that the coarser one left. Those that are ``gone`` only tell."""
        b = sky.shape[1]
        told = every.part(slice(b))
        noise = variance + told.murk**2
        bright = _spectra.above(sky, variance)
        own, error = torch.log(bright), noise / bright**2 + told.deaf
        scatter = told.scatter * torch.exp(4 * torch.tanh(doubt / 4))
        ahead = far = None
        if colour is not None:
            # a cell has the light of the coarser one in all bands alike, but for what
            # fades. Three of the four cells that made this light are others
            old = colour.vague * 4 / 3 + told.fade
            both = 1 / (error + old)
            more = (both * (own - colour.tone)).sum(1, True) / both.sum(1, True)
            known = colour.tone + more, old
            ahead, far = colour.ahead + more, colour.far + told.fade
        # what a faint band says depends on what the others expect. The coarser cells know
        # it; in wide cells, of which there are few, the others are asked twice
        for last in (False, True) if level >= SIDES or ahead is None else (True,):
            with torch.set_grad_enabled(
                self._whole() or last and torch.is_grad_enabled()
            ):
                tone, vague = own, error
                if ahead is not None and far is not None:
                    tone, vague = _spectra.seen_as(sky, noise, ahead, far)
                    vague = vague + told.deaf
                if colour is not None:
                    tone, vague = agree((tone, vague), known)
                maps = tone, vague, scatter
                if gone is not None:
                    more = *gone, every.scatter[:, b:].expand_as(gone.tone)
                    maps = tuple(torch.cat(m, 1) for m in zip(maps, more, strict=True))
                guess, wide = self._ask(*maps, lean, level, every)
                guess, wide = guess[:, :b], wide[:, :b]
                ahead, far = guess + (colour.mean if colour else 0), torch.log1p(wide)
        far = wide
        free = torch.exp(1.0 + 3 * torch.tanh(free / 3))
        if colour is None:
            mean, loose = 0.0, (far + told.scatter) * free
        else:
            noise = (far - told.far).clamp(min=0)
            mean, loose = colour.mean, colour.variance + (told.drift + noise) * free
            # a band without data has no colour of its own to learn from level to level
            loose = torch.where(told.there > 0, loose, far * free)
        # the data of a band can correct a change of its colour. Without data the others have
        # the last word
        mean = mean + torch.tanh(change) * told.there
        heard = torch.exp((guess + mean).clamp(-12, 12))
        # a colour can miss a share of the light: of what the others tell, or of what the
        # band itself has seen beyond its noise, which no other band may have
        light = heard**2 + self._given(sky**2 - variance).clamp(min=0) * told.there
        # what this level's data say of the colour: nothing where the band has no exposures
        seen = told.there * (sky**2 - variance).clamp(min=0) / variance
        miss, more = torch.log(bright) - guess - mean, 1 + loose * seen
        colour = Colour(
            mean + loose * seen / more * miss,
            loose / more,  # not loose * (1 - ...), which rounding can take below zero
            self._given(around(miss**2 * seen / more)),
            tone,
            vague,
            self._given(guess + mean),
            self._given(torch.log1p(far)),
        )
        return heard, (light * loose).clamp(min=1e-12), colour

    def descend(
        self,
        maps: Sequence[Data],
        told: Told,
        state: State | None = None,
        gone: Gone | None = None,
        to: int = 0,
    ) -> tuple[list[State], Gone | None]:
        """What every level leaves, from the coarsest to level ``to``, and what is known at
        the end of the bands that have wider cells.

        ``maps`` holds the data of all levels, the finest first. ``state`` and ``gone`` are
        what the level above them left, if there is one."""
        states = []
        for level in reversed(range(to, len(maps))):
            data = maps[level]
            b, *shape = data.sum.shape[1:]
            shape = shape[0], shape[1]
            if state is None:
                blank, kind = torch.zeros_like(data.sum), short(data.sum.device)
                hidden = blank.new_zeros(blank[..., 0, 0].numel(), self.width, *shape)
                state = State(blank, blank, hidden.to(kind), blank[:, :1], None)
            else:
                if gone or b < state.sky.shape[1]:
                    gone = (gone or Gone.none(state.sky)).beside(state, b, shape)
                state = state.part(slice(b)).each(partial(up, shape=shape))
            state = self._step(state, data, level, told, gone)
            states.append(state)
        return states, gone

    def overview(
        self, maps: Sequence[Data], told: Told, to: int
    ) -> tuple[list[State], Gone | None]:
        """What :meth:`descend` leaves of the levels from the coarsest to level ``to``, as
        the mean over four turned maps: the sky has no preferred direction.

        ``maps`` holds the data of all levels, the finest first."""
        begin, sides, left = entering(maps, to), [], []
        for turn in range(4):
            there, back = (
                partial(torch.rot90, k=k, dims=(-2, -1)) for k in (turn, -turn)
            )
            turned = {k: Data(*map(there, m)) for k, m in begin.items()}
            data = [*maps[:to], *upward(turned, told, to, len(maps))]
            states, gone = self.descend(data, told, to=to)
            sides.append([s.each(back) for s in states])
            left.append(gone and Gone(*map(back, gone)))
        mean = [_mean(s) for s in zip(*sides, strict=True)]
        if left[0] is None:
            return mean, None
        return mean, Gone(*(torch.stack(m).mean(0) for m in zip(*left, strict=True)))

    def zeros(self, maps: Sequence[Data], told: Told) -> Tensor:
        """Where the light of every band begins, in its unit, ``(N, B, 1, 1)``.

        The background of an exposure is taken off with an error, or with a part of the
        light, so the value of an empty place is open. A band alone cannot tell it, but the
        others say how much light there is in every cell. The light of the band over theirs
        is a line, whose slope may be wrong by as much as a colour, and the zero is where
        this line has no light. A band without exposures has none.

        ``maps`` holds the data of all levels, the finest first. The cells are as wide as
        the widest blur of a field."""
        blur = told.blur.view_as(told.there) * told.there
        level = torch.ceil(torch.log2(FWHM * blur.amax(1, True).sqrt()))
        level = level.clamp(1, max(1, len(maps) - 3)).clamp(min=int(told.start.max()))
        zero = torch.zeros_like(told.scatter)
        with torch.set_grad_enabled(self._whole()):
            for k in torch.unique(level).tolist():
                some = self._zeros(maps[min(int(k), len(maps) - 1)], int(k), told)
                zero = torch.where(level == k, some, zero)
        return zero * (told.there.sum(1, True) > 1)

    def _zeros(self, data: Data, level: int, told: Told) -> Tensor:
        """The zeros from the cells of one level."""
        zero = torch.zeros_like(told.scatter)
        # what the data see of a cell that they cover only in part is not all of it
        weight = data.weight.clamp(min=1 / NOTHING**2)
        mean = data.sum * (data.weight > 0) / weight
        noise = (1 + told.light * mean.clamp(min=0)) / weight + data.gap * mean**2
        noise, steps = noise + told.murk**2, self.spectra.leans.shape[1]
        lean = torch.zeros_like(mean[:, :1]).expand(-1, steps, -1, -1)
        if data.known.numel():
            lean = torch.log(data.known)
        scatter, ahead, far = told.scatter.expand_as(mean), None, None
        for turn in range(ROUNDS):
            sky = mean - zero
            if ahead is None or far is None:
                bright = _spectra.above(sky, noise)
                tone, vague = torch.log(bright), noise / bright**2
            else:
                tone, vague = _spectra.seen_as(sky, noise, ahead, torch.log1p(far))
            ahead, far = self._ask(tone, vague + told.deaf, scatter, lean, level, told)
            light = torch.exp(ahead)
            loose = far * light**2
            w = told.there / (noise + ALIKE * loose)

            def total(x: Tensor) -> Tensor:
                return (w * x).sum((-1, -2), True)

            slope = total(loose) / total(light**2).clamp(min=1e-9)
            one, by, square = total(light * 0 + 1), total(light), total(light**2)
            one, square = one + ZEROS**-2, square + 1 / slope.clamp(min=1e-9)
            off = mean - light
            found = (square * total(off) - by * total(light * off)) / (
                one * square - by**2
            )
            # a step of all bands together goes too far
            zero = zero + (found - zero) * (0.6 if turn else 1.0) * told.there
        return zero

    def forward(
        self,
        data: Sequence[Tensor],
        weight: Sequence[Tensor],
        bands: Bands,
        levels: int | None = None,
    ) -> list[tuple[Tensor, Tensor, list[tuple[int, Tensor, Tensor]]]]:
        """For every group of bands with cells of one size: the blurred sky on these cells,
        its variance over one value, and ``(level, mean, variance)`` for every level from the
        coarsest to that of the group.

        ``data`` and ``weight`` hold the maps of the groups, the finest cells first. There
        are as many levels as it takes until one cell covers the map, or ``levels``."""
        there = torch.cat([w.sum((-1, -2), True) > 0 for w in weight], 1)
        told = self.told(bands, there.to(data[0].dtype))
        maps = tree(data, weight, told, levels or depth(*data[0].shape[-2:]))
        zero = self.zeros(maps, told)
        states, _ = self.descend(
            [m.above(zero[:, : m.sum.shape[1]]) for m in maps], told
        )
        out, first = [], 0
        for w in weight:
            mine = slice(first, first + w.shape[1])
            first, start = mine.stop, zero[:, mine]
            level = next(k for k, m in enumerate(maps) if m.sum.shape[1] >= first)
            own = [
                (k, s.sky[:, mine] + start, s.variance[:, mine])
                for k, s in zip(reversed(range(len(maps))), states, strict=True)
                if k >= level
            ]
            last = states[len(maps) - 1 - level].part(mine)
            sky, variance = self.finish(last, w, told.part(mine))
            out.append((sky + start, variance, own))
        return out

    def finish(self, state: State, weight: Tensor, told: Told) -> tuple[Tensor, Tensor]:
        """The sky ``(N, B, H, W)`` after the finest level of these bands, and its variance
        over one value. ``weight`` is that of this level."""
        n, b, rows, columns = state.sky.shape
        last = F.conv2d(
            state.sky.reshape(1, n * b, rows, columns),
            told.last,
            padding=3,
            groups=n * b,
        )
        sky, w = state.sky + last.view_as(state.sky), weight.clamp(min=0)
        return sky, self.error(sky, state.variance, w, state.hidden, told.about)

    def error(
        self, sky: Tensor, variance: Tensor, w: Tensor, h: Tensor, about: Tensor
    ) -> Tensor:
        """The variance of the sky over one value. It learns from the sky and does not
        change it."""
        sky, variance, h, about = map(self._given, (sky, variance, h, about))
        variance = variance.clamp(min=1e-7)
        n, b, rows, columns = sky.shape
        wp = w + 0.02
        base = variance + (0.03 * sky) ** 2
        x = torch.stack(
            [
                torch.asinh(sky * wp.sqrt()),
                torch.asinh(sky),
                torch.log(variance * wp) / 3,
                torch.log(wp) / 2,
                torch.log(variance) / 3,
                torch.log1p((0.03 * sky) ** 2 / variance) / 2,
            ],
            2,
        ).view(n * b, 6, rows, columns)
        r = self.err(
            torch.cat([h.float(), x, about.expand(-1, -1, rows, columns)], 1)
        ).view(n, b, rows, columns)
        return base * torch.exp(4 * torch.tanh(r / 4))


# ------------------------------------------------------------------ from a record to a sky
class Seen(NamedTuple):
    """What the rule makes of a record, per band of the record. Maps are ``(B, H, W)``."""

    sky: Tensor  # in the unit of the data
    variance: Tensor
    unit: Tensor  # (B,) noise of the record over one blur
    hidden: Tensor  # (B, C, H, W), the last hidden layer


def widths(record: Record) -> Tensor:
    """Full width at half maximum, in cells, of a Gaussian that smooths noise as much as the
    blur of each band, ``(B,)`` in float64."""
    device = _work_device(record.kernel)
    k = _to(record.kernel[:, 0], device, torch.float64)
    area = k.sum((-1, -2)) ** 2 / (k**2).sum((-1, -2))
    return (area / (4 * math.pi)).sqrt() * FWHM


def _nearby(weight: Tensor, kernel: Tensor) -> Tensor:
    """The weight per cell within one blur of every cell, for one map and its blur."""
    square = kernel**2
    shape = (int(weight.shape[0]), int(weight.shape[1]))
    blur = _Blur((square / square.sum())[None, None], shape)
    return blur(weight[None])[0, 0].clamp(min=0)


def units(record: Record) -> Tensor:
    """The noise of the record over one blur, ``(B,)`` in float64: the unit in which the
    rule reads a band. For a band without a value it is the noise of one exposure.

    The depth is the weight per cell where the values are. A wide pixel gives its weight
    to few of the cells that it covers, so a mean over the cells with weight would be too
    large."""
    device, found = _work_device(record.weight), []
    for weight, kernel, one in zip(
        record.weight[:, 0, 0],
        record.kernel[:, 0],
        record._noise_or_zeros()[:, 0],
        strict=True,
    ):
        total = weight.sum()
        near = (weight * _nearby(weight, kernel)).sum() / total
        found.append(torch.where(total > 0, near, one))
    depth = torch.stack(found)
    for band, one in zip(record.own, depth.tolist(), strict=True):
        if not 0 < one < math.inf:
            raise ValueError(
                f"no exposure says how noisy {band} is: every variance, or its inverse, "
                f"is zero or out of the range of {record.weight.dtype}"
            )
    return 1 / (_to(depth, device, torch.float64) * widths(record) ** 2).sqrt()


class Tile(NamedTuple):
    """A square of a record that the networks see at once."""

    box: _Box  # its place in the whole
    keep: _Box  # the part of it to keep
    place: _Box  # the place of this part in the whole


def tiles(shape: tuple[int, int], size: int, step: int) -> Iterator[Tile]:
    """Squares of about ``size`` cells that overlap by a quarter and cover a map. They start
    at multiples of ``step`` cells."""
    margin = max(1, size // 8 // step) * step

    def spans(n: int) -> Iterator[tuple[slice, slice, slice]]:
        count = max(1, round((n - 2 * margin) / max(size - 2 * margin, 2 * margin)))
        # what each adds to the ones before it
        new = max(1, math.ceil((n - 2 * margin) / count / step)) * step
        for start in range(0, max(n - 2 * margin, 1), new):
            stop = min(start + new + 2 * margin, n)
            low = start + margin if start else 0
            high = stop - margin if stop < n else n
            yield slice(start, stop), slice(low - start, high - start), slice(low, high)

    for rows in spans(shape[0]):
        for columns in spans(shape[1]):
            yield Tile(*zip(rows, columns, strict=True))


def _wider(box: _Box, level: int) -> _Box:
    """The cells of ``level`` that hold a box of the finest ones."""
    rows, columns = (slice(s.start >> level, -(-s.stop >> level)) for s in box)
    return rows, columns


def cut(maps: Tensor, box: _Box, level: int = 0) -> Tensor:
    """The part of ``maps`` in a box of the finest level, on the cells of ``level``."""
    return maps[(..., *_wider(box, level))]


def doublings(targets: Sequence[Target]) -> list[int]:
    """How many times the cells of the first of these grids double to give those of each.

    The grids have to cover the same place, and each cell of a wider one holds whole cells
    of the first."""
    first, found = targets[0], []
    for one in targets:
        level = max(0, _doublings(one, first))
        rows, columns = one.shape
        y = torch.tensor([0.0, 0.0, rows, rows], dtype=torch.float64) - 0.5
        x = torch.tensor([0.0, columns, 0.0, columns], dtype=torch.float64) - 0.5
        there = first.wcs.world_to_pixel(*one.wcs.pixel_to_world(x, y))
        off = [
            float(((p + 0.5) - (q + 0.5) * 2**level).abs().max())
            for p, q in zip(there, (x, y), strict=True)
        ]
        whole = tuple(-(-n // 2**level) for n in first.shape)
        if tuple(one.shape) != whole or max(off) > 0.01:
            raise ValueError(
                "records are read together if they cover one place, and the cells of each "
                "are 1, 2, 4, 8 ... times as wide as those of the first"
            )
        found.append(level)
    return found


def part(record: Record, box: _Box) -> Record:
    """The record of a box."""
    header = dict(record.target.header)
    for name, side in (("CRPIX1", box[1]), ("CRPIX2", box[0])):
        header[name] = header.get(name, 0.0) - side.start
    return replace(
        record,
        target=Target(header, (box[0].stop - box[0].start, box[1].stop - box[1].start)),
        data=cut(record.data, box),
        weight=cut(record.weight, box),
        about=None if record.about is None else cut(record.about, box),
    )


def _passbands(record: Record) -> dict[str, tuple[float, float]]:
    """Wavelength and width of the bands of a record, by its exposures or by their names."""
    said = record.passband or (None,) * len(record.own)
    known = {b: p or FILTERS.get(b) for b, p in zip(record.own, said, strict=True)}
    if unknown := [b for b, p in known.items() if p is None]:
        raise ValueError(
            f"no wavelength for {', '.join(unknown)}. Give each of its exposures a "
            "passband=(pivot, width), in micron"
        )
    return {b: p for b, p in known.items() if p is not None}


@dataclass(frozen=True)
class Redshifts:
    """What others know of the redshifts of sources, for :class:`Learned`.

    Every row says that the light of a source at this place has this redshift, with the
    chance ``sure``. A source may have several rows, such as one for its spectrum and one
    for its colours, whose chances add up to one at most. With what is left of the chance
    the prior is on its own. Do not give a redshift that comes from the light in the record
    itself: its noise would count twice.

    Args:
        ra: right ascension in degrees, ``(N,)``.
        dec: declination in degrees.
        z: redshift.
        error: standard deviation of ``z``.
        sure: the chance that ``z`` is right within its error.
        still: whether this row says instead that the light does not shift, as that of a
            star.
        radius: how far the source reaches, in arcsec, as the standard deviation of a round
            profile. The blur widens it.
    """

    ra: Tensor
    dec: Tensor
    z: Tensor
    error: Tensor | float = 0.0
    sure: Tensor | float = 1.0
    still: Tensor | bool = False
    radius: Tensor | float = 0.0

    def rows(self, record: Record, spectra: Spectra) -> Rows:
        """The rows on the cells of a record, for the kinds of a rule."""
        cpu, f8 = torch.device("cpu"), torch.float64
        like = _as_tensor(self.ra, dtype=f8, device=cpu)
        dec, z, error, sure, radius = (
            _as_tensor(v, dtype=f8, device=cpu).expand_as(like)
            for v in (self.dec, self.z, self.error, self.sure, self.radius)
        )
        still = _as_tensor(self.still, dtype=torch.bool, device=cpu).expand_as(like)
        numbers = (like, dec, z, error, sure, radius)
        if not all(bool(torch.isfinite(v).all()) for v in numbers):
            raise ValueError("redshifts, places and errors must be finite numbers")
        if bool(((sure < 0) | (sure > 1)).any()):
            raise ValueError("sure is a chance, from 0 to 1")
        x, y = record.target.wcs.world_to_pixel(like, dec)
        blur = float(widths(record).min()) / FWHM  # of the sharpest band
        wide = torch.hypot(radius / _pitch(record.target), radius.new_tensor(blur))
        steps = _spectra.steps_of(z, error, still, _to(spectra, cpu))
        return Rows(x, y, wide, sure, steps)


class Rows(NamedTuple):
    """Places on the cells of a record, and what is known of the light there."""

    x: Tensor  # (N,), in cells
    y: Tensor
    wide: Tensor  # standard deviation of the profile, in cells
    sure: Tensor
    steps: Tensor  # (N, steps), how much more likely than usual each is

    def on(self, box: _Box, level: int) -> Tensor:
        """``known`` of :class:`Data` for the cells of ``level`` in a box of the finest
        level, ``(1, steps, H, W)``: the mean over the finest cells in each."""
        side, corner = 2**level, [s.start for s in box]
        shape = [-(-(s.stop - s.start) // side) for s in box]
        out = torch.zeros(1 + self.steps.shape[1], math.prod(shape))
        places = [(v - c + 0.5) / side for v, c in zip((self.y, self.x), corner)]
        wide = (self.wide / side).clamp(min=1e-3)
        reach = 1 + torch.ceil(4.5 * wide)
        near = torch.stack(
            [(p > -r) & (p < n + r) for p, n, r in zip(places, shape, (reach, reach))]
        ).all(0)
        # sources of about the same size together
        for some in torch.unique(reach[near]).tolist():
            rows = torch.nonzero(near & (reach == some))[:, 0]
            for i in rows.split(max(1, 2**22 // int(2 * some + 1) ** 2)):
                ways, cells = [], []
                for p, n in zip(places, shape):
                    at = torch.floor(p[i])[:, None] + torch.arange(-some, some + 1)
                    ends = torch.stack([at, at + 1]) - p[i][:, None]
                    low, high = torch.special.ndtr(ends / wide[i][:, None])
                    peak = wide[i][:, None] * math.sqrt(2 * math.pi)
                    ways.append((high - low) * peak * ((at >= 0) & (at < n)))
                    cells.append(at.clamp(0, n - 1).long())
                share = (
                    self.sure[i][:, None, None] * ways[0][:, :, None] * ways[1][:, None]
                )
                cell = cells[0][:, :, None] * shape[1] + cells[1][:, None]
                out[0].index_add_(0, cell.flatten(), share.flatten().float())
                for g in range(self.steps.shape[1]):
                    more = share * self.steps[i, g][:, None, None]
                    out[1 + g].index_add_(0, cell.flatten(), more.flatten().float())
        # where several sources claim a cell, each has its part of it
        claimed = out[0]
        known = (1 - claimed).clamp(min=0) + out[1:] / claimed.clamp(min=1)
        # nothing is ruled out for good
        return known.clamp(min=1e-9).view(1, -1, *shape)


def look(
    rule: Rule,
    record: Record,
    filters: Mapping[str, tuple[float, float]],
    size: int,
    redshifts: Redshifts | None = None,
) -> Iterator[tuple[Tile, Seen]]:
    """What :func:`looks` yields of one record."""
    for ((tile, seen),) in looks(rule, [record], filters, size, redshifts):
        yield tile, seen


def looks(
    rule: Rule,
    records: Sequence[Record],
    filters: Mapping[str, tuple[float, float]],
    size: int,
    redshifts: Redshifts | None = None,
) -> Iterator[list[tuple[Tile, Seen]]]:
    """What the rule makes of records of one place, all in one look: tiles of about ``size``
    cells of the first record along a side, and what is seen there of every record on its
    own cells. The first has the finest cells (see :func:`doublings`).

    The rule reads every band on cells that fit its blur, the ones with the finest cells
    first and then in order of wavelength. The levels that fit into one tile are those of
    the whole map. Only the finer ones go tile by tile, so every tile knows of the light
    around it."""
    like, shape = records[0].data, records[0].target.shape
    cell, base = _pitch(records[0].target), doublings([r.target for r in records])
    names = [b for r in records for b in r.own]
    home = [(p, row) for p, r in enumerate(records) for row in range(len(r.own))]
    units_, fwhm = ([of(r) for r in records] for of in (units, widths))
    enter = [
        k + level
        for k, w, r in zip(base, fwhm, records, strict=True)
        for level in entry(w, min(r.target.shape)).tolist()
    ]
    order = sorted(range(len(names)), key=lambda b: (enter[b], filters[names[b]][0]))
    starts = sorted(set(enter))
    # the tree begins on the cells of the sharpest band, which can be wider than any given
    low = starts[0]
    ends = list(itertools.accumulate(enter.count(k) for k in starts))
    groups = [slice(e - enter.count(k), e) for k, e in zip(starts, ends, strict=True)]
    device = units_[0].device

    def column(values: Sequence[float] | Tensor) -> Tensor:
        values = _as_tensor(values, device=device, dtype=torch.float64)
        return _to(values[order][None], like.device, torch.float32)

    unit = torch.cat(units_)
    photon = torch.cat([r._noise_or_zeros()[:, 1] for r in records])
    bands = Bands(
        wave=column([filters[b][0] for b in names]),
        width=column([filters[b][1] for b in names]),
        fwhm=column(torch.cat([w * cell * 2**k for w, k in zip(fwhm, base)])),
        cell=column([cell * 2**k for k in enter]),
        unit=column(unit),
        light=column(_to(photon, device, torch.float64) * unit),
    )
    unit = _to(unit, like.device, torch.float32)
    # the map ends with whole cells of every band
    most = 2 ** starts[-1]
    ending = [-(-n // most) * most for n in shape]

    def laid(maps: Sequence[Tensor], by: Tensor) -> list[Tensor]:
        """The maps of each group on its own cells."""
        out = []
        for g, k in zip(groups, starts, strict=True):
            mine = []
            for b in order[g]:
                p, row = home[b]
                one = maps[p][row].to(torch.float32) * by[b]
                rows, columns = (
                    (n >> base[p]) - m for n, m in zip(ending, one.shape, strict=True)
                )
                one = F.pad(one[None, None], (0, columns, 0, rows))
                for _ in range(k - base[p]):
                    one = down(one)
                mine.append(one)
            out.append(torch.cat(mine, 1))
        return out

    data = laid([r.data[:, 0] for r in records], unit)
    weight = laid([r.weight[:, 0, 0] for r in records], unit**2)
    there = torch.cat([w.sum((-1, -2), True) > 0 for w in weight], 1)
    told = rule.told(bands, there.to(torch.float32))
    maps = tree(data, weight, told, depth(*data[0].shape[-2:]))
    halvings = math.ceil(math.log2(max(1.0, math.sqrt(math.prod(shape)) / size)))
    fine = min(max(halvings - low, SIDES), len(maps) - 1)
    rows = redshifts and redshifts.rows(records[0], rule.spectra)

    def knowing(data: Data, box: _Box, level: int) -> Data:
        if rows is None:
            return data
        return data._replace(known=_to(rows.on(box, level), like.device, torch.float32))

    rows_, columns_ = (n * 2**low for n in data[0].shape[-2:])
    everywhere = (slice(0, rows_), slice(0, columns_))
    maps[fine] = knowing(maps[fine], everywhere, fine + low)
    maps[fine:] = upward(entering(maps, fine), told, fine, len(maps))
    zero = rule.zeros(maps, told)
    maps = [m.above(zero[:, : m.sum.shape[1]]) for m in maps]
    wide, gone = rule.overview(maps, told, fine)

    def own(g: int, state: State, box: _Box) -> tuple[Tensor, Tensor, Tensor]:
        """What a state has of a group on its own cells, in a box of the finest ones: the
        sky, its variance and what the network found."""
        mine = groups[g]
        state = state.part(mine)
        sky, variance = rule.finish(
            state, cut(weight[g], box, starts[g]), told.part(mine)
        )
        return (sky + zero[:, mine])[0], variance[0], state.hidden

    whole = {
        g: own(g, wide[len(maps) - 1 - (k - low)], everywhere)
        for g, k in enumerate(starts)
        if k - low >= fine
    }
    for tile in tiles(shape, size, 2 ** max(fine + low, base[-1])):
        near = [
            knowing(data.cut(tile.box, k), tile.box, k)
            for k, data in enumerate(maps[:fine], start=low)
        ]
        there_ = partial(cut, box=tile.box, level=fine + low)
        around_ = gone and Gone(*map(there_, gone))
        states, _ = rule.descend(near, told, wide[-1].each(there_), around_)
        height, width = (s.stop - s.start for s in tile.box)
        inside = (slice(0, height), slice(0, width))
        found: list[dict[int, list[Tensor]]] = [{} for _ in records]
        for g, k in enumerate(starts):
            here = whole.get(g) or own(g, states[fine - 1 - (k - low)], tile.box)
            box = tile.box if g in whole else inside
            for i, b in enumerate(order[groups[g]]):
                p, row = home[b]
                at = _wider(box, base[p])
                found[p][row] = [
                    _finer(m[i : i + 1], 2 ** (k - base[p]), at, smooth=not j)
                    for j, m in enumerate(here)
                ]
        out = []
        for p, (level, u) in enumerate(zip(base, units_, strict=True)):
            sky, variance, hidden = (
                torch.cat(m) for m in zip(*(found[p][r] for r in sorted(found[p])))
            )
            u = _to(u, like.device, torch.float32)
            scale = u[:, None, None]
            seen = Seen(sky * scale, variance * scale**2, u, hidden)
            out.append((Tile(*(_wider(box, level) for box in tile)), seen))
        yield out


def stated(sky: Sky) -> Tensor:
    """The variance of a sky that has one."""
    if sky.variance is None:
        raise ValueError("this sky states no error")
    return sky.variance


def complete(seen: Seen, record: Record) -> tuple[Sky, Tensor]:
    """The rule's sky as the blur of one sharp image, as close to it as its error asks for.

    The rule tells one map per band: the sky through the mean blur. The blur of a single
    exposure differs from that by a few percent, many times the noise at a bright star. The
    image gives the maps of these differences too. It is made in double precision: in the
    Fourier transforms the rounding of one bright star spreads over the whole map.

    Also returns the variance ``(B, H, W)`` of a sky whose errors are as large as its light,
    and add up as light does: a star is wrong as a whole, not cell by cell."""
    grid, like = (record.target, record.own), record.data
    light, variance, kernel = (
        _to(m, _work_device(like), torch.float64)
        for m in (seen.sky, seen.variance, record.kernel)
    )
    weight, own = 1 / (variance + (CLOSE * light) ** 2), kernel[:, :1]
    data = (weight * light)[:, None]
    asked = Record(*grid, data, weight[:, None, None], own, record.count)
    nothing = Around(Sky(*grid, torch.zeros_like(data), variance, own), iterations=80)
    wide = variance + light**2
    image = torch.cat([nothing._change(r, wide)[0] for r in asked._each()])
    much = (own**2).sum((-1, -2)) / own.amax((-1, -2))
    whole = image.clamp(min=0) * light.clamp(min=0) * much[..., None]
    mean = _Blur(kernel, record.target.shape)(image)
    mean, variance, whole = (
        _to(m, like.device, like.dtype) for m in (mean, variance, whole)
    )
    return Sky(*grid, mean, variance, record.kernel), whole


class Sure(nn.Module):
    """The second network: how much of the last solve to take in a cell. It is not told
    which filter it looks at."""

    def __init__(self, hidden: int, width: int = 48) -> None:
        super().__init__()
        last = nn.Linear(width, 1)
        nn.init.zeros_(last.weight)
        nn.init.constant_(last.bias, -2.0)  # it starts near the rule's sky
        self.net = nn.Sequential(
            nn.Linear(NUMBERS + hidden, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            last,
        )

    def forward(self, x: Tensor) -> Tensor:
        """The shares ``(N,)``, 0 to 1, for rows ``x`` of numbers."""
        return torch.sigmoid(self.net(x)[:, 0])


class Solved(NamedTuple):
    """What the last solve made of a record."""

    seen: Seen  # what the rule saw
    first: Sky  # the rule's sky
    final: Sky  # with the variance that the solve leaves by formula
    record: Record  # with the photon noise of the light in its weights


def last_solve(
    seen: Seen, record: Record, final: tuple[Tensor, Tensor] | None = None
) -> Solved:
    """The solve with the blur of every exposure, about what the rule has seen. ``final`` is
    its mean and its variance, where another one has been made."""
    first, whole = complete(seen, record)
    if final is None:
        prior = replace(first, variance=stated(first) + FAR**2 * whole)
        sky = infer(record, Around(prior))
    else:
        sky = Sky(record.target, record.own, *final, record.kernel)
    return Solved(seen, first, sky, record._lit(first))


class Said(NamedTuple):
    """What the two skies and the exposures say of the cells of a band, as maps ``(H, W)``
    in units of the noise."""

    solve: Tensor  # the light after the last solve
    rule: Tensor  # and before it
    told: Tensor  # the variance that the rule states
    left: Tensor  # the variance that the solve leaves by formula
    weight: Tensor  # of the exposures within one blur
    over: Tensor  # its mean over the blur


def evidence(solved: Solved, b: int) -> Said:
    """What is said of band ``b``."""
    seen, first, final, record = solved
    unit = seen.unit[b]
    solve, rule = (sky.mean[b, 0] / unit for sky in (final, first))
    told, left = (stated(sky)[b] / unit**2 for sky in (first, final))
    weight = record.weight[b, 0, 0] * (unit * widths(record)[b].to(unit)) ** 2
    over = _nearby(weight, record.kernel[b, 0])
    maps = solve, rule, told.clamp(min=1e-7), left.clamp(min=1e-7), weight, over
    return Said(*(m.to(torch.float32) for m in maps))


def numbers(said: Said) -> Tensor:
    """The numbers ``(NUMBERS, H, W)`` from which :class:`Sure` tells its share."""
    z, s, v, left, w, over = said
    mean, square = (F.avg_pool2d(m[None, None], 3, 1, 1)[0, 0] for m in (z, z**2))
    w, over = w.clamp(min=0) + 0.02, over + 0.02
    least = left + (0.005 * z) ** 2
    return torch.stack(
        [
            torch.asinh(z * over.sqrt()),
            torch.asinh(z),
            torch.log(left * over) / 3,
            torch.log(over) / 2,
            torch.log(w / over) / 2,
            torch.log(left) / 3,
            torch.log1p((0.005 * z) ** 2 / left) / 2,
            torch.log(v / left) / 2,
            torch.asinh((z - s) / least.sqrt()),
            torch.log1p((square - mean**2).clamp(min=0) / least) / 3,
        ]
    )


def told_by_others(
    rule: Rule,
    records: Sequence[Record],
    record: Record,
    filters: Mapping[str, tuple[float, float]],
    size: int,
    redshifts: Redshifts | None = None,
) -> tuple[Tensor, Tensor]:
    """The light of every cell of ``record`` before its blur, as the sharper bands of
    ``records`` tell it, ``(B, H, W)``, and its standard error, which the finest cells within
    one share. The exposures of ``record`` have no part in it."""
    first, names = records[0], record.own
    # the blur of the sharpest band leaves next to nothing on the wide cells
    like = [int(widths(first).argmin())] * len(names)
    asked = first._with(names, like, [filters[b] for b in names])
    level = doublings([first.target, record.target])[1]
    light, error = (torch.empty_like(record.data[:, 0]) for _ in range(2))
    for found in looks(rule, [asked, *records[1:]], filters, size, redshifts):
        tile, seen = found[0]
        for whole, m in (light, seen.sky), (error, seen.variance.clamp(min=0).sqrt()):
            m = cut(m[len(first.own) :], tile.keep)
            count = torch.ones_like(m[:1])
            for _ in range(level):
                m, count = down(m), down(count)
            cut(whole, tile.place, level).copy_(m / count)
    return light, error


def through_blur(
    rule: Rule,
    records: Sequence[Record],
    sky: Tensor,
    filters: Mapping[str, tuple[float, float]],
    size: int,
    redshifts: Redshifts | None = None,
) -> tuple[Tensor, Tensor]:
    """The last solve of the last one of ``records``, whose bands are far blurrier than the
    others, about what these tell of it (see :func:`across`): its mean and its variance.
    ``sky`` ``(B, H, W)`` is what the rule has seen there; its photons are noise."""
    *sharper, record = records
    light, error = told_by_others(rule, sharper, record, filters, size, redshifts)
    seen = torch.zeros_like(record.data)
    seen[:, 0] = sky.to(seen)
    lit = record._lit(Sky(record.target, record.own, seen, None, record.kernel))
    wave = light.new_tensor([filters[b][0] for b in record.own])
    sharpest = float(widths(records[0]).min()) / FWHM * _pitch(records[0].target)
    return across(lit, light, error, wave, REACH * sharpest)


def _reached(weight: Tensor, kernel: Tensor) -> Tensor:
    """Where the blur of a cell of a map falls on some value."""
    side = int(kernel.shape[-1])
    some = (weight != 0)[None].to(torch.float32)
    for window in ((side, 1), (1, side)):
        some = F.max_pool2d(some, window, 1, (window[0] // 2, window[1] // 2))
    return some[0]


def by_cells(net: Callable[[Tensor], Tensor], maps: Tensor) -> Tensor:
    """What a network says of every cell, as a map, from what ``maps`` ``(N, H, W)`` hold
    there."""
    rows = maps.flatten(1).T.split(_CHUNK)
    return torch.cat([net(x) for x in rows]).view(maps.shape[1:])


def settle(solved: Solved, sure: Sure) -> tuple[Tensor, Tensor]:
    """The mean ``(B, Q, H, W)`` of the final sky, and what is known of its cells, as maps
    ``(B, KNOWN, H, W)`` in units of the noise: the light, the last step and the share of it
    that is taken, and what :class:`Said` has beside the two skies.

    The rule has already read the exposures, so in the last solve faint light gets some of
    their noise back. ``sure`` says how much of this step to take. Cells that no value
    reaches, such as all those of a band without exposures, stay as the rule told them."""
    seen, first, final, record = solved
    shares, known = [], []
    for b in range(len(first.own)):
        said = evidence(solved, b)
        share = by_cells(sure, torch.cat([numbers(said), seen.hidden[b].float()]))
        share = share * _reached(record.weight[b, 0, 0], record.kernel)
        light, step = torch.lerp(said.rule, said.solve, share), said.solve - said.rule
        shares.append(share)
        known.append(torch.stack([light, step, share, *said[2:]]))
    share = torch.stack(shares).to(first.mean.dtype)[:, None]
    return torch.lerp(first.mean, final.mean, share), torch.stack(known)


class Squares(nn.Module):
    """The third network: how wrong the mean light of a square of cells is, from one cell on.

    A plain formula holds at both ends. Within one blur all cells of a square err alike. Of
    a square many blurs wide only that is wrong which the exposures leave open of its light
    as a whole. The network gives two factors for the variance of this formula. One is for
    what the noise and the prior leave open, and one for all other errors, such as those of
    the blur, and noise that pixels share. The two variances add up."""

    middle: Tensor  # ``(ASKED,)``, the mean of its numbers over the examples
    spread: Tensor

    def __init__(self, width: int = 48) -> None:
        super().__init__()
        self.register_buffer("middle", torch.zeros(ASKED))
        self.register_buffer("spread", torch.ones(ASKED))
        self.net = nn.Sequential(
            nn.Linear(ASKED, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            silent(nn.Linear(width, 2)),
        )

    @staticmethod
    def numbers(known: Tensor, side: Tensor, width: Tensor) -> tuple[Tensor, Tensor]:
        """The numbers ``(N, ASKED)`` that it reads, and the variance ``(N,)`` by the plain
        formula."""
        light, step, share, told, left, weight, over = known.unbind(1)
        size, over = side / width, over + 0.02
        total = weight.clamp(min=1e-6) * size**2  # of the exposures, in the square
        cell = torch.lerp(told.sqrt(), left.sqrt(), share) ** 2
        asked = [
            size.log().expand_as(light),
            side.log().expand_as(light),
            torch.asinh(light * total.sqrt()),
            torch.log(told * over) / 3,
            torch.log(left * over) / 3,
            torch.log(over) / 2,
            torch.log(weight.clamp(min=0) / over + 0.01) / 2,
            share,
            torch.asinh(step * over.sqrt()),
        ]
        return torch.stack(asked, 1), 1 / (1 / cell + total)

    def both(self, known: Tensor, side: Tensor, width: Tensor) -> Tensor:
        """The two variances ``(N, 2)`` of the mean light of squares, in units of the noise.

        Args:
            known: ``(N, KNOWN)`` means over the cells of each square, see :func:`settle`.
            side: of a square, in cells.
            width: of the blur, in cells."""
        asked, plain = self.numbers(known, side, width)
        more = self.net((asked - self.middle) / self.spread)
        return plain[:, None] * torch.exp(6 * torch.tanh(more / 6))

    def forward(self, known: Tensor, side: int, width: Tensor) -> Tensor:
        """The variance ``(B, H, W)`` of the mean light of squares of ``side`` cells, from
        the means ``(B, KNOWN, H, W)`` over them and the width ``(B,)`` of the blurs."""
        at = known.new_tensor(float(side))
        blurs = _to(width, known.device, known.dtype)
        each = [
            by_cells(lambda x, w=w: self.both(x, at, w).sum(1), maps)
            for maps, w in zip(known, blurs, strict=True)
        ]
        return torch.stack(each)

    @torch.no_grad()
    def shared(self, cells: Tensor, known: Tensor, width: Tensor) -> tuple[Tensor, ...]:
        """How far cells share their errors, as :class:`~torchsky.experimental.record.Sky`
        keeps it, from the variance ``(B, H, W)`` of the cells and what is known of squares of
        two by two cells."""
        squares, side = [], 2
        while side <= min(WIDEST, *cells.shape[1:]):
            squares.append(self(known, side, width))
            known, side = _sums.halve(known), 2 * side
        return _sums.parts(cells.to(torch.float32), squares)


@lru_cache(maxsize=1)
def _packaged() -> tuple[Rule, Sure, Squares]:
    """The networks with the weights that come with torchsky."""
    with np.load(Path(__file__).parents[1] / "_data" / "learned_sky.npz") as f:
        saved = {k: torch.from_numpy(f[k]) for k in f.files}
    rule = Rule(len(saved["rule.inp.bias"]))
    nets = {"rule": rule, "sure": Sure(rule.width), "squares": Squares()}
    for name, net in nets.items():
        first = f"{name}."
        net.load_state_dict(
            {k.removeprefix(first): v for k, v in saved.items() if k.startswith(first)}
        )
        net.eval().requires_grad_(False)
    return nets["rule"], nets["sure"], nets["squares"]


@dataclass(frozen=True, eq=False)
class Learned:
    """What public exposures taught three small networks about skies.

    See the module's description for what it does and needs. The networks run in single
    precision, on the device of the record.

    Args:
        tile: side, in cells, of the squares in which the fine levels and the last solve go
            through a large record. This bounds their memory: about 1 kB per cell and band
            of a square. The squares overlap by a quarter.
        rule: the network that reads the record. ``None`` takes the weights that come with
            torchsky.
        sure: the network that weighs the last solve. ``None`` does the same.
        squares: the network that knows how wrong the sky is. ``None`` does the same.
        redshifts: what others know of the redshifts of sources.
    """

    tile: int = 1024
    rule: Rule | None = None
    sure: Sure | None = None
    squares: Squares | None = None
    redshifts: Redshifts | None = None

    def __call__(self, record: Record) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        return self.together([record])[0]

    def together(
        self, records: Sequence[Record]
    ) -> list[tuple[Tensor, Tensor, tuple[Tensor, ...]]]:
        """The same for several records of one place, which are read as one. The first has
        the finest cells, and those of the others are 1, 2, 4, 8... times as wide."""
        filters = {b: p for r in records for b, p in _passbands(r).items()}
        rule, sure, squares = _packaged()
        device = records[0].data.device
        rule = _to(self.rule or rule, device)
        sure = _to(self.sure or sure, device)
        squares = _to(self.squares or squares, device)
        skies = [_Final(r, sure, squares) for r in records]
        # the blur of a wide record reaches over many tiles of the first, so its last solve
        # has tiles of its own
        whole: list[list[Tensor]] = [[] for _ in records]
        for found in looks(rule, records, filters, self.tile, self.redshifts):
            skies[0].add(*found[0])
            for p, (tile, seen) in enumerate(found[1:], 1):
                shape = records[p].target.shape
                maps = seen.sky, seen.variance, seen.hidden
                whole[p] = whole[p] or [
                    m.new_empty(*m.shape[:-2], *shape) for m in maps
                ]
                for all_, new in zip(whole[p], maps, strict=True):
                    cut(all_, tile.place).copy_(cut(new, tile.keep))
        for p, ((_, seen), sky, maps) in enumerate(
            zip(found[1:], skies[1:], whole[1:], strict=True), 1
        ):
            final = through_blur(
                rule, records[: p + 1], maps[0], filters, self.tile, self.redshifts
            )
            for tile in tiles(records[p].target.shape, self.tile, 2):
                light, variance, hidden, mean, left = (
                    cut(m, tile.box) for m in (*maps, *final)
                )
                sky.add(tile, Seen(light, variance, seen.unit, hidden), (mean, left))
        return [sky.result() for sky in skies]


class _Final:
    """The final sky of a record, put together from tiles."""

    def __init__(self, record: Record, sure: Sure, squares: Squares) -> None:
        self.record, self.sure, self.squares = record, sure, squares
        self.width, (rows, columns) = widths(record), record.target.shape
        self.mean = torch.empty_like(record.data)
        self.variance = torch.empty_like(self.mean[:, 0])  # in units of the noise
        self.noise = torch.ones_like(self.variance[:, :1, :1])
        self.known = self.variance.new_empty(  # of squares of two by two cells
            (len(self.mean), KNOWN, -(-rows // 2), -(-columns // 2)),
            dtype=torch.float32,
        )

    def add(
        self, tile: Tile, seen: Seen, final: tuple[Tensor, Tensor] | None = None
    ) -> None:
        """The last solve, and what is known of its errors, in one more tile."""
        solved = last_solve(seen, part(self.record, tile.box), final)
        light, cells = settle(solved, self.sure)
        wrong = self.squares(cells, 1, self.width)
        for whole, new, level in (
            (self.mean, light, 0),
            (self.variance, wrong, 0),
            (self.known, _sums.halve(cells.detach()), 1),
        ):
            cut(whole, tile.place, level).copy_(cut(new, tile.keep, level))
        noise = _to(seen.unit, self.noise.device, self.noise.dtype)
        self.noise = noise[:, None, None] ** 2

    def result(self) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        """Its mean, its variance, and how far cells share their errors."""
        shared = self.squares.shared(self.variance, self.known, self.width)
        noise = self.noise
        return (
            self.mean,
            self.variance * noise,
            tuple(s.to(noise) * noise for s in shared),
        )
