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
   whole map. From this level to the finest, the network (:class:`Rule`) reads what the data
   of a level add to the sky found so far, and predicts two Gaussian priors for every band:
   one for a quiet sky, and one for a cell with something in it. The data update both
   exactly, and the data of all bands together decide between them. The sky has no preferred
   direction, so the coarse levels are read from four sides, and averaged.
2. After each update a band hears what the others say of it, through a prior of spectra
   that is learned too. It keeps its own colour from level to level, so an emission line or
   a star among dust can differ from what the others tell.
3. The last solve (:class:`~torchsky.experimental.record.Around`) compares this sky with
   the data through the blur of every exposure, with the photon noise of the light found.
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
that a unit of light adds. The cells of the target should be about 0.3 times as wide as the
sharpest blur (full width at half maximum), as in the training.

**Gradients** pass from the sky and the variance of its cells to the values, the variances
and ``photon`` of the exposures. They take about 4 kB of memory per cell and band. None is
given for a blur: a record keeps only the ways in which the blurs differ. None is given for
the errors that cells share.

**Training.** The weights come from public exposures alone. A record of some of them must
predict others that it has not seen; no catalogue, simulation or finished image was used.
The errors have a second teacher, the sky itself. The exposures enter a record through its
sums alone, so for any prior the variance of a sum of the light is how much this sum grows
if the data get a little more of it. What is stated is the error in the middle one of many
fields, so half of all fields have a larger one.
The training and the tests are in campaign ``sky_record`` of ``torchsky-harness``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..device import _as_tensor, _to
from ..map.observation import Target
from . import _sums
from .record import (
    _CHUNK,
    Around,
    Record,
    Sky,
    _Blur,
    _pitch,
    _work_device,
    infer,
)

__all__ = ["FILTERS", "Learned", "Rule", "Squares", "Sure"]

#: Pivot wavelength and width (the integral of the transmission over its maximum), in micron,
#: of the filters of JWST NIRCam, Hubble (``ACS``, ``UVIS`` and ``IR``), CFHT ``MegaCam``,
#: ``WISE`` and ``Euclid``.
FILTERS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "F070W": (0.704, 0.128),
        "F090W": (0.901, 0.194),
        "F115W": (1.154, 0.225),
        "F140M": (1.404, 0.142),
        "F150W": (1.501, 0.318),
        "F150W2": (1.671, 1.227),
        "F162M": (1.626, 0.168),
        "F164N": (1.644, 0.020),
        "F182M": (1.845, 0.238),
        "F187N": (1.874, 0.024),
        "F200W": (1.990, 0.461),
        "F210M": (2.093, 0.205),
        "F212N": (2.120, 0.027),
        "F250M": (2.503, 0.181),
        "F277W": (2.786, 0.672),
        "F300M": (2.996, 0.318),
        "F322W2": (3.247, 1.339),
        "F323N": (3.237, 0.038),
        "F335M": (3.365, 0.347),
        "F356W": (3.563, 0.787),
        "F360M": (3.621, 0.372),
        "F405N": (4.055, 0.046),
        "F410M": (4.092, 0.436),
        "F430M": (4.280, 0.228),
        "F444W": (4.421, 1.024),
        "F460M": (4.624, 0.228),
        "F466N": (4.654, 0.054),
        "F470N": (4.707, 0.051),
        "F480M": (4.834, 0.303),
        "ACS F435W": (0.433, 0.104),
        "ACS F475W": (0.475, 0.146),
        "ACS F502N": (0.502, 0.006),
        "ACS F550M": (0.558, 0.055),
        "ACS F555W": (0.536, 0.119),
        "ACS F606W": (0.592, 0.234),
        "ACS F625W": (0.631, 0.144),
        "ACS F658N": (0.658, 0.008),
        "ACS F660N": (0.660, 0.004),
        "ACS F775W": (0.769, 0.153),
        "ACS F814W": (0.805, 0.251),
        "ACS F850LP": (0.903, 0.123),
        "UVIS F218W": (0.223, 0.033),
        "UVIS F225W": (0.237, 0.047),
        "UVIS F275W": (0.271, 0.041),
        "UVIS F280N": (0.283, 0.004),
        "UVIS F336W": (0.335, 0.051),
        "UVIS F343N": (0.344, 0.025),
        "UVIS F373N": (0.373, 0.005),
        "UVIS F390M": (0.390, 0.020),
        "UVIS F390W": (0.392, 0.089),
        "UVIS F395N": (0.396, 0.009),
        "UVIS F410M": (0.411, 0.017),
        "UVIS F438W": (0.433, 0.061),
        "UVIS F467M": (0.468, 0.020),
        "UVIS F469N": (0.469, 0.005),
        "UVIS F475W": (0.477, 0.134),
        "UVIS F487N": (0.487, 0.006),
        "UVIS F502N": (0.501, 0.007),
        "UVIS F547M": (0.545, 0.065),
        "UVIS F555W": (0.531, 0.157),
        "UVIS F606W": (0.589, 0.219),
        "UVIS F621M": (0.622, 0.061),
        "UVIS F625W": (0.624, 0.146),
        "UVIS F631N": (0.630, 0.006),
        "UVIS F645N": (0.645, 0.008),
        "UVIS F656N": (0.656, 0.002),
        "UVIS F657N": (0.657, 0.012),
        "UVIS F658N": (0.658, 0.003),
        "UVIS F665N": (0.666, 0.013),
        "UVIS F673N": (0.677, 0.012),
        "UVIS F680N": (0.688, 0.037),
        "UVIS F689M": (0.688, 0.068),
        "UVIS F763M": (0.761, 0.071),
        "UVIS F775W": (0.765, 0.118),
        "UVIS F814W": (0.804, 0.157),
        "UVIS F845M": (0.844, 0.079),
        "UVIS F850LP": (0.918, 0.119),
        "UVIS F953N": (0.953, 0.010),
        "IR F098M": (0.986, 0.157),
        "IR F105W": (1.055, 0.265),
        "IR F110W": (1.153, 0.443),
        "IR F125W": (1.249, 0.285),
        "IR F126N": (1.259, 0.015),
        "IR F127M": (1.274, 0.069),
        "IR F128N": (1.283, 0.016),
        "IR F130N": (1.301, 0.016),
        "IR F132N": (1.319, 0.016),
        "IR F139M": (1.384, 0.064),
        "IR F140W": (1.392, 0.384),
        "IR F153M": (1.532, 0.069),
        "IR F160W": (1.537, 0.268),
        "IR F164N": (1.640, 0.021),
        "IR F167N": (1.664, 0.021),
        "MegaCam u.MP9301": (0.379, 0.058),
        "MegaCam u.MP9302": (0.365, 0.051),
        "MegaCam CaHK.MP9303": (0.395, 0.010),
        "MegaCam g.MP9401": (0.484, 0.133),
        "MegaCam g.MP9402": (0.474, 0.136),
        "MegaCam OIII.MP9501": (0.501, 0.010),
        "MegaCam OIIIOFF.MP9502": (0.511, 0.010),
        "MegaCam gri.MP9605": (0.584, 0.367),
        "MegaCam r.MP9601": (0.625, 0.109),
        "MegaCam r.MP9602": (0.638, 0.142),
        "MegaCam HaOFF.MP7604": (0.645, 0.009),
        "MegaCam Ha.MP7605": (0.658, 0.008),
        "MegaCam Ha.MP9603": (0.659, 0.011),
        "MegaCam HaOFF.MP9604": (0.672, 0.011),
        "MegaCam i.MP9701": (0.768, 0.134),
        "MegaCam i.MP9702": (0.756, 0.146),
        "MegaCam i.MP9703": (0.768, 0.140),
        "MegaCam TiO.MP7701": (0.778, 0.018),
        "MegaCam CN.MP7803": (0.812, 0.017),
        "MegaCam z.MP9801": (0.888, 0.105),
        "MegaCam z.MP9901": (0.901, 0.085),
        "WISE W1": (3.368, 0.663),
        "WISE W2": (4.618, 1.042),
        "WISE W3": (12.07, 5.51),
        "WISE W4": (22.19, 4.10),
        "Euclid VIS": (0.710, 0.332),
        "Euclid Y": (1.079, 0.233),
        "Euclid J": (1.362, 0.355),
        "Euclid H": (1.765, 0.456),
    }
)

ABOUT = 6  # numbers that describe a band
INPUTS, OUTPUTS = 10, 8  # maps that the layers of a level read and write, per band
FWHM = math.sqrt(8 * math.log(2))
ROOM = 16  # cells of margin around a map that is blurred, or a multiple of it for a wide blur
KNOTS = 12  # of the mean spectrum, from 0.22 to 30 micron
NUMBERS = 10  # that describe the last solve in a cell
KNOWN = 7  # maps of what is known of the cells of the final sky
ASKED = 9  # numbers from which the error of a square follows
FREE = 100.0  # variance of the level of a spectrum
NOTHING = 1e4  # variance of the log of a light that nobody measured
# The error of the rule's sky is what it states and a share of the light. The smaller share
# says how close the sharp image behind the sky has to come, the larger one by how much of
# its own light the last solve may change a source.
CLOSE, FAR = 0.03, 0.35

WIDEST = 512  # cells along the side of the largest squares whose error is known

# From this level on, the rule reads the maps from four sides. The two finer levels take
# fifteen times as long, and turning them too gains next to nothing.
SIDES = 2

_Box = tuple[slice, slice]  # rows and columns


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

    def coarser(self, scatter: Tensor) -> Data:
        """The data of the cells that each hold four of these, whose light scatters around
        their mean with the variance ``scatter``."""
        seen, size = down(self.seen), down(self.size)
        shape = self.seen.shape[-2:]
        share = self.seen / split(seen, shape).clamp(min=1)
        off = share - self.size / split(size, shape)
        gap = down(scatter * off**2 + share**2 * self.gap)
        gap = torch.where(seen > 0, gap, 1.0)
        return Data(down(self.sum), down(self.weight), seen, size, gap)

    def cut(self, box: _Box, level: int) -> Data:
        """The part in a box of the finest level, if this is ``level``."""
        return Data(*(cut(m, box, level) for m in self))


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


def as_shown(bright: Tensor, spread: Tensor) -> Tensor:
    """The log of the light ``bright`` ``(N, B, H, W)`` of every band as each band would
    show it, ``(N, B, B, H, W)``.

    ``spread`` ``(N, T, S)`` is the variance that the blur of band ``T`` has more than
    that of band ``S``, or zero. A sharper band is blurred to the width of the other. A
    blurrier one only tells how much light there is: it is spread as the other has it, for
    which that one is blurred to the width of the first."""
    wide = torch.log(widen(bright, spread).clamp(min=1e-5))
    return wide + torch.log(bright)[:, :, None] - wide.transpose(1, 2)


def others(
    y: Tensor, noise: Tensor, mean: Tensor, prior: Tensor
) -> tuple[Tensor, Tensor]:
    """What the other bands say of each band: the best guess of its value, and the
    variance of that guess.

    ``y`` ``(N, B, B, H, W)`` holds, for every target, the values of all bands; ``noise``
    ``(N, B, H, W)`` their variances, ``NOTHING`` or more for a band that has nothing to
    say. ``mean`` ``(N, B)`` and ``prior`` ``(N, B, B)`` are the mean of the values and
    their covariance, without the noise. Both results are ``(N, B, H, W)``."""
    noise = _to(noise.clamp(max=NOTHING).movedim(1, -1), prior.device, torch.float64)
    inverse = torch.linalg.inv(prior[:, None, None] + torch.diag_embed(noise))
    own = inverse.diagonal(dim1=-2, dim2=-1)
    share = (
        torch.diag_embed(own) - inverse
    )  # of each other band in the guess, times own
    away = (y - mean[:, None, :, None, None]).permute(0, 3, 4, 1, 2)
    share, more = (
        _to(m, y.device, y.dtype) for m in (share / own[..., None], 1 / own - noise)
    )
    guess = (share * away).sum(-1).movedim(-1, 1) + mean[..., None, None]
    return guess, more.movedim(-1, 1)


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


class Spectra(nn.Module):
    """A prior for the log of the light along the log of the wavelength, the same for
    every place.

    Around a mean spectrum, a level that is free, a slope, a slope that walks at random,
    which bends the spectrum smoothly, and a light that walks at random, which roughens
    it. The weights start where a fit to the light of the 99 training fields, brought to
    one sharpness, has them."""

    at: Tensor  # the log of the wavelengths of the knots

    def __init__(self) -> None:
        super().__init__()
        at = torch.linspace(math.log(0.22), math.log(29.8), KNOTS)
        self.register_buffer("at", at, persistent=False)
        self.mean = nn.Parameter(
            F.pad(
                torch.tensor([-1.31, -0.29, 0.25, 0.12, 0.48, 0.45, 0.37, 0.04]), (0, 4)
            )
        )
        self.spread = nn.Parameter(torch.tensor([-0.38, -0.29, -3.48]))  # log variance

    def forward(self, wave: Tensor) -> tuple[Tensor, Tensor]:
        """The mean ``(N, B)`` and the covariance ``(N, B, B)`` of the bands at the
        wavelengths ``wave``, in micron."""
        device = _work_device(wave)
        x, at, height, spread = (
            _to(m, device, torch.float64)
            for m in (torch.log(wave), self.at, self.mean, self.spread)
        )
        near = torch.exp(-(((x[..., None] - at) / at.diff()[0]) ** 2) / 2)
        slope, bend, rough = torch.exp(spread)
        x = x - x.amin(1, True)
        low, high = (
            f(x[:, :, None], x[:, None]) for f in (torch.minimum, torch.maximum)
        )
        tilt = x - x.mean(1, True)
        prior = (
            FREE
            + slope * tilt[:, :, None] * tilt[:, None]
            + bend * low**2 * (3 * high - low) / 6
            + rough * low
        )
        return _to(near @ height, wave.device, wave.dtype), prior


class Colour(NamedTuple):
    """The log of a band's light over what the other bands tell of it, ``(N, B, H, W)``."""

    mean: Tensor
    variance: Tensor
    miss: Tensor  # square of the last miss, in units of its expected error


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
    far: (
        Tensor  # (N, B, 1, 1), variance of what the others tell of a band without noise
    )
    mean: Tensor  # (N, B), of the log of the light
    prior: Tensor  # (N, B, B), its covariance
    there: Tensor  # 1 for a band with exposures, else 0
    deaf: Tensor  # variance that keeps a band without exposures from being heard
    last: Tensor  # (N * B, 1, 7, 7), the filter after the finest level
    unit: Tensor  # log of the unit
    light: Tensor  # as in Bands
    spread: Tensor  # (N, B, B), by which the blur of the second band is too narrow for the first
    blur: Tensor  # (N * B, 1, 1), variance of the blur per axis, in cells
    side: Tensor  # log of the side of a finest cell over the width of the blur


def tree(data: Tensor, weight: Tensor, told: Told, levels: int) -> list[Data]:
    """The maps of a record summed four by four, again and again: the data of every level,
    the finest first."""
    # one value lies on few of the cells that its pixel covers, and in some with a weight
    # below zero
    bands = zip(weight.clamp(min=0).flatten(0, 1), told.blur, strict=True)
    near = torch.cat([widen(w[None, None], v[None]) for w, v in bands])
    near = near.view_as(weight)
    # further out than the data reach, only the rounding of the transform is left
    seen = (near > 1e-3 * near.amax((-1, -2), True)).to(data.dtype)
    first = Data(data, weight, seen, torch.ones_like(seen), 1 - seen)
    return upward(first, told, 0, levels)


def upward(data: Data, told: Told, level: int, levels: int) -> list[Data]:
    """The data of ``level`` and of all coarser ones, of ``levels`` in all."""
    out = [data]
    for k in range(level, levels - 1):
        # the blur makes the light of neighbours alike, the more the smaller they are
        square = torch.exp(2 * (told.side + k * math.log(2)))
        out.append(out[-1].coarser(square / (1 + square)))
    return out


class Rule(nn.Module):
    """The learned prior. ``forward`` takes the data and weight maps ``(N, B, H, W)`` of a
    record, in units of each band."""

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
        # quiet, and how much the data count in them
        self.out = nn.Conv2d(c, OUTPUTS, 1)
        nn.init.normal_(self.out.weight, std=0.01)
        self.out.bias = nn.Parameter(torch.tensor([0.3, 0, 0.3, 0, 0, 0, -4.0, 0]))
        # how much one band's structure sets the prior scale of another
        self.pair = small_net(2 * ABOUT, 1)
        r2 = torch.tensor([[i * i + j * j for j in range(-3, 4)] for i in range(-3, 4)])
        radii = torch.unique(r2)
        self.register_buffer("ring", torch.searchsorted(radii, r2), persistent=False)
        self.rings = len(radii)
        # of one band: how much it hears itself, share of its light, floor, scatter of its
        # colour and its drift, last filter
        self.one = small_net(ABOUT, 5 + self.rings)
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
        sigma2 = (bands.fwhm / FWHM / bands.cell) ** 2
        scatter, drift = (
            (0.02 * torch.exp(2 * one[..., k])).view(n, b, 1, 1) for k in (3, 4)
        )
        mean, prior = self.spectra(bands.wave)
        # to a band that no exposure covers nobody listens
        deaf = NOTHING * (1 - there)
        _, far = others(one.new_zeros(n, b, b, 1, 1), scatter + deaf, mean, prior)
        last = one[..., 5:][..., self.ring]
        last = last - last.sum((-1, -2), True) * (self.ring == 0)  # keeps the light
        return Told(
            about=about.view(n * b, ABOUT, 1, 1),
            film=self.film(about).view(n * b, 3, 2, self.width, 1, 1),
            mix=eye * torch.tanh(one[..., :1]) + (1 - eye) * other,
            own=torch.exp(-1.2 + one[..., 1]).view(n, b, 1, 1),
            floor=self.floor * torch.exp(one[..., 2]).view(n, b, 1, 1),
            scatter=scatter,
            drift=drift,
            far=far,
            mean=mean,
            prior=prior,
            there=there,
            deaf=deaf,
            last=last.view(n * b, 1, 7, 7),
            unit=log_unit.view(n, b, 1, 1),
            light=bands.light.view(n, b, 1, 1),
            spread=(sigma2[:, :, None] - sigma2[:, None]).clamp(min=0),
            blur=sigma2.view(n * b, 1, 1),
            side=torch.log(bands.cell / bands.fwhm).view(n, b, 1, 1),
        )

    def _given(self, x: Tensor) -> Tensor:
        """``x`` as a number that the training does not move through this use of it. Once
        trained, the network passes the gradient on."""
        return x.detach() if self.training else x

    def _step(self, state: State, data: Data, level: int, told: Told) -> State:
        """One level: ``state`` is that of the coarser one, on the cells of this one."""
        sky, _, h, parent, colour = state
        n, b, rows, columns = sky.shape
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
                torch.full_like(sky, 0.3 * level),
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
        calm, active = (
            update(
                torch.tanh(shift) * scale,  # one scale at most, without data
                (torch.exp(2.5 * torch.tanh(wide / 2.5)) * scale) ** 2,
                r,
                w,
            )
            for (wide, shift), scale in ((o[:2], quiet), (o[2:4], loud))
        )
        # which of the two it is: by the coarser cell, by what the layers see around it,
        # and by the data of all bands
        trust = torch.exp(1.5 * torch.tanh(o[7].mean(1, True)))
        odds = self.stay * parent + o[6].mean(1, True)
        p = torch.sigmoid(odds + trust * (active[2] - calm[2]).sum(1, True))
        sky = sky + calm[0] + p * (active[0] - calm[0])
        variance = (
            calm[1]
            + p * (active[1] - calm[1])
            + p * (1 - p) * (active[0] - calm[0]) ** 2
        )
        if b > 1:
            sky, variance, colour = self._hear(
                sky, variance, o[4], o[5], told.spread / 4**level, told, colour
            )
        return State(sky, variance, z, p, colour)

    def _hear(
        self,
        sky: Tensor,
        variance: Tensor,
        change: Tensor,
        free: Tensor,
        spread: Tensor,
        told: Told,
        colour: Colour | None,
    ) -> tuple[Tensor, Tensor, Colour]:
        """Average each band with what the others tell of it, in its own colour. The data
        of this level correct the colour that the coarser one left."""
        # the sky where it is well above its error, else the error
        bright = ((sky + (sky**2 + 4 * variance).sqrt()) / 2).clamp(min=1e-4)
        y = as_shown(bright, spread) + told.unit[:, None]
        noise = variance / bright**2 + told.scatter + told.deaf
        guess, far = others(y, noise, told.mean, told.prior)
        guess = guess - told.unit
        free = torch.exp(1.0 + 3 * torch.tanh(free / 3))
        if colour is None:
            mean, loose = 0.0, (far + told.scatter) * free
        else:
            noise = (far - told.far).clamp(min=0)
            mean, loose = colour.mean, colour.variance + (told.drift + noise) * free
        # the data of a band can correct a change of its colour. Without data, a change is
        # only what the training fields had, so it is one standard deviation of the guess
        # at most
        reach = torch.where(told.there > 0, 1.0, (far + told.scatter).sqrt())
        mean = mean + torch.tanh(change) * reach
        heard = torch.exp((guess + mean).clamp(-12, 12))
        # a colour can miss a share of the light: of what the others tell, or of what the
        # band itself has seen beyond its noise, which no other band may have
        light = heard**2 + self._given(sky**2 - variance).clamp(min=0)
        gain = variance / (variance + (light * loose).clamp(min=1e-12))
        # what this level's data say of the colour: nothing where the band has no exposures
        seen = told.there * (sky**2 - variance).clamp(min=0) / variance
        miss, more = torch.log(bright) - guess - mean, 1 + loose * seen
        colour = Colour(
            mean + loose * seen / more * miss,
            loose / more,  # not loose * (1 - ...), which rounding can take below zero
            self._given(around(miss**2 * seen / more)),
        )
        return sky + gain * (heard - sky), variance * (1 - 0.999 * gain), colour

    def descend(
        self,
        maps: Sequence[Data],
        told: Told,
        state: State | None = None,
        to: int = 0,
    ) -> list[State]:
        """What every level leaves, from the coarsest to level ``to``.

        ``maps`` holds the data of all levels, the finest first. ``state`` is what the level
        above them left, if there is one."""
        states = []
        for level in reversed(range(to, len(maps))):
            data = maps[level]
            shape = int(data.sum.shape[-2]), int(data.sum.shape[-1])
            if state is None:
                blank, kind = torch.zeros_like(data.sum), short(data.sum.device)
                hidden = blank.new_zeros(blank[..., 0, 0].numel(), self.width, *shape)
                state = State(blank, blank, hidden.to(kind), blank[:, :1], None)
            else:
                state = state.each(partial(up, shape=shape))
            state = self._step(state, data, level, told)
            states.append(state)
        return states

    def overview(self, maps: Sequence[Data], told: Told, to: int) -> State:
        """What the levels from the coarsest to level ``to`` leave, as the mean over four
        turned maps: the sky has no preferred direction.

        ``maps`` holds the data of all levels, the finest first."""
        sides = []
        for turn in range(4):
            there, back = (
                partial(torch.rot90, k=k, dims=(-2, -1)) for k in (turn, -turn)
            )
            data = Data(*map(there, maps[to]))
            turned = [*maps[:to], *upward(data, told, to, len(maps))]
            sides.append(self.descend(turned, told, to=to)[-1].each(back))
        first = sides[0]
        sky, variance, loud = (
            torch.stack(m).mean(0)
            for m in zip(*((s.sky, s.variance, s.loud) for s in sides), strict=True)
        )
        colour = first.colour and Colour(
            *(
                torch.stack(m).mean(0)
                for m in zip(*(s.colour for s in sides), strict=True)
            )
        )
        # what the layers know has a direction, so it is that of the map as it lies
        return State(sky, variance, first.hidden, loud, colour)

    def forward(
        self, data: Tensor, weight: Tensor, bands: Bands, levels: int | None = None
    ):
        """The blurred sky at the finest level, its variance over one value, and ``(level,
        mean, variance)`` for every level, the coarsest first.

        There are as many levels as it takes until one cell covers the map, or ``levels``."""
        told = self.told(bands, (weight.sum((-1, -2), True) > 0).to(data.dtype))
        maps = tree(data, weight, told, levels or depth(*data.shape[-2:]))
        states = self.descend(maps, told)
        sky, variance = self.finish(states[-1], weight, told)
        order = reversed(range(len(maps)))
        found = [(k, s.sky, s.variance) for k, s in zip(order, states, strict=True)]
        return sky, variance, found

    def finish(self, state: State, weight: Tensor, told: Told) -> tuple[Tensor, Tensor]:
        """The sky ``(N, B, H, W)`` after the finest level, and its variance over one value.
        ``weight`` is that of the finest level."""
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
    for band, one in zip(record.bands, depth.tolist(), strict=True):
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


def cut(maps: Tensor, box: _Box, level: int = 0) -> Tensor:
    """The part of ``maps`` in a box of the finest level, on the cells of ``level``."""
    rows, columns = (slice(s.start >> level, -(-s.stop >> level)) for s in box)
    return maps[..., rows, columns]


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


def look(
    rule: Rule, record: Record, filters: Mapping[str, tuple[float, float]], size: int
) -> Iterator[tuple[Tile, Seen]]:
    """What the rule makes of a record, in tiles of about ``size`` cells along a side. It
    reads the bands in order of wavelength.

    The levels that fit into one tile are those of the whole record. Only the finer ones
    go tile by tile, so every tile knows of the light around it."""
    names, like = record.bands, record.data
    order = sorted(range(len(names)), key=lambda b: filters[names[b]][0])
    unit, cell = units(record), _pitch(record.target)
    device, photon = unit.device, record._noise_or_zeros()[:, 1]

    def column(values: Sequence[float] | Tensor) -> Tensor:
        values = _as_tensor(values, device=device, dtype=torch.float64)
        return _to(values[order][None], like.device, torch.float32)

    bands = Bands(
        wave=column([filters[b][0] for b in names]),
        width=column([filters[b][1] for b in names]),
        fwhm=column(widths(record) * cell),
        cell=column([cell] * len(names)),
        unit=column(unit),
        light=column(_to(photon, device, torch.float64) * unit),
    )
    unit = _to(unit, like.device, torch.float32)
    scale = unit[:, None, None]
    data, weight = (
        (m.to(torch.float32) * by)[order][None]
        for m, by in ((record.data[:, 0], scale), (record.weight[:, 0, 0], scale**2))
    )
    told = rule.told(bands, (weight.sum((-1, -2), True) > 0).to(data.dtype))
    shape = record.target.shape
    maps = tree(data, weight, told, depth(*shape))
    halvings = math.ceil(math.log2(max(1.0, math.sqrt(math.prod(shape)) / size)))
    fine = min(max(halvings, SIDES), len(maps) - 1)
    wide = rule.overview(maps, told, fine)
    back = torch.argsort(torch.tensor(order, device=like.device))
    for tile in tiles(shape, size, 2**fine):
        own = [data.cut(tile.box, k) for k, data in enumerate(maps[:fine])]
        state = wide.each(partial(cut, box=tile.box, level=fine))
        state = [state, *rule.descend(own, told, state)][-1]
        sky, variance = rule.finish(state, cut(weight, tile.box), told)
        yield (
            tile,
            Seen(
                sky[0, back] * scale,
                variance[0, back] * scale**2,
                unit,
                state.hidden[back],
            ),
        )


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
    grid, like = (record.target, record.bands), record.data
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


def last_solve(seen: Seen, record: Record) -> Solved:
    """The solve with the blur of every exposure, about what the rule has seen."""
    first, whole = complete(seen, record)
    prior = replace(first, variance=stated(first) + FAR**2 * whole)
    final = infer(record, Around(prior))
    return Solved(seen, first, final, record._lit(first))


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
    for b in range(len(first.bands)):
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
        filters: pivot wavelength and width (the integral of the transmission over its
            maximum), in micron, of every band of the record.
        tile: side, in cells, of the squares in which the fine levels and the last solve go
            through a large record. This bounds their memory: about 1 kB per cell and band
            of a square. The squares overlap by a quarter.
        rule: the network that reads the record. ``None`` takes the weights that come with
            torchsky.
        sure: the network that weighs the last solve. ``None`` does the same.
        squares: the network that knows how wrong the sky is. ``None`` does the same.
    """

    filters: Mapping[str, tuple[float, float]] = field(default_factory=lambda: FILTERS)
    tile: int = 1024
    rule: Rule | None = None
    sure: Sure | None = None
    squares: Squares | None = None

    def __call__(self, record: Record) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        unknown = [b for b in record.bands if b not in self.filters]
        if unknown:
            raise KeyError(
                f"no wavelength for {', '.join(unknown)}; pass "
                "Learned({**FILTERS, name: (pivot, width)}), in micron"
            )
        rule, sure, squares = _packaged()
        device = record.data.device
        rule = _to(self.rule or rule, device)
        sure = _to(self.sure or sure, device)
        squares = _to(self.squares or squares, device)
        width, (rows, columns) = widths(record), record.target.shape
        mean = torch.empty_like(record.data)
        variance = torch.empty_like(mean[:, 0])  # in units of the noise
        noise = torch.ones_like(variance[:, :1, :1])
        known = variance.new_empty(  # of squares of two by two cells
            (len(mean), KNOWN, -(-rows // 2), -(-columns // 2)), dtype=torch.float32
        )
        for tile, seen in look(rule, record, self.filters, self.tile):
            light, cells = settle(last_solve(seen, part(record, tile.box)), sure)
            wrong, halved = squares(cells, 1, width), _sums.halve(cells.detach())
            for whole, new, level in (
                (mean, light, 0),
                (variance, wrong, 0),
                (known, halved, 1),
            ):
                cut(whole, tile.place, level).copy_(cut(new, tile.keep, level))
            noise = _to(seen.unit, device, noise.dtype)[:, None, None] ** 2
        shared = squares.shared(variance, known, width)
        return mean, variance * noise, tuple(s.to(noise) * noise for s in shared)
