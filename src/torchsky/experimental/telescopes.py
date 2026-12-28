"""The public exposures of any telescope, opened by one function.

**What it is.** Every archive writes its calibrated exposures in its own way. The unit,
the flags, what the stated noise holds, the frame of the positions and the files of the
blur all differ. :func:`open_exposures` turns them into
:class:`~torchsky.experimental.record.Exposure` objects that all mean the same: light
above the background in MJy/sr, the noise of a pixel without a source, what light adds to
that noise, the pixels to use, where they point and how they were blurred.

**One entry for each instrument.** What differs stands in a table, ``instruments.toml``: a
few lines for each camera, with formulas in the words of its files. So another camera needs
an entry and no code. The table explains its lines. It has JWST's NIRCam, ACS and WFC3 on
Hubble, both cameras of Euclid, WISE, GALEX in the ultraviolet, the X-ray cameras of
XMM-Newton, and ZTF on the ground.

**Where the blur comes from.** The makers of a telescope publish tables of its blur, or a
formula. :func:`blur_files` says which tables a set of exposures needs, and where they are.
Nothing here uses the network. From the ground every exposure has a blur of its own, which
:func:`~torchsky.experimental.psf.measure_psf` finds from the stars on it.

**What is approximate.** The background of a detector is one number, the level of its
darkest parts, unless the archive has an image of it. The blur is the mean over the
detector, unless more ``modes`` are asked for. That of XMM is one profile for the whole
field, and the light of its sources is right to a tenth. A filter without a table takes
those of its neighbours in wavelength. The images of
real stars then differ from the blur by 2 to 3% for JWST and by 5 to 8% for ACS (root mean
square, of their own). Each blur states how much of the flux of a source it gets wrong, as
measured between dates, and the errors of bright fluxes and of changes count it.
:func:`~torchsky.experimental.record.calibrate` finds what is left of the background, the
pointing and the cosmic rays, once there is a first sky.

**Promotion needs**: more cameras on the ground than one, and an instrument whose pixels
have a wavelength each, such as SPHEREx. The module grew out of campaign ``sky_record`` of
``torchsky-harness``, which opened the 254 fields that taught and tested the prior
``Learned``.
"""

from __future__ import annotations

import math
import os
import re
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from fnmatch import fnmatchcase
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
import torchfits
from torch import Tensor

from .._instruments import Entry, band, entries, value
from ..device import _to
from ..map.observation import Target
from ..wcs.core import WCS, DistortionLookupTable
from .record import Exposure, Response, _window
from .render import PSFModes

__all__ = ["blur_files", "open_exposures"]

_Path = str | os.PathLike[str]

# Side, in pixels, of the blocks whose medians give the background.
_BLOCK = 64
# So many values of a detector are enough for a median.
_SOME = 2**18
# Of an exposure whose blur is still to be measured.
_UNKNOWN = Response(torch.ones(1, 1, 1))
# What the header says of a wheel with no filter in it.
_EMPTY = re.compile(r"(CLEAR\w*|N/A|NONE|)", re.IGNORECASE)


class _Values(NamedTuple):
    """What a detector recorded, in MJy/sr."""

    data: Tensor  # above the background
    variance: Tensor  # of a pixel without a source
    mask: Tensor  # of the values to use, those in doubt among them
    light: Tensor | float  # the variance that a unit of light adds
    doubt: Tensor | None = None  # of the values that the archive takes for cosmic rays

    def part(self, rows: slice, columns: slice, device: Any) -> _Values:
        """Some rows and columns of the detector, on a device of their own."""
        whole = (rows.stop - rows.start, columns.stop - columns.start)

        def cut(m: Any) -> Any:
            if not isinstance(m, Tensor):
                return m
            return _to(m if m.shape == whole else m[rows, columns].clone(), device)

        return _Values(*map(cut, self))


# ------------------------------------------------------------------ files
class _File:
    """The headers of a FITS file, and its images by their names."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        self.path = path
        count = torchfits.read_num_hdus(str(path))
        self.heads = [dict(torchfits.read_header(str(path), i)) for i in range(count)]
        self.names: dict[tuple[str, int], int] = {}
        for i, h in enumerate(self.heads):
            name = str(h.get("EXTNAME", "")).strip().upper()
            self.names.setdefault((name, int(h.get("EXTVER", 1))), i)

    def image(self, name: str, version: int = 1) -> Tensor:
        try:
            at = self.names[name, version]
        except KeyError:
            raise ValueError(f"{self.path.name} has no image {name}") from None
        return torchfits.read(str(self.path), hdu=at)


class _Detector:
    """One image of a file with the words of its headers, by the names in an entry."""

    def __init__(self, file: _File, entry: Entry, hdu: int) -> None:
        self.file, self.entry, self.hdu, self.header = file, entry, hdu, file.heads[hdu]
        self.version = int(self.header.get("EXTVER", 1))
        name, wanted = _word(self.header, "EXTNAME"), _first(entry)
        # the name of the detector is where that of the extension has a star
        before, star, after = wanted.partition("*")
        self.name = name[len(before) : len(name) - len(after)] if star else name

    def __call__(self, name: str) -> Any:
        """An image as numbers, or what a word of the headers says."""
        if name in self.entry["images"]:
            image = self.image(self.entry["images"][name]).float()
            if name in (none := self.entry.get("none", {})):
                image = torch.where(
                    image == torch.tensor(float(none[name])), math.nan, image
                )
            return image
        for header in (self.header, self.file.heads[0], self.entry.get("absent", {})):
            for key in (name, name.replace("_", "-")):
                if key in header:
                    return header[key]
        raise ValueError(f"{self.file.path.name} does not say {name}")

    def image(self, where: Any) -> Tensor:
        """The image that an entry puts there: in the file, or in one beside it."""
        if where == "":
            return torchfits.read(str(self.file.path), hdu=self.hdu)
        if isinstance(where, str):
            return self.file.image(where.replace("*", self.name), self.version)
        path, (old, new) = self.file.path, where
        letters = {"*": ".*?", "?": "."}
        old = "".join(letters[c] if c in letters else re.escape(c) for c in old)
        first = path.with_name(re.sub(old, lambda _: new, path.name))
        stem = first.name.removesuffix(".gz")
        for beside in (first.name, stem, f"{stem}.gz"):
            if first.name != path.name and (found := path.with_name(beside)).is_file():
                return torchfits.read(str(found))
        raise FileNotFoundError(f"no {stem} beside {path}")

    def number(self, key: str) -> Any:
        """What the formula of a line comes to, a number or an image. It may be another one
        for each filter, or for what a word of the headers says."""
        formula = self.entry[key]
        if isinstance(formula, Mapping):
            word, ways = next(iter(formula.items()))
            if isinstance(ways, Mapping):
                formula = _way(ways, str(self(word)))
            else:
                formula = formula[self.filter]
        return value(formula, self)

    @cached_property
    def filter(self) -> str:
        """The narrowest filter in the wheels: light passes all of them."""
        known = self.entry["filters"]
        if "filter" not in self.entry:
            [name] = known
            return name
        used = [str(self(key)).strip() for key in self.entry["filter"]]
        used = [name for name in used if not _EMPTY.fullmatch(name)]
        strange = [name for name in used if name not in known]
        if strange or not used:
            names = " and ".join(strange) or "nothing"
            raise ValueError(
                f"{self.file.path.name} was taken through {names}, which is no filter "
                "in the table of instruments"
            )
        return min(used, key=lambda name: known[name][1])

    @cached_property
    def wcs(self) -> WCS:
        header = self.header
        if frame := self.entry.get("frame"):
            old = ("RADECSYS", "EQUINOX")
            header = {k: v for k, v in header.items() if k not in old}
            header |= {"RADESYS": frame}
        return WCS(header, **self._lookup())

    @property
    def band(self) -> str:
        return band(self.entry, self.filter)

    @property
    def passband(self) -> tuple[float, float]:
        """Pivot wavelength and width of the filter, in micron."""
        pivot, width = self.entry["filters"][self.filter]
        return float(pivot), float(width)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.header["NAXIS2"]), int(self.header["NAXIS1"])

    @property
    def corner(self) -> tuple[int, int]:
        """(x, y) of the first pixel on the whole detector."""
        x, y = (round(value(f, self)) for f in self.entry.get("corner", (0, 0)))
        return x, y

    @property
    def time(self) -> float | None:
        """When the exposure was taken, in days (MJD)."""
        if "time" not in self.entry:
            return None
        said = self.number("time")
        if isinstance(said, str):  # such as 2009-07-29T04:07:27
            day = datetime.fromisoformat(said.strip()).replace(tzinfo=None)
            return (day - datetime(1858, 11, 17)) / timedelta(days=1)
        return float(said)

    def unit(self) -> float:
        """What one unit of the data is worth, in MJy/sr."""
        file, said = self.file.path.name, str(self.header.get("BUNIT", "")).strip()
        wanted = self.entry.get("unit")
        if wanted and said.upper() != wanted:
            raise ValueError(f"{file} is not in {wanted}")
        if "jansky" not in self.entry:
            if said.replace(" ", "").upper() != "MJY/SR":
                raise ValueError(f"{file} is not in MJy/sr")
            return 1.0
        if "area" in self.entry:
            area = self.number("area") / 3600**2
        else:
            area = self.wcs.pixel_area()
        return self.number("jansky") / 1e6 / (area * math.radians(1.0) ** 2)

    def values(self) -> _Values | None:
        """The light, its noise and the values to use. ``None`` without a good part."""
        entry, unit = self.entry, self.unit()
        data = self.number("data") if "data" in entry else self("data")
        stated = self.number("variance") if "variance" in entry else torch.ones(())
        mask, doubt = self._flags(data.shape)
        mask &= torch.isfinite(data) & torch.isfinite(stated) & (stated > 0)
        if "linear" in entry:
            mask &= data <= self.number("linear")
        sure = mask if doubt is None else mask & ~doubt
        if "background" in entry:
            # with a background, an entry states the noise too
            level, blank = self.number("background"), math.nan
        elif dark := _darkest(data, sure):
            level, blank = dark
        else:
            return None
        if "blank" in entry:
            blank = self.number("blank")
        if "electrons" in entry:
            light = 1 / self.number("electrons")
        else:
            light = _photons(_some(stated, sure), _some(data, sure), level, blank)
        if "variance" not in entry:
            variance = blank * torch.ones_like(data)
            mask &= torch.isfinite(variance) & (variance > 0)
        else:
            # An archive counts the photons of the value itself, which would give a value
            # that happens to be low a small variance, but none for a value below zero. They
            # go out as a share, so that the pattern of the flat field stays.
            own = light * (data.clamp(min=0) - level)
            usual = float(_some(stated - own, sure).median())
            variance = stated * usual / (usual + torch.where(mask, own, 0.0))
            mask &= variance > 0  # else a dead value: less than a sky without photons
            variance = _believed(variance, mask, usual)
        if isinstance(light, Tensor):
            light = torch.where(mask, light, 0.0)
        above = torch.where(mask, data - level, 0.0)
        return _Values(above * unit, variance * unit**2, mask, light * unit, doubt)

    def exposure(self, values: _Values, wcs: WCS, response: Response) -> Exposure:
        pointing, gain = (
            float(self.number(k)) if k in self.entry else None
            for k in ("pointing_error", "gain_error")
        )
        return Exposure(
            values.data,
            values.variance,
            wcs,
            response,
            self.band,
            values.mask,
            self.time,
            photon=values.light,
            doubt=values.doubt,
            passband=self.passband,
            pointing_error=pointing,
            gain_error=gain,
        )

    def _flags(self, shape: torch.Size) -> tuple[Tensor, Tensor | None]:
        """The values that no flag spoils, and those that may be hit by a cosmic ray."""
        if "flags" not in self.entry["images"]:
            return torch.ones(shape, dtype=torch.bool), None
        flags = _spread(self.image(self.entry["images"]["flags"]), shape).long()
        spoil, fine, ray = (
            _bits(self.entry.get(k)) for k in ("spoil", "fine", "doubt")
        )
        others = (flags & ~(spoil | fine | ray)) > 0
        hit = (flags & ray) > 0
        spoiled = ((flags & spoil) > 0) & ~(hit & ~others) if spoil else others
        if not ray:
            return ~spoiled, None
        if grow := self.entry.get("grow", 0):
            hit = F.max_pool2d(hit.float()[None, None], 2 * grow + 1, 1, grow)[0, 0] > 0
        return ~spoiled, hit

    def _lookup(self) -> dict[str, Any]:
        """The tables of the distortion, under the names that ``WCS`` gives them."""
        out = {}
        for name, extension, use, card in (
            ("cpdis", "WCSDVARR", "CPDIS", "DP"),
            ("det2im", "D2IMARR", "D2IMDIS", "D2IM"),
        ):
            for axis in (1, 2):
                if _word(self.header, f"{use}{axis}") != "LOOKUP":
                    continue
                said = str(self.header[f"{card}{axis}"])
                version = int(float(said.split("EXTVER:")[1]))
                h = self.file.heads[self.file.names[extension, version]]
                out[f"{name}{axis}"] = DistortionLookupTable(
                    self.file.image(extension, version).double(),
                    *((h[f"{k}1"], h[f"{k}2"]) for k in ("CRPIX", "CRVAL", "CDELT")),
                )
        return out


def _word(header: Mapping[str, Any], key: str) -> str:
    return str(header.get(key, "")).strip().upper()


def _way(ways: Mapping[str, Any], said: str) -> Any:
    """The first line whose pattern fits what a header says."""
    for like, line in ways.items():
        if fnmatchcase(said.strip().upper(), like.upper()):
            return line
    raise ValueError(f"the table of instruments has no line for {said!r}")


def _first(entry: Entry) -> Any:
    """Where the first image of an entry is, which tells the positions."""
    return next(iter(entry["images"].values()))


def _bits(flags: int | list[int] | None) -> int:
    """One number with the bits of all these flags."""
    return sum([flags] if isinstance(flags, int) else flags or [])


def _spread(image: Tensor, shape: torch.Size) -> Tensor:
    """An image, each pixel of which may stand for a square of those of ``shape``."""
    side = shape[0] // image.shape[0]
    if image.shape != shape:
        image = image.repeat_interleave(side, 0).repeat_interleave(side, 1)
    if image.shape != shape:
        raise ValueError("the images of an exposure must show the same part of the sky")
    return image


def _darkest(data: Tensor, keep: Tensor) -> tuple[float, float] | None:
    """The level of the darkest parts of an image, and the variance of its values there.

    A tenth of its blocks have a lower median than that level. The variance is that of the
    differences between values two columns apart: they hold no slope of the light, and no
    charge spreads so far. The middle two thirds of them tell, which faint sources hardly
    change. ``None`` if no block has values for more than half of its pixels."""
    side = min(_BLOCK, *data.shape)
    blocks = torch.where(keep, data, math.nan).unfold(0, side, side)
    blocks = blocks.unfold(1, side, side).flatten(0, 1)
    blocks = blocks[torch.isfinite(blocks).float().mean((1, 2)) > 0.5]
    if not len(blocks):
        return None
    middle = blocks.flatten(1).nanmedian(-1).values
    level = float(torch.quantile(middle, 0.1))
    dark = blocks[middle <= level]
    apart = dark[..., 2:] - dark[..., :-2]
    low, high = torch.quantile(
        _some(apart, torch.isfinite(apart)), torch.tensor([0.1587, 0.8413])
    )
    return level, float((high - low) / 2) ** 2 / 2


def _believed(variance: Tensor, mask: Tensor, usual: float) -> Tensor:
    """The variance of every value, for an archive that states next to no noise for a few.

    Most of these have a flag. But one in 25,000 of WISE has none, and would count as much
    as hundreds of others. So no value counts for more than twice the usual one, unless
    those around it do too, as in the deep part of a mosaic. A value that is not used gets
    the usual variance. This tells what the exposure is like where a mask hides all of it."""
    variance = torch.where(mask, variance, usual)
    y, x = torch.nonzero(variance < usual / 2, as_tuple=True)
    if len(y):
        rows, columns = (n - 1 for n in variance.shape)
        beside = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        around = torch.stack(
            [
                variance[(y + i).clamp(0, rows), (x + j).clamp(0, columns)]
                for i, j in beside
            ]
        )
        least = around.median(0).values.clamp(max=usual) / 2
        variance[y, x] = torch.maximum(variance[y, x], least)
    return variance


def _some(image: Tensor, sure: Tensor) -> Tensor:
    """Enough of the good values of an image for a median."""
    good = image[sure]
    return good[:: max(1, len(good) // _SOME)]


def _photons(
    stated: Tensor, data: Tensor, level: float, blank: float | Tensor
) -> float:
    """The variance that a unit of light adds, by the variances that an archive states.

    The highest hundredth of the values tells, held against the lowest: noisy pixels are
    among both. In a crowded field all values above ten times the noise ``blank`` tell, or
    the highest hundredth would be stars that saturate early. Their light comes from fewer
    reads, with up to 20 times the variance for the same light in JWST's infrared cameras."""
    low, high = torch.quantile(data, torch.tensor([0.01, 0.99]))
    light = data.clamp(min=0) - level
    clear = level + 10 * float(torch.as_tensor(blank).median()) ** 0.5
    if clear < high:  # never for a NaN
        high = torch.tensor(clear)
    more, brighter = (
        x[data >= high].median() - x[data <= low].median() for x in (stated, light)
    )
    return float(more / brighter)


def _open(files: _Path | Iterable[_Path], more: _Path | None) -> Iterator[_Detector]:
    """The detectors of some files, before their values are read."""
    table = entries(None if more is None else Path(more))
    known = {name: entry for name, entry in table.items() if "match" in entry}
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    for path in files:
        file = _File(Path(path))
        top = file.heads[0]
        for entry in known.values():
            if all(
                fnmatchcase(_word(top, key), str(said).upper())
                for key, said in entry["match"].items()
            ):
                break
        else:
            kind = " ".join(_word(top, k) for k in ("TELESCOP", "INSTRUME", "DETECTOR"))
            raise ValueError(
                f"{file.path.name} is of {kind.strip() or 'no telescope'}, which is not in "
                "the table of instruments"
            )
        wanted = _first(entry).upper()
        images = [at for at, header in enumerate(file.heads) if "NAXIS2" in header]
        for at in images if wanted else images[:1]:
            if not wanted or fnmatchcase(_word(file.heads[at], "EXTNAME"), wanted):
                yield _Detector(file, entry, at)


# ------------------------------------------------------------------ blur
class _Source(NamedTuple):
    """A public table, and its part in the blur of an exposure."""

    url: str
    share: float = 1.0
    wider: float = 1.0  # by how much it is stretched

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[1]


def _sources(image: _Detector) -> tuple[_Source, ...]:
    """The public tables that make up the blur of an exposure."""
    blur, filters = image.entry.get("blur"), image.entry["filters"]
    if blur is None:
        raise ValueError(
            f"{image.band} has no public blur; measure_psf finds it from the stars"
        )
    if "profile" in blur:
        return ()
    tables = blur["tables"]
    if not isinstance(tables, Mapping):
        tables = {name: name for name in tables}
    out = []
    for near, share in _neighbours(image.filter, list(tables), filters).items():
        table = tables[near]
        if not isinstance(table, str):
            before, day, since = table
            table = since if (image.time or 0.0) > day else before
        said = {"filter": near, "detector": image.name, "table": table}
        url = blur["url"].format_map(_Said(image, said))
        wider = filters[image.filter][0] / filters[near][0]
        out.append(_Source(url, share, wider))
    return tuple(out)


class _Said(dict[str, Any]):
    """The words of an address: some of its own, and those of the headers."""

    def __init__(self, image: _Detector, own: dict[str, Any]) -> None:
        super().__init__(own)
        self.image = image

    def __missing__(self, key: str) -> Any:
        return self.image(key)


def _neighbours(name: str, have: list[str], filters: Entry) -> dict[str, float]:
    """The filters whose tables make that of ``name``, with their shares: its own table, or
    a straight line in wavelength between those on either side. Beyond the last, that one."""
    if name in have:
        return {name: 1.0}
    wave = {n: filters[n][0] for n in (name, *have)}
    below = max(
        (n for n in have if wave[n] <= wave[name]), key=lambda n: wave[n], default=None
    )
    above = min(
        (n for n in have if wave[n] > wave[name]), key=lambda n: wave[n], default=None
    )
    if below is None or above is None:
        return dict.fromkeys([n for n in (below, above) if n], 1.0)
    share = (wave[name] - wave[below]) / (wave[above] - wave[below])
    return {below: 1 - share, above: share}


class _Tables(NamedTuple):
    """A blur at some places of a detector."""

    values: Tensor  # (rows * columns, M, M), each of which sums to one
    fine: int  # values per pixel
    x: Tensor  # (columns,) detector pixels where they are
    y: Tensor  # (rows,)


def blur_files(
    files: _Path | Iterable[_Path], *, instruments: _Path | None = None
) -> dict[str, str]:
    """The public blur tables that a set of exposures needs: their names and addresses.

    Save them in one folder under these names, and give the folder to
    :func:`open_exposures`, which also explains ``instruments``. Only the headers of the
    exposures are read.
    """
    found = (s for image in _open(files, instruments) for s in _sources(image))
    return {s.name: s.url for s in found}


def _response(tables: _Tables, modes: int, error: float = 0.0) -> Response:
    """The blur of some tables: their mean, and the ``modes - 1`` strongest ways to differ.
    To the ``error`` of the tables comes what this leaves of how they differ."""
    if modes < 1:
        raise ValueError("modes must be one or more")
    values = tables.values.double()
    mean, count = values.mean(0), len(values)
    kept, made = mean[None], mean.expand_as(values)
    weights = None
    if modes > 1 and count > 1:
        u, s, v = torch.linalg.svd((values - mean).flatten(1), full_matrices=False)
        # some files repeat one table at every place
        rounding = torch.finfo(torch.float32).eps * float(values.norm())
        n = min(modes - 1, int((s > rounding).sum()))
        # so that the shares of a shape have a mean square of one over the places
        size = s[:n, None] / math.sqrt(count)
        kept = torch.cat([kept, (v[:n] * size).view(-1, *mean.shape)])
        shares = torch.cat([torch.ones_like(u[:, :1]), u[:, :n] * math.sqrt(count)], 1)
        shares = shares.view(len(tables.y), len(tables.x), -1).float()
        weights = _Between(shares, tables.x, tables.y)
        made = (mean.flatten() + (u[:, :n] * s[:n]) @ v[:n]).view_as(values)
    # the light of a star with the blur of each table, through the blur that is taken there
    light = (values * made).sum((1, 2)) / made.square().sum((1, 2))
    error = math.hypot(error, float((light - 1).square().mean().sqrt()))
    # in units of the light of a source per pixel
    psf = PSFModes(
        (kept * tables.fine**2).float(), oversample=tables.fine, pixel_integrated=True
    )
    return Response(psf, weights, error=error)


class _Between(NamedTuple):
    """Shares ``(rows, columns, Q)`` at some places, on straight lines between them."""

    shares: Tensor
    x: Tensor
    y: Tensor
    start: tuple[int, int] = (0, 0)  # pixel (x, y) where the positions begin

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        out: Tensor | float = 0.0
        shares = _to(self.shares, x.device, x.dtype)
        (i, s), (j, t) = (
            self._between(y + self.start[1], self.y),
            self._between(x + self.start[0], self.x),
        )
        for a, p in ((i, 1 - s), (i + 1, s)):
            for b, q in ((j, 1 - t), (j + 1, t)):
                near = shares[
                    a.clamp(max=len(self.y) - 1), b.clamp(max=len(self.x) - 1)
                ]
                out = out + (p * q)[..., None] * near
        assert isinstance(out, Tensor)
        return out

    @staticmethod
    def _between(at: Tensor, places: Tensor) -> tuple[Tensor, Tensor]:
        """The place before each position, and how far it is to the next one."""
        places = _to(places, at.device, at.dtype)
        if len(places) == 1:
            return torch.zeros_like(at, dtype=torch.long), torch.zeros_like(at)
        k = torch.searchsorted(places, at.contiguous(), right=True) - 1
        k = k.clamp(0, len(places) - 2)
        return k, ((at - places[k]) / (places[k + 1] - places[k])).clamp(0, 1)


def _moved(blur: Response, x: int, y: int) -> Response:
    """The same blur for a part of the detector that begins at pixel ``(x, y)``."""
    if not (x or y):
        return blur
    at = None if blur.at is None else (blur.at[0] - x, blur.at[1] - y)
    weights = blur.weights
    if isinstance(weights, _Between):
        start = weights.start
        weights = weights._replace(start=(start[0] + x, start[1] + y))
    elif callable(weights):
        weights = _Shifted(weights, x, y)
    return replace(blur, weights=weights, at=at)


class _Shifted(NamedTuple):
    weights: Callable[[Tensor, Tensor], Tensor]
    x0: int
    y0: int

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        return self.weights(x + self.x0, y + self.y0)


def _read_tables(path: Path, fine: int, turned: str = "") -> _Tables:
    """The blur in a file with ``fine`` values per pixel. One value is less than a blur
    needs, and is brought to four by the sum of sines and cosines through them."""
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    x = y = torch.zeros(1)
    if path.name.endswith((".tar.gz", ".tgz", ".tar")):
        values, x, y = _read_wise(path)
    else:
        count = torchfits.read_num_hdus(str(path))
        last = dict(torchfits.read_header(str(path), count - 1))
        if _word(last, "EXTNAME").startswith("DET"):
            values = _read_nisp(path, count, turned)
        elif _word(last, "EXTNAME") == "PSF_DATA":
            values = _read_vis(path, count)
        else:
            values, x, y = _read_grid(path)
    if values.shape[-1] % 2 == 0:
        values = _odd(values)
    if fine == 1:
        fine, values = 4, torch.stack([_finer(table, 4) for table in values])
    return _Tables(values / values.sum((1, 2), keepdim=True), fine, x, y)


def _odd(tables: Tensor) -> Tensor:
    """Tables ``(n, n)`` with an even ``n``, cut so that the brightest value is the middle."""
    n = tables.shape[-1]
    row, column = divmod(int(tables.mean(0).argmax()), n)
    half = min(row, column, n - 1 - row, n - 1 - column)
    return tables[
        :, row - half : row + half + 1, column - half : column + half + 1
    ].contiguous()


def _read_grid(path: Path) -> tuple[Tensor, Tensor, Tensor]:
    """A picture of a blur, or several at some columns and rows of a detector, which are named
    as STScI does."""
    head = dict(torchfits.read_header(str(path), 0))
    values = torchfits.read(str(path)).double()
    if values.ndim == 2:
        values = values[None]
    # some tables have lines of -0.1 along the border between two chips
    values = torch.where(values < -0.05, 0.0, values)
    columns, rows = (
        int(head.get(f"N{k}PSFs", head.get(f"N{k}PSFS", 1))) for k in ("X", "Y")
    )
    if columns * rows != len(values):
        raise ValueError(f"{path.name} does not say where its tables of a blur belong")
    x, y = (
        torch.tensor([float(head.get(f"{k}{i + 1:02d}", 0)) for i in range(n)])
        for k, n in (("IPSFX", columns), ("JPSFY", rows))
    )
    return values, x, y


def _read_vis(path: Path, count: int) -> Tensor:
    """The visible camera of Euclid: for each quadrant the terms of a polynomial over it, the
    first of which is its middle. The mean over all of them."""
    tables = []
    for k in range(1, count):
        n = int(torchfits.read_header(str(path), k)["PSFAXIS1"])
        terms = torchfits.read(str(path), hdu=k)["PSF_MASK"]
        tables.append(terms.reshape(-1, n, n)[0].double())
    return torch.stack(tables).mean(0, keepdim=True)


def _read_nisp(path: Path, count: int, turned: str) -> Tensor:
    """The infrared camera of Euclid. Half of its detectors are mounted upside down, and see
    its three-cornered blur so. Their tables are turned before the mean is taken."""
    tables = []
    for k in range(1, count):
        table = torchfits.read(str(path), hdu=k).double()
        name = _word(dict(torchfits.read_header(str(path), k)), "EXTNAME")
        tables.append(table.flip(0, 1) if fnmatchcase(name, turned) else table)
    return torch.stack(tables).mean(0, keepdim=True)


def _read_wise(path: Path) -> tuple[Tensor, Tensor, Tensor]:
    """WISE: a table for each of 9 by 9 parts of the detector, from an archive of files. The
    header of each names the pixels at the edges of its part, from one on."""
    tables = {}
    with tarfile.open(path) as tar, tempfile.TemporaryDirectory() as folder:
        one = Path(folder) / "one.fits"
        for entry in tar:
            name = entry.name.rsplit("/", 1)[-1]
            if not re.fullmatch(r"wise-w\d-psf-wpro-09x09-\d\dx\d\d\.fits", name):
                continue
            member = tar.extractfile(entry)
            assert member is not None
            one.write_bytes(member.read())
            torchfits.clear_file_cache()
            head = dict(torchfits.read_header(str(one), 0))
            x, y = (float(head[f"{k}LO"] + head[f"{k}HI"]) / 2 - 1 for k in "XY")
            tables[y, x] = torchfits.read(str(one)).double()
    y, x = (sorted(set(k)) for k in zip(*tables, strict=True)) if tables else ((), ())
    if not len(tables) == len(x) * len(y) == 81:
        raise ValueError(
            f"{path.name} holds {len(tables)} tables of a blur, not 9 by 9"
        )
    values = torch.stack([tables[k] for k in sorted(tables)])
    return values, torch.tensor(x), torch.tensor(y)


def _finer(table: Tensor, times: int) -> Tensor:
    """The values between those of a table ``(n, n)`` with an odd ``n``, of the band-limited
    function through them."""
    n = len(table)
    # an odd number again, and room for what the sines add at the edge
    wide = F.pad(table, [n // 2 + 1] * 4)
    m, dtype = len(wide), table.dtype
    at = torch.arange(times * (n - 1) + 1, dtype=dtype) / times + n // 2 + 1
    wave = torch.arange(m // 2 + 1, dtype=dtype)
    away = at[:, None] - torch.arange(m, dtype=dtype)
    share = 2 * torch.cos(2 * math.pi / m * wave * away[..., None])
    share[..., 0] = 1.0
    share = share.sum(-1) / m
    return share @ wide @ share.T


def _stretched(tables: _Tables, wider: float) -> _Tables:
    """The light spread ``wider`` times as far, as by a longer wavelength."""
    if wider == 1.0:
        return tables
    values = tables.values
    o = torch.linspace(-1, 1, values.shape[-1], dtype=values.dtype) / wider
    grid = torch.stack(torch.meshgrid(o, o, indexing="ij")[::-1], -1)
    values = F.grid_sample(
        values[:, None],
        grid.expand(len(values), -1, -1, -1),
        mode="bicubic",
        align_corners=True,
    )[:, 0]
    return tables._replace(values=values / values.sum((1, 2), keepdim=True))


def _mixed(parts: list[tuple[float, _Tables]]) -> _Tables:
    """The sum of some tables of one detector, with their shares, at the places of the one
    that has the most."""
    most = max((t for _, t in parts), key=lambda t: len(t.values))
    y, x = torch.meshgrid(most.y, most.x, indexing="ij")
    total = torch.zeros_like(most.values)
    for share, t in parts:
        there = torch.eye(len(t.values), dtype=t.values.dtype)
        there = there.view(len(t.y), len(t.x), -1)
        near = _Between(there, t.x, t.y)(x.flatten().double(), y.flatten().double())
        total = total + share * (near @ t.values.flatten(1)).view_as(total)
    return most._replace(values=total)


def _profile(image: _Detector) -> _Tables:
    """The blur by a formula of the distance from its middle, which each pixel takes the mean
    of. All of its light is taken to be within a radius."""
    blur, side = image.entry["blur"], 3600 * math.sqrt(image.wcs.pixel_area())
    fine, radius = 4, blur["radius"]
    n = math.ceil(radius / side * fine)
    at = torch.arange(-n, n + 1, dtype=torch.float64) / fine
    # the mean over a pixel, by the rule of Gauss for three points
    within = torch.tensor([-0.5, 0.0, 0.5], dtype=at.dtype) * math.sqrt(0.6)
    share = torch.tensor([5.0, 8.0, 5.0], dtype=at.dtype) / 18
    y = side * (at[:, None] + within)
    r = torch.hypot(y[:, :, None, None], y)
    light = value(blur["profile"], lambda name: r if name == "r" else image(name))
    light = torch.where(r <= radius, light, 0.0)
    values = torch.einsum("iajb,a,b->ij", light, share, share)[None]
    middle = torch.zeros(1)
    return _Tables(values / values.sum(), fine, middle, middle)


def _public(image: _Detector, folder: Path | None, modes: int) -> Response:
    """The blur of an exposure, from the public tables in a folder, or by a formula."""
    sources, parts, blur = _sources(image), [], image.entry["blur"]
    if not sources:
        return _response(_profile(image), 1, blur["error"])
    if folder is None:
        raise ValueError(
            f"the blur of {image.band} needs a folder with the tables that blur_files names"
        )
    turned = blur.get("turned", "")
    own = all(s.wider == 1 for s in sources)
    for s in sources:
        path = folder / s.name
        if not path.is_file():
            raise FileNotFoundError(
                f"{folder} has no {s.name}, the blur of {image.band}; it is at {s.url}"
            )
        parts.append((path, path.stat().st_mtime_ns, s.share, s.wider))
    error = blur["error" if own else "between"]
    turn = fnmatchcase(image.name, turned)
    made = _made(tuple(parts), blur["fine"], turned, turn, modes, error)
    return _moved(made, *image.corner)


# So that a generator, which opens one file at a time, does not read the tables each time.
@lru_cache(maxsize=256)
def _made(
    parts: tuple[tuple[Path, int, float, float], ...],
    fine: int,
    turned: str,
    turn: bool,
    modes: int,
    error: float,
) -> Response:
    """The blur from some files, each with its time of change, share and stretch."""
    read = [(t, _stretched(_read_tables(f, fine, turned), w)) for f, _, t, w in parts]
    tables = _mixed(read)
    if turn:
        tables = tables._replace(values=tables.values.flip(1, 2))
    return _response(tables, modes, error)


# ------------------------------------------------------------------ exposures
def _empty(shape: tuple[int, int]) -> _Values:
    """Values that only have a shape."""
    data = torch.empty(shape, device="meta")
    return _Values(data, data, data > 0, 0.0)


def open_exposures(
    files: _Path | Iterable[_Path],
    blur: _Path | Response | Callable[[Exposure], Response] | None = None,
    *,
    target: Target | None = None,
    modes: int = 1,
    device: torch.device | str | None = None,
    instruments: _Path | None = None,
) -> list[Exposure]:
    """The calibrated exposures of any instrument in the table, one for each detector.

    ================ ==============================================================
    Camera           Files
    ================ ==============================================================
    JWST NIRCam      ``*_cal.fits``
    Hubble ACS, WFC3 ``*_flc.fits``, or ``*_flt.fits`` in the infrared
    Euclid           ``EUC_VIS_SWL-DET-*.fits`` and ``EUC_NIR_W-CAL-IMAGE_*.fits``
    WISE             ``*-w?-int-1b.fits``, with ``unc`` and ``msk`` beside it
    GALEX            ``*-?d-cnt.fits.gz``, with ``rrhr``, ``skybg`` and ``flags``
    XMM-Newton       ``P*IMAGE_?000.FTZ`` in three bands, with ``EXPMAP`` and ``BKGMAP``
    ZTF              ``ztf_*_sciimg.fits``, with ``mskimg`` beside it
    ================ ==============================================================

    Args:
        files: one file or several, of any of these cameras.
        blur: the folder with the public blur tables that :func:`blur_files` names. Each
            blur then states its error, 0.5% to 5% of the flux of a source: what exposures
            of two dates show, and what the ``modes`` leave of its change over the detector.
            XMM needs no folder, since its blur is a formula. Or a
            :class:`~torchsky.experimental.record.Response` for all of them. Or a function
            that gives the response of an exposure. It gets the whole detector, so that it
            can measure the blur from the stars on it, as exposures from the ground need:
            see :meth:`StarField.of <torchsky.experimental.psf.StarField.of>`.
        target: a grid. Only the detectors that see it are read, and only the part of each
            that shows it is kept. The background still comes from the whole detector, and
            the blur takes the shape that the pixels have in the middle of the part.
        modes: 1 takes the mean of the public tables over the detector. Those of JWST,
            Hubble and WISE hold the blur at many places, and more modes follow its change
            from one to the next. That matters for shapes, and where exposures see a source
            at different places of the detector. With three modes stars of ACS F606W differ
            from their blur by 3% instead of 8%, while those of F814W gain nothing. The
            record then holds that many kernels, and takes longer.
        device: where the values go. ``None`` is the CPU. On ``"meta"`` the exposures have a
            shape and a WCS but no values, which are not read. This is enough to
            :func:`~torchsky.map.plan` a target, and to find the
            :class:`~torchsky.experimental.tiles.Tiles` of a survey.
        instruments: a file with more entries for the table, such as those of your own
            camera. It is written like ``instruments.toml`` of torchsky, which explains
            itself. An entry with a name that torchsky has takes the place of that one.

    Returns:
        Exposures in MJy/sr, in the order of the files and of the detectors in them. One
        without a good part is left out, but for ``"meta"``. The values that the archive of
        Hubble or Euclid takes for cosmic rays are in doubt: some are the middles of bright
        stars. They count once :func:`~torchsky.experimental.record.calibrate` finds that
        they agree with a sky.
    """
    if isinstance(blur, (str, os.PathLike)) and not Path(blur).is_dir():
        raise NotADirectoryError(f"no such folder: {blur}")
    hollow = device is not None and torch.device(device).type == "meta"
    out = []
    for image in _open(files, instruments):
        rows, columns = (slice(0, n) for n in image.shape)
        if target is not None:
            rows, columns = _window(
                image.wcs, target.wcs, image.shape, target.shape, torch.device("cpu")
            )
            if rows.start == rows.stop:
                continue
        response = _UNKNOWN
        if isinstance(blur, Response):
            response = blur
        elif not callable(blur):
            response = _public(image, None if blur is None else Path(blur), modes)
        values = _empty(image.shape) if hollow else image.values()
        if values is None:
            continue
        if callable(blur) and not hollow:
            response = blur(image.exposure(values, image.wcs, response))
        values = values.part(rows, columns, device)
        whole = values.data.shape == image.shape
        wcs = image.wcs if whole else image.wcs.slice((rows, columns))
        response = _moved(response, columns.start, rows.start)
        out.append(image.exposure(values, wcs, response))
    return out
