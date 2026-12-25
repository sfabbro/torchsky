"""The public exposures of JWST, Hubble, Euclid and WISE, opened by one function.

**What it is.** Every archive writes its calibrated exposures in its own way. The unit,
the flags, what the stated noise holds, the frame of the positions and the files of the
blur all differ. :func:`open_exposures` turns them into
:class:`~torchsky.experimental.record.Exposure` objects that all mean the same: light
above the background in MJy/sr, the noise of a pixel without a source, what light adds to
that noise, the pixels to use, where they point and how they were blurred. The names of
the filters are those of :data:`torchsky.experimental.learned.FILTERS`.

**Where the blur comes from.** The makers of each telescope publish tables of its blur.
:func:`blur_files` says which of them a set of exposures needs, and where they are.
Nothing here uses the network.

**What is approximate.** The background of a detector is one number, the level of its
darkest parts. The blur is the mean over the detector, unless more ``modes`` are asked
for. A filter without a table takes those of its neighbours in wavelength. The images of
real stars then differ from the blur by 2 to 3% for JWST and by 5 to 8% for ACS (root mean
square, of their own). Each blur states how much of the flux of a source it gets wrong, as
measured between dates, and the errors of bright fluxes and of changes count it.
:func:`~torchsky.experimental.record.calibrate` finds what is left of the background, the
pointing and the cosmic rays, once there is a first sky.

**Promotion needs**: a camera on the ground, whose blur has to be measured first. The
module grew out of campaign ``sky_record`` of ``torchsky-harness``, which opened the 254
fields that taught and tested the prior ``Learned``.
"""

from __future__ import annotations

import math
import os
import re
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
import torchfits
from torch import Tensor

from ..device import _to
from ..map.observation import Target
from ..wcs.core import WCS, DistortionLookupTable
from .learned import FILTERS
from .record import Exposure, Response, _window
from .render import PSFModes

__all__ = ["blur_files", "open_exposures"]

_Path = str | os.PathLike[str]

# Side, in pixels, of the blocks whose medians give the background.
_BLOCK = 64
# Of a sorted list of values one in so many is enough for its quantiles.
_SOME = 17
_JANSKY = (
    1e23 / 2.99792458e18
)  # of a flux per angstrom, times the square of the wavelength


class _Values(NamedTuple):
    """What a detector recorded, in MJy/sr."""

    data: Tensor  # above the background
    variance: Tensor  # of a pixel without a source
    mask: Tensor  # of the values to use, those in doubt among them
    light: float  # the variance that a unit of light adds
    doubt: Tensor | None = None  # of the values that the archive takes for cosmic rays


class _Image(NamedTuple):
    """One detector of a file, before its values are read."""

    camera: str
    detector: str
    band: str
    wcs: WCS
    shape: tuple[int, int]
    corner: tuple[int, int]  # (x, y) of its first pixel on the whole detector
    time: float  # MJD
    read: Callable[[], _Values | None]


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

    def head(self, name: str, version: int = 1) -> dict[str, Any]:
        return self.heads[self._index(name, version)]

    def image(self, name: str, version: int = 1) -> Tensor:
        return torchfits.read(str(self.path), hdu=self._index(name, version))

    def _index(self, name: str, version: int) -> int:
        try:
            return self.names[name, version]
        except KeyError:
            raise ValueError(f"{self.path.name} has no image {name}") from None


def _word(header: dict[str, Any], key: str) -> str:
    return str(header.get(key, "")).strip().upper()


def _shape(header: dict[str, Any]) -> tuple[int, int]:
    return int(header["NAXIS2"]), int(header["NAXIS1"])


def _background(data: Tensor, keep: Tensor) -> float | None:
    """The level of the darkest parts of an image: a tenth of its blocks have a lower median.

    ``None`` if no block has values for more than half of its pixels."""
    side = min(_BLOCK, *data.shape)
    blocks = torch.where(keep, data, math.nan).unfold(0, side, side)
    blocks = blocks.unfold(1, side, side).flatten(2)
    full = torch.isfinite(blocks).float().mean(-1) > 0.5
    if not bool(full.any()):
        return None
    return float(torch.quantile(blocks.nanmedian(-1).values[full], 0.1))


def _blank(
    data: Tensor,
    noise: Tensor,
    mask: Tensor,
    share: float,
    unit: float,
    doubt: Tensor | None = None,
) -> _Values | None:
    """An image whose stated ``noise`` holds the photons of each value itself.

    One unit of light adds ``share`` to the variance. That part goes out: it would give a
    value that happens to be low a small variance. ``unit`` brings the values to MJy/sr."""
    sure = mask if doubt is None else mask & ~doubt
    level = _background(data, sure)
    if level is None:
        return None
    above = torch.where(mask, data - level, 0.0)
    variance = noise.square() - share * above
    usual = float(variance[sure].median())
    # what is left at a bright star, whose noise is known to a part of it only
    variance = torch.where(mask, variance, usual).clamp(min=usual / 2)
    return _Values(above * unit, variance * unit**2, mask, share * unit, doubt)


# ------------------------------------------------------------------ JWST
def _nircam(file: _File) -> Iterator[_Image]:
    top, header = file.heads[0], file.head("SCI")
    band, second = _word(top, "FILTER"), _word(top, "PUPIL")
    if second not in ("", "CLEAR"):  # the narrowest filters sit in the other wheel
        band = second
    if not re.fullmatch(r"F\d+(W2?|M|N)", band):
        raise ValueError(f"{file.path.name} is no image through a filter: {band}")
    if _word(header, "BUNIT").replace(" ", "") != "MJY/SR":
        raise ValueError(f"{file.path.name} is not in MJy/sr")

    def read() -> _Values | None:
        data, flags = file.image("SCI").float(), file.image("DQ").long()
        photons, reads = (file.image(f"VAR_{k}").float() for k in ("POISSON", "RNOISE"))
        keep = ((flags & 1) == 0) & (reads > 0)  # the flag "do not use"
        for m in (data, photons, reads):
            keep &= torch.isfinite(m)
        level = _background(data, keep)
        if level is None:
            return None
        high = max(0.0, float(torch.quantile(data[keep][::_SOME], 0.9)))
        bright = keep & (data > high)
        light = float((photons[bright] / data[bright]).median())
        variance = reads + light * max(level, 0.0)
        return _Values(torch.where(keep, data - level, 0.0), variance, keep, light)

    corner = tuple(int(top.get(f"SUBSTRT{k}", 1)) - 1 for k in (1, 2))
    yield _Image(
        "NIRCam",
        _word(top, "DETECTOR"),
        band,
        WCS(header),
        _shape(header),
        (corner[0], corner[1]),
        float(top["EXPSTART"]),
        read,
    )


# ------------------------------------------------------------------ Hubble
# Flags that do not spoil a value: warm pixels, whose dark current was taken out, and in
# the infrared light seen before the first reading and jumps that the fit to the readings
# took out.
_FINE = {"ACS": 64, "UVIS": 64, "IR": 1024 | 2048 | 8192}
# Flags of cosmic rays, which the archive finds as what differs between its exposures.
_MARKED = {"ACS": 4096 | 8192, "UVIS": 4096 | 8192, "IR": 4096}
# Rows of the chip below the other one. The second image of a file is the upper chip.
_BELOW = {"ACS": 2048, "UVIS": 2051, "IR": 0}


def _hubble(file: _File) -> Iterator[_Image]:
    top = file.heads[0]
    camera = {"WFC": "ACS"}.get(_word(top, "DETECTOR"), _word(top, "DETECTOR"))
    if camera not in _FINE:
        raise ValueError(f"{file.path.name}: no way to open the camera {camera}")
    wheels = [_word(top, k) for k in ("FILTER", "FILTER1", "FILTER2")]
    used = [w for w in wheels if w and not w.startswith("CLEAR")]
    if len(used) != 1:
        raise ValueError(f"{file.path.name} is no image through one filter: {used}")
    for chip in sorted(v for name, v in file.names if name == "SCI"):
        header = file.head("SCI", chip)
        # Its positions are those of the guide stars or of Gaia, both in this frame, even
        # where the header still names the one before it.
        frame = {k: v for k, v in header.items() if k not in ("RADECSYS", "EQUINOX")}
        wcs = WCS(frame | {"RADESYS": "ICRS"}, **_lookup(file, header))
        corner = (-header.get("LTV1", 0.0), -header.get("LTV2", 0.0))
        yield _Image(
            camera,
            str(chip),
            f"{camera} {used[0]}",
            wcs,
            _shape(header),
            (round(corner[0]), round(corner[1]) + _BELOW[camera] * (chip - 1)),
            float(top["EXPSTART"]),
            partial(_hubble_values, file, camera, chip),
        )


def _hubble_values(file: _File, camera: str, chip: int) -> _Values | None:
    top, header = file.heads[0], file.head("SCI", chip)
    # The chips share one sensitivity. PHOTFNU of the lower one does not know that.
    pivot, sensitivity = (header.get(k, top.get(k)) for k in ("PHOTPLAM", "PHOTFLAM"))
    if pivot is None or sensitivity is None or "IDCSCALE" not in header:
        raise ValueError(f"{file.path.name} does not say what its unit is worth")
    area = math.radians(header["IDCSCALE"] / 3600) ** 2
    # MJy/sr of one electron per second, and of one electron
    unit = _JANSKY * sensitivity * pivot**2 / area / 1e6
    light = unit / float(top["EXPTIME"])
    unit = {"ELECTRONS": light, "ELECTRONS/S": unit}.get(_word(header, "BUNIT"), 0.0)
    if not unit:
        raise ValueError(f"{file.path.name} is not in electrons")
    data, error = (file.image(k, chip).float() * unit for k in ("SCI", "ERR"))
    flags = file.image("DQ", chip).long() & ~_FINE[camera]
    doubt = (flags & _MARKED[camera]) > 0
    mask = ((flags & ~_MARKED[camera]) == 0) & (error > 0)
    mask &= torch.isfinite(data) & torch.isfinite(error)
    sure = mask & ~doubt
    level = _background(data, sure)
    if level is None:
        return None
    # The stated error holds the photon noise of the value itself, which goes out in
    # proportion, so that the pattern of the flat field stays.
    photons, sky = light * data.clamp(min=0), light * max(level, 0.0)
    square = error.square()
    dark = sure & (data < data[sure][::_SOME].median())
    read = float((square - photons)[dark].median())
    # a flat field above one makes the stated error a little smaller than the photon noise
    read = max(read, 0.05 * float(square[dark].median()))
    variance = square * (sky + read) / (photons + read)
    return _Values(torch.where(mask, data - level, 0.0), variance, mask, light, doubt)


def _lookup(file: _File, header: dict[str, Any]) -> dict[str, Any]:
    """The tables of a chip's distortion, under the names that ``WCS`` gives them."""
    out = {}
    for name, extension, use, card in (
        ("cpdis", "WCSDVARR", "CPDIS", "DP"),
        ("det2im", "D2IMARR", "D2IMDIS", "D2IM"),
    ):
        for axis in (1, 2):
            if _word(header, f"{use}{axis}") != "LOOKUP":
                continue
            version = int(float(str(header[f"{card}{axis}"]).split("EXTVER:")[1]))
            h = file.head(extension, version)
            out[f"{name}{axis}"] = DistortionLookupTable(
                file.image(extension, version).double(),
                *((h[f"{k}1"], h[f"{k}2"]) for k in ("CRPIX", "CRVAL", "CDELT")),
            )
    return out


# ------------------------------------------------------------------ Euclid
# Flags of the visible camera: a cosmic ray, and others that spoil no value (the edge of a
# quadrant, the light of a star or of an object, and where images were joined).
_COSMIC, _HARMLESS = 16, 64 | 1 << 18 | 1 << 23 | 1 << 24


def _euclid(file: _File) -> Iterator[_Image]:
    top = file.heads[0]
    visible = _word(top, "INSTRUME") == "VIS"
    for name, _ in list(file.names):
        if not name.endswith(".SCI"):
            continue
        header, stem = file.head(name), name.removesuffix(".SCI")
        yield _Image(
            "VIS" if visible else "NISP",
            stem,
            "Euclid VIS" if visible else f"Euclid {_word(top, 'FILTER')}",
            WCS(header),
            _shape(header),
            (0, 0),
            float(top["MJD-OBS"]),
            partial(_euclid_values, file, stem, visible),
        )


def _euclid_values(file: _File, stem: str, visible: bool) -> _Values | None:
    top, header = file.heads[0], file.head(f"{stem}.SCI")
    data, noise = (file.image(f"{stem}.{k}").float() for k in ("SCI", "RMS"))
    flags = file.image(f"{stem}.{'FLG' if visible else 'DQ'}").long()
    spoiled = (flags & 1) > 0  # set where any of the flags that spoil a value is
    doubt = None
    if visible:
        # Only the pixels that a cosmic ray hit hardest have its flag, and those beside
        # them hold a part of its charge. But the archive looks for them in one exposure,
        # and marks the steep sides of most bright stars.
        ray = (flags & _COSMIC) > 0
        doubt = F.max_pool2d(ray.float()[None, None], 3, 1, 1)[0, 0] > 0
        spoiled &= ~ray | ((flags & ~(1 | _COSMIC | _HARMLESS)) > 0)
        flux, share = 1e-6 * header["FLXSCALE"], 1 / header["GAIN"]
    else:
        flux = 3631 * 10 ** (-0.4 * header["ZPAB"])
        # the noise counts the photons of the time from the first reading to the last so
        share = top["EXPTIME"] / top["ELAPTIME"]
    mask = ~spoiled & torch.isfinite(data) & torch.isfinite(noise) & (noise > 0)
    return _blank(data, noise, mask, share, flux / 1e6 / _pixel(header), doubt)


def _pixel(header: dict[str, Any]) -> float:
    """The area of a pixel in steradian, by its header."""
    a, b, c, d = (header[f"CD{k}"] for k in ("1_1", "1_2", "2_1", "2_2"))
    return abs(a * d - b * c) * math.radians(1.0) ** 2


# ------------------------------------------------------------------ WISE
# Explanatory supplement of the all-sky release, sections IV.4.h and IV.4.a: jansky at
# magnitude zero, and electrons per unit of the data.
_ZERO = {1: 309.540, 2: 171.787, 3: 31.674, 4: 8.363}
_GAIN = {1: 3.20, 2: 3.83, 3: 6.83, 4: 24.50}


def _wise(file: _File) -> Iterator[_Image]:
    header, name = file.heads[0], file.path.name
    k = int(header["BAND"])
    if "-int-" not in name:
        raise ValueError(
            f"{name} is not the image of a WISE exposure, named *-int-1b.fits"
        )
    # its frame is that of 2MASS, which is the international one to a tenth of an arcsec
    frame = {k: v for k, v in header.items() if k not in ("RADECSYS", "EQUINOX")}

    def read() -> _Values | None:
        data, noise, flags = (_beside(file.path, m) for m in ("int", "unc", "msk"))
        data, noise = data.float(), noise.float()
        keep = (flags.long() == 0) & torch.isfinite(data) & torch.isfinite(noise)
        unit = _ZERO[k] * 10 ** (-0.4 * header["MAGZP"]) / 1e6 / _pixel(header)
        return _blank(data, noise, keep & (noise > 0), 1 / _GAIN[k], unit)

    yield _Image(
        "WISE",
        f"W{k}",
        f"WISE W{k}",
        WCS(frame | {"RADESYS": "ICRS"}),
        _shape(header),
        (0, 0),
        float(header["MJD_OBS"]),
        read,
    )


def _beside(path: Path, kind: str) -> Tensor:
    """The image, the noise or the flags of an exposure of WISE, which lie side by side."""
    first = path.with_name(path.name.replace("-int-", f"-{kind}-"))
    stem = first.name.removesuffix(".gz")
    for name in (first.name, stem, f"{stem}.gz"):
        if (found := path.with_name(name)).is_file():
            return torchfits.read(str(found))
    raise FileNotFoundError(f"no {stem} beside {path}")


_CAMERAS: dict[tuple[str, str], Callable[[_File], Iterator[_Image]]] = {
    ("JWST", "NIRCAM"): _nircam,
    ("HST", "ACS"): _hubble,
    ("HST", "WFC3"): _hubble,
    ("EUCLID", "VIS"): _euclid,
    ("EUCLID", "NISP"): _euclid,
    ("WISE", ""): _wise,
}


def _images(files: _Path | Iterable[_Path]) -> Iterator[_Image]:
    """The detectors of some files, before their values are read."""
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    for path in files:
        file = _File(Path(path))
        kind = _word(file.heads[0], "TELESCOP"), _word(file.heads[0], "INSTRUME")
        if kind not in _CAMERAS:
            known = ", ".join(" ".join(k).strip() for k in _CAMERAS)
            raise ValueError(
                f"{file.path.name} is of {' '.join(kind).strip() or 'no telescope'}; "
                f"this opens {known}"
            )
        yield from _CAMERAS[kind](file)


# ------------------------------------------------------------------ blur
_STSCI = "https://www.stsci.edu/~jayander/{}1PASS/LIB/PSFs/STDPSFs/{}/STDPSF_{}.fits"
_EUCLID = "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/dr1"
_WISE = "https://irsa.ipac.caltech.edu/data/WISE/docs/release/All-Sky/expsup/data/psf"
# The filters with a table of STScI. That of UVIS F621M is left out: it holds a constant
# that adds a sixth of its light.
_TABLES = {
    "SHORT": "F070W F090W F115W F140M F150W F182M F200W F210M F212N",
    "LONG": "F250M F277W F356W F360M F410M F444W F480M",
    "ACS": "F435W F475W F606W F625W F658N F775W F814W F850LP",
    "UVIS": "F225W F275W F336W F390W F410M F438W F467M F475W F555W F606W F775W F814W "
    "F850LP",
    "IR": "F098M F105W F110W F125W F127M F139M F140W F153M F160W",
}
_FOLDER = {"ACS": "ACSWFC", "UVIS": "WFC3UV", "IR": "WFC3IR"}
_FILE = {  # tables that are not named after their filter alone
    "ACS F625W": "F625W_SM3",
    "ACS F658N": "F658N_SM3",
    "ACS F850LP": "F850L_SM3",
    "UVIS F475W": "F475Wx",
    "UVIS F850LP": "F850L",
    "IR F139M": "F139M_1x1",
}
# The repair of ACS in May 2009 changed its blur, and two filters have a table for each time.
_REPAIR = 54967.0  # MJD
_REPAIRED = {"ACS F606W": "F606W_SM4", "ACS F814W": "F814W_SM4"}
_SPACE = {  # Euclid's tables
    "VIS": "calproductsDR1/VIS/EUC_VIS_MDL-PSF-000-000000-0000000__20240322T192915.424318Z.psf",
    "Y": "NIR/100/EUC_NIR_W-CAL-PSF-I_Y-100-0_20250618T024817.506005Z.fits",
    "J": "NIR/100/EUC_NIR_W-CAL-PSF-I_J-100-0_20250618T025540.043851Z.fits",
    "H": "NIR/100/EUC_NIR_W-CAL-PSF-I_H-100-0_20250618T025158.651639Z.fits",
}


# The share of the flux of a point source that one date gets wrong with these tables. Two
# dates of the same sky tell it, once their gain and pointing are fitted: with it 68% of
# the differences beside bright light lie within one standard error. From 138 pairs of
# dates of JWST, 86 of Hubble, 400 of Euclid and 88 of WISE, in campaign ``sky_record``.
_ERROR = {
    "NIRCam": 0.019,
    "ACS": 0.023,
    "UVIS": 0.025,
    "IR": 0.013,
    "VIS": 0.011,
    "NISP": 0.008,
    "WISE": 0.005,
}
_ERROR_BETWEEN = 0.040  # of a filter that takes the tables of its neighbours


class _Source(NamedTuple):
    """A public table, and its part in the blur of an exposure."""

    url: str
    share: float = 1.0
    wider: float = 1.0  # by how much it is stretched

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[1]


def _sources(image: _Image) -> tuple[_Source, ...]:
    """The public tables that make up the blur of an exposure."""
    if image.camera in ("VIS", "NISP"):
        return (_Source(f"{_EUCLID}/{_SPACE[image.band.split()[1]]}"),)
    if image.camera == "WISE":
        return (_Source(f"{_WISE}/pass2_{image.detector.lower()}_psf.tar.gz"),)
    kind, before = image.camera, f"{image.camera} "
    if kind == "NIRCam":
        kind, before = "LONG" if image.detector.endswith("LONG") else "SHORT", ""
    out = []
    for near, share in _neighbours(image.band, before, _TABLES[kind].split()).items():
        name = near.removeprefix(before)
        if image.camera == "NIRCam":
            place = "NIRCam/LWC" if kind == "LONG" else f"NIRCam/SWC/{name}"
            detector = image.detector.replace("LONG", "L")
            url = _STSCI.format("JWST", place, f"{detector}_{name}")
        else:
            name = _FILE.get(near, name)
            if image.time > _REPAIR:
                name = _REPAIRED.get(near, name)
            folder = _FOLDER[kind]
            url = _STSCI.format("HST", folder, f"{folder}_{name}")
        out.append(_Source(url, share, FILTERS[image.band][0] / FILTERS[near][0]))
    return tuple(out)


def _neighbours(band: str, before: str, names: list[str]) -> dict[str, float]:
    """The filters whose tables make that of ``band``, with their shares: its own table, or
    a straight line in wavelength between those on either side. Beyond the last, that one."""
    have = [before + name for name in names]
    if band in have:
        return {band: 1.0}
    if band not in FILTERS:
        raise ValueError(f"{band} has no public blur; give one as a Response")
    wave = FILTERS[band][0]
    below = [n for n in have if FILTERS[n][0] <= wave][-1:]
    above = [n for n in have if FILTERS[n][0] > wave][:1]
    if not below or not above:
        return dict.fromkeys(below + above, 1.0)
    low, high = FILTERS[below[0]][0], FILTERS[above[0]][0]
    share = (wave - low) / (high - low)
    return {below[0]: 1 - share, above[0]: share}


class _Tables(NamedTuple):
    """A blur at some places of a detector."""

    values: Tensor  # (rows * columns, M, M), each of which sums to one
    fine: int  # values per pixel
    x: Tensor  # (columns,) detector pixels where they are
    y: Tensor  # (rows,)


def blur_files(files: _Path | Iterable[_Path]) -> dict[str, str]:
    """The public blur tables that a set of exposures needs: their names and addresses.

    Save them in one folder under these names, and give the folder to
    :func:`open_exposures`. Only the headers of the exposures are read.
    """
    return {s.name: s.url for image in _images(files) for s in _sources(image)}


def _response(tables: _Tables, modes: int, error: float = 0.0) -> Response:
    """The blur of some tables: their mean, and the ``modes - 1`` strongest ways to differ."""
    if modes < 1:
        raise ValueError("modes must be one or more")
    values = tables.values.double()
    mean, count = values.mean(0), len(values)
    kept = mean[None]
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


def _read_tables(path: Path) -> _Tables:
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    if path.name.endswith((".tar.gz", ".tgz", ".tar")):
        return _read_wise(path)
    count = torchfits.read_num_hdus(str(path))
    last = dict(torchfits.read_header(str(path), count - 1))
    if _word(last, "EXTNAME").startswith("DET"):
        return _read_nisp(path, count)
    if _word(last, "EXTNAME") == "PSF_DATA":
        return _read_vis(path, count)
    return _read_stsci(path)


def _read_stsci(path: Path) -> _Tables:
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
        raise ValueError(f"{path.name} is no table of a blur by STScI")
    x, y = (
        torch.tensor([float(head.get(f"{k}{i + 1:02d}", 0)) for i in range(n)])
        for k, n in (("IPSFX", columns), ("JPSFY", rows))
    )
    return _Tables(values / values.sum((1, 2), keepdim=True), 4, x, y)


def _one(table: Tensor, fine: int) -> _Tables:
    """The mean over a detector, or over all of a camera."""
    place = torch.zeros(1)
    return _Tables((table / table.sum())[None], fine, place, place)


def _read_vis(path: Path, count: int) -> _Tables:
    """The visible camera of Euclid: for each quadrant the terms of a polynomial over it, the
    first of which is its middle. It has one value per pixel, less than its blur needs, and
    is brought to four by the sum of sines and cosines through them."""
    tables = []
    for k in range(1, count):
        n = int(torchfits.read_header(str(path), k)["PSFAXIS1"])
        terms = torchfits.read(str(path), hdu=k)["PSF_MASK"]
        tables.append(terms.reshape(-1, n, n)[0].double())
    return _one(_finer(torch.stack(tables).mean(0), 4), 4)


def _read_nisp(path: Path, count: int) -> _Tables:
    """The infrared camera of Euclid. Half of its detectors are mounted upside down, and see
    its three-cornered blur so. Their tables are turned before the mean is taken."""
    tables = []
    for k in range(1, count):
        table = torchfits.read(str(path), hdu=k).double()
        name = _word(dict(torchfits.read_header(str(path), k)), "EXTNAME")
        tables.append(table.flip(0, 1) if _upside_down(name) else table)
    return _one(torch.stack(tables).mean(0), 6)


def _upside_down(detector: str) -> bool:
    """Whether a detector of Euclid's infrared camera, such as ``DET31``, is mounted so."""
    return detector.startswith(("DET3", "DET4"))


def _read_wise(path: Path) -> _Tables:
    """WISE: the mean over 81 places of the detector."""
    tables = []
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
            tables.append(torchfits.read(str(one)).double())
    if len(tables) != 81:
        raise ValueError(f"{path.name} holds {len(tables)} tables of a blur, not 81")
    return _one(torch.stack(tables).mean(0), 8)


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


def _public(image: _Image, folder: Path, modes: int) -> Response:
    """The blur of an exposure, from the public tables in a folder."""
    parts, error = [], _ERROR[image.camera]
    for s in _sources(image):
        if s.wider != 1:
            error = _ERROR_BETWEEN
        path = folder / s.name
        if not path.is_file():
            raise FileNotFoundError(
                f"{folder} has no {s.name}, the blur of {image.band}; it is at {s.url}"
            )
        parts.append((path, path.stat().st_mtime_ns, s.share, s.wider))
    turn = image.camera == "NISP" and _upside_down(image.detector)
    return _moved(_made(tuple(parts), turn, modes, error), *image.corner)


# So that a generator, which opens one file at a time, does not read the tables each time.
@lru_cache(maxsize=256)
def _made(
    parts: tuple[tuple[Path, int, float, float], ...],
    turn: bool,
    modes: int,
    error: float,
) -> Response:
    """The blur from some files, each with its time of change, share and stretch."""
    tables = _mixed([(t, _stretched(_read_tables(f), w)) for f, _, t, w in parts])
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
    blur: Response | _Path,
    *,
    target: Target | None = None,
    modes: int = 1,
    device: torch.device | str | None = None,
) -> list[Exposure]:
    """The calibrated exposures of JWST, Hubble, Euclid or WISE, one for each detector.

    ================ ==============================================================
    Camera           Files
    ================ ==============================================================
    JWST NIRCam      ``*_cal.fits``
    Hubble ACS, WFC3 ``*_flc.fits``, or ``*_flt.fits`` in the infrared
    Euclid           ``EUC_VIS_SWL-DET-*.fits`` and ``EUC_NIR_W-CAL-IMAGE_*.fits``
    WISE             ``*-w?-int-1b.fits``, with ``unc`` and ``msk`` beside it
    ================ ==============================================================

    Args:
        files: one file or several, of any of these cameras.
        blur: the folder with the public blur tables that :func:`blur_files` names. Each
            blur then states its error, 0.5% to 4% of the flux of a source. Or a
            :class:`~torchsky.experimental.record.Response` for all of them, for example
            from :func:`torchsky.experimental.psf.measure_psf`.
        target: a grid. Only the detectors that see it are read, and only the part of each
            that shows it is kept. The background still comes from the whole detector, and
            the blur takes the shape that the pixels have in the middle of the part.
        modes: 1 takes the mean of the public tables over the detector. Those of JWST and
            Hubble hold the blur at many places, and more modes follow its change from one
            to the next. That matters for shapes, and where exposures see a source at
            different places of the detector. With three modes stars of ACS F606W differ
            from their blur by 3% instead of 8%, while those of F814W gain nothing. The
            record then holds that many kernels, and takes longer.
        device: where the values go. ``None`` is the CPU. On ``"meta"`` the exposures have a
            shape and a WCS but no values, which are not read. This is enough to
            :func:`~torchsky.map.plan` a target, and to find the
            :class:`~torchsky.experimental.tiles.Tiles` of a survey.

    Returns:
        Exposures in MJy/sr, in the order of the files and of the detectors in them. One
        without a good part is left out, but for ``"meta"``. The values that the archive of
        Hubble or Euclid takes for cosmic rays are in doubt: some are the middles of bright
        stars. They count once :func:`~torchsky.experimental.record.calibrate` finds that
        they agree with a sky.
    """
    if not isinstance(blur, Response) and not Path(blur).is_dir():
        raise NotADirectoryError(f"no such folder: {blur}")
    hollow = device is not None and torch.device(device).type == "meta"
    out = []
    for image in _images(files):
        rows, columns = (slice(0, n) for n in image.shape)
        if target is not None:
            rows, columns = _window(
                image.wcs, target.wcs, image.shape, target.shape, torch.device("cpu")
            )
            if rows.start == rows.stop:
                continue
        if isinstance(blur, Response):
            response = blur
        else:
            response = _public(image, Path(blur), modes)
        values = _empty(image.shape) if hollow else image.read()
        if values is None:
            continue
        whole = (rows.stop - rows.start, columns.stop - columns.start) == image.shape
        some = (values.data, values.variance, values.mask)
        some = some if values.doubt is None else (*some, values.doubt)
        data, variance, mask, *doubt = (
            _to(m if whole else m[rows, columns].clone(), device) for m in some
        )
        out.append(
            Exposure(
                data,
                variance,
                image.wcs if whole else image.wcs.slice((rows, columns)),
                _moved(response, columns.start, rows.start),
                image.band,
                mask,
                image.time,
                photon=values.light,
                doubt=doubt[0] if doubt else None,
            )
        )
    return out
