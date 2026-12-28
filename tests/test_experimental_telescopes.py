"""torchsky.experimental.telescopes: the exposures of every archive come to mean the same.

Each file is written as its archive does it, with a blank sky, a bright square, noise of
known size and some flags, so the truth does not come from the code that is tested.
"""

from __future__ import annotations

import gzip
import io
import math
import tarfile
from collections.abc import Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
import torchfits

from torchsky.experimental import telescopes as tel
from torchsky.experimental.learned import FILTERS
from torchsky.experimental.record import Response, gather
from torchsky.experimental.render import PSFModes
from torchsky.experimental.telescopes import blur_files, open_exposures
from torchsky.experimental.tiles import Tiles
from torchsky.map import Target, plan
from torchsky.wcs import WCS

F64 = torch.float64
RA, DEC, SHAPE = 40.0, -30.0, (160, 200)
SQUARE = (slice(100, 112), slice(40, 52))


def header(pixel: float, dec: float = DEC, shape: tuple[int, int] = SHAPE) -> dict:
    c, s, p = math.cos(0.3), math.sin(0.3), pixel / 3600
    return {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": RA,
        "CRVAL2": dec,
        "CRPIX1": (shape[1] + 1) / 2,
        "CRPIX2": (shape[0] + 1) / 2,
        "CD1_1": -p * c,
        "CD1_2": p * s,
        "CD2_1": p * s,
        "CD2_2": p * c,
    }


def write(path: Path, *images: tuple[torch.Tensor, dict]) -> Path:
    parts = [torchfits.TensorHDU(m, h) for m, h in images]
    torchfits.write(str(path), torchfits.HDUList(parts), overwrite=True)
    return path


def bell(width: float, half: int = 20, fine: int = 4) -> torch.Tensor:
    """A round table with ``fine`` values per pixel, ``width`` pixels wide at half height."""
    o = torch.arange(-half, half + 1, dtype=F64) / fine
    g = torch.exp(-4 * math.log(2) * (o[:, None] ** 2 + o**2) / width**2)
    return g / g.sum()


def width(table: torch.Tensor) -> float:
    """Root of the mean square distance from the middle, in values of the table."""
    o = torch.arange(len(table), dtype=table.dtype) - len(table) // 2
    return math.sqrt(float((table * (o[:, None] ** 2 + o**2)).sum() / table.sum()))


BLUR = Response(PSFModes(bell(2.0)[None], oversample=4, pixel_integrated=True))


# ------------------------------------------------------------------ what an archive writes
class Made(NamedTuple):
    files: list[Path]
    band: str
    seen: list[torch.Tensor]  # what each detector recorded, in the unit of its file
    unit: float  # MJy/sr
    variance: float  # of a value without a source, in the unit of the file
    share: float  # the variance that a unit of light adds
    frame: dict  # where the first detector points
    ahead: float  # columns by which its distortion moves a position
    lost: list[tuple[int, int]]  # values of the first detector that do not count
    time: float
    doubt: Sequence[tuple[int, int]] = ()  # those that may be hit by a cosmic ray


def scene(level: float, share: float, read: float, seed: int = 1) -> torch.Tensor:
    """A blank sky and a square, with the noise of reading and of the light itself."""
    torch.manual_seed(seed)
    light = torch.full(SHAPE, level)
    light[SQUARE] += 60 * math.sqrt(read + share * level)
    return light + (read + share * light).sqrt() * torch.randn(SHAPE)


def flags(*marked: tuple[int, int, int]) -> torch.Tensor:
    out = torch.zeros(SHAPE, dtype=torch.int32)
    for row, column, value in marked:
        out[row, column] = value
    return out


def nircam(folder: Path) -> Made:
    level, share, read = 0.3, 2e-3, 4e-4
    data, frame = scene(level, share, read), header(0.063)
    top = {"TELESCOP": "JWST", "INSTRUME": "NIRCAM", "DETECTOR": "NRCBLONG"}
    top |= {"FILTER": "F444W", "PUPIL": "F405N", "EXPSTART": 59800.5}
    path = write(
        folder / "jw02514090001_02201_00001_nrcblong_cal.fits",
        (torch.zeros(1), top),
        (data, frame | {"EXTNAME": "SCI", "BUNIT": "MJy/sr"}),
        (flags((20, 30, 5), (21, 31, 4)), {"EXTNAME": "DQ"}),
        (share * data.clamp(min=0), {"EXTNAME": "VAR_POISSON"}),
        (torch.full(SHAPE, read), {"EXTNAME": "VAR_RNOISE"}),
    )
    variance = read + share * level
    return Made(
        [path], "F405N", [data], 1.0, variance, share, frame, 0.0, [(20, 30)], 59800.5
    )


def acs(folder: Path, time: float = 59000.25) -> Made:
    """Two chips in electrons. The header names an old frame, and a table moves the
    positions of the first chip by half a pixel."""
    level, read, seconds, images, seen = 60.0, 9.0, 400.0, [], []
    top = {"TELESCOP": "HST", "INSTRUME": "ACS", "DETECTOR": "WFC"}
    top |= {"FILTER1": "F606W", "FILTER2": "CLEAR2L"}
    top |= {"EXPTIME": seconds, "EXPSTART": time}
    for chip in (1, 2):
        data = scene(level, 1.0, read, chip)
        frame = header(0.05, DEC + (chip - 1) / 300)
        about = {"BUNIT": "ELECTRONS", "RADESYS": "FK5", "EQUINOX": 2000.0}
        about |= {"PHOTPLAM": 5921.0, "PHOTFLAM": 7.9e-20, "IDCSCALE": 0.05}
        if chip == 1:
            about |= {"CPDIS1": "LOOKUP", "DP1": "EXTVER: 1.0"}
        name = {"EXTVER": chip}
        error = (data.clamp(min=0) + read).sqrt()
        # warm, bad, bad where the archive saw a cosmic ray, and two with only that
        marked = flags((3, 5, 64), (4, 6, 4), (7, 8, 4096 + 4), (9, 12, 4096))
        marked[72, 64] = 8192
        images += [
            (data, frame | about | name | {"EXTNAME": "SCI"}),
            (error, name | {"EXTNAME": "ERR"}),
            (marked, name | {"EXTNAME": "DQ"}),
        ]
        seen.append(data)
    table = {"EXTNAME": "WCSDVARR", "EXTVER": 1}
    table |= {f"{k}{i}": 1.0 for k in ("CRPIX", "CRVAL") for i in (1, 2)}
    table |= {"CDELT1": SHAPE[1] - 1.0, "CDELT2": SHAPE[0] - 1.0}
    images.append((torch.full((2, 2), 0.5), table))
    path = write(folder / "jdm91kluq_flc.fits", (torch.zeros(1), top), *images)
    jansky = 7.9e-20 * 5921.0**2 / 2.99792458e18 * 1e23 / seconds
    unit = jansky / 1e6 / math.radians(0.05 / 3600) ** 2
    return Made(
        [path],
        "ACS F606W",
        seen,
        unit,
        level + read,
        1.0,
        header(0.05) | {"RADESYS": "ICRS"},
        0.5,
        [(4, 6), (7, 8)],
        time,
        [(9, 12), (72, 64)],
    )


def euclid(folder: Path, visible: bool) -> Made:
    """Two detectors, the noise of which the archive reads off the noisy values."""
    level, blank, images, seen = 30.0, 25.0, [], []
    share = 1 / 4 if visible else 87.2 / 112
    top = {"TELESCOP": "EUCLID", "INSTRUME": "VIS" if visible else "NISP"}
    top |= {"MJD-OBS": 60530.25, "EXPTIME": 87.2, "ELAPTIME": 112.0}
    top |= {} if visible else {"FILTER": "H"}
    pixel = 0.1 if visible else 0.3
    for k, stem in enumerate(("1-1.E", "1-1.F") if visible else ("DET11", "DET31")):
        data = scene(level, share, blank - share * level, k)
        noise = (blank + share * (data - level)).clamp(min=1.0).sqrt()
        noise[80, 90] = 1e-3  # as the archive says of some bad values
        about = {"FLXSCALE": 1e-3, "GAIN": 4.0} if visible else {"ZPAB": 30.0}
        # hit by a cosmic ray, on an object too, bad, saturated and hit, and a flag that
        # spoils nothing
        marked = flags((50, 60, 1 | 16), (70, 20, 1 | 16 | 1 << 24), (80, 90, 1 | 2))
        marked += flags((30, 40, 1 | 8 | 16), (120, 20, 64))
        frame = header(pixel, DEC + k / 60)
        kind = "FLG" if visible else "DQ"
        images += [
            (data, frame | about | {"EXTNAME": f"{stem}.SCI"}),
            (noise, {"EXTNAME": f"{stem}.RMS"}),
            (marked, {"EXTNAME": f"{stem}.{kind}"}),
        ]
        seen.append(data)
    name = "EUC_VIS_SWL-DET-1" if visible else "EUC_NIR_W-CAL-IMAGE_H-1"
    path = write(folder / f"{name}.fits", (torch.zeros(1), top), *images)
    jansky = 1e-9 if visible else 3631 * 10 ** (-0.4 * 30.0)
    lost, doubt = [(80, 90), (30, 40)], [(50, 60), (70, 20)]
    if visible:  # the pixels beside a cosmic ray hold a part of its charge
        beside = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        doubt = [(v + i, u + j) for v, u in (*doubt, lost[1]) for i, j in beside]
        doubt.remove(lost[1])
    else:
        lost, doubt = lost + doubt, []
    return Made(
        [path],
        "Euclid VIS" if visible else "Euclid H",
        seen,
        jansky / 1e6 / math.radians(pixel / 3600) ** 2,
        blank,
        share,
        header(pixel),
        0.0,
        lost,
        60530.25,
        doubt,
    )


def vis(folder: Path) -> Made:
    return euclid(folder, visible=True)


def nisp(folder: Path) -> Made:
    return euclid(folder, visible=False)


def wise(folder: Path) -> Made:
    """Three files, two of which are packed."""
    level, blank, share, frame = 30.0, 25.0, 1 / 3.2, header(2.75)
    data = scene(level, share, blank - share * level)
    noise = (blank + share * (data - level)).clamp(min=1.0).sqrt()
    noise[20, 30] = noise[40, 50] = 1e-3  # as the archive says of a few values
    about = {"TELESCOP": "WISE", "BAND": 1, "MAGZP": 20.5, "MJD_OBS": 55300.5}
    about |= frame | {"EQUINOX": 2000.0, "RADECSYS": "FK5"}
    marked = flags((20, 30, 1), (21, 31, 8))
    for end, image in (("int", data), ("unc", noise), ("msk", marked)):
        path = write(folder / f"05693b153-w1-{end}-1b.fits", (image, about))
        if end != "int":
            packed = path.with_name(f"{path.name}.gz")
            packed.write_bytes(gzip.compress(path.read_bytes()))
            path.unlink()
    unit = 309.54 * 10 ** (-0.4 * 20.5) / 1e6 / math.radians(2.75 / 3600) ** 2
    return Made(
        [folder / "05693b153-w1-int-1b.fits"],
        "WISE W1",
        [data],
        unit,
        blank,
        share,
        frame | {"RADESYS": "ICRS"},
        0.0,
        [(20, 30), (21, 31)],
        55300.5,
    )


CAMERAS = [nircam, acs, vis, nisp, wise]


# ------------------------------------------------------------------ exposures
@pytest.mark.parametrize("make", CAMERAS)
def test_the_exposures_of_every_camera_mean_the_same(make, tmp_path):
    made = make(tmp_path)
    exposures = open_exposures(made.files, BLUR)
    assert [e.band for e in exposures] == [made.band] * len(made.seen)
    assert made.band in FILTERS
    noise = math.sqrt(made.variance) * made.unit
    for e, seen in zip(exposures, made.seen, strict=True):
        blank = e.keep.clone()
        blank[SQUARE] = False
        # light above the background, which is one number, also where a value is in doubt
        level = (seen * made.unit - e.data)[replace(e, doubt=None).keep]
        assert float(level.max() - level.min()) < 1e-3 * noise
        assert abs(float(e.data[blank].mean())) < 0.15 * noise
        # the noise of a pixel without a source, also where there is one
        ratio = e.variance[e.keep] / noise**2
        assert float(ratio.mean()) == pytest.approx(1, rel=0.03)
        assert float(ratio.std()) < 0.03
        # and where the archive states next to none
        assert float(e.variance.min()) > 0.4 * noise**2
        assert e.photon == pytest.approx(made.share * made.unit, rel=1e-3)
        assert e.time_mjd == made.time
        # what a prior and calibrate want to know of the instrument
        assert e.passband == FILTERS[made.band]
        assert 0 < e.pointing_error < 1 and 0 < e.gain_error < 0.1
    e = exposures[0]
    usable = replace(e, doubt=None).keep
    assert sorted((~usable).nonzero().tolist()) == sorted(map(list, made.lost))
    doubt = (usable & ~e.keep).nonzero().tolist()
    assert sorted(doubt) == sorted(map(list, made.doubt))
    x, y = torch.tensor([3.0, 150.0], dtype=F64), torch.tensor([20.0, 99.0], dtype=F64)
    mine = e.wcs.pixel_to_world(x, y)
    truth = WCS(made.frame).pixel_to_world(x + made.ahead, y)
    for a, b in zip(mine, truth, strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=0)


def test_counts_of_photons_become_light(tmp_path):
    """Images of the counts, of the exposure and of the background they should have."""
    torch.manual_seed(1)
    seconds = torch.linspace(2e4, 8e4, SHAPE[1]).expand(SHAPE).contiguous()
    empty = 1e-5 * seconds  # counts per pixel of a blank sky
    empty[:, 90:93] = 1e-5  # between two chips the pipeline has no background
    light = torch.zeros(SHAPE)
    light[SQUARE] = 1e-2  # counts per second and pixel
    counts = torch.poisson(empty + light * seconds)
    about = header(4.0) | {"TELESCOP": "XMM", "INSTRUME": "EMOS1", "FILTER": "Thin1"}
    about |= {"CONTENT": "EPIC IMAGE", "DSVAL4": "(1000:2000"}
    about |= {"DATE_OBS": "2009-07-29T06:00:00.000"}
    for name, image in {
        "M1S001IMAGE_": counts,
        "M1S001EXPMAP": seconds,
        "M1X000BKGMAP": empty,
    }.items():
        write(tmp_path / f"P0604960401{name}3000.FTZ", (image, about))
    path = tmp_path / "P0604960401M1S001IMAGE_3000.FTZ"
    assert blur_files(path) == {}
    [e] = open_exposures(path)
    assert (e.band, e.time_mjd) == ("XMM MOS 1-2 keV", 55041.25)
    assert not bool(e.mask[:, 90:93].any()) and int((~e.mask).sum()) == 3 * SHAPE[0]
    unit = 1 / (1509.19 * 316) / 1e6 / math.radians(4 / 3600) ** 2
    blank = e.mask.clone()
    blank[SQUARE] = False
    # what a photon adds, and the noise of a pixel without a source
    torch.testing.assert_close(e.photon[e.mask], unit / seconds[e.mask])
    ratio = e.data[blank] / e.variance[blank].sqrt()
    assert abs(float(ratio.mean())) < 0.02
    assert float(ratio.var()) == pytest.approx(1, rel=0.03)
    assert float(e.data[SQUARE].mean()) == pytest.approx(1e-2 * unit, rel=0.02)
    # the blur is a formula of the distance, and all of its light is within 300 arcsec
    psf = e.response.psf
    side = (len(psf.modes[0]) - 1) / 2 / psf.oversample * 4
    assert 300 <= side < 302 and e.response.error == 0.1
    o = torch.arange(-300, 301, dtype=F64)
    near = torch.hypot(o[:, None], o) < 20
    share = 1 - (1 + (20 / 4.9) ** 2) ** -0.42
    whole = 1 - (1 + (300 / 4.9) ** 2) ** -0.42
    table = psf.modes[0].double()
    assert float(table[near].sum() / table.sum()) == pytest.approx(
        share / whole, rel=2e-2
    )


OWN = """
["Mine"]
match = {INSTRUME = "MINE"}
images = {data = "", flags = ["sci", "msk"]}
jansky = "3631 * 10**(-0.4 * MAGZP)"
electrons = "GAIN"
linear = "0.8 * SATURATE"
filters.r = [0.64, 0.14]
band = "Mine r"
time = "OBSTIME / 86400 + 40587"
pointing_error = {WCSNAME = {"*GAIA*" = 0.02, "*" = 0.5}}
"""


def test_an_entry_of_your_own_opens_another_camera(tmp_path):
    """From the ground: the noise comes from the darkest parts of the image, and the blur
    from a function that sees the whole of it."""
    level, gain, read = 200.0, 5.0, 4.0
    data = scene(level, 1 / gain, read)
    about = {"INSTRUME": "MINE", "MAGZP": 26.0, "GAIN": gain, "SATURATE": 400.0}
    about |= header(1.0) | {"OBSTIME": 86400.0, "WCSNAME": "Fit to Gaia"}
    path = write(tmp_path / "a_sci.fits", (data, about))
    marked = torch.zeros(SHAPE[0] // 8, SHAPE[1] // 8, dtype=torch.int32)
    marked[2, 3] = 1  # one flag stands for eight pixels along each side
    write(tmp_path / "a_msk.fits", (marked, {}))
    (tmp_path / "mine.toml").write_text(OWN)
    seen = []

    def blur(e):
        seen.append(e.data.shape)
        return BLUR

    small = header(1.0, shape=(40, 40)) | {"NAXIS": 2, "NAXIS1": 40, "NAXIS2": 40}
    opened = [
        open_exposures(path, b, target=t, instruments=tmp_path / "mine.toml")[0]
        for b, t in ((BLUR, None), (blur, Target(small)))
    ]
    e, cut = opened
    assert seen == [SHAPE] and cut.data.shape[0] < SHAPE[0] and cut.response == BLUR
    assert (e.band, e.time_mjd, e.passband) == ("Mine r", 40588.0, (0.64, 0.14))
    assert (e.pointing_error, e.gain_error) == (0.02, None)
    unit = 3631 * 10 ** (-0.4 * 26.0) / 1e6 / math.radians(1 / 3600) ** 2
    noise = (read + level / gain) * unit**2
    assert float(e.variance[0, 0]) == pytest.approx(noise, rel=0.05)
    assert e.photon == pytest.approx(unit / gain)
    flagged = torch.zeros(SHAPE, dtype=torch.bool)
    flagged[16:24, 24:32] = True
    assert torch.equal(e.mask, ~flagged & (data <= 320))
    assert int((data > 320).sum()) > 100


@pytest.mark.parametrize(
    "change, message",
    [
        (("linear", "linaer"), "Mine has the unknown line linaer"),
        (("data = ", "sky = "), "Mine does not say data"),
        (("electrons", "#"), "Mine does not say electrons"),
        (("images", 'like = "Yours"\nimages'), "Mine is like Yours"),
        (("0.8 * SATURATE", "exp(SATURATE)"), "no formula of numbers"),
    ],
)
def test_an_entry_that_cannot_be_right_is_refused(change, message, tmp_path):
    (tmp_path / "mine.toml").write_text(OWN.replace(*change))
    about = {"INSTRUME": "MINE", "MAGZP": 26.0, "GAIN": 5.0, "SATURATE": 400.0}
    path = write(tmp_path / "a_sci.fits", (scene(200.0, 0.2, 4.0), about | header(1.0)))
    write(tmp_path / "a_msk.fits", (flags(), {}))
    with pytest.raises(ValueError, match=message):
        open_exposures(path, BLUR, instruments=tmp_path / "mine.toml")


@pytest.mark.parametrize("make", CAMERAS)
def test_exposures_without_values_still_say_where_they_look(make, tmp_path):
    files = make(tmp_path).files
    whole, hollow = (
        open_exposures(files, BLUR),
        open_exposures(files, BLUR, device="meta"),
    )
    for e, h in zip(whole, hollow, strict=True):
        assert h.data.is_meta and h.variance.is_meta and h.mask.is_meta
        assert (h.data.shape, h.band, h.time_mjd) == (e.data.shape, e.band, e.time_mjd)
    target, same = plan(whole), plan(hollow)
    assert target.header == same.header
    tiles = Tiles(12, 0.1)
    assert tiles.seen_by(whole) == tiles.seen_by(hollow) != []
    # a part of a detector as well
    [cut, *_] = open_exposures(files, BLUR, target=target)
    [part, *_] = open_exposures(files, BLUR, target=target, device="meta")
    assert part.data.shape == cut.data.shape


def test_only_the_part_of_a_detector_that_shows_the_target_is_kept(tmp_path):
    """It says the same of the target as the whole detector does."""
    made = acs(tmp_path)
    # a blur that changes over the detector goes along
    shapes = PSFModes(
        torch.stack([bell(2.0), bell(2.4) - bell(2.0)]),
        oversample=4,
        pixel_integrated=True,
    )
    blur = Response(shapes, lambda x, y: torch.stack([x * 0 + 1, (x - y) / 200], -1))
    first, second = open_exposures(made.files, blur)
    ra, dec = (
        float(v)
        for v in second.wcs.pixel_to_world(*torch.tensor([[60.0], [70.0]], dtype=F64))
    )
    small = header(0.03, shape=(64, 64)) | {"CRVAL1": ra, "CRVAL2": dec}
    target = Target(small | {"NAXIS": 2, "NAXIS1": 64, "NAXIS2": 64})
    [cut] = open_exposures(made.files, blur, target=target)
    rows, columns = cut.data.shape
    assert rows < SHAPE[0] and columns < SHAPE[1]
    # both take the shape of the pixels in the middle of the same one
    corner = (cut.data[0, 0] == second.data).nonzero()[0].tolist()
    doubt = second.doubt[corner[0] :, corner[1] :][:rows, :columns]
    assert torch.equal(cut.doubt, doubt) and bool(doubt.any())
    middle = (columns - 1) / 2 + corner[1], (rows - 1) / 2 + corner[0]
    second = replace(second, response=replace(blur, at=middle))
    whole, part = gather([second], target), gather([cut], target)
    for name in ("data", "weight", "kernel", "noise"):
        a, b = getattr(whole, name), getattr(part, name)
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * float(a.abs().max()))
    assert float(whole.weight.abs().max()) > 0


def test_a_detector_without_a_good_part_is_left_out(tmp_path):
    made = acs(tmp_path)
    data = torchfits.read(str(made.files[0]), hdu=1)
    frame = dict(torchfits.read_header(str(made.files[0]), 1))
    assert len(open_exposures(made.files, BLUR)) == 2
    torchfits.replace_hdu(
        str(made.files[0]), 1, torchfits.TensorHDU(data * math.nan, frame)
    )
    torchfits.clear_file_cache()
    assert len(open_exposures(made.files, BLUR)) == 1


@pytest.mark.parametrize(
    "change, message",
    [
        ({"TELESCOP": "KEPLER"}, "is of KEPLER ACS WFC, which is not in the table"),
        ({"FILTER2": "POL0V"}, "was taken through POL0V, which is no filter"),
    ],
)
def test_a_file_that_cannot_be_opened_says_why(change, message, tmp_path):
    [path] = acs(tmp_path).files
    parts = [
        (torchfits.read(str(path), hdu=k), dict(torchfits.read_header(str(path), k)))
        for k in range(torchfits.read_num_hdus(str(path)))
    ]
    parts[0][1].update(change)
    write(tmp_path / "other_flc.fits", *parts)
    with pytest.raises(ValueError, match=message):
        blur_files(tmp_path / "other_flc.fits")


# ------------------------------------------------------------------ blur
def stsci(path: Path, *tables: torch.Tensor, places: list[list[float]]) -> Path:
    """A table as STScI writes it, at some columns and rows of a detector."""
    about = {"NXPSFS": len(places[0]), "NYPSFS": len(places[1])}
    for key, at in zip(("IPSFX", "JPSFY"), places, strict=True):
        about |= {f"{key}{i + 1:02d}": v for i, v in enumerate(at)}
    # they are given in light per pixel, not per value
    return write(path, (16 * torch.stack(tables).float(), about))


def test_a_blur_follows_its_table_over_the_detector(tmp_path):
    tables = [bell(w) for w in (1.8, 2.0, 2.2, 2.7)]
    path = stsci(tmp_path / "t.fits", *tables, places=[[0, 100], [0, 200]])

    def at(blur: Response, x: float, y: float) -> torch.Tensor:
        assert callable(blur.weights) and isinstance(blur.psf, PSFModes)
        share = blur.weights(torch.tensor([1.0 * x]), torch.tensor([1.0 * y]))[0]
        table = torch.einsum("q,qij->ij", share.double(), blur.psf.modes.double())
        return table / blur.psf.modes[0].sum()

    def read(path: Path, modes: int) -> Response:
        return tel._response(tel._read_tables(path, 4), modes)

    full = read(path, 4)
    for (x, y), table in zip(((0, 0), (100, 0), (0, 200), (100, 200)), tables):
        torch.testing.assert_close(at(full, x, y), table, atol=1e-6, rtol=0)
    mean = sum(tables) / 4
    torch.testing.assert_close(at(full, 50, 100), mean, atol=1e-6, rtol=0)
    # beyond the last place it stays as it is there
    torch.testing.assert_close(at(full, 300, 500), tables[3], atol=1e-6, rtol=0)
    one = read(path, 1)
    assert one.weights is None and isinstance(one.psf, PSFModes)
    kept = one.psf.modes[0].double()
    torch.testing.assert_close(kept / kept.sum(), mean, atol=1e-6, rtol=0)
    # two shapes are nearer to each place than one
    two = read(path, 2)
    miss = [
        float((at(two, 100, 200) - tables[3]).norm()),
        float((mean - tables[3]).norm()),
    ]
    assert miss[0] < 0.3 * miss[1]
    # a table that is the same everywhere has no other shapes
    same = stsci(tmp_path / "s.fits", *tables[:1] * 4, places=[[0, 100], [0, 200]])
    assert len(read(same, 3).psf.modes) == 1
    with pytest.raises(ValueError, match="one or more"):
        read(path, 0)


def test_a_filter_without_a_table_takes_those_of_its_neighbours(tmp_path):
    [path] = nircam(tmp_path).files
    names = blur_files(path)
    assert sorted(names) == ["STDPSF_NRCBL_F360M.fits", "STDPSF_NRCBL_F410M.fits"]
    assert all(url.endswith(f"/LWC/{name}") for name, url in names.items())
    folder = tmp_path / "blurs"
    folder.mkdir()
    with pytest.raises(
        FileNotFoundError, match=r"no STDPSF_NRCBL_F360M.fits.*https://"
    ):
        open_exposures(path, folder)
    with pytest.raises(NotADirectoryError, match="no such folder"):
        open_exposures(path, folder / "none")
    # the width of a blur grows with the wavelength
    for name in names:
        wave = FILTERS[name.split("_")[2].removesuffix(".fits")][0]
        stsci(folder / name, bell(wave / 1.8, half=40), places=[[0], [0]])
    [e] = open_exposures(path, folder)
    truth = bell(FILTERS["F405N"][0] / 1.8, half=40)
    assert isinstance(e.response.psf, PSFModes)
    assert width(e.response.psf.modes[0]) == pytest.approx(width(truth), rel=0.01)
    assert e.response.error == 0.040
    # a new table in the place of an old one counts
    assert open_exposures(path, folder)[0].response is e.response
    for name in names:
        stsci(folder / name, bell(4.0, half=40), places=[[0], [0]])
    [e] = open_exposures(path, folder)
    assert width(e.response.psf.modes[0]) > 1.5 * width(truth)


@pytest.mark.parametrize("time, name", [(54000.0, "F606W"), (59000.0, "F606W_SM4")])
def test_the_blur_of_a_chip_is_that_of_its_place_and_time(time, name, tmp_path):
    """The repair of ACS changed its blur. The second chip lies above the first."""
    files = acs(tmp_path, time).files
    assert list(blur_files(files)) == [f"STDPSF_ACSWFC_{name}.fits"]
    path = tmp_path / f"STDPSF_ACSWFC_{name}.fits"
    stsci(path, bell(2.0), bell(2.6), places=[[0], [0, 4096]])
    first, second = open_exposures(files, tmp_path, modes=2)
    at = torch.tensor([5.0]), torch.tensor([0.0])
    low, high = (e.response.weights(*at)[0, 1] for e in (first, second))
    assert first.response.error == second.response.error == 0.023
    # the middle between both places is where the second chip begins
    assert float(low.abs()) == pytest.approx(1, rel=1e-3)
    assert float(high) == pytest.approx(0, abs=1e-3)


def three_corners(width: float, half: int, fine: int) -> torch.Tensor:
    o = torch.arange(-half, half + 1, dtype=F64)
    turn = torch.cos(
        3 * torch.atan2(o[:, None].expand(len(o), -1), o.expand(len(o), -1))
    )
    r2 = (o[:, None] ** 2 + o**2) / (width * fine) ** 2
    table = bell(width, half, fine) * (1 + turn * r2.clamp(max=0.3))
    return table / table.sum()


def test_the_upside_down_detectors_of_euclid_see_the_blur_so(tmp_path):
    upright = three_corners(2.0, 12, 6)
    [path] = nisp(tmp_path).files
    [name] = blur_files(path)
    detectors = [f"DET{row}{column}" for column in (1, 2) for row in (1, 2, 3, 4)]
    images = [
        (upright.flip(0, 1) if d[3] in "34" else upright, {"EXTNAME": f"{d}.PSF"})
        for d in detectors
    ]
    write(tmp_path / name, (torch.zeros(1), {}), *images)
    first, second = open_exposures(path, tmp_path)  # DET11 and DET31
    for e, table in ((first, upright), (second, upright.flip(0, 1))):
        assert isinstance(e.response.psf, PSFModes) and e.response.psf.oversample == 6
        kept = e.response.psf.modes[0].double()
        torch.testing.assert_close(kept / kept.sum(), table, atol=1e-6, rtol=0)


def test_the_blur_of_euclids_visible_camera_gets_the_values_between(tmp_path):
    """Its table has one value per pixel. Waves with at least two are known everywhere."""
    few, many = bell(3.6, half=10, fine=1), bell(3.6, half=40, fine=4)
    [path] = vis(tmp_path).files
    [name] = blur_files(path)
    assert name.endswith(".psf")
    # the terms of a polynomial over a quadrant, of which the first is its middle
    terms = torch.stack([few, 0.1 * few, -0.2 * few]).float()
    about = {"EXTNAME": "PSF_DATA", "PSFAXIS1": 21, "PSFAXIS2": 21, "PSFAXIS3": 3}
    parts = [torchfits.TensorHDU(torch.zeros(1), {})]
    parts.append(torchfits.TableHDU({"PSF_MASK": terms.reshape(1, -1)}, header=about))
    torchfits.write(str(tmp_path / name), torchfits.HDUList(parts))
    first, _ = open_exposures(path, tmp_path)
    kept = first.response.psf.modes[0].double()
    torch.testing.assert_close(kept / kept.sum(), many, atol=2e-5, rtol=0)


def test_the_blur_of_wise_follows_its_81_places(tmp_path):
    files = wise(tmp_path).files
    [name] = blur_files(files)
    assert name == "pass2_w1_psf.tar.gz"
    tables = [bell(w, half=32, fine=8) for w in torch.linspace(2.0, 3.0, 9).tolist()]
    with tarfile.open(tmp_path / name, "w:gz") as tar:
        for i, j in product(range(9), repeat=2):  # it grows wider from column to column
            path = tmp_path / f"wise-w1-psf-wpro-09x09-{i + 1:02d}x{j + 1:02d}.fits"
            edges = {"XLO": 114 * i + 1.0, "XHI": 114 * i + 114.0}
            edges |= {"YLO": 114 * j + 1.0, "YHI": 114 * j + 114.0}
            write(path, (7.0 * tables[i].float(), edges))
            entry = tarfile.TarInfo(f"psf/{path.name}")
            entry.size = path.stat().st_size
            tar.addfile(entry, io.BytesIO(path.read_bytes()))
    mean = sum(tables) / 9
    [one], [four] = (open_exposures(files, tmp_path, modes=n) for n in (1, 4))
    for blur in (one.response, four.response):
        assert isinstance(blur.psf, PSFModes) and blur.psf.oversample == 8
        kept = blur.psf.modes[0].double()
        torch.testing.assert_close(kept / kept.sum(), mean, atol=1e-6, rtol=0)
    # through the mean the light of stars differs from place to place
    light = [float((t * mean).sum() / mean.square().sum()) - 1 for t in tables]
    spread = math.sqrt(sum(v**2 for v in light) / 9)
    assert spread > 0.1
    assert one.response.error == pytest.approx(math.hypot(0.005, spread), rel=1e-5)
    # but not where the blur follows them
    assert four.response.error == pytest.approx(0.005, rel=1e-2)
    x = torch.tensor([56.5, 512 - 0.5, 1000.0])
    found = torch.einsum(
        "nq,qij->nij", four.response.weights(x, x), four.response.psf.modes / 64
    )
    for table, k in zip(found.double(), (0, 4, 8), strict=True):
        torch.testing.assert_close(table, tables[k], atol=2e-5, rtol=0)


def test_stars_that_saturate_early_do_not_set_the_photons():
    """In a crowded field more than a hundredth of the values are such stars, whose light
    comes from fewer reads and has more variance."""
    r = torch.Generator().manual_seed(9)
    light = 10 ** (4 * torch.rand(20000, generator=r) - 2)  # 0.01 to 100
    stated = 1e-3 * light * torch.where(light > 30, 20.0, 1.0) + 1e-4
    assert tel._photons(stated, light, 0.0, 1e-4) == pytest.approx(1e-3, rel=0.05)
