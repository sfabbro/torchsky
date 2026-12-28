"""A window of a whole SPHEREx frame loads exactly as an IRSA cutout of the same pixels (track A at NEP:
whole frames instead of 10' cutouts). The frame and its cutout live in memory: the FITS readers the loader
calls are replaced by lookups in a dict."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import space_loaders as sl  # noqa: E402

H = W = 120
NZ = 7  # ePSF zones per axis (441 = 21 x 21 on the real detector)
OS = 5


def _frame(rng: np.random.Generator) -> dict:
    """A small 'whole frame': image, flags, variance, zodi, a zone grid of ePSFs and a WCS-WAVE table."""
    h1 = {
        "DETECTOR": 3,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": 270.0,
        "CRVAL2": 66.56,
        "CRPIX1": 60.5,
        "CRPIX2": 60.5,
        "CD1_1": -6.15 / 3600,
        "CD1_2": 0.0002,
        "CD2_1": 0.0001,
        "CD2_2": 6.15 / 3600,
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        # alternate WCS 'A': file pixel -> detector pixel (a frame starts at detector pixel 5)
        "CRPIX1A": 1.0,
        "CRPIX2A": 1.0,
        "CRVAL1A": 5.0,
        "CRVAL2A": 5.0,
        "CDELT1A": 1.0,
        "CDELT2A": 1.0,
        # wavelength -TAB coordinates
        "CRPIX1W": 1.0,
        "CRPIX2W": 1.0,
        "CRVAL1W": 0.0,
        "CRVAL2W": 0.0,
        "CDELT1W": 1.0,
        "CDELT2W": 1.0,
        "MJD-AVG": 60800.0,
        "OBSID": "fake",
    }
    h2 = {"MP_SOURCE": 21, "MP_NONFUNC": 0, "MP_HOT": 1}
    img = rng.normal(1.0, 0.1, (H, W))
    img[30:34, 80:84] += 50.0  # sources
    img[90:93, 20:23] += 80.0
    flg = np.zeros((H, W), np.int64)
    flg[30:34, 80:84] |= 1 << 21
    flg[5, 7] |= 1 << 1  # a hot pixel
    var = np.full((H, W), 0.01) + 0.002 * np.maximum(img - 1.0, 0.0)
    zodi = 0.5 + 0.001 * np.arange(W)[None, :] + np.zeros((H, 1))
    # zone centres in detector coordinates, each zone a Gaussian of its own width
    c = np.linspace(10.0, 120.0, NZ)
    xc, yc = [a.ravel() for a in np.meshgrid(c, c)]
    side = 11 * OS
    u = (np.arange(side) - side // 2) / OS
    uu, vv = np.meshgrid(u, u)
    epsf = np.stack(
        [
            np.exp(-0.5 * (uu**2 + vv**2) / (0.6 + 0.01 * k) ** 2).ravel()
            for k in range(NZ * NZ)
        ]
    )
    X = np.linspace(-5.0, 200.0, 9)
    Y = np.linspace(-5.0, 200.0, 8)
    vals = np.stack(
        [
            0.75 + 0.01 * X[None, :] + 0.002 * Y[:, None] + 0 * X[None, :],
            0.02 + 0 * X[None, :] + 0 * Y[:, None],
        ],
        axis=-1,
    )
    return {
        "headers": {1: h1, 2: h2, 5: {"OVSMPX": OS}},
        "arrays": {1: img, 2: flg, 3: var, 4: zodi},
        "extnames": ["", "IMAGE", "FLAGS", "VARIANCE", "ZODI", "EPSF", "WCS-WAVE"],
        "tables": {
            5: {"XCENTER": xc, "YCENTER": yc, "EPSF": epsf},
            6: {"X": X, "Y": Y, "VALUES": vals.reshape(1, -1)},
        },
    }


def _cutout(fr: dict, x0: int, y0: int, nx: int, ny: int) -> dict:
    """What IRSA's cutout service returns: the same extensions, the pixels sliced, every reference pixel
    (celestial, detector 'A', wavelength 'W') moved by the window origin."""
    h1 = dict(fr["headers"][1])
    for k, d in (
        ("CRPIX1", x0),
        ("CRPIX2", y0),
        ("CRPIX1A", x0),
        ("CRPIX2A", y0),
        ("CRPIX1W", x0),
        ("CRPIX2W", y0),
    ):
        h1[k] = h1[k] - d
    sl_ = (slice(y0, y0 + ny), slice(x0, x0 + nx))
    return {
        "headers": {**fr["headers"], 1: h1},
        "arrays": {k: v[sl_].copy() for k, v in fr["arrays"].items()},
        "extnames": fr["extnames"],
        "tables": fr["tables"],
    }


@pytest.fixture
def files(monkeypatch):
    import torchfits

    store: dict[str, dict] = {}
    monkeypatch.setattr(
        sl, "read_header_upper", lambda p, i: dict(store[p]["headers"].get(i, {}))
    )
    monkeypatch.setattr(
        torchfits, "read_tensor", lambda p, i: torch.as_tensor(store[p]["arrays"][i])
    )
    monkeypatch.setattr(torchfits, "read_num_hdus", lambda p: len(store[p]["extnames"]))
    monkeypatch.setattr(torchfits, "read_extname", lambda p, i: store[p]["extnames"][i])
    monkeypatch.setattr(torchfits, "read", lambda p, hdu: store[p]["tables"][hdu])
    return store


@pytest.mark.parametrize("win", [(0, 0, 120, 120), (70, 20, 40, 32), (11, 77, 36, 40)])
def test_a_window_of_a_frame_is_the_cutout_of_the_same_pixels(files, win):
    rng = np.random.default_rng(3)
    fr = _frame(rng)
    files["frame.fits"] = fr
    files["cut.fits"] = _cutout(fr, *win)
    kw = {"ra0_deg": 270.0, "dec0_deg": 66.56}
    a = sl.load_spherex_exposure("frame.fits", window=win, **kw)
    b = sl.load_spherex_exposure("cut.fits", **kw)
    ea, eb = a.exposure, b.exposure
    assert np.asarray(ea.y).shape == (win[3], win[2])
    for f in ("y", "mask", "var0"):
        assert np.array_equal(np.asarray(getattr(ea, f)), np.asarray(getattr(eb, f))), f
    assert ea.gain_inv == eb.gain_inv and ea.var0_level == eb.var0_level
    assert np.allclose(a.lam_map_um, b.lam_map_um, atol=1e-12) and np.allclose(
        a.bw_map_um, b.bw_map_um
    )
    assert np.array_equal(a.zodi_map_mjysr, b.zodi_map_mjysr)
    # the same ePSF zone: the one nearest the window centre on the detector
    assert ea.basis.name == eb.basis.name and np.array_equal(
        ea.basis.modes, eb.basis.modes
    )
    xc, yc = fr["tables"][5]["XCENTER"], fr["tables"][5]["YCENTER"]
    det = (5.0 + win[0] + 0.5 * (win[2] - 1), 5.0 + win[1] + 0.5 * (win[3] - 1))
    want = int(np.argmin((xc - det[0]) ** 2 + (yc - det[1]) ** 2))
    assert ea.basis.name.endswith(f"_epsf{want}_O{OS}")
    # the same sky positions for every pixel
    pix = (
        np.stack(np.meshgrid(np.arange(win[2]), np.arange(win[3])), -1)
        .reshape(-1, 2)
        .astype(float)
    )
    pa, pb = ea.wcs.pixel_to_world_deg(pix), eb.wcs.pixel_to_world_deg(pix)
    assert np.allclose(np.asarray(pa), np.asarray(pb), atol=1e-10)
    assert np.allclose(ea.wcs.pixel_to_sky(pix), eb.wcs.pixel_to_sky(pix), atol=1e-8)
    assert ea.wcs.pix_scale_arcsec == pytest.approx(eb.wcs.pix_scale_arcsec, rel=1e-12)
    if win != (0, 0, 120, 120):
        assert ea.name.endswith(f"@{win[0]},{win[1]}")


def test_a_window_outside_the_frame_is_refused(files):
    files["frame.fits"] = _frame(np.random.default_rng(4))
    for win in [(100, 0, 40, 10), (-1, 0, 10, 10), (0, 0, 0, 5)]:
        with pytest.raises(ValueError, match="outside"):
            sl.load_spherex_exposure("frame.fits", window=win)


def test_flags_are_read_by_name_in_both_header_forms():
    import audit_headers_s2 as ah

    qr3 = {"MSKN0000": "TRANSIENT", "MSKM0000": 1, "MSKN0017": "PERSIST", "MSKM0017": 131072,
           "MSKN0021": "SOURCE", "MSKM0021": 2097152, "MSKD0021": "text", "MSKN0028": "HALO", "MSKM0028": 1 << 28}  # fmt: skip
    assert ah.spherex_flag_bits(qr3) == {"TRANSIENT": 0, "PERSIST": 17, "SOURCE": 21, "HALO": 28}  # fmt: skip
    assert ah.spherex_fatal_bitmask(qr3) == 1 | 1 << 17
    assert ah.spherex_flag_bits({"MP_HOT": 3, "MP_SOURCE": 5}) == {"HOT": 3, "SOURCE": 5}  # fmt: skip
    assert ah.spherex_fatal_bitmask({"MP_HOT": 3, "MP_SOURCE": 5}) == 1 << 3
    default = ah.spherex_fatal_bitmask({})
    assert default == ah.SPHEREX_DEFAULT_FATAL_MASK and default >> 17 & 1
    assert not default >> 21 & 1 and not default >> 28 & 1
    with pytest.raises(ValueError):
        ah.spherex_flag_bits({"MSKN0001": "HOT", "MSKM0001": 3})


def test_unflagged_broken_pixels_are_masked_and_bright_sources_kept(files):
    fr = _frame(np.random.default_rng(0))
    clean = _frame(np.random.default_rng(0))
    img, var = fr["arrays"][1], fr["arrays"][3]
    img[60, 60] = -900.0  # a dead pixel, as noisy as the real ones say they are
    var[60, 60] = 150.0
    img[61, 70] = -5.0  # far below the sky for its own ordinary variance
    var[62, 80] = 0.05  # five times the sky's noise at the sky's level
    files["x"], files["clean"] = fr, clean
    got = sl.load_spherex_exposure("x", ra0_deg=10.0, dec0_deg=20.0).exposure.mask
    ref = sl.load_spherex_exposure("clean", ra0_deg=10.0, dec0_deg=20.0).exposure.mask
    lost = {tuple(p) for p in np.argwhere(np.asarray(ref) & ~np.asarray(got))}
    assert lost == {(60, 60), (61, 70), (62, 80)}
    assert np.asarray(ref)[30:34, 80:84].all() and np.asarray(ref)[90:93, 20:23].all()
