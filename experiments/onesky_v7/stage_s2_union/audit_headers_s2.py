"""Stage S2 Multi-Space FITS Header Auditor (public torchfits + torchsky.WCS ONLY).

Audits all 7 space telescope families covering SMACS 0723 (or any multi-instrument sky field)
BEFORE splits are constructed or any model is fit:
  1. JWST NIRCam (multi-epoch imaging + WFSS)
  2. JWST MIRI (imager)
  3. JWST NIRISS (direct imaging — resolves optical filter from PUPIL when FILTER='CLEAR' — + WFSS)
  4. HST (WFC3/IR _flt, WFC3/UVIS _flc multi-chip, ACS/WFC _flc multi-chip, WFPC2 c0m;
          explicitly flags WFPC2 _c1m / FILETYPE='SDQ' as dq_mask_only)
  5. SPHEREx Level-2 LVF cutouts (QR2 IMAGE PSF cube & QR3 BINTABLE EPSF, exact WCS-WAVE -TAB
          per-pixel wavelength/bandwidth, and FLAGS fatal-bit mask preserving MP_SOURCE bit 21)
  6. Spitzer IRAC (cbcd + paired cbunc/bimsk sidecars, CHNLNUM -> IRAC_CH1/CH2, AORKEY, MJD_OBS)
  7. GALEX FUV/NUV (-cnt + paired -exp/-skybg/-flags, exact UNIX-epoch/DATE-OBS MJD conversion,
          true Poisson photon-counting regime)

Strictly forbids `astropy.io.fits` and `fitsio`; uses public `torchfits` and `torchsky.wcs.WCS`.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Default SMACS J0723.3-7327 field center [deg]
SMACS_RA0_DEG = 110.8375
SMACS_DEC0_DEG = -73.4547

# SPHEREx FLAGS bits that make a pixel unusable, with their Level-2 values (for a header without definitions).
# Not SOURCE (21), which marks good pixels on catalogued sources, nor HALO (28), advisory: in 14 NEP frames its
# pixels are no more often far from the sky than the others.
SPHEREX_FATAL_BITS = {
    "TRANSIENT": 0,
    "OVERFLOW": 1,
    "SUR_ERROR": 2,
    "PHANTOM": 4,
    "REFERENCE": 5,
    "NONFUNC": 6,
    "DICHROIC": 7,
    "MISSING_DATA": 9,
    "HOT": 10,
    "COLD": 11,
    "FULLSAMPLE": 12,
    "PHANMISS": 14,
    "NONLINEAR": 15,
    "PERSIST": 17,
    "OUTLIER": 19,
    "CROSSTALK": 20,
    "GHOST": 22,
    "GHOST_FPA": 23,
    "GHOST_EXT": 24,
    "STREAK": 25,
    "BLOOM": 26,
    "SNOWBALL": 27,
}
SPHEREX_DEFAULT_FATAL_MASK = sum(1 << b for b in SPHEREX_FATAL_BITS.values())

# Spitzer IRAC sidecar suffixes (paired with *_cbcd.fits / *_bcd.fits, never audited standalone)
SPITZER_SIDECAR_SUFFIXES = (
    "_cbunc.fits",
    "_bunc.fits",
    "_bimsk.fits",
    "_bdmsk.fits",
    "_brmsk.fits",
)
# GALEX non-count map suffixes (paired with *-cnt.fits.gz, never audited standalone)
GALEX_SIDECAR_MARKERS = (
    "-exp.fits",
    "-skybg.fits",
    "-flags.fits",
    "-rrhr.fits",
    "-int.fits",
    "-wt.fits",
)


def _clean(val: Any) -> Any:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip()
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (np.floating, float)):
        return None if not math.isfinite(float(val)) else float(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def read_header_upper(path: str, hdu: int | str) -> dict[str, Any]:
    import torchfits

    raw = torchfits.read_header(path, hdu)
    return {str(k).upper(): _clean(v) for k, v in dict(raw).items()}


def parse_iso_to_mjd(date_str: str | None, time_str: str | None = None) -> float | None:
    """Convert ISO-8601 DATE-OBS (+ optional TIME-OBS) to MJD without astropy.time."""
    if not date_str:
        return None
    s = str(date_str).strip()
    if not s:
        return None
    if "T" not in s and time_str:
        s = f"{s}T{str(time_str).strip()}"
    s = s.rstrip("Z")
    try:
        dt = (
            datetime.datetime.fromisoformat(s)
            if "T" in s
            else datetime.datetime.fromisoformat(f"{s}T00:00:00")
        )
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        unix_s = dt.timestamp()
        return unix_s / 86400.0 + 40587.0
    except Exception:
        return None


def spherex_flag_bits(flags_header: dict[str, Any]) -> dict[str, int]:
    """{name: bit} of a Level-2 FLAGS header: MP_<name> = bit cards (QR2), or pairs MSKNnnnn = name,
    MSKMnnnn = 2^bit (DR1, QR3)."""
    out = {}
    for k, v in flags_header.items():
        if v is None:
            continue
        if k.startswith("MP_"):
            out[k[3:]] = int(v)
        elif k.startswith("MSKN") and flags_header.get("MSKM" + k[4:]) is not None:
            value = int(flags_header["MSKM" + k[4:]])
            if value <= 0 or value & (value - 1):
                raise ValueError(f"MSKM{k[4:]} = {value} is not a single bit")
            out[str(v).strip().upper()] = value.bit_length() - 1
    return out


def spherex_fatal_bitmask(flags_header: dict[str, Any]) -> int:
    """The bits of `SPHEREX_FATAL_BITS` as this FLAGS header defines them (SPHEREX_DEFAULT_FATAL_MASK if it
    defines none)."""
    bits = spherex_flag_bits(flags_header)
    known = [1 << b for n, b in bits.items() if n in SPHEREX_FATAL_BITS]
    return sum(known) if known else SPHEREX_DEFAULT_FATAL_MASK


def eval_spherex_wcs_wave(
    sci_header: dict[str, Any],
    wave_table: dict[str, Any],
    x_pix: np.ndarray,
    y_pix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact FITS Paper III `-TAB` SPHEREx `WCS-WAVE` (wavelength, bandwidth) [um].

    Parameters
    ----------
    sci_header:
        Uppercase header dict from SPHEREx HDU 1 (`IMAGE`), containing `CRPIX1W`, `CRPIX2W`,
        `CRVAL1W`, `CRVAL2W`, `CDELT1W`, `CDELT2W`.
    wave_table:
        Dict read from SPHEREx `WCS-WAVE` binary table HDU (`X`, `Y`, `VALUES`).
    x_pix, y_pix:
        0-based cutout pixel coordinates (matching numpy `[y, x]` indexing).

    Returns
    -------
    lam_um, bw_um : float64 arrays of same shape as `x_pix` giving per-pixel central
        wavelength [um] and bandpass FWHM [um].
    """
    X_tab = np.asarray(wave_table["X"], dtype=np.float64).reshape(-1)
    Y_tab = np.asarray(wave_table["Y"], dtype=np.float64).reshape(-1)
    vals_raw = np.asarray(wave_table["VALUES"], dtype=np.float64)
    # FITS TDIM3 = '(2, Nx, Ny)' (Fortran order) -> C-order shape (Ny, Nx, 2)
    V = vals_raw.reshape(Y_tab.size, X_tab.size, 2)

    crpix1 = float(sci_header.get("CRPIX1W", 0.0))
    crpix2 = float(sci_header.get("CRPIX2W", 0.0))
    crval1 = float(sci_header.get("CRVAL1W", 1.0))
    crval2 = float(sci_header.get("CRVAL2W", 1.0))
    cdelt1 = float(sci_header.get("CDELT1W", 1.0))
    cdelt2 = float(sci_header.get("CDELT2W", 1.0))

    # FITS Paper III (Greisen+ 2006): 1-based FITS pixel p_f = p_0 + 1;
    # intermediate coordinate psi = CRVAL + CDELT * (p_f - CRPIX).
    x_f = np.asarray(x_pix, dtype=np.float64) + 1.0
    y_f = np.asarray(y_pix, dtype=np.float64) + 1.0
    psi_x = crval1 + cdelt1 * (x_f - crpix1)
    psi_y = crval2 + cdelt2 * (y_f - crpix2)

    # Bilinear interpolation on non-uniform rectilinear grid (X_tab, Y_tab)
    # Clamp cleanly to table domain (matching WCSLIB -TAB boundary behavior).
    px_c = np.clip(psi_x, X_tab[0], X_tab[-1])
    py_c = np.clip(psi_y, Y_tab[0], Y_tab[-1])

    ix = np.clip(np.searchsorted(X_tab, px_c, side="right") - 1, 0, X_tab.size - 2)
    iy = np.clip(np.searchsorted(Y_tab, py_c, side="right") - 1, 0, Y_tab.size - 2)

    dx = np.maximum(X_tab[ix + 1] - X_tab[ix], 1e-12)
    dy = np.maximum(Y_tab[iy + 1] - Y_tab[iy], 1e-12)
    tx = (px_c - X_tab[ix]) / dx
    ty = (py_c - Y_tab[iy]) / dy

    v00 = V[iy, ix]
    v10 = V[iy, ix + 1]
    v01 = V[iy + 1, ix]
    v11 = V[iy + 1, ix + 1]
    interp = (
        v00 * ((1.0 - tx) * (1.0 - ty))[..., None]
        + v10 * (tx * (1.0 - ty))[..., None]
        + v01 * ((1.0 - tx) * ty)[..., None]
        + v11 * (tx * ty)[..., None]
    )
    # PV1_3W = 1 -> axis 0 is wavelength [um], PV2_3W = 2 -> axis 1 is bandwidth [um]
    i_lam = int(sci_header.get("PV1_3W", 1)) - 1
    i_bw = int(sci_header.get("PV2_3W", 2)) - 1
    return interp[..., i_lam], interp[..., i_bw]


def _angsep_arcmin(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    sd = math.sin(0.5 * (d2 - d1))
    sr = math.sin(0.5 * (r2 - r1))
    a = sd * sd + math.cos(d1) * math.cos(d2) * sr * sr
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))) * 60.0


def _inspect_wcs_geometry(
    header: dict[str, Any],
    ra0_deg: float,
    dec0_deg: float,
    overlap_margin_arcmin: float = 2.5,
) -> dict[str, Any]:
    """Validate FITS WCS via public torchsky.WCS and check target overlap."""
    from torchsky.wcs import WCS

    n1 = int(header.get("NAXIS1") or 0)
    n2 = int(header.get("NAXIS2") or 0)
    if n1 <= 0 or n2 <= 0:
        return {
            "wcs_ok": False,
            "wcs_error": "missing NAXIS1/NAXIS2",
            "overlaps_target": False,
        }
    try:
        w = WCS(header)
        cx, cy = 0.5 * (n1 - 1), 0.5 * (n2 - 1)
        pts_x = torch.tensor(
            [cx, cx + 1.0, cx, 0.0, float(n1 - 1), 0.0, float(n1 - 1)],
            dtype=torch.float64,
        )
        pts_y = torch.tensor(
            [cy, cy, cy + 1.0, 0.0, 0.0, float(n2 - 1), float(n2 - 1)],
            dtype=torch.float64,
        )
        ra, dec = w.pixel_to_world(pts_x, pts_y)
        ra_c, dec_c = float(ra[0]), float(dec[0])
        # Local pixel scale from 1-pixel step along x and y at center
        s_x = _angsep_arcmin(ra_c, dec_c, float(ra[1]), float(dec[1])) * 60.0
        s_y = _angsep_arcmin(ra_c, dec_c, float(ra[2]), float(dec[2])) * 60.0
        pix_scale = math.sqrt(max(s_x * s_y, 1e-12))
        # Half-diagonal radius of footprint [arcmin]
        corner_r = max(
            _angsep_arcmin(ra_c, dec_c, float(ra[k]), float(dec[k]))
            for k in range(3, 7)
        )
        dist = _angsep_arcmin(ra_c, dec_c, ra0_deg, dec0_deg)
        # Roundtrip check at center + target pixel projection
        rx, ry = w.world_to_pixel(
            torch.tensor([ra_c, ra0_deg], dtype=torch.float64),
            torch.tensor([dec_c, dec0_deg], dtype=torch.float64),
        )
        rt_err = math.hypot(float(rx[0]) - cx, float(ry[0]) - cy)
        tx, ty = float(rx[1]), float(ry[1])
        target_inside = (0.0 <= tx < n1) and (0.0 <= ty < n2)
        overlaps = target_inside or (dist <= corner_r + overlap_margin_arcmin)
        return {
            "wcs_ok": math.isfinite(ra_c) and math.isfinite(dec_c) and (rt_err < 1e-2),
            "wcs_error": None if rt_err < 1e-2 else f"roundtrip_err={rt_err:.3e} px",
            "ra_center_deg": ra_c,
            "dec_center_deg": dec_c,
            "pix_scale_arcsec": pix_scale,
            "fov_radius_arcmin": corner_r,
            "dist_to_target_arcmin": dist,
            "target_pixel_xy": [tx, ty],
            "target_inside": bool(target_inside),
            "overlaps_target": bool(overlaps),
            "wcs_roundtrip_err_px": rt_err,
        }
    except Exception as exc:
        return {
            "wcs_ok": False,
            "wcs_error": f"{type(exc).__name__}: {exc}",
            "overlaps_target": False,
        }


def _resolve_jwst_filter_and_mode(h0: dict[str, Any]) -> tuple[str, str, str]:
    """Return (effective_filter, obs_mode, grism) handling NIRISS CLEAR+PUPIL and WFSS."""
    exp_type = str(h0.get("EXP_TYPE") or "").upper()
    filt = str(h0.get("FILTER") or "").upper()
    pupil = str(h0.get("PUPIL") or "").upper()
    is_wfss = (
        "WFSS" in exp_type
        or filt.startswith("GR150")
        or pupil.startswith("GRISM")
        or filt.startswith("GRISM")
    )
    if is_wfss:
        if filt.startswith("GR"):
            grism, blk = filt, pupil
        elif pupil.startswith("GR"):
            grism, blk = pupil, filt
        else:
            grism, blk = filt or "GRISM", pupil or "UNKNOWN"
        eff = f"{blk}+{grism}" if blk and blk != "CLEAR" else grism
        return eff, "wfss", grism
    if filt in ("", "CLEAR", "CLEAR1", "CLEAR2", "CLEARP") and pupil not in (
        "",
        "CLEAR",
        "CLEARP",
        "FLAT",
    ):
        return pupil, "imaging", ""
    return filt or "UNKNOWN", "imaging", ""


def _resolve_hst_filter(h0: dict[str, Any], inst: str) -> str:
    if inst == "ACS":
        f1 = str(h0.get("FILTER1") or "").upper()
        f2 = str(h0.get("FILTER2") or "").upper()
        for f in (f1, f2):
            if f and not f.startswith("CLEAR"):
                return f
        return f1 or f2 or "UNKNOWN"
    if inst == "WFPC2":
        for k in ("FILTNAM1", "FILTNAM2"):
            v = str(h0.get(k) or "").upper()
            if v:
                return v
        return "UNKNOWN"
    return str(h0.get("FILTER") or "UNKNOWN").upper()


def _jwst_readout_mode(h0: dict[str, Any]) -> tuple[str, int | None, bool]:
    patt = h0.get("READPATT")
    ng = h0.get("NGROUPS")
    ni = h0.get("NINTS")
    if patt is not None or ng is not None:
        parts = [str(patt or "?")]
        n_reads = int(ng) if ng is not None else None
        if n_reads is not None:
            parts.append(f"g{n_reads}")
        if ni is not None and int(ni) > 1:
            parts.append(f"i{int(ni)}")
        return "/".join(parts), n_reads, (n_reads is not None and n_reads <= 2)
    return "UNKNOWN", None, False


def _hst_readout_mode(
    h0: dict[str, Any], sub_inst: str
) -> tuple[str, int | None, bool]:
    samp = h0.get("SAMP_SEQ")
    nsamp = h0.get("NSAMP")
    if samp is not None or nsamp is not None:
        n_reads = int(nsamp) if nsamp is not None else None
        parts = [str(samp or "?")]
        if n_reads is not None:
            parts.append(f"ns{n_reads}")
        return "/".join(parts), n_reads, (n_reads is not None and n_reads <= 2)
    gain = h0.get("CCDGAIN") or h0.get("ATODGAIN")
    return f"{sub_inst}_g{gain}" if gain is not None else sub_inst, None, False


def is_sidecar_fits(path: str) -> bool:
    """Return True for auxiliary uncertainty/mask/exposure FITS paired with a science file."""
    low = os.path.basename(path).lower()
    if any(low.endswith(s) for s in SPITZER_SIDECAR_SUFFIXES):
        return True
    if any(m in low for m in GALEX_SIDECAR_MARKERS):
        return True
    return False


def audit_space_file(
    path: str,
    *,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    overlap_margin_arcmin: float = 2.5,
    check_data: bool = False,
) -> list[dict[str, Any]]:
    """Audit one FITS file across any of the 7 Stage S2 space instrument families.

    Returns a list of audited exposure records (1 per science chip/frame; empty list for
    recognized non-science sidecar files like Spitzer `*_cbunc.fits` or GALEX `*-exp.fits.gz`).
    """
    import torchfits

    if is_sidecar_fits(path):
        return []

    fname = os.path.basename(path)
    low = fname.lower()
    n_hdus = int(torchfits.read_num_hdus(path))
    h0 = read_header_upper(path, 0)
    h1 = read_header_upper(path, 1) if n_hdus > 1 else {}

    telescop = str(h0.get("TELESCOP") or h1.get("TELESCOP") or "").upper()
    instrume = str(h0.get("INSTRUME") or h1.get("INSTRUME") or "").upper()

    # ------------------------------------------------------------------
    # 1. SPHEREx Level-2 LVF cutout
    # ------------------------------------------------------------------
    if (
        str(h1.get("CTYPE1W") or "").upper() == "WAVE-TAB"
        or str(h1.get("PS1_0W") or "").upper() == "WCS-WAVE"
        or ("spx_l2" in low)
    ):
        det_num = h1.get("DETECTOR") or h0.get("DETECTOR")
        det_str = f"DET{det_num}" if det_num is not None else "UNKNOWN"
        obsid = str(h1.get("OBSID") or h0.get("OBSID") or Path(path).stem)
        h2 = read_header_upper(path, 2) if n_hdus > 2 else {}
        fatal_mask = spherex_fatal_bitmask(h2)
        psf_hdu = None
        psf_format = None
        wave_hdu = None
        for i in range(1, n_hdus):
            ext = str(torchfits.read_extname(path, i) or "").strip().upper()
            if ext == "PSF":
                psf_hdu = i
                psf_format = "image_cube_121"
            elif ext == "EPSF":
                psf_hdu = i
                psf_format = "bintable_epsf_441"
            elif ext == "WCS-WAVE":
                wave_hdu = i

        n1 = int(h1.get("NAXIS1") or 0)
        n2 = int(h1.get("NAXIS2") or 0)
        lam_c, bw_c, lam_min, lam_max = None, None, None, None
        if wave_hdu is not None:
            wt = torchfits.read(path, hdu=wave_hdu)
            if isinstance(wt, tuple):
                wt = wt[0]
            cx_a = np.array([0.5 * (n1 - 1), 0.0, float(n1 - 1), 0.0, float(n1 - 1)])
            cy_a = np.array([0.5 * (n2 - 1), 0.0, 0.0, float(n2 - 1), float(n2 - 1)])
            lams, bws = eval_spherex_wcs_wave(h1, wt, cx_a, cy_a)
            lam_c, bw_c = float(lams[0]), float(bws[0])
            lam_min, lam_max = float(np.min(lams)), float(np.max(lams))

        geom = _inspect_wcs_geometry(h1, ra0_deg, dec0_deg, overlap_margin_arcmin)
        mjd = (
            h1.get("MJD-AVG")
            or h1.get("MJD-OBS")
            or parse_iso_to_mjd(h1.get("DATE-OBS"))
        )
        exptime = h2.get("XPOSURE") or h1.get("XPOSURE") or h2.get("TELAPSE") or 113.6
        rec: dict[str, Any] = {
            "rootname": Path(path).stem,
            "file": fname,
            "path": path,
            "telescope": "SPHEREX",
            "instrument": "SPHEREX",
            "detector": det_str,
            "filter": f"LVF_D{det_num}" if det_num is not None else "LVF",
            "obs_mode": "lvf_spectral",
            "data_kind": "gaussian_image",
            "product_role": "science",
            "sci_hdu": 1,
            "chip_extver": 1,
            "readout_mode": "SUR_LVF",
            "ngroups": None,
            "two_read_cr_risk": False,
            "exptime_s": float(exptime),
            "bunit": h1.get("BUNIT") or "MJy / sr",
            "mjd": float(mjd) if mjd is not None else None,
            "pa_v3": None,
            "visit_key": obsid,
            "dither_group": obsid,
            "shape": [n2, n1],
            "psf_hdu": psf_hdu,
            "psf_format": psf_format,
            "wave_hdu": wave_hdu,
            "lam_center_um": lam_c,
            "bw_center_um": bw_c,
            "lam_range_um": [lam_min, lam_max] if lam_min is not None else None,
            "spherex_fatal_mask": int(fatal_mask),
            **geom,
        }
        if check_data:
            img = np.asarray(torchfits.read_tensor(path, 1))
            flg = np.asarray(torchfits.read_tensor(path, 2), dtype=np.int64)
            rec["finite_frac"] = float(np.isfinite(img).mean()) if img.size else 0.0
            rec["fatal_flag_frac"] = (
                float(((flg & fatal_mask) != 0).mean()) if flg.size else 0.0
            )
            rec["source_flag_frac"] = (
                float((((flg >> 21) & 1) != 0).mean()) if flg.size else 0.0
            )
        return [rec]

    # ------------------------------------------------------------------
    # 2. Spitzer IRAC (`cbcd.fits` / `bcd.fits`)
    # ------------------------------------------------------------------
    if telescop == "SPITZER" or instrume == "IRAC":
        ch = h0.get("CHNLNUM")
        filt = f"IRAC_CH{int(ch)}" if ch is not None else "IRAC_UNKNOWN"
        aor = h0.get("AORKEY")
        expid = h0.get("EXPID")
        mjd = h0.get("MJD_OBS") or parse_iso_to_mjd(h0.get("DATE_OBS"))
        ft = h0.get("FRAMTIME") or h0.get("EXPTIME")
        rmode = f"IRAC_F{int(round(float(ft)))}s" if ft is not None else "IRAC"
        # Discover paired cbunc and bimsk sidecars
        unc_path = None
        msk_path = None
        for old_s, u_s, m_s in (
            ("_cbcd.fits", "_cbunc.fits", "_bimsk.fits"),
            ("_bcd.fits", "_bunc.fits", "_bdmsk.fits"),
        ):
            if path.endswith(old_s):
                cand_u = path[: -len(old_s)] + u_s
                cand_m = path[: -len(old_s)] + m_s
                if os.path.exists(cand_u):
                    unc_path = cand_u
                if os.path.exists(cand_m):
                    msk_path = cand_m
                break
        geom = _inspect_wcs_geometry(h0, ra0_deg, dec0_deg, overlap_margin_arcmin)
        n1, n2 = int(h0.get("NAXIS1") or 0), int(h0.get("NAXIS2") or 0)
        rec = {
            "rootname": Path(path).stem,
            "file": fname,
            "path": path,
            "unc_path": unc_path,
            "mask_path": msk_path,
            "telescope": "SPITZER",
            "instrument": "SPITZER_IRAC",
            "detector": f"CH{int(ch)}" if ch is not None else "UNKNOWN",
            "filter": filt,
            "obs_mode": "imaging",
            "data_kind": "gaussian_image",
            "product_role": "science",
            "sci_hdu": 0,
            "chip_extver": 1,
            "readout_mode": rmode,
            "ngroups": None,
            "two_read_cr_risk": False,
            "exptime_s": h0.get("EXPTIME"),
            "bunit": h0.get("BUNIT") or "MJy/sr",
            "mjd": float(mjd) if mjd is not None else None,
            "pa_v3": h0.get("PA"),
            "visit_key": f"AOR_{aor}" if aor is not None else Path(path).stem,
            "dither_group": (
                f"AOR_{aor}_e{expid}"
                if (aor is not None and expid is not None)
                else Path(path).stem
            ),
            "fluxconv": h0.get("FLUXCONV"),
            "gain": h0.get("GAIN"),
            "ronoise": h0.get("RONOISE"),
            "zody_est": h0.get("ZODY_EST"),
            "shape": [n2, n1],
            **geom,
        }
        if check_data:
            img = np.asarray(torchfits.read_tensor(path, 0))
            rec["finite_frac"] = float(np.isfinite(img).mean()) if img.size else 0.0
        return [rec]

    # ------------------------------------------------------------------
    # 3. GALEX FUV / NUV photon count maps (`*-cnt.fits.gz`)
    # ------------------------------------------------------------------
    if "-cnt.fits" in low or (
        h0.get("BAND") in (1, 2) and ("TILENAME" in h0 or "TILENUM" in h0)
    ):
        band_num = int(h0.get("BAND") or 0)
        filt = "FUV" if (band_num == 2 or "-fd-" in low) else "NUV"
        # GALEX EXPSTART is UNIX epoch seconds; cross-check OBS-DATE + TIME-OBS!
        mjd = parse_iso_to_mjd(h0.get("OBS-DATE"), h0.get("TIME-OBS"))
        if mjd is None and h0.get("EXPSTART") is not None:
            exp_s = float(h0["EXPSTART"])
            # UNIX seconds (> 1e8) -> MJD; else if already MJD (40000..80000) keep directly
            mjd = (exp_s / 86400.0 + 40587.0) if exp_s > 1e8 else exp_s
        tile = str(h0.get("TILENAME") or h0.get("TILE") or Path(path).stem)
        subvis = h0.get("SUBVIS")
        # Locate sibling -exp, -skybg, -flags
        prefix = path.split("-cnt.fits")[0]
        ext_gz = ".fits.gz" if path.endswith(".fits.gz") else ".fits"
        sidecars = {
            k: (prefix + f"-{k}{ext_gz}")
            for k in ("exp", "skybg", "flags", "rrhr")
            if os.path.exists(prefix + f"-{k}{ext_gz}")
        }
        geom = _inspect_wcs_geometry(h0, ra0_deg, dec0_deg, overlap_margin_arcmin)
        n1, n2 = int(h0.get("NAXIS1") or 0), int(h0.get("NAXIS2") or 0)
        rec = {
            "rootname": fname.replace(".fits.gz", "").replace(".fits", ""),
            "file": fname,
            "path": path,
            "sidecars": sidecars,
            "telescope": "GALEX",
            "instrument": "GALEX",
            "detector": filt,
            "filter": filt,
            "obs_mode": "imaging",
            "data_kind": "poisson_counts",
            "product_role": "science",
            "sci_hdu": 0,
            "chip_extver": 1,
            "readout_mode": f"GALEX_{filt}",
            "ngroups": None,
            "two_read_cr_risk": False,
            "exptime_s": h0.get("EXPTIME"),
            "bunit": "COUNTS",
            "mjd": float(mjd) if mjd is not None else None,
            "pa_v3": h0.get("AVASPROL"),
            "visit_key": f"{tile}_sv{subvis}" if subvis is not None else tile,
            "dither_group": f"{tile}_sv{subvis}" if subvis is not None else tile,
            "shape": [n2, n1],
            **geom,
        }
        if check_data:
            img = np.asarray(torchfits.read_tensor(path, 0))
            rec["finite_frac"] = float(np.isfinite(img).mean()) if img.size else 0.0
        return [rec]

    # ------------------------------------------------------------------
    # 4. JWST (NIRCam, MIRI, NIRISS)
    # ------------------------------------------------------------------
    if telescop == "JWST" or instrume in ("NIRCAM", "MIRI", "NIRISS"):
        sci_hdu = 1
        for i in range(1, n_hdus):
            if str(torchfits.read_extname(path, i) or "").strip().upper() == "SCI":
                sci_hdu = i
                break
        hs = read_header_upper(path, sci_hdu)
        filt, obs_mode, grism = _resolve_jwst_filter_and_mode(h0)
        rmode, n_reads, two_read = _jwst_readout_mode(h0)
        det = str(h0.get("DETECTOR") or "UNKNOWN").upper()
        visit_id = str(
            h0.get("VISIT_ID")
            or f"{h0.get('PROGRAM', '')}{h0.get('OBSERVTN', '')}{h0.get('VISIT', '')}"
        )
        patt = h0.get("PATT_NUM")
        dither = f"{visit_id}_p{patt}" if patt is not None else Path(path).stem
        mjd = hs.get("MJD-AVG") or hs.get("MJD-BEG") or h0.get("EXPSTART")
        geom = _inspect_wcs_geometry(hs, ra0_deg, dec0_deg, overlap_margin_arcmin)
        n1, n2 = int(hs.get("NAXIS1") or 0), int(hs.get("NAXIS2") or 0)
        root = fname
        for suf in ("_cal.fits", "_rate.fits", ".fits"):
            if root.endswith(suf):
                root = root[: -len(suf)]
                break
        rec = {
            "rootname": root,
            "file": fname,
            "path": path,
            "telescope": "JWST",
            "instrument": instrume or "JWST",
            "detector": det,
            "filter": filt,
            "grism": grism or None,
            "program": str(h0.get("PROGRAM") or ""),
            "exp_type": str(h0.get("EXP_TYPE") or ""),
            "obs_mode": obs_mode,
            "data_kind": "gaussian_image",
            "product_role": "science",
            "sci_hdu": sci_hdu,
            "chip_extver": 1,
            "readout_mode": rmode,
            "ngroups": n_reads,
            "two_read_cr_risk": bool(two_read),
            "exptime_s": h0.get("EFFEXPTM") or h0.get("EXPTIME"),
            "bunit": hs.get("BUNIT") or h0.get("BUNIT") or "MJy/sr",
            "pixar_sr": hs.get("PIXAR_SR"),
            "mjd": float(mjd) if mjd is not None else None,
            "pa_v3": hs.get("PA_V3")
            if hs.get("PA_V3") is not None
            else h0.get("PA_V3"),
            "visit_key": visit_id,
            "dither_group": dither,
            "shape": [n2, n1],
            **geom,
        }
        if check_data:
            arr = np.asarray(torchfits.read_tensor(path, sci_hdu))
            rec["finite_frac"] = float(np.isfinite(arr).mean()) if arr.size else 0.0
        return [rec]

    # ------------------------------------------------------------------
    # 5. HST (WFC3/IR, WFC3/UVIS, ACS/WFC, WFPC2) — multi-chip aware!
    # ------------------------------------------------------------------
    if telescop == "HST" or instrume in ("WFC3", "ACS", "WFPC2"):
        det = str(h0.get("DETECTOR") or "").upper()
        if instrume == "WFC3" and det == "IR":
            sub_inst = "WFC3_IR"
        elif instrume == "WFC3" and det == "UVIS":
            sub_inst = "WFC3_UVIS"
        elif instrume == "ACS":
            sub_inst = f"ACS_{det}" if det else "ACS"
        else:
            sub_inst = instrume or "HST"

        filetype = str(h0.get("FILETYPE") or "").upper()
        is_dq_only = (filetype == "SDQ") or low.endswith("_c1m.fits")
        filt = _resolve_hst_filter(h0, instrume)
        rmode, n_reads, two_read = _hst_readout_mode(h0, sub_inst)
        root_base = str(h0.get("ROOTNAME") or Path(path).stem).lower()
        prop_id = str(h0.get("PROPOSID") or h0.get("PROPOS_ID") or "")
        visit_key = f"{prop_id}_{root_base[:6]}" if prop_id else root_base[:6]
        dither = str(h0.get("ASN_ID") or root_base)
        exptime = float(h0.get("EXPTIME") or 0.0)
        mjd = h0.get("EXPSTART") or parse_iso_to_mjd(h0.get("DATE-OBS"))

        # Find all SCI extensions (multi-chip for ACS/WFC, WFC3/UVIS, WFPC2)
        sci_hdus: list[tuple[int, dict[str, Any]]] = []
        for i in range(1, n_hdus):
            ext = str(torchfits.read_extname(path, i) or "").strip().upper()
            if ext == "SCI":
                sci_hdus.append((i, read_header_upper(path, i)))
        multi_chip = len(sci_hdus) > 1

        records: list[dict[str, Any]] = []
        for hdu_i, hs in sci_hdus:
            extver = int(hs.get("EXTVER") or 1)
            # Match ERR / DQ with same EXTVER
            err_hdu = None
            dq_hdu = None
            for j in range(1, n_hdus):
                ej = str(torchfits.read_extname(path, j) or "").strip().upper()
                if ej in ("ERR", "DQ"):
                    hj = read_header_upper(path, j)
                    if int(hj.get("EXTVER") or 1) == extver:
                        if ej == "ERR":
                            err_hdu = j
                        else:
                            dq_hdu = j
            geom = _inspect_wcs_geometry(hs, ra0_deg, dec0_deg, overlap_margin_arcmin)
            bunit = str(hs.get("BUNIT") or h0.get("BUNIT") or "UNKNOWN").upper()
            photfnu = hs.get("PHOTFNU") or h0.get("PHOTFNU")
            photflam = hs.get("PHOTFLAM") or h0.get("PHOTFLAM")
            photplam = hs.get("PHOTPLAM") or h0.get("PHOTPLAM")
            n1, n2 = int(hs.get("NAXIS1") or 0), int(hs.get("NAXIS2") or 0)
            root_id = f"{root_base}_chip{extver}" if multi_chip else root_base
            rec = {
                "rootname": root_id,
                "file": fname,
                "path": path,
                "telescope": "HST",
                "instrument": sub_inst,
                "detector": f"{det or sub_inst}_CHIP{extver}"
                if multi_chip
                else (det or sub_inst),
                "filter": filt,
                "program": prop_id,
                "obs_mode": "dq_mask" if is_dq_only else "imaging",
                "data_kind": "gaussian_image",
                "product_role": "dq_mask_only" if is_dq_only else "science",
                "sci_hdu": hdu_i,
                "err_hdu": err_hdu,
                "dq_hdu": dq_hdu,
                "chip_extver": extver,
                "readout_mode": rmode,
                "ngroups": n_reads,
                "two_read_cr_risk": bool(two_read),
                "exptime_s": exptime,
                "bunit": bunit,
                "per_second_unit": ("/S" in bunit),
                "photfnu": photfnu,
                "photflam": photflam,
                "photplam": photplam,
                "mjd": float(mjd) if mjd is not None else None,
                "pa_v3": h0.get("PA_V3"),
                "visit_key": visit_key,
                "dither_group": dither,
                "shape": [n2, n1],
                **geom,
            }
            if check_data and not is_dq_only:
                arr = np.asarray(torchfits.read_tensor(path, hdu_i))
                rec["finite_frac"] = float(np.isfinite(arr).mean()) if arr.size else 0.0
            records.append(rec)
        return records

    # Unknown FITS fallback
    return [
        {
            "rootname": Path(path).stem,
            "file": fname,
            "path": path,
            "telescope": telescop or "UNKNOWN",
            "instrument": instrume or "UNKNOWN",
            "detector": str(h0.get("DETECTOR") or "UNKNOWN"),
            "filter": str(h0.get("FILTER") or "UNKNOWN"),
            "obs_mode": "unknown",
            "data_kind": "gaussian_image",
            "product_role": "unknown",
            "sci_hdu": 0,
            "chip_extver": 1,
            "readout_mode": "UNKNOWN",
            "ngroups": None,
            "two_read_cr_risk": False,
            "exptime_s": h0.get("EXPTIME"),
            "bunit": h0.get("BUNIT") or "UNKNOWN",
            "mjd": None,
            "pa_v3": None,
            "visit_key": Path(path).stem,
            "dither_group": Path(path).stem,
            "shape": [h0.get("NAXIS2"), h0.get("NAXIS1")],
            "wcs_ok": False,
            "overlaps_target": False,
        }
    ]


def discover_fits_files(roots: list[str]) -> list[str]:
    """Recursively discover FITS files under given root directories (skipping sidecars)."""
    found: list[str] = []
    for root in roots:
        if os.path.isfile(root):
            if not is_sidecar_fits(root):
                found.append(root)
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                low = fn.lower()
                if not (low.endswith(".fits") or low.endswith(".fits.gz")):
                    continue
                full = os.path.join(dirpath, fn)
                if not is_sidecar_fits(full):
                    found.append(full)
    return sorted(set(found))


def summarize_space_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize multi-space audit into strata, wavelength coverage, and explicit warnings."""
    groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = (
        collections.defaultdict(list)
    )
    for r in rows:
        key = (
            str(r.get("instrument", "?")),
            str(r.get("filter", "?")),
            str(r.get("obs_mode", "?")),
            str(r.get("data_kind", "?")),
            str(r.get("bunit", "?")),
        )
        groups[key].append(r)

    strata = []
    warnings: list[str] = []
    for (inst, filt, mode, dkind, bunit), items in sorted(groups.items()):
        n_sci = sum(1 for x in items if x.get("product_role") == "science")
        n_ov = sum(1 for x in items if x.get("overlaps_target"))
        n_wcs = sum(1 for x in items if x.get("wcs_ok"))
        visits = {str(x.get("visit_key")) for x in items if x.get("visit_key")}
        mjds = [float(x["mjd"]) for x in items if x.get("mjd") is not None]
        exps = [float(x["exptime_s"]) for x in items if x.get("exptime_s") is not None]
        scales = [
            float(x["pix_scale_arcsec"])
            for x in items
            if x.get("pix_scale_arcsec") is not None
        ]
        rmodes = sorted({str(x.get("readout_mode", "?")) for x in items})
        strata.append(
            {
                "instrument": inst,
                "filter": filt,
                "obs_mode": mode,
                "data_kind": dkind,
                "bunit": bunit,
                "n_records": len(items),
                "n_science": n_sci,
                "n_wcs_ok": n_wcs,
                "n_overlaps_target": n_ov,
                "n_visits": len(visits),
                "readout_modes": rmodes,
                "mjd_min": min(mjds) if mjds else None,
                "mjd_max": max(mjds) if mjds else None,
                "exptime_s_min": min(exps) if exps else None,
                "exptime_s_max": max(exps) if exps else None,
                "pix_scale_arcsec": float(np.median(scales)) if scales else None,
            }
        )
        if mode == "dq_mask":
            warnings.append(
                f"{inst}/{filt}: {len(items)} record(s) are DQ-mask-only (FILETYPE=SDQ / _c1m.fits); "
                "excluded from science splits (fetch _c0m.fits for WFPC2 science)."
            )
        if mode == "wfss":
            warnings.append(
                f"{inst}/{filt}: {len(items)} slitless WFSS dispersed frame(s); "
                "routed to dedicated wfss_splits (never mixed into direct imaging)."
            )
        if n_wcs < len(items):
            warnings.append(
                f"{inst}/{filt}: {len(items) - n_wcs}/{len(items)} record(s) failed torchsky.WCS validation."
            )
        if inst in ("ACS_WFC", "WFC3_UVIS") and bunit == "ELECTRONS":
            warnings.append(
                f"{inst}/{filt}: BUNIT='ELECTRONS' (integrated counts, NOT /s) — "
                "loader divides by EXPTIME before PHOTFLAM/PHOTFNU -> MJy/sr."
            )
        if len(rmodes) > 1:
            warnings.append(f"{inst}/{filt}: mixes readout modes {rmodes}.")

    return {
        "schema": "stage_s2_union_audit_v1",
        "n_records": len(rows),
        "n_science_overlapping": sum(
            1
            for r in rows
            if r.get("product_role") == "science"
            and r.get("wcs_ok")
            and r.get("overlaps_target")
        ),
        "strata": strata,
        "warnings": sorted(set(warnings)),
        "rows": rows,
    }


def format_space_audit_md(
    summary: dict[str, Any], title: str = "Stage S2 Multi-Space Header Audit"
) -> str:
    lines = [
        f"# {title}",
        "",
        f"Total records audited: **{summary['n_records']}** | "
        f"Science + valid WCS + overlapping target: **{summary['n_science_overlapping']}**",
        "",
        '| Instrument | Filter | Mode | Data Kind | BUNIT | Pix Scale ["] | Records (Overlap) | Visits | MJD Range |',
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for s in summary["strata"]:
        ps = (
            f"{s['pix_scale_arcsec']:.3f}" if s["pix_scale_arcsec"] is not None else "—"
        )
        mr = (
            f"{s['mjd_min']:.1f}–{s['mjd_max']:.1f}"
            if s["mjd_min"] is not None and s["mjd_max"] is not None
            else "—"
        )
        lines.append(
            f"| {s['instrument']} | {s['filter']} | {s['obs_mode']} | {s['data_kind']} | "
            f"{s['bunit']} | {ps} | {s['n_records']} ({s['n_overlaps_target']}) | "
            f"{s['n_visits']} | {mr} |"
        )
    if summary["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in summary["warnings"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Audit all 7 space telescope families for Stage S2 using public torchfits + torchsky.WCS."
    )
    ap.add_argument(
        "--roots",
        nargs="+",
        required=True,
        help="Directories or FITS files to scan recursively.",
    )
    ap.add_argument("--ra0", type=float, default=SMACS_RA0_DEG)
    ap.add_argument("--dec0", type=float, default=SMACS_DEC0_DEG)
    ap.add_argument("--margin-arcmin", type=float, default=2.5)
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    paths = discover_fits_files(a.roots)
    if not paths:
        raise SystemExit("No FITS files discovered under --roots.")

    rows: list[dict[str, Any]] = []
    for idx, p in enumerate(paths, start=1):
        try:
            rows.extend(
                audit_space_file(
                    p,
                    ra0_deg=a.ra0,
                    dec0_deg=a.dec0,
                    overlap_margin_arcmin=a.margin_arcmin,
                    check_data=a.check_data,
                )
            )
        except Exception as exc:
            rows.append(
                {
                    "rootname": Path(p).stem,
                    "file": os.path.basename(p),
                    "path": p,
                    "instrument": "ERROR",
                    "filter": "ERROR",
                    "obs_mode": "error",
                    "product_role": "error",
                    "wcs_ok": False,
                    "overlaps_target": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        if idx % 100 == 0 or idx == len(paths):
            print(
                f"[audit_headers_s2] {idx}/{len(paths)} files scanned ({len(rows)} records)",
                flush=True,
            )

    summary = summarize_space_audit(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
    md = format_space_audit_md(summary)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    print(md)


if __name__ == "__main__":
    main()
