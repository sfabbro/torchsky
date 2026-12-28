"""Unified Stage S2 Space-Telescope Exposure Loaders (public torchfits + torchsky.WCS ONLY).

Supports all 7 space telescope families on SMACS 0723 (or any multi-instrument sky field):
  1. JWST NIRCam (`_cal.fits`, SW/LW, MJy/sr, TAN-SIP, model-only variance)
  2. JWST MIRI (`_mirimage_cal.fits`, F770W/F1000W/F1500W/F1800W, MJy/sr)
  3. JWST NIRISS (`_nis_cal.fits`, direct imaging resolving optical filter from PUPIL)
  4. HST WFC3/IR (`_flt.fits`, ELECTRONS/S), WFC3/UVIS & ACS/WFC (`_flc.fits`, multi-chip
     SCI/ERR/DQ, BUNIT='ELECTRONS' -> divides by EXPTIME before PHOTFNU/PHOTFLAM -> MJy/sr)
  5. SPHEREx Level-2 LVF cutouts (`l2b-v25` IMAGE PSF cube & `l2b-v27` BINTABLE EPSF,
     exact FITS -TAB `WCS-WAVE` per-pixel wavelength/bandwidth maps, FLAGS fatal-bit mask
     preserving `MP_SOURCE` bit 21)
  6. Spitzer IRAC (`_cbcd.fits` + paired `_cbunc.fits` & `_bimsk.fits`, MJy/sr, PROCBITS mask)
  7. GALEX FUV/NUV (`-cnt.fits.gz` + multi-resolution `-exp` [960x960] / `-skybg` [3840x3840]
     / `-flags` [480x480], WCS-exact cutout -> exact `PoissonCountsSpec`)

Strictly forbids `astropy.io.fits` and `fitsio`. All masked pixels are sanitized (zeroed in `y`,
strictly positive in `var0`) so IEEE-754 `0.0 * NaN` can never poison FFTs or likelihoods.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_T1_DIR = _HERE.parent / "test1_f6"
_T2_DIR = _HERE.parent / "test2_solver"
_T7_DIR = _HERE.parent / "test7_multi_instrument"
for _p in (str(_HERE), str(_T1_DIR), str(_T2_DIR), str(_T7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import (  # noqa: E402
    SMACS_DEC0_DEG,
    SMACS_RA0_DEG,
    _resolve_hst_filter,
    _resolve_jwst_filter_and_mode,
    eval_spherex_wcs_wave,
    parse_iso_to_mjd,
    read_header_upper,
    spherex_fatal_bitmask,
    spherex_flag_bits,
)
from multi_instrument_ops import PoissonCountsSpec  # noqa: E402
from psf_models import (  # noqa: E402
    OpticalPSFBasis,
    enforce_subpixel_flux_conservation,
    make_gaussian_optical_psf,
)
from real_loader import _select_apriori_wcs_cards, load_official_psf_basis  # noqa: E402
from stage1_solver import ExposureSpec  # noqa: E402

ARCSEC_PER_RAD = 206264.80624709636
RAD_PER_ARCSEC = 1.0 / ARCSEC_PER_RAD
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))

# Nominal central wavelengths [um] for diffraction-scaled fallback PSFs
FILTER_LAMBDA_UM: dict[str, float] = {
    # JWST NIRCam
    "F070W": 0.704,
    "F090W": 0.901,
    "F115W": 1.154,
    "F140M": 1.404,
    "F150W": 1.501,
    "F162M": 1.626,
    "F182M": 1.845,
    "F200W": 1.990,
    "F210M": 2.093,
    "F250M": 2.503,
    "F277W": 2.786,
    "F300M": 2.996,
    "F335M": 3.365,
    "F356W": 3.563,
    "F410M": 4.092,
    "F430M": 4.280,
    "F444W": 4.421,
    "F460M": 4.624,
    "F480M": 4.834,
    # JWST MIRI
    "F560W": 5.6,
    "F770W": 7.7,
    "F1000W": 10.0,
    "F1130W": 11.3,
    "F1280W": 12.8,
    "F1500W": 15.0,
    "F1800W": 18.0,
    "F2100W": 21.0,
    "F2550W": 25.5,
    # HST ACS / WFC3-UVIS / WFC3-IR / WFPC2
    "F435W": 0.433,
    "F475W": 0.475,
    "F555W": 0.536,
    "F606W": 0.589,
    "F625W": 0.631,
    "F775W": 0.769,
    "F814W": 0.805,
    "F850LP": 0.903,
    "F105W": 1.055,
    "F110W": 1.153,
    "F125W": 1.249,
    "F140W": 1.392,
    "F153M": 1.532,
    "F160W": 1.537,
    # Spitzer IRAC
    "IRAC_CH1": 3.550,
    "IRAC_CH2": 4.493,
    # GALEX
    "FUV": 0.153,
    "NUV": 0.227,
}

# Official GALEX AB zeropoints (Morrissey et al. 2007): m_AB = -2.5 log10(cps) + ZP
GALEX_AB_ZP: dict[str, float] = {"FUV": 18.82, "NUV": 20.08}
GALEX_FWHM_ARCSEC: dict[str, float] = {"FUV": 4.2, "NUV": 5.3}
SPITZER_FWHM_ARCSEC: dict[str, float] = {"IRAC_CH1": 1.66, "IRAC_CH2": 1.72}


# ======================================================================================
# 1. Universal TorchskyTangentWCS (wraps public torchsky.wcs.WCS onto shared tangent plane)
# ======================================================================================
class TorchskyTangentWCS:
    """FITS WCS adapter wrapping public `torchsky.wcs.WCS` onto a shared tangent plane.

    Supports any FITS projection handled by `torchsky.WCS` (`TAN`, `TAN-SIP`, `TPV`, `ZPN`, ...)
    plus optional integer sub-window `(x_offset, y_offset)` for exact cutout cropping without
    modifying WCS header cards.
    """

    def __init__(
        self,
        header: dict[str, Any],
        ra0_deg: float,
        dec0_deg: float,
        *,
        extra_shift_sky: tuple[float, float] = (0.0, 0.0),
        x_offset: float = 0.0,
        y_offset: float = 0.0,
        shape_hw: tuple[int, int] | None = None,
    ) -> None:
        from torchsky.wcs import WCS

        h = {str(k).upper(): v for k, v in header.items()}
        self._wcs = WCS(h)
        if shape_hw is not None:
            self.H, self.W = int(shape_hw[0]), int(shape_hw[1])
        else:
            self.H = int(float(h.get("NAXIS2", 0)))
            self.W = int(float(h.get("NAXIS1", 0)))
        self.x_offset = float(x_offset)
        self.y_offset = float(y_offset)
        self.ra0_deg = float(ra0_deg)
        self.dec0_deg = float(dec0_deg)
        self.ra0_rad = math.radians(self.ra0_deg)
        self.dec0_rad = math.radians(self.dec0_deg)
        self.extra_shift_sky = (float(extra_shift_sky[0]), float(extra_shift_sky[1]))

        # Compute local pixel scale [arcsec/px] at cutout center via torchsky.WCS
        cx = 0.5 * max(self.W - 1, 0) + self.x_offset
        cy = 0.5 * max(self.H - 1, 0) + self.y_offset
        ra, dec = self._wcs.pixel_to_world(
            torch.tensor([cx, cx + 1.0, cx], dtype=torch.float64),
            torch.tensor([cy, cy, cy + 1.0], dtype=torch.float64),
        )
        xi, eta = self._world_to_gnomonic_rad(
            np.deg2rad(ra.numpy()), np.deg2rad(dec.numpy()), self.ra0_rad, self.dec0_rad
        )
        dx1, dy1 = (xi[1] - xi[0]) * ARCSEC_PER_RAD, (eta[1] - eta[0]) * ARCSEC_PER_RAD
        dx2, dy2 = (xi[2] - xi[0]) * ARCSEC_PER_RAD, (eta[2] - eta[0]) * ARCSEC_PER_RAD
        area_a2 = abs(dx1 * dy2 - dy1 * dx2)
        self.pix_scale_arcsec = float(math.sqrt(max(area_a2, 1e-12)))
        self.pix_area_sr = float(area_a2 * (RAD_PER_ARCSEC * RAD_PER_ARCSEC))

    @staticmethod
    def _world_to_gnomonic_rad(
        ra: np.ndarray, dec: np.ndarray, ra_c: float, dec_c: float
    ) -> tuple[np.ndarray, np.ndarray]:
        sd, cd = np.sin(dec), np.cos(dec)
        sd0, cd0 = math.sin(dec_c), math.cos(dec_c)
        dra = ra - ra_c
        cdra, sdra = np.cos(dra), np.sin(dra)
        denom = np.maximum(sd0 * sd + cd0 * cd * cdra, 1e-12)
        xi = (cd * sdra) / denom
        eta = (cd0 * sd - sd0 * cd * cdra) / denom
        return xi, eta

    @staticmethod
    def _gnomonic_rad_to_world(
        xi: np.ndarray, eta: np.ndarray, ra_c: float, dec_c: float
    ) -> tuple[np.ndarray, np.ndarray]:
        rho = np.hypot(xi, eta)
        c = np.arctan(rho)
        sc, cc = np.sin(c), np.cos(c)
        sd0, cd0 = math.sin(dec_c), math.cos(dec_c)
        sinc_rho = np.where(rho > 1e-12, sc / np.where(rho > 1e-12, rho, 1.0), 1.0)
        dec = np.arcsin(np.clip(cc * sd0 + eta * sinc_rho * cd0, -1.0, 1.0))
        ra = ra_c + np.arctan2(xi * sinc_rho, cc * cd0 - eta * sinc_rho * sd0)
        return ra, dec

    def pixel_to_world_deg(self, p_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(p_xy, dtype=np.float64)
        x = torch.as_tensor(p[:, 0] + self.x_offset, dtype=torch.float64)
        y = torch.as_tensor(p[:, 1] + self.y_offset, dtype=torch.float64)
        ra, dec = self._wcs.pixel_to_world(x, y)
        return ra.numpy() % 360.0, dec.numpy()

    def world_deg_to_pixel(self, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        ra = torch.as_tensor(np.asarray(ra_deg, dtype=np.float64), dtype=torch.float64)
        dec = torch.as_tensor(
            np.asarray(dec_deg, dtype=np.float64), dtype=torch.float64
        )
        x, y = self._wcs.world_to_pixel(ra, dec)
        return np.stack([x.numpy() - self.x_offset, y.numpy() - self.y_offset], axis=-1)

    def pixel_to_sky(self, p_xy: np.ndarray) -> np.ndarray:
        ra_d, dec_d = self.pixel_to_world_deg(p_xy)
        xi, eta = self._world_to_gnomonic_rad(
            np.deg2rad(ra_d), np.deg2rad(dec_d), self.ra0_rad, self.dec0_rad
        )
        return np.stack(
            [
                xi * ARCSEC_PER_RAD - self.extra_shift_sky[0],
                eta * ARCSEC_PER_RAD - self.extra_shift_sky[1],
            ],
            axis=-1,
        )

    def sky_to_pixel(self, r_arcsec: np.ndarray) -> np.ndarray:
        r = np.asarray(r_arcsec, dtype=np.float64)
        xi = (r[:, 0] + self.extra_shift_sky[0]) * RAD_PER_ARCSEC
        eta = (r[:, 1] + self.extra_shift_sky[1]) * RAD_PER_ARCSEC
        ra, dec = self._gnomonic_rad_to_world(xi, eta, self.ra0_rad, self.dec0_rad)
        return self.world_deg_to_pixel(np.rad2deg(ra), np.rad2deg(dec))

    def sky_to_pixel_and_jacobian(
        self, r_arcsec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r = np.asarray(r_arcsec, dtype=np.float64)
        p = self.sky_to_pixel(r)
        eps = 1e-3  # arcsec
        J = np.empty((r.shape[0], 2, 2), dtype=np.float64)
        for j in range(2):
            rp = r.copy()
            rm = r.copy()
            rp[:, j] += eps
            rm[:, j] -= eps
            J[:, :, j] = (self.sky_to_pixel(rp) - self.sky_to_pixel(rm)) / (2.0 * eps)
        return p, J


# ======================================================================================
# 2. Instrument-Specific PSF & Variance Helpers
# ======================================================================================
def _diffraction_psf_basis(
    name: str,
    *,
    fwhm_arcsec: float,
    pix_scale_arcsec: float,
    oversample: int = 4,
    half_native: int = 12,
) -> OpticalPSFBasis:
    sigma_pix = max((fwhm_arcsec / max(pix_scale_arcsec, 1e-4)) * FWHM_TO_SIGMA, 0.35)
    hn = max(half_native, int(math.ceil(4.5 * sigma_pix)))
    basis = make_gaussian_optical_psf(
        sigma_pix=sigma_pix, oversample=oversample, half_native=hn, with_modes=False
    )
    basis.name = name
    return basis


def _estimate_model_only_variance(
    y: np.ndarray,
    err: np.ndarray,
    mask: np.ndarray,
    *,
    var_rnoise_raw: np.ndarray | None = None,
    var_poisson_raw: np.ndarray | None = None,
    fallback_gain_inv: float = 0.0,
) -> tuple[np.ndarray, float, float, float]:
    """Estimate the model-only variance law: `var0`, scalar `gain_inv`, and the anchor of `var0`.

    Returns `(var0, gain_inv, var0_level, var0_photon)`: `var0` is the variance at the sky level
    `var0_level`, and `var0_photon` the part of it that is that level's photon noise (0 when it
    cannot be separated). See `stage1_solver.model_variance`. Never a per-pixel variance read
    from the data.
    """
    bg_med = float(np.median(y[mask])) if np.any(mask) else 0.0
    e2 = err * err
    med_e2 = float(np.median(e2[mask])) if np.any(mask) else 1.0
    med_e2 = max(med_e2, 1e-18)
    med_sig = math.sqrt(med_e2)

    if var_rnoise_raw is not None and var_poisson_raw is not None:
        ok_v = (
            mask
            & np.isfinite(var_rnoise_raw)
            & (var_rnoise_raw > 0.0)
            & np.isfinite(var_poisson_raw)
            & (var_poisson_raw >= 0.0)
        )
        if np.any(ok_v):
            sky = ok_v & (y < bg_med + 3.0 * med_sig)
            vp_sky = float(np.median(var_poisson_raw[sky])) if np.any(sky) else 0.0
            level = float(np.median(y[sky])) if np.any(sky) else 0.0
            var0 = np.where(
                np.isfinite(var_rnoise_raw) & (var_rnoise_raw > 0.0),
                var_rnoise_raw + vp_sky,
                med_e2,
            )
            bright = ok_v & (y > bg_med + 10.0 * med_sig) & (var_poisson_raw > vp_sky)
            gain_inv = float(fallback_gain_inv)
            if int(np.sum(bright)) >= 20:
                gain_inv = max(
                    float(
                        np.median(
                            (var_poisson_raw[bright] - vp_sky)
                            / np.maximum(y[bright] - bg_med, 1e-6)
                        )
                    ),
                    0.0,
                )
            return var0, gain_inv, level, (vp_sky if np.any(sky) else 0.0)

    sky = mask & (y < bg_med + 3.0 * med_sig)
    sky_e2 = float(np.median(e2[sky])) if np.any(sky) else med_e2
    level = float(np.median(y[sky])) if np.any(sky) else bg_med
    sky_e2 = max(sky_e2, 1e-18)
    var0 = np.full_like(y, sky_e2, dtype=np.float64)
    gain_inv = float(fallback_gain_inv)
    bright = mask & (y > bg_med + 10.0 * math.sqrt(sky_e2)) & (e2 > sky_e2)
    if gain_inv <= 0.0 and int(np.sum(bright)) >= 20:
        gain_inv = max(
            float(
                np.median((e2[bright] - sky_e2) / np.maximum(y[bright] - bg_med, 1e-6))
            ),
            0.0,
        )
    return var0, gain_inv, level, 0.0


def _sanitize_spec_arrays(
    y: np.ndarray, var0: np.ndarray, mask: np.ndarray, store_dtype: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ok = (
        np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(var0) & (var0 > 0.0)
    )
    dt = np.float32 if store_dtype == "float32" else np.float64
    y_clean = np.where(ok, y, 0.0).astype(dt, copy=False)
    v_clean = np.where(ok, var0, 1.0).astype(dt, copy=False)
    return y_clean, v_clean, ok


# ======================================================================================
# 3. Instrument Loaders
# ======================================================================================
def load_jwst_exposure(
    path: str,
    *,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    psflib_dir: str | None = None,
    band_idx: int = 0,
    unit_key: str = "",
    model_err_frac: float = 0.01,
    crop_half_native: int = 28,
    store_dtype: str = "float64",
) -> ExposureSpec:
    """Load JWST NIRCam, MIRI, or NIRISS direct imaging `_cal.fits` via public torchfits."""
    import torchfits

    h0 = read_header_upper(path, 0)
    h1 = read_header_upper(path, "SCI")
    inst = str(h0.get("INSTRUME") or "JWST").upper()
    det = str(h0.get("DETECTOR") or "UNKNOWN").upper()
    filt, obs_mode, _ = _resolve_jwst_filter_and_mode(h0)
    if obs_mode == "wfss":
        raise ValueError(
            f"{os.path.basename(path)} is a dispersed WFSS frame ({filt}); "
            "use a 2D grism dispersion operator, not direct-imaging load_jwst_exposure."
        )

    y = np.asarray(torchfits.read_tensor(path, "SCI"), dtype=np.float64)
    err = np.asarray(torchfits.read_tensor(path, "ERR"), dtype=np.float64)
    dq = np.asarray(torchfits.read_tensor(path, "DQ"), dtype=np.int64)
    # JWST DQ bit 0 (1) = DO_NOT_USE, bit 1 (2) = SATURATED
    mask = np.isfinite(y) & np.isfinite(err) & (err > 0.0) & ((dq & (1 | 2)) == 0)

    vr, vp = None, None
    try:
        vr = np.asarray(torchfits.read_tensor(path, "VAR_RNOISE"), dtype=np.float64)
        vp = np.asarray(torchfits.read_tensor(path, "VAR_POISSON"), dtype=np.float64)
    except Exception:
        vr, vp = None, None

    var0, gain_inv, var0_level, var0_photon = _estimate_model_only_variance(
        y, err, mask, var_rnoise_raw=vr, var_poisson_raw=vp
    )
    wcs = TorchskyTangentWCS(h1, ra0_deg=ra0_deg, dec0_deg=dec0_deg, shape_hw=y.shape)

    basis: OpticalPSFBasis | None = None
    if psflib_dir and inst == "NIRCAM":
        try:
            basis = load_official_psf_basis(
                psflib_dir, inst, det, filt, crop_half_native=crop_half_native
            )
        except Exception:
            basis = None
    if basis is None:
        lam_um = FILTER_LAMBDA_UM.get(filt, 2.0)
        # JWST D = 6.5 m diffraction FWHM = 1.028 * lam / D [rad]
        fwhm_arcsec = max(1.028 * (lam_um * 1e-6 / 6.5) * ARCSEC_PER_RAD, 0.04)
        basis = _diffraction_psf_basis(
            f"jwst_{inst.lower()}_{filt.lower()}",
            fwhm_arcsec=fwhm_arcsec,
            pix_scale_arcsec=wcs.pix_scale_arcsec,
            oversample=4,
            half_native=min(crop_half_native, 16),
        )

    mjd = float(h1.get("MJD-AVG") or h1.get("MJD-BEG") or h0.get("EXPSTART") or 59760.0)
    epoch_yr = (mjd - 51544.5) / 365.25
    ng = h0.get("NGROUPS")
    is_2read = ng is not None and int(ng) <= 2
    rmode = f"{h0.get('READPATT', '?')}/g{int(ng)}" if ng is not None else "UNKNOWN"
    y_c, v_c, ok = _sanitize_spec_arrays(y, var0, mask, store_dtype)
    return ExposureSpec(
        name=os.path.basename(path),
        y=y_c,
        mask=ok,
        var0=v_c,
        basis=basis,
        wcs=wcs,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        gain_inv=gain_inv,
        model_err_frac=model_err_frac,
        var0_level=var0_level,
        var0_photon=var0_photon,
        rare_event_tail=is_2read,
        pi_tail=2e-3 if is_2read else 5e-4,
        kappa_tail=25.0,
        readout_mode=rmode,
        unit_key=unit_key or str(h0.get("VISIT_ID") or os.path.basename(path)),
        kernel_group=f"{inst}|{det}|{filt}",
        surface_brightness=True,
    )


def load_hst_exposure(
    path: str,
    *,
    chip_extver: int = 1,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    psflib_dir: str | None = None,
    band_idx: int = 0,
    unit_key: str = "",
    model_err_frac: float = 0.01,
    use_apriori_wcs: bool = False,
    crop_half_native: int = 24,
    store_dtype: str = "float64",
) -> ExposureSpec:
    """Load one science chip of HST WFC3/IR `_flt`, WFC3/UVIS `_flc`, or ACS/WFC `_flc`."""
    import torchfits

    h0 = read_header_upper(path, 0)
    if str(h0.get("FILETYPE") or "").upper() == "SDQ" or path.lower().endswith(
        "_c1m.fits"
    ):
        raise ValueError(
            f"{os.path.basename(path)} is a WFPC2 SDQ data-quality mask (_c1m.fits), not science data."
        )

    inst_raw = str(h0.get("INSTRUME") or "HST").upper()
    det_raw = str(h0.get("DETECTOR") or "").upper()
    if inst_raw == "WFC3" and det_raw == "IR":
        sub_inst = "WFC3_IR"
    elif inst_raw == "WFC3" and det_raw == "UVIS":
        sub_inst = "WFC3_UVIS"
    elif inst_raw == "ACS":
        sub_inst = f"ACS_{det_raw}" if det_raw else "ACS"
    else:
        sub_inst = inst_raw
    filt = _resolve_hst_filter(h0, inst_raw)

    # Locate exact SCI / ERR / DQ HDUs matching `chip_extver`
    n_hdus = int(torchfits.read_num_hdus(path))
    sci_i = err_i = dq_i = None
    for i in range(1, n_hdus):
        ext = str(torchfits.read_extname(path, i) or "").strip().upper()
        if ext in ("SCI", "ERR", "DQ"):
            hi = read_header_upper(path, i)
            if int(hi.get("EXTVER") or 1) == int(chip_extver):
                if ext == "SCI":
                    sci_i = i
                elif ext == "ERR":
                    err_i = i
                elif ext == "DQ":
                    dq_i = i
    if sci_i is None:
        raise ValueError(f"No SCI extension with EXTVER={chip_extver} in {path}")

    hs = read_header_upper(path, sci_i)
    wcs_hdr = _select_apriori_wcs_cards(hs) if use_apriori_wcs else hs
    y = np.asarray(torchfits.read_tensor(path, sci_i), dtype=np.float64)
    err = (
        np.asarray(torchfits.read_tensor(path, err_i), dtype=np.float64)
        if err_i is not None
        else np.full_like(y, max(float(np.nanstd(y)), 1.0))
    )
    dq = (
        np.asarray(torchfits.read_tensor(path, dq_i), dtype=np.int64)
        if dq_i is not None
        else np.zeros_like(y, dtype=np.int64)
    )

    wcs = TorchskyTangentWCS(
        wcs_hdr, ra0_deg=ra0_deg, dec0_deg=dec0_deg, shape_hw=y.shape
    )

    # Exact unit conversion -> MJy/sr!
    # CRITICAL: WFC3/IR _flt has BUNIT='ELECTRONS/S' (rate), whereas ACS/WFC & WFC3/UVIS _flc
    # have BUNIT='ELECTRONS' (integrated counts -> MUST divide by EXPTIME!).
    bunit = str(hs.get("BUNIT") or h0.get("BUNIT") or "ELECTRONS/S").upper()
    exptime = float(h0.get("EXPTIME") or hs.get("EXPTIME") or 1.0)
    rate_div = 1.0 if ("/S" in bunit) else max(exptime, 1e-6)

    photfnu = float(hs.get("PHOTFNU") or h0.get("PHOTFNU") or 0.0)
    if photfnu <= 0.0:
        chip_key = f"PHTFLAM{chip_extver}"
        photflam = float(
            hs.get("PHOTFLAM")
            or h0.get("PHOTFLAM")
            or hs.get(chip_key)
            or h0.get(chip_key)
            or hs.get("PHTFLAM1")
            or h0.get("PHTFLAM1")
            or 0.0
        )
        photplam = float(
            hs.get("PHOTPLAM")
            or h0.get("PHOTPLAM")
            or (FILTER_LAMBDA_UM.get(filt, 0.8) * 1e4)
        )
        # f_nu [Jy] = f_lam [erg/s/cm2/A] * lam[A]^2 / (c[A/s] * 1e-23) = ... / 2.99792458e-5
        photfnu = photflam * (photplam * photplam) / 2.99792458e-5
    if photfnu <= 0.0:
        raise ValueError(f"Missing PHOTFNU/PHOTFLAM calibration in {path}[{sci_i}]")

    scale_to_mjysr = (photfnu * 1e-6) / (max(wcs.pix_area_sr, 1e-30) * rate_div)
    y = y * scale_to_mjysr
    err = err * scale_to_mjysr

    # Standard HST bad-pixel DQ bits (bad detector, hot, unstable, saturated, CR, tear)
    bad_bits = 4 | 16 | 32 | 64 | 256 | 512 | 2048 | 4096
    mask = np.isfinite(y) & np.isfinite(err) & (err > 0.0) & ((dq & bad_bits) == 0)
    var0, gain_inv, var0_level, var0_photon = _estimate_model_only_variance(
        y, err, mask
    )

    basis: OpticalPSFBasis | None = None
    if psflib_dir and sub_inst == "WFC3_IR":
        try:
            basis = load_official_psf_basis(
                psflib_dir, sub_inst, det_raw, filt, crop_half_native=crop_half_native
            )
        except Exception:
            basis = None
    if basis is None:
        lam_um = FILTER_LAMBDA_UM.get(filt, 0.8)
        # HST D = 2.4 m diffraction FWHM = 1.028 * lam / D [rad]
        fwhm_arcsec = max(1.028 * (lam_um * 1e-6 / 2.4) * ARCSEC_PER_RAD, 0.065)
        basis = _diffraction_psf_basis(
            f"hst_{sub_inst.lower()}_{filt.lower()}",
            fwhm_arcsec=fwhm_arcsec,
            pix_scale_arcsec=wcs.pix_scale_arcsec,
            oversample=4,
            half_native=min(crop_half_native, 14),
        )

    mjd = float(h0.get("EXPSTART") or parse_iso_to_mjd(h0.get("DATE-OBS")) or 58000.0)
    epoch_yr = (mjd - 51544.5) / 365.25
    y_c, v_c, ok = _sanitize_spec_arrays(y, var0, mask, store_dtype)
    name = (
        f"{os.path.basename(path)}[SCI,{chip_extver}]"
        if sub_inst in ("ACS_WFC", "WFC3_UVIS", "WFPC2")
        else os.path.basename(path)
    )
    return ExposureSpec(
        name=name,
        y=y_c,
        mask=ok,
        var0=v_c,
        basis=basis,
        wcs=wcs,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        gain_inv=gain_inv,
        model_err_frac=model_err_frac,
        var0_level=var0_level,
        var0_photon=var0_photon,
        rare_event_tail=(sub_inst in ("ACS_WFC", "WFC3_UVIS")),
        pi_tail=1e-3,
        kappa_tail=25.0,
        readout_mode=str(h0.get("SAMP_SEQ") or sub_inst),
        unit_key=unit_key or str(h0.get("ROOTNAME") or os.path.basename(path))[:6],
        kernel_group=f"{sub_inst}|CHIP{chip_extver}|{filt}",
        surface_brightness=True,
    )


@dataclass
class SpherexExposureBundle:
    """Loaded SPHEREx Level-2 LVF cutout with per-pixel wavelength/bandwidth & zodi maps."""

    exposure: ExposureSpec
    detector: int
    lam_map_um: np.ndarray  # (H, W) float64 per-pixel central wavelength [um]
    bw_map_um: np.ndarray  # (H, W) float64 per-pixel bandpass FWHM [um]
    zodi_map_mjysr: np.ndarray  # (H, W) float64 model zodiacal light [MJy/sr]
    psf_format: str  # 'image_cube_121' (QR2 v25) or 'bintable_epsf_441' (QR3 v27)
    fatal_bitmask: int


def _load_spherex_bundled_psf(
    path: str, h1: dict[str, Any], H: int, W: int
) -> tuple[OpticalPSFBasis, str]:
    """Read official oversampled SPHEREx ePSF directly from HDU 'PSF' (QR2) or 'EPSF' (QR3)."""
    import torchfits

    # Compute cutout center in full-detector active pixel coordinates via alternate WCS 'A'
    cx_f = 0.5 * (W - 1) + 1.0
    cy_f = 0.5 * (H - 1) + 1.0
    x_det = float(h1.get("CRVAL1A", 0.0)) + float(h1.get("CDELT1A", 1.0)) * (
        cx_f - float(h1.get("CRPIX1A", 0.0))
    )
    y_det = float(h1.get("CRVAL2A", 0.0)) + float(h1.get("CDELT2A", 1.0)) * (
        cy_f - float(h1.get("CRPIX2A", 0.0))
    )

    n_hdus = int(torchfits.read_num_hdus(path))
    for i in range(1, n_hdus):
        ext = str(torchfits.read_extname(path, i) or "").strip().upper()
        if ext == "PSF":
            # QR2 l2b-v25: 3D IMAGE cube (121, 101, 101), OVERSAMP=10, XCTR_k/YCTR_k
            hp = read_header_upper(path, i)
            cube = np.asarray(torchfits.read_tensor(path, i), dtype=np.float64)
            osamp = int(hp.get("OVERSAMP") or 10)
            n_zones = cube.shape[0]
            best_k = n_zones // 2
            best_d2 = float("inf")
            for k in range(1, n_zones + 1):
                xk = hp.get(f"XCTR_{k}")
                yk = hp.get(f"YCTR_{k}")
                if xk is not None and yk is not None:
                    d2 = (float(xk) - x_det) ** 2 + (float(yk) - y_det) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_k = k - 1
            raw_k = cube[best_k]
            k0 = enforce_subpixel_flux_conservation(raw_k, osamp, 1.0)
            return (
                OpticalPSFBasis(
                    modes=k0[None, :, :],
                    oversample=osamp,
                    pixel_integrated=True,
                    cutoff_cyc_per_pix=None,
                    name=f"spherex_det{h1.get('DETECTOR', '?')}_z{best_k + 1}_O{osamp}",
                ),
                "image_cube_121",
            )
        if ext == "EPSF":
            # QR3 l2b-v27: BINTABLE 441 rows, OVSMPX=5, XCENTER/YCENTER, EPSF (441, 1089)
            hp = read_header_upper(path, i)
            tbl = torchfits.read(path, hdu=i)
            if isinstance(tbl, tuple):
                tbl = tbl[0]
            osamp = int(hp.get("OVSMPX") or 5)
            xc = np.asarray(tbl["XCENTER"], dtype=np.float64).reshape(-1)
            yc = np.asarray(tbl["YCENTER"], dtype=np.float64).reshape(-1)
            best_idx = int(np.argmin((xc - x_det) ** 2 + (yc - y_det) ** 2))
            epsf_row = np.asarray(tbl["EPSF"][best_idx], dtype=np.float64)
            side = int(round(math.sqrt(epsf_row.size)))
            raw_k = epsf_row.reshape(side, side)
            k0 = enforce_subpixel_flux_conservation(raw_k, osamp, 1.0)
            return (
                OpticalPSFBasis(
                    modes=k0[None, :, :],
                    oversample=osamp,
                    pixel_integrated=True,
                    cutoff_cyc_per_pix=None,
                    name=f"spherex_det{h1.get('DETECTOR', '?')}_epsf{best_idx}_O{osamp}",
                ),
                "bintable_epsf_441",
            )

    # Fallback Gaussian if PSF extension absent
    basis = _diffraction_psf_basis(
        f"spherex_det{h1.get('DETECTOR', '?')}_fallback",
        fwhm_arcsec=6.2,
        pix_scale_arcsec=6.15,
        oversample=5,
        half_native=6,
    )
    return basis, "fallback_gaussian"


SPHEREX_MAX_NOISE = 4.0  # times the blank sky's variance
SPHEREX_BELOW_SKY = 10.0  # standard deviations


def spherex_broken_pixels(
    y: np.ndarray, var: np.ndarray, sky: float, sky_var: float, gain_inv: float
) -> np.ndarray:
    """Pixels no flag marks but the file's own VARIANCE gives away; the flat sky variance the fits use would
    take their values at face value (one dead pixel at -11,000 sky sigma held half a run's held-out chi2).

    * Noisier than SPHEREX_MAX_NOISE times what the sky and the photons of the light on them explain,
      sky_var + gain_inv (y - sky). Such a pixel weighs at most 1 / SPHEREX_MAX_NOISE of a normal one, so
      dropping the ~0.5% of them costs under 0.15% of the information.
    * More than SPHEREX_BELOW_SKY of their own standard deviations below the sky: no source is negative.

    Without a measured gain (`gain_inv` 0) the first test leaves pixels above 10 sky sigma alone."""
    light = np.maximum(y - sky, 0.0)
    noisy = var > SPHEREX_MAX_NOISE * (sky_var + gain_inv * light)
    if gain_inv <= 0.0:
        noisy &= light <= 10.0 * math.sqrt(sky_var)
    return noisy | (y - sky < -SPHEREX_BELOW_SKY * np.sqrt(var))


def load_spherex_exposure(
    path: str,
    *,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    subtract_zodi: bool = True,
    band_idx: int = 0,
    unit_key: str = "",
    model_err_frac: float = 0.015,
    store_dtype: str = "float64",
    window: tuple[int, int, int, int] | None = None,
) -> SpherexExposureBundle:
    """Load one SPHEREx Level-2 LVF cutout with bundled ePSF and per-pixel `WCS-WAVE` maps.

    `window = (x0, y0, nx, ny)` (0-based origin, size in pixels) loads that window of the file as if it
    were an IRSA cutout of the same pixels: the sky statistics are the window's, the celestial and
    wavelength WCS map window pixel (i, j) to file pixel (i + x0, j + y0), and the ePSF zone is the one
    nearest the window centre on the detector. A window must lie inside the file."""
    import torchfits

    h1 = read_header_upper(path, 1)
    h2 = read_header_upper(path, 2)
    det_num = int(h1.get("DETECTOR") or 0)
    fatal_mask = spherex_fatal_bitmask(h2)

    img = np.asarray(torchfits.read_tensor(path, 1), dtype=np.float64)
    flg = np.asarray(torchfits.read_tensor(path, 2), dtype=np.int64)
    var = np.asarray(torchfits.read_tensor(path, 3), dtype=np.float64)
    zodi = np.asarray(torchfits.read_tensor(path, 4), dtype=np.float64)
    x0 = y0 = 0
    h1_psf = h1
    if window is not None:
        x0, y0, nx, ny = (int(v) for v in window)
        Hf, Wf = img.shape
        if not (
            0 <= x0
            and 0 <= y0
            and nx > 0
            and ny > 0
            and x0 + nx <= Wf
            and y0 + ny <= Hf
        ):
            raise ValueError(f"window {window} outside the {Wf}x{Hf} image of {path}")
        sl = (slice(y0, y0 + ny), slice(x0, x0 + nx))
        img, flg, var, zodi = img[sl], flg[sl], var[sl], zodi[sl]
        # detector coordinates of the window centre for the ePSF zone: shift the alternate WCS 'A'
        h1_psf = dict(h1)
        h1_psf["CRPIX1A"] = float(h1.get("CRPIX1A", 0.0)) - x0
        h1_psf["CRPIX2A"] = float(h1.get("CRPIX2A", 0.0)) - y0

    y = (img - np.where(np.isfinite(zodi), zodi, 0.0)) if subtract_zodi else img
    # Fatal bits only: SOURCE (bit 21) marks good pixels
    mask = np.isfinite(y) & np.isfinite(var) & (var > 0.0) & ((flg & fatal_mask) == 0)

    # Model-only flat sky+readout var0 from blank-sky (~MP_SOURCE) pixels; scalar gain_inv from sources
    src_bit = 1 << spherex_flag_bits(h2).get("SOURCE", 21)
    blank = mask & ((flg & src_bit) == 0)
    sky_var = (
        float(np.median(var[blank])) if np.any(blank) else float(np.median(var[mask]))
    )
    sky_var = max(sky_var, 1e-18)
    var0 = np.full_like(y, sky_var, dtype=np.float64)
    bg_med = float(np.median(y[blank])) if np.any(blank) else float(np.median(y[mask]))
    # sky_var is the variance at the level bg_med; its photon part is not separated
    var0_level, var0_photon = bg_med, 0.0
    bright = mask & (y > bg_med + 10.0 * math.sqrt(sky_var)) & (var > sky_var)
    gain_inv = 0.0
    if int(np.sum(bright)) >= 15:
        gain_inv = max(
            float(
                np.median(
                    (var[bright] - sky_var) / np.maximum(y[bright] - bg_med, 1e-6)
                )
            ),
            0.0,
        )
    mask &= ~spherex_broken_pixels(y, var, bg_med, sky_var, gain_inv)

    H, W = y.shape
    wcs = TorchskyTangentWCS(
        h1,
        ra0_deg=ra0_deg,
        dec0_deg=dec0_deg,
        shape_hw=(H, W),
        x_offset=float(x0),
        y_offset=float(y0),
    )
    basis, psf_fmt = _load_spherex_bundled_psf(path, h1_psf, H, W)

    # Evaluate exact per-pixel (lam_um, bw_um) from WCS-WAVE table
    n_hdus = int(torchfits.read_num_hdus(path))
    wave_hdu = None
    for i in range(1, n_hdus):
        if str(torchfits.read_extname(path, i) or "").strip().upper() == "WCS-WAVE":
            wave_hdu = i
            break
    if wave_hdu is None:
        raise ValueError(f"Missing WCS-WAVE table in SPHEREx file {path}")
    wt = torchfits.read(path, hdu=wave_hdu)
    if isinstance(wt, tuple):
        wt = wt[0]
    yy, xx = np.mgrid[0:H, 0:W]
    lam_map, bw_map = eval_spherex_wcs_wave(h1, wt, xx + x0, yy + y0)

    mjd = float(h1.get("MJD-AVG") or h1.get("MJD-OBS") or 61200.0)
    epoch_yr = (mjd - 51544.5) / 365.25
    obsid = str(h1.get("OBSID") or Path(path).stem)
    y_c, v_c, ok = _sanitize_spec_arrays(y, var0, mask, store_dtype)
    exp = ExposureSpec(
        name=os.path.basename(path) + (f"@{x0},{y0}" if window is not None else ""),
        y=y_c,
        mask=ok,
        var0=v_c,
        basis=basis,
        wcs=wcs,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        gain_inv=gain_inv,
        model_err_frac=model_err_frac,
        var0_level=var0_level,
        var0_photon=var0_photon,
        rare_event_tail=True,
        pi_tail=1e-3,
        kappa_tail=25.0,
        readout_mode="SUR_LVF",
        unit_key=unit_key or obsid,
        kernel_group=f"SPHEREX|DET{det_num}|{obsid}",
        surface_brightness=True,
    )
    return SpherexExposureBundle(
        exposure=exp,
        detector=det_num,
        lam_map_um=lam_map,
        bw_map_um=bw_map,
        zodi_map_mjysr=np.where(np.isfinite(zodi), zodi, 0.0),
        psf_format=psf_fmt,
        fatal_bitmask=int(fatal_mask),
    )


def load_spitzer_irac_exposure(
    path: str,
    *,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    band_idx: int = 0,
    unit_key: str = "",
    model_err_frac: float = 0.02,
    store_dtype: str = "float64",
) -> ExposureSpec:
    """Load one Spitzer IRAC `_cbcd.fits` + paired `_cbunc.fits` and `_bimsk.fits`."""
    import torchfits

    h0 = read_header_upper(path, 0)
    ch = int(h0.get("CHNLNUM") or 1)
    filt = f"IRAC_CH{ch}"
    y = np.asarray(torchfits.read_tensor(path, 0), dtype=np.float64)

    # Locate paired uncertainty and bitmask sidecars
    unc_path = None
    msk_path = None
    for old_s, u_s, m_s in (
        ("_cbcd.fits", "_cbunc.fits", "_bimsk.fits"),
        ("_bcd.fits", "_bunc.fits", "_bdmsk.fits"),
    ):
        if path.endswith(old_s):
            cu = path[: -len(old_s)] + u_s
            cm = path[: -len(old_s)] + m_s
            if os.path.exists(cu):
                unc_path = cu
            if os.path.exists(cm):
                msk_path = cm
            break

    if unc_path is not None:
        err = np.asarray(torchfits.read_tensor(unc_path, 0), dtype=np.float64)
    else:
        fin = y[np.isfinite(y)]
        mad = (
            1.4826 * float(np.median(np.abs(fin - np.median(fin))))
            if fin.size
            else 0.02
        )
        err = np.full_like(y, max(mad, 1e-4))

    mask = np.isfinite(y) & np.isfinite(err) & (err > 0.0)
    if msk_path is not None:
        hm = read_header_upper(msk_path, 0)
        bimsk = np.asarray(torchfits.read_tensor(msk_path, 0), dtype=np.int64)
        # Official Spitzer IRAC fatal mask stored in PROCBITS (typically 32396)
        fatal = int(hm.get("PROCBITS") or 32396)
        mask &= (bimsk & fatal) == 0

    # Physical photon-noise slope in MJy/sr: 1 e- = FLUXCONV / (GAIN * EXPTIME) MJy/sr
    fluxconv = float(h0.get("FLUXCONV") or 0.1257)
    gain = float(h0.get("GAIN") or 3.7)
    exptime = float(h0.get("EXPTIME") or 93.6)
    alpha_phys = max(fluxconv / max(gain * exptime, 1e-6), 0.0)
    var0, gain_inv, var0_level, var0_photon = _estimate_model_only_variance(
        y, err, mask, fallback_gain_inv=alpha_phys
    )

    wcs = TorchskyTangentWCS(h0, ra0_deg=ra0_deg, dec0_deg=dec0_deg, shape_hw=y.shape)
    basis = _diffraction_psf_basis(
        f"spitzer_{filt.lower()}",
        fwhm_arcsec=SPITZER_FWHM_ARCSEC.get(filt, 1.70),
        pix_scale_arcsec=wcs.pix_scale_arcsec,
        oversample=4,
        half_native=10,
    )

    mjd = float(h0.get("MJD_OBS") or parse_iso_to_mjd(h0.get("DATE_OBS")) or 58400.0)
    epoch_yr = (mjd - 51544.5) / 365.25
    aor = h0.get("AORKEY")
    ft = h0.get("FRAMTIME") or exptime
    y_c, v_c, ok = _sanitize_spec_arrays(y, var0, mask, store_dtype)
    return ExposureSpec(
        name=os.path.basename(path),
        y=y_c,
        mask=ok,
        var0=v_c,
        basis=basis,
        wcs=wcs,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        gain_inv=gain_inv,
        model_err_frac=model_err_frac,
        var0_level=var0_level,
        var0_photon=var0_photon,
        rare_event_tail=True,
        pi_tail=1e-3,
        kappa_tail=25.0,
        readout_mode=f"IRAC_F{int(round(float(ft)))}s",
        unit_key=unit_key
        or (f"AOR_{aor}" if aor is not None else os.path.basename(path)),
        kernel_group=f"SPITZER_IRAC|{filt}",
        surface_brightness=True,
    )


@dataclass
class GalexPoissonBundle:
    """WCS-exact GALEX FUV/NUV photon-counting cutout for `PoissonCountsSpec`."""

    spec: PoissonCountsSpec
    band: str  # 'FUV' or 'NUV'
    exp_sec_map: np.ndarray  # (H, W) exposure time [s]
    skybg_counts_map: np.ndarray  # (H, W) pipeline sky background [counts/px]
    mjysr_per_cps: (
        float  # surface brightness [MJy/sr] per 1 count/s in one native pixel
    )
    crop_origin_xy: tuple[int, int]


def _sample_sidecar_to_cutout(
    sidecar_path: str,
    ra_grid_deg: np.ndarray,
    dec_grid_deg: np.ndarray,
    *,
    nearest: bool = False,
) -> np.ndarray:
    """Sample a coarser GALEX sidecar (`-exp` 960x960 or `-flags` 480x480) via its OWN torchsky.WCS."""
    import torchfits
    from torchsky.wcs import WCS

    hs = read_header_upper(sidecar_path, 0)
    arr = np.asarray(torchfits.read_tensor(sidecar_path, 0), dtype=np.float64)
    H_s, W_s = arr.shape
    ws = WCS(hs)
    x_s, y_s = ws.world_to_pixel(
        torch.as_tensor(ra_grid_deg.ravel(), dtype=torch.float64),
        torch.as_tensor(dec_grid_deg.ravel(), dtype=torch.float64),
    )
    xf = x_s.numpy().reshape(ra_grid_deg.shape)
    yf = y_s.numpy().reshape(ra_grid_deg.shape)

    if nearest:
        xi = np.clip(np.rint(xf).astype(np.int64), 0, W_s - 1)
        yi = np.clip(np.rint(yf).astype(np.int64), 0, H_s - 1)
        out = arr[yi, xi]
        oob = (xf < -0.5) | (xf > W_s - 0.5) | (yf < -0.5) | (yf > H_s - 0.5)
        return np.where(oob, 0.0, out)

    # Bilinear interpolation with out-of-bounds zeroing
    x0 = np.floor(xf).astype(np.int64)
    y0 = np.floor(yf).astype(np.int64)
    tx = xf - x0
    ty = yf - y0
    oob = (x0 < 0) | (x0 >= W_s - 1) | (y0 < 0) | (y0 >= H_s - 1)
    x0c = np.clip(x0, 0, W_s - 2)
    y0c = np.clip(y0, 0, H_s - 2)
    val = (
        arr[y0c, x0c] * (1.0 - tx) * (1.0 - ty)
        + arr[y0c, x0c + 1] * tx * (1.0 - ty)
        + arr[y0c + 1, x0c] * (1.0 - tx) * ty
        + arr[y0c + 1, x0c + 1] * tx * ty
    )
    return np.where(oob, 0.0, val)


def load_galex_poisson_exposure(
    cnt_path: str,
    *,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    cutout_size: int = 256,
    band_idx: int = 0,
    unit_key: str = "",
) -> GalexPoissonBundle:
    """Load a WCS-exact GALEX FUV/NUV photon-counting cutout into `PoissonCountsSpec`."""
    import torchfits

    h0 = read_header_upper(cnt_path, 0)
    band_num = int(h0.get("BAND") or 0)
    band = (
        "FUV"
        if (band_num == 2 or "-fd-" in os.path.basename(cnt_path).lower())
        else "NUV"
    )

    cnt_full = np.asarray(torchfits.read_tensor(cnt_path, 0), dtype=np.float64)
    H_full, W_full = cnt_full.shape
    wcs_full = TorchskyTangentWCS(
        h0, ra0_deg=ra0_deg, dec0_deg=dec0_deg, shape_hw=(H_full, W_full)
    )
    p_center = wcs_full.world_deg_to_pixel(np.array([ra0_deg]), np.array([dec0_deg]))[0]
    cx, cy = int(round(float(p_center[0]))), int(round(float(p_center[1])))
    half = int(cutout_size) // 2
    x0 = max(0, min(W_full - int(cutout_size), cx - half))
    y0 = max(0, min(H_full - int(cutout_size), cy - half))
    x1 = min(W_full, x0 + int(cutout_size))
    y1 = min(H_full, y0 + int(cutout_size))

    counts = np.maximum(cnt_full[y0:y1, x0:x1].copy(), 0.0)
    H_c, W_c = counts.shape
    wcs = TorchskyTangentWCS(
        h0,
        ra0_deg=ra0_deg,
        dec0_deg=dec0_deg,
        x_offset=float(x0),
        y_offset=float(y0),
        shape_hw=(H_c, W_c),
    )

    # Exact RA/Dec grid of every cutout pixel so multi-resolution -exp (960x960) & -flags (480x480) align cleanly!
    yy, xx = np.mgrid[0:H_c, 0:W_c]
    ra_g, dec_g = wcs.pixel_to_world_deg(
        np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
    )
    ra_2d = ra_g.reshape(H_c, W_c)
    dec_2d = dec_g.reshape(H_c, W_c)

    prefix = cnt_path.split("-cnt.fits")[0]
    ext_gz = ".fits.gz" if cnt_path.endswith(".fits.gz") else ".fits"
    exp_path = prefix + f"-exp{ext_gz}"
    sky_path = prefix + f"-skybg{ext_gz}"
    flg_path = prefix + f"-flags{ext_gz}"

    if os.path.exists(exp_path):
        exp_sec = np.maximum(
            _sample_sidecar_to_cutout(exp_path, ra_2d, dec_2d, nearest=False), 0.0
        )
    else:
        exp_sec = np.full(
            (H_c, W_c), float(h0.get("EXPTIME") or 100.0), dtype=np.float64
        )

    if os.path.exists(sky_path):
        sky_full = np.asarray(torchfits.read_tensor(sky_path, 0), dtype=np.float64)
        if sky_full.shape == (H_full, W_full):
            sky_cps = np.maximum(sky_full[y0:y1, x0:x1], 0.0)
        else:
            sky_cps = np.maximum(
                _sample_sidecar_to_cutout(sky_path, ra_2d, dec_2d, nearest=False), 0.0
            )
    else:
        sky_cps = np.zeros((H_c, W_c), dtype=np.float64)
    skybg_counts = sky_cps * exp_sec

    mask = np.isfinite(counts) & np.isfinite(exp_sec) & (exp_sec > 0.0)
    if os.path.exists(flg_path):
        flg_cut = _sample_sidecar_to_cutout(flg_path, ra_2d, dec_2d, nearest=True)
        # GALEX fatal flag bits: bit 0 (edge/bad), bit 1 (window), bit 2 (dichroic), bit 3 (var-pix)
        flg_int = np.rint(flg_cut).astype(np.int64)
        mask &= (flg_int & (1 | 2 | 4)) == 0

    # Convert MJy/sr -> expected counts/pixel:
    # 1 cps = 3631 * 10^(-ZP / 2.5) Jy -> (Jy * 1e-6) / pix_area_sr MJy/sr
    jy_per_cps = 3631.0 * (10.0 ** (-GALEX_AB_ZP[band] / 2.5))
    mjysr_per_cps = (jy_per_cps * 1e-6) / max(wcs.pix_area_sr, 1e-30)
    # Collecting response A_e [counts / (MJy/sr)] = exp_sec / mjysr_per_cps
    exposure_map = np.where(mask, exp_sec / max(mjysr_per_cps, 1e-30), 0.0)

    basis = _diffraction_psf_basis(
        f"galex_{band.lower()}",
        fwhm_arcsec=GALEX_FWHM_ARCSEC[band],
        pix_scale_arcsec=wcs.pix_scale_arcsec,
        oversample=4,
        half_native=10,
    )
    mjd = parse_iso_to_mjd(h0.get("OBS-DATE"), h0.get("TIME-OBS"))
    if mjd is None:
        es = float(h0.get("EXPSTART") or 1.17e9)
        mjd = (es / 86400.0 + 40587.0) if es > 1e8 else es
    epoch_yr = (mjd - 51544.5) / 365.25
    tile = str(h0.get("TILENAME") or h0.get("TILE") or Path(cnt_path).stem)
    subvis = h0.get("SUBVIS")

    spec = PoissonCountsSpec(
        name=f"{os.path.basename(cnt_path)}[{x0}:{x1},{y0}:{y1}]",
        counts=np.where(mask, counts, 0.0),
        mask=mask,
        exposure_map=exposure_map,
        basis=basis,
        wcs=wcs,
        band_idx=band_idx,
        epoch_yr=epoch_yr,
        bg_free=True,
        bg_floor=1e-4,
        unit_key=unit_key or (f"{tile}_sv{subvis}" if subvis is not None else tile),
    )
    return GalexPoissonBundle(
        spec=spec,
        band=band,
        exp_sec_map=exp_sec,
        skybg_counts_map=skybg_counts,
        mjysr_per_cps=mjysr_per_cps,
        crop_origin_xy=(x0, y0),
    )


def load_space_exposure(
    path: str,
    *,
    ra0_deg: float = SMACS_RA0_DEG,
    dec0_deg: float = SMACS_DEC0_DEG,
    chip_extver: int = 1,
    psflib_dir: str | None = None,
    band_idx: int = 0,
    unit_key: str = "",
    store_dtype: str = "float64",
    galex_cutout_size: int = 256,
) -> ExposureSpec | SpherexExposureBundle | GalexPoissonBundle:
    """Unified auto-dispatching loader for all 7 Stage S2 space telescope families."""
    import torchfits

    low = os.path.basename(path).lower()
    n_hdus = int(torchfits.read_num_hdus(path))
    h0 = read_header_upper(path, 0)
    h1 = read_header_upper(path, 1) if n_hdus > 1 else {}
    telescop = str(h0.get("TELESCOP") or h1.get("TELESCOP") or "").upper()
    instrume = str(h0.get("INSTRUME") or h1.get("INSTRUME") or "").upper()

    if (
        str(h1.get("CTYPE1W") or "").upper() == "WAVE-TAB"
        or str(h1.get("PS1_0W") or "").upper() == "WCS-WAVE"
        or "spx_l2" in low
    ):
        return load_spherex_exposure(
            path,
            ra0_deg=ra0_deg,
            dec0_deg=dec0_deg,
            band_idx=band_idx,
            unit_key=unit_key,
            store_dtype=store_dtype,
        )
    if telescop == "SPITZER" or instrume == "IRAC":
        return load_spitzer_irac_exposure(
            path,
            ra0_deg=ra0_deg,
            dec0_deg=dec0_deg,
            band_idx=band_idx,
            unit_key=unit_key,
            store_dtype=store_dtype,
        )
    if "-cnt.fits" in low or (
        h0.get("BAND") in (1, 2) and ("TILENAME" in h0 or "TILENUM" in h0)
    ):
        return load_galex_poisson_exposure(
            path,
            ra0_deg=ra0_deg,
            dec0_deg=dec0_deg,
            cutout_size=galex_cutout_size,
            band_idx=band_idx,
            unit_key=unit_key,
        )
    if telescop == "JWST" or instrume in ("NIRCAM", "MIRI", "NIRISS"):
        return load_jwst_exposure(
            path,
            ra0_deg=ra0_deg,
            dec0_deg=dec0_deg,
            psflib_dir=psflib_dir,
            band_idx=band_idx,
            unit_key=unit_key,
            store_dtype=store_dtype,
        )
    if telescop == "HST" or instrume in ("WFC3", "ACS", "WFPC2"):
        return load_hst_exposure(
            path,
            chip_extver=chip_extver,
            ra0_deg=ra0_deg,
            dec0_deg=dec0_deg,
            psflib_dir=psflib_dir,
            band_idx=band_idx,
            unit_key=unit_key,
            store_dtype=store_dtype,
        )
    raise ValueError(
        f"Unrecognized space FITS instrument for {path} (TELESCOP={telescop!r}, INSTRUME={instrume!r})"
    )
