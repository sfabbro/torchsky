"""A SPHEREx scene seeded from reference catalogues (One Sky v7 track A at the NEP deep field;
ROADMAP_AND_HANDOFF.md 5.15).

At SMACS the scene (positions, shapes, flux priors) came from JWST Stage One. A wide field takes it from
catalogues instead (HATS on CANFAR, read in place): a primary catalogue deeper than SPHEREx gives every
source's position, shape and fluxes (Euclid DR1 MER deep at NEP); secondary catalogues matched to it add
bands (CatWISE W1/W2, Legacy Surveys forced photometry ...); Gaia marks stars. A catalogue is described as
data (`CatalogSpec`: columns, units, shape convention), so a survey is a new spec, not new code.

The scene is what the SPHEREx fit consumes:
  * `Scene.to_atoms()`: positions on the gnomonic tangent plane about (ra0, dec0) in arcsec (the convention
    of `TorchskyTangentWCS` and `specz_xmatch.tangent_to_radec`), Gaussian covariances [arcsec^2] (0 for
    point sources);
  * `Scene.free_fluxes()`: per band {flux, sigma, ln_lam, seen} in the fit's flux unit, the format of
    `spherex_sources.broadband_free_fluxes`, so the flux priors (`interpolation_error_fraction`,
    `predicted_fluxes_and_variance`) work unchanged.

Flux unit: the atoms render surface brightness [MJy/sr] (`stage1_solver._atoms_to_detector`), so an atom's
flux is in MJy/sr x arcsec^2 = 23.5045 uJy (exact: 1e12 uJy/sr x (pi / 648000)^2 sr).

Crossmatches use xmatcher, imported only when a secondary or Gaia catalogue is given.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from zensus_field_counts import ang_sep_deg, catalog_partitions, disc_partition_files

ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi
UJY_PER_FLUX_UNIT = 1e12 / ARCSEC_PER_RAD**2  # uJy in 1 MJy/sr x arcsec^2 = 23.5045
UJY_PER_NMGY = 3.631  # AB nanomaggy
GAUSS_SIGMA_PER_RHALF = 1.0 / math.sqrt(
    2.0 * math.log(2.0)
)  # a Gaussian's sigma / half-light radius


# ====================================================================================== catalogue specs
@dataclass(frozen=True)
class Band:
    """One band of a catalogue. `unit`: uJy, nJy, nmgy (AB nanomaggies), ab_mag or vega_mag (with
    `vega_to_ab` = m_AB - m_Vega). `err_kind`: sigma (same unit as the flux), ivar (inverse variance) or mag
    (a magnitude error). `total`: (numerator, denominator) columns whose ratio scales the band to a total
    flux (e.g. Euclid's template-fit colours scaled to the VIS total flux), on the rows where `total_if`
    (column, values) holds and the ratio is finite and positive; other rows keep the unscaled flux.
    `valid_if` (column, values): rows where it fails have no measurement."""

    name: str
    lam_um: float
    flux: str
    err: str | None = None
    unit: str = "uJy"
    err_kind: str = "sigma"
    vega_to_ab: float = 0.0
    total: tuple[str, str] | None = None
    # per-source mean wavelength column and its unit in um (e.g. Euclid avg_trans_wave_*): when given, the
    # band's wavelength is its median over the measured sources instead of `lam_um`
    lam_col: str | None = None
    lam_col_um: float = 1.0
    total_if: tuple[str, tuple[Any, ...]] | None = None
    valid_if: tuple[str, tuple[Any, ...]] | None = None

    def columns(self) -> list[str]:
        conds = [c[0] for c in (self.total_if, self.valid_if) if c]
        return [
            c
            for c in (self.flux, self.err, *(self.total or ()), self.lam_col, *conds)
            if c
        ]


@dataclass(frozen=True)
class Shape:
    """Source shape -> Gaussian covariance. kind "moments": (semi-major, ellipticity 1 - b/a, position angle)
    with the semi-major axis a second-moment sigma in `scale_arcsec` units; kind "tractor": (half-light
    radius [arcsec], e1, e2) with axis ratio (1 - |e|) / (1 + |e|) and angle atan2(e2, e1) / 2, matched to a
    Gaussian of the same half-light radius. `pa`: east_of_north (astronomical position angle) or
    ccw_from_west (counter-clockwise from +x of a north-up, east-left image; = east_of_north - 90 deg)."""

    kind: str
    cols: tuple[str, str, str]
    scale_arcsec: float = 1.0
    pa: str = "east_of_north"


@dataclass(frozen=True)
class CatalogSpec:
    """Columns and conventions of one catalogue. `point`: (column, values) marking point sources;
    `drop_nonzero`: flag columns whose nonzero rows are dropped (spurious detections ...); `pm`: (pmra*cosdec,
    pmdec [mas/yr], reference epoch) for moving stars."""

    name: str
    ra: str
    dec: str
    id: str | None = None
    bands: tuple[Band, ...] = ()
    shape: Shape | None = None
    point: tuple[str, tuple[Any, ...]] | None = None
    drop_nonzero: tuple[str, ...] = ()
    pm: tuple[str, str, float] | None = None
    extra: tuple[str, ...] = ()

    def columns(self) -> list[str]:
        cols = [self.ra, self.dec, *([self.id] if self.id else [])]
        for b in self.bands:
            cols += b.columns()
        if self.shape:
            cols += list(self.shape.cols)
        if self.point:
            cols.append(self.point[0])
        cols += list(self.drop_nonzero) + list(self.extra)
        if self.pm:
            cols += [self.pm[0], self.pm[1]]
        return list(dict.fromkeys(cols))


# Euclid MER conventions (IRSA DR1 schema.txt, read 17 Dec): fluxes in uJy; template-fit (TPHOT) fluxes are
# PSF-matched, scaled to a total flux by flux_detection_total / flux_vis_to_<band>_templfit for VIS detections
# (vis_det = 1; for NIR-only sources flux_detection_total is the NIR-stack flux, so they keep the template
# fluxes and have no VIS band); avg_trans_wave_* in Angstrom per source; semimajor_axis in MER mosaic pixels
# (0.1"); position_angle "CCW, NESW" in [-90, 90] deg, read as east of north.
EUCLID_WAVE_UM = 1e-4
EUCLID_SHAPE_ARCSEC = 0.1
EUCLID_PA = "east_of_north"
EUCLID_VIS_DET = ("vis_det", (1,))


def _euclid_templfit(b: str, lam: float) -> Band:
    return Band(
        b.upper(),
        lam,
        f"flux_{b}_templfit",
        f"fluxerr_{b}_templfit",
        total=("flux_detection_total", f"flux_vis_to_{b}_templfit"),
        lam_col=f"avg_trans_wave_{b}",
        lam_col_um=EUCLID_WAVE_UM,
        total_if=EUCLID_VIS_DET,
    )


# Presets: column names from the catalogue schemas on /arc/projects/hats (checked before each real run:
# `require_columns` fails closed on a missing one). Pivot wavelengths in um.
WISE_VEGA_TO_AB = {"W1": 2.699, "W2": 3.339}
PRESETS: dict[str, CatalogSpec] = {
    "catwise2020": CatalogSpec(
        name="catwise2020",
        ra="ra",
        dec="dec",
        id="source_id",
        bands=(
            Band(
                "W1",
                3.3526,
                "w1mpro",
                "w1sigmpro",
                "vega_mag",
                "mag",
                WISE_VEGA_TO_AB["W1"],
            ),
            Band(
                "W2",
                4.6028,
                "w2mpro",
                "w2sigmpro",
                "vega_mag",
                "mag",
                WISE_VEGA_TO_AB["W2"],
            ),
        ),
    ),
    "legacy_dr11": CatalogSpec(
        name="legacy_dr11",
        ra="RA",
        dec="DEC",
        bands=tuple(
            Band(f"LS_{b}", lam, f"FLUX_{b}", f"FLUX_IVAR_{b}", "nmgy", "ivar")
            for b, lam in (
                ("G", 0.4800),
                ("R", 0.6420),
                ("I", 0.7820),
                ("Z", 0.9260),
                ("W1", 3.3526),
                ("W2", 4.6028),
            )
        ),
        shape=Shape("tractor", ("SHAPE_R", "SHAPE_E1", "SHAPE_E2")),
        point=("TYPE", ("PSF",)),
    ),
    "euclid_dr1_mer": CatalogSpec(
        name="euclid_dr1_mer",
        ra="ra",
        dec="dec",
        id="object_id",
        bands=(
            Band(
                "VIS",
                0.715,
                "flux_detection_total",
                "fluxerr_detection_total",
                lam_col="avg_trans_wave_vis",
                lam_col_um=EUCLID_WAVE_UM,
                valid_if=EUCLID_VIS_DET,
            ),
            *(
                _euclid_templfit(b, lam)
                for b, lam in (
                    ("y", 1.081),
                    ("j", 1.367),
                    ("h", 1.771),
                    ("u_ext_decam", 0.385),
                    ("g_ext_decam", 0.480),
                    ("r_ext_decam", 0.642),
                    ("i_ext_decam", 0.782),
                    ("z_ext_decam", 0.926),
                    ("u_ext_lsst", 0.367),
                    ("g_ext_lsst", 0.483),
                    ("r_ext_lsst", 0.622),
                    ("i_ext_lsst", 0.755),
                    ("z_ext_lsst", 0.869),
                    ("u_ext_megacam", 0.355),
                    ("r_ext_megacam", 0.640),
                    ("g_ext_jpcam", 0.470),
                    ("i_ext_panstarrs", 0.752),
                    ("z_ext_panstarrs", 0.866),
                    ("g_ext_hsc", 0.477),
                    ("z_ext_hsc", 0.891),
                )
            ),
        ),
        shape=Shape(
            "moments",
            ("semimajor_axis", "ellipticity", "position_angle"),
            EUCLID_SHAPE_ARCSEC,
            EUCLID_PA,
        ),
        point=("point_like_flag", (1,)),
        drop_nonzero=("spurious_flag",),
        extra=(
            "gaia_id",
            "point_like_prob",
            "det_quality_flag",
            "has_spectrum",
            "kron_radius",
            "fwhm",
        ),
    ),
    # Euclid's photometry companion (same object_id; no positions of its own): Spitzer IRAC, VISTA, UKIRT, HSC,
    # MegaCam u, Subaru medium bands, GALEX; template fits scaled to the primary's VIS total flux
    "euclid_dr1_mer_photometry": CatalogSpec(
        name="euclid_dr1_mer_photometry",
        ra="ra_from_object_id",
        dec="dec_from_object_id",
        id="object_id",
        bands=tuple(
            _euclid_templfit(b, lam)
            for b, lam in (
                ("ch1_ext_irac", 3.544),
                ("ch2_ext_irac", 4.487),
                ("y_ext_vista", 1.021),
                ("j_ext_vista", 1.254),
                ("h_ext_vista", 1.646),
                ("ks_ext_vista", 2.149),
                ("j_ext_ukirt", 1.250),
                ("h_ext_ukirt", 1.635),
                ("k_ext_ukirt", 2.206),
                ("r_ext_hsc", 0.617),
                ("r2_ext_hsc", 0.618),
                ("i_ext_hsc", 0.768),
                ("i2_ext_hsc", 0.770),
                ("y_ext_hsc", 0.976),
                ("ustar_ext_megacam", 0.381),
                ("uprime_ext_megacam", 0.374),
                ("fuv_ext_galex", 0.153),
                ("nuv_ext_galex", 0.231),
                *(
                    (f"ia{w}_ext_subaru", w / 1000.0)
                    for w in (
                        427,
                        445,
                        464,
                        484,
                        505,
                        527,
                        550,
                        574,
                        598,
                        624,
                        651,
                        679,
                        709,
                        738,
                        767,
                        797,
                        827,
                        856,
                    )
                ),
            )
        ),
    ),
    # UNIONS GAaP (SExtractor shapes): only as an orientation reference for the primary's position angles
    "unions_gaap": CatalogSpec(
        name="unions_gaap",
        ra="ALPHA_J2000",
        dec="DELTA_J2000",
        extra=("THETA_J2000", "ELLIPTICITY"),
    ),
    "gaia_dr3": CatalogSpec(
        name="gaia_dr3",
        ra="ra",
        dec="dec",
        id="source_id",
        pm=("pmra", "pmdec", 2016.0),
        extra=(
            "parallax",
            "parallax_error",
            "pmra_error",
            "pmdec_error",
            "phot_g_mean_mag",
        ),
    ),
}


def require_columns(spec: CatalogSpec, available: list[str]) -> None:
    """Fail closed when a spec names a column the catalogue does not have (with close names as hints)."""
    have = set(available)
    missing = [c for c in spec.columns() if c not in have]
    if missing:
        low = {c.lower(): c for c in available}
        hints = {
            m: [low[k] for k in low if m.lower().split("_")[0] in k][:6]
            for m in missing
        }
        raise KeyError(f"{spec.name}: columns missing from the catalogue: {hints}")


# ====================================================================================== reading
def hats_columns(catalog: str) -> list[str]:
    from reference_catalog_inventory import catalog_columns

    return catalog_columns(catalog)


def read_hats_disc(
    catalog: str,
    columns: list[str],
    ra_col: str,
    dec_col: str,
    ra0: float,
    dec0: float,
    radius_deg: float,
) -> Any:
    """Rows of a HATS catalogue within `radius_deg` of (ra0, dec0), only `columns` (polars DataFrame). Only the
    partitions touching the disc are read (any mix of orders)."""
    import polars as pl

    files = disc_partition_files(
        catalog, catalog_partitions(catalog), ra0, dec0, radius_deg
    )
    if not files:
        return pl.DataFrame({c: [] for c in columns})
    df = pl.scan_parquet(files).select(columns).collect()
    sep = ang_sep_deg(
        df[ra_col].cast(pl.Float64).to_numpy(),
        df[dec_col].cast(pl.Float64).to_numpy(),
        ra0,
        dec0,
    )
    return df.filter(pl.Series(sep <= radius_deg))


# ====================================================================================== conversions
def _num(df: Any, col: str) -> np.ndarray:
    import polars as pl

    return (
        df[col]
        .cast(pl.Float64, strict=False)
        .fill_null(float("nan"))
        .to_numpy()
        .astype(np.float64)
    )


def _in_values(df: Any, col: str, values: tuple[Any, ...]) -> np.ndarray:
    vals = {str(x).strip() for x in values}
    return np.array([str(x).strip() in vals for x in df[col].to_list()], bool)


def band_fluxes_ujy(df: Any, band: Band) -> tuple[np.ndarray, np.ndarray]:
    """(flux, sigma) in uJy; NaN where the catalogue has no valid measurement (sigma NaN or <= 0 -> NaN)."""
    f = _num(df, band.flux)
    e = _num(df, band.err) if band.err else np.full(f.shape, np.nan)
    if band.unit in ("ab_mag", "vega_mag"):
        m = f + (band.vega_to_ab if band.unit == "vega_mag" else 0.0)
        flux = 10.0 ** (-0.4 * (m - 23.9))
        if band.err_kind != "mag":
            raise ValueError(f"{band.name}: a magnitude band needs err_kind 'mag'")
        sig = flux * 0.4 * math.log(10.0) * e
    else:
        scale = {"uJy": 1.0, "nJy": 1e-3, "nmgy": UJY_PER_NMGY}[band.unit]
        flux = f * scale
        if band.err_kind == "ivar":
            with np.errstate(divide="ignore", invalid="ignore"):
                sig = np.where(e > 0, 1.0 / np.sqrt(e), np.nan) * scale
        elif band.err_kind == "sigma":
            sig = e * scale
        else:
            raise ValueError(
                f"{band.name}: err_kind {band.err_kind!r} with unit {band.unit!r}"
            )
    if band.total:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = _num(df, band.total[0]) / _num(df, band.total[1])
        use = np.isfinite(r) & (r > 0)
        if band.total_if:
            use &= _in_values(df, *band.total_if)
        r = np.where(use, r, 1.0)
        flux, sig = flux * r, sig * r
    bad = ~(np.isfinite(flux) & np.isfinite(sig) & (sig > 0))
    if band.valid_if:
        bad |= ~_in_values(df, *band.valid_if)
    return np.where(bad, np.nan, flux), np.where(bad, np.nan, sig)


def shape_covariance(df: Any, shape: Shape) -> np.ndarray:
    """(N, 2, 2) Gaussian covariance [arcsec^2] on the tangent plane (x east, y north); 0 where the shape is
    missing (rendered as a point)."""
    c0, c1, c2 = (_num(df, c) for c in shape.cols)
    if shape.kind == "moments":
        a = c0 * shape.scale_arcsec
        b = a * (1.0 - c1)
        pa = np.radians(c2 if shape.pa == "east_of_north" else c2 - 90.0)
        if shape.pa not in ("east_of_north", "ccw_from_west"):
            raise ValueError(f"unknown position-angle convention {shape.pa!r}")
    elif shape.kind == "tractor":
        e = np.hypot(c1, c2)
        q = (1.0 - e) / (1.0 + e)
        a = c0 * GAUSS_SIGMA_PER_RHALF
        b = a * q
        pa = 0.5 * np.arctan2(c2, c1)
    else:
        raise ValueError(f"unknown shape kind {shape.kind!r}")
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(pa) & (a > 0) & (b >= 0)
    a, b, pa = (np.where(ok, v, 0.0) for v in (a, b, pa))
    u = np.stack([np.sin(pa), np.cos(pa)], -1)  # major axis (east, north)
    v = np.stack([np.cos(pa), -np.sin(pa)], -1)
    return (a**2)[:, None, None] * u[:, :, None] * u[:, None, :] + (b**2)[
        :, None, None
    ] * v[:, :, None] * v[:, None, :]


def radec_to_tangent(
    ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float
) -> np.ndarray:
    """(N, 2) gnomonic offsets [arcsec] about (ra0, dec0), x east and y north; the inverse of
    `specz_xmatch.tangent_to_radec`."""
    r, d = (
        np.radians(np.asarray(ra, np.float64)),
        np.radians(np.asarray(dec, np.float64)),
    )
    r0, d0 = math.radians(ra0), math.radians(dec0)
    cosc = math.sin(d0) * np.sin(d) + math.cos(d0) * np.cos(d) * np.cos(r - r0)
    if np.any(cosc <= 0):
        raise ValueError("a source is 90 deg or more from the tangent point")
    xi = np.cos(d) * np.sin(r - r0) / cosc
    eta = (math.cos(d0) * np.sin(d) - math.sin(d0) * np.cos(d) * np.cos(r - r0)) / cosc
    return np.stack([xi, eta], -1) * ARCSEC_PER_RAD


def propagate_pm(
    ra: np.ndarray,
    dec: np.ndarray,
    pmra_mas: np.ndarray,
    pmdec_mas: np.ndarray,
    dt_yr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear proper-motion propagation (pmra includes cos dec); rows without a proper motion stay put."""
    pa = np.nan_to_num(pmra_mas) * dt_yr / 3.6e6
    pd = np.nan_to_num(pmdec_mas) * dt_yr / 3.6e6
    return ra + pa / np.cos(np.radians(dec)), dec + pd


# ====================================================================================== matching
def match_one_to_one(
    left_ra: np.ndarray,
    left_dec: np.ndarray,
    right_ra: np.ndarray,
    right_dec: np.ndarray,
    radius_arcsec: float,
) -> dict[str, np.ndarray]:
    """xmatcher sky match: each right row goes to its nearest left row within the radius, each left row takes
    at most one right row (the nearest). Returns left index, right index and separation of the pairs, and
    `n_left_within` (per pair: left rows within the radius of that right row; >1 marks a blend in the
    lower-resolution catalogue)."""
    import polars as pl
    from xmatcher import CrossMatch

    empty = {k: np.zeros(0, np.int64) for k in ("left", "right", "n_left_within")}
    empty["sep_arcsec"] = np.zeros(0)
    if left_ra.size == 0 or right_ra.size == 0:
        return empty
    a = pl.DataFrame(
        {"li": np.arange(left_ra.size), "ra_l": left_ra, "dec_l": left_dec}
    )
    b = pl.DataFrame(
        {"ri": np.arange(right_ra.size), "ra_r": right_ra, "dec_r": right_dec}
    )
    kw = dict(
        radius_arcsec=radius_arcsec,
        matcher="sky",
        join_type="1and2",
        engine="fast",
        ra_column_1="ra_l",
        dec_column_1="dec_l",
        ra_column_2="ra_r",
        dec_column_2="dec_r",
    )
    m = CrossMatch().crossmatch(a, b, find="all", **kw)
    if m is None or m.height == 0:
        return empty
    counts = m.group_by("ri").len()
    m = m.sort("sep_arcsec")
    m = m.unique(subset=["ri"], keep="first", maintain_order=True)
    m = m.unique(subset=["li"], keep="first", maintain_order=True)
    m = m.join(counts, on="ri", how="left")
    return {
        "left": m["li"].to_numpy().astype(np.int64),
        "right": m["ri"].to_numpy().astype(np.int64),
        "sep_arcsec": m["sep_arcsec"].to_numpy().astype(np.float64),
        "n_left_within": m["len"].to_numpy().astype(np.int64),
    }


# ====================================================================================== the scene
@dataclass
class Scene:
    ra0: float
    dec0: float
    ra: np.ndarray  # (N,) deg
    dec: np.ndarray
    source_id: (
        np.ndarray
    )  # (N,) int64 primary id (row number when the primary has none)
    xy_arcsec: np.ndarray  # (N, 2)
    cov_arcsec2: np.ndarray  # (N, 2, 2)
    is_point: np.ndarray  # (N,) bool
    is_star: np.ndarray  # (N,) bool: Gaia astrometric star
    flux_ujy: np.ndarray  # (N, B) NaN where unmeasured
    sigma_ujy: np.ndarray  # (N, B)
    bands: list[str]
    lam_um: np.ndarray  # (B,)
    band_source: list[str]  # catalogue of each band
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.ra.size)

    def to_atoms(self) -> Any:
        from stage1_solver import SkyAtoms

        n = self.n
        return SkyAtoms(
            pos_sky=self.xy_arcsec.copy(),
            vel_sky=np.zeros((n, 2)),
            cov_sky=np.where(self.is_point[:, None, None], 0.0, self.cov_arcsec2),
            is_point=self.is_point.copy(),
            weights=np.zeros((n, 1)),
            birth_order=np.zeros(n, np.int64),
        )

    def free_fluxes(self) -> dict[str, dict[str, Any]]:
        """Per band, in the fit's flux unit (MJy/sr x arcsec^2): the format of `broadband_free_fluxes`."""
        out = {}
        for j, b in enumerate(self.bands):
            f, s = self.flux_ujy[:, j], self.sigma_ujy[:, j]
            seen = np.isfinite(f) & np.isfinite(s) & (s > 0)
            out[b] = {
                "flux": np.where(seen, f, 0.0) / UJY_PER_FLUX_UNIT,
                "sigma": np.where(seen, s, np.inf) / UJY_PER_FLUX_UNIT,
                "ln_lam": float(math.log(self.lam_um[j])),
                "seen": seen,
            }
        return out

    def save(self, path: str | Path) -> None:
        arrays = {
            k: getattr(self, k)
            for k in (
                "ra",
                "dec",
                "source_id",
                "xy_arcsec",
                "cov_arcsec2",
                "is_point",
                "is_star",
                "flux_ujy",
                "sigma_ujy",
                "lam_um",
            )
        }
        head = {
            "ra0": self.ra0,
            "dec0": self.dec0,
            "bands": self.bands,
            "band_source": self.band_source,
            "meta": self.meta,
        }
        tmp = str(path) + ".part.npz"
        np.savez_compressed(tmp, header=np.array(json.dumps(head)), **arrays)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> Scene:
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["header"]))
            arr = {k: z[k] for k in z.files if k != "header"}
        return cls(
            ra0=head["ra0"],
            dec0=head["dec0"],
            bands=head["bands"],
            band_source=head["band_source"],
            meta=head["meta"],
            **arr,
        )


def _point_mask(df: Any, spec: CatalogSpec) -> np.ndarray:
    if not spec.point:
        return np.zeros(df.height, bool)
    return _in_values(df, *spec.point)


def _keep_mask(df: Any, spec: CatalogSpec) -> np.ndarray:
    keep = np.ones(df.height, bool)
    for c in spec.drop_nonzero:
        v = _num(df, c)
        keep &= ~(np.isfinite(v) & (v != 0))
    return keep


def _joined_view(
    prim: Any, right: Any, left_key: str, right_key: str
) -> tuple[Any, np.ndarray]:
    """`right`'s rows aligned with the primary rows by key (null where none; right keys deduplicated, keys
    <= 0 or null never match); the primary's own columns fill any column `right` lacks (e.g. a total-flux
    numerator). Returns (view, matched mask)."""
    import polars as pl

    k = prim[left_key].cast(pl.Int64, strict=False)
    left = pl.DataFrame({"_row": np.arange(prim.height), "_key": k}).with_columns(
        pl.when(pl.col("_key") > 0).then(pl.col("_key")).otherwise(None).alias("_key")
    )
    r = right.with_columns(pl.col(right_key).cast(pl.Int64, strict=False).alias("_key"))
    r = r.filter(pl.col("_key").is_not_null()).unique(
        subset=["_key"], keep="first", maintain_order=True
    )
    r = r.with_columns(pl.lit(True).alias("_matched"))
    v = left.join(r, on="_key", how="left").sort("_row")
    for c in prim.columns:
        if c not in v.columns:
            v = v.with_columns(prim[c])
    return v, v["_matched"].fill_null(False).to_numpy().astype(bool)


def _matched_view(
    prim: Any, right: Any, m: dict[str, np.ndarray]
) -> tuple[Any, np.ndarray]:
    import polars as pl

    idx = np.full(prim.height, -1, np.int64)
    idx[m["left"]] = m["right"]
    ok = idx >= 0
    r = right.with_row_index("_ri").with_columns(pl.col("_ri").cast(pl.Int64))
    v = pl.DataFrame({"_row": np.arange(prim.height), "_ri": idx}).with_columns(
        pl.when(pl.col("_ri") >= 0).then(pl.col("_ri")).otherwise(None).alias("_ri")
    )
    v = v.join(r, on="_ri", how="left").sort("_row")
    for c in prim.columns:
        if c not in v.columns:
            v = v.with_columns(prim[c])
    return v, ok


def _astrometric_star(view: Any, ok: np.ndarray, snr: float) -> np.ndarray:
    """Parallax or proper motion measured at >= snr sigma (the standard astrometric star test; Gaia's compact
    galaxies and quasars show neither)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        plx = _num(view, "parallax") / _num(view, "parallax_error")
        pm = np.hypot(
            _num(view, "pmra") / _num(view, "pmra_error"),
            _num(view, "pmdec") / _num(view, "pmdec_error"),
        )
    return ok & ((np.nan_to_num(plx) >= snr) | (np.nan_to_num(pm) >= snr))


def _wrap90(d: np.ndarray) -> np.ndarray:
    return (d + 90.0) % 180.0 - 90.0


def position_angle_check(
    pa_deg: np.ndarray,
    ell: np.ndarray,
    ref_pa_deg: np.ndarray,
    ref_ell: np.ndarray,
    *,
    min_ell: float = 0.3,
) -> dict[str, Any]:
    """Which convention the primary's position angles follow, against a reference catalogue whose angles are
    east of north (SExtractor THETA_J2000): the median |angle difference| (mod 180 deg) of sources elongated in
    both (ellipticity >= `min_ell`, where an orientation is well defined) as read east of north and as read
    counter-clockwise from west (a 90 deg offset). Random orientations give 45 deg."""
    ok = (
        np.isfinite(pa_deg)
        & np.isfinite(ref_pa_deg)
        & (np.nan_to_num(ell) >= min_ell)
        & (np.nan_to_num(ref_ell) >= min_ell)
    )
    out: dict[str, Any] = {"n": int(ok.sum()), "min_ell": min_ell}
    if ok.sum() == 0:
        return out
    for conv, off in (("east_of_north", 0.0), ("ccw_from_west", -90.0)):
        out[conv] = float(np.median(np.abs(_wrap90(pa_deg[ok] + off - ref_pa_deg[ok]))))
    out["best"] = min(("east_of_north", "ccw_from_west"), key=lambda c: out[c])
    return out


def build_scene(
    ra0: float,
    dec0: float,
    radius_deg: float,
    primary: tuple[CatalogSpec, Any],
    joined: list[tuple[CatalogSpec, Any, str, str]] = (),
    matched: list[tuple[CatalogSpec, Any, float]] = (),
    *,
    pa_reference: tuple[CatalogSpec, Any, float] | None = None,
    epoch_yr: float = 2025.5,
    star_snr: float = 5.0,
    lam_range_um: tuple[float, float] = (0.6, 6.0),
) -> Scene:
    """Assemble the scene from DataFrames already cut to the disc (matched catalogues read with a margin of
    their match radius).

    `primary` gives positions, shapes, point flags and its bands. `joined`: (spec, rows, primary key, key)
    catalogues sharing an identifier with the primary (Euclid's photometry companion by object_id, Gaia by
    gaia_id). `matched`: (spec, rows, radius [arcsec]) catalogues matched on the sky, each row to its nearest
    primary source (one to one, xmatcher); a spec with `pm` is moved to `epoch_yr` first. A joined or matched
    catalogue with parallax columns (Gaia) marks stars (`_astrometric_star`), rendered as points. Bands whose
    wavelength lies outside `lam_range_um` (those that bracket SPHEREx's 0.75-5 um) or that measure no
    source are left out (listed in meta). `pa_reference` (spec, rows, radius [arcsec]) with THETA_J2000 and
    ELLIPTICITY columns checks the primary's position-angle convention (`position_angle_check`) and fails
    closed when the other convention fits better."""
    import polars as pl

    spec, df = primary
    df = df.filter(pl.Series(_keep_mask(df, spec)))
    ra, dec = _num(df, spec.ra), _num(df, spec.dec)
    inside = ang_sep_deg(ra, dec, ra0, dec0) <= radius_deg
    df = df.filter(pl.Series(inside))
    ra, dec = ra[inside], dec[inside]
    n = ra.size
    sid = (
        df[spec.id].cast(pl.Int64, strict=False).fill_null(-1).to_numpy()
        if spec.id
        else np.arange(n, dtype=np.int64)
    )
    cov = shape_covariance(df, spec.shape) if spec.shape else np.zeros((n, 2, 2))
    is_point = _point_mask(df, spec) | (np.einsum("nii->n", cov) <= 0)
    is_star = np.zeros(n, bool)
    pa_check = None
    if pa_reference is not None and spec.shape and spec.shape.kind == "moments":
        rspec, rdf, rad = pa_reference
        m = match_one_to_one(ra, dec, _num(rdf, rspec.ra), _num(rdf, rspec.dec), rad)
        pa_check = position_angle_check(
            _num(df, spec.shape.cols[2])[m["left"]],
            _num(df, spec.shape.cols[1])[m["left"]],
            _num(rdf, "THETA_J2000")[m["right"]],
            _num(rdf, "ELLIPTICITY")[m["right"]],
        )
        pa_check["reference"] = rspec.name
        if pa_check.get("best", spec.shape.pa) != spec.shape.pa:
            raise ValueError(
                f"{spec.name} position angles follow {pa_check['best']}, not {spec.shape.pa}: {pa_check}"
            )
    meta: dict[str, Any] = {
        "radius_deg": radius_deg,
        "epoch_yr": epoch_yr,
        "lam_range_um": list(lam_range_um),
        "primary": {"name": spec.name, "rows": n, "spec": asdict(spec)},
        "joined": [],
        "matched": [],
        "bands_dropped": {},
        "position_angle_check": pa_check,
    }
    views: list[tuple[CatalogSpec, Any]] = [(spec, df)]
    for jspec, jdf, lkey, rkey in joined:
        v, ok = _joined_view(
            df, jdf.filter(pl.Series(_keep_mask(jdf, jspec))), lkey, rkey
        )
        views.append((jspec, v))
        rec = {
            "name": jspec.name,
            "rows": int(jdf.height),
            "key": [lkey, rkey],
            "matched": int(ok.sum()),
        }
        if "parallax" in v.columns:
            st = _astrometric_star(v, ok, star_snr)
            is_star |= st
            rec["stars"] = int(st.sum())
        meta["joined"].append({**rec, "spec": asdict(jspec)})
    for mspec, mdf, rad in matched:
        mdf = mdf.filter(pl.Series(_keep_mask(mdf, mspec)))
        mra, mdec = _num(mdf, mspec.ra), _num(mdf, mspec.dec)
        if mspec.pm:
            mra, mdec = propagate_pm(
                mra,
                mdec,
                _num(mdf, mspec.pm[0]),
                _num(mdf, mspec.pm[1]),
                epoch_yr - mspec.pm[2],
            )
        m = match_one_to_one(ra, dec, mra, mdec, rad)
        v, ok = _matched_view(df, mdf, m)
        views.append((mspec, v))
        rec = {
            "name": mspec.name,
            "rows": int(mdf.height),
            "matched": int(ok.sum()),
            "radius_arcsec": rad,
            "median_sep_arcsec": float(np.median(m["sep_arcsec"]))
            if m["left"].size
            else None,
            "matched_with_other_primaries_within": int((m["n_left_within"] > 1).sum()),
        }
        if "parallax" in v.columns:
            st = _astrometric_star(v, ok, star_snr)
            is_star |= st
            rec["stars"] = int(st.sum())
        meta["matched"].append({**rec, "spec": asdict(mspec)})
    is_point |= is_star
    names, lams, srcs, F, S = [], [], [], [], []
    for vspec, v in views:
        for b in vspec.bands:
            f, s = band_fluxes_ujy(v, b)
            seen = np.isfinite(f)
            lam = b.lam_um
            if b.lam_col and seen.any():
                lv = _num(v, b.lam_col)[seen] * b.lam_col_um
                lv = lv[np.isfinite(lv) & (lv > 0)]
                lam = float(np.median(lv)) if lv.size else lam
            if not seen.any():
                meta["bands_dropped"][b.name] = "no source measured"
                continue
            if not lam_range_um[0] <= lam <= lam_range_um[1]:
                meta["bands_dropped"][b.name] = f"{lam:.3f} um outside {lam_range_um}"
                continue
            (
                names.append(b.name),
                lams.append(lam),
                srcs.append(vspec.name),
                F.append(f),
                S.append(s),
            )
    order = np.argsort(lams, kind="stable")
    return Scene(
        ra0=ra0,
        dec0=dec0,
        ra=ra,
        dec=dec,
        source_id=sid.astype(np.int64),
        xy_arcsec=radec_to_tangent(ra, dec, ra0, dec0),
        cov_arcsec2=cov,
        is_point=is_point,
        is_star=is_star,
        flux_ujy=np.stack([F[i] for i in order], 1) if F else np.zeros((n, 0)),
        sigma_ujy=np.stack([S[i] for i in order], 1) if S else np.zeros((n, 0)),
        bands=[names[i] for i in order],
        lam_um=np.array([lams[i] for i in order], np.float64),
        band_source=[srcs[i] for i in order],
        meta=meta,
    )


class FluxPrior:
    """Every source's flux prior at any wavelength from its reference photometry (`Scene.free_fluxes`):
    linear in ln(lambda) between the two seen filters that bracket the wavelength, flat beyond the end ones,
    with variance from those filters' sigmas plus (delta x prediction)^2 for the interpolation itself
    (`spherex_sources.interpolation_error_fraction`). The rule of `spherex_sources.predicted_fluxes_and_variance`,
    vectorised over sources and wavelengths so a frame's whole neighbourhood is one call. A source no filter
    sees is free (mean 0, variance inf). Negative fluxes are clipped to zero, as there."""

    def __init__(self, free: dict[str, dict[str, Any]], delta: float):
        from spherex_sources import _filter_table

        self.x, self.F, self.S, self.seen = _filter_table(free)
        self.names = sorted(
            free, key=lambda g: free[g]["ln_lam"]
        )  # the columns' bands, as in _filter_table
        self.delta = float(delta)

    def __call__(
        self, idx: np.ndarray, lam_um: np.ndarray, *, chunk: int = 1 << 16
    ) -> tuple[np.ndarray, np.ndarray]:
        """(mean, var) of sources `idx` at wavelengths `lam_um` (one per source) [the fit's flux unit]."""
        idx = np.asarray(idx, np.int64)
        xq = np.log(np.asarray(lam_um, np.float64)).reshape(idx.shape)
        mean, var = np.zeros(idx.size), np.full(idx.size, np.inf)
        x, B = self.x, self.x.size
        ar = np.arange(B)
        for i in range(0, idx.size, chunk):
            sl = slice(i, i + chunk)
            n, q = idx[sl], xq[sl]
            sn = self.seen[n]
            below = sn & (x[None] < q[:, None])
            above = sn & (x[None] >= q[:, None])
            has_lo, has_hi = below.any(1), above.any(1)
            lo = np.where(has_lo, np.where(below, ar, -1).max(1), 0)
            hi = np.where(has_hi, np.where(above, ar, B).min(1), 0)
            Flo, Fhi = self.F[n, lo], self.F[n, hi]
            Slo, Shi = self.S[n, lo], self.S[n, hi]
            both = has_lo & has_hi
            t = np.where(both, (q - x[lo]) / np.where(both, x[hi] - x[lo], 1.0), 0.0)
            p = np.where(both, (1 - t) * Flo + t * Fhi, np.where(has_lo, Flo, Fhi))
            v = np.where(
                both,
                (1 - t) ** 2 * Slo**2 + t**2 * Shi**2,
                np.where(has_lo, Slo**2, Shi**2),
            )
            none = ~(has_lo | has_hi)
            mean[sl] = np.where(none, 0.0, p)
            var[sl] = np.where(none, np.inf, v + (self.delta * p) ** 2)
        return mean, var


def scene_summary(scene: Scene) -> dict[str, Any]:
    seen = np.isfinite(scene.flux_ujy)
    out = {
        "n_sources": scene.n,
        "n_point": int(scene.is_point.sum()),
        "n_star": int(scene.is_star.sum()),
        "bands": {},
        "meta": scene.meta,
    }
    for j, b in enumerate(scene.bands):
        f = scene.flux_ujy[seen[:, j], j]
        out["bands"][b] = {
            "lam_um": float(scene.lam_um[j]),
            "from": scene.band_source[j],
            "n_measured": int(seen[:, j].sum()),
            "ab_mag_quantiles_5_50_95": (
                (23.9 - 2.5 * np.log10(np.percentile(f[f > 0], [95, 50, 5]))).tolist()
                if (f > 0).sum()
                else None
            ),
            "n_brighter_than_ab_19_20_21_22": [
                int((f > 10 ** (-0.4 * (m - 23.9))).sum()) for m in (19, 20, 21, 22)
            ],
        }
    if len(scene.bands) >= 3:
        # the flux priors' interpolation error from these bands (A3; no SPHEREx pixel)
        from spherex_sources import interpolation_error_fraction

        ie = interpolation_error_fraction(scene.free_fluxes())
        out["interpolation_error"] = {
            k: ie[k] for k in ("delta", "n", "median_z2_at_zero") if k in ie
        }
    return out


# ====================================================================================== command line
def _parse_cat(s: str) -> tuple[str, str, str]:
    """NAME=PATH[@RADIUS_ARCSEC | :PRIMARY_KEY=KEY] -> (name, path, suffix)"""
    name, rest = s.split("=", 1)
    for sep in ("@", ":"):
        if sep in rest:
            path, _, suf = rest.rpartition(sep)
            if sep == ":" and "=" not in suf:
                continue
            return name, path, sep + suf
    return name, rest, ""


def load_spec(name: str, spec_json: str | None = None) -> CatalogSpec:
    if spec_json:
        d = json.loads(Path(spec_json).read_text())[name]
        bands = tuple(
            Band(**{**b, "total": tuple(b["total"]) if b.get("total") else None})
            for b in d.pop("bands", [])
        )
        shape = (
            Shape(**{**d["shape"], "cols": tuple(d["shape"]["cols"])})
            if d.get("shape")
            else None
        )
        d.pop("shape", None)
        point = (d["point"][0], tuple(d["point"][1])) if d.get("point") else None
        d.pop("point", None)
        pm = tuple(d.pop("pm")) if d.get("pm") else None
        d.pop("pm", None)
        return CatalogSpec(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()},
            bands=bands,
            shape=shape,
            point=point,
            pm=pm,
        )
    if name not in PRESETS:
        raise KeyError(f"no preset {name!r} (have {sorted(PRESETS)}); give --specs")
    return PRESETS[name]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    ap.add_argument("--radius", type=float, required=True, help="deg")
    ap.add_argument(
        "--primary", required=True, help="NAME=HATS_PATH (a preset or a --specs entry)"
    )
    ap.add_argument(
        "--joined",
        action="append",
        default=[],
        help="NAME=HATS_PATH:PRIMARY_KEY=KEY (same identifier)",
    )
    ap.add_argument(
        "--matched",
        action="append",
        default=[],
        help="NAME=HATS_PATH@MATCH_RADIUS_ARCSEC",
    )
    ap.add_argument(
        "--pa-reference",
        default="",
        help="NAME=HATS_PATH@RADIUS: catalogue with THETA_J2000 to check the position-angle convention",
    )
    ap.add_argument(
        "--specs",
        default=None,
        help="JSON {name: CatalogSpec fields} beside the presets",
    )
    ap.add_argument(
        "--epoch",
        type=float,
        default=2025.5,
        help="epoch moving sources are moved to [yr]",
    )
    ap.add_argument("--star-snr", type=float, default=5.0)
    ap.add_argument("--lam-range", type=float, nargs=2, default=(0.6, 6.0), help="um")
    ap.add_argument(
        "--out", required=True, help="scene .npz (a .json summary is written beside it)"
    )
    a = ap.parse_args(argv)
    t0 = time.perf_counter()

    def read(
        name: str, path: str, margin_arcsec: float, also: list[str] = ()
    ) -> tuple[CatalogSpec, Any]:
        spec = load_spec(name, a.specs)
        have = hats_columns(path)
        require_columns(spec, list(have) + list(also))
        cols = [c for c in spec.columns() if c in set(have)]
        df = read_hats_disc(
            path,
            cols,
            spec.ra,
            spec.dec,
            a.ra,
            a.dec,
            a.radius + margin_arcsec / 3600.0,
        )
        print(
            f'[scene] {name}: {df.height} rows within {a.radius:g} deg (+{margin_arcsec:g}")',
            flush=True,
        )
        return spec, df

    pname, ppath, _ = _parse_cat(a.primary)
    prim = read(pname, ppath, 0.0)
    joined, matched = [], []
    for s in a.joined:
        n, p, suf = _parse_cat(s)
        if not suf.startswith(":"):
            raise SystemExit(f"--joined {s}: give NAME=PATH:PRIMARY_KEY=KEY")
        lk, rk = suf[1:].split("=", 1)
        # 10" margin: ids, not positions, join; a moving star's catalogue position may sit outside the disc
        joined.append((*read(n, p, 10.0, also=prim[1].columns), lk, rk))
    for s in a.matched:
        n, p, suf = _parse_cat(s)
        r = float(suf[1:]) if suf.startswith("@") else 1.0
        matched.append((*read(n, p, r + 10.0), r))
    pa_ref = None
    if a.pa_reference:
        n, p, suf = _parse_cat(a.pa_reference)
        r = float(suf[1:]) if suf.startswith("@") else 0.5
        pa_ref = (*read(n, p, r), r)
    scene = build_scene(
        a.ra,
        a.dec,
        a.radius,
        prim,
        joined,
        matched,
        pa_reference=pa_ref,
        epoch_yr=a.epoch,
        star_snr=a.star_snr,
        lam_range_um=tuple(a.lam_range),
    )
    scene.meta["paths"] = {"primary": ppath, "joined": a.joined, "matched": a.matched}
    scene.save(a.out)
    summ = scene_summary(scene)
    summ["seconds"] = round(time.perf_counter() - t0, 1)
    Path(a.out).with_suffix(".json").write_text(json.dumps(summ, indent=1, default=str))
    for b, d in summ["bands"].items():
        print(
            f"[scene] {b:>22s} {d['lam_um']:.3f} um from {d['from']}: {d['n_measured']} measured, AB 5/50/95% "
            f"{d['ab_mag_quantiles_5_50_95']}",
            flush=True,
        )
    print(f"[scene] bands left out: {scene.meta['bands_dropped']}", flush=True)
    print(f"[scene] position angles: {scene.meta['position_angle_check']}", flush=True)
    print(
        f"[scene] flux-prior interpolation error: {summ.get('interpolation_error')}",
        flush=True,
    )
    print(
        f"[scene] {scene.n} sources ({summ['n_point']} points, {summ['n_star']} stars) -> {a.out} "
        f"({summ['seconds']} s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
