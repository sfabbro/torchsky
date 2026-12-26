"""Match fitted atoms to an external spectroscopic-redshift table with xmatcher (Stage S2 scoring).

Atoms live on the gnomonic tangent plane about (ra0, dec0) in arcsec (`TorchskyTangentWCS.pixel_to_sky`); they
are put back on the sky with the same projection and matched with `xmatcher.CrossMatch` (sky matcher, best
counterpart per atom, then one atom per spectroscopic object). The truth table is the NED JSON of the Stage S2
runs (`objects`: `z` and either `ra`/`dec` in degrees or `x_arcsec`/`y_arcsec` on the same tangent plane).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi


def sky_match_options(matches: str) -> dict[str, Any]:
    """xmatcher options of a plain angular-separation match that keeps matched rows only (`matches` "best" or
    "all" per source of catalogue 1), in the installed version's names: 0.8 renamed find, matcher and
    join_type to matches, match_method and keep_rows."""
    import re

    import xmatcher

    if tuple(int(v) for v in re.findall(r"\d+", xmatcher.__version__)[:2]) >= (0, 8):
        return {
            "match_method": "angular-separation",
            "matches": matches,
            "keep_rows": "matched",
            "engine": "fast",
        }
    return {"matcher": "sky", "find": matches, "join_type": "1and2", "engine": "fast"}


def tangent_to_radec(
    xy_arcsec: np.ndarray, ra0_deg: float, dec0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse gnomonic projection (same formulas as `TorchskyTangentWCS._gnomonic_rad_to_world`)."""
    xi = np.asarray(xy_arcsec[:, 0], np.float64) / ARCSEC_PER_RAD
    eta = np.asarray(xy_arcsec[:, 1], np.float64) / ARCSEC_PER_RAD
    ra_c, dec_c = math.radians(ra0_deg), math.radians(dec0_deg)
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sc, cc = np.sin(c), np.cos(c)
    sinc = np.where(rho > 1e-12, sc / np.where(rho > 1e-12, rho, 1.0), 1.0)
    dec = np.arcsin(
        np.clip(cc * math.sin(dec_c) + eta * sinc * math.cos(dec_c), -1.0, 1.0)
    )
    ra = ra_c + np.arctan2(
        xi * sinc, cc * math.cos(dec_c) - eta * sinc * math.sin(dec_c)
    )
    return np.degrees(ra) % 360.0, np.degrees(dec)


def truth_radec(
    truth: dict[str, Any], ra0_deg: float, dec0_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    objs = truth.get("objects", [])
    z = np.array([float(o["z"]) for o in objs], np.float64)
    if objs and all("ra" in o and "dec" in o for o in objs):
        ra = np.array([float(o["ra"]) for o in objs])
        dec = np.array([float(o["dec"]) for o in objs])
    else:
        xy = np.array(
            [[float(o["x_arcsec"]), float(o["y_arcsec"])] for o in objs], np.float64
        ).reshape(-1, 2)
        ra, dec = tangent_to_radec(xy, ra0_deg, dec0_deg)
    return ra, dec, z


def match_atoms_to_specz(
    atoms_xy_arcsec: np.ndarray,
    truth: dict[str, Any],
    *,
    ra0_deg: float,
    dec0_deg: float,
    radius_arcsec: float = 0.8,
) -> dict[int, dict[str, float]]:
    """Return {atom index: {"z_spec", "sep_arcsec", "obj"}}, one atom per spectroscopic object (nearest wins)."""
    import polars as pl
    from xmatcher import CrossMatch

    ra_a, dec_a = tangent_to_radec(
        np.asarray(atoms_xy_arcsec, np.float64), ra0_deg, dec0_deg
    )
    ra_t, dec_t, z_t = truth_radec(truth, ra0_deg, dec0_deg)
    if ra_a.size == 0 or ra_t.size == 0:
        return {}
    left = pl.DataFrame(
        {"atom_idx": np.arange(ra_a.size), "ra_atom": ra_a, "dec_atom": dec_a}
    )
    right = pl.DataFrame(
        {
            "obj_idx": np.arange(ra_t.size),
            "ra_obj": ra_t,
            "dec_obj": dec_t,
            "z_spec": z_t,
        }
    )
    m = CrossMatch().crossmatch(
        left,
        right,
        radius_arcsec=radius_arcsec,
        **sky_match_options("best"),
        ra_column_1="ra_atom",
        dec_column_1="dec_atom",
        ra_column_2="ra_obj",
        dec_column_2="dec_obj",
    )
    out: dict[int, dict[str, float]] = {}
    if m is None or m.height == 0:
        return out
    m = m.sort("sep_arcsec").unique(
        subset=["obj_idx"], keep="first", maintain_order=True
    )
    for row in m.iter_rows(named=True):
        out[int(row["atom_idx"])] = {
            "z_spec": float(row["z_spec"]),
            "sep_arcsec": float(row["sep_arcsec"]),
            "obj": int(row["obj_idx"]),
        }
    return out


def redshift_scores(
    z_hat: dict[int, float],
    matches: dict[int, dict[str, float]],
    *,
    z_cluster: float = 0.39,
) -> dict[str, Any]:
    """Signed bias, NMAD and outlier fraction of dz/(1+z_spec) over matched galaxies (z_spec > 0.05) and over
    cluster members (|z_spec - z_cluster| < 0.02)."""

    def stats(ids: list[int]) -> dict[str, Any]:
        if not ids:
            return {"n": 0}
        d = np.array(
            [
                (z_hat[i] - matches[i]["z_spec"]) / (1.0 + matches[i]["z_spec"])
                for i in ids
            ]
        )
        return {
            "n": int(d.size),
            "median_dz": float(np.median(d)),
            "nmad": float(1.4826 * np.median(np.abs(d - np.median(d)))),
            "median_abs_dz": float(np.median(np.abs(d))),
            "outlier_frac_0p15": float(np.mean(np.abs(d) > 0.15)),
        }

    ids = [i for i in matches if i in z_hat]
    gal = [i for i in ids if matches[i]["z_spec"] > 0.05]
    clu = [i for i in gal if abs(matches[i]["z_spec"] - z_cluster) < 0.02]
    return {
        "galaxies": stats(gal),
        "cluster": stats(clu),
        "per_atom": [
            {"atom": i, "z_hat": float(z_hat[i]), **matches[i]} for i in sorted(ids)
        ],
    }


def redshift_interval_scores(
    quantiles: dict[int, tuple[float, float, float, float, float]],
    matches: dict[int, dict[str, float]],
    *,
    z_cluster: float = 0.39,
) -> dict[str, Any]:
    """How honest each atom's redshift interval is against spec-z, over matched galaxies and cluster members
    (as `redshift_scores`). `quantiles[i]` is atom i's posterior (2.5, 16, 50, 84, 97.5)% points.

    coverage_68 / coverage_95: share of spec-z inside the 16-84% / 2.5-97.5% interval (0.68 / 0.95 when the
    intervals are right); median_sigma: median half-width of the 16-84% interval over (1 + z_spec);
    pull_nmad: NMAD of (median - z_spec) / half-width (about 1 when right)."""

    def stats(ids: list[int]) -> dict[str, Any]:
        if not ids:
            return {"n": 0}
        q = np.array([quantiles[i] for i in ids], np.float64)
        zs = np.array([matches[i]["z_spec"] for i in ids], np.float64)
        sig = 0.5 * (q[:, 3] - q[:, 1])
        pull = (q[:, 2] - zs) / np.maximum(sig, 1e-6)
        return {
            "n": int(zs.size),
            "coverage_68": float(np.mean((q[:, 1] <= zs) & (zs <= q[:, 3]))),
            "coverage_95": float(np.mean((q[:, 0] <= zs) & (zs <= q[:, 4]))),
            "median_sigma": float(np.median(sig / (1.0 + zs))),
            "pull_nmad": float(1.4826 * np.median(np.abs(pull - np.median(pull)))),
        }

    ids = [i for i in matches if i in quantiles]
    gal = [i for i in ids if matches[i]["z_spec"] > 0.05]
    clu = [i for i in gal if abs(matches[i]["z_spec"] - z_cluster) < 0.02]
    return {
        "galaxies": stats(gal),
        "cluster": stats(clu),
        "per_atom": [
            {
                "atom": i,
                "z_spec": float(matches[i]["z_spec"]),
                "q": [float(v) for v in quantiles[i]],
            }
            for i in sorted(ids)
        ],
    }
