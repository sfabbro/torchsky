"""Spectroscopic redshifts for the redshift probe, from HATS catalogues (zensus), read only
where they touch a region's coadds. Labels: the launcher reads them at the probe step only.

A HATS catalogue is a directory of Parquet partitions, one per HEALPix pixel (NESTED) at
the partition's order: `dataset/Norder=<k>/Dir=<d>/Npix=<n>.parquet` (a file, or a
directory of files). Its `properties` file names the ra and dec columns (`hats_col_ra`,
`hats_col_dec`). Only the partitions whose pixel can overlap the disc around the region's
tangent point that holds every coadd corner are read (an inclusive disc query at each
order present), only the asked columns, and only rows that fall on a coadd are kept
(exact WCS, detector bounds).

Several catalogues can be stacked with a set index (`specz_set`: 0 for the first, 1 for the
next, ...), e.g. zensus `merged_specz` and `merged_specz_holdout`, which come from disjoint
surveys: the probe fits on one set and scores the other as an independent test.

Published photometric redshifts (e.g. the CLAUDS LePhare and Phosphoros catalogues) can be
attached to those objects as references for the probe, never as inputs. The match is
xmatcher's (angular separation, best counterpart per spec-z object, left join, its exact
declination-zone engine): the catalogue row nearest each spec-z position within the radius
gives `pz_<name>` and, when the catalogue has them, `pz_<name>_lo`/`_hi` (its 68 % interval)
and `pz_<name>_sep`. Only the asked columns of the catalogue are read (torchfits), and only
rows near the spec-z objects are handed to the matcher. The chance-match rate is measured by
repeating the match from positions shifted by `shift_arcsec` in four directions (far beyond
the radius, small beside the field, so the catalogue density is the same).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ssl_regions import ARCSEC_PER_RAD, radec_to_tangent

_PART = re.compile(r"Norder=(\d+)[/\\]Dir=\d+[/\\]Npix=(\d+)(?:\.parquet)?$")


def hats_properties(root: str | Path) -> dict[str, str]:
    """`hats.properties` (hats >= 0.12) or `properties` (key=value lines) of a HATS
    catalogue, or the older catalog_info.json."""
    root = Path(root)
    p = next(
        (root / n for n in ("hats.properties", "properties") if (root / n).exists()),
        None,
    )
    if p is not None:
        out = {}
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip()
        return out
    j = root / "catalog_info.json"
    if j.exists():
        d = json.loads(j.read_text())
        return {
            "hats_col_ra": str(d.get("ra_column", "")),
            "hats_col_dec": str(d.get("dec_column", "")),
            **{k: str(v) for k, v in d.items()},
        }
    return {}


def hats_partitions(root: str | Path) -> list[tuple[int, int, Path]]:
    """(order, pixel, path) of every partition under `root` (or `root/dataset`)."""
    root = Path(root)
    base = root / "dataset" if (root / "dataset").is_dir() else root
    out = []
    for p in base.glob("Norder=*/Dir=*/Npix=*"):
        m = _PART.search(str(p.relative_to(base)))
        if m and (p.is_dir() or p.suffix == ".parquet"):
            out.append((int(m.group(1)), int(m.group(2)), p))
    if not out:
        raise ValueError(f"{root}: no HATS partitions (Norder=*/Dir=*/Npix=*)")
    return sorted(out)


def region_disc(views: list[Any]) -> float:
    """Angular radius [rad] around the tangent point holding every coadd corner (the gnomonic
    distance rho maps to the angle atan(rho))."""
    cs = np.concatenate([np.asarray(v.corners_sky) for v in views])
    rho = float(np.hypot(cs[:, 0], cs[:, 1]).max()) / ARCSEC_PER_RAD
    return math.atan(rho)


def partitions_touching(
    parts: list[tuple[int, int, Path]], ra0_deg: float, dec0_deg: float, radius: float
) -> list[Path]:
    from torchsky.sphere.healpix import query_disc

    a, d = math.radians(ra0_deg), math.radians(dec0_deg)
    vec = torch.tensor(
        [math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)],
        dtype=torch.float64,
    )
    hit: dict[int, set[int]] = {}
    for k in sorted({o for o, _, _ in parts}):
        got = query_disc(1 << k, vec, min(radius, math.pi), inclusive=True, nest=True)
        hit[k] = set(int(x) for x in got.cpu().numpy())
    return [p for k, n, p in parts if n in hit[k]]


def _schema_names(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    f = next(iter(sorted(path.glob("*.parquet")))) if path.is_dir() else path
    return list(pq.ParquetFile(f).schema_arrow.names)


def hats_columns(root: str | Path, columns: list[str]) -> tuple[str, str, list[str]]:
    """The ra and dec columns of a HATS catalogue (from its properties, else `ra`/`dec`) and
    its schema, read from one partition's metadata; fails closed, listing the schema, when
    any of them or of `columns` is missing."""
    props = hats_properties(root)
    names = _schema_names(hats_partitions(root)[0][2])
    ra_c = props.get("hats_col_ra") or ("ra" if "ra" in names else "")
    dec_c = props.get("hats_col_dec") or ("dec" if "dec" in names else "")
    missing = [c for c in [ra_c, dec_c, *columns] if not c or c not in names]
    if missing:
        raise ValueError(
            f"{root}: columns {missing} not found; ra/dec from properties "
            f"({ra_c!r}, {dec_c!r}); schema: {names}"
        )
    return ra_c, dec_c, names


def extract_specz(
    catalogues: list[tuple[str, str | Path]],
    views: list[Any],
    ra0_deg: float,
    dec0_deg: float,
    columns: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Rows of each catalogue that fall on a coadd of `views`: `ra`, `dec`, the asked
    columns and `specz_set` (the catalogue's index). Fails closed, listing the schema, when
    a column is missing."""
    import pyarrow.parquet as pq

    radius = region_disc(views)
    out: dict[str, list[np.ndarray]] = {
        c: [] for c in ["ra", "dec", *columns, "specz_set"]
    }
    rep: dict[str, Any] = {"radius_deg": math.degrees(radius), "catalogues": {}}
    lo = np.concatenate([np.asarray(v.corners_sky).min(0)[None] for v in views])
    hi = np.concatenate([np.asarray(v.corners_sky).max(0)[None] for v in views])
    for s, (name, root) in enumerate(catalogues):
        ra_c, dec_c, names = hats_columns(root, columns)
        parts = hats_partitions(root)
        use = partitions_touching(parts, ra0_deg, dec0_deg, radius)
        n_read = 0
        n_kept = 0
        for p in use:
            t = pq.read_table(p, columns=[ra_c, dec_c, *columns])
            ra = np.asarray(t.column(ra_c).to_numpy(zero_copy_only=False), float)
            dec = np.asarray(t.column(dec_c).to_numpy(zero_copy_only=False), float)
            n_read += len(ra)
            r = radec_to_tangent(ra, dec, ra0_deg, dec0_deg)
            fin = np.all(np.isfinite(r), axis=1)
            on = np.zeros(len(ra), bool)
            for j, v in enumerate(views):
                bb = fin & np.all((r >= lo[j]) & (r <= hi[j]), axis=1) & ~on
                m = np.flatnonzero(bb)
                if len(m):
                    on[m[v.contains(r[m])]] = True
            k = np.flatnonzero(on)
            n_kept += len(k)
            out["ra"].append(ra[k])
            out["dec"].append(dec[k])
            for c in columns:
                out[c].append(np.asarray(t.column(c).to_numpy(zero_copy_only=False))[k])
            out["specz_set"].append(np.full(len(k), s, dtype=np.int64))
        rep["catalogues"][name] = {
            "path": str(root),
            "set": s,
            "ra_col": ra_c,
            "dec_col": dec_c,
            "schema": names,
            "partitions": len(parts),
            "partitions_read": len(use),
            "rows_read": n_read,
            "rows_on_coadds": n_kept,
        }
    cols = {c: np.concatenate(v) if v else np.zeros(0) for c, v in out.items()}
    return cols, rep


def write_specz(cols: dict[str, np.ndarray], path: str | Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({c: np.asarray(v) for c, v in cols.items()}), path)
    return path


# ------------------------------------------------------------------------------------------
# Photometric-redshift catalogues as references


@dataclass(frozen=True)
class PhotozSpec:
    """One photo-z column of a FITS (`hdu`) or Parquet table: `z` (point estimate) and
    optionally `lo`, `hi` (its 68 % interval)."""

    name: str
    path: str
    z: str
    lo: str = ""
    hi: str = ""
    ra: str = "RA"
    dec: str = "DEC"
    hdu: int = 1

    def columns(self) -> list[str]:
        return [c for c in (self.ra, self.dec, self.z, self.lo, self.hi) if c]


def parse_photoz(spec: str) -> PhotozSpec:
    """`name=N,path=P,z=COL[,lo=COL,hi=COL,ra=COL,dec=COL,hdu=K]`."""
    kv: dict[str, str] = {}
    for part in spec.split(","):
        k, eq, v = part.partition("=")
        if not eq or not k.strip():
            raise ValueError(f"photo-z spec {spec!r}: {part!r} is not key=value")
        kv[k.strip()] = v.strip()
    unknown = set(kv) - set(PhotozSpec.__dataclass_fields__)
    missing = {"name", "path", "z"} - set(kv)
    if unknown or missing:
        raise ValueError(
            f"photo-z spec {spec!r}: unknown keys {sorted(unknown)}, missing {sorted(missing)}"
        )
    if bool(kv.get("lo")) != bool(kv.get("hi")):
        raise ValueError(f"photo-z spec {spec!r}: give both lo and hi, or neither")
    if not re.fullmatch(r"\w+", kv["name"]):
        raise ValueError(
            f"photo-z spec {spec!r}: name must be a word (column pz_<name>)"
        )
    return PhotozSpec(**{**kv, "hdu": int(kv.get("hdu", 1))})  # type: ignore[arg-type]


def localize_photoz(text: str, cache) -> str:
    """The photo-z specs `text` (separated by ';', as the launcher's PHOTOZ) with every vault
    path (`path=vos:...`) replaced by a local copy, `cache.local(uri)` (each file fetched
    once). The CLAUDS release catalogues moved from /arc/projects/ots/clauds to the vault
    (vos:clauds/desprez/PublicRelease, found 8 Dec 2026)."""
    out = []
    for spec in text.split(";"):
        if not spec.strip():
            continue
        parts = []
        for part in spec.split(","):
            k, eq, v = part.partition("=")
            if eq and k.strip() == "path" and v.strip().startswith("vos:"):
                part = f"{k}={cache.local(v.strip())}"
            parts.append(part)
        out.append(",".join(parts))
    return ";".join(out)


def fits_records_complete(path: str) -> None:
    """A light completeness check for large FITS tables: a whole number of 2880-byte
    records and a readable header of every HDU (not the full read of
    `ssl_coadds.check_fits_complete`, which would load a 7 GB catalogue)."""
    import os

    import torchfits

    size = os.path.getsize(path)
    if size == 0 or size % 2880:
        raise ValueError(f"{path}: {size} bytes is not a whole number of FITS records")
    for i in range(torchfits.read_num_hdus(path)):
        torchfits.read_hdu_type(path, i)


def table_columns(path: str | Path, hdu: int = 1) -> list[str]:
    """Column names of a Parquet, CSV or FITS table (FITS: the HDU's header only)."""
    low = str(path).lower()
    if low.endswith((".parquet", ".pq")):
        return _schema_names(Path(path))
    if low.endswith((".csv", ".csv.gz", ".txt")):
        import pyarrow.csv as pcsv

        return list(pcsv.open_csv(str(path)).schema.names)
    if low.endswith((".fits", ".fit", ".fits.gz", ".fz")):
        import torchfits

        return list(torchfits.read_colnames(str(path), hdu))
    raise ValueError(f"{path}: unknown table format (parquet, csv or fits)")


def check_photoz(specs: list[PhotozSpec]) -> dict[str, Any]:
    """Every file exists and has every asked column; fails closed listing the columns."""
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"photo-z names repeat: {names}")
    rep: dict[str, Any] = {}
    seen: dict[tuple[str, int], list[str]] = {}
    for s in specs:
        if not Path(s.path).exists():
            raise ValueError(f"photo-z {s.name}: no file {s.path}")
        key = (s.path, s.hdu)
        if key not in seen:
            seen[key] = table_columns(s.path, s.hdu)
        have = seen[key]
        missing = [c for c in s.columns() if c not in have]
        if missing:
            raise ValueError(
                f"photo-z {s.name}: columns {missing} not in {s.path} (hdu {s.hdu}); "
                f"columns: {have}"
            )
        rep[s.name] = {"path": s.path, "hdu": s.hdu, "columns": s.columns()}
    return rep


def read_columns(
    path: str | Path, hdu: int, columns: list[str]
) -> dict[str, np.ndarray]:
    """Only `columns` of a Parquet, CSV or FITS table (FITS through torchfits), as float64."""
    from ssl_embed import read_table

    t = read_table(str(path), columns, hdu=hdu)
    return {c: np.asarray(t[c], dtype=np.float64) for c in columns}


def xmatch_best(
    ra1: np.ndarray,
    dec1: np.ndarray,
    ra2: np.ndarray,
    dec2: np.ndarray,
    radius_arcsec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """For each row of catalogue 1, the row of catalogue 2 nearest within `radius_arcsec`
    (-1 where none) and the separation [arcsec] (inf where none), by xmatcher: angular
    separation, `matches="best"` (per row of catalogue 1), every row of catalogue 1 kept, `fast` engine."""
    try:
        import polars as pl
        from xmatcher import CrossMatch
    except ImportError as e:  # fail closed: the match is xmatcher's
        raise RuntimeError(
            f"photo-z matching needs xmatcher (pip install 'xmatcher>=0.8.0'): {e}"
        )
    left = pl.DataFrame(
        {
            "_row1": np.arange(len(ra1), dtype=np.int64),
            "_ra1": np.asarray(ra1, dtype=np.float64),
            "_dec1": np.asarray(dec1, dtype=np.float64),
        }
    )
    right = pl.DataFrame(
        {
            "_row2": np.arange(len(ra2), dtype=np.int64),
            "_ra2": np.asarray(ra2, dtype=np.float64),
            "_dec2": np.asarray(dec2, dtype=np.float64),
        }
    )
    m = CrossMatch().crossmatch(
        left,
        right,
        radius_arcsec=radius_arcsec,
        match_method="angular-separation",
        matches="best",
        keep_rows="all-from-1",
        engine="fast",
        ra_column_1="_ra1",
        dec_column_1="_dec1",
        ra_column_2="_ra2",
        dec_column_2="_dec2",
    )
    r1 = m["_row1"].to_numpy()
    if len(np.unique(r1)) != len(r1) or len(r1) != len(ra1):
        raise RuntimeError("xmatcher best match did not return one row per object")
    j = np.full(len(ra1), -1, dtype=np.int64)
    sep = np.full(len(ra1), np.inf)
    r2 = m["_row2"].to_numpy(allow_copy=True)
    s = m["sep_arcsec"].to_numpy(allow_copy=True)
    hit = ~m["_row2"].is_null().to_numpy()
    j[r1[hit]] = np.asarray(r2[hit], dtype=np.int64)
    sep[r1[hit]] = np.asarray(s[hit], dtype=np.float64)
    return j, sep


def _shifted(ra: np.ndarray, dec: np.ndarray, shift_arcsec: float):
    """The positions moved by `shift_arcsec` north, south, east and west."""
    d = shift_arcsec / 3600.0
    c = np.cos(np.radians(dec))
    return [
        (ra, np.clip(dec + d, -90.0, 90.0)),
        (ra, np.clip(dec - d, -90.0, 90.0)),
        (np.mod(ra + d / c, 360.0), dec),
        (np.mod(ra - d / c, 360.0), dec),
    ]


def match_photoz(
    ra: np.ndarray,
    dec: np.ndarray,
    specs: list[PhotozSpec],
    ra0_deg: float,
    dec0_deg: float,
    *,
    radius_arcsec: float = 1.0,
    shift_arcsec: float = 30.0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Photo-z of the nearest catalogue row within `radius_arcsec` of each position (NaN
    where none, or where the value is not a redshift: non-finite or negative)."""
    check_photoz(specs)
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    n = len(ra)
    out: dict[str, np.ndarray] = {}
    rep: dict[str, Any] = {
        "radius_arcsec": radius_arcsec,
        "shift_arcsec": shift_arcsec,
        "n_positions": int(n),
        "catalogues": {},
    }
    r = radec_to_tangent(ra, dec, ra0_deg, dec0_deg)
    pad = radius_arcsec + shift_arcsec + 1.0
    lo_b, hi_b = (r.min(0) - pad, r.max(0) + pad) if n else (np.zeros(2), np.zeros(2))
    groups: dict[tuple[str, int], list[PhotozSpec]] = {}
    for s in specs:
        groups.setdefault((s.path, s.hdu), []).append(s)
    for (path, hdu), ss in groups.items():
        cols = sorted({c for s in ss for c in s.columns()})
        t = read_columns(path, hdu, cols)
        n_rows = len(t[cols[0]])
        for s in ss:
            rc = radec_to_tangent(t[s.ra], t[s.dec], ra0_deg, dec0_deg)
            near = np.flatnonzero(
                np.all(np.isfinite(rc), axis=1)
                & np.all((rc >= lo_b) & (rc <= hi_b), axis=1)
            )
            cra, cdec = t[s.ra][near], t[s.dec][near]

            def nearest(a, b):
                return xmatch_best(a, b, cra, cdec, radius_arcsec)

            j, sep = (
                nearest(ra, dec)
                if n and len(near)
                else (np.full(n, -1), np.full(n, np.inf))
            )
            hit = j >= 0
            rows = near[np.where(hit, j, 0)]
            zp = np.where(hit, t[s.z][rows], np.nan)
            ok = np.isfinite(zp) & (zp >= 0.0)
            out[f"pz_{s.name}"] = np.where(ok, zp, np.nan)
            out[f"pz_{s.name}_sep"] = np.where(hit, sep, np.nan)
            n_iv = 0
            if s.lo:
                lo = np.where(ok, t[s.lo][rows], np.nan)
                hi = np.where(ok, t[s.hi][rows], np.nan)
                iv = np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
                out[f"pz_{s.name}_lo"] = np.where(iv, lo, np.nan)
                out[f"pz_{s.name}_hi"] = np.where(iv, hi, np.nan)
                n_iv = int(iv.sum())
            chance = []
            if n and len(near):
                for a, b in _shifted(ra, dec, shift_arcsec):
                    chance.append(float(np.mean(nearest(a, b)[0] >= 0)))
            sh = sep[hit]
            rep["catalogues"][s.name] = {
                **vars(s),
                "rows": int(n_rows),
                "rows_near": int(len(near)),
                "matched": int(hit.sum()),
                "matched_frac": float(hit.mean()) if n else float("nan"),
                "valid_z": int(ok.sum()),
                "invalid_z": int((hit & ~ok).sum()),
                "valid_interval": n_iv,
                "chance_frac": float(np.mean(chance)) if chance else float("nan"),
                "sep_arcsec_q50_q90_q99": np.percentile(sh, [50, 90, 99]).tolist()
                if len(sh)
                else [],
            }
    return out, rep
