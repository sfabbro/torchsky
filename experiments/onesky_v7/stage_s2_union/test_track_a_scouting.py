"""Tests of the track A scouting scripts: zensus spec-z counts per field on a synthetic HATS catalogue, and the
SPHEREx PSF size measures on Gaussian kernels."""

from __future__ import annotations

import json
import math
import os
import subprocess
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

from spherex_psf_audit import kernel_size  # noqa: E402
from zensus_field_counts import ang_sep_deg, disc_pixels, partition_files  # noqa: E402

pl = pytest.importorskip("polars")


def _gauss_kernel(sigma_x: float, sigma_y: float, o: int, half: int = 8) -> np.ndarray:
    c = np.arange(-half * o, half * o + 1) / o
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return np.exp(-0.5 * (xx**2 / sigma_x**2 + yy**2 / sigma_y**2))


def test_kernel_size_of_a_gaussian():
    k = kernel_size(_gauss_kernel(0.9, 0.6, 5), 5)
    assert k["var_x"] == pytest.approx(0.81, rel=1e-3)
    assert k["var_y"] == pytest.approx(0.36, rel=1e-3)
    assert abs(k["cov_xy"]) < 1e-9
    # half-maximum area of an elliptical Gaussian: pi * 2 ln 2 * sx * sy
    assert k["fwhm_area"] == pytest.approx(
        2.0 * math.sqrt(2 * math.log(2) * 0.9 * 0.6), rel=0.02
    )
    # 50 % encircled energy of a circular Gaussian: sigma sqrt(2 ln 2)
    kc = kernel_size(_gauss_kernel(0.8, 0.8, 10), 10)
    assert kc["r50"] == pytest.approx(0.8 * math.sqrt(2 * math.log(2)), abs=0.02)


def _write_hats(
    root: Path, order: int, ra: np.ndarray, dec: np.ndarray, cols: dict[str, np.ndarray]
) -> None:
    from torchsky.sphere.healpix import ang2pix_nested

    pix = ang2pix_nested(2**order, torch.as_tensor(ra), torch.as_tensor(dec)).numpy()
    df = pl.DataFrame({"ra": ra, "dec": dec, **cols, "_pix": pix})
    for p in np.unique(pix):
        d = root / "dataset" / f"Norder={order}" / f"Dir={(int(p) // 10000) * 10000}"
        d.mkdir(parents=True, exist_ok=True)
        df.filter(pl.col("_pix") == int(p)).drop("_pix").write_parquet(
            d / f"Npix={int(p)}.parquet"
        )


def test_disc_pixels_hold_every_row_of_the_disc(tmp_path):
    rng = np.random.default_rng(1)
    ra0, dec0, r = 270.0, 66.56, 3.0
    # rows uniform on a cap around the field (cos theta uniform)
    u = rng.uniform(math.cos(math.radians(4.0)), 1.0, 20000)
    th, ph = np.arccos(u), rng.uniform(0, 2 * np.pi, u.size)
    # rotate the cap from the pole to (ra0, dec0)
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    a0, d0 = math.radians(ra0), math.radians(dec0)
    z = np.array(
        [math.cos(d0) * math.cos(a0), math.cos(d0) * math.sin(a0), math.sin(d0)]
    )
    e = np.array([-math.sin(a0), math.cos(a0), 0.0])
    n = np.cross(z, e)
    w = v[:, :1] * e + v[:, 1:2] * n + v[:, 2:] * z
    ra = np.degrees(np.arctan2(w[:, 1], w[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(w[:, 2], -1, 1)))
    _write_hats(tmp_path, 5, ra, dec, {"zspec": rng.uniform(0, 1, u.size)})
    pix = disc_pixels(5, ra0, dec0, r)
    files = [f for p in pix for f in partition_files(str(tmp_path), 5, p)]
    got = pl.concat([pl.read_parquet(f) for f in files])
    sep_all = ang_sep_deg(ra, dec, ra0, dec0)
    sep_got = ang_sep_deg(got["ra"].to_numpy(), got["dec"].to_numpy(), ra0, dec0)
    assert int((sep_got <= r).sum()) == int((sep_all <= r).sum()) > 1000


def test_zensus_field_counts_end_to_end(tmp_path):
    rng = np.random.default_rng(2)
    ra0, dec0 = 150.1191, 2.2058
    n = 4000
    ra = ra0 + rng.uniform(-2, 2, n) / math.cos(math.radians(dec0))
    dec = dec0 + rng.uniform(-2, 2, n)
    zspec = np.where(rng.uniform(size=n) < 0.5, rng.uniform(0.0, 2.0, n), np.nan)
    wspec = np.where(np.isfinite(zspec), rng.uniform(0.5, 1.0, n), np.nan)
    pstr = rng.uniform(0, 1, n)
    zphot = rng.uniform(0, 3, n)
    ref = np.array(["DESI", "zCOSMOS", "Gaia"])[rng.integers(0, 3, n)]
    _write_hats(
        tmp_path / "cat",
        5,
        ra,
        dec,
        {
            "zspec": zspec,
            "wspec": wspec,
            "prob_str": pstr,
            "prob_gal": 1 - pstr,
            "zphot": zphot,
            "ref": ref,
        },
    )
    out = tmp_path / "counts.json"
    path = os.pathsep.join([str(_HERE), os.environ.get("PYTHONPATH", "")])
    env = {**os.environ, "PYTHONPATH": path.rstrip(os.pathsep)}
    subprocess.run(
        [
            sys.executable,
            str(_HERE / "zensus_field_counts.py"),
            "--catalog",
            str(tmp_path / "cat"),
            "--fields",
            "COSMOS",
            "--radii",
            "0.5,1",
            "--out",
            str(out),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    d = json.loads(out.read_text())
    s1 = d["fields"]["COSMOS"]["radii"][1]
    sep = ang_sep_deg(ra, dec, ra0, dec0)
    inside = sep <= 1.0
    good = inside & np.isfinite(zspec) & (wspec >= 0.9)
    assert s1["n_rows"] == int(inside.sum())
    assert s1["n_zspec"] == int((inside & np.isfinite(zspec)).sum())
    assert s1["n_zspec_good"] == int(good.sum())
    assert s1["n_good_star"] == int((good & (pstr >= 0.5)).sum())
    assert s1["n_good_gal"] == int((good & (pstr < 0.5)).sum())
    assert sum(s1["gal_z_hist"]["counts"]) == s1["n_good_gal"]
    assert set(s1["top_refs"]) <= {"DESI", "zCOSMOS", "Gaia"}
    assert "zspec" in d["schema"] and d["fields"]["COSMOS"]["n_partitions"] >= 1


def test_psf_audit_groups_by_detector_and_version(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    import spherex_psf_audit as m
    from psf_models import OpticalPSFBasis

    @dataclass
    class FakeBundle:
        exposure: object
        detector: int
        lam_map_um: np.ndarray
        psf_format: str

    def fake_load(path, **kw):
        det = 6 if "_1D6_" in path else 1
        sig = 1.0 if det == 6 else 0.7
        basis = OpticalPSFBasis(
            modes=_gauss_kernel(sig, sig, 5)[None],
            oversample=5,
            pixel_integrated=True,
            cutoff_cyc_per_pix=None,
            name="fake",
        )
        lam = np.full((4, 4), 4.7 if det == 6 else 0.9)
        return FakeBundle(SimpleNamespace(basis=basis), det, lam, "bintable_epsf_441")

    monkeypatch.setattr(m, "SpherexExposureBundle", FakeBundle)
    monkeypatch.setattr(m, "load_space_exposure", fake_load)
    monkeypatch.setattr(
        m,
        "read_header_upper",
        lambda p, i: {"CD1_1": -6.15 / 3600, "CD2_2": 6.15 / 3600},
    )
    exps = [
        {
            "rootname": f"r{i}",
            "instrument": "SPHEREX",
            "path": f"/x/level2_0{i}_1D{6 if i % 2 else 1}_spx_l2b-v{27 if i < 4 else 24}-x.fits",
        }
        for i in range(6)
    ] + [{"rootname": "j0", "instrument": "NIRCAM", "path": "/x/jw.fits"}]
    sp = {
        "exposures": exps,
        "splits": {"train": ["r0", "r1", "r2"], "tune": ["r3", "r4", "r5"]},
    }
    (tmp_path / "s.json").write_text(json.dumps(sp))
    out = tmp_path / "psf.json"
    monkeypatch.setattr(
        sys, "argv", ["x", "--splits", str(tmp_path / "s.json"), "--out", str(out)]
    )
    m.main()
    d = json.loads(out.read_text())
    assert len(d["exposures"]) == 6
    by = {(s["detector"], s["version"]): s for s in d["summary"]}
    assert set(by) == {(1, 27), (6, 27), (1, 24), (6, 24)}
    assert by[(6, 27)]["var_mean_arcsec2"] == pytest.approx(6.15**2, rel=1e-3)
    assert by[(1, 24)]["var_mean_arcsec2"] == pytest.approx(0.49 * 6.15**2, rel=1e-3)
    assert by[(6, 27)]["n_train"] == 1 and by[(6, 27)]["n"] == 2


def test_catalog_partitions_from_info_csv_and_from_files(tmp_path):
    from zensus_field_counts import catalog_partitions, disc_partition_files

    for o, n in ((3, 17), (5, 300), (5, 12000)):
        d = tmp_path / "dataset" / f"Norder={o}" / f"Dir={(n // 10000) * 10000}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"Npix={n}.parquet").write_bytes(b"")
    assert catalog_partitions(str(tmp_path)) == [(3, 17), (5, 300), (5, 12000)]
    (tmp_path / "partition_info.csv").write_text(
        "Norder,Npix,num_rows\n3,17,5\n5,300,7\n"
    )
    parts = catalog_partitions(str(tmp_path))
    assert parts == [(3, 17), (5, 300)]
    # a disc over the whole sky reaches every listed partition, at both orders
    files = disc_partition_files(str(tmp_path), parts, 0.0, 0.0, 180.0)
    assert len(files) == 2


# --- scouting 2: SPHEREx images and reference catalogues at a wide field ---------------------------------


def _fits_bytes(tmp_path: Path, name: str = "c.fits") -> bytes:
    import torchfits

    p = tmp_path / name
    torchfits.write(str(p), [torch.ones(5, 6), torch.zeros(5, 6)], overwrite=True)
    return p.read_bytes()


class _FakeIrsa:
    """Routes TAP queries and cutout URLs the way IRSA answers them."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        fits: bytes,
        extra: dict[str, str] | None = None,
    ):
        self.rows, self.fits, self.extra, self.urls = rows, fits, extra or {}, []
        self.missing = (
            0  # rows the count query has beyond the listing (a truncated listing)
        )

    def __call__(self, url: str, timeout: float) -> bytes:
        import csv
        import gzip
        import io
        import urllib.parse

        self.urls.append(url)
        if "TAP/sync" in url:
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["QUERY"][0]
            if q.startswith("SELECT TOP 1 *"):
                return (
                    ",".join(
                        [
                            "obs_id",
                            "access_url",
                            "energy_bandpassname",
                            "t_min",
                            "s_region",
                            "calib_level",
                        ]
                    )
                    + "\n"
                ).encode()
            if "TAP_SCHEMA.columns" in q and "spherex.artifact" in q:
                return b"column_name\nuri\nplaneid\ncontent_length\n"
            if "spherex.artifact" in q:
                buf = io.StringIO()
                w = csv.DictWriter(
                    buf,
                    fieldnames=[
                        "access_url",
                        "energy_bandpassname",
                        "t_min",
                        "obs_id",
                        "content_length",
                    ],
                    extrasaction="ignore",
                )
                w.writeheader()
                for r in self.rows:
                    u = r["access_url"]
                    if "datalink" in u:
                        u = "https://irsa.example/ibe/data/spherex/" + u.split("ID=")[1]
                    w.writerow(
                        {
                            **r,
                            "access_url": u.replace(
                                "s3.example/", "irsa.example/ibe/data/spherex/"
                            ),
                            "content_length": "66087360",
                        }
                    )
                buf.write(
                    "https://irsa.example/ibe/data/spherex/x/preview.png,SPHEREx-D1,61000,p,10\n"
                )
                return buf.getvalue().encode()
            if "COUNT(*)" in q and "spherex.obscore" in q:
                if "270.000000, 66.560700" in q:
                    return f"n\n{len(self.rows) + self.missing}\n".encode()
                return b"n\n1234\n"
            if "spherex.obscore" in q:
                cols = [
                    c.strip()
                    for c in q.split("SELECT", 1)[1].split("FROM")[0].split(",")
                ]
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(self.rows)
                return buf.getvalue().encode()
            for k, v in self.extra.items():
                if k in q:
                    return v.encode()
            return b'<?xml version="1.0"?><VOTABLE><INFO name="QUERY_STATUS" value="ERROR">bad table</INFO></VOTABLE>'
        if "center=" in url or url.endswith(".fits"):
            return gzip.compress(self.fits) if "D2" in url else self.fits
        return self.extra.get(url, "").encode()


def _rows(n_per: dict[str, int]) -> list[dict[str, str]]:
    out = []
    for b, n in n_per.items():
        for i in range(n):
            out.append(
                {
                    "obs_id": f"{b}_{i:04d}",
                    "access_url": f"https://irsa.example/ibe/data/spherex/qr/level2_2026W{i % 50:02d}_1B_{i:04d}_1{b}_spx_l2b-v{25 if i % 2 else 27}-2026-1.fits",
                    "energy_bandpassname": f"SPHEREx-{b}",
                    "t_min": f"{61000 + i * 0.3:.4f}",
                    "calib_level": "2",
                }
            )
    return out


def test_tap_query_parses_csv_and_raises_on_an_error_document():
    from spherex_field_inventory import tap_query

    ok = tap_query("q", fetch=lambda u, t: b'a,b\n1,"x, y"\n2,z\n')
    assert ok == [{"a": "1", "b": "x, y"}, {"a": "2", "b": "z"}]
    with pytest.raises(RuntimeError, match="bad table"):
        tap_query("q", fetch=lambda u, t: b"<VOTABLE><INFO>bad table</INFO></VOTABLE>")


def test_offsets_cutout_urls_names_and_fits_bytes(tmp_path):
    import gzip

    from spherex_field_inventory import (
        as_fits_bytes,
        cutout_url,
        local_name,
        offset_point,
    )

    for de, dn in [(1.0, 0.0), (0.0, 1.0), (-0.5, -0.5)]:
        ra1, dec1 = offset_point(270.0, 66.5607, de, dn)
        want = math.degrees(math.atan(math.hypot(math.radians(de), math.radians(dn))))
        assert ang_sep_deg(np.array([ra1]), np.array([dec1]), 270.0, 66.5607)[
            0
        ] == pytest.approx(want, abs=1e-9)
    assert offset_point(270.0, 66.5607, 0.0, 1.0)[1] > 66.5607
    assert offset_point(270.0, 66.5607, 1.0, 0.0)[0] > 270.0
    u = "https://irsa.example/a/level2_2025W28_1B_0606_2D6_spx_l2b-v20-2025-260.fits"
    assert (
        cutout_url(u, 270.0, 66.5607, 10)
        == u + "?center=270.000000,66.560700&size=10arcmin"
    )
    assert cutout_url(u + "?x=1", 1, 2, 2.5).endswith(
        "?x=1&center=1.000000,2.000000&size=2.5arcmin"
    )
    # the SMACS cutouts' naming
    assert (
        local_name(u, 10)
        == "level2_2025W28_1B_0606_2D6_spx_l2b-v20-2025-260_cutout10arcmin.fits"
    )
    fb = _fits_bytes(tmp_path)
    assert as_fits_bytes(gzip.compress(fb)) == fb == as_fits_bytes(fb)
    with pytest.raises(ValueError, match="not a FITS"):
        as_fits_bytes(b"<html>quota exceeded</html>")


def test_spread_selection_balances_detectors_and_spans_time():
    from spherex_field_inventory import spread_selection

    rows = _rows({"D1": 100, "D2": 40, "D3": 3, "D4": 60, "D5": 60, "D6": 80})
    sel = spread_selection(rows, 30)
    assert len(sel) == 30 and len({r["obs_id"] for r in sel}) == 30
    per = {
        b: sum(r["energy_bandpassname"].endswith(b) for r in sel)
        for b in ["D1", "D2", "D3", "D4", "D5", "D6"]
    }
    # D3 has only 3: all taken; the rest share the remainder within one of each other
    assert (
        per["D3"] == 3
        and max(per.values()) - min(v for k, v in per.items() if k != "D3") <= 1
    )
    d1 = sorted(
        float(r["t_min"]) for r in sel if r["energy_bandpassname"].endswith("D1")
    )
    t1 = sorted(
        float(r["t_min"]) for r in rows if r["energy_bandpassname"].endswith("D1")
    )
    assert d1[0] == t1[0] and d1[-1] == t1[-1]
    assert len(spread_selection(rows, 10_000)) == len(rows)
    assert spread_selection(rows, 0) == []


def test_spherex_field_inventory_end_to_end(tmp_path):
    from dataclasses import dataclass
    from types import SimpleNamespace

    import spherex_field_inventory as m

    rows = _rows({"D1": 12, "D2": 12, "D6": 12})
    rows.append({**rows[0], "obs_id": "l3", "calib_level": "3"})
    fake = _FakeIrsa(rows, _fits_bytes(tmp_path))

    @dataclass
    class B:
        exposure: object
        detector: int
        lam_map_um: np.ndarray
        psf_format: str

    def loader(path, ra0_deg, dec0_deg):
        assert (ra0_deg, dec0_deg) == (270.0, 66.5607)
        e = SimpleNamespace(y=np.zeros((5, 6)), mask=np.ones((5, 6), bool))
        return B(e, 6, np.full((5, 6), 4.7), "bintable_epsf_441")

    out = tmp_path / "inv.json"
    data = tmp_path / "data"
    args = [
        "--out",
        str(out),
        "--check",
        "3",
        "--pilot",
        "9",
        "--data-dir",
        str(data),
        "--scratch",
        str(tmp_path / "s"),
        "--offsets",
        "1",
    ]
    assert m.main(args, fetch=fake, loader=loader) == 0
    d = json.loads(out.read_text())
    assert (
        d["images_at_centre"]["n"] == 36 and d["images_at_centre"]["n_all_levels"] == 37
    )
    assert d["images_at_centre"]["per_l2_version"] == {"25": 18, "27": 18}
    assert {k: v["n"] for k, v in d["counts_at_offsets"].items()} == {
        "1E": 1234,
        "1N": 1234,
        "1W": 1234,
        "1S": 1234,
    }
    assert len(d["checks"]) == 3 and all(
        c["loader"]["psf_format"] == "bintable_epsf_441" for c in d["checks"]
    )
    assert [h["naxis"] for h in d["checks"][0]["hdus"]] == [[6, 5], [6, 5]]
    p = d["pilot"]
    assert p["status"] == {"ok": 9} and p["per_bandpass"] == {
        "SPHEREx-D1": 3,
        "SPHEREx-D2": 3,
        "SPHEREx-D6": 3,
    }
    man = (data / "manifest.csv").read_text().splitlines()
    assert len(man) == 10 and all(
        f.endswith("_cutout10arcmin.fits")
        for f in os.listdir(data)
        if f != "manifest.csv"
    )
    # the gzipped answers (D2) were unpacked
    assert all(
        open(data / f, "rb").read(6) == b"SIMPLE"
        for f in os.listdir(data)
        if f.endswith(".fits")
    )
    assert (tmp_path / "inv_images.csv").read_text().count("\n") == 37
    # a second pilot over the byte budget is refused, and present files are not fetched again
    n_urls = len(fake.urls)
    assert (
        m.main(
            args[:-2] + ["--max-gb", "1e-9", "--offsets", ""], fetch=fake, loader=loader
        )
        == 0
    )
    assert "exceeds --max-gb" in json.loads(out.read_text())["pilot"]["skipped"]
    assert m.main(args[:-2] + ["--offsets", ""], fetch=fake, loader=loader) == 0
    pil = json.loads(out.read_text())["pilot"]
    assert pil["status"] == {"present": 9}
    assert (
        sum("center=" in u for u in fake.urls[n_urls:]) == 6
    )  # only the two format checks of 3


def test_zensus_in_the_cutout_box(tmp_path):
    from spherex_field_inventory import zensus_in_box

    rng = np.random.default_rng(5)
    ra0, dec0, n = 270.0, 66.5607, 6000
    ra = ra0 + rng.uniform(-0.3, 0.3, n) / math.cos(math.radians(dec0))
    dec = dec0 + rng.uniform(-0.3, 0.3, n)
    z = np.where(rng.uniform(size=n) < 0.6, rng.uniform(0, 1.5, n), np.nan)
    w = np.where(np.isfinite(z), rng.uniform(0.6, 1.0, n), np.nan)
    ps = rng.uniform(0, 1, n)
    _write_hats(tmp_path / "z", 5, ra, dec, {"zspec": z, "wspec": w, "prob_str": ps})
    got = zensus_in_box(str(tmp_path / "z"), ra0, dec0, 10.0, 0.9)
    # tangent-plane box of +-5'
    d0, dr, dd = math.radians(dec0), np.radians(ra - ra0), np.radians(dec)
    cosc = math.sin(d0) * np.sin(dd) + math.cos(d0) * np.cos(dd) * np.cos(dr)
    xi = np.degrees(np.cos(dd) * np.sin(dr) / cosc)
    eta = np.degrees(
        (math.cos(d0) * np.sin(dd) - math.sin(d0) * np.cos(dd) * np.cos(dr)) / cosc
    )
    inside = (np.abs(xi) <= 1 / 12) & (np.abs(eta) <= 1 / 12)
    good = inside & np.isfinite(z) & (w >= 0.9)
    assert got["n_rows"] == int(inside.sum()) > 100
    assert got["n_good"] == int(good.sum()) and got["n_good_gal"] == int(
        (good & (ps < 0.5)).sum()
    )


def test_reference_inventory_hats_sweeps_and_irsa(tmp_path):
    import reference_catalog_inventory as r

    rng = np.random.default_rng(6)
    ra0, dec0, n = 270.0, 66.5607, 5000
    ra = ra0 + rng.uniform(-0.4, 0.4, n) / math.cos(math.radians(dec0))
    dec = dec0 + rng.uniform(-0.4, 0.4, n)
    cat = tmp_path / "hats" / "survey_x" / "survey_x"
    _write_hats(cat, 5, ra, dec, {"flux_w1": rng.uniform(0, 1, n)})
    (cat / "properties").write_text(
        "dataproduct_type=object\nhats_nrows=5000\nhats_col_ra=ra\nhats_col_dec=dec\n"
    )
    marg = tmp_path / "hats" / "survey_x" / "survey_x_5arcs"
    _write_hats(marg, 5, ra[:10], dec[:10], {})
    (marg / "properties").write_text("dataproduct_type=margin\n")
    got = r.inventory_hats([str(tmp_path / "hats")], ra0, dec0, 0.2)
    assert [g["path"] for g in got] == [str(cat)]
    want = int((ang_sep_deg(ra, dec, ra0, dec0) <= 0.2).sum())
    assert (
        got[0]["n_disc"] == want > 50
        and got[0]["ra_dec_columns"] == ["ra", "dec"]
        and "flux_w1" in got[0]["columns"]
    )
    assert r.radec_names(["RIGHT_ASCENSION", "Declination", "x"], {}) == (
        "RIGHT_ASCENSION",
        "Declination",
    )
    # sweeps: 10 x 5 deg boxes; a 0.5 deg disc at the NEP touches 260-270 and 270-280 at dec 65-70
    names = [
        f"sweep-{a:03d}p{d:03d}-{a + 10:03d}p{d + 5:03d}.fits"
        for a in range(240, 300, 10)
        for d in range(55, 80, 5)
    ]
    names.append("sweep-350p000-360p005.fits")
    assert r.sweeps_covering(names, ra0, dec0, 0.5) == [
        "sweep-260p065-270p070.fits",
        "sweep-270p065-280p070.fits",
    ]
    assert r.sweeps_covering(names, 0.2, 2.0, 0.5) == ["sweep-350p000-360p005.fits"]
    assert r.sweep_box("sweep-010m005-020p000.fits") == (10.0, 20.0, -5.0, 0.0)
    html = "".join(f'<a href="{n}">{n}</a>  2021-01-01 10:00  1.2G\n' for n in names)
    url = "https://portal.example/sweep/9.0/"
    irsa = _FakeIrsa(
        [],
        b"",
        {
            url: html,
            "TAP_SCHEMA.tables": "table_name,description\neuclid_q1_mer_catalogue,MER\nallwise_p3as_psd,AllWISE\n",
            "table_name = 'euclid_q1_mer_catalogue'": "column_name\nright_ascension\ndeclination\nflux_vis_psf\n",
            "table_name = 'allwise_p3as_psd'": "column_name\nra\ndec\nw1mpro\n",
            "CIRCLE": "n\n777\n",
        },
    )
    out = tmp_path / "ref.json"
    assert (
        r.main(
            [
                "--out",
                str(out),
                "--hats-roots",
                str(tmp_path / "hats"),
                "--list-roots",
                str(tmp_path / "hats"),
                "--sweep-urls",
                url,
                "--radius",
                "0.5",
            ],
            fetch=irsa,
        )
        == 0
    )
    d = json.loads(out.read_text())
    assert {c["table"]: c["n_disc"] for c in d["irsa"]["counts"]} == {
        "euclid_q1_mer_catalogue": 777,
        "allwise_p3as_psd": 777,
    }
    assert d["irsa"]["counts"][0]["ra_dec_columns"] == [
        "right_ascension",
        "declination",
    ]
    sw = d["legacy_sweeps"][0]
    assert (
        sw["covering"] == ["sweep-260p065-270p070.fits", "sweep-270p065-280p070.fits"]
        and sw["sizes"]["sweep-260p065-270p070.fits"] == "1.2G"
    )
    assert d["listings"][str(tmp_path / "hats")] == ["survey_x/"]
    assert d["hats"][0]["n_disc"] == int((ang_sep_deg(ra, dec, ra0, dec0) <= 0.5).sum())


def test_hats_finder_reads_current_property_files_and_collections(tmp_path):
    """Current hats writes `hats.properties`, and a collection points at its primary table: the scout-2
    inventory, which looked for `properties` alone three levels down, missed euclid/dr1/* (17 Dec)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import reference_catalog_inventory as r

    rng = np.random.default_rng(8)
    ra0, dec0, n = 270.0, 66.5607, 800
    ra = ra0 + rng.uniform(-0.2, 0.2, n) / math.cos(math.radians(dec0))
    dec = dec0 + rng.uniform(-0.2, 0.2, n)
    root = tmp_path / "hats"
    coll = root / "euclid" / "dr1" / "mer_deep"
    prim = coll / "mer_deep_cat"
    _write_hats(prim, 5, ra, dec, {"FLUX_H_TEMPLFIT": rng.uniform(0, 1, n)})
    (prim / "hats.properties").write_text(
        "#HATS catalog\ndataproduct_type=object\nhats_nrows=800\nhats_col_ra=ra\nhats_col_dec=dec\n"
    )
    # the full schema lives in _common_metadata (more columns than any one partition shows here)
    pq.write_metadata(
        pa.schema(
            [
                ("ra", pa.float64()),
                ("dec", pa.float64()),
                ("FLUX_H_TEMPLFIT", pa.float64()),
            ]
            + [(f"EXTRA_{i}", pa.float32()) for i in range(450)]
        ),
        prim / "dataset" / "_common_metadata",
    )
    marg = coll / "mer_deep_cat_10arcs"
    _write_hats(marg, 5, ra[:5], dec[:5], {})
    (marg / "hats.properties").write_text("dataproduct_type=margin\n")
    (coll / "collection.properties").write_text(
        "#HATS Collection\nobs_collection=mer_deep\nhats_primary_table_url=mer_deep_cat\n"
        "all_margins=mer_deep_cat_10arcs\n"
    )
    broken = root / "unions" / "gaap" / "gaap"
    broken.mkdir(parents=True)
    (broken.parent / "collection.properties").write_text("obs_collection=gaap\n")
    legacy = root / "q1"
    _write_hats(legacy, 5, ra, dec, {})
    (legacy / "properties").write_text("dataproduct_type=object\nhats_nrows=800\n")

    found = r.find_hats_catalogs(str(root))
    ok = {c["path"]: c for c in found if "error" not in c}
    assert set(ok) == {str(prim), str(legacy)}
    assert ok[str(prim)]["collection"] == str(coll)
    assert [c["path"] for c in found if "error" in c] == [str(broken.parent)]
    # four levels down is the default reach; three would miss the collection's table
    assert str(prim) not in {
        c["path"] for c in r.find_hats_catalogs(str(root), max_depth=2)
    }
    got = {g["path"]: g for g in r.inventory_hats([str(root)], ra0, dec0, 0.1)}
    want = int((ang_sep_deg(ra, dec, ra0, dec0) <= 0.1).sum())
    assert got[str(prim)]["n_disc"] == want > 10
    assert got[str(prim)]["n_columns"] == 453 and len(got[str(prim)]["columns"]) == 453
    assert got[str(prim)]["collection"] == str(coll)


def test_newest_version_per_exposure_and_the_ibe_fallback(tmp_path):
    import spherex_field_inventory as m

    u = "https://irsa.example/ibe/data/spherex/{rel}/level2_2025W28_1B_0606_2D6_spx_l2b-v{v}-2025-260.fits"
    rows = [
        {"access_url": u.format(rel="qr2", v=20), "obs_id": "a"},
        {"access_url": u.format(rel="dr1", v=27), "obs_id": "b"},
        {"access_url": u.format(rel="qr3", v=25), "obs_id": "c"},
        {
            "access_url": u.format(rel="qr2", v=20).replace("0606", "0607"),
            "obs_id": "d",
        },
    ]
    assert m.exposure_key(rows[0]["access_url"]) == "level2_2025W28_1B_0606_2D6"
    assert sorted(r["obs_id"] for r in m.newest_per_exposure(rows)) == ["b", "d"]
    # obscore URLs on a cloud host: the images come from spherex.artifact x spherex.plane with IBE URLs
    rs = _rows({"D1": 4, "D6": 4})
    for r in rs:
        r["access_url"] = r["access_url"].replace(
            "irsa.example/ibe/data/", "s3.example/"
        )
    fake = _FakeIrsa(rs, _fits_bytes(tmp_path))
    out = tmp_path / "inv.json"
    args = [
        "--out",
        str(out),
        "--check",
        "2",
        "--scratch",
        str(tmp_path / "s"),
        "--offsets",
        "",
        "--no-loader",
    ]
    assert m.main(args, fetch=fake) == 0
    d = json.loads(out.read_text())
    assert (
        d["metadata_source"].startswith("spherex.artifact")
        and d["exposures_at_centre"]["n"] == 8
    )
    assert all("/ibe/data/" in c["url"] for c in d["checks"]) and len(d["checks"]) == 2


def test_fetch_order_puts_a_spread_subset_first_then_round_robin():
    from spherex_field_inventory import fetch_order, spread_selection

    rows = _rows({"D1": 50, "D2": 20, "D6": 30})
    order = fetch_order(rows, len(rows), 12)
    assert len(order) == 100 and len({r["obs_id"] for r in order}) == 100
    head = order[:12]
    assert {r["obs_id"] for r in head} == {
        r["obs_id"] for r in spread_selection(spread_selection(rows, 100), 12)
    }
    # after the head, the detectors alternate while each still has files
    tail_bands = [r["energy_bandpassname"][-2:] for r in order[12:]]
    assert tail_bands[:6] == ["D1", "D2", "D6", "D1", "D2", "D6"]
    assert fetch_order(rows, 10, 0) == spread_selection(rows, 10)[:0] + fetch_order(
        rows, 10, 0
    )
    assert len(fetch_order(rows, 10, 50)) == 10


def test_whole_frames_with_a_metadata_budget_and_resume(tmp_path):
    import spherex_field_inventory as m

    rows = _rows({"D1": 6, "D6": 6})
    for r in rows:
        r["access_estsize"] = "70000"  # kbyte
    fake = _FakeIrsa(rows, _fits_bytes(tmp_path))
    real = fake.__call__
    cols = [
        "obs_id",
        "access_url",
        "access_estsize",
        "energy_bandpassname",
        "t_min",
        "s_region",
        "calib_level",
    ]

    def fetch(url, timeout):
        if "SELECT+TOP+1" in url or "SELECT%20TOP%201" in url:
            return (",".join(cols) + "\n").encode()
        return real(url, timeout)

    out, data = tmp_path / "inv.json", tmp_path / "full"
    base = [
        "--out",
        str(out),
        "--full",
        "--check",
        "1",
        "--scratch",
        str(tmp_path / "s"),
        "--offsets",
        "",
        "--no-loader",
        "--data-dir",
        str(data),
        "--pilot",
        "all",
        "--first",
        "4",
    ]
    # 12 frames x 70000 kB = 0.86 GB: over a 0.5 GB budget, refused before any fetch
    assert m.main(base + ["--max-gb", "0.5"], fetch=fetch) == 0
    d = json.loads(out.read_text())
    assert d["full_frames"] and d["pilot"][
        "estimated_gb_from_metadata"
    ] == pytest.approx(12 * 70000 * 1024 / 1e9)
    assert "exceeds" in d["pilot"]["skipped"] and not data.exists()
    assert all("center=" not in c["url"] for c in d["checks"])
    assert d["exposures_at_centre"]["estimated_gb_full_frames"] == pytest.approx(
        0.86016, rel=1e-4
    )
    # an interrupted fetch: two files failed; the rerun fetches only those and keeps the manifest
    hosts = []

    def flaky(url, timeout):
        if "TAP" not in url:
            hosts.append(url.split("/")[2])
            if url.endswith(
                ("0003_1D1_spx_l2b-v25-2026-1.fits", "0004_1D6_spx_l2b-v27-2026-1.fits")
            ):
                raise TimeoutError("read timed out")
        return fetch(url, timeout)

    import time as _t

    orig_sleep = _t.sleep
    m.time.sleep = lambda s: None
    try:
        assert m.main(base + ["--max-gb", "5"], fetch=flaky) == 1
        d = json.loads(out.read_text())
        assert d["pilot"]["status"] == {"ok": 10, "error": 2}
        # whole frames come from the S3 copy; a failing file is retried there and on IBE
        assert (
            hosts.count("nasa-irsa-spherex.s3.us-east-1.amazonaws.com")
            == 1 + 10 + 2 * 2
        )
        assert hosts.count("irsa.example") == 2 * 2
        assert m.main(base + ["--max-gb", "5"], fetch=fetch) == 0
        d = json.loads(out.read_text())
        assert d["pilot"]["status"] == {"present": 10, "ok": 2}
    finally:
        m.time.sleep = orig_sleep
    man = (data / "manifest.csv").read_text().splitlines()
    assert man[0].startswith("file,url") and len(man) == 1 + 10 + 2 + 2
    assert all("/ibe/data/" in ln.split(",")[1] for ln in man[1:])
    assert sum("amazonaws.com" in ln for ln in man) == 12
    assert sorted(f for f in os.listdir(data) if f.endswith(".fits")) == sorted(
        os.path.basename(r["access_url"]) for r in rows
    )


def test_datalinks_resolve_to_files_with_sizes(tmp_path):
    import spherex_field_inventory as m

    rows = _rows({"D1": 3, "D4": 3})
    for r in rows:
        key = r["access_url"].split("/ibe/data/spherex/")[1]
        r["access_url"] = "https://irsa.example/datalink/links/spherex?ID=" + key
        r["obs_collection"] = "spherex_dr1_deep"
    fake = _FakeIrsa(rows, _fits_bytes(tmp_path))
    cols = [
        "obs_id",
        "obs_collection",
        "access_url",
        "energy_bandpassname",
        "t_min",
        "s_region",
        "calib_level",
    ]

    def fetch(url, timeout):
        if "SELECT+TOP+1" in url or "SELECT%20TOP%201" in url:
            return (",".join(cols) + "\n").encode()
        return fake(url, timeout)

    out = tmp_path / "inv.json"
    args = [
        "--out",
        str(out),
        "--full",
        "--check",
        "1",
        "--scratch",
        str(tmp_path / "s"),
        "--offsets",
        "",
        "--no-loader",
        "--mirror",
        "irsa",
    ]
    assert m.main(args, fetch=fetch) == 0
    d = json.loads(out.read_text())
    assert d["metadata_source"].startswith("spherex.artifact")
    assert d["images_at_centre"]["per_collection"] == {"spherex_dr1_deep": 6}
    # the preview PNG artifact is dropped; sizes come from content_length
    assert d["files_at_centre"]["n"] == 6
    assert d["exposures_at_centre"]["estimated_gb_full_frames"] == pytest.approx(
        6 * 66087360 / 1e9
    )
    assert d["checks"][0]["url"].startswith("https://irsa.example/ibe/data/spherex/")
    assert d["checks"][0]["source"] == d["checks"][0]["url"]
    assert m.mirror_urls(
        "https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2/a.fits", "s3"
    ) == [
        "https://nasa-irsa-spherex.s3.us-east-1.amazonaws.com/dr1/level2/a.fits",
        "https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2/a.fits",
    ]
    assert (
        len(
            m.mirror_urls(
                "https://irsa.ipac.caltech.edu/ibe/data/spherex/a.fits?center=1,2&size=10arcmin",
                "s3",
            )
        )
        == 1
    )


def test_a_truncated_listing_fails_the_job(tmp_path):
    import spherex_field_inventory as m

    fake = _FakeIrsa(_rows({"D1": 4}), _fits_bytes(tmp_path))
    fake.missing = 3
    out = tmp_path / "inv.json"
    args = ["--out", str(out), "--check", "0", "--offsets", "", "--no-loader"]
    assert m.main(args, fetch=fake) == 1
    d = json.loads(out.read_text())
    assert d["truncated"] == "listed 4 of 7 rows" and d["n_count_query"] == 7
    tap = [u for u in fake.urls if "TAP/sync" in u and "TOP+1" not in u]
    assert tap and all("MAXREC=5000000" in u for u in tap)
