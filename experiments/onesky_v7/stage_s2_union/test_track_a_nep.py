"""The NEP track A runner (track_a_nep.py): frame list, held-out split, and the three stages end to end on
synthetic frames (one wavelength each, as SPHEREx sees a source) through the `load_frame` seam."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import pytest

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import specz_xmatch  # noqa: E402
import spherex_units as su  # noqa: E402
import track_a_nep as T  # noqa: E402
from catalog_scene import Scene  # noqa: E402
from specz_xmatch import tangent_to_radec  # noqa: E402
from test_spherex_units import _AffineWCS, _zones  # noqa: E402

UJY = 23.5045  # uJy per MJy/sr arcsec^2
PIX = 6.15  # arcsec per pixel
H = W = 60
RA0, DEC0 = 270.0, 66.56


def _name(k: int, v: int = 20) -> str:
    return f"level2_2026W20_2A_{k:04d}_1D1_spx_l2b-v{v}.fits"


def test_frame_list_keeps_the_newest_processing_of_each_exposure(tmp_path):
    for k in range(6):
        (tmp_path / _name(k, 20)).touch()
    (tmp_path / _name(2, 21)).touch()  # a reprocessing supersedes v20
    got = [Path(p).name for p in T.frame_list(str(tmp_path))]
    assert got == [_name(k, 21 if k == 2 else 20) for k in range(6)]
    sub = [Path(p).name for p in T.frame_list(str(tmp_path), limit=3)]
    assert sub == [got[0], got[2], got[5]]  # evenly spaced, both ends kept


def test_heldout_split_is_a_fixed_share_by_name():
    names = [_name(k) for k in range(4000)]
    held = np.array([T.is_heldout(n, 0.1) for n in names])
    assert 0.08 < held.mean() < 0.12
    assert all(
        T.is_heldout("/a/b/" + n, 0.1) == h for n, h in zip(names[:50], held)
    )  # basename only
    assert not any(T.is_heldout(n, 0.0) for n in names) and all(
        T.is_heldout(n, 1.0) for n in names
    )


def test_detector_and_cell_scales():
    assert T.detector("/x/level2_2025W51_2A_0204_1D4_spx_l2b-v27-2026-211.npz") == "D4"
    assert T.detector("frame.fits") == ""
    rng = np.random.default_rng(0)
    dof = np.full(3000, 70.0)
    chi2 = rng.chisquare(70, 3000) * 1.2
    chi2[7] = 70 * 400.0  # a cell spoilt by a star's wings
    stats = [(chi2[:1000], dof[:1000]), (chi2[1000:], dof[1000:])]
    sc, prior = T.unit_scales(stats)
    assert [x.size for x in sc] == [1000, 2000]
    assert sc[0][7] > 100 and 1.0 <= np.median(np.concatenate(sc)) < 1.4
    ho, _ = T.unit_scales(
        [(np.array([70.0 * 1.2, 70.0 * 50]), np.array([70.0, 70.0]))], prior=prior
    )
    assert (
        ho[0][0] < 2 and 10 < ho[0][1] < 50
    )  # held-out cells shrink toward the training prior


def _truth():
    """The frozen templates on the runner's grids: synthetic sources drawn from them, so the frozen arm's model
    holds the truth."""
    import math

    import torch
    from smacs_templates import make_smacs_four_latent_spectral_model
    from spherex_joint_operator import make_shared_ln_lambda_grid

    f64 = torch.float64
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=f64
    )
    ref = torch.linspace(math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=f64)
    model = make_smacs_four_latent_spectral_model(dtype=f64)

    def flux(z, w, lam_um, fwhm_um):
        """(n,) sum_k w_nk S_nk of source n through a Gaussian LVF at (lam_um[n], fwhm_um[n])."""
        import spectral_fit as sf
        from pair_system import pair_responses

        n = z.size
        s = sf.spectra(model, torch.as_tensor(z, dtype=f64), torch.zeros(n, dtype=f64), ln_lam=ln_lam,
                       d_ln_lam=d_ln, ref_rest=ref)  # fmt: skip
        lam = torch.as_tensor(lam_um, dtype=f64)
        sig = torch.as_tensor(fwhm_um, dtype=f64) / lam / 2.354820045
        S = pair_responses(s, ln_lam, d_ln, torch.arange(n), torch.log(lam), sig)
        return (S * torch.as_tensor(w, dtype=f64)).sum(-1).detach().numpy()

    return flux


def _scene(flux, seed=0, n=36):
    rng = np.random.default_rng(seed)
    r = 110.0 * np.sqrt(rng.uniform(size=n))
    th = rng.uniform(0, 2 * np.pi, n)
    xy = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    ra, dec = tangent_to_radec(xy, RA0, DEC0)
    z = rng.uniform(0.2, 1.4, n)
    w = rng.dirichlet(np.full(4, 0.7), n)
    f0 = (
        np.exp(rng.uniform(np.log(80.0), np.log(3000.0), n)) / UJY
    )  # at 1.6 um, fit flux units
    w *= (f0 / flux(z, w, np.full(n, 1.6), np.full(n, 0.4)))[:, None]
    lam = np.array([0.7, 1.0, 1.25, 1.6, 2.2, 3.6, 4.5])
    true = UJY * np.stack(
        [flux(z, w, np.full(n, b), np.full(n, 0.25 * b)) for b in lam], 1
    )
    sig = 0.03 * true + 1.0
    scene = Scene(ra0=RA0, dec0=DEC0, ra=ra, dec=dec, source_id=np.arange(n), xy_arcsec=xy,
                  cov_arcsec2=np.zeros((n, 2, 2)), is_point=np.ones(n, bool), is_star=np.zeros(n, bool),
                  flux_ujy=true + rng.normal(size=true.shape) * sig, sigma_ujy=sig, bands=[f"b{x}" for x in lam],
                  lam_um=lam, band_source=["synthetic"] * lam.size, meta={})  # fmt: skip
    return scene, z, w


def _frames(names, scene, flux, z, w, noise=0.02, seed=1):
    """One synthetic frame per name: the scene's sources seen at one wavelength per frame, through an LVF
    whose centre drifts slowly across the detector."""
    rng = np.random.default_rng(seed)
    zones = _zones(size=(H, W))
    rend = su.StampRenderer(zones, max_sigma_pix=2.0)
    J = np.eye(2) / PIX
    wcs = _AffineWCS([W / 2, H / 2], J)
    px = scene.xy_arcsec @ J.T + np.array([W / 2, H / 2])
    n = scene.n
    stamps = rend.render(zones.nearest(px[:, 0], px[:, 1]), px[:, 0], px[:, 1], np.zeros((n, 2, 2)),
                         np.zeros(n, int), np.zeros(n, int), max(H, W)).numpy()[:, :H, :W]  # fmt: skip
    out = {}
    for nm, lk in zip(names, np.geomspace(0.8, 4.8, len(names))):

        def lam_um(x, y, lk=lk):
            x = np.asarray(x, float)
            return lk * (1.0 + 1e-3 * (x - W / 2)), lk / 40.0 + 0.0 * np.asarray(
                y, float
            )

        lam, bw = lam_um(px[:, 0], px[:, 1])
        f = flux(z, w, lam, bw)  # MJy/sr arcsec^2
        img = (
            0.5
            + np.einsum("n,nyx->yx", f / PIX**2, stamps)
            + rng.normal(0, noise, (H, W))
        )
        out[nm] = su.FrameData(name=nm, y=img, mask=np.ones((H, W), bool), var0=noise**2, wcs=wcs,
                               lam_um=lam_um, zones=zones)  # fmt: skip
    return out


def test_select_units_fit_end_to_end(tmp_path, monkeypatch):
    flux = _truth()
    scene, z, w = _scene(flux)
    scene_path = tmp_path / "scene.npz"
    scene.save(str(scene_path))
    fdir = tmp_path / "frames"
    fdir.mkdir()
    names = [_name(k) for k in range(20)]
    for nm in names:
        (fdir / nm).touch()
    frames = _frames(names, scene, flux, z, w)
    monkeypatch.setattr(T, "load_frame", lambda p, ra0, dec0: frames[Path(p).name])
    out = tmp_path / "out"
    base = ["--scene", str(scene_path), "--out", str(out), "--device", "cpu"]

    T.main(["select", *base, "--frames-dir", str(fdir), "--heldout-frac", "0.25", "--region-deg", "0.04",
            "--n-eff", "1", "--snr-min", "5", "--promote-frames", "3"])  # fmt: skip
    sel = T._selection(out)
    held = sel["heldout"]
    assert 0 < held.sum() < held.size
    assert 4 <= sel["kept"].size < scene.n  # the faint ones stay neighbours
    assert np.array_equal(held, [T.is_heldout(n, 0.25) for n in names])

    for w in ("0/2", "1/2"):
        T.main(["units", *base, "--worker", w, "--threads", "1"])
    files = sorted((out / "units").glob("*.npz"))
    assert [f.stem for f in files] == sorted(T.frame_stem(n) for n in names)
    name, units, st = su.load_units(str(files[0]))
    assert name == T.frame_stem(names[0]) and units and st["n_pix"] > 0
    assert {a for u in units for a in u["atoms"]} <= set(range(sel["kept"].size))
    stamp = files[0].stat().st_mtime_ns
    T.main(["units", *base, "--worker", "0/1"])  # a rerun resumes: nothing is redone
    assert files[0].stat().st_mtime_ns == stamp
    assert json.loads((out / "units_worker0of1.json").read_text())["done"] == 0

    T.main(
        ["fit", *base, "--arms", "frozen", "learned", "--rounds", "1", "--steps", "2"]
    )
    rec = json.loads((out / "scoreboard.json").read_text())
    assert rec["n_train"] + rec["n_heldout"] == len(names)
    assert rec["n_heldout"] == int(held.sum())
    for arm in ("frozen", "learned"):
        s = rec["arms"][arm]["heldout"]
        assert s["rows"] > 0 and np.isfinite(s["chi2_per_row"])
        assert (
            s["chi2_per_row"] < 0.05 * s["null_per_row"]
        )  # the fits carry the held-out frames' light
        fit = np.load(out / f"fit_{arm}.npz")
        assert fit["z"].shape == (sel["kept"].size,)
        # the held-out error source by source adds up to the arm's
        assert np.isclose(fit["heldout_chi2"].sum(), s["chi2_total"], rtol=1e-9)
        assert int(fit["heldout_rows"].sum()) == s["rows"]
        by = rec["arms"][arm]["by_source"]
        assert (
            np.isclose(by["all"]["chi2_per_row"], s["chi2_per_row"])
            and by["star"]["all"]["n"] == 0
        )
        assert np.isclose(
            sum(v["share"] for k, v in by["galaxy"].items() if k != "all" and v["n"]),
            1.0,
        )
        assert ("better_than_ref" in by["all"]) == (arm == "learned")
    cal = rec["calibration"]["all"]
    assert (
        cal["n"] > 50 and abs(cal["median_ratio"] - 1.0) < 0.05
    )  # SPHEREx agrees with the catalogue here
    assert (
        1.0 <= rec["var_scales"]["quantiles_10_50_90_99"][1] < 1.5
    )  # clean cells keep the pixel variance
    ho = [rec["arms"][arm]["heldout"]["chi2_total"] for arm in ("frozen", "learned")]
    assert ho[0] != ho[1]  # each arm is scored on its own spectra
    T.main(
        ["calibrate", *base, "--cal-snr", "20"]
    )  # the check alone, on the same units
    cj = json.loads((out / "calibration.json").read_text())
    assert (
        cj["all"] == rec["calibration"]["all"]
        and cj["by_class_ab"]["star"]["0-15"]["n"] == 0
    )
    assert sum(v["n"] for v in cj["by_class_ab"]["galaxy"].values()) == cj["all"]["n"]
    ab = cj["at_band"]  # SPHEREx against each band's own flux, near its wavelength
    assert len(ab) >= 3 and all(v["star"]["n"] == 0 for v in ab.values())
    # a broadband flux and one SPHEREx channel 4% away differ where a template line falls; the median holds
    assert 0.85 < np.median([v["galaxy"]["median_ratio"] for v in ab.values()]) < 1.15
    sub = cj["by_detector_sub"]["D1"]
    assert len(sub) == 5 and sum(v["n"] for v in sub.values()) == cj["all"]["n"]
    sc = cj[
        "scene_colours"
    ]  # the catalogue's own colours against the band nearest 2.15 um
    assert sc["ref"] == "b2.2" and sc["bands"]["b2.2"]["galaxy"]["median_ratio"] == 1.0
    t = np.load(out / "templates.npz")
    assert (
        t["frozen"].shape == t["learned"].shape and t["frozen"].shape[-1] == t["u"].size
    )
    # template priors (the hand templates and the learned densities fitted to each source's photometry)
    # checked on the same cells beside the interpolation prior; a fitted prior is kept for later stages
    T.main(["calibrate", *base, "--cal-snr", "20", "--cal-name", "cal_priors.json",
            "--priors", "interp", "frozen", "learned"])  # fmt: skip
    cp = json.loads((out / "cal_priors.json").read_text())
    assert set(cp["by_prior"]) == {"interp", "frozen", "learned"}
    assert cp["all"] == cj["all"]  # the first prior's summary is the top level
    for kind in ("frozen", "learned"):
        c = cp["by_prior"][kind]
        assert c["all"]["n"] > 50 and abs(c["all"]["median_ratio"] - 1.0) < 0.1
        assert "galaxy" in c["template_delta"] and (out / f"prior_{kind}.npz").exists()
    # another scene of the same sources (here: only the bands up to 1.6 um, like the NEP scene past Euclid H):
    # cells of the calibration frames redone with a template prior on it, into their own folder, and every
    # prior compared on one common selection; a scene of other sources is refused
    keep = scene.lam_um <= 1.6
    short = Scene(**{**scene.__dict__, "flux_ujy": scene.flux_ujy[:, keep], "sigma_ujy": scene.sigma_ujy[:, keep],
                     "bands": [b for b, k in zip(scene.bands, keep) if k], "lam_um": scene.lam_um[keep],
                     "band_source": [b for b, k in zip(scene.band_source, keep) if k]})  # fmt: skip
    short_path = tmp_path / "scene_short.npz"
    short.save(str(short_path))
    other = Scene(**{**scene.__dict__, "ra": scene.ra[::-1].copy()})
    other_path = tmp_path / "scene_other.npz"
    other.save(str(other_path))
    sbase = ["--scene", str(short_path), "--out", str(out), "--device", "cpu", "--prior-tag", "short",
             "--same-sources-as", str(scene_path)]  # fmt: skip
    with pytest.raises(SystemExit, match="same order"):
        T.main(
            [
                "units",
                "--scene",
                str(other_path),
                "--out",
                str(out),
                "--same-sources-as",
                str(scene_path),
            ]
        )
    T.main(
        [
            "units",
            *sbase,
            "--prior",
            "learned",
            "--units-dir",
            "units_short",
            "--units-cal-frames",
            "6",
        ]
    )
    redone = sorted((out / "units_short").glob("*.npz"))
    train = sorted(T.frame_stem(n) for n, h in zip(names, held) if not h)
    assert len(redone) == 6 and {f.stem for f in redone} <= set(train)
    assert json.loads((out / "units_short_worker0of1.json").read_text())["done"] == 6
    assert (out / "prior_learned_short.npz").exists() and not (
        out / "units_worker0of6.json"
    ).exists()
    T.main(["calibrate", *sbase, "--units-dir", "units_short", "--cal-frames", "6", "--cal-snr", "20",
            "--cal-name", "cal_short.json", "--priors", "interp", "frozen", "learned", "--cal-common"])  # fmt: skip
    cs = json.loads((out / "cal_short.json").read_text())
    assert cs["units_dir"] == "units_short" and cs["selection"].startswith("common")
    ns = {k: v["all"]["n"] for k, v in cs["by_prior"].items()}
    assert (
        ns["interp"] > 20 and abs(ns["learned"] - ns["interp"]) <= 0.05 * ns["interp"]
    )
    assert set(cs["at_band"]) <= {b for b, k in zip(scene.bands, keep) if k}
    # past the last band both are extrapolations: the interpolation is flat, and a latent that is faint at the
    # seen bands is set at its bound by the template fit, so even the templates that made these sources miss
    # 3-5 um here (template_prior's docstring); inside the bands they agree with SPHEREx
    for k in ("interp", "frozen"):
        inner = [
            v
            for b, v in cs["by_prior"][k]["by_lam_um"].items()
            if float(b.split("-")[1]) < 1.7 and v["n"]
        ]
        assert inner and all(abs(v["median_ratio"] - 1) < 0.15 for v in inner)
    assert (
        cs["scene_colours"]["ref"] == "b1.6"
    )  # no band near 2.15 um: colours against H instead

    # the learned arm repeated from another start, into its own folder: the run's own results stay as they were
    before = {f.name: f.stat().st_mtime_ns for f in out.iterdir() if f.is_file()}
    rep = tmp_path / "repeat"
    T.main(["fit", *base, "--arms", "learned@1", "learned@2", "--rounds", "1", "--steps", "2",
            "--results-dir", str(rep)])  # fmt: skip
    assert {
        f.name: f.stat().st_mtime_ns for f in out.iterdir() if f.is_file()
    } == before
    rr = json.loads((rep / "scoreboard.json").read_text())
    assert set(rr["scoreboard"]) == {"learned@1", "learned@2"}
    ta, tb = (np.load(rep / f"model_learned@{k}.npz")["latent_logits"] for k in (1, 2))
    assert ta.shape == tb.shape and not np.allclose(ta, tb)


def test_source_summary_gives_every_source_one_vote():
    """One bright star with a poor fit sets the summed chi2 per row; the medians and the paired score do not see it."""
    n = 200
    rows = np.full(n, 10)
    chi2, null = np.full(n, 10.0), np.full(n, 1000.0)
    ab, star = np.full(n, 19.5), np.zeros(n, bool)
    ab[0], star[0], chi2[0], null[0] = 11.0, True, 1e6, 1e8
    s = T.source_summary(chi2, null, rows, ab, star, ref=1.25 * chi2)
    assert s["all"]["chi2_per_row"] > 100 and s["all"]["median_chi2_per_row"] == 1.0
    assert s["share_of_top_1pct_sources"] > 0.99 and s["star"]["0-14"]["share"] > 0.99
    assert np.isclose(s["galaxy"]["19-20"]["median_resid_frac"], 0.1)
    assert s["all"]["better_than_ref"] == 1.0 and np.isclose(
        s["all"]["median_chi2_ratio"], 0.8
    )


def test_jittered_start_is_smooth_and_seeded():
    from learned_rest_frame import LearnedRestFrameSpectra
    from smacs_templates import make_smacs_four_latent_spectral_model

    def logits(seed):
        m = LearnedRestFrameSpectra.from_templates(
            make_smacs_four_latent_spectral_model()
        )
        a = m.latent_logits.detach().clone()
        T.jitter_templates(m, 0.2, seed)
        return (m.latent_logits.detach() - a).numpy(), m

    d1, m = logits(1)
    assert np.array_equal(d1, logits(1)[0]) and not np.allclose(d1, logits(2)[0])
    assert 0.12 < d1[:, : m.n_cont].std() < 0.28 and not d1[:, m.n_cont :].any()
    assert (
        np.abs(np.diff(d1[:, : m.n_cont], axis=1)).max() < 0.1
    )  # smooth over neighbouring kernels
    assert T.parse_arm("learned@3") == ("learned", "hand", 3)
    assert T.parse_arm("frozen") == ("frozen", "hand", 0)
    assert T.parse_arm("learned+pub@1") == ("learned", "pub", 1)
    assert T.parse_arm("frozen+split") == ("frozen", "split", 0)
    for bad in ("learned+eazy", "learned+"):
        with pytest.raises(SystemExit, match="unknown arm"):
            T.parse_arm(bad)


def test_stars_missing_from_gaia_are_found_by_their_spectra():
    """Isolated sources drawn from the published star and galaxy shapes, none of them listed as a star but one: the
    point sources with a star's spectrum are found, a galaxy that looks like a point is not."""
    from learned_rest_frame import PopulationFitConfig
    from pair_system import build_pair_system
    from published_templates import SPLIT, published_start, shape_kinds
    from spectral_normal_eq import deblended_normal_eq, from_pairs
    from spherex_joint_operator import make_shared_ln_lambda_grid
    import spectral_fit as sf

    f64 = torch.float64
    ln_lam, d_ln = make_shared_ln_lambda_grid(lam_min_um=0.72, lam_max_um=11.5, n_grid=512, dtype=f64)  # fmt: skip
    ref = torch.linspace(math.log(0.2), math.log(11.5), 64, dtype=f64)
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref)
    model, kinds = published_start(SPLIT), shape_kinds(SPLIT)
    rng = np.random.default_rng(0)
    n, lam = 12, np.geomspace(0.8, 4.8, 60)
    star = np.arange(n) < 5
    z = np.where(star, 0.0, rng.uniform(0.2, 1.2, n))
    use = T.own_latents(star, kinds)
    assert use.shape == (n, 7) and use[0].tolist() == [False] * 4 + [True] * 3
    assert bool((use[0] ^ use[-1]).all())
    w = torch.as_tensor(rng.uniform(0.2, 1.0, (n, 7))) * use
    with torch.no_grad():
        s = sf.spectra(model, torch.as_tensor(z), torch.full((n,), 0.1, dtype=f64), **kw)  # fmt: skip
    x = torch.einsum("nk,nkl->nl", w, s).numpy()
    sig = 0.025 / 2.3548
    t = np.exp(-0.5 * ((ln_lam.numpy()[None] - np.log(lam)[:, None]) / sig) ** 2) * d_ln.numpy()  # fmt: skip
    f = x @ (t / t.sum(1, keepdims=True)).T
    e = 0.02 * f.mean(1)  # signal to noise about 50 per channel
    units = [{"exp": 0, "atoms": np.array([i]), "L": np.array([[1 / e[i]]]), "y": np.array([f[i, c] / e[i] + rng.normal()]),
              "lam_um": lam[c : c + 1], "bw_um": 0.025 * lam[c : c + 1]} for i in range(n) for c in range(lam.size)]  # fmt: skip
    pair = build_pair_system(units, ["e"], n)
    gaia, point = np.arange(n) == 0, np.arange(n) < 8
    point[4] = (
        False  # a star the catalogue calls extended stays a galaxy: both must agree
    )
    cfg = PopulationFitConfig(learn_templates=False, rounds=1, polish_steps=20, start="deblended", tau_max=1.2,
                              z_grid=np.linspace(0.0, 1.4, 71), verbose=False)  # fmt: skip
    found = T.unlisted_stars(model, from_pairs(pair, ln_lam, d_ln), deblended_normal_eq(pair, ln_lam, d_ln), kinds,
                             gaia, point, cfg=cfg, kw=kw)  # fmt: skip
    assert np.flatnonzero(found).tolist() == [1, 2, 3]


def test_a_shared_redshift_offset_is_scored_apart_from_failures():
    rng = np.random.default_rng(3)
    n = 300
    zs = rng.uniform(0.1, 1.2, n)
    zh = (1 + zs) * 1.2 * (1 + 0.02 * rng.normal(size=n)) - 1  # everyone 20% high ...
    zh[:30] = rng.uniform(3.0, 5.0, 30)  # ... and a tenth truly wrong
    ab = np.r_[np.full(150, 18.0), np.full(150, 20.0)]
    p = [{"atom": i, "z_hat": zh[i], "z_spec": zs[i]} for i in range(n)]
    r = T.offset_removed_scores(p, ab)
    assert (
        abs(r["all"]["offset"] - 0.2) < 0.02 and abs(r["all"]["outliers"] - 0.1) < 0.02
    )
    assert abs(r["all"]["nmad"] - 0.02) < 0.01
    assert (
        r["ab_below_19"]["n"] == 150 and abs(r["ab_below_19"]["outliers"] - 0.2) < 0.03
    )
    assert T.offset_removed_scores(p[:2], ab)["all"] == {"n": 2}


def test_a_source_without_data_is_not_a_failed_redshift():
    v = torch.zeros(3, 5)
    v[0, 2], v[2, 4] = 1.0, -1.0
    m = {i: {"z_spec": 0.1 * (i + 1)} for i in range(3)}
    assert set(T.matched_with_data(m, v)) == {0, 2}


def test_published_start_and_stars_at_redshift_zero(tmp_path, monkeypatch):
    """The arms on published spectra, with the scene's stars held at z = 0: the stars stay there while the other
    sources move, the learned arm leaves its start, and the scoreboard carries the offset-removed scores."""
    flux = _truth()
    scene, z, w = _scene(flux)
    scene.is_star[:] = np.arange(scene.n) % 3 == 0
    scene_path = tmp_path / "scene.npz"
    scene.save(str(scene_path))
    fdir = tmp_path / "frames"
    fdir.mkdir()
    names = [_name(k) for k in range(16)]
    for nm in names:
        (fdir / nm).touch()
    frames = _frames(names, scene, flux, z, w)
    monkeypatch.setattr(T, "load_frame", lambda p, ra0, dec0: frames[Path(p).name])
    out = tmp_path / "out"
    base = ["--scene", str(scene_path), "--out", str(out), "--device", "cpu"]
    T.main(["select", *base, "--frames-dir", str(fdir), "--heldout-frac", "0.25", "--region-deg", "0.04",
            "--n-eff", "1", "--snr-min", "5", "--promote-frames", "3"])  # fmt: skip
    T.main(["units", *base, "--worker", "0/1", "--threads", "1"])

    def match(
        xy, truth, *, ra0_deg, dec0_deg, radius_arcsec
    ):  # xmatcher is not a test dependency
        t = np.stack([scene.xy_arcsec[o["row"]] for o in truth["objects"]])
        d = np.hypot(*(np.asarray(xy)[:, None] - t[None]).transpose(2, 0, 1))
        return {i: {"z_spec": truth["objects"][j]["z"], "sep_arcsec": float(d[i, j]), "obj": int(j)}
                for i, j in enumerate(d.argmin(1)) if d[i, j] < radius_arcsec}  # fmt: skip

    monkeypatch.setattr(specz_xmatch, "match_atoms_to_specz", match)
    truth = tmp_path / "specz.json"
    truth.write_text(json.dumps({"objects": [
        {"ra": float(scene.ra[i]), "dec": float(scene.dec[i]), "z": float(z[i]), "row": i} for i in range(scene.n)]}))  # fmt: skip
    T.main(["fit", *base, "--arms", "frozen+pub", "learned+pub", "frozen+split", "learned+split", "--star-z0", "--repeat-weights", "--field-prior", "--rounds", "1", "--steps", "3",
            "--specz-json", str(truth)])  # fmt: skip
    rec = json.loads((out / "scoreboard.json").read_text())
    kept = T._selection(out)["kept"]
    star = scene.is_star[kept]
    assert star.any() and not star.all()
    for arm in ("frozen+pub", "learned+pub", "frozen+split", "learned+split"):
        ft = np.load(out / f"fit_{arm}.npz")
        zf, as_star = ft["z"], ft["fitted_as_star"]
        if arm.endswith("split"):  # every source on its own kind of shape
            assert as_star[star].all() and not zf[as_star].any()
            assert not ft["w"][as_star][:, :4].any() and not ft["w"][~as_star][:, 4:].any()  # fmt: skip
            continue
        assert not zf[star].any() and (zf[~star] > 0.05).mean() > 0.5
        o = rec["scoreboard"][arm]["specz_offset_removed"]["all"]
        assert o["n"] >= 4 and np.isfinite(o["outliers"])
        h = rec["arms"][arm]["heldout"]
        assert 0 < h["chi2_per_row"] <= h["chi2_per_row_pixel_noise"] * (1 + 1e-9)
    assert rec["var_scales"]["repeat_weights"]["training"]["cells"] > 0
    t = np.load(out / "templates.npz")
    assert t["frozen+pub"].shape == t["learned+pub"].shape
    assert not np.allclose(t["frozen+pub"], t["learned+pub"], rtol=1e-3)
    assert t["learned+split"].shape[0] == 7
    for arm in ("frozen+pub", "learned+split"):
        ft, fp = np.load(out / f"fit_{arm}.npz"), rec["arms"][arm]["field_prior"]
        p, held = ft["peak_probability"], ft["fitted_as_star"] | star
        assert fp["n"] == np.isfinite(p).sum() > 0 and not np.isfinite(p[held]).any()
        assert np.array_equal(ft["z_field_prior"][held], ft["z"][held])
        assert fp["log_evidence"][-1] > fp["log_evidence"][0]
        assert sum(v["n"] for v in fp["specz_by_ab"].values()) >= 4
    for arm in ("learned+pub", "learned+split"):
        assert "better_than_ref" in rec["arms"][arm]["by_source"]["all"]
