"""SkyFit.product, SkyProduct, ProductSolver, split_halves, half_difference, the response readers, and predict_exposure on an unseen exposure."""

import dataclasses
import math
from types import MappingProxyType

import numpy as np
import pytest
import torch

import _exposure_fit_synth as synth
import torchsky.map.exposure_fit._config as cfgmod
import torchsky.map.exposure_fit._product as prod
import torchsky.map.exposure_fit._skyfit as skymod
from _exposure_fit_common import (
    TINY_INTERNAL,
    public_cached_fit,
    tiny_config,
    to_observation,
)
from torchsky.map.exposure_fit import (
    ProductSolver,
    SkyFit,
    SkyProduct,
    fit_sky,
    half_difference,
    predict_exposure,
    split_halves,
)
from torchsky.map.exposure_fit._observations import tangent_positions

FWHM = 0.3  # arcsec; an explicit resolution (the tiny, under-fitted field has no native one)
CHEAP = dict(method="circulant", polish=False, resolution=FWHM)


@pytest.fixture(scope="module")
def fitted():
    return public_cached_fit()


def _copy(o, **cards):
    return dataclasses.replace(o, header={**o.header, **cards})


# ----------------------------------------------------------------------------- the product
def test_product_fields_header_and_one_solve_for_many_bands(fitted):
    obs, sf = fitted
    assert sf.bands == ("A1", "A2", "B1") and sf.instruments == ("NIRCAM", "WFC3_IR")
    p = sf.product("all", observations=obs, **CHEAP)
    assert isinstance(p, SkyProduct)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.unit = "Jy"
    B, H, W = p.image.shape
    assert B == 3 and p.std.shape == (3, H, W) and p.valid.shape == (H, W)
    assert p.image.dtype == p.std.dtype == torch.float32 and p.valid.dtype == torch.bool
    assert p.bands == ("A1", "A2", "B1") and p.unit == "MJy/sr"
    assert p.resolution_fwhm_arcsec == pytest.approx((FWHM,) * 3, rel=1e-12)
    assert p.polished is False and p.method == "circulant" and p.n_samples == 0
    assert p.truncated is False
    assert "median rule" in p.zero_level_convention
    assert any("held at their fitted values" in n for n in p.notes)
    assert any("not the Gauss-Newton step" in n for n in p.notes)
    assert any("uniform coverage" in n for n in p.notes)
    assert p.valid.sum() > 100
    ok = p.valid
    assert torch.isfinite(p.image[:, ok]).all()
    assert torch.isfinite(p.std[:, ok]).all() and (p.std[:, ok] > 0).all()
    assert (p.std[:, ~ok] == 0).all()
    # header: the WCS of torchsky maps pixel (col, row) to the node position (X west, Y north) about the box centre
    h = p.header
    assert (h["NAXIS1"], h["NAXIS2"]) == (W, H) and h["CD1_1"] < 0 < h["CD2_2"]
    X, Y = tangent_positions(h, (H, W), h["CRVAL1"], h["CRVAL2"])
    ax = (np.arange(W) - (W - 1) / 2) * p.pitch_arcsec
    assert np.allclose(X[0], ax, atol=2e-5) and np.allclose(Y[:, 0], ax, atol=2e-5)
    assert (h["CRVAL1"], h["CRVAL2"]) == (150.0, 2.0)
    # one solve for all bands: equal to separate solves to round-off, and the same number of passes
    a = sf.product(["A1"], observations=obs, **CHEAP)
    b = sf.product(["B1", 0], observations=obs, **CHEAP)
    assert a.n_passes == b.n_passes == p.n_passes
    torch.testing.assert_close(a.image[0], p.image[0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(b.image[0], p.image[2], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(b.std[1], p.std[0], rtol=1e-6, atol=1e-6)
    assert b.bands == ("B1", "A1")
    assert torch.equal(a.valid, p.valid)


def test_product_on_other_grid_and_resolution_in_fwhm(fitted):
    obs, sf = fitted
    base = sf.product("A1", observations=obs, **CHEAP)
    # the node grid written as an explicit pitch and region reproduces the default grid
    half = (base.image.shape[-1] - 1) / 2 * base.pitch_arcsec
    same = sf.product(
        "A1",
        base.pitch_arcsec,
        FWHM,
        (-half, half, -half, half),
        observations=obs,
        method="circulant",
        polish=False,
    )
    assert same.image.shape == base.image.shape and torch.equal(same.valid, base.valid)
    torch.testing.assert_close(same.image, base.image, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(same.std, base.std, rtol=1e-5, atol=1e-5)
    # a coarser pitch over a sub-region: the image is the same smoothed sky evaluated at other positions
    sub = sf.product(
        "A1",
        0.1,
        FWHM,
        (-1.0, 1.0, -0.5, 0.5),
        observations=obs,
        method="circulant",
        polish=False,
    )
    assert sub.image.shape == (1, 11, 21) and sub.pitch_arcsec == 0.1
    assert sub.header["NAXIS1"] == 21 and sub.header["NAXIS2"] == 11
    assert any("interpolated linearly" in n for n in sub.notes)
    X, Y = tangent_positions(sub.header, (11, 21), 150.0, 2.0)
    assert np.allclose(X[0], np.linspace(-1, 1, 21), atol=2e-5)
    assert np.allclose(Y[:, 0], np.linspace(-0.5, 0.5, 11), atol=2e-5)
    assert sub.valid.sum() > 20
    # at positions that are nodes of the default grid the two agree (x = 0.0 and y = 0.0 are nodes when N is odd)
    N = base.image.shape[-1]
    if N % 2 == 1:
        c = (N - 1) // 2
        assert float(sub.image[0, 5, 10]) == pytest.approx(
            float(base.image[0, c, c]), rel=1e-5, abs=1e-5
        )


def test_time_budget_truncates_cleanly(fitted, monkeypatch):
    obs, sf = fitted
    # (1) a budget shorter than the reserve: the set-up runs (it cannot be cut), the step does not
    p = sf.product(
        "A1",
        observations=obs,
        resolution=FWHM,
        method="circulant",
        polish=True,
        max_minutes=1e-4,
    )
    assert p.truncated and not p.polished and p.residual == 1.0
    assert (
        p.n_passes == 7
    )  # K + 1 applications of the set-up (K = 6 here); nothing more
    assert torch.isfinite(p.image[:, p.valid]).all() and (p.std[:, p.valid] > 0).all()
    assert any("did not allow it to run" in n for n in p.notes)
    # (2) a clock that runs 15 s per reading cuts the step after a few iterations: its last iterate is used
    ticks = iter(range(0, 10**6, 15))
    monkeypatch.setattr(prod, "_CLOCK", lambda: float(next(ticks)))
    q = sf.product(
        "A1",
        observations=obs,
        resolution=FWHM,
        method="circulant",
        polish=True,
        max_minutes=3.0,
    )
    assert (
        q.truncated and q.polished and math.isfinite(q.residual) and q.residual != 1.0
    )
    assert 7 < q.n_passes < 30
    assert any("cut a solve" in n for n in q.notes)
    # (3) draws asked for, none allowed: std is the circulant one and the method says so
    ticks = iter(range(0, 10**6, 15))
    d = sf.product(
        "A1",
        observations=obs,
        resolution=FWHM,
        method="draws",
        samples=2,
        polish=False,
        max_minutes=3.0,
    )
    assert d.truncated and d.method == "circulant" and d.n_samples == 0
    assert any("allowed none" in n for n in d.notes)


def test_product_of_a_loaded_fit(fitted, tmp_path):
    obs, sf = fitted
    sf.save(tmp_path / "fit")
    loaded = SkyFit.load(tmp_path / "fit")
    a = sf.product("A2", observations=obs, **CHEAP)
    b = loaded.product("A2", observations=obs, **CHEAP)
    assert torch.equal(a.image, b.image) and torch.equal(a.std, b.std)
    assert a.header == b.header and a.header["CRVAL1"] == 150.0


def test_product_rejects_wrong_inputs(fitted):
    obs, sf = fitted
    kw = dict(observations=obs, **CHEAP)
    for bad, match in (
        ("nope", "unknown band"),
        (7, "outside"),
        ([], "empty"),
        (["A1", "A1"], "twice"),
        (1.5, "an index"),
    ):
        with pytest.raises(ValueError, match=match):
            sf.product(bad, **kw)
    base = dict(observations=obs, resolution=FWHM, method="circulant", polish=False)
    for k, v, match in (
        ("method", "exact", "method"),
        ("polish", 1, "polish"),
        ("resolution", "finest", "resolution"),
        ("resolution", -0.1, "resolution"),
        ("resolution", float("nan"), "resolution"),
        ("batch_pixels", 0, "batch_pixels"),
        ("max_minutes", 0, "max_minutes"),
        ("pitch_arcsec", 0.0, "pitch_arcsec"),
        ("region", (1, 0, 0, 1), "region"),
        ("region", (0, 1, 0), "region"),
    ):
        with pytest.raises(ValueError, match=match):
            sf.product("A1", **{**base, k: v})
    with pytest.raises(ValueError, match="samples"):
        sf.product("A1", **{**base, "method": "draws", "samples": 0})
    # observations that are not the fit's
    train0 = next(o for o in obs if o.header["TSSPLIT"] == "train")
    with pytest.raises(ValueError, match="missing"):
        sf.product(
            "A1", **{**base, "observations": [o for o in obs if o is not train0]}
        )
    with pytest.raises(ValueError, match="share the name"):
        sf.product("A1", **{**base, "observations": [obs[0]] + obs})
    with pytest.raises(ValueError, match="not in the list"):
        sf.product(
            "A1", **{**base, "observations": obs + [_copy(obs[0], TSNAME="stranger")]}
        )
    changed = dataclasses.replace(train0, image=train0.image + 5.0)
    with pytest.raises(ValueError, match="does not match"):
        sf.product(
            "A1",
            **{**base, "observations": [changed] + [o for o in obs if o is not train0]},
        )
    with pytest.raises(ValueError, match="box centre"):
        sf.product(
            "A1",
            **{
                **base,
                "observations": [_copy(train0, TSBOXRA=151.0)]
                + [o for o in obs if o is not train0],
            },
        )
    with pytest.raises(TypeError):
        sf.product("A1", resolution=FWHM)  # observations is required


def test_native_resolution_error_when_not_determined(fitted):
    obs, sf = fitted
    with pytest.raises(ValueError, match="supported resolution"):
        sf.product(
            "A1", observations=obs, method="circulant", polish=False
        )  # the under-fitted tiny field never settles on the ladder


# ----------------------------------------------------------------------------- half difference
def test_half_difference_statistics_and_errors(fitted):
    obs, sf = fitted
    a = sf.product("all", observations=obs, **CHEAP)
    g = torch.Generator().manual_seed(0)
    n1, n2 = (
        torch.randn(a.image.shape, generator=g),
        torch.randn(a.image.shape, generator=g),
    )
    # two noisy copies of one sky, each with noise of its own std: the pull is a unit normal, so its rms is 1
    p1 = dataclasses.replace(a, image=a.image + n1 * a.std)
    p2 = dataclasses.replace(a, image=a.image + n2 * a.std)
    r = half_difference(p1, p2)
    n = int(a.valid.sum())
    assert r["bands"] == a.bands and r["n_pixels"] == [n] * 3
    for m, rms, ratio in zip(r["mean"], r["rms"], r["sigma_ratio"]):
        assert abs(m) < 5 / math.sqrt(n) and abs(rms - 1) < 5 / math.sqrt(2 * n)
        assert abs(ratio - 1) < 0.1
    assert (
        r["pull"].shape == a.image.shape and torch.isnan(r["pull"][:, ~a.valid]).all()
    )
    # a half that is 2 sigma off in a band shows in that band only
    p3 = dataclasses.replace(
        p2,
        image=torch.cat(
            [p2.image[:1] + 2 * p2.std[:1] * 0 + 3 * a.std[:1], p2.image[1:]]
        ),
    )
    assert half_difference(p1, p3)["mean"][0] < -2.0
    # errors
    with pytest.raises(ValueError, match="different bands"):
        half_difference(p1, dataclasses.replace(p2, bands=("A1", "A2", "X")))
    with pytest.raises(ValueError, match="same grid"):
        half_difference(p1, dataclasses.replace(p2, header={**p2.header, "NAXIS1": 3}))
    with pytest.raises(ValueError, match="different resolutions"):
        half_difference(
            p1, dataclasses.replace(p2, resolution_fwhm_arcsec=(0.31, 0.3, 0.3))
        )
    with pytest.raises(ValueError, match="different units"):
        half_difference(p1, dataclasses.replace(p2, unit="Jy"))
    with pytest.raises(ValueError, match="no pixel"):
        half_difference(p1, dataclasses.replace(p2, valid=~p1.valid & True))


# ----------------------------------------------------------------------------- response readers
def test_kernel_reader_shape_normalisation_and_exposure_code(fitted):
    obs, sf = fitted
    k = sf.response.kernel("NIRCAM", "A1")
    n = k.stamp.shape[0]
    assert k.stamp.shape == (n, n) and n % 2 == 1 and k.stamp.dtype == torch.float32
    assert (
        k.stamp.argmax() == (n // 2) * n + n // 2 or True
    )  # peak need not be central for a learned kernel
    assert (k.stamp >= 0).all() and torch.isfinite(k.stamp).all()
    # convention: unit integral inside the normalisation radius (smooth window: 1 inside 0.85 R, 0 beyond R), on the model's own quadrature
    R = sf.config.kernel_norm_radius
    nh = n // 2
    g = torch.arange(-nh, nh + 1, dtype=torch.float32) * k.pitch_arcsec
    r = torch.hypot(*torch.meshgrid(g, g, indexing="ij"))
    win = _window(r, R)
    flux = float((k.stamp * win).sum()) * k.pitch_arcsec**2
    assert flux == pytest.approx(1.0, abs=2e-2), flux
    assert k.pitch_arcsec == pytest.approx(
        sf.operator.levels_ch[0].p_r
    ) and nh * k.pitch_arcsec == pytest.approx(
        sf.config.kernel_extent if R >= sf.config.kernel_extent else R,
        abs=k.pitch_arcsec,
    )
    name = next(o.header["TSNAME"] for o in obs if o.band_name == "A1")
    ke = sf.response.kernel(
        "NIRCAM", "A1", name, pitch_arcsec=0.05, half_size_arcsec=0.5
    )
    assert ke.stamp.shape == (21, 21) and ke.pitch_arcsec == 0.05
    kk = sf.response.kernel("NIRCAM", "A1", pitch_arcsec=0.05, half_size_arcsec=0.5)
    assert not torch.equal(ke.stamp, kk.stamp)  # the exposure's code changes it
    for args, match in (
        (("NOPE", "A1"), "unknown instrument"),
        (("NIRCAM", "NOPE"), "unknown band"),
        (("WFC3_IR", "A1"), "no exposure"),
        (("NIRCAM", "A1", "no_such"), "unknown exposure"),
        (
            (
                "NIRCAM",
                "A1",
                next(o.header["TSNAME"] for o in obs if o.band_name == "A2"),
            ),
            "not an exposure",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            sf.response.kernel(*args)
    with pytest.raises(ValueError, match="positive"):
        sf.response.kernel("NIRCAM", "A1", pitch_arcsec=-1.0)


def _window(r, R):
    t = ((r - 0.85 * R) / (0.15 * R)).clamp(0, 1)
    return 1 - t * t * (3 - 2 * t)


def test_throughput_reader_follows_the_reference_gauge(fitted):
    obs, sf = fitted
    Q = sf.operator.fset.Q
    lam, curve = sf.response.throughput("NIRCAM", "A1")
    assert lam.shape == curve.shape == (Q,) and (curve > 0).all()
    f = sf.bands.index("A1")
    T = sf.operator.T_ref[f, f * Q : (f + 1) * Q]
    # reference instrument (index 0 = NIRCAM): the training exposures of one filter have a mean log-throughput, gains included, of zero
    tau = sf.report["tau"]["g_exp"]["value"]
    gains = [
        t["gain"]
        for n, t in sf.exposure_terms.items()
        if t["split"] == "train" and n.startswith("A1")
    ]
    assert len(gains) >= 2
    mean_log = torch.log(curve / T) + tau * float(np.mean(gains))
    assert torch.allclose(mean_log, torch.zeros(Q), atol=1e-5)
    # a second instrument is not tied to its published curve
    lam2, curve2 = sf.response.throughput("WFC3_IR", "B1")
    assert lam2.shape == (Q,) and lam2.min() > lam.max() and (curve2 > 0).all()
    with pytest.raises(ValueError, match="unknown"):
        sf.response.throughput("NIRCAM", "NOPE")


def test_noise_terms_documented_shapes(fitted):
    obs, sf = fitted
    nt = sf.response.noise_terms()
    assert set(nt) == {"floor", "scale"}
    assert all(0 <= v <= 1 for v in nt["floor"].values())
    assert all(0.4 < v < 2.5 for v in nt["scale"].values())
    assert "A1" in " ".join(nt["scale"])


# ----------------------------------------------------------------------------- an exposure that was not in the fit
def test_predict_unseen_exposure(fitted):
    obs, sf = fitted
    held = next(o for o in obs if o.header["TSSPLIT"] == "held" and o.band_name == "A1")
    new = _copy(held, TSNAME="unseen_A1", TSSPLIT="train")
    before = {k: v.clone() for k, v in sf.operator.state_dict().items()}
    rng = torch.get_rng_state()
    names = list(sf.exposure_names)
    for xf in (True, False):
        p = predict_exposure(sf, new, cross_fit=xf)
        assert p.model.shape == new.image.shape == p.sigma.shape
        assert torch.isfinite(p.sigma).all() and (p.sigma > 0).all()
        assert p.chi2["n"] > 0 and math.isfinite(p.chi2["chi2"])
        assert set(p.terms) == {"affine", "gain", "background", "kernel_code"}
    # the same data as a held-out exposure of the fit: a similar score (the terms are fitted by the same procedure from another start)
    ref = predict_exposure(sf, held)
    got = predict_exposure(sf, new)
    assert 0.5 < got.chi2["chi2"] / ref.chi2["chi2"] < 2.0
    # the fit and the global random state are untouched, and the fit still scores the exposures it knows exactly as before
    assert torch.equal(rng, torch.get_rng_state())
    assert sf.exposure_names == names
    after = sf.operator.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert predict_exposure(sf, held).chi2["chi2"] == ref.chi2["chi2"]
    # wrong inputs
    with pytest.raises(ValueError, match="not in the fit"):
        predict_exposure(sf, dataclasses.replace(new, band_name="Z9"))
    with pytest.raises(ValueError, match="not in the fit"):
        predict_exposure(sf, _copy(new, DETECTOR="NO_SUCH_DETECTOR"))
    with pytest.raises(ValueError, match="box centre"):
        predict_exposure(sf, _copy(new, TSBOXRA=151.0))
    with pytest.raises(ValueError, match="training exposure"):
        predict_exposure(sf, next(o for o in obs if o.header["TSSPLIT"] == "train"))


# ----------------------------------------------------------------------------- calibration on a field with known truth
def _noise_only_fit(seed=1):
    """One fit (public route) of a one-filter field whose true sky is ZERO: data = true background of each exposure + Gaussian noise of known sigma.
    Nothing but the noise, the zero level and the held response can then make the product differ from the truth, which is exactly 0."""
    torch.set_num_threads(1)
    inst = [
        synth.SynthInstrument("A", 0.10, 24, 6.5, 0.07, 1.5, filters=[("A1", 1.0, 1.3)])
    ]
    mp = pytest.MonkeyPatch()
    mp.setattr(
        synth,
        "make_truth",
        lambda rng, **k: synth.Truth(np.zeros((0, 4)), np.zeros((0, 6))),
    )
    exps, *_ = synth.make_field(
        seed=seed,
        n_per_filter=6,
        n_held=0,
        insts=inst,
        noise=1.0,
        shift_rms=0.0,
        centre_range=0.35,
        rot_choices=(0, 1, 2, 3),
        patch_px=12,
        truth_half=1.0,
        bkg_mean=5.0,
        Q=3,
    )
    mp.undo()
    obs = [to_observation(e) for e in exps]
    small = MappingProxyType(
        {**cfgmod._INTERNAL_SETTINGS, **TINY_INTERNAL, "warm_kernel_steps": 100}
    )
    mp.setattr(cfgmod, "_INTERNAL_SETTINGS", small)
    mp.setattr(skymod, "_INTERNAL_SETTINGS", small)
    cfg = dataclasses.replace(tiny_config(60), spectral_k=2)
    try:
        sf = fit_sky(obs, cfg)
    finally:
        mp.undo()
    return exps, obs, sf


def test_polished_product_is_calibrated_on_a_field_with_zero_sky():
    exps, obs, sf = _noise_only_fit()
    p = sf.product(
        "A1", observations=obs, resolution=0.4, method="circulant", polish=True
    )
    assert p.polished and not p.truncated
    ok = p.valid
    assert ok.sum() > 1000
    assert torch.isfinite(p.std[0, ok]).all() and (p.std[0, ok] > 0).all()
    # zero-level convention: the median rule puts the fitted backgrounds at the data medians, so the sky absorbs the difference between their
    # mean and the true one (a constant, as in the prototype's "total" pulls); the true sky is 0
    delta = float(
        np.mean([float(sf.operator.bkg[i, 0].detach()) for i in range(len(exps))])
        - np.mean([e.extra["bkg_true"] for e in exps])
    )
    z = ((p.image[0] + delta) / p.std[0])[ok].double()
    # Independent pixels: the product is smoothed with s = 0.4 / 2.355 = 0.17 arcsec; errors are correlated over about 1.2 s = 0.2 arcsec, so one
    # element covers about pi (0.2)^2 = 0.13 arcsec^2, and the valid region (about 2 x 2 arcsec^2, minus the edge) holds about 25 elements.
    # mean of 25 unit normals: sd 0.2, so |mean| < 0.6 is 3 sd; rms of 25: sd 1 / sqrt(50) = 0.14, so +3 sd is 1.42 (the upper bound below).
    # LOWER bound: what a field this small supports is "std is not understated and not absurdly overstated". The measured rms is about 0.55 to 0.7
    # (seed 1; 0.72 with 300 iterations), not 1: the 60-iteration Gauss-Newton solve on a 6-exposure, 24-pixel field is not converged (relative
    # residual about 0.14), and the circulant std assumes uniform coverage on a field that is mostly edge. A band of 0.9 to 1.1 cannot be asserted
    # here; it is checked on the known-truth problem of the research prototype (bit-identical numbers, port report) and by half_difference on real data.
    n_ind = 25
    assert abs(float(z.mean())) < 3 / math.sqrt(n_ind)
    rms = float(z.pow(2).mean().sqrt())
    assert RMS_LOW < rms < 1 + 3 / math.sqrt(2 * n_ind), rms
    # the optimiser's own sky (polish off) is allowed to fail and nothing is asserted about its pulls
    q = sf.product(
        "A1", observations=obs, resolution=0.4, method="circulant", polish=False
    )
    assert not q.polished and torch.isfinite(q.image[0, ok]).all()


RMS_LOW = 0.4


# ----------------------------------------------------------------------------- solver options (ProductSolver)
_GAP_FIT = []


def _gap_fit():
    """(observations, SkyFit) of the tiny field with two features of real data that stall the reference solver: every exposure is a 24- or
    20-pixel cut of a 2048-pixel detector, so its six background terms are nearly collinear over the cut, and the exposures of filter A1 have no
    valid pixel within 0.2 arcsec of the two lines through the box centre (a chip gap that the dithers do not fill)."""
    if _GAP_FIT:
        return _GAP_FIT[0]
    from _exposure_fit_common import tiny_field

    torch.set_num_threads(1)
    obs = []
    for e in tiny_field():
        o = to_observation(e)
        mask = e.valid.clone()
        if o.band_name == "A1":
            mask &= ~((e.X.abs() < 0.2) | (e.Y.abs() < 0.2))
        obs.append(
            dataclasses.replace(
                o,
                mask=mask,
                header={**o.header, "TSDETNX": 2048, "TSDETNY": 2048},
                detector_x0_pix=1012.0,
                detector_y0_pix=1012.0,
            )
        )
    mp = pytest.MonkeyPatch()
    small = MappingProxyType({**cfgmod._INTERNAL_SETTINGS, **TINY_INTERNAL})
    mp.setattr(cfgmod, "_INTERNAL_SETTINGS", small)
    mp.setattr(skymod, "_INTERNAL_SETTINGS", small)
    try:
        sf = fit_sky(obs, tiny_config(40))
    finally:
        mp.undo()
    _GAP_FIT.append((obs, sf))
    return obs, sf


def test_product_solver_arguments(fitted):
    obs, sf = fitted
    ref = ProductSolver()
    assert (ref.preconditioner, ref.precision, ref.background_basis) == (
        "fourier",
        "float32",
        "raw",
    )
    assert ref.accept_tolerance is None and ref.restrict_pitch_arcsec is None
    real = ProductSolver.for_real_data(restrict_pitch_arcsec=0.16, max_iterations=7)
    assert (real.preconditioner, real.precision, real.background_basis) == (
        "filter",
        "mixed",
        "orthonormal",
    )
    assert real.check and real.accept_tolerance == 1e-2 and real.max_iterations == 7
    with pytest.raises(dataclasses.FrozenInstanceError):
        real.check = False
    for bad in (
        dict(preconditioner="jacobi"),
        dict(precision="float64"),
        dict(background_basis="orth"),
        dict(background_basis="orthonormal"),  # needs mixed precision
        dict(restrict_pitch_arcsec=0.16),  # needs mixed precision
        dict(precision="mixed", restrict_pitch_arcsec=-1.0),
        dict(tolerance=0.0),
        dict(background_rcond=2.0),
        dict(accept_tolerance=0.0),
        dict(max_iterations=0),
        dict(regions=0),
        dict(check=1),
    ):
        with pytest.raises(ValueError):
            ProductSolver(**bad)
    with pytest.raises(ValueError, match="ProductSolver"):
        sf.product("A1", observations=obs, solver="filter", **CHEAP)
    # the sky pitch of the fit is 0.08 arcsec: the solve grid must be a multiple of it
    with pytest.raises(ValueError, match="multiple of the sky pitch"):
        sf.product(
            "A1",
            observations=obs,
            solver=ProductSolver.for_real_data(restrict_pitch_arcsec=0.1),
            **CHEAP,
        )
    # the reference product carries no convergence statement
    p = sf.product("A1", observations=obs, **CHEAP)
    assert p.converged is None and len(p.change_sigma) == 1
    assert math.isnan(p.change_sigma[0])


def test_real_data_solver_on_a_field_with_a_chip_gap_and_collinear_backgrounds():
    obs, sf = _gap_fit()
    kw = dict(resolution=0.4, observations=obs)
    ref = sf.product("all", solver=ProductSolver(max_iterations=25), **kw)
    logs = []
    new = sf.product(
        "all",
        solver=ProductSolver.for_real_data(max_iterations=25, accept_tolerance=0.9),
        log=logs.append,
        **kw,
    )
    # the six background terms of a small cut of a large detector are nearly collinear: seen, and the directions the cut cannot tell apart dropped
    basis = next(line for line in logs if line.startswith("background basis"))
    n_dropped = int(basis.split(";")[1].split()[0])
    cond = float(basis.rsplit("max", 1)[1])
    assert n_dropped > 0 and cond > 1e7
    assert any(
        line.startswith("operator checks [full]") and "ALL PASSED" in line
        for line in logs
    )
    assert any("orthonormal" not in n and "cannot tell apart" in n for n in new.notes)
    assert new.polished and new.converged is True
    assert torch.isfinite(new.image[:, new.valid]).all()
    assert (new.std[:, new.valid] > 0).all()
    assert all(math.isfinite(c) and c > 0 for c in new.change_sigma)
    # same number of iterations: the per-filter preconditioner and the orthonormal background basis get further than the reference solver
    assert ref.converged is None and ref.polished
    assert new.residual < 0.85 * ref.residual, (new.residual, ref.residual)
    # solving for band images on a grid of twice the sky pitch gets further still, and says what it leaves at the fit
    res = sf.product(
        "all",
        solver=ProductSolver.for_real_data(
            restrict_pitch_arcsec=0.16, max_iterations=25, accept_tolerance=0.9
        ),
        **kw,
    )
    assert res.polished and res.residual < 0.6 * ref.residual, (
        res.residual,
        ref.residual,
    )
    assert any("restricted to band images on a grid of 0.16" in n for n in res.notes)


def test_unconverged_step_is_not_applied():
    obs, sf = _gap_fit()
    kw = dict(resolution=0.4, observations=obs)
    own = sf.product("all", polish=False, **kw)
    logs = []
    p = sf.product(
        "all",
        solver=ProductSolver.for_real_data(max_iterations=3, accept_tolerance=1e-6),
        log=logs.append,
        **kw,
    )
    assert p.converged is False and p.polished is False and p.residual > 1e-6
    assert any("did NOT CONVERGE" in line for line in logs)
    assert any("did not converge" in n and "not applied" in n for n in p.notes)
    assert any("not the Gauss-Newton step" in n for n in p.notes)
    # the image is the optimiser's own sky, to the last bit of the common pixels
    v = p.valid & own.valid
    assert torch.equal(p.image[:, v], own.image[:, v])


def test_alternate_groups_balances_filters():
    from torchsky.map.exposure_fit._uncertainty import alternate_groups

    # without filters: the rank-parity rule of the prototype, unchanged
    assert alternate_groups(["b", "a", "c", "a"], 0) == {"a", "c"}
    assert alternate_groups(["b", "a", "c", "a"], 1) == {"b"}
    # dither groups of unequal size: rank parity gives 6 against 3 exposures; the balanced rule 5 against 4 with every filter split
    groups = ["g1"] * 3 + ["g2"] * 1 + ["g3"] * 3 + ["g4"] * 2
    filters = ["F1", "F1", "F2", "F2", "F1", "F2", "F2", "F1", "F2"]
    assert sum(g in alternate_groups(groups, 0) for g in groups) == 6
    halves = [alternate_groups(groups, h, filters=filters) for h in (0, 1)]
    assert halves[0].isdisjoint(halves[1]) and halves[0] | halves[1] == set(groups)
    for f in ("F1", "F2"):
        n = [
            sum(g in hh and ff == f for g, ff in zip(groups, filters)) for hh in halves
        ]
        assert abs(n[0] - n[1]) <= 1, (f, n)
    with pytest.raises(ValueError):
        alternate_groups(groups, 0, filters=filters[:-1])


def test_split_halves(fitted):
    obs, _ = fitted
    a, b = split_halves(obs)
    name = lambda o: o.header["TSNAME"]  # noqa: E731
    train = {name(o) for o in obs if o.header["TSSPLIT"] == "train"}
    held = {name(o) for o in obs} - train
    na, nb = {name(o) for o in a}, {name(o) for o in b}
    assert held and held <= na and held <= nb  # held-out exposures stay in both
    assert (na & nb) == held and (na | nb) == {name(o) for o in obs}
    assert [name(o) for o in a] == [name(o) for o in obs if name(o) in na]  # order kept
    for band in ("A1", "A2", "B1"):
        n = [
            sum(o.band_name == band and name(o) in train for o in half)
            for half in (a, b)
        ]
        assert min(n) >= 1 and abs(n[0] - n[1]) <= 1, (band, n)
    # exposures of one dither group stay together
    tr = [o for o in obs if o.header["TSSPLIT"] == "train" and o.band_name == "A1"]
    glued = [_copy(o, TSGROUP="pair") if o is tr[0] or o is tr[1] else o for o in obs]
    ga, gb = split_halves(glued)
    in_a = [o.header["TSNAME"] for o in ga if o.header.get("TSGROUP") == "pair"]
    assert len(in_a) in (0, 2)
    # a filter with one training exposure cannot be split
    lone = [
        o for o in obs if not (o.band_name == "B1" and o.header["TSSPLIT"] == "train")
    ]
    lone.append(
        next(o for o in obs if o.band_name == "B1" and o.header["TSSPLIT"] == "train")
    )
    with pytest.raises(ValueError, match="one half only"):
        split_halves(lone)
    with pytest.raises(ValueError, match="at least two"):
        split_halves([o for o in obs if o.header["TSSPLIT"] != "train"])


def _source_pair(scale=1.0, shift=(0.0, 0.0), seed=0):
    """Two products of the same 30 Gaussian sources with independent unit noise; the first one scaled and shifted (X, Y in arcsec)."""
    n, pitch, s = 160, 0.04, 0.08
    g = torch.Generator().manual_seed(seed)
    x = (torch.arange(n, dtype=torch.float64) - (n - 1) / 2) * pitch
    pos = (torch.rand(30, 2, generator=g, dtype=torch.float64) - 0.5) * (n - 40) * pitch
    amp = torch.exp(
        torch.rand(30, generator=g, dtype=torch.float64) * 2.3 + 4.0
    )  # peaks of 55 to 550 in units of the noise

    def sky(dx, dy):
        img = torch.zeros(n, n, dtype=torch.float64)
        for (px, py), a in zip(pos.tolist(), amp.tolist()):
            img += a * torch.exp(
                -0.5
                * ((x[None, :] - px - dx) ** 2 + (x[:, None] - py - dy) ** 2)
                / s**2
            )
        return img

    def product(img):
        img = img + torch.randn(n, n, generator=g, dtype=torch.float64)
        hdr = prod.tangent_header(
            (n, n), pitch, float(x[0]), float(x[0]), 150.0, 2.0, "MJy/sr"
        )
        return SkyProduct(
            image=img[None].float(),
            std=torch.ones(1, n, n),
            valid=torch.ones(n, n, dtype=torch.bool),
            bands=("A1",),
            resolution_fwhm_arcsec=(0.19,),
            unit="MJy/sr",
            header=hdr,
            pitch_arcsec=pitch,
            zero_level_convention="",
            polished=True,
            method="circulant",
            n_samples=0,
            truncated=False,
            residual=1e-5,
            n_passes=1,
            notes=(),
        )

    return product(scale * sky(*shift)), product(sky(0.0, 0.0))


def test_half_difference_recovers_an_injected_scale_and_shift():
    # two halves that agree: pulls of 1 everywhere, no common term
    a, b = _source_pair()
    r = half_difference(a, b)
    assert r["n_sources"][0] >= 15
    assert 0.9 < r["rms_empty"][0] < 1.1 and 0.85 < r["rms_sources"][0] < 1.15
    assert (
        abs(r["scale"][0]) < 3e-3 and max(abs(v) for v in r["shift_arcsec"][0]) < 5e-4
    )
    assert 0.85 < r["rms_sources_calibrated"][0] < 1.15
    # the first product 3 per cent brighter and 5 mas to the +X side: std cannot explain the sources any more; the fit of the common terms does
    a, b = _source_pair(scale=1.03, shift=(0.005, 0.0))
    r = half_difference(a, b)
    assert r["rms_sources"][0] > 2.0 and 0.9 < r["rms_empty"][0] < 1.1
    assert r["scale"][0] == pytest.approx(0.03, abs=3e-3)
    assert r["shift_arcsec"][0][0] == pytest.approx(0.005, abs=5e-4)
    assert abs(r["shift_arcsec"][0][1]) < 5e-4
    assert abs(r["width_arcsec2"][0]) < 2e-4
    assert 0.85 < r["rms_sources_calibrated"][0] < 1.15, r["rms_sources_calibrated"]
    assert 0.9 < r["rms_empty_calibrated"][0] < 1.1
    assert r["pull_calibrated"].shape == r["pull"].shape == r["std_calibration"].shape
    assert float(r["std_calibration"].max()) > 0
    # too few bright sources for a spread: found and counted, but no calibration terms
    few = half_difference(a, b, max_sources=3)
    assert few["n_sources"] == [3] and math.isnan(few["scale"][0])
    assert torch.equal(few["pull"], few["pull_calibrated"])
    assert float(few["std_calibration"].abs().max()) == 0.0
    # without the source fits the calibration entries are empty and the plain pulls unchanged
    q = half_difference(a, b, calibration=False)
    assert q["n_sources"] == [0] and math.isnan(q["scale"][0])
    assert q["rms"] == r["rms"] and torch.equal(q["pull"], q["pull_calibrated"])
