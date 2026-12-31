"""Tests for torchsky.experimental.matched (T1 matched values and T2 exposure reader)."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.experimental import matched as M
from torchsky.experimental.psf import StarField, measure_psf
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes, Renderer
from torchsky.wcs import WCS


def _tan_wcs(
    crval_ra: float,
    crval_dec: float,
    h: int,
    w: int,
    scale_arcsec: float = 0.187,
    rot_deg: float = 0.0,
) -> WCS:
    s = scale_arcsec / 3600.0
    th = math.radians(rot_deg)
    c, sn = math.cos(th), math.sin(th)
    header = {
        "NAXIS": 2,
        "NAXIS1": w,
        "NAXIS2": h,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": w / 2.0 + 0.5,
        "CRPIX2": h / 2.0 + 0.5,
        "CRVAL1": crval_ra,
        "CRVAL2": crval_dec,
        "CD1_1": -s * c,
        "CD1_2": s * sn,
        "CD2_1": s * sn,
        "CD2_2": s * c,
        "CUNIT1": "deg",
        "CUNIT2": "deg",
    }
    return WCS(header)


def _spatial_weights(h: int, w: int):
    def _fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c0 = torch.ones_like(x)
        c1 = 0.10 * (x / max(w - 1, 1) - 0.5)
        c2 = -0.08 * (y / max(h - 1, 1) - 0.5)
        return torch.stack([c0, c1, c2], dim=-1)

    return _fn


@pytest.mark.parametrize("fwhm", [4.0, 2.0])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_matched_values_parity_with_direct_renderer_sum(
    fwhm: float, dtype: torch.dtype
):
    """Both direct and map modes match an independent Renderer exact sum to < 1e-4."""
    torch.manual_seed(1234)
    h, w = 128, 144
    sigma = fwhm / 2.354820045
    psf = PSFModes.gaussian(
        sigma, oversample=4, half_width=9, shape_modes=True, dtype=torch.float64
    )
    weights_fn = _spatial_weights(h, w)
    response = Response(psf, weights=weights_fn)

    sky = (
        100.0
        + 0.05 * torch.arange(h, dtype=dtype)[:, None]
        - 0.03 * torch.arange(w, dtype=dtype)[None, :]
    )
    data = sky + torch.randn((h, w), dtype=dtype) * 5.0
    var = (20.0 + 10.0 * torch.rand((h, w), dtype=dtype)).to(dtype)
    mask = torch.rand((h, w)) > 0.04
    mask[60:65, 70:75] = False  # saturated hole
    mask[:, 30] = False  # bad column
    # Put non-finite values under masked pixels to verify safe masking
    data[61, 71] = float("nan")
    var[62, 72] = 0.0

    me = M.MatchedExposure(data, var, response, background=sky, mask=mask)

    # Interior, near-mask-hole, and edge points
    n_pts = 80
    x = torch.empty(n_pts, dtype=torch.float64)
    y = torch.empty(n_pts, dtype=torch.float64)
    x[:50] = 12.0 + (w - 24.0) * torch.rand(50, dtype=torch.float64)
    y[:50] = 12.0 + (h - 24.0) * torch.rand(50, dtype=torch.float64)
    x[50:70] = 66.0 + 12.0 * torch.rand(20, dtype=torch.float64)
    y[50:70] = 56.0 + 12.0 * torch.rand(20, dtype=torch.float64)
    # Corners and borders
    border_pts = torch.tensor(
        [
            [0.0, 0.0],
            [0.4, 15.7],
            [w - 1.0, h - 1.0],
            [w - 1.3, 40.2],
            [30.0, 50.5],  # on bad column
            [
                62.2,
                72.3,
            ],  # inside saturated hole (x=62.2, y=72.3) -> wait y in 60:65, x in 70:75
            [72.3, 62.2],  # strictly inside saturated hole
            [70.0, 60.0],  # corner of saturated hole
            [5.0, 0.0],
            [w - 1.0, 0.2],
        ],
        dtype=torch.float64,
    )
    x[70:] = border_pts[:, 0]
    y[70:] = border_pts[:, 1]

    # Independent exact sum via Renderer
    rend = Renderer(psf, (h, w), oversample=3, levels=1, dtype=torch.float64)
    keep = mask & torch.isfinite(data) & torch.isfinite(var) & (var > 0)
    w_exact = torch.where(keep, 1.0 / var.to(torch.float64), 0.0)
    r_exact = torch.where(
        keep,
        (data.to(torch.float64) - sky.to(torch.float64)) / var.to(torch.float64),
        0.0,
    )
    coeffs = weights_fn(x, y)
    zero_cov = torch.zeros((1, 2, 2), dtype=torch.float64)
    psi_ref = torch.empty(n_pts, dtype=torch.float64)
    phi_ref = torch.empty(n_pts, dtype=torch.float64)
    for i in range(n_pts):
        pt = torch.stack([x[i], y[i]])[None]
        h_img = rend(pt, zero_cov, coeffs[i : i + 1])
        psi_ref[i] = (h_img * r_exact).sum()
        phi_ref[i] = (h_img * h_img * w_exact).sum()

    mv_dir = me.at(x, y, mode="direct")
    mv_map = me.at(x, y, mode="map")

    tol = 1e-4
    for label, mv in (("direct", mv_dir), ("map", mv_map)):
        assert bool(mv.inside.all()), label
        e_psi = (mv.psi.to(torch.float64) - psi_ref).abs().max() / psi_ref.abs().max()
        e_phi = (mv.phi.to(torch.float64) - phi_ref).abs().max() / phi_ref.abs().max()
        assert float(e_psi) < tol, f"{label} FWHM={fwhm} {dtype}: e_psi={e_psi:.2e}"
        assert float(e_phi) < tol, f"{label} FWHM={fwhm} {dtype}: e_phi={e_phi:.2e}"


def test_flux_recovery_and_unit_noise_variance():
    """Injected sources come back with their true flux; blank noise gives unit-variance z."""
    torch.manual_seed(7)
    h, w = 160, 160
    psf = PSFModes.gaussian(
        1.6, oversample=4, half_width=9, shape_modes=True, dtype=torch.float64
    )
    weights_fn = _spatial_weights(h, w)
    response = Response(psf, weights=weights_fn)
    rend = Renderer(psf, (h, w), oversample=3, levels=1, dtype=torch.float64)

    # 1. Noiseless flux recovery including beside a masked hole
    sky = torch.full((h, w), 500.0, dtype=torch.float64)
    var = torch.full((h, w), 25.0, dtype=torch.float64)
    mask = torch.ones((h, w), dtype=torch.bool)
    mask[80:84, 80:84] = False

    centers = torch.tensor(
        [[35.3, 42.7], [110.8, 125.1], [77.5, 81.2]], dtype=torch.float64
    )
    true_flux = torch.tensor([1200.0, 450.0, 800.0], dtype=torch.float64)
    coeffs = weights_fn(centers[:, 0], centers[:, 1]) * true_flux[:, None]
    image = sky + rend(centers, torch.zeros((3, 2, 2), dtype=torch.float64), coeffs)

    me = M.MatchedExposure(image, var, response, background=sky, mask=mask)
    for mode in ("direct", "map"):
        mv = me.at(centers[:, 0], centers[:, 1], mode=mode)
        rel_err = ((mv.flux - true_flux) / true_flux).abs().max()
        assert float(rel_err) < 1e-4, f"{mode}: flux rel_err={rel_err:.2e}"

    # 2. Pure Gaussian noise -> z has mean ~0 and std ~1
    noise = torch.randn((h, w), dtype=torch.float64) * torch.sqrt(var)
    me_noise = M.MatchedExposure(sky + noise, var, response, background=sky, mask=mask)
    gy, gx = torch.meshgrid(
        torch.linspace(15.0, h - 16.0, 20, dtype=torch.float64),
        torch.linspace(15.0, w - 16.0, 20, dtype=torch.float64),
        indexing="ij",
    )
    mv_n = me_noise.at(gx, gy, mode="map")
    z = mv_n.snr[mv_n.valid]
    assert abs(float(z.mean())) < 0.25
    assert 0.85 < float(z.std()) < 1.15


def test_out_of_bounds_and_invalid_pixels():
    """Out-of-bounds and NaN coordinates return inside=False, valid=False, zero snr, nan flux."""
    h, w = 64, 64
    psf = PSFModes.gaussian(1.5, oversample=4, half_width=7, dtype=torch.float64)
    data = torch.randn((h, w), dtype=torch.float64)
    var = torch.ones((h, w), dtype=torch.float64)
    me = M.MatchedExposure(data, var, psf)

    x = torch.tensor([-1.0, 32.5, 64.0, float("nan"), 10.2], dtype=torch.float64)
    y = torch.tensor([10.0, 32.5, 10.0, 20.0, 100.0], dtype=torch.float64)
    mv = me.at(x, y, mode="direct")
    expected_in = torch.tensor([False, True, False, False, False])
    assert torch.equal(mv.inside, expected_in)
    assert torch.equal(mv.valid, expected_in)
    assert bool((mv.snr[~expected_in] == 0.0).all())
    assert bool(torch.isnan(mv.flux[~expected_in]).all())
    assert bool(torch.isinf(mv.flux_error[~expected_in]).all())


@pytest.mark.parametrize("mode", ["direct", "map"])
def test_gradients_wrt_positions_and_data(mode: str):
    """Autograd gradients match central finite differences in both direct and map modes."""
    torch.manual_seed(99)
    h, w = 64, 64
    psf = PSFModes.gaussian(1.6, oversample=4, half_width=7, dtype=torch.float64)
    data = torch.randn((h, w), dtype=torch.float64, requires_grad=True)
    var = 1.0 + 0.5 * torch.rand((h, w), dtype=torch.float64)
    x = torch.tensor([22.3, 41.7], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([31.4, 19.8], dtype=torch.float64, requires_grad=True)

    me = M.MatchedExposure(data, var, psf)
    mv = me.at(x, y, mode=mode)
    loss = (mv.psi * torch.tensor([1.0, -0.7], dtype=torch.float64)).sum() + (
        mv.phi * torch.tensor([0.3, 0.5], dtype=torch.float64)
    ).sum()
    gx, gy, gd = torch.autograd.grad(loss, (x, y, data))

    eps = 1e-5
    with torch.no_grad():
        for i in range(2):
            xp = x.detach().clone()
            xm = x.detach().clone()
            xp[i] += eps
            xm[i] -= eps
            mvp = me.at(xp, y.detach(), mode=mode)
            mvm = me.at(xm, y.detach(), mode=mode)
            lp = (mvp.psi * torch.tensor([1.0, -0.7], dtype=torch.float64)).sum() + (
                mvp.phi * torch.tensor([0.3, 0.5], dtype=torch.float64)
            ).sum()
            lm = (mvm.psi * torch.tensor([1.0, -0.7], dtype=torch.float64)).sum() + (
                mvm.phi * torch.tensor([0.3, 0.5], dtype=torch.float64)
            ).sum()
            fd = (lp - lm) / (2 * eps)
            assert abs(float(gx[i] - fd)) < 1e-4 * (1.0 + abs(float(fd)))

    # Check data gradient at a couple of pixels near (22, 31)
    with torch.no_grad():
        for py, px in ((31, 22), (32, 23)):
            dp = data.detach().clone()
            dm = data.detach().clone()
            dp[py, px] += eps
            dm[py, px] -= eps
            lp = (
                M.matched_values(dp, var, psf, x.detach(), y.detach(), mode=mode).psi
                * torch.tensor([1.0, -0.7], dtype=torch.float64)
            ).sum()
            lm = (
                M.matched_values(dm, var, psf, x.detach(), y.detach(), mode=mode).psi
                * torch.tensor([1.0, -0.7], dtype=torch.float64)
            ).sum()
            fd = (lp - lm) / (2 * eps)
            assert abs(float(gd[py, px] - fd)) < 1e-5 * (1.0 + abs(float(fd)))


def test_integration_with_measured_psf():
    """MeasuredPSF.response plugs directly into MatchedExposure and recovers star fluxes."""
    torch.manual_seed(11)
    h, w = 128, 128
    true_psf = PSFModes.gaussian(1.4, oversample=4, half_width=7, dtype=torch.float64)
    rend = Renderer(true_psf, (h, w), oversample=3, levels=1, dtype=torch.float64)

    # Place 25 clean bright stars on a grid with jitter
    gy, gx = torch.meshgrid(
        torch.linspace(18.0, h - 19.0, 5, dtype=torch.float64),
        torch.linspace(18.0, w - 19.0, 5, dtype=torch.float64),
        indexing="ij",
    )
    sx = gx.reshape(-1) + 0.6 * (torch.rand(25, dtype=torch.float64) - 0.5)
    sy = gy.reshape(-1) + 0.6 * (torch.rand(25, dtype=torch.float64) - 0.5)
    fluxes = torch.full((25,), 5000.0, dtype=torch.float64)
    var = torch.full((h, w), 4.0, dtype=torch.float64)
    img = rend(
        torch.stack([sx, sy], dim=-1),
        torch.zeros((25, 2, 2), dtype=torch.float64),
        fluxes[:, None],
    )
    img = img + torch.randn((h, w), dtype=torch.float64) * 2.0

    sf = StarField(
        data=img.to(torch.float32), variance=var.to(torch.float32), x=sx, y=sy
    )
    measured = measure_psf(sf, radius=6, order=0, folds=3)

    me = M.MatchedExposure(
        img.to(torch.float32), var.to(torch.float32), measured.response
    )
    mv_dir = me.at(sx, sy, mode="direct")
    mv_map = me.at(sx, sy, mode="map")
    assert (
        float(((mv_dir.psi - mv_map.psi).abs() / mv_dir.psi.abs().max()).max()) < 1e-4
    )
    assert (
        float(((mv_dir.phi - mv_map.phi).abs() / mv_dir.phi.abs().max()).max()) < 1e-4
    )
    # Fluxes recovered within ~2% (noise + PSF measurement scatter)
    assert (
        float(
            (
                (mv_map.flux - fluxes.to(torch.float32)).abs()
                / fluxes.to(torch.float32)
            ).median()
        )
        < 0.02
    )


def test_read_and_summarize_exposures_leave_one_out():
    """T2 reads multiple dithered/rotated exposures in native pixels and leaves one out exactly."""
    torch.manual_seed(55)
    h, w = 96, 96
    ra0, dec0 = 120.5, 21.2
    # 4 overlapping exposures with different dithers, rotations, and PSFs, plus 1 far away
    configs = [
        (ra0, dec0, 0.0, 1.3),
        (ra0 + 0.0005, dec0 - 0.0004, 15.0, 1.6),
        (ra0 - 0.0004, dec0 + 0.0006, -22.0, 2.0),
        (ra0 + 0.0002, dec0 + 0.0003, 5.0, 1.5),
        (ra0 + 2.0, dec0 + 2.0, 0.0, 1.5),  # non-overlapping
    ]
    star_ra = torch.tensor([ra0, ra0 + 0.0008, ra0 - 0.0007], dtype=torch.float64)
    star_dec = torch.tensor([dec0, dec0 - 0.0006, dec0 + 0.0005], dtype=torch.float64)
    true_flux = torch.tensor([1000.0, 600.0, 900.0], dtype=torch.float64)

    exposures = []
    for idx, (cra, cdec, rot, sig) in enumerate(configs):
        wcs = _tan_wcs(cra, cdec, h, w, rot_deg=rot)
        psf = PSFModes.gaussian(sig, oversample=4, half_width=8, dtype=torch.float64)
        rend = Renderer(psf, (h, w), oversample=3, levels=1, dtype=torch.float64)
        sx, sy = wcs.world_to_pixel(star_ra, star_dec)
        in_e = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        img = torch.zeros((h, w), dtype=torch.float32)
        if bool(in_e.any()):
            pts = torch.stack([sx[in_e], sy[in_e]], dim=-1)
            fl = true_flux[in_e, None]
            img = rend(
                pts, torch.zeros((pts.shape[0], 2, 2), dtype=torch.float64), fl
            ).to(torch.float32)
        # Put a huge outlier in exposure 2 at star 0 to test float64 leave-one-out cancellation safety
        if idx == 2:
            ix, iy = int(round(float(sx[0]))), int(round(float(sy[0])))
            img[iy, ix] += 1e5
        var = torch.full((h, w), 4.0, dtype=torch.float32)
        exposures.append(
            Exposure(data=img, variance=var, wcs=wcs, response=Response(psf), band="r")
        )

    # Read all exposures at star sky coordinates (plus one off-sky query)
    q_ra = torch.cat([star_ra, torch.tensor([ra0 + 5.0], dtype=torch.float64)])
    q_dec = torch.cat([star_dec, torch.tensor([dec0 + 5.0], dtype=torch.float64)])
    mv_all = M.read_exposures(exposures, q_ra, q_dec, batch_size=2)
    assert mv_all.psi.shape == (5, 4)
    # Overlapping exposures 0, 1, 3 recover exact flux of all 3 stars
    for e_idx in (0, 1, 3):
        rel = (
            (
                (mv_all.flux[e_idx, :3] - true_flux.to(torch.float32))
                / true_flux.to(torch.float32)
            )
            .abs()
            .max()
        )
        assert float(rel) < 2e-4
        assert not bool(mv_all.inside[e_idx, 3])
    # Non-overlapping exposure 4 covers none of the query points
    assert not bool(mv_all.inside[4].any())

    # Summarize with groups and verify leave-one-out without() matches exclude= exactly
    groups = [0, 0, 1, 1, 0]
    full = M.summarize_exposures(
        exposures, q_ra, q_dec, groups=groups, n_groups=2, batch_size=2
    )
    excl2 = M.summarize_exposures(
        exposures, q_ra, q_dec, groups=groups, n_groups=2, exclude=2
    )
    mv2 = M.MatchedExposure.from_exposure(exposures[2]).at_sky(q_ra, q_dec)
    loo2 = full.without(mv2, group=1)

    assert torch.allclose(loo2.sum_psi, excl2.sum_psi, rtol=1e-6, atol=1e-6)
    assert torch.allclose(loo2.sum_phi, excl2.sum_phi, rtol=1e-6, atol=1e-6)
    assert torch.allclose(loo2.sum_z2, excl2.sum_z2, rtol=1e-5, atol=1e-4)
    assert torch.equal(loo2.count, excl2.count)

    # Also test summarize_pixels on detector coordinates
    px = torch.tensor([30.5, 48.0, 70.2], dtype=torch.float64)
    py = torch.tensor([25.1, 48.0, 60.8], dtype=torch.float64)
    pix_sum = M.summarize_pixels(exposures[:4], px, py, groups=[0, 0, 1, 1])
    assert pix_sum.count.shape == (2, 3)
    assert bool((pix_sum.count == 2).all())


def test_subregion_bounds_parity_with_full_frame():
    """prepare(bounds=...) matches full-frame prepare() to < 1e-6 with spatially varying PSF."""
    torch.manual_seed(321)
    h, w = 200, 220
    psf = PSFModes.gaussian(
        1.5, oversample=4, half_width=8, shape_modes=True, dtype=torch.float64
    )
    resp = Response(psf, weights=_spatial_weights(h, w))
    data = torch.randn((h, w), dtype=torch.float64)
    var = 10.0 + 5.0 * torch.rand((h, w), dtype=torch.float64)
    mask = torch.rand((h, w)) > 0.03

    me_full = M.MatchedExposure(data, var, resp, mask=mask).prepare()
    me_sub = M.MatchedExposure(data, var, resp, mask=mask)

    x = 60.0 + 50.0 * torch.rand(100, dtype=torch.float64)
    y = 70.0 + 40.0 * torch.rand(100, dtype=torch.float64)
    mv_full = me_full.at(x, y, mode="map")
    mv_sub = me_sub.at(x, y, mode="map")  # automatically uses sub-region bounds

    assert me_sub._map_bounds is not None and me_sub._map_bounds != (0, h, 0, w)
    assert (
        float((mv_full.psi - mv_sub.psi).abs().max() / mv_full.psi.abs().max()) < 1e-6
    )
    assert (
        float((mv_full.phi - mv_sub.phi).abs().max() / mv_full.phi.abs().max()) < 1e-6
    )


def test_matched_trend_joint_seeing_colour_parity():
    """Streaming float64 (FWHM^2, ln lambda) trend matches brute-force weighted ridge to <1e-10."""
    torch.manual_seed(2026)
    n_exp = 14
    shape = (4, 5)
    # Realistic multi-band Rubin/CFHT covariates: seeing area u (arcsec^2) and ln(lambda/640nm)
    u_vals = 0.35 + 0.90 * torch.rand(n_exp, dtype=torch.float64)
    wls = torch.tensor(
        [
            480.0,
            480.0,
            480.0,
            620.0,
            620.0,
            620.0,
            620.0,
            750.0,
            750.0,
            750.0,
            750.0,
            870.0,
            870.0,
            870.0,
        ],
        dtype=torch.float64,
    )
    c_vals = torch.log(wls / 640.0)
    covs = torch.stack([u_vals, c_vals], dim=-1)  # (E, 2)

    # True underlying spatially varying star/galaxy fluxes: f_i = f0 + b_u * u_i + b_c * c_i
    true_c0 = 10.0 + 30.0 * torch.rand(shape, dtype=torch.float64)
    true_bu = -4.0 + 12.0 * torch.rand(shape, dtype=torch.float64)
    true_bc = -25.0 + 50.0 * torch.rand(shape, dtype=torch.float64)

    phi_all = 0.5 + 2.0 * torch.rand((n_exp, *shape), dtype=torch.float64)
    valid_all = torch.rand((n_exp, *shape)) > 0.10
    valid_all[:, 0, 0] = True  # ensure at least one fully valid cell
    noise = torch.randn((n_exp, *shape), dtype=torch.float64)
    f_true = (
        true_c0[None]
        + true_bu[None] * u_vals[:, None, None]
        + true_bc[None] * c_vals[:, None, None]
    )
    psi_all = f_true * phi_all + torch.sqrt(phi_all) * noise

    # Accumulate streaming trend
    reg = M.MatchedTrend.zeros(shape, n_covariates=2)
    mvs = []
    for i in range(n_exp):
        mv_i = M.MatchedValues(psi=psi_all[i], phi=phi_all[i], inside=valid_all[i])
        mvs.append(mv_i)
        reg.update_(mv_i, covs[i])

    # Leave exposure e_test strictly out and compare against independent brute-force solve!
    e_test = 5
    reg_loo = reg.without(mvs[e_test], covs[e_test])
    reg_direct = M.MatchedTrend.zeros(shape, n_covariates=2)
    for i in range(n_exp):
        if i != e_test:
            reg_direct.update_(mvs[i], covs[i])
    assert float((reg_loo.sum_phi - reg_direct.sum_phi).abs().max()) < 1e-12
    assert float((reg_loo.sum_phi_xx - reg_direct.sum_phi_xx).abs().max()) < 1e-12

    ridge = 0.002
    scales_in = torch.tensor([1.0, 1.0], dtype=torch.float64)
    phi_e = phi_all[e_test]

    # Without precision: uncapped flux_error in flux units, snr & relative variances are None
    pred_no_p = reg_loo.predict(
        covs[e_test],
        ridge=ridge,
        min_count_for_slopes=5,
        feature_scales=scales_in,
    )
    assert pred_no_p.snr is None
    assert pred_no_p.relative_variance is None
    assert pred_no_p.leverage_variance is None

    # With precision: snr, relative_variance, leverage_variance match exact identity
    pred = reg_loo.predict(
        covs[e_test],
        precision=phi_e,
        ridge=ridge,
        min_count_for_slopes=5,
        feature_scales=scales_in,
    )
    assert pred.snr is not None
    assert pred.relative_variance is not None
    assert pred.leverage_variance is not None
    assert torch.allclose(pred.flux, pred_no_p.flux, atol=1e-14)
    assert torch.allclose(pred.flux_error, pred_no_p.flux_error, atol=1e-14)
    assert torch.allclose(
        phi_e * pred.flux_error.square(),
        pred.relative_variance + pred.leverage_variance,
        rtol=1e-12,
        atol=1e-12,
    )

    # Independent brute-force check at pixel (0, 0)
    mask_idx = [i for i in range(n_exp) if i != e_test and bool(valid_all[i, 0, 0])]
    ph = torch.tensor([float(phi_all[i, 0, 0]) for i in mask_idx], dtype=torch.float64)
    ps = torch.tensor([float(psi_all[i, 0, 0]) for i in mask_idx], dtype=torch.float64)
    X = covs[mask_idx]  # (M, 2)
    f0_ref = ps.sum() / ph.sum()
    xbar_ref = (ph[:, None] * X).sum(dim=0) / ph.sum()
    Xc = X - xbar_ref[None, :]
    C_ref = (Xc * ph[:, None]).T @ Xc
    d_ref = ((ps - f0_ref * ph)[:, None] * Xc).sum(dim=0)
    lam_ref = ridge * ph.sum() * torch.eye(2, dtype=torch.float64)
    beta_ref = torch.linalg.solve(C_ref + lam_ref, d_ref)
    dx_ref = covs[e_test] - xbar_ref
    f_pred_ref = f0_ref + (beta_ref * dx_ref).sum()
    f_hat_i = f0_ref + Xc @ beta_ref
    rss_ref = (ph * (ps / ph - f_hat_i).square()).sum()
    chi_ref = torch.sqrt(rss_ref / (len(mask_idx) - 3) + 1e-6)
    lev_quad_ref = dx_ref @ torch.linalg.solve(C_ref + lam_ref, dx_ref)
    flux_err_ref = torch.sqrt(1.0 / ph.sum() + lev_quad_ref)
    var_lev_ref = phi_e[0, 0] * lev_quad_ref

    assert abs(float(pred.flux[0, 0] - f_pred_ref)) < 1e-10
    assert abs(float(pred.flux_error[0, 0] - flux_err_ref)) < 1e-10
    assert float((pred.slopes[0, 0] - beta_ref).abs().max()) < 1e-10
    assert abs(float(pred.chi[0, 0] - chi_ref)) < 1e-10
    assert abs(float(pred.leverage_variance[0, 0] - var_lev_ref)) < 1e-10


def test_matched_trend_single_band_and_small_count_limits():
    """Single-band constant wavelength yields exact zero colour slope; small count disables slopes."""
    torch.manual_seed(9)
    n_exp = 8
    shape = (3, 3)
    u_vals = 0.4 + 0.6 * torch.rand(n_exp, dtype=torch.float64)
    c_const = torch.zeros(n_exp, dtype=torch.float64)  # single band!

    reg_2d = M.MatchedTrend.zeros(shape, n_covariates=2)
    reg_1d = M.MatchedTrend.zeros(shape, n_covariates=1)
    for i in range(n_exp):
        phi = 1.0 + torch.rand(shape, dtype=torch.float64)
        psi = (5.0 + 3.0 * u_vals[i]) * phi + torch.sqrt(phi) * torch.randn(
            shape, dtype=torch.float64
        )
        mv = M.MatchedValues(
            psi=psi, phi=phi, inside=torch.ones(shape, dtype=torch.bool)
        )
        reg_2d.update_(mv, [float(u_vals[i]), float(c_const[i])])
        reg_1d.update_(mv, [float(u_vals[i])])

    phi_e = torch.ones(shape, dtype=torch.float64)
    p2 = reg_2d.predict(
        [0.75, 0.0], precision=phi_e, ridge=0.002, min_count_for_slopes=5
    )
    p1 = reg_1d.predict([0.75], precision=phi_e, ridge=0.002, min_count_for_slopes=5)

    # Constant colour covariate must receive exact 0 slope and match 1D seeing regression!
    assert float(p2.slopes[..., 1].abs().max()) < 1e-14
    assert float((p2.flux - p1.flux).abs().max()) < 1e-12

    # Small count (< min_count_for_slopes) disables all slopes and matches inverse-variance mean f0
    p_small = reg_2d.predict([0.75, 0.2], precision=phi_e, min_count_for_slopes=10)
    assert p_small.leverage_variance is not None
    assert float(p_small.slopes.abs().max()) == 0.0
    assert float((p_small.flux - p_small.intercept).abs().max()) < 1e-14
    assert float(p_small.leverage_variance.abs().max()) == 0.0

    # Empty trend returns inf flux_error and None precision fields unless precision is given
    empty = M.MatchedTrend.zeros(shape, n_covariates=2)
    pe = empty.predict([0.75, 0.0])
    assert bool(torch.isinf(pe.flux_error).all())
    assert (
        pe.snr is None and pe.relative_variance is None and pe.leverage_variance is None
    )
    pe_p = empty.predict([0.75, 0.0], precision=phi_e)
    assert pe_p.relative_variance is not None and bool(
        torch.isinf(pe_p.relative_variance).all()
    )


def test_chi_without_worst_single_cr_invariance_and_persistent_scatter():
    """One arbitrary +100 sigma CR changes chi_without_worst by zero; persistent scatter fires."""
    torch.manual_seed(2027)
    n_exp = 14
    shape = (4, 4)
    u_vals = 0.4 + 0.7 * torch.rand(n_exp, dtype=torch.float64)
    c_vals = torch.linspace(-0.3, 0.3, n_exp, dtype=torch.float64)
    covs = torch.stack([u_vals, c_vals], dim=-1)

    phi_all = 1.0 + 0.5 * torch.rand((n_exp, *shape), dtype=torch.float64)
    noise = torch.randn((n_exp, *shape), dtype=torch.float64)
    # Pixel (0, 0): blank sky; Pixel (1, 1): star with linear seeing+colour trend;
    # Pixel (2, 2): persistent 6-sigma scatter (halo/variable star) across ALL exposures
    f_true = torch.zeros((n_exp, *shape), dtype=torch.float64)
    f_true[:, 1, 1] = 20.0 + 4.0 * u_vals - 15.0 * c_vals
    noise[:, 2, 2] *= 6.0
    psi_clean = f_true * phi_all + torch.sqrt(phi_all) * noise

    # Inject a huge +100 sigma cosmic ray in context exposure j*=3 on blank sky (0,0) and star (1,1),
    # and a -100 sigma dead pixel in exposure j*=5 on pixel (0, 1)
    psi_cr = psi_clean.clone()
    psi_cr[3, 0, 0] += 100.0 * torch.sqrt(phi_all[3, 0, 0])
    psi_cr[3, 1, 1] += 100.0 * torch.sqrt(phi_all[3, 1, 1])
    psi_cr[5, 0, 1] -= 100.0 * torch.sqrt(phi_all[5, 0, 1])

    # Build streaming trends with CRs, and reference trends literally omitting the CR exposure
    reg_cr = M.MatchedTrend.zeros(shape, n_covariates=2)
    reg_no3 = M.MatchedTrend.zeros(shape, n_covariates=2)
    reg_no5 = M.MatchedTrend.zeros(shape, n_covariates=2)
    mvs_cr = []
    for i in range(n_exp):
        mv = M.MatchedValues(
            psi=psi_cr[i], phi=phi_all[i], inside=torch.ones(shape, dtype=torch.bool)
        )
        mvs_cr.append(mv)
        reg_cr.update_(mv, covs[i])
        if i != 3:
            reg_no3.update_(mv, covs[i])
        if i != 5:
            reg_no5.update_(mv, covs[i])

    # Leave exposure 0 out (not the CR exposure) and also test leaving exposure 3 (CR itself!) out
    e_test = 0
    phi_e = phi_all[e_test]
    p_cr = reg_cr.without(mvs_cr[e_test], covs[e_test]).predict(
        covs[e_test], precision=phi_e
    )
    p_no3 = reg_no3.without(mvs_cr[e_test], covs[e_test]).predict(
        covs[e_test], precision=phi_e
    )
    p_no5 = reg_no5.without(mvs_cr[e_test], covs[e_test]).predict(
        covs[e_test], precision=phi_e
    )

    # Full chi explodes > 25 on the +100 sigma CR, whereas chi_without_worst matches CR-omitted chi!
    assert float(p_cr.chi[0, 0]) > 25.0
    assert float(p_cr.chi[1, 1]) > 25.0
    assert float(p_cr.chi[0, 1]) > 25.0
    assert abs(float(p_cr.chi_without_worst[0, 0] - p_no3.chi[0, 0])) < 1e-10
    assert abs(float(p_cr.chi_without_worst[1, 1] - p_no3.chi[1, 1])) < 1e-10
    assert abs(float(p_cr.chi_without_worst[0, 1] - p_no5.chi[0, 1])) < 1e-10

    # Persistent scatter at (2, 2) fires strongly in BOTH chi and chi_without_worst!
    assert float(p_cr.chi[2, 2]) > 3.0
    assert float(p_cr.chi_without_worst[2, 2]) > 3.0

    # Leaving out exposure 3 itself promotes the 2nd-highest exposure cleanly (exact LOO!)
    p_drop3 = reg_cr.without(mvs_cr[3], covs[3]).predict(covs[3], precision=phi_all[3])
    assert float(p_drop3.chi[0, 0]) < 2.5
    assert float(p_drop3.chi_without_worst[0, 0]) <= float(p_drop3.chi[0, 0]) + 1e-12

    # Also verify MatchedSummary.chi_without_worst() on constant-flux streaming summary
    s_psi = psi_cr.sum(0, keepdim=True)
    s_phi = phi_all.sum(0, keepdim=True)
    s_z2 = (psi_cr.square() / phi_all).sum(0, keepdim=True)
    cnt = torch.full((1, *shape), n_exp, dtype=torch.int64)
    ep = torch.zeros((1, *shape, 4), dtype=torch.float64)
    eq = torch.zeros((1, *shape, 4), dtype=torch.float64)
    for i in range(n_exp):
        M._update_extremes_(
            ep[0], eq[0], psi_cr[i], phi_all[i], torch.ones(shape, dtype=torch.bool)
        )
    ms = M.MatchedSummary(s_psi, s_phi, s_z2, cnt, ep, eq)
    assert float(ms.chi()[0, 0, 0]) > 25.0
    assert float(ms.chi_without_worst()[0, 0, 0]) < 2.5
    assert float(ms.chi_without_worst()[0, 2, 2]) > 3.0


def test_source_shape_exactness_and_artifact_rejection():
    """Verify < 1e-4 PSF exactness (point & trailed) and crisp rejection of CRs, halos, and dipoles."""
    from torchsky.experimental.trailed import TrailedRenderer

    torch.manual_seed(2028)
    h, w = 96, 96
    sigma_psf = 1.6
    psf = PSFModes.gaussian(sigma_psf, oversample=4, half_width=9, dtype=torch.float64)
    rend = Renderer(psf, (h, w), oversample=3, levels=1, dtype=torch.float64)
    trend = TrailedRenderer(psf, (h, w), oversample=3, levels=1, dtype=torch.float64)
    var = torch.full((h, w), 4.0, dtype=torch.float64)
    zero_cov = torch.zeros((1, 2, 2), dtype=torch.float64)

    # 1. Exact noiseless point PSF -> reduced_chi2 < 1e-4, sharpness == 1.0, dipole_snr < 1e-2, offset < 1e-3
    pt = torch.tensor([[42.3, 47.8]], dtype=torch.float64)
    true_flux = 500.0
    img_pt = rend(pt, zero_cov, torch.tensor([[true_flux]], dtype=torch.float64))
    me_pt = M.MatchedExposure(img_pt, var, psf)
    m_pt = me_pt.source_shape(pt[:, 0], pt[:, 1], half_size=5)
    assert isinstance(m_pt, M.SourceShape)
    assert bool(m_pt.inside.all())
    assert float(m_pt.reduced_chi2[0]) < 1e-4
    assert abs(float(m_pt.sharpness[0]) - 1.0) < 1e-3
    assert float(m_pt.dipole_snr[0]) < 1e-2
    assert float(m_pt.offset[0]) < 1e-3
    assert abs(float(m_pt.flux[0]) - true_flux) / true_flux < 1e-4
    assert abs(float(m_pt.values.flux[0]) - true_flux) / true_flux < 1e-4

    # 2. Exact noiseless trailed PSF -> reduced_chi2 < 1e-3, sharpness == 1.0, flux exact < 1e-3
    disp = torch.tensor([[6.4, -3.2]], dtype=torch.float64)
    img_tr = trend.render(pt, disp, torch.tensor([true_flux], dtype=torch.float64))
    me_tr = M.MatchedExposure(img_tr, var, psf)
    m_tr = me_tr.source_shape(
        pt[:, 0], pt[:, 1], dx=disp[:, 0], dy=disp[:, 1], half_size=5
    )
    assert float(m_tr.reduced_chi2[0]) < 1e-3
    assert abs(float(m_tr.sharpness[0]) - 1.0) < 1e-3
    assert abs(float(m_tr.flux[0]) - true_flux) / true_flux < 1e-3

    # 3. Sharp 1-pixel cosmic ray -> huge reduced_chi2 and sharpness ~ 1.5
    img_cr = torch.zeros((h, w), dtype=torch.float64)
    img_cr[48, 42] = 200.0
    m_cr = M.source_shape(
        M.MatchedExposure(img_cr, var, psf),
        torch.tensor([42.0], dtype=torch.float64),
        torch.tensor([48.0], dtype=torch.float64),
        half_size=5,
    )
    assert float(m_cr.reduced_chi2[0]) > 50.0
    assert float(m_cr.sharpness[0]) > 1.35

    # 4. Broad 2.5x wider halo -> sharpness < 0.88 and high reduced_chi2
    psf_wide = PSFModes.gaussian(
        2.5 * sigma_psf, oversample=4, half_width=12, dtype=torch.float64
    )
    rend_wide = Renderer(psf_wide, (h, w), oversample=3, levels=1, dtype=torch.float64)
    img_halo = rend_wide(pt, zero_cov, torch.tensor([[1500.0]], dtype=torch.float64))
    m_halo = M.MatchedExposure(img_halo, var, psf).source_shape(
        pt[:, 0], pt[:, 1], half_size=5
    )
    assert float(m_halo.sharpness[0]) < 0.88
    assert float(m_halo.reduced_chi2[0]) > 5.0

    # 5. Miscentered PSF (shifted by +0.8 px in x) -> high dipole_snr and dx ~ +0.8 px
    pt_shift = torch.tensor([[43.1, 47.8]], dtype=torch.float64)
    img_sh = rend(pt_shift, zero_cov, torch.tensor([[true_flux]], dtype=torch.float64))
    m_sh = M.MatchedExposure(img_sh, var, psf).source_shape(
        pt[:, 0], pt[:, 1], half_size=5
    )
    assert float(m_sh.dipole_snr[0]) > 10.0
    assert 0.5 < float(m_sh.dx[0]) < 1.1

    # 6. Gaussian noise + true PSF -> E[reduced_chi2] ~ 1.0
    noise_img = img_pt + torch.randn((h, w), dtype=torch.float64) * 2.0
    m_noisy = M.MatchedExposure(noise_img, var, psf).source_shape(
        pt[:, 0], pt[:, 1], half_size=5
    )
    assert 0.5 < float(m_noisy.reduced_chi2[0]) < 1.7


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_small_symmetric_solve_does_not_depend_on_units(d: int):
    # A 3 x 3 determinant is the product of three variances, so a floor on it must not
    # act on fluxes in large units, or on one covariate that is far larger than the others.
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(40, d, dtype=torch.float64, generator=gen)
    rhs = torch.randn(d, dtype=torch.float64, generator=gen)
    cov = x.T @ x
    want = torch.linalg.solve(cov, rhs)
    flux = torch.tensor([1.0, 1e-13, 1e-20, 1e12], dtype=torch.float64)
    first = torch.tensor([1.0, 1e3, 1e6], dtype=torch.float64)
    unit = torch.ones(4, 3, d, dtype=torch.float64)
    unit[..., 0] = first
    phi = flux[:, None, None]
    mat = phi[..., None] * unit[..., :, None] * cov * unit[..., None, :]
    got = M._solve_sym_small(mat, phi * unit * rhs) * unit
    torch.testing.assert_close(got, want.expand_as(got), rtol=1e-10, atol=0.0)
