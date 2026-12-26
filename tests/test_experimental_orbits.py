"""Tests for torchsky.experimental.orbits (T4: two-body orbits & observers)."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.experimental.orbits import (
    C_AU_DAY,
    GM_BARY,
    GM_SUN,
    OBSERVATORIES,
    bk_to_cartesian,
    cartesian_to_bk,
    observer_pv_icrs,
    predict_sky,
    propagate_two_body,
)


def _energy_and_angmom(r: torch.Tensor, v: torch.Tensor, mu: float):
    rn = torch.linalg.vector_norm(r, dim=-1)
    v2 = (v * v).sum(dim=-1)
    energy = 0.5 * v2 - mu / rn
    h = torch.linalg.cross(r, v, dim=-1)
    return energy, h


@pytest.mark.parametrize(
    "name,r0,v0,dt_days",
    [
        # Circular Kuiper belt object at 42 au over 400 days
        (
            "circular_kbo",
            [42.0, 0.0, 0.0],
            [0.0, math.sqrt(GM_BARY / 42.0), 0.0],
            [0.0, 10.0, 120.0, 400.0, -90.0],
        ),
        # Eccentric TNO (e = 0.7, q = 30 au) over 2 years
        (
            "eccentric_tno",
            [30.0, 0.0, 0.0],
            [0.0, math.sqrt(1.7 * GM_BARY / 30.0), 0.0005],
            [0.0, 30.0, 365.0, 730.0],
        ),
        # Exact parabolic comet (e = 1.0, q = 1.5 au)
        (
            "parabolic",
            [1.5, 0.0, 0.0],
            [0.0, math.sqrt(2.0 * GM_SUN / 1.5), 0.0],
            [-60.0, -5.0, 0.0, 5.0, 60.0, 200.0],
        ),
        # Hyperbolic interstellar object (v_inf = 40 km/s ~ 0.023 au/day, q = 2.0 au)
        (
            "interstellar",
            [2.0, 0.0, 0.0],
            [0.0, math.sqrt(2.0 * GM_SUN / 2.0 + 0.023**2), 0.004],
            [-100.0, -10.0, 0.0, 15.0, 150.0],
        ),
    ],
)
def test_two_body_invariants_and_reversibility(name, r0, v0, dt_days):
    mu = GM_SUN if name in ("parabolic", "interstellar") else GM_BARY
    r0_t = torch.tensor(r0, dtype=torch.float64)
    v0_t = torch.tensor(v0, dtype=torch.float64)
    dt_t = torch.tensor(dt_days, dtype=torch.float64)

    r, v = propagate_two_body(r0_t, v0_t, dt_t, mu=mu)
    e0, h0 = _energy_and_angmom(r0_t, v0_t, mu)
    e1, h1 = _energy_and_angmom(r, v, mu)

    assert torch.allclose(e1, e0.expand_as(e1), atol=1e-13, rtol=1e-12)
    assert torch.allclose(h1, h0.expand_as(h1), atol=1e-13, rtol=1e-12)

    # Time reversibility: propagate back by -dt
    r_back, v_back = propagate_two_body(r, v, -dt_t, mu=mu)
    assert torch.allclose(r_back, r0_t.expand_as(r_back), atol=1e-11, rtol=1e-11)
    assert torch.allclose(v_back, v0_t.expand_as(v_back), atol=1e-12, rtol=1e-11)


def test_two_body_matches_rk4_reference():
    """Verify universal-variable propagation against independent 4th-order Runge-Kutta integration."""
    r0 = torch.tensor([1.8, -0.5, 0.3], dtype=torch.float64)
    v0 = torch.tensor([0.005, 0.022, 0.006], dtype=torch.float64)  # hyperbolic ISO!
    dt = 45.0
    n_steps = 4500
    h = dt / n_steps

    r_rk, v_rk = r0.clone(), v0.clone()

    def acc(pos):
        return -GM_SUN * pos / (pos.norm() ** 3)

    for _ in range(n_steps):
        k1r, k1v = v_rk, acc(r_rk)
        k2r, k2v = v_rk + 0.5 * h * k1v, acc(r_rk + 0.5 * h * k1r)
        k3r, k3v = v_rk + 0.5 * h * k2v, acc(r_rk + 0.5 * h * k2r)
        k4r, k4v = v_rk + h * k3v, acc(r_rk + h * k3r)
        r_rk = r_rk + (h / 6.0) * (k1r + 2 * k2r + 2 * k3r + k4r)
        v_rk = v_rk + (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

    r_uv, v_uv = propagate_two_body(
        r0, v0, torch.tensor(dt, dtype=torch.float64), mu=GM_SUN
    )
    assert torch.allclose(r_uv, r_rk, atol=1e-11, rtol=1e-11)
    assert torch.allclose(v_uv, v_rk, atol=1e-12, rtol=1e-11)


def test_two_body_gradcheck_all_energies():
    """Verify exact implicit-differentiation autograd gradients for bound, parabolic, and hyperbolic orbits."""
    r0 = torch.tensor(
        [[40.0, 1.0, -0.5], [1.5, 0.2, 0.1], [2.0, -0.3, 0.4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    v0 = torch.tensor(
        [
            [0.0, math.sqrt(GM_BARY / 40.0), 1e-4],
            [0.0, math.sqrt(2.0 * GM_BARY / 1.52), 0.0],
            [0.002, 0.024, 0.003],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    dt = torch.tensor([120.0, 25.0, 40.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda r, v, t: propagate_two_body(r, v, t, mu=GM_BARY),
        (r0, v0, dt),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_observer_pv_matches_astropy_cfht():
    """Compare observer_pv_icrs against astropy Earth barycentric + topocentric at CFHT."""
    from astropy.coordinates import EarthLocation, get_body_barycentric
    from astropy.time import Time
    import astropy.units as u

    mjds = torch.tensor([59852.35, 60080.42, 60500.15, 60850.25], dtype=torch.float64)
    pos_ts, vel_ts, tt_ts = observer_pv_icrs(mjds, site="cfht")

    site = OBSERVATORIES["cfht"]
    loc = EarthLocation.from_geodetic(
        lon=float(site.lon_deg) * u.deg,
        lat=float(site.lat_deg) * u.deg,
        height=float(site.height_m) * u.m,
    )
    t = Time(mjds.numpy(), format="mjd", scale="utc")
    earth = get_body_barycentric("earth", t.tdb).xyz.to(u.au).value.T
    topo = loc.get_gcrs_posvel(t)[0].xyz.to(u.au).value.T
    ref = torch.from_numpy(earth + topo)

    diff_km = (pos_ts - ref).norm(dim=-1) * 149_597_870.7
    # ERFA epv00 vs astropy built-in ephemeris agrees within ~20 km (< 5 mas at 5 au)
    assert float(diff_km.max().item()) < 50.0
    # Finite-difference check on observer velocity (short h so Earth rotation curvature is < 1e-9)
    h = 1e-4
    p_plus, _, _ = observer_pv_icrs(mjds + h, site="cfht")
    p_minus, _, _ = observer_pv_icrs(mjds - h, site="cfht")
    vel_fd = (p_plus - p_minus) / (2.0 * h)
    assert torch.allclose(vel_ts, vel_fd, atol=1e-8, rtol=1e-6)


def test_predict_sky_light_time_and_bk_roundtrip():
    """Verify light-travel-time retardation, sky rates, space-observer parallax, and BK roundtrip."""
    mjds = torch.tensor([60200.2, 60200.3, 60215.2, 60245.2], dtype=torch.float64)
    obs_p, obs_v, tt = observer_pv_icrs(mjds, site="rubin")

    # Construct a 42 au KBO via Bernstein-Khushalani coordinates and verify exact roundtrip
    ra0, dec0 = 15.0, -5.0
    bk = (
        torch.tensor(0.001, dtype=torch.float64),
        torch.tensor(-0.002, dtype=torch.float64),
        torch.tensor(1.0 / 42.0, dtype=torch.float64),
        torch.tensor(-2.0e-4, dtype=torch.float64),
        torch.tensor(5.0e-5, dtype=torch.float64),
        torch.tensor(1.0e-5, dtype=torch.float64),
    )
    r0, v0 = bk_to_cartesian(*bk, ra0_deg=ra0, dec0_deg=dec0, obs0_au=obs_p[0])
    bk_rt = cartesian_to_bk(r0, v0, ra0_deg=ra0, dec0_deg=dec0, obs0_au=obs_p[0])
    for a, b in zip(bk, bk_rt):
        assert torch.allclose(a, b, atol=1e-14, rtol=1e-13)

    pred = predict_sky(r0, v0, tt[0], tt, obs_p, obs_v)
    assert pred.ra_deg.shape == (4,)
    assert pred.rate_east_arcsec_hr is not None
    # Light time for 42 au ~ 42 / 173.14 = 0.2426 days (~5.8 hr)
    assert abs(float(pred.light_time_days[0]) - 42.0 / C_AU_DAY) < 0.01

    # Check apparent sky rate against finite difference in RA/Dec over dt = 1e-4 day
    eps_d = 1e-4
    obs_pm, _, _ = observer_pv_icrs(mjds[:1] - eps_d, site="rubin")
    obs_pp, _, _ = observer_pv_icrs(mjds[:1] + eps_d, site="rubin")
    pm = predict_sky(r0, v0, tt[0], tt[:1] - eps_d, obs_pm)
    pp = predict_sky(r0, v0, tt[0], tt[:1] + eps_d, obs_pp)
    dra_fd = (
        ((pp.ra_deg - pm.ra_deg + 180.0) % 360.0 - 180.0)
        * math.cos(math.radians(float(pred.dec_deg[0])))
        * 3600.0
        / (2.0 * eps_d * 24.0)
    )
    ddec_fd = (pp.dec_deg - pm.dec_deg) * 3600.0 / (2.0 * eps_d * 24.0)
    assert pred.rate_east_arcsec_hr is not None
    assert pred.rate_north_arcsec_hr is not None
    assert abs(float(pred.rate_east_arcsec_hr[0] - dra_fd[0])) < 1e-3
    assert abs(float(pred.rate_north_arcsec_hr[0] - ddec_fd[0])) < 1e-3

    # Space-observer parallax check (Euclid ~0.01 au offset from Earth gives ~50" parallax at 42 au!)
    obs_euclid = obs_p[:1] + torch.tensor([[0.0, 0.01, 0.0]], dtype=torch.float64)
    p_ground = predict_sky(r0, v0, tt[0], tt[:1], obs_p[:1])
    p_euclid = predict_sky(r0, v0, tt[0], tt[:1], obs_euclid)
    sep_arcsec = math.hypot(
        float(
            (p_euclid.ra_deg[0] - p_ground.ra_deg[0])
            * math.cos(math.radians(float(p_ground.dec_deg[0])))
            * 3600.0
        ),
        float((p_euclid.dec_deg[0] - p_ground.dec_deg[0]) * 3600.0),
    )
    assert 30.0 < sep_arcsec < 60.0


def test_observer_heliocentric_velocity_and_unknown_site():
    """Verify center='heliocenter' velocity matches d(helio_pos)/dt and unknown site raises ValueError."""
    mjds = torch.tensor([60100.25, 60320.75], dtype=torch.float64)
    p_h, v_h, _ = observer_pv_icrs(mjds, site="cfht", center="heliocenter")
    p_b, v_b, _ = observer_pv_icrs(mjds, site="cfht", center="barycenter")
    # Heliocentric and barycentric Earth velocities differ by Sun's reflex velocity (~7e-6 au/day)
    assert float((v_h - v_b).norm(dim=-1).min().item()) > 1e-6

    h = 1e-4
    p_plus, _, _ = observer_pv_icrs(mjds + h, site="cfht", center="heliocenter")
    p_minus, _, _ = observer_pv_icrs(mjds - h, site="cfht", center="heliocenter")
    v_fd = (p_plus - p_minus) / (2.0 * h)
    assert torch.allclose(v_h, v_fd, atol=1e-9, rtol=1e-7)

    with pytest.raises(ValueError, match="Unknown observatory"):
        observer_pv_icrs(60100.0, site="unknown_telescope")


def test_predict_sky_relativistic_light_time_rate_and_edge_cases():
    """Verify light-time rate factor on fast hyperbolic ISO, batched mu, and incoming hyperbolic guess."""
    # High-speed hyperbolic ISO (~120 km/s = 0.069 au/day, strong radial + transverse motion)
    r0 = torch.tensor([2.5, 1.2, -0.4], dtype=torch.float64)
    v0 = torch.tensor([-0.055, 0.042, -0.015], dtype=torch.float64)
    t0 = torch.tensor(60200.0, dtype=torch.float64)
    obs_p = torch.tensor([0.7, -0.7, 0.0], dtype=torch.float64)
    obs_v = torch.tensor([0.012, 0.012, 0.0], dtype=torch.float64)

    for lt_iters in (0, 2):
        pred = predict_sky(
            r0, v0, t0, t0, obs_p, obs_v, mu=GM_SUN, light_time_iters=lt_iters
        )
        eps = 1e-4
        pm = predict_sky(
            r0,
            v0,
            t0,
            t0 - eps,
            obs_p - eps * obs_v,
            mu=GM_SUN,
            light_time_iters=lt_iters,
        )
        pp = predict_sky(
            r0,
            v0,
            t0,
            t0 + eps,
            obs_p + eps * obs_v,
            mu=GM_SUN,
            light_time_iters=lt_iters,
        )
        dra_fd = (
            ((pp.ra_deg - pm.ra_deg + 180.0) % 360.0 - 180.0)
            * math.cos(math.radians(float(pred.dec_deg)))
            * 3600.0
            / (2.0 * eps * 24.0)
        )
        ddec_fd = (pp.dec_deg - pm.dec_deg) * 3600.0 / (2.0 * eps * 24.0)
        assert pred.rate_east_arcsec_hr is not None
        assert pred.rate_north_arcsec_hr is not None
        # Without the (1 + u.v_obs/c)/(1 + u.v/c) factor, error here is > 0.5"/hr!
        assert abs(float(pred.rate_east_arcsec_hr - dra_fd)) < 1e-4
        assert abs(float(pred.rate_north_arcsec_hr - ddec_fd)) < 1e-4

    # Incoming hyperbolic orbit where Danby denominator approaches cancellation + batched mu
    r_in = torch.tensor([[5.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=torch.float64)
    v_in = torch.tensor([[-0.03, 0.005, 0.0], [-0.03, 0.005, 0.0]], dtype=torch.float64)
    mu_batch = torch.tensor([GM_SUN, GM_BARY], dtype=torch.float64)
    dt_batch = torch.tensor([80.0, 80.0], dtype=torch.float64)
    r_out, v_out = propagate_two_body(r_in, v_in, dt_batch, mu=mu_batch)
    assert bool(torch.isfinite(r_out).all()) and bool(torch.isfinite(v_out).all())
    assert r_out.shape == (2, 3)
    # Different mu must give distinct propagated trajectories
    assert float((r_out[0] - r_out[1]).norm().item()) > 1e-5
