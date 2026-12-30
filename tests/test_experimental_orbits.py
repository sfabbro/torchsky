"""Tests for torchsky.experimental.orbits (T4: two-body orbits & observers)."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.experimental.orbits import (
    AU_M,
    C_AU_DAY,
    GM_BARY,
    GM_SUN,
    OBSERVATORIES,
    ObserverState,
    bk_to_cartesian,
    cartesian_to_bk,
    observer_state,
    predict_astrometric,
    predict_kinematic,
    predict_orbit,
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


def test_observer_state_matches_astropy_cfht():
    """Compare observer_state against astropy Earth barycentric + topocentric at CFHT."""
    from astropy.coordinates import EarthLocation, get_body_barycentric
    from astropy.time import Time
    import astropy.units as u

    mjds = torch.tensor([59852.35, 60080.42, 60500.15, 60850.25], dtype=torch.float64)
    obs = observer_state(mjds, "cfht")
    assert isinstance(obs, ObserverState)
    assert obs.center == "barycenter"
    pos_ts, vel_ts = obs.pos_au, obs.vel_au_per_day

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
    obs_plus = observer_state(mjds + h, "cfht")
    obs_minus = observer_state(mjds - h, "cfht")
    vel_fd = (obs_plus.pos_au - obs_minus.pos_au) / (2.0 * h)
    assert torch.allclose(vel_ts, vel_fd, atol=1e-8, rtol=1e-6)


def test_predict_orbit_light_time_and_bk_roundtrip():
    """Verify light-travel-time retardation, sky rates, space-observer parallax, and BK roundtrip."""
    mjds = torch.tensor([60200.2, 60200.3, 60215.2, 60245.2], dtype=torch.float64)
    obs = observer_state(mjds, "rubin")
    assert obs.mjd_tt is not None
    obs_p, tt = obs.pos_au, obs.mjd_tt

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

    # Passing ObserverState directly supplies pos, vel, and center
    pred = predict_orbit(r0, v0, tt[0], tt, obs)
    assert pred.ra_deg.shape == (4,)
    assert pred.center == "barycenter"
    assert pred.rate_east_arcsec_hr is not None
    # Light time for 42 au ~ 42 / 173.14 = 0.2426 days (~5.8 hr)
    assert abs(float(pred.light_time_days[0]) - 42.0 / C_AU_DAY) < 0.01

    # Check apparent sky rate against finite difference in RA/Dec over dt = 1e-4 day
    eps_d = 1e-4
    obs_pm = observer_state(mjds[:1] - eps_d, "rubin")
    obs_pp = observer_state(mjds[:1] + eps_d, "rubin")
    pm = predict_orbit(r0, v0, tt[0], tt[:1] - eps_d, obs_pm)
    pp = predict_orbit(r0, v0, tt[0], tt[:1] + eps_d, obs_pp)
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
    p_ground = predict_orbit(r0, v0, tt[0], tt[:1], obs_p[:1])
    p_euclid = predict_orbit(r0, v0, tt[0], tt[:1], obs_euclid)
    sep_arcsec = math.hypot(
        float(
            (p_euclid.ra_deg[0] - p_ground.ra_deg[0])
            * math.cos(math.radians(float(p_ground.dec_deg[0])))
            * 3600.0
        ),
        float((p_euclid.dec_deg[0] - p_ground.dec_deg[0]) * 3600.0),
    )
    assert 30.0 < sep_arcsec < 60.0

    # Center mismatch between ObserverState and predict_orbit(center=...) must raise
    with pytest.raises(ValueError, match="center"):
        predict_orbit(r0, v0, tt[0], tt, obs, center="heliocenter")


def test_observer_heliocentric_velocity_and_unknown_site():
    """Verify center='heliocenter' velocity matches d(helio_pos)/dt and unknown site raises ValueError."""
    mjds = torch.tensor([60100.25, 60320.75], dtype=torch.float64)
    obs_h = observer_state(mjds, "cfht", center="heliocenter")
    obs_b = observer_state(mjds, "cfht", center="barycenter")
    assert obs_h.center == "heliocenter" and obs_b.center == "barycenter"
    # Heliocentric and barycentric Earth velocities differ by Sun's reflex velocity (~7e-6 au/day)
    assert (
        float((obs_h.vel_au_per_day - obs_b.vel_au_per_day).norm(dim=-1).min().item())
        > 1e-6
    )

    h = 1e-4
    obs_plus = observer_state(mjds + h, "cfht", center="heliocenter")
    obs_minus = observer_state(mjds - h, "cfht", center="heliocenter")
    v_fd = (obs_plus.pos_au - obs_minus.pos_au) / (2.0 * h)
    assert torch.allclose(obs_h.vel_au_per_day, v_fd, atol=1e-9, rtol=1e-7)

    with pytest.raises(ValueError, match="Unknown observatory"):
        observer_state(60100.0, "unknown_telescope")


def test_predict_orbit_relativistic_light_time_rate_and_edge_cases():
    """Verify light-time rate factor on fast hyperbolic ISO, batched mu, and incoming hyperbolic guess."""
    # High-speed hyperbolic ISO (~120 km/s = 0.069 au/day, strong radial + transverse motion)
    r0 = torch.tensor([2.5, 1.2, -0.4], dtype=torch.float64)
    v0 = torch.tensor([-0.055, 0.042, -0.015], dtype=torch.float64)
    t0 = torch.tensor(60200.0, dtype=torch.float64)
    obs_p = torch.tensor([0.7, -0.7, 0.0], dtype=torch.float64)
    obs_v = torch.tensor([0.012, 0.012, 0.0], dtype=torch.float64)

    for lt_iters in (0, 2):
        pred = predict_orbit(
            r0, v0, t0, t0, obs_p, obs_v, mu=GM_SUN, light_time_iters=lt_iters
        )
        eps = 1e-4
        pm = predict_orbit(
            r0,
            v0,
            t0,
            t0 - eps,
            obs_p - eps * obs_v,
            mu=GM_SUN,
            light_time_iters=lt_iters,
        )
        pp = predict_orbit(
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


def test_predict_astrometric_matches_annual_parallax_fd_and_gradcheck():
    """Verify 5-parameter Galactic astrometry against apply_annual_parallax, FD rates, and gradcheck."""
    from torchsky.wcs import apply_annual_parallax

    mjds = torch.tensor([60000.0, 60091.3, 60182.6, 60365.25], dtype=torch.float64)
    obs = observer_state(mjds, None, center="barycenter")
    assert obs.mjd_tt is not None
    obs_p, obs_v, tt = obs.pos_au, obs.vel_au_per_day, obs.mjd_tt

    # High-proper-motion nearby brown dwarf: mu = (-1.8, 2.4)"/yr, parallax = 0.35" (d ~ 2.86 pc)
    ra0, dec0 = 215.4, -22.7
    pm_ra, pm_dec, plx = -1.8, 2.4, 0.35
    tr = predict_astrometric(ra0, dec0, pm_ra, pm_dec, plx, tt[0], tt, obs)

    # Heliocentric ObserverState must be refused by barycentric predict_astrometric
    obs_helio = observer_state(mjds, None, center="heliocenter")
    with pytest.raises(ValueError, match="barycentric"):
        predict_astrometric(ra0, dec0, pm_ra, pm_dec, plx, tt[0], tt, obs_helio)

    # 1. At t == t0, must match torchsky.wcs.apply_annual_parallax identically!
    epoch_jy = 2000.0 + (float(tt[0]) - 51544.5) / 365.25
    ra_ref, dec_ref = apply_annual_parallax(
        ra0, dec0, plx * 1000.0, epoch_jyear=epoch_jy
    )
    assert abs(float(tr.ra_deg[0]) - float(ra_ref)) < 1e-9
    assert abs(float(tr.dec_deg[0]) - float(dec_ref)) < 1e-9

    # 2. Instantaneous sky rates (proper motion + parallax reflex) match FD to < 1e-6"/hr
    eps = 1e-4
    obs_pm = observer_state(mjds[1:2] - eps, None, center="barycenter")
    obs_pp = observer_state(mjds[1:2] + eps, None, center="barycenter")
    assert obs_pm.mjd_tt is not None and obs_pp.mjd_tt is not None
    tm = predict_astrometric(
        ra0, dec0, pm_ra, pm_dec, plx, tt[0], obs_pm.mjd_tt, obs_pm
    )
    tp = predict_astrometric(
        ra0, dec0, pm_ra, pm_dec, plx, tt[0], obs_pp.mjd_tt, obs_pp
    )
    dra_fd = (
        ((tp.ra_deg - tm.ra_deg + 180.0) % 360.0 - 180.0)
        * math.cos(math.radians(float(tr.dec_deg[1])))
        * 3600.0
        / (2.0 * eps * 24.0)
    )
    ddec_fd = (tp.dec_deg - tm.dec_deg) * 3600.0 / (2.0 * eps * 24.0)
    assert tr.rate_east_arcsec_hr is not None and tr.rate_north_arcsec_hr is not None
    assert abs(float(tr.rate_east_arcsec_hr[1] - dra_fd[0])) < 1e-6
    assert abs(float(tr.rate_north_arcsec_hr[1] - ddec_fd[0])) < 1e-6

    # 3. Zero-parallax limit works smoothly (e.g., distant halo star / extragalactic)
    tr0 = predict_astrometric(ra0, dec0, 0.5, -0.3, 0.0, tt[0], tt)
    assert tr0.rate_east_arcsec_hr is not None
    assert abs(float(tr0.rate_east_arcsec_hr[0]) - 0.5 / (365.25 * 24.0)) < 1e-9

    # 4. Autograd gradcheck w.r.t. all 5 astrometric parameters
    p5 = torch.tensor(
        [ra0, dec0, pm_ra, pm_dec, plx], dtype=torch.float64, requires_grad=True
    )

    def astrom_fn(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = predict_astrometric(
            v[0], v[1], v[2], v[3], v[4], tt[0], tt[2], obs_p[2], obs_v[2]
        )
        assert out.rate_east_arcsec_hr is not None
        return out.ra_deg + out.dec_deg, out.rate_east_arcsec_hr

    assert torch.autograd.gradcheck(astrom_fn, (p5,), eps=1e-6, atol=1e-5, rtol=1e-5)


def test_predict_kinematic_spherical_exp_map_and_gradcheck():
    """Verify gravity-free spherical exponential-map kinematics at small, wide-arc, and pole regimes."""
    # Wide 60-degree arc with nonzero acceleration and jerk + tiny dt=0 singularity test
    ra0 = torch.tensor(45.0, dtype=torch.float64)
    dec0 = torch.tensor(88.5, dtype=torch.float64)  # right beside North Celestial Pole!
    ve = torch.tensor(36000.0, dtype=torch.float64)  # 10 deg/hr!
    vn = torch.tensor(18000.0, dtype=torch.float64)  # 5 deg/hr -> crosses near pole!
    ae = torch.tensor(-1200.0, dtype=torch.float64)
    an = torch.tensor(800.0, dtype=torch.float64)
    je = torch.tensor(150.0, dtype=torch.float64)
    jn = torch.tensor(-90.0, dtype=torch.float64)
    dt = torch.tensor([0.0, 1e-5, 0.5, 4.5], dtype=torch.float64)

    tr = predict_kinematic(
        ra0,
        dec0,
        ve,
        vn,
        dt,
        accel_east_arcsec_hr2=ae,
        accel_north_arcsec_hr2=an,
        jerk_east_arcsec_hr3=je,
        jerk_north_arcsec_hr3=jn,
    )
    assert tr.rate_east_arcsec_hr is not None and tr.rate_north_arcsec_hr is not None
    # At dt == 0, exact recovery of anchor position and rates
    assert abs(float(tr.ra_deg[0]) - 45.0) < 1e-12
    assert abs(float(tr.dec_deg[0]) - 88.5) < 1e-12
    assert abs(float(tr.rate_east_arcsec_hr[0]) - 36000.0) < 1e-8
    assert abs(float(tr.rate_north_arcsec_hr[0]) - 18000.0) < 1e-8

    # Finite-difference check on instantaneous sky rates at wide arc (dt = 4.5 hr ~ 50 deg!)
    eps = 1e-5
    tm = predict_kinematic(
        ra0,
        dec0,
        ve,
        vn,
        dt[3] - eps,
        accel_east_arcsec_hr2=ae,
        accel_north_arcsec_hr2=an,
        jerk_east_arcsec_hr3=je,
        jerk_north_arcsec_hr3=jn,
    )
    tp = predict_kinematic(
        ra0,
        dec0,
        ve,
        vn,
        dt[3] + eps,
        accel_east_arcsec_hr2=ae,
        accel_north_arcsec_hr2=an,
        jerk_east_arcsec_hr3=je,
        jerk_north_arcsec_hr3=jn,
    )
    dra_fd = (
        ((tp.ra_deg - tm.ra_deg + 180.0) % 360.0 - 180.0)
        * math.cos(math.radians(float(tr.dec_deg[3])))
        * 3600.0
        / (2.0 * eps)
    )
    ddec_fd = (tp.dec_deg - tm.dec_deg) * 3600.0 / (2.0 * eps)
    assert abs(float(tr.rate_east_arcsec_hr[3] - dra_fd)) < 1e-3
    assert abs(float(tr.rate_north_arcsec_hr[3] - ddec_fd)) < 1e-3

    # Autograd gradcheck across both dt=0 (small-angle Taylor branch) and wide arc
    params = torch.tensor(
        [120.0, -15.0, 2.5, -1.8, 0.3, -0.2, 0.05, -0.04],
        dtype=torch.float64,
        requires_grad=True,
    )
    dt_g = torch.tensor([0.0, 2.0], dtype=torch.float64)

    def kin_fn(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = predict_kinematic(
            p[0],
            p[1],
            p[2],
            p[3],
            dt_g,
            accel_east_arcsec_hr2=p[4],
            accel_north_arcsec_hr2=p[5],
            jerk_east_arcsec_hr3=p[6],
            jerk_north_arcsec_hr3=p[7],
        )
        assert out.rate_east_arcsec_hr is not None
        assert out.rate_north_arcsec_hr is not None
        return (
            out.ra_deg + out.dec_deg,
            out.rate_east_arcsec_hr + out.rate_north_arcsec_hr,
        )

    assert torch.autograd.gradcheck(kin_fn, (params,), eps=1e-5, atol=1e-4, rtol=1e-4)


def test_observer_state_mixed_ground_and_spacecraft():
    """Verify heterogeneous per-exposure CFHT + Rubin + L2 Euclid spacecraft states and center guard."""
    mjds = torch.tensor([60200.25, 60200.25, 60200.26, 60200.26], dtype=torch.float64)
    # L2 spacecraft ~1.5e9 m (~0.01 au) anti-sunward offset from Earth geocentre
    l2_offset_m = torch.tensor([1.5e9, 0.0, 0.0], dtype=torch.float64)
    l2_vel_ms = torch.tensor([0.0, 300.0, 0.0], dtype=torch.float64)
    euclid = ObserverState.from_geocentric(mjds[2], l2_offset_m, l2_vel_ms)
    assert isinstance(euclid, ObserverState) and euclid.center == "barycenter"

    obs = observer_state(
        mjds,
        ["cfht", "rubin", euclid, (euclid.pos_au, euclid.vel_au_per_day)],
    )
    assert isinstance(obs, ObserverState) and obs.center == "barycenter"
    assert obs.mjd_tt is not None
    pos, vel, tt = obs.pos_au, obs.vel_au_per_day, obs.mjd_tt
    assert pos.shape == (4, 3) and vel.shape == (4, 3) and tt.shape == (4,)

    o_cfht = observer_state(mjds[0], "cfht")
    o_rubin = observer_state(mjds[1], "rubin")
    o_geo = observer_state(mjds[2], None)

    assert torch.allclose(pos[0], o_cfht.pos_au, atol=1e-14)
    assert torch.allclose(vel[0], o_cfht.vel_au_per_day, atol=1e-14)
    assert torch.allclose(pos[1], o_rubin.pos_au, atol=1e-14)
    assert torch.allclose(pos[2], o_geo.pos_au + l2_offset_m / AU_M, atol=1e-14)
    assert torch.allclose(pos[3], pos[2], atol=1e-14)
    assert torch.allclose(vel[3], vel[2], atol=1e-14)

    # Joint simultaneous CFHT + L2 Euclid baseline produces ~50" instantaneous parallax at 40 au!
    assert abs(float((pos[2] - pos[0]).norm()) - 1.5e9 / AU_M) < 1e-4

    # Mixing a heliocentric spacecraft state into a barycentric batch must raise ValueError!
    euclid_helio = ObserverState.from_geocentric(
        mjds[2], l2_offset_m, l2_vel_ms, center="heliocenter"
    )
    with pytest.raises(ValueError, match="center"):
        observer_state(mjds[:2], ["cfht", euclid_helio], center="barycenter")
