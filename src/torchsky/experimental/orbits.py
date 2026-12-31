"""Differentiable two-body orbits, light travel time, and ground/space observers (T4).

Experimental status:
- Tests: universal-variable two-body propagation for elliptical, parabolic, and hyperbolic
  (interstellar) orbits; exact implicit-differentiation autograd gradients via gradcheck;
  energy and angular-momentum conservation; light-travel-time retardation; ground observer
  positions against ERFA/astropy; Bernstein-Khushalani tangent-plane parameterization.
- Promotion criteria: verified parity against astropy/JPL ephemerides across bound and
  unbound solar-system orbits and integrated in at least two downstream workflows
  (orbit search, asteroid precovery/masking).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from ..device import _as_tensor, _to
from ..wcs.iau2006 import (
    _DJY,
    _EPV00_AM,
    MJD_J2000,
    _epv00_tables,
    earth_pv_icrs,
)
from ..wcs.observed import (
    EarthOrientation,
    PNModel,
    Site,
    _observer_pv_gcrs,
    _resolve_pn,
    _time64,
    _tt64,
)

__all__ = [
    "AU_M",
    "C_AU_DAY",
    "GM_BARY",
    "GM_SUN",
    "OBSERVATORIES",
    "ObserverState",
    "OrbitPrediction",
    "SkyTrack",
    "bk_to_cartesian",
    "cartesian_to_bk",
    "observer_state",
    "predict_astrometric",
    "predict_kinematic",
    "predict_orbit",
    "propagate_two_body",
    "tangent_basis",
]

# IAU 2012 exact astronomical unit (metres) and nominal solar gravitational parameter (au^3 / day^2)
AU_M: float = 149_597_870_700.0
SECONDS_PER_DAY: float = 86_400.0
GM_SUN: float = 2.9591220828559115e-4
# Sun + planets mass factor for solar-system barycentric two-body motion of outer solar system objects
GM_BARY: float = GM_SUN * 1.00134
C_AU_DAY: float = 173.1446326846693
ARCSEC_PER_RAD: float = 180.0 * 3600.0 / math.pi


def _site(lon_deg: float, lat_deg: float, height_m: float) -> Site:
    return Site(
        lon_deg=torch.tensor(lon_deg, dtype=torch.float64),
        lat_deg=torch.tensor(lat_deg, dtype=torch.float64),
        height_m=height_m,
    )


# Standard ground observatories (WGS84 lon_deg east, lat_deg north, height_m)
OBSERVATORIES: dict[str, Site] = {
    "cfht": _site(-155.46833, 19.82528, 4204.0),
    "rubin": _site(-70.749417, -30.244639, 2647.0),
    "subaru": _site(-155.47611, 19.82556, 4139.0),
    "blanco": _site(-70.806525, -30.169661, 2207.0),
    "palomar": _site(-116.86481, 33.35631, 1712.0),
}


_Center = Literal["barycenter", "heliocenter"]


@dataclass(frozen=True)
class ObserverState:
    """Explicit ICRS observer state vector (ground site, geocentre, spacecraft, or batch).

    Records ``center`` (``"barycenter"`` or ``"heliocenter"``) so barycentric and
    heliocentric frames cannot be mixed silently across :func:`observer_state`,
    :func:`predict_orbit`, and :func:`predict_astrometric`.

    Args:
        pos_au: ``(..., 3)`` observer ICRS position relative to ``center`` in au.
        vel_au_per_day: ``(..., 3)`` observer ICRS velocity relative to ``center`` in au/day.
        mjd_tt: optional ``(...)`` TT MJD epoch(s).
        center: reference origin, ``"barycenter"`` (default) or ``"heliocenter"``.
    """

    pos_au: Tensor
    vel_au_per_day: Tensor
    mjd_tt: Tensor | None = None
    center: _Center = "barycenter"

    def __post_init__(self) -> None:
        if self.center not in ("barycenter", "heliocenter"):
            raise ValueError(
                f"center must be 'barycenter' or 'heliocenter', got {self.center!r}"
            )

    @classmethod
    def from_geocentric(
        cls,
        mjd_utc: Tensor | float,
        offset_m: Tensor | Sequence[float],
        vel_ms: Tensor | Sequence[float] | None = None,
        *,
        eop: EarthOrientation | None = None,
        center: _Center = "barycenter",
    ) -> ObserverState:
        """Convert an Earth-centered spacecraft ICRS offset (e.g. ``OBSGEO``/L2) to :class:`ObserverState`.

        Args:
            mjd_utc: ``(...)`` UTC MJD epoch(s).
            offset_m: ``(..., 3)`` spacecraft position relative to Earth geocentre in metres
                (ICRS axes; e.g. L2 ~1.5e9 m anti-sunward, HST ~6.9e6 m).
            vel_ms: optional ``(..., 3)`` spacecraft velocity relative to Earth geocentre
                in m/s (ICRS axes). Defaults to zero offset relative to Earth if omitted.
            eop: optional :class:`~torchsky.wcs.observed.EarthOrientation`.
            center: ``"barycenter"`` (default) or ``"heliocenter"``.

        Returns:
            :class:`ObserverState` in float64 with ``pos_au``, ``vel_au_per_day``,
            ``mjd_tt``, and ``center``.
        """
        earth = observer_state(mjd_utc, observer=None, eop=eop, center=center)
        dev = earth.pos_au.device
        dp_au = _as_tensor(offset_m, torch.float64, dev) / AU_M
        pos = earth.pos_au + dp_au
        if vel_ms is not None:
            dv_au_day = _as_tensor(vel_ms, torch.float64, dev) * (
                SECONDS_PER_DAY / AU_M
            )
            vel = earth.vel_au_per_day + dv_au_day
        else:
            vel = earth.vel_au_per_day
        return cls(pos_au=pos, vel_au_per_day=vel, mjd_tt=earth.mjd_tt, center=center)


@dataclass(frozen=True)
class SkyTrack:
    """Apparent sky coordinates and angular rates along any trajectory family.

    Shares the ``ra_deg``, ``dec_deg``, ``rate_east_arcsec_hr``, and
    ``rate_north_arcsec_hr`` attributes with :class:`OrbitPrediction`.
    """

    ra_deg: Tensor
    dec_deg: Tensor
    rate_east_arcsec_hr: Tensor | None = None
    rate_north_arcsec_hr: Tensor | None = None


@dataclass(frozen=True)
class OrbitPrediction:
    """Apparent sky prediction of one or more two-body orbits as seen by an observer.

    All tensor fields share the broadcasted batch shape ``(...)`` (vectors have trailing dim 3).
    """

    ra_deg: Tensor
    dec_deg: Tensor
    delta_au: Tensor
    r_au: Tensor
    phase_deg: Tensor
    pos_au: Tensor
    vel_au_per_day: Tensor
    light_time_days: Tensor
    rate_east_arcsec_hr: Tensor | None = None
    rate_north_arcsec_hr: Tensor | None = None
    center: _Center = "barycenter"


def _stumpff(z: Tensor) -> tuple[Tensor, Tensor]:
    """Differentiable Stumpff functions C(z) and S(z) across bound (z>0), parabolic (z=0), and hyperbolic (z<0).

    Uses a 6-term Taylor series for |z| < 0.1 (error < 1e-16, smooth derivatives through z = 0)
    and exact trig / hyperbolic forms outside, with clamped branch arguments so autograd never
    produces NaN in unused branches.
    """
    small = z.abs() < 0.1
    z2 = z * z
    z3 = z2 * z
    z4 = z2 * z2
    z5 = z4 * z
    c_small = (
        0.5 - z / 24.0 + z2 / 720.0 - z3 / 40320.0 + z4 / 3628800.0 - z5 / 479001600.0
    )
    s_small = (
        1.0 / 6.0
        - z / 120.0
        + z2 / 5040.0
        - z3 / 362880.0
        + z4 / 39916800.0
        - z5 / 6227020800.0
    )

    z_pos = z.clamp(min=0.1)
    q_pos = torch.sqrt(z_pos)
    c_pos = (1.0 - torch.cos(q_pos)) / z_pos
    s_pos = (q_pos - torch.sin(q_pos)) / (q_pos * z_pos)

    z_neg = (-z).clamp(min=0.1)
    q_neg = torch.sqrt(z_neg)
    c_neg = (torch.cosh(q_neg) - 1.0) / z_neg
    s_neg = (torch.sinh(q_neg) - q_neg) / (q_neg * z_neg)

    c = torch.where(small, c_small, torch.where(z > 0.0, c_pos, c_neg))
    s = torch.where(small, s_small, torch.where(z > 0.0, s_pos, s_neg))
    return c, s


def _kepler_eval_f_df_ddf(
    chi: Tensor,
    r0n: Tensor,
    vr0: Tensor,
    alpha: Tensor,
    sq_mu: Tensor,
    dt: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Evaluate universal Kepler residual f(chi), f'(chi), f''(chi), C(z), S(z)."""
    chi2 = chi * chi
    z = alpha * chi2
    c, s = _stumpff(z)
    a_term = 1.0 - alpha * r0n
    r0_vr_sq = (r0n * vr0) / sq_mu
    f = r0_vr_sq * chi2 * c + a_term * chi2 * chi * s + r0n * chi - sq_mu * dt
    df = r0_vr_sq * chi * (1.0 - z * s) + a_term * chi2 * c + r0n
    ddf = r0_vr_sq * (1.0 - z * c) + a_term * chi * (1.0 - z * s)
    return f, df, ddf, c, s


def propagate_two_body(
    r0: Tensor,
    v0: Tensor,
    dt: Tensor,
    *,
    mu: float | Tensor = GM_BARY,
    max_iter: int = 50,
    tol: float = 1e-13,
) -> tuple[Tensor, Tensor]:
    """Propagate two-body states ``(r0, v0)`` by ``dt`` days for ANY orbital energy (bound, parabolic, hyperbolic).

    Args:
        r0: ``(..., 3)`` initial position vector in au.
        v0: ``(..., 3)`` initial velocity vector in au/day.
        dt: ``(...)`` propagation interval in days (broadcastable with ``r0[..., 0]``).
        mu: gravitational parameter in au^3/day^2 (default: ``GM_BARY``).
        max_iter: maximum Laguerre-Conway iterations (typically converges in 3-6 iterations).
        tol: relative convergence tolerance on the universal anomaly.

    Returns:
        ``(r, v)`` of shape ``(..., 3)`` in au and au/day, fully differentiable with respect to
        ``r0``, ``v0``, ``dt``, and ``mu`` via exact single-step implicit differentiation at the root.
    """
    r0_t = torch.as_tensor(r0)
    v0_t = _as_tensor(v0, r0_t.dtype, r0_t.device)
    dt_t = _as_tensor(dt, r0_t.dtype, r0_t.device)
    mu_t = _as_tensor(mu, r0_t.dtype, r0_t.device)

    # Broadcast batch dimensions cleanly
    b_shape = torch.broadcast_shapes(
        r0_t.shape[:-1], v0_t.shape[:-1], dt_t.shape, mu_t.shape
    )
    r0_b = r0_t.expand((*b_shape, 3))
    v0_b = v0_t.expand((*b_shape, 3))
    dt_b = dt_t.expand(b_shape)
    mu_b = mu_t.expand(b_shape)

    # Work in float64 internally for orbital precision, cast back to input dtype if float32
    work_dtype = (
        torch.float64 if r0_t.dtype in (torch.float32, torch.float64) else r0_t.dtype
    )
    r0_w = r0_b.to(work_dtype)
    v0_w = v0_b.to(work_dtype)
    dt_w = dt_b.to(work_dtype)
    mu_w = mu_b.to(work_dtype)

    r0n = torch.linalg.vector_norm(r0_w, dim=-1).clamp(min=1e-15)
    vr0 = (r0_w * v0_w).sum(dim=-1) / r0n
    v2 = (v0_w * v0_w).sum(dim=-1)
    alpha = 2.0 / r0n - v2 / mu_w  # 1/a: >0 elliptical, 0 parabolic, <0 hyperbolic
    sq_mu = torch.sqrt(mu_w)

    # Root-finding outside autograd using Laguerre-Conway (n=5, globally convergent across all energies)
    with torch.no_grad():
        r0n_d, vr0_d, alpha_d, sq_d, dt_d = (
            r0n.detach(),
            vr0.detach(),
            alpha.detach(),
            sq_mu.detach(),
            dt_w.detach(),
        )
        # Initial guess: exact for small dt, Chobotov / Danby guess for large bound/hyperbolic dt
        chi = sq_d * dt_d / r0n_d
        # Bound large-dt guess: alpha * sqrt(mu) * dt when alpha > 0 and |alpha * chi| > 1
        chi_ell = sq_d * dt_d * alpha_d.clamp(min=1e-12)
        chi = torch.where(
            (alpha_d > 1e-6) & ((alpha_d * chi).abs() > 1.0), chi_ell, chi
        )
        # Hyperbolic large-dt guess (Danby), guarding near-zero denominator for incoming orbits
        neg_a = (-alpha_d).clamp(min=1e-12)
        a_hyp = -1.0 / neg_a
        sgn_dt = torch.where(dt_d >= 0.0, torch.ones_like(dt_d), -torch.ones_like(dt_d))
        denom_hyp = vr0_d * r0n_d + sgn_dt * torch.sqrt(
            (-mu_w.detach() * a_hyp).clamp(min=1e-30)
        ) * (1.0 - r0n_d * alpha_d)
        denom_hyp_safe = torch.where(
            denom_hyp.abs() > 1e-12, denom_hyp, torch.full_like(denom_hyp, 1e-12)
        )
        arg_log = (
            ((-2.0 * mu_w.detach() * alpha_d * dt_d) / denom_hyp_safe)
            .abs()
            .clamp(min=1.0, max=1e12)
        )
        chi_hyp = sgn_dt * torch.sqrt(neg_a.reciprocal()) * torch.log(arg_log)
        chi = torch.where((alpha_d < -1e-6) & ((neg_a * chi * chi) > 4.0), chi_hyp, chi)

        n_lag = 5.0
        for _ in range(max_iter):
            f, df, ddf, _, _ = _kepler_eval_f_df_ddf(
                chi, r0n_d, vr0_d, alpha_d, sq_d, dt_d
            )
            disc = (
                (n_lag - 1.0) ** 2 * df * df - n_lag * (n_lag - 1.0) * f * ddf
            ).abs()
            sgn_df = torch.where(df >= 0.0, torch.ones_like(df), -torch.ones_like(df))
            denom = df + sgn_df * torch.sqrt(disc)
            step = torch.where(
                denom.abs() > 1e-30, n_lag * f / denom, f / df.clamp(min=1e-30)
            )
            chi = chi - step
            if bool((step.abs() <= tol * (1.0 + chi.abs())).all()):
                break

    # Single differentiable Newton polish step at the exact root chi* -> exact implicit gradients!
    chi_star = chi.detach()
    f1, df1, _, _, _ = _kepler_eval_f_df_ddf(chi_star, r0n, vr0, alpha, sq_mu, dt_w)
    chi_diff = chi_star - f1 / df1

    chi2 = chi_diff * chi_diff
    z = alpha * chi2
    c, s = _stumpff(z)

    f_lag = 1.0 - (chi2 / r0n) * c
    g_lag = dt_w - (chi2 * chi_diff * s) / sq_mu
    r = f_lag[..., None] * r0_w + g_lag[..., None] * v0_w
    rn = torch.linalg.vector_norm(r, dim=-1).clamp(min=1e-15)
    f_dot = (sq_mu / (rn * r0n)) * (z * s - 1.0) * chi_diff
    g_dot = 1.0 - (chi2 / rn) * c
    v = f_dot[..., None] * r0_w + g_dot[..., None] * v0_w

    return r.to(r0_t.dtype), v.to(r0_t.dtype)


def _earth_helio_vel_icrs(tt_mjd: Tensor) -> Tensor:
    """ERFA ``epv00`` Earth heliocentric ICRS velocity (au/day), matching ``earth_pv_icrs``."""
    t_in = torch.as_tensor(tt_mjd)
    dev = t_in.device
    t_all = ((t_in.detach().cpu().to(torch.float64) - MJD_J2000) / _DJY).reshape(-1)
    shape = t_in.shape + (3,)
    if t_all.numel() == 0:
        return torch.zeros(shape, dtype=torch.float64, device=dev)
    amp, phase, freq, power, weights = _epv00_tables()
    am = torch.tensor(_EPV00_AM, dtype=torch.float64)
    chunks = []
    block = 2048
    for start in range(0, t_all.numel(), block):
        t = t_all[start : start + block, None]
        arg = phase + freq * t
        cp, sp = torch.cos(arg), torch.sin(arg)
        tk = t.pow(power)
        tkm1 = torch.where(power > 0.0, t.pow((power - 1.0).clamp_min(0.0)), 0.0 * t)
        vel_term = amp * (power * tkm1 * cp - freq * tk * sp)
        vel = vel_term @ weights
        chunks.append(vel[:, :3] @ am.T / _DJY)
    return torch.cat(chunks).reshape(shape).to(dev)


def _ground_observer_pv(
    mjd_utc: Tensor | float,
    site: Site | str | None = None,
    *,
    eop: EarthOrientation | None = None,
    pn: PNModel | None = None,
    center: _Center = "barycenter",
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute ICRS position (au), velocity (au/day), and TT MJD for a ground site or geocentre."""
    t_in = torch.as_tensor(mjd_utc)
    dev = t_in.device
    utc64 = _time64(t_in)
    eop_use = (
        EarthOrientation(dut1_s=torch.zeros((), dtype=torch.float64))
        if eop is None
        else eop
    )
    tt64 = _tt64(utc64, eop_use)

    helio_pos, bary_pos, bary_vel = earth_pv_icrs(tt64)
    if center == "barycenter":
        pos = bary_pos
        vel = bary_vel
    elif center == "heliocenter":
        pos = helio_pos
        vel = _earth_helio_vel_icrs(tt64)
    else:
        raise ValueError(
            f"center must be 'barycenter' or 'heliocenter', got {center!r}"
        )

    if site is not None:
        if isinstance(site, str):
            key = site.lower()
            if key not in OBSERVATORIES:
                raise ValueError(
                    f"Unknown observatory {site!r}; available: {sorted(OBSERVATORIES)}"
                )
            site_obj = OBSERVATORIES[key]
        else:
            site_obj = site
        pn_use = _resolve_pn(pn, eop_use)
        topo_p_m, topo_v_ms = _observer_pv_gcrs(site_obj, utc64, eop_use, pn_use)
        pos = pos + topo_p_m / AU_M
        vel = vel + topo_v_ms * (SECONDS_PER_DAY / AU_M)

    return pos.to(dev), vel.to(dev), tt64.to(dev)


ObserverSpec = Site | str | None | ObserverState | tuple[Tensor, Tensor]


def observer_state(
    mjd_utc: Tensor | float | Sequence[float],
    observer: ObserverSpec | Sequence[ObserverSpec] = None,
    *,
    eop: EarthOrientation | None = None,
    pn: PNModel | None = None,
    center: _Center = "barycenter",
) -> ObserverState:
    """Compute ICRS :class:`ObserverState` for a ground site, geocentre, spacecraft, or mixed batch.

    Uses torchsky's ERFA ``epv00`` and ``pvtob`` models for ground sites and Earth
    geocentre, and accepts explicit :class:`ObserverState` objects (for example from
    :meth:`ObserverState.from_geocentric`) or ``(pos_au, vel_au_per_day)`` tuples for space
    telescopes. Passing a sequence of length ``E`` in ``observer`` matches a 1D ``(E,)``
    ``mjd_utc`` tensor so ground and space exposures can be combined in one call.

    Raises :class:`ValueError` if any supplied :class:`ObserverState` has a ``center`` that
    disagrees with ``center``.

    Args:
        mjd_utc: ``(...)`` UTC MJD epoch(s) (must be 1D ``(E,)`` when ``observer`` is a sequence).
        observer: a single observer specification (``None`` for geocentre, observatory name in
            :data:`OBSERVATORIES`, :class:`~torchsky.wcs.observed.Site`, :class:`ObserverState`,
            or ``(pos_au, vel_au_per_day)`` tuple), or a sequence of length ``E`` giving each
            exposure's observer.
        eop: optional :class:`~torchsky.wcs.observed.EarthOrientation` (defaults to ``dut1_s=0``).
        pn: precession-nutation model (defaults to ``"iau2006"``).
        center: ``"barycenter"`` (default) or ``"heliocenter"``.

    Returns:
        :class:`ObserverState` in float64 on ``mjd_utc``'s device with ``center`` recorded.
    """
    if center not in ("barycenter", "heliocenter"):
        raise ValueError(
            f"center must be 'barycenter' or 'heliocenter', got {center!r}"
        )

    is_single = (
        observer is None
        or isinstance(observer, (str, Site, ObserverState))
        or (
            isinstance(observer, tuple)
            and len(observer) == 2
            and isinstance(observer[0], Tensor)
            and isinstance(observer[1], Tensor)
        )
    )
    if is_single:
        t_in = torch.as_tensor(mjd_utc)
        dev = t_in.device
        if isinstance(observer, ObserverState):
            if observer.center != center:
                raise ValueError(
                    f"ObserverState has center={observer.center!r}, expected {center!r}"
                )
            eop_use = (
                EarthOrientation(dut1_s=torch.zeros((), dtype=torch.float64))
                if eop is None
                else eop
            )
            tt64 = _tt64(_time64(t_in), eop_use).to(dev)
            pos = (
                _to(observer.pos_au, dev, torch.float64)
                .expand((*t_in.shape, 3))
                .contiguous()
            )
            vel = (
                _to(observer.vel_au_per_day, dev, torch.float64)
                .expand((*t_in.shape, 3))
                .contiguous()
            )
            return ObserverState(
                pos_au=pos, vel_au_per_day=vel, mjd_tt=tt64, center=center
            )
        if isinstance(observer, tuple) and len(observer) == 2:
            obs_p0, obs_v0 = observer[0], observer[1]
            if isinstance(obs_p0, Tensor) and isinstance(obs_v0, Tensor):
                eop_use = (
                    EarthOrientation(dut1_s=torch.zeros((), dtype=torch.float64))
                    if eop is None
                    else eop
                )
                tt64 = _tt64(_time64(t_in), eop_use).to(dev)
                pos = (
                    _to(obs_p0, dev, torch.float64)
                    .expand((*t_in.shape, 3))
                    .contiguous()
                )
                vel = (
                    _to(obs_v0, dev, torch.float64)
                    .expand((*t_in.shape, 3))
                    .contiguous()
                )
                return ObserverState(
                    pos_au=pos, vel_au_per_day=vel, mjd_tt=tt64, center=center
                )
        assert observer is None or isinstance(observer, (str, Site))
        pos, vel, tt64 = _ground_observer_pv(
            t_in, site=observer, eop=eop, pn=pn, center=center
        )
        return ObserverState(pos_au=pos, vel_au_per_day=vel, mjd_tt=tt64, center=center)

    assert isinstance(observer, Sequence)
    t_in = torch.as_tensor(mjd_utc)
    if t_in.ndim == 0:
        t_in = t_in.unsqueeze(0)
    if t_in.ndim != 1:
        raise ValueError(f"mjd_utc must be 1D (E,), got shape {tuple(t_in.shape)}")
    dev = t_in.device
    n_exp = int(t_in.shape[0])
    if len(observer) != n_exp:
        raise ValueError(
            f"observer length ({len(observer)}) must match mjd_utc length ({n_exp})"
        )

    pos_out = torch.empty((n_exp, 3), dtype=torch.float64, device=dev)
    vel_out = torch.empty((n_exp, 3), dtype=torch.float64, device=dev)
    eop_use = (
        EarthOrientation(dut1_s=torch.zeros((), dtype=torch.float64))
        if eop is None
        else eop
    )
    tt_out = _tt64(_time64(t_in), eop_use).to(dev)

    ground_groups: dict[tuple[str, Any], tuple[Site | str | None, list[int]]] = {}
    for idx, obs in enumerate(observer):
        if isinstance(obs, ObserverState):
            if obs.center != center:
                raise ValueError(
                    f"ObserverState at index {idx} has center={obs.center!r}, "
                    f"expected {center!r}"
                )
            p_i = _to(obs.pos_au, dev, torch.float64)
            v_i = _to(obs.vel_au_per_day, dev, torch.float64)
            if p_i.shape != (3,) or v_i.shape != (3,):
                raise ValueError(
                    f"ObserverState at index {idx} must have (3,) pos_au and vel_au_per_day"
                )
            pos_out[idx] = p_i
            vel_out[idx] = v_i
        elif isinstance(obs, tuple) and len(obs) == 2:
            p_i = _as_tensor(obs[0], torch.float64, dev)
            v_i = _as_tensor(obs[1], torch.float64, dev)
            if p_i.shape != (3,) or v_i.shape != (3,):
                raise ValueError(
                    f"Observer tuple at index {idx} must have (3,) pos_au and vel_au_per_day"
                )
            pos_out[idx] = p_i
            vel_out[idx] = v_i
        elif obs is None:
            ground_groups.setdefault(("none", None), (None, []))[1].append(idx)
        elif isinstance(obs, str):
            key = ("str", obs.lower())
            ground_groups.setdefault(key, (obs, []))[1].append(idx)
        elif isinstance(obs, Site):
            key = (
                "site",
                (
                    float(obs.lon_deg),
                    float(obs.lat_deg),
                    float(obs.height_m),
                ),
            )
            ground_groups.setdefault(key, (obs, []))[1].append(idx)
        else:
            raise TypeError(
                f"Unsupported observer specification at index {idx}: {type(obs).__name__}"
            )

    for site_obj, idxs in ground_groups.values():
        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
        p_g, v_g, tt_g = _ground_observer_pv(
            t_in[idx_t], site=site_obj, eop=eop, pn=pn, center=center
        )
        pos_out[idx_t] = p_g
        vel_out[idx_t] = v_g
        tt_out[idx_t] = tt_g

    return ObserverState(
        pos_au=pos_out, vel_au_per_day=vel_out, mjd_tt=tt_out, center=center
    )


def tangent_basis(ra0_deg: Tensor | float, dec0_deg: Tensor | float) -> Tensor:
    """Orthonormal ICRS tangent-plane basis ``(..., 3, 3)`` with rows ``[east, north, radial]``."""
    ra0_in = torch.as_tensor(ra0_deg)
    dev = ra0_in.device
    ra0 = _to(ra0_in, dev, torch.float64) * (math.pi / 180.0)
    dec0 = _as_tensor(dec0_deg, torch.float64, dev) * (math.pi / 180.0)
    ra0, dec0 = torch.broadcast_tensors(ra0, dec0)
    ca, sa = torch.cos(ra0), torch.sin(ra0)
    cd, sd = torch.cos(dec0), torch.sin(dec0)
    ez = torch.stack((cd * ca, cd * sa, sd), dim=-1)
    ex = torch.stack((-sa, ca, torch.zeros_like(ca)), dim=-1)
    ey = torch.linalg.cross(ez, ex, dim=-1)
    return torch.stack((ex, ey, ez), dim=-2)


def _resolve_device_and_dtype(
    *vals: Tensor | float | None,
) -> tuple[torch.device, torch.dtype]:
    tensors = [v for v in vals if isinstance(v, Tensor)]
    dev = tensors[0].device if tensors else torch.device("cpu")
    floats = [t.dtype for t in tensors if t.is_floating_point()]
    if not floats:
        return dev, torch.float64
    out = floats[0]
    for dt in floats[1:]:
        out = torch.promote_types(out, dt)
    return dev, out


def _unit_to_sky_and_rates(
    u: Tensor, du: Tensor | None, rate_conv: float
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    """Convert unit direction ``u`` and optional derivative ``du`` into RA/Dec (deg) and east/north rates."""
    ra_rad = torch.atan2(u[..., 1], u[..., 0])
    ra_deg = torch.remainder(ra_rad * (180.0 / math.pi), 360.0)
    dec_deg = torch.asin(u[..., 2].clamp(-1.0, 1.0)) * (180.0 / math.pi)
    if du is None:
        return ra_deg, dec_deg, None, None
    rho_xy = torch.hypot(u[..., 0], u[..., 1]).clamp(min=1e-15)
    east = torch.stack(
        (-u[..., 1] / rho_xy, u[..., 0] / rho_xy, torch.zeros_like(rho_xy)), dim=-1
    )
    north = torch.linalg.cross(u, east, dim=-1)
    rate_e = (du * east).sum(dim=-1) * rate_conv
    rate_n = (du * north).sum(dim=-1) * rate_conv
    return ra_deg, dec_deg, rate_e, rate_n


def bk_to_cartesian(
    alpha: Tensor,
    beta: Tensor,
    gamma: Tensor,
    alpha_dot: Tensor,
    beta_dot: Tensor,
    gamma_dot: Tensor,
    *,
    ra0_deg: Tensor | float,
    dec0_deg: Tensor | float,
    obs0_au: Tensor | ObserverState,
) -> tuple[Tensor, Tensor]:
    """Convert Bernstein-Khushalani ``(alpha, beta, gamma, alpha_dot, beta_dot, gamma_dot)`` to ICRS ``(r0, v0)``.

    ``alpha``, ``beta`` are tangent-plane radians; ``gamma`` is ``1 / z_obs`` (1/au);
    rates are per day. Matches ``faintrail.orbit_fit.state``.
    """
    basis = _to(tangent_basis(ra0_deg, dec0_deg), alpha.device, alpha.dtype)
    obs_raw = obs0_au.pos_au if isinstance(obs0_au, ObserverState) else obs0_au
    obs0 = _as_tensor(obs_raw, alpha.dtype, alpha.device)
    ones = torch.ones_like(alpha)
    g_inv = 1.0 / gamma
    pos_loc = torch.stack((alpha, beta, ones), dim=-1) * g_inv[..., None]
    vel_loc = torch.stack((alpha_dot, beta_dot, gamma_dot), dim=-1) * g_inv[..., None]
    # R.T @ v = einsum("...ij,...i->...j", basis, v)
    r0 = obs0 + torch.einsum("...ij,...i->...j", basis, pos_loc)
    v0 = torch.einsum("...ij,...i->...j", basis, vel_loc)
    return r0, v0


def cartesian_to_bk(
    r0: Tensor,
    v0: Tensor,
    *,
    ra0_deg: Tensor | float,
    dec0_deg: Tensor | float,
    obs0_au: Tensor | ObserverState,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Inverse of :func:`bk_to_cartesian`: ICRS ``(r0, v0)`` to Bernstein-Khushalani parameters."""
    basis = _to(tangent_basis(ra0_deg, dec0_deg), r0.device, r0.dtype)
    obs_raw = obs0_au.pos_au if isinstance(obs0_au, ObserverState) else obs0_au
    obs0 = _as_tensor(obs_raw, r0.dtype, r0.device)
    d_loc = torch.einsum("...ij,...j->...i", basis, r0 - obs0)
    v_loc = torch.einsum("...ij,...j->...i", basis, v0)
    z = d_loc[..., 2]
    gamma = 1.0 / z
    return (
        d_loc[..., 0] * gamma,
        d_loc[..., 1] * gamma,
        gamma,
        v_loc[..., 0] * gamma,
        v_loc[..., 1] * gamma,
        v_loc[..., 2] * gamma,
    )


def predict_orbit(
    r0: Tensor,
    v0: Tensor,
    t0_mjd_tdb: Tensor | float,
    t_mjd_tdb: Tensor | float,
    observer: ObserverState | Tensor,
    obs_vel_au_per_day: Tensor | None = None,
    *,
    mu: float | Tensor | None = None,
    center: _Center | None = None,
    light_time_iters: int = 2,
) -> OrbitPrediction:
    """Predict apparent ICRS sky position, angular rate, distances, and phase angle for a two-body orbit.

    Pass an :class:`ObserverState` directly in ``observer`` (from :func:`observer_state`) to
    supply position, velocity, and ``center`` together; when ``mu`` is omitted, it defaults to
    ``GM_BARY`` for ``center="barycenter"`` and ``GM_SUN`` for ``center="heliocenter"``.

    Args:
        r0: ``(..., 3)`` object ICRS position at ``t0_mjd_tdb`` relative to ``center`` (au).
        v0: ``(..., 3)`` object ICRS velocity at ``t0_mjd_tdb`` relative to ``center`` (au/day).
        t0_mjd_tdb: reference epoch (TDB/TT MJD).
        t_mjd_tdb: ``(...)`` observation epoch(s) (TDB/TT MJD).
        observer: :class:`ObserverState`, or raw ``(..., 3)`` observer ICRS position tensor (au).
        obs_vel_au_per_day: optional ``(..., 3)`` observer ICRS velocity (au/day) when ``observer``
            is a raw position tensor (not allowed when ``observer`` is an :class:`ObserverState`).
        mu: gravitational parameter (au^3/day^2). Defaults to ``GM_BARY`` (barycentric) or
            ``GM_SUN`` (heliocentric).
        center: optional frame origin check (``"barycenter"`` or ``"heliocenter"``). Raises
            :class:`ValueError` if it disagrees with ``observer.center``.
        light_time_iters: light-travel-time retardation iterations (default 2: < 1e-7 arcsec).

    Returns:
        :class:`OrbitPrediction` with full autograd support.
    """
    if isinstance(observer, ObserverState):
        if obs_vel_au_per_day is not None:
            raise ValueError(
                "pass observer velocity inside ObserverState, not as obs_vel_au_per_day"
            )
        if center is not None and observer.center != center:
            raise ValueError(
                f"observer center {observer.center!r} does not match center={center!r}"
            )
        eff_center: _Center = observer.center
        obs_pos_raw = observer.pos_au
        obs_vel_raw: Tensor | None = observer.vel_au_per_day
    else:
        eff_center = "barycenter" if center is None else center
        if eff_center not in ("barycenter", "heliocenter"):
            raise ValueError(
                f"center must be 'barycenter' or 'heliocenter', got {eff_center!r}"
            )
        obs_pos_raw = observer
        obs_vel_raw = obs_vel_au_per_day

    eff_mu: float | Tensor = (
        (GM_BARY if eff_center == "barycenter" else GM_SUN) if mu is None else mu
    )

    r0_t = torch.as_tensor(r0)
    v0_t = _as_tensor(v0, r0_t.dtype, r0_t.device)
    t0_t = _as_tensor(t0_mjd_tdb, r0_t.dtype, r0_t.device)
    t_t = _as_tensor(t_mjd_tdb, r0_t.dtype, r0_t.device)
    obs_p = _as_tensor(obs_pos_raw, r0_t.dtype, r0_t.device)

    dt = t_t - t0_t
    r, v = propagate_two_body(r0_t, v0_t, dt, mu=eff_mu)
    lt = torch.zeros_like(dt)
    for _ in range(max(0, int(light_time_iters))):
        lt = torch.linalg.vector_norm(r - obs_p, dim=-1) / C_AU_DAY
        r, v = propagate_two_body(r0_t, v0_t, dt - lt, mu=eff_mu)

    rel = r - obs_p
    delta = torch.linalg.vector_norm(rel, dim=-1).clamp(min=1e-15)
    u = rel / delta[..., None]
    r_norm = torch.linalg.vector_norm(r, dim=-1).clamp(min=1e-15)

    ra_rad = torch.atan2(u[..., 1], u[..., 0])
    ra_deg = torch.remainder(ra_rad * (180.0 / math.pi), 360.0)
    dec_deg = torch.asin(u[..., 2].clamp(-1.0, 1.0)) * (180.0 / math.pi)

    # Phase angle between Sun/barycentre->object and observer->object: cos(alpha) = (r . rel) / (|r| |rel|)
    cos_phase = ((r * rel).sum(dim=-1) / (r_norm * delta)).clamp(-1.0, 1.0)
    phase_deg = torch.acos(cos_phase) * (180.0 / math.pi)

    rate_e = None
    rate_n = None
    if obs_vel_raw is not None:
        obs_v = _as_tensor(obs_vel_raw, r0_t.dtype, r0_t.device)
        # Exact apparent sky velocity: d/dt [r(t - tau) - r_obs(t)] where
        # 1 - d(tau)/dt = (1 + u.v_obs/c) / (1 + u.v/c) when light-time retardation is active.
        if int(light_time_iters) > 0:
            uv_c = (u * v).sum(dim=-1, keepdim=True) / C_AU_DAY
            uobs_c = (u * obs_v).sum(dim=-1, keepdim=True) / C_AU_DAY
            lt_factor = (1.0 + uobs_c) / (1.0 + uv_c).clamp(min=1e-6)
            w = v * lt_factor - obs_v
        else:
            w = v - obs_v
        du = (w - (w * u).sum(dim=-1, keepdim=True) * u) / delta[..., None]
        # Local east/north unit vectors at u
        rho_xy = torch.hypot(u[..., 0], u[..., 1]).clamp(min=1e-15)
        east = torch.stack(
            (-u[..., 1] / rho_xy, u[..., 0] / rho_xy, torch.zeros_like(rho_xy)), dim=-1
        )
        north = torch.linalg.cross(u, east, dim=-1)
        conv = ARCSEC_PER_RAD / 24.0  # rad/day -> arcsec/hr
        rate_e = (du * east).sum(dim=-1) * conv
        rate_n = (du * north).sum(dim=-1) * conv

    return OrbitPrediction(
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        delta_au=delta,
        r_au=r_norm,
        phase_deg=phase_deg,
        pos_au=r,
        vel_au_per_day=v,
        light_time_days=lt,
        rate_east_arcsec_hr=rate_e,
        rate_north_arcsec_hr=rate_n,
        center=eff_center,
    )


def predict_astrometric(
    ra0_deg: Tensor | float,
    dec0_deg: Tensor | float,
    pm_ra_cosdec_arcsec_yr: Tensor | float,
    pm_dec_arcsec_yr: Tensor | float,
    parallax_arcsec: Tensor | float,
    t0_mjd_tdb: Tensor | float,
    t_mjd_tdb: Tensor | float,
    observer: ObserverState | Tensor | None = None,
    obs_vel_au_per_day: Tensor | None = None,
) -> SkyTrack:
    """Predict 5-parameter astrometric motion (zero-gravity proper motion + annual parallax).

    Covers Galactic moving objects (brown dwarfs, white dwarfs, free-floating planets,
    high-proper-motion stars) as well as ultra-distant solar-system objects (``d >> 300 au``)
    smoothly down to ``parallax_arcsec = 0``.

    Model in barycentric ICRS:
        ``rho(t) = u0 + (pm_ra* e0 + pm_dec n0) * (t - t0) / 365.25 - parallax * obs_pos(t)``,
        ``u(t) = rho(t) / |rho(t)|``.

    Args:
        ra0_deg: ``(...)`` reference barycentric ICRS right ascension at ``t0_mjd_tdb`` (deg).
        dec0_deg: ``(...)`` reference barycentric ICRS declination at ``t0_mjd_tdb`` (deg).
        pm_ra_cosdec_arcsec_yr: ``(...)`` proper motion east ``d(ra)/dt * cos(dec0)`` (arcsec/yr).
        pm_dec_arcsec_yr: ``(...)`` proper motion north ``d(dec)/dt`` (arcsec/yr).
        parallax_arcsec: ``(...)`` annual parallax in arcsec (``>= 0``; ``0`` for infinite distance).
        t0_mjd_tdb: ``(...)`` reference epoch (MJD TDB/TT).
        t_mjd_tdb: ``(...)`` target observation epoch(s) (MJD TDB/TT).
        observer: optional barycentric :class:`ObserverState`, or raw ``(..., 3)`` barycentric
            observer ICRS position in au. Raises :class:`ValueError` if a heliocentric
            :class:`ObserverState` is passed. If ``None``, parallax offset is omitted.
        obs_vel_au_per_day: optional ``(..., 3)`` barycentric observer velocity in au/day when
            ``observer`` is a raw position tensor (not allowed with :class:`ObserverState`).

    Returns:
        :class:`SkyTrack` with full autograd support.
    """
    if isinstance(observer, ObserverState):
        if obs_vel_au_per_day is not None:
            raise ValueError(
                "pass observer velocity inside ObserverState, not as obs_vel_au_per_day"
            )
        if observer.center != "barycenter":
            raise ValueError(
                "predict_astrometric requires a barycentric ObserverState, "
                f"got center={observer.center!r}"
            )
        obs_pos_au: Tensor | None = observer.pos_au
        obs_vel_use: Tensor | None = observer.vel_au_per_day
    else:
        obs_pos_au = observer
        obs_vel_use = obs_vel_au_per_day

    dev, out_dtype = _resolve_device_and_dtype(
        ra0_deg,
        dec0_deg,
        pm_ra_cosdec_arcsec_yr,
        pm_dec_arcsec_yr,
        parallax_arcsec,
        t0_mjd_tdb,
        t_mjd_tdb,
        obs_pos_au,
        obs_vel_use,
    )
    work_dtype = (
        torch.float64 if out_dtype in (torch.float32, torch.float64) else out_dtype
    )

    ra0_w = _as_tensor(ra0_deg, work_dtype, dev)
    dec0_w = _as_tensor(dec0_deg, work_dtype, dev)
    pm_ra_w = _as_tensor(pm_ra_cosdec_arcsec_yr, work_dtype, dev)
    pm_dec_w = _as_tensor(pm_dec_arcsec_yr, work_dtype, dev)
    plx_w = _as_tensor(parallax_arcsec, work_dtype, dev)
    t0_w = _as_tensor(t0_mjd_tdb, work_dtype, dev)
    t_w = _as_tensor(t_mjd_tdb, work_dtype, dev)

    shapes = [
        ra0_w.shape,
        dec0_w.shape,
        pm_ra_w.shape,
        pm_dec_w.shape,
        plx_w.shape,
        t0_w.shape,
        t_w.shape,
    ]
    obs_p_w: Tensor | None = None
    obs_v_w: Tensor | None = None
    if obs_pos_au is not None:
        obs_p_w = _as_tensor(obs_pos_au, work_dtype, dev)
        shapes.append(obs_p_w.shape[:-1])
    if obs_vel_use is not None:
        obs_v_w = _as_tensor(obs_vel_use, work_dtype, dev)
        shapes.append(obs_v_w.shape[:-1])
    b_shape = torch.broadcast_shapes(*shapes)

    ra0_b = ra0_w.expand(b_shape)
    dec0_b = dec0_w.expand(b_shape)
    pm_ra_b = pm_ra_w.expand(b_shape)
    pm_dec_b = pm_dec_w.expand(b_shape)
    plx_b = plx_w.expand(b_shape)
    dt_days = (t_w - t0_w).expand(b_shape)

    basis = _to(tangent_basis(ra0_b, dec0_b), dev, work_dtype)
    e0, n0, u0 = basis[..., 0, :], basis[..., 1, :], basis[..., 2, :]

    mu_day = (pm_ra_b[..., None] * e0 + pm_dec_b[..., None] * n0) / (
        ARCSEC_PER_RAD * _DJY
    )
    p_rad = plx_b / ARCSEC_PER_RAD

    rho = u0 + mu_day * dt_days[..., None]
    if obs_p_w is not None:
        rho = rho - p_rad[..., None] * obs_p_w.expand((*b_shape, 3))

    rho_n = torch.linalg.vector_norm(rho, dim=-1).clamp(min=1e-15)
    u = rho / rho_n[..., None]

    du: Tensor | None = None
    if obs_p_w is None:
        drho = mu_day
        du = (drho - (drho * u).sum(dim=-1, keepdim=True) * u) / rho_n[..., None]
    elif obs_v_w is not None:
        drho = mu_day - p_rad[..., None] * obs_v_w.expand((*b_shape, 3))
        du = (drho - (drho * u).sum(dim=-1, keepdim=True) * u) / rho_n[..., None]

    ra_deg, dec_deg, rate_e, rate_n = _unit_to_sky_and_rates(
        u, du, ARCSEC_PER_RAD / 24.0
    )
    return SkyTrack(
        ra_deg=ra_deg.to(out_dtype),
        dec_deg=dec_deg.to(out_dtype),
        rate_east_arcsec_hr=None if rate_e is None else rate_e.to(out_dtype),
        rate_north_arcsec_hr=None if rate_n is None else rate_n.to(out_dtype),
    )


def predict_kinematic(
    ra0_deg: Tensor | float,
    dec0_deg: Tensor | float,
    rate_east_arcsec_hr: Tensor | float,
    rate_north_arcsec_hr: Tensor | float,
    dt_hours: Tensor | float,
    *,
    accel_east_arcsec_hr2: Tensor | float = 0.0,
    accel_north_arcsec_hr2: Tensor | float = 0.0,
    jerk_east_arcsec_hr3: Tensor | float = 0.0,
    jerk_north_arcsec_hr3: Tensor | float = 0.0,
) -> SkyTrack:
    """Gravity-free spherical kinematics on the unit sphere ``S^2`` via exact exponential map.

    Assumes zero orbital dynamics (only local smoothness in sky position up to jerk),
    remaining exact and singularity-free across arbitrarily wide sky arcs and celestial poles.
    Suitable for unpredicted kinematics, outgassing/non-gravitational ISOs, close NEOs,
    satellites, or single-night shift-and-stack tracks.

    Args:
        ra0_deg: ``(...)`` anchor ICRS right ascension at ``dt_hours = 0`` (deg).
        dec0_deg: ``(...)`` anchor ICRS declination at ``dt_hours = 0`` (deg).
        rate_east_arcsec_hr: ``(...)`` east angular velocity at ``dt_hours = 0`` (arcsec/hr).
        rate_north_arcsec_hr: ``(...)`` north angular velocity at ``dt_hours = 0`` (arcsec/hr).
        dt_hours: ``(...)`` elapsed time ``t - t0`` in hours.
        accel_east_arcsec_hr2: optional east angular acceleration (arcsec/hr^2).
        accel_north_arcsec_hr2: optional north angular acceleration (arcsec/hr^2).
        jerk_east_arcsec_hr3: optional east angular jerk (arcsec/hr^3).
        jerk_north_arcsec_hr3: optional north angular jerk (arcsec/hr^3).

    Returns:
        :class:`SkyTrack` with exact sky coordinates and instantaneous angular rates.
    """
    dev, out_dtype = _resolve_device_and_dtype(
        ra0_deg,
        dec0_deg,
        rate_east_arcsec_hr,
        rate_north_arcsec_hr,
        dt_hours,
        accel_east_arcsec_hr2,
        accel_north_arcsec_hr2,
        jerk_east_arcsec_hr3,
        jerk_north_arcsec_hr3,
    )
    work_dtype = (
        torch.float64 if out_dtype in (torch.float32, torch.float64) else out_dtype
    )

    ra0_w = _as_tensor(ra0_deg, work_dtype, dev)
    dec0_w = _as_tensor(dec0_deg, work_dtype, dev)
    ve_w = _as_tensor(rate_east_arcsec_hr, work_dtype, dev)
    vn_w = _as_tensor(rate_north_arcsec_hr, work_dtype, dev)
    dt_w = _as_tensor(dt_hours, work_dtype, dev)
    ae_w = _as_tensor(accel_east_arcsec_hr2, work_dtype, dev)
    an_w = _as_tensor(accel_north_arcsec_hr2, work_dtype, dev)
    je_w = _as_tensor(jerk_east_arcsec_hr3, work_dtype, dev)
    jn_w = _as_tensor(jerk_north_arcsec_hr3, work_dtype, dev)

    b_shape = torch.broadcast_shapes(
        ra0_w.shape,
        dec0_w.shape,
        ve_w.shape,
        vn_w.shape,
        dt_w.shape,
        ae_w.shape,
        an_w.shape,
        je_w.shape,
        jn_w.shape,
    )
    ra0_b = ra0_w.expand(b_shape)
    dec0_b = dec0_w.expand(b_shape)
    ve_b, vn_b = ve_w.expand(b_shape), vn_w.expand(b_shape)
    ae_b, an_b = ae_w.expand(b_shape), an_w.expand(b_shape)
    je_b, jn_b = je_w.expand(b_shape), jn_w.expand(b_shape)
    dt_b = dt_w.expand(b_shape)

    inv_arcsec = 1.0 / ARCSEC_PER_RAD
    dt2 = dt_b * dt_b
    dt3 = dt2 * dt_b
    xi = inv_arcsec * (ve_b * dt_b + 0.5 * ae_b * dt2 + (1.0 / 6.0) * je_b * dt3)
    eta = inv_arcsec * (vn_b * dt_b + 0.5 * an_b * dt2 + (1.0 / 6.0) * jn_b * dt3)
    dxi = inv_arcsec * (ve_b + ae_b * dt_b + 0.5 * je_b * dt2)
    deta = inv_arcsec * (vn_b + an_b * dt_b + 0.5 * jn_b * dt2)

    basis = _to(tangent_basis(ra0_b, dec0_b), dev, work_dtype)
    e0, n0, u0 = basis[..., 0, :], basis[..., 1, :], basis[..., 2, :]

    v_vec = xi[..., None] * e0 + eta[..., None] * n0
    dv_vec = dxi[..., None] * e0 + deta[..., None] * n0

    theta2 = xi * xi + eta * eta
    small = theta2 < 1e-8
    theta_safe = torch.sqrt(torch.where(small, torch.ones_like(theta2), theta2))
    cos_t = torch.where(
        small,
        1.0 - 0.5 * theta2 + (1.0 / 24.0) * theta2 * theta2,
        torch.cos(theta_safe),
    )
    sinc1 = torch.where(
        small,
        1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0,
        torch.sin(theta_safe) / theta_safe,
    )
    dsinc1 = torch.where(
        small,
        -1.0 / 3.0 + theta2 / 30.0 - (theta2 * theta2) / 840.0,
        (theta_safe * torch.cos(theta_safe) - torch.sin(theta_safe))
        / (theta_safe * theta_safe * theta_safe),
    )

    u = cos_t[..., None] * u0 + sinc1[..., None] * v_vec
    v_dot_dv = xi * dxi + eta * deta
    du = (
        (-sinc1 * v_dot_dv)[..., None] * u0
        + (dsinc1 * v_dot_dv)[..., None] * v_vec
        + sinc1[..., None] * dv_vec
    )

    ra_deg, dec_deg, rate_e, rate_n = _unit_to_sky_and_rates(u, du, ARCSEC_PER_RAD)
    return SkyTrack(
        ra_deg=ra_deg.to(out_dtype),
        dec_deg=dec_deg.to(out_dtype),
        rate_east_arcsec_hr=None if rate_e is None else rate_e.to(out_dtype),
        rate_north_arcsec_hr=None if rate_n is None else rate_n.to(out_dtype),
    )
