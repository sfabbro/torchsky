"""PSF-matched values on native pixels, and reading other exposures at the same places.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**What this tests.** For any continuous detector position ``(x, y)`` in an exposure with
calibrated counts ``d``, sky level ``b``, noise variance ``v`` (of the sky and readout,
never from the pixel itself) and usable-pixel mask ``m``, the PSF-matched sums on native
pixels are

.. math::

    \\psi(x, y) = \\sum_p h(p; x, y) \\, w_p (d_p - b_p), \\qquad
    \\phi(x, y) = \\sum_p h(p; x, y)^2 \\, w_p,

where ``w_p = m_p / v_p`` and ``h(p; x, y) = \\sum_q c_q(x, y) \\, h_q(p - x, p - y)`` is
the pixel-integrated, possibly spatially varying blur centred at ``(x, y)``. A point
source of flux ``f`` injected at ``(x, y)`` produces ``E[psi] = f phi``, so
``f_hat = psi / phi`` is an unbiased flux estimator with variance ``1 / phi``, and
``z = psi / sqrt(phi)`` is the unit-variance matched-filter signal-to-noise ratio.

Two exact-parity evaluation paths are provided:

* ``mode="direct"`` evaluates the sum directly on native pixels around each query point,
  with zero upfront FFT work (best for small query batches such as forced photometry or
  follow-up along a few tracks).
* ``mode="map"`` precomputes oversampled matched-filter maps ``(psi, phi)`` via native-size
  per-phase FFTs (compressing multi-mode squared kernels ``h_q h_r`` by SVD) and reads
  arbitrary continuous positions by quintic B-spline interpolation. Because the bandwidth of
  ``psi`` is bounded by ``h`` and that of ``phi`` by ``h^2`` regardless of masks or bright
  sources, oversampling automatically chosen from ``h^2`` matches the direct sum to better
  than ``1e-4`` across ground and space PSFs, and scales to millions of queries per
  exposure.

:func:`read_exposures` and :func:`summarize_exposures` project sky coordinates
``(ra_deg, dec_deg)`` onto each exposure's own pixel grid via its WCS, never resampling or
building a static sky map, and support leaving any exposure out of the sums.

**Conventions.** Positions are 0-indexed pixel centres, ``x`` along columns and ``y``
along rows. A mask is Boolean and ``True`` for usable pixels, matching
:class:`torchsky.experimental.record.Exposure`.

**Promotion needs**: parity against direct native-pixel sums on real ground and space
exposures (to better than ``1e-4``), flux recovery on sources injected into raw pixels,
and measured CPU and GPU throughput in ``torchsky-harness``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from ..device import _as_tensor, _to
from ..map.operators.nested_kernel import _fast_len
from ..spectral_measure import GaussianBeam
from ..wcs.core import WCS, _sky_wcs
from .record import Exposure, Response, _degrees, _knots, _sample
from .render import PSFModes
from .trailed import _trail_quadrature

__all__ = [
    "MatchedExposure",
    "MatchedSummary",
    "MatchedTrend",
    "MatchedValues",
    "SourceShape",
    "TrendPrediction",
    "matched_values",
    "read_exposures",
    "source_shape",
    "summarize_exposures",
    "summarize_pixels",
]

# Quintic B-spline support half-width in grid cells (6 taps -> indices -2..+3).
_SPLINE_MARGIN = 3
# Default query count above which map mode beats direct native-pixel evaluation.
_DIRECT_THRESHOLD = 4096
# Default chunk size for direct evaluation (bounds intermediate patch memory).
_DIRECT_CHUNK = 512
# Minimum valid phi relative to peak or zero guard to avoid division by tiny spline ripples.
_PHI_EPS = 1e-30


def _as_wcs(wcs: Any) -> Any:
    if isinstance(wcs, WCS):
        return wcs
    if hasattr(wcs, "world_to_pixel") and hasattr(wcs, "pixel_to_world"):
        return wcs
    if isinstance(wcs, dict):
        return _sky_wcs(WCS(wcs))
    raise TypeError(
        "wcs must be a torchsky WCS, header dict, or provide world_to_pixel"
    )


def _as_response(response: Response | PSFModes | Tensor) -> Response:
    if isinstance(response, Response):
        return response
    if isinstance(response, PSFModes):
        if response.n_modes > 1:
            raise ValueError(
                "a multi-mode PSFModes must be wrapped in Response with weights"
            )
        return Response(response, weights=None)
    if isinstance(response, Tensor):
        if response.ndim == 2:
            modes = response[None]
        elif response.ndim == 3 and response.shape[0] == 1:
            modes = response
        else:
            raise ValueError("a raw PSF tensor must have shape (K, K) or (1, K, K)")
        return Response(
            PSFModes(modes, oversample=1, pixel_integrated=True), weights=None
        )
    raise TypeError("response must be a Response, PSFModes, or 2D PSF tensor")


def _prepare_pixel_psf(
    response: Response, device: torch.device
) -> tuple[Tensor, int, int]:
    """Pixel-integrated PSF tables ``(Q, M, M)`` in float64 on ``device``, its oversample,
    and native-pixel half-width ``half_nat``.

    Normalized so that any native-pixel stride-``o_in`` slice of mode 0 sums to 1.0.
    """
    psf = response.psf
    if isinstance(psf, GaussianBeam):
        raise TypeError("the beam of a header needs an Exposure: use from_exposure")
    if isinstance(psf, PSFModes):
        table = _to(psf.modes.detach(), device, torch.float64)
        o_in = psf.oversample
        pixel_integrated = psf.pixel_integrated
    else:
        table = _to(psf.detach(), device, torch.float64)
        o_in = 1
        pixel_integrated = True

    if not pixel_integrated:
        table = F.pad(table, [o_in] * 4)
        f = torch.fft.fftfreq(table.shape[-1], dtype=torch.float64, device=device)
        box = torch.sinc(f * o_in)
        table = torch.fft.ifft2(torch.fft.fft2(table) * (box[:, None] * box)).real

    s0 = table[0].sum()
    if not (torch.isfinite(s0) and float(s0) > 0.0):
        raise ValueError("PSF mode 0 must have positive finite sum")
    table = table * (float(o_in * o_in) / s0)

    # Native-pixel half-width that stays strictly inside the quintic spline support.
    mid = table.shape[-1] // 2
    usable_cells = max(mid - _SPLINE_MARGIN - 1, 0)
    half_nat = max(1, usable_cells // o_in)
    return table, o_in, half_nat


def _choose_oversample(table0: Tensor, o_in: int, max_oversample: int = 4) -> int:
    """Smallest integer oversample ``O`` whose Nyquist contains > 1 - 1e-8 of ``h_0^2`` energy."""
    k2 = table0 * table0
    spec = torch.fft.fft2(k2).abs().square()
    total = float(spec.sum())
    if total <= 0.0:
        return 2
    freqs = torch.fft.fftfreq(k2.shape[-1], d=1.0 / o_in, device=table0.device).abs()
    fmax = torch.maximum(freqs[:, None], freqs[None, :])
    for o in range(1, max_oversample + 1):
        outside = float(spec[fmax > 0.5 * o].sum()) / total
        if outside < 1e-8:
            return o
    return max_oversample


def _spline1d_weights(t: Tensor) -> Tensor:
    """Quintic B-spline weights ``(..., 6)`` at fractional cell offset ``t`` in ``[0, 1)``."""
    w = [torch.ones_like(t)]
    for d in range(1, 6):
        left = [torch.zeros_like(t), *w]
        right = [*w, torch.zeros_like(t)]
        w = [((t + d - j) * left[j] + (j + 1 - t) * right[j]) / d for j in range(d + 1)]
    return torch.stack(w, dim=-1)


@dataclass(frozen=True, eq=False)
class MatchedValues:
    """PSF-matched sums ``psi`` and ``phi`` at queried positions.

    Args:
        psi: ``(...)`` weighted matched sum ``sum_p h(p) (d_p - b_p) / v_p``.
        phi: ``(...)`` matched inverse variance ``sum_p h(p)^2 / v_p`` (nonnegative).
        inside: ``(...)`` Boolean, ``True`` where the position lay inside the detector.
    """

    psi: Tensor
    phi: Tensor
    inside: Tensor

    @property
    def valid(self) -> Tensor:
        """``(...)`` Boolean, ``True`` where the position had positive matched weight."""
        return self.inside & torch.isfinite(self.phi) & (self.phi > _PHI_EPS)

    @property
    def snr(self) -> Tensor:
        """``(...)`` matched-filter S/N ``psi / sqrt(phi)``, zero where invalid."""
        ok = self.valid
        safe_phi = torch.where(ok, self.phi, torch.ones_like(self.phi))
        return torch.where(
            ok, self.psi / torch.sqrt(safe_phi), torch.zeros_like(self.psi)
        )

    @property
    def flux(self) -> Tensor:
        """``(...)`` maximum-likelihood point-source flux ``psi / phi``, NaN where invalid."""
        ok = self.valid
        safe_phi = torch.where(ok, self.phi, torch.ones_like(self.phi))
        return torch.where(
            ok, self.psi / safe_phi, torch.full_like(self.psi, float("nan"))
        )

    @property
    def flux_error(self) -> Tensor:
        """``(...)`` 1-sigma flux uncertainty ``1 / sqrt(phi)``, inf where invalid."""
        ok = self.valid
        safe_phi = torch.where(ok, self.phi, torch.ones_like(self.phi))
        return torch.where(
            ok, torch.rsqrt(safe_phi), torch.full_like(self.psi, float("inf"))
        )


def _update_extremes_(
    ext_psi: Tensor,
    ext_phi: Tensor,
    psi64: Tensor,
    phi64: Tensor,
    ok: Tensor,
    *,
    ext_x: Tensor | None = None,
    x: Tensor | None = None,
) -> None:
    """In-place streaming update of top-2 max-z (slots 0, 1) and top-2 min-z (slots 2, 3)."""
    z = torch.where(ok, psi64 / torch.sqrt(phi64.clamp(min=_PHI_EPS)), 0.0)
    x_exp = (
        x.expand((*psi64.shape, x.shape[-1]))
        if (ext_x is not None and x is not None)
        else None
    )

    # Max pair (slots 0, 1)
    occ0 = ext_phi[..., 0] > _PHI_EPS
    z0 = torch.where(
        occ0,
        ext_psi[..., 0] / torch.sqrt(ext_phi[..., 0].clamp(min=_PHI_EPS)),
        torch.full_like(z, -math.inf),
    )
    occ1 = ext_phi[..., 1] > _PHI_EPS
    z1 = torch.where(
        occ1,
        ext_psi[..., 1] / torch.sqrt(ext_phi[..., 1].clamp(min=_PHI_EPS)),
        torch.full_like(z, -math.inf),
    )
    beats0 = ok & (z > z0)
    beats1 = ok & (~beats0) & (z > z1)

    ext_psi[..., 1] = torch.where(
        beats0, ext_psi[..., 0], torch.where(beats1, psi64, ext_psi[..., 1])
    )
    ext_phi[..., 1] = torch.where(
        beats0, ext_phi[..., 0], torch.where(beats1, phi64, ext_phi[..., 1])
    )
    if ext_x is not None and x_exp is not None:
        ext_x[..., 1, :] = torch.where(
            beats0[..., None],
            ext_x[..., 0, :],
            torch.where(beats1[..., None], x_exp, ext_x[..., 1, :]),
        )
    ext_psi[..., 0] = torch.where(beats0, psi64, ext_psi[..., 0])
    ext_phi[..., 0] = torch.where(beats0, phi64, ext_phi[..., 0])
    if ext_x is not None and x_exp is not None:
        ext_x[..., 0, :] = torch.where(beats0[..., None], x_exp, ext_x[..., 0, :])

    # Min pair (slots 2, 3)
    occ2 = ext_phi[..., 2] > _PHI_EPS
    z2 = torch.where(
        occ2,
        ext_psi[..., 2] / torch.sqrt(ext_phi[..., 2].clamp(min=_PHI_EPS)),
        torch.full_like(z, math.inf),
    )
    occ3 = ext_phi[..., 3] > _PHI_EPS
    z3 = torch.where(
        occ3,
        ext_psi[..., 3] / torch.sqrt(ext_phi[..., 3].clamp(min=_PHI_EPS)),
        torch.full_like(z, math.inf),
    )
    beats2 = ok & (z < z2)
    beats3 = ok & (~beats2) & (z < z3)

    ext_psi[..., 3] = torch.where(
        beats2, ext_psi[..., 2], torch.where(beats3, psi64, ext_psi[..., 3])
    )
    ext_phi[..., 3] = torch.where(
        beats2, ext_phi[..., 2], torch.where(beats3, phi64, ext_phi[..., 3])
    )
    if ext_x is not None and x_exp is not None:
        ext_x[..., 3, :] = torch.where(
            beats2[..., None],
            ext_x[..., 2, :],
            torch.where(beats3[..., None], x_exp, ext_x[..., 3, :]),
        )
    ext_psi[..., 2] = torch.where(beats2, psi64, ext_psi[..., 2])
    ext_phi[..., 2] = torch.where(beats2, phi64, ext_phi[..., 2])
    if ext_x is not None and x_exp is not None:
        ext_x[..., 2, :] = torch.where(beats2[..., None], x_exp, ext_x[..., 2, :])


def _remove_from_extremes(
    ext_psi: Tensor,
    ext_phi: Tensor,
    psi64: Tensor,
    phi64: Tensor,
    ok: Tensor,
    *,
    ext_x: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Leave-one-out promotion of top-2 extremes when removing ``(psi64, phi64)``."""
    ep = ext_psi.clone()
    eq = ext_phi.clone()
    ex = ext_x.clone() if ext_x is not None else None
    zeros = torch.zeros_like(psi64)
    zeros_x = torch.zeros_like(ex[..., 0, :]) if ex is not None else None

    for s0, s1 in ((0, 1), (2, 3)):
        tol_p = 1e-10 * (1.0 + psi64.abs() + ep[..., s0].abs())
        tol_q = 1e-10 * (1.0 + phi64.abs() + eq[..., s0].abs())
        m0 = (
            ok
            & (eq[..., s0] > _PHI_EPS)
            & ((psi64 - ep[..., s0]).abs() <= tol_p)
            & ((phi64 - eq[..., s0]).abs() <= tol_q)
        )
        tol_p1 = 1e-10 * (1.0 + psi64.abs() + ep[..., s1].abs())
        tol_q1 = 1e-10 * (1.0 + phi64.abs() + eq[..., s1].abs())
        m1 = (
            ok
            & (~m0)
            & (eq[..., s1] > _PHI_EPS)
            & ((psi64 - ep[..., s1]).abs() <= tol_p1)
            & ((phi64 - eq[..., s1]).abs() <= tol_q1)
        )
        ep[..., s0] = torch.where(m0, ep[..., s1], ep[..., s0])
        eq[..., s0] = torch.where(m0, eq[..., s1], eq[..., s0])
        clear1 = m0 | m1
        ep[..., s1] = torch.where(clear1, zeros, ep[..., s1])
        eq[..., s1] = torch.where(clear1, zeros, eq[..., s1])
        if ex is not None and zeros_x is not None:
            ex[..., s0, :] = torch.where(m0[..., None], ex[..., s1, :], ex[..., s0, :])
            ex[..., s1, :] = torch.where(clear1[..., None], zeros_x, ex[..., s1, :])
    return ep, eq, ex


@dataclass(frozen=True, eq=False)
class SourceShape:
    """Native-pixel 2D shape diagnostics for point sources and trails.

    Tests how well the data around a point or trailed path matches the instrument's
    point-spread function versus cosmic rays, astrometric dipoles, or extended halos.

    Args:
        chi2: ``(...)`` total weighted squared residual ``sum_p w_p (y_p - f h_p)^2``.
        dof: ``(...)`` int64 degrees of freedom ``max(n_pixels - k_fit, 1)``.
        reduced_chi2: ``(...)`` reduced PSF-shape chi-square ``chi2 / dof`` (0 for a
            noiseless PSF, expected 1.0 on Gaussian noise + true PSF).
        sharpness: ``(...)`` scale-invariant concentration ratio ``C_obs / C_psf`` (1.0 for
            a true point or trailed PSF, ~1.5 for a 1-pixel cosmic ray, ~0.75 for a flat halo).
        dipole_snr: ``(...)`` orthogonalized first-moment dipole S/N ``sqrt(g^T J^{-1} g)``.
        dx: ``(...)`` mask-safe x centroid offset from the queried ``x`` in native pixels.
        dy: ``(...)`` mask-safe y centroid offset from the queried ``y`` in native pixels.
        offset: ``(...)`` radial centroid offset ``hypot(dx, dy)`` in native pixels.
        values: :class:`MatchedValues` ``(psi, phi, inside)`` measured on the native stamp.
        flux: ``(...)`` flux used to evaluate the residual (fitted ``psi / phi`` or supplied).
        n_pixels: ``(...)`` int64 number of usable pixels in the native stamp.
        inside: ``(...)`` Boolean, ``True`` where the queried position/trail intersected the detector.
    """

    chi2: Tensor
    dof: Tensor
    reduced_chi2: Tensor
    sharpness: Tensor
    dipole_snr: Tensor
    dx: Tensor
    dy: Tensor
    offset: Tensor
    values: MatchedValues
    flux: Tensor
    n_pixels: Tensor
    inside: Tensor


@dataclass(frozen=True, eq=False)
class MatchedSummary:
    """Grouped sums of matched values over a set of exposures, accumulated in float64.

    Args:
        sum_psi: ``(G, *S)`` float64 sum of ``psi`` over valid exposures in each group.
        sum_phi: ``(G, *S)`` float64 sum of ``phi`` over valid exposures in each group.
        sum_z2: ``(G, *S)`` float64 sum of ``z^2 = psi^2 / phi`` over valid exposures.
        count: ``(G, *S)`` int64 number of valid exposures contributing to each group.
        ext_psi: optional ``(G, *S, 4)`` float64 top-2 max-z and top-2 min-z ``psi`` values
            for exact leave-worst-1-out scatter :meth:`chi_without_worst`.
        ext_phi: optional ``(G, *S, 4)`` float64 matching ``phi`` values for ``ext_psi``.
    """

    sum_psi: Tensor
    sum_phi: Tensor
    sum_z2: Tensor
    count: Tensor
    ext_psi: Tensor | None = None
    ext_phi: Tensor | None = None

    def without(self, values: MatchedValues, group: int) -> MatchedSummary:
        """Return a new summary with one exposure's ``values`` removed from ``group``."""
        ok = values.valid.to(device=self.sum_psi.device)
        psi64 = torch.where(
            ok, _to(values.psi, self.sum_psi.device, torch.float64), 0.0
        )
        phi64 = torch.where(
            ok, _to(values.phi, self.sum_psi.device, torch.float64), 0.0
        )
        z2_64 = torch.where(
            ok,
            _to(values.snr, self.sum_psi.device, torch.float64).square(),
            0.0,
        )
        cnt = ok.to(torch.int64)

        sum_psi = self.sum_psi.clone()
        sum_phi = self.sum_phi.clone()
        sum_z2 = self.sum_z2.clone()
        count = self.count.clone()
        sum_psi[group] = sum_psi[group] - psi64
        sum_phi[group] = (sum_phi[group] - phi64).clamp(min=0.0)
        sum_z2[group] = (sum_z2[group] - z2_64).clamp(min=0.0)
        count[group] = (count[group] - cnt).clamp(min=0)

        ext_psi = None
        ext_phi = None
        if self.ext_psi is not None and self.ext_phi is not None:
            ext_psi = self.ext_psi.clone()
            ext_phi = self.ext_phi.clone()
            ep_g, eq_g, _ = _remove_from_extremes(
                self.ext_psi[group], self.ext_phi[group], psi64, phi64, ok
            )
            ext_psi[group] = ep_g
            ext_phi[group] = eq_g
        return MatchedSummary(sum_psi, sum_phi, sum_z2, count, ext_psi, ext_phi)

    def chi(self) -> Tensor:
        """Exact algebraic reduced residual RMS ``sqrt(RSS / max(count - 1, 1))``."""
        has = (self.count > 0) & (self.sum_phi > _PHI_EPS)
        sphi = torch.where(has, self.sum_phi, torch.ones_like(self.sum_phi))
        rss = (self.sum_z2 - torch.where(has, self.sum_psi.square() / sphi, 0.0)).clamp(
            min=0.0
        )
        dof = (self.count - 1).clamp(min=1).to(torch.float64)
        return torch.where(
            self.count >= 2, torch.sqrt(rss / dof + 1e-6), torch.ones_like(rss)
        )

    def chi_without_worst(self) -> Tensor:
        """Smaller reduced residual RMS after dropping either the highest-``z`` or lowest-``z`` exposure.

        Uses exact algebraic rank-1 downdating of the highest-``z`` and lowest-``z``
        contributing exposures so a single arbitrary cosmic ray or dead pixel does not
        inflate the scatter, while persistent star-halo or variable-star scatter fires
        normally. Because it keeps the smaller of the two drops, its expectation on pure
        unit Gaussian noise sits slightly below ``1.0``.
        """
        full_chi = self.chi()
        if self.ext_psi is None or self.ext_phi is None:
            return full_chi
        ext_psi = self.ext_psi
        ext_phi = self.ext_phi

        def _drop_slot(slot: int) -> Tensor:
            p_k = ext_psi[..., slot]
            q_k = ext_phi[..., slot]
            has_k = (q_k > _PHI_EPS) & (self.count >= 3)
            z2_k = torch.where(has_k, p_k.square() / q_k.clamp(min=_PHI_EPS), 0.0)
            s_psi = torch.where(has_k, self.sum_psi - p_k, self.sum_psi)
            s_phi = torch.where(
                has_k, (self.sum_phi - q_k).clamp(min=0.0), self.sum_phi
            )
            s_z2 = torch.where(has_k, (self.sum_z2 - z2_k).clamp(min=0.0), self.sum_z2)
            cnt = torch.where(has_k, (self.count - 1).clamp(min=0), self.count)
            has = (cnt > 0) & (s_phi > _PHI_EPS)
            sphi_s = torch.where(has, s_phi, torch.ones_like(s_phi))
            rss = (s_z2 - torch.where(has, s_psi.square() / sphi_s, 0.0)).clamp(min=0.0)
            dof = (cnt - 1).clamp(min=1).to(torch.float64)
            return torch.where(
                cnt >= 2, torch.sqrt(rss / dof + 1e-6), torch.ones_like(rss)
            )

        chi_best = torch.minimum(_drop_slot(0), _drop_slot(2))
        return torch.where(self.count >= 3, chi_best, torch.ones_like(full_chi))


@dataclass(frozen=True, eq=False)
class TrendPrediction:
    """Weighted multi-linear trend prediction at target covariates.

    Args:
        flux: ``(*S)`` predicted flux ``f_0 + (x - x_bar) . beta``.
        flux_error: ``(*S)`` uncapped 1-sigma prediction uncertainty in flux units,
            ``sqrt(1 / sum_phi + (x - x_bar)^T M^{-1} (x - x_bar))`` (``inf`` where
            ``count == 0``).
        intercept: ``(*S)`` inverse-variance weighted mean flux ``sum_psi / sum_phi``.
        slopes: ``(*S, D)`` fitted covariate slopes ``beta`` (zeros where ``count < min_count``).
        chi: ``(*S)`` exact algebraic reduced residual RMS ``sqrt(RSS / dof)``.
        chi_without_worst: ``(*S)`` smaller reduced residual RMS after dropping either the
            highest-``z`` or lowest-``z`` exposure. Because it keeps the smaller of the two
            drops, its expectation on pure unit Gaussian noise sits slightly below ``1.0``.
        mean_covariates: ``(*S, D)`` precision-weighted mean covariates ``x_bar``.
        count: ``(*S)`` int64 valid contributing exposure count.
        snr: optional ``(*S)`` predicted matched-filter S/N ``flux * sqrt(precision)``,
            populated only when ``precision`` is passed to :meth:`MatchedTrend.predict`.
        relative_variance: optional ``(*S)`` dimensionless uncapped intercept variance ratio
            ``precision / sum_phi`` (``inf`` where ``count == 0``), populated only when
            ``precision`` is passed.
        leverage_variance: optional ``(*S)`` dimensionless uncapped slope leverage variance
            ratio ``precision * (x - x_bar)^T M^{-1} (x - x_bar)``, populated only when
            ``precision`` is passed.
    """

    flux: Tensor
    flux_error: Tensor
    intercept: Tensor
    slopes: Tensor
    chi: Tensor
    chi_without_worst: Tensor
    mean_covariates: Tensor
    count: Tensor
    snr: Tensor | None = None
    relative_variance: Tensor | None = None
    leverage_variance: Tensor | None = None


def _solve_sym_small(mat: Tensor, rhs: Tensor) -> Tensor:
    """Fast scale-invariant vectorized solve ``mat @ x = rhs`` for symmetric PD ``mat`` (``d <= 3``)."""
    d = int(rhs.shape[-1])
    if d == 1:
        return rhs / mat[..., 0, 0:1].clamp(min=_PHI_EPS)
    # Bring the diagonal to one, so that det depends neither on the units of the fluxes
    # (ADU, nJy, Jy) nor on those of the covariates (airmass beside a date in days)
    scale = mat.diagonal(dim1=-2, dim2=-1).clamp(min=_PHI_EPS).sqrt()
    m = mat / (scale[..., :, None] * scale[..., None, :])
    r = rhs / scale
    if d == 2:
        a00 = m[..., 0, 0]
        a01 = m[..., 0, 1]
        a11 = m[..., 1, 1]
        det = (a00 * a11 - a01 * a01).clamp(min=1e-18)
        r0 = r[..., 0]
        r1 = r[..., 1]
        x = torch.stack(
            [(a11 * r0 - a01 * r1) / det, (-a01 * r0 + a00 * r1) / det], dim=-1
        )
    elif d == 3:
        a00 = m[..., 0, 0]
        a01 = m[..., 0, 1]
        a02 = m[..., 0, 2]
        a11 = m[..., 1, 1]
        a12 = m[..., 1, 2]
        a22 = m[..., 2, 2]
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = (a00 * c00 + a01 * c01 + a02 * c02).clamp(min=1e-18)
        r0 = r[..., 0]
        r1 = r[..., 1]
        r2 = r[..., 2]
        x = torch.stack(
            [
                (c00 * r0 + c01 * r1 + c02 * r2) / det,
                (c01 * r0 + c11 * r1 + c12 * r2) / det,
                (c02 * r0 + c12 * r1 + c22 * r2) / det,
            ],
            dim=-1,
        )
    else:
        x = torch.linalg.solve(m, r[..., None]).squeeze(-1)
    return x / scale


def _regression_solve_and_rss(
    sum_phi: Tensor,
    sum_psi: Tensor,
    sum_z2: Tensor,
    sum_phi_x: Tensor,
    sum_phi_xx: Tensor,
    sum_psi_x: Tensor,
    count: Tensor,
    *,
    ridge_t: Tensor,
    min_count_for_slopes: int,
    feature_scales: Tensor | Sequence[float] | None,
    xe_fallback: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Solve centered weighted ridge regression and return ``(f0, x_bar, beta, mat_safe, has, has_slopes, rss, dof, chi)``."""
    dev = sum_phi.device
    d_cov = int(sum_phi_x.shape[-1])
    has = (count > 0) & (sum_phi > _PHI_EPS)
    sphi = torch.where(has, sum_phi, torch.ones_like(sum_phi))
    f0 = torch.where(has, sum_psi / sphi, torch.zeros_like(sum_psi))

    xe_b = xe_fallback.expand((*sum_phi.shape, d_cov))
    x_bar = torch.where(has[..., None], sum_phi_x / sphi[..., None], xe_b)

    cov_xx = sum_phi_xx - sphi[..., None, None] * (
        x_bar[..., :, None] * x_bar[..., None, :]
    )
    cov_xx = 0.5 * (cov_xx + cov_xx.transpose(-1, -2))
    rhs = sum_psi_x - f0[..., None] * sum_phi_x

    if feature_scales is None:
        scales = torch.maximum(x_bar.abs(), torch.ones_like(x_bar))
    else:
        sc_t = _as_tensor(feature_scales, torch.float64, dev)
        if sc_t.ndim == 0:
            sc_t = sc_t.expand(d_cov)
        scales = sc_t.expand_as(x_bar).clamp(min=1e-6)

    diag_reg = (ridge_t * sphi[..., None] * (scales * scales)).clamp(min=_PHI_EPS)
    mat = cov_xx.clone()
    mat.diagonal(dim1=-2, dim2=-1).clamp_(min=0.0).add_(diag_reg)

    has_slopes = has & (count >= int(min_count_for_slopes))
    eye = torch.eye(d_cov, dtype=torch.float64, device=dev).expand_as(mat)
    mat_safe = torch.where(has_slopes[..., None, None], mat, eye)
    rhs_safe = torch.where(has_slopes[..., None], rhs, torch.zeros_like(rhs))
    beta = _solve_sym_small(mat_safe, rhs_safe)
    beta = torch.where(has_slopes[..., None], beta, torch.zeros_like(beta))

    c_int = f0 - (beta * x_bar).sum(dim=-1)
    beta_xx_beta = (
        (beta[..., None, :] @ sum_phi_xx @ beta[..., :, None]).squeeze(-1).squeeze(-1)
    )
    rss = (
        sum_z2
        - 2.0 * c_int * sum_psi
        - 2.0 * (beta * sum_psi_x).sum(dim=-1)
        + (c_int * c_int) * sum_phi
        + 2.0 * c_int * (beta * sum_phi_x).sum(dim=-1)
        + beta_xx_beta
    ).clamp(min=0.0)
    dof = torch.where(
        has_slopes,
        (count - (1 + d_cov)).clamp(min=1).to(torch.float64),
        (count - 1).clamp(min=1).to(torch.float64),
    )
    chi = torch.where(count >= 2, torch.sqrt(rss / dof + 1e-6), torch.ones_like(rss))
    return f0, x_bar, beta, mat_safe, has, has_slopes, rss, dof, chi


@dataclass(frozen=True, eq=False)
class MatchedTrend:
    """Streaming float64 weighted linear flux trend over matched exposures with exact LOO.

    Accumulates exact normal-equation sufficient statistics for ``f_i = c + beta . x_i``
    with precision weights ``phi_i`` (e.g. ``x_i = [FWHM_i^2, ln(lambda_i / lambda_ref)]``
    to jointly model extended seeing halos and multi-filter stellar/galaxy colours without
    storing individual exposures or subtracting any static sky).

    Also maintains exact top-2 max-``z`` and top-2 min-``z`` extreme exposures so
    :meth:`predict` produces leave-worst-1-out scatter ``chi_without_worst`` in O(1) memory
    with exact LOO via :meth:`without`.

    Args:
        sum_phi: ``(*S)`` float64 sum of ``phi_i``.
        sum_psi: ``(*S)`` float64 sum of ``psi_i``.
        sum_z2: ``(*S)`` float64 sum of ``z_i^2 = psi_i^2 / phi_i``.
        sum_phi_x: ``(*S, D)`` float64 sum of ``phi_i * x_i``.
        sum_phi_xx: ``(*S, D, D)`` float64 sum of ``phi_i * x_i x_i^T``.
        sum_psi_x: ``(*S, D)`` float64 sum of ``psi_i * x_i``.
        count: ``(*S)`` int64 number of valid contributing exposures.
        ext_psi: optional ``(*S, 4)`` float64 top-2 max-z and min-z ``psi`` values.
        ext_phi: optional ``(*S, 4)`` float64 matching ``phi`` values.
        ext_x: optional ``(*S, 4, D)`` float64 matching covariate vectors.
    """

    sum_phi: Tensor
    sum_psi: Tensor
    sum_z2: Tensor
    sum_phi_x: Tensor
    sum_phi_xx: Tensor
    sum_psi_x: Tensor
    count: Tensor
    ext_psi: Tensor | None = None
    ext_phi: Tensor | None = None
    ext_x: Tensor | None = None

    @property
    def n_covariates(self) -> int:
        return int(self.sum_phi_x.shape[-1])

    @classmethod
    def zeros(
        cls,
        shape: tuple[int, ...],
        n_covariates: int,
        *,
        device: torch.device | str | None = None,
    ) -> MatchedTrend:
        """Create an empty float64 trend accumulator for spatial ``shape`` and ``D`` covariates."""
        if (
            isinstance(n_covariates, bool)
            or not isinstance(n_covariates, int)
            or n_covariates < 1
        ):
            raise ValueError("n_covariates must be a positive integer")
        dev = torch.device(device) if device is not None else torch.device("cpu")
        return cls(
            sum_phi=torch.zeros(shape, dtype=torch.float64, device=dev),
            sum_psi=torch.zeros(shape, dtype=torch.float64, device=dev),
            sum_z2=torch.zeros(shape, dtype=torch.float64, device=dev),
            sum_phi_x=torch.zeros(
                (*shape, n_covariates), dtype=torch.float64, device=dev
            ),
            sum_phi_xx=torch.zeros(
                (*shape, n_covariates, n_covariates), dtype=torch.float64, device=dev
            ),
            sum_psi_x=torch.zeros(
                (*shape, n_covariates), dtype=torch.float64, device=dev
            ),
            count=torch.zeros(shape, dtype=torch.int64, device=dev),
            ext_psi=torch.zeros((*shape, 4), dtype=torch.float64, device=dev),
            ext_phi=torch.zeros((*shape, 4), dtype=torch.float64, device=dev),
            ext_x=torch.zeros(
                (*shape, 4, n_covariates), dtype=torch.float64, device=dev
            ),
        )

    def _as_cov_vec(self, covariates: Tensor | Sequence[float]) -> Tensor:
        x = _as_tensor(covariates, torch.float64, self.sum_phi.device)
        if x.ndim == 0:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.n_covariates:
            raise ValueError(
                f"covariates last dim must be {self.n_covariates}, got {x.shape[-1]}"
            )
        return x

    def update_(
        self, values: MatchedValues, covariates: Tensor | Sequence[float]
    ) -> MatchedTrend:
        """In-place streaming update adding one exposure's ``MatchedValues`` at ``covariates``."""
        x = self._as_cov_vec(covariates)
        ok = values.valid.to(device=self.sum_phi.device)
        if not bool(ok.any()):
            return self
        psi64 = torch.where(
            ok, _to(values.psi, self.sum_phi.device, torch.float64), 0.0
        )
        phi64 = torch.where(
            ok, _to(values.phi, self.sum_phi.device, torch.float64), 0.0
        )
        z2_64 = torch.where(
            ok,
            _to(values.snr, self.sum_phi.device, torch.float64).square(),
            0.0,
        )
        self.sum_phi.add_(phi64)
        self.sum_psi.add_(psi64)
        self.sum_z2.add_(z2_64)
        self.sum_phi_x.add_(phi64[..., None] * x)
        self.sum_phi_xx.add_(
            phi64[..., None, None] * (x[..., :, None] * x[..., None, :])
        )
        self.sum_psi_x.add_(psi64[..., None] * x)
        self.count.add_(ok.to(torch.int64))
        if self.ext_psi is not None and self.ext_phi is not None:
            _update_extremes_(
                self.ext_psi,
                self.ext_phi,
                psi64,
                phi64,
                ok,
                ext_x=self.ext_x,
                x=x,
            )
        return self

    def add(
        self, values: MatchedValues, covariates: Tensor | Sequence[float]
    ) -> MatchedTrend:
        """Return a new trend with ``values`` added at ``covariates``."""
        out = MatchedTrend(
            sum_phi=self.sum_phi.clone(),
            sum_psi=self.sum_psi.clone(),
            sum_z2=self.sum_z2.clone(),
            sum_phi_x=self.sum_phi_x.clone(),
            sum_phi_xx=self.sum_phi_xx.clone(),
            sum_psi_x=self.sum_psi_x.clone(),
            count=self.count.clone(),
            ext_psi=None if self.ext_psi is None else self.ext_psi.clone(),
            ext_phi=None if self.ext_phi is None else self.ext_phi.clone(),
            ext_x=None if self.ext_x is None else self.ext_x.clone(),
        )
        return out.update_(values, covariates)

    def without(
        self, values: MatchedValues, covariates: Tensor | Sequence[float]
    ) -> MatchedTrend:
        """Return a new trend with one exposure's ``values`` at ``covariates`` removed (exact LOO)."""
        x = self._as_cov_vec(covariates)
        ok = values.valid.to(device=self.sum_phi.device)
        psi64 = torch.where(
            ok, _to(values.psi, self.sum_phi.device, torch.float64), 0.0
        )
        phi64 = torch.where(
            ok, _to(values.phi, self.sum_phi.device, torch.float64), 0.0
        )
        z2_64 = torch.where(
            ok,
            _to(values.snr, self.sum_phi.device, torch.float64).square(),
            0.0,
        )
        ext_psi = None
        ext_phi = None
        ext_x = None
        if self.ext_psi is not None and self.ext_phi is not None:
            ext_psi, ext_phi, ext_x = _remove_from_extremes(
                self.ext_psi, self.ext_phi, psi64, phi64, ok, ext_x=self.ext_x
            )
        return MatchedTrend(
            sum_phi=(self.sum_phi - phi64).clamp(min=0.0),
            sum_psi=self.sum_psi - psi64,
            sum_z2=(self.sum_z2 - z2_64).clamp(min=0.0),
            sum_phi_x=self.sum_phi_x - phi64[..., None] * x,
            sum_phi_xx=self.sum_phi_xx
            - phi64[..., None, None] * (x[..., :, None] * x[..., None, :]),
            sum_psi_x=self.sum_psi_x - psi64[..., None] * x,
            count=(self.count - ok.to(torch.int64)).clamp(min=0),
            ext_psi=ext_psi,
            ext_phi=ext_phi,
            ext_x=ext_x,
        )

    def predict(
        self,
        covariates: Tensor | Sequence[float],
        *,
        precision: Tensor | None = None,
        ridge: float | Sequence[float] = 0.002,
        min_count_for_slopes: int = 5,
        feature_scales: Tensor | Sequence[float] | None = None,
    ) -> TrendPrediction:
        """Predict flux, uncapped ``flux_error``, ``chi``, and ``chi_without_worst`` at ``covariates``.

        Uses a centered ridge solve on the non-intercept slopes ``beta`` so the intercept
        ``f_0`` is never shrunk and any constant covariate (e.g. single-band exposures with
        zero wavelength spread) automatically receives an exact zero slope.

        Pass ``precision`` (the target exposure's matched inverse variance ``phi``) to also
        compute predicted ``snr`` and dimensionless uncapped ``relative_variance`` and
        ``leverage_variance``.
        """
        dev = self.sum_phi.device
        d_cov = self.n_covariates
        xe = self._as_cov_vec(covariates)
        phi_e = (
            None
            if precision is None
            else _to(precision, dev, torch.float64).clamp(min=0.0)
        )

        if not bool((self.count > 0).any()):
            sh = self.sum_phi.shape
            zeros = torch.zeros(sh, dtype=torch.float64, device=dev)
            ones = torch.ones(sh, dtype=torch.float64, device=dev)
            infs = torch.full(sh, float("inf"), dtype=torch.float64, device=dev)
            return TrendPrediction(
                flux=zeros,
                flux_error=infs,
                intercept=zeros,
                slopes=torch.zeros((*sh, d_cov), dtype=torch.float64, device=dev),
                chi=ones,
                chi_without_worst=ones,
                mean_covariates=xe.expand((*sh, d_cov)).clone(),
                count=self.count,
                snr=None if phi_e is None else torch.zeros_like(phi_e),
                relative_variance=None
                if phi_e is None
                else torch.full_like(phi_e, float("inf")),
                leverage_variance=None if phi_e is None else torch.zeros_like(phi_e),
            )

        ridge_t = _as_tensor(ridge, torch.float64, dev)
        if ridge_t.ndim == 0:
            ridge_t = ridge_t.expand(d_cov)

        f0, x_bar, beta, mat_safe, has, has_slopes, _rss, _dof, chi = (
            _regression_solve_and_rss(
                self.sum_phi,
                self.sum_psi,
                self.sum_z2,
                self.sum_phi_x,
                self.sum_phi_xx,
                self.sum_psi_x,
                self.count,
                ridge_t=ridge_t,
                min_count_for_slopes=int(min_count_for_slopes),
                feature_scales=feature_scales,
                xe_fallback=xe,
            )
        )

        xe_b = xe.expand((*self.sum_phi.shape, d_cov))
        dx = xe_b - x_bar
        f_pred = f0 + (beta * dx).sum(dim=-1)

        # Leave-worst-1-out scatter chi_without_worst (exact algebraic downdate of max-z / min-z)
        if (
            self.ext_psi is not None
            and self.ext_phi is not None
            and self.ext_x is not None
        ):
            ext_psi = self.ext_psi
            ext_phi = self.ext_phi
            ext_x = self.ext_x
            min_cnt_trim = max(2 + d_cov, int(min_count_for_slopes) - 1)

            def _chi_without_slot(slot: int) -> Tensor:
                p_k = ext_psi[..., slot]
                q_k = ext_phi[..., slot]
                x_k = ext_x[..., slot, :]
                has_k = (q_k > _PHI_EPS) & (self.count >= 3)
                p_sub = torch.where(has_k, p_k, 0.0)
                q_sub = torch.where(has_k, q_k, 0.0)
                z2_sub = torch.where(has_k, p_k.square() / q_k.clamp(min=_PHI_EPS), 0.0)
                cnt_k = torch.where(has_k, (self.count - 1).clamp(min=0), self.count)
                _, _, _, _, _, _, _, _, chi_k = _regression_solve_and_rss(
                    (self.sum_phi - q_sub).clamp(min=0.0),
                    self.sum_psi - p_sub,
                    (self.sum_z2 - z2_sub).clamp(min=0.0),
                    self.sum_phi_x - q_sub[..., None] * x_k,
                    self.sum_phi_xx
                    - q_sub[..., None, None] * (x_k[..., :, None] * x_k[..., None, :]),
                    self.sum_psi_x - p_sub[..., None] * x_k,
                    cnt_k,
                    ridge_t=ridge_t,
                    min_count_for_slopes=min_cnt_trim,
                    feature_scales=feature_scales,
                    xe_fallback=xe,
                )
                return chi_k

            chi_best = torch.minimum(_chi_without_slot(0), _chi_without_slot(2))
            chi_without_worst = torch.where(
                self.count >= 3,
                torch.minimum(chi_best, chi),
                torch.ones_like(chi),
            )
        else:
            chi_without_worst = chi

        sphi = torch.where(has, self.sum_phi, torch.ones_like(self.sum_phi))
        inv_dx = _solve_sym_small(mat_safe, dx)
        lev_quad = (dx * inv_dx).sum(dim=-1).clamp(min=0.0)
        flux_var = (1.0 / sphi) + torch.where(
            has_slopes, lev_quad, torch.zeros_like(lev_quad)
        )
        flux_error = torch.where(
            has,
            torch.sqrt(flux_var.clamp(min=0.0)),
            torch.full_like(flux_var, float("inf")),
        )

        if phi_e is None:
            snr = None
            rel_var = None
            lev_var = None
        else:
            snr = f_pred * torch.sqrt(phi_e)
            rel_var = torch.where(
                has, phi_e / sphi, torch.full_like(phi_e, float("inf"))
            )
            lev_var = torch.where(has_slopes, phi_e * lev_quad, torch.zeros_like(phi_e))

        return TrendPrediction(
            flux=f_pred,
            flux_error=flux_error,
            intercept=f0,
            slopes=beta,
            chi=chi,
            chi_without_worst=chi_without_worst,
            mean_covariates=x_bar,
            count=self.count,
            snr=snr,
            relative_variance=rel_var,
            leverage_variance=lev_var,
        )


class MatchedExposure:
    """PSF-matched photometry evaluator on one exposure's native pixel grid.

    Supports both direct native-pixel stencil evaluation (zero upfront cost, best for
    small query counts) and precomputed oversampled matched-filter maps with quintic
    B-spline interpolation (best for dense or large query batches). Both paths share the
    same PSF model and agree to better than ``1e-4``.

    Args:
        data: ``(H, W)`` calibrated counts ``d``.
        variance: ``(H, W)`` background + readout noise variance ``v`` (never from ``d``).
        response: :class:`~torchsky.experimental.record.Response`,
            :class:`~torchsky.experimental.render.PSFModes`, or ``(K, K)`` PSF stamp.
        background: scalar or ``(H, W)`` sky level ``b`` subtracted from ``data``.
        mask: optional ``(H, W)`` Boolean, ``True`` for usable pixels.
        wcs: optional WCS (or header dict) for :meth:`at_sky`.
        oversample: map oversampling factor ``O``; ``None`` chooses it automatically from
            the Fourier energy of ``h_0^2``.
        svd_tol: relative singular-value cutoff for compressing multi-mode ``h_q h_r``
            products in map mode (default ``1e-6``).
    """

    def __init__(
        self,
        data: Tensor,
        variance: Tensor,
        response: Response | PSFModes | Tensor,
        *,
        background: Tensor | float = 0.0,
        mask: Tensor | None = None,
        wcs: Any = None,
        oversample: int | None = None,
        svd_tol: float = 1e-4,
    ) -> None:
        if data.ndim != 2 or not data.is_floating_point():
            raise ValueError("data must be a floating-point tensor of shape (H, W)")
        if variance.shape != data.shape or not variance.is_floating_point():
            raise ValueError(
                "variance must be a floating-point tensor matching data shape"
            )
        if mask is not None:
            if mask.shape != data.shape:
                raise ValueError("mask must match data shape")
            if mask.dtype != torch.bool:
                raise TypeError("mask must be Boolean, True for usable pixels")
        if (
            isinstance(background, Tensor)
            and background.ndim != 0
            and background.shape != data.shape
        ):
            raise ValueError("background must be scalar or match data shape")

        self.shape = (int(data.shape[0]), int(data.shape[1]))
        self.device = data.device
        self.dtype = data.dtype
        self.response = _as_response(response)
        self.wcs = _as_wcs(wcs) if wcs is not None else None
        self._svd_tol = float(svd_tol)

        keep = torch.isfinite(data) & torch.isfinite(variance) & (variance > 0)
        if isinstance(background, Tensor):
            keep = keep & torch.isfinite(background)
        if mask is not None:
            keep = keep & mask
        self._keep = keep
        safe_v = torch.where(keep, variance, torch.ones_like(variance))
        self._w = torch.where(keep, 1.0 / safe_v, torch.zeros_like(variance))
        self._r = torch.where(
            keep, (data - background) / safe_v, torch.zeros_like(data)
        )

        table, o_in, half_nat = _prepare_pixel_psf(self.response, self.device)
        # If response weights are constant (None or Tensor), fold them into a single PSF mode once.
        if self.response.weights is None or isinstance(self.response.weights, Tensor):
            if isinstance(self.response.weights, Tensor):
                c = _to(self.response.weights.detach(), self.device, torch.float64)
                table = torch.einsum("q,qyx->yx", c, table)[None]
            self._constant_psf = True
        else:
            self._constant_psf = False

        self._table = table  # (Q, M, M) float64
        self._knots_h = _knots(table)  # (Q, M, M) float64
        self._o_in = o_in
        self._half_nat = half_nat
        self.oversample = (
            int(oversample)
            if oversample is not None
            else _choose_oversample(table[0], o_in)
        )
        if self.oversample < 1:
            raise ValueError("oversample must be a positive integer")

        # Extra native pixels around [0, W-1] x [0, H-1] so the quintic spline's IIR
        # boundary filter (decay ~0.43 per cell) rings below 1e-5 even at x = 0 or W - 1.
        self._border_px = math.ceil(14 / self.oversample)
        self._map_knots: Tensor | None = None
        self._map_bounds: tuple[int, int, int, int] | None = None

    @classmethod
    def from_exposure(
        cls,
        exposure: Exposure,
        *,
        background: Tensor | float = 0.0,
        oversample: int | None = None,
        svd_tol: float = 1e-4,
    ) -> MatchedExposure:
        """Construct from a :class:`~torchsky.experimental.record.Exposure`."""
        response = exposure.response
        if isinstance(response.psf, GaussianBeam):
            table = response.psf.kernel(_degrees(exposure) / 4)[None]
            response = replace(response, psf=PSFModes(table, 4, pixel_integrated=True))
        return cls(
            data=exposure.data,
            variance=exposure.variance,
            response=response,
            background=background,
            mask=exposure.mask,
            wcs=exposure.wcs,
            oversample=oversample,
            svd_tol=svd_tol,
        )

    @property
    def has_maps(self) -> bool:
        """``True`` when the oversampled matched-filter spline maps are cached."""
        return self._map_knots is not None

    def release_maps(self) -> None:
        """Free cached matched-filter maps while keeping raw weighted images and PSF."""
        self._map_knots = None
        self._map_bounds = None

    def _coeffs(self, x: Tensor, y: Tensor) -> Tensor:
        if self._constant_psf:
            return torch.ones((*x.shape, 1), dtype=torch.float64, device=x.device)
        return self.response._coefficients(x.to(torch.float64), y.to(torch.float64))

    def _slice_padded(
        self,
        img: Tensor,
        y_lo: int,
        y_hi: int,
        x_lo: int,
        x_hi: int,
        hp: int,
        wp: int,
        dtype: torch.dtype,
    ) -> Tensor:
        """Extract ``img[y_lo:y_hi, x_lo:x_hi]`` with zero padding out-of-bounds into ``(hp, wp)``."""
        h, w = img.shape
        out = torch.zeros((hp, wp), dtype=dtype, device=img.device)
        sy0 = max(0, y_lo)
        sy1 = min(h, y_hi)
        sx0 = max(0, x_lo)
        sx1 = min(w, x_hi)
        if sy1 > sy0 and sx1 > sx0:
            dy0 = sy0 - y_lo
            dx0 = sx0 - x_lo
            out[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = img[
                sy0:sy1, sx0:sx1
            ].to(dtype)
        return out

    def prepare(
        self, *, bounds: tuple[int, int, int, int] | None = None
    ) -> MatchedExposure:
        """Precompute the oversampled ``(psi, phi)`` spline maps for fast repeated queries.

        Args:
            bounds: optional ``(y0, y1, x0, x1)`` native-pixel box to cover (exact to
                full-frame results inside that box, avoiding FFTs over unqueried detector
                regions). ``None`` prepares the full detector ``(0, H, 0, W)``.
        """
        h, w = self.shape
        if bounds is None:
            y0, y1, x0, x1 = 0, h, 0, w
        else:
            y0 = max(0, int(bounds[0]))
            y1 = min(h, int(bounds[1]))
            x0 = max(0, int(bounds[2]))
            x1 = min(w, int(bounds[3]))
            if y1 <= y0 or x1 <= x0:
                y0, y1, x0, x1 = 0, h, 0, w
        if self._map_knots is not None and self._map_bounds is not None:
            by0, by1, bx0, bx1 = self._map_bounds
            if by0 <= y0 and by1 >= y1 and bx0 <= x0 and bx1 >= x1:
                return self

        sub_h = y1 - y0
        sub_w = x1 - x0
        o = self.oversample
        half = self._half_nat
        bp = self._border_px
        pad = half + bp
        h_ext = sub_h + 2 * bp
        w_ext = sub_w + 2 * bp
        hp = _fast_len(sub_h + 2 * pad)
        wp = _fast_len(sub_w + 2 * pad)

        work_dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
        r_pad = self._slice_padded(
            self._r, y0 - pad, y1 + pad, x0 - pad, x1 + pad, hp, wp, work_dtype
        )
        w_pad = self._slice_padded(
            self._w, y0 - pad, y1 + pad, x0 - pad, x1 + pad, hp, wp, work_dtype
        )
        fr = torch.fft.rfft2(r_pad)
        fw = torch.fft.rfft2(w_pad)

        q_modes = self._table.shape[0]
        mid = self._table.shape[-1] // 2
        offs = torch.arange(-half, half + 1, dtype=torch.float64, device=self.device)
        oy, ox = torch.meshgrid(offs, offs, indexing="ij")
        kside = 2 * half + 1

        # For multi-mode spatially varying PSF, precompute SVD of symmetric h_q * h_r on the
        # oversampled table so we only convolve the active orthogonal basis kernels.
        if q_modes == 1:
            phi_basis_knots = _knots((self._table[0] * self._table[0])[None])
            phi_u = None
            pairs: list[tuple[int, int, float]] = [(0, 0, 1.0)]
        else:
            pairs = []
            prods = []
            for a in range(q_modes):
                for b in range(a, q_modes):
                    mult = 1.0 if a == b else 2.0
                    pairs.append((a, b, mult))
                    prods.append(self._table[a] * self._table[b])
            mat = torch.stack(prods, dim=0).reshape(len(pairs), -1)  # (P, M*M)
            u_mat, s_val, vh = torch.linalg.svd(mat, full_matrices=False)
            keep_m = max(1, int((s_val >= self._svd_tol * s_val[0]).sum().item()))
            basis = vh[:keep_m].reshape(
                keep_m, self._table.shape[1], self._table.shape[2]
            )
            phi_basis_knots = _knots(basis)
            # (P, keep_m): maps pair coefficients to basis kernel weights
            phi_u = (u_mat[:, :keep_m] * s_val[:keep_m][None, :]).to(work_dtype)

        psi_map = torch.zeros(
            (o * h_ext, o * w_ext), dtype=work_dtype, device=self.device
        )
        phi_map = torch.zeros(
            (o * h_ext, o * w_ext), dtype=work_dtype, device=self.device
        )

        # Global detector coordinates for evaluating spatially varying PSF mode weights
        ys_base = torch.arange(
            y0 - bp, y1 + bp, dtype=torch.float64, device=self.device
        )
        xs_base = torch.arange(
            x0 - bp, x1 + bp, dtype=torch.float64, device=self.device
        )

        def _corr_one(f_img: Tensor, kernel: Tensor) -> Tensor:
            buf = torch.zeros((hp, wp), dtype=work_dtype, device=self.device)
            buf[:kside, :kside] = kernel.to(work_dtype)
            buf = torch.roll(buf, shifts=(-half, -half), dims=(0, 1))
            out = torch.fft.irfft2(f_img * torch.fft.rfft2(buf).conj(), s=(hp, wp))
            return out[half : half + h_ext, half : half + w_ext]

        for sy in range(o):
            for sx in range(o):
                qx = mid + (ox - sx / o) * self._o_in
                qy = mid + (oy - sy / o) * self._o_in
                hq = _sample(self._knots_h, qx, qy)  # (Q, kside, kside)
                if self._constant_psf:
                    psi_phase = _corr_one(fr, hq[0])
                    bk = _sample(phi_basis_knots, qx, qy)[0]
                    phi_phase = _corr_one(fw, bk)
                else:
                    gy, gx = torch.meshgrid(
                        ys_base + sy / o, xs_base + sx / o, indexing="ij"
                    )
                    c = self._coeffs(gx, gy).to(work_dtype)  # (h_ext, w_ext, Q)
                    psi_phase = torch.zeros(
                        (h_ext, w_ext), dtype=work_dtype, device=self.device
                    )
                    for q in range(q_modes):
                        psi_phase = psi_phase + c[..., q] * _corr_one(fr, hq[q])
                    # Pair coefficients -> SVD basis weights
                    c_pairs = torch.stack(
                        [mult * c[..., a] * c[..., b] for a, b, mult in pairs], dim=-1
                    )
                    assert phi_u is not None
                    c_basis = torch.matmul(c_pairs, phi_u)  # (h_ext, w_ext, M)
                    bk_all = _sample(phi_basis_knots, qx, qy)  # (M, kside, kside)
                    phi_phase = torch.zeros(
                        (h_ext, w_ext), dtype=work_dtype, device=self.device
                    )
                    for m in range(bk_all.shape[0]):
                        phi_phase = phi_phase + c_basis[..., m] * _corr_one(
                            fw, bk_all[m]
                        )

                psi_map[sy::o, sx::o] = psi_phase
                phi_map[sy::o, sx::o] = phi_phase

        self._map_knots = _knots(torch.stack([psi_map, phi_map], dim=0))
        self._map_bounds = (y0, y1, x0, x1)
        return self

    def _eval_map(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        h, w = self.shape
        x_lo = max(0, int(math.floor(float(x.detach().min().item()))))
        x_hi = min(w, int(math.ceil(float(x.detach().max().item()))) + 1)
        y_lo = max(0, int(math.floor(float(y.detach().min().item()))))
        y_hi = min(h, int(math.ceil(float(y.detach().max().item()))) + 1)
        if (y_hi - y_lo) * (x_hi - x_lo) < 0.65 * h * w:
            self.prepare(bounds=(y_lo, y_hi, x_lo, x_hi))
        else:
            self.prepare()
        assert self._map_knots is not None and self._map_bounds is not None
        by0, _, bx0, _ = self._map_bounds
        gx = (x - float(bx0) + float(self._border_px)) * float(self.oversample)
        gy = (y - float(by0) + float(self._border_px)) * float(self.oversample)
        vals = _sample(self._map_knots, gx, gy)
        return vals[0].to(self.dtype), vals[1].to(self.dtype).clamp(min=0.0)

    def _eval_direct(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Direct native-pixel PSF sum at continuous positions ``(x, y)`` (1D tensors)."""
        n = x.numel()
        if n == 0:
            empty = torch.empty(0, dtype=self.dtype, device=self.device)
            return empty, empty

        h, w = self.shape
        half = self._half_nat
        d_side = 2 * half + 1
        o_in = self._o_in
        m_size = self._knots_h.shape[-1]
        mid = m_size // 2
        q_modes = self._knots_h.shape[0]
        offs = torch.arange(-half, half + 1, device=self.device)
        nodes = torch.arange(-2, 4, device=self.device)  # 6 quintic spline taps

        r_pad = F.pad(self._r, (half, half, half, half))
        w_pad = F.pad(self._w, (half, half, half, half))
        w_stride = w + 2 * half
        r_flat = r_pad.reshape(-1)
        w_flat = w_pad.reshape(-1)

        psi_chunks = []
        phi_chunks = []
        for i0 in range(0, n, _DIRECT_CHUNK):
            i1 = min(n, i0 + _DIRECT_CHUNK)
            xc = x[i0:i1]
            yc = y[i0:i1]
            m = i1 - i0

            ix = torch.floor(xc.detach()).long()
            iy = torch.floor(yc.detach()).long()
            fx = (xc - ix.to(xc.dtype)).to(torch.float64)
            fy = (yc - iy.to(yc.dtype)).to(torch.float64)

            # Separable quintic spline evaluation of knots_h at qx = mid + (offs - fx) * o_in
            # All D taps along an axis share the same fractional cell coordinate!
            qx = mid + (offs[None, :].to(torch.float64) - fx[:, None]) * o_in  # (m, D)
            qy = mid + (offs[None, :].to(torch.float64) - fy[:, None]) * o_in  # (m, D)
            qx0 = torch.floor(qx.detach()).long()
            qy0 = torch.floor(qy.detach()).long()
            wx = _spline1d_weights(qx - qx0.to(torch.float64))  # (m, D, 6)
            wy = _spline1d_weights(qy - qy0.to(torch.float64))  # (m, D, 6)
            cx = (qx0[:, :, None] + nodes[None, None, :]).clamp(
                0, m_size - 1
            )  # (m, D, 6)
            cy = (qy0[:, :, None] + nodes[None, None, :]).clamp(
                0, m_size - 1
            )  # (m, D, 6)

            # First interpolate along y: (Q, M, M) -> (m, Q, D, M)
            rows = torch.zeros(
                (m, q_modes, d_side, m_size), dtype=torch.float64, device=self.device
            )
            for k in range(6):
                # self._knots_h[:, cy[..., k], :] -> (Q, m, D, M) -> permute to (m, Q, D, M)
                gathered_y = self._knots_h[:, cy[..., k], :].permute(1, 0, 2, 3)
                rows = rows + gathered_y * wy[:, None, :, k : k + 1]

            # Then interpolate along x: (m, Q, D, M) -> (m, Q, D, D)
            hq = torch.zeros(
                (m, q_modes, d_side, d_side), dtype=torch.float64, device=self.device
            )
            cx_exp = cx[:, None, None, :, :].expand(m, q_modes, d_side, d_side, 6)
            for k in range(6):
                gathered_x = rows.gather(3, cx_exp[..., k])
                hq = hq + gathered_x * wx[:, None, None, :, k]

            if self._constant_psf:
                h_stamp = hq[:, 0]  # (m, D, D)
            else:
                c = self._coeffs(xc, yc)  # (m, Q)
                h_stamp = torch.einsum("nq,nqyx->nyx", c, hq)

            # Gather native pixels from zero-padded image (indices shifted by +half)
            py = iy[:, None] + offs[None, :] + half  # (m, D)
            px = ix[:, None] + offs[None, :] + half  # (m, D)
            in_y = (py >= 0) & (py < h + 2 * half)
            in_x = (px >= 0) & (px < w + 2 * half)
            in_p = in_y[:, :, None] & in_x[:, None, :]
            flat_idx = (
                py.clamp(0, h + 2 * half - 1)[:, :, None] * w_stride
                + px.clamp(0, w + 2 * half - 1)[:, None, :]
            )
            r_patch = torch.where(
                in_p,
                r_flat[flat_idx],
                torch.zeros(1, dtype=self.dtype, device=self.device),
            )
            w_patch = torch.where(
                in_p,
                w_flat[flat_idx],
                torch.zeros(1, dtype=self.dtype, device=self.device),
            )

            h_cast = h_stamp.to(self.dtype)
            psi_chunks.append((h_cast * r_patch).sum(dim=(-2, -1)))
            phi_chunks.append(
                (h_cast * h_cast * w_patch).sum(dim=(-2, -1)).clamp(min=0.0)
            )

        return torch.cat(psi_chunks, dim=0), torch.cat(phi_chunks, dim=0)

    def _eval_trailed(
        self,
        x: Tensor,
        y: Tensor,
        dx: Tensor,
        dy: Tensor,
        *,
        step_px: float = 1.5,
        order: int = 4,
        chunk_size: int = 128,
    ) -> MatchedValues:
        """Exact native-pixel PSF-matched sums ``(psi, phi)`` along linear trails."""
        dev = self.device
        out_dtype = self.dtype

        x_b, y_b, dx_b, dy_b = torch.broadcast_tensors(
            _to(x, dev, torch.float64),
            _to(y, dev, torch.float64),
            _to(dx, dev, torch.float64),
            _to(dy, dev, torch.float64),
        )
        out_shape = x_b.shape
        xf = x_b.reshape(-1)
        yf = y_b.reshape(-1)
        dxf = dx_b.reshape(-1)
        dyf = dy_b.reshape(-1)
        n = int(xf.numel())

        h, w = self.shape
        half = self._half_nat
        d_side = 2 * half + 1

        x_min = xf - 0.5 * dxf.abs()
        x_max = xf + 0.5 * dxf.abs()
        y_min = yf - 0.5 * dyf.abs()
        y_max = yf + 0.5 * dyf.abs()
        inside = (
            torch.isfinite(xf)
            & torch.isfinite(yf)
            & torch.isfinite(dxf)
            & torch.isfinite(dyf)
            & (x_max >= 0.0)
            & (x_min <= float(w - 1))
            & (y_max >= 0.0)
            & (y_min <= float(h - 1))
        )

        if n == 0 or not bool(inside.any()):
            zeros = torch.zeros(out_shape, dtype=out_dtype, device=dev)
            return MatchedValues(zeros, zeros, inside.reshape(out_shape))

        xi = xf[inside]
        yi = yf[inside]
        dxi = dxf[inside]
        dyi = dyf[inside]
        n_in = int(xi.numel())

        offs = torch.arange(-half, half + 1, device=dev)
        oy, ox = torch.meshgrid(offs, offs, indexing="ij")
        r_pad = F.pad(self._r.to(torch.float64), (half, half, half, half))
        w_pad = F.pad(self._w.to(torch.float64), (half, half, half, half))
        h_pad, w_pad_dim = r_pad.shape
        r_flat = r_pad.reshape(-1)
        w_flat = w_pad.reshape(-1)

        psi_chunks: list[Tensor] = []
        phi_chunks: list[Tensor] = []

        for i0 in range(0, n_in, max(1, int(chunk_size))):
            i1 = min(n_in, i0 + max(1, int(chunk_size)))
            xc = xi[i0:i1]
            yc = yi[i0:i1]
            dxc = dxi[i0:i1]
            dyc = dyi[i0:i1]
            m = i1 - i0

            lengths = torch.hypot(dxc.detach(), dyc.detach())
            max_len = float(lengths.max().item())
            u, qw = _trail_quadrature(
                max_len, step_px=step_px, order=order, device=dev, dtype=torch.float64
            )
            k_quad = int(u.numel())

            xk = xc[:, None] + u[None, :] * dxc[:, None]
            yk = yc[:, None] + u[None, :] * dyc[:, None]
            h_stamps, ixk, iyk = self._eval_psf_stamps(
                xk.reshape(-1), yk.reshape(-1), half=half
            )
            h_stamps = h_stamps.reshape(m, k_quad, d_side, d_side)
            ixk = ixk.reshape(m, k_quad)
            iyk = iyk.reshape(m, k_quad)

            wh = h_stamps * qw[None, :, None, None]

            bx0 = ixk.min(dim=1).values - half
            by0 = iyk.min(dim=1).values - half
            bx1 = ixk.max(dim=1).values + half
            by1 = iyk.max(dim=1).values + half
            box_w = int((bx1 - bx0 + 1).max().item())
            box_h = int((by1 - by0 + 1).max().item())

            local_x = (ixk - bx0[:, None])[:, :, None, None] + ox[None, None, :, :]
            local_y = (iyk - by0[:, None])[:, :, None, None] + oy[None, None, :, :]
            local_flat = (local_y * box_w + local_x).reshape(m, -1)

            canvas = torch.zeros((m, box_h * box_w), dtype=torch.float64, device=dev)
            canvas = canvas.scatter_add(1, local_flat, wh.reshape(m, -1)).reshape(
                m, box_h, box_w
            )

            gy = by0[:, None] + torch.arange(box_h, device=dev)[None, :] + half
            gx = bx0[:, None] + torch.arange(box_w, device=dev)[None, :] + half
            in_p = (
                (gy >= 0)[:, :, None]
                & (gy < h_pad)[:, :, None]
                & (gx >= 0)[:, None, :]
                & (gx < w_pad_dim)[:, None, :]
            )
            g_flat = (
                gy.clamp(0, h_pad - 1)[:, :, None] * w_pad_dim
                + gx.clamp(0, w_pad_dim - 1)[:, None, :]
            )
            r_box = torch.where(in_p, r_flat[g_flat], 0.0)
            w_box = torch.where(in_p, w_flat[g_flat], 0.0)

            psi_chunks.append((canvas * r_box).sum(dim=(-2, -1)))
            phi_chunks.append(
                (canvas * canvas * w_box).sum(dim=(-2, -1)).clamp(min=0.0)
            )

        psi = torch.zeros(n, dtype=torch.float64, device=dev)
        phi = torch.zeros(n, dtype=torch.float64, device=dev)
        psi[inside] = torch.cat(psi_chunks, dim=0)
        phi[inside] = torch.cat(phi_chunks, dim=0)
        return MatchedValues(
            psi=psi.to(out_dtype).reshape(out_shape),
            phi=phi.to(out_dtype).reshape(out_shape),
            inside=inside.reshape(out_shape),
        )

    def at(
        self,
        x: Tensor,
        y: Tensor,
        *,
        dx: Tensor | None = None,
        dy: Tensor | None = None,
        mode: Literal["auto", "map", "direct"] = "auto",
        step_px: float = 1.5,
        order: int = 4,
        chunk_size: int = 128,
    ) -> MatchedValues:
        """Evaluate matched values ``(psi, phi)`` at detector positions ``(x, y)`` or trails.

        Args:
            x: ``(*S,)`` column coordinates (0-indexed pixel centres).
            y: ``(*S,)`` row coordinates.
            dx: optional ``(*S,)`` full-exposure column displacement for trailed sources.
            dy: optional ``(*S,)`` full-exposure row displacement for trailed sources.
            mode: ``"auto"`` uses cached maps (or builds them if querying more than
                ``4096`` points) and direct evaluation for small query counts or trails;
                ``"map"`` forces map mode (points only); ``"direct"`` forces direct
                native-pixel evaluation.
            step_px: maximum Gauss-Legendre segment length (native pixels) when trailed.
            order: Gauss-Legendre quadrature order per segment when trailed.
            chunk_size: number of trails processed per chunk when trailed.
        """
        if dx is not None or dy is not None:
            if mode == "map":
                raise ValueError(
                    "mode='map' is not supported for trailed queries (dx/dy); "
                    "use mode='auto' or 'direct'"
                )
            if mode not in ("auto", "direct"):
                raise ValueError(
                    f"unknown mode {mode!r}; expected 'auto', 'map', or 'direct'"
                )
            dx_use = torch.zeros_like(x) if dx is None else dx
            dy_use = torch.zeros_like(y) if dy is None else dy
            return self._eval_trailed(
                x,
                y,
                dx_use,
                dy_use,
                step_px=step_px,
                order=order,
                chunk_size=chunk_size,
            )

        if x.shape != y.shape:
            raise ValueError("x and y must have the same shape")
        orig_shape = x.shape
        fx = _to(x.reshape(-1), self.device)
        fy = _to(y.reshape(-1), self.device)
        h, w = self.shape
        inside = (
            torch.isfinite(fx)
            & torch.isfinite(fy)
            & (fx >= 0.0)
            & (fx <= float(w - 1))
            & (fy >= 0.0)
            & (fy <= float(h - 1))
        )
        psi = torch.zeros(fx.shape, dtype=self.dtype, device=self.device)
        phi = torch.zeros(fx.shape, dtype=self.dtype, device=self.device)

        if bool(inside.any()):
            xi = fx[inside]
            yi = fy[inside]
            use_map = mode == "map" or (
                mode == "auto"
                and (self._map_knots is not None or xi.numel() > _DIRECT_THRESHOLD)
            )
            if mode not in ("auto", "map", "direct"):
                raise ValueError(
                    f"unknown mode {mode!r}; expected 'auto', 'map', or 'direct'"
                )
            p_i, q_i = self._eval_map(xi, yi) if use_map else self._eval_direct(xi, yi)
            psi = psi.clone()
            phi = phi.clone()
            psi[inside] = p_i
            phi[inside] = q_i

        return MatchedValues(
            psi=psi.view(orig_shape),
            phi=phi.view(orig_shape),
            inside=inside.view(orig_shape),
        )

    def _eval_psf_stamps(
        self, xc: Tensor, yc: Tensor, half: int | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate native-pixel PSF stamps ``(M, D, D)`` and integer anchors ``(ix, iy)``."""
        h_use = (
            self._half_nat if half is None else max(1, min(int(half), self._half_nat))
        )
        d_side = 2 * h_use + 1
        o_in = self._o_in
        m_size = self._knots_h.shape[-1]
        mid = m_size // 2
        q_modes = self._knots_h.shape[0]
        dev = self.device
        m = int(xc.numel())

        offs = torch.arange(-h_use, h_use + 1, device=dev)
        nodes = torch.arange(-2, 4, device=dev)

        ix = torch.floor(xc.detach()).long()
        iy = torch.floor(yc.detach()).long()
        fx = (xc - ix.to(xc.dtype)).to(torch.float64)
        fy = (yc - iy.to(yc.dtype)).to(torch.float64)

        qx = mid + (offs[None, :].to(torch.float64) - fx[:, None]) * o_in
        qy = mid + (offs[None, :].to(torch.float64) - fy[:, None]) * o_in
        qx0 = torch.floor(qx.detach()).long()
        qy0 = torch.floor(qy.detach()).long()
        wx = _spline1d_weights(qx - qx0.to(torch.float64))
        wy = _spline1d_weights(qy - qy0.to(torch.float64))
        cx = (qx0[:, :, None] + nodes[None, None, :]).clamp(0, m_size - 1)
        cy = (qy0[:, :, None] + nodes[None, None, :]).clamp(0, m_size - 1)

        rows = torch.zeros(
            (m, q_modes, d_side, m_size), dtype=torch.float64, device=dev
        )
        for k in range(6):
            gathered_y = self._knots_h[:, cy[..., k], :].permute(1, 0, 2, 3)
            rows = rows + gathered_y * wy[:, None, :, k : k + 1]

        hq = torch.zeros((m, q_modes, d_side, d_side), dtype=torch.float64, device=dev)
        cx_exp = cx[:, None, None, :, :].expand(m, q_modes, d_side, d_side, 6)
        for k in range(6):
            gathered_x = rows.gather(3, cx_exp[..., k])
            hq = hq + gathered_x * wx[:, None, None, :, k]

        if self._constant_psf:
            h_stamp = hq[:, 0]
        else:
            c = self._coeffs(xc, yc)
            h_stamp = torch.einsum("nq,nqyx->nyx", c, hq)
        return h_stamp, ix, iy

    def source_shape(
        self,
        x: Tensor,
        y: Tensor,
        *,
        dx: Tensor | None = None,
        dy: Tensor | None = None,
        flux: Tensor | None = None,
        static_stamp: Tensor | None = None,
        half_size: int | None = None,
        step_px: float = 1.5,
        order: int = 4,
        chunk_size: int = 128,
    ) -> SourceShape:
        """Evaluate native-pixel 2D shape diagnostics at point or trail positions ``(x, y)``.

        Reads a small native-pixel stamp around each point or trailed path ``(x, y, dx, dy)``,
        subtracts any optional LOO ``static_stamp`` plus the point/trailed PSF ``flux * h``,
        and returns exact ``reduced_chi2``, scale-invariant ``sharpness``, orthogonalized
        ``dipole_snr``, and mask-safe centroid offset ``(dx, dy, offset)``.
        """
        dev = self.device
        out_dtype = self.dtype
        x64 = _to(x, dev, torch.float64)
        y64 = _to(y, dev, torch.float64)
        dx64 = torch.zeros_like(x64) if dx is None else _to(dx, dev, torch.float64)
        dy64 = torch.zeros_like(y64) if dy is None else _to(dy, dev, torch.float64)
        if flux is not None:
            f64 = _to(flux, dev, torch.float64)
            x_b, y_b, dx_b, dy_b, f_b = torch.broadcast_tensors(
                x64, y64, dx64, dy64, f64
            )
            f_flat: Tensor | None = f_b.reshape(-1)
        else:
            x_b, y_b, dx_b, dy_b = torch.broadcast_tensors(x64, y64, dx64, dy64)
            f_flat = None

        out_shape = x_b.shape
        xf = x_b.reshape(-1)
        yf = y_b.reshape(-1)
        dxf = dx_b.reshape(-1)
        dyf = dy_b.reshape(-1)
        n = int(xf.numel())

        # Default stamp half-width: ~1.5 * FWHM (min 4 -> 9x9, capped at PSF support)
        if half_size is None:
            peak_nat = float(self._table[0].max().item()) / float(
                self._o_in * self._o_in
            )
            fwhm_est = (
                2.354820045 / math.sqrt(max(2.0 * math.pi * peak_nat, 1e-6))
                if peak_nat > 0.0
                else 3.5
            )
            h_use = min(self._half_nat, max(4, int(math.ceil(1.5 * fwhm_est))))
        else:
            if half_size < 1:
                raise ValueError("half_size must be a positive integer")
            h_use = min(int(half_size), self._half_nat)
        d_side = 2 * h_use + 1

        h, w = self.shape
        x_min = xf - 0.5 * dxf.abs()
        x_max = xf + 0.5 * dxf.abs()
        y_min = yf - 0.5 * dyf.abs()
        y_max = yf + 0.5 * dyf.abs()
        inside = (
            torch.isfinite(xf)
            & torch.isfinite(yf)
            & torch.isfinite(dxf)
            & torch.isfinite(dyf)
            & (x_max >= 0.0)
            & (x_min <= float(w - 1))
            & (y_max >= 0.0)
            & (y_min <= float(h - 1))
        )

        chi2_out = torch.zeros(n, dtype=torch.float64, device=dev)
        dof_out = torch.ones(n, dtype=torch.int64, device=dev)
        chi2_red_out = torch.zeros(n, dtype=torch.float64, device=dev)
        sharp_out = torch.ones(n, dtype=torch.float64, device=dev)
        dip_out = torch.zeros(n, dtype=torch.float64, device=dev)
        dxc_out = torch.zeros(n, dtype=torch.float64, device=dev)
        dyc_out = torch.zeros(n, dtype=torch.float64, device=dev)
        psi_out = torch.zeros(n, dtype=torch.float64, device=dev)
        phi_out = torch.zeros(n, dtype=torch.float64, device=dev)
        flux_out = torch.full((n,), float("nan"), dtype=torch.float64, device=dev)
        npix_out = torch.zeros(n, dtype=torch.int64, device=dev)

        if n == 0 or not bool(inside.any()):
            in_out = inside.reshape(out_shape)
            return SourceShape(
                chi2=chi2_out.to(out_dtype).reshape(out_shape),
                dof=dof_out.reshape(out_shape),
                reduced_chi2=chi2_red_out.to(out_dtype).reshape(out_shape),
                sharpness=sharp_out.to(out_dtype).reshape(out_shape),
                dipole_snr=dip_out.to(out_dtype).reshape(out_shape),
                dx=dxc_out.to(out_dtype).reshape(out_shape),
                dy=dyc_out.to(out_dtype).reshape(out_shape),
                offset=torch.zeros(out_shape, dtype=out_dtype, device=dev),
                values=MatchedValues(
                    psi=psi_out.to(out_dtype).reshape(out_shape),
                    phi=phi_out.to(out_dtype).reshape(out_shape),
                    inside=in_out,
                ),
                flux=flux_out.to(out_dtype).reshape(out_shape),
                n_pixels=npix_out.reshape(out_shape),
                inside=in_out,
            )

        static_flat: Tensor | None = None
        if static_stamp is not None:
            st = _to(static_stamp, dev, torch.float64)
            if st.ndim == 2:
                st = st.unsqueeze(0)
            static_flat = st.reshape(n, st.shape[-2], st.shape[-1])

        in_idx = torch.nonzero(inside, as_tuple=True)[0]
        n_in = int(in_idx.numel())
        offs = torch.arange(-h_use, h_use + 1, device=dev)
        oy, ox = torch.meshgrid(offs, offs, indexing="ij")

        # Raw sky-subtracted flux y_p = r_p / w_p where valid, and w_p = mask / variance
        y_img = torch.where(
            self._keep & (self._w > _PHI_EPS),
            self._r.to(torch.float64) / self._w.to(torch.float64).clamp(min=_PHI_EPS),
            0.0,
        )
        w_img = self._w.to(torch.float64)
        y_pad = F.pad(y_img, (h_use, h_use, h_use, h_use))
        w_pad = F.pad(w_img, (h_use, h_use, h_use, h_use))
        k_pad = F.pad(self._keep, (h_use, h_use, h_use, h_use))
        h_pad, w_pad_dim = y_pad.shape
        y_flat_img = y_pad.reshape(-1)
        w_flat_img = w_pad.reshape(-1)
        k_flat_img = k_pad.reshape(-1)

        k_fit = 0 if f_flat is not None else 1

        for i0 in range(0, n_in, max(1, int(chunk_size))):
            i1 = min(n_in, i0 + max(1, int(chunk_size)))
            sel = in_idx[i0:i1]
            xc = xf[sel]
            yc = yf[sel]
            dxc = dxf[sel]
            dyc = dyf[sel]
            m = i1 - i0

            lengths = torch.hypot(dxc.detach(), dyc.detach())
            max_len = float(lengths.max().item())
            u, qw = _trail_quadrature(
                max_len, step_px=step_px, order=order, device=dev, dtype=torch.float64
            )
            k_quad = int(u.numel())

            xk = xc[:, None] + u[None, :] * dxc[:, None]
            yk = yc[:, None] + u[None, :] * dyc[:, None]
            h_stamps, ixk, iyk = self._eval_psf_stamps(
                xk.reshape(-1), yk.reshape(-1), half=h_use
            )
            h_stamps = h_stamps.reshape(m, k_quad, d_side, d_side)
            ixk = ixk.reshape(m, k_quad)
            iyk = iyk.reshape(m, k_quad)
            wh = h_stamps * qw[None, :, None, None]

            bx0 = ixk.min(dim=1).values - h_use
            by0 = iyk.min(dim=1).values - h_use
            bx1 = ixk.max(dim=1).values + h_use
            by1 = iyk.max(dim=1).values + h_use
            box_w = int((bx1 - bx0 + 1).max().item())
            box_h = int((by1 - by0 + 1).max().item())

            local_x = (ixk - bx0[:, None])[:, :, None, None] + ox[None, None, :, :]
            local_y = (iyk - by0[:, None])[:, :, None, None] + oy[None, None, :, :]
            local_flat = (local_y * box_w + local_x).reshape(m, -1)

            canvas = torch.zeros((m, box_h * box_w), dtype=torch.float64, device=dev)
            canvas = canvas.scatter_add(1, local_flat, wh.reshape(m, -1)).reshape(
                m, box_h, box_w
            )

            gy_nat = by0[:, None] + torch.arange(box_h, device=dev)[None, :]
            gx_nat = bx0[:, None] + torch.arange(box_w, device=dev)[None, :]
            gy_p = gy_nat + h_use
            gx_p = gx_nat + h_use
            in_p = (
                (gy_p >= 0)[:, :, None]
                & (gy_p < h_pad)[:, :, None]
                & (gx_p >= 0)[:, None, :]
                & (gx_p < w_pad_dim)[:, None, :]
            )
            g_flat = (
                gy_p.clamp(0, h_pad - 1)[:, :, None] * w_pad_dim
                + gx_p.clamp(0, w_pad_dim - 1)[:, None, :]
            )
            y_box = torch.where(in_p, y_flat_img[g_flat], 0.0)
            w_box = torch.where(in_p, w_flat_img[g_flat], 0.0)
            ok_box = in_p & k_flat_img[g_flat] & (w_box > _PHI_EPS)

            if static_flat is not None:
                st_c = static_flat[sel]
                if st_c.shape[-2:] != (box_h, box_w):
                    raise ValueError(
                        f"static_stamp spatial shape {tuple(st_c.shape[-2:])} does not match "
                        f"native stamp shape ({box_h}, {box_w})"
                    )
                y_box = y_box - st_c

            wy_box = w_box * y_box
            psi_c = (canvas * wy_box).sum(dim=(-2, -1))
            phi_c = (canvas * canvas * w_box).sum(dim=(-2, -1)).clamp(min=0.0)
            has_phi = phi_c > _PHI_EPS
            safe_phi = torch.where(has_phi, phi_c, torch.ones_like(phi_c))
            f_c = (
                f_flat[sel]
                if f_flat is not None
                else torch.where(has_phi, psi_c / safe_phi, torch.zeros_like(psi_c))
            )

            res = y_box - f_c[:, None, None] * canvas
            chi2_c = (w_box * res * res).sum(dim=(-2, -1)).clamp(min=0.0)
            npix_c = ok_box.sum(dim=(-2, -1)).to(torch.int64)
            dof_c = (npix_c - k_fit).clamp(min=1)
            chi2_red_c = chi2_c / dof_c.to(torch.float64)

            # Scale-invariant sharpness: (sum h^2 w y / sum h w y) / (sum h^3 w / sum h^2 w)
            c_num = (canvas * canvas * wy_box).sum(dim=(-2, -1))
            c_psf = (canvas * canvas * canvas * w_box).sum(dim=(-2, -1)) / safe_phi
            valid_sh = has_phi & (psi_c > _PHI_EPS) & (c_psf > _PHI_EPS)
            sharp_c = torch.where(
                valid_sh,
                (c_num / psi_c.clamp(min=_PHI_EPS)) / c_psf.clamp(min=_PHI_EPS),
                torch.ones_like(psi_c),
            )

            # Orthogonalized dipole S/N and mask-safe centroid offset
            rel_x = gx_nat.to(torch.float64)[:, None, :] - xc[:, None, None]
            rel_y = gy_nat.to(torch.float64)[:, :, None] - yc[:, None, None]
            h2w = canvas * canvas * w_box
            x_bar_h = (rel_x * h2w).sum(dim=(-2, -1)) / safe_phi
            y_bar_h = (rel_y * h2w).sum(dim=(-2, -1)) / safe_phi

            ux = (rel_x - x_bar_h[:, None, None]) * canvas
            uy = (rel_y - y_bar_h[:, None, None]) * canvas
            gx_dip = (w_box * ux * res).sum(dim=(-2, -1))
            gy_dip = (w_box * uy * res).sum(dim=(-2, -1))
            jxx = (w_box * ux * ux).sum(dim=(-2, -1))
            jyy = (w_box * uy * uy).sum(dim=(-2, -1))
            jxy = (w_box * ux * uy).sum(dim=(-2, -1))
            det = jxx * jyy - jxy * jxy
            ok_dip = det > _PHI_EPS
            safe_det = torch.where(ok_dip, det, torch.ones_like(det))
            dip_chi2 = torch.where(
                ok_dip,
                (
                    jyy * gx_dip * gx_dip
                    + jxx * gy_dip * gy_dip
                    - 2.0 * jxy * gx_dip * gy_dip
                )
                / safe_det,
                0.0,
            ).clamp(min=0.0)
            dip_c = torch.sqrt(dip_chi2)

            ok_cen = has_phi & (psi_c.abs() > _PHI_EPS)
            safe_psi = torch.where(ok_cen, psi_c, torch.ones_like(psi_c))
            dxc_c = torch.where(
                ok_cen,
                2.0
                * ((rel_x * canvas * wy_box).sum(dim=(-2, -1)) / safe_psi - x_bar_h),
                0.0,
            )
            dyc_c = torch.where(
                ok_cen,
                2.0
                * ((rel_y * canvas * wy_box).sum(dim=(-2, -1)) / safe_psi - y_bar_h),
                0.0,
            )

            chi2_out[sel] = chi2_c
            dof_out[sel] = dof_c
            chi2_red_out[sel] = chi2_red_c
            sharp_out[sel] = sharp_c
            dip_out[sel] = dip_c
            dxc_out[sel] = dxc_c
            dyc_out[sel] = dyc_c
            psi_out[sel] = psi_c
            phi_out[sel] = phi_c
            flux_out[sel] = torch.where(
                has_phi, f_c, torch.full_like(f_c, float("nan"))
            )
            npix_out[sel] = npix_c

        offset_out = torch.hypot(dxc_out, dyc_out)
        in_out = inside.reshape(out_shape)
        return SourceShape(
            chi2=chi2_out.to(out_dtype).reshape(out_shape),
            dof=dof_out.reshape(out_shape),
            reduced_chi2=chi2_red_out.to(out_dtype).reshape(out_shape),
            sharpness=sharp_out.to(out_dtype).reshape(out_shape),
            dipole_snr=dip_out.to(out_dtype).reshape(out_shape),
            dx=dxc_out.to(out_dtype).reshape(out_shape),
            dy=dyc_out.to(out_dtype).reshape(out_shape),
            offset=offset_out.to(out_dtype).reshape(out_shape),
            values=MatchedValues(
                psi=psi_out.to(out_dtype).reshape(out_shape),
                phi=phi_out.to(out_dtype).reshape(out_shape),
                inside=in_out,
            ),
            flux=flux_out.to(out_dtype).reshape(out_shape),
            n_pixels=npix_out.reshape(out_shape),
            inside=in_out,
        )

    def at_sky(
        self,
        ra_deg: Tensor,
        dec_deg: Tensor,
        *,
        mode: Literal["auto", "map", "direct"] = "auto",
    ) -> MatchedValues:
        """Evaluate matched values at sky coordinates ``(ra_deg, dec_deg)`` in native pixels."""
        if self.wcs is None:
            raise ValueError("at_sky requires wcs on MatchedExposure")
        if ra_deg.shape != dec_deg.shape:
            raise ValueError("ra_deg and dec_deg must have the same shape")
        ra64 = _to(ra_deg, self.device, torch.float64)
        dec64 = _to(dec_deg, self.device, torch.float64)
        x, y = self.wcs.world_to_pixel(ra64, dec64)
        return self.at(x, y, mode=mode)


def source_shape(
    exposure: MatchedExposure | Exposure,
    x: Tensor,
    y: Tensor,
    *,
    dx: Tensor | None = None,
    dy: Tensor | None = None,
    flux: Tensor | None = None,
    static_stamp: Tensor | None = None,
    background: Tensor | float = 0.0,
    half_size: int | None = None,
    step_px: float = 1.5,
    order: int = 4,
    chunk_size: int = 128,
) -> SourceShape:
    """Evaluate native-pixel 2D shape diagnostics on a :class:`MatchedExposure` or :class:`Exposure`."""
    me = (
        exposure
        if isinstance(exposure, MatchedExposure)
        else MatchedExposure.from_exposure(exposure, background=background)
    )
    return me.source_shape(
        x,
        y,
        dx=dx,
        dy=dy,
        flux=flux,
        static_stamp=static_stamp,
        half_size=half_size,
        step_px=step_px,
        order=order,
        chunk_size=chunk_size,
    )


def matched_values(
    data: Tensor,
    variance: Tensor,
    response: Response | PSFModes | Tensor,
    x: Tensor,
    y: Tensor,
    *,
    dx: Tensor | None = None,
    dy: Tensor | None = None,
    background: Tensor | float = 0.0,
    mask: Tensor | None = None,
    mode: Literal["auto", "map", "direct"] = "auto",
    oversample: int | None = None,
    step_px: float = 1.5,
    order: int = 4,
    chunk_size: int = 128,
) -> MatchedValues:
    """One-shot PSF-matched sums ``(psi, phi)`` at detector positions ``(x, y)`` or trails."""
    me = MatchedExposure(
        data=data,
        variance=variance,
        response=response,
        background=background,
        mask=mask,
        oversample=oversample,
    )
    return me.at(
        x,
        y,
        dx=dx,
        dy=dy,
        mode=mode,
        step_px=step_px,
        order=order,
        chunk_size=chunk_size,
    )


def _as_matched(exp: MatchedExposure | Exposure) -> MatchedExposure:
    if isinstance(exp, MatchedExposure):
        return exp
    if isinstance(exp, Exposure):
        return MatchedExposure.from_exposure(exp)
    raise TypeError(
        "exposures must contain MatchedExposure or record.Exposure instances"
    )


def _excluded_set(exclude: int | Iterable[int] | Tensor | None, n: int) -> set[int]:
    if exclude is None:
        return set()
    if isinstance(exclude, int):
        idx = exclude if exclude >= 0 else n + exclude
        return {idx}
    if isinstance(exclude, Tensor):
        if exclude.dtype == torch.bool:
            return set(torch.nonzero(exclude).reshape(-1).tolist())
        return {
            int(i) if int(i) >= 0 else n + int(i) for i in exclude.reshape(-1).tolist()
        }
    return {int(i) if int(i) >= 0 else n + int(i) for i in exclude}


def read_exposures(
    exposures: Sequence[MatchedExposure | Exposure],
    ra_deg: Tensor,
    dec_deg: Tensor,
    *,
    exclude: int | Iterable[int] | Tensor | None = None,
    batch_size: int = 65536,
    mode: Literal["auto", "map", "direct"] = "auto",
    keep_maps: bool = False,
) -> MatchedValues:
    """Read matched values at sky places ``(ra_deg, dec_deg)`` in every kept exposure.

    Each exposure is evaluated on its own native pixels via its WCS; exposures that do
    not cover any queried sky place contribute zeros with ``inside=False`` without
    building matched-filter maps.

    Args:
        exposures: sequence of :class:`MatchedExposure` or
            :class:`~torchsky.experimental.record.Exposure`.
        ra_deg: ``(*S,)`` right ascension in degrees.
        dec_deg: ``(*S,)`` declination in degrees.
        exclude: exposure index, indices, or Boolean mask of exposures to leave out.
        batch_size: maximum number of sky positions projected and evaluated per batch.
        mode: evaluation engine forwarded to :meth:`MatchedExposure.at_sky`.
        keep_maps: if ``False``, release each exposure's cached maps after reading it.

    Returns:
        :class:`MatchedValues` with leading axis of length ``len(kept)``.
    """
    if ra_deg.shape != dec_deg.shape:
        raise ValueError("ra_deg and dec_deg must have the same shape")
    orig_shape = ra_deg.shape
    flat_ra = ra_deg.reshape(-1)
    flat_dec = dec_deg.reshape(-1)
    n_pts = flat_ra.numel()
    skip = _excluded_set(exclude, len(exposures))

    psis, phis, insides = [], [], []
    for idx, raw_exp in enumerate(exposures):
        if idx in skip:
            continue
        exp = _as_matched(raw_exp)
        had_maps = exp.has_maps
        if n_pts <= batch_size:
            mv = exp.at_sky(flat_ra, flat_dec, mode=mode)
            psis.append(mv.psi.view(orig_shape))
            phis.append(mv.phi.view(orig_shape))
            insides.append(mv.inside.view(orig_shape))
        else:
            p_b, q_b, in_b = [], [], []
            for i0 in range(0, n_pts, batch_size):
                i1 = min(n_pts, i0 + batch_size)
                mv = exp.at_sky(flat_ra[i0:i1], flat_dec[i0:i1], mode=mode)
                p_b.append(mv.psi)
                q_b.append(mv.phi)
                in_b.append(mv.inside)
            psis.append(torch.cat(p_b, 0).view(orig_shape))
            phis.append(torch.cat(q_b, 0).view(orig_shape))
            insides.append(torch.cat(in_b, 0).view(orig_shape))
        if not keep_maps and not had_maps:
            exp.release_maps()

    if not psis:
        empty_f = torch.empty(
            (0, *orig_shape), dtype=ra_deg.dtype, device=ra_deg.device
        )
        empty_b = torch.empty((0, *orig_shape), dtype=torch.bool, device=ra_deg.device)
        return MatchedValues(empty_f, empty_f, empty_b)
    return MatchedValues(
        psi=torch.stack(psis, dim=0),
        phi=torch.stack(phis, dim=0),
        inside=torch.stack(insides, dim=0),
    )


def _summarize_impl(
    exposures: Sequence[MatchedExposure | Exposure],
    coord0: Tensor,
    coord1: Tensor,
    *,
    is_sky: bool,
    groups: Sequence[int] | Tensor | None = None,
    n_groups: int | None = None,
    exclude: int | Iterable[int] | Tensor | None = None,
    batch_size: int = 65536,
    mode: Literal["auto", "map", "direct"] = "auto",
    keep_maps: bool = False,
) -> MatchedSummary:
    if coord0.shape != coord1.shape:
        raise ValueError("coordinate tensors must have the same shape")
    orig_shape = coord0.shape
    c0 = coord0.reshape(-1)
    c1 = coord1.reshape(-1)
    n_pts = c0.numel()
    n_exp = len(exposures)

    if groups is None:
        g_list = [0] * n_exp
        g_count = 1 if n_groups is None else int(n_groups)
    else:
        g_list = (
            groups.reshape(-1).tolist() if isinstance(groups, Tensor) else list(groups)
        )
        if len(g_list) != n_exp:
            raise ValueError("groups must have the same length as exposures")
        g_count = (
            (max(g_list) + 1 if g_list else 1) if n_groups is None else int(n_groups)
        )
        if any(g < 0 or g >= g_count for g in g_list):
            raise ValueError(f"group indices must lie in [0, {g_count - 1}]")

    if n_exp > 0:
        first = exposures[0]
        dev = first.device if isinstance(first, MatchedExposure) else first.data.device
    else:
        dev = coord0.device
    sum_psi = torch.zeros((g_count, n_pts), dtype=torch.float64, device=dev)
    sum_phi = torch.zeros((g_count, n_pts), dtype=torch.float64, device=dev)
    sum_z2 = torch.zeros((g_count, n_pts), dtype=torch.float64, device=dev)
    count = torch.zeros((g_count, n_pts), dtype=torch.int64, device=dev)
    ext_psi = torch.zeros((g_count, n_pts, 4), dtype=torch.float64, device=dev)
    ext_phi = torch.zeros((g_count, n_pts, 4), dtype=torch.float64, device=dev)

    skip = _excluded_set(exclude, n_exp)
    for idx, raw_exp in enumerate(exposures):
        if idx in skip:
            continue
        exp = _as_matched(raw_exp)
        had_maps = exp.has_maps
        g = int(g_list[idx])
        for i0 in range(0, n_pts, batch_size):
            i1 = min(n_pts, i0 + batch_size)
            mv = (
                exp.at_sky(c0[i0:i1], c1[i0:i1], mode=mode)
                if is_sky
                else exp.at(c0[i0:i1], c1[i0:i1], mode=mode)
            )
            ok = mv.valid
            if bool(ok.any()):
                sl = slice(i0, i1)
                p64 = torch.where(ok, mv.psi.to(torch.float64), 0.0)
                q64 = torch.where(ok, mv.phi.to(torch.float64), 0.0)
                sum_psi[g, sl] += p64
                sum_phi[g, sl] += q64
                sum_z2[g, sl] += torch.where(ok, mv.snr.to(torch.float64).square(), 0.0)
                count[g, sl] += ok.to(torch.int64)
                _update_extremes_(ext_psi[g, sl], ext_phi[g, sl], p64, q64, ok)
        if not keep_maps and not had_maps:
            exp.release_maps()

    return MatchedSummary(
        sum_psi=sum_psi.view((g_count, *orig_shape)),
        sum_phi=sum_phi.view((g_count, *orig_shape)),
        sum_z2=sum_z2.view((g_count, *orig_shape)),
        count=count.view((g_count, *orig_shape)),
        ext_psi=ext_psi.view((g_count, *orig_shape, 4)),
        ext_phi=ext_phi.view((g_count, *orig_shape, 4)),
    )


def summarize_exposures(
    exposures: Sequence[MatchedExposure | Exposure],
    ra_deg: Tensor,
    dec_deg: Tensor,
    *,
    groups: Sequence[int] | Tensor | None = None,
    n_groups: int | None = None,
    exclude: int | Iterable[int] | Tensor | None = None,
    batch_size: int = 65536,
    mode: Literal["auto", "map", "direct"] = "auto",
    keep_maps: bool = False,
) -> MatchedSummary:
    """Stream exposures and accumulate ``(sum_psi, sum_phi, sum_z2, count)`` at sky places.

    Uses constant memory in the number of exposures by releasing maps after each exposure
    (unless ``keep_maps=True``) and accumulates in float64 so :meth:`MatchedSummary.without`
    supports exact leave-one-out summaries without catastrophic cancellation.
    """
    return _summarize_impl(
        exposures,
        ra_deg,
        dec_deg,
        is_sky=True,
        groups=groups,
        n_groups=n_groups,
        exclude=exclude,
        batch_size=batch_size,
        mode=mode,
        keep_maps=keep_maps,
    )


def summarize_pixels(
    exposures: Sequence[MatchedExposure | Exposure],
    x: Tensor,
    y: Tensor,
    *,
    groups: Sequence[int] | Tensor | None = None,
    n_groups: int | None = None,
    exclude: int | Iterable[int] | Tensor | None = None,
    batch_size: int = 65536,
    mode: Literal["auto", "map", "direct"] = "auto",
    keep_maps: bool = False,
) -> MatchedSummary:
    """Stream exposures and accumulate ``(sum_psi, sum_phi, sum_z2, count)`` at detector pixels."""
    return _summarize_impl(
        exposures,
        x,
        y,
        is_sky=False,
        groups=groups,
        n_groups=n_groups,
        exclude=exclude,
        batch_size=batch_size,
        mode=mode,
        keep_maps=keep_maps,
    )
