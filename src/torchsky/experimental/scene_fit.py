"""Fit one sky to many exposures: shared atoms, per-exposure geometry, PSF and noise.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** The sky is one population of :class:`SkyAtoms`: exact points and
elliptical Gaussians at every scale, each with a position and covariance in a
tangent plane (arcseconds), a proper motion and one non-negative flux per band.
An :class:`Exposure` sees that sky through its own :class:`Projection` (sky
offsets to detector pixels, differentiable), its own
:class:`~torchsky.experimental.render.Renderer` (the PSF, with shape modes) and
its own :class:`NoiseModel`. Its model image is

.. math::

    \\mu_e(p) = \\sum_n f_{n b_e} \\, s_{ne} \\sum_q c_{eq}(x_{ne})
        \\, (K_{eq} * \\mathcal{N}(x_{ne}, J_{ne} C_n J_{ne}^T))(p) + \\beta_e,

where ``x_ne`` is the atom's position at the exposure's epoch mapped to pixels,
``J_ne`` the local Jacobian of that map, ``s_ne`` is one (or ``|det J_ne|`` for
surface-brightness data), ``c_eq`` the PSF mode coefficients and ``beta_e`` a
constant pedestal, free or fixed. Exposures that share a renderer share its
PSF kernel.

**Fit.** The negative log-likelihood is Gaussian with the variance law of
:class:`NoiseModel` evaluated at the model and then frozen (expected Fisher
weights), optionally with a one-sided outlier tail for cosmic rays. The pieces
compose:

* :func:`fit_fluxes`: the convex fit of all fluxes, ``f >= 0`` and no other
  penalty, with every free pedestal profiled exactly, by projected
  Barzilai-Borwein steps preconditioned by the exact Fisher diagonal.
* :func:`flux_fisher`: the exact sparse Fisher matrix of the fluxes of one
  band, by graph-coloured probing of the renderer (no per-atom image).
* :func:`refine_geometry`: positions, proper motions and Gaussian shapes by
  L-BFGS through the renderer's closed-form gradients.
* :func:`fit_kernel`: the PSF kernel of each renderer by exact line search on
  the quadratic likelihood, projected back to the renderer's gauge.
* :func:`detect`: catalogue-free births at the peaks of the profile
  likelihood ratio of one new atom, over a ladder of trial widths.
* :func:`collapse`: an extended atom becomes an exact point when its shape is
  worth less than the threshold (as a point, its fluxes refitted).
* :func:`prune`: removal of atoms whose leave-one-out likelihood gain, with
  their overlapping neighbours refitted, is below the threshold.
* :func:`fit_scene`: the rounds of births, fits, slides and removals until
  no atom is born or removed at converged fluxes.

Thresholds are likelihood ratios (``k_sigma ** 2``), the same for a birth and
a survival; nothing else is tuned to the data.

**Promotion needs**: the One Sky v7 Test 2 results
(``experiments/onesky_v7/test2_solver``) reproduced with this module on the
simulated and real exposures, a null-field calibration of the detection
threshold, and measured cost against the number of atoms and exposures.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import Tensor

from ..device import _scatter_reduce_int, _to
from ..wcs.core import _sky_wcs
from .render import Renderer, TiledRenderer

__all__ = [
    "AffineProjection",
    "Exposure",
    "FluxFit",
    "NoiseModel",
    "Projection",
    "SceneFit",
    "SceneFitConfig",
    "SkyAtoms",
    "WCSProjection",
    "collapse",
    "detect",
    "fit_fluxes",
    "fit_kernel",
    "fit_scene",
    "flux_fisher",
    "noise_weights",
    "predict",
    "prune",
    "refine_geometry",
]

_ARCSEC = math.pi / (180.0 * 3600.0)


def _like(tensor: Tensor, ref: Tensor) -> Tensor:
    """``tensor`` on ``ref``'s device and in its dtype (safe for MPS sources)."""
    return _to(tensor, ref.device, ref.dtype)


# ------------------------------------------------------------------ geometry
@runtime_checkable
class Projection(Protocol):
    """Map tangent-plane sky offsets [arcsec] to detector pixels and back.

    ``to_pixel`` must be differentiable in its input (and in any parameters it is
    fitted with). Pixel centres are 0-indexed ``(x, y)``, as in
    :mod:`torchsky.experimental.render`.
    """

    def to_pixel(self, offsets: Tensor) -> Tensor:
        """``(N, 2)`` sky offsets [arcsec] to ``(N, 2)`` pixel positions ``(x, y)``."""
        ...

    def to_sky(self, pixels: Tensor) -> Tensor:
        """``(N, 2)`` pixel positions ``(x, y)`` to ``(N, 2)`` sky offsets [arcsec]."""
        ...


@dataclass
class AffineProjection:
    """An affine map ``p = M r + p0``: ``matrix`` in pixels per arcsec, ``origin`` the pixel
    of the tangent point. Exact for a small field of a distortion-free detector."""

    matrix: Tensor
    origin: Tensor

    def __post_init__(self) -> None:
        self.matrix = torch.as_tensor(self.matrix)
        self.origin = torch.as_tensor(self.origin, dtype=self.matrix.dtype)
        if tuple(self.matrix.shape) != (2, 2) or tuple(self.origin.shape) != (2,):
            raise ValueError("matrix must be (2, 2) and origin (2,)")
        if not bool(
            torch.isfinite(self.matrix).all() & torch.isfinite(self.origin).all()
        ):
            raise ValueError("matrix and origin must be finite")
        if abs(float(torch.linalg.det(self.matrix.detach()))) == 0.0:
            raise ValueError("matrix must be invertible")

    @classmethod
    def from_scale(
        cls,
        pixel_scale: float,
        origin: Sequence[float],
        *,
        rotation: float = 0.0,
        dtype: torch.dtype = torch.float64,
    ) -> AffineProjection:
        """``pixel_scale`` arcsec per pixel, ``rotation`` [rad] of the detector axes from the
        tangent-plane axes, ``origin`` the pixel ``(x, y)`` of the tangent point."""
        if not (math.isfinite(pixel_scale) and pixel_scale > 0.0):
            raise ValueError("pixel_scale must be positive and finite")
        c, s = math.cos(rotation), math.sin(rotation)
        m = torch.tensor([[c, -s], [s, c]], dtype=dtype) / pixel_scale
        return cls(m, torch.tensor([float(v) for v in origin], dtype=dtype))

    def to_pixel(self, offsets: Tensor) -> Tensor:
        m = _like(self.matrix, offsets)
        return offsets @ m.T + _like(self.origin, offsets)

    def to_sky(self, pixels: Tensor) -> Tensor:
        m = _like(self.matrix, pixels)
        return torch.linalg.solve(m, (pixels - _like(self.origin, pixels)).T).T


@dataclass
class WCSProjection:
    """Sky offsets in the gnomonic tangent plane at ``center`` (RA, Dec in degrees; ``xi``
    toward east, ``eta`` toward north) through a :class:`torchsky.wcs.WCS` of the detector.

    Differentiable through the WCS (TAN, SIP, TPV, ... as the WCS supports them).
    """

    wcs: Any
    center: tuple[float, float]

    def _frame(self, like: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        a0 = math.radians(float(self.center[0]))
        d0 = math.radians(float(self.center[1]))
        r = torch.tensor(
            [math.cos(d0) * math.cos(a0), math.cos(d0) * math.sin(a0), math.sin(d0)],
            dtype=torch.float64,
        ).to(like)
        e = torch.tensor([-math.sin(a0), math.cos(a0), 0.0], dtype=torch.float64).to(
            like
        )
        n = torch.tensor(
            [-math.sin(d0) * math.cos(a0), -math.sin(d0) * math.sin(a0), math.cos(d0)],
            dtype=torch.float64,
        ).to(like)
        return r, e, n

    def to_pixel(self, offsets: Tensor) -> Tensor:
        r, e, n = self._frame(offsets)
        v = r + (offsets[:, :1] * _ARCSEC) * e + (offsets[:, 1:] * _ARCSEC) * n
        v = v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        ra = torch.remainder(torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])), 360.0)
        dec = torch.rad2deg(torch.asin(v[:, 2].clamp(-1.0, 1.0)))
        world = torch.stack([ra, dec], dim=-1)
        pix = _sky_wcs(self.wcs).world_to_pixel_differentiable(world)
        return _like(pix, offsets)

    def to_sky(self, pixels: Tensor) -> Tensor:
        wcs = _sky_wcs(self.wcs)
        world = _like(wcs.pixel_to_world_differentiable(pixels), pixels)
        ra, dec = torch.deg2rad(world[:, 0]), torch.deg2rad(world[:, 1])
        v = torch.stack(
            [
                torch.cos(dec) * torch.cos(ra),
                torch.cos(dec) * torch.sin(ra),
                torch.sin(dec),
            ],
            dim=-1,
        )
        r, e, n = self._frame(pixels)
        w = v @ r
        return torch.stack([(v @ e) / w, (v @ n) / w], dim=-1) / _ARCSEC


def _project(projection: Any, offsets: Tensor) -> tuple[Tensor, Tensor]:
    """Pixel positions ``(N, 2)`` and Jacobians ``d pixel / d offset`` ``(N, 2, 2)``."""
    if isinstance(projection, AffineProjection):
        pix = projection.to_pixel(offsets)
        jac = _like(projection.matrix, offsets).expand(offsets.shape[0], 2, 2)
        return pix, jac
    graph = offsets.requires_grad
    with torch.enable_grad():
        x = offsets if graph else offsets.detach().requires_grad_(True)
        pix = projection.to_pixel(x)
        rows = [
            torch.autograd.grad(
                pix[:, i].sum(), x, create_graph=graph, retain_graph=True
            )[0]
            for i in range(2)
        ]
    jac = torch.stack(rows, dim=-2)
    if not graph:
        pix, jac = pix.detach(), jac.detach()
    return pix, jac


# ------------------------------------------------------------------ the sky
@dataclass
class SkyAtoms:
    """One population of sky atoms at every scale.

    Attributes:
        position: ``(N, 2)`` tangent-plane offsets at ``epoch`` [arcsec].
        velocity: ``(N, 2)`` proper motion [arcsec / yr].
        covariance: ``(N, 2, 2)`` symmetric positive semidefinite intrinsic shape
            [arcsec^2]; all zero for an exact point.
        flux: ``(N, K)`` non-negative flux in each of ``K`` bands, in the units the
            exposures are calibrated to (per arcsec^2 times arcsec^2 for
            surface-brightness exposures).
        epoch: reference epoch of ``position`` [yr].
    """

    position: Tensor
    velocity: Tensor
    covariance: Tensor
    flux: Tensor
    epoch: float = 0.0

    def __post_init__(self) -> None:
        n = self.position.shape[0] if self.position.ndim == 2 else -1
        if tuple(self.position.shape) != (n, 2):
            raise ValueError("position must be (N, 2)")
        if tuple(self.velocity.shape) != (n, 2):
            raise ValueError("velocity must be (N, 2)")
        if tuple(self.covariance.shape) != (n, 2, 2):
            raise ValueError("covariance must be (N, 2, 2)")
        if self.flux.ndim != 2 or self.flux.shape[0] != n or self.flux.shape[1] < 1:
            raise ValueError("flux must be (N, K) with K >= 1")
        if not math.isfinite(float(self.epoch)):
            raise ValueError("epoch must be finite")

    @classmethod
    def empty(
        cls,
        n_bands: int,
        *,
        epoch: float = 0.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> SkyAtoms:
        z = torch.zeros((0, 2), device=device, dtype=dtype)
        return cls(
            z,
            z.clone(),
            torch.zeros((0, 2, 2), device=device, dtype=dtype),
            torch.zeros((0, int(n_bands)), device=device, dtype=dtype),
            float(epoch),
        )

    @classmethod
    def from_points(
        cls,
        position: Tensor,
        flux: Tensor,
        *,
        covariance: Tensor | None = None,
        velocity: Tensor | None = None,
        epoch: float = 0.0,
    ) -> SkyAtoms:
        """Atoms at ``position`` with ``flux`` (``(N,)`` or ``(N, K)``); exact points unless
        ``covariance`` is given."""
        position = torch.as_tensor(position)
        flux = _like(torch.as_tensor(flux), position)
        if flux.ndim == 1:
            flux = flux[:, None]
        n = position.shape[0]
        cov = (
            torch.zeros((n, 2, 2)).to(position)
            if covariance is None
            else _like(torch.as_tensor(covariance), position)
        )
        vel = (
            torch.zeros_like(position)
            if velocity is None
            else _like(torch.as_tensor(velocity), position)
        )
        return cls(position, vel, cov, flux, float(epoch))

    @property
    def n_atoms(self) -> int:
        return int(self.position.shape[0])

    @property
    def n_bands(self) -> int:
        return int(self.flux.shape[1])

    @property
    def is_point(self) -> Tensor:
        return (self.covariance.abs().flatten(1) == 0).all(dim=1)

    def select(self, index: Tensor) -> SkyAtoms:
        """The atoms at ``index`` (integer indices or a boolean mask)."""
        return SkyAtoms(
            self.position[index],
            self.velocity[index],
            self.covariance[index],
            self.flux[index],
            self.epoch,
        )

    def concat(self, other: SkyAtoms) -> SkyAtoms:
        if other.n_bands != self.n_bands:
            raise ValueError("atoms must have the same bands")
        if other.n_atoms and self.n_atoms and other.epoch != self.epoch:
            raise ValueError("atoms must share their reference epoch")
        epoch = self.epoch if self.n_atoms or not other.n_atoms else other.epoch
        o = other.position
        return SkyAtoms(
            torch.cat([self.position, _like(o, self.position)]),
            torch.cat([self.velocity, _like(other.velocity, self.velocity)]),
            torch.cat([self.covariance, _like(other.covariance, self.covariance)]),
            torch.cat([self.flux, _like(other.flux, self.flux)]),
            epoch,
        )

    def detach(self) -> SkyAtoms:
        return SkyAtoms(
            self.position.detach(),
            self.velocity.detach(),
            self.covariance.detach(),
            self.flux.detach(),
            self.epoch,
        )

    def to(
        self, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> SkyAtoms:
        return SkyAtoms(
            _to(self.position, device, dtype),
            _to(self.velocity, device, dtype),
            _to(self.covariance, device, dtype),
            _to(self.flux, device, dtype),
            self.epoch,
        )


# ------------------------------------------------------------------ exposures
@dataclass(frozen=True)
class NoiseModel:
    """Variance of a pixel at model mean ``mu`` and the optional outlier tail.

    ``variance`` of the :class:`Exposure` is the variance at the mean ``level``, so the
    photon noise of that level, ``photon``, is already in it. Only the departure
    ``d = mu - level`` changes the variance:

    * ``d >= 0``: ``V = V0 + gain_inv * d + (model_error * d) ** 2``;
    * ``d < 0``: ``V = V0 - photon * min(-d, level) / level`` (the photon part falls in
      proportion to the mean, to the variance at zero signal at ``mu = 0``).

    With ``level = 0`` the law is ``V0 + gain_inv * mu+ + (model_error * mu+) ** 2``.
    Adding ``gain_inv * mu`` to a ``V0`` that already holds the sky's photon noise
    would count that noise twice.

    ``outlier_fraction`` > 0 adds a one-sided tail for positive outliers (cosmic rays): a
    pixel is drawn with that probability from a half-normal ``outlier_scale`` times wider
    on the positive side, and its weight is the posterior probability that it is not (one
    for a pixel below the model).
    """

    gain_inv: float = 0.0
    model_error: float = 0.0
    level: float = 0.0
    photon: float = 0.0
    outlier_fraction: float = 0.0
    outlier_scale: float = 20.0

    def __post_init__(self) -> None:
        for name in ("gain_inv", "model_error", "level", "photon"):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0.0 <= self.outlier_fraction < 1.0:
            raise ValueError("outlier_fraction must be in [0, 1)")
        if not self.outlier_scale > 1.0:
            raise ValueError("outlier_scale must exceed 1")

    def variance(self, variance0: Tensor, mean: Tensor) -> Tensor:
        d = mean - self.level
        up = d.clamp(min=0.0)
        v = variance0 + self.gain_inv * up + (self.model_error * up) ** 2
        if self.level > 0.0 and self.photon > 0.0:
            down = (-d).clamp(0.0, self.level) / self.level
            v = torch.where(variance0 > self.photon, v - self.photon * down, v)
        return v


@dataclass
class Exposure:
    """One calibrated exposure.

    Attributes:
        data: ``(H, W)`` pixel values.
        variance: ``(H, W)`` noise variance at the mean ``noise.level`` (never estimated
            from ``data``).
        renderer: the PSF of this exposure; exposures of one shape that share a renderer
            share its kernel.
        projection: sky offsets to this detector's pixels.
        band: index of the flux column this exposure measures.
        epoch: epoch of the exposure [yr].
        mask: ``(H, W)`` boolean, ``True`` for pixels to use. Pixels with non-finite data
            or a non-positive variance are never used; :attr:`valid` holds the result.
        noise: the variance law and outlier tail.
        background: ``True`` for a free constant pedestal, profiled in every fit.
        surface_brightness: ``True`` for data per unit solid angle (for example MJy/sr):
            an atom's flux is multiplied by ``|det J|`` pixels per arcsec^2.
        psf_coefficients: optional callable from pixel positions ``(N, 2)`` to the PSF mode
            amplitudes ``(N, Q)`` of a unit-flux atom (column 0 is one).
    """

    data: Tensor
    variance: Tensor
    renderer: Renderer | TiledRenderer
    projection: Any
    band: int = 0
    epoch: float = 0.0
    mask: Tensor | None = None
    noise: NoiseModel = field(default_factory=NoiseModel)
    background: bool = True
    surface_brightness: bool = False
    psf_coefficients: Callable[[Tensor], Tensor] | None = None
    valid: Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        r = self.renderer
        self.data = _to(torch.as_tensor(self.data), r.device, r.dtype)
        self.variance = _to(torch.as_tensor(self.variance), r.device, r.dtype)
        shape = tuple(r.shape)
        if tuple(self.data.shape) != shape or tuple(self.variance.shape) != shape:
            raise ValueError(
                f"data and variance must have the renderer's shape {shape}"
            )
        valid = torch.isfinite(self.data) & torch.isfinite(self.variance)
        valid &= self.variance > 0
        if self.mask is not None:
            mask = _to(torch.as_tensor(self.mask), r.device).bool()
            if tuple(mask.shape) != shape:
                raise ValueError("mask must have the renderer's shape")
            valid &= mask
        self.valid = valid
        if int(self.band) < 0:
            raise ValueError("band must be non-negative")
        if not math.isfinite(float(self.epoch)):
            raise ValueError("epoch must be finite")
        if not isinstance(self.projection, Projection):
            raise TypeError("projection must provide to_pixel and to_sky")

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.renderer.shape)  # type: ignore[return-value]


def _check(atoms: SkyAtoms, exposures: Sequence[Exposure]) -> None:
    if not exposures:
        raise ValueError("exposures must be non-empty")
    for e in exposures:
        if e.band >= atoms.n_bands:
            raise ValueError(
                f"exposure band {e.band} is beyond the atoms' {atoms.n_bands}"
            )


def _initial_backgrounds(exposures: Sequence[Exposure], ref: Tensor) -> Tensor:
    out = []
    for e in exposures:
        if e.background and bool(e.valid.any()):
            out.append(float(e.data[e.valid].median()))
        else:
            out.append(0.0)
    return torch.tensor(out, dtype=torch.float64).to(ref)


# ------------------------------------------------------------------ the forward model
@dataclass
class _Placed:
    """Atoms placed on one exposure: centres, pixel covariances and the PSF-mode
    amplitudes of a unit flux (``(N, Q)``)."""

    centers: Tensor
    cov: Tensor
    unit: Tensor


def _place(atoms: SkyAtoms, exposure: Exposure) -> _Placed:
    r = exposure.renderer
    n = atoms.n_atoms
    if n == 0:
        z = torch.zeros((0, 2), device=r.device, dtype=r.dtype)
        return _Placed(
            z, torch.zeros((0, 2, 2)).to(z), torch.zeros((0, r.n_modes)).to(z)
        )
    pos = atoms.position + atoms.velocity * (exposure.epoch - atoms.epoch)
    pix, jac = _project(exposure.projection, pos)
    cov = jac @ atoms.covariance @ jac.transpose(-1, -2)
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    cov = torch.where(atoms.is_point[:, None, None], torch.zeros_like(cov), cov)
    if exposure.psf_coefficients is not None:
        unit = exposure.psf_coefficients(pix)
        if tuple(unit.shape) != (n, r.n_modes):
            raise ValueError(f"psf_coefficients must return (N, {r.n_modes})")
    else:
        unit = torch.zeros((n, r.n_modes)).to(pix)
        unit[:, 0] = 1.0
    if exposure.surface_brightness:
        det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
        unit = unit * det.abs()[:, None]
    return _Placed(
        _to(pix, r.device, r.dtype),
        _to(cov, r.device, r.dtype),
        _to(unit, r.device, r.dtype),
    )


class _Linear:
    """The linear map from one band's fluxes ``(N,)`` to one exposure's image."""

    def __init__(self, atoms: SkyAtoms, exposure: Exposure) -> None:
        p = _place(atoms.detach(), exposure)
        self.renderer = exposure.renderer
        self.centers, self.cov, self.unit = p.centers, p.cov, p.unit
        self.shape = exposure.shape

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[0] == 0:
            return torch.zeros(
                self.shape, device=self.renderer.device, dtype=self.renderer.dtype
            )
        with torch.no_grad():
            return self.renderer(self.centers, self.cov, x[:, None] * self.unit)

    def adjoint(self, image: Tensor) -> Tensor:
        if self.centers.shape[0] == 0:
            return torch.zeros(0).to(image)
        return (self.renderer.adjoint(self.centers, self.cov, image) * self.unit).sum(
            -1
        )

    def radius(self) -> Tensor:
        return self.renderer.support_radius(self.cov)


def predict(
    atoms: SkyAtoms, exposure: Exposure, background: float | Tensor = 0.0
) -> Tensor:
    """The model image ``(H, W)`` of ``atoms`` in ``exposure`` plus a pedestal.

    Differentiable in every atom parameter, the projection's parameters and the pedestal.
    """
    if atoms.n_atoms == 0:
        img = torch.zeros(
            exposure.shape,
            device=exposure.renderer.device,
            dtype=exposure.renderer.dtype,
        )
        return img + background
    p = _place(atoms, exposure)
    flux = atoms.flux[:, exposure.band]
    amp = _to(flux, p.unit.device, p.unit.dtype)[:, None] * p.unit
    return exposure.renderer(p.centers, p.cov, amp) + background


def noise_weights(
    exposure: Exposure, model: Tensor, *, outliers: bool = False
) -> Tensor:
    """Inverse-variance weights ``(H, W)`` at the model mean, zero off the mask.

    With ``outliers=True`` and a positive ``noise.outlier_fraction``, each weight is
    multiplied by the posterior probability that its pixel is not a positive outlier.
    """
    with torch.no_grad():
        m = exposure.valid
        v = exposure.noise.variance(torch.where(m, exposure.variance, 1.0), model)
        v = torch.where(m, v, 1.0)
        if not bool((v[m] > 0).all()):
            raise ValueError("the variance law gives a non-positive variance")
        w = torch.where(m, 1.0 / v, 0.0)
        nm = exposure.noise
        if outliers and nm.outlier_fraction > 0.0:
            # posterior odds of the half-normal tail (density 2 N(0, k^2 V) for r > 0)
            resid = torch.where(m, exposure.data - model, 0.0)
            pos = resid.clamp(min=0.0)
            k = nm.outlier_scale
            log_odds = (
                math.log(nm.outlier_fraction / (1.0 - nm.outlier_fraction))
                + math.log(2.0 / k)
                + 0.5 * pos * pos / v * (1.0 - 1.0 / (k * k))
            )
            w = w * torch.where(resid > 0, torch.sigmoid(-log_odds), 1.0)
        return w


def _chi2(
    exposures: Sequence[Exposure], models: Sequence[Tensor], weights: Sequence[Tensor]
) -> float:
    tot = 0.0
    for e, mu, w in zip(exposures, models, weights):
        r = torch.where(e.valid, e.data - mu, 0.0)
        tot += float((w * r * r).sum())
    return tot


# ------------------------------------------------------------------ sparse Fisher by probing
def _neighbor_pairs(pix: Tensor, lim: Tensor) -> tuple[Tensor, Tensor]:
    """All ordered pairs ``(n, m)``, ``n == m`` included, with ``|p_n - p_m| < r_n + r_m``,
    by hashing on a grid of cell ``2 max r``."""
    n = pix.shape[0]
    dev = pix.device
    if n == 0:
        e = torch.zeros(0, dtype=torch.long, device=dev)
        return e, e
    cell = max(2.0 * float(lim.max()), 1e-6)
    g = torch.floor(pix / cell).long()
    g = g - g.min(dim=0).values + 1
    ny = int(g[:, 1].max()) + 2
    key = g[:, 0] * ny + g[:, 1]
    order = torch.argsort(key)
    ks = key[order]
    src_all, dst_all = [], []
    idx = torch.arange(n, device=dev)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = (g[:, 0] + dx) * ny + (g[:, 1] + dy)
            lo = torch.searchsorted(ks, q, right=False)
            hi = torch.searchsorted(ks, q, right=True)
            cnt = hi - lo
            total = int(cnt.sum())
            if total == 0:
                continue
            src = torch.repeat_interleave(idx, cnt)
            start = torch.repeat_interleave(lo, cnt)
            offs = torch.arange(total, device=dev) - torch.repeat_interleave(
                torch.cumsum(cnt, 0) - cnt, cnt
            )
            dst = order[start + offs]
            d = torch.linalg.vector_norm(pix[src] - pix[dst], dim=-1)
            keep = d < lim[src] + lim[dst]
            src_all.append(src[keep])
            dst_all.append(dst[keep])
    return torch.cat(src_all), torch.cat(dst_all)


def _colors(pix: Tensor, separation: float) -> Tensor:
    """Colour atoms so that two of one colour are at least ``separation`` apart: cell parity
    on a grid of cell ``separation`` times the rank of an atom within its cell."""
    n = pix.shape[0]
    g = torch.floor(pix / max(separation, 1e-6)).long()
    g = g - g.min(dim=0).values
    ny = int(g[:, 1].max()) + 1
    key = g[:, 0] * ny + g[:, 1]
    order = torch.argsort(key, stable=True)
    ks = key[order]
    first = torch.searchsorted(ks, ks, right=False)
    rank = torch.empty(n, dtype=torch.long, device=pix.device)
    rank[order] = torch.arange(n, device=pix.device) - first
    parity = (g[:, 0] % 2) * 2 + (g[:, 1] % 2)
    return rank * 4 + parity


def _visible(lin: _Linear, radius: Tensor) -> Tensor:
    h, w = lin.shape
    c = lin.centers
    return (
        (c[:, 0] + radius > -0.5)
        & (c[:, 0] - radius < w - 0.5)
        & (c[:, 1] + radius > -0.5)
        & (c[:, 1] - radius < h - 0.5)
    )


def _probe(
    lin: _Linear, weight: Tensor, diagonal_only: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """COO entries ``(rows, cols, values)`` of ``A^T W A`` for one exposure.

    Atoms of one colour have disjoint supports (diagonal) or no common neighbour (full),
    so one forward and one adjoint per colour recover every entry exactly.
    """
    n = lin.centers.shape[0]
    dev = lin.centers.device
    radius = lin.radius()
    vis = torch.nonzero(_visible(lin, radius)).squeeze(-1)
    if vis.numel() == 0:
        e = torch.zeros(0, dtype=torch.long, device=dev)
        return e, e, torch.zeros(0).to(weight)
    pix = lin.centers[vis]
    rad = radius[vis]
    sep = (2.0 if diagonal_only else 4.0) * float(rad.max())
    color = _colors(pix, sep)
    if diagonal_only:
        rows = cols = vis
    else:
        s, d = _neighbor_pairs(pix, rad)
        rows, cols = vis[s], vis[d]
    col_color = torch.full((n,), -1, dtype=torch.long, device=dev)
    col_color[vis] = color
    vals = torch.zeros(rows.shape[0]).to(weight)
    pc = col_color[cols]
    for c in torch.unique(color).tolist():
        x = torch.zeros(n).to(weight)
        x[vis[color == c]] = 1.0
        g = lin.adjoint(weight * lin.forward(x))
        sel = pc == c
        vals[sel] = g[rows[sel]]
    return rows, cols, vals


def flux_fisher(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    weights: Sequence[Tensor],
    band: int,
) -> Tensor:
    """The exact Fisher matrix ``sum_e A_e^T W_e A_e`` of the fluxes of ``band``, at fixed
    pedestals, as a coalesced sparse ``(N, N)`` tensor.

    Built by probing: atoms whose supports share no pixel neighbour are rendered together,
    so the cost is one forward and one adjoint per colour and exposure, not per atom.
    """
    _check(atoms, exposures)
    n = atoms.n_atoms
    ref = exposures[0].data
    rows, cols, vals = [], [], []
    for e, w in zip(exposures, weights):
        if e.band != band:
            continue
        r_, c_, v_ = _probe(_Linear(atoms, e), w, diagonal_only=False)
        rows.append(r_)
        cols.append(c_)
        vals.append(v_)
    if not rows:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long, device=ref.device),
            torch.zeros(0).to(ref),
            (n, n),
        ).coalesce()
    idx = torch.stack([torch.cat(rows), torch.cat(cols)])
    return torch.sparse_coo_tensor(
        idx, torch.cat(vals), (n, n), check_invariants=False
    ).coalesce()


def _fisher_diagonal(
    lins: Sequence[_Linear], weights: Sequence[Tensor], n: int
) -> Tensor:
    out = torch.zeros(n).to(weights[0])
    for lin, w in zip(lins, weights):
        r_, _, v_ = _probe(lin, w, diagonal_only=True)
        out.index_add_(0, r_, v_)
    return out


# ------------------------------------------------------------------ fluxes
@dataclass
class FluxFit:
    """Result of :func:`fit_fluxes`.

    Attributes:
        atoms: the atoms with fitted fluxes.
        backgrounds: ``(E,)`` pedestals (profiled where free).
        models: the model image of each exposure, pedestal included.
        kkt: ``(K,)`` largest violation of the optimality conditions in each band, in units
            of one standard deviation of a flux.
        converged: every band within ``tol``.
        iterations: largest number of iterations over the bands.
    """

    atoms: SkyAtoms
    backgrounds: Tensor
    models: list[Tensor]
    kkt: Tensor
    converged: bool
    iterations: int


def fit_fluxes(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    weights: Sequence[Tensor],
    *,
    backgrounds: Tensor | None = None,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> FluxFit:
    """Fit every flux, ``f >= 0``, at frozen ``weights``, with free pedestals profiled.

    The objective is the weighted least squares ``sum_e ||y_e - A_e f - beta_e||^2_W``,
    strictly convex wherever the data constrain a flux; there is no other penalty. Each
    band is solved by projected Barzilai-Borwein steps (alternating BB1 and BB2, a
    non-monotone safeguard with the exact quadratic change, and the exact minimiser along
    the feasible segment when it fails), in variables scaled by the square root of the
    exact Fisher diagonal. ``tol`` is in units of one standard deviation of a flux.
    Fluxes that no pixel constrains are set to zero.
    """
    _check(atoms, exposures)
    if len(weights) != len(exposures):
        raise ValueError("one weight image per exposure")
    if max_iter < 0 or not tol > 0:
        raise ValueError("max_iter must be >= 0 and tol positive")
    ref = exposures[0].data
    bg = (
        _initial_backgrounds(exposures, ref)
        if backgrounds is None
        else _like(backgrounds.detach(), ref).clone()
    )
    atoms = atoms.detach()
    flux = _to(atoms.flux, ref.device, ref.dtype).clone()
    n = atoms.n_atoms
    models: list[Tensor | None] = [None] * len(exposures)
    kkts = torch.zeros(atoms.n_bands).to(ref)
    iters_max = 0
    all_ok = True

    for band in range(atoms.n_bands):
        idx = [i for i, e in enumerate(exposures) if e.band == band]
        if not idx:
            continue
        lins = [_Linear(atoms, exposures[i]) for i in idx]
        ws = [weights[i] for i in idx]
        ys = [torch.where(exposures[i].valid, exposures[i].data, 0.0) for i in idx]
        wsum = [float(w.sum()) for w in ws]
        free = [exposures[i].background and s > 0 for i, s in zip(idx, wsum)]

        def residuals(x: Tensor) -> list[Tensor]:
            out = []
            for j, (lin, w, y) in enumerate(zip(lins, ws, ys)):
                m0 = lin.forward(x)
                if free[j]:
                    bg[idx[j]] = (w * (y - m0)).sum() / wsum[j]
                out.append(m0 + bg[idx[j]])
            return out

        if n == 0:
            for j, mu in enumerate(residuals(flux[:, band])):
                models[idx[j]] = mu
            continue
        diag = _fisher_diagonal(lins, ws, n)
        active = diag > 0
        inv_s = torch.where(active, diag.clamp(min=1e-300).rsqrt(), 0.0)

        def grad(u: Tensor) -> Tensor:
            g = torch.zeros(n).to(ref)
            x = u * inv_s
            for j, (lin, w, y, mu) in enumerate(zip(lins, ws, ys, residuals(x))):
                g += lin.adjoint(w * (mu - y))
            return g * inv_s

        def violation(u: Tensor, g: Tensor) -> float:
            v = torch.where(u > 0, g.abs(), (-g).clamp(min=0.0))
            v = torch.where(active, v, 0.0)
            return float(v.max()) if v.numel() else 0.0

        u = torch.where(
            active, flux[:, band].clamp(min=0.0) * diag.clamp(min=0.0).sqrt(), 0.0
        )
        g = grad(u)
        f_rel, hist = 0.0, [0.0]
        alpha, streak, it, ok = 1.0, 0, 0, False
        for it in range(1, max_iter + 1):
            if violation(u, g) <= tol:
                ok = True
                it -= 1
                break
            u_try = torch.where(active, (u - alpha * g).clamp(min=0.0), 0.0)
            d = u_try - u
            gd = float((g * d).sum())
            if gd >= 0.0:
                ok = violation(u, g) <= tol
                break
            g_try = grad(u_try)
            yv = g_try - g
            dy = float((d * yv).sum())
            df = 0.5 * float(((g + g_try) * d).sum())
            if f_rel + df <= max(hist[-8:]) + 1e-4 * gd:
                u, g, f_rel, streak = u_try, g_try, f_rel + df, 0
            else:
                tau = min(max(-gd / dy, 0.0), 1.0) if dy > 0 else 1.0
                u = torch.where(active, (u + tau * d).clamp(min=0.0), 0.0)
                f_rel += tau * gd + 0.5 * tau * tau * dy
                streak += 1
                g = grad(u) if streak >= 8 else g + tau * yv
                if streak >= 8:
                    streak = 0
            hist.append(f_rel)
            if dy > 0:
                dd, yy = float((d * d).sum()), float((yv * yv).sum())
                alpha = dd / dy if it % 2 else dy / max(yy, 1e-300)
                alpha = min(max(alpha, 1e-4), 1e4)
            else:
                alpha = 0.5
        else:
            g = grad(u)
            ok = violation(u, g) <= tol
        kkts[band] = violation(u, g)
        iters_max = max(iters_max, it)
        all_ok = all_ok and ok
        flux[:, band] = u * inv_s
        for j, mu in enumerate(residuals(flux[:, band])):
            models[idx[j]] = mu

    out = SkyAtoms(atoms.position, atoms.velocity, atoms.covariance, flux, atoms.epoch)
    return FluxFit(
        out, bg, [m for m in models if m is not None], kkts, all_ok, iters_max
    )


# ------------------------------------------------------------------ geometry
def _psf_variance(renderer: Renderer | TiledRenderer) -> float:
    """Mean second moment per axis of PSF mode 0 [pixel^2]."""
    m = renderer.psf.modes[0].detach().cpu().double()
    o = renderer.psf.oversample
    k = m.shape[-1]
    ax = (torch.arange(k, dtype=torch.float64) - k // 2) / o
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    tot = float(m.sum())
    if tot <= 0:
        return 1.0
    return max(float((m * (xx * xx + yy * yy)).sum()) / (2.0 * tot), 1.0 / 12.0)


def refine_geometry(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    weights: Sequence[Tensor],
    *,
    backgrounds: Tensor | None = None,
    steps: int = 20,
    motion: bool = False,
    shapes: bool = True,
    fluxes: bool = True,
) -> tuple[SkyAtoms, Tensor, list[Tensor]]:
    """Slide positions (and proper motions with ``motion=True``, Gaussian shapes with
    ``shapes=True``) by L-BFGS with a strong-Wolfe line search.

    With ``fluxes=True`` the fluxes move with the geometry: an extended atom's size and
    flux are strongly correlated, and sliding one at a fixed other converges slowly. The
    fluxes are then clipped at zero; follow with :func:`fit_fluxes` to restore the exact
    constrained optimum. Free pedestals are profiled inside the objective. Points stay
    points. Each variable is scaled by its approximate standard deviation (from the exact
    Fisher diagonal of the fluxes and the PSF width), which conditions L-BFGS without
    changing the optimum. Returns the atoms, the pedestals and the model images.
    """
    _check(atoms, exposures)
    ref = exposures[0].data
    bg = (
        _initial_backgrounds(exposures, ref)
        if backgrounds is None
        else _like(backgrounds.detach(), ref).clone()
    )
    atoms = _to(atoms, ref.device, ref.dtype).detach()
    n = atoms.n_atoms
    if n == 0 or steps <= 0:
        return (
            atoms,
            bg,
            [predict(atoms, e, bg[i]).detach() for i, e in enumerate(exposures)],
        )

    # sigma_flux = 1 / sqrt(I) per band; sigma_pos ~ sigma_psf / (flux sqrt(I)) in arcsec
    diag = torch.zeros((n, atoms.n_bands)).to(ref)
    psf_var = torch.zeros(n).to(ref)
    pix_per_arcsec = torch.zeros(n).to(ref)
    for e, w in zip(exposures, weights):
        lin = _Linear(atoms, e)
        r_, _, v_ = _probe(lin, w, diagonal_only=True)
        diag[:, e.band].index_add_(0, r_, v_)
        _, jac = _project(e.projection, atoms.position)
        pix_per_arcsec = torch.maximum(pix_per_arcsec, jac.det().abs().sqrt())
        lam = torch.linalg.eigvalsh(lin.cov).max(dim=-1).values.clamp(min=0.0)
        psf_var = torch.maximum(psf_var, _psf_variance(e.renderer) + lam)
    snr = (diag * atoms.flux * atoms.flux).sum(-1).clamp(min=1.0).sqrt()
    sig_flux = torch.where(diag > 0, diag.clamp(min=1e-300).rsqrt(), 0.0)
    sig_pos = (2.0 * psf_var).sqrt() / pix_per_arcsec.clamp(min=1e-30) / snr
    span = max(abs(e.epoch - atoms.epoch) for e in exposures) if motion else 0.0
    point = atoms.is_point

    z_pos = torch.zeros_like(atoms.position, requires_grad=True)
    params = [z_pos]
    z_vel = z_cov = z_flux = None
    if motion and span > 0:
        z_vel = torch.zeros_like(atoms.velocity, requires_grad=True)
        params.append(z_vel)
    ext = torch.nonzero(~point).squeeze(-1)
    if shapes and ext.numel() > 0:
        chol = torch.linalg.cholesky(atoms.covariance[ext])
        base = torch.stack(
            [chol[:, 0, 0].log(), chol[:, 1, 0] / chol[:, 0, 0], chol[:, 1, 1].log()],
            dim=-1,
        )
        z_cov = torch.zeros_like(base, requires_grad=True)
        params.append(z_cov)
    if fluxes:
        z_flux = torch.zeros_like(atoms.flux, requires_grad=True)
        params.append(z_flux)

    def build() -> SkyAtoms:
        pos = atoms.position + z_pos * sig_pos[:, None]
        vel = atoms.velocity
        if z_vel is not None:
            vel = vel + z_vel * (sig_pos / span)[:, None]
        cov = atoms.covariance
        if z_cov is not None:
            # log-scales and shear of the Cholesky factor, each in units of ~ 1 / snr
            p = base + z_cov / snr[ext][:, None]
            l00, l11 = p[:, 0].exp(), p[:, 2].exp()
            l10 = p[:, 1] * l00
            zero = torch.zeros_like(l00)
            lower = torch.stack(
                [torch.stack([l00, zero], -1), torch.stack([l10, l11], -1)], -2
            )
            cov = cov.index_put((ext,), lower @ lower.transpose(-1, -2))
        flux = atoms.flux if z_flux is None else atoms.flux + z_flux * sig_flux
        return SkyAtoms(pos, vel, cov, flux, atoms.epoch)

    ys = [torch.where(e.valid, e.data, 0.0) for e in exposures]
    wsum = [float(w.sum()) for w in weights]

    def objective() -> Tensor:
        sky = build()
        tot = torch.zeros((), dtype=ref.dtype, device=ref.device)
        for i, (e, w, y) in enumerate(zip(exposures, weights, ys)):
            m0 = predict(sky, e)
            if e.background and wsum[i] > 0:
                with torch.no_grad():
                    bg[i] = (w * (y - m0)).sum() / wsum[i]
            r = torch.where(e.valid, y - m0 - bg[i], 0.0)
            tot = tot + 0.5 * (w * r * r).sum()
        return tot

    opt = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=int(steps),
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    with torch.no_grad():
        before = float(objective())
    opt.step(closure)
    with torch.no_grad():
        after = float(objective())
        if not (math.isfinite(after) and after <= before):
            for p in params:
                p.zero_()
        out = build().detach()
        out = SkyAtoms(
            out.position,
            out.velocity,
            out.covariance,
            out.flux.clamp(min=0.0),
            out.epoch,
        )
        models = []
        for i, e in enumerate(exposures):
            m0 = predict(out, e)
            if e.background and wsum[i] > 0:
                bg[i] = (weights[i] * (ys[i] - m0)).sum() / wsum[i]
            models.append(m0 + bg[i])
    return out, bg, models


# ------------------------------------------------------------------ PSF kernel
def fit_kernel(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    weights: Sequence[Tensor],
    *,
    backgrounds: Tensor | None = None,
    steps: int = 3,
) -> tuple[Tensor, list[Tensor]]:
    """Learn the compact PSF kernel of every renderer from the exposures that use it.

    The likelihood is quadratic in the kernel at fixed atoms, so each step is steepest
    descent with the exact minimising step length, then projected back to the renderer's
    gauge (flux, sub-pixel phase sums and centroid); a step that the projection makes worse
    is halved until it is not. Pedestals stay fixed during a step and are profiled after.
    Modifies the renderers in place. Returns the pedestals and the model images.
    """
    _check(atoms, exposures)
    ref = exposures[0].data
    bg = (
        _initial_backgrounds(exposures, ref)
        if backgrounds is None
        else _like(backgrounds.detach(), ref).clone()
    )
    atoms = _to(atoms, ref.device, ref.dtype).detach()
    groups: dict[int, list[int]] = {}
    for i, e in enumerate(exposures):
        groups.setdefault(id(e.renderer), []).append(i)
    placed = [_place(atoms, e) for e in exposures]
    amps = [p.unit * atoms.flux[:, e.band][:, None] for p, e in zip(placed, exposures)]

    def loss(idx: list[int]) -> float:
        tot = 0.0
        for i in idx:
            e = exposures[i]
            with torch.no_grad():
                mu = e.renderer(placed[i].centers, placed[i].cov, amps[i]) + bg[i]
            r = torch.where(e.valid, e.data - mu, 0.0)
            tot += 0.5 * float((weights[i] * r * r).sum())
        return tot

    if atoms.n_atoms > 0:
        for idx in groups.values():
            r = exposures[idx[0]].renderer
            for _ in range(int(steps)):
                h = r.kernel.clone()
                grad = torch.zeros_like(h)
                for i in idx:
                    e = exposures[i]
                    with torch.no_grad():
                        mu = r(placed[i].centers, placed[i].cov, amps[i]) + bg[i]
                    img = weights[i] * torch.where(e.valid, mu - e.data, 0.0)
                    grad += r.kernel_gradient(
                        placed[i].centers, placed[i].cov, amps[i], img
                    )
                gg = float((grad * grad).sum())
                if gg == 0.0:
                    break
                r.set_kernel(grad, project=False)
                curv = 0.0
                for i in idx:
                    with torch.no_grad():
                        dm = r(placed[i].centers, placed[i].cov, amps[i])
                    curv += float((weights[i] * dm * dm).sum())
                r.set_kernel(h, project=False)
                if curv <= 0.0:
                    break
                before = loss(idx)
                step = gg / curv
                for _ in range(30):
                    r.set_kernel(h - step * grad, project=True)
                    if loss(idx) < before:
                        break
                    step *= 0.5
                else:
                    r.set_kernel(h, project=False)
                    break

    models = []
    with torch.no_grad():
        for i, e in enumerate(exposures):
            m0 = predict(atoms, e)
            w = weights[i]
            s = float(w.sum())
            if e.background and s > 0:
                bg[i] = (w * (torch.where(e.valid, e.data, 0.0) - m0)).sum() / s
            models.append(m0 + bg[i])
    return bg, models


# ------------------------------------------------------------------ detection
def _correlate(image: Tensor, kernel: Tensor) -> Tensor:
    """Linear (not circular) correlation ``out[p] = sum_q image[p + q] kernel[c + q]`` of an
    image with a kernel centred at ``c = (H // 2, W // 2)`` of an image-sized array."""
    h, w = image.shape
    s = (2 * h, 2 * w)
    ys = (torch.arange(h, device=image.device) - h // 2).remainder(s[0])
    xs = (torch.arange(w, device=image.device) - w // 2).remainder(s[1])
    kp = torch.zeros(s).to(image)
    kp[ys[:, None], xs[None, :]] = kernel
    out = torch.fft.irfft2(
        torch.fft.rfft2(image, s=s) * torch.fft.rfft2(kp).conj(), s=s
    )
    return out[:h, :w]


def detect(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    models: Sequence[Tensor],
    weights: Sequence[Tensor],
    *,
    widths: Sequence[float] | None = None,
    k_sigma: float = 5.0,
    grid: tuple[Any, tuple[int, int]] | None = None,
    max_births: int | None = None,
) -> tuple[SkyAtoms, float]:
    """Propose new atoms at the peaks of the likelihood ratio of one more atom.

    For a trial atom of sky width ``sigma`` (``0`` for a point) at each node of ``grid``
    (a projection and an ``(H, W)`` shape; by default the first exposure's pixels), the
    profile likelihood ratio of its non-negative fluxes, given the current models, is

    .. math::

        \\Lambda = \\sum_k \\max(g_k, 0)^2 / I_k,\\quad
        g_k = \\sum_{e \\in k} t_e^T W_e r_e,\\quad I_k = \\sum_{e \\in k} t_e^T W_e t_e,

    with ``t_e`` the trial atom rendered in exposure ``e``. Every ``g`` and ``I`` map is
    one correlation per exposure and width. A birth is made at each local maximum of the
    best ``Lambda`` over widths (ties go to the wider) above ``k_sigma ** 2``, at the
    sub-node peak of a parabola through the maximum, with the fluxes ``max(g_k, 0) / I_k``.

    Returns the new atoms (not yet joined to ``atoms``) and the largest ``sqrt(Lambda)``.
    """
    _check(atoms, exposures)
    ref = exposures[0].data
    if grid is None:
        grid = (exposures[0].projection, exposures[0].shape)
    proj_g, (hg, wg) = grid
    yy, xx = torch.meshgrid(
        torch.arange(hg).to(ref), torch.arange(wg).to(ref), indexing="ij"
    )
    nodes = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
    with torch.no_grad():
        sky = proj_g.to_sky(nodes).detach()
        centre_sky = proj_g.to_sky(
            torch.tensor([[wg / 2.0, hg / 2.0]], dtype=torch.float64).to(ref)
        ).detach()
        _, jac_g = _project(proj_g, centre_sky)
    if widths is None:
        pix = float(jac_g[0].det().abs().rsqrt())
        widths = [w * pix for w in (12.0, 6.0, 3.0, 1.5, 0.75, 0.0)]
    widths = sorted({float(w) for w in widths}, reverse=True)
    if any(w < 0 or not math.isfinite(w) for w in widths):
        raise ValueError("widths must be finite and non-negative")

    # where each grid node falls in each exposure (sampling grid of grid_sample)
    samples = []
    for e in exposures:
        with torch.no_grad():
            p = e.projection.to_pixel(sky).detach()
        h, w = e.shape
        gx = (2.0 * p[:, 0] + 1.0) / w - 1.0
        gy = (2.0 * p[:, 1] + 1.0) / h - 1.0
        samples.append(torch.stack([gx, gy], dim=-1).reshape(1, hg, wg, 2))

    best = torch.full((hg, wg), -1.0).to(ref)
    best_w = torch.zeros((hg, wg), dtype=torch.long, device=ref.device)
    best_g = torch.zeros((atoms.n_bands, hg, wg)).to(ref)
    best_i = torch.zeros((atoms.n_bands, hg, wg)).to(ref)
    for wi, sig in enumerate(widths):
        g_tot = torch.zeros((atoms.n_bands, hg, wg)).to(ref)
        i_tot = torch.zeros((atoms.n_bands, hg, wg)).to(ref)
        for e, mu, wt, smp in zip(exposures, models, weights, samples):
            h, w = e.shape
            with torch.no_grad():
                c_sky = e.projection.to_sky(
                    torch.tensor([[w // 2, h // 2]], dtype=torch.float64).to(ref)
                ).detach()
                trial = SkyAtoms.from_points(
                    c_sky,
                    torch.ones((1, atoms.n_bands)).to(ref),
                    covariance=(sig * sig) * torch.eye(2).to(ref)[None],
                    epoch=e.epoch,
                )
                t = predict(trial, e)
                r = torch.where(e.valid, e.data - mu, 0.0)
                gm = _correlate(wt * r, t)
                im = _correlate(wt, t * t).clamp(min=0.0)
                both = torch.stack([gm, im])[None]
                s = F.grid_sample(
                    both,
                    smp,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )[0]
            g_tot[e.band] += s[0]
            i_tot[e.band] += s[1]
        lam = torch.where(
            i_tot > 0, g_tot.clamp(min=0.0) ** 2 / i_tot.clamp(min=1e-300), 0.0
        ).sum(0)
        better = lam > best
        best = torch.where(better, lam, best)
        best_w = torch.where(better, torch.full_like(best_w, wi), best_w)
        best_g = torch.where(better[None], g_tot, best_g)
        best_i = torch.where(better[None], i_tot, best_i)

    peak_val = float(best.max().clamp(min=0.0).sqrt())
    thr = float(k_sigma) ** 2
    pooled = F.max_pool2d(best[None, None], 3, stride=1, padding=1)[0, 0]
    peaks = (best >= pooled) & (best > thr)
    iy, ix = torch.nonzero(peaks, as_tuple=True)
    if iy.numel() == 0:
        return SkyAtoms.empty(
            atoms.n_bands, epoch=atoms.epoch, device=ref.device, dtype=ref.dtype
        ), peak_val
    vals = best[iy, ix]
    order = torch.argsort(vals, descending=True)
    if max_births is not None:
        order = order[: max(int(max_births), 0)]
    iy, ix = iy[order], ix[order]

    def offset(lo: Tensor, mid: Tensor, hi: Tensor) -> Tensor:
        den = lo - 2.0 * mid + hi
        return torch.where(
            den < 0, (0.5 * (lo - hi) / den).clamp(-0.5, 0.5), torch.zeros_like(mid)
        )

    pad = F.pad(best[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    dx = offset(pad[iy + 1, ix], pad[iy + 1, ix + 1], pad[iy + 1, ix + 2])
    dy = offset(pad[iy, ix + 1], pad[iy + 1, ix + 1], pad[iy + 2, ix + 1])
    with torch.no_grad():
        pos = proj_g.to_sky(
            torch.stack([ix.to(ref) + dx, iy.to(ref) + dy], dim=-1)
        ).detach()
    sig = torch.tensor(widths, dtype=torch.float64).to(ref)[best_w[iy, ix]]
    flux = torch.where(
        best_i[:, iy, ix] > 0,
        best_g[:, iy, ix].clamp(min=0.0) / best_i[:, iy, ix].clamp(min=1e-300),
        0.0,
    ).T
    cov = (sig * sig)[:, None, None] * torch.eye(2).to(ref)[None]
    births = SkyAtoms(pos, torch.zeros_like(pos), cov, flux.contiguous(), atoms.epoch)
    return births, peak_val


# ------------------------------------------------------------------ point or extended
def _shape_gains(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    models: Sequence[Tensor],
    weights: Sequence[Tensor],
) -> tuple[Tensor, Tensor]:
    """For every extended atom, the rise of ``chi^2`` if it were an exact point at its
    position, its own fluxes refitted (``>= 0``) and every other atom held; and those
    point fluxes ``(N_ext, K)``.

    With ``y`` the residual without the atom and ``t``, ``p`` its extended and point
    profiles, the profiled ``chi^2`` of a profile ``u`` is ``|y|^2 - max(<y, u>, 0)^2 /
    <u, u>`` in each band. Every inner product is one adjoint of ``W r`` or, for the
    norms, one forward and adjoint per colour of atoms with disjoint supports.
    """
    ext = torch.nonzero(~atoms.is_point).squeeze(-1)
    sub = atoms.select(ext).detach()
    pts = SkyAtoms(
        sub.position,
        sub.velocity,
        torch.zeros_like(sub.covariance),
        sub.flux,
        sub.epoch,
    )
    m, k = sub.n_atoms, sub.n_bands
    ref = exposures[0].data
    acc = {key: torch.zeros((m, k)).to(ref) for key in ("rt", "rp", "tt", "tp", "pp")}
    for e, mu, w in zip(exposures, models, weights):
        lt, lp = _Linear(sub, e), _Linear(pts, e)
        radius = torch.maximum(lt.radius(), lp.radius())
        vis = torch.nonzero(_visible(lt, radius) | _visible(lp, radius)).squeeze(-1)
        if vis.numel() == 0:
            continue
        wr = w * torch.where(e.valid, e.data - mu, 0.0)
        b = e.band
        acc["rt"][:, b] += lt.adjoint(wr)
        acc["rp"][:, b] += lp.adjoint(wr)
        color = _colors(lt.centers[vis], 2.0 * float(radius[vis].max()))
        for c in torch.unique(color).tolist():
            x = torch.zeros(m).to(ref)
            x[vis[color == c]] = 1.0
            sel = x > 0
            wt = w * lt.forward(x)
            acc["tt"][sel, b] += lt.adjoint(wt)[sel]
            acc["tp"][sel, b] += lp.adjoint(wt)[sel]
            acc["pp"][sel, b] += lp.adjoint(w * lp.forward(x))[sel]
    f = _to(sub.flux, ref.device, ref.dtype)
    seen_t, seen_p = acc["tt"] > 0, acc["pp"] > 0
    gt = (acc["rt"] + f * acc["tt"]).clamp(min=0.0)
    gp = (acc["rp"] + f * acc["tp"]).clamp(min=0.0)
    best_t = torch.where(seen_t, gt * gt / acc["tt"].clamp(min=1e-300), 0.0)
    best_p = torch.where(seen_p, gp * gp / acc["pp"].clamp(min=1e-300), 0.0)
    flux_p = torch.where(seen_p, gp / acc["pp"].clamp(min=1e-300), 0.0)
    return (best_t - best_p).sum(-1), flux_p


def collapse(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    models: Sequence[Tensor],
    weights: Sequence[Tensor],
    *,
    k_sigma: float = 5.0,
) -> tuple[SkyAtoms, int]:
    """Make an exact point of every extended atom whose shape is worth less than
    ``k_sigma ** 2`` in likelihood.

    A shape is three more parameters and must earn them like an atom does: an extended
    atom stays extended only if, as a point at the same position with its fluxes
    refitted, ``chi^2`` would rise by at least the threshold. This undoes widths that a
    slide has shrunk towards zero but cannot reach (the likelihood is flat in the width
    at a point). Returns the new atoms (collapsed ones take their point fluxes) and the
    number collapsed. Call it at fitted fluxes and current ``models``.
    """
    _check(atoms, exposures)
    if atoms.n_atoms == 0 or bool(atoms.is_point.all()):
        return atoms, 0
    gain, flux_p = _shape_gains(atoms, exposures, models, weights)
    ext = torch.nonzero(~atoms.is_point).squeeze(-1)
    hit = gain < float(k_sigma) ** 2
    if not bool(hit.any()):
        return atoms, 0
    idx = ext[hit.to(ext.device)]
    cov = atoms.covariance.detach().clone()
    cov[idx] = 0.0
    flux = atoms.flux.detach().clone()
    flux[idx] = _to(flux_p[hit], flux.device, flux.dtype)
    new = SkyAtoms(
        atoms.position.detach(), atoms.velocity.detach(), cov, flux, atoms.epoch
    )
    return new, int(hit.sum())


# ------------------------------------------------------------------ removal
def _schur00(blocks: Tensor) -> Tensor:
    """``B_00 - b^T C^+ b`` for each symmetric block ``B = [[B_00, b^T], [b, C]]``.

    This is ``1 / (B^{-1})_{00}``, the information on the first atom's flux left once its
    neighbours are refitted freely. A neighbour block ``C`` that is singular (two atoms at
    one place) is handled by its pseudo-inverse, at the numerical rank ``eigh`` sees; an
    atom whose profile its neighbours reproduce gets zero.
    """
    b00 = blocks[:, 0, 0]
    if blocks.shape[1] == 1:
        return b00.clamp(min=0.0)
    b = blocks[:, 1:, :1]
    c = blocks[:, 1:, 1:]
    x, info = torch.linalg.solve_ex(c, b)
    bad = (info != 0) | ~torch.isfinite(x).all(dim=(1, 2))
    if bool(bad.any()):
        x[bad] = torch.linalg.pinv(c[bad], hermitian=True) @ b[bad]
    s = b00 - (b * x).sum(dim=(1, 2))
    return s.clamp(min=0.0)


def _gains(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    weights: Sequence[Tensor],
) -> tuple[Tensor, Tensor, Tensor]:
    """Leave-one-out likelihood gain of every atom with its overlapping neighbours refitted,
    and the neighbour pairs (union over bands)."""
    n = atoms.n_atoms
    ref = exposures[0].data
    dev = ref.device
    gain = torch.zeros(n).to(ref)
    pairs_r, pairs_c = [], []
    flux = _to(atoms.flux, dev, ref.dtype)
    for band in range(atoms.n_bands):
        fis = flux_fisher(atoms, exposures, weights, band)
        r, c = fis.indices()
        if r.numel() == 0:
            continue
        pairs_r.append(r)
        pairs_c.append(c)
        lin_key = r * n + c  # sorted: the matrix is coalesced
        vals = fis.values()
        # neighbourhood of each atom, the atom itself first
        deg = torch.bincount(r, minlength=n)
        dmax = int(deg.max())
        order = torch.argsort(r * (n + 1) + torch.where(r == c, -1, c), stable=True)
        rs, cs = r[order], c[order]
        slot = torch.arange(rs.numel(), device=dev) - (torch.cumsum(deg, 0) - deg)[rs]
        nbr = torch.full((n, dmax), -1, dtype=torch.long, device=dev)
        nbr[rs, slot] = cs
        eye = torch.eye(dmax).to(ref)
        for lo in range(0, n, 4096):
            hi = min(n, lo + 4096)
            nb = nbr[lo:hi]
            ok = nb >= 0
            pair_ok = ok[:, :, None] & ok[:, None, :]
            key = (nb[:, :, None] * n + nb[:, None, :]).reshape(-1)
            at = torch.searchsorted(lin_key, key).clamp(max=lin_key.numel() - 1)
            hit = (lin_key[at] == key) & pair_ok.reshape(-1)
            blocks = torch.zeros((hi - lo) * dmax * dmax).to(ref)
            blocks[hit] = vals[at[hit]]
            blocks = torch.where(pair_ok, blocks.view(hi - lo, dmax, dmax), eye)
            # an atom no pixel sees (slid off every exposure) has an empty row: it
            # carries no information, so it is decoupled from its neighbours here
            # and its own gain is zero
            dead = torch.diagonal(blocks, dim1=1, dim2=2) <= 0.0
            blocks = torch.where(dead[:, :, None] | dead[:, None, :], eye, blocks)
            schur = _schur00(blocks)
            own = (nb[:, 0] == torch.arange(lo, hi, device=dev)) & ~dead[:, 0]
            f = flux[lo:hi, band]
            gain[lo:hi] += torch.where(own, f * f * schur, 0.0)
    if pairs_r:
        return gain, torch.cat(pairs_r), torch.cat(pairs_c)
    e = torch.zeros(0, dtype=torch.long, device=dev)
    return gain, e, e


def prune(
    atoms: SkyAtoms,
    exposures: Sequence[Exposure],
    weights: Sequence[Tensor],
    *,
    k_sigma: float = 5.0,
) -> tuple[SkyAtoms, int, float]:
    """Remove atoms whose likelihood gain is below ``k_sigma ** 2``.

    The gain of atom ``n`` is the rise of ``chi^2`` when it is removed and every atom that
    overlaps it is refitted, ``sum_k f_nk^2 / (B_k^{-1})_{00}`` with ``B_k`` the Fisher
    block of ``n`` and its neighbours in band ``k`` (the neighbours are refitted without
    their sign constraint, so the gain is never overstated). Of overlapping atoms below
    the threshold only the weakest is removed in one call, so two halves of one source are
    not removed together. Returns the kept atoms, the number removed and the smallest
    ``sqrt(gain)`` among the survivors.
    """
    _check(atoms, exposures)
    n = atoms.n_atoms
    if n == 0:
        return atoms, 0, float("inf")
    gain, pr, pc = _gains(atoms, exposures, weights)
    thr = float(k_sigma) ** 2
    fail = gain < thr
    rank = torch.empty(n, dtype=torch.long, device=gain.device)
    rank[torch.argsort(gain, stable=True)] = torch.arange(n, device=gain.device)
    other = (pr != pc) & fail[pc] & fail[pr]
    big = torch.full((n,), n, dtype=torch.long, device=gain.device)
    nbr_min = _scatter_reduce_int(big, 0, pr[other], rank[pc[other]], "amin")
    remove = fail & (rank < nbr_min)
    keep = ~remove
    surv = gain[keep]
    min_surv = float(surv.min().clamp(min=0.0).sqrt()) if surv.numel() else float("inf")
    return atoms.select(keep), int(remove.sum()), min_surv


# ------------------------------------------------------------------ the rounds
@dataclass(frozen=True)
class SceneFitConfig:
    """Settings of :func:`fit_scene`.

    ``k_sigma`` is the one threshold: an atom is born where one more atom raises the
    likelihood by more than ``k_sigma ** 2`` and survives while removing it would lower
    the likelihood by more than that.
    """

    k_sigma: float = 5.0
    max_rounds: int = 12
    discover: bool = True
    widths: tuple[float, ...] | None = None
    max_births: int | None = None
    refine: bool = True
    refine_steps: int = 20
    motion: bool = False
    shapes: bool = True
    learn_kernel: bool = False
    kernel_steps: int = 3
    outliers: bool = True
    flux_iters: int = 200
    flux_tol: float = 1e-4
    grid: tuple[Any, tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.k_sigma) and self.k_sigma > 0):
            raise ValueError("k_sigma must be positive and finite")
        if self.max_rounds < 0:
            raise ValueError("max_rounds must be non-negative")


@dataclass
class SceneFit:
    """Result of :func:`fit_scene`.

    ``converged`` is the stopping criterion: no atom above the birth threshold, none below
    the survival threshold, at fluxes that are optimal to ``flux_tol``. Otherwise
    ``stop_reason`` names what ended the rounds.
    """

    atoms: SkyAtoms
    backgrounds: Tensor
    models: list[Tensor]
    weights: list[Tensor]
    converged: bool
    stop_reason: str
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def chi2(self) -> float:
        return float(self.history[-1]["chi2"]) if self.history else float("nan")


def fit_scene(
    exposures: Sequence[Exposure],
    atoms: SkyAtoms | None = None,
    *,
    config: SceneFitConfig | None = None,
    n_bands: int | None = None,
) -> SceneFit:
    """Fit one sky to every exposure: births, flux fits, slides, removals until no atom moves.

    Start from ``atoms`` (a known scene) or from an empty sky (catalogue-free, with
    ``n_bands`` bands, by default one more than the largest exposure band). Each round:
    weights at the current models (the outlier tail from round 2), births by
    :func:`detect`, a flux fit, a slide by :func:`refine_geometry` and a refit, a
    :func:`collapse` of shapes that do not earn the threshold, removals by
    :func:`prune` and a refit, and from round 2 a kernel step by :func:`fit_kernel`.
    """
    cfg = config or SceneFitConfig()
    if not exposures:
        raise ValueError("exposures must be non-empty")
    ref = exposures[0].data
    if atoms is None:
        k = n_bands if n_bands is not None else max(e.band for e in exposures) + 1
        epoch = sum(e.epoch for e in exposures) / len(exposures)
        atoms = SkyAtoms.empty(k, epoch=epoch, device=ref.device, dtype=ref.dtype)
    atoms = _to(atoms, ref.device, ref.dtype).detach()
    _check(atoms, exposures)
    bg = _initial_backgrounds(exposures, ref)
    models = [predict(atoms, e, bg[i]).detach() for i, e in enumerate(exposures)]
    weights = [noise_weights(e, m) for e, m in zip(exposures, models)]

    def fluxes(a: SkyAtoms, b: Tensor, w: list[Tensor]) -> FluxFit:
        return fit_fluxes(
            a, exposures, w, backgrounds=b, max_iter=cfg.flux_iters, tol=cfg.flux_tol
        )

    fit = fluxes(atoms, bg, weights)
    atoms, bg, models = fit.atoms, fit.backgrounds, fit.models
    history: list[dict[str, Any]] = []
    converged, reason = False, "round_cap"
    for rnd in range(1, cfg.max_rounds + 1):
        weights = [
            noise_weights(e, m, outliers=cfg.outliers and rnd >= 2)
            for e, m in zip(exposures, models)
        ]
        n_before = atoms.n_atoms
        born, peak = 0, 0.0
        if cfg.discover:
            births, peak = detect(
                atoms,
                exposures,
                models,
                weights,
                widths=cfg.widths,
                k_sigma=cfg.k_sigma,
                grid=cfg.grid,
                max_births=cfg.max_births,
            )
            born = births.n_atoms
            if born:
                atoms = atoms.concat(births)
        fit = fluxes(atoms, bg, weights)
        atoms, bg, models = fit.atoms, fit.backgrounds, fit.models
        if cfg.refine and atoms.n_atoms and (born or rnd == 1):
            atoms, bg, models = refine_geometry(
                atoms,
                exposures,
                weights,
                backgrounds=bg,
                steps=cfg.refine_steps,
                motion=cfg.motion,
                shapes=cfg.shapes,
            )
            fit = fluxes(atoms, bg, weights)
            atoms, bg, models = fit.atoms, fit.backgrounds, fit.models
        collapsed = 0
        if cfg.shapes:
            atoms, collapsed = collapse(
                atoms, exposures, models, weights, k_sigma=cfg.k_sigma
            )
            if collapsed:
                fit = fluxes(atoms, bg, weights)
                atoms, bg, models = fit.atoms, fit.backgrounds, fit.models
        atoms, removed, min_surv = prune(atoms, exposures, weights, k_sigma=cfg.k_sigma)
        if removed:
            fit = fluxes(atoms, bg, weights)
            atoms, bg, models = fit.atoms, fit.backgrounds, fit.models
        if cfg.learn_kernel and rnd >= 2 and atoms.n_atoms:
            bg, models = fit_kernel(
                atoms, exposures, weights, backgrounds=bg, steps=cfg.kernel_steps
            )
            fit = fluxes(atoms, bg, weights)
            atoms, bg, models = fit.atoms, fit.backgrounds, fit.models
        history.append(
            {
                "round": rnd,
                "n_atoms": atoms.n_atoms,
                "n_points": int(atoms.is_point.sum()),
                "born": born,
                "removed": removed,
                "collapsed": collapsed,
                "peak_sqrt_lambda": peak,
                "min_surviving_sqrt_gain": min_surv,
                "chi2": _chi2(exposures, models, weights),
                "kkt": float(fit.kkt.max()) if fit.kkt.numel() else 0.0,
                "fluxes_converged": fit.converged,
            }
        )
        if born == 0 and removed == 0:
            if fit.converged:
                converged, reason = True, "criterion"
            else:
                reason = "fluxes_not_converged"
            if not cfg.learn_kernel or rnd >= 2:
                break
        if born and removed >= born and atoms.n_atoms == n_before:
            reason = "births_undone"
            break
    return SceneFit(atoms, bg, models, weights, converged, reason, history)
