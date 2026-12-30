"""Native per-pixel spectral operator on a B-spline in ``u = ln(λ/Å)``.

A rest-frame spectrum is a B-spline ``S(u) = Σ_j c_j B_j(u)`` on a clamped,
non-uniform knot vector. An observed pixel ``p`` with edges ``[a_p, b_p]`` and a
Gaussian line-spread function of width ``σ_p`` (in ``u``) records

``m_p = (1/Δ_p) ∫_{a_p}^{b_p} (G_{σ_p} ⊛ S)(u' − ζ) du' = ∫ K_p(u) S(u − ζ) du``

with ``K_p(u) = [Φ((b_p − u)/σ_p) − Φ((a_p − u)/σ_p)] / Δ_p``. On each knot span
``S`` is one polynomial, and ``K_p`` is a boxcar plus two Gaussian edge tails
whose repeated integrals are closed-form, so :func:`native_operator` integrates
``K_p · B_j`` span by span: by parts on spans at least σ/4 long, and by
Gauss–Legendre on shorter spans, where the kernel is smooth. The result is a
sparse ``P × N_c`` operator with one entry per pixel and basis function under
the pixel's support; nothing is resampled and knot-scale structure does not
alias.

Coordinates (``u``, knots, edges, ``σ_u``, rapidities ``ζ``) are float64: the
float32 spacing at ``u ≈ 9.7`` is about 286 m/s. Values follow the coefficient
dtype. Everything is batched torch; there are no Python loops over pixels.
MPS has no float64, so building is unsupported there until coordinates are
split into an int64 knot index and a float32 fraction; a float32
:class:`BandOperator` built elsewhere applies and transposes on MPS.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import warnings
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, overload

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from . import _native_kernels
from ._compile import compiled
from .device import _as_tensor, _scatter_reduce_int, _to
from .redshift import C_KM_S

OutsidePolicy = Literal["raise", "zero"]


def _require_float64(name: str, value: Tensor) -> None:
    if value.dtype != torch.float64:
        raise TypeError(f"{name} must be float64, got {value.dtype}")


def _as_coordinate(name: str, value: Tensor | float) -> Tensor:
    """Python numbers become float64; tensors must already be float64."""
    if not isinstance(value, Tensor):
        return torch.as_tensor(value, dtype=torch.float64)
    _require_float64(name, value)
    return value


def _require_degree(degree: int) -> int:
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError(f"degree must be an integer >= 1, got {degree!r}")
    return degree


def _require_continuous_curvature(knots: Tensor, degree: int) -> None:
    """Refuse a spline whose ``S''`` jumps (``degree < 3`` or a repeated knot)."""
    interior = knots[degree + 1 : knots.numel() - degree - 1]
    repeat = (
        int(torch.unique_consecutive(interior, return_counts=True)[1].max())
        if interior.numel()
        else 0
    )
    if degree < 3 or repeat > degree - 2:
        raise ValueError(
            "response_derivatives needs a continuous S'': degree >= 3 and no "
            f"interior knot repeated more than degree - 2 times (degree "
            f"{degree}, an interior knot repeated {repeat} times)"
        )


def _require_outside(outside: str) -> None:
    if outside not in ("raise", "zero"):
        raise ValueError(f"outside must be 'raise' or 'zero', got {outside!r}")


# --------------------------------------------------------------------------- knots


def knot_vector(
    windows: Sequence[tuple[float, float, float]],
    *,
    u_min: float,
    u_max: float,
    max_ratio: float = 2.0,
    degree: int = 3,
    max_spacing_kms: float | None = None,
) -> Tensor:
    """Clamped, graded B-spline knot vector in ``u = ln(λ/Å)``.

    Args:
        windows: ``(lambda_lo, lambda_hi, spacing_kms)`` triples in Å and km/s.
            Inside a window the target spacing is ``Δu = spacing_kms / c``.
            Windows may overlap; the finest spacing wins.
        u_min, u_max: knot-vector domain in ``u``. Every window lies inside it.
        max_ratio: bound on the ratio of neighbouring interval lengths (> 1).
        degree: spline degree; ``degree`` copies of each end knot are added.
        max_spacing_kms: global upper bound on the spacing, inside windows too:
            a window coarser than it is refined to it. Defaults to the
            coarsest window spacing; required when ``windows`` is empty.

    Returns:
        float64 knots of length ``n_intervals + 1 + 2 * degree``.

    The spacing field is ``H(u) = min(h_cap, min_w [h_w + L · dist(u, w)])`` with
    ``L = (r − 1)/(r + 1)``. Breakpoints are equal-mass points of ``∫ du / G``
    for the piecewise-linear interpolant ``G ≤ H`` (window edges are grid
    nodes), with the interval count rounded up. Each interval is
    ``Δ_k = α G(ξ_k)`` with ``α ≤ 1``; the ``L``-Lipschitz bound then gives
    ``Δ_{k+1}/Δ_k ≤ (1 + L)/(1 − L) = r``. No interval inside a window exceeds
    the window target; one straddling a window edge is at most
    ``target / (1 − L)``.
    Away from finer neighbours the spacing equals ``α`` times the target, with
    ``α ≥ 1 − 1/n_intervals``.
    """
    degree = _require_degree(degree)
    u_lo, u_hi = float(u_min), float(u_max)
    if not (math.isfinite(u_lo) and math.isfinite(u_hi) and u_lo < u_hi):
        raise ValueError("u_min and u_max must be finite with u_min < u_max")
    ratio = float(max_ratio)
    if not (math.isfinite(ratio) and ratio > 1.0):
        raise ValueError("max_ratio must be finite and > 1")

    starts: list[float] = []
    stops: list[float] = []
    spacings: list[float] = []
    for window in windows:
        if len(window) != 3:
            raise ValueError(
                f"each window is (lambda_lo, lambda_hi, spacing_kms), got {window!r}"
            )
        lam_lo, lam_hi, spacing = (float(item) for item in window)
        if not all(math.isfinite(v) for v in (lam_lo, lam_hi, spacing)):
            raise ValueError(f"window values must be finite, got {window!r}")
        if lam_lo <= 0.0 or not lam_lo < lam_hi:
            raise ValueError(f"window needs 0 < lambda_lo < lambda_hi, got {window!r}")
        if spacing <= 0.0:
            raise ValueError(f"window spacing_kms must be > 0, got {window!r}")
        a, b = math.log(lam_lo), math.log(lam_hi)
        if a < u_lo or b > u_hi:
            raise ValueError(
                f"window {window!r} spans u in [{a}, {b}], outside "
                f"[u_min, u_max] = [{u_lo}, {u_hi}]"
            )
        starts.append(a)
        stops.append(b)
        spacings.append(spacing / C_KM_S)

    if max_spacing_kms is None:
        if not spacings:
            raise ValueError("max_spacing_kms is required when windows is empty")
        cap = max(spacings)
    else:
        cap_kms = float(max_spacing_kms)
        if not (math.isfinite(cap_kms) and cap_kms > 0.0):
            raise ValueError("max_spacing_kms must be finite and > 0")
        cap = cap_kms / C_KM_S
    h_min = min([cap, *spacings])
    slope = (ratio - 1.0) / (ratio + 1.0)

    # Window edges are grid nodes, so the interpolant G never exceeds H.
    n_grid = max(1, math.ceil((u_hi - u_lo) / h_min))
    grid = torch.linspace(u_lo, u_hi, n_grid + 1, dtype=torch.float64)
    edges = torch.tensor(starts + stops, dtype=torch.float64)
    grid = torch.unique(torch.cat([grid, edges]))
    size = torch.full_like(grid, cap)
    if spacings:
        a_w = torch.tensor(starts, dtype=torch.float64)
        b_w = torch.tensor(stops, dtype=torch.float64)
        h_w = torch.tensor(spacings, dtype=torch.float64)
        dist = (a_w - grid[:, None]).clamp_min(0.0) + (grid[:, None] - b_w).clamp_min(
            0.0
        )
        size = torch.minimum(size, (h_w + slope * dist).amin(dim=1))

    # Exact ∫ du / G on each linear segment, and its inverse.
    seg = grid[1:] - grid[:-1]
    g0, g1 = size[:-1], size[1:]
    seg_slope = (g1 - g0) / seg
    flat = seg_slope == 0.0
    safe_slope = torch.where(flat, torch.ones_like(seg_slope), seg_slope)
    mass = torch.where(flat, seg / g0, torch.log(g1 / g0) / safe_slope)
    cumulative = torch.cat([torch.zeros(1, dtype=torch.float64), mass.cumsum(0)])
    total = float(cumulative[-1])
    n_intervals = max(1, math.ceil(total))
    targets = torch.arange(1, n_intervals, dtype=torch.float64) * (total / n_intervals)
    index = (torch.searchsorted(cumulative, targets, right=True) - 1).clamp(
        0, seg.numel() - 1
    )
    nu = targets - cumulative[index]
    s_i = seg_slope[index]
    flat_i = flat[index]
    safe_i = torch.where(flat_i, torch.ones_like(s_i), s_i)
    offset = torch.where(
        flat_i, g0[index] * nu, g0[index] * torch.expm1(s_i * nu) / safe_i
    )
    interior = grid[index] + offset
    breaks = torch.cat(
        [
            torch.tensor([u_lo], dtype=torch.float64),
            interior,
            torch.tensor([u_hi], dtype=torch.float64),
        ]
    )
    steps = breaks[1:] - breaks[:-1]
    if not bool((steps > 0.0).all()):
        raise RuntimeError("knot construction produced non-increasing breakpoints")
    if steps.numel() > 1:
        worst = float(
            torch.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:]).max()
        )
        # The bound is exact; the slack only absorbs float64 rounding of u.
        if worst > ratio * (1.0 + 1e-9):
            raise RuntimeError(
                f"knot construction violated max_ratio={ratio} (got {worst})"
            )
    return torch.cat(
        [
            torch.full((degree,), u_lo, dtype=torch.float64),
            breaks,
            torch.full((degree,), u_hi, dtype=torch.float64),
        ]
    )


def knot_breakpoints(knots: Tensor, *, degree: int = 3) -> Tensor:
    """Breakpoints ``knots[degree:-degree]`` (domain ends included) of clamped knots."""
    degree = _require_degree(degree)
    knots_t = _validate_knots(knots, degree)
    return knots_t[degree : knots_t.numel() - degree]


# --------------------------------------------------------------------------- basis


def _validate_knots(knots: Tensor, degree: int) -> Tensor:
    knots_t = torch.as_tensor(knots)
    _require_float64("knots", knots_t)
    if knots_t.ndim != 1 or knots_t.numel() < 2 * (degree + 1):
        raise ValueError(
            f"knots must be 1-D with at least {2 * (degree + 1)} entries for "
            f"degree {degree}"
        )
    if not bool(torch.isfinite(knots_t).all()):
        raise ValueError("knots must be finite")
    if not bool((knots_t[1:] >= knots_t[:-1]).all()):
        raise ValueError("knots must be non-decreasing")
    n_basis = knots_t.numel() - degree - 1
    # Multiplicity <= degree + 1 everywhere, and the first and last spans of
    # the domain are nonempty, so every u in the domain has a nonempty span.
    if not bool((knots_t[degree + 1 :] > knots_t[: -degree - 1]).all()):
        raise ValueError(f"knot multiplicity must not exceed degree + 1 = {degree + 1}")
    if not (
        bool(knots_t[degree] < knots_t[degree + 1])
        and bool(knots_t[n_basis - 1] < knots_t[n_basis])
    ):
        raise ValueError(
            "knots need nonempty first and last spans: "
            "knots[degree] < knots[degree + 1] and knots[-degree - 2] < knots[-degree - 1]"
        )
    return knots_t


def _safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """``numerator / denominator`` with 0 where the denominator is 0.

    A zero knot span only occurs for B-splines that vanish identically.
    """
    positive = denominator > 0.0
    safe = torch.where(positive, denominator, torch.ones_like(denominator))
    return torch.where(positive, numerator / safe, torch.zeros_like(numerator))


def _basis_levels(x: Tensor, span: Tensor, knots: Tensor, degree: int) -> list[Tensor]:
    """Nonzero basis values of degrees ``0..p`` on ``span`` at ``x``: ``[..., d + 1]``.

    ``span`` must be nonempty; ``x`` may lie on either end of it, where the
    span's own polynomial piece is evaluated (one-sided limits).
    """
    levels: list[Tensor] = [torch.ones_like(x).unsqueeze(-1)]
    left: list[Tensor] = [torch.zeros_like(x)]
    right: list[Tensor] = [torch.zeros_like(x)]
    for j in range(1, degree + 1):
        left.append(x - knots[span + 1 - j])
        right.append(knots[span + j] - x)
        prev = levels[-1]
        saved = torch.zeros_like(x)
        cols: list[Tensor] = []
        for r in range(j):
            temp = prev[..., r] / (right[r + 1] + left[j - r])
            cols.append(saved + right[r + 1] * temp)
            saved = left[j - r] * temp
        cols.append(saved)
        levels.append(torch.stack(cols, dim=-1))
    return levels


def _raise_derivative(
    values: Tensor, span: Tensor, knots: Tensor, start: int, degree: int
) -> Tensor:
    """Lift degree-``start`` values to degree-``degree`` derivatives of order ``degree − start``.

    ``d/du N_{i,d} = d [N_{i,d−1}/(t_{i+d} − t_i) − N_{i+1,d−1}/(t_{i+d+1} − t_{i+1})]``.
    """
    for d in range(start + 1, degree + 1):
        j = span.unsqueeze(-1) - d + torch.arange(d + 1, device=span.device)
        zero = torch.zeros_like(values[..., :1])
        from_left = torch.cat([zero, values], dim=-1)
        from_right = torch.cat([values, zero], dim=-1)
        values = d * (
            _safe_divide(from_left, knots[j + d] - knots[j])
            - _safe_divide(from_right, knots[j + d + 1] - knots[j + 1])
        )
    return values


def bspline_basis(
    u: Tensor,
    knots: Tensor,
    *,
    degree: int = 3,
    derivative: int = 0,
    outside: OutsidePolicy = "raise",
) -> tuple[Tensor, Tensor]:
    """Sparse local B-spline basis (or derivative) by Cox–de Boor recursion.

    Args:
        u: float64 coordinates of any shape ``[...]``.
        knots: non-decreasing float64 knot vector.
        degree: spline degree ``p``.
        derivative: derivative order, ``0 <= derivative <= p``; exact.
        outside: ``"raise"`` fails on finite ``u`` outside
            ``[knots[p], knots[-p-1]]``; ``"zero"`` returns zero values there
            (the caller's explicit mask). NaN raises under both policies.

    Returns:
        ``(index, value)``: int64 basis indices ``[..., p + 1]`` and float64
        values ``[..., p + 1]``; ``Σ value · c[index]`` is the spline.
        Differentiable with respect to ``u`` inside each knot span.
    """
    degree = _require_degree(degree)
    if (
        isinstance(derivative, bool)
        or not isinstance(derivative, int)
        or not 0 <= derivative <= degree
    ):
        raise ValueError(f"derivative must be an integer in [0, {degree}]")
    _require_outside(outside)
    u_t = torch.as_tensor(u)
    _require_float64("u", u_t)
    knots_t = _validate_knots(knots, degree).to(u_t.device)
    n_basis = knots_t.numel() - degree - 1
    lo, hi = knots_t[degree], knots_t[n_basis]
    if bool(torch.isnan(u_t).any()):
        raise ValueError("u contains NaN")
    inside = (u_t >= lo) & (u_t <= hi)
    if outside == "raise":
        if not bool(inside.all()):
            bad = u_t[~inside]
            raise ValueError(
                f"{bad.numel()} coordinate(s) outside the spline domain "
                f"[{float(lo)}, {float(hi)}] (first: {float(bad[0])}); "
                "pass outside='zero' to mask them explicitly"
            )
        u_eval = u_t
    else:
        u_eval = torch.where(inside, u_t, lo.expand_as(u_t))

    # The last nonempty span also owns the right domain end.
    span = torch.searchsorted(knots_t, u_eval.detach().contiguous(), right=True) - 1
    span = span.clamp(degree, n_basis - 1)
    levels = _basis_levels(u_eval, span, knots_t, degree)
    values = _raise_derivative(
        levels[degree - derivative], span, knots_t, degree - derivative, degree
    )
    index = span.unsqueeze(-1) - degree + torch.arange(degree + 1, device=u_t.device)
    if outside == "zero":
        values = torch.where(inside.unsqueeze(-1), values, torch.zeros_like(values))
    return index, values


def evaluate_spline(
    coefficients: Tensor,
    u: Tensor,
    knots: Tensor,
    *,
    degree: int = 3,
    derivative: int = 0,
    outside: OutsidePolicy = "raise",
) -> Tensor:
    """Evaluate ``Σ_j c_j B_j^{(derivative)}(u)``; ``[..., N_c] × [..., P] → [..., P]``.

    Leading dimensions broadcast. Coordinates are float64; the result has the
    coefficient dtype. Differentiable with respect to ``coefficients`` and,
    through the recursion, with respect to ``u``.
    """
    coeffs = torch.as_tensor(coefficients)
    if not coeffs.is_floating_point():
        raise TypeError("coefficients must be a floating-point tensor")
    u_t = torch.as_tensor(u)
    if coeffs.ndim < 1 or u_t.ndim < 1:
        raise ValueError("coefficients and u need a trailing axis")
    degree = _require_degree(degree)
    n_coeff = torch.as_tensor(knots).numel() - degree - 1
    if coeffs.shape[-1] != n_coeff:
        raise ValueError(
            f"coefficients have {coeffs.shape[-1]} entries; the knot vector "
            f"needs {n_coeff}"
        )
    index, basis = bspline_basis(
        u_t, knots, degree=degree, derivative=derivative, outside=outside
    )
    batch = torch.broadcast_shapes(coeffs.shape[:-1], u_t.shape[:-1])
    n_points = u_t.shape[-1]
    coeff_b = coeffs.expand(*batch, n_coeff)
    index_b = index.expand(*batch, n_points, degree + 1).reshape(*batch, -1)
    picked = torch.gather(coeff_b, -1, index_b).reshape(*batch, n_points, degree + 1)
    return (picked * basis.to(coeffs.dtype)).sum(dim=-1)


# ----------------------------------------------------------------- pixel response


@dataclass(frozen=True)
class PixelResponse:
    """LSF ⊗ pixel kernel ``K_p(u) = [Φ((b−u)/σ) − Φ((a−u)/σ)]/Δ`` per pixel.

    Attributes:
        lower, upper: float64 pixel edges ``[..., P]`` in the observed frame.
        sigma: float64 Gaussian LSF widths ``[..., P]``; 0 is the boxcar.
        mask: bool ``[..., P]``; True where the pixel is modelled. Masked pixels
            carry the edges and width of their spectrum's first unmasked pixel.
        n_sigma: the kernel is truncated to ``[a − n_sigma σ, b + n_sigma σ]``
            and renormalised to unit mass there.
    """

    lower: Tensor
    upper: Tensor
    sigma: Tensor
    mask: Tensor
    n_sigma: float


def sigma_u_from_wdisp(wdisp: Tensor | float, *, dloglam: float = 1.0e-4) -> Tensor:
    """Gaussian LSF width in ``u`` from SDSS ``WDISP``: ``wdisp · dloglam · ln 10``.

    SDSS/BOSS ``WDISP`` is the LSF σ in pixels of the coadd grid, whose spacing
    is ``dloglam = 1e-4`` in ``log10 λ``. Negative or non-finite values raise.
    """
    w = _as_coordinate("wdisp", wdisp)
    step = float(dloglam)
    if not (math.isfinite(step) and step > 0.0):
        raise ValueError("dloglam must be finite and > 0")
    if not bool((torch.isfinite(w) & (w >= 0.0)).all()):
        raise ValueError("wdisp must be finite and >= 0")
    return w * (step * math.log(10.0))


def pixel_response(
    u_edges: Tensor,
    sigma_u: Tensor | float,
    *,
    mask: Tensor | None = None,
    n_sigma: float = 6.0,
) -> PixelResponse:
    """Describe the LSF ⊗ pixel kernel of each pixel; no quadrature is built.

    Args:
        u_edges: float64 pixel edges ``[..., P + 1]`` in ``u``; pixel ``p``
            spans ``[u_edges[p], u_edges[p + 1]]``.
        sigma_u: float64 Gaussian LSF widths in ``u``, broadcastable to
            ``[..., P]``; ``0`` is the pure pixel boxcar.
        mask: optional bool ``[..., P]``, True for modelled pixels. Masked
            pixels may carry any edges and widths (padding of ragged batches);
            they are not modelled. Each spectrum needs one unmasked pixel.
        n_sigma: half-width of the truncated Gaussian in σ. The truncated
            kernel is renormalised to unit mass, which leaves a model error of
            at most ``2 j_1(n_sigma) σ/Δ`` of the input's range, with
            ``j_1(n) = φ(n) − n Φ(−n)``: 3.1e−10 σ/Δ at 6, 1.4e−5 σ/Δ at 4.

    Splines on a knot vector go through :func:`native_operator` or
    :func:`native_model`, which integrate the kernel in closed form.
    :func:`kernel_quadrature` gives nodes for other inputs.
    """
    width = float(n_sigma)
    if not (math.isfinite(width) and width > 0.0):
        raise ValueError("n_sigma must be finite and > 0")
    edges = torch.as_tensor(u_edges)
    _require_float64("u_edges", edges)
    if edges.ndim < 1 or edges.shape[-1] < 2:
        raise ValueError("u_edges needs at least two edges on its last axis")
    a, b = edges[..., :-1], edges[..., 1:]
    if mask is None:
        keep = torch.ones(a.shape, dtype=torch.bool, device=edges.device)
    else:
        keep_in = torch.as_tensor(mask, device=edges.device)
        if keep_in.dtype != torch.bool:
            raise TypeError(f"mask must be bool, got {keep_in.dtype}")
        try:
            keep = torch.broadcast_to(keep_in, a.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"mask shape {tuple(keep_in.shape)} does not broadcast to pixels "
                f"{tuple(a.shape)}"
            ) from exc
    if not bool(keep.any(dim=-1).all()):
        raise ValueError("every spectrum needs at least one unmasked pixel")
    good_edges = torch.isfinite(a) & torch.isfinite(b) & (b > a)
    if not bool((good_edges | ~keep).all()):
        raise ValueError(
            "unmasked pixels need finite edges with u_edges[p+1] > u_edges[p]"
        )
    sigma = _as_coordinate("sigma_u", sigma_u).to(edges.device)
    try:
        sigma = torch.broadcast_to(sigma, a.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"sigma_u shape {tuple(sigma.shape)} does not broadcast to pixels "
            f"{tuple(a.shape)}"
        ) from exc
    if not bool(((torch.isfinite(sigma) & (sigma >= 0.0)) | ~keep).all()):
        raise ValueError("sigma_u must be finite and >= 0 on unmasked pixels")

    # Masked pixels borrow the first unmasked pixel of their spectrum, so
    # every stored edge and width is finite.
    first = keep.to(torch.int32).argmax(dim=-1, keepdim=True)
    return PixelResponse(
        lower=torch.where(keep, a, a.gather(-1, first)),
        upper=torch.where(keep, b, b.gather(-1, first)),
        sigma=torch.where(keep, sigma, sigma.gather(-1, first)),
        mask=keep,
        n_sigma=width,
    )


# ----------------------------------------------------------- kernel quadrature

# Edge-transition panels of the kernel are at most this many σ wide.
_KERNEL_PANEL_SIGMA = 1.0


@dataclass(frozen=True)
class KernelQuadrature:
    """Nodes and weights for ``m_p ≈ Σ_q weight · f(node_u)`` (kernel panels only).

    Attributes:
        node_u: float64 observed-frame nodes ``[..., P, Q]``.
        weight: float64 weights ``[..., P, Q]``; each unmasked pixel sums to
            one and masked pixels are zero.
        valid: bool ``[..., P, Q]``; False on nodes of zero-width panels and of
            masked pixels, which carry zero weight.
        nodes_per_panel: Gauss–Legendre order of every panel.
    """

    node_u: Tensor
    weight: Tensor
    valid: Tensor
    nodes_per_panel: int


def kernel_quadrature(
    response: PixelResponse,
    *,
    nodes_per_panel: int = 4,
    max_panel_width: float | None = None,
) -> KernelQuadrature:
    """Gauss–Legendre quadrature of the kernel for inputs smooth on its panels.

    Args:
        response: the kernel, from :func:`pixel_response`.
        nodes_per_panel: Gauss–Legendre nodes per panel.
        max_panel_width: optional bound on the panel width, in ``u``.

    The support ``[a − nσ, b + nσ]`` is split at ``a + σ k`` and ``b + σ k``
    for ``k`` spaced at most one over ``[−n, n]`` (``n = response.n_sigma``),
    so each edge transition is resolved and ``Q`` does not depend on σ. At
    ``σ = 0`` the splits collapse onto the edges. Weights are normalised so
    each pixel sums to one, so a constant input is reproduced exactly.
    Gauss–Legendre with ``n`` nodes is exact for polynomial integrands of
    degree ``2n − 1``; the kernel is such a polynomial only at ``σ = 0``
    (constant on ``[a, b]``), so the boxcar of a polynomial of that degree is
    exact and ``σ > 0`` carries a quadrature error.

    An input with structure finer than the panels aliases. A B-spline with
    knots finer than the panels is such an input: use :func:`native_model`.
    """
    if not isinstance(response, PixelResponse):
        raise TypeError("response must be a PixelResponse")
    if (
        isinstance(nodes_per_panel, bool)
        or not isinstance(nodes_per_panel, int)
        or nodes_per_panel < 1
    ):
        raise ValueError("nodes_per_panel must be an integer >= 1")
    lower, upper, sigma, keep = (
        response.lower,
        response.upper,
        response.sigma,
        response.mask,
    )
    n_sigma = response.n_sigma
    device = lower.device
    if max_panel_width is None:
        splits = lower.new_empty(*lower.shape, 0)
    else:
        panel_cap = float(max_panel_width)
        if not (math.isfinite(panel_cap) and panel_cap > 0.0):
            raise ValueError("max_panel_width must be finite and > 0")
        lo, hi = lower - n_sigma * sigma, upper + n_sigma * sigma
        count = (torch.ceil((hi - lo) / panel_cap).to(torch.int64) - 1).clamp_min(0)
        k = torch.arange(1, int(count.max()) + 1, device=device)
        points = lo.unsqueeze(-1) + k * panel_cap
        splits = torch.where(k <= count.unsqueeze(-1), points, hi.unsqueeze(-1))

    gaussian = sigma > 0.0
    if bool(gaussian.any()):
        n_panels = math.ceil(2.0 * n_sigma / _KERNEL_PANEL_SIGMA)
        offsets = torch.linspace(
            -n_sigma, n_sigma, n_panels + 1, dtype=torch.float64, device=device
        )
    else:
        offsets = torch.zeros(1, dtype=torch.float64, device=device)
    a_, b_, s_ = lower.unsqueeze(-1), upper.unsqueeze(-1), sigma.unsqueeze(-1)
    bounds = torch.cat(
        [
            (a_ + s_ * offsets).expand(*splits.shape[:-1], -1),
            (b_ + s_ * offsets).expand(*splits.shape[:-1], -1),
            splits,
        ],
        dim=-1,
    )
    bounds = torch.sort(bounds, dim=-1).values
    left = bounds[..., :-1]
    width = bounds[..., 1:] - left

    x_gl, w_gl = np.polynomial.legendre.leggauss(nodes_per_panel)
    x_t = _as_tensor(x_gl, dtype=torch.float64, device=device)
    w_t = _as_tensor(w_gl, dtype=torch.float64, device=device)
    node = (left.unsqueeze(-1) + 0.5 * (x_t + 1.0) * width.unsqueeze(-1)).flatten(-2)
    base = (0.5 * w_t * width.unsqueeze(-1)).flatten(-2)

    safe = torch.where(gaussian, sigma, torch.ones_like(sigma)).unsqueeze(-1)
    centre = 0.5 * (a_ + b_)
    # Φ differences are evaluated on the side where both terms are small.
    smooth = torch.where(
        node < centre,
        torch.special.ndtr((node - a_) / safe) - torch.special.ndtr((node - b_) / safe),
        torch.special.ndtr((b_ - node) / safe) - torch.special.ndtr((a_ - node) / safe),
    )
    # σ = 0: every panel lies inside [a, b], where the boxcar is 1.
    kernel = torch.where(gaussian.unsqueeze(-1), smooth, torch.ones_like(smooth))
    weight = base * kernel / (b_ - a_)
    keep_ = keep.unsqueeze(-1)
    total = torch.where(keep_, weight.sum(dim=-1, keepdim=True), 1.0)
    weight = torch.where(keep_, weight / total, torch.zeros_like(weight))
    valid = (width > 0.0).unsqueeze(-1).expand(*width.shape, nodes_per_panel).flatten(
        -2
    ) & keep_
    return KernelQuadrature(
        node_u=node, weight=weight, valid=valid, nodes_per_panel=nodes_per_panel
    )


def apply_response(values_at_nodes: Tensor, quadrature: KernelQuadrature) -> Tensor:
    """Contract node values ``[..., P, Q]`` with quadrature weights → ``[..., P]``."""
    if not isinstance(quadrature, KernelQuadrature):
        raise TypeError("quadrature must be a KernelQuadrature")
    values = torch.as_tensor(values_at_nodes)
    if values.shape[-2:] != quadrature.weight.shape[-2:]:
        raise ValueError(
            f"values trailing shape {tuple(values.shape[-2:])} does not match "
            f"the quadrature {tuple(quadrature.weight.shape[-2:])}"
        )
    return (values * quadrature.weight.to(values.dtype)).sum(dim=-1)


# ------------------------------------------------------- closed-form operator

# j_k(y) underflows to zero for y beyond about 38.6; the clamp keeps y and its
# gradient finite when σ is subnormal.
_TAIL_Y_MAX = 40.0
# Pieces per chunk of the operator build; bounds peak memory, not the result.
_PIECE_CHUNK = 1 << 16
# Spans shorter than this many σ use Gauss–Legendre with _GAUSS_NODES nodes:
# by-parts cancellation grows as (σ/h)^p, about 1e−12 at h = σ/4, while six
# nodes are converged below it. test_native_operator_rules_agree checks both.
_BY_PARTS_SPAN_SIGMA = 0.25
_GAUSS_NODES = 6


def _tail_integrals(y: Tensor, order: int) -> list[Tensor]:
    """``[j_1(y), ..., j_order(y)]`` for ``y >= 0``.

    ``j_k(y) = ∫_y^∞ (t − y)^{k−1}/(k−1)! Φ(−t) dt`` (repeated integrals of the
    normal tail), from ``j_{−1} = φ``, ``j_0 = Φ(−y)`` and
    ``k j_k = j_{k−2} − y j_{k−1}`` (Abramowitz & Stegun 7.2.5 for ``i^k erfc``).
    """
    y = y.clamp(max=_TAIL_Y_MAX)
    prev2 = torch.exp(-0.5 * y * y) / math.sqrt(2.0 * math.pi)
    prev1 = torch.special.ndtr(-y)
    out: list[Tensor] = []
    for k in range(1, order + 1):
        prev2, prev1 = prev1, torch.addcmul(prev2, y, prev1, value=-1.0) * (1.0 / k)
        out.append(prev1)
    return out


def _span_power_basis(knots: Tensor, span: Tensor, degree: int) -> list[Tensor]:
    """``C[m][i, b]``: ``B_{s−p+b}(v) = Σ_m C[m][i, b] x^m`` on ``s = span[i]``.

    ``x = (v − t_s)/h_s`` and the spans are nonempty. The coefficients are
    scaled one-sided derivatives at the span start,
    ``C[m][i, b] = B^{(m)}(t_s^+) h_s^m / m!``, so ``x ∈ [0, 1]`` keeps them O(1).
    """
    p = degree
    start = knots[span]
    levels = _basis_levels(start, span, knots, p)
    h = knots[span + 1] - start
    return [
        _raise_derivative(levels[p - m], span, knots, p - m, p)
        * (h**m / math.factorial(m)).unsqueeze(-1)
        for m in range(p + 1)
    ]


_KNOT_TABLES: dict[int, tuple[weakref.ref, int, int, tuple]] = {}


def _knot_tables(knots: Tensor, degree: int) -> tuple[Tensor, Tensor, Tensor | None]:
    """The breakpoints, the span that starts at each and every span's power basis.

    Returns ``breaks``, ``break_span`` (knot index of the span starting at each
    breakpoint, the last copy of a repeated knot; the domain end, which
    starts none, is clamped to the last span) and ``table``
    ``[p + 1 (power), p + 1 (entry), n_breaks]``, :func:`_span_power_basis`
    of every ``break_span`` transposed, or ``None`` for knots with a gradient
    (the rows are then built by torch on the spans they reach). They depend
    on the knots alone, so they are kept while the knot tensor lives and is
    not modified in place: an operator rebuilt at each step of a fit
    computes them once. Nothing is kept under a ``torch.func`` transform or
    for an inference tensor, which has no version counter.
    """
    keep = not (
        knots.requires_grad
        or knots.is_inference()
        or torch._C._are_functorch_transforms_active()
    )
    key = id(knots)
    hit = _KNOT_TABLES.get(key) if keep else None
    if hit is not None and hit[0]() is knots and hit[1:3] == (knots._version, degree):
        return hit[3]
    n_basis = knots.numel() - degree - 1
    breaks = torch.unique_consecutive(knots[degree : n_basis + 1])
    break_span = (torch.searchsorted(knots, breaks, right=True) - 1).clamp(
        degree, n_basis - 1
    )
    table = None
    if not knots.requires_grad:
        table = torch.stack(
            [c.T for c in _span_power_basis(knots, break_span, degree)]
        ).contiguous()
    tables = (breaks, break_span, table)
    if keep:
        if hit is None or hit[0]() is not knots:
            weakref.finalize(knots, _KNOT_TABLES.pop, key, None)
        _KNOT_TABLES[key] = (weakref.ref(knots), knots._version, degree, tables)
    return tables


def _powers(x: Tensor, p: int) -> list[Tensor]:
    """``[x^0, x^1, ..., x^p]`` by repeated multiplication."""
    out = [torch.ones_like(x)]
    for _ in range(p):
        out.append(out[-1] * x)
    return out


@compiled
def _moments_by_parts(
    x0: Tensor,
    x1: Tensor,
    h: Tensor,
    v0: Tensor,
    v1: Tensor,
    e_a: Tensor,
    e_b: Tensor,
    s: Tensor,
    p: int,
) -> Tensor:
    """``μ_m = ∫_{v0}^{v1} Δ K(v) x^m dv`` in closed form, ``m = 0..p``.

    The piece lies on one side of each edge, so ``Δ K`` is the boxcar plus
    ``Σ_e s_e sgn(e − v) Φ(−|e − v|/σ)`` (``s_a = 1``, ``s_b = −1``). With
    ``P = x^m`` the tails integrate by parts to
    ``Σ_k (∓1)^k [P^{(k)} σ^{k+1} j_{k+1}(|e − v|/σ)]_{v0}^{v1}``. The terms are
    ``σ (σ/h)^k`` large and cancel, so this rule serves spans with ``h >= σ/4``.

    The side of each edge is decided by the piece's start ``v0``: pieces are
    cut at the edges and a tie puts the edge before a breakpoint, so a piece
    lies right of an edge iff it starts at or after it. That also holds for
    the zero-width piece ``[e, t]`` left when an edge falls exactly on a
    breakpoint ``t``, whose value is 0 but whose derivative in ``v0`` is
    ``−ΔK(e⁺)``: a midpoint test would put it right of the edge for the tails
    and outside the boxcar at once, and autograd would miss the boxcar.
    """
    dtype = v0.dtype
    safe = torch.where(s > 0.0, s, torch.ones_like(s))
    ratio = s / h
    ends = torch.stack([v0, v1], dim=-1)  # [M, end]
    xs = torch.stack([x0, x1], dim=-1)
    # c_k(end) = Σ_e s_e (−side_e)^k σ (σ/h)^k j_{k+1}(y_e(end)), side +1 left
    # of e; both edges at once on [M, edge, end].
    edges = torch.stack([e_a, e_b], dim=-1)
    side = torch.where(v0.unsqueeze(-1) < edges, 1.0, -1.0).to(dtype)
    y = (
        side.unsqueeze(-1)
        * (edges.unsqueeze(-1) - ends.unsqueeze(-2))
        / safe[:, None, None]
    )
    tails = _tail_integrals(y, p + 1)
    edge_sign = torch.tensor([1.0, -1.0], dtype=dtype, device=v0.device)
    factor = (edge_sign * s.unsqueeze(-1)).unsqueeze(-1)  # σ = 0 removes the tails
    step = (-side * ratio.unsqueeze(-1)).unsqueeze(-1)
    coef = []
    for k in range(p + 1):
        coef.append((factor * tails[k]).sum(dim=-2))
        factor = factor * step
    powers = _powers(xs, p)
    inside = ((v0 >= e_a) & (v0 < e_b)).to(dtype) * h
    out = []
    for m in range(p + 1):
        # d^k/dx^k x^m = m!/(m−k)! x^{m−k}.
        term = torch.zeros_like(ends)
        for k in range(m + 1):
            fall = math.factorial(m) / math.factorial(m - k)
            term = torch.addcmul(term, coef[k], powers[m - k], value=fall)
        box = inside * (powers[m][:, 1] * x1 - powers[m][:, 0] * x0) / (m + 1)
        out.append(term[:, 1] - term[:, 0] + box)
    return torch.stack(out, dim=-1)


def _moments_by_quadrature(
    x0: Tensor,
    x1: Tensor,
    h: Tensor,
    v0: Tensor,
    v1: Tensor,
    e_a: Tensor,
    e_b: Tensor,
    s: Tensor,
    p: int,
) -> Tensor:
    """Gauss–Legendre twin of :func:`_moments_by_parts` for spans with ``h < σ/4``.

    ``Δ K`` is analytic on the piece and varies on the scale ``σ > 4 L``, where
    _GAUSS_NODES nodes agree with 12 to 1e−13
    (test_native_operator_default_gauss_nodes_are_converged).
    """
    del h
    dtype = v0.dtype
    x_gl, w_gl = np.polynomial.legendre.leggauss(_GAUSS_NODES)
    t = _as_tensor(0.5 * (x_gl + 1.0), dtype=dtype, device=v0.device)
    w = _as_tensor(0.5 * w_gl, dtype=dtype, device=v0.device)
    node = v0.unsqueeze(-1) + t * (v1 - v0).unsqueeze(-1)  # [M, n]
    a_, b_, s_ = e_a.unsqueeze(-1), e_b.unsqueeze(-1), s.unsqueeze(-1)
    # Φ((v−a)/σ) − Φ((v−b)/σ), mirrored past the centre so both terms are small.
    mirror = torch.where(node < 0.5 * (a_ + b_), 1.0, -1.0).to(dtype)
    kernel = mirror * (
        torch.special.ndtr(mirror * (node - a_) / s_)
        - torch.special.ndtr(mirror * (node - b_) / s_)
    )
    weighted = w * (v1 - v0).unsqueeze(-1) * kernel
    x = x0.unsqueeze(-1) + t * (x1 - x0).unsqueeze(-1)
    return torch.stack([(weighted * xm).sum(-1) for xm in _powers(x, p)], dim=-1)


#: The derivatives in :attr:`BandOperator.response_values`, in order: along
#: ``ζ``, the stretch of each pixel's kernel (its boxcar and its LSF) about the
#: pixel's centre, and the LSF's log width ``ln σ``, then their second
#: derivatives.
RESPONSE_DERIVATIVES: tuple[tuple[str, ...], ...] = (
    ("zeta",),
    ("stretch",),
    ("log_sigma",),
    ("zeta", "zeta"),
    ("zeta", "stretch"),
    ("zeta", "log_sigma"),
    ("stretch", "stretch"),
    ("stretch", "log_sigma"),
    ("log_sigma", "log_sigma"),
)


@compiled
def _entry_terms(
    moments: Tensor,
    mass: Tensor,
    h: Tensor,
    xc: Tensor,
    s: Tensor,
    v0: Tensor,
    v1: Tensor,
    e_a: Tensor,
    e_b: Tensor,
    p: int,
    *,
    derivative: bool,
    response: bool,
) -> list[list[tuple[int, Tensor]]]:
    """Each output's entries in the pieces' power bases, ``[[(m, g_m), ...], ...]``.

    Entry ``b`` of output ``o`` on piece ``i`` is ``Σ g_m[i] C[m][i, b]`` over
    the terms of ``o`` (:func:`_span_power_basis`). Output 0 is the weight,
    ``g_m = μ_m`` over the kernel's mass ``mass``; with ``response`` the
    :data:`RESPONSE_DERIVATIVES` follow, the first being ``∂weight/∂ζ``,
    which ``derivative`` alone adds by itself.

    A pixel's model is ``m = ∫ K(w) S(c + w) dw``, ``K`` its kernel about its
    centre ``c``. ``ζ`` moves ``c`` by ``−1``; the stretch ``λ`` dilates
    ``K``, so ``m(λ) = ∫ K(w) S(c + λ w) dw``; the LSF's width obeys the heat
    equation, ``∂K/∂ln σ = σ² ∂²K/∂w²``, so ``∂m/∂ln σ = σ² ∫ K S''``. Every
    derivative is then ``∫ K w^k S^{(n)}``, ``n ≤ 4``. On a piece of
    ``S = Σ_m C_m x^m`` (``x = (v − t)/h``) with kernel moments ``μ``, it is a
    combination of ``m!/(m − n)! h^{−n} μ_{m−n}`` and ``xc``, ``c`` in the
    piece's ``x``, except ``∫ K S''''`` at ``p = 3``: ``S'''`` is constant on
    the piece, so that one is ``S''' [ΔK(v0) − ΔK(v1)]``. ``s`` is the row's
    ``σ``.
    """
    mu = (moments / mass.unsqueeze(-1)).unbind(-1)
    n_d = len(RESPONSE_DERIVATIVES) if response else int(derivative)
    terms: list[list[tuple[int, Tensor]]] = [
        [(m, mu[m]) for m in range(p + 1)],
        *([] for _ in range(n_d)),
    ]
    if n_d == 0:
        return terms
    inv_h = 1.0 / h
    inv_h2 = inv_h * inv_h
    s2 = s * s
    ends = None
    if response and p == 3:
        # ΔK at the piece's ends, mirrored past the pixel's centre for precision.
        safe = torch.where(s > 0.0, s, torch.ones_like(s))
        centre = 0.5 * (e_a + e_b)

        def kernel(v: Tensor) -> Tensor:
            side = torch.where(v < centre, 1.0, -1.0).to(v.dtype)
            return side * (
                torch.special.ndtr(side * (v - e_a) / safe)
                - torch.special.ndtr(side * (v - e_b) / safe)
            )

        ends = (kernel(v0) - kernel(v1)) / mass
    for m in range(1, p + 1):

        def add(o: int, g: Tensor, m: int = m) -> None:
            terms[o].append((m, g))

        add(1, -(m * inv_h) * mu[m - 1])
        if not response:
            continue
        add(2, m * (mu[m] - xc * mu[m - 1]))
        if m < 2:
            continue
        c2 = m * (m - 1)
        f2 = c2 * inv_h2 * mu[m - 2]
        add(3, s2 * f2)
        add(4, f2)
        add(5, -(c2 * inv_h) * (mu[m - 1] - xc * mu[m - 2]))
        add(7, c2 * (mu[m] - 2.0 * xc * mu[m - 1] + xc * xc * mu[m - 2]))
        g3 = f4 = None
        if m >= 3:
            c3 = c2 * (m - 2)
            add(6, -s2 * (c3 * inv_h2 * inv_h) * mu[m - 3])
            g3 = c3 * inv_h2 * (mu[m - 2] - xc * mu[m - 3])
        if m >= 4:
            f4 = (c2 * (m - 2) * (m - 3)) * inv_h2 * inv_h2 * mu[m - 4]
        elif ends is not None and m == p:
            f4 = c3 * inv_h2 * inv_h * ends  # c3 = p! at m = p = 3
        add(8, s2 * (2.0 * f2 if g3 is None else 2.0 * f2 + g3))
        add(9, s2 * (2.0 * f2 if f4 is None else 2.0 * f2 + s2 * f4))
    return terms


@compiled
def _contract_terms(
    terms: list[list[tuple[int, Tensor]]],
    power_basis: list[Tensor],
    local: Tensor,
    p: int,
) -> Tensor:
    """``entries[o, b, i] = Σ g_m[i] C[m][i, b]`` over the terms of output ``o``.

    ``terms`` from :func:`_entry_terms`; ``power_basis[m]`` is ``[p + 1,
    n_spans]``, gathered at each piece's span ``local``. Output-major, so each
    term is one multiply-add over ``[p + 1, M]`` and the coalescing one scatter.
    A separate kernel from :func:`_entry_terms`: compiled together, the terms
    would be recomputed for every entry they feed.
    """
    basis = [power_basis[m].index_select(1, local) for m in range(p + 1)]
    out = []
    for output in terms:
        (m0, g0), *rest = output
        acc = basis[m0] * g0
        for m, g in rest:
            acc = torch.addcmul(acc, basis[m], g)
        out.append(acc)
    return torch.stack(out)


def _group_by_response(
    other_batch: torch.Size, batch_shape: torch.Size, device: torch.device
) -> tuple[torch.Size, Tensor, int]:
    """Output batch, the permutation grouping it by response, copies per response."""
    try:
        batch = torch.broadcast_shapes(other_batch, batch_shape)
    except RuntimeError as exc:
        raise ValueError(
            f"batch shape {tuple(other_batch)} does not broadcast with the "
            f"operator batch shape {tuple(batch_shape)}"
        ) from exc
    n_resp = math.prod(batch_shape)
    rid = torch.arange(n_resp, device=device).reshape(batch_shape)
    rid = rid.expand(batch).reshape(-1)
    order = torch.argsort(rid, stable=True)
    return batch, order, rid.numel() // max(n_resp, 1)


@dataclass(frozen=True)
class NativeOperator:
    """Sparse ``m = W c`` from spline coefficients to pixels, for one ``ζ``.

    Attributes:
        row: int64 ``[nnz]`` flat pixel index into ``(*batch_shape, n_pixels)``,
            non-decreasing.
        column: int64 ``[nnz]`` coefficient index; contiguous within a row.
        weight: float64 ``[nnz]``; each covered pixel's row sums to one.
        covered: bool ``[*batch_shape, n_pixels]``; True where the pixel is
            modelled and its truncated support lies inside the knot domain.
            Under ``outside="zero"`` an uncovered pixel is attenuated.
        batch_shape: response batch shape.
        n_pixels: pixels per spectrum.
        n_coefficients: spline coefficients ``N_c``.
        zeta_derivative: float64 ``[nnz]`` ``∂weight/∂ζ`` on the same entries
            (``native_operator(..., return_derivative=True)``), else None.
    """

    row: Tensor
    column: Tensor
    weight: Tensor
    covered: Tensor
    batch_shape: torch.Size
    n_pixels: int
    n_coefficients: int
    zeta_derivative: Tensor | None = None

    def _grouping(self, other_batch: torch.Size) -> tuple[torch.Size, Tensor, int]:
        """Output batch, the permutation grouping it by response, copies per response."""
        return _group_by_response(other_batch, self.batch_shape, self.row.device)

    def apply(self, coefficients: Tensor) -> Tensor:
        """``[..., N_c] → [..., P]``; batch dimensions broadcast with the operator's."""
        return self._apply(coefficients, self.weight)

    def apply_zeta_derivative(self, coefficients: Tensor) -> Tensor:
        """``∂(W c)/∂ζ`` ``[..., P]`` (needs ``return_derivative=True``)."""
        if self.zeta_derivative is None:
            raise ValueError("build the operator with return_derivative=True")
        return self._apply(coefficients, self.zeta_derivative)

    def _apply(self, coefficients: Tensor, weight: Tensor) -> Tensor:
        coeffs = torch.as_tensor(coefficients)
        if not coeffs.is_floating_point():
            raise TypeError("coefficients must be a floating-point tensor")
        if coeffs.ndim < 1 or coeffs.shape[-1] != self.n_coefficients:
            raise ValueError(
                f"coefficients need a trailing axis of {self.n_coefficients}, "
                f"got shape {tuple(coeffs.shape)}"
            )
        batch, order, copies = self._grouping(coeffs.shape[:-1])
        n_resp, n_pix = math.prod(self.batch_shape), self.n_pixels
        grouped = coeffs.expand(*batch, self.n_coefficients).reshape(
            -1, self.n_coefficients
        )[order]
        grouped = grouped.reshape(n_resp, copies, self.n_coefficients)
        picked = grouped[self.row // n_pix, :, self.column]  # [nnz, copies]
        terms = picked * weight.to(coeffs.dtype).unsqueeze(-1)
        out = terms.new_zeros(n_resp * n_pix, copies).index_add(0, self.row, terms)
        out = out.reshape(n_resp, n_pix, copies).transpose(1, 2).reshape(-1, n_pix)
        result = torch.empty_like(out)
        result[order] = out
        return result.reshape(*batch, n_pix)

    def adjoint(self, values: Tensor) -> Tensor:
        """Transpose: ``[..., P] → [..., N_c]``; ``<W c, y> = <c, Wᵀ y>``."""
        vals = torch.as_tensor(values)
        if not vals.is_floating_point():
            raise TypeError("values must be a floating-point tensor")
        if vals.ndim < 1 or vals.shape[-1] != self.n_pixels:
            raise ValueError(
                f"values need a trailing axis of {self.n_pixels}, "
                f"got shape {tuple(vals.shape)}"
            )
        batch, order, copies = self._grouping(vals.shape[:-1])
        n_resp, n_pix, n_c = (
            math.prod(self.batch_shape),
            self.n_pixels,
            self.n_coefficients,
        )
        grouped = vals.expand(*batch, n_pix).reshape(-1, n_pix)[order]
        grouped = grouped.reshape(n_resp, copies, n_pix)
        resp = self.row // n_pix
        picked = grouped[resp, :, self.row % n_pix]
        terms = picked * self.weight.to(vals.dtype).unsqueeze(-1)
        target = resp * n_c + self.column
        out = terms.new_zeros(n_resp * n_c, copies).index_add(0, target, terms)
        out = out.reshape(n_resp, n_c, copies).transpose(1, 2).reshape(-1, n_c)
        result = torch.empty_like(out)
        result[order] = out
        return result.reshape(*batch, n_c)


# ------------------------------------------------------------- band layout

OperatorLayout = Literal["coo", "band"]
AdjointMethod = Literal["auto", "jloop", "gather", "scatter"]
_ADJOINT_METHODS = ("auto", "jloop", "gather", "scatter")
# start and width are int32; columns beyond it are refused.
_INT32_COLUMNS = 1 << 31
# One-column band kernels work on row chunks of about this many elements,
# so their temporaries stay cache-sized: on 32 BOSS-like coadds (148k rows,
# w = 87, 4 CPU threads) the apply drops from 23 ms unchunked to 3.5 ms and
# the adjoint from 78 to 36 ms. Results do not depend on it.
_BAND_CHUNK = 1 << 20
# Elements that one step of the output-stationary adjoint reads at once. It runs on a
# GPU, where a step costs its launches whatever its size.
_GATHER_CHUNK = 1 << 24


@dataclass(frozen=True)
class _BandIndex:
    """Per-call index of a band: row ``r`` covers columns ``start[r] + [0, w)``.

    Columns run over padded blocks of ``stride = N_c + w`` per group (the
    last ``w`` are zero), so no window leaves its block:
    ``base[r] = group(r) · stride + start[r]``. ``increasing[g]`` is the
    build-time flag of :class:`BandOperator`.
    """

    start: Tensor
    width: Tensor
    base: Tensor
    n_pix: int
    stride: int
    n_groups: int
    increasing: Tensor


def _strictly_increasing(
    start: Tensor, width: Tensor, n_groups: int, n_pix: int
) -> Tensor:
    """bool ``[G]``: the starts of each group's nonempty rows strictly increase."""
    nonempty = (width > 0).nonzero().squeeze(-1)
    group = nonempty // n_pix
    step = start[nonempty]
    bad = (group[1:] == group[:-1]) & (step[1:] <= step[:-1])
    increasing = torch.ones(n_groups, dtype=torch.bool, device=start.device)
    increasing[group[1:][bad]] = False
    return increasing


def _band_gather(values: Tensor, coefficients: Tensor, base: Tensor) -> Tensor:
    """``out[r] = Σ_j values[r, j] · coefficients[base[r] + j]``; ``[R, k]``.

    ``base + w ≤ len(coefficients)``. One column: each row chunk gathers its
    windows from an ``unfold`` view and contracts them. Several: a loop over
    ``j`` with shifted views.
    """
    n_rows, width = values.shape
    n, k = coefficients.shape
    out = coefficients.new_zeros(n_rows, k)
    if width == 0:
        return out
    if k > 1:
        for j in range(width):
            column = values[:, j : j + 1].to(coefficients.dtype)
            shifted = coefficients.narrow(0, j, n - j)
            out.addcmul_(column, shifted.index_select(0, base))
        return out
    windows = coefficients[:, 0].unfold(0, width, 1)  # [n − w + 1, w], a view
    step = max(1, _BAND_CHUNK // width)
    for r0 in range(0, n_rows, step):
        rows = slice(r0, r0 + step)
        picked = windows.index_select(0, base[rows])
        out[rows, 0] = (picked * values[rows].to(coefficients.dtype)).sum(-1)
    return out


def _band_outer(rows: Tensor, columns: Tensor, base: Tensor, width: int) -> Tensor:
    """``out[r, j] = Σ_k rows[r, k] · columns[base[r] + j, k]``; ``[R, w]``."""
    n = columns.shape[0]
    parts = [
        (rows * columns.narrow(0, j, n - j).index_select(0, base)).sum(-1)
        for j in range(width)
    ]
    if not parts:
        return rows.new_zeros(rows.shape[0], 0)
    return torch.stack(parts, dim=-1)


def _window_reduce(x: Tensor, width: int, op, fill: int) -> Tensor:
    """``out[:, c] = op(x[:, c − width + 1 : c + 1])`` (``fill`` before column 0).

    Doubling (a sparse table): ``⌊log2 width⌋ + 1`` passes over ``x``.
    """
    n = x.shape[-1]
    t = torch.cat([x.new_full((x.shape[0], width - 1), fill), x], dim=-1)
    span = 1
    while 2 * span <= width:
        t = op(t[:, :-span], t[:, span:])
        span *= 2
    return op(t[:, :n], t[:, width - span : width - span + n])


def _band_adjoint_jloop(values: Tensor, rhs: Tensor, index: _BandIndex) -> Tensor:
    """Per-group ``Wᵀ y`` ``[G · stride, k]``: one ``index_add_`` per band column.

    Where a group's starts strictly increase over its nonempty rows, launch
    ``j`` writes each output at most once with a nonzero, so it is
    order-free (deterministic) on every device.
    """
    n, k = index.n_groups * index.stride, rhs.shape[1]
    n_rows, width = values.shape
    out = rhs.new_zeros(n, k)
    if k > 1:
        for j in range(width):
            column = values[:, j : j + 1].to(rhs.dtype)
            out.narrow(0, j, n - j).index_add_(0, index.base, column * rhs)
        return out
    flat = out[:, 0]
    step = max(1, _BAND_CHUNK // max(width, 1))
    for r0 in range(0, n_rows, step):
        rows = slice(r0, r0 + step)
        base = index.base[rows]
        terms = (values[rows].to(rhs.dtype) * rhs[rows]).T.contiguous()  # [w, rows]
        for j in range(width):
            flat.narrow(0, j, n - j).index_add_(0, base, terms[j])
    return out


def _band_adjoint_gather(
    values: Tensor, rhs: Tensor, index: _BandIndex, groups: Tensor
) -> tuple[Tensor, Tensor]:
    """Output-stationary ``Wᵀ y`` for the selected groups: ``(target, value)``.

    Output column ``c`` of group ``g`` sums the rows ``r ∈ [r_lo, r_hi]``, the
    first and last nonempty rows of ``g`` whose window ``[start, start + w)``
    holds ``c``, masked to ``0 <= c − start_r < w``. Each output is written by
    one lane in fixed row order, so the result is deterministic on every
    device, and the row range is exact when starts step backward. A step takes as
    many rows of every output as :data:`_GATHER_CHUNK` holds.
    """
    n_rows, width = values.shape
    stride, device = index.stride, values.device
    pick = groups.nonzero().squeeze(-1)
    compact = torch.cumsum(groups.to(torch.int64), 0) - 1
    group = torch.arange(n_rows, device=device) // index.n_pix
    rows = ((index.width > 0) & groups[group]).nonzero().squeeze(-1)
    key = compact[group[rows]] * stride + index.start[rows]
    size = pick.numel() * stride
    first = torch.full((size,), n_rows, dtype=torch.int64, device=device)
    first = _scatter_reduce_int(first, 0, key, rows, "amin")
    last = torch.full((size,), -1, dtype=torch.int64, device=device)
    last = _scatter_reduce_int(last, 0, key, rows, "amax")
    r_lo = _window_reduce(first.view(-1, stride), width, torch.minimum, n_rows)
    r_hi = _window_reduce(last.view(-1, stride), width, torch.maximum, -1)
    local = (r_hi.reshape(-1) >= 0).nonzero().squeeze(-1)
    lo, hi = r_lo.reshape(-1)[local], r_hi.reshape(-1)[local]
    column = local % stride
    target = pick[local // stride] * stride + column
    acc = rhs.new_zeros(local.numel(), rhs.shape[1])
    if local.numel() == 0:
        return target, acc
    flat = values.reshape(-1)
    lo, hi, column = lo[:, None], hi[:, None], column[:, None]
    most = int((hi - lo).max()) + 1
    step = max(1, _GATHER_CHUNK // max(acc.numel(), 1))
    for i in range(0, most, step):
        at = lo + torch.arange(i, min(i + step, most), device=device)
        row = torch.minimum(at, hi)
        offset = column - index.start[row]
        ok = (at <= hi) & (offset >= 0) & (offset < width)
        picked = flat[row * width + offset.clamp(0, width - 1)].to(rhs.dtype)
        picked = torch.where(ok, picked, 0.0)
        acc += torch.einsum("cr,crk->ck", picked, rhs[row])
    return target, acc


def _band_adjoint(
    values: Tensor, rhs: Tensor, index: _BandIndex, method: str
) -> Tensor:
    """Per-group ``Wᵀ y``: ``[R, k] → [G · stride, k]`` by ``method``."""
    n_out = index.n_groups * index.stride
    if values.shape[1] == 0:
        return rhs.new_zeros(n_out, rhs.shape[1])
    if method == "scatter":
        offsets = torch.arange(values.shape[1], device=values.device)
        target = (index.base.unsqueeze(-1) + offsets).reshape(-1)
        terms = values.to(rhs.dtype).unsqueeze(-1) * rhs.unsqueeze(1)
        out = rhs.new_zeros(n_out, rhs.shape[1])
        return out.index_add_(0, target, terms.reshape(-1, rhs.shape[1]))
    if method == "jloop":
        return _band_adjoint_jloop(values, rhs, index)
    increasing = index.increasing.reshape(-1)
    if method == "gather":
        groups = torch.ones_like(increasing)
    else:  # auto: j-loop where the flag holds, gather elsewhere
        if bool(increasing.all()):
            return _band_adjoint_jloop(values, rhs, index)
        groups = ~increasing
    if bool(groups.all()):
        out = rhs.new_zeros(n_out, rhs.shape[1])
    else:
        # Rows of gathered groups add exact zeros in the j-loop.
        row_group = torch.arange(values.shape[0], device=values.device) // index.n_pix
        keep = (~groups[row_group]).unsqueeze(-1)
        out = _band_adjoint_jloop(
            values, torch.where(keep, rhs, torch.zeros_like(rhs)), index
        )
    target, acc = _band_adjoint_gather(values, rhs, index, groups)
    out[target] = acc
    return out


def _native_apply(
    op: BandOperator, coeffs: Tensor, values: Tensor, batch: torch.Size
) -> Tensor | None:
    """``BandOperator._apply`` by the run-time C kernel ``band``, or ``None``.

    The same sums in the same order, read through the coefficients' strides
    (``[copies, groups, N_c]``, a group stride of 0 when they are shared) and
    written as ``[copies, rows]``, so the torch path's padding, grouping and
    per-slot passes go. ``None`` off the CPU, for dtypes other than float64,
    when a gradient is needed, under a ``torch.func`` transform, or without
    the kernel.
    """
    if (
        values.device.type != "cpu"
        or values.dtype != torch.float64
        or coeffs.dtype != torch.float64
        or (torch.is_grad_enabled() and (values.requires_grad or coeffs.requires_grad))
        or torch._C._are_functorch_transforms_active()
    ):
        return None
    lib = _native_kernels.library("band")
    if lib is None:
        return None
    n_c, n_pix = op.n_coefficients, op.n_pixels
    n_groups = math.prod(op.batch_shape)
    n_m = math.prod(batch) // max(n_groups, 1)
    block = coeffs.expand(*batch, n_c).reshape(n_m, n_groups, n_c)
    if block.stride(-1) != 1:
        block = block.contiguous()
    values = values.contiguous()
    start = op.start.contiguous()
    n_rows, w = values.shape
    out = values.new_empty(n_m, n_rows)
    ptr, i64 = ctypes.c_void_p, ctypes.c_int64

    def rows(r0: int, r1: int) -> None:
        failed = lib.band_apply(
            i64(r0), i64(r1), i64(n_rows), i64(n_pix), ptr(values.data_ptr()),
            i64(w), ptr(start.data_ptr()), ptr(block.data_ptr()), i64(n_c),
            i64(n_m), i64(block.stride(0)), i64(block.stride(1)),
            ptr(out.data_ptr()),
        )  # fmt: skip
        if failed:
            raise MemoryError("band_apply")

    grain = max(256, 65536 // max(n_m * w, 1))
    _native_kernels.parallel_rows(rows, n_rows, grain=grain)
    return out.reshape(*batch, n_pix)


def _resolve_method(method: str, device: torch.device) -> str:
    """``auto`` is the j-loop on CPU, whose ``index_add_`` runs in index order
    and so is deterministic on every spectrum; atomics elsewhere need the flag.
    """
    return "jloop" if method == "auto" and device.type == "cpu" else method


class _BandApply(torch.autograd.Function):
    """``W c`` with padded ``c``: ``[stride, k]`` (shared) or ``[G · stride, k]``."""

    @staticmethod
    def forward(ctx, values, coefficients, index, shared):  # type: ignore[override]
        ctx.save_for_backward(values, coefficients)
        ctx.index, ctx.shared = index, shared
        base = index.start if shared else index.base
        return _band_gather(values, coefficients, base)

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        values, coefficients = ctx.saved_tensors
        index, shared = ctx.index, ctx.shared
        g_values = g_coeffs = None
        if ctx.needs_input_grad[1]:
            method = _resolve_method("auto", values.device)
            g_coeffs = _BandAdjoint.apply(values, grad, index, shared, method)
        if ctx.needs_input_grad[0]:
            base = index.start if shared else index.base
            g_values = _band_outer(grad, coefficients, base, values.shape[1])
            g_values = g_values.to(values.dtype)
        return g_values, g_coeffs, None, None


class _BandAdjoint(torch.autograd.Function):
    """Padded ``Wᵀ y`` with ``y [R, k]``: ``[stride, k]`` (shared) or per group."""

    @staticmethod
    def forward(ctx, values, rhs, index, shared, method):  # type: ignore[override]
        ctx.save_for_backward(values, rhs)
        ctx.index, ctx.shared = index, shared
        out = _band_adjoint(values, rhs, index, method)
        if shared:
            out = out.view(index.n_groups, index.stride, -1).sum(0)
        return out

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        values, rhs = ctx.saved_tensors
        index, shared = ctx.index, ctx.shared
        g_values = g_rhs = None
        if ctx.needs_input_grad[1]:
            g_rhs = _BandApply.apply(values, grad, index, shared)
        if ctx.needs_input_grad[0]:
            base = index.start if shared else index.base
            g_values = _band_outer(rhs, grad, base, values.shape[1])
            g_values = g_values.to(values.dtype)
        return g_values, g_rhs, None, None, None


@dataclass(frozen=True)
class BandOperator:
    """Banded ``m = W c``: row ``r`` holds columns ``start[r] … start[r] + w − 1``.

    The same operator as :class:`NativeOperator` (``native_operator(...,
    layout="band")``), stored densely per row: ``W[r, start[r] + j] =
    values[r, j]``, zero elsewhere. ``w`` is the widest row of the build, so
    memory is ``R · w`` values plus two int32 per row, and no transpose is
    kept: the adjoint runs on the band.

    Attributes:
        values: ``[R, w]`` with ``R = prod(batch_shape) · n_pixels``, float64
            from the build (cast with :meth:`to`). Row ``r`` holds its
            ``width[r]`` entries first, in column order, then zeros; entry for
            entry the values of the COO layout.
        start: int32 ``[R]``, each row's first column (0 for rows without
            entries). A window may run past ``N_c``; those slots are zero.
        width: int32 ``[R]``, entries per row (the COO row length); at most
            ``w``, and equal to :func:`band_width_bound` at the build's ``ζ``.
        covered: as :class:`NativeOperator`.
        batch_shape, n_pixels, n_coefficients: as :class:`NativeOperator`.
        row_offsets: int64 ``[G + 1]``; rows ``row_offsets[g] …
            row_offsets[g + 1] − 1`` belong to spectrum ``g`` of the flattened
            batch (``G = prod(batch_shape)``).
        strictly_increasing: bool ``[*batch_shape]``; True where the starts of
            a spectrum's nonempty rows strictly increase, so the j-loop adjoint
            is deterministic on it.
        zeta_values: ``∂values/∂ζ`` on the same layout
            (``return_derivative=True``), else None.
        response_values: ``[9, R, w]``, the derivatives of ``values`` in
            :data:`RESPONSE_DERIVATIVES` order (``response_derivatives=True``),
            else None.

    ``apply`` and ``adjoint`` are differentiable in their input and in the
    values, deterministic except ``adjoint(method="scatter")``, and run in
    the input dtype, so a float32 band built on CPU runs on MPS. ``apply``
    multiplies a row's padding slots (zero values) by the coefficients there,
    so, unlike the COO layout, a non-finite coefficient inside a row's window
    but outside its entries propagates to that pixel. ``adjoint`` ignores
    ``y`` on rows without entries (masked pixels), as the COO layout does.
    """

    values: Tensor
    start: Tensor
    width: Tensor
    covered: Tensor
    batch_shape: torch.Size
    n_pixels: int
    n_coefficients: int
    row_offsets: Tensor
    strictly_increasing: Tensor
    zeta_values: Tensor | None = None
    response_values: Tensor | None = None

    @property
    def band_width(self) -> int:
        """``w``, the stored columns per row."""
        return int(self.values.shape[-1])

    @property
    def nbytes(self) -> int:
        """Bytes of ``values``, ``zeta_values``, ``response_values``,
        ``start`` and ``width``."""
        parts = (
            self.values,
            self.zeta_values,
            self.response_values,
            self.start,
            self.width,
        )
        return sum(t.numel() * t.element_size() for t in parts if t is not None)

    def _index(self) -> _BandIndex:
        start = self.start.to(torch.int64)
        stride = self.n_coefficients + self.band_width
        group = torch.arange(start.numel(), device=start.device) // self.n_pixels
        return _BandIndex(
            start=start,
            width=self.width,
            base=group * stride + start,
            n_pix=self.n_pixels,
            stride=stride,
            n_groups=math.prod(self.batch_shape),
            increasing=self.strictly_increasing,
        )

    def apply(self, coefficients: Tensor) -> Tensor:
        """``[..., N_c] → [..., P]``; batch dimensions broadcast as in ``NativeOperator``.

        Coefficients shared by every spectrum (no operator batch dimension)
        are gathered in place, without a per-spectrum copy.
        """
        return self._apply(coefficients, self.values)

    def apply_zeta_derivative(self, coefficients: Tensor) -> Tensor:
        """``∂(W c)/∂ζ`` ``[..., P]`` (needs ``return_derivative=True``)."""
        if self.zeta_values is None:
            raise ValueError("build the operator with return_derivative=True")
        return self._apply(coefficients, self.zeta_values)

    def apply_response_derivatives(self, coefficients: Tensor) -> Tensor:
        """The :data:`RESPONSE_DERIVATIVES` of ``W c``, ``[..., 9, P]`` (needs
        ``response_derivatives=True``)."""
        if self.response_values is None:
            raise ValueError("build the operator with response_derivatives=True")
        return torch.stack(
            [self._apply(coefficients, v) for v in self.response_values.unbind(0)],
            dim=-2,
        )

    def _apply(self, coefficients: Tensor, values: Tensor) -> Tensor:
        coeffs = torch.as_tensor(coefficients)
        if not coeffs.is_floating_point():
            raise TypeError("coefficients must be a floating-point tensor")
        n_c, n_pix, pad = self.n_coefficients, self.n_pixels, self.band_width
        if coeffs.ndim < 1 or coeffs.shape[-1] != n_c:
            raise ValueError(
                f"coefficients need a trailing axis of {n_c}, "
                f"got shape {tuple(coeffs.shape)}"
            )
        batch, order, copies = _group_by_response(
            coeffs.shape[:-1], self.batch_shape, values.device
        )
        native = _native_apply(self, coeffs, values, batch)
        if native is not None:
            return native
        index = self._index()
        n_op = len(self.batch_shape)
        if n_op == 0 or all(size == 1 for size in coeffs.shape[:-1][-n_op:]):
            # Shared coefficients: c [N_c + w, L], gathered at start + j.
            shared = torch.nn.functional.pad(coeffs.reshape(-1, n_c), (0, pad))
            out = _BandApply.apply(values, shared.T.contiguous(), index, True)
            lead = batch[: len(batch) - n_op]
            return out.T.reshape(*lead, *self.batch_shape, n_pix)
        n_resp = index.n_groups
        grouped = coeffs.expand(*batch, n_c).reshape(-1, n_c)[order]
        grouped = torch.nn.functional.pad(grouped, (0, pad))
        grouped = grouped.reshape(n_resp, copies, n_c + pad).transpose(1, 2)
        out = _BandApply.apply(values, grouped.reshape(-1, copies), index, False)
        out = out.reshape(n_resp, n_pix, copies).transpose(1, 2).reshape(-1, n_pix)
        result = torch.empty_like(out)
        result[order] = out
        return result.reshape(*batch, n_pix)

    def adjoint(
        self,
        values: Tensor,
        *,
        per_group: bool = False,
        method: AdjointMethod = "auto",
    ) -> Tensor:
        """Transpose ``[..., P] → [..., N_c]``; ``<W c, y> = <c, Wᵀ y>``.

        Args:
            values: ``[..., P]``; batch dimensions broadcast with the
                operator's.
            per_group: keep one output per spectrum, ``[*batch, N_c]`` as
                ``NativeOperator.adjoint``. By default the per-spectrum
                outputs are summed over the operator's batch dimensions (the
                trailing ``len(batch_shape)`` of the broadcast batch), in a
                fixed order: ``[*lead, N_c]``.
            method: ``"jloop"`` (one ``index_add_`` per band column, order-free
                on spectra flagged ``strictly_increasing``), ``"gather"`` (each
                output sums its row range; deterministic everywhere),
                ``"scatter"`` (one flat ``index_add_``, the reference; atomic
                and not deterministic on CUDA), or ``"auto"`` (the j-loop on
                flagged spectra and gather on the rest; the j-loop throughout
                on CPU, where ``index_add_`` runs in index order).
        """
        if method not in _ADJOINT_METHODS:
            raise ValueError(
                f"method must be one of {_ADJOINT_METHODS}, got {method!r}"
            )
        vals = torch.as_tensor(values)
        if not vals.is_floating_point():
            raise TypeError("values must be a floating-point tensor")
        n_c, n_pix = self.n_coefficients, self.n_pixels
        if vals.ndim < 1 or vals.shape[-1] != n_pix:
            raise ValueError(
                f"values need a trailing axis of {n_pix}, got shape {tuple(vals.shape)}"
            )
        batch, order, copies = _group_by_response(
            vals.shape[:-1], self.batch_shape, self.values.device
        )
        index = self._index()
        n_resp, stride = index.n_groups, index.stride
        grouped = vals.expand(*batch, n_pix).reshape(-1, n_pix)[order]
        rhs = grouped.reshape(n_resp, copies, n_pix).transpose(1, 2).reshape(-1, copies)
        # Rows without entries (masked pixels) take no part, as in COO: a
        # non-finite y there must not reach the output through 0 · y.
        rhs = torch.where((self.width > 0).unsqueeze(-1), rhs, 0.0)
        resolved = _resolve_method(method, self.values.device)
        out = _BandAdjoint.apply(self.values, rhs, index, False, resolved)
        out = out.reshape(n_resp, stride, copies)[:, :n_c].transpose(1, 2)
        out = out.reshape(-1, n_c)
        result = torch.empty_like(out)
        result[order] = out
        result = result.reshape(*batch, n_c)
        if per_group:
            return result
        lead = batch[: len(batch) - len(self.batch_shape)]
        return result.reshape(*lead, -1, n_c).sum(dim=-2)

    def keep_rows(self, keep: Tensor) -> BandOperator:
        """Drop the rows where ``keep`` (bool ``[*batch_shape, P]``) is False.

        Their values become zero and their width 0, as a caller that models
        only some pixels would drop them from the COO entries; ``covered`` is
        unchanged. ``strictly_increasing`` is recomputed over the rows kept,
        so dropping attenuated pixels at a domain end, whose clipped supports
        share a start, restores the j-loop there.
        """
        keep_t = torch.as_tensor(keep, device=self.values.device)
        if keep_t.dtype != torch.bool:
            raise TypeError(f"keep must be bool, got {keep_t.dtype}")
        shape = (*self.batch_shape, self.n_pixels)
        if tuple(keep_t.shape) != shape:
            raise ValueError(f"keep must have shape {shape}, got {tuple(keep_t.shape)}")
        rows = keep_t.reshape(-1)
        width = torch.where(rows, self.width, 0)
        zeta, resp = self.zeta_values, self.response_values
        return replace(
            self,
            values=torch.where(rows.unsqueeze(-1), self.values, 0.0),
            zeta_values=None
            if zeta is None
            else torch.where(rows.unsqueeze(-1), zeta, 0.0),
            response_values=None
            if resp is None
            else torch.where(rows.unsqueeze(-1), resp, 0.0),
            width=width,
            strictly_increasing=_strictly_increasing(
                self.start, width, math.prod(self.batch_shape), self.n_pixels
            ).reshape(self.batch_shape),
        )

    def abs_row_sums(self) -> Tensor:
        """``Σ_j |W_rj|`` per pixel, ``[*batch_shape, P]``."""
        return self.values.abs().sum(-1).reshape(*self.batch_shape, self.n_pixels)

    def to_csr(
        self, dtype: torch.dtype | None = None, *, padded: bool = False
    ) -> Tensor:
        """CSR ``[R, N_c]`` of the operator, values cast to ``dtype``.

        By default each row stores its ``width`` entries, so the CSR is the
        one of the COO layout (same ``crow``, columns and values) and every
        product with it is bitwise that of the COO path. ``padded=True``
        keeps ``w`` entries per row (trailing explicit zeros; windows that
        run past ``N_c`` are cut there) and, when no window is cut and
        ``dtype`` is unchanged, shares the band's values. Its products agree
        to rounding: an explicit zero adds an exact zero, but the CPU kernel
        may group a row's terms by its stored length.
        """
        n_rows, width = self.values.shape
        device = self.values.device
        index_dtype = torch.int32 if n_rows * width < _INT32_COLUMNS else torch.int64
        start = self.start.to(index_dtype)
        offsets = torch.arange(width, device=device, dtype=index_dtype)
        vals = self.values if dtype is None else self.values.to(dtype)
        stored = self.width.to(index_dtype)
        if padded:
            stored = (self.n_coefficients - start).clamp(max=width)
        if padded and not bool((stored < width).any()):
            crow = torch.arange(n_rows + 1, device=device) * width
            col = (start.unsqueeze(-1) + offsets).reshape(-1)
            flat = vals.reshape(-1)
        else:
            keep = offsets < stored.unsqueeze(-1)
            crow = torch.zeros(n_rows + 1, dtype=torch.int64, device=device)
            crow[1:] = stored.cumsum(0, dtype=torch.int64)
            col = (start.unsqueeze(-1) + offsets)[keep]
            flat = vals[keep]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # "CSR support is in beta"
            return torch.sparse_csr_tensor(
                crow.to(index_dtype),
                col.to(index_dtype),
                flat,
                size=(n_rows, self.n_coefficients),
            )

    def to(
        self, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> BandOperator:
        """Move to ``device``; ``dtype`` casts ``values`` and their derivatives."""
        if dtype is not None and not dtype.is_floating_point:
            raise TypeError(f"dtype must be floating point, got {dtype}")

        def move(t: Tensor, floating: bool = False) -> Tensor:
            return _to(t, device=device, dtype=dtype if floating else None)

        zeta, resp = self.zeta_values, self.response_values
        return replace(
            self,
            values=move(self.values, True),
            zeta_values=None if zeta is None else move(zeta, True),
            response_values=None if resp is None else move(resp, True),
            start=move(self.start),
            width=move(self.width),
            covered=move(self.covered),
            row_offsets=move(self.row_offsets),
            strictly_increasing=move(self.strictly_increasing),
        )


def _operator_rows(
    a: Tensor,
    b: Tensor,
    sigma: Tensor,
    keep: Tensor,
    n_sigma: float,
    knots: Tensor,
    breaks: Tensor,
    break_span: Tensor,
    power_basis: list[Tensor],
    power_offset: int,
    degree: int,
    derivative: bool = False,
    as_band: bool = False,
    response: bool = False,
) -> tuple[Tensor, ...]:
    """Coalesced ``(row, column, weight)`` for flat rows; ``a, b`` in the rest frame.

    With ``derivative`` the next tensor holds ``∂weight/∂ζ`` on the same
    entries (see :func:`native_operator`), and with ``response`` the last
    one ``[9, nnz]`` the response derivatives (:data:`RESPONSE_DERIVATIVES`,
    :func:`_entry_terms`). With ``as_band`` the first two are each
    row's first column and entry count instead (``[n_rows]``; 0 and 0 for
    rows without entries); the weights are the same, row by row.

    Each row's support ``[a − nσ, b + nσ]``, clipped to the domain, is cut at
    ``a``, ``b`` and every breakpoint into pieces that each lie in one knot
    span and on one side of each edge. A piece's kernel moments
    ``∫ Δ K x^m`` (``x`` local to the span) times the span's power basis give
    its ``p + 1`` entries; entries of one row are summed per column.
    """
    device = a.device
    n_rows = a.numel()
    p = degree
    d_lo, d_hi = breaks[0], breaks[-1]
    reach = n_sigma * sigma
    lo_c = (a - reach).clamp(d_lo, d_hi)
    hi_c = (b + reach).clamp(d_lo, d_hi)
    a_c, b_c = a.clamp(d_lo, d_hi), b.clamp(d_lo, d_hi)
    # Rows whose support lies wholly outside the domain have no pieces.
    keep = keep & (hi_c > lo_c)
    first = torch.searchsorted(breaks, lo_c.detach().contiguous(), right=True)
    stop = torch.searchsorted(breaks, hi_c.detach().contiguous(), right=False)
    count = torch.where(keep, (stop - first).clamp_min(0), 0)
    n_bounds = torch.where(keep, count + 4, 0)
    n_knot_total, n_bound_total = (
        int(v) for v in torch.stack([count.sum(), n_bounds.sum()]).tolist()
    )
    empty_i = torch.empty(0, dtype=torch.int64, device=device)
    if n_bound_total == 0:
        if as_band:
            none = torch.zeros(n_rows, dtype=torch.int64, device=device)
            empty = (none, none, a.new_empty(0))
        else:
            empty = (empty_i, empty_i, a.new_empty(0))
        extra = (a.new_empty(0),) if derivative else ()
        if response:
            extra = (*extra, a.new_empty(len(RESPONSE_DERIVATIVES), 0))
        return (*empty, *extra)
    rows = torch.arange(n_rows, device=device)
    offset = n_bounds.cumsum(0) - n_bounds

    # Merge the sorted run of breakpoints in (lo, hi) with [lo, a, b, hi]. A
    # tie places the edge before the breakpoint; ranks stay unique.
    kept = rows[keep]
    extras = torch.stack([lo_c, a_c, b_c, hi_c], dim=-1)[kept]
    below = torch.searchsorted(breaks, extras.detach().contiguous(), right=False)
    ext_rank = torch.arange(4, device=device) + (
        below - first[kept].unsqueeze(-1)
    ).clamp(min=torch.zeros_like(below), max=count[kept].unsqueeze(-1))
    ext_pos = offset[kept].unsqueeze(-1) + ext_rank
    knot_row = torch.repeat_interleave(rows, count, output_size=n_knot_total)
    within = (
        torch.arange(n_knot_total, device=device) - (count.cumsum(0) - count)[knot_row]
    )
    knot_val = breaks[first[knot_row] + within]
    knot_rank = (
        within
        + 1
        + (a_c[knot_row] <= knot_val).to(torch.int64)
        + (b_c[knot_row] <= knot_val).to(torch.int64)
    )
    knot_pos = offset[knot_row] + knot_rank
    bounds = a.new_zeros(n_bound_total).index_copy(
        0,
        torch.cat([ext_pos.reshape(-1), knot_pos]),
        torch.cat([extras.reshape(-1), knot_val]),
    )
    is_knot = torch.zeros(n_bound_total, dtype=torch.int64, device=device)
    is_knot[knot_pos] = 1
    knots_seen = is_knot.cumsum(0)

    # Piece q runs from bound q to bound q + 1 of the same row.
    starts_piece = torch.ones(n_bound_total, dtype=torch.bool, device=device)
    starts_piece[offset[kept] + n_bounds[kept] - 1] = False
    q = starts_piece.nonzero().squeeze(-1)
    row = torch.repeat_interleave(rows, n_bounds, output_size=n_bound_total)[q]
    v0, v1 = bounds[q], bounds[q + 1]
    # Breakpoints at or left of v0 in this row's run fix the span directly.
    seen = knots_seen[q] - knots_seen[offset[row]]
    brk = (first[row] - 1 + seen).clamp(0, breaks.numel() - 1)
    span = break_span[brk]

    e_a, e_b, s = a[row], b[row], sigma[row]
    t0 = knots[span]
    h = knots[span + 1] - t0
    x0, x1 = (v0 - t0) / h, (v1 - t0) / h
    # By parts where h >= σ/4, Gauss–Legendre on shorter spans, where the
    # by-parts terms grow as (σ/h)^k and cancel.
    narrow = h < _BY_PARTS_SPAN_SIGMA * s
    moments = a.new_zeros(v0.numel(), p + 1)
    for rule, pick in (
        (_moments_by_parts, (~narrow).nonzero().squeeze(-1)),
        (_moments_by_quadrature, narrow.nonzero().squeeze(-1)),
    ):
        part = rule(
            x0[pick],
            x1[pick],
            h[pick],
            v0[pick],
            v1[pick],
            e_a[pick],
            e_b[pick],
            s[pick],
            p,
        )
        moments = moments.index_put((pick,), part)
    # Mass of the truncated kernel: Δ − 2σ (j_1(n) − j_1(n + Δ/σ)).
    delta = b - a
    n_t = _as_tensor(n_sigma, dtype=a.dtype, device=device)
    (j_n,) = _tail_integrals(n_t.expand_as(delta), 1)
    (j_far,) = _tail_integrals(n_t + delta / torch.where(sigma > 0.0, sigma, 1.0), 1)
    mass = delta - 2.0 * sigma * (j_n - j_far)
    terms = _entry_terms(
        moments,
        mass[row],
        h,
        (0.5 * (e_a + e_b) - t0) / h,
        s,
        v0,
        v1,
        e_a,
        e_b,
        p,
        derivative=derivative,
        response=response,
    )
    entries = _contract_terms(terms, power_basis, brk - power_offset, p)

    # Coalesce: each row's columns form one contiguous band.
    col0 = span - p
    big = torch.iinfo(torch.int64).max
    band_lo = torch.full((n_rows,), big, dtype=torch.int64, device=device)
    band_lo = _scatter_reduce_int(band_lo, 0, row, col0, "amin")
    band_hi = torch.full((n_rows,), -1, dtype=torch.int64, device=device)
    band_hi = _scatter_reduce_int(band_hi, 0, row, span, "amax")
    has_pieces = band_hi >= 0
    band = torch.where(has_pieces, band_hi - torch.where(has_pieces, band_lo, 0) + 1, 0)
    nnz = int(band.sum())
    band_off = band.cumsum(0) - band
    n_out = entries.shape[0]
    # Piece i's entry b goes to its row's column col0 − band_lo + b.
    target = (
        torch.arange(p + 1, device=device).unsqueeze(-1)
        + (band_off[row] + col0 - band_lo[row])
    ).reshape(-1)
    summed = entries.new_zeros(n_out, nnz).index_add_(
        1, target, entries.reshape(n_out, -1)
    )
    if as_band:
        out_row, out_col = torch.where(has_pieces, band_lo, 0), band
    else:
        out_row = torch.repeat_interleave(rows, band, output_size=nnz)
        out_col = (
            band_lo[out_row] + torch.arange(nnz, device=device) - band_off[out_row]
        )
    out: tuple[Tensor, ...] = (out_row, out_col, summed[0])
    if derivative:
        out = (*out, summed[1])
    if response:
        out = (*out, summed[1:])
    return out


def _native_band(
    a: Tensor,
    b: Tensor,
    sigma: Tensor,
    keep: Tensor,
    n_sigma: float,
    knots: Tensor,
    breaks: Tensor,
    break_span: Tensor,
    table: Tensor | None,
    degree: int,
    n_out: int,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Every flat row by the run-time C kernel ``band``, or ``None``.

    Returns each row's first column and column count and the band
    ``[n_out, n_rows, w]`` (``w`` the widest row; outputs as
    :func:`_operator_rows`), to rounding the torch build's, from one pass a
    row on CPU threads. ``None`` where the kernel is not available or does
    not apply (a device other than the CPU, a gradient, a ``torch.func``
    transform, degree above 7); the caller then runs the torch code.
    ``table`` is every breakpoint's span power basis (:func:`_knot_tables`).
    """
    if (
        table is None
        or a.device.type != "cpu"
        or degree > 7
        or (
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (a, b, sigma, table))
        )
        or torch._C._are_functorch_transforms_active()
    ):
        return None
    lib = _native_kernels.library("band")
    if lib is None:
        return None
    a, b, sigma = (t.detach().contiguous() for t in (a, b, sigma))
    keep = keep.to(torch.bool).contiguous()
    knots, breaks = knots.detach().contiguous(), breaks.detach().contiguous()
    break_span = break_span.contiguous()
    power = table.detach().contiguous()
    n_rows, n_breaks = a.numel(), breaks.numel()
    start = torch.zeros(n_rows, dtype=torch.int64)
    width = torch.zeros(n_rows, dtype=torch.int64)
    ptr = ctypes.c_void_p
    f64, i64 = ctypes.c_double, ctypes.c_int64

    def geometry(r0: int, r1: int) -> None:
        lib.band_geometry(
            i64(r0), i64(r1), ptr(a.data_ptr()), ptr(b.data_ptr()),
            ptr(sigma.data_ptr()), ptr(keep.data_ptr()), f64(n_sigma),
            ptr(breaks.data_ptr()), i64(n_breaks), ptr(break_span.data_ptr()),
            i64(degree), ptr(start.data_ptr()), ptr(width.data_ptr()),
        )  # fmt: skip

    _native_kernels.parallel_rows(geometry, n_rows)
    w = int(width.max()) if n_rows else 0
    values = a.new_empty(n_out, n_rows, w)
    x_gl, w_gl = np.polynomial.legendre.leggauss(_GAUSS_NODES)
    gauss_t = torch.as_tensor(0.5 * (x_gl + 1.0), dtype=torch.float64)
    gauss_w = torch.as_tensor(0.5 * w_gl, dtype=torch.float64)

    def fill(r0: int, r1: int) -> None:
        lib.band_fill(
            i64(r0), i64(r1), i64(n_rows), ptr(a.data_ptr()), ptr(b.data_ptr()),
            ptr(sigma.data_ptr()), ptr(keep.data_ptr()), f64(n_sigma),
            ptr(knots.data_ptr()), ptr(breaks.data_ptr()), i64(n_breaks),
            ptr(break_span.data_ptr()), ptr(power.data_ptr()), i64(0),
            i64(power.shape[-1]), i64(degree), ptr(gauss_t.data_ptr()),
            ptr(gauss_w.data_ptr()), i64(_GAUSS_NODES), f64(_BY_PARTS_SPAN_SIGMA),
            f64(_TAIL_Y_MAX), i64(n_out), ptr(start.data_ptr()), i64(w),
            ptr(values.data_ptr()),
        )  # fmt: skip

    if w:
        # A row fills about w pieces of (degree + 1)² entries an output, each
        # piece after a handful of normal tail evaluations: chunks get the
        # apply's work quantum (_native_apply), so one spectrum's rows reach
        # every thread.
        grain = max(16, 65536 // (w * n_out * (degree + 1) ** 2))
        _native_kernels.parallel_rows(fill, n_rows, grain=grain)
    return start, width, values


@overload
def native_operator(
    knots: Tensor,
    response: PixelResponse,
    zeta_total: Tensor | float,
    *,
    degree: int = ...,
    outside: OutsidePolicy = ...,
    return_derivative: bool = ...,
    layout: Literal["coo"] = ...,
    max_width: None = ...,
    response_derivatives: Literal[False] = ...,
) -> NativeOperator: ...


@overload
def native_operator(
    knots: Tensor,
    response: PixelResponse,
    zeta_total: Tensor | float,
    *,
    degree: int = ...,
    outside: OutsidePolicy = ...,
    return_derivative: bool = ...,
    layout: Literal["band"],
    max_width: int | None = ...,
    response_derivatives: bool = ...,
) -> BandOperator: ...


def native_operator(
    knots: Tensor,
    response: PixelResponse,
    zeta_total: Tensor | float,
    *,
    degree: int = 3,
    outside: OutsidePolicy = "raise",
    return_derivative: bool = False,
    layout: OperatorLayout = "coo",
    max_width: int | None = None,
    response_derivatives: bool = False,
) -> NativeOperator | BandOperator:
    """Exact sparse operator ``m_p = ∫ K_p(u) S(u − ζ) du = Σ_j W_pj c_j``.

    Args:
        knots: float64 knot vector of ``S`` in rest-frame ``u``.
        response: observed-frame kernel from :func:`pixel_response`.
        zeta_total: float64 total rapidity ``ζ``, broadcastable to the response
            batch shape without adding dimensions (scalar, or one per spectrum
            of a batched response); observed ``u = u_rest + ζ``.
        degree: spline degree.
        outside: ``"raise"`` fails when an unmasked pixel's truncated support
            ``[a − nσ, b + nσ] − ζ`` leaves the knot domain; ``"zero"`` takes
            ``S = 0`` there and reports the pixel in ``covered``.
        return_derivative: also return ``∂W/∂ζ`` on the same entries
            (``NativeOperator.zeta_derivative``), from the same kernel moments:
            on a span ``B = Σ_m C_m x^m`` gives ``B' = Σ_m (m/h) C_m x^{m−1}``,
            so ``∂m/∂ζ = −∫ K S'`` costs one more product per piece instead of
            a second build on the derivative spline. Exact for covered pixels;
            an attenuated (uncovered) pixel's domain clipping is not
            differentiated.
        layout: ``"coo"`` returns a :class:`NativeOperator`; ``"band"`` a
            :class:`BandOperator` with the same values, ``w`` columns per row
            for the widest row of the call. The band needs ``N_c < 2**31``.
        max_width: with ``layout="band"``, refuse (``ValueError``) a call
            whose widest row needs more columns; the LSF is never clipped to
            fit. :func:`band_width_bound` sizes it before building.
        response_derivatives: with ``layout="band"``, also return the first
            and second derivatives of the entries along ``ζ``, the stretch
            of each pixel's kernel about its centre, and the LSF's log width
            (``BandOperator.response_values``, :data:`RESPONSE_DERIVATIVES`);
            it implies ``return_derivative``. They come from the same kernel
            moments: on a span the stretch weights ``S'`` by ``w``, the
            offset from the pixel's centre, and the heat equation gives
            ``∂m/∂ln σ = σ² ∫ K S''``. The ``ζ`` and stretch derivatives are
            exact for the truncated kernel; the width's are the untruncated
            Gaussian's and differ by about ``n φ(n) σ/Δ`` of the input's
            range (``4e−8 σ/Δ`` at ``n = 6``). Exact for covered pixels. They
            need ``S''`` continuous: ``degree >= 3`` and no interior knot
            repeated more than ``degree − 2`` times.

    Each entry integrates the truncated, renormalised kernel against one
    B-spline span by span: in closed form (erf and exp terms) on spans at
    least σ/4 long, and with six-node Gauss–Legendre on shorter spans, where
    the closed form cancels as ``(σ/h)^p`` and the kernel is smooth. Both
    agree with dense quadrature to about 1e−11 of the coefficient scale for
    any σ ≥ 0 and knot spacing. Each pixel costs one piece per knot span
    under its support, so finely knotted windows only cost the pixels that
    see them; the result is coalesced to one entry per (pixel, basis
    function). Building is differentiable with respect to ``ζ``, the edges and
    σ; with gradients enabled each chunk is rebuilt in backward
    (checkpointing), so memory stays proportional to the entries. Validation
    and the ragged index arrays sync with the host several times per call and
    per chunk of ``2^16`` pieces.
    """
    degree = _require_degree(degree)
    _require_outside(outside)
    if not isinstance(response, PixelResponse):
        raise TypeError("response must be a PixelResponse")
    if layout not in ("coo", "band"):
        raise ValueError(f"layout must be 'coo' or 'band', got {layout!r}")
    if max_width is not None:
        if layout != "band":
            raise ValueError("max_width needs layout='band'")
        if (
            isinstance(max_width, bool)
            or not isinstance(max_width, int)
            or max_width < 1
        ):
            raise ValueError(f"max_width must be an integer >= 1, got {max_width!r}")
    if layout == "band":
        n_columns = torch.as_tensor(knots).numel() - degree - 1
        if n_columns >= _INT32_COLUMNS:
            raise ValueError(
                f"the band layout stores int32 columns; {n_columns} coefficients "
                "need N_c < 2**31"
            )
    band = layout == "band"
    if response_derivatives:
        if not band:
            raise ValueError("response_derivatives needs layout='band'")
        return_derivative = True
    lower = response.lower
    device = lower.device
    knots_t = _validate_knots(knots, degree).to(device)
    if response_derivatives:
        _require_continuous_curvature(knots_t, degree)
    batch = lower.shape[:-1]
    z = _checked_zeta(zeta_total, batch, device).unsqueeze(-1)
    a, b = lower - z, response.upper - z
    sigma, keep = response.sigma, response.mask
    n_basis = knots_t.numel() - degree - 1
    d_lo, d_hi = knots_t[degree], knots_t[n_basis]
    reach = response.n_sigma * sigma
    covered = keep & (a - reach >= d_lo) & (b + reach <= d_hi)
    if outside == "raise" and not bool((covered | ~keep).all()):
        n_bad = int((keep & ~covered).sum())
        raise ValueError(
            f"{n_bad} pixel support(s) outside the spline domain "
            f"[{float(d_lo)}, {float(d_hi)}] at this zeta; pass outside='zero' "
            "to model them with S = 0 there and mask them via covered"
        )

    breaks, break_span, table = _knot_tables(knots_t, degree)
    n_pix = lower.shape[-1]
    flat = [t.reshape(-1) for t in (a, b, sigma.expand_as(a), keep.expand_as(a))]
    kept = flat[3]
    lo_c = (flat[0] - reach.reshape(-1)).detach().clamp(d_lo, d_hi).contiguous()
    hi_c = (flat[1] + reach.reshape(-1)).detach().clamp(d_lo, d_hi).contiguous()
    # Power-basis tables only for the breakpoint range the supports touch.
    last = breaks.numel() - 1
    lo_min = torch.where(kept, lo_c, d_hi).amin().reshape(1)
    hi_max = torch.where(kept, hi_c, d_lo).amax().reshape(1)
    brk_range = torch.cat(
        [
            torch.searchsorted(breaks, lo_min, right=True) - 1,
            torch.searchsorted(breaks, hi_max, right=True) - 1,
        ]
    ).clamp(0, last)
    # Rows chunked by piece count bound the build's peak memory.
    pieces = torch.where(
        kept,
        torch.searchsorted(breaks, hi_c) - torch.searchsorted(breaks, lo_c) + 4,
        0,
    )
    cum = pieces.cumsum(0)
    brk_lo, brk_hi, n_total = (
        int(v) for v in torch.cat([brk_range, cum[-1:]]).tolist()
    )
    n_out = 1 + (
        len(RESPONSE_DERIVATIVES) if response_derivatives else int(return_derivative)
    )
    built_band = _native_band(
        flat[0],
        flat[1],
        flat[2],
        flat[3],
        response.n_sigma,
        knots_t,
        breaks,
        break_span,
        table,
        degree,
        n_out,
    )
    if built_band is not None:
        start, width, values = built_band
        if band:
            return _band_operator(
                start,
                width,
                values[0],
                values[1] if return_derivative else None,
                values[1:] if response_derivatives else None,
                covered=covered,
                batch_shape=torch.Size(batch),
                n_pixels=n_pix,
                n_coefficients=n_basis,
                max_width=max_width,
            )
        in_band = torch.arange(values.shape[-1]) < width.unsqueeze(-1)
        row = torch.arange(width.numel()).unsqueeze(-1).expand_as(in_band)[in_band]
        return NativeOperator(
            row=row,
            column=(start.unsqueeze(-1) + torch.arange(values.shape[-1]))[in_band],
            weight=values[0][in_band],
            covered=covered,
            batch_shape=torch.Size(batch),
            n_pixels=n_pix,
            n_coefficients=n_basis,
            zeta_derivative=values[1][in_band] if return_derivative else None,
        )
    # Transposed, [p + 1, n_spans]: each piece gathers its span's column.
    power_basis = [
        c.T.contiguous()
        for c in _span_power_basis(knots_t, break_span[brk_lo : brk_hi + 1], degree)
    ]
    n_chunks = max(1, -(-n_total // _PIECE_CHUNK))
    budget = torch.arange(1, n_chunks, device=device) * _PIECE_CHUNK
    cuts = (torch.searchsorted(cum, budget) + 1).tolist()
    edges_list = sorted({0, *cuts, cum.numel()})
    differentiable = torch.is_grad_enabled() and any(
        t.requires_grad for t in (*flat[:3], *power_basis)
    )
    rows_out, cols_out, vals_out, d_out, r_out = [], [], [], [], []
    for r0, r1 in itertools.pairwise(edges_list):
        if r1 <= r0:
            continue
        args = (
            flat[0][r0:r1],
            flat[1][r0:r1],
            flat[2][r0:r1],
            flat[3][r0:r1],
            response.n_sigma,
            knots_t,
            breaks,
            break_span,
            power_basis,
            brk_lo,
            degree,
            return_derivative,
            band,
            response_derivatives,
        )
        if differentiable:
            # Recompute each chunk in backward instead of keeping its graph:
            # memory stays O(entries) at the cost of a second build.
            built = checkpoint(_operator_rows, *args, use_reentrant=False)
        else:
            built = _operator_rows(*args)
        row, col, val = built[:3]
        rows_out.append(row if band else row + r0)
        cols_out.append(col)
        vals_out.append(val)
        if return_derivative:
            d_out.append(built[3])
        if response_derivatives:
            r_out.append(built[4])
    if band:
        return _assemble_band(
            rows_out,
            cols_out,
            vals_out,
            d_out if return_derivative else None,
            r_out if response_derivatives else None,
            covered=covered,
            batch_shape=torch.Size(batch),
            n_pixels=n_pix,
            n_coefficients=n_basis,
            max_width=max_width,
        )
    return NativeOperator(
        row=torch.cat(rows_out),
        column=torch.cat(cols_out),
        weight=torch.cat(vals_out),
        covered=covered,
        batch_shape=torch.Size(batch),
        n_pixels=n_pix,
        n_coefficients=n_basis,
        zeta_derivative=torch.cat(d_out) if return_derivative else None,
    )


def _assemble_band(
    starts: list[Tensor],
    widths: list[Tensor],
    chunks: list[Tensor],
    d_chunks: list[Tensor] | None,
    r_chunks: list[Tensor] | None,
    *,
    covered: Tensor,
    batch_shape: torch.Size,
    n_pixels: int,
    n_coefficients: int,
    max_width: int | None,
) -> BandOperator:
    """Place each chunk's row-major entries into ``[R, w]`` (one sync for ``w``)."""
    width = torch.cat(widths)
    n_rows = width.numel()
    device = width.device
    w = int(width.max()) if n_rows else 0
    _check_width(width, w, max_width)
    start = torch.cat(starts)
    values = chunks[0].new_zeros(n_rows * w)
    d_values = None if d_chunks is None else chunks[0].new_zeros(n_rows * w)
    n_r = len(RESPONSE_DERIVATIVES)
    r_values = None if r_chunks is None else chunks[0].new_zeros(n_r, n_rows * w)
    r0 = 0
    for i, chunk in enumerate(chunks):
        r1 = r0 + widths[i].numel()
        count = width[r0:r1]
        local = torch.repeat_interleave(
            torch.arange(r1 - r0, device=device), count, output_size=chunk.numel()
        )
        within = (
            torch.arange(chunk.numel(), device=device)
            - (count.cumsum(0) - count)[local]
        )
        target = (local + r0) * w + within
        values.index_put_((target,), chunk)
        if d_values is not None and d_chunks is not None:
            d_values.index_put_((target,), d_chunks[i])
        if r_values is not None and r_chunks is not None:
            r_values.index_copy_(1, target, r_chunks[i])
        r0 = r1
    return _band_operator(
        start,
        width,
        values.reshape(n_rows, w),
        None if d_values is None else d_values.reshape(n_rows, w),
        None if r_values is None else r_values.reshape(n_r, n_rows, w),
        covered=covered,
        batch_shape=batch_shape,
        n_pixels=n_pixels,
        n_coefficients=n_coefficients,
        max_width=None,
    )


def _check_width(width: Tensor, w: int, max_width: int | None) -> None:
    if max_width is not None and w > max_width:
        n_over = int((width > max_width).sum())
        raise ValueError(
            f"{n_over} row(s) need more than max_width={max_width} columns "
            f"(widest: {w}); the band layout never clips the LSF"
        )


def _band_operator(
    start: Tensor,
    width: Tensor,
    values: Tensor,
    zeta_values: Tensor | None,
    response_values: Tensor | None,
    *,
    covered: Tensor,
    batch_shape: torch.Size,
    n_pixels: int,
    n_coefficients: int,
    max_width: int | None,
) -> BandOperator:
    """The :class:`BandOperator` of rows' first columns, counts and ``[R, w]`` values."""
    _check_width(width, values.shape[-1], max_width)
    n_groups = math.prod(batch_shape)
    increasing = _strictly_increasing(start, width, n_groups, n_pixels)
    return BandOperator(
        values=values,
        start=start.to(torch.int32),
        width=width.to(torch.int32),
        covered=covered,
        batch_shape=batch_shape,
        n_pixels=n_pixels,
        n_coefficients=n_coefficients,
        row_offsets=torch.arange(n_groups + 1, device=start.device) * n_pixels,
        strictly_increasing=increasing.reshape(batch_shape),
        zeta_values=zeta_values,
        response_values=response_values,
    )


def _checked_zeta(
    zeta_total: Tensor | float, batch: torch.Size, device: torch.device
) -> Tensor:
    """``zeta_total`` as a finite tensor that broadcasts to ``batch`` unchanged."""
    zeta = _as_coordinate("zeta_total", zeta_total).to(device)
    try:
        shape = torch.broadcast_shapes(zeta.shape, batch)
    except RuntimeError:
        shape = None
    if zeta.ndim > len(batch) or shape != batch:
        raise ValueError(
            f"zeta_total shape {tuple(zeta.shape)} must broadcast to the response "
            f"batch shape {tuple(batch)} without adding dimensions"
        )
    if not bool(torch.isfinite(zeta).all()):
        raise ValueError("zeta_total must be finite")
    return zeta


def band_width_bound(
    knots: Tensor,
    response: PixelResponse,
    *,
    zeta_total: Tensor | float | None = None,
    degree: int = 3,
) -> Tensor:
    """Entries per row of the operator: exact at ``ζ``, else a bound for every ``ζ``.

    Args:
        knots: float64 knot vector, as in :func:`native_operator`.
        response: the kernel, from :func:`pixel_response`.
        zeta_total: optional rapidity, as in :func:`native_operator`
            (keyword-only). With it the result is each row's entry count at
            that ``ζ``, the ``width`` the build gives; without it, a bound
            that holds for every ``ζ``.
        degree: spline degree ``p``.

    Returns:
        int64 ``[*batch, P]``, at most ``N_c``; 0 on masked pixels.

    A row's support ``[a − nσ, b + nσ]``, clipped to the domain, touches the
    basis functions of its first knot span through its last: ``p + 1`` plus
    the multiplicity of each breakpoint strictly inside it. Without ``ζ``, a
    support of length ``L = Δ + 2nσ`` holds ``k ≤ ⌊L/h⌋ + 1`` breakpoints
    (``h`` the shortest span of the knot vector), so the bound adds the ``k``
    largest interior multiplicities: ``⌊L/h⌋ + p + 2`` for simple knots. The
    count is evaluated in float64 and allocates nothing per entry, so callers
    can size ``max_width`` (or check a fixed one) before building.
    """
    degree = _require_degree(degree)
    if not isinstance(response, PixelResponse):
        raise TypeError("response must be a PixelResponse")
    device = response.lower.device
    knots_t = _validate_knots(knots, degree).to(device)
    n_basis = knots_t.numel() - degree - 1
    breaks, counts = torch.unique_consecutive(
        knots_t[degree : n_basis + 1], return_counts=True
    )
    reach = response.n_sigma * response.sigma
    if zeta_total is None:
        length = response.upper - response.lower + 2.0 * reach
        h = (breaks[1:] - breaks[:-1]).min()
        most = counts[1:-1].sort(descending=True).values
        top = torch.nn.functional.pad(most.cumsum(0), (1, 0))
        k = (torch.floor(length / h).to(torch.int64) + 1).clamp(max=most.numel())
        width = top[k] + degree + 1
    else:
        # The build's own support ends, so the count is its width exactly.
        batch = response.lower.shape[:-1]
        z = _checked_zeta(zeta_total, batch, device).unsqueeze(-1)
        d_lo, d_hi = breaks[0], breaks[-1]
        lo = (response.lower - z - reach).clamp(d_lo, d_hi).contiguous()
        hi = (response.upper - z + reach).clamp(d_lo, d_hi).contiguous()
        total = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
        first = torch.searchsorted(breaks, lo, right=True)
        stop = torch.searchsorted(breaks, hi).clamp(min=first)
        width = torch.where(hi > lo, total[stop] - total[first] + degree + 1, 0)
    return torch.where(response.mask, width.clamp(max=n_basis), 0)


def native_model(
    coefficients: Tensor,
    knots: Tensor,
    response: PixelResponse,
    zeta_total: Tensor | float,
    *,
    degree: int = 3,
    outside: OutsidePolicy = "raise",
) -> Tensor:
    """Pixel model ``m_p = ∫ K_p(u) S(u − ζ) du`` for a rest-frame spline ``S``.

    Args:
        coefficients: spline coefficients ``[..., N_c]``; leading dimensions
            broadcast with the response batch shape.
        knots, response, zeta_total, degree, outside: as in
            :func:`native_operator`.

    Returns:
        ``[..., P]`` in the coefficient dtype; masked pixels are zero.
        Differentiable with respect to ``coefficients`` and ``zeta_total``.
        Under ``outside="zero"``, pixels whose support crosses a domain end are
        attenuated; build :func:`native_operator` and mask ``~covered``.
        To reuse ``W`` at fixed ``ζ`` (and for ``Wᵀ``), build the operator once.
    """
    operator = native_operator(
        knots, response, zeta_total, degree=degree, outside=outside
    )
    return operator.apply(coefficients)


__all__ = [
    "BandOperator",
    "KernelQuadrature",
    "NativeOperator",
    "PixelResponse",
    "RESPONSE_DERIVATIVES",
    "apply_response",
    "band_width_bound",
    "bspline_basis",
    "evaluate_spline",
    "kernel_quadrature",
    "knot_breakpoints",
    "knot_vector",
    "native_model",
    "native_operator",
    "pixel_response",
    "sigma_u_from_wdisp",
]
