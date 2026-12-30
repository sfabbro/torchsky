"""Native spectral operator: knots, B-spline basis, LSF ⊗ pixel operator."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
import torch
from scipy.integrate import dblquad, quad
from scipy.interpolate import BSpline, make_lsq_spline
from scipy.special import erf, ndtr

import torchsky
from torchsky import spectral_operator
from torchsky.redshift import C_KM_S
from torchsky.spectral_operator import (
    AdjointMethod,
    BandOperator,
    KernelQuadrature,
    NativeOperator,
    PixelResponse,
    apply_response,
    band_width_bound,
    bspline_basis,
    evaluate_spline,
    kernel_quadrature,
    knot_breakpoints,
    knot_vector,
    native_model,
    native_operator,
    pixel_response,
    sigma_u_from_wdisp,
)

F64 = torch.float64
# SDSS coadd pixel: 1e-4 in log10(lambda).
DU_PIX = 1.0e-4 * math.log(10.0)


def _phi(x: np.ndarray | float) -> np.ndarray | float:
    return 0.5 * (1.0 + erf(np.asarray(x) / math.sqrt(2.0)))


def _kernel(u: float, a: float, b: float, sigma: float) -> float:
    """``K_p(u)`` evaluated with SciPy's erf."""
    return float((_phi((b - u) / sigma) - _phi((a - u) / sigma)) / (b - a))


def _dense_basis(knots: torch.Tensor, u: torch.Tensor, derivative: int) -> np.ndarray:
    idx, val = bspline_basis(u, knots, derivative=derivative)
    n_basis = knots.numel() - 4
    dense = np.zeros((u.numel(), n_basis))
    np.put_along_axis(dense, idx.reshape(-1, 4).numpy(), val.reshape(-1, 4).numpy(), 1)
    return dense


def _scipy_basis(knots: torch.Tensor, u: torch.Tensor, derivative: int) -> np.ndarray:
    kn = knots.numpy()
    spline = BSpline(kn, np.eye(kn.size - 4), 3)
    if derivative:
        spline = spline.derivative(derivative)
    return spline(u.numpy())


def _pixel_grid(n_pix: int, u0: float = 8.6) -> torch.Tensor:
    return u0 + torch.arange(n_pix + 1, dtype=F64) * DU_PIX


# ----------------------------------------------------------------------- knots


def test_namespace_is_public() -> None:
    assert torchsky.spectral_operator.knot_vector is knot_vector


def test_knot_vector_single_window_is_uniform_and_clamped() -> None:
    lo, hi, spacing = 4000.0, 4100.0, 20.0
    knots = knot_vector(
        [(lo, hi, spacing)], u_min=math.log(lo), u_max=math.log(hi), degree=3
    )
    assert knots.dtype == F64
    assert torch.all(knots[:4] == math.log(lo))
    assert torch.all(knots[-4:] == math.log(hi))
    steps = torch.diff(knot_breakpoints(knots))
    n = steps.numel()
    target = spacing / C_KM_S
    assert n == math.ceil((math.log(hi) - math.log(lo)) / target)
    torch.testing.assert_close(steps, torch.full_like(steps, float(steps.mean())))
    assert float(steps.max()) <= target
    assert float(steps.min()) >= target * (1.0 - 1.0 / n)


@pytest.mark.parametrize("max_ratio", [2.0, 1.5])
def test_knot_vector_grading_ratio_and_window_targets(max_ratio: float) -> None:
    windows = [
        (3600.0, 10400.0, 20.0),
        (8450.0, 8720.0, 7.0),
        (15100.0, 17000.0, 3.7),
    ]
    u_min, u_max = math.log(3600.0), math.log(17000.0)
    knots = knot_vector(windows, u_min=u_min, u_max=u_max, max_ratio=max_ratio)
    breaks = knot_breakpoints(knots)
    steps = torch.diff(breaks)
    assert breaks[0].item() == u_min and breaks[-1].item() == u_max
    assert bool((steps > 0).all())
    ratios = torch.maximum(steps[1:] / steps[:-1], steps[:-1] / steps[1:])
    assert float(ratios.max()) <= max_ratio
    left, right = breaks[:-1], breaks[1:]
    n = steps.numel()
    for lam_lo, lam_hi, spacing in windows:
        target = spacing / C_KM_S
        a, b = math.log(lam_lo), math.log(lam_hi)
        inside = (left >= a) & (right <= b)
        assert float(steps[inside].max()) <= target
        # An interval straddling a window edge exceeds it by at most 1/(1 - L).
        touching = (right > a) & (left < b)
        slope = (max_ratio - 1.0) / (max_ratio + 1.0)
        assert float(steps[touching].max()) <= target / (1.0 - slope)
    # Far from finer windows, the spacing is the target up to the global α.
    for lam_lo, lam_hi, spacing in [(4000.0, 7000.0, 20.0), (15500.0, 16500.0, 3.7)]:
        target = spacing / C_KM_S
        inner = (left > math.log(lam_lo)) & (right < math.log(lam_hi))
        assert float(steps[inner].min()) >= target * (1.0 - 1.0 / n)
    # Between windows the spacing grows to the coarsest window spacing.
    gap = (left > math.log(10400.0)) & (right < math.log(15100.0))
    assert float(steps[gap].max()) == pytest.approx(20.0 / C_KM_S, rel=1e-3)


def test_knot_vector_overlap_finest_wins() -> None:
    knots = knot_vector(
        [(5000.0, 6000.0, 20.0), (5500.0, 5600.0, 5.0)],
        u_min=math.log(5000.0),
        u_max=math.log(6000.0),
    )
    breaks = knot_breakpoints(knots)
    left, right, steps = breaks[:-1], breaks[1:], torch.diff(breaks)
    inside = (left >= math.log(5500.0)) & (right <= math.log(5600.0))
    assert float(steps[inside].max()) <= 5.0 / C_KM_S
    assert float(steps[inside].min()) >= 0.99 * 5.0 / C_KM_S


def test_knot_vector_max_spacing_caps_windows_too() -> None:
    knots = knot_vector(
        [(5000.0, 5100.0, 20.0)],
        u_min=math.log(5000.0),
        u_max=math.log(5100.0),
        max_spacing_kms=10.0,
    )
    steps = torch.diff(knot_breakpoints(knots))
    assert float(steps.max()) <= 10.0 / C_KM_S


def test_knot_vector_without_windows_needs_explicit_spacing() -> None:
    with pytest.raises(ValueError, match="max_spacing_kms"):
        knot_vector([], u_min=8.0, u_max=8.1)
    knots = knot_vector([], u_min=8.0, u_max=8.1, max_spacing_kms=30.0)
    steps = torch.diff(knot_breakpoints(knots))
    assert float(steps.max()) <= 30.0 / C_KM_S
    torch.testing.assert_close(steps, torch.full_like(steps, float(steps.mean())))


@pytest.mark.parametrize(
    ("windows", "kwargs"),
    [
        ([(5000.0, 4000.0, 20.0)], {}),
        ([(0.0, 4000.0, 20.0)], {}),
        ([(4000.0, 5000.0, 0.0)], {}),
        ([(4000.0, 5000.0, -1.0)], {}),
        ([(4000.0, 5000.0, float("nan"))], {}),
        ([(3000.0, 5000.0, 20.0)], {}),
        ([(4000.0, 7000.0, 20.0)], {}),
        ([(4000.0, 5000.0)], {}),
        ([(4000.0, 5000.0, 20.0)], {"max_ratio": 1.0}),
        ([(4000.0, 5000.0, 20.0)], {"degree": 0}),
        ([(4000.0, 5000.0, 20.0)], {"max_spacing_kms": -5.0}),
    ],
)
def test_knot_vector_rejects_invalid_input(windows: list, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        knot_vector(windows, u_min=math.log(3500.0), u_max=math.log(6000.0), **kwargs)
    with pytest.raises(ValueError):
        knot_vector(
            [(4000.0, 5000.0, 20.0)], u_min=math.log(6000.0), u_max=math.log(3500.0)
        )


# ----------------------------------------------------------------------- basis


def _test_knots() -> torch.Tensor:
    """Non-uniform clamped knots with a double interior knot."""
    breaks = [0.0, 0.1, 0.25, 0.25, 0.3, 0.55, 0.6, 0.9, 1.0]
    return torch.tensor([0.0] * 3 + breaks + [1.0] * 3, dtype=F64)


@pytest.mark.parametrize("derivative", [0, 1, 2, 3])
def test_bspline_basis_matches_scipy(derivative: int) -> None:
    # SciPy refuses third derivatives across a double knot.
    simple = () if derivative == 3 else (_test_knots(),)
    for knots in (
        *simple,
        knot_vector(
            [(5000.0, 5200.0, 20.0), (5080.0, 5100.0, 5.0)],
            u_min=math.log(5000.0),
            u_max=math.log(5200.0),
        ),
    ):
        lo, hi = float(knots[3]), float(knots[-4])
        u = torch.cat(
            [
                torch.linspace(lo, hi, 2001, dtype=F64),
                knot_breakpoints(knots),
            ]
        )
        dense = _dense_basis(knots, u, derivative)
        ref = _scipy_basis(knots, u, derivative)
        scale = max(1.0, float(np.abs(ref).max()))
        # Third derivatives jump at knots; compare away from them.
        rows = slice(None) if derivative < 3 else slice(1, 2000)
        np.testing.assert_allclose(dense[rows], ref[rows], rtol=0, atol=1e-11 * scale)


def test_bspline_basis_partition_of_unity_and_batching() -> None:
    knots = _test_knots()
    u = torch.rand(2, 3, 50, dtype=F64)
    idx, val = bspline_basis(u, knots)
    assert idx.shape == (2, 3, 50, 4) and val.shape == (2, 3, 50, 4)
    assert idx.dtype == torch.int64 and val.dtype == F64
    torch.testing.assert_close(val.sum(-1), torch.ones(2, 3, 50, dtype=F64))
    _, d1 = bspline_basis(u, knots, derivative=1)
    torch.testing.assert_close(d1.sum(-1), torch.zeros(2, 3, 50, dtype=F64))
    assert int(idx.min()) >= 0 and int(idx.max()) <= knots.numel() - 5


def test_bspline_basis_domain_policy() -> None:
    knots = _test_knots()
    idx, val = bspline_basis(torch.tensor([0.0, 1.0], dtype=F64), knots)
    torch.testing.assert_close(val.sum(-1), torch.ones(2, dtype=F64))
    assert int(idx[1, -1]) == knots.numel() - 5
    for bad in (-1e-12, 1.0 + 1e-12):
        with pytest.raises(ValueError, match="outside the spline domain"):
            bspline_basis(torch.tensor([0.5, bad], dtype=F64), knots)
    u = torch.tensor([0.5, -0.1, 1.2, -math.inf], dtype=F64)
    idx, val = bspline_basis(u, knots, outside="zero")
    assert torch.all(val[1:] == 0) and torch.isfinite(val).all()
    assert int(idx.min()) >= 0
    torch.testing.assert_close(val[0].sum(), torch.tensor(1.0, dtype=F64))
    # NaN is invalid, not out of domain: it raises under both policies.
    nan = torch.tensor([0.5, float("nan")], dtype=F64)
    for policy in ("raise", "zero"):
        with pytest.raises(ValueError, match="NaN"):
            bspline_basis(nan, knots, outside=policy)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="NaN"):
            evaluate_spline(
                torch.ones(knots.numel() - 4, dtype=F64),
                nan,
                knots,
                outside=policy,  # type: ignore[arg-type]
            )


def test_bspline_basis_rejects_bad_arguments() -> None:
    knots = _test_knots()
    u = torch.tensor([0.5], dtype=F64)
    with pytest.raises(TypeError, match="u must be float64"):
        bspline_basis(u.float(), knots)
    with pytest.raises(TypeError, match="knots must be float64"):
        bspline_basis(u, knots.float())
    with pytest.raises(ValueError, match="derivative"):
        bspline_basis(u, knots, derivative=4)
    with pytest.raises(ValueError, match="outside"):
        bspline_basis(u, knots, outside="clip")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-decreasing"):
        bspline_basis(u, knots.flip(0))


@pytest.mark.parametrize(
    "knots",
    [
        # End knot of multiplicity 5 > degree + 1: the last span is empty.
        [0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0, 1.0],
        # Interior multiplicity 5.
        [0.0] * 4 + [0.5] * 5 + [1.0] * 4,
        # Clamped ends but an empty first span.
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
    ],
)
def test_bspline_basis_rejects_excess_knot_multiplicity(knots: list[float]) -> None:
    with pytest.raises(ValueError, match="multiplicity|nonempty"):
        bspline_basis(
            torch.tensor([0.5, 1.0], dtype=F64), torch.tensor(knots, dtype=F64)
        )


# ------------------------------------------------------------------ evaluation


@pytest.mark.parametrize("derivative", [0, 1, 2])
def test_evaluate_spline_matches_scipy_batched(derivative: int) -> None:
    knots = _test_knots()
    gen = torch.Generator().manual_seed(0)
    coeffs = torch.randn(3, knots.numel() - 4, generator=gen, dtype=F64)
    u = torch.rand(3, 40, generator=gen, dtype=F64)
    out = evaluate_spline(coeffs, u, knots, derivative=derivative)
    shared = evaluate_spline(coeffs, u[0], knots, derivative=derivative)
    assert out.shape == (3, 40) and shared.shape == (3, 40)
    for row in range(3):
        spline = BSpline(knots.numpy(), coeffs[row].numpy(), 3)
        if derivative:
            spline = spline.derivative(derivative)
        np.testing.assert_allclose(out[row].numpy(), spline(u[row].numpy()), atol=1e-11)
        np.testing.assert_allclose(
            shared[row].numpy(), spline(u[0].numpy()), atol=1e-11
        )


def test_evaluate_spline_gradients() -> None:
    knots = _test_knots()
    gen = torch.Generator().manual_seed(1)
    coeffs = torch.randn(knots.numel() - 4, generator=gen, dtype=F64)
    # Points strictly inside knot spans: the basis is polynomial there.
    u = torch.tensor([0.05, 0.17, 0.27, 0.42, 0.58, 0.75, 0.95], dtype=F64)

    def fn(c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return evaluate_spline(c, x, knots)

    assert torch.autograd.gradcheck(
        fn, (coeffs.clone().requires_grad_(), u.clone().requires_grad_())
    )
    assert torch.autograd.gradgradcheck(
        fn, (coeffs.clone().requires_grad_(), u.clone().requires_grad_())
    )
    x = u.clone().requires_grad_()
    (grad_u,) = torch.autograd.grad(evaluate_spline(coeffs, x, knots).sum(), x)
    torch.testing.assert_close(grad_u, evaluate_spline(coeffs, u, knots, derivative=1))
    ref = BSpline(knots.numpy(), coeffs.numpy(), 3).derivative(1)(u.numpy())
    np.testing.assert_allclose(grad_u.numpy(), ref, atol=1e-11)


def test_evaluate_spline_dtype_and_shape_contract() -> None:
    knots = _test_knots()
    coeffs = torch.ones(knots.numel() - 4, dtype=torch.float32)
    out = evaluate_spline(coeffs, torch.tensor([0.3, 0.7], dtype=F64), knots)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.ones(2))
    with pytest.raises(ValueError, match="knot vector needs"):
        evaluate_spline(torch.ones(3, dtype=F64), torch.tensor([0.3], dtype=F64), knots)


# -------------------------------------------------------------- pixel response


def test_pixel_response_describes_kernel_and_borrows_for_masked_pixels() -> None:
    long, short = _pixel_grid(30), _pixel_grid(20, u0=8.7)
    edges = torch.stack([long, torch.cat([short, torch.full((10,), float("nan"))])])
    sigma = torch.full((2, 30), DU_PIX, dtype=F64)
    sigma[1, 20:] = float("nan")
    mask = torch.ones(2, 30, dtype=torch.bool)
    mask[1, 20:] = False
    resp = pixel_response(edges, sigma, mask=mask)
    assert isinstance(resp, PixelResponse) and resp.n_sigma == 6.0
    torch.testing.assert_close(resp.lower[0], long[:-1])
    torch.testing.assert_close(resp.upper[1, :20], short[1:])
    # Masked pixels carry their spectrum's first unmasked pixel: all finite.
    assert torch.all(resp.lower[1, 20:] == short[0])
    assert torch.isfinite(resp.sigma).all()
    with pytest.raises(ValueError, match="unmasked pixel"):
        pixel_response(edges, sigma, mask=torch.zeros(2, 30, dtype=torch.bool))
    with pytest.raises(ValueError, match="finite edges"):
        pixel_response(edges, DU_PIX)
    with pytest.raises(TypeError, match="mask must be bool"):
        pixel_response(long, DU_PIX, mask=torch.ones(30))
    with pytest.raises(ValueError, match="does not broadcast"):
        pixel_response(long, DU_PIX, mask=torch.ones(29, dtype=torch.bool))


@pytest.mark.parametrize(
    ("edges", "sigma", "kwargs", "error"),
    [
        (torch.tensor([1.0, 1.0, 2.0], dtype=F64), 0.1, {}, ValueError),
        (torch.tensor([1.0, 0.5, 2.0], dtype=F64), 0.1, {}, ValueError),
        (torch.tensor([1.0, 2.0, float("nan")], dtype=F64), 0.1, {}, ValueError),
        (torch.tensor([1.0, 2.0, 3.0], dtype=F64), -0.1, {}, ValueError),
        (torch.tensor([1.0, 2.0, 3.0], dtype=F64), float("nan"), {}, ValueError),
        (
            torch.tensor([1.0, 2.0, 3.0], dtype=F64),
            torch.ones(3, dtype=F64),
            {},
            ValueError,
        ),
        (torch.tensor([1.0, 2.0, 3.0]), 0.1, {}, TypeError),
        (
            torch.tensor([1.0, 2.0, 3.0], dtype=F64),
            torch.tensor(0.1, dtype=torch.float32),
            {},
            TypeError,
        ),
        (torch.tensor([1.0, 2.0, 3.0], dtype=F64), 0.1, {"n_sigma": 0.0}, ValueError),
    ],
)
def test_pixel_response_rejects_invalid_input(
    edges: torch.Tensor, sigma: object, kwargs: dict, error: type[Exception]
) -> None:
    with pytest.raises(error):
        pixel_response(edges, sigma, **kwargs)  # type: ignore[arg-type]


def test_sigma_u_from_wdisp() -> None:
    wdisp = torch.tensor([0.0, 0.8, 1.2], dtype=F64)
    torch.testing.assert_close(sigma_u_from_wdisp(wdisp), wdisp * 1e-4 * math.log(10.0))
    torch.testing.assert_close(
        sigma_u_from_wdisp(1.0, dloglam=2e-4),
        torch.tensor(2e-4 * math.log(10.0), dtype=F64),
    )
    with pytest.raises(ValueError, match="wdisp"):
        sigma_u_from_wdisp(torch.tensor([1.0, -0.1], dtype=F64))
    with pytest.raises(ValueError, match="dloglam"):
        sigma_u_from_wdisp(1.0, dloglam=0.0)


# ----------------------------------------------------------- kernel quadrature


def test_kernel_quadrature_constant_input_is_exact_mixed_widths() -> None:
    edges = torch.stack([_pixel_grid(30), _pixel_grid(30, u0=8.7)])
    sigma = torch.rand(2, 30, dtype=F64) * 2.0 * DU_PIX
    sigma[:, ::7] = 0.0
    quad_ = kernel_quadrature(pixel_response(edges, sigma))
    assert isinstance(quad_, KernelQuadrature)
    assert quad_.node_u.dtype == F64 and quad_.weight.dtype == F64
    torch.testing.assert_close(
        apply_response(torch.full_like(quad_.node_u, 3.25), quad_),
        torch.full((2, 30), 3.25, dtype=F64),
        rtol=1e-15,
        atol=0,
    )
    assert bool((quad_.weight >= 0).all())


def test_kernel_quadrature_panel_layout_is_bounded_in_sigma() -> None:
    edges = _pixel_grid(5)
    sigma = torch.tensor([0.0, 0.5, 1.0, 2.0, 0.0], dtype=F64) * DU_PIX
    quad_ = kernel_quadrature(pixel_response(edges, sigma), nodes_per_panel=4)
    # 13 splits per edge over [−6σ, 6σ] → 25 panels of 4 nodes for every σ.
    assert quad_.node_u.shape == (5, 25 * 4)
    assert torch.all(quad_.weight[~quad_.valid] == 0)
    for p in range(5):
        a, b, s = float(edges[p]), float(edges[p + 1]), float(sigma[p])
        nodes = quad_.node_u[p, quad_.valid[p]]
        assert float(nodes.min()) > a - 6.0 * s - 1e-15
        assert float(nodes.max()) < b + 6.0 * s + 1e-15
        if s == 0.0:
            # The boxcar: only the [a, b] panel has nonzero width.
            assert int(quad_.valid[p].sum()) == 4
        else:
            gaps = torch.diff(torch.sort(nodes).values)
            assert float(gaps.max()) <= s
    # All-boxcar calls need no edge-transition panels.
    assert kernel_quadrature(pixel_response(edges, 0.0)).node_u.shape == (5, 4)


@pytest.mark.parametrize("tiny", [1e-3, 1e-4, 1e-8, 1e-300])
def test_kernel_quadrature_tiny_sigma_is_continuous(tiny: float) -> None:
    edges = _pixel_grid(4)
    sigma = torch.tensor([tiny, 1.0, 0.0, tiny], dtype=F64) * DU_PIX
    quad_ = kernel_quadrature(pixel_response(edges, sigma))
    boxcar = kernel_quadrature(pixel_response(edges, 0.0))
    c = float(edges[0])

    def poly(x: torch.Tensor) -> torch.Tensor:
        t = (x - c) / DU_PIX
        return 1.0 + t - 0.3 * t**3

    tiny_out = apply_response(poly(quad_.node_u), quad_)
    box_out = apply_response(poly(boxcar.node_u), boxcar)
    # σ → 0 tends to the boxcar; the O(σ²) term is below 1e-6 here.
    torch.testing.assert_close(
        tiny_out[[0, 2, 3]], box_out[[0, 2, 3]], rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("sigma_pix", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("width_pix", [0.4, 1.5, 4.0])
def test_kernel_quadrature_gaussian_line_matches_analytic(
    sigma_pix: float, width_pix: float
) -> None:
    edges = _pixel_grid(60)
    sigma, width = sigma_pix * DU_PIX, width_pix * DU_PIX
    mu = float(edges[0]) + 30.37 * DU_PIX
    # A 0.4-pixel line is narrower than the 1σ panels: six nodes resolve it.
    quad_ = kernel_quadrature(pixel_response(edges, sigma), nodes_per_panel=6)
    line = torch.exp(-0.5 * ((quad_.node_u - mu) / width) ** 2)
    m = apply_response(line, quad_).numpy()
    a, b = edges[:-1].numpy(), edges[1:].numpy()
    total = math.hypot(width, sigma)
    ref = (
        width
        * math.sqrt(2.0 * math.pi)
        / (b - a)
        * (_phi((b - mu) / total) - _phi((a - mu) / total))
    )
    assert np.abs(m - ref).max() / ref.max() < 1e-4
    absorbed = apply_response(1.0 - 0.6 * line, quad_).numpy()
    np.testing.assert_allclose(absorbed, 1.0 - 0.6 * ref, rtol=1e-4, atol=0)


def test_kernel_quadrature_matches_dense_double_integral() -> None:
    edges = _pixel_grid(8)
    sigma = torch.tensor([0.7, 1.0, 1.3, 0.9, 1.1, 2.0, 0.6, 1.0], dtype=F64) * DU_PIX
    u0 = float(edges[0])
    centre, width = u0 + 4.2 * DU_PIX, 1.1 * DU_PIX

    def f(v: float | np.ndarray) -> float | np.ndarray:
        x = (np.asarray(v) - u0) / DU_PIX
        return (
            1.0
            + 0.3 * np.sin(2.0 * np.pi * x / 5.0)
            - 0.5 * np.exp(-0.5 * ((np.asarray(v) - centre) / width) ** 2)
        )

    quad_ = kernel_quadrature(pixel_response(edges, sigma))
    m = apply_response(torch.as_tensor(f(quad_.node_u.numpy())), quad_).numpy()
    for p in (1, 3, 4, 5):
        a, b, s = float(edges[p]), float(edges[p + 1]), float(sigma[p])
        reach = 12.0 * s

        def integrand(v: float, x: float, s: float = s) -> float:
            g = math.exp(-0.5 * ((x - v) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))
            return float(g * f(v))

        value, _ = dblquad(
            integrand,
            a,
            b,
            lambda x, r=reach: x - r,
            lambda x, r=reach: x + r,
            epsabs=1e-13,
            epsrel=1e-11,
        )
        ref = value / (b - a)
        assert abs(m[p] - ref) / abs(ref) < 1e-4
        # The single-integral kernel form agrees with the double integral.
        single, _ = quad(
            lambda v, a=a, b=b, s=s: _kernel(v, a, b, s) * float(f(v)),
            a - reach,
            b + reach,
            limit=400,
            epsabs=1e-13,
        )
        assert abs(single - ref) / abs(ref) < 1e-8


def test_kernel_quadrature_zero_sigma_is_exact_boxcar() -> None:
    edges = _pixel_grid(6)
    response = pixel_response(edges, 0.0)
    quad_ = kernel_quadrature(response, nodes_per_panel=4)
    assert quad_.node_u.shape == (6, 4)
    a, b = edges[:-1, None], edges[1:, None]
    assert bool(((quad_.node_u > a) & (quad_.node_u < b)).all())
    # Gauss–Legendre with 4 nodes integrates degree-7 polynomials exactly.
    c = float(edges[0])

    def poly(x: torch.Tensor) -> torch.Tensor:
        t = (x - c) / DU_PIX
        return 1.0 + t - 0.3 * t**3 + 0.01 * t**7

    def antiderivative(x: torch.Tensor) -> torch.Tensor:
        t = (x - c) / DU_PIX
        return DU_PIX * (t + t**2 / 2 - 0.3 * t**4 / 4 + 0.01 * t**8 / 8)

    ref = (antiderivative(edges[1:]) - antiderivative(edges[:-1])) / torch.diff(edges)
    torch.testing.assert_close(
        apply_response(poly(quad_.node_u), quad_), ref, rtol=1e-10, atol=0
    )
    # max_panel_width splits [a, b] every 0.3 Δ: four Gauss–Legendre panels.
    panels = kernel_quadrature(
        response, nodes_per_panel=4, max_panel_width=0.3 * DU_PIX
    )
    assert panels.node_u.shape == (6, 16)
    assert bool(((panels.node_u > a) & (panels.node_u < b)).all())
    torch.testing.assert_close(
        apply_response(poly(panels.node_u), panels), ref, rtol=1e-10, atol=0
    )


@pytest.mark.parametrize("sigma_pix", [0.0, 1.0])
def test_kernel_quadrature_phase_centroid_and_translation(sigma_pix: float) -> None:
    edges = _pixel_grid(80)
    centres = 0.5 * (edges[:-1] + edges[1:])
    sigma = sigma_pix * DU_PIX
    width = 2.0 * DU_PIX
    quad_ = kernel_quadrature(pixel_response(edges, sigma), nodes_per_panel=8)
    biases = []
    for phase in np.linspace(0.0, 1.0, 11):
        mu = float(edges[40]) + phase * DU_PIX
        m = apply_response(torch.exp(-0.5 * ((quad_.node_u - mu) / width) ** 2), quad_)
        centroid = float((m * centres).sum() / m.sum())
        biases.append((centroid - mu) / DU_PIX)
    assert max(abs(b) for b in biases) < 1e-3
    # Shifting the input and the pixels together leaves the response unchanged.
    shift = 0.37 * DU_PIX
    mu = float(edges[40])
    moved = kernel_quadrature(pixel_response(edges + shift, sigma), nodes_per_panel=8)
    base = apply_response(torch.exp(-0.5 * ((quad_.node_u - mu) / width) ** 2), quad_)
    out = apply_response(
        torch.exp(-0.5 * ((moved.node_u - mu - shift) / width) ** 2), moved
    )
    torch.testing.assert_close(out, base, rtol=1e-9, atol=1e-12)


def test_kernel_quadrature_rejects_invalid_input() -> None:
    response = pixel_response(_pixel_grid(3), DU_PIX)
    with pytest.raises(ValueError, match="nodes_per_panel"):
        kernel_quadrature(response, nodes_per_panel=0)
    with pytest.raises(ValueError, match="max_panel_width"):
        kernel_quadrature(response, max_panel_width=0.0)
    with pytest.raises(TypeError, match="PixelResponse"):
        kernel_quadrature(object())  # type: ignore[arg-type]
    quad_ = kernel_quadrature(response)
    with pytest.raises(ValueError, match="does not match"):
        apply_response(torch.ones(3, 2, dtype=F64), quad_)
    with pytest.raises(TypeError, match="KernelQuadrature"):
        apply_response(torch.ones(3, 2, dtype=F64), response)  # type: ignore[arg-type]


# ---------------------------------------------------------------- native model

_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def _stable_kernel(v: np.ndarray, a: float, b: float, s: float) -> np.ndarray:
    """``Δ K(v)`` with SciPy's ndtr, evaluated where both terms are small."""
    return np.where(
        v < 0.5 * (a + b),
        ndtr((v - a) / s) - ndtr((v - b) / s),
        ndtr((b - v) / s) - ndtr((a - v) / s),
    )


def _dense_pixel_integral(
    spline: BSpline,
    a: float,
    b: float,
    sigma: float,
    zeta: float,
    reach: float,
    *,
    normalise: bool = False,
) -> float:
    """``∫ K(v) S(v − ζ) dv`` over ``[a − reach, b + reach]`` by dense Gauss–Legendre.

    Panels end at every shifted knot and at the pixel edges, and are at most
    σ/4 wide, so each holds one smooth piece of the integrand. ``S = 0``
    outside its domain. ``normalise`` divides by the truncated kernel mass.
    """
    lo, hi = a - reach, b + reach
    knots = np.unique(spline.t) + zeta
    points = np.unique(
        np.concatenate([[lo, hi, a, b], knots[(knots > lo) & (knots < hi)]])
    )
    step = sigma / 4.0 if sigma > 0.0 else (b - a) / 4.0
    total, mass = 0.0, 0.0
    d_lo, d_hi = spline.t[spline.k] + zeta, spline.t[-spline.k - 1] + zeta
    for x0, x1 in itertools.pairwise(points):
        n = max(1, math.ceil((x1 - x0) / step))
        grid = np.linspace(x0, x1, n + 1)
        left, width = grid[:-1, None], np.diff(grid)[:, None]
        v = (left + 0.5 * (_GL_X + 1.0) * width).ravel()
        w = (0.5 * _GL_W * width).ravel()
        if sigma > 0.0:
            kern = _stable_kernel(v, a, b, sigma)
        else:
            kern = ((v > a) & (v < b)).astype(float)
        inside = (v >= d_lo) & (v <= d_hi)
        values = np.where(
            inside, spline(np.clip(v - zeta, d_lo - zeta, d_hi - zeta)), 0.0
        )
        total += float(np.sum(w * kern * values))
        mass += float(np.sum(w * kern))
    return total / mass if normalise else total / (b - a)


def _boss_knots(spacing_kms: float) -> torch.Tensor:
    return knot_vector(
        [(8400.0, 8800.0, spacing_kms)],
        u_min=math.log(8400.0),
        u_max=math.log(8800.0),
    )


@pytest.mark.parametrize("spacing_kms", [20.0, 7.0, 3.7])
@pytest.mark.parametrize("sigma_pix", [0.0, 0.1, 0.3, 1.0, 5.0])
def test_native_operator_is_exact_on_knots_finer_than_pixels(
    spacing_kms: float, sigma_pix: float
) -> None:
    """BOSS pixels (69 km/s) on finer knots, default settings, random coefficients."""
    knots = _boss_knots(spacing_kms)
    rng = np.random.default_rng(0)
    coeffs = rng.standard_normal(knots.numel() - 4)
    spline = BSpline(knots.numpy(), coeffs, 3)
    edges = _pixel_grid(24, u0=math.log(8500.0))
    sigma, zeta = sigma_pix * DU_PIX, 0.37 * DU_PIX
    response = pixel_response(edges, sigma)
    m = native_model(torch.as_tensor(coeffs), knots, response, zeta).numpy()
    scale = float(np.abs(coeffs).max())
    for p in range(0, 24, 3):
        a, b = float(edges[p]), float(edges[p + 1])
        # Same truncation and renormalisation: exact up to rounding.
        same = _dense_pixel_integral(
            spline, a, b, sigma, zeta, 6.0 * sigma, normalise=True
        )
        assert abs(m[p] - same) <= 1e-11 * scale
        # The untruncated integral differs by at most 2 j_1(6) σ/Δ of the range.
        full = _dense_pixel_integral(spline, a, b, sigma, zeta, 12.0 * sigma)
        assert abs(m[p] - full) <= 3.2e-10 * sigma_pix * 2.0 * scale + 1e-11 * scale
    if sigma_pix in (0.0, 1.0) and spacing_kms < 20.0:
        # Kernel-only panels coarser than the knots alias the same spline.
        quad_ = kernel_quadrature(response)
        aliased = apply_response(
            torch.as_tensor(spline(quad_.node_u.numpy() - zeta)), quad_
        ).numpy()
        assert np.abs(aliased - m).max() > 1e-2 * m.std()


@pytest.mark.parametrize("sigma_pix", [0.3, 1.0, 5.0])
def test_native_operator_truncation_error_matches_its_bound(sigma_pix: float) -> None:
    knots = _boss_knots(7.0)
    rng = np.random.default_rng(3)
    coeffs = rng.standard_normal(knots.numel() - 4)
    spline = BSpline(knots.numpy(), coeffs, 3)
    edges = _pixel_grid(12, u0=math.log(8550.0))
    sigma = sigma_pix * DU_PIX
    m4 = native_model(
        torch.as_tensor(coeffs), knots, pixel_response(edges, sigma, n_sigma=4.0), 0.0
    ).numpy()
    bound = 1.43e-5 * sigma_pix * (coeffs.max() - coeffs.min())
    errors = [
        abs(
            m4[p]
            - _dense_pixel_integral(
                spline, float(edges[p]), float(edges[p + 1]), sigma, 0.0, 12.0 * sigma
            )
        )
        for p in range(0, 12, 3)
    ]
    assert max(errors) <= bound
    # The n_sigma = 4 truncation is visible at this level.
    assert max(errors) > 1e-8 * sigma_pix


@pytest.mark.parametrize("h_over_sigma", [0.25, 0.5, 1.0, 2.0])
def test_native_operator_rules_agree(
    h_over_sigma: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By parts (h ≥ σ/4) and Gauss–Legendre agree where both are accurate."""
    knots = _boss_knots(20.0)
    h = float(torch.diff(knot_breakpoints(knots)).mean())
    response = pixel_response(_pixel_grid(20, u0=math.log(8500.0)), h / h_over_sigma)
    monkeypatch.setattr(spectral_operator, "_BY_PARTS_SPAN_SIGMA", 0.0)
    by_parts = native_operator(knots, response, 0.37 * DU_PIX)
    monkeypatch.setattr(spectral_operator, "_BY_PARTS_SPAN_SIGMA", math.inf)
    monkeypatch.setattr(spectral_operator, "_GAUSS_NODES", 12)
    gauss = native_operator(knots, response, 0.37 * DU_PIX)
    assert torch.equal(by_parts.row, gauss.row)
    assert torch.equal(by_parts.column, gauss.column)
    torch.testing.assert_close(by_parts.weight, gauss.weight, rtol=0, atol=1e-11)


@pytest.mark.parametrize("h_over_sigma", [0.05, 0.1, 0.25])
def test_native_operator_default_gauss_nodes_are_converged(
    h_over_sigma: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    knots = _boss_knots(20.0)
    h = float(torch.diff(knot_breakpoints(knots)).mean())
    response = pixel_response(
        _pixel_grid(20, u0=math.log(8500.0)), 1.01 * h / h_over_sigma
    )
    monkeypatch.setattr(spectral_operator, "_BY_PARTS_SPAN_SIGMA", math.inf)
    default = native_operator(knots, response, 0.37 * DU_PIX)
    monkeypatch.setattr(spectral_operator, "_GAUSS_NODES", 12)
    reference = native_operator(knots, response, 0.37 * DU_PIX)
    torch.testing.assert_close(default.weight, reference.weight, rtol=0, atol=1e-13)


def test_native_operator_zero_sigma_is_exact_boxcar_average() -> None:
    knots = _boss_knots(7.0)
    rng = np.random.default_rng(1)
    coeffs = rng.standard_normal(knots.numel() - 4)
    spline = BSpline(knots.numpy(), coeffs, 3).antiderivative()
    edges = _pixel_grid(30, u0=math.log(8500.0))
    zeta = -0.23 * DU_PIX
    m = native_model(torch.as_tensor(coeffs), knots, pixel_response(edges, 0.0), zeta)
    a, b = edges[:-1].numpy() - zeta, edges[1:].numpy() - zeta
    np.testing.assert_allclose(
        m.numpy(), (spline(b) - spline(a)) / (b - a), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_native_operator_other_degrees_and_repeated_knots(degree: int) -> None:
    breaks = [0.0, 0.1, 0.25, 0.25, 0.3, 0.55, 0.6, 0.9, 1.0]
    knots = torch.tensor([0.0] * degree + breaks + [1.0] * degree, dtype=F64)
    rng = np.random.default_rng(degree)
    coeffs = rng.standard_normal(knots.numel() - degree - 1)
    spline = BSpline(knots.numpy(), coeffs, degree)
    edges = torch.linspace(0.2, 0.8, 13, dtype=F64)
    sigma = torch.tensor([0.0, 0.003, 0.01, 0.03, 0.06, 0.12] * 2, dtype=F64)
    response = pixel_response(edges, sigma, n_sigma=1.5)
    m = native_model(torch.as_tensor(coeffs), knots, response, 0.02, degree=degree)
    for p in range(12):
        a, b, s = float(edges[p]), float(edges[p + 1]), float(sigma[p])
        ref = _dense_pixel_integral(spline, a, b, s, 0.02, 1.5 * s, normalise=s > 0)
        assert abs(float(m[p]) - ref) <= 1e-12 * float(np.abs(coeffs).max())


def test_native_operator_structure_and_flux_conservation() -> None:
    knots = _boss_knots(7.0)
    n_c = knots.numel() - 4
    edges = torch.stack([_pixel_grid(30, u0=math.log(8500.0))] * 2)
    sigma = torch.rand(2, 30, dtype=F64) * 3.0 * DU_PIX
    sigma[:, ::5] = 0.0
    mask = torch.ones(2, 30, dtype=torch.bool)
    mask[1, 25:] = False
    op = native_operator(knots, pixel_response(edges, sigma, mask=mask), 1e-4)
    assert isinstance(op, NativeOperator)
    assert op.batch_shape == (2,) and op.n_pixels == 30 and op.n_coefficients == n_c
    assert op.weight.dtype == F64 and bool((op.row[1:] >= op.row[:-1]).all())
    assert torch.equal(op.covered, mask)
    # Masked pixels have no entries; covered rows sum to one.
    assert not bool(torch.isin(op.row, torch.arange(55, 60)).any())
    sums = torch.zeros(60, dtype=F64).index_add(0, op.row, op.weight)
    torch.testing.assert_close(
        sums[mask.reshape(-1)], torch.ones(55, dtype=F64), rtol=0, atol=1e-13
    )
    # One entry per basis function under the support, in a contiguous band.
    for flat in (0, 17, 31):
        cols = op.column[op.row == flat]
        assert torch.equal(
            cols, torch.arange(int(cols[0]), int(cols[0]) + cols.numel())
        )
        r, p = divmod(flat, 30)
        reach = 6.0 * float(sigma[r, p])
        lo = float(edges[r, p]) - 1e-4 - reach
        hi = float(edges[r, p + 1]) - 1e-4 + reach
        idx, _ = bspline_basis(torch.tensor([lo, hi], dtype=F64), knots)
        assert int(cols[0]) == int(idx[0, 0]) and int(cols[-1]) == int(idx[1, -1])


def test_native_operator_adjoint_and_broadcasting() -> None:
    knots = _boss_knots(20.0)
    n_c = knots.numel() - 4
    gen = torch.Generator().manual_seed(5)
    edges = _pixel_grid(16, u0=math.log(8500.0))
    batched = native_operator(
        knots,
        pixel_response(edges.expand(3, -1), DU_PIX),
        torch.tensor([0.0, 1e-4, -1e-4], dtype=F64),
    )
    single = native_operator(knots, pixel_response(edges, DU_PIX), 2e-5)
    for op, c_shape, y_shape in (
        (batched, (3, n_c), (3, 16)),
        (batched, (n_c,), (3, 16)),
        (batched, (4, 1, n_c), (4, 3, 16)),
        (single, (5, n_c), (5, 16)),
        (single, (n_c,), (16,)),
    ):
        c = torch.randn(c_shape, generator=gen, dtype=F64)
        y = torch.randn(y_shape, generator=gen, dtype=F64)
        wc = op.apply(c)
        wty = op.adjoint(y)
        assert wc.shape == y_shape
        lhs = (wc * y).sum()
        rhs = (c.expand(*y_shape[:-1], n_c) * wty).sum()
        # Both sides sum the same n products w_pj c_j y_p in different orders, so
        # each is within gamma_n = n u / (1 - n u) of sum |w_pj c_j y_p| of the exact
        # value (Higham, Accuracy and Stability of Numerical Algorithms, sec. 3.1).
        # A relative tolerance on lhs alone fails when the sum cancels (macOS arm64:
        # 6.7e-16 absolute, 1.9e-12 relative).
        n = op.weight.numel() * (y.numel() // (math.prod(op.batch_shape) * op.n_pixels))
        u = torch.finfo(F64).eps / 2
        scale = (replace(op, weight=op.weight.abs()).apply(c.abs()) * y.abs()).sum()
        assert float((lhs - rhs).abs()) <= 2 * n * u / (1 - n * u) * float(scale)
    # The dense matrix from the identity matches the per-spectrum rows.
    dense = single.apply(torch.eye(n_c, dtype=F64)).T
    c = torch.randn(n_c, generator=gen, dtype=F64)
    torch.testing.assert_close(dense @ c, single.apply(c))
    for i in range(3):
        alone = native_operator(
            knots,
            pixel_response(edges, DU_PIX),
            torch.tensor([0.0, 1e-4, -1e-4], dtype=F64)[i],
        )
        torch.testing.assert_close(batched.apply(c)[i], alone.apply(c))
    with pytest.raises(ValueError, match="trailing axis"):
        single.apply(torch.ones(n_c - 1, dtype=F64))
    with pytest.raises(ValueError, match="does not broadcast"):
        batched.apply(torch.ones(2, n_c, dtype=F64))
    with pytest.raises(TypeError, match="floating"):
        single.adjoint(torch.ones(16, dtype=torch.int64))


def test_native_model_masks_ragged_batches() -> None:
    long, short = _pixel_grid(30), _pixel_grid(20, u0=8.7)
    edges = torch.stack([long, torch.cat([short, torch.full((10,), float("nan"))])])
    sigma = torch.full((2, 30), DU_PIX, dtype=F64)
    sigma[1, 20:] = float("nan")
    mask = torch.ones(2, 30, dtype=torch.bool)
    mask[1, 20:] = False
    resp = pixel_response(edges, sigma, mask=mask)
    knots = knot_vector(
        [(5300.0, 6600.0, 20.0)], u_min=math.log(5300.0), u_max=math.log(6600.0)
    )
    coeffs = 1.0 + torch.rand(knots.numel() - 4, dtype=F64)
    out = native_model(coeffs, knots, resp, 0.0)
    assert out.shape == (2, 30) and torch.all(out[1, 20:] == 0)
    torch.testing.assert_close(
        out[1, :20], native_model(coeffs, knots, pixel_response(short, DU_PIX), 0.0)
    )
    torch.testing.assert_close(
        out[0], native_model(coeffs, knots, pixel_response(long, DU_PIX), 0.0)
    )


def test_native_operator_outside_zero_reports_coverage() -> None:
    knots = knot_vector(
        [(5000.0, 5030.0, 20.0)], u_min=math.log(5000.0), u_max=math.log(5030.0)
    )
    rng = np.random.default_rng(7)
    coeffs = 1.0 + rng.random(knots.numel() - 4)
    spline = BSpline(knots.numpy(), coeffs, 3)
    # Pixels run off the right end of the domain.
    edges = _pixel_grid(30, u0=math.log(5012.0))
    response = pixel_response(edges, DU_PIX)
    with pytest.raises(ValueError, match="outside the spline domain"):
        native_operator(knots, response, 0.0)
    op = native_operator(knots, response, 0.0, outside="zero")
    d_lo, d_hi = float(knots[0]), float(knots[-1])
    expected = (edges[:-1] - 6.0 * DU_PIX >= d_lo) & (edges[1:] + 6.0 * DU_PIX <= d_hi)
    assert torch.equal(op.covered, expected)
    assert bool(expected.any()) and not bool(expected.all())
    m = op.apply(torch.as_tensor(coeffs)).numpy()
    for p in range(30):
        a, b = float(edges[p]), float(edges[p + 1])
        # S = 0 beyond the domain: partly covered pixels are attenuated.
        ref = _dense_pixel_integral(
            spline, a, b, DU_PIX, 0.0, 6.0 * DU_PIX, normalise=True
        )
        assert abs(m[p] - ref) <= 1e-12
    # Pixels wholly beyond the domain have no entries.
    beyond = edges[:-1] - 6.0 * DU_PIX >= d_hi
    assert bool(beyond.any()) and np.all(m[beyond.numpy()] == 0.0)
    assert not bool(torch.isin(op.row, torch.nonzero(beyond).squeeze(-1)).any())


def test_native_model_shift_consistency_and_gradients() -> None:
    edges = _pixel_grid(50, u0=math.log(5000.0))
    knots = knot_vector(
        [(4990.0, 5110.0, 20.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    mu = float(edges[25])
    coeffs = _line_spline(knots, mu, 2.0 * DU_PIX)
    # dm/dζ = −∫ K S'(u − ζ): S' is the degree-2 spline on the inner knots.
    t = knots
    derivative = 3.0 * (coeffs[1:] - coeffs[:-1]) / (t[4:-1] - t[1:-4])
    zeta = torch.tensor(0.4 * DU_PIX, dtype=F64)
    probe = torch.linspace(-1.0, 1.0, 50, dtype=F64)
    for sigma in (DU_PIX, 0.3 * DU_PIX, 0.0):
        resp = pixel_response(edges, sigma)
        shifted = native_model(coeffs, knots, resp, zeta)
        rest = native_model(coeffs, knots, pixel_response(edges - zeta, sigma), 0.0)
        torch.testing.assert_close(shifted, rest, rtol=1e-11, atol=1e-12)

        z = zeta.clone().requires_grad_()
        (jac,) = torch.autograd.functional.jacobian(
            lambda x, resp=resp: native_model(coeffs, knots, resp, x), (z,)
        )
        analytic = -native_model(derivative, t[1:-1], resp, zeta, degree=2)
        torch.testing.assert_close(
            jac, analytic, rtol=1e-9, atol=1e-9 * float(analytic.abs().max())
        )
        eps = 1e-7
        fd = (
            (native_model(coeffs, knots, resp, zeta + eps) * probe).sum()
            - (native_model(coeffs, knots, resp, zeta - eps) * probe).sum()
        ) / (2 * eps)
        torch.testing.assert_close((jac * probe).sum(), fd, rtol=1e-6, atol=0)

    # The LSF width is differentiable too.
    weights = torch.randn(50, generator=torch.Generator().manual_seed(3), dtype=F64)

    def objective(width: torch.Tensor | float) -> torch.Tensor:
        return (
            native_model(coeffs, knots, pixel_response(edges, width), zeta) * weights
        ).sum()

    s = torch.tensor(DU_PIX, dtype=F64, requires_grad=True)
    (grad_s,) = torch.autograd.grad(objective(s), s)
    eps = 1e-4 * DU_PIX
    fd_s = (objective(DU_PIX + eps) - objective(DU_PIX - eps)) / (2 * eps)
    torch.testing.assert_close(grad_s, fd_s, rtol=1e-6, atol=0)

    resp = pixel_response(edges, DU_PIX)
    jac_c = torch.autograd.functional.jacobian(
        lambda x: native_model(x, knots, resp, zeta), coeffs
    )
    torch.testing.assert_close(jac_c @ coeffs, native_model(coeffs, knots, resp, zeta))


def _line_spline(knots: torch.Tensor, mu: float, width: float) -> torch.Tensor:
    """Least-squares spline coefficients for ``1 − 0.5 N(mu, width)``."""
    lo, hi = float(knots[3]), float(knots[-4])
    x = np.linspace(lo, hi, 20 * (knots.numel() - 4))
    y = 1.0 - 0.5 * np.exp(-0.5 * ((x - mu) / width) ** 2)
    spline = make_lsq_spline(x, y, knots.numpy(), k=3)
    return torch.as_tensor(spline.c, dtype=F64)


def test_native_model_recovers_rapidity_shift_without_phase_bias() -> None:
    edges = _pixel_grid(60, u0=math.log(5000.0))
    centres = 0.5 * (edges[:-1] + edges[1:])
    knots = knot_vector(
        [(4990.0, 5110.0, 10.0)], u_min=math.log(4990.0), u_max=math.log(5110.0)
    )
    mu = float(edges[30])
    coeffs = _line_spline(knots, mu, 2.5 * DU_PIX)
    resp = pixel_response(edges, DU_PIX)

    def centroid(zeta: float) -> float:
        depth = 1.0 - native_model(coeffs, knots, resp, zeta)
        return float((depth * centres).sum() / depth.sum())

    base = centroid(0.0)
    for phase in np.linspace(0.05, 0.95, 7):
        zeta = phase * DU_PIX
        assert abs(centroid(zeta) - base - zeta) / DU_PIX < 1e-3


@pytest.mark.parametrize("spacing_kms", [20.0, 7.0])
def test_fitted_rapidity_has_no_pixel_phase_bias(spacing_kms: float) -> None:
    """Gauss–Newton ζ at default settings against a wider-truncation reference."""
    knots = knot_vector(
        [(5000.0, 5200.0, spacing_kms)],
        u_min=math.log(4990.0),
        u_max=math.log(5210.0),
    )
    # A 30 km/s absorption line, unresolved by the 69 km/s pixels.
    coeffs = _line_spline(knots, math.log(5100.0), 30.0 / C_KM_S)
    edges = _pixel_grid(80, u0=math.log(5050.0))
    reference = pixel_response(edges, DU_PIX, n_sigma=8.0)
    resp = pixel_response(edges, DU_PIX)
    biases = []
    for phase in np.linspace(0.0, 1.0, 5):
        truth = float(phase * DU_PIX)
        data = native_model(coeffs, knots, reference, truth)
        zeta = torch.tensor(truth + 1.0e-6, dtype=F64)
        for _ in range(4):
            model, jac = (
                cast(torch.Tensor, t)
                for t in torch.autograd.functional.jvp(
                    lambda z: native_model(coeffs, knots, resp, z),
                    zeta,
                    torch.ones((), dtype=F64),
                )
            )
            zeta = zeta - (jac * (model - data)).sum() / (jac * jac).sum()
        biases.append((float(zeta) - truth) * C_KM_S * 1e3)
    # m/s; kernel-only quadrature gave ±14 m/s here.
    assert max(abs(x) for x in biases) < 1e-3


def test_native_model_batched_rapidities_and_failures() -> None:
    edges = _pixel_grid(20, u0=math.log(5000.0))
    knots = knot_vector(
        [(4980.0, 5045.0, 20.0)], u_min=math.log(4980.0), u_max=math.log(5045.0)
    )
    coeffs = torch.rand(3, knots.numel() - 4, dtype=F64) + 0.5
    single = pixel_response(edges, DU_PIX)
    resp = pixel_response(edges.expand(3, -1), DU_PIX)
    zetas = torch.tensor([0.0, 1e-4, -1e-4], dtype=F64)
    out = native_model(coeffs, knots, resp, zetas)
    assert out.shape == (3, 20)
    for i in range(3):
        torch.testing.assert_close(
            out[i], native_model(coeffs[i], knots, single, zetas[i])
        )
    # Templates share one spectrum's response and rapidity.
    assert native_model(coeffs, knots, single, 1e-4).shape == (3, 20)
    for bad in (zetas[:, None], zetas, torch.zeros(2, dtype=F64)):
        target = resp if bad.ndim == 2 or bad.numel() == 2 else single
        with pytest.raises(ValueError, match="without adding dimensions"):
            native_model(coeffs, knots, target, bad)
    with pytest.raises(ValueError, match="finite"):
        native_model(coeffs, knots, single, float("nan"))
    with pytest.raises(TypeError, match="zeta_total must be float64"):
        native_model(coeffs, knots, resp, torch.tensor(0.0, dtype=torch.float32))
    with pytest.raises(ValueError, match="outside the spline domain"):
        native_model(coeffs, knots, resp, 0.05)
    with pytest.raises(TypeError, match="PixelResponse"):
        native_operator(knots, object(), 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="outside"):
        native_operator(knots, resp, zetas, outside="clip")  # type: ignore[arg-type]
    far = native_operator(knots, resp, 0.05, outside="zero")
    assert not bool(far.covered.any()) and far.weight.numel() == 0
    assert torch.all(far.apply(coeffs) == 0)
    coeffs32 = coeffs.float()
    assert native_model(coeffs32, knots, resp, zetas).dtype == torch.float32


@pytest.mark.parametrize("sigma_pix", [0.05, 0.3, 0.9])
def test_native_model_gradient_with_edges_on_knots(sigma_pix: float) -> None:
    # Dyadic edges, knots and ζ make "pixel edge − ζ == breakpoint" exact, so
    # the merge produces zero-width pieces; their derivative must still see
    # the boxcar (the piece starts at the edge).
    step = 2.0**-10
    breaks = 8.5 + step * torch.arange(65, dtype=F64)
    knots = torch.cat([breaks[:1].repeat(3), breaks, breaks[-1:].repeat(3)])
    edges = 8.5 + 20 * step + 2.0**-11 * torch.arange(31, dtype=F64)
    zeta = torch.tensor(2.0**-11, dtype=F64)
    lowered = edges - zeta
    assert bool(torch.isin(lowered, breaks).any())  # the ties are real
    mu = float(breaks[32])
    coeffs = _line_spline(knots, mu, 3.0 * step)
    derivative = 3.0 * (coeffs[1:] - coeffs[:-1]) / (knots[4:-1] - knots[1:-4])
    resp = pixel_response(edges, sigma_pix * 2.0**-11)
    z = zeta.clone().requires_grad_()
    (jac,) = torch.autograd.functional.jacobian(
        lambda x: native_model(coeffs, knots, resp, x), (z,)
    )
    analytic = -native_model(derivative, knots[1:-1], resp, zeta, degree=2)
    scale = float(analytic.abs().max())
    torch.testing.assert_close(jac, analytic, rtol=1e-8, atol=1e-8 * scale)
    eps = 1e-9
    fd = (
        native_model(coeffs, knots, resp, zeta + eps)
        - native_model(coeffs, knots, resp, zeta - eps)
    ) / (2 * eps)
    torch.testing.assert_close(jac, fd, rtol=0, atol=1e-5 * scale)


@pytest.mark.parametrize("sigma_pix", [0.0, 0.05, 0.9, 3.0])
def test_native_operator_zeta_derivative_matches_the_derivative_spline(
    sigma_pix: float,
) -> None:
    # Fine knots (sigma ≫ h uses the quadrature rule) and coarse ones, two
    # spectra with their own ζ, one of them with edges exactly on knots.
    step = 2.0**-10
    breaks = 8.5 + step * torch.arange(65, dtype=F64)
    knots = torch.cat([breaks[:1].repeat(3), breaks, breaks[-1:].repeat(3)])
    edges = 8.5 + 20 * step + 2.0**-11 * torch.arange(31, dtype=F64)
    coeffs = _line_spline(knots, float(breaks[32]), 3.0 * step)
    derivative = 3.0 * (coeffs[1:] - coeffs[:-1]) / (knots[4:-1] - knots[1:-4])
    resp = pixel_response(torch.stack([edges, edges + 1.3e-5]), sigma_pix * 2.0**-11)
    zeta = torch.tensor([2.0**-11, -3.7e-4], dtype=F64)
    op = native_operator(knots, resp, zeta, return_derivative=True)
    plain = native_operator(knots, resp, zeta)
    assert torch.equal(op.weight, plain.weight) and plain.zeta_derivative is None
    got = op.apply_zeta_derivative(coeffs)
    analytic = -native_model(derivative, knots[1:-1], resp, zeta, degree=2)
    scale = float(analytic.abs().max())
    torch.testing.assert_close(got, analytic, rtol=0, atol=1e-9 * scale)
    eps = 1e-9
    fd = (
        native_model(coeffs, knots, resp, zeta + eps)
        - native_model(coeffs, knots, resp, zeta - eps)
    ) / (2 * eps)
    torch.testing.assert_close(got, fd, rtol=0, atol=1e-5 * scale)
    with pytest.raises(ValueError, match="return_derivative"):
        plain.apply_zeta_derivative(coeffs)


# ------------------------------------------------------------------ band layout


def _band_dense(op: BandOperator) -> torch.Tensor:
    """``[R, N_c]``; window slots past ``N_c`` must hold zeros."""
    n_rows, width = op.values.shape
    dense = torch.zeros(n_rows, op.n_coefficients + width, dtype=op.values.dtype)
    cols = op.start.long().cpu().unsqueeze(-1) + torch.arange(width)
    dense[torch.arange(n_rows).unsqueeze(-1), cols] = op.values.detach().cpu()
    assert not bool(dense[:, op.n_coefficients :].any())
    return dense[:, : op.n_coefficients]


def _coo_dense(op: NativeOperator, weight: torch.Tensor | None = None) -> torch.Tensor:
    n_rows = math.prod(op.batch_shape) * op.n_pixels
    dense = torch.zeros(n_rows, op.n_coefficients, dtype=F64)
    w = op.weight if weight is None else weight
    dense[op.row.cpu(), op.column.cpu()] = w.detach().cpu()
    return dense


def _band_case(
    device: torch.device | str = "cpu", *, outside: str = "raise"
) -> tuple[torch.Tensor, PixelResponse, torch.Tensor]:
    """Three ragged BOSS-like spectra: smooth σ, jittered σ, masked tail."""
    knots = _boss_knots(20.0)
    gen = torch.Generator().manual_seed(11)
    edges = torch.stack(
        [_pixel_grid(40, u0=math.log(8450.0) + 0.37 * k * DU_PIX) for k in range(3)]
    )
    sigma = torch.linspace(1.0, 1.9, 40, dtype=F64).expand(3, -1) * DU_PIX
    jitter = 1.0 + 0.8 * torch.rand(40, generator=gen, dtype=F64)
    sigma = torch.stack([sigma[0], sigma[1] * jitter, sigma[2]])
    mask = torch.ones(3, 40, dtype=torch.bool)
    mask[2, 31:] = False
    mask[1, 7] = False
    zeta = torch.tensor([0.0, 2.0e-4, -1.5e-4], dtype=F64)
    if outside == "zero":
        # The last spectrum runs off the right end of the domain.
        edges[2] = _pixel_grid(40, u0=math.log(8770.0))
    if torch.device(device).type == "mps":
        # The operator's coordinates are float64, which MPS does not have; the module
        # documents MPS as unsupported.
        pytest.skip("spectral_operator needs float64; MPS has none")
    response = pixel_response(edges.to(device), sigma.to(device), mask=mask.to(device))
    return knots.to(device), response, zeta.to(device)


@pytest.mark.needs_float64
@pytest.mark.parametrize("outside", ["raise", "zero"])
def test_band_operator_values_equal_coo_bitwise(
    compute_device: torch.device, outside: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Small chunks put rows of one spectrum in several build chunks.
    monkeypatch.setattr(spectral_operator, "_PIECE_CHUNK", 500)
    knots, response, zeta = _band_case(compute_device, outside=outside)
    kwargs = {"outside": outside, "return_derivative": True}
    coo = native_operator(knots, response, zeta, **kwargs)  # type: ignore[arg-type]
    band = native_operator(knots, response, zeta, layout="band", **kwargs)  # type: ignore[arg-type]
    assert isinstance(band, BandOperator) and band.values.dtype == F64
    assert band.batch_shape == coo.batch_shape and band.n_pixels == 40
    assert band.n_coefficients == coo.n_coefficients
    assert torch.equal(band.covered, coo.covered)
    assert band.start.dtype == torch.int32 and band.width.dtype == torch.int32
    counts = torch.bincount(coo.row.cpu(), minlength=120)
    assert torch.equal(band.width.cpu().long(), counts)
    assert band.band_width == int(counts.max())
    assert bool((band.start >= 0).all())
    assert bool((band.start.long() + band.width.long() <= band.n_coefficients).all())
    assert torch.equal(band.row_offsets.cpu(), torch.arange(4) * 40)
    exact = compute_device.type == "cpu"  # CUDA's COO coalescing is atomic
    atol = 0.0 if exact else 1e-15
    torch.testing.assert_close(_band_dense(band), _coo_dense(coo), rtol=0.0, atol=atol)
    assert band.zeta_values is not None and coo.zeta_derivative is not None
    zeta_band = _band_dense(replace(band, values=band.zeta_values))
    zeta_coo = _coo_dense(coo, coo.zeta_derivative)
    zeta_tol = 0.0 if exact else 1e-15 * float(zeta_coo.abs().max())
    torch.testing.assert_close(zeta_band, zeta_coo, rtol=0.0, atol=zeta_tol)
    plain = native_operator(knots, response, zeta, outside=outside, layout="band")  # type: ignore[arg-type]
    assert plain.zeta_values is None and torch.equal(plain.values, band.values)
    with pytest.raises(ValueError, match="return_derivative"):
        plain.apply_zeta_derivative(torch.ones(band.n_coefficients, dtype=F64))


@pytest.mark.needs_float64
def test_band_operator_apply_and_adjoint_match_coo(
    compute_device: torch.device,
) -> None:
    knots, response, zeta = _band_case(compute_device)
    coo = native_operator(knots, response, zeta, return_derivative=True)
    band = native_operator(knots, response, zeta, return_derivative=True, layout="band")
    n_c = band.n_coefficients
    gen = torch.Generator().manual_seed(2)
    for dtype, rtol in ((F64, 1e-12), (torch.float32, 2e-6)):
        op = band.to(dtype=dtype)
        for c_shape in ((n_c,), (3, n_c), (4, 1, n_c), (4, 3, n_c), (2, 1, 1, n_c)):
            c = torch.randn(c_shape, generator=gen, dtype=F64).to(compute_device)
            ref = coo.apply(c)
            got = op.apply(c.to(dtype))
            assert got.dtype == dtype and got.shape == ref.shape
            scale = float(ref.abs().max())
            assert float((got.double() - ref).abs().max()) <= rtol * scale
            ref_z = coo.apply_zeta_derivative(c)
            got_z = op.apply_zeta_derivative(c.to(dtype)).double()
            assert float((got_z - ref_z).abs().max()) <= rtol * float(ref_z.abs().max())
        for y_shape in ((3, 40), (5, 3, 40), (40,), (2, 1, 40)):
            y = torch.randn(y_shape, generator=gen, dtype=F64).to(compute_device)
            ref = coo.adjoint(y)
            scale = float(ref.abs().max())
            for method in ("auto", "jloop", "gather", "scatter"):
                got = op.adjoint(y.to(dtype), per_group=True, method=method)  # type: ignore[arg-type]
                assert got.dtype == dtype and got.shape == ref.shape
                assert float((got.double() - ref).abs().max()) <= rtol * scale
                summed = op.adjoint(y.to(dtype), method=method).double()  # type: ignore[arg-type]
                expect = ref.sum(dim=-2)
                assert summed.shape == expect.shape
                assert float((summed - expect).abs().max()) <= 2 * rtol * scale
    with pytest.raises(ValueError, match="trailing axis"):
        band.apply(torch.ones(n_c - 1, dtype=F64, device=compute_device))
    with pytest.raises(ValueError, match="does not broadcast"):
        band.apply(torch.ones(2, n_c, dtype=F64, device=compute_device))
    with pytest.raises(TypeError, match="floating"):
        band.adjoint(torch.ones(40, dtype=torch.int64, device=compute_device))
    with pytest.raises(ValueError, match="method"):
        band.adjoint(torch.ones(40, dtype=F64, device=compute_device), method="csr")  # type: ignore[arg-type]


@pytest.mark.needs_float64
def test_band_operator_adjoint_identity_and_row_sums(
    compute_device: torch.device,
) -> None:
    knots, response, zeta = _band_case(compute_device, outside="zero")
    band = native_operator(knots, response, zeta, outside="zero", layout="band")
    gen = torch.Generator().manual_seed(4)
    c = torch.randn(2, 3, band.n_coefficients, generator=gen, dtype=F64)
    y = torch.randn(2, 3, 40, generator=gen, dtype=F64)
    c, y = c.to(compute_device), y.to(compute_device)
    lhs = (band.apply(c) * y).sum()
    for method in ("auto", "jloop", "gather", "scatter"):
        rhs = (c * band.adjoint(y, per_group=True, method=method)).sum()  # type: ignore[arg-type]
        torch.testing.assert_close(lhs, rhs, rtol=1e-12, atol=0.0)
    dense = _band_dense(band)
    sums = band.abs_row_sums()
    assert sums.shape == (3, 40)
    torch.testing.assert_close(
        sums.cpu().reshape(-1), dense.abs().sum(-1), rtol=1e-15, atol=0.0
    )
    # Covered rows sum to one; attenuated and masked rows do not.
    covered = band.covered.cpu().reshape(-1)
    assert bool(covered.any()) and not bool(covered[80:].all())
    torch.testing.assert_close(
        dense.sum(-1)[covered],
        torch.ones(int(covered.sum()), dtype=F64),
        atol=1e-13,
        rtol=0,
    )


def _tiny_band() -> BandOperator:
    """Two spectra of six pixels on 30 coefficients, starts stepping back in one."""
    breaks = 8.5 + 2.0**-9 * torch.arange(28, dtype=F64)
    knots = torch.cat([breaks[:1].repeat(3), breaks, breaks[-1:].repeat(3)])
    edges = 8.5 + 10 * 2.0**-9 + 1.5 * 2.0**-9 * torch.arange(7, dtype=F64)
    sigma = torch.tensor(
        [[1.0, 1.0, 1.2, 1.2, 1.4, 1.4], [1.0, 3.0, 0.5, 1.0, 2.5, 0.2]]
    )
    response = pixel_response(edges.expand(2, -1), sigma.to(F64) * 2.0**-9, n_sigma=2.0)
    band = native_operator(
        knots, response, torch.tensor([0.0, 1e-3], dtype=F64), layout="band"
    )
    assert band.strictly_increasing.tolist() == [True, False]
    return band


@pytest.mark.needs_float64
def test_band_operator_gradients() -> None:
    band = _tiny_band()
    n_c = band.n_coefficients
    gen = torch.Generator().manual_seed(8)
    c_shared = torch.randn(2, 1, n_c, generator=gen, dtype=F64, requires_grad=True)
    c_group = torch.randn(2, n_c, generator=gen, dtype=F64, requires_grad=True)
    y = torch.randn(2, 2, 6, generator=gen, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(band.apply, (c_shared,))
    assert torch.autograd.gradcheck(band.apply, (c_group,))
    assert torch.autograd.gradgradcheck(band.apply, (c_group,))
    methods: tuple[AdjointMethod, ...] = ("auto", "jloop", "gather")
    for method in methods:
        for per_group in (True, False):

            def adjoint(v, method: AdjointMethod = method, per_group=per_group):
                return band.adjoint(v, per_group=per_group, method=method)

            assert torch.autograd.gradcheck(adjoint, (y,))
    assert torch.autograd.gradgradcheck(band.adjoint, (y,))
    # The values are differentiable too.
    values = band.values.clone().requires_grad_()

    def through_values(v: torch.Tensor) -> tuple[torch.Tensor, ...]:
        op = replace(band, values=v)
        return (
            op.apply(c_shared.detach()),
            op.apply(c_group.detach()),
            op.adjoint(y.detach()),
        )

    assert torch.autograd.gradcheck(through_values, (values,))


@pytest.mark.needs_float64
def test_band_operator_build_is_differentiable() -> None:
    """Gradients reach ζ and σ through the checkpointed build, as with COO."""
    knots = _boss_knots(20.0)
    edges = torch.stack(
        [_pixel_grid(12, u0=math.log(8500.0) + k * 1e-5) for k in range(2)]
    )
    gen = torch.Generator().manual_seed(1)
    coeffs = torch.randn(knots.numel() - 4, generator=gen, dtype=F64)
    probe = torch.randn(2, 12, generator=gen, dtype=F64)

    def model(z: torch.Tensor, s: torch.Tensor, layout: str) -> torch.Tensor:
        resp = pixel_response(edges, s)
        op = native_operator(knots, resp, z, layout=layout)  # type: ignore[call-overload]
        return (
            op.apply(coeffs) + op.adjoint(probe, per_group=True)[..., 300:312]
            if (layout == "band")
            else op.apply(coeffs) + op.adjoint(probe)[..., 300:312]
        )

    z = torch.tensor([1e-4, -2e-4], dtype=F64, requires_grad=True)
    s = torch.linspace(0.8, 1.9, 12, dtype=F64).expand(2, -1) * DU_PIX
    s = s.clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: model(a, b, "band"), (z, s))
    gb = torch.autograd.grad((model(z, s, "band") * probe).sum(), (z, s))
    gc = torch.autograd.grad((model(z, s, "coo") * probe).sum(), (z, s))
    for a, b in zip(gb, gc, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12 * float(b.abs().max()))


@pytest.mark.needs_float64
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_band_operator_degrees_and_repeated_knots(degree: int) -> None:
    breaks = [0.0, 0.1, 0.25, 0.25, 0.3, 0.55, 0.6, 0.9, 1.0]
    knots = torch.tensor([0.0] * degree + breaks + [1.0] * degree, dtype=F64)
    edges = torch.linspace(0.2, 0.8, 13, dtype=F64)
    sigma = torch.tensor([0.0, 0.003, 0.01, 0.03, 0.06, 0.12] * 2, dtype=F64)
    response = pixel_response(edges, sigma, n_sigma=1.5)
    coo = native_operator(knots, response, 0.02, degree=degree)
    band = native_operator(knots, response, 0.02, degree=degree, layout="band")
    assert torch.equal(_band_dense(band), _coo_dense(coo))
    c = torch.randn(knots.numel() - degree - 1, dtype=F64)
    torch.testing.assert_close(band.apply(c), coo.apply(c), rtol=1e-12, atol=1e-14)
    y = torch.randn(12, dtype=F64)
    torch.testing.assert_close(band.adjoint(y), coo.adjoint(y), rtol=1e-12, atol=1e-14)
    bound = band_width_bound(knots, response, zeta_total=0.02, degree=degree)
    assert bool((band.width <= bound).all())
    # Degree 0 (piecewise constant) is refused, as for the COO layout.
    with pytest.raises(ValueError, match="degree"):
        native_operator(knots, response, 0.02, degree=0, layout="band")


@pytest.mark.needs_float64
@pytest.mark.parametrize("wdisp", [1.6, 1.96, 2.1])
def test_band_width_bound_is_exact_on_boss_grids(wdisp: float) -> None:
    """``⌊(Δ + 2nσ)/h⌋ + p + 2`` is never exceeded and is attained."""
    knots = knot_vector(
        [(3000.0, 6200.0, 20.0)], u_min=math.log(3000.0), u_max=math.log(6200.0)
    )
    edges = torch.stack(
        [_pixel_grid(600, u0=math.log(4000.0) + k * 1e-5) for k in range(4)]
    )
    sigma = sigma_u_from_wdisp(torch.full((4, 600), wdisp, dtype=F64))
    response = pixel_response(edges, sigma)
    zeta = torch.tensor([0.0, 0.05, 0.1, 0.17], dtype=F64)
    band = native_operator(knots, response, zeta, layout="band")
    width = band.width.long().reshape(4, 600)
    for bound in (
        band_width_bound(knots, response, zeta_total=zeta),
        band_width_bound(knots, response),
    ):
        assert bound.shape == (4, 600)
        assert int((width - bound).max()) == 0  # zero excess, attained
    h = float(torch.diff(knots).max())
    expect = math.floor((DU_PIX + 12.0 * float(sigma[0, 0])) / h) + 5
    assert band.band_width == expect == int(band_width_bound(knots, response).max())
    # max_width fails closed; the exact bound is always enough.
    native_operator(knots, response, zeta, layout="band", max_width=expect)
    with pytest.raises(ValueError, match="max_width"):
        native_operator(knots, response, zeta, layout="band", max_width=expect - 1)
    masked = pixel_response(edges, sigma, mask=torch.arange(600) < 300)
    assert int(band_width_bound(knots, masked)[:, 300:].abs().max()) == 0


@pytest.mark.needs_float64
@pytest.mark.parametrize("degree", [1, 2, 3, 5])
def test_band_width_bound_counts_repeated_interior_knots(degree: int) -> None:
    """Each copy of an interior knot adds a basis function the row touches."""
    for m in range(1, degree + 2):
        inner = [0.1 * i for i in range(1, 10) for _ in range(m if 4 <= i <= 6 else 1)]
        knots = torch.tensor(
            [0.0] * (degree + 1) + inner + [1.0] * (degree + 1), dtype=F64
        )
        edges = torch.linspace(0.33, 0.67, 18, dtype=F64)
        response = pixel_response(
            edges, torch.full((17,), 0.01, dtype=F64), n_sigma=3.0
        )
        free = band_width_bound(knots, response, degree=degree)
        widest = 0
        for zeta in torch.linspace(-0.25, 0.25, 41, dtype=F64).tolist():
            band = native_operator(knots, response, zeta, degree=degree, layout="band")
            exact = band_width_bound(knots, response, zeta_total=zeta, degree=degree)
            assert torch.equal(band.width.long(), exact)  # the count is exact
            assert bool((exact <= free).all())  # and the ζ-free bound holds
            native_operator(
                knots,
                response,
                zeta,
                degree=degree,
                layout="band",
                max_width=int(exact.max()),
            )
            widest = max(widest, band.band_width)
        # A support (L = 0.08 < h) holds one breakpoint: p + 1 + m columns, m − 1
        # more than ⌊L/h⌋ + p + 2, and the free bound is attained.
        assert widest == int(free.max()) == degree + 1 + m
    # zeta_total is keyword-only: a positional third argument is refused.
    with pytest.raises(TypeError):
        band_width_bound(knots, response, 3)  # type: ignore[misc]
    # zeta_total is checked as in native_operator: finite, no added dimensions.
    with pytest.raises(ValueError, match="must be finite"):
        band_width_bound(knots, response, zeta_total=float("nan"), degree=degree)
    with pytest.raises(ValueError, match="without adding dimensions"):
        band_width_bound(
            knots, response, zeta_total=torch.zeros(3, dtype=F64), degree=degree
        )


@pytest.mark.needs_float64
def test_band_adjoint_ignores_masked_rows(compute_device: torch.device) -> None:
    """Non-finite ``y`` on pixels without entries stays out of ``Wᵀ y``, as in COO."""
    knots, response, zeta = _band_case(compute_device)
    coo = native_operator(knots, response, zeta)
    band = native_operator(knots, response, zeta, layout="band")
    gen = torch.Generator().manual_seed(3)
    y = torch.randn(3, 40, generator=gen, dtype=F64).to(compute_device)
    y[~response.mask] = float("nan")
    expect = coo.adjoint(y)
    assert bool(torch.isfinite(expect).all())
    methods: tuple[AdjointMethod, ...] = ("auto", "jloop", "gather", "scatter")
    for method in methods:
        got = band.adjoint(y, per_group=True, method=method)
        torch.testing.assert_close(got, expect, rtol=1e-12, atol=1e-14)
    # A NaN on a modelled pixel still propagates, in both layouts.
    y[0, 5] = float("nan")
    assert not bool(torch.isfinite(band.adjoint(y, per_group=True)).all())


def test_band_layout_refuses_invalid_arguments() -> None:
    knots, response, zeta = _band_case()
    with pytest.raises(ValueError, match="layout"):
        native_operator(knots, response, zeta, layout="csr")  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="max_width needs"):
        native_operator(knots, response, zeta, max_width=90)  # type: ignore[call-overload]
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError, match="max_width must"):
            native_operator(knots, response, zeta, layout="band", max_width=bad)  # type: ignore[arg-type]
    # int32 columns: N_c >= 2**31 is refused before anything is allocated.
    huge = torch.zeros(1, dtype=F64).expand(2**31 + 4)
    with pytest.raises(ValueError, match=r"2\*\*31"):
        native_operator(huge, response, zeta, layout="band")
    band = native_operator(knots, response, zeta, layout="band")
    with pytest.raises(TypeError, match="floating"):
        band.to(dtype=torch.int32)


@pytest.mark.needs_float64
def test_band_operator_starts_and_adjoint_determinism(
    compute_device: torch.device,
) -> None:
    knots, response, zeta = _band_case(compute_device, outside="zero")
    band = native_operator(knots, response, zeta, outside="zero", layout="band")
    # Smooth σ: increasing starts; jittered σ steps back. The last spectrum
    # reaches the domain end, where windows run past N_c (zero slots).
    assert band.strictly_increasing.tolist() == [True, False, True]
    start = band.start.cpu().long().reshape(3, 40)
    assert bool((start[1, 1:] < start[1, :-1]).any())
    assert int(start[2].max()) + band.band_width > band.n_coefficients
    gen = torch.Generator().manual_seed(6)
    for shape in ((3, 40), (16, 3, 40)):
        y = torch.randn(shape, generator=gen, dtype=F64).to(compute_device)
        ref = band.adjoint(y, per_group=True, method="scatter")
        for method in ("auto", "jloop", "gather"):
            got = band.adjoint(y, per_group=True, method=method)  # type: ignore[arg-type]
            torch.testing.assert_close(
                got, ref, rtol=0, atol=1e-12 * float(ref.abs().max())
            )
    if compute_device.type != "cuda":
        return
    # Without deterministic mode, gather and the j-loop on flagged spectra
    # repeat bitwise: no output takes two nonzero atomics in one launch.
    y = torch.randn(16, 3, 40, generator=gen, dtype=F64).to(compute_device)
    flagged = y * band.strictly_increasing.unsqueeze(-1)
    for method, rhs in (("jloop", flagged), ("gather", y), ("auto", y)):
        runs = [band.adjoint(rhs, method=method) for _ in range(3)]  # type: ignore[arg-type]
        assert all(torch.equal(runs[0], r) for r in runs[1:])


@pytest.mark.needs_float64
@pytest.mark.filterwarnings("ignore:Sparse:UserWarning")
def test_band_operator_to_csr_matches_coo_csr_bitwise() -> None:
    knots, response, zeta = _band_case(outside="zero")
    coo = native_operator(knots, response, zeta, outside="zero")
    band = native_operator(knots, response, zeta, outside="zero", layout="band")
    n_rows, n_c = 120, band.n_coefficients
    crow = torch.zeros(n_rows + 1, dtype=torch.int64)
    crow[1:] = torch.bincount(coo.row, minlength=n_rows).cumsum(0)
    gen = torch.Generator().manual_seed(9)
    for dtype in (F64, torch.float32):
        ref = torch.sparse_csr_tensor(
            crow.to(torch.int32),
            coo.column.to(torch.int32),
            coo.weight.to(dtype),
            size=(n_rows, n_c),
        )
        csr = band.to_csr(dtype)
        assert csr.shape == (n_rows, n_c) and csr.dtype == dtype
        # The same CSR as the COO layout, so every product is bitwise equal.
        assert torch.equal(csr.crow_indices(), ref.crow_indices())
        assert torch.equal(csr.col_indices(), ref.col_indices())
        assert torch.equal(csr.values(), ref.values())
        padded = band.to_csr(dtype, padded=True)
        # Windows that run past N_c (the last spectrum) are cut there.
        stored = (n_c - band.start.long()).clamp(max=band.band_width)
        assert bool((stored < band.band_width).any())
        assert padded.values().numel() == int(stored.sum())
        for k in (1, 16):
            x = torch.randn(n_c, k, generator=gen, dtype=dtype)
            expect = torch.sparse.mm(ref, x)
            assert torch.equal(torch.sparse.mm(csr, x), expect)
            rtol = 1e-15 if dtype == F64 else 1e-6
            torch.testing.assert_close(
                torch.sparse.mm(padded, x),
                expect,
                rtol=0,
                atol=rtol * float(expect.abs().max()),
            )
    # No window past N_c and the same dtype: the padded CSR shares the values.
    inside = native_operator(*_band_case(), layout="band")
    assert bool((inside.start.long() + inside.band_width <= n_c).all())
    padded = inside.to_csr(padded=True)
    assert padded.values().data_ptr() == inside.values.data_ptr()
    assert padded.crow_indices().dtype == torch.int32


def test_band_operator_to_device_and_dtype(compute_device: torch.device) -> None:
    """A float32 band built on CPU runs apply and adjoint on every device."""
    knots, response, zeta = _band_case()
    coo = native_operator(knots, response, zeta)
    band = native_operator(knots, response, zeta, layout="band", return_derivative=True)
    moved = band.to(compute_device, torch.float32)
    assert moved.values.device.type == compute_device.type
    assert moved.values.dtype == torch.float32 and moved.zeta_values is not None
    assert moved.zeta_values.dtype == torch.float32
    assert moved.start.dtype == torch.int32 and moved.width.dtype == torch.int32
    n_rows, w = band.values.shape
    assert band.nbytes == n_rows * (2 * 8 * w + 8)
    assert moved.nbytes == n_rows * (2 * 4 * w + 8)
    gen = torch.Generator().manual_seed(3)
    c = torch.randn(4, 1, band.n_coefficients, generator=gen, dtype=F64)
    y = torch.randn(3, 40, generator=gen, dtype=F64)
    ref_c, ref_y = coo.apply(c), coo.adjoint(y).sum(0)
    got_c = moved.apply(c.float().to(compute_device)).cpu().double()
    got_y = moved.adjoint(y.float().to(compute_device)).cpu().double()
    assert float((got_c - ref_c).abs().max()) <= 2e-6 * float(ref_c.abs().max())
    assert float((got_y - ref_y).abs().max()) <= 2e-6 * float(ref_y.abs().max())


@pytest.mark.needs_float64
def test_band_operator_row_chunks_do_not_change_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    band = native_operator(*_band_case(), layout="band")
    gen = torch.Generator().manual_seed(12)
    c = torch.randn(3, 1, band.n_coefficients, generator=gen, dtype=F64)
    y = torch.randn(3, 3, 40, generator=gen, dtype=F64)
    ref_c, ref_y = band.apply(c), band.adjoint(y, method="jloop")
    monkeypatch.setattr(spectral_operator, "_BAND_CHUNK", 50)
    assert torch.equal(band.apply(c), ref_c)  # row-local: bitwise
    scale = float(ref_y.abs().max())
    torch.testing.assert_close(
        band.adjoint(y, method="jloop"), ref_y, rtol=0, atol=1e-13 * scale
    )


@pytest.mark.needs_float64
def test_band_operator_keep_rows_matches_dropped_coo_entries() -> None:
    """Dropping pixels equals dropping their COO entries, CSR included."""
    knots = knot_vector(
        [(5000.0, 5060.0, 20.0)], u_min=math.log(5000.0), u_max=math.log(5060.0)
    )
    # The first spectrum runs off the left end: its clipped rows share start 0.
    edges = torch.stack(
        [_pixel_grid(40, u0=math.log(4995.0)), _pixel_grid(40, u0=math.log(5010.0))]
    )
    response = pixel_response(edges, DU_PIX)
    zeta = torch.zeros(2, dtype=F64)
    coo = native_operator(knots, response, zeta, outside="zero")
    band = native_operator(
        knots, response, zeta, outside="zero", layout="band", return_derivative=True
    )
    assert band.strictly_increasing.tolist() == [False, True]
    kept = band.keep_rows(band.covered)
    assert kept.strictly_increasing.tolist() == [True, True]
    assert torch.equal(kept.width.long(), band.width.long() * band.covered.reshape(-1))
    keep = band.covered.reshape(-1)[coo.row]
    n_rows, n_c = 80, band.n_coefficients
    crow = torch.zeros(n_rows + 1, dtype=torch.int64)
    crow[1:] = torch.bincount(coo.row[keep], minlength=n_rows).cumsum(0)
    csr = kept.to_csr(torch.float32)
    assert torch.equal(csr.crow_indices().long(), crow)
    assert torch.equal(csr.col_indices().long(), coo.column[keep])
    assert torch.equal(csr.values(), coo.weight[keep].float())
    c = torch.randn(n_c, generator=torch.Generator().manual_seed(1), dtype=F64)
    expect = torch.where(band.covered, coo.apply(c), 0.0)
    torch.testing.assert_close(kept.apply(c), expect, rtol=1e-12, atol=1e-14)
    assert kept.zeta_values is not None
    assert not bool(kept.zeta_values[~band.covered.reshape(-1)].any())
    with pytest.raises(ValueError, match="shape"):
        band.keep_rows(band.covered[0])
    with pytest.raises(TypeError, match="bool"):
        band.keep_rows(band.covered.to(torch.int64))


@pytest.mark.needs_float64
@pytest.mark.parametrize("at_once", [1, 1 << 10, 1 << 24])
def test_band_adjoint_auto_mixes_jloop_and_gather(
    at_once: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off CPU, ``auto`` gathers unflagged spectra; the kernel is checked on CPU,
    with one and with several rows of every output in a step."""
    monkeypatch.setattr(spectral_operator, "_GATHER_CHUNK", at_once)
    band = native_operator(*_band_case(), layout="band")
    assert band.strictly_increasing.tolist() == [True, False, True]
    y = torch.randn(120, 4, generator=torch.Generator().manual_seed(5), dtype=F64)
    index = band._index()
    ref = spectral_operator._band_adjoint(band.values, y, index, "scatter")
    scale = float(ref.abs().max())
    for method in ("auto", "gather", "jloop"):
        got = spectral_operator._band_adjoint(band.values, y, index, method)
        torch.testing.assert_close(got, ref, rtol=0, atol=1e-13 * scale)
    # On CPU the public auto is the j-loop, deterministic everywhere there.
    yb = y.T.reshape(4, 3, 40)
    assert torch.equal(band.adjoint(yb), band.adjoint(yb, method="jloop"))
