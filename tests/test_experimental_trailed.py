"""Tests for torchsky.experimental.trailed (T3: trailed rendering and matched sums)."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from torchsky.experimental.matched import MatchedExposure
from torchsky.experimental.record import Response
from torchsky.experimental.render import PSFModes, Renderer
from torchsky.experimental.trailed import TrailedRenderer, _gauss_legendre_segment


def test_gauss_legendre_integrates_polynomials_exact() -> None:
    u, w = _gauss_legendre_segment(n_segments=3, order=4, dtype=torch.float64)
    assert abs(float(w.sum()) - 1.0) < 1e-14
    # Exact for polynomials up to degree 2*4 - 1 = 7 on [-0.5, 0.5]
    for p in range(8):
        num = float((w * u.pow(p)).sum())
        exact = 0.0 if p % 2 == 1 else (0.5**p) / (p + 1)
        assert abs(num - exact) < 1e-14


def test_trailed_renderer_zero_displacement_matches_point_renderer() -> None:
    psf = PSFModes.gaussian(1.4, oversample=8, half_width=8, shape_modes=True)
    shape = (48, 48)
    r_pt = Renderer(psf, shape, dtype=torch.float64)
    r_tr = TrailedRenderer(psf, shape, dtype=torch.float64)

    centers = torch.tensor([[20.3, 24.7], [31.1, 15.8]], dtype=torch.float64)
    disp = torch.zeros_like(centers)
    amps = torch.tensor([[120.0, 4.0, -2.5], [80.0, -1.5, 3.0]], dtype=torch.float64)

    zeros_cov = torch.zeros((2, 2, 2), dtype=torch.float64)
    img_pt = r_pt(centers, zeros_cov, amps)
    img_tr = r_tr(centers, disp, amps)
    assert torch.allclose(img_tr, img_pt, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "disp",
    [
        [0.0, 0.0],
        [1.7, -0.9],
        [9.4, 5.2],
        [-14.3, 0.0],
    ],
)
def test_trailed_renderer_flux_conservation_and_dense_parity(disp: list[float]) -> None:
    psf = PSFModes.gaussian(1.3, oversample=8, half_width=8, dtype=torch.float64)
    shape = (64, 64)
    tr = TrailedRenderer(psf, shape, dtype=torch.float64)
    pt = Renderer(psf, shape, dtype=torch.float64)

    c = torch.tensor([[31.4, 30.8]], dtype=torch.float64)
    d = torch.tensor([disp], dtype=torch.float64)
    flux = torch.tensor([250.0], dtype=torch.float64)

    img = tr.render(c, d, flux)
    # Total flux conserved to float64 precision (well inside image borders)
    assert abs(float(img.sum()) - 250.0) < 1e-6

    # Compare against dense 400-point midpoint Riemann average through Renderer
    n_dense = 400
    u_dense = (torch.arange(n_dense, dtype=torch.float64) + 0.5) / n_dense - 0.5
    c_dense = c + u_dense[:, None] * d
    a_dense = torch.full((n_dense, 1), 250.0 / n_dense, dtype=torch.float64)
    zeros_cov = torch.zeros((n_dense, 2, 2), dtype=torch.float64)
    ref = pt(c_dense, zeros_cov, a_dense)
    peak = float(ref.max())
    assert float((img - ref).abs().max()) < 2e-5 * peak


def test_trailed_renderer_exact_adjoint_and_gradcheck() -> None:
    psf = PSFModes.gaussian(1.4, oversample=8, half_width=6, shape_modes=True)
    shape = (36, 36)
    tr = TrailedRenderer(psf, shape, dtype=torch.float64)

    torch.manual_seed(7)
    centers = torch.tensor([[16.3, 18.2], [22.1, 14.7]], dtype=torch.float64)
    disp = torch.tensor([[4.2, -2.1], [-1.5, 3.6]], dtype=torch.float64)
    amps = torch.tensor([[12.0, 0.8, -0.4], [9.5, -0.3, 0.6]], dtype=torch.float64)
    probe = torch.randn(shape, dtype=torch.float64)

    # Algebraic transpose check: <render(a), probe> == <a, adjoint(probe)>
    lhs = float((tr.render(centers, disp, amps) * probe).sum())
    rhs = float((amps * tr.adjoint(centers, disp, probe)).sum())
    assert abs(lhs - rhs) < 1e-11 * max(1.0, abs(lhs))

    # Spatially varying Response adjoint check
    def weights_fn(x: Tensor, y: Tensor) -> Tensor:
        return torch.stack(
            [torch.ones_like(x), 0.01 * (x - 18.0), 0.01 * (y - 18.0)], dim=-1
        )

    resp = Response(psf, weights=weights_fn)
    flux = torch.tensor([12.0, 9.5], dtype=torch.float64)
    lhs_r = float((tr.render(centers, disp, flux, response=resp) * probe).sum())
    rhs_r = float((flux * tr.adjoint(centers, disp, probe, response=resp)).sum())
    assert abs(lhs_r - rhs_r) < 1e-11 * max(1.0, abs(lhs_r))

    # Autograd gradcheck on centers, displacements, amplitudes
    c_g = centers[:1].clone().requires_grad_(True)
    d_g = disp[:1].clone().requires_grad_(True)
    a_g = amps[:1].clone().requires_grad_(True)

    def fn(c_in: Tensor, d_in: Tensor, a_in: Tensor) -> Tensor:
        return (tr.render(c_in, d_in, a_in) * probe).sum()

    assert torch.autograd.gradcheck(fn, (c_g, d_g, a_g), eps=1e-6, atol=1e-4, rtol=1e-4)


def test_trailed_matched_values_parity_flux_recovery_and_noise() -> None:
    psf = PSFModes.gaussian(1.3, oversample=8, half_width=7, dtype=torch.float64)
    shape = (64, 64)
    tr = TrailedRenderer(psf, shape, dtype=torch.float64)

    # Spatially varying variance + bad column crossing one of the trails
    torch.manual_seed(11)
    var = 4.0 + 0.5 * torch.rand(shape, dtype=torch.float64)
    mask = torch.ones(shape, dtype=torch.bool)
    mask[:, 32] = False  # bad column directly across a trail

    centers = torch.tensor(
        [[18.4, 21.7], [31.6, 33.2], [44.2, 42.9]], dtype=torch.float64
    )
    disp = torch.tensor([[0.0, 0.0], [10.5, -4.2], [-6.1, 7.8]], dtype=torch.float64)
    fluxes = torch.tensor([150.0, 320.0, 210.0], dtype=torch.float64)

    # 1. Noiseless flux recovery (including across a masked bad column!)
    clean_img = tr.render(centers, disp, fluxes)
    me = MatchedExposure(clean_img, var, psf, mask=mask)
    mv = me.at(centers[:, 0], centers[:, 1], dx=disp[:, 0], dy=disp[:, 1])
    assert bool(mv.valid.all())
    assert torch.allclose(mv.flux, fluxes, rtol=2e-4, atol=1e-2)

    # 2. Zero displacement matches MatchedExposure.at(..., mode="direct") exactly
    mv_pt = me.at(centers[:1, 0], centers[:1, 1], mode="direct")
    assert abs(float(mv.psi[0] - mv_pt.psi[0])) < 1e-10
    assert abs(float(mv.phi[0] - mv_pt.phi[0])) < 1e-10

    # 3. Trailing loss sanity: longer trail has strictly smaller phi than stationary point
    mv_zero = me.at(
        centers[2:3, 0], centers[2:3, 1], dx=torch.zeros(1), dy=torch.zeros(1)
    )
    assert float(mv.phi[2]) < 0.5 * float(mv_zero.phi[0])

    # 4. Unit-variance noise property: E[z^2] == 1 on pure Gaussian noise
    n_trials = 64
    z_list = []
    for s in range(n_trials):
        g = torch.Generator().manual_seed(1000 + s)
        noise = torch.randn(shape, generator=g, dtype=torch.float64) * torch.sqrt(var)
        me_n = MatchedExposure(noise, var, psf, mask=mask)
        mv_n = me_n.at(centers[:, 0], centers[:, 1], dx=disp[:, 0], dy=disp[:, 1])
        z_list.append(mv_n.snr)
    zs = torch.stack(z_list)
    assert abs(float(zs.mean())) < 0.25
    assert abs(float(zs.square().mean()) - 1.0) < 0.25


def test_trailed_matched_values_gradcheck_and_spatially_varying_psf() -> None:
    psf = PSFModes.gaussian(1.4, oversample=8, half_width=6, shape_modes=True)
    shape = (48, 48)

    def weights_fn(x: Tensor, y: Tensor) -> Tensor:
        return torch.stack(
            [torch.ones_like(x), 0.008 * (x - 24.0), -0.006 * (y - 24.0)], dim=-1
        )

    resp = Response(psf, weights=weights_fn)
    tr = TrailedRenderer(psf, shape, dtype=torch.float64)

    c = torch.tensor([[23.4, 25.3]], dtype=torch.float64)
    d = torch.tensor([[6.2, -3.4]], dtype=torch.float64)
    flux = torch.tensor([180.0], dtype=torch.float64)
    img = tr.render(c, d, flux, response=resp)
    var = torch.full(shape, 2.5, dtype=torch.float64)
    me = MatchedExposure(img, var, resp)

    mv = me.at(c[:, 0], c[:, 1], dx=d[:, 0], dy=d[:, 1])
    assert abs(float(mv.flux[0]) - 180.0) / 180.0 < 5e-4

    # Gradcheck through MatchedExposure.at(..., dx=, dy=) w.r.t. (x, y, dx, dy)
    x_g = torch.tensor([23.42], dtype=torch.float64, requires_grad=True)
    y_g = torch.tensor([25.31], dtype=torch.float64, requires_grad=True)
    dx_g = torch.tensor([6.15], dtype=torch.float64, requires_grad=True)
    dy_g = torch.tensor([-3.38], dtype=torch.float64, requires_grad=True)

    def score(xi: Tensor, yi: Tensor, dxi: Tensor, dyi: Tensor) -> Tensor:
        res = me.at(xi, yi, dx=dxi, dy=dyi)
        return (res.psi + 0.5 * res.phi).sum()

    assert torch.autograd.gradcheck(
        score, (x_g, y_g, dx_g, dy_g), eps=1e-5, atol=1e-3, rtol=1e-3
    )
    # Check render_endpoints convenience matches render
    img_ep = tr.render_endpoints(c - 0.5 * d, c + 0.5 * d, flux, response=resp)
    assert torch.allclose(img_ep, img, atol=1e-12)
    assert math.isfinite(float(mv.snr[0]))

    # Gradcheck through TrailedRenderer with spatially varying Response
    c_r = c.clone().requires_grad_(True)
    d_r = d.clone().requires_grad_(True)
    f_r = flux.clone().requires_grad_(True)
    probe = torch.linspace(-1.0, 1.0, shape[0] * shape[1], dtype=torch.float64).reshape(
        shape
    )

    def render_resp_fn(ci: Tensor, di: Tensor, fi: Tensor) -> Tensor:
        return (tr.render(ci, di, fi, response=resp) * probe).sum()

    assert torch.autograd.gradcheck(
        render_resp_fn, (c_r, d_r, f_r), eps=1e-6, atol=1e-4, rtol=1e-4
    )


def test_trailed_edge_cases_nan_oob_empty_and_float32() -> None:
    """Verify NaN/OOB batch entries, empty batches, non-finite renderer guard, and float32."""
    psf = PSFModes.gaussian(1.3, oversample=8, half_width=6, dtype=torch.float32)
    shape = (48, 48)
    tr = TrailedRenderer(psf, shape, dtype=torch.float32)

    # Empty batch (N=0)
    empty_xy = torch.empty((0, 2), dtype=torch.float32)
    empty_a = torch.empty((0,), dtype=torch.float32)
    img0 = tr.render(empty_xy, empty_xy, empty_a)
    assert img0.shape == shape and float(img0.abs().max()) == 0.0
    adj0 = tr.adjoint(empty_xy, empty_xy, img0)
    assert adj0.shape == (0, 1)

    # Non-finite input raises ValueError in TrailedRenderer
    with pytest.raises(ValueError, match="finite"):
        tr.render(
            torch.tensor([[float("nan"), 10.0]], dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.float32),
            torch.ones((1,), dtype=torch.float32),
        )

    # Float32 trailed MatchedExposure.at with mixed valid + NaN + huge OOB trails
    c = torch.tensor([[24.2, 22.8]], dtype=torch.float32)
    d = torch.tensor([[5.4, -3.1]], dtype=torch.float32)
    flux = torch.tensor([120.0], dtype=torch.float32)
    img = tr.render(c, d, flux)
    var = torch.full(shape, 2.0, dtype=torch.float32)
    me = MatchedExposure(img, var, psf)

    xs = torch.tensor(
        [24.2, float("nan"), 1e7, -50.0], dtype=torch.float32, requires_grad=True
    )
    ys = torch.tensor([22.8, 10.0, 1e7, 10.0], dtype=torch.float32, requires_grad=True)
    dxs = torch.tensor([5.4, float("inf"), 1e6, 0.0], dtype=torch.float32)
    dys = torch.tensor([-3.1, 0.0, 1e6, 0.0], dtype=torch.float32)
    mv = me.at(xs, ys, dx=dxs, dy=dys)
    assert mv.psi.dtype == torch.float32
    assert mv.inside.tolist() == [True, False, False, False]
    assert abs(float(mv.flux[0].detach()) - 120.0) / 120.0 < 1e-3
    assert float(mv.psi[1:].detach().abs().max()) == 0.0
    assert float(mv.phi[1:].detach().abs().max()) == 0.0
    # Backward through mixed valid+NaN batch must yield finite grads on valid entry and 0 on invalid
    mv.psi.sum().backward()
    assert xs.grad is not None and bool(torch.isfinite(xs.grad).all())
    assert float(xs.grad[1:].abs().max()) == 0.0

    # mode="map" is refused cleanly for trailed queries
    with pytest.raises(ValueError, match="map"):
        me.at(xs[:1].detach(), ys[:1].detach(), dx=dxs[:1], dy=dys[:1], mode="map")

    # All-invalid batch and empty batch
    mv_none = me.at(
        torch.tensor([-10.0, float("nan")]),
        torch.tensor([5.0, 5.0]),
        dx=torch.zeros(2),
        dy=torch.zeros(2),
    )
    assert not bool(mv_none.inside.any())
    mv_empty = me.at(
        torch.empty(0), torch.empty(0), dx=torch.empty(0), dy=torch.empty(0)
    )
    assert mv_empty.psi.shape == (0,)
