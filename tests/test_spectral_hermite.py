"""The Gauss–Hermite LSF ⊗ box operator: its profile, its Gaussian limit, a
quadrature of its density, and the run-time C rows against the torch rows."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import torchsky._native_kernels as _native
from torchsky.spectral_hermite import hermite_cdf, hermite_operator
from torchsky.spectral_operator import evaluate_spline, native_operator, pixel_response

F64 = torch.float64
LN10 = math.log(10.0)
U0 = math.log(4000.0)
STEP = 1.0e-4 * LN10  # pixel width in u
HERMITE = (0.04, -0.05, 0.08, 0.03)
WING = (0.1, 2.5)


def _density(t, sigma, hermite, wing):
    w = t / sigma
    he = [torch.ones_like(w), w, w * w - 1.0, w**3 - 3.0 * w, w**4 - 6.0 * w * w + 3.0]
    core = torch.exp(-0.5 * w * w) / (math.sqrt(2.0 * math.pi) * sigma)
    core = core * (1.0 + sum(h * he[n + 1] for n, h in enumerate(hermite)))
    amp, ratio = wing
    tail = torch.exp(-0.5 * (w / ratio) ** 2) / (
        math.sqrt(2.0 * math.pi) * ratio * sigma
    )
    return (1.0 - amp) * core + amp * tail


def _knots(n_c: int = 160, step: float = 1.4 * STEP / 0.8):
    inner = U0 + step * torch.arange(n_c - 2, dtype=F64)
    return torch.cat([inner[:1].expand(3), inner, inner[-1:].expand(3)])


def _pixels(n_obj: int, n_pix: int, hermite=HERMITE, wing=WING, start: float = 0.02):
    edges = U0 + start + STEP * torch.arange(n_pix + 1, dtype=F64)
    gen = torch.Generator().manual_seed(7)
    sigma = (
        0.8 * STEP * (1.0 + 0.3 * torch.rand(n_obj, n_pix, dtype=F64, generator=gen))
    )
    h = torch.tensor(hermite, dtype=F64).expand(n_obj, n_pix, -1).contiguous()
    w = torch.tensor(wing, dtype=F64).expand(n_obj, n_pix, -1).contiguous()
    return edges.expand(n_obj, -1).contiguous(), sigma, h, w


def _dense(op, values=None):
    values = op.values if values is None else values
    n = op.batch_shape.numel() * op.n_pixels
    out = torch.zeros(n, op.n_coefficients, dtype=F64)
    for r in range(n):
        w, s = int(op.width[r]), int(op.start[r])
        out[r, s : s + w] = values[r, :w]
    return out


def _built(monkeypatch, native: bool, *args, **kwargs):
    monkeypatch.setenv("TORCHSKY_NATIVE", "1" if native else "0")
    if native and _native.library("hermite") is None:
        pytest.skip("no C compiler here; the torch rows ran")
    return hermite_operator(*args, **kwargs)


def test_the_cdf_is_the_integral_of_the_lsf():
    sigma = 0.8 * STEP
    t = torch.linspace(-40.0 * sigma, 40.0 * sigma, 120001, dtype=F64)
    density = _density(t, sigma, HERMITE, WING)
    integral = torch.cumulative_trapezoid(density, t, dim=0)
    cdf = hermite_cdf(
        t[None],
        torch.tensor([sigma], dtype=F64),
        torch.tensor([HERMITE], dtype=F64),
        torch.tensor([WING], dtype=F64),
    )[0]
    assert float((cdf[1:] - cdf[0] - integral).abs().max()) < 1e-7
    assert float(cdf[-1]) == pytest.approx(1.0, abs=1e-12)


def test_a_gaussian_profile_is_the_gaussian_operator(monkeypatch):
    monkeypatch.setenv("TORCHSKY_NATIVE", "0")
    knots = _knots()
    edges, sigma, _, _ = _pixels(2, 60)
    zeta = torch.tensor([1.0e-4, -2.0e-4], dtype=F64)
    op, modelled = hermite_operator(
        knots, edges, sigma, sigma.new_zeros(2, 60, 0), sigma.new_zeros(2, 60, 2), zeta,
        response_derivatives=True,
    )  # fmt: skip
    ref = native_operator(
        knots, pixel_response(edges, sigma, mask=modelled), zeta, layout="band",
        response_derivatives=True,
    )  # fmt: skip
    scale = _dense(ref).abs().max()
    assert float((_dense(op) - _dense(ref)).abs().max() / scale) < 1e-9
    for k in range(9):
        a, b = _dense(op, op.response_values[k]), _dense(ref, ref.response_values[k])
        assert float((a - b).abs().max() / b.abs().max()) < 1e-7


def test_the_operator_is_a_quadrature_of_the_density(monkeypatch):
    """A skewed, winged LSF over a two-pixel box against Gauss–Legendre in
    the box and in the offset (±12 wing widths)."""
    monkeypatch.setenv("TORCHSKY_NATIVE", "0")
    knots = _knots()
    edges, sigma, hermite, wing = _pixels(1, 30)
    zeta = torch.tensor([2.0e-4], dtype=F64)
    box = torch.tensor([2.0], dtype=F64)
    op, modelled = hermite_operator(knots, edges, sigma, hermite, wing, zeta, box=box)
    gen = torch.Generator().manual_seed(3)
    coef = 1.0 + torch.rand(knots.numel() - 4, dtype=F64, generator=gen)
    model = _dense(op) @ coef
    x, w = (torch.as_tensor(v, dtype=F64) for v in np.polynomial.legendre.leggauss(40))
    for p in torch.nonzero(modelled[0]).flatten().tolist():
        centre = 0.5 * float(edges[0, p] + edges[0, p + 1])
        a, b = centre - STEP, centre + STEP
        y = 0.5 * (a + b) + 0.5 * (b - a) * x  # [Y]
        s = float(sigma[0, p])
        reach = 12.0 * WING[1] * s
        cuts = torch.linspace(-reach, reach, 25, dtype=F64)
        lo, hi = cuts[:-1, None], cuts[1:, None]
        t = (0.5 * (lo + hi) + 0.5 * (hi - lo) * x).reshape(-1)  # [T]
        wt = (0.5 * (hi - lo) * w).reshape(-1)
        density = _density(t, s, HERMITE, WING) * wt
        u = (y[:, None] + t[None, :]).reshape(-1) - zeta
        spline = evaluate_spline(coef, u, knots).reshape(y.numel(), t.numel())
        quad = float(0.5 * (w[:, None] * spline * density[None, :]).sum())
        assert float(model[p]) == pytest.approx(quad, rel=1e-8)


@pytest.mark.parametrize("mode", ["values", "zeta", "response"])
def test_the_c_rows_are_the_torch_rows(monkeypatch, mode):
    """Without a wing the torch rows take the same sums; with one they take
    the wing from the truncated Gaussian operator."""
    knots = _knots()
    kw = {
        "return_derivative": mode != "values",
        "response_derivatives": mode == "response",
        "box": torch.tensor([2.0, 1.0], dtype=F64),
    }
    zeta = torch.tensor([1.5e-4, -0.5e-4], dtype=F64)
    for wing, tol in ((0.0, 1e-11), (WING[0], 1e-8)):
        edges, sigma, hermite, wings = _pixels(2, 50, wing=(wing, WING[1]))
        args = (knots, edges, sigma, hermite, wings, zeta)
        ref, mod_ref = _built(monkeypatch, False, *args, **kw)
        got, mod = _built(monkeypatch, True, *args, **kw)
        assert torch.equal(mod, mod_ref)
        pairs = [(got.values, ref.values)]
        if mode == "zeta":
            pairs.append((got.zeta_values, ref.zeta_values))
        if mode == "response":
            pairs += list(zip(got.response_values, ref.response_values, strict=True))
        for k, (x, y) in enumerate(pairs):
            a, b = _dense(got, x), _dense(ref, y)
            # Second derivatives carry the truncated wing's width derivative.
            limit = tol if k < 4 else 100.0 * tol
            assert float((a - b).abs().max() / b.abs().max()) < limit, (wing, k)


def test_the_c_rows_take_every_knot_vector(monkeypatch):
    """Uneven knots, some repeated (where derivatives below the highest jump
    too), with narrow and wide pixels: a row's knots lie up to some 100 widths
    from its box, where the profile's tails underflow."""
    gen = torch.Generator().manual_seed(5)
    gaps = 1.4 * STEP * (0.3 + torch.rand(160, dtype=F64, generator=gen))
    inner = U0 + torch.cumsum(gaps, 0)
    inner = torch.cat([inner, inner[60:61], inner[80:81].expand(2)]).sort().values
    knots = torch.cat([inner[:1].expand(3), inner, inner[-1:].expand(3)])
    zeta = torch.tensor([0.0], dtype=F64)
    edges, sigma, hermite, wing = _pixels(1, 40, wing=(0.0, 1.0), start=0.012)
    sigma[:, ::3] *= 0.05
    sigma[:, 1::3] *= 3.0
    args = (knots, edges, sigma, hermite, wing, zeta)
    kw = {"return_derivative": True, "response_derivatives": True}
    ref, mod_ref = _built(monkeypatch, False, *args, **kw)
    got, mod = _built(monkeypatch, True, *args, **kw)
    assert bool(mod.any()) and torch.equal(mod, mod_ref)
    pairs = [(got.values, ref.values)]
    pairs += list(zip(got.response_values, ref.response_values, strict=True))
    for x, y in pairs:
        a, b = _dense(got, x), _dense(ref, y)
        scale = b.abs().amax(-1, keepdim=True).clamp_min(1e-300)
        assert float(((a - b).abs() / scale).max()) < 1e-9


def test_the_c_response_planes_share_the_kernel_buffer(monkeypatch):
    """The values, ``∂W/∂ζ`` and response planes are views of one buffer, so a
    build with response derivatives holds ten planes, not nineteen."""
    knots = _knots()
    edges, sigma, hermite, wing = _pixels(2, 50)
    zeta = torch.tensor([1.5e-4, -0.5e-4], dtype=F64)
    op, _ = _built(
        monkeypatch, True, knots, edges, sigma, hermite, wing, zeta,
        return_derivative=True, response_derivatives=True,
    )  # fmt: skip
    buffer = op.values.untyped_storage().data_ptr()
    assert op.response_values.untyped_storage().data_ptr() == buffer
    assert op.zeta_values.untyped_storage().data_ptr() == buffer
    assert op.response_values.shape == (9, *op.values.shape)


def test_a_gradient_takes_the_torch_rows(monkeypatch):
    monkeypatch.setenv("TORCHSKY_NATIVE", "1")
    knots = _knots()
    edges, sigma, hermite, wing = _pixels(1, 20)
    zeta = torch.tensor([1.0e-4], dtype=F64, requires_grad=True)
    op, _ = hermite_operator(knots, edges, sigma, hermite, wing, zeta)
    op.values.sum().backward()
    assert zeta.grad is not None and bool(torch.isfinite(zeta.grad).all())
