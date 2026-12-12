"""Run-time C band rows (``TORCHSKY_NATIVE=1``) against the torch build."""

from __future__ import annotations

import math
import warnings

import pytest
import torch

import torchsky._native_kernels as _native
import torchsky.spectral_operator as so
from torchsky.spectral_operator import native_operator, pixel_response

F64 = torch.float64
U0, U1 = math.log(4000.0), math.log(4400.0)


def _knots(n_c: int, degree: int, fine: tuple[float, float] | None = None):
    inner = torch.linspace(U0, U1, n_c - degree + 1, dtype=F64)
    if fine is not None:  # a finely knotted window: spans shorter than σ/4
        extra = torch.linspace(*fine, 41, dtype=F64)
        inner = torch.unique(torch.cat([inner, extra]))
    return torch.cat(
        [
            torch.full((degree,), U0, dtype=F64),
            inner,
            torch.full((degree,), U1, dtype=F64),
        ]
    )


def _response(n_spec: int, n_pix: int, step: float, seed: int):
    """Pixels reaching past both domain ends, boxcars (σ = 0), widths from
    0.1 to 4 knot steps, and a masked run."""
    gen = torch.Generator().manual_seed(seed)
    edges = torch.linspace(U0 - 0.004, U1 + 0.004, n_pix + 1, dtype=F64)
    sigma = step * 4.0 * torch.rand(n_spec, n_pix, dtype=F64, generator=gen)
    sigma[:, ::7] = 0.0
    mask = torch.ones(n_spec, n_pix, dtype=torch.bool)
    mask[:, 10:15] = False
    return pixel_response(edges.expand(n_spec, -1), sigma, mask=mask)


def _both(monkeypatch, *args, **kwargs):
    monkeypatch.setenv("TORCHSKY_NATIVE", "0")
    ref = native_operator(*args, **kwargs)
    monkeypatch.setenv("TORCHSKY_NATIVE", "1")
    if _native.library("band") is None:
        pytest.skip("no C compiler here; the torch build ran")
    return native_operator(*args, **kwargs), ref


def _close(x, y, tol=1e-10):
    # Relative to each matrix's scale: by parts the moments cancel to ~1e-11.
    scale = y.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-300)
    assert float(((x - y).abs() / scale).max()) < tol


@pytest.mark.parametrize("fine", [None, (8.30, 8.31)])
def test_native_band_matches_the_torch_band(monkeypatch, fine):
    knots = _knots(60, 3, fine)
    step = float(knots[4] - knots[3])
    response = _response(3, 90, step, seed=0)
    zeta = torch.tensor([1.3e-4, -2.0e-3, 0.0], dtype=F64)
    got, ref = _both(
        monkeypatch,
        knots,
        response,
        zeta,
        outside="zero",
        layout="band",
        response_derivatives=True,
    )
    assert got.values.shape == ref.values.shape
    assert torch.equal(got.start, ref.start) and torch.equal(got.width, ref.width)
    assert torch.equal(got.strictly_increasing, ref.strictly_increasing)
    assert torch.equal(got.covered, ref.covered)
    _close(got.values, ref.values)
    _close(got.zeta_values, ref.zeta_values)
    _close(got.response_values, ref.response_values)


def test_knot_tables_are_kept_while_the_knots_live_unmodified(monkeypatch):
    knots = _knots(60, 3)
    response = _response(2, 90, float(knots[4] - knots[3]), seed=4)
    zeta = torch.tensor(1.0e-4, dtype=F64)
    kw = {"outside": "zero", "layout": "band", "response_derivatives": True}
    first, ref = _both(monkeypatch, knots, response, zeta, **kw)
    tables = so._knot_tables(knots, 3)
    assert so._knot_tables(knots, 3) is tables
    again = native_operator(knots, response, zeta, **kw)
    assert torch.equal(again.values, first.values)
    assert torch.equal(again.response_values, first.response_values)
    # Moved in place: the tables follow the knots.
    with torch.no_grad():
        knots += 0.001
    assert so._knot_tables(knots, 3) is not tables
    moved = native_operator(knots, response, zeta - 0.001, **kw)
    _close(moved.values, ref.values, 1e-9)
    # Another degree, a gradient or a freed tensor keeps nothing stale.
    assert so._knot_tables(knots, 2)[2].shape[:2] == (3, 3)
    assert so._knot_tables(knots.clone().requires_grad_(), 3)[2] is None
    key = id(knots)
    del knots, tables
    assert key not in so._KNOT_TABLES


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_native_coo_matches_the_torch_coo(monkeypatch, degree):
    knots = _knots(50, degree)
    step = float(knots[degree + 1] - knots[degree])
    response = _response(2, 70, step, seed=1)
    got, ref = _both(
        monkeypatch,
        knots,
        response,
        torch.tensor(5.0e-4, dtype=F64),
        degree=degree,
        outside="zero",
        return_derivative=True,
    )
    assert torch.equal(got.row, ref.row) and torch.equal(got.column, ref.column)
    # At p = 4 the by-parts terms cancel as (σ/h)^4: the torch build's
    # vectorised exp and erfc leave 3e-10 of the scale on spans just over σ/4,
    # where the C kernel agrees with dense quadrature to 1e-16.
    tol = 1e-10 if degree <= 3 else 1e-9
    _close(got.weight[None, :, None], ref.weight[None, :, None], tol)
    _close(got.zeta_derivative[None, :, None], ref.zeta_derivative[None, :, None], tol)


def test_native_rows_leave_gradients_to_torch(monkeypatch):
    knots = _knots(40, 3)
    response = _response(1, 30, float(knots[4] - knots[3]), seed=2)
    monkeypatch.setenv("TORCHSKY_NATIVE", "1")
    zeta = torch.tensor(1.0e-4, dtype=F64, requires_grad=True)
    op = native_operator(knots, response, zeta, outside="zero", layout="band")
    assert op.values.requires_grad
    op.values.sum().backward()
    assert zeta.grad is not None and torch.isfinite(zeta.grad)


def test_a_missing_compiler_warns_once_and_runs_torch(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHSKY_NATIVE", "1")
    monkeypatch.setenv("CC", "no-such-compiler-torchsky")
    monkeypatch.setenv("TORCHSKY_NATIVE_CACHE", str(tmp_path))
    monkeypatch.setattr(_native, "_state", {})
    knots = _knots(40, 3)
    response = _response(1, 30, float(knots[4] - knots[3]), seed=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a = native_operator(knots, response, 1.0e-4, outside="zero", layout="band")
        b = native_operator(knots, response, 1.0e-4, outside="zero", layout="band")
    assert sum("native kernel" in str(w.message) for w in caught) == 1
    monkeypatch.setenv("TORCHSKY_NATIVE", "0")
    c = native_operator(knots, response, 1.0e-4, outside="zero", layout="band")
    assert torch.equal(a.values, c.values) and torch.equal(b.values, c.values)


def test_parallel_rows_cover_every_row_once():
    seen = torch.zeros(10_000, dtype=torch.int64)

    def mark(r0: int, r1: int) -> None:
        seen[r0:r1] += 1

    _native.parallel_rows(mark, seen.numel(), grain=1000)
    assert torch.equal(seen, torch.ones_like(seen))


@pytest.mark.parametrize(
    "shape",
    [(4, 1), (3,), (5, 3), (2, 5, 3)],
    ids=["shared", "per-spectrum", "copies", "lead-copies"],
)
def test_native_apply_matches_the_torch_apply(monkeypatch, shape):
    knots = _knots(60, 3, (8.30, 8.31))
    response = _response(3, 90, float(knots[4] - knots[3]), seed=4)
    monkeypatch.setenv("TORCHSKY_NATIVE", "0")
    op = native_operator(
        knots,
        response,
        torch.tensor([1.3e-4, -2.0e-3, 0.0], dtype=F64),
        outside="zero",
        layout="band",
        response_derivatives=True,
    )
    gen = torch.Generator().manual_seed(5)
    coeffs = torch.randn(*shape, op.n_coefficients, dtype=F64, generator=gen)
    ref = (
        op.apply(coeffs),
        op.apply_zeta_derivative(coeffs),
        op.apply_response_derivatives(coeffs),
    )
    monkeypatch.setenv("TORCHSKY_NATIVE", "1")
    if _native.library("band") is None:
        pytest.skip("no C compiler here; the torch apply ran")
    got = (
        op.apply(coeffs),
        op.apply_zeta_derivative(coeffs),
        op.apply_response_derivatives(coeffs),
    )
    for x, y in zip(got, ref, strict=True):
        assert x.shape == y.shape
        torch.testing.assert_close(x, y, rtol=0.0, atol=1e-13 * float(y.abs().max()))
    leaf = coeffs.clone().requires_grad_(True)
    out = op.apply(leaf)  # a gradient is needed: the torch apply runs
    out.square().sum().backward()
    torch.testing.assert_close(out.detach(), ref[0], rtol=0.0, atol=1e-13)
    assert leaf.grad is not None
