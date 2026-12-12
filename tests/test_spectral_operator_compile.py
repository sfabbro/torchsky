"""Opt-in compiled kernels of the band operator against the eager kernels."""

from __future__ import annotations

import math
import warnings

import pytest
import torch

import torchsky._compile as _compile
from torchsky.spectral_operator import native_operator, pixel_response

F64 = torch.float64


def _build(n_pix: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    u0, u1, n_c, degree = math.log(4000.0), math.log(4400.0), 60, 3
    inner = torch.linspace(u0, u1, n_c - degree + 1, dtype=F64)
    knots = torch.cat(
        [
            torch.full((degree,), u0, dtype=F64),
            inner,
            torch.full((degree,), u1, dtype=F64),
        ]
    )
    edges = torch.linspace(u0 + 0.02, u1 - 0.02, n_pix + 1, dtype=F64)
    step = float(knots[4] - knots[3])
    sigma = step * (0.1 + 3.0 * torch.rand(n_pix, dtype=F64, generator=gen))
    response = pixel_response(edges, sigma)
    return native_operator(
        knots,
        response,
        torch.tensor(1.3e-4, dtype=F64),
        outside="zero",
        layout="band",
        response_derivatives=True,
    )


def test_compiled_operator_matches_the_eager_operator(monkeypatch):
    sizes = ((40, 0), (75, 1))  # two sizes: the second call compiles symbolically
    monkeypatch.delenv("TORCHSKY_COMPILE", raising=False)
    eager = [_build(*size) for size in sizes]
    monkeypatch.setenv("TORCHSKY_COMPILE", "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = [_build(*size) for size in sizes]
    if any("torch.compile failed" in str(w.message) for w in caught):
        pytest.skip("torch.compile unavailable here; the kernels ran eagerly")
    # Same values to rounding, relative to each matrix's scale: fused loops
    # reorder the arithmetic, and the moments by parts and the fourth-order
    # response derivatives cancel to ~1e-11 of their scale.
    for a, b in zip(got, eager, strict=True):
        for x, y in ((a.values, b.values), (a.response_values, b.response_values)):
            scale = y.abs().amax(dim=(-2, -1), keepdim=True)
            assert float(((x - y).abs() / scale).max()) < 1e-10


def _kernel(x):
    return x * 2.0 + 1.0


def test_compiled_runs_eagerly_when_disabled_or_transformed(monkeypatch):
    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn: calls.append(fn) or fn)
    kernel = _compile.compiled(_kernel)
    x = torch.ones(3, dtype=F64)
    monkeypatch.delenv("TORCHSKY_COMPILE", raising=False)
    assert torch.equal(kernel(x), _kernel(x)) and not calls
    monkeypatch.setenv("TORCHSKY_COMPILE", "1")
    y = x.clone().requires_grad_(True)
    kernel(y).sum().backward()
    assert not calls and torch.equal(y.grad, torch.full_like(y, 2.0))
    tangent = torch.func.jvp(kernel, (x,), (torch.ones_like(x),))[1]
    assert not calls and torch.equal(tangent, torch.full_like(x, 2.0))
    assert torch.equal(kernel(x), _kernel(x)) and len(calls) == 1


def test_compiled_falls_back_once_on_a_failure(monkeypatch):
    def broken(fn):
        def run(*args, **kwargs):
            raise RuntimeError("no C++ compiler")

        return run

    monkeypatch.setattr(torch, "compile", broken)
    monkeypatch.setenv("TORCHSKY_COMPILE", "1")
    kernel = _compile.compiled(_kernel)
    x = torch.ones(3, dtype=F64)
    with pytest.warns(RuntimeWarning, match="torch.compile failed for _kernel"):
        assert torch.equal(kernel(x), _kernel(x))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert torch.equal(kernel(x), _kernel(x))
