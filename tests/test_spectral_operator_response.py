"""Response derivatives of the band operator against finite differences."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.spectral_operator import (
    RESPONSE_DERIVATIVES,
    native_operator,
    pixel_response,
)

F64 = torch.float64
U0, U1 = math.log(4000.0), math.log(4400.0)
N_C, P = 80, 60
NAMES = ("zeta", "stretch", "log_sigma")


def _knots(degree: int = 3) -> torch.Tensor:
    inner = torch.linspace(U0, U1, N_C - degree + 1, dtype=F64)
    return torch.cat(
        [
            torch.full((degree,), U0, dtype=F64),
            inner,
            torch.full((degree,), U1, dtype=F64),
        ]
    )


@pytest.fixture(scope="module")
def setup():
    gen = torch.Generator().manual_seed(0)
    knots = _knots()
    x = torch.randn(N_C, dtype=F64, generator=gen).cumsum(0) * 0.1
    x = x + torch.randn(N_C, dtype=F64, generator=gen)
    edges = torch.linspace(U0 + 0.02, U1 - 0.02, P + 1, dtype=F64)
    step = float(knots[4] - knots[3])
    sigma = 1.7 * step * (1.0 + 0.3 * torch.linspace(-1.0, 1.0, P, dtype=F64))
    return knots, x, edges, sigma, torch.tensor(1.3e-4, dtype=F64)


def _op(setup, zeta, stretch=1.0, log_sigma=0.0, **kw):
    """Every pixel its own spectrum, its kernel dilated by ``stretch`` about
    its centre and its width scaled by ``e^{log_sigma}``."""
    knots, _, edges, sigma, _ = setup
    centre = 0.5 * (edges[1:] + edges[:-1])
    lo = centre + (edges[:-1] - centre) * stretch
    hi = centre + (edges[1:] - centre) * stretch
    response = pixel_response(
        torch.stack([lo, hi], -1), (sigma * stretch * math.exp(log_sigma))[:, None]
    )
    return native_operator(knots, response, zeta, outside="zero", layout="band", **kw)


def _model(setup, *at):
    return _op(setup, *at).apply(setup[1])[:, 0]


def _first(setup, *at):
    """``[9, P]``: the response derivatives of the model."""
    op = _op(setup, *at, response_derivatives=True)
    return op.apply_response_derivatives(setup[1])[:, :, 0].T


def test_the_response_derivatives_are_the_operator_s(setup):
    knots, x, edges, sigma, zeta = setup
    response = pixel_response(edges, sigma)
    plain = native_operator(knots, response, zeta, outside="zero", layout="band")
    op = native_operator(
        knots, response, zeta, outside="zero", layout="band", response_derivatives=True
    )
    assert torch.equal(op.values, plain.values)
    assert op.response_values is not None
    assert op.response_values.shape == (len(RESPONSE_DERIVATIVES), *op.values.shape)
    got = op.apply_response_derivatives(x)  # [9, P]
    torch.testing.assert_close(got[0], op.apply_zeta_derivative(x))
    torch.testing.assert_close(got, _first(setup, zeta))
    steps = (1e-3 * float(sigma.min()), 1e-3, 1e-3)
    for k in range(3):
        up, down = [zeta, 1.0, 0.0], [zeta, 1.0, 0.0]
        up[k] = up[k] + steps[k]
        down[k] = down[k] - steps[k]
        fd = (_model(setup, *up) - _model(setup, *down)) / (2.0 * steps[k])
        assert float((got[k] - fd).abs().max()) < 1e-6 * float(fd.abs().max()), NAMES[k]


def test_the_second_derivatives_are_the_first_s_derivatives(setup):
    zeta = setup[-1]
    r = _first(setup, zeta)
    steps = (1e-4 * float(setup[3].min()), 1e-4, 1e-4)
    for d in range(3):
        up = [zeta, 1.0, 0.0]
        down = [zeta, 1.0, 0.0]
        up[d] = up[d] + steps[d]
        down[d] = down[d] - steps[d]
        fd = (_first(setup, *up) - _first(setup, *down)) / (2.0 * steps[d])
        for e in range(3):
            pair = tuple(sorted((NAMES[d], NAMES[e]), key=NAMES.index))
            got = r[RESPONSE_DERIVATIVES.index(pair)]
            ref = fd[e]
            if d == e == 1:
                # The stretch is about the kernel at hand, so its first
                # derivative is λ ∂m/∂λ and its difference adds ∂m/∂λ.
                ref = ref - r[1]
            # The width's are the untruncated Gaussian's (heat equation).
            assert float((got - ref).abs().max()) < 1e-6 * float(ref.abs().max()), pair


@pytest.mark.parametrize("degree", [1, 2])
def test_response_derivatives_need_a_continuous_curvature(setup, degree):
    _, _, edges, sigma, zeta = setup
    with pytest.raises(ValueError, match="continuous S''"):
        native_operator(
            _knots(degree),
            pixel_response(edges, sigma),
            zeta,
            degree=degree,
            outside="zero",
            layout="band",
            response_derivatives=True,
        )


def test_response_derivatives_refuse_a_repeated_knot(setup):
    _, _, edges, sigma, zeta = setup
    knots = _knots()
    knots = torch.cat([knots[:40], knots[40:41], knots[40:]])
    with pytest.raises(ValueError, match="repeated 2 times"):
        native_operator(
            knots,
            pixel_response(edges, sigma),
            zeta,
            outside="zero",
            layout="band",
            response_derivatives=True,
        )
    with pytest.raises(ValueError, match="layout='band'"):
        native_operator(
            _knots(),
            pixel_response(edges, sigma),
            zeta,
            outside="zero",
            response_derivatives=True,
        )
