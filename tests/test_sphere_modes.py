"""Harmonic sums and rotations at degrees and places where simple recurrences fail."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.sphere import (
    _modes,
    alm2lonlat,
    alm2lonlat_spin,
    alm2map_spin,
    alm_size,
    map2alm_spin,
    rotate_alm,
)
from torchsky.sphere._modes import (
    alm_from_modes,
    modes_from_alm,
    wigner_d_levels,
    wigner_d_sequence,
)
from torchsky.sphere.sht import CARGeometry, analyze, synthesize

F64 = torch.float64


def _reference(lmax: int, m: int, theta: float) -> list[float]:
    """``Y_lm(theta, 0)`` for l = m..lmax, each value with its own binary exponent."""
    x, value, exponent = math.cos(theta), 1.0 / math.sqrt(4 * math.pi), 0
    for k in range(1, m + 1):
        value *= -math.sin(theta) * math.sqrt((2 * k + 1) / (2 * k))
        value, shift = math.frexp(value)
        exponent += shift
    before, rows = 0.0, [math.ldexp(value, exponent)]
    for ell in range(m + 1, lmax + 1):
        a = math.sqrt((4 * ell * ell - 1) / (ell * ell - m * m))
        b = 0.0
        if ell > m + 1:
            b = a * math.sqrt(((ell - 1) ** 2 - m * m) / (4 * (ell - 1) ** 2 - 1))
        before, value = value, a * x * value - b * before
        _, shift = math.frexp(value)
        before, value = math.ldexp(before, -shift), math.ldexp(value, -shift)
        exponent += shift
        rows.append(math.ldexp(value, exponent))
    return rows


def _random_alm(lmax: int, spin: int = 0, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (2, alm_size(lmax)) if spin else (alm_size(lmax),)
    parts = torch.randn(2, *shape, dtype=F64, generator=generator)
    alm = torch.complex(parts[0], parts[1])
    order = torch.cat([torch.full((lmax + 1 - m,), m) for m in range(lmax + 1)])
    degree = torch.cat([torch.arange(m, lmax + 1) for m in range(lmax + 1)])
    return torch.where((degree >= spin) & (degree >= order), alm, 0)


def _car_geometry(nlat: int) -> CARGeometry:
    header = {
        "NAXIS": 2,
        "NAXIS1": 2 * nlat,
        "NAXIS2": nlat,
        "CTYPE1": "RA---CAR",
        "CTYPE2": "DEC--CAR",
        "CRPIX1": 1.0,
        "CRPIX2": (nlat + 1) / 2,
        "CRVAL1": 0.0,
        "CRVAL2": 0.0,
        "CDELT1": 180 / nlat,
        "CDELT2": 180 / nlat,
        "CUNIT1": "deg",
        "CUNIT2": "deg",
    }
    return CARGeometry.from_header(header, spin_convention="iau")


def test_high_orders_do_not_vanish_towards_the_poles() -> None:
    lmax, m, theta = 2500, 1200, 0.52  # sin(theta)**m is 1e-364
    expected = torch.tensor(_reference(lmax, m, theta), dtype=F64)
    assert float(expected.abs().max()) > 0.1

    d = wigner_d_sequence(lmax, m, 0, torch.tensor([theta], dtype=F64))[:, 0]
    norm = torch.sqrt((2 * torch.arange(m, lmax + 1, dtype=F64) + 1) / (4 * math.pi))
    torch.testing.assert_close(norm * d, expected, rtol=0, atol=1e-10)

    alm = torch.zeros(alm_size(lmax), dtype=torch.complex128)
    start = m * (2 * lmax + 1 - m) // 2 + m
    alm[start : start + lmax + 1 - m] = 1
    value = alm2lonlat(alm, 0.0, 90 - math.degrees(theta), lmax=lmax)
    torch.testing.assert_close(value, 2 * expected.sum(), rtol=1e-9, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("mp", [0, 2, -2])
def test_the_squares_of_every_degree_sum_to_one(dtype, mp) -> None:
    """The rows of a rotation matrix have norm one; m < 0 is the mirror of -mp."""
    theta = torch.tensor([0.0, 0.02, 0.3, 0.45, 1.2, math.pi / 2, 3.0], dtype=dtype)
    levels = zip(
        wigner_d_levels(400, 400, mp, theta),
        wigner_d_levels(400, 400, -mp, theta),
        strict=True,
    )
    for (ell, right), (_, left) in levels:
        total = (right**2).sum(0) + (left[1:] ** 2).sum(0)
        close = 1e-3 if dtype == torch.float32 else 1e-11
        torch.testing.assert_close(total, torch.ones_like(total), atol=close, rtol=0)
        assert ell >= abs(mp)


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_native_and_torch_sums_agree_everywhere(monkeypatch, spin) -> None:
    lmax = 60
    generator = torch.Generator().manual_seed(spin)
    places = torch.tensor([0.0, 1e-9, 1e-4, 0.02, math.pi / 2, math.pi], dtype=F64)
    spread = math.pi * torch.rand(20, dtype=F64, generator=generator)
    theta = torch.cat([places, spread])
    alm = _random_alm(lmax, spin)
    modes = modes_from_alm(alm, theta, lmax, lmax, spin)
    weights = torch.randn_like(modes)
    back = alm_from_modes(weights, theta, lmax, lmax, spin)
    torch.testing.assert_close((modes * weights).sum(), (alm * back).sum())

    monkeypatch.setattr(_modes, "_is_native", lambda *args: False)
    exact = modes_from_alm(alm, theta, lmax, lmax, spin)
    torch.testing.assert_close(modes, exact, rtol=0, atol=1e-10)
    transpose = alm_from_modes(weights, theta, lmax, lmax, spin)
    torch.testing.assert_close(back, transpose, rtol=0, atol=1e-10)


def test_no_degree_is_below_the_spin() -> None:
    alm = torch.ones(2, alm_size(2), dtype=torch.complex128)
    for lmax, spin in ((2, 3), (0, 1)):
        pair = tuple(alm[:, : alm_size(lmax)])
        points = torch.linspace(-90.0, 90.0, 7, dtype=F64)
        assert not alm2lonlat_spin(pair, spin, points, points, lmax=lmax).any()
        sky = alm2map_spin(pair, 2, spin, lmax=lmax)
        assert not sky.any()
        for back in map2alm_spin(sky + 1.0, spin, lmax=lmax):
            assert back.shape == (alm_size(lmax),) and not back.any()


def test_single_precision_keeps_the_whole_sky() -> None:
    lmax, geometry = 300, _car_geometry(602)
    alm = _random_alm(lmax)
    alm[: lmax + 1].imag.zero_()
    exact = synthesize(alm, geometry, lmax=lmax).values
    single = synthesize(alm.to(torch.complex64), geometry, lmax=lmax).values
    assert single.dtype == torch.float32
    assert float((single - exact).abs().max() / exact.abs().max()) < 1e-6
    recovered = analyze(exact, geometry, lmax=lmax).values
    torch.testing.assert_close(recovered, alm, rtol=0, atol=1e-10)


def test_values_at_points_have_the_right_slope() -> None:
    alm = _random_alm(12)
    alm[:13].imag.zero_()

    def value(longitude: torch.Tensor, latitude: torch.Tensor) -> torch.Tensor:
        return alm2lonlat(alm, longitude, latitude, lmax=12)

    places = (torch.tensor([10.0, 200.0]), torch.tensor([-35.0, 89.9]))
    inputs = tuple(place.to(F64).requires_grad_() for place in places)
    assert torch.autograd.gradcheck(value, inputs, eps=1e-5, atol=1e-6)


def test_rotated_coefficients_give_the_rotated_field() -> None:
    lmax, (psi, theta, phi) = 70, (0.3, 2.2, -1.1)
    alm = _random_alm(lmax)
    alm[: lmax + 1].imag.zero_()
    generator = torch.Generator().manual_seed(3)
    points = torch.randn(30, 3, dtype=F64, generator=generator)
    points = points / points.norm(dim=1, keepdim=True)

    def turn(angle: float, i: int, j: int) -> torch.Tensor:
        matrix = torch.eye(3, dtype=F64)
        c, s = math.cos(angle), math.sin(angle)
        matrix[i, i], matrix[j, j], matrix[i, j], matrix[j, i] = c, c, -s, s
        return matrix

    rotation = turn(phi, 0, 1) @ turn(theta, 2, 0) @ turn(psi, 0, 1)

    def field(coefficients: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
        longitude = torch.rad2deg(torch.atan2(vectors[:, 1], vectors[:, 0]))
        latitude = torch.rad2deg(torch.asin(vectors[:, 2]))
        return alm2lonlat(coefficients, longitude, latitude, lmax=lmax)

    rotated = rotate_alm(alm, psi, theta, phi)
    torch.testing.assert_close(
        field(rotated, points @ rotation.T), field(alm, points), rtol=0, atol=1e-10
    )
    back = rotate_alm(rotated, -phi, -theta, -psi)
    torch.testing.assert_close(back, alm, rtol=0, atol=1e-11)


def test_rotation_has_the_right_gradient() -> None:
    generator = torch.Generator().manual_seed(5)
    values = torch.randn(2, 2 * alm_size(5), dtype=F64, generator=generator)

    def rotate(flat: torch.Tensor) -> torch.Tensor:
        real, imag = flat.chunk(2, -1)
        keep = torch.ones(alm_size(5), dtype=F64)
        keep[:6] = 0
        alm = torch.complex(real, imag * keep)
        return torch.view_as_real(rotate_alm(alm, 0.4, 2.0, 1.3))

    assert torch.autograd.gradcheck(rotate, (values.requires_grad_(),))
