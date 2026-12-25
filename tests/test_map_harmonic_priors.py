"""Harmonic priors: a joint solve with one is the Wiener filter of a real sky."""

from __future__ import annotations

import pytest
import torch

from torchsky.map.solvers import (
    build_harmonic_cl_prior_operator,
    build_harmonic_dense_prior_operator,
    build_spherical_harmonic_solver_hooks,
    build_spherical_spin_harmonic_solver_hooks,
    build_state_subspace_operator,
    build_teb_cls_prior_operator,
    compose_bound_operators,
    harmonic_cl_diagonal,
    harmonic_dense_covariance,
    teb_cls_precision_factors,
)
from torchsky.map.target import TargetRenderSpec
from torchsky.sphere._spectral_layout import _alm_ell_array, _alm_m_array

LMAX = 3
ELL = _alm_ell_array(LMAX, LMAX)
M = _alm_m_array(LMAX, LMAX)
NALM = int(ELL.numel())
CENTRES = ((0.0, 0.0), (100.0, 40.0), (220.0, -50.0))


def _targets(label: str) -> tuple[TargetRenderSpec, ...]:
    return tuple(
        TargetRenderSpec.from_header(
            {
                "NAXIS": 2,
                "NAXIS1": 8,
                "NAXIS2": 6,
                "CTYPE1": "RA---TAN",
                "CTYPE2": "DEC--TAN",
                "CUNIT1": "deg",
                "CUNIT2": "deg",
                "CRPIX1": 4.5,
                "CRPIX2": 3.5,
                "CRVAL1": lon,
                "CRVAL2": lat,
                "CDELT1": -9.0,
                "CDELT2": 9.0,
            },
            band_label=label,
        )
        for lon, lat in CENTRES
    )


def _matrix(block, state: torch.Tensor) -> torch.Tensor:
    """The block as a real matrix on the real and imaginary parts of the state."""
    columns = []
    for index in range(state.numel()):
        for unit in (1.0, 1.0j):
            probe = torch.zeros_like(state)
            probe.view(-1)[index] = unit
            columns.append(torch.cat([y.reshape(-1) for y in block.apply(probe)]))
    return torch.stack(columns, dim=1).real


def _part_covariance(spectra: torch.Tensor) -> torch.Tensor:
    """Covariance of the real and imaginary parts, for spectra ``(lmax+1, k, k)``."""
    k = spectra.shape[-1]
    covariance = torch.zeros(k, NALM, 2, k, NALM, 2, dtype=torch.float64)
    for n in range(NALM):
        block = spectra[ELL[n]]
        if M[n] == 0:
            covariance[:, n, 0, :, n, 0] = block
        else:
            covariance[:, n, 0, :, n, 0] = block / 2
            covariance[:, n, 1, :, n, 1] = block / 2
    size = k * NALM * 2
    return covariance.reshape(size, size)


def _wiener_and_solve(block, prior, state, covariance, unit: float):
    matrix = _matrix(block, state)
    generator = torch.Generator().manual_seed(3)
    sigma = 0.7 * unit
    values = unit * torch.randn(
        matrix.shape[0], dtype=torch.float64, generator=generator
    )
    signal = matrix @ covariance @ matrix.T
    noise = sigma**2 * torch.eye(matrix.shape[0], dtype=torch.float64)
    mean = covariance @ matrix.T @ torch.linalg.solve(signal + noise, values)
    data, start = [], 0
    for image in block.apply(state):
        data.append(values[start : start + image.numel()].reshape(image.shape))
        start += image.numel()
    result = compose_bound_operators(block, prior(sigma)).solve_normal_equation_cg(
        (*data, torch.zeros_like(state)),
        initial_solution=torch.zeros_like(state),
        iterations=300,
    )
    expected = torch.view_as_complex(mean.reshape(*state.shape, 2))
    return result.solution / unit, expected / unit


@pytest.mark.parametrize("unit", [1.0, 1.0e-6])
def test_cl_prior_solve_is_the_wiener_filter_in_any_unit(unit: float) -> None:
    cls = torch.tensor([4.0, 2.0, 1.0, 0.5], dtype=torch.float64) * unit**2
    beam = torch.tensor([1.0, 0.9, 0.7, 0.5], dtype=torch.float64)
    state = torch.zeros(NALM, dtype=torch.complex128)
    block = build_spherical_harmonic_solver_hooks(lmax=LMAX).bind_targets(
        _targets("mono")
    )

    def prior(sigma: float):
        # The data block has unit weights, so the prior carries the noise variance.
        return build_harmonic_cl_prior_operator(
            state, lmax=LMAX, cls=cls / sigma**2, beam_transfer=beam
        )

    covariance = _part_covariance((cls * beam**2)[:, None, None])
    solution, expected = _wiener_and_solve(block, prior, state, covariance, unit)
    torch.testing.assert_close(solution, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("unit", [1.0, 1.0e-6])
def test_teb_prior_solve_is_the_wiener_filter_with_cross_spectra(unit: float) -> None:
    tt = torch.tensor([9.0, 4.0, 2.0, 1.0], dtype=torch.float64)
    ee = torch.tensor([3.0, 2.0, 1.0, 0.5], dtype=torch.float64)
    bb = torch.tensor([1.0, 0.7, 0.4, 0.2], dtype=torch.float64)
    te = torch.tensor([0.0, -2.0, 1.1, 0.5], dtype=torch.float64)
    eb = torch.tensor([0.0, 0.6, -0.3, 0.1], dtype=torch.float64)
    beam = torch.tensor([1.0, 0.9, 0.7, 0.5], dtype=torch.float64)
    state = torch.zeros((3, NALM), dtype=torch.complex128)
    block = compose_bound_operators(
        build_state_subspace_operator(
            state,
            build_spherical_harmonic_solver_hooks(lmax=LMAX).bind_targets(
                _targets("temp")
            ),
            selector=0,
        ),
        build_state_subspace_operator(
            state,
            build_spherical_spin_harmonic_solver_hooks(spin=2, lmax=LMAX).bind_targets(
                _targets("pol")
            ),
            selector=[1, 2],
        ),
    )

    def prior(sigma: float):
        scale = (unit / sigma) ** 2
        return build_teb_cls_prior_operator(
            state,
            lmax=LMAX,
            cls_tt=tt * scale,
            cls_ee=ee * scale,
            cls_bb=bb * scale,
            cls_te=te * scale,
            cls_eb=eb * scale,
            beam_transfer_t=beam,
        )

    zero = torch.zeros_like(tt)
    spectra = torch.stack(
        [tt * beam**2, te * beam, zero, te * beam, ee, eb, zero, eb, bb], dim=-1
    ).reshape(-1, 3, 3)
    covariance = _part_covariance(spectra * unit**2)
    solution, expected = _wiener_and_solve(block, prior, state, covariance, unit)
    # Spin-2 modes have no monopole or dipole: the data say nothing about them, and
    # only the correlation with temperature moves them.
    torch.testing.assert_close(solution, expected, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("spin", [False, True])
def test_dense_prior_penalty_is_the_mahalanobis_distance(spin: bool) -> None:
    covariance = 1.0e-12 * harmonic_dense_covariance(
        lmax=LMAX, ell_correlation_length=1.2, amplitude=2.0, dtype=torch.complex128
    )
    shape = (2, NALM) if spin else (NALM,)
    generator = torch.Generator().manual_seed(5)
    state = torch.randn(shape, dtype=torch.complex128, generator=generator)
    operator = build_harmonic_dense_prior_operator(state, covariance)
    penalty = operator.apply(state).abs().square().sum()
    rows = state.reshape(-1, NALM)
    expected = (rows.conj() * torch.linalg.solve(covariance, rows.T).T).sum().real
    torch.testing.assert_close(penalty, expected, rtol=1e-8, atol=0.0)


def test_priors_hold_modes_without_power_and_reject_impossible_spectra() -> None:
    cls = torch.tensor([0.0, 0.0, 1.0e-11, 5.0e-12], dtype=torch.float64)
    weights = harmonic_cl_diagonal(lmax=LMAX, cls=cls, dtype=torch.float64)
    scaled = harmonic_cl_diagonal(lmax=LMAX, cls=cls * 1e12, dtype=torch.float64)
    torch.testing.assert_close(weights, scaled * 1e6)
    assert float(weights[0] / weights[2]) > 1e7
    assert float(harmonic_cl_diagonal(lmax=0, cls=cls, min_variance=4.0)) == 0.5
    with pytest.raises(ValueError, match="no positive power"):
        harmonic_cl_diagonal(lmax=1, cls=cls)

    one = torch.ones(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="not positive definite"):
        teb_cls_precision_factors(
            lmax=0, cls_tt=one, cls_ee=one, cls_bb=one, cls_te=1.1 * one
        )
