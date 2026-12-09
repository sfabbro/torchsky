"""Coefficient variances of the FFT profile scan (``torchsky.redshift_scan``)."""

import torch

from torchsky.redshift_scan import profile_scan

F64 = torch.float64


def _design(templates, basis, lag, n_pix):
    """``X_i,(km) = G_m(i) T_k(i − lag)`` ``[N, K·M]``."""
    n_k, n_t = templates.shape
    j = torch.arange(n_pix) - lag
    inside = (j >= 0) & (j < n_t)
    shifted = torch.zeros(n_k, n_pix, dtype=F64)
    shifted[:, inside] = templates[:, j[inside]]
    return (shifted[:, None, :] * basis[None]).reshape(-1, n_pix).T


def test_variances_are_the_inverse_normal_matrix_diagonal():
    gen = torch.Generator().manual_seed(3)
    n_pix, n_t, lags = 120, 220, (-80, -40)
    templates = torch.randn(2, n_t, generator=gen, dtype=F64).cumsum(-1) / 10.0
    x = torch.linspace(-1.0, 1.0, n_pix, dtype=F64)
    basis = torch.stack([torch.ones_like(x), x, 1.5 * x * x - 0.5])[None]
    flux = torch.randn(2, n_pix, generator=gen, dtype=F64)
    weight = torch.rand(2, n_pix, generator=gen, dtype=F64) + 0.5
    for ridge in (0.0, 0.3):
        result = profile_scan(
            flux,
            weight,
            templates,
            basis,
            lags,
            du=1e-4,
            ridge=ridge,
            return_variances=True,
            return_coefficients=True,
        )
        assert result.variances is not None and result.variances.shape == (
            2,
            lags[1] - lags[0] + 1,
            2,
            3,
        )
        for col, lag in enumerate(result.lags.tolist()):
            design = _design(templates, basis[0], lag, n_pix)
            for b in range(2):
                normal = design.T @ (weight[b, :, None] * design)
                normal += ridge * torch.eye(6, dtype=F64)
                expected = torch.linalg.inv(normal).diagonal()
                got = result.variances[b, col].reshape(-1)
                assert torch.allclose(got, expected, rtol=1e-9, atol=0.0), lag


def test_a_coefficient_held_at_zero_costs_its_estimate_over_its_variance():
    gen = torch.Generator().manual_seed(4)
    n_pix, n_t, lags = 90, 160, (-60, -30)
    templates = torch.randn(2, n_t, generator=gen, dtype=F64).cumsum(-1) / 10.0
    x = torch.linspace(-1.0, 1.0, n_pix, dtype=F64)
    basis = torch.stack([torch.ones_like(x), x])[None]
    flux = torch.randn(1, n_pix, generator=gen, dtype=F64)
    weight = torch.rand(1, n_pix, generator=gen, dtype=F64) + 0.5
    result = profile_scan(
        flux,
        weight,
        templates,
        basis,
        lags,
        du=1e-4,
        return_coefficients=True,
        return_variances=True,
    )
    held = (
        result.chi2[0]
        + result.coefficients[0, :, 0, 0].square() / (result.variances[0, :, 0, 0])
    )
    sw = weight[0].sqrt()
    for col, lag in enumerate(result.lags.tolist()):
        design = _design(templates, basis[0], lag, n_pix)[:, 1:]
        fit = torch.linalg.lstsq(sw[:, None] * design, (sw * flux[0])[:, None]).solution
        chi2 = (sw * (flux[0] - (design @ fit)[:, 0])).square().sum()
        assert abs(float(held[col] - chi2)) < 1e-9 * float(chi2), lag
