"""Local photometric and common-blur identifiability contracts."""

import pytest
import torch

from torchsky.map.operators.epsf import GaussianPixelResponse
from torchsky.map.operators.nuisance import local_gaussian_query_uncertainty


def test_two_unknown_blurs_and_one_independent_calibration():
    # Observed variance is intrinsic variance plus the PSF variance of the visit.
    jac = torch.tensor([[1, 1, 0], [1, 0, 1]], dtype=torch.float64)
    gradients = jac.new_tensor([[0, 1, 0], [0, -1, 1], [0, 0, 0]])
    blind = local_gaussian_query_uncertainty(jac, gradients)
    assert blind.rank == 2 and blind.estimable.tolist() == [False, True, True]
    torch.testing.assert_close(
        blind.standard_error.square(), jac.new_tensor([torch.inf, 2, 0])
    )
    calibrated = local_gaussian_query_uncertainty(
        torch.cat((jac, jac.new_tensor([[2, 0, 0]]))), gradients
    )
    assert calibrated.rank == 3 and calibrated.estimable.all()
    torch.testing.assert_close(
        calibrated.standard_error.square(), jac.new_tensor([1.25, 2, 0])
    )


def test_flux_ratio_uncertainty_profiles_blend_and_psf_width():
    y, x = torch.meshgrid(
        torch.arange(9, dtype=torch.float64),
        torch.arange(10, dtype=torch.float64),
        indexing="ij",
    )
    pixels = torch.stack((x, y), -1)
    params = pixels.new_tensor([5.0, 2.0, 4.1, 3.2, 5.25, 3.34, 0.77, 0.46])

    def prediction(p):
        psf = GaussianPixelResponse(p[6])
        return (
            p[0] * psf(pixels - p[2:4]) + p[1] * psf(pixels - p[4:6]) + p[7]
        ).flatten()

    jac = torch.autograd.functional.jacobian(prediction, params)
    jac = jac / torch.linspace(0.1, 0.3, len(jac), dtype=params.dtype)[:, None]
    grad = torch.autograd.functional.jacobian(lambda p: p[1] / p[0], params).reshape(
        1, -1
    )
    full = local_gaussian_query_uncertainty(jac, grad)
    assert full.rank == 8 and full.estimable.item()
    direct = grad @ torch.linalg.solve(jac.mT @ jac, grad.mT)
    torch.testing.assert_close(full.standard_error.square(), direct.ravel())
    known = [0, 1, 7]
    conditional = local_gaussian_query_uncertainty(jac[:, known], grad[:, known])
    assert conditional.standard_error.item() < full.standard_error.item()


def test_weak_direction_and_empty_data():
    jac = torch.diag(torch.tensor([1.0, 1e-8], dtype=torch.float64))
    q = torch.eye(2, dtype=jac.dtype)
    assert local_gaussian_query_uncertainty(jac, q).estimable.all()
    assert local_gaussian_query_uncertainty(jac, q, rcond=1e-7).estimable.tolist() == [
        True,
        False,
    ]
    empty = local_gaussian_query_uncertainty(jac[:0], q)
    assert empty.rank == 0 and torch.isinf(empty.standard_error).all()
    with pytest.raises(ValueError, match="rcond"):
        local_gaussian_query_uncertainty(jac, q, rcond=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        local_gaussian_query_uncertainty(jac * torch.inf, q)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_parameter_units_do_not_change_what_is_estimable(dtype):
    generator = torch.Generator().manual_seed(4)
    jac = torch.randn(30, 3, dtype=dtype, generator=generator)
    grad = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, -2.0, 0.5]]).to(dtype)
    units = torch.tensor([1e-18, 1.0, 1e12], dtype=dtype)
    reference = local_gaussian_query_uncertainty(jac, grad)
    scaled = local_gaussian_query_uncertainty(jac * units, grad * units)
    assert reference.rank == scaled.rank == 3
    assert scaled.estimable.all()
    torch.testing.assert_close(scaled.standard_error, reference.standard_error)
