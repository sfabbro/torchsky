"""Known sources rendered through an exposure's PSF: exactness on the pixel grid."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import special
import torch

from torchsky.map.field import FieldObservation, PSFSpec
from torchsky.scene import SourceCatalogScene
from torchsky.scene._profiles import ExposurePSF, sersic_b
from torchsky.scene.sources import offset_sky
from torchsky.wcs import WCS

F64 = torch.float64
SIZE = 41


def _header(size: int = SIZE) -> dict:
    return {
        "NAXIS": 2,
        "NAXIS1": size,
        "NAXIS2": size,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 0.5 * (size + 1),
        "CRPIX2": 0.5 * (size + 1),
        "CRVAL1": 180.0,
        "CRVAL2": 20.0,
        "CDELT1": -1.0 / 3600.0,
        "CDELT2": 1.0 / 3600.0,
    }


def _gaussian(x: float, y: float, sigma: float, size: int = SIZE) -> torch.Tensor:
    axis = torch.arange(size, dtype=F64)
    row = torch.exp(-0.5 * ((axis - y) / sigma) ** 2)
    column = torch.exp(-0.5 * ((axis - x) / sigma) ** 2)
    return row[:, None] * column / (2.0 * math.pi * sigma**2)


def _scene(x: float, y: float, **kwargs) -> SourceCatalogScene:
    position = torch.tensor([x], dtype=F64), torch.tensor([y], dtype=F64)
    lon, lat = WCS(_header()).pixel_to_world(*position)
    return SourceCatalogScene(
        lon, lat, coefficients=torch.ones(1, 1, dtype=F64), **kwargs
    )


def _observation(psf: PSFSpec) -> FieldObservation:
    return FieldObservation(
        image=torch.zeros(SIZE, SIZE, dtype=F64), header=_header(), psf_spec=psf
    )


def _kernel(sigma: float) -> PSFSpec:
    return PSFSpec.kernel(_gaussian(12.0, 12.0, sigma, 25))


@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.25, 0.1), (0.5, 0.5)])
@pytest.mark.parametrize("sigma", [1.0, 1.7])
def test_point_source_is_the_psf_at_its_subpixel_offset(sigma, offset) -> None:
    x, y = 20.0 + offset[0], 20.0 + offset[1]
    truth = _gaussian(x, y, sigma)
    exact = _scene(x, y).render_observation(_observation(PSFSpec.gaussian(sigma)))
    tabulated = _scene(x, y).render_observation(_observation(_kernel(sigma)))
    peak = float(truth.max())
    # Stamps end a few sigma out, where the PSF is below 1e-5 of its peak.
    assert float((exact - truth).abs().max()) < 2e-5 * peak
    assert float((tabulated - truth).abs().max()) < 5e-3 * peak
    # The matched-filter flux of a star does not depend on where it falls.
    for image in (exact, tabulated):
        assert float((image * truth).sum() / truth.square().sum()) == pytest.approx(
            1.0, abs=1e-3
        )


def test_off_image_source_still_contributes_its_wings() -> None:
    x, y = -1.6, 20.3
    for psf in (PSFSpec.gaussian(1.5), _kernel(1.5)):
        image = _scene(x, y).render_observation(_observation(psf))
        truth = _gaussian(x, y, 1.5)
        assert float((image - truth).abs().max()) < 2e-3 * float(truth.max())
        assert float(image.sum()) > 0.1


@pytest.mark.parametrize("shape", [(0.05, 0.05), (0.4, 0.1), (1.2, 0.9), (3.0, 0.3)])
def test_gaussian_source_is_convolved_exactly(shape) -> None:
    major, minor = shape
    angle = math.radians(30.0)
    # East is towards smaller x in this header.
    axes = np.array(
        [[-math.sin(angle), math.cos(angle)], [math.cos(angle), math.sin(angle)]]
    )
    covariance = axes @ np.diag([major**2, minor**2]) @ axes.T + 1.2**2 * np.eye(2)
    grid = np.arange(SIZE)
    dx, dy = np.meshgrid(grid - 20.3, grid - 19.6)
    offset = np.stack((dx, dy), -1)
    truth = torch.from_numpy(
        np.exp(
            -0.5 * np.einsum("...i,ij,...j", offset, np.linalg.inv(covariance), offset)
        )
        / (2.0 * math.pi * math.sqrt(np.linalg.det(covariance)))
    )
    scene = _scene(
        20.3,
        19.6,
        morphology="gaussian",
        gaussian_parameters=torch.tensor([[major, minor, 30.0]], dtype=F64),
    )
    for psf, tolerance in ((PSFSpec.gaussian(1.2), 1e-4), (_kernel(1.2), 3e-3)):
        image = scene.render_observation(_observation(psf))
        assert float((image - truth).abs().max()) < tolerance * float(truth.max())


def _sersic_truth(x, y, radius, q, n, sigma) -> torch.Tensor:
    """Brute-force convolution in polar coordinates, at position angle zero."""
    b = special.gammaincinv(2.0 * n, 0.5)
    norm = 2.0 * math.pi * n * special.gamma(2.0 * n) * b ** (-2.0 * n)
    edges = np.linspace(math.log(1e-6), math.log(40.0 / (radius * q)), 1201)
    step = edges[1] - edges[0]
    r = np.exp(edges[:-1] + 0.5 * step)
    theta = 2.0 * np.pi * (np.arange(400) + 0.5) / 400
    grid = np.arange(SIZE)
    image = np.zeros((SIZE, SIZE))
    for ring in np.array_split(r, 24):
        ring = ring[:, None]
        weight = np.exp(-b * ring ** (1.0 / n)) / norm * ring**2 * step
        weight = np.broadcast_to(weight * 2.0 * np.pi / 400, (ring.size, 400)).ravel()
        px = (x + q * radius * ring * np.cos(theta)).ravel()
        py = (y + radius * ring * np.sin(theta)).ravel()
        column = np.exp(-0.5 * ((grid - px[:, None]) / sigma) ** 2)
        row = np.exp(-0.5 * ((grid - py[:, None]) / sigma) ** 2)
        image += (row * weight[:, None]).T @ column
    return torch.from_numpy(image / (2.0 * math.pi * sigma**2))


@pytest.mark.parametrize(
    ("radius", "q", "n"),
    [
        (0.3, 0.7, 0.5),
        (0.3, 0.7, 4.0),
        (2.5, 0.3, 1.0),
        (2.5, 0.3, 4.0),
        (4.0, 1.0, 8.0),
    ],
)
def test_sersic_source_matches_brute_force_integration(radius, q, n) -> None:
    truth = _sersic_truth(20.3, 19.6, radius, q, n, 1.2)
    scene = _scene(
        20.3,
        19.6,
        morphology="sersic",
        sersic_parameters=torch.tensor([[radius, q, 0.0, n]], dtype=F64),
        support_radius_arcsec=30.0,
    )
    for psf, tolerance in ((PSFSpec.gaussian(1.2), 5e-4), (_kernel(1.2), 3e-3)):
        image = scene.render_observation(_observation(psf))
        assert float((image - truth).abs().max()) < tolerance * float(truth.max())


def test_sersic_b_holds_half_the_flux_and_has_the_right_slope() -> None:
    for n in (0.3, 0.5, 1.0, 4.0, 8.0):
        index = torch.tensor(n, dtype=F64, requires_grad=True)
        b = sersic_b(index)
        assert float(b.detach()) == pytest.approx(
            special.gammaincinv(2.0 * n, 0.5), rel=1e-12
        )
        (slope,) = torch.autograd.grad(b, index)
        h = 1e-5
        numeric = (
            special.gammaincinv(2.0 * (n + h), 0.5)
            - special.gammaincinv(2.0 * (n - h), 0.5)
        ) / (2.0 * h)
        assert float(slope) == pytest.approx(numeric, rel=1e-6)


def test_source_images_are_differentiable_in_position_and_shape() -> None:
    psf = ExposurePSF(
        PSFSpec.gaussian(1.1), (SIZE, SIZE), dtype=F64, device=torch.device("cpu")
    )
    window = (14, 27, 14, 27)
    x = torch.tensor(20.3, dtype=F64, requires_grad=True)
    y = torch.tensor(19.8, dtype=F64, requires_grad=True)
    matrix = torch.tensor([[1.5, 0.2], [-0.3, 0.8]], dtype=F64, requires_grad=True)
    index = torch.tensor(2.2, dtype=F64, requires_grad=True)
    probe = torch.randn(13, 13, dtype=F64, generator=torch.Generator().manual_seed(0))

    def sersic(*inputs):
        return (psf.sersic(*inputs, window) * probe).sum()

    def gaussian(x, y, matrix):
        return (psf.gaussian(x, y, matrix @ matrix.T, window) * probe).sum()

    for function, inputs in (
        (sersic, (x, y, matrix, index)),
        (gaussian, (x, y, matrix)),
    ):
        gradient = torch.autograd.grad(function(*inputs), inputs)
        for position, value in enumerate(inputs):
            h = 1e-5
            step = torch.zeros_like(value)
            step.reshape(-1)[0] = h
            sides = [
                function(
                    *(
                        v.detach() + (sign * step if k == position else 0.0)
                        for k, v in enumerate(inputs)
                    )
                )
                for sign in (1.0, -1.0)
            ]
            numeric = float(sides[0] - sides[1]) / (2.0 * h)
            assert float(gradient[position].reshape(-1)[0]) == pytest.approx(
                numeric, rel=1e-3, abs=1e-6
            )


def test_tangent_offsets_hold_at_the_pole_and_across_longitude_zero() -> None:
    lon = torch.tensor([359.9999, 10.0], dtype=F64)
    lat = torch.tensor([0.0, 89.9999], dtype=F64)
    east = torch.tensor([3.6, 0.36], dtype=F64)
    new_lon, new_lat = offset_sky(lon, lat, east, torch.zeros(2, dtype=F64))
    assert float(new_lon[0]) == pytest.approx(0.0009, abs=1e-9)
    # 0.36 arcsec east of a point 0.36 arcsec from the pole: 45 degrees round it.
    assert float(new_lon[1]) == pytest.approx(55.0, abs=1e-4)
    assert float((90.0 - new_lat[1]) * 3600.0) == pytest.approx(0.36 * math.sqrt(2.0))
