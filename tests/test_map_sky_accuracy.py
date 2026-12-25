"""Accuracy contracts of the sky estimators: gradients, units, bad pixels."""

from __future__ import annotations

import pytest
import torch

from torchsky._robust import nan_median, nan_median_and_sigma
from torchsky.map import Observation, detect_outliers
from torchsky.map.operators import fit_background_plane
from torchsky.map.sky import (
    CrossExposureSkyCorrector,
    MeshSkyEstimator,
    PolynomialSkyModel,
    huber_location,
    tukey_location,
)
from torchsky.map.sky.estimator import _MeshAxis

UNITS = (1.0e-30, 1.0e-17, 1.0, 1.0e6)


def _plane(height: int, width: int) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float64),
        torch.arange(width, dtype=torch.float64),
        indexing="ij",
    )
    return 20.0 + 0.05 * x - 0.02 * y


def _noisy_plane(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A plane, and the plane with unit noise and 10% of the pixels 50 sigma up."""
    generator = torch.Generator().manual_seed(3)
    plane = _plane(height, width)
    noise = torch.randn(plane.shape, generator=generator, dtype=torch.float64)
    sources = torch.rand(plane.shape, generator=generator) < 0.1
    return plane, plane + noise + 50.0 * sources


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"block_stride": 16},
        {"mesh_filter": None},
        {"mesh_filter": "gaussian"},
        {"mesh_filter_size": 5},
        {"interpolate": "bilinear"},
        {"statistic": "median"},
        {"statistic": "tukey", "self_mask_sigma": 3.0},
        {"mesh_polynomial_order": 1},
        {"mesh_polynomial_order": 4},
    ],
)
@pytest.mark.parametrize("shape", [(96, 96), (100, 147), (70, 331)])
def test_mesh_sky_returns_a_linear_gradient_up_to_the_edge(shape, options) -> None:
    plane = _plane(*shape)
    sky = MeshSkyEstimator(block_size=32, **options)(plane)
    # Cell starts are whole pixels, so centres are evenly spread to one pixel.
    tolerance = 0.05 if options.get("mesh_filter") == "gaussian" else 1.0e-9
    assert float((sky - plane).abs().max()) < tolerance


def test_mesh_cells_cover_the_axis_without_partial_cells() -> None:
    for length in range(1, 200):
        for size, stride in ((32, 32), (32, 16), (32, 24), (7, 3)):
            axis = _MeshAxis.divide(length, size, stride)
            starts = torch.tensor(axis.starts)
            assert axis.starts[0] == 0
            assert axis.starts[-1] + axis.size == length
            gaps = starts.diff()
            assert bool((gaps >= 1).all()) and bool((gaps <= axis.size).all())
            assert gaps.numel() == 0 or int(gaps.max() - gaps.min()) <= 1
    assert _MeshAxis.divide(128, 32, 32).starts == (0, 32, 64, 96)
    assert _MeshAxis.divide(128, 32, 16).starts == tuple(range(0, 97, 16))


def test_mesh_render_windows_are_the_full_image() -> None:
    _, image = _noisy_plane(90, 130)
    estimator = MeshSkyEstimator(block_size=32)

    def tiles():
        yield 0, 90, 0, 130, image, torch.ones_like(image, dtype=torch.bool)

    model = estimator.fit_compact(
        tiles, image_shape=(90, 130), scratch=torch.empty_like(image)
    )
    full = estimator(image)
    window = model.render_window(17, 60, 31, 130)
    torch.testing.assert_close(window, full[17:60, 31:130], rtol=0, atol=1e-12)


@pytest.mark.parametrize("unit", UNITS)
def test_sky_estimates_follow_the_units_of_the_image(unit) -> None:
    plane, image = _noisy_plane(256, 320)
    image[5, 7] = float("nan")
    scaled = (image * unit).to(torch.float32)

    def error(sky: torch.Tensor) -> float:
        return float((sky.to(torch.float64) / unit - plane).abs().max())

    mesh = MeshSkyEstimator(block_size=64, self_mask_sigma=3.0)
    assert error(mesh(scaled)) < 0.15
    assert error(PolynomialSkyModel(order=2, statistic="huber")(scaled)) < 0.3
    assert error(PolynomialSkyModel(order=2, statistic="tukey")(scaled)) < 0.05


@pytest.mark.parametrize("location", [huber_location, tukey_location])
def test_locations_are_equivariant_and_skip_bad_pixels(location) -> None:
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(4, 501, generator=generator, dtype=torch.float64)
    x[:, :50] += 30.0
    expected = location(x)
    assert float(expected.abs().max()) < 0.4
    for unit in (1.0e-300, 1.0e-12, 1.0e12):
        torch.testing.assert_close(location(x * unit) / unit, expected)
    torch.testing.assert_close(location(-x), -expected)
    padding = torch.tensor([float("nan"), float("inf"), -float("inf")])
    padded = torch.cat((x, padding.to(x).expand(4, 3)), dim=1)
    torch.testing.assert_close(location(padded), expected)
    assert bool(torch.isnan(location(torch.full((2, 5), float("nan")))).all())
    assert float(location(torch.tensor([3.0, 3.0, 3.0, 9.0]))) == 3.0


def test_nan_median_averages_the_two_middle_values() -> None:
    nan = float("nan")
    x = torch.tensor(
        [[4.0, 1.0, 3.0, 2.0], [nan, 5.0, 1.0, 2.0], [nan, 7.0, 7.0, nan], [nan] * 4]
    )
    median = nan_median(x)
    torch.testing.assert_close(median[:3], torch.tensor([2.5, 2.0, 7.0]))
    assert bool(median[3].isnan())
    torch.testing.assert_close(nan_median(x.T, 0)[:3], median[:3])
    _, sigma = nan_median_and_sigma(x)
    torch.testing.assert_close(sigma[:3], 1.482602218505602 * torch.tensor([1, 1, 0.0]))


def test_polynomial_sky_rejects_outliers_on_a_steep_gradient() -> None:
    plane, image = _noisy_plane(200, 240)
    clean = torch.where(image - plane > 25.0, torch.nan, image)
    for order in (1, 3):
        model = PolynomialSkyModel(order=order, statistic="tukey")
        # Masked, not-a-number and rejected outliers give the same surface.
        reference = model(clean)
        torch.testing.assert_close(model(image), reference, rtol=0, atol=0.02)
        masked = model(image, mask=torch.isnan(clean))
        torch.testing.assert_close(masked, reference, rtol=0, atol=1e-9)


def test_polynomial_sky_on_support_that_cannot_fix_every_term() -> None:
    plane = _plane(40, 60)
    mask = torch.ones_like(plane, dtype=torch.bool)
    mask[20] = False
    sky = PolynomialSkyModel(order=1)(plane, mask)
    torch.testing.assert_close(sky[20], plane[20])
    assert float(sky.abs().max()) < 100.0


def test_planar_corrector_ignores_sources_under_a_gradient() -> None:
    plane, right = _noisy_plane(128, 160)
    left = torch.zeros_like(right)
    left[:, :40] = float("nan")
    corrected = CrossExposureSkyCorrector(mode="planar").correct([left, right])
    level = corrected[1] - (right - plane)
    assert float(level.abs().max()) < 0.35


@pytest.mark.parametrize("unit", UNITS)
def test_background_plane_clips_in_any_unit(unit) -> None:
    generator = torch.Generator().manual_seed(9)
    y, x = torch.meshgrid(
        torch.arange(40, dtype=torch.float64),
        torch.arange(50, dtype=torch.float64),
        indexing="ij",
    )
    noise = torch.randn(40, 50, generator=generator, dtype=torch.float64)
    residual = 3.0 + 0.4 * x - 0.3 * y + 0.1 * noise
    residual[5:9, 5:9] += 40.0
    fit = fit_background_plane(
        (residual * unit).to(torch.float32),
        torch.ones_like(residual, dtype=torch.bool),
        sigma_clip=4.0,
    )
    coeffs = fit.coeffs.to(torch.float64) / unit
    expected = torch.tensor([0.4, -0.3, 3.0], dtype=torch.float64)
    torch.testing.assert_close(coeffs, expected, rtol=0, atol=0.02)
    assert fit.detrended_rms / unit == pytest.approx(0.1, rel=0.1)
    assert 0.9 < fit.leakage_fraction < 1.1


def test_outlier_detection_does_not_depend_on_image_units() -> None:
    generator = torch.Generator().manual_seed(4)
    size = 48
    header = {
        "NAXIS": 2,
        "NAXIS1": size,
        "NAXIS2": size,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 24.5,
        "CRPIX2": 24.5,
        "CRVAL1": 150.0,
        "CRVAL2": 2.0,
        "CDELT1": -1.0e-4,
        "CDELT2": 1.0e-4,
    }
    images = [
        5.0 + 0.1 * torch.randn(size, size, generator=generator) for _ in range(4)
    ]
    images[1][20, 20] += 50.0
    for unit in (1.0e-9, 1.0, 1.0e8):
        observations = [
            Observation(
                data=image * unit,
                header=header,
                weight_map=torch.full((size, size), 100.0 / unit**2),
                weight_type="ivm",
            )
            for image in images
        ]
        masks, _ = detect_outliers(observations, gain=None)
        assert [int(mask.sum()) for mask in masks] == [0, 1, 0, 0]
        assert bool(masks[1][20, 20])
