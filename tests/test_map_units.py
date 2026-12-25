"""Coadds give the same sky whatever the units of the images.

Images come in counts, in Jy per pixel or in W/m2/Hz. Scaling every image by a
constant must scale the coadd by it and the inverse variance by its inverse
square, with no absolute threshold in the way.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
import torchfits

from torchsky.map import (
    Observation,
    OutlierConfig,
    coadd,
    coadd_cube,
    coadd_healpix,
    coadd_image_plane,
)
from torchsky.map.operators.pixel_area import pixel_area_sr_at
from torchsky.wcs import WCS

SIZE = 40
#: The inverse variances of the last two do not fit float32.
UNITS = (1.0e-17, 1.0e-9, 1.0e6, 1.0e12, 1.0e-20, 1.0e-32)


def _header(shift: float = 0.0, scale: float = 1.0e-4) -> dict:
    return {
        "NAXIS": 2,
        "NAXIS1": SIZE,
        "NAXIS2": SIZE,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": SIZE / 2 + 0.5 + shift,
        "CRPIX2": SIZE / 2 + 0.5 - 0.6 * shift,
        "CRVAL1": 150.0,
        "CRVAL2": 2.0,
        "CDELT1": -scale,
        "CDELT2": scale,
    }


def _observations(unit: float, *, noise: bool = True, **extra) -> list[Observation]:
    generator = torch.Generator().manual_seed(8)
    dtype = torch.float32 if 1.0e-19 < unit else torch.float64
    observations = []
    for shift in (0.0, 1.3, -0.7, 0.4):
        image = 10.0 + torch.randn(SIZE, SIZE, generator=generator)
        weight = 0.5 + torch.rand(SIZE, SIZE, generator=generator)
        variance = {
            "weight_map": (weight.double() / unit**2).to(dtype=dtype),
            "weight_type": "ivm",
        }
        observations.append(
            Observation(
                data=(image.double() * unit).to(dtype=dtype),
                header=_header(shift),
                **(variance if noise else {}),
                **extra,
            )
        )
    observations[1].data[20, 20] += 1.0e3 * unit
    return observations


def _assert_scaled(value, reference, factor: float) -> None:
    torch.testing.assert_close(
        value.double() / factor, reference.double(), rtol=2.0e-5, atol=2.0e-4
    )


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("semantics", ["surface_brightness", "flux"])
@pytest.mark.parametrize(
    ("kernel", "method"),
    [
        ("bilinear", "weighted_mean"),
        ("bilinear", "sigma_clipped"),
        ("lanczos3", "weighted_mean"),
        ("drizzle_square", "weighted_mean"),
        ("drizzle_gaussian", "weighted_mean"),
    ],
)
def test_image_coadd_follows_the_units(unit, semantics, kernel, method) -> None:
    def coadd(factor: float):
        return coadd_image_plane(
            _observations(factor),
            target_header=_header(),
            resampling_kernel=kernel,
            value_semantics=semantics,
            stacking_method=method,
        )

    reference, scaled = coadd(1.0), coadd(unit)
    assert float(reference.inverse_variance.max()) > 1.0
    _assert_scaled(scaled.data, reference.data, unit)
    _assert_scaled(scaled.inverse_variance, reference.inverse_variance, unit**-2)
    _assert_scaled(scaled.correlation_factor, reference.correlation_factor, 1.0)


@pytest.mark.parametrize("unit", UNITS)
def test_sigma_clipping_without_a_noise_model_follows_the_units(unit) -> None:
    def coadd(factor: float):
        return coadd_image_plane(
            _observations(factor, noise=False),
            target_header=_header(),
            stacking_method="sigma_clipped",
        )

    reference, scaled = coadd(1.0), coadd(unit)
    assert float(reference.data[20, 20]) < 20.0
    _assert_scaled(scaled.data, reference.data, unit)
    assert torch.equal(scaled.overlap_count, reference.overlap_count)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("kernel", ["linear", "nearest", "drizzle", "emsm"])
def test_cube_coadd_follows_the_units(unit, kernel) -> None:
    wavelengths = [5000.0, 5010.0, 5020.0]

    def coadd(factor: float):
        return coadd_cube(
            _observations(factor, wavelength=5010.0),
            _header(),
            wavelengths=wavelengths,
            spectral_kernel=kernel,
        )

    reference, scaled = coadd(1.0), coadd(unit)
    _assert_scaled(scaled.data, reference.data, unit)
    _assert_scaled(scaled.weight, reference.weight, unit**-2)
    if reference.inverse_variance is not None:
        _assert_scaled(scaled.inverse_variance, reference.inverse_variance, unit**-2)


@pytest.mark.parametrize("sparse", [False, True])
def test_healpix_coadd_follows_the_units(sparse) -> None:
    longitude = torch.tensor([150.0, 150.001], dtype=torch.float64)
    latitude = torch.tensor([2.0, 1.999], dtype=torch.float64)
    header = _header(scale=0.05)

    def coadd(factor: float):
        observations = [
            Observation(
                data=torch.full((SIZE, SIZE), 3.0 * factor, dtype=torch.float64),
                header=header,
                weight_map=torch.full((SIZE, SIZE), factor**-2, dtype=torch.float64),
                weight_type="ivm",
            )
        ]
        result = coadd_healpix(observations, nside=256, sparse=sparse)
        if sparse:
            return result.data.interpolate(longitude, latitude)
        return result.data[result.weight > 0]

    for unit in (1.0, *UNITS):
        values = coadd(unit)
        assert values.numel() > 0
        torch.testing.assert_close(
            values.double() / unit,
            torch.full_like(values.double(), 3.0),
            rtol=1.0e-6,
            atol=0.0,
        )


def test_small_units_reach_every_product_of_a_coadd(tmp_path) -> None:
    """Outliers, a sky estimator, variance components, the file and its provenance."""
    unit = 1.0e-20

    def run(factor: float):
        observations = [
            replace(
                item,
                weight_map=None,
                var_poisson=0.25 / item.weight_map,
                var_rnoise=0.75 / item.weight_map,
                photometric_scale=2.0,
            )
            for item in _observations(factor)
        ]
        return coadd(
            [replace(item, weight_type="weight") for item in observations],
            _header(),
            outliers=OutlierConfig(min_floor=0.1 * factor),
            background_estimator=lambda image, mask: torch.full_like(
                image, 6.0 * factor
            ),
            output_path=str(tmp_path / f"{factor}.fits"),
        )

    reference, scaled = run(1.0), run(unit)
    assert float(reference.data[20, 20]) < 20.0
    for name, power in (
        ("data", 1),
        ("weight", -2),
        ("inverse_variance", -2),
        ("var_poisson", 2),
        ("var_rnoise", 2),
    ):
        _assert_scaled(getattr(scaled, name), getattr(reference, name), unit**power)
    operators = scaled.provenance["observation_operators"]
    assert [item["photometric_scale"] for item in operators] == [2.0] * 4
    written = torchfits.read(str(tmp_path / f"{unit}.fits"), 0)
    _assert_scaled(written, reference.data, unit)


def test_weights_that_float32_cannot_hold_are_refused() -> None:
    observations = _observations(1.0)
    observations[2] = replace(
        observations[2], weight_map=1.0e40 * observations[2].weight_map.double()
    )
    # No unit suits exposures whose weights differ by 40 orders of magnitude.
    with pytest.raises(ValueError, match="photometric_scale"):
        coadd(observations, _header())


@pytest.mark.parametrize("arcsec", [60.0, 0.1, 1.0e-3, 1.0e-5])
@pytest.mark.parametrize("projection", ["TAN", "SIN"])
def test_pixel_area_has_no_smallest_pixel(arcsec, projection) -> None:
    header = _header(scale=arcsec / 3600.0)
    header["CTYPE1"], header["CTYPE2"] = f"RA---{projection}", f"DEC--{projection}"
    centre = torch.tensor(SIZE / 2 - 0.5, dtype=torch.float64)
    area = float(pixel_area_sr_at(WCS(header), centre, centre))
    assert area == pytest.approx(math.radians(arcsec / 3600.0) ** 2, rel=1.0e-4)
