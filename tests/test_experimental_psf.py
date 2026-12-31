"""torchsky.experimental.psf: the blur of an instrument from the stars on its exposures.

The stars are Gaussians integrated over their pixels in closed form, so the truth does not
come from the splines or the tables that are tested.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from torchsky.experimental.optics import Optics
from torchsky.experimental.psf import MeasuredPSF, StarField, measure_psf
from torchsky.experimental.record import Exposure, Response, gather
from torchsky.experimental.render import PSFModes
from torchsky.map import Target

F64 = torch.float64
SIDE, RADIUS, LEVEL, READ = 240, 8, 40.0, 4.0


def widths(x, y, base: float, change: float):
    """Standard deviations along the columns and the rows, which change across the detector."""
    return base * (1 + change * (2 * x / SIDE - 1)), base * (
        1 - change * (2 * y / SIDE - 1)
    )


def star(x, y, sx, sy, shape=(SIDE, SIDE)) -> torch.Tensor:
    def along(p, s, n):
        edge = (torch.arange(n + 1, dtype=F64) - 0.5 - p) / (s * math.sqrt(2))
        return torch.erf(edge).diff() / 2

    return along(y, sy, shape[0])[:, None] * along(x, sx, shape[1])


def places(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r = torch.Generator().manual_seed(seed)
    x, y = (torch.rand(count, generator=r, dtype=F64) * (SIDE - 1) for _ in range(2))
    return x, y, 10 ** (4.0 + 1.5 * torch.rand(count, generator=r, dtype=F64))


def expose(x, y, flux, seed, base=1.4, change=0.0, dither=(0.0, 0.0)) -> StarField:
    r = torch.Generator().manual_seed(1000 + seed)
    x, y = x + dither[0], y + dither[1]
    light = torch.zeros(SIDE, SIDE, dtype=F64)
    for a, b, f in zip(x.tolist(), y.tolist(), flux.tolist(), strict=True):
        light += f * star(a, b, *widths(a, b, base, change))
    data = torch.poisson(light + LEVEL, generator=r) - LEVEL
    data += READ * torch.randn(SIDE, SIDE, generator=r, dtype=F64)
    wrong = 0.2 * torch.randn(2, len(x), generator=r, dtype=F64)
    variance = torch.full_like(data, LEVEL + READ**2)
    return StarField(data, variance, x + wrong[0], y + wrong[1], photon=1.0)


def error(psf: MeasuredPSF, x: float, y: float, base: float, change: float) -> float:
    """Root sum of squares of the blur at a place minus the true one, over that of the truth.

    On the pixels of a star in the middle of one; a round truth has the same centroid."""
    fine, middle = psf.oversample, psf.at(x, y).shape[-1] // 2
    cells = middle + fine * torch.arange(-RADIUS, RADIUS + 1)
    own = psf.at(x, y)[cells][:, cells] * fine**2
    n = 2 * RADIUS + 1
    true = star(RADIUS, RADIUS, *widths(x, y, base, change), shape=(n, n))
    return float((own - true / true.sum()).norm() / true.norm())


def test_a_blur_that_changes_over_the_detector_is_found():
    field = expose(*places(50, 0), 0, change=0.12)
    psf = measure_psf(field, RADIUS, max_order=1)
    assert psf.order == 1
    for x, y in ((40, 40), (200, 60), (120, 200)):
        assert error(psf, x, y, 1.4, 0.12) < 0.02
    assert error(psf, 200, 200, 1.4, 0.0) > 0.05  # the change is a real one
    assert psf.error < 0.02
    # over the light of a star, and not over its brightest pixel, as seen for a Gaussian
    assert psf.response.error == pytest.approx(math.sqrt(2) * psf.error, rel=0.05)


def test_one_blur_for_all_places_stays_one():
    psf = measure_psf(expose(*places(40, 1), 1), RADIUS, max_order=1)
    assert psf.order == 0 and psf.response.weights is None
    assert error(psf, 100, 100, 1.4, 0.0) < 0.01


def test_dithers_show_a_blur_finer_than_a_pixel():
    x, y, flux = places(20, 2)
    moves = ((0.0, 0.0), (2.5, 0.25), (0.25, 3.5), (4.75, 4.75))
    fields = [
        expose(x, y, flux, 10 + k, base=0.5, dither=m) for k, m in enumerate(moves)
    ]
    psf = measure_psf(fields, RADIUS, order=0)
    assert psf.oversample >= 3
    assert error(psf, 100, 100, 0.5, 0.0) < 0.01


def test_the_tables_keep_their_conventions():
    psf = measure_psf(expose(*places(30, 3), 3, change=0.1), RADIUS, order=1)
    tables = psf.response.psf.modes
    sums = tables.sum((1, 2))
    torch.testing.assert_close(sums[0], torch.ones((), dtype=F64), atol=2e-3, rtol=0)
    assert float(sums[1:].abs().max()) < 2e-3
    half = tables.shape[-1] // 2
    axis = torch.arange(-half, half + 1, dtype=F64) / psf.oversample
    window = torch.exp(-4 * math.log(2) * (axis / psf.fwhm) ** 2)
    for table in tables:
        seen = table * window * window[:, None]
        assert abs(float((seen * axis).sum())) < 1e-6
        assert abs(float((seen * axis[:, None]).sum())) < 1e-6


def test_fluxes_and_places_of_the_stars_are_right():
    x, y, flux = places(40, 4)
    stars = measure_psf(expose(x, y, flux, 4), RADIUS, order=0).stars
    near = (x[stars.source] - stars.x).hypot(y[stars.source] - stars.y)
    ratio = stars.flux / flux[stars.source]
    assert float(near.median()) < 0.03
    assert abs(float(ratio.median()) - 1) < 0.01
    assert 0.5 < float(stars.misfit.median()) < 1.5


def test_pairs_cosmic_rays_and_dead_columns_do_not_shape_the_blur():
    x, y, flux = places(48, 5)
    odd = torch.arange(48) % 6 == 0
    both = [torch.cat([v, v[odd] + d]) for v, d in ((x, 1.8), (y, 0.9))]
    field = expose(*both, torch.cat([flux, flux[odd] / 2]), 5)
    data, mask = field.data.clone(), torch.ones(SIDE, SIDE, dtype=torch.bool)
    hit = torch.randint(0, SIDE**2, (150,), generator=torch.Generator().manual_seed(6))
    data.view(-1)[hit] += 3000.0
    mask[:, ::61] = False
    data[~mask] = math.nan
    psf = measure_psf(StarField(data, field.variance, x, y, mask, 1.0), RADIUS, order=0)
    assert error(psf, 100, 100, 1.4, 0.0) < 0.02
    bright = flux[psf.stars.source] > 2e4
    assert not bool(psf.stars.used[odd[psf.stars.source] & bright].any())


def test_listed_neighbours_are_fitted_along():
    x, y, flux = places(40, 7)
    close = (
        torch.cat([x, x + 4.0]),
        torch.cat([y, y - 2.0]),
        torch.cat([flux, flux / 3]),
    )
    psf = measure_psf(expose(*close, 7), RADIUS, order=0)
    assert error(psf, 100, 100, 1.4, 0.0) < 0.01


def test_galaxies_may_be_left_out():
    x, y, flux = places(30, 8)
    field = expose(x, y, flux, 8)
    star_like = torch.arange(30) % 3 != 0
    psf = measure_psf(replace(field, star=star_like), RADIUS, order=0)
    assert bool(star_like[psf.stars.source].all())


def test_a_record_measures_with_the_blur():
    """Fluxes of a new exposure through the measured blur, which changes over the detector."""
    psf = measure_psf(expose(*places(50, 9), 9, change=0.1), RADIUS, order=1)
    assert isinstance(psf.response, Response)
    p = 0.1 / 3600
    grid = {
        "NAXIS": 2,
        "NAXIS1": 2 * SIDE + 80,
        "NAXIS2": 2 * SIDE + 80,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": 30.0,
        "CRVAL2": 0.0,
        "CRPIX1": SIDE + 40.5,
        "CRPIX2": SIDE + 40.5,
        "CDELT1": -p / 2,
        "CDELT2": p / 2,
    }
    header = grid | {"NAXIS1": SIDE, "NAXIS2": SIDE, "CDELT1": -p, "CDELT2": p}
    header |= {"CRPIX1": (SIDE + 1) / 2, "CRPIX2": (SIDE + 1) / 2}
    x = torch.tensor([50.3, 180.6, 60.2, 190.8], dtype=F64)
    y = torch.tensor([60.7, 50.1, 185.4, 170.9], dtype=F64)
    flux = torch.tensor([4e4, 5e4, 6e4, 7e4], dtype=F64)
    new = expose(x, y, flux, 11, change=0.1)
    variance = new.variance + (new.data * 0).clamp(min=0)
    exposure = Exposure(new.data, variance, header, psf.response, "r")
    target = Target(grid)
    record = gather([exposure], target)
    lon, lat = exposure_wcs(header).pixel_to_world(x, y)
    got = record.measure("r", lon, lat).flux / 0.1**2  # of a pixel of 0.1 arcsec
    torch.testing.assert_close(got, flux, rtol=0.03, atol=0)


def test_an_exposure_and_a_list_of_stars_are_enough():
    """The stars are given on the sky, and some of them are not on the exposure."""
    x, y, flux = places(30, 14)
    field = expose(x, y, flux, 14)
    header = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 30.0, "CRVAL2": 5.0}
    header |= {"CRPIX1": 100.0, "CRPIX2": 90.0, "CDELT1": -1e-4, "CDELT2": 1e-4}
    far = torch.tensor([-300.0, SIDE + 5.0], dtype=F64)
    sky = exposure_wcs(header).pixel_to_world(
        torch.cat([far, field.x]), torch.cat([far, field.y])
    )
    unit = 1e-3  # the light in another unit, and what a photon adds as an image
    exposure = Exposure(
        *(
            field.data * unit,
            field.variance * unit**2,
            header,
            Response(torch.ones(1, 1, 1)),
        ),
        "r",
        photon=torch.full_like(field.data, unit),
    )
    got = measure_psf(StarField.of(exposure, *sky), RADIUS, order=0)
    want = measure_psf(field, RADIUS, order=0)
    torch.testing.assert_close(got.at(9, 9), want.at(9, 9), atol=1e-6, rtol=0)
    assert torch.equal(got.stars.source, want.stars.source)


def exposure_wcs(header: dict):
    from torchsky.wcs import WCS

    return WCS(header)


def test_a_table_of_the_caller_can_be_the_start():
    start = PSFModes.gaussian(1.5, oversample=4, half_width=8)
    field = expose(*places(30, 12), 12)
    with pytest.raises(ValueError, match="pixel included"):
        measure_psf(field, RADIUS, start=start, order=0)
    start = replace(start, pixel_integrated=True)
    psf = measure_psf(field, RADIUS, start=start, order=0)
    assert error(psf, 100, 100, 1.4, 0.0) < 0.01


def test_wrong_input_is_refused():
    field = expose(*places(12, 13), 13)
    with pytest.raises(ValueError, match="signal-to-noise"):
        measure_psf(field, RADIUS, min_snr=1e6)
    with pytest.raises(ValueError, match="stars are bright enough"):
        some = StarField(field.data, field.variance, field.x[:2], field.y[:2])
        measure_psf(some, RADIUS)
    with pytest.raises(ValueError, match="one detector"):
        other = StarField(
            field.data[:200], field.variance[:200], field.x[:3], field.y[:3]
        )
        measure_psf([field, other], RADIUS)
    with pytest.raises(ValueError, match="radius"):
        measure_psf(field, 2)
    with pytest.raises(ValueError, match="photon"):
        replace(field, photon=-1.0)
    with pytest.raises(TypeError, match="mask"):
        replace(field, mask=torch.ones(SIDE, SIDE))


def airy(x: float, y: float, scale: float, hole: float) -> torch.Tensor:
    """Share of a star's light in every pixel behind a round mirror with a round hole, from
    the closed form with Bessel functions. ``scale`` is lambda over D in pixels."""
    fine = 9
    p = (torch.arange(SIDE * fine, dtype=F64) + 0.5) / fine - 0.5
    v = math.pi * torch.hypot(p - x, (p - y)[:, None]).clamp(min=1e-9) / scale
    field = 2 * torch.special.bessel_j1(v) / v
    field -= hole**2 * 2 * torch.special.bessel_j1(hole * v) / (hole * v)
    peak = math.pi / 4 / scale**2 / (1 - hole**2)
    return peak * torch.nn.functional.avg_pool2d(field[None] ** 2, fine)[0]


def test_a_blur_for_the_colour_of_a_source():
    """Red stars are wider here. The blur of a colour has the width of that colour, also for
    galaxies that are redder than the stars."""
    r = torch.Generator().manual_seed(4)
    x, y = (torch.rand(25, generator=r, dtype=F64) * 200 for _ in range(2))
    wavelength = 0.67 + 0.06 * torch.rand(25, generator=r, dtype=F64)
    edges = torch.arange(201, dtype=F64) - 0.5
    sigma = 2.0 * wavelength[:, None]  # pixels

    def across(center):
        return torch.erf((edges - center[:, None]) / (sigma * 2**0.5)).diff() / 2

    light = torch.einsum("sy,sx->yx", across(y), across(x)) * 2e5
    data = torch.poisson(light + LEVEL, generator=r) - LEVEL
    variance = torch.full_like(data, LEVEL)
    field = StarField(data, variance, x, y, photon=1.0, wavelength=wavelength)
    psf = measure_psf(field, 8, order=0)

    def width(table):
        o = (torch.arange(len(table), dtype=F64) - len(table) // 2) / psf.oversample
        return float(((table * o**2).sum() / table.sum() - 1 / 12).sqrt())

    for colour in (0.62, 0.78):
        assert abs(width(psf.at(100, 100, colour)) / (2 * colour) - 1) < 0.01
    assert abs(width(psf.at(100, 100)) / (2 * float(wavelength.mean())) - 1) < 0.01


def test_diffraction_tells_the_light_in_the_wings():
    """Six stars tell the optics, and with it the light that a level under them hides."""
    x, y = (torch.tensor(v, dtype=F64) for v in ([40.3, 121, 200.6], [50.1, 180.8]))
    x, y = (v.flatten() for v in torch.meshgrid(x, y, indexing="ij"))
    flux = torch.linspace(3e5, 6e5, 6, dtype=F64)
    shares = [airy(*at, 1.2, 0.35) for at in zip(x.tolist(), y.tolist(), strict=True)]
    r = torch.Generator().manual_seed(8)
    light = sum(f * s for f, s in zip(flux, shares, strict=True))
    data = torch.poisson(light + LEVEL, generator=r) - LEVEL
    field = StarField(data, torch.full_like(data, LEVEL), x, y, photon=1.0)
    near = [
        s[round(b) - RADIUS :, round(a) - RADIUS :][: 2 * RADIUS + 1, : 2 * RADIUS + 1]
        for s, a, b in zip(shares, x.tolist(), y.tolist(), strict=True)
    ]
    inside = torch.stack([s.sum() for s in near])
    # lambda / D is 1.2 pixels of 0.1 arcsec at 2 micron
    diameter = 2e-6 / (math.radians(0.12 / 3600))
    optics = Optics.round(diameter, 0.1, (2.0, 0.01), hole=0.35, spread=0.0)
    off = {}
    for name, start in (("mirror", optics), ("round", None)):
        psf = measure_psf(field, RADIUS, order=0, start=start)
        stars = psf.stars
        ratio = stars.flux / (flux * inside)[stars.source] - 1
        off[name] = float(ratio.abs().median())
    assert off["mirror"] < 0.005 < 0.01 < off["round"]
