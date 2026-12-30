"""torchsky.experimental.forward: sky, instrument and noise, each known or learned."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from torchsky import field
from torchsky.experimental import record as rec
from torchsky.experimental.forward import (
    BrighterFatter,
    Camera,
    Gaussian,
    Residual,
    Static,
    TableBlur,
    Throughput,
    misfit,
)
from torchsky.experimental.record import Exposure, Response, Sky, predict
from torchsky.experimental.render import PSFModes
from torchsky.map import Target
from torchsky.map.operators.nested_kernel import _fft_convolve_same
from torchsky.map.operators.noise import poisson_gaussian_nll
from torchsky.wcs import WCS

RA, DEC, SIZE = 150.0, 2.0, 32
DOUBLE = torch.float64


def header(pitch, size, turn=0.0):
    c, s = (pitch / 3600 * f(math.radians(turn)) for f in (math.cos, math.sin))
    return {
        "NAXIS": 2, "NAXIS1": size, "NAXIS2": size,
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
        "CRPIX1": (size + 1) / 2, "CRPIX2": (size + 1) / 2,
        "CRVAL1": RA, "CRVAL2": DEC,
        "CD1_1": -c, "CD1_2": s, "CD2_1": s, "CD2_2": c,
    }  # fmt: skip


def blobs(ra, dec, wavelength, width=0.0):
    """Round sources of 0.12 arcsec, redder to the east, wider by ``width`` in quadrature."""
    x, y = (ra - RA) * 3600 * math.cos(math.radians(DEC)), (dec - DEC) * 3600
    total = torch.zeros_like(x)
    for a, b, slope in ((-0.4, 0.3, -1.0), (0.5, 0.1, 1.0), (0.0, -0.5, 0.0)):
        square = 0.12**2 + width**2
        away = (x - a) ** 2 + (y - b) ** 2
        peak = 40 * 0.12**2 / square * wavelength**slope
        total = total + peak * torch.exp(-away / 2 / square)
    return total


def exposure(psf, turn=0.0, **more):
    empty = torch.zeros(SIZE, SIZE, dtype=DOUBLE)
    wcs = header(0.06, SIZE, turn)
    return Exposure(empty, empty + 0.04, wcs, Response(psf), "red", **more)


@pytest.mark.parametrize("oversample", [3, 4])
def test_a_known_linear_camera_agrees_with_the_record(oversample):
    psf = PSFModes.gaussian(1.0, oversample=oversample, half_width=6)
    e, target = exposure(psf, turn=20.0), Target(header(0.03, 160))
    y, x = torch.meshgrid(*[torch.arange(160, dtype=DOUBLE)] * 2, indexing="ij")
    one = torch.ones(1, dtype=DOUBLE)
    fine = blobs(*WCS(target.header).pixel_to_world(x, y), one[0])
    kernel = rec._kernel(
        e, target
    )  # the blur and the pixel, on the cells of the target
    grid = Sky(target, ("red",), _fft_convolve_same(fine, kernel[0])[None, None])
    seen = predict(grid, e)
    camera = Camera(one, one, blur=TableBlur(psf, shape=(SIZE, SIZE)))
    got = camera(Static(blobs), e)
    assert float(seen.max()) > 20
    assert torch.allclose(got, seen, atol=5e-4 * float(seen.max()))


def test_every_part_can_be_released_and_lowers_the_misfit_of_a_kept_out_exposure():
    wavelength = torch.tensor([0.8, 1.0, 1.25], dtype=DOUBLE)
    psf = PSFModes.gaussian(0.9, oversample=2, half_width=3)
    sky = Static(blobs)

    def camera(pushes):
        detector = BrighterFatter(pushes, pushes, electrons_per_unit=500.0)
        blur = TableBlur(psf, shape=(SIZE, SIZE))
        return Camera(wavelength, torch.ones(3), blur=blur, detector=detector).double()

    truth = camera(1e-5)
    middle = psf.modes.shape[-1] // 2
    with torch.no_grad():  # it widens toward one side and toward the red
        for way in (1, 3):
            truth.blur.change[way, middle, middle] = -0.03
            truth.blur.change[
                way, middle - 3 : middle + 4, middle - 3 : middle + 4
            ] += 6e-4
    r = torch.Generator().manual_seed(0)
    data = []
    for i in range(5):
        e = exposure(psf, turn=37.0 * i, photon=2e-4)
        e = replace(e, variance=e.variance / 100)
        value = truth(sky, e).detach()
        spread = (1.3**2 * e.variance + 2e-4 * value).sqrt()
        noise = torch.randn(value.shape, generator=r, dtype=DOUBLE)
        data.append(replace(e, data=value + spread * noise))
    seen, kept = data[:4], data[4:]

    model, noise = camera(1e-6), Gaussian()
    assert not any(p.requires_grad for m in (model, noise) for p in m.parameters())
    scores = [float(misfit(sky, model, noise, kept))]
    for part, rate in (
        (model.detector.log_coupling, 0.2), (model.blur.change, 1e-4), (noise.log_scale, 0.05)
    ):  # fmt: skip
        part.requires_grad_(True)
        optimizer = torch.optim.Adam([part], lr=rate)
        for _ in range(40):
            optimizer.zero_grad()
            misfit(sky, model, noise, seen).backward()
            optimizer.step()
        part.requires_grad_(False)
        scores.append(float(misfit(sky, model, noise, kept)))
    assert scores == sorted(scores, reverse=True), scores
    assert float(noise.log_scale.exp()) == pytest.approx(1.3, abs=0.06)


def test_a_learned_sky_through_an_unknown_detector_with_a_noise_that_counts():
    domain = field.Domain(RA, DEC, SIZE * 0.06 / 3600, 1.0, 0.5)
    sky = Static(field.model("sky_lambda_feature_field", domain))
    wavelength = torch.tensor([0.9, 1.1])
    through = Throughput((SIZE, SIZE))
    camera = Camera(
        wavelength,
        torch.ones(2),
        throughput=through,
        detector=torch.nn.ModuleList([Residual(1.0)]),
        oversample=2,
    )
    camera.requires_grad_(True)
    e = exposure(PSFModes.gaussian(1.0), time_mjd=60000.0)
    e = replace(e, data=torch.full((SIZE, SIZE), 2.0), variance=torch.ones(SIZE, SIZE))

    def counts(data, expected, exposure):
        return poisson_gaussian_nll(
            data, expected.clamp(min=0), exposure.variance, reduction="none"
        )

    misfit(sky, camera, counts, [e]).backward()
    reached = [through.log_change, camera.detector[0].operator.gate, *sky.parameters()]
    assert all(p.grad is not None and bool(p.grad.any()) for p in reached[:2])
    assert any(p.grad is not None and bool(p.grad.any()) for p in reached[2:])


def test_the_record_and_masked_values_go_through_the_same_misfit():
    psf = PSFModes.gaussian(1.0)
    target = Target(header(0.03, 80))
    flat = Sky(target, ("red",), torch.full((1, 1, 80, 80), 3.0, dtype=DOUBLE))
    e = exposure(psf)
    data = e.data + 3.0
    data[3, 4] = math.nan
    got = misfit(flat, {"red": predict}, Gaussian(), [replace(e, data=data)])
    assert float(got) == pytest.approx(0.5 * math.log(2 * math.pi * 0.04), abs=2e-3)
    # a law for the whole exposure at once gives one number
    whole = misfit(
        flat,
        predict,
        lambda *a: Gaussian()(*a)[a[2].keep].sum(),
        [replace(e, data=data)],
    )
    assert float(whole) == pytest.approx(float(got))
    with pytest.raises(ValueError, match="can be compared"):
        misfit(flat, predict, Gaussian(), [])


def test_a_filter_that_changes_over_the_field_and_a_ghost_from_outside():
    """The red half of the light fades to one side, and a star that the exposure does not
    see throws light on it."""
    wavelength = torch.tensor([0.8, 1.25], dtype=DOUBLE)
    through = Throughput((SIZE, SIZE), degree=1, colours=1)
    through.log_change.data[1, 2] = 0.3  # the colour term along x

    def star(ra, dec, wavelength, time=None):
        away = ((ra - RA) * 3600 - 9.0) ** 2 + ((dec - DEC) * 3600) ** 2
        return 1.0 + 1e4 * torch.exp(-away / 0.02)

    def ghost(
        sky, e
    ):  # the mirror image about a point beside the exposure, a thousandth
        y, x = torch.meshgrid(*[torch.arange(SIZE, dtype=DOUBLE)] * 2, indexing="ij")
        ra, dec = WCS(e.wcs).pixel_to_world(2 * -60.0 - x, y)
        return 1e-3 * sky(ra, dec, wavelength.mean(), e.time_mjd)

    e = exposure(PSFModes.gaussian(1.0))
    plain = Camera(wavelength, torch.ones(2), throughput=through)(star, e)
    x = torch.linspace(-1, 1, SIZE, dtype=DOUBLE)
    want = torch.cosh(0.3 * math.log(1.25) * x)  # 0.8 is 1 / 1.25
    assert torch.allclose(plain, want.expand(SIZE, SIZE), atol=2e-4)
    both = Camera(wavelength, torch.ones(2), throughput=through, stray=ghost)(star, e)
    assert 5 < float((both - plain).max()) < 11


def test_light_that_the_air_shifts_by_colour_and_an_airglow_behind_the_filter():
    wavelength = torch.tensor([0.8, 1.25], dtype=DOUBLE)

    def air(x, y, wavelength, e):  # pixels up the detector
        return torch.zeros_like(x), 2.0 + 0 * y if wavelength > 1 else -1.0 + 0 * y

    def glow(ra, dec, wavelength, time):
        return torch.full_like(ra, 5.0 if wavelength > 1 else 0.0)

    def fringes(x, y, wavelength, e):
        return 1 + 0.1 * torch.cos(x) * (wavelength > 1)

    e = exposure(PSFModes.gaussian(1.0))
    sky, half = Static(blobs), torch.ones(2, dtype=DOUBLE)
    alone = [Camera(w[None], half[:1])(sky, e) for w in wavelength]
    got = Camera(wavelength, half, geometry=air)(sky, e)
    want = (
        alone[0][1:-4] + alone[1][4:-1]
    ) / 2  # rows 2 to 28 look at 1 to 27 and 4 to 30
    assert torch.allclose(got[2:-3], want, atol=1e-6)
    dark = Static(lambda ra, dec, wavelength: torch.zeros_like(ra))
    seen = Camera(wavelength, half, foreground=glow, throughput=fringes, oversample=1)
    x = torch.arange(SIZE, dtype=DOUBLE)
    assert torch.allclose(seen(dark, e)[7], 2.5 * (1 + 0.1 * torch.cos(x)))
