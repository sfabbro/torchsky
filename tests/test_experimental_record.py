"""torchsky.experimental.record: a few maps that say the same as the exposures.

The exposures are synthetic but awkward: rotated against the grid, undersampled,
masked, with unequal noise, and with a blur that changes over the detector.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from torchsky.experimental import _sums
from torchsky.experimental import record as rec
from torchsky.experimental.galaxies import fit_galaxies
from torchsky.experimental.matched import MatchedExposure
from torchsky.experimental.record import (
    Around,
    Exposure,
    Positive,
    Record,
    Response,
    Sky,
    gather,
    infer,
    predict,
    whiten,
)
from torchsky.experimental.render import PSFModes
from torchsky.experimental.shapes import Shapes
from torchsky.map import (
    Observation,
    OutlierConfig,
    Target,
    aperture_uncertainty,
    blot,
    coadd,
    coadd_healpix,
    detect_outliers,
    match_sky,
    plan,
    resample,
)
from torchsky.scene._profiles import sersic_b
from torchsky.spectral_measure import GaussianBeam
from torchsky.wcs import WCS

N, RA, DEC, PITCH, BAND = 320, 110.8, -73.45, 0.03, "F277W"
calibrate = partial(rec.calibrate, pointing_error=0.3)


def header(ra, dec, pitch, shape, angle=0.0, flip=1.0) -> dict:
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    p = pitch / 3600
    return {
        "NAXIS": 2,
        "NAXIS1": shape[1],
        "NAXIS2": shape[0],
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": ra,
        "CRVAL2": dec,
        "CRPIX1": (shape[1] + 1) / 2,
        "CRPIX2": (shape[0] + 1) / 2,
        "CD1_1": c * p,
        "CD1_2": -s * p * flip,
        "CD2_1": s * p,
        "CD2_2": c * p * flip,
    }


GRID = Target(header(RA, DEC, PITCH, (N, N)))


def gauss(fx: float, fy: float, angle: float = 0.0, k: int = 17) -> torch.Tensor:
    o = torch.arange(-k, k + 1).double()
    y, x = torch.meshgrid(o, o, indexing="ij")
    u = x * math.cos(angle) + y * math.sin(angle)
    v = -x * math.sin(angle) + y * math.cos(angle)
    g = torch.exp(-4 * math.log(2) * ((u / fx) ** 2 + (v / fy) ** 2))
    return (g / g.sum()).float()


class Opaque:
    """A pointing that only goes from the detector to the sky."""

    def __init__(self, cards: dict) -> None:
        self.cards = cards

    def pixel_to_world(self, u, v):
        return WCS(self.cards).pixel_to_world(u, v)


ROUND = gauss(4.5, 4.5)[None]
WIDE = gauss(6.5, 5.5, 0.4)[None]
VARYING = torch.stack(
    [ROUND[0], gauss(6, 4.5, 0.4) - ROUND[0], gauss(5, 7, -0.3) - ROUND[0]]
)


def sources(n: int = 60, seed: int = 0, low: float = 1.5, dex: float = 2.0):
    r = torch.Generator().manual_seed(seed)
    x, y = (torch.rand(n, generator=r) * (N - 120) + 60 for _ in range(2))
    return x, y, 10 ** (torch.rand(n, generator=r) * dex + low)


def blurred(kernel, x, y, flux, target=GRID, band=BAND) -> Sky:
    """Point sources of the given fluxes (per cell) through the kernels, at any position."""
    h, w = target.shape
    out, half = kernel.new_zeros(len(kernel), h, w), kernel.shape[-1] // 2
    knots = rec._knots(kernel)
    gy, gx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    for a, b, c in zip(x, y, flux, strict=True):
        cut = tuple(slice(max(0, int(v) - half - 2), int(v) + half + 4) for v in (b, a))
        at = gx[cut] - a + half, gy[cut] - b + half
        out[(slice(None), *cut)] += c * rec._sample(knots, *at)
    return Sky(target, (band,), out[None], kernel=kernel[None])


def observe(
    sky, kernel, n=5, noise=0.05, seed=1, size=150, band=BAND, step=1.0, turn=17.0
):
    """Dithered exposures; with three modes the blur changes over each of them."""
    r, out = torch.Generator().manual_seed(seed), []
    for i in range(n):
        ra, dec = RA + 2e-5 * step * i, DEC + 1e-5 * step * i
        wcs = header(ra, dec, 0.063, (size, size), turn * i)
        a = torch.rand(2, generator=r) * 0.6 - 0.3

        def weights(u, v, a=a):
            slope = (a[0] + 0.3 * (u - 75) / 75, a[1] * (v - 75) / 75)
            return torch.stack([torch.ones_like(u), *slope], -1)

        variance = noise**2 * (1 + torch.rand(size, size, generator=r))
        mask = torch.rand(size, size, generator=r) > 0.03
        response = Response(kernel, weights if len(kernel) == 3 else None)
        empty = torch.zeros(size, size)
        e = Exposure(empty, variance, wcs, response, band, mask, 60000.0 + i)
        value = predict(sky, e)
        value = value + variance.sqrt() * torch.randn(size, size, generator=r)
        out.append(replace(e, data=value))
    return out


def pixel_chi2(exposures, sky) -> float:
    total = 0.0
    for e in exposures:
        model = predict(sky, e)
        keep = e.keep & torch.isfinite(model)
        pulls = (e.data - model)[keep].double() ** 2 / e.variance[keep].double()
        total += float(pulls.sum())
    return total


# ------------------------------------------------------------------ the record itself
def test_adding_is_the_transpose_of_reading():
    r = torch.Generator().manual_seed(0)
    x, y = (torch.rand(500, generator=r).double() * 50 + 5 for _ in range(2))
    v, image = torch.randn(500, generator=r), torch.randn(1, 64, 64, generator=r)
    for weights in (rec._cubic, rec._spline):
        taps, out = rec._taps(x, y, 64, weights, image), torch.zeros(64 * 64)
        rec._add([out], [v], taps)
        left, right = (
            (out * image.view(-1)).sum(),
            (v * rec._read(image, taps)[0]).sum(),
        )
        assert float(left) == pytest.approx(float(right), abs=1e-3)


@pytest.mark.parametrize("lost", [False, True], ids=["whole", "with lost pixels"])
def test_a_record_gives_the_chi2_of_the_pixels(lost, kernel=VARYING):
    """Gathered about a sky, the pixels beside lost ones share their values linearly, which
    is steadier and a little less exact."""
    x, y, f = sources()
    truth = blurred(kernel, x, y, f)
    exposures = observe(truth, kernel)
    if not lost:
        exposures = [replace(e, mask=None) for e in exposures]
    near = replace(truth, mean=0.98 * truth.mean)
    record = gather(exposures, GRID, sky=near)
    r = torch.Generator().manual_seed(5)
    jitter = [torch.randn(60, generator=r) for _ in range(2)]
    trials = [
        blurred(kernel, x, y, f * 1.02),
        blurred(kernel, x + 0.03, y, f),
        blurred(kernel, x + jitter[0] * 0.05, y, f * (1 + 0.02 * jitter[1])),
    ]
    double = replace(record, data=record.data.double(), weight=record.weight.double())
    base = pixel_chi2(exposures, truth)
    start = double.chi2(replace(truth, mean=truth.mean.double()))
    for trial in trials:
        found = double.chi2(replace(trial, mean=trial.mean.double())) - start
        wanted = pixel_chi2(exposures, trial) - base
        assert float(found) == pytest.approx(wanted, rel=0.015 if lost else 0.005)


def test_records_add_and_subtract():
    x, y, f = sources()
    e = observe(blurred(ROUND, x, y, f), ROUND)
    whole, first, rest = gather(e, GRID), gather(e[:2], GRID), gather(e[2:], GRID)
    size = 1e-4 * float(whole.data.abs().max())
    assert torch.allclose(whole.data, (first + rest).data, atol=size)
    size = 1e-4 * float(whole.weight.max())
    assert torch.allclose((whole - rest).weight, first.weight, atol=size)
    assert whole.count == (5,) and (whole - rest).count == (2,)


def test_records_of_different_bands_and_kernel_sizes_join():
    x, y, f = sources(10)
    wide = gauss(7.0, 7.0, k=21)[None]
    e = observe(blurred(ROUND, x, y, f), ROUND, n=2)
    other = blurred(wide, x, y, f, band="F444W")
    e += observe(other, wide, n=2, band="F444W")
    whole = gather(e, GRID)
    assert whole.bands == (BAND, "F444W") and whole.kernel.shape == (2, 1, 43, 43)
    parts = gather(e[:2], GRID) + gather(e[2:], GRID)
    assert torch.equal(parts.data, whole.data) and torch.equal(
        parts.weight, whole.weight
    )
    found = infer(whole, Positive(5))
    assert found["F444W"].shape == (1, N, N)
    assert torch.isfinite(predict(other, e[2])).any()
    with pytest.raises(ValueError, match="nothing to subtract"):
        gather(e[:2], GRID) - whole


def test_a_blurry_band_has_wider_cells_and_answers_the_same():
    """A blur 36 cells wide needs none of the fine cells: one of four times the width still
    leaves nine across it. All reads mean the same there, at any place of the target."""
    x, y, f = sources(25, seed=3, low=2.0)
    beam = GaussianBeam(*torch.tensor([1.2 / 3600, 1.0 / 3600, 20.0]).double())
    empty = Exposure(
        torch.zeros(40, 40), torch.full((40, 40), 0.09), None, Response(beam), "blurry"
    )
    r, exposures = (
        torch.Generator().manual_seed(5),
        observe(blurred(ROUND, x, y, f), ROUND),
    )
    for i in range(6):
        cards = header(RA + 3e-5 * i, DEC + 2e-5 * i, 0.31, (40, 40), 25.0 * i)
        e = replace(empty, wcs=cards)
        if i == 0:
            light = blurred(rec._kernel(e, GRID), x, y, 5 * f, band="blurry")
        noise = 0.3 * torch.randn(40, 40, generator=r)
        exposures.append(replace(e, data=predict(light, e) + noise))
    own, one = gather(exposures, GRID), gather(exposures, GRID, wider=False)
    assert own.bands == one.bands == (BAND, "blurry") and one.wider is None
    assert own.own == (BAND,) and own.wider.target.shape == (N // 4, N // 4)
    ra, dec = GRID.wcs.pixel_to_world(x, y)
    found, same = (m.measure("blurry", ra, dec) for m in (own, one))
    assert ((found.flux - same.flux).abs() / same.error).max() < 0.25
    torch.testing.assert_close(found.error, same.error, rtol=0.01, atol=0)
    sky, fine = infer(own, Positive()), infer(one, Positive())
    miss, other = (
        (m.image("blurry")[0] - light["blurry"][0])[60:-60, 60:-60].square().mean()
        for m in (sky, fine)
    )
    assert miss < 1.1 * other
    assert abs(own.chi2(sky) / one.chi2(fine) - 1) < 1e-5
    assert len(own.residual(sky).detect("blurry", 5.0)["ra_deg"]) == 0
    # A second gathering, a sum and a difference keep the cells of each band.
    again = gather(exposures, GRID, sky=sky)
    assert again.wider.target == own.wider.target and again.wider.about is not None
    assert ((own + own) - own).wider.count == (6,)
    assert len(own.change(own, sky).detect("blurry", 5.0)["ra_deg"]) == 0
    with pytest.raises(ValueError, match="wider cells in one of the two"):
        own + one
    # The exposures are judged by what the sky says on these cells.
    fixed, table = calibrate(exposures, sky)
    assert (table["gain"][-6:] - 1).abs().max() < 4 * table["gain_error"][-6:].max()
    assert predict(sky, fixed[-1]).shape == (40, 40)
    # What has only blurry bands still lies on the asked target.
    only = gather(exposures[-6:], GRID)
    assert only.own == () and only.target == GRID and only.bands == ("blurry",)
    assert infer(only, Positive()).image("blurry")[0].shape == GRID.shape


def test_wider_cells_follow_the_distortion_of_a_target():
    cards = dict(GRID.header) | {"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP"}
    cards |= {"A_ORDER": 3, "A_2_0": 3e-5, "A_1_1": -2e-5, "B_ORDER": 3, "B_0_3": 4e-8}
    target = Target(cards)
    x, y = N * torch.rand(2, 99, dtype=torch.float64)
    there = rec._doubled(target, 4).wcs.world_to_pixel(*target.wcs.pixel_to_world(x, y))
    for found, v in zip(there, (x, y), strict=True):
        torch.testing.assert_close(found, (v + 0.5) / 4 - 0.5, atol=1e-6, rtol=0)


def test_exposures_are_read_one_at_a_time():
    x, y, f = sources(10)
    exposures, alive = observe(blurred(ROUND, x, y, f), ROUND, n=3), []

    def stream():
        for e in exposures:
            alive.append(len(alive))
            yield e

    assert torch.equal(gather(stream(), GRID).data, gather(exposures, GRID).data)
    assert len(alive) == 3


def test_only_the_part_on_the_target_is_read(monkeypatch):
    x, y, f = sources(20)
    small = Target(header(RA, DEC, PITCH, (80, 80)))
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=4, size=400)
    part = gather(e, small)
    monkeypatch.setattr(rec, "_LATTICE", 10_000)
    assert torch.equal(gather(e, small).data, part.data)
    monkeypatch.undo()
    seen = [rec._window(WCS(i.wcs), small.wcs, (400, 400), (80, 80), "cpu") for i in e]
    assert all((r.stop - r.start) * (c.stop - c.start) < 0.5 * 160_000 for r, c in seen)
    away = replace(e[0], wcs=header(RA + 5.0, DEC, 0.063, (400, 400)))
    assert gather([e[0], away], small).count == (1,)


def test_exposures_and_skies_of_different_precision_go_together():
    truth = blurred(ROUND, *sources(20))
    single = observe(truth, ROUND, n=3)
    double = [
        replace(e, data=e.data.double(), variance=e.variance.double()) for e in single
    ]
    for one, other in ((single, double), (double, single)):
        record = gather([one[0], *other[1:]], GRID)
        assert record.data.dtype == one[0].data.dtype
        assert torch.allclose(record.data.float(), gather(single, GRID).data, atol=0.05)
    assert float(record.data.max()) > 1e3
    fine = replace(truth, mean=truth.mean.double())
    both = (truth, double[0]), (fine, single[0]), (fine, double[0])
    wanted = predict(truth, single[0])
    for sky, e in both:
        seen = predict(sky, e)
        assert seen.dtype == torch.float64
        assert torch.allclose(seen.float(), wanted, atol=1e-3, equal_nan=True)
    left, shares = whiten(single, fine)
    assert left[0].data.dtype == torch.float32
    assert torch.allclose(shares, whiten(single, truth)[1], atol=1e-4)


def test_an_empty_mask_adds_a_blur_and_nothing_else():
    x, y, f = sources(5)
    first, second = gauss(5.5, 4.0)[None], gauss(4.0, 5.5)[None]
    old = observe(blurred(first, x, y, f), first, n=2)
    new = observe(blurred(second, x, y, f), second, n=1)[0]
    blank = replace(new, mask=torch.zeros_like(new.data, dtype=torch.bool))
    plain, record = gather(old, GRID), gather([*old, blank], GRID)
    assert record.count == plain.count == (2,)
    assert torch.equal(record.data[:, 0], plain.data[:, 0])
    with pytest.raises(ValueError, match="empty mask"):
        predict(infer(plain, Positive(40)), new)
    seen = predict(infer(record, Positive(40)), new)
    seen = torch.isfinite(seen) & ((seen - new.data).abs() < 5 * new.variance.sqrt())
    assert float(seen.sum()) > 0.99 * float(torch.isfinite(new.data).sum())


def test_wrong_input_is_refused():
    x, y, f = sources(5)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=2)
    other = replace(e[1], response=Response(gauss(5.0, 5.0)[None]))
    with pytest.raises(ValueError, match="another blur"):
        predict(truth, other)
    with pytest.raises(ValueError, match="another blur"):
        gather([e[0], other], GRID, sky=truth)
    with pytest.raises(ValueError, match="another target"):
        gather(e, Target(header(RA, DEC, PITCH, (99, 99))), sky=truth)
    with pytest.raises(KeyError, match="F444W"):
        predict(truth, replace(e[0], band="F444W"))
    with pytest.raises(ValueError, match="at least one exposure"):
        gather([], GRID)
    with pytest.raises(ValueError, match="needs weights"):
        Response(VARYING)
    dirty = gauss(4.5, 4.5) - gauss(9.0, 9.0)
    with pytest.raises(ValueError, match="sums to nothing"):
        Response(PSFModes(dirty[None], oversample=4))
    with pytest.raises(ValueError, match="finite everywhere"):
        replace(truth, mean=truth.mean / 0)
    with pytest.raises(ValueError, match="must not be negative"):
        replace(truth, variance=-1 - truth.mean[:, 0].abs())
    with pytest.raises(ValueError, match="kernel must have shape"):
        replace(truth, kernel=truth.kernel.expand(1, 2, -1, -1))
    with pytest.raises(TypeError, match="True for the values to use"):
        replace(e[0], mask=torch.zeros(150, 150))
    with pytest.raises(ValueError, match="use another unit"):
        gather(in_unit(e, 1e-12), GRID)
    away = replace(e[0], wcs=header(RA + 180.0, -DEC, 0.063, (150, 150)))
    with pytest.raises(ValueError, match="not on the projection of the target"):
        gather([away], GRID)


def test_a_radio_image_is_read_as_its_header_says():
    """Points in Jy per beam, in a turned image with axes of frequency and Stokes. The beam
    leans 60 degrees from north to east."""
    sky = header(RA, DEC, 0.9, (150, 150), 25.0, -1.0)
    beam = {"BMAJ": 5.0 / 3600, "BMIN": 3.2 / 3600, "BPA": 60.0}
    more = {"NAXIS": 4, "NAXIS3": 1, "NAXIS4": 1, "CTYPE3": "FREQ", "CTYPE4": "STOKES"}
    more |= {"CRVAL3": 3e9, "CRVAL4": 1.0, "CD3_3": 2e9, "CD4_4": 1.0}
    grid = Target(header(RA, DEC, 0.8, (180, 180)))
    x, y = torch.tensor([[50.0, 90.3, 130.6], [60.2, 120.4, 70.9]]).double()
    flux = torch.tensor([1.0, 0.5, 2.0]).double()
    ra, dec = grid.wcs.pixel_to_world(x, y)
    v, u = torch.meshgrid(*[torch.arange(150).double()] * 2, indexing="ij")
    lon, lat = (p[..., None] for p in WCS(sky).pixel_to_world(u, v))
    east, north = (lon - ra) * torch.cos(dec.deg2rad()), lat - dec
    s, c = math.sin(math.radians(beam["BPA"])), math.cos(math.radians(beam["BPA"]))
    along, across = (east * s + north * c) / beam["BMAJ"], (east * c - north * s)
    image = 2.0 ** (-4 * (along**2 + (across / beam["BMIN"]) ** 2)) @ flux

    restored = GaussianBeam.from_header(beam)
    image = image.float() / float(restored.solid_angle())  # Jy per steradian
    noise = torch.full_like(image, float(image.max()) ** 2 / 1e6)
    e = Exposure(image, noise, sky | beam | more, Response(restored), "3 GHz")
    steradian = math.radians(1 / 3600) ** 2  # one arcsec^2
    found = gather([e], grid).measure("3 GHz", ra, dec).flux
    assert torch.allclose(found * steradian, flux, rtol=1e-3)
    found = MatchedExposure.from_exposure(e).at_sky(ra, dec).flux * 0.9**2
    assert torch.allclose(found.double() * steradian, flux, rtol=1e-3)
    plain = coadd([replace(e, wcs=sky)], grid).data
    assert torch.equal(coadd([e], grid).data, plain)


def in_unit(exposures, unit: float) -> list[Exposure]:
    """The same exposures in a unit that is ``1 / unit`` times as large."""
    return [
        replace(
            e,
            data=e.data * unit,
            variance=e.variance * unit**2,
            photon=e.photon * unit,
        )
        for e in exposures
    ]


@pytest.mark.parametrize("unit", [1e-8, 1e12])
def test_the_unit_of_the_data_does_not_matter(unit, monkeypatch):
    # one more step of the solver, for the rounding in another unit, must not show
    monkeypatch.setattr(rec, "_SETTLED", 1e-4)
    small = Target(header(RA, DEC, PITCH, (150, 150)))
    x, y, f = (v[:6] for v in sources())
    truth = blurred(VARYING, x / 3 + 20, y / 3 + 20, f, small)
    exposures = [replace(e, photon=0.01) for e in observe(truth, VARYING, n=2, size=80)]

    def answers(unit):
        record = gather(in_unit(exposures, unit), small)
        guess = infer(record, Positive(20))
        near = replace(
            guess, variance=torch.full_like(guess.mean[:, 0], 1.0) * unit * unit
        )
        sky, found = infer(record, Around(near)), record.detect(BAND, 5.0)
        flux = record.measure(BAND, found["ra_deg"], found["dec_deg"]).flux
        found = (found["snr"] * unit, found["flux"], flux)
        return [guess.mean, sky.mean, sky.variance.sqrt(), *found]

    for a, b in zip(answers(unit), answers(1.0), strict=True):
        assert torch.allclose(a / unit, b, rtol=1e-4, atol=1e-4 * float(b.abs().max()))


def test_gradients_reach_the_sky_the_data_and_the_pointing():
    x, y, f = sources(6, low=1.0, dex=0.5)
    kernel = ROUND.double()
    truth = blurred(kernel, x, y, f)
    e = observe(truth, ROUND, n=1)[0]
    e = replace(
        e,
        data=torch.nan_to_num(e.data).double(),
        variance=e.variance.double(),
        response=Response(kernel),
    )
    mean = truth.mean.clone().requires_grad_()
    record = gather([e], GRID)
    (slope,) = torch.autograd.grad(record.chi2(replace(truth, mean=mean)), mean)
    step = torch.randn(truth.mean.shape, dtype=torch.float64)
    sides = [record.chi2(replace(truth, mean=truth.mean + s * step)) for s in (1, -1)]
    assert float((slope * step).sum()) == pytest.approx(
        float(sides[0] - sides[1]) / 2, rel=1e-6
    )

    data = e.data.clone().requires_grad_()
    total = (gather([replace(e, data=data)], GRID).data * step).sum()
    (slope,) = torch.autograd.grad(total, data)
    size = float((slope * e.data).sum())
    assert size == pytest.approx(float(total.detach()), rel=1e-9)

    class Shifted:
        def __init__(self, shift):
            self.wcs, self.shift = WCS(e.wcs), shift

        def pixel_to_world(self, u, v):
            return self.wcs.pixel_to_world(u + self.shift, v)

    def total_of(shift):
        model = predict(truth, replace(e, wcs=Shifted(shift)))
        return (model[40:110, 40:110] ** 2).sum()

    shift = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    (slope,) = torch.autograd.grad(total_of(shift), shift)
    ends = [
        float(total_of(torch.tensor(0.1 + s, dtype=torch.float64)))
        for s in (1e-3, -1e-3)
    ]
    assert float(slope) == pytest.approx((ends[0] - ends[1]) / 2e-3, rel=1e-3)


def test_cells_with_very_unequal_parts_keep_their_weight():
    """The squares of the small parts vanish in float32, and ``eigh`` fails in some cells."""
    r = torch.Generator().manual_seed(0)
    part = 10.0 ** (-5 * torch.arange(7.0)) * (1 + torch.rand(20, 20, 7, generator=r))
    weight = torch.einsum("yxq,yxp->qpyx", part, part)[None]
    fixed = rec._positive(weight)
    assert fixed.dtype == weight.dtype
    assert torch.allclose(fixed, weight, rtol=0, atol=1e-6)


def test_only_weights_with_a_negative_part_are_repaired():
    """Empty cells, cells of fewer exposures than kernels, and negative ones, side by side,
    in a small unit."""
    unit = 1e-15
    r = torch.Generator().manual_seed(4)
    parts = torch.randn(5, 40, 3, 2, generator=r)  # two exposures and three kernels
    signs = torch.tensor([[1, 1], [1, -0.3], [-1, -1], [-1, 1e-6], [0, 0]])
    cells = (parts * signs[:, None, None]) @ parts.mT * unit
    weight = cells.permute(2, 3, 0, 1)[None]
    values, vectors = torch.linalg.eigh(cells.double())
    want = (vectors * values.clamp(min=0)[..., None, :]) @ vectors.mT
    fixed = rec._positive(weight)
    found = fixed[0].permute(2, 3, 0, 1).double()
    assert (
        float((found - want).abs().max()) < 1e-6 * unit * float(parts.abs().max()) ** 2
    )
    assert torch.equal(fixed[..., 0, :], weight[..., 0, :])  # nothing to repair
    assert torch.equal(fixed[..., 4, :], weight[..., 4, :])


def test_the_gradient_of_a_repaired_weight_is_exact_for_equal_eigenvalues():
    r = torch.Generator().manual_seed(0)
    turn, _ = torch.linalg.qr(torch.randn(2, 3, 4, 4, dtype=torch.float64, generator=r))
    size = torch.tensor([2.0, 2.0, -1.0, -1.0], dtype=torch.float64)
    cells = (turn * size) @ turn.mT

    def repaired(m):
        return rec._positive(((m + m.mT) / 2).permute(2, 3, 0, 1)[None])

    assert torch.autograd.gradcheck(repaired, cells.requires_grad_())


def test_gradients_reach_the_noise_through_a_blur_that_varies(monkeypatch):
    """Cells without data have equal eigenvalues, where autograd of ``eigh`` gives no number."""
    monkeypatch.setattr(rec, "_SETTLED", 1e-7)  # or the differences show where it ends
    x, y, f = sources(12, low=1.0, dex=0.8)
    grid = Target(header(RA, DEC, PITCH, (N // 2, N // 2)))
    truth = blurred(VARYING.double(), x - N / 4, y - N / 4, f, grid)
    exposures = [
        replace(
            e,
            data=torch.nan_to_num(e.data),
            variance=e.variance.double(),
            response=replace(e.response, psf=VARYING.double()),
        )
        for e in observe(truth, VARYING.double(), n=2, size=80)
    ]
    near = replace(
        truth, mean=0.9 * truth.mean, variance=torch.ones_like(truth.mean[:, 0])
    )

    def totals(scale):
        a, b = (
            gather([replace(e, variance=e.variance * scale)], grid) for e in exposures
        )
        cut = (..., slice(30, -30), slice(30, -30))
        yield infer(a + b, Around(near)).mean[:, 0][cut].sum()
        yield (b.change(a, near).data[:, 0][cut] * truth.mean[:, 0][cut]).sum()

    one = torch.ones((), dtype=torch.float64)
    scale = one.clone().requires_grad_()
    slopes = [
        torch.autograd.grad(t, scale, retain_graph=True)[0] for t in totals(scale)
    ]
    with torch.no_grad():
        more, less = (list(totals(one + s)) for s in (0.01, -0.01))
    for slope, up, down in zip(slopes, more, less, strict=True):
        assert float(slope) == pytest.approx(float(up - down) / 0.02, rel=1e-3)


# ------------------------------------------------------------------ the blur
def placed(psf: PSFModes, wcs: dict, target=GRID, **options) -> torch.Tensor:
    """The blur of an exposure of 150 by 150 pixels, on the cells of the target."""
    blank = torch.ones(150, 150, dtype=torch.float64)
    e = Exposure(blank, blank, wcs, Response(psf, **options), BAND)
    return rec._kernel(e, target)


def test_a_psf_table_lands_on_the_grid_with_its_flux_and_turn():
    """An elliptical Gaussian, in a detector turned and flipped against the target."""
    over, reach, sx, sy = 5, 60, 1.6, 0.9  # samples per pixel; widths in pixels
    o = torch.arange(-reach, reach + 1).double() / over
    y, x = torch.meshgrid(o, o, indexing="ij")
    table = torch.exp(-0.5 * ((x / sx) ** 2 + (y / sy) ** 2))
    wcs = header(RA, DEC, 0.063, (150, 150), angle=31.0, flip=-1.0)
    kernel = placed(PSFModes(table[None], over, True), wcs)[0]
    assert float(kernel.sum()) == pytest.approx(1.0, abs=2e-3)
    half = kernel.shape[-1] // 2
    o = torch.arange(-half, half + 1).double()
    gy, gx = torch.meshgrid(o, o, indexing="ij")
    c, s = math.cos(math.radians(31)), math.sin(math.radians(31))
    scale = PITCH / 0.063
    u, v = (c * gx + s * gy) * scale, (s * gx - c * gy) * scale
    want = torch.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    want = want * scale**2 / (2 * math.pi * sx * sy)
    assert torch.allclose(kernel, want, atol=2e-3 * float(want.max()))


def test_an_optical_psf_gets_its_pixel():
    psf = PSFModes.gaussian(0.8, oversample=5, half_width=12)
    kernel = placed(psf, header(RA, DEC, 0.063, (150, 150)), at=(10.0, 20.0))[0]
    half = kernel.shape[-1] // 2
    o = torch.arange(-half, half + 1).double() * PITCH / 0.063
    edge = [torch.special.ndtr((o + s) / 0.8) for s in (0.5, -0.5)]
    line = edge[0] - edge[1]
    want = line[:, None] * line * (PITCH / 0.063) ** 2
    assert torch.allclose(kernel, want, atol=1e-4 * float(want.max()))


def test_read_error_is_the_error_made():
    """A point source at random places within a cell, against the kernel read from the grid."""
    for width in (3.0, 4.5):
        kernel = gauss(width, width, k=14)[None].double()
        blank = torch.zeros(1, 1, 16, 16).double()
        record = Record(GRID, (BAND,), blank, blank[None], kernel[None], (1,))
        k = 4 * math.log(2) / width**2
        o = torch.arange(-14, 15).double()
        r = torch.Generator().manual_seed(1)
        error, size = 0.0, 0.0
        for _ in range(60):
            dx, dy = torch.rand(2, generator=r).double()
            line = [torch.exp(-k * (o + d) ** 2) for d in (dy, dx)]
            want = line[0][:, None] * line[1]
            knots = rec._knots(torch.exp(-k * (o**2 + o[:, None] ** 2))[None])
            gy, gx = torch.meshgrid(o + 14, o + 14, indexing="ij")
            part = (slice(4, 24), slice(4, 24))
            got = rec._sample(knots, gx[part] + dx, gy[part] + dy)[0]
            error += float(((got - want[part]) ** 2).sum())
            size += float((want[part] ** 2).sum())
        assert record.read_error(BAND) == pytest.approx(
            math.sqrt(error / size), rel=0.1
        )


def test_kernels_are_written_on_the_fewest_others():
    old = VARYING.double()
    same, share = rec._span(old, old)
    assert same is old and torch.equal(share, torch.eye(3).double())
    # a blur inside the span, and one that is too close to tell apart
    mixed = (old[0] + 0.3 * old[1] - 0.2 * old[2])[None]
    near = old[:1] + 5e-4 * float(old[0].norm() / old[2].norm()) * old[2:]
    for own, basis in ((mixed, old), (near, old[:1])):
        kept, share = rec._span(basis, own)
        assert kept is basis
        back = torch.einsum("pq,qyx->pyx", share, kept)
        assert float((back - own).norm() / old[0].norm()) < 1e-3
    # one that needs a new kernel, on a wider grid
    own = gauss(6.0, 4.0, 1.0, k=21)[None].double()
    kept, share = rec._span(old, own)
    assert len(kept) == 4 and kept.shape[-1] == 43 and float(share[0, 0]) == 1.0
    back = torch.einsum("pq,qyx->pyx", share, kept)
    assert torch.allclose(back, own, atol=1e-12)
    with pytest.raises(ValueError, match="repeat a kernel"):
        rec._span(old[:1].expand(3, -1, -1), own.expand(3, -1, -1))


def rolled(n: int = 6):
    """A telescope that rolls: exposures of one field with an elongated blur in each."""
    x, y, f = sources(25, low=0.5, dex=1.5)
    exposures, skies = [], []
    for i, e in enumerate(observe(blurred(ROUND, x, y, f), ROUND, n=n)):
        kernel = gauss(6.0, 4.0, 0.25 * i)[None]
        e = replace(e, response=Response(kernel))
        skies.append(blurred(kernel, x, y, f))
        noise = torch.randn(150, 150, generator=torch.Generator().manual_seed(i))
        value = predict(skies[-1], e) + e.variance.sqrt() * noise
        exposures.append(replace(e, data=value))
    return (x, y, f), exposures, skies


def test_exposures_of_a_telescope_that_rolls_make_one_record():
    (x, y, f), exposures, _ = rolled()
    record = gather(exposures, GRID)
    kernel = record.kernel[0]
    assert 2 <= len(kernel) <= 6
    assert torch.equal(kernel[:1], exposures[0].response.psf)
    truth = blurred(kernel, x, y, f)
    count = sum(int(e.keep.sum()) for e in exposures)
    assert pixel_chi2(exposures, truth) / count == pytest.approx(1.0, abs=0.02)
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    found = record.measure(BAND, ra, dec)
    pulls = (found.flux - f.double() * PITCH**2) / found.error
    assert abs(float(pulls.mean())) < 0.6 and 0.6 < float(pulls.std()) < 1.4
    # the order of the exposures and the place where they are added do not matter
    parts = gather(exposures[3:], GRID) + gather(exposures[:3], GRID)
    other = parts.measure(BAND, ra, dec)
    assert float(((other.flux - found.flux) / found.error).abs().max()) < 0.05
    assert torch.allclose(other.error, found.error, rtol=1e-3)
    less = (parts - gather(exposures[5:], GRID)).measure(BAND, ra, dec)
    want = gather(exposures[:5], GRID).measure(BAND, ra, dec)
    assert float(((less.flux - want.flux) / want.error).abs().max()) < 0.05


def test_a_blur_that_varies_joins_one_that_varies_otherwise():
    """Two detectors, each with its own kernels and their change over the field."""
    x, y, f = sources(25, low=0.0, dex=1.0)
    two = torch.stack([gauss(5, 5), gauss(7, 4, 0.2) - gauss(5, 5)])

    def slope(u, v):
        return torch.stack([torch.ones_like(u), (u - v) / 150], -1)

    first = observe(blurred(VARYING, x, y, f), VARYING, n=3)
    second = []
    for e in observe(blurred(two, x, y, f), two[:1], n=3, seed=5):
        e = replace(e, response=Response(two, slope))
        noise = torch.randn(150, 150, generator=torch.Generator().manual_seed(9))
        value = predict(blurred(two, x, y, f), e) + e.variance.sqrt() * noise
        second.append(replace(e, data=value))
    record = gather(first + second, GRID)
    assert record.kernel.shape[1] == 5
    truth = blurred(record.kernel[0], x, y, f)
    count = sum(int(e.keep.sum()) for e in first + second)
    assert pixel_chi2(first + second, truth) / count == pytest.approx(1.0, abs=0.02)


# ------------------------------------------------------------------ reads of a record
def test_joint_fluxes_are_unbiased_even_with_a_wrong_sky():
    x, y, f = sources(40, seed=3, low=0.0, dex=1.5)
    truth = blurred(ROUND, x, y, f)
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    flux = f.double() * PITCH**2
    wrong = replace(
        truth, mean=0.8 * truth.mean + 0.03
    )  # a fifth is missing, plus a level
    plain, corrected = [], []
    for t in range(12):
        record = gather(observe(truth, ROUND, seed=10 + t), GRID)
        a = record.measure(BAND, ra, dec)
        b = record.measure(BAND, ra, dec, sky=wrong)
        plain.append((a.flux - flux) / a.error)
        corrected.append((b.flux + 0.8 * flux - flux) / b.error)
    for pulls in (torch.stack(plain), torch.stack(corrected)):
        assert abs(float(pulls.mean())) < 0.15
        assert 0.85 < float(pulls.std()) < 1.15


def test_parts_give_the_same_fluxes_as_one_solve():
    x, y, f = sources(120, seed=4, low=0.5, dex=1.5)
    record = gather(observe(blurred(ROUND, x, y, f), ROUND), GRID)
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    many = record.measure(BAND, ra, dec, background=False, radius_arcsec=0.4)
    field = record._field(BAND, ra, dec, background=False, radius_arcsec=0.4)
    assert field.side < 200
    flux, error = field._replace(side=10_000).solved()[:2]
    assert float(((many.flux / PITCH**2 - flux) / error).abs().max()) < 0.05
    assert torch.allclose(many.error / PITCH**2, error, rtol=0.01)
    dense = many.covariance.to_dense()
    assert torch.allclose(dense.diagonal().sqrt(), many.error, rtol=1e-6)


@pytest.mark.parametrize("background", [False, True, "own"])
def test_what_sources_share_is_the_sum_over_all_cells(background, monkeypatch):
    """Close together and beyond the edge, with one level, or one for the cells nearest to
    each."""
    x, y, f = sources(40, seed=2)
    x, y = x / 3 - 8, y / 3 - 8
    record = gather(observe(blurred(VARYING, x, y, f), VARYING), GRID)
    monkeypatch.setattr(rec, "_CHUNK", 1 << 12)  # in many steps
    places = GRID.wcs.pixel_to_world(x.double(), y.double())
    field = record._field(BAND, *places, background=background)
    blend = next(field._replace(side=10_000).blends())
    x, y, r = field.x[blend.sources], field.y[blend.sources], field.radius
    stamps = rec._stamps(rec._knots(field.kernel), x, y, r)
    images = torch.zeros(3, 40, 160, 160, dtype=torch.float64)
    for k, (i, j) in enumerate(zip(y.round().int(), x.round().int(), strict=True)):
        images[:, k, i : i + 2 * r + 1, j : j + 2 * r + 1] = stamps[:, k]
    images = images[..., r : r + 120, r : r + 120]
    if background:
        v, u = torch.meshgrid(*[torch.arange(120)] * 2, indexing="ij")
        apart = (u - x[:, None, None]) ** 2 + (v - y[:, None, None]) ** 2
        least, nearest = apart.where(images[0] != 0, math.inf).min(0)
        level = [nearest == k for k in range(40)] if background == "own" else [True]
        level = torch.stack([on & torch.isfinite(least) for on in level])
        uniform = field.kernel.sum((1, 2))[:, None, None, None]
        images = torch.cat([images, uniform * level], 1)
    data, weight = (t[..., :120, :120] for t in (field.data, field.weight))
    right = torch.einsum("qihw,qhw->i", images, data)
    normal = torch.einsum("qihw,qphw,pjhw->ij", images, weight, images)
    assert torch.allclose(blend.right, right) and bool(right.all())
    assert torch.allclose(blend.normal, normal, atol=1e-9 * float(normal.max()))


def test_the_level_of_a_part_takes_no_light_from_stars_further_out():
    """The part is solved with the source beside it, and that one sees the wings of a star
    which is not in the list of the part."""
    v, u = torch.meshgrid(*[torch.arange(-16.0, 17)] * 2, indexing="ij")
    wings = (1 + (u**2 + v**2) / 6) ** -2
    kernel = (wings / wings.sum())[None]
    x, y, f = torch.tensor([[100.2, 188.6, 208.3], [100.4] * 3, [50.0, 50.0, 3e4]])
    record = gather(observe(blurred(kernel, x, y, f), kernel), GRID)
    found = record.measure(BAND, *GRID.wcs.pixel_to_world(x.double(), y.double()))
    assert float(found.flux[0] / PITCH**2) == pytest.approx(50, rel=0.05)


def test_a_galaxy_takes_no_light_from_stars_that_have_levels_of_their_own():
    """Its light is not that of a point. What is left of it lifts a level for all sources,
    which makes the others fainter."""
    y, x = (
        v.reshape(-1)
        for v in torch.meshgrid(*[torch.arange(40.0, 290, 40)] * 2, indexing="ij")
    )
    flux = torch.full_like(x, 60.0)
    galaxies = torch.arange(len(x)) % 5 == 2
    wide = gauss(4.6 * 3, 4.6 * 3, k=35)[None]
    truth = blurred(ROUND, x[~galaxies], y[~galaxies], flux[~galaxies])
    around = blurred(wide, x[galaxies], y[galaxies], 100 * flux[galaxies])
    truth = replace(truth, mean=truth.mean + around.mean + 0.05)
    record = gather(observe(truth, ROUND), GRID)
    at = GRID.wcs.pixel_to_world(x.double(), y.double())
    common, own = (record.measure(BAND, *at, background=b) for b in (True, "own"))
    off, right = (
        ((m.flux / PITCH**2 - flux) / m.error * PITCH**2)[~galaxies]
        for m in (common, own)
    )
    assert float(off.max()) < -50 and float(right.abs().max()) < 3.5
    assert float((own.error / common.error).max()) < 1.05
    # and so for a list that is made with such levels
    found = record.detect(BAND, 10.0, beside=True, background="own")
    gx, gy = GRID.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
    away, which = torch.hypot(gx - x[:, None], gy - y[:, None]).min(1)
    assert float(away[~galaxies].max()) < 1
    light = found["flux"][which[~galaxies]] / PITCH**2
    assert float((light - 60).abs().max()) < 4 * 60 / float(found["snr"].min())
    with pytest.raises(ValueError, match="own"):
        record.measure(BAND, *at, background="each")


def field_of_galaxies(kernel):
    """Leaning Sersic profiles and stars, painted on fine points in each cell: their sky,
    cells, fluxes, half-light radii, indexes, ratios of the axes and angles."""
    y, x = (
        v.reshape(-1).double() + 0.3
        for v in torch.meshgrid(*[torch.arange(70.0, 270, 60)] * 2, indexing="ij")
    )
    n = torch.arange(len(x))
    radius, ratio = 0.12 + 0.05 * (n % 5).double(), 1 - 0.1 * (n % 7).double()
    index = torch.tensor([0.5, 1.0, 1.7, 2.5], dtype=torch.float64)[n % 4]
    angle, flux = 25.0 * n.double(), 1000.0 + 50 * n
    radius[::5] = 0  # these are stars
    fine = (torch.arange(320 * 9) + 0.5) / 9 - 0.5
    image = torch.zeros(320, 320, dtype=torch.float64)
    for i in torch.nonzero(radius)[:, 0]:
        east, north = (fine - x[i])[None] * PITCH, (fine - y[i])[:, None] * PITCH
        sin, cos = (f(torch.deg2rad(angle[i])) for f in (torch.sin, torch.cos))
        across = (east * cos - north * sin) / ratio[i]
        r = torch.hypot(east * sin + north * cos, across) / radius[i]
        light = torch.exp(-sersic_b(index[i : i + 1]) * r ** (1 / index[i]))
        image += flux[i] * F.avg_pool2d((light / light.sum())[None], 9)[0] * 81
    star = radius == 0
    truth = blurred(kernel, x[star], y[star], flux[star].float())
    light = [rec._Blur(k[None, None].double(), (N, N))(image[None]) for k in kernel]
    level = 0.02 * kernel.sum((1, 2))[:, None, None]
    truth = replace(truth, mean=truth.mean + torch.cat(light, 1).float() + level)
    return truth, x, y, flux, radius, index, ratio, angle


@pytest.mark.parametrize("kernel", [ROUND, VARYING], ids=["one mode", "three modes"])
def test_a_galaxy_has_all_its_light_with_its_shape(kernel):
    truth, x, y, flux, radius, *shape = field_of_galaxies(kernel)
    record, at = gather(observe(truth, kernel), GRID), GRID.wcs.pixel_to_world(x, y)
    shape = Shapes.sersic(radius, *shape)
    for way in ({}, {"about": truth}):
        found = record.measure(BAND, *at, shape=shape, **way)
        assert float((found.flux / PITCH**2 / flux - 1).abs().max()) < 0.01
    points = record.measure(BAND, *at).flux / PITCH**2 / flux
    assert float(points[radius > 0].max()) < 0.8
    with pytest.raises(ValueError, match="1 shapes for"):
        record.measure(BAND, *at, shape=Shapes.sersic(radius[:1]))


def test_galaxies_are_found_from_places_nearby():
    truth, x, y, flux, radius, index, ratio, angle = field_of_galaxies(ROUND)
    record, n = gather(observe(truth, ROUND), GRID), torch.arange(len(x))
    near = GRID.wcs.pixel_to_world(x + 1.5 * torch.sin(n), y + 1.5 * torch.cos(n))
    found = fit_galaxies(record, BAND, *near)
    assert bool(found.settled.all())
    at = torch.stack(GRID.wcs.world_to_pixel(found.ra_deg, found.dec_deg))
    assert float((at - torch.stack([x, y])).abs().max()) < 0.02
    assert float((found.flux[:, 0] / PITCH**2 / flux - 1).abs().max()) < 0.005
    star, lean = radius == 0, ratio < 0.95
    assert float(found.radius_arcsec[star].max()) < 0.03
    assert float((found.radius_arcsec / radius - 1)[~star].abs().max()) < 0.01
    assert float((found.index / index - 1)[~star].abs().max()) < 0.05
    assert float((found.ratio / ratio - 1)[~star].abs().max()) < 0.02
    away = (found.angle_deg - angle + 90) % 180 - 90
    assert float(away[lean & ~star].abs().max()) < 2


@pytest.mark.parametrize("kernel", [ROUND, VARYING], ids=["one mode", "three modes"])
def test_about_a_sky_a_galaxy_has_the_same_light_in_any_exposures(kernel):
    """A point takes a part of its light, which depends on the pixels that are there."""
    y, x = (
        v.reshape(-1)
        for v in torch.meshgrid(*[torch.arange(40.0, 290, 40)] * 2, indexing="ij")
    )
    galaxy = torch.arange(len(x)) % 2 == 0
    wide = torch.stack(
        [gauss(9.0, 7.0, 0.5, 17), *torch.zeros(len(kernel) - 1, 35, 35)]
    )
    parts = (
        blurred(k, x[some], y[some], torch.full((int(some.sum()),), f))
        for k, some, f in ((wide, galaxy, 1500.0), (kernel, ~galaxy, 300.0))
    )
    galaxies, stars = parts
    truth = replace(stars, mean=stars.mean + galaxies.mean)
    at, r = (
        GRID.wcs.pixel_to_world(x.double(), y.double()),
        torch.Generator().manual_seed(3),
    )
    found = {}
    for seed in (1, 2):
        shown = observe(
            truth, kernel, n=3, seed=seed, step=1.7 * seed, turn=40.0 * seed
        )
        some = [
            replace(e, mask=e.keep & (torch.rand(e.data.shape, generator=r) < 0.4))
            for e in shown
        ]
        record = gather(some, GRID, sky=truth)
        for way in ({}, {"about": truth}):
            m = record.measure(BAND, *at, background="own", **way)
            found.setdefault(bool(way), []).append(torch.stack([m.flux, m.error]))
    off = {
        about: (one - two) / torch.hypot(e1, e2)
        for about, ((one, e1), (two, e2)) in found.items()
    }
    assert float(off[False][galaxy].abs().median()) > 30
    assert 0.6 < float(off[True][galaxy].square().mean().sqrt()) < 1.4
    for way, (one, _) in found.items():  # and a star has all its light both ways
        assert 0.6 < float(off[way][~galaxy].square().mean().sqrt()) < 1.4
        assert float(one[0][~galaxy].mean()) / PITCH**2 == pytest.approx(300, rel=3e-3)
    with pytest.raises(ValueError, match="not both"):
        record.measure(BAND, *at, sky=truth, about=truth)


def test_of_twins_and_noise_the_light_needs_one_and_none():
    """The faintest go first. Parts agree about it with one solve of the whole field."""
    x, y, f = sources(120, seed=4, low=0.8, dex=1.5)
    record = gather(observe(blurred(ROUND, x, y, f), ROUND), GRID)
    r = torch.Generator().manual_seed(1)
    dark = 40 + 240 * torch.rand(2, 60, generator=r)  # nothing is there
    x, y = (
        torch.cat([a, a[:9], b]).double() for a, b in zip((x, y), dark, strict=True)
    )
    places = GRID.wcs.pixel_to_world(x, y)
    field = record._field(BAND, *places, background=False, radius_arcsec=0.4)
    stay, flux, ratio = field.needed(5.0, 1.0)
    whole = field._replace(side=10_000)
    # which of two twins goes is up to rounding, so both have one number here
    number = torch.arange(len(x))
    number[120:129] -= 120
    again = whole.needed(5.0, 1.0)[0]
    assert sorted(number[again].tolist()) == sorted(number[stay].tolist())
    assert float(ratio.min()) >= 5 and torch.equal(
        ratio, ratio.sort(descending=True)[0]
    )
    real = number[stay[stay < 129]]
    assert len(real) == len(set(real.tolist())) > 100 and int((stay >= 129).sum()) < 3
    assert (
        float((flux[stay < 129] / f[real] - 1)[ratio[stay < 129] > 50].abs().max())
        < 0.1
    )
    # nothing that went would reach the limit beside those that stay
    for k in set(range(len(x))) - set(stay.tolist()):
        some = torch.tensor([*stay.tolist(), k])
        now = whole._replace(x=x[some], y=y[some], wrong=field.wrong[some])
        light, error = now.solved()[:2]
        assert float(light[-1] / error[-1]) < 5.5


def test_sources_the_data_cannot_tell_have_no_error_bar(monkeypatch):
    """LAPACK can give up on a matrix with many empty rows, so it is given none."""
    x, y, f = sources(5, low=2.0, dex=0.5)
    record = gather(observe(blurred(ROUND, x, y, f), ROUND), GRID)
    for sums in (record.data, record.weight):
        sums[..., 260:, :] = 0
    # a twin, one where nothing was seen, and one off the grid
    x = torch.cat([x, x[:1], torch.tensor([160.0, -500.0])]).double()
    y = torch.cat([y, y[:1], torch.tensor([300.0, 10.0])]).double()
    eigh, asked = torch.linalg.eigh, []
    monkeypatch.setattr(torch.linalg, "eigh", lambda m: asked.append(m) or eigh(m))
    found = record.measure(BAND, *GRID.wcs.pixel_to_world(x, y))
    lost = torch.isinf(found.error)
    assert lost.tolist() == [True, False, False, False, False, True, True, True]
    pair = float(found.flux[0] + found.flux[5])
    assert pair == pytest.approx(float(f[0]) * PITCH**2, rel=0.05)
    assert asked and all(bool((m.diagonal() > 0).all()) for m in asked)


def test_detect_reads_between_the_cells():
    """The flux and the place are those of the top, not of the cell next to it."""
    cells = torch.arange(60, 260, 40).float()
    x, y = (v.reshape(-1) for v in torch.meshgrid(cells + 0.5, cells, indexing="xy"))
    y = y + torch.linspace(-0.5, 0.5, 25)
    truth = blurred(ROUND, x, y, torch.full((25,), 60.0))
    exposures = [replace(e, data=predict(truth, e)) for e in observe(truth, ROUND)]
    found = gather(exposures, GRID).detect(BAND, 6.0)
    gx, gy = GRID.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
    distance = torch.hypot(gx[:, None] - x, gy[:, None] - y).min(1).values
    assert found["snr"].numel() == 25 and float(distance.max()) < 0.03
    assert torch.equal(found["snr"], found["snr"].sort(descending=True).values)
    assert float((found["flux"] / PITCH**2 / 60 - 1).abs().max()) < 0.01


def test_detect_keeps_only_the_sources_that_the_light_needs():
    """For a filter alone, the wings of stars at the edge of the data are more stars beyond
    it, and a smooth level lifts noise."""
    y = torch.arange(40, 280, 24).float()
    x = torch.cat([torch.full_like(y, 157.0), torch.full_like(y, 90.0)])
    y = torch.cat([y, y + 5.3])
    flux = torch.cat([torch.full((10,), 400.0), torch.linspace(60, 200, 10)])
    v, u = torch.meshgrid(*[torch.arange(-16.0, 17)] * 2, indexing="ij")
    wings = (1 + (u**2 + v**2) / 6) ** -2
    kernel = (wings / wings.sum())[None]
    truth = blurred(kernel, x, y, flux)
    truth = replace(truth, mean=truth.mean + 0.1)
    exposures = []
    for e in observe(truth, kernel):
        v, u = torch.meshgrid(*map(torch.arange, e.data.shape), indexing="ij")
        ra, dec = WCS(e.wcs).pixel_to_world(u.double(), v.double())
        on = GRID.wcs.world_to_pixel(ra, dec)[0] < 160
        blur = Response(kernel, error=0.01)
        exposures.append(replace(e, mask=on & e.keep, response=blur))
    record = gather(exposures, GRID, sky=truth)

    def places(found: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return GRID.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])

    alone = record.detect(BAND, 6.0)
    assert int((places(alone)[0] > 162).sum()) > 5 and len(alone["snr"]) > 100
    found = record.detect(BAND, 6.0, beside=True)
    gx, gy = places(found)
    distance, which = torch.hypot(gx[:, None] - x, gy[:, None] - y).min(1)
    assert sorted(which.tolist()) == list(range(20)) and float(distance.max()) < 1
    again = record.measure(BAND, found["ra_deg"], found["dec_deg"])
    assert torch.allclose(found["flux"], again.flux.float())
    assert torch.allclose(found["snr"], (again.flux / again.error).float())
    assert torch.equal(found["snr"], found["snr"].sort(descending=True).values)
    dark = replace(record, data=-record.data, about=-record.about)
    lost = dark.detect(BAND, 6.0, negative=True, beside=True)
    assert torch.allclose(lost["flux"], -found["flux"])
    assert torch.allclose(lost["ra_deg"], found["ra_deg"])
    assert [len(v) for v in record.detect(BAND, 1e9, beside=True).values()] == [0] * 4


@pytest.mark.parametrize("known", [False, True], ids=["blank", "about its sky"])
def test_few_photons_make_no_sources_and_hide_none(known):
    """A fifth of a photon in the area of a blur. With the ratio of flux and error, noise
    makes a hundred sources, and the photons of the faint ones hide them."""
    x, y, f = torch.tensor(
        [[80.3, 93.1, 200.6], [90.2, 98.7, 220.4], [5e3, 30.0, 30.0]]
    )
    truth = blurred(ROUND, x, y, f)
    back = 0.2 * float((ROUND**2).sum())
    r = torch.Generator().manual_seed(1)
    counts = torch.poisson(truth.mean[0, 0].clamp(min=0) + back, generator=r)
    e = Exposure(
        *(counts - back, torch.full_like(counts, back), GRID.wcs, Response(ROUND)),
        BAND,
        photon=1.0,
    )
    found = gather([e], GRID, sky=truth if known else None).detect(
        BAND, 5.0, beside=True
    )
    gx, gy = GRID.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
    distance, which = torch.hypot(gx[:, None] - x, gy[:, None] - y).min(1)
    assert sorted(which.tolist()) == [0, 1, 2] and float(distance.max()) < 2


def test_a_source_between_two_equal_cells_counts_once():
    values = torch.zeros(12, 14)
    values[3, 4:6] = 5.0  # side by side
    values[7:10:2, 9] = 4.0  # two rows apart, with less between them
    values[8, 9] = 1.0
    values[0, 0] = 3.0
    found = torch.nonzero(rec._tops(values) & (values > 2)).tolist()
    assert found == [[0, 0], [3, 4], [7, 9]]
    # without equals, the tops are those that no neighbour exceeds
    values = torch.rand(60, 70, generator=torch.Generator().manual_seed(0))
    alone = values == torch.nn.functional.max_pool2d(values[None], 5, 1, 2)[0]
    assert torch.equal(rec._tops(values), alone) and int(alone.sum()) > 100


def test_nothing_to_find_is_an_empty_list():
    x, y, f = (torch.tensor([v]) for v in (150.3, 171.6, 500.0))
    record = gather(observe(blurred(ROUND, x, y, f), ROUND, n=2), GRID)
    found = record.detect(BAND, 1e9)
    assert [v.shape for v in found.values()] == [(0,)] * 4
    assert record.measure(BAND, found["ra_deg"], found["dec_deg"]).flux.numel() == 0


def test_residual_and_change_find_what_is_new(other=WIDE):
    """Two blurs show an error of the sky in hand differently. It is a few parts in a
    thousand of sources whose signal is thousands of times the noise, and would pass for a
    change if it were not solved for."""
    snr = 6.0
    x, y, f = sources(40, seed=8)
    old = blurred(other, x, y, f)
    extra = (torch.tensor([v]) for v in (150.3, 171.6, 25.0))
    new = blurred(ROUND, *(torch.cat(p) for p in zip((x, y, f), extra, strict=True)))
    after, before = observe(new, ROUND, seed=2), observe(old, other, seed=3)

    def one(found, sign=1.0):
        gx, gy = GRID.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
        assert found["snr"].numel() == 1
        assert float(torch.hypot(gx - 150.3, gy - 171.6)[0]) < 0.6
        assert float(found["flux"][0]) == pytest.approx(sign * 25 * PITCH**2, rel=0.25)

    known = blurred(ROUND, x, y, f)
    one(gather(after, GRID, sky=known).residual(known).detect(BAND, snr))
    # neither record is compared with the truth, only with a sky that fits both
    sky = infer(gather(after + before, GRID), Positive(30))
    sky = replace(sky, variance=(0.1 * sky.mean[:, 0]) ** 2 + 0.05**2)
    sky = infer(gather(after + before, GRID, sky=sky), Around(sky))
    late, early = (gather(e, GRID, sky=sky) for e in (after, before))
    one(late.change(early, sky).detect(BAND, snr))
    one(early.change(late, sky).detect(BAND, snr, negative=True), -1.0)
    assert late.change(early, sky).detect(BAND, snr, negative=True)["snr"].numel() == 0


def test_the_flux_of_a_change_is_right_whatever_the_common_sky():
    """A common sky that is free takes a part of what one date alone shows, about 6% of it
    if the blurs differ. The change makes up for it, in its flux and in its error."""
    r = torch.Generator().manual_seed(6)
    x, y, f = sources(40, seed=1)
    side = torch.arange(58, 270, 34).float()
    u, v = (
        m.reshape(-1) + torch.rand(49, generator=r)
        for m in torch.meshgrid(side, side, indexing="xy")
    )
    alone = torch.hypot(u[:, None] - x, v[:, None] - y).amin(1) > 8
    u, v = u[alone], v[alone]
    one = [torch.cat(p) for p in ((x, u), (y, v), (f, torch.full_like(u, 20.0)))]
    late = observe(blurred(ROUND, *one), ROUND, seed=2)
    early = observe(blurred(WIDE, x, y, f), WIDE, seed=3)
    sky = infer(gather(late + early, GRID), Positive(30))
    sky = infer(gather(late + early, GRID, sky=sky), Positive(30))
    new, old = (gather(e, GRID, sky=sky) for e in (late, early))
    at = GRID.wcs.pixel_to_world(u.double(), v.double())
    found = new.change(old, sky).measure(BAND, *at, background=False)
    assert 25 < float((found.flux / found.error).median()) < 45
    pulls = (found.flux - 20 * PITCH**2) / found.error
    assert abs(float(pulls.mean())) < 3 / math.sqrt(len(u))
    assert 0.75 < float(pulls.std()) < 1.3


def test_a_change_of_nothing_has_the_error_that_it_states():
    """Few exposures of wide pixels on fine cells: a common sky that is free then explains a
    part of the noise as well. What is left has the error stated for it."""
    noise = torch.zeros(1, N, N)
    sky, out = Sky(GRID, (BAND,), noise[None], kernel=ROUND[None]), []
    for seed in range(4):
        r, records = torch.Generator().manual_seed(seed), []
        for k, n in enumerate((3, 2)):  # exposures of each date
            made = []
            for i in range(n):
                at = (torch.rand(2, generator=r) - 0.5) * 2e-5
                wcs = header(
                    RA + float(at[0]), DEC + float(at[1]), 0.12, (80, 80), 9.0 * k
                )
                data = 0.05 * torch.randn(80, 80, generator=r)
                variance = torch.full((80, 80), 0.05**2)
                made.append(Exposure(data, variance, wcs, Response(ROUND), BAND))
            records.append(gather(made, GRID))
        change = records[0].change(records[1], sky)
        seen = rec._curvature(change.weight, change.kernel)[0]
        found = rec._Blur(change.kernel, GRID.shape).back(change.data)[0]
        out.append((found / seen.sqrt())[60:-60, 60:-60])
    assert float(torch.stack(out).std()) == pytest.approx(1, abs=0.05)


def test_a_change_is_the_best_fit_with_a_free_sky():
    """Uniform weights: the change, with the sky that both share solved for."""
    r = torch.Generator().manual_seed(4)
    target = Target(header(RA, DEC, PITCH, (16, 16)))
    kernel = torch.rand(1, 1, 3, 3, generator=r).double()
    parts = []
    for _ in range(2):
        a = torch.randn(1, 5, generator=r).double()
        w = (a @ a.mT)[None, :, :, None, None].expand(1, 1, 1, 16, 16)
        d = torch.randn(1, 1, 16, 16, generator=r).double()
        parts.append(Record(target, (BAND,), d, w, kernel, (1,)))
    empty = Sky(target, (BAND,), torch.zeros(1, 1, 16, 16).double())
    found = parts[0].change(parts[1], empty)
    (wa, da), (wb, db) = ((p.weight[0, :, :, 8, 8], p.data[0, :, 8, 8]) for p in parts)
    normal = torch.cat([torch.cat([wa + wb, wa], 1), torch.cat([wa, wa], 1)])
    both = torch.linalg.solve(normal, torch.cat([da + db, da]))
    weight = found.weight[0, :, :, 8, 8]
    change = torch.linalg.solve(weight, found.data[0, :, 8, 8])
    assert torch.allclose(change, both[1:])
    assert torch.allclose(torch.linalg.inv(weight), torch.linalg.inv(normal)[1:, 1:])


def test_a_coadd_is_the_mean_of_the_data(kernel=VARYING):
    x, y, f = sources(low=0.0, dex=1.0)
    truth = blurred(kernel, x, y, f)
    level = replace(truth, mean=truth.mean + kernel.sum((1, 2))[:, None, None])
    record = gather(observe(level, kernel), GRID)
    image, variance = record.coadd(BAND, 0.09)
    want = rec._Blur(gauss(3.0, 3.0)[None, None], GRID.shape)(level.mean[:, 0])[0, 0]
    seen = torch.isfinite(image) & (variance < 4 * variance.min())
    pulls = ((image - want) / variance.sqrt())[seen]
    assert float(seen.float().mean()) > 0.3
    assert 0.8 < float(pulls.std()) < 1.3
    assert bool(torch.isnan(image[0, 0]))


# ------------------------------------------------------------------ priors
def test_the_positive_prior_beats_the_mean_on_a_new_exposure():
    x, y, f = sources(low=0.0, dex=1.5)
    e = observe(blurred(ROUND, x, y, f), ROUND, n=6)
    record = gather(e[:5], GRID)
    fitted = infer(record, Positive(60))
    image, _ = record.coadd(BAND, 0.03)
    mean = replace(fitted, mean=torch.nan_to_num(image)[None, None])
    holes = replace(fitted, mean=torch.isnan(image).float()[None, None])
    seen = replace(e[5], mask=e[5].keep & (predict(holes, e[5]).abs() < 1e-3))
    assert pixel_chi2([seen], fitted) < pixel_chi2([seen], mean)
    assert pixel_chi2([seen], fitted) / float(seen.keep.sum()) < 1.1


def with_a_hole(sky, kernel, noise):
    """Two exposures that lost the same disc of pixels."""
    v, u = torch.meshgrid(torch.arange(150.0), torch.arange(150.0), indexing="ij")
    left = torch.hypot(u - 70, v - 80) >= 9
    exposures = observe(sky, kernel, n=2, noise=noise, turn=3.0)
    return [replace(e, mask=e.keep & left) for e in exposures]


def test_a_long_positive_fit_stays_bounded_beside_a_hole():
    """Some cells there weigh less than nothing, and must not reward light without end."""
    kernel, (x, y, f) = gauss(3.3, 3.3)[None], sources(low=2.0, dex=1.5)
    truth = blurred(kernel, x, y, f)
    record = gather(with_a_hole(truth, kernel, 0.05), GRID)
    assert bool((record.weight < 0).any())
    seen = record.weight[0, 0, 0] > 0.2 * record.weight.max()
    short, long = (
        (infer(record, Positive(n)).mean - truth.mean)[0, 0].abs() for n in (400, 1000)
    )
    assert float(long.max()) < 0.5 * float(truth.mean.max())
    assert float(long[seen].max()) < 1.1 * float(short[seen].max())


def test_a_positive_fit_ends_at_the_sky_that_a_record_was_gathered_about():
    kernel, (x, y, f) = gauss(3.3, 3.3)[None], sources(low=2.0, dex=1.5)
    truth = blurred(kernel, x.round(), y.round(), f)
    record = gather(with_a_hole(truth, kernel, 1e-3), GRID, sky=truth)
    seen = record.weight[0, 0, 0] > 0.2 * record.weight.max()
    left = (infer(record, Positive(1000)).mean - truth.mean)[0, 0].abs()
    assert float(left[seen].max()) < 3e-4 * float(truth.mean.max())


@pytest.mark.parametrize("modes", [1, 2])
def test_around_is_the_gaussian_posterior(modes, monkeypatch):
    """Mean and variance against the dense linear system, on a patch small enough to write out."""
    n, r = 24, torch.Generator().manual_seed(2)
    target = Target(header(RA, DEC, PITCH, (n, n)))
    kernel = torch.stack(
        [gauss(3.0, 3.0, k=5), gauss(4.0, 2.5, 0.5, k=5) - gauss(3.0, 3.0, k=5)]
    )
    kernel = kernel[:modes].double()
    mean = torch.rand(1, modes, n, n, generator=r).double()
    start = Sky(target, (BAND,), mean, 0.1 + torch.rand(1, n, n, generator=r).double())
    a = torch.randn(n, n, modes, 3, generator=r).double()
    if modes == 1:
        a[torch.rand(n, n, generator=r) < 0.4] = 0.0
    weight = (a @ a.mT).permute(2, 3, 0, 1)[None]
    data = torch.randn(1, modes, n, n, generator=r).double()
    record = Record(target, (BAND,), data, weight, kernel[None], (1,))
    unit = torch.eye(n * n).view(n * n, n, n).double()
    blur = rec._Blur(kernel.expand(1, -1, -1, -1), (n, n))
    dense = torch.stack([blur(u[None])[0].reshape(-1) for u in unit], 1)
    wide = torch.zeros(modes * n * n, modes * n * n, dtype=torch.float64)
    for i in range(modes):
        for j in range(modes):
            block = torch.diag(weight[0, i, j].reshape(-1))
            wide[i * n * n : (i + 1) * n * n, j * n * n : (j + 1) * n * n] = block
    v = start.variance.reshape(-1) / float((kernel[0] ** 2).sum())
    m, d = mean.reshape(-1), data.reshape(-1)
    precision = dense.T @ wide @ dense + torch.diag(1 / v)
    delta = torch.linalg.solve(precision, dense.T @ (d - wide @ m))
    found = infer(record, Around(start))
    away = found.mean[0, 0].reshape(-1) - (m + dense @ delta)[: n * n]
    assert float((away / found.variance.sqrt().reshape(-1)).abs().max()) < 0.05
    monkeypatch.setattr(rec, "_SETTLED", 1e-6)
    found = infer(record, Around(start))
    assert torch.allclose(found.mean.reshape(-1), m + dense @ delta, atol=1e-6)


def test_around_states_its_error():
    """With a prior and a weight that change slowly, against the dense posterior."""
    n = 24
    target = Target(header(RA, DEC, PITCH, (n, n)))
    kernel = gauss(3.0, 3.0, k=5)[None].double()
    ramp = torch.linspace(0.5, 1.5, n).double()
    weight = (20 * ramp[:, None] * ramp).expand(n, n)[None, None, None].contiguous()
    variance = (0.3 * ramp).expand(n, n)[None].contiguous()
    start = Sky(target, (BAND,), torch.zeros(1, 1, n, n).double(), variance)
    empty = torch.zeros(1, 1, n, n).double()
    record = Record(target, (BAND,), empty, weight, kernel[None], (1,))
    blur = rec._Blur(kernel[None], (n, n))
    unit = torch.eye(n * n).view(n * n, n, n).double()
    dense = torch.stack([blur(u[None])[0].reshape(-1) for u in unit], 1)
    v = variance.reshape(-1) / float((kernel**2).sum())
    precision = dense.T @ (weight.reshape(-1, 1) * dense) + torch.diag(1 / v)
    want = (dense @ torch.linalg.inv(precision) @ dense.T).diagonal().view(n, n)
    found = infer(record, Around(start)).variance[0]
    middle = (slice(6, 18), slice(6, 18))
    assert torch.allclose(found[middle], want[middle], rtol=0.05)


def test_a_very_bright_star_does_not_slow_the_solve_down(monkeypatch):
    """The one that is brighter has a signal-to-noise of 1400 in a pixel, more than any
    detector gives. The errors of the sky in hand then differ by five powers of ten."""
    steps, times = [], rec._System.times
    monkeypatch.setattr(
        rec._System, "times", lambda self, x: steps.append(1) or times(self, x)
    )
    counts = []
    for flux in (1e2, 1e5):
        (truth,) = with_a_star(ROUND, flux, (160.3, 150.6))
        variance = (0.2 * truth.mean[:, 0]) ** 2 + 1e-4
        near = replace(truth, mean=0.9 * truth.mean, variance=variance)
        exposures = [replace(e, photon=2e-3) for e in observe(truth, ROUND, n=2)]
        steps.clear()
        infer(gather(exposures, GRID, sky=near), Around(near))
        counts.append(len(steps))
    assert max(counts) < 120


def test_a_gradient_does_not_depend_on_the_unit_of_a_loss():
    truth = blurred(ROUND, *sources())
    exposures = observe(truth, ROUND, n=2)
    near = replace(truth, variance=(0.2 * truth.mean[:, 0]) ** 2 + 1e-4)

    def slope(unit):
        data = torch.nan_to_num(exposures[0].data).requires_grad_()
        record = gather([replace(exposures[0], data=data), exposures[1]], GRID)
        loss = unit * (infer(record, Around(near)).mean ** 2).sum()
        return torch.autograd.grad(loss, data)[0] / unit

    one = slope(1.0)
    assert torch.allclose(slope(1e-6), one, atol=1e-3 * float(one.abs().max()))


def test_a_weight_counts_the_same_beside_others_a_million_times_as_large():
    """As the core of a very bright star does, where the light itself is most of the noise."""
    chance = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.arange(300.0), torch.arange(300.0), indexing="ij")
    core = torch.hypot(x - 150, y - 150) < 60
    part = (0.25 + torch.randn(300, 300, generator=chance)).clamp(min=-0.2)
    weight = (torch.where(core, 1e-6, 1.0) * part)[None, None, None]
    exact = rec._curve(weight.double(), ROUND[None].double()).float()
    assert bool((weight < 0).any()) and bool((exact >= 0).all())
    found = rec._curve(weight, ROUND[None])
    torch.testing.assert_close(found, exact, rtol=1e-5, atol=0)


def test_the_wings_of_a_star_tell_the_light_of_a_core_without_data():
    """A cosmic ray hit the brightest pixels of a star, where the sky in hand is 20% too faint."""
    star = (torch.tensor([v]) for v in (160.4, 159.7, 300.0))
    truth = blurred(ROUND, *star)
    (e,) = observe(truth, ROUND, n=1)
    model = predict(truth, e)
    core = model > 0.5 * model.max()
    hit = [replace(e, mask=e.keep & ~core)]
    unsure = (0.25 * truth.mean[:, 0]) ** 2 + 1e-4
    faint = replace(truth, mean=0.8 * truth.mean, variance=unsure)
    record = gather(hit, GRID, sky=faint)
    # no cell in the hole counts for less than nothing, so nothing there pulls the core down
    x, y = (int(v) for v in (160, 160))
    assert float(record.weight[0, 0, 0, y - 1 : y + 2, x - 1 : x + 2].min()) >= 0
    sky, left = faint, []
    for _ in range(3):
        sky = infer(gather(hit, GRID, sky=sky), Around(faint))
        left.append(float((predict(sky, e) - model)[core].sum() / model[core].sum()))
    assert -0.12 < left[0] < left[1] < left[2] < 0.01 and left[2] > -0.07


def test_wide_pixels_tell_the_whole_light_at_once():
    """Most cells between pixels three cells wide have a small negative weight."""
    wide = gauss(8.0, 8.0)[None]
    star = (torch.tensor([v]) for v in (160.4, 159.7, 3000.0))
    truth = blurred(wide, *star)
    wcs = header(RA, DEC, 3 * PITCH * 0.98, (90, 90), 20.0)
    empty = torch.zeros(90, 90)
    e = Exposure(empty, empty + 0.05**2, wcs, Response(wide), BAND)
    e = replace(e, data=predict(truth, e))
    unsure = (0.25 * truth.mean[:, 0]) ** 2 + 1e-4
    faint = replace(truth, mean=0.9 * truth.mean, variance=unsure)
    record = gather([e], GRID)
    assert float((record.weight < 0).float().mean()) > 0.3
    sky = infer(record, Around(faint))
    ratio = float(sky.mean.max() / truth.mean.max())
    assert abs(ratio - 1) < 0.005, ratio


def test_detection_gives_the_whole_flux_with_wide_pixels():
    """One exposure whose pixels are three cells wide, with and without noise and holes."""
    wide = gauss(8.0, 8.0)[None]
    star = (torch.tensor([v]) for v in (160.4, 159.7, 3000.0))
    truth = blurred(wide, *star)
    wcs, empty = header(RA, DEC, 3 * PITCH * 0.98, (90, 90), 20.0), torch.zeros(90, 90)
    e = Exposure(empty, empty + 1.0, wcs, Response(wide), BAND)
    found = gather([replace(e, data=predict(truth, e))], GRID).detect(BAND, 5.0)
    assert len(found["flux"]) == 1
    assert abs(float(found["flux"][0]) / (3000 * PITCH**2) - 1) < 0.04
    r = torch.Generator().manual_seed(1)
    keep = torch.rand(90, 90, generator=r) > 0.1
    keep[20:30, 30:40] = False
    noise = replace(e, data=torch.randn(90, 90, generator=r), mask=keep)
    assert len(gather([noise], GRID).detect(BAND, 4.5)["flux"]) == 0


def narrow(size: int, variance: Callable[[torch.Tensor], torch.Tensor], sky: Sky):
    """One exposure of ``sky`` with noise, and pixels of 1.64 cells. ``variance`` tells that
    of the pixels, or infinity for no value, from their light."""
    zero, r = torch.zeros(size, size), torch.Generator().manual_seed(0)
    wcs = header(RA, DEC, 1.64 * PITCH, (size, size))
    e = Exposure(zero, zero + 1, wcs, Response(sky.kernel[0]), BAND)
    light = torch.nan_to_num(predict(sky, e))
    v = variance(light)
    noise = v.sqrt() * torch.randn(size, size, generator=r)
    return replace(e, data=light + noise, variance=v, mask=torch.isfinite(v))


def test_passes_are_steady_beside_pixels_of_little_weight():
    """A star saturates, every other pixel around its core has 30 times the variance of the
    rest, and the sky in hand is wrong by about its own light. Every pass explains the
    exposure better than the one before."""
    kernel, r = gauss(3.3, 3.3)[None], torch.Generator().manual_seed(0)
    x, y, f = (torch.tensor([v]) for v in (160.4, 159.7, 3e5))
    truth, wrong = blurred(kernel, x, y, f), blurred(kernel, x + 1.5, y, 0.7 * f)
    old = replace(wrong, variance=(0.35 * wrong.mean[:, 0]) ** 2 + 1e-4)

    def variance(light):
        early = (light > 1e3) & (torch.rand(light.shape, generator=r) < 0.5)
        v = 0.05**2 * torch.where(early, 30.0, torch.ones_like(light))
        return torch.where(light < 1e4, v, math.inf)

    e, sky, error, left = narrow(150, variance, truth), old, [], []
    for _ in range(6):
        sky = infer(gather([e], GRID, sky=sky), Around(old))
        error.append(float((sky.mean - truth.mean).abs().max() / truth.mean.max()))
        left.append(pixel_chi2([e], sky))
    assert max(error) == error[0] < 0.7
    assert left == sorted(left, reverse=True) and left[-1] < 0.2 * left[0]


def test_shares_that_lean_keep_the_chi2_of_bright_sources():
    """The variances hold the noise of the sources' own photons, so the weight of a pixel
    falls by up to ten times from one to the next."""
    kernel, (x, y, f) = gauss(4.5, 4.5)[None], sources(low=2.0, dex=2.5)
    sky, exposures = blurred(kernel, x, y, f), []
    for e in observe(sky, kernel, n=4):
        light = torch.nan_to_num(predict(sky, e)).clamp(min=0)
        exposures.append(replace(e, variance=e.variance + 1e-3 * light))
    record = gather(exposures, GRID, sky=sky)
    brighter = replace(sky, mean=1.01 * sky.mean)
    moved = blurred(kernel, x + 0.02, y, f)
    for other in (brighter, moved):
        want = pixel_chi2(exposures, other) - pixel_chi2(exposures, sky)
        got = float(record.chi2(other) - record.chi2(sky))
        assert got == pytest.approx(want, rel=0.06)


def test_no_weight_is_negative_about_a_sky_in_hand():
    """Neither at the edge of the target, nor beside a hole or a pixel of little weight."""
    nothing = Sky(
        GRID, (BAND,), torch.zeros(1, 1, N, N), None, gauss(3.3, 3.3)[None, None]
    )
    e = narrow(210, lambda light: torch.full_like(light, 0.01), nothing)
    variance, mask = e.variance.clone(), e.keep.clone()
    variance[80:84, 90:95], mask[120:124, 60:66] = 1.0, False
    record = gather([replace(e, variance=variance, mask=mask)], GRID, sky=nothing)
    assert float(record.weight.min()) == 0.0
    assert float(record.weight[..., 4:-4, 4:-4].amax()) > 30.0


# ------------------------------------------------------------------ the noise of light
def flat(noise: float, photon: float, band: str = BAND, used: bool = True) -> Exposure:
    """Blank values of equal noise, two by two cells in size."""
    blank = torch.zeros(150, 150)
    return Exposure(
        blank,
        torch.full_like(blank, noise**2),
        header(RA, DEC, 2 * PITCH, (150, 150)),
        Response(ROUND),
        band,
        torch.full((150, 150), used),
        photon=photon,
    )


def stating(exposures, error: float) -> list[Exposure]:
    """The same exposures, with blurs that say how wrong they may be."""
    return [replace(e, response=replace(e.response, error=error)) for e in exposures]


def test_a_record_knows_what_the_noise_of_an_exposure_is_like():
    """The weight in a cell, what light adds, and the error of the blur; also of an
    exposure without a value. A value that is not used says nothing, whatever noise the
    file states for it."""
    shallow, deep = flat(0.1, 0.02), *stating([flat(0.05, 0.01)], 0.1)
    corner = torch.zeros_like(shallow.keep)
    corner[0, 0] = True
    stated = shallow.variance.masked_fill(corner, 1e-9)
    shallow = replace(shallow, variance=stated, mask=~corner)
    other = flat(0.2, 0.04, "F444W", used=False)
    record = gather([shallow, deep, other], GRID)
    assert record.count == (2, 0)
    # means weighted by the inverse variances, 100 and 400
    want = [[0.2 * 25 + 0.8 * 100, 0.2 * 2 + 0.8 * 4, 0.8 * 0.1**2], [6.25, 1.0, 0.0]]
    want = torch.tensor(want)
    assert torch.allclose(record.noise, want, rtol=1e-4)
    rest = gather([deep, other], GRID)
    first = gather([shallow], GRID)
    assert torch.allclose((first + rest).noise, want, rtol=1e-4)
    assert torch.allclose((record - rest).noise[0], first.noise[0], rtol=1e-3)
    with pytest.raises(ValueError, match="zero or more"):
        flat(0.1, -1.0)


def test_photon_noise_counts_where_a_sky_says_there_is_light():
    """The same as if every value had been given the variance of this light."""
    x, y, f = sources()
    truth = blurred(ROUND, x, y, f)
    dark = [replace(e, photon=2.0 * e.variance) for e in observe(truth, ROUND, n=4)]
    lit = [
        replace(e, variance=e.variance + e.photon * predict(truth, e).clamp(min=0))
        for e in dark
    ]
    lit = [replace(e, photon=0.0) for e in lit]
    unsure = (0.1 * truth.mean[:, 0]) ** 2 + 1e-4
    near = replace(truth, mean=0.95 * truth.mean, variance=unsure)

    def twice(e):
        once = infer(gather(e, GRID, sky=near), Around(near))
        return infer(gather(e, GRID, sky=once), Around(near))

    dim = [replace(e, photon=0.0) for e in dark]
    found, wanted, blank = (twice(e) for e in (dark, lit, dim))
    bright = truth.mean[:, 0] > 1.0
    ratio = (found.variance / wanted.variance)[bright]
    assert float((ratio - 1).abs().max()) < 0.1
    assert float((blank.variance / wanted.variance)[bright].min()) < 0.5
    miss = (found.mean - wanted.mean)[:, 0] / wanted.variance.sqrt()
    assert float(miss.square().mean().sqrt()) < 0.03
    # the fluxes of the sources and their errors count it too
    at = GRID.wcs.pixel_to_world(x.double(), y.double())
    once, same = (gather(e, GRID, sky=truth).measure(BAND, *at) for e in (dark, lit))
    assert torch.allclose(once.error, same.error, rtol=0.03)
    assert float(((once.flux - same.flux) / same.error).abs().max()) < 0.1
    # without a sky, it is the light of the listed sources that counts
    listed = gather(dark, GRID).measure(BAND, *at)
    assert torch.allclose(listed.error, same.error, rtol=0.05)
    # and the noise of the pointing is that of the light too
    _, table = calibrate(dark[:1], truth)
    _, same = calibrate(lit[:1], truth)
    assert float(table["dx_arcsec_error"]) == pytest.approx(
        float(same["dx_arcsec_error"]), rel=1e-2
    )


def test_photon_noise_makes_no_sources_in_what_is_left_or_in_a_change():
    """Sixty bright stars that do not change, whose own light is most of the noise."""
    x, y, f = sources(low=2.5)
    truth = blurred(ROUND, x, y, f)
    at = GRID.wcs.pixel_to_world(x.double(), y.double())
    records = []
    for seed in (1, 2):
        r, exposures = torch.Generator().manual_seed(seed), []
        for e in observe(truth, ROUND, n=3, seed=seed):
            light, photon = predict(truth, e), 3.0 * e.variance
            noise = (e.variance + photon * light.clamp(min=0)).sqrt()
            data = light + noise * torch.randn(light.shape, generator=r)
            exposures.append(replace(e, data=data, photon=photon))
        records.append(gather(exposures, GRID, sky=truth))
    late, early = records
    for left in (late.residual(truth), late.change(early, truth)):
        for negative in (False, True):
            assert left.detect(BAND, 5.0, negative=negative)["snr"].numel() == 0
        fluxes = left.measure(BAND, *at)
        assert float((fluxes.flux / fluxes.error).square().mean()) < 1.6
        # it holds this noise already, so no sky adds it again
        again = left.measure(BAND, *at, sky=replace(truth, mean=0 * truth.mean))
        assert torch.allclose(again.error, fluxes.error)


def test_the_error_of_a_flux_counts_the_error_of_the_blur():
    """It is a share of the light of a bright source, and nothing for a faint one."""
    x, y = torch.tensor([90.2, 230.7, 160.0]), torch.tensor([100.4, 220.0, 60.3])
    f, share = torch.tensor([2.0e3, 1.0e3, 6.0]), 0.02
    truth = blurred(ROUND, x, y, f)
    at = GRID.wcs.pixel_to_world(x.double(), y.double())
    exposures = observe(truth, ROUND, n=3)
    sure = gather(exposures, GRID, sky=truth)
    record = gather(stating(exposures, share), GRID, sky=truth)
    before, after = (r.measure(BAND, *at) for r in (sure, record))
    assert torch.equal(before.flux, after.flux)
    more = (after.error**2 - before.error**2).sqrt() / (f * PITCH**2)
    assert torch.allclose(more[:2], torch.full((2,), share).to(more), rtol=0.03)
    assert float(after.error[2] / before.error[2]) < 1.15
    diagonal = after.covariance.to_dense().diagonal()
    assert torch.allclose(diagonal, after.error**2)

    found, known = (r.detect(BAND, 5.0) for r in (record, sure))
    assert torch.allclose(found["snr"].double(), after.flux / after.error, rtol=0.05)
    for key in ("ra_deg", "dec_deg", "flux"):
        assert torch.equal(found[key], known[key])

    # without a sky, the light is that of the list
    blind = gather(stating(exposures, share), GRID)
    for sky in (truth, None):
        found = blind.measure(BAND, *at, sky=sky)
        assert torch.allclose(found.error, after.error, rtol=0.03)

    # but not at places beyond the edge, where any flux fits
    seen = torch.ones(GRID.shape)
    seen[:, :190] = 0
    half = replace(blind, data=blind.data * seen, weight=blind.weight * seen)
    dark = GRID.wcs.pixel_to_world(*torch.tensor([[177.0, 177], [90, 150]]).double())
    more = [torch.cat(pair) for pair in zip(at, dark, strict=True)]
    alone, beside = (half.measure(BAND, *places).error[1] for places in (at, more))
    assert float(beside / alone) == pytest.approx(1, abs=0.02)


def test_a_blur_that_says_how_wrong_it_is_makes_no_changes():
    """Two dates with one stated blur, and true ones that are 0.7% and 0.2% off it."""
    late, early = gauss(4.62, 4.44, 0.3)[None], gauss(4.40, 4.58, -0.6)[None]
    x, y, f = sources(40, seed=1, low=2.3, dex=1.5)
    # what appears is faint, and as far from the others as a place can be
    gy, gx = torch.meshgrid(torch.arange(60, 260), torch.arange(60, 260), indexing="ij")
    far = torch.hypot(gx[..., None] - x, gy[..., None] - y).amin(-1)
    place = divmod(int(far.argmax()), 200)
    u, v = place[1] + 60.0, place[0] + 60.0
    now = blurred(late, [*x, u], [*y, v], [*f, 12.0])
    new = observe(now, late, n=3, seed=2)
    old = observe(blurred(early, x, y, f), early, n=3, seed=3)
    told = Response(ROUND)
    new, old = ([replace(e, response=told) for e in es] for es in (new, old))
    sky = infer(gather(new + old, GRID), Positive(30))
    sky = replace(sky, variance=(0.1 * sky.mean[:, 0]) ** 2 + 0.05**2)
    sky = infer(gather(new + old, GRID, sky=sky), Around(sky))

    def change(error: float) -> Record:
        a, b = (gather(stating(es, error), GRID, sky=sky) for es in (new, old))
        return a.change(b, sky)

    blind, aware = change(0.0), change(0.01)
    assert blind.misplaced is None
    assert len(blind.detect(BAND, 5.0)["snr"]) > 20
    found = aware.detect(BAND, 5.0)
    assert len(found["snr"]) == 1
    assert len(aware.detect(BAND, 5.0, negative=True)["snr"]) == 0
    a, b = GRID.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
    assert math.hypot(float(a) - u, float(b) - v) < 1.0
    # what is far from bright light loses little
    at = GRID.wcs.pixel_to_world(torch.tensor([u]).double(), torch.tensor([v]).double())
    errors = [float(c.measure(BAND, *at).error) for c in (blind, aware)]
    assert errors[1] < 1.4 * errors[0]
    # and the fluxes of the others agree within their errors
    at = GRID.wcs.pixel_to_world(x.double(), y.double())
    known = aware.measure(BAND, *at)
    assert float((known.flux / known.error).abs().max()) < 4.0


def test_the_errors_of_blurs_stay_with_a_record():
    """When records are added or taken apart by filter."""
    x, y, f = sources(20, low=2.0)
    one = blurred(ROUND, x, y, f)
    red = replace(one, own=("F444W",))
    maps, kernel = (m.repeat(2, 1, 1, 1) for m in (one.mean, one.kernel))
    both = Sky(GRID, (BAND, "F444W"), maps, kernel=kernel)
    blue = stating(observe(one, ROUND, n=2), 0.01)
    exposures = [*blue, *observe(red, ROUND, n=2, band="F444W")]
    left = gather(exposures, GRID, sky=both).residual(both)
    alone = gather(blue, GRID, sky=one).residual(one)
    assert float(left.misplaced[1].abs().max()) == 0.0
    # exposures of one telescope have the error in common, so more of them do not help
    for r in (left, left + left, left + alone, alone + alone):
        assert torch.allclose(r.misplaced[0], alone.misplaced[0])

    # an even sky looks the same through any blur
    even = replace(one, mean=torch.full_like(one.mean, 1e3))
    level = gather(blue, GRID, sky=even).residual(even).misplaced
    assert float(level.max()) < 1e-6
    # a record that was made before blurs could state an error
    record = gather(blue, GRID, sky=one)
    old = replace(record, noise=record.noise[:, :2])
    assert old.residual(one).misplaced is None
    for error in (-0.1, math.inf, math.nan):
        with pytest.raises(ValueError, match="error of a blur"):
            Response(ROUND, error=error)


def test_a_record_knows_the_sky_that_it_was_gathered_about():
    x, y, f = sources(10)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=3)
    whole, first, rest = (gather(i, GRID, sky=truth) for i in (e, e[:1], e[1:]))
    assert torch.equal(whole.about, truth.mean)
    assert torch.equal((first + rest).about, truth.mean)
    assert (first + gather(e[1:], GRID)).about is None
    near = replace(truth, mean=0.9 * truth.mean)
    assert (first + gather(e[1:], GRID, sky=near)).about is None
    assert whole.residual(truth).about is None and gather(e, GRID).about is None


# ------------------------------------------------------------------ calibration
def bend(exposures, gain=1.03, level=0.05, **cards):
    out = []
    for e in exposures:
        wcs = dict(e.wcs)
        for name, shift in cards.items():
            wcs[name] += shift
        data, variance = gain * e.data + level, gain**2 * e.variance
        out.append(replace(e, data=data, variance=variance, wcs=wcs))
    return out


def away(a, b) -> float:
    """Largest distance in arcsec between two pointings, over the corners of the image."""
    u, v = (
        torch.tensor([0.0, 149.0, 0.0, 149.0]),
        torch.tensor([0.0, 0.0, 149.0, 149.0]),
    )
    p, q = (
        torch.stack(
            GRID.wcs.world_to_pixel(
                *WCS(dict(w)).pixel_to_world(u.double(), v.double())
            )
        )
        for w in (a, b)
    )
    return float(torch.hypot(*(p - q)).max()) * PITCH


def test_calibrate_finds_the_shift_gain_and_background():
    x, y, f = sources(80, seed=6)
    truth = blurred(ROUND, x, y, f)
    exposures = observe(truth, ROUND, n=3, noise=0.02)
    bent = bend(exposures, CRVAL2=0.004 / 3600)
    fixed, table = calibrate(bent, truth, reference=True)
    assert torch.allclose(table["gain"], torch.full((3,), 1.03).double(), atol=5e-4)
    level = torch.full((3,), 0.05).double()
    assert torch.allclose(table["background"], level, atol=1e-3)
    assert table["dx_arcsec"].shape == (3,) and int(table["rejected"].sum()) == 0
    for a, b in zip(fixed, exposures, strict=True):
        assert away(a.wcs, b.wcs) < 3e-5  # the header was wrong by 4e-3


def test_exposures_on_their_own_sky_keep_their_mean_gain():
    """A sky that follows some of their noise is a little too faint for all of them."""
    x, y, f = sources(300, seed=6, low=0.5, dex=1.0)
    truth = blurred(ROUND, x, y, f)
    gains = torch.tensor([1.03, 0.98, 1.01, 0.98]).double()
    exposures = [
        replace(e, data=e.data * float(g))
        for e, g in zip(observe(truth, ROUND, n=4, noise=0.2), gains, strict=True)
    ]
    dark = replace(truth, mean=0 * truth.mean, variance=0 * truth.mean[:, 0] + 0.02)
    kept = dict(pointing_error=0.0, background_error=0.0)

    def rounds(count, **more):
        mine = exposures
        for _ in range(count):
            sky = infer(gather(mine, GRID), Around(dark))
            mine, table = calibrate(mine, sky, **kept, **more)
        return mine, table

    _, plain = rounds(1, reference=True)
    mine, own = rounds(1)
    assert float((plain["gain"] - gains).min()) > 5 * float(plain["gain_error"][0])
    assert float(own["gain"].mean()) == pytest.approx(1, abs=1e-12)
    assert float(((own["gain"] - gains) / own["gain_error"]).abs().max()) < 3
    ratio = plain["gain"] / plain["gain"][0]
    assert torch.allclose(own["gain"] / own["gain"][0], ratio, atol=1e-9)
    for e, was, g in zip(mine, exposures, own["gain"].tolist(), strict=True):
        assert torch.allclose(e.data[e.keep], was.data[e.keep] / g, atol=1e-6)
        assert torch.allclose(e.variance, was.variance / g**2, rtol=1e-5)
    # round after round
    level = [
        float(sum(e.data[e.keep].sum() for e in rounds(3, reference=r)[0]))
        for r in (False, True)
    ]
    before = float(sum(e.data[e.keep].sum() for e in exposures))
    assert level[0] == pytest.approx(before, rel=2e-3) and level[1] < 0.95 * before


def test_the_noise_that_a_sky_took_from_an_exposure_has_no_vote():
    """In a nearly empty field it would hold a wrong pointing, and an exposure with more
    noise than it states would seem brighter in every round."""
    truth = blurred(ROUND, *sources(12, seed=1, low=0.8, dex=1.0))
    exposures = observe(truth, ROUND, n=3, noise=0.2, seed=11)
    third = exposures[2]
    light = predict(truth, third)
    wcs = {**third.wcs, "CRVAL2": third.wcs["CRVAL2"] + 0.25 / 3600}
    noisy = replace(third, data=light + 1.1 * (third.data - light), wcs=wcs)
    mine, gain = [*exposures[:2], noisy], 1.0
    for _ in range(3):
        mine, table = calibrate(mine, infer(gather(mine, GRID), Positive()))
        gain = gain * table["gain"]
    assert away(mine[2].wcs, third.wcs) < 0.015
    assert float(((gain - 1) / table["gain_error"]).abs().max()) < 3


def test_calibrate_finds_a_shift_of_many_pixels():
    """Two visits of one deep field disagree by 0.69 arcsec in the archive: eleven pixels."""
    x, y, f = sources(80, seed=6)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=2, noise=0.02)[1:]
    fixed, _ = calibrate(bend(e, gain=1.0, CRVAL2=-0.69 / 3600), truth)
    assert away(fixed[0].wcs, e[0].wcs) < 3e-5


def test_a_moved_image_does_not_turn():
    """At high declination a new CRVAL1 alone turns the image; every corner moves alike here."""
    corners = torch.tensor(
        [[0.0, 2000.0, 0.0, 2000.0], [0.0, 0.0, 2000.0, 2000.0]]
    ).double()
    target = Target(header(RA, 89.0, PITCH, (4000, 4000)))
    wcs = header(RA, 89.0, 0.063, (2001, 2001), angle=17.0)

    def places(w):
        return torch.stack(
            target.wcs.world_to_pixel(*WCS(dict(w)).pixel_to_world(*corners))
        )

    moved = rec._moved(wcs, target, (23.0, -11.0), (2001, 2001))
    step = places(moved) - places(wcs)
    assert torch.allclose(step, torch.tensor([[23.0], [-11.0]]).double(), atol=1e-4)
    alone = wcs | {k: moved[k] for k in ("CRVAL1", "CRVAL2")}
    assert float((places(alone) - places(wcs) - step).abs().max()) > 0.1

    # the same for an alternate description of the image, in arcmin
    other = {k: v for k, v in wcs.items() if k.startswith("NAXIS")}
    for k, v in wcs.items():
        if not k.startswith("NAXIS"):
            other[f"{k}A"] = v * 60 if k[:3] in ("CRV", "CD1", "CD2") else v
    other |= {"CUNIT1A": "arcmin", "CUNIT2A": "arcmin"}
    before = WCS(other, key="A")
    after = rec._moved(before, target, (23.0, -11.0), (2001, 2001))
    assert after.wcs_key == "A"
    before, after = (
        torch.stack(target.wcs.world_to_pixel(*w.pixel_to_world(*corners)))
        for w in (before, after)
    )
    assert torch.allclose(before, places(wcs), atol=1e-6)
    assert torch.allclose(after - before, step, atol=1e-6)


def test_calibrate_keeps_the_pointing_or_knows_it():
    x, y, f = sources(80, seed=6)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=1)[0]

    class Opaque:
        def pixel_to_world(self, u, v):
            return WCS(e.wcs).pixel_to_world(u, v)

    place = Opaque()
    bent = replace(e, data=1.03 * e.data + 0.05, wcs=place)
    (fixed,), table = calibrate([bent], truth, pointing_error=0.0, reference=True)
    assert fixed.wcs is place
    assert float(table["dx_arcsec"]) == float(table["dy_arcsec_error"]) == 0.0
    assert float(table["gain"]) == pytest.approx(1.03, abs=5e-4)
    assert float(table["background"]) == pytest.approx(0.05, abs=1e-3)
    # with everything known, only outliers are looked for
    data = e.data.clone()
    data[70, 80] += 5.0
    kept = dict(pointing_error=0.0, gain_error=0.0, background_error=0.0)
    (fixed,), table = calibrate([replace(e, data=data)], truth, reject=6.0, **kept)
    assert int(table["rejected"]) == int(e.keep[70, 80]) and not fixed.keep[70, 80]
    assert torch.equal(fixed.data, data)

    # what is known before counts by its error, as in a weighted mean
    known = float(calibrate([e], truth)[1]["dy_arcsec_error"])
    moved = replace(e, wcs=e.wcs | {"CRVAL2": e.wcs["CRVAL2"] + 4 * known / 3600})
    _, free = calibrate([moved], truth)
    _, tied = calibrate([moved], truth, pointing_error=known)
    half = float(free["dy_arcsec"]) / 2
    assert abs(half) > known
    assert float(tied["dy_arcsec"]) == pytest.approx(half, rel=0.05)
    assert float(tied["dy_arcsec_error"]) == pytest.approx(known / 2**0.5, rel=0.02)
    # an exposure may say it itself, and each counts by its own
    own = replace(moved, pointing_error=known)
    sure = replace(e, pointing_error=0.0, gain_error=0.0)
    _, table = rec.calibrate([own, sure], truth)
    assert float(table["dy_arcsec"][0]) == pytest.approx(float(tied["dy_arcsec"]))
    assert float(table["dy_arcsec_error"][1]) == float(table["gain_error"][1]) == 0
    with pytest.raises(ValueError, match="how far off"):
        rec.calibrate([e], truth)
    with pytest.raises(ValueError, match="pointing_error"):
        calibrate([e], truth, pointing_error=-1.0)


def moving(size, target, kernel=ROUND, n=25, seed=0):
    """Stars on two dates: the skies, the first places, and the shifts and gains."""
    r = torch.Generator().manual_seed(seed)
    line = torch.linspace(50, N - 50, math.isqrt(n))
    x, y = (
        g.flatten() + torch.rand(n, generator=r) - 0.5
        for g in torch.meshgrid(line, line, indexing="ij")
    )
    f = 10 ** (torch.rand(n, generator=r) * 2 + 1.5)
    dx, dy, more = torch.randn(3, n, generator=r)
    dx, dy, more = size * dx, size * dy, min(size, 0.1) * more
    then = blurred(kernel, x, y, f, target)
    now = blurred(kernel, x + dx, y + dy, f * (1 + more), target)
    ra, dec, ra2, dec2 = (
        c.double()
        for p in ((x, y), (x + dx, y + dy))
        for c in target.wcs.pixel_to_world(*p)
    )
    east = 3600 * (ra2 - ra) * torch.cos(torch.deg2rad(dec))
    return then, now, ra, dec, torch.stack([east, 3600 * (dec2 - dec), more], 1)


def off(found, want):
    """What is wrong in units of the stated errors, with these made independent."""
    root = torch.linalg.cholesky(found.covariance)
    got = torch.stack([found.east_arcsec, found.north_arcsec, found.brighter], 1)
    return torch.linalg.solve_triangular(root, (got - want)[..., None], upper=False)


def share(east, north, want):
    """How much of the shifts is found."""
    found = torch.stack([east, north], 1)
    return float((found * want[:, :2]).sum() / want[:, :2].square().sum())


def test_motion_finds_the_shift_and_the_gain_of_every_star():
    """On a turned grid, through a blur that varies."""
    kernel = VARYING
    turned = Target(header(RA, DEC, PITCH, (N, N), angle=0.6, flip=-1.0))
    then, now, ra, dec, want = moving(0.02, turned, kernel)
    pulls = []
    for seed in range(4):
        exposures = observe(now, kernel, n=6, seed=seed)
        found = gather(exposures, turned, sky=then).motion(BAND, ra, dec, then)
        pulls.append(off(found, want))
    rms = torch.cat(pulls).square().mean(0).sqrt()
    assert float(rms.min()) > 0.8 and float(rms.max()) < 1.25


def test_what_the_sky_does_not_hold_keeps_its_light_and_its_shift():
    """Values that are shared between cells blur it. Through a blur two cells wide, a source
    would lose 2% of its light, and a shift 7% of its length."""
    kernel = gauss(2.2, 2.2)[None]
    then, now, ra, dec, want = moving(0.01, GRID, kernel, n=49)
    exposures = observe(now, kernel, n=32, noise=1e-3, step=0.3)
    there = (
        ra + want[:, 0] / 3600 / torch.cos(torch.deg2rad(dec)),
        dec + want[:, 1] / 3600,
    )
    found, held = (
        gather(exposures, GRID, sky=sky).measure(BAND, *there).flux
        for sky in (None, now)
    )
    assert abs(float((found / held).mean()) - 1) < 0.01
    moved = gather(exposures, GRID, sky=then).motion(BAND, ra, dec, then)
    assert abs(share(moved.east_arcsec, moved.north_arcsec, want) - 1) < 0.02


def test_a_wrong_shape_in_the_sky_does_not_hold_a_bright_star_back():
    """Its photons are most of the noise in its middle. Weights that fall there and stay when
    the star moves would take 2% of its shift here."""
    kernel, wide = gauss(2.2, 2.2)[None], gauss(3.0, 3.0)[None]
    then, now, ra, dec, want = moving(0.1, GRID, kernel, n=49)
    other = moving(0.1, GRID, wide, n=49)[0]
    sky = replace(then, mean=0.9 * then.mean + 0.1 * other.mean)
    found = []
    for seed, s in enumerate((then, now)):
        exposures = observe(s, kernel, n=16, noise=1e-3, seed=seed, step=0.3)
        exposures = [replace(e, photon=1e-5) for e in exposures]
        found += [gather(exposures, GRID, sky=sky).motion(BAND, ra, dec, sky)]
    east, north = (
        getattr(found[1], k) - getattr(found[0], k)
        for k in ("east_arcsec", "north_arcsec")
    )
    assert abs(share(east, north, want) - 1) < 0.01


def test_a_faint_star_does_not_look_brighter_where_the_noise_puts_it():
    """At six times the noise, the shift that fits best would make it so by 3%."""
    line = torch.linspace(40, N - 40, 9)
    x, y = (g.flatten() + 0.3 for g in torch.meshgrid(line, line, indexing="ij"))
    sky = blurred(ROUND, x, y, torch.full_like(x, 2.5))
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    found = [
        gather(observe(sky, ROUND, n=6, seed=i), GRID, sky=sky).motion(
            BAND, ra, dec, sky
        )
        for i in range(16)
    ]
    brighter, error = (
        torch.cat([m.brighter for m in found]),
        torch.cat([m.error[:, 2] for m in found]),
    )
    assert float(error.median()) == pytest.approx(1 / 6, abs=0.02)
    mean, spread = float(brighter.mean()), float(brighter.std()) / len(brighter) ** 0.5
    assert abs(mean) < 3 * spread < 0.02


def test_a_neighbour_that_stays_has_a_motion_of_its_own():
    x, y = torch.tensor([150.2, 157.4]), torch.tensor([160.1, 160.3])
    f, dx = torch.tensor([2000.0, 2000.0]), torch.tensor([0.1, 0.0])
    then, now = blurred(ROUND, x, y, f), blurred(ROUND, x + dx, y, f)
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    record = gather(observe(now, ROUND, n=8), GRID, sky=then)
    found = record.motion(BAND, ra, dec, then)
    east = float(found.east_arcsec[0])
    assert east == pytest.approx(0.1 * PITCH, rel=0.15)
    assert abs(float(found.east_arcsec[1])) < 0.15 * abs(east)


def test_a_sky_that_moved_as_found_has_no_motion_left():
    """Of galaxies that a short date shows with so much noise that it bends the cost as much
    as their light does. Every one gets an answer, and it is where the values cost least."""
    r = torch.Generator().manual_seed(0)
    line = torch.linspace(45, N - 45, 6)
    at = [g.flatten() + 0.3 for g in torch.meshgrid(line, line, indexing="ij")]
    parts = [c[:, None] + 3 * torch.randn(36, 30, generator=r) for c in at]
    light = torch.full((36, 30), 80 / 30)
    ra, dec = GRID.wcs.pixel_to_world(*(c.double() for c in at))
    sky = blurred(ROUND, *(p.flatten() for p in (*parts, light)))
    exposures = observe(sky, ROUND, n=2, noise=0.5, seed=0)
    found = gather(exposures, GRID, sky=sky).motion(BAND, ra, dec, sky)
    assert torch.isfinite(found.error).all()
    there = GRID.wcs.world_to_pixel(
        ra + found.east_arcsec / 3600 / torch.cos(torch.deg2rad(dec)),
        dec + found.north_arcsec / 3600,
    )
    parts = [
        p + (new - c).float()[:, None]
        for p, new, c in zip(parts, there, at, strict=True)
    ]
    light = light * (1 + found.brighter).float()[:, None]
    moved = blurred(ROUND, *(p.flatten() for p in (*parts, light)))
    left = gather(exposures, GRID, sky=moved).motion(BAND, ra, dec, moved)
    left = torch.stack([left.east_arcsec, left.north_arcsec, left.brighter], 1)
    assert float((left / found.error).abs().max()) < 0.3


def test_a_star_at_the_border_of_the_map_stays_where_it_is():
    """No light is known beyond the border, and none that is wrong counts there."""
    near, along = (
        torch.tensor([1.3, 3.2, 5.4, 7.6, 10.3]),
        torch.linspace(60, N - 60, 5),
    )
    x = torch.cat([near, N - 1 - near, along, along])
    y = torch.cat([along, along, near, N - 1 - near])
    sky = blurred(ROUND, x, y, torch.full_like(x, 2000.0))
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    record = gather(observe(sky, ROUND, n=6, size=N + 80), GRID, sky=sky)
    found = record.motion(BAND, ra, dec, sky)
    left = torch.stack([found.east_arcsec, found.north_arcsec, found.brighter], 1)
    assert float((left / found.error).abs().max()) < 4
    assert float(found.error[:, 2].max()) < 0.01


def test_the_motion_of_what_the_data_do_not_show_has_no_error():
    """A star that is too faint, places off the target and without light, and no place."""
    x, y, f = (
        torch.tensor(v) for v in ([160.2, 100.0], [150.1, 100.0], [2000.0, 0.01])
    )
    sky = blurred(ROUND, x, y, f)
    exposures = observe(sky, ROUND, n=6)
    x, y = (
        torch.tensor([160.2, 100.0, -50.0, 2.0]),
        torch.tensor([150.1, 100.0, 9.0, 2.0]),
    )
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    record = gather(exposures, GRID, sky=sky)
    found = record.motion(
        BAND, torch.cat([ra, ra[:1] * math.nan]), torch.cat([dec, dec[:1]]), sky
    )
    assert torch.isfinite(found.error[0]).all()
    assert torch.isinf(found.error[1:]).all()
    assert bool((found.east_arcsec[1:] == 0).all())


def test_the_error_of_a_blur_counts_in_a_motion():
    x, y, f = torch.tensor([160.2]), torch.tensor([150.1]), torch.tensor([2e4])
    sky = blurred(ROUND, x, y, f)
    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    exposures = observe(sky, ROUND, n=6)
    exact, wrong = (
        gather(stating(exposures, e), GRID, sky=sky).motion(BAND, ra, dec, sky).error[0]
        for e in (0.0, 0.01)
    )
    # A hundredth of the light, one Gaussian width times the root of two to the side. The
    # light that is lost beside the star adds a little, and the level takes some.
    side = 0.01 * math.sqrt(2) * 4.5 / math.sqrt(8 * math.log(2)) * PITCH
    assert float(exact[0]) < 0.1 * side
    assert float(wrong[0]) == pytest.approx(side, rel=0.15)
    assert float(wrong[2]) == pytest.approx(0.01, rel=0.15)


def test_the_error_of_a_blur_holds_where_the_middle_of_a_star_is_missing():
    """Light is lost at random about every star, as the law of a wrong blur has it."""
    blur, share = partial(torch.nn.functional.conv2d, padding="same"), 0.02
    then, _, ra, dec, _ = moving(0.0, GRID)
    x, y = GRID.wcs.world_to_pixel(ra, dec)
    at = y.round().long(), x.round().long()
    alone = blurred(ROUND, x, y, torch.ones(25))
    # what a filter loses that is centred on a cell comes from all the cells around
    power = share**2 * rec._misplaced(then.mean[:, 0], ROUND)
    alike = torch.nn.functional.conv2d(ROUND[None], ROUND[None], padding=16)
    gathered = blur(power[None], (alike / alike.max()) ** 2)[0]
    power = power * (power / gathered)[0][at].median()
    light, errors = {True: [], False: []}, {True: [], False: []}
    for seed in range(4):
        r = torch.Generator().manual_seed(seed)
        lost = blur(power.sqrt() * torch.randn(1, 1, N, N, generator=r), ROUND[None])
        seen = replace(then, mean=then.mean + lost)
        exposures = stating(observe(seen, ROUND, n=4, noise=1e-3, seed=seed), share)
        for whole in (True, False):
            if not whole:
                shown = [predict(alone, e).nan_to_num() for e in exposures]
                exposures = [
                    replace(e, mask=e.mask & (v < 0.35 * v.max()))
                    for e, v in zip(exposures, shown, strict=True)
                ]
            found = gather(exposures, GRID, sky=then).motion(BAND, ra, dec, then)
            light[whole].append(found.brighter)
            errors[whole].append(found.error[:, 2])
    for whole in (True, False):
        light[whole], errors[whole] = map(torch.cat, (light[whole], errors[whole]))
        pulls = light[whole] / errors[whole]
        assert float(pulls.square().mean().sqrt()) == pytest.approx(1, abs=0.25)
    assert float(errors[False].median()) > 1.3 * float(errors[True].median())


def test_values_in_doubt_come_back_unless_a_cosmic_ray_hit_them():
    """An archive takes the steep sides of a bright star for cosmic rays."""
    truth = blurred(ROUND, *sources(80, seed=6))
    e = observe(truth, ROUND, n=3)[2]
    light, r = predict(truth, e), torch.Generator().manual_seed(2)
    seen, bright = torch.isfinite(light), light.nan_to_num() > 1.0
    # A true one leaves charge beside the pixel that it hit, too little to show.
    hit = (torch.rand(150, 150, generator=r) < 0.002) & e.keep
    beside = torch.nn.functional.max_pool2d(1.0 * hit[None], 3, 1, 1)[0] > 0
    e = replace(e, data=e.data + 1.9 * hit + 0.1 * beside, doubt=beside | bright)
    usable = replace(e, doubt=None).keep
    assert min(int((usable & seen & m).sum()) for m in (hit, bright, hit & bright)) > 0
    assert int((~seen & e.doubt).sum()) > 0

    # until then they have no part in anything
    assert torch.equal(e.keep, usable & ~e.doubt)
    without = replace(e, doubt=None, mask=e.keep)
    ours, theirs = (gather([i], GRID) for i in (e, without))
    assert torch.equal(ours.data, theirs.data)
    assert torch.equal(ours.weight, theirs.weight)
    (same,), table = calibrate([e], truth)
    _, plain = calibrate([without], truth)
    assert torch.equal(same.keep, e.keep) and torch.equal(same.doubt, e.doubt)
    assert all(torch.equal(table[k], plain[k]) for k in table)

    # What touches a hit, or what this sky does not show, stays in doubt.
    left = {tuple(at) for at in e.doubt.nonzero().tolist()}
    edge = {tuple(at) for at in (e.doubt & usable & (hit | ~seen)).nonzero().tolist()}
    stay = set(edge)
    while edge:
        near = {(a + i, b + j) for a, b in edge for i in (-1, 0, 1) for j in (-1, 0, 1)}
        edge = (near & left) - stay
        stay |= edge
    (fixed,), table = calibrate([e], truth, reject=5.0)
    assert {tuple(at) for at in fixed.doubt.nonzero().tolist()} == stay
    assert torch.equal(fixed.keep, usable & ~fixed.doubt) and not int(table["rejected"])
    back = e.doubt & fixed.keep
    assert int(back.sum()) > 500 and not bool((back & beside).any())
    # the middles of the stars tell the pointing and the gain
    _, best = calibrate([replace(e, doubt=None, mask=fixed.keep)], truth)
    for k in ("dx_arcsec", "dy_arcsec", "gain", "background"):
        assert abs(float(table[k] - best[k])) < 0.1 * float(best[f"{k}_error"])
    assert 10 * float(table["dx_arcsec_error"]) < float(plain["dx_arcsec_error"])
    with pytest.raises(TypeError, match="doubt"):
        replace(e, doubt=e.doubt.float())
    with pytest.raises(ValueError, match="doubt"):
        replace(e, doubt=e.doubt[1:])


def test_a_star_that_the_sky_shows_too_bright_was_not_hit():
    """Without the values around its middle, a sky can be wrong there by many times the
    error that it states. But a cosmic ray takes no light away."""
    x, y, f = (torch.tensor([v]) for v in (160.3, 150.6, 2e3))
    truth, wrong = (blurred(ROUND, a, y, f) for a in (x, x + 0.3))
    e = observe(truth, ROUND, n=1)[0]
    e = replace(e, mask=None)
    light, shown = (predict(s, e) for s in (truth, wrong))
    for less in (True, False):
        side = light - shown
        side = (side < -1.0) if less else (side > 1.0)
        assert int(side.sum()) > 5
        kept = dict(pointing_error=0.0, gain_error=0.0, background_error=0.0)
        (fixed,), table = calibrate(
            [replace(e, mask=side | (light < 1e-3), doubt=side)],
            wrong,
            reject=5.0,
            **kept,
        )
        assert bool(fixed.keep[side].all()) == less
        assert bool(fixed.doubt[side].all()) != less
        assert int(table["rejected"]) == 0


def lopsided(dx: float, dy: float, wider: float = 1.0) -> torch.Tensor:
    """A blur with light on one side."""
    o = torch.arange(-17, 18).double() / wider
    y, x = torch.meshgrid(o, o, indexing="ij")
    side = torch.exp(-((x - dx) ** 2 + (y - dy) ** 2) / 9)
    g = torch.exp(-(x**2 + y**2) / 7) + 0.35 * side
    return (g / g.sum()).float()


KNOWN = dict(pointing_error=0.0, gain_error=0.0, background_error=0.0)


@pytest.fixture(scope="module")
def new_star():
    """A sky, exposures of a date with one more star, thousands of times brighter than the
    noise, and the light in them.

    Every other exposure has the light of its blur on the other side, and all blurs are a
    hundredth wider than they say. Two exposures hold the values around the star in
    doubt."""
    told, true = (
        torch.stack([lopsided(4, 1, w), lopsided(-3, 3, w)]) for w in (1.0, 1.01)
    )
    x, y, f = sources(80, seed=6)
    far = torch.hypot(x - 160, y - 150) > 14
    star = (160.3, 150.6, 2e4)
    all_of_them = [
        torch.cat([v[far], torch.tensor([of])]) for v, of in zip((x, y, f), star)
    ]
    there = blurred(told, x[far], y[far], f[far])
    now = replace(blurred(true, *all_of_them), kernel=None)
    r, exposures, lights = torch.Generator().manual_seed(3), [], []
    for i, e in enumerate(observe(blurred(ROUND, x, y, f), ROUND, n=6)):
        blur, photon = Response(told, torch.eye(2)[i % 2], error=0.01), 0.002
        light = predict(now, replace(e, response=blur)).nan_to_num()
        noise = (e.variance + photon * light.clamp(min=0)).sqrt()
        data = light + noise * torch.randn(light.shape, generator=r)
        side = (light - 0.3 * light.max()).abs()
        e.mask.view(-1)[[int(light.argmax()), int(side.argmin())]] = True
        lights.append(light)
        doubt = (light > 1) & (i in (1, 4))
        exposures.append(
            replace(e, data=data, response=blur, photon=photon, doubt=doubt)
        )
    assert float(lights[0].max() / exposures[0].variance.max().sqrt()) > 5e3
    return there, exposures, lights


def test_cosmic_rays_are_found_on_a_new_source_and_beside_it(new_star):
    """Its own light stays: the other exposures of the date show it too, each through its own
    blur."""
    there, exposures, lights = new_star
    r, peak = torch.Generator().manual_seed(5), float(lights[0].max())
    hits, masks = [torch.zeros_like(v) for v in lights], [e.mask + 0 for e in exposures]
    # on places without light around them, where a wrong blur explains nothing. Off the sky
    # the light is exactly zero
    for e, hit, light in zip(exposures, hits, lights, strict=True):
        dark = F.max_pool2d(light[None], 9, 1, 4)[0] < 0.01
        free = torch.nonzero((e.keep & (light != 0) & dark).view(-1))[:, 0]
        free = free[torch.randperm(len(free), generator=r)[:9]]
        hit.view(-1)[free] = 10 * e.variance.view(-1)[free].sqrt()
    # on the middle of the star and on its side, and dead pixels there, which look like the
    # sky without the star
    at = [(v - share * v.max()).abs().argmin() for v in lights for share in (1.0, 0.3)]
    hits[0].view(-1)[at[0]] = hits[2].view(-1)[at[5]] = 0.1 * peak
    for i, one in ((3, at[6]), (5, at[11])):
        hits[i].view(-1)[one] = -exposures[i].data.view(-1)[one]
    # two at one place of the sky
    at = torch.tensor([[90.0], [61.0]], dtype=torch.float64)
    at = WCS(exposures[0].wcs).pixel_to_world(*at)
    for i, bright in ((2, 3.0), (5, 2.0)):
        u, v = (int(t.round()) for t in WCS(exposures[i].wcs).world_to_pixel(*at))
        hits[i][v, u], masks[i][v, u] = bright, True
    struck = [
        replace(e, data=e.data + hit, mask=mask > 0)
        for e, hit, mask in zip(exposures, hits, masks, strict=True)
    ]
    out, table = calibrate(struck, there, reject=5.0, **KNOWN)
    for a, e, hit in zip(out, struck, hits, strict=True):
        assert torch.equal(e.keep & ~a.keep, hit != 0)
    assert table["rejected"].tolist() == [int((hit != 0).sum()) for hit in hits]


def test_a_cosmic_ray_that_the_sky_follows_is_found():
    """A sky of few exposures shows a part of it, and states a large error just there."""
    truth = blurred(ROUND, *sources(80, seed=6))
    exposures = observe(truth, ROUND, n=5)
    data, at = exposures[0].data.clone(), (90, 61)
    data[at] += 10.0
    struck = [replace(exposures[0], data=data, mask=None), *exposures[1:]]
    u, v = (torch.tensor([t]).double() for t in at[::-1])
    x, y = GRID.wcs.world_to_pixel(*WCS(exposures[0].wcs).pixel_to_world(u, v))
    ghost = blurred(ROUND, x, y, torch.tensor([2.0 / float(ROUND.max())]))
    sky = replace(
        truth,
        mean=truth.mean + ghost.mean,
        variance=(1.5 * ghost.mean[:, 0]) ** 2 + 1e-6,
    )
    pull = (struck[0].data - predict(sky, struck[0]))[at] / 3.0
    assert 2 < float(pull) < 5
    out, table = calibrate(struck, sky, reject=6.0, **KNOWN)
    assert table["rejected"].tolist() == [1, 0, 0, 0, 0] and not out[0].keep[at]


@pytest.fixture(scope="module")
def faint_light():
    """A sky, five exposures of it, and false light for three of them, in units of the noise
    of a value and never above three: the trail of a satellite, ten pixels of a cosmic ray,
    and three dark columns."""
    there = blurred(ROUND, *sources(80, seed=6))
    exposures = observe(there, ROUND, n=5, seed=2)
    v, u = torch.meshgrid(torch.arange(150), torch.arange(150), indexing="ij")
    way = (u - 0.4 * v - 40) / math.hypot(1, 0.4)
    trail = 2.0 * torch.exp(-(way**2) / 50)
    ray = 3.0 * (((v - 70).abs() < 1) | ((v - 71).abs() < 1)) * ((u - 100).abs() < 3)
    column = -1.5 * ((u - 60).abs() < 2)
    return there, exposures, [trail, ray.double(), column.double()]


def spoilt(exposures, false) -> list[Exposure]:
    """The same with light given in units of the noise in the first of them."""
    out = [
        replace(e, data=e.data + (light * e.variance.sqrt()).float())
        for e, light in zip(exposures, false)
    ]
    return [*out, *exposures[len(out) :]]


def test_values_that_are_wrong_only_together_are_found(faint_light):
    there, exposures, false = faint_light
    _, table = calibrate(exposures, there, reject=5.0, **KNOWN)
    assert int(table["rejected"].sum()) == 0
    struck = spoilt(exposures, false)
    out, table = calibrate(struck, there, reject=5.0, **KNOWN)
    lost = [e.keep & ~a.keep for e, a in zip(exposures, out, strict=True)]
    assert table["rejected"].tolist() == [int(m.sum()) for m in lost]
    for e, m, light in zip(exposures, lost, false):
        seen = e.keep & ~torch.isnan(predict(there, e))
        assert float(m[seen & (light.abs() > 1.4)].float().mean()) > 0.9
        assert float(m[seen & (light.abs() < 0.05)].float().mean()) < 0.05
    assert int(lost[3].sum()) + int(lost[4].sum()) == 0
    # and all exposures together show none of it, though they did before
    most = []
    for e in (struck, out):
        image, variance = gather(e, GRID).residual(there).coadd(BAND, 16 * PITCH)
        most.append(float((image / variance.sqrt()).nan_to_num().abs().max()))
    assert most[0] > 9 and most[1] < 4


def test_of_two_exposures_the_one_with_more_light_is_wrong(faint_light):
    there, exposures, false = faint_light
    out, _ = calibrate(spoilt(exposures[:2], false[:1]), there, reject=5.0, **KNOWN)
    lost = [e.keep & ~a.keep for e, a in zip(exposures, out)]
    both = ~torch.isnan(predict(there, exposures[0])) & exposures[0].keep
    assert float(lost[0][both & (false[0] > 1.7)].float().mean()) > 0.7
    assert int(lost[1].sum()) == 0


def test_light_that_differs_in_every_exposure_stays(faint_light):
    """So do the rays in the halo of a very bright star, here on half of the detector. No
    exposure is the odd one out there. On the other half, the trail of a satellite is."""
    there, _, (trail, *_) = faint_light
    n = 3
    exposures = observe(there, ROUND, n=n, seed=2)
    r = torch.Generator().manual_seed(4)
    halo = (torch.arange(150) < 75)[:, None].expand(150, 150)
    rays = torch.randn(n, 1, 19, 19, generator=r, dtype=torch.float64)
    false = halo * F.interpolate(rays, 150, mode="bicubic")[:, 0]
    false[0] += trail
    out, _ = calibrate(spoilt(exposures, false), there, reject=5.0, **KNOWN)
    lost = [e.keep & ~a.keep for e, a in zip(exposures, out, strict=True)]
    seen = exposures[0].keep & ~torch.isnan(predict(there, exposures[0]))
    assert float(lost[0][seen & ~halo & (trail > 1.4)].float().mean()) > 0.9
    kept = [1 - float(m[halo].float().mean()) for m in lost[1:]]
    # half of it would go if the scatter of the others did not count
    assert min(kept) > 0.75 and sum(kept) / len(kept) > 0.9
    assert max(float(m[~halo].float().mean()) for m in lost[1:]) < 0.02


def test_a_blur_that_says_how_wrong_it_is_keeps_the_middle_of_a_star():
    """On a bright star a blur 1% too wide is wrong by hundreds of times the noise."""
    x, y, f = (torch.tensor([v]) for v in (160.3, 150.6, 2e4))
    truth, wide = (blurred(gauss(w, w)[None], x, y, f) for w in (4.5, 4.545))
    sky = replace(wide, kernel=None)
    e = observe(truth, ROUND, n=1)[0]
    light = predict(truth, e)
    # a cosmic ray on the side of the star, as bright as a tenth of its middle
    side = (light - 0.3 * light.max()).abs().argmin()
    data = e.data.clone()
    data.view(-1)[side] += 0.1 * light.max()
    e = replace(e, data=data, mask=torch.ones_like(e.keep))
    out = []
    for error in (0.0, 0.01):
        (fixed,), table = calibrate(stating([e], error), sky, reject=5.0)
        assert not fixed.keep.view(-1)[side]
        out.append(int(table["rejected"]))
    assert out[0] > 20 and out[1] == 1


def test_single_values_beside_a_star_do_not_pull_the_pointing():
    """The sky knows its stars to a third of their light only and has each a little out of
    place. Splines through such a variance swing below zero beside a star. Values there
    seemed to have no noise, and moved the pointing to and fro without end."""
    r, (x, y, f) = torch.Generator().manual_seed(4), sources(40, seed=4, low=3.0)
    dx, dy = 0.05 * torch.randn(2, 40, generator=r)
    truth, wrong = (blurred(ROUND, *at, f) for at in ((x, y), (x + dx, y + dy)))
    sky = replace(wrong, variance=(0.3 * wrong.mean[:, 0]) ** 2 + 0.005**2)
    _, table = calibrate(observe(truth, ROUND, n=3), sky)
    # The mean of the forty stars is wrong by 0.011 cells, or 3.4e-4 arcsec.
    assert float(torch.hypot(table["dx_arcsec"], table["dy_arcsec"]).max()) < 7e-4


def with_a_star(kernel, flux, *places):
    """Skies of the same sources with one more star, at each of some places in turn."""
    x, y, f = sources(80, seed=6)
    far = torch.hypot(x - 160, y - 150) > 20  # none of them shares a patch with it
    x, y, f = x[far], y[far], torch.cat([f[far], torch.tensor([flux])])
    return [
        blurred(kernel, torch.cat([x, u]), torch.cat([y, v]), f)
        for u, v in torch.tensor(places)[..., None]
    ]


def test_the_glow_of_a_bright_star_does_not_take_an_exposure_with_it():
    """It fills many patches of the sky, and all of them say that it moved and is brighter.
    The exposure is what the sources everywhere else agree on."""
    plain = blurred(ROUND, *sources(80, seed=6, low=2.0))
    y, x = torch.meshgrid(*map(torch.arange, plain.target.shape), indexing="ij")

    def glow(at_x, at_y, light):
        far = (x - at_x) ** 2 + (y - at_y) ** 2
        return replace(plain, mean=plain.mean + light * (1 + far / 100) ** -1.5)

    there, now = glow(-4.0, 150.0, 300.0), glow(-3.5, 149.6, 315.0)
    _, table = calibrate(
        [unsure_of_its_blur(e) for e in observe(now, ROUND, n=4)],
        there,
        motion_error=0.01,
        reference=True,
    )
    for name, true in (("dx_arcsec", 0), ("dy_arcsec", 0), ("gain", 1)):
        away, error = table[name] - true, table[f"{name}_error"]
        assert float((away / error).abs().max()) < 4
        assert float(error.max()) < (0.01 if name == "gain" else 0.06 * PITCH)


def unsure_of_its_blur(e):
    """The same exposure, with a blur that gets 1% of the light of a source wrong."""
    return replace(e, response=replace(e.response, error=0.01))


def test_a_bright_star_that_moved_does_not_take_the_pointing_with_it():
    """It has more light than all others together."""
    step = 1.6, -1.2
    places = (160.3, 150.6), (160.3 + step[0], 150.6 + step[1])
    there, now = with_a_star(ROUND, 5e4, *places)
    exposures = observe(now, ROUND, n=4)
    taken, held = (
        calibrate(exposures, there, motion_error=error)[1] for error in (0.0, 0.01)
    )
    for k, went in zip(("dx_arcsec", "dy_arcsec"), step, strict=True):
        assert float(taken[k].abs().min()) > 0.2 * abs(went) * PITCH
        assert float(held[k].abs().max()) < 0.02 * PITCH
        assert float((held[k] / held[f"{k}_error"]).abs().max()) < 4
    # nor do its values pass for cosmic rays, though no other exposure speaks for them
    taken, held = (
        calibrate(exposures[:1], there, motion_error=error, reject=5.0)[1]
        for error in (0.0, 0.01)
    )
    assert int(taken["rejected"]) > 5 and int(held["rejected"]) == 0


def test_a_fit_ends_where_the_values_cost_least(monkeypatch):
    """One star has more light than all others together. It is brighter than in the sky, and
    nothing allows for that. The least cost lies between what it says and what the others
    say. Steps that trust the weights of its values creep there."""
    # faint light has a vote here too, as it has in the cost below
    monkeypatch.setattr(rec, "_clear", lambda light, *_: torch.ones_like(light) > 0)
    (there,), (now,) = (
        with_a_star(ROUND, light, (160.3, 150.6)) for light in (5e4, 6.5e4)
    )
    names = ("dx_arcsec", "dy_arcsec", "gain", "background")
    for e in observe(now, ROUND, n=4, size=90):  # all of them within the sky
        (fixed,), table = calibrate([e], there, motion_error=0.0, reference=True)
        dx, dy, gain, level = (float(table[f"{k}_error"][0]) for k in names)

        def light(east, north, e=fixed):
            wcs = dict(e.wcs)
            wcs["CRVAL1"] += east / 3600 / math.cos(math.radians(DEC))
            wcs["CRVAL2"] += north / 3600
            return predict(there, replace(e, wcs=wcs)).double()

        here = light(0, 0)
        # each number in turn goes one standard deviation up and down
        others = [light(s * dx, 0) for s in (-1, 1)]
        others += [light(0, s * dy) for s in (-1, 1)]
        others += [here * (1 + s * gain) for s in (-1, 1)]
        others += [here + s * level for s in (-1, 1)]
        every = torch.stack([here, *others])
        on = fixed.mask & torch.isfinite(every).all(0)
        far = ((fixed.data - every) / fixed.variance.sqrt())[:, on].abs()
        cost = torch.where(far < 4, far**2 / 2, 4 * far - 8).sum(1)
        assert float((cost[1:] - cost[0]).min()) > -0.1


@pytest.mark.parametrize("seed", [58, 246])
def test_the_shifts_settle_in_hard_scenes(seed):
    """Of a few stars, some have a companion close by, a third moved, and a third changed by
    up to ten times. The sky is not sure of its light. In these scenes a fit went to and fro
    without end that did not add up its cost."""
    r = torch.Generator().manual_seed(seed)

    def draw(n):
        return torch.rand(n, generator=r)

    width = (2.6, 3.3, 4.5)[int(draw(1) * 3)]
    n = 3 + int(draw(1) * 10)
    x, y, f = draw(n) * 120 + 95, draw(n) * 120 + 95, 10 ** (draw(n) * 2.5 + 1)
    k = int(draw(1) * 3)
    x = torch.cat([x, x[:k] + 8 * (draw(k) - 0.5)])
    y = torch.cat([y, y[:k] + 8 * (draw(k) - 0.5)])
    f = torch.cat([f, f[:k] * 10 ** (draw(k) - 0.7)])
    n, changed = len(f), draw(len(f)) < 0.35
    new = torch.where(changed, f * 10 ** (2 * draw(n) - 1), f)
    moved = 3 * (draw(n) < 0.35)
    dx, dy = moved * (draw(n) - 0.5), moved * (draw(n) - 0.5)
    sigma = float(10 ** (2 * draw(1) - 3))
    kernel = gauss(width, width)[None]
    there, now = blurred(kernel, x, y, f), blurred(kernel, x + dx, y + dy, new)
    there = replace(there, variance=torch.full_like(there.mean[:, 0], sigma**2))
    noise = float(10 ** (1.3 * draw(1) - 1.6))
    (e,) = observe(now, kernel, n=1, seed=seed, size=90, noise=noise)
    _, table = calibrate(
        [unsure_of_its_blur(e)],
        there,
        pointing_error=0.02,
        gain_error=0.02,
        motion_error=0.01,
        reference=True,
    )
    for name, true in (("dx_arcsec", 0), ("dy_arcsec", 0), ("gain", 1)):
        assert float(((table[name] - true) / table[f"{name}_error"]).abs()) < 5


def test_a_few_values_that_are_far_too_bright_do_not_stop_a_fit_and_do_not_stay():
    """At the edge of a star two values are left, far brighter than the sky has them. A gain of
    their own explains that, and then a small shift changes them a lot. The fit went on to
    refuse all steps that it tried. With a shift of their own they left the sky, and nobody
    judged them. With a gain far above, the fit lost what its patches tell to rounding."""
    kernel = gauss(3.3, 3.3)[None]
    there = blurred(kernel, [111.0], [115.0], [1000.0])
    there = replace(there, variance=torch.full_like(there.mean[:, 0], 1e-4))
    pair = observe(there, kernel, n=2, size=48)
    pair = [replace(e, response=Response(kernel, error=0.01)) for e in pair]
    known = {"pointing_error": 0.02, "gain_error": 0.0, "reject": 5}
    for times, motion in ((100, 0.0), (1e4, 0.01), (1e5, 0.01)):
        data, mask = pair[0].data.clone(), pair[0].mask.clone()
        mask[:16, :15] = False
        mask[3, 2:4] = True
        data[3, 2:4] = times * predict(there, pair[0])[3, 2:4]
        hit = replace(pair[0], data=data, mask=mask)
        fixed, table = calibrate([hit, pair[1]], there, motion_error=motion, **known)
        assert (
            float(table["dx_arcsec"].abs().maximum(table["dy_arcsec"].abs())[0]) < 0.12
        )
        assert not fixed[0].keep[3, 2]


def test_calibrate_moves_a_distorted_wcs_and_any_other_pointing():
    x, y, f = sources(80, seed=6)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=1)[0]
    cards = {"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP"}
    cards |= {"A_ORDER": 2, "B_ORDER": 2, "A_2_0": 1e-5, "B_1_1": -2e-5}
    e = replace(e, wcs=e.wcs | cards)
    e = replace(e, data=predict(truth, e))
    bent = replace(e, wcs=e.wcs | {"CRVAL2": e.wcs["CRVAL2"] + 0.01 / 3600})
    as_header, _ = calibrate([bent], truth)
    as_wcs, _ = calibrate([replace(bent, wcs=WCS(bent.wcs))], truth)
    assert away(as_header[0].wcs, e.wcs) < 2e-5
    assert isinstance(as_wcs[0].wcs, WCS)
    assert away(as_wcs[0].wcs.to_header(include_naxis=True), e.wcs) < 2e-5

    fixed, table = calibrate([replace(bent, wcs=Opaque(bent.wcs))], truth)
    u, v = torch.tensor([[0.0, 0.0, 140.0], [0.0, 140.0, 140.0]]).double()
    for mine, want in zip(
        fixed[0].wcs.pixel_to_world(u, v), WCS(e.wcs).pixel_to_world(u, v), strict=True
    ):
        assert float((mine - want).abs().max()) * 3600 < 2e-5
    # and it can be moved again
    again, now = calibrate(fixed, truth)
    assert abs(float(table["dy_arcsec"])) == pytest.approx(0.01, rel=0.01)
    assert abs(float(now["dy_arcsec"])) < 2e-5
    assert torch.allclose(predict(truth, again[0]), e.data, atol=1e-4, equal_nan=True)


def test_calibrate_refuses_an_empty_sky():
    x, y, f = sources(5)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=1)
    with pytest.raises(ValueError, match="nothing to calibrate"):
        calibrate(e, replace(truth, mean=0 * truth.mean))


# ------------------------------------------------------------------ other uses and devices
def test_plan_takes_exposures():
    x, y, f = sources(5)
    e = observe(blurred(ROUND, x, y, f), ROUND, n=3)
    target = plan(e, pixel_scale_arcsec=PITCH)
    record = gather(e, target)
    used = float((record.weight * 1.0).sum())
    total = sum(float((1 / i.variance[i.keep]).sum()) for i in e)
    assert used == pytest.approx(total, rel=1e-3)  # every value is on the planned grid


# ------------------------------------------------------------- noise that exposures share
FAINT = {"seed": 6, "low": 0.5, "dex": 1.5}
APART = {"step": 10.0, "turn": 0.0}  # neighbours look 6 pixels apart


def shared(exposures, size: float = 0.05, seed: int = 9, told: bool = True):
    """The same exposures with one pattern on their pixels, of standard deviation ``size``.
    Their variance counts it if ``told``."""
    r = torch.Generator().manual_seed(seed)
    pattern = size * torch.randn(exposures[0].data.shape, generator=r)
    return [
        replace(e, data=e.data + pattern, variance=e.variance + told * size**2)
        for e in exposures
    ]


def scatter(exposures, sky) -> tuple[float, float]:
    """Mean square of what a sky leaves over the stated variance; mean stated variance."""
    square, variance = [], []
    for e in exposures:
        left = e.data - predict(sky, e)
        keep = e.keep & torch.isfinite(left)
        square.append((left[keep] ** 2 / e.variance[keep]).mean())
        variance.append(e.variance[keep].mean())
    return float(torch.stack(square).mean()), float(torch.stack(variance).mean())


def test_whiten_takes_out_what_exposures_share(told=False):
    truth = blurred(ROUND, *sources(**FAINT))
    plain = observe(truth, ROUND, n=6, **APART)
    fixed, share = whiten(shared(plain, told=told), truth)
    part = 0.05**2 / (0.05**2 + 0.05**2 / math.log(2))  # of the mean variance
    assert torch.allclose(share, torch.tensor(part), atol=0.04)
    seen, stated = scatter(fixed, truth)
    assert seen == pytest.approx(1, abs=0.04)
    # What is left of the pattern if five exposures tell it.
    best = scatter(plain, truth)[1] + 0.05**2 / (1 + 5 * part / (1 - part))
    assert stated == pytest.approx(best, rel=0.04)
    assert stated < 0.75 * scatter(shared(plain), truth)[1]


def test_whiten_knows_that_a_sky_follows_the_noise_of_its_own_exposures():
    """What a sky leaves in the exposures that it was fitted to scatters less than their
    noise, 13% in variance here, and less than their noise and the sky's variance together."""
    exposures = observe(blurred(ROUND, *sources(**FAINT)), ROUND, n=3, **APART)
    sky = infer(gather(exposures, GRID), Positive(30))
    sky = replace(sky, variance=(0.1 * sky.mean[:, 0]) ** 2 + 0.05**2)
    sky = infer(gather(exposures, GRID, sky=sky), Around(sky))
    fixed, _ = whiten(exposures, sky)
    more = [
        float((f.variance / e.variance)[e.keep & f.keep].median())
        for f, e in zip(fixed, exposures, strict=True)
    ]
    assert sum(more) / len(more) == pytest.approx(1, abs=0.05)


def test_exposures_at_one_place_state_the_noise_of_their_sum(places=2):
    """What they share cannot be told from light. It stays in, and counts once in their
    sum, not as if it averaged away. Exposures of another place tell a part of it."""
    truth = blurred(ROUND, *sources(**FAINT))
    plain = []
    for k in range(places):
        wcs = observe(truth, ROUND, n=k + 1, **APART)[k].wcs
        for e in observe(truth, ROUND, n=4, seed=k + 1, step=0.0, turn=0.0):
            noise, moved = e.data - predict(truth, e), replace(e, wcs=wcs)
            plain.append(replace(moved, data=predict(truth, moved) + noise))
    exposures = shared(plain)
    fixed, share = whiten(exposures, truth)
    part = 0.05**2 / (0.05**2 + 0.05**2 / math.log(2))
    assert torch.allclose(share, torch.tensor(part), atol=0.05)

    def of_the_sum(some) -> float:
        """Mean square of the weighted mean of what the sky leaves, over its variance."""
        weight = torch.stack([e.keep / e.variance for e in some])
        left = torch.stack([(e.data - predict(truth, e)).nan_to_num() for e in some])
        total = weight.sum(0)
        seen = (weight * left).sum(0) ** 2 / total.clamp(min=1e-9)
        return float(seen[total > 0].mean())

    for k in range(places):
        some = slice(4 * k, 4 * k + 4)
        assert of_the_sum(exposures[some]) > 1.8
        assert of_the_sum(fixed[some]) == pytest.approx(1, abs=0.07)
    change = fixed[0].data - exposures[0].data
    assert bool((change[fixed[0].keep] == 0).all()) == (places == 1)


def test_whiten_tells_the_pattern_from_the_noise_of_photons():
    """Light that more than doubles the noise does not change the share of the pattern in
    the noise that the exposures state."""
    faint, photon = blurred(ROUND, *sources(**FAINT)), 0.008
    truth = replace(faint, mean=faint.mean + 1.0)
    dark = shared(observe(truth, ROUND, n=6, **APART))
    r = torch.Generator().manual_seed(4)
    exposures, added = [], []
    for e in dark:
        added.append(photon * predict(truth, e).nan_to_num().clamp(min=0))
        noise = added[-1].sqrt() * torch.randn(e.data.shape, generator=r)
        exposures.append(replace(e, data=e.data + noise, photon=photon))
    (_, plain), (fixed, share) = whiten(dark, truth), whiten(exposures, truth)
    assert float(share.mean()) == pytest.approx(float(plain.mean()), abs=0.03)
    for e, more in zip(fixed, added, strict=True):
        left = (e.data - predict(truth, e))[e.keep]
        own = left.square().mean() - more[e.keep].mean()
        assert float(e.variance[e.keep].mean() / own) == pytest.approx(1, abs=0.1)


def test_whiten_leaves_alone_what_is_not_shared():
    """Three exposures of one detector, three of another, and two without a pattern."""
    truth = blurred(ROUND, *sources(**FAINT))
    plain = observe(truth, ROUND, n=8, **APART)
    mixed = shared(plain[:3]) + shared(plain[3:6], seed=10) + plain[6:]
    fixed, share = whiten(mixed, truth)
    kind = torch.tensor([0, 0, 0, 1, 1, 1, 2, 3])
    assert float(share[kind[:, None] != kind].abs().max()) < 0.04
    for some in (slice(0, 3), slice(3, 6)):
        (_, before), (seen, after) = (scatter(es[some], truth) for es in (mixed, fixed))
        assert after < 0.85 * before and seen == pytest.approx(1, abs=0.05)
    for a, b in zip(fixed[6:], plain[6:], strict=True):
        change = (a.data - b.data)[b.keep] / b.variance[b.keep].sqrt()
        assert float(change.std()) < 0.05
        assert float((a.variance / b.variance).median()) == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("cells", [1, 5])
def test_whiten_takes_a_blur_of_a_few_cells(cells):
    kernel = torch.full((1, cells, cells), cells**-2.0)
    dark = Sky(GRID, (BAND,), torch.zeros(1, 1, N, N), kernel=kernel[None])
    plain = observe(dark, kernel, n=2)
    for a, b in zip(whiten(plain, dark)[0], plain, strict=True):
        assert float((a.variance / b.variance).median()) == pytest.approx(1, abs=0.05)


def stripes(rows: int, columns: int, seed: int, *spread: float) -> torch.Tensor:
    """Levels for whole rows, for the halves of each, and so on, with these standard
    deviations."""
    r = torch.Generator().manual_seed(seed)
    size, total = 2 ** math.ceil(math.log2(columns)), 0
    for k, one in enumerate(spread):
        level = one * torch.randn(rows, 2**k, generator=r)
        total = total + level.repeat_interleave(size // 2**k, 1)[:, :columns]
    return total


def test_the_rest_of_a_row_tells_its_noise():
    """The same as the mean of a normal distribution whose values outside of the pixel's
    own block are known, by linear algebra."""
    r = torch.Generator().manual_seed(0)
    left = torch.randn(2, 53, generator=r).double()
    weight = 1.3 * (torch.rand(2, 53, generator=r) > 0.2).double()
    spread, at = [0.02, 0.0, 0.03, 0.0, 0.01, 0.05], torch.arange(53)
    for first in (0, 2, 5, 6):
        both, wide = (
            sum(
                v * (at[:, None] // 2**k == at // 2**k).double()
                for k, v in enumerate(spread, 1)
                if k > least
            )
            + torch.zeros(53, 53, dtype=torch.float64)
            for least in (0, first)
        )
        told = rec._by_the_rest(left, weight, spread, first)
        for row, x in itertools.product(range(2), range(0, 53, 4)):
            on = (weight[row] > 0) & (at // 2**first != x // 2**first)
            known = both[on][:, on] + torch.eye(int(on.sum())).double() / 1.3
            want = wide[x, on] @ torch.linalg.solve(known, left[row, on])
            assert float(told[row, x]) == pytest.approx(float(want), abs=1e-12)


def test_whiten_takes_out_what_rows_and_columns_share():
    """Levels of the rows and of their halves, and of the columns, with 9, 4 and 4% of the
    variance of a value. The scatter of a level tells how much of it to take. The detectors
    have two shapes."""
    truth = blurred(ROUND, *sources(**FAINT))
    plain = [observe(truth, ROUND, n=1, size=n, seed=n, **APART)[0] for n in (200, 193)]
    sigma = 0.05 * math.sqrt(1.5)
    exposures = []
    for k, e in enumerate(plain):
        n = len(e.data)
        more = stripes(n, n, 2 * k, 0.3, 0.2) + stripes(n, n, 2 * k + 1, 0.2).T
        exposures.append(replace(e, data=e.data + sigma * more))
    (fixed, share), (calm, _) = whiten(exposures, truth), whiten(plain, truth)
    assert float(share.abs().max()) < 0.02
    for f, c, e, p in zip(fixed, calm, exposures, plain, strict=True):
        there = torch.isfinite(predict(truth, e)) & e.keep
        before, after = (float((m.data - p.data)[there].var()) for m in (e, f))
        assert after < 0.25 * before  # 17% of the variance of a value come down to 4%
        # Nothing is taken where nothing is shared.
        assert torch.equal(c.data[there], p.data[there])


def test_whiten_does_not_take_a_source_for_the_noise_of_its_row():
    """Sources that the sky lacks, each 15 times its error, keep their light."""
    truth, r = blurred(ROUND, *sources(**FAINT)), torch.Generator().manual_seed(3)
    x, y = torch.rand(2, 60, generator=r) * 200 + 60
    more = blurred(ROUND, x, y, torch.full((60,), 10.0))
    exposures = []
    for k, e in enumerate(observe(truth, ROUND, n=2, size=200, **APART)):
        rows, columns = (
            stripes(200, 200, 2 * k, 0.3, 0.2),
            stripes(200, 200, 9 + k, 0.2),
        )
        light = predict(more, e).nan_to_num() + 0.06 * (rows + columns.T)
        exposures.append(replace(e, data=e.data + light))
    at, light = GRID.wcs.pixel_to_world(x, y), []
    for some in (exposures, whiten(exposures, truth)[0]):
        record = gather(some, GRID, sky=truth)
        found = record.measure(BAND, *at, sky=truth, background=False)
        light.append(found.flux / PITCH**2)
        assert float((found.flux / found.error).median()) == pytest.approx(15, rel=0.1)
    before, after = light
    assert float(after.mean() / before.mean()) == pytest.approx(1, abs=0.01)
    assert float(after.mean()) == pytest.approx(10, rel=0.03)
    assert float((after - 10).std()) < 0.95 * float((before - 10).std())


def test_whiten_states_the_noise_that_neighbours_share():
    """Noise that has leaked into the next pixels: a value scatters as stated, and the light
    of a point does not. After ``whiten`` its stated error is right."""
    truth = blurred(ROUND, *sources(**FAINT))
    r, exposures = torch.Generator().manual_seed(7), []
    for e in observe(truth, ROUND, n=2, size=200, **APART):
        white = torch.randn(1, 1, 202, 202, generator=r)
        leak = torch.tensor([[0.0, 0.1, 0.0], [0.1, 0.6, 0.1], [0.0, 0.1, 0.0]])
        noise = F.conv2d(white, leak[None, None])[0, 0] / leak.square().sum().sqrt()
        exposures.append(
            replace(
                e,
                data=predict(truth, e).nan_to_num() + 0.05 * noise,
                variance=torch.full_like(e.data, 0.05**2),
                wcs=Opaque(e.wcs),
            )
        )
    fixed, _ = whiten(exposures, truth)
    x, y = torch.rand(2, 300, generator=r).double() * 220 + 50
    at = GRID.wcs.pixel_to_world(x, y)

    def pulls(some) -> float:
        found = gather(some, GRID, sky=truth).measure(
            BAND, *at, sky=truth, background=False
        )
        return float((found.flux / found.error).std())

    assert pulls(exposures) > 1.2
    assert pulls(fixed) == pytest.approx(1, abs=0.1)


def test_whiten_joins_filters_of_different_units():
    """Two exposures in each of two filters: together they tell the pattern better."""
    one = blurred(ROUND, *sources(**FAINT))
    kernel = ROUND[None].expand(2, 1, -1, -1)
    both = Sky(GRID, (BAND, "RED"), one.mean.expand(2, 1, -1, -1), None, kernel)
    e = shared(observe(one, ROUND, n=4, **APART))
    red = [
        replace(x, data=100 * x.data, variance=1e4 * x.variance, band="RED")
        for x in e[2:]
    ]
    unit = torch.tensor([1.0, 100.0])[:, None, None, None]
    sky = replace(both, mean=both.mean * unit)
    alone, _ = whiten(e[:2], sky)
    fixed, share = whiten([*e[:2], *red], sky)
    assert float(share[0, 2]) == pytest.approx(float(share[0, 1]), abs=0.05)
    assert scatter(fixed[:2], sky)[1] < 0.95 * scatter(alone, sky)[1]
    assert scatter(fixed[2:], sky)[0] == pytest.approx(1, abs=0.05)


def test_whiten_keeps_light_that_the_sky_lacks(turn=17.0):
    """A star that the sky lacks, seen twice by the same pixels, or by all exposures close
    to the point about which the telescope turns, is not a pattern of the detector. Nor is
    a wide glow."""
    star = blurred(ROUND, *(torch.tensor([v]) for v in (160.0, 160.0, 20.0)))
    truth = replace(star, mean=star.mean + 0.03)
    step = 1.0 if turn else 10.0
    plain = observe(truth, ROUND, n=5, step=step, turn=turn)
    twin = observe(truth, ROUND, n=1, seed=3)[0]
    exposures = shared([twin, *plain])
    fixed, share = whiten(exposures, replace(truth, mean=0 * truth.mean))
    assert float(share.diagonal().min()) > 0.3
    pure = [replace(e, data=predict(truth, e)) for e in exposures]
    at = GRID.wcs.pixel_to_world(*torch.full((2, 1), 160.0).double())
    for some in (slice(0, 2), slice(2, 6)):
        found, right = (
            gather(es[some], GRID).measure(BAND, *at) for es in (fixed, pure)
        )
        assert abs(float(found.flux - right.flux)) < 3 * float(found.error)
        assert float(found.error) < 0.07 * float(found.flux)
    for a, b in zip(fixed, exposures, strict=True):
        assert abs(float((a.data - b.data)[b.keep].mean())) < 0.001


def test_a_cosmic_ray_does_not_reach_the_other_exposures():
    truth = blurred(ROUND, *sources(**FAINT))
    exposures = shared(observe(truth, ROUND, n=4, **APART))
    calm, _ = whiten(exposures, truth)
    data = exposures[0].data.clone()
    data[40:44, 70:75] += 30.0
    struck, _ = whiten([replace(exposures[0], data=data), *exposures[1:]], truth)
    for a, b in zip(struck[1:], calm[1:], strict=True):
        assert float((a.data - b.data)[b.keep].abs().max()) < 0.05
    hit = (slice(40, 44), slice(70, 75))
    assert torch.allclose(struck[0].variance[hit], calm[0].variance[hit], rtol=0.05)


def test_whiten_refuses_what_it_cannot_compare():
    truth = blurred(ROUND, *sources(5))
    e = observe(truth, ROUND, n=1)[0]
    with pytest.raises(ValueError, match="at least one"):
        whiten([], truth)
    away = replace(e, wcs=e.wcs | {"CRVAL2": DEC + 0.1})
    with pytest.raises(ValueError, match="no values"):
        whiten([e, away], truth)
    alone, share = whiten([e], truth)
    assert torch.equal(alone[0].data[e.keep], e.data[e.keep]) and float(share) == 0.0


# of the variance, what the parts have, and what the mean over 2, 4, 8 and 16 cells keeps
PARTS = 0.1, 0.2, 0.3, 0.25, 0.15
SHARES = (_sums._mixing(len(PARTS)) @ torch.tensor(PARTS).double())[1:].tolist()


@pytest.fixture(scope="module")
def alike() -> Sky:
    """A sky on a turned grid whose cells share their errors, which are large at a star."""
    grid = Target(header(201.0, 67.0, 0.05, (72, 80), angle=35.0, flip=-1.0))
    y, x = torch.meshgrid(torch.arange(72), torch.arange(80), indexing="ij")
    star = torch.exp(-((x - 30) ** 2 + (y - 40) ** 2) / 9)
    variance = torch.stack([1 + 50 * star + x / 80, 2 + 100 * star + x / 40])
    squares, mean = [], variance
    for share in SHARES:
        mean = _sums.halve(mean)
        squares.append(share * mean)
    light = torch.exp(-((x - 30.3) ** 2 + (y - 40.8) ** 2) / 2 / 6**2)
    light = torch.stack([light, 3 * light])[:, None]
    parts = _sums.parts(variance, squares)
    return Sky(grid, ("a", "b"), light, variance, torch.ones(2, 1, 1, 1), parts)


def places(*cells: tuple[float, float], sky: Sky) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = torch.tensor(cells, dtype=torch.float64).T
    return sky.target.wcs.pixel_to_world(x, y)


def within(radius: float) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    return lambda east, north: (torch.hypot(east, north) < radius).double()


def bar(east: torch.Tensor, north: torch.Tensor) -> torch.Tensor:
    """What tells a shape that is long in declination from one that is long across it."""
    return (north**2 - east**2) * torch.exp(-(east**2 + north**2) / 0.18)


def test_the_flux_in_an_aperture(alike):
    """Of a round Gaussian, whose flux within any radius is known."""
    sigma = 6 * 0.05
    for radius in (0.12, 0.6):
        flux, _ = alike.sum(
            "b", *places((30.3, 40.8), sky=alike), within(radius), radius
        )
        want = 3 * 2 * math.pi * sigma**2 * (1 - math.exp(-(radius**2) / 2 / sigma**2))
        assert float(flux) == pytest.approx(want, rel=0.01)


def test_a_weight_knows_east_and_north(alike):
    """On a grid that is turned: the light of a source that lies to the north-east."""
    ra, dec = places((30.3, 40.8), sky=alike)
    cosine = math.cos(math.radians(67.0))
    ra, dec = ra - 0.24 / 3600 / cosine, dec - 0.18 / 3600
    window = within(0.9)
    flux, east, north = (
        float(alike.sum("a", ra, dec, weight, 0.9)[0])
        for weight in (
            window,
            lambda e, n: e * window(e, n),
            lambda e, n: n * window(e, n),
        )
    )
    assert east / flux == pytest.approx(0.24, rel=0.1)
    assert north / flux == pytest.approx(0.18, rel=0.1)


def test_the_error_of_a_sum_is_the_scatter_of_other_skies(alike):
    """On the star and beside it, for an aperture of many cells or few, and for a shape."""
    ra, dec = places((30.3, 40.8), (52.0, 36.0), sky=alike)
    light = alike.mean.clone().requires_grad_()
    r = torch.Generator().manual_seed(3)
    skies = torch.stack([alike.draw(r)[1] for _ in range(400)])
    for weight in (within(0.6), within(0.12), bar):
        flux, error = replace(alike, mean=light).sum("b", ra, dec, weight, 0.9)
        own = [torch.autograd.grad(f, light, retain_graph=True)[0][1, 0] for f in flux]
        scatter = (skies[:, None] * torch.stack(own)).sum((-1, -2)).std(0)
        assert torch.allclose(scatter, error, rtol=0.15)
        alone = (torch.stack(own) ** 2 * alike.variance[1]).sum((-1, -2)).sqrt()
        assert bool((error > 3 * alone).all())  # neighbours that err alike


def test_other_skies_have_the_stated_error(alike):
    first, again = (alike.draw(torch.Generator().manual_seed(5)) for _ in range(2))
    assert torch.equal(first, again)
    assert not torch.equal(alike.draw(), alike.draw())
    r = torch.Generator().manual_seed(4)
    off = torch.stack([alike.draw(r) for _ in range(300)]) - alike.mean[:, 0]
    assert float((off.var(0) / alike.variance).mean()) == pytest.approx(1, abs=0.03)
    z = off / alike.variance.sqrt()
    assert abs(float((z[:, 0] * z[:, 1]).mean())) < 0.03  # every band errs by itself


def test_the_parts_give_the_errors_of_squares(alike):
    """What was asked for, at every size, also where a star makes the errors uneven."""
    for level, share in enumerate(SHARES, 1):
        side = 2**level
        corner = torch.cartesian_prod(
            torch.arange(0, 72 - side + 1, side), torch.arange(0, 80 - side + 1, side)
        )
        rows, columns = (k[:, None] + torch.arange(side) for k in corner.T)
        size = alike._errors("a", rows, columns)
        got = _sums.variance_of(torch.full(size.shape[1:], side**-2.0), size)
        cells = alike.variance[0][rows[..., None], columns[:, None]]
        off = (got / (share * cells.mean((-1, -2)))).log()
        assert float(off.abs().median()) < 0.03
        assert float(off.abs().quantile(0.9)) < 0.1


def test_sums_that_cannot_be_known(alike):
    ra, dec = places((30.0, 40.0), (3.0, 40.0), (30.0, 400.0), sky=alike)
    ra = torch.cat([ra, ra.new_tensor([math.nan])])
    dec = torch.cat([dec, dec[:1]])
    for band in alike.bands:
        for m in alike.sum(band, ra, dec, within(0.5), 0.5):
            assert m.isfinite().tolist() == [True, False, False, False]
    # the corners of a square around it lie outside, but no weight does
    edge = places((12.0, 40.0), sky=alike)
    assert bool(alike.sum("a", *edge, within(0.5), 5.0)[1].isfinite())
    blind = replace(alike, shared=None)
    with pytest.raises(ValueError, match="does not say how far cells share"):
        blind.sum("a", ra, dec, within(0.5), 0.5)
    with pytest.raises(ValueError, match="does not say how far cells share"):
        blind.draw()
    with pytest.raises(ValueError, match="part 1 of the shared error"):
        replace(alike, shared=(alike.shared[0], alike.shared[0][:, 1:]))


CLASSICAL = {
    "coadd": lambda e, m: coadd(
        e, m.header, kernel="lanczos3", outliers=OutlierConfig()
    ),
    "coadd_healpix": lambda e, m: coadd_healpix(e, 2**16, sparse=True).data.values,
    "resample": lambda e, m: resample(e, m.header),
    "resample one": lambda e, m: resample(e[0], m.header),
    "match_sky": lambda e, m: match_sky(e, target=m.header)[0],
    "detect_outliers": lambda e, m: detect_outliers(e)[0],
    "blot": lambda e, m: blot(m, e),
    "aperture_uncertainty": lambda e, m: torch.as_tensor(
        aperture_uncertainty(e, m, (m.weight > 0).float()).variance
    ),
}


def exposures_and_observations() -> tuple[list[Exposure], list[Observation]]:
    """The same dithered images twice, with holes, unequal noise and values in doubt."""
    r, exposures, observations = torch.Generator().manual_seed(3), [], []
    for i in range(4):
        data, noise, some = torch.rand(3, 48, 50, generator=r)
        data, variance = data + 10, noise + 0.2
        data[3, 4], variance[5, 6] = math.nan, 0
        mask, doubt = some > 0.1, some > 0.95
        wcs = header(RA + 2e-5 * i, DEC, 0.063, (48, 50), 17.0 * i)
        exposures.append(
            Exposure(data, variance, wcs, Response(ROUND), BAND, mask, 6e4, doubt=doubt)
        )
        keep = mask & ~doubt & data.isfinite() & (variance > 0)
        observations.append(
            Observation(
                data=data,
                wcs=wcs,
                weight_map=torch.where(keep, 1 / variance, 0),
                weight_is_inverse_variance=True,
                mask=keep,
            )
        )
    return exposures, observations


@pytest.mark.parametrize("name", CLASSICAL)
def test_the_classical_functions_take_exposures(name):
    """With the numbers that they give for observations made by hand."""

    def tensors(found):
        for one in found if isinstance(found, (list, tuple)) else [found]:
            names = "data", "weight", "weight_map", "mask"
            maps = (
                [one] if isinstance(one, torch.Tensor) else map(one.__dict__.get, names)
            )
            yield from (m for m in maps if isinstance(m, torch.Tensor))

    exposures, observations = exposures_and_observations()
    result = coadd(observations, Target(header(RA, DEC, 0.063, (60, 64))))
    mine, theirs = (
        list(tensors(CLASSICAL[name](some, result)))
        for some in (exposures, observations)
    )
    assert mine and len(mine) == len(theirs)
    for a, b in zip(mine, theirs, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_same_numbers():
    x, y, f = sources(30)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=3)

    def on(i, device):
        moved = {k: getattr(i, k).to(device) for k in ("data", "variance", "mask")}
        return replace(i, response=Response(ROUND.to(device)), **moved)

    ra, dec = GRID.wcs.pixel_to_world(x.double(), y.double())
    out = []
    for device in ("cpu", "cuda"):
        moved = [on(i, device) for i in e]
        sky = infer(gather(moved, GRID), Positive(20))
        fixed, _ = calibrate(moved, sky)
        record = gather(fixed, GRID, sky=sky)
        assert record.data.device.type == device
        out.append(record.measure(BAND, ra, dec).flux.cpu())
    assert torch.allclose(*out, rtol=1e-3, atol=1e-6)
