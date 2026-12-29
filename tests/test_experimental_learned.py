"""torchsky.experimental.learned: one small network turns any record into a sky.

The field is made up of stars and round galaxies whose light is known everywhere without
the library: every source is a Gaussian, before and after the blur.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from torchsky.experimental import _spectra, learned
from torchsky.experimental import record as rec
from torchsky.experimental.learned import (
    FILTERS,
    Learned,
    Redshifts,
    Rule,
    Squares,
    Sure,
)
from torchsky.experimental.record import (
    Exposure,
    Positive,
    Record,
    Response,
    gather,
    infer,
)
from torchsky.map import Target
from torchsky.spectral_measure import GaussianBeam
from torchsky.wcs import WCS

N, PITCH, PIXEL, NOISE = 256, 0.03, 0.063, 0.05  # cells; arcsec; arcsec; MJy/sr
BLUR = {"F200W": 3.0, "F277W": 3.6, "F444W": 5.0}  # full width at half maximum, cells
PHOTON = 2 * NOISE**2  # variance that a unit of light adds
INNER = (slice(32, -32), slice(32, -32))


def header(pitch: float, size: int, i: int = 0) -> dict:
    """A square on the sky, moved and turned for every exposure ``i``."""
    c, s = (f(math.radians(23.0 * i)) * pitch / 3600 for f in (math.cos, math.sin))
    cards = {"NAXIS": 2, "NAXIS1": size, "NAXIS2": size}
    cards |= {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"}
    cards |= {"CRVAL1": 150.0 + 7e-6 * i, "CRVAL2": 2.0 - 5e-6 * i}
    cards |= {"CRPIX1": (size + 1) / 2, "CRPIX2": (size + 1) / 2}
    return cards | {"CD1_1": -c, "CD1_2": s, "CD2_1": s, "CD2_2": c}


GRID = Target(header(PITCH, N))


def sources(seed: int = 0, stars: int = 40, galaxies: int = 20, top: float = 2.0):
    """Places, fluxes at 3 micron, widths and colours of the sources."""
    r = torch.Generator().manual_seed(seed)
    n = stars + galaxies
    x, y, flux, width, slope = torch.rand(5, n, generator=r)
    width = torch.where(torch.arange(n) < stars, 0.0, 2 + 6 * width)
    return 20 + x * (N - 40), 20 + y * (N - 40), 10 ** (top * flux), width, slope - 0.5


def light(band: str, x: torch.Tensor, y: torch.Tensor, field) -> torch.Tensor:
    """What a telescope sees of the field at cells ``(x, y)``, in MJy/sr."""
    at_x, at_y, flux, width, slope = (v.double() for v in field)
    square = (BLUR[band] / 2.3548) ** 2 + width**2
    peak = flux * (FILTERS[band][0] / 3) ** slope / (2 * math.pi * square)
    away = (x.double()[..., None] - at_x) ** 2 + (y.double()[..., None] - at_y) ** 2
    return (peak * torch.exp(-away / 2 / square)).sum(-1).float()


def truth(band: str, field) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    return light(band, x, y, field)


def observe(field, bands=tuple(BLUR), count: int = 3, seed: int = 1) -> list[Exposure]:
    r, out, size = torch.Generator().manual_seed(seed), [], 125
    v, u = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    for band in bands:
        o = torch.arange(-9, 10) / (BLUR[band] / 2.3548)
        kernel = torch.exp(-(o**2) / 2)[:, None] * torch.exp(-(o**2) / 2)
        blur = Response(kernel[None] / kernel.sum())
        for i in range(count):
            wcs = header(PIXEL, size, len(out))
            x, y = GRID.wcs.world_to_pixel(*WCS(wcs).pixel_to_world(u, v))
            seen, blank = light(band, x, y, field), torch.full((size, size), NOISE**2)
            noise = torch.randn(size, size, generator=r)
            data = seen + (blank + PHOTON * seen).sqrt() * noise
            out.append(Exposure(data, blank, wcs, blur, band, photon=PHOTON))
    return out


def hide(exposures, band: str) -> list[Exposure]:
    """The same exposures, with every value of one band masked."""
    none = torch.zeros_like(exposures[0].data, dtype=torch.bool)
    return [replace(e, mask=none) if e.band == band else e for e in exposures]


def exact(exposures) -> list[Exposure]:
    """The same exposures in double precision, so that rounding does not count."""
    both = [(e, e.data.double(), e.variance.double()) for e in exposures]
    return [replace(e, data=data, variance=variance) for e, data, variance in both]


def error2(sky, band: str, field) -> float:
    return float((sky.image(band)[0] - truth(band, field))[INNER].square().mean())


@pytest.fixture(scope="module")
def scene():
    field = sources()
    exposures = observe(field)
    record = gather(exposures, GRID)
    return field, exposures, record, infer(record, Learned())


def test_it_is_better_than_every_positive_fit(scene):
    field, _, record, sky = scene
    fits = [infer(record, Positive(n)) for n in (5, 10, 20, 40, 80)]
    for band in BLUR:
        best = min(error2(fit, band, field) for fit in fits)
        assert error2(sky, band, field) < 0.7 * best


def test_it_states_its_error(scene):
    field, _, _, sky = scene
    for band in BLUR:
        mean, variance = sky.image(band)
        real = (mean - truth(band, field))[INNER].square()
        stated = variance[INNER]
        bright = truth(band, field)[INNER] > NOISE
        for part in (bright, ~bright):
            ratio = float(real[part].mean() / stated[part].mean())
            assert 0.3 < ratio < 3


def test_it_states_the_error_of_the_light_in_an_aperture(scene):
    """The errors of neighbouring cells go together, so they do not average out."""
    field, _, _, sky = scene
    line = torch.arange(40.0, 217.0, 16.0, dtype=torch.float64)
    x, y = (m.flatten() for m in torch.meshgrid(line, line, indexing="xy"))
    ra, dec = GRID.wcs.pixel_to_world(x, y)
    right = replace(sky, mean=torch.stack([truth(b, field) for b in BLUR])[:, None])
    _, *more = sky.shared
    cells = torch.nn.functional.avg_pool2d(sky.variance, 2)
    alone = replace(sky, shared=(cells, *map(torch.zeros_like, more)))
    for band in BLUR:
        for radius in (0.15, 0.6):

            def inside(east, north, radius=radius):
                return (torch.hypot(east, north) < radius).double()

            flux, error = sky.sum(band, ra, dec, inside, radius)
            off = flux - right.sum(band, ra, dec, inside, radius)[0]
            few = alone.sum(band, ra, dec, inside, radius)[1]
            wrong, lone = (
                float((off / e).square().mean().sqrt()) for e in (error, few)
            )
            # no real field is as empty between its sources as this one, where the sky
            # comes out higher by a twentieth of a pixel's noise: much, for a wide sum
            assert 0.5 < wrong < 2.5
            assert lone > 5


def test_a_brightness_that_the_training_never_had_does_no_harm(scene):
    """The same field in units that make every number a thousand times smaller."""
    field, exposures, _, sky = scene
    faint = [
        replace(e, data=e.data / 1e3, variance=e.variance / 1e6, photon=e.photon / 1e3)
        for e in exposures
    ]
    other = infer(gather(faint, GRID), Learned())
    for band in BLUR:
        off = (other.image(band)[0] * 1e3 - truth(band, field))[INNER]
        assert float(off.square().mean()) < 1.3 * error2(sky, band, field)


def test_a_filter_without_a_value_comes_from_the_others(scene):
    """Its exposures say only how it blurs and how noisy it is."""
    field, exposures, _, full = scene
    hidden = gather(hide(exposures, "F277W"), GRID)
    assert hidden.count == (3, 0, 3)
    sky = infer(hidden, Learned())
    nothing = float(truth("F277W", field)[INNER].square().mean())
    assert error2(sky, "F277W", field) < 0.2 * nothing
    b = sky.bands.index("F277W")
    assert float(sky.variance[b].median()) > float(full.variance[b].median())


def test_a_sky_answers_for_a_filter_that_no_exposure_has_seen(scene):
    """As if exposures with the blur and the noise of the next filter had lost all values."""
    seen = [e for e in scene[1] if e.band != "F277W"]
    near = [replace(e, band="F277W") for e in seen if e.band == "F200W"]
    sky = infer(gather(seen, GRID), Learned(), bands=["F277W"])
    lost = infer(gather(hide(seen + near, "F277W"), GRID), Learned())
    for mine, other in zip(sky.image("F277W"), lost.image("F277W"), strict=True):
        torch.testing.assert_close(mine, other)
    with pytest.raises(ValueError, match="no wavelength for my r"):
        infer(scene[2], Learned(), bands=["my r"])


def test_a_known_redshift_tells_more_of_a_filter_without_a_value():
    """Galaxies with one spectrum of the rule. Two filters alone take it for another one."""
    spectra, z = learned._packaged()[0].spectra, math.expm1(6 * _spectra.APART)
    said = (torch.tensor(v) for v in zip(*(FILTERS[b] for b in BLUR), strict=True))
    with torch.no_grad():
        log = spectra(*said).mean[len(spectra.shift) + 6]  # of the second kind
    share = dict(zip(BLUR, torch.exp(log - log.mean()).tolist(), strict=True))
    field = (*sources(stars=0)[:4], torch.zeros(20))
    exposures = [
        replace(e, data=e.data * a, variance=e.variance * a**2, photon=PHOTON * a)
        for e in observe(field)
        for a in [share[e.band]]
    ]
    record = gather(hide(exposures, "F444W"), GRID)
    places = GRID.wcs.pixel_to_world(*(v.double() for v in field[:2]))
    known = Redshifts(*places, z=torch.full((20,), z), radius=field[3] * PITCH)
    want = (share["F444W"] * truth("F444W", field))[INNER]
    doubted = replace(known, sure=0.0)  # says nothing
    skies = [infer(record, Learned(redshifts=r)) for r in (None, known, doubted)]
    alone, told, _ = (
        float((sky.image("F444W")[0][INNER] - want).norm()) for sky in skies
    )
    assert told < 0.5 * alone
    torch.testing.assert_close(skies[2].mean, skies[0].mean, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("band", BLUR)
def test_a_filter_without_a_value_states_its_error(scene, band):
    field, exposures, _, _ = scene
    sky = infer(gather(hide(exposures, band), GRID), Learned())
    mean, variance = (m[INNER] for m in sky.image(band))
    pull = (mean - truth(band, field)[INNER]).square() / variance
    for part in (mean > NOISE, mean <= NOISE):
        assert 0.1 < float(pull[part].mean()) < 3


def test_a_filter_can_cover_a_half_of_the_map(scene):
    """There its error is as on a whole map. Elsewhere it is that of the rule's light."""
    field, exposures, _, full = scene
    left = torch.arange(N) < N // 2
    some = [gather([e], GRID) for e in exposures if e.band == "F277W"]
    record = gather(hide(exposures, "F277W"), GRID)
    b, data, weight = (
        record.bands.index("F277W"),
        record.data.clone(),
        record.weight.clone(),
    )
    for r in some:
        data[b] += r.data[0] * left
        weight[b] += r.weight[0] * left
    sky = infer(replace(record, data=data, weight=weight), Learned())
    near, rows = slice(32, N // 2 - 16), slice(32, -32)
    ratio = sky.variance[b, rows, near] / full.variance[b, rows, near]
    assert 0.9 < float(ratio.median()) < 1.1
    far = slice(N // 2 + record.kernel.shape[-1] // 2, -32)
    off = (sky.mean[b, 0] - truth("F277W", field))[rows, far]
    assert 0.1 < float((off.square() / sky.variance[b, rows, far]).mean()) < 3


def test_the_order_of_the_bands_does_not_matter(scene):
    exposures = exact(scene[1])
    sky = infer(gather(exposures, GRID), Learned())
    other = infer(gather(exposures[::-1], GRID), Learned())
    assert other.bands == sky.bands[::-1]
    for b, band in enumerate(sky.bands):
        off = (other[band] - sky[band])[0] / sky.variance[b].sqrt()
        assert float(off.abs().max()) < 1e-3


def test_the_tree_goes_up_to_one_cell_on_any_map():
    levels = {1: 1, 2: 2, 3: 3, 256: 9, 257: 10, 1068: 12}
    assert {n: learned.depth(1 + n // 2, n) for n in levels} == levels
    bands = learned.Bands(*torch.ones(6, 1, 2, dtype=torch.float64))
    told = Rule().double().requires_grad_(False).told(bands, torch.ones(1, 2, 1, 1))
    maps = torch.rand(1, 2, 77, 101, dtype=torch.float64)
    tree = learned.tree([maps], [2 * maps], told, learned.depth(77, 101))
    assert [tuple(m.sum.shape[-2:]) for m in tree][-3:] == [(3, 4), (2, 2), (1, 1)]
    for m in tree:  # no light is lost
        torch.testing.assert_close(m.sum.sum((-1, -2)), maps.sum((-1, -2)))
        torch.testing.assert_close(m.weight, 2 * m.sum)
        assert not m.gap.any()  # and none is missing


def three_bands(rule: Rule | None = None) -> tuple[Rule, learned.Told]:
    one = torch.ones(1, 3)
    wave = torch.tensor([[1.6, 1.9, 2.1]])
    bands = learned.Bands(wave, 0.2 * one, 0.1 * one, 0.03 * one, one, 0 * one)
    rule = rule or Rule(8).requires_grad_(False)
    return rule, rule.told(bands, torch.ones(1, 3, 1, 1))


def test_coarse_maps_that_are_turned_give_the_same_sky_turned():
    """What the layers make of a single reading depends on the direction."""
    torch.manual_seed(0)
    rule, told = three_bands(learned._packaged()[0])
    weight = torch.rand(1, 3, 48, 40)
    data = 5 * weight + weight.sqrt() * torch.randn(1, 3, 48, 40)

    def turn(maps):
        return torch.rot90(maps, 1, (-2, -1))

    def both(data, weight):
        maps = learned.tree([data], [weight], told, 7)
        ways = rule.overview(maps, told, 2), rule.descend(maps, told, to=2)
        return [states[-1] for states, _ in ways]

    (sides, once), turned = both(data, weight), both(turn(data), turn(weight))
    for name in ("sky", "variance", "loud"):
        torch.testing.assert_close(
            turn(getattr(sides, name)), getattr(turned[0], name), rtol=1e-3, atol=2e-3
        )
    colours = (turn(sides.colour.mean), turned[0].colour.mean)
    torch.testing.assert_close(*colours, rtol=1e-3, atol=1e-3)
    assert float((turn(once.sky) - turned[1].sky).abs().max()) > 0.01


def hear(rule, told, sky, variance, colour=None):
    """One level with nothing from its layers: the sky, and the colours."""
    quiet, steps = torch.zeros_like(sky), rule.spectra.leans.shape[1]
    even = quiet[:, :1].expand(-1, steps, -1, -1)
    args = *[quiet] * 3, even, 0, told, colour
    *others, colour = rule._hear(sky, variance, *args)
    return learned.agree((sky, variance), others)[0], colour


def test_light_of_one_band_alone_stays_there():
    """An emission line, or a galaxy that is dark below some wavelength: no other band may
    take it away or copy it."""
    rule, told = three_bands()
    sky, blank = torch.zeros(2, 1, 3, 8, 8).unbind()
    sky[0, 1] = 300.0
    heard = hear(rule, told, sky, blank + 1)[0]
    assert float((heard - sky).abs().max()) < 3


def test_a_colour_found_on_coarse_cells_serves_the_fine_ones():
    """A line a hundred times brighter than its neighbours, seen in coarse cells only, then
    told from the others."""
    rule, told = three_bands()
    sky, blank = torch.full((1, 3, 8, 8), 10.0), torch.zeros(1, 3, 8, 8)
    sky[0, 1] = 1000.0
    colour = hear(rule, told, sky, blank + 1)[1]
    assert float((colour.mean[0, 1] - math.log(100)).abs().max()) < 0.1
    fine, unseen = sky * 0.5, blank + 0.1
    fine[0, 1], unseen[0, 1] = 0.0, 1e8
    heard = hear(rule, told, fine, unseen, colour)[0]
    assert float((heard[0, 1] / 500 - 1).abs().max()) < 0.1


def test_the_variance_of_a_colour_stays_above_zero():
    """However bright the band is: rounding could take it below."""
    torch.manual_seed(5)
    rule, told = three_bands()
    sky = 10 ** (8 * torch.rand(1, 3, 64, 64))
    colour = hear(rule, told, sky, torch.ones_like(sky))[1]
    assert float(colour.variance.min()) > 0


def test_the_update_is_exact():
    """Against the formulas of two Gaussians, for two priors: the posterior, and what the
    data say of the two."""
    torch.manual_seed(2)
    w, r = torch.tensor([3.0, 0.2, 0.0, 40.0]), torch.tensor([5.0, -0.3, 0.0, 9.0])
    seen, odds = w > 0, []
    for scale in (0.2, 3.0):
        shift, own = scale * torch.randn(4), (scale * (0.5 + torch.rand(4))) ** 2
        mean, variance, evidence = learned.update(shift, own, r, w)
        torch.testing.assert_close(1 / variance, 1 / own + w)
        torch.testing.assert_close(mean / variance, shift / own + r)
        noise = (1 / w[seen] + own[seen]).sqrt()
        data = torch.distributions.Normal(shift[seen], noise).log_prob((r / w)[seen])
        odds.append((float(evidence.sum()), float(data.sum())))
    (e1, p1), (e2, p2) = odds
    assert e2 - e1 == pytest.approx(p2 - p1, abs=1e-3)


def test_nobody_listens_to_a_band_without_exposures():
    torch.manual_seed(7)
    wave = torch.tensor([[1.15, 2.0, 4.44]])
    rest = [torch.full((1, 3), v) for v in (0.3, 0.1, 0.03, 1.0, 0.0)]
    rule, weight = Rule(8).requires_grad_(False), torch.ones(1, 3, 64, 64)
    data = 5 * torch.rand(1, 3, 64, 64)
    data[:, 1] = weight[:, 1] = 0
    two = [0, 2]
    told = rule([data], [weight], learned.Bands(wave, *rest))[0][0][:, two]
    pair = learned.Bands(wave[:, two], *(m[:, two] for m in rest))
    alone = rule([data[:, two]], [weight[:, two]], pair)[0][0]
    torch.testing.assert_close(told, alone, rtol=0.05, atol=0.05)


def test_a_blurry_band_may_have_wider_cells():
    """With cells four times as wide as those of a sharp band it shows the same light at the
    same place. Half a cell beside it, the star would miss by a tenth of its peak."""
    torch.manual_seed(6)
    size, cell, fwhm, peak = 192, 0.015, torch.tensor([[0.06, 0.5]]), 1000.0
    o = torch.arange(size) - torch.tensor([[60.0], [117.0]])
    data, weight = [], []
    for width in (fwhm[0] / cell).tolist():
        rows, columns = peak**0.5 * torch.exp(-4 * math.log(2) * o**2 / width**2)
        star = torch.outer(rows, columns)
        w = torch.full_like(star, 1 / (1.133 * width**2))  # noise 1 over a blur
        data.append((w * star + w.sqrt() * torch.randn_like(w))[None, None])
        weight.append(w[None, None])

    def wide(maps):
        return learned.down(learned.down(maps))

    data[1], weight[1], one = wide(data[1]), wide(weight[1]), torch.ones(1, 2)
    cells = cell * torch.tensor([[1.0, 4.0]])
    bands = learned.Bands(2 * one, 0.3 * one, fwhm, cells, one, 0 * one)
    _, (sky, _, _) = learned._packaged()[0](data, weight, bands)
    missed = sky - wide(star[None, None]) / 16
    assert float(missed.abs().max()) < 0.03 * peak


def test_sharp_bands_tell_a_far_blurrier_one_where_the_light_is(monkeypatch):
    """A shallow telescope on the ground beside one in space. Its sources run together, and
    each has a colour of its own."""
    band = "MegaCam i.MP9702"
    monkeypatch.setitem(BLUR, band, 24.0)
    r, field, more = torch.Generator().manual_seed(5), sources(), 6 * NOISE
    ground = [
        replace(
            e,
            data=e.data + more * torch.randn(e.data.shape, generator=r),
            variance=e.variance + more**2,
        )
        for e in observe(field, (band,))
    ]
    found = []
    for exposures in (ground, ground + observe(field, ("F200W", "F277W"))):
        mean, variance = infer(gather(exposures, GRID), Learned()).image(band)
        true, times = truth(band, field), N // len(mean)
        while len(true) > len(mean):
            true = learned.down(true[None, None])[0, 0] / 4
        inner = (slice(32 // times, -32 // times),) * 2
        found.append([(mean - true)[inner].square().mean(), variance[inner].mean()])
    (alone, _), (left, stated) = found
    assert left < 0.75 * alone
    assert 0.3 < left / stated < 3


def test_cells_far_finer_than_every_blur_change_nothing(scene):
    """The tree then begins on wider cells than those of the record."""
    field, exposures, _, _ = scene
    width = torch.tensor(BLUR["F444W"] * PITCH / 3600, dtype=torch.float64)
    beam = Response(GaussianBeam(width, width, 0 * width))
    some = [replace(e, response=beam) for e in exposures if e.band == "F444W"]
    fine = Target(header(PITCH / 2, 2 * N))
    sky = infer(gather(some, GRID), Learned())
    record = gather(some, fine, wider=False)
    for tile in (1024, 256):
        same = infer(record, Learned(tile=tile)).image("F444W")[0]
        miss, other = (
            float((m - truth("F444W", field))[INNER].square().mean())
            for m in (learned.down(same[None, None])[0, 0] / 4, sky.image("F444W")[0])
        )
        assert miss < 1.2 * other


def test_the_last_filter_keeps_the_light():
    torch.manual_seed(4)
    rule, one = Rule(8).requires_grad_(False), torch.ones(2, 3)
    rule.one[2].weight.normal_()
    bands = learned.Bands(one * torch.tensor([1.0, 2, 4]), *(one,) * 5)
    last = rule.told(bands, torch.ones(2, 3, 1, 1)).last
    assert last.shape == (6, 1, 7, 7) and float(last.abs().amax()) > 0.1
    left = last.sum((-1, -2)).abs() / last.abs().sum((-1, -2))
    assert float(left.amax()) < 1e-6


def test_a_star_shows_on_a_quiet_sky_and_noise_does_not():
    """Before any training: the data alone tell a sky that is quiet from one that is not."""
    torch.manual_seed(3)
    size, one = 128, torch.ones(1, 1)
    told = (1.5, 0.3, 0.06, 0.015, 0.01, 0.0)
    bands = learned.Bands(*(v * one for v in told))
    weight = torch.full((1, 1, size, size), 1 / (1.133 * 4**2))  # noise 1 over a blur
    noise = torch.randn(1, 1, size, size) * weight.sqrt()
    o = torch.arange(size) - 64.0
    star = torch.exp(-4 * math.log(2) * (o[:, None] ** 2 + o**2) / 4**2)
    rule = Rule(8).requires_grad_(False)
    quiet, seen = (
        rule([noise + weight * light * star], [weight], bands)[0][0]
        for light in (0, 20)
    )
    kept = float(((seen - quiet) * star).sum() / (star**2).sum()) / 20
    assert kept > 0.7
    assert float(quiet.std()) < 0.3


def test_a_blur_adds_its_variance_and_stays_on_its_side():
    image = torch.zeros(1, 1, 64, 64)
    image[0, 0, 30, 33] = 1.0
    o = torch.arange(64.0, dtype=torch.float64)
    for spread in (0.05, 0.7, 6.0):
        out = learned.widen(image, torch.tensor([[[spread]]]))[0, 0, 0].double()
        profile = out.sum(0)
        mean = (profile * o).sum()
        assert float(profile.sum()) == pytest.approx(1, abs=1e-4)
        there = float((profile * (o - mean) ** 2).sum())
        assert there == pytest.approx(spread, rel=1e-2)
    line = torch.zeros(1, 1, 64, 64)
    line[..., 8] = 1.0
    out = learned.widen(line, torch.tensor([[[400.0]]]))[0, 0, 0, 32].double()
    want = torch.exp(-((o - 8) ** 2) / 800) / math.sqrt(800 * math.pi)
    torch.testing.assert_close(out, want, atol=2e-4, rtol=0)


def test_a_blurry_band_tells_how_much_light_there_is_and_not_its_shape():
    x = torch.arange(128.0) - 60.3

    def star(width: float) -> torch.Tensor:
        one = torch.exp(-((x / width) ** 2) / 2) / width
        return 1000 * one[:, None] * one + 1.0

    share = torch.tensor([1.0, 3.0, 10.0])
    widths = torch.tensor([[1.5, 6.0, 1.5]])
    sky = torch.stack([a * star(float(b)) for a, b in zip(share, widths[0])])[None]
    spread = (widths[:, :, None] ** 2 - widths[:, None] ** 2).clamp(min=0)
    clear = torch.full_like(sky, 1e6)

    def shown(sky: torch.Tensor, clear: torch.Tensor) -> torch.Tensor:
        logs = torch.log(sky), torch.log(learned.widen(sky, spread))
        log, wide, clear = (m.flatten(-2) for m in (*logs, clear))
        sharper = learned.sharper(widths**2)
        told = learned.as_shown(log, wide, sharper, clear, clear)[0][0]
        return told.unflatten(-1, sky.shape[-2:]) - torch.log(share)[:, None, None]

    want = torch.log(sky[0] / share[:, None, None])[:, None].expand(-1, 3, -1, -1)
    torch.testing.assert_close(shown(sky, clear), want, atol=0.03, rtol=0)
    # where the first has no data of its own, the third says how the light is spread
    blank, nothing = sky.clone(), clear.clone()
    blank[:, 0], nothing[:, 0] = 1.0, 1e-6
    told = shown(blank, nothing)[0, 1:]
    torch.testing.assert_close(told, want[0, 1:], atol=0.03, rtol=0)


def test_a_cell_knows_how_much_of_it_the_data_see():
    """The variance between the mean of the cells that are seen and the mean of all, if
    every part scatters with a variance of one."""
    full, rim = (4.0, 4.0, 4.0, 4.0), (4.0, 2.0, 4.0, 2.0)

    def gap(seen, size=full):
        seen, size = (torch.tensor(n).view(1, 1, 2, 2) for n in (seen, size))
        data = learned.Data(
            seen, seen, seen, size, (seen == 0).float(), known=torch.empty(0)
        )
        return float(data.coarser(torch.ones(1, 1, 1, 1)).gap)

    parts = [full, (4.0, 4, 4, 0), (4.0, 4, 0, 0), (4.0, 0, 0, 0), (0.0, 0, 0, 0)]
    assert [gap(n) for n in parts] == pytest.approx([0, 1 / 12, 1 / 4, 3 / 4, 1])
    # a map can end inside a cell, and what lies outside is not missing
    assert gap(rim, rim) == 0
    light = torch.randn(4, 100_000, generator=torch.Generator().manual_seed(0))
    for seen, size in (((3.0, 3, 1, 1), full), ((4.0, 0, 4, 0), rim)):
        seen_mean, mean = (torch.tensor(n) @ light / sum(n) for n in (seen, size))
        assert float((seen_mean - mean).var()) == pytest.approx(
            gap(seen, size), rel=0.02
        )


def test_a_galaxy_does_not_shine_beyond_the_edge_of_an_exposure():
    """The part of a wide cell that has data does not tell how much light is in all of it."""
    galaxy = tuple(torch.tensor([v]) for v in (128.0, 60.0, 1e4, 8.0, 0.0))
    (whole,) = observe(galaxy, ("F277W",), count=1)
    rows = torch.arange(125)[:, None].expand(125, 125)
    # the data end at row 80 of the target, 20 cells above the middle of the galaxy
    sky = infer(gather([replace(whole, mask=rows < 40)], GRID), Learned())
    image = sky.image("F277W")[0]
    assert float(image[50:70, 118:138].mean()) > 10
    assert float(image[104:].mean()) < 2 * NOISE


def test_a_target_may_leave_out_its_reference_pixel(scene):
    _, _, record, _ = scene
    cards = {k: v for k, v in GRID.header.items() if not k.startswith("CRPIX")}
    whole = replace(record, target=Target(cards, GRID.shape))
    some = learned.part(whole, (slice(3, 40), slice(5, 40)))
    x, y = (torch.tensor([v], dtype=torch.float64) for v in (5.0, 3.0))
    here = some.target.wcs.pixel_to_world(0 * x, 0 * y)
    for a, b in zip(here, whole.target.wcs.pixel_to_world(x, y), strict=True):
        assert float(a) == pytest.approx(float(b), abs=1e-10)


def test_tiles_give_nearly_the_same_sky(scene):
    """Because only the fine levels of the tree go tile by tile."""
    _, exposures, _, _ = scene
    size = 400
    grid = Target(header(PITCH, size))
    record = gather(exposures, grid)
    tiles = list(learned.tiles(grid.shape, 256, 2))
    assert len(tiles) == 4
    covered = torch.zeros(size, size)
    for tile in tiles:
        learned.cut(covered, tile.place).add_(1)
        part = learned.part(record, tile.box)
        assert part.data.shape[-2:] == part.target.shape
        # a cell has the same place on the sky in the tile and in the whole
        inside, outside = (
            [torch.tensor([float(s.start)], dtype=torch.float64) for s in box[::-1]]
            for box in (tile.keep, tile.place)
        )
        a, b = part.target.wcs, grid.wcs
        there = b.world_to_pixel(*a.pixel_to_world(*inside))
        assert torch.allclose(torch.stack(there), torch.stack(outside), atol=1e-6)
    assert bool((covered == 1).all())
    whole, tiled = (infer(record, Learned(tile=n)) for n in (1024, 256))
    off = (tiled.mean - whole.mean)[:, 0] / whole.variance.sqrt()
    assert float(off.square().mean().sqrt()) < 0.02


def test_the_rules_sky_gains_what_another_blur_makes_of_it():
    """The kernel has two parts: the mean blur, and what a wider one adds to it. The rule
    tells only the first map."""
    torch.manual_seed(0)
    n, o = 160, torch.arange(-12, 13.0)
    narrow, wide = (torch.exp(-(o**2) / (2 * w * w)) for w in (1.5, 1.7))
    narrow, wide = (torch.outer(g, g) / g.sum() ** 2 for g in (narrow, wide))
    kernel = torch.stack([narrow, wide - narrow])
    image = torch.full((1, 1, n, n), 0.5)
    place = torch.randint(20, n - 20, (2, 30))
    image[0, 0, place[0], place[1]] = torch.logspace(0, 4, 30)
    maps = torch.nn.functional.conv2d(image, kernel[:, None], padding=12)
    zero, target = torch.zeros(1, 2, n, n), Target(header(PITCH, n))
    weight = torch.zeros(1, 2, 2, n, n)
    record = Record(target, ("F277W",), zero, weight, kernel[None], (1,))
    variance = torch.full((1, n, n), 1e-2)
    seen = learned.Seen(maps[:, 0], variance, *(torch.ones(1),) * 2)
    sky, _ = learned.complete(seen, record)
    inside = ..., slice(16, -16), slice(16, -16)
    first, other = (sky.mean - maps)[inside][0].abs()
    allowed = (variance + (learned.CLOSE * maps[:, 0]) ** 2)[inside][0]
    assert bool((first**2 < 4 * allowed).all())
    assert float(other.norm() / maps[0, 1][inside].norm()) < 0.06
    assert torch.equal(learned.stated(sky), variance)


@pytest.mark.parametrize("wide", (1.2, 3.0))
def test_a_star_may_be_wrong_as_a_whole(wide):
    """The errors that the last solve allows for add up as light does. For a star they make
    the square of its flux, at its own place."""
    n, o = 96, torch.arange(-12, 13.0)
    blur = torch.exp(-(o**2) / (2 * wide**2))
    blur = torch.outer(blur, blur) / blur.sum() ** 2
    flux = torch.tensor([10.0, 1e4])
    image = torch.zeros(2, 1, n, n)
    image[:, 0, n // 2, n // 2] = flux
    maps = torch.nn.functional.conv2d(image, blur[None, None], padding=12)
    bands = ("F200W", "F277W")
    zero, target = torch.zeros(2, 1, n, n), Target(header(PITCH, n))
    kernel, weight = blur.expand(2, 1, -1, -1), torch.zeros(2, 1, 1, n, n)
    record = Record(target, bands, zero, weight, kernel, (1, 1))
    variance = torch.full((2, n, n), 1e-2)
    seen = learned.Seen(maps[:, 0], variance, *(torch.ones(2),) * 2)
    _, whole = learned.complete(seen, record)
    cells = whole / blur.square().sum()  # the variance of a cell before the blur
    near = cells[:, n // 2 - 3 : n // 2 + 4, n // 2 - 3 : n // 2 + 4].sum((1, 2))
    # to a tenth of the error, since the image swings a little around a star
    torch.testing.assert_close(near, flux**2, atol=0, rtol=0.2)
    assert bool((cells.sum((1, 2)) < 1.05 * near).all())


def test_the_last_solve_goes_towards_the_exposures(scene):
    """From wherever the rule was. Before it learns, the second network takes an eighth of
    that step. A cell that no value reaches, here in the corners, takes no step."""
    _, exposures, record, _ = scene
    torch.manual_seed(0)
    rule = Rule(8).requires_grad_(False)
    sure, share = Sure(8).requires_grad_(False), 1 / (1 + math.exp(2))
    for one in (record, gather(exposures, GRID, sky=infer(record, Positive(20)))):
        ((_, seen),) = learned.look(rule, one, FILTERS, N)
        solved = learned.last_solve(seen, one)
        before, after = (
            solved.record.chi2(sky) for sky in (solved.first, solved.final)
        )
        assert float(after) < float(before)
        mean, known = learned.settle(solved, sure)
        near = [learned._reached(w[0, 0], one.kernel) for w in one.weight]
        assert 0.999 < float(torch.stack(near).mean()) < 1
        take = share * torch.stack(near)
        some = torch.lerp(solved.first.mean, solved.final.mean, take[:, None])
        torch.testing.assert_close(mean, some, atol=1e-5, rtol=1e-4)
        light, taken = known[:, 0] * seen.unit[:, None, None], known[:, 2]
        torch.testing.assert_close(light, mean[:, 0].float(), atol=1e-5, rtol=1e-3)
        torch.testing.assert_close(taken, take.float(), atol=1e-6, rtol=1e-4)
        # in the middle, the weight within one blur is that of the unit
        middle = known[:, -1, N // 2, N // 2]
        assert bool(((middle - 1).abs() < 0.4).all())


def test_a_second_gathering_serves_bright_stars():
    """And rounding does not show, though the stars are up to 25,000 times the noise."""
    field = sources(3, stars=12, galaxies=0, top=1.0)
    field = (*field[:2], field[2] * 3000, *field[3:])
    exposures = observe(field, ("F277W", "F444W"))
    nudged = [replace(e, data=e.data * (1 + 1e-7)) for e in exposures]
    errors = []
    for some in (exposures, nudged):
        first = infer(gather(some, GRID), Learned())
        second = infer(gather(some, GRID, sky=first), Learned())
        errors.append(
            [error2(sky, b, field) for sky in (first, second) for b in sky.bands]
        )
    before, after = torch.tensor(errors[0]).view(2, 2)
    assert bool((after < 0.7 * before).all())
    torch.testing.assert_close(*map(torch.tensor, errors), atol=0, rtol=0.1)


def test_gradients_pass_through_everything(scene, monkeypatch):
    """The slope of the sky and of its error is that between two skies, for a change of the
    values, the variances or the photon noise of all exposures."""
    # or the differences show where the solver stops, and how the network is rounded
    monkeypatch.setattr(rec, "_SETTLED", 1e-5)
    monkeypatch.setattr(learned, "short", lambda device: torch.float32)
    _, exposures, _, _ = scene
    exposures = exact(e for e in exposures if e.band != "F200W")
    small = Target(header(PITCH, 96))
    noise = NOISE * torch.randn(exposures[0].data.shape, generator=torch.Generator())
    ways = (
        lambda e, t: replace(e, data=e.data + t * noise),
        lambda e, t: replace(e, variance=e.variance * (1 + t)),
        lambda e, t: replace(e, photon=PHOTON * (1 + t)),
    )
    reach = 0.002

    def look(change, t):
        sky = infer(gather([change(e, t) for e in exposures], small), Learned())
        light = (sky.mean[:, 0, 30:60, 30:60] * torch.linspace(0, 1, 30)).sum()
        assert sky.variance is not None
        return torch.stack([light, 10 * sky.variance[:, 40:50, 40:50].sqrt().sum()])

    for change in ways:
        t = torch.zeros((), dtype=torch.float64, requires_grad=True)
        found = [
            torch.autograd.grad(v, t, retain_graph=True)[0] for v in look(change, t)
        ]
        ends = (look(change, t) for t in (reach, -reach))
        apart = (next(ends) - next(ends)) / (2 * reach)
        torch.testing.assert_close(torch.stack(found), apart, atol=0.04, rtol=0.02)


def test_a_filter_of_any_name_counts_by_its_wavelength(scene):
    _, exposures, _, sky = scene
    named = [
        replace(e, band=f"my {e.band}", passband=FILTERS[e.band]) for e in exposures
    ]
    record = gather(named[::2], GRID) + gather(named[1::2], GRID)
    mine = infer(record, Learned())
    assert mine.bands == tuple(f"my {b}" for b in sky.bands)
    # to rounding: with wavelengths of filters nearby 0.7 of the noise
    torch.testing.assert_close(mine.mean, sky.mean, rtol=0, atol=0.2 * NOISE)


def test_wrong_input_is_refused(scene):
    _, exposures, record, _ = scene
    with pytest.raises(ValueError, match="no wavelength for my r"):
        infer(gather([replace(exposures[0], band="my r")], GRID), Learned())
    blind = replace(record, weight=torch.zeros_like(record.weight), noise=None)
    with pytest.raises(ValueError, match="how noisy F200W is"):
        infer(blind, Learned())
    # in W/m2/Hz/sr the variances of this scene are too small for single precision
    e = exposures[0]
    small = replace(e, data=e.data * 1e-20, variance=e.variance * 1e-20 * 1e-20)
    with pytest.raises(ValueError, match="out of the range of torch.float32"):
        infer(gather([small], GRID), Learned())


def test_other_networks_can_take_the_place(scene):
    """As they do while they are trained: untrained ones take most from the last solve."""
    _, _, record, _ = scene
    torch.manual_seed(0)
    others = Rule(8).eval(), Sure(8).eval(), Squares().eval()
    sky = infer(record, Learned(1024, *others))
    assert bool(torch.isfinite(sky.mean).all()) and bool((sky.variance > 0).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_same_sky(scene):
    _, exposures, _, sky = scene
    moved = [
        replace(
            e,
            data=e.data.cuda(),
            variance=e.variance.cuda(),
            response=Response(e.response.psf.cuda()),
        )
        for e in exposures
    ]
    other = infer(gather(moved, GRID), Learned())
    assert other.mean.device.type == "cuda"
    off = (other.mean.cpu() - sky.mean)[:, 0] / sky.variance.sqrt()
    assert float(off.square().mean().sqrt()) < 0.1
