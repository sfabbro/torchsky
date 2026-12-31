"""torchsky.experimental.defects: cosmic rays, trails, bad columns, full wells, crosstalk.

The scenes are made here, star by star and electron by electron, so the truth does not come
from the code that is tested.
"""

from __future__ import annotations

import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import torch

from torchsky.experimental.defects import (
    Crosstalk,
    Defects,
    DefectNetwork,
    Detector,
    Line,
    calibration_files,
    crosstalk_light,
    find_defects,
    find_defects_many,
    link_trails,
    measure_crosstalk,
    trail_light,
)
from torchsky.experimental.defects import _trails
from torchsky.experimental.defects._background import (
    blank_pixels,
    measure_background,
    usable_pixels,
)
from torchsky.experimental.defects._crosstalk import (
    _mean,
    _on_lines,
    _score,
    _Side,
    _Voters,
)
from torchsky.experimental.defects._detector import (
    bad_columns,
    bleeding,
    bounded,
    row_offsets,
    sharper_than_stars,
    star_width,
)
from torchsky.experimental.defects._fit import Path, Start, fit_lines
from torchsky.experimental.defects._network import STEPS, pack
from torchsky.experimental.defects._noise import (
    _HALF,
    _RISE,
    at_own_rate,
    share_of_hits,
    without_tails,
)
from torchsky.experimental.defects._radon import radon_levels
from torchsky.experimental.defects._trails import (
    Search,
    _chosen,
    _shape_kind,
    find_lines,
)
from torchsky.experimental.defects._votes import SCALES, Candidate, chord
from torchsky.quality import QualityBit, build_weight_product

GAIN, FULL, SKY, READ = 1.5, 60000.0, 500.0, 5.0
ROWS, COLUMNS = 768, 640
AMPLIFIERS = ((0, 320), (320, 640))
DETECTOR = Detector(GAIN, FULL, AMPLIFIERS)
NOISE = math.sqrt(SKY * GAIN + READ**2) / GAIN  # of the sky, in the unit of the data


def draw(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def grid(rows: int = ROWS, columns: int = COLUMNS) -> tuple[torch.Tensor, torch.Tensor]:
    y, x = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
    return y.double(), x.double()


def stars(
    count: int, seed: int, fwhm: float = 4.0, rows: int = ROWS, columns: int = COLUMNS
) -> torch.Tensor:
    """Moffat stars with peaks of 3 to 3000 times the noise of the sky, mostly faint."""
    r = draw(seed)
    light = torch.zeros(rows, columns, dtype=torch.float64)
    width = fwhm / (2 * math.sqrt(2 ** (1 / 3) - 1))
    for _ in range(count):
        x, y, bright = (float(v) for v in torch.rand(3, generator=r))
        light += star(
            x * columns, y * rows, NOISE * 3 * 1000 ** (bright**3), width, light
        )
    return light


def star(x: float, y: float, peak: float, width: float, like: torch.Tensor):
    down, right = grid(*like.shape)
    return peak * (1 + ((right - x) ** 2 + (down - y) ** 2) / width**2) ** -3


def crowd(count: int, seed: int, shape: tuple[int, int]) -> torch.Tensor:
    """Many stars of the same kind, each on the middle of a pixel."""
    x, y, bright = torch.rand(3, count, generator=draw(seed), dtype=torch.float64)
    peaks = torch.zeros(shape, dtype=torch.float64)
    place = (y * shape[0]).long(), (x * shape[1]).long()
    peaks[place] = NOISE * 3 * 1000 ** (bright**3)
    far, one = grid(*shape), torch.zeros(shape, dtype=torch.float64)
    for size, away in zip(shape, far, strict=True):
        one += torch.minimum(away, size - away) ** 2
    one = (1 + one / 3.92**2) ** -3
    return torch.fft.irfft2(torch.fft.rfft2(peaks) * torch.fft.rfft2(one), shape)


def expose(light: torch.Tensor, seed: int, sky: float = SKY) -> torch.Tensor:
    """Photon and read noise, and the full well with its bleed along the columns."""
    r = draw(1000 + seed)
    electrons = torch.poisson((light + sky) * GAIN, generator=r)
    electrons += READ * torch.randn(light.shape, generator=r, dtype=torch.float64)
    return (electrons / GAIN).clamp(max=1.02 * FULL).float()


def trail(
    peak: float, start: tuple, end: tuple, fwhm: float = 6.0, shape=(ROWS, COLUMNS)
) -> torch.Tensor:
    """A straight line of light; the peak is in units of the noise of the sky."""
    y, x = grid(*shape)
    (xa, ya), (xb, yb) = start, end
    length = math.dist(start, end)
    away = ((x - xa) * (yb - ya) - (y - ya) * (xb - xa)) / length
    return NOISE * peak * torch.exp(-0.5 * (away * 2.35482 / fwhm) ** 2)


def with_wings(
    start: tuple, end: tuple, aside: float = 0.0, shape=(ROWS, COLUMNS)
) -> torch.Tensor:
    """A line of light with the wings of a star and a width of 5 pixels. Its peak is one."""
    y, x = grid(*shape)
    (xa, ya), (xb, yb) = start, end
    away = ((x - xa) * (yb - ya) - (y - ya) * (xb - xa)) / math.dist(start, end)
    core = 5 / (2 * math.sqrt(math.sqrt(2) - 1))
    return (1 + ((away - aside) / core) ** 2) ** -2


def rays(count: int, seed: int) -> torch.Tensor:
    """Straight tracks up to 12 pixels long. Each pixel gets 60 to 1500 units per pixel of
    the length that runs through it."""
    r = draw(2000 + seed)
    hits = torch.zeros(ROWS, COLUMNS, dtype=torch.float64)
    for _ in range(count):
        x, y, a, long, bright = (float(v) for v in torch.rand(5, generator=r))
        x, y, a = 16 + x * (COLUMNS - 32), 16 + y * (ROWS - 32), a * math.pi
        for step in torch.arange(0, 1 + 11 * long**2, 0.05).tolist():
            place = round(y + step * math.sin(a)), round(x + step * math.cos(a))
            hits[place] += 0.05 * 60 * 25**bright
    return hits


def flagged(defects: Defects, bit: QualityBit) -> torch.Tensor:
    return (defects.bits & int(bit)) > 0


def off_line(line: Line, start: tuple, end: tuple) -> float:
    """Largest distance of the ends of a line from the true one."""
    (xa, ya), (xb, yb) = start, end
    length = math.dist(start, end)
    return max(
        abs((x - xa) * (yb - ya) - (y - ya) * (xb - xa)) / length
        for x, y in (line.start, line.end)
    )


# ------------------------------------------------------------------ everything at once
START, END = (-40.0, 130.0), (700.0, 610.0)


@pytest.fixture(scope="module")
def scene():
    """An exposure with one of each: its parts, and what was found."""
    sky = stars(60, 1)
    line = trail(1.2, START, END)
    hits = rays(40, 1)
    well = star(420.0, 200.0, 5e5, 3.9, sky)
    image = expose(sky + line + well, 1)
    image[100:330, 419:422] = 1.02 * FULL  # the bleed of the well
    image += hits.float()
    image[:, 77] += 3 * NOISE
    image[:, 501] += 0.3 * NOISE
    image[512, 320:] -= 4 * NOISE
    image[640:643, 200:203] = 0.0
    image[700:706, 90:96] = 0.0
    image[50, 60], image[50, 62] = torch.nan, torch.inf
    before = image.clone()
    found = find_defects(image, DETECTOR)
    return dict(image=image, before=before, sky=sky, line=line, hits=hits, found=found)


def test_the_image_is_not_changed(scene):
    assert torch.equal(scene["image"].nan_to_num(-1), scene["before"].nan_to_num(-1))


def test_each_defect_gets_its_bit(scene):
    found = scene["found"]
    bad = flagged(found, QualityBit.BAD_PIXEL)
    assert bad[:, 77].all() and not bad[:, 75].any() and not bad[:, 79].any()
    assert bad[512, 320:].all() and not bad[512, 100:200].any()
    assert bad[50, 60] and bad[640:643, 200:203].all() and bad[700:706, 90:96].all()
    full = flagged(found, QualityBit.SATURATED)
    assert full[100:330, 420].all() and not full[400:, 420].any()
    # The faint column is not flagged, but known.
    assert bad[:, 501].sum() < 10
    (faint,) = [c for c in found.columns if c.x == 501]
    assert abs(faint.level - 0.3) < 0.1 and faint.last - faint.first > 0.8 * ROWS


def test_cosmic_rays_are_found_and_stars_are_not(scene):
    found = scene["found"].bits & int(QualityBit.COSMIC_RAY)
    clear = scene["found"].bits & int(QualityBit.SATURATED | QualityBit.BAD_PIXEL) == 0
    hit = (scene["hits"] > 5 * NOISE) & clear
    assert (found[hit] > 0).float().mean() > 0.95
    starlight = (scene["sky"] > 3 * NOISE) & (scene["hits"] == 0) & clear
    beside = torch.nn.functional.max_pool2d(scene["hits"][None], 3, 1, 1)[0] > 0
    assert (found[starlight & ~beside] > 0).sum() <= 2


def test_the_trail_is_found_with_its_place_and_its_light(scene):
    found = scene["found"]
    (line,) = found.trails
    assert off_line(line, START, END) < 0.5
    assert abs(line.fwhm - 6) < 1.5
    assert abs(line.peak / 1.2 - 1) < 0.15
    streak = flagged(found, QualityBit.STREAK)
    bright = scene["line"] > 0.6 * NOISE
    assert streak[bright].float().mean() > 0.97
    assert not streak[scene["line"] < 1e-3 * NOISE].any()
    here = scene["line"] > 0.05 * NOISE
    model = found.mean()[here].double()
    assert abs(float(model.sum() / scene["line"][here].sum()) - 1) < 0.1
    assert float((model - scene["line"][here]).std()) < 0.12 * NOISE


def test_the_stars_tell_their_width(scene):
    """The core of a star with these wings is 6 percent narrower than the star."""
    assert 0.85 < scene["found"].fwhm / 4.0 < 1.05


def test_weights_offer_the_three_choices(scene):
    found, image = scene["found"], scene["image"]
    hard = found.ivar(image)
    assert ((hard == 0) == (found.bits != 0)).all()
    quiet = (found.bits == 0) & (scene["sky"] < 0.1 * NOISE) & (scene["line"] < 1e-3)
    assert abs(float(hard[quiet].median()) * NOISE**2 - 1) < 0.1
    soft = found.ivar(image, soft=True)
    good = found.bits == 0
    assert (soft[good] <= hard[good]).all() and (soft[good] > 0).all()
    ray = flagged(found, QualityBit.COSMIC_RAY) & (
        (found.bits & ~int(QualityBit.COSMIC_RAY)) == 0
    )
    assert (soft[ray] < 0.51 * found.ivar(image, ignore=QualityBit(0))[ray]).all()
    kept = found.ivar(
        image,
        ignore=QualityBit.BAD_PIXEL | QualityBit.SATURATED | QualityBit.COSMIC_RAY,
    )
    streak = flagged(found, QualityBit.STREAK) & (hard == 0)
    assert (kept[streak] > 0).float().mean() > 0.9
    product = build_weight_product(hard, found.bits, producer={"name": "defects"})
    assert ((product.weight == 0) == (hard == 0)).all()


def test_the_noise_of_stars_can_be_left_to_the_fit(scene):
    found, image = scene["found"], scene["image"]
    peak = scene["sky"].argmax()
    with_stars, without = found.variance(image), found.variance()
    assert torch.isfinite(with_stars).all()
    assert with_stars.view(-1)[peak] > 1.2 * without.view(-1)[peak]
    assert abs(float(without.view(-1)[peak]) / NOISE**2 - 1) < 0.2


def test_a_restored_image_knows_how_well_it_guesses(scene):
    found, image = scene["found"], scene["image"]
    clean, variance = found.restored(image)
    good = found.bits == 0
    assert torch.equal(clean[good], (image - found.mean())[good])
    full = flagged(found, QualityBit.SATURATED)
    assert torch.equal(clean[full], image[full]) and torch.isinf(variance[full]).all()
    assert torch.isfinite(clean).all() and (variance > 0).all()
    guess = torch.isfinite(variance) & flagged(
        found, QualityBit.COSMIC_RAY | QualityBit.BAD_PIXEL
    )
    # The bright column and nearly all hits are guessed, and so is light under the trail.
    assert guess[:, 77].float().mean() > 0.97
    assert guess[scene["hits"] > 5 * NOISE].float().mean() > 0.9
    miss = (clean - SKY - scene["sky"])[guess] / variance[guess].sqrt()
    assert abs(float(miss.median())) < 0.3
    assert (miss.abs() < 3).float().mean() > 0.97
    assert float(variance[guess].median()) < 0.5 * NOISE**2


def test_a_star_with_a_hit_on_its_core_is_guessed_well():
    """Two percent of its light is lost at most, and each guess knows its own error."""
    place = [(x, y) for y in range(40, ROWS - 40, 48) for x in range(40, COLUMNS, 48)]
    width = 4.0 / (2 * math.sqrt(2 ** (1 / 3) - 1))
    sky = torch.zeros(ROWS, COLUMNS, dtype=torch.float64)
    for k, (x, y) in enumerate(place):
        peak = NOISE * 30 * 30 ** (k % 7 / 6)
        sky += star(x + 0.13 * (k % 5), y + 0.21 * (k % 3), peak, width, sky)
    image = expose(sky, 31)
    found = find_defects(image, Detector(GAIN, FULL), trails=False)
    hit = torch.zeros_like(found.bits)
    for x, y in place[::2]:
        hit[y - 1 : y + 2, x : x + 2] = int(QualityBit.COSMIC_RAY)
    found = replace(found, bits=hit)
    clean, variance = found.restored(image)
    lost = hit > 0
    miss = (clean - SKY - sky)[lost]
    assert (miss.abs() < 3 * variance[lost].sqrt()).float().mean() > 0.97
    ratios = []
    for x, y in place[::2]:
        around = slice(y - 6, y + 7), slice(x - 6, x + 7)
        ratios.append(float((clean[around] - SKY).sum() / sky[around].sum()))
    ratios = torch.tensor(ratios)
    assert abs(float(ratios.median()) - 1) < 0.02
    # Nothing is known in the middle of a wide hole.
    hit[300:330, 300:330] = int(QualityBit.BAD_PIXEL)
    clean, variance = replace(found, bits=hit).restored(image)
    assert torch.isinf(variance[305:325, 305:325]).all()
    assert (clean[305:325, 305:325] - SKY).abs().max() < 0.3 * NOISE
    with pytest.raises(ValueError, match="width"):
        replace(found, fwhm=None).restored(image)


def test_a_guess_has_the_right_gradient():
    image = expose(stars(12, 33, rows=160, columns=160), 33)
    found = find_defects(image, Detector(GAIN, FULL), fwhm=4.0, trails=False)
    y, x = 80, 70
    bits = torch.zeros_like(found.bits)
    bits[y : y + 2, x : x + 2] = int(QualityBit.COSMIC_RAY)
    found = replace(found, bits=bits)
    known = image.clone().requires_grad_()
    clean, _ = found.restored(known)
    (slope,) = torch.autograd.grad(clean[y, x], known)
    assert (slope[bits > 0] == 0).all() and slope.abs().sum() > 0.1
    way = torch.randn(image.shape, generator=draw(34)) * NOISE
    ahead, behind = (found.restored(image + s * way)[0][y, x] for s in (0.1, -0.1))
    told = float((slope * way).sum())
    assert abs(float(ahead - behind) / 0.2 / told - 1) < 0.05


def test_any_unit_gives_the_same_bits(scene):
    """A power of two changes no digit."""
    unit = 2.0**-40
    detector = Detector(GAIN / unit, FULL * unit, AMPLIFIERS)
    small = find_defects(scene["image"] * unit, detector)
    assert torch.equal(small.bits, scene["found"].bits)
    assert torch.equal(small.mean(), scene["found"].mean() * unit)


# ------------------------------------------------------------------ what is no trail
def test_noise_and_stars_have_no_trails():
    for seed in range(4):
        image = expose(stars(80, 10 + seed), 10 + seed)
        found = find_defects(image, DETECTOR)
        assert not found.trails
        assert flagged(found, QualityBit.COSMIC_RAY).sum() <= 3
        assert not flagged(found, QualityBit.BAD_PIXEL).any()


@pytest.mark.parametrize("count", [1000, 4000])
def test_a_crowd_of_stars_has_no_trails(count):
    image = expose(crowd(count, 14, (1024, 1024)), 14)
    assert not find_defects(image, Detector(GAIN, FULL)).trails


def test_a_galaxy_on_its_edge_and_a_row_of_stars_are_no_trails():
    y, x = grid()
    along = (x - 300) * math.cos(0.5) + (y - 400) * math.sin(0.5)
    away = -(x - 300) * math.sin(0.5) + (y - 400) * math.cos(0.5)
    galaxy = 30 * NOISE * torch.exp(-along.abs() / 60 - (away / 4) ** 2)
    row = sum(
        star(60 + 65 * k, 700 - 71 * k, 40 * NOISE, 3.9, galaxy) for k in range(9)
    )
    for light in (galaxy, row):
        assert not find_defects(expose(light, 5), DETECTOR).trails


@pytest.mark.parametrize("peak, seed", [(1.5, 11), (2.0, 18)])
def test_a_trail_that_stands_out_in_a_crowded_field_is_found(peak, seed):
    """The sources raise the error of its segments, so its signal to noise is low."""
    shape = (1024, 1024)
    light = crowd(1700, seed, shape)
    light += trail(peak, (100.0, 0.0), (640.0, 1023.0), 5.0, shape)
    (line,) = find_defects(expose(light, seed), Detector(GAIN, FULL)).trails
    assert line.snr < 6 < line.chord
    assert math.dist(line.start, (100, 0)) < 8 and math.dist(line.end, (640, 1023)) < 8


def test_the_spike_of_a_star_is_no_trail():
    y, x = grid()
    well = star(300.0, 380.0, 3e6, 3.9, x)
    along = ((x - 300) + (y - 380)) / math.sqrt(2)
    away = ((x - 300) - (y - 380)) / math.sqrt(2)
    spike = 4e4 * NOISE / (400 + along**2) * torch.exp(-((away / 2.5) ** 2))
    found = find_defects(expose(well + spike, 6), DETECTOR)
    assert not found.trails
    assert any(line.kind == "spike" for line in found.lines)


def test_the_spike_of_a_giant_star_is_no_trail():
    """It is brighter at the border than near the star."""
    shape = (1536, 1280)
    y, x = grid(*shape)
    away = ((x - 700) ** 2 + (y - 800) ** 2).sqrt()
    light = 1.1 * FULL * (away < 60) + 300 * NOISE * (60 / away.clamp_min(60)) ** 3
    spike = trail(2.0, (0.0, 675.0), (1279.0, 903.0), 6.0, shape)
    light += spike * (1 + 1.5 * ((x - 700).abs() > 460))
    found = find_defects(expose(light, 9), Detector(GAIN, FULL))
    assert not found.trails
    assert any(line.kind == "spike" for line in found.lines)


@pytest.mark.parametrize("aside", [0.0, 14.0])
def test_a_ray_of_a_bright_star_is_no_trail(aside):
    """It goes out to one side only, and need not come from the very middle of the star."""
    y, x = grid(1536, 1280)
    away = ((x - 900) ** 2 + (y - 400) ** 2).sqrt()
    light = 1.1 * FULL * (away < 30) + 300 * NOISE * (30 / away.clamp_min(30)) ** 3
    along = 0.65 * (900 - x) + 0.76 * (y - 400)
    across = 0.76 * (x - 900) + 0.65 * (y - 400) - aside
    ray = 3 * NOISE * (along > 0) / (1 + (along / 500) ** 2)
    light += ray * torch.exp(-((across / 3.6) ** 2))
    found = find_defects(expose(light, 3), Detector(GAIN, FULL))
    assert not found.trails
    assert any(line.kind == "spike" for line in found.lines)


def test_the_charge_that_runs_from_a_star_makes_its_spike_no_trail():
    """It runs along the columns, close to the spike, and fills wells as a trail does."""
    y, x = grid(1536, 640)
    well = star(300.0, 700.0, 3e6, 3.9, x)
    away = x - 300 - 0.05 * (y - 700)
    spike = 4e4 * NOISE / (400 + (y - 700) ** 2) * torch.exp(-((away / 2.5) ** 2))
    image = expose(well + spike, 6)
    image[450:950, 298:302] = 1.02 * FULL
    found = find_defects(image, Detector(GAIN, FULL))
    assert not found.trails
    assert any(line.kind == "spike" for line in found.lines)


def test_the_charge_that_runs_along_the_rows_is_no_trail():
    """That of a very bright star does so once it has reached the register."""
    image = expose(star(300.0, 380.0, 3e6, 3.9, grid()[0]) + stars(40, 16), 16)
    image[374:386, 120:] = 1.02 * FULL
    found = find_defects(image, DETECTOR)
    assert not found.trails
    assert flagged(found, QualityBit.SATURATED)[374:386, 120:].all()


def test_a_line_that_fades_from_the_border_is_no_trail():
    """The star that makes it is not on the detector."""
    shape, start, end = (1536, 1280), (-20.0, 500.0), (1300.0, 900.0)
    light = trail(8.0, start, end, 5.0, shape) * torch.exp(-grid(*shape)[1] / 300)
    image = expose(light + stars(60, 26, 4.0, *shape), 26)
    found = find_defects(image, Detector(GAIN, FULL))
    assert not found.trails
    assert any(line.kind == "fading" for line in found.lines)


def test_a_line_along_a_column_is_no_trail():
    y, x = grid()
    light = 2 * NOISE * torch.exp(-(((x - 250 - 0.002 * y) / 2.5) ** 2))
    assert not find_defects(expose(light, 7), DETECTOR).trails


@pytest.mark.parametrize(
    "seed, first, last, fwhm, peak, bend, lit",
    [
        (20, 1.041, -4.777, 6.434, 1.923, 3.313, (0.099, 0.986)),
        (944, 3.145, -1.593, 17.223, 7.593, 8.653, (0.404, 0.724)),
    ],
)
def test_light_along_the_border_is_no_trail(seed, first, last, fwhm, peak, bend, lit):
    """The centre of the line leaves the detector before the light does."""
    shape = (512, 1024)
    y, x = grid(*shape)
    u = x / shape[1]
    away = y - first - (last - first) * u - bend * u * (1 - u)
    light = peak * torch.exp(-0.5 * (away * 2.35482 / fwhm) ** 2)
    image = torch.randn(shape, generator=draw(seed))
    image += (light * (u >= lit[0]) * (u <= lit[1])).float()
    (search,) = find_lines([Search(image, torch.ones(shape), ((0, shape[1]),), 4.0)])
    assert all(line.length > 0 and line.kind != "trail" for line in search.lines)


@pytest.mark.parametrize("climb, real", [(20.0, False), (80.0, True)])
def test_a_wide_glow_along_a_border_is_no_trail(climb, real):
    """The offsets of the rows take a part of its light, and the rest looks like a fainter
    line that climbs faster. A trail that climbs by itself keeps its light."""
    shape, start, end = (768, 2048), (0.0, 90.0 - climb / 2), (2047.0, 90.0 + climb / 2)
    light = trail(0.4, start, end, 25.0, shape) + stars(60, 46, 4.0, *shape)
    found = find_defects(expose(light, 46), Detector(GAIN, FULL))
    assert len(found.trails) == real
    for line in found.trails:
        assert off_line(line, start, end) < 4 and abs(line.peak / 0.4 - 1) < 0.15


@pytest.mark.parametrize("waves, kind", [(0.0, "trail"), (0.8, "peaked")])
def test_a_ridge_that_ends_must_stand_out_from_what_is_beside_it(waves, kind):
    """The halo of a very bright star has many ridges, and they end anywhere."""
    shape, start, end = (768, 1024), (300.0, 373.4), (1023.0, 409.55)
    y, x = grid(*shape)
    away = y - 384 - 0.05 * (x - 512)
    light = 2.6 * torch.exp(-0.5 * (away * 2.35482 / 9) ** 2) * (x > 300)
    light += waves * torch.sin(2 * math.pi * away / 61) * (away.abs() < 250) * (x > 250)
    image = torch.randn(shape, generator=draw(1)) + light.float()
    (search,) = find_lines([Search(image, torch.ones(shape), ((0, shape[1]),), 4.0)])
    near = [line.kind for line in search.lines if off_line(line, start, end) < 4]
    assert near == [kind]


def test_a_faint_line_needs_light_along_its_whole_chord():
    shape = (768, 1024)
    residual = torch.randn(shape, generator=draw(2))
    residual += (trail(0.3, (0, 200), (1023, 560), 16.0, shape) / NOISE).float()
    weight, amplifiers = torch.ones(shape), ((0, 1024),)
    (search,) = find_lines([Search(residual, weight, amplifiers, 4.0)])
    (line,) = (line for line in search.lines if line.kind == "trail")
    for ratio, kind in ((line.chord, "trail"), (5.0, "weak")):
        line = replace(line, chord=ratio)
        assert _trails.classify(residual, weight, line, amplifiers) == kind


@pytest.mark.parametrize("seed", [319, 515])
def test_a_line_of_a_weave_has_parallels_further_away(seed):
    """In blue light some thinned detectors show parallels of all strengths. One of them may
    stand far above those beside it."""
    shape, width, random = (768, 1024), 20.0, draw(seed)
    places = torch.arange(-12, 13) + 0.6 * torch.rand(25, generator=random)
    peaks = 0.13 * torch.rand(25, generator=random)
    places[12], peaks[12] = 0.0, 0.14
    away = torch.arange(768.0)[:, None] - 384 - 1.6 * width * places
    ridges = peaks * torch.exp(-0.5 * (away * 2.35482 / width) ** 2)
    noise, weight = torch.randn(shape, generator=random), torch.ones(shape)
    start = Start(0, (0.0, 384.0), (1023.0, 384.0), width)
    for light, alone in ((ridges.sum(1), False), (ridges[:, 12], True)):
        residual = noise + (light - light.mean())[:, None]
        (line,) = fit_lines(
            residual[None],
            weight[None],
            [start],
            reach=80,
            segment=64,
            steps=(0.5, 0.25),
            exact=True,
        )
        assert _trails.prominence(residual, weight, line) > 6
        line = replace(line, chord=5.8)
        assert _trails._stands_alone(residual, weight, line) == alone


@pytest.mark.parametrize("furthest, real", [(36.0, False), (76.0, True)])
def test_a_faint_line_that_stays_near_a_border_may_be_a_glow(furthest, real):
    shape, start, end = (2048, 512), (4.0, 0.0), (furthest, 2047.0)
    light = trail(0.25, start, end, 11.0, shape) + stars(40, 47, 4.0, *shape)
    found = find_defects(expose(light, 47), Detector(GAIN, FULL))
    assert len(found.trails) == real


@pytest.mark.parametrize("amplifiers", [((0, 1024),), ((0, 512), (512, 1024))])
def test_light_along_the_step_between_amplifiers_is_no_trail(amplifiers):
    shape = (2048, 1024)
    light = trail(0.6, (484.0, 0.0), (540.0, 2047.0), 40.0, shape) / NOISE
    image = torch.randn(shape, generator=draw(45)) + light.float()
    (search,) = find_lines([Search(image, torch.ones(shape), amplifiers, 4.0)])
    expected = "trail" if len(amplifiers) == 1 else "axis"
    assert [line.kind for line in search.lines] == [expected]


def test_what_runs_along_the_columns_and_is_no_trail():
    shape = (1536, 320)
    y, x = grid(*shape)
    block = 2 * NOISE * ((x > 60) & (x < 66))
    steps = 2 * NOISE * ((x == 200 + y // 512) | (x == 90) * (y > 700))
    well = star(150.0, 700.0, 3e6, 3.9, x)
    away = x - 150 - 0.01 * (y - 700)
    spike = 4e4 * NOISE / (400 + (y - 700) ** 2) * torch.exp(-((away / 2.5) ** 2))
    for light in (block, steps, well + spike):
        image = expose(light + stars(30, 37, 4.0, *shape), 37)
        assert not find_defects(image, Detector(GAIN, FULL)).trails


def test_what_runs_along_the_rows_and_is_no_trail():
    y, x = grid()
    ridge = 3 * NOISE * torch.exp(-(((y - 400) / 2.5) ** 2))
    one = ridge * (x < 320)  # in one amplifier
    stripe = 0.4 * NOISE * torch.exp(-(((y - 400) / 10) ** 2))  # of the flat field
    hum = 0.5 * NOISE * torch.sin(y * 2 * math.pi / 11)  # of the electronics
    well = star(300.0, 400.0, 3e6, 3.9, x)
    spike = 4e4 * NOISE / (400 + (x - 300) ** 2) * torch.exp(-(((y - 400) / 2.5) ** 2))
    for light in (one, stripe, hum, well + spike):
        found = find_defects(expose(light + stars(40, 8), 8), DETECTOR)
        assert not found.trails


@pytest.mark.parametrize("above, below", [(1.0, 0.4), (3.0, 0.0), (0.8, 0.8)])
def test_two_bright_rows_are_no_trail(above, below):
    """Two blocks of the detector meet there. No light is sharper than the stars."""
    image = expose(stars(50, 72), 72)
    image[400] += above * NOISE
    image[401] += below * NOISE
    found = find_defects(image, Detector(GAIN, FULL))
    assert not found.trails
    assert flagged(found, QualityBit.BAD_PIXEL)[400].all()


def test_the_spike_of_a_star_with_a_masked_core_is_no_trail():
    """Its full wells tell that it is one, and a mask often leaves them out."""
    y, x = grid()
    well = star(300.0, 400.0, 3e6, 3.9, x)
    away = (y - 400) - 0.6 * (x - 300)
    spike = 4e4 * NOISE / (400 + (x - 300) ** 2) * torch.exp(-((away / 2.5) ** 2))
    image = expose(well + spike + stars(40, 8), 8)
    core = (x - 300) ** 2 + (y - 400) ** 2 < 100
    assert image[~core].max() < 0.9 * FULL
    found = find_defects(image, Detector(GAIN, FULL), mask=~core)
    assert [line.kind for line in found.lines] == ["spike"]


def striped(seed: int, strength: float) -> torch.Tensor:
    """Every row is off by itself, and a little like its neighbours."""
    rows = torch.randn(ROWS + 4, generator=draw(100 + seed)).unfold(0, 5, 1).sum(1)
    return strength * NOISE * rows[:, None] / math.sqrt(5)


@pytest.mark.parametrize("seed", [1, 3])
def test_stripes_of_the_readout_are_no_trail(seed):
    image = expose(stars(40, seed), seed) + striped(seed, 0.6)
    assert not find_defects(image, Detector(GAIN, FULL)).trails


def test_a_trail_along_the_rows_is_found_between_stripes():
    line = trail(6.0, (0.0, 400.0), (COLUMNS - 1.0, 410.0), 5.0)
    image = expose(stars(40, 1) + line, 1) + striped(1, 0.6)
    (found,) = find_defects(image, Detector(GAIN, FULL)).trails
    assert off_line(found, (0.0, 400.0), (COLUMNS - 1.0, 410.0)) < 1


# ------------------------------------------------------------------ trails along the axes
@pytest.mark.parametrize("climb", [0.0, 5.0, 25.0])
def test_a_trail_along_the_rows_keeps_its_light(climb):
    """The offset of each row is not told from it by a sum along the row."""
    start, end = (0.0, 380.3), (COLUMNS - 1.0, 380.3 + climb)
    light = trail(1.5, start, end, 5.0)
    hum = 0.2 * NOISE * torch.sin(torch.arange(ROWS) * 2 * math.pi / 7.3)
    image = expose(light + stars(50, 27), 27)
    image[:, :320] += hum[:, None].float()
    found = find_defects(image, DETECTOR)
    (line,) = found.trails
    assert off_line(line, start, end) < 0.6
    assert abs(float(found.mean().sum() / light.sum()) - 1) < 0.08
    masked = flagged(found, QualityBit.STREAK)
    assert masked[light > 0.5 * NOISE].float().mean() > 0.98
    # The offsets of the other rows are known all the same.
    assert found.rows is not None
    away = (torch.arange(ROWS) - 390).abs() > 40
    known = found.rows[0].double()[away] * found.background.typical_noise()
    agree = torch.corrcoef(torch.stack((known, hum.double()[away])))[0, 1]
    assert float(agree) > 0.8


def test_two_trails_along_the_rows_are_found():
    ends = [((0.0, y), (COLUMNS - 1.0, y + 3)) for y in (200.0, 236.0)]
    light = trail(12.0, *ends[0], fwhm=5.0) + trail(3.0, *ends[1], fwhm=5.0)
    found = find_defects(expose(light + stars(50, 28), 28), DETECTOR)
    bright, faint = sorted(found.trails, key=lambda line: -line.peak)
    assert off_line(bright, *ends[0]) < 0.5 and off_line(faint, *ends[1]) < 0.5
    assert abs(faint.peak / 3 - 1) < 0.15


@pytest.mark.parametrize(
    "climb, peak",
    [(0.0, 3.0), (2.0, 40.0), (20.0, 3.0), (50.0, 20.0), (66.0, 40.0), (90.0, 60.0)],
)
def test_a_trail_close_to_the_columns_is_no_bad_column(climb, peak):
    """That of a satellite on a polar orbit. Bad columns beside it are still found."""
    shape, start, end = (2304, 320), (120.3, 0.0), (120.3 + climb, 2303.0)
    light = trail(peak, start, end, 5.0, shape)
    image = expose(light + stars(50, 36, 4.0, *shape), 36)
    image[:, 250] += 3 * NOISE
    image[:, 60:63] += 2 * NOISE
    found = find_defects(image, Detector(GAIN, FULL))
    (line,) = found.trails
    assert off_line(line, start, end) < 0.3
    assert abs(float(found.mean().sum() / light.sum()) - 1) < 0.05
    assert flagged(found, QualityBit.STREAK)[light > 0.7 * NOISE].float().mean() > 0.98
    bad = flagged(found, QualityBit.BAD_PIXEL)
    assert bad[:, 250].all() and bad[:, 60:63].all() and bad.sum() < 4.1 * shape[0]


def cut_trail(peak, middle, climb, lit, steep, shape) -> torch.Tensor:
    """A trail near the columns, or near the rows, that is lit on a part of them."""
    y, x = grid(*shape)
    along, across = (y, x) if steep else (x, y)
    first, last = lit
    centre = middle + climb * ((along - first) / (last - first) - 0.5)
    light = torch.exp(-0.5 * ((across - centre) * 2.35482 / 5) ** 2)
    return NOISE * peak * light * ((along >= first) & (along <= last))


@pytest.mark.parametrize("steep", [True, False])
@pytest.mark.parametrize(
    "peak, climb, lit", [(2.0, 0.0, (400, 1100)), (12.0, 6.0, (650, 1535))]
)
def test_a_trail_along_an_axis_may_begin_and_end_on_the_detector(
    steep, peak, climb, lit
):
    """That of a geostationary satellite on a short exposure. It stops at once."""
    shape = (1536, 1536)
    light = cut_trail(peak, 700.3, climb, lit, steep, shape)
    image = expose(light + stars(80, 40, 4.0, *shape), 40)
    found = find_defects(image, Detector(GAIN, FULL))
    (line,) = found.trails
    ends = sorted((line.path.first, line.path.last))
    assert max(abs(a - b) for a, b in zip(ends, lit, strict=True)) <= 32
    assert line.path.steep == steep and abs(line.fwhm / 5 - 1) < 0.25
    masked = flagged(found, QualityBit.STREAK)
    assert masked[light > 0.7 * NOISE].float().mean() > 0.97
    assert not flagged(found, QualityBit.BAD_PIXEL)[light > 0].any()
    # The light is known by segments of 32 pixels, also where one is lit in part.
    assert abs(float(found.mean().sum() / light.sum()) - 1) < 0.1


@pytest.mark.parametrize("lit, trails", [((3700, 3900), 0), ((3600, 3930), 1)])
@pytest.mark.parametrize("seed", [1, 2])
def test_a_streak_near_a_border_is_as_long_as_its_light(lit, trails, seed):
    """A line is drawn up to a border near its end. What is drawn has no light."""
    image = expose(cut_trail(10.0, 200.3, 1.0, lit, True, (4096, 400)), seed)
    assert len(find_defects(image, Detector(GAIN, FULL)).trails) == trails


def test_a_few_stars_in_a_column_are_no_solid_line():
    """A short line as wide as a star has few pixels, and is looked at all the same."""
    y, x = grid(1024, 400)
    stars_there = sum(star(200.0, row, 3000.0, 3.0, x) for row in (580.0, 610.0, 640.0))
    streak = 10 * torch.exp(-0.5 * ((x - 200) * 2.35482 / 3) ** 2)
    streak = streak * ((y >= 550) & (y <= 870))
    for light, low, high in ((stars_there, -0.1, 0.1), (streak, 0.6, 0.9)):
        residual = (expose(NOISE * light, 3) - SKY) / NOISE
        weight = torch.ones_like(residual)
        (line,) = fit_lines(
            residual[None],
            weight[None],
            [Start(0, (200.0, 550.0), (200.0, 870.0), 5.0)],
            reach=40,
            segment=32,
            steps=(0.5, 0.25),
        )
        assert low < _trails.solid(residual, weight, line) < high


@pytest.mark.parametrize("steep", [True, False])
def test_what_the_detector_does_along_an_axis_is_no_trail(steep):
    """Bad columns and rows have sharp sides, and the spike of a star fades."""
    shape = (1536, 1536)
    y, x = grid(*shape)
    along, across = (y, x) if steep else (x, y)
    lit = (along > 400) & (along < 1100)
    block = 3 * NOISE * ((across - 700).abs() < 2.5) * lit
    ramp = 3 * NOISE * ((across - 700).abs() < 1.5) * lit
    ramp = ramp + NOISE * ((across - 700).abs() == 2) * lit
    spike = (
        2e4
        * NOISE
        / (900 + (along - 700) ** 2)
        * torch.exp(-(((across - 700) / 2.5) ** 2))
    )
    for light in (block, ramp, spike + star(700.0, 700.0, 3e5, 3.9, x)):
        image = expose(light + stars(80, 41, 4.0, *shape), 41)
        assert not find_defects(image, Detector(GAIN, FULL)).trails


@pytest.mark.parametrize("seed", [1, 2])
def test_a_larger_star_does_not_hide_the_one_of_a_spike(seed):
    """Both stand on the same column. The spike belongs to the star in its middle."""
    y, x = grid(1536, 400)
    spike = 8 * NOISE * (1 - (y - 700).abs() / 240).clamp_min(0)
    spike = spike * torch.exp(-0.5 * ((x - 200) * 2.35482 / 6) ** 2)
    light = spike + star(200.0, 700.0, 3e5, 3.9, x) + star(200.0, 1300.0, 3e8, 3.9, x)
    assert not find_defects(expose(light, seed), Detector(GAIN, FULL)).trails


# ------------------------------------------------------------------ many and bright trails
def test_a_train_of_satellites_is_found():
    """Parallel trails, closer to one another than a fit reads."""
    ends = [((-10.0, 100.0 + 40 * k), (650.0, 340.0 + 40 * k)) for k in range(10)]
    light = sum(trail(2.0, *e, fwhm=5.0) for e in ends)
    found = find_defects(expose(light + stars(50, 35), 35), DETECTOR)
    assert len(found.trails) == len(ends)
    assert all(min(off_line(line, *e) for line in found.trails) < 1 for e in ends)
    assert flagged(found, QualityBit.STREAK)[light > NOISE].float().mean() > 0.95


def test_a_search_ends_after_so_many_trails(monkeypatch):
    """An image that reaches the limit gets its result too."""
    monkeypatch.setattr(_trails, "_TRAIN", 2)
    ends = [((-10.0, 100.0 + 150 * k), (650.0, 300.0 + 150 * k)) for k in range(3)]
    light = sum(trail(4.0, *e, fwhm=5.0) for e in ends)
    assert len(find_defects(expose(light, 36), DETECTOR).trails) >= 2


@pytest.mark.parametrize(
    ("peak", "wide", "climb"),
    [(300.0, 0, 300.0), (2500.0, 0, 300.0), (200.0, 24, 300.0), (2000.0, 0, 9.0)],
)
def test_a_very_bright_trail_is_masked_as_a_whole(peak, wide, climb):
    """It has the wings of a star, which are far brighter than the noise. The telescope sees
    what is near as a disc, so many pixels wide."""
    start, end = (0.0, 250.0), (COLUMNS - 1.0, 250.0 + climb)
    light = sum(
        math.sqrt(1 + wide**2 / 4 - k**2) * with_wings(start, end, k)
        for k in range(-(wide // 2), wide // 2 + 1)
    )
    light *= NOISE * peak / light.max()
    found = find_defects(expose(light + stars(50, 38), 38), DETECTOR)
    (line,) = found.trails
    assert off_line(line, start, end) < 0.5
    assert abs(line.fwhm / max(5, 0.87 * wide) - 1) < 0.3
    assert (found.bits[light > NOISE] > 0).float().mean() > 0.99
    assert abs(float(found.mean().sum() / light.sum()) - 1) < 0.03


@pytest.mark.parametrize(
    "peak, start, end",
    [
        (1.0, (0.0, 200.0), (COLUMNS - 1.0, 500.0)),
        (3.0, (0.0, 200.0), (COLUMNS - 1.0, 500.0)),
        (30.0, (0.0, 200.0), (COLUMNS - 1.0, 500.0)),
        (3.0, (0.0, 40.0), (COLUMNS - 1.0, 740.0)),
        (3.0, (300.0, 0.0), (340.0, ROWS - 1.0)),  # near the columns, as a bleed is
        (3.0, (0.0, 400.0), (COLUMNS - 1.0, 430.0)),
    ],
)
def test_a_trail_that_fills_the_wells_is_one_trail(peak, start, end):
    """The full wells are left out of all else, and what is beside them looks like two."""
    light = FULL * peak * with_wings(start, end)
    found = find_defects(expose(light + stars(50, 39), 39), DETECTOR)
    (line,) = found.trails
    assert off_line(line, start, end) < 0.5
    masked = flagged(found, QualityBit.STREAK)
    assert masked[light > NOISE].all() and not masked[light < 0.05 * NOISE].any()
    wings = (light > NOISE) & (light < FULL / 2)
    assert abs(float(found.mean()[wings].sum() / light[wings].sum()) - 1) < 0.1


@pytest.mark.parametrize("slope", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("steep", [True, False])
def test_the_pixels_of_a_line_reach_as_far_in_every_direction(slope, steep):
    size, across = (ROWS, COLUMNS) if steep else (COLUMNS, ROWS)
    path = Path(steep, size, (across / 2, slope * size / 2, 0.0), 0, size - 1, 32)
    rows, columns, away, _ = path.pixels((ROWS, COLUMNS), 40.0, torch.device("cpu"))
    y, x = grid()
    along, aside = (y - ROWS / 2, x - COLUMNS / 2)[:: 1 if steep else -1]
    distance = (aside - slope * along) / math.sqrt(1 + slope**2)
    found = torch.zeros(ROWS, COLUMNS, dtype=torch.bool)
    found[rows, columns] = True
    middle = along.abs() < 200
    assert torch.equal(found[middle], distance.abs()[middle] <= 40)
    assert torch.allclose(away.double(), distance[rows, columns], atol=1e-3)


@pytest.mark.parametrize("peak", [0.05, 0.97])
def test_a_trail_at_45_degrees_is_masked_with_its_wings(peak):
    """The pixels keep their distances from it, half a pixel or none on either side."""
    start, end = (0.0, 64.5), (COLUMNS - 1.0, 64.5 + COLUMNS - 1)
    light = FULL * peak * with_wings(start, end)
    (line,) = (found := find_defects(expose(light, 41), DETECTOR)).trails
    assert off_line(line, start, end) < 0.5
    assert flagged(found, QualityBit.STREAK)[light > NOISE].all()


@pytest.mark.parametrize(
    "half, places",
    [
        (8, ((280, 190, 140), (330, 590, 140))),
        (3, ((320, 200, 65), (280, 460, 150))),  # a fit may bend from one to the other
    ],
)
def test_a_line_through_the_charge_of_two_stars_is_no_trail(half, places):
    """It stays in the full wells of each one for long, because they are close to it."""
    y, x = grid()
    light = stars(50, 39)
    for column, row, reach in places:
        light += star(column, row, 3 * FULL, 5.0, light)
        light[(abs(x - column) < half) & (abs(y - row) < reach)] = 1.02 * FULL
    assert not find_defects(expose(light, 39), DETECTOR).trails


@pytest.mark.parametrize("peak, rest", [(3.0 * FULL, 20.0), (1000.0 * NOISE, 0.0)])
def test_a_flare_is_masked_as_a_whole(peak, rest):
    """A satellite shines for a moment, and fills the wells or not. It is no star, although
    its light fades to both sides."""
    shape, start, end = (1536, 1280), (-20.0, 500.0), (1300.0, 900.0)
    flare = torch.exp(-0.5 * ((grid(*shape)[1] - 600) / 90) ** 2)
    light = (peak * flare + rest * NOISE) * with_wings(start, end, shape=shape)
    image = expose(light + stars(60, 29, 4.0, *shape), 29)
    found = find_defects(image, Detector(GAIN, FULL))
    (line,) = found.trails
    assert off_line(line, start, end) < 0.5
    assert flagged(found, QualityBit.STREAK)[light > NOISE].float().mean() > 0.99


# ------------------------------------------------------------------ faint and wide trails
@pytest.mark.parametrize(
    ("peak", "fwhm", "start", "end"),
    [
        (0.5, 6.0, (100.0, -10.0), (500.0, 800.0)),
        (0.45, 25.0, (-10.0, 600.0), (650.0, 90.0)),
        (30.0, 4.5, (30.0, -10.0), (610.0, 790.0)),
    ],
)
def test_faint_wide_and_bright_trails_are_found(peak, fwhm, start, end):
    image = expose(stars(50, 20) + trail(peak, start, end, fwhm), 20)
    (line,) = find_defects(image, DETECTOR).trails
    assert off_line(line, start, end) < max(0.6, 0.2 * fwhm)
    assert abs(line.peak / peak - 1) < 0.3


@pytest.mark.parametrize(
    "fwhm, peak, seed", [(8, 0.4, 41), (8, 0.4, 42), (20, 0.3, 41)]
)
def test_a_faint_trail_is_found_when_the_stars_are_left_out(fwhm, peak, seed):
    """The light of 2000 of them hides it from a search that looks at all pixels."""
    shape, start, end = (1536, 1280), (-20.0, 300.0), (1300.0, 1180.0)
    light = trail(peak, start, end, fwhm, shape)
    image = expose(light + crowd(2000, seed, shape), seed)
    defects = find_defects(image, Detector(GAIN, FULL))
    (line,) = defects.lines
    assert line.kind == "trail" and off_line(line, start, end) < 2
    assert abs(float(defects.mean().sum() / light.sum()) - 1) < 0.25


@pytest.mark.parametrize("fwhm, peak", [(40.0, 1.5), (50.0, 1.2)])
def test_a_bright_wide_trail_keeps_its_width_and_its_light(fwhm, peak):
    """The finest scale sees it first, but is too narrow for it, and it fills so much of the
    cells of the sky that they take a part of its light."""
    shape, start, end = (1536, 1280), (-20.0, 300.0), (1300.0, 1180.0)
    light = trail(peak, start, end, fwhm, shape)
    image = expose(light + stars(60, 21, 4.0, *shape), 21)
    defects = find_defects(image, Detector(GAIN, FULL))
    (line,) = defects.trails
    assert off_line(line, start, end) < 4
    assert abs(line.fwhm / fwhm - 1) < 0.15 and abs(line.peak / peak - 1) < 0.07
    assert abs(float(defects.mean().sum() / light.sum()) - 1) < 0.04


@pytest.mark.parametrize("bright", [1.5, 6.0])
def test_a_satellite_that_turns_is_found(bright):
    """Its light grows along the way, but there is light everywhere."""
    shape, start, end = (1536, 1280), (-20.0, 500.0), (1300.0, 900.0)
    share = (grid(*shape)[1] / shape[1] - 0.8).clamp_min(0) / 0.2
    light = trail(1.0, start, end, 6.0, shape) * (0.3 + share * (bright - 0.3))
    image = expose(light + stars(60, 24, 4.0, *shape), 24)
    (line,) = find_defects(image, Detector(GAIN, FULL)).trails
    assert off_line(line, start, end) < 1 and line.contrast > 3


@pytest.mark.parametrize("dark, trails", [(1.0, 1), (0.0, 0)])
def test_a_satellite_that_flashes_is_found(dark, trails):
    """It turns, so there are bright flashes, and light between them that never goes out.
    Without that light they are a row of stars."""
    shape, start, end = (1536, 1280), (-20.0, 500.0), (1300.0, 900.0)
    x = grid(*shape)[1]
    flashes = sum(torch.exp(-0.5 * ((x - 90 - 130 * k) / 9) ** 2) for k in range(5))
    share = (dark + flashes * torch.where(x > 400, 20.0, 100.0)) * (x < 700)
    light = trail(4.0, start, end, 5.0, shape) * share
    image = expose(light + stars(60, 31, 4.0, *shape), 31)
    found = find_defects(image, Detector(GAIN, FULL))
    assert len(found.trails) == trails
    for line in found.trails:
        assert off_line(line, start, end) < 1.5 and abs(line.end[0] - 700) < 40
        masked = flagged(found, QualityBit.STREAK)
        assert masked[light > NOISE].float().mean() > 0.95


def test_a_flash_is_found():
    """A satellite that turns, lit for a half of its way over the detector."""
    shape, start, end = (1536, 1280), (-20.0, 500.0), (1300.0, 900.0)
    share = torch.exp(-0.5 * ((grid(*shape)[1] - 400) / 170) ** 2)
    light = trail(30.0, start, end, 5.0, shape) * share
    image = expose(light + stars(60, 29, 4.0, *shape), 29)
    found = find_defects(image, Detector(GAIN, FULL))
    (line,) = found.trails
    assert off_line(line, start, end) < 1.5 and line.length < 1000
    masked = flagged(found, QualityBit.STREAK)
    assert masked[light > NOISE].float().mean() > 0.95


def test_a_trail_that_fades_after_it_began_on_the_detector_is_found():
    """The shutter opens, and then the satellite gets into the shadow of the Earth."""
    shape, start, end = (1536, 1280), (-20.0, 500.0), (1300.0, 900.0)
    x = grid(*shape)[1]
    share = (1 - (x - 750) / 370).clamp(0.1, 1) * (x > 450)
    light = trail(3.0, start, end, 13.0, shape) * share
    found = find_defects(
        expose(light + stars(60, 33, 4.0, *shape), 33), Detector(GAIN, FULL)
    )
    (line,) = found.trails
    assert off_line(line, start, end) < 2 and abs(line.start[0] - 450) < 40
    masked = flagged(found, QualityBit.STREAK)
    assert masked[light > 0.7 * NOISE].float().mean() > 0.95


@pytest.mark.parametrize("fades, trails", [(False, 1), (True, 0)])
def test_a_long_faint_trail_may_cross_a_bright_star(fades, trails):
    """The spike of the star is bright beside it, and lost far away from it. The trail ends on
    the detector as well, and its light comes and goes."""
    shape, start, end = (2560, 1024), (150.0, 0.0), (850.0, 2559.0)
    y = grid(*shape)[0]
    place = 150 + 700 * 600 / 2559
    if fades:
        share = 3 * 3e4 / (150**2 + (y - 600) ** 2)
    else:
        share = 0.4 * (1 - 0.8 * torch.cos(y / 140)) * (y < 2100)
    light = trail(1.0, start, end, 6.0, shape) * share
    light = light + star(place, 600.0, 4e5, 3.9, y) + stars(60, 34, 4.0, *shape)
    found = find_defects(expose(light, 34), Detector(GAIN, FULL))
    assert len(found.trails) == trails
    assert all(off_line(line, start, end) < 2 for line in found.trails)


@pytest.mark.parametrize("tilt", [10.0, 30.0])
@pytest.mark.parametrize("falls", [False, True])
def test_a_streak_near_the_rows_is_a_trail_if_it_stops_at_once(falls, tilt):
    """The spikes of stars lie there too, but they fade until they are lost in the noise."""
    shape, long, place = (1536, 1280), 420, (700.0, 700.0 + tilt)
    x, detector = grid(*shape)[1], Detector(GAIN, FULL)
    line = trail(1.0, (0.0, place[0]), (float(long), place[1]), 6.0, shape)
    share = (long - x if falls else x) / long
    # The light of this one changes sixfold until the shutter closes.
    light = line * 8 * 6**share * (x < long)
    image = expose(light + stars(60, 35, 4.0, *shape), 35)
    (found,) = find_defects(image, detector).trails
    assert off_line(found, (0.0, place[0]), (float(long), place[1])) < 1
    assert found.stops == 1 and abs(found.length / long - 1) < 0.1
    # Nobody knows how it ends if the pixels there cannot be used.
    seen = (x < long) | (x > long + 150)
    assert not find_defects(image, detector, mask=seen).trails
    # A spike.
    light = line * 100 * torch.exp(-(long - x if falls else x) / 100)
    light = light * (x < long) if falls else light
    image = expose(light + stars(60, 35, 4.0, *shape), 35)
    found = find_defects(image, detector, mask=seen if falls else None)
    assert found.lines and not found.trails


@pytest.mark.parametrize(
    "length, row, angle, peak",
    [
        # The strips of the search begin at rows 0, 512 and 1024.
        (400, 512, 55, 40.0),
        (400, 600, 55, 3.0),
        (400, 1024, 80, 3.0),
        (600, 1024, 55, 3.0),
    ],
)
def test_a_streak_is_found_wherever_it_lies(length, row, angle, peak):
    """It begins and ends on the detector, half on one strip and half on the next."""
    shape, a = (1536, 1280), math.radians(angle)
    dx, dy = math.cos(a), math.sin(a)
    middle = (640 + 0.3 * (row - 768), float(row))
    start, end = (
        (middle[0] + s * length / 2 * dx, middle[1] + s * length / 2 * dy)
        for s in (-1, 1)
    )
    y, x = grid(*shape)
    along = (x - start[0]) * dx + (y - start[1]) * dy
    light = trail(peak, start, end, 6.0, shape) * ((along > 0) & (along < length))
    image = expose(light + stars(60, 33, 4.0, *shape), 33)
    found = find_defects(image, Detector(GAIN, FULL))
    (line,) = found.trails
    assert off_line(line, start, end) < 0.5
    assert abs(line.fwhm / 6 - 1) < 0.15 and abs(line.peak / peak - 1) < 0.1
    masked = flagged(found, QualityBit.STREAK)
    assert masked[light > NOISE].float().mean() > 0.98


def test_the_noise_beside_a_bright_streak_does_not_pull_it_aside():
    """The fit begins with a longer strip, and a part of it has no light."""
    shape, a = (1536, 1280), math.radians(55)
    dx, dy = math.cos(a), math.sin(a)
    start, end, begin, stop = (
        (640 + s * dx, 768 + s * dy) for s in (-175.0, 175.0, -255.0, 255.0)
    )
    y, x = grid(*shape)
    along = (x - start[0]) * dx + (y - start[1]) * dy
    light = trail(40.0, start, end, 6.0, shape) / NOISE * ((along > 0) & (along < 350))
    noise = torch.stack([torch.randn(shape, generator=draw(n)) for n in range(4)])
    starts = [Start(n, begin, stop, 6.0) for n in range(4)]
    how = dict(reach=40, segment=32, steps=(1.0, 0.5))
    for line in fit_lines(light.float() + noise, torch.ones(4, *shape), starts, **how):
        assert line is not None and off_line(line, start, end) < 0.3


def test_a_bright_streak_does_not_wait_behind_faint_lines():
    """Faint lines from border to border are fitted first, then the best streaks."""
    fine, *_, widest = SCALES
    faint = [
        Candidate((0.0, 90.0 * k), (1279.0, 90.0 * k), 6.0 + k, 6.0, 1.0, widest)
        for k in range(8)
    ]
    streaks = [
        Candidate((90.0 * k, 0.0), (90.0 * k, 511.0), 0.0, 20.0 + k, 0.0, fine)
        for k in range(3)
    ]
    chosen = _chosen(faint + streaks, [])
    assert chosen == [*faint[:2:-1], *streaks[:0:-1]]
    assert _chosen(faint + streaks, chosen) == [*faint[2::-1], streaks[0]]


@pytest.fixture(scope="module")
def several():
    """Images of two shapes, with one amplifier or two, with a mask or without, and with up
    to three trails."""
    tall = (1024, 512)
    lights = [
        trail(9.0, (-20.0, 40.0), (660.0, 700.0)) + trail(3.0, (0.0, 600.0), (640, 90)),
        torch.zeros(ROWS, COLUMNS, dtype=torch.float64),
        trail(2.0, (130.0, 0.0), (330.0, 1023.0), 30.0, tall),
        trail(2.0, (0.0, 90.0), (639.0, 390.0)),
        trail(6.0, (60.0, 0.0), (460.0, 1023.0), 5.0, tall)
        + trail(8.0, (500.0, 0.0), (90.0, 1023.0), 5.0, tall)
        + trail(9.0, (0.0, 380.0), (511.0, 740.0), 5.0, tall),
        trail(4.0, (0.0, 700.0), (639.0, 60.0)),
        # This one is only found once the stars are left out.
        trail(0.5, (0.0, 150.0), (639.0, 600.0), 8.0) + crowd(300, 68, (ROWS, COLUMNS)),
    ]
    images, detectors, masks = [], [], []
    for n, light in enumerate(lights):
        sky = stars(50, 60 + n, 4.0, *light.shape)
        images.append(expose(light + sky, 60 + n))
        amplifiers = AMPLIFIERS if n in (0, 1, 3) else None
        detectors.append(Detector(GAIN, FULL, amplifiers))
        masks.append(None)
    masks[3] = torch.ones(ROWS, COLUMNS, dtype=torch.bool)
    masks[3][200:260, 100:420] = False
    alone = [
        find_defects(image, detector, mask=mask)
        for image, detector, mask in zip(images, detectors, masks, strict=True)
    ]
    return images, detectors, masks, alone


@pytest.mark.parametrize(
    "together, at_once", [(1, {"cpu": 1}), (3, {"cpu": 1}), (4, {}), (9, {})]
)
def test_images_that_are_searched_together_stay_apart(
    several, monkeypatch, together, at_once
):
    """Without a number for the CPU all proposals are fitted at once, as on a GPU."""
    monkeypatch.setattr(_trails, "_AT_ONCE", at_once)
    *given, alone = several
    images, detectors, masks = given
    assert [len(found.trails) for found in alone] == [2, 0, 1, 1, 3, 1, 1]
    many = find_defects_many(images, detectors, masks=masks, together=together)
    for one, other in zip(alone, many, strict=True):
        assert (one.bits != other.bits).sum() <= 2
        assert torch.equal(one.packed_log_odds, other.packed_log_odds)
        assert [q.kind for q in one.lines] == [q.kind for q in other.lines]
        for line, same in zip(one.trails, other.trails, strict=True):
            assert math.dist(line.start, same.start) < 1e-3
            assert math.dist(line.end, same.end) < 1e-3
            assert same.peak == pytest.approx(line.peak, rel=1e-4)


def test_lines_that_are_fitted_together_do_not_change_each_other():
    """Steep ones are longer than shallow ones, one is off the detector for the most part,
    one is very bright, and many pixels are missing. The air moved all of them."""
    shape = (1024, 512)
    ends = [
        ((100.0, 0.0), (300.0, 1023.0)),
        ((0.0, 300.0), (511.0, 480.0)),
        ((400.0, 0.0), (900.0, 1023.0)),
        ((511.0, 620.0), (0.0, 900.0)),
    ]
    y, x = grid(*shape)
    image = torch.randn(2, *shape, generator=draw(7))
    starts = []
    for n, (((xa, ya), (xb, yb)), peak) in enumerate(zip(ends, (5, 5, 5, 80))):
        dx, dy = ((b - a) / math.dist(*ends[n]) for a, b in ((xa, xb), (ya, yb)))
        along = (x - xa) * dx + (y - ya) * dy
        away = (x - xa) * dy - (y - ya) * dx + 0.7 * torch.sin(along / 40)
        image[n % 2] += peak * torch.exp(-0.5 * (away * 2.35482 / 5) ** 2).float()
        starts.append(Start(n % 2, *ends[n], 6.0, max(peak / 10, 1.0)))
    weight = (torch.rand(2, *shape, generator=draw(5)) > 0.3).float()
    weight[..., 330:420] *= torch.rand(2, shape[0], 90, generator=draw(6)) > 0.8
    how = dict(reach=40, segment=32, steps=(1.0, 0.5))
    together = fit_lines(image, weight, starts, **how)
    for start, line, q in zip(starts, together, ends, strict=True):
        (alone,) = fit_lines(image, weight, [start], **how)
        assert line is not None and alone is not None and off_line(line, *q) < 2
        for name in ("start", "end", "fwhm", "peak", "snr", "length"):
            assert getattr(line, name) == pytest.approx(getattr(alone, name), rel=1e-5)
        assert line.path.wander.abs().max() > 0.3
        for one, other in (
            (line.path.wander, alone.path.wander),
            (line.brightness, alone.brightness),
            (line.error, alone.error),
            (line.places, alone.places),
        ):
            torch.testing.assert_close(one, other, rtol=1e-4, atol=1e-5)


def test_wrong_lists_of_images_are_refused(several):
    images, detectors, masks, _ = several
    with pytest.raises(ValueError, match="same length"):
        find_defects_many(images, detectors[1:])
    with pytest.raises(ValueError, match="same length"):
        find_defects_many(images, detectors, masks=masks[1:])
    with pytest.raises(ValueError, match="together"):
        find_defects_many(images, detectors, together=0)
    with pytest.raises(ValueError, match="at least 128"):
        find_defects_many([images[0], images[1][:100]], detectors[:2])
    assert find_defects_many([], []) == []


def test_the_halo_of_a_star_does_not_pull_a_trail_aside():
    """Its light slopes across the trail, and is brighter."""
    shape, start, end = (1536, 1280), (-20.0, 500.0), (1300.0, 900.0)
    light = trail(0.4, start, end, 6.0, shape) + stars(60, 30, 4.0, *shape)
    y, x = grid(*shape)
    for px, py in ((330.0, 550.0), (880.0, 850.0)):
        away = ((x - px) ** 2 + (y - py) ** 2).sqrt()
        light += 2e4 * NOISE / (3 + away) ** 2.2
    (line,) = find_defects(expose(light, 30), Detector(GAIN, FULL)).trails
    assert off_line(line, start, end) < 1.5 and line.steady > 0.7


def test_a_wide_trail_across_a_corner_is_found():
    shape, start, end = (1536, 1280), (560.0, -10.0), (1290.0, 600.0)
    light = trail(1.3, start, end, 43.0, shape) + stars(60, 22, 4.0, *shape)
    (line,) = find_defects(expose(light, 22), Detector(GAIN, FULL)).trails
    assert off_line(line, start, end) < 4 and line.length < 25 * line.fwhm


@pytest.mark.parametrize("peak, long", [(2.0, 200), (10.0, 230), (100.0, 175)])
def test_a_short_trail_across_a_corner_is_found(peak, long):
    """It is shorter than any line inside the detector may be, but it runs from border to
    border. The same light further inside may be a galaxy on its edge."""
    y, x = grid()
    start, end = (0.0, 0.6 * long), (0.8 * long, 0.0)
    line, sources = trail(peak, start, end, 5.0), stars(60, 26)
    found = find_defects(expose(line + sources, 26), DETECTOR)
    (seen,) = found.trails
    assert off_line(seen, start, end) < 1.5 and seen.length < long + 10
    bright = line > 0.3 * line.max()
    share = float(found.mean()[bright].sum() / line[bright].sum())
    assert abs(share - 1) < 0.1
    masked = flagged(found, QualityBit.STREAK)
    assert masked[line > NOISE].float().mean() > 0.98
    assert not masked[x + y > 2 * long].any()
    line = torch.roll(line * ((x < 0.8 * long) & (y < 0.6 * long)), (300, 250), (0, 1))
    assert not find_defects(expose(line + sources, 26), DETECTOR).trails


def test_a_wide_trail_is_covered_where_it_leaves_the_detector():
    """Its centre leaves through the side, but half of its width is still there."""
    shape, start, end = (1536, 1280), (900.0, -10.0), (1330.0, 1300.0)
    light = trail(1.5, start, end, 40.0, shape)
    image = expose(light + stars(60, 25, 4.0, *shape), 25)
    found = find_defects(image, Detector(GAIN, FULL))
    (line,) = found.trails
    assert all(0 <= x <= 1279 and 0 <= y <= 1535 for x, y in (line.start, line.end))
    assert line.stops == 0
    leaves = int(
        start[1] + (1279 - start[0]) / (end[0] - start[0]) * (end[1] - start[1])
    )
    beyond = light[leaves + 20 :] > 0.5 * NOISE
    assert beyond.sum() > 500
    masked = flagged(found, QualityBit.STREAK)[leaves + 20 :]
    assert masked[beyond].float().mean() > 0.95
    left = (light - found.mean())[leaves + 20 :][beyond]
    assert abs(float(left.mean() / light[leaves + 20 :][beyond].mean())) < 0.15


def test_ripples_of_the_sky_are_no_trail():
    """Stray light and fringes make many parallel ridges, a trail makes one."""
    y, x = grid(1536, 1280)
    phase = 2 * math.pi * (y - 0.03 * x) / 24
    light = 0.35 * NOISE * (1 + phase.sin()) + stars(60, 23, 4.0, 1536, 1280)
    defects = find_defects(expose(light, 23), Detector(GAIN, FULL))
    assert defects.lines and not defects.trails


def measured(ends, fwhm, snr, support, contrast, chord, steady, stops) -> Line:
    """A line with these values on a detector of MegaCam."""
    (xa, ya), (xb, yb) = start, end = ends[:2], ends[2:]
    slope, flat = (xb - xa) / (yb - ya), torch.ones(9)
    curve = xa + slope * (2306 - ya), slope * 2306, 0.0
    first, last = max(min(ya, yb), 0), min(max(ya, yb), 4611)
    path = Path(True, 4612, curve, first, last, 32)
    return Line(
        start=start,
        end=end,
        length=math.dist(start, end),
        fwhm=fwhm,
        peak=1.0,
        snr=snr,
        support=support,
        contrast=contrast,
        stops=stops,
        path=path,
        brightness=flat,
        error=flat,
        places=flat,
        chord=chord,
        steady=steady,
    )


@pytest.mark.parametrize(
    "kind, ends, fwhm, snr, support, contrast, chord, steady, stops",
    [
        # Confirmed on the detectors next to them.
        ("trail", (1314, -8, 2046, 609), 42.8, 44.4, 1.00, 1.15, 10.3, 1.00, 0),
        ("trail", (2, 570, 2046, 1206), 22.9, 14.5, 0.91, 1.83, 8.3, 1.00, 0),
        ("trail", (362, 2, 1, 766), 29.0, 12.5, 0.92, 1.36, 6.9, 1.00, 0),
        ("trail", (-11, 386, 2048, 4190), 28.1, 15.9, 0.80, 2.72, 5.0, 0.78, 0),
        ("trail", (0, 2214, 1823, 1643), 6.7, 10.3, 0.82, 1.67, 10.3, 0.99, 1),
        # Wide, with an end that is lost beside a star.
        ("trail", (33, 3938, 306, 4610), 25.9, 27.4, 1.00, 1.59, 9.7, 1.00, 1),
        # An arc of light beside a very bright star is wider than any trail.
        ("band", (683, 2, 2045, 3434), 142.9, 65.8, 0.96, 1.28, 10.7, 0.73, 0),
        # The ghost of a star, a fringe, the halo of a star, and two bands of the sky.
        ("peaked", (672, 110, 1727, 493), 6.6, 8.7, 0.81, 3.49, 7.5, 0.61, 2),
        ("weak", (2, 3688, 2046, 3794), 43.9, 12.9, 0.94, 1.56, 6.5, 0.85, 0),
        ("blob", (2064, 4258, 1750, 4610), 30.0, 36.5, 0.91, 1.39, 4.4, 0.83, 0),
        ("blob", (680, 2, 2008, 3326), 147.0, 56.5, 0.94, 1.31, 11.7, 0.80, 0),
        ("blob", (98, 3303, 2046, 2479), 151.0, 39.6, 0.97, 1.63, 16.2, 1.00, 0),
        # Stars of a crowded field that happen to lie on a line across a corner.
        ("partial", (1609, 4611, 2047, 4522), 10.8, 6.3, 0.83, 1.97, 4.7, 0.46, 0),
        # Two bright stars in a corner, with nothing between them.
        ("blob", (0, 4580, 205, 4611), 10.9, 45.0, 0.86, 33.8, 13.4, 1.00, 0),
        # A few faint sources, and nothing on the detectors next to it.
        ("peaked", (0, 2427, 2047, 1877), 7.7, 6.6, 0.73, 4.62, 5.3, 0.95, 0),
    ],
)
def test_lines_of_real_detectors_get_their_kind(
    kind, ends, fwhm, snr, support, contrast, chord, steady, stops
):
    """Values measured on MegaCam images."""
    line = measured(ends, fwhm, snr, support, contrast, chord, steady, stops)
    assert _shape_kind(line, 4.0, None) == kind


def test_a_line_beside_the_charge_of_a_star_is_no_trail():
    """On a MegaCam image a short one was even and bright, but only as long as the charge."""
    wells = torch.zeros(4612, 2048, dtype=torch.bool)
    line = measured((1720, 3680, 1709, 4095), 5.0, 31.0, 1.0, 1.21, 0.0, 0.0, 2)
    assert _shape_kind(line, 4.0, wells) == "trail"
    wells[3690:4300, 1720:1724] = True
    assert _shape_kind(line, 4.0, wells) == "axis"
    # A line that crosses the charge has little of it beside it.
    slanted = measured((1560, 3680, 1870, 4095), 5.0, 31.0, 1.0, 1.21, 0.0, 0.0, 2)
    assert _shape_kind(slanted, 4.0, wells) == "trail"


def test_a_star_on_a_trail_keeps_its_light():
    start, end = (-10.0, 250.0), (650.0, 520.0)
    light = trail(8.0, start, end)
    on = star(320.0, 385.0, 60 * NOISE, 3.9, light)
    image = expose(light + on, 8)
    left = image - SKY - find_defects(image, DETECTOR).mean()
    y, x = grid()
    core = ((x - 320) ** 2 + (y - 385) ** 2) < 36
    ratio = float(left[core].double().sum() / on[core].sum())
    assert abs(ratio - 1) < 0.06


# ------------------------------------------------------------------ gradients
def test_the_image_of_a_trail_has_the_right_gradients(scene):
    line = scene["found"].trails[0]
    shape = (ROWS, COLUMNS)
    light = line.light
    image = trail_light(line, shape)
    assert torch.allclose(image[light.rows, light.columns], light.mean, atol=1e-4)
    assert image.count_nonzero() <= len(light.rows)
    weights = torch.randn(shape, generator=draw(3), dtype=torch.float64)
    start = dict(
        curve=torch.tensor(line.path.curve, dtype=torch.float64),
        along=light.along.double(),
        profile=light.profile.double(),
    )

    def total(**parts):
        return (trail_light(line, shape, **{**start, **parts}) * weights).sum()

    for name, value in start.items():
        value = value.clone().requires_grad_()
        (gradient,) = torch.autograd.grad(total(**{name: value}), value)
        step = torch.randn(value.shape, generator=draw(4), dtype=torch.float64) * 1e-6
        change = total(**{name: value + step}) - total(**{name: value - step})
        assert float(change.detach()) == pytest.approx(
            2 * float((gradient * step).sum()), rel=1e-3
        )


def test_the_network_has_the_right_gradients():
    network = DefectNetwork.load(dtype=torch.float64)
    r = draw(5)
    patch = torch.randn(32, 40, generator=r, dtype=torch.float64)
    patch[10, 12] = 60.0
    patch.requires_grad_()
    odds = network(patch, 30.0, 4.0)
    assert odds.shape == patch.shape
    assert odds[10, 12] > 2 and odds.median() < -2
    weights = torch.randn(odds.shape, generator=r, dtype=odds.dtype)
    (gradient,) = torch.autograd.grad((odds * weights).sum(), patch)
    step = 1e-4 * torch.randn(patch.shape, generator=r, dtype=torch.float64)
    with torch.no_grad():
        change = network(patch + step, 30.0, 4.0) - network(patch - step, 30.0, 4.0)
    assert float((change * weights).sum()) == pytest.approx(
        2 * float((gradient * step).sum()), rel=2e-2
    )


def test_a_compiled_network_gives_the_same_bits(tmp_path, scene):
    if shutil.which("c++") is None and shutil.which("g++") is None:
        pytest.skip("no C++ compiler")
    network = DefectNetwork.load()
    file = tmp_path / "network.pt2"
    compiled = network.compiled((128, 128), file)
    corner = scene["image"][-128:, :128]
    detector = Detector(GAIN, FULL)
    one = find_defects(corner, detector, network=network, trails=False)
    two = find_defects(corner, detector, network=compiled, trails=False)
    # They are rounded twice, before and after the rate of hits is known.
    close = (one.packed_log_odds.int() - two.packed_log_odds.int()).abs()
    assert close.max() <= 2 and (close > 0).float().mean() < 0.02
    # Another shape is not an error.
    wide = scene["image"][-128:, :256]
    again = find_defects(wide, detector, network=compiled, trails=False)
    assert again.bits.shape == wide.shape
    written = file.stat().st_mtime_ns
    assert network.compiled((128, 128), file).shape == (128, 128)
    assert file.stat().st_mtime_ns == written  # read, not written
    # A file of another shape or of an older network is not used.
    with pytest.raises(ValueError, match="another"):
        network.compiled((128, 256), file)
    other = DefectNetwork.load()
    other.offset += 1
    with pytest.raises(ValueError, match="another"):
        other.compiled((128, 128), file)


# ------------------------------------------------------------------ noise with tails
def noisy(share: float, width: float, seed: int, shape=(2000, 1500)) -> torch.Tensor:
    """Noise of the sky with a share of pixels that are this much noisier, scaled as
    :func:`measure_background` does it: 15.87% lie more than one below the sky."""
    r = draw(3000 + seed)
    noise = torch.randn(shape, generator=r)
    noise[torch.rand(shape, generator=r) < share] *= width
    return noise / -noise.flatten()[: 2**24].quantile(0.158655)


def with_lone_hits(noise: torch.Tensor, count: int, seed: int):
    """Hits of zero to twenty times the noise, each on one pixel, and where they are."""
    r = draw(4000 + seed)
    places = torch.randperm(noise.numel(), generator=r)[:count]
    image, hit = noise.flatten().clone(), torch.zeros(noise.numel(), dtype=torch.bool)
    image[places] += 20 * torch.rand(count, generator=r)
    hit[places] = True
    return image.view(noise.shape), hit.view(noise.shape)


# So many electrons that the noise is Gaussian.
MANY = 1000.0


@pytest.mark.parametrize("share, width", [(0.0, 1.0), (0.08, 1.9), (0.3, 1.3)])
def test_lone_pixels_tell_noise_from_hits(share, width):
    """How many of them are hits, in three ranges of their values."""
    image, hit = with_lone_hits(noisy(share, width, 1), 400, 1)
    lone, hit = image[image > 3.5], hit[image > 3.5]
    chance = share_of_hits(lone)[(20 * lone).round().long().clamp_max(400)]
    for low, high in ((3.5, 5.0), (5.0, 8.0), (8.0, 50.0)):
        here = (lone >= low) & (lone < high)
        true = int(hit[here].sum())
        assert abs(float(chance[here].sum()) - true) < 3 * math.sqrt(true)


def test_a_noisy_pixel_is_no_brighter_than_noise_gets():
    image, hit = with_lone_hits(noisy(0.08, 1.9, 2), 400, 2)
    even = without_tails(image, torch.ones_like(hit), MANY)
    # The network would take what is above 4.8 for a hit.
    assert (image[~hit] > 4.8).sum() > 500 and (even[~hit] > 4.8).sum() < 40
    assert (even < -4.8).sum() < 40  # noise goes both ways
    assert (even[hit & (image > 9)] > 4.8).all()
    # Noise does not reach these values. A dimmer core would make a hit look like a star.
    clear = image > 13
    assert hit[clear].all() and clear.sum() > 100
    assert (image[clear] - even[clear]).max() < 0.1
    near = image.abs() < 3.5
    assert torch.equal(even[near], image[near])


def test_without_noisy_pixels_the_hits_stay():
    """The dark side does not count: the edge of a field may be darker than the sky that is
    measured there."""
    image, hit = with_lone_hits(noisy(0.0, 1.0, 3), 400, 3)
    image[:, 1400:] -= 8 * torch.randn(2000, 100, generator=draw(3)).abs()
    even = without_tails(image, torch.ones_like(hit), MANY)
    faint = hit & (image > 5) & (image < 6)
    assert faint.sum() > 10
    # Where the chance of a hit is above one half, the network must say so.
    assert (even[faint] <= image[faint] + 1e-3).all() and (even[faint] > _HALF).all()


def test_a_sharp_star_is_not_made_sharper():
    """Where the neighbours hold light a value stays, and that of a lone pixel moves."""
    image = noisy(0.02, 2.5, 5)
    width = 1.4 / (2 * math.sqrt(2 ** (1 / 3) - 1))
    sky = torch.zeros(40, 40, dtype=torch.float64)
    light = star(20.3, 20.6, 40.0, width, sky).float()
    light[8, 8] = 5.0
    image[:40, :40] = light
    even = without_tails(image, torch.ones_like(image, dtype=torch.bool), MANY)[
        :40, :40
    ]
    assert torch.equal(even[light > 10], light[light > 10])
    assert even[8, 8] < 4


@pytest.mark.parametrize("electrons", [6.0, 30.0, 300.0])
def test_the_answer_of_the_network_to_a_lone_pixel_is_known(electrons):
    """The step against noisy pixels moves a value to where the network gives a chance."""
    even = torch.randn(496, 640, generator=draw(8))
    rows, columns = torch.meshgrid(
        torch.arange(8, 488, 16), torch.arange(8, 632, 16), indexing="ij"
    )
    value = 4 + 1.6 * torch.rand(rows.shape, generator=draw(9))
    even[rows, columns] = value
    residual = electrons * ((1 + even / (2 * electrons)).clamp_min(0) ** 2 - 1)
    with torch.no_grad():
        odds = DefectNetwork.load()(residual, electrons, 4.0)[rows, columns]
    lines = torch.stack((value.flatten(), -torch.ones(value.numel())), 1)
    rise, level = torch.linalg.lstsq(lines, odds.flatten()).solution.tolist()
    assert rise == pytest.approx(_RISE, rel=0.25)
    assert level / rise == pytest.approx(_HALF, abs=0.1)


def test_the_rate_of_hits_is_read_from_the_answers():
    """Answers that are right at one rate, for images with other rates."""
    r = draw(6)
    usual, shape = 2e-3, (1600, 1250)
    light = torch.rand(shape, generator=r) < 0.5
    for rate in (0.1, 1.0, 5.0):
        hit = (torch.rand(shape, generator=r) < rate * usual) & light
        # What a detector with this contrast says of a pixel, as a log likelihood ratio.
        seen = torch.randn(shape, generator=r) + 5 * hit
        odds = pack(5 * seen - 12.5 + math.log(usual))
        moved = at_own_rate(odds, light, usual)
        assert torch.equal(moved[~light], odds[~light])
        sure = light & (moved > 0)
        chance = torch.sigmoid(moved[sure].float() / STEPS).mean()
        assert abs(float(hit[sure].float().mean() - chance)) < 0.03


def test_the_rate_of_hits_leaves_the_edge_of_a_hit():
    """That there is a hit depends on the rate, how far it reaches does not."""
    odds = torch.full((400, 400), -128, dtype=torch.int8)
    odds[100, 100:103] = pack(torch.tensor([0.5, 7.5, 0.5]))  # a hit with faint ends
    odds[300, 300] = pack(torch.tensor(0.5))  # as likely, but alone
    moved = at_own_rate(odds, torch.ones_like(odds, dtype=torch.bool), 2e-3)
    assert (moved[100, 100:103] >= torch.tensor([7, 30, 7])).all()
    assert moved[300, 300] < -16


def test_noisy_pixels_are_no_cosmic_rays():
    """One pixel in twelve has twice the noise of the others, as in some small cameras."""
    r = draw(7)
    hits = rays(40, 7)
    image = expose(stars(60, 7) + hits, 7)
    more = torch.rand(image.shape, generator=r) < 0.08
    image += (more * NOISE * 1.7 * torch.randn(image.shape, generator=r)).float()
    found = find_defects(image, DETECTOR, trails=False)
    marked = flagged(found, QualityBit.COSMIC_RAY)
    near = torch.nn.functional.max_pool2d(hits[None], 3, 1, 1)[0] > 0
    assert marked[hits > 8 * NOISE].float().mean() > 0.9
    assert (marked & ~near).sum() <= 12


# ------------------------------------------------------------------ several detectors
def headers(count: int, gap: int = 30) -> list[dict]:
    """Detectors side by side on the sky, with a gap between them."""
    step = 0.2 / 3600
    common = dict(
        NAXIS=2,
        NAXIS1=COLUMNS,
        NAXIS2=ROWS,
        CTYPE1="RA---TAN",
        CTYPE2="DEC--TAN",
        CRVAL1=150.0,
        CRVAL2=60.0,
        CD1_1=-step,
        CD1_2=0.0,
        CD2_1=0.0,
        CD2_2=step,
        CRPIX2=300.0,
    )
    return [{**common, "CRPIX1": 900.0 - k * (COLUMNS + gap)} for k in range(count)]


def across(k: int, share: float = 1.0) -> tuple[tuple, tuple]:
    """Both ends on detector ``k`` of a trail that rises by 0.3 rows per column. It ends
    after a share of the columns."""
    first = 100 + 0.3 * k * (COLUMNS + 30)
    last = share * (COLUMNS - 1)
    return (0.0, first), (last, first + 0.3 * last)


@pytest.mark.parametrize("fwhm", [2.5, 5.0])
def test_a_trail_is_followed_where_it_is_too_faint_for_a_search(fwhm):
    """The third detector sees a quarter of the light of the others."""
    light = [
        trail(peak, *across(k), fwhm=fwhm) for k, peak in enumerate((1.2, 1.0, 0.3))
    ]
    images = [expose(stars(60, 30 + k) + light[k], 30 + k) for k in range(3)]
    alone = [find_defects(image, DETECTOR) for image in images]
    alone[2] = alone[2].with_lines(())  # as if the search had seen nothing
    linked = link_trails(images, alone, headers(3))
    (piece,) = linked[2].trails
    assert piece.linked and off_line(piece, *across(2)) < 1.5
    # So little light flags few pixels, but it is known.
    under = (light[2] > 0.1 * NOISE).sum()
    assert flagged(linked[2], QualityBit.STREAK).sum() < 0.3 * under
    assert float(linked[2].mean().sum() / light[2].sum()) == pytest.approx(1, abs=0.3)
    # All three are one trail, and what was given stays as it was.
    assert len({line.track for one in linked for line in one.trails} - {None}) == 1
    assert not alone[2].trails and not alone[2].mean().any()
    assert all(line.track is None for one in alone for line in one.trails)
    assert all(torch.equal(linked[k].bits, alone[k].bits) for k in range(2))


@pytest.mark.parametrize(
    "count, peak, fwhm, seed", [(400, 0.38, 8.0, 74), (700, 0.55, 5.0, 68)]
)
def test_a_faint_trail_is_followed_among_stars(count, peak, fwhm, seed):
    """Their light hides it from a fit to all pixels of the third detector."""
    light = [trail(peak, *across(k), fwhm=fwhm) for k in range(3)]
    sky = [stars(60, 91), stars(60, 92), crowd(count, seed, (ROWS, COLUMNS))]
    images = [expose(sky[k] + light[k], seed - 2 + k) for k in range(3)]
    found = [find_defects(image, DETECTOR) for image in images]
    found[2] = found[2].with_lines(())
    linked = link_trails(images, found, headers(3))[2]
    (piece,) = linked.trails
    assert piece.linked and off_line(piece, *across(2)) < 3
    assert float(linked.mean().sum() / light[2].sum()) == pytest.approx(1, abs=0.3)


def test_a_trail_may_end_on_a_detector_if_that_is_clear():
    """The shutter closes while the satellite is on the third detector."""
    for peak, clear in ((20.0, True), (0.5, False)):
        light = [trail(peak, *across(k), fwhm=5.0) for k in range(3)]
        columns = grid()[1]
        light[2] = light[2] * (columns < 0.35 * COLUMNS)
        images = [expose(stars(60, 35) + light[k], 35 + k) for k in range(3)]
        found = [find_defects(image, DETECTOR) for image in images]
        found[2] = found[2].with_lines(())
        pieces = link_trails(images, found, headers(3))[2].trails
        assert len(pieces) == clear
        if clear:
            assert abs(pieces[0].end[0] - 0.35 * COLUMNS) < 40


def test_flashes_of_a_satellite_are_followed():
    """It tumbles, and only two short flashes fall on the third detector."""
    light = [trail(12.0, *across(k), fwhm=5.0) for k in range(3)]
    one, two = (torch.exp(-0.5 * ((grid()[1] - x) / 30) ** 2) for x in (150.0, 280.0))
    light[2] = light[2] * (one + 0.4 * two)
    images = [expose(stars(60, 38 + k) + light[k], 38 + k) for k in range(3)]
    found = [find_defects(image, DETECTOR) for image in images]
    found[2] = found[2].with_lines(())
    linked = link_trails(images, found, headers(3))[2]
    (piece,) = linked.trails
    assert 200 < piece.length < 0.5 * COLUMNS
    assert flagged(linked, QualityBit.STREAK)[light[2] > NOISE].float().mean() > 0.95


@pytest.mark.parametrize("kind, trails", [("spike", 0), ("fading", 1), ("partial", 1)])
def test_a_line_on_the_next_detector_decides(kind, trails):
    """A trail that leads to the spike of a star is one itself. A line that is no spike, and
    was refused because it was seen alone, belongs to the trail, however bright it is."""
    images = [
        expose(stars(60, 40 + k) + trail(peak, *across(k)), 40 + k)
        for k, peak in enumerate((3.0, 20.0))
    ]
    found = [find_defects(image, DETECTOR) for image in images]
    (line,) = found[1].trails
    found[1] = found[1].with_lines((replace(line, kind=kind, light=None),))
    linked = link_trails(images, found, headers(2))
    kinds = [line.kind for one in linked for line in one.lines]
    assert kinds == [("spike", "trail")[trails]] * 2
    assert all(flagged(one, QualityBit.STREAK).any() == trails for one in linked)


def test_a_trail_over_a_star_on_another_detector_stays_one():
    """The spike of a star is brightest near it. A line that is taken for one, and is
    fainter there than on the next detectors, is the trail itself."""
    light = [trail(peak, *across(k)) for k, peak in enumerate((3.0, 1.5, 3.0))]
    images = [expose(stars(60, 40 + k) + light[k], 40 + k) for k in range(3)]
    found = [find_defects(image, DETECTOR) for image in images]
    (line,) = found[1].trails
    found[1] = found[1].with_lines((replace(line, kind="spike", light=None),))
    linked = link_trails(images, found, headers(3))
    assert [line.kind for one in linked for line in one.lines] == ["trail"] * 3


# ------------------------------------------------------------------ the parts
def test_radon_sums_are_those_of_the_lines():
    image = torch.randn(2, 16, 11, generator=draw(6), dtype=torch.float64)
    for height, sums in radon_levels(image):
        strips = 16 // height
        assert sums.shape == (2, strips, height, 11 + height)
        for d in (0, height // 3, height - 1):
            for c in (0, 5, 10 + height):
                # The line halves its strip again and again, as the transform does.
                def column(row: int, shift: int, size: int) -> int:
                    if size == 1:
                        return 0
                    half, odd = divmod(shift, 2)
                    if row < size // 2:
                        return column(row, half, size // 2)
                    return half + odd + column(row - size // 2, half, size // 2)

                for s in range(strips):
                    total = 0.0
                    for row in range(height):
                        x = c - height + column(row, d, height)
                        if 0 <= x < 11:
                            total += float(image[1, s * height + row, x])
                    assert float(sums[1, s, d, c]) == pytest.approx(total, abs=1e-12)
    with pytest.raises(ValueError, match="power of two"):
        next(radon_levels(image[:, :12]))


def test_each_amplifier_has_its_own_sky():
    data = expose(torch.zeros(ROWS, COLUMNS, dtype=torch.float64), 9)
    data[:, 320:] += 40.0
    good = torch.ones_like(data, dtype=torch.bool)
    background = measure_background(data, good, AMPLIFIERS)
    level = background.level()
    assert abs(float(level[:, :320].mean()) - SKY) < 0.1 * NOISE
    assert abs(float(level[:, 320:].mean()) - SKY - 40) < 0.1 * NOISE
    assert abs(background.typical_noise() / NOISE - 1) < 0.05


@pytest.mark.parametrize("shape", [(128, 257), (129, 258), (387, 130)])
def test_the_sky_reaches_the_last_row_and_column(shape):
    """A cell of the sky may hold a single row or column."""
    image = expose(torch.zeros(shape, dtype=torch.float64), 16)
    good = torch.ones_like(image, dtype=torch.bool)
    background = measure_background(image, good, ((0, shape[1]),))
    assert background.level().shape == background.noise().shape == shape
    assert (background.level() / SKY - 1).abs().max() < 0.02
    assert not find_defects(image, Detector(GAIN)).trails


def test_values_that_are_masked_do_not_spoil_their_neighbours():
    image = expose(stars(60, 50), 50)
    clean = find_defects(image, DETECTOR)
    mask = torch.ones_like(image, dtype=torch.bool)
    mask[200:400, 100:300] = False
    spoiled = torch.where(mask, image, 1e6)
    found = find_defects(spoiled, DETECTOR, mask=mask)
    assert flagged(found, QualityBit.BAD_PIXEL)[~mask].all()
    far = torch.ones_like(mask)
    far[190:410, 90:310] = False
    assert (found.bits[far] != clean.bits[far]).float().mean() < 1e-4
    assert not found.trails


def test_an_image_without_any_good_value_is_all_bad():
    image = torch.zeros(ROWS, COLUMNS)
    found = find_defects(
        image, DETECTOR, mask=torch.zeros_like(image, dtype=torch.bool)
    )
    assert (found.bits == int(QualityBit.BAD_PIXEL)).all()
    assert (found.ivar(image) == 0).all()


@pytest.mark.parametrize("value", [0.0, SKY, math.nan])
def test_a_dead_amplifier_is_bad_and_tells_nothing_of_the_other(value):
    """It holds one value, and no sky is without noise."""
    image = expose(stars(60, 51), 51)
    alone = find_defects(image[:, :320], Detector(GAIN, FULL))
    image[:, 320:] = value
    found = find_defects(image, DETECTOR)
    assert found.background.measured == (True, False)
    assert flagged(found, QualityBit.BAD_PIXEL)[:, 320:].all()
    assert (found.ivar()[:, 320:] == 0).all() and not found.trails
    assert found.background.typical_noise() == alone.background.typical_noise()
    assert (found.bits[:, :320] != alone.bits).float().mean() < 1e-4


def test_blocks_of_one_value_are_bad():
    """Zeros where nothing was read, and the level of the sky where it was filled in."""
    image, blocks = expose(stars(60, 52), 52), torch.zeros(ROWS, COLUMNS).bool()
    image[100:180, 50:300] = 0.0
    image[500:516, 400:416] = SKY
    blocks[100:180, 50:300] = blocks[500:516, 400:416] = True
    bad = flagged(find_defects(image, DETECTOR), QualityBit.BAD_PIXEL)
    assert bad[blocks].all() and bad[~blocks].sum() < 10
    # Not by chance, even where the noise is small against the step between two values.
    steps = (0.3 * torch.randn(ROWS, COLUMNS, generator=draw(53))).round()
    assert not blank_pixels(steps).any()


def test_a_giant_star_at_the_border_does_not_raise_the_sky():
    """Its full wells cover several cells. They differ, because the flat field does."""
    image = expose(stars(60, 54), 54)
    image[600:, 200:] = 1.05 * FULL + 500 * torch.randn(168, 440, generator=draw(54))
    found = find_defects(image, DETECTOR)
    assert (found.background.level() / SKY - 1).abs().max() < 0.03
    assert (found.background.noise() / NOISE - 1).abs().max() < 0.2
    assert flagged(found, QualityBit.SATURATED)[600:, 200:].all()
    assert flagged(found, QualityBit.BAD_PIXEL).sum() < 10


def in_shadow(light: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """An image of which two sides see 4% of the light, and the sky without its noise. The
    edge is as sharp as that of the field of view on FORS2."""
    y, x = grid()
    inside = torch.minimum(y - 210.5, 560.5 - x) / 0.7
    sky = SKY * (0.04 + 0.96 * torch.sigmoid(inside))
    return expose((light + SKY) * sky / SKY - SKY, seed), sky


def test_a_shadow_has_a_sky_of_its_own():
    light = stars(60, 61)
    image, sky = in_shadow(light, 62)
    noise = (sky * GAIN + READ**2).sqrt() / GAIN
    background = find_defects(image, DETECTOR, trails=False).background
    off = ((background.level() - sky) / noise).abs()
    y, x = grid()
    far = torch.minimum((y - 210.5).abs(), (x - 560.5).abs()) > 8
    assert off[far].max() < 1 and off.mean() < 0.1
    # Nearer, a star may raise it by a part of the step, and nothing else by much.
    assert off[light < NOISE].max() < 15 and background.level().max() < 1.3 * SKY
    assert (background.noise()[far] / noise[far] - 1).abs().max() < 0.3


def test_hits_are_found_up_to_the_edge_of_a_shadow():
    light = stars(60, 61)
    image, _ = in_shadow(light, 63)
    y, x = torch.randint(2, COLUMNS - 3, (2, 200), generator=draw(64))
    hit = torch.zeros(ROWS, COLUMNS, dtype=torch.bool)
    hit[y, x] = hit[y, x + 1] = True
    found = find_defects(image + 600 * hit, DETECTOR)
    got, clear = flagged(found, QualityBit.COSMIC_RAY), light < NOISE
    assert got[hit & clear].float().mean() > 0.98
    alone = flagged(find_defects(image, DETECTOR), QualityBit.COSMIC_RAY)
    alone[200:220, 550:570] = False  # the very corner of the shadow is not followed
    assert alone.sum() < 6 and not found.trails


@pytest.mark.parametrize("dark, wide", [(0.1, 4.0), (0.5, 12.0)])
def test_the_edge_of_a_shadow_is_no_trail(dark, wide):
    """A field stop shades a corner of the detector, up to a straight line. What is left of
    its edge looks like a trail, and a real one may cross it."""
    y, x = grid()
    inside = torch.sigmoid((0.9 * x + 0.436 * y - 280) / wide)
    sky = 30 * SKY * (dark + (1 - dark) * inside)
    crossing = 60 * trail(1.0, START, END)
    ends = (280 / 0.9, 0.0), (0.0, 280 / 0.436)
    for light, trails in ((sky, 0), (sky + crossing, 1)):
        found = find_defects(expose(light, 68, sky=0.0), DETECTOR)
        assert len(found.trails) == trails
        edge = [line for line in found.lines if off_line(line, *ends) < 30]
        assert "axis" in {line.kind for line in edge}
    assert off_line(found.trails[0], START, END) < 1.5


@pytest.mark.parametrize("amplifiers", [None, AMPLIFIERS])
def test_an_unknown_step_of_the_sky_is_followed(amplifiers):
    light = stars(60, 67)
    image = expose(light, 67)
    image[:, 200:] += 20 * NOISE
    detector = Detector(GAIN, FULL, amplifiers)
    off = find_defects(image, detector, trails=False).background.level() - SKY
    off[:, 200:] -= 20 * NOISE
    assert off[light < NOISE].abs().max() < 3 * NOISE


def test_light_makes_no_shadow():
    """Neither stars, nor a giant one, a slope or wide trails do."""
    y, x = grid()
    band = trail(30.0, (0, 100), (640, 700), 60.0)
    giant = star(300, 300, 3e6, 12.0, band)
    slope = SKY * (1 + 0.6 * y / ROWS)
    crowded = crowd(4000, 65, (ROWS, COLUMNS))
    for light in (stars(60, 64), crowded, band, giant, slope):
        found = find_defects(expose(light, 66), Detector(GAIN, FULL), trails=False)
        assert found.background.uneven is None


def test_the_offsets_of_rows_are_known_but_not_flagged():
    r = draw(11)
    image = expose(stars(60, 60), 60)
    hum = 0.3 * NOISE * torch.sin(torch.arange(ROWS) * 2 * math.pi / 7.3)
    image[:, :320] += hum[:, None].float()
    found = find_defects(image, DETECTOR)
    assert found.rows is not None
    known = found.rows[0].double() * found.background.typical_noise()
    assert float(torch.corrcoef(torch.stack((known, hum.double())))[0, 1]) > 0.9
    assert not flagged(found, QualityBit.BAD_PIXEL).any()
    assert float(found.mean().abs().max()) == 0
    assert float(found.mean(rows=True).abs().max()) > 0.2 * NOISE
    quiet = torch.randn(ROWS, COLUMNS, generator=r)
    _, none = row_offsets(quiet, torch.ones_like(quiet), AMPLIFIERS)
    assert none is None


def test_a_bleed_ends_with_the_light():
    residual = torch.zeros(40, 5)
    residual[10:20, 2] = 50.0
    residual[14, 2] = 1000.0
    residual[24:30, 2] = 50.0  # not connected
    bleed = bleeding(residual > 900, residual)
    assert bleed[10:20, 2].all() and bleed.sum() == 10


@pytest.mark.parametrize("limit", [FULL, math.inf])
def test_wells_that_are_full_below_the_limit_are_known(limit):
    """Headers often give too high a limit, and each amplifier has one of its own."""
    y, _ = grid()
    wells = star(160.0, 300.0, 5e5, 3.9, y) + star(480.0, 420.0, 5e5, 3.9, y)
    image = expose(stars(60, 55) + wells, 55)
    image[180:420, 159:162] = image[300:520, 479:482] = FULL
    full = torch.tensor([0.5 * FULL, 0.9 * FULL]).repeat_interleave(320)
    full = full * (1 + 0.003 * torch.randn(ROWS, COLUMNS, generator=draw(55)))
    filled, image = image >= full, image.minimum(full)
    found = find_defects(image, Detector(GAIN, limit, AMPLIFIERS), trails=False)
    bits = flagged(found, QualityBit.SATURATED)
    assert filled.sum() > 1400 and bits[filled].float().mean() > 0.999
    # The rest is light in the columns of the full wells.
    assert not (bits & ~filled)[:, ~filled.any(0)].any()
    assert flagged(found, QualityBit.COSMIC_RAY).sum() < 5


@pytest.mark.parametrize("pedestal", [0.0, 1e6])
def test_light_does_not_pile_up(pedestal):
    """Neither stars, nor the flat top of a galaxy, nor a bright trail."""
    y, x = grid()
    galaxy = 2e4 * torch.exp(-((x - 200) ** 2 + (y - 500) ** 2) / (2 * 30**2))
    line = trail(1500.0, START, END, fwhm=8.0)
    for light in (stars(60, 56), galaxy, line, stars(60, 56) + galaxy + line):
        image = expose(light, 56) + pedestal
        _, wells = usable_pixels(image, None, AMPLIFIERS, GAIN, math.inf)
        assert not wells.any()


def test_a_small_image_shows_its_bad_columns_and_no_others():
    quiet = torch.randn(40, 160, 400, generator=draw(13))
    for image in quiet:
        flagged_, known = bad_columns(image, torch.ones_like(image), 4.0)
        assert not flagged_.any() and len(known) <= 1
    quiet[0, :, 33] -= 3.0
    flagged_, _ = bad_columns(quiet[0], torch.ones_like(quiet[0]), 4.0)
    assert flagged_[:, 33].all() and flagged_.sum() == 160


@pytest.mark.parametrize("strength", [0.2, 0.5])
def test_only_the_worst_of_many_columns_is_flagged(strength):
    """The others are good once their offset is taken into account."""
    columns = strength * NOISE * torch.randn(COLUMNS, generator=draw(200))
    columns[77] = 5 * NOISE
    image = expose(stars(40, 5), 5) + columns
    found = find_defects(image, DETECTOR, trails=False)
    bad = flagged(found, QualityBit.BAD_PIXEL)
    assert bad[:, 77].all() and bad.sum() < 1.1 * ROWS
    assert sum(column.flagged for column in found.columns) == 1 < len(found.columns)


def test_a_dark_column_and_a_dark_row_are_flagged_as_a_whole():
    """Nine tenths of their pixels are dead on their own, the others only with them."""
    image = expose(stars(60, 70), 70)
    image[:, 150] -= 9.4 * NOISE
    image[300, 320:] -= 9.4 * NOISE
    found = find_defects(image, DETECTOR, trails=False)
    bad = flagged(found, QualityBit.BAD_PIXEL)
    assert bad[:, 150].all() and bad[300, 320:].all()
    assert bad.sum() < ROWS + 320 + 10
    assert [c.x for c in found.columns if abs(c.level) > 1] == [150]


@pytest.mark.parametrize("fwhm", [2.0, 4.0, 7.0])
def test_a_short_column_is_bad_if_it_is_sharper_than_the_stars(fwhm):
    """A run of 256 rows is, wherever it begins. 192 rows of light are not."""
    shape = (4608, 1024)
    image, r = torch.randn(shape, generator=draw(72)), draw(73)
    light, hot = torch.zeros(shape), torch.zeros(shape, dtype=torch.bool)
    for k in range(20):
        first, place = (float(v) for v in torch.rand(2, generator=r))
        row = int(first * 4300)
        away = (torch.arange(shape[1]) - 35 - 50 * k - place) / fwhm
        light[row : row + 192] += 3 * 10 ** (k / 20) * torch.exp(-2.7726 * away**2)
        hot[row : row + 256, 10 + 50 * k] = True
    votes = bounded(image + light + 3.0 * hot, 4.0)
    found, _ = bad_columns(votes, torch.ones(shape), fwhm)
    share = (found & hot).sum(0)[hot.any(0)] / 256
    assert share.min() > 0.8 and share.mean() > 0.95
    assert not found[:, ~hot.any(0)].any() and found.sum() < 1.3 * hot.sum()


def test_the_width_of_stars_and_what_is_sharper():
    y, x = grid()
    everywhere = torch.ones(ROWS, COLUMNS, dtype=torch.bool)
    for fwhm in (2.5, 4.0, 7.0):
        light, r = torch.zeros(ROWS, COLUMNS, dtype=torch.float64), draw(12)
        for _ in range(60):
            a, b = (float(v) for v in torch.rand(2, generator=r))
            away = (x - 20 - a * 600) ** 2 + (y - 20 - b * 728) ** 2
            light += 80 * torch.exp(-4 * math.log(2) * away / fwhm**2)
        light += torch.randn(light.shape, generator=r, dtype=torch.float64)
        width = star_width(light.float())
        assert width is not None and abs(width / fwhm - 1) < 0.06
        peaks = light > 10
        assert not sharper_than_stars(light.float(), peaks, everywhere, fwhm).any()
        light[300, 300] += 90.0
        assert sharper_than_stars(light.float(), light > 10, everywhere, fwhm)[300, 300]
    assert star_width(torch.zeros(ROWS, COLUMNS)) is None


def test_a_star_that_is_cut_is_not_sharper():
    """The border of the image cuts one, and bad columns, without a value, another one."""
    empty = torch.zeros(ROWS, COLUMNS, dtype=torch.float64)
    width = 4.0 / (2 * math.sqrt(2 ** (1 / 3) - 1))
    light = star(200.0, -1.5, 200.0, width, empty)
    light += star(401.0, 300.0, 200.0, width, empty)
    good = torch.ones(ROWS, COLUMNS, dtype=torch.bool)
    good[:, 400:403] = False
    light[~good] = 0
    light[0, 500] = light[500, 399] = 90.0  # hits at the same borders
    sharp = sharper_than_stars(light, light > 10, good, 4.0)
    assert sharp[0, 500] and sharp[500, 399] and sharp.sum() == 2


def test_galaxies_and_hits_do_not_change_the_width_of_the_stars():
    """Eight stars, five times as many galaxies and four hundred hits."""
    y, x = grid()
    light, r = rays(400, 14) / NOISE, draw(14)
    for k in range(48):
        a, b, bright, size, tilt = (float(v) for v in torch.rand(5, generator=r))
        right, down = x - 20 - a * 600, y - 20 - b * 728
        if k < 8:
            source = torch.exp(-4 * math.log(2) * (right**2 + down**2) / 3.0**2)
        else:
            down = down / (0.6 + 0.4 * tilt)
            source = torch.exp(-((right**2 + down**2 + 4).sqrt() - 2) / (3 + 3 * size))
        light += 30 * 10**bright * source
    light += torch.randn(light.shape, generator=r, dtype=torch.float64)
    width = star_width(light.float())
    assert width is not None and abs(width / 3 - 1) < 0.1


def test_a_star_is_safe_where_its_width_is_not_known():
    """Hits do not pass for stars, and one star is too few to tell the width."""
    alone = star(300.4, 400.3, 60 * NOISE, 1.8, torch.zeros(ROWS, COLUMNS))
    hits = rays(300, 15)
    found = find_defects(expose(alone + hits, 15), DETECTOR)
    assert found.fwhm is None
    marked = flagged(found, QualityBit.COSMIC_RAY)
    assert not marked[(alone > 3 * NOISE) & (hits < 0.1 * alone)].any()
    assert marked[hits > 20 * NOISE].float().mean() > 0.9


def test_the_chord_of_a_line():
    assert chord((5.0, -3.0), (5.0, 2.0), (10, 20)) == ((5.0, 0.0), (5.0, 9.0))
    assert chord((-5.0, 0.0), (0.0, -5.0), (10, 20)) is None
    a, b = chord((0.0, 0.0), (1.0, 1.0), (10, 20))
    assert a == (0.0, 0.0) and b == (9.0, 9.0)


def test_wrong_input_is_refused():
    image = torch.zeros(ROWS, COLUMNS)
    with pytest.raises(ValueError, match="gain"):
        Detector(0.0)
    with pytest.raises(ValueError, match="saturation"):
        Detector(1.0, math.nan)
    with pytest.raises(ValueError, match="amplifiers"):
        Detector(1.0, 1e4, ((0, 100), (120, 200)))
    with pytest.raises(ValueError, match="at least 32 columns"):
        Detector(1.0, 1e4, ((0, 100), (100, 120), (120, 200)))
    with pytest.raises(ValueError, match="columns"):
        find_defects(image, Detector(1.0, 1e4, ((0, 100),)))
    with pytest.raises(ValueError, match="at least 128"):
        find_defects(image[:100], Detector(1.0))
    with pytest.raises(ValueError, match="shape of image"):
        find_defects(image, DETECTOR, mask=torch.ones(3, 3, dtype=torch.bool))
    with pytest.raises(TypeError, match="Boolean"):
        find_defects(image, DETECTOR, mask=torch.ones(ROWS, COLUMNS))
    with pytest.raises(ValueError, match="flat must have the shape"):
        find_defects(image, DETECTOR, flat=torch.ones(3, 3))
    with pytest.raises(ValueError, match="same length"):
        find_defects_many([image], [DETECTOR], flats=[None, None])
    with pytest.raises(ValueError, match="fwhm"):
        find_defects(image, DETECTOR, fwhm=0.0)
    with pytest.raises(ValueError, match="threshold"):
        find_defects(image, DETECTOR, threshold=1.0)
    with pytest.raises(ValueError, match="same length"):
        link_trails([image], [], [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_same_bits(scene):
    image = scene["image"].cuda()
    alone = find_defects(image, DETECTOR)
    for there in (alone, *find_defects_many([image] * 3, [DETECTOR] * 3)):
        assert there.bits.device.type == "cuda"
        same = there.bits.cpu() == scene["found"].bits
        assert same.float().mean() > 0.9995
        (line,) = there.trails
        for small in (line.brightness, line.error, line.places, line.path.wander):
            assert small.device.type == "cuda"


# ------------------------------------------------------------------ flat fields
@pytest.fixture(scope="module")
def shaded():
    """An exposure that is divided by its flat, with one corner in the shade, where a
    quarter of the light is left. Some pixels record a third of what those beside them do."""
    y, x = grid()
    r = draw(90)
    response = 0.25 + 0.75 * torch.sigmoid((COLUMNS - x + ROWS - y - 300) / 40)
    response *= 1 + 0.02 * torch.randn(ROWS, COLUMNS, generator=r, dtype=torch.float64)
    bad = torch.rand(ROWS, COLUMNS, generator=r) < 3e-4
    bad[300:420, 500] = True
    response[bad] *= 0.3
    bad[100, 200:203] = True
    response[100, 200:203] = 0
    light, hits = stars(60, 92), rays(60, 91)
    electrons = (
        torch.poisson((light + SKY) * GAIN * response, generator=r) + hits * GAIN
    )
    electrons += READ * torch.randn(ROWS, COLUMNS, generator=r, dtype=torch.float64)
    return {
        "image": (electrons / GAIN / response).float(),
        "flat": 30000
        * response
        * torch.where(x < 320, 1.0, 1.15),  # another gain there
        "response": response,
        "noise": (SKY / GAIN / response + (READ / GAIN / response) ** 2).sqrt(),
        "bad": bad,
        "light": light,
        "hits": hits,
    }


def test_a_flat_tells_the_noise_and_the_bad_pixels(shaded):
    found = find_defects(shaded["image"], DETECTOR, flat=shaded["flat"])
    assert (found.bits[shaded["bad"]] & QualityBit.BAD_PIXEL > 0).all()
    assert (found.ivar()[shaded["bad"]] == 0).all()
    assert torch.isfinite(found.ivar(shaded["image"], soft=True)).all()
    clear = ~shaded["bad"] & (shaded["light"] < 0.1 * NOISE) & (shaded["hits"] == 0)
    assert (found.bits[clear] > 0).float().mean() < 2e-4
    ratio = found.variance().sqrt() / shaded["noise"]
    for low, high in ((0.2, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.2)):
        here = clear & (shaded["response"] > low) & (shaded["response"] < high)
        assert abs(float(ratio[here].median()) - 1) < 0.05
    clear_hits = (shaded["hits"] > 6 * shaded["noise"]) & ~shaded["bad"]
    flagged = found.bits[clear_hits] & QualityBit.COSMIC_RAY > 0
    assert flagged.float().mean() > 0.98


def test_the_scale_of_a_flat_does_not_matter(shaded):
    image, flat = shaded["image"], shaded["flat"]
    one = find_defects(image, DETECTOR, flat=flat)
    two, without = find_defects_many(
        [image] * 2, [DETECTOR] * 2, flats=[flat / 7, None]
    )
    assert torch.equal(one.bits, two.bits)
    # The response is kept in half precision, with steps of a thousandth.
    assert torch.allclose(one.ivar(), two.ivar(), rtol=3e-3)
    assert without.response is None
    assert torch.equal(without.bits, find_defects(image, DETECTOR).bits)


def test_a_header_names_the_flat():
    def names(header):
        return [(f.kind, f.name, f.extension, f.url) for f in calibration_files(header)]

    cfht = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/"
    assert names(
        {
            "IMRED_FF": "19Bm01.flat.i3.40.01.fits[ccd18]",
            "IMRED_MK": "test.mask.0.40.01.fits[ccd18]",
        }
    ) == [
        (
            "flat",
            "19Bm01.flat.i3.40.01.fits",
            "ccd18",
            cfht + "19Bm01.flat.i3.40.01.fits.fz",
        ),
        ("mask", "test.mask.0.40.01.fits", "ccd18", cfht + "test.mask.0.40.01.fits.fz"),
    ]
    crds = "https://{0}-crds.stsci.edu/unchecked_get/references/{0}/"
    assert names({"PFLTFILE": "jref$n6u12592j_pfl.fits", "DFLTFILE": "N/A"}) == [
        ("flat", "n6u12592j_pfl.fits", None, crds.format("hst") + "n6u12592j_pfl.fits")
    ]
    assert names({"R_FLAT": "crds://jwst_nircam_flat_0573.fits"}) == [
        (
            "flat",
            "jwst_nircam_flat_0573.fits",
            None,
            crds.format("jwst") + "jwst_nircam_flat_0573.fits",
        )
    ]
    assert (
        names({"L1IDFLAT": "coj0m403-kb24-20190513-skyflat-bin1x1-B.fits"})[0][3]
        is None
    )
    assert names({"OBJECT": "M31", "IMRED_FF": None}) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_reads_the_same_from_a_flat(shaded):
    image, flat = shaded["image"], shaded["flat"]
    here = find_defects(image, DETECTOR, flat=flat)
    there = find_defects(image.cuda(), DETECTOR, flat=flat.float().cuda())
    assert there.response.device.type == "cuda"
    # half precision puts a pixel that is right at the threshold on the other side of it
    same = there.bits.cpu() == here.bits
    assert same.float().mean() > 0.9999
    assert torch.allclose(there.ivar().cpu()[same], here.ivar()[same], rtol=1e-2)


# ------------------------------------------------------------------ crosstalk
CAMERA = [DETECTOR] * 4
# The well holds more than the scale shows, so a full one leaves more than its value tells.
WELL = 75000.0
STRONG = Crosstalk((1, 0), (0, 0), (False, False), -1e-2, 5e-8)
MIRRORED = Crosstalk((0, 1), (3, 0), (False, True), 2e-3)
UPSIDE_DOWN = Crosstalk((3, 1), (1, 1), (True, False), 3e-3)
SAME_DETECTOR = Crosstalk((2, 0), (2, 1), (False, True), 2.5e-3)
PAIRS = (STRONG, UPSIDE_DOWN, SAME_DETECTOR, MIRRORED)  # in the order of the targets


def left_by(pair: Crosstalk, light: torch.Tensor) -> torch.Tensor:
    """What the electrons of an amplifier leave on another one."""
    held = light.clamp(max=WELL)
    return pair.slope * held + pair.bend * held**2


def bright_stars(count: int, seed: int) -> torch.Tensor:
    """Stars with peaks from 2000 up to six times the full well, each on a square of its own."""
    r, reach = draw(3000 + seed), 40
    light = torch.zeros(ROWS + 2 * reach, COLUMNS + 2 * reach, dtype=torch.float64)
    empty = light.new_zeros(2 * reach + 1, 2 * reach + 1)
    for x, y, bright in torch.rand(count, 3, generator=r).tolist():
        x, y = x * COLUMNS, y * ROWS
        near = (slice(int(y), int(y) + len(empty)), slice(int(x), int(x) + len(empty)))
        at = (reach + x % 1, reach + y % 1)
        light[near] += star(*at, 2000 * 200**bright, 3.9, empty)
    return light[reach:-reach, reach:-reach]


def camera(seed: int, pairs: tuple = PAIRS, count: int = 160, only: tuple = ()):
    """An exposure of four detectors with bright stars, and what crosstalk adds to each. The
    stars lie on all amplifiers, or on one ``only``."""
    lights = [bright_stars(count, 100 * seed + n) for n in range(len(CAMERA))]
    if only:
        dark = torch.ones(len(CAMERA), COLUMNS)
        dark[only[0], slice(*AMPLIFIERS[only[1]])] = 0.0
        lights = [light * (1 - no) for light, no in zip(lights, dark, strict=True)]
    added = [torch.zeros_like(light) for light in lights]
    for pair in pairs:
        (source, one), (target, two) = pair.source, pair.target
        copy = left_by(pair, lights[source][:, slice(*AMPLIFIERS[one])])
        copy = copy.flip([axis for axis, turn in enumerate(pair.turned) if turn])
        added[target][:, slice(*AMPLIFIERS[two])] += copy
    images = [
        expose(light, 100 * seed + number) + copy.float()
        for number, (light, copy) in enumerate(zip(lights, added, strict=True))
    ]
    return images, added


@pytest.fixture(scope="module")
def mosaic():
    images, added = camera(1)
    return dict(images=images, added=added, pairs=measure_crosstalk(images, CAMERA))


def test_crosstalk_is_found_and_measured(mosaic):
    pairs = mosaic["pairs"]
    assert [(p.source, p.target, p.turned) for p in pairs] == [
        (p.source, p.target, p.turned) for p in PAIRS
    ]
    light = torch.tensor([3000.0, 10000.0, 30000.0, 55000.0])
    for pair, true in zip(pairs, PAIRS, strict=True):
        off = left_by(pair, light) - left_by(true, light)
        assert (off.abs() < 0.3 * NOISE + 0.04 * left_by(true, light).abs()).all()
        full = float(left_by(true, torch.tensor(WELL)))
        assert abs(pair.full - full) < 5 * pair.full_error + 0.03 * abs(full)
        assert 0 < pair.slope_error < 3e-4 and 0 < pair.full_error < NOISE


def test_no_crosstalk_is_made_up():
    images, _ = camera(2, ())
    assert measure_crosstalk(images, CAMERA) == ()
    assert measure_crosstalk(images[:1], [Detector(GAIN)]) == ()
    # A trail may cross two detectors at the same place.
    line = trail(100.0, (-50.0, 220.0), (700.0, 380.0), 20.0)
    images = [
        expose(bright_stars(12, 90 + n) + (line if n < 2 else 0), n) for n in range(4)
    ]
    assert measure_crosstalk(images, CAMERA) == ()


@pytest.mark.parametrize("kind", [0, 1])
def test_a_score_does_not_come_from_a_line(kind):
    r = draw(5)
    side = _Side((0, 0), (4000, 2000), 0, *torch.zeros(6, 1))
    squares = torch.rand(300, 2, generator=r) * torch.tensor([250.0, 125.0])
    votes = torch.randn(300, generator=r)
    # Every place agrees a little.
    voters = _Voters(side, votes, squares.long(), votes)
    assert not _on_lines(votes + 0.7, voters, kind)
    # A third of the places agree well, and they lie on a line.
    along = torch.arange(100.0)
    squares[:100] = torch.stack((40 + 0.3 * along, 10 + along), 1)
    votes[:100] = 3.0
    voters = replace(voters, squares=squares.long())
    assert float(_score(votes)) > 8
    assert _on_lines(votes, voters, kind)


def test_known_pairs_are_measured_on_every_exposure(mosaic):
    faint = replace(MIRRORED, slope=1.5e-4)
    images, _ = camera(3, (faint,))
    assert measure_crosstalk(images, CAMERA) == ()
    asked = replace(faint, slope=0.0, slope_error=math.inf, full_error=math.inf)
    (first,) = measure_crosstalk(images, CAMERA, known=[asked])
    images, _ = camera(4, (faint,))
    (both,) = measure_crosstalk(images, CAMERA, known=[first])
    (second,) = measure_crosstalk(images, CAMERA, known=[asked])
    for pair in (first, second, both):
        assert abs(pair.slope - faint.slope) < 4 * pair.slope_error
        assert abs(pair.full - faint.slope * WELL) < 4 * pair.full_error
    assert both.slope_error < min(first.slope_error, second.slope_error)
    assert min(first.full, second.full) < both.full < max(first.full, second.full)
    # What has no error stays as it is, and so does a pair without any light.
    fixed = replace(PAIRS[0], full=-470.0)
    assert measure_crosstalk(mosaic["images"], CAMERA, known=[fixed])[0] == fixed
    dark = [expose(torch.zeros(ROWS, COLUMNS).double(), n) for n in range(4)]
    assert measure_crosstalk(dark, CAMERA, known=[first]) == (first,)


@pytest.mark.parametrize("value", [0.0, SKY, 1.02 * FULL])
def test_an_amplifier_without_a_sky_tells_nothing_of_a_pair(mosaic, value):
    images = [image.clone() for image in mosaic["images"]]
    images[1][:, :320] = images[3][:, :320] = value
    known = mosaic["pairs"]  # in the order of PAIRS
    strong, upside_down, same_detector, mirrored = measure_crosstalk(
        images, CAMERA, known=known
    )
    for pair, before in ((strong, known[0]), (mirrored, known[3])):
        assert pair.slope == before.slope and pair.slope_error == before.slope_error
        assert pair.full == pytest.approx(before.full, rel=1e-6)
    assert upside_down.slope_error < known[1].slope_error
    assert same_detector.slope_error < known[2].slope_error
    # A pair that asks for its first measure still asks for it.
    asked = replace(STRONG, slope=0.0, slope_error=math.inf, full_error=math.inf)
    first, *_ = measure_crosstalk(images, CAMERA, known=[asked])
    assert first.source == STRONG.source and first.slope_error == math.inf
    light = crosstalk_light(images, CAMERA, known)[0]
    if value < FULL:
        assert light is None
    else:
        assert (light.mean == known[0].full).all() and len(light.mean) == ROWS * 320


@pytest.mark.parametrize(
    "shares, only", [((8e-3, 3e-3), ()), ((8e-3, 3e-3), (1, 0)), ((3e-2, 1e-2), (1, 0))]
)
def test_a_copy_of_a_copy_is_no_pair(shares, only):
    """Copies that are bright pass for stars, and may be the only ones of their amplifier. What
    they seem to leave lies where the star itself leaves something, or on the star."""
    one = Crosstalk((1, 0), (2, 0), (False, True), shares[0])
    two = Crosstalk((1, 0), (3, 1), (True, False), shares[1])
    images, _ = camera(101, (one, two), 300, only)
    pairs = measure_crosstalk(images, CAMERA)
    assert [(p.source, p.target, p.turned) for p in pairs] == [
        (p.source, p.target, p.turned) for p in (one, two)
    ]
    for pair, share in zip(pairs, shares, strict=True):
        assert pair.slope == pytest.approx(share, rel=0.03)
        assert pair.full == pytest.approx(share * WELL, abs=0.02 * share * WELL + 3)


def test_one_bright_region_does_not_bend_the_curve():
    faint = replace(MIRRORED, slope=1.5e-4)
    images, _ = camera(7, (faint,), 60)
    # A bleed along the edge that holds less than a full well, and a faint pattern of the
    # target where its copy lies.
    y, x = grid()
    wave = torch.sin(x / 5)
    bleed = torch.where((y < 48) & (x < 280), 50000 + 3000 * wave, 0.0)
    images[0] += bleed.flip(1).float()
    images[3] += (faint.slope * bleed + 0.3 * NOISE * wave * (bleed > 0)).float()
    asked = replace(faint, slope=0.0, slope_error=math.inf, full_error=math.inf)
    (pair,) = measure_crosstalk(images, CAMERA, known=[asked])
    assert pair.bend == 0
    assert abs(pair.slope - faint.slope) < 3 * pair.slope_error < 5e-4


def test_very_bright_stars_do_not_mislead_the_fit():
    # Two of them at the same place: most full wells leave their copy on a star.
    lights = [bright_stars(160, 500 + n) for n in range(4)]
    for number, x, y in ((1, 160.0, 380.0), (0, 150.0, 400.0)):
        lights[number] += star(x, y, 1e7, 33.0, lights[number])
    images = [expose(light, 500 + n) for n, light in enumerate(lights)]
    images[0][:, :320] += left_by(STRONG, lights[1][:, :320]).float()
    asked = replace(
        STRONG, slope=0.0, bend=0.0, slope_error=math.inf, full_error=math.inf
    )
    (pair,) = measure_crosstalk(images, CAMERA, known=[asked])
    light, full = torch.tensor(30000.0), torch.tensor(WELL)
    assert float(left_by(pair, light) / left_by(STRONG, light)) == pytest.approx(
        1, abs=0.04
    )
    assert pair.full == pytest.approx(float(left_by(STRONG, full)), rel=0.05)


def test_crosstalk_light_is_what_was_added(mosaic):
    table = [replace(p, full=float(left_by(p, torch.tensor(WELL)))) for p in PAIRS]
    lights = crosstalk_light(mosaic["images"], CAMERA, table)
    for light, added in zip(lights, mosaic["added"], strict=True):
        model, error = torch.zeros(2, ROWS, COLUMNS, dtype=torch.float64)
        model[light.rows, light.columns] = light.mean.double()
        error[light.rows, light.columns] = light.variance.sqrt().double()
        off = (model - added).abs()
        # The light of a star is known to its noise, and at the rim of a well to less.
        assert float((off < 0.1 * NOISE + 3 * error).double().mean()) > 0.9999
        assert off[added.abs() > NOISE].median() < 0.02 * NOISE + 0.03 * NOISE
    assert crosstalk_light(mosaic["images"], CAMERA, table[:1])[1:] == [None] * 3
    # The order of the pixels in memory does not matter, nor how the work is shared.
    turned = [image.T.contiguous().T for image in mosaic["images"]]
    with ThreadPoolExecutor(2) as pool:
        assert measure_crosstalk(turned, CAMERA, executor=pool) == mosaic["pairs"]
        again = crosstalk_light(turned, CAMERA, table, executor=pool)
    for one, two in zip(lights, again, strict=True):
        for name in ("rows", "columns", "mean", "variance"):
            assert torch.equal(getattr(one, name), getattr(two, name))
    flat = torch.full((ROWS, COLUMNS), 0.5)
    flat[light.rows[0], light.columns[0]] = 0.0
    halved = light.divided_by(flat)
    assert halved.mean[0] == 0 and torch.equal(halved.mean[1:], 2 * light.mean[1:])
    assert torch.equal(halved.variance[1:], 4 * light.variance[1:])


def test_what_is_not_known_of_a_pair_adds_nothing(mosaic):
    images, known = mosaic["images"], replace(STRONG, full=-470.0, full_error=2.0)
    unknown = replace(known, slope=0.0, bend=0.0, slope_error=math.inf)
    asked = replace(unknown, full_error=math.inf)
    assert crosstalk_light(images, CAMERA, [asked]) == [None] * 4
    light = crosstalk_light(images, CAMERA, [known])[0]
    both = crosstalk_light(images, CAMERA, [known, asked])[0]  # their copies coincide
    assert torch.equal(light.mean, both.mean)
    assert torch.equal(light.variance, both.variance)
    # Full wells may be known without the light below them.
    wells = crosstalk_light(images, CAMERA, [unknown])[0]
    assert wells.mean.min() == -470 and wells.variance.max() < 470**2


def test_a_full_well_on_the_flank_of_a_star_may_hold_less():
    light = star(160.0, 380.0, 1e6, 12.0, torch.zeros(ROWS, COLUMNS))
    images = [expose(light if n == 1 else 0 * light, n) for n in range(4)]
    table = [replace(STRONG, full=float(left_by(STRONG, torch.tensor(WELL))))]
    model = crosstalk_light(images, CAMERA, table)[0]
    here = (model.rows, model.columns)
    error = model.variance.sqrt()
    off = (model.mean - left_by(STRONG, light)[here]).abs() / error
    # Left and right of the core, where all wells of a column are full.
    beside, held = (model.rows - 380).abs() < 6, light[here]
    between = beside & (held > FULL) & (held < WELL)
    assert between.sum() > 10 and off[between].max() < 1.2
    # Further inside and outside the copy is known better.
    known = beside & ((held > 3 * WELL) | (held < 0.9 * FULL))
    share = error / model.mean.abs()
    assert share[known].median() < 0.031 and share[between].min() > 0.05


def test_copies_of_stars_are_no_defects(mosaic):
    image, added = mosaic["images"][0], mosaic["added"][0]
    light = crosstalk_light(mosaic["images"], CAMERA, mosaic["pairs"])[0]
    before = image.clone()
    without = find_defects(image, DETECTOR)
    found = find_defects(image, DETECTOR, crosstalk=light)
    assert torch.equal(image, before)
    copies = flagged(found, QualityBit.CROSSTALK)
    assert not flagged(without, QualityBit.CROSSTALK).any()
    assert copies[added.abs() > 0.5 * NOISE].double().mean() > 0.99
    assert copies[added.abs() < 0.1 * NOISE].double().mean() < 1e-3
    wrong = QualityBit.BAD_PIXEL | QualityBit.COSMIC_RAY
    assert flagged(without, wrong)[copies].sum() > 500
    assert flagged(found, wrong)[copies].sum() < 10
    # What was added is in the mean, and how well it is known in the variance.
    share = (found.mean() - added)[copies] / found.variance()[copies].sqrt()
    assert share.abs().median() < 0.3 and share.abs().quantile(0.99) < 2
    assert (found.ivar()[copies] == 0).all()
    kept = found.ivar(ignore=wrong | QualityBit.SATURATED)
    assert (kept[copies] > 0).double().mean() > 0.98
    clean, _ = found.restored(image)
    assert float((clean - (image - added))[copies].abs().median()) < 0.3 * NOISE


def test_measures_of_a_pair_are_averaged_by_their_errors():
    one = replace(MIRRORED, slope=2e-3, bend=1e-8, slope_error=3e-4)
    two = replace(MIRRORED, slope=3e-3, slope_error=4e-4, full=90.0, full_error=2.0)
    both = _mean(one, two)
    assert both.slope == pytest.approx(0.64 * 2e-3 + 0.36 * 3e-3)
    assert both.bend == pytest.approx(0.64e-8)
    assert both.slope_error == pytest.approx(2.4e-4)
    assert (both.full, both.full_error) == (90.0, 2.0)
    # What is not known adds nothing, and what has no error does not change.
    unknown = replace(two, slope=0.0, slope_error=math.inf)
    assert _mean(one, unknown) == replace(one, full=90.0, full_error=2.0)
    assert _mean(unknown, one) == replace(one, full=90.0, full_error=2.0)
    exact = replace(one, slope_error=0.0, full=80.0, full_error=0.0)
    assert _mean(exact, two) == exact


def test_crosstalk_arguments(mosaic):
    images, light = mosaic["images"], crosstalk_light(mosaic["images"], CAMERA, PAIRS)
    with pytest.raises(ValueError, match="same length"):
        measure_crosstalk(images, CAMERA[:3])
    with pytest.raises(ValueError, match="same length"):
        crosstalk_light(images, CAMERA, PAIRS, masks=[images[0] > 0])
    with pytest.raises(TypeError, match="Boolean"):
        measure_crosstalk(images, CAMERA, masks=images)
    uneven = [DETECTOR] * 3 + [Detector(GAIN, FULL, ((0, 256), (256, 640)))]
    with pytest.raises(ValueError, match="same number"):
        measure_crosstalk(images, uneven)
    with pytest.raises(ValueError, match="differ in size"):
        crosstalk_light(images, uneven, PAIRS)
    for name in ((4, 0), (0, 2), (-1, 0)):
        with pytest.raises(ValueError, match="no amplifier"):
            crosstalk_light(images, CAMERA, [replace(STRONG, source=name)])
    with pytest.raises(ValueError, match="light on this image"):
        find_defects(images[0][:300], DETECTOR, crosstalk=light[0])


def falling(y: torch.Tensor) -> torch.Tensor:
    """The light of the sky, which falls towards the first rows as on some CCDs of OmegaCAM."""
    return SKY - 6 * NOISE * (1 - y / 45).clamp_min(0) - NOISE * torch.exp(-y / 60)


def test_the_sky_follows_the_light_to_a_border():
    light = stars(60, 71)
    y, _ = grid()
    sky = falling(y)
    background = find_defects(
        expose(light + sky - SKY, 72), DETECTOR, trails=False
    ).background
    off = (background.level() - sky).abs() / NOISE
    assert off[light < NOISE / 5].max() < 1 and off.mean() < 0.1
    noise = (sky * GAIN + READ**2).sqrt() / GAIN
    assert (background.noise() / noise - 1).abs().max() < 0.25


def test_the_sky_follows_a_wide_reflection():
    """A very bright star leaves a disc of light, which ends within a cell."""
    y, x = grid(1408, 1024)
    away = torch.hypot(y - 650, x - 500)
    light = 30 * NOISE * ((400 - away) / 150).clamp(0, 1)
    detector = Detector(GAIN, FULL)
    background = find_defects(expose(light, 76), detector, trails=False).background
    off = (background.level() - SKY - light).abs() / NOISE
    assert off.max() < 6 and off.mean() < 0.4


def test_hits_are_found_where_the_light_falls():
    y, _ = grid()
    image = expose(falling(y) - SKY, 73)
    place = torch.randint(2, COLUMNS - 3, (60,), generator=draw(74))
    row = torch.randint(0, 60, (60,), generator=draw(75))
    hit = torch.zeros(ROWS, COLUMNS, dtype=torch.bool)
    hit[row, place] = hit[row, place + 1] = True
    found = find_defects(image + 12 * NOISE * hit, DETECTOR)
    assert flagged(found, QualityBit.COSMIC_RAY)[hit].float().mean() > 0.95
    alone = find_defects(image, DETECTOR)
    assert flagged(alone, QualityBit.COSMIC_RAY).sum() < 5 and not alone.lines


@pytest.mark.parametrize("sharp", [True, False])
def test_a_block_of_bad_columns_is_no_trail(sharp):
    """It has sharp sides, though it may be wide at one end and narrow at the other. Light
    as wide and as bright, with the sides of a star, is a trail."""
    shape = (2048, 640)
    y, x = grid(*shape)
    if sharp:
        light = 0.7 * NOISE * ((x > 300) & (x < 312 - 8 * y / shape[0]))
    else:
        light = trail(0.7, (304.0, -20.0), (306.0, 2068.0), 6.0, shape)
    found = find_defects(
        expose(light + stars(60, 76, 4.0, *shape), 77), Detector(GAIN, FULL)
    )
    assert len(found.trails) == (0 if sharp else 1)


@pytest.mark.parametrize("fwhm", [2.5, 4.0, 6.0])
@pytest.mark.parametrize("beyond", [-2.0, 0.0, 2.0])
def test_a_star_that_the_last_row_cuts_is_no_hit(fwhm, beyond):
    """The network needs a multiple of eight rows, so the image goes on a little for it."""
    width = fwhm / (2 * math.sqrt(2 ** (1 / 3) - 1))
    light = star(128.0, 249 + beyond, 5000 * NOISE, width, torch.empty(250, 256))
    found = find_defects(
        expose(light, 78), Detector(GAIN, math.inf), fwhm=fwhm, trails=False
    )
    assert flagged(found, QualityBit.COSMIC_RAY).sum() < 3


def test_illuminated_mask_and_detector_from_header():
    from torchsky.experimental.defects import Detector, illuminated_mask
    from torchsky.experimental.defects._background import _parse_section

    # MegaCam-style 4644x2112 with 32-px overscan on left/right and 32-px on top
    shape = (4644, 2112)
    hdr = {
        "DATASEC": "[33:2080,1:4612]",
        "DSECA": "[33:1056,1:4612]",
        "DSECB": "[1057:2080,1:4612]",
        "BSECA": "[1:32,1:4612]",
        "BSECB": "[2081:2112,1:4612]",
        "GAIN": 1.62,
        "SATURATE": 65000.0,
    }
    assert _parse_section("[33:2080,1:4612]", shape) == (0, 4612, 32, 2080)
    assert _parse_section("[2080:33,4612:1]", shape) == (0, 4612, 32, 2080)

    mask_raw = illuminated_mask(shape, hdr)
    assert mask_raw.shape == shape and mask_raw.dtype == torch.bool
    assert not bool(mask_raw[:, :32].any())
    assert not bool(mask_raw[:, 2080:].any())
    assert not bool(mask_raw[4612:, :].any())
    assert bool(mask_raw[:4612, 32:2080].all())

    # Single margin knob erodes 10 px inside DATASEC
    mask_guard = illuminated_mask(shape, hdr, margin=10)
    assert not bool(mask_guard[:, :42].any())
    assert not bool(mask_guard[:, 2070:].any())
    assert not bool(mask_guard[:10, :].any())
    assert not bool(mask_guard[4602:, :].any())
    assert bool(mask_guard[10:4602, 42:2070].all())

    # Detector.from_header reads gain, saturation, and amplifier spans from DSECA/DSECB
    det = Detector.from_header(hdr, shape)
    assert det.gain == pytest.approx(1.62)
    assert det.saturation == pytest.approx(65000.0)
    assert det.spans(shape[1]) == ((0, 1056), (1056, 2112))

    # Asymmetric 3-amplifier header with caller-supplied gain
    hdr3 = {
        "DSECA": "[1:200,1:512]",
        "DSECB": "[201:600,1:512]",
        "DSECC": "[601:900,1:512]",
    }
    det3 = Detector.from_header(hdr3, (512, 900), gain=2.0)
    assert det3.gain == pytest.approx(2.0)
    assert det3.saturation == math.inf
    assert det3.spans(900) == ((0, 200), (200, 600), (600, 900))

    # Missing gain in both caller and header must raise ValueError
    with pytest.raises(ValueError, match="gain"):
        Detector.from_header(hdr3, (512, 900))

    # Single-amp header sets amplifiers=None and spans(W) returns ((0, W),)
    det1 = Detector.from_header({"EGAIN": 1.5}, (200, 300))
    assert det1.amplifiers is None and det1.spans(300) == ((0, 300),)

    # Already-trimmed archive image (no DATASEC) falls back to full frame minus margin
    mask_trim = illuminated_mask((200, 300), {}, margin=5)
    assert not bool(mask_trim[:5, :].any()) and not bool(mask_trim[:, -5:].any())
    assert bool(mask_trim[5:195, 5:295].all())

    # Real MegaCam/NOAO empty-section sentinel '[0:0,0:0]' in BSECA/BSECB is ignored cleanly
    hdr_zero = {**hdr, "BSECA": "[0:0,0:0]", "BSECB": "[0:0,0:0]"}
    assert torch.equal(illuminated_mask(shape, hdr_zero), mask_raw)


def test_background_variance_invariant_to_1000_sigma_star():
    """Injecting a +1000 sigma star into raw counts must change bg_var at that pixel by < 1e-4."""
    from torchsky.experimental.defects import background_variance

    h, w = 512, 512
    amps = ((0, 256), (256, 512))
    yy, xx = grid(h, w)
    # Smooth sky + read-noise variance with amplifier step and spatial gradient
    bg_var_true = torch.where(
        xx < 256,
        25.0 + 0.005 * yy + 0.004 * xx,
        36.0 + 0.004 * yy - 0.003 * (xx - 256),
    ).float()
    gain = 1.6
    rng = draw(901)
    sky_noise = torch.randn((h, w), generator=rng) * bg_var_true.sqrt()
    # Archive VARIANCE includes source + sky Poisson noise (clamped excess above sky)
    var_before = bg_var_true + sky_noise.clamp_min(0.0) / gain

    # Inject a +1000 sigma Moffat star at (y0=200, x0=120) directly into counts & archive VARIANCE
    y0, x0 = 200, 120
    sigma_here = float(bg_var_true[y0, x0].sqrt().item())
    bright_star = star(
        float(x0), float(y0), 1000.0 * sigma_here, 2.2, bg_var_true
    ).float()
    var_after = bg_var_true + (sky_noise + bright_star).clamp_min(0.0) / gain

    bg_before = background_variance(var_before, amplifiers=amps, cell=128)
    bg_after = background_variance(var_after, amplifiers=amps, cell=128)

    # Raw archive variance jumped by > 10x on the star; background variance changes by < 1e-4!
    assert float(var_after[y0, x0] / var_before[y0, x0]) > 10.0
    rel_change = abs(float(bg_after[y0, x0] - bg_before[y0, x0])) / float(
        bg_before[y0, x0]
    )
    assert rel_change < 1e-4, f"self-information leak: rel_change={rel_change:.2e}"
    # Also accurately recovers the true smooth background variance across both amplifiers
    rel_acc = ((bg_after - bg_var_true).abs() / bg_var_true).median().item()
    assert rel_acc < 0.02
