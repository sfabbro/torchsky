"""torchsky.experimental.defects: cosmic rays, trails, bad columns and full wells.

The scenes are made here, star by star and electron by electron, so the truth does not come
from the code that is tested.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import replace

import pytest
import torch

from torchsky.experimental.defects import (
    Defects,
    DefectNetwork,
    Detector,
    Line,
    find_defects,
    link_trails,
    trail_light,
)
from torchsky.experimental.defects._background import measure_background
from torchsky.experimental.defects._detector import (
    bad_columns,
    row_offsets,
    saturation,
    sharper_than_stars,
    star_width,
)
from torchsky.experimental.defects._fit import Path
from torchsky.experimental.defects._radon import radon_levels
from torchsky.experimental.defects._trails import _shape_kind
from torchsky.experimental.defects._votes import chord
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
    image[50, 60] = torch.nan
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
    assert with_stars.view(-1)[peak] > 1.2 * without.view(-1)[peak]
    assert abs(float(without.view(-1)[peak]) / NOISE**2 - 1) < 0.2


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


def test_the_spike_of_a_star_is_no_trail():
    y, x = grid()
    well = star(300.0, 380.0, 3e6, 3.9, x)
    along = ((x - 300) + (y - 380)) / math.sqrt(2)
    away = ((x - 300) - (y - 380)) / math.sqrt(2)
    spike = 4e4 * NOISE / (400 + along**2) * torch.exp(-((away / 2.5) ** 2))
    found = find_defects(expose(well + spike, 6), DETECTOR)
    assert not found.trails
    assert any(line.kind == "spike" for line in found.lines)


def test_a_line_along_a_column_is_no_trail():
    y, x = grid()
    light = 2 * NOISE * torch.exp(-(((x - 250 - 0.002 * y) / 2.5) ** 2))
    assert not find_defects(expose(light, 7), DETECTOR).trails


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


def test_a_wide_trail_across_a_corner_is_found():
    shape, start, end = (1536, 1280), (560.0, -10.0), (1290.0, 600.0)
    light = trail(1.3, start, end, 43.0, shape) + stars(60, 22, 4.0, *shape)
    (line,) = find_defects(expose(light, 22), Detector(GAIN, FULL)).trails
    assert off_line(line, start, end) < 4 and line.length < 25 * line.fwhm


def test_ripples_of_the_sky_are_no_trail():
    """Stray light and fringes make many parallel ridges, a trail makes one."""
    y, x = grid(1536, 1280)
    phase = 2 * math.pi * (y - 0.03 * x) / 24
    light = 0.35 * NOISE * (1 + phase.sin()) + stars(60, 23, 4.0, 1536, 1280)
    defects = find_defects(expose(light, 23), Detector(GAIN, FULL))
    assert defects.lines and not defects.trails


@pytest.mark.parametrize(
    "kind, ends, fwhm, snr, support, contrast, chord, steady, stops",
    [
        # Confirmed on the detectors next to them.
        ("trail", (1314, -8, 2046, 609), 42.8, 44.4, 1.00, 1.15, 10.3, 1.00, 0),
        ("trail", (2, 570, 2046, 1206), 22.9, 14.5, 0.91, 1.83, 8.3, 1.00, 0),
        ("trail", (362, 2, 1, 766), 29.0, 12.5, 0.92, 1.36, 6.9, 1.00, 0),
        ("trail", (-11, 386, 2048, 4190), 28.1, 15.9, 0.80, 2.72, 5.0, 0.78, 0),
        ("trail", (0, 2214, 1823, 1643), 6.7, 10.3, 0.82, 1.67, 10.3, 0.99, 1),
        # The ghost of a star, a fringe, the halo of a star, and two bands of the sky.
        ("peaked", (672, 110, 1727, 493), 6.6, 8.7, 0.81, 3.49, 7.5, 0.61, 2),
        ("weak", (2, 3688, 2046, 3794), 43.9, 12.9, 0.94, 1.56, 6.5, 0.85, 0),
        ("blob", (2064, 4258, 1750, 4610), 30.0, 36.5, 0.91, 1.39, 4.4, 0.83, 0),
        ("blob", (680, 2, 2008, 3326), 147.0, 56.5, 0.94, 1.31, 11.7, 0.80, 0),
        ("blob", (98, 3303, 2046, 2479), 151.0, 39.6, 0.97, 1.63, 16.2, 1.00, 0),
    ],
)
def test_lines_of_real_detectors_get_their_kind(
    kind, ends, fwhm, snr, support, contrast, chord, steady, stops
):
    """Values measured on MegaCam images."""
    start, end = ends[:2], ends[2:]
    path, flat = Path(True, 4612, (0.0, 0.0, 0.0), 0, 4611, 32), torch.ones(9)
    line = Line(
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
    assert _shape_kind(line, 4.0, None) == kind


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
    close = (one.packed_log_odds.int() - two.packed_log_odds.int()).abs()
    assert close.max() <= 1
    # Another shape is not an error.
    wide = scene["image"][-128:, :256]
    again = find_defects(wide, detector, network=compiled, trails=False)
    assert again.bits.shape == wide.shape
    assert network.compiled((128, 128), file).shape == (128, 128)  # read, not written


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


def test_a_trail_is_followed_where_it_is_too_faint_for_a_search():
    """The third detector sees a quarter of the light of the others."""
    light = [
        trail(peak, *across(k), fwhm=5.0) for k, peak in enumerate((1.2, 1.0, 0.3))
    ]
    images = [expose(stars(60, 30 + k) + light[k], 30 + k) for k in range(3)]
    alone = [find_defects(image, DETECTOR) for image in images]
    alone[2] = replace(alone[2], lines=())  # as if the search had seen nothing
    linked = link_trails(images, alone, headers(3))
    (piece,) = linked[2].trails
    assert piece.linked and off_line(piece, *across(2)) < 1.5
    # So little light flags no pixel, but it is known.
    assert not flagged(linked[2], QualityBit.STREAK).any()
    assert float(linked[2].mean().sum() / light[2].sum()) == pytest.approx(1, abs=0.3)
    # All three are one trail, and what was given stays as it was.
    assert len({line.track for one in linked for line in one.trails} - {None}) == 1
    assert not alone[2].trails and not alone[2].mean().any()
    assert all(line.track is None for one in alone for line in one.trails)
    assert all(torch.equal(linked[k].bits, alone[k].bits) for k in range(2))


def test_a_trail_may_end_on_a_detector_if_that_is_clear():
    """The shutter closes while the satellite is on the third detector."""
    for peak, clear in ((20.0, True), (0.5, False)):
        light = [trail(peak, *across(k), fwhm=5.0) for k in range(3)]
        columns = grid()[1]
        light[2] = light[2] * (columns < 0.35 * COLUMNS)
        images = [expose(stars(60, 35) + light[k], 35 + k) for k in range(3)]
        found = [find_defects(image, DETECTOR) for image in images]
        found[2] = replace(found[2], lines=())
        pieces = link_trails(images, found, headers(3))[2].trails
        assert len(pieces) == clear
        if clear:
            assert abs(pieces[0].end[0] - 0.35 * COLUMNS) < 40


def test_a_line_that_leads_to_a_spike_is_no_trail():
    images = [expose(stars(60, 40 + k), 40 + k) for k in range(2)]
    found = [find_defects(image, DETECTOR) for image in images]
    ends = [
        ((0.0, 100 + 201.0 * k), (COLUMNS - 1.0, 100 + 201.0 * k + 191.7))
        for k in range(2)
    ]
    light = [trail(3.0, *e) for e in ends]
    lines = [
        find_defects(i + t.float(), DETECTOR).trails[0]
        for i, t in zip(images, light, strict=True)
    ]
    found[0] = found[0].with_lines((lines[0],))
    found[1] = found[1].with_lines((replace(lines[1], kind="spike"),))
    linked = link_trails(images, found, headers(2))
    assert [line.kind for line in linked[0].lines] == ["spike"]
    assert not flagged(linked[0], QualityBit.STREAK).any()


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
    data = residual * 10
    core, bleed = saturation(
        data, torch.ones(40, 5, dtype=torch.bool), 9000.0, residual
    )
    assert core.sum() == 1 and bleed[10:20, 2].all() and bleed.sum() == 10


def test_a_small_image_shows_its_bad_columns_and_no_others():
    quiet = torch.randn(40, 160, 400, generator=draw(13))
    for image in quiet:
        flagged_, known = bad_columns(image, torch.ones_like(image))
        assert not flagged_.any() and len(known) <= 1
    quiet[0, :, 33] -= 3.0
    flagged_, _ = bad_columns(quiet[0], torch.ones_like(quiet[0]))
    assert flagged_[:, 33].all() and flagged_.sum() == 160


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


def test_the_width_of_stars_and_what_is_sharper():
    y, x = grid()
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
        assert not sharper_than_stars(light.float(), peaks, fwhm).any()
        light[300, 300] += 90.0
        assert sharper_than_stars(light.float(), light > 10, fwhm)[300, 300]
    assert star_width(torch.zeros(ROWS, COLUMNS)) is None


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
    with pytest.raises(ValueError, match="columns"):
        find_defects(image, Detector(1.0, 1e4, ((0, 100),)))
    with pytest.raises(ValueError, match="at least 128"):
        find_defects(image[:100], Detector(1.0))
    with pytest.raises(ValueError, match="shape of image"):
        find_defects(image, DETECTOR, mask=torch.ones(3, 3, dtype=torch.bool))
    with pytest.raises(TypeError, match="Boolean"):
        find_defects(image, DETECTOR, mask=torch.ones(ROWS, COLUMNS))
    with pytest.raises(ValueError, match="fwhm"):
        find_defects(image, DETECTOR, fwhm=0.0)
    with pytest.raises(ValueError, match="threshold"):
        find_defects(image, DETECTOR, threshold=1.0)
    with pytest.raises(ValueError, match="same length"):
        link_trails([image], [], [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_same_bits(scene):
    there = find_defects(scene["image"].cuda(), DETECTOR)
    assert there.bits.device.type == "cuda"
    same = there.bits.cpu() == scene["found"].bits
    assert same.float().mean() > 0.9995
    assert len(there.trails) == 1
