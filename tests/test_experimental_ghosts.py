"""Ghosts of bright stars: circles found on simulated exposures, and their light."""

from __future__ import annotations


import pytest
import torch

from torchsky.experimental.defects import (
    Detector,
    GhostCircle,
    Ghosts,
    find_defects,
    ghost_light,
    measure_ghosts,
    ghost_field,
)
from torchsky.quality import DEFAULT_ZERO_WEIGHT_BITS, QualityBit

SIDE, SCALE, CELL = 1024, 0.3, 16  # pixels, arcseconds
NOISE, LEVEL, FULL = 10.0, 500.0, 60000.0
TRUE = Ghosts(
    (GhostCircle(300.0, 0.03, 1.0), GhostCircle(133.0, 0.045, -1.0)), blur=4.0
)
GAP = 40


def header(row: int, column: int) -> dict:
    """One of nine detectors of a camera that looks at the equator."""
    pitch = SIDE + GAP
    middle = 1.5 * pitch - GAP / 2 + 0.5
    return {
        "NAXIS": 2,
        "NAXIS1": SIDE,
        "NAXIS2": SIDE,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": 30.0,
        "CRVAL2": 0.0,
        "CRPIX1": middle - column * pitch,
        "CRPIX2": middle - row * pitch,
        "CD1_1": -SCALE / 3600,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": SCALE / 3600,
        "CUNIT1": "deg",
        "CUNIT2": "deg",
    }


HEADERS = [header(r, c) for r in range(3) for c in range(3)]


def exposure(seed: int, brightness: float = 1.0, ghosts: Ghosts = TRUE):
    """Nine images with ten bright stars, and the light of the ghosts alone."""
    make = torch.Generator().manual_seed(seed)
    span = 1.5 * (SIDE + GAP) - 60
    places = (torch.rand(10, 2, generator=make) * 2 - 1) * span
    light = brightness * 10 ** (torch.rand(10, generator=make) * 1.0)
    images, added = [], []
    for one in HEADERS:
        x = torch.arange(SIDE) + 1 - one["CRPIX1"]
        y = (torch.arange(SIDE) + 1 - one["CRPIX2"])[:, None]
        image = LEVEL + NOISE * torch.randn(SIDE, SIDE, generator=make)
        ghost = torch.zeros(SIDE, SIDE)
        for (u, v), a in zip(places.tolist(), light.tolist()):
            r = torch.hypot(x - u, y - v)
            for c in ghosts.circles:
                away = torch.hypot(x - (1 - c.shift) * u, y - (1 - c.shift) * v)
                ghost += a * c.share * torch.sigmoid((c.radius - away) / ghosts.blur)
            # a wide halo that is brighter on one side, and full wells with a bleed
            image += 5e5 * a / (r + 3) ** 2.5 * (1 + 0.1 * (x - u) / (r + 1))
            core = 4 + 3 * a**0.5
            image[(r < core) | (((x - u).abs() < 2) & ((y - v).abs() < 8 * core))] = (
                FULL
            )
        full = image >= FULL
        images.append(torch.where(full, FULL, image + ghost))
        added.append(ghost)
    return images, added


def left_over(lights, added) -> float:
    """Share of the squared light of the ghosts that their model does not have."""
    left = total = 0.0
    for light, true in zip(lights, added):
        mean = torch.zeros_like(true) if light is None else light.maps()[0]
        left += float((mean - true).square().sum())
        total += float(true.square().sum())
    return left / total


@pytest.fixture(scope="module")
def field():
    detectors = [Detector(gain=1.5, saturation=0.9 * FULL)] * 9
    out = []
    for seed in (1, 2):
        images, added = exposure(seed)
        out.append((images, added, ghost_field(iter(images), detectors, HEADERS)))
    return out


@pytest.fixture(scope="module")
def measured(field):
    return measure_ghosts([field[0][2]])


def test_the_field_holds_the_stars(field):
    images, _, found = field[0]
    assert found.cells.shape == (9, SIDE // CELL, SIDE // CELL)
    assert found.shapes == ((SIDE, SIDE),) * 9
    # the middle of the middle detector is the middle of the camera
    middle = found.planes[4] @ torch.tensor([SIDE / 2, SIDE / 2, 1.0]).double()
    assert float(middle.abs().max()) < 0.1
    assert 7 <= len(found.stars) <= 10


class Bent:
    """Optics that show the sky 1.5% larger at the corner of the camera than in the middle."""

    def __init__(self, header: dict) -> None:
        self.header = header

    def pixel_to_world(self, x, y):
        u, v = x + 1 - self.header["CRPIX1"], y + 1 - self.header["CRPIX2"]
        bent = SCALE / 3600 * (1 - 2e-9 * (u**2 + v**2))
        return 30.0 - bent * u, bent * v


def test_a_circle_has_one_size_all_over_the_camera(field):
    straight = field[0][2].planes
    images = [torch.full((SIDE, SIDE), LEVEL)] * 9
    bent = ghost_field(images, [Detector(gain=1.5)] * 9, [Bent(h) for h in HEADERS])
    corners = torch.tensor([[0, 0, 1.0], [SIDE - 1, SIDE - 1, 1.0]]).double().T
    off = (bent.planes - straight) @ corners * CELL
    assert float(off.abs().max()) < 1.0  # pixels


def test_circles_are_found_without_a_guess(measured):
    assert len(measured.circles) >= 2
    for true, found in zip(TRUE.circles, measured.circles):
        assert abs(found.radius - true.radius) < max(4 * found.radius_error, 1.5)
        assert abs(found.shift - true.shift) < max(4 * found.shift_error, 2e-3)
    assert measured.circles[0].share == 1.0
    assert measured.circles[1].share < -0.7
    assert abs(measured.blur - TRUE.blur) < 1.5


def test_their_light_is_that_of_another_exposure(field, measured):
    images, added, found = field[1]
    lights = ghost_light(found, measured)
    assert left_over(lights, added) < 0.02


def test_bright_stars_next_to_each_other():
    """Their ghosts are 300 times the noise of a cell, and their halos are brighter still."""
    images, added = exposure(5, brightness=30.0)
    found = ghost_field(
        images, [Detector(gain=1.5, saturation=0.9 * FULL)] * 9, HEADERS
    )
    lights = ghost_light(found, TRUE)
    assert left_over(lights, added) < 0.002


def test_no_ghosts_no_light(field):
    detectors = [Detector(gain=1.5, saturation=0.9 * FULL)] * 9
    images, _ = exposure(3, ghosts=Ghosts((), blur=1.0))
    clean = ghost_field(images, detectors, HEADERS)
    assert measure_ghosts([clean]).circles == ()
    assert all(light is None for light in ghost_light(clean, TRUE))
    assert ghost_light(field[0][2], Ghosts(())) == [None] * 9


def test_the_finder_takes_them_into_account(field, measured):
    images, added, found = field[1]
    lights = ghost_light(found, measured)
    k = max(range(9), key=lambda i: float(added[i].sum()))
    detector = Detector(gain=1.5, saturation=0.9 * FULL)
    defects = find_defects(images[k], detector, ghosts=lights[k], trails=False)
    flagged = (defects.bits & int(QualityBit.GHOST)) > 0
    # a fifth of the noise: the ghosts of the faintest stars are not clear enough to be used
    inside = added[k] > 0.2 * NOISE
    assert float(flagged[inside].float().mean()) > 0.95
    # their pixels are not lost, and what they add is known
    assert not QualityBit.GHOST & DEFAULT_ZERO_WEIGHT_BITS
    off = (defects.mean() - added[k])[inside].abs().median()
    assert float(off) < 0.1 * float(added[k][inside].median())
    assert bool((defects.variance() > 0.9 * NOISE**2).all())
    assert bool((defects.variance() >= lights[k].maps()[1]).all())


def test_wrong_input_is_refused(field):
    images, _, found = field[0]
    detectors = [Detector(gain=1.5)] * 9
    with pytest.raises(ValueError, match="same length"):
        ghost_field(images[:3], detectors, HEADERS)
    with pytest.raises(ValueError, match="same length"):
        ghost_field(images, detectors, HEADERS[:3])
