"""Ghosts of bright stars: circles found on simulated exposures, and their light."""

from __future__ import annotations

import math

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


def even(u, v):
    return torch.ones(torch.broadcast_shapes(u.shape, v.shape))


def mirror(u, v):
    """A camera in front of the mirror that is wider than high, on three arms."""
    dark = (u / 0.45) ** 2 + (v / 0.33) ** 2 < 1
    for angle in (10, 100, 230):
        x, y = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        dark = dark | ((u * x + v * y > 0) & ((v * x - u * y).abs() < 0.05))
    return (~dark).float()


# what stands in front of the mirror moves over it by 0.1 radii towards the corner of the camera
DRIFT = -0.1 / 2200


def exposure(
    seed: int,
    brightness: float = 1.0,
    ghosts: Ghosts = TRUE,
    through=even,
    turn: float = 0.0,
    axis=(0.0, 0.0),
):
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
                dx = x - u + c.shift * (u - axis[0])
                dy = y - v + c.shift * (v - axis[1])
                away = torch.hypot(dx, dy)
                disc = torch.sigmoid((c.radius - away) / ghosts.blur)
                p, q = (
                    dx / c.radius - ghosts.drift * u,
                    dy / c.radius - ghosts.drift * v,
                )
                cos, sin = math.cos(turn), math.sin(turn)
                seen = through(cos * p + sin * q, cos * q - sin * p)
                ghost += a * c.share * disc * seen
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
    true, found = TRUE.circles[0], measured.circles[0]
    assert len(measured.circles) == 1
    assert abs(found.radius - true.radius) < max(4 * found.radius_error, 1.5)
    # a star is known to a few pixels
    assert abs(found.shift - true.shift) < 4e-3
    assert found.share == 1.0
    assert abs(measured.blur - TRUE.blur) < 1.5
    # the hole is a part of the mirror that is dark
    line = (torch.arange(len(measured.pupil)) + 0.5) / 60 - 1.2
    away = torch.hypot(line, line[:, None])
    assert float(measured.pupil[away < 0.35].mean()) < 0.1
    assert abs(float(measured.pupil[(away > 0.55) & (away < 0.9)].mean()) - 1) < 0.05
    drift = (TRUE.circles[0].shift - TRUE.circles[1].shift) / true.radius
    assert abs(measured.drift / drift - 1) < 0.3


def test_their_light_is_that_of_another_exposure(field, measured):
    images, added, found = field[1]
    lights = ghost_light(found, measured)
    assert left_over(lights, added) < 0.03


CAMERA = Ghosts(
    (GhostCircle(300.0, 0.03, 1.0), GhostCircle(170.0, 0.012, 1.5)),
    blur=4.0,
    drift=DRIFT,
)
DETECTORS = [Detector(gain=1.5, saturation=0.9 * FULL)] * 9


@pytest.fixture(scope="module")
def shadowed():
    images, added = exposure(11, 4.0, CAMERA, mirror)
    return added, ghost_field(images, DETECTORS, HEADERS)


@pytest.fixture(scope="module")
def camera(shadowed):
    return measure_ghosts([shadowed[1]])


def test_the_mirror_is_seen_in_its_ghosts(camera):
    assert len(camera.circles) == 2
    for true, found in zip(CAMERA.circles, camera.circles):
        assert abs(found.radius - true.radius) < max(4 * found.radius_error, 1.5)
    assert abs(camera.drift / DRIFT - 1) < 0.3
    line = (torch.arange(len(camera.pupil)) + 0.5) / 60 - 1.2
    true = mirror(line, line[:, None])
    inside = torch.hypot(line, line[:, None]) < 0.95
    wrong = ((camera.pupil > 0.5).float() - true)[inside].abs().mean()
    assert float(wrong) < 0.04


def test_a_turned_telescope(shadowed, camera):
    """The arms lie elsewhere on the detectors, as they do on most mounts during a night, and the
    camera sits a little beside its place."""
    added, found = shadowed
    assert left_over(ghost_light(found, camera), added) < 0.03
    images, added = exposure(13, 4.0, CAMERA, mirror, -0.8, (-80.0, 120.0))
    lights = ghost_light(ghost_field(images, DETECTORS, HEADERS), camera)
    assert left_over(lights, added) < 0.03
    turn = next(light.turn for light in lights if light is not None)
    assert abs(math.atan2(float(turn[0, 1]), float(turn[0, 0])) + 0.8) < 0.03


def test_the_mirror_serves_another_filter(camera):
    other = Ghosts((GhostCircle(240.0, 0.02, 1.0),), blur=4.0, drift=DRIFT)
    images, added = exposure(14, 2.0, other, mirror)
    found = ghost_field(images, DETECTORS, HEADERS)
    known = Ghosts((), pupil=camera.pupil, drift=camera.drift)
    measured = measure_ghosts([found], known=known)
    assert abs(measured.circles[0].radius - 240.0) < 2.0
    assert left_over(ghost_light(found, measured), added) < 0.03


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
