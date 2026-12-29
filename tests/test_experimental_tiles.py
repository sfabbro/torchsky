"""torchsky.experimental.tiles: every place of the sky has one tile, whose target shows it."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from torchsky.experimental.learned import Learned
from torchsky.experimental.record import Exposure, Response, gather, infer
from torchsky.experimental.render import PSFModes
from torchsky.experimental.tiles import Tiles
from torchsky.map import Observation, Target
from torchsky.sphere.healpix import neighbors, nside2pixarea
from torchsky.wcs import WCS

F64 = torch.float64


def header(ra, dec, pixel, shape, turn=0.0, names=("RA---TAN", "DEC--TAN"), bend=0.0):
    c, s, p = math.cos(turn), math.sin(turn), pixel / 3600
    cards = {
        "NAXIS": 2,
        "NAXIS1": shape[1],
        "NAXIS2": shape[0],
        "CTYPE1": names[0],
        "CTYPE2": names[1],
        "CRVAL1": ra,
        "CRVAL2": dec,
        "CRPIX1": (shape[1] + 1) / 2,
        "CRPIX2": (shape[0] + 1) / 2,
        "CD1_1": -p * c,
        "CD1_2": p * s,
        "CD2_1": p * s,
        "CD2_2": p * c,
    }
    if bend:
        cards |= {"CTYPE1": f"{names[0]}-SIP", "CTYPE2": f"{names[1]}-SIP"}
        cards |= {"A_ORDER": 2, "B_ORDER": 2, "A_0_2": bend, "B_2_0": bend}
    return cards


def everywhere(count: int) -> tuple[Tensor, Tensor]:
    """Positions all over the sky, some at the poles, the equator and the first meridian."""
    r = torch.Generator().manual_seed(0)
    ra = 360 * torch.rand(count, generator=r, dtype=F64)
    dec = torch.rad2deg(torch.asin(2 * torch.rand(count, generator=r, dtype=F64) - 1))
    some = torch.tensor([90.0, -90.0, 89.9999, 0.0, 41.8103, -41.8103], dtype=F64)
    return torch.cat([ra, torch.zeros(6, dtype=F64)]), torch.cat([dec, some])


@pytest.mark.parametrize("order, scale", [(0, 900.0), (4, 60.0), (11, 0.1), (16, 0.01)])
def test_every_position_is_inside_the_target_of_its_tile(order, scale):
    tiles = Tiles(order, scale, margin=20)
    ra, dec = everywhere(50)
    for a, d, tile in zip(ra, dec, tiles.at(ra, dec).tolist()):
        target = tiles.target(tile)
        x, y = target.wcs.world_to_pixel(a, d)
        height, width = target.shape
        assert 19.4 < x < width - 20.4 and 19.4 < y < height - 20.4


def test_a_target_is_turned_so_that_it_is_nearly_as_small_as_can_be():
    tiles = Tiles(9, 1.0, margin=0)
    for tile in tiles.at(*everywhere(8)).unique().tolist():
        target = tiles.target(tile)
        own = tiles.owned(tile)
        # It touches the tile on every side, up to a corner that holds no middle of a cell,
        # and has its first axis to the west where the second one goes north, as images of
        # the sky have.
        assert all(part.any() for part in (own[:4], own[-4:], own[:, :4], own[:, -4:]))
        assert float(target.wcs.cd.det()) < 0
        # the first and the last cell of every row
        rows = torch.nonzero(own.any(1))[:, 0]
        first = own[rows].int().argmax(1)
        last = own.shape[1] - 1 - own[rows].flip(1).int().argmax(1)
        y, x = torch.cat([rows, rows]).double(), torch.cat([first, last]).double()
        angles = torch.arange(180, dtype=F64).deg2rad()[:, None]
        wide, high = (
            v.amax(1) - v.amin(1) + 1
            for v in (
                x * angles.cos() + y * angles.sin(),
                y * angles.cos() - x * angles.sin(),
            )
        )
        assert own.numel() < 1.03 * float((wide * high).min())


def test_every_cell_has_one_owner():
    tiles = Tiles(10, 0.5, margin=30)
    area = nside2pixarea(2**10, degrees=True) / (0.5 / 3600) ** 2
    for tile in tiles.at(*everywhere(4)).unique().tolist():
        target, own = tiles.target(tile), tiles.owned(tile)
        assert own.sum() == pytest.approx(area, rel=3e-3)
        # The cells of the margin belong to the neighbours, whose targets show them.
        y, x = (v.double() for v in torch.nonzero(~own, as_tuple=True))
        ra, dec = target.wcs.pixel_to_world(x, y)
        owner = tiles.at(ra, dec)
        near = neighbors(2**10, torch.tensor(tile), nest=True).tolist()
        some = (owner[:, None] == torch.tensor(near)).any(1)
        assert some.sum() > 0.5 * len(some)
        for other in set(owner[some].tolist()):
            mine = owner == other
            u, v = tiles.target(other).wcs.world_to_pixel(ra[mine], dec[mine])
            own_there = tiles.owned(other)
            u, v = u.round().long(), v.round().long()
            assert own_there[v, u].double().mean() > 0.9  # but for cells on its border


@pytest.mark.parametrize("names", [("RA---TAN", "DEC--TAN"), ("GLON-TAN", "GLAT-TAN")])
def test_seen_by_finds_the_tiles_that_show_a_part_of_an_image(names):
    r = torch.Generator().manual_seed(1)
    for k, (lon, lat) in enumerate(zip(*everywhere(12))):
        tiles = Tiles(9, 1.0, margin=(0, 25)[k % 2])
        # from a tenth of a tile to three tiles
        shape, pixel = (
            (300, 450),
            412 / 450 * 10 ** float(1.5 * torch.rand(1, generator=r) - 1),
        )
        bend = 2e-5 * (k % 3)
        card = header(float(lon), float(lat), pixel, shape, 0.7 * k, names, bend)
        seen = tiles.seen_by([Observation(data=torch.zeros(shape), header=card)])
        wcs = WCS(card)
        y, x = torch.meshgrid(
            *(torch.linspace(-0.5, n - 0.5, 200, dtype=F64) for n in shape),
            indexing="ij",
        )
        ra, dec = wcs.pixel_to_world(x.flatten(), y.flatten())
        if names[0].startswith("GLON"):
            ra, dec = wcs.convert_celestial(ra, dec, "ICRS")
        around = torch.tensor(sorted({*seen, *tiles.at(ra, dec).unique().tolist()}))
        around = {
            *around.tolist(),
            *neighbors(2**9, around, nest=True).flatten().tolist(),
        }
        for tile in around - {-1}:
            target = tiles.target(tile)
            u, v = target.wcs.world_to_pixel(ra, dec)
            height, width = target.shape
            beyond = torch.stack(
                [-0.5 - u, u - width + 0.5, -0.5 - v, v - height + 0.5]
            )
            nearest = float(beyond.amax(0).min())  # negative inside
            if nearest < 0:
                assert tile in seen
            elif nearest > 3 * max(pixel, 1):  # more than the steps between the samples
                assert tile not in seen


def test_seen_by_takes_several_images_and_exposures():
    tiles = Tiles(11, 0.2, margin=10)
    blur = Response(torch.ones(1, 1, 1))
    items = [
        Exposure(
            m := torch.ones(200, 200), m, header(ra, 5.0, 0.2, (200, 200)), blur, "r"
        )
        for ra in (10.0, 10.05, 10.0)
    ]
    parts = [set(tiles.seen_by([e])) for e in items]
    assert parts[0] == parts[2] != parts[1]
    assert tiles.seen_by(iter(items)) == sorted(parts[0] | parts[1])
    assert tiles.seen_by([]) == []


def test_a_sky_on_a_tile_measures_the_same_as_on_a_grid_with_north_up():
    """The axes of a tile's target run diagonally, but shifts and shapes stay east and north."""
    tiles = Tiles(14, 0.05, margin=30)
    tile = int(tiles.at(torch.tensor(150.0), torch.tensor(2.0)))
    turned = tiles.target(tile)
    ra, dec = turned.header["CRVAL1"], turned.header["CRVAL2"]
    upright = Target(header(ra, dec, 0.05, (320, 320)))
    sigma, size, r = 1.2, 150, torch.Generator().manual_seed(2)
    places = torch.tensor([[-3.0, 1.0], [2.0, 3.0], [1.0, -4.0]], dtype=F64)
    flux = torch.tensor([0.5, 1.0, 2.0], dtype=F64)
    lon = ra + places[:, 0] / 3600 / math.cos(math.radians(dec))
    lat = dec + places[:, 1] / 3600
    blur = Response(PSFModes.gaussian(sigma, oversample=4))
    edges = torch.arange(size + 1, dtype=F64) - 0.5
    exposures = []
    for k in range(4):
        wcs = WCS(header(ra + k * 2e-5, dec, 0.1, (size, size), 0.4 * k))
        data = torch.randn(size, size, generator=r, dtype=F64)
        for f, *at in zip(flux, *wcs.world_to_pixel(lon, lat)):  # over whole pixels
            across, down = (torch.special.ndtr((edges - p) / sigma).diff() for p in at)
            data += f / 0.1**2 * down[:, None] * across
        values = data.float(), torch.ones(size, size)
        exposures.append(Exposure(*values, wcs, blur, "r", passband=(0.62, 0.14)))
    step = 0.4 / 3600 / math.cos(math.radians(dec))

    def disc(east, north):
        return torch.sigmoid(20 * (0.3 - torch.hypot(east, north)))

    found = []
    for target in (turned, upright):
        sky = infer(gather(exposures, target), Learned())
        record = gather(exposures, target, sky=sky)
        fluxes = record.measure("r", lon, lat)
        moves = record.motion("r", lon, lat, sky)
        # a disc about each star, from a place 0.4 arcsec to its east, and one to its north
        east = sky.sum("r", lon + step, lat, lambda e, n: disc(e + 0.4, n), 0.8)
        north = sky.sum("r", lon, lat + 0.4 / 3600, lambda e, n: disc(e, n + 0.4), 0.8)
        found.append(
            [
                (fluxes.flux, fluxes.error),
                (moves.east_arcsec, moves.error[:, 0]),
                (moves.north_arcsec, moves.error[:, 1]),
                east,
                north,
            ]
        )
    # the disc holds 0.885 of the light of a star, and less if the axes are turned
    for k, share in ((0, 1.0), (3, 0.885), (4, 0.885)):
        light, error = found[0][k]
        assert ((light - share * flux).abs() < 3 * error).all()
    for (one, its), (two, error) in zip(*found):
        assert ((one - two).abs() < 0.6 * error).all()
        assert torch.allclose(its, error, rtol=0.2)


def test_wrong_numbers_are_refused():
    for wrong in ((-1, 0.1), (30, 0.1), (10, 0.0), (10, math.inf), (10, 0.1, -1)):
        with pytest.raises(ValueError):
            Tiles(*wrong)
    tiles = Tiles(1, 100.0)
    for tile in (-1, 48):
        with pytest.raises(ValueError):
            tiles.target(tile)
