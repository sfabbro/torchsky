import math
from typing import cast

import numpy as np
import pytest
import torch

from torchsky.sphere import MOC
from torchsky.sphere import healpix as hp
from torchsky.sphere.geom import (
    PixelizedRegion,
    SphericalBooleanRegion,
    SphericalBox,
    SphericalCap,
    SphericalEllipse,
    SphericalPolygon,
    query_ellipse,
)


def _poly1() -> SphericalPolygon:
    return SphericalPolygon(
        torch.tensor([-5.0, 5.0, 5.0, -5.0], dtype=torch.float64),
        torch.tensor([-5.0, -5.0, 5.0, 5.0], dtype=torch.float64),
    )


def _poly2() -> SphericalPolygon:
    return SphericalPolygon(
        torch.tensor([0.0, 10.0, 10.0, 0.0], dtype=torch.float64),
        torch.tensor([-5.0, -5.0, 5.0, 5.0], dtype=torch.float64),
    )


def test_boolean_region_contains_contracts() -> None:
    p1 = _poly1()
    p2 = _poly2()

    union = p1.union(p2)
    inter = p1.intersection(p2)
    diff = p1.difference(p2)

    assert bool(union.contains(-2.0, 0.0))
    assert bool(union.contains(8.0, 0.0))

    assert bool(inter.contains(2.0, 0.0))
    assert not bool(inter.contains(-2.0, 0.0))

    assert bool(diff.contains(-2.0, 0.0))
    assert not bool(diff.contains(2.0, 0.0))


def test_boolean_region_pixelize_matches_manual_set_algebra() -> None:
    p1 = _poly1()
    p2 = _poly2()
    nside = 128

    got_union = p1.union(p2).pixelize(nside=nside, nest=False)
    got_inter = p1.intersection(p2).pixelize(nside=nside, nest=False)
    got_diff = p1.difference(p2).pixelize(nside=nside, nest=False)

    r1 = p1.pixelize(nside=nside, nest=False)
    r2 = p2.pixelize(nside=nside, nest=False)
    exp_union = r1.union(r2)
    exp_inter = r1.intersection(r2)
    exp_diff = r1.difference(r2)

    torch.testing.assert_close(got_union.pixels, exp_union.pixels)
    torch.testing.assert_close(got_inter.pixels, exp_inter.pixels)
    torch.testing.assert_close(got_diff.pixels, exp_diff.pixels)


def test_region_area_estimate_tracks_analytic_polygon_area() -> None:
    poly = SphericalPolygon(
        torch.tensor([10.0, 40.0, 40.0, 10.0], dtype=torch.float64),
        torch.tensor([-20.0, -20.0, 0.0, 0.0], dtype=torch.float64),
    )
    est = poly.area_estimate(nsides=(256, 512, 1024), nest=False)
    analytic = float(poly.area(degrees=False))
    rel_err = abs(est.area_sr - analytic) / analytic

    assert est.nside == 1024
    assert est.convergence_rel is not None
    assert est.convergence_rel < 0.25
    assert rel_err < 0.12


def test_boolean_region_area_estimate_metadata() -> None:
    region = _poly1().union(_poly2())
    est = region.area_estimate(nsides=(128, 256, 512), nest=False)

    assert est.nside == 512
    assert est.pixels > 0
    assert set(est.area_by_nside_sr.keys()) == {"128", "256", "512"}
    assert set(est.pixels_by_nside.keys()) == {"128", "256", "512"}


def test_region_invalid_nside_ladder_raises() -> None:
    poly = _poly1()
    with pytest.raises(ValueError):
        _ = poly.area_estimate(nsides=(128, 96), nest=False)


def test_cap_polygon_boolean_region() -> None:
    cap = SphericalCap(0.0, 0.0, 8.0)
    poly = SphericalPolygon(
        torch.tensor([-10.0, 10.0, 10.0, -10.0], dtype=torch.float64),
        torch.tensor([-4.0, -4.0, 4.0, 4.0], dtype=torch.float64),
    )
    region = cap.intersection(poly)

    assert isinstance(region, SphericalBooleanRegion)
    assert bool(region.contains(0.0, 0.0))
    assert not bool(region.contains(0.0, 7.5))

    pix = region.query_pixels(128, nest=False)
    assert pix.ndim == 1
    assert pix.dtype == torch.int64
    assert pix.numel() > 0


def test_chained_boolean_regions() -> None:
    p1 = _poly1()
    p2 = _poly2()
    cap = SphericalCap(2.0, 0.0, 6.0)
    region = p1.union(p2).intersection(cap)
    assert isinstance(region, SphericalBooleanRegion)

    vals = np.array(
        [
            bool(region.contains(-2.0, 0.0)),
            bool(region.contains(2.0, 0.0)),
            bool(region.contains(9.0, 0.0)),
        ]
    )
    assert vals.tolist() == [True, True, False]


@pytest.mark.parametrize("nside", [0, 3, -2])
def test_pixelized_region_rejects_invalid_nside(nside: int) -> None:
    with pytest.raises(ValueError):
        PixelizedRegion(
            nside=nside, nest=False, pixels=torch.tensor([], dtype=torch.int64)
        )


def test_pixelized_region_validates_order_and_pixel_domain() -> None:
    with pytest.raises(TypeError, match="nest"):
        PixelizedRegion(nside=2, nest=cast(bool, 0), pixels=torch.tensor([0]))
    with pytest.raises(TypeError, match="integer"):
        PixelizedRegion(nside=2, nest=False, pixels=torch.tensor([0.0]))
    with pytest.raises(ValueError, match="out of range"):
        PixelizedRegion(nside=2, nest=False, pixels=torch.tensor([-1]))
    with pytest.raises(ValueError, match="out of range"):
        PixelizedRegion(nside=2, nest=False, pixels=torch.tensor([48]))


@pytest.mark.parametrize(
    ("lat_min", "lat_max"),
    [(-91.0, 0.0), (0.0, 91.0), (float("nan"), 0.0)],
)
def test_spherical_box_rejects_invalid_latitude_domain(
    lat_min: float, lat_max: float
) -> None:
    with pytest.raises(ValueError):
        SphericalBox(0.0, 1.0, lat_min, lat_max)


@pytest.mark.parametrize(
    ("major", "minor"),
    [(0.0, 0.0), (2.0, 3.0), (90.0, 1.0), (float("inf"), 1.0)],
)
def test_spherical_ellipse_rejects_invalid_focal_axis_domain(
    major: float, minor: float
) -> None:
    with pytest.raises(ValueError):
        SphericalEllipse(0.0, 0.0, major, minor)
    with pytest.raises(ValueError):
        query_ellipse(8, 0.0, 0.0, major, minor)


def test_spherical_ellipse_contains_center_not_antipode() -> None:
    ellipse = SphericalEllipse(23.0, -11.0, 89.0, 20.0, pa_deg=37.0)
    assert bool(ellipse.contains(23.0, -11.0))
    assert not bool(ellipse.contains(203.0, 11.0))


@pytest.mark.parametrize(
    "region",
    [
        SphericalCap(20.0, 88.0, 7.0),
        SphericalBox(352.0, 9.0, -4.0, 6.0),
        SphericalEllipse(359.0, 40.0, 9.0, 3.0, pa_deg=30.0),
        SphericalPolygon(
            torch.tensor([355.0, 12.0, 4.0, 9.0], dtype=torch.float64),
            torch.tensor([-3.0, 1.0, 4.0, 15.0], dtype=torch.float64),
        ),
    ],
)
def test_region_pixels_are_those_whose_centre_lies_inside(region) -> None:
    nside = 64
    lon, lat = hp.pix2ang(nside, torch.arange(hp.nside2npix(nside)), lonlat=True)
    expected = torch.nonzero(region.contains(lon, lat))[:, 0]
    pixels = region.query_pixels(nside)
    torch.testing.assert_close(pixels.sort().values, expected)
    moc = MOC.from_region(region, max_order=6)
    assert moc.area == pytest.approx(expected.numel() * hp.nside2pixarea(nside))


def test_box_area_and_inclusive_polygon_moc() -> None:
    box = SphericalBox(350.0, 10.0, -5.0, 5.0)
    exact = math.radians(20.0) * 2.0 * math.sin(math.radians(5.0))
    assert box.area() == pytest.approx(exact)
    assert box.area(degrees=True) == pytest.approx(exact * math.degrees(1.0) ** 2)
    assert SphericalBox(0.0, 360.0, -90.0, 90.0).area() == pytest.approx(4 * math.pi)

    lon = torch.tensor([5.0, 30.0, 28.0, 15.0, 8.0], dtype=torch.float64)
    lat = torch.tensor([0.0, 2.0, 20.0, 10.0, 22.0], dtype=torch.float64)
    generator = torch.Generator().manual_seed(3)
    points = torch.rand(2, 50_000, generator=generator, dtype=torch.float64)
    p_lon, p_lat = 40.0 * points[0], 30.0 * points[1] - 5.0
    inside = SphericalPolygon(lon, lat).contains(p_lon, p_lat)
    covering = MOC.from_polygon(lon, lat, max_order=5, inclusive=True)
    assert bool(covering.contains(p_lon, p_lat)[inside].all())
    assert not bool(
        MOC.from_polygon(lon, lat, max_order=5).contains(p_lon, p_lat)[inside].all()
    )
