"""Closest approach of moving sources and annual parallax, against independent references."""

from __future__ import annotations

import pytest
import torch

from torchsky.wcs import (
    apply_annual_parallax,
    closest_approach,
    propagate_proper_motion,
)

F64 = torch.float64


def _separation(lon1, lat1, lon2, lat2):
    """Great-circle separation in arcsec (Vincenty)."""
    a, b, c, d = (
        torch.deg2rad(torch.as_tensor(v, dtype=F64)) for v in (lon1, lat1, lon2, lat2)
    )
    dl = a - c
    y = torch.hypot(
        torch.cos(b) * torch.sin(dl),
        torch.cos(d) * torch.sin(b) - torch.sin(d) * torch.cos(b) * torch.cos(dl),
    )
    x = torch.sin(d) * torch.sin(b) + torch.cos(d) * torch.cos(b) * torch.cos(dl)
    return torch.rad2deg(torch.atan2(y, x)) * 3600.0


def test_closest_approach_matches_a_dense_time_scan() -> None:
    gen = torch.Generator().manual_seed(4)

    def uniform(low, high, n=400):
        return low + (high - low) * torch.rand(n, dtype=F64, generator=gen)

    lon, lat = uniform(0.0, 360.0), torch.rad2deg(torch.asin(uniform(-1.0, 1.0)))
    pm_lon, pm_lat = uniform(-1e4, 1e4), uniform(-1e4, 1e4)
    # Half the points lie near the path, half on the far side of the sky (p.q < 0).
    point_lon, point_lat = propagate_proper_motion(
        lon,
        lat,
        pm_lon,
        pm_lat,
        source_epoch_jyear=0.0,
        target_epoch_jyear=uniform(-60.0, 60.0),
    )
    point_lat = (point_lat + uniform(-1e-3, 1e-3)).clamp(-90.0, 90.0)
    far = torch.arange(400) % 2 == 1
    point_lon = torch.where(far, point_lon + 180.0, point_lon)
    point_lat = torch.where(far, -point_lat, point_lat)
    start = uniform(-60.0, 20.0)
    end = start + uniform(0.0, 60.0)
    got = closest_approach(
        lon,
        lat,
        pm_lon,
        pm_lat,
        point_lon,
        point_lat,
        source_epoch_jyear=0.0,
        start_epoch_jyear=start,
        end_epoch_jyear=end,
    )
    steps = torch.linspace(0.0, 1.0, 4001, dtype=F64)[:, None]
    epochs = start + steps * (end - start)
    path = propagate_proper_motion(
        lon, lat, pm_lon, pm_lat, source_epoch_jyear=0.0, target_epoch_jyear=epochs
    )
    scan = _separation(*path, point_lon, point_lat)
    # The scan is coarser: the exact extremes lie outside its values, by less than a step.
    step = torch.hypot(pm_lon, pm_lat) / 1e3 * (end - start) / 4000.0 + 1e-8
    low, high = scan.min(0).values, scan.max(0).values
    assert bool(
        (
            (got.separation_arcsec <= low + 1e-8)
            & (low - got.separation_arcsec <= step)
        ).all()
    )
    assert bool(
        (
            (got.max_separation_arcsec >= high - 1e-8)
            & (got.max_separation_arcsec - high <= step)
        ).all()
    )
    at_epoch = propagate_proper_motion(
        lon,
        lat,
        pm_lon,
        pm_lat,
        source_epoch_jyear=0.0,
        target_epoch_jyear=got.epoch_jyear,
    )
    torch.testing.assert_close(
        _separation(*at_epoch, point_lon, point_lat),
        got.separation_arcsec,
        atol=1e-7,
        rtol=1e-9,
    )
    assert bool(((got.epoch_jyear >= start) & (got.epoch_jyear <= end)).all())


def test_closest_approach_of_a_source_without_motion() -> None:
    got = closest_approach(
        10.0,
        20.0,
        0.0,
        0.0,
        10.0,
        torch.tensor([20.001, 20.0], dtype=F64),
        source_epoch_jyear=2016.0,
        start_epoch_jyear=2020.0,
        end_epoch_jyear=2030.0,
    )
    torch.testing.assert_close(
        got.separation_arcsec, torch.tensor([3.6, 0.0], dtype=F64)
    )
    torch.testing.assert_close(got.max_separation_arcsec, got.separation_arcsec)
    assert got.epoch_jyear.tolist() == [2020.0, 2020.0]
    with pytest.raises(ValueError, match="must not be before"):
        closest_approach(
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            source_epoch_jyear=2016.0,
            start_epoch_jyear=2030.0,
            end_epoch_jyear=2020.0,
        )


def test_closest_approach_is_differentiable() -> None:
    inputs = [
        torch.tensor([value], dtype=F64, requires_grad=True)
        for value in (10.0, 20.0, 900.0, -400.0, 10.002, 20.0005)
    ]

    def separations(*values):
        return closest_approach(
            *values,
            source_epoch_jyear=2016.0,
            start_epoch_jyear=2016.0,
            end_epoch_jyear=2050.0,
        )[:2]

    assert torch.autograd.gradcheck(separations, inputs, eps=1e-7, atol=1e-3)


def test_annual_parallax_matches_erfa() -> None:
    erfa = pytest.importorskip("erfa")
    gen = torch.Generator().manual_seed(9)
    lon = 360.0 * torch.rand(300, dtype=F64, generator=gen)
    lat = torch.rad2deg(
        torch.asin(2.0 * torch.rand(300, dtype=F64, generator=gen) - 1.0)
    )
    parallax = 800.0 * torch.rand(300, dtype=F64, generator=gen)
    epoch = 1950.0 + 100.0 * torch.rand(300, dtype=F64, generator=gen)
    got = apply_annual_parallax(lon, lat, parallax, epoch_jyear=epoch)
    earth = erfa.epv00(2451545.0, (epoch.numpy() - 2000.0) * 365.25)[1]["p"]
    seen = erfa.pmpx(
        torch.deg2rad(lon).numpy(),
        torch.deg2rad(lat).numpy(),
        0.0,
        0.0,
        parallax.numpy() / 1000.0,
        0.0,
        0.0,
        earth,
    )
    ra, dec = erfa.c2s(seen)
    apart = _separation(
        *got, torch.rad2deg(torch.as_tensor(ra)), torch.rad2deg(torch.as_tensor(dec))
    )
    assert float(apart.max()) < 1e-8
    # At most the parallax times the Earth's distance from the barycentre, up to 1.03 au.
    limit = 1e-3 * parallax * torch.linalg.norm(torch.as_tensor(earth), dim=-1)
    moved = _separation(*got, lon, lat)
    assert float(moved.max()) > 0.5 and bool((moved <= limit * (1.0 + 1e-5)).all())


def test_annual_parallax_edge_values() -> None:
    lon = torch.tensor([0.0, 359.99999, 45.0], dtype=F64)
    lat = torch.tensor([90.0, -30.0, 10.0], dtype=F64)
    same = apply_annual_parallax(lon, lat, 0.0, epoch_jyear=2016.0)
    torch.testing.assert_close(same[1], lat)
    torch.testing.assert_close(same[0][1:], lon[1:])
    ra, dec = apply_annual_parallax(lon, lat, torch.nan, epoch_jyear=2016.0)
    assert bool(torch.isnan(ra).all() & torch.isnan(dec).all())
    parallax = torch.tensor([10.0, 700.0, 300.0], dtype=F64, requires_grad=True)
    ra, dec = apply_annual_parallax(lon, lat, parallax, epoch_jyear=2000.25)
    assert bool(((ra >= 0.0) & (ra < 360.0)).all())
    (ra.sum() + dec.sum()).backward()
    assert bool(torch.isfinite(parallax.grad).all())
