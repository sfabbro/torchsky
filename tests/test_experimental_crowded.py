"""torchsky.experimental.crowded: the blur and the stars of a field where stars overlap."""

import math

import torch

from torchsky.experimental.crowded import measure_crowded
from torchsky.experimental.psf import StarField, measure_psf

F64 = torch.float64
SIDE, RADIUS, WIDTH, LEVEL = 140, 7, 1.4, 100.0


def lines(p: torch.Tensor, count: int) -> torch.Tensor:
    """Light of a Gaussian of unit flux in the pixels along one axis, in closed form."""
    edge = torch.arange(count + 1, dtype=F64) - 0.5 - p[:, None]
    return torch.erf(edge / (WIDTH * math.sqrt(2))).diff() / 2


def test_faint_neighbours_are_found_and_leave_the_blur_alone():
    r = torch.Generator().manual_seed(4)
    x, y = torch.rand(2, 800, generator=r, dtype=F64) * (SIDE - 1)
    flux = torch.cat(  # 40 bright stars, and 19 times as many that no list has
        [
            10 ** (4.0 + 1.0 * torch.rand(40, generator=r, dtype=F64)),
            10 ** (2.3 + 1.7 * torch.rand(760, generator=r, dtype=F64)),
        ]
    )
    light = torch.einsum("s,sy,sx->yx", flux, lines(y, SIDE), lines(x, SIDE))
    slope = torch.linspace(-20, 20, SIDE, dtype=F64)  # of a background that remains
    data = torch.poisson(light + LEVEL + slope, generator=r) - LEVEL
    field = StarField(data, torch.full_like(data, LEVEL), x[:40], y[:40], photon=1.0)

    middle = torch.full((1,), float(RADIUS), dtype=F64)
    one = lines(middle, 2 * RADIUS + 1)[0]
    true = one[:, None] * one / one.sum() ** 2

    def error(psf):
        table, fine = psf.at(SIDE / 2, SIDE / 2), psf.oversample
        cells = len(table) // 2 + fine * torch.arange(-RADIUS, RADIUS + 1)
        return float((table[cells][:, cells] * fine**2 - true).norm() / true.norm())

    psf, (stars,) = measure_crowded(
        field, RADIUS, rounds=2, background_order=1, order=0
    )
    before = error(measure_psf(field, RADIUS, order=0))
    assert error(psf) < before / 2 < 0.05
    # the bright stars are those of the list, with their light
    known = stars.listed >= 0
    ratio = stars.flux[known] / flux[:40][stars.listed[known]]
    assert int(known.sum()) >= 38
    assert abs(float(ratio.median()) - 1) < 0.03
    # most of the others that stand out were found
    apart = torch.cdist(torch.stack([x, y], 1), torch.stack([stars.x, stars.y], 1))
    clear = flux[40:] > 2000
    assert float((apart[40:][clear].amin(1) < 0.7).double().mean()) > 0.8
    assert float((stars.background - slope).abs().max()) < 5
