"""A planet beside a star whose blur changes from frame to frame."""

import math

import torch

from torchsky.experimental.sequence import fit_sequence


def test_a_planet_keeps_its_light():
    """The changes of the star take none of it, although they are learned with it there."""
    r = torch.Generator().manual_seed(2)
    count, side = 30, 41
    o = torch.arange(side, dtype=torch.float64) - side // 2
    turn = torch.linspace(0, 1.5, count, dtype=torch.float64)
    x, y = 12 * turn.cos(), 12 * turn.sin()

    def spot(x, y, width):
        far = (o - x[:, None, None]) ** 2 + (o[:, None] - y[:, None, None]) ** 2
        return torch.exp(-far / (2 * width**2)) / (2 * math.pi * width**2)

    speckles = spot(*(24 * torch.rand(2, 60, generator=r, dtype=torch.float64) - 12), 2)
    images = torch.einsum(
        "ms,syx->myx", torch.randn(3, 60, generator=r, dtype=torch.float64), speckles
    )
    mixtures = torch.randn(count, 3, generator=r, dtype=torch.float64) + 2
    star = 500 * torch.einsum("km,myx->kyx", mixtures, images)
    planet = spot(x, y, 2.0)
    noise = torch.randn(star.shape, generator=r, dtype=torch.float64)
    frames = star + 40 * planet + noise

    fit = fit_sequence(frames, planet[None], 3)
    assert 0.1 < float(fit.error[0]) < 2
    assert abs(float(fit.flux[0]) - 40) < 4 * float(fit.error[0])

    # components learned with the planet there take a good part of it
    flat = frames.flatten(1)
    v = torch.linalg.svd(flat, full_matrices=False).Vh[:3]
    left = flat - flat @ v.T @ v
    lost = 1 - float((left * planet.flatten(1)).sum() / planet.square().sum()) / 40
    assert lost > 5 * float(fit.error[0]) / 40
