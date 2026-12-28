"""What a flat tells about the pixels of a detector: which are bad, and how noisy each one is."""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from ...device import _to
from ._background import (
    CELL,
    Amplifiers,
    Background,
    cells_of,
    clipped,
    filled,
    spread,
)
from ._sky import TILE, medians_of_tiles

# A pixel is bad if it records less than the first or more than the second share of what the
# pixels round it do, or less than the third share of what the middle one of its amplifier
# does. In so deep a shadow there is as much stray light as light from the sky.
_LEAST, _MOST, _DARK = 0.5, 2.0, 0.05


def response_of(
    flat: Tensor, amplifiers: Amplifiers, device: torch.device
) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    """How much of the light each pixel records, compared with the median of its amplifier.

    The two sides of a detector may differ by the gain of their amplifiers, which a flat holds
    as well. That is no difference in light.

    Args:
        flat: ``(H, W)`` what the image was divided by, on any scale.
        amplifiers: columns of each amplifier.
        device: that of the image.

    Returns:
        ``(H, W)`` in single precision, zero for the pixels that are bad in the flat. And what
        the pixels round each one have, with the share of it by which that changes from one
        pixel to the next, for :func:`noise_of_pixels`.
    """
    response = _to(flat, device, torch.float32).clone()
    response[~((response > 0) & (response < torch.inf))] = 0.0
    for first, last in amplifiers:
        some = response[::4, first:last:4]
        if (some > 0).any():
            response[:, first:last] /= some[some > 0].median()
    response[response < _DARK] = 0.0
    around, steps = _smooth(response, amplifiers)
    response[(response < _LEAST * around) | (response > _MOST * around)] = 0.0
    return response, (around, steps)


def noise_of_pixels(
    background: Background,
    response: Tensor,
    gain: float,
    edges: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """The noise of the sky in every pixel, for its own share of the light.

    :meth:`Background.noise` holds for a pixel that records as much as those round it do. One
    that records less has more noise after the division by the flat: that of the photons goes
    with the root of the light, and that of the readout with the light itself.

    Args:
        background: level and noise of the sky, as :func:`with_response` leaves them.
        response: ``(H, W)`` as :func:`response_of` makes it.
        gain: electrons per unit of the data.
        edges: what :func:`response_of` says of the pixels round each one, to add what the sky
            would change by if the camera had bent by a pixel since the flat was taken. That is
            much where a shadow begins.

    Returns:
        ``(H, W)`` standard deviation in the unit of the data, infinite for bad pixels.
    """
    noise, level = background.noise(), background.level().clamp_min(0)
    around, steps = edges or _smooth(response, background.amplifiers)
    share = (level / (gain * around * noise**2)).clamp_max(1)
    times = around / response
    times = times * (share + (1 - share) * times)
    if edges is not None:
        times = times + (level * steps / noise) ** 2
    return torch.where(response > 0, noise * times.sqrt(), torch.inf)


def with_response(
    background: Background, data: Tensor, good: Tensor, response: Tensor, gain: float
) -> Background:
    """The same sky, with a noise that rises where the detector records less of the light.

    Within the cells of the sky a shadow may take most of the light. So the noise is compared
    with what the flat leads one to expect in each pixel, and only the ratio of the two is
    measured on cells.

    Args:
        background: level and noise of the sky without a flat.
        data: ``(H, W)`` values, divided by the flat.
        good: ``(H, W)`` Boolean, ``True`` for the values that show the sky.
        response: ``(H, W)`` as :func:`response_of` makes it.
        gain: electrons per unit of the data.
    """
    level = background.level()
    noises = []
    for number, (first, last) in enumerate(background.amplifiers):
        cells, own = background.levels[number], _tiles(response[:, first:last])
        size = [CELL // TILE * n for n in cells.shape]
        photons = cells.clamp_min(0) / gain
        # What is not from photons is from the readout, and the same in all pixels. Cells
        # that see but one amount of light tell it.
        shares = F.pad(
            own[None, None],
            (0, size[1] - own.shape[1], 0, size[0] - own.shape[0]),
            mode="replicate",
        )
        most = F.max_pool2d(shares, CELL // TILE)[0, 0]
        least = -F.max_pool2d(-shares, CELL // TILE)[0, 0]
        even = most < 1.1 * least
        even = even if even.any() else torch.ones_like(even)
        readout = (background.noises[number] * most) ** 2 - photons * most
        readout = readout[even].median().clamp_min(0)
        some, use = data[:, first:last], good[:, first:last]
        record = response[:, first:last].clamp_min(_DARK)
        here = level[:, first:last]
        expected = here.clamp_min(0) / gain / record + readout / record**2
        ranked = cells_of((some - here) / expected.sqrt(), use).sort(-1).values
        found = clipped(ranked.flatten(0, 1).cpu(), 0.05)[1].view(cells.shape)
        ratio = filled(found, 1.0).to(data.device)
        grids = torch.stack((ratio, photons))[None]
        ratio, photons = F.interpolate(grids, size=size, mode="bilinear")[0]
        shares = shares[0, 0]
        noises.append(ratio * (photons / shares + readout / shares**2).sqrt())
    changed = replace(background, noises=tuple(noises), grain=TILE)
    if background.uneven is not None:
        places, level, _ = background.uneven
        noise = replace(changed, uneven=None).noise().view(-1)[places]
        changed = replace(changed, uneven=(places, level, noise))
    return changed


def _tiles(response: Tensor) -> Tensor:
    """The typical response in every tile of an amplifier."""
    grid = spread(medians_of_tiles(response, response > 0))
    return torch.nan_to_num(grid, nan=1.0).to(response.device)


def _smooth(response: Tensor, amplifiers: Amplifiers) -> tuple[Tensor, Tensor]:
    """What the tiles have, at every pixel, on straight lines between their middles, and the
    share of it by which it changes from one pixel to the next."""
    parts = []
    for first, last in amplifiers:
        grid = _tiles(response[:, first:last])
        wide = F.pad(grid[None, None], (1,) * 4, mode="replicate")[0, 0]
        beside = (wide[2:, 1:-1], wide[:-2, 1:-1], wide[1:-1, 2:], wide[1:-1, :-2])
        steps = (torch.stack(beside) - grid).abs().amax(0) / (TILE * grid)
        size = [TILE * n for n in grid.shape]
        both = torch.stack((grid, steps))[None]
        full = F.interpolate(both, size=size, mode="bilinear")
        parts.append(full[0, :, : response.shape[0], : last - first])
    around, steps = torch.cat(parts, 2)
    return around, steps
