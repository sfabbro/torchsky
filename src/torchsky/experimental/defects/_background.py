"""Level and noise of the sky of a detector on a coarse grid, to find defects against."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

#: First and last-plus-one column of every amplifier, from left to right without a gap.
Amplifiers = tuple[tuple[int, int], ...]

# Side of a cell, and the step between the samples that are read, in pixels.
_CELL, _STRIDE = 128, 4
# Rounds of clipping in a cell. The noise is measured below the median, where sources add
# nothing, so the clip is tighter above it than below.
_ROUNDS, _ABOVE, _BELOW = 4, 2.5, 4.0
# Share of a Gaussian that lies more than one standard deviation below its mean.
_ONE_BELOW = 0.1587
# A cell with a smaller share of usable samples takes its values from its neighbours.
_ENOUGH = 0.2


@dataclass(frozen=True, eq=False)
class Background:
    """Level and noise of the sky of one detector, as two small grids per amplifier.

    Each amplifier has a level of its own, so no cell crosses from one to the next.

    Args:
        shape: rows and columns of the detector.
        amplifiers: first and last-plus-one column of each amplifier.
        levels: one ``(GY, GX)`` grid per amplifier, in the unit of the data.
        noises: the same for the standard deviation of the noise.
        cell: side of a cell in pixels.
    """

    shape: tuple[int, int]
    amplifiers: Amplifiers
    levels: tuple[Tensor, ...]
    noises: tuple[Tensor, ...]
    cell: int = _CELL

    def level(self) -> Tensor:
        """The level at every pixel, ``(H, W)``."""
        return self._map(self.levels, smooth=True)

    def noise(self) -> Tensor:
        """The standard deviation of the noise at every pixel, ``(H, W)``."""
        return self._map(self.noises, smooth=False)

    def typical_noise(self) -> float:
        """Median noise of the cells, averaged over the amplifiers."""
        return sum(float(grid.median()) for grid in self.noises) / len(self.noises)

    def _map(self, grids: tuple[Tensor, ...], smooth: bool) -> Tensor:
        parts = []
        for (first, last), grid in zip(self.amplifiers, grids, strict=True):
            size = (grid.shape[0] * self.cell, grid.shape[1] * self.cell)
            if smooth:
                full = F.interpolate(
                    grid[None, None], size=size, mode="bilinear", align_corners=False
                )
            else:
                full = F.interpolate(grid[None, None], size=size, mode="nearest")
            parts.append(full[0, 0, : self.shape[0], : last - first])
        return torch.cat(parts, 1) if len(parts) > 1 else parts[0].contiguous()


def check_image(image: Tensor, mask: Tensor | None) -> None:
    """Raise an error for an image without a sky to measure, or for a mask of another one."""
    if image.ndim != 2 or min(image.shape) < _CELL:
        raise ValueError(f"image must be (H, W) with at least {_CELL} of each")
    if mask is not None:
        if mask.shape != image.shape:
            raise ValueError("mask must have the shape of image")
        if mask.dtype != torch.bool:
            raise TypeError("mask must be Boolean, True for the values to use")


def measure_background(
    data: Tensor, good: Tensor, amplifiers: Amplifiers
) -> Background:
    """The clipped median of every cell, and its noise from the values below the median.

    Args:
        data: ``(H, W)`` values.
        good: ``(H, W)`` Boolean, ``True`` for the values to use.
        amplifiers: columns of each amplifier.

    Returns:
        The grids of both.
    """
    grids = [_measure(data[:, a:b], good[:, a:b]) for a, b in amplifiers]
    shape = (data.shape[0], data.shape[1])
    levels, noises = zip(*grids, strict=True)
    return Background(shape, amplifiers, levels, noises)


def _measure(data: Tensor, good: Tensor) -> tuple[Tensor, Tensor]:
    """Level and noise of the cells of one amplifier. One sort per cell serves all rounds."""
    side = _CELL // _STRIDE
    sample = slice(_STRIDE // 2, None, _STRIDE)
    values = torch.where(good[sample, sample], data[sample, sample], torch.inf)
    # The last cells may hold no sample at all, yet they must cover the last pixels.
    gy, gx = (math.ceil(size / _CELL) for size in data.shape)
    room = (0, gx * side - values.shape[1], 0, gy * side - values.shape[0])
    values = F.pad(values, room, value=torch.inf)
    cells = values.view(gy, side, gx, side).permute(0, 2, 1, 3)
    ranked = cells.reshape(gy * gx, side * side).sort(1).values
    high = torch.isfinite(ranked).sum(1)
    low = torch.zeros_like(high)
    enough = high > int(side * side * _ENOUGH)

    def quantile(share: float) -> Tensor:
        place = low + (high - low - 1).clamp_min(0) * share
        return ranked.gather(1, place.long()[:, None])[:, 0]

    def rank(value: Tensor) -> Tensor:
        return torch.searchsorted(ranked, value[:, None])[:, 0]

    for _ in range(_ROUNDS):
        middle = quantile(0.5)
        spread = middle - quantile(_ONE_BELOW)
        high = torch.minimum(high, rank(middle + _ABOVE * spread)).clamp_min(1)
        low = torch.minimum(rank(middle - _BELOW * spread), high - 1)
    middle = quantile(0.5)
    spread = middle - quantile(_ONE_BELOW)
    known = enough & (spread > 0)
    level = torch.where(known, middle, torch.nan).view(gy, gx)
    noise = torch.where(known, spread, torch.nan).view(gy, gx)
    return _filled(level, 0.0), _filled(noise, 1.0)


def _filled(grid: Tensor, nothing: float) -> Tensor:
    """The grid without gaps, and without cells that stand out from all their neighbours.

    A cell with no value takes the mean of those around it; ``nothing`` is for a grid that
    has none at all."""
    for _ in range(max(grid.shape)):
        if not torch.isnan(grid).any():
            break
        padded = F.pad(grid[None, None], (1,) * 4, value=torch.nan)
        grid = torch.where(torch.isnan(grid), _nine(padded).nanmean(-1), grid)
    grid = torch.nan_to_num(grid, nan=nothing)
    return _nine(F.pad(grid[None, None], (1,) * 4, mode="replicate")).median(-1).values


def _nine(padded: Tensor) -> Tensor:
    """Every cell of a grid with a margin of one, and its eight neighbours, ``(GY, GX, 9)``."""
    return padded.unfold(2, 3, 1).unfold(3, 3, 1).flatten(-2)[0, 0]
