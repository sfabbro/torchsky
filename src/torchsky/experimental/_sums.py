"""Errors that the cells of a sky share with their neighbours.

A prior makes the errors of neighbouring cells alike, so the error of a sum over cells
does not follow from those of the cells. Here the error of a sky is a sum of independent
parts. Part ``l`` is white noise after two moving means over ``2**l`` cells along both
axes: about that far apart, two cells still share it. Its variance changes from place to
place as slowly as that.

:func:`parts` finds these variances from those of the mean light of all squares of 2, 4,
8 ... cells. Those of any other sum follow (:func:`variance_of`), as do examples of the
error (:func:`noise`).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

from ..device import _to

# Turns of the solve for the parts, and the power of each step: with one, twice as many
# turns would give the same.
TURNS, POWER = 50, 1.9


@lru_cache(maxsize=16)
def _alike(level: int) -> Tensor:
    """How much of a part two cells share that are 0, 1, 2 ... cells apart along one axis."""
    box = torch.ones(2**level, dtype=torch.float64)
    line = box[None, None]
    for _ in range(3):  # two moving means, and the same again for the other cell
        line = F.conv1d(line, box[None, None], padding=len(box) - 1)
    line = line[0, 0, line.shape[-1] // 2 :]
    return line / line[0]


def _common(level: int, count: int) -> Tensor:
    """The same for all pairs of ``count`` cells in a line, as a matrix."""
    alike = F.pad(_alike(level), (0, count))
    line = torch.arange(count)
    return alike[(line - line[:, None]).abs()]


@lru_cache(maxsize=16)
def _mixing(levels: int) -> Tensor:
    """The variance of the mean over a square of ``2**m`` cells, for every part ``l`` with the
    variance one: ``(levels, levels)``."""
    rows = [
        [float(_common(part, 2**square).mean()) ** 2 for part in range(levels)]
        for square in range(levels)
    ]
    return torch.tensor(rows, dtype=torch.float64)


def halve(maps: Tensor) -> Tensor:
    """Means over squares of two by two cells, at an odd edge over the cells that are there."""
    return F.avg_pool2d(maps, 2, ceil_mode=True, count_include_pad=False)


def _double(maps: Tensor, shape: torch.Size) -> Tensor:
    """The same value for the four cells of every square."""
    maps = maps.repeat_interleave(2, -2).repeat_interleave(2, -1)
    return maps[..., : shape[-2], : shape[-1]]


def coarseness(level: int) -> int:
    """The cells of the map of a part have a side of two to this power."""
    return max(1, level - 1)


def _mix(maps: Sequence[Tensor], have: list[int], want: list[int], by: Tensor) -> list:
    """For every wanted grid the sum of all maps, each times its number in a row of ``by``."""
    pooled = []
    for x, grid in zip(maps, have, strict=True):
        rows = {grid: x}
        for k in range(grid, max(want)):
            rows[k + 1] = halve(rows[k])
        pooled.append(rows)
    shapes = {k: x.shape for rows in pooled for k, x in rows.items()}
    out = []
    for row, grid in zip(by.tolist(), want, strict=True):
        total: Tensor | None = None
        at = grid
        for n in sorted(range(len(maps)), key=lambda n: -have[n]):  # the coarsest first
            own = max(have[n], grid)
            x = row[n] * pooled[n][own]
            if total is not None:
                for k in range(at - 1, own - 1, -1):
                    total = _double(total, shapes[k])
                x = total + x
            total, at = x, own
        assert total is not None
        for k in range(at - 1, grid - 1, -1):
            total = _double(total, shapes[k])
        out.append(total)
    return out


def parts(cells: Tensor, squares: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """The variances of the parts, each on squares of ``2**max(1, l - 1)`` cells.

    Every turn multiplies each part by a mean of what is asked for over what the parts
    give, so nothing gets negative. The squares count alike, however large their error is:
    a bright star does not hide the sky beside it.

    Args:
        cells: ``(B, H, W)`` variance of every cell.
        squares: ``(B, h, w)`` variance of the mean light of all squares of 2, 4, 8 ...
            cells, from the first cell on. The last ones may reach over the edge.
    """
    asked = [halve(cells), *squares]
    levels = len(asked)
    have = [coarseness(part) for part in range(levels)]
    want = [max(1, square) for square in range(levels)]
    by = _mixing(levels)
    inverse = [1 / v for v in asked]
    even = torch.eye(levels, dtype=torch.float64)[:1].expand(levels, -1)
    found = [1 / v / levels for v in _mix(inverse, want, have, even)]
    weight = _mix(inverse, want, have, by.T)
    for _ in range(TURNS):
        given = _mix(found, have, want, by)
        more = _mix([1 / v for v in given], want, have, by.T)
        found = [
            v * (m / w) ** POWER for v, m, w in zip(found, more, weight, strict=True)
        ]
    return tuple(found)


def _read(part: Tensor, grid: int, rows: Tensor, columns: Tensor) -> Tensor:
    """The map ``(h, w)`` of a part in the cells of ``N`` rectangles, linear between the
    middles of its squares."""
    ends = []
    for line, count in ((rows, part.shape[0]), (columns, part.shape[1])):
        at = ((line + 0.5) / 2**grid - 0.5).clamp(0, count - 1)
        low = at.floor().long()
        own = torch.arange(int((low - low[:, :1]).max()) + 2, device=low.device)
        own = (low[:, :1] + own).clamp(max=count - 1)
        ends.append((own, low - low[:, :1], (at - low).to(part)))
    (down, row, below), (across, column, right) = ends
    maps = part[down[..., None], across[:, None]]  # the squares that each one needs
    row = row[..., None].expand(-1, -1, maps.shape[2])
    maps = torch.lerp(maps.gather(1, row), maps.gather(1, row + 1), below[..., None])
    column = column[:, None].expand(-1, maps.shape[1], -1)
    return torch.lerp(
        maps.gather(2, column), maps.gather(2, column + 1), right[:, None]
    )


def amplitudes(
    cells: Tensor, found: Sequence[Tensor], rows: Tensor, columns: Tensor
) -> Tensor:
    """The size ``(L, N, h, w)`` of every part of one band in the cells of ``N`` rectangles,
    with the ``rows (N, h)`` and the ``columns (N, w)``, one after the other. Together the
    parts have the variance of the cells, ``(H, W)``."""
    maps = [_read(p, coarseness(k), rows, columns) for k, p in enumerate(found)]
    variance = torch.stack(maps)
    whole = cells[rows[..., None], columns[:, None]]
    return (variance * (whole / variance.sum(0))).sqrt()


def variance_of(weights: Tensor, size: Tensor) -> Tensor:
    """The variance of sums over cells with the ``weights (..., H, W)``, where the parts have
    the ``size (L, ..., H, W)``."""
    total = weights.new_zeros(weights.shape[:-2])
    for level, own in enumerate(size):
        a = weights * own
        down, across = (_to(_common(level, n), a.device, a.dtype) for n in a.shape[-2:])
        total = total + (a * (down @ a @ across)).sum((-1, -2))
    return total


def noise(size: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """An example ``(H, W)`` of the error, where the parts have the ``size (L, H, W)``."""
    total = torch.zeros_like(size[0])
    where = torch.device("cpu") if generator is None else generator.device
    for level, own in enumerate(size):
        side = 2**level
        white = torch.randn(
            [n + 2 * side - 2 for n in own.shape],
            generator=generator,
            dtype=torch.float64,
            device=where,
        )
        for axis in (0, 1):
            for _ in range(2):
                first = torch.zeros_like(white.narrow(axis, 0, 1))
                run = torch.cat([first, white.cumsum(axis)], axis)
                count = run.shape[axis] - side
                white = run.narrow(axis, side, count) - run.narrow(axis, 0, count)
        box = torch.ones(1, 1, side, dtype=torch.float64)
        power = float(F.conv1d(box, box, padding=side - 1).square().sum())
        total += own * _to(white / power, own.device, own.dtype)
    return total
