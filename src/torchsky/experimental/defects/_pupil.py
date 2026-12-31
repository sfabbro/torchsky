"""The mirror of a telescope as ghosts show it: what stands in the light, and where.

A ghost is a picture of the mirror out of focus. The camera itself, the ring that holds it and the
arms that hold the ring block the light, and they have the same shape for every star, every
filter and every ghost. That leaves one map to be found for a telescope: how much light gets
through each point of the mirror.

A mirror is evenly lit between the shadows, and the shadows have edges. So the map is the one
that explains the ghosts of all stars best while its edges cost something: the higher and the
longer they are, the more, but a high one hardly more than half of it. The first round is a convex
problem, and needs no first guess. The halo of each star, its brightness and the levels of the
amplifiers stay free all the time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

# The map reaches this many radii to each side, and has so many points along each. Shadows may
# lie a little outside of the mirror, because they move over it.
HALF, SIZE = 1.2, 144
_SHADOWS = 1.1
# What an edge costs for the length of one point, in units of how well a point is known, and the
# height above which it hardly costs more.
_EDGE, _HIGH = 1.0, 0.1
# A point is taken for open or for dark as long as the ghosts do not say otherwise: this is how
# much it costs in the same units if it is halfway. The halo of a star can hide how dark the
# middle of its ghosts is.
_EITHER, _DARK = 0.3, 0.8
# Rounds with these costs, steps of each at most, and the change of a point that ends them. No
# point is brighter than this.
_ROUNDS, _STEPS, _ENOUGH, _BRIGHTEST = 5, 150, 2e-3, 1.6


def samples(places: Tensor, size: int = SIZE) -> tuple[Tensor, Tensor]:
    """``(..., 4)`` the points of a map around each place, and their weights.

    Args:
        places: ``(..., 2)`` in radii from the middle, along columns and rows.
        size: points of the map along each side.
    """
    grid = ((places + HALF) * (size / (2 * HALF)) - 0.5).clamp(0.0, size - 1.001)
    low = grid.floor()
    x, y = (grid - low).unbind(-1)
    column, row = low.long().unbind(-1)
    first = row * size + column
    at = torch.stack((first, first + 1, first + size, first + size + 1), -1)
    weights = ((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y)
    return at, torch.stack(weights, -1)


def through(pupil: Tensor, places: Tensor) -> Tensor:
    """``(...,)`` how much light gets through at each place."""
    grid = places.reshape(1, 1, -1, 2) / HALF
    out = F.grid_sample(
        pupil[None, None], grid, padding_mode="border", align_corners=False
    )
    return out.view(places.shape[:-1])


def look_up(pupil: Tensor, places: Tensor) -> tuple[Tensor, Tensor]:
    """The same, and ``(..., 2)`` its slope."""
    at, weights = samples(places, pupil.shape[-1])
    near = pupil.reshape(-1)[at]
    value = (near * weights).sum(-1)
    right, up = weights[..., 1] + weights[..., 3], weights[..., 2] + weights[..., 3]
    along = (near[..., 1] - near[..., 0]) * (1 - up) + (
        near[..., 3] - near[..., 2]
    ) * up
    across = (near[..., 2] - near[..., 0]) * (1 - right) + (
        near[..., 3] - near[..., 1]
    ) * right
    return value, torch.stack((along, across), -1) * (pupil.shape[-1] / (2 * HALF))


@dataclass(eq=False)
class Glow:
    """The ghosts of one star, to be compared with a map of the mirror.

    Args:
        value: ``(n,)`` light of each cell without the halo of the star.
        weight: ``(n,)``
        others: ``(n, P)`` what else is free: the halo, the levels and the place of the star.
        prior: ``(P,)`` how well that is known before.
        rows: ``(m,)`` cell of each sample of the mirror.
        places: ``(m, 2)`` where on the mirror it is, if the shadows do not move.
        star: ``(2,)`` place of the star. Shadows move along it.
        light: ``(m,)`` what it gives if nothing stands in the light.
    """

    value: Tensor
    weight: Tensor
    others: Tensor
    prior: Tensor
    rows: Tensor
    places: Tensor
    star: Tensor
    light: Tensor


class _Fit:
    """The glows of all stars as a linear map from the points of the mirror, with all that is free
    for each star taken out."""

    def __init__(self, glows: Sequence[Glow], drift: float, size: int) -> None:
        at, weights, rows, self.pieces, self.seen = [], [], [], [], []
        weight, count = [], 0
        for glow in glows:
            here = torch.zeros(len(glow.value), dtype=torch.bool)
            here[glow.rows] = True
            number = here.cumsum(0) - 1
            weighted = glow.weight[:, None] * glow.others
            inverse = torch.linalg.inv(
                weighted.T @ glow.others + torch.diag(glow.prior)
            )
            whole = weighted.T @ glow.value
            piece = slice(count, count + int(here.sum()))
            self.pieces.append((piece, weighted[here], inverse))
            self.seen.append(
                glow.weight[here] * glow.value[here]
                - weighted[here] @ (inverse @ whole)
            )
            points, part = samples(glow.places - drift * glow.star, size)
            at.append(points)
            weights.append(part * glow.light[:, None])
            rows.append(number[glow.rows] + count)
            weight.append(glow.weight[here])
            count = piece.stop
        self.count, self.points = count, size * size
        self.weight = torch.cat(weight)
        # one entry for each pair of a cell and a point
        pairs = (torch.cat(rows)[:, None] * self.points + torch.cat(at)).reshape(-1)
        pairs, same = torch.unique(pairs, return_inverse=True)
        self.part = torch.zeros(len(pairs), dtype=torch.float64)
        self.part.index_add_(0, same, torch.cat(weights).reshape(-1))
        self.row, self.at = pairs // self.points, pairs % self.points
        self.power = self._sum(
            self.part**2 * self.weight[self.row], self.at, self.points
        )

    @staticmethod
    def _sum(value: Tensor, where: Tensor, count: int) -> Tensor:
        return torch.zeros(count, dtype=torch.float64).index_add_(0, where, value)

    def cells(self, points: Tensor) -> Tensor:
        """``(count,)`` light of the cells for a map of ``(points,)``."""
        return self._sum(self.part * points[self.at], self.row, self.count)

    def back(self, cells: Tensor) -> Tensor:
        return self._sum(self.part * cells[self.row], self.at, self.points)

    def bare(self, cells: Tensor) -> Tensor:
        """Weighted cells without what the free light of the stars can take up."""
        out = self.weight * cells
        for piece, weighted, inverse in self.pieces:
            out[piece] -= weighted @ (inverse @ (weighted.T @ cells[piece]))
        return out

    def spread(self, per_star: Tensor) -> Tensor:
        """``(count,)`` the number of its star for each cell."""
        sizes = torch.tensor([p.stop - p.start for p, _, _ in self.pieces])
        return per_star.repeat_interleave(sizes)


def _rise(x: Tensor) -> tuple[Tensor, Tensor]:
    """How much a map rises from each point to the next column and to the next row."""
    along, across = torch.zeros_like(x), torch.zeros_like(x)
    along[:, :-1] = x[:, 1:] - x[:, :-1]
    across[:-1] = x[1:] - x[:-1]
    return along, across


def _fall(along: Tensor, across: Tensor) -> Tensor:
    """The transpose of :func:`_rise`."""
    out = torch.zeros_like(along)
    out[:, :-1] -= along[:, :-1]
    out[:, 1:] += along[:, :-1]
    out[:-1] -= across[:-1]
    out[1:] += across[:-1]
    return out


def find_pupil(
    glows: Sequence[Glow],
    drift: float,
    start: Tensor | None = None,
    known: Tensor | None = None,
) -> tuple[Tensor, float]:
    """Find the map of the mirror.

    Args:
        glows: the ghosts of the bright stars.
        drift: how far the shadows move over the mirror with the place of the star, in radii.
        start: a map that is nearly right already. It saves the first rounds.
        known: a map that other ghosts have given, for example those of a brighter filter. Any
            edge that is not in it costs in full, so that the map hardly changes unless these
            ghosts are clearly at odds with it.

    Returns:
        ``(SIZE, SIZE)`` how much light gets through each point, about one where nothing stands in
        the way, and how much the ghosts take off the misfit of all stars, in units of the
        logarithm of the likelihood, less the cost of the edges.
    """
    fit = _Fit(glows, drift, SIZE)
    seen = torch.cat(fit.seen)
    line = (torch.arange(SIZE, dtype=torch.float64) + 0.5) * (2 * HALF / SIZE) - HALF
    away = torch.hypot(line[None], line[:, None])
    inside, free = away < 0.95, away < _SHADOWS
    pupil = torch.ones_like(away) if start is None else start.double().clone()
    cost = _EDGE * fit.power[inside.view(-1)].median().sqrt()
    limit, rounds = cost.expand(SIZE, SIZE), _ROUNDS
    if start is not None:
        # its edges are where they were
        seen_at = pupil if known is None else known.double()
        limit = cost / (1 + torch.hypot(*_rise(seen_at)) / _HIGH)
        rounds = _ROUNDS // 2 if known is None else 1
    along, across = torch.zeros_like(away), torch.zeros_like(away)
    # no row of the equations sums to more than this
    most = fit.back(fit.weight * fit.cells(torch.ones(SIZE**2, dtype=torch.float64)))
    pull_to = _EITHER * cost if start is not None else 0.0 * cost
    gain = 0.0
    for _ in range(rounds):
        light = fit.cells(pupil.view(-1))
        pull, own = light * seen, light * fit.bare(light)
        level = torch.stack(
            [pull[p].sum() / own[p].sum().clamp_min(1e-30) for p, _, _ in fit.pieces]
        )
        # a star whose ghosts do not fit at all has no say
        level = level.clamp(0.3, 3.0)
        open_ = pupil[inside & (pupil > 0.5)]
        usual = open_.median() if len(open_) else pupil.new_tensor(1.0)
        pupil, seen_by = pupil / usual, fit.spread(level * usual)
        bound = (most * float(seen_by.max()) ** 2).view(SIZE, SIZE)
        step = (bound[inside].median() / 8).clamp_min(1e-30)
        size = 1 / (bound + 8 * step + pull_to)
        nearest = (pupil > _DARK).to(pupil.dtype) if known is None else known.double()
        aim, ahead = fit.back(seen_by * seen), pupil
        for _ in range(_STEPS):
            a, b = _rise(ahead)
            along, across = along + step * a, across + step * b
            back = limit / torch.hypot(along, across).clamp_min(1e-30)
            along, across = along * back.clamp_max(1), across * back.clamp_max(1)
            slope = fit.back(seen_by * fit.bare(seen_by * fit.cells(pupil.view(-1))))
            slope = (slope - aim).view(SIZE, SIZE) + _fall(along, across)
            slope = slope + pull_to * (pupil - nearest)
            new = (pupil - size * slope).clamp(0.0, _BRIGHTEST)
            new = torch.where(free, new, 1.0)
            change = float((new - pupil)[inside].abs().max())
            pupil, ahead = new, 2 * new - pupil
            if change < _ENOUGH:
                break
        height = torch.hypot(*_rise(pupil))
        light = seen_by * fit.cells(pupil.view(-1))
        gain = float(light @ seen - 0.5 * light @ fit.bare(light))
        gain -= float((limit * height).sum())
        limit, pull_to = cost / (1 + height / _HIGH), _EITHER * cost
    return pupil, gain
