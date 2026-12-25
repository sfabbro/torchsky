"""Fail-closed bounded subdivision helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor


PointMap = Callable[[Tensor], Tensor]


def bounded_subdivide_boundary(
    corners: Sequence[Tensor],
    *,
    map_points: PointMap,
    tolerance: float,
    max_depth: int,
) -> Tensor:
    """Map a closed polygon boundary with bounded chord error."""
    if len(corners) < 3:
        raise ValueError("bounded subdivision requires at least three corners")
    if not torch.isfinite(torch.tensor(float(tolerance))) or float(tolerance) <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if int(max_depth) < 0:
        raise ValueError("max_depth must be non-negative")
    start = torch.stack(tuple(corners), dim=0)
    mapped_start = map_points(start)
    if mapped_start.shape != start.shape or not bool(
        torch.isfinite(mapped_start).all()
    ):
        raise RuntimeError("Bounded subdivision produced non-finite corner coordinates")
    first = mapped_start[:1]
    stop, mapped_stop = start.roll(-1, 0), mapped_start.roll(-1, 0)
    # Where a segment ends along the boundary, in sides, and how long it is.
    end = torch.arange(1, len(start) + 1, dtype=torch.float64)
    length = 1.0
    fractions = start.new_tensor((0.25, 0.5, 0.75))[:, None]
    ends, output = [], []
    # Each turn maps the inner points of all segments of one length together.
    for _ in range(int(max_depth) + 1):
        inner = start[:, None] + fractions * (stop - start)[:, None]
        mapped = map_points(inner.reshape(-1, 2)).reshape(inner.shape)
        if not bool(torch.isfinite(mapped).all()):
            raise RuntimeError(
                "Bounded subdivision produced non-finite mapped coordinates"
            )
        chord = (
            mapped_start[:, None] + fractions * (mapped_stop - mapped_start)[:, None]
        )
        error = torch.linalg.vector_norm(mapped - chord, dim=-1).amax(dim=1)
        split = (error > float(tolerance)).cpu()
        ends.append(end[~split])
        output.append(mapped_stop[~split])
        if not bool(split.any()):
            return torch.cat((first, torch.cat(output)[torch.cat(ends).argsort()]))
        middle, mapped_middle = inner[split, 1], mapped[split, 1]
        start, stop = (
            torch.cat((start[split], middle)),
            torch.cat((middle, stop[split])),
        )
        mapped_start = torch.cat((mapped_start[split], mapped_middle))
        mapped_stop = torch.cat((mapped_middle, mapped_stop[split]))
        length /= 2
        end = torch.cat((end[split] - length, end[split]))
    raise RuntimeError(
        "Could not resolve mapped boundary within the requested tolerance"
    )


__all__ = ["bounded_subdivide_boundary"]
