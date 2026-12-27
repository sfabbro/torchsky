"""The light that a trail adds to the pixels under it: a profile across, a brightness along.

Stars on the trail must not enter it, or taking the model out would remove their light. So
the brightness comes from medians over rows, rows that stick out of their neighbourhood do
not count, and each segment is drawn towards the level around it by as much as the trail is
steady. Stars too faint to stick out are as common beside the trail. What the same measure
finds on two empty strips there is taken off, and its scatter sets the error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._robust import MAD_TO_SIGMA
from ._detector import FWHM

if TYPE_CHECKING:
    from ._fit import Line

# Width up to which a trail has the wings of a star: they reach further the brighter it is.
_NARROW = 12.0
# Rounds of level, profile and brightness in turn.
_ROUNDS = 3
# Pixels that the level beside a segment needs.
_LEVEL = 60
# Error of the model itself, as a share of the light.
_MODEL = 0.03
# Out to this many widths from the centre the profile may have any shape, so that the noise
# of a faint trail makes it neither brighter nor fainter. Beyond it, it may only fall, and
# ends where it is lost in the noise.
_CORE = 1.25
# Segments beside the trail that tell what stars alone give.
_SIDES = 6
# Square of 1.2533: the variance of a median over that of a mean.
_MEDIAN_VARIANCE = 1.571


@dataclass(frozen=True, eq=False)
class Light:
    """What a line of light adds to the pixels under it, in units of the noise of the sky.

    Args:
        rows: ``(N,)`` rows of the pixels.
        columns: ``(N,)`` their columns.
        mean: ``(N,)`` light on each.
        variance: ``(N,)`` how uncertain that is.
        radius: distance from the centre in pixels at which the light is lost in the noise.
        along: ``(S,)`` brightness of the centre, one per segment of the lit part.
        distance: ``(R,)`` distances from the centre in pixels.
        profile: ``(R,)`` light at these distances, as a share of the brightness.
    """

    rows: Tensor
    columns: Tensor
    mean: Tensor
    variance: Tensor
    radius: float
    along: Tensor
    distance: Tensor
    profile: Tensor


def trail_light(
    line: Line,
    shape: tuple[int, int],
    *,
    curve: Tensor | None = None,
    along: Tensor | None = None,
    profile: Tensor | None = None,
) -> Tensor:
    """The light of a trail as an image, with a gradient in what describes the trail.

    A fit that solves for the sky and the trail together starts from the measured trail,
    adds this image to its own, and gives those parts of the trail that it wants to change.

    Args:
        line: a trail with its light, one of :attr:`Defects.trails`.
        shape: rows and columns of the detector.
        curve: ``(3,)`` the centre of the trail in place of ``line.path.curve``.
        along: ``(S,)`` the brightness of its segments in place of ``line.light.along``.
        profile: ``(R,)`` its profile in place of ``line.light.profile``.

    Returns:
        ``(H, W)`` in units of the noise of the sky. It is zero further from the trail than
        ``line.light.radius``.

    Raises:
        ValueError: if the light of the line was not measured.
    """
    light, path = line.light, line.path
    if light is None:
        raise ValueError("the light of this line was not measured")
    bright = light.along if along is None else along
    across = light.profile if profile is None else profile
    if curve is None:
        curve = bright.new_tensor(path.curve)
    major, minor = (
        (light.rows, light.columns) if path.steep else (light.columns, light.rows)
    )
    distance = path.distance(major, minor, curve)
    value = _along(bright, major - path.first, path.segment)
    value = value * _across(across, light.distance, distance)
    image = value.new_zeros(shape)
    return image.index_put((light.rows, light.columns), value, accumulate=True)


def _along(bright: Tensor, row: Tensor, size: int) -> Tensor:
    """Brightness at rows of the lit part: linear between the middles of the segments."""
    place = row.float() / size - 0.5
    before = place.floor().long().clamp(0, len(bright) - 1)
    after = (before + 1).clamp(0, len(bright) - 1)
    share = (place - before).clamp(0, 1)
    return bright[before] * (1 - share) + bright[after] * share


def _across(profile: Tensor, places: Tensor, distance: Tensor) -> Tensor:
    """The profile at any distance: linear between the centres of the rings."""
    return _mixed(profile, *_between(places, distance))


def _between(places: Tensor, distance: Tensor) -> tuple[Tensor, Tensor]:
    """The ring before each distance, and the share of the ring behind it."""
    places = places.to(distance.dtype)
    inner = (torch.searchsorted(places, distance.detach()) - 1).clamp(
        0, len(places) - 2
    )
    width = (places[inner + 1] - places[inner]).clamp_min(1e-3)
    return inner, ((distance - places[inner]) / width).clamp(0, 1)


def _mixed(profile: Tensor, inner: Tensor, share: Tensor) -> Tensor:
    return profile[inner] * (1 - share) + profile[inner + 1] * share


def measure_light(residual: Tensor, weight: Tensor, line: Line) -> Light:
    """Profile and brightness of a fitted line, with their errors.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise.
        weight: ``(H, W)`` one for a value to use, zero otherwise.
        line: the line.

    Returns:
        Its light.
    """
    path, device = line.path, residual.device
    reach = _reach(line)
    rows, columns, away, along = path.pixels(
        (residual.shape[0], residual.shape[1]), reach, device
    )
    value, used = residual[rows, columns], weight[rows, columns]
    row = (along - path.first).clamp(0, path.last - path.first)
    segment = row // path.segment
    count = (path.last - path.first) // path.segment + 1
    distance = away.abs()

    def summed(size: int, index: Tensor, x: Tensor) -> Tensor:
        return torch.zeros(size, device=device).index_add_(0, index, x)

    # At 45 degrees the pixels keep their distances, and may leave a ring out.
    edges = _rings(line.fwhm, reach)
    ring = torch.bucketize(distance, edges[1:-1].to(device), right=True)
    rings = len(edges) - 1
    number = summed(rings, ring, torch.ones_like(distance))
    number, centre = torch.stack((number, summed(rings, ring, distance))).cpu()
    full = number > 0
    ring = (full.cumsum(0) - 1).to(device)[ring]
    edges = torch.cat((edges[:-1][full], edges[-1:]))
    centre = centre[full] / number[full]
    rings, within = len(centre), int((centre <= _CORE * line.fwhm).sum())
    centre = centre.to(device)
    beyond = torch.arange(rings, device=device) >= within
    # Where the pixels are on the profile of the line, and on that of a line on either side.
    aside, far = 0.68 * reach, distance > 0.75 * reach
    middle = _between(centre, distance)
    sides = []
    for side in (-aside, aside):
        beside = (away - side).abs()
        sides.append((_between(centre, beside), beside < aside / 2))

    def by_row(shape: Tensor, use: Tensor, excess: Tensor) -> Tensor:
        """One over the variance of the light over the profile, and the product of both, for
        every row."""
        core = (shape > 0.05 * shape.max()) * use
        size = count * path.segment
        weights = summed(size, row, core * shape * shape)
        return torch.stack((weights, summed(size, row, core * excess * shape)))

    profile = torch.exp(-0.5 * (distance / (line.fwhm / FWHM)) ** 2)
    bright = torch.full((count,), max(line.peak, 1e-3), device=device)
    error = bright
    level = torch.zeros(count, device=device)
    fair = torch.ones(count * path.segment, device=device)
    for round_ in range(_ROUNDS):
        here = bright[segment]
        light = here * profile
        if round_:
            use = used * (
                (value - level[segment] - light).abs() < 4 * (1 + 0.25 * light)
            )
        else:
            wings = here * _wings(distance, line.fwhm)
            use = used * (value.abs() < 7 + 3 * torch.maximum(light, wings))
        # The level on both sides of each segment.
        outside = use * far
        beside = summed(count, segment, outside)
        level = summed(count, segment, outside * value) / beside.clamp_min(1)
        level = torch.where(beside > _LEVEL, level, torch.nan)
        level = torch.where(level.isnan(), level.nanmedian().nan_to_num(), level)
        excess = value - level[segment]
        # Across: the brightness of every ring, by least squares.
        told = use * fair[row]
        across = summed(rings, ring, told * here * excess)
        weights = summed(rings, ring, told * here**2).clamp_min(1e-6)
        across, across_error = across / weights, weights.rsqrt()
        lost = beyond & (across < 1.5 * across_error)
        kept = lost.cumsum(0) == 0
        kept[-1] = False
        across = _falling(torch.where(kept, across, 0.0), within)
        profile = _mixed(across, *middle)
        # Along: the brightness of every row, then of every segment. Before that, the same on
        # both sides, where there is no light: faint stars are on all three.
        quiet = used * (excess.abs() < 4)
        tables = [
            by_row(_mixed(across, *place) * near, quiet, excess)
            for place, near in sides
        ]
        tables.append(by_row(profile, use if round_ else used, excess))
        # What has a number for every row, or less, is quicker on the CPU.
        *others, own = torch.stack(tables).cpu()
        empty = [_segments(other, path.segment, None) for other in others]
        empty = [torch.stack(side[:2]) for side in empty if side is not None]
        found = _segments(
            own, path.segment, torch.cat(empty, 1) if empty else torch.zeros(2, 1)
        )
        if found is None:
            break
        bright, error, fair = (
            torch.cat(found).to(device).split((count, count, len(fair)))
        )
    here = _along(bright, row, path.segment)
    mean = here * profile
    radius = float(edges[int(kept.sum())])
    variance = (
        (error[segment] * profile) ** 2
        + (here * _mixed(across_error, *middle)) ** 2
        + (_MODEL * mean) ** 2
    )
    lit = (distance <= radius + 1) & (mean > 0)
    return Light(
        rows=rows[lit],
        columns=columns[lit],
        mean=mean[lit],
        variance=variance[lit],
        radius=radius,
        along=bright,
        distance=centre,
        profile=across,
    )


def _reach(line: Line) -> int:
    """How far from the centre the pixels are read."""
    peak = max(line.peak, 0)
    if line.fwhm >= _NARROW:
        # The wings of a wide line are those of a star with as much light.
        wings = 14 * math.log1p(peak * line.fwhm / 5) + 1.5 * line.fwhm
        return int(max(3.2 * line.fwhm, wings))
    return max(40, int(min(130, 14 * math.log1p(peak) + 3 * line.fwhm)))


def _wings(distance: Tensor, fwhm: float) -> Tensor:
    """A line seen through an atmosphere with the widest wings that stars show, a Moffat
    function with an exponent of two. It tells what light may be there, not what is."""
    core = 0.5 * fwhm / math.sqrt(2 ** (1 / 1.5) - 1)
    return (1 + (distance / core) ** 2) ** -1.5


def _rings(fwhm: float, reach: int) -> Tensor:
    """Edges of the rings: half a pixel wide in the core, wider and wider beyond it."""
    core = torch.arange(0, 1.5 * fwhm, 0.5)
    wings = 1.5 * fwhm + torch.cumsum(torch.linspace(0.75, reach / 6, 14), 0)
    edges = torch.cat((core, wings))
    return torch.cat((edges[edges < reach - 1], edges.new_tensor([float(reach)])))


def _falling(across: Tensor, within: int) -> Tensor:
    """The profile with wings that never rise, from ring ``within`` on."""
    if within >= len(across):
        return across
    wings = torch.cummin(across[max(within - 1, 0) :], 0).values[1 if within else 0 :]
    return torch.cat((across[:within], wings))


def _segments(
    table: Tensor, segment: int, sides: Tensor | None
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Brightness of the segments, its error, and one for the rows without a star on them,
    zero for the others.

    Args:
        table: ``(2, N)``, for every row one over the variance of the light over the
            profile, and the product of both.
        segment: rows per segment.
        sides: ``(2, M)`` brightness and error of segments beside the trail. Their median
            is what stars alone give, and their scatter shows by how much the errors are
            too small. ``None`` for such segments themselves, which stay as they are.
    """
    weight, light = table.view(2, -1, segment)
    if not bool((weight > 0).any()):
        return None
    ratio = light / weight.clamp_min(1e-6)
    seen = weight > 0.3 * weight[weight > 0].median()
    empty, worse = 0.0, 1.0
    if sides is not None:
        light, error = sides[:, torch.isfinite(sides).all(0) & (sides[1] > 0)]
        if len(light) >= _SIDES:
            empty = light.median()
            scatter = MAD_TO_SIGMA * ((light - empty) / error).abs().median()
            worse = float(scatter.clamp_min(1.0)) ** 2
    count, rows = ratio.shape
    variance = 1 / weight.clamp_min(1e-6)
    good = seen.sum(1) > rows // 4
    if good.sum() < 3:
        return None
    middle = torch.where(seen, ratio, torch.nan).nanmedian(1).values
    middle = torch.where(good, middle, torch.nan)
    typical = float(middle.nanmedian())
    half = 2 if count >= 5 else 1
    near = F.pad(middle[None, None], (half, half), value=torch.nan)[0, 0]
    around = near.unfold(0, 2 * half + 1, 1).nanmedian(1).values
    around = torch.nan_to_num(around, nan=typical)
    noise = torch.where(seen, 1 / variance, 0.0).sum(1).clamp_min(1e-6).reciprocal()
    noise = torch.where(good, _MEDIAN_VARIANCE * noise * worse, torch.nan)
    scatter = float(((middle - around) ** 2).nanmedian()) * 2.2
    change = max(scatter - float(noise.nanmedian()) * 0.8, 0.0) + (0.01 * typical) ** 2
    change = max(change, 1e-12)
    around = around[:, None]
    limit = (variance + change + (_MODEL * around) ** 2).sqrt()
    # A star is always positive, so the cut is tighter above.
    fair = seen & (ratio - around < 2.5 * limit) & (ratio - around > -4 * limit)
    weight = torch.where(fair, 1 / variance, 0.0)
    total = weight.sum(1)
    mean = (ratio * weight).sum(1) / total.clamp_min(1e-6)
    fair = (fair | ~seen).view(-1).to(ratio.dtype)
    if sides is None:
        return mean, total.rsqrt(), fair
    total, prior = total / worse, 1 / change
    bright = (mean * total + around[:, 0] * prior) / (total + prior) - empty
    return bright, (total + prior).rsqrt(), fair
