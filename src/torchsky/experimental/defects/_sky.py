"""The sky of a detector on which the light falls off, towards a border or into a shadow."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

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
    measure_background,
    nine,
    spread,
)

# A detector often sees more than the field of view of its camera. The edge of the light is
# too sharp for the cells of the sky, which would be wrong for a hundred pixels round it. Tiles
# of this side show it. Two that touch see the same sky if they differ by less than so many
# times the noise. So many that hang together make a part, if a square with so many on a side
# fits in, half of it past the border of the detector if need be, for a wide trail is no part.
# And at its edge the light must change by more than so many times the noise.
TILE, _ALIKE, _MANY, _SIDE, _STEP = 16, 4.0, 48, 6, 10.0
# The brightest part with at least this share of an amplifier is the lit one. A part tells the
# sky of a cell of which it fills at least this share.
_LIT, _FEW = 0.1, 0.05
# Within so many pixels of the edge the sky is the median of the square round each pixel, but
# no more than this share of the step beyond the light of either side, for it may be a star.
_EDGE, _BEYOND = 4, 0.25
# Towards a border the light may fall within less than a cell. Then so many tiles of this cell
# lie below its sky by so many times the noise. No source does that, for it only adds light.
# There the sky follows the tiles, those with at least this share of their pixels.
_FALLEN, _BELOW, _KNOWN = 4, 2.0, 0.3


@dataclass(frozen=True, eq=False)
class _Sky:
    """The sky of an amplifier, or of one part of it.

    Args:
        level: ``(GY, GX)`` level of every cell.
        noise: the same for the standard deviation of the noise.
        steep: ``(GY, GX)`` one for the cells in which the light falls, zero for the others.
            ``None`` if there is none.
        tiles: ``(TY, TX)`` level of the tiles in these cells and round them.
    """

    level: Tensor
    noise: Tensor
    steep: Tensor | None = None
    tiles: Tensor | None = None

    def at(self, y: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        """Level and noise at some pixels."""
        if self.steep is None or self.tiles is None:
            level, noise = _between(torch.stack((self.level, self.noise)), y, x, CELL)
            return level, noise
        # From the middle of the next cell on the sky is that of the other cells.
        grids = torch.stack((self.noise, self.steep, self.level * (1 - self.steep)))
        noise, falls, level = _between(grids, y, x, CELL)
        level = level / (1 - falls).clamp_min(0.5)
        tiles = _between(self.tiles[None], y, x, TILE)[0]
        return torch.lerp(level, tiles, (2 * falls).clamp_max(1)), noise


def measure_sky(
    data: Tensor, good: Tensor, wells: Tensor, amplifiers: Amplifiers
) -> tuple[Background, Tensor]:
    """The sky of an image, and which of its values can be compared with it.

    Args:
        data: ``(H, W)`` values.
        good: ``(H, W)`` Boolean, ``True`` for the values to use.
        wells: ``(H, W)`` Boolean, the full wells. They are no sky, and those of a very bright
            star fill several cells.
        amplifiers: columns of each amplifier.

    Returns:
        The sky, and ``good`` without the amplifiers that show none, but with their full wells.
    """
    seen = good & ~wells
    background = _where_it_falls(measure_background(data, seen, amplifiers), data, seen)
    if not all(background.measured):
        good = good.clone()
        for (first, last), measured in zip(amplifiers, background.measured):
            if not measured:
                good[:, first:last] &= wells[:, first:last]
    return background, good


def _where_it_falls(background: Background, data: Tensor, good: Tensor) -> Background:
    """The same sky, but parts of the detector that lie in a shadow have one of their own, and
    it follows the light where this falls within less than a cell.

    Args:
        background: the sky of the whole detector, as if there were none of this.
        data: ``(H, W)`` values.
        good: ``(H, W)`` Boolean, ``True`` for the values that show the sky.
    """
    levels, noises = list(background.levels), list(background.noises)
    places, values = [], []
    for number, (first, last) in enumerate(background.amplifiers):
        if not background.measured[number]:
            continue
        some, use = data[:, first:last], good[:, first:last]
        # The grids are small, so what is done with them is done on the CPU.
        sky = _Sky(levels[number].cpu(), noises[number].cpu())
        tiles = medians_of_tiles(some, use)
        seen = _parts(some, use, tiles, sky)
        if seen is None:
            skies = [_followed(some, use, tiles, sky)]
            if skies[0].steep is None:
                continue
            here, part, near = _reach(skies[0], some.shape, data.device), None, None
        else:
            part, near, count = seen
            skies = []
            for which in range(count):
                own = use & (part == which)
                cells = cells_of(some, own).flatten(0, 1)
                grids = clipped(cells.sort(1).values.cpu(), _FEW)
                grids = grids.view(2, *sky.level.shape)
                sky_of = _Sky(filled(grids[0], 0.0), filled(grids[1], 1.0))
                skies.append(
                    _followed(some, own, medians_of_tiles(some, own), sky_of, which > 0)
                )
            here = (part > 0) | near | _reach(skies[0], some.shape, data.device)
        skies = [_moved(sky, data.device) for sky in skies]
        levels[number], noises[number] = skies[0].level, skies[0].noise
        y, x = torch.nonzero(here, as_tuple=True)
        if part is None or near is None:
            level, noise = skies[0].at(y, x)
        else:
            both = torch.stack([torch.stack(sky.at(y, x)) for sky in skies], 1)
            level, noise = both.gather(1, part[y, x].long().expand(2, 1, -1))[:, 0]
            at = near[y, x]
            level[at], noise[at] = _across(some, use, both[:, :, at], y[at], x[at])
        places.append(y * data.shape[1] + x + first)
        values.append(torch.stack((level, noise)))
    if not places:
        return background
    level, noise = torch.cat(values, 1)
    uneven = torch.cat(places), level, noise
    return replace(
        background, levels=tuple(levels), noises=tuple(noises), uneven=uneven
    )


def medians_of_tiles(data: Tensor, good: Tensor) -> Tensor:
    """The median of some samples of every tile, NaN for one with less than half of them."""
    ranked = cells_of(data, good, TILE).sort(-1).values
    count = torch.isfinite(ranked).sum(-1, keepdim=True)
    value = ranked.gather(-1, (count - 1).clamp_min(0) // 2)
    return torch.where(count * 2 >= ranked.shape[-1], value, torch.nan)[..., 0].cpu()


def _moved(sky: _Sky, device: torch.device) -> _Sky:
    """The same sky on a device."""
    level, noise = _to(torch.stack((sky.level, sky.noise)), device)
    if sky.steep is None or sky.tiles is None:
        return _Sky(level, noise)
    return _Sky(level, noise, sky.steep.to(device), sky.tiles.to(device))


def _reach(sky: _Sky, shape: tuple[int, ...], device: torch.device) -> Tensor:
    """``(H, W)`` Boolean, the pixels whose sky follows the tiles, at least in part."""
    if sky.steep is None:
        return torch.zeros(shape, dtype=torch.bool, device=device)
    halves = sky.steep.repeat_interleave(2, 0).repeat_interleave(2, 1)
    halves = (F.max_pool2d(halves[None], 3, 1, 1)[0] > 0).to(device)
    pixels = halves.repeat_interleave(CELL // 2, 0).repeat_interleave(CELL // 2, 1)
    return pixels[: shape[0], : shape[1]]


def _followed(
    data: Tensor, good: Tensor, medians: Tensor, sky: _Sky, shadow: bool = False
) -> _Sky:
    """The same sky, but where the light falls within a cell it follows the tiles.

    Args:
        data: ``(H, W)`` values.
        good: ``(H, W)`` Boolean, ``True`` for the values that show this sky.
        medians: the medians of all tiles.
        sky: the sky on cells.
        shadow: whether this is a shadow. Some light falls into it over its edge, so there
            tiles above the sky count as well.
    """
    ratio, unit = CELL // TILE, float(sky.noise.median())
    size = [ratio * n for n in sky.level.shape]
    coarse = F.interpolate(sky.level[None, None], size=size, mode="bilinear")[0, 0]
    rows, columns = medians.shape
    away = _smoothed(medians) - coarse[:rows, :columns]
    off = (away.abs() if shadow else -away) > _BELOW * unit
    off = F.pad(off.to(torch.float32), (0, size[1] - columns, 0, size[0] - rows))
    steep = F.avg_pool2d(off[None], ratio)[0] * ratio**2 >= _FALLEN
    if not steep.any():
        return sky
    # Every second pixel of every second row in these cells and in those round them.
    near = F.max_pool2d(steep[None].to(torch.float32), 3, 1, 1)[0] > 0
    gy, gx = torch.nonzero(near, as_tuple=True)
    y, x = (g[:, None] * CELL + torch.arange(1, CELL, 2) for g in (gy, gx))
    pixels = _values(data, good, y, x)
    some = pixels.unflatten(2, (ratio, -1)).unflatten(1, (ratio, -1))
    ranked = some.transpose(2, 3).flatten(3).flatten(0, 2).sort(1).values
    tiles = torch.full(size, torch.nan)
    blocks = tiles.view(steep.shape[0], ratio, steep.shape[1], ratio).transpose(1, 2)
    blocks[gy, gx] = clipped(ranked.cpu(), _KNOWN)[0].view(-1, ratio, ratio)
    tiles = _extended(_smoothed(tiles))
    tiles = torch.nan_to_num(spread(tiles, ratio), nan=float(sky.level.median()))
    some, y, x = pixels[:, ::2, ::2], y[:, ::2], x[:, ::2]
    level = sky.level.clone()
    level[near] = clipped(some.flatten(1).sort(1).values.cpu(), _FEW)[0]
    level = _inside(level, float(sky.level.median()))
    level = torch.where(near, level, sky.level)
    new = _Sky(level, sky.noise, steep.to(torch.float32), tiles)
    # The noise round this level, from as many samples as in the other cells.
    y, x = torch.broadcast_tensors(y[:, :, None], x[:, None])
    around = new.at(y.flatten(), x.flatten())[0].view(y.shape)
    some = some - _to(around, some.device)
    noise = sky.noise.clone()
    noise[near] = clipped(some.flatten(1).sort(1).values.cpu(), _FEW)[1]
    return replace(new, noise=torch.where(near, filled(noise, unit), sky.noise))


def _inside(grid: Tensor, nothing: float) -> Tensor:
    """The grid without gaps, and without cells above or below all their neighbours. The
    median of these, as :func:`filled` takes it, is wrong where light ends."""
    grid = torch.nan_to_num(spread(grid), nan=nothing)
    around = nine(F.pad(grid[None, None], (1,) * 4, mode="replicate"))
    others = torch.cat((around[..., :4], around[..., 5:]), -1)
    return grid.clamp(others.amin(-1), others.amax(-1))


def _values(data: Tensor, good: Tensor, y: Tensor, x: Tensor) -> Tensor:
    """The values on the rows ``(K, Y)`` and columns ``(K, X)`` of some blocks, ``(K, Y, X)``,
    infinite where there is none to use."""
    y, x = y[:, :, None].to(data.device), x[:, None].to(data.device)
    inside = (y < data.shape[0]) & (x < data.shape[1])
    y, x = y.clamp_max(data.shape[0] - 1), x.clamp_max(data.shape[1] - 1)
    return torch.where(inside & good[y, x], data[y, x], torch.inf)


def _smoothed(tiles: Tensor) -> Tensor:
    """The median of every tile and those round it, without those that are not known."""
    return (
        nine(F.pad(tiles[None, None], (1,) * 4, mode="replicate")).nanmedian(-1).values
    )


def _extended(tiles: Tensor) -> Tensor:
    """The tiles without the gaps next to two known ones in a line, whose slope goes on."""
    rows, columns = tiles.shape
    for _ in range(2):
        wide = F.pad(tiles, (2,) * 4, value=torch.nan)
        on = []
        for y, x in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            one, two = (wide[2 + k * y :, 2 + k * x :][:rows, :columns] for k in (1, 2))
            on.append(2 * one - two)
        tiles = torch.where(tiles.isnan(), torch.stack(on).nanmean(0), tiles)
    return tiles


def _parts(
    data: Tensor, good: Tensor, medians: Tensor, sky: _Sky
) -> tuple[Tensor, Tensor, int] | None:
    """The parts of an amplifier that see different amounts of light.

    Args:
        data: ``(H, W)`` values.
        good: ``(H, W)`` Boolean, ``True`` for the values to use.
        medians: the medians of all tiles.
        sky: the sky as if there were but one part.

    Returns:
        The number of the part of every pixel, from 0 for the lit one, whether it is near the
        edge of another one, and how many parts there are. ``None`` if there is but one.
    """
    size = [CELL // TILE * n for n in sky.level.shape]
    level = F.interpolate(sky.level[None, None], size=size, mode="bilinear")[0, 0]
    level = level[: medians.shape[0], : medians.shape[1]]
    unit = float(sky.noise.median())
    if int(((medians - level).abs() > _ALIKE * unit).sum()) < _MANY:
        return None
    value = spread(medians)
    zone = _connected(value, _ALIKE * unit)
    names, sizes = zone.unique(return_counts=True)
    names = names[sizes >= _MANY]
    names = names[[_is_thick(zone == n) for n in names]]
    if len(names) < 2:
        return None
    label = torch.where(zone[..., None] == names, torch.arange(len(names)), -1).amax(-1)
    label, light = _grown(label, value)
    label = _merged(label, light, len(names), _STEP * unit)
    names, sizes = label.unique(return_counts=True)
    middles = torch.stack([light[label == n].median() for n in names])
    large = sizes >= _LIT * label.numel()
    lit = torch.where(large, middles, -math.inf).argmax()
    # What is brighter, and small, is light: the reflections round a star, for example.
    dark = names[middles < middles[lit]]
    if not len(dark):
        return None
    names = torch.cat((names[lit][None], dark))
    label = (label[..., None] == names).to(torch.uint8).argmax(-1)
    return *_edges(data, good, label, light), len(names)


def _connected(value: Tensor, limit: float) -> Tensor:
    """A number for every tile, the same for all that hang together by tiles that touch and
    differ by less than a limit."""
    index = torch.arange(value.numel()).view(value.shape)
    down = (value[1:] - value[:-1]).abs() < limit
    right = (value[:, 1:] - value[:, :-1]).abs() < limit
    one = torch.cat((index[1:][down], index[:, 1:][right]))
    two = torch.cat((index[:-1][down], index[:, :-1][right]))
    name = index.flatten()
    while True:
        low = torch.minimum(name[one], name[two])
        new = name.scatter_reduce(0, name[one], low, "amin")
        new = new.scatter_reduce(0, name[two], low, "amin")
        new = new[new]
        if torch.equal(new, name):
            return name.view(value.shape)
        name = new


def _is_thick(part: Tensor) -> bool:
    """Whether a square of tiles fits in, half of it past the border if need be."""
    holes = F.pad((~part)[None, None].to(torch.float32), (_SIDE // 2,) * 4)
    return bool((F.max_pool2d(holes, _SIDE, 1) == 0).any())


def _grown(label: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
    """Every tile with the label of the nearest tile that has one, not -1, and with the
    value of that tile."""
    value = torch.where(label < 0, 0.0, value)
    while (empty := label < 0).any():
        around = nine(F.pad(label[None, None], (1,) * 4, value=-1))
        best = around.argmax(-1, keepdim=True)
        light = nine(F.pad(value[None, None], (1,) * 4)).gather(-1, best)[..., 0]
        label = torch.where(empty, around.gather(-1, best)[..., 0], label)
        value = torch.where(empty, light, value)
    return label, value


def _merged(label: Tensor, value: Tensor, count: int, limit: float) -> Tensor:
    """The labels without the edges at which the value changes by less than a limit."""
    touch = [(label[1:], label[:-1]), (label[:, 1:], label[:, :-1])]
    one, two = (torch.cat([pair[k].flatten() for pair in touch]) for k in (0, 1))
    steps = ((value[1:] - value[:-1]), (value[:, 1:] - value[:, :-1]))
    step = torch.cat([some.abs().flatten() for some in steps])
    name = torch.arange(count)
    for a in range(count):
        for b in range(a + 1, count):
            meet = ((one == a) & (two == b)) | ((one == b) & (two == a))
            if meet.any() and step[meet].median() < limit:
                name[name == name[b]] = name[a]
    return name[label]


def _edges(
    data: Tensor, good: Tensor, label: Tensor, light: Tensor
) -> tuple[Tensor, Tensor]:
    """The part of every pixel, and whether it lies near the edge of another one, from the
    part and the light of every tile."""
    rows, columns = data.shape
    some = label[None, None].to(torch.float32)
    touch = F.max_pool2d(some, 3, 1, 1) != -F.max_pool2d(-some, 3, 1, 1)
    maps = _to(torch.stack((label, touch[0, 0])), data.device, torch.uint8)
    maps = maps.repeat_interleave(TILE, 1).repeat_interleave(TILE, 2)
    part, edge = maps[:, :rows, :columns]
    part = part.clone()
    # There a pixel goes with the tile nearby that has the light of its surroundings. These
    # are samples from a wide square, for a star must not count as a lit part.
    y, x = torch.nonzero(edge, as_tuple=True)
    middle = _square(data, good, y, x, 6, 3).nanmedian(0).values
    around = nine(F.pad(some, (1,) * 4, mode="replicate"))
    lights = nine(F.pad(light[None, None], (1,) * 4, mode="replicate"))
    tile = y // TILE, x // TILE
    away = (_to(lights, data.device)[tile] - middle[:, None]).abs()
    best = away.nan_to_num(math.inf).argmin(1, keepdim=True)
    chosen = _to(around, data.device, torch.uint8)[tile].gather(1, best)[:, 0]
    part[y, x] = torch.where(middle.isfinite(), chosen, part[y, x])
    near = torch.zeros_like(good)
    for a in (-_EDGE, 0, _EDGE):
        for b in (-_EDGE, 0, _EDGE):
            other = part[(y + a).clamp(0, rows - 1), (x + b).clamp(0, columns - 1)]
            near[y, x] |= other != part[y, x]
    return part, near


def _between(grids: Tensor, y: Tensor, x: Tensor, side: int) -> Tensor:
    """Values of grids ``(K, GY, GX)`` at some pixels, ``(K, N)``, on straight lines between the
    middles of the cells. Beyond the last ones those of tiles go on, others stay the same."""
    rows, columns = grids.shape[1:]
    ways = []
    for place, size in ((y, rows), (x, columns)):
        at = (place + 0.5) / side - 0.5
        if side == CELL:
            at = at.clamp(0, size - 1)
        low = at.long().clamp(0, max(size - 2, 0))
        ways.append((low, at - low))
    (top, down), (left, along) = ways
    first, flat = top * columns + left, grids.flatten(1)
    right, below = int(columns > 1), columns if rows > 1 else 0
    one, two, three, four = (
        flat.index_select(1, first + step) for step in (0, right, below, below + right)
    )
    return torch.lerp(one, two, along).lerp(torch.lerp(three, four, along), down)


def _across(
    data: Tensor, good: Tensor, skies: Tensor, y: Tensor, x: Tensor
) -> tuple[Tensor, Tensor]:
    """Level and noise of the sky at pixels near the edge of a shadow, from both of all parts
    there, ``(2, K, N)``."""
    level = _square(data, good, y, x, 2, 1).nanmedian(0).values
    levels, noises = skies
    low, dark = levels.min(0)
    high, lit = levels.max(0)
    beyond = _BEYOND * (high - low)
    level = torch.where(level.isfinite(), level, low)
    level = level.clamp(low - beyond, high + beyond)
    # The square of the noise grows with the light.
    share = ((level - low) / (high - low).clamp_min(1e-30)).clamp(0, 1)
    dark, lit = (noises.gather(0, which[None])[0] ** 2 for which in (dark, lit))
    return level, (dark + (lit - dark) * share).sqrt()


def _square(
    data: Tensor, good: Tensor, y: Tensor, x: Tensor, reach: int, step: int
) -> Tensor:
    """The values in a square round some pixels, ``(M, N)``, every so many pixels, NaN where
    there is none to use."""
    rows, columns = data.shape
    values = []
    for a in range(-reach, reach + 1, step):
        for b in range(-reach, reach + 1, step):
            v, u = y + a, x + b
            inside = (v >= 0) & (v < rows) & (u >= 0) & (u < columns)
            place = v.clamp(0, rows - 1), u.clamp(0, columns - 1)
            values.append(torch.where(inside & good[place], data[place], torch.nan))
    return torch.stack(values)
