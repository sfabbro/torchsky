"""Level and noise of the sky of a detector on a coarse grid, to find defects against."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import compress
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ...device import _to

#: First and last-plus-one column of every amplifier, from left to right without a gap.
Amplifiers = tuple[tuple[int, int], ...]

# Side of a cell, and the step between the samples that are read, in pixels.
CELL, _STRIDE = 128, 4
# Rounds of clipping in a cell. The noise is measured below the median, where sources add
# nothing, so the clip is tighter above it than below.
_ROUNDS, _ABOVE, _BELOW = 4, 2.5, 4.0
# Share of a Gaussian that lies more than one standard deviation below its mean.
_ONE_BELOW = 0.1587
# A cell with a smaller share of usable samples takes its values from its neighbours.
_ENOUGH = 0.2
# No sky comes without noise. So a block with so many pixels on a side that all hold the same
# value was not read, or was filled in. Chance makes no such block even if the noise is only
# 0.3 of the step between two values, where it would make many of half this side.
_BLANK = 16
# Full wells hold about the same light, so their values pile up: at least so many lie within one
# of these shares of that light, three times as many as within three such shares below and
# above it, and ten times as many as higher up. The light of stars, galaxies and trails does
# none of this. No well is full with fewer electrons than this.
_PILED, _WITHIN, _ALONE, _ON_TOP = 20, (0.01, 0.03, 0.1), 3, 10
_LEAST = 5000.0
# Values that tell the level of the sky for it.
_SOME = 4096


@dataclass(frozen=True, eq=False)
class Background:
    """Level and noise of the sky of one detector, as two small grids per amplifier.

    Each amplifier has a level of its own, so no cell crosses from one to the next.

    Args:
        shape: rows and columns of the detector.
        amplifiers: first and last-plus-one column of each amplifier.
        levels: one ``(GY, GX)`` grid per amplifier, in the unit of the data.
        noises: the same for the standard deviation of the noise.
        measured: whether each amplifier shows a sky. If not, its level is given as zero and
            its noise as one.
        cell: side of a cell in pixels.
        grain: the same for the grid of the noise. It is finer if a flat is known, so that the
            noise follows the edge of the light.
        uneven: ``None``, or the pixels whose sky the grids do not tell, because the light
            falls off there, towards a border or into a shadow: their places in the flattened
            image, with the level and the noise at each.
    """

    shape: tuple[int, int]
    amplifiers: Amplifiers
    levels: tuple[Tensor, ...]
    noises: tuple[Tensor, ...]
    measured: tuple[bool, ...]
    cell: int = CELL
    uneven: tuple[Tensor, Tensor, Tensor] | None = None
    grain: int = CELL

    def level(self) -> Tensor:
        """The level at every pixel, ``(H, W)``."""
        level = self._map(self.levels, self.cell)
        if self.uneven is not None:
            level.view(-1)[self.uneven[0]] = self.uneven[1]
        return level

    def noise(self) -> Tensor:
        """The standard deviation of the noise at every pixel, ``(H, W)``."""
        noise = self._map(self.noises, self.grain)
        if self.uneven is not None:
            noise.view(-1)[self.uneven[0]] = self.uneven[2]
        return noise

    def typical_noise(self) -> float:
        """Median noise of the cells, averaged over the amplifiers that show a sky."""
        grids = list(compress(self.noises, self.measured)) or self.noises
        medians = torch.stack([grid.median() for grid in grids]).tolist()
        return sum(medians) / len(medians)

    def _map(self, grids: tuple[Tensor, ...], cell: int) -> Tensor:
        """The grids at every pixel, on straight lines between the middles of the cells."""
        parts = []
        for (first, last), grid in zip(self.amplifiers, grids, strict=True):
            size = (grid.shape[0] * cell, grid.shape[1] * cell)
            full = F.interpolate(
                grid[None, None], size=size, mode="bilinear", align_corners=False
            )
            parts.append(full[0, 0, : self.shape[0], : last - first])
        return torch.cat(parts, 1) if len(parts) > 1 else parts[0].contiguous()


def check_image(image: Tensor, mask: Tensor | None) -> None:
    """Raise an error for an image without a sky to measure, or for a mask of another one."""
    if image.ndim != 2 or min(image.shape) < CELL:
        raise ValueError(f"image must be (H, W) with at least {CELL} of each")
    if mask is not None:
        if mask.shape != image.shape:
            raise ValueError("mask must have the shape of image")
        if mask.dtype != torch.bool:
            raise TypeError("mask must be Boolean, True for the values to use")


def usable_pixels(
    data: Tensor,
    mask: Tensor | None,
    amplifiers: Amplifiers,
    gain: float,
    full: float,
    response: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """The values of an image that can be used, and those of them that are full wells.

    Args:
        data: ``(H, W)`` values.
        mask: ``(H, W)`` Boolean, ``True`` for the values to use.
        amplifiers: columns of each amplifier.
        gain: electrons per unit of the data.
        full: value from which a well counts as full, if none is seen to be full below it.
        response: ``(H, W)`` how much of the light each pixel records, by which the values were
            divided. A well is full by what it records.

    Returns:
        Two ``(H, W)`` Boolean maps.
    """
    good = data.abs() < math.inf  # also not for a value that is no number
    if mask is not None:
        good = good & mask
    varied = good & ~blank_pixels(data)
    if response is not None:
        data = data * response
    known = data.masked_fill(~varied, -math.inf)
    limits = torch.full((data.shape[1],), full, dtype=torch.float64)
    for first, last in amplifiers:
        limits[first:last] = full_from(known[:, first:last], gain, full)
    wells = good & (data >= _to(limits, data.device, data.dtype))
    return varied | wells, wells


def full_from(data: Tensor, gain: float, limit: float) -> float:
    """The value from which the wells of an amplifier count as full.

    The limit of a header is often too high, and an amplifier may have one of its own. Then
    the charge that ran from a star would pass for light. But wells that are full pile up at
    one value, and next to nothing lies above it.

    Args:
        data: ``(H, W)`` values, minus infinity where there is none.
        gain: electrons per unit of the data.
        limit: the value that is known, or infinity.

    Returns:
        The value at which they pile up, or ``limit`` if that is lower or if they do not.
    """
    step = max(int(math.sqrt(data.numel() / _SOME)), 1)
    some = data[::step, ::step]
    middle = some.masked_fill(some == -math.inf, math.nan).nanmedian()
    sky, top = torch.stack((middle, data.amax())).tolist()
    top = min(top, limit) - sky
    if not top * gain > _LEAST:
        return limit
    light = (data[data > sky + top / 3] - sky).sort().values
    first = torch.arange(len(light), device=light.device)
    piles = []
    for share in _WITHIN:
        last = torch.searchsorted(light, light * (1 + share), right=True)
        count = torch.where(light > max(top / 2, _LEAST / gain), last - first, 0)
        most, best = count.max(0)
        # An index that is a tensor itself would make a GPU wait.
        low, end = light.take(best), last.take(best)
        ends = torch.stack((low * (1 - 3 * share), low * (1 + share) * (1 + 3 * share)))
        below, above = torch.searchsorted(light, ends)
        near = above - below - most
        piles.append(torch.stack((low, most, near, len(light) - end)))
    for share, (low, count, near, above) in zip(
        _WITHIN, torch.stack(piles).tolist(), strict=True
    ):
        if count >= _PILED and count > _ALONE * near and count > _ON_TOP * above:
            return min(sky + low * (1 - share / 2), limit)
    return limit


def blank_pixels(data: Tensor) -> Tensor:
    """Pixels in square blocks that hold one value, as after a part of a detector has died
    or was filled with zeros, ``(H, W)`` Boolean."""
    # Each block holds four by four pixels of a coarse grid, and these seldom agree elsewhere.
    step = _BLANK // 4
    if not _alike(data[::step, ::step], 4).any():
        return torch.zeros_like(data, dtype=torch.bool)
    return _alike(data, _BLANK)


def _alike(data: Tensor, side: int) -> Tensor:
    """The pixels of all squares with this side that hold one value."""
    here = data[:-1, :-1]
    differ = here != data[1:, 1:]
    differ |= here != data[1:, :-1]
    differ |= here != data[:-1, 1:]
    first = ~_any(differ, side - 1)
    return _any(F.pad(first, (side - 1,) * 4), side)


def _any(marked: Tensor, side: int) -> Tensor:
    """Whether a pixel is marked in each of the squares with this side."""
    for axis in (0, 1):
        reach = 1
        while reach < side:  # it doubles, so that a large square takes few steps
            step = min(reach, side - reach)
            count = marked.shape[axis] - step
            marked = marked.narrow(axis, 0, count) | marked.narrow(axis, step, count)
            reach += step
    return marked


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
    cells = [cells_of(data[:, a:b], good[:, a:b]) for a, b in amplifiers]
    values = torch.cat([some.flatten(0, 1) for some in cells])
    # The sort is the only large step. What follows are many small ones on few numbers, and a
    # GPU would take longer for them.
    found = clipped(values.sort(1).values.cpu())
    levels, noises, measured = [], [], []
    sizes = [(some.shape[0], some.shape[1]) for some in cells]
    for size, own in zip(sizes, found.split([y * x for y, x in sizes], 1), strict=True):
        level, noise = own.view(2, *size)
        measured.append(bool(level.isfinite().any()))
        levels.append(filled(level, 0.0).to(data.device))
        noises.append(filled(noise, 1.0).to(data.device))
    shape = (data.shape[0], data.shape[1])
    return Background(shape, amplifiers, tuple(levels), tuple(noises), tuple(measured))


def cells_of(data: Tensor, good: Tensor, cell: int = CELL) -> Tensor:
    """Samples of every cell of one amplifier, ``(GY, GX, M)``, infinite where there is no
    value to use."""
    side = cell // _STRIDE
    sample = slice(_STRIDE // 2, None, _STRIDE)
    values = torch.where(good[sample, sample], data[sample, sample], torch.inf)
    # The last cells may hold no sample at all, yet they must cover the last pixels.
    gy, gx = (math.ceil(size / cell) for size in data.shape)
    room = (0, gx * side - values.shape[1], 0, gy * side - values.shape[0])
    values = F.pad(values, room, value=torch.inf)
    return values.view(gy, side, gx, side).permute(0, 2, 1, 3).flatten(2)


def clipped(ranked: Tensor, least: float = _ENOUGH) -> Tensor:
    """Level and noise of cells whose samples are sorted, ``(2, N)``, NaN for a cell that
    shows no sky or has less than a share of its samples. One sort serves all rounds."""
    high = torch.isfinite(ranked).sum(1)
    low = torch.zeros_like(high)
    enough = high > int(ranked.shape[1] * least)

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
    return torch.where(known, torch.stack((middle, spread)), torch.nan)


def filled(grid: Tensor, nothing: float) -> Tensor:
    """The grid without gaps, and without cells that stand out from all their neighbours.

    A cell with no value takes the mean of those around it; ``nothing`` is for a grid that
    has none at all."""
    grid = torch.nan_to_num(spread(grid), nan=nothing)
    return nine(F.pad(grid[None, None], (1,) * 4, mode="replicate")).median(-1).values


def spread(grid: Tensor, rounds: int | None = None) -> Tensor:
    """The grid with its gaps, which are NaN, filled by the mean of what lies round them, up to
    so many cells deep."""
    for _ in range(rounds or max(grid.shape)):
        if not torch.isnan(grid).any():
            break
        padded = F.pad(grid[None, None], (1,) * 4, value=torch.nan)
        grid = torch.where(torch.isnan(grid), nine(padded).nanmean(-1), grid)
    return grid


def nine(padded: Tensor) -> Tensor:
    """Every cell of a grid with a margin of one, and its eight neighbours, ``(GY, GX, 9)``."""
    return padded.unfold(2, 3, 1).unfold(3, 3, 1).flatten(-2)[0, 0]


# ------------------------------------------------------------------ FITS sections & archive variance
_SECTION_RE = re.compile(r"^\[\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\]$")
_AMPLIFIER_CARDS = ("DSEC", "TSEC", "AMPSEC")
_BIAS_CARDS = ("BIASSEC", "BSEC")


def _parse_section(section: str, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Parse an IRAF/FITS 1-indexed inclusive section string ``'[x1:x2,y1:y2]'``.

    Handles optional whitespace and reversed axis ordering (e.g. ``'[2080:33,4612:1]'``),
    returning 0-indexed half-open Python bounds ``(y0, y1, x0, x1)`` clamped to ``shape``.
    """
    if not isinstance(section, str):
        raise ValueError(f"FITS section must be a string, got {type(section).__name__}")
    m = _SECTION_RE.fullmatch(section.strip())
    if m is None:
        raise ValueError(f"invalid FITS section string: {section!r}")
    x1, x2, y1, y2 = (int(g) for g in m.groups())
    if x1 < 1 or x2 < 1 or y1 < 1 or y2 < 1:
        raise ValueError(f"FITS section indices must be >= 1, got {section!r}")
    h, w = int(shape[0]), int(shape[1])
    x0 = max(0, min(x1, x2) - 1)
    x_end = min(w, max(x1, x2))
    y0 = max(0, min(y1, y2) - 1)
    y_end = min(h, max(y1, y2))
    return y0, y_end, x0, x_end


def _is_nonempty_section(section: Any) -> bool:
    """Return True if ``section`` is a syntactically valid 1-indexed FITS section (ignoring ``[0:0,0:0]`` sentinels)."""
    if not isinstance(section, str):
        return False
    m = _SECTION_RE.fullmatch(section.strip())
    if m is None:
        return False
    return all(int(g) >= 1 for g in m.groups())


def _matching_sections(
    header: Mapping[str, Any], prefixes: tuple[str, ...]
) -> list[str]:
    found: list[tuple[str, str]] = []
    for k, v in header.items():
        ku = str(k).strip().upper()
        if any(ku == p or ku.startswith(p) for p in prefixes) and _is_nonempty_section(
            v
        ):
            found.append((ku, str(v)))
    found.sort(key=lambda item: item[0])
    return [v for _, v in found]


def illuminated_mask(
    shape: tuple[int, int],
    header: Mapping[str, Any] | None = None,
    *,
    section: str | Sequence[str] | None = None,
    margin: int = 0,
    device: torch.device | str | None = None,
) -> Tensor:
    """Boolean ``(H, W)`` mask of illuminated detector pixels from header data/overscan sections.

    Pixels outside the illuminated data section(s) (``DATASEC``/``TRIMSEC`` or amplifier
    ``DSEC*``/``TSEC*``), inside any ``BIASSEC``/``BSEC*`` overscan region, or within
    ``margin`` pixels of an unilluminated boundary are set to ``False`` so matched filters
    never convolve overscan steps.

    When ``header`` contains no data-section cards (e.g. an already-trimmed archive image),
    the full ``(H, W)`` detector is treated as illuminated and only the ``margin`` around
    detector edges is trimmed.

    Args:
        shape: ``(H, W)`` detector image shape.
        header: optional FITS header mapping.
        section: explicit FITS section string(s) ``'[x1:x2,y1:y2]'`` overriding ``header``.
        margin: number of pixels to erode inward from every unilluminated boundary (default ``0``).
        device: target tensor device.

    Returns:
        Boolean ``(H, W)`` mask, ``True`` for illuminated pixels outside ``margin``.
    """
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"shape must be positive, got {shape}")
    if isinstance(margin, bool) or not isinstance(margin, int) or margin < 0:
        raise ValueError(f"margin must be a non-negative integer, got {margin!r}")
    dev = torch.device(device) if device is not None else torch.device("cpu")

    if section is not None:
        sec_list = [section] if isinstance(section, str) else list(section)
        if not sec_list:
            raise ValueError("section sequence must be non-empty")
        mask = torch.zeros((h, w), dtype=torch.bool, device=dev)
        for s in sec_list:
            y0, y1, x0, x1 = _parse_section(s, (h, w))
            if y1 > y0 and x1 > x0:
                mask[y0:y1, x0:x1] = True
    elif header is not None:
        upper = {str(k).strip().upper(): v for k, v in header.items()}
        primary_boxes: list[tuple[int, int, int, int]] = []
        for key in ("DATASEC", "TRIMSEC"):
            val = upper.get(key)
            if _is_nonempty_section(val):
                primary_boxes.append(_parse_section(str(val), (h, w)))
        if primary_boxes:
            y0 = max(b[0] for b in primary_boxes)
            y1 = min(b[1] for b in primary_boxes)
            x0 = max(b[2] for b in primary_boxes)
            x1 = min(b[3] for b in primary_boxes)
            mask = torch.zeros((h, w), dtype=torch.bool, device=dev)
            if y1 > y0 and x1 > x0:
                mask[y0:y1, x0:x1] = True
        else:
            amp_secs = _matching_sections(upper, ("DSEC", "TSEC"))
            if amp_secs:
                mask = torch.zeros((h, w), dtype=torch.bool, device=dev)
                for s in amp_secs:
                    y0, y1, x0, x1 = _parse_section(s, (h, w))
                    if y1 > y0 and x1 > x0:
                        mask[y0:y1, x0:x1] = True
            else:
                mask = torch.ones((h, w), dtype=torch.bool, device=dev)
        for bsec in _matching_sections(upper, _BIAS_CARDS):
            by0, by1, bx0, bx1 = _parse_section(bsec, (h, w))
            if by1 > by0 and bx1 > bx0:
                mask[by0:by1, bx0:bx1] = False
    else:
        mask = torch.ones((h, w), dtype=torch.bool, device=dev)

    if margin > 0:
        # Exact O(H * W) separable Chebyshev box erosion via 1D prefix sums: a pixel stays
        # True iff every pixel within Chebyshev distance `margin` (treating out-of-bounds as
        # False) is True. Bit-exact to 2D (2*margin+1)^2 box erosion in O(1) ops per pixel.
        k = 2 * margin + 1
        bad_h = F.pad((~mask).to(torch.int32), (margin, margin), value=1)
        cs_h = F.pad(bad_h.cumsum(dim=1), (1, 0), value=0)
        ok_h = (cs_h[:, k:] - cs_h[:, :-k]) == 0
        bad_v = F.pad((~ok_h).to(torch.int32), (0, 0, margin, margin), value=1)
        cs_v = F.pad(bad_v.cumsum(dim=0), (0, 0, 1, 0), value=0)
        mask = (cs_v[k:, :] - cs_v[:-k, :]) == 0
    return mask


def _amplifiers_from_header(
    shape: tuple[int, int],
    header: Mapping[str, Any] | None = None,
    *,
    min_width: int = 32,
) -> Amplifiers:
    """Infer contiguous column spans ``((0, c1), (c1, c2), ..., (ck, W))`` from FITS header cards.

    Inspects amplifier data-section cards (``DSEC*``, ``TSEC*``, ``AMPSEC*``) or ``NAMPS``
    without hard-coding ``w // 2``. Falls back cleanly to ``((0, W),)`` when single-amplifier
    or when cards do not define clean column-split amplifiers of at least ``min_width`` columns.
    """
    h, w = int(shape[0]), int(shape[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"shape must be positive, got {shape}")
    if header is None:
        return ((0, w),)

    upper = {str(k).strip().upper(): v for k, v in header.items()}
    # Check amplifier data sections first (e.g. MegaCam DSECA / DSECB)
    for prefix in _AMPLIFIER_CARDS:
        secs = _matching_sections(upper, (prefix,))
        if len(secs) >= 2:
            boxes = [_parse_section(s, (h, w)) for s in secs]
            # Collect unique column intervals (handling vertical splits with shared x-range)
            x_ranges = sorted({(b[2], b[3]) for b in boxes if b[3] > b[2]})
            if len(x_ranges) >= 2:
                # Build contiguous column boundaries across [0, W] using midpoints between
                # adjacent amplifier data sections (assigning any left/right overscan to its amp)
                boundaries = [0]
                valid = True
                for i in range(len(x_ranges) - 1):
                    left_end = x_ranges[i][1]
                    right_start = x_ranges[i + 1][0]
                    if right_start < left_end - 1:
                        valid = False
                        break
                    split = (left_end + right_start) // 2
                    if split - boundaries[-1] < min_width:
                        valid = False
                        break
                    boundaries.append(split)
                boundaries.append(w)
                if valid and boundaries[-1] - boundaries[-2] >= min_width:
                    return tuple(
                        (boundaries[i], boundaries[i + 1])
                        for i in range(len(boundaries) - 1)
                    )

    # Check explicit NAMPS card when all amplifiers share the detector width equally
    namps_raw = upper.get("NAMPS")
    if namps_raw is not None:
        try:
            namps = int(namps_raw)
        except (TypeError, ValueError):
            namps = 1
        if namps >= 2 and w % namps == 0 and (w // namps) >= min_width:
            step = w // namps
            return tuple((i * step, (i + 1) * step) for i in range(namps))

    return ((0, w),)


def _clipped_variance_cells(ranked: Tensor) -> Tensor:
    """Asymmetric upper-clipped median of per-cell archive variance samples ``(N, M)``.

    Uses lower-tail spread ``med - q16`` (and falls back to upper-tail spread ``q84 - med``
    when the lower half is flat, e.g. clamped background variance) so positive source Poisson
    spikes are clipped away without biasing the sky variance estimate.
    """
    high = torch.isfinite(ranked).sum(1)
    low = torch.zeros_like(high)
    enough = high > int(ranked.shape[1] * _ENOUGH)

    def quantile(share: float) -> Tensor:
        place = low + (high - low - 1).clamp_min(0) * share
        return ranked.gather(1, place.long()[:, None])[:, 0]

    def rank(value: Tensor) -> Tensor:
        return torch.searchsorted(ranked, value[:, None])[:, 0]

    for _ in range(_ROUNDS):
        middle = quantile(0.5)
        spread_lo = (middle - quantile(_ONE_BELOW)).clamp_min(0.0)
        spread_hi = (quantile(1.0 - _ONE_BELOW) - middle).clamp_min(0.0)
        spread = torch.where(spread_lo > 0.0, spread_lo, spread_hi)
        has_sp = spread > 0.0
        upper = torch.where(
            has_sp, middle + _ABOVE * spread, torch.full_like(middle, torch.inf)
        )
        lower = torch.where(
            has_sp, middle - _BELOW * spread, torch.full_like(middle, -torch.inf)
        )
        high = torch.minimum(high, rank(upper)).clamp_min(1)
        low = torch.minimum(rank(lower), high - 1)

    middle = quantile(0.5)
    known = enough & torch.isfinite(middle) & (middle > 0.0)
    return torch.where(known, middle, torch.nan)


def background_variance(
    variance: Tensor,
    *,
    mask: Tensor | None = None,
    amplifiers: Amplifiers | None = None,
    cell: int = CELL,
    stride: int = 2,
    smooth: bool = True,
) -> Tensor:
    """Reconstruct smooth background + readout variance from an archive ``VARIANCE`` plane.

    Pre-calibrated survey archives (Rubin/LSST, Euclid, HSC, JWST) include each pixel's own
    source Poisson counts in ``VARIANCE`` alongside the sky background and detector read noise.
    Using that total variance directly leaks source flux into matched-filter denominators and
    biases photometry. This helper estimates the smooth background + read-noise variance per
    amplifier in ``cell x cell`` blocks via asymmetric upper-clipped medians (rejecting
    bright-star Poisson spikes) followed by 3x3 cell-median regularization and smooth
    per-amplifier interpolation.

    Args:
        variance: ``(H, W)`` archive variance map (floating-point).
        mask: optional ``(H, W)`` Boolean, ``True`` for usable pixels.
        amplifiers: optional column spans per amplifier (defaults to ``((0, W),)``).
        cell: cell side in pixels (automatically clamped if image/amplifier is smaller).
        stride: subsampling stride within each cell (``1`` or ``2``).
        smooth: if ``True`` (default), bilinearly interpolate cell medians within each
            amplifier; otherwise use nearest-cell values.

    Returns:
        ``(H, W)`` smooth background + read-noise variance matching ``variance.dtype`` and device.
    """
    if variance.ndim != 2 or not variance.is_floating_point():
        raise ValueError("variance must be a 2D floating-point tensor")
    if mask is not None:
        if mask.shape != variance.shape:
            raise ValueError("mask must match variance shape")
        if mask.dtype != torch.bool:
            raise TypeError("mask must be Boolean, True for usable pixels")
    if cell < 8:
        raise ValueError("cell must be at least 8")
    if stride < 1:
        raise ValueError("stride must be a positive integer")

    h, w = int(variance.shape[0]), int(variance.shape[1])
    amps = ((0, w),) if amplifiers is None else amplifiers
    good = torch.isfinite(variance) & (variance > 0)
    if mask is not None:
        good = good & mask

    var32 = variance.to(torch.float32)
    fallback_val = float(var32[good].median().item()) if bool(good.any()) else 1.0

    eff_cell = min(int(cell), h, min(last - first for first, last in amps))
    eff_stride = min(int(stride), max(1, eff_cell // 4))
    # Ensure cell is an integer multiple of stride so block reshaping is exact
    eff_cell = max(eff_stride, (eff_cell // eff_stride) * eff_stride)
    side = eff_cell // eff_stride
    sample = slice(eff_stride // 2, None, eff_stride)

    grids: list[Tensor] = []
    for first, last in amps:
        sub_v = var32[:, first:last]
        sub_g = good[:, first:last]
        vals = torch.where(sub_g[sample, sample], sub_v[sample, sample], torch.inf)
        gy = max(1, math.ceil(sub_v.shape[0] / eff_cell))
        gx = max(1, math.ceil(sub_v.shape[1] / eff_cell))
        room = (0, gx * side - vals.shape[1], 0, gy * side - vals.shape[0])
        vals = F.pad(vals, room, value=torch.inf)
        cells = vals.view(gy, side, gx, side).permute(0, 2, 1, 3).flatten(2)
        ranked = cells.flatten(0, 1).sort(1).values.cpu()
        meds = _clipped_variance_cells(ranked).view(gy, gx)
        grid = filled(meds, fallback_val).clamp_min(1e-12).to(variance.device)
        grids.append(grid)

    parts: list[Tensor] = []
    for (first, last), grid in zip(amps, grids, strict=True):
        size = (grid.shape[0] * eff_cell, grid.shape[1] * eff_cell)
        if smooth:
            full = F.interpolate(
                grid[None, None], size=size, mode="bilinear", align_corners=False
            )
        else:
            full = F.interpolate(grid[None, None], size=size, mode="nearest")
        parts.append(full[0, 0, :h, : last - first])

    out = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0].contiguous()
    return out.to(dtype=variance.dtype)
