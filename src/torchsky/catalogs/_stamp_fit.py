"""Normal equations of overlapping source stamps on native exposures.

Every fit of a known catalogue (forced photometry, parametric and morphological
deblending) reduces to sums over pixels of products of a few small images. This
module holds those images as stamps and adds up their products tile by tile, so a
blend costs memory for the pixels that each source touches, not for a dense design
matrix. Linear systems are solved in units of each parameter's own standard error:
no tolerance depends on the flux unit.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..device import _to
from ..map.field.observation_ops import observation_support_mask
from ..map.field.types import FieldObservation
from ..scene._profiles import Window
from ..scene.sources import SourceCatalogScene, _Projection

_TILE = 64  # pixels on a side; blends larger than twice this are summed in tiles


@dataclass(frozen=True)
class ExposureData:
    """One exposure ready for a fit: data, inverse variance and spectral weights."""

    observation: FieldObservation
    data: Tensor
    weight: Tensor  # zero wherever the pixel is not used
    valid: Tensor
    offsets: Tensor  # coefficient offsets that this band depends on
    response: Tensor  # d flux(band) / d coefficient at those offsets


def prepare_exposures(
    scene: SourceCatalogScene, observations: Sequence[FieldObservation]
) -> tuple[ExposureData, ...]:
    prepared = []
    for observation in observations:
        data = observation.image.to(dtype=scene.dtype)
        valid = observation_support_mask(observation).to(device=scene.device)
        weight = (
            valid.to(dtype=scene.dtype)
            if observation.weight is None
            else torch.where(
                valid,
                observation.weight.to(dtype=scene.dtype),
                torch.zeros((), dtype=scene.dtype, device=scene.device),
            )
        )
        response = scene.spectral_weights(observation.band_name).to(dtype=scene.dtype)
        offsets = torch.nonzero(response, as_tuple=False).flatten()
        prepared.append(
            ExposureData(observation, data, weight, valid, offsets, response[offsets])
        )
    return tuple(prepared)


@dataclass(frozen=True)
class Column:
    """An image on a window, and how it enters the parameters of a linear fit."""

    source: int
    window: Window
    image: Tensor
    rows: Tensor  # parameters that scale this image
    scale: Tensor  # and by how much


@dataclass(frozen=True)
class Patch:
    """Pixels of one exposure that a blend is fitted to."""

    exposure: ExposureData
    region: Window
    covered: Tensor  # bool, over the region: pixels the blend's model describes
    used: Tensor  # those of them that hold valid data
    data: Tensor  # over the region
    background: Tensor  # (terms, height, width)

    def tiles(self) -> Iterator[Window]:
        y0, y1, x0, x1 = self.region
        step_y = y1 - y0 if y1 - y0 <= 2 * _TILE else _TILE
        step_x = x1 - x0 if x1 - x0 <= 2 * _TILE else _TILE
        for top in range(y0, y1, step_y):
            for left in range(x0, x1, step_x):
                yield top, min(top + step_y, y1), left, min(left + step_x, x1)


def make_patch(
    exposure: ExposureData,
    windows: Sequence[Window],
    background: str,
    *,
    data: Tensor | None = None,
) -> Patch:
    """The pixels covered by ``windows``.

    Pixels of the bounding box that no window covers are left out: they may hold
    the light of a source that belongs to another blend.
    """
    y0 = min(window[0] for window in windows)
    y1 = max(window[1] for window in windows)
    x0 = min(window[2] for window in windows)
    x1 = max(window[3] for window in windows)
    valid = exposure.valid[y0:y1, x0:x1]
    covered = torch.zeros_like(valid)
    for top, bottom, left, right in windows:
        covered[top - y0 : bottom - y0, left - x0 : right - x0] = True
    return Patch(
        exposure,
        (y0, y1, x0, x1),
        covered,
        valid & covered,
        (exposure.data if data is None else data)[y0:y1, x0:x1],
        background_columns(
            background,
            (y1 - y0, x1 - x0),
            dtype=exposure.data.dtype,
            device=exposure.data.device,
        ),
    )


def background_columns(
    model: str,
    shape: tuple[int, int],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    height, width = shape
    if model == "none":
        return torch.empty((0, height, width), dtype=dtype, device=device)
    constant = torch.ones((height, width), dtype=dtype, device=device)
    if model == "constant":
        return constant[None]
    if model != "planar":
        raise ValueError("background must be 'none', 'constant', or 'planar'")
    y = torch.linspace(-1.0, 1.0, height, dtype=dtype, device=device)
    x = torch.linspace(-1.0, 1.0, width, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((constant, xx, yy))


def _tile_values(
    patch: Patch, columns: Sequence[Column], tile: Window
) -> tuple[list[int], Tensor, Tensor, Tensor]:
    """Columns that touch a tile, their values, and data and weight, at used pixels."""
    y0, y1, x0, x1 = tile
    ry, rx = patch.region[0], patch.region[2]
    inner = (slice(y0 - ry, y1 - ry), slice(x0 - rx, x1 - rx))
    used = patch.used[inner]
    members, images = [], []
    for position, column in enumerate(columns):
        top, bottom, left, right = column.window
        if (top, bottom, left, right) == tile:
            members.append(position)
            images.append(column.image)
            continue
        a, b, c, d = max(top, y0), min(bottom, y1), max(left, x0), min(right, x1)
        if a >= b or c >= d:
            continue
        members.append(position)
        image = column.image.new_zeros((y1 - y0, x1 - x0))
        image[a - y0 : b - y0, c - x0 : d - x0] = column.image[
            a - top : b - top, c - left : d - left
        ]
        images.append(image)
    stack = (
        torch.stack(images) if images else patch.data.new_empty((0, y1 - y0, x1 - x0))
    )
    stack = torch.cat(
        (stack.to(dtype=patch.data.dtype), patch.background[(slice(None), *inner)])
    )
    weight = patch.exposure.weight[y0:y1, x0:x1][used]
    return members, stack[:, used], patch.data[inner][used], weight


def normal_equations(
    patches: Sequence[Patch],
    columns: Sequence[Sequence[Column]],
    background_starts: Sequence[int],
    count: int,
    like: Tensor,
) -> tuple[Tensor, Tensor]:
    """``A^T W A`` and ``A^T W y`` summed over the used pixels of all patches."""
    information = like.new_zeros((count, count))
    rhs = like.new_zeros(count)
    for patch, own, start in zip(patches, columns, background_starts, strict=True):
        terms = int(patch.background.shape[0])
        background_rows = torch.arange(start, start + terms, device=like.device)
        for tile in patch.tiles():
            members, values, data, weight = _tile_values(patch, own, tile)
            if values.shape[0] == 0 or data.numel() == 0:
                continue
            rows = [own[position].rows for position in members]
            owner = torch.repeat_interleave(
                torch.arange(len(members) + terms, device=like.device),
                torch.tensor(
                    [int(row.numel()) for row in rows] + [1] * terms,
                    device=like.device,
                ),
            )
            row = torch.cat((*rows, background_rows))
            scale = torch.cat(
                (
                    *(own[position].scale for position in members),
                    like.new_ones(terms),
                )
            )
            weighted = values * weight
            gram = weighted @ values.T
            block = gram[owner[:, None], owner[None, :]] * scale[:, None] * scale
            information = information.index_put(
                (row[:, None], row[None, :]), block, accumulate=True
            )
            rhs = rhs.index_put(
                (row,), (weighted @ data)[owner] * scale, accumulate=True
            )
    return information, rhs


def right_hand_side(
    patches: Sequence[Patch],
    columns: Sequence[Sequence[Column]],
    background_starts: Sequence[int],
    count: int,
    like: Tensor,
) -> Tensor:
    """``A^T W y`` alone, for the same model on other data."""
    rhs = like.new_zeros(count)
    for patch, own, start in zip(patches, columns, background_starts, strict=True):
        ry, _, rx, _ = patch.region
        y0, y1, x0, x1 = patch.region
        weighted = torch.where(
            patch.used,
            patch.data * patch.exposure.weight[y0:y1, x0:x1],
            torch.zeros((), dtype=patch.data.dtype, device=patch.data.device),
        )
        rows, values = [], []
        for column in own:
            top, bottom, left, right = column.window
            piece = weighted[top - ry : bottom - ry, left - rx : right - rx]
            rows.append(column.rows)
            values.append((piece * column.image).sum() * column.scale)
        terms = int(patch.background.shape[0])
        if terms:
            rows.append(torch.arange(start, start + terms, device=like.device))
            values.append((patch.background * weighted).sum(dim=(1, 2)))
        if rows:
            rhs = rhs.index_put((torch.cat(rows),), torch.cat(values), accumulate=True)
    return rhs


def source_light(patch: Patch, columns: Sequence[Column], solution: Tensor) -> Tensor:
    """Model image of the sources of a blend, without background, on its region."""
    y0, _, x0, _ = patch.region
    image = torch.zeros_like(patch.data)
    for column in columns:
        top, bottom, left, right = column.window
        flux = (solution[column.rows] * column.scale).sum()
        image[top - y0 : bottom - y0, left - x0 : right - x0] += flux * column.image
    return image


def chi_square(
    patches: Sequence[Patch],
    columns: Sequence[Sequence[Column]],
    background_starts: Sequence[int],
    solution: Tensor,
) -> Tensor:
    """Weighted sum of squared residuals over the used pixels of all patches."""
    total = solution.new_zeros(())
    values = torch.nan_to_num(solution, nan=0.0)
    for patch, own, start in zip(patches, columns, background_starts, strict=True):
        terms = int(patch.background.shape[0])
        amplitude = [(values[column.rows] * column.scale).sum()[None] for column in own]
        for tile in patch.tiles():
            members, stack, data, weight = _tile_values(patch, own, tile)
            if data.numel() == 0:
                continue
            level = torch.cat(
                [amplitude[position] for position in members]
                + [values[start : start + terms]]
            )
            total = total + (weight * (data - level @ stack).square()).sum()
    return total


def source_columns(
    scene: SourceCatalogScene,
    projection: _Projection,
    exposure: ExposureData,
    members: Sequence[int],
    first_parameter: dict[int, int],
    *,
    chunk_size: int | None,
    region: Window | None = None,
) -> list[Column]:
    """One column per member that reaches the exposure, or a ``region`` of it.

    ``first_parameter`` is the position of a member's first coefficient in the fit.
    """
    columns = []
    for index in members:
        window = projection.windows[projection.row[index]]
        if window is not None and region is not None:
            window = (
                max(window[0], region[0]),
                min(window[1], region[1]),
                max(window[2], region[2]),
                min(window[3], region[3]),
            )
        if window is None or window[0] >= window[1] or window[2] >= window[3]:
            continue
        image = scene._render(index, projection, window, chunk_size=chunk_size)
        columns.append(
            Column(
                index,
                window,
                image.to(dtype=exposure.data.dtype),
                exposure.offsets + first_parameter[index],
                exposure.response,
            )
        )
    return columns


# --------------------------------------------------------------- linear algebra
def _decomposable(matrix: Tensor) -> Tensor:
    symmetric = 0.5 * (matrix + matrix.T)
    return symmetric.to("cpu") if symmetric.device.type == "mps" else symmetric


@dataclass(frozen=True)
class ScaledSystem:
    """Normal equations in units of each parameter's own standard error.

    ``matrix`` has a unit diagonal, except for a zero row and column where the data
    say nothing about a parameter; ``scale`` is the inverse standard error.
    """

    matrix: Tensor
    rhs: Tensor
    scale: Tensor
    informative: Tensor

    @classmethod
    def build(cls, information: Tensor, rhs: Tensor) -> ScaledSystem:
        diagonal = torch.diagonal(information)
        informative = diagonal > torch.finfo(information.dtype).tiny
        scale = torch.sqrt(
            torch.where(informative, diagonal, torch.ones_like(diagonal))
        )
        keep = informative.to(dtype=information.dtype)
        matrix = information / scale[:, None] / scale[None, :]
        return cls(
            matrix * keep[:, None] * keep, rhs / scale * keep, scale, informative
        )


def rank_analysis(
    matrix: Tensor, *, rank_rtol: float | None = None, rank_atol: float = 0.0
) -> tuple[Tensor, Tensor, int]:
    """Eigenvalues of a scaled system, the smallest one that counts, and the rank."""
    if matrix.numel() == 0:
        return matrix.new_empty((0,)), matrix.new_zeros(()), 0
    eigenvalues = _to(
        torch.linalg.eigvalsh(_decomposable(matrix)), matrix.device, matrix.dtype
    )
    relative = (
        10.0 * matrix.shape[0] * torch.finfo(matrix.dtype).eps
        if rank_rtol is None
        else float(rank_rtol)
    )
    cutoff = eigenvalues.abs().max() * relative + float(rank_atol)
    return eigenvalues, cutoff, int((eigenvalues > cutoff).sum().item())


def unidentified(matrix: Tensor, cutoff: Tensor) -> Tensor:
    """Parameters that take part in a combination the data do not constrain."""
    if matrix.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=matrix.device)
    values, vectors = torch.linalg.eigh(_decomposable(matrix.detach()))
    null = vectors[:, values <= _to(cutoff.detach(), values.device, values.dtype)]
    if null.shape[1] == 0:
        return torch.zeros(matrix.shape[0], dtype=torch.bool, device=matrix.device)
    involved = null.abs().amax(dim=1) > math.sqrt(torch.finfo(matrix.dtype).eps)
    return involved.to(device=matrix.device)


def _well_conditioned_factor(matrix: Tensor) -> Tensor | None:
    """Cholesky factor, or ``None`` when some combination is not constrained."""
    factor, info = torch.linalg.cholesky_ex(matrix)
    floor = 10.0 * matrix.shape[0] * torch.finfo(matrix.dtype).eps
    if int(info) != 0 or float(torch.diagonal(factor).square().min()) <= floor:
        return None
    return factor


def solve(matrix: Tensor, rhs: Tensor) -> tuple[Tensor, int]:
    """Least-norm solution of a scaled symmetric system, and its rank."""
    if rhs.numel() == 0:
        return rhs, 0
    system = _decomposable(matrix)
    target = rhs.to(device=system.device)
    factor = _well_conditioned_factor(system)
    if factor is not None:
        solution = torch.cholesky_solve(target[:, None], factor)[:, 0]
        return solution.to(device=rhs.device), int(rhs.numel())
    with torch.no_grad():
        values, vectors = torch.linalg.eigh(system.detach())
        cutoff = 10.0 * rhs.numel() * torch.finfo(rhs.dtype).eps * values.abs().max()
        keep = values > cutoff
        vectors = vectors[:, keep]
        inverse = (vectors / values[keep]) @ vectors.T
        start = inverse @ target
    # One refinement step. It leaves the value as it is and gives it the derivative
    # of a pseudo-inverse of constant rank, without differentiating eigenvectors,
    # which is undefined for repeated eigenvalues.
    solution = start + inverse @ (target - system @ start)
    return solution.to(device=rhs.device), int(keep.sum().item())


def solve_signed(system: ScaledSystem) -> tuple[Tensor, Tensor, int]:
    """Solution (NaN where there is no information), active parameters and rank."""
    active = torch.nonzero(system.informative, as_tuple=False).flatten()
    solution = torch.full_like(system.rhs, float("nan"))
    if active.numel() == 0:
        return solution, active, 0
    solved, rank = solve(
        system.matrix[active[:, None], active[None, :]], system.rhs[active]
    )
    solution = solution.index_put((active,), solved / system.scale[active])
    return solution, active, rank


def solve_nonnegative(
    system: ScaledSystem, constrained: Tensor, *, max_iterations: int
) -> tuple[Tensor, Tensor, int, bool, int]:
    """Least squares with ``constrained`` parameters kept at zero or above.

    Returns the solution, the active parameters, their rank, whether the
    optimality conditions hold, and the number of systems solved.
    """
    matrix, rhs = system.matrix.detach(), system.rhs.detach()
    free = system.informative & ~constrained
    bounded = system.informative & constrained
    passive, converged, iterations = _block_pivoting(
        matrix, rhs, free, bounded, max_iterations
    )
    if passive is None:
        passive, converged, iterations = _active_set(
            matrix, rhs, free, bounded, max_iterations
        )
    active = torch.nonzero(passive, as_tuple=False).flatten()
    solution = torch.zeros_like(system.rhs)
    solution = torch.where(
        system.informative, solution, torch.full_like(solution, float("nan"))
    )
    if active.numel() == 0:
        return solution, active, 0, converged, iterations
    solved, rank = solve(
        system.matrix[active[:, None], active[None, :]], system.rhs[active]
    )
    solved = torch.where(constrained[active], solved.clamp_min(0.0), solved)
    solution = solution.index_put((active,), solved / system.scale[active])
    return solution, active, rank, converged, iterations


def _gradient_floor(matrix: Tensor, rhs: Tensor) -> float:
    """Rounding error of ``rhs - matrix @ x`` in a scaled system."""
    size = max(int(rhs.numel()), 1)
    return 10.0 * size * torch.finfo(rhs.dtype).eps * float(rhs.abs().max())


def _block_pivoting(
    matrix: Tensor, rhs: Tensor, free: Tensor, bounded: Tensor, max_iterations: int
) -> tuple[Tensor | None, bool, int]:
    """Block principal pivoting (Portugal, Judice & Vicente 1994).

    Exchanges every variable of the wrong sign at once and falls back to one at a
    time when that stops helping, which ends in a finite number of steps for a
    positive definite system. ``None`` means that the system is not.
    """
    if not bool(bounded.any()):
        return free.clone(), True, 1
    matrix = _decomposable(matrix)
    rhs, free, bounded = (value.to(matrix.device) for value in (rhs, free, bounded))
    floor = _gradient_floor(matrix, rhs)
    passive = free | bounded
    fewest, patience = int(rhs.numel()) + 1, 3
    for iteration in range(1, max_iterations + 1):
        rows = torch.nonzero(passive, as_tuple=False).flatten()
        value = torch.zeros_like(rhs)
        if rows.numel():
            factor, info = torch.linalg.cholesky_ex(matrix[rows[:, None], rows])
            narrow = torch.diagonal(factor).square().min()
            if (
                int(info) != 0
                or float(narrow) <= 10.0 * rhs.numel() * torch.finfo(rhs.dtype).eps
            ):
                return None, False, 0
            value[rows] = torch.cholesky_solve(rhs[rows, None], factor)[:, 0]
        gradient = rhs - matrix @ value
        wrong = bounded & torch.where(passive, value < 0, gradient > floor)
        count = int(wrong.sum())
        if count == 0:
            return passive, True, iteration
        if count < fewest:
            fewest, patience = count, 3
        elif patience > 0:
            patience -= 1
        else:
            last = torch.nonzero(wrong, as_tuple=False)[-1]
            wrong = torch.zeros_like(wrong)
            wrong[last] = True
        passive = passive ^ wrong
    return None, False, 0


def _active_set(
    matrix: Tensor, rhs: Tensor, free: Tensor, bounded: Tensor, max_iterations: int
) -> tuple[Tensor, bool, int]:
    """Lawson-Hanson active set, for systems with sources that coincide."""
    floor = _gradient_floor(matrix, rhs)
    passive = free.clone()

    def solve_passive() -> Tensor:
        rows = torch.nonzero(passive, as_tuple=False).flatten()
        value = torch.zeros_like(rhs)
        if rows.numel():
            value[rows] = solve(matrix[rows[:, None], rows], rhs[rows])[0]
        return value

    solution = solve_passive()
    for iteration in range(1, max_iterations + 1):
        gradient = rhs - matrix @ solution
        eligible = bounded & ~passive & (gradient > floor)
        if not bool(eligible.any()):
            return passive, True, iteration
        entering = int(
            torch.argmax(torch.where(eligible, gradient, torch.zeros_like(gradient)))
        )
        passive[entering] = True
        while True:
            trial = solve_passive()
            blocking = passive & bounded & (trial <= 0)
            if not bool(blocking.any()):
                solution = trial
                break
            ratio = torch.where(
                blocking,
                solution / (solution - trial).clamp_min(torch.finfo(rhs.dtype).tiny),
                torch.full_like(rhs, float("inf")),
            )
            step = ratio.min()
            solution = solution + step * (trial - solution)
            leaving = blocking & ((ratio <= step) | (solution <= 0))
            passive &= ~leaving
            solution = torch.where(leaving, torch.zeros_like(solution), solution)
    return passive, False, max_iterations


def pseudo_inverse(matrix: Tensor) -> Tensor:
    """Inverse of a scaled symmetric system on the space that the data constrain."""
    _, cutoff, rank = rank_analysis(matrix)
    analysis = _decomposable(matrix)
    inverse = (
        torch.linalg.inv(analysis)
        if rank == matrix.shape[0]
        else torch.linalg.pinv(analysis, atol=float(cutoff), rtol=0.0, hermitian=True)
    )
    return _to(0.5 * (inverse + inverse.T), matrix.device, matrix.dtype)


def covariance_block(system: ScaledSystem, active: Tensor, wanted: Tensor) -> Tensor:
    """Covariance of the ``wanted`` parameters given the ``active`` ones.

    Rows and columns of parameters that the data cannot separate are NaN.
    """
    block = system.matrix[active[:, None], active[None, :]]
    _, cutoff, rank = rank_analysis(block)
    scale = system.scale[active]
    inverse = pseudo_inverse(block) / scale[:, None] / scale[None, :]
    if rank < active.numel():
        undefined = unidentified(block, cutoff)
        bad = undefined[:, None] | undefined[None, :]
        inverse = torch.where(bad, torch.full_like(inverse, float("nan")), inverse)
    position = torch.searchsorted(active, wanted)
    return inverse[position[:, None], position[None, :]]


__all__ = [
    "Column",
    "ExposureData",
    "Patch",
    "ScaledSystem",
    "background_columns",
    "chi_square",
    "covariance_block",
    "make_patch",
    "normal_equations",
    "prepare_exposures",
    "pseudo_inverse",
    "rank_analysis",
    "right_hand_side",
    "solve",
    "solve_nonnegative",
    "solve_signed",
    "source_columns",
    "source_light",
    "unidentified",
]
