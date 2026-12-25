"""Block-sparse fixed-template forced photometry for known source catalogs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from typing import Literal

import torch
from torch import Tensor

from ..device import _to
from ..map.field.observation_ops import observation_support_mask
from ..map.field.types import FieldObservation
from ..scene.sources import SourceCatalogScene, _Projection
from ..sphere.moc import MOC
from ..wcs.core import _sky_wcs
from ._stamp_fit import (
    Column,
    ExposureData,
    Patch,
    ScaledSystem,
    covariance_block,
    make_patch,
    normal_equations,
    prepare_exposures,
    rank_analysis,
    right_hand_side,
    solve_nonnegative,
    solve_signed,
    source_columns,
    source_light,
    unidentified,
)
from ._pairs import connected_components
from .catalog import Catalog


PhotometrySolver = Literal["signed", "nnls"]
BackgroundModel = Literal["none", "constant", "planar"]

_PAIR_CHUNK = 4_000_000  # candidate pairs held at once while grouping
# Neighbouring blends exchange their light until no parameter moves by more than
# this many of its standard errors.
_SWEEP_TOLERANCE = 1.0e-3
_MAX_SWEEPS = 50


@dataclass(frozen=True)
class SourceGrouping:
    source_exposures: tuple[Tensor, ...]
    exposure_sources: tuple[Tensor, ...]
    blend_groups: tuple[Tensor, ...]
    group_exposures: tuple[Tensor, ...]
    observation_footprints: tuple[MOC, ...]


@dataclass(frozen=True)
class BlendFitDiagnostics:
    group_index: int
    source_indices: Tensor
    exposure_indices: Tensor
    parameter_indices: Tensor
    active_parameter_indices: Tensor
    data_rank: int
    active_rank: int
    parameter_count: int
    active_parameter_count: int
    condition_number: float
    rank_cutoff: Tensor
    information_eigenvalues: Tensor
    gauge_parameter_indices: Tensor
    solver: PhotometrySolver
    converged: bool
    iterations: int

    @property
    def rank_deficient(self) -> bool:
        return self.data_rank < self.parameter_count

    @property
    def gauge_detected(self) -> bool:
        return bool(self.gauge_parameter_indices.numel())


@dataclass(frozen=True)
class BlockSparseCovariance:
    parameter_count: int
    parameter_indices: tuple[Tensor, ...]
    blocks: tuple[Tensor, ...]
    constrained: bool

    def __post_init__(self) -> None:
        if self.parameter_count < 0:
            raise ValueError("parameter_count must be non-negative")
        if len(self.parameter_indices) != len(self.blocks):
            raise ValueError("covariance indices and blocks must align")
        for indices, block in zip(self.parameter_indices, self.blocks, strict=True):
            if indices.dtype != torch.int64 or indices.ndim != 1:
                raise TypeError(
                    "covariance parameter indices must be one-dimensional int64 tensors"
                )
            if block.shape != (indices.numel(), indices.numel()):
                raise ValueError(
                    "each covariance block must match its parameter indices"
                )

    @property
    def device(self) -> torch.device:
        if self.blocks:
            return self.blocks[0].device
        if self.parameter_indices:
            return self.parameter_indices[0].device
        return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        return self.blocks[0].dtype if self.blocks else torch.get_default_dtype()

    def diagonal(self) -> Tensor:
        diagonal = torch.full(
            (self.parameter_count,),
            float("nan"),
            dtype=self.dtype,
            device=self.device,
        )
        for indices, block in zip(self.parameter_indices, self.blocks, strict=True):
            diagonal[indices] = torch.diagonal(block)
        return diagonal

    def apply_covariance(self, value: Tensor) -> Tensor:
        if (
            value.shape != (self.parameter_count,)
            or value.dtype != self.dtype
            or value.device != self.device
        ):
            raise ValueError(
                "covariance input must match parameter shape, dtype, and device"
            )
        output = torch.zeros_like(value)
        covered = torch.zeros(
            self.parameter_count, dtype=torch.bool, device=self.device
        )
        for indices, block in zip(self.parameter_indices, self.blocks, strict=True):
            output[indices] = block @ value[indices]
            covered[indices] = True
        if bool((value[~covered] != 0).any()):
            raise ValueError(
                "covariance is undefined for inactive or unidentifiable parameters"
            )
        return output

    def query_variance(self, query: Tensor) -> Tensor:
        return torch.sum(query * self.apply_covariance(query))

    def to_dense(self) -> Tensor:
        dense = torch.zeros(
            (self.parameter_count, self.parameter_count),
            dtype=self.dtype,
            device=self.device,
        )
        covered = torch.zeros(
            self.parameter_count, dtype=torch.bool, device=self.device
        )
        for indices, block in zip(self.parameter_indices, self.blocks, strict=True):
            dense[indices[:, None], indices[None, :]] = block
            covered[indices] = True
        missing = torch.nonzero(~covered, as_tuple=False).flatten()
        dense[missing, missing] = float("nan")
        return dense


@dataclass(frozen=True)
class ForwardPhotometryResult:
    catalog: Catalog
    scene: SourceCatalogScene
    coefficients: Tensor
    covariance: BlockSparseCovariance
    predictions: tuple[Tensor, ...]
    residuals: tuple[Tensor, ...]
    grouping: SourceGrouping
    diagnostics: tuple[BlendFitDiagnostics, ...]
    background_coefficients: tuple[Tensor, ...]
    modelled_pixels: tuple[Tensor, ...]
    provenance: dict[str, object]

    @property
    def fluxes(self) -> Tensor:
        return self.catalog.columns["flux"]

    @property
    def flux(self) -> Tensor:
        return self.fluxes

    @property
    def flux_variance(self) -> Tensor:
        return self.catalog.columns["flux_variance"]


def _observation_footprint(
    observation: FieldObservation, *, device: torch.device, order: int
) -> MOC:
    return MOC.from_wcs(
        _sky_wcs(observation.header).to(device),
        shape=(int(observation.image.shape[0]), int(observation.image.shape[1])),
        max_order=order,
        mask=observation_support_mask(observation).to(device=device),
    )


def _touches_valid_pixel(projection: _Projection, valid: Tensor) -> Tensor:
    """Whether a component's support, grown by the PSF, holds a usable pixel."""
    height, width = (int(value) for value in valid.shape)
    total = torch.zeros((height + 1, width + 1), dtype=torch.int64)
    total[1:, 1:] = _to(valid, "cpu", torch.int32).cumsum(0).cumsum(1)
    seen = torch.tensor(
        [window is not None for window in projection.windows], dtype=torch.bool
    )
    low = torch.ceil(projection.corner - projection.extent).to(torch.int64)
    high = torch.floor(projection.corner + projection.extent).to(torch.int64) + 1
    x0, x1 = low[:, 0].clamp(0, width), high[:, 0].clamp(0, width)
    y0, y1 = low[:, 1].clamp(0, height), high[:, 1].clamp(0, height)
    count = total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]
    return seen & (x1 > x0) & (y1 > y0) & (count > 0)


def _overlapping_pairs(centre: Tensor, extent: Tensor) -> tuple[Tensor, Tensor]:
    """Pairs of ellipses with axes along the pixel grid that may overlap.

    A sweep along ``x`` inside horizontal strips: the cost follows the number of
    neighbours, not the square of the number of sources.
    """
    empty = torch.empty(0, dtype=torch.int64)
    if centre.shape[0] < 2:
        return empty, empty
    x, y = centre.unbind(1)
    reach_x, reach_y = extent.unbind(1)
    strip = max(2.0 * float(reach_y.median()), 1.0)
    first = torch.floor((y - reach_y) / strip).to(torch.int64)
    last = torch.floor((y + reach_y) / strip).to(torch.int64)
    copies = last - first + 1
    owner = torch.repeat_interleave(torch.arange(x.numel()), copies)
    start = torch.cumsum(copies, 0) - copies
    row = first[owner] + torch.arange(owner.numel()) - start[owner] - first.min()
    left = (x - reach_x) - (x - reach_x).min()
    right = (x + reach_x) - (x - reach_x).min()
    span = float(right.max()) + 1.0
    key, order = torch.sort(row.to(torch.float64) * span + left[owner])
    owner, row = owner[order], row[order]
    stop = torch.searchsorted(
        key, row.to(torch.float64) * span + right[owner], right=True
    )
    count = (stop - torch.arange(owner.numel()) - 1).clamp_min(0)
    lefts, rights = [empty], [empty]
    done = 0
    cumulative = torch.cumsum(count, 0)
    while done < owner.numel():
        before = int(cumulative[done - 1]) if done else 0
        end = int(torch.searchsorted(cumulative, before + _PAIR_CHUNK, right=True))
        end = min(max(end, done + 1), owner.numel())
        current = torch.repeat_interleave(torch.arange(done, end), count[done:end])
        offset = torch.arange(current.numel()) - (
            cumulative[current] - count[current] - before
        )
        i, j = owner[current], owner[current + 1 + offset]
        distance = ((x[i] - x[j]) / (reach_x[i] + reach_x[j])).square() + (
            (y[i] - y[j]) / (reach_y[i] + reach_y[j])
        ).square()
        keep = (i != j) & (distance <= 1.0)
        lefts.append(i[keep])
        rights.append(j[keep])
        done = end
    return torch.cat(lefts), torch.cat(rights)


def _shared_parameter_pairs(slices: Tensor) -> tuple[Tensor, Tensor]:
    """Pairs that connect components whose coefficient ranges overlap."""
    order = torch.argsort(slices[:, 0], stable=True)
    start, stop = slices[order, 0], slices[order, 1]
    furthest, holder = torch.cummax(stop, 0)
    overlap = torch.nonzero(start[1:] < furthest[:-1], as_tuple=False).flatten()
    return order[overlap + 1], order[holder[overlap]]


def build_source_groups(
    scene: SourceCatalogScene,
    observations: Sequence[FieldObservation],
    *,
    footprint_order: int | None = None,
) -> SourceGrouping:
    """Group sources that must be fitted together, and the exposures that see them.

    A source belongs to an exposure when its support, grown by the PSF halo, holds
    a usable pixel. Two sources belong to one blend when those regions overlap on
    an exposure that sees both, or when they share coefficients.
    """
    _check_observations(scene, observations)
    return _group_sources(
        scene,
        observations,
        [scene._project(item) for item in observations],
        footprint_order=footprint_order,
    )


def _check_observations(
    scene: SourceCatalogScene, observations: Sequence[FieldObservation]
) -> None:
    if not isinstance(scene, SourceCatalogScene):
        raise TypeError("scene must be a SourceCatalogScene")
    if not observations:
        raise ValueError("at least one observation is required")
    if any(not isinstance(item, FieldObservation) for item in observations):
        raise TypeError("observations must contain FieldObservation objects")
    if any(item.image.device != scene.device for item in observations):
        raise ValueError("scene and observations must share a device")


def _footprint_order(scene: SourceCatalogScene, footprint_order: int | None) -> int:
    order = scene.footprint_order if footprint_order is None else int(footprint_order)
    return min(order, 13) if scene.device.type == "mps" else order


def _group_sources(
    scene: SourceCatalogScene,
    observations: Sequence[FieldObservation],
    projections: Sequence[_Projection],
    *,
    footprint_order: int | None,
) -> SourceGrouping:
    order = _footprint_order(scene, footprint_order)
    count = scene.component_count
    seen = torch.zeros((count, len(observations)), dtype=torch.bool)
    lefts, rights = [], []
    for exposure, (observation, projection) in enumerate(
        zip(observations, projections, strict=True)
    ):
        touches = _touches_valid_pixel(
            projection, observation_support_mask(observation)
        )
        seen[:, exposure] = touches
        rows = torch.nonzero(touches, as_tuple=False).flatten()
        left, right = _overlapping_pairs(
            projection.corner[rows], projection.extent[rows]
        )
        lefts.append(rows[left])
        rights.append(rows[right])
    if count:
        left, right = _shared_parameter_pairs(scene.parameter_slices.to("cpu"))
        lefts.append(left)
        rights.append(right)
    root = connected_components(count, torch.cat(lefts), torch.cat(rights))
    members = torch.argsort(root, stable=True)
    sizes = torch.unique_consecutive(root[members], return_counts=True)[1]
    groups = torch.split(members, sizes.tolist()) if count else ()

    def rows_of(mask: Tensor) -> Tensor:
        return torch.nonzero(mask, as_tuple=False).flatten().to(scene.device)

    return SourceGrouping(
        source_exposures=tuple(rows_of(row) for row in seen),
        exposure_sources=tuple(rows_of(column) for column in seen.T),
        blend_groups=tuple(group.to(scene.device) for group in groups),
        group_exposures=tuple(rows_of(seen[group].any(dim=0)) for group in groups),
        observation_footprints=tuple(
            _observation_footprint(item, device=scene.device, order=order)
            for item in observations
        ),
    )


def _slices(window: tuple[int, int, int, int]) -> tuple[slice, slice]:
    return slice(window[0], window[1]), slice(window[2], window[3])


@dataclass(frozen=True)
class _BlendSystem:
    """Stamps and normal equations of one blend; fluxes first, then backgrounds."""

    parameters: Tensor
    exposures: tuple[int, ...]
    patches: tuple[Patch, ...]
    columns: tuple[list[Column], ...]
    starts: tuple[int, ...]
    count: int
    system: ScaledSystem

    @property
    def flux_count(self) -> int:
        return int(self.parameters.numel())

    def lights(self, solution: Tensor) -> list[Tensor]:
        filled = torch.nan_to_num(solution, nan=0.0)
        return [
            source_light(patch, own, filled)
            for patch, own in zip(self.patches, self.columns, strict=True)
        ]

    def add_light(
        self, light: list[Tensor], solution: Tensor, *, minus: Tensor | None = None
    ) -> None:
        change = torch.nan_to_num(solution, nan=0.0)
        if minus is not None:
            change = change - torch.nan_to_num(minus, nan=0.0)
        for exposure, own in zip(self.exposures, self.columns, strict=True):
            for column in own:
                flux = (change[column.rows] * column.scale).sum()
                light[exposure][_slices(column.window)] += flux * column.image


def _assemble_blend(
    scene: SourceCatalogScene,
    projections: Sequence[_Projection],
    exposures: Sequence[ExposureData],
    seen: Sequence[set[int]],
    members: list[int],
    group_exposures: list[int],
    *,
    background: BackgroundModel,
    chunk_size: int | None,
) -> _BlendSystem:
    slices = scene.parameter_slices[members].tolist()
    parameters = torch.unique(
        torch.cat([torch.arange(*row, dtype=torch.int64) for row in slices])
    )
    starts = torch.searchsorted(parameters, torch.tensor([row[0] for row in slices]))
    first_parameter = dict(zip(members, starts.tolist(), strict=True))
    used, patches, columns, background_starts = [], [], [], []
    count = int(parameters.numel())
    for exposure_index in group_exposures:
        own = source_columns(
            scene,
            projections[exposure_index],
            exposures[exposure_index],
            [index for index in members if index in seen[exposure_index]],
            first_parameter,
            chunk_size=chunk_size,
        )
        if not own:
            continue
        patch = make_patch(
            exposures[exposure_index], [item.window for item in own], background
        )
        used.append(exposure_index)
        patches.append(patch)
        columns.append(own)
        background_starts.append(count)
        count += int(patch.background.shape[0])
    information, rhs = normal_equations(
        patches, columns, background_starts, count, scene.lon
    )
    return _BlendSystem(
        parameters.to(scene.device),
        tuple(used),
        tuple(patches),
        tuple(columns),
        tuple(background_starts),
        count,
        ScaledSystem.build(information, rhs),
    )


def fit_forced_photometry(
    observations: Sequence[FieldObservation],
    scene: SourceCatalogScene,
    *,
    solver: PhotometrySolver = "signed",
    background: BackgroundModel = "constant",
    footprint_order: int | None = None,
    chunk_size: int | None = None,
    rank_rtol: float | None = None,
    rank_atol: float = 0.0,
    nnls_max_iterations: int = 1_000,
) -> ForwardPhotometryResult:
    """Fit known fixed source templates on native exposures without detection.

    Sources that overlap are solved together, with one background per blend and
    exposure, on the pixels that the blend covers. ``rank_rtol`` and ``rank_atol``
    apply to the normal matrix scaled to a unit diagonal, so they and every other
    tolerance are independent of the flux unit.
    """
    if solver not in {"signed", "nnls"}:
        raise ValueError("solver must be 'signed' or 'nnls'")
    if background not in {"none", "constant", "planar"}:
        raise ValueError("background must be 'none', 'constant', or 'planar'")
    if not math.isfinite(float(rank_atol)) or rank_atol < 0:
        raise ValueError("rank_atol must be finite and non-negative")
    if rank_rtol is not None and (not math.isfinite(float(rank_rtol)) or rank_rtol < 0):
        raise ValueError("rank_rtol must be finite and non-negative")
    if nnls_max_iterations < 1:
        raise ValueError("nnls_max_iterations must be positive")
    _check_observations(scene, observations)
    projections = [scene._project(item) for item in observations]
    grouping = _group_sources(
        scene, observations, projections, footprint_order=footprint_order
    )
    exposures = prepare_exposures(scene, observations)
    dtype = scene.dtype
    device = scene.device
    light = [
        torch.zeros_like(item.image, dtype=dtype, device=device)
        for item in observations
    ]
    seen = [set(values.tolist()) for values in grouping.exposure_sources]
    blends = [
        _assemble_blend(
            scene,
            projections,
            exposures,
            seen,
            sources.tolist(),
            group_exposures.tolist(),
            background=background,
            chunk_size=chunk_size,
        )
        for sources, group_exposures in zip(
            grouping.blend_groups, grouping.group_exposures, strict=True
        )
    ]
    overlap = [torch.zeros_like(item) for item in light]
    for blend in blends:
        for exposure_index, patch in zip(blend.exposures, blend.patches, strict=True):
            y0, y1, x0, x1 = patch.region
            overlap[exposure_index][y0:y1, x0:x1] += patch.covered.to(dtype=dtype)

    def fit_blend(system: ScaledSystem, flux_count: int):
        if solver == "signed":
            solution, active, rank = solve_signed(system)
            return solution, active, rank, True, 1 if active.numel() else 0
        constrained = torch.arange(system.rhs.numel(), device=device) < flux_count
        return solve_nonnegative(
            system, constrained, max_iterations=nnls_max_iterations
        )

    fits = []
    for blend in blends:
        fit = fit_blend(blend.system, blend.flux_count)
        fits.append(fit)
        blend.add_light(light, fit[0])
    # The wings of a source reach into the pixels of neighbouring blends. Take the
    # light of the other blends off the data and solve again until nothing moves.
    touching = [
        index
        for index, blend in enumerate(blends)
        if any(
            bool((overlap[exposure][_slices(patch.region)][patch.covered] > 1).any())
            for exposure, patch in zip(blend.exposures, blend.patches, strict=True)
        )
    ]
    settled = not touching
    for _ in range(_MAX_SWEEPS):
        if settled:
            break
        settled = True
        for index in touching:
            blend, previous = blends[index], fits[index][0]
            patches = [
                replace(
                    patch,
                    data=patch.data
                    - (light[exposure][_slices(patch.region)] - own_light),
                )
                for exposure, patch, own_light in zip(
                    blend.exposures,
                    blend.patches,
                    blend.lights(previous),
                    strict=True,
                )
            ]
            rhs = right_hand_side(
                patches, blend.columns, blend.starts, blend.count, scene.lon
            )
            keep = blend.system.informative.to(dtype=dtype)
            fit = fit_blend(
                replace(blend.system, rhs=rhs / blend.system.scale * keep),
                blend.flux_count,
            )
            moved = torch.nan_to_num(fit[0] - previous) * blend.system.scale
            settled &= bool(moved.abs().max() <= _SWEEP_TOLERANCE)
            blend.add_light(light, fit[0], minus=previous)
            fits[index] = fit

    coefficients = torch.full(
        (scene.parameter_count,), float("nan"), dtype=dtype, device=device
    )
    covariance_indices: list[Tensor] = []
    covariance_blocks: list[Tensor] = []
    diagnostics: list[BlendFitDiagnostics] = []
    background_results: list[Tensor] = []
    background_sum = [torch.zeros_like(item) for item in light]
    for group_index, (blend, fit) in enumerate(zip(blends, fits, strict=True)):
        system, flux_count = blend.system, blend.flux_count
        local_solution, active, active_rank, converged, iterations = fit
        eigenvalues, cutoff, data_rank = rank_analysis(
            system.matrix, rank_rtol=rank_rtol, rank_atol=rank_atol
        )
        coefficients[blend.parameters] = local_solution[:flux_count]
        active_flux = active[active < flux_count]
        active_global = blend.parameters[active_flux]
        if active_global.numel():
            covariance_indices.append(active_global)
            covariance_blocks.append(covariance_block(system, active, active_flux))
        background_results.append(local_solution[flux_count:])
        for exposure_index, patch, start in zip(
            blend.exposures, blend.patches, blend.starts, strict=True
        ):
            terms = int(patch.background.shape[0])
            if terms:
                level = torch.einsum(
                    "p,phw->hw",
                    torch.nan_to_num(local_solution[start : start + terms], nan=0.0),
                    patch.background,
                )
                y0, y1, x0, x1 = patch.region
                background_sum[exposure_index][y0:y1, x0:x1] += (
                    level * patch.covered.to(dtype=dtype)
                )
        gauge_mask = ~system.informative
        if data_rank < blend.count:
            gauge_mask = gauge_mask | unidentified(system.matrix, cutoff)
        gauge_local = torch.nonzero(gauge_mask, as_tuple=False).flatten()
        gauge_global = blend.parameters[gauge_local[gauge_local < flux_count]]
        condition = (
            math.inf
            if data_rank < blend.count or blend.count == 0
            else float((eigenvalues[-1] / eigenvalues[0]).detach().item())
        )
        diagnostics.append(
            BlendFitDiagnostics(
                group_index=group_index,
                source_indices=grouping.blend_groups[group_index],
                exposure_indices=grouping.group_exposures[group_index],
                parameter_indices=blend.parameters,
                active_parameter_indices=active_global,
                data_rank=data_rank,
                active_rank=active_rank,
                parameter_count=blend.count,
                active_parameter_count=int(active.numel()),
                condition_number=condition,
                rank_cutoff=cutoff,
                information_eigenvalues=eigenvalues,
                gauge_parameter_indices=gauge_global,
                solver=solver,
                converged=converged and (settled or group_index not in touching),
                iterations=iterations,
            )
        )
    # Where the regions of two blends overlap, each has its own estimate of the same
    # background: average them instead of adding them.
    predictions = [
        image + total / count.clamp_min(1.0)
        for image, total, count in zip(light, background_sum, overlap, strict=True)
    ]

    covariance_result = BlockSparseCovariance(
        scene.parameter_count,
        tuple(covariance_indices),
        tuple(covariance_blocks),
        constrained=solver == "nnls",
    )
    catalog = Catalog(
        lon=scene.lon,
        lat=scene.lat,
        columns={
            "component_id": scene.component_ids,
            "morphology_code": scene.morphology_codes,
            "flux": scene._coefficient_rows(coefficients),
            "flux_variance": scene._coefficient_rows(covariance_result.diagonal()),
            "parameter_slices": scene.parameter_slices,
        },
    )
    residuals = tuple(
        observation.image - prediction.to(dtype=observation.image.dtype)
        for observation, prediction in zip(observations, predictions, strict=True)
    )
    provenance: dict[str, object] = {
        "method": "known-source-fixed-template-forward-photometry",
        "solver": solver,
        "background": background,
        "source_count": scene.component_count,
        "parameter_count": scene.parameter_count,
        "exposure_count": len(observations),
        "blend_group_count": len(grouping.blend_groups),
        "footprint_order": _footprint_order(scene, footprint_order),
        "footprints": "MOC",
        "selection": "caller-supplied-known-sources",
        "covariance": "conditional-fixed-template-active-system",
    }
    return ForwardPhotometryResult(
        catalog=catalog,
        scene=scene,
        coefficients=coefficients,
        covariance=covariance_result,
        predictions=tuple(predictions),
        residuals=residuals,
        grouping=grouping,
        diagnostics=tuple(diagnostics),
        background_coefficients=tuple(background_results),
        modelled_pixels=tuple(count > 0 for count in overlap),
        provenance=provenance,
    )


__all__ = [
    "BackgroundModel",
    "BlendFitDiagnostics",
    "BlockSparseCovariance",
    "ForwardPhotometryResult",
    "PhotometrySolver",
    "SourceGrouping",
    "build_source_groups",
    "fit_forced_photometry",
]
