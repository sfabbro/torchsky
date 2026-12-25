"""Known-component deblending on native calibrated exposures."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import copy
import math
from typing import Literal

import torch
from torch import Tensor

from ..map.field.observation_ops import observation_support_mask
from ..map.field.types import FieldObservation
from ..scene._profiles import ExposurePSF
from ..scene.sources import (
    GAUSSIAN_MORPHOLOGY,
    POINT_MORPHOLOGY,
    SERSIC_MORPHOLOGY,
    TEMPLATE_MORPHOLOGY,
    SourceCatalogScene,
    _Projection,
    offset_sky,
)
from ._pairs import connected_components
from ._stamp_fit import (
    Column,
    ExposureData,
    Patch,
    ScaledSystem,
    _decomposable,
    chi_square,
    covariance_block,
    make_patch,
    normal_equations,
    prepare_exposures,
    pseudo_inverse,
    rank_analysis,
    solve,
    solve_nonnegative,
    solve_signed,
    source_columns,
    source_light,
    unidentified,
)
from .catalog import Catalog
from .photometry import (
    BackgroundModel,
    BlockSparseCovariance,
    ForwardPhotometryResult,
    SourceGrouping,
    fit_forced_photometry,
)
from ..device import _as_tensor, _to


FailurePolicy = Literal["raise", "return"]

_PIXEL_STEP = 1.0e-3  # pixels; central difference of a stamp with its position


@dataclass(frozen=True)
class ParametricBounds:
    position_arcsec: float = 2.0
    gaussian_sigma_arcsec: tuple[float, float] = (0.05, 30.0)
    sersic_radius_arcsec: tuple[float, float] = (0.05, 60.0)
    sersic_axis_ratio: tuple[float, float] = (0.05, 1.0)
    sersic_index: tuple[float, float] = (0.3, 8.0)
    angle_delta_deg: float = 180.0

    def __post_init__(self) -> None:
        positive = (
            self.position_arcsec,
            *self.gaussian_sigma_arcsec,
            *self.sersic_radius_arcsec,
            *self.sersic_axis_ratio,
            *self.sersic_index,
            self.angle_delta_deg,
        )
        if any(
            not math.isfinite(float(value)) or float(value) <= 0 for value in positive
        ):
            raise ValueError("all parametric bounds must be finite and positive")
        for lower, upper in (
            self.gaussian_sigma_arcsec,
            self.sersic_radius_arcsec,
            self.sersic_axis_ratio,
            self.sersic_index,
        ):
            if lower >= upper:
                raise ValueError(
                    "each parametric lower bound must be below its upper bound"
                )
        if self.sersic_axis_ratio[1] > 1.0:
            raise ValueError("Sersic axis-ratio upper bound cannot exceed one")
        if self.sersic_index[0] < 0.3 or self.sersic_index[1] > 8.0:
            raise ValueError("Sersic-index bounds must remain inside [0.3, 8]")


@dataclass(frozen=True)
class FitAdequacyDiagnostics:
    evaluated_pixel_count: int
    fitted_parameter_count: int
    degrees_of_freedom: int
    chi_square: Tensor
    reduced_chi_square: Tensor
    upper_reduced_chi_square: Tensor
    heldout_log_likelihood: Tensor | None
    evaluation: Literal["heldout", "in_sample"]
    inadequate: bool
    reason: str | None


@dataclass(frozen=True)
class ParametricBlendDiagnostics:
    group_index: int
    source_indices: Tensor
    component_ids: Tensor
    parameter_indices: Tensor
    parameter_labels: tuple[str, ...]
    converged: bool
    iterations: int
    initial_objective: Tensor
    final_objective: Tensor
    damping: float
    rank: int
    condition_number: float
    gauge_parameter_indices: Tensor
    covariance: Tensor
    catastrophic_swap: bool
    failure_reason: str | None


@dataclass(frozen=True)
class FactorizationBlendDiagnostics:
    group_index: int
    source_indices: Tensor
    component_ids: Tensor
    converged: bool
    iterations: int
    initial_objective: Tensor
    final_objective: Tensor
    accepted_steps: int
    final_step_size: float
    morphology_sums: Tensor
    zero_morphology_indices: Tensor
    spectrum_gauge_parameter_indices: Tensor
    failure_reason: str | None


@dataclass(frozen=True)
class ParametricDeblendResult:
    catalog: Catalog
    scene: SourceCatalogScene
    initial_scene: SourceCatalogScene
    coefficients: Tensor
    covariance: BlockSparseCovariance
    nonlinear_covariance: tuple[Tensor, ...]
    predictions: tuple[Tensor, ...]
    residuals: tuple[Tensor, ...]
    grouping: SourceGrouping
    diagnostics: tuple[ParametricBlendDiagnostics, ...]
    linear_diagnostics: tuple[object, ...]
    adequacy: FitAdequacyDiagnostics
    background_coefficients: tuple[Tensor, ...]
    provenance: dict[str, object]

    @property
    def fluxes(self) -> Tensor:
        return self.catalog.columns["flux"]

    @property
    def flux(self) -> Tensor:
        return self.fluxes


@dataclass(frozen=True)
class MorphologySpectrumDeblendResult:
    catalog: Catalog
    scene: SourceCatalogScene
    initial_scene: SourceCatalogScene
    spectra: Tensor
    initial_spectra: Tensor
    morphologies: tuple[Tensor, ...]
    initial_morphologies: tuple[Tensor, ...]
    covariance: BlockSparseCovariance
    predictions: tuple[Tensor, ...]
    residuals: tuple[Tensor, ...]
    grouping: SourceGrouping
    diagnostics: tuple[FactorizationBlendDiagnostics, ...]
    linear_diagnostics: tuple[object, ...]
    adequacy: FitAdequacyDiagnostics
    background_coefficients: tuple[Tensor, ...]
    provenance: dict[str, object]

    @property
    def fluxes(self) -> Tensor:
        return self.spectra

    @property
    def flux(self) -> Tensor:
        return self.spectra


class KnownComponentFitError(RuntimeError):
    def __init__(self, message: str, result: object) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class _ParameterEntry:
    component: int
    field: str
    offset: int
    label: str
    lower: float
    upper: float


def _copy_scene(
    scene: SourceCatalogScene,
    *,
    lon: Tensor | None = None,
    lat: Tensor | None = None,
    gaussian_parameters: Tensor | None = None,
    sersic_parameters: Tensor | None = None,
    template_data: Tensor | None = None,
    coefficients: Tensor | None = None,
) -> SourceCatalogScene:
    return SourceCatalogScene(
        scene.lon if lon is None else lon,
        scene.lat if lat is None else lat,
        component_ids=scene.component_ids,
        morphology=scene.morphology_codes,
        gaussian_parameters=(
            scene.gaussian_parameters
            if gaussian_parameters is None
            else gaussian_parameters
        ),
        sersic_parameters=(
            scene.sersic_parameters if sersic_parameters is None else sersic_parameters
        ),
        template_data=scene.template_data if template_data is None else template_data,
        template_slices=scene.template_slices,
        template_shapes=scene.template_shapes,
        template_pixel_scale_arcsec=scene.template_pixel_scale_arcsec,
        coefficients=(
            scene._coefficient_rows(scene.coefficients)
            if coefficients is None
            else coefficients
        ),
        band_labels=scene.band_labels,
        spectral_basis=scene.spectral_basis,
        parameter_slices=scene.parameter_slices,
        support_uniq=scene.support_uniq,
        support_slices=scene.support_slices,
        support_radius_arcsec=(
            None if scene._support_follows_shape else scene.support_radius_arcsec
        ),
        footprint_order=scene.footprint_order,
    )


def _component_mask(
    value: bool | Tensor, scene: SourceCatalogScene, *, name: str
) -> Tensor:
    if isinstance(value, bool):
        return torch.full(
            (scene.component_count,), value, dtype=torch.bool, device=scene.device
        )
    mask = _as_tensor(value, dtype=torch.bool, device=scene.device).reshape(-1)
    if mask.numel() != scene.component_count:
        raise ValueError(f"{name} must be bool or match scene.component_count")
    return mask


def _validate_holdout_masks(
    observations: Sequence[FieldObservation],
    heldout_masks: Sequence[Tensor] | None,
) -> tuple[Tensor, ...] | None:
    if heldout_masks is None:
        return None
    if len(heldout_masks) != len(observations):
        raise ValueError("heldout_masks must match observations")
    result = []
    for observation, mask in zip(observations, heldout_masks, strict=True):
        value = _as_tensor(mask, dtype=torch.bool, device=observation.image.device)
        if value.shape != observation.image.shape:
            raise ValueError("each heldout mask must match its observation image")
        result.append(value)
    return tuple(result)


def _training_observations(
    observations: Sequence[FieldObservation],
    heldout_masks: tuple[Tensor, ...] | None,
) -> tuple[FieldObservation, ...]:
    if heldout_masks is None:
        return tuple(observations)
    result = []
    for observation, heldout in zip(observations, heldout_masks, strict=True):
        valid = observation_support_mask(observation) & ~heldout
        result.append(replace(observation, mask=valid))
    return tuple(result)


class _Blend:
    """One blend with everything else held fixed.

    The pixels are fixed too: those covered by the stamps of the initial catalogue
    grown by ``padding_arcsec``. The light of the other blends is subtracted.
    """

    def __init__(
        self,
        scene: SourceCatalogScene,
        exposures: Sequence[ExposureData],
        sources: Tensor,
        exposure_indices: Tensor,
        *,
        initial_coefficients: Tensor,
        source_images: Sequence[Tensor],
        solver: Literal["signed", "nnls"],
        background: BackgroundModel,
        padding_arcsec: float,
        chunk_size: int | None,
    ) -> None:
        self.members = [int(value) for value in sources.tolist()]
        self.solver = solver
        self.chunk_size = chunk_size
        slices = scene.parameter_slices[sources].tolist()
        parameters = torch.unique(
            torch.cat([torch.arange(*row, dtype=torch.int64) for row in slices])
        )
        starts = torch.searchsorted(parameters, torch.tensor([r[0] for r in slices]))
        self.first_parameter = dict(zip(self.members, starts.tolist(), strict=True))
        self.parameters = parameters.to(scene.device)
        self.flux_count = int(parameters.numel())
        initial = torch.nan_to_num(initial_coefficients[self.parameters], nan=0.0)
        self.like = scene.lon
        self.patches: list[Patch] = []
        self.lights: list[Tensor] = []
        self.targets: list[Tensor] = []  # views of the images of all sources
        self.exposures: list[ExposureData] = []
        self.psfs: list[ExposurePSF] = []
        self.pixel_from_sky: list[Tensor] = []
        self.starts: list[int] = []
        count = self.flux_count
        for exposure_index in exposure_indices.tolist():
            exposure = exposures[exposure_index]
            projection = scene._project(
                exposure.observation, self.members, with_geometry=True
            )
            own = source_columns(
                scene,
                projection,
                exposure,
                self.members,
                self.first_parameter,
                chunk_size=chunk_size,
            )
            if not own:
                continue
            height, width = exposure.data.shape
            step = padding_arcsec * torch.linalg.vector_norm(
                torch.nan_to_num(projection.pixel_from_sky), dim=-1
            ).amax(dim=0)
            pad_x, pad_y = (int(value) for value in torch.ceil(step).tolist())
            windows = [
                (
                    max(0, column.window[0] - pad_y),
                    min(int(height), column.window[1] + pad_y),
                    max(0, column.window[2] - pad_x),
                    min(int(width), column.window[3] + pad_x),
                )
                for column in own
            ]
            y0 = min(window[0] for window in windows)
            y1 = max(window[1] for window in windows)
            x0 = min(window[2] for window in windows)
            x1 = max(window[3] for window in windows)
            patch = make_patch(exposure, windows, background)
            light = source_light(patch, own, initial)
            others = source_images[exposure_index][y0:y1, x0:x1] - light
            patch = replace(patch, data=patch.data - others)
            self.patches.append(patch)
            self.lights.append(light)
            self.targets.append(source_images[exposure_index][y0:y1, x0:x1])
            self.exposures.append(exposure)
            self.psfs.append(projection.psf)
            self.pixel_from_sky.append(projection.pixel_from_sky)
            self.starts.append(count)
            count += int(patch.background.shape[0])
        self.count = count

    @property
    def empty(self) -> bool:
        return not any(bool(patch.used.any()) for patch in self.patches)

    def project(self, scene: SourceCatalogScene) -> list[_Projection]:
        return [
            scene._project(exposure.observation, self.members, psf=psf)
            for exposure, psf in zip(self.exposures, self.psfs, strict=True)
        ]

    def columns(
        self, scene: SourceCatalogScene, projections: Sequence[_Projection]
    ) -> list[list[Column]]:
        return [
            source_columns(
                scene,
                projection,
                exposure,
                self.members,
                self.first_parameter,
                chunk_size=self.chunk_size,
                region=patch.region,
            )
            for projection, exposure, patch in zip(
                projections, self.exposures, self.patches, strict=True
            )
        ]

    def solve(self, columns: Sequence[Sequence[Column]]) -> tuple[Tensor, Tensor]:
        """Best fluxes and backgrounds (NaN where undetermined), and the active ones."""
        information, rhs = normal_equations(
            self.patches, columns, self.starts, self.count, self.like
        )
        system = ScaledSystem.build(information, rhs)
        if self.solver == "signed":
            solution, active, _ = solve_signed(system)
        else:
            constrained = (
                torch.arange(self.count, device=self.like.device) < self.flux_count
            )
            solution, active, _, _, _ = solve_nonnegative(
                system, constrained, max_iterations=1_000
            )
        return solution, active

    def publish(self, columns: Sequence[Sequence[Column]], solution: Tensor) -> None:
        """Replace this blend's light in the images that the next blends subtract."""
        filled = torch.nan_to_num(solution, nan=0.0)
        for target, light, patch, own in zip(
            self.targets, self.lights, self.patches, columns, strict=True
        ):
            target += source_light(patch, own, filled) - light

    def objective(
        self, columns: Sequence[Sequence[Column]], solution: Tensor
    ) -> Tensor:
        return 0.5 * chi_square(self.patches, columns, self.starts, solution)


def _with_parameters(
    scene: SourceCatalogScene,
    values: Tensor,
    entries: Sequence[_ParameterEntry],
) -> SourceCatalogScene:
    """A copy of ``scene`` with trial positions and shapes, without revalidation."""
    east = torch.zeros_like(scene.lon)
    north = torch.zeros_like(scene.lat)
    trial = copy.copy(scene)
    trial.gaussian_parameters = scene.gaussian_parameters.clone()
    trial.sersic_parameters = scene.sersic_parameters.clone()
    for value, entry in zip(values, entries, strict=True):
        if entry.field == "position":
            (east if entry.offset == 0 else north)[entry.component] = value
        elif entry.field == "gaussian":
            trial.gaussian_parameters[entry.component, entry.offset] = value
        else:
            trial.sersic_parameters[entry.component, entry.offset] = value
    moved = (east != 0) | (north != 0)
    lon, lat = offset_sky(scene.lon, scene.lat, east, north)
    trial.lon = torch.where(moved, lon, scene.lon)
    trial.lat = torch.where(moved, lat, scene.lat)
    if trial._support_follows_shape:
        trial.support_radius_arcsec = trial._shape_support()
    return trial


def _parameter_scales(
    blend: _Blend,
    scene: SourceCatalogScene,
    values: Tensor,
    entries: Sequence[_ParameterEntry],
) -> Tensor:
    """Natural size of a change: a pixel, a radian, or the parameter itself."""
    pixel = math.inf
    for matrix in blend.pixel_from_sky:
        size = torch.linalg.matrix_norm(torch.nan_to_num(matrix), ord=2)
        pixel = min(pixel, 1.0 / max(float(size.max()), 1.0e-30))
    scales = []
    for value, entry in zip(values.tolist(), entries, strict=True):
        if entry.field == "position":
            scales.append(pixel)
        elif entry.offset == 2:
            scales.append(math.degrees(1.0))
        else:
            scales.append(abs(value))
    return values.new_tensor(scales)


def _derivative_columns(
    blend: _Blend,
    scene: SourceCatalogScene,
    projections: Sequence[_Projection],
    columns: Sequence[Sequence[Column]],
    solution: Tensor,
    entries: Sequence[_ParameterEntry],
    steps: Sequence[float],
) -> list[list[Column]]:
    """Derivative of the model image of a blend at fixed fluxes, per parameter.

    A parameter moves one source, so only the stamps of that source are rendered:
    central differences, in pixels for a position.
    """
    fluxes = torch.nan_to_num(solution, nan=0.0)
    result: list[list[Column]] = []
    for position, (projection, own) in enumerate(
        zip(projections, columns, strict=True)
    ):
        by_member = {column.source: column for column in own}
        gradients: dict[int, tuple[Tensor, Tensor]] = {}
        derivatives: list[Column] = []
        for parameter, (entry, step) in enumerate(zip(entries, steps, strict=True)):
            column = by_member.get(entry.component)
            if column is None:
                continue
            flux = (fluxes[column.rows] * column.scale).sum()
            index, window = entry.component, column.window

            def render(
                trial: SourceCatalogScene, shift: tuple[float, float] = (0.0, 0.0)
            ) -> Tensor:
                return trial._render(
                    index, projection, window, chunk_size=blend.chunk_size, shift=shift
                )

            if entry.field == "position":
                if index not in gradients:
                    h = _PIXEL_STEP
                    gradients[index] = (
                        (render(scene, (h, 0.0)) - render(scene, (-h, 0.0))) / (2 * h),
                        (render(scene, (0.0, h)) - render(scene, (0.0, -h))) / (2 * h),
                    )
                row = projection.row[index]
                along = blend.pixel_from_sky[position][row, :, entry.offset]
                image = along[0] * gradients[index][0] + along[1] * gradients[index][1]
            else:
                name = f"{entry.field}_parameters"
                sides = []
                for sign in (1.0, -1.0):
                    trial = copy.copy(scene)
                    table = getattr(scene, name).clone()
                    table[index, entry.offset] += sign * step
                    setattr(trial, name, table)
                    sides.append(render(trial))
                image = (sides[0] - sides[1]) / (2.0 * step)
            derivatives.append(
                Column(
                    index,
                    window,
                    flux * image.to(dtype=fluxes.dtype),
                    torch.tensor([blend.count + parameter], device=fluxes.device),
                    fluxes.new_ones(1),
                )
            )
        result.append(derivatives)
    return result


def _reduced_system(
    blend: _Blend,
    scene: SourceCatalogScene,
    projections: Sequence[_Projection],
    columns: Sequence[Sequence[Column]],
    solution: Tensor,
    active: Tensor,
    entries: Sequence[_ParameterEntry],
    steps: Sequence[float],
) -> tuple[Tensor, Tensor, Tensor]:
    """Fisher matrix and descent direction of the nonlinear parameters.

    Fluxes and backgrounds are eliminated (variable projection), so the matrix is
    the information left on positions and shapes once they are fitted too. The last
    output is how the best fluxes ``(fluxes, parameters)`` follow those parameters.
    """
    derivatives = _derivative_columns(
        blend, scene, projections, columns, solution, entries, steps
    )
    count = blend.count + len(entries)
    information, rhs = normal_equations(
        blend.patches,
        [[*own, *extra] for own, extra in zip(columns, derivatives, strict=True)],
        blend.starts,
        count,
        blend.like,
    )
    shape = torch.arange(blend.count, count, device=rhs.device)
    cross = information[active[:, None], shape]
    linear = ScaledSystem.build(
        information[active[:, None], active[None, :]], rhs[active]
    )
    reduced = information[shape[:, None], shape[None, :]]
    slope = rhs[shape] - cross.T @ solution[active]
    response = reduced.new_zeros((blend.count, len(entries)))
    if active.numel():
        scaled_cross = cross / linear.scale[:, None]
        change = pseudo_inverse(linear.matrix) @ scaled_cross
        reduced = reduced - scaled_cross.T @ change
        response[active] = -change / linear.scale[:, None]
    return 0.5 * (reduced + reduced.T), slope, response[: blend.flux_count]


def _with_geometry_error(
    covariance: BlockSparseCovariance,
    blends: Sequence[tuple[Tensor, Tensor, ScaledSystem]],
) -> BlockSparseCovariance:
    """Flux covariance with that of the fitted positions and shapes passed on to it.

    ``covariance`` holds the geometry fixed. Every blend gives the indices of its
    fluxes, how they follow its geometry, and the information on that geometry.
    """
    if not covariance.blocks:
        return covariance
    variance = covariance.diagonal().detach()
    terms = []
    for parameters, response, system in blends:
        if response.numel() == 0:
            continue
        scaled = response / system.scale
        _, cutoff, rank = rank_analysis(system.matrix)
        term = scaled @ pseudo_inverse(system.matrix) @ scaled.T
        if rank < system.matrix.shape[0]:
            # A flux that can be traded for an undetermined shape is undetermined.
            values, vectors = torch.linalg.eigh(_decomposable(system.matrix))
            null = _to(vectors[:, values <= cutoff.to(values)], scaled.device)
            free = (scaled @ null).square().sum(dim=1) > cutoff * variance[parameters]
            term = torch.where(free[:, None] | free, torch.nan, term)
        terms.append((parameters, term))
    # A blend may have split or merged with another one since the start of the fit.
    held = [*covariance.parameter_indices, *(item[0] for item in terms)]
    root = connected_components(
        covariance.parameter_count,
        torch.cat([item[:1].expand_as(item) for item in held]),
        torch.cat(held),
    )
    known = torch.zeros_like(root, dtype=torch.bool)
    known[torch.cat(covariance.parameter_indices)] = True
    indices: dict[int, Tensor] = {}
    blocks: dict[int, Tensor] = {}
    pairs = zip(covariance.parameter_indices, covariance.blocks, strict=True)
    for rows, block in [*pairs, *terms]:
        keep = known[rows]
        rows = rows[keep]
        if rows.numel() == 0:
            continue
        label = int(root[rows[0]])
        if label not in indices:
            indices[label] = torch.nonzero(known & (root == label)).flatten()
            blocks[label] = block.new_zeros((indices[label].numel(),) * 2)
        at = torch.searchsorted(indices[label], rows)
        blocks[label] = blocks[label].index_put(
            (at[:, None], at[None, :]), block[keep][:, keep], accumulate=True
        )
    return replace(
        covariance,
        parameter_indices=tuple(indices.values()),
        blocks=tuple(blocks.values()),
    )


def _adequacy(
    observations: Sequence[FieldObservation],
    predictions: Sequence[Tensor],
    modelled_pixels: Sequence[Tensor],
    heldout_masks: tuple[Tensor, ...] | None,
    *,
    fitted_parameter_count: int,
    sigma: float,
) -> FitAdequacyDiagnostics:
    """Chi-square of the pixels that some blend describes.

    Outside them there is no model of the background, so those pixels say nothing
    about the sources.
    """
    terms = []
    log_terms = []
    count = 0
    for index, (observation, prediction) in enumerate(
        zip(observations, predictions, strict=True)
    ):
        valid = observation_support_mask(observation) & modelled_pixels[index]
        if heldout_masks is not None:
            valid = valid & heldout_masks[index]
        residual = observation.image - _to(
            prediction, observation.image.device, observation.image.dtype
        )
        weight = (
            torch.ones_like(residual)
            if observation.weight is None
            else _to(observation.weight, residual.device, residual.dtype).clamp_min(0)
        )
        selected_weight = weight[valid]
        selected_residual = residual[valid]
        terms.append(torch.sum(selected_weight * selected_residual.square()))
        if heldout_masks is not None:
            log_terms.append(
                0.5
                * torch.sum(
                    torch.log(selected_weight.clamp_min(torch.finfo(weight.dtype).tiny))
                    - math.log(2.0 * math.pi)
                    - selected_weight * selected_residual.square()
                )
            )
        count += int(valid.sum().item())
    reference = predictions[0] if predictions else torch.tensor(0.0)
    chi_square = torch.stack(terms).sum() if terms else reference.new_zeros(())
    dof = max(count - int(fitted_parameter_count), 1)
    reduced = chi_square / dof
    upper = reduced.new_tensor(1.0 + float(sigma) * math.sqrt(2.0 / dof))
    inadequate = not bool(torch.isfinite(reduced)) or bool(reduced > upper)
    reason = "chi_square_exceeds_expected_noise" if inadequate else None
    heldout_log_likelihood = torch.stack(log_terms).sum() if log_terms else None
    return FitAdequacyDiagnostics(
        evaluated_pixel_count=count,
        fitted_parameter_count=int(fitted_parameter_count),
        degrees_of_freedom=dof,
        chi_square=chi_square,
        reduced_chi_square=reduced,
        upper_reduced_chi_square=upper,
        heldout_log_likelihood=heldout_log_likelihood,
        evaluation="heldout" if heldout_masks is not None else "in_sample",
        inadequate=inadequate,
        reason=reason,
    )


def _parameter_layout(
    scene: SourceCatalogScene,
    bounds: ParametricBounds,
    refine_positions: Tensor,
    refine_shapes: Tensor,
) -> tuple[Tensor, Tensor, Tensor, tuple[_ParameterEntry, ...]]:
    values: list[Tensor] = []
    lower: list[float] = []
    upper: list[float] = []
    entries: list[_ParameterEntry] = []

    def append(
        component: int,
        field: str,
        offset: int,
        label: str,
        value: Tensor,
        low: float,
        high: float,
    ) -> None:
        scalar = float(value.detach().item())
        if scalar < low or scalar > high:
            raise ValueError(f"initial {label} is outside the requested bounds")
        values.append(value)
        lower.append(low)
        upper.append(high)
        entries.append(_ParameterEntry(component, field, offset, label, low, high))

    for component in range(scene.component_count):
        if bool(refine_positions[component]):
            for offset, direction in enumerate(("east", "north")):
                append(
                    component,
                    "position",
                    offset,
                    f"component[{component}].{direction}_arcsec",
                    scene.lon.new_zeros(()),
                    -bounds.position_arcsec,
                    bounds.position_arcsec,
                )
        if not bool(refine_shapes[component]):
            continue
        code = int(scene.morphology_codes[component])
        if code == GAUSSIAN_MORPHOLOGY:
            parameters = scene.gaussian_parameters[component]
            append(
                component,
                "gaussian",
                0,
                f"component[{component}].major_sigma_arcsec",
                parameters[0],
                *bounds.gaussian_sigma_arcsec,
            )
            append(
                component,
                "gaussian",
                1,
                f"component[{component}].minor_sigma_arcsec",
                parameters[1],
                *bounds.gaussian_sigma_arcsec,
            )
            append(
                component,
                "gaussian",
                2,
                f"component[{component}].position_angle_deg",
                parameters[2],
                float(parameters[2]) - bounds.angle_delta_deg,
                float(parameters[2]) + bounds.angle_delta_deg,
            )
        elif code == SERSIC_MORPHOLOGY:
            parameters = scene.sersic_parameters[component]
            append(
                component,
                "sersic",
                0,
                f"component[{component}].half_light_radius_arcsec",
                parameters[0],
                *bounds.sersic_radius_arcsec,
            )
            append(
                component,
                "sersic",
                1,
                f"component[{component}].axis_ratio",
                parameters[1],
                *bounds.sersic_axis_ratio,
            )
            append(
                component,
                "sersic",
                2,
                f"component[{component}].position_angle_deg",
                parameters[2],
                float(parameters[2]) - bounds.angle_delta_deg,
                float(parameters[2]) + bounds.angle_delta_deg,
            )
            append(
                component,
                "sersic",
                3,
                f"component[{component}].sersic_index",
                parameters[3],
                *bounds.sersic_index,
            )
    if values:
        return (
            torch.stack(values),
            scene.lon.new_tensor(lower),
            scene.lon.new_tensor(upper),
            tuple(entries),
        )
    empty = scene.lon.new_empty((0,))
    return empty, empty, empty, ()


def _project_parameters(
    values: Tensor,
    lower: Tensor,
    upper: Tensor,
    entries: tuple[_ParameterEntry, ...],
    bounds: ParametricBounds,
) -> Tensor:
    projected = torch.maximum(torch.minimum(values, upper), lower)
    positions: dict[int, list[int]] = {}
    gaussian: dict[int, dict[int, int]] = {}
    for index, entry in enumerate(entries):
        if entry.field == "position":
            positions.setdefault(entry.component, []).append(index)
        elif entry.field == "gaussian":
            gaussian.setdefault(entry.component, {})[entry.offset] = index
    for indices in positions.values():
        if len(indices) == 2:
            radius = torch.linalg.vector_norm(projected[indices])
            scale = torch.clamp(
                bounds.position_arcsec
                / radius.clamp_min(torch.finfo(projected.dtype).tiny),
                max=1.0,
            )
            projected[indices] = projected[indices] * scale
    for offsets in gaussian.values():
        if 0 in offsets and 1 in offsets:
            major = offsets[0]
            minor = offsets[1]
            projected[minor] = torch.minimum(projected[minor], projected[major])
    return projected


def _scene_from_parameters(
    scene: SourceCatalogScene,
    values: Tensor,
    entries: tuple[_ParameterEntry, ...],
) -> SourceCatalogScene:
    trial = _with_parameters(scene, values, entries)
    return _copy_scene(
        scene,
        lon=trial.lon,
        lat=trial.lat,
        gaussian_parameters=trial.gaussian_parameters,
        sersic_parameters=trial.sersic_parameters,
    )


def _catastrophic_swap(
    initial: SourceCatalogScene,
    refined: SourceCatalogScene,
    sources: Tensor,
) -> bool:
    if sources.numel() < 2:
        return False
    initial_lon = initial.lon[sources]
    initial_lat = initial.lat[sources]
    refined_lon = refined.lon[sources]
    refined_lat = refined.lat[sources]
    east = (refined_lon[:, None] - initial_lon[None, :] + 180.0).remainder(
        360.0
    ) - 180.0
    north = refined_lat[:, None] - initial_lat[None, :]
    # Haversine of the separation: exact at the poles and across longitude zero.
    haversine = torch.sin(torch.deg2rad(0.5 * north)).square() + (
        torch.cos(torch.deg2rad(refined_lat))[:, None]
        * torch.cos(torch.deg2rad(initial_lat))[None, :]
        * torch.sin(torch.deg2rad(0.5 * east)).square()
    )
    nearest = torch.argmin(haversine, dim=1)
    return not bool(
        torch.equal(nearest, torch.arange(sources.numel(), device=sources.device))
    )


def _detached(
    observations: Sequence[FieldObservation],
) -> tuple[FieldObservation, ...]:
    return tuple(
        replace(
            item,
            image=item.image.detach(),
            weight=None if item.weight is None else item.weight.detach(),
        )
        for item in observations
    )


def _detached_scene(scene: SourceCatalogScene) -> SourceCatalogScene:
    detached = copy.copy(scene)
    for name, value in vars(scene).items():
        if isinstance(value, Tensor):
            setattr(detached, name, value.detach())
    return detached


def _source_images(
    scene: SourceCatalogScene,
    exposures: Sequence[ExposureData],
    fit: ForwardPhotometryResult,
    chunk_size: int | None,
) -> list[Tensor]:
    """Light of all sources, without backgrounds, on each exposure."""
    values = torch.nan_to_num(fit.coefficients.detach(), nan=0.0)
    with torch.no_grad():
        return [
            scene.render_observation(
                replace(exposure.observation, image=exposure.data),
                parameter_values=values,
                chunk_size=chunk_size,
            )
            for exposure in exposures
        ]


@dataclass(frozen=True)
class _Refinement:
    values: Tensor
    information: Tensor
    response: Tensor  # d flux / d values
    initial_objective: Tensor
    objective: Tensor
    damping: float
    iterations: int
    converged: bool
    failure_reason: str | None


def _refine_blend(
    blend: _Blend,
    scene: SourceCatalogScene,
    values: Tensor,
    lower: Tensor,
    upper: Tensor,
    entries: tuple[_ParameterEntry, ...],
    bounds: ParametricBounds,
    *,
    max_iterations: int,
    damping: float,
    difference: float,
    step_tolerance: float,
    objective_tolerance: float,
) -> _Refinement:
    """Levenberg-Marquardt on positions and shapes with the fluxes projected out.

    Steps are measured in natural units (a pixel, a radian, the size itself), and
    decreases relative to the objective, so convergence does not depend on units.
    """

    def evaluate(trial: Tensor):
        moved = _with_parameters(scene, trial, entries)
        projections = blend.project(moved)
        columns = blend.columns(moved, projections)
        solution, active = blend.solve(columns)
        return (
            blend.objective(columns, solution),
            (moved, projections, columns, solution, active),
        )

    def linearize(trial: Tensor, state) -> tuple[Tensor, Tensor, Tensor]:
        scale = _parameter_scales(blend, scene, trial, entries)
        moved, projections, columns, solution, active = state
        return _reduced_system(
            blend,
            moved,
            projections,
            columns,
            solution,
            active,
            entries,
            (difference * scale).tolist(),
        )

    objective, state = evaluate(values)
    initial = objective
    failure: str | None
    if values.numel() == 0 or blend.empty:
        failure = None if values.numel() == 0 else "no_valid_pixels"
        return _Refinement(
            values,
            values.new_zeros((values.numel(), values.numel())),
            values.new_zeros((blend.flux_count, values.numel())),
            initial,
            initial,
            damping,
            0,
            failure is None,
            failure,
        )
    # Below this the objective is rounding error of the data themselves.
    floor = torch.finfo(values.dtype).eps * sum(
        (
            (
                patch.exposure.weight[
                    patch.region[0] : patch.region[1], patch.region[2] : patch.region[3]
                ][patch.used]
                * patch.data[patch.used].square()
            ).sum()
            for patch in blend.patches
        ),
        values.new_zeros(()),
    )
    converged = False
    failure = None
    information, slope, response = linearize(values, state)
    iterations = 0
    while iterations < max_iterations and not converged and failure is None:
        iterations += 1
        # A parameter that a step would push through its bound stays on it.
        free = ~(((values <= lower) & (slope < 0)) | ((values >= upper) & (slope > 0)))
        diagonal = torch.diagonal(information)
        free &= diagonal > torch.finfo(values.dtype).tiny
        rows = torch.nonzero(free, as_tuple=False).flatten()
        if rows.numel() == 0:
            converged = True
            break
        system = ScaledSystem.build(information[rows[:, None], rows], slope[rows])
        damped = system.matrix + damping * torch.eye(
            rows.numel(), dtype=values.dtype, device=values.device
        )
        delta = solve(damped, system.rhs)[0] / system.scale
        trial = values.index_put((rows,), values[rows] + delta)
        trial = _project_parameters(trial, lower, upper, entries, bounds)
        size = (
            (trial - values).abs() / _parameter_scales(blend, scene, values, entries)
        ).max()
        trial_objective, trial_state = evaluate(trial)
        if bool(torch.isfinite(trial_objective)) and bool(trial_objective < objective):
            decrease = objective - trial_objective
            converged = bool(
                (size <= step_tolerance)
                | (decrease <= objective_tolerance * objective)
                | (trial_objective <= floor)
            )
            values, objective, state = trial, trial_objective, trial_state
            damping = max(damping / 3.0, torch.finfo(values.dtype).eps)
            information, slope, response = linearize(values, state)
        elif bool(size <= step_tolerance):
            # No smaller step lowers the objective: this is the minimum.
            converged = True
        else:
            damping *= 10.0
            if not math.isfinite(damping):
                failure = "non_finite_damping"
    if not converged and failure is None:
        failure = "maximum_iterations"
    blend.publish(state[2], state[3])
    return _Refinement(
        values,
        information,
        response,
        initial,
        objective,
        damping,
        iterations,
        converged,
        failure,
    )


def _require_deblend_controls(
    *,
    max_iterations: int,
    max_group_size: int,
    adequacy_sigma: float,
    failure_policy: str,
) -> None:
    if max_iterations < 1 or max_group_size < 1:
        raise ValueError("max_iterations and max_group_size must be positive")
    if not math.isfinite(float(adequacy_sigma)) or adequacy_sigma <= 0:
        raise ValueError("adequacy_sigma must be finite and positive")
    if failure_policy not in {"raise", "return"}:
        raise ValueError("failure_policy must be 'raise' or 'return'")


def fit_parametric_deblending(
    observations: Sequence[FieldObservation],
    scene: SourceCatalogScene,
    *,
    refine_positions: bool | Tensor = True,
    refine_shapes: bool | Tensor = True,
    bounds: ParametricBounds | None = None,
    linear_solver: Literal["signed", "nnls"] = "nnls",
    background: BackgroundModel = "constant",
    max_iterations: int = 20,
    initial_damping: float = 1.0e-2,
    finite_difference_step: float = 1.0e-3,
    step_tolerance: float = 1.0e-4,
    objective_tolerance: float = 1.0e-8,
    max_group_size: int = 64,
    heldout_masks: Sequence[Tensor] | None = None,
    adequacy_sigma: float = 5.0,
    failure_policy: FailurePolicy = "raise",
    footprint_order: int | None = None,
    chunk_size: int | None = None,
    rank_rtol: float | None = None,
    rank_atol: float = 0.0,
) -> ParametricDeblendResult:
    """Refine supplied point, Gaussian, and bounded-Sersic components by LM.

    ``covariance`` and the ``flux_variance`` column include the errors of the fitted
    positions and shapes, and are NaN for a flux that trades off with a shape the data
    do not determine. Those of ``linear_diagnostics`` hold the geometry fixed.
    """
    if not isinstance(scene, SourceCatalogScene):
        raise TypeError("scene must be a SourceCatalogScene")
    allowed = (
        (scene.morphology_codes == POINT_MORPHOLOGY)
        | (scene.morphology_codes == GAUSSIAN_MORPHOLOGY)
        | (scene.morphology_codes == SERSIC_MORPHOLOGY)
    )
    if not bool(allowed.all()):
        raise ValueError(
            "parametric deblending accepts only point, Gaussian, and Sersic components"
        )
    _require_deblend_controls(
        max_iterations=max_iterations,
        max_group_size=max_group_size,
        adequacy_sigma=adequacy_sigma,
        failure_policy=failure_policy,
    )
    for value, name in (
        (initial_damping, "initial_damping"),
        (finite_difference_step, "finite_difference_step"),
        (step_tolerance, "step_tolerance"),
        (objective_tolerance, "objective_tolerance"),
    ):
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    bounds = ParametricBounds() if bounds is None else bounds
    position_mask = _component_mask(refine_positions, scene, name="refine_positions")
    shape_mask = _component_mask(refine_shapes, scene, name="refine_shapes")
    holdout = _validate_holdout_masks(observations, heldout_masks)
    training = _training_observations(observations, holdout)
    values, lower, upper, entries = _parameter_layout(
        scene, bounds, position_mask, shape_mask
    )
    initial_scene = scene

    def fit_linear(current: SourceCatalogScene) -> ForwardPhotometryResult:
        return fit_forced_photometry(
            training,
            current,
            solver=linear_solver,
            background=background,
            footprint_order=footprint_order,
            chunk_size=chunk_size,
            rank_rtol=rank_rtol,
            rank_atol=rank_atol,
        )

    initial_fit = fit_linear(scene)
    grouping = initial_fit.grouping
    if any(group.numel() > max_group_size for group in grouping.blend_groups):
        raise ValueError("a connected blend group exceeds max_group_size")
    detached = _detached_scene(scene)
    exposures = prepare_exposures(detached, _detached(training))
    source_images = _source_images(detached, exposures, initial_fit, chunk_size)
    diagnostics: list[ParametricBlendDiagnostics] = []
    geometry: list[tuple[Tensor, Tensor, ScaledSystem]] = []
    for group_index, (sources, group_exposures) in enumerate(
        zip(grouping.blend_groups, grouping.group_exposures, strict=True)
    ):
        members = set(sources.tolist())
        rows = [
            index for index, entry in enumerate(entries) if entry.component in members
        ]
        selected = torch.tensor(rows, dtype=torch.int64, device=scene.device)
        with torch.no_grad():
            blend = _Blend(
                detached,
                exposures,
                sources,
                group_exposures,
                initial_coefficients=initial_fit.coefficients.detach(),
                source_images=source_images,
                solver=linear_solver,
                background=background,
                padding_arcsec=bounds.position_arcsec if rows else 0.0,
                chunk_size=chunk_size,
            )
            outcome = _refine_blend(
                blend,
                detached,
                values[selected],
                lower[selected],
                upper[selected],
                tuple(entries[index] for index in rows),
                bounds,
                max_iterations=max_iterations,
                damping=float(initial_damping),
                difference=float(finite_difference_step),
                step_tolerance=float(step_tolerance),
                objective_tolerance=float(objective_tolerance),
            )
        values = values.index_put((selected,), outcome.values)
        initial_objective = outcome.initial_objective
        objective = outcome.objective
        information = outcome.information
        damping = outcome.damping
        iterations = outcome.iterations
        converged = outcome.converged
        failure_reason = outcome.failure_reason
        system = ScaledSystem.build(information, torch.zeros_like(outcome.values))
        geometry.append((blend.parameters, outcome.response, system))
        eigenvalues, cutoff, rank = rank_analysis(
            system.matrix, rank_rtol=rank_rtol, rank_atol=rank_atol
        )
        gauge_mask = ~system.informative
        if rank < information.shape[0]:
            gauge_mask = gauge_mask | unidentified(system.matrix, cutoff)
        gauge_local = torch.nonzero(gauge_mask, as_tuple=False).flatten()
        everything = torch.arange(information.shape[0], device=scene.device)
        covariance = (
            covariance_block(system, everything, everything)
            if information.numel() and rank == information.shape[0]
            else torch.full_like(information, float("nan"))
        )
        condition = (
            math.inf
            if information.numel() == 0 or rank < information.shape[0]
            else float((eigenvalues[-1] / eigenvalues[0]).item())
        )
        refined_scene = _with_parameters(detached, values, entries)
        swapped = _catastrophic_swap(initial_scene, refined_scene, sources)
        if swapped:
            converged = False
            failure_reason = "catastrophic_component_swap"
        diagnostics.append(
            ParametricBlendDiagnostics(
                group_index=group_index,
                source_indices=sources,
                component_ids=scene.component_ids[sources],
                parameter_indices=selected,
                parameter_labels=tuple(
                    entries[index].label for index in selected.tolist()
                ),
                converged=converged,
                iterations=iterations,
                initial_objective=initial_objective,
                final_objective=objective,
                damping=damping,
                rank=rank,
                condition_number=condition,
                gauge_parameter_indices=selected[gauge_local],
                covariance=covariance,
                catastrophic_swap=swapped,
                failure_reason=failure_reason,
            )
        )
    refined_geometry = _scene_from_parameters(scene, values, entries)
    final_fit = fit_linear(refined_geometry)
    covariance_result = _with_geometry_error(final_fit.covariance, geometry)
    fitted_scene = _copy_scene(
        refined_geometry,
        coefficients=refined_geometry._coefficient_rows(
            torch.nan_to_num(final_fit.coefficients, nan=0.0)
        ),
    )
    fitted_count = (
        final_fit.coefficients.numel()
        + values.numel()
        + sum(value.numel() for value in final_fit.background_coefficients)
    )
    adequacy = _adequacy(
        observations,
        final_fit.predictions,
        final_fit.modelled_pixels,
        holdout,
        fitted_parameter_count=fitted_count,
        sigma=adequacy_sigma,
    )
    catalog = Catalog(
        lon=fitted_scene.lon,
        lat=fitted_scene.lat,
        columns={
            **final_fit.catalog.columns,
            "flux_variance": scene._coefficient_rows(covariance_result.diagonal()),
            "component_id": fitted_scene.component_ids,
            "morphology_code": fitted_scene.morphology_codes,
            "gaussian_parameters": fitted_scene.gaussian_parameters,
            "sersic_parameters": fitted_scene.sersic_parameters,
        },
    )
    provenance: dict[str, object] = {
        **final_fit.provenance,
        "method": "known-component-parametric-variable-projection-lm",
        "component_count_preserved": True,
        "component_ids_preserved": True,
        "source_detection": False,
        "source_birth_death": False,
        "nonlinear_solver": "variable-projection-levenberg-marquardt",
        "bounds": bounds,
        "heldout_evaluation": holdout is not None,
    }
    result = ParametricDeblendResult(
        catalog=catalog,
        scene=fitted_scene,
        initial_scene=initial_scene,
        coefficients=final_fit.coefficients,
        covariance=covariance_result,
        nonlinear_covariance=tuple(item.covariance for item in diagnostics),
        predictions=final_fit.predictions,
        residuals=tuple(
            observation.image
            - _to(prediction, observation.image.device, observation.image.dtype)
            for observation, prediction in zip(
                observations, final_fit.predictions, strict=True
            )
        ),
        grouping=final_fit.grouping,
        diagnostics=tuple(diagnostics),
        linear_diagnostics=tuple(final_fit.diagnostics),
        adequacy=adequacy,
        background_coefficients=final_fit.background_coefficients,
        provenance=provenance,
    )
    failures = [item.failure_reason for item in diagnostics if item.failure_reason]
    if adequacy.inadequate:
        failures.append(adequacy.reason or "inadequate_model")
    if failures and failure_policy == "raise":
        raise KnownComponentFitError(
            "known-component parametric fit failed: " + ", ".join(failures), result
        )
    return result


def _template_tuple(scene: SourceCatalogScene, data: Tensor) -> tuple[Tensor, ...]:
    values = []
    for component in range(scene.component_count):
        start, stop = (
            int(value) for value in scene.template_slices[component].tolist()
        )
        height, width = (
            int(value) for value in scene.template_shapes[component].tolist()
        )
        values.append(data[start:stop].reshape(height, width))
    return tuple(values)


def _project_morphology(
    value: Tensor,
    *,
    monotonic: bool,
    symmetric: bool,
) -> Tensor:
    projected = value.clamp_min(0)
    if symmetric:
        projected = 0.5 * (projected + torch.flip(projected, dims=(0, 1)))
    if monotonic:
        height, width = projected.shape
        yy, xx = torch.meshgrid(
            torch.arange(height, device=value.device),
            torch.arange(width, device=value.device),
            indexing="ij",
        )
        radius2 = (2 * yy - (height - 1)).square() + (2 * xx - (width - 1)).square()
        previous = projected.new_tensor(torch.inf)
        output = projected.clone()
        for radius in torch.unique(radius2, sorted=True):
            mask = radius2 == radius
            output[mask] = torch.minimum(output[mask], previous)
            previous = output[mask].amax()
        projected = output
    total = projected.sum()
    if not bool(torch.isfinite(total)) or not bool(total > 0):
        raise ValueError("a morphology projection produced zero or non-finite support")
    return projected / total


def _project_template_data(
    scene: SourceCatalogScene,
    data: Tensor,
    *,
    monotonic: Tensor,
    symmetric: Tensor,
    selected_sources: set[int] | None = None,
) -> Tensor:
    pieces = []
    cursor = 0
    for component in range(scene.component_count):
        start, stop = (
            int(value) for value in scene.template_slices[component].tolist()
        )
        if start > cursor:
            pieces.append(data[cursor:start])
        height, width = (
            int(value) for value in scene.template_shapes[component].tolist()
        )
        value = data[start:stop].reshape(height, width)
        if selected_sources is None or component in selected_sources:
            value = _project_morphology(
                value,
                monotonic=bool(monotonic[component]),
                symmetric=bool(symmetric[component]),
            )
        pieces.append(value.reshape(-1))
        cursor = stop
    if cursor < data.numel():
        pieces.append(data[cursor:])
    return torch.cat(pieces) if pieces else data.new_empty((0,))


@dataclass(frozen=True)
class _Factorization:
    data: Tensor
    initial_objective: Tensor
    objective: Tensor
    step_size: float
    accepted_steps: int
    iterations: int
    converged: bool
    failure_reason: str | None


def _factorize_blend(
    blend: _Blend,
    scene: SourceCatalogScene,
    data: Tensor,
    project: Callable[[Tensor], Tensor],
    *,
    max_iterations: int,
    step_size: float,
    backtracking: float,
    step_tolerance: float,
    objective_tolerance: float,
) -> _Factorization:
    """Projected gradient on the morphologies with the spectra solved exactly.

    The gradient at the best spectra is the gradient of the profiled objective, so
    each step costs one linear fit. Steps after the first are Barzilai-Borwein
    lengths, which follow the curvature of the problem and hence its units.
    """

    def columns_of(trial: Tensor) -> list[list[Column]]:
        moved = copy.copy(scene)
        moved.template_data = trial
        return blend.columns(moved, blend.project(moved))

    def evaluate(trial: Tensor) -> tuple[Tensor, Tensor, tuple]:
        """Objective, its gradient with respect to the morphologies, and the model."""
        leaf = trial.detach().requires_grad_(True)
        with torch.enable_grad():
            columns = columns_of(leaf)
            with torch.no_grad():
                solution, _ = blend.solve(columns)
            objective = blend.objective(columns, solution)
        gradient = (
            torch.autograd.grad(objective, leaf, allow_unused=True)[0]
            if objective.requires_grad
            else None
        )
        detached = [
            [replace(column, image=column.image.detach()) for column in own]
            for own in columns
        ]
        return (
            objective.detach(),
            torch.zeros_like(trial) if gradient is None else gradient,
            (detached, solution),
        )

    data = data.detach()
    if blend.empty:
        nothing = data.new_zeros(())
        return _Factorization(
            data, nothing, nothing, step_size, 0, 0, False, "no_valid_pixels"
        )
    objective, gradient, model = evaluate(data)
    initial = objective
    largest = gradient.abs().max()
    # The first step changes the largest pixel by ``step_size`` of the peak.
    step = step_size * float(data.abs().max() / largest) if bool(largest > 0) else 0.0
    converged = step == 0.0
    failure: str | None = None
    accepted_steps = iterations = 0
    while iterations < max_iterations and not converged and failure is None:
        iterations += 1
        if not bool(torch.isfinite(gradient).all()):
            failure = "non_finite_morphology_gradient"
            break
        while True:
            trial = project(data - step * gradient)
            change = trial - data
            # Morphologies have unit sum, so their change is a fraction of the flux.
            small = bool(change.abs().sum() <= step_tolerance)
            trial_objective, trial_gradient, trial_model = evaluate(trial)
            if not bool(torch.isfinite(trial_objective)):
                failure = "proximal_line_search_failed"
                break
            if bool(trial_objective < objective):
                decrease = objective - trial_objective
                converged = small or bool(decrease <= objective_tolerance * objective)
                curvature = torch.dot(change, trial_gradient - gradient)
                step = (
                    float(change.square().sum() / curvature)
                    if bool(curvature > 0)
                    else step / backtracking
                )
                data, objective = trial, trial_objective
                gradient, model = trial_gradient, trial_model
                accepted_steps += 1
                break
            if small:
                converged = True
                break
            step *= backtracking
    if not converged and failure is None:
        failure = "maximum_iterations"
    with torch.no_grad():
        blend.publish(*model)
    return _Factorization(
        data,
        initial,
        objective,
        step,
        accepted_steps,
        iterations,
        converged,
        failure,
    )


def fit_morphology_spectrum_deblending(
    observations: Sequence[FieldObservation],
    scene: SourceCatalogScene,
    *,
    monotonic: bool | Tensor = False,
    symmetric: bool | Tensor = False,
    background: BackgroundModel = "constant",
    max_iterations: int = 200,
    step_size: float = 0.1,
    backtracking: float = 0.5,
    step_tolerance: float = 1.0e-5,
    objective_tolerance: float = 1.0e-5,
    max_group_size: int = 64,
    heldout_masks: Sequence[Tensor] | None = None,
    adequacy_sigma: float = 5.0,
    failure_policy: FailurePolicy = "raise",
    footprint_order: int | None = None,
    chunk_size: int | None = None,
    rank_rtol: float | None = None,
    rank_atol: float = 0.0,
) -> MorphologySpectrumDeblendResult:
    """Fit fixed-count nonnegative component morphologies and spectra by blocks.

    ``covariance`` and the ``flux_variance`` column hold the fitted morphologies fixed.
    """
    if not isinstance(scene, SourceCatalogScene):
        raise TypeError("scene must be a SourceCatalogScene")
    if not bool((scene.morphology_codes == TEMPLATE_MORPHOLOGY).all()):
        raise ValueError(
            "morphology-spectrum deblending requires supplied template components"
        )
    cursor = 0
    for start, stop in scene.template_slices.tolist():
        if start != cursor or stop <= start:
            raise ValueError(
                "morphology-spectrum deblending requires contiguous non-overlapping template slices"
            )
        cursor = stop
    if cursor != scene.template_data.numel():
        raise ValueError(
            "morphology-spectrum deblending requires template slices to cover template_data"
        )
    _require_deblend_controls(
        max_iterations=max_iterations,
        max_group_size=max_group_size,
        adequacy_sigma=adequacy_sigma,
        failure_policy=failure_policy,
    )
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    if not math.isfinite(backtracking) or not 0 < backtracking < 1:
        raise ValueError("backtracking must be finite and in (0, 1)")
    monotonic_mask = _component_mask(monotonic, scene, name="monotonic")
    symmetric_mask = _component_mask(symmetric, scene, name="symmetric")
    holdout = _validate_holdout_masks(observations, heldout_masks)
    training = _training_observations(observations, holdout)
    initial_scene = scene
    initial_data = scene.template_data.clone()
    current_data = _project_template_data(
        scene,
        initial_data,
        monotonic=monotonic_mask,
        symmetric=symmetric_mask,
    )

    def fit_linear(data: Tensor) -> ForwardPhotometryResult:
        return fit_forced_photometry(
            training,
            _copy_scene(scene, template_data=data),
            solver="nnls",
            background=background,
            footprint_order=footprint_order,
            chunk_size=chunk_size,
            rank_rtol=rank_rtol,
            rank_atol=rank_atol,
        )

    initial_fit = fit_linear(current_data)
    grouping = initial_fit.grouping
    if any(group.numel() > max_group_size for group in grouping.blend_groups):
        raise ValueError("a connected blend group exceeds max_group_size")
    working = _detached_scene(scene)
    working.template_data = current_data.detach()
    exposures = prepare_exposures(working, _detached(training))
    source_images = _source_images(working, exposures, initial_fit, chunk_size)
    diagnostics: list[FactorizationBlendDiagnostics] = []
    for group_index, (sources, group_exposures) in enumerate(
        zip(grouping.blend_groups, grouping.group_exposures, strict=True)
    ):
        members = [int(value) for value in sources.tolist()]
        with torch.no_grad():
            blend = _Blend(
                working,
                exposures,
                sources,
                group_exposures,
                initial_coefficients=initial_fit.coefficients.detach(),
                source_images=source_images,
                solver="nnls",
                background=background,
                padding_arcsec=0.0,
                chunk_size=chunk_size,
            )
        outcome = _factorize_blend(
            blend,
            working,
            current_data,
            lambda data, chosen=set(members): _project_template_data(
                scene,
                data,
                monotonic=monotonic_mask,
                symmetric=symmetric_mask,
                selected_sources=chosen,
            ),
            max_iterations=max_iterations,
            step_size=float(step_size),
            backtracking=float(backtracking),
            step_tolerance=float(step_tolerance),
            objective_tolerance=float(objective_tolerance),
        )
        current_data = outcome.data
        sums = torch.stack(
            [
                current_data[start:stop].sum()
                for start, stop in scene.template_slices.tolist()
            ]
        )
        zero = torch.nonzero(sums <= 0, as_tuple=False).flatten()
        diagnostics.append(
            FactorizationBlendDiagnostics(
                group_index=group_index,
                source_indices=sources,
                component_ids=scene.component_ids[sources],
                converged=outcome.converged,
                iterations=outcome.iterations,
                initial_objective=outcome.initial_objective,
                final_objective=outcome.objective,
                accepted_steps=outcome.accepted_steps,
                final_step_size=outcome.step_size,
                morphology_sums=sums[sources],
                zero_morphology_indices=zero,
                spectrum_gauge_parameter_indices=(
                    initial_fit.diagnostics[group_index].gauge_parameter_indices
                ),
                failure_reason=outcome.failure_reason,
            )
        )
    final_geometry = _copy_scene(scene, template_data=current_data)
    final_fit = fit_linear(current_data)
    spectra = final_geometry._coefficient_rows(final_fit.coefficients)
    fitted_scene = _copy_scene(
        final_geometry,
        coefficients=torch.nan_to_num(spectra, nan=0.0),
    )
    free_morphology = sum(
        max(int(stop - start) - 1, 0) for start, stop in scene.template_slices.tolist()
    )
    adequacy = _adequacy(
        observations,
        final_fit.predictions,
        final_fit.modelled_pixels,
        holdout,
        fitted_parameter_count=(
            final_fit.coefficients.numel()
            + free_morphology
            + sum(value.numel() for value in final_fit.background_coefficients)
        ),
        sigma=adequacy_sigma,
    )
    catalog = Catalog(
        lon=fitted_scene.lon,
        lat=fitted_scene.lat,
        columns={
            **final_fit.catalog.columns,
            "component_id": fitted_scene.component_ids,
            "morphology_code": fitted_scene.morphology_codes,
            "morphology_sum": torch.ones(
                scene.component_count, dtype=scene.dtype, device=scene.device
            ),
        },
    )
    provenance: dict[str, object] = {
        **final_fit.provenance,
        "method": "known-component-nonnegative-morphology-spectrum-block-proximal",
        "component_count_preserved": True,
        "component_ids_preserved": True,
        "source_detection": False,
        "source_birth_death": False,
        "morphology_gauge": "unit-sum",
        "nonnegative_morphology": True,
        "nonnegative_spectrum": True,
        "monotonic_constraint": bool(monotonic_mask.any()),
        "symmetric_constraint": bool(symmetric_mask.any()),
        "heldout_evaluation": holdout is not None,
        "covariance": "conditional-fixed-morphology-active-spectrum-system",
    }
    result = MorphologySpectrumDeblendResult(
        catalog=catalog,
        scene=fitted_scene,
        initial_scene=initial_scene,
        spectra=spectra,
        initial_spectra=scene._coefficient_rows(scene.coefficients),
        morphologies=_template_tuple(scene, current_data),
        initial_morphologies=_template_tuple(scene, initial_data),
        covariance=final_fit.covariance,
        predictions=final_fit.predictions,
        residuals=tuple(
            observation.image
            - _to(prediction, observation.image.device, observation.image.dtype)
            for observation, prediction in zip(
                observations, final_fit.predictions, strict=True
            )
        ),
        grouping=final_fit.grouping,
        diagnostics=tuple(diagnostics),
        linear_diagnostics=tuple(final_fit.diagnostics),
        adequacy=adequacy,
        background_coefficients=final_fit.background_coefficients,
        provenance=provenance,
    )
    failures = [item.failure_reason for item in diagnostics if item.failure_reason]
    if adequacy.inadequate:
        failures.append(adequacy.reason or "inadequate_model")
    if failures and failure_policy == "raise":
        raise KnownComponentFitError(
            "known-component morphology-spectrum fit failed: " + ", ".join(failures),
            result,
        )
    return result


__all__ = [
    "FactorizationBlendDiagnostics",
    "FailurePolicy",
    "FitAdequacyDiagnostics",
    "KnownComponentFitError",
    "MorphologySpectrumDeblendResult",
    "ParametricBlendDiagnostics",
    "ParametricBounds",
    "ParametricDeblendResult",
    "fit_morphology_spectrum_deblending",
    "fit_parametric_deblending",
]
