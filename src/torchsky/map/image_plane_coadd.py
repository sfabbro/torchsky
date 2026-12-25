"""Image-plane-first mapmaking primitives."""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torchfits import write

from ..spectral import (
    SpectralAxis,
)
from ..sphere.moc import MOC
from ..wcs.core import WCS, _sky_wcs

# Header probe for area scaling: recoverable failures when reading metadata only.
from .observation import (
    ApertureUncertainty,
    CubeResult,
    ImageObservation,
    MapResult,
    MultibandResult,
    Observation,
    ObservationLike,
    OutlierConfig,
    PlannedImagePlaneCubeTarget,
    ResampleConfig,
    SkyConfig,
    StackConfig,
    Target,
    _as_observations,
)
from .operators.config import (
    MapResamplingKernel,
    MapStackingMethod,
    MapValueSemantics,
)
from .operators.execution import (
    SpatialTilePlan,
    TileAccumulators,
    accumulate_projected_observation,
    accumulator_bytes_per_pixel,
    available_device_memory_bytes,
    finalize_projected_stack,
    masked_median_stack,
    plan_spatial_tiles,
    prepare_image_observation_data,
    resolve_tile_memory_budget_bytes,
    require_exact_median_scratch_capacity,
    require_sigma_clipped_scratch_capacity,
    spilled_exact_median_stack,
    spilled_overlap_background_stack,
    spilled_sigma_clipped_stack,
    stack_inputs_from_projected_observation,
)
from .operators.image_grid import (
    headers_equivalent_for_direct_copy,
    image_shape_hw,
    normalized_header_for_shape,
    target_shape_from_header,
    validate_image_plane_2d,
)
from .operators.pixel_area import (
    pixel_area_arcsec2_map,
    representative_pixel_area_sr,
)
from .operators.resampling import (
    in_bounds_kernel_sum,
    sample_image_plane_batched_channels,
    supports_in_bounds_kernel_sum,
)
from .quality import DQPolicy
from .sky import CrossExposureSkyCorrector, MeshSkyEstimator
from .spectral_projection import (
    _build_band_metadata,
    _build_spectral_projection,
    _observation_spectral_columns,
)
from .windowing import (
    _LARGE_TAN_WINDOWING_EDGE_SAMPLES,  # noqa: F401
    _LARGE_TAN_WINDOWING_MARGIN_PIXELS,  # noqa: F401
    _LARGE_TAN_WINDOWING_MIN_TARGET_PIXELS,  # noqa: F401
    _build_target_world_grid,
    _prepare_target,
    _PreparedImagePlaneTarget,
    _subtarget_header_for_window,
)


from .calibration import (  # noqa: F401 - re-exported helpers
    _accumulate_variance_weight,
    _apply_observation_calibration,
    _context_provenance,
    _effective_observation_photometric_scale,
    _linear_inverse_variance,
    _load_observation_weight_map,
    _local_noise_correlation_factor,
    _observation_operator_provenance,
    _set_context_bit,
    _should_apply_surface_brightness_area_scaling,
)

from ._noise_units import in_noise_units, restore_result
from .image_plane_common import (
    _coerce_target_header,
    _convert_world_between_wcs,
    _resolve_map_device,
    _validated_drizzle_pixfrac,
    _validated_map_resampling_kernel,
    _validated_map_stacking_method,
    _validated_map_value_semantics,
    load_observation_image_and_header,
)
from .image_plane_projection import (
    _project_observation_to_target,
    _project_observation_to_target_chunk,
)
from .planning import (
    plan,
    plan_image_plane_cube_target,
)
from .sky_matching import _resolve_tile_hw, detect_outliers, match_sky

from ._image_plane_tiling import (  # noqa: F401
    _DEFAULT_TARGET_CACHE_CAPACITY,
    _FOOTPRINT_MARGIN_PIXELS,
    _ObservationFootprint,
    _PreparedTargetTileCache,
    _convex_hull,
    _obs_target_footprint,
    _observation_footprint_from_header,
    _target_grid_cache_signature,
    _validated_target_cache_capacity,
)
from ._image_plane_uncertainty import (  # noqa: F401
    _observations_have_quality,
    _propagate_aperture_uncertainty,
    _propagate_observation_dq,
    _propagate_observation_variance_components,
)
from ..device import _to

_FINITE_APERTURE_COVARIANCE_KERNELS = frozenset(
    {
        "nearest",
        "bilinear",
        "bicubic",
        "lanczos2",
        "lanczos3",
        "lanczos4",
        "lanczos5",
        "mitchell_netravali",
        "catmull_rom",
        "drizzle_point",
        "drizzle_square",
        "drizzle_turbo",
        "drizzle_gaussian",
        "drizzle_lanczos2",
        "drizzle_lanczos3",
        "conservative_polygon",
        "splat_point",
        "splat_box",
    }
)


def _prepare_canvas_tile(
    sub_header: dict,
    tile_shape: tuple[int, int],
    *,
    device: torch.device,
    canvas_shape: tuple[int, int],
    origin_yx: tuple[int, int],
    value_semantics: MapValueSemantics,
    representative_pixel_area_sr: float | None,
) -> _PreparedImagePlaneTarget:
    prepared = _prepare_target(
        header=sub_header,
        target_wcs=_sky_wcs(sub_header),
        target_shape=tile_shape,
        device=device,
        canvas_shape=canvas_shape,
        canvas_origin_yx=origin_yx,
        include_pixel_area=(value_semantics == "flux"),
        include_representative_pixel_area=False,
        # Quadrature world grids are built on demand for the footprint window
        # of each observation (and never for the interpolated mapping), not
        # for the whole canvas tile.
        include_quadrature=False,
        include_world_grid=False,
    )
    prepared.representative_pixel_area_sr = representative_pixel_area_sr
    return prepared


# A tile is skipped only when it lies outside the convex hull of the sampled
# outline by more than this margin plus one pixel of slack.


# Test hook: True/False force host-resident (staged) accumulators on any device.
_FORCE_HOST_ACCUMULATORS: bool | None = None
# Full-size accumulators move to the host when they exceed this fraction of the
# memory budget (accelerator compute devices only).
_HOST_ACCUMULATOR_BUDGET_FRACTION = 0.25


# A tiled coadd hands its host-resident maps back to the compute device only if they
# take at most this fraction of the memory the device can still allocate.
_RESTORE_DEVICE_MEMORY_FRACTION = 0.9


def _restore_to_compute_device(
    device: torch.device,
    tensors: Sequence[Tensor | None],
    *,
    label: str,
) -> list[Tensor | None]:
    """Return *tensors* on *device*, or unchanged (with a warning) if they do not fit.

    A tiled coadd on an accelerator accumulates on the host and so ends with host
    tensors.  An untiled coadd returns tensors on the requested device, so the tiled
    result is moved back to be interchangeable with it.  The move is all-or-nothing
    per group: if the group is larger than the free device memory (or the copy runs
    out of memory) the tensors stay on the host and a ``RuntimeWarning`` says so.
    """
    pending = [t for t in tensors if t is not None and t.device != device]
    if not pending:
        return list(tensors)
    needed = sum(int(t.numel()) * int(t.element_size()) for t in pending)
    available = available_device_memory_bytes(device)
    reason = None
    if available is not None and needed > _RESTORE_DEVICE_MEMORY_FRACTION * available:
        reason = (
            f"{needed / 2**30:.2f} GiB needed but only {available / 2**30:.2f} GiB "
            f"free on {device}"
        )
    else:
        try:
            return [None if t is None else t.to(device=device) for t in tensors]
        except torch.OutOfMemoryError:
            reason = f"copy to {device} ran out of memory"
    warnings.warn(
        f"coadd_image_plane: the tiled {label} stay on the host ({reason}); the "
        f"result is not on the requested device {device}. Move them explicitly, or "
        "use a smaller target / more device memory to get device-resident maps.",
        RuntimeWarning,
        stacklevel=4,
    )
    return list(tensors)


def _coadd_image_plane_spatial_tiles(
    observations: Sequence[ImageObservation],
    *,
    first_image: Tensor,
    first_header: dict,
    header_dict: dict,
    target_shape: tuple[int, int],
    tile_height: int,
    tile_width: int,
    output_path: str | None,
    resampling_kernel: MapResamplingKernel,
    value_semantics: MapValueSemantics,
    stacking_method: MapStackingMethod,
    drizzle_pixfrac: float,
    clip_sigma: float,
    clip_iterations: int,
    map_device: torch.device,
    target_cache_capacity: int,
    scratch_dir: str | Path | None = None,
    background_estimator: Callable[[Tensor, Tensor | None], Tensor] | None = None,
    cross_exposure_sky_corrector: CrossExposureSkyCorrector | None = None,
    propagate_variance: bool = True,
    host_accumulators: bool | None = None,
    tile_memory_budget_bytes: int | None = None,
) -> MapResult:
    """Accumulate a large map with tile-bounded projection intermediates.

    Observation-major: each observation is loaded and calibrated once, then
    projected onto only the tiles its footprint overlaps.  The full-size
    accumulators live on the host when *host_accumulators* is true (default: on an
    accelerator when they would take more than a quarter of the memory budget);
    only the window each projection touches is copied to the compute device and
    back.  Finalization runs per tile, so no full-size array is ever created on
    the compute device.
    """
    if not observations:
        raise ValueError("At least one observation is required")
    H, W = int(target_shape[0]), int(target_shape[1])
    th = max(int(tile_height), 1)
    tw = max(int(tile_width), 1)
    device = map_device
    full_target_wcs = _sky_wcs(header_dict)
    if _FORCE_HOST_ACCUMULATORS is not None:
        host_accumulators = _FORCE_HOST_ACCUMULATORS
    elif host_accumulators is None:
        host_accumulators = bool(
            device.type != "cpu"
            and H
            * W
            * accumulator_bytes_per_pixel(
                len(observations),
                value_semantics=value_semantics,
                propagate_variance=propagate_variance,
                include_context=False,
            )
            > _HOST_ACCUMULATOR_BUDGET_FRACTION
            * resolve_tile_memory_budget_bytes(
                device, budget_bytes=tile_memory_budget_bytes
            )
        )
    storage_device = torch.device("cpu") if host_accumulators else device
    # The context bitmask is bookkeeping with one int64 plane per 32 inputs; at survey
    # tile sizes it dominates accelerator memory (280 inputs on 10k x 10k = 7.2 GB),
    # so tiled accumulation keeps it host-resident and fills it tile by tile.
    full_context = torch.zeros(
        (math.ceil(len(observations) / 32), H, W),
        dtype=torch.int64,
        device="cpu",
    )
    mosaic_surface_brightness_area_scaling: bool | None = None
    if value_semantics == "surface_brightness" and stacking_method == "weighted_mean":
        mosaic_surface_brightness_area_scaling = (
            _should_apply_surface_brightness_area_scaling(
                observations,
                target_header=header_dict,
                target_shape=target_shape,
                first_header=dict(first_header),
            )
        )
    mosaic_representative_area_sr = (
        representative_pixel_area_sr(full_target_wcs, target_shape, device=device)
        if mosaic_surface_brightness_area_scaling
        else None
    )
    target_cache = _PreparedTargetTileCache(
        capacity=target_cache_capacity,
        target_header=header_dict,
        canvas_shape=(H, W),
        device=device,
        value_semantics=value_semantics,
        representative_pixel_area_sr=mosaic_representative_area_sr,
    )

    if cross_exposure_sky_corrector is not None and len(observations) == 1:
        cross_exposure_sky_corrector = None

    if cross_exposure_sky_corrector is not None:
        read_dev = str(device)
        full_pixel_area = None
        if value_semantics == "flux":
            full_pixel_area = pixel_area_arcsec2_map(
                full_target_wcs, target_shape, device=device
            )

        def overlap_contributions():
            for obs_idx, obs in enumerate(observations):
                if obs_idx == 0:
                    image = validate_image_plane_2d(first_image).to(device=device)
                    header_dict_obs = dict(first_header)
                else:
                    image, header_dict_obs = load_observation_image_and_header(
                        obs, device=read_dev
                    )
                    image = image.to(device=device)
                prepared_observation = prepare_image_observation_data(
                    obs,
                    image,
                    device=device,
                    resampling_kernel=resampling_kernel,
                    load_weight_map_fn=_load_observation_weight_map,
                    apply_calibration_fn=_apply_observation_calibration,
                    background_estimator=background_estimator,
                )
                source_wcs = _sky_wcs(header_dict_obs)
                footprint = _obs_target_footprint(
                    source_wcs,
                    (int(image.shape[0]), int(image.shape[1])),
                    full_target_wcs,
                )
                for y0 in range(0, H, th):
                    for x0 in range(0, W, tw):
                        y1, x1 = min(y0 + th, H), min(x0 + tw, W)
                        if footprint is not None and not footprint.intersects(
                            y0, y1, x0, x1
                        ):
                            continue
                        tile_shape = (y1 - y0, x1 - x0)
                        sub_header, _ = _subtarget_header_for_window(
                            header_dict,
                            full_shape=(H, W),
                            y0=y0,
                            y1=y1,
                            x0=x0,
                            x1=x1,
                        )
                        need_prepared_target = (
                            value_semantics == "flux"
                            or tuple(image.shape) != tile_shape
                            or not headers_equivalent_for_direct_copy(
                                header_dict_obs, sub_header
                            )
                        )
                        prepared_target = (
                            target_cache.get_or_prepare(
                                sub_header,
                                tile_shape,
                                bounds=(y0, y1, x0, x1),
                            )
                            if need_prepared_target
                            else None
                        )
                        projected = _project_observation_to_target_chunk(
                            obs,
                            image=image,
                            header_dict_obs=header_dict_obs,
                            source_wcs=source_wcs,
                            prepared_observation=prepared_observation,
                            prepared_target=prepared_target,
                            target_header=sub_header,
                            target_shape=tile_shape,
                            device=device,
                            footprint_order=None,
                            resampling_kernel=resampling_kernel,
                            value_semantics=value_semantics,
                            drizzle_pixfrac=drizzle_pixfrac,
                            background_estimator=None,
                            propagate_variance=propagate_variance,
                        )
                        if projected.target_window is None:
                            global_window = (y0, y1, x0, x1)
                            pixel_area = (
                                None
                                if prepared_target is None
                                else prepared_target.pixel_area
                            )
                        else:
                            py0, py1, px0, px1 = projected.target_window
                            global_window = (
                                y0 + py0,
                                y0 + py1,
                                x0 + px0,
                                x0 + px1,
                            )
                            pixel_area = (
                                None
                                if prepared_target is None
                                or prepared_target.pixel_area is None
                                else prepared_target.pixel_area[py0:py1, px0:px1]
                            )
                        projected_numer = projected.numer
                        projected_weight = projected.weight
                        projected_variance = projected.variance_weight
                        if stacking_method == "median":
                            projected_numer, projected_weight = (
                                stack_inputs_from_projected_observation(
                                    projected.numer,
                                    projected.weight,
                                    stacking_method="median",
                                    value_semantics=value_semantics,
                                    pixel_area=pixel_area,
                                )
                            )
                            projected_variance = None
                        yield (
                            obs_idx,
                            projected_numer,
                            projected_weight,
                            projected_variance,
                            projected.overlap,
                            global_window,
                        )
                del prepared_observation, image

        spilled = spilled_overlap_background_stack(
            overlap_contributions(),
            n_observations=len(observations),
            shape=target_shape,
            stacking_method=stacking_method,
            value_semantics=value_semantics,
            corrector=cross_exposure_sky_corrector,
            scratch_dir=scratch_dir,
            output_device=device,
            tile_hw=(th, tw),
            pixel_area=full_pixel_area,
        )
        full_data = spilled.data
        full_weight = spilled.weight
        full_overlap = spilled.overlap_count
        full_context = spilled.context
        full_inverse_variance = (
            _linear_inverse_variance(
                spilled.normalization,
                spilled.variance_weight,
                value_semantics=value_semantics,
                pixel_area=full_pixel_area,
            )
            if spilled.variance_weight is not None
            else None
        )
        full_correlation_factor = (
            _local_noise_correlation_factor(
                spilled.normalization,
                spilled.variance_weight,
            )
            if spilled.variance_weight is not None
            else None
        )
    elif stacking_method in ("median", "sigma_clipped"):
        if stacking_method == "median":
            require_exact_median_scratch_capacity(
                len(observations),
                (min(th, H), min(tw, W)),
                scratch_dir=scratch_dir,
            )
        else:
            require_sigma_clipped_scratch_capacity(
                len(observations),
                (min(th, H), min(tw, W)),
                scratch_dir=scratch_dir,
            )
        full_data = torch.zeros((H, W), dtype=torch.float32, device=storage_device)
        full_weight = torch.zeros((H, W), dtype=torch.float32, device=storage_device)
        full_inverse_variance: Tensor | None = None
        full_correlation_factor: Tensor | None = None
        full_overlap = torch.zeros((H, W), dtype=torch.int32, device=storage_device)
        # Outlines from the headers alone, so a tile only stacks the exposures that
        # can reach it instead of reprojecting (and re-reading) every exposure per tile.
        footprints = [
            _observation_footprint_from_header(
                obs, dict(first_header) if obs_idx == 0 else None, full_target_wcs
            )
            for obs_idx, obs in enumerate(observations)
        ]
        for y0 in range(0, H, th):
            for x0 in range(0, W, tw):
                y1, x1 = min(y0 + th, H), min(x0 + tw, W)
                subset = [
                    obs_idx
                    for obs_idx, fp in enumerate(footprints)
                    if fp is None or fp.intersects(y0, y1, x0, x1)
                ]
                if not subset:
                    continue
                sub_header, _ = _subtarget_header_for_window(
                    header_dict,
                    full_shape=(H, W),
                    y0=y0,
                    y1=y1,
                    x0=x0,
                    x1=x1,
                )
                sub = coadd_image_plane(
                    [observations[obs_idx] for obs_idx in subset],
                    target_header=sub_header,
                    output_path=None,
                    footprint_order=None,
                    resampling_kernel=resampling_kernel,
                    value_semantics=value_semantics,
                    stacking_method=stacking_method,
                    drizzle_pixfrac=drizzle_pixfrac,
                    clip_sigma=clip_sigma,
                    clip_iterations=clip_iterations,
                    spatial_tile_hw=None,
                    surface_brightness_area_scaling=(
                        mosaic_surface_brightness_area_scaling
                    ),
                    device=map_device,
                    scratch_dir=scratch_dir,
                    background_estimator=background_estimator,
                    cross_exposure_sky_corrector=None,
                    propagate_variance=propagate_variance,
                    _inner_tile=True,
                )
                full_data[y0:y1, x0:x1] = sub.data.to(device=storage_device)
                full_weight[y0:y1, x0:x1] = sub.weight.to(device=storage_device)
                if sub.inverse_variance is not None:
                    if full_inverse_variance is None:
                        full_inverse_variance = torch.zeros_like(full_weight)
                    full_inverse_variance[y0:y1, x0:x1] = sub.inverse_variance.to(
                        device=storage_device
                    )
                if sub.correlation_factor is not None:
                    if full_correlation_factor is None:
                        full_correlation_factor = torch.zeros_like(full_weight)
                    full_correlation_factor[y0:y1, x0:x1] = sub.correlation_factor.to(
                        device=storage_device
                    )
                if sub.overlap_count is not None:
                    full_overlap[y0:y1, x0:x1] = sub.overlap_count.to(
                        device=storage_device
                    )
                if sub.context is not None:
                    sub_context = sub.context.to(device=full_context.device)
                    if len(subset) == len(observations):
                        full_context[:, y0:y1, x0:x1] = sub_context
                    else:
                        # Sub-call bit k is exposure subset[k]: move it to its own bit.
                        for k, obs_idx in enumerate(subset):
                            bit = (sub_context[k // 32] >> (k % 32)) & 1
                            full_context[obs_idx // 32, y0:y1, x0:x1] |= bit << (
                                obs_idx % 32
                            )
    else:
        with_variance = propagate_variance and stacking_method == "weighted_mean"
        acc = TileAccumulators(
            (H, W),
            compute_device=device,
            storage_device=storage_device,
            with_variance=with_variance,
            staged=True if _FORCE_HOST_ACCUMULATORS else None,
        )
        variance_available = with_variance
        read_dev = str(device)
        for obs_idx, obs in enumerate(observations):
            if obs_idx == 0:
                image = validate_image_plane_2d(first_image).to(device=device)
                header_dict_obs = dict(first_header)
            else:
                image, header_dict_obs = load_observation_image_and_header(
                    obs, device=read_dev
                )
                image = image.to(device=device)
            prepared_observation = prepare_image_observation_data(
                obs,
                image,
                device=device,
                resampling_kernel=resampling_kernel,
                load_weight_map_fn=_load_observation_weight_map,
                apply_calibration_fn=_apply_observation_calibration,
                background_estimator=background_estimator,
            )
            source_wcs = _sky_wcs(header_dict_obs)
            footprint = _obs_target_footprint(
                source_wcs, (int(image.shape[0]), int(image.shape[1])), full_target_wcs
            )
            for y0 in range(0, H, th):
                for x0 in range(0, W, tw):
                    y1, x1 = min(y0 + th, H), min(x0 + tw, W)
                    if footprint is not None and not footprint.intersects(
                        y0, y1, x0, x1
                    ):
                        continue
                    tile_shape = (y1 - y0, x1 - x0)
                    sub_header, _ = _subtarget_header_for_window(
                        header_dict,
                        full_shape=(H, W),
                        y0=y0,
                        y1=y1,
                        x0=x0,
                        x1=x1,
                    )
                    need_prepared_target = (
                        value_semantics == "flux"
                        or tuple(image.shape) != tile_shape
                        or not headers_equivalent_for_direct_copy(
                            header_dict_obs, sub_header
                        )
                    )
                    prepared_target = (
                        target_cache.get_or_prepare(
                            sub_header,
                            tile_shape,
                            bounds=(y0, y1, x0, x1),
                        )
                        if need_prepared_target
                        else None
                    )
                    projected = _project_observation_to_target_chunk(
                        obs,
                        image=image,
                        header_dict_obs=header_dict_obs,
                        source_wcs=source_wcs,
                        prepared_observation=prepared_observation,
                        prepared_target=prepared_target,
                        target_header=sub_header,
                        target_shape=tile_shape,
                        device=device,
                        footprint_order=None,
                        resampling_kernel=resampling_kernel,
                        value_semantics=value_semantics,
                        drizzle_pixfrac=drizzle_pixfrac,
                        background_estimator=None,
                        propagate_variance=propagate_variance,
                    )
                    pixel_area = None
                    if value_semantics == "flux":
                        assert prepared_target is not None
                        pixel_area = prepared_target.pixel_area
                        if pixel_area is None:
                            raise RuntimeError(
                                "target pixel area is required for flux semantics"
                            )
                        if projected.target_window is not None:
                            py0, py1, px0, px1 = projected.target_window
                            pixel_area = pixel_area[py0:py1, px0:px1]
                    if projected.target_window is None:
                        wy0, wy1, wx0, wx1 = y0, y1, x0, x1
                    else:
                        py0, py1, px0, px1 = projected.target_window
                        wy0, wy1, wx0, wx1 = y0 + py0, y0 + py1, x0 + px0, x0 + px1
                    if projected.variance_weight is None:
                        variance_available = False
                    if wy1 > wy0 and wx1 > wx0:
                        with acc.window(wy0, wy1, wx0, wx1) as (n_w, d_w, o_w, v_w):
                            accumulate_projected_observation(
                                n_w,
                                d_w,
                                o_w,
                                projected_numer=projected.numer,
                                projected_weight=projected.weight,
                                projected_overlap=projected.overlap,
                                stacking_method=stacking_method,
                                value_semantics=value_semantics,
                                pixel_area=pixel_area,
                            )
                            if (
                                v_w is not None
                                and projected.variance_weight is not None
                            ):
                                v_w.add_(projected.variance_weight)
                        _set_context_bit(
                            full_context[:, wy0:wy1, wx0:wx1],
                            obs_idx,
                            projected.overlap > 0,
                            None,
                        )
            del prepared_observation, image

        full_pixel_area = None
        if value_semantics == "flux":
            full_pixel_area = pixel_area_arcsec2_map(
                full_target_wcs, target_shape, device=storage_device
            )
        full_data = torch.zeros((H, W), dtype=torch.float32, device=storage_device)
        full_weight = torch.zeros((H, W), dtype=torch.float32, device=storage_device)
        full_inverse_variance = (
            torch.zeros((H, W), dtype=torch.float32, device=storage_device)
            if variance_available
            else None
        )
        full_correlation_factor = (
            torch.zeros((H, W), dtype=torch.float32, device=storage_device)
            if variance_available
            else None
        )
        full_overlap = acc.overlap
        # Finalize tile by tile: elementwise, so identical to one pass over the
        # canvas, but only a tile ever exists on the compute device.
        for y0 in range(0, H, th):
            for x0 in range(0, W, tw):
                y1, x1 = min(y0 + th, H), min(x0 + tw, W)
                sl = (slice(y0, y1), slice(x0, x1))
                with acc.window(y0, y1, x0, x1, writeback=False) as (
                    n_w,
                    d_w,
                    _o_w,
                    v_w,
                ):
                    pixel_area_tile = (
                        None
                        if full_pixel_area is None
                        else full_pixel_area[sl].to(device=device)
                    )
                    coadd_tile, weight_tile = finalize_projected_stack(
                        n_w,
                        d_w,
                        stacking_method=stacking_method,
                        value_semantics=value_semantics,
                        pixel_area=pixel_area_tile,
                    )
                    full_data[sl] = coadd_tile.to(device=storage_device)
                    full_weight[sl] = weight_tile.to(device=storage_device)
                    if variance_available:
                        assert v_w is not None
                        assert full_inverse_variance is not None
                        assert full_correlation_factor is not None
                        full_inverse_variance[sl] = _linear_inverse_variance(
                            d_w,
                            v_w,
                            value_semantics=value_semantics,
                            pixel_area=pixel_area_tile,
                        ).to(device=storage_device)
                        full_correlation_factor[sl] = _local_noise_correlation_factor(
                            d_w, v_w
                        ).to(device=storage_device)
        del acc
    output_dq = _propagate_observation_dq(
        observations,
        target_header=header_dict,
        target_shape=target_shape,
        resampling_kernel=resampling_kernel,
        value_semantics=value_semantics,
        drizzle_pixfrac=drizzle_pixfrac,
        output_weight=full_weight,
        device=device,
        tile_hw=(th, tw),
        output_device=storage_device,
    )
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        write(output_path, full_data, header=header_dict, overwrite=True)
    provenance = _context_provenance(
        observations,
        resampling_kernel=resampling_kernel,
        value_semantics=value_semantics,
        stacking_method=stacking_method,
        drizzle_pixfrac=drizzle_pixfrac,
        surface_brightness_area_scaling=bool(mosaic_surface_brightness_area_scaling),
        data_dependent_background=(
            background_estimator is not None or cross_exposure_sky_corrector is not None
        ),
        has_correlation_factor=full_correlation_factor is not None,
    )
    provenance["target_tile_cache"] = target_cache.stats()
    provenance["spatial_tiles"] = {
        "tile_hw": (th, tw),
        "host_accumulators": bool(host_accumulators),
    }
    # Same placement as the untiled coadd: results live on the requested device even
    # though the accumulators (and the context words) were kept on the host.
    (
        full_data,
        full_weight,
        full_inverse_variance,
        full_correlation_factor,
        full_overlap,
        output_dq,
    ) = _restore_to_compute_device(
        device,
        [
            full_data,
            full_weight,
            full_inverse_variance,
            full_correlation_factor,
            full_overlap,
            output_dq,
        ],
        label="maps",
    )
    (full_context,) = _restore_to_compute_device(
        device, [full_context], label="context words"
    )
    # None entries stay None and tensors stay tensors across the restore.
    assert full_data is not None and full_weight is not None
    result = MapResult(
        data=full_data,
        weight=full_weight,
        header=header_dict,
        inverse_variance=full_inverse_variance,
        correlation_factor=full_correlation_factor,
        context=full_context,
        provenance=provenance,
        overlap_count=full_overlap,
        coverage_moc=None,
        observation_mocs=None,
        dq=output_dq,
        usability_mask=(full_weight > 0.0) if output_dq is not None else None,
        dq_policy=(
            next(
                (
                    observation.dq_policy
                    for observation in observations
                    if observation.dq_policy is not None
                ),
                DQPolicy(),
            )
            if output_dq is not None
            else None
        ),
    )
    return result


@in_noise_units(restore_result)
def coadd_image_plane(
    observations: Sequence[ImageObservation | ObservationLike],
    *,
    target_header: dict | None = None,
    output_path: str | None = None,
    footprint_order: int | None = None,
    resampling_kernel: MapResamplingKernel = "bilinear",
    value_semantics: MapValueSemantics = "surface_brightness",
    stacking_method: MapStackingMethod = "weighted_mean",
    drizzle_pixfrac: float = 1.0,
    clip_sigma: float = 4.0,
    clip_iterations: int = 3,
    spatial_tile_hw: tuple[int, int] | None = None,
    target_cache_capacity: int = _DEFAULT_TARGET_CACHE_CAPACITY,
    surface_brightness_area_scaling: bool | None = None,
    device: torch.device | str | None = None,
    scratch_dir: str | Path | None = None,
    background_estimator: Callable[[Tensor, Tensor | None], Tensor] | None = None,
    cross_exposure_sky_corrector: CrossExposureSkyCorrector | None = None,
    propagate_variance: bool = True,
    auto_tile: bool = True,
    tile_memory_budget_bytes: int | None = None,
    _inner_tile: bool = False,
) -> MapResult:
    """Coadd image-plane observations onto a common target grid.

    Parameters beyond the resampling and stacking options:

    spatial_tile_hw
        ``(height, width)`` of the tiles the target is processed in.  ``None``
        (default) chooses the tiling automatically from a memory budget (see
        ``auto_tile``); an explicit value is always honoured.  Tiling is
        incompatible with ``footprint_order``.
    auto_tile
        When ``spatial_tile_hw`` is ``None``, estimate the peak working set of the
        single-pass coadd from the kernel, value semantics and target size
        (bytes per output pixel measured on the samplers, see
        :func:`torchsky.map.operators.execution.plan_spatial_tiles`) and tile the
        target only if it would not fit in ``tile_memory_budget_bytes``.  Targets
        that fit are not tiled.  ``False`` forces the single-pass path.  Ignored
        with ``footprint_order`` (the MOC footprint is not defined per tile).
    tile_memory_budget_bytes
        Memory budget of the automatic planner.  The default is
        ``execution.TILE_MEMORY_FRACTION`` (30%) of the free device memory on CUDA
        or of the available host memory (cgroup limit aware) otherwise; the
        ``TORCHSKY_TILE_MEMORY_BUDGET_BYTES`` environment variable and the
        ``execution.TILE_MEMORY_BUDGET_BYTES`` constant override that default.
        When the target is tiled on an accelerator the full-size accumulators are
        host tensors and only tile windows visit the device; the returned maps
        (and context words) are moved back to the requested device at the end,
        exactly like an untiled coadd.  Only if that move would not fit the free
        device memory (or runs out of memory) do the affected tensors stay on the
        host, and a ``RuntimeWarning`` is emitted.
    propagate_variance
        ``True`` (default) propagates the exact diagonal variance of the
        resampling (``inverse_variance`` and ``correlation_factor`` on the result)
        for observations with explicit noise information.  ``False`` skips that
        second sampling pass: ``data``, ``weight``, ``overlap_count`` and
        ``context`` are unchanged, ``inverse_variance`` and
        ``correlation_factor`` are ``None``, and the coadd is faster.  Sigma-clipped
        stacking weights its samples with the propagated variance, so it still
        computes it internally (results unchanged) and only drops the outputs.
    """
    observations = _as_observations(observations)
    if not observations:
        raise ValueError("At least one observation is required")
    if footprint_order is not None and footprint_order < 0:
        raise ValueError("footprint_order must be non-negative")
    resampling_kernel = _validated_map_resampling_kernel(resampling_kernel)
    value_semantics = _validated_map_value_semantics(value_semantics)
    stacking_method = _validated_map_stacking_method(stacking_method)
    drizzle_pixfrac = _validated_drizzle_pixfrac(drizzle_pixfrac)
    clip_sigma = float(clip_sigma)
    clip_iterations = int(clip_iterations)
    target_cache_capacity = _validated_target_cache_capacity(target_cache_capacity)
    if not math.isfinite(clip_sigma) or clip_sigma <= 0.0:
        raise ValueError("clip_sigma must be finite and positive")
    if clip_iterations <= 0:
        raise ValueError("clip_iterations must be positive")
    if stacking_method == "sigma_clipped" and cross_exposure_sky_corrector is not None:
        raise NotImplementedError(
            "sigma_clipped stacking with overlap background rectification is not "
            "yet supported; use background_mode='per-exposure'"
        )

    map_device = _resolve_map_device(device, observations)
    read_dev = str(map_device)
    first = observations[0]
    first_image, first_header = load_observation_image_and_header(
        first, device=read_dev
    )
    if target_header is not None and "CRVAL1" in target_header:
        target_shape = target_shape_from_header(
            target_header,
            fallback=image_shape_hw(first_image.shape),
        )
        header_dict = normalized_header_for_shape(
            dict(target_header),
            target_shape,
            overrides=None,
        )
    else:
        header_dict = normalized_header_for_shape(
            dict(first_header),
            image_shape_hw(first_image.shape),
            overrides=target_header,
        )
        target_shape = target_shape_from_header(
            header_dict,
            fallback=image_shape_hw(first_image.shape),
        )
    device = map_device
    tile_plan: SpatialTilePlan | None = None
    if (
        spatial_tile_hw is None
        and footprint_order is None
        and auto_tile
        and not _inner_tile
    ):
        tile_plan = plan_spatial_tiles(
            (int(target_shape[0]), int(target_shape[1])),
            resampling_kernel=resampling_kernel,
            value_semantics=value_semantics,
            n_observations=len(observations),
            source_pixels=int(first_image.shape[-2]) * int(first_image.shape[-1]),
            device=map_device,
            propagate_variance=propagate_variance
            and stacking_method == "weighted_mean",
            budget_bytes=tile_memory_budget_bytes,
        )
    if (
        spatial_tile_hw is None
        and footprint_order is None
        and cross_exposure_sky_corrector is not None
        and len(observations) > 1
    ):
        # ponytail: one internal tile policy keeps overlap execution bounded;
        # expose tuning only if scorecards show the 1024-pixel default is poor.
        spatial_tile_hw = (
            min(1024, int(target_shape[0])),
            min(1024, int(target_shape[1])),
        )
    if tile_plan is not None and tile_plan.tile_hw is not None:
        spatial_tile_hw = (
            tile_plan.tile_hw
            if spatial_tile_hw is None
            else (
                min(int(spatial_tile_hw[0]), tile_plan.tile_hw[0]),
                min(int(spatial_tile_hw[1]), tile_plan.tile_hw[1]),
            )
        )
    if spatial_tile_hw is not None:
        if footprint_order is not None:
            raise ValueError(
                "spatial_tile_hw is incompatible with footprint_order=... "
                "(MOC accumulation is not defined per tile); omit one of them"
            )
        return _coadd_image_plane_spatial_tiles(
            observations,
            first_image=first_image,
            first_header=first_header,
            header_dict=header_dict,
            target_shape=target_shape,
            tile_height=int(spatial_tile_hw[0]),
            tile_width=int(spatial_tile_hw[1]),
            output_path=output_path,
            resampling_kernel=resampling_kernel,
            value_semantics=value_semantics,
            stacking_method=stacking_method,
            drizzle_pixfrac=drizzle_pixfrac,
            clip_sigma=clip_sigma,
            clip_iterations=clip_iterations,
            map_device=map_device,
            target_cache_capacity=target_cache_capacity,
            scratch_dir=scratch_dir,
            background_estimator=background_estimator,
            cross_exposure_sky_corrector=cross_exposure_sky_corrector,
            propagate_variance=propagate_variance,
            host_accumulators=(
                tile_plan.host_accumulators
                if tile_plan is not None and tile_plan.tile_hw is not None
                else None
            ),
            tile_memory_budget_bytes=tile_memory_budget_bytes,
        )
    if not (
        value_semantics == "surface_brightness" and stacking_method == "weighted_mean"
    ):
        apply_surface_brightness_area_scaling = False
    elif surface_brightness_area_scaling is not None:
        apply_surface_brightness_area_scaling = surface_brightness_area_scaling
    else:
        apply_surface_brightness_area_scaling = (
            _should_apply_surface_brightness_area_scaling(
                observations,
                target_header=header_dict,
                target_shape=target_shape,
                first_header=dict(first_header),
            )
        )
    prepared_target: _PreparedImagePlaneTarget | None = None

    def ensure_prepared_target() -> _PreparedImagePlaneTarget:
        nonlocal prepared_target
        if prepared_target is None:
            prepared_target = _prepare_target(
                header=header_dict,
                target_wcs=_sky_wcs(header_dict),
                target_shape=target_shape,
                device=device,
                include_pixel_area=(value_semantics == "flux"),
                include_representative_pixel_area=apply_surface_brightness_area_scaling,
                include_quadrature=(value_semantics == "flux"),
                include_world_grid=False,
            )
        return prepared_target

    numer = torch.zeros(target_shape, dtype=torch.float32, device=device)
    denom = torch.zeros(target_shape, dtype=torch.float32, device=device)
    variance_available = stacking_method == "weighted_mean" and propagate_variance
    variance_weight = (
        torch.zeros_like(denom)
        if variance_available or stacking_method == "sigma_clipped"
        else None
    )
    overlap_count = torch.zeros(target_shape, dtype=torch.int32, device=device)
    context = torch.zeros(
        (math.ceil(len(observations) / 32), *target_shape),
        dtype=torch.int64,
        device=device,
    )
    observation_mocs: list[MOC] | None = [] if footprint_order is not None else None
    use_spilled_median = (
        stacking_method == "median" and cross_exposure_sky_corrector is None
    )
    use_spilled_sigma = stacking_method == "sigma_clipped"
    median_images: list[Tensor] | None = (
        [] if stacking_method == "median" and not use_spilled_median else None
    )
    median_support: list[Tensor] | None = (
        [] if stacking_method == "median" and not use_spilled_median else None
    )
    projected_store: list[dict] | None = (
        []
        if cross_exposure_sky_corrector is not None and stacking_method != "median"
        else None
    )

    def project_median_observation(
        obs_idx: int,
        obs: ImageObservation,
    ) -> tuple[Tensor, Tensor, Tensor, MOC | None]:
        if obs_idx == 0:
            image = first_image
            header_dict_obs = dict(first_header)
        else:
            image, header_dict_obs = load_observation_image_and_header(
                obs, device=read_dev
            )
        sampled_numer, sampled_weight, overlap, moc = _project_observation_to_target(
            obs,
            image=image,
            header_dict_obs=header_dict_obs,
            prepare_target=ensure_prepared_target,
            target_header=header_dict,
            target_shape=target_shape,
            device=device,
            footprint_order=footprint_order,
            resampling_kernel=resampling_kernel,
            value_semantics=value_semantics,
            drizzle_pixfrac=drizzle_pixfrac,
            background_estimator=background_estimator,
            propagate_variance=False,
        )
        contrib_numer, contrib_weight = stack_inputs_from_projected_observation(
            sampled_numer,
            sampled_weight,
            stacking_method="mean",
            value_semantics=value_semantics,
            pixel_area=(
                ensure_prepared_target().pixel_area
                if value_semantics == "flux"
                else None
            ),
        )
        return contrib_numer, contrib_weight > 0.0, overlap, moc

    def spilled_contributions():
        for obs_idx, obs in enumerate(observations):
            contrib, support, overlap, moc = project_median_observation(obs_idx, obs)
            overlap_count.add_(overlap)
            _set_context_bit(context, obs_idx, overlap > 0, None)
            if observation_mocs is not None and moc is not None:
                observation_mocs.append(moc)
            yield contrib, support

    def project_sigma_observation(
        obs_idx: int,
        obs: ImageObservation,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor | None,
        Tensor,
        MOC | None,
        tuple[int, int, int, int] | None,
    ]:
        if obs_idx == 0:
            image = first_image
            header_dict_obs = dict(first_header)
        else:
            image, header_dict_obs = load_observation_image_and_header(
                obs, device=read_dev
            )
        projected = _project_observation_to_target_chunk(
            obs,
            image=image,
            header_dict_obs=header_dict_obs,
            prepare_target=ensure_prepared_target,
            target_header=header_dict,
            target_shape=target_shape,
            device=device,
            footprint_order=footprint_order,
            resampling_kernel=resampling_kernel,
            value_semantics=value_semantics,
            drizzle_pixfrac=drizzle_pixfrac,
            background_estimator=background_estimator,
            # Sigma clipping weights its samples with the propagated variance, so the
            # pass cannot be skipped there; the outputs are dropped below instead.
            propagate_variance=True,
        )
        values = torch.where(
            projected.weight > 0.0,
            projected.numer / projected.weight,
            torch.zeros_like(projected.numer),
        )
        clip_weight = projected.weight
        clip_variance = projected.variance_weight
        if value_semantics == "flux":
            prepared = ensure_prepared_target()
            if prepared.pixel_area is None:
                raise RuntimeError("target pixel area is required for flux semantics")
            pixel_area = prepared.pixel_area
            if projected.target_window is not None:
                y0, y1, x0, x1 = projected.target_window
                pixel_area = pixel_area[y0:y1, x0:x1]
            pixel_area_squared = torch.square(pixel_area)
            safe_pixel_area_squared = torch.clamp(
                pixel_area_squared,
                min=torch.finfo(pixel_area_squared.dtype).tiny,
            )
            values = pixel_area * values
            clip_weight = clip_weight / safe_pixel_area_squared
            if clip_variance is not None:
                clip_variance = clip_variance / safe_pixel_area_squared
        return (
            values,
            clip_weight,
            clip_variance,
            projected.overlap,
            projected.moc,
            projected.target_window,
        )

    def sigma_clipped_contributions():
        for obs_idx, obs in enumerate(observations):
            values, weights, variance, _overlap, moc, target_window = (
                project_sigma_observation(obs_idx, obs)
            )
            if observation_mocs is not None and moc is not None:
                observation_mocs.append(moc)
            yield values, weights, variance, target_window

    spilled_median_result = None
    if use_spilled_median:
        spilled_median_result = spilled_exact_median_stack(
            spilled_contributions(),
            n_observations=len(observations),
            shape=target_shape,
            scratch_dir=scratch_dir,
            output_device=device,
        )
    spilled_sigma_result = None
    if use_spilled_sigma:
        spilled_sigma_result = spilled_sigma_clipped_stack(
            sigma_clipped_contributions(),
            n_observations=len(observations),
            shape=target_shape,
            clip_sigma=clip_sigma,
            clip_iterations=clip_iterations,
            scratch_dir=scratch_dir,
            output_device=device,
        )

    observation_loop = (
        () if use_spilled_median or use_spilled_sigma else enumerate(observations)
    )
    for obs_idx, obs in observation_loop:
        if stacking_method == "median":
            contrib_numer, support, overlap, moc = project_median_observation(
                obs_idx, obs
            )
            assert median_images is not None and median_support is not None
            median_images.append(contrib_numer)
            median_support.append(support)
            overlap_count = overlap_count + overlap
            _set_context_bit(context, obs_idx, overlap > 0, None)
            if observation_mocs is not None and moc is not None:
                observation_mocs.append(moc)
        else:
            if obs_idx == 0:
                image = first_image
                header_dict_obs = dict(first_header)
            else:
                image, header_dict_obs = load_observation_image_and_header(
                    obs, device=read_dev
                )
            projected = _project_observation_to_target_chunk(
                obs,
                image=image,
                header_dict_obs=header_dict_obs,
                prepare_target=ensure_prepared_target,
                target_header=header_dict,
                target_shape=target_shape,
                device=device,
                footprint_order=footprint_order,
                resampling_kernel=resampling_kernel,
                value_semantics=value_semantics,
                drizzle_pixfrac=drizzle_pixfrac,
                background_estimator=background_estimator,
                propagate_variance=propagate_variance,
            )
            pixel_area = None
            if value_semantics == "flux":
                prepared = ensure_prepared_target()
                if prepared.pixel_area is None:
                    raise RuntimeError(
                        "target pixel area is required for flux semantics"
                    )
                pixel_area = prepared.pixel_area
                if projected.target_window is not None:
                    y0, y1, x0, x1 = projected.target_window
                    pixel_area = pixel_area[y0:y1, x0:x1]
            accumulate_projected_observation(
                numer,
                denom,
                overlap_count,
                projected_numer=projected.numer,
                projected_weight=projected.weight,
                projected_overlap=projected.overlap,
                stacking_method=stacking_method,
                value_semantics=value_semantics,
                pixel_area=pixel_area,
                target_window=projected.target_window,
            )
            if projected.variance_weight is None:
                variance_available = False
            elif variance_available:
                assert (
                    variance_weight is not None
                )  # allocated whenever variance is available
                _accumulate_variance_weight(
                    variance_weight,
                    projected.variance_weight,
                    projected.target_window,
                )
            _set_context_bit(
                context,
                obs_idx,
                projected.overlap > 0,
                projected.target_window,
            )
            if projected_store is not None:
                projected_store.append(
                    {
                        "numer": projected.numer,
                        "weight": projected.weight,
                        "overlap": projected.overlap,
                        "target_window": projected.target_window,
                    }
                )
            if observation_mocs is not None and projected.moc is not None:
                observation_mocs.append(projected.moc)

    if cross_exposure_sky_corrector is not None:
        if stacking_method == "median":
            assert median_images is not None and median_support is not None
            corrector_masks = [~(s > 0.0) for s in median_support]
            corrected = cross_exposure_sky_corrector.correct(
                median_images, corrector_masks
            )
            median_images.clear()
            median_images.extend(corrected)
        else:
            assert projected_store is not None
            images = []
            masks = []
            for ps in projected_store:
                n = ps["numer"]
                w = ps["weight"]
                tw = ps["target_window"]
                img = torch.where(w > 0.0, n / w, torch.zeros_like(n))
                if tw is None:
                    images.append(img)
                    masks.append(~(w > 0.0))
                else:
                    y0, y1, x0, x1 = tw
                    full_img = torch.zeros(
                        target_shape, dtype=img.dtype, device=img.device
                    )
                    full_valid = torch.zeros(
                        target_shape, dtype=torch.bool, device=img.device
                    )
                    if y1 > y0 and x1 > x0:
                        full_img[y0:y1, x0:x1] = img
                        full_valid[y0:y1, x0:x1] = w > 0.0
                    images.append(full_img)
                    masks.append(~full_valid)
            corrected = cross_exposure_sky_corrector.correct(images, masks)
            numer.zero_()
            denom.zero_()
            overlap_count.zero_()
            corr_pixel_area = None
            if value_semantics == "flux":
                prepared = ensure_prepared_target()
                if prepared.pixel_area is None:
                    raise RuntimeError(
                        "target pixel area is required for flux semantics"
                    )
                corr_pixel_area = prepared.pixel_area
            for i, ps in enumerate(projected_store):
                w = ps["weight"]
                overlap_contrib = ps["overlap"]
                tw = ps["target_window"]
                pa_slice = corr_pixel_area
                if tw is None:
                    corr_numer = corrected[i] * w
                else:
                    y0, y1, x0, x1 = tw
                    corr_numer = corrected[i][y0:y1, x0:x1] * w
                    if pa_slice is not None:
                        pa_slice = pa_slice[y0:y1, x0:x1]
                accumulate_projected_observation(
                    numer,
                    denom,
                    overlap_count,
                    projected_numer=corr_numer,
                    projected_weight=w,
                    projected_overlap=overlap_contrib,
                    stacking_method=stacking_method,
                    value_semantics=value_semantics,
                    pixel_area=pa_slice,
                    target_window=tw,
                )

    if stacking_method == "median":
        if spilled_median_result is not None:
            coadd, denom = spilled_median_result
        else:
            assert median_images is not None and median_support is not None
            coadd, denom = masked_median_stack(median_images, median_support)
    elif spilled_sigma_result is not None:
        coadd = spilled_sigma_result.data
        denom = spilled_sigma_result.weight
        normalization = denom
        variance_available = (
            spilled_sigma_result.variance_weight is not None and propagate_variance
        )
        variance_weight = spilled_sigma_result.variance_weight
        overlap_count = spilled_sigma_result.overlap_count
        context = spilled_sigma_result.context
        pixel_area = None
    else:
        pixel_area = None
        if value_semantics == "flux":
            prepared = ensure_prepared_target()
            if prepared.pixel_area is None:
                raise RuntimeError("target pixel area is required for flux semantics")
            pixel_area = prepared.pixel_area
        normalization = denom
        coadd, denom = finalize_projected_stack(
            numer,
            denom,
            stacking_method=stacking_method,
            value_semantics=value_semantics,
            pixel_area=pixel_area,
        )
    inverse_variance = None
    correlation_factor = None
    if stacking_method != "median" and variance_available:
        assert (
            variance_weight is not None
        )  # variance_available implies accumulated weights
        inverse_variance = _linear_inverse_variance(
            normalization,
            variance_weight,
            value_semantics=(
                "surface_brightness"
                if stacking_method == "sigma_clipped"
                else value_semantics
            ),
            pixel_area=pixel_area,
        )
        correlation_factor = _local_noise_correlation_factor(
            normalization,
            variance_weight,
        )
    coverage_moc = None
    if observation_mocs is not None:
        coverage_moc = MOC(torch.empty((0,), dtype=torch.int64))
        for moc in observation_mocs:
            coverage_moc = coverage_moc.union(moc)

    output_dq = (
        None
        if _inner_tile
        else _propagate_observation_dq(
            observations,
            target_header=header_dict,
            target_shape=target_shape,
            resampling_kernel=resampling_kernel,
            value_semantics=value_semantics,
            drizzle_pixfrac=drizzle_pixfrac,
            output_weight=denom,
            device=device,
        )
    )
    result = MapResult(
        data=coadd,
        weight=denom,
        header=header_dict,
        inverse_variance=inverse_variance,
        correlation_factor=correlation_factor,
        context=context,
        provenance=_context_provenance(
            observations,
            resampling_kernel=resampling_kernel,
            value_semantics=value_semantics,
            stacking_method=stacking_method,
            drizzle_pixfrac=drizzle_pixfrac,
            surface_brightness_area_scaling=apply_surface_brightness_area_scaling,
            data_dependent_background=(
                background_estimator is not None
                or cross_exposure_sky_corrector is not None
            ),
            has_correlation_factor=correlation_factor is not None,
        ),
        overlap_count=overlap_count,
        coverage_moc=coverage_moc,
        observation_mocs=tuple(observation_mocs)
        if observation_mocs is not None
        else None,
        dq=output_dq,
        usability_mask=(denom > 0.0) if output_dq is not None else None,
        dq_policy=(
            next(
                (
                    observation.dq_policy
                    for observation in observations
                    if observation.dq_policy is not None
                ),
                DQPolicy(),
            )
            if output_dq is not None
            else None
        ),
    )
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        write(output_path, coadd, header=header_dict, overwrite=True)
    return result


class ImagePlaneMapMaker:
    """Differentiable image-plane coaddition baseline."""

    def __init__(
        self,
        *,
        target_header: dict | None = None,
        resampling_kernel: MapResamplingKernel = "bilinear",
        value_semantics: MapValueSemantics = "surface_brightness",
        stacking_method: MapStackingMethod = "weighted_mean",
        drizzle_pixfrac: float = 1.0,
        clip_sigma: float = 4.0,
        clip_iterations: int = 3,
        spatial_tile_hw: tuple[int, int] | None = None,
        target_cache_capacity: int = _DEFAULT_TARGET_CACHE_CAPACITY,
        device: torch.device | str | None = None,
        scratch_dir: str | Path | None = None,
        background_estimator: Callable[[Tensor, Tensor | None], Tensor] | None = None,
        cross_exposure_sky_corrector: CrossExposureSkyCorrector | None = None,
    ) -> None:
        self.target_header = target_header
        self.resampling_kernel: MapResamplingKernel = _validated_map_resampling_kernel(
            resampling_kernel
        )
        self.value_semantics: MapValueSemantics = _validated_map_value_semantics(
            value_semantics
        )
        self.stacking_method: MapStackingMethod = _validated_map_stacking_method(
            stacking_method
        )
        self.drizzle_pixfrac = _validated_drizzle_pixfrac(drizzle_pixfrac)
        self.clip_sigma = float(clip_sigma)
        self.clip_iterations = int(clip_iterations)
        self.spatial_tile_hw = (
            None
            if spatial_tile_hw is None
            else (int(spatial_tile_hw[0]), int(spatial_tile_hw[1]))
        )
        self.target_cache_capacity = _validated_target_cache_capacity(
            target_cache_capacity
        )
        self.device = device
        self.scratch_dir = scratch_dir
        self.background_estimator = background_estimator
        self.cross_exposure_sky_corrector = cross_exposure_sky_corrector

    def run(
        self,
        observations: Sequence[ImageObservation],
        *,
        output_path: str | None = None,
        device: torch.device | str | None = None,
    ) -> MapResult:
        eff_device = device if device is not None else self.device
        return coadd_image_plane(
            observations,
            target_header=self.target_header,
            output_path=output_path,
            resampling_kernel=self.resampling_kernel,
            value_semantics=self.value_semantics,
            stacking_method=self.stacking_method,
            drizzle_pixfrac=self.drizzle_pixfrac,
            clip_sigma=self.clip_sigma,
            clip_iterations=self.clip_iterations,
            spatial_tile_hw=self.spatial_tile_hw,
            target_cache_capacity=self.target_cache_capacity,
            device=eff_device,
            scratch_dir=self.scratch_dir,
            background_estimator=self.background_estimator,
            cross_exposure_sky_corrector=self.cross_exposure_sky_corrector,
        )


@in_noise_units(restore_result)
def coadd_image_plane_cube(
    observations: Sequence[ImageObservation],
    *,
    target: PlannedImagePlaneCubeTarget | None = None,
    target_header: dict | None = None,
    footprint_order: int | None = None,
    resampling_kernel: MapResamplingKernel = "bilinear",
    value_semantics: MapValueSemantics = "surface_brightness",
    stacking_method: MapStackingMethod = "weighted_mean",
    drizzle_pixfrac: float = 1.0,
    spectral_axis: SpectralAxis | Sequence[float] | Tensor | None = None,
    spectral_bin_edges: Sequence[float] | Tensor | None = None,
    spectral_unit: str = "Angstrom",
    spectral_type: str = "WAVE",
    reference_index: int = 0,
    device: torch.device | str | None = None,
    background_estimator: Callable[[Tensor, Tensor | None], Tensor] | None = None,
    cross_exposure_sky_corrector: CrossExposureSkyCorrector | None = None,
) -> CubeResult:
    if not observations:
        raise ValueError("At least one observation is required")
    if cross_exposure_sky_corrector is not None:
        raise NotImplementedError(
            "cross_exposure_sky_corrector is not yet implemented for cube coaddition; "
            "use coadd_image_plane with per-band observations"
        )
    if target is not None and (
        target_header is not None
        or spectral_axis is not None
        or spectral_bin_edges is not None
        or reference_index != 0
    ):
        raise ValueError(
            "target is mutually exclusive with target_header, spectral_axis, "
            "spectral_bin_edges, and reference_index"
        )
    map_device = _resolve_map_device(device, observations)
    read_dev = str(map_device)
    resampling_kernel = _validated_map_resampling_kernel(resampling_kernel)
    value_semantics = _validated_map_value_semantics(value_semantics)
    stacking_method = _validated_map_stacking_method(stacking_method)
    drizzle_pixfrac = _validated_drizzle_pixfrac(drizzle_pixfrac)
    if stacking_method in ("median", "sigma_clipped"):
        raise ValueError(
            "coadd_image_plane_cube supports median and sigma_clipped only for "
            "single-band image-plane coadds"
        )

    if target is None:
        target = plan_image_plane_cube_target(
            observations,
            reference_index=reference_index,
            header_overrides=target_header,
            spectral_axis=spectral_axis,
            spectral_bin_edges=spectral_bin_edges,
            spectral_unit=spectral_unit,
            spectral_type=spectral_type,
            device=map_device,
        )

    (
        observation_center,
        observation_lower,
        observation_upper,
        observation_filter_center,
        observation_filter_sigma,
        observation_names,
    ) = _observation_spectral_columns(observations)
    projection = _build_spectral_projection(
        observation_center,
        observation_lower,
        observation_upper,
        observation_filter_center,
        observation_filter_sigma,
        target_axis=target.spectral_axis,
        target_edges=target.spectral_bin_edges,
    )
    band_metadata = _build_band_metadata(
        target.spectral_axis,
        target.spectral_bin_edges,
        projection,
        observation_names,
    )

    first_image, first_header = load_observation_image_and_header(
        observations[0],
        device=read_dev,
    )
    device = map_device
    header_dict = dict(target.header)
    target_shape = target.shape
    target_wcs = _sky_wcs(header_dict)
    apply_surface_brightness_area_scaling = (
        value_semantics == "surface_brightness"
        and stacking_method == "weighted_mean"
        and _should_apply_surface_brightness_area_scaling(
            observations,
            target_header=header_dict,
            target_shape=target_shape,
            first_header=dict(first_header),
        )
    )
    prepared_target: _PreparedImagePlaneTarget | None = None

    def ensure_prepared_target() -> _PreparedImagePlaneTarget:
        nonlocal prepared_target
        if prepared_target is None:
            prepared_target = _prepare_target(
                header=header_dict,
                target_wcs=target_wcs,
                target_shape=target_shape,
                device=device,
                include_pixel_area=(value_semantics == "flux"),
                include_representative_pixel_area=apply_surface_brightness_area_scaling,
                include_quadrature=(value_semantics == "flux"),
                include_world_grid=False,
            )
        return prepared_target

    n_band = int(target.spectral_axis.values.numel())
    numer = torch.zeros((n_band, *target_shape), dtype=torch.float32, device=device)
    denom = torch.zeros((n_band, *target_shape), dtype=torch.float32, device=device)
    variance_weight = torch.zeros_like(denom)
    correlation_weight = torch.zeros_like(denom)
    variance_available = stacking_method == "weighted_mean"
    overlap_count = torch.zeros(
        (n_band, *target_shape), dtype=torch.int32, device=device
    )
    coverage_mocs: list[MOC | None] | None = None
    if footprint_order is not None:
        coverage_mocs = [
            MOC(torch.empty((0,), dtype=torch.int64)) for _ in range(n_band)
        ]

    for obs_idx, obs in enumerate(observations):
        if obs_idx == 0:
            image = first_image
            header_dict_obs = dict(first_header)
        else:
            image, header_dict_obs = load_observation_image_and_header(
                obs, device=read_dev
            )
        projected = _project_observation_to_target_chunk(
            obs,
            image=image,
            header_dict_obs=header_dict_obs,
            prepare_target=ensure_prepared_target,
            target_header=header_dict,
            target_shape=target_shape,
            device=device,
            footprint_order=footprint_order,
            resampling_kernel=resampling_kernel,
            value_semantics=value_semantics,
            drizzle_pixfrac=drizzle_pixfrac,
            background_estimator=background_estimator,
        )
        coeffs = _to(projection[obs_idx], device=device, dtype=torch.float32).view(
            n_band, 1, 1
        )
        pixel_area = None
        if value_semantics == "flux":
            prepared = ensure_prepared_target()
            if prepared.pixel_area is None:
                raise RuntimeError("target pixel area is required for flux semantics")
            pixel_area = prepared.pixel_area
            if projected.target_window is not None:
                y0, y1, x0, x1 = projected.target_window
                pixel_area = pixel_area[y0:y1, x0:x1]
        accumulate_projected_observation(
            numer,
            denom,
            overlap_count,
            projected_numer=projected.numer,
            projected_weight=projected.weight,
            projected_overlap=projected.overlap,
            stacking_method=stacking_method,
            value_semantics=value_semantics,
            pixel_area=pixel_area,
            target_window=projected.target_window,
            coeffs=coeffs,
        )
        if projected.variance_weight is None:
            variance_available = False
        elif variance_available:
            _accumulate_variance_weight(
                variance_weight,
                torch.square(coeffs) * projected.variance_weight.unsqueeze(0),
                projected.target_window,
            )
            _accumulate_variance_weight(
                correlation_weight,
                torch.square(coeffs) * projected.weight.unsqueeze(0),
                projected.target_window,
            )
        if coverage_mocs is not None and projected.moc is not None:
            band_indices = torch.nonzero(
                projection[obs_idx] > 0.0, as_tuple=False
            ).flatten()
            for band_idx in band_indices.tolist():
                current = coverage_mocs[band_idx]
                coverage_mocs[band_idx] = (
                    projected.moc if current is None else current.union(projected.moc)
                )

    pixel_area = None
    if value_semantics == "flux":
        prepared = ensure_prepared_target()
        if prepared.pixel_area is None:
            raise RuntimeError("target pixel area is required for flux semantics")
        pixel_area = prepared.pixel_area.unsqueeze(0)
    normalization = denom
    cube, denom = finalize_projected_stack(
        numer,
        denom,
        stacking_method=stacking_method,
        value_semantics=value_semantics,
        pixel_area=pixel_area,
    )
    inverse_variance = (
        _linear_inverse_variance(
            normalization,
            variance_weight,
            value_semantics=value_semantics,
            pixel_area=pixel_area,
        )
        if variance_available
        else None
    )
    correlation_factor = (
        _local_noise_correlation_factor(correlation_weight, variance_weight)
        if variance_available
        else None
    )
    return CubeResult(
        spectral_axis=target.spectral_axis,
        band_metadata=band_metadata,
        data=cube,
        weight=denom,
        header=header_dict,
        spatial_wcs=target_wcs,
        inverse_variance=inverse_variance,
        correlation_factor=correlation_factor,
        overlap_count=overlap_count,
        coverage_mocs=tuple(coverage_mocs) if coverage_mocs is not None else None,
    )


def coadd_image_plane_multiband(
    observations: Sequence[ImageObservation],
    *,
    target_header: dict | None = None,
    footprint_order: int | None = None,
    resampling_kernel: MapResamplingKernel = "bilinear",
    value_semantics: MapValueSemantics = "surface_brightness",
    stacking_method: MapStackingMethod = "weighted_mean",
    spectral_unit: str = "Angstrom",
    spectral_type: str = "WAVE",
    device: torch.device | str | None = None,
) -> MultibandResult:
    cube = coadd_image_plane_cube(
        observations,
        target_header=target_header,
        footprint_order=footprint_order,
        resampling_kernel=resampling_kernel,
        value_semantics=value_semantics,
        stacking_method=stacking_method,
        spectral_axis=None,
        spectral_bin_edges=None,
        spectral_unit=spectral_unit,
        spectral_type=spectral_type,
        device=device,
    )
    return MultibandResult(
        spectral_axis=cube.spectral_axis,
        data=cube.data,
        weight=cube.weight,
        header=cube.header,
        inverse_variance=cube.inverse_variance,
        correlation_factor=cube.correlation_factor,
        overlap_count=cube.overlap_count,
        coverage_mocs=cube.coverage_mocs,
        band_observation_counts=cube.band_metadata.observation_count,
    )


def resample(
    observation: Observation
    | ObservationLike
    | Sequence[Observation | ObservationLike],
    target: Target | Mapping[str, Any] | WCS | None = None,
    *,
    config: ResampleConfig | None = None,
    kernel: MapResamplingKernel | None = None,
    pixfrac: float | None = None,
    semantics: MapValueSemantics | None = None,
    footprint_order: int | None = None,
    device: torch.device | str | None = None,
) -> MapResult | list[MapResult]:
    """Resample one or more observations onto a common target WCS grid without stacking.

    Args:
        observation: One observation or a sequence of observations.
        target: Explicit target geometry, WCS, header, or ``None`` to plan it.
        config: Structured resampling configuration.
        kernel: Resampling kernel override.
        pixfrac: Drizzle footprint fraction.
        semantics: Pixel-value semantics used for area scaling.
        footprint_order: Boundary sampling order used while planning a target.
        device: Optional compute device.

    Returns:
        One map result, or one result per input observation.

    Examples:
        >>> from torchsky.map import resample
        >>> callable(resample)
        True
    """
    cfg = config or ResampleConfig()
    resolved_kernel = kernel if kernel is not None else cfg.kernel
    resolved_pixfrac = pixfrac if pixfrac is not None else cfg.pixfrac
    resolved_semantics = semantics if semantics is not None else cfg.semantics
    single = isinstance(observation, (ImageObservation, ObservationLike))
    obs_list = _as_observations([observation] if single else observation)
    if not obs_list:
        raise ValueError("At least one Observation is required")
    target_header = _coerce_target_header(target)
    if target_header is None and len(obs_list) > 1:
        target_header = dict(plan(obs_list, device=device).header)

    results: list[MapResult] = []
    for obs in obs_list:
        res = coadd_image_plane(
            [obs],
            target_header=target_header,
            footprint_order=footprint_order,
            resampling_kernel=resolved_kernel,
            value_semantics=resolved_semantics,
            stacking_method="weighted_mean",
            drizzle_pixfrac=resolved_pixfrac,
            device=device,
        )
        vp, vr, vf = _propagate_observation_variance_components(
            [obs],
            target_header=res.header,
            target_shape=image_shape_hw(res.data.shape),
            resampling_kernel=resolved_kernel,
            drizzle_pixfrac=resolved_pixfrac,
            value_semantics=resolved_semantics,
            device=res.data.device,
        )
        if vp is not None or vr is not None or vf is not None:
            res = dataclasses.replace(res, var_poisson=vp, var_rnoise=vr, var_flat=vf)
        results.append(res)
    return results[0] if single else results


def blot(
    coadd_or_data: MapResult | Tensor,
    source_or_target: Observation
    | ObservationLike
    | Sequence[Observation | ObservationLike]
    | Target
    | Mapping[str, Any]
    | WCS,
    *,
    target: Observation
    | ObservationLike
    | Sequence[Observation | ObservationLike]
    | Target
    | Mapping[str, Any]
    | WCS
    | None = None,
    kernel: Literal[
        "bilinear", "bicubic", "lanczos2", "lanczos3", "lanczos4", "nearest"
    ] = "bilinear",
    semantics: MapValueSemantics = "surface_brightness",
    device: torch.device | str | None = None,
) -> Tensor | list[Tensor]:
    """Inverse-project (blot) a clean coadd back into one or more distorted exposure frames.

    Supports both:
    - ``blot(coadd_result, observations, kernel=..., semantics=...)``
    - ``blot(coadd_tensor, coadd_wcs_or_header, target=observations, ...)``
    """
    semantics = _validated_map_value_semantics(semantics)
    if kernel not in (
        "bilinear",
        "bicubic",
        "lanczos2",
        "lanczos3",
        "lanczos4",
        "nearest",
    ):
        raise ValueError(
            "blot kernel must be one of 'bilinear', 'bicubic', 'lanczos2', 'lanczos3', 'lanczos4', or 'nearest'"
        )
    if isinstance(coadd_or_data, MapResult):
        coadd_tensor = coadd_or_data.data
        coadd_header = dict(coadd_or_data.header)
        blot_target = source_or_target if target is None else target
    else:
        coadd_tensor = validate_image_plane_2d(coadd_or_data)
        if target is None:
            raise ValueError(
                "When passing a raw Tensor to blot(), specify coadd WCS/header as second argument and target=... as keyword"
            )
        if isinstance(
            source_or_target, (ImageObservation, ObservationLike, Sequence)
        ) and not isinstance(source_or_target, Mapping):
            raise TypeError(
                "Second argument must be coadd Target/header/WCS when first argument is a raw Tensor"
            )
        coerced = _coerce_target_header(source_or_target)
        assert coerced is not None
        coadd_header = coerced
        blot_target = target

    map_device = _resolve_map_device(device, coadd_tensor, source_or_target)
    coadd_img = _to(coadd_tensor, device=map_device, dtype=torch.float32)
    coadd_wcs = _sky_wcs(coadd_header)
    coadd_shape = (int(coadd_img.shape[0]), int(coadd_img.shape[1]))
    h_c, w_c = coadd_shape

    def _blot_single(
        dest: Observation | ObservationLike | Target | Mapping[str, Any] | WCS,
    ) -> Tensor:
        if isinstance(dest, ObservationLike):
            dest = dest.as_observation()
        if isinstance(dest, ImageObservation):
            obs_img, obs_hdr = load_observation_image_and_header(
                dest, device=str(map_device)
            )
            dest_shape = (int(obs_img.shape[0]), int(obs_img.shape[1]))
            dest_hdr = dict(obs_hdr)
        else:
            coerced_dest = _coerce_target_header(dest)
            if coerced_dest is None:
                raise ValueError("blot destination cannot be None")
            dest_hdr = coerced_dest
            dest_shape = target_shape_from_header(dest_hdr, fallback=coadd_shape)
        dest_wcs = _sky_wcs(dest_hdr)
        dest_prep = _prepare_target(
            header=dest_hdr,
            target_wcs=dest_wcs,
            target_shape=dest_shape,
            device=map_device,
            include_pixel_area=(semantics == "flux"),
            include_representative_pixel_area=False,
            include_quadrature=False,
            include_world_grid=False,
        )
        # MPS has no float64: map destination pixels to coadd pixels in float64
        # on the host (as the coadd projection does) and move only the pixel
        # coordinates. A float32 world grid is off by tens of milliarcseconds.
        coordinate_device = (
            torch.device("cpu") if map_device.type == "mps" else map_device
        )
        ra_grid, dec_grid = _build_target_world_grid(
            dest_wcs, dest_shape[0], dest_shape[1], device=coordinate_device
        )
        flat_ra = ra_grid.reshape(-1)
        flat_dec = dec_grid.reshape(-1)
        flat_ra, flat_dec = _convert_world_between_wcs(
            flat_ra, flat_dec, dest_wcs, coadd_wcs
        )
        src_x_flat, src_y_flat = coadd_wcs.world_to_pixel(flat_ra, flat_dec)
        src_x = src_x_flat.reshape(dest_shape)
        src_y = src_y_flat.reshape(dest_shape)
        if coordinate_device != map_device:
            src_x = _to(src_x, device=map_device, dtype=torch.float32)
            src_y = _to(src_y, device=map_device, dtype=torch.float32)
        # A destination pixel with no coadd pre-image (the SIP/TPV inverse did
        # not converge: NaN) lies outside the coadd. Park it beyond every
        # kernel tap so the samplers read nothing for it; ``in_bounds`` drops
        # it and its flux area ratio is zeroed below.
        finite_src = torch.isfinite(src_x) & torch.isfinite(src_y)
        if not bool(finite_src.all()):
            outside = -float(2 * max(h_c, w_c) + 16)
            src_x = torch.where(finite_src, src_x, torch.full_like(src_x, outside))
            src_y = torch.where(finite_src, src_y, torch.full_like(src_y, outside))
        in_bounds = (
            (src_x >= 0.0)
            & (src_x <= float(w_c - 1))
            & (src_y >= 0.0)
            & (src_y <= float(h_c - 1))
        )
        clean_coadd = (
            torch.nan_to_num(coadd_img, nan=0.0, posinf=0.0, neginf=0.0)
            if not bool(torch.isfinite(coadd_img).all())
            else coadd_img
        )
        x_norm = (2.0 * src_x / max(w_c - 1, 1)) - 1.0
        y_norm = (2.0 * src_y / max(h_c - 1, 1)) - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1).to(dtype=torch.float32)
        sampled = sample_image_plane_batched_channels(
            clean_coadd.unsqueeze(0),
            x_src=src_x,
            y_src=src_y,
            grid=grid,
            kernel=kernel,
        )[0]
        # Renormalise the kernel where its taps fall off the coadd edge.
        if supports_in_bounds_kernel_sum(kernel):
            kernel_sum = in_bounds_kernel_sum(
                src_x, src_y, height=h_c, width=w_c, kernel=kernel
            ).to(dtype=sampled.dtype)
            in_bounds = in_bounds & (kernel_sum > torch.finfo(sampled.dtype).eps)
            sampled = sampled / torch.where(
                in_bounds, kernel_sum, torch.ones_like(kernel_sum)
            )
        sampled = torch.where(in_bounds, sampled, torch.zeros_like(sampled))
        if semantics == "flux":
            assert dest_prep.pixel_area is not None
            coadd_area = pixel_area_arcsec2_map(
                coadd_wcs, coadd_shape, device=map_device
            )
            coadd_area_at_dest = (
                F.grid_sample(
                    coadd_area.unsqueeze(0).unsqueeze(0),
                    grid.unsqueeze(0),
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                )
                .squeeze(0)
                .squeeze(0)
            )
            area_ratio = dest_prep.pixel_area / torch.clamp(
                coadd_area_at_dest, min=torch.finfo(torch.float32).tiny
            )
            area_ratio = torch.where(
                finite_src, area_ratio, torch.zeros_like(area_ratio)
            )
            sampled = sampled * area_ratio
        return sampled

    if isinstance(blot_target, Sequence) and not isinstance(
        blot_target, (Mapping, str, bytes)
    ):
        return [_blot_single(item) for item in blot_target]
    return _blot_single(blot_target)  # type: ignore[arg-type]


def _blot_spatial_derivative(blotted: Tensor) -> Tensor:
    """Compute AstroDrizzle / JWST stcal local spatial gradient max(|dI/dx|, |dI/dy|)."""
    H, W = blotted.shape
    padded = (
        F.pad(blotted.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")
        .squeeze(0)
        .squeeze(0)
    )
    dx_left = torch.abs(blotted - padded[1 : H + 1, 0:W])
    dx_right = torch.abs(blotted - padded[1 : H + 1, 2 : W + 2])
    dy_up = torch.abs(blotted - padded[0:H, 1 : W + 1])
    dy_down = torch.abs(blotted - padded[2 : H + 2, 1 : W + 1])
    return torch.maximum(
        torch.maximum(dx_left, dx_right), torch.maximum(dy_up, dy_down)
    )


def _apply_observation_astrometric_shifts(
    observations: Sequence[Observation],
    device: torch.device | str | None,
) -> list[Observation]:
    """Apply DCR and non-sidereal moving-target ephemeris offsets to observation headers."""
    from ..wcs.iau2006 import apply_dcr, apply_ephemeris_offset

    needs_shift = any(
        obs.dcr_zenith_deg is not None
        or (
            obs.tracking_rate is not None
            and obs.mjd_obs is not None
            and obs.reference_mjd is not None
        )
        for obs in observations
    )
    if not needs_shift:
        return list(observations)

    map_device = _resolve_map_device(device, observations)
    read_dev = str(map_device)
    shifted: list[Observation] = []
    for obs in observations:
        if obs.dcr_zenith_deg is None and not (
            obs.tracking_rate is not None
            and obs.mjd_obs is not None
            and obs.reference_mjd is not None
        ):
            shifted.append(obs)
            continue
        img, hdr = load_observation_image_and_header(obs, device=read_dev)
        hdr_copy = dict(hdr)
        ra0 = torch.tensor(float(hdr_copy.get("CRVAL1", 0.0)), dtype=torch.float64)
        dec0 = torch.tensor(float(hdr_copy.get("CRVAL2", 0.0)), dtype=torch.float64)
        if obs.dcr_zenith_deg is not None and obs.wavelength is not None:
            ra0, dec0 = apply_dcr(
                ra0,
                dec0,
                float(obs.wavelength),
                zenith_deg=float(obs.dcr_zenith_deg),
                parallactic_deg=float(obs.dcr_parallactic_deg),
                ref_wavelength_angstrom=float(obs.dcr_ref_wavelength),
                pressure_mbar=float(obs.dcr_pressure_hpa),
                temperature_c=float(obs.dcr_temperature_c),
            )
        if (
            obs.tracking_rate is not None
            and obs.mjd_obs is not None
            and obs.reference_mjd is not None
        ):
            ra0, dec0 = apply_ephemeris_offset(
                ra0,
                dec0,
                dra_cosdec_arcsec_per_hr=float(obs.tracking_rate[0]),
                ddec_arcsec_per_hr=float(obs.tracking_rate[1]),
                mjd_obs=float(obs.mjd_obs),
                reference_mjd=float(obs.reference_mjd),
            )
        hdr_copy["CRVAL1"] = float(ra0.item())
        hdr_copy["CRVAL2"] = float(dec0.item())
        shifted.append(
            dataclasses.replace(
                obs,
                data=img,
                header=hdr_copy,
                wcs=_sky_wcs(hdr_copy),
            )
        )
    return shifted


@in_noise_units(restore_result)
def coadd(
    observations: Sequence[Observation | ObservationLike],
    target: Target | Mapping[str, Any] | WCS | None = None,
    *,
    resample: ResampleConfig | None = None,
    sky: SkyConfig | None = None,
    outliers: OutlierConfig | None = None,
    stack: StackConfig | None = None,
    kernel: MapResamplingKernel | None = None,
    pixfrac: float | None = None,
    semantics: MapValueSemantics | None = None,
    method: MapStackingMethod | None = None,
    clip_sigma: float | None = None,
    clip_iterations: int | None = None,
    footprint_order: int | None = None,
    tile_size: int | tuple[int, int] | None = None,
    spatial_tile_hw: tuple[int, int] | None = None,
    target_cache_capacity: int = _DEFAULT_TARGET_CACHE_CAPACITY,
    surface_brightness_area_scaling: bool | None = None,
    output_path: str | None = None,
    scratch_dir: str | Path | None = None,
    background_estimator: Callable[[Tensor, Tensor | None], Tensor] | None = None,
    cross_exposure_sky_corrector: CrossExposureSkyCorrector | None = None,
    device: torch.device | str | None = None,
) -> MapResult:
    """Unified 2D image-plane mosaic / coadd entry point.

    Accepts either structured configuration objects (``resample``, ``sky``, ``outliers``, ``stack``)
    or direct keyword arguments (``kernel``, ``pixfrac``, ``semantics``, ``method``, ``tile_size``).

    Args:
        observations: Image observations to resample and combine.
        target: Explicit target geometry, WCS, header, or ``None`` to plan it.
        resample: Structured resampling configuration.
        sky: Background-estimation configuration.
        outliers: Outlier-rejection configuration.
        stack: Structured stacking configuration.
        device: Optional compute device.

    Returns:
        Coadded data, weights, coverage, mask, and target metadata.

    Examples:
        >>> from torchsky.map import coadd
        >>> callable(coadd)
        True
    """
    observations = _as_observations(observations)
    r_cfg = resample or ResampleConfig()
    s_cfg = stack or StackConfig()
    resolved_kernel = kernel if kernel is not None else r_cfg.kernel
    resolved_pixfrac = pixfrac if pixfrac is not None else r_cfg.pixfrac
    resolved_semantics = semantics if semantics is not None else r_cfg.semantics
    resolved_method = method if method is not None else s_cfg.method
    resolved_clip_sigma = clip_sigma if clip_sigma is not None else s_cfg.clip_sigma
    resolved_clip_iter = (
        clip_iterations if clip_iterations is not None else s_cfg.clip_iterations
    )
    resolved_area_scaling = (
        surface_brightness_area_scaling
        if surface_brightness_area_scaling is not None
        else r_cfg.area_scaling
    )
    resolved_tile_hw = _resolve_tile_hw(tile_size, spatial_tile_hw, s_cfg)
    resolved_footprint_order = (
        footprint_order if footprint_order is not None else s_cfg.footprint_order
    )
    resolved_scratch = scratch_dir if scratch_dir is not None else s_cfg.scratch_dir

    bg_est = background_estimator
    sky_corr = cross_exposure_sky_corrector
    obs_to_stack = _apply_observation_astrometric_shifts(observations, device)
    target_header = _coerce_target_header(target)
    rejection_log: tuple[dict[str, int], ...] = ()

    if sky is not None and sky.mode != "none" and sky.subtract:
        if sky.mode in ("per_exposure", "local"):
            bg_est = MeshSkyEstimator(
                block_size=sky.mesh_size,
                statistic=sky.stat,
                mesh_filter_size=sky.smooth_scale,
                self_mask_sigma=sky.clip_sigma,
            )
        elif sky.mode in ("global", "global+match") or resolved_method not in (
            "weighted_mean",
            "mean",
            "median",
        ):
            obs_to_stack, _ = match_sky(
                obs_to_stack,
                target=target_header,
                config=sky,
                apply=True,
                device=device,
            )
        elif sky.mode in ("constant", "overlap_constant", "match"):
            sky_corr = CrossExposureSkyCorrector(
                mesh_size=sky.mesh_size,
                regularization=sky.regularization,
                mode="constant",
            )
        elif sky.mode in ("planar", "overlap_planar"):
            sky_corr = CrossExposureSkyCorrector(
                mesh_size=sky.mesh_size,
                regularization=sky.regularization,
                mode="planar",
            )
        elif sky.mode in ("mesh", "overlap_mesh"):
            sky_corr = CrossExposureSkyCorrector(
                mesh_size=sky.mesh_size,
                regularization=sky.regularization,
                mode="mesh",
            )
        else:
            raise ValueError(f"Unsupported SkyConfig.mode: {sky.mode!r}")

    if outliers is not None and outliers.enabled:
        if outliers.parity_mode and resolved_kernel not in {
            "drizzle_point",
            "drizzle_square",
        }:
            raise ValueError(
                "certified outlier parity requires drizzle_point or drizzle_square"
            )
        if outliers.parity_mode and resolved_method != "weighted_mean":
            raise ValueError(
                "certified outlier parity requires weighted_mean final stacking"
            )
        init_coadd = coadd_image_plane(
            obs_to_stack,
            target_header=target_header,
            resampling_kernel=(resolved_kernel if outliers.parity_mode else "bilinear"),
            value_semantics="surface_brightness",
            stacking_method="median" if len(obs_to_stack) >= 3 else "weighted_mean",
            drizzle_pixfrac=resolved_pixfrac,
            device=device,
        )
        if outliers.parity_mode:
            _, obs_to_stack, rejection_log = detect_outliers(
                obs_to_stack,
                init_coadd,
                config=outliers,
                update_masks=True,
                return_logs=True,
                device=device,
            )
        else:
            _, obs_to_stack = detect_outliers(
                obs_to_stack,
                init_coadd,
                config=outliers,
                update_masks=True,
                device=device,
            )

    result = coadd_image_plane(
        obs_to_stack,
        target_header=target_header,
        output_path=output_path,
        footprint_order=resolved_footprint_order,
        resampling_kernel=resolved_kernel,
        value_semantics=resolved_semantics,
        stacking_method=resolved_method,
        drizzle_pixfrac=resolved_pixfrac,
        clip_sigma=resolved_clip_sigma,
        clip_iterations=resolved_clip_iter,
        spatial_tile_hw=resolved_tile_hw,
        target_cache_capacity=target_cache_capacity,
        surface_brightness_area_scaling=resolved_area_scaling,
        device=device,
        scratch_dir=resolved_scratch,
        background_estimator=bg_est,
        cross_exposure_sky_corrector=sky_corr,
    )
    if resolved_method == "weighted_mean":
        vp, vr, vf = _propagate_observation_variance_components(
            obs_to_stack,
            target_header=result.header,
            target_shape=image_shape_hw(result.data.shape),
            resampling_kernel=resolved_kernel,
            drizzle_pixfrac=resolved_pixfrac,
            value_semantics=resolved_semantics,
            device=result.data.device,
        )
        if vp is not None or vr is not None or vf is not None:
            result = dataclasses.replace(
                result, var_poisson=vp, var_rnoise=vr, var_flat=vf
            )
    if rejection_log:
        provenance = dict(result.provenance or {})
        provenance["outlier_rejection"] = {
            "mode": "certified_drizzle_parity",
            "logs": list(rejection_log),
        }
        result = dataclasses.replace(
            result,
            rejection_log=rejection_log,
            usability_mask=result.weight > 0.0,
            provenance=provenance,
        )
    return result


def coadd_multiband(
    observations: Sequence[Observation],
    target: Target | Mapping[str, Any] | WCS | None = None,
    *,
    resample: ResampleConfig | None = None,
    stack: StackConfig | None = None,
    kernel: MapResamplingKernel | None = None,
    semantics: MapValueSemantics | None = None,
    method: MapStackingMethod | None = None,
    footprint_order: int | None = None,
    spectral_unit: str = "Angstrom",
    spectral_type: str = "WAVE",
    device: torch.device | str | None = None,
) -> MultibandResult:
    """Clean multi-band image-plane coadd entry point."""
    r_cfg = resample or ResampleConfig()
    s_cfg = stack or StackConfig()
    obs_shifted = _apply_observation_astrometric_shifts(observations, device)
    return coadd_image_plane_multiband(
        obs_shifted,
        target_header=_coerce_target_header(target),
        footprint_order=footprint_order
        if footprint_order is not None
        else s_cfg.footprint_order,
        resampling_kernel=kernel if kernel is not None else r_cfg.kernel,
        value_semantics=semantics if semantics is not None else r_cfg.semantics,
        stacking_method=method if method is not None else s_cfg.method,
        spectral_unit=spectral_unit,
        spectral_type=spectral_type,
        device=device,
    )


def aperture_uncertainty(
    observations: Sequence[Observation | ObservationLike],
    result: MapResult,
    aperture_weights: Tensor,
    *,
    resample: ResampleConfig | None = None,
    kernel: MapResamplingKernel | None = None,
    pixfrac: float | None = None,
    semantics: MapValueSemantics | None = None,
    spatial_tile_hw: tuple[int, int] | None = None,
    target_cache_capacity: int = _DEFAULT_TARGET_CACHE_CAPACITY,
    surface_brightness_area_scaling: bool | None = None,
    device: torch.device | str | None = None,
) -> ApertureUncertainty:
    """Propagate independent detector noise through one finite map aperture."""
    r_cfg = resample or ResampleConfig()
    return _propagate_aperture_uncertainty(
        _as_observations(observations),
        result,
        aperture_weights,
        resampling_kernel=kernel if kernel is not None else r_cfg.kernel,
        value_semantics=semantics if semantics is not None else r_cfg.semantics,
        drizzle_pixfrac=pixfrac if pixfrac is not None else r_cfg.pixfrac,
        spatial_tile_hw=spatial_tile_hw,
        target_cache_capacity=target_cache_capacity,
        surface_brightness_area_scaling=(
            surface_brightness_area_scaling
            if surface_brightness_area_scaling is not None
            else r_cfg.area_scaling
        ),
        device=device,
    )
