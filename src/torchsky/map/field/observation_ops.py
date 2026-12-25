"""Observation geometry, cropping, and pixel sampling helpers for field fitting."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor

from ...device import _to, require_float64
from ...wcs.core import _sky_wcs
from ..exposure_pose import ExposurePose
from ..operators.psf import psf_support_radius
from .types import FieldObservation, FieldObservationSampling


def wrapped_delta_ra_deg(ra_a_deg: Tensor, ra_b_deg: float) -> Tensor:
    return ((ra_a_deg - float(ra_b_deg) + 180.0) % 360.0) - 180.0


def observation_pixel_to_world(
    observation: FieldObservation,
    x: Tensor,
    y: Tensor,
) -> tuple[Tensor, Tensor]:
    """Map local observation pixels to sky, honoring a native detector model."""
    if observation.detector_to_sky is None:
        # ``WCS.pixel_to_world`` yields an (ra, dec) pair for 2-D celestial WCS.
        return cast(
            tuple[Tensor, Tensor], _sky_wcs(observation.header).pixel_to_world(x, y)
        )
    return observation.detector_to_sky.pixel_to_world(
        x + float(observation.detector_x0_pix),
        y + float(observation.detector_y0_pix),
    )


def header_shape(header: dict, *, fallback: tuple[int, int]) -> tuple[int, int]:
    naxis1 = header.get("NAXIS1")
    naxis2 = header.get("NAXIS2")
    if naxis1 is None or naxis2 is None:
        return fallback
    return int(naxis2), int(naxis1)


def copy_header_with_crop(
    header: dict,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
) -> dict:
    cropped = dict(header)
    cropped["NAXIS1"] = int(width)
    cropped["NAXIS2"] = int(height)
    if "CRPIX1" in cropped:
        cropped["CRPIX1"] = float(cropped["CRPIX1"]) - float(x0)
    if "CRPIX2" in cropped:
        cropped["CRPIX2"] = float(cropped["CRPIX2"]) - float(y0)
    return cropped


def observation_band_key(observation: FieldObservation) -> tuple[object, ...]:
    return (
        observation.band_name,
        observation.spectral_min,
        observation.spectral_max,
        observation.wavelength,
        observation.transmission_center,
    )


def observation_support_mask(observation: FieldObservation) -> Tensor:
    support = torch.isfinite(observation.image)
    if observation.weight is not None:
        support = (
            support & torch.isfinite(observation.weight) & (observation.weight > 0)
        )
    if observation.mask is not None:
        support = support & torch.isfinite(observation.mask) & (observation.mask > 0)
    return support


def observation_weight_sum_scalar(observation: FieldObservation) -> float:
    if observation.weight is not None:
        weight = torch.nan_to_num(
            observation.weight.detach().to(dtype=torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    else:
        weight = torch.ones_like(observation.image, dtype=torch.float32)
    support = observation_support_mask(observation)
    weight = torch.where(
        support, torch.clamp(weight, min=0.0), torch.zeros_like(weight)
    )
    return float(weight.sum().item())


def _coprime_stride(size: int, generator: torch.Generator) -> int:
    """Draw a stride uniformly from the units coprime with ``size``."""
    if size <= 1:
        return 1
    while True:
        candidate = int(torch.randint(1, size, (1,), generator=generator))
        if math.gcd(candidate, size) == 1:
            return candidate


def epoch_permutation(size: int, *, epoch: int) -> Tensor:
    """Stateless affine permutation ``idx(k) = (offset + k*stride) mod size``.

    ``offset`` and a stride coprime to ``size`` are drawn from a local CPU
    generator seeded by ``epoch`` alone, so every epoch value yields one
    fixed order visiting each valid index exactly once. Reshuffling at an
    epoch boundary happens by changing ``epoch`` — never through
    module-level state.
    """
    size = int(size)
    if int(epoch) < 0:
        raise ValueError("epoch must be non-negative")
    if size <= 0:
        return torch.empty(0, dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(epoch))
    offset = int(torch.randint(0, size, (1,), generator=generator))
    stride = _coprime_stride(size, generator)
    steps = torch.arange(size, dtype=torch.int64)
    return (offset + stride * steps) % size


def _select_band_balanced(
    observations: Sequence[FieldObservation],
    *,
    target: int,
    perm,
) -> list[int]:
    """Share ``target`` across band groups using ``perm(n)`` shuffles per group."""
    band_groups: dict[tuple[object, ...], list[int]] = {}
    for idx, observation in enumerate(observations):
        band_groups.setdefault(observation_band_key(observation), []).append(idx)
    ordered_groups = list(band_groups.values())
    if not ordered_groups:
        return []
    selected: list[int] = []
    per_group = max(target // len(ordered_groups), 1)
    remainders: list[int] = []
    for group in ordered_groups:
        order = perm(len(group))
        take = min(len(group), per_group)
        selected.extend(group[i] for i in order[:take])
        remainders.extend(group[i] for i in order[take:])
    if len(selected) < target and remainders:
        extra = perm(len(remainders))[: target - len(selected)]
        selected.extend(remainders[i] for i in extra)
    elif len(selected) > target:
        keep = perm(len(selected))[:target]
        selected = [selected[i] for i in keep]
    return selected


def sample_observation_indices(
    observations: Sequence[FieldObservation],
    *,
    observations_per_step: int | None,
    observation_sampling: FieldObservationSampling,
    generator: torch.Generator,
    epoch: int = 0,
    step_in_epoch: int = 0,
) -> list[int]:
    total = len(observations)
    full_coverage = (
        observations_per_step is None
        or observations_per_step <= 0
        or observations_per_step >= total
    )
    if observation_sampling == "epoch":
        # Deterministic epoch cycles: full coverage returns one complete
        # affine permutation. Partial calls consume disjoint contiguous
        # chunks of a band-interleaved epoch order, so every observation is
        # seen exactly once before the next reshuffle (the final chunk may be
        # smaller than ``observations_per_step``).
        if full_coverage:
            return epoch_permutation(total, epoch=epoch).tolist()
        assert observations_per_step is not None  # else full_coverage
        if int(step_in_epoch) < 0:
            raise ValueError("step_in_epoch must be non-negative")
        band_groups: dict[tuple[object, ...], list[int]] = {}
        for idx, observation in enumerate(observations):
            band_groups.setdefault(observation_band_key(observation), []).append(idx)
        shuffled_groups: list[list[int]] = []
        for group_index, group in enumerate(band_groups.values()):
            order = epoch_permutation(
                len(group), epoch=int(epoch) * 1_000_003 + group_index
            ).tolist()
            shuffled_groups.append([group[i] for i in order])
        order: list[int] = []
        max_group = max((len(group) for group in shuffled_groups), default=0)
        for rank in range(max_group):
            order.extend(group[rank] for group in shuffled_groups if rank < len(group))
        target = int(observations_per_step)
        start = int(step_in_epoch) * target
        if start >= total:
            raise ValueError("step_in_epoch exceeds the number of steps in this epoch")
        return order[start : min(start + target, total)]
    if full_coverage:
        return list(range(total))
    assert observations_per_step is not None  # else full_coverage
    target = int(observations_per_step)

    if observation_sampling == "uniform":
        return torch.randperm(total, generator=generator)[:target].tolist()
    if observation_sampling != "band_balanced":
        raise ValueError(f"unsupported observation_sampling {observation_sampling!r}")
    return _select_band_balanced(
        observations,
        target=target,
        perm=lambda n: torch.randperm(n, generator=generator).tolist(),
    )


def sample_patch_origin(
    observation: FieldObservation,
    *,
    patch_size: int,
    generator: torch.Generator,
) -> tuple[int, int]:
    image = observation.image
    height, width = int(image.shape[-2]), int(image.shape[-1])
    patch = min(int(patch_size), height, width)
    max_y = max(height - patch, 0)
    max_x = max(width - patch, 0)
    support = observation_support_mask(observation)
    support_indices = torch.nonzero(support, as_tuple=False)
    if support_indices.numel() > 0:
        anchor_index = int(
            torch.randint(support_indices.shape[0], (1,), generator=generator).item()
        )
        anchor_y = int(support_indices[anchor_index, 0].item())
        anchor_x = int(support_indices[anchor_index, 1].item())
        y0 = min(max(anchor_y - patch // 2, 0), max_y)
        x0 = min(max(anchor_x - patch // 2, 0), max_x)
        return x0, y0
    x0 = (
        int(torch.randint(max_x + 1, (1,), generator=generator).item())
        if max_x > 0
        else 0
    )
    y0 = (
        int(torch.randint(max_y + 1, (1,), generator=generator).item())
        if max_y > 0
        else 0
    )
    return x0, y0


def crop_field_observation(
    observation: FieldObservation,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
) -> FieldObservation:
    y_slice = slice(int(y0), int(y0) + int(height))
    x_slice = slice(int(x0), int(x0) + int(width))
    return replace(
        observation,
        image=observation.image[y_slice, x_slice],
        header=copy_header_with_crop(
            observation.header,
            x0=int(x0),
            y0=int(y0),
            width=int(width),
            height=int(height),
        ),
        weight=(
            observation.weight[y_slice, x_slice]
            if observation.weight is not None
            else None
        ),
        mask=(
            observation.mask[y_slice, x_slice] if observation.mask is not None else None
        ),
        err=(
            observation.err[y_slice, x_slice] if observation.err is not None else None
        ),
        var_poisson=(
            observation.var_poisson[y_slice, x_slice]
            if observation.var_poisson is not None
            else None
        ),
        var_rnoise=(
            observation.var_rnoise[y_slice, x_slice]
            if observation.var_rnoise is not None
            else None
        ),
        var_flat=(
            observation.var_flat[y_slice, x_slice]
            if observation.var_flat is not None
            else None
        ),
        contamination_prior=(
            observation.contamination_prior[y_slice, x_slice]
            if observation.contamination_prior is not None
            else None
        ),
        amplifier_index=(
            observation.amplifier_index[y_slice, x_slice]
            if observation.amplifier_index is not None
            else None
        ),
        sky_background=(
            observation.sky_background[y_slice, x_slice]
            if observation.sky_background is not None
            else None
        ),
        instrument_background=(
            observation.instrument_background[y_slice, x_slice]
            if observation.instrument_background is not None
            else None
        ),
        detector_background=(
            observation.detector_background[y_slice, x_slice]
            if observation.detector_background is not None
            else None
        ),
        additive_components=tuple(
            replace(component, values=component.values[y_slice, x_slice])
            for component in observation.additive_components
        ),
        detector_x0_pix=float(observation.detector_x0_pix) + int(x0),
        detector_y0_pix=float(observation.detector_y0_pix) + int(y0),
    )


def crop_field_observation_for_training(
    observation: FieldObservation,
    *,
    x0: int,
    y0: int,
    width: int,
    height: int,
    psf_halo: tuple[int, int] | None = None,
) -> FieldObservation:
    """Crop a loss region plus the exact finite PSF support around it."""
    image_height, image_width = map(int, observation.image.shape[-2:])
    core_x0 = max(int(x0), 0)
    core_y0 = max(int(y0), 0)
    core_x1 = min(core_x0 + int(width), image_width)
    core_y1 = min(core_y0 + int(height), image_height)
    if core_x1 <= core_x0 or core_y1 <= core_y0:
        raise ValueError("training crop must overlap the observation")
    halo_y, halo_x = (
        psf_support_radius(observation.psf_spec)
        if psf_halo is None
        else (max(int(psf_halo[0]), 0), max(int(psf_halo[1]), 0))
    )
    crop_x0 = max(core_x0 - halo_x, 0)
    crop_y0 = max(core_y0 - halo_y, 0)
    crop_x1 = min(core_x1 + halo_x, image_width)
    crop_y1 = min(core_y1 + halo_y, image_height)
    cropped = crop_field_observation(
        observation,
        x0=crop_x0,
        y0=crop_y0,
        width=crop_x1 - crop_x0,
        height=crop_y1 - crop_y0,
    )
    core = torch.zeros_like(cropped.image, dtype=torch.bool)
    core[
        core_y0 - crop_y0 : core_y1 - crop_y0,
        core_x0 - crop_x0 : core_x1 - crop_x0,
    ] = True
    if cropped.mask is not None:
        core &= torch.isfinite(cropped.mask) & (cropped.mask > 0)
    cropped.mask = core
    return cropped


def _accepts_keyword(function: Callable[..., object], name: str) -> bool:
    """True when ``function`` declares a parameter called ``name`` that can be passed by keyword."""
    try:
        parameter = inspect.signature(function).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _observation_world_to_pixel(
    observation: FieldObservation,
    ra_deg: Tensor,
    dec_deg: Tensor,
) -> tuple[Tensor, Tensor]:
    """Map sky to local observation pixels; NaN where a point has no pixel position."""
    if observation.detector_to_sky is None:
        return cast(
            tuple[Tensor, Tensor],
            _sky_wcs(observation.header).world_to_pixel(ra_deg, dec_deg),
        )
    inverse = getattr(observation.detector_to_sky, "world_to_pixel", None)
    if not callable(inverse):
        raise ValueError(
            "shared-sky cropping requires detector_to_sky.world_to_pixel for "
            "native observations"
        )
    inverse_call = cast(Callable[..., tuple[Tensor, Tensor]], inverse)
    # A sky point far from this detector is "not on this detector", not an error:
    # transforms that can fail closed (such as TelescopeFrameDetectorToSky) are asked
    # for NaN there, which the crop drops.
    if _accepts_keyword(inverse_call, "fail_closed"):
        px, py = inverse_call(ra_deg, dec_deg, fail_closed=False)
    else:
        px, py = inverse_call(ra_deg, dec_deg)
    return (
        px - float(observation.detector_x0_pix),
        py - float(observation.detector_y0_pix),
    )


def _detector_edge_pixels(height: int, width: int) -> tuple[Tensor, Tensor]:
    """Centres of every edge pixel of a ``height x width`` image (float64)."""
    xs = torch.arange(width, dtype=torch.float64)
    ys = torch.arange(height, dtype=torch.float64)
    x = torch.cat((xs, xs, torch.zeros_like(ys), torch.full_like(ys, float(width - 1))))
    y = torch.cat(
        (torch.zeros_like(xs), torch.full_like(xs, float(height - 1)), ys, ys)
    )
    return x, y


def crop_field_observation_to_shared_sky_patch(
    observation: FieldObservation,
    *,
    reference_observation: FieldObservation,
    x0: int,
    y0: int,
    patch_size: int,
    psf_halo: tuple[int, int] | None = None,
) -> FieldObservation | None:
    patch = max(int(patch_size), 1)
    ref_width = int(reference_observation.image.shape[-1])
    ref_height = int(reference_observation.image.shape[-2])
    x1 = min(int(x0) + patch, ref_width)
    y1 = min(int(y0) + patch, ref_height)
    x0 = max(min(int(x0), x1 - 1), 0)
    y0 = max(min(int(y0), y1 - 1), 0)
    if observation is reference_observation:
        return crop_field_observation_for_training(
            observation,
            x0=x0,
            y0=y0,
            width=x1 - x0,
            height=y1 - y0,
            psf_halo=psf_halo,
        )
    ref_x = torch.tensor(
        [x0, x1 - 1, x0, x1 - 1, 0.5 * (x0 + x1 - 1)],
        dtype=torch.float64,
    )
    ref_y = torch.tensor(
        [y0, y0, y1 - 1, y1 - 1, 0.5 * (y0 + y1 - 1)],
        dtype=torch.float64,
    )
    ra_deg, dec_deg = observation_pixel_to_world(reference_observation, ref_x, ref_y)
    px, py = _observation_world_to_pixel(observation, ra_deg, dec_deg)
    height = int(observation.image.shape[-2])
    width = int(observation.image.shape[-1])
    valid = torch.isfinite(px) & torch.isfinite(py)
    px = px[valid]
    py = py[valid]
    if not bool(valid.all()):
        # Some patch points have no pixel position here: they are off this detector, or
        # beyond the convergence region of its inverse distortion (SIP, TPV, native
        # transforms). The points that do land then do not bound the shared pixels, so add
        # the detector edge pixels whose sky position falls inside the reference patch:
        # the shared region's bounding box is reached on its boundary, which lies on the
        # detector edge or on the patch edge.
        edge_x, edge_y = _detector_edge_pixels(height, width)
        edge_ra, edge_dec = observation_pixel_to_world(observation, edge_x, edge_y)
        ref_px, ref_py = _observation_world_to_pixel(
            reference_observation, edge_ra, edge_dec
        )
        in_patch = (
            (ref_px >= x0 - 0.5)
            & (ref_px < x1 - 0.5)
            & (ref_py >= y0 - 0.5)
            & (ref_py < y1 - 0.5)
        ).to(device=edge_x.device)
        px = torch.cat((px, edge_x[in_patch].to(px)))
        py = torch.cat((py, edge_y[in_patch].to(py)))
    if px.numel() == 0:
        return None
    crop_x0 = max(int(torch.floor(px.min()).item()), 0)
    crop_y0 = max(int(torch.floor(py.min()).item()), 0)
    crop_x1 = min(int(torch.ceil(px.max()).item()) + 1, width)
    crop_y1 = min(int(torch.ceil(py.max()).item()) + 1, height)
    if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
        return None
    cropped = crop_field_observation_for_training(
        observation,
        x0=crop_x0,
        y0=crop_y0,
        width=crop_x1 - crop_x0,
        height=crop_y1 - crop_y0,
        psf_halo=psf_halo,
    )
    if not torch.any(observation_support_mask(cropped)):
        return None
    return cropped


def sample_observation_pixels(
    observation: FieldObservation,
    *,
    num_samples: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, float] | None:
    support = observation_support_mask(observation)
    support_indices = torch.nonzero(support, as_tuple=False)
    if support_indices.numel() == 0:
        return None
    support_count = int(support_indices.shape[0])
    sample_count = max(int(num_samples), 1)
    if support_count >= sample_count:
        sample_ids = torch.randperm(
            support_count,
            generator=generator,
        )[:sample_count]
    else:
        sample_ids = torch.randint(
            support_count,
            (sample_count,),
            generator=generator,
        )
    require_float64(device, what="sample_observation_pixels")
    sampled = support_indices[sample_ids]
    y = _to(sampled[:, 0], dtype=torch.float64, device=device)
    x = _to(sampled[:, 1], dtype=torch.float64, device=device)
    ra_deg, dec_deg = observation_pixel_to_world(observation, x, y)
    image = observation.image.to(device=device)[sampled[:, 0], sampled[:, 1]]
    if observation.weight is not None:
        weight = observation.weight.to(device=device)[sampled[:, 0], sampled[:, 1]]
    else:
        weight = torch.ones_like(image)
    return (
        ra_deg.to(dtype=torch.float32),
        dec_deg.to(dtype=torch.float32),
        image,
        weight.to(dtype=image.dtype),
        support_count,
        observation_weight_sum_scalar(observation),
    )


def avg_pool_map(image: Tensor, *, factor: int) -> Tensor:
    pool = max(int(factor), 1)
    if pool <= 1 or min(int(image.shape[-2]), int(image.shape[-1])) < pool:
        return image
    return (
        F.avg_pool2d(
            image.unsqueeze(0).unsqueeze(0),
            kernel_size=pool,
            stride=pool,
        )
        .squeeze(0)
        .squeeze(0)
    )


def coordinate_grid(
    observation_or_header: FieldObservation | dict,
    *,
    shape: tuple[int, int],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if isinstance(observation_or_header, FieldObservation):
        signature = observation_or_header.coordinate_cache_signature(shape)
        cached_ra = observation_or_header._cached_ra_deg
        cached_dec = observation_or_header._cached_dec_deg
        if (
            observation_or_header.detector_to_sky is None
            and cached_ra is not None
            and cached_dec is not None
        ):
            if observation_or_header._cached_coordinate_signature == signature:
                output_dtype = (
                    torch.float32 if device.type == "mps" else cached_ra.dtype
                )
                return (
                    _to(cached_ra, device=device, dtype=output_dtype),
                    _to(cached_dec, device=device, dtype=output_dtype),
                )
            observation_or_header.clear_coordinate_cache()
    else:
        signature = None

    header = (
        observation_or_header.header
        if isinstance(observation_or_header, FieldObservation)
        else observation_or_header
    )
    height, width = header_shape(header, fallback=shape)
    grid_device = torch.device("cpu") if device.type == "mps" else device
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float64, device=grid_device),
        torch.arange(width, dtype=torch.float64, device=grid_device),
        indexing="ij",
    )
    if isinstance(observation_or_header, FieldObservation):
        ra_deg, dec_deg = observation_pixel_to_world(observation_or_header, x, y)
    else:
        ra_deg, dec_deg = _sky_wcs(header).pixel_to_world(x, y)

    if (
        isinstance(observation_or_header, FieldObservation)
        and observation_or_header.detector_to_sky is None
    ):
        observation_or_header._cached_ra_deg = ra_deg.cpu()
        observation_or_header._cached_dec_deg = dec_deg.cpu()
        observation_or_header._cached_coordinate_signature = signature

    output_dtype = torch.float32 if device.type == "mps" else ra_deg.dtype
    return (
        _to(ra_deg, device=device, dtype=output_dtype),
        _to(dec_deg, device=device, dtype=output_dtype),
    )


def apply_exposure_pose_to_sky_grid(
    ra_deg: Tensor,
    dec_deg: Tensor,
    observation: FieldObservation,
    exposure_pose: ExposurePose | None,
) -> tuple[Tensor, Tensor]:
    if exposure_pose is None:
        return ra_deg, dec_deg
    center_ra = float(observation.header.get("CRVAL1", 0.0))
    center_dec = float(observation.header.get("CRVAL2", 0.0))
    return exposure_pose.apply_to_world(
        ra_deg, dec_deg, center_ra_deg=center_ra, center_dec_deg=center_dec
    )


__all__ = [
    "apply_exposure_pose_to_sky_grid",
    "avg_pool_map",
    "coordinate_grid",
    "copy_header_with_crop",
    "crop_field_observation",
    "crop_field_observation_for_training",
    "crop_field_observation_to_shared_sky_patch",
    "epoch_permutation",
    "header_shape",
    "observation_band_key",
    "observation_pixel_to_world",
    "observation_support_mask",
    "observation_weight_sum_scalar",
    "sample_observation_indices",
    "sample_observation_pixels",
    "sample_patch_origin",
    "wrapped_delta_ra_deg",
]
