"""Weight/mask loading helpers shared across mapmaking paths."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from torchfits import read
from ..._robust import nan_median_and_sigma
from ...quality import QualityBit
from ..quality import DQPolicy
from .base import MaskWeightOp
from .image_grid import validate_image_plane_2d
from .noise import sanitize_inverse_variance
from ...device import _to


@dataclass
class ExplicitMaskWeightOp(MaskWeightOp):
    def __init__(self, *, name: str = "explicit_mask_weight") -> None:
        super().__init__(name=name, learned=False)


def _full_precision(plane: Tensor, device: torch.device) -> Tensor:
    """A float32 or float64 plane on ``device`` in its own precision.

    A weight or variance can leave the range of float32 before its image is calibrated.
    """
    if plane.dtype != torch.float64:
        return _to(plane, device=device, dtype=torch.float32)
    if device.type != "mps":
        return plane.to(device=device)
    narrow = plane.to(dtype=torch.float32)
    if bool((torch.isfinite(plane) & ~torch.isfinite(narrow)).any()):
        raise ValueError(
            "MPS has no float64, and a weight or variance is outside the range of "
            "float32; give the data in another unit"
        )
    return narrow.to(device=device)


def _load_or_validate_aux_plane(
    tensor_or_none: Tensor | None,
    path_or_none: str | None,
    hdu: int | str | None,
    *,
    image_shape: tuple[int, int],
    device: torch.device,
    label: str,
    preserve_integer: bool = False,
) -> Tensor | None:
    if tensor_or_none is not None:
        plane = validate_image_plane_2d(torch.as_tensor(tensor_or_none))
    elif path_or_none is not None:
        plane = validate_image_plane_2d(read(path_or_none, hdu=hdu, device=str(device)))
    else:
        return None
    if tuple(plane.shape) != tuple(image_shape):
        raise ValueError(f"{label} shape must match the observation image shape")
    if preserve_integer and not plane.is_floating_point():
        return plane.to(device=device)
    return _full_precision(plane, device)


def load_image_observation_dq(
    obs: object,
    image: Tensor,
    *,
    device: torch.device,
) -> Tensor | None:
    image_shape = (int(image.shape[0]), int(image.shape[1]))
    dq = _load_or_validate_aux_plane(
        getattr(obs, "dq", None),
        getattr(obs, "dq_path", None),
        getattr(obs, "dq_hdu", "DQ"),
        image_shape=image_shape,
        device=device,
        label="DQ",
        preserve_integer=True,
    )
    effective = (
        torch.zeros(image_shape, dtype=torch.int64, device=device)
        if dq is None
        else DQPolicy._coerce(dq).to(device=device)
    )
    has_quality = dq is not None
    variance_components = []
    for name in ("var_poisson", "var_rnoise", "var_flat"):
        component = getattr(obs, name, None)
        if isinstance(component, Tensor):
            component_t = _full_precision(validate_image_plane_2d(component), device)
            if tuple(component_t.shape) != image_shape:
                raise ValueError(
                    "Variance component shape must match the observation image shape"
                )
            variance_components.append(component_t)
    if variance_components:
        has_quality = True
        total = torch.zeros(image_shape, dtype=torch.float32, device=device)
        valid = torch.ones(image_shape, dtype=torch.bool, device=device)
        for component in variance_components:
            component_valid = torch.isfinite(component) & (component >= 0.0)
            valid = valid & component_valid
            total = total + torch.where(component_valid, component, 0.0)
        valid = valid & (total > 0.0)
        effective = torch.where(
            valid,
            effective,
            effective | int(QualityBit.INVALID_VARIANCE),
        )
    return effective if has_quality else None


def load_image_observation_weight_map(
    obs: object,
    image: Tensor,
    *,
    device: torch.device,
) -> Tensor:
    image_shape = (int(image.shape[0]), int(image.shape[1]))
    weight_map = _to(torch.isfinite(image), dtype=torch.float32, device=device)

    weight_type = str(getattr(obs, "weight_type", "weight") or "weight").strip().lower()
    if weight_type not in {
        "weight",
        "ivm",
        "rms",
        "variance",
        "exptime",
        "expsq",
        "background",
    }:
        raise ValueError(
            f"Unsupported weight_type={weight_type!r}; expected one of "
            "'weight', 'ivm', 'rms', 'variance', 'exptime', 'expsq', 'background'"
        )
    weight_thresh = getattr(obs, "weight_thresh", None)
    if weight_thresh is not None:
        weight_thresh = float(weight_thresh)
        if not math.isfinite(weight_thresh) or weight_thresh < 0.0:
            raise ValueError("weight_thresh must be a finite non-negative float")

    source_weight = _load_or_validate_aux_plane(
        getattr(obs, "weight_map", None),
        getattr(obs, "weight_path", None),
        getattr(obs, "weight_hdu", 0),
        image_shape=image_shape,
        device=device,
        label="Weight map",
    )
    if source_weight is None:
        var_planes = [
            getattr(obs, attr, None)
            for attr in ("var_poisson", "var_rnoise", "var_flat")
            if getattr(obs, attr, None) is not None
        ]
        if var_planes:
            total_var = torch.zeros(image_shape, dtype=torch.float32, device=device)
            valid_var = torch.ones(image_shape, dtype=torch.bool, device=device)
            for vp in var_planes:
                vp_t = _full_precision(
                    validate_image_plane_2d(torch.as_tensor(vp)), device
                )
                if tuple(vp_t.shape) != image_shape:
                    raise ValueError(
                        "Variance component shape must match the observation image shape"
                    )
                valid_var = valid_var & torch.isfinite(vp_t) & (vp_t >= 0.0)
                total_var = total_var + torch.where(
                    torch.isfinite(vp_t) & (vp_t >= 0.0),
                    vp_t,
                    torch.zeros_like(vp_t),
                )
            source_weight = torch.where(
                valid_var & (total_var > 0.0),
                total_var.reciprocal(),
                torch.zeros_like(total_var),
            )

    if source_weight is not None:
        valid_w = torch.isfinite(source_weight) & (source_weight > 0.0)
        if weight_type == "rms":
            if weight_thresh is not None:
                valid_w = valid_w & (source_weight <= weight_thresh)
            source_weight = torch.where(
                valid_w,
                torch.square(source_weight).reciprocal(),
                torch.zeros_like(source_weight),
            )
        elif weight_type == "variance":
            if weight_thresh is not None:
                valid_w = valid_w & (source_weight <= weight_thresh)
            source_weight = torch.where(
                valid_w,
                source_weight.reciprocal(),
                torch.zeros_like(source_weight),
            )
        else:
            if weight_thresh is not None:
                valid_w = valid_w & (source_weight >= weight_thresh)
            source_weight = torch.where(
                valid_w,
                source_weight,
                torch.zeros_like(source_weight),
            )
        weight_map = weight_map * source_weight

    if weight_type in {"exptime", "expsq"}:
        exptime_val = getattr(obs, "exposure_time", None)
        if exptime_val is None:
            hdr = getattr(obs, "header", None)
            kw = getattr(obs, "exposure_time_keyword", None) or "EXPTIME"
            if isinstance(hdr, dict) and kw in hdr:
                exptime_val = float(hdr[kw])
        if exptime_val is not None:
            exptime_f = float(exptime_val)
            if not math.isfinite(exptime_f) or exptime_f <= 0.0:
                raise ValueError("exposure_time must be finite and positive")
            factor = exptime_f * exptime_f if weight_type == "expsq" else exptime_f
            weight_map = weight_map * float(factor)
    elif weight_type == "background":
        finite_vals = _full_precision(image[torch.isfinite(image)], device)
        if finite_vals.numel() >= 2:
            sigma = float(nan_median_and_sigma(finite_vals)[1])
            if math.isfinite(sigma) and sigma > 0.0:
                if device.type != "mps":
                    weight_map = weight_map.to(dtype=torch.float64)
                weight_map = weight_map * float(1.0 / (sigma * sigma))

    mask = _load_or_validate_aux_plane(
        getattr(obs, "mask", None),
        getattr(obs, "mask_path", None),
        getattr(obs, "mask_hdu", 0),
        image_shape=image_shape,
        device=device,
        label="Mask",
        preserve_integer=True,
    )
    if mask is not None:
        good_bits = getattr(obs, "good_bits", None)
        if good_bits is not None:
            dq = _to(mask, device=device, dtype=torch.int64)
            keep = (dq & (~int(good_bits))) == 0
            weight_map = weight_map * keep.to(dtype=torch.float32)
        elif mask.dtype == torch.bool:
            weight_map = weight_map * _to(mask, device=device, dtype=torch.float32)
        else:
            mask_f = _to(mask, device=device, dtype=torch.float32)
            mask_f = torch.where(
                torch.isfinite(mask_f) & (mask_f > 0.0),
                torch.ones_like(mask_f),
                torch.zeros_like(mask_f),
            )
            weight_map = weight_map * mask_f

    dq = load_image_observation_dq(obs, image, device=device)
    if dq is not None:
        policy = getattr(obs, "dq_policy", None) or DQPolicy()
        weight_map = weight_map * policy.usability_mask(dq).to(dtype=torch.float32)

    pb = _load_or_validate_aux_plane(
        getattr(obs, "primary_beam", None),
        getattr(obs, "primary_beam_path", None),
        getattr(obs, "primary_beam_hdu", None),
        image_shape=image_shape,
        device=device,
        label="primary_beam map",
    )
    if pb is not None:
        pb = torch.where(torch.isfinite(pb) & (pb > 0.0), pb, torch.zeros_like(pb))
        weight_map = weight_map * pb

    scalar_weight = float(getattr(obs, "weight", 1.0))
    if not math.isfinite(scalar_weight):
        raise ValueError("observation weight must be finite")
    scalar = torch.tensor(scalar_weight, dtype=weight_map.dtype, device=device)
    return weight_map * sanitize_inverse_variance(scalar)
