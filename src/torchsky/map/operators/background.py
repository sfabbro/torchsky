"""Background operators shared across mapmaking and field rendering."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
from typing import Literal, cast

import torch
from torch import Tensor, nn

from .adaptive_axes import AdaptiveSpatioSpectralTemporalEncoder
from .base import BackgroundOp
from .learned_kernel import SpatioSpectralTemporalEncoder
from ..._dtype import work_dtype
from ..._robust import nan_median_and_sigma
from ...device import _to


class AdditiveStage(str, Enum):
    """Placement in the response graph, including currently unsupported physics."""

    SAMPLED_RESPONSE_INPUT = "sampled_response_input"
    CALIBRATED_OUTPUT = "calibrated_output"
    PHOTON_ILLUMINATION = "photon_illumination"
    DARK_CHARGE = "dark_charge"
    READ_OFFSET = "read_offset"


class AdditiveFrame(str, Enum):
    SAMPLED_SKY = "sampled_sky"
    DETECTOR = "detector"


class AdditiveProcessingState(str, Enum):
    CALIBRATED_IMAGE = "calibrated_image"
    RAW_READS = "raw_reads"


@dataclass(frozen=True)
class AdditiveComponent:
    """A signed mean plane with explicit placement and radiometric convention.

    ``sampled_response_input`` is already sampled/integrated on the observation's
    native grid in the scene's band-integrated units. It receives the existing
    discrete, achromatic PSF, not a continuous photon/pixel response. No spectral,
    area, time, gain or flat conversion is inferred. ``calibrated_output`` is a
    residual in the observed detector product's units and bypasses that PSF.
    Both are deterministic mean terms: neither adds shot noise or read covariance.
    Physical illumination/charge/read stages are reserved and fail closed at use.
    """

    values: Tensor
    stage: AdditiveStage
    coordinate_frame: AdditiveFrame
    value_unit: str
    value_semantics: str
    processing_state: AdditiveProcessingState
    stochastic_contribution: Literal[
        "deterministic_mean", "photon_shot", "charge_shot", "read_process"
    ] = "deterministic_mean"

    def __post_init__(self) -> None:
        if not isinstance(self.values, Tensor) or self.values.ndim != 2:
            raise ValueError("additive values must be a 2D tensor")
        if not self.values.is_floating_point():
            raise TypeError("additive values must be floating point")
        if not bool(torch.isfinite(self.values).all()):
            raise ValueError("additive values must be finite")
        for name, enum_type in (
            ("stage", AdditiveStage),
            ("coordinate_frame", AdditiveFrame),
            ("processing_state", AdditiveProcessingState),
        ):
            object.__setattr__(self, name, enum_type(getattr(self, name)))
        for name in ("value_unit", "value_semantics"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"additive {name} must be a nonempty string")
        if self.stochastic_contribution not in {
            "deterministic_mean",
            "photon_shot",
            "charge_shot",
            "read_process",
        }:
            raise ValueError("unsupported additive stochastic_contribution")

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> AdditiveComponent:
        """Move the plane without detaching its gradient graph."""
        return replace(self, values=_to(self.values, device=device, dtype=dtype))


def validate_additive_components(
    components: tuple[AdditiveComponent, ...],
    *,
    shape: tuple[int, int],
    value_unit: str | None,
    value_semantics: str | None,
    processing_state: AdditiveProcessingState | None,
) -> None:
    """Validate the bounded calibrated-image execution contract."""
    for component in components:
        if not isinstance(component, AdditiveComponent):
            raise TypeError(
                "additive_components must contain AdditiveComponent objects"
            )
        if component.stage not in {
            AdditiveStage.SAMPLED_RESPONSE_INPUT,
            AdditiveStage.CALIBRATED_OUTPUT,
        }:
            raise ValueError(
                f"unsupported physical additive stage {component.stage.value!r}"
            )
        expected_frame = (
            AdditiveFrame.SAMPLED_SKY
            if component.stage == AdditiveStage.SAMPLED_RESPONSE_INPUT
            else AdditiveFrame.DETECTOR
        )
        if component.coordinate_frame != expected_frame:
            raise ValueError("additive coordinate_frame does not match stage")
        if (
            processing_state != AdditiveProcessingState.CALIBRATED_IMAGE
            or component.processing_state != processing_state
        ):
            raise ValueError(
                "additive execution requires matching calibrated_image processing_state"
            )
        if (
            component.value_unit != value_unit
            or component.value_semantics != value_semantics
        ):
            raise ValueError(
                "additive units and value_semantics must match observation"
            )
        if component.stochastic_contribution != "deterministic_mean":
            raise ValueError("additive stochastic physics is not implemented")
        if tuple(component.values.shape) != shape:
            raise ValueError("additive values shape must match observation")
        if not bool(torch.isfinite(component.values).all()):
            raise ValueError("additive values must be finite")


def apply_additive_stage(
    image: Tensor,
    components: tuple[AdditiveComponent, ...],
    stage: AdditiveStage,
) -> Tensor:
    """Add validated native-grid means; preserve dtype, device and gradients."""
    for component in components:
        if component.stage == stage:
            image = image + _to(
                component.values, device=image.device, dtype=image.dtype
            )
    return image


def apply_calibrated_additive_response(
    image: Tensor,
    components: tuple[AdditiveComponent, ...],
    *,
    response: Callable[[Tensor], Tensor],
    value_unit: str,
    value_semantics: str,
    processing_state: AdditiveProcessingState,
) -> Tensor:
    """Compose calibrated native-grid means around a discrete linear response.

    This exposure-level primitive needs no global field. The caller supplies an
    achromatic, unit-preserving response on the same native grid, for example
    ``lambda plane: apply_psf_spec(plane, psf_spec)`` with an explicit PSF. It must
    not stand in for photon collection, dark accumulation or raw readout. Mean
    terms carry no additional noise or nuisance covariance.
    """
    if image.ndim != 2 or not image.is_floating_point():
        raise ValueError("calibrated additive response requires a floating 2D image")
    validate_additive_components(
        components,
        shape=(int(image.shape[0]), int(image.shape[1])),
        value_unit=value_unit,
        value_semantics=value_semantics,
        processing_state=processing_state,
    )
    output = response(
        apply_additive_stage(image, components, AdditiveStage.SAMPLED_RESPONSE_INPUT)
    )
    if (
        output.shape != image.shape
        or output.dtype != image.dtype
        or output.device != image.device
    ):
        raise ValueError(
            "calibrated additive response must preserve shape, dtype and device"
        )
    return apply_additive_stage(output, components, AdditiveStage.CALIBRATED_OUTPUT)


class ConditionedBackgroundField(nn.Module):
    """Signed additive background with independently scaled conditioning axes."""

    def __init__(
        self,
        encoder: SpatioSpectralTemporalEncoder | AdaptiveSpatioSpectralTemporalEncoder,
        *,
        hidden_dim: int = 32,
        hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be positive")
        layers: list[nn.Module] = []
        width = encoder.output_dim
        for _ in range(int(hidden_layers)):
            layers.extend((nn.Linear(width, int(hidden_dim)), nn.GELU()))
            width = int(hidden_dim)
        output = nn.Linear(width, 1)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.encoder = encoder
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        spatial_x: Tensor,
        spatial_y: Tensor,
        wavelength: Tensor | float,
        time_mjd: Tensor | float | None = None,
    ) -> Tensor:
        encoded = self.encoder(spatial_x, spatial_y, wavelength, time_mjd)
        return self.network(encoded).squeeze(-1)

    def conditioning_regularization(
        self,
        *,
        gate_weight: float = 1.0,
        scale_shift_weight: float = 1.0,
    ) -> Tensor:
        regularization = getattr(self.encoder, "regularization", None)
        if not callable(regularization):
            return torch.sum(cast(Tensor, self.network[-1].weight)) * 0.0
        return cast(Callable[..., Tensor], regularization)(
            gate_weight=gate_weight,
            scale_shift_weight=scale_shift_weight,
        )


@dataclass
class ExplicitBackgroundOp(BackgroundOp):
    def __init__(self, *, name: str = "explicit_background") -> None:
        super().__init__(name=name, learned=False)


@dataclass
class LearnedBackgroundOp(BackgroundOp):
    model: nn.Module | None = None
    coordinate_frame: str = "sky"

    def __init__(
        self,
        model: nn.Module | None = None,
        *,
        coordinate_frame: str = "sky",
        name: str = "learned_background",
    ) -> None:
        if coordinate_frame not in {"sky", "detector"}:
            raise ValueError("coordinate_frame must be 'sky' or 'detector'")
        super().__init__(name=name, learned=True)
        self.model = model
        self.coordinate_frame = coordinate_frame


@dataclass
class SkyBackgroundOp(ExplicitBackgroundOp):
    def __init__(self) -> None:
        super().__init__(name="sky_background")


@dataclass
class InstrumentBackgroundOp(ExplicitBackgroundOp):
    def __init__(self) -> None:
        super().__init__(name="instrument_background")


@dataclass
class DetectorBackgroundOp(ExplicitBackgroundOp):
    def __init__(self) -> None:
        super().__init__(name="detector_background")


@dataclass
class SpatialSkyBackgroundOp(ExplicitBackgroundOp):
    """Background operator wrapping a spatially-varying sky model estimator.

    The ``background_estimator`` callable is evaluated on each calibrated
    observation during ``prepare_image_observation_data``.  It receives
    ``(image, mask)`` and must return a sky-background tensor of the same
    shape.  The result is subtracted from the calibrated image before
    geometry projection.

    This op is the background estimator used by ``coadd_image_plane``.
    """

    background_estimator: Callable[[Tensor, Tensor | None], Tensor] | None = None

    def __init__(
        self,
        background_estimator: Callable[[Tensor, Tensor | None], Tensor],
        *,
        name: str = "spatial_sky_background",
    ) -> None:
        super().__init__(name=name)
        self.background_estimator = background_estimator


@dataclass(frozen=True)
class BackgroundFitSummary:
    model: Tensor
    coeffs: Tensor
    model_rms: float
    detrended_rms: float
    residual_bias: float
    leakage_fraction: float


@dataclass(frozen=True)
class LocalBackgroundFit:
    """Batched local planes with a covariance for the predicted mean sky.

    Attributes:
        coeffs: Shape `(B, 3)` in the order (center, column slope, row slope).
            The center is at the geometric center of the cutout and the slopes
            are in image units per pixel. Invalid entries are NaN.
        covariance: Shape `(B, 3, 3)` in the same coefficient order. This is
            the inverse weighted normal matrix on the retained support. It
            assumes independent errors with the supplied inverse variance
            and treats the support selected by clipping as fixed. Invalid
            entries are NaN.
        valid: Boolean tensor of shape `(B,)` with the usable fits.
        support_count: Integer tensor of shape `(B,)` with the number of
            pixels retained for each fit.
    """

    coeffs: Tensor
    covariance: Tensor
    valid: Tensor
    support_count: Tensor


def constant_background(
    shape: tuple[int, int],
    *,
    value: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    if value == 0.0:
        return torch.zeros(shape, dtype=dtype, device=device)
    return torch.full(shape, float(value), dtype=dtype, device=device)


def polynomial_background(
    shape: tuple[int, int],
    *,
    coeffs: Tensor,
    device: torch.device,
    dtype: torch.dtype | None = None,
    normalized_coordinates: bool = True,
) -> Tensor:
    """Evaluate a 2D polynomial background in increasing total-degree order."""
    dtype = dtype or coeffs.dtype
    height, width = int(shape[0]), int(shape[1])
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device),
        torch.arange(width, dtype=dtype, device=device),
        indexing="ij",
    )
    if normalized_coordinates:
        xx = (xx / max(float(width - 1), 1.0)) * 2.0 - 1.0
        yy = (yy / max(float(height - 1), 1.0)) * 2.0 - 1.0
    coeffs = _to(coeffs, device=device, dtype=dtype).reshape(-1)
    terms: list[Tensor] = []
    degree = 0
    while len(terms) < int(coeffs.numel()):
        for y_power in range(degree + 1):
            x_power = degree - y_power
            terms.append((xx**x_power) * (yy**y_power))
            if len(terms) == int(coeffs.numel()):
                break
        degree += 1
    out = torch.zeros(shape, dtype=dtype, device=device)
    for coeff, term in zip(coeffs, terms, strict=True):
        out = out + coeff * term
    return out


def apply_background_components(
    image: Tensor,
    *,
    sky: Tensor | None = None,
    instrument: Tensor | None = None,
    detector: Tensor | None = None,
) -> Tensor:
    out = image
    for component in (sky, instrument, detector):
        if component is not None:
            out = out + _to(component, device=image.device, dtype=image.dtype)
    return out


def _coerce_background_component(
    component: Tensor | None,
    *,
    shape: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> Tensor | None:
    if component is None:
        return None
    tensor = _to(component, device=device, dtype=dtype)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} background shape must match rendered image shape")
    return tensor


def observation_background_components(
    observation: object,
    *,
    shape: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Tensor | None]:
    """Normalize observation background metadata into sky/instrument/detector tensors."""
    sky = _coerce_background_component(
        getattr(observation, "sky_background", None),
        shape=shape,
        device=device,
        dtype=dtype,
        name="sky",
    )
    instrument = _coerce_background_component(
        getattr(observation, "instrument_background", None),
        shape=shape,
        device=device,
        dtype=dtype,
        name="instrument",
    )
    detector = _coerce_background_component(
        getattr(observation, "detector_background", None),
        shape=shape,
        device=device,
        dtype=dtype,
        name="detector",
    )
    offset = float(getattr(observation, "background_offset", 0.0))
    if offset != 0.0:
        offset_background = constant_background(
            shape,
            value=offset,
            device=device,
            dtype=dtype,
        )
        detector = (
            offset_background if detector is None else detector + offset_background
        )
    return {"sky": sky, "instrument": instrument, "detector": detector}


def _weighted_plane(values: Tensor, weight: Tensor) -> Tensor:
    """Weighted least-squares ``[slope_x, slope_y, intercept]`` in pixel units.

    The sums separate into rows and columns, so no pixels-by-terms design matrix
    is formed. The minimum-norm solution is returned when the weighted pixels do
    not determine a plane.
    """
    work = work_dtype(values.device)
    height, width = values.shape
    y_center, x_center = 0.5 * (height - 1), 0.5 * (width - 1)
    y_scale, x_scale = max(y_center, 1.0), max(x_center, 1.0)
    y = (torch.arange(height, dtype=work, device=values.device) - y_center) / y_scale
    x = (torch.arange(width, dtype=work, device=values.device) - x_center) / x_scale
    rows = torch.stack((torch.ones_like(y), y, y.square()), dim=1)
    columns = torch.stack((torch.ones_like(x), x, x.square()), dim=1)
    weight = weight.to(work)
    weight = weight / weight.amax()
    moments = rows.T @ (weight @ columns)
    rhs = rows[:, :2].T @ ((weight * values) @ columns[:, :2])
    # Basis (x, y, 1) as powers of the row and column coordinates.
    i = torch.tensor([0, 1, 0], device=values.device)
    j = torch.tensor([1, 0, 0], device=values.device)
    normal = moments[i[:, None] + i, j[:, None] + j]
    inverse = torch.linalg.pinv(normal.cpu(), hermitian=True).to(normal)
    slope_x, slope_y, level = (inverse @ rhs[i, j]).unbind()
    slope_x, slope_y = slope_x / x_scale, slope_y / y_scale
    return torch.stack(
        (slope_x, slope_y, level - slope_x * x_center - slope_y * y_center)
    )


def _rms(values: Tensor) -> float:
    """Root mean square, scaled by the peak so that squares cannot underflow."""
    values = values.detach()
    peak = float(values.abs().amax())
    if peak == 0.0:
        return 0.0
    return peak * float((values / peak).square().mean().sqrt())


def fit_background_plane(
    residual: Tensor,
    mask: Tensor,
    *,
    weight: Tensor | None = None,
    sigma_clip: float | None = None,
    max_iterations: int = 3,
) -> BackgroundFitSummary:
    """Fit an optionally weighted, sigma-clipped plane to supported residuals.

    ``coeffs`` holds ``(slope_x, slope_y, intercept)`` in pixel units. The clip
    threshold follows the units of *residual*; its only floor is the rounding
    error of the data. Results are float64 for float64 input and float32
    otherwise.
    """
    if residual.dtype != torch.float64:
        residual = residual.to(dtype=torch.float32)
    mask = _to(mask, device=residual.device, dtype=torch.bool)
    if residual.ndim != 2 or mask.shape != residual.shape:
        raise ValueError("fit_background_plane expects 2D residual and matching mask")
    if sigma_clip is not None and sigma_clip <= 0:
        raise ValueError("sigma_clip must be positive")
    if max_iterations < 0:
        raise ValueError("max_iterations must be non-negative")
    if weight is None:
        weight = torch.ones_like(residual)
    else:
        weight = _to(weight, device=residual.device, dtype=residual.dtype)
        if weight.shape != residual.shape:
            raise ValueError("background weight must match residual shape")
    mask = mask & torch.isfinite(residual) & torch.isfinite(weight) & (weight > 0)
    if not bool(mask.any()):
        return BackgroundFitSummary(
            model=torch.zeros_like(residual),
            coeffs=residual.new_zeros(3),
            model_rms=0.0,
            detrended_rms=0.0,
            residual_bias=0.0,
            leakage_fraction=0.0,
        )
    height, width = residual.shape
    x = torch.arange(width, dtype=residual.dtype, device=residual.device)
    y = torch.arange(height, dtype=residual.dtype, device=residual.device)
    values = torch.where(mask, residual, 0.0)
    rounding = 32.0 * torch.finfo(residual.dtype).eps * values.abs().amax()
    support = mask
    for iteration in range(max_iterations + 1):
        coeffs = _weighted_plane(values, torch.where(support, weight, 0.0)).to(
            residual.dtype
        )
        model = coeffs[0] * x + coeffs[1] * y[:, None] + coeffs[2]
        if sigma_clip is None or iteration == max_iterations:
            break
        detrended = values - model
        center, sigma = nan_median_and_sigma(detrended[support])
        tolerance = torch.maximum(sigma_clip * sigma, rounding)
        clipped = mask & ((detrended - center).abs() <= tolerance)
        if int(clipped.sum()) < 3 or torch.equal(clipped, support):
            break
        support = clipped
    supported_model = model[support]
    supported_residual = residual[support]
    detrended = supported_residual - supported_model
    residual_rms, model_rms = _rms(supported_residual), _rms(supported_model)
    return BackgroundFitSummary(
        model=model,
        coeffs=coeffs,
        model_rms=model_rms,
        detrended_rms=_rms(detrended),
        residual_bias=float(supported_residual.mean()),
        leakage_fraction=model_rms / residual_rms if residual_rms > 0.0 else 0.0,
    )


def _fit_local_planes(
    pixels: Tensor,
    inverse_variance: Tensor,
    support: Tensor,
    x: Tensor,
    y: Tensor,
    min_support: int,
) -> LocalBackgroundFit:
    weights = torch.where(support, inverse_variance, 0)
    # Normalize before the reductions so the rank test is independent of the
    # noise units. Solve the two slope equations about the weighted centroid.
    peak = weights.amax(dim=-1, keepdim=True)
    safe_peak = torch.where(peak > 0, peak, 1)
    weights = weights / safe_peak
    total = weights.sum(dim=-1, keepdim=True).clamp_min(1)
    weights = weights / total
    mx = (weights * x).sum(dim=-1, keepdim=True)
    my = (weights * y).sum(dim=-1, keepdim=True)
    mp = (weights * pixels).sum(dim=-1, keepdim=True)
    dx, dy, dp = x - mx, y - my, pixels - mp
    gxx = (weights * dx.square()).sum(dim=-1)
    gxy = (weights * dx * dy).sum(dim=-1)
    gyy = (weights * dy.square()).sum(dim=-1)
    dxp = (weights * dx * dp).sum(dim=-1)
    dyp = (weights * dy * dp).sum(dim=-1)
    det = gxx * gyy - gxy.square()
    # det / trace**2 approximates the relative smaller eigenvalue near
    # singularity. Reject spatial support that cannot constrain both slopes.
    count = support.sum(dim=-1)
    valid = (count >= min_support) & (
        det > torch.finfo(pixels.dtype).eps * (gxx + gyy).square()
    )
    safe_det = torch.where(valid, det, 1)
    inv_xx, inv_xy, inv_yy = gyy / safe_det, -gxy / safe_det, gxx / safe_det
    slope_x = inv_xx * dxp + inv_xy * dyp
    slope_y = inv_xy * dxp + inv_yy * dyp
    mx, my, mp = mx.squeeze(-1), my.squeeze(-1), mp.squeeze(-1)
    coeffs = torch.stack((mp - mx * slope_x - my * slope_y, slope_x, slope_y), dim=-1)

    # Transform the covariance from the weighted centroid back to the
    # geometric cutout center, retaining the intercept-slope cross terms.
    inverse_total = (total.reciprocal() / safe_peak).squeeze(-1)
    cov_xx = inv_xx * inverse_total
    cov_xy = inv_xy * inverse_total
    cov_yy = inv_yy * inverse_total
    cov_cx = -(mx * cov_xx + my * cov_xy)
    cov_cy = -(mx * cov_xy + my * cov_yy)
    cov_cc = inverse_total - mx * cov_cx - my * cov_cy
    covariance = torch.stack(
        (cov_cc, cov_cx, cov_cy, cov_cx, cov_xx, cov_xy, cov_cy, cov_xy, cov_yy),
        dim=-1,
    ).reshape(-1, 3, 3)
    valid = (
        valid
        & torch.isfinite(coeffs).all(dim=-1)
        & torch.isfinite(covariance).all(dim=(-1, -2))
        & (cov_cc > 0)
        & (cov_xx > 0)
        & (cov_yy > 0)
    )
    return LocalBackgroundFit(coeffs, covariance, valid, count)


def _masked_cutout_median(values: Tensor, support: Tensor) -> Tensor:
    # Sort and index on-device with a different number of samples per cutout.
    ordered = torch.where(support, values, float("inf")).sort(dim=-1).values
    count = support.sum(dim=-1, keepdim=True)
    lower = ordered.gather(-1, (count.clamp_min(1) - 1) // 2)
    upper = ordered.gather(-1, count // 2)
    return torch.where(count > 0, 0.5 * lower + 0.5 * upper, 0)


def fit_local_background_planes(
    pixels: Tensor,
    sky_mask: Tensor,
    *,
    inverse_variance: Tensor,
    sigma_clip: float | None = 4.0,
    max_iterations: int = 3,
    min_support: int = 6,
) -> LocalBackgroundFit:
    """Fit a tilted local sky to independent, masked pixels in each cutout.

    The fit uses weighted least squares. Each clipping pass measures the
    median of the supported residuals, then standardizes deviations from that
    median by each pixel's standard error. It retains deviations within
    `sigma_clip` times the Gaussian-equivalent MAD, with a floor of one in
    standardized units. The mask must exclude the target footprint, known
    neighboring sources, and any pixels used in the downstream fit.

    Args:
        pixels: Floating-point cutouts of shape `(B, H, W)`. Calculations run
            on their device in float64 for float64 input and float32 otherwise.
        sky_mask: Boolean tensor of the same shape and device. True selects
            candidate sky pixels. Nonfinite values and invalid weights are
            excluded from the fit.
        inverse_variance: Floating-point tensor of the same shape and device
            with inverse noise variance in inverse squared image units.
        sigma_clip: Positive rejection threshold in robust Gaussian sigmas.
            Use `None` to retain all valid pixels selected by the mask.
        max_iterations: Maximum number of clip-and-refit passes.
        min_support: Required retained pixel count. Each cutout also needs
            support that can constrain both slopes.

    Returns:
        A batched fit with the centered coefficients, coefficient covariance,
        validity, and retained pixel count. To predict the sky at offset
        `(dx, dy)` from the cutout center, use `a = (1, dx, dy)`.
        Its mean is `a @ coeffs` and its variance is `a @ covariance @ a.T`.

    Raises:
        ValueError: If the shapes, tensor types, devices, or clipping settings
            do not meet the input contract.
    """
    if pixels.ndim != 3 or min(pixels.shape[1:]) < 1 or not pixels.is_floating_point():
        raise ValueError("pixels must be floating point with shape (B, H, W)")
    if (
        sky_mask.shape != pixels.shape
        or sky_mask.device != pixels.device
        or sky_mask.dtype != torch.bool
    ):
        raise ValueError("sky_mask must be boolean and match pixels shape and device")
    if (
        inverse_variance.shape != pixels.shape
        or inverse_variance.device != pixels.device
        or not inverse_variance.is_floating_point()
    ):
        raise ValueError(
            "inverse_variance must be floating point and match pixels shape and device"
        )
    if sigma_clip is not None and (not isfinite(sigma_clip) or sigma_clip <= 0):
        raise ValueError("sigma_clip must be finite and positive")
    if max_iterations < 0 or min_support < 3:
        raise ValueError(
            "max_iterations must be nonnegative and min_support at least 3"
        )

    dtype = torch.float64 if pixels.dtype == torch.float64 else torch.float32
    _, height, width = pixels.shape
    x_center, y_center = (width - 1) / 2, (height - 1) / 2
    x_scale, y_scale = max(x_center, 1), max(y_center, 1)
    x = (torch.arange(width, dtype=dtype, device=pixels.device) - x_center) / x_scale
    y = (torch.arange(height, dtype=dtype, device=pixels.device) - y_center) / y_scale
    x = x.expand(height, width).flatten()
    y = y[:, None].expand(height, width).flatten()
    pixels = pixels.to(dtype=dtype).flatten(1)
    inverse_variance = inverse_variance.to(dtype=dtype).flatten(1)
    candidate = (
        sky_mask.flatten(1)
        & torch.isfinite(pixels)
        & torch.isfinite(inverse_variance)
        & (inverse_variance > 0)
    )
    pixels = torch.where(candidate, pixels, 0)
    inverse_variance = torch.where(candidate, inverse_variance, 0)
    support = candidate
    fit = _fit_local_planes(pixels, inverse_variance, support, x, y, min_support)
    if sigma_clip is not None:
        precision = inverse_variance.sqrt()
        for _ in range(max_iterations):
            center, slope_x, slope_y = fit.coeffs.unbind(dim=-1)
            residual = pixels - (
                center[:, None] + slope_x[:, None] * x + slope_y[:, None] * y
            )
            median = _masked_cutout_median(residual, support)
            deviation = (residual - median).abs() * precision
            scale = (
                1.4826022185 * _masked_cutout_median(deviation, support)
            ).clamp_min(1)
            clipped = candidate & (deviation <= sigma_clip * scale)
            support = torch.where(fit.valid[:, None], clipped, support)
            fit = _fit_local_planes(
                pixels, inverse_variance, support, x, y, min_support
            )

    # Convert the dimensionless internal axes back to slopes per pixel.
    to_pixel_basis = pixels.new_tensor((1, 1 / x_scale, 1 / y_scale))
    coeffs = fit.coeffs * to_pixel_basis
    covariance = fit.covariance * (to_pixel_basis[:, None] * to_pixel_basis)
    return LocalBackgroundFit(
        coeffs=torch.where(fit.valid[:, None], coeffs, float("nan")),
        covariance=torch.where(fit.valid[:, None, None], covariance, float("nan")),
        valid=fit.valid,
        support_count=fit.support_count,
    )


def _center_visit_stack(patches: Tensor) -> Tensor:
    # Remove an exactly constant sky even if summing its unshifted values
    # would lose precision. Each visit has its own free sky in the fitter.
    relative = patches - patches[..., :1, :1]
    return (relative - relative.mean(dim=(-2, -1), keepdim=True)).flatten(1)


def learn_background_templates(
    patches: Tensor | Iterable[Tensor],
    *,
    rank: int,
    source_bank: Tensor | None = None,
    max_peaks: int = 0,
    min_projection: float = 0.0,
) -> Tensor:
    """Learn shared background modes from independent native calibration patches.

    Remove the spatial mean separately in each visit. Optionally subtract
    bright peaks using the strongest positive matched filter across all visits
    at each step. Then learn the leading principal components of the residual
    stacks. The fit is unweighted and requires complete calibration patches
    with common geometry, response and noise scale. Use external source
    residuals for a more detailed or spatially varying subtraction.

    Args:
        patches: A float32 or float64 tensor of shape `(B, E, H, W)`, or
            an iterable of such batches. Each patch contains the same E
            visits in the same order. Keep evaluation patches out of training.
        rank: Number of linearly independent modes to retain.
        source_bank: Optional native unit-source predictions `(P, E, H, W)`
            for P trial positions. Include each visit's throughput and PSF.
            Omit for already source-subtracted residuals.
        max_peaks: Maximum number of greedy subtractions per patch. Must
            be positive with a bank and zero otherwise. A source can be
            revisited. This step estimates contamination, not a catalogue.
        min_projection: Subtract a peak only if its projection onto the
            centered unit-norm template exceeds this value in image units.
            Calibrate the threshold on independent patches for the bank used.

    Returns:
        Orthonormal modes of shape `(E, H, W, rank)`, ordered by decreasing
        variance. Use slice `e` as `CrowdedFieldExposure.background_templates`
        for visit e. Fit the amplitudes and visit offsets on the new data.
        Signs and bases within repeated eigenspaces are arbitrary.

    Raises:
        ValueError: If inputs are incompatible, nonfinite, or the requested
            directions cannot be identified.

    Notes:
        The streaming fit retains a dense scatter matrix over one stack of
        E times H times W pixels. Use bounded patches and disable gradient
        recording when streaming calibration data through a trainable model.
        Peak selection is discrete. Eigenspace derivatives require spectral
        separation.
    """
    if type(rank) is not int or rank < 1:
        raise ValueError("rank must be a positive integer")
    if (
        type(max_peaks) is not int
        or max_peaks < 0
        or ((source_bank is None) != (max_peaks == 0))
    ):
        raise ValueError("supply a source bank and positive max_peaks together")
    if (
        not isfinite(min_projection)
        or min_projection < 0
        or (source_bank is None and min_projection != 0)
    ):
        raise ValueError(
            "min_projection must be finite, nonnegative and used with a bank"
        )
    bank = None
    if source_bank is not None:
        if (
            source_bank.ndim != 4
            or min(source_bank.shape) < 1
            or source_bank.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("source bank must have floating shape (P,E,H,W)")
        centered = _center_visit_stack(source_bank)
        norms = torch.linalg.vector_norm(centered, dim=1, keepdim=True)
        if not bool((torch.isfinite(norms) & (norms > 0)).all()):
            raise ValueError("each source bank entry needs finite nonconstant support")
        bank = centered / norms

    batches = (patches,) if isinstance(patches, Tensor) else patches
    count = 0
    mean = scatter = None
    shape = None
    for batch in batches:
        if (
            batch.ndim != 4
            or min(batch.shape) < 1
            or batch.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("expected floating calibration batches (B,E,H,W)")
        if shape is None:
            shape = batch.shape[1:]
        reference = source_bank if source_bank is not None else mean
        if (
            shape != batch.shape[1:]
            or (source_bank is not None and source_bank.shape[1:] != shape)
            or (
                reference is not None
                and (batch.device != reference.device or batch.dtype != reference.dtype)
            )
        ):
            raise ValueError(
                "calibration batches and bank must share geometry, device and dtype"
            )
        if not bool(torch.isfinite(batch).all()):
            raise ValueError("calibration patches must be finite")
        residual = _center_visit_stack(batch)
        if bank is not None:
            for _ in range(max_peaks):
                value, index = (residual @ bank.mT).max(dim=1)
                amplitude = torch.where(value > min_projection, value, 0)
                residual = residual - amplitude[:, None] * bank.index_select(0, index)
        batch_mean = residual.mean(0)
        centered = residual - batch_mean
        size = len(batch)
        if mean is None or scatter is None:
            mean = batch_mean
            scatter = centered.mT @ centered
        else:
            # Merge centered scatter matrices, including variation between
            # batch means. No raw second-moment subtraction or second pass.
            delta = batch_mean - mean
            total = count + size
            scatter = torch.addmm(scatter, centered.mT, centered)
            scatter = torch.addr(scatter, delta, delta, alpha=count * size / total)
            mean = mean + delta * (size / total)
        count += size
    if (
        scatter is None
        or shape is None
        or rank >= count
        or rank > scatter.shape[0] - shape[0]
    ):
        raise ValueError("insufficient calibration patches or pixel contrasts for rank")
    if not bool(torch.isfinite(scatter).all()):
        raise ValueError("nonfinite residual scatter")
    values, vectors = torch.linalg.eigh(scatter)
    tolerance = torch.finfo(values.dtype).eps * len(values) * values[-1]
    if not bool(torch.isfinite(values).all() & (values[-rank] > tolerance)):
        raise ValueError("rank-deficient residual background")
    return vectors[:, -rank:].flip(1).reshape(*shape, rank)


def split_background_gain(
    left: Tensor,
    right: Tensor,
    weight: Tensor,
    *,
    averaged: bool = False,
) -> Tensor:
    """Learn a shrinkage coefficient from two estimates of each sky residual.

    Fit a single gain per batch by predicting each split from its partner
    with symmetric weighted least squares and no intercept. Supply contrasts
    with the common astrophysical scene and the prior sky estimate removed.
    Learn the coefficient on separate calibration locations. A correlated
    error or leftover source will also appear predictable.

    Args:
        left: Floating residuals with shape (..., samples).
        right: Second estimate in the same units, shape, dtype and device.
        weight: Nonnegative finite weights matching the inputs. A zero
            masks both estimates, which may then be nonfinite.
        averaged: Return the variance ratio for applying the correction
            to the mean of the two splits. This assumes equal noise power
            with independent errors, independent of the common signal.

    Returns:
        Gains of shape (...) between zero and one. The unaveraged gain
        is twice the weighted cross product divided by total weighted
        power, clipped to this interval. Zero power or no support yields
        zero correction. For the mean, gain g becomes 2g/(1+g).

    Raises:
        ValueError: If tensors are incompatible, weights are invalid or
            unmasked residuals are nonfinite.
    """
    if (
        left.ndim < 1
        or left.shape[-1] == 0
        or left.dtype not in (torch.float32, torch.float64)
        or any(
            t.shape != left.shape or t.dtype != left.dtype or t.device != left.device
            for t in (right, weight)
        )
    ):
        raise ValueError("expected matching floating split estimates and weights")
    if not bool((torch.isfinite(weight) & (weight >= 0)).all()):
        raise ValueError("invalid split weights")
    live = weight > 0
    a = torch.where(live, left, 0)
    b = torch.where(live, right, 0)
    if not bool((torch.isfinite(a) & torch.isfinite(b)).all()):
        raise ValueError("nonfinite supported residuals")
    # Normalize both measures by common scales to keep the ratio invariant
    # even when squaring in native units would overflow.
    scale = torch.maximum(a.abs(), b.abs()).amax(-1, keepdim=True)
    scale = torch.where(scale > 0, scale, 1)
    norm = weight.amax(-1, keepdim=True)
    w = weight / torch.where(norm > 0, norm, 1)
    a, b = a / scale, b / scale
    power = (w * (a.square() + b.square())).sum(-1)
    cross = (w * a * b).sum(-1)
    gain = (2 * cross / torch.where(power > 0, power, 1)).clamp(0, 1)
    return 2 * gain / (1 + gain) if averaged else gain
