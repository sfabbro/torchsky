"""Continuous-position pixel-integrated responses and Gaussian stamp profiling.

This bounded lane consumes independent native detector stamps with known,
fixed, diagonal Gaussian variances. It does not register/resample observations,
infer a source catalogue, or require a global field. Response callables return
the already pixel-integrated response per unit incident stellar flux: applying
another pixel integral or normalizing a cropped stamp changes that convention.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from .nuisance import _column_norms, _least_squares


class PixelIntegratedResponse(Protocol):
    """Evaluate native unit-square pixel fractions at continuous offsets.

    ``offset_xy[..., 2]`` is pixel center minus source center, in detector pixel
    units and (x, y) order. Output has shape ``offset_xy.shape[:-1]``. The
    response includes pixel integration exactly once. Its full-domain integral
    and any throughput loss are the callable's declared calibration convention;
    a finite stamp's sum is never forced to one. Response parameters may belong
    to a callable ``nn.Module`` or retain an external tensor computation graph.
    """

    def __call__(self, offset_xy: Tensor) -> Tensor: ...


@runtime_checkable
class SourceConditionedPixelResponse(Protocol):
    """Native pixel fractions conditioned on source position after registration.

    Pass detector and source centres in absolute native (x, y) coordinates.
    Their trailing coordinate axis has length two. Leading axes broadcast.
    The response already includes pixel integration and retains aperture and
    throughput losses.
    """

    def pixel_fractions(self, detector_xy: Tensor, source_xy: Tensor) -> Tensor: ...


def _floating_tensor(value: Tensor, name: str) -> None:
    if not value.is_floating_point() or value.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError(f"{name} must have float32 or float64 dtype")


def _same_tensor_type(value: Tensor, reference: Tensor, name: str) -> None:
    if value.dtype != reference.dtype or value.device != reference.device:
        raise ValueError(f"{name} must match the data dtype and device")


def _spline_axis(
    offset: Tensor, length: int, oversampling: float
) -> tuple[Tensor, Tensor]:
    # Only knots closer than one basis width to the pixel can contribute.
    centre = offset * oversampling + (length - 1) / 2
    count = min(length, math.ceil(oversampling) + 2)
    start = (centre - oversampling / 2).floor().clamp(0, length - count).long()
    index = start[..., None] + torch.arange(count, device=offset.device)
    d = -(centre[..., None] - index).abs()

    def cdf(x: Tensor) -> Tensor:
        left = 0.5 * (x + 1).clamp(0, 1).square()
        right = 1 - 0.5 * (1 - x).clamp(0, 1).square()
        return torch.where(x <= 0, left, right)

    return index, cdf(d + oversampling / 2) - cdf(d - oversampling / 2)


@dataclass
class GaussianPixelResponse:
    """Exact axis-aligned Gaussian integrated over unit-square detector pixels.

    ``sigma_xy`` is a positive scalar or (sigma_x, sigma_y) tensor, in pixels.
    The underlying continuous density has unit integral on the infinite plane
    and zero centroid. The ePSF has infinite support; every finite footprint
    loses the analytically determined tail rather than redistributing it.
    This reference family assumes uniform intra-pixel sensitivity, no rotation,
    and a response independent of source flux/color/detector history.

    The supplied tensor retains its graph. For positive nonlinear fitting,
    construct a response with ``log_sigma.exp()`` within the optimization step.
    """

    sigma_xy: Tensor

    def __call__(self, offset_xy: Tensor) -> Tensor:
        _floating_tensor(offset_xy, "offset_xy")
        _floating_tensor(self.sigma_xy, "sigma_xy")
        _same_tensor_type(self.sigma_xy, offset_xy, "sigma_xy")
        if offset_xy.ndim < 1 or offset_xy.shape[-1] != 2:
            raise ValueError("offset_xy must have trailing shape (2,)")
        if self.sigma_xy.ndim != 0 and self.sigma_xy.shape != (2,):
            raise ValueError("sigma_xy must be scalar or have shape (2,)")
        if not bool(torch.isfinite(self.sigma_xy).all()) or bool(
            (self.sigma_xy <= 0).any()
        ):
            raise ValueError("sigma_xy must be finite and positive")
        if not bool(torch.isfinite(offset_xy).all()):
            raise ValueError("offset_xy must be finite")
        scale = math.sqrt(2.0) * self.sigma_xy
        # erfc differences avoid catastrophic subtraction of two CDFs near one.
        # Reflect positive intervals to the negative half-plane; erfc handles
        # both intervals crossing zero and tails without changing the integral.
        reflected = torch.where(offset_xy > 0, -offset_xy, offset_xy)
        lower = (reflected - 0.5) / scale
        upper = (reflected + 0.5) / scale
        fractions = 0.5 * (torch.erfc(-upper) - torch.erfc(-lower))
        return fractions.prod(dim=-1)


@dataclass
class CauchyPixelResponse:
    """Unit-flux circular Moffat halo with exponent 3/2, integrated per pixel.

    The density at radius r in detector pixels is
    ``scale / (2*pi*(scale**2 + r**2)**1.5)``. The positive scalar
    ``scale`` is in pixels. The total flux converges on the infinite plane
    but the second moment diverges. Crops retain the true aperture loss.
    Use a calibrated mixture weight to combine this halo with a core.
    Offsets and scale retain their tensor derivatives.
    """

    scale: Tensor

    def __call__(self, offset_xy: Tensor) -> Tensor:
        _floating_tensor(offset_xy, "offset_xy")
        _same_tensor_type(self.scale, offset_xy, "scale")
        if offset_xy.shape[-1:] != (2,) or not bool(torch.isfinite(offset_xy).all()):
            raise ValueError("offset_xy must be finite with trailing shape (2,)")
        a = self.scale
        if a.ndim != 0 or not bool(torch.isfinite(a) & (a > 0)):
            raise ValueError("scale must be a finite positive scalar")
        # The integral is the solid angle of the pixel divided by 2*pi.
        # Split along the lower-left to upper-right diagonal. Each triangle
        # has scalar triple product a, even far out in a faint wing where
        # subtracting four nearly equal corner angles loses precision.
        x, y = offset_xy.unbind(-1)
        x0, x1 = x - 0.5, x + 0.5
        y0, y1 = y - 0.5, y + 0.5
        aa = a.square()
        r00 = (x0.square() + y0.square() + aa).sqrt()
        r11 = (x1.square() + y1.square() + aa).sqrt()
        diagonal = r00 * r11 + x0 * x1 + y0 * y1 + aa

        def triangle(u: Tensor, v: Tensor) -> Tensor:
            radius = (u.square() + v.square() + aa).sqrt()
            denominator = (
                radius * diagonal
                + r00 * (u * x1 + v * y1 + aa)
                + r11 * (u * x0 + v * y0 + aa)
            )
            return torch.atan2(a, denominator)

        outside = (triangle(x0, y1) + triangle(x1, y0)) / math.pi
        # Inside the pixel the four corner angles add with the same sign.
        # This form also resolves a narrow profile on the shared diagonal.
        inside = (
            torch.atan2(x0 * y0, a * r00)
            + torch.atan2(x1 * y1, a * r11)
            - torch.atan2(x0 * y1, a * (x0.square() + y1.square() + aa).sqrt())
            - torch.atan2(x1 * y0, a * (x1.square() + y0.square() + aa).sqrt())
        ) / (2 * math.pi)
        return torch.where((x.abs() <= 0.5) & (y.abs() <= 0.5), inside, outside)


@dataclass
class SplinePixelResponse:
    """A detector-frame PSF made of positive, pixel-integrated linear splines.

    `mass_yx[y, x]` weights a unit-integral separable triangular density, with
    knots spaced by `1 / oversampling` native pixels and zero offset at the
    geometric table centre. Entries are nonnegative *pre-pixel* basis masses.
    For unit throughput use masses summing to one (e.g. a softmax of fitted
    logits). The integral over each native unit-square pixel is analytic.
    Summing over a full detector lattice therefore recovers the input mass at
    every subpixel phase. A cropped or masked footprint retains its losses.

    This finite-support representation assumes uniform intrapixel response.
    Calibrated ePSF samples that already include pixel integration require a
    separate interpolation model. With `center_on_mass=True` the continuous
    pre-pixel photocentre defines the coordinate origin. This fixes the
    translation convention in a joint shape/centroid fit. A sampled image may
    still have pixel-phase-dependent first moments.
    Gradients propagate through the masses and continuous source coordinates.
    """

    mass_yx: Tensor
    oversampling: int
    center_on_mass: bool = False

    def __post_init__(self) -> None:
        _floating_tensor(self.mass_yx, "mass_yx")
        if self.mass_yx.ndim != 2 or self.mass_yx.numel() == 0:
            raise ValueError("mass_yx must be a nonempty 2D table")
        if not bool(torch.isfinite(self.mass_yx).all()) or bool(
            (self.mass_yx < 0).any()
        ):
            raise ValueError("mass_yx must be finite and nonnegative")
        if (
            isinstance(self.oversampling, bool)
            or not isinstance(self.oversampling, int)
            or self.oversampling < 1
        ):
            raise ValueError("oversampling must be a positive integer")
        if self.center_on_mass:
            total = self.mass_yx.sum()
            if not bool(torch.isfinite(total) & (total > 0)):
                raise ValueError("centering requires a positive finite total mass")

    def __call__(self, offset_xy: Tensor) -> Tensor:
        _same_tensor_type(offset_xy, self.mass_yx, "offset_xy")
        if (
            offset_xy.ndim < 1
            or offset_xy.shape[-1] != 2
            or not bool(torch.isfinite(offset_xy).all())
        ):
            raise ValueError("offset_xy must be finite with trailing shape (2,)")
        if self.center_on_mass:
            total = self.mass_yx.sum()
            height, width = self.mass_yx.shape
            x = (
                torch.arange(width, dtype=offset_xy.dtype, device=offset_xy.device)
                - (width - 1) / 2
            )
            y = (
                torch.arange(height, dtype=offset_xy.dtype, device=offset_xy.device)
                - (height - 1) / 2
            )
            moment = torch.stack(
                ((self.mass_yx.sum(0) / total) @ x, (self.mass_yx.sum(1) / total) @ y)
            )
            offset_xy = offset_xy + moment / self.oversampling
        iy, wy = _spline_axis(
            offset_xy[..., 1], self.mass_yx.shape[0], self.oversampling
        )
        ix, wx = _spline_axis(
            offset_xy[..., 0], self.mass_yx.shape[1], self.oversampling
        )
        mass = self.mass_yx[iy[..., :, None], ix[..., None, :]]
        return ((mass * wx[..., None, :]).sum(dim=-1) * wy).sum(dim=-1)


@dataclass
class BilinearSplinePixelResponse:
    """Mix four pixel-integrated spline responses at the source position.

    ``mass_yx[2, 2, H, W]`` indexes field corners in (y, x) order, then
    the spline knots. Bounds and positions are in native (x, y) pixels.
    Sources outside the bounds are rejected. Detector pixels may extend
    beyond them to query wings. Bilinear mixing preserves the interpolated
    corner mass before cropping.

    With centering enabled, every corner has zero intrinsic photocentre.
    Astrometric displacement belongs in the coordinate transform. The
    spectral call uses the same response at every wavelength node. An
    empirical broadband calibration has a declared passband.
    """

    mass_yx: Tensor
    oversampling: int
    lower_xy: Tensor
    upper_xy: Tensor
    center_on_mass: bool = True

    def __post_init__(self) -> None:
        _floating_tensor(self.mass_yx, "mass_yx")
        if self.mass_yx.ndim != 4 or self.mass_yx.shape[:2] != (2, 2):
            raise ValueError("mass_yx must have shape (2, 2, H, W)")
        for name, bound in (("lower_xy", self.lower_xy), ("upper_xy", self.upper_xy)):
            _same_tensor_type(bound, self.mass_yx, name)
            if bound.shape != (2,) or not bool(torch.isfinite(bound).all()):
                raise ValueError(f"{name} must be a finite (x, y) pair")
        if not bool((self.upper_xy > self.lower_xy).all()):
            raise ValueError("upper_xy must exceed lower_xy on both axes")
        for mass in self.mass_yx.flatten(0, 1):
            SplinePixelResponse(mass, self.oversampling, self.center_on_mass)

    def pixel_fractions(self, detector_xy: Tensor, source_xy: Tensor) -> Tensor:
        """Evaluate native pixel centres and source centres with broadcast axes."""
        _same_tensor_type(source_xy, self.mass_yx, "source_xy")
        _same_tensor_type(detector_xy, self.mass_yx, "detector_xy")
        if source_xy.ndim < 1 or source_xy.shape[-1] != 2:
            raise ValueError("source_xy must have trailing shape (2,)")
        if detector_xy.ndim < 1 or detector_xy.shape[-1] != 2:
            raise ValueError("detector_xy must have trailing shape (2,)")
        if not bool(
            (
                torch.isfinite(source_xy)
                & (source_xy >= self.lower_xy)
                & (source_xy <= self.upper_xy)
            ).all()
        ):
            raise ValueError(
                "source positions must be inside the calibrated detector bounds"
            )
        x, y = ((source_xy - self.lower_xy) / (self.upper_xy - self.lower_xy)).unbind(
            -1
        )
        weights = ((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y)
        offset = detector_xy - source_xy
        values = []
        for weight, mass in zip(weights, self.mass_yx.flatten(0, 1), strict=True):
            response = SplinePixelResponse(mass, self.oversampling, self.center_on_mass)
            values.append(weight * response(offset))
        return torch.stack(values).sum(dim=0)

    def __call__(
        self,
        detector_xy: Tensor,
        source_xy: Tensor,
        wavelength_angstrom: Tensor,
        *,
        detector_footprint: Tensor | None,
    ) -> Tensor:
        if detector_footprint is not None:
            raise ValueError("spline response requires native unit-square pixels")
        fractions = self.pixel_fractions(detector_xy, source_xy)
        return fractions.expand(
            torch.broadcast_shapes(fractions.shape, wavelength_angstrom.shape)
        )


@dataclass
class IntegratedPixelResponse:
    """Sum native ePSFs over explicit wavelength or exposure-time nodes.

    Node `q` contributes `weights[q] * responses[q](offset_xy - shifts_xy[q])`.
    Offsets and trajectory shifts have detector (x, y) pixel units. Each
    callable can carry its own wavelength and exposure state. Use
    :meth:`pixel_fractions` with a source-conditioned response to evaluate
    spatial variation at the moving source position of each node.
    Use photon-weighted band quadrature or shutter-weighted trajectory nodes.
    For a bandpass expressed per unit wavelength include the wavelength
    quadrature measure and the source photon spectrum in the weights once.
    Normalized weights preserve unit incident flux. Other choices retain
    their physical units (e.g. seconds for an incident rate). A closed shutter
    can give zero response. Weights and stamps are never renormalized.

    The sum is linear in incident intensity. Apply detector nonlinearities
    to the accumulated scene at the appropriate stage. Quadrature convergence
    depends on source motion, PSF, spectrum and shutter or passband.
    """

    responses: tuple[PixelIntegratedResponse | SourceConditionedPixelResponse, ...]
    shifts_xy: Tensor
    weights: Tensor

    def __post_init__(self) -> None:
        _floating_tensor(self.weights, "weights")
        _same_tensor_type(self.shifts_xy, self.weights, "shifts_xy")
        count = len(self.responses)
        if (
            count == 0
            or self.weights.shape != (count,)
            or self.shifts_xy.shape != (count, 2)
        ):
            raise ValueError("expected one weight and (x,y) shift per response node")
        if (
            not bool(torch.isfinite(self.shifts_xy).all())
            or not bool(torch.isfinite(self.weights).all())
            or bool((self.weights < 0).any())
        ):
            raise ValueError(
                "node shifts must be finite and weights finite and nonnegative"
            )

    def __call__(self, offset_xy: Tensor) -> Tensor:
        self._check_coordinates(offset_xy, "offset_xy")

        def evaluate(
            response: PixelIntegratedResponse | SourceConditionedPixelResponse,
            shift: Tensor,
        ) -> Tensor:
            if not callable(response):
                raise ValueError("source-conditioned nodes require pixel_fractions")
            return response(offset_xy - shift)

        return self._integrate(offset_xy.shape[:-1], evaluate)

    def pixel_fractions(self, detector_xy: Tensor, source_xy: Tensor) -> Tensor:
        """Integrate trajectories through a detector-dependent PSF.

        Broadcast absolute zero-based detector and source centers in (x, y)
        order. ``source_xy`` is the position at the reference time. Each
        node evaluates its response at ``source_xy + shifts_xy[q]`` using
        the same fixed detector coordinates. Offset-only responses still
        receive the native pixel center minus the moving source center.
        The result has the broadcast shape with the coordinate axis removed.
        """
        self._check_coordinates(detector_xy, "detector_xy")
        self._check_coordinates(source_xy, "source_xy")
        shape = torch.broadcast_shapes(detector_xy.shape[:-1], source_xy.shape[:-1])

        def evaluate(
            response: PixelIntegratedResponse | SourceConditionedPixelResponse,
            shift: Tensor,
        ) -> Tensor:
            moved = source_xy + shift
            if isinstance(response, SourceConditionedPixelResponse):
                return response.pixel_fractions(detector_xy, moved)
            return response(detector_xy - moved)

        return self._integrate(shape, evaluate)

    def _check_coordinates(self, value: Tensor, name: str) -> None:
        _same_tensor_type(value, self.weights, name)
        if (
            value.ndim < 1
            or value.shape[-1] != 2
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"{name} must be finite with trailing shape (2,)")

    def _integrate(
        self,
        shape: torch.Size,
        evaluate: Callable[
            [PixelIntegratedResponse | SourceConditionedPixelResponse, Tensor], Tensor
        ],
    ) -> Tensor:
        total = self.weights.new_zeros(shape)
        for response, shift, weight in zip(
            self.responses, self.shifts_xy, self.weights, strict=True
        ):
            fraction = evaluate(response, shift)
            _same_tensor_type(fraction, self.weights, "response output")
            if (
                fraction.shape != total.shape
                or not bool(torch.isfinite(fraction).all())
                or bool((fraction < 0).any())
            ):
                raise ValueError(
                    "node response must return finite nonnegative pixel fractions"
                )
            total = total + weight * fraction
        return total


@dataclass
class NativePixelStamp:
    """One unresampled detector footprint with fixed independent variances.

    ``data`` and ``variance`` are [H,W]; ``pixel_xy`` is [H,W,2], containing
    actual detector pixel centers, not registered offsets. ``mask=True`` keeps
    a measurement. Masked data/variance may be nonfinite; kept data must be
    finite and kept variances strictly positive. Pixel coordinates remain
    finite even at masked measurements. No transformations are inferred.
    """

    data: Tensor
    variance: Tensor
    pixel_xy: Tensor
    mask: Tensor | None = None

    def __post_init__(self) -> None:
        _floating_tensor(self.data, "data")
        if self.data.ndim != 2 or self.data.numel() == 0:
            raise ValueError("data must be a nonempty 2D native stamp")
        _same_tensor_type(self.variance, self.data, "variance")
        _same_tensor_type(self.pixel_xy, self.data, "pixel_xy")
        if self.variance.shape != self.data.shape:
            raise ValueError("variance must have the data shape")
        if self.pixel_xy.shape != (*self.data.shape, 2):
            raise ValueError("pixel_xy must have shape [H,W,2]")
        if not bool(torch.isfinite(self.pixel_xy).all()):
            raise ValueError("pixel_xy must be finite")
        if self.mask is not None:
            if (
                self.mask.dtype != torch.bool
                or self.mask.device != self.data.device
                or self.mask.shape != self.data.shape
            ):
                raise ValueError("mask must be bool with the data shape and device")
        valid = self.valid_mask
        if not bool(valid.any()):
            raise ValueError("stamp must contain at least one kept pixel")
        if not bool(torch.isfinite(self.data[valid]).all()):
            raise ValueError("kept data must be finite")
        if not bool(torch.isfinite(self.variance[valid]).all()) or bool(
            (self.variance[valid] <= 0).any()
        ):
            raise ValueError("kept variance must be finite and positive")

    @property
    def valid_mask(self) -> Tensor:
        return (
            torch.ones_like(self.data, dtype=torch.bool)
            if self.mask is None
            else self.mask
        )


def native_pixel_stamp(
    image: Tensor,
    variance: Tensor,
    *,
    x_slice: slice,
    y_slice: slice,
    mask: Tensor | None = None,
) -> NativePixelStamp:
    """Slice native exposure pixels without interpolation or normalization.

    Exposure pixel centers use zero-based integer (x,y) coordinates. Slices
    must have unit step and explicit in-bounds endpoints; detector edges are
    represented by choosing a smaller footprint, never padded measurements.
    Data/variance/mask are tensor views of the supplied exposure.
    """
    if image.ndim != 2 or variance.shape != image.shape:
        raise ValueError("image and variance must be matching 2D exposures")
    if mask is not None and mask.shape != image.shape:
        raise ValueError("exposure mask must have the image shape")
    for selection, length in zip((y_slice, x_slice), image.shape, strict=True):
        if (
            selection.start is None
            or selection.stop is None
            or not isinstance(selection.start, int)
            or not isinstance(selection.stop, int)
            or selection.step not in (None, 1)
            or not 0 <= selection.start < selection.stop <= length
        ):
            raise ValueError("stamp slices must be explicit, in bounds, and unit-step")
    yy, xx = torch.meshgrid(
        torch.arange(
            y_slice.start, y_slice.stop, device=image.device, dtype=image.dtype
        ),
        torch.arange(
            x_slice.start, x_slice.stop, device=image.device, dtype=image.dtype
        ),
        indexing="ij",
    )
    return NativePixelStamp(
        data=image[y_slice, x_slice],
        variance=variance[y_slice, x_slice],
        pixel_xy=torch.stack((xx, yy), dim=-1),
        mask=None if mask is None else mask[y_slice, x_slice],
    )


@dataclass
class NativeStarFit:
    """Gaussian variable-projection result at fixed centroid and response.

    ``conditional_covariance`` concerns linear coefficients (flux first),
    conditional on the supplied response, centroid, basis and known variances.
    It excludes their uncertainty and is neither joint nuisance uncertainty
    nor a residual-scaled/regularized covariance. Flux/background coefficients
    are signed unbiased Gaussian estimators even for a nonnegative response.
    ``retained_response`` sums response over the whole footprint;
    ``valid_response`` sums over kept pixels only. These are fractions for a
    unit-throughput response, and retain throughput for a lossy response.
    """

    flux: Tensor
    background_coefficients: Tensor
    prediction: Tensor
    residual: Tensor
    chi2: Tensor
    degrees_of_freedom: int
    conditional_covariance: Tensor
    retained_response: Tensor
    valid_response: Tensor


def profile_native_star(
    stamp: NativePixelStamp,
    response: PixelIntegratedResponse,
    centroid_xy: Tensor,
    *,
    background_basis: Tensor | None = None,
    rcond: float | None = None,
) -> NativeStarFit:
    """Profile stellar flux and local additive coefficients on native pixels.

    The mean is ``flux * response(pixel_xy-centroid_xy) + basis @ background``.
    By default the background basis is a constant column. Supply [H,W,K]
    basis values explicitly (K=0 for no background). Response and basis must
    be finite on the footprint. The weighted QR least-squares solve preserves
    gradients with respect to the continuous centroid and response parameters.

    Rank is checked on the whitened design via singular values. By default its
    columns are first divided by their norms and the relative tolerance is
    eps*max(rows,columns), so the units of the basis do not matter; an explicit
    ``rcond`` applies to the design as supplied. It is only a numerical rank
    tolerance, never a truncation, ridge penalty or pseudoinverse: deficiency
    fails closed.
    The nonlinear centroid/response optimizer is chosen by the caller. Only
    fixed diagonal Gaussian noise is supported here; this is not a Poisson,
    correlated-noise, crowded-field or shared-exposure uncertainty solver.
    """
    stamp.__post_init__()
    _same_tensor_type(centroid_xy, stamp.data, "centroid_xy")
    if centroid_xy.shape != (2,) or not bool(torch.isfinite(centroid_xy).all()):
        raise ValueError("centroid_xy must be finite with shape (2,)")
    profile = response(stamp.pixel_xy - centroid_xy)
    _same_tensor_type(profile, stamp.data, "response output")
    if profile.shape != stamp.data.shape or not bool(torch.isfinite(profile).all()):
        raise ValueError("response must return a finite tensor with the data shape")
    if bool((profile < 0).any()):
        raise ValueError("physical pixel-integrated response must be nonnegative")
    if background_basis is None:
        background_basis = torch.ones_like(stamp.data).unsqueeze(-1)
    _same_tensor_type(background_basis, stamp.data, "background_basis")
    if (
        background_basis.ndim != 3
        or background_basis.shape[:2] != stamp.data.shape
        or not bool(torch.isfinite(background_basis).all())
    ):
        raise ValueError("background_basis must be finite with shape [H,W,K]")
    design = torch.cat((profile.unsqueeze(-1), background_basis), dim=-1)
    valid = stamp.valid_mask
    n_rows = int(valid.sum())
    n_columns = design.shape[-1]
    if n_rows < n_columns:
        raise ValueError(
            "rank-deficient stamp: fewer kept pixels than linear coefficients"
        )
    unit_columns = rcond is None
    if rcond is None:
        rcond = torch.finfo(stamp.data.dtype).eps * max(n_rows, n_columns)
    if not math.isfinite(rcond) or not 0 <= rcond < 1:
        raise ValueError("rcond must be finite in [0,1)")
    inverse_std = stamp.variance[valid].rsqrt()
    whitened = design[valid] * inverse_std[:, None]
    target = stamp.data[valid] * inverse_std
    if not bool(torch.isfinite(whitened).all()) or not bool(
        torch.isfinite(target).all()
    ):
        raise ValueError("whitened data/design overflow; check variance and data scale")
    tested = whitened.detach()
    if unit_columns:
        tested = tested / _column_norms(tested)
    singular_values = torch.linalg.svdvals(tested)
    if bool(singular_values[-1] <= rcond * singular_values[0]):
        raise ValueError(
            "rank-deficient stamp: flux/background coefficients are not identifiable"
        )
    q, r = torch.linalg.qr(whitened, mode="reduced")
    coefficients = _least_squares(q, r, whitened, target.unsqueeze(-1)).squeeze(-1)
    prediction = design @ coefficients
    # Masked nonfinite pixels are removed before arithmetic, including residuals.
    safe_data = torch.where(valid, stamp.data, torch.zeros_like(stamp.data))
    residual = torch.where(valid, safe_data - prediction, torch.zeros_like(prediction))
    chi2 = (residual[valid] * inverse_std).square().sum()
    inverse_r = torch.linalg.solve_triangular(
        r, torch.eye(n_columns, dtype=r.dtype, device=r.device), upper=True
    )
    return NativeStarFit(
        flux=coefficients[0],
        background_coefficients=coefficients[1:],
        prediction=prediction,
        residual=residual,
        chi2=chi2,
        degrees_of_freedom=n_rows - n_columns,
        conditional_covariance=inverse_r @ inverse_r.mT,
        retained_response=profile.sum(),
        valid_response=profile[valid].sum(),
    )


__all__ = [
    "BilinearSplinePixelResponse",
    "CauchyPixelResponse",
    "GaussianPixelResponse",
    "IntegratedPixelResponse",
    "NativePixelStamp",
    "NativeStarFit",
    "PixelIntegratedResponse",
    "SourceConditionedPixelResponse",
    "SplinePixelResponse",
    "native_pixel_stamp",
    "profile_native_star",
]
