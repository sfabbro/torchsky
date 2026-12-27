"""Physical window measurements and radio brightness conversions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from .device import _as_tensor, _to
from .spectral_response import _BinKind, _check_bin_kind, _check_grid, _CovarianceAction

_C = 299_792_458.0
_H = 6.626_070_15e-34
_K = 1.380_649e-23
_JY = 1.0e-26
_Temperature = Literal["rayleigh_jeans", "planck"]


@dataclass(frozen=True, slots=True)
class SpectralIntegral:
    """Integral over the available interval, with uncertainty and coverage."""

    value: Tensor
    coverage: Tensor
    mask: Tensor
    variance: Tensor | None = None


@dataclass(frozen=True, slots=True)
class SpectralMoments:
    """Line integral and normalized first and second central moments.

    The centroid and second moment are NaN when their integral is zero.
    The second moment can be negative for signed values. ``linewidth`` is
    defined wherever the second moment is finite and nonnegative.
    """

    integral: SpectralIntegral
    centroid: Tensor
    variance: Tensor

    @property
    def linewidth(self) -> Tensor:
        """Square root of the second central moment, in coordinate units."""
        return torch.sqrt(self.variance)


def _footprint(pixel_to_tangent_deg: Tensor) -> Tensor:
    if (
        pixel_to_tangent_deg.shape != (2, 2)
        or not pixel_to_tangent_deg.is_floating_point()
    ):
        raise ValueError("pixel_to_tangent_deg must be a floating 2x2 Jacobian")
    if not bool(torch.isfinite(pixel_to_tangent_deg).all()):
        raise ValueError("pixel_to_tangent_deg must be finite")
    return torch.linalg.inv(pixel_to_tangent_deg)


def _gaussian(covariance: Tensor, radius: int) -> tuple[Tensor, Tensor, Tensor]:
    """A Gaussian of peak one at the pixels up to ``radius`` from its middle, and their
    offsets ``x`` and ``y``."""
    coordinates = torch.arange(
        -radius, radius + 1, dtype=covariance.dtype, device=covariance.device
    )
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    positions = torch.stack((x, y), dim=-1)
    inverse = torch.linalg.inv(covariance)
    exponent = torch.einsum("yxi,...ij,yxj->...yx", positions, inverse, positions)
    return torch.exp(-0.5 * exponent), x, y


@dataclass(frozen=True, slots=True)
class GaussianBeam:
    """Scalar or per-channel restoring beam described by its FITS angles.

    Major and minor axes are angular FWHM in degrees. Position angle is
    measured in degrees east of north. The tensors may be broadcast together.
    """

    major_deg: Tensor
    minor_deg: Tensor
    position_angle_deg: Tensor

    @classmethod
    def from_header(cls, header: Mapping[str, Any]) -> GaussianBeam:
        """The beam that ``BMAJ``, ``BMIN`` and ``BPA`` of an image header give."""
        if "BMAJ" not in header or "BMIN" not in header:
            raise ValueError("the header has no restoring beam (BMAJ and BMIN)")
        return cls(
            *(
                torch.tensor(float(header.get(key, 0)), dtype=torch.float64)
                for key in ("BMAJ", "BMIN", "BPA")
            )
        )

    @property
    def is_scalar(self) -> bool:
        """Whether the same beam applies to every sample."""
        return all(
            x.ndim == 0
            for x in (self.major_deg, self.minor_deg, self.position_angle_deg)
        )

    def solid_angle(self) -> Tensor:
        """Gaussian beam solid angle in steradians."""
        return gaussian_beam_solid_angle(self.major_deg, self.minor_deg)

    def to(self, device: torch.device | str) -> GaussianBeam:
        """Move the restoring beam metadata to a device."""
        return GaussianBeam(
            self.major_deg.to(device),
            self.minor_deg.to(device),
            self.position_angle_deg.to(device),
        )

    def select(self, channels: Tensor) -> GaussianBeam:
        """Select channels from per-channel fields and keep scalar metadata."""

        def pick(value: Tensor) -> Tensor:
            return value if value.ndim == 0 else value[..., channels]

        return GaussianBeam(
            pick(self.major_deg), pick(self.minor_deg), pick(self.position_angle_deg)
        )

    def select_stokes(self, index: int) -> GaussianBeam:
        """Select one Stokes plane in beam arrays shaped ``(Stokes, channels)``."""

        def pick(value: Tensor) -> Tensor:
            return value[index] if value.ndim > 1 else value

        return GaussianBeam(
            pick(self.major_deg), pick(self.minor_deg), pick(self.position_angle_deg)
        )

    def matching_kernel(
        self, target: GaussianBeam, pixel_to_tangent_deg: Tensor, *, radius: int
    ) -> Tensor:
        """Sample a normalized Gaussian kernel that broadens to a target beam.

        The 2-by-2 Jacobian maps pixel offsets ``(x, y)`` to local
        ``(east, north)`` offsets in degrees. Beam parameters can broadcast over
        channels. The output has leading beam dimensions followed by a square
        ``(y, x)`` kernel. Choose the radius for the required truncation error.
        Identity beams yield a central impulse. A general elliptical kernel
        requires a positive definite broadening covariance.
        """
        if type(radius) is not int or radius < 0:
            raise ValueError("radius must be a nonnegative integer")
        footprint = _footprint(pixel_to_tangent_deg)
        source = self._sky_covariance(pixel_to_tangent_deg)
        destination = target._sky_covariance(pixel_to_tangent_deg)
        difference = destination - source
        broaden = footprint @ difference @ footprint.mT
        no_change = (difference == 0).all(dim=(-1, -2))
        eye = torch.eye(2, dtype=broaden.dtype, device=broaden.device)
        broaden = torch.where(no_change[..., None, None], eye, broaden)
        eigen = torch.linalg.eigvalsh(broaden)
        if not bool((torch.isfinite(eigen) & (eigen > 0)).all()):
            raise ValueError(
                "target beam requires a positive definite broadening covariance"
            )
        if radius == 0 and not bool(no_change.all()):
            raise ValueError("a broader target beam requires nonzero kernel radius")
        kernel, x, y = _gaussian(broaden, radius)
        kernel = torch.where(no_change[..., None, None], (x == 0) & (y == 0), kernel)
        return kernel / kernel.sum(dim=(-1, -2), keepdim=True)

    def kernel(self, pixel_to_tangent_deg: Tensor) -> Tensor:
        """Sample the beam itself on pixels, as a kernel that sums to one.

        The Jacobian and the output are those of :meth:`matching_kernel`. The kernel ends
        where the Gaussian falls below the rounding error of its peak.
        """
        footprint = _footprint(pixel_to_tangent_deg)
        covariance = (
            footprint @ self._sky_covariance(pixel_to_tangent_deg) @ footprint.mT
        )
        width = float(torch.linalg.eigvalsh(covariance).max()) ** 0.5
        rounding = torch.finfo(covariance.dtype).eps
        kernel, _, _ = _gaussian(
            covariance, math.ceil(width * math.sqrt(-2 * math.log(rounding)))
        )
        return kernel / kernel.sum(dim=(-1, -2), keepdim=True)

    def _sky_covariance(self, like: Tensor) -> Tensor:
        major, minor, angle = (
            _to(value, device=like.device, dtype=like.dtype)
            for value in (self.major_deg, self.minor_deg, self.position_angle_deg)
        )
        valid = torch.isfinite(major) & torch.isfinite(minor) & torch.isfinite(angle)
        if not bool((valid & (major > 0) & (minor > 0)).all()):
            raise ValueError("beam widths must be positive and beam angles finite")
        angle = torch.deg2rad(angle)
        direction = torch.stack((angle.sin(), angle.cos()), dim=-1)
        perpendicular = torch.stack((angle.cos(), -angle.sin()), dim=-1)
        return (
            major[..., None, None].square()
            * direction[..., None]
            * direction[..., None, :]
            + minor[..., None, None].square()
            * perpendicular[..., None]
            * perpendicular[..., None, :]
        ) / (8 * math.log(2))


@dataclass(frozen=True, slots=True)
class _Window:
    values: Tensor
    weights: Tensor
    coverage: Tensor
    mask: Tensor
    variance: Tensor | None
    origin: Tensor
    offsets: Tensor
    width: Tensor


def _aligned(value: Tensor | float, like: Tensor) -> Tensor:
    return _as_tensor(value, dtype=like.dtype, device=like.device)


def _prepare_window(  # noqa: PLR0913
    values: Tensor,
    edges: Tensor,
    lower: Tensor | float | None,
    upper: Tensor | float | None,
    ivar: Tensor | None,
    mask: Tensor | None,
    kind: _BinKind,
    sampling: Literal["bin", "center"] = "bin",
) -> _Window:
    _check_bin_kind(kind)
    _check_grid(edges, "edges", min_length=2)
    if (
        values.ndim < 1
        or values.shape[-1] + 1 != edges.shape[-1]
        or edges.device != values.device
        or not (values.is_floating_point() or values.is_complex())
    ):
        raise ValueError(
            "floating or complex values and edges must agree in shape and device"
        )
    if sampling not in {"bin", "center"}:
        raise ValueError("sampling must be 'bin' or 'center'")
    dims = values.shape[:-1]
    if torch.broadcast_shapes(dims, edges.shape[:-1]) != dims:
        raise ValueError("leading edge dimensions must broadcast to the value rows")
    dtype = torch.promote_types(
        torch.float32, torch.promote_types(values.real.dtype, edges.dtype)
    )
    edges = edges.to(dtype=dtype)
    lo = torch.minimum(edges[..., :-1], edges[..., 1:])
    hi = torch.maximum(edges[..., :-1], edges[..., 1:])
    first, last = edges[..., 0], edges[..., -1]
    begin = torch.minimum(first, last) if lower is None else _aligned(lower, edges)
    end = torch.maximum(first, last) if upper is None else _aligned(upper, edges)
    begin, end = begin.expand(dims), end.expand(dims)
    interval = end - begin
    if not bool((torch.isfinite(interval) & (interval > 0)).all()):
        raise ValueError("window bounds must be finite and strictly increasing")
    clipped_lo = torch.maximum(lo, begin.unsqueeze(-1))
    clipped_hi = torch.minimum(hi, end.unsqueeze(-1))
    width = (clipped_hi - clipped_lo).clamp_min(0)

    usable = torch.isfinite(values) & (width > 0)
    if mask is not None:
        if mask.dtype != torch.bool or mask.device != values.device:
            raise ValueError("mask must be boolean and on the data device")
        usable = usable & mask.expand_as(values)
    var = None
    if ivar is not None:
        if not ivar.is_floating_point() or ivar.device != values.device:
            raise ValueError("ivar must be floating and on the data device")
        ivar = ivar.expand_as(values)
        usable = usable & torch.isfinite(ivar) & (ivar > 0)
        var = torch.where(usable, torch.where(usable, ivar, 1).reciprocal(), 0)
    supported = torch.where(usable, width, 0)
    fraction = (supported.sum(-1) / interval).clamp(0, 1)
    weights = supported if kind == "density" else supported / (hi - lo)
    origin = begin.unsqueeze(-1)
    offsets = (clipped_lo - origin) + supported * 0.5
    if sampling == "center":
        offsets = (lo - origin) + (hi - lo) * 0.5
    offsets = torch.where(usable, offsets, 0)
    width = supported if sampling == "bin" else torch.zeros_like(supported)
    return _Window(
        torch.where(usable, values, 0),
        weights,
        fraction,
        fraction > 0,
        var,
        origin,
        offsets,
        width,
    )


def _integral(
    window: _Window, covariance: _CovarianceAction | None
) -> SpectralIntegral:
    variance = None
    if covariance is not None:
        transformed = covariance.apply_covariance(window.weights)
        variance = (window.weights * transformed).sum(-1)
    elif window.variance is not None:
        variance = (window.weights.square() * window.variance).sum(-1)
    value = (window.values * window.weights).sum(-1)
    return SpectralIntegral(value, window.coverage, window.mask, variance)


def integrate_spectral(  # noqa: PLR0913
    values: Tensor,
    edges: Tensor,
    *,
    lower: Tensor | float | None = None,
    upper: Tensor | float | None = None,
    kind: _BinKind = "density",
    ivar: Tensor | None = None,
    mask: Tensor | None = None,
    covariance: _CovarianceAction | None = None,
) -> SpectralIntegral:
    """Integrate the covered portion of a piecewise-constant spectrum.

    Edges and optional window bounds share the integration coordinate. For a
    radio velocity integral the input can be Jy/beam samples and the edges can
    be velocity, yielding Jy/beam times velocity. Use a spectral density and
    matching edges for an integral in physical flux units. Supply the full
    covariance action when input channels are correlated.
    """
    window = _prepare_window(values, edges, lower, upper, ivar, mask, kind)
    return _integral(window, covariance)


def spectral_moments(  # noqa: PLR0913
    values: Tensor,
    edges: Tensor,
    *,
    lower: Tensor | float | None = None,
    upper: Tensor | float | None = None,
    kind: _BinKind = "density",
    sampling: Literal["bin", "center"] = "bin",
    ivar: Tensor | None = None,
    mask: Tensor | None = None,
    covariance: _CovarianceAction | None = None,
) -> SpectralMoments:
    """Compute integrated intensity, centroid, and second central moment.

    ``sampling="bin"`` integrates each clipped channel over its support.
    ``sampling="center"`` places each channel contribution at the supplied
    bin's center, as in discrete channel moments. Outputs retain the leading
    dimensions and use positive overlap widths for either axis orientation.
    """
    if values.is_complex():
        raise TypeError("spectral moments require real samples")
    window = _prepare_window(values, edges, lower, upper, ivar, mask, kind, sampling)
    result = _integral(window, covariance)
    mass = window.values * window.weights
    valid = result.mask & torch.isfinite(result.value) & (result.value != 0)
    denominator = torch.where(valid, result.value, 1)
    relative_centroid = (mass * window.offsets).sum(-1) / denominator
    displacement = window.offsets - relative_centroid.unsqueeze(-1)
    second = (mass * (displacement.square() + window.width.square() / 12)).sum(
        -1
    ) / denominator
    centroid = window.origin.squeeze(-1) + relative_centroid
    return SpectralMoments(
        result,
        torch.where(valid, centroid, torch.nan),
        torch.where(valid, second, torch.nan),
    )


@dataclass(frozen=True, slots=True)
class _ScaledCovariance:
    base: _CovarianceAction
    scale: Tensor

    def apply_covariance(self, value: Tensor) -> Tensor:
        return self.scale * self.base.apply_covariance(self.scale * value)


def equivalent_width(  # noqa: PLR0913
    values: Tensor,
    continuum: Tensor,
    edges: Tensor,
    *,
    lower: Tensor | float | None = None,
    upper: Tensor | float | None = None,
    ivar: Tensor | None = None,
    mask: Tensor | None = None,
    covariance: _CovarianceAction | None = None,
) -> SpectralIntegral:
    """Measure absorption-positive equivalent width with a fixed continuum.

    The result integrates ``1 - spectrum / continuum`` over the covered bins
    and propagates sample uncertainty. The continuum must be finite and
    positive on each usable sample.
    """
    if (
        values.is_complex()
        or not continuum.is_floating_point()
        or continuum.device != values.device
    ):
        raise ValueError(
            "equivalent width requires real data and a real continuum on the same device"
        )
    continuum = continuum.expand_as(values)
    valid = torch.isfinite(continuum) & (continuum > 0)
    scale = torch.where(valid, continuum, 1)
    normalized = 1 - values / scale
    norm_cov = (
        _ScaledCovariance(covariance, scale.reciprocal())
        if covariance is not None
        else None
    )
    mask = valid if mask is None else mask & valid
    return integrate_spectral(
        normalized,
        edges,
        lower=lower,
        upper=upper,
        ivar=None if ivar is None else ivar * scale.square(),
        mask=mask,
        covariance=norm_cov,
    )


def gaussian_beam_solid_angle(
    major: Tensor,
    minor: Tensor,
    *,
    unit: Literal["rad", "deg", "arcsec"] = "deg",
) -> Tensor:
    """Return the solid angle in sr of an elliptical Gaussian restoring beam.

    Major and minor axes are full widths at half maximum. Use positive,
    broadcastable widths in the declared angular unit.
    """
    scales = {"rad": 1.0, "deg": math.pi / 180, "arcsec": math.pi / (180 * 3600)}
    if unit not in scales:
        raise ValueError("beam unit must be 'rad', 'deg', or 'arcsec'")
    coefficient = math.pi * scales[unit] ** 2 / (4 * math.log(2))
    valid = (major > 0) & (minor > 0) & torch.isfinite(major) & torch.isfinite(minor)
    return torch.where(valid, major * minor * coefficient, torch.nan)


def _radio_geometry(
    value: Tensor, frequency_hz: Tensor | float, area_sr: Tensor | float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not value.is_floating_point():
        raise TypeError("radio brightness conversion requires real floating samples")
    if value.dtype in {torch.float16, torch.bfloat16}:
        value = value.float()
    frequency = _aligned(frequency_hz, value)
    area = _aligned(area_sr, value)
    valid = (
        (frequency > 0) & (area > 0) & torch.isfinite(frequency) & torch.isfinite(area)
    )
    return value, torch.where(valid, frequency, 1), torch.where(valid, area, 1), valid


def jy_per_beam_to_kelvin(
    values: Tensor,
    frequency_hz: Tensor | float,
    beam_area_sr: Tensor | float,
    *,
    convention: _Temperature = "rayleigh_jeans",
) -> Tensor:
    """Convert flux density per beam to brightness temperature in kelvin.

    Supply the local observing frequency and Gaussian beam solid angle.
    Rayleigh–Jeans temperature supports signed flux densities. Planck
    temperature is defined for nonnegative radiance. Invalid frequency,
    beam area, and Planck radiance produce NaN.
    """
    values, freq, area, valid = _radio_geometry(values, frequency_hz, beam_area_sr)
    if convention == "rayleigh_jeans":
        result = (values / area) * (_JY * _C**2 / (2 * _K)) / freq.square()
    elif convention == "planck":
        valid = valid & (values >= 0) & torch.isfinite(values)
        # Work in Jy/sr, so the denominator is well scaled at radio frequencies.
        radiance = torch.where(values > 0, values / area, 1)
        ratio = ((2 * _H / (_C**2 * _JY)) * freq) * freq.square() / radiance
        temp = ((_H / _K) * freq) / torch.log1p(ratio)
        result = torch.where(values > 0, temp, 0)
    else:
        raise ValueError("brightness convention must be 'rayleigh_jeans' or 'planck'")
    return torch.where(valid, result, torch.nan)


def kelvin_to_jy_per_beam(
    values: Tensor,
    frequency_hz: Tensor | float,
    beam_area_sr: Tensor | float,
    *,
    convention: _Temperature = "rayleigh_jeans",
) -> Tensor:
    """Convert brightness temperature in kelvin to flux density in Jy/beam."""
    values, freq, area, valid = _radio_geometry(values, frequency_hz, beam_area_sr)
    if convention == "rayleigh_jeans":
        result = (values * area) * ((2 * _K / (_C**2 * _JY)) * freq.square())
    elif convention == "planck":
        valid = valid & (values >= 0) & torch.isfinite(values)
        safe_temp = torch.where(values > 0, values, 1)
        factor = ((2 * _H / (_C**2 * _JY)) * freq) * freq.square()
        flux = factor / torch.expm1(((_H / _K) * freq) / safe_temp) * area
        result = torch.where(values > 0, flux, 0)
    else:
        raise ValueError("brightness convention must be 'rayleigh_jeans' or 'planck'")
    return torch.where(valid, result, torch.nan)


__all__ = [
    "GaussianBeam",
    "SpectralIntegral",
    "SpectralMoments",
    "equivalent_width",
    "gaussian_beam_solid_angle",
    "integrate_spectral",
    "jy_per_beam_to_kelvin",
    "kelvin_to_jy_per_beam",
    "spectral_moments",
]
