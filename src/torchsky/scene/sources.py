"""Known-source catalog scenes with fixed morphology and linear photometry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor

from ..map.field.types import FieldObservation
from ..map.operators.psf import psf_support_radius
from ..map.scenes import SceneRepresentation, target_to_field_observation
from ..map.target import TargetRenderSpec
from ..sphere.moc import MOC
from ..wcs.core import WCS, _sky_wcs
from ..device import _as_tensor, _to
from ._profiles import ExposurePSF, Window
from .gaussians import _sky_from_pixel_arcsec


POINT_MORPHOLOGY = 0
GAUSSIAN_MORPHOLOGY = 1
TEMPLATE_MORPHOLOGY = 2
SERSIC_MORPHOLOGY = 3

_MORPHOLOGY_NAMES = {
    "point": POINT_MORPHOLOGY,
    "gaussian": GAUSSIAN_MORPHOLOGY,
    "template": TEMPLATE_MORPHOLOGY,
    "sersic": SERSIC_MORPHOLOGY,
}


# Pixels added around the support of a source and the halo of its PSF.
_STAMP_MARGIN = 2


@dataclass(frozen=True)
class SourceStamp:
    source_index: int
    y_slice: slice
    x_slice: slice
    data: Tensor


@dataclass(frozen=True)
class _Projection:
    """Components of a catalogue scene placed on the pixel grid of one exposure.

    ``corner`` (a CPU copy of ``x, y``) and ``extent`` (half-size of the support
    plus the PSF halo, pixels) describe the reach of each component; ``windows``
    is that reach plus a margin, clipped to the image, or ``None`` outside it.
    """

    wcs: WCS
    psf: ExposurePSF
    row: Mapping[int, int]
    x: Tensor
    y: Tensor
    pixel_from_sky: Tensor
    corner: Tensor
    extent: Tensor
    windows: list[Window | None]


def _axis(like: Tensor, size: int) -> Tensor:
    return torch.arange(size, dtype=like.dtype, device=like.device)


def _ellipse(angle_deg: Tensor, major: Tensor, minor: Tensor) -> Tensor:
    """(east, north) from the unit circle for a position angle east of north."""
    angle = torch.deg2rad(angle_deg)
    sin, cos = torch.sin(angle), torch.cos(angle)
    return torch.stack(
        (
            torch.stack((sin * major, -cos * minor)),
            torch.stack((cos * major, sin * minor)),
        )
    )


def offset_sky(
    lon: Tensor, lat: Tensor, east_arcsec: Tensor, north_arcsec: Tensor
) -> tuple[Tensor, Tensor]:
    """Sky position of an offset in the plane tangent at ``lon``, ``lat`` (degrees)."""
    xi = torch.deg2rad(east_arcsec / 3600.0)
    eta = torch.deg2rad(north_arcsec / 3600.0)
    sin, cos = torch.sin(torch.deg2rad(lat)), torch.cos(torch.deg2rad(lat))
    across = cos - eta * sin
    new_lon = lon + torch.rad2deg(torch.atan2(xi, across))
    new_lat = torch.rad2deg(torch.atan2(sin + eta * cos, torch.hypot(xi, across)))
    return torch.remainder(new_lon, 360.0), new_lat


def _real_rows(value: Any, *, name: str, device: torch.device) -> Tensor:
    tensor = torch.as_tensor(value, device=device)
    if not tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"{name} must be a real floating tensor")
    tensor = tensor.reshape(-1)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must be finite")
    return tensor


def _integer_rows(value: Any, *, name: str, device: torch.device) -> Tensor:
    tensor = torch.as_tensor(value, device=device)
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"{name} must be an integer tensor")
    return tensor.to(torch.int64).reshape(-1)


def _normalize_morphology(
    morphology: str | Sequence[str] | Tensor,
    count: int,
    *,
    device: torch.device,
) -> Tensor:
    if isinstance(morphology, str):
        try:
            code = _MORPHOLOGY_NAMES[morphology.strip().lower()]
        except KeyError as exc:
            raise ValueError(f"unsupported morphology {morphology!r}") from exc
        return torch.full((count,), code, dtype=torch.int64, device=device)
    if isinstance(morphology, Tensor):
        codes = _integer_rows(morphology, name="morphology", device=device)
    else:
        try:
            codes = torch.tensor(
                [_MORPHOLOGY_NAMES[str(item).strip().lower()] for item in morphology],
                dtype=torch.int64,
                device=device,
            )
        except KeyError as exc:
            raise ValueError(f"unsupported morphology {exc.args[0]!r}") from exc
    if codes.numel() != count:
        raise ValueError("morphology must match the number of components")
    if bool(((codes < POINT_MORPHOLOGY) | (codes > SERSIC_MORPHOLOGY)).any()):
        raise ValueError(
            "morphology codes must be 0 (point), 1 (gaussian), 2 (template), or 3 (sersic)"
        )
    return codes


def _packed_slices(lengths: Tensor) -> Tensor:
    stops = torch.cumsum(lengths.to(torch.int64), dim=0)
    starts = torch.cat((torch.zeros_like(stops[:1]), stops[:-1]))
    return torch.stack((starts, stops), dim=1)


class SourceCatalogScene(SceneRepresentation):
    """A caller-defined fixed-morphology source catalog with linear coefficients."""

    def __init__(
        self,
        lon: Tensor | None = None,
        lat: Tensor | None = None,
        *,
        positions: Tensor | None = None,
        component_ids: Tensor | None = None,
        morphology: str | Sequence[str] | Tensor = "point",
        gaussian_parameters: Tensor | None = None,
        sersic_parameters: Tensor | None = None,
        fixed_templates: Tensor | None = None,
        template_data: Tensor | None = None,
        template_slices: Tensor | None = None,
        template_shapes: Tensor | None = None,
        template_pixel_scale_arcsec: Tensor | float | None = None,
        coefficients: Tensor | None = None,
        band_labels: Sequence[str] | None = None,
        spectral_basis: Tensor | None = None,
        parameter_slices: Tensor | None = None,
        support_footprints: Sequence[MOC] | None = None,
        support_uniq: Tensor | None = None,
        support_slices: Tensor | None = None,
        support_radius_arcsec: Tensor | float | None = None,
        footprint_order: int = 16,
    ) -> None:
        if positions is not None:
            if lon is not None or lat is not None:
                raise ValueError("positions and lon/lat are mutually exclusive")
            position_tensor = torch.as_tensor(positions)
            if position_tensor.ndim != 2 or position_tensor.shape[1] != 2:
                raise ValueError("positions must have shape (components, 2)")
            lon = position_tensor[:, 0]
            lat = position_tensor[:, 1]
        if lon is None or lat is None:
            raise ValueError("supply either positions or both lon and lat")
        lon_t = torch.as_tensor(lon)
        if not lon_t.is_floating_point() or lon_t.is_complex():
            raise TypeError("lon must be a real floating tensor")
        device = lon_t.device
        self.lon = _real_rows(lon_t, name="lon", device=device)
        self.lat = _real_rows(lat, name="lat", device=device).to(dtype=self.lon.dtype)
        if self.lon.numel() != self.lat.numel():
            raise ValueError("lon and lat must have the same number of components")
        if bool((self.lat.abs() > 90.0).any()):
            raise ValueError("lat must be in [-90, 90] degrees")
        self.lon = torch.remainder(self.lon, 360.0)
        count = int(self.lon.numel())
        self.component_ids = (
            torch.arange(count, dtype=torch.int64, device=device)
            if component_ids is None
            else _integer_rows(component_ids, name="component_ids", device=device)
        )
        if self.component_ids.numel() != count:
            raise ValueError("component_ids must match the number of components")
        if self.component_ids.numel() != torch.unique(self.component_ids).numel():
            raise ValueError("component_ids must be unique")
        self.morphology_codes = _normalize_morphology(morphology, count, device=device)
        self.footprint_order = int(footprint_order)
        if self.footprint_order < 0 or self.footprint_order > 29:
            raise ValueError("footprint_order must be between 0 and 29")

        if gaussian_parameters is None:
            gaussian = self.lon.new_zeros((count, 3))
        else:
            gaussian = _as_tensor(
                gaussian_parameters, dtype=self.lon.dtype, device=device
            )
            if gaussian.shape != (count, 3):
                raise ValueError("gaussian_parameters must have shape (components, 3)")
            if not bool(torch.isfinite(gaussian).all()):
                raise ValueError("gaussian_parameters must be finite")
        gaussian_rows = self.morphology_codes == GAUSSIAN_MORPHOLOGY
        if bool(gaussian_rows.any()):
            if bool((gaussian[gaussian_rows, :2] <= 0).any()):
                raise ValueError(
                    "Gaussian major/minor sigma must be positive arcseconds"
                )
            if bool((gaussian[gaussian_rows, 1] > gaussian[gaussian_rows, 0]).any()):
                raise ValueError("Gaussian minor sigma cannot exceed major sigma")
        self.gaussian_parameters = gaussian

        if sersic_parameters is None:
            sersic = self.lon.new_zeros((count, 4))
        else:
            sersic = _as_tensor(sersic_parameters, dtype=self.lon.dtype, device=device)
            if sersic.shape != (count, 4):
                raise ValueError("sersic_parameters must have shape (components, 4)")
            if not bool(torch.isfinite(sersic).all()):
                raise ValueError("sersic_parameters must be finite")
        sersic_rows = self.morphology_codes == SERSIC_MORPHOLOGY
        if bool(sersic_rows.any()):
            selected = sersic[sersic_rows]
            if bool((selected[:, 0] <= 0).any()):
                raise ValueError("Sersic half-light radius must be positive arcseconds")
            if bool(((selected[:, 1] <= 0) | (selected[:, 1] > 1)).any()):
                raise ValueError("Sersic axis ratio must be in (0, 1]")
            if bool(((selected[:, 3] < 0.3) | (selected[:, 3] > 8.0)).any()):
                raise ValueError("Sersic index must be in [0.3, 8]")
        self.sersic_parameters = sersic

        if fixed_templates is not None:
            if (
                template_data is not None
                or template_slices is not None
                or template_shapes is not None
            ):
                raise ValueError(
                    "fixed_templates and packed template inputs are mutually exclusive"
                )
            dense = _as_tensor(fixed_templates, dtype=self.lon.dtype, device=device)
            if dense.ndim != 3 or int(dense.shape[0]) != count:
                raise ValueError(
                    "fixed_templates must have shape (components, height, width)"
                )
            template_shapes = torch.tensor(
                [[int(dense.shape[1]), int(dense.shape[2])]] * count,
                dtype=torch.int64,
                device=device,
            )
            lengths = template_shapes.prod(dim=1)
            template_slices = _packed_slices(lengths)
            template_data = dense.reshape(-1)
        self.template_data = (
            self.lon.new_empty((0,))
            if template_data is None
            else _as_tensor(template_data, dtype=self.lon.dtype, device=device).reshape(
                -1
            )
        )
        self.template_slices = (
            torch.zeros((count, 2), dtype=torch.int64, device=device)
            if template_slices is None
            else _as_tensor(template_slices, dtype=torch.int64, device=device)
        )
        self.template_shapes = (
            torch.zeros((count, 2), dtype=torch.int64, device=device)
            if template_shapes is None
            else _as_tensor(template_shapes, dtype=torch.int64, device=device)
        )
        if self.template_slices.shape != (count, 2) or self.template_shapes.shape != (
            count,
            2,
        ):
            raise ValueError(
                "template_slices and template_shapes must have shape (components, 2)"
            )
        if template_pixel_scale_arcsec is None:
            scale = self.lon.new_zeros((count, 2))
        else:
            scale = _as_tensor(
                template_pixel_scale_arcsec, dtype=self.lon.dtype, device=device
            )
            if scale.ndim == 0:
                scale = scale.expand(count, 2).clone()
            elif scale.ndim == 1 and scale.numel() == count:
                scale = scale[:, None].expand(count, 2).clone()
            elif scale.shape == (2,):
                scale = scale[None, :].expand(count, 2).clone()
            elif scale.shape != (count, 2):
                raise ValueError(
                    "template_pixel_scale_arcsec must be scalar, (2,), (components,), or (components, 2)"
                )
        self.template_pixel_scale_arcsec = scale
        template_rows = self.morphology_codes == TEMPLATE_MORPHOLOGY
        for index in torch.nonzero(template_rows, as_tuple=False).flatten().tolist():
            start, stop = (int(value) for value in self.template_slices[index].tolist())
            shape = tuple(int(value) for value in self.template_shapes[index].tolist())
            if min(shape) <= 0 or stop - start != math.prod(shape):
                raise ValueError(
                    "each template morphology requires a valid packed slice and shape"
                )
            if start < 0 or stop > self.template_data.numel() or start >= stop:
                raise ValueError("template slice is outside template_data")
            values = self.template_data[start:stop]
            if (
                not bool(torch.isfinite(values).all())
                or bool((values < 0).any())
                or not bool(values.sum() > 0)
            ):
                raise ValueError(
                    "fixed templates must be finite, non-negative, and have positive sum"
                )
            if bool((self.template_pixel_scale_arcsec[index] <= 0).any()):
                raise ValueError("template morphologies require positive pixel scale")

        self.band_labels = tuple(str(value) for value in (band_labels or ()))
        if len(set(self.band_labels)) != len(self.band_labels):
            raise ValueError("band_labels must be unique")
        basis = (
            None
            if spectral_basis is None
            else _as_tensor(spectral_basis, dtype=self.lon.dtype, device=device)
        )
        if basis is not None:
            if basis.ndim != 2 or int(basis.shape[0]) != len(self.band_labels):
                raise ValueError(
                    "spectral_basis must have shape (len(band_labels), basis_size)"
                )
            if not bool(torch.isfinite(basis).all()):
                raise ValueError("spectral_basis must be finite")
        self.spectral_basis = basis
        width = (
            int(basis.shape[1]) if basis is not None else max(len(self.band_labels), 1)
        )
        if coefficients is None:
            coefficient_matrix = self.lon.new_zeros((count, width))
        else:
            coefficient_matrix = _as_tensor(
                coefficients, dtype=self.lon.dtype, device=device
            )
            if coefficient_matrix.ndim == 1:
                if count == 0:
                    coefficient_matrix = coefficient_matrix.reshape(0, width)
                elif coefficient_matrix.numel() == count:
                    coefficient_matrix = coefficient_matrix[:, None]
                else:
                    coefficient_matrix = coefficient_matrix.reshape(1, -1)
            if (
                coefficient_matrix.ndim != 2
                or int(coefficient_matrix.shape[0]) != count
            ):
                raise ValueError(
                    "coefficients must have shape (components, coefficient_count)"
                )
            if not bool(torch.isfinite(coefficient_matrix).all()):
                raise ValueError("coefficients must be finite")
        width = int(coefficient_matrix.shape[1])
        if basis is not None and int(basis.shape[1]) != width:
            raise ValueError("coefficient width must match spectral_basis width")
        if basis is None and self.band_labels and width != len(self.band_labels):
            raise ValueError("per-band coefficient width must match band_labels")
        self._coefficient_width = width
        default_slices = torch.stack(
            (
                torch.arange(count, device=device, dtype=torch.int64) * width,
                (torch.arange(count, device=device, dtype=torch.int64) + 1) * width,
            ),
            dim=1,
        )
        self.parameter_slices = (
            default_slices
            if parameter_slices is None
            else _as_tensor(parameter_slices, dtype=torch.int64, device=device)
        )
        if self.parameter_slices.shape != (count, 2):
            raise ValueError("parameter_slices must have shape (components, 2)")
        if bool((self.parameter_slices[:, 0] < 0).any()) or bool(
            (self.parameter_slices[:, 1] <= self.parameter_slices[:, 0]).any()
        ):
            raise ValueError(
                "parameter_slices must contain ordered non-negative ranges"
            )
        lengths = self.parameter_slices[:, 1] - self.parameter_slices[:, 0]
        if count and bool((lengths != width).any()):
            raise ValueError("each parameter slice length must match coefficient width")
        self.parameter_count = (
            0 if count == 0 else int(self.parameter_slices[:, 1].max().item())
        )
        # Later components overwrite the shared ones, so a difference shows on reading.
        self.coefficients = self.lon.new_zeros((self.parameter_count,)).index_put(
            (self._coefficient_index(),), coefficient_matrix
        )
        if not torch.equal(
            self._coefficient_rows(self.coefficients), coefficient_matrix
        ):
            raise ValueError(
                "shared parameter slices require identical initial coefficients"
            )

        self._support_follows_shape = support_radius_arcsec is None
        if support_radius_arcsec is None:
            radius = self._shape_support()
        else:
            radius = _as_tensor(
                support_radius_arcsec, dtype=self.lon.dtype, device=device
            )
            if radius.ndim == 0:
                radius = radius.expand(count).clone()
            else:
                radius = radius.reshape(-1)
            if (
                radius.numel() != count
                or not bool(torch.isfinite(radius).all())
                or bool((radius < 0).any())
            ):
                raise ValueError(
                    "support_radius_arcsec must be finite, non-negative, and match components"
                )
        self.support_radius_arcsec = radius
        if support_footprints is not None and (
            support_uniq is not None or support_slices is not None
        ):
            raise ValueError(
                "support_footprints and packed support inputs are mutually exclusive"
            )
        if support_footprints is not None:
            if len(support_footprints) != count or any(
                not isinstance(item, MOC) for item in support_footprints
            ):
                raise ValueError(
                    "support_footprints must contain one MOC per component"
                )
            lengths = torch.tensor(
                [item.uniq.numel() for item in support_footprints],
                dtype=torch.int64,
                device=device,
            )
            support_slices = _packed_slices(lengths)
            support_uniq = (
                torch.cat([item.uniq.to(device=device) for item in support_footprints])
                if count and int(lengths.sum().item())
                else torch.empty(0, dtype=torch.int64, device=device)
            )
        self.support_uniq = (
            None
            if support_uniq is None
            else _as_tensor(support_uniq, dtype=torch.int64, device=device).reshape(-1)
        )
        self.support_slices = (
            None
            if support_slices is None
            else _as_tensor(support_slices, dtype=torch.int64, device=device)
        )
        if (self.support_uniq is None) != (self.support_slices is None):
            raise ValueError(
                "support_uniq and support_slices must be supplied together"
            )
        if self.support_slices is not None:
            assert self.support_uniq is not None  # supplied together (checked above)
            if self.support_slices.shape != (count, 2):
                raise ValueError("support_slices must have shape (components, 2)")
            if (
                bool((self.support_slices[:, 0] < 0).any())
                or bool((self.support_slices[:, 1] < self.support_slices[:, 0]).any())
                or bool((self.support_slices[:, 1] > self.support_uniq.numel()).any())
            ):
                raise ValueError(
                    "support_slices must be ordered ranges inside support_uniq"
                )

    @property
    def device(self) -> torch.device:
        return self.lon.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lon.dtype

    @property
    def component_count(self) -> int:
        return int(self.lon.numel())

    def _shape_support(self) -> Tensor:
        """Default support radius (arcsec): 4 sigma, 8 half-light radii, or the
        half-diagonal of a template."""
        codes = self.morphology_codes
        size = self.template_shapes.to(self.dtype) * self.template_pixel_scale_arcsec
        radius = torch.zeros_like(self.lon)
        for code, value in (
            (GAUSSIAN_MORPHOLOGY, 4.0 * self.gaussian_parameters[:, 0]),
            (SERSIC_MORPHOLOGY, 8.0 * self.sersic_parameters[:, 0]),
            (TEMPLATE_MORPHOLOGY, 0.5 * torch.linalg.vector_norm(size, dim=1)),
        ):
            radius = torch.where(codes == code, value, radius)
        return radius

    def component_parameters(self, index: int, values: Tensor | None = None) -> Tensor:
        start, stop = (int(value) for value in self.parameter_slices[index].tolist())
        state = self.coefficients if values is None else values
        if state.ndim != 1 or state.numel() != self.parameter_count:
            raise ValueError("parameter values must match scene.parameter_count")
        return state[start:stop]

    def _coefficient_index(self) -> Tensor:
        offsets = torch.arange(self._coefficient_width, device=self.device)
        return self.parameter_slices[:, :1] + offsets

    def _coefficient_rows(self, values: Tensor) -> Tensor:
        """Packed ``values`` as ``(components, coefficient_width)``."""
        return values[self._coefficient_index()]

    def spectral_weights(self, band_name: str | None) -> Tensor:
        width = self._coefficient_width
        if self.spectral_basis is not None:
            if band_name not in self.band_labels:
                return self.lon.new_zeros(width)
            return self.spectral_basis[self.band_labels.index(str(band_name))]
        if self.band_labels:
            weights = self.lon.new_zeros(width)
            if band_name in self.band_labels:
                weights[self.band_labels.index(str(band_name))] = 1.0
            return weights
        if width != 1:
            raise ValueError(
                "multi-coefficient scenes require band_labels or spectral_basis"
            )
        return self.lon.new_ones(1)

    def component_flux(
        self,
        index: int,
        band_name: str | None,
        values: Tensor | None = None,
    ) -> Tensor:
        return torch.dot(
            self.component_parameters(index, values), self.spectral_weights(band_name)
        )

    def support_footprint(self, index: int) -> MOC:
        if self.support_uniq is not None and self.support_slices is not None:
            start, stop = (int(value) for value in self.support_slices[index].tolist())
            return MOC(self.support_uniq[start:stop])
        radius_deg = float(self.support_radius_arcsec[index].detach().item()) / 3600.0
        if radius_deg == 0.0:
            return MOC.from_lonlat(
                self.lon[index], self.lat[index], self.footprint_order
            )
        return MOC.from_circle(
            float(self.lon[index].detach().item()),
            float(self.lat[index].detach().item()),
            radius_deg,
            max_order=self.footprint_order,
        )

    def support_footprints(self) -> tuple[MOC, ...]:
        return tuple(
            self.support_footprint(index) for index in range(self.component_count)
        )

    def _template(self, index: int) -> Tensor:
        start, stop = (int(value) for value in self.template_slices[index].tolist())
        height, width = (int(value) for value in self.template_shapes[index].tolist())
        return self.template_data[start:stop].reshape(height, width)

    def _project(
        self,
        observation: FieldObservation,
        indices: Sequence[int] | None = None,
        *,
        psf: ExposurePSF | None = None,
        with_geometry: bool = False,
    ) -> _Projection:
        """Pixel positions, local geometry and stamps of components on an exposure.

        ``d(pixel) / d(sky)`` is NaN for components without a support radius unless
        ``with_geometry`` asks for it.
        """
        if observation.image.device != self.device:
            raise ValueError("scene and observation must share a device")
        wcs = _sky_wcs(observation.header).to(self.device)
        height, width = (int(value) for value in observation.image.shape)
        if indices is None:
            lon, lat = self.lon, self.lat
            support = self.support_radius_arcsec
            indices = range(self.component_count)
        else:
            rows = torch.tensor(list(indices), dtype=torch.int64, device=self.device)
            lon, lat = self.lon[rows], self.lat[rows]
            support = self.support_radius_arcsec[rows]
        x, y = wcs.world_to_pixel(lon, lat)
        centre = torch.stack((x, y), dim=-1)
        finite = torch.isfinite(centre).all(dim=-1)
        geometry = centre.new_full((len(indices), 2, 2), float("nan"))
        extended = torch.nonzero(
            finite if with_geometry else finite & (support > 0), as_tuple=False
        ).flatten()
        reach = centre.new_zeros((len(indices), 2))
        if extended.numel():
            sky_from_pixel = _sky_from_pixel_arcsec(
                wcs, centre[extended], lat[extended].to(x.dtype)
            )
            geometry = geometry.index_put((extended,), torch.linalg.inv(sky_from_pixel))
            # The support circle is an ellipse in pixels; its half-extent along a
            # pixel axis is the norm of that row of d(pixel) / d(sky).
            reach[extended] = torch.linalg.vector_norm(
                geometry[extended].detach(), dim=-1
            ) * support[extended, None].detach().to(x.dtype)
        halo_y, halo_x = psf_support_radius(observation.psf_spec)
        corner = _to(centre.detach(), "cpu", torch.float64)
        extent = _to(reach, "cpu", torch.float64) + torch.tensor(
            [float(halo_x), float(halo_y)], dtype=torch.float64
        )
        inside = finite.to("cpu") & torch.isfinite(extent).all(dim=-1)
        # Positions far off the image would overflow int64 once they are floored.
        limit = 4.0 * (height + width) + extent.amax(dim=-1, keepdim=True)
        inside &= (corner.abs() <= limit).all(dim=-1)
        corner = torch.where(inside[:, None], corner, torch.zeros_like(corner))
        extent = torch.where(inside[:, None], extent, torch.zeros_like(extent))
        base = torch.floor(corner)
        margin = torch.ceil(extent) + _STAMP_MARGIN
        low, high = base - margin, base + margin + 2.0
        size = torch.tensor([width, height], dtype=torch.float64)
        low = torch.minimum(low.clamp_min(0.0), size)
        high = torch.minimum(high.clamp_min(0.0), size)
        inside &= (low < high).all(dim=-1)
        windows: list[Window | None] = [
            (y0, y1, x0, x1) if keep else None
            for keep, (x0, y0), (x1, y1) in zip(
                inside.tolist(),
                low.to(torch.int64).tolist(),
                high.to(torch.int64).tolist(),
                strict=True,
            )
        ]
        return _Projection(
            wcs=wcs,
            psf=ExposurePSF(
                observation.psf_spec, (height, width), dtype=x.dtype, device=x.device
            )
            if psf is None
            else psf,
            row={index: row for row, index in enumerate(indices)},
            x=x,
            y=y,
            pixel_from_sky=geometry,
            corner=corner,
            extent=extent,
            windows=windows,
        )

    def _render(
        self,
        index: int,
        projection: _Projection,
        window: Window,
        *,
        chunk_size: int | None = None,
        shift: tuple[float, float] = (0.0, 0.0),
    ) -> Tensor:
        """Unit-flux image of one component on a window of the exposure.

        ``shift`` moves its centre by ``(x, y)`` pixels.
        """
        row = projection.row[index]
        x, y = projection.x[row] + shift[0], projection.y[row] + shift[1]
        code = int(self.morphology_codes[index].item())
        if code == POINT_MORPHOLOGY:
            return projection.psf.points(
                x.reshape(1), y.reshape(1), torch.ones_like(x).reshape(1), window
            )
        if code == TEMPLATE_MORPHOLOGY:
            template = self._template(index)
            height, width = template.shape
            sy, sx = self.template_pixel_scale_arcsec[index]
            north, east = torch.meshgrid(
                sy * (_axis(template, height) - 0.5 * (height - 1)),
                sx * (_axis(template, width) - 0.5 * (width - 1)),
                indexing="ij",
            )
            lon, lat = offset_sky(self.lon[index], self.lat[index], east, north)
            sample_x, sample_y = projection.wcs.world_to_pixel(
                lon.reshape(-1), lat.reshape(-1)
            )
            weight = (template / template.sum()).to(dtype=sample_x.dtype)
            return projection.psf.points(
                sample_x, sample_y, weight.reshape(-1), window, chunk_size=chunk_size
            )
        pixel_from_sky = projection.pixel_from_sky[row]
        if code == GAUSSIAN_MORPHOLOGY:
            major, minor, angle_deg = self.gaussian_parameters[index]
            root = pixel_from_sky @ _ellipse(angle_deg, major, minor).to(x.dtype)
            return projection.psf.gaussian(x, y, root @ root.T, window)
        radius, axis_ratio, angle_deg, index_n = self.sersic_parameters[index]
        root = _ellipse(angle_deg, radius, axis_ratio * radius).to(x.dtype)
        return projection.psf.sersic(
            x, y, pixel_from_sky @ root, index_n.to(x.dtype), window
        )

    def render_component(
        self,
        index: int,
        observation: FieldObservation,
        *,
        chunk_size: int | None = None,
    ) -> SourceStamp | None:
        """Unit-flux image of one component, or ``None`` when it misses the image.

        The stamp includes the flux that the PSF brings in from a source centred
        outside the image.
        """
        if index < 0 or index >= self.component_count:
            raise IndexError("component index is out of range")
        projection = self._project(observation, [index])
        window = projection.windows[0]
        if window is None:
            return None
        data = self._render(index, projection, window, chunk_size=chunk_size)
        y0, y1, x0, x1 = window
        return SourceStamp(index, slice(y0, y1), slice(x0, x1), data)

    def render_observation(
        self,
        observation: FieldObservation,
        *,
        parameter_values: Tensor | None = None,
        source_indices: Tensor | Sequence[int] | None = None,
        chunk_size: int | None = None,
    ) -> Tensor:
        output = torch.zeros_like(
            observation.image, dtype=self.dtype, device=self.device
        )
        indices = (
            range(self.component_count)
            if source_indices is None
            else _as_tensor(source_indices, dtype=torch.int64, device=self.device)
            .reshape(-1)
            .tolist()
        )
        projection = self._project(observation, indices)
        for index in indices:
            window = projection.windows[projection.row[index]]
            if window is None:
                continue
            flux = self.component_flux(index, observation.band_name, parameter_values)
            stamp = self._render(index, projection, window, chunk_size=chunk_size)
            y0, y1, x0, x1 = window
            output[y0:y1, x0:x1] = output[y0:y1, x0:x1] + flux * stamp
        return output.to(dtype=observation.image.dtype)

    def render_to_target(self, target: TargetRenderSpec, **kwargs: Any) -> Tensor:
        observation = kwargs.get("observation")
        if observation is None:
            observation = target_to_field_observation(target, device=self.device)
        return self.render_observation(
            observation,
            parameter_values=kwargs.get("parameter_values"),
            source_indices=kwargs.get("source_indices"),
            chunk_size=kwargs.get("chunk_size"),
        )

    def tensor_catalog(
        self, parameter_values: Tensor | None = None
    ) -> Mapping[str, Tensor]:
        values = self.coefficients if parameter_values is None else parameter_values
        rows = [
            self.component_parameters(index, values)
            for index in range(self.component_count)
        ]
        coefficients = torch.stack(rows) if rows else self.lon.new_empty((0, 0))
        return {
            "component_id": self.component_ids,
            "lon": self.lon,
            "lat": self.lat,
            "morphology_code": self.morphology_codes,
            "coefficients": coefficients,
            "parameter_slices": self.parameter_slices,
        }


__all__ = [
    "GAUSSIAN_MORPHOLOGY",
    "POINT_MORPHOLOGY",
    "SERSIC_MORPHOLOGY",
    "SourceCatalogScene",
    "SourceStamp",
    "TEMPLATE_MORPHOLOGY",
]
