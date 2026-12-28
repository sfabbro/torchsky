from __future__ import annotations

import torch
from torch import Tensor
from types import EllipsisType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    cast,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
import math
import re
import warnings

from ._geometry import _GeometryMixin, _HeaderIOMixin
from ._math import _wrap_lon180, _wrap_lon360  # noqa: F401
from ._rotation import _RotationMixin

from .tpv import TPV
from ._header_parse import WCSHeaderWarning as WCSHeaderWarning
from .sip import SIP
from .spectral import (
    SpectralTransform,
    _SPECTRAL_HEADER_KEYS,
    _default_spectral_unit,
    _translate_aips_spectral_ctype,
    canonical_spectral_type,
    rest_frequency_from_header,
)
from .tabular import (
    CoupledTabularLookupWCS,
    TabularAxis,
    _CoupledFitsLookup,
)
from ..device import _as_tensor, _to

if TYPE_CHECKING:
    pass

from ._core_support import (  # noqa: F401
    _CELESTIAL_LATITUDE_PREFIXES,
    _CELESTIAL_LONGITUDE_PREFIXES,
    _MPS_PIXEL_IDENTIFICATION_LIMIT_PX,
    _celestial_axis_role,
    _ctype_projection_code,
    _ctype_without_projection,
    _float32_ulp,
)
from ._header_parse import (  # noqa: F401
    _HeaderParseMixin,
    _image_header_view,
)
from ._wcs_state import (  # noqa: F401
    _WCSStateMixin,
)
from ._setup_tensors import (  # noqa: F401
    _SetupTensorsMixin,
)
from ._pixel_world_core import (  # noqa: F401
    _PixelWorldCoreMixin,
)
from ._axes_frames import (  # noqa: F401
    _AxesFramesMixin,
)
from ._mixed import (  # noqa: F401
    _MixedMixin,
)
from ._differentiable import (  # noqa: F401
    _DifferentiableMixin,
)


class DistortionLookupTable:
    """FITS WCS Paper IV 2D distortion lookup table (`CPDIS` / `DET2IM`).

    Matches `astropy.wcs.DistortionLookupTable` semantics:
    1-based FITS pixel coordinates `(x, y)` map to 0-based table indices
    `tx = (x - crval1) / cdelt1 + crpix1 - 1`, `ty = (y - crval2) / cdelt2 + crpix2 - 1`
    and are bilinearly interpolated on `data` (shape `(H, W)` = `(NAXIS2, NAXIS1)`),
    with clamping at table boundaries.
    """

    def __init__(
        self,
        data: Any,
        crpix: tuple[float, float] = (1.0, 1.0),
        crval: tuple[float, float] = (1.0, 1.0),
        cdelt: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        tensor = torch.as_tensor(data)
        if tensor.ndim != 2 or tensor.shape[0] < 1 or tensor.shape[1] < 1:
            raise ValueError("DistortionLookupTable data must be a non-empty 2D array")
        if not tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float64)
        self.data: Tensor = tensor
        self.crpix: tuple[float, float] = (float(crpix[0]), float(crpix[1]))
        self.crval: tuple[float, float] = (float(crval[0]), float(crval[1]))
        self.cdelt: tuple[float, float] = (float(cdelt[0]), float(cdelt[1]))
        if abs(self.cdelt[0]) <= 0.0 or abs(self.cdelt[1]) <= 0.0:
            raise ValueError("DistortionLookupTable cdelt must be non-zero")

    def to(
        self,
        device: str | torch.device,
        dtype: torch.dtype | None = None,
    ) -> "DistortionLookupTable":
        dev = torch.device(device)
        target_dtype = (
            dtype
            if dtype is not None
            else (torch.float32 if dev.type == "mps" else self.data.dtype)
        )
        self.data = _to(self.data, device=dev, dtype=target_dtype)
        return self

    def eval_tensor(self, x1: Tensor, y1: Tensor) -> Tensor:
        """Evaluate bilinear lookup at 1-based FITS pixel coordinates `(x1, y1)`."""
        table = _to(self.data, device=x1.device, dtype=x1.dtype)
        h, w = int(table.shape[0]), int(table.shape[1])
        tx = (x1 - self.crval[0]) / self.cdelt[0] + (self.crpix[0] - 1.0)
        ty = (y1 - self.crval[1]) / self.cdelt[1] + (self.crpix[1] - 1.0)
        tx_c = torch.clamp(tx, 0.0, float(max(w - 1, 0)))
        ty_c = torch.clamp(ty, 0.0, float(max(h - 1, 0)))
        x0 = torch.clamp(torch.floor(tx_c).to(torch.long), 0, max(w - 2, 0))
        y0 = torch.clamp(torch.floor(ty_c).to(torch.long), 0, max(h - 2, 0))
        x_hi = torch.clamp(x0 + 1, 0, max(w - 1, 0))
        y_hi = torch.clamp(y0 + 1, 0, max(h - 1, 0))
        fx = torch.clamp(tx_c - x0.to(tx_c.dtype), 0.0, 1.0)
        fy = torch.clamp(ty_c - y0.to(ty_c.dtype), 0.0, 1.0)
        v00 = table[y0, x0]
        v10 = table[y0, x_hi]
        v01 = table[y_hi, x0]
        v11 = table[y_hi, x_hi]
        return (
            v00 * (1.0 - fx) * (1.0 - fy)
            + v10 * fx * (1.0 - fy)
            + v01 * (1.0 - fx) * fy
            + v11 * fx * fy
        )

    def rebased_for_diagonal_pixel_map(
        self,
        starts: tuple[int, int],
        steps: tuple[int, int],
        *,
        component_axis: int,
    ) -> "DistortionLookupTable":
        if component_axis not in (0, 1):
            raise ValueError("component_axis must be 0 or 1")
        rebased_crval = (
            1.0 + (self.crval[0] - 1.0 - starts[0]) / steps[0],
            1.0 + (self.crval[1] - 1.0 - starts[1]) / steps[1],
        )
        rebased_cdelt = (self.cdelt[0] / steps[0], self.cdelt[1] / steps[1])
        return DistortionLookupTable(
            self.data / steps[component_axis],
            self.crpix,
            rebased_crval,
            rebased_cdelt,
        )


def _require_distortion_lookup_table(table: Any) -> DistortionLookupTable:
    coerced = _coerce_distortion_lookup_table(table)
    assert coerced is not None  # ``table`` is not None
    return coerced


def _coerce_distortion_lookup_table(
    table: Any | None,
) -> DistortionLookupTable | None:
    if table is None:
        return None
    if isinstance(table, DistortionLookupTable):
        return table
    if all(hasattr(table, attr) for attr in ("data", "crpix", "crval", "cdelt")):
        return DistortionLookupTable(
            table.data,
            tuple(table.crpix),
            tuple(table.crval),
            tuple(table.cdelt),
        )
    raise TypeError(
        "distortion lookup table must be a DistortionLookupTable or compatible object"
    )


class PrecisionWarning(UserWarning):
    """A WCS runs in float32 (MPS) with an expected error of half a pixel or more.

    MPS has no float64. The warning is emitted once per WCS when the expected
    float32 position error, ``(ulp32(world) / pixel scale) + ulp32(pixel extent)``
    in pixels, reaches 0.5 pixel: beyond that the nearest pixel can no longer be
    identified reliably. Use CPU or CUDA (float64) for such grids.
    """


class WCS(
    _RotationMixin,
    _GeometryMixin,
    _HeaderIOMixin,
    _HeaderParseMixin,
    _WCSStateMixin,
    _SetupTensorsMixin,
    _PixelWorldCoreMixin,
    _AxesFramesMixin,
    _MixedMixin,
    _DifferentiableMixin,
):
    """PyTorch-native world coordinate system parsed from FITS-style metadata.

    Args:
        header: FITS-style header mapping. An empty mapping creates a default WCS.
        key: Alternate-WCS suffix without the leading keyword letter.
        tabular_axes: Explicit one-dimensional lookup axes keyed by world axis.
        coupled_tabular: Optional coupled multi-axis lookup transform.
        tables: Table resolver used by ``-TAB`` metadata.
        cpdis1: First prior-distortion lookup table.
        cpdis2: Second prior-distortion lookup table.
        det2im1: First detector-to-image lookup table.
        det2im2: Second detector-to-image lookup table.

    Examples:
        >>> from torchsky.wcs import WCS
        >>> wcs = WCS({"NAXIS": 2, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"})
        >>> wcs.pixel_n_dim
        2
    """

    ZENITHAL_CODES = ("TAN", "SIN", "ARC", "ZPN", "STG", "ZEA", "AZP", "SZP", "AIR")
    CYLINDRICAL_CODES = ("CEA", "MER", "CYP", "CAR")
    ALLSKY_CODES = ("AIT", "MOL", "HPX", "SFL", "XPH")
    CONIC_CODES = ("COP", "COE", "COD", "COO")
    POLYCONIC_CODES = ("BON", "PCO")
    QUADCUBE_CODES = ("TSC", "CSC", "QSC")
    PSEUDOCYLINDRICAL_CODES = ("PAR",)
    # NCP is rewritten to slant SIN in __init__ (Paper II §6.1.2); GLS is Global Sinusoidal (§6.1.1).
    SPECIAL_CODES = ("ZPX", "TNX", "TPV", "NCP", "GLS")

    def __init__(
        self,
        header: Optional[Dict[str, Any]] = None,
        key: str = "",
        tabular_axes: Mapping[int, TabularAxis] | None = None,
        coupled_tabular: CoupledTabularLookupWCS | None = None,
        coupled_tabular_axes: Sequence[int] | None = None,
        coupled_tabular_pixel_axes: Sequence[int] | None = None,
        tables: Any = None,
        cpdis1: DistortionLookupTable | Any | None = None,
        cpdis2: DistortionLookupTable | Any | None = None,
        det2im1: DistortionLookupTable | Any | None = None,
        det2im2: DistortionLookupTable | Any | None = None,
        _extra_coupled_tabular: tuple[_CoupledFitsLookup, ...] = (),
        **kwargs: Any,
    ):
        """
        Initialize WCS object.

        Args:
            header: FITS header dictionary (or similar object behaving like dict)
            **kwargs: Manual override for WCS keywords (CRVAL, CRPIX, CD, etc.)
        """
        self.wcs_params: dict[str, Any] = {}
        self.sip: SIP | None = None
        self.tpv: TPV | None = None
        self.cpdis1: DistortionLookupTable | None = _coerce_distortion_lookup_table(
            cpdis1
        )
        self.cpdis2: DistortionLookupTable | None = _coerce_distortion_lookup_table(
            cpdis2
        )
        self.det2im1: DistortionLookupTable | None = _coerce_distortion_lookup_table(
            det2im1
        )
        self.det2im2: DistortionLookupTable | None = _coerce_distortion_lookup_table(
            det2im2
        )
        self.wat_data = {}
        self.wcs_key = self._normalize_wcs_key(key)
        self._pixel_shape: tuple[int, ...] | None = None
        self._image_naxis: int | None = None
        self.tabular_axes: dict[int, TabularAxis] = {}
        self.coupled_tabular: CoupledTabularLookupWCS | None = None
        self.coupled_tabular_axes: tuple[int, ...] = ()
        self.coupled_tabular_pixel_axes: tuple[int, ...] = ()
        # Optional pixel-space affine (corrected -> source) for distorted WCS.
        self._pixel_affine_matrix: Tensor | None = None
        self._pixel_affine_offset: Tensor | None = None
        self._pixel_affine_inv: Tensor | None = None
        self._pixel_affine_inv_offset: Tensor | None = None

        if header is not None:
            image_header = _image_header_view(header)
            self.naxis = self._infer_wcs_naxis(image_header)
            if int(image_header.get("NAXIS", 0)) > 0:
                self._image_naxis = int(image_header["NAXIS"])
            self._pixel_shape = self._infer_pixel_shape(image_header)
            self._parse_header(image_header)
        else:
            self.naxis = int(
                kwargs.get("NAXIS", kwargs.get("WCSAXES", kwargs.get("naxis", 2)))
            )

        # Override with kwargs
        for k, v in kwargs.items():
            k_upper = k.upper()
            if k_upper.startswith("CRVAL"):
                self.wcs_params[k_upper] = float(v)
            elif k_upper.startswith("CRPIX"):
                self.wcs_params[k_upper] = float(v)
            elif k_upper.startswith("CD"):
                self.wcs_params[k_upper] = float(v)
            elif k_upper.startswith("CTYPE"):
                self.wcs_params[k_upper] = str(v)
            else:
                self.wcs_params[k_upper] = v

        self._identify_celestial_axes()
        self._setup_projection_params()
        self._resolve_header_distortions()

        if self.tpv is not None and (
            self._celestial_lon_axis != 0 or self._celestial_lat_axis != 1
        ):
            raise ValueError(
                "TPV distortion requires longitude/latitude to be FITS axes 1/2 in that order"
            )

        if self.naxis != 2 and (
            self.sip is not None
            or self.cpdis1 is not None
            or self.cpdis2 is not None
            or self.det2im1 is not None
            or self.det2im2 is not None
        ):
            raise ValueError(
                "FITS SIP, CPDIS, and DET2IM distortions require a two-dimensional WCS"
            )

        # Default device
        self.device = torch.device("cpu")

        # Move parameters to appropriate buffers/tensors
        self._setup_tensors()
        self._fold_fiducial_offset()

        coupled_fits: tuple[_CoupledFitsLookup, ...] = ()
        if header is not None and tabular_axes is None and tables is not None:
            from .tabular import _load_tabular_wcs_groups_from_fits

            tabular_axes, coupled_fits = _load_tabular_wcs_groups_from_fits(
                header, tables, key=self.wcs_key
            )

        self._setup_tabular_axes(tabular_axes)
        groups = tuple(
            self._bind_coupled_tabular(*group)
            for group in (coupled_fits or _extra_coupled_tabular)
        )
        if not coupled_fits and coupled_tabular is not None:
            primary = self._bind_coupled_tabular(
                coupled_tabular, coupled_tabular_axes, coupled_tabular_pixel_axes
            )
            groups = (primary, *groups)
        self._set_coupled_tabular_groups(groups)
        self._validate_required_tabular_axes()

        self.spectral_transforms = {}
        restfrq = rest_frequency_from_header(self.wcs_params)
        velref = int(self.wcs_params.get("VELREF", 0))

        for axis_idx in range(self.naxis):
            axis_number = axis_idx + 1
            ctype = str(self.wcs_params.get(f"CTYPE{axis_number}", "")).strip().upper()
            ctype, frame = _translate_aips_spectral_ctype(ctype, velref)
            try:
                canonical_spectral_type(ctype)
            except ValueError:
                continue

            self.wcs_params[f"CTYPE{axis_number}"] = ctype
            if frame:
                self.wcs_params.setdefault("SPECSYS", frame)
            cunit = self.wcs_params.get(
                f"CUNIT{axis_number}"
            ) or _default_spectral_unit(ctype)
            self.wcs_params[f"CUNIT{axis_number}"] = cunit
            pv_list: list[float | None] = []
            if ctype.endswith(("-GRI", "-GRA")):
                for j in range(7):
                    pv_key = f"PV{axis_number}_{j}"
                    value = self.wcs_params.get(pv_key)
                    if value is None and header is not None:
                        value = self._header_get(header, pv_key)
                    pv_list.append(None if value is None else float(value))
                    if value is not None:
                        self.wcs_params[pv_key] = float(value)

            self.spectral_transforms[axis_idx] = SpectralTransform(
                ctype=ctype,
                crval=float(self.wcs_params.get(f"CRVAL{axis_number}", 0.0)),
                cunit=cunit,
                restfrq=restfrq,
                pv=pv_list,
            )
        self._compiled_transform_fn = None
        self._compiled_pixel_to_world_2d_fn = None
        self._compiled_world_to_pixel_2d_fn = None
        # Origin -> compiled ``pixels_flat -> world_flat`` for 2D spatial (FITS origin 0/1).
        self._compiled_stack_pixel_to_world: (
            dict[float, Callable[[Tensor], Tensor]] | None
        ) = None
        self._compiled_stack_world_to_pixel: (
            dict[float, Callable[[Tensor], Tensor]] | None
        ) = None

    @classmethod
    def from_table_header(
        cls,
        header: Mapping[str, Any],
        columns: int | Sequence[int],
        *,
        key: str = "",
        tables: Any = None,
    ) -> WCS:
        """Build a WCS for FITS vector-image or pixel-list table columns.

        Pass a single one-based column number for a vector-image cell. Pass a
        sequence of one-based column numbers in pixel-axis order for a pixel
        list. ``key`` selects the table's alternate WCS. A ``tables`` mapping
        may supply named Greenbank values and ``-TAB`` cells from one selected
        row. ``WCST`` and ``WCSX`` labels refer to WCS definitions in that same
        table and row. External coordinate extensions use the regular resolver.
        The returned WCS serializes to equivalent FITS image-header cards.
        """
        from ._table_header import _normalize_table_wcs_header

        normalized = _normalize_table_wcs_header(
            header,
            columns,
            cls._normalize_wcs_key(key),
            row=tables if isinstance(tables, Mapping) else None,
        )
        descriptive = {
            card: value
            for card, value in normalized.items()
            if card == "WCSNAME" or card.startswith(("CRDER", "CSYER"))
        }
        return cls(normalized, tables=tables, **descriptive)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name in ("cpdis1", "cpdis2", "det2im1", "det2im2") and value is not None:
            object.__setattr__(self, "_use_fast_tan", False)
            object.__setattr__(self, "_use_center_equator_fast", False)
            object.__setattr__(self, "_compiled_pixel_to_world_2d_fn", None)

    def _pixel_to_world_2d_fast(
        self, x: Tensor, y: Tensor, origin: float = 0
    ) -> Tuple[Tensor, Tensor]:
        """Fast path for common 2D separate-argument pixel->world calls."""
        if x.shape != y.shape:
            raise RuntimeError("pixel coordinate shapes must match")
        if (
            self._pixel_affine_matrix is not None
            or self._has_paper4_lut()
            or self._is_gls
        ):
            return self._pixel_to_world_2d_core(x, y, float(origin))

        if self._is_center_cylindrical_shortcut():
            rel_x, rel_y = self._detector_relative_pixels(x, y, float(origin))
            xi, eta = self._apply_cd_2d(rel_x, rel_y)
            return self._center_equator_project(xi, eta)

        core_fn = self._compiled_pixel_to_world_2d_fn or self._pixel_to_world_2d_core
        return core_fn(x, y, float(origin))

    def _world_to_pixel_2d_fast(
        self, ra: Tensor, dec: Tensor, iterative: bool = True, origin: float = 0
    ) -> Tuple[Tensor, Tensor]:
        """Fast path for common 2D separate-argument world->pixel calls."""
        if ra.shape != dec.shape:
            raise RuntimeError("world coordinate shapes must match")
        if (
            self._pixel_affine_matrix is not None
            or self._has_paper4_lut()
            or self._is_gls
        ):
            return self._world_to_pixel_2d_core(ra, dec, float(origin))

        # Exact TAN analytic inverse: use direct intermediate coordinates instead of
        # inverse-rotation + zenithal deprojection chain.
        if (
            self._is_tan
            and not self._is_tpv
            and not self._is_tnx
            and not self._is_zpx
            and self._celestial_postrot is None
        ):
            xi, eta = self._tan_intermediate_from_radec(ra, dec)
            if self.sip is None:
                px, py = self._apply_cd_inv_2d(xi, eta)
            else:
                rel_x, rel_y = self._apply_cd_inv_rel_2d(xi, eta)
                rel_x, rel_y = self.sip.invert_distortion(rel_x, rel_y)
                px = rel_x + self._crpix0
                py = rel_y + self._crpix1
            if origin == 1:
                return px, py
            if origin == 0:
                return px.sub(1.0), py.sub(1.0)
            off = float(origin - 1)
            return px.add(off), py.add(off)

        if self._is_center_cylindrical_shortcut():
            xi, eta = self._center_equator_deproject(ra, dec)
            return self._pixels_from_intermediate(xi, eta, float(origin))

        # Fallback to core (optionally per-instance compiled).
        core_fn = self._compiled_world_to_pixel_2d_fn or self._world_to_pixel_2d_core
        return core_fn(ra, dec, float(origin))

    def compile(self, **kwargs: Any) -> "WCS":
        """
        Wrap the pure-Python 2D spatial cores in ``torch.compile``.

        After ``compile()``, use a **stacked pixel tensor** ``pixel_to_world(pixels)``
        with ``pixels.shape == (..., 2)`` for 2D spatial WCS. That path prefers a
        dedicated compiled graph that fuses ``pixels + (1-origin) - CRPIX`` with the
        transform and pole rotation so ``torch.compile`` can optimize end-to-end.
        The inverse ``world_to_pixel(world)`` with ``world.shape == (..., 2)`` uses
        an analogous graph for ``origin`` in ``{0, 1}``. Other ``origin`` values and
        ``naxis > 2`` still use ``_compiled_transform_fn`` / the general inverse
        path on intermediate coords.

        Run ``benchmarks/bench_wcs_small_n_paths.py`` from the torchsky-harness
        checkout for timings against Astropy.

        Args:
            **kwargs: Arguments passed to torch.compile (e.g., mode, options).
        """
        compile_kwargs: dict[str, Any] = {"mode": "reduce-overhead"}
        compile_kwargs.update(kwargs)
        transform_core = self._transform_optimized
        pixel_core = self._pixel_to_world_2d_core
        world_core = self._world_to_pixel_2d_core
        self._compiled_transform_fn = torch.compile(
            lambda rel: transform_core(rel), **compile_kwargs
        )
        self._compiled_pixel_to_world_2d_fn = torch.compile(
            lambda x, y, origin: pixel_core(x, y, origin), **compile_kwargs
        )
        self._compiled_world_to_pixel_2d_fn = torch.compile(
            lambda ra, dec, origin: world_core(ra, dec, origin), **compile_kwargs
        )

        self._compiled_stack_pixel_to_world = {}
        if self.naxis == 2 and self._is_spatial:

            def _make_stack_fn(o: float) -> Callable[[Tensor], Tensor]:
                def _fn(pixels_flat: Tensor) -> Tensor:
                    return self._stacked_pixels_to_world_flat(pixels_flat, o)

                return _fn

            for _origin_key in (0.0, 1.0):
                self._compiled_stack_pixel_to_world[_origin_key] = torch.compile(
                    _make_stack_fn(_origin_key), **compile_kwargs
                )
        else:
            self._compiled_stack_pixel_to_world = None

        self._compiled_stack_world_to_pixel = {}
        if self.naxis == 2 and self._is_spatial:

            def _make_w2p_stack_fn(o: float) -> Callable[[Tensor], Tensor]:
                def _fn(world_flat: Tensor) -> Tensor:
                    return self._stacked_world_to_pixel_flat(world_flat, o)

                return _fn

            for _ow in (0.0, 1.0):
                self._compiled_stack_world_to_pixel[_ow] = torch.compile(
                    _make_w2p_stack_fn(_ow), **compile_kwargs
                )
        else:
            self._compiled_stack_world_to_pixel = None

        return self

    def _mps_float32_error_pixels(self) -> float:
        """Expected float32 (MPS) round-trip position error in pixels.

        One float32 ulp of the largest world value on each celestial axis
        (longitude up to 360 degrees, scaled by ``cos(dec_0)``; latitude up to 90)
        divided by the smallest pixel scale (norm of a CD column, degrees per
        pixel), plus one ulp of the largest pixel coordinate (``NAXISn`` or
        ``2 CRPIXn``). Zero without a celestial pair.
        """
        if not self._has_celestial:
            return 0.0
        cd = self.cd.detach().cpu().to(torch.float64)
        scale = float(torch.linalg.vector_norm(cd, dim=0).min())
        if not scale > 0.0:
            return float("inf")
        world = max(
            _float32_ulp(360.0) * math.cos(math.radians(min(abs(self.delta0), 89.0))),
            _float32_ulp(90.0),
        )
        extent = 1.0
        for i in range(self.naxis):
            size = float(self.wcs_params.get(f"NAXIS{i + 1}", 0.0) or 0.0)
            extent = max(extent, size, 2.0 * abs(float(self.crpix[i])))
        return world / scale + _float32_ulp(extent)

    def _warn_mps_precision(self) -> None:
        """Emit :class:`PrecisionWarning` once per WCS when MPS float32 is too coarse.

        The error estimate reads the CD matrix back to the host, so it is
        computed once per WCS (and per :meth:`to`), not on every MPS call;
        a traced (``torch.compile``) call never syncs: the estimate is a
        property of the WCS and is checked by the eager calls and :meth:`to`.
        """
        if getattr(self, "_mps_precision_warned", False):
            return
        if torch.compiler.is_compiling():
            return
        error = getattr(self, "_mps_error_px_cache", None)
        if error is None:
            error = self._mps_float32_error_pixels()
            self._mps_error_px_cache = error
        if error >= _MPS_PIXEL_IDENTIFICATION_LIMIT_PX:
            self._mps_precision_warned = True
            warnings.warn(
                f"WCS on MPS is float32: expected position error {error:.2f} pixel "
                "(>= 0.5 pixel) at this pixel scale; the nearest pixel is not "
                "reliable. Use CPU or CUDA (float64) for this grid.",
                PrecisionWarning,
                stacklevel=3,
            )

    def to(self, device: Union[str, torch.device]):
        """Move WCS parameters to specified device.

        CUDA and CPU keep float64 cached parameters. MPS is float32-only, so
        cached tensors are cast to float32 there (arcsecond-class error vs
        float64 is expected).
        """
        self.device = torch.device(device)
        target_dtype = torch.float32 if self.device.type == "mps" else None
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(
                    self,
                    name,
                    _to(value, device=self.device, dtype=target_dtype or value.dtype),
                )
        if self.tpv is not None:
            self.tpv.to(self.device)
        if self.sip is not None:
            self.sip.to(self.device)
        for lut_attr in ("cpdis1", "cpdis2", "det2im1", "det2im2"):
            lut_obj = getattr(self, lut_attr, None)
            if lut_obj is not None:
                setattr(
                    self,
                    lut_attr,
                    _require_distortion_lookup_table(lut_obj).to(self.device),
                )
        tabular_dtype = torch.float32 if self.device.type == "mps" else torch.float64
        self.tabular_axes = {
            axis: _to(tabular, device=self.device, dtype=tabular_dtype)
            for axis, tabular in self.tabular_axes.items()
        }
        self._set_coupled_tabular_groups(
            tuple(
                (
                    _to(lookup, device=self.device, dtype=tabular_dtype),
                    world_axes,
                    pixel_axes,
                )
                for lookup, world_axes, pixel_axes in self._coupled_tabular_groups
            )
        )
        if self._pixel_affine_matrix is not None:
            assert self._pixel_affine_offset is not None
            self._set_pixel_affine(self._pixel_affine_matrix, self._pixel_affine_offset)
        self._mps_error_px_cache = None
        if self.device.type == "mps":
            self._warn_mps_precision()
        return self

    # Rows within ``_REF_TOL`` of CRPIX (pixel) / of the CRPIX world position
    # (degrees) are the only ones where the native-longitude chain rule is 0 * inf.
    _REF_TOL = 1e-7
    _KINKED_CODES = ("XPH", "QSC")
    _KINK_STEP = 1e-4

    def slice(
        self,
        view: "slice | int | tuple[slice | int | EllipsisType, ...]",
        *,
        numpy_order: bool = True,
    ) -> "WCS":
        """Return a WCS adjusted for an array slice/cutout.

        By default ``view`` is in NumPy array order, so a 2D image slice is
        ``(rows, columns)`` while FITS pixel axes are updated as ``(x, y)``.
        Positive-step and negative-step slice objects preserve dimensionality. Integer indices
        fix one pixel coordinate and drop the corresponding uncoupled WCS axis.
        """
        pixel_items = self._normalize_wcs_slice(view, numpy_order=numpy_order)
        only_slices = tuple(item for item in pixel_items if isinstance(item, slice))
        if len(only_slices) == len(pixel_items):
            return self._slice_preserve_axes(only_slices)

        fixed_axes: list[int] = []
        slice_items: list[slice] = []
        for axis, item in enumerate(pixel_items):
            axis_len = None if self._pixel_shape is None else self._pixel_shape[axis]
            if isinstance(item, slice):
                slice_items.append(item)
                continue
            fixed_axes.append(axis)
            index = self._normalize_axis_index(item, axis_len)
            slice_items.append(slice(index, index + 1, 1))

        sliced = self._slice_preserve_axes(tuple(slice_items))
        for axis in sorted(fixed_axes, reverse=True):
            sliced = sliced._dropaxis_fixed_at_zero(axis)
        return sliced

    def to_header(
        self, *, relax: bool = True, include_naxis: bool = False
    ) -> dict[str, Any]:
        header = super().to_header(relax=relax, include_naxis=include_naxis)
        suffix = self.wcs_key
        for axis, factor_t in enumerate(self._celestial_unit_factors, start=1):
            factor = float(factor_t.detach().cpu().item())
            if factor == 1.0:
                continue
            crval_key = f"CRVAL{axis}{suffix}"
            if crval_key in header:
                header[crval_key] = float(header[crval_key]) / factor
            cdelt_key = f"CDELT{axis}{suffix}"
            if cdelt_key in header:
                header[cdelt_key] = float(header[cdelt_key]) / factor
            for pixel_axis in range(1, self.naxis + 1):
                cd_key = f"CD{axis}_{pixel_axis}{suffix}"
                if cd_key in header:
                    header[cd_key] = float(header[cd_key]) / factor
        return header

    def _float64_view(self) -> "WCS":
        """This WCS, or a copy on the CPU if it is on MPS, which has no float64.

        ``to`` moves a WCS in place, so the original must not be moved.
        """
        if self.device.type != "mps":
            return self
        return self._clone_preserving_wcs_state().to(torch.device("cpu"))

    def _longitude_first(self) -> "WCS":
        """The same mapping with world axes ``(longitude, latitude)``.

        A header may list latitude first (``CTYPE1 = 'DEC--TAN'``). The pixel axes stay.
        """
        if self.naxis != 2 or not self._is_spatial or self._celestial_lon_axis == 0:
            return self
        key = self.wcs_key
        row = re.compile(
            rf"(CTYPE|CRVAL|CUNIT|CNAME|CDELT|(?:CD|PC|PV|PS)(?=[12]_))([12])((?:_\d+)?{key})"
        )
        header = {}
        for name, value in self.to_header(relax=True, include_naxis=True).items():
            match = row.fullmatch(name)
            if match:
                name = f"{match[1]}{3 - int(match[2])}{match[3]}"
            header[name] = value
        return self._clone_preserving_wcs_state(header=header)

    def _clone_preserving_wcs_state(
        self,
        cards: Mapping[str, Any] | None = None,
        *,
        header: Mapping[str, Any] | None = None,
    ) -> "WCS":
        """A copy with lookup tables and affine state, and ``cards`` in its header."""
        if header is None:
            header = self.to_header(relax=True, include_naxis=True)
        clone = WCS(
            {**header, **(cards or {})},
            key=self.wcs_key,
            cpdis1=self.cpdis1,
            cpdis2=self.cpdis2,
            det2im1=self.det2im1,
            det2im2=self.det2im2,
            **self._wcs_state_constructor_kwargs(),
        ).to(self.device)
        if self._pixel_affine_matrix is not None:
            assert self._pixel_affine_offset is not None
            clone._set_pixel_affine(
                self._pixel_affine_matrix, self._pixel_affine_offset
            )
        return clone

    def _rebase_sip_header_for_diagonal_pixel_map(
        self, header: dict[str, Any], steps: tuple[int, int]
    ) -> None:
        if self.sip is None:
            return
        sx, sy = steps
        coefficient_sets = (
            ("A", self.sip.a_coeffs, sx),
            ("B", self.sip.b_coeffs, sy),
            ("AP", self.sip.ap_coeffs, sx),
            ("BP", self.sip.bp_coeffs, sy),
        )
        for prefix, coefficients, output_scale in coefficient_sets:
            for (p, q), coefficient in coefficients.items():
                header[f"{prefix}_{p}_{q}"] = float(
                    coefficient * (sx**p) * (sy**q) / output_scale
                )

    def _wcs_state_constructor_kwargs(self) -> dict[str, Any]:
        return {
            "tabular_axes": {
                axis + 1: tabular for axis, tabular in self.tabular_axes.items()
            },
            "coupled_tabular": self.coupled_tabular,
            "coupled_tabular_axes": tuple(
                axis + 1 for axis in self.coupled_tabular_axes
            ),
            "coupled_tabular_pixel_axes": tuple(
                axis + 1 for axis in self.coupled_tabular_pixel_axes
            ),
            "_extra_coupled_tabular": tuple(
                (
                    lookup,
                    tuple(axis + 1 for axis in world_axes),
                    tuple(axis + 1 for axis in pixel_axes),
                )
                for lookup, world_axes, pixel_axes in self._coupled_tabular_groups[1:]
            ),
        }

    def _slice_preserve_axes(self, pixel_slices: tuple[slice, ...]) -> "WCS":
        starts: list[int] = []
        stops: list[int | None] = []
        steps: list[int] = []
        new_shape: list[int] | None = [] if self._pixel_shape is not None else None
        for axis, axis_slice in enumerate(pixel_slices):
            axis_len = None if self._pixel_shape is None else self._pixel_shape[axis]
            start, stop, step = self._normalize_axis_slice(axis_slice, axis_len)
            starts.append(start)
            stops.append(stop)
            steps.append(step)
            if new_shape is not None:
                if stop is None:
                    stop = axis_len
                assert stop is not None
                new_shape.append(len(range(start, stop, step)))

        identity = all(
            start == 0
            and step == 1
            and (
                stop is None
                or (self._pixel_shape is not None and stop == self._pixel_shape[axis])
            )
            for axis, (start, stop, step) in enumerate(zip(starts, stops, steps))
        )
        if identity:
            return self._clone_preserving_wcs_state()

        step_t = _as_tensor(
            steps, dtype=self._wcs_coord_dtype(self.device), device=self.device
        )
        start_t = _as_tensor(
            starts, dtype=self._wcs_coord_dtype(self.device), device=self.device
        )

        if self._pixel_affine_matrix is not None:
            if self.naxis < 2:
                raise ValueError("pixel-affine WCS must have at least two axes")
            header = self._copy_wcs_header()
            header["WCSAXES"] = self.naxis
            header["NAXIS"] = self.naxis
            new_crpix = self.crpix.clone()
            new_cd = self.cd_full.clone()
            new_pc = self.pc_full.clone()
            affine_axes = list(self._pixel_affine_axes())
            other_axes = [axis for axis in range(self.naxis) if axis not in affine_axes]
            if other_axes:
                new_crpix[other_axes] = (
                    1.0
                    - (start_t[other_axes] + 1.0 - self.crpix[other_axes])
                    / step_t[other_axes]
                )
                new_cd[:, other_axes] = new_cd[:, other_axes] * step_t[other_axes]
                new_pc[:, other_axes] = new_pc[:, other_axes] * step_t[other_axes]
            for i in range(1, self.naxis + 1):
                header[f"CRPIX{i}"] = float(new_crpix[i - 1].detach().cpu().item())
                unit_factor = float(self._celestial_unit_factors[i - 1].item())
                if self._is_tpv and self._tpv_uses_pixel_intermediate:
                    header[f"CDELT{i}"] = float(self.cdelt[i - 1].item()) / unit_factor
                    for j in range(1, self.naxis + 1):
                        header[f"PC{i}_{j}"] = float(
                            new_pc[i - 1, j - 1].detach().cpu().item()
                        )
                        header.pop(f"CD{i}_{j}", None)
                else:
                    for j in range(1, self.naxis + 1):
                        header[f"CD{i}_{j}"] = (
                            float(new_cd[i - 1, j - 1].detach().cpu().item())
                            / unit_factor
                        )
                    header.pop(f"CDELT{i}", None)
                    for j in range(1, self.naxis + 1):
                        header.pop(f"PC{i}_{j}", None)
                if new_shape is not None:
                    header[f"NAXIS{i}"] = int(new_shape[i - 1])
            sliced = WCS(
                header,
                key=self.wcs_key,
                cpdis1=self.cpdis1,
                cpdis2=self.cpdis2,
                det2im1=self.det2im1,
                det2im2=self.det2im2,
                **self._wcs_state_constructor_kwargs(),
            ).to(self.device)
            spatial_start = start_t[affine_axes]
            assert self._pixel_affine_offset is not None
            step_inv = torch.diag(1.0 / step_t[affine_axes])
            sliced._set_pixel_affine(
                step_inv @ self._pixel_affine_matrix,
                step_inv @ (self._pixel_affine_offset - spatial_start),
            )
            return sliced

        new_crpix = 1.0 - (start_t + 1.0 - self.crpix) / step_t
        new_cd = self.cd_full @ torch.diag(step_t)
        new_pc = self.pc_full @ torch.diag(step_t)

        header = self._copy_wcs_header()
        header["WCSAXES"] = self.naxis
        header["NAXIS"] = self.naxis
        for i in range(1, self.naxis + 1):
            header[f"CRPIX{i}"] = float(new_crpix[i - 1].detach().cpu().item())
            unit_factor = float(self._celestial_unit_factors[i - 1].item())
            if self._is_tpv and self._tpv_uses_pixel_intermediate:
                header[f"CDELT{i}"] = float(self.cdelt[i - 1].item()) / unit_factor
                for j in range(1, self.naxis + 1):
                    header[f"PC{i}_{j}"] = float(
                        new_pc[i - 1, j - 1].detach().cpu().item()
                    )
                    header.pop(f"CD{i}_{j}", None)
            else:
                for j in range(1, self.naxis + 1):
                    header[f"CD{i}_{j}"] = (
                        float(new_cd[i - 1, j - 1].detach().cpu().item()) / unit_factor
                    )
                header.pop(f"CDELT{i}", None)
                for j in range(1, self.naxis + 1):
                    header.pop(f"PC{i}_{j}", None)
            if new_shape is not None:
                header[f"NAXIS{i}"] = int(new_shape[i - 1])

        cpdis1 = self.cpdis1
        cpdis2 = self.cpdis2
        det2im1 = self.det2im1
        det2im2 = self.det2im2
        if self.naxis >= 2:
            spatial_starts = (starts[0], starts[1])
            spatial_steps = (steps[0], steps[1])
            self._rebase_sip_header_for_diagonal_pixel_map(header, spatial_steps)
            if cpdis1 is not None:
                cpdis1 = cpdis1.rebased_for_diagonal_pixel_map(
                    spatial_starts, spatial_steps, component_axis=0
                )
            if cpdis2 is not None:
                cpdis2 = cpdis2.rebased_for_diagonal_pixel_map(
                    spatial_starts, spatial_steps, component_axis=1
                )
            if det2im1 is not None:
                det2im1 = det2im1.rebased_for_diagonal_pixel_map(
                    spatial_starts, spatial_steps, component_axis=0
                )
            if det2im2 is not None:
                det2im2 = det2im2.rebased_for_diagonal_pixel_map(
                    spatial_starts, spatial_steps, component_axis=1
                )
        return WCS(
            header,
            key=self.wcs_key,
            cpdis1=cpdis1,
            cpdis2=cpdis2,
            det2im1=det2im1,
            det2im2=det2im2,
            **self._wcs_state_constructor_kwargs(),
        ).to(self.device)

    def _copy_wcs_header(self) -> dict[str, Any]:
        header: dict[str, Any] = {}
        for key, value in self.wcs_params.items():
            if isinstance(value, (str, int, float, bool)):
                header[str(key)] = value
        if self._pixel_shape is not None:
            header["NAXIS"] = self.naxis
            for i, size in enumerate(self._pixel_shape, start=1):
                header[f"NAXIS{i}"] = int(size)
        if self.sip is not None:
            coefficient_sets = (
                ("A", self.sip.a_order, self.sip.a_coeffs),
                ("B", self.sip.b_order, self.sip.b_coeffs),
                ("AP", self.sip.ap_order, self.sip.ap_coeffs),
                ("BP", self.sip.bp_order, self.sip.bp_coeffs),
            )
            for prefix, order, coefficients in coefficient_sets:
                if order > 0 or coefficients:
                    header[f"{prefix}_ORDER"] = int(order)
                for (p, q), coefficient in coefficients.items():
                    header[f"{prefix}_{p}_{q}"] = float(coefficient)
        return header

    def with_pixel_affine_correction(
        self,
        matrix: Any,
        offset: Any,
        *,
        metadata_prefix: str = "TSKYAF",
    ) -> "WCS":
        """Return a WCS corrected by a fitted 2D pixel affine transform.

        ``matrix`` and ``offset`` map old/source zero-based pixel coordinates to
        corrected zero-based pixel coordinates: ``p_new = matrix @ p_old +
        offset``. The returned WCS maps corrected pixels to the same world
        coordinates as the original WCS at the corresponding source pixels.

        The transform acts on the two pixel axes associated with the celestial
        CTYPE pair. Distorted WCS store the affine and apply it in pixel space
        before SIP/TPV/TNX/ZPX distortion.
        """
        if self.naxis < 2:
            raise ValueError("pixel affine correction requires at least two WCS axes")
        affine = _as_tensor(
            matrix, dtype=self._wcs_coord_dtype(self.device), device=self.device
        )
        shift = _as_tensor(
            offset, dtype=self._wcs_coord_dtype(self.device), device=self.device
        )
        if affine.shape != (2, 2):
            raise ValueError("matrix must have shape (2, 2)")
        if shift.shape != (2,):
            raise ValueError("offset must have shape (2,)")
        if torch.equal(
            affine, torch.eye(2, dtype=affine.dtype, device=affine.device)
        ) and not bool(torch.count_nonzero(shift)):
            return self._clone_preserving_wcs_state()
        if self._pixel_affine_matrix is not None:
            assert self._pixel_affine_offset is not None
            corrected = self._clone_preserving_wcs_state()
            corrected._set_pixel_affine(
                affine @ self._pixel_affine_matrix,
                affine @ self._pixel_affine_offset + shift,
            )
            return corrected
        affine_inv = torch.linalg.inv(affine)
        distorted = (
            self.sip is not None
            or self._is_tpv
            or self._is_tnx
            or self._is_zpx
            or self._has_paper4_lut()
        )

        header = self._copy_wcs_header()
        if not distorted:
            for i in range(1, self.naxis + 1):
                unit_factor = float(self._celestial_unit_factors[i - 1].item())
                for j in range(1, self.naxis + 1):
                    header[f"CD{i}_{j}"] = (
                        float(self.cd_full[i - 1, j - 1].detach().cpu().item())
                        / unit_factor
                    )
                header.pop(f"CDELT{i}", None)
                for j in range(1, self.naxis + 1):
                    header.pop(f"PC{i}_{j}", None)
            affine_axes = list(self._pixel_affine_axes())
            old_crpix = self.crpix[affine_axes]
            new_crpix = 1.0 + shift + affine @ (old_crpix - 1.0)
            new_cd_columns = self.cd_full[:, affine_axes] @ affine_inv
            for pair_index, pixel_axis in enumerate(affine_axes):
                header[f"CRPIX{pixel_axis + 1}"] = float(
                    new_crpix[pair_index].detach().cpu().item()
                )
                for world_axis in range(self.naxis):
                    header[f"CD{world_axis + 1}_{pixel_axis + 1}"] = float(
                        new_cd_columns[world_axis, pair_index].detach().cpu().item()
                    ) / float(self._celestial_unit_factors[world_axis].item())

        prefix = str(metadata_prefix).strip().upper()
        if prefix:
            header[f"{prefix}0"] = "pixel_affine"
            for i in range(2):
                header[f"{prefix}B{i + 1}"] = float(shift[i].detach().cpu().item())
                for j in range(2):
                    header[f"{prefix}A{i + 1}{j + 1}"] = float(
                        affine[i, j].detach().cpu().item()
                    )
        corrected = WCS(
            header,
            key=self.wcs_key,
            cpdis1=self.cpdis1,
            cpdis2=self.cpdis2,
            det2im1=self.det2im1,
            det2im2=self.det2im2,
            **self._wcs_state_constructor_kwargs(),
        )
        if prefix:
            for key, value in header.items():
                if str(key).startswith(prefix):
                    corrected.wcs_params[str(key)] = value
        if distorted:
            corrected._set_pixel_affine(affine, shift)
        return corrected

    def with_affine_fit_correction(
        self, fit: Any, *, metadata_prefix: str = "TSKYAF"
    ) -> "WCS":
        """Return a WCS corrected by an ``AffineFitResult`` pixel fit."""
        return self.with_pixel_affine_correction(
            fit.matrix,
            fit.offset,
            metadata_prefix=metadata_prefix,
        )

    def with_affine(
        self,
        matrix_or_fit: Any,
        offset: Any | None = None,
        *,
        metadata_prefix: str = "TSKYAF",
    ) -> "WCS":
        """Return a WCS corrected by an ``AffineFitResult`` or ``(matrix, offset)``."""
        if (
            offset is None
            and hasattr(matrix_or_fit, "matrix")
            and hasattr(matrix_or_fit, "offset")
        ):
            return self.with_affine_fit_correction(
                matrix_or_fit, metadata_prefix=metadata_prefix
            )
        if offset is None:
            raise ValueError(
                "offset must be provided when matrix_or_fit is not an AffineFitResult"
            )
        return self.with_pixel_affine_correction(
            matrix_or_fit, offset, metadata_prefix=metadata_prefix
        )

    def _normalize_wcs_slice(
        self,
        view: "slice | int | tuple[slice | int | EllipsisType, ...]",
        *,
        numpy_order: bool,
    ) -> "tuple[slice | int, ...]":
        if isinstance(view, (slice, int)) and not isinstance(view, bool):
            items: tuple[slice | int | EllipsisType, ...] = (view,)
        else:
            items = tuple(cast("tuple[slice | int | EllipsisType, ...]", view))
        if items.count(Ellipsis) > 1:
            raise ValueError("slice view may contain at most one ellipsis")
        if Ellipsis in items:
            ellipsis_index = items.index(Ellipsis)
            missing = self.naxis - (len(items) - 1)
            items = (
                items[:ellipsis_index]
                + (slice(None),) * missing
                + items[ellipsis_index + 1 :]
            )
        if len(items) > self.naxis:
            raise ValueError(f"slice view has {len(items)} axes for {self.naxis}D WCS")
        items = items + (slice(None),) * (self.naxis - len(items))
        if not all(
            isinstance(item, slice)
            or (isinstance(item, int) and not isinstance(item, bool))
            for item in items
        ):
            raise TypeError("WCS.slice items must be slices, integers, or ellipsis")
        pixel_items = tuple(reversed(items)) if numpy_order else items
        # Ellipsis entries were expanded above, so only slices and ints remain.
        return cast("tuple[slice | int, ...]", tuple(pixel_items))

    @staticmethod
    def _normalize_axis_slice(
        axis_slice: slice, axis_len: int | None
    ) -> tuple[int, int | None, int]:
        step = 1 if axis_slice.step is None else int(axis_slice.step)
        if step == 0:
            raise ValueError("WCS.slice step cannot be zero")
        if axis_len is not None:
            start, stop, step = axis_slice.indices(int(axis_len))
            return start, stop, step
        if step < 0:
            raise ValueError("negative slice steps require known NAXISi shape")
        start = 0 if axis_slice.start is None else int(axis_slice.start)
        stop = None if axis_slice.stop is None else int(axis_slice.stop)
        if start < 0 or (stop is not None and stop < 0):
            raise ValueError("negative slice starts require known NAXISi shape")
        return start, stop, step

    @staticmethod
    def _normalize_axis_index(axis_index: int, axis_len: int | None) -> int:
        idx = int(axis_index)
        if idx < 0:
            if axis_len is None:
                raise ValueError("negative integer indices require known NAXISi shape")
            idx += axis_len
        if axis_len is not None and (idx < 0 or idx >= axis_len):
            raise IndexError(f"WCS.slice integer index {axis_index!r} is out of bounds")
        return idx

    def dropaxis(self, axis: int) -> "WCS":
        """Return a WCS with one pixel/world axis removed.

        The axis is 0-based in FITS pixel-axis order. Coupled linear and celestial
        axes are baked at CRPIX (``fixed_rel=0``) so the retained transform matches
        the parent WCS on that slice.
        """
        idx = int(axis)
        if idx < 0:
            idx += self.naxis
        if idx < 0 or idx >= self.naxis:
            raise ValueError(f"axis {axis!r} outside WCS axes")
        if self.naxis <= 1:
            raise ValueError("cannot drop the only WCS axis")
        keep = [i for i in range(self.naxis) if i != idx]
        # Bake at CRPIX: relative pixel coordinate of the dropped axis is 0.
        return self._sub_wcs(keep, fixed_rel_by_axis={idx: 0.0})

    def sub(self, axes: Sequence[int]) -> "WCS":
        """Return a WCS containing selected pixel/world axes in the requested order.

        Axes are 0-based in FITS pixel-axis order. Dropped axes must be linearly
        uncoupled from retained axes. Spatial WCS instances keep both celestial
        projection axes; retained axes may be reordered in FITS/API order.
        """
        keep: list[int] = []
        for axis in axes:
            idx = int(axis)
            if idx < 0:
                idx += self.naxis
            if idx < 0 or idx >= self.naxis:
                raise ValueError(f"axis {axis!r} outside WCS axes")
            keep.append(idx)
        return self._sub_wcs(keep)

    @property
    def celestial(self) -> "WCS":
        """Return the 2D celestial component of a spatial WCS."""
        if not self._is_spatial or self.naxis < 2:
            raise ValueError("celestial WCS requires spatial axes")
        celestial_axes = list(self._celestial_axes)
        for axis in range(self.naxis):
            if axis in celestial_axes:
                continue
            self._validate_axis_uncoupled_for_drop(axis)
        return self._sub_wcs(celestial_axes)

    def _validate_axis_uncoupled_for_drop(self, axis: int) -> None:
        row = self.cd_full[axis, :].clone()
        col = self.cd_full[:, axis].clone()
        row[axis] = 0.0
        col[axis] = 0.0
        coupled = torch.any(torch.abs(row) > 1e-15) or torch.any(torch.abs(col) > 1e-15)
        if bool(coupled.detach().cpu().item()):
            raise NotImplementedError("cannot drop a linearly coupled WCS axis")

    def _dropaxis_fixed_at_zero(self, axis: int) -> "WCS":
        """Drop an axis fixed by slicing at zero-based pixel coordinate 0."""
        idx = int(axis)
        if idx < 0:
            idx += self.naxis
        if idx < 0 or idx >= self.naxis:
            raise ValueError(f"axis {axis!r} outside WCS axes")
        if self.naxis <= 1:
            raise ValueError("cannot drop the only WCS axis")
        fixed_rel = 1.0 - self.crpix[idx]
        keep = [i for i in range(self.naxis) if i != idx]
        return self._sub_wcs(keep, fixed_rel_by_axis={idx: fixed_rel})

    def _sub_wcs(
        self,
        keep_axes: list[int],
        *,
        fixed_rel_by_axis: dict[int, Tensor | float] | None = None,
    ) -> "WCS":
        if len(keep_axes) == 0:
            raise ValueError("at least one WCS axis must be kept")
        if len(set(keep_axes)) != len(keep_axes):
            raise ValueError("kept axes must be unique")
        fixed_rel_by_axis = {} if fixed_rel_by_axis is None else fixed_rel_by_axis
        if self._is_spatial:
            celestial = list(self._celestial_axes)
            dropped_celestial = [a for a in celestial if a not in keep_axes]
            if dropped_celestial:
                if any(a not in fixed_rel_by_axis for a in dropped_celestial):
                    raise NotImplementedError(
                        "spatial WCS subsetting must keep both celestial axes"
                    )
        dropped_axes = [axis for axis in range(self.naxis) if axis not in keep_axes]
        for axis in dropped_axes:
            if axis not in fixed_rel_by_axis:
                self._validate_axis_uncoupled_for_drop(axis)

        header: dict[str, Any] = {"NAXIS": len(keep_axes), "WCSAXES": len(keep_axes)}
        global_keys = (
            "LONPOLE",
            "LATPOLE",
            "RADESYS",
            "RADECSYS",
            "EQUINOX",
            "EPOCH",
            *_SPECTRAL_HEADER_KEYS,
        )
        for key in global_keys:
            if key in self.wcs_params:
                header[key] = self.wcs_params[key]

        cd_sub = self.cd_full[keep_axes, :][:, keep_axes]
        dropped_celestial = [a for a in self._celestial_axes if a not in keep_axes]
        world_ref: Tensor | None = None
        if self._is_spatial and dropped_celestial:
            # Bake celestial drops at the fixed pixel via a real forward sample so
            # CRVAL matches the parent slice; strip projection codes so the child
            # is non-spatial (remaining axes are no longer a celestial pair).
            ref = (self.crpix - 1.0).clone()
            for fixed_axis, fixed_rel in fixed_rel_by_axis.items():
                ref[fixed_axis] = (
                    _as_tensor(fixed_rel, dtype=self.crpix.dtype, device=self.device)
                    + self.crpix[fixed_axis]
                    - 1.0
                )
            world_ref_raw = self.pixel_to_world(ref.unsqueeze(0), origin=0)
            if isinstance(world_ref_raw, tuple):
                world_ref_raw = torch.stack(world_ref_raw, dim=-1)
            world_ref = world_ref_raw.reshape(-1, self.naxis)[0]
            # Local d(world)/d(pixel) on the kept axes at the bake-in point.
            eps = 1.0e-3
            jac_cols = []
            for keep_axis in keep_axes:
                pert = ref.clone()
                pert[keep_axis] = pert[keep_axis] + eps
                world_pert = self.pixel_to_world(pert.unsqueeze(0), origin=0)
                if isinstance(world_pert, tuple):
                    world_pert = torch.stack(world_pert, dim=-1)
                world_pert = world_pert.reshape(-1, self.naxis)[0]
                jac_cols.append((world_pert - world_ref) / eps)
            jac = torch.stack(jac_cols, dim=-1)
            cd_sub = jac[keep_axes, :]

        # The polynomial of TPV acts on pixels, before CDELT, unless the header has a CD matrix.
        pixel_first = (
            self._is_tpv and self._tpv_uses_pixel_intermediate and not dropped_celestial
        )
        for new_axis, old_axis in enumerate(keep_axes, start=1):
            old_num = old_axis + 1
            ctype = str(self.wcs_params.get(f"CTYPE{old_num}", ""))
            if (
                self._is_spatial
                and dropped_celestial
                and old_axis in self._celestial_axes
            ):
                ctype = _ctype_without_projection(ctype)
            header[f"CTYPE{new_axis}"] = ctype
            header[f"CRPIX{new_axis}"] = float(
                self.crpix[old_axis].detach().cpu().item()
            )
            if world_ref is not None:
                crval = world_ref[old_axis]
            else:
                crval = self.crval[old_axis]
                for fixed_axis, fixed_rel in fixed_rel_by_axis.items():
                    crval = crval + self.cd_full[old_axis, fixed_axis] * fixed_rel
            unit_factor = float(self._celestial_unit_factors[old_axis].item())
            header[f"CRVAL{new_axis}"] = (
                float(crval.detach().cpu().item()) / unit_factor
            )
            if f"CUNIT{old_num}" in self.wcs_params:
                header[f"CUNIT{new_axis}"] = self.wcs_params[f"CUNIT{old_num}"]
            if self._pixel_shape is not None:
                header[f"NAXIS{new_axis}"] = int(self._pixel_shape[old_axis])
            if pixel_first:
                header[f"CDELT{new_axis}"] = (
                    float(self.cdelt[old_axis].item()) / unit_factor
                )
            for out_axis, old_out in enumerate(keep_axes, start=1):
                if pixel_first:
                    header[f"PC{new_axis}_{out_axis}"] = float(
                        self.pc_full[old_axis, old_out].detach().cpu().item()
                    )
                    continue
                header[f"CD{new_axis}_{out_axis}"] = (
                    float(cd_sub[new_axis - 1, out_axis - 1].detach().cpu().item())
                    / unit_factor
                )

        if self._is_spatial and not dropped_celestial:
            old_to_new = {
                old_axis + 1: new_axis
                for new_axis, old_axis in enumerate(keep_axes, start=1)
            }
            for key, value in self.wcs_params.items():
                key_s = str(key)
                if not key_s.startswith("PV") or "_" not in key_s:
                    continue
                axis_text, suffix = key_s[2:].split("_", 1)
                if axis_text.isdigit() and int(axis_text) in old_to_new:
                    header[f"PV{old_to_new[int(axis_text)]}_{suffix}"] = value

        tabular_axes = {
            keep_axes.index(axis) + 1: tabular
            for axis, tabular in self.tabular_axes.items()
            if axis in keep_axes
        }
        has_pixel_distortion = self.sip is not None or self._has_paper4_lut()
        identity_axes = keep_axes == list(range(self.naxis))
        if has_pixel_distortion and not identity_axes:
            raise NotImplementedError(
                "SIP/CPDIS/DET2IM WCS axis reordering is not supported"
            )
        if identity_axes and self.sip is not None:
            for key, value in self._copy_wcs_header().items():
                if str(key).startswith(("A_", "B_", "AP_", "BP_")):
                    header[str(key)] = value
        kept = WCS(
            header,
            key=self.wcs_key,
            tabular_axes=tabular_axes,
            cpdis1=self.cpdis1 if identity_axes else None,
            cpdis2=self.cpdis2 if identity_axes else None,
            det2im1=self.det2im1 if identity_axes else None,
            det2im2=self.det2im2 if identity_axes else None,
        )
        matrix, offset = self._pixel_affine_matrix, self._pixel_affine_offset
        if matrix is not None and offset is not None and not dropped_celestial:
            first, second = (keep_axes.index(a) for a in self._pixel_affine_axes())
            if first > second:
                matrix, offset = matrix.flip(0, 1), offset.flip(0)
            kept._set_pixel_affine(matrix, offset)
        return kept

    def _require_wcs_device(self, value: Tensor, name: str) -> Tensor:
        """Differentiable forms need the WCS on the coordinates' device.

        The plain forms follow accelerator inputs; the differentiable forms keep
        WCS parameters in the graph (WCS fitting), so a device mismatch is
        reported here instead of moving parameters or failing inside torch.
        """
        if (
            isinstance(self.device, torch.device)
            and value.device.type != self.device.type
        ):
            raise ValueError(
                f"{name} are on {value.device} but this WCS is on {self.device}; "
                f"call wcs.to({str(value.device)!r}) first (the non-differentiable "
                "pixel_to_world/world_to_pixel follow the input device)"
            )
        return value

    def _coerce_stacked_coord(self, value: Any, name: str) -> Tensor:
        tensor = self._as_wcs_coord(value)
        self._require_wcs_device(tensor, name)
        ndim = self.pixel_n_dim if name == "pixels" else self.world_n_dim
        if tensor.shape[-1:] != (ndim,):
            raise ValueError(f"{name} must have trailing dimension {ndim}")
        return tensor

    def _pad_image_pixels(self, pixels: Tensor, origin: float) -> Tensor:
        """Append coordinates of implicit length-one FITS image axes."""
        if self.naxis == 1 or pixels.shape[-1:] == (self.naxis,):
            return pixels
        if pixels.shape[-1:] != (self.pixel_n_dim,):
            raise self._wrong_axes("pixels", pixels, self.pixel_n_dim)
        fixed = pixels.new_full(
            (*pixels.shape[:-1], self.naxis - self.pixel_n_dim), origin
        )
        return torch.cat((pixels, fixed), dim=-1)

    def _wrong_axes(self, name: str, given: Tensor, axes: int) -> ValueError:
        got = given.shape[-1] if given.ndim else 1
        hint = " (WCS.celestial has the two sky axes alone)" if got == 2 < axes else ""
        return ValueError(
            f"{name} must have trailing dimension {axes}, not {got}{hint}"
        )

    def pixel_to_world(self, *args, **kwargs) -> Union[Tensor, Tuple[Tensor, ...]]:
        """
        Convert pixel coordinates to world coordinates.
        Args:
            origin: FITS origin (default 0). Set to 1 for FITS 1-based indexing.
        """
        origin = float(kwargs.get("origin", 0))
        if len(args) == 2 and self.naxis == 2 and self._is_spatial:
            x_t = self._as_wcs_coord(args[0])
            y_t = self._as_wcs_coord(args[1])
            x_t, y_t = torch.broadcast_tensors(x_t, y_t)
            ra, dec = self._pixel_to_world_2d_fast(x_t, y_t, origin)
            world = self._world_from_celestial_pair(ra, dec)
            return world[..., 0], world[..., 1]

        if len(args) == 1:
            pixels = self._as_wcs_coord(args[0])
            if (
                self.naxis == 2
                and isinstance(self.device, torch.device)
                and pixels.device.type != self.device.type
                and pixels.shape[-1:] == (2,)
            ):
                # Follow the coordinates' device like the two-argument form does.
                lon, lat = self.pixel_to_world(
                    pixels[..., 0], pixels[..., 1], origin=origin
                )
                return torch.stack([lon, lat], dim=-1)
        else:
            coordinates = torch.broadcast_tensors(
                *(self._as_wcs_coord(a) for a in args)
            )
            pixels = torch.stack(
                coordinates,
                dim=-1,
            )

        pixels = self._pad_image_pixels(pixels, origin)
        original_shape = pixels.shape
        pixels_flat = self._contiguous_if_needed(pixels).reshape(-1, self.naxis)

        stack_compiled = self._compiled_stack_pixel_to_world
        if (
            stack_compiled is not None
            and self.naxis == 2
            and self._is_spatial
            and origin in stack_compiled
        ):
            # Fused ``pixels -> rel -> world`` + Torch-only pole rotation (see ``compile``).
            world_flat = stack_compiled[origin](pixels_flat)
        else:
            # If origin=0, rel = pix + 1 - crpix; if origin=1, rel = pix - crpix
            rel_flat = pixels_flat + (1 - origin) - self.crpix
            transform_fn = self._compiled_transform_fn or self._transform_optimized
            world_flat = transform_fn(rel_flat)

        world = world_flat.view(original_shape)

        # If input was separate args, return separate results if requested or standard
        if len(args) > 1:
            return tuple(world[..., i] for i in range(self.naxis))
        return world

    def _transform_optimized(self, rel: Tensor) -> Tensor:
        """
        The hot path for coordinate transformation.
        Input: (N, NAXIS) relative pixels (pix - crpix [internal])
        Output: (N, NAXIS) world
        """
        # Pixel-space distortions operate on FITS pixel axes 1/2. Celestial
        # projection rows are gathered independently below.
        if self._pixel_affine_matrix is not None and self.naxis >= 2:
            axis0, axis1 = self._pixel_affine_axes()
            p0 = rel[:, axis0] + self.crpix[axis0] - 1.0
            p1 = rel[:, axis1] + self.crpix[axis1] - 1.0
            src_x, src_y = self._corrected_pixels_to_source(p0, p1, origin=0.0)
            rel = rel.clone()
            rel[:, axis0] = src_x - (self.crpix[axis0] - 1.0)
            rel[:, axis1] = src_y - (self.crpix[axis1] - 1.0)

        rel_x = rel[:, 0]
        rel_y = rel[:, 1] if self.naxis >= 2 else torch.zeros_like(rel_x)

        if (self.det2im1 is not None or self.det2im2 is not None) and self.naxis >= 2:
            x1 = rel_x + self.crpix[0]
            y1 = rel_y + self.crpix[1]
            x1, y1 = self._apply_det2im_forward(x1, y1)
            rel_x = x1 - self.crpix[0]
            rel_y = y1 - self.crpix[1]

        # Check if first 2 axes are spatial (have projection code)
        is_spatial = self._is_spatial

        if not is_spatial:
            linear_world = self.crval + torch.matmul(rel, self.cd_full.T)
            if (
                self.coupled_tabular is not None
                and self.coupled_tabular_axes == tuple(range(self.naxis))
                and self.coupled_tabular_pixel_axes == tuple(range(self.naxis))
            ):
                return self.coupled_tabular.pixel_to_world(linear_world)
            coupled_world = self._apply_coupled_tabular_pixel_to_world(linear_world)
            results = []
            for axis in range(self.naxis):
                if axis in coupled_world:
                    results.append(coupled_world[axis])
                else:
                    results.append(
                        self._apply_tabular_pixel_to_world(linear_world[:, axis], axis)
                    )
        else:
            rel_x, rel_y = self._distort(rel_x, rel_y)
            if self.sip is not None or self._has_paper4_lut():
                rel = rel.clone()
                rel[:, 0] = rel_x
                rel[:, 1] = rel_y

            intermediate = torch.matmul(rel, self.cd_full.T)
            xi = intermediate[:, self._celestial_lon_axis]
            eta = intermediate[:, self._celestial_lat_axis]
            if self._is_tpv:
                if self._tpv_uses_pixel_intermediate:
                    pc_intermediate = torch.matmul(rel, self.pc_full.T)
                    xi, eta = self._require_tpv().distort(
                        pc_intermediate[:, self._celestial_lon_axis],
                        pc_intermediate[:, self._celestial_lat_axis],
                    )
                    xi = xi * self.cdelt[self._celestial_lon_axis]
                    eta = eta * self.cdelt[self._celestial_lat_axis]
                else:
                    xi, eta = self._require_tpv().distort(xi, eta)
            if self._is_gls:
                lon, lat = self._gls_forward(xi, eta)
            elif (
                (self._is_tan or self._is_tpv)
                and not self._is_tnx
                and self._celestial_postrot is None
                and self.alpha0 == self.alpha_p
                and self.delta0 == self.delta_p
            ):
                lon, lat = self._project_tan(xi, eta)
            else:
                phi, theta = self._project_native_coords(xi, eta)
                lon, lat = self._spherical_rotation_optimized(
                    phi, theta, self._native_type
                )

            linear_world = self.crval + intermediate
            coupled_world = self._apply_coupled_tabular_pixel_to_world(linear_world)
            results = []
            for axis in range(self.naxis):
                if axis == self._celestial_lon_axis:
                    results.append(lon)
                elif axis == self._celestial_lat_axis:
                    results.append(lat)
                elif axis in coupled_world:
                    results.append(coupled_world[axis])
                else:
                    results.append(
                        self._apply_tabular_pixel_to_world(linear_world[:, axis], axis)
                    )

        return torch.stack(results, dim=-1)

    def _stacked_pixels_to_world_flat(
        self, pixels_flat: Tensor, origin: float
    ) -> Tensor:
        """Single-graph ``pixels (internal) -> rel -> world`` for ``torch.compile`` (2D spatial)."""
        rel = pixels_flat + (1.0 - origin) - self.crpix
        if (
            self.naxis == 2
            and self._is_tan
            and self._celestial_postrot is None
            and not self._is_tpv
            and not self._is_tnx
            and not self._is_zpx
            and self.sip is None
            and not self._has_paper4_lut()
        ):
            xi, eta = self._apply_cd_2d(rel[:, 0], rel[:, 1])
            ra, dec = self._project_tan(xi, eta)
            return self._world_from_celestial_pair(ra, dec)
        return self._transform_optimized(rel)

    def _intermediate_to_relative_pixel(self, intermediate: Tensor) -> Tensor:
        if self.pixel_n_dim == self.naxis or not self._coupled_tabular_groups:
            return intermediate @ self.cd_inv_full.T

        # A singleton coordinate-array dimension supplies no inverse equation.
        # Pixel axes beyond NAXIS are fixed at FITS pixel 1, even when their
        # offsets contribute to an active coordinate through PC or CD.
        collapsed = {
            row
            for _, world_axes, index_axes in self._coupled_tabular_groups
            for row in world_axes
            if row not in index_axes
        }
        rows = [axis for axis in range(self.naxis) if axis not in collapsed]
        n = self.pixel_n_dim
        fixed = 1.0 - self.crpix[n:]
        matrix = self.cd_full[rows, :n]
        rhs = intermediate[:, rows] - fixed @ self.cd_full[rows, n:].T
        if len(rows) < n:
            solved = torch.full_like(intermediate[:, :n], torch.nan)
        elif len(rows) == n:
            solution, info = torch.linalg.solve_ex(matrix, rhs.T)
            solved = torch.where(info == 0, solution.T, torch.nan)
        else:
            # Scale the world rows before solving an overdetermined system.
            # Otherwise mixing e.g. spectral and angular units can lose rank.
            scale = matrix.abs().amax(dim=-1)
            scale = torch.where(scale > 0, scale, 1.0)
            matrix = matrix / scale[:, None]
            inverse = torch.linalg.pinv(matrix)
            solved = (rhs / scale) @ inverse.T
            eps = torch.finfo(matrix.dtype).eps
            identity = torch.eye(n, dtype=matrix.dtype, device=matrix.device)
            full_rank = ((inverse @ matrix - identity).abs() <= 64 * eps).all()
            predicted = solved @ matrix.T
            roundoff = (64 * eps) * (
                self.crval[rows].abs() / scale + predicted.abs() + 1.0
            )
            on_manifold = ((predicted - rhs / scale).abs() <= roundoff).all(dim=-1)
            solved = torch.where((full_rank & on_manifold)[:, None], solved, torch.nan)
        return torch.cat((solved, fixed.expand(intermediate.shape[0], -1)), dim=-1)

    def world_to_pixel(self, *args, **kwargs) -> Union[Tensor, Tuple[Tensor, ...]]:
        """
        World -> Pixel.
        """
        iterative = kwargs.get("iterative", True)
        origin = float(kwargs.get("origin", 0))

        if len(args) == 2 and self.naxis == 2 and self._is_spatial:
            world_args = [self._as_wcs_coord(args[0]), self._as_wcs_coord(args[1])]
            ra_t = world_args[self._celestial_lon_axis]
            dec_t = world_args[self._celestial_lat_axis]
            ra_t, dec_t = torch.broadcast_tensors(ra_t, dec_t)
            return self._world_to_pixel_2d_fast(
                ra_t, dec_t, iterative=iterative, origin=origin
            )

        if len(args) == 1:
            world = self._as_wcs_coord(args[0])

            # Fast path for 2D spatial with (..., 2) tensor input
            if self.naxis == 2 and self._is_spatial:
                stack_inv = self._compiled_stack_world_to_pixel
                if stack_inv is not None and origin in stack_inv:
                    world_c = self._contiguous_if_needed(world)
                    wf = world_c.reshape(-1, 2)
                    pix_flat = stack_inv[origin](wf)
                    return pix_flat.view(world.shape)
                px, py = self._world_to_pixel_2d_fast(
                    world[..., self._celestial_lon_axis],
                    world[..., self._celestial_lat_axis],
                    iterative=iterative,
                    origin=origin,
                )
                return torch.stack([px, py], dim=-1)
        else:
            coordinates = torch.broadcast_tensors(
                *(self._as_wcs_coord(a) for a in args)
            )
            world = torch.stack(
                coordinates,
                dim=-1,
            )

        original_shape = world.shape
        if self.naxis > 1 and original_shape[-1:] != (self.naxis,):
            raise self._wrong_axes("world", world, self.naxis)
        world_flat = world.reshape(-1, self.naxis)

        # 1. Check if first 2 axes are spatial
        is_spatial = self._is_spatial

        if not is_spatial:
            # Entirely linear transformation
            # pix_rel = cd_inv @ (world - crval)
            linear_world = world_flat.clone()
            coupled_pixel = self._apply_coupled_tabular_world_to_pixel(world_flat)
            for i in range(self.naxis):
                linear_world[:, i] = self._coupled_or_tabular_linear_world(
                    coupled_pixel, world_flat, i
                )
            rel_flat = self._intermediate_to_relative_pixel(linear_world - self.crval)
            pix_internal_flat = rel_flat + self.crpix
        else:
            lon = world_flat[:, self._celestial_lon_axis]
            lat = world_flat[:, self._celestial_lat_axis]
            xi, eta = self._world_to_pixel_2d_core(
                lon,
                lat,
                1.0,
                intermediate_only=True,
            )
            linear_world = world_flat.clone()
            coupled_pixel = self._apply_coupled_tabular_world_to_pixel(world_flat)
            for axis in range(self.naxis):
                if axis not in self._celestial_axes:
                    linear_world[:, axis] = self._coupled_or_tabular_linear_world(
                        coupled_pixel, world_flat, axis
                    )
            intermediate = linear_world - self.crval
            intermediate[:, self._celestial_lon_axis] = xi
            intermediate[:, self._celestial_lat_axis] = eta
            rel_flat = self._intermediate_to_relative_pixel(intermediate)
            if (
                self.sip is not None
                or self.cpdis1 is not None
                or self.cpdis2 is not None
            ):
                rel0, rel1 = self._undistort(rel_flat[:, 0], rel_flat[:, 1])
                rel_flat = rel_flat.clone()
                rel_flat[:, 0] = rel0
                rel_flat[:, 1] = rel1
            pix_internal_flat = rel_flat + self.crpix
            if self.det2im1 is not None or self.det2im2 is not None:
                p0, p1 = self._apply_det2im_inverse(
                    pix_internal_flat[:, 0], pix_internal_flat[:, 1]
                )
                pix_internal_flat = pix_internal_flat.clone()
                pix_internal_flat[:, 0] = p0
                pix_internal_flat[:, 1] = p1

        # 3. Handle extra axes (NAXIS > 2) for non-spatial WCS
        if not is_spatial and self.naxis >= 3:
            # Already handled by cd_inv_full above
            pass
        elif is_spatial and self.naxis >= 3:
            pass

        # Adjust for origin: pix = pix_internal + (origin - 1)
        pix_flat = pix_internal_flat + (origin - 1)
        if self._pixel_affine_matrix is not None and is_spatial and self.naxis >= 2:
            axis0, axis1 = self._pixel_affine_axes()
            cx, cy = self._source_pixels_to_corrected(
                pix_flat[:, axis0], pix_flat[:, axis1], origin
            )
            pix_flat = pix_flat.clone()
            pix_flat[:, axis0] = cx
            pix_flat[:, axis1] = cy

        if self.pixel_n_dim == self.naxis:
            pix = pix_flat.view(original_shape)
        else:
            pix = pix_flat[:, : self.pixel_n_dim].reshape(
                *original_shape[:-1], self.pixel_n_dim
            )
        if len(args) > 1:
            return tuple(pix[..., i] for i in range(self.pixel_n_dim))
        return pix


def _sky_wcs(source: Any) -> WCS:
    """The sky axes of ``source``, a :class:`WCS` or a header, with the world ``(lon, lat)``.

    Code that reads ``lon, lat = wcs.pixel_to_world(x, y)`` needs this for headers that list
    latitude first, and for those with more axes, such as the frequency and the Stokes
    parameter of a radio image. Other WCS-like objects are returned as they are.
    """
    if hasattr(source, "keys"):
        source = WCS(source)
    if not isinstance(source, WCS):
        return cast(WCS, source)
    return (source.celestial if source.naxis > 2 else source)._longitude_first()
