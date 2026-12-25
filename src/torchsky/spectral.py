"""Spectral and data cube support for torchsky.

Implements 1D spectra with inverse variance/mask arrays and 3D data cubes
for IFU instruments and radio astronomy.

Note:
This is a core torchsky module. FITS file I/O is owned by ``torchfits``;
spectra and cubes here operate on in-memory tensors and header mappings.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Dict, Literal, Optional, Tuple, Union

import torch

from ._dtype import work_dtype as _work_dtype
from .device import _as_tensor, _to
from .spectral_measure import (
    GaussianBeam,
    SpectralMoments,
    _ScaledCovariance,
    jy_per_beam_to_kelvin,
    spectral_moments,
)
from .spectral_response import (
    SpectralResponsePlan,
    _BinKind,
    _CovarianceAction,
    _CoveragePolicy,
    plan_spectral_interpolation,
    plan_spectral_rebin,
)
from .wcs import WCS
from .wcs.spectral import (
    _SPECTRAL_HEADER_KEYS,
    _default_spectral_unit,
    _translate_aips_spectral_ctype,
    air_wavelength_to_vacuum,
    canonical_spectral_type,
    convert_spectral,
    frequency_to_spectral,
    rest_frequency_from_header,
    spectral_unit_scale,
)
from .wcs.spectral import (
    spectral_to_frequency as _wcs_spectral_to_frequency,
)

_SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
_PLANCK_JOULE_SECOND = 6.626_070_15e-34
_ELECTRON_VOLT_JOULE = 1.602_176_634e-19


@dataclass(frozen=True)
class SpectralRebinResult:
    """Flux-density samples and validity metadata on a spectral edge grid."""

    flux: torch.Tensor
    spectral_edges: torch.Tensor
    ivar: Optional[torch.Tensor] = None
    mask: Optional[torch.Tensor] = None


def _validate_monotone_edges(edges: torch.Tensor, name: str) -> None:
    """Require a 1-D, finite, strictly increasing edge vector."""
    if edges.ndim != 1 or edges.numel() < 2:
        raise ValueError(f"{name} must be 1D with at least two elements")
    if not edges.is_floating_point() or not bool(torch.isfinite(edges).all()):
        raise ValueError(f"{name} must contain finite floating-point coordinates")
    if not bool(torch.all(edges[1:] > edges[:-1])):
        raise ValueError(f"{name} must be strictly increasing")


def _validate_spectral_edges(
    edges: torch.Tensor, expected_bins: int, name: str
) -> None:
    if edges.numel() != expected_bins + 1:
        raise ValueError(f"{name} must be 1D with {expected_bins + 1} elements")
    _validate_monotone_edges(edges, name)


def _rebin_density(
    flux: torch.Tensor,
    input_edges: torch.Tensor,
    query_edges: torch.Tensor,
    output_edges: torch.Tensor,
    *,
    ivar: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> SpectralRebinResult:
    """Rebin a density onto ``output_edges``, found at ``query_edges`` in the input."""
    leading = torch.broadcast_shapes(flux.shape[:-1], query_edges.shape[:-1])
    shape = (*leading, flux.shape[-1])
    for name, value in (("ivar", ivar), ("mask", mask)):
        if value is None:
            continue
        if value.shape[-1:] != flux.shape[-1:]:
            raise ValueError(f"{name} must have the same spectral length as flux")
        try:
            value.expand(shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} is not broadcastable to flux") from exc
    plan = plan_spectral_rebin(
        input_edges, output_edges, output_edges_in_input=query_edges, max_entries=None
    )
    product = plan.project(
        flux.expand(shape), ivar=ivar, mask=None if mask is None else mask.bool()
    )
    return SpectralRebinResult(product.values, output_edges, product.ivar, product.mask)


def flux_conserving_rebin(
    flux: torch.Tensor,
    input_edges: torch.Tensor,
    output_edges: torch.Tensor,
    *,
    ivar: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> SpectralRebinResult:
    """Rebin piecewise-constant flux density while preserving integrated flux.

    Spectral samples occupy bins described by ``input_edges``. Leading flux
    dimensions are batches; all tensors remain on the input device. Output bins
    that extend beyond the input range or overlap invalid input samples are
    marked false without renormalising away missing flux.

    Args:
        flux: Flux density with spectral bins on the trailing axis.
        input_edges: Monotonic edges of the input bins.
        output_edges: Monotonic edges of the requested output bins.
        ivar: Optional inverse variance matching ``flux``.
        mask: Optional valid-sample mask matching ``flux``.

    Returns:
        Rebinned flux, optional inverse variance, and output validity mask.

    Examples:
        >>> import torch
        >>> from torchsky.spectral import flux_conserving_rebin
        >>> result = flux_conserving_rebin(torch.tensor([1.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]))
        >>> result.flux.tolist()
        [1.0]
    """
    if flux.ndim < 1 or not flux.is_floating_point():
        raise ValueError("flux must be a floating-point tensor with a spectral axis")
    input_edges = torch.as_tensor(input_edges, device=flux.device)
    output_edges = torch.as_tensor(output_edges, device=flux.device)
    _validate_spectral_edges(input_edges, flux.shape[-1], "input_edges")
    _validate_monotone_edges(output_edges, "output_edges")
    if input_edges.dtype != output_edges.dtype:
        output_edges = output_edges.to(dtype=input_edges.dtype)

    return _rebin_density(
        flux, input_edges, output_edges, output_edges, ivar=ivar, mask=mask
    )


def relativistic_doppler_shift(
    flux: torch.Tensor,
    input_edges: torch.Tensor,
    radial_velocity: Union[float, torch.Tensor],
    *,
    output_edges: Optional[torch.Tensor] = None,
    ivar: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> SpectralRebinResult:
    """Apply a signed relativistic radial-velocity shift to flux density.

    Positive velocity is receding. The Doppler factor is
    ``sqrt((1 + v/c) / (1 - v/c))``. When ``output_edges`` is omitted, each
    batch receives its shifted edge grid. Supplying a common output grid rebins
    the shifted spectra onto that grid without losing integrated flux.
    """
    if flux.ndim < 1 or not flux.is_floating_point():
        raise ValueError("flux must be a floating-point tensor with a spectral axis")
    input_edges = torch.as_tensor(input_edges, device=flux.device)
    _validate_spectral_edges(input_edges, flux.shape[-1], "input_edges")
    velocity = _as_tensor(radial_velocity, device=flux.device, dtype=input_edges.dtype)
    if not bool(torch.isfinite(velocity).all()) or bool(
        torch.any(velocity.abs() >= _SPEED_OF_LIGHT_M_PER_S)
    ):
        raise ValueError("radial_velocity must be finite with absolute value below c")
    factor = torch.sqrt(
        (1.0 + velocity / _SPEED_OF_LIGHT_M_PER_S)
        / (1.0 - velocity / _SPEED_OF_LIGHT_M_PER_S)
    )

    if output_edges is None:
        leading_shape = torch.broadcast_shapes(flux.shape[:-1], factor.shape)
        factor = factor.expand(leading_shape)
        shifted_flux = flux.expand(
            leading_shape + (flux.shape[-1],)
        ) / factor.unsqueeze(-1)
        shifted_edges = input_edges.expand(
            leading_shape + input_edges.shape
        ) * factor.unsqueeze(-1)
        shifted_mask = torch.isfinite(shifted_flux)
        if mask is not None:
            shifted_mask = shifted_mask & mask.expand_as(shifted_flux).to(
                dtype=torch.bool
            )
        shifted_ivar = None
        if ivar is not None:
            shifted_ivar = ivar.expand_as(shifted_flux) * factor.unsqueeze(-1).square()
            shifted_mask = (
                shifted_mask & torch.isfinite(shifted_ivar) & (shifted_ivar > 0)
            )
            shifted_ivar = torch.where(
                shifted_mask, shifted_ivar, torch.zeros_like(shifted_ivar)
            )
        shifted_flux = torch.where(
            shifted_mask, shifted_flux, torch.zeros_like(shifted_flux)
        )
        return SpectralRebinResult(
            shifted_flux, shifted_edges, shifted_ivar, shifted_mask
        )

    output_edges = torch.as_tensor(output_edges, device=flux.device)
    _validate_monotone_edges(output_edges, "output_edges")
    output_edges = output_edges.to(dtype=input_edges.dtype)
    query_edges = output_edges / factor.unsqueeze(-1)
    return _rebin_density(
        flux, input_edges, query_edges, output_edges, ivar=ivar, mask=mask
    )


_SPECTRAL_AXIS_KEYS = ("CTYPE", "CUNIT", "CRVAL", "CRPIX", "CDELT", "CNAME")
_SPECTRAL_AXIS_METADATA = {
    "RESTWAV": "rest_wavelength",
    "SPECSYS": "spectral_frame",
    "SSYSOBS": "observer_frame",
    "SSYSSRC": "source_frame",
    "VELOSYS": "observer_velocity",
    "ZSOURCE": "redshift",
}


def _spectral_axis_metadata(header: Dict[str, Any]) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {"rest_frequency": rest_frequency_from_header(header)}
    for card, field in _SPECTRAL_AXIS_METADATA.items():
        if card in header:
            value = header[card]
            metadata[field] = (
                str(value).strip().upper() if card.startswith("S") else float(value)
            )
    return metadata


def _spectral_world_from_header(
    header: Dict[str, Any], *, fits_axis: int, naxis: int, length: int, tables: Any
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Evaluate a separable FITS WCS at the spectral pixel centers and edges."""
    i = fits_axis
    has_cd = any(card.startswith("CD") and "_" in card for card in header)
    matrix_prefix = "CD" if has_cd else "PC"
    pixel_naxis = int(header.get("NAXIS", naxis))
    fixed_index_offset = 0.0
    for j in range(1, naxis + 1):
        card = f"{matrix_prefix}{i}_{j}"
        coupling = float(header.get(card, 0.0))
        if j == i or coupling == 0.0:
            continue
        if j <= pixel_naxis:
            raise ValueError(
                f"spectral axis {i} is coupled to axis {j} by {card}; "
                "it has no single 1-D coordinate"
            )
        fixed_index_offset += coupling * (1.0 - float(header.get(f"CRPIX{j}", 0.0)))

    sub: Dict[str, Any] = {"NAXIS": 1, "NAXIS1": length}
    for prefix in _SPECTRAL_AXIS_KEYS:
        if f"{prefix}{i}" in header:
            sub[f"{prefix}1"] = header[f"{prefix}{i}"]
    if has_cd:
        sub["CD1_1"] = header.get(f"CD{i}_{i}", 1.0)
    elif f"PC{i}_{i}" in header:
        sub["PC1_1"] = header[f"PC{i}_{i}"]
    if fixed_index_offset:
        diagonal = float(header.get(f"{matrix_prefix}{i}_{i}", 1.0))
        if diagonal == 0:
            raise ValueError(f"spectral axis {i} does not vary over its image pixels")
        sub["CRPIX1"] = float(sub.get("CRPIX1", 0.0)) - fixed_index_offset / diagonal
    for card, value in header.items():
        for prefix in (f"PV{i}_", f"PS{i}_"):
            if card.startswith(prefix) and card[len(prefix) :].isdigit():
                sub[f"{prefix[:2]}1_{card[len(prefix) :]}"] = value
    for card in _SPECTRAL_HEADER_KEYS:
        if card in header:
            sub[card] = header[card]

    ctype = str(sub.get("CTYPE1", ""))
    try:
        tabular_axes = None
        if ctype.endswith("-TAB"):
            from .wcs.tabular import TabularAxis, _load_tabular_wcs_from_fits

            independent, coupled = _load_tabular_wcs_from_fits(
                {**header, "NAXIS": naxis}, tables, key=""
            )
            axis = independent.get(i)
            if axis is None and coupled is not None:
                table_lookup, world_axes, index_axes = coupled
                if i not in world_axes or i not in index_axes:
                    raise ValueError(
                        "the selected tabular world axis has no 1-D pixel coordinate"
                    )
                index_dim = index_axes.index(i)
                component = table_lookup.world[..., world_axes.index(i)].movedim(
                    index_dim, 0
                )
                grid = component.reshape(component.shape[0], -1)
                if not torch.equal(grid, grid[:, :1].expand_as(grid)):
                    raise ValueError(
                        "spectral -TAB lookup is coupled to another pixel axis"
                    )
                axis = TabularAxis(table_lookup.pixel_axes[index_dim], grid[:, 0])
            if axis is None:
                raise ValueError("tabular spectral axis mismatch")
            tabular_axes = {1: axis}
        lookup = WCS(sub, tabular_axes=tabular_axes)
        pixels = torch.arange(2 * length + 1, dtype=torch.float64) / 2 - 0.5
        world = lookup.pixel_to_world(pixels)
        assert isinstance(world, torch.Tensor)
        world = world.reshape(-1)
    except (ValueError, KeyError) as error:
        raise ValueError(
            f"cannot evaluate spectral axis CTYPE{i}={ctype!r}: {error}"
        ) from error
    values, edges = world[1::2].contiguous(), world[::2].contiguous()
    if not bool(torch.isfinite(values).all()):
        raise ValueError(
            f"spectral axis CTYPE{i}={ctype!r} has non-finite world coordinates"
        )
    return values, edges, lookup.wcs_params


def spectral_axis_from_header(
    header: Dict[str, Any],
    *,
    data_shape: Optional[Tuple[int, ...]] = None,
    tables: Optional[Any] = None,
    key: str = "",
    fits_axis: int | None = None,
) -> Tuple["SpectralAxis", int]:
    """Evaluate a one-dimensional FITS spectral axis and return its tensor index.

    Select an alternate WCS with ``key`` and disambiguate with a one-based
    ``fits_axis``. Centers and boundaries are sampled at integer and half-integer
    zero-based pixels. Spatially varying coordinates require the full WCS.
    """
    cards = {str(card).strip().upper(): value for card, value in header.items()}
    naxis = int(cards.get("NAXIS", len(data_shape) if data_shape is not None else 0))
    if naxis <= 0:
        raise ValueError(
            "Header must define NAXIS or data_shape for spectral axis reconstruction"
        )
    key = WCS._normalize_wcs_key(key)
    selected = (
        {card[:-1]: value for card, value in cards.items() if card.endswith(key)}
        if key
        else cards
    )
    world_naxis = max(naxis, int(selected.get("WCSAXES", naxis)))
    spectral_types: dict[int, str] = {}
    for axis in range(1, naxis + 1):
        ctype, _ = _translate_aips_spectral_ctype(
            str(selected.get(f"CTYPE{axis}", "")), int(selected.get("VELREF", 0))
        )
        try:
            spectral_types[axis] = canonical_spectral_type(ctype)
        except ValueError:
            continue

    if fits_axis is None:
        candidates = tuple(spectral_types)
        if len(candidates) > 1:
            raise ValueError(
                "fits_axis is required when there are multiple spectral pixel axes"
            )
        if not candidates:
            # Historical cube headers may omit the spectral CTYPE.
            if key or str(selected.get(f"CTYPE{naxis}", "")).strip():
                raise ValueError(
                    "header has no spectral pixel axis in the selected WCS"
                )
            fits_axis = naxis
        else:
            fits_axis = candidates[0]
    elif not 1 <= fits_axis <= naxis or fits_axis not in spectral_types:
        raise ValueError(
            f"FITS axis {fits_axis} is not a spectral pixel axis in the selected WCS"
        )

    tensor_index = naxis - fits_axis
    header_length = cards.get(f"NAXIS{fits_axis}")
    if header_length is None and data_shape is None:
        raise ValueError(f"Missing NAXIS{fits_axis} for spectral axis reconstruction")
    if data_shape is not None and len(data_shape) != naxis:
        raise ValueError("data_shape must have NAXIS dimensions")
    if header_length is None:
        assert data_shape is not None
        length = int(data_shape[tensor_index])
    else:
        length = int(header_length)
    if length < 1 or (data_shape is not None and data_shape[tensor_index] != length):
        raise ValueError(f"invalid length of FITS spectral axis {fits_axis}")

    kind = spectral_types.get(fits_axis, "WAVE")
    ctype = str(selected.get(f"CTYPE{fits_axis}", "")).strip().upper()
    unit = str(selected.get(f"CUNIT{fits_axis}", "")).strip()
    if not unit:
        unit = _default_spectral_unit(kind) if ctype else "Angstrom"

    if ctype.endswith("-TAB") and tables is None:
        raise ValueError("tabular spectral axis requires coordinate tables")
    custom_values = []
    if not key and not ctype.endswith("-TAB") and f"{kind}0" in cards:
        custom_values = [
            (i, cards[f"{kind}{i}"]) for i in range(length) if f"{kind}{i}" in cards
        ]
    if len(custom_values) == length:
        values = torch.tensor(
            [float(value) for _, value in custom_values], dtype=torch.float64
        )
        edges = None
        metadata = selected
    else:
        values, edges, metadata = _spectral_world_from_header(
            selected,
            fits_axis=fits_axis,
            naxis=world_naxis,
            length=length,
            tables=tables,
        )
        if custom_values:
            for i, value in custom_values:
                values[i] = float(value)
            edges = None
    return SpectralAxis(
        values=values,
        unit=unit,
        type=kind,
        bin_edges=edges,
        **_spectral_axis_metadata(metadata),
    ), tensor_index


def _strip_axis3_and_naxis_keys(header: Dict[str, Any]) -> Dict[str, Any]:
    """Remove NAXIS* and axis-3 WCS keys so a 2D spatial header can become cube axis 1–2."""
    axis3 = re.compile(
        r"(?:CTYPE|CUNIT|CNAME|CRVAL|CRPIX|CDELT|CROTA)3[A-Z]?|(?:PV|PS)3_\d+[A-Z]?|(?:CD|PC)(?:3_\d+|\d+_3)[A-Z]?"
    )
    return {
        key.upper(): value
        for key, value in header.items()
        if key.upper() not in _SPECTRAL_HEADER_KEYS
        and not key.upper().startswith(("NAXIS", "WCSAXES"))
        and axis3.fullmatch(key.upper()) is None
    }


def write_cube_fits(
    path: str,
    cube: torch.Tensor,
    *,
    spatial_header: Dict[str, Any],
    spectral_axis: SpectralAxis,
    spectral_axis_index: int = 0,
    overwrite: bool = False,
    compress: Union[bool, str] = False,
    allow_nonuniform: bool = False,
    nonuniform_fallback: str = "custom_cards",
) -> Dict[str, Any]:
    """Write a 3D spectral cube to a FITS primary image HDU (with potential coordinate tables).

    The cube is written with **FITS axis 3 = spectral** (``CTYPE3`` / ``CRVAL3`` /
    ``CDELT3``), matching :meth:`SpectralReader.read_data_cube` when the spectral
    axis is the slowest-varying FITS axis (tensor index ``0``).

    Args:
        path: Output ``.fits`` path.
        cube: Three-dimensional tensor. Default layout is ``(L, H, W)`` with
            ``L == len(spectral_axis.values)`` when ``spectral_axis_index=0``.
        spatial_header: Header-like dict for the **spatial** plane (axes 1 and 2):
            e.g. ``CTYPE1/2``, ``CRPIX1/2``, ``CRVAL1/2``, ``CD*`` or ``CDELT*``.
            ``NAXIS`` / ``NAXIS1`` / ``NAXIS2`` are replaced using ``cube`` shape.
        spectral_axis: Spectral coordinates for axis 3; ``values`` length
            must match the spectral dimension of ``cube``.
        spectral_axis_index: Which dimension of ``cube`` is spectral (default ``0``).
        overwrite: Passed to :func:`torchfits.write`.
        compress: Passed to :func:`torchfits.write`.
        allow_nonuniform: If True, allows non-uniform spacing of spectral axis coordinates.
        nonuniform_fallback: Method to handle non-uniform coordinates: "custom_cards"
            (writes each wavelength into custom WAVE0, WAVE1... cards) or "table"
            (writes a standards-compliant -TAB coordinate table binary extension).

    Returns:
        The merged FITS header dictionary written with the array.

    Raises:
        ValueError: If ``cube`` is not 3D, shapes disagree, or the spectral grid
            is not linear and allow_nonuniform is False.
    """
    if cube.ndim != 3:
        raise ValueError(f"cube must be 3D, got shape {tuple(cube.shape)}")
    if spectral_axis_index not in (0, 1, 2):
        raise ValueError("spectral_axis_index must be 0, 1, or 2")
    L = int(cube.shape[spectral_axis_index])
    spatial_dims = [
        int(d) for i, d in enumerate(cube.shape) if i != spectral_axis_index
    ]
    height, width = spatial_dims[0], spatial_dims[1]

    kind = canonical_spectral_type(spectral_axis.type)
    vals = _to(
        spectral_axis._validated_values().detach(), device="cpu", dtype=torch.float64
    )
    _ = spectral_axis.direction
    if vals.numel() != L:
        raise ValueError(
            f"spectral_axis.values length {vals.numel()} != spectral cube dim {L}"
        )

    explicit_edges = (
        _to(spectral_axis.edges().detach(), device="cpu", dtype=torch.float64)
        if spectral_axis.bin_edges is not None
        else None
    )
    is_uniform = spectral_axis.is_regular()
    if L > 1:
        cdelt3 = float(((vals[-1] - vals[0]) / (L - 1)).item())
    elif explicit_edges is not None:
        cdelt3 = float((explicit_edges[1] - explicit_edges[0]).item())
    else:
        cdelt3 = 1.0

    if explicit_edges is not None and is_uniform:
        linear_edges = vals[0] + (torch.arange(L + 1, dtype=vals.dtype) - 0.5) * cdelt3
        is_uniform = bool(
            torch.allclose(
                explicit_edges, linear_edges, rtol=0, atol=abs(cdelt3) * 1e-6
            )
        )
    if not is_uniform and not allow_nonuniform:
        raise ValueError(
            "write_cube_fits requires uniformly spaced spectral_axis.values and bin edges "
            "representable by a single CDELT3"
        )

    perm = (spectral_axis_index,) + tuple(
        i for i in range(3) if i != spectral_axis_index
    )
    # Tensor layout (L, H, W): FITS NAXIS3=L, NAXIS2=H, NAXIS1=W (fast axis).
    data_write = cube.permute(*perm).contiguous()

    header: Dict[str, Any] = dict(_strip_axis3_and_naxis_keys(spatial_header))
    header["NAXIS"] = 3
    header["NAXIS1"] = width
    header["NAXIS2"] = height
    header["NAXIS3"] = L
    header["WCSAXES"] = 3
    header["CUNIT3"] = str(spectral_axis.unit)
    header["CRPIX3"] = 1.0
    header["CRVAL3"] = float(vals[0].item())
    header["CDELT3"] = float(cdelt3)
    if any(re.fullmatch(r"CD\d+_\d+", card) for card in header):
        header["CD3_3"] = header["CDELT3"]
    if spectral_axis.rest_frequency is not None:
        header["RESTFRQ"] = spectral_axis.rest_frequency
    for card, field in _SPECTRAL_AXIS_METADATA.items():
        value = getattr(spectral_axis, field)
        if value is not None:
            header[card] = value

    if not is_uniform and allow_nonuniform:
        from torchfits import write

        if nonuniform_fallback == "custom_cards":
            if explicit_edges is not None:
                inferred = (
                    replace(spectral_axis, bin_edges=None).edges().to(explicit_edges)
                )
                if not torch.equal(inferred, explicit_edges):
                    raise ValueError(
                        "custom spectral cards cannot represent these explicit bin edges; use a -TAB table"
                    )
            header["CTYPE3"] = kind
            for i in range(L):
                header[f"{kind}{i}"] = float(vals[i].item())
            write(
                path,
                data_write,
                header=header,
                overwrite=overwrite,
                compress=compress,
            )
        elif nonuniform_fallback == "table":
            from torchfits.hdu import HDUList, Header, TableHDU, TensorHDU

            header["CTYPE3"] = f"{kind}-TAB"
            header["PS3_0"] = "WCS-TAB"
            header["PS3_1"] = kind
            header["CRVAL3"] = 1.0
            header["CDELT3"] = 1.0
            if "CD3_3" in header:
                header["CD3_3"] = 1.0

            table_values = vals
            tensor_dict = {}
            if explicit_edges is not None:
                table_values = torch.empty(2 * L + 1, dtype=vals.dtype)
                table_values[::2] = explicit_edges
                table_values[1::2] = vals
                if not bool(
                    torch.all(torch.diff(table_values) * spectral_axis.direction > 0)
                ):
                    raise ValueError(
                        "spectral bin centers must lie inside their bin edges"
                    )
                header["PS3_2"] = "INDEX"
                tensor_dict["INDEX"] = (
                    torch.arange(2 * L + 1, dtype=vals.dtype) / 2 + 0.5
                ).unsqueeze(0)
            tensor_dict = {kind: table_values.unsqueeze(0), **tensor_dict}

            primary_hdu = TensorHDU(data=data_write, header=Header(header))
            table_header = {
                "EXTNAME": "WCS-TAB",
                "TDIM1": f"(1,{table_values.numel()})",
            }
            table_hdu = TableHDU(tensor_dict, header=Header(table_header))
            hdul = HDUList([primary_hdu, table_hdu])
            write(path, hdul, overwrite=overwrite, compress=compress)
        else:
            raise ValueError(f"Unknown nonuniform_fallback: {nonuniform_fallback}")
    else:
        from torchfits import write

        header["CTYPE3"] = kind
        write(
            path,
            data_write,
            header=header,
            overwrite=overwrite,
            compress=compress,
        )
    return dict(header)


def spectral_bin_edges_from_header(
    header: Dict[str, Any],
    *,
    data_shape: Optional[Tuple[int, ...]] = None,
    tables: Optional[Any] = None,
    key: str = "",
    fits_axis: int | None = None,
) -> Tuple[torch.Tensor, int]:
    """Evaluate FITS spectral WCS at half-pixel bin boundaries."""
    axis, tensor_axis_index = spectral_axis_from_header(
        header, data_shape=data_shape, tables=tables, key=key, fits_axis=fits_axis
    )
    return axis.edges(), tensor_axis_index


@dataclass
class SpectralAxis:
    """Represent sampled wavelength, frequency, energy, or velocity coordinates.

    Args:
        values: One-dimensional coordinate samples.
        unit: Physical unit label such as ``"Angstrom"`` or ``"Hz"``.
        type: FITS-style spectral coordinate type.
        rest_frequency: Optional rest frequency required by velocity conversions.
        redshift: Optional reference redshift.
        bin_edges: Optional coordinate-bin edges with one more element than values.
        rest_wavelength: Optional vacuum rest wavelength in metres.
        spectral_frame: Reference frame in which the coordinates are expressed.
        observer_frame: Frame in which the spectral sampling is fixed.
        source_frame: Optional frame in which the source redshift is expressed.
        observer_velocity: Relative radial velocity from FITS VELOSYS in m/s.

    Examples:
        >>> import torch
        >>> from torchsky.spectral import SpectralAxis
        >>> SpectralAxis(torch.tensor([5000.0]), "Angstrom", "WAVE").quantity
        'wavelength'
    """

    values: torch.Tensor  # Wavelength/frequency values
    unit: str  # Units (e.g., 'Angstrom', 'Hz', 'keV')
    type: str  # Type ('WAVE', 'FREQ', 'ENER', 'VELO')
    rest_frequency: Optional[float] = None
    redshift: Optional[float] = None
    bin_edges: Optional[torch.Tensor] = None
    rest_wavelength: float | None = None
    spectral_frame: str | None = None
    observer_frame: str | None = None
    source_frame: str | None = None
    observer_velocity: float | None = None

    @property
    def quantity(self) -> str:
        """Return a normalized physical quantity name."""
        kind = canonical_spectral_type(self.type)
        quantities = {
            "WAVE": "wavelength",
            "AWAV": "wavelength",
            "FREQ": "frequency",
            "ENER": "energy",
            "WAVN": "wavenumber",
            "VRAD": "velocity",
            "VOPT": "velocity",
            "VELO": "velocity",
            "ZOPT": "redshift",
            "BETA": "beta",
        }
        if kind not in quantities:
            raise ValueError(f"Unsupported spectral axis type {self.type!r}")
        return quantities[kind]

    @property
    def direction(self) -> int:
        """Return ``1`` for ascending and ``-1`` for descending coordinates."""
        values = self._validated_values()
        if values.numel() < 2:
            if self.bin_edges is not None and self.bin_edges.shape == (2,):
                return -1 if bool(self.bin_edges[1] < self.bin_edges[0]) else 1
            return 1
        differences = torch.diff(values)
        if bool(torch.any(differences == 0)):
            raise ValueError("spectral axis coordinates must not contain duplicates")
        if bool(torch.all(differences > 0)):
            return 1
        if bool(torch.all(differences < 0)):
            return -1
        raise ValueError("spectral axis coordinates must be strictly monotonic")

    def is_regular(self, *, rtol: float = 1.0e-6, atol: float = 0.0) -> bool:
        """Return whether adjacent coordinate steps are equal within tolerance."""
        values = self._validated_values()
        if values.numel() < 3:
            return True
        differences = torch.diff(values)
        _ = self.direction
        return bool(
            torch.allclose(
                differences,
                differences[0].expand_as(differences),
                rtol=rtol,
                atol=atol,
            )
        )

    def edges(self) -> torch.Tensor:
        """Return explicit or midpoint-derived channel edges in axis units."""
        values = self._validated_values()
        _ = self.direction
        if self.bin_edges is not None:
            edges = self.bin_edges
            if (
                edges.ndim != 1
                or edges.numel() != values.numel() + 1
                or edges.device != values.device
                or edges.dtype != values.dtype
                or not bool(torch.isfinite(edges).all())
            ):
                raise ValueError(
                    "bin_edges must be finite and have length coordinates + 1 "
                    "with matching dtype/device"
                )
            if bool(torch.any(torch.diff(edges) * self.direction <= 0)):
                raise ValueError("bin_edges must follow the coordinate direction")
            return edges
        if values.numel() < 2:
            raise ValueError("one-channel axes require explicit bin_edges")
        midpoints = 0.5 * (values[:-1] + values[1:])
        edges = torch.empty(
            values.numel() + 1, dtype=values.dtype, device=values.device
        )
        edges[1:-1] = midpoints
        edges[0] = values[0] - 0.5 * (values[1] - values[0])
        edges[-1] = values[-1] + 0.5 * (values[-1] - values[-2])
        return edges

    def channel_widths(self) -> torch.Tensor:
        """Return positive channel widths in the declared axis unit."""
        return torch.abs(torch.diff(self.edges()))

    def quadrature_weights(self) -> torch.Tensor:
        """Return positive trapezoid weights for samples on this axis."""
        values = self._validated_values()
        _ = self.direction
        if values.numel() == 1:
            return self.channel_widths()
        spacing = torch.abs(torch.diff(values))
        weights = torch.empty_like(values)
        weights[0] = 0.5 * spacing[0]
        weights[-1] = 0.5 * spacing[-1]
        if values.numel() > 2:
            weights[1:-1] = 0.5 * (spacing[:-1] + spacing[1:])
        return weights

    def select_interval(
        self, lower: float, upper: float
    ) -> tuple["SpectralAxis", torch.Tensor]:
        """Select a closed physical interval and return the axis plus source mask."""
        if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
            raise ValueError("interval bounds must be finite with lower <= upper")
        values = self._validated_values()
        mask = (values >= lower) & (values <= upper)
        indices = torch.nonzero(mask, as_tuple=False).flatten()
        if indices.numel() == 0:
            raise ValueError("interval does not overlap the spectral axis")
        if indices.numel() > 1 and not bool(torch.all(torch.diff(indices) == 1)):
            raise RuntimeError("monotonic spectral interval must be contiguous")
        selected_edges = None
        if self.bin_edges is not None:
            start = int(indices[0])
            stop = int(indices[-1]) + 2
            selected_edges = self.bin_edges[start:stop]
        return (
            replace(
                self,
                values=values[mask],
                bin_edges=selected_edges,
            ),
            mask,
        )

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "SpectralAxis":
        """Transfer coordinate tensors without changing physical metadata."""
        return replace(
            self,
            values=_to(self.values, device=device, dtype=dtype),
            bin_edges=(
                None
                if self.bin_edges is None
                else _to(self.bin_edges, device=device, dtype=dtype)
            ),
        )

    def to_frame(
        self,
        frame: str,
        *,
        direction_icrs: torch.Tensor | None = None,
        frame_velocity: Callable[[str], torch.Tensor] | None = None,
    ) -> "SpectralAxis":
        """Transform centers and edges into another spectral reference frame.

        With a velocity provider, pass the unit direction toward the source
        in barycentric ICRS coordinates. The provider returns each frame's
        barycentric ICRS velocity vector in m/s. Otherwise FITS VELOSYS can
        convert the declared WCS to SSYSOBS along the reference sightline, or
        ZSOURCE can convert between SSYSSRC and SOURCE. Flux densities require
        their own Jacobian when attached to the transformed coordinates.
        """
        target = frame.strip().upper()
        if not self.spectral_frame or not self.spectral_frame.strip() or not target:
            raise ValueError("source and target spectral frames must be specified")
        current = self.spectral_frame.strip().upper()
        if current == target:
            return self

        values = self._validated_values()
        factor: float | torch.Tensor
        if frame_velocity is not None:
            if direction_icrs is None:
                raise ValueError("direction_icrs is required with frame_velocity")
            direction = direction_icrs.to(values)
            v_from = frame_velocity(current).to(values)
            v_to = frame_velocity(target).to(values)
            if any(
                vec.shape != (3,) or not bool(torch.isfinite(vec).all())
                for vec in (direction, v_from, v_to)
            ):
                raise ValueError(
                    "frame velocities and source direction must be finite three-vectors"
                )
            length = torch.linalg.vector_norm(direction)
            if not bool(length > 0):
                raise ValueError("source direction must be nonzero")
            beta = torch.stack((v_from, v_to)) / _SPEED_OF_LIGHT_M_PER_S
            speed_squared = torch.sum(beta.square(), dim=-1)
            if bool(torch.any(speed_squared >= 1)):
                raise ValueError("frame velocities must be subluminal")
            factors = (1 + beta @ (direction / length)) / torch.sqrt(1 - speed_squared)
            factor = factors[1] / factors[0]
        elif direction_icrs is not None:
            raise ValueError("frame_velocity is required with direction_icrs")
        elif target == self.observer_frame and self.observer_velocity is not None:
            beta_scalar = self.observer_velocity / _SPEED_OF_LIGHT_M_PER_S
            if not math.isfinite(beta_scalar) or abs(beta_scalar) >= 1:
                raise ValueError("observer_velocity must be finite and subluminal")
            factor = math.sqrt((1 - beta_scalar) / (1 + beta_scalar))
        elif self.redshift is not None and (
            (current == self.source_frame and target == "SOURCE")
            or (current == "SOURCE" and target == self.source_frame)
        ):
            if not math.isfinite(self.redshift) or self.redshift <= -1:
                raise ValueError("source redshift must be finite and greater than -1")
            factor = (
                1 + self.redshift if target == "SOURCE" else 1 / (1 + self.redshift)
            )
        else:
            raise ValueError(
                f"frame velocity or FITS correction is required for {current} to {target}"
            )

        edges = (
            self.edges() if self.bin_edges is not None or values.numel() > 1 else None
        )
        coords = values if edges is None else torch.cat((values, edges))
        rest = {
            "rest_frequency": self.rest_frequency,
            "rest_wavelength": self.rest_wavelength,
        }
        frequency = _wcs_spectral_to_frequency(
            coords, self.type, unit=self.unit, **rest
        )
        converted = frequency_to_spectral(
            frequency * factor, self.type, unit=self.unit, **rest
        ).to(values)
        return replace(
            self,
            values=converted[: values.numel()],
            bin_edges=None if edges is None else converted[values.numel() :],
            spectral_frame=target,
            observer_velocity=None,
        )

    def _validated_values(self) -> torch.Tensor:
        if (
            not self.values.is_floating_point()
            or self.values.ndim != 1
            or self.values.numel() == 0
            or not bool(torch.isfinite(self.values).all())
        ):
            raise ValueError(
                "spectral axis coordinates must be a non-empty finite "
                "floating-point vector"
            )
        return self.values

    def to_wavelength(self) -> torch.Tensor:
        """Convert to vacuum wavelength in Angstroms.

        Air wavelengths (``AWAV``) are refracted to vacuum first.
        Length axes use FITS unit scales; other types go through frequency.
        """
        values = self._validated_values()
        kind = canonical_spectral_type(self.type)
        if kind == "WAVE":
            angstrom = values * (
                spectral_unit_scale("WAVE", self.unit)
                / spectral_unit_scale("WAVE", "Angstrom")
            )
            return angstrom.to(dtype=values.dtype)
        if kind == "AWAV":
            vac = air_wavelength_to_vacuum(values, unit=self.unit)
            angstrom = vac * (
                spectral_unit_scale("WAVE", self.unit)
                / spectral_unit_scale("WAVE", "Angstrom")
            )
            return angstrom.to(dtype=values.dtype)
        freq = self.to_frequency()
        wave = frequency_to_spectral(freq, "WAVE", unit="Angstrom")
        return _to(wave, dtype=values.dtype, device=values.device)

    def to_frequency(self) -> torch.Tensor:
        """Convert to frequency in Hz via FITS spectral conventions."""
        values = self._validated_values()
        kind = canonical_spectral_type(self.type)
        out = _wcs_spectral_to_frequency(
            values,
            kind,
            unit=self.unit,
            rest_frequency=self.rest_frequency,
            rest_wavelength=self.rest_wavelength,
        )
        return _to(out, dtype=values.dtype, device=values.device)

    def to_energy(self, unit: str = "eV") -> torch.Tensor:
        """Convert to photon energy in joules or electron-volt units."""
        energy_joule = self.to_frequency() * _PLANCK_JOULE_SECOND
        scales = {
            "j": 1.0,
            "joule": 1.0,
            "ev": _ELECTRON_VOLT_JOULE,
            "kev": 1.0e3 * _ELECTRON_VOLT_JOULE,
            "mev": 1.0e6 * _ELECTRON_VOLT_JOULE,
            "gev": 1.0e9 * _ELECTRON_VOLT_JOULE,
        }
        scale = scales.get(unit.lower())
        if scale is None:
            raise ValueError(f"Unsupported energy unit {unit!r}")
        return energy_joule / scale

    def to_wavenumber(self, unit: str = "1/m") -> torch.Tensor:
        """Convert to reciprocal wavelength (cycles per metre or centimetre)."""
        inverse_metre = self.to_frequency() / _SPEED_OF_LIGHT_M_PER_S
        normalized = unit.lower()
        if normalized in {"1/m", "m^-1", "m-1"}:
            return inverse_metre
        if normalized in {"1/cm", "cm^-1", "cm-1"}:
            return inverse_metre / 100.0
        raise ValueError(f"Unsupported wavenumber unit {unit!r}")


def _axis_rebin_plan(
    source: SpectralAxis,
    target: SpectralAxis,
    *,
    source_edges: torch.Tensor | None = None,
    input_kind: _BinKind,
    output_kind: _BinKind,
) -> SpectralResponsePlan:
    if (
        source.spectral_frame
        and target.spectral_frame
        and source.spectral_frame != target.spectral_frame
    ):
        raise ValueError("axes must be in the same frame before rebinning")
    source_edges = source.edges() if source_edges is None else source_edges
    target_edges = target.edges()
    src_rest = (
        source.rest_frequency
        if source.rest_frequency is not None
        else target.rest_frequency
    )
    src_wave = (
        source.rest_wavelength
        if source.rest_wavelength is not None
        else target.rest_wavelength
    )
    from_rest = target.rest_frequency if target.rest_frequency is not None else src_rest
    from_wave = (
        target.rest_wavelength if target.rest_wavelength is not None else src_wave
    )
    if (from_rest, from_wave) == (src_rest, src_wave):
        input_coordinates = convert_spectral(
            target_edges,
            target.type,
            source.type,
            from_unit=target.unit,
            to_unit=source.unit,
            rest_frequency=src_rest,
            rest_wavelength=src_wave,
        )
    else:
        frequency = _wcs_spectral_to_frequency(
            target_edges,
            target.type,
            unit=target.unit,
            rest_frequency=from_rest,
            rest_wavelength=from_wave,
        )
        input_coordinates = frequency_to_spectral(
            frequency,
            source.type,
            unit=source.unit,
            rest_frequency=src_rest,
            rest_wavelength=src_wave,
        )
    return plan_spectral_rebin(
        source_edges,
        target_edges,
        input_kind=input_kind,
        output_kind=output_kind,
        output_edges_in_input=input_coordinates,
    )


def _rebin_unit(
    value: str | None,
    previous: str | None,
    source: SpectralAxis,
    target: SpectralAxis,
    input_kind: _BinKind,
    output_kind: _BinKind,
) -> str | None:
    if value is not None:
        return value
    if input_kind == output_kind and (
        input_kind == "integral"
        or (source.type == target.type and source.unit == target.unit)
    ):
        return previous
    return None


@dataclass(frozen=True, slots=True)
class _SelectedCovariance:
    base: _CovarianceAction
    indices: torch.Tensor
    size: int
    axis: int = 0

    def apply_covariance(self, value: torch.Tensor) -> torch.Tensor:
        shape = list(value.shape)
        shape[self.axis] = self.size
        parent = value.new_zeros(shape).index_copy(self.axis, self.indices, value)
        return self.base.apply_covariance(parent).index_select(self.axis, self.indices)


@dataclass
class Spectrum1D:
    """1D spectrum with optional inverse variance and mask arrays."""

    flux: torch.Tensor  # Shape: (n_wavelength,)
    spectral_axis: SpectralAxis
    ivar: Optional[torch.Tensor] = None  # Inverse variance
    mask: Optional[torch.Tensor] = None  # Boolean mask (True = good)
    header: Optional[Dict[str, Any]] = None
    dq: torch.Tensor | None = None
    coverage: torch.Tensor | None = None
    covariance: _CovarianceAction | None = None
    value_unit: str | None = None
    beam: GaussianBeam | None = None

    def __post_init__(self):
        """Validate spectrum data."""
        if self.flux.ndim != 1:
            raise ValueError("Flux must be 1D")

        n_wave = len(self.flux)

        if len(self.spectral_axis.values) != n_wave:
            raise ValueError("Spectral axis length must match flux length")

        if self.ivar is not None and self.ivar.shape != self.flux.shape:
            raise ValueError("Inverse variance shape must match flux shape")

        if self.mask is not None and self.mask.shape != self.flux.shape:
            raise ValueError("Mask shape must match flux shape")
        for extra in (self.dq, self.coverage):
            if extra is not None and extra.shape != self.flux.shape:
                raise ValueError("Quality and coverage must match flux shape")

    @property
    def wavelength(self) -> torch.Tensor:
        """Get wavelength values in Angstroms."""
        return self.spectral_axis.to_wavelength()

    @property
    def frequency(self) -> torch.Tensor:
        """Get frequency values in Hz."""
        return self.spectral_axis.to_frequency()

    @property
    def error(self) -> Optional[torch.Tensor]:
        """Get error from inverse variance; infinite where that is zero."""
        if self.ivar is None:
            return None
        known = self.ivar > 0
        return torch.where(known, torch.where(known, self.ivar, 1.0).rsqrt(), torch.inf)

    def apply_mask(self) -> "Spectrum1D":
        """Return spectrum with mask applied."""
        if self.mask is None:
            return self

        good = self.mask.bool()
        covariance = self.covariance
        indices = torch.nonzero(good, as_tuple=True)[0]
        if covariance is not None:
            covariance = _SelectedCovariance(covariance, indices, len(good))
        return replace(
            self,
            flux=self.flux[good],
            spectral_axis=replace(
                self.spectral_axis,
                values=self.spectral_axis.values[good],
                bin_edges=None,
            ),
            ivar=self.ivar[good] if self.ivar is not None else None,
            mask=self.mask[good],
            dq=None if self.dq is None else self.dq[good],
            coverage=None if self.coverage is None else self.coverage[good],
            covariance=covariance,
            beam=None if self.beam is None else self.beam.select(good),
        )

    def resample(self, new_wavelength: torch.Tensor) -> "Spectrum1D":
        """Linearly resample onto ``new_wavelength`` (Angstrom).

        Endpoint extrapolation returns the nearest value with zero coverage.
        The usable mask accounts for unavailable or rejected contributors.
        """
        work_dtype = _work_dtype(self.flux.device)
        current_wave = _to(self.wavelength, device=self.flux.device, dtype=work_dtype)
        target_wave = _to(new_wavelength, device=self.flux.device, dtype=work_dtype)
        if target_wave.ndim != 1:
            raise ValueError("wavelength grids must be 1D")
        flux = self.flux
        if not (flux.is_floating_point() or flux.is_complex()):
            flux = flux.to(work_dtype)
        if self.beam is not None and not self.beam.is_scalar:
            raise ValueError("resampling requires a constant restoring beam")
        plan = plan_spectral_interpolation(
            current_wave, target_wave, extrapolation="edge"
        )
        product = plan.project(
            flux, ivar=self.ivar, mask=self.mask, dq=self.dq, covariance=self.covariance
        )
        axis = replace(
            self.spectral_axis,
            values=new_wavelength.to(device=self.flux.device),
            bin_edges=None,
            unit="Angstrom",
            type="WAVE",
        )
        return replace(
            self,
            flux=product.values,
            spectral_axis=axis,
            ivar=product.ivar,
            mask=product.mask,
            dq=product.dq,
            coverage=product.coverage,
            covariance=product.covariance,
        )

    def rebin(  # noqa: PLR0913
        self,
        axis: SpectralAxis,
        *,
        input_kind: _BinKind = "density",
        output_kind: _BinKind = "density",
        coverage: _CoveragePolicy = "strict",
        value_unit: str | None = None,
    ) -> Spectrum1D:
        """Rebin native channel support, conserving the spectrum's integral."""
        if self.beam is not None and not self.beam.is_scalar:
            raise ValueError("rebinning requires a constant restoring beam")
        axis = axis.to(device=self.flux.device)
        plan = _axis_rebin_plan(
            self.spectral_axis.to(device=self.flux.device),
            axis,
            input_kind=input_kind,
            output_kind=output_kind,
        )
        product = plan.project(
            self.flux,
            ivar=self.ivar,
            mask=self.mask,
            dq=self.dq,
            coverage=coverage,
            covariance=self.covariance,
        )
        return replace(
            self,
            flux=product.values,
            spectral_axis=axis,
            ivar=product.ivar,
            mask=product.mask,
            dq=product.dq,
            coverage=product.coverage,
            covariance=product.covariance,
            value_unit=_rebin_unit(
                value_unit,
                self.value_unit,
                self.spectral_axis,
                axis,
                input_kind,
                output_kind,
            ),
        )

    def moments(
        self,
        *,
        lower: float | None = None,
        upper: float | None = None,
        kind: _BinKind = "density",
    ) -> SpectralMoments:
        """Measure a window in the native coordinate with correlated uncertainty."""
        return spectral_moments(
            self.flux,
            self.spectral_axis.edges().to(self.flux.device),
            lower=lower,
            upper=upper,
            kind=kind,
            ivar=self.ivar,
            mask=self.mask,
            covariance=self.covariance,
        )


@dataclass(frozen=True, slots=True)
class _MovedCovariance:
    base: _CovarianceAction
    source: int
    target: int

    def apply_covariance(self, value: torch.Tensor) -> torch.Tensor:
        parent = value.movedim(self.source, self.target)
        return self.base.apply_covariance(parent).movedim(self.target, self.source)


@dataclass(frozen=True, slots=True)
class _SightlineCovariance:
    base: _CovarianceAction
    data: torch.Tensor
    spectral_index: int
    key: tuple[int | slice, ...]

    def apply_covariance(self, value: torch.Tensor) -> torch.Tensor:
        parent = torch.zeros_like(self.data)
        parent.movedim(self.spectral_index, -1)[self.key] = value
        return self.base.apply_covariance(parent).movedim(self.spectral_index, -1)[
            self.key
        ]


@dataclass(frozen=True, slots=True)
class _SpatialApertureCovariance:
    base: _CovarianceAction
    weights: torch.Tensor
    spectral_index: int

    def apply_covariance(self, value: torch.Tensor) -> torch.Tensor:
        parent = (self.weights * value.to(dtype=self.weights.dtype)).movedim(
            -1, self.spectral_index
        )
        transformed = self.base.apply_covariance(parent).movedim(
            self.spectral_index, -1
        )
        return (self.weights * transformed).sum((0, 1))


@dataclass
class DataCube:
    """IFU or radio cube with explicit spectral and optional Stokes axes.

    ``spectral_edge_map``, when provided, has the data's non-spectral shape
    followed by one more boundary than channels. The shared axis describes the
    coordinate kind, unit, and frame of every row. A covariance action uses the
    cube's native tensor axis order.
    """

    data: torch.Tensor  # Shape: (n_spectral, n_y, n_x) or (n_x, n_y, n_spectral)
    spectral_axis: SpectralAxis
    spatial_wcs: Optional[WCS] = None
    ivar: Optional[torch.Tensor] = None
    mask: Optional[torch.Tensor] = None
    header: Optional[Dict[str, Any]] = None
    spectral_axis_index: int = 0
    dq: torch.Tensor | None = None
    coverage: torch.Tensor | None = None
    covariance: _CovarianceAction | None = None
    value_unit: str | None = None
    beam: GaussianBeam | None = None
    stokes_axis_index: int | None = None
    stokes_codes: torch.Tensor | None = None
    spectral_edge_map: torch.Tensor | None = None

    def __post_init__(self):
        """Validate cube data."""
        if self.data.ndim != (3 if self.stokes_axis_index is None else 4):
            raise ValueError(
                "Data must have two spatial axes, one spectral axis, and optional Stokes"
            )
        if not 0 <= self.spectral_axis_index < self.data.ndim:
            raise ValueError("Invalid spectral_axis_index")
        if self.stokes_axis_index is not None:
            if (
                not 0 <= self.stokes_axis_index < self.data.ndim
                or self.stokes_axis_index == self.spectral_axis_index
            ):
                raise ValueError("Stokes and spectral axes must be distinct")
            if self.stokes_codes is not None and self.stokes_codes.shape != (
                self.data.shape[self.stokes_axis_index],
            ):
                raise ValueError("stokes_codes must match the Stokes axis")
        elif self.stokes_codes is not None:
            raise ValueError("stokes_codes require a Stokes axis")

        spectral_size = self.data.shape[self.spectral_axis_index]
        if len(self.spectral_axis.values) != spectral_size:
            raise ValueError("Spectral axis length must match data spectral dimension")

        for extra in (self.ivar, self.mask, self.dq, self.coverage):
            if extra is not None and extra.shape != self.data.shape:
                raise ValueError(
                    "Uncertainty, quality, and coverage must match data shape"
                )
        if self.spectral_edge_map is not None:
            expected = (*self._trailing(self.data).shape[:-1], spectral_size + 1)
            if self.spectral_edge_map.shape != expected:
                raise ValueError(
                    "spectral_edge_map must match sightlines and spectral edge count"
                )

    @property
    def shape(self) -> Tuple[int, ...]:
        """Get cube shape."""
        return tuple(self.data.shape)

    @property
    def n_spectral(self) -> int:
        """Number of spectral channels."""
        return self.data.shape[self.spectral_axis_index]

    @property
    def spatial_shape(self) -> Tuple[int, int]:
        """Get spatial dimensions (y, x)."""
        shape = self.data.shape
        spatial = [
            size
            for index, size in enumerate(shape)
            if index not in {self.spectral_axis_index, self.stokes_axis_index}
        ]
        return spatial[0], spatial[1]

    def _trailing(self, value: torch.Tensor) -> torch.Tensor:
        return value.movedim(self.spectral_axis_index, -1)

    def _sightline_edges(self) -> torch.Tensor:
        edges = (
            self.spectral_axis.edges()
            if self.spectral_edge_map is None
            else self.spectral_edge_map
        )
        return edges.to(self.data.device)

    def extract_spectrum(
        self, y: int, x: int, *, stokes_index: int | None = None
    ) -> Spectrum1D:
        """Extract a sightline and its uncertainty, selecting Stokes if present."""
        if (self.stokes_axis_index is None) != (stokes_index is None):
            raise ValueError(
                "select a Stokes index exactly when the cube has a Stokes axis"
            )
        key: list[int | slice] = [y, x, slice(None)]
        if self.stokes_axis_index is not None and stokes_index is not None:
            index = self.stokes_axis_index - int(
                self.spectral_axis_index < self.stokes_axis_index
            )
            key.insert(index, stokes_index)
        at = tuple(key)

        def select(value: torch.Tensor | None) -> torch.Tensor | None:
            return None if value is None else self._trailing(value)[at]

        axis = self.spectral_axis
        if self.spectral_edge_map is not None:
            edges = self.spectral_edge_map[at]
            axis = replace(
                axis, values=edges[:-1] + 0.5 * edges.diff(), bin_edges=edges
            )
        covariance = (
            None
            if self.covariance is None
            else _SightlineCovariance(
                self.covariance, self.data, self.spectral_axis_index, at
            )
        )
        beam = self.beam
        if beam is not None and stokes_index is not None:
            beam = beam.select_stokes(stokes_index)

        return Spectrum1D(
            flux=self._trailing(self.data)[at],
            spectral_axis=axis,
            ivar=select(self.ivar),
            mask=select(self.mask),
            header=self.header,
            dq=select(self.dq),
            coverage=select(self.coverage),
            covariance=covariance,
            value_unit=self.value_unit,
            beam=beam,
        )

    def moments(
        self,
        *,
        lower: float | None = None,
        upper: float | None = None,
        kind: _BinKind = "density",
        sampling: Literal["bin", "center"] = "bin",
    ) -> SpectralMoments:
        """Return window moments for every sightline.

        Map variances use the per-voxel inverse variance. For correlated
        noise in a single sightline use ``extract_spectrum(...).moments()``.
        """
        return spectral_moments(
            self._trailing(self.data),
            self._sightline_edges(),
            lower=lower,
            upper=upper,
            kind=kind,
            sampling=sampling,
            ivar=None if self.ivar is None else self._trailing(self.ivar),
            mask=None if self.mask is None else self._trailing(self.mask),
        )

    def spectral_slab(self, lower: float, upper: float) -> DataCube:
        """Select whole channels that have positive overlap with a native-axis interval."""
        if self.spectral_edge_map is not None:
            raise ValueError(
                "use a shared axis before making a rectangular spectral slab"
            )
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError("slab bounds must be finite and increasing")
        edges = self._sightline_edges()
        selected = (torch.maximum(edges[1:], edges[:-1]) > lower) & (
            torch.minimum(edges[1:], edges[:-1]) < upper
        )
        indices = torch.nonzero(selected, as_tuple=True)[0]
        if indices.numel() == 0:
            raise ValueError("spectral slab does not overlap the cube")
        start, stop = int(indices[0]), int(indices[-1]) + 1
        axis = self.spectral_axis.to(device=self.data.device)
        axis = replace(
            axis, values=axis.values[start:stop], bin_edges=edges[start : stop + 1]
        )

        def select(value: torch.Tensor | None) -> torch.Tensor | None:
            return (
                None
                if value is None
                else value.narrow(self.spectral_axis_index, start, stop - start)
            )

        covariance = (
            None
            if self.covariance is None
            else _SelectedCovariance(
                self.covariance, indices, self.n_spectral, self.spectral_axis_index
            )
        )
        return replace(
            self,
            data=self.data.narrow(self.spectral_axis_index, start, stop - start),
            spectral_axis=axis,
            ivar=select(self.ivar),
            mask=select(self.mask),
            dq=select(self.dq),
            coverage=select(self.coverage),
            covariance=covariance,
            beam=None if self.beam is None else self.beam.select(indices),
        )

    def aperture_spectrum(
        self, spatial_weights: torch.Tensor, *, value_unit: str | None = None
    ) -> Spectrum1D:
        """Sum an aperture on a shared grid with the supplied physical pixel weights.

        Use a 3D cube and supply any needed pixel solid angle or beam-area
        conversion in the weights and declare the resulting value unit.
        Missing inputs contribute zero and reduce
        coverage. Full cube covariance is retained as a matrix-free action.
        """
        if self.stokes_axis_index is not None or self.spectral_edge_map is not None:
            raise ValueError(
                "aperture extraction requires a 3D cube on a shared spectral axis"
            )
        if (
            spatial_weights.shape != self.spatial_shape
            or spatial_weights.device != self.data.device
            or not spatial_weights.is_floating_point()
        ):
            raise ValueError(
                "spatial_weights must match the cube's spatial shape and device"
            )
        if not bool(torch.isfinite(spatial_weights).all()):
            raise ValueError("spatial_weights must be finite")
        data = self._trailing(self.data)
        usable = torch.isfinite(data)
        if self.mask is not None:
            usable = usable & self._trailing(self.mask)
        normalized_variance = None
        if self.ivar is not None:
            ivar = self._trailing(self.ivar)
            usable = usable & torch.isfinite(ivar) & (ivar > 0)
            normalized_variance = torch.where(
                usable, torch.where(usable, ivar, 1).reciprocal(), 0
            )
        weights = torch.where(usable, spatial_weights[..., None], 0)
        total = spatial_weights.abs().sum()
        coverage = weights.abs().sum((0, 1)) / torch.where(total > 0, total, 1)
        value = (torch.where(usable, data, 0) * weights).sum((0, 1))
        covariance = None
        inverse_variance = None
        if self.covariance is not None:
            weights_in_dtype = weights.to(dtype=self.data.real.dtype)
            covariance = _SpatialApertureCovariance(
                self.covariance, weights_in_dtype, self.spectral_axis_index
            )
        elif normalized_variance is not None:
            variance = (weights.square() * normalized_variance).sum((0, 1))
            inverse_variance = torch.where(
                variance > 0, torch.where(variance > 0, variance, 1).reciprocal(), 0
            )
        return Spectrum1D(
            value,
            self.spectral_axis,
            ivar=inverse_variance,
            mask=coverage > 0,
            coverage=coverage,
            covariance=covariance,
            header=self.header,
            value_unit=self.value_unit if value_unit is None else value_unit,
        )

    def to_brightness_temperature(
        self, *, frequency_hz: torch.Tensor | None = None
    ) -> DataCube:
        """Convert Jy/beam to Rayleigh–Jeans kelvin using the observing beams.

        Supply the observing frequencies explicitly if they differ from the
        cube's spectral coordinate representation.
        """
        unit = (self.value_unit or "").strip().casefold().replace(" ", "")
        if self.beam is None or unit not in {"jy/beam", "mjy/beam"}:
            raise ValueError(
                "brightness temperature requires Jy/beam or mJy/beam and a restoring beam"
            )
        if not self.data.is_floating_point():
            raise TypeError("brightness temperature requires real floating samples")
        if self.spectral_edge_map is not None:
            raise ValueError(
                "use per-sightline frequencies for a coupled spectral axis"
            )
        freq = (
            self.spectral_axis.to_frequency() if frequency_hz is None else frequency_hz
        )
        if freq.shape != (self.n_spectral,) or not freq.is_floating_point():
            raise ValueError(
                "frequency_hz must contain one frequency per spectral channel"
            )
        freq = freq.to(self.data.device)
        area = self.beam.to(self.data.device).solid_angle()
        gain = jy_per_beam_to_kelvin(torch.ones_like(freq), freq, area)
        if unit == "mjy/beam":
            # SI prefixes remain case-sensitive (MJy and mJy have different dimensions of scale).
            gain = gain * (
                1e6 if (self.value_unit or "").lstrip().startswith("M") else 1e-3
            )
        if gain.ndim == 2:
            if self.stokes_axis_index is None:
                raise ValueError("polarization-dependent beam requires a Stokes axis")
            at = self.stokes_axis_index - int(
                self.spectral_axis_index < self.stokes_axis_index
            )
            gain = gain.reshape((1,) * (self.data.ndim - 2) + gain.shape).movedim(
                -2, at
            )
        gain = gain.expand_as(self._trailing(self.data)).movedim(
            -1, self.spectral_axis_index
        )
        gain = gain.to(dtype=self.data.dtype)
        valid = torch.isfinite(self.data) & torch.isfinite(gain) & (gain > 0)
        gain = torch.where(valid, gain, 0)
        mask = valid if self.mask is None else self.mask & valid
        ivar = (
            None
            if self.ivar is None
            else torch.where(valid, self.ivar / torch.where(valid, gain, 1).square(), 0)
        )
        covariance = (
            None
            if self.covariance is None
            else _ScaledCovariance(self.covariance, gain)
        )
        header = None if self.header is None else {**self.header, "BUNIT": "K"}
        return replace(
            self,
            data=torch.where(valid, self.data, 0) * gain,
            mask=mask,
            ivar=ivar,
            covariance=covariance,
            value_unit="K",
            header=header,
        )

    def rebin(  # noqa: PLR0913
        self,
        axis: SpectralAxis,
        *,
        input_kind: _BinKind = "density",
        output_kind: _BinKind = "density",
        coverage: _CoveragePolicy = "strict",
        value_unit: str | None = None,
    ) -> DataCube:
        """Conservatively rebin every sightline onto an explicit target axis."""
        if self.beam is not None and not self.beam.is_scalar:
            raise ValueError("rebinning requires a constant restoring beam")
        axis = axis.to(device=self.data.device)
        plan = _axis_rebin_plan(
            self.spectral_axis,
            axis,
            source_edges=self._sightline_edges(),
            input_kind=input_kind,
            output_kind=output_kind,
        )
        covariance = (
            None
            if self.covariance is None
            else _MovedCovariance(self.covariance, -1, self.spectral_axis_index)
        )

        def trailing(value: torch.Tensor | None) -> torch.Tensor | None:
            return None if value is None else self._trailing(value)

        product = plan.project(
            self._trailing(self.data),
            ivar=trailing(self.ivar),
            mask=trailing(self.mask),
            dq=trailing(self.dq),
            coverage=coverage,
            covariance=covariance,
        )

        def native(value: torch.Tensor | None) -> torch.Tensor | None:
            return (
                None if value is None else value.movedim(-1, self.spectral_axis_index)
            )

        projected_covariance = (
            None
            if product.covariance is None
            else _MovedCovariance(product.covariance, self.spectral_axis_index, -1)
        )
        return replace(
            self,
            data=product.values.movedim(-1, self.spectral_axis_index),
            spectral_axis=axis,
            ivar=native(product.ivar),
            mask=native(product.mask),
            dq=native(product.dq),
            coverage=native(product.coverage),
            covariance=projected_covariance,
            spectral_edge_map=None,
            value_unit=_rebin_unit(
                value_unit,
                self.value_unit,
                self.spectral_axis,
                axis,
                input_kind,
                output_kind,
            ),
        )

    def collapse_spectral(
        self,
        method: str = "mean",
        wavelength_range: Optional[Tuple[float, float]] = None,
    ) -> torch.Tensor:
        """Collapse cube along spectral axis."""
        data = self.data

        # Apply wavelength range if specified
        if wavelength_range is not None:
            wave = self.spectral_axis.to_wavelength()
            mask = (wave >= wavelength_range[0]) & (wave <= wavelength_range[1])

            indices = torch.nonzero(mask.to(data.device), as_tuple=True)[0]
            data = data.index_select(self.spectral_axis_index, indices)

        # Collapse along spectral axis
        if method == "mean":
            return torch.mean(data, dim=self.spectral_axis_index)
        elif method == "sum":
            return torch.sum(data, dim=self.spectral_axis_index)
        elif method == "median":
            return torch.median(data, dim=self.spectral_axis_index).values
        elif method == "max":
            return torch.max(data, dim=self.spectral_axis_index).values
        else:
            raise ValueError(f"Unknown collapse method: {method}")

    def extract_slice(
        self, wavelength: float, width: Optional[float] = None
    ) -> torch.Tensor:
        """Extract 2D slice at specific wavelength."""
        wave = self.spectral_axis.to_wavelength()

        if width is not None:
            mask = torch.abs(wave - wavelength) <= width / 2
            if bool(mask.any()):
                indices = torch.nonzero(mask.to(self.data.device), as_tuple=True)[0]
                data = self.data.index_select(self.spectral_axis_index, indices)
                return data.mean(dim=self.spectral_axis_index)

        # Find closest wavelength (or fallback when width window contains no channels)
        idx = torch.argmin(torch.abs(wave - wavelength))
        return self.data.index_select(
            self.spectral_axis_index, idx.to(self.data.device).reshape(1)
        ).squeeze(self.spectral_axis_index)

    def to(self, device: torch.device) -> "DataCube":
        """Move cube to device."""
        device = torch.device(device)
        if self.covariance is not None and self.data.device != device:
            raise ValueError(
                "rebuild the cube covariance on the destination device before transfer"
            )

        def move(value: torch.Tensor | None) -> torch.Tensor | None:
            return None if value is None else value.to(device)

        return replace(
            self,
            data=self.data.to(device),
            spectral_axis=self.spectral_axis.to(device=device),
            ivar=move(self.ivar),
            mask=move(self.mask),
            dq=move(self.dq),
            coverage=move(self.coverage),
            stokes_codes=move(self.stokes_codes),
            spectral_edge_map=move(self.spectral_edge_map),
            beam=None if self.beam is None else self.beam.to(device),
        )


def _fits_stokes_axis(
    header: Dict[str, Any], shape: Tuple[int, ...], key: str
) -> tuple[int | None, torch.Tensor | None]:
    if len(shape) == 3:
        return None, None
    key = key.strip().upper()
    axes = [
        i
        for i in range(1, len(shape) + 1)
        if str(header.get(f"CTYPE{i}{key}", "")).strip().upper() == "STOKES"
    ]
    if len(axes) != 1:
        raise ValueError("a four-dimensional cube requires one FITS Stokes axis")
    axis = axes[0]
    if any(
        float(header.get(f"{prefix}{axis}_{other}{key}", 0.0)) != 0.0
        for other in range(1, len(shape) + 1)
        if other != axis
        for prefix in ("PC", "CD")
    ):
        raise ValueError("the Stokes FITS axis must be separable")
    pixel_index = len(shape) - axis
    step = float(
        header.get(
            f"CD{axis}_{axis}{key}",
            float(header.get(f"PC{axis}_{axis}{key}", 1.0))
            * float(header.get(f"CDELT{axis}{key}", 1.0)),
        )
    )
    reference = float(header.get(f"CRVAL{axis}{key}", 0.0))
    reference_pixel = float(header.get(f"CRPIX{axis}{key}", 0.0))
    codes = reference + step * (
        torch.arange(shape[pixel_index], dtype=torch.float64) + 1 - reference_pixel
    )
    if not bool(torch.isfinite(codes).all() & (codes.round() == codes).all()):
        raise ValueError("FITS Stokes coordinates must be finite integer codes")
    return pixel_index, codes.to(torch.int64)


def _fits_cube_beam(
    hdul: Any, header: Dict[str, Any], nchan: int, npol: int, beam_hdu: int | str | None
) -> GaussianBeam | None:
    if beam_hdu is None and "BEAMS" in hdul:
        beam_hdu = "BEAMS"
    if beam_hdu is None:
        if "BMAJ" not in header or "BMIN" not in header:
            return None
        return GaussianBeam(
            torch.tensor(float(header["BMAJ"]), dtype=torch.float64),
            torch.tensor(float(header["BMIN"]), dtype=torch.float64),
            torch.tensor(float(header.get("BPA", 0)), dtype=torch.float64),
        )

    hdu = hdul[beam_hdu]
    columns = {
        str(name).upper(): (number, name)
        for number, name in enumerate(hdu.columns, start=1)
    }

    def column(name: str) -> tuple[torch.Tensor, str]:
        if name not in columns:
            raise ValueError(f"beam table requires column {name}")
        number, key = columns[name]
        unit = str(
            hdu.header.get(f"TUNIT{number}", "deg" if name == "BPA" else "arcsec")
        )
        return torch.as_tensor(hdu.data[key]), unit.lower().strip()

    idx_chan = column("CHAN")[0].to(torch.int64)
    idx_pol = (
        column("POL")[0].to(torch.int64)
        if "POL" in columns
        else torch.zeros_like(idx_chan)
    )
    if not bool(
        ((idx_chan >= 0) & (idx_chan < nchan) & (idx_pol >= 0) & (idx_pol < npol)).all()
    ):
        raise ValueError("BEAMS channel or polarization indices are out of range")
    if (idx_pol * nchan + idx_chan).unique().numel() != idx_chan.numel():
        raise ValueError("duplicate channel and polarization in the beam table")
    scales = {
        "deg": 1.0,
        "degree": 1.0,
        "rad": 180 / math.pi,
        "arcmin": 1 / 60,
        "arcsec": 1 / 3600,
    }

    def angle(name: str) -> torch.Tensor:
        rows, unit = column(name)
        if unit not in scales:
            raise ValueError(f"unsupported beam angle unit {unit!r}")
        out = torch.full((npol, nchan), torch.nan, dtype=torch.float64)
        out[idx_pol, idx_chan] = rows.to(torch.float64) * scales[unit]
        return out[0] if npol == 1 else out

    return GaussianBeam(angle("BMAJ"), angle("BMIN"), angle("BPA"))


class SpectralReader:
    """Reader for spectral data from FITS files."""

    @staticmethod
    def read_spectrum_1d(  # noqa: PLR0913
        filepath: str,
        hdu: int | str = 0,
        flux_col: str = "FLUX",
        wave_col: str = "WAVELENGTH",
        ivar_col: Optional[str] = "IVAR",
        mask_col: Optional[str] = "MASK",
        *,
        key: str = "",
        error_col: str | None = None,
    ) -> "Spectrum1D":
        """Read scalar sample rows or one vector-valued spectrum from a table.

        Supply ``error_col`` for standard deviations. If the file has both
        uncertainty columns, select one by clearing the other argument.
        Masks use nonzero for usable samples.
        """
        from torchfits import open as open_fits

        from .wcs.tabular import _case_insensitive_column_key

        with open_fits(filepath) as hdul:
            table_hdu: Any = hdul[hdu]  # table-like HDU (torchfits union is wider)
            header = dict(table_hdu.header)
            primary = dict(hdul[0].header)
            columns = table_hdu.columns
            flux_name = _case_insensitive_column_key(columns, flux_col)
            coordinate_name = _case_insensitive_column_key(columns, wave_col)
            if flux_name is None or coordinate_name is None:
                raise KeyError(
                    f"missing required spectrum column {flux_col!r} or {wave_col!r}"
                )

            def samples(name: str, /) -> torch.Tensor:
                value = table_hdu.data[name]
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"spectrum column {name!r} did not return a tensor")
                if value.ndim == 2 and value.shape[0] == 1:
                    value = value[0]
                if value.ndim != 1:
                    raise ValueError(
                        f"spectrum column {name!r} must specify one sample vector"
                    )
                return value

            flux = samples(flux_name)
            coordinate = samples(coordinate_name)
            ivar_name = (
                _case_insensitive_column_key(columns, ivar_col) if ivar_col else None
            )
            mask_name = (
                _case_insensitive_column_key(columns, mask_col) if mask_col else None
            )
            ivar = samples(ivar_name) if ivar_name is not None else None
            mask = samples(mask_name) if mask_name is not None else None
            if error_col is not None:
                error_name = _case_insensitive_column_key(columns, error_col)
                if error_name is None:
                    raise KeyError(f"missing spectrum error column {error_col!r}")
                if ivar is not None:
                    raise ValueError(
                        "select either inverse variance or standard errors"
                    )
                error = samples(error_name)
                if not error.is_floating_point():
                    raise TypeError("standard errors must be floating point")
                variance = error.square()
                valid = (error > 0) & torch.isfinite(variance) & (variance > 0)
                precision = torch.where(valid, variance, 1).reciprocal()
                ivar = torch.where(valid & torch.isfinite(precision), precision, 0)

            key = WCS._normalize_wcs_key(key)
            number = columns.index(coordinate_name) + 1
            ctype = str(
                header.get(
                    f"TCTYP{number}{key}", header.get(f"CTYPE1{key}", coordinate_name)
                )
            )
            velref = int(header.get(f"VELREF{key}", 0))
            ctype, frame = _translate_aips_spectral_ctype(ctype, velref)
            try:
                kind = canonical_spectral_type(ctype)
            except ValueError:
                kind = "WAVE"  # Historical callers supply a wavelength column name.
            default_unit = (
                "Angstrom" if kind == "WAVE" else _default_spectral_unit(kind)
            )
            unit = str(
                header.get(f"TUNIT{number}", header.get(f"CUNIT1{key}", default_unit))
            ).strip()
            metadata = {**primary, **header}
            selected = {
                card: metadata[f"{card}{key}"]
                for card in _SPECTRAL_HEADER_KEYS
                if f"{card}{key}" in metadata
            }
            if frame:
                selected.setdefault("SPECSYS", frame)
            spectral_axis = SpectralAxis(
                values=coordinate,
                unit=unit,
                type=kind,
                **_spectral_axis_metadata(selected),
            )

            return Spectrum1D(
                flux=flux,
                spectral_axis=spectral_axis,
                ivar=ivar,
                mask=None if mask is None else mask.bool(),
                header=header,
                value_unit=header.get(
                    "BUNIT", header.get(f"TUNIT{columns.index(flux_name) + 1}")
                ),
            )

    @staticmethod
    def read_data_cube(  # noqa: PLR0913
        filepath: str,
        hdu: int | str = 0,
        *,
        key: str = "",
        fits_axis: int | None = None,
        ivar_hdu: int | str | None = None,
        variance_hdu: int | str | None = None,
        mask_hdu: int | str | None = None,
        dq_hdu: int | str | None = None,
        beam_hdu: int | str | None = None,
    ) -> "DataCube":
        """Read a FITS spectral cube and its optional quality and beam metadata.

        Supply at most one uncertainty HDU. A usable-mask image uses nonzero
        for usable data. An optional CASA-style BEAMS table overrides the
        header restoring beam and uses zero-based channel and Stokes indices.
        """
        from torchfits import open as open_fits

        if ivar_hdu is not None and variance_hdu is not None:
            raise ValueError("specify at most one inverse-variance or variance HDU")
        with open_fits(filepath) as hdul:
            image_hdu: Any = hdul[hdu]  # image-like HDU (torchfits union is wider)
            data = image_hdu.to_tensor()
            header = dict(image_hdu.header)

            spectral_axis, spectral_axis_index = spectral_axis_from_header(
                header,
                data_shape=tuple(data.shape),
                tables=hdul,
                key=key,
                fits_axis=fits_axis,
            )

            # Create spatial WCS if available
            spatial_wcs = None
            try:
                spatial_wcs = WCS(header, key=key, tables=hdul)
            except Exception:
                pass  # WCS creation failed, continue without it

            stokes_axis, stokes_codes = _fits_stokes_axis(
                header, tuple(data.shape), key
            )
            npol = 1 if stokes_axis is None else data.shape[stokes_axis]
            beam = _fits_cube_beam(
                hdul, header, data.shape[spectral_axis_index], npol, beam_hdu
            )

            def plane(index: int | str | None) -> torch.Tensor | None:
                if index is None:
                    return None
                to_tensor = getattr(hdul[index], "to_tensor", None)
                if not callable(to_tensor):
                    raise ValueError(f"cube plane {index!r} must be an image HDU")
                data_plane = to_tensor()
                if not isinstance(data_plane, torch.Tensor):
                    raise TypeError(f"cube plane {index!r} did not return a tensor")
                return data_plane

            ivar = plane(ivar_hdu)
            variance = plane(variance_hdu)
            if variance is not None:
                valid = torch.isfinite(variance) & (variance > 0)
                ivar = torch.where(
                    valid, torch.where(valid, variance, 1).reciprocal(), 0
                )
            mask = plane(mask_hdu)
            return DataCube(
                data=data,
                spectral_axis=spectral_axis,
                spatial_wcs=spatial_wcs,
                ivar=ivar,
                mask=None if mask is None else mask.bool(),
                header=header,
                spectral_axis_index=spectral_axis_index,
                dq=plane(dq_hdu),
                stokes_axis_index=stokes_axis,
                stokes_codes=stokes_codes,
                beam=beam,
                value_unit=header.get("BUNIT"),
            )


__all__ = [
    # Data containers and readers (I/O delegates to torchfits).
    "DataCube",
    "SpectralAxis",
    "SpectralReader",
    "SpectralRebinResult",
    "Spectrum1D",
    # Spectral axis, units, and resampling.
    "air_wavelength_to_vacuum",
    "canonical_spectral_type",
    "flux_conserving_rebin",
    "frequency_to_spectral",
    "relativistic_doppler_shift",
    "spectral_axis_from_header",
    "spectral_bin_edges_from_header",
    "spectral_unit_scale",
    "write_cube_fits",
]
