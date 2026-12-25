"""Tensor responses for spectral bins, point samples, and line-spread functions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Protocol

import torch
from torch import Tensor


_BinKind = Literal["density", "integral"]
_CoveragePolicy = Literal["strict", "partial"]
_DEFAULT_ENTRIES = 8_000_000


class _CovarianceAction(Protocol):
    def apply_covariance(self, value: Tensor, /) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class _RestrictedCovariance:
    base: _CovarianceAction
    mask: Tensor

    def apply_covariance(self, value: Tensor) -> Tensor:
        restricted = torch.where(self.mask, value, 0)
        return torch.where(self.mask, self.base.apply_covariance(restricted), 0)


def _require_real_tensor(value: Tensor, name: str) -> None:
    if not value.is_floating_point():
        raise TypeError(f"{name} must be a real floating tensor")


def _check_grid(value: Tensor, name: str, *, min_length: int) -> None:
    _require_real_tensor(value, name)
    if value.ndim < 1 or value.shape[-1] < min_length:
        raise ValueError(f"{name} needs at least {min_length} coordinates per row")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")
    steps = value.diff(dim=-1)
    if not bool(
        (
            torch.isfinite(steps).all(dim=-1)
            & ((steps > 0).all(-1) | (steps < 0).all(-1))
        ).all()
    ):
        raise ValueError(f"{name} rows must be strictly monotonic with finite widths")


def _ascending(value: Tensor) -> tuple[Tensor, Tensor]:
    descending = value[..., :1] > value[..., -1:]
    return torch.where(descending, value.flip(-1), value).contiguous(), descending


def _align_grids(*grids: Tensor) -> tuple[Tensor, ...]:
    dims = torch.broadcast_shapes(*(grid.shape[:-1] for grid in grids))
    dtype = grids[0].dtype
    for grid in grids[1:]:
        if grid.device != grids[0].device:
            raise ValueError("all spectral grids must be on the same device")
        dtype = torch.promote_types(dtype, grid.dtype)
    if dtype in {torch.float16, torch.bfloat16}:
        dtype = torch.float32
    return tuple(grid.to(dtype=dtype).expand(*dims, grid.shape[-1]) for grid in grids)


def _guard_entries(batch: torch.Size, entries: int, limit: int | None) -> None:
    if limit is not None and (limit < 1 or math.prod(batch) * entries > limit):
        raise ValueError(
            "spectral plan exceeds max_entries, group by shared grid or plan smaller tiles"
        )


def _check_bin_kind(kind: str) -> None:
    if kind not in {"density", "integral"}:
        raise ValueError("bin kind must be 'density' or 'integral'")


def _take(values: Tensor, indices: Tensor) -> Tensor:
    return values.gather(-1, indices.expand(*values.shape[:-1], indices.shape[-1]))


def _scatter(values: Tensor, indices: Tensor, size: int) -> Tensor:
    dims = values.shape[:-1]
    return values.new_zeros((*dims, size)).scatter_add(
        -1, indices.expand(*dims, indices.shape[-1]), values
    )


@dataclass(frozen=True, slots=True)
class SpectralProjection:
    """Projected values, supported fractions, quality, and exact noise action.

    The boolean mask marks usable outputs. Values always contain the available
    contribution, with zero fill for absent input. Inverse variance is zero
    on unusable outputs. The covariance describes the returned values before
    any output masking.
    """

    values: Tensor
    coverage: Tensor
    mask: Tensor
    ivar: Tensor | None = None
    dq: Tensor | None = None
    covariance: SpectralCovariance | None = None


@dataclass(frozen=True, slots=True, eq=False)
class SpectralResponsePlan:
    """Reusable sparse linear map on the trailing axis, built by a plan factory.

    A shared plan applies to any leading data shape. Per-row plans broadcast
    their geometry to the data's leading shape. The data and returned values
    retain that shape in both directions. Broadcasting a common model over
    multiple rows can be done explicitly with ``expand``.
    """

    input_size: int
    output_size: int
    _source: Tensor = field(repr=False)
    _target: Tensor = field(repr=False)
    _coefficients: Tensor = field(repr=False)
    _coverage: Tensor = field(repr=False)
    _complete: Tensor = field(repr=False)

    @property
    def device(self) -> torch.device:
        """Device of the plan and its input tensors."""
        return self._coefficients.device

    @property
    def batch_shape(self) -> torch.Size:
        """Leading shape of the stored geometry, empty for a shared plan."""
        return self._source.shape[:-1]

    def _validate(self, value: Tensor, size: int) -> None:
        if value.ndim < 1 or value.shape[-1] != size or value.device != self.device:
            raise ValueError("values must have the plan's spectral length and device")
        if (
            torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
            != value.shape[:-1]
        ):
            raise ValueError("plan batch dimensions must broadcast to the value rows")

    def _action(
        self, value: Tensor, weight: Tensor, *, transpose: bool = False
    ) -> Tensor:
        source, target, size = self._source, self._target, self.output_size
        if transpose:
            source, target, size = target, source, self.input_size
        dtype = value.dtype
        working = value.float() if dtype in {torch.float16, torch.bfloat16} else value
        gathered = _take(working, source)
        weight = weight.to(dtype=working.real.dtype)
        contributions = torch.where(weight != 0, gathered, 0) * weight
        return _scatter(contributions, target, size).to(dtype=dtype)

    def apply(self, values: Tensor) -> Tensor:
        """Map trailing input channels with this fixed response."""
        self._validate(values, self.input_size)
        if not (values.is_floating_point() or values.is_complex()):
            raise TypeError("values must be floating or complex")
        return self._action(values, self._coefficients)

    def adjoint(self, values: Tensor) -> Tensor:
        """Apply the exact transpose, or Hermitian adjoint for complex values."""
        self._validate(values, self.output_size)
        if not (values.is_floating_point() or values.is_complex()):
            raise TypeError("values must be floating or complex")
        return self._action(values, self._coefficients, transpose=True)

    def apply_variance(self, variance: Tensor) -> Tensor:
        """Propagate the diagonal of independent input noise with squared weights."""
        self._validate(variance, self.input_size)
        _require_real_tensor(variance, "variance")
        return self._action(variance, self._coefficients.square())

    def apply_flags(self, dq: Tensor) -> Tensor:
        """Bitwise OR the flags of every channel that contributes to an output."""
        self._validate(dq, self.input_size)
        bits = torch.iinfo(dq.dtype).bits
        source = _take(dq.to(torch.int64), self._source)
        source = torch.where(self._coefficients != 0, source, 0)
        output = source.new_zeros((*dq.shape[:-1], self.output_size))
        for bit in range(bits):
            flag = -(1 << 63) if bit == 63 else 1 << bit
            found = (source & flag) != 0
            picked = _scatter(found.to(torch.int32), self._target, self.output_size) > 0
            output = output | (picked.to(torch.int64) * flag)
        return output.to(dtype=dq.dtype)

    def project(  # noqa: PLR0913
        self,
        values: Tensor,
        *,
        ivar: Tensor | None = None,
        mask: Tensor | None = None,
        dq: Tensor | None = None,
        coverage: _CoveragePolicy = "strict",
        covariance: _CovarianceAction | None = None,
    ) -> SpectralProjection:
        """Apply the response with validity, inverse variance, and data quality.

        Args:
            values: Real or complex samples on the plan's trailing input axis.
            ivar: Optional positive inverse variance, broadcastable to values.
            mask: Optional boolean usable-input mask, broadcastable to values.
            dq: Optional integer flags, broadcastable to values. Flags of
                rejected contributors are retained in the output OR.
            coverage: Require full unmasked support (``"strict"``), or accept
                any positive support (``"partial"``). Neither mode changes
                the normalization weights when samples are missing.
            covariance: Optional structured input covariance. Its propagated
                action is returned in place of a diagonal-noise approximation.

        Returns:
            Projected values with supported fractions, usable mask, and noise.
        """
        self._validate(values, self.input_size)
        if coverage not in {"strict", "partial"}:
            raise ValueError("coverage must be 'strict' or 'partial'")
        usable = torch.isfinite(values)
        if mask is not None:
            if mask.dtype != torch.bool or mask.device != self.device:
                raise ValueError("mask must be boolean and on the plan's device")
            usable = usable & mask.expand_as(values)
        variance = None
        if ivar is not None:
            _require_real_tensor(ivar, "ivar")
            if ivar.device != self.device:
                raise ValueError("ivar must be on the plan's device")
            ivar = ivar.expand_as(values)
            usable = usable & torch.isfinite(ivar) & (ivar > 0)
            if covariance is None:
                safe_ivar = torch.where(usable, ivar, 1)
                variance = safe_ivar.reciprocal()
                usable = usable & torch.isfinite(variance)
                variance = torch.where(usable, variance, 0)

        output = self.apply(torch.where(usable, values, 0))
        fractions = self._action(usable.to(self._coverage.dtype), self._coverage)
        fractions = fractions.clamp(0, 1)
        if coverage == "strict":
            rejected = ~_take(usable, self._source) & (self._coverage > 0)
            complete = self._complete & (
                _scatter(rejected.to(torch.int32), self._target, self.output_size) == 0
            )
            fractions = torch.where(complete, 1, fractions)
            valid = complete
        else:
            valid = fractions > 0
        cov = None
        inverse_variance = None
        if covariance is not None:
            cov = SpectralCovariance(self, _RestrictedCovariance(covariance, usable))
        elif variance is not None:
            cov = SpectralCovariance(self, variance)
            diag = self.apply_variance(variance)
            known = valid & torch.isfinite(diag) & (diag > 0)
            inverse_variance = torch.where(
                known, torch.where(known, diag, 1).reciprocal(), 0
            )
        flags = self.apply_flags(dq.expand_as(values)) if dq is not None else None
        return SpectralProjection(
            output, fractions, valid, inverse_variance, flags, cov
        )


@dataclass(frozen=True, slots=True, eq=False)
class SpectralCovariance:
    """Matrix-free propagated covariance, ``A C Aᴴ``.

    Supply independent input variances as a tensor, or a covariance action on
    the input grid. The diagonal is directly available for independent noise.
    """

    response: SpectralResponsePlan
    source: Tensor | _CovarianceAction

    def apply_covariance(self, values: Tensor) -> Tensor:
        """Apply the full output covariance without materializing a matrix."""
        pullback = self.response.adjoint(values)
        if isinstance(self.source, Tensor):
            weighted = pullback * self.source.expand_as(pullback)
        else:
            weighted = self.source.apply_covariance(pullback)
        return self.response.apply(weighted)

    def diagonal(self) -> Tensor:
        """Return the output variance diagonal for independent input noise."""
        if not isinstance(self.source, Tensor):
            raise TypeError("diagonal needs explicit independent input variances")
        dims = torch.broadcast_shapes(self.source.shape[:-1], self.response.batch_shape)
        return self.response.apply_variance(
            self.source.expand(*dims, self.response.input_size)
        )


def plan_spectral_rebin(
    input_edges: Tensor,
    output_edges: Tensor,
    *,
    input_kind: _BinKind = "density",
    output_kind: _BinKind = "density",
    output_edges_in_input: Tensor | None = None,
    max_entries: int | None = _DEFAULT_ENTRIES,
) -> SpectralResponsePlan:
    """Plan conservative overlap for monotonic spectral bin edges.

    Integrate a piecewise-constant density in the input coordinate. When the
    output uses a different coordinate, supply its edges pulled back to the
    input coordinate. Normalization uses the actual width in each coordinate
    and coverage uses the pullback width. Ascending and descending rows are
    supported independently, including decreasing coordinate transforms.

    Args:
        input_edges: Tensor with shape ``(..., n_input + 1)``.
        output_edges: Tensor with shape ``(..., n_output + 1)``.
        input_kind: Each input is a density or a bin integral.
        output_kind: Return the average density or the integral in each bin.
        output_edges_in_input: Output edges expressed in the input coordinate,
            in the same channel order as ``output_edges``.
        max_entries: Bound the size of the overlap plan, or ``None`` for no cap.

    Returns:
        A reusable plan whose storage scales with grid length, including
        broadcastable per-row grids.

    Examples:
        >>> import torch
        >>> from torchsky.spectral_response import plan_spectral_rebin
        >>> plan = plan_spectral_rebin(torch.tensor([0., 1., 2.]), torch.tensor([0., 2.]))
        >>> plan.apply(torch.tensor([1., 3.])).tolist()
        [2.0]
    """
    _check_bin_kind(input_kind)
    _check_bin_kind(output_kind)
    pulled_back = (
        output_edges if output_edges_in_input is None else output_edges_in_input
    )
    _check_grid(input_edges, "input_edges", min_length=2)
    _check_grid(output_edges, "output_edges", min_length=2)
    if output_edges_in_input is not None:
        _check_grid(pulled_back, "output_edges_in_input", min_length=2)
        if pulled_back.shape[-1] != output_edges.shape[-1]:
            raise ValueError("output and pulled-back edges must have the same length")
    input_edges, output_edges, pulled_back = _align_grids(
        input_edges, output_edges, pulled_back
    )
    source, reverse_source = _ascending(input_edges)
    target, reverse_target = _ascending(pulled_back)
    n_in, n_out = source.shape[-1] - 1, target.shape[-1] - 1
    _guard_entries(source.shape[:-1], n_in + n_out + 1, max_entries)

    low = torch.maximum(source[..., :1], target[..., :1])
    high = torch.minimum(source[..., -1:], target[..., -1:])
    boundaries = torch.cat((source, target), dim=-1).clamp(min=low, max=high)
    boundaries, order = torch.sort(boundaries, dim=-1)
    # Edges that differ by rounding are the same edge.
    rounding = (
        8 * torch.finfo(source.dtype).eps * source.abs().amax(dim=-1, keepdim=True)
    )
    overlap = boundaries.diff(dim=-1)
    # The input edges up to the start of a piece tell its input bin, the others its
    # output bin. Pieces without a width may take any.
    passed = (order[..., :-1] <= n_in).cumsum(-1)
    place = torch.arange(n_in + n_out + 1, device=source.device)
    i = (passed - 1).clamp(0, n_in - 1)
    j = (place - passed).clamp(0, n_out - 1)

    target_widths = target.diff(dim=-1)
    covered = torch.where(overlap > rounding, overlap, 0)
    fraction = covered / target_widths.gather(-1, j)
    coeff = overlap
    if input_kind == "integral":
        coeff = coeff / source.diff(dim=-1).gather(-1, i)
    i = torch.where(reverse_source, (n_in - 1) - i, i)
    j = torch.where(reverse_target, (n_out - 1) - j, j)
    if output_kind == "density":
        coeff = coeff / output_edges.diff(dim=-1).abs().gather(-1, j)

    complete = (target[..., :-1] >= source[..., :1] - rounding) & (
        target[..., 1:] <= source[..., -1:] + rounding
    )
    complete = torch.where(reverse_target, complete.flip(-1), complete)
    return SpectralResponsePlan(n_in, n_out, i, j, coeff, fraction, complete)


def plan_spectral_interpolation(
    input_centers: Tensor,
    output_centers: Tensor,
    *,
    extrapolation: Literal["invalid", "edge"] = "invalid",
    max_entries: int | None = _DEFAULT_ENTRIES,
) -> SpectralResponsePlan:
    """Plan pointwise linear interpolation for monotonic input centers.

    Output points can appear in any order. ``"edge"`` evaluates the nearest
    endpoint outside support. The coverage there is zero in both modes.
    """
    _check_grid(input_centers, "input_centers", min_length=1)
    _require_real_tensor(output_centers, "output_centers")
    if output_centers.ndim < 1 or not bool(torch.isfinite(output_centers).all()):
        raise ValueError(
            "output_centers must have a sample axis and finite coordinates"
        )
    if extrapolation not in {"invalid", "edge"}:
        raise ValueError("extrapolation must be 'invalid' or 'edge'")
    source, target = _align_grids(input_centers, output_centers)
    source, reverse = _ascending(source)
    n_in, n_out = source.shape[-1], target.shape[-1]
    _guard_entries(source.shape[:-1], 2 * n_out, max_entries)
    inside = (target >= source[..., :1]) & (target <= source[..., -1:])
    clipped = target.clamp(min=source[..., :1], max=source[..., -1:]).contiguous()
    hi = torch.searchsorted(source, clipped).clamp(1, n_in - 1)
    if n_in == 1:
        lo = hi
        right = torch.zeros_like(clipped)
    else:
        lo = hi - 1
        left_coord = source.gather(-1, lo)
        right = (clipped - left_coord) / (source.gather(-1, hi) - left_coord)
    indices = torch.cat((lo, hi), dim=-1)
    indices = torch.where(reverse, (n_in - 1) - indices, indices)
    targets = torch.arange(n_out, device=source.device).repeat(2).expand_as(indices)
    coeff = torch.cat((1 - right, right), dim=-1)
    fraction = coeff * torch.cat((inside, inside), dim=-1)
    if extrapolation == "invalid":
        coeff = fraction
    return SpectralResponsePlan(n_in, n_out, indices, targets, coeff, fraction, inside)


def plan_spectral_lsf(
    kernel: Tensor,
    *,
    n_bins: int,
    offsets: Tensor | None = None,
    varying: bool = False,
    normalize: bool = True,
    max_entries: int | None = _DEFAULT_ENTRIES,
) -> SpectralResponsePlan:
    """Plan a stationary kernel or per-channel banded spectral response.

    Each output channel ``j`` sums inputs at ``j + offsets``. Supply
    ``(..., taps)`` for stationary kernels and ``(..., n_bins, taps)`` for
    per-channel kernels. Offsets default to symmetric integer tap locations
    for odd tap counts. Missing taps at a boundary have zero support. With
    ``normalize=False`` coefficients retain their supplied scale, which is
    useful for calibrated resolution matrices. An all-zero unnormalized row
    has zero coverage and produces an unusable output sample.
    """
    _require_real_tensor(kernel, "kernel")
    if n_bins <= 0 or kernel.ndim < (2 if varying else 1) or kernel.shape[-1] == 0:
        raise ValueError("LSF requires positive channel and tap counts")
    if varying and kernel.shape[-2] != n_bins:
        raise ValueError("a varying kernel requires one row per channel")
    n_taps = kernel.shape[-1]
    if offsets is None:
        if n_taps % 2 == 0:
            raise ValueError("even-length kernels require explicit offsets")
        offsets = torch.arange(n_taps, device=kernel.device) - n_taps // 2
    elif (
        offsets.shape != (n_taps,)
        or offsets.device != kernel.device
        or offsets.dtype not in {torch.int32, torch.int64}
        or offsets.unique().numel() != n_taps
    ):
        raise ValueError("offsets must be distinct integers on the kernel device")
    if kernel.dtype in {torch.float16, torch.bfloat16}:
        kernel = kernel.float()
    magnitude = kernel.abs().sum(-1, keepdim=True)
    if not bool(torch.isfinite(magnitude).all()):
        raise ValueError("each kernel row must have finite total magnitude")
    fraction = kernel.abs() / torch.where(magnitude > 0, magnitude, 1)
    if normalize:
        signed_sum = kernel.sum(-1, keepdim=True)
        if not bool((signed_sum != 0).all()):
            raise ValueError("normalizing an LSF requires nonzero row sums")
        kernel = kernel / signed_sum

    batch = kernel.shape[: -2 if varying else -1]
    _guard_entries(batch, n_bins * n_taps, max_entries)
    channel = torch.arange(n_bins, device=kernel.device)[:, None]
    input_index = channel + offsets
    support = (input_index >= 0) & (input_index < n_bins)
    if not varying:
        kernel, fraction = kernel.unsqueeze(-2), fraction.unsqueeze(-2)
    complete = (support | (fraction == 0)).all(-1) & (fraction > 0).any(-1)
    coeff = torch.where(support, kernel, 0)
    fraction = torch.where(support, fraction, 0)
    source = input_index.clamp(0, n_bins - 1).expand_as(coeff).flatten(-2)
    target = channel.expand_as(coeff).flatten(-2)
    return SpectralResponsePlan(
        n_bins,
        n_bins,
        source,
        target,
        coeff.flatten(-2),
        fraction.flatten(-2),
        complete,
    )


__all__ = [
    "SpectralCovariance",
    "SpectralProjection",
    "SpectralResponsePlan",
    "plan_spectral_interpolation",
    "plan_spectral_lsf",
    "plan_spectral_rebin",
]
