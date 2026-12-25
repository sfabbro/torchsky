"""Image-plane resampling kernels and WCS pixel-map inference helpers."""

from __future__ import annotations

import math
from typing import overload

import torch
import torch.nn.functional as F
from torch import Tensor

from ..._native import cpp as _cpp
from ...wcs import WCS
from .config import MapResamplingKernel
from .geometry_drizzle import _padded_tile_length
from ..box_overlap import EDGE_TOLERANCE, nearest_pixel
from .execution import wcs_has_distortion
from ...device import _to


def sinc(x: Tensor) -> Tensor:
    pix = torch.pi * x
    small = torch.abs(x) < 1e-6
    # Safe denominator: ``torch.where`` evaluates both branches in backward, so the
    # unselected 0/0 would otherwise inject NaN into the gradient at x == 0.
    safe = torch.where(small, torch.ones_like(pix), pix)
    return torch.where(small, 1.0 - pix * pix / 6.0, torch.sin(safe) / safe)


def lanczos_weight(x: Tensor, *, a: int) -> Tensor:
    x = torch.abs(x)
    weight = sinc(x) * sinc(x / float(a))
    return torch.where(x < float(a), weight, torch.zeros_like(weight))


def keys_cubic_weight(x: Tensor, *, b: float, c: float) -> Tensor:
    ax = torch.abs(x)
    near = (
        ((12.0 - 9.0 * b - 6.0 * c) * ax + (-18.0 + 12.0 * b + 6.0 * c)) * ax * ax
        + (6.0 - 2.0 * b)
    ) / 6.0
    # The outer piece has a double root at 2: in powers of the distance to it no terms
    # cancel.
    rest = 2.0 - ax
    far = rest * rest * ((b + 6.0 * c) * rest - 6.0 * c) / 6.0
    return torch.where(
        ax < 1.0,
        near,
        torch.where(ax < 2.0, far, torch.zeros_like(ax)),
    )


_CUSTOM_LANCZOS_KERNELS = frozenset({"lanczos2", "lanczos3", "lanczos4", "lanczos5"})
_CUSTOM_SEPARABLE_KERNELS = frozenset(
    {
        "lanczos2",
        "lanczos3",
        "lanczos4",
        "lanczos5",
        "mitchell_netravali",
        "catmull_rom",
    }
)


def kernel_support(kernel: MapResamplingKernel) -> int:
    if kernel == "lanczos2":
        return 2
    if kernel == "lanczos3":
        return 3
    if kernel == "lanczos4":
        return 4
    if kernel == "lanczos5":
        return 5
    if kernel in {"mitchell_netravali", "catmull_rom"}:
        return 2
    raise ValueError(f"custom support is undefined for kernel {kernel!r}")


def kernel_weight(kernel: MapResamplingKernel, x: Tensor) -> Tensor:
    if kernel == "lanczos2":
        return lanczos_weight(x, a=2)
    if kernel == "lanczos3":
        return lanczos_weight(x, a=3)
    if kernel == "lanczos4":
        return lanczos_weight(x, a=4)
    if kernel == "lanczos5":
        return lanczos_weight(x, a=5)
    if kernel == "mitchell_netravali":
        return keys_cubic_weight(x, b=1.0 / 3.0, c=1.0 / 3.0)
    if kernel == "catmull_rom":
        return keys_cubic_weight(x, b=0.0, c=0.5)
    raise ValueError(f"custom weight is undefined for kernel {kernel!r}")


def _normalize_lanczos_coefficients(coefficients: Tensor, dim: int = -1) -> Tensor:
    total = coefficients.sum(dim=dim, keepdim=True)
    safe_total = torch.where(
        torch.abs(total) > torch.finfo(coefficients.dtype).eps,
        total,
        torch.ones_like(total),
    )
    return coefficients / safe_total


def _samples_separably(
    image: Tensor, x_src: Tensor, y_src: Tensor, kernel: MapResamplingKernel
) -> bool:
    """Whether ``kernel`` runs on the separable sampler instead of ``grid_sample``.

    ``grid_sample`` takes normalised coordinates in the image's precision, which moves
    the samples of a float32 image by up to 1e-7 of its width. Bilinear and bicubic
    sampling therefore use the native sampler where it runs. It also rounds halves to
    even in nearest-pixel sampling, see :func:`nearest_pixel`.
    """
    return (
        kernel == "nearest"
        or kernel in _CUSTOM_SEPARABLE_KERNELS
        or _native_kernel(image, None, x_src, y_src, kernel) is not None
    )


def custom_separable_sample(
    image: Tensor,
    *,
    x_src: Tensor,
    y_src: Tensor,
    kernel: MapResamplingKernel,
) -> Tensor:
    if image.ndim not in {2, 3, 4}:
        raise ValueError(
            "custom separable sampling expects [H,W], [C,H,W], or [B,C,H,W]"
        )
    if not image.is_floating_point():
        raise TypeError("custom separable sampling requires a floating image")
    if x_src.shape != y_src.shape or x_src.ndim not in {2, 3}:
        raise ValueError("x_src and y_src must be matching [Hq,Wq] or [B,Hq,Wq]")
    if x_src.device != image.device or y_src.device != image.device:
        raise ValueError("image, x_src, and y_src must be on the same device")
    if not x_src.is_floating_point() or not y_src.is_floating_point():
        raise TypeError("x_src and y_src must be floating tensors")

    original_ndim = image.ndim
    coordinate_batch = x_src.ndim == 3
    if image.ndim == 2:
        work = image.unsqueeze(0).unsqueeze(0)
    elif image.ndim == 3:
        work = image.unsqueeze(0)
    else:
        work = image
    x_batch = x_src.unsqueeze(0) if x_src.ndim == 2 else x_src
    y_batch = y_src.unsqueeze(0) if y_src.ndim == 2 else y_src
    if work.shape[0] == 1 and x_batch.shape[0] > 1:
        work = work.expand(x_batch.shape[0], *work.shape[1:])
    elif x_batch.shape[0] == 1 and work.shape[0] > 1:
        x_batch = x_batch.expand(work.shape[0], *x_batch.shape[1:])
        y_batch = y_batch.expand(work.shape[0], *y_batch.shape[1:])
    elif work.shape[0] != x_batch.shape[0]:
        raise ValueError("image and coordinate batch dimensions must match")

    spatial = tuple(x_batch.shape[1:])
    sampled, _ = _separable_sample_chunked(
        work,
        None,
        x_batch.reshape(x_batch.shape[0], -1),
        y_batch.reshape(y_batch.shape[0], -1),
        kernel=kernel,
        # Checked once inside the (eager) tile driver, outside any compiled graph.
        require_finite=kernel in _CUSTOM_SEPARABLE_KERNELS,
        chunk_size=None,
    )
    out = sampled.reshape(work.shape[0], work.shape[1], *spatial)
    if kernel not in _CUSTOM_SEPARABLE_KERNELS:
        # As in grid_sample, which has no check: no position, no value.
        known = _native_kernel(None, None, x_batch, y_batch, kernel) is not None
        if not (known and _all_finite(x_batch, y_batch)):
            lost = ~(torch.isfinite(x_batch) & torch.isfinite(y_batch))
            out = out.masked_fill(lost.unsqueeze(1), torch.nan)
    if original_ndim < 4 and not coordinate_batch:
        out = out.squeeze(0)
        return out.squeeze(0) if original_ndim == 2 else out
    return out.squeeze(1) if original_ndim == 2 else out


def supports_fused_variance(kernel: MapResamplingKernel) -> bool:
    """Whether :func:`sample_separable_with_variance` implements ``kernel``."""
    return kernel in _CUSTOM_SEPARABLE_KERNELS


def sample_separable_with_variance(
    image: Tensor,
    *,
    x_src: Tensor,
    y_src: Tensor,
    kernel: MapResamplingKernel,
    source_variance: Tensor | None = None,
    chunk_size: int | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Sample channels and (optionally) diagonal variance in one fused pass.

    ``image`` is ``[C,H,W]`` with ``[Hq,Wq]`` coordinates, or ``[B,C,H,W]`` /
    ``[C,H,W]`` with ``[B,Hq,Wq]`` coordinates, as in
    :func:`custom_separable_sample`; the sampled channels equal it to float
    rounding (the extra variance column can change vectorized FMA rounding).
    ``source_variance`` is a ``[H,W]`` map of independent source variances; the
    returned variance is ``sum(coefficient**2 * source_variance)`` over the tap
    footprint with the same shape as ``x_src`` (no validity mask is applied;
    callers zero invalid samples afterwards, which equals zeroing their
    coefficients). The axis coefficients and tap indices are computed once and
    shared, and the sample dimension is processed in chunks of bounded working
    set (``chunk_size`` samples; derived from the tap/channel count by default).
    """
    if kernel not in _CUSTOM_SEPARABLE_KERNELS:
        raise ValueError(f"fused separable sampling does not support {kernel!r}")
    if image.ndim not in {3, 4} or not image.is_floating_point():
        raise ValueError("fused sampling expects floating [C,H,W] or [B,C,H,W] input")
    if x_src.shape != y_src.shape or x_src.ndim not in {2, 3}:
        raise ValueError("x_src and y_src must be matching [Hq,Wq] or [B,Hq,Wq]")
    if x_src.device != image.device or y_src.device != image.device:
        raise ValueError("image, x_src, and y_src must be on the same device")
    if not x_src.is_floating_point() or not y_src.is_floating_point():
        raise TypeError("x_src and y_src must be floating tensors")
    work = image.unsqueeze(0) if image.ndim == 3 else image
    x_batch = x_src.unsqueeze(0) if x_src.ndim == 2 else x_src
    y_batch = y_src.unsqueeze(0) if y_src.ndim == 2 else y_src
    if work.shape[0] == 1 and x_batch.shape[0] > 1:
        work = work.expand(x_batch.shape[0], *work.shape[1:])
    elif x_batch.shape[0] == 1 and work.shape[0] > 1:
        x_batch = x_batch.expand(work.shape[0], *x_batch.shape[1:])
        y_batch = y_batch.expand(work.shape[0], *y_batch.shape[1:])
    elif work.shape[0] != x_batch.shape[0]:
        raise ValueError("image and coordinate batch dimensions must match")
    if source_variance is not None and (
        source_variance.shape != work.shape[-2:]
        or source_variance.device != image.device
        or not source_variance.is_floating_point()
    ):
        raise ValueError(
            "source_variance must be a floating [H,W] tensor on the device"
        )
    if source_variance is not None and (
        bool((source_variance < 0.0).any())
        or not bool(torch.isfinite(source_variance).all())
    ):
        raise ValueError("source_variance must be finite and non-negative")
    spatial = tuple(x_batch.shape[1:])
    sampled, variance = _separable_sample_chunked(
        work,
        source_variance,
        x_batch.reshape(x_batch.shape[0], -1),
        y_batch.reshape(y_batch.shape[0], -1),
        kernel=kernel,
        require_finite=True,
        chunk_size=chunk_size,
    )
    sampled = sampled.reshape(work.shape[0], work.shape[1], *spatial)
    if variance is not None:
        variance = variance.reshape(work.shape[0], *spatial)
    if x_src.ndim == 2:
        sampled = sampled.squeeze(0)
        variance = variance.squeeze(0) if variance is not None else None
    return sampled, variance


def sample_image_plane(
    image: Tensor,
    *,
    x_src: Tensor,
    y_src: Tensor,
    grid: Tensor,
    kernel: MapResamplingKernel,
) -> Tensor:
    if image.ndim != 2 or not image.is_floating_point():
        raise ValueError("image-plane sampling expects a floating 2D image")
    if _samples_separably(image, x_src, y_src, kernel):
        return custom_separable_sample(
            image,
            x_src=x_src,
            y_src=y_src,
            kernel=kernel,
        )
    return (
        F.grid_sample(
            image.unsqueeze(0).unsqueeze(0),
            _to(grid, device=image.device, dtype=image.dtype).unsqueeze(0),
            mode=kernel,
            padding_mode="zeros",
            align_corners=True,
        )
        .squeeze(0)
        .squeeze(0)
    )


def sample_image_plane_channels(
    image: Tensor,
    *,
    x_src: Tensor,
    y_src: Tensor,
    grid: Tensor,
    kernel: MapResamplingKernel,
) -> Tensor:
    if image.ndim != 3 or not image.is_floating_point():
        raise ValueError("channel sampling expects floating [C, H, W] input")
    if _samples_separably(image, x_src, y_src, kernel):
        return custom_separable_sample(
            image,
            x_src=x_src,
            y_src=y_src,
            kernel=kernel,
        )
    return F.grid_sample(
        image.unsqueeze(0),
        _to(grid, device=image.device, dtype=image.dtype).unsqueeze(0),
        mode=kernel,
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)


def sample_image_plane_batched(
    image: Tensor,
    *,
    x_src: Tensor,
    y_src: Tensor,
    grid: Tensor,
    kernel: MapResamplingKernel,
) -> Tensor:
    if image.ndim != 2:
        raise ValueError("batched image-plane sampling expects [H,W] input")
    sampled = sample_image_plane_batched_channels(
        image.unsqueeze(0),
        x_src=x_src,
        y_src=y_src,
        grid=grid,
        kernel=kernel,
    )
    return sampled.squeeze(0) if x_src.ndim == 2 else sampled.squeeze(1)


def sample_image_plane_batched_channels(
    image: Tensor,
    *,
    x_src: Tensor,
    y_src: Tensor,
    grid: Tensor,
    kernel: MapResamplingKernel,
) -> Tensor:
    """Sample batched image channels at source-plane coordinates."""
    if image.ndim not in {3, 4} or not image.is_floating_point():
        raise ValueError(
            "batched channel sampling expects floating [C,H,W] or [B,C,H,W] input"
        )
    if x_src.shape != y_src.shape or x_src.ndim not in {2, 3}:
        raise ValueError("x_src and y_src must be matching [Hq,Wq] or [B,Hq,Wq]")
    if x_src.device != image.device or y_src.device != image.device:
        raise ValueError("image, x_src, and y_src must be on the same device")
    grid_expected = (*x_src.shape, 2)
    if tuple(grid.shape) != grid_expected:
        raise ValueError(
            f"grid must have shape {grid_expected}, got {tuple(grid.shape)}"
        )
    if grid.device != image.device:
        raise ValueError("image and grid must be on the same device")
    if x_src.ndim == 2 and image.ndim == 3:
        return sample_image_plane_channels(
            image,
            x_src=x_src,
            y_src=y_src,
            grid=grid,
            kernel=kernel,
        )
    if _samples_separably(image, x_src, y_src, kernel):
        return custom_separable_sample(
            image,
            x_src=x_src,
            y_src=y_src,
            kernel=kernel,
        )

    image_b = image.unsqueeze(0) if image.ndim == 3 else image
    grid_b = grid.unsqueeze(0) if grid.ndim == 3 else grid
    if image_b.shape[0] == 1 and grid_b.shape[0] > 1:
        image_b = image_b.expand(grid_b.shape[0], *image_b.shape[1:])
    elif grid_b.shape[0] == 1 and image_b.shape[0] > 1:
        grid_b = grid_b.expand(image_b.shape[0], *grid_b.shape[1:])
    elif image_b.shape[0] != grid_b.shape[0]:
        raise ValueError("image and grid batch dimensions must match")
    sampled = F.grid_sample(
        image_b,
        grid_b.to(dtype=image.dtype),
        mode=kernel,
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled.squeeze(0) if image.ndim == 3 and x_src.ndim == 2 else sampled


def _axis_interpolation_coefficients(
    coordinate: Tensor,
    *,
    size: int,
    kernel: MapResamplingKernel,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Per-axis tap indices and coefficients, tap-major: both are ``[T, *coord]``.

    Out-of-range taps and non-finite coordinates get zero coefficients; indices
    are clamped into ``[0, size)`` so they can be gathered safely. Lanczos
    coefficients are normalised over the full ``T``-tap window before masking.
    The distances to the taps are taken in the coordinate's own precision, and only
    then given ``dtype`` (default: the coordinate's), so a float32 image is not
    sampled at coordinates rounded to float32.
    """
    dtype = coordinate.dtype if dtype is None else dtype
    finite = torch.isfinite(coordinate)
    safe_coordinate = torch.where(finite, coordinate, torch.zeros_like(coordinate))
    tap_shape = (-1,) + (1,) * coordinate.ndim
    if kernel == "nearest":
        indices = nearest_pixel(safe_coordinate).to(dtype=torch.int64).unsqueeze(0)
        coefficients = torch.ones_like(safe_coordinate, dtype=dtype).unsqueeze(0)
    else:
        if kernel == "bilinear":
            first, count = 0, 2
        elif kernel == "bicubic":
            first, count = -1, 4
        elif kernel in _CUSTOM_SEPARABLE_KERNELS:
            first, count = 1 - kernel_support(kernel), 2 * kernel_support(kernel)
        else:
            raise ValueError(
                f"diagonal variance coefficients are unavailable for kernel {kernel!r}"
            )
        offsets = torch.arange(
            first, first + count, device=coordinate.device, dtype=torch.int64
        ).view(tap_shape)
        indices = torch.floor(safe_coordinate).to(dtype=torch.int64).unsqueeze(0)
        indices = indices + offsets
        delta = safe_coordinate.unsqueeze(0) - indices.to(dtype=coordinate.dtype)
        delta = delta.to(dtype=dtype)
        if kernel == "bilinear":
            coefficients = 1.0 - torch.abs(delta)
        elif kernel == "bicubic":
            coefficients = keys_cubic_weight(delta, b=0.0, c=0.75)
        else:
            coefficients = kernel_weight(kernel, delta)
            if kernel in _CUSTOM_LANCZOS_KERNELS:
                coefficients = _normalize_lanczos_coefficients(coefficients, dim=0)
    valid = finite.unsqueeze(0) & (indices >= 0) & (indices < int(size))
    return indices.clamp(0, int(size) - 1), coefficients * valid.to(
        dtype=coefficients.dtype
    )


# Working-set budget (bytes) for one chunk of the separable sampler. Peak memory
# is O(chunk * taps * channels) instead of O(N * taps^2 * channels). Throughput
# is flat for chunks of 2^14..2^18 samples on CPU (1M-sample chunks are ~3x
# slower from cache/memory pressure); the default sits in that plateau.
_SEPARABLE_WORKING_SET_BYTES = 48 * 1024 * 1024
_SEPARABLE_MIN_CHUNK = 1 << 12
_SEPARABLE_MAX_CHUNK = 1 << 20


def _axis_tap_count(kernel: MapResamplingKernel) -> int:
    if kernel == "nearest":
        return 1
    if kernel == "bilinear":
        return 2
    if kernel == "bicubic":
        return 4
    return 2 * kernel_support(kernel)


_IN_BOUNDS_SUM_KERNELS = frozenset(
    {"nearest", "bilinear", "bicubic"} | _CUSTOM_SEPARABLE_KERNELS
)


def supports_in_bounds_kernel_sum(kernel: MapResamplingKernel) -> bool:
    """Whether :func:`in_bounds_kernel_sum` has explicit taps for ``kernel``."""
    return kernel in _IN_BOUNDS_SUM_KERNELS


def _axis_in_bounds_sum(
    coordinate: Tensor, *, size: int, kernel: MapResamplingKernel
) -> Tensor:
    if kernel == "nearest":
        index = nearest_pixel(coordinate)
        inside = torch.isfinite(index) & (index >= 0.0) & (index <= float(size - 1))
        return inside.to(dtype=coordinate.dtype)
    if kernel == "bilinear":
        first, count = 0, 2
    elif kernel == "bicubic":
        first, count = -1, 4
    else:
        first, count = 1 - kernel_support(kernel), 2 * kernel_support(kernel)
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return _axis_tap_sum(coordinate, size, kernel, first, count)
    # The sum is one, with a zero derivative, wherever every tap is inside: only the
    # samples near an edge need their taps.
    low = float(-first)
    high = float(size - first - count + 1)
    edge = torch.nonzero(~((coordinate >= low) & (coordinate < high)), as_tuple=True)
    result = torch.ones_like(coordinate)
    if edge[0].numel() == 0:
        return result
    return result.index_put(
        edge, _axis_tap_sum(coordinate[edge], size, kernel, first, count)
    )


def _axis_tap_sum(
    coordinate: Tensor, size: int, kernel: MapResamplingKernel, first: int, count: int
) -> Tensor:
    # One tap at a time keeps the working set O(N) instead of O(N * taps).
    finite = torch.isfinite(coordinate)
    safe = torch.where(finite, coordinate, torch.zeros_like(coordinate))
    base = torch.floor(safe)
    inside = torch.zeros_like(safe)
    total = torch.zeros_like(safe)
    for offset in range(first, first + count):
        index = base + float(offset)
        delta = safe - index
        if kernel == "bilinear":
            coefficient = 1.0 - torch.abs(delta)
        elif kernel == "bicubic":
            coefficient = keys_cubic_weight(delta, b=0.0, c=0.75)
        else:
            coefficient = kernel_weight(kernel, delta)
        total = total + coefficient
        in_range = (index >= 0.0) & (index <= float(size - 1))
        inside = inside + torch.where(in_range, coefficient, torch.zeros_like(delta))
    if kernel in _CUSTOM_LANCZOS_KERNELS:
        # Same full-window normalisation as _axis_interpolation_coefficients.
        safe_total = torch.where(
            torch.abs(total) > torch.finfo(total.dtype).eps,
            total,
            torch.ones_like(total),
        )
        inside = inside / safe_total
    return torch.where(finite, inside, torch.zeros_like(inside))


def in_bounds_kernel_sum(
    x_src: Tensor,
    y_src: Tensor,
    *,
    height: int,
    width: int,
    kernel: MapResamplingKernel,
) -> Tensor:
    """Sum of a sample's interpolation coefficients over taps inside the image.

    The samplers zero taps that fall outside ``[0, width) x [0, height)``, so
    near an edge the coefficients of a sample no longer sum to one (for a
    negative-lobe kernel such as Lanczos the sum can exceed one). Dividing the
    sampled planes by this sum renormalises the truncated kernel. For separable
    kernels the 2-D sum is the product of the per-axis sums. The result has the
    shape of ``x_src``; it is exactly one for samples whose taps are all inside.
    """
    if kernel not in _IN_BOUNDS_SUM_KERNELS:
        raise ValueError(f"in-bounds kernel sum is undefined for kernel {kernel!r}")
    if x_src.shape != y_src.shape:
        raise ValueError("x_src and y_src must have matching shapes")
    sx = _axis_in_bounds_sum(x_src, size=int(width), kernel=kernel)
    sy = _axis_in_bounds_sum(y_src, size=int(height), kernel=kernel)
    return sx * sy


def _separable_chunk_size(taps: int, columns: int, itemsize: int) -> int:
    per_sample = (
        itemsize
        * (2 * taps * columns + 8 * taps)  # gathered rows + products, coefficients
        + 8 * 3 * taps  # int64 tap indices (x, row base, flat)
    )
    chunk = _SEPARABLE_WORKING_SET_BYTES // max(per_sample, 1)
    return int(max(_SEPARABLE_MIN_CHUNK, min(_SEPARABLE_MAX_CHUNK, chunk)))


def _column_weights(coefficients: Tensor, channels: int, with_variance: bool) -> Tensor:
    """Tap weights per table column: ``w`` for channels, ``w**2`` for variance."""
    weights = coefficients.unsqueeze(-1)
    if not with_variance:
        return weights
    return torch.cat(
        [weights.expand(*weights.shape[:-1], channels), weights * weights], dim=-1
    )


@overload
def _separable_sample_chunked(
    planes: Tensor,
    variance: Tensor | None,
    x: Tensor,
    y: Tensor,
    *,
    kernel: MapResamplingKernel,
    require_finite: bool,
    chunk_size: int | None,
) -> tuple[Tensor, Tensor | None]: ...
@overload
def _separable_sample_chunked(
    planes: None,
    variance: Tensor | None,
    x: Tensor,
    y: Tensor,
    *,
    kernel: MapResamplingKernel,
    require_finite: bool,
    chunk_size: int | None,
) -> tuple[None, Tensor | None]: ...
def _separable_sample_chunked(
    planes: Tensor | None,
    variance: Tensor | None,
    x: Tensor,
    y: Tensor,
    *,
    kernel: MapResamplingKernel,
    require_finite: bool,
    chunk_size: int | None,
) -> tuple[Tensor | None, Tensor | None]:
    """Separable-kernel sampling of channels and diagonal variance, chunked.

    ``planes`` is ``[B,C,H,W]`` (``B`` may be an expanded view), ``variance`` an
    ``[H,W]`` independent-variance map, ``x``/``y`` are ``[B,N]`` pixel
    coordinates. Per chunk the axis tap indices and coefficients are computed
    once (``T`` values per axis, not ``T*T``); source channels and variance are
    gathered together as one channels-last row per tap and combined in two
    separable stages (columns within a row, then rows), with squared axis
    coefficients applied to the variance column. The result of every sample is
    the same sum over the ``T x T`` footprint as the dense formulation, with the
    normalisation and out-of-bounds masking of ``_axis_interpolation_coefficients``.
    Returns ``(sampled [B,C,N] | None, variance [B,N] | None)``.

    The chunk loop runs eagerly (it is skipped by ``torch.compile``); each chunk
    is one call of the fixed-shape :func:`_separable_sample_tile`, which Dynamo
    compiles once and reuses instead of unrolling the loop. Under compilation the
    last chunk is zero-padded to the common tile length (see
    :func:`_padded_tile_length`), and a single-chunk call is traced inline with
    the surrounding operations; eager calls are not padded.
    """
    if planes is None and variance is None:
        raise ValueError("nothing to sample")
    chunk = _separable_chunk(planes, variance, kernel, chunk_size)
    compiling = torch.compiler.is_compiling()
    if compiling and int(x.shape[0]) == 1 and int(x.shape[1]) <= chunk:
        if require_finite:
            _check_finite_coordinates(x, y)
        reference = planes if planes is not None else variance
        assert reference is not None
        channels = 0 if planes is None else int(planes.shape[1])
        acc = _separable_sample_tile(
            _separable_table(
                None if planes is None else planes[0],
                None if variance is None else variance.to(dtype=reference.dtype),
            ),
            x[0],
            y[0],
            width=int(reference.shape[-1]),
            height=int(reference.shape[-2]),
            kernel=kernel,
            channels=channels,
            with_variance=variance is not None,
        )
        return (
            None if planes is None else acc[:, :channels].t().unsqueeze(0),
            None if variance is None else acc[:, channels].unsqueeze(0),
        )
    return _separable_sample_tiles(
        planes,
        variance,
        x,
        y,
        kernel=kernel,
        require_finite=require_finite,
        chunk=chunk,
        pad_tiles=compiling,
    )


def _separable_chunk(
    planes: Tensor | None,
    variance: Tensor | None,
    kernel: MapResamplingKernel,
    chunk_size: int | None,
) -> int:
    """Samples per chunk: ``chunk_size`` or the working-set default."""
    if chunk_size is not None:
        chunk = int(chunk_size)
    else:
        reference = planes if planes is not None else variance
        assert reference is not None
        channels = 0 if planes is None else int(planes.shape[1])
        chunk = _separable_chunk_size(
            _axis_tap_count(kernel),
            channels + (0 if variance is None else 1),
            reference.element_size(),
        )
    if chunk < 1:
        raise ValueError("chunk_size must be positive")
    return chunk


def _separable_table(plane: Tensor | None, variance: Tensor | None) -> Tensor:
    """Channels-last gather table ``[H*W, columns]``: channels, then variance."""
    columns = [] if plane is None else [plane.reshape(plane.shape[0], -1)]
    if variance is not None:
        columns.append(variance.reshape(1, -1))
    table = columns[0] if len(columns) == 1 else torch.cat(columns, dim=0)
    return table.t().contiguous()


def _all_finite(x: Tensor, y: Tensor) -> bool:
    # A sum is several times faster than isfinite, and only finite terms sum to a
    # finite number.
    return bool(torch.isfinite(x.detach().sum() + y.detach().sum())) or bool(
        torch.isfinite(x).all() & torch.isfinite(y).all()
    )


@torch.compiler.disable(recursive=True)
def _check_finite_coordinates(x: Tensor, y: Tensor) -> None:
    """Host check (one device sync), kept out of compiled graphs."""
    if not _all_finite(x, y):
        raise ValueError("x_src and y_src must contain only finite coordinates")


def _separable_sample_tile(
    table: Tensor,
    xc: Tensor,
    yc: Tensor,
    *,
    width: int,
    height: int,
    kernel: MapResamplingKernel,
    channels: int,
    with_variance: bool,
) -> Tensor:
    """Fixed-shape separable sampling of one tile: ``[n, columns]`` sums of the table.

    Traces with ``fullgraph=True`` (no data-dependent control flow); every sample
    is independent, so padded samples do not change the others.
    """
    x_idx, x_coef = _axis_interpolation_coefficients(
        xc, size=width, kernel=kernel, dtype=table.dtype
    )
    y_idx, y_coef = _axis_interpolation_coefficients(
        yc, size=height, kernel=kernel, dtype=table.dtype
    )
    x_w = _column_weights(x_coef, channels, with_variance)
    y_w = _column_weights(y_coef, channels, with_variance)
    acc = None
    for ty in range(y_idx.shape[0]):
        flat = x_idx + y_idx[ty] * width
        row = None
        for tx in range(x_idx.shape[0]):
            gathered = table.index_select(0, flat[tx])
            if row is None:
                row = gathered * x_w[tx]
            else:
                row.addcmul_(gathered, x_w[tx])
        assert row is not None
        if acc is None:
            acc = row * y_w[ty]
        else:
            acc.addcmul_(row, y_w[ty])
    assert acc is not None
    return acc


#: Kernels of the native sampler: its kernel code and the parameters it takes.
_NATIVE_KERNELS: dict[str, tuple[int, float, float]] = {
    "nearest": (3, 0.0, 0.0),
    "bilinear": (0, 0.0, 0.0),
    "bicubic": (1, 0.0, 0.75),
    "mitchell_netravali": (1, 1.0 / 3.0, 1.0 / 3.0),
    "catmull_rom": (1, 0.0, 0.5),
    "lanczos2": (2, 2.0, 0.0),
    "lanczos3": (2, 3.0, 0.0),
    "lanczos4": (2, 4.0, 0.0),
    "lanczos5": (2, 5.0, 0.0),
}


def _native_kernel(
    planes: Tensor | None,
    variance: Tensor | None,
    x: Tensor,
    y: Tensor,
    kernel: MapResamplingKernel,
) -> tuple[int, float, float] | None:
    """Arguments of the native sampler, or ``None`` where the torch path runs.

    The native sampler serves eager float32 and float64 sampling on the CPU when no
    gradient is needed.
    """
    tensors = [t for t in (planes, variance, x, y) if t is not None]
    if (
        _cpp is None
        or torch.compiler.is_compiling()
        or torch._C._are_functorch_transforms_active()
        or any(t.device.type != "cpu" for t in tensors)
        or tensors[0].dtype not in (torch.float32, torch.float64)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
    ):
        return None
    return _NATIVE_KERNELS.get(kernel)


def _native_separable_sample(
    planes: Tensor | None,
    variance: Tensor | None,
    x: Tensor,
    y: Tensor,
    *,
    kernel: MapResamplingKernel,
) -> tuple[Tensor | None, Tensor | None]:
    """:func:`_separable_sample_tiles` on the native sampler."""
    reference = planes if planes is not None else variance
    assert reference is not None
    if planes is None:
        planes = reference.new_empty((int(x.shape[0]), 0, *reference.shape[-2:]))
    source_variance = (
        reference.new_empty(0)
        if variance is None
        else variance.to(dtype=reference.dtype)
    )
    code, b, c = _NATIVE_KERNELS[kernel]
    # Nearest-pixel sampling counts from the lower edge of the pixels.
    origin = 0.5 + EDGE_TOLERANCE if kernel == "nearest" else 0.0
    # Shared planes (an expanded batch) take the samples of every batch in one call.
    shared = planes.stride(0) == 0 or planes.shape[0] == 1
    batches = [slice(None)] if shared else [slice(i, i + 1) for i in range(len(x))]
    channels = int(planes.shape[1])
    outputs = [
        torch.ops.torchsky.separable_sample(
            planes[0 if shared else batch.start],
            source_variance,
            x[batch].reshape(-1).to(dtype=torch.float64) + origin,
            y[batch].reshape(-1).to(dtype=torch.float64) + origin,
            code,
            b,
            c,
        ).reshape(channels + (variance is not None), *x[batch].shape)
        for batch in batches
    ]
    sampled = torch.cat(outputs, dim=1).transpose(0, 1)
    return (
        sampled[:, :channels] if channels else None,
        sampled[:, channels] if variance is not None else None,
    )


@torch.compiler.disable(recursive=False)
def _separable_sample_tiles(
    planes: Tensor | None,
    variance: Tensor | None,
    x: Tensor,
    y: Tensor,
    *,
    kernel: MapResamplingKernel,
    require_finite: bool,
    chunk: int,
    pad_tiles: bool,
) -> tuple[Tensor | None, Tensor | None]:
    if planes is not None:
        batch, channels, height, width = (int(v) for v in planes.shape)
        dtype, device = planes.dtype, planes.device
    else:
        assert variance is not None
        batch, channels = int(x.shape[0]), 0
        height, width = (int(v) for v in variance.shape)
        dtype, device = variance.dtype, variance.device
    count = int(x.shape[1])
    if require_finite:
        _check_finite_coordinates(x, y)
    if not pad_tiles and _native_kernel(planes, variance, x, y, kernel) is not None:
        return _native_separable_sample(planes, variance, x, y, kernel=kernel)
    tile = _padded_tile_length(count, chunk) if pad_tiles else chunk
    sampled_out = (
        torch.empty((batch, channels, count), dtype=dtype, device=device)
        if planes is not None
        else None
    )
    variance_out = (
        torch.empty((batch, count), dtype=dtype, device=device)
        if variance is not None
        else None
    )
    variance_plane = None if variance is None else variance.to(dtype=dtype)
    table = None
    for b in range(batch):
        if table is None or (planes is not None and planes.stride(0) != 0):
            table = _separable_table(
                None if planes is None else planes[b], variance_plane
            )
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            xc = x[b, start:stop]
            yc = y[b, start:stop]
            if pad_tiles and stop - start < tile:
                xc = F.pad(xc, (0, tile - (stop - start)))
                yc = F.pad(yc, (0, tile - (stop - start)))
            acc = _separable_sample_tile(
                table,
                xc,
                yc,
                width=width,
                height=height,
                kernel=kernel,
                channels=channels,
                with_variance=variance is not None,
            )[: stop - start]
            if sampled_out is not None:
                sampled_out[b, :, start:stop] = acc[:, :channels].t()
            if variance_out is not None:
                variance_out[b, start:stop] = acc[:, channels]
    return sampled_out, variance_out


def _axis_tap_window(
    indices: Tensor, coefficients: Tensor
) -> tuple[Tensor, Tensor, int]:
    """Window base ``[R]``, slots ``[B, R, T]`` and span of ``[B, R, T]`` taps.

    Taps are consecutive (clamped) pixels, so a point's taps lie between its
    first and last index.  Only points with a non-zero coefficient position the
    window; the taps of the others (invalid, non-finite or out-of-image points,
    all coefficients zero) get slot 0 and add nothing.
    """
    active = (coefficients != 0).any(dim=-1)
    sentinel = torch.iinfo(indices.dtype).max
    first = torch.where(
        active, indices[..., 0], torch.full_like(indices[..., 0], sentinel)
    )
    last = torch.where(active, indices[..., -1], torch.full_like(first, -1))
    base = first.amin(dim=0)
    top = last.amax(dim=0)
    has_taps = base != sentinel
    base = torch.where(has_taps, base, torch.zeros_like(base))
    span = int(torch.where(has_taps, top - base, torch.zeros_like(base)).max()) + 1
    slots = torch.where(
        active.unsqueeze(-1),
        indices - base.view(1, -1, 1),
        torch.zeros_like(indices),
    )
    return base, slots, span


def _quadrature_batch_variance(
    source_variance: Tensor,
    x: Tensor,
    y: Tensor,
    valid: Tensor | None,
    *,
    kernel: MapResamplingKernel,
    scale: Tensor | None = None,
) -> Tensor:
    """Variance of the mean over ``B`` sample points for ``R`` output pixels.

    ``x``, ``y``, ``valid`` and ``scale`` (a per-point coefficient factor) are
    ``[B, R]``.  The coefficient of source pixel
    ``(i, j)`` is ``sum_b wy_b(i) wx_b(j) / B`` (invalid points contribute 0)
    and the result is ``sum_ij coef**2 * var[i, j]``, accumulated in float64
    (float32 on MPS).
    """
    height, width = int(source_variance.shape[0]), int(source_variance.shape[1])
    batch, rows_count = int(x.shape[0]), int(x.shape[1])
    accumulate_dtype = (
        torch.float32 if source_variance.device.type == "mps" else torch.float64
    )
    x_indices, x_coefficients = _axis_interpolation_coefficients(
        x, size=width, kernel=kernel, dtype=source_variance.dtype
    )
    y_indices, y_coefficients = _axis_interpolation_coefficients(
        y, size=height, kernel=kernel, dtype=source_variance.dtype
    )
    x_indices = x_indices.movedim(0, -1)
    y_indices = y_indices.movedim(0, -1)
    x_coefficients = x_coefficients.movedim(0, -1).to(dtype=accumulate_dtype)
    y_coefficients = y_coefficients.movedim(0, -1).to(dtype=accumulate_dtype)
    point_scale = torch.full(
        (batch, rows_count),
        1.0 / float(batch),
        dtype=accumulate_dtype,
        device=source_variance.device,
    )
    if valid is not None:
        point_scale = point_scale * valid.to(dtype=accumulate_dtype)
    if scale is not None:
        point_scale = point_scale * scale.to(dtype=accumulate_dtype)
    y_coefficients = y_coefficients * point_scale.unsqueeze(-1)
    x_base, x_slots, x_span = _axis_tap_window(x_indices, x_coefficients)
    y_base, y_slots, y_span = _axis_tap_window(y_indices, y_coefficients)
    taps = batch * x_indices.shape[-1] * y_indices.shape[-1]
    if x_span * y_span <= taps:
        # The points of one output pixel are a fraction of a source pixel apart:
        # their taps share a small window.  Accumulate each axis onto window
        # slots; the summed 2-D coefficient is sum_b wy_b (x) wx_b.
        x_weights = torch.zeros(
            (batch, rows_count, x_span),
            dtype=accumulate_dtype,
            device=source_variance.device,
        ).scatter_add_(2, x_slots, x_coefficients)
        y_weights = torch.zeros(
            (batch, rows_count, y_span),
            dtype=accumulate_dtype,
            device=source_variance.device,
        ).scatter_add_(2, y_slots, y_coefficients)
        combined = torch.einsum("brk,brl->rkl", y_weights, x_weights)
        rows = (y_base.unsqueeze(1) + torch.arange(y_span, device=y_base.device)).clamp(
            max=height - 1
        )
        cols = (x_base.unsqueeze(1) + torch.arange(x_span, device=x_base.device)).clamp(
            max=width - 1
        )
        # Slots past the image edge have zero coefficient.
        local_variance = source_variance[rows.unsqueeze(-1), cols.unsqueeze(-2)]
        variance = (
            torch.square(combined) * local_variance.to(dtype=accumulate_dtype)
        ).sum(dim=(1, 2))
        return variance.to(dtype=source_variance.dtype)
    # Points spread over many source pixels: reduce the explicit terms, sorted
    # by source index, per run of equal indices (run sums are differences of a
    # running sum read at each run's last term).
    indices = (
        (y_indices.unsqueeze(-1) * width + x_indices.unsqueeze(-2))
        .permute(1, 0, 2, 3)
        .reshape(rows_count, taps)
    )
    coefficients = (
        (y_coefficients.unsqueeze(-1) * x_coefficients.unsqueeze(-2))
        .permute(1, 0, 2, 3)
        .reshape(rows_count, taps)
    )
    sorted_indices, order = torch.sort(indices, dim=1)
    running = torch.cumsum(torch.gather(coefficients, 1, order), dim=1)
    run_end = torch.ones_like(sorted_indices, dtype=torch.bool)
    run_end[:, :-1] = sorted_indices[:, 1:] != sorted_indices[:, :-1]
    position = torch.arange(taps, dtype=torch.int64, device=indices.device)
    end_position = torch.where(run_end, position, torch.full_like(position, -1))
    previous_end = torch.cummax(
        F.pad(end_position[:, :-1], (1, 0), value=-1), dim=1
    ).values
    previous_running = torch.where(
        previous_end >= 0,
        torch.gather(running, 1, previous_end.clamp(min=0)),
        torch.zeros_like(running),
    )
    run_coefficient = torch.where(
        run_end, running - previous_running, torch.zeros_like(running)
    )
    source_flat = source_variance.reshape(-1)
    variance = (
        source_flat[sorted_indices].to(dtype=accumulate_dtype)
        * torch.square(run_coefficient)
    ).sum(dim=1)
    return variance.to(dtype=source_variance.dtype)


def sample_image_plane_diagonal_variance(
    source_variance: Tensor,
    *,
    x_src: Tensor,
    y_src: Tensor,
    kernel: MapResamplingKernel,
    average_coordinate_batch: bool = False,
    sample_valid: Tensor | None = None,
    sample_scale: Tensor | None = None,
) -> Tensor:
    """Apply squared interpolation coefficients to independent source variance.

    With ``average_coordinate_batch=True``, the leading coordinate dimension is
    averaged as one quadrature operator before coefficients are squared. This
    preserves covariance when multiple samples reuse the same source pixel.
    ``sample_scale`` (shape of ``x_src``) multiplies every coefficient of a
    sample, e.g. the reciprocal of :func:`in_bounds_kernel_sum` for a
    renormalised edge kernel.
    """
    if source_variance.ndim != 2 or not source_variance.is_floating_point():
        raise ValueError("source_variance must be a floating [H,W] tensor")
    if x_src.shape != y_src.shape or x_src.ndim not in {2, 3}:
        raise ValueError("x_src and y_src must be matching [Hq,Wq] or [B,Hq,Wq]")
    if x_src.device != source_variance.device or y_src.device != source_variance.device:
        raise ValueError("source_variance, x_src, and y_src must share a device")
    if bool((source_variance < 0.0).any()) or not bool(
        torch.isfinite(source_variance).all()
    ):
        raise ValueError("source_variance must be finite and non-negative")
    if average_coordinate_batch and x_src.ndim != 3:
        raise ValueError("average_coordinate_batch requires [B,Hq,Wq] coordinates")
    if sample_valid is not None:
        if sample_valid.shape != x_src.shape or sample_valid.device != x_src.device:
            raise ValueError("sample_valid must match coordinate shape and device")
        sample_valid = sample_valid.to(dtype=torch.bool)
    if sample_scale is not None and (
        sample_scale.shape != x_src.shape or sample_scale.device != x_src.device
    ):
        raise ValueError("sample_scale must match coordinate shape and device")

    if average_coordinate_batch:
        batch, out_height, out_width = (
            int(x_src.shape[0]),
            int(x_src.shape[1]),
            int(x_src.shape[2]),
        )
        pixel_count = out_height * out_width
        if kernel == "nearest":
            axis_terms = 1
        elif kernel == "bilinear":
            axis_terms = 2
        elif kernel == "bicubic":
            axis_terms = 4
        else:
            axis_terms = 2 * kernel_support(kernel)
        # Taps of the quadrature points that hit the same source pixel are summed
        # before squaring (they are one linear operator).
        terms_per_pixel = batch * axis_terms * axis_terms
        chunk_pixels = max(
            1,
            min(pixel_count, (64 * 1024 * 1024) // max(64 * terms_per_pixel, 1)),
        )
        output = torch.empty(
            pixel_count,
            dtype=source_variance.dtype,
            device=source_variance.device,
        )
        flat_x = x_src.reshape(batch, pixel_count)
        flat_y = y_src.reshape(batch, pixel_count)
        flat_valid = (
            None if sample_valid is None else sample_valid.reshape(batch, pixel_count)
        )
        flat_scale = (
            None if sample_scale is None else sample_scale.reshape(batch, pixel_count)
        )
        for start in range(0, pixel_count, chunk_pixels):
            stop = min(start + chunk_pixels, pixel_count)
            output[start:stop] = _quadrature_batch_variance(
                source_variance,
                flat_x[:, start:stop],
                flat_y[:, start:stop],
                None if flat_valid is None else flat_valid[:, start:stop],
                kernel=kernel,
                scale=None if flat_scale is None else flat_scale[:, start:stop],
            )
        return output.reshape(out_height, out_width)

    _, variance = _separable_sample_chunked(
        None,
        source_variance,
        x_src.reshape(1, -1),
        y_src.reshape(1, -1),
        kernel=kernel,
        require_finite=False,
        chunk_size=None,
    )
    assert variance is not None
    variance = variance.reshape(x_src.shape)
    if sample_scale is not None:
        variance = variance * torch.square(sample_scale.to(dtype=variance.dtype))
    if sample_valid is not None:
        variance = torch.where(sample_valid, variance, torch.zeros_like(variance))
    return variance


def _tan_homography_factors(wcs: WCS) -> tuple[Tensor, Tensor] | None:
    if not bool(getattr(wcs, "_is_tan", False)) or wcs_has_distortion(wcs):
        return None
    cd = _to(wcs.cd.detach(), device="cpu", dtype=torch.float64)
    det_cd = float(torch.linalg.det(cd).item())
    if not math.isfinite(det_cd) or abs(det_cd) < 1e-20:
        return None
    cd_inv = torch.linalg.inv(cd)
    crpix = _to(wcs.crpix.detach(), device="cpu", dtype=torch.float64)
    p0_x = float(crpix[0].item()) - 1.0
    p0_y = float(crpix[1].item()) - 1.0
    px = torch.tensor(
        [
            p0_x,
            p0_x + float(cd_inv[0, 0].item()),
            p0_x + float(cd_inv[0, 1].item()),
        ],
        dtype=torch.float64,
        device=wcs.device,
    )
    py = torch.tensor(
        [
            p0_y,
            p0_y + float(cd_inv[1, 0].item()),
            p0_y + float(cd_inv[1, 1].item()),
        ],
        dtype=torch.float64,
        device=wcs.device,
    )
    ra_deg, dec_deg = wcs.pixel_to_world(px, py)
    ra = torch.deg2rad(_to(ra_deg.detach(), device="cpu", dtype=torch.float64))
    dec = torch.deg2rad(_to(dec_deg.detach(), device="cpu", dtype=torch.float64))
    if not bool(torch.isfinite(ra).all() and torch.isfinite(dec).all()):
        return None
    cos_d = torch.cos(dec)
    vecs = torch.stack(
        (cos_d * torch.cos(ra), cos_d * torch.sin(ra), torch.sin(dec)),
        dim=0,
    )  # (3, 3) where columns are points 0, 1, 2
    s = math.pi / 180.0
    scale = math.sqrt(1.0 + s * s)
    r0 = vecs[:, 0]
    q1 = (scale * vecs[:, 1] - r0) / s
    q2 = (scale * vecs[:, 2] - r0) / s
    q_mat = torch.stack((q1, q2, r0), dim=1)  # (3, 3)

    s_cd = s * cd
    shift = torch.tensor(
        [1.0 - float(crpix[0].item()), 1.0 - float(crpix[1].item())],
        dtype=torch.float64,
    )
    trans = s_cd @ shift
    a_mat = torch.eye(3, dtype=torch.float64)
    a_mat[:2, :2] = s_cd
    a_mat[:2, 2] = trans
    return q_mat, a_mat


def infer_tan_projective_homography(
    source_wcs: WCS,
    target_wcs: WCS,
    shape_hw: tuple[int, int],
) -> Tensor | None:
    """Return exact 3x3 projective homography H from target TAN pixels to source TAN pixels."""
    if getattr(source_wcs, "celestial_frame", "ICRS") != getattr(
        target_wcs, "celestial_frame", "ICRS"
    ) or getattr(source_wcs, "celestial_equinox", None) != getattr(
        target_wcs, "celestial_equinox", None
    ):
        return None
    src_factors = _tan_homography_factors(source_wcs)
    tgt_factors = _tan_homography_factors(target_wcs)
    if src_factors is None or tgt_factors is None:
        return None
    q_src, a_src = src_factors
    q_tgt, a_tgt = tgt_factors
    if (
        float(source_wcs.alpha0) == float(target_wcs.alpha0)
        and float(source_wcs.delta0) == float(target_wcs.delta0)
        and float(getattr(source_wcs, "phi_p", 180.0))
        == float(getattr(target_wcs, "phi_p", 180.0))
    ):
        q_rot = torch.eye(3, dtype=torch.float64)
    else:
        q_rot = q_src.T @ q_tgt
    h_mat = torch.linalg.solve(a_src, q_rot @ a_tgt)
    if not bool(torch.isfinite(h_mat).all()):
        return None
    if abs(float(h_mat[2, 2].item())) > 1e-12:
        h_mat = h_mat / h_mat[2, 2]
    rounded = torch.round(h_mat)
    h_mat = torch.where(torch.abs(h_mat - rounded) < 1e-13, rounded, h_mat)

    h, w = int(shape_hw[0]), int(shape_hw[1])
    jx_cpu = torch.tensor(
        [0.0, float(w - 1), float(w - 1) * 0.5, 0.0, float(w - 1)],
        dtype=torch.float64,
    )
    iy_cpu = torch.tensor(
        [0.0, 0.0, float(h - 1) * 0.5, float(h - 1), float(h - 1)],
        dtype=torch.float64,
    )
    denom = h_mat[2, 0] * jx_cpu + h_mat[2, 1] * iy_cpu + h_mat[2, 2]
    if bool((denom <= 1e-3).any()):
        return None
    xh = (h_mat[0, 0] * jx_cpu + h_mat[0, 1] * iy_cpu + h_mat[0, 2]) / denom
    yh = (h_mat[1, 0] * jx_cpu + h_mat[1, 1] * iy_cpu + h_mat[1, 2]) / denom

    ra, dec = target_wcs.pixel_to_world(
        jx_cpu.to(device=target_wcs.device),
        iy_cpu.to(device=target_wcs.device),
    )
    xs, ys = source_wcs.world_to_pixel(
        ra.to(device=source_wcs.device),
        dec.to(device=source_wcs.device),
    )
    xs_cpu = _to(xs.detach(), device="cpu", dtype=torch.float64)
    ys_cpu = _to(ys.detach(), device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(xs_cpu).all() and torch.isfinite(ys_cpu).all()):
        return None
    tol = (
        2e-3
        if (source_wcs.device.type == "mps" or target_wcs.device.type == "mps")
        else 1e-5
    )
    if float(torch.max(torch.abs(xh - xs_cpu)).item()) > tol:
        return None
    if float(torch.max(torch.abs(yh - ys_cpu)).item()) > tol:
        return None
    return h_mat


def evaluate_tan_projective_homography(
    homography: Tensor,
    height: int,
    width: int,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Evaluate 3x3 projective homography on [0..height-1] x [0..width-1] using 1D outer sums."""
    compute_dtype = torch.float32 if device.type == "mps" else torch.float64
    h_mat = _to(homography, device=device, dtype=compute_dtype)
    x_row = torch.arange(width, dtype=compute_dtype, device=device).unsqueeze(0)
    y_col = torch.arange(height, dtype=compute_dtype, device=device).unsqueeze(1)
    denom = (h_mat[2, 0] * x_row) + (h_mat[2, 1] * y_col + h_mat[2, 2])
    inv_denom = torch.reciprocal(denom)
    x_src = ((h_mat[0, 0] * x_row) + (h_mat[0, 1] * y_col + h_mat[0, 2])) * inv_denom
    y_src = ((h_mat[1, 0] * x_row) + (h_mat[1, 1] * y_col + h_mat[1, 2])) * inv_denom
    return x_src, y_src


def infer_fft_translation_shift_yx(
    source_wcs: WCS,
    target_wcs: WCS,
    shape_hw: tuple[int, int],
) -> tuple[float, float]:
    """Infer ``(shift_y, shift_x)`` for translation FFT resampling."""
    if wcs_has_distortion(source_wcs):
        raise ValueError(
            "fft_shift requires a linear astrometric frame (no SIP or TPV on the source WCS)"
        )
    h, w = int(shape_hw[0]), int(shape_hw[1])
    dev = torch.device("cpu")
    jx = torch.tensor(
        [0.0, float(w - 1), float(w - 1) * 0.5, 0.0, float(w - 1)],
        device=dev,
        dtype=torch.float64,
    )
    iy = torch.tensor(
        [0.0, 0.0, float(h - 1) * 0.5, float(h - 1), float(h - 1)],
        device=dev,
        dtype=torch.float64,
    )
    ra, dec = target_wcs.pixel_to_world(jx, iy)
    xs, ys = source_wcs.world_to_pixel(ra, dec)
    dx = xs - jx
    dy = ys - iy
    mx = float(dx.mean().item())
    my = float(dy.mean().item())
    if not torch.allclose(dx, torch.full_like(dx, mx), rtol=1e-4, atol=1e-6):
        raise ValueError(
            "fft_shift requires a constant pixel translation between target and source WCS "
            "(column offset not uniform on probe points)"
        )
    if not torch.allclose(dy, torch.full_like(dy, my), rtol=1e-4, atol=1e-6):
        raise ValueError(
            "fft_shift requires a constant pixel translation between target and source WCS "
            "(row offset not uniform on probe points)"
        )
    return (-my, -mx)


def infer_diagonal_scale_shift_pixel_map(
    source_wcs: WCS,
    target_wcs: WCS,
    shape_hw: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Infer ``(scale_x, shift_x, scale_y, shift_y)`` for a diagonal affine map."""
    if wcs_has_distortion(source_wcs):
        raise ValueError(
            "fft_diagonal_affine requires a linear astrometric frame (no SIP or TPV on source)"
        )
    h, w = int(shape_hw[0]), int(shape_hw[1])
    dev = torch.device("cpu")
    j_line = torch.linspace(0.0, float(w - 1), 5, device=dev, dtype=torch.float64)
    i_line = torch.linspace(0.0, float(h - 1), 5, device=dev, dtype=torch.float64)
    ii, jj = torch.meshgrid(i_line, j_line, indexing="ij")
    iy = ii.reshape(-1)
    jx = jj.reshape(-1)
    ra, dec = target_wcs.pixel_to_world(jx, iy)
    xs, ys = source_wcs.world_to_pixel(ra, dec)
    # The WCS may live on an accelerator; this small fit runs on the grid's device.
    xs = _to(xs, device=jx.device, dtype=jx.dtype)
    ys = _to(ys, device=jx.device, dtype=jx.dtype)
    ones = torch.ones_like(jx)
    ax = torch.stack([jx, iy, ones], dim=1)
    sol_x = torch.linalg.lstsq(ax, xs.unsqueeze(-1), rcond=None).solution.squeeze(-1)
    sol_y = torch.linalg.lstsq(
        torch.stack([iy, jx, ones], dim=1), ys.unsqueeze(-1), rcond=None
    ).solution.squeeze(-1)
    sx = float(sol_x[0].item())
    cx = float(sol_x[1].item())
    bx = float(sol_x[2].item())
    sy = float(sol_y[0].item())
    dy = float(sol_y[1].item())
    by = float(sol_y[2].item())
    tol_c = max(1e-3, 1e-4 * max(abs(sx), abs(sy), 1.0))
    if abs(cx) > tol_c or abs(dy) > tol_c:
        raise ValueError(
            "fft_diagonal_affine requires a separable diagonal pixel map (cross-terms too large)"
        )
    xs_fit = sx * jx + cx * iy + bx
    ys_fit = sy * iy + dy * jx + by
    max_x = float(torch.max(torch.abs(xs_fit - xs)).item())
    max_y = float(torch.max(torch.abs(ys_fit - ys)).item())
    if max_x > 5e-3 or max_y > 5e-3:
        raise ValueError(
            "fft_diagonal_affine WCS probes do not match a diagonal affine map"
        )
    if not all(math.isfinite(v) for v in (sx, sy, bx, by)):
        raise ValueError("fft_diagonal_affine inferred non-finite parameters")
    if abs(sx) < 1e-8 or abs(sy) < 1e-8:
        raise ValueError("fft_diagonal_affine inferred degenerate scales")
    return sx, bx, sy, by


def infer_linear_affine_pixel_map(
    source_wcs: WCS,
    target_wcs: WCS,
    shape_hw: tuple[int, int],
) -> tuple[float, float, float, float, float, float]:
    """Infer a full 2x2 affine source-pixel map from target pixel coordinates."""
    if wcs_has_distortion(source_wcs):
        raise ValueError(
            "periodic_linear_affine requires a linear astrometric frame (no SIP or TPV on source)"
        )
    h, w = int(shape_hw[0]), int(shape_hw[1])
    dev = torch.device("cpu")
    j_line = torch.linspace(0.0, float(w - 1), 5, device=dev, dtype=torch.float64)
    i_line = torch.linspace(0.0, float(h - 1), 5, device=dev, dtype=torch.float64)
    ii, jj = torch.meshgrid(i_line, j_line, indexing="ij")
    iy = ii.reshape(-1)
    jx = jj.reshape(-1)
    ra, dec = target_wcs.pixel_to_world(jx, iy)
    xs, ys = source_wcs.world_to_pixel(ra, dec)
    # The WCS may live on an accelerator; this small fit runs on the grid's device.
    xs = _to(xs, device=jx.device, dtype=jx.dtype)
    ys = _to(ys, device=jx.device, dtype=jx.dtype)
    ones = torch.ones_like(jx)
    a_mat = torch.stack([jx, iy, ones], dim=1)
    sol_x = torch.linalg.lstsq(a_mat, xs.unsqueeze(-1), rcond=None).solution.squeeze(-1)
    sol_y = torch.linalg.lstsq(a_mat, ys.unsqueeze(-1), rcond=None).solution.squeeze(-1)
    a00 = float(sol_x[0].item())
    a01 = float(sol_x[1].item())
    bx = float(sol_x[2].item())
    a10 = float(sol_y[0].item())
    a11 = float(sol_y[1].item())
    by = float(sol_y[2].item())
    det = a00 * a11 - a01 * a10
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("periodic_linear_affine inferred a degenerate linear map")
    xs_fit = a00 * jx + a01 * iy + bx
    ys_fit = a10 * jx + a11 * iy + by
    max_x = float(torch.max(torch.abs(xs_fit - xs)).item())
    max_y = float(torch.max(torch.abs(ys_fit - ys)).item())
    if max_x > 5e-3 or max_y > 5e-3:
        raise ValueError(
            "periodic_linear_affine WCS probes do not match a linear affine pixel map"
        )
    return a00, a01, a10, a11, bx, by


def finalize_periodic_resampled_weighted(
    sampled_numer: Tensor,
    sampled_weight: Tensor,
    sampled_support: Tensor | None,
) -> tuple[Tensor, Tensor]:
    if sampled_support is not None:
        in_bounds = sampled_support > 0.25
    else:
        in_bounds = torch.ones_like(sampled_numer, dtype=torch.bool)
    sampled_numer = torch.where(
        in_bounds,
        sampled_numer,
        torch.zeros_like(sampled_numer),
    )
    sampled_weight = torch.where(
        in_bounds,
        sampled_weight,
        torch.zeros_like(sampled_weight),
    )
    sampled_weight = torch.where(
        sampled_weight > 0.0,
        sampled_weight,
        torch.zeros_like(sampled_weight),
    )
    sampled_numer = torch.where(
        sampled_weight > 0.0,
        sampled_numer,
        torch.zeros_like(sampled_numer),
    )
    return sampled_numer, sampled_weight
