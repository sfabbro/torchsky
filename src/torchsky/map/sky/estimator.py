from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .polynomial import (
    DifferenceTileFactory,
    _chebyshev_basis_1d,
    _coefficient_matrix,
    _degree_pairs,
    _render_chebyshev,
    _validate_row_major_tiling,
)
from .stats import huber_location, tukey_location
from ..._robust import nan_median, nan_median_and_sigma


_STATISTIC_REGISTRY = {
    "median": nan_median,
    "huber": lambda x, dim: huber_location(x, dim=dim),
    "tukey": lambda x, dim: tukey_location(x, dim=dim),
}

#: Pixels reduced at a time, which bounds the memory of the cell statistics.
_CELL_PIXELS_PER_CHUNK = 1 << 24


@dataclass(frozen=True)
class _MeshAxis:
    """Mesh cells along one image axis: equal *size*, evenly spread *starts*."""

    length: int
    size: int
    starts: tuple[int, ...]

    @classmethod
    def divide(cls, length: int, size: int, stride: int) -> _MeshAxis:
        """Cells that all lie inside the axis and cover it completely.

        The number of cells is the nearest to ``size`` pixels every ``stride``
        pixels; when the axis is not a whole number of strides, size and stride
        stretch or shrink together instead of leaving a partial last cell.
        """
        count = max(1, (2 * (length - size) + stride) // (2 * stride) + 1)
        if count == 1:
            return cls(length, length, (0,))
        nominal = (count - 1) * stride + size
        size = min(length, -(-size * length // nominal))
        starts = tuple((length - size) * i // (count - 1) for i in range(count))
        return cls(length, size, starts)

    def centers(self, device: torch.device | None = None) -> Tensor:
        """Pixel coordinates of the cell centres, in float64."""
        starts = torch.tensor(self.starts, dtype=torch.float64, device=device)
        return starts + 0.5 * (self.size - 1)

    def interpolation_weights(self, start: int, stop: int, mode: str) -> Tensor:
        """Weights ``[stop - start, cells]`` that map cell values to pixels.

        ``"bicubic"`` is the C1 cubic Hermite interpolant through the cell centres
        with three-point slopes, which reproduces straight lines exactly on any
        spacing. Both modes continue linearly from the outer centres to the image
        edge.
        """
        count = len(self.starts)
        pixels = torch.arange(start, stop, dtype=torch.float64)
        if count == 1:
            return torch.ones((stop - start, 1), dtype=torch.float64)
        centers = self.centers()
        step = centers.diff()
        left = (torch.searchsorted(centers, pixels, right=True) - 1).clamp(0, count - 2)
        identity = torch.eye(count, dtype=torch.float64)
        t = ((pixels - centers[left]) / step[left])[:, None]
        linear = (1.0 - t) * identity[left] + t * identity[left + 1]
        if mode == "bilinear":
            return linear
        secant = (identity[1:] - identity[:-1]) / step[:, None]
        slope = torch.empty((count, count), dtype=torch.float64)
        slope[0], slope[-1] = secant[0], secant[-1]
        before, after = step[:-1, None], step[1:, None]
        slope[1:-1] = (after * secant[:-1] + before * secant[1:]) / (before + after)
        # Cubic Hermite correction to the chord; it vanishes at both ends.
        width = step[left][:, None]
        cubic = linear + width * t * (1.0 - t) * (
            (1.0 - t) * (slope[left] - secant[left])
            - t * (slope[left + 1] - secant[left])
        )
        return torch.where((t >= 0.0) & (t <= 1.0), cubic, linear)


@dataclass(frozen=True)
class CompactMeshSkyModel:
    """Filtered background mesh that renders bounded output windows."""

    mesh: Tensor
    rows: _MeshAxis
    columns: _MeshAxis
    interpolate: str

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.rows.length, self.columns.length)

    def render_window(self, y0: int, y1: int, x0: int, x1: int) -> Tensor:
        height, width = self.image_shape
        y0, y1, x0, x1 = int(y0), int(y1), int(x0), int(x1)
        if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
            raise ValueError("mesh render window is out of bounds")
        down = self.rows.interpolation_weights(y0, y1, self.interpolate)
        across = self.columns.interpolation_weights(x0, x1, self.interpolate)
        return down.to(self.mesh) @ self.mesh @ across.to(self.mesh).T


def _pad_mesh_linearly(mesh: Tensor, pad: int) -> Tensor:
    """Pad both axes by odd reflection, ``2 * edge - mirrored``.

    A mesh filter then leaves a linear gradient unchanged up to the edge, where
    even reflection would pull the outer cells inwards. An axis with a single
    cell repeats it.
    """
    for axis in (0, 1):
        remaining = pad
        while remaining > 0:
            count = mesh.shape[axis]
            step = min(remaining, max(count - 1, 1))
            if count == 1:
                before = after = mesh
            else:
                first = mesh.narrow(axis, 0, 1)
                last = mesh.narrow(axis, count - 1, 1)
                before = 2.0 * first - mesh.narrow(axis, 1, step).flip(axis)
                after = 2.0 * last - mesh.narrow(axis, count - 1 - step, step).flip(
                    axis
                )
            mesh = torch.cat((before, mesh, after), dim=axis)
            remaining -= step
    return mesh


class MeshSkyEstimator:
    """Differentiable mesh-based 2D sky background estimator.

    Takes a robust statistic in every cell of a coarse mesh, filters the mesh
    against cells dominated by bright sources, and interpolates it from the cell
    centres back to the pixels. A linear sky gradient comes back unchanged up to
    the image edge. Masked and non-finite pixels are ignored,
    and cells without a usable pixel are filled from their neighbours.

    Parameters
    ----------
    block_size
        Side length in pixels of each mesh cell (equivalent to SWarp
        ``BACK_SIZE``). When an image side is not a whole number of cells, the
        cells of that side share it equally, so the actual size is the nearest
        one that divides the image and no cell is cut or padded.
    block_stride
        Stride between mesh blocks. ``None`` means ``block_size`` (no
        overlap). Use ``block_size // 2`` for 50% overlap.
    statistic
        Per-cell robust statistic: ``"median"``, ``"huber"``, or
        ``"tukey"``.  ``"median"`` is not differentiable; ``"huber"``
        and ``"tukey"`` are one-step IRLS estimators that *are*
        differentiable.
    mesh_filter
        Post-filter applied to the coarse mesh: ``"median"``,
        ``"gaussian"``, or ``None`` (no filter).
    mesh_filter_size
        Kernel size for the post-filter (default 3).  Ignored when
        *mesh_filter* is ``None``.
    interpolate
        Interpolation from the cell centres to the pixels: ``"bilinear"`` or
        ``"bicubic"`` (C1). Both continue linearly beyond the outer centres.
    self_mask_sigma
        If set (e.g. ``3.0``), a single-pass self-masking step is
        applied: pixels with ``|residual| > self_mask_sigma * sigma``
        after an initial estimate are masked and the sky is
        re-estimated.  ``None`` disables self-masking.
    mesh_polynomial_order
        If set (e.g. ``4``), replaces interpolation with a polynomial
        surface of the given total degree fitted to the mesh cell
        values. Along an axis with ``n`` cells the degree is at most ``n - 1``.
    """

    def __init__(
        self,
        *,
        block_size: int = 128,
        block_stride: int | None = None,
        statistic: str = "huber",
        mesh_filter: str | None = "median",
        mesh_filter_size: int = 3,
        interpolate: str = "bicubic",
        self_mask_sigma: float | None = None,
        mesh_polynomial_order: int | None = None,
    ):
        if statistic not in _STATISTIC_REGISTRY:
            raise ValueError(
                f"unknown statistic '{statistic}'; "
                f"choose from {set(_STATISTIC_REGISTRY)}"
            )
        if mesh_filter is not None and (
            mesh_filter_size < 1 or mesh_filter_size % 2 == 0
        ):
            raise ValueError("mesh_filter_size must be a positive odd integer")

        if mesh_filter not in ("median", "gaussian", None):
            raise ValueError(
                f"unknown mesh_filter '{mesh_filter}'; "
                f"choose from 'median', 'gaussian', None"
            )

        if interpolate not in ("bilinear", "bicubic"):
            raise ValueError(
                f"unknown interpolate '{interpolate}'; "
                f"choose from 'bilinear', 'bicubic'"
            )

        if block_size < 1 or (block_stride is not None and block_stride < 1):
            raise ValueError("block_size and block_stride must be positive")
        if block_stride is not None and block_stride > block_size:
            raise ValueError(
                f"block_stride ({block_stride}) must be <= block_size ({block_size})"
            )

        if mesh_polynomial_order is not None and mesh_polynomial_order < 1:
            raise ValueError(
                f"mesh_polynomial_order must be >= 1 or None, "
                f"got {mesh_polynomial_order}"
            )

        self.block_size = block_size
        self.block_stride = block_size if block_stride is None else block_stride
        self.statistic = statistic
        self.mesh_filter = mesh_filter
        self.mesh_filter_size = mesh_filter_size
        self.interpolate = interpolate
        self.self_mask_sigma = self_mask_sigma
        self.mesh_polynomial_order = mesh_polynomial_order

    def fit_compact(
        self,
        tile_factory: DifferenceTileFactory,
        *,
        image_shape: tuple[int, int],
        scratch: Tensor,
    ) -> CompactMeshSkyModel:
        """Fit and retain only the filtered mesh for bounded tile rendering."""

        if self.self_mask_sigma is not None or self.mesh_polynomial_order is not None:
            raise NotImplementedError(
                "compact mesh fitting does not yet support self masking or "
                "mesh-polynomial interpolation"
            )
        height, width = int(image_shape[0]), int(image_shape[1])
        if (
            height <= 0
            or width <= 0
            or tuple(scratch.shape) != (height, width)
            or not scratch.is_floating_point()
        ):
            raise ValueError(
                "compact mesh scratch must be a positive floating image-sized tensor"
            )
        scratch.fill_(float("nan"))
        layout: list[tuple[int, int, int, int]] = []
        for row in tile_factory():
            if len(row) != 6:
                raise ValueError("compact mesh tile rows require six values")
            y0, y1, x0, x1, difference, support = row
            window = (int(y0), int(y1), int(x0), int(x1))
            y0, y1, x0, x1 = window
            if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
                raise ValueError("compact mesh tile is out of bounds")
            window_shape = (y1 - y0, x1 - x0)
            if (
                tuple(difference.shape) != window_shape
                or tuple(support.shape) != window_shape
            ):
                raise ValueError("compact mesh tile data must match its window")
            if (
                difference.device != scratch.device
                or support.device != scratch.device
                or difference.dtype != scratch.dtype
            ):
                raise ValueError(
                    "compact mesh tiles and scratch must share device/dtype"
                )
            valid = support.to(dtype=torch.bool)
            if bool((~torch.isfinite(difference[valid])).any()):
                raise ValueError("compact mesh supported differences must be finite")
            scratch[y0:y1, x0:x1].copy_(
                torch.where(
                    valid,
                    difference,
                    torch.full_like(difference, float("nan")),
                )
            )
            layout.append(window)
        _validate_row_major_tiling(layout, (height, width))
        rows, columns = self._mesh_axes((height, width))
        return CompactMeshSkyModel(
            mesh=self._fit_mesh(scratch, None, rows, columns),
            rows=rows,
            columns=columns,
            interpolate=self.interpolate,
        )

    def _mesh_axes(self, image_shape: tuple[int, int]) -> tuple[_MeshAxis, _MeshAxis]:
        height, width = image_shape
        return (
            _MeshAxis.divide(height, self.block_size, self.block_stride),
            _MeshAxis.divide(width, self.block_size, self.block_stride),
        )

    def __call__(
        self,
        image: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        if mask is not None:
            mask = mask.to(dtype=torch.bool)
        sky = self._estimate(image, mask)

        if self.self_mask_sigma is not None:
            with torch.no_grad():
                unusable = ~torch.isfinite(image)
                if mask is not None:
                    unusable = unusable | mask
                residual = torch.where(unusable, torch.nan, image - sky)
                center, sigma = nan_median_and_sigma(residual.reshape(-1))
                # Differences at the rounding level of the sky are not sources.
                rounding = 8.0 * torch.finfo(sky.dtype).eps * sky.abs()
                threshold = self.self_mask_sigma * sigma + rounding
                sources = (residual - center).abs() > threshold
            sky = self._estimate(image, unusable | sources)

        return sky

    def _estimate(self, image: Tensor, mask: Tensor | None) -> Tensor:
        height, width = int(image.shape[-2]), int(image.shape[-1])
        rows, columns = self._mesh_axes((height, width))
        mesh = self._fit_mesh(image, mask, rows, columns)
        if self.mesh_polynomial_order is not None:
            return self._polynomial_to_image(mesh, rows, columns)
        return CompactMeshSkyModel(
            mesh=mesh, rows=rows, columns=columns, interpolate=self.interpolate
        ).render_window(0, height, 0, width)

    def _fit_mesh(
        self, image: Tensor, mask: Tensor | None, rows: _MeshAxis, columns: _MeshAxis
    ) -> Tensor:
        """Filtered cell statistics ``[row cells, column cells]``."""
        statistic = _STATISTIC_REGISTRY[self.statistic]
        n_columns, cell_pixels = len(columns.starts), rows.size * columns.size
        device = image.device
        column_index = (
            torch.tensor(columns.starts, device=device)[:, None]
            + torch.arange(columns.size, device=device)
        ).reshape(-1)
        row_offsets = torch.arange(rows.size, device=device)
        chunk = max(1, _CELL_PIXELS_PER_CHUNK // (n_columns * cell_pixels))
        reduced = []
        for first in range(0, len(rows.starts), chunk):
            starts = torch.tensor(rows.starts[first : first + chunk], device=device)
            row_index = (starts[:, None] + row_offsets).reshape(-1)

            def cells(plane: Tensor) -> Tensor:
                taken = plane.index_select(0, row_index).index_select(1, column_index)
                return (
                    taken.reshape(len(starts), rows.size, n_columns, columns.size)
                    .transpose(1, 2)
                    .reshape(len(starts), n_columns, cell_pixels)
                )

            values = cells(image)
            usable = torch.isfinite(values)
            if mask is not None:
                usable = usable & ~cells(mask)
            reduced.append(statistic(torch.where(usable, values, torch.nan), -1))
        mesh = self._fill_empty_mesh_cells(torch.cat(reduced))
        return self._filter_mesh(mesh)

    @staticmethod
    def _fill_empty_mesh_cells(mesh: Tensor) -> Tensor:
        valid = torch.isfinite(mesh)
        if bool(valid.all()):
            return mesh
        if not bool(valid.any()):
            raise ValueError("mask excludes every sky mesh cell")
        filled = torch.where(valid, mesh, 0.0)
        kernel = torch.ones((1, 1, 3, 3), dtype=mesh.dtype, device=mesh.device)
        for _ in range(max(mesh.shape)):
            support = valid.to(mesh.dtype)
            count = F.conv2d(support[None, None], kernel, padding=1)[0, 0]
            neighbor_sum = F.conv2d(filled[None, None], kernel, padding=1)[0, 0]
            can_fill = ~valid & (count > 0)
            filled = torch.where(
                can_fill,
                neighbor_sum / count.clamp_min(1),
                filled,
            )
            valid = valid | can_fill
            if bool(valid.all()):
                return filled
        raise RuntimeError("failed to fill disconnected sky mesh cells")

    def _filter_mesh(self, mesh: Tensor) -> Tensor:
        if self.mesh_filter is None:
            return mesh
        k = self.mesh_filter_size
        padded = _pad_mesh_linearly(mesh, k // 2)
        if self.mesh_filter == "median":
            patches = padded.unfold(0, k, 1).unfold(1, k, 1)
            return patches.flatten(-2).median(dim=-1).values
        offsets = torch.arange(k, dtype=mesh.dtype, device=mesh.device) - k // 2
        taper = torch.exp(-0.5 * (offsets / (k / 3.0)).square())
        taper = taper / taper.sum()
        kernel = taper[:, None] * taper
        return F.conv2d(padded[None, None], kernel[None, None])[0, 0]

    def _polynomial_to_image(
        self, mesh: Tensor, rows: _MeshAxis, columns: _MeshAxis
    ) -> Tensor:
        """Least-squares polynomial surface through the cell centres."""
        order = self.mesh_polynomial_order
        assert order is not None
        down = _chebyshev_basis_1d(rows.centers(), rows.length, order)
        across = _chebyshev_basis_1d(columns.centers(), columns.length, order)
        i, j = _degree_pairs(order, down.device)
        # ``n`` cells determine at most ``n`` powers of one coordinate.
        used = (i < mesh.shape[0]) & (j < mesh.shape[1])
        design = (down[:, None, i[used]] * across[None, :, j[used]]).flatten(0, 1)
        values = mesh.reshape(-1).to(device="cpu").to(dtype=torch.float64)
        coefficients = torch.zeros(len(i), dtype=torch.float64).index_put(
            (used.nonzero()[:, 0],), torch.linalg.pinv(design) @ values
        )
        work = torch.float32 if mesh.device.type == "mps" else torch.float64
        matrix = _coefficient_matrix(coefficients, order).to(dtype=work)
        height, width = rows.length, columns.length
        return _render_chebyshev(
            matrix.to(device=mesh.device),
            (height, width),
            (0, height, 0, width),
            dtype=mesh.dtype,
        )
