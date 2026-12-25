from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from ..._robust import MAD_TO_SIGMA, huber_weights, nan_median, tukey_weights

#: Reweighting passes before the robust fit gives up converging further.
_MAX_REWEIGHTINGS = 30


def _chebyshev_basis_1d(positions: Tensor, length: int, order: int) -> Tensor:
    """Chebyshev polynomials ``T_0..T_order`` at pixel *positions*: ``[n, order + 1]``.

    Pixels ``0`` and ``length - 1`` map to -1 and 1.
    """
    x = 2.0 * positions / max(length - 1, 1) - 1.0
    terms = [torch.ones_like(x), x]
    for _ in range(2, order + 1):
        terms.append(2.0 * x * terms[-1] - terms[-2])
    return torch.stack(terms[: order + 1], dim=-1)


def _render_chebyshev(
    coefficients: Tensor,
    image_shape: tuple[int, int],
    window: tuple[int, int, int, int],
    *,
    dtype: torch.dtype,
) -> Tensor:
    """Evaluate a ``[row degree, column degree]`` coefficient matrix on a window."""
    height, width = image_shape
    y0, y1, x0, x1 = window
    if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
        raise ValueError("polynomial render window is out of bounds")
    work = coefficients.dtype
    device = coefficients.device
    y = torch.arange(y0, y1, device=device, dtype=work)
    x = torch.arange(x0, x1, device=device, dtype=work)
    rows = _chebyshev_basis_1d(y, height, coefficients.shape[0] - 1) @ coefficients
    columns = _chebyshev_basis_1d(x, width, coefficients.shape[1] - 1)
    return rows.to(dtype) @ columns.to(dtype).T


def _degree_pairs(order: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Row and column degrees of the terms of total degree up to *order*."""
    pairs = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    degrees = torch.tensor(pairs, device=device, dtype=torch.int64)
    return degrees[:, 0], degrees[:, 1]


def _coefficient_matrix(coefficients: Tensor, order: int) -> Tensor:
    rows, columns = _degree_pairs(order, coefficients.device)
    matrix = coefficients.new_zeros((order + 1, order + 1))
    return matrix.index_put((rows, columns), coefficients)


DifferenceTile = tuple[int, int, int, int, Tensor, Tensor]
DifferenceTileFactory = Callable[[], Iterable[DifferenceTile]]


@dataclass(frozen=True)
class CompactPolynomialSkyModel:
    """Polynomial coefficients that render bounded output windows."""

    coefficients: Tensor
    image_shape: tuple[int, int]
    order: int

    def render_window(self, y0: int, y1: int, x0: int, x1: int) -> Tensor:
        return _render_chebyshev(
            _coefficient_matrix(self.coefficients, self.order),
            self.image_shape,
            (int(y0), int(y1), int(x0), int(x1)),
            dtype=self.coefficients.dtype,
        )


def _validate_row_major_tiling(
    windows: list[tuple[int, int, int, int]],
    image_shape: tuple[int, int],
) -> None:
    """Require exact row-major rectangle coverage without a pixel-sized bitmap."""
    height, width = image_shape
    index = 0
    expected_y = 0
    while index < len(windows):
        y0, y1, _, _ = windows[index]
        if y0 != expected_y or y1 <= y0:
            raise ValueError("compact polynomial tiles must cover rows contiguously")
        expected_x = 0
        while index < len(windows) and windows[index][:2] == (y0, y1):
            _, _, x0, x1 = windows[index]
            if x0 != expected_x or x1 <= x0:
                raise ValueError(
                    "compact polynomial tiles must cover columns contiguously"
                )
            expected_x = x1
            index += 1
        if expected_x != width:
            raise ValueError("compact polynomial tile row does not cover the image")
        expected_y = y1
    if expected_y != height:
        raise ValueError("compact polynomial tiles do not cover the image")


class _Pixels(Protocol):
    """Valid pixels of an image that the robust fit reads one or more times."""

    count: int
    dtype: torch.dtype
    device: torch.device

    def tiles(self) -> Iterable[DifferenceTile]: ...

    def median(
        self, transform: Callable[[Tensor, tuple[int, int, int, int]], Tensor]
    ) -> Tensor: ...


class _ImagePixels:
    """Pixels in memory: a whole image, or the *window* of a larger one."""

    def __init__(
        self,
        image: Tensor,
        valid: Tensor,
        window: tuple[int, int, int, int] | None = None,
    ) -> None:
        self._values = torch.where(valid, image, 0.0)
        self._valid = valid
        self._window = window or (0, int(image.shape[0]), 0, int(image.shape[1]))
        self.count = int(valid.sum())
        self.dtype = image.dtype
        self.device = image.device

    def tiles(self) -> Iterator[DifferenceTile]:
        y0, y1, x0, x1 = self._window
        yield y0, y1, x0, x1, self._values, self._valid

    def median(
        self, transform: Callable[[Tensor, tuple[int, int, int, int]], Tensor]
    ) -> Tensor:
        values = transform(self._values, self._window)
        return nan_median(torch.where(self._valid, values, torch.nan).reshape(-1))


class _TiledPixels:
    """Pixels replayed tile by tile, with one spill plane for exact medians."""

    def __init__(
        self,
        tile_factory: DifferenceTileFactory,
        image_shape: tuple[int, int],
        scratch: Tensor,
    ) -> None:
        self._factory = tile_factory
        self._shape = image_shape
        self._scratch = scratch
        self._layout: list[tuple[int, int, int, int]] | None = None
        self.count = 0
        self.dtype = scratch.dtype
        self.device = scratch.device
        layout: list[tuple[int, int, int, int]] = []
        for y0, y1, x0, x1, difference, support in self._checked_tiles():
            valid = support.to(dtype=torch.bool)
            if bool((~torch.isfinite(difference[valid])).any()):
                raise ValueError(
                    "compact polynomial supported differences must be finite"
                )
            layout.append((y0, y1, x0, x1))
            self.count += int(valid.sum())
        _validate_row_major_tiling(layout, image_shape)
        self._layout = layout

    def _checked_tiles(self) -> Iterator[DifferenceTile]:
        height, width = self._shape
        scratch = self._scratch
        seen = 0
        for row in self._factory():
            if len(row) != 6:
                raise ValueError("compact polynomial tile rows require six values")
            y0, y1, x0, x1, difference, support = row
            window = (int(y0), int(y1), int(x0), int(x1))
            y0, y1, x0, x1 = window
            if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
                raise ValueError("compact polynomial tile is out of bounds")
            window_shape = (y1 - y0, x1 - x0)
            if (
                tuple(difference.shape) != window_shape
                or tuple(support.shape) != window_shape
            ):
                raise ValueError("compact polynomial tile data must match its window")
            if (
                difference.device != scratch.device
                or support.device != scratch.device
                or difference.dtype != scratch.dtype
            ):
                raise ValueError(
                    "compact polynomial tiles and scratch must share device/dtype"
                )
            if self._layout is not None and (
                seen >= len(self._layout) or self._layout[seen] != window
            ):
                raise ValueError(
                    "compact polynomial tile factory changed between passes"
                )
            seen += 1
            yield y0, y1, x0, x1, difference, support
        if self._layout is not None and seen != len(self._layout):
            raise ValueError("compact polynomial tile factory changed between passes")

    def tiles(self) -> Iterator[DifferenceTile]:
        for y0, y1, x0, x1, difference, support in self._checked_tiles():
            valid = support.to(dtype=torch.bool)
            yield y0, y1, x0, x1, torch.where(valid, difference, 0.0), valid

    def median(
        self, transform: Callable[[Tensor, tuple[int, int, int, int]], Tensor]
    ) -> Tensor:
        scratch = self._scratch
        for y0, y1, x0, x1, values, valid in self.tiles():
            scratch[y0:y1, x0:x1].copy_(
                torch.where(valid, transform(values, (y0, y1, x0, x1)), torch.inf)
            )
        # NumPy's in-place 1-D introselect works directly on the disk-backed
        # scratch mapping with bounded auxiliary memory.
        lower, upper = (self.count - 1) // 2, self.count // 2
        ordered = scratch.detach().reshape(-1).numpy()
        ordered.partition((lower, upper))
        middle = scratch.new_tensor([ordered[lower].item(), ordered[upper].item()])
        return middle.mean()


class PolynomialSkyModel:
    """2D polynomial sky background from a robust weighted least-squares fit.

    Fits a Chebyshev polynomial of given *order* to the image pixels. The robust
    weights of the chosen *statistic* measure each pixel's distance from the
    fitted surface, so the fit alternates between surface, scale (MAD) and
    weights until the surface moves by less than a tenth of its standard error.
    Outliers are then recognised on top of any gradient the surface can follow.
    ``"tukey"`` starts from the converged ``"huber"`` surface.

    Masked and non-finite pixels do not enter the fit; the surface is evaluated
    everywhere. The memory beyond a few image planes does not depend on *order*.

    Parameters
    ----------
    order
        Maximum polynomial degree (total degree, not per-axis).  Order
        2 fits ``1, x, y, x*y, x^2, y^2`` (6 terms).
    statistic
        Robust weight function: ``"huber"`` (default) or ``"tukey"``.
    """

    def __init__(
        self,
        *,
        order: int = 3,
        statistic: str = "huber",
    ):
        if statistic not in ("huber", "tukey"):
            raise ValueError(
                f"unknown statistic '{statistic}'; choose 'huber' or 'tukey'"
            )
        if order < 0:
            raise ValueError(f"order must be >= 0, got {order}")
        self.order = order
        self.statistic = statistic

    def fit_compact(
        self,
        tile_factory: DifferenceTileFactory,
        *,
        image_shape: tuple[int, int],
        scratch: Tensor,
    ) -> CompactPolynomialSkyModel:
        """Fit robust coefficients from replayable tiles using one spill plane.

        The tile factory is replayed for the scale and normal-equation passes of
        every reweighting. Only polynomial-sized matrices and one tile are live
        in memory; ``scratch`` supplies exact medians without a rendered model
        plane.
        """

        height, width = int(image_shape[0]), int(image_shape[1])
        if height <= 0 or width <= 0:
            raise ValueError("compact polynomial image shape must be positive")
        if tuple(scratch.shape) != (height, width) or not scratch.is_floating_point():
            raise ValueError(
                "compact polynomial scratch must be a floating image-sized tensor"
            )
        if scratch.device.type != "cpu" or not scratch.is_contiguous():
            raise ValueError(
                "compact polynomial scratch must be contiguous CPU storage"
            )
        pixels = _TiledPixels(tile_factory, (height, width), scratch)
        if pixels.count == 0:
            raise ValueError("overlap support must contain at least one pixel")
        return CompactPolynomialSkyModel(
            coefficients=self._fit_coefficients(pixels, (height, width)),
            image_shape=(height, width),
            order=self.order,
        )

    def _fit_coefficients(
        self, pixels: _Pixels, image_shape: tuple[int, int]
    ) -> Tensor:
        """Converged coefficients in the order of :func:`_degree_pairs`."""
        matrix = self._fit(pixels, image_shape)
        return matrix[_degree_pairs(self.order, matrix.device)].to(pixels.dtype)

    def __call__(
        self,
        image: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        height, width = int(image.shape[-2]), int(image.shape[-1])
        valid = torch.isfinite(image)
        if mask is not None:
            valid = valid & ~mask.to(dtype=torch.bool)
        matrix = self._fit(_ImagePixels(image, valid), (height, width))
        return _render_chebyshev(
            matrix, (height, width), (0, height, 0, width), dtype=image.dtype
        )

    def _fit(self, pixels: _Pixels, image_shape: tuple[int, int]) -> Tensor:
        """Converged coefficient matrix ``[row degree, column degree]``."""
        order = self.order
        n_terms = (order + 1) * (order + 2) // 2
        if pixels.count < n_terms:
            raise ValueError(
                f"not enough valid pixels ({pixels.count}) for "
                f"{n_terms} polynomial parameters"
            )
        work = torch.float32 if pixels.device.type == "mps" else torch.float64

        def spread(matrix: Tensor) -> Tensor:
            return MAD_TO_SIGMA * pixels.median(
                lambda values, window: (
                    values
                    - _render_chebyshev(matrix, image_shape, window, dtype=pixels.dtype)
                ).abs()
            )

        weight_fn = huber_weights
        with torch.no_grad():
            matrix = torch.zeros(
                (order + 1, order + 1), device=pixels.device, dtype=work
            )
            matrix[0, 0] = pixels.median(lambda values, _: values)
            sigma = spread(matrix)
            standard_error = (n_terms / pixels.count) ** 0.5
            stages = [huber_weights]
            if self.statistic == "tukey":
                stages.append(tukey_weights)
            for weight_fn in stages:
                for _ in range(_MAX_REWEIGHTINGS):
                    if float(sigma) == 0.0:
                        break  # at least half the pixels lie on the surface
                    step = self._reweighted_step(
                        pixels, image_shape, matrix, sigma, weight_fn
                    )
                    matrix = matrix + step
                    rounding = torch.finfo(pixels.dtype).eps * matrix.abs().sum()
                    sigma = spread(matrix)
                    if float(step.abs().sum()) <= max(
                        0.1 * standard_error * float(sigma), float(rounding)
                    ):
                        break
        if torch.is_grad_enabled():
            # One differentiable step at the converged weights: its value is below
            # the tolerance and its derivative is that of the weighted fit.
            matrix = matrix + self._reweighted_step(
                pixels, image_shape, matrix, sigma, weight_fn
            )
        return matrix

    def _reweighted_step(
        self,
        pixels: _Pixels,
        image_shape: tuple[int, int],
        matrix: Tensor,
        sigma: Tensor,
        weight_fn: Callable[[Tensor, Tensor], Tensor],
    ) -> Tensor:
        """Weighted least-squares update of *matrix* from the current residuals.

        ``T_a T_b = (T_{a+b} + T_{|a-b|}) / 2`` turns the normal matrix into
        separable weighted moments up to degree ``2 * order``, so no
        pixels-by-terms design matrix is formed.
        """
        order = self.order
        height, width = image_shape
        work, device = matrix.dtype, matrix.device
        moments = matrix.new_zeros((2 * order + 1, 2 * order + 1))
        rhs = matrix.new_zeros((order + 1, order + 1))
        for y0, y1, x0, x1, values, valid in pixels.tiles():
            residual = values - _render_chebyshev(
                matrix, image_shape, (y0, y1, x0, x1), dtype=pixels.dtype
            )
            with torch.no_grad():
                weight = torch.where(valid, weight_fn(residual, sigma), 0.0)
            rows = _chebyshev_basis_1d(
                torch.arange(y0, y1, device=device, dtype=work), height, 2 * order
            )
            columns = _chebyshev_basis_1d(
                torch.arange(x0, x1, device=device, dtype=work), width, 2 * order
            ).to(pixels.dtype)
            moments = moments + rows.T @ (weight @ columns).to(work)
            rhs = rhs + rows[:, : order + 1].T @ (
                (weight * residual) @ columns[:, : order + 1]
            ).to(work)
        i, j = _degree_pairs(order, device)
        row_sum, row_gap = i[:, None] + i, (i[:, None] - i).abs()
        column_sum, column_gap = j[:, None] + j, (j[:, None] - j).abs()
        normal = 0.25 * (
            moments[row_sum, column_sum]
            + moments[row_sum, column_gap]
            + moments[row_gap, column_sum]
            + moments[row_gap, column_gap]
        )
        # The pseudo-inverse gives the minimum-norm update when the support cannot
        # determine every term, for example a single row of pixels.
        inverse = torch.linalg.pinv(normal.cpu(), hermitian=True).to(device)
        return _coefficient_matrix(inverse @ rhs[i, j], order)

    def estimate(
        self,
        image: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        return self.__call__(image, mask)
