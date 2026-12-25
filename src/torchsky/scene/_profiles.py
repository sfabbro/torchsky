"""Render known sources through the PSF of one exposure.

The PSF of an exposure is its *effective* PSF: the flux that a unit point source
puts in a pixel, as a function of the offset between the two. Every morphology is
reduced to that response. A point source is the response itself at its sub-pixel
offset. A Gaussian through a Gaussian PSF has a closed form. Any other profile is
a set of weighted points where it varies faster than the pixel grid can follow,
plus a smooth remainder sampled at the pixel centres. No step moves flux to a
neighbouring pixel, so the total flux and the width of a source do not depend on
where it falls on the grid.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
import math

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from ..device import _to
from ..map.operators.psf import _learned_cells, _normalized_kernel2d
from ..map.operators.psf import _require_frozen_learned_psf

Window = tuple[int, int, int, int]  # y0, y1, x0, x1 of a pixel rectangle

# Interpolation of a tabulated PSF: sinc under an exponential-of-semicircle window.
# With 6 pixels and shape 8 a Gaussian PSF of sigma 1 pixel is shifted by any
# sub-pixel offset with a matched-filter flux error below 1e-3 (1e-4 at sigma 1.5).
_SINC_RADIUS = 6
_SINC_SHAPE = 8.0
# A Gaussian this wide (pixels) has no power beyond the Nyquist frequency at 1e-5.
_SMOOTH_SIGMA = 1.5
# Radius (pixels, along the minor axis) that separates the points of a Sersic
# profile from its smooth remainder, and the largest radius the points need.
_CORE_RADIUS = 3.0
_CORE_EXTENT = 2.0


def _sinc_weight(offset: Tensor) -> Tensor:
    t = 1.0 - (offset / _SINC_RADIUS).square()
    inside = t > 0
    window = torch.exp(
        _SINC_SHAPE * (torch.sqrt(torch.where(inside, t, torch.ones_like(t))) - 1.0)
    )
    return torch.where(inside, torch.sinc(offset) * window, torch.zeros_like(t))


@lru_cache(maxsize=4)
def _legendre(count: int) -> tuple[list[float], list[float]]:
    """Gauss-Legendre nodes and weights on ``[0, 1]``."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return (0.5 * (nodes + 1.0)).tolist(), (0.5 * weights).tolist()


class ExposurePSF:
    """The effective PSF of one exposure, evaluated on windows of its pixel grid."""

    def __init__(
        self,
        spec: object | None,
        image_shape: tuple[int, int],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.dtype = dtype
        self.device = device
        self.mode = str(getattr(spec, "mode", "none")) if spec is not None else "none"
        self.sigma = 0.0
        self.kernel: Tensor | None = None
        self.cells: list[tuple] = []
        self.halo = (0, 0)
        if self.mode == "gaussian_sigma_pix":
            self.sigma = float(getattr(spec, "sigma_pix"))
            radius = max(1, math.ceil(6.0 * self.sigma))
            self.halo = (radius, radius)
        elif self.mode == "kernel2d":
            reference = torch.empty(0, dtype=dtype, device=device)
            self.kernel = _normalized_kernel2d(reference, getattr(spec, "kernel2d"))
            self.halo = (
                int(self.kernel.shape[0]) // 2,
                int(self.kernel.shape[1]) // 2,
            )
        elif self.mode == "learned_lowrank":
            _require_frozen_learned_psf(spec)
            with torch.no_grad():
                self.cells = _learned_cells(
                    spec, int(image_shape[0]), int(image_shape[1]), dtype, device
                )
            self.halo = (self.cells[0][6], self.cells[0][7])
        elif self.mode != "none":
            raise ValueError(f"unsupported PSF mode {self.mode!r}")

    def _axis(self, centre: Tensor, start: int, stop: int) -> Tensor:
        """Response of pixels ``start..stop`` to unit points at ``centre``: (N, pixels).

        Each row is divided by its sum over the whole pixel lattice, so a point
        keeps its flux at every sub-pixel offset.
        """
        pixels = torch.arange(start, stop, dtype=centre.dtype, device=centre.device)
        offset = pixels - centre[:, None]
        if self.mode == "none":
            return (1.0 - offset.abs()).clamp_min(0.0)
        gaussian = self.mode == "gaussian_sigma_pix"
        radius = self.halo[0] + 1 if gaussian else _SINC_RADIUS + 1
        lattice = torch.arange(
            -radius, radius + 1, dtype=centre.dtype, device=centre.device
        )
        phase = lattice - (centre - centre.detach().round())[:, None]
        if gaussian:
            # In logarithms, because a very narrow PSF underflows between pixels.
            total = torch.logsumexp(-0.5 * (phase / self.sigma).square(), 1, True)
            return torch.exp(-0.5 * (offset / self.sigma).square() - total)
        return _sinc_weight(offset) / _sinc_weight(phase).sum(dim=1, keepdim=True)

    def points(
        self,
        x: Tensor,
        y: Tensor,
        weight: Tensor,
        window: Window,
        *,
        chunk_size: int | None = None,
    ) -> Tensor:
        """Sum of the responses to points at pixel positions ``x``, ``y``."""
        y0, y1, x0, x1 = window
        if self.kernel is not None and x.numel() == 1:
            # One point: interpolate the kernel instead of convolving the window.
            ky, kx = self.halo
            rows = self._axis(y, y0 - ky, y1 + ky)[0]
            columns = self._axis(x, x0 - kx, x1 + kx)[0]
            left = rows.unfold(0, 2 * ky + 1, 1)
            right = columns.unfold(0, 2 * kx + 1, 1)
            return weight[0] * (left @ self.kernel.flip(-2, -1) @ right.T)
        direct = self.mode in ("gaussian_sigma_pix", "none")
        ky, kx = (0, 0) if direct else self.halo
        step = x.numel() if chunk_size is None else max(1, int(chunk_size))
        image: Tensor | None = None
        for start in range(0, x.numel(), max(step, 1)):
            part = slice(start, start + step)
            rows = self._axis(y[part], y0 - ky, y1 + ky)
            columns = self._axis(x[part], x0 - kx, x1 + kx)
            piece = (weight[part, None] * rows).T @ columns
            image = piece if image is None else image + piece
        if image is None:
            return x.new_zeros((y1 - y0, x1 - x0))
        return image if direct else self._convolve(image, window)

    def smooth(
        self, profile: Callable[[Tensor, Tensor], Tensor], window: Window
    ) -> Tensor:
        """Convolve ``profile(x, y)``, sampled at the pixel centres, with the PSF."""
        y0, y1, x0, x1 = window
        ky, kx = self.halo
        yy, xx = torch.meshgrid(
            torch.arange(y0 - ky, y1 + ky, dtype=self.dtype, device=self.device),
            torch.arange(x0 - kx, x1 + kx, dtype=self.dtype, device=self.device),
            indexing="ij",
        )
        return self._convolve(profile(xx, yy), window)

    def _convolve(self, image: Tensor, window: Window) -> Tensor:
        """Convolve an image of ``window`` grown by the halo; return the window."""
        y0, y1, x0, x1 = window
        batched = image[None, None]
        if self.mode == "none":
            return image
        if self.mode == "gaussian_sigma_pix":
            radius = self.halo[0]
            offset = torch.arange(
                -radius, radius + 1, dtype=image.dtype, device=image.device
            )
            line = torch.exp(-0.5 * (offset / self.sigma).square())
            line = line / line.sum()
            out = F.conv2d(batched, line.view(1, 1, 1, -1))
            return F.conv2d(out, line.view(1, 1, -1, 1))[0, 0]
        if self.kernel is not None:
            kernel = _to(self.kernel, image.device, image.dtype)
            return F.conv2d(batched, kernel.flip(-2, -1)[None, None])[0, 0]
        out = image.new_zeros((y1 - y0, x1 - x0))
        total = torch.zeros_like(out)
        ky, kx = self.halo
        for wy0, wy1, wx0, wx1, weight, kernel, _, _ in self.cells:
            top, bottom = max(y0, wy0), min(y1, wy1)
            left, right = max(x0, wx0), min(x1, wx1)
            if top >= bottom or left >= right:
                continue
            piece = F.conv2d(
                batched[
                    ...,
                    top - y0 : bottom - y0 + 2 * ky,
                    left - x0 : right - x0 + 2 * kx,
                ],
                kernel[None, None],
            )[0, 0]
            share = weight[top - wy0 : bottom - wy0, left - wx0 : right - wx0]
            padding = (left - x0, x1 - right, top - y0, y1 - bottom)
            out = out + F.pad(piece * share, padding)
            total = total + F.pad(share, padding)
        return out / total.clamp_min(torch.finfo(out.dtype).tiny)

    def gaussian(
        self, x: Tensor, y: Tensor, covariance: Tensor, window: Window
    ) -> Tensor:
        """Unit-flux Gaussian of pixel ``covariance`` centred on ``x``, ``y``."""
        variance = covariance
        if self.mode == "gaussian_sigma_pix":
            variance = covariance + self.sigma**2 * torch.eye(
                2, dtype=covariance.dtype, device=covariance.device
            )

        def density(xx: Tensor, yy: Tensor) -> Tensor:
            a, b, c = variance[0, 0], variance[0, 1], variance[1, 1]
            determinant = a * c - b * b
            dx, dy = xx - x, yy - y
            form = (c * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / determinant
            return torch.exp(-0.5 * form) / (2.0 * math.pi * torch.sqrt(determinant))

        if self.mode == "gaussian_sigma_pix":
            y0, y1, x0, x1 = window
            yy, xx = torch.meshgrid(
                torch.arange(y0, y1, dtype=x.dtype, device=x.device),
                torch.arange(x0, x1, dtype=x.dtype, device=x.device),
                indexing="ij",
            )
            return density(xx, yy)
        a, b, c = (float(v) for v in covariance.detach()[[0, 0, 1], [0, 1, 1]])
        mean, half = 0.5 * (a + c), math.hypot(0.5 * (a - c), b)
        major, minor = math.sqrt(mean + half), math.sqrt(max(mean - half, 0.0))
        if minor >= _SMOOTH_SIGMA:
            return self.smooth(density, window)
        # Points on a lattice along the axes of the ellipse. A Gaussian summed on a
        # lattice finer than its width converges faster than any power of the step.
        root = torch.linalg.cholesky(covariance)
        angle = 0.5 * math.atan2(2.0 * b, a - c)
        axes = covariance.new_tensor(
            [
                [math.cos(angle) * major, -math.sin(angle) * minor],
                [math.sin(angle) * major, math.cos(angle) * minor],
            ]
        )
        unit = []
        for scale in (major, minor):
            step = 0.7 * min(1.0, 1.0 / max(scale, 1.0e-3))
            count = math.ceil(5.0 / step)
            unit.append(
                step * torch.arange(-count, count + 1, dtype=x.dtype, device=x.device)
            )
        u, v = torch.meshgrid(unit[0], unit[1], indexing="ij")
        nodes = torch.stack((u.reshape(-1), v.reshape(-1)))
        weight = torch.exp(-0.5 * nodes.square().sum(dim=0))
        # ``axes`` is a square root of the covariance; carry its gradient through
        # the Cholesky factor, which differs from it by a fixed rotation.
        rotation = torch.linalg.solve_triangular(root.detach(), axes, upper=False)
        offset = root @ (rotation @ nodes)
        return self.points(x + offset[0], y + offset[1], weight / weight.sum(), window)

    def sersic(
        self,
        x: Tensor,
        y: Tensor,
        pixel_from_unit: Tensor,
        index: Tensor,
        window: Window,
    ) -> Tensor:
        """Unit-flux Sersic profile; ``pixel_from_unit`` maps the unit circle to the
        half-light ellipse in pixels."""
        b = sersic_b(index)
        log_total = (
            math.log(2.0 * math.pi)
            + torch.log(index)
            + torch.lgamma(2.0 * index)
            - 2.0 * index * torch.log(b)
        )
        p, q, r, s = (float(v) for v in pixel_from_unit.detach().reshape(-1))
        mean = 0.5 * (p * p + q * q + r * r + s * s)
        area = abs(p * s - q * r)
        major = math.sqrt(mean + math.sqrt(max(mean * mean - area * area, 0.0)))
        minor = area / major
        core = _CORE_RADIUS / minor
        radius, theta, share = _sersic_core(index, b, log_total, core, major)
        offset = pixel_from_unit @ torch.stack(
            (radius * torch.cos(theta), radius * torch.sin(theta))
        )
        image = self.points(x + offset[0], y + offset[1], share, window)
        inverse = torch.linalg.inv(pixel_from_unit)
        jacobian = torch.linalg.det(inverse).abs()

        def remainder(xx: Tensor, yy: Tensor) -> Tensor:
            dx, dy = xx - x, yy - y
            radius2 = (inverse[0, 0] * dx + inverse[0, 1] * dy).square() + (
                inverse[1, 0] * dx + inverse[1, 1] * dy
            ).square()
            empty = radius2 <= 0
            safe = torch.where(empty, torch.ones_like(radius2), radius2)
            density = torch.exp(-b * safe.pow(0.5 / index) - log_total)
            outside = -torch.expm1(-(safe / core**2).square())
            return torch.where(
                empty, torch.zeros_like(density), jacobian * density * outside
            )

        return image + self.smooth(remainder, window)


def sersic_b(index: Tensor) -> Tensor:
    """The ``b`` that puts half the flux of a Sersic profile inside its radius.

    Newton steps on the incomplete gamma function, from the asymptotic series of
    Ciotti & Bertin (1999). The gradient is that of the implicit equation.
    """

    def enclosed(a: Tensor, b: Tensor) -> Tensor:
        return torch.special.gammainc(a, b)

    with torch.no_grad():
        n = _to(index.detach(), "cpu", torch.float64)
        a = 2.0 * n
        b = a - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n.square())
        for _ in range(6):
            density = torch.exp((a - 1.0) * torch.log(b) - b - torch.lgamma(a))
            b = b - (enclosed(a, b) - 0.5) / density
        density = torch.exp((a - 1.0) * torch.log(b) - b - torch.lgamma(a))
        h = 1.0e-5 * a
        slope = -(enclosed(a + h, b) - enclosed(a - h, b)) / (h * density)
        value = _to(b, index.device, index.dtype)
        slope = _to(slope, index.device, index.dtype)
    return value + slope * (index - index.detach())


def _sersic_core(
    index: Tensor, b: Tensor, log_total: Tensor, core: float, pixels: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Points that carry ``S(r) exp(-(r / core)**4)`` of a unit-flux profile.

    ``r`` is in half-light radii and ``pixels`` is the largest number of pixels
    per half-light radius. Rings follow Gauss-Legendre panels that double in
    width from a hundredth of a pixel up to 3 pixels, which resolves the cusp of
    any index. Points on a ring are closer than the PSF can tell apart.
    """
    dtype, device = index.dtype, index.device
    first, last, widest = 0.01 / pixels, _CORE_EXTENT * core, 3.0 / pixels
    edges = [first]
    while edges[-1] < last:
        edges.append(min(edges[-1] + min(edges[-1], widest), last))
    nodes, weights = _legendre(6)
    node = torch.tensor(nodes, dtype=dtype, device=device)
    weight = torch.tensor(weights, dtype=dtype, device=device)
    edge = torch.tensor(edges, dtype=dtype, device=device)
    width = edge[1:] - edge[:-1]
    ring = (edge[:-1, None] + width[:, None] * node).reshape(-1)
    measure = (width[:, None] * weight).reshape(-1)
    share = (
        2.0
        * math.pi
        * ring
        * measure
        * torch.exp(-b * ring.pow(1.0 / index) - log_total - (ring / core) ** 4)
    )
    # Everything inside the first ring sits at the centre. The substitution
    # r = first * t**p makes the integrand smooth for a cusp of any index.
    nodes, weights = _legendre(16)
    t = torch.tensor(nodes, dtype=dtype, device=device)
    power = max(float(index.detach()), 1.0)
    centre = (
        torch.tensor(weights, dtype=dtype, device=device)
        * (2.0 * math.pi * power * first**2)
        * t ** (2.0 * power - 1.0)
        * torch.exp(-b * (first * t**power).pow(1.0 / index) - log_total)
    ).sum()
    count = torch.ceil(4.5 * ring * pixels + 12.0).to(torch.int64)
    owner = torch.repeat_interleave(torch.arange(ring.numel(), device=device), count)
    begin = torch.cumsum(count, dim=0) - count
    step = torch.arange(owner.numel(), device=device) - begin[owner]
    angle = 2.0 * math.pi * (step.to(dtype) + 0.5 * (owner % 2)) / count[owner]
    return (
        torch.cat((ring[owner], ring.new_zeros(1))),
        torch.cat((angle, angle.new_zeros(1))),
        torch.cat(((share / count)[owner], centre[None])),
    )


__all__ = ["ExposurePSF", "Window", "sersic_b"]
