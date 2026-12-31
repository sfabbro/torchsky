"""Trailed point-source rendering on native detector pixels.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**What this tests.** A moving point source of total flux ``f`` whose detector position
sweeps linearly across the exposure from ``c - d/2`` to ``c + d/2`` (centre
``c = (x, y)``, displacement ``d = (dx, dy)`` in native pixels) deposits pixel-integrated
light

.. math::

    I(p) = f \\int_{-1/2}^{1/2} h\\bigl(p;\\, c + u\\,d\\bigr)\\, du,

where ``h(p; x, y) = \\sum_q c_q(x, y)\\, h_q(p - x, p - y)`` is a tabulated, possibly
spatially varying PSF.

This integral is evaluated by composite Gauss-Legendre quadrature over ``u`` in
``[-1/2, 1/2]``, delegating image rendering to :class:`~torchsky.experimental.render.Renderer`.
Because the quadrature weights sum to unity and every sub-pixel phase of ``Renderer``
preserves flux, total rendered flux is conserved to floating-point precision for any trail
length, angle, and sub-pixel position, with exact algebraic transpose and end-to-end
autograd gradients with respect to centres, displacements, and amplitudes.

For native-pixel matched photometry along a trail, pass ``dx`` and ``dy`` directly to
:meth:`torchsky.experimental.matched.MatchedExposure.at` or
:func:`torchsky.experimental.matched.matched_values`.

**Conventions.** Positions and displacements are in 0-indexed native detector pixels,
``x`` along columns and ``y`` along rows. ``displacement = (0, 0)`` reduces identically to
a stationary point source.

**Promotion needs**: parity against dense time-averaged point rendering to better than
``1e-5``, exact flux recovery on trailed sources injected into real exposures with bad
columns and spatially varying PSFs, and CPU/GPU benchmarks in ``torchsky-harness``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ..device import _to
from .record import Response
from .render import PSFModes, Renderer

__all__ = ["TrailedRenderer"]


def _gauss_legendre_segment(
    n_segments: int = 1,
    order: int = 4,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor]:
    """Composite Gauss-Legendre nodes ``u`` in ``(-0.5, 0.5)`` and weights ``w`` summing to 1.

    Computed in pure PyTorch via Golub-Welsch eigendecomposition of the Jacobi matrix.

    Args:
        n_segments: positive number of equal subintervals of ``[-0.5, 0.5]``.
        order: Gauss-Legendre polynomial order per subinterval (``>= 1``).
        device: target device.
        dtype: floating-point dtype.

    Returns:
        ``(nodes, weights)``, each of shape ``(n_segments * order,)``.
    """
    if (
        isinstance(n_segments, bool)
        or not isinstance(n_segments, int)
        or n_segments < 1
    ):
        raise ValueError("n_segments must be a positive integer")
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")

    dev = torch.device(device) if device is not None else torch.device("cpu")
    if order == 1:
        base_x = torch.zeros(1, dtype=torch.float64, device=dev)
        base_w = torch.ones(1, dtype=torch.float64, device=dev)
    else:
        idx = torch.arange(1, order, dtype=torch.float64, device=dev)
        beta = idx / torch.sqrt(4.0 * idx * idx - 1.0)
        jacobi = torch.zeros((order, order), dtype=torch.float64, device=dev)
        jacobi.diagonal(1).copy_(beta)
        jacobi.diagonal(-1).copy_(beta)
        eigvals, eigvecs = torch.linalg.eigh(jacobi)
        # eigvals in (-1, 1); weights on [-1, 1] are 2 * v[0]^2, so on unit length are v[0]^2
        base_x = 0.5 * eigvals
        base_w = eigvecs[0].square()
        base_w = base_w / base_w.sum()

    seg_width = 1.0 / float(n_segments)
    seg_centres = (
        torch.arange(n_segments, dtype=torch.float64, device=dev) + 0.5
    ) * seg_width - 0.5
    nodes = (seg_centres[:, None] + seg_width * base_x[None, :]).reshape(-1)
    weights = (base_w[None, :] * seg_width).expand(n_segments, order).reshape(-1)
    return nodes.to(dtype=dtype), weights.to(dtype=dtype)


def _trail_quadrature(
    max_length_px: float,
    *,
    step_px: float = 1.5,
    order: int = 4,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor]:
    """Choose composite Gauss-Legendre quadrature nodes and weights for a trail length.

    For ``max_length_px == 0`` returns a single midpoint node ``(u=[0], w=[1])``.
    Otherwise divides the trail into ``ceil(max_length_px / step_px)`` equal segments
    with ``order``-point Gauss-Legendre quadrature per segment.
    """
    if not (math.isfinite(max_length_px) and max_length_px >= 0.0):
        raise ValueError("max_length_px must be finite and nonnegative")
    if not (math.isfinite(step_px) and step_px > 0.0):
        raise ValueError("step_px must be positive and finite")
    if max_length_px == 0.0:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        return (
            torch.zeros(1, dtype=dtype, device=dev),
            torch.ones(1, dtype=dtype, device=dev),
        )
    n_segments = max(1, int(math.ceil(max_length_px / step_px)))
    return _gauss_legendre_segment(n_segments, order, device=device, dtype=dtype)


class TrailedRenderer:
    """Render linearly moving point sources through a tabulated PSF onto native pixels.

    Wraps :class:`~torchsky.experimental.render.Renderer` with composite Gauss-Legendre
    time quadrature, preserving exact total flux, exact algebraic transpose, and full
    autograd gradients with respect to centres, displacements, and amplitudes.

    Args:
        psf: :class:`~torchsky.experimental.render.PSFModes` tabulated blur.
        shape: ``(H, W)`` detector shape in native pixels.
        step_px: default maximum segment length (native pixels) per Gauss-Legendre subinterval.
        order: default Gauss-Legendre order per subinterval (default ``4``).
        oversample: forwarded to :class:`~torchsky.experimental.render.Renderer`.
        placement_sigma: forwarded to :class:`~torchsky.experimental.render.Renderer`.
        pad: forwarded to :class:`~torchsky.experimental.render.Renderer`.
        levels: forwarded to :class:`~torchsky.experimental.render.Renderer`.
        stencil_radius: forwarded to :class:`~torchsky.experimental.render.Renderer`.
        device: target device.
        dtype: working floating-point dtype.
    """

    def __init__(
        self,
        psf: PSFModes,
        shape: tuple[int, int],
        *,
        step_px: float = 1.5,
        order: int = 4,
        oversample: int = 3,
        placement_sigma: float = 0.95,
        pad: int | None = None,
        levels: int = 4,
        stencil_radius: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if not (math.isfinite(step_px) and step_px > 0.0):
            raise ValueError("step_px must be positive and finite")
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError("order must be a positive integer")
        self.renderer = Renderer(
            psf,
            shape,
            oversample=oversample,
            placement_sigma=placement_sigma,
            pad=pad,
            levels=levels,
            stencil_radius=stencil_radius,
            device=device,
            dtype=dtype,
        )
        self.step_px = float(step_px)
        self.order = int(order)

    @property
    def shape(self) -> tuple[int, int]:
        return self.renderer.shape

    @property
    def device(self) -> torch.device:
        return self.renderer.device

    @property
    def dtype(self) -> torch.dtype:
        return self.renderer.dtype

    @property
    def n_modes(self) -> int:
        return self.renderer.n_modes

    def _expand_trails(
        self,
        centers: Tensor,
        displacements: Tensor,
        *,
        step_px: float | None = None,
        order: int | None = None,
    ) -> tuple[Tensor, Tensor, int]:
        if centers.ndim != 2 or centers.shape[1] != 2:
            raise ValueError("centers must have shape (N, 2)")
        if displacements.shape != centers.shape:
            raise ValueError("displacements must match centers shape (N, 2)")
        c = _to(centers, self.device, self.dtype)
        d = _to(displacements, self.device, self.dtype)
        if c.shape[0] == 0:
            return c, torch.empty(0, dtype=self.dtype, device=self.device), 0
        if not (bool(torch.isfinite(c).all()) and bool(torch.isfinite(d).all())):
            raise ValueError("centers and displacements must be finite")
        lengths = torch.linalg.vector_norm(d.detach(), dim=-1)
        max_len = float(lengths.max().item())
        u, w = _trail_quadrature(
            max_len,
            step_px=self.step_px if step_px is None else step_px,
            order=self.order if order is None else order,
            device=self.device,
            dtype=self.dtype,
        )
        # (N, K, 2) -> (N * K, 2)
        sub_c = c[:, None, :] + u[None, :, None] * d[:, None, :]
        return sub_c.reshape(-1, 2), w, int(u.numel())

    def render(
        self,
        centers: Tensor,
        displacements: Tensor,
        amplitudes: Tensor,
        *,
        response: Response | None = None,
        step_px: float | None = None,
        order: int | None = None,
    ) -> Tensor:
        """Render ``N`` trailed point sources into an ``(H, W)`` image.

        Args:
            centers: ``(N, 2)`` trail midpoints ``(x, y)`` in native pixels.
            displacements: ``(N, 2)`` full exposure motions ``(dx, dy)`` in native pixels.
            amplitudes: ``(N,)`` total fluxes (mode 0, or spatially weighted via ``response``)
                or ``(N, Q)`` per-mode amplitudes.
            response: optional :class:`~torchsky.experimental.record.Response` whose spatially
                varying PSF weights are evaluated at every quadrature node along each trail
                when ``amplitudes`` has shape ``(N,)``.
            step_px: override quadrature segment length (native pixels).
            order: override Gauss-Legendre order per segment.

        Returns:
            ``(H, W)`` rendered native-pixel image.
        """
        n = centers.shape[0]
        if n == 0:
            return torch.zeros(self.shape, dtype=self.dtype, device=self.device)
        sub_c, w, k = self._expand_trails(
            centers, displacements, step_px=step_px, order=order
        )
        amp = _to(amplitudes, self.device, self.dtype)
        if amp.ndim == 1:
            if amp.shape[0] != n:
                raise ValueError("1D amplitudes must have length N")
            if response is not None:
                coeffs = response._coefficients(
                    sub_c[:, 0].to(torch.float64), sub_c[:, 1].to(torch.float64)
                ).to(dtype=self.dtype)
                sub_flux = (amp[:, None] * w[None, :]).reshape(-1, 1)
                sub_amp = sub_flux * coeffs
            elif self.n_modes == 1:
                sub_amp = (amp[:, None] * w[None, :]).reshape(-1, 1)
            else:
                sub_amp = torch.zeros(
                    (n * k, self.n_modes), dtype=self.dtype, device=self.device
                )
                sub_amp[:, 0] = (amp[:, None] * w[None, :]).reshape(-1)
        elif amp.ndim == 2:
            if amp.shape != (n, self.n_modes):
                raise ValueError(
                    f"2D amplitudes must have shape ({n}, {self.n_modes}), got {tuple(amp.shape)}"
                )
            if response is not None:
                raise ValueError("pass 1D flux amplitudes when response is provided")
            sub_amp = (amp[:, None, :] * w[None, :, None]).reshape(-1, self.n_modes)
        else:
            raise ValueError("amplitudes must have shape (N,) or (N, Q)")
        zeros_cov = torch.zeros((n * k, 2, 2), dtype=self.dtype, device=self.device)
        return self.renderer.forward(sub_c, zeros_cov, sub_amp)

    __call__ = render

    def render_endpoints(
        self,
        start: Tensor,
        end: Tensor,
        amplitudes: Tensor,
        *,
        response: Response | None = None,
        step_px: float | None = None,
        order: int | None = None,
    ) -> Tensor:
        """Render ``N`` trailed point sources specified by start and end positions ``(N, 2)``."""
        return self.render(
            0.5 * (start + end),
            end - start,
            amplitudes,
            response=response,
            step_px=step_px,
            order=order,
        )

    def adjoint(
        self,
        centers: Tensor,
        displacements: Tensor,
        image: Tensor,
        *,
        response: Response | None = None,
        step_px: float | None = None,
        order: int | None = None,
    ) -> Tensor:
        """Exact algebraic transpose of :meth:`render` with respect to ``amplitudes``.

        Returns shape ``(N,)`` when ``response`` is provided, otherwise ``(N, Q)``.
        """
        n = centers.shape[0]
        if n == 0:
            shape = (0,) if response is not None else (0, self.n_modes)
            return torch.empty(shape, dtype=self.dtype, device=self.device)
        sub_c, w, k = self._expand_trails(
            centers, displacements, step_px=step_px, order=order
        )
        zeros_cov = torch.zeros((n * k, 2, 2), dtype=self.dtype, device=self.device)
        sub_adj = self.renderer.adjoint(sub_c, zeros_cov, image)  # (N*K, Q)
        if response is not None:
            coeffs = response._coefficients(
                sub_c[:, 0].to(torch.float64), sub_c[:, 1].to(torch.float64)
            ).to(dtype=self.dtype)
            node_val = (sub_adj * coeffs).sum(dim=-1).reshape(n, k)
            return (node_val * w[None, :]).sum(dim=1)
        return (sub_adj.reshape(n, k, self.n_modes) * w[None, :, None]).sum(dim=1)
