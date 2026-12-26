"""Trailed point-source rendering and matched photometry on native detector pixels.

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
``[-1/2, 1/2]``, delegating image rendering to :class:`~torchsky.experimental.render.Renderer`
and matched sums to the exact native-pixel PSF model of
:class:`~torchsky.experimental.matched.MatchedExposure`. Because the quadrature weights
sum to unity and every sub-pixel phase of ``Renderer`` preserves flux, total rendered flux
is conserved to floating-point precision for any trail length, angle, and sub-pixel
position, with exact algebraic transpose and end-to-end autograd gradients with respect to
centres, displacements, and amplitudes.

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
import torch.nn.functional as F
from torch import Tensor

from ..device import _to
from .matched import MatchedExposure, MatchedValues, _spline1d_weights
from .record import Exposure, Response
from .render import PSFModes, Renderer

__all__ = [
    "TrailedRenderer",
    "gauss_legendre_segment",
    "trail_quadrature",
    "trailed_matched_values",
]


def gauss_legendre_segment(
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


def trail_quadrature(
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
    return gauss_legendre_segment(n_segments, order, device=device, dtype=dtype)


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
        u, w = trail_quadrature(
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


def _eval_psf_stamps(
    matched: MatchedExposure,
    xc: Tensor,
    yc: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate native-pixel PSF stamps ``(M, D, D)`` and anchor indices ``(ix, iy)`` at ``(xc, yc)``."""
    half = matched._half_nat
    d_side = 2 * half + 1
    o_in = matched._o_in
    m_size = matched._knots_h.shape[-1]
    mid = m_size // 2
    q_modes = matched._knots_h.shape[0]
    dev = matched.device
    m = int(xc.numel())

    offs = torch.arange(-half, half + 1, device=dev)
    nodes = torch.arange(-2, 4, device=dev)

    ix = torch.floor(xc.detach()).long()
    iy = torch.floor(yc.detach()).long()
    fx = (xc - ix.to(xc.dtype)).to(torch.float64)
    fy = (yc - iy.to(yc.dtype)).to(torch.float64)

    qx = mid + (offs[None, :].to(torch.float64) - fx[:, None]) * o_in
    qy = mid + (offs[None, :].to(torch.float64) - fy[:, None]) * o_in
    qx0 = torch.floor(qx.detach()).long()
    qy0 = torch.floor(qy.detach()).long()
    wx = _spline1d_weights(qx - qx0.to(torch.float64))
    wy = _spline1d_weights(qy - qy0.to(torch.float64))
    cx = (qx0[:, :, None] + nodes[None, None, :]).clamp(0, m_size - 1)
    cy = (qy0[:, :, None] + nodes[None, None, :]).clamp(0, m_size - 1)

    rows = torch.zeros((m, q_modes, d_side, m_size), dtype=torch.float64, device=dev)
    for k in range(6):
        gathered_y = matched._knots_h[:, cy[..., k], :].permute(1, 0, 2, 3)
        rows = rows + gathered_y * wy[:, None, :, k : k + 1]

    hq = torch.zeros((m, q_modes, d_side, d_side), dtype=torch.float64, device=dev)
    cx_exp = cx[:, None, None, :, :].expand(m, q_modes, d_side, d_side, 6)
    for k in range(6):
        gathered_x = rows.gather(3, cx_exp[..., k])
        hq = hq + gathered_x * wx[:, None, None, :, k]

    if matched._constant_psf:
        h_stamp = hq[:, 0]
    else:
        c = matched._coeffs(xc, yc)
        h_stamp = torch.einsum("nq,nqyx->nyx", c, hq)
    return h_stamp, ix, iy


def trailed_matched_values(
    exposure: MatchedExposure | Exposure,
    x: Tensor,
    y: Tensor,
    dx: Tensor,
    dy: Tensor,
    *,
    background: Tensor | float = 0.0,
    step_px: float = 1.5,
    order: int = 4,
    chunk_size: int = 128,
) -> MatchedValues:
    """Exact native-pixel PSF-matched sums ``(psi, phi)`` for trailed point sources.

    Computes

    .. math::

        \\psi = \\sum_p h_{\\mathrm{trail}}(p)\\, w_p (d_p - b_p), \\qquad
        \\phi = \\sum_p h_{\\mathrm{trail}}(p)^2\\, w_p,

    where ``h_trail(p) = \\sum_k w_k h(p; x + u_k dx, y + u_k dy)`` is evaluated directly on
    the exposure's native pixels with its mask, background-only variance, and (possibly
    spatially varying) PSF. Supports autograd with respect to ``(x, y, dx, dy)``.

    Args:
        exposure: :class:`~torchsky.experimental.matched.MatchedExposure` or
            :class:`~torchsky.experimental.record.Exposure`.
        x, y: ``(...)`` trail midpoints in 0-indexed native detector pixels.
        dx, dy: ``(...)`` full-exposure displacements in native pixels (broadcastable with
            ``x, y``).
        background: scalar or ``(H, W)`` sky background when passing an ``Exposure``.
        step_px: maximum quadrature segment length in native pixels (default ``1.5``).
        order: Gauss-Legendre quadrature order per segment (default ``4``).
        chunk_size: number of trails processed per chunk (bounds peak memory).

    Returns:
        :class:`~torchsky.experimental.matched.MatchedValues` matching the broadcasted shape.
    """
    matched = (
        exposure
        if isinstance(exposure, MatchedExposure)
        else MatchedExposure.from_exposure(exposure, background=background)
    )
    dev = matched.device
    out_dtype = matched.dtype

    x_b, y_b, dx_b, dy_b = torch.broadcast_tensors(
        _to(x, dev, torch.float64),
        _to(y, dev, torch.float64),
        _to(dx, dev, torch.float64),
        _to(dy, dev, torch.float64),
    )
    out_shape = x_b.shape
    xf = x_b.reshape(-1)
    yf = y_b.reshape(-1)
    dxf = dx_b.reshape(-1)
    dyf = dy_b.reshape(-1)
    n = int(xf.numel())

    h, w = matched.shape
    half = matched._half_nat
    d_side = 2 * half + 1

    # Inside if any point along the trail lies within detector bounds [0, W-1] x [0, H-1],
    # matching MatchedExposure.at() identically when dx = dy = 0.
    x_min = xf - 0.5 * dxf.abs()
    x_max = xf + 0.5 * dxf.abs()
    y_min = yf - 0.5 * dyf.abs()
    y_max = yf + 0.5 * dyf.abs()
    inside = (
        torch.isfinite(xf)
        & torch.isfinite(yf)
        & torch.isfinite(dxf)
        & torch.isfinite(dyf)
        & (x_max >= 0.0)
        & (x_min <= float(w - 1))
        & (y_max >= 0.0)
        & (y_min <= float(h - 1))
    )

    if n == 0 or not bool(inside.any()):
        zeros = torch.zeros(out_shape, dtype=out_dtype, device=dev)
        return MatchedValues(zeros, zeros, inside.reshape(out_shape))

    xi = xf[inside]
    yi = yf[inside]
    dxi = dxf[inside]
    dyi = dyf[inside]
    n_in = int(xi.numel())

    offs = torch.arange(-half, half + 1, device=dev)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")  # (D, D)
    r_pad = F.pad(matched._r.to(torch.float64), (half, half, half, half))
    w_pad = F.pad(matched._w.to(torch.float64), (half, half, half, half))
    h_pad, w_pad_dim = r_pad.shape
    r_flat = r_pad.reshape(-1)
    w_flat = w_pad.reshape(-1)

    psi_chunks: list[Tensor] = []
    phi_chunks: list[Tensor] = []

    for i0 in range(0, n_in, max(1, int(chunk_size))):
        i1 = min(n_in, i0 + max(1, int(chunk_size)))
        xc = xi[i0:i1]
        yc = yi[i0:i1]
        dxc = dxi[i0:i1]
        dyc = dyi[i0:i1]
        m = i1 - i0

        lengths = torch.hypot(dxc.detach(), dyc.detach())
        max_len = float(lengths.max().item())
        u, qw = trail_quadrature(
            max_len, step_px=step_px, order=order, device=dev, dtype=torch.float64
        )
        k_quad = int(u.numel())

        # Node coordinates: (m, K)
        xk = xc[:, None] + u[None, :] * dxc[:, None]
        yk = yc[:, None] + u[None, :] * dyc[:, None]
        h_stamps, ixk, iyk = _eval_psf_stamps(matched, xk.reshape(-1), yk.reshape(-1))
        h_stamps = h_stamps.reshape(m, k_quad, d_side, d_side)
        ixk = ixk.reshape(m, k_quad)
        iyk = iyk.reshape(m, k_quad)

        # Weighted trail stamps: (m, K, D, D)
        wh = h_stamps * qw[None, :, None, None]

        # Per-trail bounding box in native pixel coordinates covering every node's stencil
        bx0 = ixk.min(dim=1).values - half  # (m,)
        by0 = iyk.min(dim=1).values - half  # (m,)
        bx1 = ixk.max(dim=1).values + half  # (m,)
        by1 = iyk.max(dim=1).values + half  # (m,)
        box_w = int((bx1 - bx0 + 1).max().item())
        box_h = int((by1 - by0 + 1).max().item())

        # Scatter-add every quadrature node's weighted PSF stamp onto each trail's local box
        local_x = (ixk - bx0[:, None])[:, :, None, None] + ox[None, None, :, :]
        local_y = (iyk - by0[:, None])[:, :, None, None] + oy[None, None, :, :]
        local_flat = (local_y * box_w + local_x).reshape(m, -1)

        canvas = torch.zeros((m, box_h * box_w), dtype=torch.float64, device=dev)
        canvas = canvas.scatter_add(1, local_flat, wh.reshape(m, -1))
        canvas = canvas.reshape(m, box_h, box_w)

        # Gather native pixels for each trail's box from the zero-padded (r, w) images
        gy = (
            by0[:, None] + torch.arange(box_h, device=dev)[None, :] + half
        )  # (m, box_h)
        gx = (
            bx0[:, None] + torch.arange(box_w, device=dev)[None, :] + half
        )  # (m, box_w)
        in_p = (
            (gy >= 0)[:, :, None]
            & (gy < h_pad)[:, :, None]
            & (gx >= 0)[:, None, :]
            & (gx < w_pad_dim)[:, None, :]
        )
        g_flat = (
            gy.clamp(0, h_pad - 1)[:, :, None] * w_pad_dim
            + gx.clamp(0, w_pad_dim - 1)[:, None, :]
        )
        r_box = torch.where(in_p, r_flat[g_flat], 0.0)
        w_box = torch.where(in_p, w_flat[g_flat], 0.0)

        psi_chunks.append((canvas * r_box).sum(dim=(-2, -1)))
        phi_chunks.append((canvas * canvas * w_box).sum(dim=(-2, -1)).clamp(min=0.0))

    psi = torch.zeros(n, dtype=torch.float64, device=dev)
    phi = torch.zeros(n, dtype=torch.float64, device=dev)
    psi[inside] = torch.cat(psi_chunks, dim=0)
    phi[inside] = torch.cat(phi_chunks, dim=0)
    return MatchedValues(
        psi=psi.to(out_dtype).reshape(out_shape),
        phi=phi.to(out_dtype).reshape(out_shape),
        inside=inside.reshape(out_shape),
    )
