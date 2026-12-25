"""A Gauss–Hermite line-spread function ⊗ pixel box on a spline: its profile
integrals and band operator.

Pixel ``p``'s LSF at offset ``t = u − y`` (light at ``u``, recorded at ``y``)
is a Gauss–Hermite core with Gaussian wings,

``L_p(t) = (1 − A) φ_σ(t) [1 + Σ_{n≥1} h_n He_n(t/σ)] + A φ_{rσ}(t)``,

``φ_σ`` the normal density of width ``σ``, ``He_n`` the probabilists'
Hermite polynomials and ``(σ, h, A, r)`` per pixel. ``∫ L = 1`` for any
``h``. Since ``φ He_n = (−1)^n Φ^{(n+1)}``, the profile's integral is

``G(t) = (1 − A) Σ_{n≥0} h_n (−1)^n Φ^{(n)}(t/σ) + A Φ(t/(rσ))``,  ``h_0 = 1``,

and pixel ``p``'s kernel is ``K_p(u) = [G(u − a_p) − G(u − b_p)]/(b_p − a_p)``.

The operator ``W_pj = ∫ K_p(u) B_j(u − ζ) du`` is closed. ``B_j`` is a
polynomial between its knots ``t_{j+i}``, so it is the sum of truncated powers
``Σ_{i,m} J_jim (v − t_{j+i})₊^m / m!`` (``J_jim`` the jump of ``B_j^{(m)}``
there) and ``W_pj = Σ_{i,m} J_jim R_{m+1}(t_{j+i} + ζ)`` with
``R_q(τ) = ∫_τ^∞ (u − τ)^{q−1}/(q−1)! K_p(u) du``. Equally,
``W_pj = −Σ_{i,m} J_jim (−1)^m L_{m+1}(t_{j+i} + ζ)`` with the left integrals
``L_q``; the two differ by moments that the jumps annihilate. Each entry uses
the side on which ``B_j`` lies, where its integrals decay. The sum is still a
divided difference, over knots ``h`` apart, of a function smooth on the scale
``σ``, so its rounding grows as ``ε (σ/h)^4``: 5e-12 of a row's peak at
``σ/h = 1.4``, below 1e-9 up to 10, 1e-6 at 44. ``∂W/∂ζ`` lowers ``q`` by one,
and the response derivatives in ``ζ``, the pixel's stretch and ``ln σ`` are
sums over the same jumps (:func:`hermite_operator`). The repeated integrals of ``Φ^{(n)}``
are ``Φ^{(n−q)}`` for ``n > q`` (``φ He``) and the normal tail integrals
``j_k`` (Abramowitz & Stegun 7.2.5) otherwise. With ``h = 0`` and ``A = 0``
it is the Gaussian ⊗ pixel operator of
:func:`torchsky.spectral_operator.native_operator`.

With ``TORCHSKY_NATIVE=1`` the rows are filled on the CPU by the run-time C
kernel ``hermite`` (:mod:`torchsky._native_kernels`) when no gradient is
needed; the torch code is the reference and the fallback.
"""

from __future__ import annotations

import ctypes
import math

import torch
from torch import Tensor

from torchsky import _native_kernels
from torchsky.device import _as_tensor
from torchsky.spectral_operator import (
    BandOperator,
    PixelResponse,
    bspline_basis,
    native_operator,
)

__all__ = [
    "hermite_cdf",
    "hermite_integrals",
    "hermite_operator",
    "hermite_repeated_integrals",
    "pixel_bounds",
]

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
#: Knot evaluations at once (bounds the operator's working memory).
_POINT_BUDGET = 1 << 18


def pixel_bounds(u_edges: Tensor, box: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Each pixel's response box ``(a, b)`` ``[B, P]`` from contiguous edges
    ``[B, P + 1]``: the pixel itself, or with ``box`` ``[B]`` a box ``box``
    pixels wide about its centre (APOGEE's dithered pixels sample a detector
    pixel twice as wide: a box of 2)."""
    a, b = u_edges[:, :-1], u_edges[:, 1:]
    if box is None:
        return a, b
    centre = 0.5 * (a + b)
    half = 0.5 * (b - a) * box.to(u_edges.dtype)[:, None]
    return centre - half, centre + half


def _hermite_e(w: Tensor, n_max: int) -> list[Tensor]:
    """``He_0 … He_{n_max}`` at ``w`` (``He_{n+1} = w He_n − n He_{n−1}``)."""
    out = [torch.ones_like(w)]
    if n_max >= 1:
        out.append(w)
    for n in range(1, n_max):
        out.append(w * out[n] - n * out[n - 1])
    return out


def _tails(y: Tensor, order: int) -> list[Tensor]:
    """``[j_{−1}(y) … j_order(y)]``, ``j_k(y) = ∫_y^∞ (s − y)^{k−1}/(k−1)! Φ(−s) ds``
    with ``j_0 = Φ(−y)`` and ``j_{−1} = φ``, by ``k j_k = j_{k−2} − y j_{k−1}``."""
    prev2 = torch.exp(-0.5 * y * y) * _INV_SQRT_2PI
    prev1 = torch.special.ndtr(-y)
    out = [prev2, prev1]
    for k in range(1, order + 1):
        prev2, prev1 = prev1, (prev2 - y * prev1) / k
        out.append(prev1)
    return out


def hermite_cdf(t: Tensor, sigma: Tensor, hermite: Tensor, wing: Tensor) -> Tensor:
    """``G(t)`` (module docstring) for ``t`` ``[..., Q]`` and per-pixel
    ``sigma`` ``[...]``, ``hermite`` ``[..., H]`` (``h_1 … h_H``) and ``wing``
    ``[..., 2]`` (``A``, ``r``)."""
    return hermite_integrals(t, sigma, hermite, wing)[0]


def hermite_integrals(
    t: Tensor, sigma: Tensor, hermite: Tensor, wing: Tensor
) -> tuple[Tensor, Tensor]:
    """``G(t)`` and ``1 − G(t)``, each from its own tail integrals, so each is
    accurate where it is small; arguments as :func:`hermite_cdf`."""
    left, right = hermite_repeated_integrals(t, sigma, hermite, wing, 0)
    return left[0], right[0]


def hermite_repeated_integrals(
    t: Tensor,
    sigma: Tensor,
    hermite: Tensor,
    wing: Tensor | None,
    order: int,
    lowest: int = 0,
) -> tuple[list[Tensor], list[Tensor]]:
    """The ``q``-fold integrals ``q = lowest … order`` of ``G`` from the left,
    ``L_q(t) = ∫_{−∞}^t (t − s)^{q−1}/(q−1)! G(s) ds``, and of ``1 − G`` from
    the right, ``F_q(t) = ∫_t^∞ (s − t)^{q−1}/(q−1)! (1 − G(s)) ds``, with
    ``L_0 = G``, ``F_0 = 1 − G``, ``L_{−1} = F_{−1} = G'``, the LSF, and
    ``L_{−2} = −F_{−2} = G''``, its slope (``lowest`` is −2, −1 or 0);
    arguments as :func:`hermite_cdf`, ``wing`` ``None`` for the core alone
    (``A = 0``)."""
    s = sigma[..., None]
    w = t / s
    n_h = hermite.shape[-1]
    phi = torch.exp(-0.5 * w * w) * _INV_SQRT_2PI
    he = _hermite_e(w, n_h - 1 - lowest) if n_h else []
    off = max(1, -lowest)  # j_q at q + off

    def tails(y: Tensor) -> list[Tensor]:
        out = _tails(y, order)
        return [y * out[0], *out] if off == 2 else out  # j_{−2} = y φ(y)

    from_left, from_right = tails(-w), tails(w)
    if wing is not None:
        amp = wing[..., 0, None]
        ratio = torch.where(amp > 0, wing[..., 1, None], 1.0)
        wing_left, wing_right = tails(-w / ratio), tails(w / ratio)
    left, right = [], []
    for q in range(lowest, order + 1):
        core_l, core_r = from_left[q + off], from_right[q + off]
        for n in range(1, n_h + 1):
            h = hermite[..., n - 1, None]
            if n <= q:
                core_l = core_l + (-1) ** n * h * from_left[q - n + off]
                core_r = core_r + h * from_right[q - n + off]
            else:
                term = h * he[n - q - 1] * phi
                core_l = core_l + (-1) ** (q + 1) * term
                core_r = core_r + term
        width_q = s**q
        if wing is None:
            left.append(width_q * core_l)
            right.append(width_q * core_r)
            continue
        wide_q = (ratio * s) ** q
        left.append((1.0 - amp) * width_q * core_l + amp * wide_q * wing_left[q + off])
        right.append(
            (1.0 - amp) * width_q * core_r + amp * wide_q * wing_right[q + off]
        )
    return left, right


def _knot_jumps(knots: Tensor, degree: int) -> Tensor:
    """``J`` ``[N, degree + 2, degree + 1]``: the jump (right minus left
    limit) of ``B_j^{(m)}`` at knot ``t_{j+i}``, held at the first index of
    a knot repeated within ``t_j … t_{j+degree+1}``.

    ``B_j`` depends on its own knots alone, so a knot vector that is not
    clamped at an end (a window of a basis) is evaluated as the vector
    clamped beyond that end, whose basis holds every ``B_j``."""
    d = degree
    n_basis = knots.numel() - d - 1
    lead = d + 1 - int((knots[: d + 1] == knots[0]).sum())
    tail = d + 1 - int((knots[-(d + 1) :] == knots[-1]).sum())
    clamped = torch.cat([knots[:1].expand(lead), knots, knots[-1:].expand(tail)])
    breaks = torch.unique(knots)
    mid = 0.5 * (breaks[1:] + breaks[:-1])
    half = 0.5 * (breaks[1:] - breaks[:-1])[:, None]
    # [S] the first basis on each span
    first = bspline_basis(mid, clamped, degree=d)[0][:, 0] - lead
    deriv = [
        bspline_basis(mid, clamped, degree=d, derivative=m)[1] for m in range(d + 1)
    ]
    # One-sided limits of B^{(m)} at each span's start and end, [S, d + 1] each.
    start, end = [], []
    for m in range(d + 1):
        terms = [deriv[m + i] / math.factorial(i) for i in range(d + 1 - m)]
        start.append(sum(term * (-half) ** i for i, term in enumerate(terms)))
        end.append(sum(term * half**i for i, term in enumerate(terms)))
    n_span = mid.numel()
    j = torch.arange(n_basis, device=knots.device)[:, None]
    i = torch.arange(d + 2, device=knots.device)[None, :]
    k = j + i
    b = torch.searchsorted(breaks, knots[k])  # [N, d + 2] breakpoint of each knot
    repeated = (i > 0) & (knots[k] == knots[(k - 1).clamp_min(0)])

    def limit(sides: list[Tensor], span: Tensor) -> Tensor:
        ok = (span >= 0) & (span < n_span)
        span = span.clamp(0, n_span - 1)
        pos = j - first[span]
        ok = ok & (pos >= 0) & (pos <= d)
        pos = pos.clamp(0, d)
        out = torch.stack([side[span, pos] for side in sides], -1)
        return torch.where(ok[..., None], out, 0.0)

    jumps = limit(start, b) - limit(end, b - 1)
    return torch.where(repeated[..., None], 0.0, jumps)


def hermite_operator(
    knots: Tensor,
    u_edges: Tensor,
    sigma_u: Tensor,
    hermite: Tensor,
    wing: Tensor,
    zeta_total: Tensor,
    *,
    mask: Tensor | None = None,
    degree: int = 3,
    n_sigma: float = 6.0,
    return_derivative: bool = False,
    response_derivatives: bool = False,
    box: Tensor | None = None,
) -> tuple[BandOperator, Tensor]:
    """``W(ζ)`` of a Gauss–Hermite LSF ⊗ pixel (band layout) and the
    modelled pixels, as :func:`torchsky.spectral_operator.native_operator`
    with ``layout="band"``.

    ``u_edges`` ``[B, P + 1]``, ``sigma_u`` ``[B, P]``, ``hermite``
    ``[B, P, H]``, ``wing`` ``[B, P, 2]`` (module docstring), ``zeta_total``
    ``[B]``; ``box`` ``[B]`` widens each pixel's response box about its
    centre (:func:`pixel_bounds`). A row holds the basis functions within
    ``n_sigma`` widths of its box (the wing's width where ``A > 0``); a
    pixel is modelled where ``mask`` allows it and that reach lies inside the
    knots' domain. ``W = (1 − A) W_core + A W_wing``: the Gauss–Hermite core
    is built here on its own ``n_sigma σ`` reach, and the wing, a Gaussian
    of width ``rσ`` over the box, by
    :func:`torchsky.spectral_operator.native_operator` (:func:`_add_wing`).

    ``response_derivatives`` adds the first and second derivatives of ``W``
    in ``ζ``, the stretch ``λ`` of each pixel's whole response (boxcar and
    LSF, ``h``, ``A`` and ``r`` fixed) about its centre ``c`` and the LSF's
    log width ``ln σ`` (``response_values``, in
    :data:`torchsky.spectral_operator.RESPONSE_DERIVATIVES` order). With
    ``Φ_k`` the right integrals ``F_k`` or the left ``(−1)^{k+1} L_k``
    (``∂_t Φ_k = −Φ_{k−1}``, ``Φ_k`` homogeneous of degree ``k`` in
    ``(t, σ)``), ``R_k(τ) = [Φ_k(τ − b) − Φ_k(τ − a)]/(b − a)`` and
    ``W = Σ J R_q``. The stretch ``λ`` scales the edges' and ``σ``'s
    offsets from ``c`` by ``λ``, so ``R_q`` becomes
    ``λ^{q−1} R_q(c + (τ − c)/λ)``; ``ln σ`` maps ``Φ_k`` to
    ``kΦ_k + tΦ_{k−1}``. With ``s = τ − c``, ``P_k`` and ``P2_k`` the
    divided differences of ``kΦ_k + tΦ_{k−1}`` and
    ``k²Φ_k + (2k − 1)tΦ_{k−1} + t²Φ_{k−2}``, the nine are the jumps'
    sums of ``−R_{q−1}``, ``(q − 1)R_q + sR_{q−1}``, ``P_q``, ``R_{q−2}``,
    ``−(q − 2)R_{q−1} − sR_{q−2}``, ``−P_{q−1}``,
    ``(q − 1)(q − 2)R_q + 2(q − 2)sR_{q−1} + s²R_{q−2}``,
    ``(q − 1)P_q + sP_{q−1}`` and ``P2_q``, each at the side ``W`` takes.
    """
    f64 = torch.float64
    d = degree
    n_obj, n_pix = sigma_u.shape
    dev = u_edges.device
    a, b = pixel_bounds(u_edges.to(f64), box)
    sigma = sigma_u.to(f64)
    if mask is None:
        mask = torch.ones(n_obj, n_pix, dtype=torch.bool, device=dev)
    zeta = _as_tensor(zeta_total, dtype=f64, device=dev)
    wing = wing.to(f64)
    amp = torch.where(wing[..., 0] > 0, wing[..., 0], 0.0)
    ratio = torch.where(amp > 0, wing[..., 1], 1.0)
    wing_sigma = sigma * ratio
    reach = n_sigma * torch.maximum(sigma, wing_sigma)
    n_basis = knots.numel() - d - 1
    live = mask & (sigma > 0)
    if not bool(live.any()):
        raise ValueError("no pixel to model")
    inside = (a - reach - zeta[:, None] >= knots[d]) & (
        b + reach - zeta[:, None] <= knots[n_basis]
    )
    modelled = live & inside

    def span(x: Tensor) -> Tensor:
        return (torch.searchsorted(knots, x, right=True) - 1).clamp(d, n_basis - 1)

    def rows(r: Tensor) -> tuple[Tensor, Tensor]:
        """Each row's first basis and count within ``r`` of its box."""
        lo, hi = span(a - r - zeta[:, None]), span(b + r - zeta[:, None])
        return (
            torch.where(modelled, lo - d, 0).reshape(-1),
            torch.where(modelled, hi - lo + d + 1, 0).reshape(-1),
        )

    response = response_derivatives
    mode = 2 if response else int(return_derivative)
    flat = {
        "a": a.reshape(-1),
        "b": b.reshape(-1),
        "sigma": sigma.reshape(-1),
        "hermite": hermite.to(f64).reshape(n_obj * n_pix, -1),
        "zeta": zeta[:, None].expand(n_obj, n_pix).reshape(-1),
    }
    start, width = rows(reach)
    profile = torch.stack([amp, ratio], -1).reshape(-1, 2)
    outputs = _native_rows(knots, flat, profile, start, width, d, mode)
    if outputs is None:
        start, width = rows(n_sigma * sigma)
        outputs = _core_rows(knots, flat, start, width, d, mode)
        if bool((modelled & (amp > 0)).any()):
            start, width, outputs = _add_wing(
                knots, (a, b, wing_sigma, amp), modelled, zeta, n_sigma, d,
                (start, width, outputs), return_derivative, response,
            )  # fmt: skip
    values = outputs[0]
    # The C kernel's planes are one buffer, which ``values`` keeps alive: its
    # response planes are a view of it, not a second copy.
    if not response:
        r_values = None
    elif isinstance(outputs, Tensor):
        r_values = outputs[1:]
    else:
        r_values = torch.stack(outputs[1:])
    if not return_derivative:
        d_values = None
    else:
        d_values = outputs[1]
    start = start.reshape(n_obj, n_pix)
    # Each modelled row's start beyond every earlier modelled row's.
    seen = torch.cummax(torch.where(modelled, start, -1), dim=-1).values
    earlier = torch.nn.functional.pad(seen[:, :-1], (1, 0), value=-1)
    increasing = (~modelled | (start > earlier)).all(-1)
    op = BandOperator(
        values=values,
        start=start.reshape(-1).to(torch.int32),
        width=width.to(torch.int32),
        covered=inside,
        batch_shape=torch.Size([n_obj]),
        n_pixels=n_pix,
        n_coefficients=n_basis,
        row_offsets=n_pix * torch.arange(n_obj + 1, device=dev),
        strictly_increasing=increasing,
        zeta_values=d_values,
        response_values=r_values,
    )
    return op, modelled


def _native_rows(
    knots: Tensor,
    flat: dict[str, Tensor],
    wing: Tensor,
    start: Tensor,
    width: Tensor,
    degree: int,
    mode: int,
) -> Tensor | None:
    """Every row's band entries (core and wing) as :func:`_core_rows` lists
    them, stacked ``[n_out, R, w]`` in the buffer the run-time C kernel
    ``hermite`` fills, or ``None``: without the
    kernel, on a device other than the CPU, with a gradient or a
    ``torch.func`` transform, above degree 7 or past 16 Hermite terms. The
    rows ``start``, ``width`` reach the wing's width."""
    tensors = (knots, wing, *flat.values())
    if (
        knots.device.type != "cpu"
        or degree > 7
        or flat["hermite"].shape[-1] > 16
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or torch._C._are_functorch_transforms_active()
    ):
        return None
    lib = _native_kernels.library("hermite")
    if lib is None:
        return None
    a, b, sigma, hermite, zeta = (
        flat[k].detach().contiguous() for k in ("a", "b", "sigma", "hermite", "zeta")
    )
    wing = wing.detach().contiguous()
    first = start.to(torch.int64).contiguous()
    count = width.to(torch.int64).contiguous()
    knots = knots.detach().contiguous()
    jumps = _knot_jumps(knots, degree).contiguous()
    n_rows = a.numel()
    w = max(int(count.max()) if n_rows else 0, 1)
    n_out = (1, 2, 10)[mode]
    values = a.new_empty(n_out, n_rows, w)
    ptr, i64 = ctypes.c_void_p, ctypes.c_int64

    def fill(r0: int, r1: int) -> None:
        failed = lib.hermite_fill(
            i64(r0), i64(r1), i64(n_rows), ptr(a.data_ptr()), ptr(b.data_ptr()),
            ptr(sigma.data_ptr()), ptr(hermite.data_ptr()), i64(hermite.shape[-1]),
            ptr(wing.data_ptr()), ptr(zeta.data_ptr()), ptr(first.data_ptr()),
            ptr(count.data_ptr()), ptr(knots.data_ptr()), ptr(jumps.data_ptr()),
            i64(degree), i64(mode), i64(w), ptr(values.data_ptr()),
        )  # fmt: skip
        if failed:
            raise MemoryError("hermite_fill")

    # A row evaluates the profile at w + degree + 1 knots and sums
    # (degree + 1)(degree + 2) jumps per column and output.
    grain = max(16, 65536 // (w * n_out * (degree + 1) * (degree + 2)))
    _native_kernels.parallel_rows(fill, n_rows, grain=grain)
    return values


def _core_rows(
    knots: Tensor,
    flat: dict[str, Tensor],
    start: Tensor,
    width: Tensor,
    degree: int,
    mode: int,
) -> list[Tensor]:
    """The Gauss–Hermite core's band entries (``A = 0``) of every row
    ``[R, w]``: the values, then with ``mode`` 1 ``∂W/∂ζ`` or with ``mode``
    2 the nine response derivatives (:func:`hermite_operator`). ``flat``
    holds each row's box ``a``, ``b``, ``sigma``, ``hermite`` and ``zeta``;
    ``start`` and ``width`` its columns."""
    d = degree
    dev = knots.device
    f64 = torch.float64
    n_basis = knots.numel() - d - 1
    return_derivative = mode >= 1
    jumps = _knot_jumps(knots, d)
    flat = {**flat, "first": start, "width": width}
    w_max = max(int(width.max()), 1)
    n_knot = w_max + d + 1
    response = mode == 2
    chunk = max(1, _POINT_BUDGET // (n_knot * (4 if response else 1)))
    order = d + 1
    lowest = -1 if response else 0
    flip = [(-1.0) ** (k + 1) for k in range(lowest, order + 1)]
    q = torch.arange(1, d + 2, dtype=f64, device=dev)  # q = m + 1
    n_r = order + 1 - lowest  # R_k, k = lowest … order

    def window(x: Tensor) -> Tensor:  # [R, K, n] → [R, w, i, n]
        return x.unfold(1, d + 2, 1).transpose(-1, -2)

    def rows_of(c: dict[str, Tensor]) -> tuple[Tensor, Tensor | None]:
        """One chunk's values and its derivative or response rows."""
        k = (c["first"][:, None] + torch.arange(n_knot, device=dev)).clamp(
            max=knots.numel() - 1
        )
        tau = knots[k] + c["zeta"][:, None]  # [R, K]
        args = (c["sigma"], c["hermite"], None, order, lowest)
        size = (c["b"] - c["a"])[:, None]
        t_a, t_b = tau - c["a"][:, None], tau - c["b"][:, None]
        left_a, right_a = hermite_repeated_integrals(t_a, *args)
        left_b, right_b = hermite_repeated_integrals(t_b, *args)

        def sequences(at_a: list[Tensor], at_b: list[Tensor]) -> Tensor:
            """``R_k`` and, for the response, ``P_k`` (``k > lowest``) and
            ``P2_k`` (``k > lowest + 1``) of one side's ``Φ_k``, ``[R, K, n]``."""
            out = [(y - x) / size for x, y in zip(at_a, at_b)]
            if response:
                ks = range(lowest + 1, order + 1)

                def d_width(phi: list[Tensor], t: Tensor, k: int) -> Tensor:
                    i = k - lowest
                    return k * phi[i] + t * phi[i - 1]

                def d2_width(phi: list[Tensor], t: Tensor, k: int) -> Tensor:
                    i = k - lowest
                    return k * k * phi[i] + t * (
                        (2 * k - 1) * phi[i - 1] + t * phi[i - 2]
                    )

                out += [
                    (d_width(at_b, t_b, k) - d_width(at_a, t_a, k)) / size for k in ks
                ]
                out += [
                    (d2_width(at_b, t_b, k) - d2_width(at_a, t_a, k)) / size
                    for k in ks[1:]
                ]
            return torch.stack(out, -1)

        right = sequences(right_a, right_b)
        left = sequences(
            [f * x for f, x in zip(flip, left_a)], [f * x for f, x in zip(flip, left_b)]
        )
        j = (c["first"][:, None] + torch.arange(w_max, device=dev)).clamp(
            max=n_basis - 1
        )
        jump = jumps[j]  # [R, w, i, m]
        # Each basis takes the side of its pixel on which it lies.
        centre = 0.5 * (knots[j] + knots[j + d + 1]) + c["zeta"][:, None]
        middle = 0.5 * (c["a"] + c["b"])[:, None]
        right_side = (centre > middle)[..., None, None]
        seq = torch.where(right_side, window(right), window(left))
        keep = torch.arange(w_max, device=dev) < c["width"][:, None]

        def total(term: Tensor) -> Tensor:
            return torch.where(keep, (jump * term).sum((-1, -2)), 0.0)

        def r_(shift: int) -> Tensor:  # R_{q − shift}
            return seq.narrow(-1, 1 - shift - lowest, d + 1)

        values = total(r_(0))
        if response:
            s = window((tau - middle)[..., None])  # [R, w, i, 1]

            def p_(shift: int) -> Tensor:  # P_{q − shift}
                return seq.narrow(-1, n_r + 1 - shift, d + 1)

            r0, r1, r2 = r_(0), r_(1), r_(2)
            p0, p1, p2 = p_(0), p_(1), seq.narrow(-1, 2 * n_r - 1, d + 1)
            terms = (
                -r1,
                (q - 1) * r0 + s * r1,
                p0,
                r2,
                -(q - 2) * r1 - s * r2,
                -p1,
                (q - 1) * (q - 2) * r0 + s * (2 * (q - 2) * r1 + s * r2),
                (q - 1) * p0 + s * p1,
                p2,
            )
            return values, torch.stack([total(t) for t in terms])
        if return_derivative:
            return values, total(-r_(1))
        return values, None

    parts, d_parts, r_parts = [], [], []
    for row in range(0, start.numel(), chunk):
        values, extra = rows_of({key: v[row : row + chunk] for key, v in flat.items()})
        parts.append(values)
        if response:
            r_parts.append(extra)
        elif return_derivative:
            d_parts.append(extra)
    outputs = [torch.cat(parts)]
    if response:
        outputs += list(torch.cat(r_parts, 1))
    elif return_derivative:
        outputs.append(torch.cat(d_parts))
    return outputs


def _add_wing(
    knots: Tensor,
    profile: tuple[Tensor, Tensor, Tensor, Tensor],
    modelled: Tensor,
    zeta: Tensor,
    n_sigma: float,
    degree: int,
    core: tuple[Tensor, Tensor, list[Tensor]],
    derivative: bool,
    response: bool,
) -> tuple[Tensor, Tensor, list[Tensor]]:
    """``(1 − A) W_core + A W_wing``: the core's rows ``core`` (``start``,
    ``width`` ``[R]`` and the entries' outputs ``[R, w]``: values, then the
    ``ζ`` derivative or the response derivatives) with the wing's Gaussian
    ⊗ box of width ``rσ`` from :func:`torchsky.spectral_operator.native_operator`
    added on the rows' union. ``profile`` is the boxes' ``(a, b)``, the
    wing's width and its area ``A`` ``[B, P]``. ``∂/∂ ln σ`` at fixed ``r``
    is the wing's own log-width derivative, and the stretch scales its
    width with the box's."""
    a, b, wing_sigma, amp = profile
    keep = modelled & (amp > 0)
    first = keep.to(torch.int32).argmax(-1, keepdim=True)

    def fill(x: Tensor) -> Tensor:  # masked rows: the spectrum's first kept one
        return torch.where(keep, x, x.gather(-1, first)).contiguous()

    op = native_operator(
        knots,
        PixelResponse(fill(a), fill(b), fill(wing_sigma), keep, n_sigma),
        zeta,
        degree=degree,
        layout="band",
        return_derivative=derivative,
        response_derivatives=response,
    )
    wing_out = [op.values]
    if response:
        assert op.response_values is not None
        wing_out += list(op.response_values)
    elif derivative:
        assert op.zeta_values is not None
        wing_out.append(op.zeta_values)
    core_start, core_width, core_out = core
    wing_start, wing_width = op.start.to(torch.int64), op.width.to(torch.int64)
    has = wing_width > 0
    start = torch.where(has, torch.minimum(core_start, wing_start), core_start)
    end = torch.maximum(
        core_start + core_width, torch.where(has, wing_start + wing_width, 0)
    )
    width = torch.where(core_width > 0, end - start, 0)
    w = max(int(width.max()), 1)
    column = start[:, None] + torch.arange(w, device=start.device)

    def place(x: Tensor, s0: Tensor, n: Tensor) -> Tensor:
        at = column - s0[:, None]
        ok = (at >= 0) & (at < n[:, None]) & (column < (start + width)[:, None])
        got = x.gather(-1, at.clamp(0, max(x.shape[-1] - 1, 0)))
        return torch.where(ok, got, 0.0)

    weight = amp.reshape(-1, 1)
    out = [
        (1.0 - weight) * place(c, core_start, core_width)
        + weight * place(wv, wing_start, wing_width)
        for c, wv in zip(core_out, wing_out, strict=True)
    ]
    return start, width, out
