"""Spherical-harmonic sums along latitude, exact at any degree.

Every harmonic transform is a Fourier sum in longitude and one of these sums in
latitude:

    ``modes[m](theta) = sum_l alm[l, m] * Y_lm(theta, 0)``

and its transpose. On the CPU, the native ring kernels do them. Elsewhere, and
for gradients with respect to ``theta``, the same recurrence runs in PyTorch.

The recurrence starts from ``sin(theta)**m``, which leaves the range of floating
point long before the terms that grow from it become negligible: near lmax 2200
in double precision and lmax 250 in single precision. The terms therefore carry
an integer exponent until they fit.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor

from .. import _ops as _native_ops
from .._dtype import work_complex_dtype, work_dtype
from ..device import _to

_RESCALE_EVERY = 8  # degrees; a term grows by less than 2**63 over them up to l = 1e5
_TORCH_CHUNK = {"cpu": 1 << 16}  # values of one degree at once, to stay in cache
_DEVICE_CHUNK = 1 << 22  # the same on other devices, to keep them busy
_POINT_CHUNK = 1 << 21  # values of the modes at once, for sums at single points

# The native kernels for spin 1 and 2 divide by sin(theta)**spin, and those for higher
# spin do not carry an exponent. PyTorch does what they cannot.
_NATIVE_SPIN_SINE = 0.01
_NATIVE_HIGH_SPIN_LMAX = 1800


def _exponent_step(dtype: torch.dtype) -> int:
    """The power of two that one unit of the carried exponent stands for."""
    return 3 * int(math.log2(torch.finfo(dtype).max)) // 8


def _size(exponent: Tensor) -> Tensor:
    return torch.exp2(exponent * _exponent_step(exponent.dtype))


def _seeds(orders: range, mp: int, theta: Tensor) -> tuple[Tensor, Tensor]:
    """``d^l_{m,mp}(theta)`` at its lowest degree, ``l = max(m, |mp|)``.

    Returns values and exponents, ``(len(orders), theta.numel())`` each.
    """
    kind: dict[str, Any] = {"dtype": theta.dtype, "device": theta.device}
    unit = _exponent_step(theta.dtype) * math.log(2)
    spin = abs(mp)
    every = torch.arange(orders.stop, dtype=torch.float64)
    # C(2m, m) / 4**m, without large numbers
    square = torch.cumprod(torch.where(every > 0, 1 - 0.5 / every.clamp(min=1), 1.0), 0)
    order, square = every[orders.start :], square[orders.start :]
    for i in range(1, spin + 1):
        square = square * ((order - i + 1) / (order + i)).clamp(min=0)
    half = torch.cos(theta / 2) if mp >= 0 else torch.sin(theta / 2)
    # One sine stays outside the logarithm, so that the slope at a pole is right.
    sine = torch.sin(theta).clamp(min=0)
    power = _to((order - spin)[:, None], **kind)
    log = (power - 1).clamp(min=0) * torch.log(
        sine.clamp(min=torch.finfo(theta.dtype).tiny)
    )
    exponent = torch.ceil(log.detach() / unit).clamp(max=0)
    value = torch.exp(log - exponent * unit) * torch.where(power > 0, sine, 1.0)
    value = value * _to(square.sqrt()[:, None], **kind) * (2 * half**2) ** spin

    for row, k in enumerate(orders):
        if k >= spin:
            break
        sines = spin - k if mp > 0 else spin + k
        factor = math.sqrt(math.comb(2 * spin, sines))
        if mp > 0 and sines % 2:
            factor = -factor
        low = torch.cos(theta / 2) ** (2 * spin - sines) * torch.sin(theta / 2) ** sines
        other = torch.arange(len(orders), device=theta.device)[:, None] != row
        value = torch.where(other, value, factor * low)
        exponent = torch.where(other, exponent, 0.0)
    return value, exponent


def _rescale(
    previous: Tensor, current: Tensor, exponent: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Move size from the exponents that are not yet zero to the values."""
    grown = (exponent < 0) & (current.detach().abs() > 1)
    small = _size(-grown.to(current.dtype))
    return previous * small, current * small, exponent + grown


def _coupling(ell: int, m: Any, spin: int) -> Any:
    """Weight of ``d^l`` in the recurrence. It is zero at the lowest degree."""
    return ((ell * ell - m * m) * (ell * ell - spin * spin)) ** 0.5 / ell


def wigner_d_sequence(lmax: int, m: int, mp: int, theta: Tensor) -> Tensor:
    """Wigner ``d^l_{m,mp}(theta)`` of one order ``m >= 0``.

    The rows are the degrees from ``max(m, |mp|)`` to ``lmax``.
    """
    start = max(m, abs(mp))
    if start > lmax:
        return theta.new_zeros((0, theta.numel()))
    seed, exponents = _seeds(range(m, m + 1), mp, theta)
    current, exponent = seed[0], exponents[0]
    previous = torch.zeros_like(current)
    size = _size(exponent)
    x = torch.cos(theta)
    rows, below = [current * size], 0.0
    for ell in range(start + 1, lmax + 1):
        here = _coupling(ell, m, abs(mp))
        shift = m * mp / (ell * (ell - 1)) if mp else 0.0
        following = (2 * ell - 1) / here * (x - shift) * current
        previous, current = current, following - below / here * previous
        below = here
        if (ell - start) % _RESCALE_EVERY == 0:
            previous, current, exponent = _rescale(previous, current, exponent)
            size = _size(exponent)
        rows.append(current * size)
    return torch.stack(rows)


def wigner_d_levels(
    lmax: int, mmax: int, mp: int, theta: Tensor
) -> Iterator[tuple[int, Tensor]]:
    """Wigner ``d^l_{m,mp}(theta)`` of all orders ``m >= 0``, degree by degree.

    Yields ``(l, d)`` from ``l = |mp|``, ``d`` of shape ``(min(l, mmax) + 1, n)``.
    """
    spin = abs(mp)
    if spin > lmax:
        return
    kind: dict[str, Any] = {"dtype": theta.dtype, "device": theta.device}
    seeds, exponents = _seeds(range(mmax + 1), mp, theta)
    order = torch.arange(mmax + 1, dtype=torch.float64)
    x = torch.cos(theta)
    count = min(spin, mmax) + 1
    current, exponent = seeds[:count], exponents[:count]
    previous, size = torch.zeros_like(current), _size(exponent)
    below = torch.zeros(count, dtype=torch.float64)
    yield spin, current * size
    for ell in range(spin + 1, lmax + 1):
        m = order[:count]
        here = _coupling(ell, m, spin)
        gain = _to(((2 * ell - 1) / here)[:, None], **kind)
        back = _to((below / here)[:, None], **kind)
        at = x
        if mp:
            at = x - _to((m * mp / (ell * (ell - 1)))[:, None], **kind)
        previous, current = current, gain * at * current - back * previous
        below = here
        if (ell - spin) % _RESCALE_EVERY == 0:
            previous, current, exponent = _rescale(previous, current, exponent)
            size = _size(exponent)
        if ell <= mmax:
            new = slice(ell, ell + 1)
            previous = torch.cat([previous, torch.zeros_like(seeds[new])])
            current = torch.cat([current, seeds[new]])
            exponent = torch.cat([exponent, exponents[new]])
            size = torch.cat([size, _size(exponents[new])])
            below = torch.cat([below, below.new_zeros(1)])
            count += 1
        yield ell, current * size


def _harmonic_levels(
    lmax: int, mmax: int, spin: int, theta: Tensor
) -> Iterator[tuple[Tensor, Tensor]]:
    """Where ``Y_lm`` of one degree sit in a packed alm, and their values at zero longitude."""
    order = torch.arange(mmax + 1)
    index = _to(order * (2 * lmax + 1 - order) // 2, device=theta.device)
    sign = _to(1.0 - 2.0 * ((order + spin) % 2)[:, None], theta.device, theta.dtype)
    for ell, d in wigner_d_levels(lmax, mmax, -spin, theta):
        count = d.shape[0]
        norm = math.sqrt((2 * ell + 1) / (4 * math.pi))
        yield index[:count] + ell, norm * sign[:count] * d


def _block(theta: Tensor, mmax: int, block: int | None) -> int:
    chunk = _TORCH_CHUNK.get(theta.device.type, _DEVICE_CHUNK)
    return block or max(16, chunk // (mmax + 1))


def _highest_order(theta: Tensor, lmax: int, mmax: int, spin: int) -> int:
    """The orders above are below ``exp(-90)`` at all ``theta`` (the WKB bound)."""
    if torch.compiler.is_compiling():
        return mmax
    reach = lmax * float(torch.sin(theta.detach()).max()) + abs(spin)
    return min(mmax, math.ceil(reach + max(50.0, 24.0 * reach ** (1 / 3))))


def _torch_modes(
    alm: Tensor,
    theta: Tensor,
    lmax: int,
    mmax: int,
    spin: int,
    block: int | None = None,
) -> Tensor:
    if spin > 0:
        pair = zip(alm.unbind(-2), (spin, -spin), strict=True)
        parts = [_torch_sum(a, theta, lmax, mmax, s, block) for a, s in pair]
        return torch.stack(parts, -3)
    return _torch_sum(alm, theta, lmax, mmax, 0, block)


def _torch_coefficients(
    modes: Tensor,
    theta: Tensor,
    lmax: int,
    mmax: int,
    spin: int,
    block: int | None = None,
) -> Tensor:
    if spin > 0:
        pair = zip(modes.unbind(-3), (spin, -spin), strict=True)
        parts = [_torch_transpose(a, theta, lmax, mmax, s, block) for a, s in pair]
        return torch.stack(parts, -2)
    return _torch_transpose(modes, theta, lmax, mmax, 0, block)


def _torch_sum(
    alm: Tensor, theta: Tensor, lmax: int, mmax: int, spin: int, block: int | None
) -> Tensor:
    parts = []
    for some in theta.split(_block(theta, mmax, block)):
        shape = (*alm.shape[:-1], mmax + 1, some.numel())
        real, imag = (alm.real.new_zeros(shape) for _ in range(2))
        high = _highest_order(some, lmax, mmax, spin)
        for index, basis in _harmonic_levels(lmax, high, spin, some):
            c, count = alm[..., index, None], len(index)
            real[..., :count, :].addcmul_(c.real, basis)
            imag[..., :count, :].addcmul_(c.imag, basis)
        parts.append(torch.complex(real, imag))
    return torch.cat(parts, -1)


def _torch_transpose(
    modes: Tensor, theta: Tensor, lmax: int, mmax: int, spin: int, block: int | None
) -> Tensor:
    nalm = (mmax + 1) * (2 * lmax + 2 - mmax) // 2
    real, imag = (modes.real.new_zeros((*modes.shape[:-2], nalm)) for _ in range(2))
    size = _block(theta, mmax, block)
    for some, part in zip(theta.split(size), modes.split(size, -1), strict=True):
        high = _highest_order(some, lmax, mmax, spin)
        for index, basis in _harmonic_levels(lmax, high, spin, some):
            held = part[..., : len(index), :]
            real[..., index] += (held.real * basis).sum(-1)
            imag[..., index] += (held.imag * basis).sum(-1)
    return torch.complex(real, imag)


def _host(value: Tensor) -> Tensor:
    value = _to(value.detach(), device="cpu", dtype=torch.complex128)
    return value.resolve_conj().contiguous()


class RingModes(torch.autograd.Function):
    """Modes on rings from coefficients, with the native kernels.

    The rings are ordered and symmetric about the equator. A scalar ``alm`` has shape
    ``(nalm,)`` and gives ``(mmax + 1, rings)``. With spin, both have a first axis of two.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, alm: Tensor, theta: Tensor, lmax: int, mmax: int, spin: int
    ) -> Tensor:
        ctx.args = theta, lmax, mmax, spin
        if spin:
            modes = _native_ops.spectral_spin_interpolate_recurrence(
                _host(alm), theta, lmax, mmax, spin
            )
        else:
            modes = _native_ops.spectral_scalar_interpolate_recurrence(
                _host(alm), theta, lmax, mmax
            )
        return _to(modes, device=alm.device)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        return RingCoefficients.apply(grad, *ctx.args), None, None, None, None


class RingCoefficients(torch.autograd.Function):
    """The transpose of :class:`RingModes`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, modes: Tensor, theta: Tensor, lmax: int, mmax: int, spin: int
    ) -> Tensor:
        ctx.args = theta, lmax, mmax, spin
        host, weight = _host(modes), torch.ones_like(theta)
        if spin:
            alm = _native_ops.spectral_spin_integrate_recurrence(
                host[0], host[1], theta, weight, lmax, mmax, spin
            )
        else:
            alm = _native_ops.spectral_scalar_integrate_recurrence(
                host, theta, weight, lmax, mmax
            )
        return _to(alm, device=modes.device)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        return RingModes.apply(grad, *ctx.args), None, None, None, None


def _rings(theta: Tensor) -> tuple[Tensor, Tensor | None]:
    """Symmetric rings that hold every ``theta``, and which ring each one is on."""
    n = theta.numel()
    north = theta[: (n + 1) // 2]
    if n > 1 and bool((north.diff() > 0).all() & (north[-1] <= math.pi / 2 + 1e-15)):
        if bool(((theta + theta.flip(0) - math.pi).abs() < 1e-15).all()):
            return theta, None
    south = theta > math.pi / 2
    folded = torch.where(south, math.pi - theta, theta)
    folded, order = folded.sort()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(n)
    rings = torch.cat([folded, math.pi - folded.flip(0)])
    return rings, torch.where(south, 2 * n - 1 - rank, rank)


def has_native_spin(lmax: int, spin: int) -> bool:
    """Whether the native kernels are exact for this spin, away from the poles."""
    return spin <= lmax and (spin < 3 or lmax <= _NATIVE_HIGH_SPIN_LMAX)


def _is_native(value: Tensor, theta: Tensor, lmax: int, spin: int) -> bool:
    return (
        not torch.compiler.is_compiling()
        and value.device.type == "cpu"
        and theta.device.type == "cpu"
        and not theta.requires_grad
        and has_native_spin(lmax, spin)
        and _native_ops.has_spectral_dispatcher()
    )


def _each(function: Any, values: Tensor, ndim: int, *args: Any) -> Tensor:
    """Apply ``function`` to every tensor with ``ndim`` axes of a batch."""
    batch = values.shape[: values.ndim - ndim]
    if not batch:
        return function.apply(values, *args)
    rows = [function.apply(row, *args) for row in values.flatten(0, len(batch) - 1)]
    return torch.stack(rows).unflatten(0, batch)


def _native_modes(
    alm: Tensor, theta: Tensor, lmax: int, mmax: int, spin: int
) -> Tensor:
    rings, ring = _rings(theta.detach().contiguous())
    out = _each(RingModes, alm, 2 if spin else 1, rings, lmax, mmax, spin)
    return out if ring is None else out[..., ring]


def _native_coefficients(
    modes: Tensor, theta: Tensor, lmax: int, mmax: int, spin: int
) -> Tensor:
    rings, ring = _rings(theta.detach().contiguous())
    if ring is not None:
        held = modes.new_zeros((*modes.shape[:-1], rings.numel()))
        modes = held.index_copy(-1, ring, modes)
    return _each(RingCoefficients, modes, 3 if spin else 2, rings, lmax, mmax, spin)


def _polar(theta: Tensor, spin: int) -> Tensor:
    """Points that are too near a pole for the native kernels."""
    if spin not in (1, 2):
        return torch.zeros_like(theta, dtype=torch.bool)
    return torch.sin(theta) < _NATIVE_SPIN_SINE


def modes_from_alm(
    alm: Tensor,
    theta: Tensor,
    lmax: int,
    mmax: int,
    spin: int = 0,
    *,
    block: int | None = None,
) -> Tensor:
    """Sum the degrees at colatitudes ``theta``: ``(..., nalm)`` to ``(..., mmax + 1, n)``.

    With ``spin > 0``, the axis before the last of ``alm`` holds the coefficients of
    spin ``+spin`` and ``-spin``, and the result has the same axis before its last two.
    ``block`` is the number of points at once where PyTorch does the sum.
    """
    alm = alm.to(work_complex_dtype(alm.device))
    theta = _to(theta, device=alm.device, dtype=work_dtype(alm.device))
    if not _is_native(alm, theta, lmax, spin):
        return _torch_modes(alm, theta, lmax, mmax, spin, block)
    polar = _polar(theta, spin)
    if not bool(polar.any()):
        return _native_modes(alm, theta, lmax, mmax, spin)
    out = _torch_modes(alm, theta[polar], lmax, mmax, spin)
    order = torch.cat([torch.nonzero(polar), torch.nonzero(~polar)]).flatten()
    if not bool(polar.all()):
        rest = _native_modes(alm, theta[~polar], lmax, mmax, spin)
        out = torch.cat([out, rest], -1)
    return out[..., order.argsort()]


def alm_from_modes(
    modes: Tensor,
    theta: Tensor,
    lmax: int,
    mmax: int,
    spin: int = 0,
    *,
    block: int | None = None,
) -> Tensor:
    """The transpose of :func:`modes_from_alm`: ``(..., mmax + 1, n)`` to ``(..., nalm)``."""
    modes = modes.to(work_complex_dtype(modes.device))
    theta = _to(theta, device=modes.device, dtype=work_dtype(modes.device))
    if not _is_native(modes, theta, lmax, spin):
        return _torch_coefficients(modes, theta, lmax, mmax, spin, block)
    polar = _polar(theta, spin)
    if not bool(polar.any()):
        return _native_coefficients(modes, theta, lmax, mmax, spin)
    out = _torch_coefficients(modes[..., polar], theta[polar], lmax, mmax, spin)
    if not bool(polar.all()):
        rest = ~polar
        out = out + _native_coefficients(
            modes[..., rest], theta[rest], lmax, mmax, spin
        )
    return out


def _phases(phi: Tensor, mmax: int) -> Tensor:
    angle = torch.arange(mmax + 1, dtype=phi.dtype, device=phi.device)[:, None] * phi
    return torch.polar(torch.ones_like(angle), angle)


def sum_at_points(
    alm: Tensor, theta: Tensor, phi: Tensor, lmax: int, mmax: int, spin: int = 0
) -> Tensor:
    """``sum_{l, m >= 0} alm[l, m] Y_lm`` at points: ``(..., nalm)`` to ``(..., n)``.

    The orders above zero count once. With spin, see :func:`modes_from_alm`.
    """
    size = max(1, _POINT_CHUNK // (mmax + 1))
    parts = [
        (modes_from_alm(alm, t, lmax, mmax, spin) * _phases(p, mmax)).sum(-2)
        for t, p in zip(theta.split(size), phi.split(size), strict=True)
    ]
    return torch.cat(parts, -1)


def project_points(
    values: Tensor, theta: Tensor, phi: Tensor, lmax: int, mmax: int, spin: int = 0
) -> Tensor:
    """The adjoint of :func:`sum_at_points`: ``(..., n)`` to ``(..., nalm)``."""
    size = max(1, _POINT_CHUNK // (mmax + 1))
    chunks = zip(
        values.split(size, -1), theta.split(size), phi.split(size), strict=True
    )
    total: Tensor | None = None
    for v, t, p in chunks:
        modes = v[..., None, :] * _phases(p, mmax).conj()
        part = alm_from_modes(modes, t, lmax, mmax, spin)
        total = part if total is None else total + part
    assert total is not None
    return total
