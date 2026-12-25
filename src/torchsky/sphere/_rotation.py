"""Rotation of spherical-harmonic coefficients, exact at any degree.

A rotation by the Euler angles ``psi, theta, phi`` is two rotations about the pole,
which only change phases, around one about the y axis. That one is ``exp(theta A)`` for
the antisymmetric ``A = -i J_y``, which couples each order ``m`` to its two neighbours
alone. Its Chebyshev series

    ``exp(theta A) = J_0(theta l) + 2 sum_k J_k(theta l) T_k(A / l)``

ends a few terms after ``k = theta l``, and every term costs one product with ``A``. No
Wigner matrix is formed, and rounding errors do not grow, since ``A / l`` has norm one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from .._dtype import work_complex_dtype, work_dtype
from ..device import _to

_CHUNK_VALUES = 1 << 17  # per buffer, to stay in cache


def _bessel(argument: Tensor) -> Tensor:
    """``J_k`` of every argument, down the columns, as far as any is above 1e-17."""
    top = float(argument.abs().max())
    orders = math.ceil(top + 12 * (top + 1) ** (1 / 3) + 20)
    count = 1 << (2 * orders).bit_length()
    sine = torch.sin(2 * math.pi * torch.arange(count, dtype=torch.float64) / count)
    wave = torch.polar(torch.ones(1, dtype=torch.float64), argument[:, None] * sine)
    values = torch.fft.fft(wave, norm="forward").real[:, :orders].T
    # The integral is real for even orders and for odd ones alike.
    return values[: int(torch.nonzero(values.abs() > 1e-17)[:, 0].max()) + 1]


def _turn(coefficients: Tensor, ell: Tensor, angle: float) -> Tensor:
    """``exp(angle A)`` on ``(batch, 2, degrees, orders)``, real and imaginary parts."""
    kind: dict[str, Any] = {"dtype": coefficients.dtype, "device": coefficients.device}
    order = torch.arange(1, coefficients.shape[-1], dtype=torch.float64)
    degree = ell[:, None]
    coupling = ((degree + order) * (degree - order + 1)).clamp(min=0).sqrt()
    coupling = _to(coupling / degree.clamp(min=1), **kind)
    # The order -1 follows from the order 1, as the field is real.
    parity = torch.tensor([1.0, -1.0], **kind)[:, None]
    series = _to(_bessel(angle * ell), **kind)[:, :, None]

    def add_product(total: Tensor, value: Tensor) -> Tensor:
        total[..., 1:].addcmul_(coupling, value[..., :-1], value=-1)
        total[..., :-1].addcmul_(coupling, value[..., 1:])
        if len(order):
            total[..., 0].addcmul_(coupling[:, 0] * parity, value[..., 1])
        return total

    result = coefficients * series[0]
    if len(series) == 1:
        return result
    previous = coefficients.clone()
    current = add_product(torch.zeros_like(previous), previous).mul_(0.5)
    result.addcmul_(series[1], current, value=2)
    for weight in series[2:]:
        previous, current = current, add_product(previous, current)
        result.addcmul_(weight, current, value=2)
    return result


class RotateAlm(torch.autograd.Function):
    """Rotate packed coefficients ``(batch, nalm)`` of real fields with ``mmax = lmax``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, alm: Tensor, psi: float, theta: float, phi: float, lmax: int
    ) -> Tensor:
        ctx.args = psi, theta, phi, lmax
        device = alm.device
        dtype = work_dtype(device)
        order = torch.arange(lmax + 1)
        angle = torch.remainder(torch.tensor(theta, dtype=torch.float64), 2 * math.pi)
        turns = round(float(angle) / math.pi)
        rest = float(angle) - turns * math.pi
        before, after = (
            _to(
                torch.polar(
                    torch.ones(1, dtype=torch.float64), -a * order.to(torch.float64)
                ),
                device=device,
                dtype=work_complex_dtype(device),
            )
            for a in (psi, phi)
        )
        result = torch.zeros_like(alm)
        high = lmax
        while high >= 0:
            size = max(1, _CHUNK_VALUES // (2 * len(alm) * (high + 1)))
            low = max(0, high + 1 - size)
            ell = torch.arange(low, high + 1)
            m = order[: high + 1]
            index = m * (2 * lmax + 1 - m) // 2 + ell[:, None]
            inside = _to(ell[:, None] >= m, device=device)
            index = _to(index.clamp(max=alm.shape[1] - 1), device=device)
            some = torch.where(inside, alm[:, index], 0) * before[: high + 1]
            some[..., 0].imag.zero_()
            parts = torch.stack([some.real, some.imag], 1).to(dtype)
            if turns % 2:  # half a turn about the y axis
                sign = _to(1.0 - 2.0 * (ell % 2), device=device, dtype=dtype)[:, None]
                parts = torch.stack([parts[:, 0] * sign, -parts[:, 1] * sign], 1)
            if rest:
                parts = _turn(parts, ell.to(torch.float64), rest)
            some = torch.complex(parts[:, 0], parts[:, 1]) * after[: high + 1]
            result[:, index[inside]] = some[:, inside].to(result.dtype)
            high = low - 1
        return result

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        psi, theta, phi, lmax = ctx.args
        # A rotation keeps the norm, in which every order above zero counts twice.
        twice = torch.ones(grad.shape[-1], device=grad.device, dtype=grad.real.dtype)
        twice[lmax + 1 :] = 2
        back = RotateAlm.apply(grad / twice, -phi, -theta, -psi, lmax) * twice
        return back, None, None, None, None
