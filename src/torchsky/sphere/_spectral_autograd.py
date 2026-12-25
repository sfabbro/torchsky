"""Autograd functions and CPU recurrences for ring-based HEALPix spectral transforms."""

import torch
from torch import Tensor

from ._modes import RingCoefficients, RingModes, alm_from_modes, modes_from_alm
from ._spectral_basis import _ring_layout_for_nside


def _accumulate_add(
    dst: Tensor, dim: int, index: Tensor, src: Tensor, *, scatter: bool
) -> Tensor:
    """In-place add. MPS has no complex scatter/index_add; split real/imag."""
    if src.is_complex() and src.device.type == "mps":
        real = torch.zeros(dst.shape, dtype=src.real.dtype, device=src.device)
        imag = torch.zeros_like(real)
        if scatter:
            real.scatter_add_(dim, index, src.real)
            imag.scatter_add_(dim, index, src.imag)
        else:
            real.index_add_(dim, index, src.real)
            imag.index_add_(dim, index, src.imag)
        return torch.complex(real, imag)
    if scatter:
        dst.scatter_add_(dim, index, src)
    else:
        dst.index_add_(dim, index, src)
    return dst


def _scalar_ring_integrate_recurrence_cpu(
    s_modes: Tensor,
    *,
    nside: int,
    lmax: int,
    mmax: int,
    pix_w: float,
) -> Tensor:
    """
    Integrate scalar Fourier modes to alms using C++ recurrence (spin=0).

    s_modes: (mmax+1, nrings) complex tensor of Fourier modes per ring
    Returns: (nalm,) complex tensor of alm coefficients
    """
    theta = _ring_layout_for_nside(nside)[2]
    return RingCoefficients.apply(s_modes * pix_w, theta, lmax, mmax, 0)


def _scalar_ring_interpolate_recurrence_cpu(
    alm: Tensor,
    *,
    nside: int,
    lmax: int,
    mmax: int,
) -> Tensor:
    """
    Interpolate scalar alms to Fourier modes using C++ recurrence (spin=0).

    alm: (nalm,) complex tensor of alm coefficients
    Returns: (mmax+1, nrings) complex tensor of Fourier modes per ring
    """
    return RingModes.apply(alm, _ring_layout_for_nside(nside)[2], lmax, mmax, 0)


def _spin_ring_integrate_recurrence_cpu(
    s_plus: Tensor,
    s_minus: Tensor,
    *,
    nside: int,
    lmax: int,
    mmax: int,
    spin: int,
    pix_w: float,
) -> tuple[Tensor, Tensor]:
    """Integrate the Fourier modes of a spin field to its two sets of coefficients."""
    theta, modes = _ring_layout_for_nside(nside)[2], torch.stack([s_plus, s_minus])
    if spin in (1, 2):
        alm = RingCoefficients.apply(modes * pix_w, theta, lmax, mmax, spin)
    else:
        alm = alm_from_modes(modes * pix_w, theta, lmax, mmax, spin)
    return alm[0], alm[1]


def _spin_ring_interpolate_recurrence_cpu(
    a_plus: Tensor,
    a_minus: Tensor,
    *,
    nside: int,
    lmax: int,
    mmax: int,
    spin: int,
) -> tuple[Tensor, Tensor]:
    """The Fourier modes per ring of a spin field from its two sets of coefficients."""
    theta, alm = _ring_layout_for_nside(nside)[2], torch.stack([a_plus, a_minus])
    if spin in (1, 2):
        modes = RingModes.apply(alm, theta, lmax, mmax, spin)
    else:
        modes = modes_from_alm(alm, theta, lmax, mmax, spin)
    return modes[0], modes[1]
