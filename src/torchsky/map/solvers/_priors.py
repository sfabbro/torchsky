"""Internal solver hooks for field fitting and discrete inverse mapmaking."""

from __future__ import annotations

from ._core import BoundObservationOperator
from ._state import (
    _scene_state_tensor,
    build_state_diagonal_operator,
    build_state_kronecker_operator,
    build_state_matrix_operator,
)
from ._types import ApplyNoiseFn


import torch
from torch import Tensor

from ...sphere.spectral import _alm_ell_array
from ...sphere._spectral_layout import _alm_m_array
from ..operators.bundle import ObservationOperatorBundle
from ..scenes import (
    SceneRepresentation,
)
from ..target import TargetRenderSpec
from ...device import _as_tensor, _to


def _coefficient_multiplicity(lmax: int, mmax: int) -> Tensor:
    """1 for ``m = 0`` and 2 for ``m > 0``, in alm order.

    The coefficients of a real sky have ``E|a_lm|^2 = C_l``. That is one real
    number of variance ``C_l`` at ``m = 0``, and a real and an imaginary part of
    variance ``C_l / 2`` each at ``m > 0``: ``-2 ln p`` is ``|a|^2 / C_l`` and
    ``2 |a|^2 / C_l``.
    """
    return 1.0 + (_alm_m_array(lmax, mmax) > 0).to(dtype=torch.float64)


def _variance_floor(variances: Tensor, min_variance: float | None) -> float:
    """``min_variance``, or the smallest variance float64 tells from zero next to the largest."""
    if min_variance is not None:
        floor = float(min_variance)
        if not floor >= 0.0:
            raise ValueError("min_variance must be non-negative")
        return floor
    largest = float(variances.max())
    if not largest > 0.0:
        raise ValueError(
            "the prior spectrum has no positive power; pass min_variance to hold "
            "every coefficient near zero"
        )
    return torch.finfo(torch.float64).eps * largest


def _whitening_factor(covariance: Tensor, *, name: str) -> Tensor:
    """``W`` with ``W^H W = covariance^-1``, for one matrix or a stack of them.

    ``W`` is the inverse of the lower Cholesky factor, taken after the rows and
    columns are divided by the standard deviations, so the unit does not matter.
    """
    std = torch.diagonal(covariance, dim1=-2, dim2=-1).real.sqrt()
    if not bool((torch.isfinite(std) & (std > 0)).all()):
        raise ValueError(f"{name} must have a positive diagonal")
    correlation = covariance / (std[..., :, None] * std[..., None, :])
    factor, info = torch.linalg.cholesky_ex(correlation)
    if bool((info != 0).any()):
        raise ValueError(f"{name} is not positive definite; add variance with jitter")
    eye = torch.eye(
        covariance.shape[-1], dtype=covariance.dtype, device=covariance.device
    ).expand_as(covariance)
    inverse = torch.linalg.solve_triangular(factor, eye, upper=False)
    return inverse / std[..., None, :]


def harmonic_degree_diagonal(
    *,
    lmax: int,
    mmax: int | None = None,
    power: float = 1.0,
    ell_offset: float = 0.0,
    amplitude: float = 1.0,
    include_monopole: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> Tensor:
    ll = int(lmax)
    mm = int(ll if mmax is None else mmax)
    if ll < 0:
        raise ValueError("lmax must be non-negative")
    if mm < 0 or mm > ll:
        raise ValueError("mmax must satisfy 0 <= mmax <= lmax")
    ell = _alm_ell_array(ll, mm).to(device=device)
    diagonal = float(amplitude) * torch.pow(
        ell.to(dtype=torch.float64) + float(ell_offset),
        float(power),
    )
    if include_monopole:
        diagonal = torch.where(ell == 0, torch.ones_like(diagonal), diagonal)
    else:
        diagonal = torch.where(ell == 0, torch.zeros_like(diagonal), diagonal)
    return diagonal.to(dtype=dtype)


def build_harmonic_degree_prior_operator(
    reference_state: Tensor,
    *,
    lmax: int,
    mmax: int | None = None,
    power: float = 1.0,
    ell_offset: float = 0.0,
    amplitude: float = 1.0,
    include_monopole: bool = True,
    apply_noise: ApplyNoiseFn | None = None,
) -> BoundObservationOperator:
    """Bind a power-law penalty on spherical-harmonic coefficients.

    The operator multiplies the coefficients of degree ``l`` by ``amplitude *
    (l + ell_offset) ** power``, so a positive ``power`` prefers a smooth map.
    ``reference_state`` fixes the coefficient layout and dtype. The ``l = 0``
    coefficient has weight 1 with ``include_monopole``, else 0 (no penalty).
    """
    state = torch.as_tensor(reference_state)
    if state.ndim == 1:
        diagonal = harmonic_degree_diagonal(
            lmax=lmax,
            mmax=mmax,
            power=power,
            ell_offset=ell_offset,
            amplitude=amplitude,
            include_monopole=include_monopole,
            dtype=torch.float32,
            device=state.device,
        ).to(dtype=state.real.dtype if state.is_complex() else state.dtype)
    elif state.ndim == 2 and int(state.shape[0]) == 2:
        base = harmonic_degree_diagonal(
            lmax=lmax,
            mmax=mmax,
            power=power,
            ell_offset=ell_offset,
            amplitude=amplitude,
            include_monopole=include_monopole,
            dtype=torch.float32,
            device=state.device,
        ).to(dtype=state.real.dtype if state.is_complex() else state.dtype)
        diagonal = torch.stack([base, base], dim=0)
    else:
        raise ValueError(
            "reference_state for harmonic prior must be shape (nalm,) or (2, nalm)"
        )
    return build_state_diagonal_operator(
        state,
        diagonal,
        apply_noise=apply_noise,
    )


def harmonic_dense_covariance(
    *,
    lmax: int,
    mmax: int | None = None,
    ell_correlation_length: float = 1.0,
    diagonal_jitter: float = 1.0e-3,
    amplitude: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> Tensor:
    """Dense squared-exponential covariance over harmonic coefficient index.

    Entries are ``amplitude * exp(-0.5 * (dl / ell_correlation_length) ** 2)``
    for coefficients up to ``lmax`` and ``mmax``, and the diagonal is raised by
    the fraction ``diagonal_jitter`` of ``amplitude``. Returns a ``(nalm,
    nalm)`` tensor.
    """
    ll = int(lmax)
    mm = int(ll if mmax is None else mmax)
    if ll < 0:
        raise ValueError("lmax must be non-negative")
    if mm < 0 or mm > ll:
        raise ValueError("mmax must satisfy 0 <= mmax <= lmax")
    if ell_correlation_length <= 0.0:
        raise ValueError("ell_correlation_length must be positive")
    ell = _to(_alm_ell_array(ll, mm), dtype=torch.float64, device=device)
    delta = ell[:, None] - ell[None, :]
    cov = float(amplitude) * torch.exp(
        -0.5 * torch.square(delta / float(ell_correlation_length))
    )
    cov = cov + float(amplitude) * float(diagonal_jitter) * torch.eye(
        int(cov.shape[0]),
        dtype=cov.dtype,
        device=cov.device,
    )
    return cov.to(dtype=dtype)


def harmonic_cl_diagonal(
    *,
    lmax: int,
    cls: Tensor,
    mmax: int | None = None,
    beam_transfer: Tensor | None = None,
    min_variance: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> Tensor:
    """Weights that whiten the harmonic coefficients of a real sky of spectrum ``cls``.

    The weight is ``1 / sqrt(C_l)`` at ``m = 0`` and ``sqrt(2 / C_l)`` at ``m >
    0``, where the real and imaginary parts have variance ``C_l / 2`` each: the
    squared norm of the weighted coefficients is ``-2 ln p`` up to a constant.
    ``beam_transfer`` multiplies ``C_l`` by the squared beam. Variances below
    ``min_variance`` are raised to it; by default that is ``2.2e-16`` of the
    largest one, so a degree without power is held at zero in any unit.
    """
    ll = int(lmax)
    mm = int(ll if mmax is None else mmax)
    if ll < 0:
        raise ValueError("lmax must be non-negative")
    if mm < 0 or mm > ll:
        raise ValueError("mmax must satisfy 0 <= mmax <= lmax")
    cl_t = _as_tensor(cls, dtype=torch.float64, device=device)
    if cl_t.ndim != 1 or int(cl_t.numel()) < ll + 1:
        raise ValueError("cls must be a 1D spectrum with length >= lmax+1")
    variance_l = cl_t[: ll + 1]
    if beam_transfer is not None:
        beam_t = _as_tensor(beam_transfer, dtype=torch.float64, device=device)
        if beam_t.ndim != 1 or int(beam_t.numel()) < ll + 1:
            raise ValueError(
                "beam_transfer must be a 1D spectrum with length >= lmax+1"
            )
        variance_l = variance_l * torch.square(beam_t[: ll + 1])
    variance_l = torch.clamp(variance_l, min=_variance_floor(variance_l, min_variance))
    ell = _alm_ell_array(ll, mm).to(device=variance_l.device)
    multiplicity = _coefficient_multiplicity(ll, mm).to(device=variance_l.device)
    diagonal = torch.sqrt(multiplicity / variance_l.index_select(0, ell))
    return diagonal.to(dtype=dtype)


def build_harmonic_dense_prior_operator(
    reference_state: Tensor,
    covariance: Tensor,
    *,
    apply_noise: ApplyNoiseFn | None = None,
    jitter: float = 0.0,
) -> BoundObservationOperator:
    """Bind a Gaussian harmonic prior from a dense coefficient covariance.

    The operator applies ``W`` with ``W^H W = (covariance + jitter * I)^-1`` to
    the flattened coefficients ``a``, so the penalty ``|W a|^2`` is ``a^H
    (covariance + jitter * I)^-1 a``. ``jitter`` is a variance in the unit of
    ``covariance``. A state of shape ``(2, nalm)`` takes a covariance of
    ``(2 * nalm, 2 * nalm)``, or one of ``(nalm, nalm)`` for both rows.
    """
    state = torch.as_tensor(reference_state)
    covariance_t = torch.as_tensor(covariance)
    nstate = int(state.numel())
    if state.ndim == 1:
        if covariance_t.shape != (nstate, nstate):
            raise ValueError("covariance shape must match flattened harmonic state")
    elif state.ndim == 2 and int(state.shape[0]) == 2:
        nalm = int(state.shape[1])
        if covariance_t.shape == (nalm, nalm):
            covariance_t = torch.block_diag(covariance_t, covariance_t)
        elif covariance_t.shape != (nstate, nstate):
            raise ValueError(
                "spin-harmonic covariance must have shape (nalm, nalm) or (2*nalm, 2*nalm)"
            )
    else:
        raise ValueError(
            "reference_state for dense harmonic prior must be shape (nalm,) or (2, nalm)"
        )
    eye = torch.eye(nstate, dtype=covariance_t.dtype, device=covariance_t.device)
    return build_state_matrix_operator(
        state,
        _whitening_factor(covariance_t + float(jitter) * eye, name="covariance"),
        apply_noise=apply_noise,
    )


def build_harmonic_cl_prior_operator(
    reference_state: Tensor,
    *,
    lmax: int,
    cls: Tensor | tuple[Tensor, Tensor] | list[Tensor],
    mmax: int | None = None,
    beam_transfer: Tensor | tuple[Tensor, Tensor] | list[Tensor] | None = None,
    min_variance: float | None = None,
    apply_noise: ApplyNoiseFn | None = None,
) -> BoundObservationOperator:
    """Bind a Gaussian harmonic prior with a per-multipole angular power spectrum.

    The operator whitens the coefficients of a real sky of power ``C_l``, or
    ``C_l`` times the square of ``beam_transfer`` (see
    :func:`harmonic_cl_diagonal`). Next to data blocks weighted by their inverse
    noise variance, a joint solve then gives the Wiener filter.
    ``reference_state`` fixes the coefficient layout and dtype. A degree without
    power is held at zero; ``min_variance`` sets a larger smallest variance.
    """
    state = torch.as_tensor(reference_state)
    if state.ndim == 1:
        diagonal = harmonic_cl_diagonal(
            lmax=lmax,
            mmax=mmax,
            cls=torch.as_tensor(cls),
            beam_transfer=None
            if beam_transfer is None
            else torch.as_tensor(beam_transfer),
            min_variance=min_variance,
            dtype=state.real.dtype if state.is_complex() else state.dtype,
            device=state.device,
        )
        return build_state_diagonal_operator(
            state,
            diagonal,
            apply_noise=apply_noise,
        )
    if state.ndim == 2 and int(state.shape[0]) == 2:
        if isinstance(cls, (tuple, list)):
            if len(cls) != 2:
                raise ValueError(
                    "spin harmonic cls must be a single spectrum or a length-2 sequence"
                )
            cls_e, cls_b = cls
        else:
            cls_e = cls_b = cls
        if beam_transfer is None:
            beam_e = beam_b = None
        elif isinstance(beam_transfer, (tuple, list)):
            if len(beam_transfer) != 2:
                raise ValueError(
                    "spin harmonic beam_transfer must be a single spectrum or a length-2 sequence"
                )
            beam_e, beam_b = beam_transfer
        else:
            beam_e = beam_b = beam_transfer
        diag_e = harmonic_cl_diagonal(
            lmax=lmax,
            mmax=mmax,
            cls=torch.as_tensor(cls_e),
            beam_transfer=None if beam_e is None else torch.as_tensor(beam_e),
            min_variance=min_variance,
            dtype=state.real.dtype if state.is_complex() else state.dtype,
            device=state.device,
        )
        diag_b = harmonic_cl_diagonal(
            lmax=lmax,
            mmax=mmax,
            cls=torch.as_tensor(cls_b),
            beam_transfer=None if beam_b is None else torch.as_tensor(beam_b),
            min_variance=min_variance,
            dtype=state.real.dtype if state.is_complex() else state.dtype,
            device=state.device,
        )
        diagonal = torch.stack([diag_e, diag_b], dim=0)
        return build_state_diagonal_operator(
            state,
            diagonal,
            apply_noise=apply_noise,
        )
    raise ValueError(
        "reference_state for harmonic Cl prior must be shape (nalm,) or (2, nalm)"
    )


def build_spin_harmonic_kronecker_prior_operator(
    reference_state: Tensor,
    *,
    harmonic_factor: Tensor,
    eb_coupling: Tensor | None = None,
    apply_noise: ApplyNoiseFn | None = None,
) -> BoundObservationOperator:
    state = torch.as_tensor(reference_state)
    if state.ndim != 2 or int(state.shape[0]) != 2:
        raise ValueError(
            "spin-harmonic Kronecker prior requires reference_state shape (2, nalm)"
        )
    harmonic_t = torch.as_tensor(harmonic_factor)
    if harmonic_t.ndim == 1:
        harmonic_t = torch.diag(harmonic_t)
    if harmonic_t.ndim != 2 or int(harmonic_t.shape[1]) != int(state.shape[1]):
        raise ValueError("harmonic_factor must have shape (out_nalm, nalm) or (nalm,)")
    if eb_coupling is None:
        eb_t = torch.eye(2, dtype=harmonic_t.dtype, device=harmonic_t.device)
    else:
        eb_t = _as_tensor(eb_coupling, dtype=harmonic_t.dtype, device=harmonic_t.device)
        if eb_t.ndim != 2 or tuple(eb_t.shape) != (2, 2):
            raise ValueError("eb_coupling must have shape (2, 2)")
    return build_state_kronecker_operator(
        state,
        eb_t,
        harmonic_t,
        apply_noise=apply_noise,
    )


def teb_cls_precision_factors(
    *,
    lmax: int,
    cls_tt: Tensor,
    cls_ee: Tensor,
    cls_bb: Tensor,
    cls_te: Tensor | None = None,
    cls_tb: Tensor | None = None,
    cls_eb: Tensor | None = None,
    mmax: int | None = None,
    beam_transfer_t: Tensor | None = None,
    beam_transfer_pol: Tensor | None = None,
    min_variance: float | None = None,
    jitter: float = 0.0,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | None = None,
) -> Tensor:
    """Matrices ``W``, one for each coefficient, that whiten joint T/E/B coefficients.

    ``W^H W`` is the inverse of the 3x3 covariance of the degree, times 2 for
    ``m > 0`` (see :func:`harmonic_cl_diagonal`), with the beams applied to the
    spectra. ``min_variance`` plus ``jitter`` is added to the three variances;
    by default that is ``2.2e-16`` of the largest one. Shape ``(nalm, 3, 3)``.
    """
    ll = int(lmax)
    mm = int(ll if mmax is None else mmax)
    if ll < 0:
        raise ValueError("lmax must be non-negative")
    if mm < 0 or mm > ll:
        raise ValueError("mmax must satisfy 0 <= mmax <= lmax")
    cl_tt = _as_tensor(cls_tt, dtype=torch.float64, device=device)
    cl_ee = _as_tensor(cls_ee, dtype=torch.float64, device=device)
    cl_bb = _as_tensor(cls_bb, dtype=torch.float64, device=device)
    for name, arr in (("cls_tt", cl_tt), ("cls_ee", cl_ee), ("cls_bb", cl_bb)):
        if arr.ndim != 1 or int(arr.numel()) < ll + 1:
            raise ValueError(f"{name} must be a 1D spectrum with length >= lmax+1")
    cl_te = (
        torch.zeros(ll + 1, dtype=torch.float64, device=device)
        if cls_te is None
        else _as_tensor(cls_te, dtype=torch.float64, device=device)
    )
    cl_tb = (
        torch.zeros(ll + 1, dtype=torch.float64, device=device)
        if cls_tb is None
        else _as_tensor(cls_tb, dtype=torch.float64, device=device)
    )
    cl_eb = (
        torch.zeros(ll + 1, dtype=torch.float64, device=device)
        if cls_eb is None
        else _as_tensor(cls_eb, dtype=torch.float64, device=device)
    )
    for name, arr in (("cls_te", cl_te), ("cls_tb", cl_tb), ("cls_eb", cl_eb)):
        if arr.ndim != 1 or int(arr.numel()) < ll + 1:
            raise ValueError(f"{name} must be a 1D spectrum with length >= lmax+1")
    bt = (
        torch.ones(ll + 1, dtype=torch.float64, device=device)
        if beam_transfer_t is None
        else _as_tensor(beam_transfer_t, dtype=torch.float64, device=device)
    )
    bp = (
        torch.ones(ll + 1, dtype=torch.float64, device=device)
        if beam_transfer_pol is None
        else _as_tensor(beam_transfer_pol, dtype=torch.float64, device=device)
    )
    if bt.ndim != 1 or int(bt.numel()) < ll + 1:
        raise ValueError("beam_transfer_t must be a 1D spectrum with length >= lmax+1")
    if bp.ndim != 1 or int(bp.numel()) < ll + 1:
        raise ValueError(
            "beam_transfer_pol must be a 1D spectrum with length >= lmax+1"
        )

    cl_tt, cl_ee, cl_bb, cl_te, cl_tb, cl_eb, bt, bp = (
        arr[: ll + 1] for arr in (cl_tt, cl_ee, cl_bb, cl_te, cl_tb, cl_eb, bt, bp)
    )
    tt, ee, bb = cl_tt * bt * bt, cl_ee * bp * bp, cl_bb * bp * bp
    te, tb, eb = cl_te * bt * bp, cl_tb * bt * bp, cl_eb * bp * bp
    added = _variance_floor(torch.stack([tt, ee, bb]), min_variance) + float(jitter)
    covariance = torch.stack(
        [tt + added, te, tb, te, ee + added, eb, tb, eb, bb + added], dim=-1
    ).reshape(ll + 1, 3, 3)
    factors_l = _whitening_factor(covariance, name="T/E/B covariance")
    ell = _alm_ell_array(ll, mm).to(device=factors_l.device)
    multiplicity = _coefficient_multiplicity(ll, mm).to(device=factors_l.device)
    factors = factors_l.index_select(0, ell) * multiplicity.sqrt()[:, None, None]
    return factors.to(dtype=dtype)


def build_teb_cls_prior_operator(
    reference_state: Tensor,
    *,
    lmax: int,
    cls_tt: Tensor,
    cls_ee: Tensor,
    cls_bb: Tensor,
    cls_te: Tensor | None = None,
    cls_tb: Tensor | None = None,
    cls_eb: Tensor | None = None,
    mmax: int | None = None,
    beam_transfer_t: Tensor | None = None,
    beam_transfer_pol: Tensor | None = None,
    min_variance: float | None = None,
    jitter: float = 0.0,
    apply_noise: ApplyNoiseFn | None = None,
) -> BoundObservationOperator:
    """Bind a joint T/E/B Gaussian prior from auto and cross spectra.

    ``reference_state`` has shape ``(3, nalm)``. The operator whitens the three
    coefficients of each ``(l, m)`` together, with the 3x3 covariance made of
    ``cls_tt``, ``cls_ee``, ``cls_bb`` and the optional cross spectra (see
    :func:`teb_cls_precision_factors`). ``jitter`` is a variance that makes
    fully correlated spectra invertible.
    """
    state = torch.as_tensor(reference_state)
    if state.ndim != 2 or int(state.shape[0]) != 3:
        raise ValueError("TEB Cl prior requires reference_state shape (3, nalm)")
    factors = teb_cls_precision_factors(
        lmax=lmax,
        mmax=mmax,
        cls_tt=cls_tt,
        cls_ee=cls_ee,
        cls_bb=cls_bb,
        cls_te=cls_te,
        cls_tb=cls_tb,
        cls_eb=cls_eb,
        beam_transfer_t=beam_transfer_t,
        beam_transfer_pol=beam_transfer_pol,
        min_variance=min_variance,
        jitter=jitter,
        dtype=state.dtype if state.is_complex() else torch.complex64,
        device=state.device,
    )
    target = TargetRenderSpec(
        header={
            "NAXIS": 2,
            "NAXIS1": int(state.shape[1]),
            "NAXIS2": 3,
        },
        shape=(3, int(state.shape[1])),
    )

    def _apply_operator(
        scene: SceneRepresentation, target_spec: TargetRenderSpec
    ) -> Tensor:
        del target_spec
        tensor = _scene_state_tensor(scene)
        if tuple(tensor.shape) != tuple(state.shape):
            raise ValueError("TEB Cl prior received a scene with incompatible shape")
        tensor_t = _to(tensor, dtype=factors.dtype, device=factors.device)
        mapped = torch.einsum("nij,jn->in", factors, tensor_t)
        return _to(mapped, dtype=tensor.dtype, device=tensor.device)

    def _apply_adjoint(tensor: Tensor) -> Tensor:
        mapped = torch.as_tensor(tensor)
        if tuple(mapped.shape) != tuple(state.shape):
            raise ValueError(
                "TEB Cl prior adjoint received data with incompatible shape"
            )
        mapped_t = _to(mapped, dtype=factors.dtype, device=factors.device)
        adj = torch.einsum("nij,in->jn", torch.conj(factors), mapped_t)
        return _to(adj, dtype=state.dtype, device=state.device)

    return BoundObservationOperator(
        operators=ObservationOperatorBundle(),
        target=target,
        apply_operator=_apply_operator,
        apply_adjoint=_apply_adjoint,
        apply_noise=apply_noise,
    )
