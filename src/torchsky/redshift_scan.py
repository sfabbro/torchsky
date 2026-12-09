"""Profile-likelihood scan over integer shifts on a uniform ``u = ln(λ/Å)`` grid.

Data ``f_i`` with weights ``w_i ≥ 0`` sit on ``u_i = u_0 + i Δu``. Rest-frame
templates ``T_k`` are sampled on the same step ``Δu``; template sample ``j``
sits at ``u_0 + (template_offset + j) Δu``. At an integer lag ``l`` (rapidity
``ζ = l Δu``) the model is linear in the coefficients ``a_km``:

``m_i(l) = Σ_{k,m} a_km G_m(u_i) T_k(u_i − l Δu)``,

where ``G_m`` are observed-frame functions (Legendre terms times fixed masks or
transmission factors). With the normal equations

``b_km(l) = [(w f G_m) ⋆ T_k](l)``,
``A_(km),(k'm')(l) = [(w G_m G_m') ⋆ (T_k T_k')](l)``,

the profile likelihood is ``χ²(l) = Σ w f² − bᵀ A⁻¹ b``. :func:`profile_scan`
computes every ``b`` and ``A`` entry for all lags at once as zero-padded linear
correlations by real FFT, in float64, and evaluates ``χ²`` about a reference
coefficient vector, ``χ²(l) = χ²_ref(l) − rᵀ A⁻¹ r`` with ``r = b − A a_ref``,
assembling and factoring ``A`` in blocks of lags.
That form is exact for any ``a_ref``; it keeps Cholesky round-off away from the
``(S/N)² N``-sized terms, which the plain form subtracts.

Every lag of one call is scored on the same pixels: those whose template
sample exists at every scanned lag. :func:`direct_chi2` is the brute-force
float64 oracle on the same pixels. :func:`local_minima` and
:func:`parabolic_minimum` locate minima and refine them below one lag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from torch import Tensor

OutsidePolicy = Literal["raise", "drop"]
ReferencePolicy = Literal["best-constant", "per-lag"]

_EPS64 = float(torch.finfo(torch.float64).eps)

# Peak complex128 elements held by one block of FFT products (256 MiB). It
# bounds memory only: blocks are independent, so results do not depend on it.
_FFT_BLOCK_ELEMENTS = 1 << 24

# Bytes of one lag block of [B, L_b, P, P] float64 normal matrices. The solve
# holds about four such buffers at once (A, its certification shift and the two
# factors); blocks are independent, so results do not depend on it.
_SOLVE_BLOCK_BYTES = 1 << 26


class NotPositiveDefiniteError(ValueError):
    """The normal matrix ``A`` is not certifiably positive definite at some lags.

    Attributes:
        mask: bool ``[B, L]``, True at the failing (object, lag) pairs.
        lags: int64 ``[L]``, the scanned lags.
    """

    def __init__(self, message: str, mask: Tensor, lags: Tensor) -> None:
        super().__init__(message)
        self.mask = mask
        self.lags = lags


# --------------------------------------------------------------------- results


@dataclass(frozen=True)
class ScanResult:
    """Output of :func:`profile_scan`.

    Attributes:
        chi2: ``[B, L]`` float64 profile ``χ²`` (plus ``ridge · |a|²`` when
            ``ridge > 0``).
        lags: ``[L]`` int64 scanned lags, strictly increasing.
        zeta: ``[L]`` float64 rapidities ``lags · du``.
        minima: ``[B, L]`` bool interior local minima (:func:`local_minima`).
        n_pixels: ``[B]`` int64 positive-weight pixels scored at every lag.
        reference: ``[B, K, M]`` float64 lag-constant reference coefficients,
            or ``None`` for ``reference="per-lag"``.
        coefficients: ``[B, L, K, M]`` float64 best-fit coefficients when
            requested, else ``None``.
        variances: ``[B, L, K, M]`` float64 diagonal of ``A⁻¹``, each
            coefficient's variance at unit-weighted ``χ²``, when requested,
            else ``None``.
    """

    chi2: Tensor
    lags: Tensor
    zeta: Tensor
    minima: Tensor
    n_pixels: Tensor
    reference: Tensor | None = None
    coefficients: Tensor | None = None
    variances: Tensor | None = None


class ParabolicMinimum(NamedTuple):
    """Vertex of the parabola through a minimum and its two neighbours.

    ``lag`` is fractional (float64), ``chi2`` the parabola's value there, and
    ``curvature`` its second derivative ``d²χ²/dl²`` (``> 0``).
    """

    lag: Tensor
    chi2: Tensor
    curvature: Tensor


# ------------------------------------------------------------------ validation


def _require_float64(name: str, value: Tensor) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype != torch.float64:
        raise TypeError(f"{name} must be float64, got {value.dtype}")


def _as_lags(lags: Tensor | tuple[int, int], device: torch.device) -> Tensor:
    if isinstance(lags, tuple):
        if len(lags) != 2 or not all(
            isinstance(v, int) and not isinstance(v, bool) for v in lags
        ):
            raise ValueError(f"lag range must be (lo, hi) integers, got {lags!r}")
        lo, hi = lags
        if lo > hi:
            raise ValueError(f"lag range needs lo <= hi, got {lags!r}")
        return torch.arange(lo, hi + 1, dtype=torch.int64, device=device)
    if not isinstance(lags, Tensor) or lags.dtype not in (torch.int32, torch.int64):
        raise TypeError("lags must be an int32/int64 tensor or a (lo, hi) tuple")
    if lags.ndim != 1 or lags.numel() == 0:
        raise ValueError("lags must be a non-empty 1-D tensor")
    lags = lags.to(device=device, dtype=torch.int64)
    if lags.numel() > 1 and not bool((lags[1:] > lags[:-1]).all()):
        raise ValueError("lags must be strictly increasing")
    return lags


def _validate_inputs(
    flux: Tensor, weight: Tensor, templates: Tensor, observed_basis: Tensor
) -> None:
    for name, value in (
        ("flux", flux),
        ("weight", weight),
        ("templates", templates),
        ("observed_basis", observed_basis),
    ):
        _require_float64(name, value)
    if flux.ndim != 2 or weight.shape != flux.shape:
        raise ValueError(
            f"flux and weight must both be [B, N], got {tuple(flux.shape)} "
            f"and {tuple(weight.shape)}"
        )
    batch, n_pix = flux.shape
    if templates.ndim != 2 or templates.shape[0] == 0 or templates.shape[1] == 0:
        raise ValueError(f"templates must be [K, N_t], got {tuple(templates.shape)}")
    if (
        observed_basis.ndim != 3
        or observed_basis.shape[0] not in (1, batch)
        or observed_basis.shape[1] == 0
        or observed_basis.shape[2] != n_pix
    ):
        raise ValueError(
            f"observed_basis must be [B or 1, M, N] with N = {n_pix}, got "
            f"{tuple(observed_basis.shape)}"
        )
    devices = {t.device for t in (flux, weight, templates, observed_basis)}
    if len(devices) != 1:
        raise ValueError(
            f"inputs must share one device, got {sorted(map(str, devices))}"
        )
    if not bool(torch.isfinite(weight).all()) or bool((weight < 0).any()):
        raise ValueError("weight must be finite and >= 0")
    if not bool(torch.isfinite(flux[weight > 0]).all()):
        raise ValueError("flux must be finite where weight > 0")
    if not bool(torch.isfinite(templates).all()):
        raise ValueError("templates must be finite")
    if not bool(torch.isfinite(observed_basis).all()):
        raise ValueError("observed_basis must be finite")


def _validate_scalars(
    du: float, template_offset: int, ridge: float, outside: str
) -> None:
    if not (isinstance(du, (int, float)) and math.isfinite(du) and du > 0.0):
        raise ValueError(f"du must be finite and > 0, got {du!r}")
    if isinstance(template_offset, bool) or not isinstance(template_offset, int):
        raise TypeError(f"template_offset must be an int, got {template_offset!r}")
    if not (isinstance(ridge, (int, float)) and math.isfinite(ridge) and ridge >= 0.0):
        raise ValueError(f"ridge must be finite and >= 0, got {ridge!r}")
    if outside not in ("raise", "drop"):
        raise ValueError(f"outside must be 'raise' or 'drop', got {outside!r}")


def _scored_window(
    weight: Tensor,
    n_template: int,
    lag_lo: int,
    lag_hi: int,
    offset: int,
    outside: str,
) -> tuple[Tensor, int, int]:
    """Weights restricted to pixels covered at every lag, and their column span.

    Pixel ``i`` uses template sample ``i − l − offset``; it exists for every
    ``l`` in ``[lag_lo, lag_hi]`` iff ``lag_hi + offset ≤ i ≤ lag_lo + offset +
    n_template − 1``.
    """
    n_pix = weight.shape[-1]
    first = max(lag_hi + offset, 0)
    last = min(lag_lo + offset + n_template - 1, n_pix - 1)
    covered = torch.zeros(n_pix, dtype=torch.bool, device=weight.device)
    if first <= last:
        covered[first : last + 1] = True
    positive = weight > 0
    uncovered = positive & ~covered
    if outside == "raise" and bool(uncovered.any()):
        raise ValueError(
            f"{int(uncovered.sum())} positive-weight pixels have no template "
            f"sample at some lag in [{lag_lo}, {lag_hi}]; extend "
            "the templates, narrow the lags, or pass outside='drop'"
        )
    weight = torch.where(covered, weight, torch.zeros((), dtype=weight.dtype))
    scored = positive & covered
    empty = ~scored.any(dim=-1)
    if bool(empty.any()):
        bad = int(torch.nonzero(empty)[0, 0])
        raise ValueError(
            f"{int(empty.sum())} objects (first: {bad}) have no positive-weight "
            "pixel covered by the templates at every scanned lag"
        )
    columns = torch.nonzero(scored.any(dim=0)).flatten()
    return weight, int(columns[0]), int(columns[-1])


def _next_fast_len(n: int) -> int:
    """Smallest 5-smooth integer ``≥ n`` (fast pocketfft/cuFFT sizes)."""
    best = 1 << max(n - 1, 0).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            value = p35
            while value < n:
                value *= 2
            best = min(best, value)
            p35 *= 3
        p5 *= 5
    return best


# -------------------------------------------------------------- normal equations


class _NormalEquations(NamedTuple):
    """FFT correlations of every lag; ``A`` is assembled per lag block.

    ``table[b, l, d]`` holds the distinct correlation ``d = pm · Kp + pk`` of
    ``(w G_m G_m')`` (pair ``pm``) with ``(T_k T_k')`` (pair ``pk``):
    ``A_(km),(k'm')`` and ``A_(km'),(k'm)`` are the same correlation, so only
    ``Mp · Kp`` of the ``P(P+1)/2`` upper entries are distinct. ``index[i, j]``
    maps an entry of ``A`` to its column of ``table``.
    """

    b: Tensor  # [B, L, P]
    table: Tensor  # [B, L, Mp * Kp]
    index: Tensor  # [P, P] int64 into the last axis of table
    error: Tensor  # [B, P, P] bound on |FFT error| of each A entry
    sum_wff: Tensor  # [B]
    n_pixels: Tensor  # [B]

    def block(self, start: int, stop: int) -> Tensor:
        """``A`` for lags ``start:stop`` as a fresh ``[B, stop − start, P, P]``."""
        return self.assemble(self.table[:, start:stop])

    def assemble(self, rows: Tensor) -> Tensor:
        """``A`` from correlation rows ``[B, Lb, Mp·Kp]`` as ``[B, Lb, P, P]``."""
        n_p = self.index.shape[0]
        index = self.index.reshape(1, 1, -1).expand(rows.shape[0], rows.shape[1], -1)
        out = torch.gather(rows, -1, index)  # a gather, not index_select: ~6x faster
        return out.reshape(rows.shape[0], rows.shape[1], n_p, n_p)

    @property
    def A(self) -> Tensor:
        """The full ``[B, L, P, P]`` stack (diagnostics and tests only)."""
        return self.block(0, self.table.shape[1])


def _upper_pairs(n: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """Upper-triangle index pairs and the symmetric lookup ``[n, n] -> pair``."""
    rows, cols = torch.triu_indices(n, n, device=device)
    lookup = torch.empty(n, n, dtype=torch.int64, device=device)
    pair = torch.arange(rows.numel(), device=device)
    lookup[rows, cols] = pair
    lookup[cols, rows] = pair
    return rows, cols, lookup


def _correlate_all(x_hat: Tensor, y_hat: Tensor, n: int, t: Tensor) -> Tensor:
    """``Σ_p x_ip y_j,p+t`` for every (row ``i`` of ``x``, row ``j`` of ``y``).

    ``x_hat`` is ``[B, X, nf]`` and ``y_hat`` ``[Y, nf]``; returns
    ``[B, L, X, Y]`` (lag-major, so a lag block is a contiguous slice). The
    conjugate is taken once and the products are broadcast, not gathered.
    """
    batch, n_x, n_freq = x_hat.shape
    n_y = y_hat.shape[0]
    out = torch.empty(
        batch, t.numel(), n_x, n_y, dtype=torch.float64, device=x_hat.device
    )
    x_conj = x_hat.conj()
    block = max(1, _FFT_BLOCK_ELEMENTS // max(1, batch * n_freq))
    for i in range(n_x):
        xi = x_conj[:, i, None, :]  # [B, 1, nf]
        for start in range(0, n_y, block):
            stop = min(start + block, n_y)
            product = xi * y_hat[start:stop]  # [B, y, nf]
            values = torch.fft.irfft(product, n=n, dim=-1)[..., t]  # [B, y, L]
            out[:, :, i, start:stop] = values.transpose(1, 2)
    return out


def _normal_equations(
    flux: Tensor,
    weight: Tensor,
    templates: Tensor,
    observed_basis: Tensor,
    lags: Tensor,
    template_offset: int,
    outside: str,
) -> _NormalEquations:
    lag_lo, lag_hi = int(lags[0]), int(lags[-1])
    weight, first, last = _scored_window(
        weight, templates.shape[1], lag_lo, lag_hi, template_offset, outside
    )
    w = weight[:, first : last + 1]
    f = torch.where(w > 0, flux[:, first : last + 1], torch.zeros((), dtype=flux.dtype))
    basis = observed_basis[..., first : last + 1]
    n_x = last - first + 1
    # Template sample read by the first scored pixel at the largest lag. The
    # scored window keeps every read inside [start, start + n_y).
    start = first - lag_hi - template_offset
    n_y = n_x + (lag_hi - lag_lo)
    t_crop = templates[:, start : start + n_y]
    # Valid-mode correlation: index p + t never exceeds n_y − 1 < n, so a
    # length-n circular correlation has no wraparound.
    n = _next_fast_len(n_y)
    t_index = lag_hi - lags

    batch = flux.shape[0]
    n_k, n_m = templates.shape[0], observed_basis.shape[1]
    n_p = n_k * n_m
    device = flux.device

    m_rows, m_cols, m_lookup = _upper_pairs(n_m, device)
    k_rows, k_cols, k_lookup = _upper_pairs(n_k, device)
    n_kp = k_rows.numel()

    wg = w.unsqueeze(1) * basis  # [B, M, Nx]
    x_b = wg * f.unsqueeze(1)
    x_a = wg[:, m_rows] * basis[:, m_cols]  # [B, Mp, Nx]
    if x_a.shape[0] != batch:
        x_a = x_a.expand(batch, -1, -1)
    y_a = t_crop[k_rows] * t_crop[k_cols]  # [Kp, Ny]

    t_hat = torch.fft.rfft(t_crop, n=n, dim=-1)
    xb_hat = torch.fft.rfft(x_b, n=n, dim=-1)
    xa_hat = torch.fft.rfft(x_a, n=n, dim=-1)
    ya_hat = torch.fft.rfft(y_a, n=n, dim=-1)

    # Coefficient index p = k * M + m.
    b = _correlate_all(xb_hat, t_hat, n, t_index)  # [B, L, M, K]
    b = b.transpose(2, 3).reshape(batch, t_index.numel(), n_p)
    table = _correlate_all(xa_hat, ya_hat, n, t_index)  # [B, L, Mp, Kp]
    table = table.reshape(batch, t_index.numel(), -1)

    p_k = torch.arange(n_p, device=device) // n_m
    p_m = torch.arange(n_p, device=device) % n_m
    pair_m = m_lookup[p_m[:, None], p_m[None, :]]  # [P, P]
    pair_k = k_lookup[p_k[:, None], p_k[None, :]]
    index = pair_m * n_kp + pair_k

    # Round-off bound for each correlation entry. The normwise FFT bound
    # ||fl(F v) − F v||₂ ≤ c·log2(n)·eps·||F v||₂ carried through the product
    # and the inverse transform gives
    # |δc_t| ≤ ||δc||₂ ≲ c·log2(n)·eps·(||x||₂||y||₁ + ||x||₁||y||₂).
    # Worst-case rounding needs c ≈ 7; measured errors sit two to three orders
    # below c = 1, which is used. tests/test_redshift_scan.py checks the margin.
    log2n = math.log2(max(n, 2))
    x_l1, x_l2 = x_a.abs().sum(-1), x_a.square().sum(-1).sqrt()  # [B, Mp]
    y_l1, y_l2 = y_a.abs().sum(-1), y_a.square().sum(-1).sqrt()  # [Kp]
    bound = (
        log2n
        * _EPS64
        * (x_l2[:, :, None] * y_l1[None, None, :] + x_l1[:, :, None] * y_l2)
    )  # [B, Mp, Kp]
    error = bound.reshape(batch, -1)[:, index]  # [B, P, P]

    return _NormalEquations(
        b=b,
        table=table,
        index=index,
        error=error,
        sum_wff=(w * f.square()).sum(-1),
        n_pixels=(w > 0).sum(-1),
    )


# ----------------------------------------------------------------------- solve


class _Factored(NamedTuple):
    """Equilibrated normal equations of some lags and a Cholesky factor."""

    A_eq: Tensor  # [B, Lb, P, P], Ã = S A S (shifted by −τI for "certify")
    factor: Tensor  # [B, Lb, P, P] lower Cholesky factor of A_eq
    scale: Tensor  # [B, Lb, P], S = diag(A)^(-1/2) on informative entries
    b_eq: Tensor  # [B, Lb, P]
    singular: Tensor  # [B, Lb] not certifiably positive definite


_FactorMode = Literal["certify", "plain", "both"]


def _factor(
    equations: _NormalEquations,
    A: Tensor,
    b: Tensor,
    ridge: float,
    mode: _FactorMode,
) -> _Factored:
    """Equilibrate, certify and/or factor ``A`` (``[B, Lb, P, P]``, overwritten).

    ``"certify"`` factors only the certification matrix ``Ã − τI`` (whose
    factor approximates that of ``Ã`` to ``τ ~ log2(n)·eps``, enough to choose
    a reference), ``"plain"`` only ``Ã``, ``"both"`` both.
    """
    if ridge > 0.0:
        A.diagonal(dim1=-2, dim2=-1).add_(ridge)
    # Equilibrate: Ã = S A S with S = diag(A)^(-1/2). A diagonal entry within
    # its FFT error bound carries no information about that coefficient.
    error = equations.error
    diag = A.diagonal(dim1=-2, dim2=-1)
    informative = diag > error.diagonal(dim1=-2, dim2=-1).unsqueeze(1)
    scale = torch.where(informative, diag, torch.ones((), dtype=diag.dtype)).rsqrt()
    A_eq = A.mul_(scale.unsqueeze(-1)).mul_(scale.unsqueeze(-2))
    singular = ~informative.all(dim=-1)
    factor = None
    if mode != "plain":
        # Certify positive definiteness despite the FFT error Δ: if
        # Ã − ||Δ̃||_F·I factors, λ_min(Ã) > ||Δ̃||₂, so the exact matrix is
        # positive definite too. ||Δ̃||_F² = Σ_ij Δ_ij² s_i² s_j², without
        # forming Δ̃ per lag.
        s2 = scale.square()
        tolerance = torch.einsum("bij,bli,blj->bl", error.square(), s2, s2).sqrt()
        shifted = A_eq.clone() if mode == "both" else A_eq
        shifted.diagonal(dim1=-2, dim2=-1).sub_(tolerance.unsqueeze(-1))
        factor, info = torch.linalg.cholesky_ex(shifted)
        del shifted
        singular = singular | (info != 0)
    if mode != "certify":
        factor, info_plain = torch.linalg.cholesky_ex(A_eq)
        singular = singular | (info_plain != 0)
    assert factor is not None
    return _Factored(A_eq, factor, scale, b * scale, singular)


def _forward(factor: Tensor, rhs: Tensor) -> Tensor:
    """``L⁻¹ rhs`` for ``rhs`` ``[..., P]`` (forward substitution only)."""
    return torch.linalg.solve_triangular(
        factor, rhs.unsqueeze(-1), upper=False
    ).squeeze(-1)


def _backward(factor: Tensor, rhs: Tensor) -> Tensor:
    """``L⁻ᵀ rhs`` for ``rhs`` ``[..., P]``."""
    return torch.linalg.solve_triangular(
        factor.mT, rhs.unsqueeze(-1), upper=True
    ).squeeze(-1)


def _lag_blocks(batch: int, n_lag: int, n_p: int) -> list[tuple[int, int]]:
    per_lag = max(1, batch * n_p * n_p * 8)
    size = max(1, _SOLVE_BLOCK_BYTES // per_lag)
    return [(s, min(s + size, n_lag)) for s in range(0, n_lag, size)]


def _raise_singular(singular: Tensor, lags: Tensor) -> None:
    if bool(singular.any()):
        obj, lag_pos = (int(v) for v in torch.nonzero(singular)[0])
        raise NotPositiveDefiniteError(
            f"the normal matrix A is not certifiably positive definite at "
            f"{int(singular.sum())} (object, lag) pairs (first: object {obj}, "
            f"lag {int(lags[lag_pos])}): the shifted templates times the "
            "observed basis are degenerate on the scored pixels; remove the "
            "degeneracy or pass ridge > 0",
            singular,
            lags,
        )


def _solve(
    equations: _NormalEquations,
    lags: Tensor,
    reference: ReferencePolicy | Tensor,
    ridge: float,
    shape_km: tuple[int, int],
    return_coefficients: bool = True,
    return_variances: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
    """Reference-centred profile ``χ²``, coefficients and the diagonal of
    ``A⁻¹`` (``[B, L, P]``: ``Σ_i (L⁻¹)_ij²``, times ``S²``).

    ``A`` is assembled, certified and factored in blocks of lags
    (``_SOLVE_BLOCK_BYTES``), so peak memory does not grow with ``L``. ``χ²``
    needs forward substitution only: ``bᵀA⁻¹b = ‖L⁻¹b‖²``. The
    ``"best-constant"`` reference takes a first pass over all blocks with the
    certification factor (any reference is exact; it only has to be close to
    the best fit) and back-substitutes at its best lag only.
    """
    b, sum_wff = equations.b, equations.sum_wff
    batch, n_lag, n_p = b.shape
    device = b.device
    blocks = _lag_blocks(batch, n_lag, n_p)
    rows = torch.arange(batch, device=device)
    singular = torch.zeros(batch, n_lag, dtype=torch.bool, device=device)

    ref: Tensor | None = None  # [B, P] in original units
    ref_out: Tensor | None = None
    if isinstance(reference, Tensor):
        n_k, n_m = shape_km
        if reference.dtype != torch.float64:
            raise TypeError(f"reference must be float64, got {reference.dtype}")
        if (
            reference.shape[-2:] != (n_k, n_m)
            or reference.ndim not in (2, 3)
            or (reference.ndim == 3 and reference.shape[0] not in (1, batch))
        ):
            raise ValueError(
                f"reference must be [K, M] or [B or 1, K, M] with K, M = {n_k}, "
                f"{n_m}; got {tuple(reference.shape)}"
            )
        if not bool(torch.isfinite(reference).all()):
            raise ValueError("reference must be finite")
        ref = reference.to(device).reshape(-1, n_p).expand(batch, n_p)
        ref_out = ref.reshape(batch, n_k, n_m)
    elif reference == "best-constant":
        first_pass = torch.empty(batch, n_lag, dtype=torch.float64, device=device)
        for start, stop in blocks:
            part = _factor(
                equations,
                equations.block(start, stop),
                b[:, start:stop],
                ridge,
                "certify",
            )
            singular[:, start:stop] = part.singular
            if bool(part.singular.any()):
                continue
            projected = _forward(part.factor, part.b_eq)
            first_pass[:, start:stop] = sum_wff.unsqueeze(-1) - projected.square().sum(
                -1
            )
        _raise_singular(singular, lags)
        best = first_pass.argmin(dim=-1)  # [B]
        A_best = equations.assemble(equations.table[rows, best].unsqueeze(1))
        part = _factor(equations, A_best, b[rows, best].unsqueeze(1), ridge, "plain")
        a_eq = _backward(part.factor, _forward(part.factor, part.b_eq))
        ref = (part.scale * a_eq)[:, 0]  # [B, P], original units
        ref_out = ref.reshape(batch, *shape_km)
    elif reference != "per-lag":
        raise ValueError(
            "reference must be 'best-constant', 'per-lag' or a float64 tensor, "
            f"got {reference!r}"
        )
    certify = reference == "per-lag" or isinstance(reference, Tensor)

    chi2 = torch.empty(batch, n_lag, dtype=torch.float64, device=device)
    coefficients = (
        torch.empty(batch, n_lag, n_p, dtype=torch.float64, device=device)
        if return_coefficients
        else None
    )
    variances = (
        torch.empty(batch, n_lag, n_p, dtype=torch.float64, device=device)
        if return_variances
        else None
    )
    for start, stop in blocks:
        part = _factor(
            equations,
            equations.block(start, stop),
            b[:, start:stop],
            ridge,
            "both" if certify else "plain",
        )
        singular[:, start:stop] |= part.singular
        if bool(part.singular.any()):
            continue
        if ref is None:  # per-lag: centre each lag on its own first-pass solution
            ref_eq = _backward(part.factor, _forward(part.factor, part.b_eq))
        else:
            ref_eq = ref.unsqueeze(1) / part.scale
        residual = part.b_eq - (part.A_eq @ ref_eq.unsqueeze(-1)).squeeze(-1)
        # χ²(a_ref) = Σwf² − 2 a·b + aᵀ A a = Σwf² − a·b − a·r.
        chi2_ref = sum_wff.unsqueeze(-1) - (ref_eq * (part.b_eq + residual)).sum(-1)
        projected = _forward(part.factor, residual)
        chi2[:, start:stop] = chi2_ref - projected.square().sum(-1)
        if coefficients is not None:
            step = _backward(part.factor, projected)
            coefficients[:, start:stop] = part.scale * (ref_eq + step)
        if variances is not None:
            eye = torch.eye(n_p, dtype=torch.float64, device=device)
            inverse = torch.linalg.solve_triangular(
                part.factor, eye.expand_as(part.factor), upper=False
            )
            variances[:, start:stop] = part.scale.square() * inverse.square().sum(-2)
    _raise_singular(singular, lags)
    return chi2, coefficients, ref_out, variances


# ----------------------------------------------------------------------- public


def profile_scan(
    flux: Tensor,
    weight: Tensor,
    templates: Tensor,
    observed_basis: Tensor,
    lags: Tensor | tuple[int, int],
    *,
    du: float,
    template_offset: int = 0,
    reference: ReferencePolicy | Tensor = "best-constant",
    ridge: float = 0.0,
    outside: OutsidePolicy = "raise",
    return_coefficients: bool = False,
    return_variances: bool = False,
) -> ScanResult:
    """Profile ``χ²`` of a linear template model at every integer lag, by FFT.

    The model at lag ``l`` is ``m_i = Σ_{k,m} a_km G_m(i) T_k(i − l −
    template_offset)`` and ``χ²(l) = min_a Σ_i w_i (f_i − m_i)² (+ ridge·|a|²)``.
    ``b`` and ``A`` (see the module docstring) come from zero-padded real-FFT
    correlations for all lags at once, in float64, and ``χ²`` is evaluated
    about a reference, ``χ²_ref − rᵀ A⁻¹ r``, with batched Cholesky.

    Args:
        flux: ``[B, N]`` float64 data on a uniform ``u`` grid of step ``du``.
            Values at ``weight == 0`` are ignored and may be non-finite.
        weight: ``[B, N]`` float64 inverse variances, finite and ``≥ 0``.
        templates: ``[K, N_t]`` float64 rest-frame templates on the same step.
        observed_basis: ``[B or 1, M, N]`` float64 observed-frame functions
            ``G_m`` (finite everywhere).
        lags: strictly increasing int tensor ``[L]`` of shifts in grid steps,
            or an inclusive ``(lo, hi)`` range.
        du: grid step in ``u``; ``zeta = lags · du``.
        template_offset: template sample ``j`` sits at data index
            ``template_offset + j`` at lag 0.
        reference: ``"best-constant"`` centres every lag on one coefficient
            vector per object, the first-pass solution at its lowest-``χ²``
            lag; ``"per-lag"`` centres each lag on its own first-pass solution
            (one step of iterative refinement, the most accurate away from the
            global minimum); a ``[K, M]`` or ``[B, K, M]`` float64 tensor is
            used as given. ``χ²`` is the same quantity in all cases.
        ridge: Tikhonov term ``ridge · |a|²`` in ``χ²`` units, added to ``A``.
            ``0`` refuses numerically singular ``A``.
        outside: pixels must have a template sample at every scanned lag, so
            every lag scores the same pixels. ``"raise"`` refuses positive
            weight elsewhere; ``"drop"`` zeroes it.
        return_coefficients: also return the ``[B, L, K, M]`` coefficients.
        return_variances: also return the ``[B, L, K, M]`` diagonal of
            ``A⁻¹``. With it, a sign constraint on one coefficient is exact:
            where its estimate ``â`` violates it, the constrained ``χ²`` is
            ``χ² + â²/(A⁻¹)``.

    Returns:
        A :class:`ScanResult`.

    Raises:
        ValueError: invalid inputs, uncovered pixels under ``"raise"``, or an
            object with no scored pixel.
        NotPositiveDefiniteError: (a ``ValueError``) an ``A`` that is not
            certifiably positive definite, with the failing (object, lag)
            pairs in ``mask``: the equilibrated ``A`` minus the Frobenius norm
            of its FFT round-off bound, ``log2(n)·eps·(‖x‖₂‖y‖₁ + ‖x‖₁‖y‖₂)``
            per correlation, must still factor. Pass ``ridge`` for bases that
            are degenerate to within that accuracy.

    Cost: with ``P = K·M`` and ``n ≥ N_scored + L_span`` the FFT length,
    ``Mp·Kp + K·M`` inverse real FFTs per object (``Mp = M(M+1)/2``,
    ``Kp = K(K+1)/2``: ``A_(km),(k'm')`` and ``A_(km'),(k'm)`` are one
    correlation), ``~ Mp·Kp · n log n``, plus ``L · P³ / 3`` for each of two
    Cholesky factorizations per lag (the certification and the plain one) and
    forward substitutions only, except with ``return_coefficients`` (a back
    substitution) and ``return_variances`` (``L⁻¹``, ``P³/6`` per lag). Memory is ``B · L · Mp·Kp`` float64 for the
    correlations; ``A`` is assembled, certified and factored in lag blocks of
    bounded size, and the FFT products are blocked. For an unconstrained
    redshift range the template must span the data at every lag, so
    ``n ≈ N + L``; a stellar scan over a few hundred lags costs about one
    data-length FFT per pair.
    """
    _validate_inputs(flux, weight, templates, observed_basis)
    _validate_scalars(du, template_offset, ridge, outside)
    if not isinstance(reference, Tensor) and reference not in (
        "best-constant",
        "per-lag",
    ):
        raise ValueError(
            "reference must be 'best-constant', 'per-lag' or a float64 tensor, "
            f"got {reference!r}"
        )
    lag_tensor = _as_lags(lags, flux.device)
    equations = _normal_equations(
        flux, weight, templates, observed_basis, lag_tensor, template_offset, outside
    )
    shape_km = (templates.shape[0], observed_basis.shape[1])
    chi2, coefficients, ref, variances = _solve(
        equations,
        lag_tensor,
        reference,
        ridge,
        shape_km,
        return_coefficients,
        return_variances,
    )
    batch, n_lag = chi2.shape
    return ScanResult(
        chi2=chi2,
        lags=lag_tensor,
        zeta=lag_tensor.to(torch.float64) * float(du),
        minima=local_minima(chi2),
        n_pixels=equations.n_pixels,
        reference=ref,
        coefficients=(
            None
            if coefficients is None
            else coefficients.reshape(batch, n_lag, *shape_km)
        ),
        variances=(
            None if variances is None else variances.reshape(batch, n_lag, *shape_km)
        ),
    )


def direct_chi2(
    flux: Tensor,
    weight: Tensor,
    templates: Tensor,
    observed_basis: Tensor,
    lags: Tensor | tuple[int, int],
    *,
    template_offset: int = 0,
    ridge: float = 0.0,
    outside: OutsidePolicy = "raise",
) -> Tensor:
    """Brute-force float64 ``χ²`` at each lag: the oracle for :func:`profile_scan`.

    Builds the design matrix ``X_i,(km) = G_m(i) T_k(i − l − template_offset)``
    at each lag, solves ``√w X a ≈ √w f`` (with rows ``√ridge · I``) by SVD
    least squares on the CPU, and sums the squared residual directly. Pixels
    follow ``outside`` exactly as in :func:`profile_scan`. A rank-deficient
    design still has a unique ``χ²``, which this returns. Cost is
    ``O(L · B · N · P²)``; use it for checks, not scans.

    Returns:
        ``[B, L]`` float64 on the input device.
    """
    _validate_inputs(flux, weight, templates, observed_basis)
    _validate_scalars(1.0, template_offset, ridge, outside)
    lag_tensor = _as_lags(lags, flux.device)
    weight, _, _ = _scored_window(
        weight,
        templates.shape[1],
        int(lag_tensor[0]),
        int(lag_tensor[-1]),
        template_offset,
        outside,
    )
    cpu = torch.device("cpu")
    w = weight.to(cpu)
    f = torch.where(w > 0, flux.to(cpu), torch.zeros((), dtype=torch.float64))
    basis = observed_basis.to(cpu).expand(f.shape[0], -1, -1)
    temps = templates.to(cpu)
    batch, n_pix = f.shape
    n_k, n_t = temps.shape
    n_m = basis.shape[1]
    sqrt_w = w.sqrt()
    pixel = torch.arange(n_pix)
    out = torch.empty(batch, lag_tensor.numel(), dtype=torch.float64)
    for col, lag in enumerate(lag_tensor.tolist()):
        j = pixel - lag - template_offset
        inside = (j >= 0) & (j < n_t)
        shifted = torch.zeros(n_k, n_pix, dtype=torch.float64)
        shifted[:, inside] = temps[:, j[inside]]
        design = shifted[None, :, None, :] * basis[:, None, :, :]  # [B, K, M, N]
        design = design.reshape(batch, n_k * n_m, n_pix).transpose(1, 2)
        lhs = sqrt_w.unsqueeze(-1) * design
        rhs = sqrt_w * f
        if ridge > 0.0:
            eye = math.sqrt(ridge) * torch.eye(n_k * n_m, dtype=torch.float64)
            lhs = torch.cat([lhs, eye.expand(batch, -1, -1)], dim=1)
            rhs = torch.cat(
                [rhs, torch.zeros(batch, n_k * n_m, dtype=torch.float64)], 1
            )
        coef = torch.linalg.lstsq(lhs, rhs.unsqueeze(-1), driver="gelsd").solution
        out[:, col] = (rhs - (lhs @ coef).squeeze(-1)).square().sum(-1)
    return out.to(flux.device)


def local_minima(chi2: Tensor) -> Tensor:
    """Interior local minima of ``[..., L]`` along the last axis, as a bool mask.

    Index ``i`` is a minimum when ``χ²`` strictly decreases into it and the
    next change after it is an increase; an exact plateau is reported at its
    first sample. The end points are never minima: they are not bracketed.
    """
    if not isinstance(chi2, Tensor) or not chi2.is_floating_point() or chi2.ndim < 1:
        raise TypeError("chi2 must be a floating tensor with a lag axis")
    if bool(torch.isnan(chi2).any()):
        raise ValueError("chi2 must not contain NaN")
    n_lag = chi2.shape[-1]
    mask = torch.zeros(chi2.shape, dtype=torch.bool, device=chi2.device)
    if n_lag < 3:
        return mask
    step = torch.sign(chi2[..., 1:] - chi2[..., :-1])  # [..., L-1]
    # Sign of the first nonzero step at or after each position (0 if none).
    position = torch.arange(n_lag - 1, device=chi2.device).expand_as(step)
    sentinel = torch.full_like(position, n_lag - 1)
    nonzero_at = torch.where(step != 0, position, sentinel)
    next_nonzero = nonzero_at.flip(-1).cummin(dim=-1).values.flip(-1)
    padded = torch.cat([step, torch.zeros_like(step[..., :1])], dim=-1)
    next_sign = padded.gather(-1, next_nonzero)
    mask[..., 1:-1] = (step[..., :-1] < 0) & (next_sign[..., 1:] > 0)
    return mask


def parabolic_minimum(chi2: Tensor, lags: Tensor, index: Tensor) -> ParabolicMinimum:
    """Sub-lag minimum from the parabola through ``index − 1, index, index + 1``.

    Args:
        chi2: ``[B, L]`` scan values.
        lags: ``[L]`` strictly increasing lags (any spacing).
        index: ``[B]`` or ``[B, Q]`` int64 lag positions; each must be interior
            with ``χ²`` no larger than both neighbours and below at least one.

    Returns:
        :class:`ParabolicMinimum` shaped like ``index``. The vertex of a
        bracketed minimum lies between the neighbouring lags.
    """
    if chi2.ndim != 2 or lags.ndim != 1 or lags.numel() != chi2.shape[-1]:
        raise ValueError("chi2 must be [B, L] and lags [L]")
    if (
        index.dtype != torch.int64
        or index.ndim not in (1, 2)
        or index.shape[0] != chi2.shape[0]
    ):
        raise ValueError("index must be int64 [B] or [B, Q]")
    squeeze = index.ndim == 1
    idx = index.unsqueeze(-1) if squeeze else index
    n_lag = chi2.shape[-1]
    if bool(((idx < 1) | (idx > n_lag - 2)).any()):
        raise ValueError("index must be interior (1 <= index <= L - 2)")
    x = lags.to(torch.float64).expand(chi2.shape[0], -1)
    y = chi2.to(torch.float64)
    x0, x1, x2 = (x.gather(-1, idx + d) for d in (-1, 0, 1))
    y0, y1, y2 = (y.gather(-1, idx + d) for d in (-1, 0, 1))
    if bool(((y1 > y0) | (y1 > y2) | ((y1 == y0) & (y1 == y2))).any()):
        raise ValueError("index must point at a bracketed minimum of chi2")
    left = (y1 - y0) / (x1 - x0)
    right = (y2 - y1) / (x2 - x1)
    curvature = 2.0 * (right - left) / (x2 - x0)
    slope = (left * (x2 - x1) + right * (x1 - x0)) / (x2 - x0)
    shift = -slope / curvature
    result = ParabolicMinimum(
        lag=x1 + shift,
        chi2=y1 - 0.5 * slope * slope / curvature,
        curvature=curvature,
    )
    if squeeze:
        return ParabolicMinimum(*(v.squeeze(-1) for v in result))
    return result


__all__ = [
    "NotPositiveDefiniteError",
    "ParabolicMinimum",
    "ScanResult",
    "direct_chi2",
    "local_minima",
    "parabolic_minimum",
    "profile_scan",
]
