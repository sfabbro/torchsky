"""Matrix-free precision actions with declared linear Gaussian nuisances.

Profiling an unknown coefficient removes information; propagating externally
calibrated random-effect uncertainty is a different statistical contract. Both
use small nuisance-space factors and a caller-supplied base precision action.
No pixel covariance or implicit information-restoring regularizer is formed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import torch
from torch import Tensor


PrecisionAction = Callable[[Tensor], Tensor]


def _column_norms(columns: Tensor) -> Tensor:
    """Euclidean norm of each column of a matrix, and one for an empty column.

    Dividing by it makes a rank decision independent of the units of the columns.
    The largest entry is taken out first, so that small or large units do not
    underflow or overflow in float32.
    """
    if columns.shape[0] == 0:
        return columns.new_ones(columns.shape[1])
    peak = columns.detach().abs().amax(dim=0)
    peak = torch.where(peak > 0, peak, torch.ones_like(peak))
    norm = torch.linalg.vector_norm(columns.detach() / peak, dim=0)
    return peak * torch.where(norm > 0, norm, torch.ones_like(norm))


def _scrambled(columns: Tensor) -> Tensor:
    """The columns of a matrix with one fixed pseudo-random sign per row.

    Under independent noise ``z = _scrambled(b)`` has the information of ``b``,
    ``z.T W z = b.T W b``. A precision that has already profiled ``b`` returns
    round-off for ``b`` but not for ``z``, whose signs it cannot follow. The ratio
    of the two tells a mode without information from one in small units.
    """
    generator = torch.Generator(device=columns.device).manual_seed(0)
    signs = torch.randint(
        0, 2, (columns.shape[0], 1), generator=generator, device=columns.device
    )
    return torch.where(signs == 1, columns, -columns)


def _contract(left: Tensor, right: Tensor, *, chunk: int = 65536) -> Tensor:
    """``left.T @ right`` for tall matrices, without loss of precision with length.

    Blocks are multiplied in the precision of the data and added up in float64
    where the device has it.
    """
    if left.shape[0] <= chunk or left.dtype not in (torch.float32, torch.complex64):
        return left.T @ right
    if left.device.type == "mps":
        return left.T @ right
    wide = torch.complex128 if left.is_complex() else torch.float64
    total = torch.zeros(left.shape[1], right.shape[1], dtype=wide, device=left.device)
    for a, b in zip(left.split(chunk), right.split(chunk), strict=True):
        total = total + (a.T @ b).to(dtype=wide)
    return total.to(dtype=left.dtype)


def _least_squares(q: Tensor, r: Tensor, design: Tensor, target: Tensor) -> Tensor:
    """Least-squares solution from ``design = q @ r``, refined on its residual.

    One pass leaves an error in proportion to the target. Under a bright sky that
    can exceed the noise in float32; a pass on the residual removes it.
    """
    solution = torch.linalg.solve_triangular(r, q.mT @ target, upper=True)
    residual = target - design @ solution
    return solution + torch.linalg.solve_triangular(r, q.mT @ residual, upper=True)


def _remove_modes(
    weighted: Tensor,
    modes: Tensor,
    weighted_modes: Tensor,
    solve: Callable[[Tensor], Tensor],
    *,
    prior: bool,
) -> tuple[Tensor, Tensor]:
    """``weighted - weighted_modes @ c`` and ``c`` for the fitted coefficients.

    ``c`` solves ``(modes.T weighted_modes + E) c = modes.T weighted`` with ``E``
    the identity if ``prior`` and zero otherwise; ``solve`` applies the inverse of
    that matrix. A bright sky cancels to a small remainder, and round-off in ``c``
    then acts on every pixel in the same direction. Solving again for what is left
    of the modes removes it: once in float64, twice in float32.
    """
    coefficients = solve(modes.T @ weighted)
    remaining = weighted - weighted_modes @ coefficients
    for _ in range(1 if weighted.dtype == torch.float64 else 2):
        gradient = modes.T @ remaining
        if prior:
            gradient = gradient - coefficients
        step = solve(gradient)
        coefficients = coefficients + step
        remaining = remaining - weighted_modes @ step
    return remaining, coefficients


@dataclass(frozen=True)
class LocalGaussianQueryUncertainty:
    """Local standard errors, estimability and rank for linearized queries.

    `standard_error` is infinite for a query with a component outside the
    retained row space. `null_gradient_norm` measures that component and
    `singular_values` are those of the whitened measurement Jacobian before
    the rank cutoff. Both refer to parameters rescaled to give every Jacobian
    column unit norm, or to the supplied parameters if `rcond` was given.
    """

    standard_error: Tensor
    estimable: Tensor
    null_gradient_norm: Tensor
    singular_values: Tensor
    rank: int


@torch.no_grad()
def local_gaussian_query_uncertainty(
    whitened_jacobian: Tensor, query_gradients: Tensor, *, rcond: float | None = None
) -> LocalGaussianQueryUncertainty:
    """Profile all free local directions for each scalar science measurement.

    Pass the whitened derivative of the native mean with respect to *all*
    fitted parameters, shaped [measurements, parameters], and the gradients of
    the requested fluxes, separations or other scalar quantities, [queries,
    parameters]. For independent fixed Gaussian noise divide each Jacobian
    row by its measurement standard deviation. Independent calibration data
    add their own whitened rows. Including columns for the fitted sky, PSF
    and registration propagates their local degeneracies into each query.

    For an estimable gradient g, the variance is ||diag(1/s) V.T g||²
    in the retained right-singular subspace of the Jacobian. By default the
    columns are first divided by their norms and the relative rank cutoff is
    eps * max(matrix dimensions), so the units of the parameters do not matter.
    An explicit `rcond` applies to the singular values of the Jacobian as
    supplied. A separate floating-point projection tolerance tests membership
    in the retained space. Missing constraints yield infinite standard error
    for affected queries, including in underdetermined systems.

    This dense diagnostic is meant for bounded blends or calibration patches
    and returns detached tensors. It assumes a fixed source list, an interior
    solution and a valid local linearization. Selection, model error and
    nonlinear boundaries require independent coverage tests. MPS uses a CPU
    factorization and returns diagnostics on the input device.
    """
    if whitened_jacobian.ndim != 2 or whitened_jacobian.shape[1] == 0:
        raise ValueError(
            "whitened_jacobian must have shape [measurements, parameters] with positive parameter count"
        )
    if whitened_jacobian.dtype not in (torch.float32, torch.float64):
        raise ValueError("whitened_jacobian must have float32 or float64 dtype")
    if (
        query_gradients.ndim != 2
        or query_gradients.shape[1] != whitened_jacobian.shape[1]
        or query_gradients.dtype != whitened_jacobian.dtype
        or query_gradients.device != whitened_jacobian.device
    ):
        raise ValueError(
            "query_gradients must have shape [queries, parameters] on the Jacobian dtype and device"
        )
    if not bool(torch.isfinite(whitened_jacobian).all()) or not bool(
        torch.isfinite(query_gradients).all()
    ):
        raise ValueError("Jacobian and query gradients must be finite")
    eps = torch.finfo(whitened_jacobian.dtype).eps
    if rcond is None:
        rcond = eps * max(whitened_jacobian.shape)
        norms = _column_norms(whitened_jacobian)
        whitened_jacobian = whitened_jacobian / norms
        query_gradients = query_gradients / norms
    if not math.isfinite(rcond) or not 0 <= rcond < 1:
        raise ValueError("rcond must be finite in [0,1)")
    device = whitened_jacobian.device
    jac = whitened_jacobian.cpu() if device.type == "mps" else whitened_jacobian
    _, singular, vh = torch.linalg.svd(jac, full_matrices=False)
    rank = int((singular > rcond * singular[:1]).sum().item())
    basis = vh[:rank].to(device)
    singular = singular.to(device)
    coordinates = query_gradients @ basis.mT
    null_norm = torch.linalg.vector_norm(query_gradients - coordinates @ basis, dim=-1)
    if rank == jac.shape[1]:
        null_norm = torch.zeros_like(null_norm)
    tolerance = (
        10 * eps * jac.shape[1] * torch.linalg.vector_norm(query_gradients, dim=-1)
    )
    estimable = null_norm <= tolerance
    error = torch.linalg.vector_norm(coordinates / singular[:rank], dim=-1)
    return LocalGaussianQueryUncertainty(
        torch.where(estimable, error, torch.inf), estimable, null_norm, singular, rank
    )


class _NuisancePrecision:
    def __init__(
        self,
        basis: Tensor,
        *,
        apply_precision: PrecisionAction,
        valid: Tensor | None,
    ) -> None:
        if not isinstance(basis, Tensor) or basis.ndim < 2:
            raise ValueError("basis must have shape (*data_shape, n_modes)")
        if basis.dtype not in (torch.float32, torch.float64):
            raise TypeError("basis must have real float32 or float64 dtype")
        if basis.device.type not in ("cpu", "cuda", "mps"):
            raise ValueError("precision supports CPU, CUDA and MPS tensors")
        if basis.device.type == "mps" and basis.dtype != torch.float32:
            raise TypeError("MPS precision requires float32 tensors")
        if not callable(apply_precision):
            raise TypeError("apply_precision must be callable")
        self.data_shape = tuple(basis.shape[:-1])
        self.dtype = basis.dtype
        self.device = basis.device
        # MPS lacks the Hermitian eigensolver. Only nuisance-space matrices
        # cross devices; science arrays and Cholesky/apply paths stay native.
        self.spectral_device = (
            torch.device("cpu") if self.device.type == "mps" else self.device
        )
        self._apply_precision = apply_precision
        if valid is None:
            self._valid = torch.ones(
                self.data_shape, dtype=torch.bool, device=self.device
            )
        else:
            if not isinstance(valid, Tensor) or valid.dtype != torch.bool:
                raise TypeError("valid must be a boolean tensor")
            if valid.device != self.device or tuple(valid.shape) != self.data_shape:
                raise ValueError("valid must match basis data shape and device")
            self._valid = valid.clone()
        self._basis = torch.where(self._valid[..., None], basis, 0.0)
        self._finite(self._basis, "basis on valid support")
        self._n_modes = int(basis.shape[-1])
        self._flat_basis = self._basis.reshape(
            math.prod(self.data_shape), self._n_modes
        )

    @staticmethod
    def _finite(tensor: Tensor, name: str) -> None:
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must contain only finite values")

    def _compatible(self, tensor: Tensor, name: str) -> None:
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tensor.dtype != self.dtype or tensor.device != self.device:
            raise ValueError(f"{name} must match basis dtype and device")

    def _data(self, tensor: Tensor, name: str) -> Tensor:
        self._compatible(tensor, name)
        if tuple(tensor.shape) != self.data_shape:
            raise ValueError(f"{name} must match basis data shape")
        masked = torch.where(self._valid, tensor, 0.0)
        self._finite(masked, f"{name} on valid support")
        return masked

    def _base_action(self, tensor: Tensor) -> Tensor:
        result = self._apply_precision(self._data(tensor, "precision input"))
        return self._data(result, "base precision output")

    def _weighted_columns(self, columns: Tensor) -> Tensor:
        count = int(columns.shape[-1])
        if count == 0:
            return columns.clone()
        return torch.stack(
            [
                self._base_action(columns[:, index].reshape(self.data_shape)).reshape(
                    -1
                )
                for index in range(count)
            ],
            dim=-1,
        )

    @staticmethod
    def _symmetric_gram(columns: Tensor, weighted: Tensor) -> Tensor:
        gram = _contract(columns, weighted)
        _NuisancePrecision._finite(gram, "nuisance Gram matrix")
        if gram.numel() == 0:
            return gram
        # Matrix multiplication roundoff scales with the number of summed terms.
        scale = (columns.abs().T @ weighted.abs()).amax()
        tolerance = torch.finfo(gram.dtype).eps * max(int(columns.shape[0]), 1) * scale
        if bool(((gram - gram.T).abs() > tolerance).any()):
            raise ValueError("base precision has an asymmetric nuisance Gram matrix")
        return (gram + gram.T) * 0.5

    def __call__(self, residual: Tensor) -> Tensor:
        return self.apply(residual)

    def apply(self, residual: Tensor) -> Tensor:
        raise NotImplementedError

    def quadratic(self, residual: Tensor) -> Tensor:
        """Return ``residual.T @ W @ residual``, without likelihood normalization."""
        safe = self._data(residual, "residual")
        return torch.sum(safe * self.apply(safe))


class ProfiledNuisancePrecision(_NuisancePrecision):
    r"""Precision after profiling fixed unknown linear coefficients.

    For ``y = A x + B beta + epsilon``, this applies
    ``W0 - W0 B (B.T W0 B)^dagger B.T W0``. ``basis`` is ``B`` with
    shape ``(*data_shape, n_modes)``. The base callback must be a fixed linear,
    symmetric positive-semidefinite precision with matching shape/dtype/device.
    Small nuisance-space checks cannot establish that contract outside its span.

    ``valid`` zeros input and output support. For correlated noise the callback
    must already represent the precision of the observed measurements: masking
    a full-data precision does not marginalize missing observations.

    By default each column of ``B`` is first scaled to unit information, and
    eigenvalues of ``B.T W0 B`` above ``10 * n_modes * finfo(dtype).eps`` are
    retained. The units of a mode and the noise level where it acts then do not
    decide whether it is profiled. The scale is measured on a copy of the column
    with pseudo-random signs, which tells a faint mode from one that ``W0`` has
    already removed. With an explicit ``rank_rtol`` or ``rank_atol`` the basis is
    used as supplied, and eigenvalues above
    ``max(rank_atol, rank_rtol * max_abs_eigenvalue)`` are retained. Discarding a
    physically relevant nuisance mode leaves apparent precision, so choose
    tolerances that resolve the declared nuisance span. This numerical-rank
    policy never regularizes or lifts zero eigenvalues. ``nuisance_rank`` reports
    the retained rank;
    discarded modes are not certified identifiable. An unmeasured
    sky/background gauge stays unmeasured. Negative Gram eigenvalues exceeding
    matrix-product roundoff are rejected, independently of the chosen rank
    tolerance.

    Full-rank blocks use Cholesky solves. Singular blocks use the small Hermitian
    Moore-Penrose inverse. Autograd is supported on a fixed-rank stratum; rank
    changes are not differentiable. Factors are built once, so rebuild after
    changing basis, mask, or callback parameters, and for a fresh autograd graph.
    Storage is O(N k + k^2), construction uses k base actions (2 k with default
    tolerances) and O(N k^2) contractions, and each application uses one base
    action and O(N k + k^2). The coefficients are refined, so that a sky far
    brighter than the noise cancels to round-off of the data.
    CPU/CUDA support float32/float64; MPS requires float32. The declared
    ``spectral_device`` is CPU for MPS and the data device otherwise. Only the
    k-by-k Gram matrix and scalar roundoff bound go to that device for
    eigenvalue/rank validation and singular Hermitian inversion. Its
    pseudoinverse returns to the data device
    through differentiable Torch transfers. Pixel arrays, base actions,
    contractions, Cholesky factors/solves and output stay on the data device.
    This explicit small-matrix policy does not enable global MPS CPU fallback
    or replace PSD/rank checks with a shifted positive-definiteness test.
    """

    treatment = "profiled_unknown"

    def __init__(
        self,
        basis: Tensor,
        *,
        apply_precision: PrecisionAction,
        valid: Tensor | None = None,
        rank_rtol: float | None = None,
        rank_atol: float = 0.0,
    ) -> None:
        super().__init__(basis, apply_precision=apply_precision, valid=valid)
        self.rank_rtol = (
            10 * self._n_modes * torch.finfo(self.dtype).eps
            if rank_rtol is None
            else float(rank_rtol)
        )
        self.rank_atol = float(rank_atol)
        if not math.isfinite(self.rank_rtol) or self.rank_rtol < 0.0:
            raise ValueError("rank_rtol must be finite and non-negative")
        if not math.isfinite(self.rank_atol) or self.rank_atol < 0.0:
            raise ValueError("rank_atol must be finite and non-negative")
        # The profiled precision depends only on the span of the columns.
        unit_information = rank_rtol is None and self.rank_atol == 0.0
        if unit_information and self._n_modes:
            self._flat_basis = self._flat_basis / _column_norms(self._flat_basis)
            with torch.no_grad():
                probe = _scrambled(self._flat_basis)
                information = (probe * self._weighted_columns(probe)).sum(dim=0)
                root = torch.where(information > 0, information, 1.0).sqrt()
            self._flat_basis = self._flat_basis / root
        self._weighted_basis = self._weighted_columns(self._flat_basis)
        gram = self._symmetric_gram(self._flat_basis, self._weighted_basis)
        self._cholesky: Tensor | None = None
        self._pseudoinverse: Tensor | None = None
        self.nuisance_rank = 0
        if self._n_modes:
            spectral_gram = gram.to(device=self.spectral_device)
            eigenvalues = torch.linalg.eigvalsh(spectral_gram)
            size = (self._flat_basis.abs().T @ self._weighted_basis.abs()).amax()
            largest = eigenvalues.detach().abs().amax()
            if unit_information:
                # Modes that the base precision removed leave only round-off,
                # which is small against one and not against itself.
                size, largest = size.clamp_min(1.0), largest.clamp_min(1.0)
            roundoff = (
                torch.finfo(self.dtype).eps
                * max(math.prod(self.data_shape), self._n_modes)
                * size
            ).to(device=self.spectral_device)
            if bool((eigenvalues < -roundoff).any()):
                raise ValueError(
                    "base precision has a negative nuisance Gram eigenvalue"
                )
            threshold = torch.maximum(
                spectral_gram.new_tensor(self.rank_atol),
                self.rank_rtol * largest,
            )
            if bool((eigenvalues < -torch.minimum(threshold, roundoff)).any()):
                raise ValueError(
                    "rank tolerance retains a negative roundoff nuisance mode"
                )
            self.nuisance_rank = int((eigenvalues > threshold).sum().item())
            if self.nuisance_rank == self._n_modes:
                self._cholesky = torch.linalg.cholesky(gram)
            elif self.nuisance_rank:
                self._pseudoinverse = torch.linalg.pinv(
                    spectral_gram,
                    atol=threshold,
                    rtol=torch.zeros_like(threshold),
                    hermitian=True,
                ).to(device=self.device)

    def _solve(self, rhs: Tensor) -> Tensor:
        if self._cholesky is not None:
            return torch.cholesky_solve(rhs[:, None], self._cholesky)[:, 0]
        assert self._pseudoinverse is not None
        return self._pseudoinverse @ rhs

    def _profile(self, residual: Tensor) -> tuple[Tensor, Tensor]:
        weighted = self._base_action(residual).reshape(-1)
        if self.nuisance_rank == 0:
            return weighted, weighted.new_zeros(self._n_modes)
        return _remove_modes(
            weighted, self._flat_basis, self._weighted_basis, self._solve, prior=False
        )

    def apply(self, residual: Tensor) -> Tensor:
        return self._profile(residual)[0].reshape(self.data_shape)

    def quadratic(self, residual: Tensor) -> Tensor:
        """Return ``residual.T @ W @ residual``, without likelihood normalization."""
        safe = self._data(residual, "residual").reshape(-1)
        weighted, coefficients = self._profile(residual)
        # The fitted modes contribute nothing; without them round-off in
        # ``weighted`` is not multiplied by a bright sky.
        return torch.sum((safe - self._flat_basis @ coefficients) * weighted)


class CalibratedNuisancePrecision(_NuisancePrecision):
    r"""Woodbury precision for externally calibrated Gaussian random effects.

    A calibration independent of the read/noise term supplies coefficient mean
    ``mean`` and covariance ``Sigma = L L.T`` via ``covariance_factor=L`` of
    shape ``(n_modes, calibration_rank)``. Rank-deficient or zero covariance is
    supported directly, without inverting Sigma. With ``F=B L``, apply
    ``W0 - W0 F solve(I + F.T W0 F, F.T W0)``. Calibration here declares a
    random-effect uncertainty model, not an arbitrary penalty or sky prior.

    Call ``center(data)`` before passing data to normal-equation assembly;
    ``apply`` and ``quadratic`` always consume an already-centered residual.
    ``logdet_covariance_correction`` is ``logdet(I + F.T W0 F)``; add it to
    the base observed covariance log determinant when constructing a Gaussian
    likelihood. The base normalization remains the caller's responsibility.
    For parameter-dependent covariance the quadratic alone is insufficient.

    The callback, mask, dtype/device, factor lifetime and observed-support
    contracts are the same as for ``ProfiledNuisancePrecision``. In its factor
    construction/application costs, replace k by the number of columns of L;
    forming B L additionally costs O(N k r) for r calibration-factor columns. No
    jitter is added. Shared calibration across exposures requires one joint
    basis/precision action, rather than independent per-exposure elimination.
    """

    treatment = "calibrated_random_effect"

    def __init__(
        self,
        basis: Tensor,
        *,
        apply_precision: PrecisionAction,
        covariance_factor: Tensor,
        mean: Tensor | None = None,
        valid: Tensor | None = None,
    ) -> None:
        super().__init__(basis, apply_precision=apply_precision, valid=valid)
        self._compatible(covariance_factor, "covariance_factor")
        if (
            covariance_factor.ndim != 2
            or int(covariance_factor.shape[0]) != self._n_modes
        ):
            raise ValueError(
                "covariance_factor must have shape (n_modes, calibration_rank)"
            )
        self._finite(covariance_factor, "covariance_factor")
        if mean is None:
            mean = basis.new_zeros(self._n_modes)
        self._compatible(mean, "mean")
        if tuple(mean.shape) != (self._n_modes,):
            raise ValueError("mean must have shape (n_modes,)")
        self._finite(mean, "mean")
        self._mean_image = (self._flat_basis @ mean).reshape(self.data_shape)
        self._factor = self._flat_basis @ covariance_factor
        self._weighted_factor = self._weighted_columns(self._factor)
        gram = self._symmetric_gram(self._factor, self._weighted_factor)
        self._cholesky: Tensor | None = None
        if gram.numel():
            eigenvalues = torch.linalg.eigvalsh(gram.to(device=self.spectral_device))
            roundoff = (
                torch.finfo(self.dtype).eps
                * max(math.prod(self.data_shape), int(gram.shape[0]))
                * (self._factor.abs().T @ self._weighted_factor.abs()).amax()
            ).to(device=self.spectral_device)
            if bool((eigenvalues < -roundoff).any()):
                raise ValueError(
                    "base precision has a negative nuisance Gram eigenvalue"
                )
            system = gram + torch.eye(
                gram.shape[0], dtype=self.dtype, device=self.device
            )
            cholesky = torch.linalg.cholesky(system)
            self._cholesky = cholesky
            self.logdet_covariance_correction = 2.0 * cholesky.diagonal().log().sum()
        else:
            self.logdet_covariance_correction = basis.new_zeros(())

    def center(self, data: Tensor) -> Tensor:
        """Subtract the calibrated additive mean, preserving valid support."""
        return self._data(data, "data") - self._mean_image

    def _solve(self, rhs: Tensor) -> Tensor:
        assert self._cholesky is not None
        return torch.cholesky_solve(rhs[:, None], self._cholesky)[:, 0]

    def _marginalize(self, residual: Tensor) -> tuple[Tensor, Tensor]:
        weighted = self._base_action(residual).reshape(-1)
        if self._cholesky is None:
            return weighted, weighted.new_zeros(self._factor.shape[-1])
        return _remove_modes(
            weighted, self._factor, self._weighted_factor, self._solve, prior=True
        )

    def apply(self, residual: Tensor) -> Tensor:
        return self._marginalize(residual)[0].reshape(self.data_shape)

    def quadratic(self, residual: Tensor) -> Tensor:
        """Return ``residual.T @ W @ residual``, without likelihood normalization."""
        safe = self._data(residual, "residual").reshape(-1)
        weighted, coefficients = self._marginalize(residual)
        # Misfit of the data plus that of the coefficients to their prior.
        misfit = torch.sum((safe - self._factor @ coefficients) * weighted)
        return misfit + coefficients.square().sum()


__all__ = [
    "CalibratedNuisancePrecision",
    "LocalGaussianQueryUncertainty",
    "ProfiledNuisancePrecision",
    "local_gaussian_query_uncertainty",
]
