"""Batched stellar photometry with independent or shared background estimates."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from .nuisance import _least_squares


@dataclass(frozen=True)
class StellarFluxFit:
    """Flux and background corrections for a batch of stellar cutouts.

    Attributes:
        flux: Signed amplitude of the supplied pixel profile for each star.
        sky_correction: Shape `(B, 3)` with residual level and column and row
            slopes relative to the independent plane estimate.
        flux_variance: Conditional flux variance for the Gaussian model with
            known weights, including the uncertainty in the outer sky fit.
            Robust fits return `None`.
        pixel_weights: Final inverse variances after any robust downweighting,
            with zeros on excluded pixels.
        mode_coefficients: Fitted amplitudes of the optional profile modes,
            in input order, with shape `(B, K)`. Otherwise `None`.
    """

    flux: Tensor
    sky_correction: Tensor
    flux_variance: Tensor | None
    pixel_weights: Tensor
    mode_coefficients: Tensor | None = None


def stellar_shape_modes(profile: Tensor) -> Tensor:
    """Construct local shift and shape perturbations of a sampled stellar PSF.

    Compute centered differences with zero response beyond the stamp. Remove
    the component of each difference that changes the integrated response,
    by subtracting the profile times the fractional change of its integral.
    Evaluate on the complete model before masking observed pixels.

    Args:
        profile: Finite float32 or float64 native profiles of shape
            `(B, H, W)` with positive integral, in pixel coordinates.

    Returns:
        A tensor of shape `(B, 5, H, W)`. The first two modes correspond to
        small positive shifts toward increasing column and row. The remaining
        modes are the xx, yy and xy second differences. Their free linear
        combination captures local changes of width and anisotropy.

    Raises:
        ValueError: For invalid profiles or nonfinite differences.
    """
    if (
        profile.ndim != 3
        or min(profile.shape) < 1
        or profile.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("expected float32 or float64 (B,H,W) profiles")
    mass = profile.sum((-2, -1), keepdim=True)
    if not bool((torch.isfinite(mass) & (mass > 0)).all()):
        raise ValueError("profile needs a positive finite integral")
    pad = torch.nn.functional.pad(profile, (1, 1, 1, 1))
    left, right = pad[:, 1:-1, :-2], pad[:, 1:-1, 2:]
    up, down = pad[:, :-2, 1:-1], pad[:, 2:, 1:-1]
    mixed = pad[:, :-2, :-2] + pad[:, 2:, 2:] - pad[:, :-2, 2:] - pad[:, 2:, :-2]
    modes = torch.stack(
        (
            (left - right) / 2,
            (up - down) / 2,
            left + right - 2 * profile,
            up + down - 2 * profile,
            mixed / 4,
        ),
        dim=1,
    )
    modes = modes - modes.sum((-2, -1), keepdim=True) * (profile / mass)[:, None]
    if not bool(torch.isfinite(modes).all()):
        raise ValueError("nonfinite profile modes")
    return modes


def fit_stellar_fluxes(
    sky_subtracted: Tensor,
    profile: Tensor,
    *,
    inverse_variance: Tensor,
    sky_covariance: Tensor,
    profile_modes: Tensor | None = None,
    huber_delta: float | None = None,
    reweight_steps: int = 8,
) -> StellarFluxFit:
    """Fit one amplitude and a residual tilted sky per native cutout.

    The prior on the residual sky has mean zero. Its covariance comes from
    an independent measurement outside the source footprint. The level is
    at the geometric center of this cutout and slopes are per native pixel.
    A small augmented QR solve accounts for the induced correlation between
    all source pixels without building their dense covariance matrix.

    Args:
        sky_subtracted: Floating-point cutouts of shape `(B, H, W)`, after
            subtracting the independent sky estimate.
        profile: Sampled response in the same shape and units per unit flux.
            No renormalization is applied. Negative interpolation lobes are
            allowed. Every star needs nonzero weighted response.
        inverse_variance: Per-pixel noise precision before including sky
            uncertainty, in the same shape. Zero masks a pixel.
        sky_covariance: Positive definite matrices of shape `(B, 3, 3)` in
            the coefficient order of `fit_local_background_planes`.
        profile_modes: Optional `(B, K, H, W)` templates with free signed
            amplitudes, fitted simultaneously with the profile. Use zero-sum
            templates such as `stellar_shape_modes(profile)` to preserve the
            stamp flux convention. The Gaussian flux variance includes the
            uncertainty from fitting these amplitudes.
        huber_delta: If supplied, downweight large pixel residuals with
            this positive Huber threshold in standard deviations. The
            independent sky constraint stays Gaussian.
        reweight_steps: Fixed number of robust reweightings after the initial
            Gaussian solution. This finite iteration need not fully converge.

    Returns:
        Signed fluxes, sky corrections, conditional Gaussian flux variances
        where applicable, final weights and optional mode coefficients.

    Raises:
        ValueError: For invalid shapes, types, controls, covariance, support
            or numerical rank. All tensors must share a floating-point dtype
            and device. Use float32 or float64.
    """
    if (
        sky_subtracted.ndim != 3
        or min(sky_subtracted.shape) < 1
        or profile.shape != sky_subtracted.shape
        or inverse_variance.shape != sky_subtracted.shape
        or sky_covariance.shape != (sky_subtracted.shape[0], 3, 3)
    ):
        raise ValueError("expected aligned (B,H,W) cutouts and (B,3,3) covariance")
    if sky_subtracted.dtype not in (torch.float32, torch.float64) or any(
        t.device != sky_subtracted.device or t.dtype != sky_subtracted.dtype
        for t in (profile, inverse_variance, sky_covariance)
    ):
        raise ValueError("all inputs must share float32 or float64 dtype and device")
    if huber_delta is not None and (
        not isfinite(huber_delta)
        or huber_delta <= 0
        or type(reweight_steps) is not int
        or reweight_steps < 1
    ):
        raise ValueError(
            "robust fitting requires positive delta and integer step count"
        )

    n, height, width = sky_subtracted.shape
    n_modes = 0
    if profile_modes is not None:
        if (
            profile_modes.ndim != 4
            or profile_modes.shape[0] != n
            or profile_modes.shape[1] < 1
            or profile_modes.shape[2:] != (height, width)
            or profile_modes.dtype != profile.dtype
            or profile_modes.device != profile.device
        ):
            raise ValueError("expected aligned (B,K,H,W) profile modes")
        n_modes = profile_modes.shape[1]
    keep = inverse_variance > 0
    if not bool(
        (torch.isfinite(inverse_variance) & (inverse_variance >= 0)).all()
        & (~keep | (torch.isfinite(sky_subtracted) & torch.isfinite(profile))).all()
        & (keep & (profile != 0)).flatten(1).any(dim=1).all()
        & (keep.sum((-2, -1)) > n_modes).all()
    ):
        raise ValueError("invalid weights, pixels or insufficient response support")
    if not bool(torch.isfinite(sky_covariance).all()) or not torch.allclose(
        sky_covariance,
        sky_covariance.mT,
        atol=0.0,
        rtol=16 * torch.finfo(sky_covariance.dtype).eps,
    ):
        raise ValueError("expected finite symmetric sky covariance")
    factor, info = torch.linalg.cholesky_ex(sky_covariance)
    if bool(info.any()):
        raise ValueError("sky covariance must be positive definite")

    y, x = torch.meshgrid(
        torch.arange(height, dtype=profile.dtype, device=profile.device)
        - (height - 1) / 2,
        torch.arange(width, dtype=profile.dtype, device=profile.device)
        - (width - 1) / 2,
        indexing="ij",
    )
    basis = torch.stack((torch.ones_like(x), x, y), dim=-1).reshape(-1, 3)
    response = torch.where(keep, profile, 0).reshape(n, -1, 1)
    if profile_modes is not None:
        modes = torch.where(keep[:, None], profile_modes, 0).flatten(2).mT
        response = torch.cat((response, modes), dim=-1)
    data = torch.where(keep, sky_subtracted, 0).reshape(n, -1, 1)
    # Write the residual sky as L z. Then z has a unit Gaussian constraint.
    design = torch.cat((response, basis @ factor), dim=-1)
    prior = torch.nn.functional.pad(
        torch.eye(3, dtype=data.dtype, device=data.device), (1 + n_modes, 0)
    ).expand(n, -1, -1)
    zeros = data.new_zeros((n, 3, 1))
    sigma_inv = torch.where(keep, inverse_variance, 1).sqrt().reshape(n, -1, 1)
    original = torch.where(keep.reshape(n, -1, 1), sigma_inv, 0)
    root = original
    steps = 0 if huber_delta is None else reweight_steps
    for step in range(steps + 1):
        matrix = torch.cat((root * design, prior), dim=1)
        target = torch.cat((root * data, zeros), dim=1)
        if not bool(torch.isfinite(matrix).all() & torch.isfinite(target).all()):
            raise ValueError("nonfinite whitened system")
        q, r = torch.linalg.qr(matrix, mode="reduced")
        # Test relative to each column's scale so units of flux are arbitrary.
        norms = torch.linalg.vector_norm(matrix, dim=1)
        threshold = torch.finfo(matrix.dtype).eps * matrix.shape[1]
        if bool((r.diagonal(dim1=-2, dim2=-1).abs() <= threshold * norms).any()):
            raise ValueError("numerically rank-deficient stellar photometry")
        solution = _least_squares(q, r, matrix, target)
        if huber_delta is not None and step < steps:
            residual = (data - design @ solution) * original
            root = (
                original * (huber_delta / residual.abs().clamp_min(huber_delta)).sqrt()
            )

    variance = None
    if huber_delta is None:
        unit = data.new_zeros((n, 4 + n_modes, 1))
        unit[:, 0] = 1
        variance = (
            torch.linalg.solve_triangular(r.mT, unit, upper=False).square().sum((1, 2))
        )
    return StellarFluxFit(
        flux=solution[:, 0, 0],
        sky_correction=(factor @ solution[:, -3:]).squeeze(-1),
        flux_variance=variance,
        pixel_weights=root.square().reshape_as(profile),
        mode_coefficients=solution[:, 1:-3, 0] if n_modes else None,
    )


@dataclass(frozen=True)
class SceneBackgroundFit:
    """Joint linear solution at fixed source geometry and pixel weights.

    Attributes:
        scene: Independent signed coefficients per patch, shape `(B, P)`.
        background: Shared background coefficients, shape `(K,)`.
        chi2: Sum of squared whitened residuals for each patch.
        background_covariance: Shared covariance for known independent
            pixel variances, shape `(K, K)`.
        scene_covariance: Per-patch covariance blocks including uncertainty
            in the common background, shape `(B, P, P)`.
        scene_jacobian: Change in the conditional scene solution per unit
            change in the background, shape `(B, P, K)`. Cross-patch
            covariance is `J[i] @ background_covariance @ J[j].T` for
            distinct patches.
    """

    scene: Tensor
    background: Tensor
    chi2: Tensor
    background_covariance: Tensor
    scene_covariance: Tensor
    scene_jacobian: Tensor


def _scaled_qr(matrix: Tensor, scale: Tensor, rows: int) -> tuple[Tensor, Tensor]:
    """Use pre-projection column scales to expose degeneracy with local modes."""
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        raise ValueError("empty or nonfinite design column")
    q, r = torch.linalg.qr(matrix / scale, mode="reduced")
    # A shared column can lie entirely in the scene span. Its projected
    # norm alone would normalize roundoff into an apparently usable column.
    tolerance = torch.finfo(matrix.dtype).eps * rows
    if not bool((r.diagonal(dim1=-2, dim2=-1).abs() > tolerance).all()):
        raise ValueError("rank-deficient scene or shared background")
    return q, r * scale


def profile_scene_background(
    data: Tensor,
    scene_design: Tensor,
    background_design: Tensor,
    *,
    inverse_variance: Tensor,
) -> SceneBackgroundFit:
    """Fit overlapping sources and shared sky modes by weighted block QR.

    Project both the pixels and background templates off the local scene
    columns. Solve the remaining shared problem, then refit each scene at
    that background. This is joint least squares, without a sky prior.
    Storage contains no dense matrix coupling all local coefficients.

    Args:
        data: Floating `(B, N)` data, optionally after subtraction of
            independently known additive terms. Each pixel occurs once.
        scene_design: Shape `(B, N, P)`. Local columns can include each
            neighbor's PSF, linear shape modes and local nuisance terms.
            Stack measurements across visits along N to share source flux.
        background_design: Shape `(B, N, K)`. All patches share K
            coefficients. Supply the appropriate pixel coordinates,
            exposure selectors and response factors in the columns.
        inverse_variance: Same shape as data. Zero masks a row, including
            its design entries. Inputs share float32 or float64 and device.

    Returns:
        Signed scene and background estimates with conditional covariance
        at the stated designs and weights.

    Raises:
        ValueError: For invalid dimensions, weights, nonfinite retained
            values or an unidentifiable design.
    """
    if (
        data.ndim != 2
        or min(data.shape) < 1
        or data.shape != inverse_variance.shape
        or any(
            t.ndim != 3 or t.shape[:2] != data.shape or t.shape[2] < 1
            for t in (scene_design, background_design)
        )
    ):
        raise ValueError("expected data (B,N) and designs (B,N,P), (B,N,K)")
    if data.dtype not in (torch.float32, torch.float64) or any(
        t.dtype != data.dtype or t.device != data.device
        for t in (scene_design, background_design, inverse_variance)
    ):
        raise ValueError("inputs must share float32 or float64 dtype and device")
    batch, rows, local = scene_design.shape
    shared = background_design.shape[2]
    keep = inverse_variance > 0
    if not bool(
        (torch.isfinite(inverse_variance) & (inverse_variance >= 0)).all()
        & (keep.sum(1) >= local).all()
        & (keep.sum() >= batch * local + shared)
    ):
        raise ValueError("invalid weights or insufficient pixel support")
    root = torch.where(keep, inverse_variance, 1).sqrt()[..., None]

    def whiten(t: Tensor) -> Tensor:
        return torch.where(keep[..., None], t, 0) * root

    a = whiten(scene_design)
    b = whiten(background_design)
    y = whiten(data[..., None])
    if not bool(
        torch.isfinite(a).all() & torch.isfinite(b).all() & torch.isfinite(y).all()
    ):
        raise ValueError("nonfinite retained pixels or templates")
    q, r = _scaled_qr(a, torch.linalg.vector_norm(a, dim=1, keepdim=True), rows)
    qb = q.mT @ b
    residual_b = (b - q @ qb).flatten(0, 1)
    scales = torch.linalg.vector_norm(b, dim=(0, 1))
    u, v = _scaled_qr(residual_b, scales, max(rows, shared))
    scene, background = y.new_zeros((batch, local, 1)), y.new_zeros((shared, 1))
    remaining = y
    # The second and third passes remove round-off in proportion to a bright sky.
    for _ in range(3):
        qy = q.mT @ remaining
        change = torch.linalg.solve_triangular(
            v, u.mT @ (remaining - q @ qy).flatten(0, 1), upper=True
        )
        background = background + change
        scene = scene + torch.linalg.solve_triangular(r, qy - qb @ change, upper=True)
        remaining = y - a @ scene - b @ background
    jac = torch.linalg.solve_triangular(r, -qb, upper=True)

    def covariance(factor: Tensor) -> Tensor:
        eye = torch.eye(factor.shape[-1], device=data.device, dtype=data.dtype)
        inv = torch.linalg.solve_triangular(factor, eye.expand_as(factor), upper=True)
        return inv @ inv.mT

    sky_cov = covariance(v)
    scene_cov = covariance(r) + jac @ sky_cov @ jac.mT
    chi2 = remaining.square().sum((1, 2))
    if not all(bool(torch.isfinite(t).all()) for t in (chi2, scene_cov, sky_cov, jac)):
        raise ValueError("nonfinite residual or coefficient covariance")
    return SceneBackgroundFit(
        scene=scene.squeeze(-1),
        background=background.squeeze(-1),
        chi2=chi2,
        background_covariance=sky_cov,
        scene_covariance=scene_cov,
        scene_jacobian=jac,
    )


@dataclass(frozen=True)
class SharedResponseFit:
    """Joint calibration of a response and independent local scenes.

    Attributes:
        response: Shared response coefficients, shape `(K,)`.
        scene: Local scene and nuisance coefficients, shape `(B,P)`.
        chi2: Final weighted squared residual per patch.
        loss_history: Total chi-square at initialization and each accepted step.
        response_covariance: Linearized covariance of the response, `(K,K)`.
        scene_covariance: Linearized covariance including calibration
            uncertainty, one `(P,P)` block per patch.
        scene_jacobian: Local change per unit response perturbation in the
            final linearization, `(B,P,K)`. Use `J[i] @ response_covariance
            @ J[j].T` for cross-covariance between distinct patches.
    """

    response: Tensor
    scene: Tensor
    chi2: Tensor
    loss_history: Tensor
    response_covariance: Tensor
    scene_covariance: Tensor
    scene_jacobian: Tensor


def fit_shared_response(
    data: Tensor,
    scene_design: Tensor,
    response_modes: Tensor,
    *,
    inverse_variance: Tensor,
    max_steps: int = 8,
    max_backtracks: int = 8,
) -> SharedResponseFit:
    """Calibrate a linear response family with unknown scene and background.

    For each patch fit `y = (A + D @ response) @ scene`. The first R
    columns of the local design A vary with calibration, the remaining
    columns are fixed. Supply per-visit sky templates as fixed columns.
    Combine all visits of one scene along the pixel axis. A response mode
    can carry a known spatial, temporal or spectral dependence.

    Start at zero correction. At each step project the response derivatives
    off all local columns with block QR, solve the joint Gauss-Newton
    system, then refit the local coefficients at the trial response.
    Accept a strict decrease in total chi-square, halving a rejected step
    up to the specified limit. Stop if no decrease is found. A finite
    budget does not guarantee convergence or a global minimum.

    Args:
        data: Native pixels `(B,N)` in disjoint patches.
        scene_design: Nominal design `(B,N,P)`. Use consistent flux and
            coordinate conventions across the nominal response and modes.
        response_modes: Shape `(B,N,R,K)` with `1 <= R <= P` and K shared
            coefficients. The contraction with the first R scene amplitudes
            gives the response Jacobian. Fix scale and centroid degeneracies
            in the input model. No normalization or positivity is imposed.
        inverse_variance: Known independent pixel precision `(B,N)`.
            Zero masks a row. All inputs share float32 or float64 and device.
        max_steps: Nonnegative limit on accepted steps. Zero evaluates
            the nominal response and its local information matrix.
        max_backtracks: Nonnegative limit on halvings per step.

    Returns:
        Fitted parameters and inverse Fisher blocks at the final model.
        Covariances condition on fixed geometry, templates and variances.
        They omit nonlinear curvature, scene selection and model error.

    Raises:
        ValueError: For invalid shapes, controls, weights, nonfinite
            retained data or unidentifiable local or shared columns.
    """
    if any(type(n) is not int or n < 0 for n in (max_steps, max_backtracks)):
        raise ValueError("step limits must be nonnegative integers")
    if (
        data.ndim != 2
        or min(data.shape) < 1
        or scene_design.ndim != 3
        or scene_design.shape[:2] != data.shape
        or response_modes.ndim != 4
        or response_modes.shape[:2] != data.shape
        or not 1 <= response_modes.shape[2] <= scene_design.shape[2]
        or response_modes.shape[3] < 1
        or inverse_variance.shape != data.shape
    ):
        raise ValueError("expected (B,N) pixels, (B,N,P) scene and (B,N,R,K) modes")
    if data.dtype not in (torch.float32, torch.float64) or any(
        t.dtype != data.dtype or t.device != data.device
        for t in (scene_design, response_modes, inverse_variance)
    ):
        raise ValueError("inputs must share float32 or float64 dtype and device")
    keep = inverse_variance > 0
    count = response_modes.shape[2]
    if not bool(
        (torch.isfinite(inverse_variance) & (inverse_variance >= 0)).all()
        & (keep.sum(1) >= scene_design.shape[2]).all()
    ):
        raise ValueError("invalid weights or insufficient pixel support")
    # Mask before contracting even on the backward pass (NaN * 0 is NaN).
    root = torch.where(keep, inverse_variance, 1).sqrt()
    y = torch.where(keep, data, 0) * root
    a = torch.where(keep[..., None], scene_design, 0) * root[..., None]
    modes = (
        torch.where(keep[..., None, None], response_modes, 0) * root[..., None, None]
    )
    if not all(bool(torch.isfinite(t).all()) for t in (y, a, modes)):
        raise ValueError("nonfinite retained pixels or templates")
    unit = keep.to(data.dtype)

    def profile(theta: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        model = torch.cat((a[..., :count] + modes @ theta, a[..., count:]), dim=-1)
        q, r = _scaled_qr(
            model, torch.linalg.vector_norm(model, dim=1, keepdim=True), data.shape[1]
        )
        scene = _least_squares(q, r, model, y[..., None])
        chi2 = (y[..., None] - model @ scene).square().sum((1, 2))
        if not bool(torch.isfinite(chi2).all()):
            raise ValueError("nonfinite profiled chi-square")
        return model, scene.squeeze(-1), chi2

    theta = data.new_zeros(response_modes.shape[3])
    design, local, chi2 = profile(theta)
    history = [chi2.sum()]
    while True:
        derivative = torch.einsum("bnrk,br->bnk", modes, local[:, :count])
        linear = profile_scene_background(y, design, derivative, inverse_variance=unit)
        if len(history) > max_steps:
            break
        step = linear.background
        for _ in range(max_backtracks + 1):
            trial = theta + step
            candidate = profile(trial)
            total = candidate[2].sum()
            if bool(total < history[-1]):
                theta = trial
                design, local, chi2 = candidate
                history.append(total)
                break
            step = step * 0.5
        else:
            break
    return SharedResponseFit(
        response=theta,
        scene=local,
        chi2=chi2,
        loss_history=torch.stack(history),
        response_covariance=linear.background_covariance,
        scene_covariance=linear.scene_covariance,
        scene_jacobian=linear.scene_jacobian,
    )


@dataclass(frozen=True)
class IterativeStellarFit:
    """Local scene and sky estimates after a fixed number of source updates.

    Attributes:
        scene: Signed amplitudes of supplied sources or shape columns, (B,P).
        neighbors: Nonnegative amplitudes at candidate locations, (B,L).
        background: Final sky coefficients per patch, (B,K).
        stellar_residual: Input minus the fitted sources and neighbors,
            retaining sky for template learning. Masked pixels are zero.
        chi2: Final squared whitened residual summed over all kept pixels
            per patch, using the original weights.
    """

    scene: Tensor
    neighbors: Tensor
    background: Tensor
    stellar_residual: Tensor
    chi2: Tensor


def fit_iterative_stellar_scene(
    data: Tensor,
    scene_design: Tensor,
    candidate_design: Tensor,
    background_design: Tensor,
    *,
    inverse_variance: Tensor,
    iterations: int,
    background_updates: tuple[int, ...],
    min_delta_chi2: float,
    background_mask: Tensor | None = None,
    cauchy_scale: float | None = None,
) -> IterativeStellarFit:
    """Subtract stellar neighbors with scheduled residual sky fits.

    Start with zero correction to the supplied sky baseline. At fixed sky,
    profile the signed scene by QR. Each iteration takes the single
    nonnegative coordinate update with the largest decrease in weighted
    squared error after profiling. An active neighbor can dim or disappear.
    On scheduled iterations fit the sky to the data minus all provisional
    stars. Refit the signed scene immediately after every change.

    Args:
        data: Float32 or float64 pixels (B,N), optionally mesh-subtracted.
            Patches are independent. Stack visits along N for joint fitting.
        scene_design: Fixed local columns (B,N,P), e.g. primary PSFs and
            zero-integral shape modes. P can be zero for blind subtraction.
        candidate_design: Trial source responses (B,N,L), L positive. Include
            the native response of each visit at every candidate position.
        background_design: Local sky columns (B,N,K), e.g. visit indicators
            and learned templates. No constant is added implicitly.
        inverse_variance: Pixel weights (B,N). Zero masks measurements.
        iterations: Positive number of source coordinate updates to attempt.
        background_updates: Increasing one-based iteration numbers. An empty
            tuple freezes the initial sky. The final sky update, if any,
            precedes the last signed fit.
        min_delta_chi2: Strict lower bound on the improvement to activate
            an absent source. Calibrate it on independent null searches.
        background_mask: Optional boolean (B,N) selecting the pixels allowed
            to estimate sky, for example an outer annulus.
        cauchy_scale: Optional positive scale in pixel standard deviations
            for one Cauchy reweighting of the sky update about its current
            prediction. The stellar fit keeps its original weights.

    Returns:
        A finite-step fit. Selection and the schedule are discrete. Changing
        the sky mask or robust weights changes the estimating equations.
        Use bounded patches and candidate banks. This fit stores the
        projected bank but no square pixel projection matrix.

    Raises:
        ValueError: For invalid controls, incompatible data or an
            unidentifiable signed scene or active sky design.
    """
    if (
        type(iterations) is not int
        or iterations < 1
        or not isinstance(background_updates, tuple)
    ):
        raise ValueError("expected positive iterations and a tuple of sky updates")
    if any(
        type(i) is not int or not 1 <= i <= iterations for i in background_updates
    ) or any(a >= b for a, b in zip(background_updates, background_updates[1:])):
        raise ValueError("sky updates must be increasing one-based iteration numbers")
    if (
        not isfinite(min_delta_chi2)
        or min_delta_chi2 < 0
        or (
            cauchy_scale is not None
            and (not isfinite(cauchy_scale) or cauchy_scale <= 0)
        )
    ):
        raise ValueError(
            "expected nonnegative detection threshold and positive robust scale"
        )
    designs = (scene_design, candidate_design, background_design)
    if (
        data.ndim != 2
        or min(data.shape) < 1
        or data.shape != inverse_variance.shape
        or any(t.ndim != 3 or t.shape[:2] != data.shape for t in designs)
        or not candidate_design.shape[2]
        or not background_design.shape[2]
        or data.dtype not in (torch.float32, torch.float64)
        or any(
            t.device != data.device or t.dtype != data.dtype
            for t in (*designs, inverse_variance)
        )
    ):
        raise ValueError(
            "expected matching float data (B,N), weights and designs (B,N,K)"
        )
    keep = inverse_variance > 0
    rows = data.shape[1]
    if not bool(
        (torch.isfinite(inverse_variance) & (inverse_variance >= 0)).all()
        & (keep.sum(1) > scene_design.shape[2]).all()
    ):
        raise ValueError("invalid weights or insufficient scene support")
    sky = keep
    if background_mask is not None:
        if (
            background_mask.dtype != torch.bool
            or background_mask.shape != data.shape
            or background_mask.device != data.device
        ):
            raise ValueError("background_mask must be boolean and match data")
        sky = keep & background_mask
    root = torch.where(keep, inverse_variance, 1).sqrt()
    y = torch.where(keep, data, 0) * root
    a, z, b = (torch.where(keep[..., None], t, 0) * root[..., None] for t in designs)
    if not all(bool(torch.isfinite(t).all()) for t in (y, a, z, b)):
        raise ValueError("nonfinite retained data or templates")
    if a.shape[2]:
        q, r = _scaled_qr(a, torch.linalg.vector_norm(a, dim=1, keepdim=True), rows)
    else:
        q, r = a, a[:, :0, :]

    def project(v: Tensor) -> Tensor:
        return v - q @ (q.mT @ v) if q.shape[2] else v

    if background_updates:
        if not bool(
            (
                (sky.sum(1) >= b.shape[2]) & (keep.sum(1) >= a.shape[2] + b.shape[2])
            ).all()
        ):
            raise ValueError("insufficient sky support")
        _scaled_qr(project(b), torch.linalg.vector_norm(b, dim=1, keepdim=True), rows)
    projected = project(z)
    norm = torch.linalg.vector_norm(projected, dim=1)
    useful = norm > torch.finfo(data.dtype).eps * rows * torch.linalg.vector_norm(
        z, dim=1
    )
    norm = torch.where(useful, norm, 1)
    unit = projected / norm[:, None, :]
    amplitudes = torch.zeros_like(norm)
    coefficients = y.new_zeros((len(y), b.shape[2], 1))
    # Projecting twice removes round-off in proportion to a bright scene.
    residual = project(project(y[..., None]))
    for step in range(1, iterations + 1):
        correlation = (unit.mT @ residual).squeeze(-1)
        change = torch.maximum(correlation, -amplitudes)
        gain = change * (2 * correlation - change)
        allowed = useful & ((amplitudes > 0) | (gain > min_delta_chi2))
        index = torch.where(allowed, gain, 0).argmax(1, keepdim=True)
        delta = torch.where(allowed, change, 0).gather(1, index)
        amplitudes = amplitudes.scatter_add(1, index, delta)
        direction = unit.gather(2, index[:, None, :].expand(-1, rows, 1))
        residual = residual - direction * delta[:, None, :]
        if step in background_updates:
            scale = sky[..., None].to(y.dtype)
            if cauchy_scale is not None:
                scale = scale * torch.rsqrt(1 + (residual / cauchy_scale).square())
            matrix = b * scale
            u, v = _scaled_qr(
                matrix, torch.linalg.vector_norm(matrix, dim=1, keepdim=True), rows
            )
            update = torch.linalg.solve_triangular(
                v, u.mT @ (residual * scale), upper=True
            )
            coefficients = coefficients + update
            residual = residual - project(b @ update)

    neighbors = amplitudes / norm
    remaining = y[..., None] - z @ neighbors[..., None] - b @ coefficients
    scene = (
        _least_squares(q, r, a, remaining)
        if q.shape[2]
        else y.new_empty((len(y), 0, 1))
    )
    stellar = y[..., None] - a @ scene - z @ neighbors[..., None]
    chi2 = (stellar - b @ coefficients).square().sum((1, 2))
    native = stellar.squeeze(-1) / root
    if not all(
        bool(torch.isfinite(t).all())
        for t in (scene, neighbors, coefficients, native, chi2)
    ):
        raise ValueError("nonfinite iterative scene result")
    return IterativeStellarFit(
        scene.squeeze(-1), neighbors, coefficients.squeeze(-1), native, chi2
    )


__all__ = [
    "SharedResponseFit",
    "fit_shared_response",
    "IterativeStellarFit",
    "fit_iterative_stellar_scene",
    "SceneBackgroundFit",
    "StellarFluxFit",
    "fit_stellar_fluxes",
    "profile_scene_background",
    "stellar_shape_modes",
]
