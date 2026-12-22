"""Catalog-free point-source photometry on bounded native detector patches."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from itertools import combinations
from typing import Generic, Literal, TypeVar

import torch
from torch import Tensor
from torch.linalg import LinAlgError  # pyright: ignore[reportAttributeAccessIssue, reportPrivateImportUsage]

from ..map.operators.epsf import (
    BilinearSplinePixelResponse,
    NativePixelStamp,
    PixelIntegratedResponse,
    SourceConditionedPixelResponse,
    SplinePixelResponse,
)

_TopologyMove = Literal["split", "merge", "remove"]
_SearchStop = Literal[
    "threshold", "no_improvement", "source_limit", "topology_stable", "topology_limit"
]


class _CrowdedFitNumericsError(ValueError):
    """A valid response produced a numerically unusable trial."""


@dataclass(frozen=True)
class CrowdedFieldExposure:
    """Native pixels and a known response and coordinate mapping.

    ``reference_to_detector`` maps an ``[N,2]`` array of reference (x,y)
    coordinates to zero-based detector pixel centers. It acts independently
    on each position and defaults to the identity. The mapping and response
    must be differentiable in position for continuous centroid refinement.
    The response includes pixel integration and any known exposure throughput,
    so one shared flux predicts counts in all exposures. Use exposures with
    a common passband and flux convention, and a response valid across each
    supplied stamp. The known diagonal variances and masks live in ``stamp``.
    Source-conditioned responses receive absolute native pixel and source
    positions in ``pixel_fractions``.

    Optional ``background_templates[H,W,K]`` are predicted native pixels per
    unit coefficient. Supply K matching columns in every exposure, with zeros
    where a mode is absent. The coefficients are shared across exposures.
    Render sky emission through each exposure's response before supplying
    it. Detector offsets enter in detector coordinates. Each exposure also
    gets a free constant, so omit constant and redundant modes. Use a single
    calibrated response per exposure with these templates.

    ``response_alternatives`` adds equally weighted responses in the same
    flux convention, including ``response`` in the ensemble. The fit
    minimizes the expected profiled squared residual with one shared source
    scene and a background profiled independently for each response. Supply
    plausible responses from calibration or simulation, and calibrate the
    discovery threshold on independent injections.
    """

    stamp: NativePixelStamp
    response: PixelIntegratedResponse | SourceConditionedPixelResponse
    reference_to_detector: Callable[[Tensor], Tensor] | None = None
    response_alternatives: tuple[
        PixelIntegratedResponse | SourceConditionedPixelResponse, ...
    ] = ()
    background_templates: Tensor | None = None


@dataclass(frozen=True)
class CrowdedFieldProfile:
    """Joint Gaussian fit at designated reference positions.

    ``flux`` has one baseline coefficient per row of ``positions_xy``. When
    ``flux_modes`` are fitted, ``flux_mode_coefficients`` holds the additional
    signed amplitudes and the joint ``flux_covariance`` orders all baselines
    before those amplitudes. ``background``
    contains one constant additive offset per exposure, in its native data
    units. When provided, add the native templates times the shared
    ``background_coefficients[K]`` to that offset to reconstruct the full
    background. ``chi2`` is the weighted squared residual over all kept pixels.
    For an ensemble, the result reports the mean background per exposure and
    the expected squared residual across its responses.
    With an unresolved population, chi-square uses the joint pixel covariance.
    The fitted background describes the mean, excluding random fluctuations.
    Optional ``flux_covariance`` from a fixed-position profile conditions on
    the supplied positions, response and noise model. It excludes uncertainty
    from source selection and centroid fitting.
    """

    positions_xy: Tensor
    flux: Tensor
    background: Tensor
    chi2: Tensor
    background_coefficients: Tensor | None = dataclass_field(default=None, kw_only=True)
    flux_covariance: Tensor | None = dataclass_field(default=None, kw_only=True)
    flux_mode_coefficients: Tensor | None = dataclass_field(default=None, kw_only=True)


@dataclass(frozen=True)
class CrowdedFieldFit(CrowdedFieldProfile):
    """Pixel-discovered scene and its search history.

    ``accepted_delta_chi2`` records each drop in training chi-square in the
    greedy stage, including refits of previously added sources. The optional
    ``topology_moves`` records the subsequent accepted model changes in order.
    The greedy stage ends at its score threshold, an unsuccessful trial, or
    the source cap. A topology search ends at a local optimum over its trial
    neighbourhood or at its step limit.
    """

    accepted_delta_chi2: Tensor
    stop_reason: _SearchStop
    topology_moves: tuple[_TopologyMove, ...] = ()


@dataclass(frozen=True)
class CrowdedCompanionFit:
    """Nested one- and two-source fits on confirmation pixels.

    ``primary`` is the independently fitted one-source model, if identifiable
    with positive flux. ``pair`` is the positive two-source fit with the
    largest strictly positive improvement, in primary and companion order.
    ``companion_index`` indexes the supplied candidates. The two scalar gains
    compare the primary to the background-only model and the pair to the
    primary, respectively. An unavailable model has zero gain.

    ``failed_candidates`` holds input indices with a rank or numerical failure.
    ``nonpositive_candidates`` holds indices of identifiable fits with
    nonpositive initial flux. A valid fit with no improvement is omitted from
    both tuples. If
    ``primary_refinement_failed`` is true, the primary was evaluated at its
    input position after a numerical failure during centroid refinement.
    Apply externally calibrated detection thresholds to the gains.
    """

    primary: CrowdedFieldProfile | None
    pair: CrowdedFieldProfile | None
    primary_delta_chi2: Tensor
    companion_delta_chi2: Tensor
    companion_index: int | None
    failed_candidates: tuple[int, ...]
    nonpositive_candidates: tuple[int, ...]
    primary_refinement_failed: bool


@dataclass(frozen=True)
class _ExposureDesign:
    reference_to_detector: Callable[[Tensor], Tensor] | None
    response: PixelIntegratedResponse | SourceConditionedPixelResponse
    exposure_index: int
    response_weight: float
    xy: Tensor
    inverse_std: Tensor
    background_norm: Tensor
    background_unit: Tensor
    data_mean: Tensor
    target: Tensor

    def columns(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        transform = self.reference_to_detector
        centroids = positions if transform is None else transform(positions)
        if (
            centroids.shape != positions.shape
            or centroids.dtype != positions.dtype
            or centroids.device != positions.device
            or not bool(torch.isfinite(centroids).all())
        ):
            raise ValueError(
                "reference_to_detector must return finite matching [N,2] positions"
            )
        model = self.response
        if isinstance(model, SourceConditionedPixelResponse):
            response = model.pixel_fractions(self.xy[None], centroids[:, None])
        else:
            response = model(self.xy[None] - centroids[:, None])
        if (
            response.shape != (len(positions), len(self.xy))
            or response.dtype != positions.dtype
            or response.device != positions.device
            or not bool(torch.isfinite(response).all())
            or bool((response < 0).any())
        ):
            raise ValueError("response must return finite nonnegative pixel fractions")
        # Subtracting a fixed reference pixel makes a constant response
        # vanish exactly even with unequal variances.
        reference = response[:, 0]
        whitened = (response.mT - reference) * self.inverse_std[:, None]
        projection = self.background_unit @ whitened
        design = whitened - self.background_unit[:, None] * projection
        means = reference + projection / self.background_norm
        if not bool(torch.isfinite(design).all() & torch.isfinite(means).all()):
            raise _CrowdedFitNumericsError(
                "whitened response overflowed; check response and variance scales"
            )
        return design, means


@dataclass(frozen=True)
class _PopulationWhitening:
    lower: Tensor
    nuisance_correction: Tensor

    def apply(self, columns: Tensor) -> Tensor:
        return torch.linalg.solve_triangular(self.lower, columns, upper=False)


@dataclass(frozen=True)
class _Prepared:
    items: list[_ExposureDesign]
    basis: Tensor
    factor: Tensor
    means: Tensor
    coefficients: Tensor
    population: _PopulationWhitening | None = None
    temporal_basis: Tensor | None = None
    allow_negative_visits: bool = False

    @property
    def nuisance_count(self) -> int:
        return len(self.items) + self.basis.shape[1]


def _prepare(
    exposures: Sequence[CrowdedFieldExposure], positions: Tensor
) -> tuple[_Prepared, Tensor]:
    if not exposures:
        raise ValueError("at least one exposure is required")
    if (
        positions.ndim != 2
        or positions.shape[1] != 2
        or positions.dtype not in (torch.float32, torch.float64)
        or not bool(torch.isfinite(positions).all())
    ):
        raise ValueError("reference positions must be finite float32 or float64 [N,2]")
    prepared = []
    templates = []
    means = []
    has_modes = exposures[0].background_templates is not None
    for index, exposure in enumerate(exposures):
        stamp = exposure.stamp
        stamp.__post_init__()
        if stamp.data.dtype != positions.dtype or stamp.data.device != positions.device:
            raise ValueError("all stamps and positions must share dtype and device")
        mask = stamp.valid_mask
        responses = (exposure.response, *exposure.response_alternatives)
        response_weight = 1.0 / len(responses)
        inverse_std = stamp.variance[mask].rsqrt() * math.sqrt(response_weight)
        background_norm = torch.linalg.vector_norm(inverse_std)
        background_unit = inverse_std / background_norm
        kept = stamp.data[mask]
        whitened = inverse_std * (kept - kept[0])
        if not bool(torch.isfinite(whitened).all()) or not bool(
            torch.isfinite(background_norm) & (background_norm > 0)
        ):
            raise ValueError("whitening overflowed; check data and variance scales")
        projection = background_unit @ whitened
        target = whitened - background_unit * projection
        mean = kept[0] + projection / background_norm
        if not bool(torch.isfinite(target).all() & torch.isfinite(mean)):
            raise ValueError("whitening overflowed; check data and variance scales")
        xy = stamp.pixel_xy[mask]
        modes = exposure.background_templates
        if has_modes != (modes is not None):
            raise ValueError("supply matching background templates for all exposures")
        if modes is not None:
            if exposure.response_alternatives:
                raise ValueError(
                    "use one response per exposure with background templates"
                )
            if (
                modes.ndim != 3
                or modes.shape[:2] != mask.shape
                or modes.shape[2] == 0
                or (templates and modes.shape[2] != templates[0].shape[1])
                or modes.dtype != kept.dtype
                or modes.device != kept.device
            ):
                raise ValueError("expected matching [H,W,K] background templates")
            values = modes[mask]
            shifted = (values - values[0]) * inverse_std[:, None]
            offsets = background_unit @ shifted
            templates.append(shifted - background_unit[:, None] * offsets)
            means.append(values[0] + offsets / background_norm)
        prepared.extend(
            _ExposureDesign(
                exposure.reference_to_detector,
                response,
                index,
                response_weight,
                xy,
                inverse_std,
                background_norm,
                background_unit,
                mean,
                target,
            )
            for response in responses
        )
    data = torch.cat([item.target for item in prepared])
    if not templates:
        return _Prepared(
            prepared,
            data.new_empty((len(data), 0)),
            data.new_empty((0, 0)),
            data.new_empty((len(prepared), 0)),
            data.new_empty(0),
        ), data
    # Remove per-exposure constants first, then do a single QR across
    # visits. Reuse it for every candidate and every centroid refinement.
    design = torch.cat(templates)
    factors = _factor_design(design, len(prepared))
    if factors is None:
        raise ValueError("nonfinite or rank-deficient shared background templates")
    basis, triangular, scale = factors
    factor = triangular * scale
    projection = basis.mT @ data
    coefficients = torch.linalg.solve_triangular(
        factor, projection[:, None], upper=True
    )[:, 0]
    return _Prepared(prepared, basis, factor, torch.stack(means), coefficients), (
        data - basis @ projection
    )


def _columns(
    exposures: _Prepared,
    positions: Tensor,
    target: Tensor,
    flux_modes: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    if len(positions) == 0:
        return target.new_empty((len(target), 0)), target.new_empty(
            (exposures.nuisance_count, 0)
        )
    columns, means = [], []
    for item in exposures.items:
        design, mean = item.columns(positions)
        if exposures.temporal_basis is not None:
            # Independently replicate the same temporal basis at each
            # candidate. Avoid an [E, candidates, candidates * K] identity.
            row = exposures.temporal_basis[item.exposure_index]
            design = torch.cat((design, (design[..., None] * row).flatten(1)), dim=1)
            mean = torch.cat((mean, (mean[:, None] * row).flatten()))
        elif flux_modes is not None:
            # Mix each visit before removing shared sky modes or whitening
            # across exposures. Alternative PSFs observe the same light curve.
            modes = flux_modes[item.exposure_index]
            design = torch.cat((design, design @ modes), dim=1)
            mean = torch.cat((mean, mean @ modes))
        columns.append(design)
        means.append(mean)
    return _project_modes(exposures, torch.cat(columns, dim=0), torch.stack(means))


def _project_modes(
    exposures: _Prepared, design: Tensor, means: Tensor
) -> tuple[Tensor, Tensor]:
    if exposures.basis.shape[1] == 0:
        if exposures.population is not None:
            design = exposures.population.apply(design)
        return design, means
    projection = exposures.basis.mT @ design
    residual = design - exposures.basis @ projection
    # A diffuse template may match a candidate exactly. Do not promote
    # projection roundoff to a unit-norm, apparently identifiable source.
    threshold = torch.finfo(design.dtype).eps * len(design)
    informative = torch.linalg.vector_norm(residual, dim=0) > (
        threshold * torch.linalg.vector_norm(design, dim=0)
    )
    coeff = torch.linalg.solve_triangular(exposures.factor, projection, upper=True)
    residual = torch.where(informative, residual, 0)
    if exposures.population is not None:
        residual = exposures.population.apply(residual)
    return residual, torch.cat((means, coeff))


def _population_moments(
    prepared: _Prepared, target: Tensor, xy: Tensor, variance: Tensor, chunk: int
) -> tuple[Tensor, Tensor]:
    # Split each native column into its fitted nuisance coordinates M and
    # whitened contrasts D. Stack visits *before* forming the outer products.
    signal = target.new_zeros((len(target), len(target)))
    cross = target.new_zeros((prepared.nuisance_count, len(target)))
    for start in range(0, len(xy), chunk):
        cells = slice(start, start + chunk)
        design, means = _columns(prepared, xy[cells], target)
        weighted = design * variance[cells]
        signal = torch.addmm(signal, weighted, design.mT)
        cross = torch.addmm(cross, means, weighted.mT)
    return signal, cross


def _native_factors(
    prepared: _Prepared,
    exposures: Sequence[CrowdedFieldExposure],
    factors: Sequence[Tensor],
) -> tuple[Tensor, Tensor]:
    if len(factors) != len(exposures):
        raise ValueError("supply one covariance factor per exposure")
    columns, means = [], []
    for item, exposure, factor in zip(prepared.items, exposures, factors, strict=True):
        mask = exposure.stamp.valid_mask
        if (
            factor.ndim != 3
            or factor.shape[:2] != mask.shape
            or not factor.shape[2]
            or factor.shape[2] != factors[0].shape[2]
            or factor.dtype != item.target.dtype
            or factor.device != item.target.device
        ):
            raise ValueError("expected matching [H,W,K] covariance factors")
        values = factor[mask]
        if not bool(torch.isfinite(values).all()):
            raise ValueError("nonfinite covariance factors on retained pixels")
        shifted = (values - values[0]) * item.inverse_std[:, None]
        offset = item.background_unit @ shifted
        columns.append(shifted - item.background_unit[:, None] * offset)
        means.append(values[0] + offset / item.background_norm)
    return _project_modes(prepared, torch.cat(columns), torch.stack(means))


def _prepare_scene(
    exposures: Sequence[CrowdedFieldExposure],
    positions: Tensor,
    xy: Tensor | None,
    variance: Tensor | None,
    chunk: int,
    factors: Sequence[Tensor] | None,
) -> tuple[_Prepared, Tensor]:
    if type(chunk) is not int or chunk < 1:
        raise ValueError("source_chunk_size must be a positive integer")
    prepared, target = _prepare(exposures, positions)
    if xy is None and variance is None and factors is None:
        return prepared, target
    if any(e.response_alternatives for e in exposures):
        raise ValueError("use one response per exposure with unresolved light")
    if xy is None and variance is None:
        signal = target.new_zeros((len(target), len(target)))
        cross = target.new_zeros((prepared.nuisance_count, len(target)))
    elif xy is None or variance is None:
        raise ValueError("supply unresolved_xy and unresolved_variance together")
    elif (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not len(xy)
        or variance.shape != (len(xy),)
        or any(
            t.dtype != target.dtype or t.device != target.device for t in (xy, variance)
        )
        or not bool(
            torch.isfinite(xy).all()
            & torch.isfinite(variance).all()
            & (variance >= 0).all()
        )
    ):
        raise ValueError(
            "expected finite unresolved_xy[N,2] and nonnegative unresolved_variance[N] matching the data"
        )
    else:
        signal, cross = _population_moments(prepared, target, xy, variance, chunk)
    if factors is not None:
        design, means = _native_factors(prepared, exposures, factors)
        signal = torch.addmm(signal, design, design.mT)
        cross = torch.addmm(cross, means, design.mT)
    # Profiling out free backgrounds leaves I + D V D^T on the contrast
    # space. The remaining directions have unit variance and zero signal.
    lower = torch.linalg.cholesky(
        signal + torch.eye(len(target), dtype=target.dtype, device=target.device)
    )
    # The fitted offsets and modes also respond to the random population.
    # Regress that contribution on the whitened residual when recovering them.
    correction = torch.linalg.solve_triangular(lower, cross.mT, upper=False).mT
    population = _PopulationWhitening(lower, correction)
    return replace(prepared, population=population), population.apply(target[:, None])[
        :, 0
    ]


def _factor_design(
    design: Tensor, background_count: int
) -> tuple[Tensor, Tensor, Tensor] | None:
    n_rows, n_columns = design.shape
    if n_columns > n_rows - background_count:
        return None
    # Standardize columns before checking identifiability, so the rank check
    # is independent of the unit flux used to calibrate each column.
    scale = torch.linalg.vector_norm(design, dim=0)
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        return None
    q, r = torch.linalg.qr(design / scale, mode="reduced")
    values = torch.linalg.svdvals(r.detach())
    tolerance = torch.finfo(r.dtype).eps * max(n_rows, n_columns)
    if bool(values[-1] <= tolerance * values[0]):
        return None
    return q, r, scale


def _linear_fit(
    design: Tensor, target: Tensor, background_count: int, *, covariance: bool = False
) -> tuple[Tensor, Tensor, Tensor | None, Tensor] | None:
    if design.shape[1] == 0:
        return (
            target.new_empty(0),
            design,
            target.new_empty((0, 0)) if covariance else None,
            target.new_empty((0, 0)),
        )
    factors = _factor_design(design, background_count)
    if factors is None:
        return None
    q, r, scale = factors
    coefficients = torch.linalg.solve_triangular(
        r, (q.mT @ target).unsqueeze(-1), upper=True
    ).squeeze(-1)
    uncertainty = None
    if covariance:
        identity = torch.eye(len(scale), device=r.device, dtype=r.dtype)
        inverse = (
            torch.linalg.solve_triangular(r, identity, upper=True) / scale[:, None]
        )
        uncertainty = inverse @ inverse.mT
    return coefficients / scale, q, uncertainty, r * scale


def _profile(
    prepared: _Prepared,
    positions: Tensor,
    flux: Tensor,
    means: Tensor,
    residual: Tensor,
) -> CrowdedFieldProfile:
    exposures = prepared.items
    offsets = means @ flux
    if prepared.population is not None:
        offsets = offsets + prepared.population.nuisance_correction @ residual
    background = (
        torch.stack([item.data_mean for item in exposures]) - offsets[: len(exposures)]
    )
    coefficients = None
    if prepared.basis.shape[1]:
        coefficients = prepared.coefficients - offsets[len(exposures) :]
        background = background - prepared.means @ coefficients
    physical_count = exposures[-1].exposure_index + 1
    if physical_count != len(exposures):
        weights = background.new_tensor([item.response_weight for item in exposures])
        indices = torch.tensor(
            [item.exposure_index for item in exposures], device=background.device
        )
        background = background.new_zeros(physical_count).index_add(
            0, indices, weights * background
        )
    chi2 = residual.square().sum()
    if not bool(torch.isfinite(background).all() & torch.isfinite(chi2)):
        raise _CrowdedFitNumericsError(
            "crowded-field profile overflowed; check data and variance scales"
        )
    n = len(positions)
    return CrowdedFieldProfile(
        positions,
        flux[:n],
        background,
        chi2,
        background_coefficients=coefficients,
        flux_mode_coefficients=flux[n:] if len(flux) > n else None,
    )


def surface_brightness_fluctuation_nll(
    exposures: Sequence[CrowdedFieldExposure],
    positions_xy: Tensor,
    mean_flux: Tensor,
    fluctuation_flux: Tensor,
    *,
    source_chunk_size: int = 256,
) -> Tensor:
    """Evaluate a Gaussian surface-brightness fluctuation likelihood on native patches.

    Supply residual stamps after subtracting the predicted smooth scene and
    resolved sources. The stamp variances describe independent measurement
    noise only. A common unresolved population at reference positions
    ``positions_xy[N,2]`` has independent flux variances
    ``mean_flux[N] * fluctuation_flux`` before PSF convolution. Include the
    quadrature area in each cell's mean flux and include sources beyond
    the footprint. Both fluxes use the shared incident flux convention.

    Returns the negative log density of orthonormal residual contrasts
    after removing one unknown constant per exposure. The result has the
    shape of ``fluctuation_flux`` (a scalar or vector of nonnegative trials).
    The full covariance couples pixels and dithers through their individual
    responses. Gradients include the covariance determinant. Use a single
    response per exposure for each likelihood evaluation.

    This is a dense reference for bounded patches. The response is evaluated
    in source chunks and the factorization uses a square matrix of the total
    kept pixel count per trial. The Gaussian population model assumes many
    unresolved contributors and fixed masks, smooth model and noise.
    """
    if type(source_chunk_size) is not int or source_chunk_size < 1:
        raise ValueError("source_chunk_size must be a positive integer")
    if any(exposure.response_alternatives for exposure in exposures):
        raise ValueError("supply one response per exposure for the SBF likelihood")
    if any(exposure.background_templates is not None for exposure in exposures):
        raise ValueError("SBF likelihood supports only constant backgrounds")
    prepared, target = _prepare(exposures, positions_xy)
    if mean_flux.shape != (len(positions_xy),) or not mean_flux.numel():
        raise ValueError("mean_flux must contain one value per nonempty source cell")
    if fluctuation_flux.ndim > 1 or not fluctuation_flux.numel():
        raise ValueError("fluctuation_flux must be a scalar or nonempty vector")
    for name, value in (
        ("mean_flux", mean_flux),
        ("fluctuation_flux", fluctuation_flux),
    ):
        if value.dtype != target.dtype or value.device != target.device:
            raise ValueError(f"{name} must match the exposure dtype and device")
        if not bool((torch.isfinite(value) & (value >= 0)).all()):
            raise ValueError(f"{name} must be finite and nonnegative")
    degrees = target.numel() - prepared.nuisance_count
    if degrees == 0:
        raise ValueError("at least one contrast must survive background removal")

    signal, _ = _population_moments(
        prepared, target, positions_xy, mean_flux, source_chunk_size
    )
    identity = torch.eye(target.numel(), dtype=target.dtype, device=target.device)
    covariance = identity + fluctuation_flux[..., None, None] * signal
    # Each projected-out direction has eigenvalue one and zero residual.
    # The Jacobian converts noise-whitened contrasts to orthonormal contrasts
    # in the native data units, including the normalization of each constant.
    noise_logdet = torch.stack(
        [
            -2 * item.inverse_std.log().sum()
            + 2 * item.background_norm.log()
            - math.log(item.target.numel())
            for item in prepared.items
        ]
    ).sum()
    factor = torch.linalg.cholesky(covariance)
    residual = torch.linalg.solve_triangular(factor, target[:, None], upper=False)
    logdet = 2 * factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    nll = 0.5 * (
        residual.square().sum((-2, -1))
        + logdet
        + noise_logdet
        + degrees * math.log(2 * math.pi)
    )
    if not bool(torch.isfinite(nll).all()):
        raise ValueError("nonfinite SBF likelihood, check flux and variance scales")
    return nll


def profile_crowded_field(
    exposures: Sequence[CrowdedFieldExposure],
    positions_xy: Tensor,
    *,
    unresolved_xy: Tensor | None = None,
    unresolved_variance: Tensor | None = None,
    source_chunk_size: int = 256,
    return_flux_covariance: bool = False,
    covariance_factors: Sequence[Tensor] | None = None,
    flux_modes: Tensor | None = None,
) -> CrowdedFieldProfile:
    """Profile signed fluxes, offsets and optional shared background templates.

    The weighted least-squares solution retains tensor derivatives in the
    positions and calibrated response. At identifiable positions callers can
    optimize the profiled ``chi2`` to refine centroids or response parameters.
    Degenerate flux designs raise ``ValueError``. Empty ``[0,2]`` positions
    return the background-only fit. This small-patch solve uses a dense QR
    factorization over the kept pixels and the supplied sources.

    Optional ``flux_modes[E,N,K]`` specify K additional linear coefficients
    across E physical exposures and N sources. For visit e the incident
    flux vector is ``flux + flux_modes[e] @ flux_mode_coefficients``.
    For example, put a light curve in one source's column and zeros on its
    companions. Omit constant modes already spanned by the baseline fluxes.
    Use finite tensors matching the positions' dtype and device. Positions
    and source identities are fixed in this fit. Response alternatives
    within a visit share its modes. The optional covariance includes all
    N + K coefficients, with the N baselines first.

    Optionally supply sky cell centers ``unresolved_xy[N,2]`` and independent
    incident flux variances ``unresolved_variance[N]`` including cell area.
    These cells describe fluctuations about an already modeled mean, shared
    across visits. Each response renders them on its own native grid. Stamp
    variances still describe independent measurement noise. Use a single
    response per exposure and include cells outside the patch for PSF wings.
    Rendering takes at most ``source_chunk_size`` cells per batch, followed by
    a dense Cholesky over all kept pixels. Compare chi-square only at fixed
    covariance. Learning a covariance requires a likelihood normalization.
    Set ``return_flux_covariance`` for the conditional covariance of signed
    fluxes after fitting all background coefficients.

    Optional ``covariance_factors`` supply native [H,W,K] matrices, one per
    visit. Stacking their kept rows into F adds F F^T to the covariance
    before sky fitting. Columns have matched order across visits and carry
    native data units. Use independent calibration residuals with matching
    registration and response, scaled by the square root of their variance
    weight. Account for any included measurement noise exactly once.
    These random contributions can coexist with fitted background templates.
    """
    prepared, target = _prepare_scene(
        exposures,
        positions_xy,
        unresolved_xy,
        unresolved_variance,
        source_chunk_size,
        covariance_factors,
    )
    if flux_modes is not None and (
        flux_modes.ndim != 3
        or flux_modes.shape[:2] != (len(exposures), len(positions_xy))
        or not len(positions_xy)
        or flux_modes.shape[2] == 0
        or flux_modes.dtype != positions_xy.dtype
        or flux_modes.device != positions_xy.device
        or not bool(torch.isfinite(flux_modes).all())
    ):
        raise ValueError("expected finite matching flux_modes[E,N,K] with N,K > 0")
    design, means = _columns(prepared, positions_xy, target, flux_modes)
    solution = _linear_fit(
        design, target, prepared.nuisance_count, covariance=return_flux_covariance
    )
    if solution is None:
        raise ValueError("rank-deficient crowded-field flux design")
    flux, _, uncertainty, _ = solution
    result = _profile(prepared, positions_xy, flux, means, target - design @ flux)
    return (
        replace(result, flux_covariance=uncertainty)
        if return_flux_covariance
        else result
    )


@dataclass(frozen=True)
class _SearchFit:
    profile: CrowdedFieldProfile
    flux_basis: Tensor
    residual: Tensor
    flux_factor: Tensor


def _physical_trial(prepared: _Prepared, flux: Tensor, count: int) -> Tensor:
    """Check baseline and sampled fluxes for one or a batch of joint fits."""
    baseline = flux[..., :count]
    valid = torch.isfinite(flux).all(-1) & (baseline > 0).all(-1)
    time = prepared.temporal_basis
    if time is None or prepared.allow_negative_visits:
        return valid
    modes = flux[..., count:].unflatten(-1, (count, time.shape[1]))
    visits = baseline[..., None] + modes @ time.mT
    return valid & (torch.isfinite(visits) & (visits >= 0)).all((-1, -2))


def _retained_flux_valid(
    prepared: _Prepared, fit: _SearchFit, projected_light: Tensor
) -> Tensor:
    """Test the existing sources after adding each proposed light profile.

    If the existing whitened design is QR, a new contribution d changes
    its optimal amplitudes by -R^{-1} Q^T d. Each column of projected_light
    is Q^T d for one candidate, including any fitted variability.
    """
    change = torch.linalg.solve_triangular(fit.flux_factor, projected_light, upper=True)
    current = fit.profile.flux
    modes = fit.profile.flux_mode_coefficients
    if modes is not None:
        current = torch.cat((current, modes))
    return _physical_trial(prepared, current - change.mT, len(fit.profile.flux))


def _search_fit_at_positions(
    exposures: _Prepared, target: Tensor, positions: Tensor, *, require_positive: bool
) -> _SearchFit | None:
    design, means = _columns(exposures, positions, target)
    solution = _linear_fit(design, target, exposures.nuisance_count)
    if solution is None:
        return None
    flux, basis, _, factor = solution
    if require_positive and not _physical_trial(exposures, flux, len(positions)):
        return None
    residual = target - design @ flux
    return _SearchFit(
        _profile(exposures, positions, flux, means, residual), basis, residual, factor
    )


def _refine(
    exposures: _Prepared,
    target: Tensor,
    initial: Tensor,
    lower: Tensor,
    upper: Tensor,
    max_steps: int,
) -> _SearchFit | None:
    initial_fit = _search_fit_at_positions(
        exposures, target, initial, require_positive=True
    )
    if initial_fit is None:
        return None
    best: _SearchFit = initial_fit
    if max_steps == 0 or len(initial) == 0:
        return best

    eps = torch.finfo(initial.dtype).eps
    positions = initial.detach().clone().requires_grad_()
    scale = best.profile.chi2.clamp_min(1)
    optimizer = torch.optim.LBFGS(
        [positions],
        max_iter=max_steps,
        tolerance_grad=eps**0.75,
        tolerance_change=eps**2,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        nonlocal best
        with torch.enable_grad():
            trial = torch.where(lower < upper, positions.clamp(lower, upper), lower)
            trial_design, trial_means = _columns(exposures, trial, target)
            solved = _linear_fit(
                trial_design.detach(), target, exposures.nuisance_count
            )
            if solved is None or not _physical_trial(exposures, solved[0], len(trial)):
                positions.grad = torch.zeros_like(positions)
                # A finite rejection value lets strong Wolfe bracket the step.
                return scale.new_tensor(2)
            trial_flux, trial_basis, _, trial_factor = solved
            trial_residual = target - trial_design @ trial_flux
            loss = trial_residual.square().sum() / scale
            if not loss.requires_grad:
                raise ValueError(
                    "centroid refinement requires differentiable mappings and responses"
                )
            # At the profiled optimum the first derivatives through the
            # linear coefficients vanish. Differentiate the residual at fixed
            # coefficients to avoid backpropagating through the factorization.
            (gradient,) = torch.autograd.grad(loss, positions)
        positions.grad = gradient
        with torch.no_grad():
            if bool(loss.detach() * scale < best.profile.chi2):
                candidate = _profile(
                    exposures,
                    trial.detach(),
                    trial_flux,
                    trial_means.detach(),
                    trial_residual.detach(),
                )
                best = _SearchFit(
                    candidate, trial_basis, trial_residual.detach(), trial_factor
                )
        return loss.detach()

    optimizer.step(closure)
    return best


def _refine_primary(
    prepared: _Prepared,
    target: Tensor,
    fit: _SearchFit,
    lower: Tensor,
    upper: Tensor,
    max_steps: int,
) -> _SearchFit:
    """Projected gradient descent with a spectral step and Armijo backtracking."""
    position, companions = fit.profile.positions_xy[:1], fit.profile.positions_xy[1:]
    old_position = old_gradient = None
    width = (upper - lower).amax()
    tolerance = torch.finfo(position.dtype).eps ** 0.75
    if not bool(width > 0):
        return fit
    for _ in range(max_steps):
        with torch.enable_grad():
            center = position.detach().requires_grad_()
            design, _ = _columns(prepared, torch.cat((center, companions)), target)
            # The linear normal equations eliminate the flux derivative.
            loss = (target - design @ fit.profile.flux).square().sum()
            if not loss.requires_grad:
                raise ValueError(
                    "centroid refinement requires differentiable mappings and responses"
                )
            (gradient,) = torch.autograd.grad(loss, center)
        if not bool(torch.isfinite(gradient).all()):
            raise _CrowdedFitNumericsError("nonfinite primary centroid gradient")
        norm = gradient.abs().amax()
        if not bool(norm > 0):
            break
        steepest = gradient / norm
        step = width
        if old_position is not None and old_gradient is not None:
            displacement = position - old_position
            curvature = (displacement * (gradient - old_gradient)).sum()
            if bool(torch.isfinite(curvature) & (curvature > 0)):
                step = torch.minimum(
                    step, displacement.square().sum() / curvature * norm
                )
        old_position, old_gradient = position, gradient
        while True:
            trial = (position - step * steepest).clamp(lower, upper)
            direction = trial - position
            if bool(direction.abs().amax() <= tolerance * width):
                return fit
            candidate = _search_fit_at_positions(
                prepared, target, torch.cat((trial, companions)), require_positive=True
            )
            sufficient = fit.profile.chi2 + 1e-4 * (gradient * direction).sum()
            if candidate is not None and bool(
                (candidate.profile.chi2 < fit.profile.chi2)
                & (candidate.profile.chi2 <= sufficient)
            ):
                fit = candidate
                position = trial
                break
            step = step * 0.5
    return fit


@torch.no_grad()
def fit_crowded_companions(
    exposures: Sequence[CrowdedFieldExposure],
    primary_xy: Tensor,
    companion_xy: Tensor,
    *,
    max_primary_shift: float,
    max_refinement_steps: int = 30,
    covariance_factors: Sequence[Tensor] | None = None,
) -> CrowdedCompanionFit:
    """Fit a primary and test fixed companion positions independently.

    Supply one initial reference position ``primary_xy[2]`` and candidate
    reference positions ``companion_xy[N,2]`` from separate discovery data for
    a held-pixel confirmation. The same coordinate-wise box of half-width
    ``max_primary_shift`` applies to the primary under each hypothesis. Zero
    width or zero refinement steps holds the primary fixed. In each fit,
    profile shared source fluxes and all supplied sky terms with the same
    weights. ``covariance_factors`` follows :func:`profile_crowded_field`.

    A rank-deficient, nonpositive or numerically failed pair is skipped. The
    one-source result and other viable candidates remain available. Invalid
    inputs or a broken response contract raise. This is a bounded discrete
    search with detached outputs. Calibrate the joint selection rule on
    independent nulls before interpreting the gains as detections.
    """
    if (
        primary_xy.shape != (2,)
        or companion_xy.ndim != 2
        or companion_xy.shape[1] != 2
        or companion_xy.dtype != primary_xy.dtype
        or companion_xy.device != primary_xy.device
    ):
        raise ValueError("expected matching primary_xy[2] and companion_xy[N,2]")
    if not math.isfinite(max_primary_shift) or max_primary_shift < 0:
        raise ValueError("max_primary_shift must be finite and nonnegative")
    if type(max_refinement_steps) is not int or max_refinement_steps < 0:
        raise ValueError("max_refinement_steps must be a nonnegative integer")

    seed = primary_xy[None].detach()
    candidates = companion_xy.detach()
    prepared, target = _prepare_scene(
        exposures, torch.cat((seed, candidates)), None, None, 1, covariance_factors
    )
    lower, upper = seed - max_primary_shift, seed + max_primary_shift
    if not bool(
        torch.isfinite(lower).all()
        & torch.isfinite(upper).all()
        & torch.isfinite(upper - lower).all()
    ):
        raise ValueError("primary centroid bounds must be finite")
    steps = max_refinement_steps if max_primary_shift else 0
    primary_refinement_failed = False
    primary = _search_fit_at_positions(prepared, target, seed, require_positive=True)
    zero = target.new_zeros(())
    if primary is None:
        return CrowdedCompanionFit(
            None, None, zero, zero, None, (), (), primary_refinement_failed
        )
    try:
        primary = _refine_primary(prepared, target, primary, lower, upper, steps)
    except (LinAlgError, _CrowdedFitNumericsError):
        primary_refinement_failed = True

    single = primary.profile
    anchor_gain = (target.square().sum() - single.chi2).clamp_min(0)
    best = None
    best_index = None
    best_gain = zero
    failed = []
    nonpositive = []
    for index, candidate in enumerate(candidates):
        fixed = candidate[None]
        trial = torch.cat((single.positions_xy, fixed))
        try:
            initial_fit = _search_fit_at_positions(
                prepared, target, trial, require_positive=False
            )
            if initial_fit is None:
                failed.append(index)
                continue
            if not bool((initial_fit.profile.flux > 0).all()):
                nonpositive.append(index)
                continue
            pair = _refine_primary(prepared, target, initial_fit, lower, upper, steps)
        except (LinAlgError, _CrowdedFitNumericsError):
            failed.append(index)
            continue
        gain = single.chi2 - pair.profile.chi2
        if bool(gain > best_gain):
            best, best_index, best_gain = pair.profile, index, gain
    return CrowdedCompanionFit(
        single,
        best,
        anchor_gain,
        best_gain,
        best_index,
        tuple(failed),
        tuple(nonpositive),
        primary_refinement_failed,
    )


def _candidate_scores(
    exposures: _Prepared,
    target: Tensor,
    search_xy: Tensor,
    fit: _SearchFit,
    batch_size: int,
) -> Tensor:
    scores = []
    tolerance = torch.finfo(target.dtype).eps * len(target)
    for batch in search_xy.split(batch_size):
        design, _ = _columns(exposures, batch, target)
        basis = fit.flux_basis
        projected = basis.mT @ design
        innovation = design - basis @ projected
        if exposures.temporal_basis is not None:
            n = len(batch)
            k = exposures.temporal_basis.shape[1]
            # Each trial adds K signed contrasts plus a positive baseline.
            # Put the baseline last so the final triangular equation gives
            # its sign without solving for nuisance contrasts. Normalize
            # before rank testing using the original, pre-projection norms.
            scale = torch.linalg.vector_norm(design, dim=0)
            normalized = innovation / torch.where(scale > 0, scale, 1)
            blocks = torch.cat(
                (normalized[:, n:].reshape(len(target), n, k), normalized[:, :n, None]),
                dim=2,
            ).transpose(0, 1)
            if len(target) < k + 1:
                scores.append(target.new_zeros(n))
                continue
            q, r = torch.linalg.qr(blocks, mode="reduced")
            informative = torch.linalg.svdvals(r)[:, -1] > tolerance
            projection = fit.residual @ q
            positive = projection[:, -1] * r[:, -1, -1] > 0
            if not exposures.allow_negative_visits or basis.shape[1]:
                # Exclude infeasible blends before limiting the seed count.
                identity = torch.eye(k + 1, device=r.device, dtype=r.dtype)
                safe_r = torch.where(informative[:, None, None], r, identity)
                trial = torch.linalg.solve_triangular(
                    safe_r, projection[..., None], upper=True
                ).squeeze(-1)
                norms = torch.cat((scale[n:].reshape(n, k), scale[:n, None]), 1)
                trial = trial / torch.where(norms > 0, norms, 1)
                positive = positive & _physical_trial(
                    exposures, trial.roll(1, dims=-1), 1
                )
                if basis.shape[1]:
                    light = projected[:, :n] * trial[:, -1]
                    light = light + (
                        projected[:, n:].unflatten(1, (n, k)) * trial[:, :-1]
                    ).sum(-1)
                    positive = positive & _retained_flux_valid(exposures, fit, light)
            gain = projection.square().sum(dim=1)
            scores.append(torch.where(informative & positive, gain, 0))
            continue
        norm = torch.linalg.vector_norm(innovation, dim=0)
        informative = norm > tolerance * torch.linalg.vector_norm(design, dim=0)
        safe_norm = torch.where(informative, norm, 1)
        snr = (fit.residual @ innovation / safe_norm).clamp_min(0)
        if basis.shape[1]:
            keep = _retained_flux_valid(exposures, fit, projected * (snr / safe_norm))
            snr = torch.where(keep, snr, 0)
        scores.append(torch.where(informative, snr.square(), 0))
    return torch.cat(scores)


def _topology_trials(
    profile: CrowdedFieldProfile,
    search_xy: Tensor,
    lower: Tensor,
    upper: Tensor,
    max_sources: int,
    max_trial_seeds: int,
    refine_positions: bool,
) -> Iterable[tuple[_TopologyMove, Tensor]]:
    positions = profile.positions_xy
    for index, parent in enumerate(positions):
        others = torch.cat((positions[:index], positions[index + 1 :]))
        yield "remove", others
        if len(positions) == max_sources:
            continue
        mirror = 2 * parent - search_xy
        distances = (search_xy - parent).square().sum(dim=-1)
        possible = ((mirror >= lower) & (mirror <= upper)).all(dim=-1)
        candidates = torch.argsort(
            distances.masked_fill(~possible | (distances == 0), torch.inf), stable=True
        )
        for trial in candidates[:max_trial_seeds]:
            if not bool(possible[trial] & (distances[trial] > 0)):
                break
            opposite = mirror[trial]
            if not refine_positions:
                opposite = search_xy[
                    (search_xy - opposite).square().sum(dim=-1).argmin()
                ]
            yield "split", torch.cat((others, search_xy[trial][None], opposite[None]))

    for first, second in combinations(range(len(positions)), 2):
        flux = profile.flux[[first, second]]
        weights = flux / flux.max()
        center = (weights @ positions[[first, second]]) / weights.sum()
        if not refine_positions:
            center = search_xy[(search_xy - center).square().sum(dim=-1).argmin()]
        yield (
            "merge",
            torch.cat(
                (
                    positions[:first],
                    center[None],
                    positions[first + 1 : second],
                    positions[second + 1 :],
                )
            ),
        )


@torch.no_grad()
def fit_crowded_field(
    exposures: Sequence[CrowdedFieldExposure],
    search_xy: Tensor,
    *,
    min_delta_chi2: float,
    max_sources: int,
    candidate_batch_size: int = 32,
    max_trial_seeds: int = 4,
    max_refinement_steps: int = 30,
    max_topology_steps: int = 0,
    unresolved_xy: Tensor | None = None,
    unresolved_variance: Tensor | None = None,
    source_chunk_size: int = 256,
    covariance_factors: Sequence[Tensor] | None = None,
    temporal_basis: Tensor | None = None,
    allow_negative_visits: bool = False,
) -> CrowdedFieldFit:
    """Discover and jointly fit point sources across calibrated native patches.

    ``search_xy`` is a nonempty geometry-only bank of reference (x,y) trial
    positions, normally a subpixel grid covering the patch. Its coordinate-wise
    bounds constrain continuous refinement. Start from the background-only
    model, project each whitened template off the nuisance background and
    existing source-flux columns, and score the positive residual correlation.
    Refine the best ``max_trial_seeds`` additions above ``min_delta_chi2``,
    accepting the positive-flux joint fit with the largest qualifying drop in
    chi-square. ``max_refinement_steps=0`` restricts positions to the bank.

    With ``temporal_basis[E,K]``, every trial source also has K independent,
    signed coefficients multiplying the supplied visit functions. The
    search scores the joint gain after projecting out the current scene.
    Centroid and topology updates refit every coefficient. Baseline fluxes
    must be positive. By default reject trials whose unconstrained solution
    gives negative flux at a sampled visit. This is a feasibility check,
    not a constrained fit. It may reject faint sources or transients. Set
    ``allow_negative_visits=True`` to permit signed visit fluxes. Neither
    option constrains the light curve between observations.
    The result's ``flux_mode_coefficients`` is flattened in source-major
    order, or ``None`` for an empty catalogue. Use a finite, full-rank
    basis independent of the constant, with one row per physical exposure.
    Calibrate a separate search threshold for the extra degrees of freedom.

    ``max_topology_steps`` optionally refines the greedy catalogue through
    splits, merges and removals with all fluxes and backgrounds reprofiled.
    Each step accepts the best strict decrease in ``chi2 + min_delta_chi2 *
    N`` over its trials. A split tries the nearest eligible bank seeds and
    their reflections about the parent, up to ``max_trial_seeds``. A merge
    starts at the flux-weighted position of its parents. With refinement
    disabled, off-bank split and merge seeds snap to the nearest bank point.
    The total source count remains bounded by ``max_sources``.

    This greedy search fits one overlapping group per call. Template batches
    bound memory, while each count increase scans the full supplied grid.
    Trial coverage, PSF calibration and the threshold control completeness and
    false positives. The threshold is a training objective improvement. Its
    value is uncalibrated as a global false-alarm probability after searching
    over positions and refitting. Validate it on independent patches matched to
    the intended application. The search is discrete and returns detached
    tensors. Use :func:`profile_crowded_field` for differentiable fixed-topology
    fits or a separate response calibration.

    Optional ``unresolved_xy[N,2]``, ``unresolved_variance[N]`` and
    ``source_chunk_size`` follow :func:`profile_crowded_field`. The shared
    unresolved population enters the search, all refits and topology changes
    through one fixed covariance per patch. Calibrate it independently of
    the targets and use the same model in the null searches. Supply
    ``covariance_factors`` as in :func:`profile_crowded_field` to add
    calibrated native correlations, alone or with the unresolved population.
    """
    if not math.isfinite(min_delta_chi2) or min_delta_chi2 <= 0:
        raise ValueError("min_delta_chi2 must be finite and positive")
    for name, value, minimum in (
        ("max_sources", max_sources, 0),
        ("candidate_batch_size", candidate_batch_size, 1),
        ("max_trial_seeds", max_trial_seeds, 1),
        ("max_refinement_steps", max_refinement_steps, 0),
        ("max_topology_steps", max_topology_steps, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    prepared, target = _prepare_scene(
        exposures,
        search_xy,
        unresolved_xy,
        unresolved_variance,
        source_chunk_size,
        covariance_factors,
    )
    if len(search_xy) == 0:
        raise ValueError("search_xy must contain at least one trial position")
    if type(allow_negative_visits) is not bool:
        raise ValueError("allow_negative_visits must be boolean")
    if temporal_basis is not None:
        if (
            temporal_basis.ndim != 2
            or temporal_basis.shape[0] != len(exposures)
            or temporal_basis.shape[1] < 1
            or temporal_basis.dtype != target.dtype
            or temporal_basis.device != target.device
            or not bool(torch.isfinite(temporal_basis).all())
        ):
            raise ValueError("expected finite matching temporal_basis[E,K] with K > 0")
        augmented = torch.cat((target.new_ones((len(exposures), 1)), temporal_basis), 1)
        if _factor_design(augmented, 0) is None:
            raise ValueError("rank-deficient temporal basis including the constant")
        # The unresolved population has its own, fixed covariance model.
        prepared = replace(
            prepared,
            temporal_basis=temporal_basis,
            allow_negative_visits=allow_negative_visits,
        )
    lower, upper = search_xy.amin(dim=0), search_xy.amax(dim=0)
    empty_positions = search_xy.new_empty((0, 2))
    blank_design, blank_means = _columns(prepared, empty_positions, target)
    blank = _profile(
        prepared, empty_positions, target.new_empty(0), blank_means, target
    )
    fit = _SearchFit(blank, blank_design, target, target.new_empty((0, 0)))
    accepted = []
    stop_reason: _SearchStop = "source_limit"
    for _ in range(max_sources):
        scores = _candidate_scores(
            prepared, target, search_xy, fit, candidate_batch_size
        )
        indices = torch.argsort(scores, descending=True, stable=True)[:max_trial_seeds]
        eligible = indices[scores[indices] >= min_delta_chi2]
        if len(eligible) == 0:
            stop_reason = "threshold"
            break
        best = None
        for seed in search_xy[eligible]:
            initial = torch.cat((fit.profile.positions_xy, seed[None]))
            trial = _refine(
                prepared, target, initial, lower, upper, max_refinement_steps
            )
            if trial is not None and (
                best is None or bool(trial.profile.chi2 < best.profile.chi2)
            ):
                best = trial
        if best is None or bool(fit.profile.chi2 - best.profile.chi2 < min_delta_chi2):
            stop_reason = "no_improvement"
            break
        accepted.append(fit.profile.chi2 - best.profile.chi2)
        fit = best
    moves: list[_TopologyMove] = []
    for _ in range(max_topology_steps):
        proposals = _topology_trials(
            fit.profile,
            search_xy,
            lower,
            upper,
            max_sources,
            max_trial_seeds,
            max_refinement_steps > 0,
        )
        best_move = None
        best_gain = target.new_zeros(())
        for move, initial in proposals:
            trial = _refine(
                prepared, target, initial, lower, upper, max_refinement_steps
            )
            if trial is None:
                continue
            count_drop = len(fit.profile.positions_xy) - len(initial)
            gain = (fit.profile.chi2 - trial.profile.chi2) + min_delta_chi2 * count_drop
            if bool(gain > best_gain):
                best_gain = gain
                best_move = move, trial
        if best_move is None:
            stop_reason = "topology_stable"
            break
        move, fit = best_move
        moves.append(move)
        stop_reason = "topology_limit"
    return CrowdedFieldFit(
        positions_xy=fit.profile.positions_xy,
        flux=fit.profile.flux,
        background=fit.profile.background,
        background_coefficients=fit.profile.background_coefficients,
        flux_mode_coefficients=fit.profile.flux_mode_coefficients,
        chi2=fit.profile.chi2,
        accepted_delta_chi2=torch.stack(accepted) if accepted else target.new_empty(0),
        stop_reason=stop_reason,
        topology_moves=tuple(moves),
    )


_EPSF = TypeVar("_EPSF", SplinePixelResponse, BilinearSplinePixelResponse)


@dataclass(frozen=True)
class CrowdedEPSFField(Generic[_EPSF]):
    """Supply fixed exposures for each trial shared spline response.

    `exposures` binds the response to a field's native stamps, geometry and
    known calibration. Keep those bindings fixed between evaluations. An
    exposure can wrap the spline with a known scale in its delivered units.
    `search_xy` is a grid of positions covering the field, in reference (x,y)
    units. Fields must use disjoint measurements in the likelihood.
    """

    exposures: Callable[[_EPSF], Sequence[CrowdedFieldExposure]]
    search_xy: Tensor


@dataclass(frozen=True)
class CrowdedEPSFFit(Generic[_EPSF]):
    """Calibrated shared ePSF and jointly refined scene for each field.

    `discoveries` records the catalogues obtained with the initial response.
    `fields` contains the final profiles in input order. With rediscovery
    enabled, the final catalogue can differ from the initial discovery.
    `chi2` and `initial_chi2` are summed over the training pixels. Evaluate
    these fits with independent pixels and absolute calibration evidence.
    """

    response: _EPSF
    fields: tuple[CrowdedFieldProfile, ...]
    discoveries: tuple[CrowdedFieldFit, ...]
    initial_chi2: Tensor
    chi2: Tensor


def fit_crowded_epsf(
    fields: Sequence[CrowdedEPSFField[_EPSF]],
    initial_response: _EPSF,
    *,
    min_delta_chi2: float,
    max_sources: int,
    max_calibration_steps: int = 60,
    rediscovery_rounds: int = 0,
    max_topology_steps: int = 0,
    stationary_fit: CrowdedEPSFFit[SplinePixelResponse] | None = None,
    spatial_regularization: float = 0.0,
) -> CrowdedEPSFFit[_EPSF]:
    """Learn a stationary or bilinear detector-frame ePSF from overlapping stars.

    Discover each field's sources in its native pixels. On those source
    lists, optimize the shared spline and all reference centroids using
    Gaussian variable projection of the fluxes and backgrounds. Hold the
    mass sum and intrinsic centroid of each spline fixed as calibration conventions.
    Initially zero masses fix the available basis support. Trial fits must
    have positive source fluxes and full-rank flux designs. Return the best
    finite fit evaluated within the local optimization budget.

    Does not require isolated stars, positions or flux standards as inputs.
    The result depends on the initial response, supplied support and the
    point-source assumption. By default, discover the catalogue once.
    With `rediscovery_rounds` enabled, search the pixels again with the
    calibrated response and accept changes that improve chi-square plus
    `min_delta_chi2` per source. Calibration then refines that catalogue.
    `max_topology_steps` enables bounded split, merge, and removal proposals
    in each discovery pass.

    For bilinear calibration, `stationary_fit` can supply a previous stationary
    fit on the same fields in the same order. Copy its fitted mass into all
    four corners and reprofile the supplied pixels at its fitted centroids.
    This skips a new discovery pass and retains the stationary discovery
    records. The two responses must have matching spline grids. With zero
    calibration steps, return the embedded stationary fit.
    `spatial_regularization` adds its value times the sum of squared mass
    differences from the mean corner response to the training chi-square.
    It shrinks the differences among the corners while allowing their common
    shape to change. Returned chi-square values report the data term alone.
    Fixed independent variances and known geometry are required.
    A varying PSF requires training fields that constrain the corner responses.
    """
    if not fields:
        raise ValueError("at least one calibration field is required")
    if type(max_calibration_steps) is not int or max_calibration_steps < 0:
        raise ValueError("max_calibration_steps must be a nonnegative integer")
    if type(rediscovery_rounds) is not int or rediscovery_rounds < 0:
        raise ValueError("rediscovery_rounds must be a nonnegative integer")
    if not math.isfinite(spatial_regularization) or spatial_regularization < 0:
        raise ValueError("spatial_regularization must be finite and nonnegative")
    if (stationary_fit is not None or spatial_regularization) and not isinstance(
        initial_response, BilinearSplinePixelResponse
    ):
        raise ValueError(
            "stationary_fit and spatial_regularization require a bilinear PSF"
        )
    initial = replace(
        initial_response,
        mass_yx=initial_response.mass_yx.detach(),
        center_on_mass=True,
    )

    def discover(response: _EPSF) -> tuple[CrowdedFieldFit, ...]:
        return tuple(
            fit_crowded_field(
                group.exposures(response),
                group.search_xy,
                min_delta_chi2=min_delta_chi2,
                max_sources=max_sources,
                max_topology_steps=max_topology_steps,
            )
            for group in fields
        )

    if stationary_fit is None:
        discoveries = discover(initial)
        scenes: tuple[CrowdedFieldProfile, ...] = discoveries
    else:
        mass = stationary_fit.response.mass_yx
        if (
            initial.mass_yx.shape[-2:] != mass.shape
            or initial.mass_yx.dtype != mass.dtype
            or initial.mass_yx.device != mass.device
            or initial.oversampling != stationary_fit.response.oversampling
            or not stationary_fit.response.center_on_mass
        ):
            raise ValueError("stationary_fit must use a matching, centred spline grid")
        if len(stationary_fit.fields) != len(fields) or len(
            stationary_fit.discoveries
        ) != len(fields):
            raise ValueError(
                "stationary_fit must match the calibration fields in order"
            )
        initial = replace(initial, mass_yx=mass.detach().expand_as(initial.mass_yx))
        discoveries = stationary_fit.discoveries
        with torch.no_grad():
            scenes = tuple(
                profile_crowded_field(
                    group.exposures(initial), scene.positions_xy.detach()
                )
                for group, scene in zip(fields, stationary_fit.fields, strict=True)
            )
        for group, scene in zip(fields, scenes, strict=True):
            if not bool((scene.flux > 0).all()):
                raise ValueError(
                    "stationary_fit must give positive fluxes on the supplied fields"
                )
            lower, upper = group.search_xy.amin(dim=0), group.search_xy.amax(dim=0)
            if not bool(
                ((scene.positions_xy >= lower) & (scene.positions_xy <= upper)).all()
            ):
                raise ValueError(
                    "stationary_fit centroids must be within the calibration search bounds"
                )

    if not any(item.flux.numel() for item in scenes):
        raise ValueError("no point source was discovered to calibrate the PSF")
    initial_chi2 = torch.stack([item.chi2 for item in scenes]).sum()
    if max_calibration_steps == 0:
        return CrowdedEPSFFit(initial, scenes, discoveries, initial_chi2, initial_chi2)

    response, fits, chi2 = _calibrate_fixed_epsf(
        fields, initial, scenes, max_calibration_steps, spatial_regularization
    )
    for _ in range(rediscovery_rounds):
        candidates = discover(response)
        improved = [
            bool(
                candidate.chi2 + min_delta_chi2 * candidate.flux.numel()
                < current.chi2 + min_delta_chi2 * current.flux.numel()
            )
            for current, candidate in zip(fits, candidates, strict=True)
        ]
        if not any(improved):
            break
        updated = tuple(
            candidate if accept else current
            for current, candidate, accept in zip(
                fits, candidates, improved, strict=True
            )
        )
        if not any(item.flux.numel() for item in updated):
            break
        response, fits, chi2 = _calibrate_fixed_epsf(
            fields, response, updated, max_calibration_steps, spatial_regularization
        )
    return CrowdedEPSFFit(response, fits, discoveries, initial_chi2, chi2)


def _calibrate_fixed_epsf(
    fields: Sequence[CrowdedEPSFField[_EPSF]],
    initial: _EPSF,
    scenes: tuple[CrowdedFieldProfile, ...],
    max_steps: int,
    spatial_regularization: float,
) -> tuple[_EPSF, tuple[CrowdedFieldProfile, ...], Tensor]:
    def score(chi2: Tensor, mass: Tensor) -> Tensor:
        if spatial_regularization == 0:
            return chi2
        centered = mass - mass.mean(dim=(0, 1), keepdim=True)
        return chi2 + spatial_regularization * centered.square().sum()

    initial_chi2 = torch.stack([item.chi2 for item in scenes]).sum()
    best = initial, scenes, initial_chi2
    best_score = score(initial_chi2, initial.mass_yx)
    if not bool(torch.isfinite(best_score)):
        raise ValueError("initial calibration objective is not finite")
    total = initial.mass_yx.sum(dim=(-2, -1), keepdim=True)
    support = initial.mass_yx > 0
    logits = initial.mass_yx[support].log().requires_grad_()
    positions = [item.positions_xy.detach().clone().requires_grad_() for item in scenes]
    bounds = [
        (group.search_xy.amin(dim=0), group.search_xy.amax(dim=0)) for group in fields
    ]
    parameters = [logits, *positions]
    eps = torch.finfo(logits.dtype).eps
    optimizer = torch.optim.LBFGS(
        parameters,
        max_iter=max_steps,
        tolerance_grad=eps**0.75,
        tolerance_change=eps**2,
        line_search_fn="strong_wolfe",
    )
    scale = best_score.clamp_min(1)

    def objective() -> Tensor:
        nonlocal best, best_score
        optimizer.zero_grad()
        log_mass = torch.full_like(initial.mass_yx, -torch.inf).masked_scatter(
            support, logits
        )
        mass = total * log_mass.flatten(-2).softmax(-1).reshape_as(log_mass)
        if not bool(torch.isfinite(mass).all()):
            return scale.new_tensor(2)
        trial = replace(initial, mass_yx=mass)
        fits = []
        for group, xy, (lower, upper) in zip(fields, positions, bounds, strict=True):
            at = xy.clamp(lower, upper)
            prepared, target = _prepare(group.exposures(trial), at)
            design, means = _columns(prepared, at, target)
            solution = _linear_fit(design.detach(), target, prepared.nuisance_count)
            if solution is None or not bool((solution[0] > 0).all()):
                return scale.new_tensor(2)
            flux = solution[0]
            fits.append(_profile(prepared, at, flux, means, target - design @ flux))
        chi2 = torch.stack([item.chi2 for item in fits]).sum()
        objective_score = score(chi2, mass)
        loss = objective_score / scale
        if not bool(torch.isfinite(loss)):
            return scale.new_tensor(2)
        loss.backward()
        if bool(objective_score.detach() < best_score):
            best_score = objective_score.detach()
            state = tuple(
                CrowdedFieldProfile(
                    item.positions_xy.detach(),
                    item.flux.detach(),
                    item.background.detach(),
                    item.chi2.detach(),
                    background_coefficients=(
                        None
                        if item.background_coefficients is None
                        else item.background_coefficients.detach()
                    ),
                )
                for item in fits
            )
            best = (
                replace(initial, mass_yx=mass.detach()),
                state,
                chi2.detach(),
            )
        return loss.detach()

    with torch.enable_grad():
        optimizer.step(objective)
    return best


@dataclass(frozen=True)
class CrowdedVisitField:
    """Independent calibration stamp with fixed detector coordinates and fluxes.

    The baseline fluxes include all sources with appreciable signal in the
    stamp. They share one passband and flux convention across the visit.
    ``source_xy`` contains the absolute native pixel centroids before the
    visit pointing correction.
    """

    stamp: NativePixelStamp
    source_xy: Tensor
    flux: Tensor


@dataclass(frozen=True)
class CrowdedVisitEPSFFit:
    """Shared visit calibration from fixed source scenes.

    Add ``shift_xy`` in native pixels to mapped source centres and multiply
    their fluxes by ``gain``. The fitted backgrounds apply to the calibration
    stamps in order. ``initial_chi2`` profiles gain and backgrounds at the
    supplied ePSF and zero shift. Both scores exclude the shape penalty.
    """

    response: SplinePixelResponse
    shift_xy: Tensor
    gain: Tensor
    background: Tensor
    chi2: Tensor
    initial_chi2: Tensor


def fit_visit_epsf(
    fields: Sequence[CrowdedVisitField],
    initial_response: SplinePixelResponse,
    *,
    max_shift_px: float,
    fit_shape: bool = False,
    shape_regularization: float = 0.0,
    max_steps: int = 60,
) -> CrowdedVisitEPSFFit:
    """Calibrate one exposure's shift, flux scale and optional ePSF update.

    Use disjoint native calibration stamps with independent Gaussian
    variances and fixed reference scenes. Minimize pixel chi-square after
    profiling a common nonnegative gain and a constant background per stamp.
    The shift bound applies separately to each detector axis. When fitting
    shape, preserve the initial spline support and total mass, maintain zero
    continuous photocentre, and penalize the squared difference from the
    initial masses by ``shape_regularization``. Return the best finite
    candidate under that objective within the local optimization budget.
    Predicted pixels remain conditional on the supplied source scenes.
    """
    if not fields:
        raise ValueError("at least one visit calibration stamp is required")
    if not (math.isfinite(max_shift_px) and max_shift_px > 0):
        raise ValueError("max_shift_px must be finite and positive")
    if not math.isfinite(shape_regularization) or shape_regularization < 0:
        raise ValueError("shape_regularization must be finite and nonnegative")
    if shape_regularization and not fit_shape:
        raise ValueError("shape_regularization requires fitting the PSF shape")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if not initial_response.center_on_mass:
        raise ValueError("visit calibration requires a centred spline response")

    mass = initial_response.mass_yx.detach()
    seed = replace(initial_response, mass_yx=mass)
    designs, centroids, fluxes = [], [], []
    for field in fields:
        xy, flux = field.source_xy.detach(), field.flux.detach()
        if (
            xy.ndim != 2
            or xy.shape[1] != 2
            or flux.shape != (len(xy),)
            or flux.dtype != mass.dtype
            or flux.device != mass.device
            or xy.dtype != mass.dtype
            or xy.device != mass.device
            or not bool((torch.isfinite(flux) & (flux >= 0)).all())
        ):
            raise ValueError(
                "source positions and finite nonnegative fluxes must match the spline"
            )
        with torch.no_grad():
            rows, _ = _prepare([CrowdedFieldExposure(field.stamp, seed)], xy)
        designs.append(rows.items[0])
        centroids.append(xy)
        fluxes.append(flux)
    target = torch.cat([row.target for row in designs])

    def profile(response, shift):
        templates, means = [], []
        for row, xy, flux in zip(designs, centroids, fluxes, strict=True):
            trial = replace(row, response=response)
            design, mean = trial.columns(xy + shift)
            templates.append(design @ flux)
            means.append(mean @ flux)
        signal = torch.cat(templates)
        with torch.no_grad():
            norm = signal.square().sum()
            if not bool(torch.isfinite(norm) & (norm > 0)):
                return None
            gain = (target @ signal).clamp_min(0) / norm
            background = torch.stack(
                [row.data_mean for row in designs]
            ) - gain * torch.stack(means)
        return gain, background, (target - gain * signal).square().sum()

    origin = mass.new_zeros(2)
    initial = profile(seed, origin)
    if initial is None:
        raise ValueError("visit calibration has no identifiable flux template")
    gain, background, chi2 = initial
    if not bool(torch.isfinite(chi2) & torch.isfinite(background).all()):
        raise ValueError("initial visit calibration objective is not finite")
    best = CrowdedVisitEPSFFit(seed, origin, gain, background, chi2, chi2)
    best_score = chi2
    if max_steps:
        unconstrained_shift = origin.clone().requires_grad_()
        parameters = [unconstrained_shift]
        logits = None
        if fit_shape:
            support = mass > 0
            logits = mass[support].log().requires_grad_()
            total = mass.sum()
            parameters.append(logits)
        eps = torch.finfo(mass.dtype).eps
        optimizer = torch.optim.LBFGS(
            parameters,
            max_iter=max_steps,
            tolerance_grad=eps**0.75,
            tolerance_change=eps**2,
            line_search_fn="strong_wolfe",
        )
        scale = chi2.clamp_min(1)

        def objective():
            nonlocal best, best_score
            optimizer.zero_grad()
            shift = max_shift_px * unconstrained_shift.tanh()
            response = seed
            if logits is not None:
                weights = total * logits.softmax(0)
                if not bool(torch.isfinite(weights).all()):
                    return scale.new_tensor(2)
                response = replace(
                    seed,
                    mass_yx=torch.zeros_like(mass).masked_scatter(support, weights),
                )
            fitted = profile(response, shift)
            if fitted is None:
                return scale.new_tensor(2)
            g, bkg, trial_chi2 = fitted
            score = (
                trial_chi2
                + shape_regularization * (response.mass_yx - mass).square().sum()
            )
            loss = score / scale
            if not bool(torch.isfinite(loss) & torch.isfinite(bkg).all() & (g > 0)):
                return scale.new_tensor(2)
            loss.backward()
            if bool(score.detach() < best_score):
                best_score = score.detach()
                best = CrowdedVisitEPSFFit(
                    replace(response, mass_yx=response.mass_yx.detach()),
                    shift.detach(),
                    g,
                    bkg,
                    trial_chi2.detach(),
                    chi2,
                )
            return loss.detach()

        with torch.enable_grad():
            optimizer.step(objective)
    if not bool(best.gain > 0):
        raise ValueError("visit calibration requires a positive gain")
    return best


__all__ = [
    "CrowdedEPSFField",
    "CrowdedEPSFFit",
    "CrowdedFieldExposure",
    "CrowdedFieldFit",
    "CrowdedFieldProfile",
    "CrowdedVisitEPSFFit",
    "CrowdedVisitField",
    "fit_crowded_epsf",
    "fit_crowded_field",
    "fit_visit_epsf",
    "profile_crowded_field",
    "surface_brightness_fluctuation_nll",
]
