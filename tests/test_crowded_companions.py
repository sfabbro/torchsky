"""Nested native photometry preserves the one-source fit on rejected trials."""

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from torchsky.catalogs import (
    CrowdedFieldExposure,
    crowded,
    fit_crowded_companions,
    profile_crowded_field,
)
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp


def _scene(companion_flux=45.0):
    centers = torch.tensor([[4.13, 4.38], [6.06, 4.71]], dtype=torch.float64)
    flux = centers.new_tensor([290, companion_flux])
    axis = torch.arange(11, dtype=centers.dtype)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x, y), dim=-1)
    visits = []
    for index, (shift, sigma) in enumerate(
        (((0.0, 0.0), (0.88, 0.76)), ((0.31, -0.43), (0.75, 0.96)))
    ):
        dither = centers.new_tensor(shift)
        width = centers.new_tensor(sigma)
        delta = grid.numpy()[..., None, :] - (centers + dither).numpy()
        fractions = ndtr((delta + 0.5) / sigma) - ndtr((delta - 0.5) / sigma)
        image = fractions.prod(-1) @ flux.numpy() + 6 + (1 + index) * x.numpy() / 8
        variance = 0.5 + (x + 2 * y) / 60
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[4 + index, 4] = False
        image[~mask] = np.nan
        variance[~mask] = torch.nan
        background = grid.new_zeros((*x.shape, 2))
        background[..., index] = x
        stamp = NativePixelStamp(torch.from_numpy(image), variance, grid, mask)
        visits.append(
            CrowdedFieldExposure(
                stamp,
                GaussianPixelResponse(width),
                lambda xy, dither=dither: xy + dither,
                background_templates=background,
            )
        )
    return visits, centers, flux


def test_rank_failed_candidate_keeps_primary_and_later_companion():
    visits, xy, flux = _scene()
    result = fit_crowded_companions(visits, xy[0], xy, max_primary_shift=0)
    assert isinstance(result, crowded.CrowdedCompanionFit)
    assert result.failed_candidates == (0,)
    assert result.nonpositive_candidates == ()
    assert result.companion_index == 1
    assert result.primary is not None
    assert result.pair is not None
    expected = profile_crowded_field(visits, xy[:1])
    blank = profile_crowded_field(visits, xy[:0])
    torch.testing.assert_close(result.primary.flux, expected.flux)
    torch.testing.assert_close(result.primary_delta_chi2, blank.chi2 - expected.chi2)
    torch.testing.assert_close(result.companion_delta_chi2, expected.chi2)
    torch.testing.assert_close(result.pair.flux, flux)
    torch.testing.assert_close(result.pair.positions_xy, xy)


def test_nonpositive_candidate_is_separate_from_a_failed_fit():
    visits, xy, _ = _scene(companion_flux=-20)
    result = fit_crowded_companions(visits, xy[0], xy, max_primary_shift=0)
    assert result.primary is not None
    assert result.pair is None
    assert result.failed_candidates == (0,)
    assert result.nonpositive_candidates == (1,)
    assert result.companion_index is None
    assert result.companion_delta_chi2 == 0


def test_same_centroid_box_applies_to_single_and_pair():
    visits, xy, flux = _scene()
    seed = xy[0] + xy.new_tensor([0.13, -0.12])
    fit = fit_crowded_companions(visits, seed, xy[1:], max_primary_shift=0.2)
    assert fit.primary is not None and fit.pair is not None
    assert bool(
        (
            (seed - 0.2 <= fit.primary.positions_xy)
            & (fit.primary.positions_xy <= seed + 0.2)
        ).all()
    )
    torch.testing.assert_close(fit.pair.positions_xy, xy, atol=3e-6, rtol=0)
    torch.testing.assert_close(fit.pair.flux, flux, atol=3e-4, rtol=0)
    assert fit.primary.chi2 < profile_crowded_field(visits, seed[None]).chi2


def test_pair_numerical_failure_preserves_primary(monkeypatch):
    visits, xy, _ = _scene()
    original = crowded._refine_primary

    def refine(prepared, target, fit, *args):
        if len(fit.profile.positions_xy) == 2:
            raise torch.linalg.LinAlgError("candidate numerical failure")
        return original(prepared, target, fit, *args)

    monkeypatch.setattr(crowded, "_refine_primary", refine)
    result = fit_crowded_companions(visits, xy[0], xy[1:], max_primary_shift=0.2)
    assert result.primary is not None
    assert result.pair is None
    assert result.failed_candidates == (0,)
    assert result.primary_delta_chi2 > 0


def test_primary_refinement_failure_uses_valid_fixed_fit(monkeypatch):
    visits, xy, _ = _scene()

    def refine(*args):
        raise torch.linalg.LinAlgError("centroid numerical failure")

    monkeypatch.setattr(crowded, "_refine_primary", refine)
    result = fit_crowded_companions(visits, xy[0], xy[:0], max_primary_shift=0.2)
    assert result.primary is not None
    assert result.primary_refinement_failed
    torch.testing.assert_close(result.primary.positions_xy, xy[:1])
    assert result.primary_delta_chi2 > 0


def test_invalid_response_is_not_a_candidate_fit_failure():
    visits, xy, _ = _scene()
    broken = CrowdedFieldExposure(
        visits[0].stamp, lambda offset: -torch.ones_like(offset[..., 0])
    )
    with pytest.raises(ValueError, match="nonnegative pixel fractions"):
        fit_crowded_companions([broken], xy[0], xy[1:], max_primary_shift=0)


def test_no_identified_primary_does_not_replace_it_with_a_companion():
    visits, xy, _ = _scene()
    constant = CrowdedFieldExposure(
        NativePixelStamp(
            torch.ones_like(visits[0].stamp.data),
            torch.ones_like(visits[0].stamp.variance),
            visits[0].stamp.pixel_xy,
        ),
        visits[0].response,
    )
    result = fit_crowded_companions([constant], xy[0], xy[1:], max_primary_shift=0.2)
    assert result.primary is None and result.pair is None
    assert result.primary_delta_chi2 == result.companion_delta_chi2 == 0
    assert not result.failed_candidates
