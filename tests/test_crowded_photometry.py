"""Joint detector-pixel discovery and profiled blend photometry contracts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from torchsky.catalogs import (
    CrowdedEPSFField,
    CrowdedFieldExposure,
    CrowdedVisitField,
    fit_crowded_epsf,
    fit_crowded_field,
    fit_visit_epsf,
    profile_crowded_field,
)
from torchsky.map.operators.epsf import (
    BilinearSplinePixelResponse,
    GaussianPixelResponse,
    NativePixelStamp,
    SplinePixelResponse,
    native_pixel_stamp,
)


def _fixture():
    positions = torch.tensor([[4.31, 4.42], [5.58, 5.15]], dtype=torch.float64)
    flux = positions.new_tensor([380.0, 215.0])
    backgrounds = positions.new_tensor([5.0, -3.0, 2.4])
    exposures = []
    for index, (angle, shift, widths, throughput) in enumerate(
        [
            (0.0, [0.0, 0.0], [0.82, 0.91], 1.0),
            (0.29, [1.91, -1.05], [0.69, 0.94], 0.71),
            (-0.40, [-1.32, 2.30], [0.88, 0.76], 1.23),
        ]
    ):
        shape = (11, 12)
        yy, xx = np.indices(shape, dtype=float)
        xy = np.stack((xx, yy), axis=-1)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        native = positions.numpy() @ rotation.T + np.asarray(shift)
        offsets = xy[..., None, :] - native
        upper = ndtr((offsets + 0.5) / widths)
        lower = ndtr((offsets - 0.5) / widths)
        data = torch.from_numpy(
            throughput * ((upper - lower).prod(axis=-1) @ flux.numpy())
            + float(backgrounds[index])
        )
        variance = torch.from_numpy(0.4 + (xx + yy + index) * 0.07)
        # A different core pixel is unavailable in each exposure.
        mask = torch.ones(shape, dtype=torch.bool)
        mask[4 + index, 4] = False
        data[~mask] = torch.nan
        variance[~mask] = torch.nan
        stamp = native_pixel_stamp(
            data,
            variance,
            x_slice=slice(0, shape[1]),
            y_slice=slice(0, shape[0]),
            mask=mask,
        )

        def transform(
            reference, r=positions.new_tensor(rotation), t=positions.new_tensor(shift)
        ):
            return reference @ r.mT + t

        def response(offset, sigma=positions.new_tensor(widths), gain=throughput):
            return gain * GaussianPixelResponse(sigma)(offset)

        exposures.append(CrowdedFieldExposure(stamp, response, transform))
    return exposures, positions, flux, backgrounds


def _grid(dtype):
    axis = torch.arange(1, 9.1, 0.5, dtype=dtype)
    return torch.cartesian_prod(axis, axis)


def test_discovery_recovers_an_unresolved_pair_from_rolled_native_exposures():
    exposures, positions, flux, backgrounds = _fixture()
    result = fit_crowded_field(
        exposures,
        _grid(positions.dtype),
        min_delta_chi2=18,
        max_sources=4,
        candidate_batch_size=24,
    )
    order = result.positions_xy[:, 0].argsort()
    assert result.stop_reason == "threshold"
    assert result.accepted_delta_chi2.shape == (2,)
    assert bool((result.accepted_delta_chi2 >= 18).all())
    torch.testing.assert_close(result.positions_xy[order], positions, rtol=0, atol=1e-7)
    torch.testing.assert_close(result.flux[order], flux, rtol=0, atol=2e-5)
    torch.testing.assert_close(result.background, backgrounds, rtol=0, atol=2e-7)
    assert result.chi2 < 1e-11
    assert not result.positions_xy.requires_grad


def test_signed_joint_profile_matches_independent_least_squares_and_gradients():
    exposures, positions, _, _ = _fixture()
    positions = (positions + positions.new_tensor([0.1, -0.13])).requires_grad_()
    widths = positions.new_tensor([0.86, 0.9], requires_grad=True)

    def profile(center, sigma):
        trial = [
            replace(exposures[0], response=GaussianPixelResponse(sigma)),
            *exposures[1:],
        ]
        return profile_crowded_field(trial, center)

    result = profile(positions, widths)
    design = []
    target = []
    for index, exposure in enumerate(exposures):
        stamp = exposure.stamp
        mask = stamp.valid_mask
        transform = exposure.reference_to_detector
        assert transform is not None
        offsets = stamp.pixel_xy[mask, :][..., None, :] - transform(positions.detach())
        response = (
            GaussianPixelResponse(widths.detach()) if index == 0 else exposure.response
        )
        nuisance = torch.nn.functional.one_hot(torch.tensor(index), len(exposures))
        background = nuisance.expand(int(mask.sum()), -1)
        std = stamp.variance[mask].sqrt()
        design.append(
            (torch.cat((response(offsets), background), dim=1) / std[:, None]).numpy()
        )
        target.append((stamp.data[mask] / std).numpy())
    coefficients, squared_residual, _, _ = np.linalg.lstsq(
        np.concatenate(design), np.concatenate(target), rcond=None
    )
    torch.testing.assert_close(
        torch.cat((result.flux, result.background)), torch.from_numpy(coefficients)
    )
    torch.testing.assert_close(result.chi2, torch.tensor(squared_residual[0]))
    assert torch.autograd.gradcheck(
        lambda xy, sigma: profile(xy, sigma).chi2, (positions, widths)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_background_only_and_rank_deficiency(dtype):
    stamp = native_pixel_stamp(
        torch.full((5, 6), 5.0, dtype=dtype),
        torch.arange(1, 31, dtype=dtype).reshape(5, 6),
        x_slice=slice(0, 6),
        y_slice=slice(0, 5),
    )
    response = GaussianPixelResponse(stamp.data.new_tensor(0.85))
    exposure = CrowdedFieldExposure(stamp, response)
    result = fit_crowded_field(
        [exposure], _grid(dtype), min_delta_chi2=5, max_sources=3
    )
    assert result.stop_reason == "threshold"
    assert result.positions_xy.shape == (0, 2)
    assert result.flux.numel() == result.accepted_delta_chi2.numel() == 0
    torch.testing.assert_close(result.background, stamp.data.new_tensor([5.0]))
    assert result.chi2 == 0

    duplicate = stamp.data.new_tensor([[1.5, 2.3], [1.5, 2.3]])
    with pytest.raises(ValueError, match="rank-deficient"):
        profile_crowded_field([exposure], duplicate)

    def flat_response(offset):
        return torch.ones_like(offset[..., 0])

    with pytest.raises(ValueError, match="rank-deficient"):
        profile_crowded_field(
            [replace(exposure, response=flat_response)], duplicate[:1]
        )


def test_response_ensemble_profiles_one_scene_with_weighted_backgrounds():
    exposures, centers, _, _ = _fixture()
    single = profile_crowded_field(exposures, centers)
    repeated = profile_crowded_field(
        [
            replace(exposures[0], response_alternatives=(exposures[0].response,)),
            *exposures[1:],
        ],
        centers,
    )
    torch.testing.assert_close(repeated.flux, single.flux)
    torch.testing.assert_close(repeated.background, single.background)
    torch.testing.assert_close(repeated.chi2, single.chi2)

    sigma = centers.new_tensor([1.05, 0.98]).requires_grad_()
    responses = [
        replace(exposures[0], response_alternatives=(GaussianPixelResponse(sigma),)),
        *exposures[1:],
    ]
    result = profile_crowded_field(responses, centers)
    design, target = [], []
    count = len(exposures) + 1
    for e, slots in zip(responses, [(0, 1), (2,), (3,)], strict=True):
        stamp = e.stamp
        xy = stamp.pixel_xy[stamp.valid_mask]
        assert e.reference_to_detector is not None
        offsets = xy[:, None, :] - e.reference_to_detector(centers)
        scale = (len(slots) * stamp.variance[stamp.valid_mask]).rsqrt()
        for response, j in zip(
            (e.response, *e.response_alternatives), slots, strict=True
        ):
            b = np.eye(count)[j] * np.ones((len(xy), 1))
            a = np.column_stack((response(offsets).detach().numpy(), b))
            design.append(a * scale[:, None].numpy())
            target.append((stamp.data[stamp.valid_mask] * scale).numpy())
    coeff, residual, _, _ = np.linalg.lstsq(
        np.concatenate(design), np.concatenate(target), rcond=None
    )
    torch.testing.assert_close(result.flux, centers.new_tensor(coeff[:2]))
    torch.testing.assert_close(
        result.background, centers.new_tensor([coeff[2:4].mean(), *coeff[4:]])
    )
    torch.testing.assert_close(result.chi2, centers.new_tensor(residual[0]))
    assert torch.autograd.gradcheck(
        lambda width: (
            profile_crowded_field(
                [
                    replace(
                        exposures[0],
                        response_alternatives=(GaussianPixelResponse(width),),
                    ),
                    *exposures[1:],
                ],
                centers,
            ).chi2
        ),
        (sigma,),
    )


def test_joint_epsf_learns_from_blends_and_predicts_an_unseen_pixel_phase():
    mass = np.array([[0.035, 0.06, 0.03], [0.22, 0.43, 0.10], [0.045, 0.025, 0.055]])
    knots = np.arange(-1, 2) / 1.0
    mean_xy = np.array([mass.sum(0) @ knots, mass.sum(1) @ knots])
    yy, xx = np.indices((10, 11))
    pixels = np.stack((xx, yy), -1)

    def field(centroids, fluxes):
        centroids = np.asarray(centroids)

        def exposure(dither, angle):
            rotation = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
            native = (centroids - 5) @ rotation.T + 5 + dither
            offsets = pixels[:, :, None, :] - native
            d = offsets[..., None] - knots + mean_xy[None, None, None, :, None]

            def cumulative(x):
                return 0.5 * (
                    np.maximum(x + 1, 0) ** 2
                    - 2 * np.maximum(x, 0) ** 2
                    + np.maximum(x - 1, 0) ** 2
                )

            fraction = cumulative(d + 0.5) - cumulative(d - 0.5)
            profile = np.einsum(
                "...i,ij,...j->...", fraction[..., 1, :], mass, fraction[..., 0, :]
            )
            data = torch.from_numpy(2 + profile @ fluxes)
            stamp = native_pixel_stamp(
                data, torch.ones_like(data), x_slice=slice(0, 11), y_slice=slice(0, 10)
            )

            def transform(xy):
                return (xy - 5) @ xy.new_tensor(rotation).mT + 5 + xy.new_tensor(dither)

            return stamp, transform

        train = [
            exposure(d, a)
            for d, a in [((0.2, 0.0), 0), ((-0.3, 0.38), 0.56), ((0.1, -0.32), 1.47)]
        ]
        return CrowdedEPSFField(
            lambda psf: [
                CrowdedFieldExposure(stamp, psf, transform)
                for stamp, transform in train
            ],
            _grid(torch.float64),
        ), exposure((0.43, 0.24), -0.37)

    group_a, holdout = field([[4.2, 4.4], [5.91, 4.85]], [380, 215])
    group_b, _ = field([[5.3, 3.3], [5.45, 5.08]], [420, 235])
    initial_mass = torch.from_numpy(0.7 * mass + 0.3 * np.fliplr(mass))
    initial = SplinePixelResponse(initial_mass, 1)
    calibrated = fit_crowded_epsf(
        [group_a, group_b],
        initial,
        max_sources=4,
        min_delta_chi2=24,
        max_calibration_steps=90,
        rediscovery_rounds=1,
    )
    assert [len(item.flux) for item in calibrated.fields] == [2, 2]
    assert calibrated.chi2 < calibrated.initial_chi2 * 1e-4
    assert calibrated.response.center_on_mass
    torch.testing.assert_close(calibrated.response.mass_yx.sum(), initial_mass.sum())
    stamp, transform = holdout
    scene = calibrated.fields[0]
    predicted = (
        calibrated.response(
            stamp.pixel_xy[..., None, :] - transform(scene.positions_xy)
        )
        @ scene.flux
        + 2
    )
    torch.testing.assert_close(predicted, stamp.data, rtol=0, atol=0.012)


def test_joint_bilinear_epsf_infers_spatial_change_from_blended_native_pixels():
    dtype = torch.float64
    lower = torch.tensor([0.0, 0.0], dtype=dtype)
    upper = torch.tensor([32.0, 32.0], dtype=dtype)
    knots = np.arange(-1, 2)
    axes = np.array([[0.09, 0.82, 0.09], [0.26, 0.48, 0.26]])
    actual = np.einsum("yi,xj->yxij", axes, axes)
    start = torch.from_numpy(actual.mean(axis=(0, 1)).copy())
    field_model = BilinearSplinePixelResponse(
        start.expand(2, 2, 3, 3).clone(), 1, lower, upper
    )
    origin = np.array([[5.0, 5.0], [27.0, 5.0], [5.0, 27.0], [27.0, 27.0]])
    positions = np.array([[-0.62, -0.21], [0.80, 0.45]])
    flux = np.array([500.0, 260.0])
    groups, withheld = [], []

    def cumulative(x):
        return 0.5 * (
            np.maximum(x + 1, 0) ** 2
            - 2 * np.maximum(x, 0) ** 2
            + np.maximum(x - 1, 0) ** 2
        )

    def make_exposure(xy, phase):
        y0, x0 = xy.astype(int)[::-1] - 4
        yy, xx = np.mgrid[y0 : y0 + 9, x0 : x0 + 9]
        pixel = np.stack((xx, yy), -1)
        centre = positions + xy + phase
        u, v = (centre / 32).T
        weight = np.stack(((1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u), -1)
        mass = (weight @ actual.reshape(4, 9)).reshape(-1, 3, 3)
        delta = (pixel[..., None, :] - centre)[..., None] - knots
        area = cumulative(delta + 0.5) - cumulative(delta - 0.5)
        model = np.einsum(
            "hwni,nij,hwnj,n->hw", area[..., 1, :], mass, area[..., 0, :], flux
        )
        stamp = NativePixelStamp(
            torch.from_numpy(model + 3),
            torch.ones((9, 9), dtype=dtype),
            torch.from_numpy(pixel.astype(float)),
        )

        def transform(local):
            return local + local.new_tensor(xy + phase)

        return stamp, transform

    search = torch.arange(-1.5, 1.6, 0.5, dtype=dtype)
    for xy in origin:
        training = [
            make_exposure(xy, phase)
            for phase in ((0.0, 0.0), (0.30, 0.42), (-0.28, 0.18))
        ]
        groups.append(
            CrowdedEPSFField(
                lambda psf, training=training: [
                    CrowdedFieldExposure(stamp, psf, transform)
                    for stamp, transform in training
                ],
                torch.cartesian_prod(search, search),
            )
        )
        withheld.append(make_exposure(xy, (0.24, -0.31)))

    result = fit_crowded_epsf(
        groups, field_model, min_delta_chi2=20, max_sources=2, max_calibration_steps=110
    )
    assert [len(scene.flux) for scene in result.fields] == [2] * len(groups)
    assert result.chi2 < result.initial_chi2 * 1e-4
    torch.testing.assert_close(
        result.response.mass_yx.sum(dim=(-2, -1)), torch.ones((2, 2), dtype=dtype)
    )
    for scene, (stamp, transform) in zip(result.fields, withheld, strict=True):
        fitted = result.response.pixel_fractions(
            stamp.pixel_xy[..., None, :], transform(scene.positions_xy)
        )
        torch.testing.assert_close(
            fitted @ scene.flux + 3, stamp.data, rtol=0, atol=0.15
        )

    discovery = {"min_delta_chi2": 20, "max_sources": 2}
    stationary = fit_crowded_epsf(groups, SplinePixelResponse(start, 1), **discovery)
    embedded = fit_crowded_epsf(
        groups,
        field_model,
        stationary_fit=replace(stationary, chi2=lower.new_tensor(-1)),
        max_calibration_steps=0,
        **discovery,
    )
    torch.testing.assert_close(embedded.chi2, stationary.chi2)
    assert embedded.discoveries is stationary.discoveries
    torch.testing.assert_close(
        embedded.response.mass_yx, stationary.response.mass_yx.expand(2, 2, 3, 3)
    )
    for embedded_scene, stationary_scene in zip(
        embedded.fields, stationary.fields, strict=True
    ):
        torch.testing.assert_close(
            embedded_scene.positions_xy, stationary_scene.positions_xy
        )
        torch.testing.assert_close(embedded_scene.flux, stationary_scene.flux)
        torch.testing.assert_close(
            embedded_scene.background, stationary_scene.background
        )

    warm = fit_crowded_epsf(groups, field_model, stationary_fit=stationary, **discovery)
    weight = 1e6
    regularized = fit_crowded_epsf(
        groups,
        field_model,
        stationary_fit=stationary,
        spatial_regularization=weight,
        **discovery,
    )
    assert warm.chi2 < embedded.chi2
    torch.testing.assert_close(warm.initial_chi2, embedded.chi2)
    torch.testing.assert_close(regularized.initial_chi2, embedded.chi2)

    def variation(mass):
        return (mass - mass.mean(dim=(0, 1))).square().sum()

    penalty = variation(regularized.response.mass_yx)
    assert 0 < penalty < variation(warm.response.mass_yx)
    assert regularized.chi2 + weight * penalty < embedded.chi2

    with pytest.raises(ValueError, match="finite and nonnegative"):
        fit_crowded_epsf(
            groups, field_model, spatial_regularization=float("nan"), **discovery
        )
    with pytest.raises(ValueError, match="require a bilinear PSF"):
        fit_crowded_epsf(
            groups, stationary.response, spatial_regularization=1, **discovery
        )


def test_visit_epsf_calibrates_pointing_gain_and_shape_on_disjoint_patches():
    dtype = torch.float64
    seed_mass = torch.tensor([0.15, 0.70, 0.15], dtype=dtype)
    seed = SplinePixelResponse(
        torch.outer(seed_mass, seed_mass), 1, center_on_mass=True
    )
    actual_y = np.array([0.22, 0.56, 0.22])
    actual_x = np.array([0.13, 0.74, 0.13])
    actual = np.outer(actual_y, actual_x)
    shift = np.array([0.27, -0.33])
    gain = 1.18
    yy, xx = np.mgrid[-5:6, -5:6]
    local = np.stack((xx, yy), axis=-1)

    def cumulative(x):
        left, right = np.clip(x + 1, 0, 1), np.clip(1 - x, 0, 1)
        return np.where(x < 0, left**2 / 2, 1 - right**2 / 2)

    def field(index, origin):
        pixel = local + origin
        centers = origin + np.array(
            [[-0.42 + 0.25 * index, 0.34], [1.16, -0.78 + 0.1 * index]]
        )
        flux = np.array([250.0 + index * 80, 145.0])
        delta = (pixel[..., None, :] - centers - shift)[..., None] - np.arange(-1, 2)
        fraction = cumulative(delta + 0.5) - cumulative(delta - 0.5)
        shape = np.einsum(
            "...i,ij,...j->...", fraction[..., 1, :], actual, fraction[..., 0, :]
        )
        data = gain * (shape @ flux) + 2 + index
        good = np.ones(xx.shape, dtype=bool)
        good[4 + index, 4] = False
        stamp = NativePixelStamp(
            torch.from_numpy(data),
            torch.from_numpy(1.0 + (xx + 5) / 20),
            torch.from_numpy(pixel.astype(float)),
            torch.from_numpy(good),
        )
        return CrowdedVisitField(
            stamp, torch.from_numpy(centers), torch.from_numpy(flux)
        )

    fields = [field(0, np.array([25, 30])), field(1, np.array([140, 40]))]
    fixed = fit_visit_epsf(fields, seed, max_shift_px=0.8)
    fitted = fit_visit_epsf(
        fields, seed, max_shift_px=0.8, fit_shape=True, max_steps=120
    )
    assert fitted.chi2 < fixed.chi2 * 1e-6
    torch.testing.assert_close(fitted.initial_chi2, fixed.initial_chi2)
    torch.testing.assert_close(
        fitted.shift_xy, torch.from_numpy(shift), atol=2e-5, rtol=0
    )
    torch.testing.assert_close(
        fitted.gain, torch.tensor(gain, dtype=dtype), atol=2e-5, rtol=0
    )
    torch.testing.assert_close(
        fitted.background, torch.tensor([2.0, 3.0], dtype=dtype), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(fitted.response.mass_yx.sum(), seed.mass_yx.sum())

    withheld = field(2, np.array([130, 150]))
    offset = (
        withheld.stamp.pixel_xy[..., None, :] - withheld.source_xy - fitted.shift_xy
    )
    prediction = fitted.gain * (fitted.response(offset) @ withheld.flux) + 4
    torch.testing.assert_close(prediction, withheld.stamp.data, atol=3e-4, rtol=0)

    zero_flux = replace(fields[0], flux=torch.zeros_like(fields[0].flux))
    with pytest.raises(ValueError, match="identifiable flux template"):
        fit_visit_epsf([zero_flux], seed, max_shift_px=0.8)


def _structured_exposures():
    exposures, xy, flux, offsets = _fixture()
    coefficients = xy.new_tensor([27.0, -1.8])
    scenes = []
    for j, e in enumerate(exposures):
        x, y = e.stamp.pixel_xy.unbind(dim=2)
        modes = torch.stack(
            (torch.sin(0.91 * x + 0.2 * y + j), (x - y) * (j == 1)), dim=-1
        )
        modes[~e.stamp.valid_mask] = torch.nan
        stamp = replace(e.stamp, data=e.stamp.data + modes @ coefficients)
        scenes.append(replace(e, stamp=stamp, background_templates=modes))
    return scenes, xy, flux, offsets, coefficients


def test_structured_background_is_reprofiled_in_search_and_gradient():
    scenes, xy, flux, offsets, coefficients = _structured_exposures()
    result = fit_crowded_field(
        scenes, _grid(xy.dtype), min_delta_chi2=18, max_sources=4
    )
    order = result.positions_xy[:, 0].argsort()
    torch.testing.assert_close(result.positions_xy[order], xy, atol=1e-7, rtol=0)
    torch.testing.assert_close(result.flux[order], flux, atol=2e-5, rtol=0)
    torch.testing.assert_close(result.background, offsets, atol=2e-7, rtol=0)
    torch.testing.assert_close(result.background_coefficients, coefficients)
    assert result.chi2 < 1e-11

    def evaluate(at, shift):
        modes = scenes[0].background_templates
        assert modes is not None
        changed = modes + shift * scenes[0].stamp.pixel_xy
        fit = profile_crowded_field(
            [replace(scenes[0], background_templates=changed), *scenes[1:]], at
        )
        return fit.chi2, fit.background, fit.flux, fit.background_coefficients

    at = (xy + 0.07).requires_grad_()
    assert torch.autograd.gradcheck(
        evaluate, (at, xy.new_tensor(0.02, requires_grad=True))
    )


def test_shared_templates_match_dense_likelihood_ratio_and_reject_alias():
    scenes, xy, _, _, _ = _structured_exposures()
    design, data = [], []
    for j, e in enumerate(scenes):
        keep = e.stamp.valid_mask
        std = e.stamp.variance[keep].sqrt()
        assert (
            e.reference_to_detector is not None and e.background_templates is not None
        )
        column = e.response(e.stamp.pixel_xy[keep] - e.reference_to_detector(xy[:1]))
        offsets = torch.eye(len(scenes), dtype=xy.dtype)[j].expand(len(std), -1)
        design.append(
            (
                torch.cat((offsets, e.background_templates[keep], column[:, None]), 1)
                / std[:, None]
            ).numpy()
        )
        data.append((e.stamp.data[keep] / std).numpy())
    a, b = np.concatenate(design), np.concatenate(data)

    def solve(matrix):
        return np.linalg.lstsq(matrix, b, rcond=None)[:2]

    _, null = solve(a[:, :-1])
    coeff, full = solve(a)
    assert coeff[-1] > 0
    fit = fit_crowded_field(
        scenes, xy[:1], max_sources=1, min_delta_chi2=1, max_refinement_steps=0
    )
    np.testing.assert_allclose(fit.accepted_delta_chi2, null - full)
    np.testing.assert_allclose(fit.background, coeff[:3])
    np.testing.assert_allclose(fit.background_coefficients, coeff[3:5])
    np.testing.assert_allclose(fit.flux, coeff[5:])

    e = scenes[0]
    assert e.reference_to_detector is not None
    alias = e.response(e.stamp.pixel_xy - e.reference_to_detector(xy[:1]))[..., None]
    with pytest.raises(ValueError, match="rank-deficient"):
        profile_crowded_field([replace(e, background_templates=alias)], xy[:1])
    for bad in (
        alias.squeeze(-1),
        alias.float(),
        alias[:, :, :0],
        alias * torch.nan,
        torch.ones_like(alias),
        torch.cat((alias, alias), -1),
    ):
        with pytest.raises(ValueError, match="templates"):
            profile_crowded_field([replace(e, background_templates=bad)], xy)
    with pytest.raises(ValueError, match="templates"):
        profile_crowded_field([e, replace(e, background_templates=None)], xy)
    with pytest.raises(ValueError, match="one response"):
        profile_crowded_field([replace(e, response_alternatives=(e.response,))], xy)


def test_varying_blend_matches_direct_gls_including_sky_and_correlated_noise():
    # The oracle solves for both absolute fluxes in each band's native units,
    # with the full pixel covariance and every sky term in the same matrix.
    visits, xy, _, _, _ = _structured_exposures()
    modes = xy.new_zeros(3, 2, 2)
    modes[1, 0, 0], modes[2, 0, 1] = 1, 1
    delta = xy.new_tensor([-21.0, 33.0])
    designs, factors, inputs, variances = [], [], [], []
    for j, visit in enumerate(visits):
        stamp = visit.stamp
        keep = stamp.valid_mask
        assert visit.reference_to_detector is not None
        assert visit.background_templates is not None
        profile = visit.response(
            stamp.pixel_xy[..., None, :] - visit.reference_to_detector(xy)
        )
        contrast = profile @ modes[j]
        x, y = stamp.pixel_xy.unbind(-1)
        factor = torch.stack((0.04 * x, 0.08 * torch.cos(y + j)), dim=-1)
        data = stamp.data + contrast @ delta + 0.18 * torch.cos(0.43 * (x + y))
        offsets = torch.eye(3, dtype=xy.dtype)[j].expand(int(keep.sum()), -1)
        designs.append(
            torch.cat(
                (
                    profile[keep],
                    contrast[keep],
                    offsets,
                    visit.background_templates[keep],
                ),
                dim=1,
            )
        )
        visits[j] = replace(visit, stamp=replace(stamp, data=data))
        factors.append(factor)
        inputs.append(data[keep])
        variances.append(stamp.variance[keep])
    design = torch.cat(designs)
    data = torch.cat(inputs)
    common = torch.cat(
        [f[v.stamp.valid_mask] for v, f in zip(visits, factors, strict=True)]
    )
    noise = torch.diag(torch.cat(variances)) + common @ common.mT
    precision_design = torch.linalg.solve(noise, design)
    covariance = torch.linalg.inv(design.mT @ precision_design)
    truth = covariance @ (precision_design.mT @ data)
    residual = data - design @ truth
    fit = profile_crowded_field(
        visits,
        xy,
        flux_modes=modes,
        covariance_factors=factors,
        return_flux_covariance=True,
    )
    torch.testing.assert_close(fit.flux, truth[:2])
    torch.testing.assert_close(fit.flux_mode_coefficients, truth[2:4])
    torch.testing.assert_close(fit.flux_covariance, covariance[:4, :4])
    torch.testing.assert_close(fit.background, truth[4:7])
    torch.testing.assert_close(fit.background_coefficients, truth[7:])
    torch.testing.assert_close(fit.chi2, residual @ torch.linalg.solve(noise, residual))


def test_flux_modes_follow_physical_exposure_and_preserve_derivatives():
    visits, xy, flux, sky = _fixture()
    modes = xy.new_tensor([[[-1.0], [0.0]], [[0.25], [0.0]], [[1.0], [0.0]]])
    for i, visit in enumerate(visits):
        assert visit.reference_to_detector is not None
        native = visit.reference_to_detector(xy)
        signal = visit.response(visit.stamp.pixel_xy[..., None, :] - native)
        change = signal @ (modes[i, :, 0] * 40)
        visits[i] = replace(
            visit, stamp=replace(visit.stamp, data=visit.stamp.data + change)
        )
    visits[0] = replace(visits[0], response_alternatives=(visits[0].response,))
    order = [1, 2, 0]
    result = profile_crowded_field(
        [visits[i] for i in order], xy, flux_modes=modes[order]
    )
    torch.testing.assert_close(result.flux, flux)
    torch.testing.assert_close(result.flux_mode_coefficients, xy.new_tensor([40]))
    torch.testing.assert_close(result.background, sky[order])
    assert result.chi2 < 1e-19
    assert profile_crowded_field(visits, xy).chi2 > 1
    at = (xy + 0.03).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda pos, m: profile_crowded_field(visits, pos, flux_modes=m).chi2,
        (at, modes.requires_grad_()),
    )


def test_reject_unidentifiable_or_malformed_flux_modes():
    exposures, xy, *_ = _fixture()
    with pytest.raises(ValueError, match="rank-deficient"):
        profile_crowded_field(exposures, xy, flux_modes=xy.new_ones(3, 2, 1))
    for bad in (
        xy.new_ones(3, 1, 1),
        xy.new_ones(3, 2, 0),
        xy.new_ones(3, 2),
        xy.new_ones(1, 2, 1),
        xy.new_full((3, 2, 1), torch.nan),
        xy.new_ones(3, 2, 1).float(),
    ):
        with pytest.raises(ValueError, match="flux_modes"):
            profile_crowded_field(exposures, xy, flux_modes=bad)


def test_blind_temporal_search_profiles_all_modes_when_adding_a_blend():
    visits, xy, flux, sky = _fixture()
    time = xy.new_tensor([[-1.0], [0.25], [1.0]])
    amplitude = xy.new_tensor([-110.0, 32.0])
    for i, visit in enumerate(visits):
        assert visit.reference_to_detector is not None
        signal = visit.response(
            visit.stamp.pixel_xy[..., None, :] - visit.reference_to_detector(xy)
        )
        data = visit.stamp.data + signal @ (amplitude * time[i])
        visits[i] = replace(visit, stamp=replace(visit.stamp, data=data))
    fit = fit_crowded_field(
        visits,
        _grid(xy.dtype),
        min_delta_chi2=18,
        max_sources=3,
        candidate_batch_size=23,
        temporal_basis=time,
        max_topology_steps=1,
    )
    order = fit.positions_xy[:, 0].argsort()
    assert fit.flux_mode_coefficients is not None
    torch.testing.assert_close(fit.positions_xy[order], xy, atol=1e-6, rtol=0)
    torch.testing.assert_close(fit.flux[order], flux)
    torch.testing.assert_close(fit.flux_mode_coefficients[order], amplitude)
    torch.testing.assert_close(fit.background, sky)
    assert fit.chi2 < 1e-10


def test_temporal_candidate_gain_matches_direct_trial_and_rejects_collinear_time():
    visits, xy, *_ = _fixture()
    basis = xy.new_tensor([[1, -1], [0, 2], [-1, -1]])
    bank = torch.cat((xy, xy + 0.5))
    # Score each candidate independently in the fixed-geometry solver.
    null = profile_crowded_field(visits, bank[:0])
    scores = []
    for pos in bank:
        trial = profile_crowded_field(visits, pos[None], flux_modes=basis[:, None])
        scores.append(null.chi2 - trial.chi2)
    best = int(torch.stack(scores).argmax())
    args = dict(
        min_delta_chi2=1,
        max_sources=1,
        max_refinement_steps=0,
        candidate_batch_size=3,
        max_trial_seeds=1,
    )
    single = fit_crowded_field(visits, bank, temporal_basis=basis, **args)
    torch.testing.assert_close(single.positions_xy[0], bank[best])
    torch.testing.assert_close(single.accepted_delta_chi2[0], scores[best])
    assert single.flux_mode_coefficients.shape == (2,)
    with pytest.raises(ValueError, match="rank-deficient temporal"):
        fit_crowded_field(visits, bank, temporal_basis=xy.new_ones(3, 1), **args)
    for invalid in [basis[:2], basis[:, :0], basis * torch.nan, basis.float()]:
        with pytest.raises(ValueError, match="temporal_basis"):
            fit_crowded_field(visits, bank, temporal_basis=invalid, **args)


def test_temporal_search_checks_observed_flux_but_fixed_profile_stays_signed():
    exposures, xy, *_ = _fixture()
    point = xy[:1]
    time = xy.new_tensor([[-1.0], [0.0], [1.0]])
    for i, visit in enumerate(exposures):
        assert visit.reference_to_detector is not None
        response = visit.response(
            visit.stamp.pixel_xy - visit.reference_to_detector(point)[0]
        )
        signal = response * (50 + 80 * time[i, 0])
        exposures[i] = replace(visit, stamp=replace(visit.stamp, data=signal + 7))
    options = dict(min_delta_chi2=10, max_sources=1, temporal_basis=time)
    rejected = fit_crowded_field(exposures, point, **options)
    assert rejected.positions_xy.shape == (0, 2)
    assert rejected.flux_mode_coefficients is None
    signed = fit_crowded_field(exposures, point, allow_negative_visits=True, **options)
    profiled = profile_crowded_field(exposures, point, flux_modes=time[:, None])
    for fit in (signed, profiled):
        torch.testing.assert_close(fit.flux, xy.new_tensor([50.0]))
        torch.testing.assert_close(fit.flux_mode_coefficients, xy.new_tensor([80.0]))


@pytest.mark.parametrize("batch_size", [1, 4, 32])
def test_seed_budget_excludes_additions_that_make_an_existing_star_negative(batch_size):
    # A blend whose photocentre shifts between visits. The strongest second
    # peak drives the first source negative in visit two. The runner-up fits.
    xy = torch.stack((torch.arange(13, dtype=torch.float64), torch.zeros(13)), -1)[None]
    bank = xy[0, 1:-1]
    psf = GaussianPixelResponse(xy.new_tensor([1.1, 0.3]))
    positions = xy.new_tensor([[3.224, 0], [6.432, 0], [5.489, 0]])
    pixels = (
        psf(xy[..., None, :] - positions) @ xy.new_tensor([[50, 7], [26, 46], [88, 8]])
        + 20
    )
    exposures = [
        CrowdedFieldExposure(NativePixelStamp(data, torch.ones_like(data), xy), psf)
        for data in pixels.unbind(-1)
    ]
    time = xy.new_tensor([[-1.0], [1.0]])
    args = dict(
        min_delta_chi2=5,
        max_sources=2,
        max_trial_seeds=1,
        candidate_batch_size=batch_size,
        max_refinement_steps=0,
        temporal_basis=time,
    )

    def oracle(second):
        profiles = psf(xy[..., None, :] - bank[[4, second - 1]])
        design = torch.cat((profiles, torch.ones_like(profiles[..., :1])), -1)[0]
        coeff = torch.linalg.lstsq(design, pixels[0]).solution
        return coeff[:2], (pixels[0] - design @ coeff).square().sum()

    bad, lower = oracle(6)
    good, higher = oracle(7)
    assert (
        lower < higher and bad[0, 1] < 0 and bool((bad[1] > 0).all() & (good > 0).all())
    )
    signed = fit_crowded_field(exposures, bank, allow_negative_visits=True, **args)
    torch.testing.assert_close(signed.positions_xy, bank[[4, 5]])
    fit = fit_crowded_field(exposures, bank, **args)
    torch.testing.assert_close(fit.positions_xy, bank[[4, 6]])
    torch.testing.assert_close(fit.chi2, higher)
    torch.testing.assert_close(
        fit.flux[:, None] + fit.flux_mode_coefficients[:, None] * time.T, good
    )
