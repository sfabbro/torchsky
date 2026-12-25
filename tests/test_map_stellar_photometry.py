"""Native stamp flux and independent sky uncertainty contracts."""

import pytest
import torch

from torchsky.map.operators.stellar_photometry import (
    fit_shared_response,
    fit_stellar_fluxes,
    profile_scene_background,
    stellar_shape_modes,
)


def _scene():
    generator = torch.Generator().manual_seed(8971)
    yy, xx = torch.meshgrid(
        torch.arange(6, dtype=torch.float64) - 2.5,
        torch.arange(7, dtype=torch.float64) - 3,
        indexing="ij",
    )
    basis = torch.stack([torch.ones_like(xx), xx, yy], dim=-1)
    psf = torch.exp(-((xx - 0.3).square() + yy.square()) / 2.5)
    psf = (psf / psf.sum()).expand(2, -1, -1).clone()
    lower = psf.new_tensor([[1.0, 0, 0], [-0.2, 0.5, 0], [0.12, -0.15, 0.3]])
    covariance = (lower @ lower.T).expand(2, -1, -1).clone()
    data = (
        psf * psf.new_tensor([300.0, -100.0])[:, None, None]
        + basis @ psf.new_tensor([1.1, 0.2, -0.1])
        + torch.randn(psf.shape, generator=generator, dtype=psf.dtype)
    )
    ivar = torch.rand(psf.shape, generator=generator, dtype=psf.dtype) + 0.25
    return data, psf, ivar, covariance, basis


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_shared_background_matches_full_joint_fit_and_cross_patch_errors(dtype):
    data, psf, ivar, _, basis = _scene()
    a = torch.stack((psf, psf.roll(2, dims=2)), -1).flatten(1, 2)
    b = basis.flatten(0, 1).expand(2, -1, -1).clone()
    # Include a change of detector coordinates and exposure-dependent response.
    b[1, :, 1] += 7
    b[1, :, 2] *= -1.5
    ivar[0, 1, 3] = 0
    target = data.flatten(1)
    weight = ivar.flatten(1)
    design = torch.cat((torch.block_diag(*a), b.flatten(0, 1)), dim=1)
    root = weight.flatten().sqrt()
    design = design * root[:, None]
    obs = target.flatten() * root
    ref = torch.linalg.lstsq(design, obs).solution
    cov = torch.linalg.inv(design.T @ design)
    target[0, 10] = a[0, 10] = b[0, 10] = float("nan")
    result = profile_scene_background(
        target.to(dtype), a.to(dtype), b.to(dtype), inverse_variance=weight.to(dtype)
    )
    actual = torch.cat((result.scene.flatten(), result.background))
    torch.testing.assert_close(actual, ref.to(dtype), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(
        result.chi2, (obs - design @ ref).reshape(2, -1).square().sum(1).to(dtype)
    )
    torch.testing.assert_close(result.background_covariance, cov[-3:, -3:].to(dtype))
    for i in range(2):
        region = slice(2 * i, 2 * i + 2)
        torch.testing.assert_close(
            result.scene_covariance[i], cov[region, region].to(dtype)
        )
    j0, j1 = result.scene_jacobian
    torch.testing.assert_close(
        j0 @ result.background_covariance @ j1.T, cov[:2, 2:4].to(dtype)
    )


def test_shared_sky_resolves_local_degeneracy_and_has_profile_gradient():
    x = torch.linspace(-1, 1, 12, dtype=torch.float64)
    # A single patch cannot distinguish these two sky columns. Their
    # coefficients are identifiable across the two patches together.
    sky = torch.ones(2, len(x), 2, dtype=x.dtype)
    sky[1, :, 1] = -1
    a = torch.stack((x.square(), (x - 0.1).square()))[..., None]
    data = a[..., 0] * x.new_tensor([[2], [3]]) + sky @ x.new_tensor([5, 0.7])
    w = torch.ones_like(data)

    def solve(z):
        return profile_scene_background(
            data, a + z * x[None, :, None], sky, inverse_variance=w
        )

    shift = x.new_tensor(0.0, requires_grad=True)
    fit = solve(shift)
    torch.testing.assert_close(fit.scene[:, 0], x.new_tensor([2, 3]))
    torch.testing.assert_close(fit.background, x.new_tensor([5, 0.7]))
    assert torch.autograd.gradcheck(lambda z: solve(z).scene, (shift,))
    with pytest.raises(ValueError, match="rank"):
        profile_scene_background(data[:1], a[:1], sky[:1], inverse_variance=w[:1])
    with pytest.raises(ValueError, match="rank"):
        profile_scene_background(data, a, a, inverse_variance=w)
    with pytest.raises(ValueError, match="support"):
        profile_scene_background(data, a, sky, inverse_variance=-w)
    with pytest.raises(ValueError, match="nonfinite"):
        profile_scene_background(data * float("nan"), a, sky, inverse_variance=w)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_sky_marginal_matches_dense_gls_with_masks_and_signed_flux(dtype):
    data, profile, ivar, covariance, basis = _scene()
    data[1, 2, 3] = profile[1, 2, 3] = float("nan")
    ivar[1, 2, 3] = 0
    fit = fit_stellar_fluxes(
        data.to(dtype),
        profile.to(dtype),
        inverse_variance=ivar.to(dtype),
        sky_covariance=covariance.to(dtype),
    )
    assert fit.flux_variance is not None
    assert fit.flux[1] < 0 and fit.pixel_weights[1, 2, 3] == 0
    for i in range(2):
        use = ivar[i] > 0
        b = basis[use]
        cov = torch.diag(ivar[i][use].reciprocal()) + b @ covariance[i] @ b.T
        p = profile[i][use]
        matched = torch.linalg.solve(cov, p)
        variance = (matched @ p).reciprocal()
        flux = variance * (matched @ data[i][use])
        correction = (
            covariance[i] @ b.T @ torch.linalg.solve(cov, data[i][use] - flux * p)
        )
        torch.testing.assert_close(fit.flux[i], flux.to(dtype))
        torch.testing.assert_close(fit.flux_variance[i], variance.to(dtype))
        torch.testing.assert_close(
            fit.sky_correction[i], correction.to(dtype), atol=3e-6, rtol=2e-5
        )


def test_huber_rejects_cosmic_ray_and_keeps_sky_constraint():
    _, profile, ivar, covariance, _ = _scene()
    data = profile * 1000
    data[0, 3, 4] += 500
    kwargs = dict(inverse_variance=ivar, sky_covariance=covariance)
    ordinary = fit_stellar_fluxes(data, profile, **kwargs)
    robust = fit_stellar_fluxes(data, profile, **kwargs, huber_delta=3)
    assert robust.flux_variance is None
    assert robust.pixel_weights[0, 3, 4] < 0.02 * ivar[0, 3, 4]
    assert abs(robust.flux[0] - 1000) < 0.05 * abs(ordinary.flux[0] - 1000)
    torch.testing.assert_close(robust.flux[1], data.new_tensor(1000.0))
    torch.testing.assert_close(
        robust.sky_correction[1], torch.zeros_like(robust.sky_correction[1])
    )


def test_profile_gradient_and_flux_scaling():
    data, profile, ivar, covariance, _ = _scene()

    def fit(p):
        return fit_stellar_fluxes(
            data, p, inverse_variance=ivar, sky_covariance=covariance
        ).flux

    scale = profile.new_tensor(1.4, requires_grad=True)
    value = fit(profile * scale)
    torch.testing.assert_close(value * scale, fit(profile))
    torch.testing.assert_close(
        torch.autograd.grad(value.sum(), scale)[0], -value.sum() / scale
    )


def test_shape_modes_conserve_mass_and_point_along_detector_axes():
    _, psf, _, _, _ = _scene()
    psf[0] = 0
    psf[0, 2, 3] = 2
    modes = stellar_shape_modes(psf)
    torch.testing.assert_close(modes.sum((-2, -1)), psf.new_zeros((2, 5)))
    assert modes[0, 0, 2, 4] == 1 and modes[0, 0, 2, 2] == -1
    assert modes[0, 1, 3, 3] == 1 and modes[0, 1, 1, 3] == -1
    assert modes[0, 2, 2, 3] == -4 and modes[0, 3, 3, 3] == 2
    assert modes[0, 4, 3, 4] == 0.5 and modes[0, 4, 1, 4] == -0.5
    torch.testing.assert_close(stellar_shape_modes(3 * psf), 3 * modes)
    with pytest.raises(ValueError, match="integral"):
        stellar_shape_modes(-psf)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_profile_modes_match_marginal_gls_and_propagate_uncertainty(dtype):
    data, psf, ivar, covariance, basis = _scene()
    modes = stellar_shape_modes(psf)
    ivar[:, 1, 3] = 0
    modes[:, :, 1, 3] = float("nan")
    opts = dict(inverse_variance=ivar.to(dtype), sky_covariance=covariance.to(dtype))
    fit = fit_stellar_fluxes(
        data.to(dtype), psf.to(dtype), profile_modes=modes.to(dtype), **opts
    )
    fixed = fit_stellar_fluxes(data.to(dtype), psf.to(dtype), **opts)
    assert fixed.mode_coefficients is None
    assert fit.mode_coefficients is not None
    assert fit.flux_variance is not None and fixed.flux_variance is not None
    assert (fit.flux_variance > fixed.flux_variance).all()
    for i in range(2):
        keep = ivar[i] > 0
        b = basis[keep]
        cov = torch.diag(ivar[i][keep].reciprocal()) + b @ covariance[i] @ b.T
        design = torch.cat([psf[i][keep][:, None], modes[i, :, keep].T], dim=1)
        rhs = torch.linalg.solve(cov, design).T
        uncertainty = torch.linalg.inv(rhs @ design)
        solution = uncertainty @ rhs @ data[i][keep]
        actual = torch.cat([fit.flux[i : i + 1], fit.mode_coefficients[i]])
        torch.testing.assert_close(actual, solution.to(dtype), rtol=5e-5, atol=5e-5)
        torch.testing.assert_close(fit.flux_variance[i], uncertainty[0, 0].to(dtype))


def test_profile_modes_recover_signed_coefficients_with_gradients():
    _, psf, ivar, covariance, _ = _scene()
    psf.requires_grad_()
    modes = stellar_shape_modes(psf)
    amplitude = psf.new_tensor([300, -120])
    coeffs = psf.new_tensor([[3, -2, 1, 1, 0], [-1, 2, 0, 3, -2]])
    data = amplitude[:, None, None] * psf + (coeffs[..., None, None] * modes).sum(1)
    fit = fit_stellar_fluxes(
        data.detach(),
        psf,
        inverse_variance=ivar,
        sky_covariance=covariance,
        profile_modes=modes,
        huber_delta=3,
        reweight_steps=2,
    )
    torch.testing.assert_close(fit.flux, amplitude)
    torch.testing.assert_close(fit.mode_coefficients, coeffs)
    assert fit.flux_variance is None
    (grad,) = torch.autograd.grad(fit.flux.sum(), psf)
    torch.testing.assert_close((grad * psf).sum((1, 2)), -amplitude)


def test_profile_modes_require_support_and_identifiability():
    data, psf, ivar, covariance, _ = _scene()
    opts = dict(inverse_variance=ivar, sky_covariance=covariance)
    with pytest.raises(ValueError, match="aligned"):
        fit_stellar_fluxes(data, psf, profile_modes=psf, **opts)
    with pytest.raises(ValueError, match="rank"):
        fit_stellar_fluxes(data, psf, profile_modes=psf[:, None], **opts)
    with pytest.raises(ValueError, match="support"):
        fit_stellar_fluxes(
            data, psf, profile_modes=psf[:, None].expand(-1, 42, -1, -1), **opts
        )


def test_unusable_response_and_invalid_precision_or_prior_raise():
    data, profile, ivar, covariance, _ = _scene()
    with pytest.raises(ValueError, match="support"):
        fit_stellar_fluxes(
            data, profile, inverse_variance=ivar * 0, sky_covariance=covariance
        )
    with pytest.raises(ValueError, match="weights"):
        fit_stellar_fluxes(
            data, profile, inverse_variance=-ivar, sky_covariance=covariance
        )
    with pytest.raises(ValueError, match="definite"):
        fit_stellar_fluxes(
            data, profile, inverse_variance=ivar, sky_covariance=covariance * 0
        )
    covariance[0, 0, 1] += 0.3
    with pytest.raises(ValueError, match="symmetric"):
        fit_stellar_fluxes(
            data, profile, inverse_variance=ivar, sky_covariance=covariance
        )


def _joint_inputs():
    # Three patches with different blends and a separate sky per visit.
    x = torch.arange(-5, 6, dtype=torch.float64)
    sky = torch.eye(2, dtype=x.dtype).repeat_interleave(len(x), dim=0)
    columns, contrasts = [], []
    for shift in (-0.2, 0.15, 0.48):
        u = x[:, None] - x.new_tensor([shift, shift + 1.7])
        sharp = torch.exp(-0.5 * u.square())
        broad = torch.exp(-0.5 * (u / 1.7).square())
        sharp, broad = (z / z.sum(0) for z in (sharp, broad))
        columns.append(torch.cat((sharp.repeat(2, 1), sky), dim=1))
        contrasts.append((broad - sharp).repeat(2, 1)[..., None] * sky[:, None])
    a, d = torch.stack(columns), torch.stack(contrasts)
    c = x.new_tensor([0.18, 0.42])
    local = x.new_tensor([[110, 35, 2, -2], [50, 80, -3, 5], [73, 10, 1, 2]])
    y = torch.stack(
        [
            torch.cat(
                [
                    (m[:11, :2] + t * delta[:11, :, 0]) @ scene[:2] + b
                    for t, b in zip(c, scene[2:], strict=True)
                ]
            )
            for m, delta, scene in zip(a, d, local, strict=True)
        ]
    )
    w = torch.linspace(0.4, 1.7, y.numel(), dtype=y.dtype).reshape_as(y)
    return y, a, d, w, c, local


def test_response_fit_against_full_fisher_and_known_scene():
    y, a, d, w, c, local = _joint_inputs()
    w[0, 2] = w[1, 17] = 0
    result = fit_shared_response(y, a, d, inverse_variance=w)
    torch.testing.assert_close(result.scene, local, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(result.response, c, rtol=1e-10, atol=1e-10)
    assert (result.loss_history.diff() < 0).all()
    torch.testing.assert_close(result.chi2.sum(), result.loss_history[-1])
    # Compare the whole inverse information matrix, including off-diagonal
    # covariance across patches, at the true parameters.
    J = torch.cat(
        (
            torch.block_diag(*torch.cat((a[..., :2] + d @ c, a[..., 2:]), 2)),
            (d * local[:, None, :2, None]).sum(2).flatten(0, 1),
        ),
        dim=1,
    )
    reference = torch.linalg.inv(J.T @ (w.flatten()[:, None] * J))
    torch.testing.assert_close(result.response_covariance, reference[-2:, -2:])
    for i in range(3):
        ix = slice(4 * i, 4 * i + 4)
        torch.testing.assert_close(result.scene_covariance[i], reference[ix, ix])
        torch.testing.assert_close(
            result.scene_jacobian[i] @ result.response_covariance, reference[ix, -2:]
        )
    noisy = y + 0.1 * torch.sin(y)
    permuted = fit_shared_response(
        noisy.flip(0), a.flip(0), d.flip(0), inverse_variance=w.flip(0)
    )
    fit = fit_shared_response(noisy, a, d, inverse_variance=w)
    torch.testing.assert_close(fit.response, permuted.response)
    torch.testing.assert_close(fit.scene, permuted.scene.flip(0))


def test_response_fit_masking_gradient_and_step_limit():
    y, a, d, w, _, _ = _joint_inputs()
    w[1, 4] = 0
    for t in (y, a, d):
        t[1, 4] = torch.nan
        t.requires_grad_()
    start = fit_shared_response(y, a, d, inverse_variance=w, max_steps=0)
    assert len(start.loss_history) == 1 and not start.response.any()
    fit = fit_shared_response(y, a, d, inverse_variance=w, max_steps=2)
    assert len(fit.loss_history) == 3
    torch.testing.assert_close(fit.loss_history[0], start.chi2.sum())
    grad = torch.autograd.grad(fit.response.sum(), (y, a, d))
    for t in grad:
        assert torch.isfinite(t).all() and not t[1, 4].any()
    direction = torch.cos(y.detach())

    def estimate(h):
        return fit_shared_response(
            y.detach() + h * direction,
            a.detach(),
            d.detach(),
            inverse_variance=w,
            max_steps=2,
        ).response.sum()

    numerical = (estimate(1e-5) - estimate(-1e-5)) / 2e-5
    torch.testing.assert_close(
        numerical, (direction.nan_to_num() * grad[0]).sum(), rtol=2e-6, atol=1e-8
    )


def test_response_fit_rejects_flux_gauge_and_invalid_inputs():
    y, a, d, w, _, _ = _joint_inputs()
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_shared_response(y, a, a[..., :2, None], inverse_variance=w)
    with pytest.raises(ValueError, match="nonnegative integers"):
        fit_shared_response(y, a, d, inverse_variance=w, max_steps=True)
    with pytest.raises(ValueError, match="dtype"):
        fit_shared_response(y, a, d.float(), inverse_variance=w)
    with pytest.raises(ValueError, match="expected"):
        fit_shared_response(y, a, d[:, :, :0], inverse_variance=w)
    with pytest.raises(ValueError, match="weights"):
        fit_shared_response(y, a, d, inverse_variance=-w)
    with pytest.raises(ValueError, match="nonfinite"):
        fit_shared_response(y, a, d * torch.nan, inverse_variance=w)


@pytest.mark.parametrize("level", [0.0, 1e4])
def test_bright_sky_does_not_cost_precision_in_float32(level):
    generator = torch.Generator().manual_seed(8)
    y, x = torch.meshgrid(
        torch.arange(31) - 15.0, torch.arange(31) - 15.0, indexing="ij"
    )
    star = torch.exp(-(x.square() + y.square()) / 8) / (8 * torch.pi)
    noise = torch.randn(6, 31, 31, generator=generator)
    image = level + 0.3 * x + 100 * star + noise
    joint, single = [], []
    for dtype in (torch.float32, torch.float64):
        data, profile = image.to(dtype), star.expand(6, -1, -1).to(dtype)
        planes = torch.stack((torch.ones_like(x), x, y), dim=-1).to(dtype)
        joint.append(
            profile_scene_background(
                data.flatten(1),
                profile.flatten(1)[..., None],
                planes.reshape(1, -1, 3).expand(6, -1, -1),
                inverse_variance=torch.ones_like(data).flatten(1),
            )
        )
        single.append(
            fit_stellar_fluxes(
                data,
                profile,
                inverse_variance=torch.ones_like(data),
                sky_covariance=(1e8 * torch.eye(3, dtype=dtype)).expand(6, -1, -1),
            )
        )
    sigma = joint[1].scene_covariance.diagonal(dim1=-2, dim2=-1).sqrt()
    assert float(((joint[0].scene - joint[1].scene) / sigma).abs().max()) < 1e-2
    torch.testing.assert_close(joint[0].chi2.double(), joint[1].chi2, rtol=1e-3, atol=0)
    error = (single[0].flux - single[1].flux) / single[1].flux_variance.sqrt()
    assert float(error.abs().max()) < 1e-2
