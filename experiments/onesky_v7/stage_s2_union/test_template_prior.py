"""Template flux priors: fits to synthetic photometry drawn from the hand templates predict SPHEREx fluxes past
the reddest band, where the interpolation prior stays flat."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import template_prior as tp  # noqa: E402
from catalog_scene import FluxPrior  # noqa: E402

BANDS = {"I_EXT_HSC": 0.777, "Z_EXT_HSC": 0.891, "Y": 1.081, "J": 1.367, "H": 1.771}
f64 = torch.float64


def _truth(model):
    import spectral_fit as sf
    from pair_system import pair_responses
    from spherex_joint_operator import make_shared_ln_lambda_grid

    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.4, lam_max_um=6.0, n_grid=2048, dtype=f64
    )
    ref = torch.linspace(*tp.REF_REST, dtype=f64)

    def flux(z, w, lam_um, sig_ln):
        n = z.size
        s = sf.spectra(model, torch.as_tensor(z, dtype=f64), torch.zeros(n, dtype=f64), ln_lam=ln_lam,
                       d_ln_lam=d_ln, ref_rest=ref, chunk=16)  # fmt: skip
        S = pair_responses(s, ln_lam, d_ln, torch.arange(n), torch.log(torch.as_tensor(lam_um, dtype=f64)),
                           torch.as_tensor(sig_ln, dtype=f64))  # fmt: skip
        return (S * torch.as_tensor(w, dtype=f64)).sum(-1).detach().numpy()

    return flux


def _photometry(flux, n=300, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    star = np.zeros(n, bool)
    star[: n // 5] = True
    z = np.where(star, 0.0, rng.uniform(0.05, 1.5, n))
    w = rng.dirichlet(np.full(4, 0.7), n) * np.exp(rng.uniform(0.0, 3.0, n))[:, None]
    free, true = {}, {}
    for b, lam in BANDS.items():
        t = flux(
            z, w, np.full(n, lam), np.full(n, tp.band_fwhm_frac(b) * tp.FWHM_TO_SIGMA)
        )
        s = noise * np.abs(t) + 1e-3 * np.abs(t).mean()
        free[b] = {"flux": t + rng.normal(size=n) * s, "sigma": s, "ln_lam": math.log(lam),
                   "seen": np.ones(n, bool)}  # fmt: skip
        true[b] = t
    return free, z, w, star


@pytest.fixture(scope="module")
def setup():
    from smacs_templates import make_smacs_four_latent_spectral_model

    model = make_smacs_four_latent_spectral_model(dtype=f64)
    flux = _truth(model)
    free, z, w, star = _photometry(flux)
    prior = tp.TemplatePrior(free, is_star=star, model=model, n_z=48, top=6, chunk=128)
    return model, flux, free, z, w, star, prior


def test_template_prior_predicts_past_the_reddest_band(setup):
    model, flux, free, z, w, star, prior = setup
    n = z.size
    idx = np.arange(n)
    for lam in (2.5, 3.5, 4.5):
        lq = np.full(n, lam)
        t = flux(z, w, lq, tp.spherex_sigma_ln(lq))
        m, v = prior(idx, lq)
        ok = t > 0
        q = m[ok] / t[ok]
        # the fitted templates hold the truth: the ratio is ~1 and the errors cover the residuals
        assert abs(np.median(q) - 1.0) < 0.1, (lam, np.median(q))
        zz = (m - t)[ok] / np.sqrt(v[ok])
        assert np.median(np.abs(zz)) < 1.5
        # the interpolation prior repeats the H flux: biased where the spectra fall or rise
        mi, _ = FluxPrior(free, 0.05)(idx, lq)
        assert np.median(np.abs(np.log(mi[ok] / t[ok]))) > np.median(np.abs(np.log(q)))
    assert prior.loo["galaxy"]["n"] > 0 and prior.loo["star"]["n"] > 0
    assert 0.0 <= prior.delta["galaxy"] < 0.2 and 0.0 <= prior.delta["star"] < 0.2
    assert set(prior.loo["galaxy"]["by_band"]) == set(BANDS)


def test_template_prior_unseen_source_is_free_and_state_round_trips(setup, tmp_path):
    model, flux, free, z, w, star, prior = setup
    free2 = {b: {**d, "seen": d["seen"].copy()} for b, d in free.items()}
    for d in free2.values():
        d["seen"][3] = False
    p2 = tp.TemplatePrior(free2, is_star=star, state=prior.state())
    m, v = p2(np.array([3, 4]), np.array([3.0, 3.0]))
    assert m[0] == 0.0 and np.isinf(v[0]) and np.isfinite(v[1])
    path = tmp_path / "prior.npz"
    prior.save(path)
    p3 = tp.TemplatePrior.load(path, free, is_star=star)
    idx, lq = np.arange(10), np.linspace(0.8, 4.9, 10)
    assert np.allclose(p3(idx, lq)[0], prior(idx, lq)[0])
    with pytest.raises(ValueError):
        tp.TemplatePrior(
            {b: free[b] for b in list(free)[:-1]}, is_star=star, state=prior.state()
        )


def test_density_model_reproduces_the_hand_templates(setup):
    model, flux, free, z, w, star, prior = setup
    from learned_rest_frame import LearnedRestFrameSpectra

    u = torch.linspace(math.log(0.1), math.log(12.0), 1200, dtype=f64)
    rho = LearnedRestFrameSpectra.from_templates(model).rest_density(u).detach().numpy()
    dm = tp.density_model(u.numpy(), rho, model)
    flux_d = _truth(dm)
    z, w = z[:40], w[:40]
    lq = np.full(z.size, 3.0)
    sg = tp.spherex_sigma_ln(lq)
    a, b = flux(z, w, lq, sg), flux_d(z, w, lq, sg)
    assert np.median(np.abs(b / a - 1.0)) < 0.05
