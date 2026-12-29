"""Starting spectra learned from published libraries: the shipped shapes and the factorisation that makes them."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import published_templates as pt  # noqa: E402
from learned_rest_frame import LearnedRestFrameSpectra  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402


def test_shipped_shapes_carry_the_old_population_bump_at_its_rest_wavelength():
    m = pt.published_start()
    assert m.K == 4 and np.allclose(m.latent_comb_weights().sum(1).detach(), 1.0)
    u = torch.linspace(math.log(0.9), math.log(2.2), 2000, dtype=torch.float64)
    rho = m.rest_density(u, continuum_only=True).detach().numpy()
    lam = np.exp(u.numpy())
    peak = lam[rho.argmax(1)]
    # H- opacity minimum: old populations and cool stars peak near 1.6-1.7 um in f_nu
    assert ((peak > 1.58) & (peak < 1.75)).sum() >= 2
    fit = json.loads(pt.SHIPPED.read_text())["relative_rms_error"]
    assert fit["galaxies_0.35_5um_cross_validated"]["median"] < 0.07


def test_smoothness_prior_is_centred_on_the_start():
    hand = make_smacs_four_latent_spectral_model()
    m = pt.published_start(attenuation_of=hand)
    assert float(m.roughness().detach()) == 0.0
    assert torch.equal(m.atten_raw, hand.atten_raw)
    with torch.no_grad():
        m.latent_logits[:, 40] += 0.5  # a spike is a rough change
    assert float(m.roughness().detach()) > 1e-4
    free = LearnedRestFrameSpectra.from_templates(hand)
    assert free.rough_ref is None and float(free.roughness().detach()) > 0  # as before


def test_factorisation_recovers_mixtures_of_two_shapes():
    model = LearnedRestFrameSpectra(2)
    u = pt.fit_grid(model)
    lam = np.exp(u)
    a = np.exp(-0.5 * ((u - math.log(0.5)) / 0.6) ** 2) + 0.02
    b = np.exp(-0.5 * ((u - math.log(1.8)) / 0.5) ** 2) + 0.02
    mix = np.random.default_rng(0).uniform(0, 1, 40)[:, None]
    X = np.array([pt.on_grid(lam, f / lam**2, u) for f in mix * a + (1 - mix) * b])
    W = pt.learn_shapes(X, np.zeros(40, bool), model, u, 2, iters=300)
    assert W.shape == (2, model.comb_centers.numel()) and (W > 0).all()
    e = pt.relative_error(W @ pt.basis(model, u), X, u, 0.35, 5.0)
    assert np.median(e) < 0.03


def test_split_shapes_describe_their_own_kind():
    kinds = pt.shape_kinds()
    assert kinds.tolist() == ["galaxy"] * 4 + ["star"] * 3
    assert pt.shape_kinds(pt.SHIPPED).tolist() == ["any"] * 4
    m = pt.published_start(pt.SPLIT)
    assert m.K == 7 and np.allclose(m.latent_comb_weights().sum(1).detach(), 1.0)
    fit = json.loads(pt.SPLIT.read_text())["relative_rms_error"]
    assert fit["galaxies_0.35_5um_cross_validated"]["median"] < 0.06
    assert fit["stars_0.75_5um_cross_validated"]["median"] < 0.02
    # hydrogen recombination and PAH bands belong to galaxies: no star shape glows at 3.3 um above its neighbourhood
    u = torch.log(torch.tensor([3.0, 3.3, 3.6], dtype=torch.float64))
    r = m.rest_density(u).detach().numpy()
    bump = r[:, 1] / np.sqrt(r[:, 0] * r[:, 2])
    assert bump[kinds == "galaxy"].max() > 1.3 and bump[kinds == "star"].max() < 1.1


def test_one_kind_alone_is_weighed_evenly():
    model = LearnedRestFrameSpectra(1)
    u = pt.fit_grid(model)
    X = np.exp(-0.5 * ((u - math.log(1.0)) / 0.5) ** 2)[None] + 0.02
    for star in (np.zeros(1, bool), np.ones(1, bool)):
        assert np.isfinite(pt.learn_shapes(X, star, model, u, 1, iters=20)).all()
