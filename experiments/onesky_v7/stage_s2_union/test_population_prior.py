"""The prior learned from the field (population_prior.py): it finds the population, moves only the ambiguous
sources, and says how sure it is."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import population_prior as pp  # noqa: E402

DT = torch.float64


def _two_peaked(n, seed=0):
    """Sources of a population at z ~ 0.4 (class 0). Half of the faint ones have a second, equally deep minimum
    anywhere up to z = 2.2 (class 1); the other half, unambiguous, are what the population can be learned from. The
    first tenth are bright, with the true minimum alone, and lie anywhere."""
    rng = np.random.default_rng(seed)
    zg = pp.log_z_grid(2.5, 0.01)
    z = np.clip(rng.normal(0.4, 0.08, n), 0.02, None)
    bright = np.arange(n) < n // 10
    z[bright] = rng.uniform(0.1, 2.2, bright.sum())
    lz, u = np.log1p(zg), np.log1p(z)[:, None]
    alias = np.log1p(rng.uniform(0.0, 2.2, n))[:, None]
    single = bright | (rng.uniform(size=n) < 0.5)
    true = ((lz - u - 0.01 * rng.normal(size=(n, 1))) / 0.01) ** 2
    second = ((lz - alias) / 0.01) ** 2 + rng.normal(0, 1.5, (n, 1))
    chi2 = np.stack(
        [true, np.where(single[:, None], 1e4, second)], 2
    )  # (N, Z, 2 "dust" steps)
    cls = np.broadcast_to(np.arange(2), chi2.shape).copy()
    ab = np.where(bright, 17.0, 20.0) + rng.uniform(0, 0.4, n)
    return zg, z, bright, torch.as_tensor(chi2, dtype=DT), torch.as_tensor(cls), ab


def test_the_field_resolves_its_ambiguous_sources():
    zg, z, bright, chi2, cls, ab = _two_peaked(1500)

    def wrong(zh):
        return np.abs(zh - z) / (1 + z) > 0.15

    best = zg[chi2.amin(2).argmin(1).numpy()]
    r = pp.learn_prior(chi2, cls, zg, ab)
    out = pp.redshifts(r["posterior"], zg)
    assert (
        wrong(best)[~bright].mean() > 0.15
    )  # the deeper of two like minima is a coin toss
    assert wrong(out["z"])[~bright].mean() < 0.03
    # a source with one sharp minimum stays there, however rare its redshift
    assert not wrong(out["z"])[bright].any()
    assert (np.abs(out["z"] - best) / (1 + best))[
        bright
    ].max() < 0.0102  # one grid step
    assert torch.allclose(r["posterior"].sum((1, 2)), torch.ones(1500, dtype=DT))
    assert r["log_evidence"][-1] > r["log_evidence"][0]
    # the learned redshift histogram of the faint bin is the population's
    faint = r["p_z"][-1].numpy()
    at = np.floor(np.log1p(z[~bright]) / pp.LN_BIN).astype(int)
    truth = np.bincount(at, minlength=faint.size) / at.size
    assert np.abs(faint - truth).sum() < 0.4
    # stated and actual reliability agree
    p = out["peak_probability"]
    assert (p > 0).all() and (p < 1 + 1e-9).all()
    assert abs((1 - p[~bright]).mean() - wrong(out["z"])[~bright].mean()) < 0.05


def test_classes_and_grid():
    w = torch.zeros(1, 2, 2, 3, dtype=DT)
    w[0, 0, 0] = torch.tensor([2.0, 0.0, 0.0])
    w[0, 0, 1] = torch.tensor([5.0, 0.0, 0.0])
    w[0, 1, 0] = torch.tensor([1.0, 1.0, 1.0])
    w[0, 1, 1] = torch.tensor([10.0, 0.1, 0.0])
    c = pp.cell_classes(w)[0]
    assert c[0, 0] != c[0, 1]  # another dust step is another class
    assert c[0, 1] == c[1, 1]  # the same mix to a third, whatever the flux
    assert c[1, 0] not in (c[0, 0], c[0, 1])
    zg = pp.log_z_grid(2.5)
    assert zg[0] == 0 and zg[-1] >= 2.49 and np.allclose(np.diff(np.log1p(zg)), 0.004)
    with pytest.raises(ValueError, match="evenly spaced"):
        pp.learn_prior(torch.zeros(1, 3, 1), torch.zeros(1, 3, 1, dtype=torch.int64), np.array([0.0, 0.1, 0.2]), np.ones(1))  # fmt: skip
