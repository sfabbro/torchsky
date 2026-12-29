"""What the light of a place in some bands tells of its light in another."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.experimental import _spectra

WAVE = torch.tensor([0.0015, 0.6, 1.15, 2.0, 3.56])  # an X-ray band with the others
WIDTH = torch.tensor([0.0005, 0.2, 0.22, 0.46, 0.79])


def curved_kinds() -> _spectra.Classes:
    """Two kinds that shift and one that stays, with smooth spectra, as the bands see them."""
    torch.manual_seed(3)
    kinds = _spectra.Spectra(moving=2, still=1, shapes=2)
    turns = torch.arange(1, 5) * kinds.grid[:, None]
    waves = torch.cat([turns.sin(), turns.cos()], 1)  # (R, 8)
    kinds.mean.data = 0.5 * torch.randn(3, 8) @ waves.T - 3
    kinds.shapes.data = 0.3 * (waves @ torch.randn(3, 8, 2))
    classes = kinds(WAVE, WIDTH)
    return classes._replace(
        **{k: getattr(classes, k).detach() for k in ("mean", "shapes", "rest", "odds")}
    )


def by_the_book(
    y: torch.Tensor,
    noise: torch.Tensor,
    classes: _spectra.Classes,
    known: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """From the covariance of all bands, with one of them left out at a time."""
    mean, shapes, rest, odds, sizes, steps = classes
    odds = odds + known[:, steps]
    own = torch.cat([r.expand(n, -1) for r, n in zip(rest, sizes, strict=True)])
    whole = shapes @ shapes.mT + torch.diag_embed(own)
    guess, far = [], []
    for t in range(len(WAVE)):
        o = [s for s in range(len(WAVE)) if s != t]
        known = whole[:, o][:, :, o] + torch.diag_embed(noise[:, None, o])  # (P, C, ..)
        root = torch.linalg.cholesky(known)
        away = torch.cholesky_solve((y[:, None, t, o] - mean[:, o])[..., None], root)
        lean = torch.cholesky_solve(whole[:, o, t][None, ..., None], root)
        to = whole[:, o, t]
        best = mean[:, t] + (to * away[..., 0]).sum(-1)
        left = whole[:, t, t] - (to * lean[..., 0]).sum(-1)
        chance = -((y[:, None, t, o] - mean[:, o]) * away[..., 0]).sum(-1) / 2
        chance = chance - root.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        share = torch.softmax(odds + chance, -1)
        light = (share * best.exp()).sum(-1)
        off = best.exp() / light[:, None] - 1
        guess.append(light.log())
        far.append((share * (off**2 + left * (1 + off) ** 2)).sum(-1))
    return torch.stack(guess, 1), torch.stack(far, 1)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_the_others_tell_what_their_covariance_tells(dtype):
    """The guess, its variance and the gradient of both: in torch, and in C++, which does
    this in single precision where it can."""
    classes = curved_kinds()
    which = torch.multinomial(classes.odds.exp(), 60, True)
    place = classes.mean[which] + 0.1 * torch.randn(60, 5)
    y = place[:, None] + 0.1 * torch.randn(60, 5, 5)
    noise = 10 ** (3 * torch.rand(60, 5) - 3)
    noise[torch.rand(60, 5) < 0.2] = 1e4  # nobody has seen these
    given = [x.double() for x in (y, noise, *classes[:4])]
    lean = [torch.randn(60, 5, dtype=torch.float64) for _ in range(2)]
    known = 3 * torch.randn(60, int(classes.steps.max()) + 1, dtype=torch.float64)
    found = []
    for rule, kind in ((by_the_book, torch.float64), (_spectra.hear, dtype)):
        x = [m.to(kind, copy=True).requires_grad_() for m in given]
        kinds = _spectra.Classes(*x[2:], *classes[4:])
        x.append(known.to(kind, copy=True).requires_grad_())
        guess, far = rule(x[0], x[1], kinds, x[-1])
        loss = (guess * lean[0]).sum() + (far.log1p() * lean[1]).sum()
        steps = [m.double() for m in torch.autograd.grad(loss, x)]
        steps[3] = steps[3].sum(1)  # the level is one for all bands
        found.append([guess.detach().double(), far.detach().double().log1p(), *steps])
    for want, got in zip(*found, strict=True):
        close = 1e-7 if dtype == torch.float64 else 0.02
        assert float((want - got).norm() / want.norm()) < close


def test_a_red_band_does_not_run_away_from_blue_ones():
    """Hydrogen can take all the light of a distant source in both blue bands. If it could
    be of any brightness, it would be brighter by ``e^60`` in the red one, and rule the
    mean of the light there."""
    wave, width = torch.tensor([0.6, 0.81, 2.0]), torch.tensor([0.2, 0.2, 0.46])
    classes = _spectra.Spectra().requires_grad_(False)(wave, width)
    light, noise = torch.full((1, 3, 3), -2.0), torch.tensor([[0.01, 0.01, 1e4]])
    guess, far = _spectra.hear(light, noise, classes)
    assert abs(float(guess[0, 2]) + 2) < 1
    assert float(far[0, 2]) < math.exp(5)


def test_a_faint_value_says_what_the_others_leave_open():
    """Light that the others expect far below the noise stays unknown. Light that they
    expect far above it is less than that, and a clear value is what it is."""
    value, noise = torch.tensor([0.0, 0.0, 100.0]), torch.ones(3)
    ahead, far = torch.tensor([-4.0, 4.0, 2.0]), torch.ones(3)
    log, vague = _spectra.seen_as(value, noise, ahead, far)
    assert float(vague[0]) > 1e3
    both = (log / vague + ahead / far) / (1 / vague + 1 / far)
    assert float(both[1]) < 1
    assert abs(float(log[2]) - math.log(100)) < 1e-3
    assert abs(float(vague[2]) - 1e-4) < 1e-5


def test_a_known_redshift_moves_the_odds_to_its_steps():
    """Between two steps both have a share. The odds of all steps keep their sum."""
    torch.manual_seed(4)
    spectra, still = _spectra.Spectra(), torch.tensor([False, False, True])
    steps = len(spectra.shift)
    spectra.odds.data, spectra.odd.data = torch.randn(4, steps), torch.randn(4)
    z = torch.expm1(torch.tensor([6.0, 6.5, 0.0], dtype=torch.float64) * _spectra.APART)
    more = _spectra.steps_of(z, torch.zeros_like(z), still, spectra)
    stays = steps * spectra.odd[:-1].exp().sum()[None]
    usual = torch.cat([spectra.odds.exp().sum(0), stays]).detach().double()
    want = torch.zeros(3, steps + 1, dtype=torch.float64)
    want[0, 6], want[1, 6:8], want[2, steps] = 1, 0.5, 1
    share = more[:, :-1] * usual / usual.sum()
    torch.testing.assert_close(share, want, rtol=0, atol=1e-3)
