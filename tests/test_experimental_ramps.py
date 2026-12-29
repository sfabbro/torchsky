"""Jumps in ramps: the fit against dense algebra, and hits in simulated exposures."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from torchsky.experimental import ramps
from torchsky.experimental.ramps import Readout, find_jumps, fit_ramps
from torchsky.quality import QualityBit

NOISE = 9.0  # electrons, of one read
SKY = 0.6  # electrons per second
READ = 10.7  # seconds


def exposure(
    readout: Readout,
    shape: tuple[int, int],
    *,
    integrations: int = 1,
    seed: int = 0,
    sky: Tensor | float = SKY,
    light: Tensor | None = None,
    noise: float = NOISE,
) -> Tensor:
    """Groups of a steady sky with Poisson and read noise, and ``light`` that falls in at some
    reads: ``(K, reads, H, W)`` electrons."""
    make = torch.Generator().manual_seed(seed)
    times = torch.tensor([t for group in readout.reads for t in group])
    steps = torch.diff(times, prepend=torch.zeros(1))
    mean = torch.as_tensor(sky).expand(shape) * steps[:, None, None]
    fallen = torch.poisson(mean.expand(integrations, -1, -1, -1), generator=make)
    if light is not None:
        fallen = fallen + light
    reads = fallen.cumsum(1)
    reads = reads + noise * torch.randn(reads.shape, generator=make)
    sizes = [len(group) for group in readout.reads]
    return torch.stack([part.mean(1) for part in reads.split(sizes, 1)], 1)


def covariance(readout: Readout, rate: float) -> Tensor:
    _, read, light, read_off, light_off = (
        t[:, 0] for t in readout._terms(torch.zeros((), dtype=torch.float64))
    )
    beside = read_off * NOISE**2 + light_off * rate
    out = torch.diag(read * NOISE**2 + light * rate)
    return out + torch.diag(beside, 1) + torch.diag(beside, -1)


def test_readout_covariance_matches_simulated_reads():
    readout = Readout.regular(5, READ, reads=4, skipped=1)
    groups = exposure(readout, (400, 500), sky=3.0)[0].double()
    dt = readout._terms(groups)[0]
    steps = torch.diff(groups.flatten(1), dim=0) / dt
    measured, computed = torch.cov(steps), covariance(readout, 3.0)
    assert torch.allclose(measured, computed, atol=0.02 * float(computed[0, 0]))
    # an offset of all times changes nothing
    later = Readout(tuple(tuple(t + 100.0 for t in g) for g in readout.reads))
    for a, b in zip(readout._terms(groups), later._terms(groups)):
        assert torch.allclose(a, b)


def test_readout_from_header_and_wrong_times():
    header = {"NGROUPS": 6, "TFRAME": 10.73677, "NFRAMES": 8, "GROUPGAP": 12}
    readout = Readout.from_header(header)
    assert len(readout.reads) == 6 and len(readout.reads[0]) == 8
    assert readout.reads[1][0] - readout.reads[0][0] == pytest.approx(214.7354)
    with pytest.raises(ValueError, match="rise"):
        Readout(((1.0,), (1.0,)))
    with pytest.raises(ValueError, match="two groups"):
        Readout(((1.0,),))


def test_solve_matches_dense_algebra():
    readout = Readout.regular(7, READ, reads=4, skipped=1)
    make = torch.Generator().manual_seed(1)
    n, pixels = 6, 40
    cov = covariance(readout, 1.7)
    d = 1.7 + torch.randn(n, pixels, generator=make, dtype=torch.float64)
    use = torch.rand(n, pixels, generator=make) > 0.2
    s = ramps._solve(
        d,
        use,
        cov.diagonal()[:, None].expand(n, pixels),
        cov.diagonal(1)[:, None].expand(n - 1, pixels),
    )
    tested = 0
    for k in range(pixels):
        q = use[:, k].nonzero()[:, 0]
        if len(q) < 4:
            continue
        tested += 1
        w, y = torch.linalg.inv(cov[q][:, q]), d[q, k]
        one = torch.ones_like(y)
        total = one @ w @ one
        rate = one @ w @ y / total
        chi2 = (y - rate) @ w @ (y - rate)
        assert torch.allclose(s.rate[k], rate)
        assert torch.allclose(s.variance[k], 1 / total)
        assert torch.allclose(s.chi2[k], chi2)
        for m, i in enumerate(q):
            # a jump in one step, with the rate as the other unknown
            alone = torch.eye(len(q), dtype=torch.float64)[m]
            x = torch.stack((one, alone), 1)
            errors = torch.linalg.inv(x.T @ w @ x)
            fit = errors @ x.T @ w @ y
            assert torch.allclose(s.jump[i, k], fit[1])
            assert torch.allclose(s.error[i, k], errors[1, 1].sqrt())
            if m + 1 < len(q) and q[m + 1] == i + 1:
                after = torch.eye(len(q), dtype=torch.float64)[m + 1]
                x = torch.stack((one, alone, after), 1)
                left = y - x @ torch.linalg.solve(x.T @ w @ x, x.T @ w @ y)
                assert torch.allclose(s.pair[i, k], chi2 - left @ w @ left)
    assert tested > 20


def test_rates_are_unbiased_and_their_variance_is_right():
    readout = Readout.regular(8, READ, reads=2, skipped=3)
    groups = exposure(readout, (300, 300), sky=2.0)[0]
    found = find_jumps(groups, readout, NOISE)
    off = (found.rate - 2.0) / found.variance.sqrt()
    assert abs(float(off.mean())) < 0.03
    assert float(off.std()) == pytest.approx(1.0, abs=0.02)
    sigma = float(found.variance.sqrt().mean())
    assert abs(float(found.rate.mean()) - 2.0) < 0.02 * sigma
    assert float(found.rate.std()) == pytest.approx(sigma, rel=0.02)
    # nothing is there to find
    assert float((found.usable & ~found.good).float().mean()) < 2e-5
    assert not found.quality.any()


@pytest.mark.parametrize(
    ("reads", "skipped", "groups"), [(1, 0, 3), (1, 0, 8), (5, 0, 8)]
)
def test_noise_rises_as_often_as_it_falls(reads, skipped, groups):
    # Few electrons in a step: 20 too many are less rare than 20 too few.
    readout = Readout.regular(groups, READ, reads, skipped)
    x = exposure(readout, (512, 512), sky=2.0 / reads, noise=3.0)[0]
    d, u = torch.diff(x, dim=0) / readout._terms(x)[0][..., None], x[1:] > -torch.inf
    z = ramps._strengths(
        d.flatten(1),
        u.flatten(1),
        torch.full((512 * 512,), 9.0),
        d.median(0).values.flatten(),
        torch.zeros(512 * 512),
        readout,
    )
    for level in (2.0, 3.0):
        chance = math.erfc(level / 2**0.5) / 2 * z.numel()
        for side in (z, -z):
            assert (
                abs(int((side > level).sum()) - chance)
                < 5 * chance**0.5 + 0.02 * chance
            )


@pytest.mark.parametrize(
    ("reads", "skipped", "groups"), [(1, 0, 4), (1, 1, 10), (4, 1, 6), (8, 7, 8)]
)
def test_hits_are_left_out_and_the_rate_is_kept(reads, skipped, groups):
    readout = Readout.regular(groups, READ, reads=reads, skipped=skipped)
    total = sum(len(g) for g in readout.reads)
    shape = (256, 256)
    make = torch.Generator().manual_seed(5)
    light = torch.zeros(2, total, *shape)
    # hits of 400 electrons with a fainter neighbour of 60
    many = 400
    k = torch.randint(0, 2, (many,), generator=make)
    t = torch.randint(1, total, (many,), generator=make)
    y, x = (torch.randint(2, 254, (many,), generator=make) for _ in range(2))
    light[k, t, y, x] = 400.0
    light[k, t, y, x + 1] += 60.0
    data = exposure(readout, shape, integrations=2, light=light, seed=6)
    clean = exposure(readout, shape, integrations=2, seed=6)
    found = find_jumps(data, readout, NOISE)
    assert found.rate.shape == (2, *shape)
    assert found.good.shape == (2, groups - 1, *shape)
    # Nearly all bright pixels are found, and with them most of the faint ones.
    assert float(found.hit[k, y, x].float().mean()) > 0.97
    assert float(found.hit[k, y, x + 1].float().mean()) > 0.4
    assert float(found.log_odds().amax(1)[k, y, x].median()) > 4.0
    # Little else is left out, and the rates come out as they do without hits.
    assert int(found.hit.sum()) < 3 * many
    kept = torch.isfinite(found.variance[k, y, x])
    off = (found.rate - SKY)[k, y, x] / found.variance[k, y, x].sqrt()
    assert abs(float(off[kept].median())) < 0.25
    assert float(off[kept].abs().quantile(0.95)) < 3.5
    before = fit_ramps(clean, readout, NOISE)
    change = (found.rate - before.rate).abs() / before.variance.sqrt()
    assert float((change[~found.hit] > 1.0).float().mean()) < 1e-3


def test_a_hit_in_the_middle_of_an_averaged_group_with_few_steps():
    # two of four steps hold it, and the two that do not are the lower ones
    readout = Readout.regular(5, READ, reads=2)
    light = torch.zeros(10, 64, 64)
    light[3, 20, 20:30] = 1000.0
    found = find_jumps(exposure(readout, (64, 64), light=light)[0], readout, NOISE)
    assert (~found.good[:2, 20, 20:30]).all()
    assert found.good[2:, 20, 20:30].all()
    off = (found.rate - SKY)[20, 20:30] / found.variance[20, 20:30].sqrt()
    assert float(off.abs().max()) < 4.0


def test_a_step_down_is_left_out_as_well():
    readout = Readout.regular(8, READ)
    light = torch.zeros(8, 64, 64)
    light[4, 30, 30] = -2000.0
    found = find_jumps(exposure(readout, (64, 64), light=light)[0], readout, NOISE)
    assert found.good[:, 30, 30].tolist() == [True] * 3 + [False] + [True] * 3


def test_a_lone_rise_that_noise_makes_as_often_is_kept():
    # pixels that jump up and down by six times the noise
    readout = Readout.regular(6, READ)
    make = torch.Generator().manual_seed(2)
    light = torch.zeros(6, 256, 256)
    y, x = (torch.randint(0, 256, (1200,), generator=make) for _ in range(2))
    light[3, y, x] = 4.6 * NOISE * torch.where(torch.arange(1200) % 2 == 0, 1.0, -1.0)
    lonely = find_jumps(exposure(readout, (256, 256), light=light)[0], readout, NOISE)
    odds = lonely.log_odds()[2, y[::2], x[::2]]
    # the same rise beside a strong hit
    light = torch.zeros(6, 256, 256)
    at = torch.arange(8, 248, 8)
    light[3, at[:, None], at] = 3000.0
    light[3, at[:, None], at + 1] = 4.6 * NOISE
    beside = find_jumps(exposure(readout, (256, 256), light=light)[0], readout, NOISE)
    assert float(odds.median()) < 0.0
    assert float(beside.log_odds()[2, at[:, None], at + 1].median()) > 1.0


def test_a_faint_rise_after_a_strong_hit_is_its_afterglow():
    readout = Readout.regular(10, READ)
    make = torch.Generator().manual_seed(4)
    light = torch.zeros(10, 256, 256)
    # pixels that jump up and down on their own
    y, x = (torch.randint(0, 256, (2000,), generator=make) for _ in range(2))
    t = torch.randint(1, 10, (2000,), generator=make)
    light[t, y, x] = 6.0 * NOISE * torch.where(torch.arange(2000) % 2 == 0, 1.0, -1.0)
    # and hits that shine up again two steps later
    at = torch.arange(6, 250, 6)
    light[:, at[:, None], at] = 0.0
    light[3, at[:, None], at] = 4000.0
    light[5, at[:, None], at] = 6.0 * NOISE
    found = find_jumps(exposure(readout, (256, 256), light=light)[0], readout, NOISE)
    odds = found.log_odds()
    assert float(odds[2, at[:, None], at].min()) > 4.0
    assert float(odds[4, at[:, None], at].median()) > 1.0
    up = (t > 1) & (torch.arange(2000) % 2 == 0)
    assert float(odds[(t - 1)[up], y[up], x[up]].median()) < 0.0


def test_a_star_that_moves_and_fills_its_pixels_is_no_hit():
    # stars of 100 to 6000 electrons per second, sharper than the pixels
    readout = Readout.regular(5, READ)
    make = torch.Generator().manual_seed(4)
    side, count = 256, 150
    at = torch.randint(8, side - 8, (2, count, 1, 1), generator=make)
    place = at + torch.rand(2, count, 1, 1, generator=make) - 0.5
    flux = 100 * 60 ** torch.rand(count, 1, 1, generator=make)
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")

    def stars(shift: Tensor) -> Tensor:
        away = (y - place[0] - shift[0]) ** 2 + (x - place[1] - shift[1]) ** 2
        return (flux * torch.exp(-away / 1.1)).sum(0) / 3.5 + SKY

    # each step has its own pointing, and bright pixels slow down as they fill
    shift = 0.015 * torch.randn(5, 2, generator=make)
    light = torch.stack([stars(s) * (1 - 0.01 * k) for k, s in enumerate(shift)]) * READ
    fallen = torch.poisson(light, generator=make)
    hit = (light[0] > 3000) & (torch.rand(side, side, generator=make) < 0.1)
    fallen[2] += hit * light[0]
    groups = fallen.cumsum(0) + NOISE * torch.randn(fallen.shape, generator=make)

    found = find_jumps(groups, readout, NOISE)

    bright = light[0] > 1000
    assert int(bright.sum()) > 500 and int(hit.sum()) > 20
    assert float(found.hit[bright & ~hit].float().mean()) < 0.01
    assert float((~found.good[1])[hit].float().mean()) > 0.9
    rate = stars(torch.zeros(2))
    assert float((found.rate / rate)[bright].median()) == pytest.approx(0.98, abs=0.01)


def test_stripes_of_the_readout_do_not_hide_hits_or_make_them():
    readout = Readout.regular(6, READ)
    make = torch.Generator().manual_seed(3)
    light = torch.zeros(6, 128, 256)
    light[3, 64, 100] = 900.0
    groups = exposure(readout, (128, 256), light=light)[0]
    row = 60.0 * torch.randn(6, 128, 2, generator=make)
    striped = groups + row.repeat_interleave(128, -1)
    amplifiers = [(0, 128), (128, 256)]
    found = find_jumps(striped, readout, NOISE, amplifiers=amplifiers)
    assert not found.good[2, 64, 100]
    assert int((found.usable & ~found.good).sum()) < 6
    turned = find_jumps(striped.mT, readout, NOISE, amplifiers=amplifiers, rows="y")
    assert torch.equal(turned.good.mT, found.good)
    assert torch.allclose(turned.rate.mT, found.rate)


# As Roman reads: a few reads alone at both ends, and long averages between them.
UNEVEN = Readout(
    tuple(
        tuple(3.16 * read for read in reads)
        for reads in ((1,), (2, 3), range(4, 14), range(14, 30), range(30, 34), (34,))
    )
)


def test_weights_say_how_much_a_step_tells():
    even = Readout.regular(6, READ)
    x = exposure(even, (64, 64))[0]
    d, u = ramps._steps(x, even), x[1:] > -torch.inf
    weights = ramps._weights(d, u, torch.full((64, 64), NOISE**2), even)
    assert weights.alone is None
    x = exposure(UNEVEN, (64, 64))[0]
    d, u = ramps._steps(x, UNEVEN), x[1:] > -torch.inf
    weights = ramps._weights(d, u, torch.full((64, 64), NOISE**2), UNEVEN)
    # the rate that fits best is the sum of the steps with these weights
    fit = fit_ramps(x, UNEVEN, NOISE, level=torch.full((64, 64), SKY))
    rate = (weights.together[:, None, None] * d).sum(0)
    assert torch.allclose(rate, fit.rate, atol=2e-3)
    assert weights.alone is not None
    assert weights.alone.argmax() == 2 and float(weights.alone.sum()) == pytest.approx(
        1.0
    )


def test_median_with_weights():
    x = torch.tensor([[5.0, 1.0], [1.0, 2.0], [3.0, 9.0], [2.0, 7.0]])
    use = torch.tensor([[True, True], [True, True], [True, True], [True, False]])
    even = torch.full((4,), 0.25)
    assert ramps._middle(x, use, even).tolist() == ramps._middle(x, use).tolist()
    assert ramps._middle(x, use, torch.tensor([0.6, 0.1, 0.1, 0.2])).tolist() == [5, 1]
    assert ramps._middle(x, use & False, even).tolist() == [0.0, 0.0]


def test_steps_of_uneven_length_in_a_field_of_stars():
    # The short steps are noisy and the long ones are not. That is no change of the light.
    make = torch.Generator().manual_seed(2)
    side, count = 512, 4000
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    sky = torch.full((side, side), SKY)
    at = side * torch.rand(2, count, generator=make)
    flux = 3.0 / torch.rand(count, generator=make)
    for a, b, f in zip(*at.tolist(), flux.clamp_max(3e3).tolist()):
        near = tuple(slice(max(0, int(c) - 9), int(c) + 10) for c in (a, b))
        r2 = (y[near] - a) ** 2 + (x[near] - b) ** 2
        sky[near] += f * torch.exp(-r2 / 4.0) / 12.6
    # hits at all times, on two pixels each
    many, total = 600, sum(len(group) for group in UNEVEN.reads)
    light = torch.zeros(total, side, side)
    t = torch.randint(1, total, (many,), generator=make)
    v, h = (torch.randint(0, side - 1, (many,), generator=make) for _ in range(2))
    light[t, v, h] = light[t, v, h + 1] = 700.0
    groups = exposure(UNEVEN, (side, side), sky=sky, light=light, seed=3)[0]
    amplifiers = [(a, a + 128) for a in range(0, side, 128)]

    found = find_jumps(groups, UNEVEN, NOISE, amplifiers=amplifiers)

    hit = light.any(0)
    assert float(found.hit[hit].float().mean()) > 0.97
    beside = torch.nn.functional.max_pool2d(hit.float()[None], 3, 1, 1)[0] > 0
    assert float(found.hit[~beside].float().mean()) < 1e-4
    off = (found.rate - sky) / found.variance.sqrt()
    assert 1.4826 * float(off[~hit].abs().median()) == pytest.approx(1.0, abs=0.02)
    assert float((off[hit].abs() > 5.0).float().mean()) < 0.03


def test_a_hit_late_in_a_long_average_is_in_the_step_before_as_well():
    # Two of sixteen reads have the hit. That is four standard deviations in the step before.
    make = torch.Generator().manual_seed(6)
    v, h = (torch.randint(0, 255, (500,), generator=make) for _ in range(2))
    light = torch.zeros(34, 256, 256)
    light[27, v, h] = 700.0
    found = find_jumps(exposure(UNEVEN, (256, 256), light=light)[0], UNEVEN, NOISE)
    hit = light[27] > 0
    assert not found.good[3, hit].any()
    assert float(found.good[2, hit].float().mean()) < 0.2
    off = (found.rate - SKY)[hit] / found.variance[hit].sqrt()
    assert abs(float(off.median())) < 0.3


def test_levels_of_the_readout_leave_the_sky_as_it_is():
    # the level of a row is known worst in the shortest steps, and they say least about the sky
    groups = exposure(UNEVEN, (256, 128))[0]
    found = find_jumps(groups, UNEVEN, NOISE)
    fit = fit_ramps(groups, UNEVEN, NOISE)
    change = (found.rate - fit.rate).median(1).values
    assert float(change.std() / fit.variance.sqrt().median()) < 0.02


def test_a_telescope_that_moves_is_no_detector_that_drifts():
    readout = Readout.regular(6, READ)
    make = torch.Generator().manual_seed(8)
    light = 40.0 * (torch.rand(16, 16, generator=make) < 0.2).float()
    light = light.repeat_interleave(16, 0).repeat_interleave(16, 1)
    moved = torch.stack([light.roll(8 * max(0, k - 3), 1) for k in range(6)])
    groups = torch.poisson((SKY + moved) * READ, generator=make).cumsum(0)
    groups = groups + NOISE * torch.randn(groups.shape, generator=make)
    d, u = ramps._steps(groups, readout), groups[1:] > -torch.inf
    noise2 = torch.full((256, 256), NOISE**2)
    added = ramps._levelled(groups, u, noise2, readout, [(0, 256)])[2]
    assert not added.share.any() and d.shape == (5, 256, 256)


def test_wide_faint_light_is_found():
    readout = Readout.regular(12, READ)
    y, x = torch.meshgrid(torch.arange(200.0), torch.arange(200.0), indexing="ij")
    light = torch.zeros(12, 200, 200)
    r2 = (y - 90) ** 2 + (x - 120) ** 2
    # at its centre as bright as the noise of one step
    light[6] = 14.0 * torch.exp(-r2 / (2 * 12.0**2))
    data = exposure(readout, (200, 200), light=torch.poisson(light))[0]
    found = find_jumps(data, readout, NOISE)
    out = found.usable & ~found.good
    assert float(out[5][r2 < 10**2].float().mean()) > 0.9
    assert float(out[5][r2 > 45**2].float().mean()) < 0.01
    assert float(out[[0, 1, 2, 9, 10]].float().mean()) < 0.002


def test_groups_that_are_not_to_be_used():
    readout = Readout.regular(6, READ)
    light = torch.zeros(6, 64, 64)
    light[2, 10, 10] = 5e4
    groups = exposure(readout, (64, 64), light=light)[0]
    mask = torch.ones_like(groups, dtype=torch.bool)
    # a full well from the third group on, and a pixel that is full at once
    mask[2:, 10, 10] = False
    mask[1:, 40, 40] = False
    noise = torch.full((64, 64), NOISE)
    noise[5, 5] = torch.nan
    found = find_jumps(groups, readout, noise, mask=mask)
    assert found.good[:, 10, 10].tolist() == [True, False, False, False, False]
    assert not found.hit[10, 10] and torch.isfinite(found.variance[10, 10])
    assert not found.quality[10, 10]
    for y, x in ((40, 40), (5, 5)):
        assert int(found.quality[y, x]) == int(QualityBit.INVALID_VARIANCE)
        assert torch.isinf(found.variance[y, x]) and found.rate[y, x] == 0
    # where hits took all steps, the pixel says so
    light = torch.zeros(3, 64, 64)
    marks = find_jumps(exposure(Readout.regular(3, READ), (64, 64), light=light)[0],
                       Readout.regular(3, READ), NOISE).groups()  # fmt: skip
    assert marks.shape == (3, 64, 64) and not marks[0].any()


def test_fit_keeps_gradients():
    readout = Readout.regular(5, 1.0, reads=2, skipped=1)
    groups = exposure(readout, (2, 3))[0].double().requires_grad_()
    good = torch.ones(4, 2, 3, dtype=torch.bool)
    good[1, 0, 0] = good[:, 1, 1] = False
    level = torch.full((2, 3), 0.8, dtype=torch.float64)

    def rate(x: Tensor) -> Tensor:
        return fit_ramps(x, readout, NOISE, good=good, level=level).rate

    assert torch.autograd.gradcheck(rate, groups)


def test_wrong_input_is_refused():
    readout = Readout.regular(4, READ)
    groups = torch.zeros(4, 8, 8)
    with pytest.raises(ValueError, match="3 groups, but readout has 4"):
        find_jumps(groups[:3], readout, NOISE)
    with pytest.raises(ValueError, match=r"\(N, H, W\)"):
        find_jumps(groups[0], readout, NOISE)
    with pytest.raises(ValueError, match="rows"):
        find_jumps(groups, readout, NOISE, rows="z")
    with pytest.raises(ValueError, match="amplifiers"):
        find_jumps(groups, readout, NOISE, amplifiers=[(0, 9)])


@pytest.mark.parametrize("name", ["cuda", "mps"])
def test_the_same_on_another_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    readout = Readout.regular(6, READ, reads=2)
    light = torch.zeros(12, 96, 96)
    light[5, 40, 40:44] = 800.0
    groups = exposure(readout, (96, 96), light=light)[0]
    here = find_jumps(groups, readout, NOISE)
    there = find_jumps(groups.to(name), readout, NOISE)
    assert there.rate.device.type == name
    assert float((here.good != there.good.cpu()).float().mean()) < 1e-4
    same = (here.good == there.good.cpu()).all(0)
    assert torch.allclose(here.rate[same], there.rate.cpu()[same], atol=1e-3)
