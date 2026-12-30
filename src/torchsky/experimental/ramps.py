"""Jumps in ramps: cosmic rays on detectors that are read while they collect light.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Use.** Detectors of the near and mid infrared, as those of JWST, Roman and Hubble's WFC3, are
read many times without a reset. The charge of a pixel climbs steadily, and a cosmic ray is a sudden
step in it. :func:`find_jumps` takes the groups of one or more integrations and gives
:class:`Jumps`: which steps between neighbouring groups are clean, how likely each one is to
hold a hit, and the rate of each pixel from its clean steps alone, with its variance.
:func:`fit_ramps` fits the rate only, and keeps gradients. :class:`Readout` says when the
detector was read.

A pixel that was hit is not lost. It keeps the rate of the steps before and after the hit, and
its variance says what the hit cost. So nothing is filled in, and only a pixel that has no clean
step left is flagged.

**How it works.** The steps between groups are fitted with a steady rate and all their noise:
that of the light, which adds up, and that of the reads, which two neighbouring steps share. Both
go into a tridiagonal covariance, so the best rate, and what each step would be if it alone held
a jump, follow exactly and in linear time (Brandt 2024, https://arxiv.org/abs/2404.01326). Then
four things are read from the exposure itself:

- Noise falls as often as it rises, and hits only rise. The count of falls therefore says how many
  of the rises are chance, for each strength and for each strength of the neighbours and of the
  earlier hits of the same pixel. A pixel beside a strong hit is left out from two standard
  deviations on, and a lone one of four, which is nearly always noise, is kept.
- A telescope is never quite still, so the sides of a star get brighter and fainter from step to
  step, and full pixels lose charge to those around them. By how much is measured on the steep
  places of the image, and a steady drift of that size is no hit.
- What the readout adds to whole rows of an amplifier is taken off step by step. The sky does not
  change from one step to the next, so nothing of the sky goes with it. Steps may be short or long,
  and each counts by what it tells.
- Light that comes suddenly but is spread too thin to see in a pixel, as the wings of a snowball
  or a shower on MIRI, is searched for in wider and wider boxes.

**Conventions.** Groups are in electrons, corrected for bias and linearity but not fitted. ``K``
integrations of ``N`` groups have ``N - 1`` steps each. Rates are in electrons per unit of time of
:class:`Readout`. A mask is ``True`` for values to use.

**Promotion needs**: trials on real ramps of Roman, and on whole programs of JWST.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ..device import _to
from ..quality import QualityBit

__all__ = ["Jumps", "RampFit", "Readout", "find_jumps", "fit_ramps"]

# A step that is further off than this many standard deviations is left out, up or down. Noise
# does that once in 3.5 million steps.
_LEVEL = 5.0
# -2 ln of the chance that a step holds a hit, of the chance that a pixel falls, and of one more
# free number. They decide only where one half of a ramp disagrees with the other.
_HIT, _FALL, _SIZE = 14.0, 28.0, 6.0
# How far the rate of a pixel beside brighter or fainter ones may drift during a ramp, in units
# of what it changes from step to step.
_DRIFT = 3.0
# Pixels are put in classes by their contrast, in units of the noise of one step.
_STEEP = (30.0, 60.0, 120.0)
# Steps are counted by their strength, and by the strongest of the four pixels beside and of the
# four across the corners, all in standard deviations.
_STRENGTH = (*(0.5 * k for k in range(16)), 8.0, 10.0, 13.0, 17.0, 25.0, 40.0, 80.0)
_BESIDE, _ACROSS = (2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 1000.0), (3.0, 10.0, 100.0)
# And by the strongest earlier step of the same pixel, or the next one if a hit can be in both.
_BEFORE = (10.0, 100.0, 1000.0)
_KINDS = (len(_BESIDE) + 1) * (len(_ACROSS) + 1) * (len(_BEFORE) + 1)
# Wide light is searched for in boxes of so many cells, on cells of so many pixels. It is left out
# if it is brighter than this share of the noise of one pixel in one step.
_BOXES, _FAINT = ((2, (3, 7)), (6, (5,))), 0.25
# What is usual in a box is the median of this many steps.
_SPAN = 7
# Pixels that a processor works on at once, so that they stay in its cache.
_CHUNK = 1 << 16


@dataclass(frozen=True)
class Readout:
    """When a detector was read.

    Attributes:
        reads: for each group the times of the reads that were averaged into it.
    """

    reads: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        times = [t for group in self.reads for t in group]
        if len(self.reads) < 2 or not all(self.reads):
            raise ValueError(
                "a ramp needs two groups or more, of one read or more each"
            )
        if any(b <= a for a, b in zip(times[:-1], times[1:])):
            raise ValueError("the times of the reads must rise")

    @classmethod
    def regular(
        cls, groups: int, read_time: float, reads: int = 1, skipped: int = 0
    ) -> Readout:
        """Groups of ``reads`` reads each, with ``skipped`` reads thrown away between them."""
        step = reads + skipped
        return cls(
            tuple(
                tuple(read_time * (g * step + k + 1) for k in range(reads))
                for g in range(groups)
            )
        )

    @classmethod
    def from_header(cls, header: Mapping[str, Any]) -> Readout:
        """From the primary header of a file of JWST, in seconds.

        Raises:
            KeyError: if ``NGROUPS``, ``TFRAME``, ``NFRAMES`` or ``GROUPGAP`` is missing.
        """
        return cls.regular(
            int(header["NGROUPS"]),
            float(header["TFRAME"]),
            int(header["NFRAMES"]),
            int(header["GROUPGAP"]),
        )

    def _skew(self, like: Tensor) -> Tensor:
        """``(n, 1)`` third cumulant of the steps per unit of time, for a rate of one.

        Light that comes while the reads of a group are averaged counts in part.
        """
        out = []
        for a, b in zip(self.reads[:-1], self.reads[1:]):
            dt = sum(b) / len(b) - sum(a) / len(a)
            total = b[0] - a[-1]
            for r, up in ((a, True), (b, False)):
                for k in range(1, len(r)):
                    part = k if up else len(r) - k
                    total += (r[k] - r[k - 1]) * (part / len(r)) ** 3
            out.append(total / dt**3)
        return torch.tensor(out, dtype=like.dtype, device=like.device)[:, None]

    def _terms(self, like: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Times between groups, and the covariance of the steps per unit of time.

        Returns:
            The times, what a read noise of one adds to the diagonal, what a rate of one adds to
            it, and the same two for the elements next to the diagonal.
        """
        count = [len(r) for r in self.reads]
        mean = [sum(r) / len(r) for r in self.reads]
        # the time that counts for the noise of the light in an average of reads
        tau = [
            sum((2 * (len(r) - k) - 1) * t for k, t in enumerate(r)) / len(r) ** 2
            for r in self.reads
        ]
        steps = [b - a for a, b in zip(mean[:-1], mean[1:])]
        n = len(steps)
        out = (
            steps,
            [(1 / count[i] + 1 / count[i + 1]) / steps[i] ** 2 for i in range(n)],
            [(tau[i] + tau[i + 1] - 2 * mean[i]) / steps[i] ** 2 for i in range(n)],
            [-1 / count[i] / (steps[i - 1] * steps[i]) for i in range(1, n)],
            [(mean[i] - tau[i]) / (steps[i - 1] * steps[i]) for i in range(1, n)],
        )
        a, b, c, d, e = (
            torch.tensor(t, dtype=like.dtype, device=like.device)[:, None] for t in out
        )
        return a, b, c, d, e

    def _places(self, like: Tensor) -> Tensor:
        """``(n, 1)`` the middle of each step in time, from -1 for the first to 1 for the last."""
        mean = [sum(r) / len(r) for r in self.reads]
        middle = [(a + b) / 2 for a, b in zip(mean[:-1], mean[1:])]
        t = torch.tensor(middle, dtype=torch.float64)
        t = 2 * (t - t[0]) / (t[-1] - t[0]) - 1 if len(t) > 1 else t * 0
        return _to(t, like.device, like.dtype)[:, None]


class RampFit(NamedTuple):
    """A steady rate for each pixel.

    Attributes:
        rate: electrons per unit of time.
        variance: that of the rate, from the noise of the reads and of the light. Infinite for a
            pixel with no clean step.
        chi2: how far the clean steps are from the rate, with ``count - 1`` degrees of freedom.
        count: clean steps.
    """

    rate: Tensor
    variance: Tensor
    chi2: Tensor
    count: Tensor


@dataclass(frozen=True)
class Jumps:
    """What :func:`find_jumps` found. ``K`` is missing if there was one integration only.

    Attributes:
        rate: ``(K, H, W)`` electrons per unit of time, from the clean steps.
        variance: ``(K, H, W)`` that of the rate. Infinite where there is no rate.
        quality: ``(K, H, W)`` bits of :class:`torchsky.quality.QualityBit`, for the pixels that
            have no rate only: ``COSMIC_RAY`` if hits took it, and ``INVALID_VARIANCE`` for all.
        good: ``(K, N - 1, H, W)`` the clean steps.
        usable: ``(K, N - 1, H, W)`` the steps that could be judged.
        scaled_log_odds: ``(K, N - 1, H, W)`` how likely each step is to hold a hit, as log odds
            in sixteenths. See :meth:`log_odds`.
    """

    rate: Tensor
    variance: Tensor
    quality: Tensor
    good: Tensor
    usable: Tensor
    scaled_log_odds: Tensor

    @property
    def hit(self) -> Tensor:
        """``(K, H, W)`` pixels in which at least one step was left out."""
        return (self.usable & ~self.good).any(-3)

    def log_odds(self) -> Tensor:
        """``(K, N - 1, H, W)`` natural log of the odds that a step holds a hit, -8 to 8."""
        return self.scaled_log_odds.to(torch.float32) / 16.0

    def groups(self) -> Tensor:
        """``(K, N, H, W)`` groups that follow a jump, as JWST marks them in ``GROUPDQ``."""
        jump = self.usable & ~self.good
        return torch.cat((torch.zeros_like(jump[..., :1, :, :]), jump), -3)


class _Solution(NamedTuple):
    rate: Tensor
    variance: Tensor
    chi2: Tensor
    count: Tensor
    jump: Tensor  # what each step has above the rate of the others
    error: Tensor  # the standard deviation of that
    pair: Tensor  # chi2 that is saved if a step and the next are left out


def _solve(d: Tensor, use: Tensor, diagonal: Tensor, beside: Tensor) -> _Solution:
    """Generalised least squares for a steady rate, with a tridiagonal covariance.

    Args:
        d: ``(n, M)`` steps per unit of time.
        use: ``(n, M)`` the ones to fit.
        diagonal: ``(n, M)`` their variances.
        beside: ``(n - 1, M)`` covariances of neighbours.
    """
    n = len(d)
    w = use.to(d)
    # a step without weight has a variance so large that it tells nothing
    c = torch.where(use, diagonal, 1e12 * diagonal)
    e = beside * w[:-1] * w[1:]
    y = torch.where(use, d, 0.0)
    pivot, ones, data = [c[0]], [w[0]], [y[0]]
    for i in range(1, n):
        g = e[i - 1] / pivot[-1]
        pivot.append(c[i] - e[i - 1] * g)
        ones.append(w[i] - g * ones[-1])
        data.append(y[i] - g * data[-1])
    back, a, r = [c[-1]], [ones[-1] / pivot[-1]], [data[-1] / pivot[-1]]
    for i in range(n - 2, -1, -1):
        back.append(c[i] - e[i] ** 2 / back[-1])
        a.append((ones[i] - e[i] * a[-1]) / pivot[i])
        r.append((data[i] - e[i] * r[-1]) / pivot[i])
    before, after = torch.stack(pivot), torch.stack(back[::-1])
    weight, scaled = torch.stack(a[::-1]) * w, torch.stack(r[::-1]) * w
    total = weight.sum(0).clamp_min(1e-30)
    rate = scaled.sum(0) / total
    rest = scaled - rate * weight
    chi2 = ((y - rate) * rest).sum(0)
    # the inverse of the covariance is known on and next to its diagonal
    own = w / (before + after - c)
    power = own - weight**2 / total
    power = torch.where(power > 1e-6 * own, power, 0.0)
    safe = power.clamp_min(1e-30)
    both = -e / (before[:-1] * after[1:] - e**2) - weight[:-1] * weight[1:] / total
    det = power[:-1] * power[1:] - both**2
    saved = (
        power[1:] * rest[:-1] ** 2
        - 2.0 * both * rest[:-1] * rest[1:]
        + power[:-1] * rest[1:] ** 2
    ) / det.clamp_min(1e-30)
    fine = use[:-1] & use[1:] & (det > 1e-6 * power[:-1] * power[1:])
    return _Solution(
        rate,
        1.0 / total,
        chi2,
        use.sum(0),
        torch.where(power > 0, rest / safe, 0.0),
        torch.where(power > 0, safe.rsqrt(), torch.inf),
        torch.where(fine, saved, 0.0),
    )


def _rate(d: Tensor, use: Tensor, diagonal: Tensor, beside: Tensor) -> Tensor:
    """The rate of :func:`_solve` alone, in a quarter of the time."""
    w = use.to(d)
    c = torch.where(use, diagonal, 1e12 * diagonal)
    e = beside * w[:-1] * w[1:]
    y = torch.where(use, d, 0.0)
    pivot, one, value = c[0], w[0], y[0]
    total, scaled = one / pivot, value / pivot
    for i in range(1, len(d)):
        g = e[i - 1] / pivot
        pivot = c[i] - e[i - 1] * g
        one, value = w[i] - g * one, y[i] - g * value
        total = total + one * one / pivot
        scaled = scaled + one * value / pivot
    return scaled / total.clamp_min(1e-30)


def _from_above(d: Tensor, u: Tensor, diagonal: Tensor, beside: Tensor) -> Tensor:
    """Starts with all steps and leaves out the worst, or the worst two neighbours, in turn."""
    use = u.clone()
    todo = torch.arange(d.shape[1], device=d.device)
    for _ in range(len(d)):
        s = _solve(d[:, todo], use[:, todo], diagonal[:, todo], beside[:, todo])
        z = s.jump / s.error
        # of two that differ, the higher one has the jump
        best, at = torch.where(s.count > 2, z.abs(), z).max(0)
        found = (s.count > 1) & (best > _LEVEL)
        pair = torch.zeros_like(found)
        if len(d) > 3:
            two, first = (s.pair.clamp_min(0).sqrt() - 0.5).max(0)
            pair = (s.count > 3) & (two > _LEVEL) & (two > best)
            at = torch.where(pair, first, at)
            found = found | pair
        if not found.any():
            break
        todo, i, pair = todo[found], at[found], pair[found]
        use[i, todo] = False
        use[i[pair] + 1, todo[pair]] = False
    return use


def _from_below(d: Tensor, u: Tensor, diagonal: Tensor, beside: Tensor) -> Tensor:
    """Starts with the lowest step and adds the next higher one if they agree."""
    # if all have the same noise and one is too high, all that are higher are so as well
    even = bool((diagonal.amax(0) < 1.01 * diagonal.amin(0)).all())
    order = torch.where(u, d, torch.inf).argsort(0)
    use = torch.zeros_like(u).scatter_(0, order[:1], True) & u
    todo = torch.arange(d.shape[1], device=d.device)
    for i in range(1, len(d)):
        k = order[i, todo]
        there = u[k, todo]  # those that are not come last
        todo, k = todo[there], k[there]
        if not len(todo):
            break
        at = torch.arange(len(todo), device=d.device)
        more = use[:, todo]
        more[k, at] = True
        s = _solve(d[:, todo], more, diagonal[:, todo], beside[:, todo])
        fine = (s.jump / s.error)[k, at] < _LEVEL - 1.0
        use[k[fine], todo[fine]] = True
        todo = todo[fine] if even else todo
    return use


def _cost(
    d: Tensor,
    u: Tensor,
    use: Tensor,
    diagonal: Tensor,
    beside: Tensor,
    averaged: Tensor,
) -> Tensor:
    """How badly a choice of clean steps explains all: hits are common, falls rare, light positive."""
    s = _solve(d, use, diagonal, beside)
    out = u & ~use
    up = out & (d > s.rate)
    # a hit in the middle of a group that is an average shows in the step before and after it
    second = torch.zeros_like(up)
    for i in range(1, len(d)):
        second[i] = up[i] & up[i - 1] & ~second[i - 1] & averaged[i - 1]
    return (
        s.chi2
        + s.rate.clamp_max(0.0) ** 2 / s.variance
        + _HIT * (up & ~second).sum(0)
        + _FALL * (out & ~up).sum(0)
        + _SIZE * out.sum(0)
        + 1e6 * (s.count == 0)
    )


def _clean(
    d: Tensor, u: Tensor, diagonal: Tensor, beside: Tensor, averaged: Tensor
) -> Tensor:
    """The steps that agree on one rate."""
    use = _from_above(d, u, diagonal, beside)
    rate = _rate(d, use, diagonal, beside)
    k = (u & ~use & (d < rate)).any(0).nonzero()[:, 0]
    if len(k):
        # A step below the rate: the pixel fell, or most of the others are hit.
        part = (d[:, k], u[:, k])
        noise = (diagonal[:, k], beside[:, k])
        low = _from_below(*part, *noise)
        better = _cost(*part, low, *noise, averaged) < _cost(
            *part, use[:, k], *noise, averaged
        )
        use[:, k[better]] = low[:, better]
    return use


def _contrast(rate: Tensor) -> Tensor:
    """``(H, W)`` light that a small shift can move between a pixel and one beside it.

    It is the geometric mean of what both have above the sky. So it is large on the sides of a
    star, and small at a hot pixel, which has no bright neighbour.
    """
    light = (
        rate - rate.flatten()[:: max(1, rate.numel() // 100_000)].median()
    ).clamp_min(0.0)
    p = F.pad(light[None, None], (1, 1, 1, 1))[0, 0]
    beside = torch.stack((p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]))
    return (light * beside.amax(0)).sqrt()


class _Weights(NamedTuple):
    """How much each step tells about the rate of a usual pixel, ``(n,)`` with a sum of one."""

    alone: Tensor | None  # by its own noise. None if all steps have the same
    together: Tensor  # in the best rate, with the noise that neighbours share


def _weights(d: Tensor, u: Tensor, noise2: Tensor, readout: Readout) -> _Weights:
    """Steps may be short or long, and averages of few or many reads."""
    steps, read, light, read_off, light_off = readout._terms(
        d.new_zeros((), device="cpu")
    )
    every = max(1, noise2.numel() // 100_000)
    x, v = (a.flatten(1)[:, ::every].cpu() for a in (d, u))
    seconds = (steps * v).sum(0)
    rate = ((steps * v * x).sum(0) / seconds.clamp_min(1e-30))[seconds > 0]
    a = float(rate.median().clamp_min(0.0)) if len(rate) else 0.0
    r = float(noise2.flatten()[::every].median())
    diagonal, beside = (
        (p * r + q * a)[:, 0].double()
        for p, q in ((read, light), (read_off, light_off))
    )
    c = torch.diag(diagonal) + torch.diag(beside, 1) + torch.diag(beside, -1)
    best = torch.linalg.solve(c, torch.ones_like(diagonal))
    alone, together = (
        _to(w / w.sum(), d.device, d.dtype) for w in (1.0 / diagonal, best)
    )
    even = float(diagonal.max() / diagonal.min()) < 1.01
    return _Weights(None if even else alone, together)


def _shake(
    d: Tensor,
    u: Tensor,
    noise2: Tensor,
    rate: Tensor,
    contrast: Tensor,
    readout: Readout,
    weights: _Weights,
) -> Tensor:
    """``(M,)`` by how much each pixel changes from step to step, besides the noise.

    A telescope is never quite still, so the sides of a star get brighter and fainter by a share
    of the contrast. Near a full well that share is larger, because the pixels in the middle of
    a star lose charge to those around them. Both are measured on the exposure.
    """
    out = torch.zeros_like(contrast)
    if len(d) < 3:
        return out
    _, read, light, read_off, light_off = readout._terms(d)
    a = rate.clamp_min(0.0)
    p = torch.full_like(d[:, 0], 1 / len(d)) if weights.alone is None else weights.alone
    # the noise of a usual step, and how much a step differs from the mean of the others
    usual = 1.0 / (read * noise2[None] + light * a).reciprocal().mean(0)
    times = contrast / usual.sqrt()
    apart = (1.0 + ((p**2).sum() - p**2) / (1.0 - p) ** 2)[:, None]
    classes = torch.bucketize(times, times.new_tensor(_STEEP), right=True)
    share = 0.0
    for c in range(1, len(_STEEP) + 1):
        inside = classes == c
        k = (inside & u.all(0)).nonzero()[:, 0]
        k = k[:: max(1, len(k) // _CHUNK)]
        if len(k) >= 50:
            r, b = noise2[k], a[k]
            s = _solve(
                d[:, k], u[:, k], read * r + light * b, read_off * r + light_off * b
            )
            others = contrast[k] ** 2 * apart
            low, high = 0.0, 1.0
            for _ in range(12):
                middle = (low + high) / 2
                z = s.jump.abs() / (s.error**2 + middle**2 * others).sqrt()
                wide = 1.4826 * float(z.median()) > 1.0
                low, high = (middle, high) if wide else (low, middle)
            share = max(share, low)
        # what is less steep than the first class changes by the same share, but shows less
        out = torch.where(inside | ((classes == 0) & (c == 1)), share * contrast, out)
    return out


def _drift(
    d: Tensor, use: Tensor, diagonal: Tensor, beside: Tensor, t: Tensor
) -> Tensor:
    """How often ``t`` is in the clean steps, if one time is its standard deviation."""
    s = _solve(d, use, diagonal, beside)
    rest = torch.where(torch.isfinite(s.error), s.jump / s.error**2, 0.0)
    return (t * rest).sum(0) / (_solve(t, use, diagonal, beside).chi2 + 1.0)


def _strengths(
    d: Tensor, u: Tensor, noise2: Tensor, rate: Tensor, shake: Tensor, readout: Readout
) -> Tensor:
    """``(n, M)`` how far each step is above the rate of the clean ones, in standard deviations.

    Args:
        shake: ``(M,)`` by how much each pixel changes from step to step, besides the noise.
    """
    _, read, light, read_off, light_off = readout._terms(d)

    def noise(k: Tensor | slice, level: Tensor) -> tuple[Tensor, Tensor]:
        r, a = noise2[k], level.clamp_min(0.0)
        return read * r + light * a + shake[k] ** 2, read_off * r + light_off * a

    # The noise has to follow from the rate that fits best: it alone is independent of how far
    # each step is off, if there is no jump.
    diagonal, beside = noise(slice(None), rate)
    diagonal, beside = noise(slice(None), _rate(d, u, diagonal, beside))
    s = _solve(d, u, diagonal, beside)
    level, count, error = s.rate, s.count, s.error
    z = s.jump / error
    odd = (torch.where(s.count > 2, z.abs(), z) > _LEVEL).any(0) & (s.count > 1)
    if len(d) > 3:
        odd |= (s.pair > (_LEVEL + 0.5) ** 2).any(0)
    k = odd.nonzero()[:, 0]
    if len(k):
        x, v = d[:, k], u[:, k]
        averaged = [len(r) > 1 for r in readout.reads[1:-1]]
        ends = torch.tensor(averaged, dtype=torch.bool, device=d.device)
        diagonal, beside = diagonal[:, k], beside[:, k]
        keep = _clean(x, v, diagonal, beside, ends)
        diagonal, beside = noise(k, _rate(x, keep, diagonal, beside))
        keep = _clean(x, v, diagonal, beside, ends)
        if len(d) > 2:
            # Or the pixel gets slower or faster as it and its neighbours fill.
            other = noise(k, _rate(x, v, diagonal, beside))
            t = readout._places(d) * _DRIFT * shake[k]
            use = v
            for _ in range(2):
                times = _drift(x, use, *other, t)
                use = _clean(x - times * t, v, *other, ends)
                other = noise(k, _rate(x - times * t, use, *other))
            cost = _cost(x - times * t, v, use, *other, ends) + times**2 + _SIZE
            better = cost < _cost(x, v, keep, *other, ends)
            x = torch.where(better, x - times * t, x)
            keep = torch.where(better, use, keep)
            diagonal, beside = (
                torch.where(better, new, old)
                for new, old in zip(other, (diagonal, beside))
            )
        s = _solve(x, keep, diagonal, beside)
        level[k], count[k] = s.rate, s.count
        y, sigma = s.jump / s.error, s.error
        # what was left out is judged by the clean ones, one at a time
        gone, pixel = (v & ~keep).nonzero(as_tuple=True)
        for i, j in zip(gone.split(_CHUNK), pixel.split(_CHUNK)):
            again = keep[:, j]
            again[i, torch.arange(len(i), device=d.device)] = True
            s = _solve(x[:, j], again, diagonal[:, j], beside[:, j])
            y[i, j] = (s.jump / s.error).gather(0, i[None])[0]
            sigma[i, j] = s.error.gather(0, i[None])[0]
        z[:, k], error[:, k] = y, sigma
    # The third cumulant of the light in a step, less that of the mean of the others.
    others = (count - 1).clamp_min(1)
    skew = readout._skew(d) * level.clamp_min(0.0) * (1.0 - 1.0 / others**2)
    known = u & torch.isfinite(error)  # a step that is alone says nothing about itself
    return torch.where(known, _even(z, skew / error**3), 0.0)


def _even(z: Tensor, skew: Tensor) -> Tensor:
    """Strengths whose chance is that of a normal distribution on both sides.

    Light comes in single electrons, so many too many are less rare than as many too few. The
    transformation of Wilson and Hilferty takes that out, and keeps the order of the strengths.
    """
    skew = skew.clamp_min(1e-3)
    x = 1.0 + 0.5 * skew * z
    return 6.0 / skew * (x.sign() * x.abs() ** (1 / 3) - 1.0) + skew / 6.0


def _median(x: Tensor, use: Tensor, dim: int) -> Tensor:
    """Median of the values to use, zero if there is none. Of two in the middle the lower one."""
    return torch.nan_to_num(
        torch.where(use, x, torch.nan).nanmedian(dim).values, nan=0.0
    )


@functools.cache
def _network(n: int) -> tuple[tuple[int, int], ...]:
    """Which two of ``n`` values to put in order, one pair after the other, to sort all (Batcher)."""
    out, top = [], 1
    while top < n:
        top *= 2
    p = top // 2
    while p:
        q, r, apart = top // 2, 0, p
        while True:
            out += [(i, i + apart) for i in range(n - apart) if i & p == r]
            if q == p:
                break
            q, r, apart = q // 2, p, q - p
        p //= 2
    return tuple(out)


def _middle(x: Tensor, use: Tensor, weight: Tensor | None = None) -> Tensor:
    """:func:`_median` along the first axis. Few steps of many pixels are sorted all at once.

    With a weight for each step it is the first value with half of the weight at or below it.
    """
    if weight is not None:
        return _weighted(x, use, weight)
    if len(x) > 64:
        return _median(x, use, 0)
    chunk = _CHUNK // 4 if x.device.type == "cpu" else x[0].numel()
    out = []
    for a, b in zip(x.flatten(1).split(chunk, 1), use.flatten(1).split(chunk, 1)):
        value = list(torch.where(b, a, torch.inf).unbind(0))
        for i, j in _network(len(x)):
            low = torch.minimum(value[i], value[j])
            value[i], value[j] = low, torch.maximum(value[i], value[j])
        at = (b.sum(0, keepdim=True) - 1).clamp_min(0) // 2
        middle = torch.stack(value).gather(0, at)[0]
        out.append(torch.where(torch.isfinite(middle), middle, 0.0))
    return torch.cat(out).view_as(x[0])


def _weighted(x: Tensor, use: Tensor, weight: Tensor) -> Tensor:
    chunk = _CHUNK if x.device.type == "cpu" else x[0].numel()
    out = []
    for a, b in zip(x.flatten(1).split(chunk, 1), use.flatten(1).split(chunk, 1)):
        value, order = torch.where(b, a, torch.inf).sort(0)
        below = (b * weight[:, None]).gather(0, order).cumsum(0)
        at = (below < 0.5 * below[-1:]).sum(0, keepdim=True).clamp_max(len(x) - 1)
        middle = value.gather(0, at)[0]
        out.append(torch.where(torch.isfinite(middle), middle, 0.0))
    return torch.cat(out).view_as(x[0])


class _Added(NamedTuple):
    """What the readout adds to the steps of one integration."""

    rows: Tensor  # (n, H, A) to each row of each amplifier
    share: Tensor  # (n,) to each pixel, as a share of its light
    light: Tensor  # (H, W) above the sky


def _steps(groups: Tensor, readout: Readout) -> Tensor:
    """``(n, H, W)`` steps per unit of time."""
    return torch.diff(groups, dim=0) / readout._terms(groups)[0][..., None]


def _take_off(
    d: Tensor, added: _Added, amplifiers: Sequence[tuple[int, int]]
) -> Tensor:
    """Changes ``d``."""
    for a, (first, last) in enumerate(amplifiers):
        d[..., first:last] -= added.rows[..., a, None]
    if added.share.any():
        d -= added.share[:, None, None] * added.light
    return d


def _levelled(
    groups: Tensor,
    u: Tensor,
    noise2: Tensor,
    readout: Readout,
    amplifiers: Sequence[tuple[int, int]],
) -> tuple[Tensor, Tensor, _Added, _Weights]:
    """Steps without what the readout adds, their median, what was taken off, and the weights."""
    d = _steps(groups, readout)
    weights = _weights(d, u, noise2, readout)

    def usual(d: Tensor) -> tuple[Tensor, Tensor]:
        low = _middle(d, u)
        if weights.alone is None:
            return low, low
        # One long step may tell more than all others, and it may be hit. Hits only add, so the
        # lower one of both medians has none. The other one is even on both sides.
        rate = _middle(d, u, weights.alone)
        return rate, torch.minimum(rate, low)

    rate, low = usual(d)
    n, height, _ = d.shape
    added = _Added(d.new_zeros(n, height, len(amplifiers)), d.new_zeros(n), low * 0)
    for _ in range(2 if n > 1 else 0):
        rows = [
            _median(d[..., a:b] - rate[:, a:b], u[..., a:b], -1) for a, b in amplifiers
        ]
        row = torch.stack(rows, -1)
        # what all steps share is light of the sky: the best rate of a row stays as it is
        rows = added.rows + row - (weights.together[:, None, None] * row).sum(0)
        d = _take_off(_steps(groups, readout), added._replace(rows=rows), amplifiers)
        share = added.share + _unsteady(d, u, rate, low, weights.together)
        added = _Added(rows, share, low - low.median())
        d = _take_off(_steps(groups, readout), added, amplifiers)
        rate, low = usual(d)
    return d, low, added, weights


def _unsteady(
    d: Tensor, u: Tensor, rate: Tensor, low: Tensor, weight: Tensor
) -> Tensor:
    """``(n,)`` what every pixel has more or less in each step, as a share of its light."""
    # Pixels are sorted by the light of those beside them. A rate that is high by chance follows
    # the steps that made it so, and with its own light that would look like a share.
    p = F.pad(low[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    beside = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4
    level, beside = rate[::4, ::4].flatten(), beside[::4, ::4].flatten()
    x, v = d[:, ::4, ::4].flatten(1) - level, u[:, ::4, ::4].flatten(1)
    noise = 1.4826 * (level - beside).abs().median()
    far = (beside - beside.median()).abs() > 4.0 * noise
    if int(far.sum()) < 1000:
        return d.new_zeros(len(d))
    some = beside[far]
    cuts = torch.quantile(
        some[:: max(1, len(some) // 100_000)],
        torch.linspace(0.125, 0.875, 7, dtype=d.dtype, device=d.device),
    )
    part = torch.where(far, torch.bucketize(beside, cuts), 8)
    share = torch.bincount(part, minlength=9).to(d) / len(level)
    is_part = [part == k for k in range(9)]
    middle = torch.stack([_median(level, p, -1) for p in is_part])
    off = torch.stack([_median(x, p & v, 1) for p in is_part], 1)
    middle = middle - (share * middle).sum()
    slope = (share * middle * off).sum(1) / (share * middle**2).sum().clamp_min(1e-30)
    slope = slope - (weight * slope).sum()
    # no detector has half as much again: the telescope moved, and nothing here is steady
    return slope * (slope.abs().max() < 0.5)


def _surroundings(z: Tensor, readout: Readout) -> Tensor:
    """``(n, H, W)`` a number for how strong the pixels beside and across the corners are, and
    how strong the pixel itself was in an earlier step: a strong hit leaves an afterglow. A hit in
    the middle of a group that is an average is in the step before that group and in the one after.
    """
    p = F.pad(z[:, None], (1, 1, 1, 1), value=-torch.inf)[:, 0]
    rows = torch.maximum(p[:, :-2], p[:, 2:])
    beside = torch.maximum(
        rows[..., 1:-1], torch.maximum(p[:, 1:-1, 2:], p[:, 1:-1, :-2])
    )
    across = torch.maximum(rows[..., 2:], rows[..., :-2])
    before = torch.full_like(z, -torch.inf)
    before[1:] = z[:-1].cummax(0).values
    ends = [len(r) > 1 for r in readout.reads[1:-1]]
    if any(ends):
        shared = torch.tensor(ends, device=z.device)[:, None, None]
        after = torch.where(shared, z[1:], -torch.inf)
        before[:-1] = torch.maximum(before[:-1], after)
    out = torch.bucketize(beside, z.new_tensor(_BESIDE), right=True)
    for other, levels in ((across, _ACROSS), (before, _BEFORE)):
        out *= len(levels) + 1
        out += torch.bucketize(other, z.new_tensor(levels), right=True)
    return out.to(torch.uint8)


def _counts(z: Tensor, u: Tensor, around: Tensor) -> Tensor:
    """How many steps go up, ``(surroundings, strengths)``."""
    up = u & (z > 0)
    bins, kinds = len(_STRENGTH), _KINDS
    at = torch.bucketize(z[up], z.new_tensor(_STRENGTH), right=True) - 1
    found = torch.bincount(around[up].long() * bins + at, minlength=kinds * bins)
    return found.view(kinds, bins).cpu().to(torch.float64)


def _rising(share: list[float], weight: list[float]) -> list[float]:
    """The closest curve that never falls (pool adjacent violators)."""
    pools: list[tuple[float, float, int]] = []
    for value, w in zip(share, weight):
        pools.append((value, w, 1))
        while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
            (v2, w2, n2), (v1, w1, n1) = pools.pop(), pools.pop()
            pools.append(((v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2))
    return [v for v, _, n in pools for _ in range(n)]


def _chances(up: Tensor, down: Tensor) -> Tensor:
    """Share of the steps that go up which are hits, given how many go down."""
    share, weight = 1.0 - (down + 1.0) / (up + 1.0), up + 1.0
    rows = [_rising(a, b) for a, b in zip(share.tolist(), weight.tolist())]
    return torch.tensor(rows, dtype=torch.float32).clamp(0.0, 1.0 - 1e-6)


def _box(x: Tensor, size: int) -> Tensor:
    """Sum over a square."""
    x = F.avg_pool2d(x[:, None], (size, 1), 1, (size // 2, 0))
    return F.avg_pool2d(x, (1, size), 1, (0, size // 2))[:, 0] * size**2


def _sudden(mean: Tensor, there: Tensor) -> Tensor:
    """What a box has in one step and not in those before and after it."""
    n = len(mean)
    if n < 3:
        return mean
    span = min(_SPAN, n - (n + 1) % 2)
    usual = []
    for i in range(n):
        a = min(max(i - span // 2, 0), n - span)
        usual.append(_middle(mean[a : a + span], there[a : a + span]))
    return mean - torch.stack(usual)


def _wide_light(z: Tensor, good: Tensor) -> Tensor:
    """Light that is spread too thin to see in a pixel: wings of a snowball, a shower."""
    out = torch.zeros_like(good)
    height, width = z.shape[1:]
    for cell, sizes in _BOXES:
        pad = (0, -width % cell, 0, -height % cell)
        x, w = (
            F.avg_pool2d(F.pad(a[:, None], pad), cell)[:, 0] * cell**2
            for a in (torch.where(good, z, 0.0), good.to(z))
        )
        for size in sizes:
            pixels = _box(w, size)
            there = pixels > 0.2 * (size * cell) ** 2
            mean = _sudden(_box(x, size) / pixels.clamp_min(1.0), there)
            strength = torch.where(there, mean * pixels.sqrt(), 0.0)
            apart = strength[:, size // 2 :: size, size // 2 :: size]
            apart = apart[apart != 0]
            if not len(apart):
                continue
            strength /= (1.4826 * apart.abs().median()).clamp_min(0.8)
            # Light only adds, so what is as strong upside down is chance.
            level = _LEVEL
            while (
                level < 8 * _LEVEL
                and (strength < -level).sum() > 0.1 * (strength > level).sum()
            ):
                level *= 1.2
            found = (strength > level) & (mean > _FAINT)
            found = found.repeat_interleave(cell, 1).repeat_interleave(cell, 2)
            out |= found[:, :height, :width]
    return out & good


def _inputs(
    groups: Tensor, readout: Readout, read_noise: Tensor | float, mask: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    """Groups ``(K, N, H, W)``, which are usable, and the square of the noise of a read."""
    if groups.ndim not in (3, 4):
        raise ValueError(
            f"groups must be (N, H, W) or (K, N, H, W), got {tuple(groups.shape)}"
        )
    x = groups if groups.ndim == 4 else groups[None]
    if not x.is_floating_point():
        x = x.to(torch.float32)
    if x.shape[1] != len(readout.reads):
        raise ValueError(
            f"groups has {x.shape[1]} groups, but readout has {len(readout.reads)}"
        )
    noise = _to(torch.as_tensor(read_noise), x.device, x.dtype).expand(x.shape[-2:])
    good = torch.isfinite(x) & torch.isfinite(noise) & (noise > 0)
    if mask is not None:
        m = _to(mask, x.device, torch.bool)
        good &= m if m.ndim != 3 or groups.ndim == 4 else m[None]
    return (
        torch.where(good, x, 0.0),
        good,
        torch.where(torch.isfinite(noise) & (noise > 0), noise, 1.0) ** 2,
    )


def _fit(
    d: Tensor,
    use: Tensor,
    noise2: Tensor,
    level: Tensor | None,
    readout: Readout,
    weight: Tensor | None = None,
) -> RampFit:
    """The rate of ``(n, M)`` steps. The noise of the light follows from a first fit, or ``level``."""
    _, read, light, read_off, light_off = readout._terms(d)

    def noise(a: Tensor) -> tuple[Tensor, Tensor]:
        a = a.clamp_min(0.0)
        return read * noise2 + light * a, read_off * noise2 + light_off * a

    if level is None:
        y = d.detach()
        level = _rate(y, use, *noise(_middle(y, use, weight)))
    s = _solve(d, use, *noise(level))
    some = s.count > 0
    return RampFit(
        torch.where(some, s.rate, 0.0),
        torch.where(some, s.variance, torch.inf),
        s.chi2,
        s.count,
    )


def fit_ramps(
    groups: Tensor,
    readout: Readout,
    read_noise: Tensor | float,
    *,
    mask: Tensor | None = None,
    good: Tensor | None = None,
    level: Tensor | None = None,
) -> RampFit:
    """The best steady rate for each pixel. Keeps gradients with respect to ``groups``.

    Args:
        groups: ``(N, H, W)`` or ``(K, N, H, W)`` electrons.
        readout: when the groups were read.
        read_noise: that of a single read in electrons, one number or ``(H, W)``.
        mask: groups to use, in the shape of ``groups`` or ``(H, W)``.
        good: steps to use, as :attr:`Jumps.good`.
        level: ``(H, W)`` or ``(K, H, W)`` the rate that sets the noise of the light. That of a
            first fit by default.

    Raises:
        ValueError: if the shapes do not go together.
    """
    x, usable, noise2 = _inputs(groups, readout, read_noise, mask)
    fits = []
    for k, g in enumerate(x):
        d, u = _steps(g, readout), usable[k, 1:] & usable[k, :-1]
        if good is not None:
            u = u & (good if good.ndim == 3 else good[k]).to(x.device)
        a = None
        if level is not None:
            a = (level if level.ndim == 2 else level[k]).to(d).flatten()
        weight = _weights(d.detach(), u, noise2, readout).alone
        fit = _fit(d.flatten(1), u.flatten(1), noise2.flatten(), a, readout, weight)
        fits.append(RampFit(*(part.view(g.shape[1:]) for part in fit)))
    if groups.ndim == 3:
        return RampFit(*fits[0])
    return RampFit(*(torch.stack(part) for part in zip(*fits)))


def find_jumps(
    groups: Tensor,
    readout: Readout,
    read_noise: Tensor | float,
    *,
    mask: Tensor | None = None,
    amplifiers: Sequence[tuple[int, int]] | None = None,
    rows: str = "x",
) -> Jumps:
    """Finds the hits of cosmic rays in ramps, and fits the rates without them.

    Several integrations of one exposure are judged each on its own, but counted together, which
    says more surely what is chance.

    Args:
        groups: ``(N, H, W)`` or ``(K, N, H, W)`` electrons, corrected for bias and linearity.
        readout: when the groups were read.
        read_noise: that of a single read in electrons, one number or ``(H, W)``.
        mask: groups to use, in the shape of ``groups`` or ``(H, W)``. Groups with a full well,
            and all later ones, must be ``False``, and so must an average in which it fills up
            half way.
        amplifiers: first and last (not included) column of each amplifier. All columns are one
            by default. With ``rows="y"`` they are rows.
        rows: the axis along which the detector is read. It is ``"x"`` for NIRCam, MIRI, Roman and
            Hubble's WFC3, and ``"y"`` for NIRISS, NIRSpec and the guiders (``FASTAXIS`` of 2 or
            -2).

    Raises:
        ValueError: if the shapes do not go together.
    """
    if rows not in ("x", "y"):
        raise ValueError(f"rows must be 'x' or 'y', got {rows!r}")
    x, usable, noise2 = _inputs(groups.detach(), readout, read_noise, mask)
    x = x.to(torch.float32) if x.dtype == torch.float16 else x
    if rows == "y":
        x, usable, noise2 = x.mT, usable.mT, noise2.mT
    count, _, height, width = x.shape
    ranges = [(0, width)] if amplifiers is None else [(a, b) for a, b in amplifiers]
    if not all(0 <= a < b <= width for a, b in ranges):
        raise ValueError(f"amplifiers do not fit in {width} columns: {ranges}")
    chunk = _CHUNK if x.device.type == "cpu" else height * width
    noise = noise2.reshape(-1)

    seen, steps = [], usable[:, 1:] & usable[:, :-1]
    up = down = flipped = torch.zeros((), dtype=torch.float64)
    for g, u in zip(x, steps):
        d, rate, added, weights = _levelled(g, u, noise2, readout, ranges)
        flat = d.flatten(1), u.flatten(1), noise, rate.flatten()
        shake = _shake(*flat, _contrast(rate).flatten(), readout, weights)
        parts = [part.split(chunk, -1) for part in (*flat, shake)]
        z = [_strengths(a, b, c, e, f, readout) for a, b, c, e, f in zip(*parts)]
        z = torch.cat(z, 1).view_as(d)
        around = _surroundings(z, readout)
        up = up + _counts(z, u, around)
        down = down + _counts(-z, u, around)
        flipped = flipped + _counts(-z, u, _surroundings(-z, readout))
        seen.append(
            (z.clamp(-6e4, 6e4).to(torch.float16), around, added, weights.alone)
        )
    # Beside a hit noise falls as often as it rises. Where neighbours share their noise, the image
    # upside down says how often they rise together.
    chances = _chances(up, torch.maximum(down, flipped)).to(x.device)

    out: list[tuple[Tensor, ...]] = []
    for g, u, (z, around, added, weight) in zip(x, steps, seen):
        z = z.to(torch.float32)
        at = torch.bucketize(z, z.new_tensor(_STRENGTH), right=True) - 1
        chance = chances[around.int(), at.clamp_min_(0)] * (z > 0)
        # A fall is no hit, but the step is as useless. And so is a lone rise that is too far off.
        chance = torch.where(z.abs() > _LEVEL, chance.clamp_min(0.99), chance)
        good = u & (chance < 0.5)
        wide = _wide_light(z, good)
        chance = torch.where(wide, chance.clamp_min(0.99), chance)
        good &= ~wide
        d = _take_off(_steps(g, readout), added, ranges)
        flat = d.flatten(1), good.flatten(1), noise
        parts = [part.split(chunk, -1) for part in flat]
        fits = [_fit(a, b, c, None, readout, weight) for a, b, c in zip(*parts)]
        fit = RampFit(*(torch.cat(part).view(height, width) for part in zip(*fits)))
        odds = torch.logit(chance.clamp(3e-4, 1.0 - 3e-4)).clamp(-8.0, 8.0)
        odds = torch.where(u, odds, 0.0)
        none = fit.count == 0
        lost = none & u.any(0)
        bits = none * int(QualityBit.INVALID_VARIANCE) + lost * int(
            QualityBit.COSMIC_RAY
        )
        odds = torch.round(odds * 16.0).to(torch.int8)
        out.append((fit.rate, fit.variance, bits.to(torch.int32), good, u, odds))
    whole = [torch.stack(part) for part in zip(*out)]
    if rows == "y":
        whole = [part.mT for part in whole]
    if groups.ndim == 3:
        whole = [part[0] for part in whole]
    return Jumps(*whole)
