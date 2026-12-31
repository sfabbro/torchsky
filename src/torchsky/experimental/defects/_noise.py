"""What an image tells about its own noise and about its own rate of cosmic rays."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ._network import STEPS, stabilised

# A value from here up may be noise or the light of a hit, in units of the noise of the sky.
_FAR = 3.5
# A pixel is alone where its eight neighbours have a mean below the first number, and none of
# them lies farther from the sky than the second one.
_ALONE, _PLAIN = 1.0, 4.0
# From this mean on it has so much light round it that its value stays.
_LIT = 4.0
# The values of lone pixels are counted up to here, in bins of this size. Hits go on beyond.
_END, _BIN = 20.0, 0.25
# Widths of the Gaussians that may make up the noise.
_WIDTHS = (1, 1.12, 1.25, 1.45, 1.7, 2, 2.5, 3.2)
# A hit is as likely at any value up to one of these.
_REACHES = (8, 12, 20)
# So many hits are added to those that an image shows. One without noisy pixels then keeps the
# few hits that it has.
_ADDED = 1.0
# Each part of the mixture keeps at least about so many pixels, which is as good as none.
_LEAST = 1e-4
# What the network makes of a lone pixel: the chance of a hit is one half at the first value,
# and the log odds rise by the second number per unit of the noise. A test holds it to this.
_HALF, _RISE = 4.45, 5.5
# From these log odds of a hit up a value stays, because noise is as good as ruled out. A hit
# with a dimmer core would look like a star. The second number is how fast that sets in.
_SURE, _SETS = 5.0, 2.0
# Step of the table of new values.
_STEP = 0.05
# The rate of hits is taken from pixels with a chance of at least one in a thousand. Below that
# the odds of the network were never put to the test, and there are very many such pixels.
_KNOWN = 1e-3
# An image too small to show its rate is taken to have the usual one, with the weight of so many
# hit pixels.
_FEW = 20.0
# Largest logarithm of a rate of hits over the usual one, and of its inverse.
_FURTHEST = math.log(1e6)
# A hit is looked for within so many rows and columns of a pixel.
_CLOSE = 2


def without_tails(residual: Tensor, good: Tensor, electrons: float) -> Tensor:
    """An image in which a noisy pixel is no brighter than noise gets.

    Many detectors have pixels that are noisier than the others, by their dark current or by
    electrons that they trap and release at random. The network takes them for hits. So the
    value of a lone pixel moves down to where the network gives it the chance that such
    pixels have in this image. Values that noise does not reach stay.

    That lowers values just above the noise by more than bright ones. On a star it would
    lower the wings, and the star would look sharper than it is. So a pixel with light round
    it stays as it is.

    Args:
        residual: ``(H, W)`` data minus sky, in units of the noise of the sky.
        good: ``(H, W)`` Boolean, ``True`` for the values to use.
        electrons: the unit of the residual in electrons.

    Returns:
        ``(H, W)`` the residual for the network. What is close to the sky stays the same.
    """
    even = residual.flatten().clone()
    far = (residual.abs() > _FAR).flatten().nonzero()[:, 0]
    beside = _neighbours(residual, far)
    light = beside.mean(0)
    lone = (even[far] > 0) & (light < _ALONE) & good.flatten()[far]
    plain = beside[:, lone].abs().amax(0) < _PLAIN
    old = stabilised(even[far], electrons)
    table = moved_values(share_of_hits(old[lone][plain])).float().to(old.device)
    # Noise goes both ways, and so does the move.
    away = old.abs() / _STEP
    low = away.clamp_max(len(table) - 2).int()
    new = table[low] + (away - low).clamp_max(1) * table.diff()[low]
    new = (new + (old.abs() - _END).clamp_min(0)).copysign(old)
    new = electrons * ((1 + new / (2 * electrons)).clamp_min(0) ** 2 - 1)
    alone = ((_LIT - light) / (_LIT - _ALONE)).clamp(0, 1)
    even[far] += alone * (new - even[far])
    return even.view(residual.shape)


def share_of_hits(lone: Tensor) -> Tensor:
    """How many of the lone bright pixels of an image are hits, by their value.

    A hit that stays on one pixel leaves any charge there, so such hits are about as many at
    five times the noise as at fifteen. Noise gets rare much faster, also that of a noisy
    pixel. So a mixture of Gaussians and of even spreads tells the two apart. What is dark
    would be a poor guide: on some detectors only the bright side has noisy pixels, and on
    others the edge of the field is darker than the sky that is measured there.

    Args:
        lone: ``(N,)`` values in units of the noise, stabilised.

    Returns:
        The share at the values ``0, _STEP, 2 * _STEP, ..., _END``.
    """
    edges = _FAR + _BIN * torch.arange(round((_END - _FAR) / _BIN) + 1).double()
    counts = torch.histogram(lone.cpu().double(), edges)[0]
    widths = torch.tensor(_WIDTHS, dtype=torch.float64)
    reaches = torch.tensor(_REACHES, dtype=torch.float64)
    beyond = torch.special.ndtr(-edges[:, None] / widths)
    below = edges[:, None].clamp_max(reaches) / reaches
    parts = torch.cat((beyond[:-1] - beyond[1:], below[1:] - below[:-1]), 1)
    weights = _mixture(parts, counts + _ADDED / len(counts))
    values = _STEP * torch.arange(round(_END / _STEP) + 1).double()[:, None]
    normal = (-0.5 * (values / widths) ** 2).exp() / (widths * math.sqrt(2 * math.pi))
    noise = normal @ weights[: len(_WIDTHS)]
    hits = ((values <= reaches) / reaches) @ weights[len(_WIDTHS) :]
    return hits / (hits + noise)


def moved_values(share: Tensor) -> Tensor:
    """Where the values ``0, _STEP, ..., _END`` of a lone pixel go, if this share of them are
    hits: to the value at which the network says the same, and never up. A value that noise
    does not reach stays."""
    old = _STEP * torch.arange(len(share)).double()
    odds = share.logit(1e-9)
    new = torch.minimum(old, _HALF + odds / _RISE)
    new = torch.lerp(new, old, (_SETS * (odds - _SURE)).sigmoid())
    return torch.where(old < _FAR, old, new).cummax(0).values


def _neighbours(values: Tensor, places: Tensor) -> Tensor:
    """The eight values round each of some pixels ``(8, N)``, with zeros beyond the image.
    The places count along the rows."""
    columns = values.shape[1]
    padded = F.pad(values, (1, 1, 1, 1))
    width = padded.shape[1]
    places = (places // columns + 1) * width + places % columns + 1
    steps = (-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1)
    return torch.stack([padded.flatten()[places + step] for step in steps])


def _mixture(parts: Tensor, counts: Tensor) -> Tensor:
    """Weights of the parts that make the counts most likely.

    The likelihood has a single maximum. A barrier keeps the weights above zero, and it is
    lowered from step to step of Newton's method.

    Args:
        parts: ``(B, K)``, what one unit of each part adds to each count.
        counts: ``(B,)``.
    """
    whole = parts.sum(0)
    weights = counts.sum() / whole.sum() * torch.ones_like(whole)
    barrier = float(counts.sum()) / len(whole)
    for _ in range(100):
        model = parts @ weights
        slope = parts.T @ (counts / model) - whole + barrier / weights
        # In units of the weights the steps are of the same size for all.
        scaled = parts * (counts.sqrt() / model)[:, None] * weights
        bend = scaled.T @ scaled
        bend.diagonal().add_(barrier)
        step = torch.linalg.solve(bend, slope * weights)
        size = min(1.0, 0.9 / max(float(-step.min()), 1e-9))
        weights = weights * (1 + size * step)
        if barrier <= _LEAST and float(step.abs().max()) < 1e-3:
            break
        if size > 0.5:
            barrier = max(barrier / 5, _LEAST)
    return weights


def rate_of_hits(odds: Tensor, near: Tensor, light: int, usual: float) -> float:
    """How often pixels are hit in an image, compared with the usual rate.

    A network that has learned at one rate of hits is too sure of them in an image with fewer,
    and flags noise. The rate that agrees best with its answers for the whole image tells by
    how much (Saerens, Latinne and Decaestecker 2002, Neural Computation 14, 21).

    Args:
        odds: ``(N,)`` signed bytes, log odds at the usual rate of the pixels that may be hit,
            as :func:`~torchsky.experimental.defects._network.pack` makes them.
        near: ``(N,)`` the largest log odds close to each, its own among them.
        light: number of pixels above the sky, hit or not. A hit adds light.
        usual: share of these pixels that are hit at the usual rate.

    Returns:
        The rate in units of the usual one.
    """
    pairs = (odds.long() + 128) * 256 + near.long() + 128
    counts = torch.bincount(pairs, minlength=256**2).cpu()
    pairs = counts.nonzero()[:, 0]
    counts = counts[pairs].double()
    own = (pairs // 256 - 128).double() / STEPS
    best = (pairs % 256 - 128).double() / STEPS
    pixels = _FEW + usual * light
    share = counts * own.sigmoid() / best.sigmoid()
    # The number of hits grows more slowly than the rate that explains it, so there is one
    # solution. Newton's steps for the logarithm of the rate, kept between its bounds.
    low, high = -_FURTHEST, _FURTHEST
    rate = 0.0
    for _ in range(50):
        chance = (best + rate).sigmoid()
        hits = _FEW + float((share * chance).sum())
        more = math.log(hits / pixels) - rate
        slope = 1 - float((share * chance * (1 - chance)).sum()) / hits
        low, high = (rate, high) if more > 0 else (low, rate)
        step = more / slope
        if not low <= rate + step <= high:
            step = (low + high) / 2 - rate
        rate += step
        if abs(step) < 1e-9:
            break
    return math.exp(rate)


def _chance(own: Tensor, best: Tensor, rate: float) -> Tensor:
    """The chance that a pixel is hit at another rate, from its log odds and the largest ones
    close by.

    That there is a hit at all depends on the rate. How far it reaches does not: a pixel next
    to one that is hit for sure is as likely a part of it at any rate.
    """
    return own.sigmoid() * (best + math.log(rate)).sigmoid() / best.sigmoid()


def at_own_rate(odds: Tensor, light: Tensor, usual: float) -> Tensor:
    """The packed log odds for the rate of hits that the image itself shows.

    Args:
        odds: ``(H, W)`` signed bytes, log odds of a hit at the usual rate.
        light: ``(H, W)`` Boolean, the pixels that may be hit: good ones above the sky.
        usual: share of these pixels that are hit at the usual rate.

    Returns:
        ``(H, W)`` the same with those of the pixels in ``light`` moved.
    """
    near = _largest(_picked(light, odds, odds.new_tensor(-128)), 2 * _CLOSE + 1)
    known = math.floor(STEPS * math.log(_KNOWN))
    place = (light & (odds > known)).flatten().nonzero()[:, 0]
    own, near = odds.flatten()[place], near.flatten()[place]
    rate = rate_of_hits(own, near, int(light.count_nonzero()), usual)
    shift = max(-127, min(round(STEPS * math.log(rate)), 127))
    # What would leave the range of a byte ends at its border.
    moved = odds.clamp(-128 - min(shift, 0), 127 - max(shift, 0)) + shift
    moved = _picked(light, moved, odds)
    chance = _chance(own / STEPS, near / STEPS, rate).clamp_max(1).logit() * STEPS
    moved.view(-1)[place] = chance.round().clamp(-128, 127).to(odds.dtype)
    return moved


def _picked(which: Tensor, one: Tensor, other: Tensor) -> Tensor:
    """What :func:`torch.where` gives, for signed bytes. On a CPU that takes nine times as
    long where the choice changes from pixel to pixel."""
    every = -which.view(torch.int8)  # all bits of a byte, or none
    return (one & every) | (other & ~every)


def _largest(values: Tensor, side: int) -> Tensor:
    """The largest value in the square of so many pixels on a side round each pixel."""
    rows, columns = values.shape
    first = side // 2
    values = F.pad(values, (first, 0, first, 0), value=torch.iinfo(values.dtype).min)
    for axis in (0, 1):
        reach = 1
        while reach < side:  # it doubles, so that a large square takes few steps
            step = min(reach, side - reach)
            count = values.shape[axis] - step
            here, there = (
                values.narrow(axis, 0, count),
                values.narrow(axis, step, count),
            )
            last = values.narrow(axis, count, step)
            values = torch.cat((torch.maximum(here, there), last), axis)
            reach += step
    return values[:rows, :columns]
