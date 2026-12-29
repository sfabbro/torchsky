"""What the light of a place in some bands tells of its light in another: a prior of spectra.

The log of the light along the log of the wavelength is a mixture of kinds. Every kind has a
mean spectrum and a few shapes that may be added to it. The first of them is the level,
which is how bright a place is; the weights of the others are normal, with a mean and a
covariance that depend on the kind and on its shift. The kinds of galaxies also slide
along the axis: a redshift ``z`` is a shift by ``ln(1 + z)``, and it is the same for all
bands. The kinds of stars, dust and nebulae stay where they are. A last kind, a plain slope
with a bend, takes what no other explains.

The level has a wide prior, but it must have one. A source so far away that hydrogen takes
all of its light in the bands at hand could be of any brightness in the others, and the
mean of what they may show would be without end.

A kind at one shift is a *class*. In a class the light of all bands is normal, with a
covariance of few shapes and a rest that each band has for itself, so every solve has the
size of the shapes and not of the bands.

Private to :mod:`torchsky.experimental.learned`.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .. import _native
from ..device import _to

STEP = 0.02  # of the log of the wavelength, along the spectra
LOW, HIGH = math.log(0.009), math.log(40.0)  # their ends, in the frame of the source
APART, FURTHEST = 0.08, 2.71  # steps and end of the shifts: the last one is z = 13
SEEN = math.log(0.13), math.log(28.0)  # the observed bands that they were taught on
# Beyond these bands: how far a spectrum may turn, for each unit of the log.
SLOPE, BEND = 1.0, 0.1
PLAIN = 0.3  # the rest that a band has for itself in the last kind
TURNS = 7  # steps towards the light of a faint value, before the last one
MOST = 60.0  # beyond this, an exponential of a single does not count or is without end


class Classes(NamedTuple):
    """The classes as the bands of one field see them. Those that share their rest follow
    each other."""

    mean: Tensor  # (C, B), log of the light in MJy/sr
    shapes: Tensor  # (C, B, J), the first is the level, the same for all bands
    rest: Tensor  # (G, B), variance that each band has for itself, for every group of classes
    odds: Tensor  # (C,), log of how frequent a class is
    sizes: tuple[int, ...]  # classes of every group
    # (C,), which step of the shift it stands at. The kinds that stay in place come after
    # the last step, and then the plain kind
    steps: Tensor


def forest(shift: Tensor, rest: Tensor) -> Tensor:
    """The optical depth of the hydrogen between the galaxies, ``(S, R)``, in the mean over
    many lines of sight (Madau 1995, ApJ 441, 18), at the wavelengths ``rest`` in micron of
    a source at each ``shift``."""
    far = torch.exp(shift)[:, None]
    seen = rest * far
    lines = (
        (0.121567, 0.0036),
        (0.102572, 0.0017),
        (0.097254, 0.0012),
        (0.094974, 0.00093),
    )
    depth = sum(
        torch.where(rest < line, a * (seen / line) ** 3.46, 0.0) for line, a in lines
    )
    x, far = seen / 0.0912, far.expand_as(seen)
    more = (
        0.25 * x**3 * (far**0.46 - x**0.46)
        + 9.4 * x**1.5 * (far**0.18 - x**0.18)
        - 0.7 * x**3 * (x**-1.32 - far**-1.32)
        - 0.023 * (far**1.68 - x**1.68)
    )
    return depth + torch.where((rest < 0.0912) & (x > 1), more.clamp(min=0), 0.0)


def leans(shift: Tensor) -> Tensor:
    """Four ways in which the odds of the steps may lean, ``(4, steps)``: to light that does
    not shift, to the plain kind, to far sources, and to both ends of the shifts."""
    x, none = 2 * shift / shift[-1] - 1, torch.zeros(2, dtype=shift.dtype)
    ways = torch.stack(
        [torch.cat([m, none]) for m in (0 * x, 0 * x, x, 1.5 * x**2 - 0.5)]
    )
    ways[0, -2] = ways[1, -1] = 1
    return ways


class Spectra(nn.Module):
    """The kinds of spectra, the same for every place. ``forward`` gives their classes for
    the bands of a field."""

    grid: Tensor
    shift: Tensor
    depth: Tensor
    leans: Tensor

    def __init__(self, moving: int = 4, still: int = 3, shapes: int = 5) -> None:
        super().__init__()
        self.moving, self.still, self.count = moving, still, shapes
        grid = torch.arange(LOW, HIGH, STEP, dtype=torch.float64)
        shift = torch.arange(0, FURTHEST, APART, dtype=torch.float64)
        for name, value in (
            ("grid", grid),
            ("shift", shift),
            ("depth", forest(shift, torch.exp(grid))),
            ("leans", leans(shift)),
        ):
            self.register_buffer(name, value.float(), persistent=False)
        rows = len(grid), shapes
        self.mean = nn.Parameter(torch.zeros(moving + still, rows[0]))
        self.shapes = nn.Parameter(torch.zeros(moving + still, *rows))
        # the weights of the shapes in every class but the last: their mean, and a lower
        # triangle that spreads them, with the log of its diagonal
        kinds = moving * len(shift) + still
        self.centre = nn.Parameter(torch.zeros(kinds, shapes))
        self.spread = nn.Parameter(torch.zeros(kinds, shapes, shapes))
        # log variance, and log length, of the light that walks around the shapes
        self.rough = nn.Parameter(torch.tensor([-6.0, -3.0]))
        self.odds = nn.Parameter(torch.zeros(moving, len(shift)))  # of every shift
        self.odd = nn.Parameter(
            torch.full((still + 1,), -3.0)
        )  # of what does not shift
        self.haze = nn.Parameter(torch.zeros(()))  # log of the depth over its mean
        # how bright every class is, as the log of the light, and the log of how far that
        # may be off. The last kind has no mean spectrum, so its level says it all.
        self.level = nn.Parameter(
            torch.cat(
                [
                    -3 * shift.float().repeat(moving),
                    torch.zeros(still),
                    -torch.full((1,), 4.0),
                ]
            )
        )
        self.reach = nn.Parameter(torch.full((kinds + 1,), math.log(3.0)))

    def forward(self, wave: Tensor, width: Tensor) -> Classes:
        """The classes for bands at the wavelengths ``wave`` ``(B,)`` with the width
        ``width``, in micron."""
        device = wave.device
        shift, grid, light = self.shift, self.grid, -self.depth * torch.exp(self.haze)
        half = (width / wave / 2).clamp(1e-3, 0.95)
        x = torch.log(wave)
        near = x.clamp(
            *SEEN
        )  # a band beyond is told as at the end, and a power law from it
        low, high = near + torch.log1p(-half), near + torch.log1p(half)
        edge = grid - STEP / 2
        moved = shift[:, None, None]
        box = (
            torch.minimum(high[:, None] - moved, edge + STEP)
            - torch.maximum(low[:, None] - moved, edge)
        ).clamp(min=0)  # (S, B, R), how much of every step a band sees
        box = box / box.sum(-1, True)
        mean, shapes = [], []
        for k in range(self.moving + self.still):
            seen = (
                box * torch.exp(self.mean[k] + light)[:, None]
                if k < self.moving
                else box[:1] * torch.exp(self.mean[k])
            )
            whole = seen.sum(-1)
            mean.append(torch.log(whole.clamp(min=1e-30)))
            shapes.append(seen @ self.shapes[k] / whole.clamp(min=1e-30)[..., None])
        # a light that walks with a memory, in the mean over a band
        ratio = 2 * half / torch.exp(self.rough[1])
        walk = 2 * (ratio - 1 + torch.exp(-ratio)) / ratio**2 * torch.exp(self.rough[0])
        away = x - x.mean()
        plain = torch.zeros(1, len(x), self.count, device=device, dtype=x.dtype)
        plain[0, :, 0] = away
        if self.count > 1:
            plain[0, :, 1] = away**2 / 2
        m, a = torch.cat(mean), torch.cat(shapes)
        m = m + (a @ self.centre[..., None])[..., 0]
        size = self.spread.diagonal(dim1=1, dim2=2).exp()
        a = a @ (self.spread.tril(-1) + torch.diag_embed(size))
        m = torch.cat([m, m.new_zeros(1, len(x))]) + self.level[:, None]
        level = torch.exp(self.reach)[:, None, None].expand(-1, len(x), 1)
        columns = [level, torch.cat([a, plain])]
        beyond = x - near
        if bool(beyond.any()):  # X-rays and radio: a slope and a bend from the end on
            for d in (beyond.clamp(max=0), beyond.clamp(min=0)):
                if bool(d.any()):
                    turn = torch.stack([SLOPE * d, BEND * d**2 / 2], -1)
                    turn = turn.expand(len(m), -1, -1).clone()
                    turn[-1] = 0  # the last kind does this by itself
                    columns.append(turn)
        many = len(shift)
        steps = [*range(many)] * self.moving + [many] * self.still + [many + 1]
        weight = torch.cat([self.odds.flatten(), self.odd + math.log(many)])
        return Classes(
            m,
            torch.cat(columns, -1),
            torch.stack(
                [walk + PLAIN**2 * (beyond != 0), torch.full_like(walk, PLAIN**2)]
            ),
            torch.log_softmax(weight, 0),
            (len(m) - 1, 1),
            torch.tensor(steps, device=device),
        )


def steps_of(z: Tensor, error: Tensor, still: Tensor, spectra: Spectra) -> Tensor:
    """How much more likely than usual the steps of the shift are, ``(N, steps)``, for light
    that has the redshift ``z`` with a normal error, or that does not shift where ``still``."""
    shift, usual = spectra.shift.double(), torch.exp(spectra.odds.detach().double())
    stays = torch.exp(spectra.odd.detach().double()[:-1]).sum() * len(shift)
    usual = torch.cat([usual.sum(0), stays[None]])
    middle = torch.log1p(z.clamp(min=0)).clamp(max=float(shift[-1]))[:, None]
    wide = (error / (1 + z.clamp(min=0))).clamp(min=1e-3 * APART)[:, None]
    ends = torch.cat([shift[:1] - APART, shift, shift[-1:] + APART])
    t = (ends - middle) / wide
    # a kind at one step stands for the shifts up to the next ones, less and less
    normal = torch.exp(-(t**2) / 2) / math.sqrt(2 * math.pi)
    ramp = wide * (t * torch.special.ndtr(t) + normal)
    here = (ramp[:, 2:] - 2 * ramp[:, 1:-1] + ramp[:, :-2]).clamp(min=0)
    here = here / here.sum(1, True)
    share = torch.cat([here * ~still[:, None], still[:, None].double()], 1)
    more = share * usual.sum() / usual
    # and nothing on the plain kind
    return torch.cat([more, torch.ones_like(more[:, :1])], 1)


class Parts(NamedTuple):
    """What the solves of one group need of its classes."""

    mean: Tensor  # (C, S)
    shapes: Tensor  # (S, C, J)
    rest: Tensor  # (S,)
    odds: Tensor  # (C,)
    pairs: Tensor  # (S, C * J * (J + 1) / 2), the products of the shapes
    lean: Tensor  # (S, C * J), the mean times the shapes


def parts(classes: Classes) -> list[Parts]:
    out = []
    for m, a, rest, odds in zip(
        *(x.split(classes.sizes) for x in classes[:2]),
        classes.rest,
        classes.odds.split(classes.sizes),
        strict=True,
    ):
        a = a.permute(1, 0, 2)
        n = a.shape[-1]
        pairs = torch.stack(
            [a[..., i] * a[..., j] for i in range(n) for j in range(i + 1)], -1
        )
        out.append(
            Parts(m, a, rest, odds, pairs.flatten(1), (m.T[..., None] * a).flatten(1))
        )
    return out


def one_group(y: Tensor, noise: Tensor, g: Parts) -> tuple[Tensor, Tensor, Tensor]:
    """For every class of a group, ``(P, T, C)``: the log of its weight for band ``T`` once
    the others are known, its guess of the band, and the variance of that guess."""
    cells, bands = noise.shape
    classes, count = g.shapes.shape[1:]
    w = 1 / (noise + g.rest)
    # around the mean light, so that single precision is enough; the prior of the level
    # moves along
    middle = torch.einsum("ps,pts->pt", w, y) / w.sum(1, True)
    away = y - middle[..., None]
    ahead = middle[..., None] / g.shapes[0, :, 0]
    pull = w[:, None] * away
    m = (w @ g.pairs).view(cells, classes, -1).unbind(-1)
    b = (pull @ g.shapes.reshape(bands, -1)).view(cells, bands, classes, count)
    b = list((b - (w @ g.lean).view(cells, 1, classes, count)).unbind(-1))
    b[0] = b[0] - ahead
    lp = (
        (pull * away).sum(-1, True) - 2 * pull @ g.mean.T + (w @ (g.mean**2).T)[:, None]
    ) + ahead**2
    root: dict[tuple[int, int], Tensor] = {}  # Cholesky, all cells and classes at once
    u: list[Tensor] = []
    size, at = torch.zeros_like(m[0]), 0
    for i in range(count):
        for j in range(i + 1):
            s = m[at] - sum(root[i, n] * root[j, n] for n in range(j))
            at += 1
            if i == j:  # one over the diagonal
                root[i, i] = (s + 1).rsqrt()
                size = size - torch.log(root[i, i])
            else:
                root[i, j] = s * root[j, j]
        t = b[i] - sum(root[i, n][:, None] * u[n] for n in range(i))
        u.append(t * root[i, i][:, None])
        lp = lp - u[-1] ** 2
    lp = g.odds - lp / 2 - size[:, None] + torch.log(w).sum(1)[:, None, None] / 2
    # the guess with the band itself left out
    q: list[Tensor] = []
    fit, own = g.mean.T, w[..., None]
    lever = torch.zeros_like(lp)
    for i in range(count):
        t = g.shapes[..., i] - sum(root[i, n][:, None] * q[n] for n in range(i))
        q.append(t * root[i, i][:, None])
        fit, lever = fit + q[-1] * u[i], lever + q[-1] ** 2
    less = (1 - own * lever).clamp(min=1e-6)
    miss = (away.diagonal(dim1=1, dim2=2)[..., None] - fit) / less
    lp = lp + (own * less * miss**2 - torch.log(own * less)) / 2
    guess = y.diagonal(dim1=1, dim2=2)[..., None] - miss
    return lp, guess, lever / less + g.rest[:, None]


def together(lp: Tensor, guess: Tensor, far: Tensor) -> tuple[Tensor, Tensor]:
    """One guess of all classes, and its variance as a share of the light. It is the log of
    the mean of their light: the mean of the logs would follow the few in which the light
    breaks off."""
    lp = torch.log_softmax(lp, -1)
    best = torch.logsumexp(lp + guess, -1)
    off = guess - best[..., None]
    one, two, three = (torch.exp((lp + k * off).clamp(-MOST, 40)) for k in range(3))
    return best, (three * far + three - 2 * two + one).sum(-1)


def hear(
    y: Tensor, noise: Tensor, classes: Classes, known: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """What the other bands tell of each band: the log of its light, and the variance of
    that guess as a share of the light, each ``(P, B)``.

    ``y`` ``(P, B, B)`` holds, for every cell and target, the log of the light of all bands
    as the target would show them; ``noise`` ``(P, B)`` the variance of these logs.
    ``known`` ``(P, steps)`` is what others know of the shift of a cell: it adds to the log
    of the odds of the classes at every one of ``classes.steps``. On the CPU in single
    precision, C++ does the solves."""
    if _in_cpp(y):
        known = y.new_empty(0) if known is None else known
        return _Hear.apply(y, noise, known, *classes)
    more = None if known is None else known[:, classes.steps]  # (P, C)
    groups = parts(classes)
    # the caches of a processor want few cells at a time, a GPU many
    many = max(1, 2**26 // classes.shapes.numel())
    chunk = 256 if y.device.type == "cpu" else many
    out = []
    for a in range(0, len(y), chunk):
        each = [one_group(y[a : a + chunk], noise[a : a + chunk], g) for g in groups]
        lp, guess, far = (torch.cat(x, -1) for x in zip(*each, strict=True))
        lp = lp if more is None else lp + more[a : a + chunk, None]
        out.append(together(lp, guess, far))
    guess, far = zip(*out, strict=True)
    return torch.cat(guess), torch.cat(far)


def _in_cpp(y: Tensor) -> bool:
    return (
        y.device.type == "cpu"
        and y.dtype == torch.float32
        and _native.cpp is not None
        and hasattr(torch.ops.torchsky, "spectra_hear")
    )


class _Hear(torch.autograd.Function):
    """The solves in C++ (``cpp_src/spectra``) with their gradient."""

    @staticmethod
    def forward(ctx, y, noise, known, mean, shapes, rest, odds, sizes, steps):
        given = y, noise, mean, shapes, rest, odds, torch.tensor(sizes), steps, known
        ctx.save_for_backward(*given)
        return torch.ops.torchsky.spectra_hear(*given)

    @staticmethod
    def backward(ctx, guess, far):
        learn = any(ctx.needs_input_grad[3:7])  # the classes too
        light, noise, known, *kinds = torch.ops.torchsky.spectra_hear_backward(
            *ctx.saved_tensors, guess, far, learn
        )
        known = known if known.numel() else None
        return light, noise, known, *(kinds if learn else (None,) * 4), None, None


def seen_as(
    value: Tensor, noise: Tensor, ahead: Tensor, far: Tensor
) -> tuple[Tensor, Tensor]:
    """What a value with the variance ``noise`` says of the log of its light: a normal
    number, as its mean and its variance. The others say ``ahead`` for this log, with the
    variance ``far``.

    The log of a value near zero is far from normal. So this looks at the light that the
    value and the others together find most likely. Where the others expect less light than
    the noise, a band that sees nothing has nothing to say. Where they expect more, it says
    that there is less."""

    def step(y: Tensor) -> Tensor:
        """From ``y`` towards the most likely log, by its slope and its bend. The bend is
        never far below what it is where the light is that of the value."""
        light = torch.exp(y)
        slope = (y - ahead) / far + (light - value) * light / noise
        bend = 1 / far + (2 * light - value) * light / noise
        least = (1 / far + light**2 / noise) / 8
        return (slope / torch.maximum(bend, least)).clamp(-1.5, 1.5)

    with torch.no_grad():
        y = torch.log(above(value, noise))
        for _ in range(TURNS):
            y = (y - step(y)).clamp(-12, 20)
    y = y - step(y)  # the last step carries the slopes of the solution
    light = torch.exp(y)
    return y + ((value - light) / light).clamp(-3, 3), noise / light**2


def above(value: Tensor, noise: Tensor) -> Tensor:
    """The value where it is well above its noise, of the variance ``noise``, else about
    this noise."""
    return ((value + (value**2 + 4 * noise).sqrt()) / 2).clamp(min=1e-4)


def without_noise(noise: Tensor, classes: Classes) -> Tensor:
    """The variance of a band ``(B,)`` once its class and all others are known up to the
    variance ``noise`` ``(B,)``, in the mean over the classes."""
    device = torch.device("cpu") if noise.device.type == "mps" else noise.device
    noise, *kinds = (_to(x, device, torch.float64) for x in (noise, *classes[:4]))
    _, shapes, rest, odds = kinds
    far = torch.zeros_like(noise)
    for a, r, p in zip(
        shapes.split(classes.sizes), rest, odds.split(classes.sizes), strict=True
    ):
        w = 1 / (noise + r)
        inner = torch.einsum("s,csi,csj->cij", w, a, a)
        prior = torch.eye(a.shape[-1], device=device, dtype=torch.float64)
        lever = torch.einsum("csi,cij,csj->cs", a, torch.linalg.inv(inner + prior), a)
        far = far + torch.exp(p) @ (lever / (1 - w * lever).clamp(min=1e-9) + r)
    return far
