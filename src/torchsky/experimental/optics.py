"""The blur that a mirror makes, fitted to stars, for a measured blur to start from.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** Light of wavelength ``l`` from a point gives the image

.. math::

    I_l(p) = \\mathcal F^{-1}\\left[ O_l(f)\\, e^{-2 \\pi^2 f^T C f}\\,
             \\mathrm{sinc}(f_x)\\,\\mathrm{sinc}(f_y) \\right](p), \\qquad
    O_l = \\text{autocorrelation of } A \\, e^{2 \\pi i W / l},

with the mirror ``A``, its wavefront ``W``, and a Gaussian of covariance ``C`` for the
jitter of the telescope and the charge that spreads between pixels. The passband is a mean
over a few wavelengths, weighted by the colour of the star where it is known.

**What the stars tell.** ``W`` in smooth modes, and ``C``, each a polynomial of the place on
the detector. That is a few numbers where a table has hundreds. So few stars are enough, and
diffraction says how much light lies in the faint wings, where a table cannot tell light
from background. What it cannot say, such as fine ripples of the mirror, is left to the
tables of :func:`~torchsky.experimental.psf.measure_psf`.

**Limits.** From the image of a star in focus, a wavefront and its mirror image cannot be
told apart. The fitted wavefront is therefore not a measurement of the optics, and only the
blur is returned. Air is not modelled: this is for telescopes in space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.func import jacfwd, vmap

from ..device import _to

__all__ = ["Optics"]

# Highest power of the wavefront's modes across the mirror. Focus, astigmatism, coma, trefoil
# and the first spherical ones are within it; piston and tilts are left out.
_POWERS = 4
# The constant part of the wavefront changes by about this share over the detector.
_CHANGE = 0.5
# Stars that shape the optics, and stars worked on at a time.
_STARS, _CHUNK = 30, 16
_ROUNDS = 12
# As in `psf`: standard deviations at which a pixel is left out, and the least error that
# the model is granted there.
_CLIP, _TRUST = 6.0, 0.05


@dataclass(frozen=True, eq=False)
class Optics:
    """A telescope in space, for ``measure_psf(..., start=)``.

    Args:
        pupil: ``(n, n)`` share of the light that passes at each place of a square that just
            holds the mirror: one on the mirror, zero in its hole and behind struts. ``x``
            goes along the columns of the detector, ``y`` along its rows.
        diameter: side of that square, metres.
        pixel: side of a detector pixel, arcsec.
        passband: middle and width of the filter, micron.
        wavefront: how large each mode of the wavefront's error may be, micron (one standard
            deviation).
        spread: jitter and spread of charge that are expected, pixels (one standard
            deviation of the Gaussian). The stars may change it.
    """

    pupil: Tensor
    diameter: float
    pixel: float
    passband: tuple[float, float]
    wavefront: float = 0.07
    spread: float = 0.2

    def __post_init__(self) -> None:
        p = self.pupil
        if p.ndim != 2 or p.shape[0] != p.shape[1] or not p.is_floating_point():
            raise ValueError("pupil must be a square floating-point image")
        if not bool((torch.isfinite(p) & (p >= 0)).all()) or not bool((p > 0).any()):
            raise ValueError("pupil must be finite, not negative, and let light pass")
        numbers = (self.diameter, self.pixel, *self.passband, self.wavefront)
        if not all(math.isfinite(v) and v > 0 for v in numbers) or self.spread < 0:
            raise ValueError("diameter, pixel, passband and wavefront must be positive")
        if self.passband[1] >= 2 * self.passband[0]:
            raise ValueError("passband must be a middle and a width, in micron")

    @classmethod
    def round(
        cls,
        diameter: float,
        pixel: float,
        passband: tuple[float, float],
        *,
        hole: float = 0.0,
        struts: tuple[float, ...] = (),
        strut: float = 0.02,
        size: int = 128,
        **more: float,
    ) -> Optics:
        """A round mirror with a round hole and straight struts.

        Args:
            diameter: of the mirror, metres.
            pixel: side of a detector pixel, arcsec.
            passband: middle and width of the filter, micron.
            hole: diameter of the hole over that of the mirror.
            struts: angles from the ``x`` axis towards ``y``, degrees. Each strut goes from
                the middle to the edge.
            strut: width of a strut over the diameter of the mirror.
            size: values of :attr:`pupil` along a side.
            more: ``wavefront`` and ``spread``.
        """
        fine = 4 * size  # an edge may hide a part of a value
        a = (torch.arange(fine, dtype=torch.float64) + 0.5) / fine * 2 - 1
        x, y = a, a[:, None]
        r2 = x**2 + y**2
        open_ = (r2 <= 1) & (r2 >= hole**2)
        for angle in struts:
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            open_ &= ~((x * c + y * s > 0) & ((y * c - x * s).abs() < strut))
        pupil = open_.double().unflatten(0, (size, 4)).unflatten(2, (size, 4))
        return cls(pupil.mean((1, 3)), diameter, pixel, passband, **more)


class _Law:
    """Images of stars from the numbers that describe the optics at their places.

    The numbers are those of the wavefront's modes, in units of ``wavefront``, and three of
    the movement: the factor ``L`` of ``C = L L^T``, less its expected value, pixels."""

    def __init__(self, optics: Optics, radius: int, device: torch.device) -> None:
        middle, width = optics.passband
        self.middle, self.step = middle, width / 3
        self.wavelengths = [middle + self.step * k for k in (-1, 0, 1)]
        # lambda / D in pixels for one micron
        self.unit = 1e-6 / optics.diameter * math.degrees(1) * 3600 / optics.pixel
        # the image repeats after `n` lambda / D: far enough for no ghost on the stamp
        least = math.ceil(3 * (radius + 1) / (self.unit * self.wavelengths[0]))
        n = self.n = max(32, least + least % 2)
        pupil = _to(optics.pupil.detach(), device, torch.float64)[None, None]
        # the mean over cells where there are too many values, straight lines where too few
        mode = "area" if len(optics.pupil) > n else "bilinear"
        self.pupil = torch.nn.functional.interpolate(pupil, size=(n, n), mode=mode)[
            0, 0
        ]
        self.modes = self._smooth() * optics.wavefront
        self.spread = optics.spread
        self.lags = (torch.arange(2 * n, dtype=torch.float64, device=device) - n) / n
        self.count = len(self.modes) + 3

    def _smooth(self) -> Tensor:
        """Polynomials over the mirror of unit root mean square, without piston and tilts."""
        n = self.n
        a = (torch.arange(n, dtype=torch.float64, device=self.pupil.device) + 0.5) / n
        x, y = 2 * a - 1, (2 * a - 1)[:, None]
        terms = [x ** (k - j) * y**j for k in range(_POWERS + 1) for j in range(k + 1)]
        columns = torch.stack([t.expand(n, n) for t in terms], -1).flatten(0, 1)
        weight = (self.pupil / self.pupil.sum()).sqrt().flatten()[:, None]
        _, r = torch.linalg.qr(columns * weight)
        r = r * r.diagonal().sign()[:, None]
        smooth = torch.linalg.solve_triangular(r, columns, upper=True, left=False)
        return (smooth.T[3:]).unflatten(1, (n, n))

    def shares(self, wavelength: Tensor) -> Tensor:
        """How much light each wavelength has, ``(N, 3)``, in a spectrum that is a straight
        line over the passband and has the mean ``wavelength`` ``(N,)``, micron."""
        slope = (wavelength - self.middle) / (2 * self.step)
        third = torch.full_like(slope, 1 / 3)
        return torch.stack([third - slope, third, third + slope], 1)

    def image(
        self, numbers: Tensor, place: Tensor, shares: Tensor, offsets: Tensor
    ) -> Tensor:
        """What the pixels at ``offsets`` along both axes record of a unit of light from a
        star at ``place``, ``(2,)`` pixels, with ``shares`` ``(3,)`` of the wavelengths."""
        n, shape = self.n, numbers[:-3]
        wavefront = torch.einsum("m,mij->ij", shape, self.modes)
        a, b, c = numbers[-3:].unbind()
        out = torch.zeros((), dtype=torch.float64, device=numbers.device)
        for share, wavelength in zip(shares.unbind(), self.wavelengths):
            scale = self.unit * wavelength
            turn = 2 * math.pi / wavelength * wavefront
            field = torch.complex(self.pupil * turn.cos(), self.pupil * turn.sin())
            wave = torch.fft.fft2(field, s=(2 * n, 2 * n))
            power = wave.real**2 + wave.imag**2
            pass_ = torch.fft.fftshift(torch.fft.ifft2(power)) / power.mean()
            pass_ = pass_.conj()  # so that a tilt towards x moves light towards x
            f = self.lags / scale  # cycles per pixel
            along = (self.spread + a) * f + b * f[:, None]
            across = (self.spread + c) * f[:, None]
            pass_ = pass_ * torch.exp(-2 * math.pi**2 * (along**2 + across**2))
            pass_ = pass_ * torch.sinc(f) * torch.sinc(f)[:, None]
            x, y = (2 * math.pi * (offsets - p)[:, None] * f for p in place.unbind())
            left, right = (torch.complex(v.cos(), v.sin()) for v in (y, x))
            out = out + share * (left @ pass_ @ right.T).real / (n * scale) ** 2
        return out

    def images(
        self, numbers: Tensor, place: Tensor, shares: Tensor, offsets: Tensor
    ) -> Tensor:
        """:meth:`image` of ``N`` stars."""
        one = vmap(self.image, in_dims=(0, 0, 0, None), chunk_size=_CHUNK)
        return one(numbers, place, shares, offsets)

    def slopes(
        self, numbers: Tensor, place: Tensor, shares: Tensor, offsets: Tensor
    ) -> Tensor:
        """Their change with every number and with the place, ``(N, pixels, count + 2)``."""

        def one(both: Tensor, share: Tensor) -> Tensor:
            return self.image(both[:-2], both[-2:], share, offsets)

        both = torch.cat([numbers, place], 1)
        return vmap(jacfwd(one), chunk_size=_CHUNK)(both, shares).flatten(1, 2)


def _fit_optics(
    optics: Optics,
    data: Tensor,
    variance: Tensor,
    valid: Tensor,
    per_light: Tensor,
    basis: Tensor,
    place: Tensor,
    wavelength: Tensor | None,
    position_error: float,
    free_level: bool,
) -> tuple[_Law, Tensor]:
    """The optics that stars show, by Gauss-Newton steps.

    Args:
        data: ``(N, n, n)`` stamps without the sources beside the star.
        variance: of the stamps, without the light of the star.
        valid: the values to use.
        per_light: ``(N,)`` variance that a unit of light adds.
        basis: ``(N, B)`` polynomials at the places of the stars on the detector.
        place: ``(N, 2)`` places from the middle pixel of the stamp.
        wavelength: ``(N,)`` mean wavelength of the light of every star, micron. ``None``
            is the middle of the passband.

    Returns:
        the law, and its numbers ``(B, count)`` for every polynomial.
    """
    radius = data.shape[-1] // 2
    law = _Law(optics, radius, data.device)
    peak = torch.where(valid, data / variance.sqrt(), 0.0).flatten(1).amax(1)
    best = torch.argsort(peak, descending=True)[:_STARS]
    data, variance, valid, basis, place = (
        v[best] for v in (data, variance, valid, basis, place)
    )
    per_light = per_light[best]
    if wavelength is None:
        wavelength = torch.full_like(per_light, law.middle)
    else:
        wavelength = wavelength[best]
    trials = [
        _descend(
            law,
            focus,
            data,
            variance,
            valid,
            per_light[:, None, None],
            basis,
            place,
            law.shares(wavelength),
            position_error,
            free_level,
        )
        for focus in (
            0.7,
            -0.7,
        )  # a flat wavefront is a saddle: its even modes have no slope
    ]
    return law, min(trials, key=lambda t: t[0])[1]


def _descend(
    law: _Law,
    focus: float,
    data: Tensor,
    variance: Tensor,
    valid: Tensor,
    per_light: Tensor,
    basis: Tensor,
    listed: Tensor,
    shares: Tensor,
    position_error: float,
    free_level: bool,
) -> tuple[float, Tensor]:
    """How badly the law fits, from one start, and its numbers there."""
    n, k, b = len(data), law.count, basis.shape[1]
    eye = torch.eye(b * k, dtype=data.dtype, device=data.device)
    offsets = torch.arange(data.shape[-1], dtype=data.dtype, device=data.device)
    offsets = offsets - data.shape[-1] // 2
    # one standard deviation of every number: its mean, and its change over the detector
    size = torch.ones(b, k, dtype=data.dtype, device=data.device)
    size[1:] *= _CHANGE
    size[:, -3:] *= max(law.spread, 0.1)
    local = basis[:, :, None] * size  # (N, B, count)
    c = torch.zeros_like(size)
    c[0, [0, 2]] = focus  # x**2 and y**2
    place = listed.clone()
    tight = 1 / position_error**2

    def draw(c: Tensor, place: Tensor) -> Tensor:
        return law.images((local * c).sum(1), place, shares, offsets)

    def columns(image: Tensor) -> Tensor:
        parts = [image, torch.ones_like(image)] if free_level else [image]
        return torch.stack(parts, -1).flatten(1, 2)

    def settle(image: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
        """Flux and level of every star, and what they leave."""
        a = columns(image)
        aw = a * weight.flatten(1)[..., None]
        normal = aw.mT @ a
        ridge = 1e-10 * normal.diagonal(dim1=1, dim2=2) + 1e-30
        right = aw.mT @ data.flatten(1)[..., None]
        s = torch.linalg.solve(normal + torch.diag_embed(ridge), right)
        return s[..., 0], (data.flatten(1)[..., None] - a @ s).view_as(data)

    def cost(left: Tensor, weight: Tensor, c: Tensor, place: Tensor) -> float:
        stars = (left**2 * weight).sum() + tight * ((place - listed) ** 2).sum()
        return float(stars + (c**2).sum())

    image = draw(c, place)
    found, left = settle(image, valid / variance)
    damp, before, now = 1e-2, math.inf, math.inf
    for _ in range(_ROUNDS):
        # the noise with the photons of the stars and the error of the law; as in `psf`
        light = image * found[:, :1, None].clamp(min=0)
        noise = variance + per_light * light
        wrong = light * light.amax((1, 2), keepdim=True)
        tells = valid & (light**2 > noise)
        share = (((left**2 - noise) * tells).sum((1, 2))) / (wrong * tells).sum(
            (1, 2)
        ).clamp(min=1e-30)
        scatter2 = max(float(share.median()), 1e-6)
        good = (share <= 9 * max(scatter2, 1e-4)) & (found[:, 0] > 0)
        near = left**2 <= _CLIP**2 * (noise + max(scatter2, _TRUST**2) * wrong)
        weight = torch.where(valid & near, 1 / (noise + scatter2 * wrong), 0.0)
        weight = weight * good[:, None, None]
        found, left = settle(image, weight)
        now = cost(left, weight, c, place)

        slopes = (
            law.slopes((local * c).sum(1), place, shares, offsets) * found[:, :1, None]
        )
        root = weight.sqrt().flatten(1)[..., None]
        q, _ = torch.linalg.qr(columns(image) * root + 1e-30)
        slopes = slopes * root
        slopes = slopes - q @ (q.mT @ slopes)  # flux and level follow
        normal = slopes.mT @ slopes
        right = (slopes.mT @ (left.flatten(1)[..., None] * root))[..., 0]
        # the places follow too
        own = normal[:, k:, k:] + tight * eye[:2, :2]
        pull = right[:, k:] - tight * (place - listed)
        back = torch.linalg.solve(own, normal[:, k:, :k])
        h = normal[:, :k, :k] - normal[:, :k, k:] @ back
        g = right[:, :k] - (back.mT @ pull[..., None])[..., 0]
        h = torch.einsum("nam,nmk,nbk->ambk", local, h, local).reshape(b * k, b * k)
        h = h + eye
        g = torch.einsum("nam,nm->am", local, g).flatten() - c.flatten()
        for _ in range(6):
            step = torch.linalg.solve(h + damp * torch.diag(h.diagonal()), g)
            step = step.view(b, k)
            follow = (
                pull - (normal[:, k:, :k] @ (local * step).sum(1)[..., None])[..., 0]
            )
            move = torch.linalg.solve(own, follow[..., None])[..., 0].clamp(-0.3, 0.3)
            trial = c + step, place + move
            drawn = draw(*trial)
            fluxes, rest = settle(drawn, weight)
            after = cost(rest, weight, *trial)
            if after < now:
                break
            damp = max(8 * damp, 1e-3)
        else:
            break
        c, place = trial
        image, found, left = drawn, fluxes, rest
        before, now, damp = now, after, damp / 6
        if before - now < 1e-3 * n:  # a change that no star would notice
            break
    # the starts give the pixels different weights, so compare them by a measure without
    miss = torch.log1p(left**2 / (4 * noise))
    return float(torch.where(valid, miss, 0.0).sum()), c * size
