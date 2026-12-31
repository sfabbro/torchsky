"""The blur of a crowded field, and its stars, measured in turn.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** One exposure is a smooth background and a sum of points,

.. math::

    d_p = \\sum_k a_k P_k(p) + \\sum_j f_j \\, T(p - x_j;\\, x_j) + n_p,

with ``T`` the blur of :func:`~torchsky.experimental.psf.measure_psf` and ``P_k`` Legendre
polynomials over the detector. Where stars overlap, neither half can be had alone: a list
that lacks the faint stars puts their light into the blur, and a wrong blur leaves rings
that look like faint stars.

**Method.** The two are fitted in turn. Given the blur, the fluxes and places of all stars
and the background are one sparse linear problem, solved by conjugate gradients, so no star
is fitted without its neighbours. What it leaves is searched with the blur as the filter
for stars that are missing. Given the stars, the light of all but the brightest is taken
off, and the blur is measured from those.

**False stars.** The noise in which a star has to stand out holds the error of the blur
beside brighter ones, as large as stars that were left out of its fit show it
(:attr:`~torchsky.experimental.psf.MeasuredPSF.error`). And it has to stand out of a free
level around it, or the halo of a bright star, where it reaches beyond the tables, would be
filled with faint ones. A star closer to a listed one than
half the width of the blur is not looked for: its light and an error of the place of the
listed one look alike.

**Limits.** Few stars with wide, uneven halos, as behind adaptive optics: false stars still
fill the halos, and :func:`~torchsky.experimental.psf.measure_psf` does better there.

**Promotion needs**: a comparison with DAOPHOT or a like code on real crowded fields, from
the ground and from space, in ``torchsky-harness``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..device import _to
from .psf import (
    MeasuredPSF,
    StarField,
    _given,
    _Legendre,
    _model_error,
    _order,
    _Reads,
    _Stamps,
    measure_psf,
)
from .render import PSFModes

__all__ = ["CrowdedField", "measure_crowded"]

# Standard deviation of one step of a place, pixels. It keeps a faint star from leaving in
# one step; several steps may add up to more.
_STEP = 0.3
# Solves in a row, as the noise and the slopes follow the fluxes and places; and where a
# solve ends.
_SOLVES, _TOLERANCE, _MOST = 2, 1e-4, 300


@dataclass(frozen=True, eq=False)
class CrowdedField:
    """The stars of one exposure, fitted together.

    Args:
        x: ``(S,)`` columns.
        y: ``(S,)`` rows.
        flux: ``(S,)`` light within the radius of the blur, in the data's unit.
        flux_error: ``(S,)`` its standard deviation from the noise and the error of the
            blur, were the other stars known. Beside a star that overlaps it is larger.
        listed: ``(S,)`` the index in the list that was given, or -1 for a star found here.
        background: ``(H, W)`` the smooth level.
        residual: ``(H, W)`` the data less all of it, zero where the mask is ``False``.
    """

    x: Tensor
    y: Tensor
    flux: Tensor
    flux_error: Tensor
    listed: Tensor
    background: Tensor
    residual: Tensor


class _Points:
    """Images of unit sources, each on its own few pixels, summed to a detector image."""

    def __init__(self, psf: MeasuredPSF, place: Tensor, tint: Tensor, shape, radius):
        table, n = psf.response.psf, len(place)
        assert isinstance(table, PSFModes)
        if psf.colour is not None:  # second, as `measure_psf` has it
            modes = torch.cat([table.modes[:1], psf.colour[None], table.modes[1:]])
            table = replace(table, modes=modes)
        knots, _, grid = _given(table, radius, place.device, psf.fwhm)
        basis = _Legendre(_order(len(knots) - (psf.colour is not None)), shape)
        corner, one = place.round() - radius, place.new_ones(n)
        number, side = torch.arange(n, device=place.device), 2 * radius + 1
        blank = place.new_zeros(1, 1, 1).expand(n, side, side)
        stamps = _Stamps(
            number,
            number,
            corner,
            blank,
            blank,
            blank,
            one,
            place,
            number,
            number * 0,
            place - corner,
            place - corner,
            one,
            one,
            tint=None if psf.colour is None else tint,
        )
        # (S, 3, n, n): a unit source and its slopes as it moves
        self.shapes = torch.stack(_Reads(stamps, grid, basis).shapes(knots), 1)
        # a rim takes what falls beside the detector
        self.rim, (h, w) = side, shape
        self.size = (h + 2 * side, w + 2 * side)
        o = torch.arange(side, device=place.device)
        first = corner.long() + side
        rows = (first[:, 1, None] + o).clamp(0, self.size[0] - 1)
        columns = (first[:, 0, None] + o).clamp(0, self.size[1] - 1)
        self.at = rows[:, :, None] * self.size[1] + columns[:, None]

    def add(self, stamps: Tensor) -> Tensor:
        """``(H, W)`` sum of ``(S, n, n)``."""
        out = stamps.new_zeros(self.size[0] * self.size[1])
        out.index_add_(0, self.at.flatten(), stamps.flatten())
        r = self.rim
        return out.view(self.size)[r:-r, r:-r]

    def read(self, image: Tensor) -> Tensor:
        """``(S, n, n)`` of ``(H, W)``, the transpose of :meth:`add`."""
        return F.pad(image, [self.rim] * 4).flatten()[self.at]

    def light(self, flux: Tensor) -> Tensor:
        return self.shapes[:, 0] * flux[:, None, None]


def _conjugate(normal: Callable[[Tensor], Tensor], right: Tensor, unit: Tensor):
    """Solve ``normal(x) = right`` with the diagonal ``unit`` as preconditioner."""
    x, r = torch.zeros_like(right), right
    z = r / unit
    p, rz = z, (r * z).sum()
    end = _TOLERANCE**2 * rz
    for _ in range(_MOST):
        if float(rz) <= float(end):
            break
        q = normal(p)
        a = rz / (p * q).sum()
        x, r = x + a * p, r - a * q
        z = r / unit
        new = (r * z).sum()
        p, rz = z + new / rz * p, new
    return x


def _against_level(
    light: Tensor, data: Tensor, square: Tensor, shape: Tensor, one: Tensor
) -> tuple[Tensor, Tensor]:
    """Flux of a source over a free level around it, and its signal-to-noise ratio.

    The arguments are weighted sums over a window: of the data times the shape of the
    source, of the data, of the shape squared, of the shape, and of one."""
    one = one.clamp(min=1e-30)
    tells = (square - shape**2 / one).clamp(min=1e-30)
    flux = (light - shape * data / one) / tells
    return flux, flux * tells.sqrt()


class _Scene:
    """The stars of one exposure as they stand, and the steps that improve them."""

    def __init__(self, field: StarField, radius: int, order: int) -> None:
        device = field.data.device
        if device.type == "mps":  # no float64 there
            device = torch.device("cpu")

        def own(v: Tensor) -> Tensor:
            return _to(v.detach(), device, torch.float64)

        self.field, self.radius = field, radius
        h, w = self.shape = (int(field.data.shape[0]), int(field.data.shape[1]))
        data, variance = own(field.data), own(field.variance)
        self.keep = torch.isfinite(data) & torch.isfinite(variance) & (variance > 0)
        if field.mask is not None:
            self.keep &= _to(field.mask, device)
        self.data = torch.where(self.keep, data, 0.0)
        self.variance = torch.where(self.keep, variance, 1.0)
        self.photon = own(torch.as_tensor(field.photon)).expand(h, w)
        self.place = torch.stack([own(field.x), own(field.y)], 1)
        n = len(self.place)
        self.listed = torch.arange(n, device=device)
        self.star = torch.ones(n, dtype=torch.bool, device=device)
        if field.star is not None:
            self.star = _to(field.star, device)
        self.wavelength = self.place.new_full((n,), torch.nan)
        if field.wavelength is not None:
            self.wavelength = own(field.wavelength)
        self.flux = self.place.new_zeros(n)
        y, x = torch.meshgrid(
            torch.arange(h, device=device).double(),
            torch.arange(w, device=device).double(),
            indexing="ij",
        )
        self.smooth = _Legendre(order, self.shape)(x, y)  # (H, W, B)
        self.background = torch.zeros_like(self.data)
        # stars beyond the edge whose light does not reach the detector
        self._take(
            ((self.place > -radius) & (self.place < x.new_tensor([w, h]) + radius)).all(
                1
            )
        )

    def _take(self, some: Tensor) -> None:
        for name in ("place", "listed", "star", "wavelength", "flux"):
            setattr(self, name, getattr(self, name)[some])

    def _points(self, psf: MeasuredPSF) -> _Points:
        tint = torch.zeros_like(self.flux)
        if psf.wavelength is not None:
            tint = (self.wavelength / psf.wavelength - 1).nan_to_num(0.0)
        return _Points(psf, self.place, tint, self.shape, self.radius)

    def _weight(self, points: _Points, error: float) -> Tensor:
        """Inverse variance with the photons of the stars and the error of their blur."""
        light = points.light(self.flux)
        wrong = points.add(_model_error(light)) * error**2
        seen = self.photon * points.add(light).clamp(min=0)
        return torch.where(self.keep, 1 / (self.variance + seen + wrong), 0.0)

    def solve(self, psf: MeasuredPSF) -> None:
        """Fluxes, places and background together, about the current ones."""
        n, b = len(self.flux), self.smooth.shape[-1]
        points = self._points(psf)
        weight = self._weight(points, max(psf.error, psf.scatter))
        seen = points.read(weight)
        diagonal = torch.einsum("syx,skyx->sk", seen, points.shapes**2)
        # A move is a flux times a slope. A source without light does not move, and one
        # that no pixel sees keeps none.
        lit = self.flux[:, None] > 0
        rigid = 1e-9 * diagonal + (diagonal <= 0)
        rigid[:, 1:] += torch.where(
            lit,
            1 / (_STEP * self.flux[:, None].where(lit, 1.0)) ** 2,
            1e9 * diagonal[:, 1:],
        )
        flat = (self.smooth**2 * weight[..., None]).sum((0, 1))
        unit = torch.cat([(diagonal + rigid).flatten(), flat.clamp(min=1e-30)])

        def back(image: Tensor) -> Tensor:
            stars = torch.einsum("syx,skyx->sk", points.read(image), points.shapes)
            return torch.cat(
                [stars.flatten(), torch.einsum("yx,yxb->b", image, self.smooth)]
            )

        def normal(v: Tensor) -> Tensor:
            stars, level = v[:-b].view(n, 3), v[-b:]
            image = points.add(torch.einsum("sk,skyx->syx", stars, points.shapes))
            out = back(weight * (image + self.smooth @ level))
            out[:-b] += (rigid * stars).flatten()
            return out

        found = _conjugate(normal, back(weight * self.data), unit)
        stars = found[:-b].view(n, 3)
        self.flux = stars[:, 0]
        self.background = self.smooth @ found[-b:]
        move = stars[:, 1:] / self.flux[:, None].clamp(min=1e-30)
        self.place = self.place + move.clamp(-0.5, 0.5).where(
            self.flux[:, None] > 0, 0.0
        )

    def judge(self, psf: MeasuredPSF) -> tuple[Tensor, Tensor, Tensor, _Points]:
        """Flux errors, what is left, its weight, and the images of the stars."""
        points = self._points(psf)
        weight = self._weight(points, max(psf.error, psf.scatter))
        tells = (points.read(weight) * points.shapes[:, 0] ** 2).sum((1, 2))
        left = self.data - self.background - points.add(points.light(self.flux))
        return tells.rsqrt(), left * self.keep, weight, points

    def _reach(self, psf: MeasuredPSF) -> int:
        """Half the side of the window in which a star has to stand out of its level."""
        return min(self.radius, math.ceil(2 * psf.fwhm))

    def drop(self, psf: MeasuredPSF, min_snr: float) -> None:
        """Forget the stars that do not stand out."""
        _, left, weight, points = self.judge(psf)
        r = self._reach(psf)
        inner = slice(self.radius - r, self.radius + r + 1)

        def near(stamps: Tensor) -> Tensor:
            return stamps[:, inner, inner]

        shape, w = near(points.shapes[:, 0]), near(points.read(weight))
        own = near(points.read(left)) + shape * self.flux[:, None, None]
        light, data, square, one = (
            (w * v).sum((1, 2)) for v in (own * shape, own, shape**2, shape)
        )
        _, snr = _against_level(light, data, square, one, w.sum((1, 2)))
        self._take((self.flux > 0) & (snr > min_snr))

    def search(self, psf: MeasuredPSF, min_snr: float) -> None:
        """Add the stars that stand out of what the others leave."""
        _, left, weight, _ = self.judge(psf)
        h, w = self.shape
        fine, reach = psf.oversample, self._reach(psf)
        table = _to(psf.at((w - 1) / 2, (h - 1) / 2), left.device, left.dtype)
        cells = torch.arange(-reach, reach + 1, device=left.device) * fine
        cells = cells + len(table) // 2
        shape = table[cells][:, cells] * (fine**2 / float(table.sum()))
        flat = torch.ones_like(shape)

        def match(image: Tensor, kernel: Tensor) -> Tensor:
            return F.conv2d(image[None, None], kernel[None, None], padding=reach)[0, 0]

        seen = left * weight
        flux, snr = _against_level(
            match(seen, shape),
            match(seen, flat),
            match(weight, shape**2),
            match(weight, shape),
            match(weight, flat),
        )
        top = F.max_pool2d(snr[None, None], 3, 1, 1)[0, 0]
        y, x = torch.nonzero((snr == top) & (snr > min_snr) & self.keep, as_tuple=True)
        place = torch.stack([x, y], 1).to(self.place)
        apart = self._apart(place, psf.fwhm / 2)
        place, x, y = place[apart], x[apart], y[apart]
        n = len(place)
        self.place = torch.cat([self.place, place])
        self.flux = torch.cat([self.flux, flux[y, x]])
        self.listed = torch.cat([self.listed, self.listed.new_full((n,), -1)])
        self.star = torch.cat([self.star, self.star.new_ones(n)])
        self.wavelength = torch.cat(
            [self.wavelength, self.wavelength.new_full((n,), torch.nan)]
        )

    def _apart(self, place: Tensor, least: float) -> Tensor:
        """Which of ``place`` lie farther than ``least`` from every star."""
        out = torch.ones(len(place), dtype=torch.bool, device=place.device)
        if len(self.place):
            for some in torch.arange(len(place), device=place.device).split(4096):
                out[some] = torch.cdist(place[some], self.place).amin(1) > least
        return out

    def improve(self, psf: MeasuredPSF, min_snr: float) -> None:
        """Fit the stars, look for more, and fit again."""
        for _ in range(2):  # stars hide behind those that are found first
            for _ in range(_SOLVES):
                self.solve(psf)
            self.drop(psf, min_snr)
            self.search(psf, min_snr)
        for _ in range(_SOLVES):
            self.solve(psf)
        self.drop(psf, min_snr)
        self.solve(psf)

    def bright(self, psf: MeasuredPSF, count: int) -> StarField:
        """The exposure with its brightest stars alone."""
        points = self._points(psf)
        rank = torch.where(self.star, self.flux, -torch.inf)
        most = torch.zeros_like(self.star)
        most[torch.argsort(rank, descending=True)[:count]] = True
        light = points.light(self.flux.where(~most, 0.0))
        rest = points.add(light)
        noise = self.variance + self.photon * rest.clamp(min=0)
        noise = noise + points.add(_model_error(light)) * psf.error**2
        coloured = self.field.wavelength is not None
        return StarField(
            self.data - self.background - rest,
            noise,
            self.place[most, 0],
            self.place[most, 1],
            self.keep,
            self.photon,
            self.star[most],
            self.wavelength[most] if coloured else None,
        )

    def result(self, psf: MeasuredPSF) -> CrowdedField:
        error, left, *_ = self.judge(psf)
        like = self.field.data

        def own(v: Tensor) -> Tensor:
            return _to(v, like.device, like.dtype)

        return CrowdedField(
            own(self.place[:, 0]),
            own(self.place[:, 1]),
            own(self.flux),
            own(error),
            _to(self.listed, like.device),
            own(self.background),
            own(left),
        )


def measure_crowded(
    fields: StarField | Sequence[StarField],
    radius: int,
    *,
    rounds: int = 3,
    min_snr: float = 5.0,
    max_stars: int = 100,
    background_order: int = 0,
    **options: Any,
) -> tuple[MeasuredPSF, list[CrowdedField]]:
    """Measure the blur where stars overlap, and every star with it.

    Finds the faint stars that a list lacks, fits all stars together, and measures the blur
    again without the light of the faint ones, ``rounds`` times.

    Args:
        fields: exposures that share one blur, as for
            :func:`~torchsky.experimental.psf.measure_psf`. Their lists need to hold the
            bright stars alone. Mask saturated pixels and cosmic rays: what is left of
            them is taken for stars.
        radius: how far the tables reach, in pixels.
        rounds: of stars and blur in turn. Two or three are enough as a rule.
        min_snr: signal-to-noise ratio of the faintest star that is kept or added, with the
            error of the blur in the noise.
        max_stars: the brightest stars of every exposure that shape the blur.
        background_order: of the polynomials of the smooth background.
        **options: for :func:`~torchsky.experimental.psf.measure_psf`, such as ``start``,
            ``order`` or ``max_order``.

    Returns:
        The blur, and the stars of every exposure.
    """
    fields = [fields] if isinstance(fields, StarField) else list(fields)
    if isinstance(rounds, bool) or rounds < 1:
        raise ValueError("rounds must be at least 1")
    if not min_snr > 0:
        raise ValueError("min_snr must be positive")
    if background_order < 0:
        raise ValueError("background_order must not be negative")
    # a first blur, the same all over the detector, from what is known
    first = {k: v for k, v in options.items() if k not in ("order", "max_order")}
    psf = measure_psf(fields, radius, order=0, max_stars=max_stars, **first)
    scenes = [_Scene(f, radius, background_order) for f in fields]
    for _ in range(rounds):
        for scene in scenes:
            scene.improve(psf, min_snr)
        alone = [scene.bright(psf, max_stars) for scene in scenes]
        psf = measure_psf(
            alone,
            radius,
            max_stars=max_stars * len(alone),
            **{"background": False, **options},
        )
    for scene in scenes:
        scene.solve(psf)
    return psf, [scene.result(psf) for scene in scenes]
