"""The blur of an instrument, measured from the stars on its exposures.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** Around star ``i``, at detector position ``X_i``, pixel ``p`` holds

.. math::

    d_p = g_i + \\sum_j f_j \\sum_m b_m(X_i) \\, T_m(p - x_j) + n_p,

with ``j`` running over the star and every listed source beside it. The tables ``T_m``
are effective: the pixel is already in them. ``T_0`` is the blur averaged over the
detector and the others change its shape with position, along the Legendre polynomials
``b_m``. They are quintic splines on cells finer than a pixel, so stars that fall on
different parts of a pixel, on one exposure or on many dithered ones, show detail that no
single star has.

**Colour.** Mirrors and air blur red light and blue light differently. Where the mean
wavelength ``l_i`` of the light of the stars is known, one more table joins the sum, with
the factor ``b(l_i) = l_i / l_0 - 1`` about that of the mean star. To first order in the
slope of a spectrum over the passband this is exact, so the blur of a galaxy follows from
its colour: :meth:`MeasuredPSF.response_of`.

**Prior.** Each table is a smooth Gaussian random field about a round start (a Moffat
profile fitted to the stars, or a table of the caller), with a standard deviation in
proportion to that start. Places that no star shows keep the start.

**What is chosen by the stars themselves.** How much the tables may leave the start, and
the order of the polynomials, are those that predict stars left out of the fit best. The
same test gives :attr:`MeasuredPSF.error`, how wrong the blur is at a star it never saw.

**Conventions.** Positions are 0-indexed pixel centres, ``x`` along columns and ``y``
along rows. ``T_0`` sums to one within ``radius`` and the others to zero: light beyond
``radius`` is not counted, and a level under a star cannot be told from a flat wing.
Positions and the blur trade a shift, so the blur has its centroid, under a round
Gaussian window of its own width, at zero everywhere on the detector.

**Promotion needs**: a comparison with PSFEx and Piff on reserved stars of real
exposures, from the ground and from space, in ``torchsky-harness``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import torch
from torch import Tensor

from ..device import _to
from ..map.operators.nested_kernel import _fast_len
from .record import (
    _NODES,
    Exposure,
    Response,
    _as_wcs,
    _spline_response,
    _splines,
)
from .optics import Optics, _fit_optics
from .render import PSFModes

__all__ = ["MeasuredPSF", "StarField", "Stars", "measure_psf"]

# Cells across the full width at half maximum of the blur, at least; and per pixel, at least.
_ACROSS, _FINEST = 3.5, 2
# Correlation length of the prior over the width of the blur. A telescope passes nothing
# finer than about its width, and the prior still gives such detail 0.3 of its amplitude.
_SMOOTH = 0.25
# Standard deviations of the tables, in units of the start, that are tried.
_MEAN_SCALES = (0.1, 0.3, 1.0, 3.0)
_CHANGE_SCALES = (0.03, 0.1, 0.3)
# That of the table of colour, about a start that already gets wider or narrower with the
# wavelength as the stars do.
_COLOUR_SCALE = 0.3
# A pixel farther than this from the model, in standard deviations, is not used. The model
# may at that point have this scatter, or a blur that is too wide would
# throw out the very pixels that show it.
_CLIP, _TRUST = 6.0, 0.05
# Rounds of stars and tables in turn, and the relative residual and the number of steps at
# which a solve for the tables ends: while choosing, where each fit goes on from the last
# one, and at the end.
_CHOOSING, _FINAL = (2, 3e-3, 40), (6, 3e-4, 200)
# Stamps fitted at a time; bounds the memory.
_CHUNK = 64


# ------------------------------------------------------------------ nouns
@dataclass(frozen=True, eq=False)
class StarField:
    """An exposure of one detector and where its sources are.

    Args:
        data: ``(H, W)`` calibrated values. A smooth background may remain.
        variance: ``(H, W)`` noise variance. It must not be computed from the values
            themselves, which biases every flux low: give that of the background, and
            ``photon`` for the light of the stars.
        x: ``(S,)`` columns of all known sources, to about half a pixel. List faint
            neighbours too: they are fitted along with the stars.
        y: ``(S,)`` rows.
        mask: ``(H, W)`` Boolean, ``True`` for the values to use. Leave out saturated ones.
        photon: variance that a unit of light adds to a value: one over the gain in
            electrons per unit of ``data``, one number or ``(H, W)``. Zero if ``variance``
            has it already.
        star: ``(S,)`` Boolean, ``False`` for sources that may not shape the blur, for
            example galaxies.
        wavelength: ``(S,)`` mean wavelength of the light that the detector counts of each
            source, micron: that of its spectrum times the passband. From the colours of the
            stars, to about a tenth of their spread. ``NaN`` where it is not known.
    """

    data: Tensor
    variance: Tensor
    x: Tensor
    y: Tensor
    mask: Tensor | None = None
    photon: float | Tensor = 0.0
    star: Tensor | None = None
    wavelength: Tensor | None = None

    @classmethod
    def of(
        cls,
        exposure: Exposure,
        ra_deg: Tensor,
        dec_deg: Tensor,
        star: Tensor | None = None,
        wavelength: Tensor | None = None,
    ) -> StarField:
        """The exposure of a record, and the places of the sources on the sky.

        Those that it does not see are left out. With a list of stars, such as Gaia's, the
        blur of an exposure is ``measure_psf(StarField.of(exposure, ra, dec), 12).response``,
        and a function that says so opens the exposures of a camera without a public blur:
        :func:`~torchsky.experimental.telescopes.open_exposures` takes it as its ``blur``."""
        x, y = _as_wcs(exposure.wcs).world_to_pixel(ra_deg, dec_deg)
        rows, columns = exposure.data.shape
        seen = (x > -0.5) & (x < columns - 0.5) & (y > -0.5) & (y < rows - 0.5)
        return cls(
            exposure.data,
            exposure.variance,
            x[seen],
            y[seen],
            exposure.keep,
            exposure.photon,
            None if star is None else star[seen],
            None if wavelength is None else wavelength[seen],
        )

    def __post_init__(self) -> None:
        if self.data.ndim != 2 or not self.data.is_floating_point():
            raise ValueError("data must be a floating-point tensor of shape (H, W)")
        for name, value in (("variance", self.variance), ("mask", self.mask)):
            if value is not None and value.shape != self.data.shape:
                raise ValueError(f"{name} must have the shape of data")
        if self.x.ndim != 1 or self.x.shape != self.y.shape:
            raise ValueError("x and y must be vectors of one length")
        if not bool((torch.isfinite(self.x) & torch.isfinite(self.y)).all()):
            raise ValueError("x and y must be finite")
        if self.star is not None and self.star.shape != self.x.shape:
            raise ValueError("star must have the shape of x")
        if self.wavelength is not None:
            if self.wavelength.shape != self.x.shape:
                raise ValueError("wavelength must have the shape of x")
            if bool((self.wavelength <= 0).any()):
                raise ValueError("wavelength must be positive")
        for name, value in (("mask", self.mask), ("star", self.star)):
            if value is not None and value.dtype != torch.bool:
                raise TypeError(f"{name} must be Boolean")
        photon = torch.as_tensor(self.photon)
        if photon.ndim and photon.shape != self.data.shape:
            raise ValueError("photon must be one number or have the shape of data")
        if not bool((torch.isfinite(photon) & (photon >= 0)).all()):
            raise ValueError("photon must be finite and not negative")


@dataclass(frozen=True, eq=False)
class Stars:
    """The stars bright enough to tell of the blur, and what became of each.

    Args:
        field: ``(N,)`` index of the exposure.
        source: ``(N,)`` index in the lists of that :class:`StarField`.
        x: ``(N,)`` fitted column.
        y: ``(N,)`` fitted row.
        flux: ``(N,)`` light within ``radius``, in the data's unit.
        background: ``(N,)`` level under the star.
        misfit: ``(N,)`` mean square of what the model leaves, in units of the expected
            error (noise and :attr:`MeasuredPSF.scatter`), each pixel counted by how much it
            tells of the star. About one for a star like the others.
        used: ``(N,)`` Boolean, ``False`` for stars unlike the others, such as pairs and
            galaxies. They did not shape the blur.
    """

    field: Tensor
    source: Tensor
    x: Tensor
    y: Tensor
    flux: Tensor
    background: Tensor
    misfit: Tensor
    used: Tensor


@dataclass(frozen=True)
class _Legendre:
    """Products of Legendre polynomials up to a total ``order`` over a detector."""

    order: int
    shape: tuple[int, int]

    @property
    def terms(self) -> list[tuple[int, int]]:
        return [(n - j, j) for n in range(self.order + 1) for j in range(n + 1)]

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        """``(..., M)`` at detector pixels; the first is one everywhere."""
        powers = []
        for p, n in ((x, self.shape[1]), (y, self.shape[0])):
            half = max((n - 1) / 2, 1.0)
            t = (p - (n - 1) / 2) / half
            rows = [torch.ones_like(t), t]
            for k in range(1, self.order):
                rows.append(((2 * k + 1) * t * rows[k] - k * rows[k - 1]) / (k + 1))
            powers.append(rows)
        return torch.stack([powers[0][i] * powers[1][j] for i, j in self.terms], -1)


@dataclass(frozen=True, eq=False)
class MeasuredPSF:
    """A blur measured from stars.

    Args:
        response: the blur for :class:`~torchsky.experimental.record.Exposure`. It holds
            for every exposure that has the same optics and seeing as the measured ones, and
            says how far ``error`` may put a flux off.
        order: of the polynomials with which the shape changes over the detector, beyond
            what the start says.
        fwhm: full width at half maximum, in pixels, of the round profile it starts from.
        scatter: how much more than their noise the used stars differ from the model: root
            mean square of a pixel, as a fraction of the light in the brightest one. Where a
            star is fainter it falls with the square root of the light.
        error: the same for stars that were left out of the fit: how wrong the blur is at
            a place without a star. Zero means that the noise of the stars hides it. If it
            is no larger than ``scatter``, more stars of the same kind would not help.
        stars: every star that was considered.
        wavelength: of the mean star, micron, for which ``response`` holds. ``None`` if the
            wavelengths of the stars were not given.
        colour: ``(K, K)`` change of the blur as the wavelength grows, per share of
            ``wavelength``, on the cells of :meth:`at`.
    """

    response: Response
    order: int
    fwhm: float
    scatter: float
    error: float
    stars: Stars
    wavelength: float | None = None
    colour: Tensor | None = None

    @property
    def oversample(self) -> int:
        """Cells of the tables per pixel."""
        psf = self.response.psf
        assert isinstance(psf, PSFModes)
        return psf.oversample

    def response_of(self, wavelength: float) -> Response:
        """The blur of sources whose light has this mean wavelength, micron."""
        if self.wavelength is None or self.colour is None:
            raise ValueError("the wavelengths of the stars were not given")
        psf = self.response.psf
        assert isinstance(psf, PSFModes)
        modes = psf.modes.clone()
        modes[0] += (wavelength / self.wavelength - 1) * self.colour
        return replace(self.response, psf=replace(psf, modes=modes))

    def at(self, x: float, y: float, wavelength: float | None = None) -> Tensor:
        """The blur ``(K, K)`` at a detector pixel, on :attr:`oversample` cells per pixel.

        Every ``oversample``-th cell is what the pixels around a star record of a unit of
        its light. Without ``wavelength`` it is that of the mean star."""
        if wavelength is not None:
            return replace(self, response=self.response_of(wavelength)).at(x, y)
        psf = self.response.psf
        assert isinstance(psf, PSFModes)
        where = (
            torch.tensor(float(v), dtype=torch.float64, device=psf.modes.device)
            for v in (x, y)
        )
        c = self.response._coefficients(*where)
        return torch.einsum("q,qyx->yx", c.to(psf.modes.dtype), psf.modes)


# ------------------------------------------------------------------ splines
def _filter(size: int, device: torch.device) -> Tensor:
    """Response of the splines at the cells, for a square of ``size`` cells."""
    turns = torch.fft.fftfreq(size, dtype=torch.float64, device=device)
    one = _spline_response(turns)
    return one[:, None] * one


@dataclass(frozen=True)
class _Grid:
    """The cells of the tables: ``fine`` per pixel, out to ``radius`` pixels and a margin."""

    radius: int
    fine: int
    device: torch.device

    @property
    def half(self) -> int:
        """Cells from the middle to the edge of a table."""
        return (self.radius + 1) * self.fine

    @property
    def size(self) -> int:
        n = 2 * (self.half + _NODES // 2) + 1
        while _fast_len(n) != n or n % 2 == 0:
            n += 1
        return n

    def axis(self) -> Tensor:
        """Offsets of the cells from the middle, pixels."""
        middle = self.size // 2
        cells = torch.arange(self.size, dtype=torch.float64, device=self.device)
        return (cells - middle) / self.fine

    def knots(self, table: Tensor) -> Tensor:
        """Coefficients of the splines through ``(..., size, size)``."""
        spectrum = torch.fft.fft2(table) / _filter(self.size, self.device)
        return torch.fft.ifft2(spectrum).real

    def values(self, knots: Tensor) -> Tensor:
        """The table behind coefficients: the reverse of :meth:`knots`."""
        spectrum = torch.fft.fft2(knots) * _filter(self.size, self.device)
        return torch.fft.ifft2(spectrum).real

    def reads(self, place: Tensor, side: int) -> _Lines:
        """How ``side`` pixels in a row read a table whose middle is at ``place`` ``(P,)``."""
        pixel = torch.arange(side, dtype=torch.float64, device=self.device)
        # a pixel is a whole number of cells, so all pixels lie at one fraction of a cell
        first = self.size // 2 - place * self.fine
        low = torch.floor(first)
        weights, slopes = _splines(first - low, 1)
        nodes = torch.arange(1 - _NODES // 2, _NODES // 2 + 1, device=self.device)
        cells = low.long()[:, None, None] + self.fine * pixel.long()[:, None] + nodes
        inside = (pixel - place[:, None]).abs() <= self.radius + 1
        return _Lines(
            cells.clamp(0, self.size - 1),
            weights[:, None] * inside[..., None],
            slopes[:, None] * inside[..., None] * self.fine,
            self.size,
        )


@dataclass(frozen=True)
class _Lines:
    """Weights of the cells that pixels in a row read. Zero beyond the table."""

    cells: Tensor  # (P, n, nodes)
    weights: Tensor  # (P, n, nodes)
    slopes: Tensor  # (P, n, nodes) the change per pixel of offset
    size: int

    def matrix(self) -> Tensor:
        """The weights as matrices ``(P, n, size)``."""
        out = self.weights.new_zeros(*self.cells.shape[:2], self.size)
        return out.scatter_add_(-1, self.cells, self.weights)

    def rows(self, tables: Tensor, which: Tensor, weights: Tensor) -> Tensor:
        """Rows ``(P, n, size)`` of the tables ``which`` ``(P,)`` of ``(N, size, size)``."""
        first = which[:, None] * self.size
        lines = tables.flatten(0, 1)
        out = weights.new_zeros(*weights.shape[:2], self.size)
        for k in range(_NODES):
            out += lines[first + self.cells[..., k]] * weights[..., k, None]
        return out

    def columns(self, rows: Tensor, weights: Tensor) -> Tensor:
        """Values ``(P, n, n)`` of ``rows`` ``(P, n, size)`` at the pixels."""
        out = weights.new_zeros(*rows.shape[:2], weights.shape[1])
        for k in range(_NODES):
            cells = self.cells[:, None, :, k].expand_as(out)
            out += rows.gather(2, cells) * weights[:, None, :, k]
        return out


# ------------------------------------------------------------------ stamps
@dataclass
class _Stamps:
    """The pixels around ``N`` stars and the sources that reach them.

    A pair is one source on one stamp; the first ``N`` pairs are the stars themselves."""

    field: Tensor  # (N,)
    source: Tensor  # (N,)
    corner: Tensor  # (N, 2) column and row of the first pixel
    data: Tensor  # (N, n, n)
    variance: Tensor  # (N, n, n)
    valid: Tensor  # (N, n, n)
    per_light: Tensor  # (N,) variance that a unit of light adds
    basis_at: Tensor  # (N, 2) where on the detector the star is
    stamp: Tensor  # (P,) the stamp of a pair
    slot: Tensor  # (P,) the number of a pair on its stamp
    listed: Tensor  # (P, 2) listed column and row, from the corner
    place: Tensor  # (P, 2) current column and row
    flux: Tensor  # (P,)
    level: Tensor  # (N,)
    free_level: bool = True
    tint: Tensor | None = (
        None  # (N,) the wavelength over that of the mean star, less one
    )

    @property
    def side(self) -> int:
        return int(self.data.shape[-1])

    def take(self, some: Tensor) -> _Stamps:
        """The stamps ``some`` ``(N,)`` marks."""
        number = torch.cumsum(some, 0) - 1
        pair = some[self.stamp]
        by_stamp = (
            "field source corner data variance valid per_light basis_at level".split()
        )
        by_pair = "slot listed place flux".split()
        return _Stamps(
            stamp=number[self.stamp[pair]],
            free_level=self.free_level,
            tint=None if self.tint is None else self.tint[some],
            **{k: getattr(self, k)[some] for k in by_stamp},
            **{k: getattr(self, k)[pair] for k in by_pair},
        )


def _cut(
    fields: Sequence[StarField], radius: int, min_snr: float, max_stars: int
) -> _Stamps:
    """Stamps of the brightest sources that may be stars, brightest first."""
    device = fields[0].data.device
    if device.type == "mps":  # no float64 there
        device = torch.device("cpu")
    o = torch.arange(-radius, radius + 1, device=device)
    r2 = o[:, None] ** 2 + o**2
    # a first flux and its noise, within a third of the radius
    near = r2 <= max(radius / 3, 1.5) ** 2
    ring = r2 > (0.7 * radius) ** 2
    parts = []
    for k, f in enumerate(fields):
        x, y = (_to(v.detach(), device, torch.float64) for v in (f.x, f.y))
        h, w = f.data.shape
        data, variance = (
            _to(v.detach(), device, torch.float64) for v in (f.data, f.variance)
        )
        valid = torch.isfinite(data) & torch.isfinite(variance) & (variance > 0)
        if f.mask is not None:
            valid &= _to(f.mask, device)
        cx, cy = x.round().long(), y.round().long()
        on = (cx >= 0) & (cy >= 0) & (cx < w) & (cy < h)
        if f.star is not None:
            on &= _to(f.star, device)
        s = torch.nonzero(on)[:, 0]
        if not s.numel():
            continue
        rows, columns = cy[s][:, None] + o, cx[s][:, None] + o
        on_y, on_x = (rows >= 0) & (rows < h), (columns >= 0) & (columns < w)
        at = rows.clamp(0, h - 1)[:, :, None], columns.clamp(0, w - 1)[:, None]
        v = valid[at] & on_y[:, :, None] & on_x[:, None]
        d = torch.where(v, data[at], 0.0)
        var = torch.where(v, variance[at], 1.0)
        level = torch.where(v & ring, d, torch.nan).flatten(1).nanmedian(1).values
        light = ((d - level[:, None, None]) * (near & v)).sum((1, 2))
        photon = _to(torch.as_tensor(f.photon), device, torch.float64)
        photon = photon.expand(h, w)[cy[s], cx[s]]
        noise = ((var * (near & v)).sum((1, 2)) + photon * light.clamp(min=0)).sqrt()
        snr = light / noise
        core = r2 <= 2  # the pixels that hold the peak must all be there
        good = (snr >= min_snr) & v[:, core].all(1)  # false for NaN
        good &= v.double().mean((1, 2)) > 0.5
        s = s[good]
        photon = photon[good]
        parts.append((k, s, x, y, d[good], var[good], v[good], snr[good], photon))
    count = sum(len(p[1]) for p in parts)
    if not count:
        raise ValueError(f"no star has a signal-to-noise ratio of {min_snr:g}")
    snr = torch.cat([p[7] for p in parts])
    keep = torch.zeros(count, dtype=torch.bool, device=device)
    keep[torch.argsort(snr, descending=True)[:max_stars]] = True

    field, source, corner, per_light, where = [], [], [], [], []
    stamp, slot, listed = [], [], []
    begin = kept = 0
    for k, s, x, y, *_, photon in parts:
        taken = keep[begin : begin + len(s)]
        begin += len(s)
        s, photon = s[taken], photon[taken]
        c = torch.stack([x[s].round(), y[s].round()], 1) - radius
        field.append(torch.full_like(s, k))
        source.append(s)
        corner.append(c)
        per_light.append(photon)
        where.append(torch.stack([x[s], y[s]], 1))
        # the sources that reach a stamp, the star itself first
        everything = torch.stack([x, y], 1)
        reach = ((everything - c[:, None] - radius).abs() < 2 * radius + 1).all(2)
        reach[torch.arange(len(s)), s] = False
        i, j = torch.nonzero(reach, as_tuple=True)
        order = torch.cumsum(reach, 1)[i, j]
        me = torch.arange(len(s), device=device)
        stamp += [me + kept, i + kept]
        slot += [torch.zeros_like(me), order]
        listed += [everything[s] - c, everything[j] - c[i]]
        kept += len(s)
    pair = torch.cat(stamp)
    number = torch.cat(slot)
    first = torch.argsort(number * kept + pair)  # the stars first, in order
    listed_all = torch.cat(listed)[first]
    return _Stamps(
        torch.cat(field),
        torch.cat(source),
        torch.cat(corner),
        torch.cat([p[4] for p in parts])[keep],
        torch.cat([p[5] for p in parts])[keep],
        torch.cat([p[6] for p in parts])[keep],
        torch.cat(per_light),
        torch.cat(where),
        pair[first],
        number[first],
        listed_all,
        listed_all.clone(),
        torch.zeros(len(pair), dtype=torch.float64, device=device),
        torch.zeros(kept, dtype=torch.float64, device=device),
    )


def _tint(s: _Stamps, fields: Sequence[StarField]) -> float | None:
    """Give the stamps their colour. Returns the wavelength of the mean star."""
    known = [f.wavelength for f in fields if f.wavelength is not None]
    if not known:
        return None
    if len(known) < len(fields):
        raise ValueError("give the wavelengths for all exposures or for none")
    first = torch.tensor([0] + [len(w) for w in known[:-1]]).cumsum(0)
    every = torch.cat([_to(w.detach(), s.data.device, torch.float64) for w in known])
    wavelength = every[first.to(s.field.device)[s.field] + s.source]
    mean = float(wavelength.nanmean())
    if not math.isfinite(mean):
        raise ValueError("no star has a wavelength")
    s.tint = (wavelength / mean - 1).nan_to_num(0.0)
    return mean


class _Reads:
    """Tables to stamps, for the sources ``pairs`` at their places, and the transpose."""

    def __init__(
        self, s: _Stamps, grid: _Grid, basis: _Legendre, pairs: slice = slice(None)
    ) -> None:
        place = s.place[pairs]
        self.stamp, self.count = s.stamp[pairs], len(s.data)
        self.x, self.y = (grid.reads(v, s.side) for v in place.unbind(1))
        c = basis(*s.basis_at.unbind(1))  # (N, M)
        if s.tint is not None:  # the table of colour is the second
            c = torch.cat([c[:, :1], s.tint[:, None], c[:, 1:]], 1)
        self.c = c

    def _tables(self, knots: Tensor) -> Tensor:
        """The table ``(N, G, G)`` of every stamp."""
        return (self.c @ knots.flatten(1)).unflatten(1, knots.shape[1:])

    def shapes(self, knots: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Images ``(P, n, n)`` of unit sources and their slopes as the source moves."""
        tables, x, y = self._tables(knots), self.x, self.y
        rows = y.rows(tables, self.stamp, y.weights)
        slopes = y.rows(tables, self.stamp, y.slopes)
        return (
            x.columns(rows, x.weights),
            -x.columns(rows, x.slopes),
            -x.columns(slopes, x.weights),
        )

    def image(self, knots: Tensor, flux: Tensor) -> Tensor:
        """The light ``(N, n, n)`` of all sources on every stamp."""
        rows = self.y.rows(self._tables(knots), self.stamp, self.y.weights)
        return self.add(self.x.columns(rows, self.x.weights), flux)

    def add(self, shapes: Tensor, flux: Tensor) -> Tensor:
        """The light ``(N, n, n)`` on every stamp, from the shape of every source."""
        out = shapes.new_zeros(self.count, *shapes.shape[1:])
        return out.index_add_(0, self.stamp, shapes * flux[:, None, None])

    @cached_property
    def _matrices(self) -> tuple[Tensor, Tensor]:
        return self.y.matrix().flatten(0, 1), self.x.matrix()

    def back(self, image: Tensor, flux: Tensor) -> Tensor:
        """The transpose of :meth:`image` in ``knots``, ``(M, G, G)``."""
        rows, columns = self._matrices
        each = (image[self.stamp] * flux[:, None, None]) @ columns
        return torch.stack(
            [
                rows.T @ (each * c[:, None, None]).flatten(0, 1)
                for c in self.c[self.stamp].unbind(1)
            ]
        )


# ------------------------------------------------------------------ stars, given the blur
def _noise(s: _Stamps, light: Tensor, scatter: float) -> Tensor:
    """Variance of the stamps with the photons of ``light`` and the error of the model.

    The latter goes with the light, as that of photons does: a flux is then close to the
    plain sum of the light, whatever the error of the shape. Were it a fixed share of the
    light, the wings would weigh as much as the core, and a wrong wing would set the flux."""
    photons = s.per_light[:, None, None] * light.clamp(min=0)
    return s.variance + photons + scatter**2 * _model_error(light)


def _model_error(light: Tensor) -> Tensor:
    """Square of the error of the light for a ``scatter`` of one."""
    return light.clamp(min=0) * light.amax((1, 2), keepdim=True).clamp(min=0)


def _fit_stars(
    s: _Stamps,
    knots: Tensor,
    grid: _Grid,
    basis: _Legendre,
    scatter: float,
    position_error: float,
    steps: int = 3,
) -> tuple[Tensor, Tensor]:
    """Fit fluxes, places and levels in ``s``. Returns the light and the pixels in use."""
    lights, uses = [], []
    for low in range(0, len(s.data), _CHUNK):
        some = torch.zeros(len(s.data), dtype=torch.bool, device=grid.device)
        some[low : low + _CHUNK] = True
        part = s.take(some)
        light, use = _fit_part(part, knots, grid, basis, scatter, position_error, steps)
        pair = some[s.stamp]
        s.place[pair], s.flux[pair], s.level[some] = part.place, part.flux, part.level
        lights.append(light)
        uses.append(use)
    return torch.cat(lights), torch.cat(uses)


def _fit_part(
    s: _Stamps,
    knots: Tensor,
    grid: _Grid,
    basis: _Legendre,
    scatter: float,
    position_error: float,
    steps: int,
) -> tuple[Tensor, Tensor]:
    n, k = len(s.data), int(s.slot.max()) + 1
    size, use = 1 + 3 * k, s.valid
    reads = _Reads(s, grid, basis)
    shapes = reads.shapes(knots)
    light = reads.add(shapes[0], s.flux)
    column = 1 + s.slot  # flux of a pair; its two shifts follow, k and 2 k later
    for step in range(steps + 1):
        moving = step > 0 or bool((s.flux > 0).any())
        design = s.data.new_zeros(n, size, s.side**2)
        design[:, 0] = 1.0
        for i, shape in enumerate(shapes[: 3 if moving else 1]):
            scale = 1.0 if i == 0 else s.flux[:, None]
            design[s.stamp, column + i * k] = shape.flatten(1) * scale
        # a source that has no light here, or cannot be placed, stays where it is
        prior = s.data.new_ones(n, size) * 1e-12
        target = s.data.new_zeros(n, size)
        prior[:, 1 + k :] = 1 / position_error**2
        if not s.free_level:
            design[:, 0] = 0.0
        for i in (0, 1):
            target[s.stamp, column + (i + 1) * k] = (s.listed - s.place)[:, i]
        variance = _noise(s, light, scatter)
        weight = torch.where(use, 1 / variance, 0.0).flatten(1)
        normal = (design * weight[:, None]) @ design.mT
        right = (design @ (weight * s.data.flatten(1))[..., None])[..., 0]
        unit = (normal.diagonal(dim1=1, dim2=2) + prior).clamp(min=1e-30).rsqrt()
        normal = normal + torch.diag_embed(prior)
        normal = normal * unit[:, None] * unit[:, :, None]
        normal = normal + 1e-10 * torch.eye(
            size, dtype=normal.dtype, device=grid.device
        )
        right = (right + prior * target) * unit
        solution = torch.linalg.solve(normal, right[..., None])[..., 0] * unit
        s.level = solution[:, 0]
        s.flux = solution[s.stamp, column].clamp(min=0)
        if moving:
            for i in (0, 1):
                move = solution[s.stamp, column + (i + 1) * k]
                s.place[:, i] += move.clamp(-0.5, 0.5)
            reads = _Reads(s, grid, basis)
            if step < steps:
                shapes = reads.shapes(knots)
        if moving and step == steps:
            light = reads.image(knots, s.flux)
        else:
            light = reads.add(shapes[0], s.flux)
        left = s.data - s.level[:, None, None] - light
        use = s.valid & (left**2 <= _CLIP**2 * _noise(s, light, max(scatter, _TRUST)))
        # a star that the model misses where its light is, is judged as a whole, not trimmed
        seen = light * s.valid
        lost = (seen * use).sum((1, 2)) <= 0.9 * seen.sum((1, 2))
        use = torch.where(lost[:, None, None], s.valid, use)
    return light, use


def _misfits(s: _Stamps, light: Tensor, use: Tensor, scatter: float) -> Tensor:
    """Mean square residual of every star in units of its expected error, ``(N,)``.

    Each pixel counts by how much it tells of the star."""
    noise = _noise(s, light, scatter)
    share = torch.where(use, light**2 / noise, 0.0)
    left = (s.data - s.level[:, None, None] - light) ** 2 / noise
    return (share * left).sum((1, 2)) / share.sum((1, 2)).clamp(min=1e-30)


def _alike(miss: Tensor) -> Tensor:
    """The stars whose misfit is no larger than that of the others."""
    middle = miss.median()
    spread = 1.4826 * (miss - middle).abs().median()
    return miss <= middle + 5 * torch.maximum(spread, 0.05 * middle)


def _surprise(s: _Stamps, light: Tensor) -> Tensor:
    """How badly every stamp is predicted, ``(N,)``, with no pixel left out.

    It is the logarithm of the mean of Student's surprise with four degrees of freedom: a
    cosmic ray costs little, a wrong shape costs on every pixel."""
    left = (s.data - s.level[:, None, None] - light) ** 2 / _noise(s, light, 0.0)
    each = torch.where(s.valid, 2.5 * torch.log1p(left / 4), 0.0).sum((1, 2))
    return (each / s.valid.sum((1, 2)).clamp(min=1)).log()


def _scatter(s: _Stamps, light: Tensor, use: Tensor) -> float:
    """How wrong a model has to be to explain its residuals, as a fraction of the light.

    Every star gives the square of it, from the pixels where its light is above the noise,
    each counted by what it can tell. The result is the middle of the stars, counted
    likewise, so that a few odd ones do no harm. Zero if the noise explains all."""
    noise = _noise(s, light, 0.0)
    power = torch.where(use & (light**2 > noise), _model_error(light) / noise, 0.0)
    pixels = (power > 0).sum((1, 2))
    tells = pixels >= 6
    if not bool(tells.any()):
        return 0.0
    left = (s.data - s.level[:, None, None] - light) ** 2 / noise
    # its flux and place take up a part of the residuals
    left = left * (pixels / (pixels - 3).clamp(min=1))[:, None, None]
    known = (power**2).sum((1, 2))[tells]
    square = (power * (left - 1)).sum((1, 2))[tells] / known
    order = torch.argsort(square)
    share = torch.cumsum(known.sqrt()[order], 0)
    middle = order[int(torch.searchsorted(share, share[-1] / 2))]
    return math.sqrt(max(float(square[middle]), 0.0))


# ------------------------------------------------------------------ the blur, given stars
class _Prior:
    """Smooth random tables about ``start``, as white numbers of unit variance."""

    def __init__(self, start: Tensor, grid: _Grid, fwhm: float) -> None:
        self.start = start  # (S, G, G) coefficients, of the first S tables
        self.envelope = grid.values(start[0]).abs()
        length = _SMOOTH * fwhm * grid.fine
        f = torch.fft.fftfreq(grid.size, dtype=torch.float64, device=grid.device)
        g = torch.exp(-2 * (math.pi * length * f) ** 2)
        smooth = g[:, None] * g
        self.smooth = smooth / (smooth**2).mean().sqrt()

    def __call__(self, white: Tensor, scales: Tensor) -> Tensor:
        """``(M, G, G)`` white numbers to changes of the coefficients."""
        field = torch.fft.ifft2(torch.fft.fft2(white) * self.smooth).real
        return scales[:, None, None] * self.envelope * field

    def back(self, maps: Tensor, scales: Tensor) -> Tensor:
        field = scales[:, None, None] * self.envelope * maps
        return torch.fft.ifft2(torch.fft.fft2(field) * self.smooth).real


def _solve_tables(
    s: _Stamps,
    light: Tensor,
    use: Tensor,
    prior: _Prior,
    scales: Tensor,
    grid: _Grid,
    basis: _Legendre,
    scatter: float,
    tables: Tensor,
    white: Tensor,
    tolerance: float,
    most: int,
) -> tuple[Tensor, Tensor]:
    """The most probable tables, as coefficients ``(M, G, G)``, by conjugate gradients.

    Starts from the white numbers ``white`` and returns the new ones too. The sources beside
    a star are taken off with the current ``tables``."""
    count = len(s.data)
    beside = _Reads(s, grid, basis, slice(count, None))
    reads, flux = _Reads(s, grid, basis, slice(count)), s.flux[:count]
    weight = torch.where(use, 1 / _noise(s, light, scatter), 0.0)
    base = torch.zeros(len(scales), *prior.start.shape[1:]).to(prior.start)
    base[: len(prior.start)] = prior.start
    left = s.data - s.level[:, None, None] - beside.image(tables, s.flux[count:])
    left = left - reads.image(base, flux)

    def normal(white: Tensor) -> Tensor:
        image = reads.image(prior(white, scales), flux)
        return white + prior.back(reads.back(weight * image, flux), scales)

    right = prior.back(reads.back(weight * left, flux), scales)
    residual = right - normal(white)
    step = residual.clone()
    power = (residual**2).sum()
    limit = tolerance**2 * (right**2).sum()
    for _ in range(most):
        if power <= limit:
            break
        ahead = normal(step)
        a = power / (step * ahead).sum()
        white = white + a * step
        residual = residual - a * ahead
        new = (residual**2).sum()
        step = residual + (new / power) * step
        power = new
    return base + prior(white, scales), white


def _settle(knots: Tensor, grid: _Grid, fwhm: float) -> Tensor:
    """The tables with unit light and their windowed centroid at zero, at every place."""
    axis = grid.axis()
    window = torch.exp(-4 * math.log(2) * (axis / fwhm) ** 2)
    pixel = grid.fine**2

    def moments(table: Tensor) -> Tensor:
        seen = table * window * window[:, None]
        return torch.stack([(seen * axis).sum(), (seen * axis[:, None]).sum()])

    f = torch.fft.fftfreq(grid.size, dtype=torch.float64, device=grid.device)
    wave = 2 * math.pi * f * grid.fine

    def slopes(table: Tensor) -> list[Tensor]:
        spectrum = torch.fft.fft2(table)
        return [torch.fft.ifft2(spectrum * 1j * w).real for w in (wave, wave[:, None])]

    tables = grid.values(knots)
    tables = tables * (pixel / tables[0].sum())
    for _ in range(4):
        bent = slopes(tables[0])
        matrix = torch.stack([moments(b) for b in bent], 1)
        for m in range(len(tables)):
            by = torch.linalg.solve(matrix, moments(tables[m]))
            tables[m] = tables[m] - by[0] * bent[0] - by[1] * bent[1]
            if m:
                tables[m] -= tables[m].sum() / pixel * tables[0]
        tables = tables * (pixel / tables[0].sum())
    return grid.knots(tables)


# ------------------------------------------------------------------ the start
def _moffat(grid: _Grid, fwhm: float, beta: float) -> Tensor:
    """A Moffat profile averaged over a pixel, on the cells of ``grid``, of unit light."""
    core = fwhm / (2 * math.sqrt(2 ** (1 / beta) - 1))
    # 16 points across a pixel, the midpoint rule
    o = (torch.arange(16, dtype=torch.float64, device=grid.device) + 0.5) / 16 - 0.5
    r = (grid.axis()[:, None] + o) ** 2
    out = torch.zeros(grid.size, grid.size, dtype=torch.float64, device=grid.device)
    for i in range(16):
        for j in range(8):  # the other half is the mirror image along the columns
            one = (1 + (r[:, i, None] + r[:, j]) / core**2) ** -beta
            out += one + one.flip(1)
    return out * (grid.fine**2 / out.sum())


def _start(
    s: _Stamps, radius: int, position_error: float
) -> tuple[Tensor, float, _Grid]:
    """The round profile that fits the brightest stars best, its width, and the cells."""
    device = s.data.device
    some = torch.zeros(len(s.data), dtype=torch.bool, device=device)
    some[:] = True
    if len(s.data) > 32:
        peak = torch.where(s.valid, s.data / s.variance.sqrt(), 0.0).flatten(1).amax(1)
        some[:] = False
        some[torch.argsort(peak, descending=True)[:32]] = True
    few = s.take(some)
    flat = _Legendre(0, (1, 1))

    def cells(fwhm: float) -> _Grid:
        return _Grid(radius, max(_FINEST, math.ceil(_ACROSS / fwhm)), device)

    def score(fwhm: float, beta: float, core: bool) -> float:
        """How badly a profile fits the middle star: where most of its light is, or on
        every pixel, which is what the wings need."""
        grid = cells(fwhm)
        knots = grid.knots(_moffat(grid, fwhm, beta))[None]
        trial = replace(few, place=few.listed.clone(), flux=torch.zeros_like(few.flux))
        light, _ = _fit_stars(trial, knots, grid, flat, 0.1, position_error, steps=2)
        if not core:
            return float(_surprise(trial, light).median())
        left = (trial.data - trial.level[:, None, None] - light) ** 2
        most = _CLIP**2 * _noise(trial, light, 0.3)  # a cosmic ray counts so much only
        left = torch.where(trial.valid, torch.minimum(left, most), 0.0).sum((1, 2))
        return float((left / (light**2).sum((1, 2)).clamp(min=1e-30)).median())

    widths = torch.logspace(math.log10(0.8), math.log10(max(radius, 2)), 9).tolist()
    powers = [1.5, 2.0, 3.0, 5.0, 10.0, 30.0]  # the last is a Gaussian for all purposes
    best = min((score(w, 3.0, True), w, 3.0) for w in widths)
    ratio = widths[1] / widths[0]
    for _ in range(5):
        ratio = math.sqrt(ratio)
        _, w, _ = best
        trials = [(w / ratio, b) for b in powers] + [(w * ratio, b) for b in powers]
        trials += [(w, b) for b in powers]
        best = min((score(*t, True), *t) for t in trials)
    fwhm = best[1]
    beta = min((score(fwhm, b, False), b) for b in powers)[1]
    grid = cells(fwhm)
    return grid.knots(_moffat(grid, fwhm, beta))[None], fwhm, grid


def _one_table(
    s: _Stamps,
    knots: Tensor,
    grid: _Grid,
    fwhm: float,
    shape: tuple[int, int],
    position_error: float,
) -> tuple[_Stamps, Tensor, Tensor, Tensor]:
    """The stars in turn with one free table for all of them, whatever their colour.

    Returns new stamps, the table, the light and the pixels in use."""
    s = replace(s.take(s.level == s.level), tint=None)
    flat, prior = _Legendre(0, shape), _Prior(knots, grid, fwhm)
    one, white = torch.ones(1).to(prior.start), torch.zeros_like(knots)
    light, use = _fit_stars(s, knots, grid, flat, _TRUST, position_error)
    knots, _ = _solve_tables(
        s, light, use, prior, one, grid, flat, _TRUST, knots, white, *_CHOOSING[1:]
    )
    knots = _settle(knots, grid, fwhm)
    light, use = _fit_stars(s, knots, grid, flat, _TRUST, position_error)
    return s, knots, light, use


def _widening(
    s: _Stamps,
    knots: Tensor,
    grid: _Grid,
    fwhm: float,
    shape: tuple[int, int],
    position_error: float,
) -> Tensor:
    r"""The table of colour of a blur whose width goes with a power of the wavelength.

    Such a blur :math:`\lambda^{-2p} \psi(r \lambda^{-p})` changes by :math:`-p (2 \psi +
    r \cdot \nabla \psi)` per share of wavelength. The power is about 1 for diffraction and
    -0.2 for air. Every star gives it, and the result is the middle of the stars, each
    counted by what it can tell, so that a few odd ones do no harm."""
    tint, flat = s.tint, _Legendre(0, shape)
    s, knots, light, use = _one_table(s, knots, grid, fwhm, shape, position_error)
    axis, table = grid.axis(), grid.values(knots)[0]
    f = torch.fft.fftfreq(grid.size, dtype=torch.float64, device=grid.device)
    # the divergence of the table times the place, which keeps the light
    wave, spectrum = 2j * math.pi * f * grid.fine, torch.fft.fft2(table * axis)
    along = torch.fft.fft2(table * axis[:, None]) * wave[:, None]
    wider = grid.knots(-torch.fft.ifft2(spectrum * wave + along).real[None])
    s.tint, noise = tint, _noise(s, light, _TRUST)
    misses = []
    for power in (-1.0, 0.0, 1.0):
        tables, trial = torch.cat([knots, power * wider]), s.take(s.level == s.level)
        light, _ = _fit_stars(trial, tables, grid, flat, _TRUST, position_error)
        left = (s.data - trial.level[:, None, None] - light) ** 2 / noise
        misses.append(torch.where(use, left, 0.0).sum((1, 2)))
        if power == 0:
            alike = _alike(_misfits(trial, light, use, _TRUST))
    # a parabola for every star
    slope, bend = misses[2] - misses[0], misses[2] + misses[0] - 2 * misses[1]
    tells = alike & (bend > 1e-9 * misses[1])
    if not bool(tells.any()):
        return torch.zeros_like(wider)
    powers = -slope[tells] / (2 * bend[tells])
    order = torch.argsort(powers)
    share = torch.cumsum(bend[tells].sqrt()[order], 0)
    return wider * powers[order[int(torch.searchsorted(share, share[-1] / 2))]]


def _diffracted(
    s: _Stamps,
    optics: Optics,
    knots: Tensor,
    grid: _Grid,
    fwhm: float,
    order: int,
    shape: tuple[int, int],
    position_error: float,
    mean: float | None,
) -> PSFModes:
    """The blur of the optics that fit the stars, as a table for every polynomial.

    With the wavelength ``mean`` of the mean star, the table of colour follows the first.
    The round profile ``knots`` with a free correction takes off the sources beside them."""
    tint, flat = s.tint, _Legendre(0, shape)
    basis = _Legendre(order, shape)
    s, knots, light, use = _one_table(s, knots, grid, fwhm, shape, position_error)
    count = len(s.data)
    beside = _Reads(s, grid, flat, slice(count, None)).image(knots, s.flux[count:])
    law, numbers = _fit_optics(
        optics,
        s.data - beside,
        s.variance,
        s.valid,
        s.per_light,
        basis(*s.basis_at.unbind(1)),
        s.place[:count] - grid.radius,
        None if tint is None or mean is None else mean * (1 + tint),
        position_error,
        s.free_level,
    )
    # the blur is no polynomial of the place, even where the numbers are: take the closest
    at = torch.linspace(0, 1, order + 3, dtype=torch.float64, device=grid.device)
    where = torch.cartesian_prod(at * (shape[1] - 1), at * (shape[0] - 1))
    terms = basis(*where.unbind(1))
    cells = torch.arange(-grid.half, grid.half + 1, device=grid.device) / grid.fine
    middle = torch.zeros(len(terms), 2, dtype=torch.float64, device=grid.device)
    shares = law.shares(middle[:, 0] + (law.middle if mean is None else mean))
    images = law.images(terms @ numbers, middle, shares, cells.double())
    tables = (torch.linalg.pinv(terms) @ images.flatten(1)).unflatten(
        1, images.shape[1:]
    )
    if mean is not None:
        per_share = mean * (law.shares(middle[:1, 0] + 1) - law.shares(middle[:1, 0]))
        colour = law.images(numbers[:1], middle[:1], per_share, cells.double())
        tables = torch.cat([tables[:1], colour, tables[1:]])
    return PSFModes(tables, grid.fine, pixel_integrated=True)


def _order(count: int) -> int:
    """The order of the polynomials of which there are ``count``."""
    order = (math.isqrt(8 * count + 1) - 3) // 2
    if (order + 1) * (order + 2) != 2 * count:
        raise ValueError("start must have a mode for every polynomial up to an order")
    return order


def _given(
    start: PSFModes, radius: int, device: torch.device, fwhm: float | None = None
) -> tuple[Tensor, float, _Grid]:
    """The caller's table on the cells of the fit, and its width."""
    if not start.pixel_integrated:
        raise ValueError("start must be an effective PSF, with the pixel included")
    tables = _to(start.modes.detach(), device, torch.float64)
    tables = tables / tables[0].sum()
    table = tables[0]
    if fwhm is None:  # that of the round Gaussian with the same noise-equivalent area
        area = float(1 / (table**2).sum()) / start.oversample**2
        fwhm = math.sqrt(area / (4 * math.pi) * 8 * math.log(2))
    fine = max(_FINEST, math.ceil(_ACROSS / fwhm))
    grid = _Grid(radius, fine, device)
    old = _Grid(math.ceil(len(table) / 2 / start.oversample), start.oversample, device)
    room = (old.size - len(table)) // 2
    knots = old.knots(torch.nn.functional.pad(tables, [room] * 4))
    read = old.reads(-grid.axis(), 1).matrix()[:, 0]
    new = read @ knots @ read.T
    new[0] = new[0].clamp(min=0)
    new = new * (fine**2 / new[0].sum())
    return grid.knots(new), fwhm, grid


# ------------------------------------------------------------------ all of it
@dataclass
class _State:
    """Stars whose blur is fitted several times, each time from where the last one ended."""

    stamps: _Stamps
    scatter: float = 0.0
    white: Tensor | None = None
    scales: Tensor | None = None
    used: Tensor | None = None
    steps: int = 3


# scales, order, score of every star, and the stamps with the predicted light and pixels in use
_Trial = tuple[tuple[float, float], int, Tensor, tuple[_Stamps, Tensor, Tensor]]


def measure_psf(
    fields: StarField | Sequence[StarField],
    radius: int,
    *,
    order: int | None = None,
    max_order: int = 2,
    start: PSFModes | Optics | None = None,
    min_snr: float = 30.0,
    max_stars: int = 400,
    position_error: float = 0.5,
    folds: int = 4,
    background: bool = True,
) -> MeasuredPSF:
    """Measure the blur of a detector from the stars on one or more of its exposures.

    Give one exposure where the blur changes from one to the next, as it does from the
    ground. Give several, with small moves between them, where it does not: their stars
    then sample the blur at more places within a pixel.

    Args:
        fields: the exposures of one detector.
        radius: how far the tables reach, in pixels. Light beyond it is not counted. Take
            it wide enough to hold the wings that matter to you.
        order: of the polynomials with which the shape changes over the detector. ``None``
            takes the one, up to ``max_order``, that predicts left-out stars best.
        max_order: the highest order that is tried.
        start: what the tables keep to where the stars say nothing. ``None`` fits a round
            Moffat profile to the stars. For a telescope in space,
            :class:`~torchsky.experimental.optics.Optics` fits the blur that its mirror
            makes, which helps most with few stars and for the light in faint wings. Or an
            effective PSF, such as an observatory's table. Its modes after the first are
            how it changes along the polynomials of the place, up to a whole order.
        min_snr: signal-to-noise ratio of the faintest star that may shape the blur.
        max_stars: the brightest stars that are used.
        position_error: standard deviation of the listed positions, pixels.
        background: fit a level under every star. ``False`` takes the data as they are, for
            exposures whose background was subtracted well: the stars then also tell how
            much light their faint wings hold, which a free level would take up.
        folds: number of parts into which the stars are divided to be left out in turn.

    Returns:
        The blur, ready for the exposures of a record, with its error and its stars.

    Raises:
        ValueError: if fewer than ``folds`` stars are bright enough, or resemble each other.
    """
    fields = [fields] if isinstance(fields, StarField) else list(fields)
    if not fields:
        raise ValueError("at least one exposure is needed")
    shape = (int(fields[0].data.shape[0]), int(fields[0].data.shape[1]))
    if any(tuple(f.data.shape) != shape for f in fields):
        raise ValueError("the exposures must be of one detector, with one shape")
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 3:
        raise ValueError("radius must be an integer of at least 3 pixels")
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if (order if order is not None else max_order) < 0:
        raise ValueError("order must not be negative")
    if not position_error > 0:
        raise ValueError("position_error must be positive")

    s = _cut(fields, radius, min_snr, max_stars)
    s.free_level = background
    if len(s.data) < folds:
        raise ValueError(f"only {len(s.data)} stars are bright enough")
    if isinstance(start, PSFModes):
        knots, fwhm, grid = _given(start, radius, s.data.device)
    else:
        knots, fwhm, grid = _start(s, radius, position_error)
    # from here on the stamps know their colour, and the second table is that of colour
    middle = _tint(s, fields)
    if middle is not None and not isinstance(start, Optics):
        colour = _widening(s, knots[:1], grid, fwhm, shape, position_error)
        knots = torch.cat([knots[:1], colour, knots[1:]])
    if isinstance(start, Optics):
        most = max_order if order is None else order
        table = _diffracted(
            s, start, knots, grid, fwhm, most, shape, position_error, middle
        )
        knots, fwhm, grid = _given(table, radius, s.data.device, fwhm)
    prior = _Prior(knots, grid, fwhm)
    extra = [] if middle is None else [_COLOUR_SCALE]
    given = _order(len(knots) - len(extra))  # of the polynomials that the start follows

    def fit(
        state: _State,
        scales: Sequence[float],
        degree: int,
        rounds: int,
        tolerance: float,
        most: int,
    ) -> tuple[Tensor, Tensor]:
        """Tables and the stars in use, all from the stamps of ``state``, which remembers
        where it ended."""
        on, basis = state.stamps, _Legendre(max(degree, given), shape)
        width = torch.tensor(
            [scales[0], *extra]
            + [scales[1] if i + j <= degree else 0.0 for i, j in basis.terms[1:]],
            dtype=torch.float64,
            device=grid.device,
        )
        white = torch.zeros(len(width), grid.size, grid.size).to(prior.start)
        if state.white is not None and state.scales is not None:
            m = min(len(white), len(state.white))
            ratio = torch.where(width[:m] > 0, state.scales[:m] / width[:m], 0.0)
            white[:m] = state.white[:m] * ratio[:, None, None]
        tables = prior(white, width)
        tables[: len(prior.start)] += prior.start
        light, use = _fit_stars(
            on, tables, grid, basis, state.scatter, position_error, state.steps
        )
        state.steps = 1  # from here on the places are close
        if state.used is None:  # the half that resemble each other most come first
            miss = _misfits(on, light, use, _scatter(on, light, use))
            state.used = miss <= miss.median()
            state.scatter = _scatter(
                on.take(state.used), light[state.used], use[state.used]
            )
        used = state.used
        for _ in range(rounds):
            tables, white = _solve_tables(
                on.take(used),
                light[used],
                use[used],
                prior,
                width,
                grid,
                basis,
                state.scatter,
                tables,
                white,
                tolerance,
                most,
            )
            tables = _settle(tables, grid, fwhm)
            light, use = _fit_stars(
                on, tables, grid, basis, state.scatter, position_error, steps=1
            )
            state.scatter = _scatter(on.take(used), light[used], use[used])
            miss = _misfits(on, light, use, state.scatter)
            used = _alike(miss)
            if int(used.sum()) < 2:
                raise ValueError("the stars do not resemble each other")
        state.white, state.scales, state.used = white, width, used
        return tables, used

    # stars in turn, by brightness, so that every part has bright and faint ones
    fold = torch.empty(len(s.data), dtype=torch.long, device=grid.device)
    signal = torch.where(s.valid, s.data / s.variance.sqrt(), 0.0).flatten(1).amax(1)
    fold[torch.argsort(signal, descending=True)] = (
        torch.arange(len(s.data), device=grid.device) % folds
    )

    states = [_State(s.take(fold != k)) for k in range(folds)]
    helds = [_State(s.take(fold == k)) for k in range(folds)]

    def judge(
        scales: Sequence[float], degree: int
    ) -> tuple[Tensor, tuple[_Stamps, Tensor, Tensor]]:
        """How badly the blur of the others predicts every star, and what it predicts."""
        basis = _Legendre(max(degree, given), shape)
        trial = s.take(torch.ones_like(fold) > 0)
        light, use = torch.zeros_like(s.data), s.valid.clone()
        for k, state in enumerate(states):
            tables, _ = fit(state, scales, degree, *_CHOOSING)
            held = helds[k]
            light[fold == k], use[fold == k] = _fit_stars(
                held.stamps, tables, grid, basis, 0.0, position_error, held.steps
            )
            held.steps = 2
            trial.level[fold == k] = held.stamps.level
        return _surprise(trial, light), (trial, light, use)

    degrees = [order] if order is not None else range(max_order + 1)

    def climb(scales: Sequence[tuple[float, float]], degree: int) -> _Trial:
        """The best of ``scales``, from the second on as long as it gets better."""

        def go(i: int) -> _Trial:
            return scales[i], degree, *judge(scales[i], degree)

        at, best = 1, go(1)
        for step in (1, -1):
            while 0 <= at + step < len(scales):
                new = go(at + step)
                if float(new[2].mean()) >= float(best[2].mean()):
                    break
                at, best = at + step, new
            if at != 1:
                break
        return best

    trials = [climb([(m, 0.0) for m in _MEAN_SCALES], 0)]
    mean = trials[0][0][0]
    if 0 not in degrees:
        trials = []
    for degree in degrees:
        if degree:
            trials.append(climb([(mean, c) for c in _CHANGE_SCALES], degree))
    best = min(trials, key=lambda t: float(t[2].mean()))
    for trial in trials:  # the lowest order that is not clearly worse
        worse = trial[2] - best[2]
        if float(worse.mean()) <= 2 * float(worse.std()) / math.sqrt(len(worse)):
            best = trial
            break
    scales, degree, _, (unseen, light, use) = best
    state = _State(s)
    tables, used = fit(state, scales, degree, *_FINAL)
    scatter = state.scatter
    error = _scatter(unseen.take(used), light[used], use[used])
    basis = _Legendre(max(degree, given), shape)
    light, use = _fit_stars(s, tables, grid, basis, scatter, position_error)
    like = fields[0].data
    edge = (grid.size - (2 * grid.half + 1)) // 2
    cells = grid.values(tables)[:, edge:-edge, edge:-edge]
    modes = PSFModes(
        _to(cells / grid.fine**2, like.device, like.dtype),
        grid.fine,
        pixel_integrated=True,
    )
    count = len(s.data)
    place = s.place[:count] + s.corner
    values = (
        s.field,
        s.source,
        place[:, 0],
        place[:, 1],
        s.flux[:count],
        s.level,
        _misfits(s, light, use, scatter),
        used,
    )
    # A wrong shape makes the flux of a star wrong by up to the root of the sum of its squares,
    # over that of the blur. A wrong width comes to that.
    table = cells[0]
    colour = None
    if middle is not None:
        colour = modes.modes[1]
        modes = replace(modes, modes=torch.cat([modes.modes[:1], modes.modes[2:]]))
    share = error * math.sqrt(float(table.amax() * table.sum() / table.square().sum()))
    return MeasuredPSF(
        Response(modes, basis if len(modes.modes) > 1 else None, error=share),
        degree,
        fwhm,
        scatter,
        error,
        Stars(
            *(_to(v, like.device) if like.device.type != "mps" else v for v in values)
        ),
        middle,
        colour,
    )
