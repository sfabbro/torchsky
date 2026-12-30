"""Sky, instrument and noise as three parts that can each be known or learned.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Model.** An instrument turns a sky into the values that it is expected to record, and
the noise is the law of the values about them:

.. math::

    \\ell_e(p) = \\int\\!\\mathrm d\\lambda\\; T_e(p, \\lambda) \\int\\!\\mathrm d^2u\\;
        K_e(u;\\, p, \\lambda)\\, (s + f)\\big(G_e(p - u, \\lambda), \\lambda, t_e\\big)
        + (F_e\\,s)(p) + b_e(p),
    \\qquad \\mu_e = D_e(\\ell_e), \\qquad d_e \\sim P(\\,\\cdot \\mid \\mu_e).

The sky ``s`` depends on place, wavelength and time, and so does the foreground ``f``, such as
airglow, which passes the same filter. The rest is the instrument. ``G`` is where a pixel
looks, which refraction by the air changes with colour. The throughput ``T`` and the blur
``K`` depend on the place on the detector and on wavelength together: a filter whose edges
move over the field, vignetting, an error of the flat field and fringes are all in ``T``. Far
light ``F``, such as a ghost, may come from anywhere on the sky. The instrument's own light is
``b``. The detector ``D`` may be any map of the whole image, so a value may depend on its
neighbours and need not grow in proportion to the light. The noise ``P`` need not be
Gaussian, nor of a size that is known.

**Three contracts.** Each is a call, so a function or any ``torch.nn.Module`` will do:

* :class:`SkyModel`: the brightness at places, wavelengths and a time;
* :class:`InstrumentModel`: the values that an exposure is expected to hold, given a sky.
  A kind of sky and an instrument that know each other may take any short cut.
  :func:`torchsky.experimental.record.predict` is one, for a sky on a grid and a linear
  instrument;
* :class:`NoiseModel`: minus the log of the probability of each value.

None of them says how a sky is found. :func:`misfit` joins the three into one number with
gradients to every part. What to do with it is up to the caller: any optimiser, with or
without a prior.

**From known to learned.** The parts here start at what is known about an instrument, and
their parameters are frozen. ``part.requires_grad_(True)`` releases one::

    camera = Camera(wavelength_um, transmission, blur=TableBlur(psf, shape=(2048, 2048)))
    camera.blur.requires_grad_(True)      # the blur may now change over place and colour
    loss = misfit(sky, camera, Gaussian(), exposures)
    loss.backward()

Release a part when the exposures can tell it from the others: an error of the blur looks
like structure on the sky until the same sky was seen at other places, at other angles or by
other instruments. Judge every release on exposures that were kept out.

**Limits.** :class:`Camera` reads the sky on a fine grid about every exposure, which costs
``(H + 2 margin) (W + 2 margin) oversample**2`` reads for each wavelength. This suits cutouts
of some hundred pixels. A point source has no brightness at a point: add its light to
:meth:`Camera.light` with :mod:`torchsky.experimental.render`, before
:meth:`Camera.respond`. No part here remembers earlier exposures, as persistence would need,
follows a motion within an exposure, or models polarization.

**Promotion needs**: a fit to real exposures in which releasing a part lowers the misfit of
exposures that were kept out, for at least the blur, the detector and the noise, recorded in
``torchsky-harness``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Protocol, TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..device import _as_tensor, _to, _work_device
from ..map.operators.brighter_fatter import (
    BrighterFatterCalibration,
    ccd_brighter_fatter,
)
from ..map.operators.learned_kernel import GatedResidualOperator, _legendre_basis
from ..map.operators.nested_kernel import _fft_convolve_same
from ..map.operators.noise import gaussian_nll
from .record import Exposure, _as_wcs, _with_pixel
from .render import PSFModes

__all__ = [
    "Blur",
    "BrighterFatter",
    "Camera",
    "Gaussian",
    "InstrumentModel",
    "NoiseModel",
    "Residual",
    "SkyModel",
    "Static",
    "TableBlur",
    "Throughput",
    "misfit",
]

_Sky = TypeVar("_Sky", contravariant=True)


def _like(tensor: Tensor, other: Tensor) -> Tensor:
    return _to(tensor, other.device, other.dtype)


# ------------------------------------------------------------------ contracts
class SkyModel(Protocol):
    """The brightness of the sky, as a function of place, wavelength and time."""

    def __call__(
        self,
        ra_deg: Tensor,
        dec_deg: Tensor,
        wavelength_um: Tensor,
        time_mjd: float | None,
    ) -> Tensor:
        """The surface brightness, in the shape of ``ra_deg``. The wavelength is a scalar."""
        ...


class InstrumentModel(Protocol[_Sky]):
    """What an exposure is expected to hold. ``_Sky`` is the kind of sky it can look at."""

    def __call__(self, sky: _Sky, exposure: Exposure, /) -> Tensor:
        """The expected values ``(H, W)``, without noise. The data are not to be read."""
        ...


class NoiseModel(Protocol):
    """How probable values are, given those that are expected."""

    def __call__(self, data: Tensor, expected: Tensor, exposure: Exposure, /) -> Tensor:
        """Minus the log of the probability of each value, ``(H, W)``, with its norm, so that
        a noise that is learned cannot win by growing. What it says of a value that
        ``exposure.keep`` leaves out does not count, but it has to be finite.

        A noise that pixels share gives one number for the whole exposure instead. So does one
        that reads more than ``keep`` allows, such as a saturated value as a lower limit."""
        ...


class Blur(Protocol):
    """The contract of every blur in :mod:`torchsky.map.operators` that is a module, such as
    ``NestedKernelPSF`` and ``ConditionedKernelPSF``."""

    def __call__(
        self,
        image: Tensor,
        *,
        spatial_x: Tensor,
        spatial_y: Tensor,
        wavelength: Tensor | float,
        time_mjd: Tensor | float | None = None,
    ) -> Tensor:
        """``image`` through the blur, at one wavelength in micron. The places are those on
        the detector, in cells of ``image``."""
        ...


# ------------------------------------------------------------------ sky
class Static(nn.Module):
    """A sky that does not change, from a function of place and wavelength, such as every
    model of :mod:`torchsky.field`. The domain of such a model is to be in micron."""

    def __init__(self, field: Callable[[Tensor, Tensor, Tensor], Tensor]) -> None:
        super().__init__()
        self.field = field

    def forward(
        self,
        ra_deg: Tensor,
        dec_deg: Tensor,
        wavelength_um: Tensor,
        time_mjd: float | None = None,
    ) -> Tensor:
        return self.field(ra_deg, dec_deg, wavelength_um)


# ------------------------------------------------------------------ instrument
class TableBlur(nn.Module):
    """A blur that starts from measured tables and may learn how it changes.

    .. math:: K(u; p, \\lambda) = \\sum_q c_q(p)\\, T_q(u) + \\sum_j \\phi_j(p, \\lambda)\\, C_j(u)

    The tables ``T_q`` and their coefficients are those of a measured blur. ``C_j`` is
    learned and starts at zero, with ``phi`` = 1, x, y, and the log of the wavelength over
    ``pivot_um``. The place runs from -1 to 1 over the detector. Every ``C_j`` sums to
    nothing, so no change of the blur can pass for a change of throughput. The tables here
    hold the pixel, which is added to those of an optical blur.

    Args:
        psf: the tables, for example ``measure_psf(...).response.psf``.
        shape: ``(H, W)`` of the detector, in pixels.
        weights: the coefficients ``(..., Q)`` at detector pixels ``(x, y)``, as in
            :class:`~torchsky.experimental.record.Response`; ``None`` for a single table.
        pivot_um: wavelength at which the learned change with colour is nothing.
    """

    tables: Tensor

    def __init__(
        self,
        psf: PSFModes,
        *,
        shape: tuple[int, int],
        weights: Callable[[Tensor, Tensor], Tensor] | None = None,
        pivot_um: float = 1.0,
    ) -> None:
        super().__init__()
        if weights is None and psf.n_modes > 1:
            raise ValueError("a psf of several modes needs weights")
        if not (math.isfinite(pivot_um) and pivot_um > 0):
            raise ValueError("pivot_um must be positive and finite")
        tables = psf.modes / psf.modes[0].sum()
        if not psf.pixel_integrated:
            tables = _with_pixel(tables, psf.oversample)
        size = tables.shape[-1]
        self.oversample, self.reach = psf.oversample, -(-size // (2 * psf.oversample))
        self.shape, self.weights, self.pivot_um = shape, weights, float(pivot_um)
        self.register_buffer("tables", tables)
        zeros = torch.zeros(4, size, size, dtype=psf.modes.dtype)
        self.change = nn.Parameter(zeros, requires_grad=False)

    def forward(
        self,
        image: Tensor,
        *,
        spatial_x: Tensor,
        spatial_y: Tensor,
        wavelength: Tensor | float,
        time_mjd: Tensor | float | None = None,
    ) -> Tensor:
        x, y = spatial_x / self.oversample, spatial_y / self.oversample
        tables = _like(self.tables, image)
        if self.weights is None:
            given = torch.ones_like(image)[None]
        else:
            given = _like(self.weights(x, y).movedim(-1, 0), image)
        height, width = self.shape
        colour = _as_tensor(wavelength, dtype=image.dtype, device=image.device)
        ways = (
            torch.ones_like(image),
            2 * x / max(width - 1, 1) - 1,
            2 * y / max(height - 1, 1) - 1,
            torch.log(colour / self.pivot_um).expand_as(image),
        )
        out = sum(
            c * _fft_convolve_same(image, t) for c, t in zip(given, tables, strict=True)
        )
        if self.change.requires_grad or bool(self.change.any()):
            change = self.change - self.change.mean((-2, -1), keepdim=True)
            for way, table in zip(ways, _like(change, image), strict=True):
                out = out + _like(way, image) * _fft_convolve_same(image, table)
        assert isinstance(out, Tensor)
        return out


class Throughput(nn.Module):
    """A smooth change of throughput over the detector and with colour, learned:

    .. math:: \\ln T(p, \\lambda) = \\sum_{k,j} a_{kj}\\,
        \\ln^k(\\lambda / \\lambda_0)\\, P_j(p)

    with the products ``P_j`` of Legendre polynomials in x and y up to ``degree``. The terms
    without colour are what is left of vignetting and of the flat field. Those with colour
    are a filter that changes over the field. All start at zero. A pattern that is not
    smooth, such as fringes or the gain of each pixel, needs a function of its own.

    Args:
        shape: ``(H, W)`` of the detector, in pixels.
        degree: of the polynomials over the detector.
        colours: highest power ``k`` of the log of the wavelength.
        pivot_um: the wavelength ``lambda_0``.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        *,
        degree: int = 2,
        colours: int = 1,
        pivot_um: float = 1.0,
    ) -> None:
        super().__init__()
        if degree < 0 or colours < 0:
            raise ValueError("degree and colours must not be negative")
        if not (math.isfinite(pivot_um) and pivot_um > 0):
            raise ValueError("pivot_um must be positive and finite")
        self.shape, self.degree, self.pivot_um = shape, degree, float(pivot_um)
        count = (degree + 1) * (degree + 2) // 2
        self.log_change = nn.Parameter(
            torch.zeros(colours + 1, count), requires_grad=False
        )

    def forward(
        self, x: Tensor, y: Tensor, wavelength_um: Tensor, exposure: Exposure
    ) -> Tensor:
        height, width = self.shape
        # beyond the edge a polynomial would run away: the value at the edge holds there
        along = (2 * x / max(width - 1, 1) - 1).clamp(-1, 1)
        up = (2 * y / max(height - 1, 1) - 1).clamp(-1, 1)
        px, py = (_legendre_basis(v, self.degree) for v in (along, up))
        colour = torch.log(_like(wavelength_um, x) / self.pivot_um)
        power = colour ** torch.arange(len(self.log_change), device=x.device)
        weight = iter(_like(power, x) @ _like(self.log_change, x))
        total = torch.zeros_like(x)
        for i in range(self.degree + 1):
            for j in range(self.degree + 1 - i):
                total = total + next(weight) * px[i] * py[j]
        return total.exp()


class BrighterFatter(nn.Module):
    """Charge that pushes later charge to its neighbours, as in a CCD: the law of
    :func:`~torchsky.map.operators.brighter_fatter.ccd_brighter_fatter`.

    Args:
        row, column: the couplings along the two axes, per electron. They have to be more
            than nothing, because their logs are what is learned.
        electrons_per_unit: electrons for one unit of the values.
        steps: into how many steps the exposure is cut. The charge steers what comes after.

    The light is to hold the background, whose charge counts too. Light below zero, as after
    a background was taken off, stays where it is and moves nothing.
    """

    def __init__(
        self, row: float, column: float, *, electrons_per_unit: float, steps: int = 8
    ) -> None:
        super().__init__()
        if not all(0 < c < math.inf for c in (row, column, electrons_per_unit)):
            raise ValueError("couplings and electrons_per_unit must be positive")
        if steps < 2:
            raise ValueError("with fewer than two steps no charge meets an earlier one")
        logs = torch.tensor([math.log(row), math.log(column)], dtype=torch.float64)
        self.log_coupling = nn.Parameter(logs.float(), requires_grad=False)
        self.electrons_per_unit, self.steps = float(electrons_per_unit), int(steps)

    def forward(self, light: Tensor, exposure: Exposure) -> Tensor:
        row, column = _like(self.log_coupling.exp(), light)
        there = light.clamp(min=0)
        rate = (there * self.electrons_per_unit / self.steps).expand(
            self.steps, *light.shape
        )
        known = BrighterFatterCalibration(row, column)
        charge = ccd_brighter_fatter(rate, 1.0, known).collected_electrons
        return charge / self.electrons_per_unit + (light - there)


class Residual(nn.Module):
    """What nobody has written down: a small network that adds to the image what depends on a
    value and its near neighbours. It starts at nothing.

    Args:
        scale: a typical bright value. The network sees the light in this unit.
        hidden: how many channels it has.
    """

    def __init__(self, scale: float, *, hidden: int = 16) -> None:
        super().__init__()
        if not 0 < scale < math.inf:
            raise ValueError("scale must be positive and finite")
        self.scale = float(scale)
        self.operator = GatedResidualOperator(hidden_channels=hidden)
        self.requires_grad_(False)

    def forward(self, light: Tensor, exposure: Exposure) -> Tensor:
        seen = (light / self.scale)[None, None]
        weight = self.operator.gate
        return _like(self.operator(_like(seen, weight))[0, 0], light) * self.scale


class Camera(nn.Module):
    """An instrument that makes images, for any :class:`SkyModel`.

    Args:
        wavelength_um: ``(Q,)`` wavelengths at which the sky is read, in micron.
        transmission: ``(Q,)`` the share of the light that each of them stands for: the
            transmission of the filter times the width of the step. Only the ratios count.
        blur: a :class:`Blur` on cells of ``1 / oversample`` pixel, or ``None``.
        geometry: gives how far, in pixels along x and y, the pixels at ``(x, y)`` look away
            from where the WCS of the exposure says, at a wavelength: refraction by the air,
            or tree rings.
        throughput: gives the throughput over ``transmission`` at detector pixels ``(x, y)``
            and a wavelength, such as :class:`Throughput` or the fringes of a chip. It is
            relative to what the calibration of the exposure has taken out already. With one
            instrument alone, its colour cannot be told from that of the sky.
        foreground: a sky of its own that adds to the other before the blur and the filter,
            such as airglow, whose lines make fringes in ``throughput``.
        stray: light that does not come through the blur, ``(H, W)``, such as ghosts. It is
            an :class:`InstrumentModel` itself, so it may read the sky far from the exposure,
            or hold a list of bright stars.
        background: gives what adds to the light of an exposure, ``(H, W)`` or a number.
        detector: a map from the light on the pixels to the expected values, both
            ``(H, W)``, or ``None`` if they are the same. An ``nn.ModuleList`` applies several
            in turn.
            Geometry, throughput and detector are given the exposure last, for what depends
            on its time or on a code that is learned for it.
        oversample: cells per pixel. A :class:`TableBlur` brings its own.
        pixel_integrated: whether the blur holds the pixel already, so that it is not
            counted twice. A :class:`TableBlur` does.
        margin: how many pixels beyond its edge an exposure still gets light from.
    """

    wavelength_um: Tensor
    share: Tensor

    def __init__(
        self,
        wavelength_um: Tensor,
        transmission: Tensor,
        *,
        blur: Blur | None = None,
        geometry: Callable[[Tensor, Tensor, Tensor, Exposure], tuple[Tensor, Tensor]]
        | None = None,
        throughput: Callable[[Tensor, Tensor, Tensor, Exposure], Tensor] | None = None,
        foreground: SkyModel | None = None,
        stray: InstrumentModel[SkyModel] | None = None,
        background: Callable[[Exposure], Tensor | float] | None = None,
        detector: nn.ModuleList | Callable[[Tensor, Exposure], Tensor] | None = None,
        oversample: int | None = None,
        pixel_integrated: bool | None = None,
        margin: int | None = None,
    ) -> None:
        super().__init__()
        if wavelength_um.ndim != 1 or wavelength_um.shape != transmission.shape:
            raise ValueError("wavelength_um and transmission must be of one shape (Q,)")
        if not bool((transmission >= 0).all() and transmission.sum() > 0):
            raise ValueError("transmission must not be negative, nor zero everywhere")
        if isinstance(blur, TableBlur):
            if (oversample, pixel_integrated) != (None, None):
                raise ValueError("a TableBlur sets oversample and pixel_integrated")
            oversample, pixel_integrated = blur.oversample, True
            margin = blur.reach if margin is None else margin
        elif blur is not None and margin is None:
            raise ValueError("margin must say how far this blur reaches, in pixels")
        self.oversample = 3 if oversample is None else int(oversample)
        if self.oversample < 1:
            raise ValueError("oversample must be one or more")
        self.pixel_integrated, self.margin = bool(pixel_integrated), int(margin or 0)
        self.geometry, self.blur, self.throughput = geometry, blur, throughput
        self.foreground, self.stray = foreground, stray
        self.background, self.detector = background, detector
        self.register_buffer("wavelength_um", wavelength_um)
        self.register_buffer("share", transmission / transmission.sum())

    def light(self, sky: SkyModel, exposure: Exposure) -> Tensor:
        """The light on the pixels ``(H, W)``, before the detector: linear in the sky."""
        like, s = exposure.data, self.oversample
        # cells lie on the middle of a pixel and at steps of 1 / s from it. The pixel is
        # their mean over a width of s cells: with an even s, half of each end counts.
        edge = 0 if self.pixel_integrated else s // 2
        reach = self.margin * s + edge
        device = _work_device(like)
        v, u = (
            torch.arange(-reach, (n - 1) * s + reach + 1, device=device) / float(s)
            for n in like.shape
        )
        y, x = torch.meshgrid(v.double(), u.double(), indexing="ij")
        wcs = _as_wcs(exposure.wcs)
        ra, dec = wcs.pixel_to_world(x, y)
        fine = {"spatial_x": _to(x * s, like.device, like.dtype)}
        fine["spatial_y"] = _to(y * s, like.device, like.dtype)
        total = like.new_zeros(x.shape)
        px, py = (_to(m, like.device, like.dtype) for m in (x, y))
        for wavelength, share in zip(self.wavelength_um, self.share, strict=True):
            if self.geometry is not None:
                dx, dy = self.geometry(x, y, wavelength, exposure)
                ra, dec = wcs.pixel_to_world(x + dx, y + dy)
            seen = sky(ra, dec, wavelength, exposure.time_mjd)
            if self.foreground is not None:
                seen = seen + self.foreground(ra, dec, wavelength, exposure.time_mjd)
            seen = _to(seen, like.device, like.dtype)
            if seen.shape != x.shape:
                raise ValueError(
                    "a sky must return the shape of the places it is given"
                )
            if self.blur is not None:
                seen = self.blur(
                    seen, wavelength=wavelength, time_mjd=exposure.time_mjd, **fine
                )
            if self.throughput is not None:
                seen = seen * self.throughput(px, py, wavelength, exposure)
            total = total + _like(share, like) * seen
        if self.margin:
            cut = slice(self.margin * s, -self.margin * s)
            total = total[cut, cut]
        if self.pixel_integrated:
            light = total[::s, ::s]
        else:
            box = total.new_ones(2 * edge + 1)
            if s % 2 == 0:
                box[0] = box[-1] = 0.5
            box = box / s
            square = (box[:, None] * box)[None, None]
            light = F.conv2d(total[None, None], square, stride=s)[0, 0]
        return light if self.stray is None else light + self.stray(sky, exposure)

    def respond(self, light: Tensor, exposure: Exposure) -> Tensor:
        """The values that this light is expected to give, with the background."""
        if self.background is not None:
            light = light + self.background(exposure)
        if self.detector is None:
            return light
        steps = self.detector
        for step in steps if isinstance(steps, nn.ModuleList) else (steps,):
            light = step(light, exposure)
        return light

    def forward(self, sky: SkyModel, exposure: Exposure) -> Tensor:
        return self.respond(self.light(sky, exposure), exposure)


# ------------------------------------------------------------------ noise
class Gaussian(nn.Module):
    """Gaussian noise whose size follows the light, and may be learned:

    .. math:: \\sigma^2 = e^{2a}\\, V + g\\, \\max(\\mu, 0) + (e^{b} \\mu)^2,

    with the ``variance`` ``V`` and the ``photon`` ``g`` of the exposure. ``log_scale``
    ``a`` starts at zero. ``log_floor`` ``b`` is the log of an error in proportion to the
    light, such as that of a blur that is not quite right; it starts at ``floor``.

    A floor hides what is wrong with the other parts, so read it after a fit."""

    def __init__(self, floor: float = 1e-3) -> None:
        super().__init__()
        if not 0 < floor < math.inf:
            raise ValueError("floor must be positive and finite")
        self.log_scale = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.log_floor = nn.Parameter(
            torch.tensor(math.log(floor)), requires_grad=False
        )

    def forward(self, data: Tensor, expected: Tensor, exposure: Exposure) -> Tensor:
        keep, one = exposure.keep, expected.new_ones(())
        photon = _like(torch.as_tensor(exposure.photon), expected)
        variance = torch.where(keep, _like(exposure.variance, expected), one)
        variance = (
            variance * _like((2 * self.log_scale).exp(), expected)
            + photon * expected.clamp(min=0)
            + _like((2 * self.log_floor).exp(), expected) * expected**2
        )
        data = torch.where(keep, _like(data, expected), one)
        return gaussian_nll(data, expected, variance, reduction="none")


# ------------------------------------------------------------------ all three
def misfit(
    sky: _Sky,
    instrument: InstrumentModel[_Sky] | Mapping[str, InstrumentModel[_Sky]],
    noise: NoiseModel | Mapping[str, NoiseModel],
    exposures: Iterable[Exposure],
) -> Tensor:
    """Minus the log of the probability of the data, a mean over the values in use.

    It has gradients to all that is learned in the three parts. Without gradients, and on
    exposures that no part has seen, it is the score that says whether a part should be
    released.

    Args:
        sky: any sky that the instruments can look at.
        instrument: one for all exposures, or one for each band by its name.
        noise: likewise.
        exposures: any number. All of them are held in memory for the gradient, so give a
            few at a time and add up the gradients.
    """
    total, count = None, 0
    for e in exposures:
        look = instrument[e.band] if isinstance(instrument, Mapping) else instrument
        law = noise[e.band] if isinstance(noise, Mapping) else noise
        # a value without an expectation, as outside the grid of a sky, does not count
        expected = look(sky, e)
        keep = e.keep & torch.isfinite(expected)
        each = law(e.data, torch.where(keep, expected, 0.0), e)
        part = each[keep].sum() if each.ndim else each
        total = part if total is None else total + part
        count += int(keep.sum())
    if total is None or count == 0:
        raise ValueError("no exposure has a value that can be compared")
    return total / count
