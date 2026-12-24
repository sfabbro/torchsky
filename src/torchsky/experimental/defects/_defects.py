"""One image of a detector in, what is wrong with its pixels out."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import compress

import torch
from torch import Tensor

from ...quality import DEFAULT_ZERO_WEIGHT_BITS, QualityBit
from ._background import Amplifiers, Background, measure_background
from ._detector import (
    FLAGGED,
    Column,
    bad_columns,
    bounded,
    dead_pixels,
    row_offsets,
    saturation,
    sharper_than_stars,
    star_width,
)
from ._fit import NARROW, Line
from ._network import STEPS, CompiledNetwork, DefectNetwork, packed
from ._trails import VOTE, find_lines, with_light

# The sky is measured on cells of this many pixels, so an image needs one at least.
_SMALLEST = 128
# Light of a trail below this share of the noise of a pixel is not flagged. It stays in
# the model.
_VISIBLE = 0.3
# Error of the offset of a faint column, as a share of it.
_COLUMN_ERROR = 0.3
# How often the sky is measured again without the light of a wide trail. The sky takes up to
# a fifth of that light, then a fifth of the rest.
_AGAIN = 2


@dataclass(frozen=True)
class Detector:
    """What has to be known of a detector. The rest is measured on each image.

    Args:
        gain: electrons per unit of the data.
        saturation: value from which a well counts as full, in the unit of the data. Without
            it no pixel is flagged as saturated.
        amplifiers: first column and last column plus one of every amplifier, from left to
            right without a gap. ``None`` if one amplifier reads them all.

    Raises:
        ValueError: if the gain is not a positive number, or if the amplifiers leave a gap.
    """

    gain: float
    saturation: float = math.inf
    amplifiers: Amplifiers | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.gain) and self.gain > 0):
            raise ValueError("gain must be finite and positive")
        if math.isnan(self.saturation):
            raise ValueError("saturation must be a number")
        at = 0
        for first, last in self.amplifiers or ():
            if first != at or last <= first:
                raise ValueError(
                    "amplifiers must follow each other from column zero on"
                )
            at = last

    def spans(self, columns: int) -> Amplifiers:
        """The columns of each amplifier of an image with so many columns."""
        if self.amplifiers is None:
            return ((0, columns),)
        if self.amplifiers[-1][1] != columns:
            raise ValueError(
                f"the amplifiers read {self.amplifiers[-1][1]} columns, "
                f"but the image has {columns}"
            )
        return self.amplifiers


@dataclass(frozen=True, eq=False)
class Defects:
    """What is wrong with the pixels of an image, and what trails add to them.

    The image itself is never changed. A fit can leave the flagged pixels out
    (:meth:`ivar`), count them by how likely they are to be good (``soft=True``), or keep
    those under a trail and fit its light along with the sky (:meth:`mean` and
    :meth:`variance`).

    Args:
        bits: ``(H, W)`` unsigned bytes, the sum of :class:`~torchsky.quality.QualityBit`
            values: ``BAD_PIXEL``, ``SATURATED``, ``COSMIC_RAY`` and ``STREAK``.
        packed_log_odds: ``(H, W)`` signed bytes: log odds that the pixel is a cosmic ray or
            a bad one, in steps of 1/16 and up to eight either way.
        background: level and noise of the sky, against which the defects were found. They
            are made to find defects, not to subtract a sky: light that is as smooth as
            their cells is in them.
        gain: electrons per unit of the data.
        fwhm: width of the stars in pixels, ``None`` if there are too few to tell.
        lines: every straight line of light that was found, also those that are no trails.
        columns: detector columns that stand off their neighbours.
        rows: ``(A, H)`` offsets of the rows of each amplifier, in units of the noise of the
            sky, ``None`` if there are none to speak of. They are not flagged.
    """

    bits: Tensor
    packed_log_odds: Tensor
    background: Background
    gain: float
    fwhm: float | None
    lines: tuple[Line, ...]
    columns: tuple[Column, ...]
    rows: Tensor | None

    @property
    def trails(self) -> tuple[Line, ...]:
        """The lines that are trails of satellites, aircraft or meteors."""
        return tuple(line for line in self.lines if line.kind == "trail")

    def log_odds(self) -> Tensor:
        """Log odds that each pixel is a cosmic ray or a bad one, ``(H, W)``."""
        return self.packed_log_odds.to(torch.float32) / STEPS

    def mean(self, *, rows: bool = False) -> Tensor:
        """What trails and faint columns are expected to add to each pixel.

        Args:
            rows: whether to add the offsets of the rows too.

        Returns:
            ``(H, W)`` in the unit of the data. Add it to the model of a fit, or subtract it
            from the data.
        """
        noise = self.background.noise()
        total = _light(self.trails, noise)
        for column in self._faint_columns():
            run = slice(column.first, column.last)
            total[run, column.x] += column.level * noise[run, column.x]
        if rows and self.rows is not None:
            for (first, last), offset in zip(
                self.background.amplifiers, self.rows, strict=True
            ):
                total[:, first:last] += offset[:, None] * noise[:, first:last]
        return total

    def variance(self, image: Tensor | None = None) -> Tensor:
        """Noise of the sky, and how uncertain :meth:`mean` is.

        Args:
            image: ``(H, W)`` data. If given, the photon noise of all that stands above the
                sky is added, trails and stars alike. It is taken from the noisy values,
                which draws a fit to low fluxes: leave it out if the fit adds the photon
                noise of its own model.

        Returns:
            ``(H, W)`` in the unit of the data squared.
        """
        noise = self.background.noise()
        total = noise**2
        if image is not None:
            above = image.to(noise.dtype) - self.background.level()
            total = total + torch.nan_to_num(above).clamp_min(0) / self.gain
        for line in self.trails:
            if (light := line.light) is not None:
                here = light.variance * noise[light.rows, light.columns] ** 2
                total.index_put_((light.rows, light.columns), here, accumulate=True)
        for column in self._faint_columns():
            run = slice(column.first, column.last)
            error = _COLUMN_ERROR * column.level * noise[run, column.x]
            total[run, column.x] += error**2
        return total

    def ivar(
        self,
        image: Tensor | None = None,
        *,
        soft: bool = False,
        ignore: QualityBit = DEFAULT_ZERO_WEIGHT_BITS,
    ) -> Tensor:
        """Inverse variance, zero for pixels to leave out.

        Args:
            image: ``(H, W)`` data for the photon noise, see :meth:`variance`.
            soft: whether to weigh each pixel by the probability that it is neither a cosmic
                ray nor bad, rather than leave out those above the threshold.
            ignore: the bits that leave a pixel out. Without ``STREAK`` the pixels under a
                trail stay, for a fit that takes :meth:`mean` into account.

        Returns:
            ``(H, W)`` in the unit of the data to the power of minus two.
        """
        inverse = 1 / self.variance(image)
        if soft:
            ignore &= ~QualityBit.COSMIC_RAY
            inverse = inverse * torch.sigmoid(-self.log_odds())
        return inverse * ((self.bits & int(ignore)) == 0)

    def with_lines(self, lines: tuple[Line, ...]) -> Defects:
        """The same defects with other lines, and the bits of their trails.

        Args:
            lines: all lines, trails or not.

        Returns:
            New defects. These are not changed.
        """
        bits = self.bits & (255 - int(QualityBit.STREAK))
        changed = replace(self, lines=tuple(lines), bits=bits)
        noise = self.background.noise()
        for line in changed.trails:
            if (light := line.light) is not None:
                # The noise of the pixel, with the photons of the trail in it.
                photons = light.mean / (self.gain * noise[light.rows, light.columns])
                seen = light.mean > _VISIBLE * (1 + photons).sqrt()
                bits[light.rows[seen], light.columns[seen]] |= int(QualityBit.STREAK)
        return changed

    def _faint_columns(self) -> list[Column]:
        return [c for c in self.columns if abs(c.level) <= FLAGGED]


@lru_cache(maxsize=4)
def _package_network(device: torch.device) -> DefectNetwork:
    return DefectNetwork.load(device)


@torch.no_grad()
def find_defects(
    image: Tensor,
    detector: Detector,
    *,
    mask: Tensor | None = None,
    network: DefectNetwork | CompiledNetwork | None = None,
    fwhm: float | None = None,
    threshold: float = 0.5,
    trails: bool = True,
) -> Defects:
    """Find the defects of one image of a detector: no other exposure is needed.

    Full wells, columns and rows are found by rules, cosmic rays and single bad pixels by a
    small network, trails by sums along all lines. The sky must not be subtracted: its level
    is measured here, and a flat, bias-free image with its sky on is what the network
    learned from.

    Args:
        image: ``(H, W)`` calibrated data of one detector, with at least 128 rows and
            columns.
        detector: its gain, full well and amplifiers.
        mask: ``(H, W)`` Boolean, ``True`` for the values to use. The others are flagged as
            bad pixels, and so are those that are not finite.
        network: the network to use. If not given, the one that comes with the package.
        fwhm: width of the stars in pixels. If not given it is measured.
        threshold: probability from which a pixel is flagged as a cosmic ray or a bad one.
        trails: whether to look for trails.

    Returns:
        The defects, on the device of the image.

    Raises:
        ValueError: if the image or the mask has the wrong shape, or if an argument is out of
            range.
        TypeError: if the mask is not Boolean.
    """
    _check(image, mask, fwhm, threshold)
    data = image.to(torch.float32)
    amplifiers = detector.spans(data.shape[1])
    good = torch.isfinite(data)
    if mask is not None:
        good = good & mask
    background = measure_background(data, good, amplifiers)
    residual = _in_noise(data, good, background)
    # Rules. The pixels of a dark column or row tell on it, so dead ones go last.
    wells, bleeds = saturation(data, good, detector.saturation, residual)
    weight = (good & ~bleeds).to(residual.dtype)
    off, columns = bad_columns(bounded(residual, VOTE) * weight, weight)
    flagged_rows, rows = row_offsets(residual, weight, amplifiers)
    for (first, last), flagged in zip(amplifiers, flagged_rows, strict=True):
        off[flagged, first:last] = True
    good = good & ~dead_pixels(residual, good)
    residual = torch.where(good, residual, 0.0)
    bits = (~good | off).to(torch.uint8) * int(QualityBit.BAD_PIXEL)
    bits |= bleeds.to(torch.uint8) * int(QualityBit.SATURATED)
    # Cosmic rays and single pixels.
    if fwhm is None:
        fwhm = star_width(residual)
    if network is None:
        network = _package_network(data.device)
    electrons = detector.gain * background.typical_noise()
    odds = packed(network, residual, electrons, fwhm)
    hits = (odds > STEPS * math.log(threshold / (1 - threshold))) & good & ~bleeds
    if fwhm is not None:
        hits = sharper_than_stars(residual, hits, fwhm)
    # Too little light is no cosmic ray.
    bits |= (hits & (residual > 0)).to(torch.uint8) * int(QualityBit.COSMIC_RAY)
    bits |= (hits & (residual <= 0)).to(torch.uint8) * int(QualityBit.BAD_PIXEL)
    # Trails, on rows made level.
    lines: list[Line] = []
    if trails:
        weight = (good & ~(bleeds | off | hits)).to(residual.dtype)

        def levelled(residual: Tensor) -> Tensor:
            if rows is not None:
                for (first, last), offset in zip(amplifiers, rows, strict=True):
                    residual[:, first:last] -= offset[:, None]
            return residual

        residual = levelled(residual)
        lines = find_lines(residual, weight, amplifiers, stars=fwhm, wells=wells)
        wide = [line.kind == "trail" and line.fwhm > NARROW for line in lines]
        for _ in range(_AGAIN if any(wide) else 0):
            # A wide trail fills enough of the cells of the sky to raise it, which takes a
            # part of its light. So the sky is measured again without that light.
            others = data - _light(compress(lines, wide), background.noise())
            background = measure_background(others, good, amplifiers)
            residual = levelled(_in_noise(data, good, background))
            lines = [
                with_light(residual, weight, line) if again else line
                for line, again in zip(lines, wide, strict=True)
            ]
        for line in lines:
            if line.kind == "ray" and (light := line.light) is not None:
                seen = light.mean > _VISIBLE
                ray = int(QualityBit.COSMIC_RAY)
                bits[light.rows[seen], light.columns[seen]] |= ray
    found = Defects(bits, odds, background, detector.gain, fwhm, (), columns, rows)
    return found.with_lines(tuple(lines))


def _light(lines: Iterable[Line], noise: Tensor) -> Tensor:
    """What lines add to each pixel, in the unit of the noise."""
    total = torch.zeros_like(noise)
    for line in lines:
        if (light := line.light) is not None:
            here = light.mean * noise[light.rows, light.columns]
            total.index_put_((light.rows, light.columns), here, accumulate=True)
    return total


def _in_noise(data: Tensor, good: Tensor, background: Background) -> Tensor:
    """Data minus sky in units of its noise, zero where there is no value."""
    residual = (data - background.level()) / background.noise()
    return torch.where(good, residual, 0.0)


def _check(
    image: Tensor, mask: Tensor | None, fwhm: float | None, threshold: float
) -> None:
    if image.ndim != 2 or min(image.shape) < _SMALLEST:
        raise ValueError(f"image must be (H, W) with at least {_SMALLEST} of each")
    if mask is not None:
        if mask.shape != image.shape:
            raise ValueError("mask must have the shape of image")
        if mask.dtype != torch.bool:
            raise TypeError("mask must be Boolean, True for the values to use")
    if fwhm is not None and not (math.isfinite(fwhm) and fwhm > 0):
        raise ValueError("fwhm must be finite and positive")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be a probability between zero and one")
