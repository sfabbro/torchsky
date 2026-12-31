"""One image of a detector in, what is wrong with its pixels out."""

from __future__ import annotations

import math
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import compress
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ...device import _to
from ...quality import DEFAULT_ZERO_WEIGHT_BITS, QualityBit
from ._axes import find_column_trails, find_cut_trails, find_row_trails
from ._background import (
    Amplifiers,
    Background,
    _amplifiers_from_header,
    check_image,
    usable_pixels,
)
from ._crosstalk import CrosstalkLight
from ._detector import (
    SAMPLED,
    Column,
    bad_columns,
    bleeding,
    bounded,
    dead_pixels,
    hidden_wells,
    row_offsets,
    sharper_than_stars,
    star_width,
)
from ._fill import predict
from ._fit import NARROW, Line
from ._flat import noise_of_pixels, response_of, with_response
from ._ghosts import GhostLight
from ._network import STEPS, CompiledNetwork, DefectNetwork, packed
from ._noise import at_own_rate, without_tails
from ._sky import measure_sky
from ._trails import (
    DIM,
    VOTE,
    Search,
    Shadows,
    fills_wells,
    find_full_trails,
    find_lines,
    measured_apart,
    same_line,
    take_out,
)

# Every amplifier has a sky of its own, for which a cell needs so many columns.
_NARROWEST = 32
# Light of a trail or of crosstalk below this share of the noise of a pixel is not flagged. It
# stays in the model. Where the error of crosstalk is larger than that, the pixel does not
# count in the search for columns, rows and trails.
_VISIBLE = 0.3
# Ghosts cover so many pixels that far less counts.
_FAINT = 0.01
# A pixel with more than so many times the noise that is typical round it does not count in the
# search for columns, rows and trails.
_NOISIER = 1.25
# Error of the offset of a faint column, as a share of it.
_COLUMN_ERROR = 0.3
# How often the sky is measured again without the light of a wide trail, which takes up to a
# fifth of that light, then a fifth of the rest. The same is done for trails that lie closer
# to each other than so many pixels, and each is measured without the light of the others.
_AGAIN, _BESIDE = 2, 100.0
# Images that are searched side by side on a GPU.
_TOGETHER = 8


@dataclass(frozen=True)
class Detector:
    """What has to be known of a detector. The rest is measured on each image.

    Args:
        gain: electrons per unit of the data.
        saturation: value from which a well counts as full, in the unit of the data. If the
            values of an amplifier pile up at a lower one, that counts, because the limit
            of a header is often too high. Without it only such wells are full.
        amplifiers: first column and last column plus one of every amplifier, from left to
            right without a gap. ``None`` if one amplifier reads them all.

    Raises:
        ValueError: if the gain is not a positive number, or if the amplifiers leave a gap or
            are narrower than 32 columns.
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
            if first != at or last - first < _NARROWEST:
                raise ValueError(
                    "amplifiers must follow each other from column zero on, each with "
                    f"at least {_NARROWEST} columns"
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

    @classmethod
    def from_header(
        cls,
        header: Mapping[str, Any],
        shape: tuple[int, int],
        *,
        gain: float | None = None,
        saturation: float | None = None,
        min_width: int = _NARROWEST,
    ) -> Detector:
        """Construct a :class:`Detector` from FITS header cards and image ``shape``.

        Infers amplifier column spans from ``DSEC*``/``TSEC*``/``AMPSEC*`` or ``NAMPS``
        cards, and reads ``gain`` (and optional ``saturation``) from the header when not
        supplied explicitly.

        Args:
            header: FITS header mapping.
            shape: ``(H, W)`` detector shape in pixels.
            gain: electrons per unit of the data. If omitted, read from ``GAIN``,
                ``EGAIN``, ``GAIN1``, or the mean of positive ``GAIN*`` cards; raises
                :class:`ValueError` if neither caller nor header provides one.
            saturation: optional full-well value; if omitted, read from ``SATURATE``,
                ``MAXLIN``, or ``FULLWELL``, defaulting to ``math.inf``.
            min_width: minimum column width for an inferred amplifier span.

        Raises:
            ValueError: if ``shape`` is invalid, or neither caller nor ``header`` gives a
                finite positive ``gain``.
        """
        upper = {str(k).strip().upper(): v for k, v in header.items()}

        def _pos_float(val: Any) -> float | None:
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            return f if (math.isfinite(f) and f > 0.0) else None

        eff_gain = float(gain) if gain is not None else None
        if eff_gain is None:
            for key in ("GAIN", "EGAIN", "GAIN1"):
                if key in upper:
                    g = _pos_float(upper[key])
                    if g is not None:
                        eff_gain = g
                        break
        if eff_gain is None:
            amp_gains = [
                g
                for k, v in sorted(upper.items())
                if k.startswith("GAIN") and (g := _pos_float(v)) is not None
            ]
            if amp_gains:
                eff_gain = sum(amp_gains) / len(amp_gains)
        if eff_gain is None:
            raise ValueError("gain must be given or present in header")

        eff_sat = float(saturation) if saturation is not None else None
        if eff_sat is None:
            for key in ("SATURATE", "MAXLIN", "FULLWELL"):
                if key in upper:
                    s = _pos_float(upper[key])
                    if s is not None:
                        eff_sat = s
                        break
        if eff_sat is None:
            eff_sat = math.inf

        spans = _amplifiers_from_header(shape, header, min_width=min_width)
        amps = spans if len(spans) >= 2 else None
        return cls(gain=eff_gain, saturation=eff_sat, amplifiers=amps)


@dataclass(frozen=True, eq=False)
class Defects:
    """What is wrong with the pixels of an image, and what trails and crosstalk add to them.

    The image itself is never changed. A fit can leave the flagged pixels out
    (:meth:`ivar`), count them by how likely they are to be good (``soft=True``), or keep
    those under a trail or a copy of a star and fit that light along with the sky
    (:meth:`mean` and :meth:`variance`).

    Args:
        bits: ``(H, W)`` unsigned bytes, the sum of :class:`~torchsky.quality.QualityBit`
            values: ``BAD_PIXEL``, ``SATURATED``, ``COSMIC_RAY``, ``STREAK``,
            ``CROSSTALK`` and ``GHOST``.
        packed_log_odds: ``(H, W)`` signed bytes: log odds that the pixel is a cosmic ray or
            a bad one, in steps of 1/16 and up to eight either way. They hold for the share of
            the pixels that is hit on this image, which was found from the image.
        background: level and noise of the sky, against which the defects were found. They
            are made to find defects, not to subtract a sky: light that is as smooth as
            their cells is in them.
        gain: electrons per unit of the data.
        fwhm: width of the stars in pixels, ``None`` if there are too few to tell.
        lines: every straight line of light that was found, also those that are no trails.
        columns: detector columns that stand off their neighbours.
        rows: ``(A, H)`` offsets of the rows of each amplifier, in units of the noise of the
            sky, ``None`` if there are none to speak of. They are not flagged.
        crosstalk: light of other amplifiers that was given to :func:`find_defects`.
        response: ``(H, W)`` how much of the light each pixel records, compared with the median
            of its amplifier, in half precision, and zero for one that the flat shows as bad.
            ``None`` without a flat.
        ghosts: light of bright stars that the camera reflects, as it was given to
            :func:`find_defects`.
    """

    bits: Tensor
    packed_log_odds: Tensor
    background: Background
    gain: float
    fwhm: float | None
    lines: tuple[Line, ...]
    columns: tuple[Column, ...]
    rows: Tensor | None
    crosstalk: CrosstalkLight | None = None
    response: Tensor | None = None
    ghosts: GhostLight | None = None

    @property
    def trails(self) -> tuple[Line, ...]:
        """The lines that are trails of satellites, aircraft or meteors."""
        return tuple(line for line in self.lines if line.kind == "trail")

    def log_odds(self) -> Tensor:
        """Log odds that each pixel is a cosmic ray or a bad one, ``(H, W)``."""
        return self.packed_log_odds.to(torch.float32) / STEPS

    def mean(self, *, rows: bool = False) -> Tensor:
        """What trails, crosstalk, ghosts and faint columns are expected to add to each pixel.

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
        if (light := self.crosstalk) is not None:
            total[light.rows, light.columns] += light.mean
        if self.ghosts is not None:
            total += self.ghosts.maps(total.device)[0]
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
        total, photon = noise**2, 1 / self.gain
        if self.response is not None:
            response = _to(self.response, noise.device, noise.dtype)
            total = noise_of_pixels(self.background, response, self.gain) ** 2
            photon = photon / response.clamp_min(1e-3)
        if image is not None:
            above = image.to(noise.dtype) - self.background.level()
            above = torch.where(torch.isfinite(above), above, 0.0)
            total = total + above.clamp_min(0) * photon
        for line in self.trails:
            if (light := line.light) is not None:
                here = light.variance * noise[light.rows, light.columns] ** 2
                total.index_put_((light.rows, light.columns), here, accumulate=True)
        for column in self._faint_columns():
            run = slice(column.first, column.last)
            error = _COLUMN_ERROR * column.level * noise[run, column.x]
            total[run, column.x] += error**2
        if (light := self.crosstalk) is not None:
            total[light.rows, light.columns] += light.variance
        if self.ghosts is not None:
            total += self.ghosts.maps(total.device)[1]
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
            ignore: the bits that leave a pixel out. Without ``STREAK`` and ``CROSSTALK`` the
                pixels under a trail or a copy of a star stay, for a fit that takes
                :meth:`mean` into account.

        Returns:
            ``(H, W)`` in the unit of the data to the power of minus two.
        """
        inverse = 1 / self.variance(image)
        if soft:
            ignore &= ~QualityBit.COSMIC_RAY
            inverse = inverse * torch.sigmoid(-self.log_odds())
        return inverse * ((self.bits & int(ignore)) == 0)

    def restored(self, image: Tensor) -> tuple[Tensor, Tensor]:
        """The image as it might be without its defects, for tools that take no mask.

        The light of trails, crosstalk and faint columns is subtracted. Cosmic rays and bad
        pixels give way to the best guess from the pixels around them, which the blur of the stars
        and the noise determine; the error of the guess is measured on good stars of the
        same image.

        A guess is not a measurement. In a fit the pixels around it would count twice, so
        leave it out there: :meth:`ivar` does. It is meant for detection filters, networks
        and the eye.

        Args:
            image: ``(H, W)`` data, the same that was given to :func:`find_defects`.

        Returns:
            ``(H, W)`` the image, and ``(H, W)`` its variance. The variance is infinite where
            nothing near enough is known: full wells, which keep their value, and the inside
            of holes wider than a star, which get the level of the sky.

        Raises:
            ValueError: if the width of the stars is not known.
        """
        if self.fwhm is None:
            raise ValueError(
                "too few stars to know their width: give it to find_defects"
            )
        noise, level = self.background.noise(), self.background.level()
        data = image.to(noise.dtype)
        bad = int(QualityBit.BAD_PIXEL | QualityBit.COSMIC_RAY)
        full = (self.bits & int(QualityBit.SATURATED)) > 0
        hidden = ((self.bits & bad) > 0) & ~full
        usable = ~(hidden | full)
        clean = torch.where(hidden, level, data - self.mean())
        variance = torch.where(hidden | full, torch.inf, self.variance(clean))
        reach = max(round(self.fwhm / 2), 1)
        near = usable.to(noise.dtype)[None, None]
        near = F.max_pool2d(near, 2 * reach + 1, 1, reach)[0, 0] > 0
        rows, columns = torch.nonzero(hidden & near, as_tuple=True)
        light, error = predict(
            (clean - level) / noise,
            usable,
            rows,
            columns,
            electrons=self.gain * self.background.typical_noise(),
            fwhm=self.fwhm,
        )
        here = noise[rows, columns]
        clean = clean.index_put((rows, columns), level[rows, columns] + light * here)
        variance = variance.index_put((rows, columns), error * here**2)
        return torch.where(full, data, clean), variance

    def with_lines(self, lines: tuple[Line, ...]) -> Defects:
        """The same defects with other lines, and the bits of their trails.

        Args:
            lines: all lines, trails or not. A trail without its light gets no bits.

        Returns:
            New defects. These are not changed.
        """
        bits = self.bits & (255 - int(QualityBit.STREAK))
        lines = tuple(line._on(bits.device) for line in lines)
        changed = replace(self, lines=lines, bits=bits)
        if not changed.trails:
            return changed
        noise = self.background.noise()
        for line in changed.trails:
            if (light := line.light) is not None:
                # The noise of the pixel, with the photons of the trail in it.
                photons = light.mean / (self.gain * noise[light.rows, light.columns])
                seen = light.mean > _VISIBLE * (1 + photons).sqrt()
                bits[light.rows[seen], light.columns[seen]] |= int(QualityBit.STREAK)
        return changed

    def _faint_columns(self) -> list[Column]:
        return [c for c in self.columns if not c.flagged]


@lru_cache(maxsize=4)
def _package_network(device: torch.device) -> DefectNetwork:
    return DefectNetwork.load(device)


@torch.no_grad()
def find_defects(
    image: Tensor,
    detector: Detector,
    *,
    mask: Tensor | None = None,
    flat: Tensor | None = None,
    crosstalk: CrosstalkLight | None = None,
    ghosts: GhostLight | None = None,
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
            bad pixels, and so are those that are not finite, blocks of 16 by 16 pixels or
            more that hold one value, and an amplifier that shows no sky.
        flat: ``(H, W)`` what the image was divided by, on any scale. It is not applied. It
            shows which pixels are bad and how much of the light each one records, and with
            that how noisy it is where the field is shaded and how full its well.
        crosstalk: light of other amplifiers, from :func:`crosstalk_light`. Without it the
            copy of a bright star passes for a star, or for bad pixels if it is dark.
        ghosts: light that the camera reflects around bright stars, from :func:`ghost_light`.
            Without it the wide discs count as sky, and their edges stay.
        network: the network to use. If not given, the one that comes with the package.
        fwhm: width of the stars in pixels. If not given it is measured.
        threshold: probability from which a pixel is flagged as a cosmic ray or a bad one.
        trails: whether to look for trails.

    Returns:
        The defects, on the device of the image.

    Raises:
        ValueError: if the image, the mask or the flat has the wrong shape, if the crosstalk
            is one of a larger image, or if an argument is out of range.
        TypeError: if the mask is not Boolean.
    """
    job = (image, detector, mask, flat, crosstalk, ghosts)
    steps = _steps(*job, network, fwhm, threshold, trails)
    return _finished([steps])[0]


@torch.no_grad()
def find_defects_many(
    images: Sequence[Tensor],
    detectors: Sequence[Detector],
    *,
    masks: Sequence[Tensor | None] | None = None,
    flats: Sequence[Tensor | None] | None = None,
    crosstalk: Sequence[CrosstalkLight | None] | None = None,
    ghosts: Sequence[GhostLight | None] | None = None,
    network: DefectNetwork | CompiledNetwork | None = None,
    fwhm: float | None = None,
    threshold: float = 0.5,
    trails: bool = True,
    together: int | None = None,
) -> list[Defects]:
    """Find the defects of several images, such as those of all detectors of an exposure.

    It finds what :func:`find_defects` finds on each of them. On a GPU it is faster: the
    search for trails consists of many small steps, which take longer to hand to a GPU than
    to do, and images that are searched side by side share them.

    Args:
        images: ``(H, W)`` each, see :func:`find_defects`. They may differ in shape.
        detectors: the detector of each.
        masks: the mask of each, ``None`` for one without.
        flats: the flat of each, ``None`` for one without.
        crosstalk: the light of other amplifiers on each, as :func:`crosstalk_light` gives it.
        ghosts: the ghosts on each, as :func:`ghost_light` gives them.
        network: the network to use for all of them.
        fwhm: width of the stars in pixels, if it is known and the same on all of them. If
            not given it is measured on each.
        threshold: probability from which a pixel is flagged as a cosmic ray or a bad one.
        trails: whether to look for trails.
        together: number of images that are searched side by side. If not given, one on a CPU,
            where more of them gain nothing, and eight on a GPU. Of 4612 x 2048 pixels, one
            needs 2 GB of its memory and each further one half a GB.

    Returns:
        The defects of each image, on its device.

    Raises:
        ValueError: if the lists differ in length, if ``together`` is not positive, or as for
            :func:`find_defects`.
        TypeError: if a mask is not Boolean.
    """
    count = len(images)
    masks = [None] * count if masks is None else masks
    flats = [None] * count if flats is None else flats
    crosstalk = [None] * count if crosstalk is None else crosstalk
    ghosts = [None] * count if ghosts is None else ghosts
    if any(len(x) != count for x in (detectors, masks, flats, crosstalk, ghosts)):
        raise ValueError(
            "images, detectors, masks, flats, crosstalk and ghosts must have the same length"
        )
    if together is None:
        together = _TOGETHER if any(i.device.type != "cpu" for i in images) else 1
    if together < 1:
        raise ValueError("together must be positive")
    steps = []
    for image, detector, mask, flat, light, ghost in zip(
        images, detectors, masks, flats, crosstalk, ghosts, strict=True
    ):
        _check(image, mask, flat, light, ghost, fwhm, threshold)
        detector.spans(image.shape[1])
        known = (mask, flat, light, ghost, network, fwhm, threshold, trails)
        steps.append(_steps(image, detector, *known))
    return _finished(steps, together)


def _finished(
    steps: Sequence[Generator[Search, list[Line], Defects]], together: int = 1
) -> list[Defects]:
    """Take the steps for some images, and search them for trails side by side. The steps for
    an image begin when there is room for it, so few images are in memory at a time."""
    numbers: dict[Search, int] = {}
    found: dict[int, Defects] = {}

    def searches() -> Iterator[Search]:
        for number, image in enumerate(steps):
            try:
                numbers[search := next(image)] = number
            except StopIteration as end:
                found[number] = end.value
            else:
                yield search

    for search in find_lines(searches(), together):
        number = numbers.pop(search)
        try:
            steps[number].send(search.lines)
        except StopIteration as end:
            found[number] = end.value
    return [found[number] for number in range(len(steps))]


def _steps(
    image: Tensor,
    detector: Detector,
    mask: Tensor | None,
    flat: Tensor | None,
    crosstalk: CrosstalkLight | None,
    ghosts: GhostLight | None,
    network: DefectNetwork | CompiledNetwork | None,
    fwhm: float | None,
    threshold: float,
    trails: bool,
) -> Generator[Search, list[Line], Defects]:
    """The steps of :func:`find_defects`. The search for trails is left to the caller, who
    may have several images for it, and sends the lines back."""
    _check(image, mask, flat, crosstalk, ghosts, fwhm, threshold)
    values = data = image.to(torch.float32)
    amplifiers = detector.spans(data.shape[1])
    gain, limit = detector.gain, detector.saturation
    response = None
    if flat is not None:
        response, around = response_of(flat, amplifiers, data.device)
        mask = response > 0 if mask is None else mask & (response > 0)
    good, full = usable_pixels(values, mask, amplifiers, gain, limit, response)
    if crosstalk is not None:
        place = (crosstalk.rows, crosstalk.columns)
        data = data.index_put(place, -crosstalk.mean, accumulate=True)
    if ghosts is not None:
        reflected = ghosts.maps(data.device)[0]
        data = data - reflected
    background, good = measure_sky(data, good, full, amplifiers)
    if response is not None:
        sky = good & ~full
        background = with_response(background, data, sky, response, gain)
    residual = _in_noise(data, good, background, crosstalk)
    seen = residual  # in units of the noise of each pixel, where that is larger
    noisier = None
    if response is not None:
        noisier = noise_of_pixels(background, response, gain, around)
        noisier /= background.noise()
        seen = residual / noisier.clamp_min(1)
    # Rules. The pixels of a dark column or row tell on it, so dead ones go last.
    wells = full & good
    bleeds = bleeding(wells, residual)
    cores = wells  # the full wells, seen or not, of the stars that have spikes
    if mask is not None:
        cores = wells | hidden_wells(~mask, residual)
    sure = torch.ones_like(good)
    if crosstalk is not None:
        sure[place] = crosstalk.variance.sqrt() < _VISIBLE * background.noise()[place]
    if noisier is not None:
        sure &= noisier < _NOISIER
    weight = (good & sure & ~bleeds).to(residual.dtype)
    dead = dead_pixels(seen, good)
    electrons = detector.gain * background.typical_noise()
    if fwhm is None:
        fwhm = star_width(torch.where(dead | bleeds, 0.0, residual), electrons)
    # A trail that fills the wells looks like many bleeds, one that follows the columns like
    # bad ones, and the offsets of the rows would take the light of one that follows them.
    # So such trails go first.
    lines: list[Line] = []
    shadows = Shadows(background)
    apart = torch.ones_like(good)  # but not near a trail that fills the wells
    bent = bounded(residual, VOTE)
    if trails:
        known = (good & sure & ~dead).to(residual.dtype)
        lines = find_full_trails(residual, known, wells, amplifiers)
        for line in lines:
            take_out(line, weight, apart)
        known = weight.masked_fill(dead, 0.0)
        along = find_column_trails(residual, bent, known, stars=fwhm, wells=cores)
        along = shadows.told(along)
        for line in along:
            take_out(line, weight, known)
        lines += along
        along = find_cut_trails(
            residual, bent, known, amplifiers, columns=True, stars=fwhm, wells=cores
        )
        along = shadows.told(along)
        for line in along:
            take_out(line, weight)
        lines += along
    width = SAMPLED if fwhm is None else fwhm
    off, columns = bad_columns(bent * weight, weight, width)
    if trails:
        known = weight.masked_fill(off | dead, 0.0)
        along = find_row_trails(residual, bent, known, stars=fwhm, wells=cores)
        along = shadows.told(along)
        for line in along:
            take_out(line, weight, known)
        lines += along
        along = find_cut_trails(
            residual, bent, known, amplifiers, columns=False, stars=fwhm, wells=cores
        )
        along = shadows.told(along)
        for line in along:
            take_out(line, weight)
        lines += along
    del bent
    flagged_rows, rows = row_offsets(residual, weight, amplifiers)
    for (first, last), flagged in zip(amplifiers, flagged_rows, strict=True):
        off[flagged, first:last] = True
    good = good & ~dead
    residual = torch.where(good, residual, 0.0)
    seen = residual if noisier is None else torch.where(good, seen, 0.0)
    bits = (~good | off).to(torch.uint8) * int(QualityBit.BAD_PIXEL)
    bits |= bleeds.to(torch.uint8) * int(QualityBit.SATURATED)
    # Cosmic rays and single pixels.
    if network is None:
        network = _package_network(data.device)
    sound = good & ~off
    even = without_tails(seen, sound, electrons)
    odds = packed(network, even, electrons, fwhm)
    judged = sound & ~bleeds
    odds = at_own_rate(odds, judged & (residual > 0), network.usual_rate)
    hits = (odds > STEPS * math.log(threshold / (1 - threshold))) & judged
    hits = sharper_than_stars(residual, hits, sound, width)
    # Too little light is no cosmic ray.
    bits |= (hits & (residual > 0)).to(torch.uint8) * int(QualityBit.COSMIC_RAY)
    bits |= (hits & (residual <= 0)).to(torch.uint8) * int(QualityBit.BAD_PIXEL)
    # Trails, on rows made level.
    if trails:
        usable = good & sure & ~(off | hits)
        weight = (usable & ~(bleeds & apart)).to(residual.dtype)

        def levelled(residual: Tensor) -> Tensor:
            if rows is not None:
                for (first, last), offset in zip(amplifiers, rows, strict=True):
                    residual[:, first:last] -= offset[:, None]
            return residual

        residual = levelled(residual)
        lines = yield Search(residual, weight, amplifiers, fwhm, cores, lines, shadows)
        # A flare may fill the wells on a short part of the chord.
        flares = [line.kind == "trail" and fills_wells(wells, line) for line in lines]
        if any(flares):
            for line in compress(lines, flares):
                take_out(line, apart)
            weight = (usable & ~(bleeds & apart)).to(residual.dtype)
        wide = [line.kind == "trail" and line.fwhm > NARROW for line in lines]
        dim = [line.kind == "trail" and line.peak < DIM for line in lines]
        again = [
            any(q) for q in zip(flares, wide, dim, _side_by_side(lines), strict=True)
        ]
        for _ in range(_AGAIN if any(again) else 0):
            # A wide trail, or many of them, fill enough of the cells of the sky to raise it,
            # which takes a part of their light. So the sky is measured without that light.
            others = data - _light(compress(lines, again), background.noise())
            background, _ = measure_sky(others, good, full, amplifiers)
            if response is not None:
                sky = good & ~full
                background = with_response(background, others, sky, response, gain)
            residual = levelled(_in_noise(data, good, background, crosstalk))
            lines = measured_apart(residual, weight, lines, again, dim)
        for line in lines:
            if line.kind == "ray" and (light := line.light) is not None:
                seen = light.mean > _VISIBLE
                ray = int(QualityBit.COSMIC_RAY)
                bits[light.rows[seen], light.columns[seen]] |= ray
    if crosstalk is not None:
        seen = crosstalk.mean.abs() > _VISIBLE * background.noise()[place]
        copy = int(QualityBit.CROSSTALK)
        bits[crosstalk.rows[seen], crosstalk.columns[seen]] |= copy
    if ghosts is not None:
        seen = reflected.abs() > _FAINT * background.noise()
        bits |= seen.to(torch.uint8) * int(QualityBit.GHOST)
    found = Defects(
        bits,
        odds,
        background,
        detector.gain,
        fwhm,
        (),
        columns,
        rows,
        crosstalk,
        None if response is None else response.half(),
        ghosts,
    )
    return found.with_lines(tuple(lines))


def _side_by_side(lines: list[Line]) -> list[bool]:
    """Whether each line is a trail with another one along it."""
    trails = [line for line in lines if line.kind == "trail"]
    return [
        line.kind == "trail"
        and any(o is not line and same_line(line, o, _BESIDE) for o in trails)
        for line in lines
    ]


def _light(lines: Iterable[Line], noise: Tensor) -> Tensor:
    """What lines add to each pixel, in the unit of the noise."""
    total = torch.zeros_like(noise)
    for line in lines:
        if (light := line.light) is not None:
            here = light.mean * noise[light.rows, light.columns]
            total.index_put_((light.rows, light.columns), here, accumulate=True)
    return total


def _in_noise(
    data: Tensor,
    good: Tensor,
    background: Background,
    crosstalk: CrosstalkLight | None,
) -> Tensor:
    """Data minus sky in units of its noise, zero where there is no value."""
    noise = background.noise()
    if crosstalk is not None:
        place = (crosstalk.rows, crosstalk.columns)
        noise[place] = (noise[place] ** 2 + crosstalk.variance).sqrt()
    residual = (data - background.level()).div_(noise)
    return residual.masked_fill_(~good, 0.0)


def _check(
    image: Tensor,
    mask: Tensor | None,
    flat: Tensor | None,
    crosstalk: CrosstalkLight | None,
    ghosts: GhostLight | None,
    fwhm: float | None,
    threshold: float,
) -> None:
    check_image(image, mask)
    if flat is not None and flat.shape != image.shape:
        raise ValueError("flat must have the shape of image")
    if crosstalk is not None and len(crosstalk.rows):
        last = (int(crosstalk.rows.max()), int(crosstalk.columns.max()))
        if last[0] >= image.shape[0] or last[1] >= image.shape[1]:
            raise ValueError("crosstalk must be the light on this image")
    if ghosts is not None and ghosts.shape != tuple(image.shape):
        raise ValueError("ghosts must be the light on this image")
    if fwhm is not None and not (math.isfinite(fwhm) and fwhm > 0):
        raise ValueError("fwhm must be finite and positive")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be a probability between zero and one")
