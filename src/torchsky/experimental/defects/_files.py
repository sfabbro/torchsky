"""Which flat field and which mask of bad pixels the header of an exposure names."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NamedTuple

_CADC = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/"
_CRDS = "https://{0}-crds.stsci.edu/unchecked_get/references/{0}/"
# The cards that name a file: what it holds, and its address before and after its name.
_CARDS: dict[str, tuple[Literal["flat", "mask"], str | None, str]] = {
    "IMRED_FF": ("flat", _CADC, ".fz"),  # CFHT
    "IMRED_MK": ("mask", _CADC, ".fz"),
    "PFLTFILE": ("flat", _CRDS.format("hst"), ""),  # Hubble: pixel to pixel,
    "DFLTFILE": ("flat", _CRDS.format("hst"), ""),  # what has changed since,
    "LFLTFILE": ("flat", _CRDS.format("hst"), ""),  # and over large scales
    "R_FLAT": ("flat", _CRDS.format("jwst"), ""),  # JWST
    "L1IDFLAT": ("flat", None, ""),  # Las Cumbres
}


class CalibrationFile(NamedTuple):
    """A file that an exposure was calibrated with.

    Args:
        kind: ``"flat"`` for what the image was divided by, ``"mask"`` for a map that is
            zero where a pixel is bad.
        name: the name of the file.
        extension: the extension with this detector. ``None`` if the header does not say.
            The files of Hubble and JWST have theirs in the order of the exposure.
        url: where anybody can get it, or ``None`` if that is not known.
    """

    kind: Literal["flat", "mask"]
    name: str
    extension: str | None = None
    url: str | None = None


def calibration_files(header: Mapping[str, Any]) -> list[CalibrationFile]:
    """The flat fields and masks that the header of a calibrated exposure names.

    Known are the cards of CFHT, Hubble, JWST and Las Cumbres. Nothing is opened or fetched.
    An image was divided by the product of all its flats. The list is empty for a raw
    exposure, and for a camera that names no files.

    Args:
        header: the cards of the image. Hubble and JWST have theirs in the first header of
            the file, CFHT in that of the detector.
    """
    files = []
    for card, (kind, before, after) in _CARDS.items():
        value = str(header.get(card) or "").strip()
        # as in "19Bm01.flat.i3.40.01.fits[ccd18]", "jref$n6u12592j_pfl.fits" or "crds://..."
        name, _, extension = value.rpartition("/")[2].rpartition("$")[2].partition("[")
        if "." not in name:  # "N/A", or nothing
            continue
        url = None if before is None else f"{before}{name}{after}"
        files.append(CalibrationFile(kind, name, extension.rstrip("]") or None, url))
    return files
