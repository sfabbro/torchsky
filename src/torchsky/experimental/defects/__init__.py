"""Cosmic rays, trails, bad columns and full wells, found on a single exposure.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Use.** :func:`find_defects` takes the image of one detector and gives :class:`Defects`:
quality bits, the log odds of each pixel to be bad, and the light that trails add to the
pixels under them. :func:`link_trails` follows the trails across the detectors of a camera.

**The image is never changed.** A pixel that is flagged for nothing is lost, and one that is
filled in pretends to be a measurement. So a fit gets three choices: leave the flagged
pixels out, count them by how likely they are to be good, or keep those under a trail and
fit its light along with the sky. :meth:`Defects.restored` is for tools that take no mask:
it guesses the hidden pixels from those around them, and says how good each guess is.

**How it works.** What can be told by arithmetic is told by arithmetic: a full well and its
bleed, a column or a row that stands off its neighbours, a straight line of light. A small
network finds what needs a learned shape, cosmic rays and single bad pixels, and each of its
hits must be sharper than the stars on the same image. A trail is found from the sums of
bounded votes along all lines, by a fast Radon transform. It must carry light over at least
half of the chord that it cuts from the detector, and all limits rise with the level that
random chords reach on the same image.

**Conventions.** Positions are 0-indexed pixel centres, ``x`` along columns and ``y`` along
rows. A mask is ``True`` for values to use. Brightness of a line is in units of the noise of
the sky in one pixel, and the maps of :class:`Defects` are in the unit of the data. All work
is done in single precision on the device of the image. :meth:`DefectNetwork.forward`,
:func:`trail_light` and :meth:`Defects.restored` keep gradients.

**Promotion needs**: labels for a second camera, with the network trained on its dark
frames; a comparison with other finders of cosmic rays and trails in ``torchsky-harness``;
and a measured speed on a GPU.
"""

from ._background import Amplifiers, Background
from ._defects import Defects, Detector, find_defects
from ._detector import Column
from ._fit import Line, LineKind, Path
from ._light import Light, trail_light
from ._mosaic import link_trails
from ._network import CompiledNetwork, DefectNetwork

__all__ = [
    "Amplifiers",
    "Background",
    "Column",
    "CompiledNetwork",
    "DefectNetwork",
    "Defects",
    "Detector",
    "Light",
    "Line",
    "LineKind",
    "Path",
    "find_defects",
    "link_trails",
    "trail_light",
]
