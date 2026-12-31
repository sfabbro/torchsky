"""Cosmic rays, trails, bad columns, full wells, crosstalk and ghosts on a single exposure.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

**Use.** :func:`find_defects` takes the image of one detector and gives :class:`Defects`:
quality bits, the log odds of each pixel to be bad, and the light that trails add to the
pixels under them. :func:`find_defects_many` takes several images, and searches them side by
side if they are on a GPU. :func:`link_trails` follows the trails across the detectors of a
camera. :func:`measure_crosstalk` finds the amplifiers that show copies of the bright stars
of others, and :func:`crosstalk_light` tells :func:`find_defects` what that adds to each
detector. :func:`measure_ghosts` finds the discs that a camera reflects around bright stars, with
the shadows of the telescope in them, and :func:`ghost_light` how bright they are on an exposure,
both from what :func:`ghost_field` gathers. The flat field that the image was divided by may be given as well. It shows bad
pixels, and how noisy each pixel is where the field is shaded. :func:`calibration_files`
reads its name in the header.

**The image is never changed.** A pixel that is flagged for nothing is lost, and one that is
filled in pretends to be a measurement. So a fit gets three choices: leave the flagged
pixels out, count them by how likely they are to be good, or keep those under a trail or a
copy of a star and fit that light along with the sky. :meth:`Defects.restored` is for tools
that take no mask: it guesses the hidden pixels from those around them, and says how good each
guess is.

**How it works.** What can be told by arithmetic is told by arithmetic: a full well and its
bleed, a column or a row that stands off its neighbours, a straight line of light. A small
network finds what needs a learned shape, cosmic rays and single bad pixels, and each of its
hits must be sharper than the stars on the same image. What differs from camera to camera is
read from the image: where the wells are full, how often the noise throws a high value, and
which share of the pixels is hit. A trail is found from the sums of bounded votes along all
lines, by a fast Radon transform, first with and then without the pixels of stars and
galaxies. It must carry light over at least half of the chord that it cuts from the detector,
and all limits rise with the level that random chords reach on the same image. Crosstalk is
found by votes as well: each place where one amplifier is bright has one, of bounded size, on
whether another one shows it. And ghosts are the sharp steps of light that lie at the same radius
around many bright stars. Each is a picture of the mirror out of focus, so what is dark in all of
them is the shadow of the telescope. Whatever is smooth is left to the stars.

**Conventions.** Positions are 0-indexed pixel centres, ``x`` along columns and ``y`` along
rows. A mask is ``True`` for values to use. Brightness of a line is in units of the noise of
the sky in one pixel, and the maps of :class:`Defects` are in the unit of the data. Whatever
has a number for every pixel stays on the device of the image, in single precision. The small
sums and fits along a line are done on the CPU, in double precision.
:meth:`DefectNetwork.forward`, :func:`trail_light` and :meth:`Defects.restored` keep
gradients.

**Promotion needs**: trials by others, on cameras that had no part in the making. The
comparison with other finders of cosmic rays and trails is in ``torchsky-harness``.
"""

from ._background import (
    Amplifiers,
    Background,
    background_variance,
    illuminated_mask,
)
from ._crosstalk import (
    Crosstalk,
    CrosstalkLight,
    crosstalk_light,
    measure_crosstalk,
)
from ._defects import Defects, Detector, find_defects, find_defects_many
from ._detector import Column
from ._files import CalibrationFile, calibration_files
from ._fit import Line, LineKind, Path
from ._ghosts import (
    GhostCircle,
    GhostField,
    GhostLight,
    Ghosts,
    ghost_field,
    ghost_light,
    measure_ghosts,
)
from ._light import Light, trail_light
from ._mosaic import link_trails
from ._network import CompiledNetwork, DefectNetwork

__all__ = [
    "Amplifiers",
    "Background",
    "CalibrationFile",
    "Column",
    "CompiledNetwork",
    "Crosstalk",
    "CrosstalkLight",
    "DefectNetwork",
    "Defects",
    "Detector",
    "GhostCircle",
    "GhostField",
    "GhostLight",
    "Ghosts",
    "Light",
    "Line",
    "LineKind",
    "Path",
    "background_variance",
    "calibration_files",
    "crosstalk_light",
    "find_defects",
    "find_defects_many",
    "ghost_field",
    "ghost_light",
    "illuminated_mask",
    "link_trails",
    "measure_crosstalk",
    "measure_ghosts",
    "trail_light",
]
