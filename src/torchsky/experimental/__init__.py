"""Experimental torchsky: work under test, outside the stable API.

Everything under :mod:`torchsky.experimental` may change or disappear without a
deprecation period. ``import torchsky`` does not load this package, and no
stable namespace re-exports from it. Each module states in its docstring what
it is testing and what has to be shown before it is promoted.

A module is promoted to a stable namespace once it has been tested on real data
with the outcome recorded in its guide, and has an API manifest entry, a
changelog entry and, where it claims parity or speed, evidence in
``torchsky-harness``.

Modules (imported on first access):

* :mod:`torchsky.experimental.defects`: cosmic rays, satellite trails, bad columns and
  full wells on a single exposure, as bits, odds and the light that trails add.
* :mod:`torchsky.experimental.exposure_fit`: experiments on the exposure fit of
  :mod:`torchsky.map.exposure_fit`.
* :mod:`torchsky.experimental.learned`: a prior for the fits of a record that public
  exposures have taught to three small networks. One line turns any record into a sky.
* :mod:`torchsky.experimental.matched`: PSF-matched values ``(psi, phi)`` on native pixels
  with masks and spatially varying blurs, and reading other exposures at sky places.
* :mod:`torchsky.experimental.orbits`: differentiable two-body orbits for any energy,
  light travel time, and ground/space observer positions and velocities.
* :mod:`torchsky.experimental.psf`: the blur of an instrument measured from the stars on
  its exposures, finer than the pixels and changing over the detector.
* :mod:`torchsky.experimental.record`: everything that a set of exposures says about
  the sky, kept as a few maps, with the fits, fluxes, detections and coadds that no
  longer need the exposures.
* :mod:`torchsky.experimental.render`: Gaussian and point items rendered through a
  tabulated PSF with shape modes onto detector pixels, with exact flux, an exact
  adjoint and closed-form gradients.
* :mod:`torchsky.experimental.scene_fit`: one sky of points and Gaussians fitted to
  many exposures, each with its own projection, PSF and noise, with catalogue-free
  births and removals by likelihood ratio.
* :mod:`torchsky.experimental.telescopes`: the public exposures of telescopes from X-rays
  to the infrared, opened by one function that follows a table with an entry for each.
* :mod:`torchsky.experimental.tiles`: a flat target for every pixel of a HEALPix grid, so
  that the sky of a survey can be made in parts that join without gaps or doubles.
* :mod:`torchsky.experimental.trailed`: trailed point-source rendering and native-pixel
  matched photometry through tabulated, spatially varying PSFs with exact flux and
  gradients.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_MODULES = (
    "defects",
    "exposure_fit",
    "learned",
    "matched",
    "orbits",
    "psf",
    "record",
    "render",
    "scene_fit",
    "telescopes",
    "tiles",
    "trailed",
)

__all__ = list(_MODULES)


def __getattr__(name: str) -> Any:
    if name in _MODULES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:
    from . import (
        defects as defects,
        exposure_fit as exposure_fit,
        learned as learned,
        matched as matched,
        orbits as orbits,
        psf as psf,
        record as record,
        render as render,
        scene_fit as scene_fit,
        telescopes as telescopes,
        tiles as tiles,
        trailed as trailed,
    )
