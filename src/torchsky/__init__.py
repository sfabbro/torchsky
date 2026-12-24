"""Lean public API for torchsky.

The package root intentionally stays light: importing :mod:`torchsky` must not
load tensor runtimes, NumPy, compiled extensions, map models, or optional
astronomy ecosystem packages. Domain APIs live under their own namespaces and
are imported on first access.

FITS images, HDUs, headers, tables, caches, and datasets are owned by
``torchfits`` and are intentionally not re-exported here.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.7.0"

_NAMESPACES: dict[str, str] = {
    "wcs": "torchsky.wcs",
    "sphere": "torchsky.sphere",
    "spectral": "torchsky.spectral",
    "spectral_batch": "torchsky.spectral_batch",
    "spectral_fit": "torchsky.spectral_fit",
    "spectral_hermite": "torchsky.spectral_hermite",
    "spectral_measure": "torchsky.spectral_measure",
    "spectral_operator": "torchsky.spectral_operator",
    "spectral_response": "torchsky.spectral_response",
    "spectral_survey": "torchsky.spectral_survey",
    "spectrophotometry": "torchsky.spectrophotometry",
    "redshift": "torchsky.redshift",
    "redshift_scan": "torchsky.redshift_scan",
    "log_lambda": "torchsky.log_lambda",
    "extinction": "torchsky.extinction",
    "cosmology": "torchsky.cosmology",
    "map": "torchsky.map",
    "scene": "torchsky.scene",
    "field": "torchsky.field",
    "transforms": "torchsky.transforms",
    "encoders": "torchsky.encoders",
    "catalogs": "torchsky.catalogs",
    "coords": "torchsky.coords",
    "quality": "torchsky.quality",
    "psf": "torchsky.psf",
    "guide": "torchsky.guide",
    "experimental": "torchsky.experimental",
}

__all__ = (
    "WCS",
    "PrecisionWarning",
    "wcs",
    "sphere",
    "spectral",
    "spectral_batch",
    "spectral_fit",
    "spectral_hermite",
    "spectral_measure",
    "spectral_operator",
    "spectral_response",
    "spectral_survey",
    "spectrophotometry",
    "redshift",
    "redshift_scan",
    "log_lambda",
    "extinction",
    "cosmology",
    "map",
    "scene",
    "field",
    "transforms",
    "encoders",
    "catalogs",
    "coords",
    "quality",
    "psf",
    "guide",
    "experimental",
)


def __getattr__(name: str) -> Any:
    if name in _NAMESPACES:
        module = import_module(_NAMESPACES[name])
        globals()[name] = module
        return module
    if name == "WCS":
        from .wcs import WCS

        globals()[name] = WCS
        return WCS
    if name == "PrecisionWarning":
        from .wcs import PrecisionWarning

        globals()[name] = PrecisionWarning
        return PrecisionWarning
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:
    from . import (
        catalogs as catalogs,
        coords as coords,
        cosmology as cosmology,
        encoders as encoders,
        experimental as experimental,
        extinction as extinction,
        field as field,
        guide as guide,
        log_lambda as log_lambda,
        map as map,
        psf as psf,
        quality as quality,
        redshift as redshift,
        redshift_scan as redshift_scan,
        scene as scene,
        spectral as spectral,
        spectral_batch as spectral_batch,
        spectral_fit as spectral_fit,
        spectral_hermite as spectral_hermite,
        spectral_measure as spectral_measure,
        spectral_operator as spectral_operator,
        spectral_response as spectral_response,
        spectral_survey as spectral_survey,
        spectrophotometry as spectrophotometry,
        sphere as sphere,
        transforms as transforms,
        wcs as wcs,
    )
    from .wcs import PrecisionWarning as PrecisionWarning, WCS as WCS
