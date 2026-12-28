"""Coadds of images whose unit puts their weights outside the range of float32.

The coadds accumulate in float32. The noise of an image in, say,
erg/s/cm2/A is about 1e-20, and its inverse variance of 1e40 does not fit. Such
exposures are coadded in a unit close to their noise, a power of two so that the change
of unit is exact, and the maps are returned in the unit of the exposures.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar, cast

import torch
from torch import Tensor
from torchfits import write

from .observation import Observation, _as_observations
from .operators.radiometry import WeightRangeError
from ..device import _to, resolve_device
from ..sphere.sparse import SparseHealpixMap

CoaddFunction = TypeVar("CoaddFunction", bound=Callable[..., Any])


def in_noise_units(
    restore: Callable[[Any, float, str], Any],
) -> Callable[[CoaddFunction], CoaddFunction]:
    """Run a coadd again in the unit of the noise when float32 cannot hold its weights.

    ``restore(result, unit, stacking_method)`` returns the result to the unit of the
    observations.
    """

    def decorate(coadd: CoaddFunction) -> CoaddFunction:
        @wraps(coadd)
        def run(observations: Sequence[Observation], *args: Any, **kwargs: Any) -> Any:
            try:
                return coadd(observations, *args, **kwargs)
            except WeightRangeError as error:
                observations = _as_observations(observations)
                unit = error.unit
                device = resolve_device(kwargs.get("device"), observations)
                if unit is None or device.type == "mps":
                    raise
            scaled = [
                replace(item, photometric_scale=item.photometric_scale / unit)
                for item in observations
            ]
            estimator = kwargs.get("background_estimator")
            if estimator is not None:
                kwargs["background_estimator"] = lambda image, mask: (
                    estimator(image * unit, mask) / unit
                )
            outliers = kwargs.get("outliers")
            if outliers is not None:
                kwargs["outliers"] = replace(
                    outliers, min_floor=outliers.min_floor / unit
                )
            path = kwargs.pop("output_path", None)
            method = kwargs.get("stacking_method", "weighted_mean")
            result = restore(coadd(scaled, *args, **kwargs), unit, method)
            if path is not None:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                write(path, result.data, header=result.header, overwrite=True)
            return result

        return cast(CoaddFunction, run)

    return decorate


def _host(item: Tensor) -> torch.device:
    return torch.device("cpu") if item.device.type == "mps" else item.device


def _restore_maps(maps: Sequence[Any], factors: Sequence[float]) -> list[Any]:
    """Multiply maps by ``factors``, in float64 if one of them needs its range.

    MPS has no float64, so such maps stay on the CPU.
    """
    values = [
        item.values if isinstance(item, SparseHealpixMap) else item for item in maps
    ]
    wide = [
        None if item is None else _to(item, _host(item), torch.float64) * factor
        for item, factor in zip(values, factors, strict=True)
    ]
    limits = torch.finfo(torch.float32)
    fits = all(
        item is None
        # Rounding to float32 must stay below the rounding of the unscaled map.
        or (
            factor * limits.eps >= limits.tiny
            and not bool((item.detach().abs() > limits.max).any())
        )
        for item, factor in zip(wide, factors, strict=True)
    )
    restored: list[Any] = []
    for item, source, scaled in zip(maps, values, wide, strict=True):
        if scaled is not None and fits:
            scaled = _to(scaled, source.device, source.dtype)
        if isinstance(item, SparseHealpixMap):
            assert scaled is not None
            scaled = SparseHealpixMap.from_pixels(
                item.pixels.to(scaled.device),
                scaled,
                nside_sparse=item.nside,
                nest=item.nest,
                nside_coverage=item.nside_coverage,
                sentinel=item.fill_value,
            )
        restored.append(scaled)
    return restored


def restore_result(result: Any, unit: float, method: str = "weighted_mean") -> Any:
    """A coadd made with ``photometric_scale / unit`` in the observations' own unit."""
    changes: dict[str, Any] = {}
    provenance = getattr(result, "provenance", None)
    if provenance is not None:
        method = provenance["map_execution"]["stacking_method"]
        operators = [
            {**item, "photometric_scale": item["photometric_scale"] * unit}
            for item in provenance["observation_operators"]
        ]
        changes["provenance"] = {**provenance, "observation_operators": operators}
    variance = unit * unit
    factors = {
        "data": 1.0 if method == "chi2" else unit,
        # The other methods return counts of exposures as weights.
        "weight": (
            1.0 / variance if method in ("weighted_mean", "sigma_clipped") else 1.0
        ),
        "inverse_variance": 1.0 / variance,
        "var_poisson": variance,
        "var_rnoise": variance,
        "var_flat": variance,
    }
    names = [name for name in factors if hasattr(result, name)]
    maps = _restore_maps(
        [getattr(result, name) for name in names], [factors[name] for name in names]
    )
    return replace(result, **changes, **dict(zip(names, maps, strict=True)))


def restore_variances(
    variances: tuple[Tensor | None, ...], unit: float, method: str = "weighted_mean"
) -> tuple[Tensor | None, ...]:
    """Variance maps made with ``photometric_scale / unit`` in the original unit."""
    return tuple(_restore_maps(variances, (unit * unit,) * len(variances)))
