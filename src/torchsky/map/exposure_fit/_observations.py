"""Conversion of ``FieldObservation`` objects to the fit's private ``Exposure`` records.

Bookkeeping cards read from ``observation.header`` (all written by ``load_exposures``; a hand-built observation must carry them):

* ``TSINST`` instrument name (``NIRCAM``, ``WFC3_IR``, ``ACS_WFC``), ``DETECTOR`` detector name;
* ``TSNAME`` unique exposure name; ``TSSPLIT`` ``"train"`` (default) or ``"held"``; ``TSGROUP`` dither group (optional);
  ``TSVISIT`` visit (optional: exposures that share the telescope's pointing error; default the dither group);
* ``TSMJD`` (optional; ``load_exposures`` sets it from the file's mid-exposure time) time of the exposure [MJD], read by the instrument
  state and by item motion when they are on; ``TSKAPPA`` (optional) variance of the
  source's photon noise per unit of signal [data units], read by the model-based noise term when it is on;
* ``TSSHIFTX``, ``TSSHIFTY`` (optional, default 0) a known correction [arcsec, tangent plane, X west and Y north] added to the header
  positions before anything is fitted, e.g. the translation an earlier fit found for this exposure;
* ``TSBOXRA``, ``TSBOXDE``, ``TSBOXHS`` centre [deg] and half side [arcsec] of the sky box the cut was made for. Observations cut for
  different boxes are fitted as several sky boxes (tiles) under one response: one sky per box, one row of per-exposure terms per exposure.
  Cuts of one exposure for different boxes share its ``TSNAME``; boxes are told apart by their exact centre cards and numbered in order of
  first appearance;
* ``TSDETNX``, ``TSDETNY`` size of the whole detector chip [pixel] (the cut's own size is the image shape).

Positions: the header solution (``torchsky.wcs.WCS``) of the cut is evaluated at every pixel and projected onto the tangent plane at the box
centre, X to the west and Y to the north in arcsec, exactly as the prototype did. With several boxes each cut keeps the frame of its own box,
and the box's offset from the boxes' centroid (``Exposure.c0``) places it in the common frame of the field.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

from ...instrument import instrument_description
from ...wcs.core import WCS, _sky_wcs
from ._bandpass import Filter, finish_filter
from ._exposures import Exposure, mean_jacobian, rotation_of

_SCALE = 0.01  # arcsec per pixel of the projection plane (the prototype's value)
_TANGENT_REFERENCE = 3.5  # zero-based pixel at the tangent point
_REQUIRED = ("TSINST", "TSBOXRA", "TSBOXDE", "TSDETNX", "TSDETNY")


def _card(obs, key, default=None):
    h = obs.header
    if key in h and h[key] not in (None, ""):
        return h[key]
    if default is None:
        raise ValueError(
            f"observation {obs.band_name!r}: header card {key} is missing (written by load_exposures)"
        )
    return default


def _detector_wcs(header: dict, ra: float, dec: float) -> tuple[WCS, WCS]:
    thead = {
        "NAXIS": 2,
        "NAXIS1": 8,
        "NAXIS2": 8,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        "CRVAL1": ra,
        "CRVAL2": dec,
        "CRPIX1": _TANGENT_REFERENCE + 1,
        "CRPIX2": _TANGENT_REFERENCE + 1,
        "CD1_1": -_SCALE / 3600.0,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": _SCALE / 3600.0,
    }
    return _sky_wcs(header), _sky_wcs(thead)


def tangent_positions(header: dict, shape: tuple[int, int], ra: float, dec: float):
    """X (west) and Y (north) [arcsec] of every pixel of a cut, float64 arrays of ``shape``."""
    return _tangent_positions(*_detector_wcs(header, ra, dec), shape)


def _tangent_positions(wd: WCS, wt: WCS, shape: tuple[int, int]):
    ny, nx = shape
    rr, cc = np.mgrid[0:ny, 0:nx]
    pc = torch.tensor(np.stack([cc.ravel(), rr.ravel()], 1), dtype=torch.float64)
    tp = wt.world_to_pixel_differentiable(
        wd.pixel_to_world_differentiable(pc, origin=0), origin=0
    ).numpy()
    c = _TANGENT_REFERENCE
    return ((tp[:, 0] - c) * _SCALE).reshape(ny, nx), ((tp[:, 1] - c) * _SCALE).reshape(
        ny, nx
    )


def tangent_to_detector(wcs: tuple[WCS, WCS], tangent_arcsec: torch.Tensor):
    """Undo the header projection at arbitrary tangent-plane positions to get (col, row) within the cut."""
    wd, wt = wcs
    tp = tangent_arcsec.to(torch.float64) / _SCALE + _TANGENT_REFERENCE
    sky = wt.pixel_to_world_differentiable(tp, origin=0)
    return wd.world_to_pixel_differentiable(sky, origin=0)


def _bandpass(obs, n_lambda: int) -> Filter:
    if obs.transmission_wavelength is None or obs.transmission_throughput is None:
        raise ValueError(
            f"observation {obs.band_name!r} has no filter curve (transmission_wavelength / transmission_throughput); "
            "give the instrument description filter curves (InstrumentDescription.with_filter_curves)"
        )
    if obs.spectral_unit not in ("um", "micron", "micrometre"):
        raise ValueError(
            f"observation {obs.band_name!r}: spectral_unit must be 'um' for the filter curve, got {obs.spectral_unit!r}"
        )
    lam = obs.transmission_wavelength.detach().cpu().double().numpy()
    T = obs.transmission_throughput.detach().cpu().double().numpy()
    return finish_filter(
        Filter(str(obs.band_name), str(_card(obs, "TSINST")), lam, T), n_lambda
    )


def observation_to_record(
    obs,
    *,
    filt: int,
    inst: int,
    chan: int,
    det: int,
    bandpass: Filter,
    name: str | None = None,
) -> Exposure:
    """One private record from one observation (indices are those of the fit's lists)."""
    for k in _REQUIRED:
        _card(obs, k)
    if obs.err is None or obs.mask is None:
        raise ValueError(f"observation {obs.band_name!r} needs err and mask")
    desc = instrument_description(str(_card(obs, "TSINST")))
    ra, dec = float(_card(obs, "TSBOXRA")), float(_card(obs, "TSBOXDE"))
    wcs = _detector_wcs(obs.header, ra, dec)
    X, Y = _tangent_positions(*wcs, tuple(obs.image.shape))
    valid = obs.mask.detach().cpu().bool()
    img = obs.image.detach().cpu().float()
    err = obs.err.detach().cpu().float()
    d = np.nan_to_num(img.numpy())
    sig = np.where(
        np.isfinite(err.numpy()) & (err.numpy() > 0), err.numpy(), 1.0
    ).astype(np.float32)
    J = mean_jacobian(X, Y)
    vn = valid.numpy()
    if not vn.any():
        raise ValueError("observation has no valid pixel")
    nm = name or str(_card(obs, "TSNAME", f"{obs.band_name}_{id(obs)}"))
    return Exposure(
        name=nm,
        filt=filt,
        inst=inst,
        chan=chan,
        det=det,
        det_shape=(int(_card(obs, "TSDETNY")), int(_card(obs, "TSDETNX"))),
        cut0=(int(round(obs.detector_y0_pix)), int(round(obs.detector_x0_pix))),
        d=torch.from_numpy(d),
        sig=torch.from_numpy(sig),
        valid=valid,
        X=torch.from_numpy(X.astype(np.float32)),
        Y=torch.from_numpy(Y.astype(np.float32)),
        R=rotation_of(J),
        split=str(_card(obs, "TSSPLIT", "train")),
        group=str(_card(obs, "TSGROUP", "x")) if "TSGROUP" in obs.header else "",
        shift0=(
            float(_card(obs, "TSSHIFTX", 0.0)),
            float(_card(obs, "TSSHIFTY", 0.0)),
        ),
        stripes="stripes" in desc.detector_terms,
        bkg0=float(np.median(img.numpy()[vn])),
        extra={
            "J": J.tolist(),
            "detector": str(_card(obs, "DETECTOR", "")),
            "filter": str(obs.band_name),
            "diameter_m": desc.diameter_m,
            "instrument": desc.name,
            **(
                {"visit_key": str(obs.header["TSVISIT"])}
                if "TSVISIT" in obs.header
                else {}
            ),
            **({"mjd": float(obs.header["TSMJD"])} if "TSMJD" in obs.header else {}),
            **(
                {"kappa": float(obs.header["TSKAPPA"])}
                if "TSKAPPA" in obs.header
                else {}
            ),
        },
        bandpass=bandpass,
        inst_name=desc.name,
        det_name=str(_card(obs, "DETECTOR", desc.name)),
        chan_name=desc.channel_of(str(_card(obs, "DETECTOR", ""))),
        detector_wcs=wcs,
    )


def box_centres(observations: Sequence) -> list[tuple[float, float]]:
    """Centres (RA, Dec) [deg] of the sky boxes the observations were cut for (cards ``TSBOXRA``, ``TSBOXDE``), in order of first appearance.
    Boxes are equal only when both cards are equal (no tolerance: the cards of one box are written once by ``load_exposures``)."""
    out: list[tuple[float, float]] = []
    for o in observations:
        c = (float(_card(o, "TSBOXRA")), float(_card(o, "TSBOXDE")))
        if c not in out:
            out.append(c)
    return out


def box_offsets(centres: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Offsets [arcsec] of the box centres from their centroid on the gnomonic plane at the centroid, X to the west and Y to the north (the
    frame of the cuts' positions). One box: (0, 0). The centroid is the normalised mean of the centres' unit vectors."""
    if len(centres) == 1:
        return [(0.0, 0.0)]
    ra = np.radians([c[0] for c in centres])
    de = np.radians([c[1] for c in centres])
    v = np.stack(
        [np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)], 1
    ).mean(0)
    a0, d0 = math.atan2(v[1], v[0]), math.atan2(v[2], math.hypot(v[0], v[1]))
    cosc = math.sin(d0) * np.sin(de) + math.cos(d0) * np.cos(de) * np.cos(ra - a0)
    xi = np.cos(de) * np.sin(ra - a0) / cosc  # east
    eta = (
        math.cos(d0) * np.sin(de) - math.sin(d0) * np.cos(de) * np.cos(ra - a0)
    ) / cosc
    r2a = 180.0 / math.pi * 3600.0
    return [(float(-xi[i] * r2a), float(eta[i] * r2a)) for i in range(len(centres))]


# what the cuts of one exposure (one TSNAME, several boxes) must share: they are one row of per-exposure terms
_SAME_EXPOSURE = (
    "filt",
    "inst",
    "chan",
    "det",
    "det_shape",
    "split",
    "group",
    "shift0",
)
_SAME_EXTRA = ("mjd", "visit_key", "kappa", "detector")


def observations_to_exposures(
    observations: Sequence, *, n_lambda: int
) -> tuple[list[Exposure], float | None]:
    """Records (cuts) for a list of observations and the common box half side [arcsec] (None when the cards differ or are absent).

    Index rules follow the prototype's loader: instruments sorted by name; detectors and channels in order of first appearance; filters
    sorted by the digits of the name for one instrument, by pivot wavelength for several. Every record carries its box (``tile``, numbered
    as :func:`box_centres`), the box's offset ``c0`` (:func:`box_offsets`), and its exposure id ``eid``, shared by the cuts of one exposure
    (one ``TSNAME``) and numbered in order of first appearance; ``cid`` is the record's position. With one box, ``eid == cid``.
    """
    obs = list(observations)
    if not obs:
        raise ValueError("fit_sky needs at least one observation")
    insts = sorted({str(_card(o, "TSINST")) for o in obs})
    curves: dict[tuple[str, str], Filter] = {}
    for o in obs:
        key = (str(_card(o, "TSINST")), str(o.band_name))
        if key not in curves:
            curves[key] = _bandpass(o, n_lambda)
    names = {}
    for ins, f in curves:
        if names.setdefault(f, ins) != ins:
            raise ValueError(
                f"filter {f} is used by two instruments ({names[f]}, {ins}); filters are keyed by name"
            )
    if len(insts) <= 1:
        order = sorted(
            names,
            key=lambda f: (
                (0, int("".join(c for c in f if c.isdigit())))
                if any(c.isdigit() for c in f)
                else (1, f)
            ),
        )
    else:
        order = [
            c.name
            for c in sorted(
                (curves[(names[f], f)] for f in names), key=lambda c: (c.pivot, c.name)
            )
        ]
    centres = box_centres(obs)
    offsets = box_offsets(centres)
    dets: list[str] = []
    chans: list[str] = []
    recs = []
    seen: set[tuple[str, int]] = set()
    eids: dict[str, int] = {}
    for i, o in enumerate(obs):
        desc = instrument_description(str(_card(o, "TSINST")))
        det = str(_card(o, "DETECTOR", desc.name))
        chan = desc.channel_of(det if desc.name == "NIRCAM" else "")
        if det not in dets:
            dets.append(det)
        if chan not in chans:
            chans.append(chan)
        nm = str(o.header.get("TSNAME", f"{o.band_name}_{i}"))
        tile = centres.index((float(_card(o, "TSBOXRA")), float(_card(o, "TSBOXDE"))))
        if (nm, tile) in seen:
            raise ValueError(
                f"two observations share the name {nm!r}"
                + (f" in sky box {tile}" if len(centres) > 1 else "")
            )
        seen.add((nm, tile))
        r = observation_to_record(
            o,
            filt=order.index(str(o.band_name)),
            inst=insts.index(desc.name),
            chan=chans.index(chan),
            det=dets.index(det),
            bandpass=curves[(desc.name, str(o.band_name))],
            name=nm,
        )
        r.tile, r.c0, r.cid = tile, offsets[tile], i
        r.eid = eids.setdefault(nm, len(eids))
        recs.append(r)
    first = {}
    for r in recs:
        a = first.setdefault(r.eid, r)
        if a is r:
            continue
        for k in _SAME_EXPOSURE:
            if getattr(a, k) != getattr(r, k):
                raise ValueError(
                    f"exposure {r.name!r}: its cuts for sky boxes {a.tile} and {r.tile} differ in {k} ({getattr(a, k)!r}, {getattr(r, k)!r})"
                )
        for k in _SAME_EXTRA:
            if a.extra.get(k) != r.extra.get(k):
                raise ValueError(
                    f"exposure {r.name!r}: its cuts for sky boxes {a.tile} and {r.tile} differ in {k} ({a.extra.get(k)!r}, {r.extra.get(k)!r})"
                )
    halves = {float(o.header["TSBOXHS"]) for o in obs if "TSBOXHS" in o.header}
    return recs, (
        halves.pop()
        if len(halves) == 1 and all("TSBOXHS" in o.header for o in obs)
        else None
    )
