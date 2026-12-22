"""``SkyFit``, ``fit_sky`` and the private ``_fit_exposures``.

``_fit_exposures`` runs, on a list of private exposure records, the same sequence of steps as the prototype's command line (kernel warm start,
optional coarse registration, registration pre-pass, joint fit, held-out nuisance fit) with the moved code, unchanged. ``fit_sky`` converts
:class:`~torchsky.map.field.types.FieldObservation` objects to records (``_observations.py``) and calls it. This module prepares inputs and
packages outputs; it does no arithmetic of its own.

Module-level state of the moved code (the spectral domain of the sky basis and the rasteriser chunk size are plain module variables there) is
set at the start of every call and restored at the end, so that two fits with different settings cannot disturb each other.

Saving does not reuse ``map/field/artifacts.py``: that module's manifest requires a registered field-model kind (foam / implicit models with
validated constructor arguments) and a ``FieldDomain``, neither of which describes an item sky with its response. The layout is the same in
spirit: ``manifest.json`` (plain JSON) and ``state.pt`` (tensors only, read back with ``weights_only=True``), written atomically.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from . import _checkpoint, _items
from ._bandpass import Filter, FilterSet, finish_filter
from ._config import _INTERNAL_SETTINGS, SkyFitConfig, _namespace
from ._exposures import Exposure, affine_refs, build_meta, make_patches
from ._fit import (
    adopt_sky,
    filt_info_of,
    fit,
    heldout_stage,
    make_sky,
    noise_floor_values,
    register_prepass,
    sky_group_count,
    warm_kernel,
)
from ._items import RBFBasis
from ._register import coarse_register, coarse_register_to_sky
from ._response import FieldOperator
from ._spectral import spectral_setup
from ._tiles import TileSet

if TYPE_CHECKING:
    from ..field.types import FieldObservation
    from ._placeholders import ReferenceCatalogue
    from ._product import SkyProduct
    from ._readers import KernelStamp

_FORMAT = "torchsky.map.exposure_fit/1"


# ----------------------------------------------------------------------------- helpers
def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@contextlib.contextmanager
def _module_state(domain=None, item_chunk=None):
    """Set (and restore on exit) the moved code's module variables: the spectral domain [um] and the rasteriser chunk size."""
    old_dom, old_chunk = list(_items.SPECTRAL_DOMAIN), _items.ITEM_CHUNK
    try:
        if domain is not None:
            _items.set_spectral_domain(*domain)
        if item_chunk is not None and item_chunk > 0:
            _items.ITEM_CHUNK = int(item_chunk)
        yield
    finally:
        _items.set_spectral_domain(*old_dom)
        _items.ITEM_CHUNK = old_chunk


def _prepare(
    exposures: Sequence[Exposure],
    dev: torch.device,
    *,
    spatial_psf: bool,
    host_pixels: str = "auto",
) -> list[Exposure]:
    """Shallow copies of the exposures (cuts) with the bookkeeping ids checked and set; the caller's objects are not changed.

    One sky box: ``eid`` is -1 or the position, and the pixel tensors go to ``dev``. Several boxes (``tile``): every cut carries the id of its
    exposure (0..n-1, shared by its cuts, at most one cut per box), and the pixel tensors stay on the host for the tile set to move them
    per box (``Exposure.host``; pinned on CUDA) when ``host_pixels`` is ``"on"``, or ``"auto"`` on CUDA."""
    if not len(exposures):
        raise ValueError("fit_sky needs at least one exposure")
    tiles = sorted({int(e.tile) for e in exposures})
    multi = len(tiles) > 1
    if multi:
        eids = [int(e.eid) for e in exposures]
        if sorted(set(eids)) != list(range(max(eids) + 1)):
            raise ValueError(
                "several sky boxes: every cut needs the id of its exposure (eid), numbered 0..n-1 without gaps"
            )
        pairs = {(int(e.eid), int(e.tile)) for e in exposures}
        if len(pairs) != len(exposures):
            raise ValueError(
                "several sky boxes: an exposure has two cuts for the same box"
            )
    if host_pixels not in ("auto", "on", "off"):
        raise ValueError(
            f"host_pixels must be 'auto', 'on' or 'off', not {host_pixels!r}"
        )
    host_side = multi and (
        host_pixels == "on" or (host_pixels == "auto" and dev.type == "cuda")
    )
    out = []
    for i, e in enumerate(exposures):
        if not multi and e.eid not in (-1, i):
            raise ValueError(
                f"exposure {e.name!r}: eid {e.eid} does not equal its position {i} in the list (leave eid at -1 or number the list 0..n-1)"
            )
        if e.host is not None:
            raise ValueError(
                f"exposure {e.name!r}: give the pixel tensors as attributes (host storage is set here)"
            )
        if e.split not in ("train", "held"):
            raise ValueError(
                f"exposure {e.name!r}: split must be 'train' or 'held', not {e.split!r}"
            )
        if host_side:
            host = {k: getattr(e, k).detach().to("cpu") for k in Exposure.DATA}
            if dev.type == "cuda":
                host = {k: v.pin_memory() for k, v in host.items()}
            moved = dict(host, host=host)
        else:
            moved = {k: getattr(e, k).to(dev) for k in Exposure.DATA}
        c = dataclasses.replace(
            e,
            eid=int(e.eid) if multi else i,
            cid=i,
            tile=int(e.tile),
            extra=dict(e.extra),
            patches=list(e.patches),
            detector_wcs=e.wcs_on(dev) if spatial_psf else e.detector_wcs,
            **moved,
        )
        out.append(c)
    if not any(e.split == "train" for e in out):
        raise ValueError("fit_sky needs at least one training exposure")
    if multi:
        for k in tiles:
            if not any(e.tile == k and e.split == "train" for e in out):
                raise ValueError(
                    f"sky box {k} has no training cut: its sky would be fitted from nothing"
                )
    return out


def _filters_of(exps: Sequence[Exposure]) -> FilterSet:
    """The FilterSet (filter index -> curve) behind the exposures' integer ``filt``; copies, so the caller's curves are never modified."""
    nf = max(e.filt for e in exps) + 1
    flt: list[Filter | None] = [None] * nf
    for e in exps:
        if e.bandpass is None:
            raise ValueError(
                f"exposure {e.name!r}: no bandpass (the filter curve is needed to build the response)"
            )
        cur = flt[e.filt]
        if cur is None:
            flt[e.filt] = e.bandpass
        elif cur is not e.bandpass and (
            cur.name != e.bandpass.name
            or not np.array_equal(cur.lam_um, e.bandpass.lam_um)
            or not np.array_equal(cur.T, e.bandpass.T)
        ):
            raise ValueError(
                f"exposures with filter index {e.filt} carry different bandpasses ({cur.name!r} and {e.bandpass.name!r})"
            )
    missing = [i for i, f in enumerate(flt) if f is None]
    if missing:
        raise ValueError(
            f"filter indices {missing} have no exposure: number the filters 0..n-1 without gaps"
        )
    return FilterSet([copy.deepcopy(f) for f in flt])


def _names_by_index(exps: Sequence[Exposure], attr: str, prefix: str) -> list[str]:
    n = (
        max(
            getattr(
                e, {"inst_name": "inst", "det_name": "det", "chan_name": "chan"}[attr]
            )
            for e in exps
        )
        + 1
    )
    out = [f"{prefix}{i}" for i in range(n)]
    for e in exps:
        v = getattr(e, attr)
        if v:
            out[
                getattr(
                    e,
                    {"inst_name": "inst", "det_name": "det", "chan_name": "chan"}[attr],
                )
            ] = v
    return out


def _meta_of(exps: Sequence[Exposure]) -> tuple[dict, list[str]]:
    """Per-exposure metadata (one entry per exposure id) and the instrument names. With several sky boxes the entry of an exposure comes from
    its cut with the most valid pixels, and ``aff_ref`` holds the centroid of all its cuts in the field frame (the point its affine acts about)."""
    insts = _names_by_index(exps, "inst_name", "instrument")
    dets = _names_by_index(exps, "det_name", "detector")
    chans = _names_by_index(exps, "chan_name", "channel")
    if len({e.tile for e in exps}) == 1:
        return build_meta(exps, dets, chans, insts), insts
    n = max(e.eid for e in exps) + 1
    cuts_by_eid: list[list[Exposure]] = [[] for _ in range(n)]
    for e in exps:
        cuts_by_eid[e.eid].append(e)
    reps = [
        max(cs, key=lambda c: (int(c.hostv("valid").sum()), -c.cid))
        for cs in cuts_by_eid
    ]
    meta = build_meta(reps, dets, chans, insts, cuts_by_eid)
    meta["aff_ref"] = affine_refs(cuts_by_eid)
    return meta, insts


def _sky_half_extent(exps: Sequence[Exposure], internal: dict) -> float:
    """Half side of the sky domain [arcsec] when the caller gives none: the largest absolute header position of a valid pixel, minus the data
    margin plus the sky margin (the prototype took the scoring box instead; ``fit_sky`` passes the box when the observations carry it)."""
    h = 0.0
    for e in exps:
        v = e.valid
        if bool(v.any()):
            h = max(h, float(e.X[v].abs().max()), float(e.Y[v].abs().max()))
    return h - internal["data_margin"] + internal["sky_margin"]


def _json_safe(x: Any) -> Any:
    """JSON-safe copy of x (nested dicts / lists of None, bool, int, finite float, str); a dict stays a dict, a list or tuple becomes a list."""
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return _json_safe(float(x))
    if isinstance(x, np.ndarray):
        return _json_safe(x.tolist())
    if torch.is_tensor(x):
        return _json_safe(x.detach().cpu().tolist())
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return str(x)


# ----------------------------------------------------------------------------- SkyFit
class SkyFit(nn.Module):
    """A fitted sky and response, from :func:`fit_sky`.

    The module holds the moved ``FieldOperator`` (private): its ``sky`` submodule is the item sky (positions, log widths, angles, log spectral
    coefficients and the spectral basis); the rest of its parameters are the response (kernel network, kernel and throughput codes, noise
    scales) and the per-exposure terms (background, affine, gain, kernel code, stripes), one row per exposure in the order of the list given
    to ``fit_sky``. ``state_dict()`` has the operator's keys under the prefix ``_operator.``.

    A fit of several sky boxes holds one item sky per box (:attr:`skies`, in the order of :attr:`boxes`) and one response; the operator's
    ``sky`` is the first box's, and the others are kept beside it (not in ``state_dict()``; :meth:`save` writes them all).

    Attributes:
        config: the :class:`SkyFitConfig` of the fit.
        report: small JSON-safe dict: step count and timing, the loss log, learned noise floor, warm-start, registration and spectral-setup
            records.
    """

    def __init__(
        self,
        operator: FieldOperator,
        config: SkyFitConfig,
        structure: dict,
        report: dict,
        stage: dict | None,
        skies: Mapping[int, nn.Module] | None = None,
    ):
        super().__init__()
        self._operator = operator
        self.config = config
        self.report = report
        self._structure = structure  # JSON-safe description needed to rebuild the operator (filters, meta, names, resolved options)
        self._stage = stage  # held-out stage: {"rows": LongTensor, "snaps": {0|1|"all": {term: tensor}}} or None
        # several sky boxes: {tile: ItemSky}, one of them the operator's sky (a plain dict, so the skies are not registered twice)
        self._skies = dict(skies) if skies is not None and len(skies) > 1 else None

    @property
    def operator(self) -> FieldOperator:
        """The private operator (used by the tests and the prediction code)."""
        return self._operator

    @property
    def sky(self) -> nn.Module:
        """The item sky (of the first box when there are several): ``n_items`` Gaussian items with position, two widths, angle and
        ``spectral_k`` coefficients each, and the spectral basis."""
        if self._skies is not None:
            return self._skies[min(self._skies)]
        return self._operator.sky

    @property
    def skies(self) -> tuple:
        """The item sky of every sky box, in the order of :attr:`boxes` (one entry for a fit of one box)."""
        if self._skies is None:
            return (self._operator.sky,)
        return tuple(self._skies[k] for k in sorted(self._skies))

    @property
    def boxes(self) -> tuple:
        """The sky boxes of the fit, one dict per box: ``centre_deg`` (RA, Dec of the box centre, None when the observations did not carry
        it) and ``offset_arcsec`` (the box centre from the boxes' centroid, X west and Y north; zero for one box)."""
        bx = self._structure.get("boxes")
        if not bx:
            c = self._structure.get("box_centre_deg")
            return (
                {
                    "centre_deg": None if c is None else tuple(c),
                    "offset_arcsec": (0.0, 0.0),
                },
            )
        return tuple(
            {
                "centre_deg": None
                if b["centre_deg"] is None
                else tuple(b["centre_deg"]),
                "offset_arcsec": tuple(b["c0_arcsec"]),
            }
            for b in bx
        )

    @contextlib.contextmanager
    def _box(self, k: int):
        """Make box k's sky the operator's sky for the duration (a fit of several boxes; a no-op for one box)."""
        if self._skies is None:
            yield self._operator
            return
        op, old = self._operator, self._operator.sky
        sky = self._skies[k]
        if next(sky.parameters()).device != op.dev:
            sky.to(op.dev)
        op.sky = sky
        try:
            yield op
        finally:
            op.sky = old

    @property
    def response(self) -> "_Response":
        """Read-only view of the fitted response: the kernel network and codes, and :meth:`_Response.noise_terms`."""
        return _Response(self)

    @property
    def exposure_names(self) -> list[str]:
        return list(self._structure["exposure_names"])

    @property
    def exposure_terms(self) -> dict:
        """Per-exposure terms, ``{exposure name: {"split", "affine", "gain", "background", "kernel_code"}}``.

        ``affine`` holds the six physical numbers (four matrix entries, two shifts in arcsec), ``gain`` the log-throughput random effect,
        ``background`` the six Legendre coefficients, ``kernel_code`` the per-exposure kernel code. Held-out exposures show the terms fitted
        after the main fit.
        """
        op = self._operator
        out = {}
        with torch.no_grad():
            aff = (op.affine * op.aff_scale).cpu().tolist()
            for i, name in enumerate(self.exposure_names):
                out[name] = {
                    "split": "train" if bool(op.train_mask[i]) else "held",
                    "affine": aff[i],
                    "gain": float(op.u[i]),
                    "background": op.bkg[i].cpu().tolist(),
                    "kernel_code": op.codes.z[i].cpu().tolist(),
                }
        return out

    def _domain(self):
        return self._structure["spectral_domain"]

    @property
    def bands(self) -> tuple:
        """Filter names of the fit, in the order of the fit's filter index (what ``product`` and the response readers take)."""
        return tuple(self._operator.fset.names)

    @property
    def instruments(self) -> tuple:
        """Instrument names of the fit, in the order of the fit's instrument index."""
        return tuple(self._structure["instrument_names"])

    def product(
        self,
        bands,
        pitch_arcsec=None,
        resolution="native",
        region=None,
        *,
        observations,
        method="circulant",
        polish=True,
        samples=8,
        batch_pixels=16000,
        max_minutes=None,
        log=None,
        solver=None,
    ) -> "SkyProduct":
        """The sky image of one or several bands with its standard deviation (a :class:`SkyProduct`).

        One solve of the Gauss-Newton normal operator serves all bands. The normal operator is built from the training pixels, so the training
        exposures must be given again (the fit does not keep them, which keeps it small and makes a loaded fit work the same way).

        Args:
            bands: a filter name (see :attr:`bands`), a filter index, ``"all"``, or a sequence of names and indices.
            pitch_arcsec: spacing of the output grid [arcsec]; None takes the sky node pitch of the fit.
            resolution: ``"native"`` (default), or the full width at half maximum [arcsec] of the Gaussian the sky is smoothed with, the same for all
                bands. ``"native"`` is, per band, the median over covered nodes of the supported resolution: the smallest Gaussian width from which
                the noise of a resolution element stops rising faster than twice as fast as the resolution is lost (alpha = 2). Finer than that, the
                number depends on the weak prior, not on the data.
            region: ``(x_min, x_max, y_min, y_max)`` [arcsec] from the box centre (X to the west, Y to the north); None takes the whole sky grid.
            observations: the training observations the fit was made from, matched by card ``TSNAME`` (held-out ones are ignored). They must be the
                same data: the median error and background reference of every exposure are checked.
            method: ``"circulant"`` (cheap Fourier approximation of the standard deviation, about 13 passes over the training pixels) or ``"draws"``
                (posterior draws, about 61 passes each).
            polish: True (default) makes ``image`` the fit plus one Gauss-Newton step (about 61 passes), the estimator ``std`` describes. False
                returns the optimiser's own sky, whose error is not ``std``.
            samples: number of posterior draws (``method="draws"``).
            batch_pixels: pixel budget of one batched render (memory only; 16000 suits an 11 GB GPU).
            max_minutes: time budget from the start of the call; None for none. When the next pass would end after it, the solve stops cleanly and
                ``SkyProduct.truncated`` is True (a cut step is its last iterate, a cut draw is dropped). The set-up (K + 2 passes) is not interrupted.
            log: callable that receives one line of text at a time; None keeps the call silent.
            solver: a :class:`ProductSolver`, or None for the reference solver. On real fields with several filters, chip gaps or detectors
                that the box crosses only in part, pass ``ProductSolver.for_real_data()``; the reference solver can stall there.

        Raises:
            ValueError: an argument is wrong, a band is unknown, or ``observations`` do not match the fit.
            RuntimeError: ``solver.check`` found the normal operator or its preconditioner not symmetric or not positive.
        """
        from ._product import make_product

        if self._skies is not None:
            raise NotImplementedError(
                "the sky product of a fit of several sky boxes is not implemented yet; fit the box alone for its product"
            )
        return make_product(
            self,
            observations,
            bands,
            pitch_arcsec,
            resolution,
            region,
            method=method,
            polish=polish,
            samples=samples,
            batch_pixels=batch_pixels,
            max_minutes=max_minutes,
            log=log,
            solver=solver,
        )

    # ------------------------------------------------------------------ saving and loading
    def save(self, path: str | os.PathLike) -> Path:
        """Write the fit to the directory ``path``: ``manifest.json`` (config, structure, report) and ``state.pt`` (tensors only).

        The manifest is plain JSON; ``state.pt`` holds only tensors and is read back with ``weights_only=True``.
        """
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": _FORMAT,
            "config": self.config.to_dict(),
            "structure": self._structure,
            "report": self.report,
        }
        state = {
            "operator": {
                k: v.detach().cpu() for k, v in self.operator.state_dict().items()
            }
        }
        if self._skies is not None:
            state["skies"] = {
                str(k): {n: v.detach().cpu() for n, v in sky.state_dict().items()}
                for k, sky in self._skies.items()
            }
        if self._stage is not None:
            state["stage_rows"] = self._stage["rows"].detach().cpu()
            state["stage_snaps"] = {
                str(k): {t: v.detach().cpu() for t, v in s.items()}
                for k, s in self._stage["snaps"].items()
            }
        tmp_json, tmp_pt = p / "manifest.json.tmp", p / "state.pt.tmp"
        tmp_json.write_text(json.dumps(manifest, allow_nan=False, indent=1))
        torch.save(state, tmp_pt)
        os.replace(tmp_pt, p / "state.pt")
        os.replace(tmp_json, p / "manifest.json")
        return p

    @classmethod
    def load(cls, path: str | os.PathLike, device: str | None = None) -> "SkyFit":
        """Read a fit written by :meth:`save`. ``device`` overrides the device of the saved configuration."""
        p = Path(path)
        manifest = json.loads((p / "manifest.json").read_text())
        if manifest.get("format") != _FORMAT:
            raise ValueError(
                f"{p}: not a {_FORMAT} artifact (format {manifest.get('format')!r})"
            )
        state = torch.load(p / "state.pt", map_location="cpu", weights_only=True)
        config = SkyFitConfig.from_dict(manifest["config"])
        st = manifest["structure"]
        dev = _resolve_device(device or config.device)
        cfg = _namespace(config, st.get("internal"))
        cfg.__dict__.update(st["resolved_options"])
        filters = [
            finish_filter(
                Filter(
                    f["name"],
                    f["instrument"],
                    np.asarray(f["lam_um"], np.float64),
                    np.asarray(f["T"], np.float64),
                ),
                st["Q"],
            )
            for f in st["filters"]
        ]
        fset = FilterSet(filters)
        meta = dict(st["meta"])
        meta["R"] = np.asarray(meta["R"], np.float64)
        with _module_state(item_chunk=cfg.item_chunk):
            spectral_setup(
                fset, cfg, log=lambda s: None
            )  # sets the spectral domain and the curve grid again (deterministic)
            if [float(v) for v in _items.SPECTRAL_DOMAIN] != [
                float(v) for v in st["spectral_domain"]
            ] or cfg.spec_k != st["resolved_options"]["spec_k"]:
                raise ValueError(
                    "the spectral setup of the saved fit could not be reproduced"
                )
            basis = RBFBasis(cfg.spec_k).to(dev)

            def new_sky():
                sky = _items.ItemSky(
                    torch.zeros(cfg.spec_k, st["N"], st["N"]),
                    cfg.sky_pitch,
                    basis,
                    cfg.item_count,
                    floor=cfg.item_floor,
                    max_width=cfg.item_max_width,
                    n_levels=cfg.item_levels,
                    n_views=1,
                    seed=cfg.seed,
                    n_groups=(
                        int(state["operator"]["sky.dpos"].shape[0])
                        if "sky.dpos" in state["operator"]
                        else 1
                    ),
                    motion="sky.mu" in state["operator"],
                ).to(dev)
                if int(getattr(cfg, "item_latents", 0) or 0) > 0:
                    sky.enable_latents(
                        cfg.item_latents,
                        cfg.item_latent_templates,
                        cfg.item_latent_hidden,
                        fit=False,
                    )
                sky.register_buffer("sig_b", torch.zeros(len(fset)).to(dev))
                return sky

            sky = new_sky()
            op = FieldOperator(cfg, fset, meta, sky, dev).to(dev)
            op.load_state_dict(state["operator"], strict=True)
            skies = None
            if "skies" in state:
                tiles = sorted(int(k) for k in state["skies"])
                skies = {tiles[0]: sky}
                for k in tiles[1:]:
                    skies[k] = new_sky()
                for k in tiles:
                    skies[k].load_state_dict(
                        {n: v.to(dev) for n, v in state["skies"][str(k)].items()},
                        strict=True,
                    )
                    skies[k].motion_t0, skies[k].motion_span = (
                        sky.motion_t0,
                        sky.motion_span,
                    )
        stage = None
        if "stage_rows" in state:
            snaps = {
                (int(k) if k in ("0", "1") else k): {t: v.to(dev) for t, v in s.items()}
                for k, s in state["stage_snaps"].items()
            }
            stage = {"rows": state["stage_rows"].to(dev), "snaps": snaps}
        return cls(op, config, st, manifest["report"], stage, skies=skies)


class _Response:
    """Read-only view of the response of a :class:`SkyFit` (it shares the fit's tensors; it has no state of its own).

    Attributes:
        kernel_network: the kernel network (``nn.Module``); ``codes``: the kernel and throughput codes (``nn.Module``).
    """

    def __init__(self, fit: SkyFit):
        self._fit = fit
        self.kernel_network = fit._operator.net
        self.codes = fit._operator.codes

    def kernel(
        self,
        instrument: str,
        band: str,
        exposure: str | None = None,
        *,
        pitch_arcsec: float | None = None,
        half_size_arcsec: float | None = None,
        detector_xy: tuple[float, float] = (0.0, 0.0),
        wavelength_um: float | None = None,
    ) -> "KernelStamp":
        """The fitted kernel (point-spread function) of an instrument and band, as a :class:`KernelStamp` (``stamp [n, n]``, ``pitch_arcsec``).

        The kernel is the bandpass-weighted mean of the kernels at the filter's wavelength nodes, each normalised to unit integral inside the
        normalisation radius ``config.kernel_norm_radius`` (a smooth window, 1 inside 0.85 of the radius and 0 beyond it; no window when the radius
        is 0), on the model's own quadrature. So the stamp summed over that window times the pixel area is 1 to the quadrature accuracy. The unit is
        1 / arcsec^2. The detector-aligned axes are correlation offsets from the output pixel to the source, with the blur-gauge dilation applied.

        Args:
            instrument: instrument name (see ``SkyFit.instruments``). band: filter name (``SkyFit.bands``).
            exposure: name of an exposure of that instrument and band to include its kernel code (a training or held-out one); None gives the
                kernel with zero exposure effect, using the first matching detector for a spatial PSF.
            pitch_arcsec: grid spacing [arcsec]; None takes the render pitch of the instrument's channel.
            half_size_arcsec: half side of the stamp [arcsec]; None takes the normalisation radius, or the kernel extent when that is smaller or the radius is 0.
            detector_xy: source column and row normalized to [-1, 1] across the whole detector, for a spatial PSF. The default is its centre.
            wavelength_um: wavelength in micrometres for a monochromatic kernel. None uses the band's quadrature weights. The pivot mode uses
                the same shape at every wavelength.
        """
        from ._readers import kernel_stamp

        return kernel_stamp(
            self._fit,
            instrument,
            band,
            exposure,
            pitch_arcsec=pitch_arcsec,
            half_size_arcsec=half_size_arcsec,
            detector_xy=detector_xy,
            wavelength_um=wavelength_um,
        )

    def throughput(self, instrument: str, band: str):
        """Throughput of an instrument and band: ``(wavelengths, curve)``, both float32 tensors of shape ``[Q]`` (``Q`` nodes of the filter, in
        micrometres).

        ``curve`` is the published transmission at the node times ``exp(gamma)``, with ``gamma`` the learned log-throughput of an exposure with
        zero gain random effect, after the gauge: the reference instrument's exposures have a transmission-weighted mean of the log-throughput
        (including their gains) equal to zero at every node, so its curve equals the published one up to the small gains. Dimensionless.
        """
        from ._readers import throughput_curve

        return throughput_curve(self._fit, instrument, band)

    def noise_terms(self) -> dict:
        """Learned noise terms (dimensionless): ``{"floor": {channel: fractional floor}, "scale": {"detector/filter": factor on the pipeline error}}``.

        The noise variance of a pixel is ``(pipeline error * scale)**2 + (floor * model value)**2``."""
        import torch.nn.functional as F

        op, st = self._fit._operator, self._fit._structure
        with torch.no_grad():
            floor = F.softplus(op.floor_raw).cpu().tolist()
            h = (3 * torch.tanh(op.hs / 3)).exp().cpu()
        chans, dets, filts = (
            st["channel_names"],
            st["detector_names"],
            [f["name"] for f in st["filters"]],
        )
        return {
            "floor": {chans[c]: float(floor[c]) for c in range(len(chans))},
            "scale": {
                f"{dets[d]}/{filts[f]}": float(h[d, f])
                for d in range(len(dets))
                for f in range(len(filts))
            },
        }


# ----------------------------------------------------------------------------- fitting
def _kernel_starts(kernel_start, exps, insts, finfo, dev) -> dict:
    """``{(instrument name, filter name): (stamp, pitch in detector pixels)}`` to ``{filter index: (stamp, pitch in arcsec)}``. A key that
    matches no filter of the exposures, or a stamp that is not a positive square image, is an error: a start that silently does nothing
    would be reported as used."""
    if not kernel_start:
        return {}
    by_key = {
        (insts[e.inst], e.bandpass.name): e.filt for e in exps if e.bandpass is not None
    }
    unknown = sorted(str(k) for k in kernel_start if tuple(k) not in by_key)
    if unknown:
        raise ValueError(
            f"kernel_start: no exposure has {unknown}; (instrument, filter) pairs present: {sorted(by_key)}"
        )
    out = {}
    for key, (stamp, pitch_pix) in kernel_start.items():
        st = torch.as_tensor(stamp, dtype=torch.float32)
        if (
            st.dim() != 2
            or st.shape[0] != st.shape[1]
            or st.shape[0] < 8
            or not bool(torch.isfinite(st).all())
            or not bool((st > 0).all())
        ):
            raise ValueError(
                f"kernel_start {key}: the stamp must be a finite, positive, square image of at least 8 pixels (got shape {tuple(st.shape)})"
            )
        if not float(pitch_pix) > 0:
            raise ValueError(f"kernel_start {key}: the pitch must be positive")
        f = by_key[tuple(key)]
        out[f] = (st.to(dev), float(pitch_pix) * float(finfo[f]["pixel_arcsec"]))
    return out


def _fit_exposures(
    exposures: Sequence[Exposure],
    config: SkyFitConfig,
    *,
    internal: Mapping | None = None,
    sky_half_extent: float | None = None,
    box_centre: tuple[float, float] | None = None,
    log: Callable[[str], None] | None = None,
    sky_from: SkyFit | None = None,
    kernel_start: Mapping | None = None,
    box_centres: Sequence[tuple[float, float]] | None = None,
    checkpoint: str | os.PathLike | None = None,
) -> SkyFit:
    """Fit an item sky and the response to private exposure records (what ``fit_sky`` calls after converting its observations).

    With ``sky_from`` the sky of that earlier fit is copied and held fixed, and only the response and the per-exposure terms of these
    exposures are fitted (see :func:`_fit_response_to_sky`).

    Args:
        exposures: private ``Exposure`` records (cuts) of one or several sky boxes (``split`` is ``"train"`` or ``"held"``; each carries its
            filter curve; with several boxes each carries its ``tile``, its box offset ``c0`` and the id ``eid`` of its exposure). The
            caller's objects are not modified.
        config: the public configuration.
        internal: overrides of single entries of the private settings (``_config._INTERNAL_SETTINGS``); for tests and the bit-identity check.
        sky_half_extent: half side of the square sky domain [arcsec]; None derives it from the data.
        box_centre: (RA, Dec) [deg] of the tangent point of the sky box, kept for the header of ``SkyFit.product``; None when unknown.
        log: receives one line of text at a time; None keeps the fit silent.
        box_centres: several boxes: (RA, Dec) [deg] of every box, by ``tile``; None when unknown.
        checkpoint: file where the main fit saves its state (``_checkpoint``); a run that finds it resumes from it.

    Several boxes (F32-F36 of the prototype): one response and one row of per-exposure terms per exposure, one item sky per box; the fit
    visits one box at a time (``visit_steps`` steps, boxes drawn with probability proportional to their training pixels to the power
    ``tile_weight_power``), and the gauges act per connected component of the (exposure, box) graph.
    """
    log = log or (lambda s: None)
    if sky_from is not None:
        # a given sky carries the flux scale, the frame, the zero level and the blur: the conventions that fix them in a joint fit are off
        internal = {
            **(internal or {}),
            "freeze_sky": 1,
            "pedestal_gauge": 0,
            "blur_floor": 0.0,
        }
    cfg = _namespace(config, internal)
    internal_used = {
        k: getattr(cfg, k) for k in _INTERNAL_SETTINGS
    }  # every private setting in force: a saved fit does not depend on later defaults
    dev = _resolve_device(cfg.device)
    spatial_psf = cfg.psf_mode == "chromatic_spatial"
    if spatial_psf:
        if dev.type not in ("cpu", "cuda"):
            raise ValueError(
                "chromatic_spatial PSF requires float64 WCS on CPU or CUDA"
            )
        if any(e.detector_wcs is None for e in exposures):
            raise ValueError(
                "chromatic_spatial PSF requires a header WCS for each exposure"
            )
    exps = _prepare(
        exposures, dev, spatial_psf=spatial_psf, host_pixels=str(cfg.host_pixels)
    )
    tiles = sorted({e.tile for e in exps})
    multi = len(tiles) > 1
    if multi and sky_from is not None:
        raise NotImplementedError(
            "a response-only fit against a given sky takes one sky box; give the cuts of one box"
        )
    if box_centres is not None and len(box_centres) != len(tiles):
        raise ValueError(f"{len(box_centres)} box centres for {len(tiles)} sky boxes")
    fset = _filters_of(exps)
    meta, insts = _meta_of(exps)
    half = (
        float(sky_half_extent)
        if sky_half_extent is not None
        else _sky_half_extent(exps, vars(cfg))
    )
    t_start = time.perf_counter()
    with _module_state(item_chunk=cfg.item_chunk):
        torch.manual_seed(cfg.seed)
        spec_rec = spectral_setup(
            fset, cfg, log=log
        )  # spectral domain, curve grid and K from the filters
        if sky_from is None and multi:
            # one sky per box, each warm-started from its own cuts (moved to the device for that only)
            basis = RBFBasis(cfg.spec_k).to(dev)
            n_groups = sky_group_count(exps, cfg)
            skies = {}
            for k in tiles:
                cs = [e for e in exps if e.tile == k]
                for e in cs:
                    e.to_dev(dev)
                skies[k], N = make_sky(
                    cs, fset, cfg, half, dev, basis=basis, n_groups=n_groups
                )
                for e in cs:
                    e.release()
            sky = skies[tiles[0]]
        elif sky_from is None:
            sky, N = make_sky(exps, fset, cfg, half, dev)
        else:
            src_dom = [float(v) for v in sky_from._structure["spectral_domain"]]
            if [float(v) for v in _items.SPECTRAL_DOMAIN] != src_dom:
                raise ValueError(
                    f"these exposures' filters need the spectral domain {list(_items.SPECTRAL_DOMAIN)} um; the given sky was fitted on {src_dom} um"
                )
            sky, N = adopt_sky(sky_from.operator.sky, exps, fset, cfg, half, dev)
        model = FieldOperator(cfg, fset, meta, sky, dev).to(dev)
        ts = None
        if multi:
            for s_ in skies.values():  # the operator set the first sky's reference time of the motion: every box shares it
                s_.motion_t0, s_.motion_span = sky.motion_t0, sky.motion_span
            ts = TileSet(model, exps, skies, cfg, log)
            log(
                f"{len(tiles)} sky boxes: cuts per box { ({k: len(ts.cuts[k]) for k in tiles}) }, offsets [arcsec, west / north] "
                f"{ ({k: [round(v, 3) for v in next(e.c0 for e in exps if e.tile == k)] for k in tiles}) }, visit probabilities "
                f"{dict(zip(ts.keys, np.round(ts.p, 3).tolist()))}, {len(ts.shift_groups)} common-shift component(s)"
            )
        for e in exps:
            if not e.patches:  # prebuilt patches are kept (the prototype's synthetic fields set theirs)
                pix = float(abs(np.linalg.det(np.asarray(e.extra["J"]))) ** 0.5)
                make_patches(e, max(16, int(round(cfg.patch_arcsec / pix))))
        finfo = filt_info_of(exps, fset, insts)
        winfo = warm_kernel(
            model,
            cfg,
            finfo,
            log=log,
            starts=_kernel_starts(kernel_start, exps, insts, finfo, dev),
        )
        ident = resume = None
        if checkpoint is not None:
            ident = _checkpoint.identity(exps, cfg, kernel_start)
            resume = _checkpoint.load(checkpoint, ident)
        if (
            resume is not None
        ):  # the registration was done before the checkpoint: its result is in the saved state
            reg = _checkpoint.loads(resume["json"])["extra"]["reg"]
        else:
            if sky_from is None:
                coarse = coarse_register(
                    model, exps, cfg, log=log, ts=ts, inst_names=insts
                )
            elif getattr(cfg, "coarse_reg", "off") != "off":
                coarse = coarse_register_to_sky(model, exps, cfg, log=log)
            else:
                coarse = {}
            reg = register_prepass(model, exps, cfg, log=log, ts=ts)
            if coarse:
                reg = dict(reg, coarse=coarse)
        rec = fit(
            model,
            exps,
            cfg,
            log=log,
            ts=ts,
            checkpoint=checkpoint,
            resume=resume,
            identity=ident,
            extra={"reg": _json_safe(reg)},
        )
        held = [e.cid for e in exps if e.split == "held"]
        stage = heldout_stage(model, exps, held, cfg, log=log, ts=ts)
        if ts is not None:
            ts.activate(
                tiles[0]
            )  # the operator's sky is the first box's (save, load and the readers expect it)
            for e in exps:
                e.release()
        domain = [float(v) for v in _items.SPECTRAL_DOMAIN]
    stage_state = None
    if stage["rows"] is not None:
        stage_state = {"rows": stage["rows"], "snaps": stage["snaps"]}
    with torch.no_grad():
        floors = noise_floor_values(model)
    report = _json_safe(
        {
            "n_steps": rec.get("n_steps"),
            "seconds": rec.get("seconds"),
            "s_per_step": rec.get("s_per_step"),
            "loss_log": rec.get("steps"),
            "dilation_max": rec.get("dilation_max"),
            "dilation_final": rec.get("dilation_final"),
            "noise_floor_final": floors,
            "noise_at_bound_final": rec.get("noise_at_bound_final"),
            "spectral_setup": spec_rec,
            "warm_kernel": winfo,
            "registration_prepass": reg,
            "tau": model.tau.table(),
            "n_train": len({e.eid for e in exps if e.split == "train"}),
            "n_held": len({e.eid for e in exps if e.split == "held"}),
            **({"n_cuts": len(exps)} if multi else {}),
            "total_seconds": time.perf_counter() - t_start,
            **(
                {"kernel_centroid_gauge": rec["kernel_centroid_gauge"]}
                if "kernel_centroid_gauge" in rec
                else {}
            ),  # only when the kernel-centroid gauge is on (internal setting)
            **(
                {
                    "sky_group_departures": model.sky.group_departures()
                    if not multi
                    else {str(k): skies[k].group_departures() for k in tiles}
                }
                if getattr(model.sky, "n_groups", 1) > 1
                else {}
            ),  # only with sky groups (internal setting); per box with several
            **(
                {
                    "sky_motion": model.sky.motion_report()
                    if not multi
                    else {str(k): skies[k].motion_report() for k in tiles}
                }
                if getattr(model.sky, "motion", False)
                else {}
            ),  # only with item motion (internal setting); per box with several
            **({"tiles": rec.get("tiles")} if multi else {}),
        }
    )
    chans = _names_by_index(exps, "chan_name", "channel")
    structure = _json_safe(
        {
            "filters": [
                {
                    "name": f.name,
                    "instrument": f.instrument,
                    "lam_um": f.lam_um,
                    "T": f.T,
                }
                for f in fset.filters
            ],
            "Q": fset.Q,
            "meta": {k: v for k, v in meta.items()},
            "N": N,
            "spectral_domain": domain,
            "exposure_names": [
                n for _, n in sorted({(e.eid, e.name) for e in exps})
            ],  # by exposure id (one name per exposure, whatever its number of cuts)
            "instrument_names": insts,
            "channel_names": chans,
            "detector_names": list(meta["det_names"]),
            "internal": internal_used,
            "box_centre_deg": None
            if box_centre is None or multi
            else [float(v) for v in box_centre],
            "boxes": [
                {
                    "tile": int(k),
                    "centre_deg": [float(v) for v in box_centres[i]]
                    if box_centres is not None
                    else (
                        [float(v) for v in box_centre]
                        if box_centre is not None and not multi
                        else None
                    ),
                    "c0_arcsec": [
                        float(v) for v in next(e.c0 for e in exps if e.tile == k)
                    ],
                }
                for i, k in enumerate(tiles)
            ],
            "resolved_options": {
                "spec_k": cfg.spec_k,
                "gauge_ref_inst": cfg.gauge_ref_inst,
                "prior_pixels": cfg.prior_pixels,
            },
        }
    )
    return SkyFit(
        model, config, structure, report, stage_state, skies=skies if multi else None
    )


def _box_arguments(observations) -> dict:
    """``box_centre`` (one box) or ``box_centres`` (several) for :func:`_fit_exposures` from the observations' cards."""
    from ._observations import box_centres

    if not all("TSBOXRA" in o.header and "TSBOXDE" in o.header for o in observations):
        return {"box_centre": None}
    cs = box_centres(observations)
    return {"box_centre": cs[0]} if len(cs) == 1 else {"box_centres": cs}


def _fit_response_to_sky(
    observations: "Sequence[FieldObservation]",
    config: SkyFitConfig,
    sky_fit: SkyFit,
    *,
    internal: Mapping | None = None,
    log: Callable[[str], None] | None = None,
) -> SkyFit:
    """Fit only the response to exposures, against the sky of an earlier fit, which is copied and held fixed (private; the cross-instrument test).

    What is fitted: the kernel and the throughput of every (instrument, filter) of ``observations``, the noise terms, and each exposure's own
    terms (affine, background, gain, kernel code, stripes). What is not: the items of ``sky_fit`` (positions, shapes, spectra).

    A given sky fixes what a joint fit fixes by convention, so those conventions are switched off here: the throughput keeps its mean (the
    learned mean log-throughput of a filter is then the flux-scale offset between the sky and that filter's data), translations are not
    re-centred, the background constants are free, and the common-blur rule is off (the kernel is identified by the sky).

    Args:
        observations: as for :func:`fit_sky`, cut for the same sky box as the earlier fit.
        config: the earlier fit's configuration with the budget, the seed and the device changed as wanted; the sky geometry must be unchanged.
        sky_fit: the fit whose sky is used.
        internal: overrides of private settings (for example ``{"coarse_reg": "xcorr"}`` when the exposures start far from the sky).
        log: receives one line of text at a time.

    Raises:
        ValueError: the sky box, the sky geometry or the spectral domain differ from the earlier fit's.

    Approximation, stated: wavelengths that the earlier fit's exposures did not cover are read from spectral coefficients that no data
    constrained; a filter there is an extrapolation, and nothing here detects it.
    """
    from ._observations import observations_to_exposures

    settings = {**_INTERNAL_SETTINGS, **(internal or {})}
    exposures, box_half = observations_to_exposures(
        observations, n_lambda=settings["n_lambda"]
    )
    half = (
        None
        if box_half is None
        else box_half - settings["data_margin"] + settings["sky_margin"]
    )
    boxes = _box_arguments(observations)
    if "box_centres" in boxes or sky_fit._skies is not None:
        raise NotImplementedError(
            "a response-only fit against a given sky takes one sky box; give the cuts of one box and a fit of one box"
        )
    centre = boxes["box_centre"]
    old = sky_fit._structure.get("box_centre_deg")
    if (
        centre is not None
        and old is not None
        and max(abs(centre[0] - old[0]), abs(centre[1] - old[1])) > 1e-9
    ):
        raise ValueError(
            f"the exposures were cut for the sky box at {centre} deg; the given sky is on the box at {old} deg"
        )
    return _fit_exposures(
        exposures,
        config,
        internal=internal,
        sky_half_extent=half,
        box_centre=centre,
        log=log,
        sky_from=sky_fit,
    )


def _fit_sky_with_kernel_start(
    observations: "Sequence[FieldObservation]",
    config: SkyFitConfig,
    kernel_start: Mapping,
    *,
    internal: Mapping | None = None,
    log: Callable[[str], None] | None = None,
    checkpoint: str | os.PathLike | None = None,
) -> SkyFit:
    """:func:`fit_sky` with the kernel of some filters started from given images of a point source (private; a test of where the kernel
    starts, not a public option yet).

    Args:
        observations, config, log, checkpoint: as for :func:`fit_sky`.
        kernel_start: ``{(instrument name, filter name): (stamp, pitch)}``. ``stamp`` is a positive square image of a point source in the
            detector frame (first axis along detector rows), centred on the array and including the pixel response; ``pitch`` is its
            sampling in detector pixels (0.25 for an image oversampled four times). Filters without an entry start from the generic
            profile.
        internal: overrides of private settings; the stamp is fitted by the kernel field in ``warm_kernel_steps`` steps, and a detailed
            stamp needs more of them than the generic profile does.

    The stamp is a start only: the kernel is as free afterwards as in :func:`fit_sky`, and every convention on it is unchanged.

    Approximations, stated: one stamp per filter (no dependence on the detector, on the position or on the wavelength inside the filter);
    beyond the stamp the generic profile is used, joined in level on the circle where the stamp ends.
    """
    from ._observations import observations_to_exposures

    settings = {**_INTERNAL_SETTINGS, **(internal or {})}
    exposures, box_half = observations_to_exposures(
        observations, n_lambda=settings["n_lambda"]
    )
    half = (
        None
        if box_half is None
        else box_half - settings["data_margin"] + settings["sky_margin"]
    )
    return _fit_exposures(
        exposures,
        config,
        internal=internal,
        sky_half_extent=half,
        log=log,
        kernel_start=kernel_start,
        checkpoint=checkpoint,
        **_box_arguments(observations),
    )


def fit_sky(
    observations: "Sequence[FieldObservation]",
    config: SkyFitConfig,
    *,
    catalogue: "ReferenceCatalogue | None" = None,
    init: "SkyFit | None" = None,
    log: Callable[[str], None] | None = None,
    checkpoint: str | os.PathLike | None = None,
) -> SkyFit:
    """Fit an item sky and the instrument response to exposures of one or several sky boxes.

    Args:
        observations: one :class:`~torchsky.map.field.types.FieldObservation` per exposure, chip and sky box, as :func:`load_exposures`
            returns them (values in MJy/sr, ``err``, ``mask``, a header with a tangent-plane solution, the filter curve, and the bookkeeping
            cards listed in the guide). The caller's objects are not modified. An observation whose header card ``TSSPLIT`` is ``"held"`` is
            not used by the fit; its own terms are fitted afterwards so that :func:`predict_exposure` can score it. Observations cut for
            several boxes (``load_exposures`` called once per box) give one item sky per box under one response, with one set of terms per
            exposure (its cuts share ``TSNAME``); every box needs training exposures, and every box gets a sky of the same size.
        config: a :class:`SkyFitConfig`.
        catalogue: reserved for a reference catalogue (a later piece of the move); must be None.
        init: reserved for warm-starting from an earlier fit (a later piece); must be None.
        log: callable that receives one line of text at a time; None keeps the fit silent.
        checkpoint: path of a file where the fit saves its state every 30 minutes and at the end of the main fit. When the file exists
            and was written by the same fit (same observations and pixel values, configuration and settings; the device may differ), the fit resumes from
            it: the registration is skipped and the main fit continues from the saved step, or, if it had ended, the held-out stage
            follows at once. On the CPU a resumed fit equals an uninterrupted one. None saves nothing.

    Returns:
        The fitted :class:`SkyFit`.

    Raises:
        NotImplementedError: ``catalogue`` or ``init`` is not None.
        ValueError: an observation cannot be converted (missing bookkeeping card, filter curve, unit, or mask), or the list is unusable;
            or ``checkpoint`` holds the state of another fit.
    """
    if catalogue is not None:
        raise NotImplementedError(
            "a reference catalogue is not used yet (a later piece of the move); pass catalogue=None"
        )
    if init is not None:
        raise NotImplementedError(
            "warm start from an earlier fit (init=) is not implemented yet; pass init=None"
        )
    from ._observations import observations_to_exposures

    exposures, box_half = observations_to_exposures(
        observations, n_lambda=_INTERNAL_SETTINGS["n_lambda"]
    )
    half = (
        None
        if box_half is None
        else box_half
        - _INTERNAL_SETTINGS["data_margin"]
        + _INTERNAL_SETTINGS["sky_margin"]
    )
    return _fit_exposures(
        exposures,
        config,
        sky_half_extent=half,
        log=log,
        checkpoint=checkpoint,
        **_box_arguments(observations),
    )
