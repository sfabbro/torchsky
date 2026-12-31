"""Command line of the self-supervised track on wide-survey coadds.

First target (W1): HSC-SSP PDR3 Deep/UltraDeep with CLAUDS u/u* and UltraVISTA; then
UNIONS + UHS (W2), then Euclid, LSST and Roman.

Subcommands:
  manifest   region manifest of one field from the HSC directory and the external index
  calibrate  measure once per coadd what opening it needs (zero point, mask bits, WCS cards,
             noise and weight scales); drops coadds that fail, with reasons
  describe   HDUs, shapes, mask planes, zero point and WCS cards of FITS files (read only)
  prefetch   local copies of the vault and staged files of a manifest, in parallel
  read-profile  seconds to read a window per survey and band, in place and from a local copy
  train     encoder + pixel decoder (or a latent objective scored through the decoder) on
             windows wholly inside the training cells; with --fit-batch, only the measured
             largest batch size that fits the GPU (written to OUT/batch_fit.json)
  predict    the model and the cross-band control on the pixels of one split, box by box
  score      Protocol v2 scores of all methods on identical pixels, bootstrapped over sky cells
  embed      frozen features at catalogue positions or on a grid of one split, with per-band
             aperture fluxes as the baseline (random-init and external-backbone controls)
  specz      spectroscopic redshifts on the region's coadds from HATS catalogues (zensus),
             read only from the partitions that touch the field; for embed --positions;
             optionally with published photo-z matched to them as probe references
  photoz-check  every photo-z file and column exists (headers only; run before training)
  specz-check   every HATS catalogue has ra, dec and the asked columns (schema only; run
             before training)
  probe-z    redshift probes on frozen features: label efficiency, CRPS, PIT, NMAD, outliers,
             bootstrapped over sky cells against aperture magnitudes and the label prior
  probe-leak tangent-plane position regressed from the features, against the shuffled null
  probe-field field identity from features of several fields (same bands), against the
             shuffled null and aperture magnitudes
  inject     sources added to every band in scored cells; the held-out band predicted with and
             without them; recovered aperture flux of the model and the control
  synthetic  end-to-end smoke run on synthetic coadd files
  digest     one-page Markdown of a run directory's reports (nothing recomputed)

Data rules. Sky, not exposures, is held out: HEALPix cells (`--nside`, `--split-seed`) go to
train / stop / tune / untouched by a hash of the cell index. Training windows lie wholly in
train cells and early-stopping windows wholly in stop cells; scores use the pixels of
`--split` (tune by default; untouched needs `--allow-untouched`). Two holdouts:
`band` (one band withheld, the other bands as context: ladder T2) and `block` (a block of the
band itself withheld with a guard ring, the rest of its own coadd as context: ladder T1).
Overlapping patches of one stack share a unit, so a held-out band never leaks through a
neighbouring patch; `inner_box` limits scoring to the pixels a patch owns.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _p in (
    _HERE,
    _HERE.parent / "stage_s2_union",
    _HERE.parent / "stage_s1_bridge",
    _HERE.parent / "protocol_v2",
    _HERE.parent / "test2_solver",
    _HERE.parent / "test1_f6",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_ssl_track import _sync, batch_source, build_model, make_builder, model_kwargs  # noqa: E402
from ssl_coadds import (  # noqa: E402
    BLOCKS,
    STAGE,
    VOS,
    CoaddRecord,
    PIXEL_FLUX_LIMIT_NJY,
    FitsCoaddSource,
    _header,
    calibrate_record,
    coadd_view,
    describe_error,
    describe_fits,
    fill_missing_psf,
    format_read_stats,
    hdu_index,
    heartbeat,
    local_path,
    read_stats,
    write_manifest,
)
from ssl_contracts import Task  # noqa: E402
from ssl_controls import (  # noqa: E402
    BlockControlShortfall,
    block_control,
    CrossBandPatterns,
    EXTRA_VARIANCE_MODEL,
    crossband_control,
    crossband_samples,
    fit_block_control,
    fit_block_control_band,
    fit_crossband_pooled,
)
from ssl_geometry import ExposureView, dataset_value_scale  # noqa: E402
from ssl_values import (  # noqa: E402
    ANCHORS,
    UNITS,
    ValueSpec,
    ValueTransform,
    band_key,
    transform_from_ckpt,
)
from ssl_models import LatentObjective, TokenPredictor  # noqa: E402
from ssl_predict import predict_exposure, write_prediction_npz  # noqa: E402
from ssl_regions import SkySplit  # noqa: E402
from ssl_sampler import MixtureSampler, WindowSampler, epoch_reference  # noqa: E402
from ssl_train import (  # noqa: E402
    TrainConfig,
    batch_trial,
    fit_batch_size,
    make_tune_batches,
    train_completion,
    train_latent,
)

SPLIT_FRACTIONS = "train=0.6,stop=0.1,tune=0.15,untouched=0.15"
SPLIT_NAMES = ("train", "stop", "tune", "untouched")

# ------------------------------------------------------------------------------------------
# Region, split and views


def load_region(path: str) -> tuple[dict[str, Any], list[CoaddRecord]]:
    """A region manifest: {"region": {"name", "ra0_deg", "dec0_deg"}, "records": [...]}."""
    d = json.loads(Path(path).read_text())
    if not isinstance(d, dict) or "region" not in d or "records" not in d:
        raise ValueError(f"{path}: expected an object with 'region' and 'records'")
    reg = d["region"]
    for k in ("name", "ra0_deg", "dec0_deg"):
        if k not in reg:
            raise ValueError(f"{path}: region lacks {k}")
    return reg, [CoaddRecord(**r) for r in d["records"]]


def write_region(
    path: str | Path, region: dict[str, Any], recs: list[CoaddRecord]
) -> Path:
    p = write_manifest(path, recs)
    d = {"region": region, "records": json.loads(p.read_text())}
    p.write_text(json.dumps(d, indent=1))
    return p


def parse_fractions(txt: str) -> tuple[tuple[str, float], ...]:
    fr = tuple(
        (k.strip(), float(v)) for k, v in (kv.split("=") for kv in txt.split(","))
    )
    if tuple(k for k, _ in fr) != SPLIT_NAMES:
        raise SystemExit(f"split fractions must name {SPLIT_NAMES} in this order")
    return fr


def make_split(
    region: dict[str, Any], nside: int, seed: int, fractions: str
) -> SkySplit:
    return SkySplit(
        nside=nside,
        ra0_deg=float(region["ra0_deg"]),
        dec0_deg=float(region["dec0_deg"]),
        fractions=parse_fractions(fractions),
        seed=seed,
    )


def footprint_cells(split: SkySplit, views: list[ExposureView]) -> dict[str, int]:
    """Cells of each split met by the views' pixel grids (`grid_step` sampling)."""
    cells = np.unique(
        np.concatenate(
            [split.cells_of_offsets(v._grid_sky.reshape(-1, 2)) for v in views]
        )
    )
    k = split.split_index_of_cells(cells)
    return {n: int((k == i).sum()) for i, n in enumerate(split.names)}


def open_views(
    region: dict[str, Any],
    recs: list[CoaddRecord],
    *,
    block: int = 512,
) -> list[ExposureView]:
    return [
        coadd_view(
            r,
            ra0_deg=float(region["ra0_deg"]),
            dec0_deg=float(region["dec0_deg"]),
            block=block,
        )
        for r in recs
    ]


def make_task(
    holdout: str, margin: float, block_half: float, block_guard: float, objective: str
) -> Task:
    if holdout == "band":
        return Task(ladder="T2", objective=objective, loss_margin_arcsec=margin)
    return Task(
        ladder="T1",
        objective=objective,
        loss_margin_arcsec=margin,
        holdout="block",
        block_half_arcsec=block_half,
        block_guard_arcsec=block_guard,
    )


def _targets(views: list[ExposureView], bands: str) -> list[ExposureView]:
    want = {b for b in bands.split(",") if b}
    return [v for v in views if not want or v.meta.band in want]


def boxes_of(view: ExposureView, size: int, inner: tuple[int, int, int, int] | None):
    y0, y1, x0, x1 = inner if inner is not None else (0, view.H, 0, view.W)
    for by in range(y0, y1, size):
        for bx in range(x0, x1, size):
            yield (by, min(by + size, y1), bx, min(bx + size, x1))


def block_control_fit(
    t: ExposureView,
    views: list[ExposureView],
    groups: dict[str, list[ExposureView]],
    by_name: dict[str, Any],
    split: Any,
    box_size: int,
    *,
    block_half_arcsec: float,
    guard_arcsec: float,
    ring_arcsec: float,
    crossband: Any,
    cache: dict[str, Any],
) -> Any:
    """The block control of coadd `t` from its own training pixels; a coadd with too few
    (one inside test cells) takes its band's control, fitted on the training pixels of the
    band's other coadds nearest first (field tangent plane) and cached per band."""
    kw = dict(
        block_half_arcsec=block_half_arcsec,
        guard_arcsec=guard_arcsec,
        ring_arcsec=ring_arcsec,
        crossband=crossband,
    )
    try:
        return fit_block_control(
            t,
            groups,
            list(boxes_of(t, box_size, by_name[t.name].inner_box)),
            region=split.pixel_region(t, "train"),
            **kw,
        )
    except BlockControlShortfall as e:
        key = band_key(t)
        if key not in cache:

            def centre(v: ExposureView) -> np.ndarray:
                return v.pix_to_sky(np.array([0.5 * v.H]), np.array([0.5 * v.W]))[0]

            c0 = centre(t)
            same = sorted(
                (v for v in views if band_key(v) == key and v.name != t.name),
                key=lambda v: (float(np.hypot(*(centre(v) - c0))), v.name),
            )
            cache[key] = fit_block_control_band(
                [
                    (
                        v,
                        list(boxes_of(v, box_size, by_name[v.name].inner_box)),
                        split.pixel_region(v, "train"),
                    )
                    for v in same
                ],
                groups,
                **kw,
            )
        print(
            f"{t.name}: {e.n_pix} training pixels of its own; block control of {key} from "
            f"{len(cache[key].pooled_from)} coadds",
            flush=True,
        )
        return cache[key]


def band_crossband(
    targets: list[ExposureView],
    others: dict[str, list[ExposureView]],
    by_name: dict[str, Any],
    split,
    method: str,
    *,
    fit_box: int = 256,
    max_boxes: int = 32,
    max_pix: int = 1_000_000,
    seed: int = 0,
) -> CrossBandPatterns:
    """The cross-band colour models of a band (one per coverage pattern of the other
    bands, `CrossBandPatterns`), fitted on the train cells of its coadds (`targets`, all of
    one band): a coadd whose patch lies wholly in tune or test cells has no training pixel
    of its own.

    The fit reads at most `max_boxes` boxes of `fit_box` pixels, drawn at random among the
    boxes that hold train cells (found from the geometry on a 16 pixel grid, without reading
    pixels), and at most `max_pix / n_boxes` random pixels of each, so its cost does not
    grow with the survey and no coadd dominates it. Reading the other bands at a box costs
    far more than the solve, hence small boxes."""
    t_all = time.perf_counter()
    train = {t.name: split.pixel_region(t, "train") for t in targets}
    step = min(16, fit_box)
    items = []
    for t in targets:
        for b in boxes_of(t, fit_box, by_name[t.name].inner_box):
            IY, IX = np.mgrid[b[0] : b[1] : step, b[2] : b[3] : step]
            if np.asarray(train[t.name](IY, IX), dtype=bool).any():
                items.append((t, b))
    rng = np.random.default_rng(seed)
    if len(items) > max_boxes:
        items = [
            items[k] for k in np.sort(rng.choice(len(items), max_boxes, replace=False))
        ]
    per_box = max(1, max_pix // max(1, len(items)))
    samples, secs = [], []
    fetched0 = VOS.n_fetched
    for t, b in items:
        t0 = time.perf_counter()
        samples.append(
            crossband_samples(t, others, b, train[t.name], max_pix=per_box, rng=rng)
        )
        secs.append(time.perf_counter() - t0)
    band = targets[0].meta.band
    fit = fit_crossband_pooled(
        samples, others, f"band {band} ({len(targets)} coadds)", method=method
    )
    used = sorted({t.name for t, _ in items})
    fit.provenance = {  # type: ignore[attr-defined]
        "coadds": used,
        "n_boxes": len(items),
        "fit_box": fit_box,
        "box_seconds": [
            float(np.min(secs or [0])),
            float(np.median(secs or [0])),
            float(np.max(secs or [0])),
        ],
        "vault_fetches": VOS.n_fetched - fetched0,
        "seconds": time.perf_counter() - t_all,
        "reads": read_stats(),
    }
    print(
        f"cross-band control {band}: {fit.n_pix} train pixels in {len(fit.fits)} coverage "
        f"patterns ({len(fit.skipped)} skipped) from {len(items)} boxes of {fit_box} px in "
        f"{len(used)}/{len(targets)} coadds; read seconds per box min/median/max "
        + "/".join(f"{x:.1f}" for x in fit.provenance["box_seconds"])
        + f", {fit.provenance['vault_fetches']} vault fetches, "
        f"{fit.provenance['seconds']:.0f} s",
        flush=True,
    )
    for name, pf in fit.as_dict()["patterns"].items():
        print(
            f"  pattern {name}: {pf['n_pix']} pixels, scatter0 {pf['scatter0']:.3g}, "
            f"k {math.sqrt(pf['scatter_frac2']):.3g}"
        )
    print(f"  {format_read_stats(fit.provenance['reads'])}", flush=True)
    return fit


# ------------------------------------------------------------------------------------------
# Subcommands


def _kv(txt: str, conv=str) -> dict[str, Any]:
    out = {}
    for item in (t for t in txt.split(",") if t.strip()):
        k, v = item.split("=", 1)
        out[k.strip()] = conv(v.strip())
    return out


def cmd_manifest(a: argparse.Namespace) -> dict[str, Any]:
    from ssl_wide_manifest import FIELDS, build_region, missing_files, summarize

    if a.field not in FIELDS:
        raise SystemExit(f"unknown field {a.field}; known: {sorted(FIELDS)}")
    pm = {}
    for item in a.path_map:
        src, dst = item.split("=", 1)
        pm[src] = dst
    region, recs = build_region(
        FIELDS[a.field],
        hsc_dir=a.hsc_dir or None,
        index_path=a.index or None,
        hsc_bands=[b for b in a.hsc_bands.split(",") if b],
        external_surveys=[s for s in a.external_surveys.split(",") if s],
        path_map=pm,
        trust_external_ivar=a.trust_external_ivar,
        hsc_psf_fwhm=_kv(a.hsc_psf_fwhm, float),
    )
    miss = missing_files(recs)
    dropped: list[str] = []
    if miss:
        if not a.allow_missing:
            raise SystemExit(
                f"{len(miss)} local files missing, e.g. {miss[:3]};"
                " map their prefix (--path-map) or pass --allow-missing"
            )
        gone = set(miss)
        dropped = [
            r.name for r in recs if {r.image_path, r.noise_path, r.mask_path} & gone
        ]
        recs = [r for r in recs if r.name not in set(dropped)]
    if not recs:
        raise SystemExit("no record for this field")
    write_region(a.out, region, recs)
    rep = {"counts": summarize(recs), "dropped_missing": dropped, "out": a.out}
    print(json.dumps(rep, indent=1))
    return rep


def _calibrate_one(job: tuple[CoaddRecord, float, float]):
    rec, ra0, dec0 = job
    try:
        cal = calibrate_record(rec, ra0_deg=ra0, dec0_deg=dec0, require_psf=False)
        return cal, None
    except Exception as e:  # reported per record; the step fails on too many
        return rec, describe_error(e)


def _calibrate_jobs(jobs: list, workers: int, chunksize: int) -> list:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    if workers <= 0 or not jobs:
        return [_calibrate_one(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=ctx) as ex:
        return list(ex.map(_calibrate_one, jobs, chunksize=chunksize))


def _prefetch_one(path: str) -> tuple[str, int, float, str]:
    t0 = time.perf_counter()
    try:
        n = os.path.getsize(local_path(path))
        return path, n, time.perf_counter() - t0, ""
    except Exception as e:  # reported and failed on by the caller
        return path, 0, time.perf_counter() - t0, describe_error(e)


def cmd_relocate(a: argparse.Namespace) -> dict[str, Any]:
    """Point a reused manifest's files of one survey at the folder they moved to.

    Every image, noise and mask path of `--survey` must lie under `--old` and its file must
    exist under `--new` (same name), or nothing is written: a calibration is reused only on
    the same files. Paths of other surveys are left as they are."""
    old, new = a.old.rstrip("/") + "/", a.new.rstrip("/") + "/"
    reg, recs = load_region(a.manifest)
    out, n_rec, moved, outside, gone = [], 0, 0, [], []
    for r in recs:
        if r.survey != a.survey:
            out.append(r)
            continue
        n_rec += 1
        ch: dict[str, str] = {}
        for k in ("image_path", "noise_path", "mask_path"):
            p = getattr(r, k)
            if not p:
                continue
            if not p.startswith(old):
                outside.append(p)
                continue
            q = new + p[len(old) :]
            if not os.path.exists(q):
                gone.append(q)
            ch[k] = q
            moved += 1
        out.append(replace(r, **ch))
    if not n_rec:
        raise SystemExit(f"relocate: no {a.survey} records in {a.manifest}")
    if outside:
        raise SystemExit(
            f"relocate: {len(outside)} {a.survey} paths lie outside {old}, e.g. {outside[0]}"
        )
    if gone:
        raise SystemExit(
            f"relocate: {len(gone)} of {moved} files are missing under {new}, e.g. {gone[0]}"
        )
    write_region(a.manifest, reg, out)
    rep = {"survey": a.survey, "records": n_rec, "paths": moved, "old": old, "new": new}
    print(f"relocate: {moved} {a.survey} paths of {n_rec} records {old} -> {new}")
    return rep


def cmd_prefetch(a: argparse.Namespace) -> dict[str, Any]:
    """Local copies of every file of a manifest read through a cache (vault files and files
    under staged prefixes), `--workers` at a time, before any step reads them. Left to
    first use, the copies come one by one from whichever process reads first: a fresh
    session that reused a calibration spent over an hour fetching vault tiles in the
    training process alone. Files already local cost nothing; any failed copy fails.

    Files read in place are checked first and any missing one fails the step before a copy
    starts: a run that reused a calibration otherwise spends its prefetch and only then
    meets the missing file in training (8 Dec: /arc/projects/ots/pdr3_dud emptied)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _, recs = load_region(a.manifest)
    in_place = sorted(
        {
            p
            for r in recs
            for p in (r.image_path, r.noise_path, r.mask_path)
            if p and not (p.startswith("vos:") or STAGE.covers(p))
        }
    )
    gone = [p for p in in_place if not os.path.exists(p)]
    if gone:
        dirs = sorted({os.path.dirname(p) for p in gone})
        for p in gone[:5]:
            print(f"prefetch: missing in place: {p}", flush=True)
        raise SystemExit(
            f"prefetch: {len(gone)} of {len(in_place)} files read in place are missing"
            f" (under {', '.join(dirs[:3])})"
        )
    paths = sorted(
        {
            p
            for r in recs
            for p in (r.image_path, r.noise_path, r.mask_path)
            if p and (p.startswith("vos:") or STAGE.covers(p))
        }
    )
    n_vault = sum(p.startswith("vos:") for p in paths)
    print(
        f"prefetch: {len(paths)} files ({n_vault} vault, {len(paths) - n_vault} staged),"
        f" {max(a.workers, 1)} at a time",
        flush=True,
    )
    t0 = last = time.perf_counter()
    done: list[tuple[str, int, float, str]] = []

    def progress(final: bool = False) -> None:
        nonlocal last
        now = time.perf_counter()
        if not final and now - last < a.log_seconds:
            return
        last = now
        gb = sum(d[1] for d in done) / 2**30
        bad = sum(bool(d[3]) for d in done)
        print(
            f"prefetch: {len(done)}/{len(paths)} files, {gb:.1f} GB local, {bad} failed,"
            f" {now - t0:.0f} s",
            flush=True,
        )

    if a.workers <= 0 or len(paths) <= 1:
        for p in paths:
            done.append(_prefetch_one(p))
            progress()
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(min(a.workers, len(paths)), mp_context=ctx) as ex:
            for f in as_completed([ex.submit(_prefetch_one, p) for p in paths]):
                done.append(f.result())
                heartbeat()
                progress()
    progress(final=True)
    secs = [d[2] for d in done]
    rep = {
        "files": len(paths),
        "vault_files": n_vault,
        "gb": sum(d[1] for d in done) / 2**30,
        "seconds": time.perf_counter() - t0,
        "file_seconds_max": max(secs) if secs else 0.0,
        "failed": {d[0]: d[3] for d in done if d[3]},
    }
    if rep["failed"]:
        for path, err in list(rep["failed"].items())[:10]:
            print(f"prefetch failed: {path}: {err}", flush=True)
        raise SystemExit(f"prefetch: {len(rep['failed'])} copies failed")
    return rep


def grid_alignment(recs: list[CoaddRecord]) -> dict[str, float]:
    """Largest sky offset [arcsec] of patch centres between surveys sharing a tract/patch
    (CLAUDS tiles sit on the HSC grid); compares the calibrated WCS cards."""
    from torchsky.wcs import WCS

    def centre(r: CoaddRecord) -> tuple[float, float]:
        H, W = r.calib["shape"]
        ra, dec = WCS(dict(r.calib["wcs_cards"])).pixel_to_world(
            torch.tensor([0.5 * (W - 1)], dtype=torch.float64),
            torch.tensor([0.5 * (H - 1)], dtype=torch.float64),
        )
        return float(ra[0]), float(dec[0])

    groups: dict[tuple[int, str], list[CoaddRecord]] = {}
    for r in recs:
        if "tract" in r.extra and "patch" in r.extra:
            groups.setdefault(
                (int(r.extra["tract"]), str(r.extra["patch"])), []
            ).append(r)
    worst: dict[str, float] = {}
    for g in groups.values():
        ref = next((r for r in g if r.survey == "HSC"), None)
        if ref is None:
            continue
        ra0, de0 = centre(ref)
        for r in g:
            if r is ref:
                continue
            ra, de = centre(r)
            d = 3600.0 * math.hypot(
                ((ra - ra0 + 180.0) % 360.0 - 180.0) * math.cos(math.radians(de0)),
                de - de0,
            )
            k = f"{r.survey}|{r.band}"
            worst[k] = max(worst.get(k, 0.0), d)
    return worst


def cmd_calibrate(a: argparse.Namespace) -> dict[str, Any]:
    region, recs = load_region(a.manifest)
    ra0, dec0 = float(region["ra0_deg"]), float(region["dec0_deg"])
    jobs = [(r, ra0, dec0) for r in recs]
    t0 = time.time()
    # A few coadds per survey and band first: a band whose probes all fail stops the
    # step in minutes instead of after the whole set.
    n_probe = int(getattr(a, "probe_per_band", 0))
    probes: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        ids = probes.setdefault(f"{r.survey}|{r.band}", [])
        if len(ids) < n_probe:
            ids.append(i)
    first = sorted(i for ids in probes.values() for i in ids)
    done = dict(zip(first, _calibrate_jobs([jobs[i] for i in first], a.workers, 1)))
    dead = {
        k: done[ids[0]][1]
        for k, ids in probes.items()
        if ids and all(done[i][1] is not None for i in ids)
    }
    if dead:
        raise SystemExit(
            "every probe coadd failed calibration in "
            + "; ".join(f"{k} ({err})" for k, err in sorted(dead.items()))
        )
    print(f"calibrate: {len(first)} probe coadds done in {time.time() - t0:.0f} s")
    rest = [i for i in range(len(recs)) if i not in done]
    done.update(zip(rest, _calibrate_jobs([jobs[i] for i in rest], a.workers, 4)))
    res = [done[i] for i in range(len(recs))]
    ok = [r for r, err in res if err is None]
    failed = [
        {"name": r.name, "image_path": r.image_path, "error": err}
        for r, err in res
        if err is not None
    ]
    ok, no_psf, psf_filled = fill_missing_psf(ok)
    failed += [
        {"name": r.name, "image_path": r.image_path, "error": err} for r, err in no_psf
    ]
    by: dict[str, dict[str, Any]] = {}
    for r in ok:
        c = r.calib
        b = by.setdefault(
            f"{r.survey}|{r.band}",
            {
                "n": 0,
                "zp": [],
                "noise": [],
                "wscale": [],
                "psf_r50": set(),
                "src": set(),
            },
        )
        b["n"] += 1
        b["zp"].append(c["zero_point"])
        b["noise"].append(c["noise_scale_njy"])
        b["wscale"].append(c["weight_scale"])
        b["psf_r50"].add(round(c["psf_r50_arcsec"], 3))
        b["src"].add(c["zero_point_source"].split("[")[0])
    summary = {
        k: {
            "n": v["n"],
            "zero_point_min_max": [min(v["zp"]), max(v["zp"])],
            "zero_point_sources": sorted(v["src"]),
            "noise_nJy_median": float(np.median(v["noise"])),
            "weight_scale_min_max": [min(v["wscale"]), max(v["wscale"])],
            "psf_r50_arcsec": sorted(v["psf_r50"])[:8],
        }
        for k, v in sorted(by.items())
    }
    rep = {
        "n_records": len(recs),
        "n_ok": len(ok),
        "n_failed": len(failed),
        "seconds": round(time.time() - t0, 1),
        "psf_from_band_median": psf_filled,
        "by_band": summary,
        "grid_alignment_arcsec": grid_alignment(ok),
        "failed": failed,
    }
    out = Path(a.out)
    write_region(out, region, ok)
    rp = out.with_suffix(".calibrate_report.json")
    rp.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "failed"}, indent=1))
    for f in failed[:20]:
        print(f"FAILED {f['name']}: {f['error']}")
    if len(failed) > a.max_failed_frac * len(recs):
        raise SystemExit(
            f"{len(failed)} of {len(recs)} coadds failed calibration (see {rp})"
        )
    tol = a.max_grid_offset
    bad = {k: v for k, v in rep["grid_alignment_arcsec"].items() if v > tol}
    if bad:
        raise SystemExit(f"tiles off the HSC grid by more than {tol} arcsec: {bad}")
    return rep


def variance_slopes(
    views: list, rng: np.random.Generator, per_band: int = 2, blocks: int = 2
) -> dict[str, float]:
    """Per band (`instrument_band`), the median slope at which the variance planes follow
    their images' noise (`variance_tracking`; 0 for model-based planes), from `blocks`
    random 512-pixel blocks of up to `per_band` views. Negative or unmeasured slopes give 0."""
    from ssl_coadds import variance_tracking
    from ssl_embed import band_key

    by: dict[str, list] = {}
    for v in views:
        by.setdefault(band_key(v), []).append(v)
    out: dict[str, float] = {}
    for k, vs in sorted(by.items()):
        sl = []
        for i in rng.choice(len(vs), size=min(per_band, len(vs)), replace=False):
            v = vs[int(i)]
            for _ in range(blocks):
                b = min(512, v.H, v.W)
                y0 = int(rng.integers(0, v.H - b + 1))
                x0 = int(rng.integers(0, v.W - b + 1))
                t = variance_tracking(*v.read_box(y0, y0 + b, x0, x0 + b))
                if math.isfinite(t["slope"]):
                    sl.append(t["slope"])
        out[k] = max(float(np.median(sl)), 0.0) if sl else 0.0
    return out


def cmd_variance_audit(a: argparse.Namespace) -> dict[str, Any]:
    """Does a survey's variance plane follow its own image's noise (`variance_tracking`)?
    Random blocks of a few calibrated coadds per band; read only. The bias it implies for
    a fit weighted by 1 / variance is reported per pixel and per PSF-sized aperture."""
    from ssl_coadds import variance_tracking

    region, recs = load_region(a.manifest)
    ra0, dec0 = float(region["ra0_deg"]), float(region["dec0_deg"])
    rng = np.random.default_rng(a.seed)
    by: dict[str, list[CoaddRecord]] = {}
    for r in recs:
        if r.survey == a.survey:
            by.setdefault(r.band, []).append(r)
    if not by:
        raise SystemExit(f"no {a.survey} coadd in {a.manifest}")
    out: dict[str, Any] = {"survey": a.survey, "bands": {}}
    for band, rs in sorted(by.items()):
        rows = []
        for i in rng.choice(len(rs), size=min(a.per_band, len(rs)), replace=False):
            v = coadd_view(rs[int(i)], ra0_deg=ra0, dec0_deg=dec0)
            for _ in range(a.blocks):
                y0 = int(rng.integers(0, max(v.H - a.block, 1)))
                x0 = int(rng.integers(0, max(v.W - a.block, 1)))
                y, ok, var = v.read_box(y0, y0 + a.block, x0, x0 + a.block)
                t = variance_tracking(y, ok, var)
                if t["n"] >= 100:
                    rows.append(t)
        if not rows:
            out["bands"][band] = {"n_blocks": 0}
            continue
        med = {k: float(np.median([t[k] for t in rows])) for k in rows[0] if k != "n"}
        n_ap = a.aperture_pixels
        out["bands"][band] = {
            "n_blocks": len(rows),
            **{f"median_{k}": val for k, val in med.items()},
            # A coherent per-pixel bias against aperture noise over n_ap pixels.
            "aperture_bias_over_sigma": med["bias_over_sigma"] * math.sqrt(n_ap),
            "aperture_pixels": n_ap,
        }
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def cmd_describe(a: argparse.Namespace) -> list[dict[str, Any]]:
    keys = (
        "BUNIT",
        "MAGZERO",
        "MAGZP",
        "PHOTZP",
        "ZP",
        "FLUXMAG0",
        "CTYPE1",
        "CTYPE2",
        "CD1_1",
        "CD1_2",
        "CD2_1",
        "CD2_2",
        "CDELT1",
        "CDELT2",
        "CRVAL1",
        "CRVAL2",
        "NAXIS1",
        "NAXIS2",
        "EXPTIME",
        "SEEING",
        "FILTER",
        "TRACT",
        "PATCH",
    )
    out = []
    for path in a.files:
        hdus = describe_fits(path)
        for h in hdus:
            hdr = _header(path, h["hdu"])
            h["cards"] = {k: hdr[k] for k in keys if k in hdr}
        out.append({"path": path, "hdus": hdus})
    print(json.dumps(out, indent=1, default=str))
    return out


def _deg2(areas: dict[str, list[float]]) -> dict[str, list[float]]:
    return {w: [float(f"{x / 3600.0**2:.3g}") for x in v] for w, v in areas.items()}


class _ReadLogged:
    """A sampler that prints its process's read counters at most every `seconds` (training
    samples in worker processes, whose counters the main process does not see)."""

    def __init__(self, sampler, seconds: float) -> None:
        self.sampler, self.seconds = sampler, float(seconds)
        self.last = time.perf_counter()

    def sample_batch(self, bs: int):
        b = self.sampler.sample_batch(bs)
        if self.seconds > 0 and time.perf_counter() - self.last >= self.seconds:
            self.last = time.perf_counter()
            print(
                f"sampler {os.getpid()}: {format_read_stats(read_stats())}", flush=True
            )
        return b

    def __getattr__(self, k: str) -> Any:
        return getattr(self.sampler, k)


def _drop_page_cache(path: str) -> None:
    """Asks the kernel to forget the cached pages of `path` (clean pages only), so the next
    read of it comes from its storage, as a first read in a job would."""
    if not hasattr(os, "posix_fadvise"):
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _time_blocks(path: str, hdu: int, boxes: list[tuple[int, int, int, int]]):
    """(open seconds, read seconds, bytes) of reading `boxes` (y0, y1, x0, x1) of one HDU
    with a fresh torchfits subset reader."""
    import torchfits

    _drop_page_cache(path)
    t0 = time.perf_counter()
    r = torchfits.open_subset_reader(path, hdu)
    t1 = time.perf_counter()
    n = 0
    try:
        for y0, y1, x0, x1 in boxes:
            n += r.read_subset(x0, y0, x1, y1).numel() * 4
    finally:
        r.close()
    return t1 - t0, time.perf_counter() - t1, n


def cmd_read_profile(a: argparse.Namespace) -> dict[str, Any]:
    """Where reading time goes, per survey and band: the seconds to read the pixel blocks
    (the sources' own block layout) of a `--box`-pixel window at random places, from the
    file in place and from a local copy (the stage cache for staged files, else a
    temporary copy under `--tmp-dir`), with the copy's throughput. Each read starts with
    the file's pages dropped from the page cache. Vault files are left out (their copies
    are timed when fetched). Diagnostic only: it changes no record."""
    region, recs = load_region(a.manifest)
    rng = np.random.default_rng(a.seed)
    groups: dict[tuple[str, str], list[CoaddRecord]] = {}
    for r in recs:
        if not r.image_path.startswith("vos:"):
            groups.setdefault((r.survey, r.band), []).append(r)
    if a.surveys:
        keep = set(a.surveys.split(","))
        groups = {k: v for k, v in groups.items() if k[0] in keep}
    tmp = Path(tempfile.mkdtemp(prefix="read_profile_", dir=a.tmp_dir or None))
    ra0, dec0 = float(region["ra0_deg"]), float(region["dec0_deg"])
    rows: list[dict[str, Any]] = []
    try:
        for (survey, band), rs in sorted(groups.items()):
            for _ in range(a.windows):
                rec = rs[int(rng.integers(len(rs)))]
                src = FitsCoaddSource(rec, ra0_deg=ra0, dec0_deg=dec0)
                (H, W), (bh, bw) = src.shape, src.block_hw
                n = min(a.box, H, W)
                y0 = int(rng.integers(0, H - n + 1))
                x0 = int(rng.integers(0, W - n + 1))
                boxes = [
                    (by * bh, min(by * bh + bh, H), bx * bw, min(bx * bw + bw, W))
                    for by in range(y0 // bh, (y0 + n - 1) // bh + 1)
                    for bx in range(x0 // bw, (x0 + n - 1) // bw + 1)
                ]
                row: dict[str, Any] = {
                    "survey": survey,
                    "band": band,
                    "name": rec.name,
                    "block_hw": [bh, bw],
                    "shape": [H, W],
                    "n_blocks": len(boxes),
                    "inplace_open_s": 0.0,
                    "inplace_read_s": 0.0,
                    "local_open_s": 0.0,
                    "local_read_s": 0.0,
                    "copy_s": 0.0,
                    "copy_bytes": 0,
                    "mb": 0.0,
                    "copies": [],
                }
                planes = [p for p in (src._img, src._noise, src._mask) if p is not None]
                temps: list[Path] = []
                for path, hdu in planes:
                    i = hdu_index(path, hdu)
                    o, t, nb = _time_blocks(path, i, boxes)
                    row["inplace_open_s"] += o
                    row["inplace_read_s"] += t
                    row["mb"] += nb / 2**20
                    if STAGE.covers(path):
                        before = STAGE.n_fetched
                        t0 = time.perf_counter()
                        local = STAGE.local(path)
                        dt = time.perf_counter() - t0
                        kind = "staged" if STAGE.n_fetched > before else "stage cache"
                    else:
                        local = str(tmp / f"{len(temps)}_{Path(path).name}")
                        if not Path(local).exists():
                            t0 = time.perf_counter()
                            shutil.copyfile(path, local)
                            with open(local, "rb+") as f:
                                os.fsync(f.fileno())
                            dt = time.perf_counter() - t0
                            temps.append(Path(local))
                        else:
                            dt = 0.0
                        kind = "temporary"
                    if dt > 0 and kind != "stage cache":
                        row["copy_s"] += dt
                        row["copy_bytes"] += os.path.getsize(local)
                    row["copies"].append(kind)
                    o, t, _ = _time_blocks(local, i, boxes)
                    row["local_open_s"] += o
                    row["local_read_s"] += t
                for f in temps:
                    f.unlink(missing_ok=True)
                rows.append(row)
                heartbeat()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    summary: dict[str, Any] = {}
    for (survey, band), _ in sorted(groups.items()):
        rr = [r for r in rows if r["survey"] == survey and r["band"] == band]
        cs = sum(r["copy_s"] for r in rr)
        cb = sum(r["copy_bytes"] for r in rr)
        med = {
            k: float(np.median([r[k] for r in rr]))
            for k in ("inplace_read_s", "inplace_open_s", "local_read_s", "mb")
        }
        summary[f"{survey}:{band}"] = {
            **med,
            "inplace_read_p90_s": float(
                np.percentile([r["inplace_read_s"] for r in rr], 90)
            ),
            "copy_mb_per_s": cb / 2**20 / cs if cs > 0 else None,
            "block_hw": rr[0]["block_hw"],
            "n_windows": len(rr),
        }
        m = summary[f"{survey}:{band}"]
        rate = f"{m['copy_mb_per_s']:.0f} MB/s" if m["copy_mb_per_s"] else "none"
        print(
            f"read profile {survey} {band}: blocks {m['block_hw'][0]}x{m['block_hw'][1]},"
            f" {m['mb']:.1f} MB per window; in place {m['inplace_read_s']:.2f} s"
            f" (p90 {m['inplace_read_p90_s']:.2f}, open {m['inplace_open_s']:.2f}),"
            f" local copy {m['local_read_s']:.3f} s; copies at {rate}",
            flush=True,
        )
    rep = {"box": a.box, "windows": a.windows, "summary": summary, "rows": rows}
    _write_json(a.out, rep)
    return rep


def poisson_slopes(
    views: list[ExposureView],
    *,
    seed: int,
    per_band: int = 6,
    blocks: int = 4,
    block: int = 512,
    tries: int = 8,
) -> dict[str, float]:
    """Each band's source-Poisson slope b = 1/g of its variance planes (v = a + y / g), the
    median of `variance_tracking` over random blocks of `per_band` views; 0 where a plane
    does not follow its image (a smooth weight map). Views are visited in a random order
    until `per_band` have given a usable block, each with up to `tries` x `blocks` random
    positions for its `blocks` usable ones (mosaics are mostly empty outside their survey
    footprint). Read only."""
    from ssl_coadds import variance_tracking

    rng = np.random.default_rng(seed)
    by: dict[str, list[ExposureView]] = {}
    for v in views:
        by.setdefault(band_key(v), []).append(v)
    out: dict[str, float] = {}
    for key, vs in sorted(by.items()):
        slopes: list[float] = []
        n_views = n_tried = 0
        for i in rng.permutation(len(vs)):
            if n_views >= per_band:
                break
            v = vs[int(i)]
            n_tried += 1
            got = 0
            for _ in range(tries * blocks):
                if got >= blocks:
                    break
                y0 = int(rng.integers(0, max(v.H - block, 1)))
                x0 = int(rng.integers(0, max(v.W - block, 1)))
                y, ok, var = v.read_box(
                    y0, min(y0 + block, v.H), x0, min(x0 + block, v.W)
                )
                t = variance_tracking(y, ok, var)
                if t["n"] >= 100 and math.isfinite(t["slope"]):
                    slopes.append(t["slope"])
                    got += 1
            n_views += got > 0
        if not slopes:
            raise SystemExit(
                f"Poisson slope of {key}: no usable block in {n_tried} views"
                f" ({tries * blocks} positions each)"
            )
        out[key] = max(0.0, float(np.median(slopes)))
    return out


def cmd_train(a: argparse.Namespace) -> Path:
    """One model on the train cells of one field, or of several (`--extra-manifest`): each
    field keeps its own tangent plane and sampler, and windows are drawn from the fields in
    proportion to their usable area (`MixtureSampler`). The split hashes global HEALPix
    cells, so it is the same sky split in every field."""
    if getattr(a, "sigreg", 0.0) and a.objective != "latent":
        raise SystemExit("--sigreg applies to --objective latent only")
    torch.manual_seed(a.seed)
    manifests = [a.manifest, *a.extra_manifest]
    fields = []
    for m in manifests:
        reg, rs = load_region(m)
        sp = make_split(reg, a.nside, a.split_seed, a.split_fractions)
        vs = open_views(reg, rs)
        fields.append((reg, rs, sp, vs, footprint_cells(sp, vs)))
        print(f"{reg['name']}: cells per split over the footprint: {fields[-1][4]}")
    if len({f[0]["name"] for f in fields}) != len(fields):
        raise SystemExit("each --extra-manifest must be another field")
    region, recs, split, views, n_cells = fields[0]
    for need in ("train", "stop"):
        if sum(f[4][need] for f in fields) == 0:
            raise SystemExit(
                f"no {need} cell over the footprint; change --nside or the fractions"
            )
    all_views = [v for f in fields for v in f[3]]
    value_scale = dataset_value_scale(all_views)
    epoch0 = epoch_reference(all_views)
    vspec = ValueSpec(
        anchor=getattr(a, "value_anchor", "global"),
        k=float(getattr(a, "value_k", 1.0)),
        units=getattr(a, "value_units", "pixel"),
        poisson=bool(getattr(a, "value_poisson", 0)),
    )
    band_b = (
        poisson_slopes(all_views, seed=a.seed, per_band=a.poisson_views)
        if vspec.poisson
        else None
    )
    values_fit = ValueTransform.fit(vspec, all_views, band_b)
    values = None if vspec.is_default else values_fit
    print(
        f"value transform {vspec.label}: s_ref {values_fit.s_ref:.4g}; band s0 "
        + ", ".join(f"{k} {x:.3g}" for k, x in values_fit.band_s0.items())
        + (
            "; Poisson slope "
            + ", ".join(f"{k} {x:.3g}" for k, x in values_fit.band_b.items())
            if vspec.poisson
            else ""
        )
    )
    enc_from = None
    if a.encoder_from:
        # A standard decoder on a frozen encoder: the encoder (and its architecture) comes
        # from the checkpoint, which must share the sky split and value scale, so that the
        # decoder sees train cells only and the encoder's input transform.
        if a.objective != "completion":
            raise SystemExit(
                "--encoder-from trains a decoder: use --objective completion"
            )
        enc_from = torch.load(a.encoder_from, map_location="cpu", weights_only=False)
        same = {
            "nside": (enc_from["nside"], a.nside),
            "split_seed": (enc_from["split_seed"], a.split_seed),
            "split_fractions": (enc_from["split_fractions"], a.split_fractions),
            "value_scale": (enc_from["value_scale"], value_scale),
            # The encoder's input transform (older checkpoints: the original asinh).
            "values": (
                (enc_from.get("values") or {"spec": asdict(ValueSpec())})["spec"],
                asdict(vspec),
            ),
        }
        bad = {k: v for k, v in same.items() if v[0] != v[1]}
        if bad:
            raise SystemExit(f"--encoder-from {a.encoder_from} differs: {bad}")
        for k in ("encoder", "dim", "depth", "heads", "latent_side", "window", "token"):
            setattr(a, k, enc_from["model_kwargs"][k])
    task = make_task(a.holdout, a.margin, a.block_half, a.block_guard, a.objective)
    stop_task = make_task(
        a.holdout, a.margin, a.block_half, a.block_guard, "completion"
    )

    def field_sampler(
        k: int, seed: int, which: str, tsk: Task, views_k=None
    ) -> WindowSampler:
        reg, rs, sp = fields[k][:3]
        # Each worker opens its own readers.
        vs = open_views(reg, rs) if views_k is None else views_k
        b = make_builder(vs, a, value_scale, epoch0, values=values)
        local = which == "train" and a.chunk_arcsec > 0
        return WindowSampler(
            _targets(vs, a.target_bands),
            b,
            tsk,
            seed=seed,
            centre_ok=sp.centre_ok(which),
            chunk_arcsec=a.chunk_arcsec if local else None,
            per_chunk=a.per_chunk if local else 1,
            chunk_streams=getattr(a, "chunk_streams", 1) if local else 1,
        )

    # Field weights: usable area of each split, measured once here (Monte Carlo).
    areas: dict[str, list[float]] = {}
    if len(fields) > 1:
        for which, tsk in (("train", task), ("stop", stop_task)):
            areas[which] = [
                field_sampler(k, 0, which, tsk, fields[k][3]).usable_area()
                if fields[k][4][which]
                else 0.0
                for k in range(len(fields))
            ]
        print(f"usable area per field [deg2]: {_deg2(areas)}")
        for which, w in areas.items():
            if sum(w) <= 0:
                raise SystemExit(
                    f"no usable {which} window in any field; change --nside, the "
                    "fractions or --window"
                )

    def make_sampler(seed: int, which: str = "train", tsk: Task = task):
        if len(fields) == 1:
            return field_sampler(0, seed, which, tsk)
        w = areas[which]
        keep = [k for k in range(len(fields)) if w[k] > 0]
        local = which == "train" and a.chunk_arcsec > 0
        return MixtureSampler(
            [field_sampler(k, seed + 1000 * k, which, tsk) for k in keep],
            [w[k] for k in keep],
            seed=seed,
            per_chunk=a.per_chunk if local else 1,
        )

    fit = getattr(
        a, "fit_batch", ""
    )  # absent when another command builds the namespace
    if not fit:
        stop = make_sampler(a.seed + 7, "stop", stop_task)
        tune_b = make_tune_batches(stop.sample_batch, a.n_stop_batches, a.batch_size)
    cfg = TrainConfig(
        steps=a.steps,
        batch_size=a.batch_size,
        lr=a.lr,
        warmup=a.warmup,
        eval_every=a.eval_every,
        patience=a.patience,
        seed=a.seed,
        device=a.device,
        bf16=a.bf16,
        log_every=a.log_every,
        loss=getattr(a, "loss", "nll"),
        nll_beta=a.nll_beta,
        sigreg=getattr(a, "sigreg", 0.0),
        sigreg_slices=getattr(a, "sigreg_slices", 1024),
        sigreg_rows=getattr(a, "sigreg_rows", 2048),
        crps_warmup=getattr(a, "crps_warmup", 0),
    )
    a.external = "none"
    kw = model_kwargs(a, 0)
    model = build_model(kw)
    if fit:
        return _fit_batch(a, model, make_sampler(a.seed + 11), cfg)
    if enc_from is not None:
        pre = "encoder."
        model.encoder.load_state_dict(
            {
                k[len(pre) :]: v
                for k, v in enc_from["state_dict"].items()
                if k.startswith(pre)
            }
        )
    src0 = batch_source(
        lambda seed: _ReadLogged(
            make_sampler(seed), getattr(a, "read_log_seconds", 0.0)
        ),
        a.batch_size,
        a.seed,
        a.workers,
    )

    def src(bs: int):
        b = src0(bs)
        heartbeat()
        return b

    report: dict[str, Any] = {
        "split": split.describe(),
        "values": values_fit.as_dict(),
        "cells": n_cells,
        "region": region,
        "encoder_from": a.encoder_from or None,
        "fields": {
            f[0]["name"]: {
                "manifest": m,
                "cells": f[4],
                **(
                    {"usable_deg2": {w: v[k] / 3600.0**2 for w, v in areas.items()}}
                    if areas
                    else {}
                ),
            }
            for k, (m, f) in enumerate(zip(manifests, fields))
        },
    }
    if a.objective == "latent":
        obj = LatentObjective(
            model.encoder,
            TokenPredictor(
                a.dim, depth=a.dec_depth, heads=a.heads, window_arcsec=a.window
            ),
            ema=a.ema,
            ema_end=getattr(a, "ema_end", 1.0),
        )
        report["latent"] = train_latent(obj, src, cfg, tune_batches=tune_b)
        # The other encoder is saved too (`teacher_state_dict` / `student_state_dict`).
        use = getattr(a, "latent_encoder", "student")
        other = obj.teacher if use == "student" else obj.student
        model.encoder = obj.student if use == "student" else obj.teacher
        for p_ in model.encoder.parameters():
            p_.requires_grad_(True)
        report["latent"]["decoder_encoder"] = use
        dcfg = TrainConfig(**{**cfg.as_dict(), "steps": a.decoder_steps})
        report["decoder"] = train_completion(
            model, src, tune_b, dcfg, train_encoder=False
        )
    else:
        report["completion"] = train_completion(
            model,
            src,
            tune_b,
            cfg,
            train_encoder=not (a.freeze_encoder or enc_from is not None),
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "model.pt"
    torch.save(
        {
            "model_kwargs": kw,
            "state_dict": model.state_dict(),
            "value_scale": value_scale,
            "values": values_fit.as_dict(),
            "epoch0": epoch0,
            "margin": a.margin,
            "holdout": a.holdout,
            "block_half": a.block_half,
            "block_guard": a.block_guard,
            "ladder": task.ladder,
            "objective": a.objective,
            "manifest": str(a.manifest),
            "extra_manifests": [str(m) for m in a.extra_manifest],
            "nside": a.nside,
            "split_seed": a.split_seed,
            "split_fractions": a.split_fractions,
            "args": vars(a),
            **(
                {
                    f"{'teacher' if use == 'student' else 'student'}_state_dict": other.state_dict()
                }
                if a.objective == "latent"
                else {}
            ),
        },
        ck,
    )
    # Block-cache use of this process (workers keep their own caches).
    report["block_cache_main"] = BLOCKS.stats()
    # GPU memory of this process and the device's (a MIG slice's) total, to size batches.
    if torch.cuda.is_available() and str(a.device).startswith("cuda"):
        dev = torch.device(a.device)
        report["gpu_memory"] = {
            "peak_allocated_gb": torch.cuda.max_memory_allocated(dev) / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / 1e9,
            "device_total_gb": torch.cuda.get_device_properties(dev).total_memory / 1e9,
            "batch_size": a.batch_size,
        }
    rep = {
        k: (
            v
            if not isinstance(v, dict)
            else {kk: vv for kk, vv in v.items() if kk != "state"}
        )
        for k, v in report.items()
    }
    (out / "train_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"saved {ck}")
    return ck


def _fit_batch(a: argparse.Namespace, model, sampler, cfg: TrainConfig) -> Path:
    """Measured largest training batch size of this model on this GPU (see
    `ssl_train.fit_batch_size`), on windows of the train cells drawn in this process. The
    budget leaves `1 - fit_budget` of the device for allocator fragmentation and for windows
    with more tokens than the measured ones (training reports its largest padded context, to
    compare with `context_tokens` here)."""
    if a.objective != "completion" or a.encoder_from:
        raise SystemExit("--fit-batch measures the completion model from scratch")
    if not 0.0 < a.fit_budget <= 1.0:
        raise SystemExit("--fit-budget is a fraction of the device memory in (0, 1]")
    sizes = [int(x) for x in a.fit_batch.split(",") if x]
    total = torch.cuda.mem_get_info(a.device)[1] if a.device.startswith("cuda") else 0
    if not total:
        raise SystemExit("--fit-batch needs a CUDA device")
    rep = fit_batch_size(
        batch_trial(model, sampler.sample_batch, cfg, steps=a.fit_steps),
        sizes,
        a.fit_budget * total,
    )
    rep.update(
        device=torch.cuda.get_device_name(a.device),
        total_bytes=float(total),
        fit_budget=a.fit_budget,
        fit_steps=a.fit_steps,
    )
    for t in rep["trials"]:
        print(
            "batch fit:",
            {k: round(v / 1e9, 2) if k.endswith("bytes") else v for k, v in t.items()},
        )
    print(f"batch fit: chosen {rep['chosen']} of {sizes} on {rep['device']}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "batch_fit.json").write_text(json.dumps(rep, indent=1))
    if rep["chosen"] is None:
        raise SystemExit("no candidate batch size fits the GPU")
    return out / "batch_fit.json"


def _fit_identity(targets, others, split, method: str) -> dict[str, Any]:
    """What a band's cross-band fit depends on: its coadds, the other bands, the split, the
    pixel flux bound that decides which pixels are valid (fits made before it existed saw
    corrupt pixels and are refitted) and the extra variance model."""
    return {
        "targets": sorted(t.name for t in targets),
        "others": {b: sorted(v.name for v in vs) for b, vs in sorted(others.items())},
        "split": split.describe(),
        "method": method,
        "pixel_flux_limit_njy": PIXEL_FLUX_LIMIT_NJY,
        "extra_variance": EXTRA_VARIANCE_MODEL,
    }


def band_crossband_cached(
    targets: list[ExposureView],
    others: dict[str, list[ExposureView]],
    by_name: dict[str, Any],
    split,
    method: str,
    cache_dir: str | Path | None,
) -> CrossBandPatterns:
    """`band_crossband`, read from `cache_dir/fit_<band>.json` when that file was fitted on
    the same coadds, other bands, split and method, else fitted and written there (no cache
    with `cache_dir` None)."""
    band = targets[0].meta.band
    ident = json.loads(json.dumps(_fit_identity(targets, others, split, method)))
    path = None if cache_dir is None else Path(cache_dir) / f"fit_{band}.json"
    if path is not None and path.exists():
        d = json.loads(path.read_text())
        if d.get("identity") == ident:
            fit = CrossBandPatterns.from_dict(d)
            fit.provenance = {**d.get("provenance", {}), "reused": str(path)}  # type: ignore[attr-defined]
            print(f"cross-band control {band}: reused {path}", flush=True)
            return fit
        print(
            f"cross-band control {band}: {path} has other inputs, refitting", flush=True
        )
    fit = band_crossband(targets, others, by_name, split, method)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        prov = fit.provenance  # type: ignore[attr-defined]
        path.write_text(
            json.dumps(
                {**fit.as_dict(), "identity": ident, "provenance": prov}, indent=1
            )
        )
    return fit


def predict_boxes(
    targets: list[ExposureView],
    split,
    split_name: str,
    by_name: dict[str, Any],
    box_size: int,
    max_boxes: int = 0,
    seed: int = 0,
) -> tuple[dict[str, list[tuple[int, int, int, int]]], int]:
    """Boxes of the targets that hold pixels of the split's cells, by target name, and how
    many there were. With `max_boxes` > 0, a random sample of at most that many, drawn with
    `seed` among the boxes whose 16 pixel grid touches the cells (geometry only, no pixel
    read): the same boxes for every model predicted from one manifest and split, so their
    scores pair up, at a cost that does not grow with the field."""
    step = 16 if max_boxes > 0 else 1
    cand = []
    for t in targets:
        fn = split.pixel_region(t, split_name)
        for b in boxes_of(t, box_size, by_name[t.name].inner_box):
            IY, IX = np.mgrid[b[0] : b[1] : step, b[2] : b[3] : step]
            if np.asarray(fn(IY, IX), dtype=bool).any():
                cand.append((t.name, b))
    n = len(cand)
    if 0 < max_boxes < n:
        rng = np.random.default_rng(seed)
        cand = [cand[k] for k in np.sort(rng.choice(n, max_boxes, replace=False))]
    out: dict[str, list[tuple[int, int, int, int]]] = {}
    for name, b in cand:
        out.setdefault(name, []).append(b)
    return out, n


def cmd_predict(a: argparse.Namespace) -> dict[str, Any]:
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    kw = ck["model_kwargs"]
    model = build_model(kw)
    model.load_state_dict(ck["state_dict"])
    region, recs = load_region(a.manifest or ck["manifest"])
    split = make_split(region, ck["nside"], ck["split_seed"], ck["split_fractions"])
    views = open_views(region, recs)
    by_name = {r.name: r for r in recs}
    ns = argparse.Namespace(window=kw["window"], token=kw["token"])
    builder = make_builder(
        views, ns, ck["value_scale"], ck["epoch0"], values=transform_from_ckpt(ck)
    )
    stride = kw["window"] - 2.0 * ck["margin"]
    guard = ck["block_guard"] if ck["holdout"] == "block" else None
    if guard is not None:
        stride = 2.0 * ck["block_half"]
    label = a.label or Path(a.ckpt).parent.name
    out = Path(a.out)
    rep: dict[str, Any] = {
        "split": split.describe(),
        "split_name": a.split,
        "files": {},
    }
    t_sel = time.perf_counter()
    max_boxes = getattr(a, "max_boxes", 0)
    chosen, n_cand = predict_boxes(
        _targets(views, a.target_bands),
        split,
        a.split,
        by_name,
        a.box_size,
        max_boxes,
        getattr(a, "box_seed", 0),
    )
    rep["boxes"] = {
        "n_candidates": n_cand,
        "n_selected": sum(len(v) for v in chosen.values()),
        "max_boxes": max_boxes,
        "seed": getattr(a, "box_seed", 0),
        "seconds": time.perf_counter() - t_sel,
    }
    print(
        f"predict: {rep['boxes']['n_selected']} of {n_cand} boxes with {a.split} cells "
        f"in {len(chosen)} coadds ({rep['boxes']['seconds']:.0f} s)",
        flush=True,
    )
    band_fits: dict[str, CrossBandPatterns] = {}
    band_block_fits: dict[str, Any] = {}
    for t in _targets(views, a.target_bands):
        if t.name not in chosen:
            continue
        region_fn = split.pixel_region(t, a.split)
        others: dict[str, list[ExposureView]] = {}
        for v in views:
            if v.meta.band != t.meta.band:
                others.setdefault(v.meta.band, []).append(v)
        fit = None
        if a.control and others:
            band = t.meta.band
            if band not in band_fits:
                same = [v for v in views if v.meta.band == band]
                band_fits[band] = band_crossband_cached(
                    same,
                    others,
                    by_name,
                    split,
                    a.control,
                    out / f"crossband_{a.control}",
                )
                rep.setdefault("controls", {})[band] = {
                    **band_fits[band].as_dict(),
                    **band_fits[band].provenance,  # type: ignore[attr-defined]
                }
            fit = band_fits[band]
        kfit = None
        if guard is not None and a.block_control:
            # Block holdout: the cross-band model (if any) plus kriging of the band's own
            # residual from a ring around each block, fitted on train cells.
            kfit = block_control_fit(
                t,
                views,
                others,
                by_name,
                split,
                a.box_size,
                block_half_arcsec=ck["block_half"],
                guard_arcsec=guard,
                ring_arcsec=a.ring,
                crossband=fit,
                cache=band_block_fits,
            )
            rep.setdefault("block_controls", {})[t.name] = kfit.as_dict()
        for box in chosen[t.name]:
            if max_boxes > 0:  # chosen on a 16 pixel grid: confirm a pixel of the cells
                IY, IX = np.mgrid[box[0] : box[1], box[2] : box[3]]
                if not region_fn(IY, IX).any():
                    continue
            key = f"{t.name}__{box[0]}_{box[2]}"
            t0 = time.perf_counter()
            _sync(a.device)
            pred = predict_exposure(
                model,
                t,
                builder,
                stride_arcsec=stride,
                ladder=ck["ladder"],
                region=region_fn,
                batch_size=a.batch_size,
                device=a.device,
                block_guard_arcsec=guard,
                box=box,
                max_pairs=getattr(a, "max_pairs", 0.0) or None,
            )
            _sync(a.device)
            t_pred = time.perf_counter() - t0
            prov = {
                "method": label,
                "ckpt": str(a.ckpt),
                "view": t.name,
                "band": t.meta.band,
                "box": list(box),
                "split": a.split,
                "holdout": ck["holdout"],
                "stride_arcsec": stride,
            }
            write_prediction_npz(out / label / f"{key}.npz", pred, provenance=prov)
            info = {
                "seconds": time.perf_counter() - t0,
                "n_valid": int(pred.valid.sum()),
                "n_tiles": pred.n_tiles,
                "n_tiles_without_context": pred.n_tiles_without_context,
                "pix_arcsec": float(t.pix_scale_arcsec),
                "device": a.device,
                "predict_seconds": t_pred,
                **pred.timing,
            }
            if fit is not None:
                co = crossband_control(t, others, fit, box=box, region=region_fn)
                write_prediction_npz(
                    out / f"crossband_{fit.method}" / f"{key}.npz",
                    co,
                    provenance={
                        **prov,
                        "method": f"crossband_{fit.method}",
                        **fit.as_dict(),
                    },
                )
                info["control_valid"] = int(co.valid.sum())
            if kfit is not None:
                kb = block_control(
                    t, others, kfit, stride_arcsec=stride, box=box, region=region_fn
                )
                write_prediction_npz(
                    out / "blockkrig" / f"{key}.npz",
                    kb,
                    provenance={**prov, "method": "blockkrig", **kfit.as_dict()},
                )
                info["block_control_valid"] = int(kb.valid.sum())
            info["total_seconds"] = time.perf_counter() - t0
            rep["files"][key] = info
            print(
                f"predict {key}: {pred.n_tiles} tiles, build {info['build_seconds']:.1f} s, "
                f"model {info['model_seconds']:.1f} s, box {info['total_seconds']:.1f} s; "
                f"valid pixels: model {info['n_valid']}"
                + (
                    f", control {info['control_valid']}"
                    if "control_valid" in info
                    else ""
                )
                + (
                    f", {info['n_oom_splits']} OOM splits"
                    if info["n_oom_splits"]
                    else ""
                ),
                flush=True,
            )
    rep["reads"] = read_stats()
    print(f"predict: {format_read_stats(rep['reads'])}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"predict_report_{label}.json").write_text(
        json.dumps(rep, indent=1, default=str)
    )
    return rep


def cmd_control(a: argparse.Namespace) -> dict[str, Any]:
    """The cross-band control alone, on the boxes and split of the predictions in
    `pred_dir/like` (same keys, so `score` pairs them), written to
    `pred_dir/crossband_<method>/`: a control fixed after a run is rescored without
    predicting the models again. Fits are read from or written to `crossband_<method>/`
    (`band_crossband_cached`), refitted when their inputs differ."""
    region, recs = load_region(a.manifest)
    split = make_split(region, a.nside, a.split_seed, a.split_fractions)
    views = open_views(region, recs)
    by_view = {v.name: v for v in views}
    by_name = {r.name: r for r in recs}
    pdir = Path(a.pred_dir)
    files = sorted((pdir / a.like).glob("*.npz"))
    if not files:
        raise SystemExit(f"no predictions in {pdir / a.like}")
    out = pdir / f"crossband_{a.control}"
    rep: dict[str, Any] = {"like": a.like, "files": {}, "controls": {}}
    fits: dict[str, CrossBandPatterns] = {}
    for f in files:
        with np.load(f) as z:
            prov = json.loads(str(z["provenance"]))
        if prov.get("split") != a.split:
            raise SystemExit(
                f"{f}: predicted on split {prov.get('split')}, not {a.split}"
            )
        t = by_view[prov["view"]]
        others: dict[str, list[ExposureView]] = {}
        for v in views:
            if v.meta.band != t.meta.band:
                others.setdefault(v.meta.band, []).append(v)
        band = t.meta.band
        if band not in fits:
            same = [v for v in views if v.meta.band == band]
            fits[band] = band_crossband_cached(
                same, others, by_name, split, a.control, out
            )
            rep["controls"][band] = {
                **fits[band].as_dict(),
                **fits[band].provenance,  # type: ignore[attr-defined]
            }
        fit = fits[band]
        t0 = time.perf_counter()
        box = tuple(int(b) for b in prov["box"])
        co = crossband_control(
            t, others, fit, box=box, region=split.pixel_region(t, a.split)
        )
        keep = {
            k: prov[k] for k in ("view", "band", "box", "split", "holdout") if k in prov
        }
        write_prediction_npz(
            out / f.name,
            co,
            provenance={**keep, "method": f"crossband_{fit.method}", **fit.as_dict()},
        )
        rep["files"][f.stem] = {
            "control_valid": int(co.valid.sum()),
            "seconds": time.perf_counter() - t0,
        }
        print(
            f"control {f.stem}: {int(co.valid.sum())} valid pixels "
            f"({rep['files'][f.stem]['seconds']:.1f} s)",
            flush=True,
        )
    rep["reads"] = read_stats()
    (pdir / f"control_report_{a.control}.json").write_text(
        json.dumps(rep, indent=1, default=str)
    )
    return rep


def cmd_score(a: argparse.Namespace) -> dict[str, Any]:
    """Every method on the pixels all of them predicted, one datum per (file, sky cell); the
    bootstrap unit is the sky cell, shared by all bands of that cell. With `--seed-group
    NAME=m1,m2,...` (the same model trained with different seeds), each SNR class also gets
    the Protocol v2 seed-range verdict of NAME against the reference."""
    from score_v2 import (
        ExposureDatum,
        MethodPrediction,
        score_exposures,
        summarize_seeds,
    )

    region, recs = load_region(a.manifest)
    split = make_split(region, a.nside, a.split_seed, a.split_fractions)
    views = {v.name: v for v in open_views(region, recs)}
    pdir = Path(a.pred_dir)
    methods = [m for m in a.methods.split(",") if m]
    if a.reference not in methods:
        raise SystemExit(f"--reference {a.reference} must be one of --methods")
    groups: dict[str, list[str]] = {}
    for g in a.seed_group:
        name, _, members = g.partition("=")
        groups[name] = [m for m in members.split(",") if m]
        bad = [m for m in groups[name] if m not in methods or m == a.reference]
        if not name or not groups[name] or bad:
            raise SystemExit(f"--seed-group {g}: members must be scored, non-reference")
    keys = sorted(
        set.intersection(*[{p.stem for p in (pdir / m).glob("*.npz")} for m in methods])
    )
    data, preds = [], {m: {} for m in methods}
    spec = None
    if a.spectrum:
        from ssl_spectra import SpectrumAccumulator

        spec = SpectrumAccumulator(methods)
    for key in keys:
        files = {m: np.load(pdir / m / f"{key}.npz") for m in methods}
        prov = json.loads(str(files[a.reference]["provenance"]))
        if prov.get("split") != a.split:
            raise SystemExit(
                f"{key}: predicted on split {prov.get('split')}, not {a.split}"
            )
        v = views[prov["view"]]
        y0, x0 = int(files[a.reference]["y0"]), int(files[a.reference]["x0"])
        h, w = files[a.reference]["mean"].shape
        y, ok, var0 = v.read_box(y0, y0 + h, x0, x0 + w)
        IY, IX = np.mgrid[y0 : y0 + h, x0 : x0 + w]
        cells = split.cells_of_offsets(v.pix_to_sky(IY.ravel(), IX.ravel())).reshape(
            h, w
        )
        ok = ok & np.isin(
            split.split_index_of_cells(cells), [split.names.index(a.split)]
        )
        for m in methods:
            ok &= np.asarray(files[m]["valid"], dtype=bool)
        if spec is not None:
            spec.add(
                y,
                var0,
                ok,
                {m: np.asarray(files[m]["mean"]) for m in methods},
                v.pix_scale_arcsec,
            )
        ref = files[a.reference]
        for c in np.unique(cells[ok]):
            sel = ok & (cells == c)
            name = f"{key}@{c}"
            data.append(
                ExposureDatum(
                    name=name,
                    unit_id=f"cell{int(c)}",
                    unit_kind="sky_cell",
                    instrument=v.meta.instrument,
                    band=v.meta.band,
                    data_kind="gaussian_image",
                    data=y[sel],
                    valid=np.ones(int(sel.sum()), dtype=bool),
                    ref_model=ref["mean"][sel],
                    ref_sigma=np.sqrt(var0[sel]),
                )
            )
            for m in methods:
                preds[m][name] = MethodPrediction(
                    mean=files[m]["mean"][sel], var=files[m]["var"][sel]
                )
    rep = score_exposures(
        data, preds, reference_method=a.reference, n_boot=a.n_boot, seed=a.seed
    )
    rep["split"] = {"name": a.split, **split.describe()}
    rep["n_files"] = len(keys)
    # A second proper score on the same pixels, classes and units: reported, never gated.
    from ssl_crps import crps_by_class

    rep["crps"] = crps_by_class(
        data, preds, reference_method=a.reference, n_boot=a.n_boot, seed=a.seed
    )
    if a.common_variance:
        # Every method's mean under the data's own variance plane: the accuracy of the mean
        # alone, which no method can improve by its predictive variance.
        cv = score_exposures(
            data,
            {
                m: {k: MethodPrediction(mean=p.mean) for k, p in d.items()}
                for m, d in preds.items()
            },
            reference_method=a.reference,
            n_boot=a.n_boot,
            seed=a.seed,
        )
        rep["common_variance"] = {
            "variance": "the data variance plane, for every method",
            "classes_rare_quarantined": cv["classes_rare_quarantined"],
        }
    if groups:
        rep["seed_range"] = {}
        for name, members in groups.items():
            res: dict[str, Any] = {"members": members}
            for cls, c in rep["classes_rare_quarantined"].items():
                ms = c.get("methods", {})
                if not ms:
                    continue

                def lpd(m: str) -> float:
                    return float(ms[m]["mean_lpd_nats_per_datum"]["value"])

                if len(members) < 2:
                    res[cls] = {"verdict": "one seed: no claim"}
                    continue
                res[cls] = summarize_seeds(
                    [{name: lpd(m), a.reference: lpd(a.reference)} for m in members],
                    baseline=a.reference,
                )
            rep["seed_range"][name] = res
    if spec is not None:
        rep["residual_spectrum"] = spec.report(
            a.reference, n_boot=a.n_boot, seed=a.seed
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "score_report.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def load_checkpoint(path: str, *, random_init: bool = False, seed: int = 0):
    """(checkpoint dict, model). With `random_init` the weights stay untrained (seeded):
    the untrained control of the embedding probes."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if random_init:
        torch.manual_seed(seed)
    model = build_model(ck["model_kwargs"])
    if not random_init:
        model.load_state_dict(ck["state_dict"])
    return ck, model


def cmd_embed(a: argparse.Namespace) -> Path:
    """Frozen features at catalogue positions or on a grid of one split, with per-band
    aperture fluxes at the same positions (see `ssl_embed`)."""
    from ssl_embed import (
        aperture_fluxes,
        band_order,
        embed_external,
        embed_positions,
        grid_positions,
        table_positions,
        write_embedding,
    )

    ck, model = load_checkpoint(a.ckpt, random_init=a.random_init, seed=a.seed)
    kw = ck["model_kwargs"]
    region, recs = load_region(a.manifest or ck["manifest"])
    split = make_split(region, ck["nside"], ck["split_seed"], ck["split_fractions"])
    views = open_views(region, recs)
    ra0, dec0 = float(region["ra0_deg"]), float(region["dec0_deg"])
    if a.positions:
        pos = table_positions(
            a.positions,
            ra0,
            dec0,
            ra_col=a.ra_col,
            dec_col=a.dec_col,
            id_col=a.id_col or None,
            keep_cols=_keep_cols(a.positions, a.keep_cols, a.hdu),
            hdu=a.hdu,
        )
        pos = _select_rows(pos, split, a)
    elif a.grid_split:
        if (
            {"untouched", "all"} & set(a.grid_split.split(","))
        ) and not a.allow_untouched:
            raise SystemExit(
                "the untouched cells are sealed; pass --allow-untouched to embed them"
            )
        pos = grid_positions(
            views,
            split,
            a.grid_split,
            a.grid_step,
            ra0,
            dec0,
            jitter=bool(a.grid_jitter),
            seed=a.seed,
        )
    else:
        raise SystemExit("give --positions or --grid-split")
    if a.limit:
        pos = pos.subset(np.arange(len(pos)) < a.limit)
    if a.sample and len(pos) > a.sample:
        # A random subset (by --seed, so the ssl, random-init and external embeddings of one
        # table keep the same rows), spread over the sky unlike the first rows of a table.
        keep = np.zeros(len(pos), dtype=bool)
        keep[
            np.random.default_rng(a.seed).choice(len(pos), a.sample, replace=False)
        ] = True
        pos = pos.subset(keep)
    print(f"{len(pos)} positions")
    bands = band_order(views)
    ns = argparse.Namespace(window=kw["window"], token=kw["token"])
    t0 = time.perf_counter()
    arrays: dict[str, Any] = {}
    report: dict[str, Any] = {}
    if a.external:
        from ssl_models import ExternalTokenizer, load_external_backbone

        bb, patch, d = load_external_backbone(a.external, a.device)
        tok = ExternalTokenizer(bb, patch=patch, d=d, device=a.device)
        builder = make_builder(
            views,
            ns,
            ck["value_scale"],
            ck["epoch0"],
            tok,
            values=transform_from_ckpt(ck),
        )
        arrays.update(embed_external(builder, pos.r, bands, log_every=a.log_every))
        method = f"ext:{a.external}"
    else:
        builder = make_builder(
            views, ns, ck["value_scale"], ck["epoch0"], values=transform_from_ckpt(ck)
        )
        radii = [float(x) for x in a.ap_radii.split(",") if x]
        workers = int(getattr(a, "workers", 0) or 0)

        def apertures(r: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
            ap = aperture_fluxes(views, r, radii, bands)
            return {k: ap[k] for k in ("ap_flux", "ap_err", "ap_frac")}, {
                k: ap[k] for k in ("ap_radii", "bands")
            }

        arrays.update(
            embed_positions(
                model.encoder,
                builder,
                pos.r,
                batch_size=a.batch_size,
                device=a.device,
                drop_bands=[b for b in a.drop_bands.split(",") if b],
                pools=[p for p in a.pools.split(",") if p],
                log_every=a.log_every,
                max_pairs=getattr(a, "max_pairs", 0.0) or None,
                log_seconds=getattr(a, "log_seconds", 0.0),
                workers=workers,
                chunk=int(getattr(a, "chunk", 32) or 32),
                extra=apertures if workers > 0 and radii else None,
                report=report,
            )
        )
        method = "random_init" if a.random_init else "ssl"
    radii = [float(x) for x in a.ap_radii.split(",") if x]
    if radii and "ap_flux" not in arrays:
        arrays.update(aperture_fluxes(views, pos.r, radii, bands))
    elif not radii:
        arrays["bands"] = np.asarray(bands)
    prov = {
        "method": method,
        "ckpt": str(a.ckpt),
        "manifest": a.manifest or ck["manifest"],
        "region": region,
        "positions": a.positions or f"grid:{a.grid_split}:{a.grid_step}",
        "drop_bands": a.drop_bands,
        "seconds": time.perf_counter() - t0,
        "reads": report.pop("reads", None) or read_stats(),
        "embedding": report,
        "model_kwargs": kw,
    }
    p = write_embedding(a.out, pos, split, arrays, prov)
    print(f"saved {p} ({int(arrays['valid'].sum())} valid)")
    return p


def _select_rows(pos: Any, split: Any, a: argparse.Namespace) -> Any:
    """The table rows to embed: those in the `--splits` cells (default: all but the sealed
    untouched cells) and meeting every `--where`; the windows of the others are never
    read."""
    from ssl_probe import parse_where

    names = list(split.names)
    want = [s for s in a.splits.split(",") if s] or [
        n for n in names if n != "untouched"
    ]
    bad = set(want) - set(names)
    if bad:
        raise SystemExit(f"--splits: unknown {sorted(bad)} (splits {names})")
    if "untouched" in want and not a.allow_untouched:
        raise SystemExit(
            "the untouched cells are sealed; pass --allow-untouched to embed them"
        )
    sidx = np.full(len(pos), -1, np.int64)
    ok = np.all(np.isfinite(pos.r), axis=1)
    if ok.any():
        sidx[ok] = split.split_index_of_cells(split.cells_of_offsets(pos.r[ok]))
    keep = np.isin(sidx, [names.index(s) for s in want])
    if a.where:
        keep &= parse_where(list(a.where), pos.columns)
    print(
        f"{int(keep.sum())} of {len(pos)} rows in the {','.join(want)} cells"
        + (f" with {' and '.join(a.where)}" if a.where else "")
    )
    return pos.subset(keep)


def _embeddings(specs: list[str], ap_bands: str = "") -> dict[str, dict[str, Any]]:
    """Embeddings by name; `ap_bands` (comma-separated) limits their aperture features."""
    from ssl_embed import load_embedding
    from ssl_probe import restrict_ap_bands

    out = {}
    for s in specs:
        name, _, path = s.partition("=")
        if not name or not path:
            raise SystemExit(f"--embed takes name=path, got {s!r}")
        out[name] = load_embedding(path)
        if ap_bands:
            restrict_ap_bands(out[name], [b for b in ap_bands.split(",") if b])
    return out


def _write_json(path: str, rep: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, indent=1, default=str))
    print(f"wrote {p}")


def _check_probe_splits(a: argparse.Namespace) -> None:
    if a.fit_split == a.score_split:
        raise SystemExit("fit and score splits must differ")
    if "untouched" in (a.fit_split, a.score_split) and not a.allow_untouched:
        raise SystemExit(
            "the untouched cells are sealed; pass --allow-untouched only for the final score"
        )


def cmd_specz(a: argparse.Namespace) -> dict[str, Any]:
    """Spectroscopic redshifts on the region's coadds from HATS catalogues (zensus), for
    `embed --positions` (see `ssl_specz`). Run at the probe step: labels stay out of
    training."""
    from ssl_specz import extract_specz, write_specz

    region, recs = load_region(a.manifest)
    views = open_views(region, recs)
    cats = []
    for spec in a.hats:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit(f"--hats takes NAME=PATH, got {spec!r}")
        cats.append((name, path))
    cols, rep = extract_specz(
        cats,
        views,
        float(region["ra0_deg"]),
        float(region["dec0_deg"]),
        [c for c in a.columns.split(",") if c],
    )
    for n, c in rep["catalogues"].items():
        print(
            f"{n}: {c['rows_on_coadds']} of {c['rows_read']} rows read "
            f"({c['partitions_read']} of {c['partitions']} partitions) on the coadds; "
            f"ra/dec {c['ra_col']}/{c['dec_col']}; schema {c['schema']}"
        )
    if a.photoz:
        from ssl_specz import match_photoz, parse_photoz

        pz, rep["photoz"] = match_photoz(
            cols["ra"],
            cols["dec"],
            [parse_photoz(x) for x in a.photoz],
            float(region["ra0_deg"]),
            float(region["dec0_deg"]),
            radius_arcsec=a.match_arcsec,
        )
        cols.update(pz)
        for n, c in rep["photoz"]["catalogues"].items():
            print(
                f"photo-z {n} ({c['z']}): {c['matched']} of {len(cols['ra'])} matched "
                f'within {a.match_arcsec}" (chance rate {c["chance_frac"]:.3g} from '
                f"shifted positions), {c['valid_z']} valid, separations q50/q90/q99 "
                f"{c['sep_arcsec_q50_q90_q99']}"
            )
    out = write_specz(cols, a.out)
    rep["out"] = str(out)
    rep["rows"] = int(len(cols["ra"]))
    Path(str(out) + ".json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"wrote {out} ({rep['rows']} rows)")
    return rep


def _keep_cols(path: str, spec: str, hdu: int) -> list[str]:
    """`--keep-cols` names, with shell-style patterns (`pz_*`) expanded against the table's
    columns (a pattern may match none)."""
    import fnmatch

    keep = [c for c in spec.split(",") if c]
    if not any(any(ch in c for ch in "*?[") for c in keep):
        return keep
    from ssl_specz import table_columns

    have = table_columns(path, hdu)
    out: list[str] = []
    for c in keep:
        out += fnmatch.filter(have, c) if any(ch in c for ch in "*?[") else [c]
    return list(dict.fromkeys(out))


def cmd_specz_check(a: argparse.Namespace) -> dict[str, Any]:
    """The `specz` catalogues' columns, from one partition's schema (no rows read)."""
    from ssl_specz import hats_columns

    rep = {}
    for spec in a.hats:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit(f"--hats takes NAME=PATH, got {spec!r}")
        ra_c, dec_c, names = hats_columns(path, [c for c in a.columns.split(",") if c])
        rep[name] = {"path": path, "ra_col": ra_c, "dec_col": dec_c, "schema": names}
        print(f"{name}: ra/dec {ra_c}/{dec_c}; schema {names}")
    return rep


def cmd_photoz_check(a: argparse.Namespace) -> dict[str, Any]:
    """Every photo-z file and column exists (FITS headers only) and xmatcher imports: run
    before training so a wrong column name fails in seconds, not at the probe step."""
    from ssl_specz import check_photoz, parse_photoz

    try:
        import xmatcher
    except ImportError as e:
        raise SystemExit(
            f"photo-z matching needs xmatcher (pip install 'xmatcher>=0.8.0'): {e}"
        )
    print(f"xmatcher {getattr(xmatcher, '__version__', '?')}")
    rep = check_photoz([parse_photoz(x) for x in a.photoz])
    for n, c in rep.items():
        print(f"photo-z {n}: {c['path']} hdu {c['hdu']} has {c['columns']}")
    return rep


def cmd_probe_z(a: argparse.Namespace) -> dict[str, Any]:
    """Redshift probes on frozen embeddings (see `ssl_probe`). With --allow-underpowered, too
    few fit or score objects write a report saying so (status "underpowered", with the
    selection record) instead of failing."""
    from ssl_probe import TooFewObjects, ZProbeConfig, run_zprobe

    _check_probe_splits(a)
    embs = _embeddings(a.embed, a.ap_bands)
    cfg = ZProbeConfig(
        features=tuple(f for f in a.features.split(",") if f),
        target=a.target,
        where=tuple(a.where),
        fit_where=tuple(a.fit_where),
        score_where=tuple(a.score_where),
        fit_split=a.fit_split,
        score_split=a.score_split,
        probes=tuple(p for p in a.probes.split(",") if p),
        n_labels=tuple(int(x) for x in a.n_labels.split(",") if x),
        n_repeats=a.n_repeats,
        n_bins=a.n_bins,
        z_max=a.z_max or None,
        ap_radius_index=a.ap_radius_index,
        ap_min_frac=a.ap_min_frac,
        reference=a.reference or None,
        points=tuple(x for x in a.points.split(",") if x),
        point_reference=a.point_reference,
        n_folds=a.n_folds,
        n_boot=a.n_boot,
        seed=a.seed,
        device=a.device,
    )
    try:
        rep = run_zprobe(embs, cfg)
    except TooFewObjects as e:
        if not a.allow_underpowered:
            raise
        print(f"probe-z underpowered: {e}", flush=True)
        rep = {
            "status": "underpowered",
            "reason": str(e),
            "n_fit": e.n_fit,
            "n_score": e.n_score,
            "selection": e.selection,
            "config": {**vars(cfg)},
        }
    rep["embeddings"] = {n: e["provenance"] for n, e in embs.items()}
    _write_json(a.out, rep)
    return rep


def cmd_probe_leak(a: argparse.Namespace) -> dict[str, Any]:
    """Position leak: offsets regressed from the features, against the shuffled null and
    the aperture magnitudes (see `ssl_probe`)."""
    from ssl_probe import run_leak

    _check_probe_splits(a)
    embs = _embeddings(a.embed, a.ap_bands)
    rep = run_leak(
        embs,
        tuple(f for f in a.features.split(",") if f),
        fit_split=a.fit_split,
        score_split=a.score_split,
        ap_radius_index=a.ap_radius_index,
        ap_min_frac=a.ap_min_frac,
        n_folds=a.n_folds,
        seed=a.seed,
    )
    rep["embeddings"] = {n: e["provenance"] for n, e in embs.items()}
    _write_json(a.out, rep)
    return rep


def cmd_probe_field(a: argparse.Namespace) -> dict[str, Any]:
    """Field identity from features against a shuffled control (see `ssl_probe`)."""
    from ssl_probe import run_field_leak

    _check_probe_splits(a)
    fields: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in a.field:
        name, _, rest = spec.partition(":")
        if not name or not rest:
            raise SystemExit(f"--field takes NAME:emb=path[,emb=path], got {spec!r}")
        fields[name] = _embeddings(rest.split(","), a.ap_bands)
    rep = run_field_leak(
        fields,
        tuple(f for f in a.features.split(",") if f),
        fit_split=a.fit_split,
        score_split=a.score_split,
        ap_radius_index=a.ap_radius_index,
        ap_min_frac=a.ap_min_frac,
        n_folds=a.n_folds,
        n_perm=a.n_perm,
        seed=a.seed,
        device=a.device,
    )
    rep["embeddings"] = {
        f: {n: e["provenance"] for n, e in embs.items()} for f, embs in fields.items()
    }
    _write_json(a.out, rep)
    return rep


def _floats(txt: str) -> tuple[float, ...]:
    return tuple(float(x) for x in txt.split(",") if x)


def cmd_inject(a: argparse.Namespace) -> dict[str, Any]:
    """Injection probe (see `ssl_inject`): sources added to every band in cells of
    `--split`, the target band predicted with and without them, recovered aperture flux of
    the model and of the control."""
    from ssl_embed import _owner
    from ssl_inject import (
        R50_PER_SIGMA,
        STAMP_SIGMAS,
        aperture_box,
        inject,
        place_injections,
        residual_tails,
        stamp_on_box,
        summarize,
    )

    ck, model = load_checkpoint(a.ckpt)
    kw = ck["model_kwargs"]
    region, recs = load_region(a.manifest or ck["manifest"])
    split = make_split(region, ck["nside"], ck["split_seed"], ck["split_fractions"])
    views = open_views(region, recs)
    by_name = {r.name: r for r in recs}
    ns = argparse.Namespace(window=kw["window"], token=kw["token"])
    stride = kw["window"] - 2.0 * ck["margin"]
    guard = ck["block_guard"] if ck["holdout"] == "block" else None
    if guard is not None:
        stride = 2.0 * ck["block_half"]
    mags, betas, sizes = _floats(a.mags), _floats(a.betas), _floats(a.sizes)
    psf_max = max(v.psf_r50_arcsec for v in views) / R50_PER_SIGMA
    spacing = a.spacing or (
        kw["window"]
        + 2.0 * STAMP_SIGMAS * math.hypot(max(sizes), psf_max)
        + 2.0 * a.ap_radius
    )
    inj = place_injections(
        views,
        split,
        a.split,
        spacing,
        n_max=a.n_inject,
        mag_range=(mags[0], mags[1]),
        betas=betas,
        sizes=sizes,
        seed=a.seed,
    )
    print(f"{len(inj)} injections, spacing {spacing:.1f} arcsec")
    vt = transform_from_ckpt(ck)
    base_builder = make_builder(views, ns, ck["value_scale"], ck["epoch0"], values=vt)
    mag_edges = np.arange(mags[0], mags[1] + 1e-9, a.mag_step)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict[str, Any] = {
        "n_injections": len(inj),
        "spacing_arcsec": spacing,
        "holdout": ck["holdout"],
        "split": a.split,
        "bands": {},
    }
    # How each band's variance plane follows its image: injections add that much variance.
    vpf = variance_slopes(views, np.random.default_rng(a.seed))
    rep["var_per_flux"] = vpf
    for band in sorted({t.meta.band for t in _targets(views, a.target_bands)}):
        iviews, stamps = inject(views, inj, band, var_per_flux=vpf)
        inj_builder = make_builder(
            iviews, ns, ck["value_scale"], ck["epoch0"], values=vt
        )
        ti = [k for k, v in enumerate(views) if v.meta.band == band]
        tviews = [views[k] for k in ti]

        def groups(vs: list) -> dict[str, list]:
            g: dict[str, list] = {}
            for v in vs:
                if v.meta.band != band:
                    g.setdefault(v.meta.band, []).append(v)
            return g

        gb, gi = groups(views), groups(iviews)
        own = _owner(tviews, inj.r)
        methods = ["ssl"]
        fits: dict[str, Any] = {}
        if a.control and gb:
            # One colour model per band on the train cells of all its coadds; the block
            # controls are fitted only for coadds holding an injection.
            cb = band_crossband_cached(
                tviews, gb, by_name, split, "ols", getattr(a, "control_fit", "") or None
            )
            rep["bands"].setdefault(band, {})["crossband"] = {
                **cb.as_dict(),
                **cb.provenance,  # type: ignore[attr-defined]
            }
            band_block_fits: dict[str, Any] = {}
            for k in (ti[j] for j in sorted(set(own[own >= 0].tolist()))):
                t = views[k]
                if guard is not None:
                    fits[t.name] = block_control_fit(
                        t,
                        views,
                        gb,
                        by_name,
                        split,
                        a.box_size,
                        block_half_arcsec=ck["block_half"],
                        guard_arcsec=guard,
                        ring_arcsec=a.ring,
                        crossband=cb,
                        cache=band_block_fits,
                    )
                else:
                    fits[t.name] = cb
            methods.append("blockkrig" if guard is not None else "crossband_ols")
        rows = {
            "r": inj.r,
            "mag": inj.mag,
            "beta": inj.beta,
            "size": inj.size,
            "injected": np.full(len(inj), np.nan),
            "noise": np.full(len(inj), np.nan),
            "data_diff": np.full(len(inj), np.nan),
            "data_base": np.full(len(inj), np.nan),
            "ap_frac": np.zeros(len(inj)),
            **{f"rec_{m}": np.full(len(inj), np.nan) for m in methods},
            **{f"base_{m}": np.full(len(inj), np.nan) for m in methods},
        }
        t0 = time.perf_counter()
        for i in range(len(inj)):
            if own[i] < 0:
                continue
            k = ti[own[i]]
            t, tj = views[k], iviews[k]
            ab = aperture_box(t, inj.r[i], a.ap_radius)
            if ab is None:
                continue
            box, W = ab
            yb, okb, vb = t.read_box(*box)
            yi, _, _ = tj.read_box(*box)
            preds: dict[str, tuple[Any, Any]] = {}
            preds["ssl"] = tuple(
                predict_exposure(
                    model,
                    tv,
                    bld,
                    stride_arcsec=stride,
                    ladder=ck["ladder"],
                    region=None,
                    batch_size=a.batch_size,
                    device=a.device,
                    block_guard_arcsec=guard,
                    box=box,
                    max_pairs=getattr(a, "max_pairs", 0.0) or None,
                )
                for tv, bld in ((t, base_builder), (tj, inj_builder))
            )
            if len(methods) > 1:
                f = fits[t.name]
                if guard is not None:
                    preds[methods[1]] = (
                        block_control(t, gb, f, stride_arcsec=stride, box=box),
                        block_control(tj, gi, f, stride_arcsec=stride, box=box),
                    )
                else:
                    preds[methods[1]] = (
                        crossband_control(t, gb, f, box=box),
                        crossband_control(tj, gi, f, box=box),
                    )
            # Every method on the same aperture pixels: valid in the data and predicted by
            # all methods in both runs; the injected flux is summed on those pixels too.
            need = W > 0
            use = need & okb
            for pb_, pi_ in preds.values():
                use &= pb_.valid & pi_.valid
            frac = float(W[use].sum() / W[need].sum())
            rows["ap_frac"][i] = frac
            if frac < a.min_frac:
                continue
            Wu = np.where(use, W, 0.0)
            rows["injected"][i] = float(
                (Wu * stamp_on_box([stamps[t.name][i]], box)).sum()
            )
            rows["data_diff"][i] = float((Wu * (yi - yb)).sum())
            rows["data_base"][i] = float((Wu * np.where(use, yb, 0.0)).sum())
            rows["noise"][i] = math.sqrt(float((Wu**2 * np.where(use, vb, 0.0)).sum()))
            for m, (pb_, pi_) in preds.items():
                d = np.where(use, pi_.mean - pb_.mean, 0.0)
                rows[f"rec_{m}"][i] = float((Wu * d).sum())
                rows[f"base_{m}"][i] = float((Wu * np.where(use, pb_.mean, 0.0)).sum())
            if a.log_every and (i + 1) % a.log_every == 0:
                print(f"{band}: {i + 1}/{len(inj)}", flush=True)
        np.savez(out / f"inject_{band}.npz", **rows)
        rep["bands"][band] = {
            **rep["bands"].get(band, {}),
            "n_measured": int(np.isfinite(rows["injected"]).sum()),
            "seconds": time.perf_counter() - t0,
            "methods": methods,
            "summary": summarize(
                rows, methods, mag_edges, n_boot=a.n_boot, seed=a.seed
            ),
            # Before injection: does a method invent or miss light at random positions?
            "residual_tails": residual_tails(
                rows,
                methods,
                class_by=methods[1] if len(methods) > 1 else None,
                n_boot=a.n_boot,
                seed=a.seed,
            ),
        }
    rep["provenance"] = {"ckpt": str(a.ckpt), "manifest": a.manifest or ck["manifest"]}
    rep["reads"] = read_stats()
    print(f"inject: {format_read_stats(rep['reads'])}", flush=True)
    _write_json(str(out / "inject_report.json"), rep)
    return rep


def cmd_sweep_digest(a: argparse.Namespace) -> list[dict[str, Any]]:
    from ssl_digest import sweep_digest

    text, rows = sweep_digest(a.run_dir)
    if not rows:
        raise SystemExit(f"sweep-digest: no trained model under {a.run_dir}")
    if a.out:
        Path(a.out).write_text(text + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=1))
    print(text)
    return rows


def cmd_diag_decoder(a: argparse.Namespace) -> dict[str, Any]:
    """Decoder diagnostics (`ssl_diag`) of trained models on the same fixed tune windows as
    their training's evaluations (stop cells, sampler seed `--seed`, as `train` draws them
    with seed 0). `--ckpt label=path` repeats; `label=path@init` scores the checkpoint's
    architecture and value transform at a fresh initialisation (torch seed 0) instead."""
    from ssl_diag import decoder_diagnostics, diagnostics_markdown

    views_of: dict[str, tuple[Any, Any, list[ExposureView]]] = {}
    rows: dict[str, dict[str, Any]] = {}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in a.ckpt:
        label, _, path = spec.partition("=")
        init = path.endswith("@init")
        path = path.removesuffix("@init")
        if not label or not path:
            raise SystemExit(f"--ckpt wants label=path, got {spec!r}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        man = a.manifest or ck["manifest"]
        if man not in views_of:
            region, recs = load_region(man)
            views_of[man] = (region, recs, open_views(region, recs))
        region, recs, views = views_of[man]
        split = make_split(region, ck["nside"], ck["split_seed"], ck["split_fractions"])
        kw = ck["model_kwargs"]
        torch.manual_seed(0)
        model = build_model(kw)
        if not init:
            model.load_state_dict(ck["state_dict"])
        ns = argparse.Namespace(window=kw["window"], token=kw["token"])
        builder = make_builder(
            views, ns, ck["value_scale"], ck["epoch0"], values=transform_from_ckpt(ck)
        )
        stop_task = make_task(
            ck["holdout"],
            ck["margin"],
            ck["block_half"],
            ck["block_guard"],
            "completion",
        )
        bands = (ck.get("args") or {}).get("target_bands", "")
        sampler = WindowSampler(
            _targets(views, bands),
            builder,
            stop_task,
            seed=a.seed,
            centre_ok=split.centre_ok("stop"),
        )
        t0 = time.perf_counter()
        batches = make_tune_batches(sampler.sample_batch, a.n_batches, a.batch_size)
        t1 = time.perf_counter()
        d = decoder_diagnostics(model, batches, device=a.device)
        d.update(
            ckpt=path,
            init=init,
            values=(ck.get("values") or {}).get("spec"),
            objective=ck.get("objective", "completion"),
            holdout=ck["holdout"],
            sample_seconds=t1 - t0,
            diag_seconds=time.perf_counter() - t1,
        )
        rows[label] = d
        print(
            f"diag {label}: tune nll {d['nll']:.4f} (blank context {d['nll_blank']:.4f}), "
            f"grad norm median {d['grad_norm_median']:.3g} max {d['grad_norm_max']:.3g}, "
            f"|z0| max {d['z0']['max_abs']:.3g}; windows {t1 - t0:.0f} s, "
            f"diagnostics {d['diag_seconds']:.0f} s",
            flush=True,
        )
        out.with_suffix(".json").write_text(json.dumps(rows, indent=1, default=str))
    text = diagnostics_markdown(rows)
    out.with_suffix(".md").write_text(text + "\n")
    print(text)
    return rows


def cmd_digest(a: argparse.Namespace) -> str:
    from ssl_digest import digest

    text = digest(a.run_dir)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return text


def cmd_synthetic(a: argparse.Namespace) -> dict[str, Any]:
    """Synthetic coadds -> train -> predict (model and control) -> score, in `--out`."""
    from ssl_synth import write_synthetic_coadds

    out = Path(a.out)
    recs = write_synthetic_coadds(str(out / "coadds"), seed=a.seed)
    region = {"name": "synthetic", "ra0_deg": 150.1, "dec0_deg": 2.2}
    write_region(out / "region_raw.json", region, recs)
    man = out / "region.json"
    cmd_calibrate(
        argparse.Namespace(
            manifest=str(out / "region_raw.json"),
            out=str(man),
            workers=0,
            max_failed_frac=0.0,
            max_grid_offset=0.05,
        )
    )
    a.manifest, a.out = str(man), str(out / "model")
    ck = cmd_train(a)
    pa = argparse.Namespace(
        ckpt=str(ck),
        manifest=str(man),
        out=str(out / "pred"),
        label="ssl",
        split="tune",
        target_bands=a.target_bands,
        box_size=a.box_size,
        batch_size=a.batch_size,
        device=a.device,
        control="ols",
        block_control=1,
        ring=1.0,
    )
    cmd_predict(pa)
    block = a.holdout == "block"
    sa = argparse.Namespace(
        manifest=str(man),
        pred_dir=str(out / "pred"),
        methods="ssl,crossband_ols" + (",blockkrig" if block else ""),
        reference="blockkrig" if block else "crossband_ols",
        split="tune",
        nside=a.nside,
        split_seed=a.split_seed,
        split_fractions=a.split_fractions,
        n_boot=200,
        seed=a.seed,
        out=str(out / "score"),
        spectrum=1,
        seed_group=[],
        common_variance=1,
    )
    return cmd_score(sa)


# ------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def region_args(p: argparse.ArgumentParser, manifest_required: bool = True) -> None:
        p.add_argument("--manifest", required=manifest_required, default="")
        p.add_argument(
            "--nside", type=int, default=256, help="HEALPix cells of the sky split"
        )
        p.add_argument("--split-seed", type=int, default=0)
        p.add_argument("--split-fractions", default=SPLIT_FRACTIONS)
        p.add_argument(
            "--target-bands", default="", help="comma-separated (default all)"
        )
        p.add_argument("--out", required=True)
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--batch-size", type=int, default=8)

    def model_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--holdout", default="band", choices=["band", "block"])
        p.add_argument(
            "--value-anchor",
            default="global",
            choices=list(ANCHORS),
            help="pixel value transform (ssl_values): noise anchor s0",
        )
        p.add_argument(
            "--value-k", type=float, default=1.0, help="softening: linear to k s0"
        )
        p.add_argument("--value-units", default="pixel", choices=list(UNITS))
        p.add_argument(
            "--value-poisson",
            type=int,
            default=0,
            help="1: add each band's source-Poisson slope (variance planes) to the VST",
        )
        p.add_argument(
            "--poisson-views",
            type=int,
            default=6,
            help="views per band sampled for the Poisson slope",
        )
        p.add_argument("--block-half", type=float, default=1.0, help="[arcsec]")
        p.add_argument("--block-guard", type=float, default=0.5, help="[arcsec]")
        p.add_argument(
            "--objective", default="completion", choices=["completion", "latent"]
        )
        p.add_argument("--encoder", default="plain", choices=["plain", "alternating"])
        p.add_argument("--freeze-encoder", action="store_true")
        p.add_argument(
            "--extra-manifest",
            action="append",
            default=[],
            help="train only: a further field trained with the first (repeatable)",
        )
        p.add_argument(
            "--encoder-from",
            default="",
            help="checkpoint whose frozen encoder gets a fresh standard decoder",
        )
        p.add_argument("--window", type=float, default=8.0, help="window side [arcsec]")
        p.add_argument(
            "--token", type=float, default=0.5, help="token footprint [arcsec]"
        )
        p.add_argument(
            "--margin", type=float, default=1.5, help="unscored margin [arcsec]"
        )
        p.add_argument("--dim", type=int, default=256)
        p.add_argument("--depth", type=int, default=6)
        p.add_argument("--heads", type=int, default=8)
        p.add_argument("--latent-side", type=int, default=8)
        p.add_argument("--dec-depth", type=int, default=2)
        p.add_argument("--steps", type=int, default=20000)
        p.add_argument("--decoder-steps", type=int, default=5000)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--warmup", type=int, default=500)
        p.add_argument("--eval-every", type=int, default=500)
        p.add_argument(
            "--patience",
            type=int,
            default=6,
            help="evaluations without a tune gain before stopping (0: whole schedule, best kept)",
        )
        p.add_argument("--n-stop-batches", type=int, default=16)
        p.add_argument("--ema", type=float, default=0.996)
        p.add_argument(
            "--ema-end",
            type=float,
            default=1.0,
            help="teacher momentum at the end (cosine from --ema; BYOL / DINO)",
        )
        p.add_argument(
            "--sigreg",
            type=float,
            default=0.0,
            help="latent objective: weight of LeJEPA's SIGReg on the student's context tokens"
            " (0: off)",
        )
        p.add_argument(
            "--sigreg-slices",
            type=int,
            default=1024,
            help="random projections of SIGReg's Epps-Pulley test",
        )
        p.add_argument(
            "--sigreg-rows",
            type=int,
            default=2048,
            help="valid context tokens SIGReg tests per step (a fresh random subset)",
        )
        p.add_argument(
            "--latent-encoder",
            choices=("student", "teacher"),
            default="student",
            help="encoder the decoder is trained on after latent pretraining",
        )
        p.add_argument("--bf16", action="store_true")
        p.add_argument(
            "--loss",
            choices=("nll", "crps"),
            default="nll",
            help="completion training loss; early stopping uses the same tune score",
        )
        p.add_argument(
            "--nll-beta",
            type=float,
            default=0.0,
            help="completion training loss: beta-NLL exponent in [0, 1] (0: the NLL)",
        )
        p.add_argument(
            "--crps-warmup",
            type=int,
            default=0,
            help="loss nll: train on the CRPS for this many first steps (also the latent decoder's)",
        )
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--log-every", type=int, default=50)
        # Locality: per_chunk consecutive training windows from one sky square of side
        # chunk_arcsec (0: off); windows stay uniform over the footprint.
        p.add_argument("--chunk-arcsec", type=float, default=0.0)
        p.add_argument("--per-chunk", type=int, default=1)
        # Squares open at once, taking turns: a batch spans min(batch, streams) squares.
        p.add_argument("--chunk-streams", type=int, default=1)

    p = sub.add_parser("manifest")
    p.add_argument("--field", default="COSMOS")
    p.add_argument("--hsc-dir", default="/arc/projects/ots/pdr3_dud")
    p.add_argument(
        "--index", default="/arc/projects/astroai/ext/external_bands.parquet"
    )
    p.add_argument("--hsc-bands", default="g,r,i,z,y")
    p.add_argument("--external-surveys", default="CLAUDS,UltraVISTA")
    p.add_argument(
        "--path-map",
        action="append",
        default=[],
        help="PREFIX=DIR: read files under PREFIX from a local copy (vault files are otherwise fetched on first use)",
    )
    p.add_argument("--trust-external-ivar", action="store_true")
    p.add_argument("--hsc-psf-fwhm", default="", help="band=FWHM[arcsec],...")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--out", required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-failed-frac", type=float, default=0.05)
    p.add_argument("--max-grid-offset", type=float, default=0.05, help="[arcsec]")
    p.add_argument(
        "--probe-per-band",
        type=int,
        default=2,
        help="coadds per survey and band calibrated first; 0 skips the probe",
    )
    p = sub.add_parser("describe")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("variance-audit")
    p.add_argument("--manifest", required=True, help="a calibrated region.json")
    p.add_argument("--survey", default="HSC")
    p.add_argument("--per-band", type=int, default=3)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--aperture-pixels", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("relocate")
    p.add_argument("--manifest", required=True)
    p.add_argument("--survey", required=True)
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p = sub.add_parser("prefetch")
    p.add_argument("--manifest", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--log-seconds", type=float, default=120.0)
    p = sub.add_parser("read-profile")
    p.add_argument("--manifest", required=True, help="a calibrated region.json")
    p.add_argument("--surveys", default="", help="comma-separated (default all)")
    p.add_argument("--windows", type=int, default=6, help="windows per survey and band")
    p.add_argument("--box", type=int, default=64, help="window side [pixels]")
    p.add_argument("--tmp-dir", default="", help="for temporary copies (local scratch)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    region_args(p)
    model_args(p)
    p.add_argument(
        "--read-log-seconds",
        type=float,
        default=600.0,
        help="print each sampling process's read counters at most this often",
    )
    p.add_argument(
        "--fit-batch",
        default="",
        help="comma-separated batch sizes: measure the largest that fits the GPU, no training",
    )
    p.add_argument(
        "--fit-budget", type=float, default=0.8, help="share of the device memory"
    )
    p.add_argument("--fit-steps", type=int, default=3, help="steps per measured size")
    p = sub.add_parser("predict")
    region_args(p, manifest_required=False)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--split", default="tune", choices=["tune", "untouched"])
    p.add_argument("--allow-untouched", action="store_true")
    p.add_argument("--box-size", type=int, default=1024)
    # The control is the best linear predictor from the other bands (ols); "eiv" fits the
    # noise-free colour relation instead and fails closed when the bands are too collinear.
    p.add_argument("--control", default="ols", choices=["ols", "eiv", ""])
    # Block holdout only: the kriging control (cross-band plus the band's own ring).
    p.add_argument(
        "--block-control",
        type=int,
        default=1,
        help="1: write blockkrig (block holdout)",
    )
    p.add_argument(
        "--ring", type=float, default=1.0, help="kriging ring width [arcsec]"
    )
    # Padded context token pairs per batch (n_windows * longest context**2): 2.5e8 is a
    # batch of 8 windows of 5600 tokens, the training batch measured to fit a 40 GB slice
    # with gradients; a batch that still runs out of memory is halved (0: no pair cap).
    p.add_argument("--max-pairs", type=float, default=2.5e8)
    # A seeded random sample of the boxes holding the split's cells (0: all of them); the
    # same seed and manifest give every model the same boxes.
    p.add_argument("--max-boxes", type=int, default=0)
    p.add_argument("--box-seed", type=int, default=0)
    p = sub.add_parser("control")
    region_args(p)
    p.add_argument("--pred-dir", required=True)
    p.add_argument(
        "--like", required=True, help="method directory whose boxes are predicted"
    )
    p.add_argument("--control", default="ols", choices=["ols", "eiv"])
    p.add_argument("--split", default="tune", choices=["tune", "untouched"])
    p.add_argument("--allow-untouched", action="store_true")
    p = sub.add_parser("score")
    region_args(p)
    p.add_argument("--pred-dir", required=True)
    p.add_argument(
        "--methods", required=True, help="comma-separated method directories"
    )
    p.add_argument("--reference", default="crossband_ols")
    p.add_argument("--split", default="tune", choices=["tune", "untouched"])
    p.add_argument("--allow-untouched", action="store_true")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument(
        "--common-variance",
        type=int,
        default=1,
        help="1: also score every mean under the data variance alone",
    )
    p.add_argument(
        "--seed-group",
        action="append",
        default=[],
        help="NAME=m1,m2,...: seeds of one model, for the seed-range verdict per class",
    )
    p.add_argument(
        "--spectrum",
        type=int,
        default=1,
        help="1: residual power by angular frequency, per method (ssl_spectra)",
    )
    p = sub.add_parser("embed")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifest", default="", help="default: the checkpoint's")
    p.add_argument("--positions", default="", help="parquet, csv or fits table")
    p.add_argument("--hdu", type=int, default=1, help="FITS table HDU")
    p.add_argument("--ra-col", default="ra")
    p.add_argument("--dec-col", default="dec")
    p.add_argument("--id-col", default="")
    p.add_argument(
        "--keep-cols",
        default="",
        help="table columns carried into the output (patterns such as pz_* allowed)",
    )
    p.add_argument(
        "--grid-split",
        default="",
        help="comma-separated splits, or all (e.g. train,tune)",
    )
    p.add_argument("--grid-step", type=float, default=10.0, help="[arcsec]")
    p.add_argument(
        "--grid-jitter", type=int, default=1, help="1: jitter points within the lattice"
    )
    p.add_argument("--allow-untouched", action="store_true")
    p.add_argument(
        "--splits",
        default="",
        help="table rows: only those in these split cells (default: all but untouched)",
    )
    p.add_argument(
        "--where",
        action="append",
        default=[],
        help="table rows: only those meeting col<op>number (repeatable; kept columns)",
    )
    p.add_argument("--limit", type=int, default=0, help="the first N positions")
    p.add_argument(
        "--sample",
        type=int,
        default=0,
        help="a random subset of N positions (by --seed)",
    )
    p.add_argument("--pools", default="centre,mean,tokens")
    p.add_argument(
        "--drop-bands", default="", help="bands or instrument_band keys left out"
    )
    p.add_argument("--ap-radii", default="1.0,1.5", help="aperture radii [arcsec]")
    p.add_argument("--random-init", action="store_true", help="untrained control")
    p.add_argument("--external", default="", help="frozen backbone (stub or HF id)")
    p.add_argument("--batch-size", type=int, default=32)
    # Padded token pairs per batch, as `predict --max-pairs` (0: no cap); a batch that
    # still runs out of memory is halved.
    p.add_argument("--max-pairs", type=float, default=2.5e8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument(
        "--log-seconds",
        type=float,
        default=300.0,
        help="progress line with read and model seconds at most this often (0: none)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="forked processes reading windows (and aperture fluxes) while the model "
        "runs here (0: all in this process)",
    )
    p.add_argument("--chunk", type=int, default=32, help="positions per worker task")
    p.add_argument("--out", required=True, help="output .npz")

    def probe_args(p: argparse.ArgumentParser, embed: bool = True) -> None:
        if embed:
            p.add_argument(
                "--embed",
                action="append",
                required=True,
                help="name=path.npz (repeat)",
            )
        p.add_argument(
            "--features",
            required=True,
            help="comma-separated sets: name:pool, ap, or joins like ssl:centre+ap",
        )
        p.add_argument("--fit-split", default="train")
        p.add_argument("--score-split", default="tune")
        p.add_argument("--allow-untouched", action="store_true")
        p.add_argument("--ap-radius-index", type=int, default=0)
        p.add_argument(
            "--ap-min-frac",
            type=float,
            default=1.0,
            help="valid share of every aperture an object needs",
        )
        p.add_argument(
            "--ap-bands",
            default="",
            help="aperture bands, comma-separated keys (HSC_g) or names (g); default every "
            "band the features saw",
        )
        p.add_argument("--n-folds", type=int, default=5)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", required=True, help="output .json")

    p = sub.add_parser("specz")
    p.add_argument("--manifest", required=True)
    p.add_argument(
        "--hats",
        action="append",
        required=True,
        help="NAME=PATH of a HATS catalogue (repeat; sets 0, 1, ... in order)",
    )
    p.add_argument("--columns", default="zspec,wspec", help="columns carried over")
    p.add_argument(
        "--photoz",
        action="append",
        default=[],
        help="name=N,path=P,z=COL[,lo=COL,hi=COL,ra=COL,dec=COL,hdu=K]: a published "
        "photo-z matched to each object as a probe reference (pz_<name>; repeat)",
    )
    p.add_argument(
        "--match-arcsec", type=float, default=1.0, help="photo-z match radius"
    )
    p.add_argument("--out", required=True, help="output .parquet")
    p = sub.add_parser("specz-check")
    p.add_argument("--hats", action="append", required=True, help="as for specz")
    p.add_argument("--columns", default="zspec,wspec")
    p = sub.add_parser("photoz-check")
    p.add_argument("--photoz", action="append", required=True, help="as for specz")
    p = sub.add_parser("probe-z")
    probe_args(p)
    p.add_argument("--target", default="z", help="redshift column (from --keep-cols)")
    p.add_argument(
        "--where", action="append", default=[], help="selection, e.g. 'zflag>=3'"
    )
    p.add_argument(
        "--fit-where", action="append", default=[], help="selection of fitted objects"
    )
    p.add_argument(
        "--score-where", action="append", default=[], help="selection of scored objects"
    )
    p.add_argument("--probes", default="hist,knn")
    p.add_argument(
        "--n-labels", default="", help="label-efficiency subset sizes, e.g. 100,1000"
    )
    p.add_argument("--n-repeats", type=int, default=3)
    p.add_argument("--n-bins", type=int, default=100)
    p.add_argument("--z-max", type=float, default=0.0, help="default: from fit labels")
    p.add_argument("--reference", default="ap", help="feature set, or prior")
    p.add_argument(
        "--points",
        default="",
        help="published photo-z names (columns pz_<name> from specz --photoz) scored "
        "beside the probes on the objects that have them all",
    )
    p.add_argument(
        "--point-reference",
        default="",
        help="paired differences against (default: first)",
    )
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument(
        "--allow-underpowered",
        action="store_true",
        help="too few objects write an 'underpowered' report instead of failing",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p = sub.add_parser("probe-leak")
    probe_args(p)
    p = sub.add_parser("probe-field")
    probe_args(p, embed=False)
    p.add_argument(
        "--field",
        action="append",
        required=True,
        help="NAME:emb=path.npz[,emb=path.npz] per field, embedded with the same bands",
    )
    p.add_argument("--n-perm", type=int, default=20, help="permutation-null refits")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p = sub.add_parser("inject")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifest", default="", help="default: the checkpoint's")
    p.add_argument("--target-bands", default="i")
    p.add_argument("--split", default="tune", choices=["tune", "untouched"])
    p.add_argument("--allow-untouched", action="store_true")
    p.add_argument("--n-inject", type=int, default=500)
    p.add_argument("--mags", default="22,27", help="AB range in the target band")
    p.add_argument("--mag-step", type=float, default=0.5)
    p.add_argument("--betas", default="-1,0,1", help="SED slopes f_nu ~ lambda^beta")
    p.add_argument("--sizes", default="0,0.3", help="intrinsic sigma [arcsec]")
    p.add_argument("--ap-radius", type=float, default=1.0, help="[arcsec]")
    p.add_argument(
        "--min-frac",
        type=float,
        default=0.9,
        help="aperture weight share that must be valid for every method",
    )
    p.add_argument("--spacing", type=float, default=0.0, help="default: from window")
    p.add_argument("--control", type=int, default=1)
    # Directory of the cross-band fits `predict` wrote (crossband_ols/fit_<band>.json):
    # reused when fitted on the same coadds, bands and split, else fitted and written there.
    p.add_argument("--control-fit", default="")
    p.add_argument("--ring", type=float, default=1.0)
    p.add_argument("--box-size", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=16)
    # Padded context token pairs per batch (n_windows * longest context**2): 2.5e8 is a
    # batch of 8 windows of 5600 tokens, the training batch measured to fit a 40 GB slice
    # with gradients; a batch that still runs out of memory is halved (0: no pair cap).
    p.add_argument("--max-pairs", type=float, default=2.5e8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("digest")
    p.add_argument("--run-dir", required=True, help="the launcher's OUT directory")
    p.add_argument("--out", default="", help="also write the Markdown here")
    p = sub.add_parser("sweep-digest")
    p.add_argument(
        "--run-dir", required=True, help="folder of one model per sweep entry"
    )
    p.add_argument("--out", default="", help="also write the Markdown (and .json) here")
    p = sub.add_parser("diag-decoder")
    p.add_argument(
        "--ckpt",
        action="append",
        required=True,
        help="label=model.pt (repeat); label=model.pt@init for a fresh initialisation",
    )
    p.add_argument("--manifest", default="", help="default: each checkpoint's manifest")
    p.add_argument("--n-batches", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--seed", type=int, default=7, help="stop-window sampler seed (train: seed + 7)"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True, help="path stem: writes .json and .md")
    p = sub.add_parser("synthetic")
    region_args(p, manifest_required=False)
    model_args(p)
    p.add_argument("--box-size", type=int, default=256)
    # A field of about 60 arcsec: cells of 13 arcsec, small windows, a tiny model.
    p.set_defaults(
        nside=16384,
        split_fractions="train=0.4,stop=0.2,tune=0.2,untouched=0.2",
        window=3.0,
        token=0.5,
        margin=0.5,
        block_half=0.75,
        block_guard=0.2,
        dim=32,
        depth=1,
        heads=4,
        latent_side=4,
        dec_depth=1,
        steps=20,
        eval_every=10,
        warmup=5,
        workers=0,
        n_stop_batches=2,
        log_every=10,
    )
    a = ap.parse_args(argv)
    if not faulthandler.is_enabled():
        faulthandler.enable(file=sys.__stderr__ or sys.stderr)
    heartbeat()
    if getattr(a, "split", "tune") == "untouched" and not a.allow_untouched:
        raise SystemExit(
            "the untouched cells are sealed; pass --allow-untouched only for the final score"
        )
    {
        "manifest": cmd_manifest,
        "calibrate": cmd_calibrate,
        "describe": cmd_describe,
        "variance-audit": cmd_variance_audit,
        "read-profile": cmd_read_profile,
        "prefetch": cmd_prefetch,
        "relocate": cmd_relocate,
        "train": cmd_train,
        "predict": cmd_predict,
        "control": cmd_control,
        "score": cmd_score,
        "embed": cmd_embed,
        "specz": cmd_specz,
        "photoz-check": cmd_photoz_check,
        "specz-check": cmd_specz_check,
        "probe-z": cmd_probe_z,
        "probe-leak": cmd_probe_leak,
        "probe-field": cmd_probe_field,
        "inject": cmd_inject,
        "synthetic": cmd_synthetic,
        "digest": cmd_digest,
        "sweep-digest": cmd_sweep_digest,
        "diag-decoder": cmd_diag_decoder,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
