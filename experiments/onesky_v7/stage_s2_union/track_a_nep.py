"""One Sky v7 track A at the NEP deep field: learned against frozen rest-frame spectra on SPHEREx alone
(ROADMAP_AND_HANDOFF.md 5.15).

The scene (positions, shapes, flux priors) comes from the reference catalogues (`catalog_scene.py`: Euclid DR1
MER deep, its IRAC/ground companion, Gaia); every pixel comes from whole SPHEREx Level-2 frames. Three
resumable stages, everything under --out:

  select  the fitted ("kept") atoms: scene sources within --region-deg of the centre whose predicted
          full-depth SPHEREx S/N per resolution element reaches --snr-min (median over the band), then every
          source the cell builder asks to promote on a sample of frames (`spherex_units.frame_units`: a
          neighbour whose prior error would bias a fitted atom at full depth), until none is asked for.
          Writes kept.npz (atoms, the flux prior's delta, n_eff, kappa, the frame list and its held-out flags).
  units   every frame of the list (a worker's share with --worker I/N): its cells, one unit per fitted atom,
          -> units/<frame>.npz. Frames already done are skipped, so a rerun resumes. With --units-dir,
          --prior and --units-cal-frames N it redoes the cells of the frames `calibrate` reads with another
          prior; --same-sources-as lets another scene of the same sources (e.g. plus CatWISE) stand in.
  fit     units -> per-exposure variance scales (moderated on the training exposures) -> the training
          exposures' spectral normal equations, summed shard by shard (`spectral_normal_eq.add_pairs`) ->
          arms frozen / learned / learned_anchored (`spectral_fit`) -> scoreboard.json: held-out SPHEREx chi2
          per whitened row (the same units and scales for every arm) and spec-z (zensus) per arm.

The held-out exposures (a fixed hash of the frame name, --heldout-frac) never enter a fit. The anchored arm's
redshifts are cross-fitted (each spec-z scored by a fit that never saw it); its held-out chi2 comes from refits
of every atom without anchors on each fold's templates, so every arm is scored on fits that used no spec-z.
"""

from __future__ import annotations

import argparse
import functools
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import spherex_units as su  # noqa: E402
from catalog_scene import FluxPrior, Scene  # noqa: E402
from zensus_field_counts import ang_sep_deg  # noqa: E402

SPX_LAM_UM = np.geomspace(0.75, 5.0, 16)  # where the kept-atom S/N is predicted
N_CHANNELS = (
    102  # SPHEREx spectral channels: a visit samples one resolution element per source
)
REST_U_GRID = (math.log(0.1), math.log(12.0), 1200)


def log(msg: str) -> None:
    print(f"[nep {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ====================================================================================== frames
def frame_list(data_dir: str, *, limit: int = 0) -> list[str]:
    """The Level-2 frames in `data_dir`, one per exposure (the newest processing), sorted by name (week, then
    exposure, then detector); `limit` > 0 keeps that many, evenly spaced in that order."""
    from spherex_field_inventory import exposure_key, l2_version

    best: dict[str, tuple[int, str]] = {}
    for f in sorted(glob.glob(os.path.join(data_dir, "*.fits"))):
        b = os.path.basename(f)
        k, v = exposure_key(b), l2_version(b) or -1
        if k not in best or v > best[k][0]:
            best[k] = (v, f)
    out = sorted(p for _, p in best.values())
    if 0 < limit < len(out):
        idx = np.unique(np.round(np.linspace(0, len(out) - 1, limit)).astype(int))
        out = [out[i] for i in idx]
    return out


def is_heldout(name: str, frac: float) -> bool:
    """A fixed pseudo-random share `frac` of the frames, by the hash of the file name."""
    h = int(hashlib.sha256(os.path.basename(name).encode()).hexdigest()[:8], 16)
    return (h % 100000) < frac * 100000


def frame_stem(path: str) -> str:
    return os.path.basename(path).removesuffix(".fits")


def load_frame(path: str, ra0: float, dec0: float) -> su.FrameData:
    """`spherex_units.load_frame` (a seam for tests)."""
    return su.load_frame(path, ra0, dec0)


def point_norm(zones: su.EPSFZones) -> float:
    """|a| of a unit-flux point centred on a pixel (sqrt of the sum of its native-pixel samples squared),
    the median over the ePSF zones."""
    ov, M = int(zones.osamp), int(zones.table.shape[1])
    c = (M - 1) // 2
    t = zones.table[:, c % ov :: ov, c % ov :: ov]
    return float(np.median(np.sqrt((t * t).sum((1, 2)))))


# ====================================================================================== select
def flux_prior(
    scene: Scene, *, max_sources: int = 20000, seed: int = 0
) -> tuple[FluxPrior, dict]:
    """The scene's flux prior; its interpolation error delta from leave-one-band-out cross-validation
    (`spherex_sources.interpolation_error_fraction`) on up to `max_sources` sources chosen at random."""
    from spherex_sources import interpolation_error_fraction

    free = scene.free_fluxes()
    n = scene.n
    sub = np.sort(np.random.default_rng(seed).permutation(n)[: min(n, max_sources)])
    part = {
        b: {
            **d,
            "flux": d["flux"][sub],
            "sigma": d["sigma"][sub],
            "seen": d["seen"][sub],
        }
        for b, d in free.items()
    }
    ie = interpolation_error_fraction(part)
    info = {k: ie[k] for k in ("delta", "n", "median_z2_at_zero") if k in ie}
    return FluxPrior(free, ie["delta"]), info


PRIOR_KINDS = ("interp", "frozen", "learned")


def make_prior(
    kind: str,
    scene: Scene,
    out: Path,
    *,
    delta: float,
    templates: str = "",
    device: str = "cpu",
    tag: str = "",
):
    """The flux prior of `kind`: "interp", the scene's photometry interpolated in ln(lambda) (flat past the end
    bands; `catalog_scene.FluxPrior` with interpolation error `delta`), or a template prior
    (`template_prior.TemplatePrior`) from the hand templates ("frozen") or from the "learned" densities of a
    run's templates.npz (`templates`, default `out`/templates.npz). A template prior is fitted once and kept
    in `out`/prior_<kind>.npz (prior_<kind>_<tag>.npz with a `tag`, e.g. for another scene of the same
    sources), which later stages and workers load."""
    free = scene.free_fluxes()
    if kind == "interp":
        return FluxPrior(free, delta)
    if kind not in PRIOR_KINDS:
        raise SystemExit(f"unknown prior {kind!r}; one of {PRIOR_KINDS}")
    import template_prior as tp
    from smacs_templates import make_smacs_four_latent_spectral_model

    cache = out / (f"prior_{kind}_{tag}.npz" if tag else f"prior_{kind}.npz")
    if cache.exists():
        return tp.TemplatePrior.load(cache, free, is_star=scene.is_star, device=device)
    hand = make_smacs_four_latent_spectral_model(dtype=torch.float64, device=device)
    if kind == "frozen":
        model = hand
    else:
        path = Path(templates) if templates else out / "templates.npz"
        with np.load(path, allow_pickle=False) as z:
            if "learned" not in z.files:
                raise SystemExit(f"{path}: no learned densities")
            model = tp.density_model(z["u"], z["learned"], hand)
    t0 = time.perf_counter()
    prior = tp.TemplatePrior(
        free, is_star=scene.is_star, model=model, device=device, log=log
    )
    prior.save(cache)
    log(
        f"template prior {kind}: fitted {scene.n} sources in {time.perf_counter() - t0:.0f} s -> {cache}"
    )
    return prior


def kept_by_snr(
    scene: Scene,
    prior: FluxPrior,
    *,
    region_deg: float,
    n_eff: float,
    var0: float,
    fac: float,
    a_norm: float,
    snr_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sources within `region_deg` of the scene centre whose predicted full-depth S/N per resolution element,
    mu(lambda) fac |a| sqrt(n_eff / s2) (a point source's optimal S/N), has a median over the SPHEREx band
    of at least `snr_min`. Returns (indices, their median S/N)."""
    sep = ang_sep_deg(scene.ra, scene.dec, scene.ra0, scene.dec0)
    cand = np.flatnonzero(sep <= region_deg)
    mu = np.stack([prior(cand, np.full(cand.size, lam))[0] for lam in SPX_LAM_UM], 1)
    snr = np.median(mu, 1) * fac * a_norm * math.sqrt(n_eff / var0)
    ok = snr >= snr_min
    return cand[ok], snr[ok]


def run_select(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene.load(a.scene)
    frames = frame_list(a.frames_dir, limit=a.max_frames)
    if not frames:
        raise SystemExit(f"no frames in {a.frames_dir}")
    held = np.array([is_heldout(f, a.heldout_frac) for f in frames])
    n_train = int((~held).sum())
    n_eff = a.n_eff if a.n_eff > 0 else n_train / N_CHANNELS
    log(
        f"{len(frames)} frames ({n_train} training, {int(held.sum())} held out); n_eff {n_eff:.1f}"
    )
    interp, ie = flux_prior(scene)
    log(f"flux prior: interpolation error {ie}")
    kind = a.prior or "interp"
    prior = (interp if kind == "interp" else
             make_prior(kind, scene, out, delta=ie["delta"], templates=a.prior_templates, device=a.device,
                        tag=a.prior_tag))  # fmt: skip
    fr0 = load_frame(frames[0], scene.ra0, scene.dec0)
    _, J = fr0.wcs.sky_to_pixel_and_jacobian(np.zeros((1, 2)))
    fac = float(abs(np.linalg.det(J[0])))
    a_norm = point_norm(fr0.zones)
    kept, snr = kept_by_snr(scene, prior, region_deg=a.region_deg, n_eff=n_eff, var0=fr0.var0,
                            fac=fac, a_norm=a_norm, snr_min=a.snr_min)  # fmt: skip
    log(f"{kept.size} sources within {a.region_deg} deg reach S/N {a.snr_min} at full depth "
        f"(var0 {fr0.var0:.3g}, |a| {a_norm:.3f}, fac {fac:.4g} px^2/arcsec^2)")  # fmt: skip
    # sources the cells ask for, on a sample of frames; only near the region, so the set cannot creep outward
    sep = ang_sep_deg(scene.ra, scene.dec, scene.ra0, scene.dec0)
    near_region = sep <= a.region_deg + a.promote_margin_deg
    step = max(1, len(frames) // max(a.promote_frames, 1))
    sample = frames[::step][: a.promote_frames]
    history = []
    for rnd in range(a.promote_rounds):
        asked: set[int] = set()
        for f in sample:
            fr = load_frame(f, scene.ra0, scene.dec0)
            _, st = su.frame_units(fr, 0, scene.xy_arcsec, scene.cov_arcsec2, scene.is_point, kept, prior,
                                   n_eff=n_eff, kappa=a.kappa, half=a.half, device=a.device)  # fmt: skip
            asked |= set(st["promote"].tolist())
        new = np.setdiff1d(np.array(sorted(asked), np.int64), kept)
        new = new[near_region[new]]
        history.append({"round": rnd, "asked": len(asked), "added": int(new.size)})
        log(f"promotion round {rnd}: {len(asked)} asked, {new.size} added")
        if new.size == 0:
            break
        kept = np.union1d(kept, new)
    np.savez(
        out / "kept.npz",
        kept=kept,
        delta=ie["delta"],
        n_eff=n_eff,
        kappa=a.kappa,
        half=a.half,
        region_deg=a.region_deg,
        snr_min=a.snr_min,
        frames=np.array(frames),
        heldout=held,
        prior=kind,
    )
    (out / "select.json").write_text(json.dumps({
        "n_frames": len(frames), "n_train": n_train, "n_eff": n_eff, "kept": int(kept.size),
        "interpolation_error": ie, "var0_frame0": fr0.var0, "a_norm": a_norm, "fac": fac,
        "promotion": history, "args": vars(a),
    }, indent=1, default=str))  # fmt: skip
    log(f"kept {kept.size} atoms -> {out / 'kept.npz'}")


def _selection(out: Path) -> dict[str, Any]:
    with np.load(out / "kept.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def same_sources(scene: Scene, ref_path: str) -> None:
    """Fail closed unless `scene` holds the sources of the scene at `ref_path` in the same order (the
    selection's atoms and the units' sources are row indices): another scene of the same primary rows, such as
    one with an extra matched catalogue, may stand in for it."""
    ref = Scene.load(ref_path)
    if ref.n != scene.n or not (
        np.array_equal(ref.ra, scene.ra) and np.array_equal(ref.dec, scene.dec)
    ):
        raise SystemExit(
            f"--scene ({scene.n} sources) does not hold the sources of {ref_path} ({ref.n}) in the same order"
        )


def even_pick(n: int, sample: int) -> np.ndarray:
    """Up to `sample` evenly spaced indices of range(n): the frames the calibration check reads."""
    if n == 0 or sample <= 0:
        return np.zeros(0, np.int64)
    return np.unique(np.round(np.linspace(0, n - 1, min(sample, n))).astype(np.int64))


def _sel_prior(sel: dict[str, Any]) -> str:
    """The prior the selection was made with (selections before priors were named used "interp")."""
    return str(sel["prior"]) if "prior" in sel else "interp"


# ====================================================================================== units
def run_units(a: argparse.Namespace) -> None:
    """Cells of the selection's frames -> --units-dir/<frame>.npz, with the selection's prior or --prior.
    With --units-cal-frames N, only the training frames the calibration check reads from the units folder
    (`even_pick` of those with units): cells redone with another prior for `calibrate --units-dir`."""
    out = Path(a.out)
    sel = _selection(out)
    scene = Scene.load(a.scene)
    if a.same_sources_as:
        same_sources(scene, a.same_sources_as)
    kind = a.prior or _sel_prior(sel)
    prior = make_prior(kind, scene, out, delta=float(sel["delta"]), templates=a.prior_templates,
                       device=a.device, tag=a.prior_tag)  # fmt: skip
    kept = sel["kept"]
    frames = [str(f) for f in sel["frames"]]
    if a.units_cal_frames > 0:
        held_of = dict(zip(frames, sel["heldout"].tolist()))
        have = [
            f
            for f in frames
            if not held_of[f] and (out / "units" / f"{frame_stem(f)}.npz").exists()
        ]
        frames = [have[i] for i in even_pick(len(have), a.units_cal_frames)]
    wi, wn = (int(v) for v in a.worker.split("/"))
    mine = frames[wi::wn]
    udir = out / a.units_dir
    log(
        f"worker {a.worker}: {len(mine)} of {len(frames)} frames, prior {kind}, -> {udir}"
    )
    udir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, a.threads))
    t_all, done, failed = time.perf_counter(), 0, []
    for k, f in enumerate(mine):
        dst = udir / f"{frame_stem(f)}.npz"
        if dst.exists():
            continue
        t0 = time.perf_counter()
        try:
            fr = load_frame(f, scene.ra0, scene.dec0)
            units, st = su.frame_units(
                fr, 0, scene.xy_arcsec, scene.cov_arcsec2, scene.is_point, kept, prior,
                n_eff=float(sel["n_eff"]), kappa=float(sel["kappa"]), half=int(sel["half"]),
                device=a.device,
            )  # fmt: skip
            su.save_units(str(dst), frame_stem(f), units, st)
        except Exception as exc:  # noqa: BLE001 - one bad frame must not stop the others; it is reported
            failed.append({"frame": frame_stem(f), "error": repr(exc)[:300]})
            log(f"worker {a.worker}: {frame_stem(f)} failed: {exc!r}")
            continue
        done += 1
        dof = max(st["dof_free"], 1.0)
        s2 = [u["chi2"] / u["dof"] for u in units if u["dof"] > 0]
        log(f"worker {a.worker}: {k + 1}/{len(mine)} {frame_stem(f)}: {len(units)} units, "
            f"chi2_free/dof {st['chi2_free'] / dof:.3f} (cell median {np.median(s2) if s2 else float('nan'):.3f}), "
            f"var0 {fr.var0:.3g}, faint {st['n_faint']:.0f}, promote {st['promote'].size}, "
            f"{time.perf_counter() - t0:.1f} s")  # fmt: skip
    (out / f"{a.units_dir}_worker{wi}of{wn}.json").write_text(json.dumps(
        {"done": done, "failed": failed, "seconds": time.perf_counter() - t_all}, indent=1))  # fmt: skip
    log(
        f"worker {a.worker}: {done} frames in {time.perf_counter() - t_all:.0f} s, {len(failed)} failed"
    )


# ====================================================================================== fit
def _unit_files(out: Path, frames: list[str], units_dir: str = "units") -> list[Path]:
    return [
        out / units_dir / f"{frame_stem(f)}.npz"
        for f in frames
        if (out / units_dir / f"{frame_stem(f)}.npz").exists()
    ]


def _unit_stats(files: list[Path]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per frame, its units' residual (chi2, dof) after the free-flux fit of each cell."""
    out = []
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            if "chi2" not in z.files:
                raise SystemExit(
                    f"{p}: no per-cell chi2 (units from an older runner); recompute the units"
                )
            out.append((z["chi2"].astype(np.float64), z["dof"].astype(np.float64)))
    return out


def detector(name: str) -> str:
    """SPHEREx detector (D1..D6) of a Level-2 file name (`..._1D4_spx_...` -> D4), "" if none."""
    m = re.search(r"_\dD(\d)_spx", os.path.basename(str(name)))
    return f"D{m.group(1)}" if m else ""


def unit_scales(stats, prior=None) -> tuple[list[np.ndarray], tuple[float, float]]:
    """Moderated variance scales per cell (`spherex_sources.moderated_variance_scales` over every unit of
    every frame): a cell's free-fit residual chi2 / dof shrunk to the population, so a cell spoilt by light
    the scene does not model (a star's wings, a missing source, an artefact) is down-weighted by as much as
    it misses, and a clean one keeps the pixel variance (floor 1). `prior`: the training cells' (d0, s0^2),
    for the held-out ones. Returns the scales per frame and the prior."""
    from spherex_sources import moderated_variance_scales

    if not stats:
        return [], prior if prior is not None else (math.inf, 1.0)
    c = np.concatenate([a for a, _ in stats])
    d = np.concatenate([b for _, b in stats])
    sc, pr = moderated_variance_scales(c, d, prior=prior)
    cut = np.cumsum([a.size for a, _ in stats])[:-1]
    return np.split(sc, cut), pr


def repeat_weights(tr_files, sc_tr, ho_files, sc_ho, workers: int):
    """The cells' variance scales with their agreement between frames (`cell_consensus.repeat_scales`): training
    cells against the other training cells, held-out cells against the training cells. Returns both, split by
    frame, and a summary. No template enters, so every arm is fitted and scored on the same weights."""
    import cell_consensus as cc

    tr, tr_joint = cc.cells_of(tr_files, sc_tr, workers)
    ho, ho_joint = cc.cells_of(ho_files, sc_ho, workers) if ho_files else (None, None)
    info: dict[str, Any] = {}
    out = []
    for name, q, joint, files, rows in (("training", tr, tr_joint, tr_files, np.arange(tr["f"].size)),
                                        ("held-out", ho, ho_joint, ho_files, None)):  # fmt: skip
        if q is None:
            out.append([])
            continue
        con = cc.consensus(tr, q, rows=rows)
        s = cc.repeat_scales(q, con, (joint, cc.consensus(tr, joint)))
        p = np.abs(con["pull"][np.isfinite(con["pull"])])
        det = np.array([detector(f.name) or "?" for f in files])[q["file"]]
        info[name] = {"cells": int(s.size), "with_consensus": float(np.isfinite(con["pull"]).mean()),
                      "beyond": {f"{t:g}": float((p >= t).mean()) if p.size else None for t in (5, 10, 30, 100)},
                      "scale_ratio_50_90_99": [round(float(v), 3) for v in np.quantile(s / q["scale"], (0.5, 0.9, 0.99))],
                      "repeatability": cc.repeatability(q, con, det)}  # fmt: skip
        log(f"repeat weights, {name} cells: {json.dumps(info[name])}")
        out.append(np.split(s, np.cumsum(np.bincount(q["file"], minlength=len(files)))[:-1]))  # fmt: skip
    return out[0], out[1], info


def _shards(
    files: list[Path], scales: list[np.ndarray], n_atoms: int, size: int, device: str,
    owners: list[int] | None = None,
):  # fmt: skip
    """Pair systems of `size` frames at a time, each unit's rows divided by the square root of its cell's
    variance scale. `owners` collects each unit's owner atom, in the systems' unit order."""
    from pair_system import build_pair_system

    for i in range(0, len(files), size):
        units, names, chi2, npix = [], [], [], []
        for j, p in enumerate(files[i : i + size]):
            name, us, st = su.load_units(str(p), exp_index=j)
            sc = scales[i + j]
            if sc.size != len(us):
                raise ValueError(f"{p}: {len(us)} units but {sc.size} scales")
            for u, s in zip(us, sc):
                r = 1.0 / math.sqrt(float(s))
                u["L"], u["y"] = u["L"] * r, u["y"] * r
            units += us
            if owners is not None:
                owners += [int(u["cell"]) for u in us]
            names.append(name)
            chi2.append(float(sum(u["chi2"] / s for u, s in zip(us, sc))))
            npix.append(st["n_pix"])
        yield build_pair_system(units, names, n_atoms, chi2_free=np.array(chi2), n_pix=np.array(npix),
                                device=device)  # fmt: skip


def build_equations(files, scales, n_atoms, ln_lam, d_ln, *, shard: int, device: str):
    """The training exposures' spectral normal equations and the deblended start's, summed shard by shard
    (two passes over the unit files: plan, then sum)."""
    import spectral_normal_eq as sn

    plan = plan_d = None
    for s in _shards(files, scales, n_atoms, shard, device):
        p, pd = (
            sn.plan_normal_eq(s, ln_lam),
            sn.plan_normal_eq(sn.deblended_pairs(s), ln_lam),
        )
        plan, plan_d = (p, pd) if plan is None else (plan.merge(p), plan_d.merge(pd))
    if plan is None:
        raise SystemExit("no training units")
    sne = sn.empty_normal_eq(plan, device=device)
    start = sn.empty_normal_eq(plan_d, device=device)
    for s in _shards(files, scales, n_atoms, shard, device):
        sn.add_pairs(sne, s, ln_lam, d_ln)
        sn.add_pairs(start, sn.deblended_pairs(s), ln_lam, d_ln)
    return sne, start


def heldout_system(files, scales, n_atoms, device):
    """All held-out units as one pair system (scaled), for scoring, and each unit's owner atom."""
    owners: list[int] = []
    systems = list(_shards(files, scales, n_atoms, len(files), device, owners))
    return (systems[0], np.array(owners, np.int64)) if systems else (None, None)


def specz_truth(a: argparse.Namespace, scene: Scene) -> dict[str, Any]:
    """{"objects": [{ra, dec, z}]}: zensus galaxies (wspec >= --wspec-min, not stars) near the region, or a
    JSON of the same form (--specz-json)."""
    if a.specz_json:
        return json.loads(Path(a.specz_json).read_text())
    if not a.zensus:
        return {"objects": []}
    from catalog_scene import read_hats_disc

    cols = ["ra", "dec", "zspec", "wspec", "prob_str"]
    df = read_hats_disc(
        a.zensus, cols, "ra", "dec", scene.ra0, scene.dec0, a.region_deg + 0.01
    )
    get = lambda c: df[c].cast(float, strict=False).fill_null(float("nan")).to_numpy()  # noqa: E731
    z, w, ps_ = get("zspec"), get("wspec"), get("prob_str")
    ok = np.isfinite(z) & np.isfinite(w) & (w >= a.wspec_min) & ~(ps_ >= 0.5)
    ra, dec = get("ra")[ok], get("dec")[ok]
    return {
        "objects": [
            {"ra": float(r), "dec": float(d), "z": float(zz)}
            for r, d, zz in zip(ra, dec, z[ok])
        ]
    }


def _scale_summary(files, stats, scales, prior) -> dict[str, Any]:
    """Quantiles of the training cells' scales and the median free-fit chi2 / dof by detector."""
    if not stats:
        return {"prior": list(prior)}
    sc = np.concatenate(scales)
    by: dict[str, list[np.ndarray]] = {}
    for p, (c, d) in zip(files, stats):
        ok = d > 0
        by.setdefault(detector(p.name) or "?", []).append(c[ok] / d[ok])
    return {
        "prior": list(prior),
        "quantiles_10_50_90_99": [round(float(q), 4) for q in np.quantile(sc, [0.1, 0.5, 0.9, 0.99])],
        "median_s2_by_detector": {k: round(float(np.median(np.concatenate(v))), 4)
                                  for k, v in sorted(by.items()) if sum(x.size for x in v)},
    }  # fmt: skip


def calibration_check(
    files, scales, prior, *, is_star=None, sample: int = 200, snr_min: float = 20.0
) -> dict[str, Any]:
    """SPHEREx against the catalogue: on up to `sample` frames (evenly spaced), each cell's owner flux from the
    free fit of its unit (error scaled by the cell's variance scale) over the catalogue prior's mean at that
    wavelength. Owners are chosen by their predicted S/N (prior mean / error >= `snr_min`), not the measured
    one, so the ratio carries no selection bias. Median ratio, its robust scatter and the median fractional
    error by detector, by wavelength, and by class (`is_star`: Gaia stars, else galaxies) x wavelength and
    x predicted AB magnitude. A ratio far from 1 means the scene's fluxes, their interpolation, the frame
    calibration or the PSF disagree; a scatter above the fractional error is prior error (delta)."""
    return calibration_summary(
        owner_rows(files, scales, sample), prior, is_star=is_star, snr_min=snr_min
    )


def owner_rows(files, scales, sample: int = 200) -> dict[str, np.ndarray]:
    """Each cell owner's free flux and error (`calibration_check`) on up to `sample` evenly spaced frames:
    det, lam, src, f, sig."""
    pick = even_pick(len(files), sample)
    rows = []
    for i in pick:
        _, us, _ = su.load_units(str(files[i]))
        det = detector(files[i].name) or "?"
        for u, s in zip(us, scales[i]):
            io = np.flatnonzero(u["atoms"] == u["cell"])
            if io.size != 1:
                continue
            L, y = u["L"], u["y"]
            G = L.T @ L
            try:
                f = np.linalg.solve(G, L.T @ y)
                var = float(s) * float(np.linalg.inv(G)[io[0], io[0]])
            except np.linalg.LinAlgError:
                continue
            k = int(io[0])
            rows.append(
                (
                    det,
                    float(u["lam_um"][k]),
                    int(u["src"][k]),
                    float(f[k]),
                    math.sqrt(max(var, 0.0)),
                )
            )
    return {
        "det": np.array([r[0] for r in rows], dtype=str),
        "lam": np.array([r[1] for r in rows], np.float64),
        "src": np.array([r[2] for r in rows], np.int64),
        "f": np.array([r[3] for r in rows], np.float64),
        "sig": np.array([r[4] for r in rows], np.float64),
    }


def owner_selection(rows: dict[str, np.ndarray], prior, snr_min: float) -> np.ndarray:
    """The owner rows whose predicted S/N (prior mean / SPHEREx error) reaches `snr_min`."""
    mu, _ = prior(rows["src"], rows["lam"])
    return (rows["sig"] > 0) & (mu > snr_min * rows["sig"])


def calibration_summary(
    rows: dict[str, np.ndarray], prior, *, is_star=None, snr_min: float = 20.0, ok=None
) -> dict[str, Any]:
    """`calibration_check`'s summary of the owner rows against one prior. `ok`: the rows to compare
    (default `owner_selection` by this prior). Selecting by each prior's own prediction favours the rows it
    over-predicts, more so the larger its errors, so priors are compared on one common selection."""
    if rows["f"].size == 0:
        return {"n": 0}
    det, lam, src, f, sig = (rows[k] for k in ("det", "lam", "src", "f", "sig"))
    mu, _ = prior(src, lam)
    common = ok is not None
    ok = (
        owner_selection(rows, prior, snr_min)
        if ok is None
        else np.asarray(ok, bool) & (mu > 0)
    )
    star = (
        np.zeros(src.size, bool) if is_star is None else np.asarray(is_star, bool)[src]
    )
    ab = np.where(
        mu > 0, -2.5 * np.log10(np.maximum(mu, 1e-300) * 23.5045 / 3.631e9), np.inf
    )

    def summ(sel: np.ndarray, den: np.ndarray | None = None) -> dict[str, Any]:
        d = (mu if den is None else den)[sel]
        q = f[sel] / d
        if q.size == 0:
            return {"n": 0}
        med = float(np.median(q))
        return {"n": int(q.size), "median_ratio": round(med, 4),
                "scatter": round(float(1.4826 * np.median(np.abs(q - med))), 4),
                "noise_frac": round(float(np.median(sig[sel] / d)), 4)}  # fmt: skip

    edges = np.geomspace(0.74, 5.05, 9)
    lam_bins = [
        (f"{lo:.2f}-{hi:.2f}", (lam >= lo) & (lam < hi))
        for lo, hi in zip(edges[:-1], edges[1:])
    ]
    mag_bins = [(f"{lo:g}-{hi:g}", (ab >= lo) & (ab < hi))
                for lo, hi in ((0, 15), (15, 17), (17, 18), (18, 19), (19, 20), (20, 30))]  # fmt: skip
    classes = (("galaxy", ~star), ("star", star))
    # each detector's own range in 5 equal ln(lambda) steps: a step between the end of one detector and the
    # start of the next, where the prior is smooth, is on the SPHEREx side (calibration, PSF), not the prior's
    by_det_sub: dict[str, dict[str, Any]] = {}
    for d in sorted(set(det.tolist())):
        m = ok & (det == d)
        if not m.any():
            continue
        e = np.exp(np.linspace(np.log(lam[m].min()), np.log(lam[m].max()) + 1e-9, 6))
        by_det_sub[d] = {f"{lo:.3f}-{hi:.3f}": summ(m & (lam >= lo) & (lam < hi))
                         for lo, hi in zip(e[:-1], e[1:])}  # fmt: skip
    # SPHEREx at a measured band's own wavelength (within 4% in lambda) against that band's flux, with no
    # interpolation: which catalogue band disagrees with SPHEREx, and by how much
    at_band: dict[str, Any] = {}
    names = getattr(prior, "names", None)
    if names is not None:
        lnl = np.log(lam)
        for j, b in enumerate(names):
            Fb, sb = prior.F[src, j], prior.seen[src, j]
            m = (
                ok
                & sb
                & (np.abs(lnl - prior.x[j]) < 0.04)
                & (sig > 0)
                & (Fb > snr_min * sig)
            )
            if m.any():
                at_band[b] = {"lam_um": round(float(np.exp(prior.x[j])), 4),
                              **{c: summ(m & cm, Fb) for c, cm in classes}}  # fmt: skip
    return {
        "snr_min": snr_min,
        "selection": "common: the first prior's predicted S/N" if common else "predicted S/N (prior mean / error)",
        "n_cells": int(f.size),
        "all": summ(ok),
        "by_detector": {d: summ(ok & (det == d)) for d in sorted(set(det.tolist()))},
        "by_lam_um": {k: summ(ok & m) for k, m in lam_bins},
        "by_class_lam_um": {c: {k: summ(ok & cm & m) for k, m in lam_bins} for c, cm in classes},
        "by_class_ab": {c: {k: summ(ok & cm & m) for k, m in mag_bins} for c, cm in classes},
        "by_detector_sub": by_det_sub,
        "at_band": at_band,
    }  # fmt: skip


def scene_colours(
    scene: Scene, *, ref_um: float = 2.15, snr_min: float = 10.0
) -> dict[str, Any]:
    """The catalogue's own colours, no SPHEREx: per band, the median flux ratio to the reference band (the
    band within 10% of `ref_um` measured on the most sources) for Gaia stars and for galaxies, both bands at
    S/N >= `snr_min`. Stars have near Rayleigh-Jeans colours past 2 um (AB: F(3.6)/F(Ks) ~ 0.44, F(4.5)/F(Ks)
    ~ 0.27 for FGK stars; against H (1.77 um), F(W1)/F(H) ~ 0.33 and F(W2)/F(H) ~ 0.18), so a band's star
    ratio far from that is a band calibration or total-flux error."""
    f, s = scene.flux_ujy, scene.sigma_ujy
    good = np.isfinite(f) & np.isfinite(s) & (s > 0) & (f > snr_min * s)
    lam = np.asarray(scene.lam_um, np.float64)
    near = np.flatnonzero(np.abs(np.log(lam / ref_um)) < 0.1)
    if near.size == 0:
        return {}
    r = int(near[np.argmax(good[:, near].sum(0))])
    star = np.asarray(scene.is_star, bool)
    out: dict[str, Any] = {
        "ref": scene.bands[r],
        "ref_lam_um": round(float(lam[r]), 4),
        "bands": {},
    }
    for j, b in enumerate(scene.bands):
        both = good[:, j] & good[:, r]
        row: dict[str, Any] = {"lam_um": round(float(lam[j]), 4)}
        for c, cm in (("star", star), ("galaxy", ~star)):
            m = both & cm
            row[c] = {"n": int(m.sum()),
                      **({"median_ratio": round(float(np.median(f[m, j] / f[m, r])), 4)} if m.any() else {})}  # fmt: skip
        if row["star"]["n"] or row["galaxy"]["n"]:
            out["bands"][b] = row
    return out


def _cal_lines(cal: dict[str, Any]) -> list[str]:
    """The calibration's key numbers, one short line each, for the session log."""

    def r(d: dict[str, Any]) -> str:
        return f"{d['median_ratio']:.2f} (n {d['n']})" if d.get("n") else "-"

    lines = [
        f"calibration (SPHEREx free flux / catalogue, predicted S/N >= {cal.get('snr_min')}): all {r(cal.get('all', {}))}"
    ]
    for b, v in cal.get("at_band", {}).items():
        lines.append(
            f"  at band {b} {v['lam_um']} um: star {r(v['star'])} | galaxy {r(v['galaxy'])}"
        )
    for d, bins in cal.get("by_detector_sub", {}).items():
        lines.append(f"  {d}: " + "; ".join(f"{k} {r(v)}" for k, v in bins.items()))
    sc = cal.get("scene_colours") or {}
    if sc:
        lines.append(
            f"catalogue colours F(band)/F({sc['ref']}) at S/N >= 10, star | galaxy:"
        )
        for b, v in sc["bands"].items():
            g = [f"{v[c]['median_ratio']:.3f} (n {v[c]['n']})" if v[c]["n"] else "-"
                 for c in ("star", "galaxy")]  # fmt: skip
            lines.append(f"  {b} {v['lam_um']} um: {g[0]} | {g[1]}")
    return lines


def run_calibrate(a: argparse.Namespace) -> None:
    """The calibration check alone, on the units already computed (training frames), with the catalogue's own
    colours (`scene_colours`): --cal-name (calibration.json) in --out."""
    out = Path(a.out)
    sel = _selection(out)
    scene = Scene.load(a.scene)
    if a.same_sources_as:
        same_sources(scene, a.same_sources_as)
    frames = [str(f) for f in sel["frames"]]
    held_of = dict(zip(frames, sel["heldout"].tolist()))
    tr_files = _unit_files(out, [f for f in frames if not held_of[f]], a.units_dir)
    sc_tr, prior_sc = unit_scales(_unit_stats(tr_files))
    rows = owner_rows(tr_files, sc_tr, a.cal_frames)
    log(
        f"calibrate: {len(tr_files)} training unit files in {a.units_dir}, {rows['f'].size} owner rows"
    )
    by_prior: dict[str, Any] = {}
    ok = None
    for kind in a.priors:
        p = make_prior(kind, scene, out, delta=float(sel["delta"]), templates=a.prior_templates,
                       device=a.device, tag=a.prior_tag)  # fmt: skip
        if a.cal_common and ok is None:
            ok = owner_selection(rows, p, a.cal_snr)
        by_prior[kind] = calibration_summary(
            rows, p, is_star=scene.is_star, snr_min=a.cal_snr, ok=ok
        )
        if kind != "interp":
            by_prior[kind]["template_delta"] = p.delta
            by_prior[kind]["leave_one_band_out"] = p.loo
    cal = dict(by_prior[a.priors[0]])
    if len(a.priors) > 1:
        cal["by_prior"] = by_prior
    cal["var_scale_prior"] = list(prior_sc)
    cal["units_dir"] = a.units_dir
    cal["scene_colours"] = scene_colours(scene) or scene_colours(scene, ref_um=1.7)
    (out / a.cal_name).write_text(json.dumps(cal, indent=1))
    for kind, c in by_prior.items():
        log(
            f"--- prior {kind}"
            + (
                f" (template delta {c['template_delta']})"
                if "template_delta" in c
                else ""
            )
        )
        for line in _cal_lines(
            {**c, "scene_colours": cal["scene_colours"] if kind == a.priors[0] else {}}
        ):
            log(line)
    log(f"wrote {out / a.cal_name}")


TEMPLATE_KINDS = {"": "hand", "pub": "pub", "split": "split"}


def parse_arm(arm: str) -> tuple[str, str, int]:
    """(arm, starting spectra, start): "learned+pub@2" -> ("learned", "pub", 2). The templates start from (or are
    held at) the hand-typed shapes ("hand"), shapes learned from published spectra ("+pub": four shapes every source
    may mix; "+split": some for stars, some for galaxies, each source held to its kind; `published_templates`).
    "@K": the arm repeated from another start (without it 0, the run's own)."""
    base, _, k = arm.partition("@")
    base, plus, kind = base.partition("+")
    if kind not in TEMPLATE_KINDS or bool(plus) != bool(kind):
        raise SystemExit(f"unknown arm {arm}: templates are the hand-typed ones, +pub or +split")  # fmt: skip
    return base, TEMPLATE_KINDS[kind], int(k) if k else 0


def own_latents(is_star: np.ndarray, kinds: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:  # fmt: skip
    """(N, K) bool: stars may use the "star" shapes, every other source the "galaxy" shapes."""
    star = np.asarray(is_star, bool)
    return torch.as_tensor(star[:, None] == (np.asarray(kinds) == "star")[None], device=device)  # fmt: skip


def unlisted_stars(model, sne, start, kinds, gaia, point, *, cfg, kw, log=log) -> np.ndarray:  # fmt: skip
    """(N,) bool: point sources that are not in Gaia and that the star shapes at redshift 0 fit better than the galaxy
    shapes do at any redshift, on the training light. The galaxy side has one shape and the redshift more to spend, so
    no margin is asked for. Its neighbours are held at a fit of `model` with every such source taken as a galaxy."""
    import spectral_fit as sf

    gaia, point = np.asarray(gaia, bool), np.asarray(point, bool)
    fit = sf.fit_population(model, sne, cfg=cfg, start_sne=start, log=log, use=own_latents(gaia, kinds, sne.v.device),
                            anchors={int(i): 0.0 for i in np.flatnonzero(gaia)}, **kw)  # fmt: skip
    every = np.ones(gaia.size, bool)
    dev = sne.v.device
    gal = sf.redshift_profiles(model, sne, fit, z_grid=cfg.z_grid, tau_grid=cfg.tau_grid, include_fit_tau=False,
                               use=own_latents(~every, kinds, dev), **kw)  # fmt: skip
    as_star, _ = sf.conditional_cells(model, sne, fit, z_grid=np.zeros(1), tau_grid=np.linspace(0.0, 1.2, 13),
                                      use=own_latents(every, kinds, dev), **kw)  # fmt: skip
    q_star = as_star.amin((1, 2)).cpu().numpy()
    return ~gaia & point & (q_star < np.minimum(gal["chi2_best"], gal["chi2_fit"]))


def jitter_templates(model, amp: float, seed: int, corr_ln: float = 0.3) -> None:
    """Multiply each latent's continuum by exp(g), g a smooth random function of ln(rest wavelength) with
    standard deviation `amp` and correlation length `corr_ln`: another start for the learned templates."""
    if getattr(model, "parameterization", "direct") != "direct":
        raise SystemExit("a start @K needs --parameterization direct")
    u = model.comb_centers[: model.n_cont].detach().cpu().numpy()
    C = np.exp(-0.5 * ((u[:, None] - u[None]) / corr_ln) ** 2)
    val, vec = np.linalg.eigh(C)
    white = np.random.default_rng(seed).normal(size=(model.K, u.size))
    g = amp * (white * np.sqrt(np.clip(val, 0.0, None))) @ vec.T
    with torch.no_grad():
        lg = model.latent_logits
        lg[:, : model.n_cont] += torch.as_tensor(g, dtype=lg.dtype, device=lg.device)


AB_BINS = ((0, 14), (14, 16), (16, 18), (18, 19), (19, 20), (20, 21), (21, 99))


def ab_mag(flux: np.ndarray) -> np.ndarray:
    """AB magnitude of a flux in the fit's unit (MJy/sr arcsec^2 = 23.5045 uJy)."""
    f = np.asarray(flux, np.float64)
    return np.where(
        f > 0, -2.5 * np.log10(np.maximum(f, 1e-300) * 23.5045 / 3.631e9), np.inf
    )


def source_summary(chi2, null, rows, ab, star, ref=None) -> dict[str, Any]:
    """Held-out error source by source: `chi2`, `null` (||y||^2) and `rows` summed over the cells each fitted
    atom owns, by class and AB magnitude. chi2_per_row and share (of the total chi2) follow the sums, which a
    few bright sources can set; median_chi2_per_row and median_resid_frac = sqrt(chi2 / null) (the residual as
    a fraction of the light) give every source one vote. With `ref` (the frozen arm's chi2): the fraction of
    sources this arm predicts better, and the median chi2 ratio."""
    has = rows > 0
    total = max(float(chi2[has].sum()), 1e-300)

    def summ(m: np.ndarray) -> dict[str, Any]:
        m = m & has
        if not m.any():
            return {"n": 0}
        c, r = chi2[m], rows[m]
        out = {"n": int(m.sum()), "chi2_per_row": float(c.sum() / r.sum()), "share": float(c.sum() / total),
               "median_chi2_per_row": float(np.median(c / r)),
               "median_resid_frac": float(np.median(np.sqrt(c / np.maximum(null[m], 1e-300))))}  # fmt: skip
        if ref is not None:
            out["better_than_ref"] = float(np.mean(c < ref[m]))
            out["median_chi2_ratio"] = float(np.median(c / np.maximum(ref[m], 1e-300)))
        return out

    order = np.sort(chi2[has])[::-1]
    top = max(1, int(math.ceil(0.01 * order.size)))
    return {
        "all": summ(has),
        "share_of_top_1pct_sources": float(order[:top].sum() / total),
        **{c: {"all": summ(cm), **{f"{lo:g}-{hi:g}": summ(cm & (ab >= lo) & (ab < hi)) for lo, hi in AB_BINS}}
           for c, cm in (("star", star), ("galaxy", ~star))},
    }  # fmt: skip


def field_prior_redshifts(model, sne, fit, ab, galaxy, *, tau_grid, kw, use=None) -> dict[str, Any]:  # fmt: skip
    """Redshifts of the `galaxy` atoms with training light under the prior the field itself teaches
    (`population_prior`), from the fit's own templates and neighbours. z (N,): the fit's where the prior does not apply;
    peak_probability (N,): nan there."""
    import population_prior as pp
    import spectral_fit as sf

    zg = pp.log_z_grid()
    chi2, w = sf.conditional_cells(model, sne, fit, z_grid=zg, tau_grid=tau_grid, use=use, **kw)  # fmt: skip
    on = np.flatnonzero(np.asarray(galaxy, bool) & (sne.v != 0).any(1).cpu().numpy() & np.isfinite(ab))  # fmt: skip
    t = torch.as_tensor(on, device=chi2.device)
    r = pp.learn_prior(chi2[t], pp.cell_classes(w[t]), zg, np.asarray(ab)[on])
    o = pp.redshifts(r["posterior"], zg)
    z, peak = fit["z"].detach().cpu().numpy().copy(), np.full(len(ab), np.nan)
    z[on], peak[on] = o["z"], o["peak_probability"]
    return {"z": z, "peak_probability": peak, "n": int(on.size), "log_evidence": r["log_evidence"],
            "p_z": r["p_z"].cpu().numpy(), "ab_edges": r["ab_edges"]}  # fmt: skip


def matched_with_data(matches: dict[int, dict[str, float]], v: torch.Tensor) -> dict[int, dict[str, float]]:  # fmt: skip
    """The spec-z matches whose atom has training light at all (`v`, the normal equations' right-hand sides): a
    fit leaves the others at their starting redshift, which says nothing about any arm."""
    has = (v != 0).any(1).cpu().numpy()
    return {i: m for i, m in matches.items() if has[i]}


def specz_by_ab(per_atom: list[dict[str, Any]], ab: np.ndarray) -> dict[str, Any]:
    """Spec-z bias, NMAD and outlier fraction (|dz| > 0.15) of the matched galaxies (z > 0.05) by AB."""
    p = [q for q in per_atom if q["z_spec"] > 0.05]
    d = np.array([(q["z_hat"] - q["z_spec"]) / (1.0 + q["z_spec"]) for q in p])
    m = np.array([ab[q["atom"]] for q in p])
    out = {}
    for lo, hi in AB_BINS:
        e = d[(m >= lo) & (m < hi)] if d.size else d
        if e.size:
            med = float(np.median(e))
            out[f"{lo:g}-{hi:g}"] = {"n": int(e.size), "bias": med, "nmad": float(1.4826 * np.median(np.abs(e - med))),
                                     "outliers": float(np.mean(np.abs(e) > 0.15))}  # fmt: skip
    return out


def offset_removed_scores(per_atom: list[dict[str, Any]], ab: np.ndarray, *, splits: int = 200) -> dict[str, Any]:  # fmt: skip
    """Spec-z scores with one common redshift offset taken out. A blind fit takes its redshift zero point from
    its starting templates, so a shared offset in ln(1 + z) is one number, not a failure of single redshifts, but
    it can push every galaxy past |dz| > 0.15. The offset is the median over one half of the spec-z and is scored
    on the other half, both ways, averaged over `splits` fixed random halves. For all matched galaxies (z > 0.05)
    and for those brighter than AB 19."""

    def score(p: list[dict[str, Any]]) -> dict[str, Any]:
        if len(p) < 4:
            return {"n": len(p)}
        x = np.array([math.log((1 + q["z_hat"]) / (1 + q["z_spec"])) for q in p])
        rng, h = np.random.default_rng(0), x.size // 2
        off, nmad, out = [], [], []
        for _ in range(splits):
            i = rng.permutation(x.size)
            for fit, test in ((i[:h], i[h:]), (i[h:], i[:h])):
                o = np.median(x[fit])
                e = np.expm1(x[test] - o)
                off.append(o)
                nmad.append(1.4826 * np.median(np.abs(e - np.median(e))))
                out.append(np.mean(np.abs(e) > 0.15))
        return {"n": int(x.size), "offset": float(np.expm1(np.mean(off))), "nmad": float(np.mean(nmad)),
                "outliers": float(np.mean(out))}  # fmt: skip

    p = [q for q in per_atom if q["z_spec"] > 0.05 and q["z_hat"] > -1]
    return {"all": score(p), "ab_below_19": score([q for q in p if ab[q["atom"]] < 19])}


def _source_lines(arm: str, s: dict[str, Any], zb: dict[str, Any]) -> list[str]:
    lines = [
        f"[sources] {arm}: top 1% of sources hold {s['share_of_top_1pct_sources']:.0%} of the held-out chi2"
    ]
    for c in ("star", "galaxy"):
        for k, v in s[c].items():
            if v["n"]:
                vs = (f", better than frozen {v['better_than_ref']:.0%} (chi2 ratio {v['median_chi2_ratio']:.3f})"
                      if "better_than_ref" in v else "")  # fmt: skip
                lines.append(f"[sources] {arm} {c} AB {k}: n {v['n']}, chi2/row {v['chi2_per_row']:.2f} (median "
                             f"{v['median_chi2_per_row']:.2f}), share {v['share']:.0%}, residual {v['median_resid_frac']:.1%}{vs}")  # fmt: skip
    if zb:
        lines.append(f"[sources] {arm} spec-z by AB: " + "; ".join(
            f"{k} n {v['n']} nmad {v['nmad']:.3f} out {v['outliers']:.0%} bias {v['bias']:+.3f}" for k, v in zb.items()))  # fmt: skip
    return lines


def run_fit(a: argparse.Namespace) -> None:
    import spectral_fit as sf
    from learned_rest_frame import LearnedRestFrameSpectra, PopulationFitConfig
    from published_templates import SHIPPED, SPLIT, published_start, shape_kinds
    from smacs_templates import make_smacs_four_latent_spectral_model
    from specz_xmatch import match_atoms_to_specz, redshift_scores
    from pair_system import pair_responses
    from spherex_joint_operator import make_shared_ln_lambda_grid

    out = Path(a.out)
    res = Path(a.results_dir) if a.results_dir else out
    res.mkdir(parents=True, exist_ok=True)
    dev = a.device
    f64 = torch.float64
    sel = _selection(out)
    scene = Scene.load(a.scene)
    kept = sel["kept"]
    N = int(kept.size)
    frames = [str(f) for f in sel["frames"]]
    held_of = dict(zip(frames, sel["heldout"].tolist()))
    tr_files = _unit_files(out, [f for f in frames if not held_of[f]])
    ho_files = _unit_files(out, [f for f in frames if held_of[f]])
    log(
        f"{len(tr_files)} training and {len(ho_files)} held-out frames with units; {N} atoms"
    )
    us_tr, us_ho = _unit_stats(tr_files), _unit_stats(ho_files)
    sc_tr, prior_sc = unit_scales(us_tr)
    sc_ho, _ = unit_scales(us_ho, prior=prior_sc)
    scale_info = _scale_summary(tr_files, us_tr, sc_tr, prior_sc)
    log(f"cell variance scales: prior (d0 {prior_sc[0]:.3g}, s0^2 {prior_sc[1]:.4g}); training quantiles "
        f"{scale_info['quantiles_10_50_90_99']}; held-out median "
        f"{float(np.median(np.concatenate(sc_ho))) if sc_ho else float('nan'):.3f}")  # fmt: skip
    log(f"cell chi2/dof medians by detector: {scale_info['median_s2_by_detector']}")
    pixel_scales = sc_tr, sc_ho
    if a.repeat_weights:
        sc_tr, sc_ho, scale_info["repeat_weights"] = repeat_weights(tr_files, sc_tr, ho_files, sc_ho, a.workers)  # fmt: skip
    fit_prior = make_prior(_sel_prior(sel), scene, out, delta=float(sel["delta"]),
                           templates=a.prior_templates, device="cpu")  # fmt: skip
    cal = calibration_check(tr_files, pixel_scales[0], fit_prior, is_star=scene.is_star, sample=a.cal_frames,
                            snr_min=a.cal_snr)  # fmt: skip
    for line in _cal_lines(cal):
        log(line)
    ln_lam, d_ln = make_shared_ln_lambda_grid(lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=f64,
                                              device=dev)  # fmt: skip
    ref_rest = torch.linspace(
        math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=f64, device=dev
    )
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref_rest)
    t0 = time.perf_counter()
    sne, start = build_equations(
        tr_files, sc_tr, N, ln_lam, d_ln, shard=a.shard_frames, device=dev
    )
    log(f"normal equations: {sne.n_pairs} pairs, {sne.n_rows} rows, {int(sne.bi.numel()) - N} blend blocks, "
        f"band {tuple(sne.band.shape)} ({sne.band.numel() * 8 / 1e9:.2f} GB), {time.perf_counter() - t0:.0f} s")  # fmt: skip
    ho, ho_owner = heldout_system(ho_files, sc_ho, N, dev)
    ab = ab_mag(fit_prior(kept, np.full(N, 1.6))[0])
    star = np.asarray(scene.is_star, bool)[kept]
    log(f"held-out: {ho.n_pairs if ho else 0} pairs in {ho.n_units if ho else 0} units")
    truth = specz_truth(a, scene)
    matches = match_atoms_to_specz(scene.xy_arcsec[kept], truth, ra0_deg=scene.ra0, dec0_deg=scene.dec0,
                                   radius_arcsec=a.match_radius) if truth["objects"] else {}  # fmt: skip
    n_all, matches = len(matches), matched_with_data(matches, sne.v)
    known = {i: m["z_spec"] for i, m in matches.items() if m["z_spec"] > 0.05}
    log(f"spec-z: {len(truth['objects'])} objects, {n_all} matched to atoms, {n_all - len(matches)} of them without "
        f"training data and left out, {len(known)} of the rest at z > 0.05")  # fmt: skip

    # a Gaia astrometric star is in the Galaxy: its redshift is known without a spectrum
    gaia_z0 = {int(i): 0.0 for i in np.flatnonzero(star)} if a.star_z0 else {}
    if gaia_z0:
        log(f"{len(gaia_z0)} Gaia stars held at redshift 0 in every arm")
    common = dict(rounds=a.rounds, polish_steps=a.steps, roughness=a.roughness, tau_max=a.tau_max,
                  start="deblended", verbose=True)  # fmt: skip

    def hand():
        return make_smacs_four_latent_spectral_model(dtype=f64, device=dev)

    def learned_model():
        return LearnedRestFrameSpectra.from_templates(
            hand(), parameterization=a.parameterization
        )

    def heldout_score(model, fit) -> dict[str, Any]:
        if ho is None:
            return {}
        with torch.no_grad():
            s = sf.spectra(model, fit["z"], fit["tau"], **kw)
            S = pair_responses(s, ln_lam, d_ln, ho.atom, ho.c, ho.sig)
            r2 = ho.residual(ho.fluxes(S, fit["w"])) ** 2
        e = torch.bincount(ho.row_exp, r2, minlength=ho.n_exp).cpu().numpy()
        y2 = float((ho.y * ho.y).sum())
        rows = torch.bincount(ho.row_exp, minlength=ho.n_exp).cpu().numpy()
        own = torch.as_tensor(ho_owner, device=r2.device)[ho.row_unit]
        # the same residuals on the pixel-noise weights alone, as runs 1-3 were scored
        by_unit = torch.bincount(ho.row_unit, r2, minlength=ho.n_units).cpu().numpy()
        raw = float((by_unit * np.concatenate(sc_ho) / np.concatenate(pixel_scales[1])).sum())  # fmt: skip
        per_source.update(
            chi2=torch.bincount(own, r2, minlength=N).cpu().numpy(),
            null=torch.bincount(own, ho.y * ho.y, minlength=N).cpu().numpy(),
            rows=torch.bincount(own, minlength=N).cpu().numpy(),
        )
        return {
            "chi2_per_row": float(e.sum() / max(rows.sum(), 1)),
            "null_per_row": y2 / max(rows.sum(), 1),
            "chi2_total": float(e.sum()),
            "chi2_per_row_pixel_noise": raw / max(rows.sum(), 1),
            "median_exposure_chi2_per_row": float(np.median(e / np.maximum(rows, 1))),
            "rows": int(rows.sum()),
        }

    u_grid = torch.linspace(*REST_U_GRID, dtype=f64, device=dev)
    board: dict[str, Any] = {}
    record: dict[str, Any] = {"args": vars(a), "n_atoms": N, "n_train": len(tr_files), "n_heldout": len(ho_files),
                              "var_scale_prior": list(prior_sc), "var_scales": scale_info, "calibration": cal, "n_specz_matched": len(matches), "arms": {}}  # fmt: skip
    densities: dict[str, np.ndarray] = {"u": u_grid.cpu().numpy()}
    per_source: dict[str, np.ndarray] = {}
    frozen_chi2: dict[str, np.ndarray] = {}  # by starting spectra: each arm against its own frozen one  # fmt: skip
    kinds, split_star = shape_kinds(SPLIT), None
    for arm in a.arms:
        t_arm = time.perf_counter()
        base, shapes, start_k = parse_arm(arm)
        if shapes == "hand":
            make = learned_model
        else:
            path = SPLIT if shapes == "split" else SHIPPED
            make = functools.partial(published_start, path, device=dev, attenuation_of=hand())  # fmt: skip
        if start_k and base != "learned":
            raise SystemExit(f"{arm}: only the learned arm repeats from another start")
        log(f"=== arm {arm} ===")
        per_source.clear()
        use, stars_z0 = None, gaia_z0
        if shapes == "split":
            if split_star is None:
                split_star = star | unlisted_stars(
                    make(), sne, start, kinds, star, np.asarray(scene.is_point, bool)[kept],
                    cfg=PopulationFitConfig(learn_templates=False, **common), kw=kw)  # fmt: skip
                new = split_star & ~star
                log(f"{int(new.sum())} point sources outside Gaia fitted as stars; {sum(new[i] for i in known)} of the "
                    f"{len(known)} spec-z galaxies among them")  # fmt: skip
                record["n_unlisted_stars"] = int(new.sum())
            use = own_latents(split_star, kinds, dev)
            stars_z0 = {int(i): 0.0 for i in np.flatnonzero(split_star)}
        arm_known = {i: z for i, z in known.items() if i not in stars_z0}
        if base == "frozen":
            model = hand() if shapes == "hand" else make()
            fit = sf.fit_population(model, sne, cfg=PopulationFitConfig(learn_templates=False, **common),
                                    start_sne=start, anchors=stars_z0, use=use, log=log, **kw)  # fmt: skip
            z_score, score = fit["z"], heldout_score(model, fit)
        elif base == "learned":
            model = make()
            if start_k:
                jitter_templates(model, a.start_jitter, start_k)
            # no warmup on the stars alone: every source shapes the templates from the first round
            fit = sf.fit_population(model, sne, cfg=PopulationFitConfig(learn_templates=True, gauge=a.gauge,
                                    seed=start_k, anchor_warmup=0, **common), start_sne=start, gauge_ref=make(),
                                    anchors=stars_z0, use=use, log=log, **kw)  # fmt: skip
            z_score, score = fit["z"], heldout_score(model, fit)
        elif base == "learned_anchored":
            if len(arm_known) < 2 * a.folds:
                log(
                    f"skip {arm}: {len(arm_known)} spec-z matches is too few for {a.folds} folds"
                )
                continue
            cf = sf.cross_fit_anchored(make, sne, arm_known, cfg=PopulationFitConfig(
                learn_templates=True, gauge=0.0, **common), n_folds=a.folds, start_sne=start, fixed_z=stars_z0,
                use=use, log=log, **kw)  # fmt: skip
            z_score = cf["z"]
            # held-out scores from refits without anchors on each fold's templates (no spec-z used)
            rows, folds_ps = [], []
            for fi, ft in enumerate(cf["fits"]):
                m = ft["model"]
                refit = sf.fit_population(m, sne, cfg=PopulationFitConfig(learn_templates=False, **common),
                                          start_sne=start, anchors=stars_z0, use=use, log=log, **kw)  # fmt: skip
                rows.append(heldout_score(m, refit))
                folds_ps.append({k: v.copy() for k, v in per_source.items()})
                densities[f"{arm}_fold{fi}"] = (
                    m.rest_density(u_grid).detach().cpu().numpy()
                )
            score = (
                {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                if rows and rows[0]
                else {}
            )
            per_source.update(
                {k: np.mean([f[k] for f in folds_ps], 0) for k in folds_ps[0]}
                if folds_ps[0]
                else {}
            )
            model, fit = cf["fits"][0]["model"], cf["fits"][0]
        else:
            raise SystemExit(f"unknown arm {arm}")
        zs = z_score.detach().cpu().numpy()
        sz = (
            redshift_scores({i: float(zs[i]) for i in matches}, matches)
            if matches
            else {}
        )
        rec = {"heldout": score, "specz": {k: v for k, v in sz.items() if k != "per_atom"},
               "specz_per_atom": sz.get("per_atom", []), "wall_s": time.perf_counter() - t_arm}  # fmt: skip
        if (
            base == "frozen"
        ):  # the hand templates as the learned arms start from them (same grid, same norm)
            densities[arm] = make().rest_density(u_grid).detach().cpu().numpy()
        elif base == "learned":
            densities[arm] = model.rest_density(u_grid).detach().cpu().numpy()
            np.savez(
                res / f"model_{arm}.npz",
                **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
            )
        if per_source:
            if base == "frozen":
                frozen_chi2[shapes] = per_source["chi2"].copy()
            rec["by_source"] = source_summary(**per_source, ab=ab, star=star,
                                              ref=None if base == "frozen" else frozen_chi2.get(shapes))  # fmt: skip
            rec["specz_by_ab"] = specz_by_ab(rec["specz_per_atom"], ab)
            for line in _source_lines(arm, rec["by_source"], rec["specz_by_ab"]):
                log(line)
        extra: dict[str, np.ndarray] = {}
        if (
            a.field_prior and base != "learned_anchored"
        ):  # its redshifts come from several fits
            held0 = np.zeros(N, bool)
            held0[list(stars_z0)] = True
            fp = field_prior_redshifts(model, sne, fit, ab, ~held0, tau_grid=PopulationFitConfig().tau_grid, kw=kw,
                                       use=use)  # fmt: skip
            extra = {"z_field_prior": fp["z"], "peak_probability": fp["peak_probability"],
                     "field_prior_p_z": fp["p_z"], "field_prior_ab_edges": fp["ab_edges"]}  # fmt: skip
            sp = redshift_scores({i: float(fp["z"][i]) for i in matches}, matches) if matches else {}  # fmt: skip
            pa = sp.get("per_atom", [])
            sure = [q for q in pa if fp["peak_probability"][q["atom"]] > 0.9]
            rec["field_prior"] = {"n": fp["n"], "log_evidence": fp["log_evidence"], "specz_per_atom": pa,
                                  "specz": {k: v for k, v in sp.items() if k != "per_atom"},
                                  "specz_by_ab": specz_by_ab(pa, ab), "specz_by_ab_sure": specz_by_ab(sure, ab),
                                  "specz_offset_removed": offset_removed_scores(pa, ab)}  # fmt: skip
            log(f"[field prior] {arm}: learned from {fp['n']} galaxies, ln evidence {fp['log_evidence'][0]:.1f} -> "
                f"{fp['log_evidence'][-1]:.1f}")  # fmt: skip
            for name, by in (("all", "specz_by_ab"), ("P > 0.9", "specz_by_ab_sure")):
                log(f"[field prior] {arm} spec-z by AB, {name}: " + "; ".join(
                    f"{k} n {v['n']} nmad {v['nmad']:.4f} out {v['outliers']:.1%} bias {v['bias']:+.3f}"
                    for k, v in rec["field_prior"][by].items()))  # fmt: skip
        np.savez(res / f"fit_{arm}.npz", kept=kept, z=zs, tau=fit["tau"].detach().cpu().numpy(),
                 w=fit["w"].detach().cpu().numpy(), ab=ab, is_star=star,
                 fitted_as_star=split_star if shapes == "split" else np.zeros(N, bool),
                 **extra, **{f"heldout_{k}": v for k, v in per_source.items()})  # fmt: skip
        record["arms"][arm] = rec
        rec["specz_offset_removed"] = offset_removed_scores(rec["specz_per_atom"], ab)
        g = rec["specz"].get("galaxies", {})
        board[arm] = {"heldout_chi2_per_row": score.get("chi2_per_row"), "heldout_null_per_row": score.get("null_per_row"),
                      "specz_n": g.get("n"), "specz_nmad": g.get("nmad"), "specz_outliers": g.get("outlier_frac_0p15"),
                      "specz_bias": g.get("median_dz"), "specz_offset_removed": rec["specz_offset_removed"]}  # fmt: skip
        log(f"{arm}: {json.dumps(board[arm])} ({rec['wall_s']:.0f} s)")
        record["scoreboard"] = board
        (res / "scoreboard.json").write_text(json.dumps(record, indent=1, default=str))
        np.savez(res / "templates.npz", **densities)
    for arm, r in board.items():
        log(f"[scoreboard] {arm}: held-out chi2/row {r['heldout_chi2_per_row']} (null {r['heldout_null_per_row']}); "
            f"spec-z n {r['specz_n']} nmad {r['specz_nmad']} outliers {r['specz_outliers']} bias {r['specz_bias']}"
            + "".join(f"; {k}, offset {v['offset']:+.3f} removed: n {v['n']} nmad {v['nmad']:.3f} outliers {v['outliers']:.1%}"
                      for k, v in r["specz_offset_removed"].items() if "offset" in v))  # fmt: skip


# ====================================================================================== command line
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["select", "units", "fit", "calibrate"])
    ap.add_argument("--scene", required=True, help="catalog_scene .npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-dir", default="")
    ap.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0: every frame; else that many, evenly spaced",
    )
    ap.add_argument("--heldout-frac", type=float, default=0.1)
    ap.add_argument("--region-deg", type=float, default=0.25)
    ap.add_argument("--snr-min", type=float, default=5.0)
    ap.add_argument(
        "--n-eff", type=float, default=0.0, help="0: training frames / 102 channels"
    )
    ap.add_argument("--kappa", type=float, default=0.3)
    ap.add_argument("--half", type=int, default=4)
    ap.add_argument("--promote-frames", type=int, default=16)
    ap.add_argument("--promote-rounds", type=int, default=3)
    ap.add_argument("--promote-margin-deg", type=float, default=0.05)
    ap.add_argument(
        "--worker", default="0/1", help="I/N: this worker's share of the frames"
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shard-frames", type=int, default=256)
    ap.add_argument("--arms", nargs="+", default=["frozen", "learned", "learned_anchored"],
                    help="ARM+pub: templates from published spectra; ARM+split: the same, stars and galaxies apart; learned@K: another start (jittered, seed K)")  # fmt: skip
    ap.add_argument("--repeat-weights", action="store_true",
                    help="fit: weigh each cell by its agreement with the same source in other frames (cell_consensus)")  # fmt: skip
    ap.add_argument("--workers", type=int, default=1, help="fit --repeat-weights: processes reading cells")  # fmt: skip
    ap.add_argument("--field-prior", action="store_true",
                    help="also score redshifts under a prior on (z, dust, mix) learned from the field (population_prior)")  # fmt: skip
    ap.add_argument("--star-z0", action="store_true",
                    help="fit: hold Gaia's astrometric stars at redshift 0 in every arm")  # fmt: skip
    ap.add_argument("--start-jitter", type=float, default=0.2,
                    help="learned@K: standard deviation of the start's smooth ln-density perturbation")  # fmt: skip
    ap.add_argument("--results-dir", default="",
                    help="fit: where fits, templates and scoreboard go (default --out, which holds the units)")  # fmt: skip
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--roughness", type=float, default=1.0)
    ap.add_argument("--gauge", type=float, default=10.0)
    ap.add_argument("--tau-max", type=float, default=1.2)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--parameterization", choices=["direct", "field"], default="direct")
    ap.add_argument(
        "--zensus", default="", help="zensus HATS catalogue (release 20261019)"
    )
    ap.add_argument("--wspec-min", type=float, default=0.9)
    ap.add_argument(
        "--specz-json", default="", help='{"objects": [{ra, dec, z}]} instead of zensus'
    )
    ap.add_argument("--match-radius", type=float, default=1.0, help="arcsec")
    ap.add_argument(
        "--cal-frames",
        type=int,
        default=200,
        help="training frames the calibration check reads",
    )
    ap.add_argument(
        "--cal-snr",
        type=float,
        default=20.0,
        help="predicted S/N of the sources it compares",
    )
    ap.add_argument(
        "--cal-name",
        default="calibration.json",
        help="the calibrate stage's output file in --out",
    )
    ap.add_argument("--prior", choices=PRIOR_KINDS, default=None,
                    help="select: the neighbours' flux prior (default interp); units: instead of the "
                         "selection's (fit always uses the selection's)")  # fmt: skip
    ap.add_argument("--prior-tag", default="",
                    help="template priors kept as prior_<kind>_<tag>.npz (another scene of the same sources)")  # fmt: skip
    ap.add_argument(
        "--units-dir",
        default="units",
        help="units: where cells go; calibrate: which cells",
    )
    ap.add_argument("--units-cal-frames", type=int, default=0,
                    help="units: only the N training frames calibrate --cal-frames N reads from units/")  # fmt: skip
    ap.add_argument("--cal-common", action="store_true",
                    help="calibrate: every prior on the rows the first prior selects")  # fmt: skip
    ap.add_argument("--same-sources-as", default="",
                    help="units, calibrate: fail unless --scene holds this scene's sources in the same order")  # fmt: skip
    ap.add_argument("--priors", nargs="+", choices=PRIOR_KINDS, default=["interp"],
                    help="calibrate: the priors to check (the first one's summary is the top level)")  # fmt: skip
    ap.add_argument("--prior-templates", default="",
                    help="templates.npz with the learned densities (default: --out/templates.npz)")  # fmt: skip
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    {
        "select": run_select,
        "units": run_units,
        "fit": run_fit,
        "calibrate": run_calibrate,
    }[a.stage](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
