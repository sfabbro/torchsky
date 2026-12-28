"""Where does the held-out light that no arm explains come from? (track A NEP; text and JSON summaries only)

The repeat check (27 Dec 2026) found 1% of the sources holding 92-94% of the held-out chi2, many with ~100%
residuals and the same chi2 in every arm: not a spectrum problem. This looks at single cells (a source in one
frame) of the frames a run already made cells for, and asks three things.

1. Is it a few cells? The arms' residuals per held-out cell (`arm_cell_chi2`), their share of the chi2 by rank,
   by frame, by the cell's residual degrees of freedom and by its variance scale.
2. Does the light repeat? Each cell's owner flux (free fit) against the same source at the same wavelength in
   other frames (`consensus`), a comparison that uses no template and no redshift. A cell far off it is seen in
   one frame only (a cosmic ray, persistence, a moving object, a bad cell); agreement puts the light in the sky.
   Removing the inconsistent cells and scoring the arms again says how much of the error they carry. For bright
   sources the same comparison gives the flux error that is not pixel noise (`repeatability`): the floor below
   which no template can be expected to fit.
3. What do the pixels show? For the worst cells, the Level-2 flags around the source by name (the masked and the
   kept ones) against control cells of the same frames, and how compact and how centred the light is.

Reads --out (kept.npz, units/), --fit-dir (fit_<arm>.npz, model_learned.npz) and the Level-2 frames; writes only
--report (JSON) and its log lines.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import spherex_units as su
import torch
import track_a_nep as T
from catalog_scene import Scene

LAM_TOL = 0.03  # consensus cells lie within this relative wavelength of each other (~1 SPHEREx channel)
PULLS = (5.0, 10.0, 30.0, 100.0)


def log(msg: str) -> None:
    print(f"[light {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ================================================================================ cells
def cell_table(path: str) -> dict[str, np.ndarray]:
    """One frame's cells: owner atom, wavelength, the owner's free flux and its error on the unscaled pixel
    noise, and the cell's free-fit chi2, dof, rows, fitted atoms and marginalised neighbours."""
    _, units, _ = su.load_units(path)
    out = []
    for u in units:
        io = np.flatnonzero(u["atoms"] == u["cell"])
        f = sig = lam = math.nan
        if io.size == 1:
            k, L = int(io[0]), u["L"]
            lam = float(u["lam_um"][k])
            if L.shape[1] == 1:
                g = float((L * L).sum())
                f, sig = float(L[:, 0] @ u["y"]) / g, 1.0 / math.sqrt(g)
            else:  # the pseudo-inverse: a cell may hold fewer rows than fitted atoms
                Gi = np.linalg.pinv(L.T @ L, rcond=1e-10, hermitian=True)
                f, sig = float(Gi[k] @ (L.T @ u["y"])), math.sqrt(max(Gi[k, k], 0.0))
        out.append((u["cell"], lam, f, sig, u["chi2"], u["dof"], len(u["y"]), len(u["atoms"]), u["n_nb"]))  # fmt: skip
    a = np.array(out, np.float64).reshape(-1, 9)
    keys = ("atom", "lam", "f", "sig", "chi2", "dof", "rows", "n_fit", "n_nb")
    return {k: a[:, i] for i, k in enumerate(keys)}


def _stats(path: str) -> tuple[np.ndarray, np.ndarray]:
    return T._unit_stats([Path(path)])[0]


def over_files(fn: Any, files: list[Path], workers: int) -> list[Any]:
    """[fn(path)] over the files, in order, on `workers` fresh processes (spawned: torch threads and fork do
    not mix)."""
    paths = [str(p) for p in files]
    if workers <= 1:
        return [fn(p) for p in paths]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        return list(ex.map(fn, paths, chunksize=8))


def cells_of(
    files: list[Path], scales: list[np.ndarray], workers: int
) -> dict[str, np.ndarray]:
    """`cell_table` of every file, concatenated in order, with `file` (index) and `scale`."""
    tabs = over_files(cell_table, files, workers)
    out = {k: np.concatenate([t[k] for t in tabs]) for k in tabs[0]}
    out["file"] = np.repeat(np.arange(len(files)), [t["atom"].size for t in tabs])
    out["scale"] = np.concatenate(scales)
    return out


def consensus(ref: dict[str, np.ndarray], q: dict[str, np.ndarray], *, lam_tol: float = LAM_TOL,
              rows: np.ndarray | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """For each cell of `q`, the same atom's cells in `ref` within `lam_tol` in relative wavelength: their number
    `n`, median flux `med` and the robust scatter `mad` (1.4826 MAD), and the cell's `pull`
    (f - med) / sqrt(scale sig^2 + mad^2 + 1.57 mad^2 / n) (the last term: the median's own error). `rows`: `q` holds
    these rows of `ref`, and each is left out of its own consensus. NaN with fewer than 3 cells."""
    n_q = q["atom"].size
    n, med, mad = np.zeros(n_q, np.int64), np.full(n_q, np.nan), np.full(n_q, np.nan)
    good = np.flatnonzero(np.isfinite(ref["f"]) & (ref["sig"] > 0))
    order = good[np.lexsort((ref["lam"][good], ref["atom"][good]))]
    atom, lam, f = ref["atom"][order], ref["lam"][order], ref["f"][order]
    start = {int(a): i for a, i in zip(*np.unique(atom, return_index=True))}
    stop = {int(a): i for a, i in zip(atom, np.arange(1, atom.size + 1))}
    for i in np.flatnonzero(np.isfinite(q["lam"])):
        a = int(q["atom"][i])
        if a not in start:
            continue
        s, e = start[a], stop[a]
        lo = s + np.searchsorted(lam[s:e], q["lam"][i] * (1 - lam_tol))
        hi = s + np.searchsorted(lam[s:e], q["lam"][i] * (1 + lam_tol), side="right")
        v = f[lo:hi]
        if rows is not None:
            v = v[order[lo:hi] != rows[i]]
        n[i] = v.size
        if v.size >= 3:
            med[i] = np.median(v)
            mad[i] = 1.4826 * np.median(np.abs(v - med[i]))
    err2 = q["scale"] * q["sig"] ** 2 + mad**2 * (1 + 1.57 / np.maximum(n, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        pull = (q["f"] - med) / np.sqrt(err2)
    return {"n": n, "med": med, "mad": mad, "pull": pull}


# ================================================================================ the arms on single cells
def arm_cell_chi2(files, scales, n_atoms: int, fit_dir: Path, arms: list[str]) -> dict[str, np.ndarray]:  # fmt: skip
    """Per arm, the scaled held-out chi2 of every cell (the scoreboard's, before summing); `null`: the light."""
    import spectral_fit as sf
    from learned_rest_frame import LearnedRestFrameSpectra
    from pair_system import pair_responses
    from smacs_templates import make_smacs_four_latent_spectral_model
    from spherex_joint_operator import make_shared_ln_lambda_grid

    f64 = torch.float64
    ho, _ = T.heldout_system(files, scales, n_atoms, "cpu")
    ln_lam, d_ln = make_shared_ln_lambda_grid(lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=f64)  # fmt: skip
    ref = torch.linspace(math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=f64)
    out = {"null": torch.bincount(ho.row_unit, ho.y**2, minlength=ho.n_units).numpy()}
    for arm in arms:
        hand = make_smacs_four_latent_spectral_model(dtype=f64)
        if arm == "frozen":
            model = hand
        else:
            model = LearnedRestFrameSpectra.from_templates(hand)
            with np.load(fit_dir / f"model_{arm}.npz") as z:
                model.load_state_dict({k: torch.as_tensor(z[k]) for k in z.files})
        with np.load(fit_dir / f"fit_{arm}.npz") as z:
            zz, tau, w = (torch.as_tensor(z[k], dtype=f64) for k in ("z", "tau", "w"))
            total = (
                float(z["heldout_chi2"].sum()) if "heldout_chi2" in z.files else None
            )
        with torch.no_grad():
            s = sf.spectra(model, zz, tau, ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref)
            S = pair_responses(s, ln_lam, d_ln, ho.atom, ho.c, ho.sig)
            r2 = ho.residual(ho.fluxes(S, w)) ** 2
        out[arm] = torch.bincount(ho.row_unit, r2, minlength=ho.n_units).numpy()
        if total is not None and not math.isclose(out[arm].sum(), total, rel_tol=1e-6):
            raise SystemExit(f"{arm}: cells sum to {out[arm].sum():.6g}, the scoreboard to {total:.6g}")  # fmt: skip
    return out


def repeatability(q: dict[str, np.ndarray], con: dict[str, np.ndarray], group: np.ndarray, *, snr_min: float = 50.0) -> dict[str, Any]:  # fmt: skip
    """Per group, the robust fractional scatter of bright cells about their consensus, 1.4826 MAD((f - med) / med),
    over cells whose consensus flux is above `snr_min` pixel-noise errors, and the median noise share of it. It
    holds calibration, ePSF and blending errors and the spectrum's own slope within the wavelength tolerance."""
    noise = np.sqrt(q["scale"]) * q["sig"]
    ok = np.isfinite(con["med"]) & (con["n"] >= 10) & (con["med"] > snr_min * noise)
    out = {}
    for g in np.unique(group[ok]):
        s = ok & (group == g)
        r = (q["f"][s] - con["med"][s]) / con["med"][s]
        out[str(g)] = {"n": int(s.sum()), "scatter": float(1.4826 * np.median(np.abs(r - np.median(r)))),
                       "noise": float(np.median(noise[s] / con["med"][s]))}  # fmt: skip
    return out


def share_by(c: np.ndarray, value: np.ndarray, edges: tuple[float, ...]) -> dict[str, Any]:  # fmt: skip
    """The number of cells and share of the chi2 `c` in each bin of `value` ([a, b), the last one open)."""
    out = {}
    for lo, hi in zip(edges, (*edges[1:], math.inf)):
        s = (value >= lo) & (value < hi)
        out[f"{lo:g}-{hi:g}"] = {"n": int(s.sum()), "share": float(c[s].sum() / max(c.sum(), 1e-300))}  # fmt: skip
    return out


# ================================================================================ pixels
def flag_names(h2: dict[str, Any]) -> dict[int, str]:
    """{bit: name} of a Level-2 FLAGS header's MP_* cards."""
    return {int(v): k[3:] for k, v in h2.items() if k.startswith("MP_") and isinstance(v, (int, np.integer))}  # fmt: skip


def look_at_pixels(frame: str, xy: np.ndarray, ra0: float, dec0: float, half: int, n_control: int, seed: int) -> dict[str, Any]:  # fmt: skip
    """The box (nearest pixel +- `half`) around each tangent-plane position `xy` (n, 2) of one Level-2 frame: flag
    counts by name, and the light above the frame's sky in units of its noise: brightest kept pixel, its distance
    from the source [px], the share of the box's positive light in it (a point source: ~0.2-0.5, a hit pixel:
    ~1). `control`: the mean flag counts of `n_control` random boxes."""
    import torchfits
    from audit_headers_s2 import read_header_upper

    fr = T.load_frame(frame, ra0, dec0)
    names = flag_names(read_header_upper(frame, 2))
    flg = np.asarray(torchfits.read_tensor(frame, 2), np.int64)
    H, W = fr.y.shape
    sky, s = float(np.median(fr.y[fr.mask])), math.sqrt(fr.var0)

    def box(cx: float, cy: float) -> dict[str, Any]:
        x, y = int(round(cx)), int(round(cy))
        sl = (slice(max(y - half, 0), min(y + half + 1, H)), slice(max(x - half, 0), min(x + half + 1, W)))  # fmt: skip
        fl, ok, v = flg[sl], fr.mask[sl], (fr.y[sl] - sky) / s
        out: dict[str, Any] = {"n_pix": int(ok.size), "n_kept": int(ok.sum()),
                               "flags": {nm: int(((fl >> b) & 1).sum()) for b, nm in names.items() if ((fl >> b) & 1).any()}}  # fmt: skip
        if ok.any():
            t = np.where(ok, v, -np.inf)
            j, i = np.unravel_index(int(t.argmax()), t.shape)
            pos = np.where(ok, np.maximum(v, 0.0), 0.0).sum()
            out.update(peak_sigma=float(t[j, i]), peak_dist_px=float(math.hypot(i + sl[1].start - cx, j + sl[0].start - cy)),
                       peak_share=float(t[j, i] / max(pos, 1e-300)), n_above_10=int((t > 10).sum()),
                       peak_flags=[nm for b, nm in names.items() if (int(fl[j, i]) >> b) & 1])  # fmt: skip
        return out

    p, _ = fr.wcs.sky_to_pixel_and_jacobian(np.asarray(xy, np.float64))
    rng = np.random.default_rng(seed)
    ctl: dict[str, float] = {}
    for _ in range(n_control):
        b = box(rng.uniform(half, W - half - 1), rng.uniform(half, H - half - 1))
        for k, v in b["flags"].items():
            ctl[k] = ctl.get(k, 0.0) + v / n_control
    return {"boxes": [box(*q) for q in p], "control": ctl, "frame_sigma": s}


# ================================================================================ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True, help="the run folder (kept.npz, units/)")
    ap.add_argument("--fit-dir", required=True, help="fit_<arm>.npz and model_<arm>.npz")  # fmt: skip
    ap.add_argument("--arms", nargs="+", default=["frozen", "learned"])
    ap.add_argument("--report", required=True)
    ap.add_argument("--train-frames", type=int, default=0, help="0: every training frame")  # fmt: skip
    ap.add_argument("--train-cells", type=int, default=300000, help="training cells checked against the others")  # fmt: skip
    ap.add_argument("--worst", type=int, default=40, help="cells whose pixels are read")
    ap.add_argument("--control-boxes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, a.workers))
    out, fit_dir = Path(a.out), Path(a.fit_dir)
    sel, scene = T._selection(out), Scene.load(a.scene)
    kept, frames = sel["kept"], [str(f) for f in sel["frames"]]
    held_of = dict(zip(frames, sel["heldout"].tolist()))
    path_of = {T.frame_stem(f): f for f in frames}
    tr = T._unit_files(out, [f for f in frames if not held_of[f]])
    ho = T._unit_files(out, [f for f in frames if held_of[f]])
    sc_tr, prior = T.unit_scales(over_files(_stats, tr, a.workers))
    sc_ho, _ = T.unit_scales(over_files(_stats, ho, a.workers), prior=prior)
    if a.train_frames > 0:
        pick = T.even_pick(len(tr), a.train_frames)
        tr, sc_tr = [tr[i] for i in pick], [sc_tr[i] for i in pick]
    q = cells_of(ho, sc_ho, a.workers)
    ref = cells_of(tr, sc_tr, a.workers)
    log(f"{q['atom'].size} held-out cells in {len(ho)} frames, {ref['atom'].size} training cells in {len(tr)}")  # fmt: skip
    chi = arm_cell_chi2(ho, sc_ho, kept.size, fit_dir, a.arms)
    if chi["null"].size != q["atom"].size:
        raise SystemExit("cells and units differ in number")
    base = a.arms[0]
    c, rows = chi[base], q["rows"]
    rep: dict[str, Any] = {"args": vars(a), "n_cells": int(c.size), "n_frames": len(ho)}

    # 1. a few cells?
    top = np.argsort(-c)
    cum = np.cumsum(c[top]) / c.sum()
    rep["share_of_top_cells"] = {str(n): float(cum[min(n, c.size) - 1]) for n in (1, 3, 10, 30, 100, 300, 1000, 3000)}  # fmt: skip
    log(f"share of the held-out chi2 ({base}) in the worst cells: " + ", ".join(f"{k}: {v:.1%}" for k, v in rep["share_of_top_cells"].items()))  # fmt: skip
    fr = np.bincount(q["file"], c, minlength=len(ho))
    rep["share_of_top_frames"] = {str(n): float(np.sort(fr)[::-1][:n].sum() / c.sum()) for n in (1, 3, 10, 30)}  # fmt: skip
    log(f"in the worst frames of {len(ho)}: " + ", ".join(f"{k}: {v:.1%}" for k, v in rep["share_of_top_frames"].items()))  # fmt: skip
    rep["by_dof"] = share_by(c, q["dof"], (0, 1, 5, 10, 20, 40, 60))
    rep["by_scale"] = share_by(c, q["scale"], (1, 1.0001, 2, 10, 100, 1e4))
    for k in ("by_dof", "by_scale"):
        log(f"{k}: " + "; ".join(f"{b}: {v['n']} cells {v['share']:.1%}" for b, v in rep[k].items()))  # fmt: skip

    # 2. does the light repeat?
    con = consensus(ref, q)
    some = T.even_pick(ref["atom"].size, a.train_cells)
    con_tr = consensus(ref, {k: v[some] for k, v in ref.items()}, rows=some)
    has = np.isfinite(con["pull"])
    rep["consensus_cells"] = float(has.mean())
    sets = {"all": np.ones(c.size, bool)}
    for t in PULLS:
        sets[f"|pull|<{t:g}"] = ~(np.abs(con["pull"]) >= t)
    rep["scores"] = {}
    for name, s in sets.items():
        rec = {"cells": int(s.sum()), **{arm: float(chi[arm][s].sum() / rows[s].sum()) for arm in a.arms}}  # fmt: skip
        rep["scores"][name] = rec
        log(f"cells with {name}: {rec['cells']} ({s.mean():.3%}), chi2/row " + ", ".join(f"{arm} {rec[arm]:.3f}" for arm in a.arms))  # fmt: skip
    p_tr = np.abs(con_tr["pull"])
    rep["training_share_beyond"] = {f"{t:g}": float(np.nanmean(p_tr[np.isfinite(p_tr)] >= t)) for t in PULLS}  # fmt: skip
    rep["heldout_share_beyond"] = {f"{t:g}": float(np.mean(np.abs(con["pull"][has]) >= t)) for t in PULLS}  # fmt: skip
    log(f"consensus for {rep['consensus_cells']:.1%} of the held-out cells; beyond " + ", ".join(
        f"{k}: {rep['heldout_share_beyond'][k]:.3%} held out, {rep['training_share_beyond'][k]:.3%} training" for k in rep["training_share_beyond"]))  # fmt: skip

    ab = T.ab_mag(T.make_prior(T._sel_prior(sel), scene, out, delta=float(sel["delta"]), device="cpu")(kept, np.full(kept.size, 1.6))[0])  # fmt: skip
    atom = q["atom"].astype(np.int64)
    edges = np.array([0, 12, 14, 16, 18, 99])
    ab_bin = np.array([f"{lo}-{hi}" for lo, hi in zip(edges, edges[1:])])[np.clip(np.digitize(ab, edges) - 1, 0, 4)]  # fmt: skip
    kind = np.where(scene.is_star[kept], "star ", "galaxy ")
    det = np.array([T.detector(p.name) or "?" for p in ho])
    rep["repeatability"] = {"by_detector": repeatability(q, con, det[q["file"]]),
                            "by_source": repeatability(q, con, np.char.add(kind, ab_bin)[atom])}  # fmt: skip
    for k, v in rep["repeatability"].items():
        log(f"repeatability {k}: " + "; ".join(f"{g}: {r['scatter']:.1%} (noise {r['noise']:.1%}, n {r['n']})" for g, r in v.items()))  # fmt: skip

    # 3. the worst cells and their pixels
    worst = top[: a.worst]
    look: dict[int, dict[str, Any]] = {}
    ctl: dict[str, list[float]] = {}
    for fi in np.unique(q["file"][worst]):
        cells = worst[q["file"][worst] == fi]
        try:
            px = look_at_pixels(path_of[ho[fi].stem], scene.xy_arcsec[kept[q["atom"][cells].astype(int)]],
                                scene.ra0, scene.dec0, int(sel["half"]), a.control_boxes, int(fi))  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - one unreadable frame must not lose the rest; it is reported
            log(f"{ho[fi].stem}: pixels not read: {exc!r}")
            continue
        for i, b in zip(cells, px["boxes"]):
            look[int(i)] = b
        for k, v in px["control"].items():
            ctl.setdefault(k, []).append(v)
    n_fr = max(len(np.unique(q["file"][worst])), 1)
    rep["control_flags"] = {k: float(np.sum(v) / n_fr) for k, v in ctl.items()}
    log(f"flagged pixels per box, control: {({k: round(v, 2) for k, v in rep['control_flags'].items()})}")  # fmt: skip
    rep["worst"] = []
    for i in worst:
        r = {k: float(q[k][i]) for k in ("lam", "f", "sig", "chi2", "dof", "scale", "rows", "n_fit", "n_nb")}  # fmt: skip
        r.update(atom=int(q["atom"][i]), star=bool(scene.is_star[kept[int(q["atom"][i])]]), ab=float(ab[int(q["atom"][i])]),
                 frame=ho[q["file"][i]].stem, share=float(c[i] / c.sum()), seen_in=int(con["n"][i]), median=float(con["med"][i]),
                 scatter=float(con["mad"][i]), pull=float(con["pull"][i]), pixels=look.get(int(i)))  # fmt: skip
        rep["worst"].append(r)
        b = r["pixels"] or {}
        log(f"{r['share']:.2%} atom {r['atom']} {'star' if r['star'] else 'galaxy'} AB {r['ab']:.1f} {T.detector(r['frame'])} {r['lam']:.2f} um: "
            f"flux {r['f']:.3g} +- {r['sig']:.2g}, elsewhere {r['median']:.3g} +- {r['scatter']:.2g} ({r['seen_in']} frames), pull {r['pull']:.0f}; "
            f"dof {r['dof']:.0f}, scale {r['scale']:.3g}; peak {b.get('peak_sigma', math.nan):.0f} sigma at {b.get('peak_dist_px', math.nan):.1f} px "
            f"holding {b.get('peak_share', math.nan):.0%}, kept {b.get('n_kept')}/{b.get('n_pix')}, flags {b.get('flags')}")  # fmt: skip
    Path(a.report).write_text(json.dumps(rep, indent=1, default=str))
    log(f"-> {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
