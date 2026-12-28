"""Does a source look the same in every frame that sees it at one wavelength? (track A)

SPHEREx visits a deep-field source at each wavelength in dozens of frames. Comparing a cell (one source in one frame)
with the same source's cells at the same wavelength needs no template, no redshift and no catalogue flux, so it
can weigh the data without favouring any arm of a fit:

  * the scatter between frames beyond the pixel noise is the flux error the pixel noise misses (calibration,
    ePSF, blending). It sets how well any spectrum can be expected to fit a bright source, which pixel noise
    alone puts far below 1%;
  * a cell far from the others holds light seen in one frame only (a particle hit, persistence, a moving object).

`consensus` measures both and `repeat_scales` turns them into a cell's variance scale: the pixel variance plus the
between-frame variance, times the inverse Student-t weight of the cell's departure from the other frames. There
is no rejection threshold.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import spherex_units as su

TOL_CHANNEL = 0.4  # cells within this fraction of the LVF's FWHM share a wavelength (a line stays resolved)
HALF_N = 20  # at most this many nearest cells on either side in wavelength
MIN_N = 8  # fewer cells than this make no consensus
T_NU = (
    4.0  # degrees of freedom of the Student-t, the usual choice for robust regression
)


CELL = ("atom", "lam", "bw", "f", "sig", "chi2", "dof", "rows", "n_fit", "n_nb")
JOINT = ("cell", "atom", "lam", "bw", "f", "sig")


def cell_table(path: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """One frame's cells: owner atom, its wavelength and bandwidth, its free flux and error on the unscaled pixel
    noise, and the cell's free-fit chi2, dof, rows, fitted atoms and marginalised neighbours. And the other atoms
    fitted jointly in those cells: the cell's index and their own wavelength, bandwidth, free flux and error."""
    _, units, _ = su.load_units(path)
    cells, joint = [], []
    for n, u in enumerate(units):
        L, atoms = u["L"], u["atoms"]
        if len(atoms) == 1:
            g = float((L * L).sum())
            f, sig = [float(L[:, 0] @ u["y"]) / g], [1.0 / math.sqrt(g)]
        else:  # the pseudo-inverse: a cell may hold fewer rows than fitted atoms
            Gi = np.linalg.pinv(L.T @ L, rcond=1e-10, hermitian=True)
            f, sig = Gi @ (L.T @ u["y"]), np.sqrt(np.maximum(np.diag(Gi), 0.0))
        own = (math.nan,) * 4
        for k, a in enumerate(atoms):
            row = (float(u["lam_um"][k]), float(u["bw_um"][k]), float(f[k]), float(sig[k]))  # fmt: skip
            if a == u["cell"]:
                own = row
            else:
                joint.append((n, a, *row))
        cells.append((u["cell"], *own, u["chi2"], u["dof"], len(u["y"]), len(atoms), u["n_nb"]))  # fmt: skip
    c = np.array(cells, np.float64).reshape(-1, len(CELL))
    o = np.array(joint, np.float64).reshape(-1, len(JOINT))
    return {k: c[:, i] for i, k in enumerate(CELL)}, {k: o[:, i] for i, k in enumerate(JOINT)}  # fmt: skip


def over_files(fn: Any, files: list[Path], workers: int) -> list[Any]:
    """[fn(path)] over the files, in order, on `workers` fresh processes (spawned: torch threads and fork do
    not mix), each with one BLAS thread."""
    paths = [str(p) for p in files]
    if workers <= 1:
        return [fn(p) for p in paths]
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {k: os.environ.get(k) for k in names}
    os.environ.update(dict.fromkeys(names, "1"))  # read by the children as they start
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            return list(ex.map(fn, paths, chunksize=8))
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def cells_of(files: list[Path], scales: list[np.ndarray], workers: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:  # fmt: skip
    """`cell_table` of every file, concatenated in order: the cells with `file` (index) and `scale`, and the joint
    atoms with `cell` (row in the cells) and their cell's `scale`."""
    tabs = over_files(cell_table, files, workers)
    n = np.array([c["atom"].size for c, _ in tabs])
    cells = {k: np.concatenate([c[k] for c, _ in tabs]) for k in CELL}
    cells["file"] = np.repeat(np.arange(len(files)), n)
    cells["scale"] = np.concatenate(scales)
    joint = {k: np.concatenate([o[k] for _, o in tabs]) for k in JOINT}
    first = np.repeat(np.cumsum(n) - n, [o["cell"].size for _, o in tabs])
    joint["cell"] = joint["cell"].astype(np.int64) + first
    joint["scale"] = cells["scale"][joint["cell"]]
    return cells, joint


def _row_median(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Median of each row's `n` finite entries (NaN elsewhere; n >= 1)."""
    s, r = np.sort(v, axis=1), np.arange(v.shape[0])  # NaN sorts last
    return 0.5 * (s[r, (n - 1) // 2] + s[r, n // 2])


def consensus(
    ref: dict[str, np.ndarray], q: dict[str, np.ndarray], *, rows: np.ndarray | None = None
) -> dict[str, np.ndarray]:  # fmt: skip
    """For each cell of `q`, the same atom's cells of `ref` at its wavelength (within TOL_CHANNEL of the LVF's FWHM,
    the HALF_N nearest on either side): their number `n`, median flux `med`, robust scatter `mad` (1.4826 MAD),
    `extra` = the scatter beyond their own noise, sqrt(max(mad^2 - median(scale sig^2), 0)), and the cell's `pull`,
    its distance from `med` over the root of its own noise, `extra` and the median's error in quadrature.
    `rows`: `q` holds these rows of `ref`, and each is left out of its own consensus. NaN below MIN_N cells."""
    n_q = q["atom"].size
    out = {k: np.full(n_q, np.nan) for k in ("med", "mad", "extra")}
    cnt = np.zeros(n_q, np.int64)
    good = np.flatnonzero(np.isfinite(ref["f"]) & (ref["sig"] > 0))
    order = good[np.lexsort((ref["lam"][good], ref["atom"][good]))]
    atom, lam, f = ref["atom"][order], ref["lam"][order], ref["f"][order]
    var = ref["scale"][order] * ref["sig"][order] ** 2
    qi = np.flatnonzero(np.isfinite(q["lam"]))
    qi = qi[np.argsort(q["atom"][qi], kind="stable")]
    cuts = np.flatnonzero(np.diff(q["atom"][qi])) + 1
    win = np.arange(-HALF_N, HALF_N + 1)
    for own in np.split(qi, cuts) if qi.size else []:
        a = q["atom"][own[0]]
        s, e = np.searchsorted(atom, a), np.searchsorted(atom, a, side="right")
        if e - s < MIN_N:
            continue
        lq = q["lam"][own]
        idx = s + np.searchsorted(lam[s:e], lq)[:, None] + win[None]
        ok = (idx >= s) & (idx < e)
        idx = np.clip(idx, s, e - 1)
        ok &= np.abs(lam[idx] - lq[:, None]) <= TOL_CHANNEL * q["bw"][own][:, None]
        if rows is not None:
            ok &= order[idx] != rows[own][:, None]
        n = ok.sum(1)
        cnt[own] = n
        g = n >= MIN_N
        if not g.any():
            continue
        own, idx, ok, n = own[g], idx[g], ok[g], n[g]
        v = np.where(ok, f[idx], np.nan)
        med = _row_median(v, n)
        mad = 1.4826 * _row_median(np.abs(v - med[:, None]), n)
        noise = _row_median(np.where(ok, var[idx], np.nan), n)
        out["med"][own], out["mad"][own] = med, mad
        out["extra"][own] = np.sqrt(np.maximum(mad**2 - noise, 0.0))
    err2 = q["scale"] * q["sig"] ** 2 + out["extra"] ** 2 + 1.57 * out["mad"] ** 2 / np.maximum(cnt, 1)  # fmt: skip
    with np.errstate(invalid="ignore", divide="ignore"):
        pull = (q["f"] - out["med"]) / np.sqrt(err2)
    return {"n": cnt, **out, "pull": pull}


def _t_factor(pull: np.ndarray) -> np.ndarray:
    """max((nu + pull^2) / (nu + 1), 1), the inverse Student-t weight; 1 without a consensus."""
    t = (T_NU + pull**2) / (T_NU + 1.0)
    return np.where(np.isfinite(t), np.maximum(t, 1.0), 1.0)


def repeat_scales(q: dict[str, np.ndarray], con: dict[str, np.ndarray],
                  joint: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = None) -> np.ndarray:  # fmt: skip
    """Each cell's variance scale with what the other frames say: (scale sig^2 + extra^2) / sig^2 for its owner,
    times the largest inverse Student-t weight among the atoms fitted in it (`joint`: the others and their own
    consensus; light on a neighbour spoils the neighbour's rows of the cell as well). A cell without a consensus
    keeps its scale."""
    with np.errstate(invalid="ignore", divide="ignore"):
        s = q["scale"] + (con["extra"] / q["sig"]) ** 2
    s = np.where(np.isfinite(s), s, q["scale"])
    t = _t_factor(con["pull"])
    if joint is not None:
        np.maximum.at(t, joint[0]["cell"], _t_factor(joint[1]["pull"]))
    return s * t


def repeatability(q: dict[str, np.ndarray], con: dict[str, np.ndarray], group: np.ndarray, *, snr_min: float = 50.0) -> dict[str, Any]:  # fmt: skip
    """Per group, over cells whose consensus flux is above `snr_min` pixel-noise errors: their number, the robust
    fractional scatter about the consensus, 1.4826 MAD((f - med) / med), and the median pixel noise over flux."""
    noise = np.sqrt(q["scale"]) * q["sig"]
    ok = np.isfinite(con["med"]) & (con["med"] > snr_min * noise)
    out = {}
    for g in np.unique(group[ok]):
        s = ok & (group == g)
        r = (q["f"][s] - con["med"][s]) / con["med"][s]
        out[str(g)] = {"n": int(s.sum()), "scatter": float(1.4826 * np.median(np.abs(r - np.median(r)))),
                       "noise": float(np.median(noise[s] / con["med"][s]))}  # fmt: skip
    return out
