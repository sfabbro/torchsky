"""Cells weighed by their agreement with the same source at the same wavelength in other frames."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cell_consensus as C  # noqa: E402


def _cells(n=6000, frac=0.0, noise=1.0, line=0.0, seed=0):
    """One bright atom (flux ~1000) and one faint (~3): continuum linear in wavelength, an optional line at 1.5 um,
    `frac` fractional flux error between frames, pixel noise `noise`."""
    rng = np.random.default_rng(seed)
    lam = rng.uniform(1.0, 2.0, 2 * n)
    atom = np.repeat([0.0, 1.0], n)
    shape = 0.8 + 0.2 * lam + line * np.exp(-0.5 * ((lam - 1.5) / 0.016) ** 2)
    f = np.where(atom == 0, 1000.0, 3.0) * shape * (1 + frac * rng.normal(size=2 * n))
    return {"atom": atom, "lam": lam, "bw": lam / 40.0, "f": f + noise * rng.normal(size=2 * n),
            "sig": np.full(2 * n, noise), "scale": np.ones(2 * n)}  # fmt: skip


def test_noise_alone_keeps_the_weights():
    c = _cells()
    con = C.consensus(c, c, rows=np.arange(c["f"].size))
    ok = np.isfinite(con["pull"])
    assert ok.mean() > 0.97 and 0.85 < con["pull"][ok].std() < 1.15
    s = C.repeat_scales(c, con)
    assert (s >= 1.0).all() and np.median(s) < 1.5


def test_between_frame_scatter_becomes_the_floor_of_a_bright_source():
    c = _cells(frac=0.03)
    con = C.consensus(c, c, rows=np.arange(c["f"].size))
    s, bright = C.repeat_scales(c, con), c["atom"] == 0
    assert (
        600 < np.median(s[bright]) < 1500
    )  # (3% of 1000)^2 = 900 in units of the pixel variance
    assert np.median(s[~bright]) < 1.5
    r = C.repeatability(c, con, c["atom"].astype(int))
    assert set(r) == {"0"} and abs(r["0"]["scatter"] - 0.03) < 0.005
    assert abs(r["0"]["noise"] - 0.001) < 2e-4


def test_a_cell_seen_once_loses_its_weight_and_a_line_does_not():
    c = _cells(line=0.5)
    c["f"][10] += 500.0
    con = C.consensus(c, c, rows=np.arange(c["f"].size))
    s = C.repeat_scales(c, con)
    assert con["pull"][10] > 20 and s[10] > 50 * np.median(s[c["atom"] == 0])
    peak = (c["atom"] == 0) & (np.abs(c["lam"] - 1.5) < 0.006)
    assert peak.sum() > 30 and np.median(np.abs(con["pull"][peak])) < 1.5
    held = {
        k: v[:3].copy() for k, v in c.items()
    }  # cells of other frames, and an atom no frame holds
    held["atom"][2] = 7.0
    held["f"][1] += 400.0
    h = C.consensus(c, held)
    assert h["n"][2] == 0 and np.isnan(h["pull"][2]) and h["pull"][1] > 20
    assert C.repeat_scales(held, h)[2] == 1.0


def test_light_on_a_joint_neighbour_costs_the_cell_its_weight():
    c = _cells()
    con = C.consensus(c, c, rows=np.arange(c["f"].size))
    faint = int(np.flatnonzero(c["atom"] == 1)[0])
    # the bright atom is fitted jointly in two cells of the faint one, once with a hit on it
    lam = c["lam"][[faint, faint + 1]]
    j = {"cell": np.array([faint, faint + 1]), "atom": np.zeros(2), "lam": lam, "bw": lam / 40.0,
         "f": 1000.0 * (0.8 + 0.2 * lam) + np.array([300.0, 0.0]), "sig": np.ones(2), "scale": np.ones(2)}  # fmt: skip
    a, b = C.repeat_scales(c, con), C.repeat_scales(c, con, (j, C.consensus(c, j)))
    assert b[faint] > 1000 * a[faint] and b[faint + 1] < 3 * a[faint + 1]
    assert np.array_equal(
        np.delete(a, [faint, faint + 1]), np.delete(b, [faint, faint + 1])
    )
