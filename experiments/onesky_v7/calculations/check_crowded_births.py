"""A crowded star field far beyond the births budget: capped rounds against section 2.6 (no cap).

Simulated: N point sources with a steep flux law on a small detector, a kernel with rings and
spikes, 4 dithers to fit and a 5th held out. Not a result about the sky; it shows what the cap
and the stop rule do in the case where the number of sources is far above cap x rounds.

Run (Pixi, test environment; 2 threads):
    python check_crowded_births.py ROOT RUNS [SIZE [N_SOURCES [OUT.json [UNREGISTERED [N_TRAIN
                                    [MODEL_ERR_FRAC [GAIN_INV]]]]]]]
ROOT is `experiments/onesky_v7`; RUNS is a JSON list of [label, cap or null, rounds];
UNREGISTERED is a JSON list of training exposures displaced by (9, -6) pixels without the solver
being told. Results of 29 November 2026 are in appendix F.6 of `onesky.md`.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(sys.argv[1])
for p in (ROOT / "test2_solver", ROOT / "test1_f6"):
    sys.path.insert(0, str(p))

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from psf_models import make_nircam_synthetic_optical_psf  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
    model_variance,
    run_stage1_solver,
)

H = W = int(sys.argv[3]) if len(sys.argv) > 3 else 128
N_STARS = int(sys.argv[4]) if len(sys.argv) > 4 else 400
SCALE = 0.031
rng = np.random.default_rng(7)
MISREG = set(json.loads(sys.argv[6])) if len(sys.argv) > 6 else set()
basis = make_nircam_synthetic_optical_psf(
    band="F090W", oversample=4, half_native=10, n_zernike_modes=0, pupil_grid=128
)
half = 0.5 * SCALE * (W - 16)
pos = rng.uniform(-half, half, size=(N_STARS, 2))
# steep flux law: most sources faint, a few very bright (total flux units of the noise sigma)
flux = 30.0 * (1.0 - rng.uniform(0, 1, N_STARS)) ** (-1.0 / 1.2)
flux = np.minimum(flux, 3.0e4)
truth = SkyAtoms(
    pos_sky=pos,
    vel_sky=np.zeros((N_STARS, 2)),
    cov_sky=np.zeros((N_STARS, 2, 2)),
    is_point=np.ones(N_STARS, dtype=bool),
    weights=flux[:, None],
    birth_order=np.zeros(N_STARS, dtype=np.int64),
)
cfg_sim = Stage1Config(oversample=3, sigma_g=0.95)
dithers = ((0.0, 0.0), (0.37, -0.41), (-0.43, 0.29), (0.19, 0.48), (-0.21, -0.33))
N_TRAIN = int(sys.argv[7]) if len(sys.argv) > 7 else 4
ERR_FRAC = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
GAIN_INV = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
if N_TRAIN != 4:
    _rd = np.random.default_rng(23)
    dithers = tuple(
        (0.0, 0.0) if i == 0 else tuple(_rd.uniform(-0.5, 0.5, 2))
        for i in range(N_TRAIN + 1)
    )


def make_exposures():
    out = []
    r = np.random.default_rng(11)
    for i, (dx, dy) in enumerate(dithers):
        wcs = LinearTangentWCS(H=H, W=W, pix_scale_arcsec=SCALE, shift_pix=(dx, dy))
        op = FreeFormFFTF6(basis, H, W, oversample=3, sigma_g=0.95, dtype=torch.float64)
        e = ExposureSpec(
            name=f"d{i}",
            y=np.zeros((H, W)),
            mask=np.ones((H, W), dtype=bool),
            var0=np.ones((H, W)),
            basis=basis,
            wcs=wcs,
            f6_op=op,
        )
        if i in MISREG:
            # the data are displaced by (9, -6) pixels and the solver is not told
            e.wcs = LinearTangentWCS(
                H=H, W=W, pix_scale_arcsec=SCALE, shift_pix=(dx + 9.0, dy - 6.0)
            )
        clean = _render_exposure(truth, e, 2.5, cfg_sim)
        # true noise: 1 at the sky level, plus photon noise of what lies above it
        e.y = clean + r.normal(0.0, 1.0, size=(H, W)) * np.sqrt(
            1.0 + GAIN_INV * np.maximum(clean - 2.5, 0.0)
        )
        e.gain_inv, e.model_err_frac, e.var0_level = GAIN_INV, ERR_FRAC, 2.5
        e.wcs = wcs
        out.append(e)
    return out


def score(res, held, label, wall):
    a = res.atoms
    # completeness and spurious atoms against the truth (match within 1 pixel, brightest first)
    order = np.argsort(-flux)
    used = np.zeros(a.n_atoms, dtype=bool)
    found = np.zeros(N_STARS, dtype=bool)
    for j in order:
        if a.n_atoms == 0:
            break
        d = np.hypot(a.pos_sky[:, 0] - pos[j, 0], a.pos_sky[:, 1] - pos[j, 1]) / SCALE
        d[used] = np.inf
        i = int(np.argmin(d))
        if d[i] < 1.0:
            used[i] = True
            found[j] = True
    bright = flux > 200.0  # a source at more than about 60 sigma over 4 dithers
    # held-out exposure: one level fitted, reduced chi-square under the model variance
    sky = _render_exposure(a, held, 0.0, cfg_sim)
    bg = float(np.mean(held.y - sky))
    mu = sky + bg
    chi2 = float(np.mean((held.y - mu) ** 2 / model_variance(held, mu)))
    cert = res.stopping_certificate
    hist = res.history
    rec = {
        "label": label,
        "rounds": res.rounds,
        "stop_reason": cert["stop_reason"],
        "converged": res.converged,
        "atoms": a.n_atoms,
        "atoms_matched": int(used.sum()),
        "atoms_unmatched": int((~used).sum()),
        "truth_found": int(found.sum()),
        "truth_found_bright": int(found[bright].sum()),
        "truth_bright": int(bright.sum()),
        "max_excess": cert["max_trial_excess"],
        "heldout_red_chi2": chi2,
        "births_total": int(sum(h["n_new_atoms"] for h in hist)),
        "births_undone_total": int(sum(h["n_new_atoms_undone"] for h in hist)),
        "old_removed_total": int(sum(h["n_old_atoms_removed"] for h in hist)),
        "rounds_cap_reached": int(sum(h["births_cap_reached"] for h in hist)),
        "wall_s": wall,
        "per_round": [
            [
                h["n_candidates"],
                h["n_new_atoms"],
                h["n_new_atoms_undone"],
                h["n_old_atoms_removed"],
                h["n_atoms"],
                round(h["max_trial_excess"], 1),
                bool(h["weights_converged"]),
            ]
            for h in hist
        ],
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "per_round"}))
    print(
        "   per round [peaks, born, undone, old removed, atoms, excess, weights converged]:"
    )
    for row in rec["per_round"]:
        print("     ", row)
    sys.stdout.flush()
    return rec


results = []
runs = json.loads(sys.argv[2])
print(
    f"field {H}x{W}, {N_STARS} sources, {int((flux > 200).sum())} above 200, flux range {flux.min():.0f} to {flux.max():.0f}"
)
for label, cap, rounds in runs:
    exps = make_exposures()
    train, held = exps[:N_TRAIN], exps[N_TRAIN]
    cfg = Stage1Config(
        k_sigma=5.5,
        trial_orders_pix=(16.0, 8.0, 4.0, 0.0),
        max_rounds=rounds,
        max_births_per_round=cap,
        enable_slide=True,
        allow_size_open=True,
    )
    t0 = time.perf_counter()
    res = run_stage1_solver(train, cfg)
    results.append(score(res, held, label, time.perf_counter() - t0))
if len(sys.argv) > 5:
    Path(sys.argv[5]).write_text(json.dumps(results, indent=1))
