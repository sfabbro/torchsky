# Experiments

Research code under test. Nothing here is part of the `torchsky` package: it is
not installed, not in the sdist, not in the API manifest and not run by the main
test suite. Names and results may change without notice.

Work that proves itself is rebuilt as a module of `torchsky.experimental`, and
promoted from there (see `src/torchsky/experimental/__init__.py`).

How these approaches relate to those in torchsky, and to the goal of a learned, possibly
non-linear instrument, is in `docs/models/sky-instrument-noise.md`.

## `defects`

Where the work on `torchsky.experimental.defects` stands and what comes next (`HANDOFF.md`), and the scripts that
check the cosmic rays of MegaCam dark frames from which its network learned.

## `onesky_v7`

One sky fitted to many exposures and instruments, with learned rest-frame
spectra, and a self-supervised track beside it.

| Directory | Contents | Rebuilt in torchsky |
|---|---|---|
| `protocol_v2` | Header audit, train/tune/untouched splits, scorer | |
| `test1_f6` | Free-form PSF renderer | `torchsky.experimental.render` |
| `test2_solver` | Stage One solver, torchsky bridge, geometry and response fits, identifiability | `torchsky.experimental.scene_fit` (solver only, last in tag `v0.7.0`) |
| `test3_spectra` | Rest-frame spectra: frozen templates and learned, with spec-z anchors | |
| `test4_predictor`, `test5_depth_resolution`, `test6_measurement`, `test7_multi_instrument` | Cross-scale predictor, depth and resolution, measurement of record, interferometer / X-ray / polarization operators | |
| `stage_s1_bridge` | Scoring v3 and v7 fits on the same pixels | |
| `stage_s2_union` | SMACS 0723 and NEP runs: SPHEREx alone (track A), JWST + HST imaging (track B) | |
| `stage_s3_multiphysics` | SMACS 0723 from X-ray to millimetre | |
| `ssl_track` | Self-supervised encoders on wide-survey coadds | |

The modules import each other by file name, so keep the directories side by
side. The `run_*.sh` launchers are for CANFAR and expect data under `/arc`.
Tests that need local sample data look for it at the author's paths; most skip
without it.

Working notes and results:

- `onesky.md`: summary, formulation (version 7), history, lessons and past experiments. Start here.
- `calculations/`: small scripts behind the numbers marked *calculated* in `onesky.md`.
- `spherex_data_notes.md`: SPHEREx level-2 files as measured: structure, variance, flags, PSF, wavelengths.
- `ROADMAP_AND_HANDOFF.md`: runs, findings and next steps in detail.
- `TORCHSKY_MERGE_ROADMAP.md`: how the solver and torchsky were to be joined.
- `psf_handoff_20261214/`: PSF programme notes.
- `results_20261220/`: simulated coverage and learned-spectra results (seed 0).

They were written in a private repository before December 2026's move here, so
they mention local paths, links outside this repository and rules about keeping
work private. Those rules no longer apply. The results are preliminary and
unpublished.

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 pixi run -e test -- pytest -n 2 -q experiments/onesky_v7
```

## `cosmos`

Notes from October 2026 on COSMOS archive data: HST, JWST, MegaCam and Subaru
candidates, native file inspections, noise and quality audits, and a first
native ACS fit (`first_acs_native_fit.py`). The JSON files record the local
paths they were made with. Links to harness files point to `torchsky-harness`.
