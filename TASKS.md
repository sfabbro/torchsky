# TASKS

Handoff log for work driven from the pixels-to-cosmo project (cosmodist,
torchsky, torchregress). Newest first.

## 2026-12-24: no GitHub tests at a push to main

Done: seb asked for tests on CANFAR or narval first, his Mac if really needed,
GitHub last. The workflows start on a pull request, on a release tag, or by
hand; the docs site builds only upstream. The rule is in AGENTS.md.

## 2026-12-24: redshifts in the frame of the CMB (cosmodist audit)

Done:

- `torchsky.redshift.cmb_redshift_from_heliocentric`: takes the Sun's motion
  out of the heliocentric redshifts that galaxy catalogs list (zensus too).
  Distance-redshift relations hold in the frame of the CMB; the difference is
  0.03 mag at z = 0.1. cosmodist had its own copy for ZTF only.
- Checks: tests/test_redshift.py against an astropy direction of the dipole,
  the 1,701 rows of Pantheon+ by hand (at most 1.0e-5, their rounding), API
  manifest and reference pages current, ruff 0.15.

Next: nothing here. The audit found E(z), D_L, D_M, D_A, dV/dz and the lookback
time equal to astropy to 4e-14.

## 2026-12-12: compressed-image headers (torchsky/torchfits audit)

Done:

- `WCS(header)` uses `ZNAXIS`/`ZNAXISi` when the header is a tile-compressed
  image (`ZIMAGE = T`): `_image_header_view` in `wcs/_header_parse.py`, a
  read-only view that replaces only the `NAXIS` cards. Found by the cosmodist
  audit of numpy/astropy code that torchsky or torchfits should own
  (cosmodist `notes/2026-12-12-torchsky-torchfits-audit.md`); cosmodist works
  around it in `hsc_calexp._plain_wcs_header`, which can go once every
  environment has this torchsky.
- Checks: `tests/test_wcs_compressed_header.py` (fails without the fix; real
  PDR3 calexp header checked by hand: `pixel_shape` (32, 4200) before, (4100,
  4100) after); all `tests/test_*wcs*.py`, `test_distortions_real_headers.py`
  and `test_torchfits_public_boundary.py` pass except three native TPV tests
  that need the compiled extension (`TORCHSKY_DISABLE_CPP=1` scratch venv, no
  pixi in the cloud session). ruff 0.15 check and format.

Open:

- torchfits could return the image view of a compressed HDU header itself
  (astropy's `CompImageHDU.header` does); then neither torchsky nor
  cosmodist needs to know about `ZNAXIS`.

## 2026-12-10: angular correlations and clustering redshifts

Done:

- `torchsky.catalogs.clustering`: `angular_pair_counts` (exact weighted pair
  counts in annuli from the zone index, chunked over the left sample, per
  region pair, differentiable in the weights, optional `theta^-p` pair
  weights), `angular_cross_correlation` (Davis-Peebles with randoms of the
  second sample), `angular_auto_correlation` (Landy-Szalay), exact
  leave-one-region-out jackknife, `clustering_redshift`
  (`w_ur / sqrt(dz w_rr)` per reference slice). Guide
  `docs/catalogs/clustering.md`, reference pages, API manifest, changelog.
- Why: cosmodist `plans/2026-12-10-darkglow-nz-everywhere.md` stage 2
  validates the DarkGlow redshift field away from labelled sources with
  clustering redshifts. Angular annuli only, so no fiducial cosmology enters
  (cosmodist AGENTS "Training signals and semi-supervision"). Stage 4 may use
  the weight gradients for a clustering loss.
- Checks: pair counts against a brute-force all-pairs oracle (weights,
  self pairs, separation weights, region pairs), estimators against their
  closed forms, jackknife against recomputation without each region, toy sky
  recovery of slice fractions; docs snippet, integrity, coverage, docstring
  and claims tests (197 passed); ruff default rules, ruff format, compileall;
  `scripts/api_manifest.py` and `scripts/gen_reference.py` regenerated.
  Pixi is not installed in the cloud session, so `pixi run ci-local`,
  `typecheck` and the strict docs build did not run (scratch venv instead).

- Tomographic bins (same day): `angular_pair_counts` takes `left_label` and
  `right_label`, splitting the counts by sample in one pass over the pairs;
  `clustering_redshift(unknown_label=...)` measures every bin against every
  reference slice from one search for `DU` and one for `DR` (bins share the
  randoms), with a jackknife covariance across bins, and ignores reference
  rows outside `z_edges`. Checked against per-label counts, against separate
  calls per bin (amplitude and jackknife to 1e-10), gradients and fail-closed
  cases. Torch path throughput: about 3 M pairs/s on 4 CPU cores
  (`TORCHSKY_DISABLE_CPP=1`); a COSMOS-size run (~4e9 pairs) is minutes per
  measurement on a CANFAR CPU node.

Next:

- cosmodist `scripts/p2c_clustering_z.py` uses it (stage 2, validator B1).
- If clustering-z becomes a training loss (stage 4), a native pair kernel is
  worth measuring first.

Open questions: none.
