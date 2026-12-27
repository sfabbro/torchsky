# Self-supervised track

Working code beside the One Sky v7 fits. W1 (wide surveys) has run on the COSMOS field;
phase S1 has not run on real data.

Scope since 30 November: the field-like rest-frame fits stay on SMACS and SPHEREx; the
encoders go to very wide surveys, starting with HSC-SSP PDR3 Deep/UltraDeep with CLAUDS
u/u* and UltraVISTA (W1), then UNIONS + UHS (W2), then Euclid, LSST and Roman. Phase S1
below (exposures, bridged to the v3 runs) stays as the reference implementation; the wide
track (W1) is at the end.

## What it does

A model reads the train exposures that overlap a small sky window and predicts the pixels of
a held-out exposure there, as a Gaussian per pixel under that exposure's own noise law
(`stage1_solver.model_variance`). Its predictions are written in the bridge format and scored
by `stage_s1_bridge/v3_v7_bridge.py` on the same pixels as the v3 runs and the v7 fits.

## Seams (the four contracts, `ssl_contracts.py`)

| Contract | Who reads it |
|---|---|
| `WindowBatch` = `ContextTokens` + `TargetQueries` + `TargetValues` | encoders read only `ContextTokens`; heads only `TargetQueries` (no target values); losses only `TargetValues` |
| `SkyLatent` | items with a sky offset, a scale and a feature; what every encoder returns and every head reads |
| `Prediction` | mean and model variance per queried pixel, in data units |
| `Task` | target ladder (T1 same band in context, T2 band removed, T3 instrument removed), objective, loss margin |

Positions are offsets in arcsec from the window centre on the field tangent plane; no
absolute sky position is stored anywhere, and a test checks tokens do not change when the
whole field is shifted.

## Parts behind the seams

| File | Part |
|---|---|
| `ssl_geometry.py` | `ExposureView`: pixel to sky on a coarse grid of exact WCS samples (error bound tested), token metadata (band edges, pixel scale, pixel Jacobian, PSF half-light radius, detector position, epoch) |
| `ssl_sampler.py` | native tokenizer (patches of native pixels at a common angular footprint, no resampling), window sampler (centres uniform over the union of footprints, no catalogue), tiles for prediction |
| `ssl_models.py` | `PlainEncoder` (LVSM / RayZer mould), `AlternatingEncoder` (VGGT / MVP), `PixelDecoder`, `TokenPredictor`, `LatentObjective` (V-JEPA 2.1 style dense loss, EMA teacher), `ExternalTokenizer` (frozen backbone: `stub` or a Hugging Face id), `SkyRoPE` (rotary codes on relative sky offsets, learnable mixed-axis frequencies) |
| `ssl_diag.py` | read-only decoder diagnostics per SNR bin: fit, input dependence (blank context), widths, head outputs, which pixels and modules carry the NLL gradient |
| `ssl_objectives.py` | variance law in torch (parity with the solver tested), completion NLL, Gaussian CRPS, dense latent L1, LeJEPA's SIGReg (Epps-Pulley on random projections) |
| `ssl_controls.py` | resampled inverse-variance coadd of same-band train exposures (control) |
| `ssl_train.py` | training loops, early stopping, throughput (windows per device-second, sampler time apart) |
| `ssl_predict.py` | writer: each pixel predicted once from a full window, target values never read; check of the loaded pixels against the v3 `data` |
| `run_ssl_track.py` | command line: `coadd`, `train`, `predict`, `synthetic` |
| `ssl_synth.py` | synthetic field with distorted WCS and several instruments, for tests and smoke runs |

## Choices to know about

1. Early stopping uses an inner slice of train units (15 %, chosen by hash), not tune: the
   bridge scores the tune exposures (untouched stays sealed), so stopping on tune would
   select the score on itself.
2. WCS registration: every exposure gets a tangent-plane shift against one train reference
   from `real_loader.register_exposures_xcorr` (the routine the bridge already uses to place
   held-out exposures). For a held-out exposure that is two numbers from its own pixels,
   applied to every method alike. `--register none` turns it off.
3. Sky level of a held-out exposure (open question 2): off by default (`--level-rule none`);
   `--level-rule fit` adds one inverse-variance constant per exposure from its own data, to be
   used for every method or for none.
4. Frame check: before writing on a v3 window, the loaded target pixels are fitted to the v3
   `data` as `a y + b`; the run stops if the residual is not negligible against the v3 errors
   (wrong pixels or calibration), and otherwise maps predictions into the v3 frame.
5. Bridge: new `--snr-ref` keeps the SNR classes on `v3_ctrl` while deltas are taken against
   the coadd.

Wide track (W1):

6. Two training seeds by default (`SEEDS="0 1"`): Protocol v2 claims no difference below the
   seed range, so G1 needs at least two; `SEEDS=0` halves the cost and supports no claim.
7. Joined probe features (`ssl:centre+ap`) get equal shares of the variance (block scaling)
   under one penalty, rather than a penalty per block chosen by cross-validation (cheaper,
   and the curves show where a joined set falls below its better part).
8. Invented and missed light use fixed tails at 3 and 5 sigma of the aperture noise, the
   usual detection thresholds; they are reported, never gated.
9. The common-variance score uses the data's own variance plane for every method (the
   coadd variance, which on HSC holds source Poisson noise), as the frozen protocol variance.
10. Several fields weigh windows by usable area, so a larger field gets more windows and no
   field is up-weighted; the score field (COSMOS) keeps the probes' bands (UltraVISTA), while
   the field-identity probe drops the bands not every field has.

## Running

Tests (synthetic, CPU, about 70 s):

```
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 pixi run -e test -- pytest -q experiments/onesky_v7/ssl_track
```

Synthetic end-to-end smoke (coadd, train, predict, bridge with the noise-free truth as the
reference; about 10 min on 4 CPU threads with the settings below). It shows the plumbing
works; an 800-step toy model is not expected to beat the coadd:

```
pixi run -e test -- python experiments/onesky_v7/ssl_track/run_ssl_track.py synthetic \
  --out /tmp/ssl_smoke --dim 64 --depth 3 --heads 4 --latent-side 6 --window 1.0 \
  --token 0.13 --margin 0.2 --steps 800 --warmup 40 --lr 1e-3 --eval-every 100 \
  --workers 0 --device cpu --batch-size 8
```

CANFAR (not submitted from here): stage the scripts, then run the launcher in a GPU session.

```
experiments/onesky_v7/ssl_track/stage_scripts.sh /arc/projects/astroai/torchsky/onesky/scripts/v7/ssl_s1
STEPS=2000 OUT=/arc/projects/astroai/torchsky/onesky/v7/ssl_s1_pilot \
  bash /arc/projects/astroai/torchsky/onesky/scripts/v7/ssl_s1/run_ssl_track_s1.sh
```

The pilot writes `registration.json`, `coadd_report.json` (frame map, coverage of the v3
pixels), `train_report.json` (tune history, windows per GPU-second, sampler seconds),
`predict_report.json` and `BRIDGE_SSL_S1.md`. Second trunk, latent objective and an external
model run through the same `train` command (`--encoder alternating`, `--objective latent`,
`--external <id>`). The latent objective's teacher momentum rises on a cosine from `--ema`
to `--ema-end` (default 1, BYOL / DINO); each tune evaluation logs collapse diagnostics
(effective rank and feature spread of the student's context tokens and of the teacher's
context and target features); the checkpoint keeps both encoders and `--latent-encoder`
picks the one the decoder is trained on. `--sigreg W` adds W times LeJEPA's SIGReg
(Balestriero & LeCun 2025) of the student's valid context tokens to the latent loss: the
Epps-Pulley test of N(0, 1) on `--sigreg-slices` random projections, new each step, which
an isotropic Gaussian (full rank) passes; each evaluation also logs it on fixed projections
(about 1.06 at the target). Under block holdout the teacher's target tokens
join the frame of the target's own view (the image around the block), so frame-local
attention sees the block with its image.


## Wide surveys (W1: HSC-SSP + CLAUDS + UltraVISTA)

One coadd per band and sky patch replaces the exposures, so what is held out is sky:

- `ssl_coadds.py`: lazy coadd sources. Pixels are read window by window through `torchfits`
  subset readers; flux goes to nJy per pixel (AB 31.4) from the zero point (record, layout,
  header cards such as `FLUXMAG0`, or the persisted LSST `PhotoCalib` of an afw Exposure,
  which is where HSC PDR3 keeps it; failing closed when none is found or it is not constant);
  noise as variance, inverse variance, rms or a relative weight scaled from the data;
  masks from `MP_*` planes (catalogue planes such as `BRIGHT_OBJECT` are never used) or
  explicit bits. HSC coadds drop NO_DATA, BAD, SAT, EDGE, SUSPECT and UNMASKEDNAN pixels
  and keep INTRP and CR ones: on a coadd those flag any input visit interpolated or hit,
  2-35 % of sky pixels and 4-15 % of detected ones in COSMOS (census of 6 Dec 2026), and
  dropping them took a third to two thirds of the object apertures in i, z and y. A pixel
  above `PIXEL_FLUX_LIMIT_NJY` (a point source of AB -5 in one pixel, brighter than any
  star in any band) is invalid whatever its weight: the UltraVISTA DR6 J and Y mosaics hold
  small blocks near +-1e26 nJy with ordinary weights (COSMOS, 6 Dec 2026), which the
  cross-band control had turned into predictions of -5e25 nJy. All patches of a region share one tangent plane. For thousands of coadds,
  readers are opened on demand in one LRU pool per process (`SSL_COADD_MAX_READERS`), blocks
  live in one cache with a byte budget (`SSL_COADD_CACHE_MB`), row-compressed planes are read
  in strips of full rows, and `calibrate_record` stores everything opening needs (zero
  point, mask bits, WCS cards, noise and weight scales) in the record. Sampler locality
  (`--chunk-arcsec`, `--per-chunk`): runs of training windows come from one sky square
  anchored by a uniform window, so centres stay uniform over the footprint while reads
  stay in a few blocks (synthetic field, cache below the field's blocks: 3.6 times fewer
  block misses at 12 arcsec squares and 8 windows per square; equal once the field fits).
  Inside a square, points are uniform and kept wherever a detector covers them (a former
  1 / coverage acceptance there made centres sparse in patch overlaps). `--chunk-streams K`
  keeps K squares open in turn, so a batch spans K squares rather than batch / per_chunk;
  it needs a block cache holding K squares (W1: 4 streams, 2 GB per worker).
- `ssl_wide_manifest.py`: the region manifest of a field (COSMOS first) from the flat HSC
  directory (`calexp-HSC-<BAND>-<tract>-<x>%252C<y>.fits`) and `external_bands.parquet`
  (CLAUDS u/u* on the HSC tract/patch grid, UltraVISTA DR6 mosaics). Units are
  survey|band|field; band edges and the HSC PSF sizes are nominal (token metadata only);
  SWarp weights are scaled from the data rather than trusted as inverse variances. CLAUDS
  stays in the VOSpace vault: records keep `vos:` paths and each tile is fetched on first
  use into a bounded scratch cache (`SSL_VOS_CACHE`, `SSL_VOS_CACHE_GB`), under a lock per
  file, and checked as a whole FITS file before use (vault listings misreport sizes); a
  failed or incomplete copy is tried four times with backoff (30, 60, 120 s); each copy
  runs in a child process stopped after `SSL_VOS_TIMEOUT_S` (900 s), so a stalled transfer
  is retried rather than waited on. Files under the path prefixes of `SSL_STAGE` are copied
  whole on first use into a second bounded scratch cache (`SSL_STAGE_DIR`, `SSL_STAGE_GB`;
  same locks and retries, checked by size) and read there: a window of an uncompressed
  48096-pixel-wide UltraVISTA mosaic is hundreds of row pieces spread over ~100 MB of the
  file, which /arc served at near-zero CPU (the W1 smoke run stalled in step 9 that way).
  `ssl_coadds.read_stats()` counts each process's plane reads per survey (count, seconds,
  MB), reader opens, block-cache hits and copies; `embed` (`--log-seconds`), training
  samplers (`--read-log-seconds`), `predict`, `inject` and the band fit print them. With
  `SSL_STALL_S` > 0, a process with no read or step for that long writes every thread's
  stack to stderr once per stall. `read-profile` times a window's block reads per survey
  and band in place and from a local copy (page cache dropped first), with copy throughput.
  HDU names
  (`IMAGE`, `MASK`, `VARIANCE`) are matched against headers read by index, since the
  torchfits 1.3.3 name lookup missed them in the real calexps.
- `ssl_regions.py`: HEALPix cells hashed to train / stop / tune / untouched. Training windows
  lie wholly in train cells (an inclusive disc query covering the window, exact and
  conservative), early stopping in stop cells; scores use the pixels of tune cells. The rule
  is decided by a descent of the NESTED tree for many windows at once (`windows_in`), equal
  to the per-window query on every tested window (pole and base-pixel corner included) and
  about 100 times faster in batch; for one window in the sampler, 1.4 to 12 times (12 at the
  launcher's nside 256 and 8 arcsec windows, where the query's fine nside is largest).
- Several fields in one model (`train --extra-manifest`, launcher `EXTRA_FIELDS`): each field
  keeps its tangent plane and its sampler, and windows come from a field in proportion to its
  usable area (Monte Carlo, `WindowSampler.usable_area`), so centres stay uniform over the
  union. The split hashes global cells, so it is one sky split across fields. Predictions and
  scores stay per field (`predict --manifest`). Launcher `UNSEEN_FIELDS` scores the tune cells
  of fields no model trained on, against the cross-band control fitted on their own train
  cells (the move from seen to unseen sky, gate G3, within HSC).
- Holdouts (`Task.holdout`): `band` (a band withheld, other bands as context, ladder T2) and
  `block` (a block of the band withheld with a guard ring wider than the coadd's noise
  correlation, the rest of its own coadd as context).
- Control: `fit_crossband` / `crossband_control`, the best linear predictor of the band from
  the other bands, fitted on train cells, with the regressors' noise propagated and an extra
  variance s0^2 + k^2 m^2 beyond the noise, m the noise-free prediction
  (`method="eiv"` gives the noise-free colour relation). The flux term holds the colour and
  PSF scatter of sources, which a constant made overconfident on bright pixels (pilot,
  6 Dec: chi^2/dof 12 to 457 above SNR 20); it is fitted after the colours on corrected
  moments (`extra_variance_fit`), since the regressors' noise enters both mu^2 and the
  squared residual and would otherwise pass for k^2 near 1.
  `predict` and `inject` fit the models of a band on the train cells of all its coadds
  (`run_ssl_wide.band_crossband`: at most 32 random boxes of 256 pixels holding train
  cells and 1e6 pixels shared evenly over them), since a patch wholly in tune cells has no
  training pixel of its own; the band fails closed only when none of its coadds has one.
  The surveys do not cover the same sky (UltraVISTA and CLAUDS u* cover part of the HSC
  COSMOS patches), so the band gets one model per coverage pattern of the other bands
  (`CrossBandPatterns`): the best linear predictor from exactly the bands covering a
  pixel, fitted where exactly they cover; a pattern with fewer than 10 training pixels per
  coefficient uses its largest fitted subset. `predict` writes the band's fit to
  `crossband_<method>/fit_<band>.json` with what it depends on (coadds, other bands,
  split, pixel flux bound, extra variance model); `inject --control-fit` reuses it when
  those match. `control
  --like <model>` computes the control alone on the boxes of a model's predictions, so a
  fixed control is rescored without predicting the models again. The block-holdout kriging is
  still fitted per coadd.
- Block-holdout control (`fit_block_control` / `block_control`, method `blockkrig`): the
  cross-band model plus simple kriging of the band's own residual from a ring outside the
  excluded square, with the residual covariance estimated on train cells; its excluded
  pixel square contains the model's excluded sky square, so it never sees more of the band.
- Scores: `run_ssl_wide.py score` feeds Protocol v2 one datum per (box, sky cell), with the
  sky cell as the bootstrap unit and SNR classes on the control's mean. It also reports the
  residual power of every method in rings of angular frequency on one common mask
  (`ssl_spectra.py`), with the ratio to the reference bootstrapped over boxes: a method that
  drops faint compact light shows excess power at high frequency. Beside the log-density,
  the per-pixel Gaussian CRPS (`ssl_crps.py`, closed form) on the same pixels, classes and
  bootstrap units, with its difference from and ratio to the reference: a second proper
  score, linear in a missed tail, reported and never gated.

Embedding port and probes (labels enter only here, after training):

- `ssl_embed.py` / `embed`: frozen features at the positions of a table (Parquet, CSV or
  FITS through torchfits) or on a lattice over chosen split cells. Each position's window is
  centred on it and holds every covering view; pools `centre` (latent items, Gaussian of the
  latent cell), `mean` and `tokens` (final token states, Gaussian of the token size). Controls
  on the same positions: `--random-init` (same architecture, untrained) and `--external`
  (frozen backbone tokens pooled per band). Per-band aperture fluxes (sub-pixel circular
  apertures on each band's owning coadd, with the valid share) are always written.
  Positions are read in the coadds' block layout (bands of sky one block row high, swept
  along x in alternating directions); with `--workers N`, N forked processes each take one
  contiguous share of that order and build windows and aperture fluxes `--chunk` positions
  at a time, while the encoder runs in the parent. Features do not depend on the workers.
  Table rows outside the `--splits` cells (default: all but the sealed untouched cells)
  or failing a `--where col<op>number` are dropped before any window is read.
- `ssl_specz.py` / `specz`: spectroscopic redshifts from HATS catalogues (zensus:
  `/arc/projects/astroai/zensus/data/<field>_field/merged_specz/final` and
  `merged_specz_holdout/final`, from disjoint surveys), read only from the partitions whose
  pixel touches the field and kept where a coadd covers them; ra and dec columns from the
  catalogue's `properties`; a missing column fails with the schema listed. Each catalogue
  gets a `specz_set`; the launcher fits the probe on set 0 (train cells) and scores set 0
  and, apart, set 1 (tune cells) with `probe-z --fit-where/--score-where`.
  `specz --photoz name=...,path=...,z=COL[,lo=COL,hi=COL]` attaches published photo-z as
  references, never inputs: only those columns are read (torchfits, or Parquet), only rows
  near the spec-z objects are kept, and xmatcher matches them (angular separation, best counterpart per
  spec-z object, left join, 1" by default as in the existing CLAUDS spec-z match on /arc),
  giving `pz_<name>` (NaN when unmatched or not a redshift, such as -99), its 68 % interval
  and the separation. The report gives the matched share, separation quantiles and the
  chance rate from positions shifted 30" four ways. `photoz-check` reads only headers and
  fails closed, listing the file's columns, before any training. The launcher's defaults
  for COSMOS and XMM-LSS are the CLAUDS release (Desprez et al. 2023,
  `/arc/projects/ots/clauds/PublicRelease`, read in place): Phosphoros on HSC-pipeline
  photometry with all bands (`ZPHOT`) and u+grizy only (`ZPHOT_6B`, the like-for-like
  reference for HSC+CLAUDS inputs), and LePhare on SExtractor photometry (11 bands), both its
  likelihood median (`Z_ML`, `Z_ML68_LOW`/`_HIGH`) and its minimum chi2 (`Z_BEST`,
  `Z_BEST68_LOW`/`_HIGH`). Phosphoros has `ZPHOT` (PDF median) with `Z_LOW68`/`Z_HIGH68`.
  These names were read from the release headers; `PHOS_COLS`, `PHOS6_COLS`, `LEPH_COLS` and
  `LEPHB_COLS` override them. `specz-check` reads one partition's schema of each zensus
  catalogue before training, as `photoz-check` does for the photo-z files.
- `ssl_probe.py` / `probe-z`: redshift distributions of ln(1+z) from a linear softmax head on
  Gaussian-smoothed histogram targets (HL-Gauss) and from kNN, hyper-parameters by
  cross-validation over groups of sky cells, fitted on train-cell objects and scored on
  tune-cell objects; label-efficiency curves over subset sizes; exact CRPS of the binned
  density, PIT (KS, 68 % coverage), NMAD, outlier fraction and bias; the label prior as the
  no-information reference; paired bootstrap over sky cells against aperture asinh
  magnitudes. Joined feature sets (`ssl:centre+ap`) are block-scaled, every part getting the
  same share of the variance, so one penalty weighs 10 magnitudes like 256 latents; with few
  labels a joined set can still score below its better part (the curves show where).
  `--points` scores published point estimates (`pz_<name>`) beside the probes on the score
  objects that have every one, with paired differences against the first: NMAD, outliers
  and bias are like for like; a point estimate's CRPS is exact (the absolute error in
  ln(1+z)) but has no spread to earn, so it favours the probes; it has no PIT, and its
  coverage is that of its published 68 % interval. The CLAUDS photo-z used spectroscopic
  redshifts in these fields for calibration, so they are a strong reference, not an
  independent one.
  `probe-leak`: position regressed from the features against the shuffled null, the
  untrained control and the aperture magnitudes, on a jittered lattice: a fixed lattice
  step against the pixel grid makes the sub-pixel phase of the windows vary slowly with
  position, and the dry run read it as a leak in trained and untrained features alike
  (R² 0.19 at a 10 arcsec step, 0.03 jittered). `probe-field`: field identity from the features of several
  fields embedded with the same bands (drop the others, or coverage names the field), a
  linear softmax probe scored by one-vs-rest AUC against a permutation null, with aperture
  magnitudes under one shared softening as the reference for what the sky itself shows.
  Each probe report records how many rows every feature set kept and, for aperture
  features, the share of rows whose aperture is good in each band (also in the error when
  too few rows remain): aperture magnitudes need every band, so the footprint of the
  narrowest survey (UltraVISTA in COSMOS) bounds them.
- `ssl_inject.py` / `inject`: Gaussian sources with power-law SEDs added to every band in
  tune cells, one per window; the held-out band is predicted with and without them and the
  recovered aperture flux is compared with the injected flux, per magnitude, SED slope and
  size, for the model and the control (cross-band under band holdout, `blockkrig` under block
  holdout). A ratio near 1 recovers faint flux; plain blind-spot denoising gives about 0.36.
  Injections are noiseless (the two predictions' difference cancels the base noise); where
  a variance plane follows its own image (HSC, measured per band by `variance_tracking`),
  the injected flux adds that much variance, as a real source would.
- `variance-audit` (W1 step 4a, diagnostic): the slope at which HSC variance planes follow
  their images' noise on background pixels, and the bias it implies for a 1 / variance
  weighted fit (the harmonic-mean bias, about one photo-electron per pixel), per pixel and
  per PSF-sized aperture in noise units.

Coadd noise is correlated on the resampling kernel scale and HSC variance planes hold the
source Poisson noise: absolute per-pixel likelihoods are optimistic, paired differences between
methods on the same pixels are what the scores report.

```
# smoke run on synthetic coadd files (about a minute on CPU)
pixi run -e test -- python experiments/onesky_v7/ssl_track/run_ssl_wide.py synthetic --out /tmp/ssl_wide --device cpu
# layouts of real files (read only)
pixi run -e test -- python experiments/onesky_v7/ssl_track/run_ssl_wide.py describe FILE.fits ...
# region manifest and calibration of COSMOS (defaults: the /arc paths of the inventory)
python run_ssl_wide.py manifest --field COSMOS --out cosmos_raw.json
python run_ssl_wide.py calibrate --manifest cosmos_raw.json --out cosmos.json --workers 16
# probes on a trained checkpoint
python run_ssl_wide.py embed --ckpt model.pt --positions specz.parquet --keep-cols z --out e_ssl.npz
python run_ssl_wide.py embed --ckpt model.pt --positions specz.parquet --keep-cols z --random-init --out e_rand.npz
python run_ssl_wide.py probe-z --embed ssl=e_ssl.npz --embed rand=e_rand.npz \
  --features ssl:centre,rand:centre,ap,ssl:centre+ap,rand:centre+ap --n-labels 100,300,1000 \
  --out specz.json
python run_ssl_wide.py inject --ckpt model.pt --target-bands i --out inject/
# one page of the numbers to read first, from a run directory's reports
python run_ssl_wide.py digest --run-dir OUT --out OUT/digest.md
# dry run of the whole launcher on CPU, on a stand-in for the /arc inputs
python make_fake_arc.py /tmp/fake    # then the command in its docstring
# CANFAR (not submitted from here); EXTERNAL=UltraVISTA runs without CLAUDS; PROBES=1 adds
# the injection, leak and redshift probes (zensus of the field by default, ZENSUS_DIR; or
# SPECZ=<table>; with zensus, the CLAUDS photo-z as references, PHOTOZ=none to skip),
# EXT_BACKBONE=<HF id>
# a frozen external encoder at the same positions; SEEDS (default "0 1") the training seeds
# of the first model, for the seed-range verdict that Protocol v2 needs before any claim;
# EXTRA="alternating latent" a second trunk and a second objective scored beside it;
# STD_DECODER=1 a fresh standard decoder on each frozen encoder (`train --encoder-from`),
# comparing encoders like for like across objectives; EXTRA_FIELDS="XMM-LSS DEEP2-3" more
# Deep fields trained into the same models, with the field-identity probe on the bands they
# all have; UNSEEN_FIELDS="ELAIS-N1" fields scored but never trained on (dry run:
# make_fake_arc.py --extra-field XMM-LSS --extra-field ELAIS-N1); the run ends with OUT/digest.md.
# BATCH (default 8, the batch the learning rate was set for), PRED_BATCH and EMBED_BATCH;
# BATCH=auto measures the largest training batch of BATCH_SIZES whose peak stays within
# FIT_BUDGET (0.8) of the GPU slice (`train --fit-batch`, OUT/batch_fit); the train reports
# carry the peak memory and the largest padded context met. Prediction batches also stop at
# PRED_MAX_PAIRS (2.5e8) padded context token pairs and are halved on an OOM (`predict
# --max-pairs`, also `embed` and `inject`); step 6 predicts a seeded sample of PRED_MAX_BOXES (64; smoke run 4) boxes
# holding tune cells, the same for every model (`predict --max-boxes --box-seed`), and logs
# each box's window-building and model seconds. Training logs the cumulative sampling and
# compute seconds; tune evaluations add the median pixel NLL and the share of the NLL held by
# pixels beyond 5 sigma. STAGE_SURVEYS (UltraVISTA) are copied to scratch on first use
# (SSL_STAGE_DIR, SSL_STAGE_GB 200, capped by free scratch); SSL_STALL_S (1200) prints stack
# traces of a stalled step; PROFILE=1 (smoke run) adds step 4p, the read profile. Embedding
# reads windows with EMBED_WORKERS (WORKERS) processes and prints progress every 300 s.
# PROBES_FROM=<run dir> runs only the probes (steps 8-10) of that run's first model and
# cross-band control, with its reports copied for the digest (a pilot stopped before them).
# RESCORE_FROM=<run dir> (with a new OUT; DEVICE=cpu will do) links that run's model
# predictions, recomputes the cross-band control on their boxes (`control`, refitted when
# its inputs or variance model changed) and scores them again, then reruns the redshift
# probes on that run's saved spec-z embeddings. EMBED_PROBES=0 keeps the injections (step
# 8) and skips the embedding probes. The redshift probes include `rand:centre+ap`, the
# untrained encoder joined with the apertures, the control of `ssl:centre+ap`; the holdout
# surveys' test (10b) uses the apertures of HOLDOUT_AP_BANDS (HSC; `probe-z --ap-bands`) and
# reports "underpowered" instead of failing (`--allow-underpowered`). NLL_BETA (0) trains
# completion models with the beta-NLL of Seitzer et al. 2022 (`train --nll-beta`): pixels
# with a large predicted variance, such as bright cores, keep a gradient on their mean;
# scores stay the NLL. LOSS=crps (`train --loss crps`) trains on the Gaussian CRPS instead and
# stops early on the tune CRPS; `train --crps-warmup N` (in SWEEP entries or FIRST_ARGS)
# trains the first N steps on the CRPS and then the NLL, the latent objective's decoder
# included. The decoder's output layer runs in float32 under bf16. PATIENCE (6) counts evaluations without a tune gain before
# training stops; 0 trains the whole schedule and keeps the best tune state. HSC_DIR points a
# reused calibration at moved calexps (`relocate`); STAGE_SURVEYS=UltraVISTA,HSC (with
# SSL_STAGE_GB) also copies the HSC calexps to scratch when reading them in place is slow.
# HOLDOUT=block trains the first model on block holdout (a 2" block of one band behind a
# guard ring) and scores it against blockkrig; OBJECTIVE=latent trains it on the latent
# objective (EMA teacher) for STEPS, then a pixel decoder for DEC_STEPS. Both keep the
# model folder names (plain_band) and work only without PROBES_FROM/RESCORE_FROM.
# Pixel value transforms (`ssl_values`, `train --value-anchor/--value-k/--value-units/
# --value-poisson`): fixed, invertible, per-pixel maps built from the views' noise metadata,
# the variance-stabilising transform of V(y) = s0^2 + b|y| + (y/k)^2 (b = 0: asinh(y / k s0);
# the default, global s0 and k = 1, is the original asinh(y / s)). SWEEP="label=train
# args;..." trains one model per entry (STEPS each) into $OUT/sweep and writes
# $OUT/sweep/sweep.md (`sweep-digest`: tune NLL and CRPS, NLL per observed-SNR bin), then
# stops. FIRST_ARGS adds train args to the first model only, e.g. FIRST_ARGS="--sigreg 0.02"
# with OBJECTIVE=latent. DIAG="label=model.pt;..." trains nothing: after the region and the
# local copies it writes decoder diagnostics of those models on their tune windows
# (`diag-decoder`, `ssl_diag`: fit, input dependence, widths, head outputs and NLL gradients
# per SNR bin) to $OUT/diag/decoder.md, then stops.
# Where /arc is not mounted (a laptop), stage to a local directory and upload it with vcp:
# scripts only, the data stay on CANFAR.
experiments/onesky_v7/ssl_track/stage_scripts.sh /arc/projects/astroai/torchsky/onesky/scripts/v7/ssl_w1
STEPS=2000 bash /arc/projects/astroai/torchsky/onesky/scripts/v7/ssl_w1/run_ssl_wide_w1.sh
# or, in one GPU session: a smoke run (50 steps, one seed, small probes; SMOKE_OUT) and, if it
# passes, the pilot (OUT), reusing the smoke run's venv, vault cache, calibration (REGION_FROM)
# and batch size
bash /arc/projects/astroai/torchsky/onesky/scripts/v7/ssl_w1/run_ssl_wide_w1_smoke_pilot.sh
```

A region manifest is `{"region": {"name", "ra0_deg", "dec0_deg"}, "records": [CoaddRecord
fields]}`; overlapping patches of one stack share a `unit` and give their owned pixels in
`inner_box` (set from the patch border at calibration). `calibrate` drops coadds that fail
(near-empty edge patches, say) with reasons in `<out>.calibrate_report.json`, stops when more
than 5 % fail, and checks that grid tiles (CLAUDS) sit on the HSC patch grid. It calibrates
two coadds per survey and band first (`--probe-per-band`) and stops at once if both fail,
so a systematic problem shows in minutes. Files with no seeing card (some CLAUDS tiles)
take the median PSF radius of their survey and band, counted in `psf_from_band_median`.
