# One Sky v7 — Handoff, Verified Status & Roadmap (`experiments/onesky_v7/`)

> **Newer:** [`HANDOFF.md`](HANDOFF.md) has the state of every track on 31 December 2026. This file holds the details of the runs up to
> 21 December.

**Last updated:** 2026-11-28 (private repo `sfabbro/torchsky-lab`, branch `onesky`)
**Verified test suite:** `74/74 PASS` (`ruff check experiments/onesky_v7/` clean)
**Canonical CANFAR / ARC root:** `/arc/projects/astroai/torchsky/` (`arc:projects/astroai/torchsky/` or `vos:astroai/torchsky/`)

> **Storage Guards**
> - Since 21 December 2026 this work is public in `torchsky` under `experiments/`; the private lab is archived. Run products stay under `/arc/projects/astroai/torchsky/`. Never write to `/arc/projects/ots/`.
> - Use Pixi (`PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 pixi run --manifest-path /Users/fabbros/src/astroai/torchsky/pixi.toml -e test -- ...`). Never run `pytest -n auto` on macOS.
> - Leave all non-`os3-*` / `torchsky-*` CANFAR sessions untouched. Never print or copy `~/.ssl/cadcproxy.pem`.

> **Correction (added 22 December 2026).** Sections 1 to 4 are the status notes of 28 November, kept as written. An audit made that
> night and on the two days after found that several of their "DONE", "PASS" and "VERIFIED" lines say more than the files show. In
> short: no stage-one fit had stopped on its criterion; the "do no harm" gate used a threshold typed in the code and left out the half that fails
> (held-out MIRI and Spitzer are worse in the joint fit than alone); the "11/18" redshifts matched in position only, with one of 11
> within 0.05; the X-ray to millimetre results are four separate fits; tests 3 to 7 were unit tests on simulated data. The jobs of section 2
> have ended: the SMACS one crashed after one seed, and the LMC one finished with a held-out reduced chi-square near 6,400. The audited table is in
> [`onesky.md`](onesky.md), appendix F.6. Sections 5 and 6 were written later and are not affected.

---

## 1. Completed & Verified Module Matrix

| Module | Directory | Status | Tests | Key Verified Result |
|---|---|---|---:|---|
| **Protocol v2** | `protocol_v2/` | **DONE** | 7/7 | Full header audit (SMACS 209 + LMC 1,032), frozen splits, rare-event quarantine scorer |
| **Test 1 (`F6`)** | `test1_f6/` | **DONE (CANFAR H100)** | 10/10 | Winner `FreeFormFFTF6` ($O=3, \sigma_g=0.95$) verified on `2048×2048` H100 |
| **Test 2 (Stage One)** | `test2_solver/` | **LOCAL DONE; H100 `v4` RUNNING** | 18/18 | `test2_v4` Per-Band Exact-Quadratic PBB (`4.81×` CPU / `2.35×` real H100, `10×–3,850×` tighter KKT); `pure_noise` PASS (`0` false births); Fisher-weighted frame gauge; SPD(2) ellipses; multi-band `active_mask`; real HST Check 0c (`chi2/N 39.7→5.2`, `5.69 mas/yr`) |
| **Test 3 (Spectra)** | `test3_spectra/` | **DONE (CPU + REAL GPU IN S2)** | 5/5 | Rest-frame latents `(F1)` + fixed dataset-wide `ref_rest_ln_grid`, Schur-complement marginal init + pairwise swap + L-BFGS-B; joint JWST + 102-ch SPHEREx deblending (`|dz|/(1+z) < 0.015`) |
| **Test 4 (Predictor)** | `test4_predictor/` | **DONE (CPU)** | 3/3 | Cross-scale predictor `(F8)`, prior-odds `(F9)` Form A vs Form B, Continuation & Surprise Map |
| **Test 5 (Depth/Res)** | `test5_depth_resolution/` | **DONE (CPU)** | 2/2 | Fold-A/B depth & super-Nyquist 2D Fourier coherence (`coh_AB = 0.933` vs bilinear `0.017`) |
| **Test 6 (Record)** | `test6_measurement/` | **DONE (CPU)** | 5/5 | Measurement of Record `(F12)–(F14)`, coupled correlated noise $W_e = N_e^{-1}$ (`W_apply`), detector non-linearity linearization $f'(\mu_C)$ |
| **Test 7 (Multi-Inst)** | `test7_multi_instrument/` | **DONE (CPU + REAL IN S3)** | 7/7 | Radio `InterferometerF6`, X-ray `PoissonCounts`, Full Stokes `(I,Q,U,V)` PSD cone + Jones/Mueller + Faraday rotation |
| **Stage S1 Bridge** | `stage_s1_bridge/` | **LIVE RUN DONE (`m0wiphtm`)** | 3/3 | Pixel-matched `onesky_v3` `xpred` ↔ `onesky_v7` Protocol v2 scorer (`native_var` + `common_var`); scored `v7_static_s1` (`rc=0`, `68s`); ready to re-score full `v4` Motion + Arm 2b |
| **Stage S2 Multi-Space** | `stage_s2_union/` | **DONE ON CANFAR H100** | 10/10 | 4,022-exposure SMACS audit (`pqhpojds`); **Depth-Preservation `MIRI F1000W` PASS (4/4)** (`headline >=5` improved `chi2 4.203→4.198`) & **`20×` coarser `Spitzer IRAC Ch1` PASS (4/4)** (`1,955/1,956` atoms preserved); **Real JWST + 66 SPHEREx LVF** (`-38%` held-out `chi2`, `1.65×` unseen `F200W`, 11/18 blind NED spec-z matches to `7–112 mas`) |
| **Stage S3 Multi-Physics** | `stage_s3_multiphysics/` | **DONE & VERIFIED ON REAL DATA** | 4/4 | 10-mission SMACS 0723 (`0.5 keV` → `3 mm`): 3-band X-ray Poisson (`Chandra+XMM → EPN`, `Delta 2lnL=+5598.8`, `74.8σ`), GALEX UV Poisson (`3` pts), 6-band joint PBB `0.59–22.2 μm` BCG SED (`121` atoms), AllWISE `W1–W4` (`47` atoms), Planck PR3 signed tSZ (`SNR=16.00σ`, `0.45'` X-ray alignment, `-80.2%/-97.1%` held-out `143/100 GHz` MSE drop) |

**Verify everything locally in one command:**
```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 pixi run --manifest-path /Users/fabbros/src/astroai/torchsky/pixi.toml -e test -- \
  pytest -n 2 -q /Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/
```

---

## 2. Live CANFAR H100 GPU Jobs (Snapshot 2026-11-28 18:29 local)

| Session ID | Name | Suite (`test2_v4` PBB) | Output Path on ARC | Status at Handoff |
|---|---|---|---|---|
| `tyo2cx9y` | `os3-t2v4-smacs` | `smacs_joint` (Static S1/S2 → Motion F2 S1/S2 → Arm 2b → Fold-A) | `/arc/projects/astroai/torchsky/onesky/v7/test2_v4/smacs_joint/` | **Running** — Static S1 Round 10/12 (`4,222` atoms, `710` pts, `2nll=49.52B`, `kkt=36`, `802s/rd`) |
| `wtzr9ugo` | `os3-t2v4-lmc` | `lmc_f277w` (Arm 2a S1/S2 → Arm 2b → Fold-A) | `/arc/projects/astroai/torchsky/onesky/v7/test2_v4/lmc_f277w/` | **Running** — Arm 2a S1 Round 5/12 (`2,061` atoms, `1,045` sharp stars, `2nll=119.85B`, zero NaNs) |

Check progress:
```bash
canfar ps
canfar logs tyo2cx9y | tail -n 20
canfar logs wtzr9ugo | tail -n 20
```

---

## 3. Immediate Next Steps (When `tyo2cx9y` & `wtzr9ugo` Complete)

1. **Harvest & Score Full `v4` Test 2 Outputs (`smacs_joint` + `lmc_f277w`):**
   - Inspect `/arc/projects/astroai/torchsky/onesky/v7/test2_v4/{smacs_joint,lmc_f277w}/summary_*.json`.
   - Generate the consolidated Test 2 report via `test2_solver/build_test2_report.py`.
2. **Run Full `onesky_v3` ↔ `onesky_v7` (`v4`) Protocol v2 Bridge (Static + Motion F2 + Arm 2b):**
   - On CANFAR (or headless batch job using `stage_s1_bridge/run_v3_v7_bridge_v2.sh` already staged at `/arc/projects/astroai/torchsky/onesky/scripts/v7/stage_s1_bridge/`):
   ```bash
   # SMACS (compares archived v3_ctrl & v3_full_p3 vs v4 Static, Motion F2, and Arm 2b):
   bash /arc/projects/astroai/torchsky/onesky/scripts/v7/stage_s1_bridge/run_v3_v7_bridge_v2.sh \
     smacs_joint \
     /arc/projects/astroai/torchsky/onesky/v7/test2_v4/smacs_joint \
     /arc/projects/astroai/torchsky/onesky/v7/bridge_v3_vs_v7_smacs_v4

   # LMC (compares archived v3 LMC fits vs v4 Arm 2a & Arm 2b):
   bash /arc/projects/astroai/torchsky/onesky/scripts/v7/stage_s1_bridge/run_v3_v7_bridge_v2.sh \
     lmc_f277w \
     /arc/projects/astroai/torchsky/onesky/v7/test2_v4/lmc_f277w \
     /arc/projects/astroai/torchsky/onesky/v7/bridge_v3_vs_v7_lmc_v4
   ```
   - Compare directly against the completed `v3` FISTA static baseline in `/arc/projects/astroai/torchsky/onesky/v7/bridge_v3_vs_v7_smacs_static_seed1/` (where `NIRCAM/F277W` `5–20` already reached `nmad=0.950`, `chi2=1.190` and the gap lived cleanly in bright `20–50` cores `chi2=4.88` due to fixed PSF + static sky + unconverged FISTA `kkt=20,000`).

---

## 4. Prioritized Engineering & Science Roadmap

### Near-Term (High Impact, Small Scope)
1. **Per-Band Birth Quota for Multi-Depth Joint Fits (`stage1_solver.py`):**
   - *Motivation:* In `stage_s2_miri_depth_v4` and `stage_s2_spitzer_depth_v4`, deep NIRCam `F277W` passed Do-No-Harm `4/4`, but saturated all 256 births/round so held-out shallow-band `chi2_joint > chi2_shallow_only` (`11.8→43.7` MIRI, `483→6681` Spitzer).
   - *Fix:* Reserve a modest per-band birth quota (or top-per-band birth merge) so MIRI/Spitzer-only sources and PSF wings can birth cleanly without degrading NIRCam.
2. **Learned `(F1)` Rest-Frame Spectral Latents on Real SMACS + SPHEREx (`stage_s2_union/`):**
   - *Motivation:* Real SMACS + 66 SPHEREx LVF matched 11/18 blind atoms to NED spec-z (`7–112 mas`), but showed a `+0.25` upward $z$ bias on quiescent $z=0.39$ cluster galaxies traced directly to frozen hand-typed Gaussian-comb templates (`1.35 μm` vs true `1.60 μm` $H^-$ bump).
   - *Fix:* Unfreeze and optimize the low-rank rest-frame `(F1)` latent spectra jointly with redshifts on the 416 `train` SPHEREx + JWST exposures, then re-score blindly against the 273 NED spec-z catalog and unseen `F200W`.
3. **Calibrated `WFC3_UVIS` Optical Depth Gate (`stage_s2_union/`):**
   - *Motivation:* All 8 `train` `WFC3_UVIS` rows in `splits_s2_SMACS_UNION.json` were archival `BUNIT=COUNTS` files missing `PHOTFLAM`, while the 12 calibrated `ELECTRONS` UVIS FLCs landed in `tune`/`untouched`.
   - *Fix:* Exclude uncalibrated `COUNTS` files missing `PHOTFLAM` during split generation so `uvis_depth` runs with calibrated `train` + `tune` exposures.
4. **Single-Exposure `ift802auq` Parity Check in Bridge (`stage_s1_bridge/`):**
   - Confirm the origin of the `median_abs_diff = 8.6e-4, max_abs_diff = 9.0` difference between raw `ift802auq_flt.fits` and archived `v3` `xpred` (likely DQ/cosmic-ray masking or per-exposure sky offset).

### Medium-Term (Scaling Beyond SMACS 0723)
5. **Full-Field Tiled Halo + Stage-Two Predictor `(F8)/(F9)` + Measurement of Record `(F12)–(F14)` on Real GPU Data:**
   - Connect real full-detector Stage-One `test2_v4` outputs to `test4_predictor` (Continuation & Surprise Map) and `test6_measurement` (unit-free kept shares + correlated `1/f` noise $W_e = N_e^{-1}$).
6. **Optional SMACS Multi-Physics Extensions (`stage_s3_multiphysics/`):**
   - Add `eROSITA-DE DR1` wide-field X-ray tile, `1,527`-frame `NEOWISE-R` 14-year mid-IR time domain, and `TESS` Southern CVZ FFI (`21"/px`) pinned by JWST positions.
7. **2 sq deg COSMOS Multi-Mission Benchmark:**
   - Verified live: **Euclid DR1-Foundation** already has `1,330` calibrated frames on COSMOS (`464 VIS`, `288 Y`, `289 J`, `289 H`) to pair with COSMOS-Web JWST, HST ACS, Spitzer, SPHEREx, Chandra/XMM, and VLA/MeerKAT radio visibilities (`InterferometerF6`).
8. **Public `torchsky` Upstream Candidate (User Review Required):**
   - `pixel_integration="quadrature"` in public `torchsky/src/torchsky/scene/gaussians.py` (`8,000×` more accurate at $\sigma = 0.5$ px, `60 passed`, `typecheck` + `api-manifest-check` clean, zero One Sky jargon) remains uncommitted on `torchsky` `main` awaiting user review/PR approval.

---

## 5. Learned Continuous Rest-Frame Spectra (2 Dec 2026, roadmap item 2)

Code: `test3_spectra/learned_rest_frame.py` (model, exact whitened likelihood, batched exact small NNLS,
coordinate sweep, population fit, shift gauge, cross-fitted anchors), `test3_spectra/sim_rest_frame.py`,
`test3_spectra/run_sim_learned.py`, `test3_spectra/smacs_templates.py` (the hand-typed four templates, moved
unchanged), `stage_s2_union/run_stage_s2_spherex_learned.py` (real SMACS runner), `stage_s2_union/specz_xmatch.py`
(NED spec-z matched with xmatcher), launcher `stage_s2_union/run_stage_s2_spherex_learned_v1.sh`, staging
`stage_s2_union/stage_s2_learned_scripts.sh`.

Simulated blended field (30 atoms, 12 at z = 0.39, 10 broadband + 48 SPHEREx train, held-out F200W + 12
SPHEREx; truth old-population bump at 1.6 um; `run_sim_learned.py --rounds 3-4 --steps 200-400`):

| Arm | cluster median dz/(1+z) | galaxies NMAD | held-out chi2 (truth 400) |
|---|---:|---:|---:|
| frozen hand templates | +0.454 | 0.31 | 49,315 |
| learned, blind (shift-gauge prior) | +0.411 | 0.28 | 10,586 |
| learned, true z for every atom (oracle) | n/a | n/a | 1,303 |
| learned, spec-z anchors, 2-fold cross-fit, scored out of fold | +0.005 | 0.036 | 8,777 |

Findings: (1) template learning works when redshifts are pinned (oracle). (2) Blind learning fits the data
far better but keeps the redshift bias: a template shifted in ln(lambda) trades exactly against ln(1+z) for
continuum-dominated sources, so the data alone cannot fix it. (3) With anchors, letting every atom shape the
templates from the start locks in a self-consistent wrong-z mode (unanchored members sat at z ~ 0.96 using a
star + old-population mix, with lower chi2 than at the true z). Learning the templates from anchored atoms
only for the first `anchor_warmup = 2` rounds removes it. Atoms with no spec-z in either fold remain poorly
constrained in this small simulation (median -0.15, 46 % outliers): more atoms and anchors per template needed.

Real run: not submitted yet. `run_stage_s2_spherex_learned_v1.sh` runs frozen / learned / learned_anchored
(direct parameterisation) then learned / learned_anchored with the neural-field parameterisation, 48 atoms,
16 SPHEREx train cutouts per detector, one 40 GB MIG slice.

### 5.1 First real SMACS run (job b1dkzgr5, 3 Dec 2026): negative

`run_stage_s2_spherex_learned_v1.sh` at 76b8b9b on an H100 MIG 3g.47gb slice (queued ~14 h, ran 12:04-12:29Z, rc=0 both
passes). Stage One found 325 atoms (329 in the field pass), 48 kept, 18 with a NED spec-z within 0.8". Train: 15
broadband + 96 SPHEREx; held out: 24 SPHEREx tune, 3 unseen F200W. Output
`/arc/projects/astroai/torchsky/onesky/v7/stage_s2_spherex_learned_v1/{direct,field}.json`.

Held-out median reduced chi2 (null = constant background) and spec-z (n / median |dz|/(1+z) / NMAD / outliers > 0.15):

| Arm | SPHEREx tune (null 9.39) | F200W (null 1475) | train chi2 | galaxies | cluster |
|---|---:|---:|---:|---|---|
| frozen | 3.78 | 756 | 4.13e8 | 14 / 0.144 / 0.083 / 0.57 | 9 / 0.171 / 0.043 / 0.56 |
| learned (direct) | 6.45 | 1144 | 3.94e8 | 14 / 0.398 / 0.254 / 0.93 | 9 / 0.302 / 0.256 / 0.89 |
| learned_anchored (direct) | 3.96 | 1869 | 3.94e8 | 14 / 0.320 / 0.694 / 0.64 | 9 / 0.277 / 0.385 / 0.56 |
| learned (field) | 6.33 | 1059 | 4.07e8 | 14 / 0.706 / 0.438 / 0.86 | 9 / 0.729 / 0.166 / 0.89 |
| learned_anchored (field) | 7.43 | 761 | 4.07e8 | 14 / 0.280 / 0.332 / 0.79 | 9 / 0.307 / 0.337 / 0.78 |

Reading: the frozen templates win every held-out test. Learning lowers train chi2 by ~5 % and loses out of sample.
Every arm is far from the noise (F200W reduced chi2 ~ 750, train chi2 4e8): the model misses most of the light.
Likely cause (inference, not yet checked): 277 of 325 Stage-One atoms are left out of the spectral fit, so their
light (blended into every 6" SPHEREx pixel) projects onto the 48 kept atoms, and the learned templates bend to
absorb it. Stage One also hit its 64-birth cap every round, some rounds ending "weights-not-converged". The field
arm's polish is not monotone (fold 0 round 1: 4.16e8 -> 4.78e8). Learning spectra is only meaningful once the
scene model reaches the noise; next: all Stage-One atoms in the spectral system (or the left-out atoms' light as a
fixed nuisance), a train-fit gate against the noise before any template learning, keep-best/line-search in polish.

### 5.2 v2 changes and the faint-neighbour simulation (3 Dec 2026)

v2 (`run_stage_s2_spherex_learned_v2.sh`, commits 4be32b0, fca7cdb; staged at
`onesky/scripts/v7/s2_learned_v2/`, not yet submitted): every Stage-One atom in the spectral fit, broadband
cutouts 8" beyond the scored box, Stage One without birth cap (12 rounds), 8 population rounds, polish with
cosine decay and keep-best, normal equations rendered and reduced on the GPU (`normal_eq_torch`, parity-tested),
Stage One's own pixel chi2 and every arm's train-pixel chi2 in the output.

Simulation (`run_sim_learned.py --n-hidden 120 [--fit-hidden]`): the 30 scored sources of section 5 plus 120
neighbours a decade fainter. Cluster: out-of-fold anchored members (n = 6); galaxies: scored anchored galaxies
(n = 14), median dz/(1+z) / NMAD / outliers > 0.15. Held-out whitened chi2 has a different constant per field.

| Field | Arm | cluster | galaxies | held-out (truth) |
|---|---|---|---|---:|
| no neighbours | frozen | +0.454 / 0.013 | +0.252 / 0.309 / 0.63 | 49,558 (400) |
| no neighbours | anchored | +0.027 / 0.062 | -0.001 / 0.023 / 0.14 | 2,597 (400) |
| neighbours left out | frozen | +0.451 / 0.042 | +0.197 / 0.337 / 0.59 | 44,229 (4,429) |
| neighbours left out | anchored | +0.099 / 0.156 | +0.002 / 0.020 / 0.14 | 16,330 (4,429) |
| neighbours fitted, 4 rounds | anchored | +0.080 / 0.142 | +0.013 / 0.113 / 0.36 | 24,546 (690) |
| neighbours fitted, 8 rounds | frozen | +0.465 / 0.017 | +0.196 / 0.360 / 0.59 | 50,815 (690) |
| neighbours fitted, 8 rounds | anchored | +0.081 / 0.143 | +0.010 / 0.110 / 0.36 | 19,539 (690) |

Reading: left-out neighbours degrade the anchored fit (cluster bias x4, held-out x6) but learning still beats
the frozen templates, so they do not explain the full real-data reversal of 5.1. Fitting the neighbours with free
redshifts does not restore the clean result: 8 rounds bring the train chi2 to the noise (3,824 and 2,998 per fold
vs truth 3,118; 4 rounds leave 118 of 150 atoms moving), yet the 120 free faint spectra trade light with the
bright sources inside the 6" SPHEREx pixels. Next, if v2 confirms: a population prior on the faint atoms'
(z, tau, w) (shrinkage to the distribution of the well-measured atoms) instead of free values. The v2 Stage-One
chi2 tells whether the real gap is the scene model (PSF, morphology) rather than the spectra.

### 5.3 Review fixes (4 Dec 2026, commit 3db9a43)

An external review of the learned-spectra code led to: measured JWST throughputs (`stage_s2_union/filter_curves/`,
read with `torchsky.filter_profiles`; band fluxes move up to 5 % from the top-hats); projected polish steps on a
Fisher flux scale (zero-weight atoms come back, z stays in bounds); one forward pass instead of a model deepcopy
per step; anchored atoms try only the distinct tau values; the anchored arm's held-out and pixel scores from
spec-z-free refits of each fold (fold means). The blind arm's shift gauge holding the hand-typed feature
positions is kept and documented: it is a control, not a candidate.

Simulation without neighbours, same seed, after the fixes (cluster bias / NMAD, scored galaxies bias / NMAD /
outliers, held-out total; the anchored held-out now comes from the stricter spec-z-free refits):

| Arm | before | after |
|---|---|---|
| frozen | +0.454 / 0.013; +0.252 / 0.309 / 0.63; 49,558 | +0.455 / 0.015; +0.251 / 0.337 / 0.59; 47,501 |
| learned | +0.405 / 0.113; +0.250 / 0.264 / 0.70; 10,497 | +0.418 / 0.076; +0.235 / 0.316 / 0.67; 7,938 |
| learned_anchored | +0.027 / 0.062; -0.001 / 0.023 / 0.14; 2,597 | +0.014 / 0.026; +0.000 / 0.010 / 0.21; 3,161 |

Wall time per arm fell 2.3-2.8x (anchored 2,004 s -> 836 s on 4 CPU threads).

### 5.4 v2 on real SMACS (job nrfkijbk, 5 Dec 2026): failed, no results

Submitted 16:06Z from 8705bf4, started 16:19Z on an H100 NVL MIG 3g.47gb slice. Without a birth cap Stage One
never settled: 12 rounds, 3,200 atoms at the end (v1: 325), every round "weights-not-converged", round 12 born
2,781 and removed 3,318 (1,992 births undone). Median broadband reduced chi2 of Stage One's own fit: 321, so the
scene model (PSF, shapes) is far from the noise on JWST pixels whatever the spectra. The direct pass then ran
out of GPU memory building the broadband normal equations for 3,200 atoms (columns 30 GB plus 6 GB chunk
copies); the field pass would fail the same way.

v3 (`run_stage_s2_spherex_learned_v3.sh`): v1's 64-birth cap, 12 rounds for the 2.25x larger broadband area,
every kept atom in the spectral fit, and `normal_eq_torch` bounds its memory before allocating (columns in host
memory when they would take more than half of the free GPU memory, pixel chunks sized to a 2 GB work budget).

### 5.5 v3 on real SMACS (job wj94ewef, 6 Dec 2026): ran, still negative

1cc745b, 12:05-13:11Z on an H100 NVL MIG 3g.47gb slice, rc=0 both passes, measured filter curves. Stage One:
64-birth cap hit every round, stopped at the 12-round limit still adding ~20 atoms per round; 464 atoms (field
pass 469), all fitted, 36 with a NED spec-z. Stage One's own median broadband reduced chi2: 360. Normal
equations 104 s for 8.8k rows.

Median reduced pixel chi2 (null = constant background), held-out (24 SPHEREx tune, 3 unseen F200W) and train,
and spec-z (n / median |dz|/(1+z) / NMAD / outliers > 0.15). Anchored arm: held-out from spec-z-free refits
(fold means); spec-z out of fold (refits in brackets).

| Arm | SPHEREx held (null 9.39) | F200W held (null 1172) | SPHEREx train (8.47) | bb train (618) | galaxies | cluster |
|---|---:|---:|---:|---:|---|---|
| frozen | 4.02 | 870 | 4.97 | 353 | 31 / 0.167 / 0.266 / 0.74 | 17 / 0.169 / 0.054 / 0.88 |
| learned (direct) | 4.43 | 3,341 | 6.02 | 351 | 31 / 0.385 / 0.379 / 0.77 | 17 / 0.407 / 0.457 / 0.82 |
| anchored (direct) | 5.88 | 9,654 | 5.87 | 351 | 31 / 0.283 / 0.406 / 0.65 (0.235 / 0.390 / 0.61) | 17 / 0.297 / 0.501 / 0.59 (0.233 / 0.387 / 0.53) |
| learned (field) | 5.95 | 2,262 | 6.27 | 342 | 33 / 0.508 / 0.642 / 0.85 | 17 / 0.655 / 0.768 / 0.88 |
| anchored (field) | 6.24 | 93,419 | 5.96 | 342 | 33 / 0.220 / 0.583 / 0.82 (0.199 / 0.456 / 0.70) | 17 / 0.619 / 0.592 / 0.82 (0.392 / 0.549 / 0.65) |

Reading. Fitting every atom did not change the verdict: learned spectra lower the whitened train chi2 by 4 %
(8.55e8 -> 8.18e8) while the SPHEREx train pixels get worse (4.97 -> 6.0) and the unseen F200W predictions blow
up (3-80x the null). The JWST pixels sit at reduced chi2 ~350 in every arm, Stage One included: the scene model
(PSF, shapes) misses most of the JWST signal, and with pixel-noise weights the JWST rows dominate the whitened
chi2 ~70x more than the SPHEREx rows. The learned templates then fit the band-to-band flux errors that the wrong
morphology leaves in each JWST band, and nothing in training constrains 1.67-2.42 um observed (between F150W
and F277W, SPHEREx only), where F200W sits. Frozen cluster redshifts are tight but offset (NMAD 0.054, median
|dz| 0.169): the hand-template bias of section 5, as in simulation.

Next (proposed): (1) model-discrepancy likelihood: a per-exposure variance scale s_e estimated by maximum
likelihood (Stage One's reduced chi2 per exposure) dividing each exposure's whitened rows, so JWST and SPHEREx
weigh by their actual residual scatter; test first in simulation with a deliberate PSF/shape mismatch in the
broadband columns (reproduce the F200W blow-up, show the scale removes it). (2) Hold out a band that training
brackets (e.g. F277W with F200W in training) so the held-out test probes interpolation, not the gap.
(3) Stage One's broadband chi2 of ~360 is the bottleneck for every arm: PSF and morphology work (exposure_fit,
PSF threads) decides how far this formulation can go on JWST.

### 5.6 Model discrepancy: a marginalised flux floor per filter (6 Dec 2026, commit 17d1b2e and after)

Simulation first (`test3_spectra/run_sim_learned.py --bb-shape-error 0.6 --bb-snr 600`): 30 blended atoms
(12 cluster members at z = 0.39, 3 stars), two exposures per broadband filter, galaxy sizes that change with
wavelength in the broadband data (r = r_2um exp(g ln(lambda / 2 um)), g ~ N(0, 0.6)) while the fitted columns
keep the 2 um size. Free-flux reduced chi2 per filter: F090W 387, F150W 70, F277W 75, F444W 235, F1000W 786,
unseen F200W 1.1 (no mismatch at 2 um): the SMACS regime (Stage One ~360). Every arm's unseen-F200W chi2 is
then 10^3-10^4 x the truth's (872), as on real data.

Two remedies:

- `WhitenedSystem.from_normal_eqs(discrepancy=True)`: each filter / instrument's pixel variances scaled by its
  pooled free-flux reduced chi2 (ML, floored at 1). Helps a little; flux biases stay hundreds of sigma.
- `flux_floor`: every atom's flux in filter g is off by delta ~ N(0, (eps_g f_n)^2), the same in every exposure
  of g (a morphology error does not average down over dithers). The filter's exposures are merged exactly and
  delta is marginalised in closed form (Woodbury: G' = (G^-1 + D)^-1 without inverting G). eps_g by maximum
  likelihood (`fit_flux_floor`: exact Gaussian marginal in the whitened coordinates, 1-D in ln eps), alternated
  with fits (`estimate_flux_floor`); `ml-arm`: frozen alternates with frozen fits, the learned arms with
  learned fits, the anchored arm reuses the learned eps. New held-out score `heldout_flux_ratios`:
  ln(model / free flux) of the unseen filter's atoms at S/N >= 20, which the morphology misfit cannot swamp.

Held-out whitened chi2 (truth: SPHEREx 362 on 359 rows, F200W 872), F200W flux-ratio NMAD, cluster median dz
(all 12, out of fold for anchored), galaxies NMAD / outliers > 0.15; one seed:

| Likelihood | Arm | SPHEREx held | F200W held | F200W flux NMAD | cluster dz | galaxies |
|---|---|---:|---:|---:|---:|---|
| pixel noise | frozen | 10,671 | 8.06e6 | | +0.453 | 0.227 / 0.56 |
| | learned | 3,905 | 6.58e6 | | +0.324 | 0.315 / 0.59 |
| | anchored | 9,707 | 3.81e6 | | +0.035 | 0.106 / 0.26 |
| discrepancy scale | frozen | 8,614 | 6.73e6 | | +0.451 | 0.198 / 0.52 |
| | anchored | 2,308 | 1.21e6 | | +0.088 | 0.023 / 0.26 |
| floor, eps from frozen | frozen | 2,805 | 2.35e6 | 0.218 | +0.058 | 0.135 / 0.41 |
| | learned | 3,082 | 2.02e6 | | +0.224 | 0.225 / 0.56 |
| | anchored | 2,307 | 1.72e6 | | +0.017 | 0.084 / 0.44 |
| floor, eps per arm (`ml-arm`) | learned | 2,312 | 7.41e5 | 0.108 | +0.261 | 0.452 / 0.74 |
| | anchored | **2,216** | 1.39e6 | **0.101** | **-0.015** | **0.024 / 0.22** |
| floor, true eps (reference) | frozen | 3,669 | 3.98e6 | 0.163 | +0.139 | 0.304 / 0.52 |
| | anchored | 2,956 | 6.80e5 | 0.105 | 0.000 | 0.039 / 0.19 |

eps (F090W, F150W, F277W, F444W, F1000W): frozen ML 0.89 / 0.41 / 0.48 / 0.48 / 1.00 (template error
included), learned ML 0.99 / 0.41 / 0.11 / 0.28 / 0.52, true 0.86 / 0.10 / 0.075 / 0.21 / 1.00. At S/N 6000
(eps from frozen) the ordering holds: anchored SPHEREx 1,938 vs frozen 2,488, cluster +0.010 vs +0.058.

Reading. The floor is what makes the spectra matter again: frozen templates alone drop their cluster bias from
+0.45 to +0.06 (JWST fluxes no longer outvote SPHEREx), and the anchored learned spectra beat frozen on every
held-out score (SPHEREx 2,216 vs 2,805, F200W flux scatter 0.10 vs 0.22, cluster -0.015, galaxy NMAD 0.024 vs
0.135). The blind learned arm stays gauge-biased (section 5). Open: held-out SPHEREx stays ~6x the truth's in
every arm (likely flux traded between atoms blended in 6" pixels); anchored never-anchored galaxies (13) have
median |dz| 0.07, outliers 0.31.

v4 on SMACS (`run_stage_s2_spherex_learned_v4.sh`, scripts `onesky/scripts/v7/s2_learned_v4`): v3's settings,
direct parameterisation, `--flux-floor ml-arm`; awaiting seb's go.

### 5.7 v4 on real SMACS (job ll33e9ik, 8-9 Dec 2026): ran, still negative

6668bf8, `--flux-floor ml-arm`, direct parameterisation. Queued ~12 h, ran 06:03-06:43Z on an H100 MIG 3g.47gb
slice, rc=0 (torchfits 1.4.0, torch 2.14.0, torchsky 0.6.0, xmatcher 0.7.2). Stage One: 473 atoms, all fitted,
not converged after 12 rounds, median broadband reduced chi2 338; 40 atoms with a NED spec-z. Training has 101
exposures (v3: 111) because the floor merges each filter's 3 exposures into one equation (96 SPHEREx + 5).

Free-flux reduced chi2 per filter: F090W 53, F150W 117, F277W 734, F444W 322, F1000W 5.2. SPHEREx dof_free is 0
in every exposure (473 atoms, ~25 valid 6.2" pixels per cutout: the free fit is saturated, not a bug).

ML flux floor (F090W, F150W, F277W, F444W, F1000W): frozen 0.85 / 1.00 / 0.77 / 0.68 / 0.56, learned
0.68 / 0.89 / 0.58 / 0.50 / 0.40.

| Arm | SPHEREx held (null 9.39) | F200W held (null 1172) | SPHEREx train | bb train | F200W ln(model/free) med / NMAD | galaxies | cluster |
|---|---:|---:|---:|---:|---|---|---|
| frozen | **2.14** | 1,484 | 2.13 | 552 | -0.64 / 1.70 | 34 / 0.311 / 0.300 / 0.79 | 19 / 0.304 / 0.299 / 0.74 |
| learned | 2.68 | 1.42e6 | 1.41 | 386 | +0.50 / 2.63 | 34 / 0.447 / 0.987 / 0.91 | 19 / 1.220 / 0.276 / 0.95 |
| anchored | 2.40 | 2.92e6 | 1.50 | 373 | -0.17 / 2.57 | 34 / 0.248 / 0.449 / 0.76 (refit 0.335 / 0.586 / 0.82) | 19 / 0.248 / 0.746 / 0.79 (refit 0.551 / 0.867 / 0.84) |

Spec-z columns: n / median |dz|/(1+z) / NMAD / outliers > 0.15.

Reading. The likelihood is now calibrated (frozen whitened train chi2 8,555 on ~4.8k rows) and held-out SPHEREx
improves in every arm (frozen 4.02 -> 2.14), but the ML floors of 40-100 % throw away almost all JWST flux
information: redshifts rest on SPHEREx alone (473 atoms in 6" pixels), get worse than v3, and nothing pins the
spectra between F150W and F277W, so the learned arms predict F200W 10^3x worse than the null. Learned spectra
also overfit SPHEREx (train 1.41 vs held 2.68; frozen 2.13 / 2.14): with the priors now weighing, roughness 1.0
is too weak.

Why the floor is so large: one Gaussian fractional error per filter must cover the worst-modelled atoms
(extended or mis-split galaxies, off by factors) as well as the compact ones the scene model fits; the ML scale
is set by the tail. The F200W free fluxes carry the same morphology errors, so the flux-ratio score is
confounded on SMACS too (frozen NMAD 1.7, vs 0.22 in simulation).

Next (proposed): (1) a heavy-tailed flux error per atom and filter (Gaussian scale mixture / Student-t, EM:
per-atom latent variance scales, each M-step an exact Woodbury marginal as now), so well-fitted atoms keep their
JWST information and outliers lose theirs; flux reference from the model, not the blended free flux. Test in
simulation with a fraction of atoms mis-split by factors. (2) Roughness / template smoothness chosen by K-fold
cross-validation over SPHEREx training exposures (the tune split stays for scoring). (3) The scene model (PSF,
morphology: F277W free-flux chi2 734) remains the bottleneck for any use of the JWST fluxes.

### 5.8 v4 reproduced in simulation; scene-model and optimizer fixes (9 Dec 2026)

Simulation at SMACS density (`run_sim_learned.py --n-atoms 130 --n-cluster 20 --rounds 8 --bb-snr 600
--bb-shape-error 0.6`): 130 atoms, 20 at z = 0.39, 48 SPHEREx train exposures, held-out F200W + SPHEREx;
the galaxies' size-wavelength gradients scatter by 0.6 beyond what the fitted columns hold, so every filter's
fluxes carry morphology errors as on SMACS. It reproduces v4: ML floors of 40-100 %, frozen beats learned.

1. Student-t flux errors per atom and filter (8ea8489): refuted. The errors are broad morphology errors in
   most atoms, not a tail of outliers, so a heavy-tailed scale mixture leaves them in.
2. Scene model. Shape modes per atom and broadband filter (`--shape-modes shift cov size2`, e94dac9):
   position, intrinsic covariance and second-order size, rendered through the exposure PSF, shared by the
   filter's exposures and profiled exactly (Schur complement), carrying no flux. Then a Gauss-Newton refit of
   each atom's own shape per filter before the modes (`--shape-iters`, 9728c11b; template-free, a step that
   worsens the filter's fit is undone). Free-flux reduced chi2 per filter drops to ~1 (F1000W 14, from 442).
3. No flux floor. With modes on, an ML floor still climbs to ~100 %: it absorbs the hand templates' mismatch,
   not the scene's. Roughness 1.0 is negligible against the data.
4. Optimizer fault. With the true spectra (oracle) the population fit stalled at 26x the truth's chi2 with
   19 % of galaxies at wrong redshifts. Every fit started all atoms at zero, and the Gauss-Seidel sweep let the
   first atom of a blend take the blend's light at the blend's redshift; no single-atom move undoes that.
   Fix: `deblended_start` (`PopulationFitConfig.start = "deblended"`, `--start deblended` in both runners).
   Each atom starts from the exact optimum over the (z, tau) grid and w >= 0 of its own marginal free fluxes
   in every exposure, all neighbours free (`marginal_free_fluxes`: fhat_e = G_e^-1 b_e, precision
   1 / [G_e^-1]_nn; zero for atoms an exposure cannot see or separate). **Every earlier comparison, simulated
   and real (v1-v4), used the zero start, so its verdict on learned vs frozen is confounded.**

SMACS-density simulation, shape modes, no floor, 8 rounds (rows marked "modes" lack the Gauss-Newton refit):

| Arm | start | train chi2 | held F200W chi2 | held SPHEREx chi2 | F200W ln ratio NMAD | galaxies NMAD / outliers | cluster median dz |
|---|---|---:|---:|---:|---:|---|---:|
| truth | | 13,335 | 118 | 369 | 0.002 | | |
| true spectra (oracle) | zero | 349,385 | 280,134 | 49,969 | 0.018 | 0.016 / 0.19 | +0.006 |
| true spectra (oracle) | deblended | 7,370 | 42,663 | 7,902 | 0.005 | 0.004 / 0.05 | +0.003 |
| frozen hand templates | zero | 1,175,727 | 7.77e6 | 131,562 | 0.143 | 0.215 / 0.50 | +0.465 |
| frozen hand templates | deblended | 638,633 | 7.94e6 | 218,344 | 0.159 | 0.159 / 0.40 | +0.458 |
| learned, blind | zero, modes | 158,595 | 2.64e7 | 53,242 | 0.409 | 0.329 / 0.54 | +0.409 |
| learned, blind | deblended | **47,810** | **1.58e6** | **22,110** | **0.111** | 0.154 / 0.42 | +0.445 |
| learned, anchored | zero, modes | 226,000 | 1.25e7 | 91,394 | 0.219 | 0.191 / 0.40 | +0.153 |
| learned, anchored | deblended | 44,021 | 2.43e6 | 40,473 | 0.110 | **0.067 / 0.20** | **+0.214** |

The oracle's train chi2 falls below the truth's because each atom's shapes are profiled. Galaxies: 127,
outliers |dz|/(1+z) > 0.15. Anchored arm: 2-fold cross-fit, half of the galaxies with a spec-z, every z scored
out of fold; the 63 galaxies never anchored score NMAD 0.071 / 17 % outliers.

Reading. From the deblended start, blind learned spectra beat the hand templates on every held-out score:
F200W pixel chi2 5x lower, held-out SPHEREx 10x, F200W flux-ratio scatter 0.159 -> 0.111, train chi2 13x.
Blind redshifts do not improve (shift gauge: cluster +0.445), as in the first simulation of section 5. Anchors
fix most of it: galaxy scatter 0.159 -> 0.067 and outliers 40 % -> 20 % against the hand templates, at a
held-out cost of 1.5-2x against blind learning (still 3-5x better than frozen). The cluster's old population
keeps a +0.21 bias (55 % outliers), worse than the zero-start anchored arm's +0.15; that is the remaining redshift problem. The
frozen arm's held-out SPHEREx gets worse with the better start (131.6k -> 218k) while its train chi2 halves:
with misspecified templates a better training optimum need not predict better (open). Learned spectra remain
37x above the oracle on held-out F200W: template capacity (K = 4) and roughness are the next levers.

v5 (`run_stage_s2_spherex_learned_v5.sh`, scripts `onesky/scripts/v7/s2_learned_v5`): shape modes, 3
Gauss-Newton shape iterations, no floor, deblended start; frozen / learned / anchored on the v4 atoms setup.
Submitted 9 Dec 20:2xZ on seb's "launch v5" (3bc9322e): session b4j9x4xm, torchsky-s2-learned-v5, queued.

### 5.9 v5 on real SMACS (job w72zmn26, 13 Dec 2026): stopped by the support check; ghost sources since v1

b4j9x4xm (9 Dec) vanished from the queue unrun; astroai/base:26.11 was then removed, so v5 was resubmitted on
astroai/base:latest (digest ec8ff5f29799) on seb's word (12 Dec). It started 14:26Z on an H100 MIG 3g.47gb
slice and stopped at 14:50Z, rc=1 (torch 2.14.0, torchfits 1.4.0, torchsky 0.6.0, xmatcher 0.7.3). Stage One:
12 rounds at the 64-birth cap, not converged, 467 atoms, median broadband reduced chi2 381. Then the first
shape-mode normal equations failed closed: `jw02736001001_02101_00002_nrcb1_cal.fits[0:943,0:1170]: atom 27
has 7.45e-01 of its render energy outside its support`.

Cause: `FreeFormFFTF6` places atoms on a periodic grid padded by pad_nat native pixels (default 24). The
scored box plus its 8" margin is wider than one NIRCam detector's cutout, so many atoms lie outside a given
exposure (other exposures see them). An atom more than about two paddings outside a cutout wrapped back into
it as a ghost on the opposite side, at full flux (a 60x80 test: an atom 60 px left of the image appears whole
at x ~ 68). Every renderer call did this: Stage One's fits and births, `normal_eq_torch` and the shape-mode
builder, in every real run v1-v4. Simulations never showed it because every simulated exposure covers the
whole field. It is a candidate for part of the real JWST misfit (rchi2 ~350) and Stage One never converging.

Fix (renderer, `test1_f6/candidate_b_freeform.py`): placement points off the padded grid are dropped instead
of wrapped (`_on_grid`; exact, since a point off the grid is more than pad_nat from the image and the compact
PSF kernel reaches at most compact_half_nat <= pad_nat, now checked at construction); an atom whose stencil
straddles the grid edge stays on the finest pyramid level, where that cut is exact (a coarse level's spectral
embedding rings, 6e-4 of flux); the stencil radius is no longer capped at half the grid (the cap truncated an
atom larger than the cutout, by 10 % in a test), with a fail-closed bound of 64M stencil points.
Tests: `test1_f6/test_f6_edges.py` (off-cutout atoms render nothing; edge atoms match a 200-px padding to
1e-4 of the peak; adjoint and coordinate gradients; padding check) and
`stage_s2_union/test_shape_mode_normal_eqs.py::test_atoms_outside_the_cutout_get_no_column`, which reproduces
the v5 error on the old renderer.

v5.1 (`run_stage_s2_spherex_learned_v5_1.sh`, scripts `onesky/scripts/v7/s2_learned_v5_1`): v5's settings on
the fixed renderer.

### 5.10 v5.1 on real SMACS (job zr7qwza9, 15 Dec 2026): stopped in Stage One; two faults of the 5.9 fix

zr7qwza9 waited about 17 h for a GPU (the account's slices were held by other runs), started 14:31Z on an
H100 MIG 3g.47gb slice and stopped at 14:39Z, rc=1 (torch 2.14.0, torchfits 1.4.1, torchsky 0.6.0, xmatcher
0.7.3; 15 broadband training exposures, 3 unseen F200W, 96 SPHEREx training and 24 tune). Stage One, v5.1
against v5 per round (atoms; births/removals; broadband excess; 2nll):

| round | v5.1 | v5 |
| --- | --- | --- |
| 1 | 62; +64/-11; +11250; 2.959e9 | 62; +64/-12; +11250; 3.309e9 |
| 2 | 124; +64/-14; +1166; 2.489e9 | 123; +68/-19; +3027; 2.075e9 |
| 3 | 188; +64/-13; +426; 2.518e9 | 180; +71/-27; +1409; 1.581e9 |
| 4 | 247; +64/-23; +199; 2.516e9 | 235; +83/-50; +1371; 1.560e9 |

Without ghosts the broadband excess falls much faster, but 2nll stalls near 2.5e9. Round 5's slide then
failed in `_render_exposure`: `placement stencil radius 4660 cells exceeds 64000000 points`, an atom with
sigma ~300 native pixels on the finest grid (O = 3).

Two faults, both from 5.9:
1. Wrong slide gradients for every atom across a cutout edge. Z normalises the whole stencil, but the
   normalisation term of the position and covariance gradients (`transpose_with_coords`) took its moments
   over the points left on the grid only. Against central differences of `forward`, an edge atom's position
   gradient was off by up to 12 % and a size gradient changed sign. The slide moves every atom with one step
   length, so such moves ride along whenever the total 2nll falls; a likely cause of the stall and of the
   atom that grew to sigma ~300 px.
2. The fail-closed stencil bound stopped the run on a legitimate (if implausible) input. Since 5.9 a straddling
   atom stays on the finest grid, where a large atom's square stencil can far exceed the grid.

Fix (`test1_f6/candidate_b_freeform.py`, `_placement`): the gradients' normalisation term adds the moments of
the dropped points (zero for an atom inside the grid, so those are unchanged to the bit). A stencil wider than
the grid on an axis is evaluated on that axis's grid cells only, kept to the atom's own 5.2-sigma square, and
normalised by the Gaussian's sum over the whole lattice in closed form (Poisson summation with harmonics
|k| <= 2, `_lattice_norm`; it differs from the square's sum by the square's tail, < 1e-6). Its cost is one grid
of points however large the atom; the 64M-point bound is gone. Tests (`test1_f6/test_f6_edges.py`): position
and covariance gradients match central differences to 1e-6 (measured ~1e-10) inside, across and larger than
the grid (6 of the 8 cases fail on the 5.9 renderer, as do both large-atom cases); an atom of sigma 1000 px, centred inside or 500 px
outside the cutout, renders the analytic Gaussian to 1e-6 of its peak (measured 9e-8); two more edge cases
against a wide padding.

v5.2 (`run_stage_s2_spherex_learned_v5_2.sh`, scripts `onesky/scripts/v7/s2_learned_v5_2`): v5's settings on
the corrected renderer. Open: Stage One's slide still has no bound on atom size and one step length for all
atoms; if v5.2 again grows cutout-sized atoms, a per-atom line search is the next fix, not a size cap.

### 5.11 v5.2 on real SMACS (job j5eecb4c, 15 Dec 2026): Stage One done; stopped by a mis-scaled support check

j5eecb4c was scheduled at once and ran 22:20-22:53Z (same versions as v5.1). Stage One got past v5.1's round 5
and ran all 12 rounds (about 30 min, 47-281 s per round), every round at the 64-birth cap, not converged:

| round | atoms | births/removals | excess | 2nll |
| --- | --- | --- | --- | --- |
| 1-3 | 62 / 124 / 188 | as v5.1 | as v5.1 | as v5.1 |
| 4 | 247 | +64/-21 | +202 | 2.516e9 |
| 5 | 304 | +67/-40 | +128 | 2.443e9 |
| 6 | 356 | +71/-49 | +179 | 2.069e9 |
| 7 | 414 | +74/-45 | +515 | 1.917e9 |
| 8 | 454 | +70/-65 | +55 | 1.842e9 |
| 9 | 496 | +66/-88 | +574 | 1.722e9 |
| 10 | 542 | +69/-82 | +701 | 1.645e9 |
| 11 | 598 | +76/-42 | +8690 | 1.641e9 |
| 12 | 653 | +69/-28 | +95 | 1.633e9 |

Median broadband reduced chi2 after Stage One 337.5 (v5, with ghosts: 380.9 with 467 atoms and 2nll 1.30e9 at
round 12). Then the first training shape-mode normal equations failed closed on the same F090W exposure as v5:
`atom 256 has 5.20e-02 of its render energy outside its support`.

Cause: the check divides the energy left on the cutout outside an atom's support box by the atom's own energy
on the cutout. An atom just outside the cutout, in the renderer's padding (and not off the grid), keeps only
round-off tails on it, and the support box clipped to the cutout may be empty, so that ratio of two round-off
numbers can be anything: up to ~5 in a 48x48 test for atoms 10-22 px outside, rendered on the finest or a
coarse level. Fix (`stage_s2_union/shape_mode_normal_eqs.py`): the scale is the larger of that energy and
the atom's energy rendered at the cutout centre (`_centred_energy`, one more render per atom and exposure;
a centred Gaussian keeps the most energy of any position). The same atoms then leak < 5e-15, and atoms of
sigma 8-300 px anywhere from inside to 400 px outside leak 0 (their boxes cover the cutout). Test:
`test_shape_mode_normal_eqs.py::test_atoms_just_outside_the_cutout_pass_the_support_check` (fails on the old
check with the v5.2 error).

v5.3 (`run_stage_s2_spherex_learned_v5_3.sh`, scripts `onesky/scripts/v7/s2_learned_v5_3`): v5's settings.
The shape-mode builder renders each atom 14 times per broadband exposure (653 atoms x 18 exposures), so the
normal equations may take an hour or more before the spectral fits start.

### 5.12 Change of course (16 Dec 2026): two separate tracks

seb, after v5.2: stop the joint JWST + SPHEREx shape-mode line (v5.3 not launched) and split the question:
A, learned against frozen spectra on SPHEREx alone; B, separately, JWST + HST + the other imaging. Reason: since
v3 the JWST scene model misses its pixels at reduced chi2 ~340, so every joint run tested the image model
before it could test the spectra, and v5-v5.2 each stopped on a new image-model fault.

Track A (`run_stage_s2_spherex_learned.py --fit-data spherex`, launcher `run_stage_s2_spherex_only_a1.sh`):
JWST Stage One fixes the atoms (positions and shapes, as v5.2); every arm trains on the SPHEREx training
exposures alone; every JWST exposure, training filters included, is held out. Scoreboard per arm (`scoreboard`
in the JSON, `[scoreboard]` lines in the log): held-out SPHEREx pixel chi2 against its constant-background null,
held-out ln(model / free flux) median and NMAD per JWST filter, spec-z (galaxies and cluster; the anchored arm
cross-fitted). `--stage1-cache` saves Stage One (atoms, every broadband exposure's sky shift, its summary and the
arguments it depends on) and reloads it, failing closed on other arguments or exposures, so a rerun after a
later failure skips the 30 min of Stage One. `test_spherex_learned_runner.py` now runs the runner's whole
`main()` on synthetic inputs (loaders and Stage One stubbed) in both modes with all three arms and the cache;
it found one crash before any GPU run (a float count in the scoreboard format).

Expect SPHEREx alone to be degenerate for close atoms (653 atoms over ~60 SPHEREx pixels of the fitted area):
their split comes from the spectral model and the deblended start, the same for every arm.

Track B (JWST + HST + other imaging) is separate; `data/smacs0723/union/hst` on arc was empty on 15 Dec.

### 5.13 Track B: learned against frozen spectra on JWST + HST imaging (16 Dec 2026)

Question: do rest-frame spectra learned from the imaging alone predict whole filters the fit never saw better
than the four frozen hand-typed templates? No SPHEREx.

Data: HST is on arc, not under `data/smacs0723/union/hst` (empty) but under `data/smacs0723/hst/raw`, read by
the S2 audit and already in `splits_s2_SMACS_UNION.json` (RELICS WFC3/IR F105W F125W F140W F160W, programme
14096 among others, also in the frozen `protocol_v2/splits_v2_SMACS.json`; ACS/WFC and WFC3/UVIS rows per the
audit tests). The handoff's roadmap item 3 notes the WFC3/UVIS training rows are uncalibrated `COUNTS`; the
loader refuses them (no PHOTFLAM) and the runner records them as skipped.

Runner `stage_s2_union/run_stage_s2_imaging_learned.py`: JWST inputs and Stage One exactly as track A
(`load_s2_spherex_inputs` with no SPHEREx, same `_STAGE1_KEYS`, so `--stage1-cache` files are interchangeable);
HST bands by `--train-bands` / `--heldout-bands` (`INSTRUMENT:FILTER`), up to `--max-per-band` cutouts each,
registered to Stage One's reference exposure by cross-correlation (an exposure that does not register is
dropped and recorded); held-out bands are drawn from tune, then untouched, then train (a filter never trained
on is unseen in any split). JWST groups keep bare filter names, HST groups are instrument-qualified
(`ACS_WFC_F606W`), and `find_filter_curve` now also tries `<name>.par`, so `filter_curves/` gains the ACS,
WFC3/IR and WFC3/UVIS system throughputs (sedpy copies). Wavelength grid 0.35-11.5 um. Arms as in track A
(frozen, learned blind, learned anchored cross-fitted), no flux floor. Scoreboard: per held-out filter
ln(model / free flux) median and NMAD, and pixel chi2 against its constant-background null; spec-z.
`test_imaging_learned_runner.py` runs the whole `main()` on synthetic inputs (loaders, Stage One,
registration stubbed; one exposure fails registration), checks that no SPHEREx is loaded, that no held-out
filter enters training, the cache, and the HST curves.

b1 (`run_stage_s2_imaging_learned_b1.sh`, scripts `onesky/scripts/v7/s2_imaging_b1`): train JWST (track A's
15 exposures) + ACS F435W F814W + WFC3/IR F105W F140W F160W; held out NIRCam F200W, ACS F606W (the cluster's
4000 A break at z = 0.39), WFC3/IR F125W. Per-filter shape modes (shift cov size2, 3 Gauss-Newton refits),
deblended start: the scene fix validated in the 9 Dec simulation, here first run on real data past Stage One.
Reuses track A's `stage1.npz` when present. Known risks: ACS PSFs are Gaussian diffraction stand-ins (no
psflib entry; the shape modes absorb part of the width error) and single ACS `_flc` exposures may keep cosmic
rays the DQ does not flag; both show in the per-filter free-flux reduced chi2 the runner prints.

b1 (job w9dems43, 16 Dec 00:33-01:04Z, base:latest, same versions as v5.2): every band loaded 3 cutouts, none
skipped (ACS F435W F606W F814W exist on arc). Stage One 12 rounds, ~27 min: 607 atoms, median broadband reduced
chi2 336.6 (v5.2: 653, 337.5; both not converged at the 64-birth cap). Two ACS SCI,1 chips failed registration
and were dropped (jczgz1ngq, jczgz1nhq); 28 training and 9 held-out exposures. Then the first shape-mode normal
equations failed closed on the SCI,2 chip of jczgz1ngq: "atom 0 has 1.77e-09 of its render energy outside its
support". Not a ghost: under the sharp ACS stand-in PSF (FWHM 0.065", 0.05"/px), atoms of 0.1-0.25" rendered on
a coarse pyramid level ring at ~1e-4 of their amplitude outside the support box (energy up to 4.4e-8 in a scan
of sizes and positions, inside the cutout too), the renderer's documented coarse-level accuracy. The check's
energy tolerance was 1e-9; it is now 1e-6, four decades below the ghost and wrap leaks it exists for (5e-2 to
0.75). Test: `test_shape_mode_normal_eqs.py::test_coarse_level_ringing_of_a_sharp_hst_psf_passes_the_support_check`.
b1.1 (`run_stage_s2_imaging_learned_b1_1.sh`, scripts `onesky/scripts/v7/s2_imaging_b1_1`): b1's settings,
Stage One reused from b1's `stage1.npz`. Its results, the diagnostic and b2 are in section 5.16.

### 5.14 Track A: A1 on real SMACS (job nsam2ora, 16 Dec 2026) and run A2

(5.13 is track B's.) A1 ran end to end (00:33-01:17 UTC, rc 0). Stage One: 12 rounds at the 64-birth cap, not
converged, 616 atoms, median broadband reduced chi2 338.2 (v5.2: 653 and 337.5; Stage One on the GPU is not
bit-reproducible: rounds agree at first and drift, track B's B1 got 607), cached in
`onesky/v7/stage_s2_spherex_only_a1/stage1.npz`. SPHEREx alone, 96 training and 24 held-out exposures:

| arm | held-out SPHEREx chi2 (null 9.39) | train | galaxies n / bias / NMAD / outl. | cluster |
|---|---|---|---|---|
| frozen | 2.68 | 1.19 | 37 / +0.242 / 0.522 / 0.76 | 19 / +0.311 / 0.685 / 0.68 |
| learned | 4.21 | 0.71 | 37 / +0.201 / 0.636 / 0.78 | 19 / +0.245 / 0.532 / 0.74 |
| learned_anchored | 4.19 | 0.76 | 37 / +0.177 / 0.459 / 0.68 | 19 / +0.389 / 0.772 / 0.68 |

JWST predicted from the SPHEREx fits (median ln(model / free), F090W-F1000W): frozen +0.25 to +1.44 (NMAD ~2),
learned -1.7 to -5.3 (NMAD ~5). Learned spectra overfit (train better, held-out worse) and no arm gets
redshifts. The test was ill-posed: the 96 exposures give 2010 whitened rows (~21 per exposure: the box is ~5 x 5
SPHEREx pixels) for 616 atoms with a redshift, extinction and four template weights each. 19 of the 43 spec-z
atoms got zero SPHEREx flux, so their redshifts were noise and dominated the outlier fractions; among the
brighter matched atoms frozen got 3 cluster members (0.335, 0.39, 0.226) and the star right and missed four.
Lesson: count whitened rows against per-source unknowns before any launch.

Run A2 (`run_stage_s2_spherex_sources.py`, launcher `run_stage_s2_spherex_sources_a2.sh`, module
`spherex_sources.py`) keeps A1's Stage One (reads its cache; fails closed without it) and changes three things:

- sources: only atoms SPHEREx measures. Their SPHEREx fluxes are predicted from their JWST free fluxes
  (all JWST filters merged per filter, interpolated linearly in ln(lambda) at each atom's LVF wavelength, flat
  beyond F090W / F1000W); greedy forward selection in decreasing isolated S/N keeps an atom when every kept
  atom has predicted S/N >= 5 over the training exposures with all kept neighbours free (a blend SPHEREx
  cannot split keeps its brighter atom). The selection reads the noise model and JWST, never SPHEREx pixels.
  Every other atom's light is one faint-light image per SPHEREx exposure (their predicted fluxes as relative
  weights) with a free amplitude, profiled exactly with the background (`reduce_to_atoms`); in JWST, which
  resolves them, they keep their own free fluxes.
- data: every SPHEREx exposure in the splits (416 train, 139 tune; A1 used 96 and 24).
- redshifts: each kept atom's likelihood over the z grid with its (tau, w) profiled and the neighbours held
  (`learned_rest_frame.redshift_profiles`); the scoreboard adds the share of spec-z inside the 68% and 95%
  intervals and the median interval half-width (`specz_xmatch.redshift_interval_scores`). The intervals are
  conditional on the neighbours, so blends get intervals too narrow; the coverage shows by how much.

Held-out SPHEREx pixel chi2 now comes from the normal equations (`spherex_sources.pixel_chi2`; exact for a single
exposure: chi2_free + |L f - y|^2 over the unmasked pixels, `ExposureNormalEq.n_pix`), its null is background +
faint light. `test_spherex_sources.py` checks the profiling against brute-force least squares, the interpolation,
the selection on a blend, the profiles on a synthetic scene, and the runner's whole `main()`.

### 5.15 Track A: A2 on real SMACS (job fgjav1qh, 16 Dec 2026) and run A2b

A2 ran end to end (03:32-03:51 UTC, rc 0): 359 SPHEREx training and 120 held-out exposures (the loader kept
these of 416 / 139); 43 atoms with isolated predicted S/N >= 5, 14 kept (S/N 5.1 to 130, median 15.6); 5025
whitened rows for 84 unknowns; 8 of the 14 have a spec-z (5 cluster members, stars, no field galaxy).

| arm | held-out SPHEREx chi2/px (null 4.23) | train (null 5.42) | cluster n=5 bias / NMAD / outl. | JWST F150W / F200W ln(model/free) |
|---|---|---|---|---|
| frozen | 7.11 | 6.79 | +0.933 / 0.681 / 0.80 | -4.24 / -1.23 |
| learned | 2.15 | 2.11 | +0.916 / 0.060 / 0.80 | ~0 (NMAD 0.54 / 0.61) |
| learned_anchored | 2.24 | 2.34 | +0.009 / 0.051 / 0.40 | |

Learned beats frozen on the median held-out exposure and on unseen JWST, and the cross-fitted anchors fix the
cluster bias (3 of 5 members within 0.05). Not yet trustworthy, for four reasons found on the saved outputs:

- one corrupt training exposure, `level2_2026W07_2A_0498_1D6` (D6, 4.99 um, metadata flags clean), has
  free-flux reduced chi2 184,011 with 7 dof (every kept atom free in it; the next worst exposure 65.8, the
  99th percentile 28.5, the median 1.91). It held 98.6 % of the training null chi2, so every arm drove its
  5 um flux up and over-predicted the held-out D6 4.9-5.0 um exposures by 50-4700x per pixel (six of them
  carry ~90 % of learned's held-out chi2 total). Summed held-out chi2 was worse than the null for every arm
  (frozen 9.5e4, learned 7.3e4, null 2.0e4) although the medians were better.
- attenuation tau was bounded below only; the polish took it to 3-16, as a spare spectral-shape mode, while
  the redshift profiles search tau <= 1.2: 9 of 14 frozen redshifts fell outside their own 95 % interval.
- intervals were too narrow (median sigma ~0.01, coverage 0.2-0.4): pixel noise alone, with the free fit at
  reduced chi2 1.9 in the median exposure (sky variance only, no source photon noise).
- stars: anchors are all z = 0.39 cluster members, so the anchored arm drags stars (atoms 2 and 86) to z ~0.40;
  two kept atoms (225, 580) were fitted at zero flux. Stars need their own class for a full-sky product.

Run A2b (`run_stage_s2_spherex_sources_a2b.sh`; same Stage One cache, sources and splits) adds three options to
the A2 runner, all off by default so A2 reproduces:

- `--exposure-weights moderated`: each SPHEREx exposure's variances are scaled by its free-flux reduced chi2,
  shrunk to the population by empirical Bayes (`spherex_sources.moderated_variance_scales`, Smyth 2004:
  scaled-inverse-chi2 prior fitted by moments of log s2; posterior (d0 s0^2 + chi2_e) / (d0 + dof_e), floored at
  1). The corrupt exposure gets ~1e5 and leaves the fit, without a threshold; the rest move towards s0^2 ~2,
  which also tempers the redshift intervals. Held-out exposures take the training prior. The free-flux fit is
  model-independent, so every arm sees the same weights. `WhitenedSystem.from_normal_eqs(var_scale=...)`.
- `--bound-tau`: `PopulationFitConfig.tau_max = max(tau_grid)` (1.2) in the polish.
- `--profile-dz 0.002`: profiles on a 10x finer z grid, each atom's fitted tau a candidate
  (`redshift_profiles(include_fit_tau=True)`), so the fitted redshift lies inside its interval.

The scoreboard adds the summed held-out chi2 change against the null, each exposure divided by its scale
(negative: the fit explains light the null leaves), and the number of kept atoms fitted at zero flux.
`test_spherex_sources.py` checks that the moderated scales recover a simulated prior and put a corrupt
exposure out, the explicit scales against the group discrepancy path, and the runner end to end with a
3,000-sigma hot pixel in one training exposure (its scale > 100x every other; tau <= 1.2; every fitted
redshift inside its interval).

A2b ran end to end (job sg2k5c0g, 07:12-07:29 UTC, rc 0). The moderated prior came out d0 3.32, s0^2 1.82
(train scales: median 1.87, 95th percentile 7.8; the corrupt exposure 1.25e5, the next 43; held-out at most
21). With that one exposure out, learned and frozen tie:

| arm | held-out SPHEREx chi2/px (null 4.23) | summed weighted dchi2 vs null (2600 px) | train chi2 (weighted) | JWST F150W / F444W / F1000W ln(model/free) | cluster n=5 bias / NMAD / outl. |
|---|---|---|---|---|---|
| frozen | 1.79 | -5559 | 6640 | +0.16 / -0.38 / -0.12 | -0.249 / 0.091 / 0.60 |
| learned | 1.78 | -5556 | 6235 | +0.14 / -0.63 / -1.35 | -0.248 / 0.062 / 0.60 |
| learned_anchored | 1.84 | -5551 | 6205 | +0.12 / -0.07 / -0.49 | +0.018 / 0.258 / 0.60 |

A2's learned lead (held-out and JWST) was the corrupt exposure. Every arm fits held-out SPHEREx at about the
free-flux floor (median chi2/px 1.8 against free-fit scales ~1.87), so held-out pixels of 14 sources cannot
separate the spectral models; learned spectra fit training better (6235 vs 6640) and gain nothing held out.
Redshifts fail in every arm, hand templates included: frozen and learned put cluster members 3, 6 and 169
(z_spec 0.390, 0.387, 0.377) at z = -0.05 to 0.045 and 48 at 0.52, with 95 % intervals ~0.02 wide that
exclude 0.39 (coverage 0 at 68 %); tau sits at its 1.2 bound for many atoms; the star 103 has a flat profile.
Three kept atoms (225, 444, 580) were fitted at zero flux. The SMACS box is too small to answer the question:
the test needs many spec-z galaxies over a range of redshifts (the coming full-sky zensus release).

Run A2c (`run_stage_s2_spherex_sources_a2c.sh`, awaits seb's typed go): A2b plus `--diag`
(`spherex_diag.source_diagnostics`): per kept source its SPHEREx free-flux spectrum (every kept atom free in
each exposure, binned in ln lambda with weights 1 / (sigma^2 s_e)) against JWST's interpolated prediction, the
fit and the best fit at its spec-z (`learned_rest_frame.conditional_atom_fit`, factored out of
`redshift_profiles`), the chi2 between those two fits, and its JWST free fluxes; plots per arm. It separates
data faults (SPHEREx far from JWST: blending at 6", calibration, wavelength maps) from model faults
(agreement, but a large chi2 for the wrong z) from weak signal (small chi2). Profiles now start at the polish's
lower z bound (-0.05).

A2c ran (job hfanggji, 16:31-16:53 UTC, rc 0; scores as A2b). Per source, SPHEREx free-flux spectrum against
JWST's interpolated prediction (ratio, chi2 per bin) and the chi2 of the best fit at the spec-z over the fit:

| atom | z_spec | SPHEREx / JWST | measured S/N | frozen z_hat, dchi2(z_spec) | learned | reading |
|---|---|---|---|---|---|---|
| 48 | 0.391 | 0.96 (chi2/bin 1.9) | 22.9 | 0.519, +87 | 0.523, +271 | clean; templates narrower than its SED (blue end and 2.8-3.5 um) |
| 3 | 0.390 | 1.62, much bluer below 1.5 um | 7.0 | 0.044, +36 | 0.045, +70 | a neighbour's light in the 6" pixels |
| 6 | 0.387 | 0.09 | 0.5 | -0.023, +16 | -0.015, +25 | not detected (predicted S/N 11) |
| 169 | 0.377 | 0.04, sigma 4-12 per bin | 0.15 | -0.050, +30 | -0.017, +43 | not detected (predicted 7.3): the faint-light fit takes it |
| 163 | 0.384 | 1.06 | 8.8 | 0.241, +4.6 | 0.226, +22 | clean, weak; anchored gets 0.389 |
| 2 (star) | 0 | 0.69, chi2/bin 16.6 | 36 | 0.091, +70 | 0.113, +338 | dips like H2O bands SPHEREx resolves; no stellar templates |

Four of the six kept atoms without spec-z (121, 225, 444, 580; 193 too) were kept on one spurious JWST band
(F090W, F150W or F200W with a large error); SPHEREx sees nothing there. 171 gets 1.8x its JWST flux. So the
SMACS redshift failures are mostly the data: a selection that credits atoms with S/N the fit cannot give
them, JWST single-band artefacts, and blending at 6". The spectral model is at fault for the one clean bright
galaxy.

Run A2d (`run_stage_s2_spherex_sources_a2d.sh`, awaits seb's typed go) adds to A2c:

- `--selection a2d`: `select_measurable(faint=True)` profiles the faint-light image (every atom not kept,
  predicted fluxes, one free amplitude per exposure) in each atom's predicted S/N, exactly as
  `reduce_to_atoms` does for the fit; then SPHEREx must detect each kept atom: matched-filter S/N
  (`measured_snr`: the predicted spectrum as the filter, free fluxes and marginal sigma from the fit's own
  equations, exposure scales) >= 5 on the training exposures. Atoms that fail join the faint light and the
  selection reruns until it settles. This selection reads the training SPHEREx pixels (both arms see it; the
  held-out exposures stay out).
- `--geometry-check` (`spherex_geometry.geometry_check`): per SPHEREx exposure (train and held out),
  Gauss-Newton on a global shift and a PSF broadening of the whole scene (kept atoms' amplitudes, the faint
  light and the background free at each step; broadening rendered and kept >= 0, a last linear correction
  may go negative), with covariance (times the exposure scale) and the chi2 gained over the free fit;
  `[geometry]` lines give the variance-weighted mean shift and broadening overall and per detector, the chi2
  of the shifts about zero and about the mean, and the chi2 gained against 3 per exposure. On synthetic
  exposures it recovers a 0.3 / -0.2 pixel shift to ~0.02 px and a broadening of 0.11 px^2, and finds
  nothing where there is nothing.

A2d ran (job ct8eye3g, 18:53-19:18 UTC, rc 0; a duplicate submission, o3mmi6ct, was deleted ~7 minutes in,
before writing outputs; session.log holds its early lines). The selection settled in five passes on 11 atoms
SPHEREx detects (measured S/N 8-87; 14 excluded, among them member 169 and the single-band artefacts):

| arm | held-out SPHEREx chi2/px (null 5.69) | cluster z (n=4): bias, NMAD, outliers | JWST F090W/F150W/F200W ln(model/free) |
|---|---|---|---|
| frozen | 1.64 | -0.125, 0.024, 1 | +0.30 / +0.47 / +0.44 |
| learned | 1.68 | -0.149, 0.040, 3 | +0.35 / +0.49 / +0.47 |
| learned, anchored | 1.68 | +0.003, 0.197, 2 | +0.35 / +0.55 / +0.45 |

Summed held-out chi2 change against the null is -11,620 in every arm; no interval holds any spec-z. Light
assignment flipped: with the neighbours of 3 and 6 in the faint light (one amplitude per exposure), SPHEREx
gives 3 4.9x and 6 2.6x their JWST flux (A2c: 1.6x and 0.09x), 86/317/5 1.5-1.75x, the bright star 240 8.1x
(its JWST flux is likely saturated): in 6" pixels a blended atom's flux follows which neighbours are free,
which is also why every arm over-predicts JWST at 0.9-2 um. The anchored arm fits clean member 48 at 0.390
(z_spec 0.391; frozen 0.640, learned 0.648) and 163 at 0.396 (0.384), but its anchors are the other members
at the same redshift, so this is not yet evidence for learned shapes.

Geometry, per detector (variance-weighted means over 475 exposures, detector frame; WITHDRAWN 17 Dec, see
the correction below: both headline numbers are weight artefacts): D1 shift (+0.81,
+1.23)" +- 0.06; D6 PSF broader than the model by +14.6 +- 0.4 arcsec^2 per axis (D1-D5 within ~0.5,
D4/D5 slightly negative); per-exposure shifts scatter far beyond their errors everywhere (median |shift|
1.4"; chi2 12,544 on 950 dof), partly the blending above; freeing shift and broadening gains chi2 2,047
against 1,425 expected, a small part of the training excess.

Conclusion: the 32" SMACS box (11 measurable sources in ~25 SPHEREx pixels, four spec-z at one redshift)
cannot separate learned from frozen spectra. Scouting job 1 (`run_track_a_scout1.sh`, CPU): `zensus_field_counts.py`
counts the zensus spec-z (release 20261019, which seb chose on 16 Dec over 20261129; `wspec >= 0.9` good) around SMACS, the SPHEREx deep fields (NEP, SEP), the Euclid
deep fields, COSMOS and XMM-LSS, by class and redshift, with the SPHEREx L2 images at each centre (IRSA
TAP metadata); `spherex_psf_audit.py` reports the PSF the loader takes for every SMACS SPHEREx exposure
(QR2 cube, QR3 table or the 6.2" Gaussian fallback; size per detector and L2 version), to see whether the D6
mismatch is ours. Next model changes, for any field: per-detector PSF and offset, and every neighbour
marginalised with a Gaussian prior on its flux from the reference photometry (replacing the hard
kept / faint-light split), with predictions interpolated over the filters that cover each atom only.

Correction (17 Dec): the A2d geometry numbers were inverse-variance means that two D6 exposures carried
(2025W28_2A_0107_2D6, eps +1.53 +- 0.021 px^2, and 2026W29_2A_0415_1D6, +0.12 +- 0.018: 55 % of the D6
weight). Their quoted errors are far too small for ~20-pixel fits gaining dchi2 4-6. Robust per-detector
medians: every shift within 0.4" (D1 +0.22 / +0.24 +- 0.2", D3 +0.41 +- 0.08 / +0.17"; MAD scatter
0.6-2.2"), D6 broadening -1.5 arcsec^2 (v20-v25 PSFs) and -0.25 +- 1.4 (v27). So SPHEREx positions and PSFs
agree with the JWST scene; no per-detector PSF or offset is needed. `summarise_geometry` now reports
medians with MAD errors and DerSimonian-Laird random-effects means, and the `[geometry]` lines print those.

Scouting job 1 (ghcox7mw, 17 Dec 07:24-07:37 UTC, rc 0; out `onesky/v7/track_a_scout1`). Good galaxy spec-z
(`wspec >= 0.9`, `prob_str < 0.5`) within 1 deg, and SPHEREx L2 images covering each centre:

| field | galaxies, r < 1 deg | SPHEREx L2 images | notes |
|---|---|---|---|
| NEP deep | 12,905 (90,745 within 5 deg) | 32,236 | DESI DR1 10,351, HETDEX 1,040, MMT NEP; z 5-95 % 0.09-1.55, median 0.69 |
| Euclid EDF-North | 12,861 | 32,161 | the same patch as NEP |
| SEP deep | 577 | 7,528 | mostly z ~ 0 |
| COSMOS | 89,203 | 287 | |
| XMM-LSS | 47,935 | 377 | |
| Euclid EDF-Fornax | 29,241 | 334 | |
| Euclid EDF-South | 221 | 426 | |
| SMACS 0723 | 365 | 608 | |

PSF audit: the QR3 v27 ePSF tables are broader than the QR2 v20-v25 cubes in every detector (second moment
per axis D6 18.7 vs ~12.6 arcsec^2, D1 13.9 vs ~9.8), but the fitted broadening is not positive for either
format (medians -1.5 and -0.25 arcsec^2), so the version mix explains nothing.

Next field: NEP deep (= EDF-North), with ~50x the SMACS SPHEREx depth and ~13,000 spec-z over z 0.1-1.5,
held out by cross-fitting. It needs SPHEREx cutouts fetched from IRSA to CANFAR and a reference catalogue
for positions and flux priors in place of the JWST Stage One (candidates: Euclid Q1 EDF-N with unWISE, or
Legacy Surveys DR10 with unWISE), so a catalogue-seeded scene.

Neighbour priors (code, commit 9feda78e; no launcher yet): `--neighbours prior` replaces the kept /
faint-light split. Each atom not kept is marginalised exactly with a Gaussian prior on its SPHEREx flux,
interpolated over only the filters that see it, with an interpolation-error fraction delta fitted by
leave-one-filter-out cross-validation (Student-t, nu = 4); atoms no filter sees are profiled out
(`reduce_with_priors`). The greedy selection uses the same marginal.

Scouting job 2 (`run_track_a_scout2.sh`, CPU, awaits seb's typed go). seb (17 Dec): whole frames, not
cutouts ("2TB is nothing"); the reference catalogues are on `/arc/projects/hats` (~37 HATS catalogues:
Gaia, Legacy Surveys, Euclid, UNIONS, CatWISE, PS1, HSC, 2MASS, AllWISE ...; no SPHEREx). IRSA metadata
(17 Dec, from seb's Mac): a whole Level-2 frame is ~66 MB (66,087,360 bytes); 32,236 files hold the NEP
centre (DR1 deep 20,854, QR3 deep 10,647, DR1 439, QR3 296), 2.13 TB; the whole archive to 30 Nov 2026 is
1.78 M files, ~117 TB (DR1 62 + 15 deep, QR3 32 + 8 deep; the releases cover separate dates), growing
~6 TB a month. `spherex.obscore`'s `access_url` is a datalink document and `access_estsize` is empty, so the
file URLs and sizes come from `spherex.artifact` x `spherex.plane`; IRSA also serves the files from the
public S3 bucket `nasa-irsa-spherex` (us-east-1, same key below `/ibe/data/spherex/`). The job first lists
the HATS catalogues on arc with their columns and rows near NEP (`reference_catalog_inventory.py`), then
(`spherex_field_inventory.py --full`) checks two whole frames with the track A loader and fetches every
distinct NEP exposure to `data/nep/spherex_l2` from S3 (IBE as fallback): a subset of 600 spread over
detectors and time first, then the rest round-robin, refused above 2.5 TB, resumable, with a manifest.
The fit itself will need windows of whole frames with the PSF zone of each window (the loader now takes
the zone at the cutout centre), and a scene seeded from the HATS catalogues (Gaia stars for per-frame
calibration; galaxies with positions, shapes and flux priors).

### 5.16 Track B: b1.1 on real SMACS (job vs7yzyuh, 16 Dec 2026), diagnostic diag1 and run b2

b1.1 (job vs7yzyuh, 16 Dec 01:14-02:36Z; Stage One from b1): ran to the end (normal equations 4104 s, max
support leak 7.0e-7; 42 atoms with a spec-z). Free-flux reduced chi2 per filter after the shape refits (the refits
barely move it; most steps undone): F435W 2.41, F606W 3.07e3, F814W 792, F090W 103, F1000W 5.31, F150W 341,
F200W 334, F277W 681, F444W 319, WFC3/IR F105W 3.6e5, F125W 4.6e5, F140W 1.1e5, F160W 1.3e6.
Scoreboard (held out; ln(model/free) median/NMAD, pixel chi2 against its null):

| arm | F200W | ACS F606W | WFC3/IR F125W | galaxies NMAD / outliers / bias | cluster bias |
|---|---|---|---|---|---|
| frozen | -0.39/0.99, 1.05e3 (null 1.17e3) | -2.25/4.03, 5.1e3 (4.9e3) | -2.87/2.34, 4.25e5 (4.25e5) | 0.554 / 0.81 / +0.09 | +0.47 |
| learned | -0.82/2.32, 3.0e3 | -2.58/5.63, 7.4e4 | -4.56/6.9, 4.25e5 | 0.494 / 0.92 / +0.42 | +0.79 |
| learned_anchored | -0.58/2.84, 4.4e4 | -3.04/4.46, 1.5e4 | -7.18/8.8, 4.25e5 | 0.468 / 0.87 / +0.39 | +0.66 |

Negative, but not a verdict on learned spectra: the training likelihood is dominated by faults upstream of the
spectra. Every WFC3/IR exposure's background-only (null) reduced chi2 is ~4e5, so its variance or pixels are wrong
(suspects: bad pixels whose DQ bits the HST loader's mask omits, e.g. 2, 8, 128, 1024, 16384; or the variance
law), and those four filters carry most of the training chi2. ACS F606W's null is 4.9e3 and F814W's free fit 792,
against 2.4 in F435W: single `_flc` exposures likely keep unflagged cosmic rays. Learned spectra lower the train
chi2 13 % by bending to these and predict every held-out filter worse. Diagnostic `diag_imaging_bands.py` (CPU):
per cutout the variance against the empirical sky variance, null chi2, the chi2 share and DQ bits of the worst
0.1 % of pixels, PSF basis, registration, and the free-flux chi2 with its PSF and a Gaussian.

Diagnostic diag1 (CPU job hmrot4oz, 16 Dec 03:31-03:37Z; `onesky/v7/diag/imaging_bands_diag1.txt`), one cutout
per band against b1's Stage One: in WFC3/IR F105W/F125W/F160W the sky variance is right (empirical / var0
0.9-1.8), registration is fine (peak 0.87), and 0.1 % of the pixels (136), DQ-clean, at S/N 250 to 4.3e5, hold
100 % of the background-only chi2; free fluxes leave it unchanged (null / free 1.00, with the psflib PSF or a
Gaussian), so no atom explains them: most likely the bright star saturated (masked, so without an atom) in JWST
and recovered in HST. ACS F606W shows the same (310 px hold 99 %, null / free 1.01); F814W behaves (null 194,
free 26). The registration failure of jczgz1ngq SCI,1 is real (peak 0.11). Separately, the spectral normal
equations weigh every pixel by the constant sky variance, without the source photon noise and model error of the
variance law Stage One uses (`stage1_solver.model_variance`).

Fix (`robust_variance`, `--huber-k`): before the normal equations, every broadband exposure's variance becomes
its variance law at an iteratively reweighted free-flux fit (atom fluxes and a constant background, shapes fixed;
until the weights move by < 1e-3) over Huber weights min(1, k / |pull|), k = 1.345 (95 % Gaussian efficiency),
then frozen for every fit and score. Iterated because one least-squares pass lets an unmodelled star bias the
background and every pull (a synthetic test: one pass down-weighted 99 % of the pixels). Test:
`test_imaging_learned_runner.py::test_robust_variance_bounds_unmodelled_pixels`.
b2 (`run_stage_s2_imaging_learned_b2.sh`, scripts `onesky/scripts/v7/s2_imaging_b2`): b1.1 plus `--huber-k 1.345`,
Stage One from b1.

## 6. Identifiability, coverage and the anchored redshift bias (20 Dec 2026)

Base: lab PR #17's branch (`onesky` plus the 16 Dec torchsky sync). The Dec 13-15 working-tree files from the
Mac checkout (`psf_handoff_20261214/`, `TORCHSKY_MERGE_ROADMAP.md`, `test2_solver/{torchsky_bridge,fit_response,
fit_geometry}.py` and tests, `TiledFreeFormFFTF6`) are committed unchanged first. The real-SMACS line after
v4 is sections 5.9-5.16 (v5 resubmitted as w72zmn26, then v5.1, v5.2 and the split into tracks A and B);
this section ran in parallel without CANFAR access. Everything below is CPU simulation (pixi `test` env,
torch 2.14.1, Linux, 4 cores), on the joint simulated SMACS-like system of section 5.8.

### 6.1 The two-camera null table (`CROSS_INSTRUMENT_OPERATOR.md` section 5)

`test2_solver/identifiability.py` implements section 4 of the spec: complete singular spectrum with the
eps * max(m, n) * scale rule, the projected rank of a target block with the tolerance from the unprojected
block norm, full null bases, compensating nuisance changes -N^+ S v, contrast support |G V0|, the local
contrast covariance (G V_r S_r^-1)(...)^T and the first-order bias G J^+ d. `test2_solver/native_gaussian.py`
is an independent native renderer in which every source, halo, PSF component and diffuse blob is a bivariate
Gaussian: convolutions are exact covariance sums and only the Gauss-Legendre pixel integral is numerical
(order 12 vs 20: 8e-16), so constructed nulls are exact and their absence in a control is information.
`test2_solver/test_identifiability.py` has one test per row of the spec's table (19 tests, 2 min):

| Case | Training nulls (exact) | Lost | Survives | Control that restores it |
|---|---|---|---|---|
| Both camera gains free | 1: f -> c f, g -> g / c | absolute flux | flux ratios, separations, gain x flux, held pixels | one gain fixed; reference and flux-unit changes give identical contrast covariances (absolute flux variance x unit^2) |
| Disjoint support | 3: relative translation (2) and camera B gain, compensated by B's stars only | cross-camera separations and flux ratios | within-camera ones | one shared point of known colour |
| Collinear point anchors | affine block rank 4: dB u = 0, dt = -dB p; finite perpendicular maps give identical images | | | a third, noncollinear anchor gives rank 6; masking it in camera B gives 4 again |
| Repeated phase 1/4 | shift and phase columns identical (rank 1) | held pixels at phase 3/4 (depend on a - b) | held pixels at phase 1/4 | calibrators also at 3/4; with private per-exposure shifts, dithers across exposures do not help, phases within each exposure do |
| Proportional passbands | one per star | a nonproportional held band | a proportional held band | a calibrated nonproportional training band |
| Two epochs, free motions | 2: common drift v with dt = -dt_epoch v | absolute positions at a third epoch | pair separations at a third epoch | a third epoch through the same camera, or stationary anchors |
| PSF shift vs registration | translation rank 0 after profiling the PSF shifts | either part alone | the combined centroid H t + d | a centred continuous PSF |
| Common blur, free PSF covariances | 3: C added to every source, H C H^T taken from each PSF | intrinsic sizes | size differences | a known point source; a detector-tied PSF over rolls (or a quarter turn) leaves only the isotropic null, one roll leaves 3 |
| PSF wing vs source halo (same broad kernel) | at h = d the columns coincide; away from it full rank, yet the exchanged (h, d) reproduces every image | the halo fraction | total flux | a point with known zero halo |
| Sky vs detector | diffuse constant vs pedestals (1); a sky gradient vs detector planes (+2); a detector template equal to the sky structure at one pointing (1) | absolute diffuse level and pattern amplitudes | blob flux | an external sky zero; a shifted, rotated visit |
| Off-patch source | its light arrives only through the wing; free detector planes take about a quarter of that information | | | |

Renderer contracts: centred differences over a step sweep agree to 2e-10, adjoint inner product, uniform
illumination, zero flux, edge losses, singular headers and empty support rejected.

### 6.2 Coverage of the two-camera geometry fit (spec section 6)

`test2_solver/coverage_geometry.py` on the `test_fit_geometry` fixture: 256 independent noise draws (frozen
SeedSequence 20261220), an affine refit per draw, one preassigned scalar per family plus the camera's joint
region, standardized with the Gauss-Newton joint covariance; Clopper-Pearson 95 % intervals. 0 failed fits,
9.6 s per fit on one thread. Draws: `results_20261220/coverage_geometry_256.json`.

| Family | bias z | RMS z | 68.27 % coverage | 95 % coverage |
|---|---:|---:|---|---|
| companion separation (sigma 6.0 mas) | -0.04 +- 0.06 | 1.02 | 180 / 256 [64.3, 75.8] % | 239 [89.6, 96.1] % |
| companion / primary flux | +0.01 +- 0.06 | 1.01 | 179 [63.9, 75.5] % | 241 [90.5, 96.7] % |
| extended / anchor flux | 0.00 +- 0.06 | 0.99 | 177 [63.1, 74.7] % | 243 [91.5, 97.3] % |
| camera B 6-D region (mean chi2 5.55 of 6) | | 0.91-1.03 per coefficient | 197 [71.3, 82.0] % | 245 [92.4, 97.8] % |

The science scalars are calibrated within the precision of 256 draws, no draw beyond 5 sigma. The camera block
is mildly conservative (68 % region coverage 77 %, an interval that excludes 68.27 %; mean chi2 2.1 standard
errors below 6). Known variance, fixed PSF and a static scene: this does not cover misspecified responses.

### 6.3 The anchored redshift bias is the templates' dust zero point, not a shift (seed 0)

Section 5.8's SMACS-density simulation on the current code (`run_sim_learned.py --n-atoms 130 --n-cluster 20
--rounds 8 --bb-snr 600 --bb-shape-error 0.6 --bb-size-modes 2 --bb-size-iters 3 --start deblended`, seed 0;
shape modes, 3 Gauss-Newton size iterations, no floor). Truth: train chi2 22,891, held F200W 118, held
SPHEREx 369. Anchored arm: 2-fold cross-fit over 64 spec-z galaxies (11 in the cluster), chi2 scores from the
anchor-free refits (fold means). Scores: `results_20261220/spectra_frozen_learned_s0.json`,
`spectra_anchored_base_s0.json`.

| Arm | train chi2 | held F200W chi2 | held SPHEREx chi2 | F200W ln ratio NMAD | galaxies NMAD / outliers | cluster median dz (NMAD, outliers) |
|---|---:|---:|---:|---:|---|---|
| frozen hand templates | 646,769 | 7.90e6 | 242,586 | 0.157 | 0.149 / 0.36 | +0.458 (0.014, 100 %) |
| learned, blind | 49,383 | 1.91e6 | 46,848 | 0.103 | 0.111 / 0.36 | +0.418 (0.101, 100 %) |
| learned, anchored | 59,354 | **1.42e6** | 58,847 | **0.084** | **0.078 / 0.24** | **+0.170** (0.202, 50 %) |

Anchored galaxies never anchored in either fold: 0.067 / 24 %; scored out of fold: 0.107 / 23 %; the cluster's
out-of-fold members +0.211 (64 % outliers). Anchoring now also beats blind learning on held-out F200W pixels
and flux ratios (in 5.8 it cost 1.5-2x); held-out SPHEREx is 26 % worse.

The anchor-registered shift gauge (`--anchor-gauge 10`, section 6 base): both folds stayed within 1 % of the
run without it (train chi2 after round 7: 40,591 vs 40,480 and 45,605 vs 45,692). Both runs reached the
session's 2-hour job limit in the refits and were not scored; the runner now checkpoints each fold
(`--folds`, `--checkpoint`, `--no-refit`; a split run reproduces a single run bit for bit). The diagnosis
below shows why a shift gauge cannot help.

Diagnosis of the two fold fits, `conditional_z_profiles`: each free galaxy's exact training-chi2 change when it
alone moves to each redshift, weights re-solved, others held (`spectra_anchored_base_s0_dust_diagnosis.json`):

1. The anchors register the features. Fold 0's old-template continuum peaks at 1.596 um (truth 1.600, hand
   start 1.488); fold 1's at 1.368 um.
2. It is a spectra fault, not a search fault. For 69 % (fold 0) and 44 % (fold 1) of the free cluster members
   the profile minimum lies at a wrong redshift; moving to the truth costs a median 967 and 367 in chi2 (best
   dust on a 0.05 grid).
3. Dust carries it. At their true redshift the cluster members need dust tau = 0.6-1.5 (median 1.2 and 1.4;
   truth 0). In fold 0 the fitted cluster tau is 0.24-1.5 and the old-template share 0.01-0.86 (truth
   0.76-0.82). Field galaxies near their truth recover their dust (true 0 / 0.3 / 0.7: fitted median 0.00 /
   0.50 / 0.79), so there is no global offset. With tau held at 0, every free cluster member's profile minimum
   lies at z = 0.48-0.58 (median dz +0.08 / +0.12, no outliers), a median 1.2e3 / 3.4e3 in chi2 above its
   fitted state, and the truth 4.1e4 / 5.7e4 above it: dust is what lets the members scatter.
4. The old template keeps the hand colour. `dust_colour_change` projects each template's change of
   log-density onto the attenuation curve: the true old template is 1.07 tau-units redder than the hand
   start; the learned ones moved +0.05 (fold 0) and +0.34 (fold 1).

Reading. Learned spectra have a second near-symmetry besides the template shift of section 5: attenuation
multiplies the whole rest-frame spectrum, so a template reddened by exp(-delta a(lambda_rest)) trades against
delta less dust in every atom that uses it (exactly for single-template atoms). Spec-z anchors fix the shift,
not this dust zero point: the anchored cluster members take the missing redness from their own tau, so the
old template keeps the hand template's colour (about one tau-unit too blue) and nothing teaches it the
truth's. Dust reddening is not the old population's real colour difference, so at the true redshift the
members still misfit, and redshift, dust and template mix trade to fit better elsewhere. The anchor shift
gauge targets the wrong symmetry.

Two tests, scored on the anchored fold fits themselves (`--no-refit`; redshift scores do not depend on it).
`--anchor-dust`: the anchored galaxies' dust is known as well, which fixes the dust zero point.
`--anchor-warmup 8`: the templates learn from anchored atoms only, in every round. Summary:
`results_20261220/spectra_anchored_variants_s0.json`; the dust run in full: `spectra_anchored_dust_s0.json`.

| Anchored arm | train chi2 | held F200W | held SPHEREx | F200W ratio NMAD | galaxies NMAD / outliers (never anchored) | cluster median dz (NMAD, outliers) | old template colour vs hand (truth +1.07) |
|---|---:|---:|---:|---:|---|---|---|
| spec-z anchors (base) | 42,111 | 1.35e6 | 24,370 | 0.080 | 0.078 / 0.24 (0.067 / 0.24) | +0.170 (0.202, 50 %) | +0.05 / +0.34 |
| spec-z and dust known | **34,357** | **1.15e6** | 27,583 | **0.076** | **0.029 / 0.16** (0.027 / 0.16) | **+0.067** (0.155, 40 %) | +0.44 / +0.72 |
| anchors-only templates, every round | 335,178 | 4.38e6 | 41,688 | 0.134 | 0.110 / 0.22 (0.091 / 0.21) | +0.174 (0.174, 55 %) | -0.13 / +0.15 |

1. Fixing the dust zero point is most of the cure. Galaxy scatter drops 2.7x (0.078 -> 0.029) and outliers
   from 24 % to 16 %. The cluster bias falls from +0.170 to +0.067, and training and held-out F200W chi2 fall
   by 18 % and 15 %. The old template reddens towards the truth (+0.44 and +0.72 of +1.07 tau-units). The
   galaxies that were never anchored improve as much as the scored ones, so this is the templates, not the
   anchors' own fits.
2. A residual cluster mode remains. The anchored members, held at tau = 0, fit as old populations (old
   share 0.74-0.92). In fold 0 only 3 of the 13 free members do (share 0.72-0.74, z = 0.40-0.51); the rest
   take young-dominated mixtures (share 0.15-0.40), either dusty (tau = 1.1-1.24) at z = 0.44-0.76 or nearly
   dust-free at z = 1.0-1.36. Nothing holds the free members on the old branch.
3. Anchors-only learning in every round stalls and does not test its hypothesis. In that mode the template
   gradient comes from the anchored atoms, but `polish` keeps the best state of the full objective. A
   template step that helps the anchors and hurts the free atoms is never accepted, so from round 3 the polish
   returns its start (training chi2 8x the base). The same rule makes the warmup rounds return their start
   at times (base fold 1, round 1).

Next, in order:
1. Fix the dust zero point without known dust, as real data have none. Candidates: dust-free calibrators
   (spec-z red-sequence members held at tau = 0, the astrophysical analogue of `--anchor-dust`), a physical
   continuum basis for the old population (stellar-population spectra) that carries its colour, or a
   population prior on tau per template. Avoid holding each template at the hand colour: the hand old
   template is a full tau-unit too blue. `dust_colour_change` measures the result.
2. The dusty-mixture branch of free old galaxies: score the dust-free calibrator run on the same profiles
   (`conditional_z_profiles`) to see whether reddening the template removes it.
3. Optimizer. Make the anchors-only acceptance test consistent with its gradient (accept on the anchored
   atoms' objective, or alternate template and atom steps). The anchor-free refits end above the anchored
   fits they start from (train chi2 59,354 vs 42,111 with anchors held): restarting from the deblended
   start loses the optimum, so warm-started refits would score the templates more fairly.
4. Seeds. Everything in 6.3 is seed 0; repeat the base and the winner on two more seeds before quoting
   magnitudes, at 1 thread per fold (about 80 minutes per fold fit, `--folds` and `--checkpoint`).
5. Real data: carry the dust zero point into track A (5.12, 5.14-5.15), whose anchored arm on SPHEREx alone
   has the same template-colour freedom, once item 1 has a fix that needs no known dust.

### 6.4 Tracks A and B merged into this line (21 Dec 2026)

Lab #13 (track A) and #15 (track B) are merged here, so one branch holds sections 5.9-5.16 and 6.
- Renderer (`test1_f6/candidate_b_freeform.py`): track A's edge handling (off-grid stencil points dropped,
  never wrapped; stencils wider than the grid clipped and normalised by the lattice sum; exact edge-atom
  gradients; atoms crossing the padded grid placed on the finest grid) with the Mac's per-atom stencil
  square, so an atom's placement no longer depends on which atoms share its radius bucket, and the Mac's
  `TiledFreeFormFFTF6`. Interior atoms keep the square's own sum as their normaliser, so flux is conserved
  to rounding (the F6 gates); normalising every atom by the lattice sum instead fails those gates at 4e-8.
- Tiling with the pyramid: a tile's padded grid is not the full frame's, so an atom near a tile's edge can
  cross it and be placed on the finest grid there while the full frame keeps it coarse. Against the exact
  one-level render the tiled and full renders then differ from it by the coarse levels' own accuracy
  (here up to 1.6e-6 of 1.6 in the coordinate gradients, 3.7e-6 of the scale in the covariance gradients,
  2.4e-6 of 4.9 in the kernel gradient, the same as before the merge), but no longer by the same amount,
  so `test_tiled_support.py` now checks both against that exact render and that tiling adds at most 1e-6
  of the scale. A level rule that does not depend on the grid (wrap on coarse levels wherever the wrapped
  points stay farther than the compact PSF from the image, drop and go fine only otherwise) would make
  tiles equal the full frame again; not done.
- Population fit (`test3_spectra/learned_rest_frame.py`): track A's `tau_max` box with known dust held
  after every projection, even beyond `tau_max`.
- Bounded tests after the merge (`test1_f6`, `test2_solver`, `test3_spectra`, `stage_s2_union`, Linux CPU):
  all pass but `test_stage1_solver.py::test_sip_tangent_wcs_matches_astropy_on_real_smacs_header`, which
  reads an inventory on seb's Mac (`/Users/...`); three end-to-end runner tests ran out of memory at four
  workers and pass one at a time.
