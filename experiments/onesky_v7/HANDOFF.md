# One Sky: Handoff, 31 December 2026

Where every track stands, what was learned, and what comes next. It is written to be read cold. The model is in
[`onesky.md`](onesky.md). Runs up to 21 December are in [`ROADMAP_AND_HANDOFF.md`](ROADMAP_AND_HANDOFF.md) ("roadmap" below).
Results are preliminary and unpublished.

**The goal.** One rest-frame model of the whole sky from SPHEREx, which would give redshifts everywhere. The test on the way
there is always the same: do spectra learned from the data beat fixed template spectra on held-out light and on spectroscopic
redshifts?

| Track | State | Next step |
|---|---|---|
| [A: SPHEREx alone](#track-a-spherex-alone) | Four runs at the north ecliptic pole. Learned spectra win on held-out light by 3%, not on redshifts | Run 5 is written and tested, and waits for the maintainer's word |
| [B: JWST and HST imaging](#track-b-jwst-and-hst-imaging) | Run b2 done. Learned spectra with anchors win on redshifts, not on held-out pixels | Repeat b2 from published starting spectra |
| [Self-supervised](#self-supervised-track) | Code is here and tested. No run since 16 December | Read the last outputs before a new run |
| [Residual scan](#residual-scan) | In the `uspm` repository | See that repository |

## Rules

- All development is in this repository. The private lab is archived.
- A CANFAR job starts only on the maintainer's explicit word, once per word. After a submission without an answer, look at the
  session list for 15 minutes before you try again.
- Run products go below `/arc/projects/astroai/torchsky/`. Never write to `/arc/projects/ots/` or `/arc/projects/hats/`.
- Leave alone every session that is not named `os3-*` or `torchsky-*`. Some `torchsky-*` sessions belong to other work too.
- Survey data stays on CANFAR.
- Never write into the scripts folder of a running job.
- Use [`xmatcher`](https://pypi.org/project/xmatcher/) for crossmatches, `torchfits` for FITS and `zensus` for spectroscopic redshifts
  (release 20261019).
- Read [`docs/models/sky-instrument-noise.md`](../../docs/models/sky-instrument-noise.md) before you add or change a model of the
  sky, the instrument or the noise.

## Track A: SPHEREx Alone

**Field.** North ecliptic pole, 0.25° around (270.0, 66.5607). 6,000 whole SPHEREx frames, 569 of them held out. Positions,
shapes and flux priors come from Euclid DR1 deep, Gaia and CatWISE. The light of each source in each frame is one *cell*.

**Code.** [`stage_s2_union/track_a_nep.py`](stage_s2_union/track_a_nep.py) with the stages `select`, `units`, `fit` and
`calibrate`. The fit is in `spectral_fit.py`, the starting spectra are in `test3_spectra/published_templates.py`.

### Run 4 (29 December)

338 galaxies have a spectroscopic redshift above 0.05 and SPHEREx light. A redshift has *failed* when
|Δz| / (1 + z) > 0.15. χ² is per held-out row, with the repeat weights described below; no light at all gives 41.5.

| Spectra | Held-out χ² | Scatter | Failed, all | Failed, AB < 19 (187) | Failed, AB 19 to 20 (91) |
|---|---:|---:|---:|---:|---:|
| Frozen, hand-typed | 1.578 | 0.061 | 55.9% | 54.5% | 56.0% |
| **Frozen, published** (`frozen+pub`) | 0.849 | **0.0103** | **12.4%** | **3.7%** | 13.2% |
| Learned from published (`learned+pub`) | 0.825 | 0.0138 | 13.0% | 4.3% | 13.2% |
| Same, two other starts (`@1`, `@2`) | 0.824 | 0.016, 0.017 | 17.8%, 17.2% | 5.9%, 4.3% | 25.3%, 24.2% |
| Learned with redshift anchors | 0.825 | 0.0158 | 16.9% | 3.7% | 22.0% |

- **The arm to beat is `frozen+pub`.** Good starting spectra gave nearly all of the gain: four shapes learned from 129 published
  galaxies (Brown et al. 2014) and from star models (Castelli and Kurucz 2004). The lead of the learned spectra in runs 2 and 3
  came mostly from the poor hand-typed start.
- Learning lowers the held-out χ² by 3%. Stars give 76 to 80% of that. Galaxies gain 1%.
- Learning does not improve redshifts. `learned+pub` ties with `frozen+pub` (sign test, p = 0.87). The three other learned
  arms are worse (p = 0.01 to 0.04).

### What Else Was Settled

- **A few bad pixels held most of the χ².** Of 3.02 million held-out cells, 1 held 51% and 100 held 87%. They were
  persistence pixels, whose flag bits the loader did not find in the newer files, and dead pixels without a flag. The loader masks
  both since commit `8f0064e`, at a cost of 0.5% of the pixels. This acts only when cells are made again. Run 4 used the cells
  of run 3 and gave each cell a weight by its agreement with the other frames (`--repeat-weights`).
- **The flux scale is right from 2.4 to 5 µm**, within a few percent of CatWISE for stars. Below 1.8 µm SPHEREx reads 10 to 50%
  above Euclid and HSC. The reason is not known. Saturated stars in the catalogues are a guess, and 2MASS would test it.
- **A blind fit takes its zero point of redshift from the spectra it starts from.** Report redshifts with one common offset
  removed beside the raw ones.
- **Weigh exposures by their own free-flux fit.** Some exposures are corrupt with clean headers.

### What Run 5 Tests

In run 4 stars and galaxies share four spectra, and the stars hold most of the signal. Two changes were tried on simulated fields
with the brightnesses and redshifts of run 4, made from published galaxies that the starting spectra had never seen.
Failed redshifts:

| Simulated fields | Frozen | Learned |
|---|---:|---:|
| 6 fields, shared spectra (as run 4) | 10.3% | 12.8% |
| 6 fields, separate spectra for stars and galaxies (`+split`) | 7.6% | 9.1% |
| 4 other fields, separate spectra | 6.4% | 7.5% |
| Same 4 fields, with a prior learned from the field (`--field-prior`) | 4.4% | 4.3% |

- `+split` holds galaxies to four shapes and stars to three. Point sources that Gaia does not list count as stars when the
  star shapes at z = 0 fit them better than the galaxy shapes at any redshift (`unlisted_stars`).
- `--field-prior` learns which redshifts, dust and mixes are common at each magnitude, from the likelihoods of all galaxies in the
  field ([`population_prior.py`](stage_s2_union/population_prior.py)). It never sees a spectroscopic redshift, and it is applied
  after the fit. Inside the learning loop it is no better (4.6%).
- The stated certainty is too high: in one field, sources called more than 90% sure failed 4.6% of the time, against 1.8% stated.
- Even in simulation, learning fits bright sources twice as well and does not lower the number of failed redshifts.

### How to Launch Run 5

[`stage_s2_union/run_track_a_nep_v5.sh`](stage_s2_union/run_track_a_nep_v5.sh), one GPU slice of 40 GB, 16 cores, 64 GB, about 4 hours.

1. Get the maintainer's word.
2. `bash stage_s2_union/stage_s2_learned_scripts.sh DEST` copies all scripts into one folder.
3. Upload it to `onesky/scripts/v7/track_a_nep_v5` below the root, and check the checksums in `scripts.sha256`.
4. Submit once. The output goes to `onesky/v7/track_a_nep_v5`. The same launcher resumes a job that has stopped.

Part A fits the cells of run 3, so it compares directly with run 4. Part B makes the same cells again with the repaired loader, and fits
those. The lines `[scoreboard]` at the end of `session.log` have the results.

What to look for:

1. Does `frozen+split` fail less often than `frozen+pub`? The simulations say a quarter less.
2. Does the field prior take off another third, and are its sure redshifts right?
3. Are the bad cells gone? The lines `repeat weights` in the log give the share of cells beyond 30 times the error of the other frames.
   It was 0.0037% of the held-out cells in run 4.
4. Does `learned+split` beat `frozen+split` on redshifts? The simulations say no.

### After Run 5

- **More area.** 338 galaxies cannot show a difference of 2%. The equations of 0.25° already fill 16 GB, so go by tiles. A second
  tile fitted with the spectra learned on the first is also the cleanest held-out test.
- **Cooler stars.** The star shapes start at 3,500 K, so late M stars and brown dwarfs outside Gaia are not covered.
- **The excess below 1.8 µm**, with 2MASS.

## Track B: JWST and HST Imaging

**Field.** The cluster SMACS 0723, 607 sources, 28 training exposures from HST F435W to JWST F1000W. The filters F200W, F606W and
F125W are held out as a whole. 37 galaxies have a spectroscopic redshift, 18 of them in the cluster.

**Code.** `stage_s2_union/run_stage_s2_imaging_learned.py`, launcher `run_stage_s2_imaging_learned_b2.sh`, output
`onesky/v7/stage_s2_imaging_b2`.

**Run b2 (16 December).** Run b1.1 (roadmap 5.16) was spoiled by a few very bright pixels that no source explains. b2 limits
their weight (`--huber-k 1.345`), and the χ² scale is now sound: 1.3 to 2.9 for JWST and ACS, 5 to 15 for WFC3/IR.

| | Frozen | Learned | Learned with anchors | No sources |
|---|---:|---:|---:|---:|
| F200W, held-out χ² (46 sources) | **3.82** | 8.31 | 5.06 | 4.19 |
| F125W (11) | **8.68** | 9.80 | 9.01 | 11.37 |
| F606W (8) | 4.76 | 5.09 | 4.93 | **4.00** |
| Redshift scatter, 37 galaxies | 0.407 | 0.516 | **0.245** | |
| Failed redshifts | 65% | 78% | **51%** | |
| Redshift scatter, 18 in the cluster | 0.547 | 0.634 | **0.201** | |

- Learned spectra with redshift anchors are the first here to beat the frozen ones on redshifts. Each redshift is scored by a fit that did
  not see it. The cluster members share one redshift, so anchors on some help the others.
- Frozen spectra still predict held-out pixels better. In F606W every arm is worse than no sources at all.
- **"Frozen" here still means the hand-typed spectra.** On track A those were the problem, so this comparison may change with the
  published ones.

**Next steps**

1. Repeat b2 from the published spectra (`published_templates.py`). The runner does not have that option yet.
2. The WFC3/IR misfit comes from particular visits (`iczgz4k*`, `iczgz2n*`), which hold one bright source without a model. Model it or leave
   those cutouts out. For F606W, look at the ACS chips `jc391gegq` SCI,2 and `jbkz89es`, `jbkz89et` SCI,1.
3. Learned spectra can trade colour against dust (roadmap 6.3). Fixing that zero point in simulation took failed redshifts from 24% to
   16%, but it used known dust. Real data need another way: red cluster members held free of dust, or star-population spectra.
4. Half of the redshifts here are one cluster at z = 0.39. A field with many redshifts, such as COSMOS, is a better test than more work
   on this one.

## Self-Supervised Track

Code, tests and usage: [`ssl_track/`](ssl_track/) and its [README](ssl_track/README.md). All of it is on `main`. The crossmatch
options in `ssl_specz.py` follow xmatcher 0.8 since late December.

The last jobs ended on 16 December and some of their outputs have not been read yet. The results and the current plan of this track are kept
outside this repository until the maintainer decides to publish them. Ask for that note before you start work here.

## Residual Scan

The scan for structure that a model leaves in its residuals is in the `uspm` repository, with its own notes. Nothing of it is in this
repository.

## Which torchsky a Job Uses

- CANFAR jobs install `torchsky` from PyPI, which is 0.7.0 of 24 December. What `docs/project/changelog.md` lists under
  *Unreleased* is on `main` only, so a job cannot use it before a release.
- Run 5 needs `torchsky.wcs`, `torchsky.filter_profiles` and `torchsky.sphere.healpix`. Of these only `wcs`
  changed between 0.7.0 and `main` of 30 December, for TPV headers and for images with more than two axes. SPHEREx frames
  are `TAN-SIP` with two axes, so 0.7.0 is right for run 5.
- The scripts of these experiments are staged from a checkout and not installed. Record the commit that the staging script prints.
- `exposure_fit` and `scene_fit` left the package after 0.7.0. The code here does not import them.

## Tests

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 pixi run -e test -- pytest -n 2 -q experiments/onesky_v7
```

`test_spherex_sources.py`, `test_spherex_learned_runner.py` and `test_imaging_learned_runner.py` in `stage_s2_union` need about 7 GB per
test. Run those one at a time. `test_sip_tangent_wcs_matches_astropy_on_real_smacs_header` fails on any machine without a file of the
maintainer's. On 31 December, after the merge of `main`, it was the only failure.

## Open Decisions

- Launch run 5.
- Whether the plan and the results of the self-supervised track may be public.
