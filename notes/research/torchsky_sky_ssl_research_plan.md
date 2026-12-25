# TorchSky Sky-SSL: native-pixel foundation representations across astronomical surveys

**Research and engineering plan — 11 October 2026**\
**Development base:** [`sfabbro/torchsky`](https://github.com/sfabbro/torchsky)\
**Infrastructure:** CANFAR for data-adjacent development/evaluation; DRAC Fir for scheduled multi-GPU training, contingent on actual allocation\
**Status:** concrete proposal, not an implementation claim

## Executive decision

Build a **catalogue-independent, depth-aware, measurement-conditioned representation of the observed sky**, trained on random locations in official survey stacks without reprojecting or PSF-homogenizing the input pixels. Train **no more than five competing SSL recipes** on an initially common backbone and input representation. Evaluate early using **two genuinely testable benchmarks**, then pursue **three science outputs**:

1. **The low-surface-brightness (LSB) universe:** completeness-corrected abundances and properties of diffuse dwarfs, tidal debris and satellites, linked to halo assembly and the small-scale dark-matter/galaxy-formation problem.
2. **Catalogue-independent cosmological tomography:** redshift-resolved projected emission/galaxy-density fields and cross-correlations with spectroscopic tracers, explicitly accounting for selection, luminosity weighting and galaxy bias.
3. **Cosmic dawn / reionization-era galaxy populations:** a contamination- and completeness-calibrated bright-end rest-UV luminosity function and clustering/environment measurements at approximately **6 < z < 9**, with Euclid/Rubin optical–NIR coverage and deep JWST/HSC constraints.

**Do not use weak lensing as an initial science driver.** HSC Y3 *did* obtain valid cosmic-shear cosmology from carefully PSF-modelled coadds, contrary to the categorical claim that coadd weak-lensing science never worked. But that result required calibration and shape-specific processing that our deliberately heterogeneous native-stack representation does not provide. Weak shear is therefore a later, separate exposure-level/PSF-focused research direction, not a gate for Sky-SSL.

**Core methodological claim:** real astrophysical scenes are observed through multiple, unequal measurement operators. Images from different surveys are not interchangeable image augmentations. The representation must preserve measurable faint signals, learn useful cross-survey information, and express uncertainty when the signal is simply absent in a shallower observation.

---

## 1. Scientific hypotheses and falsifiable predictions

| Hypothesis | Prediction | What would falsify it |
|---|---|---|
| **H1. Catalogue-free SSL recovers useful overlooked information.** | At fixed downstream label budget and controlled false-positive rate, dense features improve LSB completeness/deblending versus established detection pipelines and object-centred pretrained models. | No improvement over a comparably trained raw-pixel baseline after depth/crowding controls. |
| **H2. Physics-aware metadata improves transfer.** | Full filter-response, WCS geometry, PSF, noise and calibration conditioning improves held-out-survey and held-out-band inference versus survey IDs/central wavelength alone. | Matched-compute and matched-data ablations show no significant gains. |
| **H3. Depth-aware learning does not collapse to the weakest image.** | Deep-only structures remain recoverable from deep images; paired shallow views get calibrated uncertainty/non-detection instead of reconstructed or hallucinated certainty. | Faint-feature probe performance degrades when shallow data are added, or shallow predictions become systematically overconfident. |
| **H4. Sky-field SSL delivers science beyond catalogues.** | The method supports a new population measurement or a validated new cross-correlation observable, not only improved image classification. | All gains disappear after realistic selection functions and domain/systematic checks. |

A highly publishable **ML contribution** is the benchmark and method for **depth-conditioned representation learning over heterogeneous physical measurement operators**. An equally important astronomy contribution is showing that this actually changes a population or cosmological measurement.

## 2. Survey portfolio: six datasets maximum in the first campaign

### 2.1 Must-have surveys

| Priority | Survey/release | Status on 2026-10-11 | Why it belongs | Main caution |
|---|---|---|---|---|
| **P0** | **UNIONS / CFIS DR3** regular `u,r` and dedicated `r` LSB stacks | Available through CADC/CANFAR; `u` ~7,000 deg² and `r` ~3,600 deg² | Locality, great low-surface-brightness starting point, blue-band leverage; use collaboration data where permitted | Regular and LSB products have materially different background processing; treat them as *separate observation products*, never as identical target images |
| **P0** | **Euclid Q1 → DR1 Foundation** VIS, NISP Y/J/H where provided | Q1 public now (63.1 deg²); DR1 Foundation **scheduled** 2026-11-12 (~1,900 deg² wide survey); complete DR1 expected mid-2027 | Native high-resolution VIS, NIR and depth/PSF contrast | Euclid Q1 standard coadds intentionally suppress some extended LSB emission; don't use them as LSB truth |
| **P0/P1** | **Rubin/LSST Early DP2** deep coadds, available bands | EDP2 released 2026-07-27, ~3,000 deg² of coadds; full DP2 with visits anticipated Q4 2026 | New native LSSTCam imaging, photometric breadth, important future scale | **Proprietary to Rubin data-rights holders**; confirm right to transfer to CANFAR/Fir, train and release weights; do not treat DP2 as public data |

**Euclid Q2 is not the appropriate broad extragalactic bootstrap:** the June 2026 Q2 public release concerns Galactic-bulge VIS observations, not a substitute for Q1 VIS+NISP deep-field data.

### 2.2 Exactly three additional public training surveys

| Priority | Dataset | Why / sampling role | Trade-off |
|---|---|---|---|
| **P0** | **HSC-SSP PDR3** Wide + Deep + UltraDeep, native `grizy` coadds and masks | Essential depth ladder. Wide → Deep → UltraDeep samples different limiting depths with consistent instrument/filter conventions. Deep fields offer substantial faint-galaxy leverage. | Select/hold out entire tracts/fields; pay attention to overlapping coadds and processing versions. |
| **P1** | **DESI Legacy Imaging Surveys DR11** `griz` where available | Huge-area, diverse-depth and instrument-domain transfer; connections to DESI spectra; also a practical external pipeline benchmark. | DR11's northern and southern coverage/band availability differ. Treat DR11 optical coadds as observations, not as truth. |
| **P1 (small area, high depth)** | **JWST COSMOS-Web DR1** NIRCam F115W/F150W/F277W/F444W native official *released mosaic products* | **Deepest anchor** for faint features, extreme-redshift science, cross-instrument transfer and depth retention; also excellent independent validation. | ~0.54–0.6 deg² only; large risk of repeatedly oversampling the same sky. Preserve full-field holdouts. |

**Why not KiDS as sixth?** Once precision weak lensing is removed, JWST COSMOS-Web contributes more independent angular resolution, wavelengths and depth to the three chosen science cases. Use KiDS as a **held-out external transfer test** if access and time permit; do not spend first-wave training budget on it. Pan-STARRS/SDSS/SkyMapper, GALEX, WISE and SPHEREx are likewise deferred.

### 2.3 Upcoming additions and priorities after this campaign

1. **Euclid DR1 Foundation (2026-11-12, scheduled)** — first upcoming data expansion; verify products and licences when released.
2. **Full Rubin DP2 (Q4 2026, anticipated)** — additional diagnostics/visits; not needed for first native-coadd SSL. Maintain access-policy gating.
3. **Euclid complete DR1 (mid-2027, anticipated)** — expand coverage/products; rerun selected transfer experiments.
4. **Roman WFI science mosaics** when publicly released — best *unseen instrument* test before deciding to train on it.
5. **Rubin annual releases** at growing scale — adapt on further sky without redesigning the representation.
6. **SPHEREx spectral image products** — long-term stress test for much coarser native spatial sampling and many wavelength channels; use only after a spectral-token interface is validated.

### 2.4 Inventory before expensive training

Generate a machine-readable release manifest including: product ID, parent release DOI, file URI/access policy, tract/tile footprint, band transmission, native WCS, pixel scale, PSF reference, photometric units, variance/weight convention, masks, stack type, nominal/local depth, extinction and known processing limitations. Compute a **MOC/HEALPix coverage-overlap matrix** before designing paired-survey training. *Do not assume all six surveys overlap*: most training samples will have only one survey or a subset of bands.

Freeze survey/release version and sky-domain data splits. Respect proprietary products and collaboration agreements, including weight-distribution rights.

---

## 3. Input contract and physical measurement model

An observed native coadd band can be described schematically by

\[
I_b(p) \approx \mathcal{C}_b\left\{\mathcal{S}_{b}\left[P_b * \int T_b(\lambda)S(\theta,\lambda)\,d\lambda\right]\right\}(p)+B_b(p)+\epsilon_b(p),
\]

where \(\mathcal C_b\) represents effects of the actual published coaddition/background process, not an ideal reversible operator. The model **does not assume** that faint information already removed by a pipeline can be reconstructed.

### 3.1 Data structure (Python-facing proposed API)

```python
@dataclass
class BandObservation:
    image: Tensor
    invvar: Tensor | None
    mask: Tensor
    wcs: WCSDescriptor
    filter_curve: FilterCurve
    psf: PSFDescriptor | None
    calibration: PhotometricCalibration
    provenance: ProductProvenance

@dataclass
class SkySample:
    center_icrs: tuple[float, float]
    observations: list[BandObservation]
    sampling_stratum: str
    sky_split: str
```

These are *proposed interfaces*, not claims that these classes already exist. `image` is a native rectangular window from the official product, with unchanged pixel values. The `observations` list may be ragged in pixel count, angular extent, band number, sky coverage and WCS. No catalogue is consulted to choose the location.

### 3.2 Encoders and model inputs

- **Pixel branch:** calibrated signed intensities, validity mask, inverse variance or equivalent per-pixel uncertainty. Prefer a fixed, invertible global-asinh/linear dual representation with scale metadata. Do **not** per-patch ZScale/min–max-normalize away absolute surface brightness, flux or sky variance.
- **Spectral branch:** **complete throughput curve** \(T_b(\lambda)\), not just a band label or central wavelength. Encode normalized response shape plus a physically meaningful throughput/photometric calibration factor. Start with a small log-\(\lambda\) sampled encoder or spectral-basis expansion; condition patch projection with FiLM/AdaLN or a small hypernetwork.
- **Geometry branch:** WCS pixel-to-sky footprint/Jacobian, angular scale, orientation and *relative celestial token positions*. Absolute RA/Dec optional and explicitly ablated because the model might memorize survey footprints/cosmic structures.
- **Measurement branch:** local PSF size/ellipticity/model descriptor, background, noise properties, coadd depth, sky-subtraction regime, processing provenance, Galactic extinction and calibration quality; preserve missing/unknown flags rather than silently imputing exact values.
- **Fusion:** small per-band patch tokenizer; shared ViT encoder with positional geometry; masked/ragged multiband attention; expose intermediate dense tokens **and** pooled context features. Never require all surveys to contribute all bands.

**I/O ownership:** [`torchfits`](https://github.com/astroai/torchfits) owns FITS reading/window extraction/caching; `torchsky` owns survey/sky geometry, observation semantics, encoders, objective adapters, evaluation and downstream modelling. Avoid adding FITS implementations or extra heavyweight dependencies to core `torchsky` imports.

### 3.3 No re-resampling: exact interpretation

- **Training source products:** load **unchanged native coadd windows**. No artificial common grid, PSF matching, binning or forced common pixel scale.
- **Across surveys:** associate tokens by native WCS sky footprints, angular offsets and overlap geometry. If token footprints differ, use cross-attention or approximate overlap weights **in latent space**, not coadd reprojection.
- **Augmentation:** noise perturbations that respect the noise model; rotations/flips only with corresponding WCS/geometry updates; no untracked colour jitter or per-patch photometric standardization. The input remains the official stack; supervised injection *benchmarks* are separate synthetic modifications of copies of those data.
- **Stack caveat:** a delivered coadd may already be resampled, have correlated noise and a spatially complex PSF. Record this rather than assuming it is raw detector imagery.

---

## 4. Depth must be a design constraint, not an afterthought

**Failure to avoid:** training only on sky intersections or matched common-band detections forces the representation toward the shallowest common survey. Naively aligning Euclid/JWST deep embeddings to shallower inputs can teach the network to throw away structures visible only at depth.

### 4.1 Four non-negotiable rules

1. **Keep deep survey data at full native depth and resolution.** Never PSF-blur or add noise to all inputs simply to match the weakest survey. Raw calibrated intensities and inverse variance remain available to downstream heads.
2. **Train on all available individual survey data, not merely intersections.** Use single-band/partial-band and deep-only batches. Cross-survey paired losses are only an optional branch for verified overlap regions.
3. **Partition latent information into shared and observation-specific components** (`z_shared`, `z_private` or a residual). Encourage cross-survey agreement *only for information measurably supported in both views*. Preserve private deep-only and band-specific features. Avoid forcing predictions to hallucinate unobserved faint sources.
4. **Condition inference and evaluation on depth/noise and missingness.** Return appropriate uncertainty or an explicit abstention/non-detection. An image below threshold contains a likelihood constraint, not a target image of known faint detail.

### 4.2 Sampling policy

- Choose sky locations **without catalogues**, stratified by **survey × angular resolution × depth quantile × sky environment/foreground × stack-processing regime**. Stratification must depend on coverage/metadata, not detected source positions.
- Mix wide and deep. Reserve a meaningful fraction of minibatches for **deep-only** HSC Deep/UltraDeep, Euclid deep and COSMOS-Web; choose the ratio from measured effective unique sky patches, not just huge duplicative oversampling of JWST.
- Start trial sampling quotas (adjust after one-epoch duplicate accounting): **UNIONS 20%, Euclid 20%, Rubin 15%, HSC 25%, DESI-LS 15%, COSMOS-Web 5%**. No single rare deep field is allowed to dominate by repetition; deduplicate sky pixels and cap repeated tile exposure per epoch.
- Apply loss balancing so wide shallow surveys do not dominate simply through more pixels. Evaluate deep-feature retention *per depth bin*, not only an aggregate average.
- Include unlabeled blank-looking sky, blends, cirrus, diffuse emission and hard backgrounds. Never discard patches because no catalogue source is found.

### 4.3 Key depth audit

For an observed deep image \(I_d\) and an independent shallower image \(I_s\) of overlapping sky, test: **(a)** recoverable deep features remain encoded by \(E(I_d)\); **(b)** features below the shallow detection floor are not assigned false certainty by \(E(I_s)\); **(c)** shared features align to the accuracy supported by the shallow measurement; **(d)** flux/surface-brightness response is stable across depth strata.

Do not use JWST to declare absolute ground truth: it has different throughput, PSF, depth and processing. Where necessary, use physically consistent forward comparisons and controlled injections.

---

## 5. The five SSL recipes (and what is *not* a sixth model)

| Experiment | Main learning mechanism | Why retain it | High-risk failure mode |
|---|---|---|---|
| **DINOv3** | Self-distillation + masked spatial training + dense-feature regularization | Modern, capable frozen dense baseline; test released natural/satellite weights and astronomical adaptation separately | Learned invariances discard faint intensity/colour detail |
| **Pixio** | Enhanced masked **pixel** autoencoding | Tests whether measured low-level information is best preserved by reconstruction | Conditional-mean reconstruction suppresses unpredictable faint sources; reconstructs noise |
| **V-JEPA 2.1** | Dense multilayer **latent** prediction | Predictive features with strong dense-task evidence; suitable image training adaptation | Latent prediction discards rare/local unpredictable signals |
| **LeJEPA** | Multi-view latent agreement + SIGReg | Simpler contrast to teacher–student recipes, potentially attractive economics | View alignment over-regularizes colour/intensity; weak dense features |
| **Unified Autoencoding (UAE)** | Semantic representation plus trainable reconstruction detail | Strong non-JEPA, RAE-like hypothesis that semantics and pixels can coexist | Natural-image frequency assumptions may fail for diffuse astronomical emission |

**Comparability:** use as close as possible to a common ViT-B/16-like encoder scale, input information, sampling seeds, training views, data volume and FLOP budget, but preserve each recipe's essential objective. Report **off-the-shelf pretraining transfer** independently of **from-scratch astronomy pretraining**; UAE depends on an initialized semantic encoder, which must be reported as inherited compute.

**Not additional candidates in phase 1:** Sphere Encoder 2 and RAEv2 as DINO feature/reconstruction probes; DSReg as post-hoc interpretability/identifiability experiment; AnySat/DOFA as tokenizer inspiration; FINO as metadata-guided adaptation; looping and recursive self-improvement as later, separately budgeted ablations. Add these only after a strong objective-independent benchmark is working.

**Auxiliary reconstruction probe:** freeze DINOv3, attach an RAEv2-style decoder using multiple encoder layers, and measure deep faint-feature retention. This is a **diagnostic**, not evidence that RAE by itself provides a stronger independent SSL backbone.

---

## 6. Two independently verifiable benchmarks available now

These decide architecture choices before any flagship science claims.

### Benchmark A: faint-signal, diffuse-structure and blending injection

**Data:** UNIONS CFIS regular and LSB `r` coadds plus HSC PDR3 Wide/Deep; use deep and alternative stacks as independent cross-checks. Build blind test regions first.

**Method:** insert calibrated, PSF-convolved synthetic exponential/Sérsic galaxies, UDG-like profiles, tidal streams/shells and blends into *copies* of real backgrounds, spanning size, surface brightness, redshift proxies, sky gradient and crowding; preserve native pixel grids and noise correlations where possible. Record all injection seeds and underlying source parameters.

**Baselines:** `SEP`/Source Extractor, conventional matched filters, available survey detection/deblending products, and a supervised raw-pixel dense model. Separately compare strong existing astronomical pretrained encoders and all five SSL approaches.

**Metrics:** completeness–purity curves at fixed false-positive surface density; recovered flux, central/mean surface brightness, size, morphology; blend separation; detection efficiency conditional on depth, PSF, cirrus and background; calibration of uncertainty; performance on a completely unseen survey/field. Measure incremental benefit of deep versus shallow context.

**Caution:** injected light is verifiable, but the population distribution, artifact model and real LSB structures are not automatically simulated faithfully. A scientific abundance result requires independent human/deeper-data vetting and a joint selection function.

### Benchmark B: spectroscopic redshift representation and survey transfer

**Data:** DESI DR1 public spectroscopy (18.7 million useful main-survey spectra, including ~13 million galaxies), plus independent high-quality spectroscopic compilations where available; labels enter only **post-training**, never random-patch selection during SSL.

**Method:** train identical small regression/density heads on frozen embeddings at labelled counts of `10^3`, `10^4`, `10^5` and a larger feasible sample. Use matched-sky raw-image supervised baselines, an established catalogue-template photo-z baseline (e.g. EAZY/LePhare where appropriate) and survey catalog photo-z products. Test survey-held-out/sky-held-out transfer, variable band subsets and systematic depth shifts.

**Metrics:** CRPS, PIT/conditional coverage, redshift outliers, bias and scatter versus depth/colour/redshift, and **tomographic mean-redshift bias**. Account for DESI targeting selection and spectroscopic incompleteness; DESI truth alone cannot validate a general all-pixel redshift field.

**Diagnostic third axis embedded in both benchmarks:** the **depth-retention test** above, including the same astrophysical sky at different depths/filters where actual overlaps exist. Do not announce progress from aggregate metrics that hide failure on UltraDeep or faintest injections.

### Gates after the pilot

- **Correctness:** reliable native-WCS cutouts, units/variance propagation, reproducible blind sky splits and zero train–test overlap across surveys and mosaics.
- **Baseline parity:** achieve credible performance versus existing science software before claiming SSL advantages.
- **Scientific improvement:** require measurable gains over **matched downstream raw-pixel models**, not merely an untrained baseline. Set numerical significance and minimum-effect targets *after* baseline variance and injection calibration are measured; avoid unsupported arbitrary thresholds.
- **Compute:** log actual examples/s, H100-hours per model, duplicate sky fraction, storage/network volume, GPU utilization, and numerical failures.
- **Depth:** no unacceptable regression in deep-tier recovery relative to the same model trained on deep data alone; allow improvements on shallow tiers without sacrificing deep astrophysical information.

---

## 7. Three downstream science work packages

### S1 — Invisible/LSB galaxy populations, satellites and tidal debris (first science paper)

**Question:** How does catalogue incompleteness bias the measured populations of diffuse dwarfs and tidal substructure? What do corrected populations imply for hierarchical assembly, baryonic disruption and small-scale dark-matter models?

**Post-training:** dense probability masks and component proposals from frozen/partly fine-tuned encoder features; explicit extended-source/background/cirrus/artifact classes; flux/size/profile posteriors. Use UNIONS LSB `r` as principal analysis product; HSC and Euclid selectively support morphology and cross-checks, recognizing Euclid's LSB suppression.

**Analysis:** choose a well-characterized footprint; build matched injected populations and artifact negatives; combine candidate review with independent data; estimate completeness and contamination conditioned on local processing, depth, size, surface brightness and position; infer a selection-corrected luminosity/size function or satellite/stream abundance in a defensible environment sample. Do **not** infer a dark-matter particle mass merely from detections: compare against halo occupation and baryonic uncertainties first.

**Deliverable:** new measured population or upper limits with selection function and systematics budget, not just an anomaly gallery. **Preferred first major observational result.**

### S2 — Catalogue-independent redshift tomography and cross-correlations (highest ML–cosmology novelty)

**Question:** Can a trained field representation recover scientifically useful redshift-resolved *surface-emission / density tracers* from all pixels, including unresolved blends and faint backgrounds, and produce robust cosmological cross-correlations without a conventional detected-object catalogue as its sole foundation?

**Post-training:** conditional distribution over redshift-weighted emission/tracer intensity or field latents; train with sparse spectroscopy, external redshift maps and cross-correlations, with PSF/bandpass/noise conditioning. Avoid an ill-defined 'true per-pixel redshift': pixels mix populations and foregrounds. An intensity-weighted redshift kernel is not equivalent to the number-weighted galaxy `n(z)`.

**Analysis:** start with held-out region cross-correlations against DESI redshift slices and conventional image/catalog overdensity maps; subtract survey windows, stellar contamination, dust, exposure-depth patterns and mean sky levels; build null maps, rotated/random sky tests, jackknife or mock covariance; model galaxy bias and selection/redshift degeneracy before cosmological parameter interpretations.

**Deliverable:** a validated catalogue-independent tomography observable and its uncertainty, demonstrating whether it adds information beyond standard selections at fixed footprint and matched effective depth. Only then consider growth/BAO-related or multi-probe cosmological constraints.

### S3 — Galaxy populations at cosmic dawn / reionization (independent wavelength-driven science)

**Question:** What are the abundance, UV luminosity function and angular environments of bright galaxies at **6 < z < 9**, and how much bias arises from traditional multi-band catalog detections, low-z dusty interlopers and spatially varying survey selection?

**Post-training:** redshift/dropout posterior with explicit non-detections, bandpass conditioning and photometric likelihood; use Euclid VIS+YJH and available Rubin/UNIONS/HSC optical bands, with deep JWST COSMOS-Web as an anchor for validation/teacher-like *measurement* information (not magically transferable source truth). Add star/brown-dwarf and dusty low-z confusion models. The exact useful redshift range depends on coverage, throughput and depth.

**Analysis:** select a surveyed and calibrated overlap footprint only after coverage audit; use injection/recovery of plausible high-z populations across all actual bands, deep-field validation, published spectroscopy where it exists, contamination posteriors, completeness/volume corrections, cosmic variance, and optional clustering measurements. Preserve a conservative candidate-vetting and spectroscopy programme for objects driving the bright-end result.

**Deliverable:** bright-end rest-UV luminosity function and/or clustering/environment constraints with full selection function and cross-survey comparison. Avoid claiming that shallow optical images alone can constrain the faint end of the reionization population.

**Sequencing:** S1 leads. S2 starts with benchmark-B transfer and DESI field correlations. S3 begins as a joint Euclid–JWST–optical feasibility analysis; commit to luminosity-function claims only after measured footprint overlap and contamination are favourable.

---

## 8. Specific extensions to `sfabbro/torchsky`

Repository inspection on 2026-10-11: `torchsky` already owns tensor-native WCS, sphere/HEALPix, observation operators, experimental spectral neural fields and encoders; it explicitly assigns FITS I/O to `torchfits`. `docs/encoders.md`, `docs/ml.md`, `README.md`, and `AGENTS.md` describe these interfaces and repository conventions. Do not duplicate those components.

Proposed additive modules/extension points (final paths subject to code review):

```text
src/torchsky/
  encoders/
    bandpass.py          # normalized throughput profiles, spectral basis/hypernetwork
    measurement.py       # PSF, inverse variance, calibration, stack provenance tokens
    sky_tokens.py        # WCS-aware native-patch embeddings and physical angular positions
    multimodal.py        # ragged multi-band/multi-survey fusion, missingness
  ssl/
    objectives/          # dinov3, pixio, vjepa21, lejepa, uae adapters
    backbones.py         # common ViT backbone features, intermediate-layer access
    trainer.py           # distributed training, bf16, checkpoints, experiment metadata
    probes.py            # frozen-feature and decoder diagnostics
    sampling.py          # random sky-location/depth-stratified manifests; no catalogues
    datasets.py          # compose torchfits reader + torchsky geometry, not FITS IO
  posttrain/
    dense.py             # source/LSB segmentation and photometry uncertainty
    redshift.py          # p(z) and redshift-dependent field inference
    populations.py       # bright high-z candidate and selection modelling
  evaluation/
    injection.py         # physically meaningful observational injections
    information.py       # depth, faint-feature, flux-response and frozen-feature probes
    splits.py            # spherical split integrity and leakage audits
    science.py           # completeness, calibrations, correlation diagnostics
experiments/sky_ssl/
  manifests/             # frozen release/permission metadata
  configs/               # code-first typed experiments, small serializable overrides
  slurm/                 # Fir jobs; local/CANFAR runners
  reports/               # versioned evaluation artifacts
```

**Boundary refinement:** survey data adapters and Slurm recipes may live under `experiments/sky_ssl` or a lightweight optional companion rather than becoming default dependencies of `torchsky`. Put heavier SSL libraries in `pyproject.toml` **optional extras** or Pixi features. Keep base `import torchsky` lean, as the repository currently requires.

**APIs to implement early:**

- `SkyManifest`: immutable survey/release/sky coverage/depth information and access permissions.
- `RandomSkyWindowDataset`: random native FITS windows, WCS and metadata, deterministic sharding, no catalogue dependencies.
- `BandpassEncoder`, `ObservationEncoder`, `SkyGeometryEncoder`.
- `SkySSLBackbone`: `encode(observations) -> dense_tokens, context_tokens, observability` with intermediate activations.
- `SSLRecipe`: model-specific objective with common encoder and dataloader contracts; formal option for initialization from pretrained natural-image checkpoints.
- `DownstreamProbe`: frozen linear / small MLP / lightweight dense head with identical data splits and capacity across models.
- `BenchmarkRun`: machine-readable metrics by sky field, survey, depth, band, morphology, surface-brightness bin and random seed.

**Engineering tests:** WCS parity at arbitrary patch boundaries; exact flux/variance unit semantics; filter-curve consistency; missing-band batch invariance; perturbation of PSF/depth metadata; no train/test shared sky pixels; numerical stability for zero/negative flux and zero inverse variance; multi-worker file-handle safety; deterministic checkpoint/resume across Slurm pre-emption; throughput and caching stress tests.

**Repo workflow:** use Pixi for development and verification (`pixi run test`, `pixi run preflight-push`), preserve the `torchfits` I/O boundary, follow `AGENTS.md`, and add upstream comparisons only as tests/benchmarks. Do not prematurely merge model-specific code into shared coordinate or field primitives.

---

## 9. CANFAR / Fir data and compute plan

### 9.1 Data pipeline

1. At CANFAR, build a **read-only product manifest** from the verified release lists. Use MOC/HEALPix footprints and survey depth summaries to select valid sky centres.
2. Load each official tile's native window through `torchfits`; pass in-memory tensor/header metadata to torchsky WCS/encoder code. Avoid repeatedly opening millions of tiny files.
3. Implement bounded local tile cache and optional temporary training shards on NVMe/scratch **without changing the source pixel values**. Store metadata and provenance alongside tensors, but do not materialize every random cutout permanently.
4. Validate **true data loader throughput** on 16–64 workers and realistic multi-band reading, avoiding remote object-store read amplification. Stage only the active footprints on Fir as permitted.
5. For LSST DP2, check data rights, permitted data location, transfer and *model-weight publication* before staging. If unresolved, develop publicly from UNIONS+Euclid Q1+HSC+DESI-LS+JWST, and keep a clean room for DP2-enabled experiments.

### 9.2 First compute allocation and estimates

**These are planning scenarios, not measured training times.** Assume 4 × H100 80 GB allocated continuously on Fir, mixed precision, roughly ViT-B (~85–100M encoder params), 256×256 native crops, band-sparse views, and effective throughput **20–80 training views per GPU-second** inclusive of each model's relevant objective overhead, excluding queue delays and external dataset staging. Measure throughput before committing to allocation. A multi-band view or larger spatial context may cost much more than a single-band view.

| Stage | Proposed budget | 4-H100 *active training* wall time | Exit condition |
|---|---:|---:|---|
| Data-pipeline and one-GPU smoke | 0.2–0.5M views across selected surveys | Hours + engineering | Correct units/WCS, reproducibility, measured I/O |
| Five-model screening | **3M views each** = 15M total | ~13–52 h arithmetic; allow **3–7 elapsed days** with evaluation/restarts | Retain 2–3 distinct winners |
| Controlled full comparison | **20M views each** = 100M total | ~3.6–14.5 active days, 4 GPUs | Objective ranking, depth and transfer conclusions |
| Scale top two | **50M additional views each** = 100M total | ~3.6–14.5 active days | Representation and depth-transfer saturation curves |
| Metadata/cross-survey ablation | 20–50M combined views | ~0.7–7.2 active days | Quantified incremental contribution |
| Science heads, injections, DESI crossmatches | Data and architecture dependent | Reserve **100–400 H100-equivalent hours**, plus substantial CPU/storage | Blind benchmark results |

**Total initial campaign:** order **1,000–4,000 H100 GPU-hours of model training**, plus system benchmarking, ablations, repeats and CPU data preparation; this is an indicative allocation envelope, not a guaranteed upper bound. At 4 H100s the pure-training portion is weeks rather than months *once inputs stream fast enough*; calendar duration is dominated by correct data integration, queue latency, debugging, evaluation and science calibration.

**Sanity formulas:** `wall_seconds = total_processed_views / (gpus × measured_effective_views_per_GPU_second)`; `GPU_hours = wall_hours × gpus`. Recompute with the actual objective and the number of input band tokens. If input throughput is under ~1.2× the intended device consumption, fix I/O before buying extra GPU time.

**Scale gate:** do not train ViT-L/H or a billion-patch model until the small-model depth curves, cross-survey transfer and at least one science-facing metric warrant it.

### 9.3 Storage budget

A 256² single-band float32 image plus float32 inverse variance and uint8 mask is roughly **0.59 MB uncompressed per sample-band**, before metadata/packing. Two-band views are already about 1.2 MB; 100M such uncached views correspond to order **100 TB logical data read**. Real tiles may be reused through caching and compression, but random remote-window reads can still dominate. Benchmark **bytes actually transferred, cache-hit rate and p95 latency**, not only apparent dataset size.

---

## 10. Project timeline and acceptance gates

| When | Deliverables | Decision |
|---|---|---|
| **Weeks 1–2** | Read/coverage manifest for 4 public surveys, licence check for Rubin; native WCS/variance/bandpass dataset; frozen sky splits; input throughput benchmark; synthetic faint-injection benchmark scaffold | Can we sample 1M native sky windows correctly and efficiently? |
| **Weeks 3–4** | First DINOv3/Pixio/V-JEPA training and frozen probes; later LeJEPA/UAE in matched pilot; DESI redshift labels on disjoint sky partitions | Which objectives encode measurable faint information? |
| **Weeks 5–6** | All five scored against injections and DESI label efficiency; depth-sliced leaderboard; raw-pixel and catalogue-method comparisons | Select top 2 (max 3 if science metrics disagree) |
| **Weeks 7–10** | DR1 data onboarding as available; full multi-survey pretraining; compare pixel+bandpass+WCS+PSF/noise conditioning; implement physically valid paired sky-views on observed overlap | Does cross-survey/metadata conditioning actually help without degrading deepest fields? |
| **Weeks 11–14** | Blind held-out-survey transfer, reproducible results, paper-quality injection/completeness and redshift calibration figures; publish engineering/evaluation benchmarks where licences permit | Methods preprint go/no-go |
| **Months 4–6** | LSB candidate census with vetted samples, selection function and first population inference; DESI tomography null-tests; high-z feasibility crossmatched to Euclid/JWST | Select first flagship science paper based on real systematic floor |
| **Months 6–9** | First new science measurement; then expanded tomography or high-z luminosity function with full error budget | Science paper, not another classifier benchmark |

**Staffing assumption:** one researcher primarily on sky/data/engineering and one on SSL/evaluation; science collaborators engage early for injection realism, cross-correlation statistics and high-z contamination. A single person can produce a convincing pilot, but all three finished science results on this schedule would be unrealistic.

### Explicit stop/redirect conditions

- **No confirmed Rubin data rights or transfer rights:** exclude DP2 rather than stall; train from the public five and introduce Rubin when permitted.
- **Weak or saturated learning from shallow bands:** increase high-depth strata and preserve deep-only branches rather than degrade the deep data.
- **UAE/other approach offers only reconstruction gains:** report it as such and do not promote to science backbone without better downstream metrics.
- **No superiority over established raw-pixel or catalogue methods:** publish honest methodology/benchmark insights or redirect the science inference, rather than scaling for appearance.
- **Cross-survey alignment reduces deep-only completeness or high-z dropout calibration:** weaken/disable that alignment; retain survey-private representations and uncertainty.
- **LSB sky subtraction makes a target population irretrievable in an official stack:** exclude that stack from the specific science measurement; do not claim SSL recovered erased light.

---

## 11. Deliverables / what success actually looks like

**D1 (engineering):** `torchsky` native-window, wavelength/WCS/PSF/variance-conditioned training interface; repeatable CANFAR/Fir runs with frozen manifests, splits and data-rights audit.

**D2 (ML):** five-method benchmark with frozen and fine-tuned evaluation, deep-to-shallow transfer tests, noise/flux response, calibration, compute efficiency and held-out-survey generalization. Ideally release safe model weights, with provenance/data-policy review.

**D3 (astronomy):** a new statistically corrected LSB/dwarf/stream population inference, with a recoverability and systematic-error budget.

**D4 (cosmology):** a validated, selection-aware, redshift-resolved *field* observable cross-correlated with DESI, demonstrating what additional information—not simply additional sources—is accessible beyond standard catalogue tomography.

**D5 (cosmic dawn):** contingent bright-end high-redshift luminosity-function/environment inference whose sample contamination, selection and cosmic-variance uncertainties survive scrutiny.

The critical test is whether **depth-aware, metadata-conditioned SSL on unselected native astronomical images produces a measurable scientific advantage**, while retaining information that conventional object-centric representations, shallow common grids and catalog pipelines miss.

---

## 12. Primary sources and code (accessed/checked October 2026)

### Surveys, pipeline constraints and public data

- UNIONS/CFIS DR3 and LSB products: https://www.cadc-ccda.hia.nrc-cnrc.gc.ca/en/community/unions/MegaPipe_CFIS_DR3.html
- Euclid Q1: https://www.euclid-ec.org/science/q1/ ; Q2: https://www.euclid-ec.org/science/q2/ ; release timeline: https://euclid.caltech.edu/page/data-release-timeline
- Euclid Q1 pipeline/background limitations: https://doi.org/10.1051/0004-6361/202554610
- Rubin DP2 release and data rights: https://dp2.lsst.io/ ; https://rubinobservatory.org/for-scientists/data-products/data-policy
- HSC SSP PDR3: https://hsc-release.mtk.nao.ac.jp/doc/index.php/survey__pdr3/
- DESI Legacy Surveys DR11 imaging: https://www.legacysurvey.org/dr11/description/
- JWST COSMOS-Web DR1 products: https://cosmos2025.iap.fr/nircam.html ; survey: https://cosmos.astro.caltech.edu/page/cosmosweb
- DESI DR1 spectra: https://data.desi.lbl.gov/doc/releases/dr1/
- HSC coadd PSF/shape pipeline: https://hsc.mtk.nao.ac.jp/ssp/pipeline/ ; example HSC Y3 cosmology PSF discussion: https://academic.oup.com/mnras/article/525/2/2441/7202336

### Methods

- DINOv3: https://github.com/facebookresearch/dinov3
- Pixio (CVPR 2026): https://openaccess.thecvf.com/content/CVPR2026/html/Yang_In_Pursuit_of_Pixel_Supervision_for_Visual_Pre-training_CVPR_2026_paper.html
- V-JEPA 2.1: https://arxiv.org/abs/2603.14482
- LeJEPA: https://arxiv.org/abs/2511.08544
- Unified Autoencoding: https://arxiv.org/abs/2512.19693
- RAE (encoder sufficiency/reconstruction probe): https://arxiv.org/abs/2510.11690
- AnySat (native multisensor design): https://openaccess.thecvf.com/content/CVPR2025/html/Astruc_AnySat_One_Earth_Observation_Model_for_Many_Resolutions_Scales_and_CVPR_2025_paper.html

### Development base

- TorchSky: https://github.com/sfabbro/torchsky
- TorchFits: https://github.com/astroai/torchfits

**Decision requested before executing:** allocate ownership of (i) survey manifest+loader, (ii) SSL recipe/evaluation harness, and (iii) science-validation datasets; confirm Rubin DP2 data rights and available Fir GPU-hour allocation. This plan deliberately does **not** authorize repository edits or proprietary data transfer.
