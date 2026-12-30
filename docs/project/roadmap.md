# Roadmap

`torchsky` is the torch-native compute layer for sky data. FITS and table I/O
belong to [`torchfits`](https://github.com/astroai/torchfits); exhaustive parity,
large-data campaigns, and scorecards belong to
[`torchsky-harness`](https://github.com/astroai/torchsky-harness). This page
tracks the package's own direction, not experiment queues.

---

## Current focus: 0.7

0.5 was the first public release under the name `torchsky`. 0.6 made the native
core torch-free: one `cp312-abi3` wheel per platform serves Python 3.12 and newer
and every PyTorch from 2.13 up. The next release is 0.7, because `main` has
dropped the aliases that 0.6 deprecated.

Planned for a later release:

- One model of the sky for many instruments, whose blur, detector and noise are released
  to be learned as the data become more diverse. The goal and the approaches so far are in
  [Sky, Instrument and Noise](../models/sky-instrument-noise.md).
- A Python 3.15 CI lane. PyPI has PyTorch wheels for it, and the integer roots on paths
  traced by `torch.compile(fullgraph=True)` no longer use `math.isqrt`, which Dynamo
  rejects there. The lane needs conda-forge builds of PyTorch and of the comparison
  packages.
- SHT performance: the Triton backend and tuning of the native CPU transform.

The goals below still define what a release ships.

| Goal | What "done" means |
|---|---|
| Correct | Full package suite green; analytic and reference-comparison gates in the harness pass on the declared cases |
| Fast | Measured against reference implementations on the same machine; hot paths stay tensor-native, with no NumPy/Astropy round trips inside loops |
| Lean and clean API | One name per concept; no duplicate surfaces; the public manifest and docs match the code |
| Clean structure | Implementations live where the API says they do; the largest modules (`wcs/core.py`, `sphere/spectral.py`, `map/image_plane_coadd.py`, ...) are split into cohesive units |
| Documented | Every public namespace has a guide, runnable examples, and a built documentation site |
| Harnessed | Correctness, parity, and performance evidence recorded with provenance in `torchsky-harness` |

---

## Package surfaces

| Area | Ownership | Guide |
|---|---|---|
| WCS and coordinates | Tensor transforms, coordinate frames, distortion, spectral and time axes | [WCS](../coordinates/index.md), [frames and motion](../coordinates/frames.md) |
| Sphere and HEALPix | Spherical predicates, coverage maps, sparse maps, harmonic primitives | [Sphere](../sphere/index.md) |
| Catalogs | Sky-domain indexing, crossmatch, cone search, Arrow/tensor batches | [Catalogs](../catalogs/index.md) |
| Map and scenes | Product planning and rendering, coadds, observation operators, bounded-memory execution | [Map](../maps/index.md), [scene](../models/scenes.md) |
| Continuous fields | Differentiable field models and calibration-fit operators | [Field](../models/fields.md), [encoders](../models/encoders.md) |
| Spectral data | Spectral axes, cubes, transforms, and photometric utilities | [Spectra](../spectra/index.md) |
| Experimental | Work under test outside the stable API (`torchsky.experimental`), promoted once tested on real data | [Records](../models/records.md) |
| Runtime and interchange | `torchfits` boundary, transforms, visualization adapters | [Concepts](../introduction/concepts.md), [Encoders and ML](../models/encoders.md) |

---

## Engineering priorities

1. Fix correctness defects in shared geometry, coordinate transforms, and
   observation operators before adding surface.
2. Prefer indexing, tiling, chunking, streaming, and sparse representations for
   survey-scale data.
3. Preserve differentiability, device behavior, and exact mathematical contracts
   in bounded tests.
4. Avoid widening the public API without repeated use and composability evidence.
5. Support performance claims only with reproducible harness measurements.

---

## Upstream collaboration: torch-harmonics

TorchSky uses `torch-harmonics` as an optional regular-grid backend and upstream
partner, not as a required dependency or a replacement sky index. Generic
spherical numerical primitives should be contributed upstream when they benefit
both astronomy and geospatial applications.

Planned upstream sequence:

1. Propose a shared `IsoLatitudeGrid` contract with explicit synthesis,
   analysis, adjoint, quadrature, dtype, device, and spin semantics.
2. Add exact HEALPix RING geometry metadata needed by numerical operators:
   ring offsets, lengths, colatitudes, longitude origins, and quadrature weights.
3. Add scalar HEALPix synthesis, analysis, and exact adjoint operators using
   ragged ring FFTs and blocked Legendre recurrences, with CUDA and distributed
   tests.
4. Extend the same contract to general spin-weighted transforms, including
   spin-2 E/B conventions and distributed execution.
5. Consider generic scalar masked-spectrum coupling and bandpower operators
   only after transform semantics are stable.

TorchSky continues to own astronomy-specific semantics: FITS/WCS integration,
HEALPix indexing and queries, MOC and multi-order products, survey provenance,
beam/pixel conventions, pseudo-`C_ell` workspaces, pure E/B policy, and
mapmaking. The existing `TorchHarmonicsBackend` remains the compatibility
boundary while focused upstream PRs are reviewed and released.

---

## Later

- Bounded-memory spectral and HEALPix products at survey scale.
- Broader observation-operator coverage (detector response, calibration,
  likelihood) promoted out of the experimental tier as gates land.
- GPU/CUDA validation on a pinned runner.
- Additional guides, examples, and gallery material for real survey workflows.

---

## Ideas under consideration

- Differentiable astrometric solver. Today, accurate relative astrometry for
  multi-CCD cameras (for example CFHT MegaCam, where the pipeline WCS is good to
  about 0.5-1 arcsec) comes from an external tool such as SCAMP or astrometry.net
  that writes TPV headers, which `torchsky.wcs` consumes natively. A native
  solver is a large effort and is not scheduled.

## Open items

- Review `torchsky.viz` (FastAPI server, routers, frontend, cache, renderer) for
  obsolete endpoints and untested branches; decide whether it stays an optional
  extra or is split out.

Calibrated-field work (unscheduled unless promoted):

- Adaptive chromatic response, physical radiometric/flat calibration, and
  photon/charge/read additive-stage renderer integration.
- End-to-end observation lineage and nuisance propagation across field/coadd
  callers; query/UQ reports and calibration lifecycle across solvers.
- Broader CUDA/MPS device evidence; skipped device tests are not validation.

Engineering backlog:

- MPS footprint-bound issue on band-grid detectors.
- Conservative NLL derivative-order/device contract before widening its range.
- Keep observed curvature distinct from expected Fisher information, and
  calibration uncertainty distinct from fixed product scaling.
