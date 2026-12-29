# Sky, Instrument and Noise

!!! warning "Experimental surface"
    `torchsky.experimental.forward` is under test. Names, signatures and
    behaviour may change or disappear without a deprecation period, and no
    stable namespace re-exports it. The numbers on this page are from research
    runs on few fields and are not published results.

This page is the starting point for work on models of the sky. It holds the goal,
every approach that has been written so far, what each one showed on real data, and
the interfaces that they share. Read it before you add another model.

## The Goal

In the maintainer's words, of December 2026:

> we wanted a instrument operator that does generalises spatially, spectrally, and
> perhaps go beyond linearity (which would take learn implicitly or explicitly
> brighter-fatter, saturation, known non-linearities and perhaps unknown ones). and our
> sky model was spectral as well. our noise model was more general and could be learned.
> the main idea was to release the various components to be learned as we scale with data
> diversity.

So the aim is a model that generalises beyond \(y = \mathrm{PSF} * x + \text{noise}\).
Two things follow for new code:

- **The linear, fixed-blur record is a special case.** It is the most tested of the
  approaches, and it is not the final direction.
- **No interface may assume a linear instrument, Gaussian noise or a Bayesian solve.** A
  prior with an exact solve is one way to find a sky, and has to be justified against the
  same model without it. [That test has not been made](#is-the-bayesian-solve-justified).

## The General Model

Light is collected, the detector responds to it, and the noise is the law of the values about
the result:

\[
\ell_e(p) = \int\!\mathrm d\lambda\; T_e(p, \lambda) \int\!\mathrm d^2u\;
    K_e(u;\, p, \lambda)\, (s + f)\big(G_e(p-u, \lambda), \lambda, t_e\big) + (F_e\,s)(p) + b_e(p),
\qquad \mu_e = D_e(\ell_e),
\qquad d_e \sim P_e(\,\cdot \mid \mu_e).
\]

| Part | What it holds | What teaches it |
|---|---|---|
| \(s\), sky | brightness over place, wavelength and time | the exposures |
| \(f\), foreground | airglow, zodiacal light, moonlight: through the same optics and filter | the same field at other times |
| \(G\), geometry | distortion, tree rings, refraction by the air, which depends on colour | dithers, stars of many colours |
| \(T\), throughput | filter, vignetting, flat field, atmosphere, fringes, over place and wavelength together | the same stars at many places |
| \(K\), blur | core, wings and pixel, over place and wavelength | stars at many offsets within a pixel |
| \(F\), far light | ghosts, reflections: from anywhere on the sky | bright stars moved over the field |
| \(b\), the instrument's own light | thermal glow, offsets | darks, many different fields |
| \(D\), detector | brighter-fatter, saturation, crosstalk, charge transfer, persistence, and what nobody has written down | ramps, flats at many levels, two exposure times |
| \(P\), noise | photon counts, read noise, errors in proportion to the light, heavy tails | repeated exposures |

All parts but \(D\) are linear in the sky. Every part is a known start plus a change. The change
can be nothing (fixed), a few numbers (fitted) or a free function shared by all exposures
(learned). Version 7 below writes \(D\) into \(P\), because a detector acts on the light before the
noise is known. The two forms are the same.

If \(D\) is a straight line and every part is fixed, chi-square needs a few sums only, and the
[record](#record-and-learned) is exact and much faster. Any other case needs the pixels.

## The Interfaces

[`torchsky.experimental.forward`](../reference/experimental-forward.md) has three
contracts. Each is a call, so a function or any `torch.nn.Module` will do.

| Contract | Call | What fits today |
|---|---|---|
| [`SkyModel`](../reference/experimental-forward.md#torchsky.experimental.forward.SkyModel) | `sky(ra, dec, wavelength_um, time)` gives a brightness | Every model of [`torchsky.field`](fields.md), through [`Static`](../reference/experimental-forward.md#torchsky.experimental.forward.Static); any function |
| [`InstrumentModel`](../reference/experimental-forward.md#torchsky.experimental.forward.InstrumentModel) | `instrument(sky, exposure)` gives the expected values | [`Camera`](../reference/experimental-forward.md#torchsky.experimental.forward.Camera) for any `SkyModel`; [`predict`](../reference/experimental-record.md#torchsky.experimental.record.predict) for the sky of a record |
| [`NoiseModel`](../reference/experimental-forward.md#torchsky.experimental.forward.NoiseModel) | `noise(data, expected, exposure)` gives minus the log of the probability of each value | [`Gaussian`](../reference/experimental-forward.md#torchsky.experimental.forward.Gaussian) with a learned size; [`poisson_gaussian_nll`](likelihoods.md) and other laws, in one line |

[`misfit`](../reference/experimental-forward.md#torchsky.experimental.forward.misfit) joins
the three into one number, with gradients to every part. It does not say how a sky is found.

`Camera` has a place for each part of the general model: `geometry`, `throughput`, `blur`,
`foreground`, `stray` for the far light, `background` and `detector`. Each takes a function or a
module, and most are given the exposure, so they may depend on its time or on a code that is
learned for it. These contracts are a first version and may still change.

Every part starts at what is known about the instrument, and is frozen. `requires_grad_`
releases it. Below, the blur and the couplings of a CCD are unknown to the model. It
learns them from four exposures of known sources, and is judged on a fifth.

<!-- docs: run -->
```python
import math
from dataclasses import replace

import torch

from torchsky.experimental.forward import BrighterFatter, Camera, Gaussian, Static, TableBlur, misfit
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes

SIZE, PIXEL = 32, 0.06 / 3600  # pixels; degrees
psf = PSFModes.gaussian(0.9, oversample=2, half_width=3)


def sources(ra, dec, wavelength_um):
    """Two round sources in MJy/sr, the eastern one redder."""
    x, y = (ra - 150.0) * math.cos(math.radians(2.0)) * 3600, (dec - 2.0) * 3600
    red = torch.exp(-((x - 0.4) ** 2 + y**2) / 0.03) * wavelength_um
    return 40 * (red + torch.exp(-((x + 0.4) ** 2 + (y - 0.3) ** 2) / 0.03) / wavelength_um)


def camera(coupling):
    return Camera(
        torch.tensor([0.8, 1.0, 1.25], dtype=torch.float64),  # micron
        torch.ones(3, dtype=torch.float64),
        blur=TableBlur(psf, shape=(SIZE, SIZE)),
        detector=BrighterFatter(coupling, coupling, electrons_per_unit=500.0),
    )


def expose(i, instrument, rng):
    c, s = PIXEL * math.cos(0.6 * i), PIXEL * math.sin(0.6 * i)
    wcs = {
        "NAXIS": 2, "NAXIS1": SIZE, "NAXIS2": SIZE, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
        "CRPIX1": 16.5, "CRPIX2": 16.5, "CRVAL1": 150.0, "CRVAL2": 2.0,
        "CD1_1": -c, "CD1_2": s, "CD2_1": s, "CD2_2": c,
    }
    empty = torch.zeros(SIZE, SIZE, dtype=torch.float64)
    e = Exposure(empty, empty + 0.02**2, wcs, Response(psf), "red")
    value = instrument(sky, e).detach()
    return replace(e, data=value + 0.02 * torch.randn(value.shape, generator=rng, dtype=value.dtype))


sky, rng = Static(sources), torch.Generator().manual_seed(0)
truth = camera(1e-5)
truth.blur.change.data[1, 6:9, 6:9] = 0.01  # the blur widens toward one side
*seen, kept = [expose(i, truth, rng) for i in range(5)]

model, noise = camera(1e-6), Gaussian()
before = float(misfit(sky, model, noise, [kept]))
for part, rate in ((model.detector.log_coupling, 0.2), (model.blur.change, 1e-4)):
    part.requires_grad_(True)  # release one part at a time
    optimizer = torch.optim.Adam([part], lr=rate)
    for _ in range(40):
        optimizer.zero_grad()
        misfit(sky, model, noise, seen).backward()
        optimizer.step()
assert float(misfit(sky, model, noise, [kept])) < before
print(model.detector.log_coupling.exp())  # close to 1e-5 per electron
```

### Rules for Releasing a Part

1. **Start at what is known.** A learned change begins at zero, on top of the official or
   measured blur. A blur learned from a generic start did not find the diffraction pattern.
2. **Say first what it can trade.** Blur against structure on the sky, throughput against
   the colour of the sky, a shift of the blur against pointing, background against faint wide
   light. `TableBlur` can change no flux; the others need a convention or more diverse data.
3. **Judge it on exposures that were kept out,** and on a detector or a camera that was
   kept out whole. Score with the archive's errors too: a learned noise can hide a bad fit.
4. **The instrument never reads sky coordinates,** and the sky never reads the instrument.
   Else one learns the other.

## Wide Cameras

A mosaic camera that sees a square degree through broad filters adds effects that small
cutouts hide. All of those below are linear in the light. They are shared by every exposure of
a detector or a focal plane, so learning them takes whole detectors and many fields together.
The archives correct most of them in part, and every approach so far has trusted that. None of
them has been measured here on a ground-based mosaic.

| Effect | Handled so far | Place in `Camera` |
|---|---|---|
| **Filter that varies over the field** | Not in main: one passband for each exposure. Version 7 writes it down. Only the unmerged SPHEREx work splits a detector by wavelength | `throughput`, a function of place **and** wavelength. [`Throughput`](../reference/experimental-forward.md#torchsky.experimental.forward.Throughput) learns a smooth one |
| **Distorted pixels** | Smooth distortion of the header (SIP, TPV) in [WCS](../coordinates/index.md); given pixel areas in maps. The look-up tables of Hubble ACS are not read, and tree rings and edges of a chip are not modelled. A record turns the blur as at one point of an exposure | `geometry`, or any WCS object with `pixel_to_world`. Every fine cell is placed by both. An area that the flat field has taken for sensitivity belongs in `throughput` |
| **Vignetting** | The archive's flat field and weights. `find_defects` follows the light to a dark rim, for its noise only | `throughput`, the terms without colour. A pupil that is cut also changes the blur, which `TableBlur` may learn over the place |
| **Ghosts** | Nowhere. `find_defects` only avoids taking one for a trail | `stray`, which is given the whole sky, since the light lands far from its source, often from outside the exposure. No model of one exists yet |
| **Errors of the flat field** | One gain for each exposure in [`calibrate`](../reference/experimental-record.md#torchsky.experimental.record.calibrate). The field operator learned a gain for each pixel: it found the pattern of the NIRCam flat (correlation 0.40 to 0.50, where noise allows 0.56 to 0.67), and made faint pixels worse with 4 to 6 exposures of each | `throughput`: `Throughput` for the smooth part, a function that reads a map for the pixels |
| **Fringes in red bands** | Nowhere as a model. `learn_background_templates` can take a fixed pattern out of the background | Lines of the night sky go in `foreground`, and the ripples of the chip in `throughput`; together they make the fringes. The wavelengths have to be close enough to follow them |

Seen in real files so far: the long-wave flats of NIRCam differ between filters (correlation
0.85 to 0.90), so one gain map for each detector is not enough; the flat of one NIRCam detector
holds the variation of the pixel area and that of another does not; Euclid VIS differs by about
1% from one quadrant to the next; and its blue and red sources are shifted by about 4
milliarcseconds against each other.

Crosstalk between amplifiers and light of satellites are already found by
[`find_defects`](find-defects.md), and can go into `background` as known light.

Two of these trade with the sky and need a convention or diverse data: a smooth gain against
the background and wide faint light, and a filter that varies against the colours of the sources.
The same sources seen at several places of the field, and stars of known colour, tell them apart.

## The Approaches So Far

| | Sky | Instrument | Non-linear | Noise | Found by |
|---|---|---|---|---|---|
| [Field operator](#field-operator) | grid or 60,000 Gaussians with 12 spectral coefficients | **learned:** blur with place, colour and exposure; throughput; pointing; background | written, never tested | **learned** size, floor and row noise | gradient descent, no prior |
| [Exposure fit](#exposure-fit) | the same Gaussians | the same, pruned | no | learned size and floor | the same, then one Gauss–Newton step for the errors |
| [Scene fit](#scene-fit) | points and Gaussians, one flux per band, proper motions | given blur; its tables can be fitted | no | given law with photon noise, floor and outliers | convex fit, sources born and removed by likelihood ratio |
| [Version 7](#version-7) | positive atoms with shared rest-frame spectra | **learned** for every cause, one network per instrument | yes, in the noise law | any law, opened step by step | likelihood; never fitted as a whole |
| [Record](#record-and-learned) | one map per band | given and fixed | no, by construction | given and fixed | any prior |
| [Record with `Learned`](#record-and-learned) | the same, **learned** prior over scales and bands | given and fixed | no | given; stated errors learned | Bayesian solve with learned priors |
| [Fields](#fields) | neural field or cells in place and wavelength | given | hooks only | given, or learned structured noise | gradient descent |

### Field Operator

*Where:* `torchsky-harness`, `campaigns/continuous_sky/fieldop`, with
`docs/field-operator-formulation.md` and `docs/field-operator-handoff.md` beside it.

One shared network gives the blur \(K_\theta(u, \lambda \mid p, m, z)\) from the place on
the detector, the metadata \(m\) and a small code \(z\) for each exposure. Throughput,
pointing, background and noise are learned with it:

\[
\mu(p) = N_\theta\!\Big(\iint K_\theta(u,\lambda \mid p, m, z)\,
    s(x(p)+u,\lambda)\,\mathrm du\,\mathrm d\lambda\Big) + B_\theta(p),
\qquad \sigma^2 = (\sigma_{\rm archive}\, e^{h})^2 + (f\mu)^2 .
\]

- **Showed:** the closest to the goal of all that was fitted. On unseen JWST exposures of
  SMACS 0723 the reduced misfit is 1.081, against 1.640 for the official pipeline. Started from
  the official blur it scored 1.138, and 1.741 from a generic one.
- **Did not show:** a gain from more telescopes. With Hubble added, JWST was predicted 0.12
  worse. Sky and blur traded: the F444W blur of one box came out 67 or 14 milliarcseconds
  wide, depending on the seed.
- **Non-linearity:** the option `--nonlin` corrects single pixels, is off, and was never
  tested on data.
- **Cost:** 400 GPU minutes for one box of 20 arcsec.
- **State:** a frozen prototype. Its parts are the model for `Camera`.

### Exposure Fit

*Where:* `git show v0.7.0:src/torchsky/map/exposure_fit/`, guide in
`v0.7.0:docs/models/exposure_fit.md`.

The field operator pruned to what every fit kept, and moved into torchsky number for number.
It added a sky image with a standard deviation: around the fitted sky the model is linear, and
one Gauss–Newton step solves sky and backgrounds.

- **Showed:** the same scores as the prototype. On a problem with known truth the stated
  errors were right to about 10%.
- **Did not show:** right errors on real data. Two halves of the exposures disagreed on
  bright sources by several times the stated error, through a common shift and flux scale.
- **State:** removed after 0.7.0, because nothing used it and it knew only three cameras.

### Scene Fit

*Where:* `git show v0.7.0:src/torchsky/experimental/scene_fit.py`. Its renderer lives on as
[`torchsky.experimental.render`](../reference/experimental-render.md).

The sky is a list of points and elliptical Gaussians with exact closed forms for their image.
All fluxes are positive and solved together, and a source stays if its likelihood ratio is worth
it. There is no other prior.

- **Showed:** the solver of version 7 on simulated and real stamps, with an exact Fisher matrix
  of the fluxes and proper motions.
- **Did not show:** a better prediction of unseen exposures than the field operator.
- **State:** removed after 0.7.0. It is still the only approach here that treats a **point
  source** exactly, which a grid or a field cannot.

### Version 7

*Where:* `experiments/onesky_v7/onesky.md`, sections 2 and 3, with tests of its parts beside it.

The fullest description of the goal. The expected signal is always linear in the sky, and an
instrument is two things, its responses \(h_i\) and the law \(P\) of its data:

\[
\mu_i = \iiint h_i(r, \lambda, t)\,(x + x_{\rm foreground})\,\mathrm dr\,\mathrm d\lambda\,\mathrm dt + b_i,
\qquad y_e \sim P_e\big(\,\cdot \mid f_e(\mu_e);\, \theta\big).
\]

A response is a product of causes, each in its own frame: optics, detector, atmosphere,
filter. Each cause is \(K_0 + \sum_q c_q K_q\), with \(c_q\) from a network that reads the state
of the exposure, starting at zero. A fit needs only the slope and the curvature of \(\ln P\), so
photon counts, ramps and visibilities enter alike. Sources share spectra in their rest frame.

- **Showed:** parts of it. A fit with the earlier code predicted unseen JWST exposures with a
  misfit of 1.14 to 1.19 against 1.64 of the mosaic, and 1.24 to 1.27 against 3.76 in a crowded
  star field. Closed forms for an interferometer, X-ray counts and polarization pass their
  tests, on simulated data.
- **Did not show:** anything with all parts together: no fit used the full formulation. The first
  runs of its own solver scored below the earlier fits. Learned spectra tied with fixed ones.
- **State:** kept as the formulation to build toward.

### Record and `Learned`

*Where:* [`record`](../reference/experimental-record.md) and
[`learned`](../reference/experimental-learned.md), guides [Records](records.md) and
[The Learned Prior](learned-prior.md). A newer version is in pull request 50, not merged.

If the instrument is linear, its blur known and its noise independent with known weights,
chi-square depends on the data through a few sums only. The exposures are then no longer needed:

\[
\chi^2(s) = \sum_{qp} \langle W_{qp}, S_q S_p \rangle - 2 \sum_q \langle D_q, S_q \rangle,
\qquad S_q = K_q * s .
\]

`Learned` is one network that gives every cell a Gaussian prior, from coarse cells to fine
ones and across bands, and lets the data update it exactly.

- **Showed:** the best score on the same box of SMACS 0723, 1.013, in minutes on a few
  processor cores. Coadds, detection, photometry, motions and calibration read the same sums.
- **Did not show:** that it holds with a wrong blur, or as data become more diverse. In a
  star field in F090W a plain positive fit has about 0.6 of its squared error. About 65% of its
  stated errors are within a factor of two.
- **Pull request 50** adds kinds of spectra that slide with redshift, a solve across very
  different blurs, and filters without exposures. On 45 test fields its squared error is 0.97 to
  1.04 times that before, by telescope. Unseen filters are missed 26% less for CFHT, and 2% less
  to 9% more for the others. In this picture it is a **sky prior for the linear special case**.
- **State:** the main tool for linear work.

What the sums cannot hold decides when the pixels are needed again:

| Effect | With the sums |
|---|---|
| Blur that depends on the colour of a source | Possible with several maps for each band; not built |
| Learned blur tables shared by all exposures | Possible: the tables are outside the sums; not built |
| Learned blur of one exposure or place, new gain, pointing or background | Gather again after every change |
| Non-linearity of single pixels, if known | Undo it before gathering |
| Brighter-fatter | Only linearised about a sky, and gathered again each round |
| Saturation, a learned noise law, heavy tails | No: these need the pixels, as `misfit` reads them |

### Fields

*Where:* [`torchsky.field`](fields.md), with the mathematics in [Formulation](formulation.md).

A neural network or a set of cells is a continuous sky in place and wavelength, fitted to all
bands by gradient descent. The blur is given, and frozen while the sky is fitted.

- **Showed:** a joint fit of four bands of the Cartwheel galaxy as an example.
- **Did not show:** better predictions than a coadd or a record on a controlled test.
- **State:** the only skies here that are continuous in wavelength by construction, and with
  `Camera` they can now meet a learned instrument.

### Pieces of Instruments

These exist, are tested alone, and have not yet been part of a fit of a real sky:

| Piece | Effect | Behind the interface |
|---|---|---|
| `ccd_brighter_fatter` | charge that steers later charge | [`BrighterFatter`](../reference/experimental-forward.md#torchsky.experimental.forward.BrighterFatter) |
| `GatedResidualOperator` | unknown dependence on a value and its neighbours, and on earlier frames | [`Residual`](../reference/experimental-forward.md#torchsky.experimental.forward.Residual), without earlier frames |
| `NestedKernelPSF`, `ConditionedKernelPSF`, `LowRankChromaticPSF` | blurs learned with place, colour and time | `Camera(blur=...)` |
| `map.field.chromatic.ChromaticPSFField` | one network for the blur of all bands, in units of \(\lambda / D\), so that its rings scale with colour by construction; mixed over the detector | not yet: it gives kernels, and needs a few lines to apply them |
| `map.field.chromatic.SpectralSkyField` | a sky of maps times a smooth basis in log wavelength | not yet: it lives on a fixed grid |
| `measure_psf`, `Optics` | measured blur of a camera, from its stars | `TableBlur` as a start |
| `ccd_charge_transfer` | charge left behind on readout | not yet |
| `IntegratedDetectorMoments`, `OneOverFRowNoise` | noise shared by pixels | not yet |

Those without a path are in `torchsky.map.operators`, `torchsky.experimental.psf` and
`torchsky.experimental.optics`.

## Is the Bayesian Solve Justified?

Not yet. What speaks for it is its speed and its score with a known linear instrument:

- The exact solve lowers the squared error against unseen exposures to 0.755 of that
  without it, in the median of about 620 cases: 0.35 on bright pixels, 1.00 on faint ones. Any
  step that fits the data through the blur might gain the same.
- On catalogues, solved kinds of spectra missed hidden filters by less than an attention
  network (0.950 against 0.984) and a neural decoder (1.21). The networks were trained for an
  hour or less.

What is missing is the test that would decide: the same network, trained on the same
exposures with and without the solve, as fields and telescopes are added. The prior also does
not carry over. With a learned blur, a detector that is not linear or a noise that is learned, no
exact solve exists. Until that test, treat the solve as a fast choice for linear data.

## What No Approach Has Done

1. A fit of real data with a non-linear detector. Calibrated files hide much of the effect. It
   needs ramps, or the same stars at two exposure times.
2. A learned instrument that keeps its gain on a field, a detector or a camera that it has not
   seen.
3. A learned instrument that gets better as telescopes are added.
4. Points and a continuous field in one sky, behind one interface. `Camera.light` and
   `Camera.respond` are apart so that the light of both can be added before the detector.
5. A learned state for each exposure behind these interfaces, as in the field operator. The
   parts are given the exposure, but nothing here makes such codes, and a blur is told the time
   only.
6. A model of a ghost or of fringes, or a filter that varies over the field, on a wide camera.
7. Trails, drift and moving sources behind these interfaces: `Camera` reads the sky at one time
   for each exposure.
8. Persistence, polarization or an interferometer in a fit with the others.
9. A cost that suits a survey. `Camera` reads the sky many times for each pixel, and is for
   cutouts.
