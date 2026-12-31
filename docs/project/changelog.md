# Changelog

All notable changes to torchsky are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `torchsky.experimental.forward` (experimental): sky, instrument and noise as three parts that
  can each be known or learned, with no assumption that the instrument is linear or the noise
  Gaussian. `Camera` looks at any sky that is a function of place and wavelength, such as the
  models of `torchsky.field`, through a blur and a throughput that may learn to change over the
  detector and with colour, with room for ghosts, airglow and refraction by the air, and through a detector such as
  `BrighterFatter`. `misfit` gives one number with
  gradients to all parts. Guide: [Sky, Instrument and
  Noise](../models/sky-instrument-noise.md), which also compares all approaches so far.
- `torchsky.experimental.defects` (experimental): `find_defects` finds cosmic rays, trails
  of satellites and aircraft, bad columns, dead pixels and amplifiers, and full wells on a
  single exposure, on any device. It never changes the image. It gives quality bits, the
  log odds of every pixel, and the light that trails and faint columns add with its
  variance, so that a fit can leave pixels out, let them count less, or model what lies on
  them. What differs from camera to camera is read from the image: the value at which wells
  are full, how often the noise throws a high value, and how many pixels are hit. The sky
  follows the light to a vignetted rim, into a shadow, and through the halo of a very bright
  star. The master flat may be given as `flat=`. It shows bad pixels, and how noisy each
  pixel is where the field is shaded. `calibration_files` reads its name and its public
  address in the header of an exposure of CFHT, Hubble or JWST.
  `find_defects_many` does the same for all detectors of an exposure, and on a GPU it
  searches several of them for trails side by side.
  `link_trails` follows trails across the detectors of a camera, and `trail_light` draws
  one with gradients. `measure_crosstalk` finds the amplifiers of a camera that show copies
  of the bright stars of others, and `crosstalk_light` gives what that adds to each
  detector, for `find_defects` to flag and to model. For tools that take no mask,
  `Defects.restored` guesses the hidden pixels from the width of the stars, with an error.
  Guide: [Find Defects and Trails](../models/find-defects.md).
- Ghosts in `torchsky.experimental.defects` (experimental): `measure_ghosts` finds the discs
  of light that a camera reflects around its bright stars, and the shadows of the telescope in
  them, from a few exposures in a filter. `ghost_light` measures how bright those of each star
  are on an exposure, and how far the telescope is turned. `find_defects` takes the answer as
  `ghosts=`, flags the pixels and adds the light to `Defects.mean`.
- `QualityBit.GHOST` (128), for pixels that hold light of a ghost. They keep their weight in
  `build_weight_product`, because the light is known and can be modelled.
- `QualityBit.CROSSTALK` (64), for pixels that show light of another amplifier. It is one of
  `DEFAULT_ZERO_WEIGHT_BITS`, so `build_weight_product` gives such pixels no weight.
- `torchsky.experimental.ramps` (experimental): `find_jumps` finds cosmic rays in the ramps of
  detectors that are read many times without a reset, as those of JWST, Roman and Hubble's WFC3,
  and gives the rate of each pixel from its clean steps, with its variance. A pixel that was hit keeps the rate of
  its other steps. How many jumps are chance is read from the same exposure. `fit_ramps` fits
  the rates only, with gradients. Guide: [Find Jumps in Ramps](../models/find-jumps.md).
- `torchsky.experimental.telescopes` (experimental): `open_exposures` opens the calibrated
  exposures of any camera that has an entry in torchsky's table of instruments, all alike:
  light in MJy/sr, noise, the pixels to use, pointing, wavelength and blur. The table has
  JWST NIRCam, Hubble ACS and WFC3, Euclid, WISE, GALEX, XMM-Newton and ZTF. Another camera
  needs a few lines in a table of your own, and no code. `blur_files` names the public blur
  tables that they need. In their place you can give a function that measures the blur of
  each exposure from its stars, which `StarField.of` finds on it. Guides: [Open Real
  Exposures](../models/records.md#open-real-exposures), [Add an
  Instrument](../models/records.md#add-an-instrument).
- `torchsky.experimental.optics` (experimental): `Optics` describes the mirror of a telescope
  in space, and `measure_psf(start=)` takes it. The stars then only tell the errors of the
  optics and what these do not explain, so ten stars are enough, and fluxes count the light
  in faint wings. `start` also takes a table that changes over the detector. Guide: [Few
  Stars, From Space](../models/measure-psf.md#few-stars-from-space).
- `StarField(wavelength=)` takes the mean wavelength of the light of each star, and
  `MeasuredPSF.response_of(wavelength)` gives the blur for a source of another colour, such
  as a galaxy whose shape is measured. Without `Optics` the change with colour starts from a
  blur whose width goes with a power of the wavelength that the stars give, so a few dozen
  stars are enough. Guide: [Measure a PSF](../models/measure-psf.md).
- `torchsky.experimental.crowded` (experimental): `measure_crowded` measures the blur where
  stars overlap. It finds the faint stars that a list lacks, fits all of them together, and
  measures the blur again without their light. Guide: [Crowded
  Fields](../models/measure-psf.md#crowded-fields).
- `torchsky.experimental.sequence` (experimental): `fit_sequence` fits planets beside a star
  whose blur changes from frame to frame, both at once, so that no light of a planet is lost
  to the star. Guide: [A Planet Beside a Star](../models/measure-psf.md#a-planet-beside-a-star).
- `Exposure(passband=, pointing_error=, gain_error=)` (experimental): the wavelength of a
  band, for `Learned`, and how far off pointing and scale may be, for `calibrate`. So neither
  needs numbers of its own for a telescope.
- `GaussianBeam.from_header` reads the restoring beam of a radio image, and
  `GaussianBeam.kernel` puts it on pixels. `Response` (experimental) takes such a beam. Guide:
  [Radio Images](../models/records.md#radio-images).
- `Sky.sum` (experimental): the light in an aperture, or in any other weighted sum over a
  sky, with an error that counts what neighbouring cells share. `Sky.draw` gives another sky
  that is as likely. Guide:
  [Measure an Aperture or a Shape](../models/learned-prior.md#measure-an-aperture-or-a-shape).
- `Response(error=...)` (experimental): the share of a source's light that a blur gets wrong.
  Fluxes, changes, detections, `calibrate` and `whiten` count it, so their errors hold for
  bright sources too. `open_exposures` states what real exposures show and how much the
  public tables change over the detector, and `measure_psf` what its stars show. Guide:
  [State the Error of a Blur](../models/records.md#state-the-error-of-a-blur).
- `Record.measure(shape=...)` (experimental) measures all light of galaxies whose shapes are
  known, with their neighbours. `Shapes.sersic` in `torchsky.experimental.shapes` makes
  Sersic profiles as sums of Gaussians, which every blur acts on exactly. `fit_galaxies` in
  `torchsky.experimental.galaxies` finds the places and shapes too, and one flux for every
  band. Guide: [Fit Galaxies](../models/records.md#fit-galaxies).
- `Record.motion` (experimental): how far a source lies from where a sky has it on one date,
  and how much brighter it is, with the errors of both. Guide:
  [Measure How Stars Move](../models/records.md#measure-how-stars-move).
- `calibrate` (experimental): `pointing_error` says how well the pointing is known, of any
  kind and not only of a FITS header. It has no default. `motion_error` lets single stars
  move by themselves.
  Values in `Exposure.doubt`, which an archive only suspects, come back where the sky or the
  other exposures explain them.
- Example `jwst_supernova.py`: a supernova in GOODS-South, found and measured in twelve
  public JWST exposures of four dates.
- `torchsky.experimental.tiles` (experimental): `Tiles` cuts a survey into the pixels of a
  HEALPix grid. Its sky can be made in parts, on any number of machines, and joins without
  gaps or doubles. `open_exposures(..., device="meta")` reads only headers, which is enough
  to find the tiles of a file. Guide: [Map a Survey in
  Tiles](../models/records.md#map-a-survey-in-tiles).
- `Record.detect(..., beside=True)` (experimental) lists only the sources that the light
  needs, all solved together, and `background="own"` gives each a level of its own.
  `Record.measure(..., about=sky)` measures sources about a sky that has them, so the light
  that a point takes of a galaxy does not depend on which pixels saw it.

### Changed

- `coadd`, `coadd_image_plane`, `coadd_healpix`, `resample`, `blot`, `match_sky`,
  `detect_outliers` and `aperture_uncertainty` take the exposures of
  `torchsky.experimental.record` as they are, with their inverse variance as weight.
- `Record.detect` (experimental) judges a source by how rarely a sky without it shows as
  much light. With few photons, as in X-rays, empty fields gave up to 3,800 false sources
  above a ratio of five on four million cells. They now give as many as normal noise does.
  The source's own photons do not count as noise, so faint ones are no longer lost in a
  record that was gathered about their sky. Guide: [Few
  Photons](../models/records.md#few-photons).
- `Record.measure` (experimental) counts the photons of the sources in its list where the
  record was gathered without a sky. Fluxes and errors are those of the exact fit to the
  counts. The errors of bright sources over a dark sky were up to 100 times too small.
- `Learned` (experimental) has no argument for filters. It reads their wavelengths from the
  exposures, or from `FILTERS` by the name of the band.
- `torchsky map --method field` takes no camera for granted. With
  `--field-spectral-source svo` it needs `--svo-facility` and `--svo-instrument`, which were
  those of JWST's NIRCam. `builtin` knows the bands of all cameras in the table of
  instruments. Its wavelengths for NIRCam are newer, up to 0.5% from the old ones.
- `whiten` (experimental) also takes out the noise that the values of a detector's row or
  column share, and raises the variances where neighbours share noise, so that the stated
  error of a point's light is right. One call takes detectors of different shapes. Guide:
  [Noise That Rows, Columns and Neighbours
  Share](../models/records.md#noise-that-rows-columns-and-neighbours-share).
- torchfits 1.4.1 or newer is required, for Python and in the Pixi environments. In 1.3.3
  the first reads of a process could hang when several threads made them.
- `calibrate` (experimental) gives an exposure the pointing and gain that most patches of its
  sky agree on, so a star that moved or changed does not set them, however bright it is. It
  ends where the values cost least, and keeps the mean gain of the exposures of a band at
  one. `reference=True` fits their gain to a sky that was made without them, as before.
- `calibrate` with `reject` (experimental) asks the other exposures of the call whether a
  value is wrong, not the sky alone, and judges the means over small squares too. It finds
  cosmic rays that the sky has followed and the trails of satellites, and keeps a supernova
  that the sky does not know. Use one call for each date.
- `gather` (experimental) sums an exposure in the modes of its own blur: 36 exposures of JWST
  at seven roll angles take 1.8 seconds instead of 19.5. `infer`, `Record.change` and
  `Record.detect` are two to six times faster with that many kernels.
- `Learned` (experimental) states its errors by a new network, taught by how the sky answers
  to a little more light and by exposures that it was not given. On 45 public fields that no
  training has read, the stated variance of a cell is within a factor of two in 70% of all
  cases (68% before), and for Euclid in 66% (56% before).
- `Learned` and `Around` (experimental) solve until nothing is left that would move a point
  source by more than 3% of its error. Most skies take 20 to 140 steps instead of 160, and a
  gradient through one takes a third of the memory.
- `calibrate` (experimental) takes a fifth to a third less time on processors, because it
  reads the sky between its cells in fewer steps.
- `Record.measure` (experimental) takes a quarter to an eighth of the time for a thousand
  sources close together where the exposures have several blurs, and much less memory.

### Removed

- `torchsky.map.exposure_fit`, `torchsky.experimental.exposure_fit` and
  `torchsky.experimental.scene_fit`, the two older fits of one sky to many exposures. Gather
  a [record](../models/records.md) instead: it takes any camera and needs no catalogue, and
  its fits cost the same for any number of exposures. torchsky 0.7.0 is the last version that
  has them.
- `torchsky.instrument`, which described the cameras of the exposure fit: the bits of their
  flags, their filters and their times. The table of instruments does this for all cameras.
- `calibrate` (experimental) has no `reach_arcsec`: it searches within three of the
  `pointing_error`. The distance at which values count less, `clip` of `calibrate` and
  `whiten`, is always four standard deviations, and the `wide` of `whiten` always 33 pixels.

### Fixed

- `open_exposures` (experimental) keeps the bright stars of crowded JWST fields. Where more
  than a hundredth of the values saturate early, it took photons to add far too much noise,
  and left out every value well above the sky.
- Maps, records and scenes take headers with more than two axes, such as those of radio
  images with a frequency and a Stokes parameter, and use their sky axes. `WCS` refuses a
  wrong number of coordinates; two for a header of four axes gave wrong positions in silence.
- `WCS.celestial` keeps the polynomial of `TPV` and an affine correction.
- `Record.measure` (experimental) with one level for each part of the field, its default, let
  the light of a bright source just outside a part into this level. All fluxes of the part
  were then too low, some of them below zero.
- `Response` (experimental) refuses tables that sum to nothing, which it cannot scale, and
  says how to give the dirty beam of an interferometer.
- `whiten` (experimental) takes a pointing that only goes from pixels to the sky.
- `plan` puts an image in galactic or ecliptic coordinates on a grid around it. It took its
  outline for one in ICRS, so the grid was elsewhere, or an error said that the image
  crosses the horizon. Only the default projection and frame were concerned.
- `Record.change` (experimental) solves for what the sky misses in both records. An error
  of this sky passed for a change beside every source above about 1,000 times the noise.
- `Record.detect` (experimental) counted a source twice when it lay in the middle between
  two cells of equal value.
- `Record.detect` and `Record.measure` (experimental) could end in an error of LAPACK where
  many sources lie outside the data. Such sources are left out of the solve now.
- `Record.measure`, `Record.detect` and `Record.motion` (experimental) allow for the blur
  that sharing values between cells adds. A source that the sky of the record does not hold
  had 2% too little light where the blur is 2.2 cells wide, as in Euclid's visible camera on
  cells of 0.067 arcsec, and its shift was 7% too short. With three cells it was 0.8% and 2%.
- `Record.motion` (experimental) counts all cells of a source alike, and only its errors
  hold the photon noise. Weights that fell in the middle of a bright star held it back: its
  shift came out 4% too short where the sky had its shape a little wrong.
- `calibrate` (experimental) lets only light that stands out of the noise of an exposure say
  where it points and how bright it is. Before, noise that the sky had taken from the
  exposures had a vote as well. With `Positive` skies, which hold it, the scales of three
  exposures of JWST and of Hubble moved by 2 to 7% in every round, an exposure in a nearly
  empty field stayed 0.25 arcsec off, and the errors were up to three times too small. Skies
  of `Learned` hold hardly any noise, and their results stay the same.
- `whiten` (experimental) allows for the noise that a sky follows in its own exposures. The
  variances it stated were 8 to 28% too small for two or three of them. A side of 65, 129 or
  another multiple of 64 pixels and one more no longer ends in an error.

### Changed

- The example `applications/catalogue_photoz.py` reads the observation releases that
  xmatcher 0.8.0 writes (`xmatch.observations.release.v2`). It refuses older ones: publish
  them again with xmatcher 0.8.0.

### Security

- The run-time C kernels (`TORCHSKY_NATIVE=1`) no longer load a shared object that
  another user could have put in their cache. The default cache lies under the system
  temporary directory, and any file found there was loaded, so on a shared host another
  user could run code in the process. The cache must now be a directory of the current
  user's (narrowed to its owner if group or others may write it), and a cached kernel a
  regular file of theirs that no one else may write. Otherwise the kernel is refused with a
  `RuntimeWarning` that names the file, and the torch code runs.

## [0.7.0] - 2026-12-24

### Highlights

- **Right in any unit and precision.** A review of the package removed fixed floors that
  changed images, fluxes, priors and errors for data in small units, and round-off that
  grew with image size, sky brightness or `lmax`. See [Fixed](#fixed).
- **Point sources, blends and PSFs.** Known sources are rendered at their exact position
  and integrated over the pixels. Crowded fields can be searched and fitted on native
  pixels, with PSFs that are measured from the stars and vary over the detector.
- **Backgrounds.** Sky estimators follow gradients to the edges of the image, and stars,
  blends and a shared or structured sky can be fitted together.
- **Catalogues.** Reciprocal matching with proper motions and full covariances, angular
  pair counts, blend-aware matching with an epoch per row, and photometric terms with
  automatic bins.
- **Speed.** On the CPU, image resampling is 4 to 9 times faster, forced photometry and
  deblending 10 to 30 times, and harmonic synthesis at `lmax` 500 more than 100 times.
- **Experimental.** Records of exposures, a learned prior for the sky and measured PSFs
  live in `torchsky.experimental`, whose names may still change.

The aliases that 0.6 deprecated are gone; see [Removed](#removed).

### Added

- `SphericalBox.area`, and `inclusive` in `MOC.from_polygon` to cover the whole polygon.
- `torchsky.redshift.cmb_redshift_from_heliocentric`: the redshift of a source in the rest
  frame of the CMB, in which distance-redshift relations hold.
- `torchsky.experimental.psf` (experimental): `measure_psf` measures the blur of a
  detector from the stars on one or more of its exposures and returns it as a `Response`
  for a record. The blur is finer than the pixels, may change over the detector, and comes
  with its error at stars that were left out of the fit. Listed neighbours are fitted
  along, and pairs, cosmic rays and dead pixels are left out. Guide:
  [Measure a PSF](../models/measure-psf.md).
- `torchsky.experimental.record` (experimental): a `Record` holds everything that
  a set of exposures says about the sky in a few maps per filter, so that fits,
  coadds, detections and fluxes no longer open the exposures and cost the same for
  any number of them. `gather` sums exposures of any dither, roll, blur, mask and
  weight, one at a time, and records add and subtract. `infer` turns a record and
  a prior (`Positive`, `Around` or any callable) into a `Sky`, `predict` turns a sky
  into the pixels of any exposure, and `calibrate` corrects the pointing, gain and
  background of exposures against a sky. An exposure says how much noise each unit
  of light adds, and every solve counts it from the sky. Fits of any length, and passes
  about a sky in hand, stay right beside the core of a saturated star, at the edge of the
  target, and beside pixels that weigh much less than their neighbours. `whiten` takes
  out the noise that stays on the pixels of a detector from one exposure to the next,
  such as that of a dark frame, and leaves alone what exposures do not share. Where
  exposures look at one place, it raises their variance instead. `Record.coadd`,
  `detect`, `measure`, `residual` and `change` answer the everyday questions. Guide:
  [Records](../models/records.md).
- `torchsky.experimental.learned` (experimental): `Learned` is a prior that public
  exposures have taught. `infer(gather(exposures, target), Learned())` gives the
  sky in all filters at once, with the variance of every cell, and predicts a
  filter without exposures from the others. Its two small networks come with the
  package and have the same weights for every place, scale, filter and telescope.
  Guide: [The Learned Prior](../models/learned-prior.md). The new example
  `jwst_learned_sky.py` uses it on nine JWST exposures of SMACS 0723.
- `torchsky.map.exposure_fit.fit_sky(..., checkpoint=path)` saves the main
  fit's state every 30 minutes and at its end, and a new run with the same
  file resumes from it (registration skipped, main fit continued from the
  saved step, or straight to the held-out stage). A checkpoint of other
  observations, pixel values, settings or kernel starts is refused; the file
  loads with `torch.load(weights_only=True)`. Also on
  `torchsky.experimental.exposure_fit.fit_sky_with_kernel_start`.
- `torchsky.map.exposure_fit.fit_sky` fits observations cut for several sky
  boxes: one item sky per box under one response, with one set of
  per-exposure terms shared by an exposure's cuts (the prototype's tiles).
  `SkyFit.skies` and `SkyFit.boxes` list them, `save` and `load` keep them
  all, and `predict_exposure` reads the sky of the observation's box. The sky
  product of a fit of several boxes is not available yet.
- `torchsky.map.exposure_fit` (private setting `sky_groups`, off by
  default): with `sky_groups: instrument` every instrument but the reference
  (`gauge_ref_inst`) sees the shared items through its own departures, a
  displacement and a log-flux offset per item, each under a Cauchy prior
  (`group_pos_scale`, `group_flux_scale`). A joint fit can then follow an
  instrument where it disagrees with the others (a star that moved between
  epochs, a changed flux, a calibration one instrument gets wrong) instead
  of forcing a compromise into the shared sky. The report and the end-of-fit
  log give the departures per group; saved fits keep them.
- `torchsky.map.exposure_fit` (private setting `sky_motion`, off by
  default): with `sky_motion: on` every item may move linearly in time, by a
  motion per item under a Cauchy prior (`motion_scale`), counted from the mean
  time of the reference exposures. Exposures within `motion_epoch_days` of
  the first of their epoch are rendered at the epoch's mean time. Two numbers
  per item, however many epochs the data hold; one departure per instrument
  cannot follow a star across an instrument's own epochs. Groups and motion
  combine. The report and the end-of-fit log give the motions; saved fits
  keep them. The uncertainty stage still reads the shared sky.
- `field_observation_from_exposure_file(..., with_extras=True)` returns the
  mid-exposure time in `metadata["MJD"]` (from `EXPMID`, or `EXPSTART` and
  `EXPEND`), and `load_exposures` writes it to the `TSMJD` card when the
  card is not already set.
- `torchsky.experimental.scene_fit` (experimental): one sky of points and
  Gaussians with proper motions and per-band fluxes fitted jointly to
  exposures that each bring their own projection (`AffineProjection`,
  `WCSProjection`), renderer and `NoiseModel`. `fit_fluxes` fits
  non-negative fluxes with profiled pedestals, and `flux_fisher` gives the
  exact sparse Fisher matrix by graph-coloured probing. `refine_geometry`
  slides positions, motions and shapes, and `fit_kernel` learns the PSF.
  `detect` and `prune` add and remove atoms by likelihood ratio, `collapse`
  turns an extended atom into a point when its shape does not earn the same
  threshold, and `fit_scene` runs the catalogue-free rounds to a stopping
  criterion. Rebuilt from the One Sky v7 Stage One solver, and matched to it on
  its simulated fields (same sources, positions, fluxes and final chi-square).
  `Renderer.support_radius` gives the distance beyond which an item leaves no
  light.
- `torchsky.experimental.render` (experimental): `PSFModes`, `Renderer` and
  `TiledRenderer` render Gaussian and point items through a tabulated PSF with
  zero-flux shape modes onto detector pixels, one FFT per mode whatever the
  number of items. The flux is independent of sub-pixel position to rounding,
  items outside the image leave no periodic ghost, the adjoint is exact, and
  autograd gives closed-form centre and covariance gradients. Rebuilt from the
  One Sky v7 free-form renderer.
- `torchsky.spectral_hermite`: the band operator of a Gauss–Hermite LSF with
  a Gaussian wing over each pixel's response box
  (`hermite_operator`, with `ζ` and response derivatives in
  `RESPONSE_DERIVATIVES` order), its profile's integrals (`hermite_cdf`,
  `hermite_integrals`, `hermite_repeated_integrals`) and the boxes of
  dithered pixels (`pixel_bounds`). Each entry is a closed sum over the
  B-spline's knot jumps of the profile's repeated integrals. With
  `TORCHSKY_NATIVE=1` the run-time C kernel `hermite` fills the rows on
  the CPU when no gradient is needed (to `1e-11` of the torch rows); the
  torch rows build the core on its own reach and take the wing from
  `native_operator`.
- `f99_k_derivatives(wave, r_v)` returns F99's `k(λ) = A(λ)/E(B−V)` with its
  first and second derivatives in `ln λ`, in closed form within each piece of
  the curve. A redshift fit's second-order terms in a dust screen then cost
  one evaluation instead of nested forward-mode passes through
  `f99_a_lambda` (each of whose operations on a constant goes through a
  Python meta kernel under `torch.func.jvp`); they agree with those passes
  to `1e-13`.
- `profile_scan(..., return_variances=True)` returns the diagonal of `A⁻¹`
  at every lag (`ScanResult.variances`, `[B, L, K, M]`): each coefficient's
  variance at unit-weighted `χ²`. With it a sign constraint on one
  coefficient is exact: where its estimate `â` violates it, the constrained
  `χ²` is `χ² + â²/(A⁻¹)`. It costs one triangular inverse per lag.
- `native_operator(..., layout="band", response_derivatives=True)` also
  returns the first and second derivatives of every entry along `ζ`, the
  stretch of each pixel's response about its centre and the LSF's log width
  (`BandOperator.response_values`, in `RESPONSE_DERIVATIVES` order;
  `BandOperator.apply_response_derivatives`). They come from the same kernel
  moments, at about twice the cost of a build with the `ζ` derivative, and
  need a spline whose `S''` is continuous (degree 3 or more, no interior
  knot repeated more than `degree - 2` times).
- `TORCHSKY_COMPILE=1` compiles the band operator's elementwise kernels (the
  kernel moments, each piece's entry coefficients and their contraction with
  the power basis) with `torch.compile` on first use. A band build with
  response derivatives then takes about half the time on CPU; values agree
  with the eager build to `1e-11` of each matrix's scale. The kernels stay
  eager by default, when a gradient is needed, under a `torch.func` transform
  or an enclosing compilation, and after a compilation failure (reported once
  with a `RuntimeWarning`, for example when inductor finds no C++ compiler).
- `TORCHSKY_NATIVE=1` builds `native_operator`'s rows on CPU with a C kernel
  compiled at run time by the system compiler (`CC`, `cc`, `gcc` or
  `clang`), cached in `TORCHSKY_NATIVE_CACHE` (default: a per-user directory
  under the temporary directory) and called through `ctypes` on
  `torch.get_num_threads()` threads, for installs without the compiled
  extension. One pass a row forms its pieces, kernel moments, entries and
  band, with the tails and the kernel at each piece boundary shared by its
  two pieces, and writes the band layout directly. A band build with response
  derivatives of 16 BOSS-size spectra on 4 threads takes 0.25–0.38 s against
  1.5 s for the torch build (0.98 s on one thread). Values agree with the
  torch build to `1e-11` of each matrix's scale at degree 3 (`3e-10` at
  degree 4, where the C kernel is the one that matches dense quadrature).
  `BandOperator.apply` (and its `ζ` and response-derivative applies) then
  runs on the same library for float64 on CPU: it reads the coefficients
  through their strides and writes the result in its own layout, with the
  torch apply's sums in the same order, so its padding, grouping and
  per-slot passes go. With both, the refinement of 8 BOSS-size spectra in
  `uspm` takes 81–87 s instead of 116 s, with identical iterations and
  results. The torch code still runs by
  default, on other devices, when a gradient is needed, under `torch.func`
  transforms and after a build failure (reported once with a
  `RuntimeWarning`).
- `torchsky.experimental`: a namespace for work under test, outside the
  stable API. `import torchsky` does not load it, nothing stable re-exports
  from it, and its names may change without a deprecation period. Its first
  module is `torchsky.experimental.exposure_fit`, the exposure-fit
  experiments developed in the private lab repository, which now lives here.
- `fit_crowded_companions` compares an independently fitted primary with
  fixed-position companion trials on native confirmation pixels. Failed
  companion fits preserve the primary and other viable trials.
- `split_background_gain` estimates how much of a sky residual repeats
  between two measurements and adjusts the gain for their mean.
- `fit_shared_response` jointly calibrates PSF modes, stellar fluxes
  and local sky templates across patches and visits. It reports linearized
  uncertainty in the calibration and each fitted scene.
- `profile_crowded_field` can fit visit-dependent flux modes jointly with
  constant neighbours, sky templates and correlated noise. The optional
  covariance includes both baseline fluxes and variability coefficients.
  `fit_crowded_field` optionally searches for stars with a common temporal
  basis and fits each star's variability during centroid refinement.
  Discovery rejects negative predicted flux at observed visits by default.
- Neural ePSFs can fit detector-specific trends in selected conditioning
  variables and integrate rectangular pixel grids with separate axis
  contractions. Both features retain the common core and wing flux scale.
- Crowded-field discovery and fixed-position photometry can account for
  the same unresolved stellar light across dithered exposures, including
  additional correlations learned from calibration residuals. Fixed
  profiles can return the conditional flux covariance after sky fitting.
- Iterative stellar fits can update neighbours while holding sky fixed
  between chosen passes, estimate sky on robustly weighted residuals and
  return star-subtracted pixels for background learning.
- Learn shared background templates from batches of calibration patches
  with optional matched-filter removal of bright stars. The modes feed
  the native crowded-field fitter directly.
- Crowded-field detection and photometry can profile structured background
  templates across native exposures together with per-visit offsets and
  blended stellar fluxes.
- Joint scene and background profiling fits overlapping sources and
  shared sky terms from the same pixels. It propagates common background
  uncertainty into correlations between the fitted sources.
- Batched stellar flux fits propagate the covariance of an independently
  measured sky plane. Optional profile modes fit local shifts and shape
  errors while preserving stamp flux. Huber weighting can reduce the
  influence of unusually large pixel residuals.
- Batched local sky planes for masked calibration-star cutouts, with
  inverse-variance weighting, outlier clipping, and coefficient covariance.
- Empirical neural PSFs can start from a calibration mass grid and learn
  scaled corrections to the core and faint wings with `reference_mass_yx`.
- A pixel-integrated Cauchy response for extended power-law PSF wings,
  including finite-aperture flux loss and gradients in scale and position.
- Native-pixel surface-brightness fluctuation likelihood for small patches
  with shared unresolved stars across masked dithers, exposure-specific
  PSFs and gradients in the PSF and fluctuation flux.
- Exposure and wavelength quadrature for source-conditioned native PSFs,
  with field dependence evaluated along each source trajectory.
- Response ensembles for crowded-field discovery and photometry using a
  shared scene and mean profiled pixel loss across plausible native PSFs.
- Native pixel integration for rotated elliptical Gaussians and shared
  Gaussian mixture templates with continuous source-position deformation.
- Data-only neural ePSFs with exact spline-pixel integration, detector
  coordinates and optional external conditioning. An optional coarse wing
  grid learns a wider response alongside the finely sampled core. Mosaic
  fits can share focal-plane shape modes with shrinkable detector offsets
  and start from a calibrated Gaussian core width.
- Opt-in split, merge and removal proposals for native-pixel crowding,
  including the discovery passes of joint spline calibration.
- Bilinear detector-position spline ePSFs for native-pixel crowded-field
  calibration and rendering, and interpolation between monochromatic native
  response calibrations before wavelength integration.
- Stationary initialization and optional corner-mass regularization for
  crowded-field bilinear spline ePSF calibration.
- Exposure-level ePSF adaptation from disjoint native calibration stamps,
  with shared pointing correction, profiled flux scale and optional shape fit.
- Conservative integration of sampled optical PSFs into physical pixels,
  with a throughput-preserving hybrid shape correction.
- Differentiable conditional CCD charge transfer with trap occupancy,
  overscan and charge accounting, and finite source responses evaluated
  against a complete scene.
- Differentiable, conservative brighter-fatter reference for time-resolved
  CCD collection and an opt-in preceding-frame context for learned detector
  residuals.
- Native-pixel crowded-field discovery and shared spline ePSF calibration
  across dithered exposures, with continuous centroid refinement. The PSF
  operators include explicit wavelength and shutter quadrature and local
  Gaussian diagnostics for flux and other science measurements.
- Experimental node-resolved chromatic PSFs in `fit_sky`, with optional
  source-position weighting of detector-corner kernels and monochromatic
  kernel readouts.
- Differentiable monochromatic pupil propagation with optical path errors,
  off-axis sources, complex focal-plane masks, and Lyot stops.
- Differentiable angular-spectrum propagation with exact scalar Helmholtz
  phase at each sampled spatial frequency and evanescent decay.
- `torchsky.catalogs` clustering: `angular_pair_counts` (exact weighted pair
  counts in angular annuli from the zone index, per region pair, differentiable
  in the weights), `angular_cross_correlation` (Davis-Peebles, randoms of the
  second sample), `angular_auto_correlation` (Landy-Szalay), exact
  leave-one-region-out jackknife, and `clustering_redshift`
  (`w_ur / sqrt(dz w_rr)` on reference slices; angular scales only, so no
  fiducial cosmology). Sample labels split the counts in one pass over the
  pairs, so `clustering_redshift(unknown_label=...)` measures tomographic bins
  that share randoms and references, with a joint jackknife covariance.
  Guide: `docs/catalogs/clustering.md`.
- `torchsky.spectral_operator`: the exact operator from a B-spline spectrum
  in `u = ln λ` to observed pixels at any rapidity, integrating the Gaussian
  line-spread function and the pixel boxcar in closed form, with its
  rapidity derivative, sparse and banded layouts, and their adjoints.
  Guide: `docs/spectra/spectral-axes.md`.
- `torchsky.redshift_scan`: float64 FFT profile-likelihood scan of a linear
  template model over integer shifts, with its brute-force oracle and
  sub-lag minima. Guide: `docs/spectra/kinematics.md`.
- `python -m torchsky.guide` prints a one-page guide that matches the
  installed version. Its WCS, catalogue matching, HEALPix and PSF examples
  run in the test suite against astropy WCS, brute-force matching and
  injected stars. Existing imports, defaults and units are unchanged.
- `torchsky.psf.fit_star` fits flux, background, centroid and optionally
  the width of one star with the existing pixel-integrated Gaussian
  response, and returns marginal uncertainties from the inverse Fisher
  matrix. `torchsky.psf` also re-exports the native-pixel stamp and
  profile API from `torchsky.map.operators.epsf`.
- Torch-native spectral response plans for conservative rebinning, point
  interpolation, and banded line-spread functions, with adjoints, support,
  flags, and matrix-free covariance. Spectrum and cube methods use these
  plans to preserve coverage and uncertainty through physical regridding.
- Spectral window measurements, radio moments and brightness conversion,
  Stokes and restoring-beam metadata, detector extraction and weighted
  spectral fitting, and byte-bounded dense and ragged survey batches.
- Chunked native template search and bounded Gaussian line and tied multiplet
  refinement with response folding and TorchRegress objectives.
- TorchFITS-backed SPHEREx exposure and Gaia spectral adapters. The Gaia
  coefficient adapter uses release-specific TorchGaiaXP calibrations. Robust
  fitting is available through the TorchRegress fitting extra.
- Sparse SPHEREx point-source observation operators combine a calibrated
  spectral response with native ePSF sampling and use the same quadrature
  operator as continuous sky models.
- Spectral WCS discovery preserves FITS velocity conventions, alternate
  axes, declared rest coordinates and reference frames. Calibrated channel
  edges use the pixel boundary transform, including tabular grids.
- `torchsky.map.exposure_fit` (experimental): `ProductSolver`, passed as
  `SkyFit.product(..., solver=)`, selects how the normal equations of the sky
  product are solved. `ProductSolver.for_real_data()` holds the settings that
  converged on real multi-filter fields: a Fourier preconditioner per filter,
  double-precision solver vectors and background blocks, an orthonormal
  background basis, optional restriction of the solve to band images on a
  coarser grid, operator checks, and a convergence test. `SkyProduct` gains
  `converged` and `change_sigma`; a Gauss-Newton step that does not converge
  is no longer applied when the solver has an acceptance tolerance. The
  default solver and its numbers are unchanged.
- `split_halves` divides the training exposures into two halves with equal
  numbers per filter for the half test, and `half_difference` now also
  reports the pulls in empty sky and on sources and fits what two fits
  disagree on in common (flux scale, shift, width), with the calibration term
  that the source-to-source spread implies.
- `torchsky.map.exposure_fit`: the coarse registration can take one visit as
  its reference (private setting `coarse_reg_reference="visit"`), for a field
  of one instrument observed in several visits whose header positions differ.
  Two optional header cards are read: `TSVISIT` (exposures that share a
  pointing error) and `TSSHIFTX`, `TSSHIFTY` (a known correction in arcsec
  added to the header positions before anything is fitted).
- `torchsky.experimental.exposure_fit` (experimental, not re-exported
  and without a deprecation period): `fit_response_to_sky`,
  `fit_sky_with_kernel_start`, `compress_items`, `response_summary` and
  `internal_settings`, for the cross-instrument test, a kernel started from
  point-source images, and a compression of the item description, all under
  test on real data. The public names of the package are unchanged.
- `torchsky.spectral_operator` (experimental): a native per-pixel spectral
  operator on a B-spline in `u = ln(λ/Å)`. `knot_vector` builds a clamped
  knot vector from wavelength windows with target spacings in km/s, with
  neighbouring intervals bounded by `max_ratio`. `bspline_basis` and
  `evaluate_spline` give the sparse local basis and its exact derivatives,
  differentiable in the coefficients and in `u`; NaN coordinates raise under
  every out-of-domain policy. `pixel_response` describes a Gaussian LSF
  convolved with the pixel boxcar, truncated at `n_sigma = 6` and
  renormalised, with an optional pixel mask for ragged batches.
  `native_operator` returns the sparse operator `W` (`m = W c`, with `apply`
  and `adjoint`) for a spline shifted by the rapidity: closed-form on spans
  at least σ/4 long and six-node Gauss–Legendre on shorter ones, accurate
  to about 1e-11 for any σ ≥ 0 and knots finer than the pixels, one entry per
  pixel and basis function under the support. Its `covered` flag marks pixels
  whose support lies inside the knot domain under `outside="zero"`.
  `native_model` builds and applies it, differentiably in the coefficients,
  the rapidity and σ. `kernel_quadrature` and `apply_response` integrate other
  inputs that are smooth on σ-wide panels. `sigma_u_from_wdisp` converts SDSS
  `WDISP`. Coordinates must be float64, so MPS is not supported.
- `torchsky.redshift_scan` (experimental): `profile_scan` computes the profile
  `χ²` of a linear model `Σ a_km G_m(u) T_k(u − l Δu)` at every integer lag
  on a uniform `ln λ` grid. The normal equations come from zero-padded real
  FFT correlations for all lags at once, in float64, and `χ²` is evaluated
  about a reference fit (`"best-constant"`, `"per-lag"` or given
  coefficients) with batched Cholesky. Every lag scores the same pixels
  (`outside="raise"` or `"drop"`). A normal matrix that is not positive
  definite beyond its FFT round-off bound is refused unless `ridge > 0`, with
  `NotPositiveDefiniteError` (a `ValueError` carrying the failing lags).
  `direct_chi2` is the brute-force oracle; `local_minima` and
  `parabolic_minimum` find and refine minima. Only the `M·K` distinct
  correlations are computed, and the normal matrices are assembled, certified
  and factored in lag blocks (about 64 MiB each), so memory no longer grows
  as `lags × P²`. Forward substitution gives `χ²`; back-substitution runs only
  where coefficients are needed. A 16-template, 31k-lag scan takes about
  1.2 GB instead of 6.7 GB, with `χ²` equal to round-off.
- `native_operator(..., return_derivative=True)` also returns `∂m/∂ζ` from the
  same kernel moments (`NativeOperator.zeta_derivative`,
  `apply_zeta_derivative`), so a refinement step needs one build, not two.
- `native_operator(..., layout="band", max_width=None)` returns a
  `BandOperator`: the same values as the default COO layout (bitwise in
  float64; the default is unchanged), stored as `values [R, w]` with an int32
  `start` and `width` per row, `w` being the widest row of the call. Pure
  torch, so it runs under `TORCHSKY_DISABLE_CPP=1`. `apply` and
  `apply_zeta_derivative` gather each row's window; `adjoint(y, per_group=False,
  method="auto")` runs on the band without a transpose: a per-column
  `index_add_` (order-free where a spectrum's starts strictly increase, the
  build-time `strictly_increasing` flag), an output-stationary gather over each
  column's row range (deterministic everywhere, also where starts step back),
  or a flat `scatter` reference. Both are differentiable in their input and in
  the values, including through the checkpointed build. `to_csr()` returns the
  CSR of the COO layout (bitwise-equal products on CPU), `to_csr(padded=True)`
  a `w`-per-row view, and `keep_rows` drops unmodelled pixels. `max_width`
  refuses wider rows instead of clipping the LSF, `N_c ≥ 2³¹` is refused, and
  `band_width_bound(knots, response, *, zeta_total=None, degree=3)` counts each
  row's entries before building: exactly at a given `ζ`, and without `ζ` as a
  bound for every `ζ` (`⌊(Δ + 2nσ)/h⌋ + p + 2` for simple knots, plus the
  multiplicity of repeated interior knots), attained at WDISP 1.6–2.1 px.
  Non-finite inputs differ from the COO layout in one place: `apply` multiplies
  each row's padding slots (zero values) by the coefficients there, so a
  non-finite coefficient inside a row's window but outside its entries
  propagates; `adjoint` ignores pixels without entries (masked rows), as COO
  does.
  On 8 / 32 / 128 real BOSS coadds (47k coefficients, 4 CPU threads on a
  loaded host) `w` was 66 / 73 / 87, equal to the bound; a float32 band takes
  1.26–1.65 MB per coadd (`4w + 8` bytes per pixel) against 3.4–3.5 MB for
  CSR plus its transpose. The one-column band adjoint (13 / 87 / 196 ms) is
  slower than a cached transpose (1.6 / 8 / 24 ms) but needs no 0.15 / 0.8 /
  1.9 s transpose build, so the transpose pays off only after about 10–13
  adjoints per build; with 16 columns it pays off at once.
- `render_gaussian_items` and `GaussianItemScene` (experimental) accept
  `pixel_integration="quadrature"`: each fine-grid pixel's cell integral is
  evaluated with 4x4 Gauss-Legendre nodes instead of the 1/12 pixel^2
  covariance term, within 2e-4 of the peak down to a width of 0.35 pixels and
  5e-6 at 0.5 pixels, where the covariance term is off by about 2%. Items on
  coarser pyramid levels keep the covariance term. `True`/`"variance"` stays
  the default and `False`/`"none"` point-samples.
- `torchsky.catalogs.match_reciprocal_astrometric` and `ReciprocalMatchResult`:
  pairs that are each other's nearest in Mahalanobis distance within the
  astrometric gate, with no fitted model. Epochs (per-row right epochs
  included), the candidate search (no admitted pair is missed) and the pair
  metric are those of `associate`; an error scale on the right catalogue and
  a systematic floor are optional. Each match reports its separation, `d^2`
  and the next smallest `d^2` of its left row; each row reports how many
  pairs it has within the gate. Equal `d^2` goes to the lowest row index.
- `torchsky.catalogs.sanitize_covariance`, `CovarianceSanitizeReport` and
  `Astrometry.from_gaia_sanitized`: repair archive covariances that are not
  symmetric, not positive definite or incomplete, and count every repair.
  A position block with missing or non-positive variances takes a stated
  fallback (or the call raises); one that is not positive definite has its
  eigenvalues clipped from below at a small positive value; proper motion,
  parallax and radial velocity blocks that are broken are dropped, keeping
  the largest valid leading block. Valid rows are returned unchanged.
- `Astrometry.from_gaia(astrometric_params=..., radial_velocity_error=...)`:
  two-, five- and six-parameter solutions (also given as Gaia's
  `astrometric_params_solved` codes 3, 31 and 95; the six-parameter
  pseudocolour is marginalised out) and the radial velocity error.
- `torchsky.catalogs.MotionPriorAccumulator`: a `MotionPrior` from a
  reference catalogue read in batches, with `merge` and a sparse
  `state_dict` for checkpoints and parallel reductions. It gives the
  `MotionPrior.from_reference` of the whole catalogue.
- `associate(blends="pairs")` accepts per-row right epochs: each hypothesis
  is evaluated at its right row's epoch, and a pair of left rows is a blend
  candidate when it is within `blend_radius_arcsec` at that epoch.
  `blend_rate=` holds the blend rate at a given value instead of fitting it;
  `blend_rate=0` gives the model without blends.
- `torchsky.wcs.closest_approach`: the smallest and largest separation of
  sources with proper motion from fixed positions over a window of epochs, and
  the epoch of the smallest. It is exact, batched and differentiable.
- `torchsky.wcs.apply_annual_parallax`: barycentric positions as seen from the
  Earth at each epoch, with the ERFA `epv00` ephemeris. It agrees with ERFA's
  `pmpx` to 1e-8 arcsec.
- `HistogramRatio.from_values` chooses the bins of a photometric term, so that
  they hold every finite value or every colour a pair can have.

### Changed

- The tests run on PyTorch 2.16. The supported range stays `torch>=2.13`.
- Images are resampled by a native kernel on the CPU when no gradient is needed, 4 to 9
  times as fast as before for images of 64 to 2,048 pixels on a side. A Lanczos-3 coadd of
  four 2048 x 2048 images takes 3.2 s instead of 16 s, and a bilinear one 2.3 s instead
  of 3.4 s.
- Harmonic transforms of plate carrée maps and sums at single points run on the native
  kernels on the CPU, and sum all orders at once elsewhere. At `lmax` 500, `synthesize`
  goes from 11.7 s to 0.08 s, and `alm2lonlat` at 110 points and `lmax` 2,500 from 30 s to
  0.4 s. Spin transforms on a GPU no longer hold the basis in memory when it is large.
- `rotate_alm` costs `lmax**3` instead of `lmax**4`: 0.1 s at `lmax` 300 and 2 s at 767
  for two fields on one core.
- `synthetic_photometry` integrates spectra that share a wavelength grid at once when they
  have different masks: 0.05 s instead of 0.8 s for 500 spectra of 4,000 pixels.
- `convolve_log_lambda` sizes its kernel from the width, unless `kernel_radius` is given.
- Forced photometry and deblending are faster. Forced photometry of 25, 100 and 400
  isolated stars goes from 0.23, 2.2 and 6.0 s to 0.02, 0.07 and 0.3 s, and a parametric
  deblending fit from 2.4 to 0.1 s. A blend of 583 stars in two bands takes 2.4 s and less
  than 500 MB.
- `fit_morphology_spectrum_deblending` runs up to 200 iterations and stops at a relative
  change of 1e-5 (before: 50 and 1e-8). `step_size` is the size of the first step as a
  fraction of the peak. `fit_forced_photometry` allows 1,000 iterations of the
  non-negative solver, and its rank tolerances apply to the matrix scaled to a unit
  diagonal. Its result has a new field, `modelled_pixels`.
- The default sky mesh of a 4096 x 4096 image takes 1.1 s instead of 1.7 s, and 1.1 s
  instead of 3.0 s with a mask. A polynomial of degree 3 on 2048 x 2048 takes half the time.
- The run-time C kernels (`TORCHSKY_NATIVE=1`) use the CPU's vector
  instructions. The Gauss–Hermite rows evaluate a row's knots together, with
  their own exponential and normal tail (3e-16 relative), and take 2.5 to 3.4
  times less time; values agree with the earlier kernel to 2e-12 of the
  operator's largest entry. The band product interleaves the copies'
  coefficients and takes 1.5 to 2.6 times less time, with the same values to the
  last bit. One cached library holds the AVX-512, AVX2 and SSE2 builds, and the
  loader picks the CPU's.
- `native_operator` keeps a knot vector's breakpoints, the span starting at
  each and every span's power basis while the knot tensor lives and is not
  modified in place, instead of forming them at every build: an operator
  rebuilt at each step of a fit forms them once. The run-time band kernel
  takes the kernel at each piece boundary from the tail integrals it has
  already evaluated there, and splits a build's rows over the threads by
  their work, so one spectrum's rows reach every thread. A band build with
  response derivatives of one BOSS-size spectrum takes 47 ms instead of 66
  on one thread and 30 instead of 40 on four; values agree with the torch
  build as before.
- `native_operator` forms each piece's entries for every output (the weight,
  the `ζ` derivative and the response derivatives) from one set of
  coefficients in its span's power basis, accumulated output by output and
  placed in the band with one scatter. The `ζ` derivative is the response's
  first row and is no longer computed twice. A band build with response
  derivatives takes about 18% less time; values agree to `3e-13` relative.
- numpy 2.0 is the minimum (`numpy>=2.0`). The old `numpy>=1.20` floor was
  wrong: the bandpass integration calls `np.trapezoid`, which numpy 1.x lacks,
  and numpy 1.x has no Python 3.12 wheels before 1.26.
- `f99_a_lambda` with a single `R_V` forms the F99 knots and spline system
  once for every wavelength instead of once per wavelength: 4.4× faster at
  750k wavelengths, values and derivatives unchanged.
- `torchsky.map.exposure_fit`: an exposure that the coarse registration
  cannot place now stops the fit with an error that names it (private setting
  `coarse_reg_refused="error"`, the default). It used to stay in the fit at
  its header position, which puts every source on the sky twice. `"visit"`
  gives an exposure whose correlation could not decide the median shift of
  its visit, and still stops for a peak at the search boundary; `"keep"` is
  the earlier behaviour.
- `MotionPrior.from_reference` accumulates its moments with pairwise updates
  (the same numbers to rounding, without the cancellation of raw sums under a
  large mean proper motion) and needs `min_count` of at least 2.

### Removed

- The `zero_mean` argument of `convolve_log_lambda`, which had no effect.
- The `index_nside` argument of `build_source_groups`, `fit_forced_photometry`,
  `fit_parametric_deblending` and `fit_morphology_spectrum_deblending`. Blends are found
  in pixel coordinates, without a sky index.
- The aliases that 0.6 deprecated:
  - the modules `torchsky.map.field.native_response`,
    `torchsky.map.field.native_integrated_read`,
    `torchsky.map.field.joint_native_likelihood` and
    `torchsky.map.operators.magnification`;
  - `torchsky.map.field.NativeIntegratedReadLikelihood` and
    `bind_native_integrated_read_likelihood`;
  - the lensing names on `torchsky.map.operators` (`ConvergenceMagnification`,
    `MagnificationResidual`, `magnification_bias`, `magnify_flux`,
    `scale_source_sizes`).

  Use `source_quadrature`, `source_quadrature_read`,
  `shared_nuisance_likelihood` and `torchsky.map.operators.lensing`.
- `torchsky.map.field.core` no longer re-exports the helper layer
  (`estimate_field_domain`, the strainer-trunk checkpoint functions and the
  private helpers). Import them from `torchsky.map.field`.
- The `test` and `examples` extras no longer list `pandas`, and the `test`
  extra no longer lists `requests`; nothing in torchsky imports them.
- Fallbacks for PyTorch and Python versions below the supported floor
  (`torch.func`, `torch.OutOfMemoryError` and the `torch.mps` RNG and memory
  helpers are used directly), and two stray FITS files under `tests/data/`.

### Fixed

- Float32 images are sampled at the exact positions. Positions used to be rounded to
  float32, up to 0.001 pixel in an image 20,000 pixels wide. This still holds for bilinear
  and bicubic sampling with gradients or on a GPU, which use `grid_sample`.
- The sky estimators (`MeshSkyEstimator`, `PolynomialSkyModel`, `CrossExposureSkyCorrector`,
  `fit_background_plane`) follow a gradient exactly, up to the edges of the image. Mesh
  cells divide the image evenly and their values sit at their true centres; the fits
  weigh pixels about the fitted surface instead of a constant. On a tilted sky with unit
  noise, the error of the default mesh falls from 2.5 to 4 (r.m.s.) to 0.009. Images with
  `NaN` pixels no longer spoil the self-mask, and medians of an even count are the mean
  of the two middle values.
- Coadds are the same in any unit. Floors such as `1e-8` or `1e-12` on weights, variances,
  scales and pixel areas changed the image, its uncertainty or its outlier mask once the
  data were in small units: from about 1e-9 for noise, as for spectra or images in
  erg/s/cm²/Å.
  Below about 1e-19 (1e-20 for noise, as for spectra in W/m²/Hz), where float32 cannot
  hold an inverse variance, a coadd was blank. Such maps are now returned in float64.
- `drizzle_point` counts a drop once when its centre lies on the edge between two tiles.
  Each tile added it before, so a coadd in tiles had twice the weight along such edges.
- `drizzle_gaussian`, `drizzle_lanczos2` and `drizzle_lanczos3` spread a source pixel over
  `pixfrac` source pixels, as STScI `drizzle` does, not over `pixfrac` target pixels.
  Their shares sum to one, so a small drop is no longer lost between pixel centres.
- `nearest`, `drizzle_point` and `splat_point` round a position half-way between two pixels
  up. They rounded to even, so a shift of half a pixel used every other pixel twice and
  skipped the rest.
- Fits with an unknown sky keep their precision in float32 when the sky is bright. In an
  image of 1000 x 1000 pixels with a sky 100 times brighter than the noise,
  `ProfiledNuisancePrecision` was wrong by 12 % of the information of a template, and is
  now right to 3e-7. The same holds for `CalibratedNuisancePrecision`,
  `LowRankCovariance` and `profile_native_star`.
- `ProfiledNuisancePrecision` profiles every mode, whatever its unit and the noise of the
  exposure it belongs to. A tilt in small units next to a constant was dropped without
  notice, which left its uncertainty out of the result. `fit_linear_query` and
  `profile_native_star` no longer report parameters in very different units as
  degenerate. An explicit rank tolerance works as before.
- `fit_linear_query` works in float32 behind a profiled sky. It mostly failed there with
  "not symmetric within floating-point roundoff".
- `NestedKernelPSF` renders a crop of a detector like the whole when pixel centres are at
  half-integers. The coarse levels moved by a pixel between crops, a change of up to 2 %
  of the peak.
- Pixel areas are right below 2 milliarcseconds, where a floor replaced them.
- Surface-brightness weights of a coadd use the ratio of the pixel areas at the source
  pixel.
- Harmonic sums do not lose the regions towards the poles at high degrees. The first term
  of the recurrence left the range of floating point, so `alm2lonlat`, the plate carrée
  transforms and spin 3 returned zeros or wrong values there: above `lmax` 2,000 in double
  precision, and above 250 in single precision, where an `lmax` of 500 gave errors as large
  as half the map.
- `alm2lonlat_spin` counts all orders of the coefficients. Those above zero had half
  their light, so polarization at given positions disagreed with `alm2map_spin`, as did
  what is built on it: `sample_spin_alm_on_image_header_spectral`,
  `sample_healpix_spin_map_on_image_header_harmonic` and the spin-weighted solvers and
  scenes.
- `spin_convention` of `CARGeometry` and `HEALPixGeometry` means what it says. `"iau"`
  gave the U of HEALPix, which is COSMO, and `"cosmo"` that of IAU. The E and B of a round
  trip do not change, but B, and with it the TB and EB spectra of maps from elsewhere,
  change their sign. Swap the name to get the earlier numbers.
- Plate carrée transforms of spin 1 and 3 are right for orders above zero. They mixed the
  two components, and `analyze` did not invert `synthesize`.
- Spin transforms with `lmax` below the spin return zeros instead of raising.
- Pixels that hold `UNSEEN` count as zero in `map2alm`, `map2alm_spin`, `anafast` and the
  smoothing functions, and stay `UNSEEN` in a smoothed map, as in healpy. Their value of
  -1.6e30 went into the sums. `gal_cut` agrees with healpy too when `iter` is above zero,
  and keeps a ring that lies on the cut.
- `map2alm_lsq` returns the least-squares solution and stops when it has it. It always ran
  to `maxiter` for a map with structure beyond `lmax`, and after 20 iterations was 2 % away
  from the solution at `lmax = 3 * nside - 1`. A fit that took 20 iterations takes 3 to 10
  up to `lmax = 2.5 * nside`.
- `lmax` is inferred from `mmax` and the number of coefficients. `almxfl` refused every
  `mmax` above 0.
- `compat.Rotator` has the angles of healpy, `(longitude, latitude, psi)`. It read `rot` as
  zyz Euler angles, so code from healpy got another rotation: `eulertype="Y"` is the
  nearest to that, with the first and third angles reversed in sign. It takes `coord`,
  `inv` and `eulertype`, rotates directions when called, and rotates I, Q and U.
- `compat.Alm.getlm` takes `(lmax, i)` in this order and gives all pairs without `i`, as in
  healpy. `getsize` and `getlmax` are new, and `getidx` takes tensors.
- `compat.smoothalm` takes `fwhm`, `sigma` and `beam_window`, and `compat.alm2map` takes
  `fwhm` and `sigma`, like those of healpy.
- `rotate_alm` is exact at any `lmax`. Its error was 1e-6 at `lmax` 48 and grew from there.
- Known sources are rendered exactly. Stars, templates and galaxies now sit at their true
  position between pixel centres. `fit_forced_photometry` gave stars that are not centred
  on a pixel 2 to 19 % too much flux for a Gaussian PSF of sigma 2.5 to 0.8 pixels, and
  now agrees with a numerical integration to 2e-4 of the peak. The total flux of a Sérsic
  profile that is small against the pixels was wrong by as much as a factor of 300, and is
  now right to 1 %.
  Sources just outside the image contribute the part of their light that falls inside, and
  sources at a pole or across right ascension 0 are placed correctly.
- `fit_forced_photometry` and the deblending fits work in any flux unit. With fluxes of
  about 1e-17, as in erg/s/cm², non-negative fits returned zeros and separable sources
  were reported as degenerate.
- `fit_parametric_deblending` includes the errors of the fitted positions and shapes in
  the errors of the fluxes. They were those of fixed shapes, and too small by a factor of 2
  to 3 for galaxies.
- `fit_forced_photometry` and the deblending fits accept an empty catalogue in several
  bands.
- Neighbouring blends that are fitted apart no longer bias one another: they exchange
  their light until the fluxes settle. In a crowded field, the scatter of the fluxes in
  units of their errors goes from 1.06 to 1.18 down to 1.00.
- The adequacy test of a deblending fit counts only the pixels that the model covers. An
  image with a background was always reported as inadequate.
- `HistogramRatio.from_values` makes bins for features in any unit. Values that spread over
  less than 1e-9, as fluxes in erg/s/cm² do, all fell into the first bin.
- `convolve_log_lambda` broadens by the width that is asked for. The kernel stopped 8 pixels
  from its centre whatever its width, so a sigma of 10 pixels acted as 4.7, and a sigma
  below half a pixel was lost. It also shifted a spectrum by `-mean_kms`; a positive mean
  now moves it to longer wavelengths, by any fraction of a pixel.
- `sigma_R_kms` uses the exact ratio of the FWHM to sigma instead of 2.355.
- `flux_conserving_rebin` and `relativistic_doppler_shift` are exact in single precision. A
  bright line or a pixel with a huge variance changed the bins elsewhere, by 4 % in the
  flux and more in the inverse variance, and edges in small units such as metres lost the
  mask. Output edges that match the input edges to rounding no longer reach into the next
  pixel, here and in `plan_spectral_rebin`.
- `Spectrum1D.error` is infinite where the inverse variance is zero, and right for inverse
  variances below 1e-30.
- Gaussian PSFs reach 5 sigma instead of 3. The light beyond 3 sigma, 1 to 2 % of it, was
  put back into the core, which made models of point sources that much too bright there.
- `solve_linear_band_grid_cg` measures convergence against the data. With the first
  estimate at zero and faint units, it returned an empty map. `solve_linear_band_grid_lsqr`
  also stops, and reports convergence, when noisy data leave no smaller residual.
- PSF kernels may have any positive sum. One below about 1e-8 was refused or not normalised.
- `PipelineVarianceCalibration` adds no variance unless `variance_floor` is given. It added
  1e-8 in the squared units of the data, more than the noise itself for images in
  erg/s/cm²/Å.
- `estimate_map_inverse_variance` returns the inverse variance of the product as it is, in
  its precision. Values below 1e-6 were raised to 1e-6.
- The harmonic priors (`build_harmonic_cl_prior_operator`, `build_teb_cls_prior_operator`)
  give the Wiener filter of the data, checked against dense algebra. Coefficients with
  `m > 0` had twice their variance. The T/E/B prior applied its factors the wrong way round,
  so spectra with a TE, TB or EB term gave a wrong penalty and a gradient that did not match
  it; `build_harmonic_dense_prior_operator` had the same wrong penalty. The priors are
  the same in any unit: a variance of 1e-8 was added to each spectrum, more than the signal
  of a CMB map in kelvin.
- Field losses, image quality metrics and predicted uncertainties no longer change with the
  unit of the data: sums of weights, r.m.s. values and variances were raised to 1e-8 or
  1e-12.
- `registered_image_stamps` keeps the shape of the PSF. Linear interpolation widened a
  Gaussian of sigma 1.5 pixels by 4 % and lowered its peak by 7 %; Lanczos interpolation
  keeps the width to 1e-4 and the peak to 0.5 %.
- IFU cubes place wavelengths in double precision, so narrow channels no longer shift by a
  few hundredths of a channel.
- `SphericalEllipse` holds the pixels whose centre lies inside, like the other regions, and
  no longer those around it.
- `torchsky.sphere.compat` follows healpy's defaults: `map2alm` and `anafast` iterate three
  times, and `map2alm`, `alm2map` and `smoothalm` take three rows as `(T, Q, U)` or
  `(T, E, B)`. Pass `iter=0` and `pol=False` for what they did before.
- Crowded-field discovery now checks the refitted fluxes of existing
  stars before limiting trial seeds. An infeasible blend can no longer
  displace another candidate just because its residual score is higher.
- `WCS` built from the stored header of a tile-compressed image HDU (a
  binary table with `ZIMAGE = T`, as `torchfits.read_header` returns it) takes
  its image axes from `ZNAXIS`/`ZNAXISi`. It used the table's `NAXISi`, so
  `pixel_shape`, `array_shape`, `footprint`, `in_image` and `slice` saw a
  wrong image size (an HSC-SSP PDR3 calexp read as 32 x 4200 pixels instead
  of 4100 x 4100). World coordinates were not affected.
- `WCS.pixel_to_world` is correct for headers that list latitude first
  (`CTYPE1 = 'DEC--CAR'`, `CTYPE2 = 'RA---CAR'`) in the cylindrical,
  pseudo-cylindrical and all-sky projections (CAR, MER, CEA, SFL, PAR, MOL,
  AIT, ...) with a reference latitude other than zero. The rotation read
  `CRVAL1` as the longitude whatever the axis order, so positions were wrong
  by up to tens of degrees without a warning. Zenithal projections such as TAN
  were not affected.
- `WCS` with both a SIP polynomial and `cpdis1`/`cpdis2` lookup tables reads the
  tables at the same pixel as the polynomial, as astropy and the HST pipelines
  do. It read them at the pixel that the polynomial had already moved, which
  put positions in an ACS/WFC exposure off by up to 1 milliarcsecond.
- N-way association uses bounded hypothesis counts and log-domain residual
  bounds in crowded fields, preserves the no-counterpart hypothesis for a
  survey with zero completeness, and returns completeness in input order.
- `one_plus_z_from_codes` validates each row only as its own velocity kind,
  so a batch mixing km/s, redshift and beta rows no longer raises.
- `torchsky.map.exposure_fit`: the EM update of the random-effect scales
  rescales the Adam moments of the kernel codes and gains with the effects,
  so the steps after an update no longer mix moments of two scales. The item
  sky's raster cache key no longer reads two checksums per parameter back to
  the host, which made every cached render wait for the device; the sky
  optimiser marks the sky modified after each step instead, fused Adam
  included.
- `torchsky.map.exposure_fit.fit_sky`: two fits with the same seed that end
  at `steps` are equal on the CPU however fast the machine is. The learning
  rate of the first step depended on the time since the fit had started.
- A native extension that is installed but fails to load now raises a
  `RuntimeWarning` naming the import error, and `torchsky._native.load_error`
  keeps it. Torchsky used to fall back to its torch paths silently, so a
  broken build (for example one linked by a host compiler against a newer
  glibc than a conda or Pixi Python runs on: `GLIBC_2.35 not found`) went
  unnoticed and ran slower. A tree without a native build and
  `TORCHSKY_DISABLE_CPP=1` stay silent.
- Posteriors of `associate` and `associate_many` with `exclusive=True` (the
  default), and of `blends="pairs"`, are exact where rows compete for the same
  counterparts. They came from belief propagation, which is exact only when the
  candidate graph has no cycles; two left rows that share two candidates already
  form one. In fields with about one source per search circle the posteriors of
  competing rows were off by a few per cent on average and by up to 0.4 with two
  catalogues, and by up to 0.98 with four, where the competition for one object
  was counted once per catalogue. Each group of competing rows is now summed over
  all its one-to-one assignments. Groups with more than 62 shared rows, or with
  too many assignments, keep belief propagation, which is also still used for the
  marginal likelihood that `completeness="em"` and `calibrate` maximise.
- `associate_many(exclusive=True)` no longer raises "exclusive association did
  not converge" in ordinary crowded fields. With several secondary catalogues
  Anderson acceleration alone could cycle forever; damped updates now alternate
  with it.
- The best-first enumeration of `associate_many` (primaries with more than
  `budget` combinations) no longer evaluates every hypothesis again at each check
  of the remaining mass, so its cost no longer grows as the square of their number.
- Fitzpatrick (1999) extinction (`fitzpatrick99`, `a_lambda(law="f99")`) no
  longer caches its spline system as a tensor per device. A first call inside
  a `torch.func` transform (nested `jvp`, say) cached a tensor of that
  transform's level, and every later call failed (`escaped?`).
- `torchsky.spectral_operator`: the derivative of the operator with respect to
  the rapidity was wrong when a pixel edge fell exactly on a knot (the side of
  a tied piece was taken from its end, not its start). Values were unaffected.
- `associate` with per-row right epochs could miss pairs of a left row that
  moves farther than `max_radius_arcsec` over the span of right epochs: the
  search radius capped the error gate and the motion together. The gate is
  now capped first and the motion added after, and `n_capped` counts only
  gates that reach the cap.
- `WCS` reads the reference point of `SFL` and `HPX` headers in `PV1_1` and `PV1_2`, and
  `PV1_0`, which puts the origin of the plane there, in every projection. `SFL` ignored a
  reference latitude other than `CRVAL2`, `HPX` took the two values for its `H` and `K`, and
  `PV1_0` had no effect elsewhere.
- Declinations next to a celestial pole keep their precision in float32, which is what
  `WCS.pixel_to_world` uses on MPS. They were up to an arcminute off within an arcminute of
  the pole. Precession and altitudes no longer lose digits at the pole and the zenith.
- `CSC` headers give the positions of WCSLIB to the last digit again. Since 0.6 their
  latitudes were up to 0.03 mas away.
- Hour angles and altitudes are right on a day that ends in a leap second. UT1 ran up to a
  second behind by the end of it, which is 15 arcsec on the sky.
- Images whose header lists latitude first (`CTYPE1 = 'DEC--TAN'`) can be resampled, coadded,
  projected to HEALPix, modelled and measured together with others. Coadds with them were
  empty without a warning, and footprints failed. `WCS` itself still returns the world axes
  in the order of the header, while `Target.wcs` and the `wcs` of a result list longitude
  first.
- `WCS.pixel_area_map` is right around the poles and for headers that list latitude first,
  and uses float64 for a WCS on MPS. Computing pixel areas no longer moves such a WCS to the
  CPU.
- `Astrometry` rejects a covariance whose diagonal claims a proper motion,
  parallax or radial velocity block with a missing entry in that block; such
  rows used to propagate a NaN covariance. `Astrometry.validity` marks them
  and `sanitize_covariance` repairs them. `Astrometry.from_errors`,
  `from_ellipse` and `from_gaia` reject negative errors, which they used to
  square into valid variances.
- The crossmatch queries (`match_within`, `count_within`, `match_nearest`,
  `crossmatch_sky` and the zone index under them) no longer drop pairs whose
  separation equals the radius to within float64 rounding; about half of such
  pairs were lost, on both the torch and the native path. The chord prefilter
  in front of the exact atan2 test was padded only relatively; it is now
  padded by a few ulp of 1 as well, so the atan2 test alone decides. The native
  `match_nearest` tested the chord alone, and now returns the separations of
  `match_within`.
- `cap_covering_pixels` returns every pixel whose centre lies in the cap. For a
  cap of more than about four pixel radii it could leave out pixels at its edge,
  and its time and memory grew eightfold with each further pixel of radius, which
  made `HealpixIndex.query_disc` unusably slow for a wide disc.

## [0.6.0] - 2026-11-21

### Added

- `associate(blends="pairs", blend_radius_arcsec=...)`: blend-aware
  association for low-resolution right catalogues (WISE against Gaia). A
  right row may be the blend of two left rows closer than the blend radius,
  at their flux-weighted centroid: `blend_flux` fixes each pair's flux
  ratio, otherwise it is marginalised under a uniform prior (closed form).
  Single left rows and left pairs are independent sources conditioned on
  each left row contributing at most once; the blend rate is fitted by
  maximum marginal likelihood with completeness, calibration and
  background density (the prior normaliser is a monomer-dimer partition
  function, from the same belief propagation). Posteriors are Bethe
  marginals, exact on cycle-free graphs; without pair sources the result
  equals the exclusive model. `Association.blend`
  (`torchsky.catalogs.BlendAssociation`) holds the pair hypotheses,
  their posteriors and flux fractions, per-row background probabilities
  and each right row's most probable member list. On injected blends the
  fitted error scale is no longer inflated by blended positions, and more
  true members are matched confidently. Off by default; not combined with
  photometric `terms` or per-row right epochs.

- `associate_many(terms=...)`: photometric likelihood-ratio terms in N-way
  association, one tuple of `HistogramRatio` per secondary catalogue with
  the semantics of `associate` (right magnitudes, or pair colours relative
  to the primary). Each present member's factor is multiplied by its ratio.
  The ratios are learnt by the pairwise fits, then by EM from the hypothesis
  posteriors, with `exclusive=True` and `False` and with per-row-epoch
  catalogues. The best-first bound includes each candidate's ratio, so the
  residual mass stays certified. With two catalogues the result equals
  `associate` with the same terms. `max_iter` and `tol` bound the EM.

- `associate(exclusive=True)` and `associate_many(exclusive=True)` (the new
  default): one-to-one association. A right (secondary) row is the
  counterpart of at most one primary. Posteriors are the Bethe marginals of
  that model, from belief propagation on the candidate graph with
  Anderson-accelerated message updates and implicit-function gradients. They
  are exact on cycle-free candidate graphs and reduce to the independent
  posteriors where no right row is shared. In crowded fields the independent
  model (`exclusive=False`, nway's) counts a shared right row once per left row
  that sees it, which biased completeness and error calibration. The exclusive
  model also fits the right background density (rows that are not
  counterparts, with a Gamma(3/2) prior per cell), evaluated at the right
  row. `Association.density_mas2` reports it. On CPU the message sweeps use
  a torch-free native kernel (`xmatch_segment_lse_excl`, segmented
  log-sum-exp excluding self) with the torch path as reference for other
  devices and gradients.

- `torchsky.catalogs.PartitionPlan`, `healpix29` and `margin_arcsec`:
  partition primitives for survey-scale matching without I/O. Mixed-order
  nested cells (order-29 ranges, HATS `_healpix_29`) come from explicit pixels,
  a MOC or adaptive counts. Row ownership, plan-to-plan neighbour cells and
  margin row selection are sound by construction (cap bounds with the analytic
  maximum pixel radius, through the exact zone engine). Partitioned `all`,
  `best` and `match_nearest` equal the single pass across seams and poles.
- `torchsky.catalogs.associate_many` / `NWayAssociation`: N-way association
  (nway-style). For each primary, the hypotheses are every combination of a gated
  counterpart or none per catalogue, weighted by the exact Gaussian marginal
  likelihood in the primary's tangent plane (Budavari-Szalay eq. 18 with full
  covariances), completeness and density. Primaries over `budget` hypotheses are
  enumerated best-first with a certified residual mass instead of a silent cut.
  With two catalogues it reproduces `associate` exactly.
  Catalogues with per-row epochs (2MASS dates) are gated at pair epochs and
  placed relative to the primary propagated to each candidate's epoch.
- `associate` evaluates pairs at the right row's own epoch when the right
  catalogue has per-row epochs (2MASS observation dates). The left row is
  propagated with its covariance to each candidate's epoch, and the search
  radius is widened by the left row's motion over the epoch span
  (covariance bounded at the span's end points). A single median epoch lost
  Barnard's star (10 arcsec/yr) on real Gaia x 2MASS data.
- `associate(calibrate="floor" | "scale_floor")` fits a 2x2 systematic floor
  and a scale on the right catalogue's errors by posterior-weighted maximum
  likelihood, alternated with the association. Real Gaia x CatWISE matches
  showed CatWISE errors underestimated (mean d^2 2.6-5.0 instead of 2).
  `Association.right_scale` and `floor_mas2` report the fit.
  `calibrate_by=` / `calibrate_edges=` fit the terms per bin of any per-row
  variable (magnitude, or a blending count from `count_within`), because
  blended sources in crowded fields have larger errors than isolated ones.
- `HistogramRatio(..., left_values=...)`: pair-colour likelihood ratios
  (e.g. W1 - G). Both the counterpart and background colour distributions are learnt by
  EM from the candidate pairs; this separates a blend's true counterpart from
  its neighbours. Photometric terms are now fitted by EM also with a fixed
  completeness. Calibration fits stay within physical bounds and fall back to the
  previous estimate on divergence (an overflow crashed one real field).
- `torchsky.catalogs.associate`, `HistogramRatio` and `assign_one_to_one`:
  probabilistic counterparts. The pipeline is common-epoch propagation with
  covariances, then a Mahalanobis chi^2 gate with provably sound per-row search
  radii (right rows bucketed by radius class), then Sutherland-Saunders /
  Budavari-Szalay likelihood ratios against the right catalogue's density over
  its MOC footprint, then posteriors with EM completeness, and finally exact
  one-to-one assignment (vectorised star components plus the Hungarian
  algorithm). Pair offsets and covariances are parallel-transported to the pair
  midpoint, so the metric is exact at the poles. Validated by brute-force gate
  recall (field, pole, RA wrap), chi^2 calibration of true pairs, posterior
  calibration (ECE < 0.03), completeness recovery and scipy
  `linear_sum_assignment` parity.
- `torchsky.map.exposure_fit` (experimental; moved from a research prototype
  with unchanged numerics, checked bit for bit against it): `load_exposures`
  reads JWST NIRCam and HST WFC3/IR and ACS/WFC exposure files through
  `torchfits` into `FieldObservation` objects; `fit_sky(observations,
  SkyFitConfig)` fits a sky of Gaussian items and an instrument response in
  each exposure's own pixels (no resampling); `SkyFit` (save and load) and
  `predict_exposure` (cross-fitted prediction of held-out exposures and of
  exposures that were not in the fit). `SkyFit.product(bands, ...,
  observations=...)` returns a `SkyProduct`: the sky image of one or several
  bands at a stated resolution with its standard deviation, from the
  Gauss-Newton normal operator with the response held fixed (one solve for
  all bands, a time budget, circulant or posterior-draw standard deviation);
  `half_difference` compares two products from disjoint halves of the
  exposures; `SkyFit.response.kernel`, `.throughput` and `.noise_terms` read
  out the fitted response. The standard deviation is checked on synthetic
  data only: on real JWST data the Gauss-Newton solve does not converge yet.
  `ReferenceCatalogue` is a placeholder that raises `NotImplementedError`.
- `torchsky.instrument.InstrumentDescription` and `instrument_description`
  ("NIRCAM", "WFC3_IR", "ACS_WFC"): detector names and channels, pixel scales,
  aperture, data-quality policy from the bit tables, conversion of the science
  plane to MJy/sr from header cards, extension layout.
- `torchsky.catalogs.Astrometry`, `MotionPrior` and `propagate_astrometry`:
  per-row 6x6 astrometric covariances (position, proper motion, parallax,
  radial velocity; local east/north basis), built from Gaia archive columns,
  error ellipses or plain errors, validated fail-closed (unmeasured blocks are
  NaN, never zero). `propagate_astrometry` returns positions and the target-epoch
  position covariance `J C J^T` with the exact motion Jacobians, routed per
  row. `MotionPrior.from_reference` turns a reference catalogue's proper
  motions (for example Gaia) into a per-HEALPix-cell prior, with explicit
  parent-cell pooling below `min_count` stars, for rows without proper
  motion. `Catalog(astrometry=...)` carries the covariance through `to` and `take`.
- `CatalogState.propagate` / `Catalog.propagate` and `CatalogState.motion_level`:
  per-row propagation with the richest measured motion. Full space motion
  needs proper motion, parallax > 0 and radial velocity; otherwise linear
  proper motion (parallax ignored, never imputed); otherwise an explicit
  prior mean.
- `torchsky.catalogs.SkyIndex`, `match_within`, `match_nearest` and
  `count_within`: an exact, reusable sky index with the queries of astropy
  `search_around_sky` / `match_to_catalog_sky` and scipy `cKDTree`
  (`query_ball_point`, `query(k, distance_upper_bound)`,
  `return_length=True`). `match_nearest` returns the exact `k` nearest
  neighbours with or without a radius cap (doubling search radii, so crowded
  fields resolve early and sparse targets still find a distant catalogue).
  `match_within` takes per-row radii on both sides, combined by `"sum"`,
  `"quadrature"` or `"max"`. Separations are differentiable.

- `torchsky.scene.GaussianItemScene`: a differentiable sky of many anisotropic
  Gaussian items (position, two widths, position angle, K coefficients each),
  rendered in batch onto a tangent-plane grid through a WCS. Memory in the
  backward pass is bounded by `chunk_elements`, not by items x patch x K, and
  `mode="pyramid"` keeps the cost per item independent of its size. Item
  parameters use the `SourceCatalogScene` Gaussian conventions.
- `torchsky.scene.render_gaussian_items`: the functional form of the Gaussian-item
  rasteriser (pixel centres, covariances or `(major, minor, angle)`, and `(C, K)`
  fluxes in; `(K, H, W)` flux per pixel or surface brightness out; no parameters
  held, first-order differentiable in every input). `GaussianItemScene` now calls it.
  New `patch_cap` (default 128 nodes) bounds the patch of one item: items whose larger
  width is about 32 pixels or less are unchanged; wider round items go to the
  pyramid levels in `mode="direct"`, and long thin items are truncated at the cap
  (see the docstring for the size of the error).
- `torchsky.wcs.PolynomialDetectorDistortion`, `TelescopeAttitude` and
  `TelescopeFrameDetectorToSky`: detector-to-sky astrometry for exposures that
  carry no distortion in the header (JWST count-rate `_rate` files). A
  differentiable SIAF polynomial maps science pixels to the ideal frame, a
  rotation by `V3IdlYAngle` and parity maps that to the telescope frame, and an
  exact spherical attitude from `V2_REF`, `V3_REF`, `RA_REF`, `DEC_REF` and
  `ROLL_REF` maps it to the sky. The composed transform satisfies the
  `FieldObservation.detector_to_sky` protocol and also provides `world_to_pixel`
  (needed by shared-sky cropping). Coefficients are tensors; torchsky ships no
  calibration data.
- `field.field_observation_from_exposure_file` reads one calibrated exposure file
  (JWST `_cal` / `_rate`, HST `_flt` / `_flc` chips) into a `FieldObservation` through
  torchfits: validity mask and inverse-variance weight from the image, error and
  data-quality extensions under an explicit `DQPolicy`, `BUNIT`, exposure time and band
  from the headers, and an optional sky-box cut that reads only the needed region and
  records its offset in `detector_x0_pix` / `detector_y0_pix`.
- `torchsky.map.operators.NestedKernelPSF`: a PSF with a sharp core and wings out to hundreds of pixels,
  applied at a cost that grows with the logarithm of the extent instead of its area. The kernel is split
  into shells sampled at pitches 1, 2, 4, ... pixels and combined by FFT; it may vary over the detector
  through a grid of region nodes blended with tent weights. It follows the PSF conventions (impulse-response
  stamps, zero outside the image, edge loss, exact adjoint, flux conserved for source-conditioned unit-sum
  kernels) and the `ConditionedKernelPSF` call contract, so `LearnedPSFOp(model=...)` and tiled rendering
  accept it. Experimental.
- `torchsky.instrument.JWSTDataQuality`, `WFC3IRDataQuality` and `ACSWFCDataQuality`: named
  data-quality bit tables (`IntFlag`) for `DQPolicy(reject_bits=JWSTDataQuality.DO_NOT_USE | ...)`.
  The HST tables name only the bits that are certain; the docstrings list what is left out.
- `DQPolicy.strict()` and `DQPolicy.accept_all()` spell the two meanings of `reject_bits`
  (`None`: any set bit rejects; `0`: no bit rejects), now documented. Behaviour is unchanged.
- `field_observation_from_exposure_file(..., with_extras=True)` returns an `ExposureFileData`
  with the data-quality plane, `INSTRUME`, `DETECTOR` and the `AREA` plane;
  `zero_fill_unusable=False` keeps the file's science values in unusable pixels; HST ACS band
  names are read from `FILTER1` / `FILTER2`, ignoring `CLEAR*`.
- `FieldValueSemantics` and `VALUE_SEMANTICS` (in `map.field.types`): the accepted values of
  `FieldObservation.value_semantics`, with the new `"count_rate_per_pixel"`.

### Changed

- **Experimental field likelihoods renamed** so the names say what they do;
  "native" clashed with the C++ `_native`/`_cpp` layer. The 0.5.0 names still
  resolve, emit `DeprecationWarning`, and are removed in 0.7:

  | 0.5.0 | 0.6.0 |
  |---|---|
  | `map.field.native_response.NativeFieldResponse` | `map.field.source_quadrature.SourceQuadratureResponse` |
  | `map.field.native_response.bind_native_field_likelihood` | `map.field.source_quadrature.bind_source_quadrature_likelihood` |
  | `map.field.native_response.render_native_field_observation` | `map.field.source_quadrature.render_source_quadrature_observation` |
  | `map.field.native_integrated_read.NativeIntegratedReadLikelihood` (also `map.field.`) | `map.field.source_quadrature_read.SourceQuadratureReadLikelihood` |
  | `map.field.native_integrated_read.bind_native_integrated_read_likelihood` (also `map.field.`) | `map.field.source_quadrature_read.bind_source_quadrature_read_likelihood` |
  | `map.field.joint_native_likelihood.bind_joint_native_likelihood` | `map.field.shared_nuisance_likelihood.bind_shared_nuisance_likelihood` |

  `examples/native_operators.py` is now `examples/source_quadrature_operators.py`.
- **Lensing operators are opt-in.** `ConvergenceMagnification`,
  `magnify_flux`, `scale_source_sizes` and `magnification_bias` moved from
  `torchsky.map.operators` to `torchsky.map.operators.lensing`, and
  `MagnificationResidual` is now `LearnedConvergenceCorrection`. The old
  `torchsky.map.operators` and `torchsky.map.operators.magnification` names
  warn and are removed in 0.7. `ConvergenceMagnification` now defaults to
  `max_magnification=None` like the functions (it clamped at 100): the law is
  applied exactly and the linear law raises for `kappa <= -1/2`. Pass
  `max_magnification=100.0` for the old clamp.
- Celestial `WCS.pixel_to_world` / `world_to_pixel` trace as a single graph
  under `torch.compile(fullgraph=True)` on CPU and MPS. This covers every
  supported projection plus SIP and TPV. Host syncs that broke the graph are
  gone:
  - the MPS float32 precision estimate is computed once per WCS (and per
    `.to()`), not read back on every call;
  - AIT, GLS, HPX and PCO no longer branch on `valid.all()` / `.any()`;
  - projection PV constants are host floats.

  Inductor's Metal backend (PyTorch 2.14) has no `hypot`/`copysign`
  codegen, so traced MPS graphs use `sqrt(a*a + b*b)` and a sign `where`
  instead. The SIP and TPV inverses still exceed Metal's 31 kernel buffers
  under Inductor on MPS; they trace and run with `backend="eager"` there.

  While tracing, the SIP and TPV inverses run a fixed number of masked Newton
  steps that reproduce the eager stopping rules. Eager calls keep their
  early-exit loops and the native CPU TPV kernel. Eager TPV world→pixel no
  longer counts unconverged points (a device sync) unless
  `TPV.set_invert_trace(True)` is on.

  **Compiled TPV world→pixel is slower than eager on CPU.** Inside
  `torch.compile`, TPV world→pixel runs all 20 Newton iterations on every
  point, while eager float64 CPU calls use the native per-point kernel. On a
  loaded 4-thread CPU, 1e6 points took 1.3 s compiled against 0.24 s eager.
  Pixel→world, TAN and SIN get faster when compiled (2–7× on CPU, 3–8× on
  MPS).
- **No more per-PyTorch-minor lock.** The native extension no longer includes
  or links libtorch:
  - tensors enter its kernels through DLPack without a copy, and results come
    back the same way;
  - the `torch.ops.torchsky` operators are registered with `torch.library` from
    Python, with the same schemas, fake kernels and autograd as before;
  - the extension is built against the CPython stable ABI.

  One `cp312-abi3` wheel per platform therefore serves CPython 3.12 and newer
  (tested on 3.12–3.14; see Known issues for 3.15) and every PyTorch from 2.13
  up. The requirement is now `torch>=2.13` with no upper bound (tested up to
  2.15) and `torchfits>=1.3.3`, the first torch-free torchfits, and building
  from source no longer needs PyTorch. The release tooling
  (`scripts/torch_support.json`, `scripts/release_lane.py`) tracks a tested
  floor and a tested maximum instead of one torch lane per release. Pull
  requests and release tags test both ends: the main suite on PyTorch 2.13,
  and the main and map suites on 2.15 (from the PyPI CPU index, since
  conda-forge has no 2.15 build yet).
- `import torchsky` (and `torchsky.sphere`, `torchsky.wcs`, `torchsky.catalogs`)
  no longer loads torchfits: the FITS readers and writers in `sphere.compat`,
  `sphere.stmoc`, the spectral weight loader and `wcs.astrometry_net` import it
  when called.
- **Scalar spherical harmonic transforms off the CPU are 100–500× faster.**
  This is the pure-torch path that CUDA, MPS and builds without the native
  extension use. On an M2 with MPS (float32), end to end:

  | nside | map2alm, before → after | alm2map, before → after |
  |---|---|---|
  | 256 | 5.0 s → 9 ms | 2.8 s → 12 ms |
  | 512 | ~25 s → 46 ms | ~23 s → 52 ms |

  At nside 512 that is on par with ducc0 on four CPU threads. How:
  - The Legendre step uses a cached Legendre table built once in float64,
    so each transform is a few batched matmuls (`sphere._sht_blocks`). The
    table goes on the GPU or MPS when it fits a memory budget: half of
    GPU memory, a quarter of MPS's recommended maximum, or
    `TORCHSKY_SHT_TABLE_BYTES`.
  - Above the budget it uses a blocked, north/south-folded recurrence that
    advances 16 steps per call and can be compiled; on MPS the native float64
    CPU kernel is used instead.
  - The polar rings, one FFT per distinct length before, share a single
    batched Bluestein (chirp-z) FFT off the CPU (`sphere._ring_bluestein`).
  - float32 results are now accurate to ~1e-7 relative, against ~1e-4 to
    1e-3 from the old float32 recurrence.
  - CPU transforms with the native extension are unchanged.
- `sphere.spherical_fourier_features` (and so `SkyCoordinateEncoder`)
  evaluates all frequencies in one broadcast `sin`/`cos`. Results are bitwise
  identical, and a forward plus backward pass is about 13% faster.
- TPV world→pixel inversion:
  - On CPU float64 inputs that need no gradient, it solves each point by
    Newton's method in the native core (`wcs_tpv_invert`), under the same
    seed, step, conditioning and tolerance contract as the torch path.
  - The torch path, still used for gradients and other devices, sweeps only
    the points still moving and evaluates the polynomial and its Jacobian as
    a single matmul over the monomials.
  - Measured against the fused C++ path removed below (4 threads): 0.39× its
    time at 10k points and 0.33× at 1M.
- Faster exclusive association. On CPU the pairwise belief-propagation
  solve (Anderson-accelerated message sweeps) is one torch-free native call,
  `xmatch_bp_pairwise_solve`, with its own thread pool and results
  independent of the thread count. `xmatch_bp_pairwise_sweep` is one sweep.
  The torch path stays the reference for other devices, for gradients and
  for `associate_many`, and agrees with the native sweep to 1e-12. With
  calibration, the calibration and gate rounds first run with the
  independent model until stable; the exclusive rounds then start from that
  calibration (and the closed-form background density), carry the messages
  of kept pairs from round to round, and stop by the same rule. The
  per-bin posterior solve is skipped when there is one calibration bin. On a
  crowded synthetic field (`calibrate="scale_floor"`, 8-core CPU), 50k
  primaries went from 13.4 s to 3.9 s (independent: 2.1 s) and 200k
  primaries from 199 s to 10.5 s (independent: 4.1 s), with 17
  belief-propagation solves instead of 238. The fixed-point iteration also
  empties its difference history on restart (it reused older differences).
- `associate` fits completeness, error calibration and (exclusive) background
  density by maximum marginal likelihood (L-BFGS on the exact or Bethe log
  likelihood) instead of alternating EM. In crowded fields EM moved the error
  scale by about 5 % per round and stopped after 8 rounds at 1.45 for a true 2.0
  on an injected bulge-like field; the direct fit recovers 1.92.
  `HistogramRatio` terms are still updated by EM between fits.
- `FieldObservation(value_semantics=...)` now raises `ValueError` for a string outside
  `VALUE_SEMANTICS` instead of accepting any non-empty string.
- `DQPolicy` reads signed `int8` / `int16` / `int32` data-quality planes as unsigned bit fields,
  so a set top bit no longer sign-extends into higher bits.
- `FieldObservation.to(dtype=...)` no longer narrows a float64 detector-to-sky module to float32;
  float32 modules still widen to float64.
- `crop_field_observation_to_shared_sky_patch` asks `world_to_pixel` for NaN (`fail_closed=False`)
  when the transform accepts it, so an exposure far from the reference patch gives `None`
  instead of a convergence error.
- In float32, `field_observation_from_exposure_file` keeps a pixel usable when `1 / err**2`
  overflows (`err` finite and positive); the weight is clipped to the largest finite value.
- Crossmatch candidates come from a declination-zone index (Gray, Szalay and
  Nieto-Santisteban 2006) shared by every matcher, replacing the strip, HEALPix
  ring and declination-window engines. On a dense 100 deg² field (2″ radius,
  0.3″ jitter, 4 CPU threads) `find="best"` takes 0.61 s at 10⁶ × 10⁶ rows
  (was 1.48 s; scipy `cKDTree` 0.82 s) and 2.8 s at 4 × 10⁶ (was 6.0 s;
  `cKDTree` 4.6 s); `find="all"` 0.89 s and 5.4 s (`cKDTree` 2.0 s and
  9.3 s). Uniform all-sky matching evaluates about one candidate per row. Pair
  sets are unchanged. `right_chunk_size` now bounds the candidate pairs held
  per batch (default 2²²).
- A torch-free native kernel (`cpp_src/crossmatch.cpp`: nanobind `ndarray`
  buffers, its own thread pool, no libtorch) runs the zone index on CPU float64
  for within-radius pairs, nearest matches, counts and exact `k` nearest
  neighbours. It walks left rows in zone order for locality and keeps the `k`
  best per row without materialising all pairs. The torch path remains the
  reference and the CUDA/MPS path; both give identical pairs and separations.
  Dense field, 4 threads: `find="best"` 0.27 s at 10⁶ and 1.3 s at 4 × 10⁶
  (scipy `cKDTree` 0.52 s and 3.0 s); `match_nearest(k=2)` 0.55 s at 10⁶
  (`cKDTree` 0.72 s), on crowded clusters 0.63 s (`cKDTree` 0.85 s).
- `crossmatch_sky(..., index=)` and `Catalog.crossmatch(..., index=)` take a
  `SkyIndex`, usable with every matcher and `find` mode; `right_index=`
  (a `HealpixIndex`) is removed. `Catalog.crossmatch` no longer builds a
  HEALPix index sized for ~64 rows per pixel, which produced ~3000
  candidates per row at 1″ and unbounded memory.
- `CatalogState.propagate_angular` carries proper motion to the new epoch
  (projected onto the new local basis, as `SkyCoord.apply_space_motion` does
  without distance), and it raises when a row changes epoch without finite proper
  motion. Before, the proper motion stayed at its old-epoch value, and NaN proper
  motion silently produced NaN positions.
- `Catalog.crossmatch(target_epoch=...)` propagates per row (see
  `Catalog.propagate`) and takes `motion_prior=`; `motion="angular"|"physical"`
  is removed. Before, `"physical"` raised for a whole catalogue as soon as one
  row had a non-positive parallax.
- Motion Jacobians are pinned against astropy central finite differences:
  proper motion only, to 1e-6 relative; full space motion, to 5e-6 relative.
  Both hold at Dec ±89.98° for a Barnard's-star path that crosses the pole.
- The torch crossmatch path (CUDA and builds without the native kernel) orders
  `find="all"` pairs per left chunk instead of with three global sorts, so
  output-sized temporaries no longer exhaust GPU memory (crowded 1e7 on a
  10.75 GB GPU ran out of memory).
- Read-only NumPy inputs (Arrow / polars `to_numpy` views) are copied before
  conversion instead of triggering torch's non-writable-array warning.
- MPS crossmatching runs on the CPU in float64 and returns results on MPS. Before,
  positions were cast to float32 on MPS, and pairs within ~0.1 arcsec of the
  threshold could be wrong (about 6% of pairs in a 0.3 arcsec crowded-field match).
- `crossmatch_self` with a per-row radius keeps a pair when
  `separation <= max(radius[i], radius[j])`; it used `radius[i]` only, so the
  result depended on row order.
- `max_pixel_radius` is the closed-form HEALPix bound (`Healpix_Base::max_pixrad`)
  instead of a three-pixel sample (same values), pinned by an exhaustive test.
- `wcs.match_approximate_wcs` uses one exact nearest-neighbour query instead of
  a per-row disc query loop; ties go to the lowest reference row. Its `index=`
  is a `SkyIndex`.
- **`torch.compile` no longer unrolls the chunk loops of the pure-torch square
  drizzle, separable (Lanczos / Keys) resampling, zone query and exclusive BP
  solve.** Each loop now runs eagerly (it is skipped by Dynamo) around one
  fixed-shape tile or step function that Dynamo compiles once and reuses; host
  checks (finite coordinates, invalid footprints, candidate counts,
  convergence) stay outside the compiled graphs, and the last tile is padded
  under compilation only. A single-chunk resample is still traced inline with
  its caller. Eager results are unchanged: bitwise for the drizzle, the sampler
  and the zone query on CPU, to rounding (~1e-15) for the BP messages. The
  native CPU kernels are untouched. Cold compile on an M2 (4 threads, inductor
  caches off, heavily loaded host): Lanczos-3 resample of 1024² from 396 s to
  41–61 s on CPU and from 114 s to 14–23 s on MPS; square drizzle of 512² from
  66 s to 15–23 s on CPU. A 4096² Lanczos-3 resample now compiles in 44 s (CPU)
  / 11 s (MPS) and runs in 4.6 s / 0.37 s instead of 27 s / 2.6 s eager. Warm
  compiled times at the smaller sizes are unchanged within the noise of that
  host.
- **`sphere.healpix.query_strip` follows healpy `query_strip`.** For
  `theta1 < theta2` it returns pixels with centre colatitude in
  `(theta1, theta2]`; for `theta1 >= theta2` it returns the two polar strips
  north of `theta2` and south of `theta1`, where it used to swap the bounds.
  Ring membership is decided with healpy's `ring_above`, so ties on a ring
  centre agree. `inclusive=True` adds one ring on each side, as healpy does,
  instead of padding by the maximum pixel radius. Checked against healpy
  1.20.1 for nside 1–256 (936 cases, including ring-centre ties). The ring
  and NESTED outputs are built from ring ranges with no per-ring Python loop;
  a 191M-pixel RING strip at nside 4096 takes 0.06 s instead of 0.4 s.
  `query_box` no longer goes through `query_strip`: it preselects the closed
  latitude band plus one ring of slack, so boxes whose edges sit on a ring
  latitude (for example `lat_max=0` and the equator) keep that ring, and a
  zero-height box no longer scans the whole sky.
  `tests/test_healpix_compile.py` checks that the pure-torch point operations
  compile to one graph and give exactly the eager pixels.

### Removed

- The fused C++ WCS path (`torch.ops.torchsky.wcs_*`, on by default for CPU
  float64 inputs without gradients), the other native WCS shortcuts and
  `torchsky.wcs.functional`. Every projection now runs the pure-torch path
  (TPV inversion excepted, see Changed). Results agree to rounding.
  Measured against the fused path on 4 threads:
  - 10k and 1M points: within 0.33–1.02× of its time, apart from AIT
    world→pixel at 10k (1.19×). TAN, SIN and AIT pixel→world at 1M take
    0.35–0.37× of its time.
  - 100 points: the fixed per-call cost of tensor ops adds 20–70 µs. For
    example SIN takes 0.08 ms instead of 0.05 ms, and TPV pixel→world 0.13 ms
    instead of 0.06 ms.

  Also removed: the `TORCHSKY_WCS_FUSED` / `TORCHSKY_CPP_DISPATCHER`
  environment variables, `_ops.has_wcs_dispatcher` and
  `TPV.set_cpp_invert_max_points`.
- `crossmatch_sky_from_arrow`, `crossmatch_sky_streamed`, and the Arrow /
  `streamed=` branches of `catalogs.crossmatch`: read tables with torchfits,
  pyarrow or polars and pass tensors; match batches against a prebuilt
  `SkyIndex`. `catalogs.index.nested_neighbor_rings`,
  `candidate_coarse_pixels_for_left_pixel` and `HealpixIndex.expand`
  (crossmatch-only helpers) are removed.

### Fixed

- `associate_many` raised `IndexError` when a secondary catalogue had no
  candidate within the gate. Such a catalogue is now absent from every
  hypothesis (`-1`), and the posteriors are those of the association without
  it.
- WCS validity masks now match WCSLIB (Astropy) outside each projection's
  domain:
  - pixel→world rejects plane points whose native longitude/latitude falls
    outside ±180°/±90° (WCSLIB `prjbchk`). CAR, CEA, MER, CYP, SFL, PAR,
    MOL, AIT, the conics, BON and PCO used to rotate them onto the sphere
    as valid coordinates.
  - AZP pixel→world no longer accepts points beyond the perspective horizon
    (its check used the clamped value). CYP pixel→world uses WCSLIB's closed
    form instead of a clamped Newton solve that returned ±90° outside the
    domain. XPH pixel→world applies WCSLIB's facet bounds.
  - world→pixel returns NaN for sky points that have no plane position:
    the far hemisphere of SIN (orthographic and slant), AZP and SZP overlap
    and divergence regions, ZPN colatitudes beyond the polynomial's turning
    point, and COP points behind the cone apex. They used to map to pixels
    of the visible side.
- WCS projections in float32 (MPS) lost half their digits near the reference
  point, face centres or poles. The affected formulas were `1 - cos`,
  `asin` of a value near 1, and `log(cos x)`. They now use exactly equivalent
  forms that avoid the cancellation, so errors stay at a few float32 ulps:
  - SZP pixel→world near the reference point: up to 100″ before;
  - AIR in both directions: up to 70 px before, and pixel→world rejected
    most points because its 1e-10 convergence test is out of float32 reach;
  - QSC near face centres, TSC/CSC/QSC near the poles, and HPX/XPH near the
    poles: up to 2e-3 deg before.

  HPX/XPH facet-edge tests also allow for float32 rounding of the plane
  coordinate. float64 results change by no more than rounding.
- SIP world→pixel fails closed. Points the Newton inverse cannot solve now
  return NaN, as TPV already did: targets with no pre-image, or none within
  reach in `max_iter` steps. Before, the last iterate was returned as if it
  had converged, which gave pixels hundreds of pixels off. A point counts as
  converged when its distorted position is within 1e-6 px of the target, or
  within the float32 rounding floor on MPS. Converged results are unchanged.
  Image-plane resampling treats such target pixels as outside the source
  image (no coverage), as its round-trip check already did.
- `blot` from a SIP coadd frame gives zero, not an error or NaN, at
  destination pixels with no coadd pre-image. Lanczos kernels raised on the
  NaN coordinates; flux semantics returned NaN for every kernel. Other pixels
  are unchanged.
- `SparseHealpixMap.from_wcs(weight=...)` drops cells whose centre has no
  pixel position. On arm64, NaN cast to int64 is 0, so such a cell took the
  weight of pixel (0, 0).
- `map.operators.source_bbox_on_target` bounds the overlap with a distorted
  target when some source-boundary samples have no target pixel. It adds the
  target-edge samples that fall inside the source, so a source that encloses
  the target gives the whole target, not `None`. `None` now means the source
  misses the target at every sample.
- Consumers of a world→pixel that has no pre-image (NaN under SIP or TPV, or
  off a native detector):
  - Shared-sky patch cropping in field training (`shared_sky_patch_sampling`)
    also bounds the crop by the detector edge pixels that fall inside the
    reference patch when a patch corner or the centre has no pixel position.
    It used to size the crop from the landing points only, so a patch
    enclosing a strongly distorted detector cropped it to 2×2.
  - `match_sky(mode="planar")` wrote NaN into observation data beyond the
    convergence region of a distorted target. An observation with such pixels
    now has its plane evaluated in the target's undistorted frame (CD and
    projection, without SIP or TPV), which has a position for every pixel.
    Other observations, and undistorted targets, are unchanged. A pixel with
    no position even in the projection raises `ValueError`.
  - `field_component_centroid_anchor_loss` raises `ValueError` for a sky
    target that has no pixel position on the observation, instead of
    returning a NaN loss and NaN gradients.
- `SourceCatalogScene` Gaussian and Sérsic stamps, and `GaussianItemScene`
  items, take their local pixel↔sky Jacobian as the autograd derivative of
  pixel→world at the centre pixel. Before, they mapped points 1″ (±0.5″) from
  the centre through world→pixel. Near a distorted SIP or TPV detector those
  points can be NaN while the centre is not, so one edge source turned a whole
  `render_observation` image into NaN, and `render_coefficients` raised
  `ValueError: shape_pix must be finite`. A source whose centre has a pixel
  position now renders finite. The Jacobian is exact to rounding (≤4e-7 on
  MPS float32, where the old differences were 2–4% off, and ~1% off for
  float32 positions on CPU), and position gradients still flow through it.
  On TAN, float64 results change by rounding only; on strongly distorted SIP
  they move by up to about 2% of the peak, the old differencing error.
- `WCS` rejects ZPN headers that WCSLIB `zpnset` rejects, raising
  `ValueError` at construction. These are polynomials with no non-zero
  `PV2_m`, and polynomials of order ≥ 2 with `PV2_1 <= 0`. Before, a header
  without ZPN terms silently became `r = w`, and a zero or negative slope at
  the pole was accepted.
- TPV world→pixel in float32 (MPS) returned NaN for points whose residual
  could not reach the fixed 1e-11 deg tolerance. Convergence is now judged
  against a per-point floor set by the dtype's rounding error. On a
  1M-point MPS run there are no NaNs, and the error is at most 0.1 px.
  float64 is unchanged.
- Exclusive association and `associate_many` tie-breaking take their int64
  minimum scatters through `device._scatter_reduce_int`, so they run on MPS
  under macOS 14. The direct int64 `scatter_reduce("amin")` raised there.
- Gradients that were NaN on PyTorch < 2.14 are finite on every version:
  - the SZP pixel→world Jacobian next to the reference point;
  - the IFU angular distance at coincident points.

  In both, a discarded branch evaluated an infinite derivative (`asin` at 1,
  `sqrt` at 0).
- `device._scatter_reduce_int` falls back to the CPU on MPS backends that
  have no int32 scatter (PyTorch < 2.14 on macOS < 15). It used to raise.
- Spherical pixel areas (`map.operators.pixel_area`) form the triangle triple product from
  edge vectors. The old corner-vector form lost about 1e-4 relative accuracy
  on 0.03″ pixels; the new one is accurate to 6e-9 against the exact TAN area.
- Field rendering (`render_field_observation`, its distribution and tiled
  variants, `predict_observation_mean`) follows the observation's device when
  the model has no parameters or buffers. It used to fall back to the default
  compute device, so a CPU observation rendered on CUDA.
- Combined device-and-dtype conversions in `catalogs` and
  `map.exposure_fit` go through `torchsky.device._to` / `_as_tensor`, avoiding
  the MPS float64 copy that returns zeros.
- `encoders.SkyCoordinateEncoder` wraps RA by whole turns around a new
  `lon_center_deg` (default 180, so in-range RA is unchanged) before its
  longitude features. Non-integer frequencies, which domain-scaled field
  encoders use, made RA and RA ± 360° encode differently and put an O(1)
  feature jump at RA = 0 inside patches that cross it; field encoders now
  centre the seam opposite the domain. `spectral_frequencies=0` works
  (`log_spectral_encoding(num_frequencies=0)` returns the log coordinate).
- `map.field.make_residual_tile_basis_field` initialised atoms with
  `prediction - data` and added them, doubling the residual; atoms now correct
  it. Tile centres honour `detector_to_sky` and are encoded in float64.
- `OperatorConstrainedFeatureField.spectral_observability_penalty` reused
  cached weights for bands with the same name and bounds but a different
  transmission table, passband or wavelength, and raised `TypeError` when
  named and unnamed bands were mixed.
- `render_field_cube` and `render_field_healpix` render float64 models in
  float64 (float32 on MPS) instead of rounding wavelengths and outputs to
  float32.
- `SpectralSkyField.penalty` is zero, not NaN, with fewer than three basis
  terms; `ChromaticPSFField.basis` keeps float64 wavelengths.
- `magnify_flux`, `scale_source_sizes`, `magnification_bias` and
  `ConvergenceMagnification` reject `1 + 2 kappa <= 0` under the unbounded
  linear law instead of returning negative flux or NaN.
- `resample_healpix` on a sparse `HealpixResult` now gives the same map and
  weight as on the dense result: it interpolates `weight * data` and `weight`
  with the plain HEALPix weights. It used to average the data over neighbours
  without their weights, and treated a cell whose value is exactly 0 as
  uncovered.
- On MPS, `blot` and the `coadd_image_plane` projections that need a world
  grid (non-TAN targets, SIP sources) map pixels to source pixels in float64
  on the host and move only the pixel coordinates, as the other projections
  already did. With a float32 world grid the samples were off by up to 1.4
  pixels at 0.04 arcsec, and the SIP round-trip check dropped covered pixels.
- `build_ifu_cube` (and `coadd_cube` with `IFUObservation`s) reports in
  `band_metadata.observation_count` the number of exposures that reach each
  spectral plane, as the other cube paths do. It was at most 1.
- `torchsky.map.product.estimate_map_inverse_variance` in its default
  `native_inverse_variance` mode returns the propagated inverse variance of a
  product that carries one. It returned the coadd weight instead, which differs
  after resampling, for relative weights and for flux products.

### Known issues

- **Python 3.15:** PyTorch 2.15's Dynamo on Python 3.15 cannot trace
  `math.isqrt`, so `torch.compile(fullgraph=True)` fails wherever torchsky
  derives a size with it. Tests show this for HEALPix calls that infer `nside`
  from a map's length (`npix2nside`), such as `get_interp_val`. Eager calls
  and compiles without `fullgraph=True` give the same results (the size check
  runs outside the graph). 0.6.1 will fix this and add Python 3.15 to CI.
- **PyTorch 2.15 with MPS on macOS 14:** PyTorch's MPS matmul aborts
  (`unrecognized selector`), so MPS code that multiplies matrices fails there.
  This is a PyTorch bug; on macOS 14 use PyTorch 2.13 or 2.14 for MPS, or the
  CPU.

## [0.5.0] - 2026-11-03

First stable release. Identical to 0.5.0rc2 apart from the version number;
the changes since 0.5.0rc1 are listed under 0.5.0rc2 below.

## [0.5.0rc2] - 2026-11-03

Second release candidate for 0.5.0. Changes since 0.5.0rc1:

### Added

- `cosmology.lookback_time` and `cosmology.age` (also as `FLRW` methods), and
  `HUBBLE_TIME_GYR`.
- `weighting="energy"` for `synthetic_photometry` and
  `synthetic_photometry_bands`; `vega_spectrum` and `vega_zero_point` from the
  packaged CALSPEC `alpha_lyr_stis_012` spectrum.
- G23, F19 and GCC09 extinction laws (`law="g23"`, `"f19"`, `"gcc09"`). They
  raise outside their calibrated wavelength and R_V ranges.
- `sphere.pixwin` computes the HEALPix pixel window (T and P) for any nside up
  to 8192 and l up to 4·nside, instead of shipping nside 8/16 tables.
- `torchsky.wcs.WCSHeaderWarning` for header interpretations that go beyond
  the literal `CTYPE`.
- API reference for `gaussian_nll` and `poisson_gaussian_nll`.
- Real-data examples: MaNGA IFU cube, Legacy Surveys multi-band field fit,
  Gaia forced photometry against Tractor; the distortions guide uses real
  HST SIP and DECam TPV headers.
- More real-data examples: JWST SMACS 0723 NIRCam coadd checked against the
  MAST mosaic; Legacy Surveys g/r/i/z on sparse HEALPix maps; a MaNGA cube
  rebuilt from fibre spectra; Gaia DR3 Pleiades proper motions in the
  Galactic frame; SFD dust at Gaia positions with G23; SDSS photometric
  redshifts with the experimental encoders; SDSS/GALEX/eFEDS footprint
  algebra with MOCs. TAP and SQL query snapshots are pinned by sha256.

### Changed

- WCS: SIP coefficients without a `-SIP` `CTYPE`, and ambiguous `TAN`+`PV`
  headers, raise `ValueError`. `TAN` with SCAMP `PVi_m` (m ≥ 5) is read as TPV
  with a `WCSHeaderWarning`.
- `observed_altaz` always applies precession; TT−UTC defaults to the built-in
  leap-second table and raises outside it.
- `coadd_healpix` integrates the exact image overlap for HEALPix cells coarser
  than the kernel support, so cells larger than the image no longer drop out.
- HEALPix mapmaking applies the FK5→ICRS frame bias, with
  `CelestialFrameBiasWarning`, instead of treating FK5 as ICRS.
- Planck power-spectrum example: apodised Galactic mask, monopole and dipole
  removal, w₂ normalisation.

### Fixed

- Integer `amin`/`amax` scatters on MPS (MOC normalisation, one-to-one
  crossmatch, connected components, response bit planes) no longer need 64-bit
  Metal atomics, which some Apple GPUs lack ("Failed to create pipeline state
  object"); they reduce in int32 when values fit and on the CPU otherwise.
- Without the compiled extension (and on MPS), `query_disc`, RING
  `query_polygon` and `SphericalPolygon.pixelize` no longer scan every sky
  pixel: a torch quadtree descent selects the same pixels as the native path
  in `O(boundary cells x depth + output)`. A 1.6-arcmin polygon at NSIDE 2^12
  took 38 s and now takes 0.02 s; NSIDE 2^16 takes 0.04 s. RING polygons whose
  centroid lies outside them also no longer scan the full sky with the
  extension.
- `SparseHealpixMap` with `nside_coverage` no longer allocates a dense
  lookup block of `(nside / nside_coverage)**2` values per covered coverage
  cell when that exceeds eight slots per stored pixel; such maps look values
  up by binary search on the sorted pixels. A sparse NSIDE 2^19 coadd needed
  6 GiB per map and ran out of memory on a 10.75 GiB GPU.
- IFU drizzle with `aperture_diameter_arcsec`: spaxels that a fibre misses or
  only touches got rounding-noise weights (~1e-16) that differed between CPU
  and CUDA and switched whole spaxels on or off. Overlap fractions within the
  computation's rounding bound (64 eps) are now zero.
- MPS: moving an MPS tensor to CPU float64/complex128 in one `.to(device,
  dtype)`, `torch.as_tensor` or `.to(other)` call returns zeros in PyTorch
  2.14. Every such conversion in torchsky now moves first and casts on the
  target device; a test keeps fused conversions out of `src/`.
- WCS: TPV `PV1_3`/`PV1_4` are no longer read as `LONPOLE`/`LATPOLE`; DECam
  fields were mirrored about `CRVAL`.
- `spectral_axis_from_header` and `SpectralReader.read_data_cube` read
  `CDi_i` and `PCi_i·CDELTi` and apply `-LOG`, `-F2W`, `-V2W` and grism
  codes through the WCS; unsupported codes raise. MaNGA cubes were truncated
  at 8184 Å instead of 10354 Å.
- `SkyConfig(mode="per_exposure")` works on images no larger than the mesh.
- `Passband.to("mps")` holds the curve in float32 instead of raising.
- `MOC.read_fits` reads IVOA MOC files without `EXTNAME='MOC'` (the table in
  the first extension with `ORDERING='NUNIQ'`, as CDS publishes them); time
  MOCs and non-ICRS coverage raise.
- `build_ifu_cube` and `plan_ifu_cube_response` are vectorised: the same plans
  as before, 780k MaNGA samples in about 10–80 s instead of 30–40 min.
- `IFUObservation.aperture_diameter_arcsec` gives fibre spectra exact circular
  footprints; `drizzle` without a footprint raises for samples with no
  neighbour in their own slice, instead of borrowing one from another slice.
- `IFUSliceWCS.to` works around a PyTorch 2.14 MPS bug where an MPS float32 to
  CPU float64 copy returns zeros.
- Scalar `R_V` and `E(B-V)` in `extinction.a_lambda` are built in the
  wavelength dtype, with no float32 round-trip.
- The Horsehead example draws the MOC boundary its caption describes.
- Coadd weights with interpolation kernels (bicubic, Lanczos, Catmull-Rom,
  Mitchell-Netravali) renormalise the kernel taps that fall off an input image,
  so a constant inverse-variance map keeps its value up to the edge. Lanczos3
  gave up to 1.2× the input inverse variance next to an edge (0.98 instead of
  0.81 in the maps overview), which also over-weighted that exposure in the
  mean. The fix covers `coadd`, `coadd_cube`, `coadd_healpix` and `blot`;
  `inverse_variance` stays the exact variance of the linear estimate.
- `exact_intersection`, `exact_union` and `exact_difference` on polygons, caps
  and multipolygons return a `SphericalBooleanRegion` instead of a
  `NativeApproximateSphericalRegion` whose `area()` raised.
  `SphericalBooleanRegion.area()` is the exact area of polygon combinations,
  clipped from the great-circle edges; caps, boxes and ellipses raise
  `ValueError`. `exact_area()` and native `to_exact` regions use it.
- `SphericalMultiPolygon.area()` counts overlapping members once; it summed
  them. `SphericalCap.area()` returns the analytic cap area.

## [0.5.0rc1] - 2026-11-03

First public release of torchsky: a torch-native astronomy stack for sky
coordinates, geometry, maps, observation operators, scenes, and field models.
FITS file and table I/O is provided by the separate
[`torchfits`](https://github.com/astroai/torchfits) package, a required
dependency.

### Supported lanes
- Python 3.12, 3.13 and 3.14 (full CI suite on each, plus macOS for 3.14).
- PyTorch 2.14; torchfits 1.3.1 or newer.
- CPU, CUDA 13 and newer (PyTorch `cu130`, validated on an NVIDIA H100), and
  Apple MPS.
- Linux x86_64 and macOS 14+ arm64 wheels.

### What torchsky provides
- **WCS** (`torchsky.wcs`): FITS WCS for celestial, spectral, and time axes with
  every standard projection, SIP, TPV, TNX/ZPX, paper-IV lookup tables, `-TAB`
  axes, exact Jacobians, footprints, and astrometric fitting; batched,
  differentiable, and device-aware.
- **Coordinates** (`torchsky.coords`): `CatalogState` with proper motion,
  parallax, radial velocity, and epochs; geometric frame conversion; observed
  place (ERFA Earth ephemeris, aberration, light deflection, refraction)
  through explicit `EarthOrientation` and `Site`.
- **Sphere** (`torchsky.sphere`): HEALPix pixelization (RING and NEST),
  queries that descend the quadtree, spherical regions, MOC and sparse maps,
  spherical harmonic transforms (scalar and spin) with `lmax` up to
  `3*nside-1`, and a healpy-shaped `torchsky.sphere.compat` namespace.
- **Catalogs** (`torchsky.catalogs`): sky-indexed cone search and crossmatch with
  `best1`, `best2`, `mutual`, `symmetric`, and `all` modes, per-row errors,
  `join_rows`, exact matching, self-matching groups, and multi-catalog
  matching, with exact pair-set parity with STILTS on Gaia DR3 x 2MASS x AllWISE.
- **Mapmaking** (`torchsky.map`): planned resampling and coaddition (Lanczos,
  bilinear, nearest, exact square drizzle), weights, masks, DQ and variance
  propagation, automatic memory-budget tiling, HEALPix maps, and IFU cubes
  (`coadd_cube`) with flux-conserving spectral rebinning.
- **Spectra and photometry**: spectral axes, relativistic Doppler shifts,
  passbands and synthetic photometry, dust extinction laws, and differentiable
  FLRW cosmology.
- **Scenes and fields** (`torchsky.scene`, `torchsky.field`): observation
  operators, source-catalog scenes, continuous field models, chromatic PSF
  fields, and fitting; the native response and likelihood layer is experimental.
- **ML and tooling**: `torchsky.transforms` and `torchsky.encoders`, the
  `torchsky` command line, and `torchsky.viz` all-sky figures
  (`plot_healpix_sky`, `plot_sky_grid`) on Mollweide, Aitoff, Hammer, and polar
  projections.
- The package ships `py.typed`.

### Highlights
- 135 JWST/NIRCam exposures (566 Mpix) coadded onto a 5025 x 5025 grid: Lanczos-3
  in 221 s on CPU and 65 s on a GPU slice; exact drizzle in 149 s on CPU and
  148 s on GPU. Drizzle output matches STScI drizzle to better than 2e-6 sigma.
- A 280-CCD CFHT/MegaCam tile coadd onto 10k x 10k pixels in 711 s on CPU and
  660 s on a GPU slice with automatic tiling and no out-of-memory failures.
- SIP forward, inverse, and Jacobian use nested Horner evaluation (JWST order-5
  SIP, 4 M points: distort 15x and Newton inverse 4x faster than a power stack).
- Observed place agrees with `erfa.atco13` to 0.012 mas.

Measurement environments and full tables are on the
[Performance highlights](../performance/highlights.md) page.

### Known limitations
- The native response/likelihood layer and `torchsky.map.solvers` are
  experimental and do not establish calibrated real-sky response.
- On a 5025 x 5025 grid, CPU Lanczos-3 is slower than SWarp; the GPU run is
  faster.
- MPS float32 cannot reach half a pixel on very fine WCS grids; a
  `PrecisionWarning` is raised.
- Resampling between FK5 (J2000) and ICRS emits `CelestialFrameBiasWarning`
  (about 20-30 mas); set `RADESYS = 'ICRS'` on headers solved against Gaia.
- Irregular spectral axes in `coadd_cube` use index-space interpolation with a
  recorded bias envelope.

torchsky continues the sky-geometry part of torchfits ≤ 0.3.1; see the torchfits changelog for earlier history.
