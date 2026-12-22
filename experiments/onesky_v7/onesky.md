# One sky: a single learned model of the sky and of the instruments that observe it

Sébastien Fabbro, with Claude · started 22 November 2026 · working document, preliminary and unpublished

**Purpose of this document.** It is the standalone reference for the "one sky" work: why we do it, what the model is, which approximations
it makes, why each formulation was chosen over its alternatives, which data it is built on, and how it will be judged. It is written to be
read cold, by a person or by another model, for checking and for brainstorming. Past experiments are in Appendix A and are cited from the main
text by section. Section 12 lists the questions on which criticism is most wanted, and section 13 holds the history and the lessons.

**How to read the claims.** Every statement is one of three kinds, and the text says which:

- *measured*: a number we obtained, with the date and the data it came from;
- *designed*: a formulation we have written down and argued for, not yet run;
- *expected*: a consequence we believe follows, not yet tested.

Nothing in this document has been peer reviewed. Where a statement rests on memory of the literature it is marked.

**Formulation in force (version 7, 27 November 2026).** Section 2 is version 7: one sky for every kind of data. The sky is a non-negative
measure of atoms of light. Each atom holds weights on a few rest-frame latents common to the whole sky, with their polarisation,
and one number for each operation on its light: a shift, a spread, an attenuation and a rotation of polarisation. An instrument
of any kind (camera, spectrograph, polarimeter, X-ray telescope, interferometer, single dish) is a response function per datum
and a distribution of the data; nothing in the sky changes with it. The expected signal is linear in the sky; the recorded number
is not, and the noise is not added. No catalogue enters the model, the loss, the search or a convention. Learned regularities are
predictions with a trust. Every part of the model grows where the data ask, with no scale set by hand. Which atoms exist is
decided by a threshold on what the data gain from them, with no cost inside any fit (section 2.6). What is measured is linear in
the data with no threshold, at every scale, and is given for the combinations of cells that the data determine (section 2.17).
It is *designed* and
nothing of it had been run when this version was written, on 27 November 2026; what has been run since is in
`ROADMAP_AND_HANDOFF.md`. The aim is the strongest representation that assumes neither known astrophysics nor human categories,
made for discovery and for measuring extremely weak cosmological signals over any scale.
The formulation of 22 to 24 November, which every fit in this document used, is appendix E. Sections 3 to 7 describe the code and
that earlier formulation, in their own notation (appendix C); each says so at its head. The order of work is at the head of
section 11. Earlier versions are not kept in this repository; what each changed, and why, is in sections 2.0, 2.16 and 13.1, and what they held
beyond this document is in appendix F.

---

## Summary

*State of 21 December 2026. Sections 1 to 12 are the formulation as written on 27 November; section 13 is the history and the
lessons. Runs since then are in [`ROADMAP_AND_HANDOFF.md`](ROADMAP_AND_HANDOFF.md), cited below as "roadmap".*

**The idea.** There is one sky, and every exposure of every instrument is a different measurement of it. Fit one continuous sky and
one response per exposure to the pixels of everything at once: nothing is resampled, nothing is coadded, and no catalogue enters
the fit (sections 1 and 2).

**The model.** The sky is a set of non-negative atoms of light with a place, a motion, a shape and a redshift. Their spectra are
mixtures of a few rest-frame spectra shared by the whole sky. An instrument is a response function per datum and a distribution of
the data. The expected signal is linear in the sky; the recorded number is not. Which atoms exist is decided by what the data gain
from them, and weak signals are measured by a separate linear estimate that no threshold touches (sections 2.2 to 2.6 and 2.17).

**What is shown on real data.**

- On held-out JWST exposures of the cluster field the fits beat the official mosaic: reduced chi-square 1.14 to 1.19 in three seeds
  against 1.64, at signal-to-noise 5 and above. On the crowded star field, with cosmic-ray hits set apart, it is 1.24 to 1.27
  against 3.76 (appendices A.6, A.8 and A.13).
- Starting the kernel from the official point-spread function, and leaving it free, is the largest single gain: 1.741 to 1.138 for
  the same seed and time (A.8).
- A few shared spectra lose nothing against free spectra, and gain 0.07 to 0.12 on held-out JWST (A.12).

**What is not shown.**

- *Deeper or sharper than a coaddition.* A sky fitted to HST alone holds nothing usable beyond HST's own resolution (A.7).
- *Several instruments better than one.* The joint JWST and HST fit is 0.12 worse on JWST than JWST alone (A.12).
- *Learned rest-frame spectra better than fixed ones.* They win in simulation and have not won on real data (section 13.2).
- *Redshifts from the fit.* They fail on the cluster field in every arm, fixed spectra included, mostly because of the data:
  sources SPHEREx does not detect, and blending in its 6-arcsecond pixels (section 13.2).

**What comes next.** The rest-frame test moves to the north ecliptic pole deep field, which has about 50 times the SPHEREx depth of the
cluster field and about 13,000 good spectroscopic redshifts within one degree (roadmap 5.15). JWST and HST imaging is a separate track (roadmap 5.13
and 5.16). The dust zero point of learned spectra needs a fix that does not assume known dust (roadmap 6.3).

---

## 1. Motivation

### 1.1 What is lost today

A survey pipeline turns exposures into products one instrument and one band at a time: calibrate, register to a catalogue, resample onto a
common grid, combine, detect, measure. Each step throws something away or freezes a choice.

- **Resampling** convolves the data with an interpolation kernel, correlates the noise and mixes pixels of different quality.
- **A coadd** has one effective point-spread function per band, which is an average over exposures that no single exposure had. Light is
  combined before anything is known about what it is.
- **Each band and each instrument has its own image.** Agreement between them is checked afterwards, through catalogues that were built
  independently at different resolutions and need not contain the same sources.
- **Calibration is done before the sky is known**, from separate calibration data, and is then held fixed. Errors in it (a background, a
  flat field, a point-spread function) become structure on the sky.
- **Spectra and images are processed separately**, although a spectrograph and an imager look at the same light.

The information lost is not negligible. Dithered, undersampled exposures contain spatial frequencies that a coadd on the detector pitch cannot
hold. Exposures taken through different point-spread functions constrain different spatial frequencies of the same scene. A filter and a
spectrum constrain the same spectral energy distribution at different resolutions.

### 1.2 The idea

There is one sky. Every exposure of every instrument is a different, known kind of measurement of it. So write down one function for the
sky, continuous in position and wavelength and free of any instrument's sampling, and one rule per exposure that says how that exposure
turns the sky into data. Fit both to the raw-as-possible pixels of everything at once.

$$
\text{data}_e \;=\; \mathcal R_e\big[\,\text{sky}\,\big] + \text{noise}_e ,\qquad e = 1\dots E \ \text{(all exposures, all instruments)} .
$$

Nothing is resampled, nothing is coadded, no catalogue is needed, and no instrument is privileged except where a convention must be declared
(section 4).

### 1.3 What we expect from it

1. **One formulation for all instruments.** An imager, a spectrograph and a photon-counting detector differ only in the rule
   $\mathcal R_e$. Adding an instrument adds exposures, not a new pipeline.
2. **The sky separated from the instruments.** Sky structure is fixed on the celestial sphere; instrument structure is fixed on the
   detector or changes from exposure to exposure. Dithers, rolls, epochs and different telescopes move one against the other, so the data
   themselves can tell them apart. This is the diversity argument, and it is why the instrument is *learned* here and not taken from
   calibration products.
3. **Higher resolution than any single input.** Many views of one scene, at sub-pixel offsets and through different point-spread functions
   and bandpasses, sample the scene more finely than any one of them. Section 5 states exactly how far this can go and where an assumption
   takes over.
4. **A representation that scales and compresses.** If the sky is a list of items with shared spectral building blocks, its size follows
   the information in the sky, not the number of pixels that looked at it. In the rest frame the building blocks are shared by sources at
   every redshift. Over a large area and a wide wavelength range, that compressed description is where regularities, and departures from
   them, would be searched.
5. **Honest uncertainty.** Held-out exposures are predictions that can be scored. Calibrated intervals are derived from those scores after
   the fit (section 8); they are a layer on top of the model, not a constraint on its form.

### 1.4 Standing rules

These rules decide several choices below.

- Learned and data-driven. Physics enters as an input or as a starting value, never as a constraint.
- Degeneracies are broken by the diversity of the data and by held-out tests, and otherwise by one declared convention each.
- Every approximation and shortcut is stated.
- Baselines are published methods, run under the same protocol.
- Priority, 22 November: the best sky model that scales comes first; calibrated uncertainty is added afterwards.

### 1.5 Neighbouring work

| Work | What it does | What it does not do |
|---|---|---|
| The Tractor (Lang et al. 2016), The Farmer (Weaver et al. 2023) | Parametric sources rendered through each image's own point-spread function | Sources are a catalogue with fixed profile families; the instrument is given |
| scarlet (Melchior et al. 2018); scarlet2 (Melchior et al. 2026, from memory) | Morphology times spectrum per source, several bands and resolutions | Per-source models on a detected catalogue; the instrument is given |
| Jolideco (Donath et al. 2024); Joseph et al. 2021 | Joint deconvolution of images with different point-spread functions | Grid sky; the instrument is given; small fields |
| Hyperspectral fusion (Guilloteau et al. 2020; Marquis et al. 2026) | Imaging plus an integral-field cube into one spatio-spectral cube | Needs a cube covering the whole field; arcsecond fields |
| Hutton et al. 2022 (from memory) | A neural field with joint registration, on simulated images | Simulated; no instrument learning |
| **Spectro-Spatial Survey Fusion** (Vassilakis, Cranmer & Belokurov, arXiv:2611.21798, 16 Nov 2026) | A continuous spectral surface-brightness field as adaptive Gaussians with spectra from a shared learned dictionary, fitted to 400 SDSS exposures and 800 fibre spectra over 84 arcmin, rendered in closed form through a Gaussian-mixture point-spread function; predicts HSC and DESI without refitting | Point-spread function, astrometry, background and calibration are taken from the survey and held (a wrong background became sky structure in their fit); no resolution gain is claimed (structure below the seeing "requires independent validation"); no uncertainty; one ground survey at 1.4 arcsec |
| **GalaxyGS** (Wu et al., arXiv:2611.24723, 18 Nov 2026) | 3-D Gaussian fields for stellar emission, dust attenuation and dust emission, fitted to 11 to 14 simulated views of a galaxy in up to 50 bands | Simulated galaxies only (Auriga, TNG50); no instrument, no noise model; needs several viewpoints, which the real sky does not offer |
| Saydjari et al. (arXiv:2611.12846, 9 Nov 2026), forward model of SPHEREx linear-variable-filter data | Each sky pixel (HEALPix, about 6 arcsec) gets a linear fit of six fixed spectral vectors (two PAH, three continuum, one recombination line) to every SPHEREx sample that falls on it; all-sky line maps at 8.5 arcsec without the striping of band-averaged maps; code public (read from the abstract and a summary of the text, 22 Nov; not studied in full) | No sources (stars are masked and filled in); the point-spread function is ignored at pixel level; the instrument and the zodiacal light are taken as given; one instrument; fixed spectral basis; static sky |

The second-to-last row is the closest competitor and it has published the framing "one continuous field through each instrument's operator"
together with spectra in the fit and a large area. What remains ours, and what this work must demonstrate on real data: the instruments
learned together with the sky; resolution gained and verified by an independent sharper instrument; space data with undersampled, structured
point-spread functions; several instruments in one fit; calibrated uncertainty. Section 10 says how the two competing representations are run
under our protocol.

---

## 2. The model

**Status, 27 November 2026.** This section is the formulation in force, version 7. It is *designed*: nothing in it had been run
when it was written. Version 6 took out the set scales, changed the notation and made the formulation general over wavelength:
the sky model does not change between radio, optical, infrared and X-ray data, only the instrument and the noise models do. It kept
from version 5 the sky (a few rest-frame latents common to the whole sky; atoms with weights and three operations; attenuation in
front), the predictor across scales as prior odds, the rule of growth and the measurement of record. What it changes is listed at
the end of section 2.0. The formulation of 22 to 24 November, which every fit of appendix A used, is appendix E. Equations keep
the tags (G1), (G2) and (F1) to (F14) of version 5, with the same roles.

**Added the same day:** the formulation is **catalogue free**, because catalogues add selection effects, which are what the model
has to avoid; the sky and the responses carry **polarisation** from the start; and what is exact and what is approximate about
linearity and additivity is stated (section 2.16).

**A fourth outside review** then found an error in the measurement of record, (F12) to (F14), and several smaller ones. Each was
checked by calculation and is corrected; one of the review's own fixes did not hold and was not taken (section 2.16).

**A cold re-verification and a fifth outside review** then found that more of version 6 did not hold. This section was
derived again on small cases, and the review was checked in the same way.
The round that decides which atoms exist could go in circles and kept wide atoms on compact light. The measurement of record,
tested channel by channel, would have left nothing determined on our fields. The closed form for a pair of receivers lacked a
term. The depth in front could come out negative. A tail for rare events broke the convexity and the linearity that other
sections rest on. Several conventions fixed too few numbers or the wrong ones. **The corrected text is version 7.** Every change
is listed at the end of section 2.0 and, with the calculation behind it, in section 2.16. Two of that review's own fixes did not
hold and were not taken.

**The target** is unchanged: 2 square degrees seen by 10 instruments, and one HEALPix cell of order 5 (3.4 square degrees) of
SPHEREx. Radio and X-ray data are to be added; no such data set is chosen yet.

### 2.0 The whole model in three lines, the principles, and the notation

Three statements. The first two are exact under the conditions of the table that follows them; the third is the general form of
what a detector records. They hold alike for a camera, a spectrograph, a polarimeter, an X-ray telescope, a radio interferometer
and a single dish.

1. **The sky is a non-negative measure** $x$ over direction $\mathbf r$, wavelength $\lambda$ and time $t$. At each point it is
   a non-negative Hermitian 2 × 2 matrix: the light there with its state of polarisation. Its trace is the intensity; light with no
   polarisation is half its intensity times the identity. It counts photons per unit collecting area, time and $\ln\lambda$. In
   that unit the intensity is the flux density divided by Planck's constant: one jansky is $1.51\times10^{7}$ photons per square
   metre and second per unit $\ln\lambda$, at every wavelength (*calculated*). A radio flux, an optical flux and an X-ray flux
   are one variable.
2. **The expected signal that reaches a detector is linear in the sky.** Each such signal $\mu_i$ of exposure $e$ has a response
   function $h_i(\mathbf r,\lambda,t)$, a 2 × 2 matrix: how much of the light at each direction, wavelength and time reaches it,
   for each polarisation.

    $$
    \mu_i \;=\; \iiint \mathrm{tr}\Big[h_i(\mathbf r,\lambda,t)\,\big(x+x^{\rm fg}_e\big)(\mathbf r,\ln\lambda,t)\Big]\;d\mathbf r\,d\ln\lambda\,dt\;+\;b_i ,
    \qquad\text{in short}\qquad \mu_e=H_e\,\big(x+x^{\rm fg}_e\big)+b_e . \tag{G1}
    $$

   $x^{\rm fg}_e$ is light that is not fixed on the sphere; $b_i$ is signal that did not come through the aperture. $h_i$ is a
   non-negative matrix for a detector that measures power (a pixel, an X-ray channel, a sample of a single dish) and a complex
   one for the correlation of two receivers (a visibility of an interferometer). For an instrument blind to polarisation it is
   a number times the identity, and (G1) reads the intensity. This is the only place the sky enters, and it enters **linearly**.
   There is one $\mu_i$ per datum, and others where the distribution of the data needs them: the total power of each receiver,
   which sets the noise of their correlation; the charge in a neighbouring or masked pixel.
3. **The recorded numbers are random, with a distribution set by those expected signals:**

    $$
    y_e\;\sim\;p_e\big(y\mid\mu_e;\ \theta\big). \tag{G2}
    $$

   The recorded number is **not** linear in the sky, and this is **not** "signal plus noise" (section 2.3). For a detector of
   photons the exact form is a Poisson draw followed by the detector,
   $p(y\mid\mu)=\sum_N p_{\rm det}(y\mid N)\,\mathrm{Poisson}(N\mid\mu)$. For a receiver of waves it is a Gaussian whose variance
   contains the power of the signal itself. "Data = response of the sky + noise" is the special case of a linear detector and of
   a noise whose distribution does not depend on the sky. The fit uses two things about $p$ and nothing else: its slope and its
   curvature in $\mu$.

| What makes (G1) exact | Holds for | Fails for |
|---|---|---|
| Light from different places of the sky is mutually incoherent | everything in scope | nothing we plan to use |
| Propagation and optics are linear in the field | every instrument, at these intensities | nothing |
| The instrument records a power, or the correlation of two receivers | cameras, spectrographs, polarimeters, X-ray telescopes, interferometers, single dishes | intensity interferometers, which are quadratic in the sky; data that a pipeline has already made non-linear (section 2.11) |

For thermal light the statement is stronger: the whole distribution of the data, not only its mean, depends on the sky only
through linear functionals of $x$ (*from memory of statistical optics, not verified by us*). So (G1) and (G2) together lose
nothing: every non-linearity and all the noise are in $p$.

**An instrument is two things: its response functions $h_i$ and its distribution $p$.** A new kind of instrument adds those two
and nothing else. No symbol of the sky changes.

**Seven principles.** Everything below is one of them applied.

1. **A few latents, common to the whole sky; as many atoms as the data ask for.** The latents are a small number of rest-frame
   spectra. They carry no label and need not match anything known. An atom is a piece of light: a place and a motion on the
   sphere, a shape (a point is allowed), non-negative weights on those few latents, each with its state of polarisation, and one
   number for each operation on its light: on its spectrum a shift, a spread and an attenuation; on its polarisation a rotation.
   No atom has a latent of its own: billions of atoms, a few latents. Compact light and diffuse light are the same kind of thing at different sizes. **Nothing in the model is a source,
   and nothing in it is defined by a kind of object.**
2. **Light adds; what lies in front of it multiplies.** Every expected signal is linear in the weights. So the fit of the weights
   is convex, and the data themselves say where an atom is missing. Attenuation and rotation enter as numbers on the path of the
   light, never as a weight, and leave every expected signal linear in the weights.
3. **The sky does not know what looks at it.** An instrument is a response function per datum and a distribution of the data. The
   response is the product of its causes, each in the frame where it is fixed. None may read celestial coordinates.
4. **A learned regularity is a prediction with a trust, never a constraint.** One predictor, shared by the whole sky and by every
   scale, predicts the light inside a cell of the tree from the light around and above it. It changes only the odds that light
   exists somewhere, which is the threshold at which the data are believed, between two bounds. It never adds light, never
   forbids light, and never touches how much light is measured. At zero trust nothing changes.
5. **The model adapts to the data: one rule of growth, and no set scale.** An atom, a latent, a spectral element, a value of the
   attenuation in front, a component of an instrument or a term of the noise exists only where the data ask for it by more than
   a stated threshold. No size, number, order of the tree or resolution is chosen by hand where the data can choose it. What is
   still chosen by hand is listed in section 2.8.
6. **What is measured is linear in the data and has no threshold.** Atoms are a sharp and compact way to hold light; they are not
   the measurement. The measurement is, at every order of the tree, the residual pushed back onto every cell, interval of
   redshift and latent, with the information that the instrument's own freedom leaves; and, from those two, the light in every
   combination of them that the data determine, first of all the differences among the four sub-cells of each cell
   (section 2.17). A signal far below the noise of any one place is measured there. No threshold, bound or prediction touches
   it. Where the data are and how they are weighted does shape it, and that is given with it, as its window.
7. **No catalogue.** Nothing that another pipeline has detected, measured or classified enters the model, the loss, the search
   for atoms or a convention: no published flux, place, redshift or map. A catalogue carries the selection of whoever made it,
   and selection is what this model exists to avoid. What exposures cannot fix is a handful of labels for the whole sky
   (section 2.10); they are attached afterwards, as is any comparison with a catalogue.

**One loss** follows: the sum of $\ln p$ over real exposures and over calibration frames, which are exposures of trivial scenes.
What was learned about the sky's regularity enters as the threshold at which light is believed (section 2.5).

| Object | What it is | Does it change with the kind of instrument? |
|---|---|---|
| The latents | $K$ non-negative rest-frame spectra $s_k$, common to the whole sky, with no label; one curve of attenuation $a$ and one curve of rotation $a_{\rm rot}$, also rest-frame and common. $K$ is not set (section 2.8) | no |
| Atoms (the sky) | place, motion, shape; redshift, spread, depth, rotation; weights $W_{nk}$ on the latents, as light that arrives, each a non-negative 2 × 2 matrix | no |
| What lies in front | a depth and a rotation at the observer, $T_0(\mathbf r)$ and $\Phi_0(\mathbf r)$, in front of all light; a non-negative depth $T(\mathbf r,z)$ and a rotation $\Phi(\mathbf r,z)$ over direction and redshift, in front of the light of larger redshift; zero at the start | no |
| Response functions $h_i$ | geometry, collecting response for each polarisation, spreading, the receiver's own sensitivity, foreground, additive terms: one state per instrument, one head per cause | **yes**: this is the instrument |
| Detector map $f_e$ and distribution $p_e$ | the non-linear map of the expected signal, and the distribution of the data | **yes**: this is the noise |
| Predictor across scales | one network shared by the whole sky and by every order of the tree | no |
| The measurement | at every order of the tree, the pushed-back residual and the information left once the instrument is free; from them the light in every combination of cells, intervals of redshift and latents that the data determine, each with its window (section 2.17) | no |

**Notation.** One alphabet for every kind of data. Greek letters are kept only where they are the standard symbol: $\lambda$
(wavelength), $\mu$ (a mean), $\sigma$ (a standard deviation), $\tau$ (an optical depth), $\phi$ (a rotation of polarisation),
$\theta$ (parameters). A complex datum counts as two real ones. Where the polarisation is not in play, read every 2 × 2 matrix as
a number: its trace for the sky, its common factor for a response.

| Symbol | Meaning |
|---|---|
| $x$; $\mathbf r$, $\lambda$, $t$ | the sky, a non-negative 2 × 2 matrix whose trace is the intensity; direction (a unit vector), wavelength, time |
| $n$, $k$; $K$ | an atom, a latent; the number of latents |
| $\mathbf r_n$, $C_n$ | place and shape (a covariance) of atom $n$ |
| $W_{nk}$, $w_{nk}=\mathrm{tr}\,W_{nk}$ | weight of atom $n$ on latent $k$, a non-negative 2 × 2 matrix: light that arrives, with its polarisation; its intensity |
| $z_n$, $\sigma_{z,n}$, $\tau_n$, $\phi_n$ | redshift, spread, depth and rotation of atom $n$ |
| $T_0(\mathbf r)$, $\Phi_0(\mathbf r)$ | depth and rotation of the layer at the observer, in front of all light |
| $T(\mathbf r,z)$, $\Phi(\mathbf r,z)$ | depth and rotation in front, per unit $\ln(1+z)$ |
| $a(\cdot)$, $a_{\rm rot}(\cdot)$ | curve of attenuation per unit depth; curve of rotation per unit rotation |
| $s_k$, $s_{nk}$ | latent $k$ in the rest frame; the same as it arrives from atom $n$ |
| $e$, $i$ | an exposure (an image, a spectrum, an observation, a track); an expected signal of it, one per datum (a pixel value, a count, a visibility, a sample) and others where the noise needs them |
| $y_i$, $\mu_i$ | the recorded datum; its expected signal before the detector |
| $h_i$, $H_e$ | response function of $\mu_i$, a 2 × 2 matrix; the same for all of exposure $e$, as an operator |
| $x^{\rm fg}_e$, $b_i$ | foreground of exposure $e$; additive term of $\mu_i$ |
| $M_{i,nk}$ | coefficient of weight $W_{nk}$ in $\mu_i$: a 2 × 2 matrix, a number times the identity for an instrument blind to polarisation |
| $f_e$, $p_e$ | the detector's map; the distribution of the data |
| $W_e$ | expected curvature of $-\ln p_e$ in $\mu_e$: the Fisher information of the expected signals (the inverse covariance, for Gaussian data). It does not read the datum |
| $\theta$, $\mathbf u_e$ | parameters of the instruments and of the noise; the vector of exposure $e$ |
| $J$; $\mathrm{pen}$, $\mathrm{trust}$ | the objective; the penalties on the instrument, the trust in the predictor |
| $g_{nk}$, $I_{nk}$, $\Lambda_{nk}$; $\mathbf g$, $\mathbf I$ | slope of the log-likelihood in $w_{nk}$, its Fisher information, and the gain of the fit from that weight (twice the log-likelihood lost without it); the first two for all unknowns |
| $k_\sigma$, $\tilde k$ | the threshold, in standard deviations, without and with the prediction |
| $c$, $o$; $m$ | a cell of the tree, its order; a channel: a cell, an interval of redshift and a latent |
| $\mathbf a$ (section 2.17) | the coefficients of a combination of channels |

**What changed from version 5, and why.**

- *The notation.* Fewer Greek symbols, and the traditional letters of statistics and signal processing.
- *The instrument is general.* Version 5 wrote the response of a pixel of a camera. Here every datum has a response function and
  every exposure a distribution, with the camera as one case beside the X-ray telescope, the interferometer and the single dish
  (section 2.3). The sky unit is stated so that it holds from radio to X-rays.
- *The noise is general, and not additive.* Version 5 abbreviated (G2), applied the detector's map to the mean without saying it
  was an approximation, and took data as independent. All three are now stated (sections 2.3 and 2.11), and the curvature $W_e$
  may couple data.
- *No set scale.* Version 5 had two populations of atoms (free ones, and ones fixed on the tree "at coarse orders"), an
  attenuation in front on "coarse cells", and switches of the computation where an atom was "much" wider or smaller than a kernel.
  Now there is one population, trial atoms at every order, and shortcuts of the computation allowed by a computed bound (sections
  2.2, 2.4 and 2.6).
- *Catalogue free.* Catalogue rows were data in the loss, trial atoms of the search, and anchors of
  the frame, of the flux scale and of the zero of the redshift. All three are gone (principle 7; section 2.10).
- *Polarisation in the primitives*, so that the sky and the instrument have the capacity before any polarisation data are added.
  The sky and every response are 2 × 2 matrices; an atom's weight is one;
  a rotation joins the attenuation on the path. For data blind to polarisation nothing changes (sections 2.2 and 2.3).
- *Linearity and additivity, stated.* The expected signal is linear, the recorded number is not; the noise is not added. The
  light's own noise is one law at every wavelength (section 2.3). Calibrated inputs are an approximation (section 2.11).

**What changed from version 6, and why** (the calculation behind each is in section 2.16).

- *Which atoms exist* (section 2.6). Version 6 gave birth on the weights fitted without the cost and removed atoms at the
  optimum under it. Its round could go in circles, kept a wide atom alive on dense compact light, and let blended light stay
  below the threshold. Both tests are now read at the weights fitted on the likelihood alone, with no cost in any fit, and
  births test the 1D likelihood-ratio gain $\Lambda^{\rm 1D}_{nk}>\tilde k^{2}$ (equal to $\max(g_{nk},0)^2/I_{nk}$ for
  fixed-variance Gaussian data, and avoiding score-vs-gain loops on Poisson counts). What that gives up is stated there.
- *The measurement of record* (section 2.17). The additive record across exposures, tiles and instruments is the unmarginalized
  normal equations $(\mathbf g,\mathbf I)$ (with strictly private parameters eliminated locally), from which the sky-only pair
  $(\mathbf g_{\rm marg},\mathbf I_{\rm marg})$ is formed. An estimate is given for a combination of channels that the data
  determine, first the differences among the sub-cells of each cell. Tested channel by channel, as version 6 had it, no cell of
  SMACS or of the LMC would have been determined. The cut between determined and not has no unit, and every reported number
  carries its marginalized window.
- *What lies in front* (F1). A layer at the observer, in front of all light, is its own term; every other layer attenuates the
  light of larger shift, whatever the sign of the shifts. Version 6 integrated from redshift zero and gave a negative depth to
  light shifted to the blue.
- *The distribution of the data* (F7). The curvature is the expected one. A tail for rare events enters the fit by reweighting
  and, on detectors that carry such a tail, the measurement by setting data apart using the core law's tail probability (never
  a Gaussian-sigma cut on low-count Poisson data). The noise of a product of two receivers has unequal real and
  imaginary parts where the sky is not faint beside the receivers.
- *A pair of receivers* (F6). The curvature of the sphere across a wide atom is kept.
- *The gate of the computation* (section 2.4). Flux is constant across sub-pixel position. Centroid and enclosed light are not,
  for the exact answer, and are compared with a reference. A merge is weighted by non-negative flux only.
- *Polarisation.* The product of kernel and collecting response is written so that it cannot go negative; turning an instrument
  separates linear polarisation only (sections 2.3 and 2.10).
- *Conventions* (section 2.10). The zero of the redshift, per group of latents; the kernel's centre, for its unpolarised part
  and before the pixel; the frame, from the cells of one order and with three rates; the curves of attenuation and of rotation,
  normalised over the wavelengths covered, with two numbers for the second; a common scale of the maps.
- *The rest-frame content of a cell* (section 2.5) is divided by the share of the latent that arrives inside $D$.
- *Two numbers corrected.* A Gaussian read at pixel centres is off by +39% and −32%, not ±18% (section 2.3). The present code
  at the budget's own count costs 190 to 630 GPU-years, not 85 (section 2.13).

### 2.1 Requirements, from the target

Two square degrees ($2.6\times10^{7}$ arcsec²), ten instruments from the ultraviolet to the mid-infrared with pixels from 0.03 to
6 arcsec, on the ground and in space, $10^{11}$ to $10^{12}$ pixel values (*estimate*); then radio and X-ray data.

1. No restriction that holds only on a small field. Geometry is not affine. Throughput, kernel and pixel size vary over the detector,
   with wavelength and from exposure to exposure. Detectors are non-linear. Some of the instrument is unknown.
2. Cost per instrument proportional to its own data; cost per area flat; the sky splits into tiles wherever the response functions
   are compact.
3. Learnable: more accurate with more data and with more diverse data, without a change of form.
4. Differentiable end to end.
5. Physics is an input or a start (header geometry, published curves, official point-source images, antenna positions, metadata, a
   cosmology), never a constraint. Exact physical modelling is not the aim; an efficient model that predicts held-out data is.
6. The expected signal is linear in the sky's weights. Everything non-linear belongs to the detector.
7. Before any experiment: state what it says about the target, and check that the test bed can show the effect in question.
8. No cost or accuracy figure is used in a plan before it is measured, and every gate names its metric.
9. **The aim**: the strongest representation that assumes neither known astrophysics nor human categories, made for
   discovery and for measuring extremely weak cosmological signals over any scale. So: no part of the model is defined by a kind of
   object; nothing reported as measured passes through a threshold, a bound or a prediction; what the instrument's own freedom
   can absorb of the sky is stated scale by scale; and what was not expected is never excluded.
10. **One sky for every kind of data.** A new instrument adds response functions and a distribution. It adds
    nothing to the sky's equations and changes no symbol; latents and atoms that exist are kept, and new ones are born only where
    its data ask.
11. **It adapts to the data.** No scale,
    number or resolution set by hand where the data can set it.
12. **Catalogue free**, because catalogues add selection effects, which are what the model has to avoid. Exposures and
    calibration frames are the only data. Catalogues come later, outside the formulation.
13. **The primitives have room for what comes next.** Polarisation is carried by the sky and by every response from the start,
    before any polarimeter is in the fit.

### 2.2 The sky: a few common latents, and atoms of light

$$
x(\mathbf r,\ln\lambda,t)=\sum_n \mathcal N\big(\mathbf r;\ \mathbf r_n(t),\ C_n\big)\;\sum_{k=1}^{K} s_{nk}(\ln\lambda)\;\mathrm{Rot}_n(\ln\lambda)\,W_{nk}\,\mathrm{Rot}_n(\ln\lambda)^{\top},
\qquad W_{nk}\succeq0,\quad C_n\succeq0 . \tag{F1}
$$

$$
s_{nk}(\ln\lambda)=\frac{1}{Z_{nk}}\;e^{-\tau^{\rm path}_n(\ln\lambda)}\;\big(s_k*\mathcal N_{\sigma_{z,n}^2}\big)\big(\ln\lambda-\ln(1+z_n)\big),
\qquad
Z_{nk}=\int_{D} e^{-\tau^{\rm path}_n}\,\big(s_k*\mathcal N_{\sigma_{z,n}^2}\big)\big(\ln\lambda-\ln(1+z_n)\big)\,d\ln\lambda ,
$$

$$
\tau^{\rm path}_n(\ln\lambda)=\tau_n\,a\big(\ln\lambda-\ln(1+z_n)\big)\;+\;T_0(\mathbf r_n)\,a(\ln\lambda)\;+\int_{z'<z_n} T(\mathbf r_n,z')\;a\big(\ln\lambda-\ln(1+z')\big)\,d\ln(1+z') ,
$$

$$
\phi^{\rm path}_n(\ln\lambda)=\phi_n\,a_{\rm rot}\big(\ln\lambda-\ln(1+z_n)\big)\;+\;\Phi_0(\mathbf r_n)\,a_{\rm rot}(\ln\lambda)\;+\int_{z'<z_n} \Phi(\mathbf r_n,z')\;a_{\rm rot}\big(\ln\lambda-\ln(1+z')\big)\,d\ln(1+z') .
$$

$\mathcal N(\mathbf r;\mathbf r_n,C_n)$ is a Gaussian on the sphere, in the tangent plane at its own place. $*\,\mathcal N_{\sigma^2}$
is a convolution in $\ln\lambda$ with a Gaussian of standard deviation $\sigma$. $W_{nk}\succeq0$ means Hermitian and
non-negative. $\mathrm{Rot}_n(\ln\lambda)$ is the rotation of the plane by the angle
$\phi^{\rm path}_n(\ln\lambda)-\phi^{\rm path}_n(\ln\lambda_{{\rm ref},n})$: the turn between the atom's reference wavelength and
$\lambda$, so that $W_{nk}$ is the polarisation that arrives at that reference wavelength (section 2.10). $D$ is the domain of
wavelengths that the data of the fit cover. **With no polarisation** every $W_{nk}$ is half of $w_{nk}$ times the
identity, the rotation does nothing, and (F1) is the scalar form $\sum_n\mathcal N\sum_k w_{nk}\,s_{nk}$ for the intensity.

| Symbol | Meaning |
|---|---|
| $\mathbf r_n(t)$ | the atom's place on the sphere, with its motion (F2). Stored as a cell of the tree and an offset in that cell's own tangent frame |
| $C_n$ | its shape: a size and two ellipticity components (no angle, so a round atom is not singular). **Zero is allowed**: an exact point |
| $z_n$ | its redshift: its light is shifted by $\ln(1+z_n)$ in $\ln\lambda$, to the red or to the blue. Zero where nothing pins it. It is a number that shifts a spectrum; it is pinned only where a narrow element or a break of a latent is seen |
| $\sigma_{z,n}\ge0$ | its spread: a spread of that shift inside the atom, in the same unit (0.001 reads as 300 km/s). Zero unless spectra resolve it |
| $\tau_n\ge0$ | its depth: how much of the curve $a$ attenuates it, at its own redshift. Zero unless the data ask for it |
| $T_0(\mathbf r)$ | the layer at the observer: it attenuates all the light that comes through direction $\mathbf r$, whatever its shift, with the curve $a$ read at the observed wavelength. Zero at the start. Its mean over the area is a convention (section 2.10), so it is that layer's difference from its mean and may have either sign |
| $T(\mathbf r,z)\ge0$ | the depth in front, per unit $\ln(1+z)$: at redshift $z$ it attenuates all the light that comes through direction $\mathbf r$ with a larger shift. The integral runs over every layer of smaller shift than the atom's, negative shifts included. Zero at the start |
| $\phi_n$ | its rotation: how much of the curve $a_{\rm rot}$ turns the plane of its polarisation, at its own redshift. Zero unless polarised data ask for it |
| $\Phi_0(\mathbf r)$, $\Phi(\mathbf r,z)$ | the rotation at the observer, and the rotation in front per unit $\ln(1+z)$: the same for the plane of polarisation as $T_0$ and $T$ are for the amount of light. Zero at the start |
| $s_k(\ln\lambda_0)\ge0$ | **the latents**: $K$ spectra of rest wavelength $\lambda_0$, common to the whole sky, with no label. Their scale is a convention: it cancels in $s_{nk}$ |
| $a(\ln\lambda_0)\ge0$ | the curve of attenuation per unit depth, in rest wavelength: learned and common to the whole sky, the same kind of object as a latent except that it removes light. One curve at the start |
| $a_{\rm rot}(\ln\lambda_0)$ | the curve of rotation per unit rotation, in rest wavelength: learned and common to the whole sky; it starts as $\lambda_0^2$, a start and not a constraint |
| $s_{nk}$, $Z_{nk}$ | latent $k$ as the atom's three operations on its spectrum and what lies in front leave it, with unit integral over $D$, the wavelengths that the data of the fit cover; $Z_{nk}$ is what normalises it |
| $W_{nk}\succeq0$ | the atom's weights on the latents, each a non-negative 2 × 2 matrix. Its trace $w_{nk}$ is the photons per unit time and collecting area **that arrive** in latent $k$ at the wavelengths of $D$; its three other numbers are the polarisation of that light, two for linear and one for circular, in the frame of north and east at the atom's place. Most weights are zero, and the polarisation is zero unless the data ask. The flux $w_n=\sum_k w_{nk}$ is the stored quantity; surface brightness is derived, for resolved atoms only |

**The latents are the $K$ spectra $s_k$ and the curve $a$, and there are no others.** They are learned, they live in the rest
frame, they carry no label, and they do not depend on the instrument, on the redshift or on the size of anything. An atom has no
latent of its own: it says how much light of each common latent arrives from its place, and which operations that light went
through.

- **What this stands for, with the fewest assumptions.** Incoherent light adds, so the sky is a non-negative sum. Between where
  light starts and where it is seen, three operations act on a spectrum, and they are the elementary ones: a **shift** in
  $\ln\lambda$, a **spread** (a convolution in $\ln\lambda$) and an **attenuation** (a multiplication by
  $e^{-\text{depth}\times\text{curve}}$). Each starts at zero and leaves zero only where the data ask (section 2.8). The sky is,
  for each latent, a non-negative distribution over place, shape, redshift, spread and depth; the atoms are its point masses.
  (This is the measure of appendix E.9, equation (R1), with the latent a label and not a vector.)
- **Readings, which no equation uses.** A shift reads as a redshift or a velocity; a spread as a spread of velocities; a depth as
  dust or gas at the atom's own place; the layer at the observer as our Galaxy's dust and gas, and the depth in front as gas
  between the galaxies further out; a rotation as the turning of polarised light by magnetised gas; a latent as a kind of emitter. The model
  needs none of these names, and is free to find that one of them is wrong.
- **The same sky from radio to X-rays.** Nothing above names a wavelength. A latent is a spectrum over all the wavelengths the
  data cover, so it says by itself how the radio, infrared and X-ray light of one kind of emission go together; light that has
  one without the others takes another latent. The curve $a$ is likewise one function of wavelength, free to hold absorption
  wherever it occurs. From 0.1 nanometre to 10 metres is 25 units of $\ln\lambda$ (*calculated*).
- **Weights are light that arrives, at wavelengths that are observed.** The three operations change the shape of a latent, never
  its amount: $s_{nk}$ has unit integral over $D$. So a weight is what the data constrain. Nothing is claimed about light that
  never arrived, nor about light at wavelengths that no instrument of the fit sees. Stored before attenuation, a weight is 26
  times the arriving light at a depth of 5 and 60 times at a depth of 10 for a blue spectrum, with no datum to hold it
  (*calculated*; third review, section 2.16). Light before attenuation is a derived extrapolation: $w_{nk}$ times the ratio of
  the integral $Z_{nk}$ without and with the attenuation.
- **Why the domain $D$, and what it costs.** This section first normalised each latent over all wavelengths. A weight then
  depended on what a latent does where nothing is observed; and at equal energy, photons at 10 metres outnumber photons at
  0.1 nanometre by $10^{11}$, so the weights of an optical fit would have changed by orders of magnitude the day radio data
  came in (fourth review, section 2.16). With $D$ that change is one factor per latent and redshift, applied once when new
  data widen $D$: $2\times10^{6}$ for light of equal energy per unit $\ln\lambda$ when $D$ grows from 0.4 to 5 micrometres to
  the whole range (*calculated*). The factor is the latent's light inside the new $D$ over its light inside the old one. So it
  is known only once the latent has elements over the new wavelengths, and it is not the same at every redshift; version 6
  called it a known factor. *Open:* where light of different latents is added (the flux $w_n$ of an atom, the content $x_c$ of a cell in
  section 2.5), photons count long wavelengths far more than short ones. The unit of those sums is not settled (section 2.11).
- **Why operations and not more latents.** A non-negative mix follows what adds. It follows a continuous change of one spectrum
  only with many latents: by copies, a depth from 0 to 3 costs 4 to 8 copies of *every* latent (*calculated*, table below). As a
  number on the atom it costs one, and the fit of the weights stays linear.
- **What lies in front is a field, not a number per atom.** Attenuation at a smaller redshift acts on all the light that passes
  through it, so it is a function of direction and redshift. Over 2 square degrees, and more so over the whole sky, the layer
  at the observer varies with direction and cannot sit in a flux scale (third review). It starts at zero; no published map enters
  (principle 7). It is the leading way in which a large-scale pattern that is not in the sky can be printed on it, which is why
  it is explicit. **No resolution is set for it:** $T$ is held as values on cells of the tree and intervals of redshift, each
  born where the data ask (section 2.8). A coarse cell has more light behind it than a fine one, so coarse values are born first.
- **The layer at the observer is its own term, and the order along the line of sight is read from the shift.** Version 6
  wrote one integral from redshift zero to the atom's. With shifts of either sign, that gives a negative depth to light shifted
  to the blue: $-0.05$ for an atom at $z=-0.001$ behind a layer of depth 0.05, whose light was then amplified. It also changes
  when the zero of the redshift is relabelled (section 2.10): by 0.11 in a path depth for a relabelling of 0.05 (both
  *calculated*, `check_cold_reverify.py` and `check_version7.py`). Here the layer at the observer acts
  on all light, and a layer at any shift acts on the light of larger shift; the second term does not change under a
  relabelling. *What this assumes:* that a larger shift means further away. It does at large distances. It does not inside the
  Local Group, where shifts are motions: the stars and the gas of the LMC field have shifts of either sign, in any order
  (section 2.11).
- **"A shape times a spectrum" is exact for one latent at one place; an atom is a shape times a mix.** In the rest frame the sky
  is a sum of $K$ such products, one per latent; the shift is what makes the observed sky not factored. The approximation is that
  one atom gives all its latents the same shape. It shrinks as more data make atoms smaller (section 2.8), and atoms may sit at
  one place with different redshifts.
- **At any spot of the sky,** the light is given as amounts of each latent along redshift, wherever the data determine them
  (sections 2.14 and 2.17).
- **A redshift can be measured only because the latents are common.** With a free spectrum per atom, any shift fits equally
  well. Template codes find photometric redshifts this way, with non-negative mixes of a dozen fixed templates (*from memory of
  the literature*); here the latents are learned and the fit is on the data of each instrument.

**Polarisation: the weight is a matrix, and nothing else changes.**

- *What it is.* $W_{nk}$ holds four real numbers where a scalar weight held one: the intensity $w$, two numbers $q$, $u$ for
  linear polarisation and one, $v$, for circular:
  $W_{nk}=\tfrac12\begin{pmatrix}w+q&u+\mathrm i\,v\\ u-\mathrm i\,v&w-q\end{pmatrix}$. It is complex and Hermitian; a real
  symmetric matrix would hold three numbers and no circular part. It is non-negative exactly when the polarised part is no
  larger than the intensity, $q^2+u^2+v^2\le w^2$ (*calculated*, `check_polarisation_and_noise.py`).
- *Still linear, still convex.* Every expected signal is linear in those four numbers, and the non-negative matrices form a
  convex set. So the fit of the weights is convex as before.
- *It costs nothing for data that are blind to polarisation.* Such data read the trace only. The polarised part is zero at birth
  and leaves zero only where data ask (section 2.8).
- *One state per atom and latent.* Polarisation that changes with wavelength is then a mix of latents with different states, or
  the rotation. The rotation turns the plane of polarisation by an angle that depends on wavelength; it leaves the intensity and
  the circular part as they are (*calculated*). Like the depth, it is one number of the atom at its own redshift and a field in
  front.
- *Why now, before any polarimeter is in the fit.* An instrument whose throughput differs by a fraction $d$ between the two
  polarisations, looking at light polarised at a fraction $P$, records a level that changes by $\pm d\,P$ as it turns: 0.1% to
  1% of that light for $d$ of 1% to 5% and $P$ of 10% to 20% (*calculated*). Zodiacal light is polarised at about that level
  (*from memory*) and is 75% to 92% of the blank level of SPHEREx (*measured*). That is a pattern at large scales that is not in
  the sky, and with scalar primitives the model has nowhere to put it. $d$ is not known to us for any of our instruments.
- *The frame.* A state of polarisation is given in the frame of north and east at the atom's place. The angle between that
  frame and the instrument's own axes, at that place, is part of the geometry (section 2.3).

**One population of atoms, at every size.** A point, a clump, a filament and a degree of unresolved light are the same equation
at different sizes. There is no diffuse component, no atom whose place or size is fixed, and no size above which light is treated
differently.

- *Where atoms are tried.* The trial atoms of the search (section 2.6) are the cells of the tree at **every** order: a Gaussian
  at the cell's centre, of the cell's size, at each redshift of a grid. Which orders hold light is found, not set. The rule
  of section 2.6 itself prefers the widest atom that explains the light. Every weight that exists passes the same threshold
  once, so one atom over an area counts once where four over its quarters count four times; and uniform light under uniform
  noise stands twice as far above the noise in an atom over the whole area as in one over a quarter of it (*calculated*,
  `check_version7.py`), so the wide atom is found first.
- *Where atoms go.* Once born, every atom is free: place, shape, redshift, spread and depth move by the same step on the
  likelihood. The step is damped in the atom's own metric: a displacement counts in units of the atom's size, a change of size
  as a ratio. So a coordinate moves only as far as the data determine it. An atom of smooth light stays where it was born because
  nothing pulls on it, not because it is of another kind.
- *Light at several redshifts in one place* is several atoms at that place. This is how unresolved light is decomposed along
  redshift wherever narrow elements let the data do so. *What it does not give:* a smooth spectrum summed over all redshifts does
  not split by redshift; there the weights are not determined and $I_{nk}$ says so.
- *Nothing is detected and nothing is a catalogue entry.* A catalogue can be derived from the atoms afterwards; it is never in
  the model.
- *A number of the search, not of the model:* the size of a trial atom relative to its cell. Equal Gaussians on a square lattice
  reproduce a flat field to $6\times10^{-2}$, $1\times10^{-4}$ and $2\times10^{-8}$ (peak to peak over the mean) for a width of
  0.5, 0.75 and 1 lattice step (*calculated*). Wider trial atoms are smoother and harder to tell apart; the ratio is set in
  test 1 (section 11.1). It does not bound what an atom becomes.

**What a latent is made of: broad and narrow elements differ only by width.**

$$
s_k(\ln\lambda_0)=\sum_j s_{kj}\;\mathcal N\big(\ln\lambda_0;\ \ell_j,\ d_j^{\,2}\big),\qquad s_{kj}\ge0,\quad\textstyle\sum_j s_{kj}=1 ,
$$

a comb of Gaussians in rest wavelength, at positions $\ell_j$ and widths $d_j$ from broad (a continuum) to narrow (a line). A
narrow element needs no integral over a bandpass: it contributes the response at its observed wavelength, exactly, including at
the edge of a bandpass. The comb has no set resolution: it is refined where the data resolve it and extended to the wavelengths
that new data bring (section 2.8). Light at different redshifts samples it finer than one channel of any instrument. *What this
does not give:* resolving power the data do not have. That a narrow element is recovered at a given width has to be shown, not
assumed.

**The three operations act on the comb in closed form.** The shift moves every element by $\ln(1+z_n)$. The spread widens every
element: $(s_k*\mathcal N_{\sigma^2})(\ln\lambda_0)=\sum_j s_{kj}\,\mathcal N(\ln\lambda_0;\,\ell_j,\,d_j^{\,2}+\sigma^2)$, exactly;
broad elements do not notice it. The attenuation multiplies by $e^{-\tau^{\rm path}_n}$, taken at each node of the sum over
wavelength in (F6); nodes are kept close enough that the exponent changes by less than 0.1 across one, an error below $10^{-3}$
(*calculated*: $0.1^2/24$). $Z_{nk}$ is one such sum. The spread is applied first and the attenuation after; the order matters
little: for a spread of 1% under a depth of 3 it moves a narrow element by 4% of its own width (*calculated*, for a curve falling
as wavelength to the power $-1.3$). Atoms are born with spread and depth at zero.

- **Positive and linear.** With places, shapes, redshifts, spreads, depths, rotations and what lies in front held, the fit of
  all weights $W_{nk}$ is convex for a likelihood that is log-concave in the signal.
- **Gradients of colour, of redshift and of depth need no special form.** A structure is several atoms; each has its own weights
  and its own depth, and its own redshift and spread where spectra resolve them. Light at two depths in one place is two atoms.
- **The number of atoms means nothing.** An atom can be split in two without changing one datum. Only light is meaningful.
- **Stored on a tree.** The key of an atom is the HEALPix cell given by its place, at the order given by its size. It is a way
  to store and to search, not a kind of atom. From the 0.4-milliarcsecond cell of order 29 to the 1.8-degree cell of order 5 is
  24 orders, and the tree goes on above it to the whole sphere. A place is a cell plus an offset, so its precision is not that of
  a cell. Tiles are cells of low order with a halo of one kernel reach.

**How many latents, and what limits the number** (*calculated* on 26 November;
`count_latents_for_curved_families.py`).

- *For light that adds, a few is exact.* A sum of things, each with its own spectrum, is a non-negative mix of those spectra.
- *A continuous change of one spectrum costs latents, unless it is one of the three operations.* The table gives how many fixed
  spectra a non-negative mix needs to follow one such change. Its metric is the worst relative error: the largest value of
  $|\text{fit}-\text{true}|/\text{true}$ over the wavelengths where the spectrum exceeds 1% of its peak, over 300 members of the
  family.

| Family | Wavelengths | Fixed spectra | Worst relative error |
|---|---|---|---|
| A change that is none of the three operations (thermal spectra over a factor of ten in temperature, no shift allowed) | 0.75 to 5 micrometres | 8 / 16 / 32 | 5.1% / 1.4% / 0.35% |
| The same | 0.4 to 5 micrometres | 8 / 16 / 32 | 24% / 6.6% / 1.7% |
| Attenuation, depth 0 to 3, by copies of one latent | 0.75 to 5 micrometres | 2 / 4 / 8 | 8.2% / 0.9% / 0.17% |
| The same | 0.4 to 5 micrometres | 2 / 4 / 8 | 43% / 5.6% / 1.05% |

*Shortcuts of this calculation:* the curve of attenuation is a power law of index $-1.3$; the fixed spectra are evenly spaced, not
placed at their best. **Nothing was calculated outside 0.4 to 5 micrometres:** how many latents a range from radio to X-rays
needs is not known.

- *The number is not set by any list of kinds of objects.* It grows by the rule of section 2.8 and is set on tuning visits.
  Published fits use six fixed spectra (SPHEREx) and 32 learned ones (the competing recipe). Our fits of 24 November decoded
  12-point spectra through 16 common templates and were no worse than free spectra (section 2.12; one 20-arcsecond box, no
  shift). An earlier count by kind of object (30 to 60) is withdrawn: kinds of objects have no role in this formulation.
- *Cost does not limit the number.* The latents are stored once. An atom keeps its non-zero weights: at most as many as it has
  independent measurements in wavelength.
- *The redshift does.* A redshift is pinned only where a narrow element or a break of a latent is seen: a power law shifted is
  the same power law, so it fits at any redshift. A smooth radio or X-ray continuum alone pins none; a line does. The more
  latents, the more mixes are possible and the more redshifts fit. So the number is set on tuning visits (section 2.8), by how
  well held-out exposures are predicted.

**Motion is part of the place.**

$$
\mathbf r_n(t)=\mathbf r_n+\mathbf v_n\,(t-t_0)+\mathrm{plx}_n\,\mathbf E(t) , \tag{F2}
$$

with $\mathbf v_n$ the motion on the sphere, $\mathrm{plx}_n$ the parallax and $\mathbf E(t)$ the parallax factor, known from the
observer's position: three numbers, zero unless the data move them. HST and JWST imaging of COSMOS are about 20 years
apart (*from memory*): light that moves at 10 milliarcseconds per year moves 0.2 arcsec.

**The redshift acts on four things; the rest frame in position.** For an emitter of $L$ photons per unit time and unit
$\ln\lambda$, of a given physical size, at transverse distance $d(z)$:

$$
\lambda=(1+z)\,\lambda_0,\qquad
\Delta t=(1+z)\,\Delta t_0,\qquad
\text{angular size}=\frac{(1+z)\times\text{physical size}}{d(z)},\qquad
w=\frac{L}{4\pi\,(1+z)\,d(z)^{2}}
\quad\Longrightarrow\quad
\frac{w}{(\text{angular size})^{2}}=\frac{L}{4\pi\,(\text{physical size})^{2}}\;(1+z)^{-3}. \tag{F3}
$$

- **The distance cancels in surface brightness.** The power is 3 for photons per unit $\ln\lambda$ and for brightness per unit frequency
  (MJy/sr, the unit of our files, and the unit of radio maps); it is 4 for energy per unit $\ln\lambda$, the textbook $(1+z)^4$.
- **The projected profile is stretched by one factor,** the same in every direction; the atom's size takes it exactly.
- **These relations render nothing.** The atom stores flux. They are used where a quantity must mean the same thing at every redshift:
  in the predictor of section 2.5, which reads the rest-frame surface brightness of the light in a cell. A point has no surface
  brightness; reading its flux as a luminosity needs $d(z)$, which the data cannot tell: a cosmology as an input, a labelling.
- **What the rest frame does not undo.** Dimming puts the outer profile under the noise (27 times fainter at redshift 2, 343 times at
  redshift 6, in photons). An inclined disc is not a stretched face-on disc, a lensed arc is not a stretched source.

**Why not a network of position and wavelength as the sky.** It would have to be sampled at the finest pitch for every instrument;
its weights are shared by every tile; nothing in it is positive, compact or linear. On the one test we have (13 Nov, appendix A.2) it
tied with Gaussian items on fidelity; the case against it is cost, locality and identifiability.

### 2.3 The instrument: a response function per datum, and a distribution of the data

**The rule that separates sky from instrument.** The sky is a function of direction on the celestial sphere, of wavelength, and
of time for what moves or varies; of nothing else. The instrument is a function of everything *except* direction on the celestial
sphere. If it could read celestial coordinates it could absorb the sky. Foregrounds are the third class: each in the frame of its
cause.

**What a datum is.** The same two objects, $h_i$ and $p$, for every kind of data.

| Kind of data | A datum $y_i$ | Its response function $h_i$ |
|---|---|---|
| Camera (CCD, CMOS, infrared array) | the value of a pixel in an exposure; on raw infrared inputs, each read of the pixel | non-negative; compact in direction, broad in wavelength |
| Spectrograph (slit, fibre, slitless, integral field) | the value of a pixel | non-negative; compact in direction, narrow in wavelength; where the light lands depends on wavelength |
| Photon counting (X-rays, far ultraviolet) | the count in a cell of detector place, energy channel and time: mostly 0 or 1, that is, a list of events | non-negative; collecting area times kernel times the redistribution in energy |
| Interferometer | one complex visibility: a pair of receivers, a frequency channel, an interval of time | complex: a fringe across the whole field of the receivers; narrow in wavelength |
| Single dish, bolometer | one sample of power in time | non-negative; the beam at the pointing of that instant |
| Polarimeter | the same data behind an analyser; or the four products of two receivers of two polarisations each | the same, with a response that differs between the two polarisations |
| Calibration frame | the same data, of a trivial scene | the same |

No row of this table is a catalogue (principle 7).

**The response is a product of causes, each in the frame where it is fixed.** For a detector that measures power, and for the
correlation of receivers 1 and 2 of datum $i$:

$$
h_i=G_i(\lambda)\;K_e\big(\mathbf p_i-\mathbf p;\ \mathbf p,\lambda\big)\;A_e(\mathbf p,\lambda),\quad \mathbf p=D_e(\mathbf r,\lambda);
\qquad\qquad
h_i=G_{i1}(\lambda)\,\overline{G_{i2}(\lambda)}\;A_{i2}(\mathbf r,\lambda)^{\mathsf H}A_{i1}(\mathbf r,\lambda)\;e^{-2\pi\mathrm i\,\mathbf B_i\cdot\mathbf r/\lambda}, \tag{F4}
$$

each taken over the time and the band of the datum. **Polarisation enters through $A$, and through the kernel where its shape
differs between the two polarisations** (below). For a detector of power, $A_e$ is a non-negative Hermitian 2 × 2 matrix: its
collecting response to each polarisation. For a receiver, $A_{i1}$ is a row of two complex
numbers, its response to a wave of each polarisation, and $A^{\mathsf H}$ is the conjugate transpose; then
$\mathrm{tr}(h_i\,x)=G_{i1}\overline{G_{i2}}\,A_{i1}\,x\,A_{i2}^{\mathsf H}$ (*calculated*). Both are written in the instrument's
own axes and turned to north and east at each direction by the geometry. A detector of power that is blind to polarisation has
$A_e$ equal to a number times the identity, and one receiver of one polarisation takes half of unpolarised light. The letters
are the same because the roles are the same:

| Role | Camera, spectrograph, X-ray telescope | Interferometer | Single dish |
|---|---|---|---|
| Geometry $D_e$: where light from $\mathbf r$ goes | the place $\mathbf p$ where it lands on the detector | the phase $2\pi\,\mathbf B_i\cdot\mathbf r/\lambda$, with $\mathbf B_i$ the separation of the two receivers at that instant | the offset of $\mathbf r$ from the axis of the beam at that instant |
| Collecting response $A$, for each polarisation | collecting area, exposure time, filter, vignetting, mirrors, atmosphere, analysers | the response of each receiver to a wave of each polarisation from $\mathbf r$ (complex), in the receiver's own frame | the beam, for each polarisation |
| Spreading $K$ | the kernel: optics, atmosphere, the pixel's own area, charge diffusion, coupling between pixels; for X-rays also the redistribution in energy | none in direction; the average over the datum's time and band | the time constant of the detector |
| The receiver's own sensitivity $G$ | pixel sensitivity and its dependence on wavelength, fringing included | a complex gain per receiver, frequency and time: electronics, atmosphere, ionosphere | gain and bandpass |
| Foreground $x^{\rm fg}_e$: through the aperture, not fixed on the sphere | zodiacal light (direction from the Sun, time), airglow and moonlight (horizon), stray light (telescope) | emission of the atmosphere; interference from the ground and from satellites | atmosphere, ground seen by the far sides of the beam |
| Additive $b_i$: never through the aperture | offsets, dark current, read-ordered patterns, particles | offsets of the correlator | power of the receiver itself |

**The chain of the geometry.** Known steps are exact; learned steps are displacements that start at zero.

| Step | Frame reached | Exact or learned | Numbers |
|---|---|---|---|
| 0 | celestial unit vector at a reference epoch | exact | none |
| 1 | apparent direction at the datum's time: motion (F2), parallax, aberration | exact (aberration changes the scale of a 1-degree field by up to 0.36 arcsec) | none |
| 2 | telescope or receiver frame: angle from its axis; for a pair of receivers, their separation $\mathbf B_i$ from their positions and the rotation of the Earth; for polarisation, the angle between the instrument's axes and north at each direction | exact rotation on the sphere, in double precision | 3 per exposure, from the header; receiver positions |
| 3 | focal plane | learned map of field angle, wavelength and the exposure's vector (focus, flexure, temperature); on the ground it includes refraction, which reads the horizon frame and wavelength (about 2 arcsec across 1 degree at 45 degrees from the zenith) | one map per instrument |
| 4 | detector: chip, column, row | placement of each chip (shift, rotation, tilt), slow in time; then pixel-level terms | a few per chip |

$D_e$ is the composition of these steps. It is not affine. The header solution with its distortion is its start. The phase of a
pair of receivers is exact on the sphere at the atom's own place: no flat-sky term is added or corrected. Across a wide atom the
sphere curves away from the tangent plane, which adds a term along the line of sight; (F6) keeps it.

**The kernel of a detector that measures power.** With $\mathbf d=\mathbf p_i-\mathbf p$ the offset from where the light lands:

$$
K_e(\mathbf d;\mathbf p,\lambda)=K_0(\mathbf d)+\sum_{q=1}^{Q}c_q(\mathbf p,\lambda,\mathbf u_e)\,K_q(\mathbf d),
\qquad \sum_i K_0(\mathbf p_i-\mathbf p)=1,\quad \sum_i K_q(\mathbf p_i-\mathbf p)=0\ \ (q\ge1)\quad\text{for every }\mathbf p . \tag{F5}
$$

- **A kernel that differs between the two polarisations.** The $c_q$ are numbers where the kernel is the same for both
  polarisations. Where it is not, they are Hermitian 2 × 2 matrices, with a polarised part that is zero unless polarised data
  ask, and the product $K_eA_e$ in (F4) is read as $A_e^{1/2}K_eA_e^{1/2}$: Hermitian, and non-negative wherever $K_e$ is.
  (Version 6 read it as the Hermitian part of the product, which can be negative for two non-negative factors: least eigenvalue
  $-0.059$ for an analyser and a coefficient of 0.5, $-0.0006$ for 0.05; *calculated*,
  `check_outside_review_27nov.py`.) One number per offset cannot move the centre of one
  polarisation against the other, nor give the two different shapes; a matrix coefficient on a shape term does both and leaves
  the totals alone (centres at $+0.05$ and $-0.05$ of the kernel's width for a coefficient of 0.05, *calculated*,
  `check_fourth_review.py`). The first form of this section said that polarisation enters through $A$
  alone; it could not hold these, which are leading errors of polarisation measurements with radio and microwave telescopes
  (fourth review, section 2.16; *from memory*). For a pair of receivers they are already in $A_{i1}(\mathbf r,\lambda)$, which
  is a function of direction.
- **One state per instrument.** Every factor is a head of one state network that reads the exposure's learned vector
  $\mathbf u_e$ (about 32 numbers), its metadata (airmass, parallactic angle, exposure time, temperatures, Sun and Moon angles),
  and feature grids attached to each frame at several resolutions. Each grid has an amplitude that starts at zero (section 2.8).
  The start of each head is the physics we are given: header geometry, published curves, official point-source images, receiver
  positions, published beams.
- **Optics are read where the light comes from; the detector where it lands.** A kernel indexed by the receiving pixel does not
  conserve flux where the kernel changes over the field (version 4's error).
- **The kernel is already integrated over the pixel.** That is what the sums in (F5) say: the flux of a point does not depend on
  where it falls inside a pixel. A Gaussian merely evaluated at pixel centres fails this by +39% and −32% for a width of 0.35 pixel
  (*calculated*: the sum is 1.388 at a pixel centre and 0.676 at a corner; ±18% is the figure along one axis, which version 6
  quoted for both). An official effective kernel already contains the pixel and must not be integrated again. *What the sums do
  not say:* the centroid of a point and its light inside a fixed aperture do depend on where it falls in a pixel, for the exact
  kernel too (section 2.4).
- **Flat fields and photometry agree by construction.** The foreground goes through the same integral as the sky, so it picks up
  the pixel's solid angle $|\det\partial D_e/\partial\mathbf r|^{-1}$ (2.4% at stake on SPHEREx, *measured*). Pixel size that
  varies over the field needs no parameter.
- **Fringes are explicit and cheap.** An airglow line is a narrow element of the foreground; its fringe pattern is $G_i$ at the
  line's wavelength times the line's strength in that exposure.
- **Throughput, geometry and kernel are still the total, the centre and the shape of one response.** Factoring by cause adds no
  freedom; it says in which frame each part is smooth.
- **The polarisation of an instrument is a head like the others,** fixed in the instrument's own axes, with an amplitude that
  starts at zero: at the start an instrument is blind to polarisation unless it was built to measure it. Turning the instrument
  about its axis is what tells its own linear polarisation from the sky's (section 2.8). It tells nothing about circular
  polarisation, which a turn leaves as it is (section 2.10).
- **Calibration frames are exposures of trivial scenes**: a dark is the scene zero, a flat a free smooth field. An observation
  of a calibrator is an exposure of the sky like any other: that its light is a point is found, not assumed. Inputs as raw as
  each archive allows.
- **One network family for all instruments of one kind,** with the instrument as an input, is the bold reading; one network per
  instrument, of one architecture, is the safe one. Sharing is a test.

**One atom in one datum.** Whatever the instrument, the expected signal is linear in the weights:

$$
\mu_i=\sum_{n,k}\mathrm{tr}\big[M_{i,nk}\,W_{nk}\big]+\big[H_e\,x^{\rm fg}_e\big]_i+b_i ,
\qquad
M_{i,nk}=\iint \mathrm{Rot}_n^{\top}\,h_i(\mathbf r,\lambda)\,\mathrm{Rot}_n\;\mathcal N\big(\mathbf r;\mathbf r_n,C_n\big)\;s_{nk}(\ln\lambda)\;d\mathbf r\,d\ln\lambda . \tag{F6}
$$

The operations on the atom's light and what lies in front act inside this one integral, through $s_{nk}$ and $\mathrm{Rot}_n$ of
(F1). $M$ is the only object that ties the sky to an instrument. For an instrument blind to polarisation it is a number times
the identity, and $\mathrm{tr}[M_{i,nk}W_{nk}]$ is that number times $w_{nk}$. It has a closed form in direction for both cases
of (F4), because an atom is a Gaussian.

- *A detector that measures power, an atom smaller than the scale on which $A_e$ and the kernel change.* With
  $G_i(\lambda)=\sum_l G_{il}\,F_l(\lambda)$ (a few patterns in wavelength, $F_0\equiv1$) and $c_0\equiv1$:

  $$
  M_{i,nk}=\sum_l G_{il}\sum_{q=0}^{Q}S_{nk,lq}\;\big(K_q*\mathcal N_{C_{en}}\big)\big(\mathbf p_i-\mathbf p_{en}\big),
  \qquad
  S_{nk,lq}=\int s_{nk}(\ln\lambda)\,F_l(\lambda)\,A_e(\mathbf p_{en},\lambda)\,c_q(\mathbf p_{en},\lambda,\mathbf u_e)\,d\ln\lambda ,
  $$

  with $\mathbf p_{en}=D_e(\mathbf r_n)$ and $C_{en}=D'_eC_nD_e'^{\top}$, $D'_e=\partial D_e/\partial\mathbf r$ at the atom. The
  integral over wavelength is done once, in flux space, and what is left is $Q+1$ spatial patterns. The cost does not depend on
  the number of wavelengths, and a kernel that depends on the atom's spectrum comes for free. Where $D_e$ depends on wavelength
  inside a band (refraction, a disperser), the landing place is taken per latent, or per node of wavelength for a spectrograph.
  For photon counting, the redistribution in energy is one more factor inside $S$. Written here for a detector blind to
  polarisation. With $A_e$ a matrix, $S$ is one too, and the rotation stays under the integral, since it depends on wavelength:
  $S_{nk,lq}=\int s_{nk}\,F_l\;\mathrm{Rot}_n^{\top}A_e^{1/2}c_q\,A_e^{1/2}\,\mathrm{Rot}_n\,d\ln\lambda$.
- *A pair of receivers.* The integral over direction of a Gaussian against a fringe is a Gaussian in the separation:

  $$
  M_{i,nk}=\int s_{nk}(\ln\lambda)\;G_{i1}\overline{G_{i2}}\;\mathrm{Rot}_n^{\top}A_{i2}^{\mathsf H}A_{i1}(\mathbf r_n,\lambda)\,\mathrm{Rot}_n\;
  \frac{\exp\!\big(-2\pi^{2}\,\mathbf b_\perp^{\top}C_n\,Q^{-1}\,\mathbf b_\perp\big)}{\sqrt{\det Q}}\;e^{-2\pi\mathrm i\,\mathbf B_i\cdot\mathbf r_n/\lambda}\;d\ln\lambda ,
  \qquad Q=1-2\pi\mathrm i\,b_\parallel\,C_n ,
  $$

  with $\mathbf b_\perp$ the separation $\mathbf B_i/\lambda$ projected on the plane of the sky at the atom,
  $b_\parallel=\mathbf B_i\cdot\mathbf r_n/\lambda$ its part along the line of sight, both in wavelengths, and the receivers'
  responses taken at the atom's place. $Q$ is a 2 × 2 matrix (1 is the identity): the curvature of the sphere across the atom.
  It is one for a point, and for any atom seen by a pair with no separation along the line of sight. Version 6 left it out. It
  matters once $2\pi b_\parallel$ times the square of the atom's size nears the gate of section 2.4: 0.005 radian of phase for
  an atom of 1 arcmin at $10^{4}$ wavelengths along the line of sight. For an atom of 17 arcmin (standard deviation) seen by a
  pair separated by 50 wavelengths across and $10^{4}$ along, the integral on the sphere is 0.376 at $+0.445$ radian; without
  $Q$ the form gives 0.291 at zero, and with it 0.376 at $+0.445$ (*calculated*,
  `check_outside_review_27nov.py`; an elongated atom in `check_version7.py`). The next term, of fourth
  order in the atom's size, is left out (section 2.11). $\mathbf B_i$ turns during the time of the datum, and the expression is averaged over that time
  as it is over the band. A round atom 1 arcsec wide (full width at half maximum) is seen at 99%, 43% and 0% of its flux by
  pairs separated by $10^{4}$, $10^{5}$ and $10^{6}$ wavelengths (*calculated*): each pair reads the sky at its own scale.

*What is and is not built.* The first form is the one our code approximates (appendix E). The second, and photon counting, are
written here and nowhere else: no radio or X-ray datum has been through any of our code.

**The detector and the noise: where non-linearity and the unknown live.**

$$
y_e\;\sim\;p_e\big(\,\cdot\mid f_e(\mu_e);\ \theta\big),
\qquad
W_e=\mathrm E_{\,y\mid\mu_e}\!\Big[-\frac{\partial^{2}\ln p_e}{\partial\mu_e\,\partial\mu_e^{\top}}\Big] . \tag{F7}
$$

$f_e$ is a learned map of the *model's* signal, with unit slope at low signal and an amplitude that starts at zero. $p_e$ is the
distribution of the recorded numbers. The fit reads the data through two objects only: the slope
$\partial\ln p_e/\partial\mu_e$ and the expected curvature $W_e$, which is the Fisher information of the expected signals and
does not read the datum. (Version 6 wrote the second derivative itself. For counts that is $y_i/\mu_i^{2}$: zero in every empty
cell, and a fit weighted by it returns a level of 1.10 where the true level is 0.10; *calculated*,
`check_cold_reverify.py`.) For independent Gaussian data of variance $V_i$ they are
$(y_i-\mu_i)/V_i$ and $1/V_i$; for counts, $y_i/\mu_i-1$ and $1/\mu_i$; for Gaussian data of covariance $N_e$,
$N_e^{-1}(y_e-\mu_e)$ and $N_e^{-1}$.

| Kind of detector | The exact chain | Why it is not "signal plus noise" | What $f$ and $p$ hold |
|---|---|---|---|
| CCD | photo-electrons are a Poisson draw; charge spreads and is transferred; an amplifier adds read noise, a gain and a digitisation | the variance is the mean; the detector acts on the counts, after the draw | variance from the model's signal. $f$: count-rate non-linearity, saturation level, spreading of charge with signal, trails of transfer loss. A learned tail for cosmic rays |
| CMOS | the same, with an amplifier per pixel | gain and read noise differ from pixel to pixel; some pixels jump between two levels | gain and read noise per pixel in $\theta$; a two-level term where the data ask |
| Infrared array | charge accumulates and is read many times without a reset | the reads of one pixel share the same electrons: they are correlated; a calibrated slope is neither Poisson nor Gaussian | on raw inputs, the likelihood of the ramp ($W_e$ couples the reads); on slopes, a variance from the model |
| Photon counting | each photon is recorded with a place, an energy channel and a time | few counts: Poisson exactly, strongly skewed; two photons in one read count as one | Poisson, exactly. $f$: pile-up and dead time |
| Interferometer | the voltages of two receivers are multiplied and averaged | Gaussian, but its noise is set by the powers themselves, the sky's own included: the covariance of two averaged products is the product of the corresponding expected products over the number of modes (below); errors of gain multiply the signal; interference | a complex Gaussian with that covariance from the model, a 2 × 2 block of $W_e$ per visibility; it takes the two total powers as further expected signals; a learned tail for interference |
| Single dish, bolometer | power is averaged over a band and a time | its variance is the square of the total power over the number of modes; slow drifts couple the samples | a Gaussian with variance from the model's total power; $W_e$ couples samples in time |

- **The light's own noise is one law at every wavelength.** For light counted over $m$ independent modes (bandwidth times time,
  times the modes of space and of polarisation that the detector takes in), the variance of the count is

  $$
  \mathrm{Var}[N]=\mu+\frac{\mu^{2}}{m}
  $$

  (*calculated* by simulation of thermal light, `check_polarisation_and_noise.py`; the law itself is
  *from memory of statistical optics*). The first term is photon noise; the second is the noise of a radio receiver. Which one
  rules is set by the photons per mode, $\mu/m$: 446 for a receiver at 30 K and 1.4 GHz, $3\times10^{-15}$ for zodiacal light at
  1 micrometre (*calculated*; the brightness of zodiacal light *from memory*). Neither term is independent of the signal, so
  even a perfect detector has no additive noise. Here $\mu$ counts everything that reaches the detector, the receiver's own
  power included.
- **For a product of two receivers the same law has two parts.** With $P_1$ and $P_2$ the total powers of the two receivers,
  $\mu$ their expected product and $m$ modes, the real and the imaginary part of the averaged product have variances
  $(P_1P_2\pm\mathrm{Re}\,\mu^{2})/2m$ and covariance $\mathrm{Im}\,\mu^{2}/2m$ (*calculated* by simulation: 0.113, 0.043 and
  $+0.036$, against 0.113, 0.043 and $+0.036$ from the law; `check_version7.py`; the law itself is *from
  memory of the literature*). Version 6 gave both parts the variance $P_1P_2/2m$, 0.078 in that case, which holds only where
  the sky is faint beside the receivers. One receiver against itself is the single dish: $P^{2}/m$.
- **Where the variance follows the signal, the slope is $(y-\mu)/V$ and the curvature $1/V$, with $V$ from the model. For the
  laws that light obeys this is exact.** Poisson counts, counts of thermal light over $m$ modes (variance $\mu+\mu^{2}/m$) and a
  power averaged over $m$ modes (variance $\mu^{2}/m$) are laws whose exact slope is $(y-\mu)/V$ and whose exact information is
  $1/V$ (*calculated*: 1.00 in simulation at 1 and at 10 modes, `check_outside_review_27nov.py`). A
  Gaussian of the same variance, read literally, is another law: its slope has a second term in $(y-\mu)^{2}$, and it claims 3
  times that information at one mode and 1.2 times at ten, taken from the scatter of the data. The light does not carry it
  (the fifth review asked for that term; not taken). So "a Gaussian with variance from the model" in the table means this slope
  and this curvature, never the Gaussian's own. For a detector that adds read noise to a few counts it is the best slope that
  is linear in the datum, not the exact one (section 2.11).
- **A tail for rare events, and how it enters.** A distribution with a tail is not log-concave: for a tail of 1% that is 20
  times wider than the core, the second derivative of $-\ln p$ is $-1.02$ and $-3.43$ at residuals of 3.5 and 4 standard
  deviations (*calculated*). The convexity of the weights (section 2.6) and the linearity of the measurement (section 2.17)
  both rest on what version 6 did not say. *In the fit,* each datum's slope and curvature are those of the core law times the
  probability, read from the residual of the previous round, that the datum is not a rare event: a fit by reweighting, in which
  every round is convex. *In the measurement,* only on detectors whose distribution carries a rare-event tail (never on Poisson photon-counting data,
  where a single real photon at background $\mu=0.01$ stands at $9.9$ standard deviations and would be discarded; *calculated*,
  `check_version7b.py`), the weight of a datum may depend on that datum in one way only, by leaving it
  out: data whose upper-tail probability under the core law at the fit of fold C falls below a stated threshold (for a Gaussian
  core, residual above $t$ standard deviations) are set apart, and the others enter with the core law. Setting apart reads the
  datum's own noise. On a Gaussian core, a cut on one side at $t$ moves the mean of what is left by $-1.3\times10^{-4}$ standard
  deviations per datum at $t=4$, which equals its own standard error over $6\times10^{7}$ data, and by $-1.5\times10^{-6}$ at
  $t=5$ ($4\times10^{11}$ data; *calculated*). So $t$ is 5 or more, and the shift is computed from the core law and added back
  (assuming fold C's residual is small compared with $t$; at a $2\sigma$ misfit the shift is $3{,}000$ times larger). Hits
  fainter than the cut stay in the data (section 2.11).
- **The variance comes from the model's signal, never from the datum** (standing rule: a variance taken from the data biases the
  fit downward).
- **The model's own error is a term of the noise.** A term proportional to $\mu^2$ stands for the error of the kernel and of the
  throughput, with one coefficient per instrument learned on tuning visits (section 2.7). It keeps a kernel that is 0.3% wrong
  from giving birth to false atoms on a core seen at a signal-to-noise ratio of 5,000, where that error is 15 standard deviations
  of the photon noise (third review, section 2.16). It falls by itself as the kernel improves; it is not a schedule.
- **Four approximations, stated** (section 2.11). (a) $f_e$ acts on the expected signal, where the exact chain draws first and
  then applies the detector. (b) The model's own error is taken as independent from datum to datum, where the error of a kernel is
  the same over a whole core. (c) Data are independent unless a coupling is opened in $W_e$. (d) The data are each archive's
  calibrated products, which a pipeline has already made non-linear in what the detector recorded; (G1) and (G2) are exact on
  raw data only.
- **A coupling between data is a term of the noise like any other,** born by the rule of section 2.8: neighbouring pixels of a
  resampled image, successive reads, samples in time, receivers that share a disturbance. For the aim this is the term that
  matters most. Noise that is taken as independent and is not does not average down as assumed, and the covariance of the
  measurement (section 2.17) then comes out too small at large scales.
- **The terms of the noise read the model and the detector's own coordinates, not the data,** so they cannot fit noise. The order
  in which they are opened is the ladder of appendix E.5.
- Pixels flagged as saturated stay dropped by the loader (standing rule): a calibrated slope may rest on earlier unsaturated
  reads, so a flag alone is not a measurement of "at least this bright"; that likelihood belongs to raw ramps.

### 2.4 Computing (F6): one contract, and shortcuts allowed by a bound

**Contract, for every kind of instrument.** Linear in the weights; exact transpose; no sky grid; nothing resampled; the total of
an atom in an exposure is kept exactly.

**No switch on size.** (F6) is one integral. Version 5 switched between three ways of computing it where an atom was "much"
smaller or wider than a kernel, with no number given. Here a cheaper form may be used for a datum only where both hold:

- its computed error is below a stated fraction of that datum's standard deviation in $p$, which includes the model's own error;
- it keeps the atom's total in that exposure exactly, so that its error has zero sum.

The second condition is the one the aim needs. An error of a tenth of a standard deviation in every datum, of one sign, is 100
standard deviations of a sum over a million data (*calculated*); an error of zero sum cannot add up over an area. The cheaper
forms are: an atom far smaller than the kernel taken as a point; atoms far smaller than a kernel summed, inside one cell of the
tree, into one atom *for that exposure* (the sum of their fluxes in that exposure, $\sum_{n,k}S_{nk,lq}\,w_{nk}$ for each
pattern $(l,q)$; a mean place and a total covariance weighted by the non-negative fluxes of $l=0$, $q=0$ alone; error of third
order); an atom far wider than the kernel read datum by datum as its value times
$A_e$ times the solid angle of the datum. Which form is used follows from the data's own noise, exposure by exposure. The
patterns other than the first carry signed coefficients, and a mean place weighted by signed numbers can fall outside the cell,
with a variance below zero ($-19$ and $-360$ for 1 and $-0.9$ at $-1$ and $+1$, *calculated*): version 6 weighted by all of
them, and by a coefficient that depends on the datum. The sum is
taken after the three operations, in the exposure's own fluxes: atoms of different redshift, spread or depth cannot be merged by
their weights (third review, section 2.16). A 6-arcsecond pixel holds hundreds of fine atoms and reads their sum, never each of
them.

**A detector that measures power: two candidates.** What must be computed is $K_q*\mathcal N_C$ at exact offsets, and its
transpose. The size $C$ is a coordinate: the atom's size and the kernel's add (equation (7) of appendix E is the same object).

| | Gaussian basis | Free-form basis |
|---|---|---|
| $K_q$ | fixed stencils of Gaussians at several sizes; signed coefficients | tabulated functions at a finer pitch than the pixel, started from the official kernels |
| $K_q*\mathcal N_C$ | closed form: sizes add | atoms are placed on the exposure's own detector grid with a small Gaussian, then one Fourier transform per $q$ |
| Pixel integration | a 2 × 2 or 3 × 3 sub-pixel stencil per component (18% becomes $10^{-4}$, *calculated*) | built into the tabulated function |
| Known weakness | 40 signed Gaussians reached 0.5% to 1.2% (a relative root-mean-square error; not our gate's metric) on NIRCam; positive ones fail | the placing identity is exact only in the continuum: sampled and truncated it leaves aliases (about $6\times10^{-4}$ at the native Nyquist frequency for one proposed setting, *astra's calculation, checked*); cost independent of the number of atoms but not of the kernel's reach |
| Speed | not measured | not measured |

**Gate for either:** maximum error at most $10^{-3}$ of the peak; *and* the flux of a point constant across sub-pixel position,
to rounding; *and* its centroid and its light inside a fixed aperture equal to those of the directly integrated reference at
every sub-pixel position; *and* the transpose exact to rounding. Version 6 asked for centroid and enclosed light to be constant
too. The exact answer is not: for a pixel-integrated Gaussian 0.35 pixel wide the first moment moves by ±0.028 pixel with
sub-pixel position, and at 0.5 pixel wide the light in the central three pixels goes from 0.977 to 0.997 (*calculated*,
`check_cold_reverify.py`). Only a wrong calculus would have passed. **Choice:** by measurement on the same kernel, sky, wavelength nodes
and target; forward and transpose timed apart; sparse and crowded scenes; memory and tile edges included (section 11.1, test 1).

**A pair of receivers.** The closed form of section 2.3 costs atoms times visibilities. The published alternative places the
atoms on a grid, takes one Fourier transform per frequency and reads the visibilities off it (*from memory of the literature;
not verified by us*); it obeys the same contract. A visibility sees the whole field of its receivers, so the weights of that
field do not split into independent tiles for this instrument: the tiles share its residual, which is transformed back once per
round, after which each tile reads its own part. **Not built, not measured.**

**Photon counting.** The data are events. The log-likelihood is the sum over events of $\ln\mu$ at the event, minus the expected
total, which is one number per atom. So the cost of the likelihood and of its slope follows the number of events, not the
number of cells or of energy channels. The information $I_{nk}=\int M^{2}/\mu$ is an integral over the detector, not a sum over
events: summed over events it would read the data, as the second derivative does (section 2.3). **Not built, not measured.**

### 2.5 What ties the atoms: one predictor across scales, and trust

Nothing in section 2.2 relates one atom to another, and stage one needs nothing more. What is learned about the regularity of the
sky is one statement: **light at one scale predicts light at the next finer scale.** It names no object. Compact light puts all
the light of a cell in one sub-cell; diffuse light spreads it evenly; most of the sky is in between.

**The content of a cell.** The tree is used as a detector. A channel $m=(c,Z,k)$ is a cell $c$ of the tree, at any order, an
interval $Z$ of redshift and a latent $k$. The light of the atoms in it is linear in their weights:

$$
x_m=\sum_n w_{nk}\;\mathrm{share}_n(c)\;\mathbb 1[z_n\in Z],
$$

with $\mathrm{share}_n(c)$ the share of atom $n$ inside cell $c$. The weights are light that arrives, so this is what the data
constrain; spreads and depths are not read (section 2.11). In rest-frame units it is divided by the cell's solid angle and by
the share of latent $k$ that arrives inside $D$ from that redshift (over a fixed rest-frame reference band, so unobserved
wavelengths outside $D$ cannot blow up the ratio; section 2.11), and multiplied by $(1+z)^{3}$ (F3): a surface brightness
per latent that means the same thing at every redshift, for any kind of light. The share is a closed form of the comb. Without
it the same emitter would count differently by redshift: a latent centred at 1 micrometre has 0.97 of its light inside 0.4 to
5 micrometres at redshift 0 and 0.25 at redshift 6 (*calculated*; fifth review). $x_c$ is the cell's total over $Z$ and $k$.

**The predictor.** One network $P$, shared by the whole sky and by every order, gives how the light of a cell $c$ is expected to
fall among the channels $m'$ of its four sub-cells, from the rest-frame content of the cell and of its neighbours, written
$\mathrm{ctx}_c$:

$$
\bar x_{m'}=x_c\;P\big(m'\mid\mathrm{ctx}_c\big),\qquad P\ge0,\quad\sum_{m'}P\big(m'\mid\mathrm{ctx}_c\big)=1 . \tag{F8}
$$

- **Scale is factored out,** which was version 2's point: the same network serves every order, from degrees to milliarcseconds.
  So are flux (the prediction is a split of the cell's own light) and redshift (the channels are in the rest frame).
- **It is the predictor across scales that version 2 named and did not build,** now inside the model.
- **It adds no latent.** It speaks only in the $K$ common ones.
- **It does not know the instrument.** It reads the sky's own light, so radio and X-ray data change what it is trained on and
  nothing in its form.

**The tie: the prediction changes the odds that light exists, and nothing else.** An atom has a key: the cell $c'$ of the tree
given by its place, at the order $o$ given by its size; $c$ is the parent of that cell. For light there in the interval $Z$ of
redshift and in latent $k$, that is, in channel $m'=(c',Z,k)$, the prediction gives the share $P(m'\mid\mathrm{ctx}_c)$, and
ignorance gives

$$
P_0(m')=\frac14\;\frac{x_c\,\mathrm{mix}_c(Z,k)+\sigma_c\,\mathrm{mix}_{\rm all}(Z,k)}{x_c+\sigma_c} :
$$

equal shares among the four sub-cells, each with the cell's own mix of redshift and latents, $\mathrm{mix}_c$, drawn towards the
mix of the whole area, $\mathrm{mix}_{\rm all}$, as the cell's light $x_c$ falls below its standard deviation $\sigma_c$. (This
form of the draw is a first choice, to be fixed with the first run.) $\mathrm{mix}_{\rm all}$ is positive everywhere, so $P_0$
is never zero. The prediction moves the threshold at which the data are believed:

$$
\tilde k^{2}=\min\Big\{\max\Big[\,k_\sigma^{2}-2\,\mathrm{trust}_o\,\ln\frac{P(m'\mid\mathrm{ctx}_c)}{P_0(m')}\ ,\ k_{\min}^{2}\Big],\ k_{\max}^{2}\Big\},
\qquad k_{\min}\le k_\sigma\le k_{\max} . \tag{F9}
$$

An atom may exist where the data ask for it at $\tilde k$ standard deviations of its own noise (section 2.6); with the
predictor off, $\tilde k=k_\sigma$.

- **This is the rule of prior odds.** For Gaussian noise, an atom whose prior probability is raised by the factor $P/P_0$ is
  accepted at $\tilde k^2=k_\sigma^2-2\ln(P/P_0)$ (*calculated*). The trust, one plain number per order, is the exponent on those
  odds: at zero the prediction is ignored, which is stage one; at one it is taken at face value. At $k_\sigma=5$ and full trust,
  light expected 10 times more than ignorance may exist at 4.5 standard deviations, 1,000 times more at 3.3, and 1,000 times less
  at 6.2. The trusts are set on tuning visits (section 2.7).
- **It never adds light, and never forbids it.** Whatever the prediction, the data have to ask at $k_{\min}$ standard deviations
  or more, and light that was not expected exists at $k_{\max}$ at the latest. The second bound is what discovery needs: the
  unexpected is dearer, never excluded. $k_{\min}$ is set by the rate of false births accepted where the prediction is on;
  $k_{\max}$ by how late the unexpected may be seen. Nothing is born where $I_{nk}=0$, where no datum sees that light.
- **It never touches how much light is measured.** The threshold decides which atoms exist. Their weights are fitted on the
  likelihood alone (section 2.6), and what is measured is built so that it does not depend on which atoms exist (section 2.17).
- **One split, at the atom's own order.** Summed over all orders, the prediction piles up: compact light gains up to $\ln4$ at
  each order (27.7 over 20 orders), and smooth light loses at every order finer than itself ($-0.43$ per order for a predicted
  split of 0.7, 0.1, 0.1, 0.1) only because other light in its cell is compact (*calculated*; third review, section 2.16).
- **A share of light is not a probability that light exists** (fifth review; argued, not calculated). $P$ says how the light
  of a cell is split. A bright place in one sub-cell therefore lowers the share of the three others and raises their
  threshold, to 5.8 standard deviations from 5 for a share of 0.003 at full trust, however much light the cell holds. The
  effect is bounded by $k_{\max}$, is absent at zero trust, and does not reach the measurement of section 2.17. Whether the
  odds should instead read the amount of light predicted against the noise is to be settled before test 4 (section 11.1).
- **Clustering in place and redshift is used with no object named:** where coarse light sits at one redshift in one latent, fine
  light at that redshift and in that latent may exist at a lower threshold. At coarse orders the same predictor, over place and
  redshift, is the model of large-scale structure. That space is observable; reading it in comoving coordinates needs $d(z)$.
- **It is learned from the fitted tables of many tiles,** by the Poisson log-likelihood of the split,
  $\sum_c\sum_{m'}x_{m'}\,\ln P(m'\mid\mathrm{ctx}_c)$: how well the finer light is predicted from the coarser. This is a
  separate objective from (F9), which is how a prediction enters a fit.
- **It compresses:** the sky is its coarse content plus what the predictor fails to predict.
- *Limits.* The cells are fixed, so a structure cut by a cell edge is predicted less well than one inside a cell; this only moves
  thresholds, since atoms render at their exact places. A predictor trained on tables that were fitted with it on may feed on
  itself; the reference is always the fit at zero trust (section 11.1, test 4). Nothing here has been run, and the test of
  13 Nov (appendix A.2) was of a learned profile per item, which is not this.

**Three products, kept apart.** The *measurement of record* (section 2.17): the light of the cells of the tree in every
combination that the data determine, linear in the data, of which the atoms are the sharp part. The *continuation*: the predictor's output below the scale the
data reach, reported apart and never mixed into the measurement. The *surprise map*: held-out data the model does not predict,
and cells whose content the level above does not predict.

### 2.6 Inference: the data's own optimality condition

**The objective**, on training exposures, over atoms, what lies in front, the instruments and their noise $\theta$, and the
latents:

$$
J=-\sum_{e\,\in\,\text{train}}\ln p_e\big(y_e\mid f_e(\mu_e);\ \theta\big)\;+\;\mathrm{pen}(\theta),
\qquad\text{on the weights that exist: those with}\quad \Lambda_{nk}\ge\tilde k_{nk}^{2}. \tag{F10}
$$

The first term is the likelihood, the same line for every kind of data. $\mathrm{pen}$ holds the penalties on the amplitudes of
the instrument. The vanishing penalties that only fix a convention (total size, depth and spread, section 2.10) are not written.
**Which weights exist is decided by a threshold on what the data gain from them, and by nothing inside a fit:** no cost
multiplies any weight. Weights, coordinates, instrument and latents are fitted on the likelihood alone, on the atoms that exist.
Said as one criterion: the weights that exist are chosen to lower $-2\ln p+\sum\tilde k_{nk}^{2}$, the sum taken over the weights
that exist. Each pays its threshold once, whatever its size. For a unit of unpolarised weight on latent $k$ of an atom $n$,
existing or tried, with $M_{e,nk}$ its column of (F6) over the data of exposure $e$ (half the trace of each 2 × 2 entry, which is
the number itself for an instrument blind to polarisation):

$$
g_{nk}=\sum_e M_{e,nk}^{\top}\,\frac{\partial\ln p_e}{\partial\mu_e},\qquad
I_{nk}=\sum_e M_{e,nk}^{\top}\,W_e\,M_{e,nk},\qquad
\Lambda^{\rm 1D}_{nk}=2\,\max_{w\ge0}\Big[\ln p(\mu+w\,M_{nk})-\ln p(\mu)\Big],\qquad
\Lambda_{nk}=2\,\Big[\ln p-\ln p\,\big|_{\,w_{nk}=0,\ \text{other weights refitted}}\Big]; \tag{F11}
$$

$$
\text{at the stop:}\qquad \Lambda^{\rm 1D}_{nk}\le\tilde k^{2}\ \ \text{for every trial atom},\qquad
\Lambda_{nk}\ge\tilde k^{2}\ \ \text{and}\ \ g_{nk}=0\ \ \text{for every unpolarised weight that exists}
$$

(and the cone optimality condition where a polarised weight sits on the boundary $q^2+u^2+v^2=w^2$).
$g_{nk}$ is the residual pushed back onto that unit of light, $I_{nk}$ its Fisher information with every other weight held,
$\Lambda^{\rm 1D}_{nk}$ the gain of adding that weight alone, and $\Lambda_{nk}$ the gain of the fit from an existing weight:
twice the log-likelihood lost by taking it away and refitting the others. For fixed-variance Gaussian data,
$\Lambda^{\rm 1D}_{nk}=\max(g_{nk},0)^2/I_{nk}$ identically and $\Lambda_{nk}$ is the square of the weight over its own
standard deviation with its neighbours free. For Poisson counts, $g_{nk}^2/I_{nk}$ overestimates $\Lambda^{\rm 1D}_{nk}$ because
the curvature $1/\mu$ falls as $\mu$ rises: at $\mu_0=1, y=8, k_\sigma=5$, $g/\sqrt{I}=7.00>5$ while $\Lambda=19.27<25$, and
for a single X-ray photon at $\mu_0=0.01, y=1$, $g/\sqrt{I}=9.90>5$ while $\Lambda=7.23<25$, so testing births by $g>\tilde k\sqrt I$
and removals by $\Lambda<\tilde k^2$ goes into an infinite loop on low counts (*calculated*,
`check_version7b.py`). Testing births by $\Lambda^{\rm 1D}_{nk}>\tilde k^{2}$ (holding a frozen variance
fixed across the birth-removal check, or evaluating $\Lambda^{\rm 1D}_{nk}$ under the exact light law) removes that mismatch. All
four quantities are read at the weights fitted on the likelihood alone. A complex datum counts as two real ones, its real and its imaginary
part, so $M_{e,nk}$ and these quantities are real. Written with complex numbers they are $\mathrm{Re}[M^{\mathsf H}\,\cdot\,]$ and
$\mathrm{Re}[M^{\mathsf H}W_eM]$, never the plain transpose, which is not real (*calculated*); where the real and the imaginary
part of a visibility have different variances, $W_e$ is a 2 × 2 block per visibility (section 2.3). For independent Gaussian data
$g$ and $I$ are $\sum_i M_{i,nk}(y_i-\mu_i)/V_i$ and $\sum_i M_{i,nk}^2/V_i$; for counts, $\sum_i M_{i,nk}(y_i/\mu_i-1)$ and
$\sum_i M_{i,nk}^2/\mu_i$. An atom exists only where the data ask for it at $\tilde k$ standard deviations of its own noise, so
empty sky stays empty; $k_\sigma$ is set by the rate of false births accepted per area. This removes the upward bias of a
positive sky fitted with tens of thousands of blind items (the suspect for the zero-level offset of 17 Nov). The variance holds
the model's own error (section 2.3), so the threshold rises on a bright core for as long as the kernel is not known well there.
With few counts both tests are still tests of the likelihood itself; what changes is the rate of false births at a given
$k_\sigma$, which is why that rate is measured.

**A birth is never undone by the same data, so the round cannot go in circles.** Adding a weight whose one-dimensional gain is
$\Lambda^{\rm 1D}_{nk}>\tilde k^{2}$ raises $2\ln p$ by at least $\Lambda^{\rm 1D}_{nk}$ with every other weight held, and
refitting the other weights can only raise $2\ln p$ further. So the weight has $\Lambda_{nk}\ge\Lambda^{\rm 1D}_{nk}>\tilde k^{2}$
and stays, for any log-likelihood (Gaussian, Poisson, Gamma or Negative Binomial; *calculated* in `check_version7.py` and
`check_version7b.py`). Every birth and every removal then lowers $-2\ln p+\sum\tilde k^{2}$ (*calculated*: over the moves of 400
random Gaussian cases and on Poisson counts that criterion never rose). The two tests are not the same test. An atom blended
with brighter neighbours can gain more than $\tilde k^2$ while its one-dimensional gain stays below $\tilde k^2$: at a
correlation of 0.5 with a neighbour, a weight is born at 6.7 standard deviations (of its noise with the neighbour held) and
would be kept from 5.8. Births by the gain itself close that gap (step 1 below).

**Why no cost stays in any fit** (third and fifth reviews, section 2.16; *calculated*,
`check_third_review.py`, `check_outside_review_27nov.py` and `check_version7.py`). Version 5 kept a cost
$\tilde k\sqrt{I_{nk}}$ per unit of weight in the fit. Under such a cost every weight is short by $\tilde k$ standard deviations
of its own noise, for every atom of the field, and sizes, kernel or throughput fitted with it move to take up the shortfall: the
size of a Gaussian atom comes out 19% too small at a signal-to-noise ratio of 20, 9% at 50 and 0.5% at 1,000. Version 6 kept the
cost in one step only, "all weights at once under the cost" to decide which atoms exist, and refitted the weights without it.
That step does not agree with the steps around it:

- *Birth was read without the cost and removal under it.* They are the optimality conditions of two different problems. Take two
  atoms whose columns are correlated at $-0.3$, as two places are through the side lobes of an interferometer, and a real source
  that stands 5.7 standard deviations above its noise with its neighbour fitted: it is born, removed, and born again at every
  round, and the stop is never reached. In random cases of 8 correlated trial atoms the round never stopped in 16%.
- *Under the cost, compact light alone keeps a wide atom alive.* Each of 25 exact points at a signal-to-noise ratio of 28 is left
  short by 17%, and what they are short of adds up on a wide atom over them: 6.5 standard deviations, with nothing diffuse in the
  sky. Refitted without the cost that atom holds $+0.35$ of its standard deviation on average, the mean of a noise value that may
  not go negative. That is an upward bias of diffuse light wherever compact light is dense, which is the bias the threshold is
  there to remove. It needs more than $\sqrt{\text{area}/(4\pi\,\text{kernel width}^2)}$ points: 18 in 64 × 64 pixels, and so any
  field at a large enough area.
- *Under the cost, the threshold of a blended atom is not $\tilde k$.* It is $(1-\rho)\,\tilde k$ of its pushed-back residual for
  a neighbour correlated at $\rho$: light at 3.5 standard deviations stays beside a neighbour correlated at 0.5.

*What is given up.* All weights at once under a cost is a convex problem, and with an exact search for the best new atom it
converges to the optimum over measures (conditional gradient with sliding; published, *not verified by us*). Version 6 had
already given that up by refitting. The rule of this section is a criterion and a greedy search for it, and the two are to be
told apart. In 400 random cases of 8 trial atoms correlated at 0.29 (root mean square), 12 data, 3 true atoms each at 5 to 10
standard deviations taken alone, $k_\sigma=5$:

| Rule | True atoms missing, per 100 cases (of 300) | Atoms that are not true, per 100 cases | Reaches the best set for the criterion |
|---|---|---|---|
| Version 6's round, in the 84% of cases where it stops | 64 | 13 | — |
| All weights under the cost (convex) | 73 | 12 | — |
| This section, birth by the pushed-back residual | 93 | 3.2 | in 78% of cases |
| This section, birth by the gain of the fit | 84 | 3.5 | in 88% of cases |
| The criterion itself: the best of all 256 sets of atoms | 62 | 1.5 | by construction |

This toy is far more blended than any field: 8 atoms share 12 data. It says three things. The criterion (last row) misses fewer
true atoms than either rule with a cost and keeps eight times fewer false ones. The greedy search loses part of that, on the
side of missing light, not of inventing it. And no rule with a cost holds its rate of false atoms: 12 to 13 per 100 cases at a
threshold of 5 standard deviations, where pure noise gives none in 4,000 cases. Light the search misses is not lost to the
measurement, which has no threshold (section 2.17).

**One round:**

1. *Birth.* At the weights fitted on the likelihood alone, evaluate $\Lambda^{\rm 1D}_{nk}-\tilde k^{2}$ on trial atoms
   (which is $\max(g_{nk},0)^2/I_{nk}-\tilde k^{2}$ for fixed-variance Gaussian data, and the exact 1D likelihood-ratio gain
   for counts) and add atoms at its peaks. The trial atoms are the cells of the tree at every order, at each redshift of a grid, with a few depths, no
   spread and no polarisation. There are no others: no place comes from a catalogue. The search runs from coarse orders to fine
   ones because that is its cheap order, and because the widest atom that explains the residual is then found first
   (section 2.2). Nothing is born where $I_{nk}=0$. Where atoms that exist overlap a trial atom, the test may be taken on the
   gain itself, with the trial atom's information read with those neighbours free: it finds blends that the first form misses,
   at the price of the overlap of each trial atom with the atoms around it. **Which form is used where is to be measured**
   (section 11.1, test 2).
2. *Weights.* All $W_{nk}\succeq0$ of the atoms that exist, fitted on the likelihood alone: their intensities, and their
   polarisation where polarised data ask. Convex when $p$ is log-concave in the signal. Poisson is. A variance that follows the
   model is frozen from the previous round. A tail for rare events is not log-concave and enters by reweighting (section 2.3).
   The detector map $f_e$ is linearised about the previous round. These are the weights that every other step uses.
3. *Removal.* A weight whose gain $\Lambda_{nk}$ is below $\tilde k^{2}$ goes, the least first, and the others are refitted after
   each. A weight at zero gains nothing and goes. Two atoms the data cannot tell apart have no unique split of flux: each gains
   nothing beside the other, one goes, and the other holds the light of both.
4. *Slide.* A few damped second-order steps on the likelihood alone, for every atom: place, shape, motion, redshift, spread,
   depth and rotation. The damping is the atom's own metric (section 2.2), so nothing moves further than the data determine it.
   The redshift has several optima: it is searched on a grid, with the likelihood of the whole blend, which by (F6) can be
   evaluated in flux space once the spatial patterns are held. The depth is searched with it: an attenuated spectrum at one
   redshift can pass for a redder one at another. A grid of 4 to 8 depths is enough to start from (mixes of them follow any depth
   up to 3 to about 1%, section 2.2). The spread moves only where a spectrum resolves a narrow element.
5. *Instruments, noise, latents and what lies in front.* Gradient steps on the likelihood and $\mathrm{pen}(\theta)$, alternated
   with the sky. Compensation between sky and instrument is less when they do not move together (section 7.3).

**Stop** when $\max\,(\sqrt{\Lambda^{\rm 1D}_{nk}}-\tilde k)$ over the trial atoms with $I_{nk}>0$ is below a tolerance and
no weight that exists gains less than its threshold: a criterion, not a clock. *What is and is not guaranteed.* With
instruments, places and shapes held and a log-concave $p$, the weights of step 2 are the likelihood's optimum on the atoms that
exist, and births and removals only lower the criterion, so they end. They end at a set of atoms that no single birth or removal
improves. That need not be the best set, and two starts may end with different atoms (the table above). What two such ends share
is measured as light per cell (section 11.1, test 2). Our search is a grid and peaks, so the first condition is approximate; the
gap is reported. **No number of rounds is promised; it is measured.**

**A weight at a peak.** A weight fitted at a place chosen from the same noise is biased upward. So depth is measured by births on
one fold of the visits and weights on another, and everything below the threshold is measured as in section 2.17. The comparison
for "deeper" is a proper coaddition, which keeps all the information under its own assumptions (one kernel per image, registered,
background-limited; published, *not verified by us*).

**No update network in the path.** If the rounds are too many, a learned proposal of births and slides is the option, judged by
the rounds it saves at an equal criterion.

### 2.7 Learning and scoring: three sets of visits

A visit is the unit that is held out whole: a visit of a camera, an observation of an X-ray telescope, a track of an
interferometer, a scan of a single dish. Where a field has too few visits the unit is smaller, and is flagged as such: SMACS
0723 with NIRCam is one visit on one night, with nine dither positions per filter (*measured* from the split files, 27
November). The unit there is a dither position, and a held-out score says nothing about what changes from visit to visit.

| Set | Used for |
|---|---|
| Training visits | the joint likelihood (F10): sky, instruments, latents, detector and noise |
| Tuning visits | what must not be fitted on training data: the threshold $k_\sigma$; the trusts and the bounds $k_{\min}$ and $k_{\max}$ of (F9); the coefficient of the model's own error in the noise; the penalties that keep amplitudes at zero; the number of latents |
| Untouched visits | the final score, and the calibration of intervals with the visit as the exchangeable unit |

- **The parts of the instruments that exposures share, and the noise, are never fitted against a sky inferred from other
  exposures.** That turns the sky's error into "detector noise" and can blur the response. The size of the blur depends on how
  the sky was estimated; the principle does not. *The exception, stated:* the numbers that belong to one exposure (its vector,
  its levels) are fitted with the sky held, on a held-out exposure and in folds A and B of section 2.17. Version 6 stated the
  rule for the whole instrument and broke it there. On a held-out exposure they are cross-fitted on interleaved blocks of
  pixels, so that no datum is predicted by numbers fitted on itself.
- **The score is the predictive density** $p(y_B\mid y_A)=\int p(y_B\mid x)\,p(x\mid y_A)\,dx$. First implementation: the sky's
  own uncertainty, from $I_{nk}$, added to the variance of the prediction. It is the same score for every kind of data, in each
  instrument's own data space; no instrument is scored on an image made from it.
- **Calibrated intervals need a declared unit** (a visit, under the sampling design used) and enough of them. Nothing in (G1) and
  (G2) gives coverage by itself.
- Protocol version 1 (section 9.3) holds out exposures, not visits, and has two sets. A version 2 is needed; not written.

### 2.8 The model adapts to the data: one rule of growth, and what is still chosen by hand

**The rule:** a thing exists only where the data ask for it by more than a stated threshold.

| What can appear | Its pushed-back residual | What it has to exceed |
|---|---|---|
| An atom, of any size; a smaller atom inside a larger one | $g_{nk}$ at that place, size and redshift (F11) | $\tilde k\sqrt{I_{nk}}$ to be born, and a gain $\Lambda_{nk}$ of $\tilde k^{2}$ to stay (F9, F11); so more exposures give smaller and fainter atoms |
| A spectral element of a latent; a finer comb; a comb extended to new wavelengths | the slope of the log-likelihood in that element, summed over all atoms at one rest wavelength | the same, in rest wavelength; redshifts spread the atoms over the comb |
| One more latent | what the $K$ latents leave unexplained, summed over all atoms in the rest frame | set on tuning visits. The number of latents stays small by this cost, not by decree |
| A spread or a depth of an atom, away from zero | the slope of the log-likelihood in it, at zero | a penalty per unit, set on tuning visits; a vanishing one is enough to fix the convention (section 2.10) |
| The polarised part of a weight; a rotation of an atom; a value of the rotation in front | the slope of the log-likelihood in it, at zero | as for a depth: a penalty per unit, set on tuning visits. Data blind to polarisation give a slope of zero, so nothing is born from them |
| A value of the depth in front, on a cell of the tree at any order and an interval of redshift | the slope of the log-likelihood in it, at zero, over all the light behind it | a penalty per value, set on tuning visits. A wide cell has more light behind it, so wide values are born first and finer ones only where the data ask |
| A second curve of attenuation | what one curve leaves unexplained, summed in rest wavelength over the attenuated light | set on tuning visits |
| A component of an instrument: a finer grid in one frame, one more kernel function, a field per exposure, a gain per receiver and instant, the polarisation of a response | the slope of (F10) in its amplitude, at zero | a penalty per component, set on tuning visits and weighted by the number of exposures that constrain it |
| A term of the detector or of the noise: a term of the variance, a coupling between data, a tail | the gain in held-out log-density on tuning visits | the ladder of appendix E.5, one step at a time |
| Trust in the predictor, per order | the gain on tuning visits when the trust rises | — |

| More of | What changes, without a change of form |
|---|---|
| Exposures of one place | $I_{nk}$ grows at fine scales: atoms are born smaller and fainter; places, sizes and redshifts tighten |
| Area | more atoms; the latents and the predictor see more kinds of light; the wide cells of the measurement (section 2.17) exist at all |
| **A new kind of instrument** | its response functions and its distribution are added, and the comb is extended to its wavelengths. Atoms and latents that exist are not touched; new ones are born only where its residual asks |
| Ties between exposures (dithers wider than a detector, overlaps, an instrument with a known zero level, a single dish beside an interferometer) | the kept share (F14) of the wide cells rises: larger scales survive the instrument's own freedom |
| Sharper data (longer separations between receivers, finer pixels behind sharper optics) | smaller atoms where those data see structure; nothing elsewhere |
| Instruments, filters, spectra | more terms in $g_{nk}$ and $I_{nk}$; the comb refines; atoms take their own redshift and spread where spectra resolve them, and a depth where the data span a wide range of wavelength |
| Dithers, rotations, epochs, seeing | amplitudes of the instrument's grids leave zero, in the frame the diversity singles out: dithers separate detector from sky, rotations detector from optics, airmass the atmosphere |
| Calibration frames, raw inputs | gain, additive terms, the detector's map and the terms of the noise, with no sky in the way |
| Turns of an instrument about its axis; analysers; receivers of two polarisations | the polarisation of the sky separates from the polarisation of the responses; polarised weights and rotations leave zero |

**What is still chosen by hand.** The aim is that this list is short and that none of its entries is a scale of the sky.

| Chosen by hand | Why the data do not choose it | What bounds its effect |
|---|---|---|
| The families: an atom is a Gaussian in direction; a spectral element is a Gaussian in $\ln\lambda$; attenuation is an exponential of a depth times a curve | a form has to be written down | sums of them approach any non-negative light; a poor family shows as more atoms and elements for the same data |
| The trial atoms of the search: the HEALPix tree (a factor of two in size between orders), the size of a trial atom in its cell, the grids of redshift and of depth | a search has to sample | atoms move freely once born; the gap of section 2.6 reports what the search missed |
| $k_\sigma$ | it states how many false births per area are accepted | set from that rate on tuning visits; the measurement of section 2.17 does not pass through it |
| $k_{\min}$ and $k_{\max}$ | they state what a prediction may do | at zero trust they do nothing |
| The fraction of a standard deviation allowed to a shortcut of the computation (section 2.4) | accuracy against cost | only errors of zero sum are allowed |
| The intervals of redshift of the channels (sections 2.5 and 2.17) | a grid on which to report | what is reported is the combinations that the data determine; on broad bands they are fewer than the channels (section 2.17) |
| The tolerance of the stop; the first form of $P_0$ in (F9) | numerical; to be fixed with the first run | reported; zero trust is the reference |
| The split of the visits into the three folds of section 2.17, and their sizes | a design of the measurement | a second run with the folds exchanged |
| The form of the search for which atoms exist: greedy, with births by the pushed-back residual or by the gain (section 2.6) | the best set of atoms cannot be searched | two starts compared as light per cell; the measurement of section 2.17 does not depend on which atoms exist |
| The number of standard deviations above which a datum is set apart as a rare event in the measurement: 5 or more (section 2.3) | it trades hits left in against a shift of the mean | the shift is computed and added back |
| The rounding level below which a kept share counts as zero (section 2.17) | numerical | reported |
| The order of the tree at which motions are read to fix the frame (section 2.10) | a convention has to be stated | it changes labels only |
| The size of an exposure's vector (about 32 numbers); the architectures of the state network and of the predictor | a form has to be written down | amplitudes start at zero; zero trust is the reference |

Version 6's list lacked the last five rows. It also held one number that is gone: a wavelength of 0.55 micrometres at which
the curve of attenuation was set to one (section 2.10). The conventions of section 2.10 are also chosen by hand; they change no
datum, only labels. Set by the data on tuning visits,
and so not on this list: the penalties, the number of latents, the trusts, the coefficient of
the model's own error. Not on this list and not set anywhere: a size that separates compact from diffuse light, an order of the
tree, a resolution of the comb, a resolution of the depth in front.

**From below a pixel to degrees: what the form allows and what the data allow.**

- *Below a pixel, up to the cutoff of the optics; below a beam, up to the longest separation of receivers.* Places and sizes are
  continuous and (F6) is exact at any offset. What undersampling folded back is recovered from dithers through an accurate
  kernel. This is measured resolution. SPHEREx (optics 3 to 5.5 arcsec, pixel 6.15), WFC3/IR and Euclid are undersampled, so the
  gain is real.
- *Beyond the cutoff.* The data hold nothing. What appears there comes from positivity and compactness, or from the predictor of
  section 2.5 trained where a sharper instrument saw. It is prediction and is reported apart.
- *Degrees.* Wide atoms hold diffuse light with few numbers. An instrument whose zero level is not known measures differences
  only, and those up to the reach of its dither pattern (section 2.17); a pair of receivers measures nothing wider than the
  fringe of its separation. With many
  instruments, the one with an absolute level and a wide field (SPHEREx; a single dish) carries the large scales for the others,
  extended in wavelength by the latents.
- *The arrangement of light in place and redshift* at large scales is the content of wide cells along redshift; predicting it is
  the predictor's business (section 2.5).

Our evidence so far is against a gain in resolution (section 2.12); the suspect is the kernel at the core, and the floor on sizes.

### 2.9 The requirements, against this formulation

| Requirement | Held by | Limit |
|---|---|---|
| Filter transmission varying over the field | $A_e$ on the focal plane jointly with wavelength | needs colours seen at several positions; a grey change is the flat |
| Kernel varying in position and wavelength | $c_q(\mathbf p,\lambda,\mathbf u_e)$; an atom's kernel follows its spectrum through (F6) | the basis must pass the gate of section 2.4 |
| Distortion beyond second order; pixel size | the learned map of step 3; the solid angle of a pixel from its Jacobian | pixel-scale structure needs a fine grid per chip |
| Fringes | $G_i(\lambda)$: explicit for line emission, of the foreground or of the sky | the number of patterns in wavelength |
| Time-variable ground instruments | $\mathbf u_e$, horizon inputs, time | patterns random across the field per exposure need a coarse grid per exposure |
| Non-linearities | $f_e$ (F7) | persistence needs the history of the model's signal; bleeding is masked |
| A learned noise model | $p_e$ with variance from the model, a learned tail, couplings in $W_e$ | data are independent until a coupling is opened (section 2.8) |
| Self-calibration on the same sky | every exposure predicts through the same atoms; flats and photometry tied by (F4) | the absolute flux scale, the frame and the zero of the redshift are labels, not measurements (section 2.10); a zero level and modes wider than the dithers need an instrument that measures them |
| Spherical coordinates at the milliarcsecond | exact rotations in double precision; places as cell plus offset | accuracy between exposures is set by the data and the atmosphere; the absolute frame is a label (section 2.10) |
| Catalogue free (27 November) | principle 7: exposures and calibration frames are the only data; trial atoms are the cells of the tree; no convention needs a measurement from outside (section 2.10) | places finer than an instrument gives need sharper exposures in the fit; absolute values are labels |
| Room for polarisation (27 November) | $W_{nk}$ and $h_i$ are 2 × 2 matrices; a rotation on the path | never run; the polarisation of our instruments is not known to us |
| One sky for radio, X-ray and everything between (27 November) | (G1) and (G2): an instrument is $h_i$ and $p$; (F1) names no wavelength and no instrument | no radio or X-ray datum has been through our code; how many latents that range needs is not known |
| It adapts to the data (27 November) | the rule of section 2.8; one population of atoms; no set scale | the list of what is still chosen by hand, section 2.8 |

### 2.10 Conventions: one per exact degeneracy

| Degeneracy | Convention |
|---|---|
| Common blur: the same blur added to every atom and removed from every kernel changes no datum. A floor on sizes does not fix it | atoms may be exact points, and a vanishing penalty on total size breaks the tie: the sharpest light defines the kernel. No light is declared a point from outside. The penalty chooses a convention; it does not measure how much blur was optical |
| Flux scale against $A$: the sky times $c(\lambda)$, with every collecting response divided by it. With light at one redshift only, any $c$ changes no datum. With light at many redshifts on common latents, only a power law does, $c=c_0\lambda^{\alpha}$: the latents take $c_0\lambda_0^{\alpha}$ and the weights $(1+z)^{\alpha}$, and an atom with a spread $\sigma$ also has its shift moved by $\alpha\sigma^{2}$ (*calculated*, for a spread of 0.02: no datum changes to $2\times10^{-6}$ with that move, and to $8\times10^{-3}$ without it). Any other $c$ would need $c(\lambda_0(1+z))$ to be a function of $\lambda_0$ times a function of $z$ (*calculated*: the second singular value of that table is $10^{-15}$ of the first for a power law and $10^{-2}$ for a bump of 10%) | each instrument's own calibration is the start of its $A$. Two numbers are fixed: over all instruments and wavelengths, the learned corrections have zero mean and zero slope against $\ln\lambda$. The rest of every correction is left to the data, held near its start only by its penalty (section 2.8). The absolute scale and tilt are labels: two numbers for the whole sky. How well the rest is measured depends on the spread of redshifts and on how few the latents are, and $\mathbf I$ says. This row first fixed the mean correction at every wavelength: that freezes $A$ wherever one instrument is alone, and calls a convention what the data can measure (fourth review) |
| The receiver's own sensitivity against the collecting response | the mean of $G_{i0}$ over a detector is 1, and $F_0\equiv1$; for receivers, the mean gain over an exposure is 1 |
| Kernel total and centre, against throughput and geometry | the sums of (F5); zero first moment of the unpolarised part of the kernel, taken before the pixel's own area, at each place and wavelength. Not for every $K_q$, as version 6 had it: the term of (F5) that moves one polarisation against the other has a first moment of one by construction (*calculated*). And not after the pixel: the first moment of a pixel-integrated kernel moves with sub-pixel position (section 2.4) |
| Gains of receivers against the sky: a slope of phase across the receivers moves the sky, a common amplitude scales it | the conventions of the flux scale, above, and of the frame, below. No calibrator's flux or place is taken from outside |
| Frame: a rotation of the sphere common to the sky and to every geometry changes no datum, and neither does a common rate of rotation; on a small field, nor does a common change of scale or a common warp | the pointings and the receiver positions that each instrument reports are the start of its geometry, and the learned corrections to them average to zero over the exposures: that fixes the rotation. The learned corrections to the maps of the instruments average to zero over the instruments: that fixes a common scale and a common warp, which version 6 named and did not fix. The rate of rotation (three numbers: on a small field, two are a common motion and the third a common spin about the field's centre) and a zero of parallax common to all atoms are fixed on the side of the sky: the bulk of the light is taken as still. Motions and parallaxes are read on the occupied, measured cells of one order of the tree, each such cell counted once with the mean of its light. The three rates are those that leave the least sum of absolute motions over the cells (for one number, that is the median), and the median parallax over the cells is zero. Version 6 took medians over the atoms. That fixes two of the three rates, and it depends on how light is cut into atoms: one moving light cut into 11 atoms beside 10 still ones takes the median from 0 to its own 10 mas a year, where over cells it stays at 0. A mean weighted by light follows the brightest mover instead (9.1 of its 10; both *calculated*, `check_outside_review_27nov.py`). Parallaxes are not held non-negative: with the zero free, that hangs the zero on the lowest noise value and adds 3.3 standard deviations to each of 1,000 atoms (*calculated*; the fifth review proposed it). Distant light does not move, so where a field is mostly distant light this is close to a frame that does not rotate, with no catalogue; in a field filled by one nearby moving body it is that body's frame, and the label says so (fourth review, a suggestion). An interferometer fixes directions from its own geometry and the rotation of the Earth. The absolute frame and its rate of rotation are labels: six numbers for the whole sky |
| Sky against instrument | the instrument never reads celestial coordinates |
| Sky against foreground and against the additive term | light fixed on the sphere is sky. An instrument whose zero level is not known keeps no level at any scale, and keeps differences up to the reach of its largest dither; a pair of receivers keeps nothing wider than its fringe. Stated as a limit, and measured by (F14) on the combinations of section 2.17 |
| A wide atom against several narrower ones that carry the same light | the rule of section 2.6 keeps the widest, which counts once; of atoms the data cannot tell apart, one stays. Only light is read |
| Redshift against the latents: the same constant added to every $\ln(1+z_n)$ and to the redshifts of what lies in front, and taken out of the rest wavelengths of every latent and curve, changes no datum, as long as the layer at the observer is empty or its curve has no feature. There is one such constant for each group of latents that no atom mixes with another group (where depths are in play, the common curve ties the groups again) | $\ln(1+z_n)$ is any real number: light may be shifted to the blue. The constants are fixed on the side of the latents, group by group: at each update of the latents, the elements that already exist do not drift together in rest wavelength (their mean change, weighted by their light, is zero). An element that is born or removed moves no zero. Version 6 held the mean of the centres of all latents. That is one constant where there may be several (two groups shifted by two different constants change no datum, to $10^{-15}$), and a mean that jumps when a latent gains an element far away (every $(1+z)$ multiplied by 1.45 in one example; both *calculated*, `check_cold_reverify.py`). Where the layer at the observer is measured and the curve has a feature, that layer pins the zero, since it sits at the observed wavelength (a change of 0.015 in a path depth for a relabelling of 0.05, *calculated*). Otherwise the true zero is a label, one per group. This row first required non-negative redshifts with the least shifted light at zero: that forbids light that moves towards us and hangs the zero of the whole sky on one atom (fourth review) |
| Mixing of the latents (any non-negative re-mixing of the $K$ spectra and of the weights) | none needed to predict. To read them, the latents are ordered by mean rest wavelength; any meaning is a label attached afterwards |
| The zero of depth: the same depth added to every atom and taken out of every latent ($s_k\to s_k\,e^{+\text{constant}\times a}$, renormalised) changes no datum and no weight (exactly, at zero spread) | depths are non-negative and a vanishing penalty on total depth breaks the tie: the least attenuated light defines zero. It chooses a convention; it does not measure what attenuates |
| The mean of the layer at the observer, over the whole area, against the flux scale as a function of wavelength | only the variation of that layer over the area is measured; its mean is zero by convention, so $T_0$ has either sign, and its true value is a label. On a small field nothing of it is measured. Version 6 held that layer non-negative and its mean at zero at once, which leaves only zero |
| The depth in front against the depths of atoms: a depth common to all the light behind a direction can sit in either | the widest description carries it, as for atoms |
| The scale and the level of the curve: $a$ times a constant is every depth divided by it; a constant added to $a$ changes nothing, since weights are light that arrives (F1) | $a$ is zero at its minimum over the rest wavelengths covered, and its mean over them is one. Version 6 set it to one at 0.55 micrometres in the rest frame: a wavelength the data may not cover, and a number of the sky set by hand. Attenuation that is equal at every wavelength cannot be told from less light, and is not asked for |
| Depth against a redder mix of latents | not exact, so no convention: over a narrow range of wavelength the two are close. Pinned by two narrow elements of one latent, by a wide range of wavelength, by the shape of the curve; otherwise the tie-breaker chooses the least depth and $I_{nk}$ says how weakly |
| The zero of spread: the same spread added to every atom that carries a latent and taken out of that latent's narrow elements; and spread against the line-spread of a spectrograph | spreads are non-negative with a vanishing penalty: the narrowest light defines the latent's own narrow elements. The line-spread is fixed in observed wavelength and is pinned by airglow and lamp lines, which are narrow elements at redshift zero and spread zero |
| The zero of polarisation: the same polarisation given to all the light and taken out of every response changes no datum, exactly (and with one orientation, a common retarder mixing $(Q,U)$ with $V$ — two further parameters of $\mathrm{GL}(2,\mathbb C)$ — also changes no datum). For linear polarisation and retarder mixing this holds with one orientation of an instrument only. For circular polarisation it holds at every orientation, since a turn leaves circular polarisation as it is (*calculated*, over five orientations and with rotation on the path: no datum changes, to $10^{-16}$, for circular; data change by 0.2 to 0.3 for linear) | polarised weights carry a vanishing penalty: the least polarised light defines zero. Turning the instrument about its axis breaks the tie for linear polarisation and retarder mixing. For circular polarisation only the penalty does, and a circular part common to all the light is a label. Version 6 said that the turn breaks the tie, for both |
| The angle of polarisation: the same turn given to all the light and taken out of every instrument's axes changes no datum | the orientation that each instrument reports is the start, and the learned corrections average to zero. The absolute angle is a label: one number for the whole sky. A turn of polarisation common to the whole sky cannot be told from it |
| The angle of an atom's polarisation against the rotation on its path: an angle quoted at a wavelength far from the data is as uncertain as the rotation is | $W_{nk}$ is the polarisation that arrives at a reference wavelength of the atom, $\lambda_{{\rm ref},n}$ in (F1), taken inside the data that see its polarisation, where the path angle weighted by their information has its mean. There the angle and the rotation are uncorrelated (a correlation of $-0.93$ becomes $0.00$ in one example, *calculated*). The reference belongs to the atom and takes the whole path angle, its own part and what lies in front. The curve $a_{\rm rot}$ is common to the whole sky and is not shifted: this row first said it was, which a common curve does not allow (fourth review). It relabels the angle and changes no datum. Where the path angle is zero or the same at every wavelength, as it is at the start, that mean is not defined, and the reference is the mean of $\ln\lambda$ over the same data, weighted by their information |
| The scale and the level of the curve of rotation: $a_{\rm rot}$ times a constant is every rotation divided by it; and a constant added to $a_{\rm rot}$ changes no datum, since only the turn from the reference wavelength enters (F1) (*calculated*, to $10^{-15}$) | two numbers plus a sign: the mean and the mean square of $a_{\rm rot}$ over the rest wavelengths covered are kept at their starting values, with positive correlation with the starting $\lambda_0^2$ curve (fixing the discrete sign flip $a_{\rm rot}\mapsto 2m_0-a_{\rm rot}$). Version 6 fixed the mean square only |
| The rotation of an atom against the rotation in front: for a curve that is a power of the wavelength the two turn the light in the same way, and one atom shows only their sum | the widest description carries it, as for depths |
| The domain $D$ over which a weight counts light, and the scale of a latent | $D$ is the union of the wavelengths covered by the data of the fit, anywhere on the sky; widening it multiplies every weight by a factor that the latent gives, per latent and redshift (section 2.2). A weight counts the light of its latent over all of $D$, also at wavelengths that no datum covers at the atom's own place: there it rests on the latent. $\sum_j s_{kj}=1$; it cancels in $s_{nk}$ |
| Splitting an atom | none: only light is read; indistinguishable atoms are merged |
| Distance $d(z)$ | not measured by the data: a cosmology as an input, a labelling |

### 2.11 Approximations of this formulation, each with its expiry

| Approximation | Breaks when | Way out |
|---|---|---|
| **The data are each archive's calibrated products** | a pipeline has already made them non-linear in what the detector recorded: fits of ramps with rejection of jumps, corrections of linearity, subtraction of a background, rejection of outliers, resampling; flagging and averaging of visibilities; grading of events | raw inputs, on which (G1) and (G2) are exact. Until then, what each pipeline did is part of the instrument's unknown |
| One state of polarisation per atom and latent, the same at every wavelength | polarisation whose fraction or angle changes with wavelength inside one latent | a mix of latents with different states; the rotation; more atoms |
| One rotation per atom, and an attenuation that is the same for both polarisations | a spread of rotations inside an atom, which lowers its polarisation; matter that attenuates one polarisation more than the other, or turns linear into circular | atoms at one place with different rotations; a second depth for the difference between the two polarisations, by the rule of section 2.8 |
| The frame of an atom's polarisation is north and east at its centre | an atom several degrees wide; an atom near a pole | split |
| The predictor and its channels read the intensity, not the polarisation | structure in polarisation is not predicted | the polarised parts as further channels |
| An atom is a Gaussian in the tangent plane at its own place | an atom several degrees wide | split |
| The closed form for a pair of receivers keeps the curvature of the sphere to second order in the atom's size | an atom wide enough for the next term: about $10^{-3}$ radian of phase for an atom of 1 degree at 1,500 wavelengths along the line of sight (*estimate*; the two ways of laying a Gaussian on the sphere differ by $2\times10^{-4}$ radian there, *calculated*) | split |
| What lies in front is ordered by shift: a layer attenuates the light of larger shift | inside the Local Group, where a shift is a motion and not a distance: in the LMC field, stars and gas have shifts of either sign in any order | the atoms' own depths carry it; a layer with its own place along the line of sight, by the rule of section 2.8 |
| Geometry, collecting response and kernel are taken at the atom's place (F6) | an atom as wide as the scale on which they change, for instance as wide as the beam of a receiver | the datum-by-datum form of section 2.4; split |
| One atom has one redshift, and gives its latents one shape | light that differs inside it: two redshifts on one line of sight, a gradient | more atoms, at one place or side by side, born by the rule of section 2.8 |
| The sky is a non-negative mix of $K$ common latents | a spectrum none of them holds | one more latent, by the rule of section 2.8 |
| A continuous change of one spectrum that is none of the three operations is followed by a mix | any such family: 16 to 32 latents for 1% to 2% over a factor of ten in its parameter (*calculated* on thermal spectra, section 2.2) | more latents, which are stored once |
| The spread inside an atom is Gaussian, and the same for all its latents | a spread that is not Gaussian; a broad and a narrow part of one element; latents that move differently at one place | atoms at one place with different redshifts and spreads |
| Attenuation is a screen: at the atom's own redshift with one depth for all its latents, and in front of it as the field $T$, all on one common curve | what attenuates is mixed with what emits; curves that differ from place to place or along redshift; structure in $T$ finer than its values | atoms at one place with different depths; a second curve and finer values, by the rule of section 2.8 |
| Attenuation only removes light | light that is scattered or sent out again by what attenuates | it is light like any other and falls on the latents, with no tie to the depth. No balance between what is removed and what is sent out again is imposed; it could be a prediction with a trust |
| Trial atoms have no spread, no polarisation and a few depths | unresolved light that is attenuated at its own redshift; light that is polarised | the slide of section 2.6 moves the depth; a finer grid of trial depths; the polarised part is born by the rule of section 2.8 |
| The predictor reads weights, not spreads or depths | structure in depth is not predicted; dividing $x_m$ by the share of latent $k$ inside $D$ ignores $\tau_n$ and depends on the rest-frame reference band where $s_k$ extends outside $D$ | the light of a cell weighted by depth, as one more channel; a fixed rest-frame reference band for the share |
| The prediction is used at one split, from the parent of an atom's cell to that cell (F9) | an atom that straddles cells; regularities that span several orders at once | the split of the cells the atom covers, weighted by its light; a predictor that reads more than one level above |
| The rule of prior odds in (F9) is that of Gaussian noise and one isolated atom | few counts (the usual case for X-rays); blends | the likelihood ratio of the blend in its place; it only moves a threshold |
| The measurement (F13) is one linear step from the fit, with the places, shapes and redshifts of atoms held | a fit far from its optimum; light whose place or redshift is itself uncertain | their linearised corrections added to the step; a second step |
| Each order of the tree is its own estimate | four sub-cells are not forced to sum to their parent | the difference is reported as a check; where both are determined they agree within their errors |
| Folds A and B of the visits share the fit of fold C: atoms, latents, the shared parts of the instruments | what they share is not noise of A or of B and does not cancel in their cross-product | the linear step corrects it in the weights and the probes; a second run with the folds exchanged as the check |
| Light of different latents is added as photons within $D$ | once $D$ spans radio to X-rays, such sums (the flux of an atom, the content of a cell in (F9)) are ruled by the longest wavelengths | sums per latent, which do not depend on the unit; or energy per unit $\ln\lambda$ as the unit of those sums. **Open** |
| The gain of a receiver is the same in every direction | at long radio wavelengths the ionosphere gives each receiver a phase that depends on direction | that phase as part of $A_{i1}(\mathbf r,\lambda)$, in the frame of the ionosphere, born by the rule of section 2.8 |
| The noise of two visibilities that share a receiver is independent | where the sky's own power is comparable with the receiver's | a coupling in $W_e$ between visibilities that share a receiver |
| The kernel is a finite basis with coefficients smooth in place and wavelength | structure the basis does not span; very long spikes | one more function (section 2.8) |
| Pixels have uniform sensitivity inside their area | sensitivity that varies inside a pixel (*known on infrared arrays, from memory*) | a sub-pixel response as a kernel function |
| The receiver's own sensitivity is a few patterns in wavelength | fringing with many independent patterns | more patterns |
| **The detector's map acts on the expected signal** | the exact chain draws the counts first and applies the detector to the draw: it differs where the map curves over the size of one fluctuation (few counts with pile-up; near saturation) | the exact sum of (G2) over the counts, where it matters |
| The detector map reads a neighbourhood or a strip | persistence across exposures; bleeding | the history of the model's signal as an input; masks |
| **The model's own error is independent from datum to datum** | the error of a kernel is the same over a whole core: its effect on a flux is larger than independent terms give | a coupling in $W_e$ over the reach of the kernel, by the rule of section 2.8 |
| **Data are independent given the model, until a coupling is opened** | correlated read noise left after the additive patterns; resampled inputs; reads of one ramp; drifts in time; receivers that share a disturbance | a coupling in $W_e$; native inputs. Until then the covariance of section 2.17 is too small at large scales |
| One exposure is 32 numbers plus the shared grids | astrometric turbulence and structured cloud, random per exposure (about 10 milliarcseconds on a minute, *from memory*); the phase of each receiver, which changes in seconds | a coarse displacement and transparency grid per exposure; a gain per receiver and instant; both born by the rule of 2.8 |
| Weights are constant in time (places are not) | light that varies, which is common in radio and X-rays; SPHEREx takes a place's channels on different dates | weights as a function of $(t-t_0)/(1+z_n)$; until then the surprise map |
| The variance is frozen within a round | very few counts | a Poisson likelihood, which needs no variance; the ramp likelihood on raw inputs (appendix E.5) |
| The search for which atoms exist is greedy, on a grid and peaks | blends and crowded cores: light that would pass the threshold is missed (7 to 10 true atoms in 100 more than the best set misses, in a toy far more blended than a field, section 2.6) | births by the gain of the fit; the reported gap; a finer search where it is large. The measurement of section 2.17 does not pass through it |
| Where the variance follows the signal, slope and curvature are $(y-\mu)/V$ and $1/V$ | a detector that adds read noise to a few counts: the slope is then the best one that is linear in the datum, not the exact one | the exact law of (G2) |
| A rare event is set apart by a cut on the datum's own residual | hits fainter than the cut stay in the data. Where their rate is uniform over a detector they are a level, which the additive term of the exposure takes; where it is not, they are a pattern | raw ramps, on which a hit is a jump between two reads |
| The predictor works on fixed cells of the tree | a structure cut by a cell edge is predicted less well | it only changes thresholds; atoms render at their exact places |
| Rotations in double precision, offsets in single | devices without double precision (Apple GPUs) | rotations on the processor; torchsky's WCS code already does it |

### 2.12 Evidence for and against each element

| Element | For | Against |
|---|---|---|
| Positive Gaussian atoms | *measured* on real JWST exposures (appendix A.3): fluxes within 2% of the mosaic where a grid sky carried 2.3 to 3.4 times too much | — |
| Exact points; no floor | the floor of the fits (16.4 milliarcseconds) is wider than the optical core of F090W (12): the kernel then has to be the optics deconvolved by the floor, a gain near 700 at the cutoff (*calculated*) | not tried. *Measured* since (appendix A.13, check 0b): on the star field the fitted kernel convolved with the floor gives back the official width within 5% in six filters, and alone it is 9 mas wide at F090W, where the data are 9% sharper than the model in the core. On the cluster field the split of the blur between sky and kernel is not pinned; the floor itself does not make compact light 0.10 arcsec wide |
| Motion as part of the place (F2) | *measured* (appendix A.13, check 0c): one compact source moves by 4.9 ± 0.35 mas per year over 9.3 years of HST exposures; with a neighbour it holds 53% of the chi-square of the bright sources in held-out HST exposures, and the fit settles differently from seed to seed | one field; never fitted |
| A rare-event term in the distribution of the data (F7); brightness classes chosen on the model | *measured* (appendix A.13, check 0a): exposures read twice per pixel carry cosmic-ray hits that cannot be flagged; about 26 pixels per exposure hold 99% of the chi-square of a bright class chosen on the data | the fit's own loss already capped them; it was the score that did not. A tail is not log-concave, so it enters the fit by reweighting and the measurement by setting data apart (section 2.3); neither is run |
| A few common rest-frame latents, with a redshift per atom | *measured*: spectra restricted to 16 common spectra were no worse than free spectra and gained 0.07 to 0.12 on held-out JWST (appendix A.12; each item also had a few numbers of its own there, and no shift was fitted). The competing recipe uses 32 learned spectra and a shift; the published SPHEREx fit uses six fixed ones | with broad bands only, shift and mix are nearly degenerate (section 12, question 3); we have not fitted a redshift |
| A depth and a spread per atom; a depth in front | *calculated*: by copies, attenuation costs 4 to 8 copies of every latent (section 2.2). One competing representation (GalaxyGS) carries an attenuation field | never fitted by us. Over a narrow range of wavelength, depth and a redder mix are close (section 2.10) |
| Weights as light that arrives | *calculated*: before attenuation a weight is 26 to 60 times the arriving light at depths of 5 to 10, with no datum to hold it (section 2.2) | — |
| No cost in any fit; which atoms exist by a threshold on the gain of the fit | *calculated* (section 2.6): with a cost held in the fit, sizes come out 19%, 9% and 0.5% too small at signal-to-noise ratios of 20, 50 and 1,000. With a cost in the step that removes atoms, the round never stopped in 16% of random cases and kept a wide atom alive on 25 exact points. The rule here kept 3 false atoms per 100 cases where a cost kept 12 | never run here. *Calculated* in the same toy: the greedy search reaches the best set of atoms in 78% to 88% of cases, and misses more true atoms than a cost does (84 to 93 of 300, against 73) |
| The measurement of record: linear, no threshold (section 2.17) | it is the map-making of microwave-background and intensity-mapping surveys (published, *not verified by us*), written on the tree with the atoms taken out first. A positive sky was biased upward in empty regions in our fits (section 12, question 4); this is what removes it. *Calculated*: with a free level per exposure, the differences among sub-cells keep all their information (1.000) | never run here; its cost is not measured. *Calculated*: with a free level per exposure no cell alone is determined, and on six broad bands no channel of redshift and latent is (section 2.17) |
| The number of latents | published fits use six fixed and 32 learned; ours through 16 common templates were no worse than free spectra (appendix A.12) | not measured at the target. Our one test had 12-point spectra, no shift, one 20-arcsecond box. Nothing is known from radio to X-rays |
| Births by the optimality condition | the competing recipe, which adds components where they are needed, beats us above signal-to-noise 200 (6.9 against 14.5, appendices A.6 and A.7) | never run here. One form of relocation made prediction worse (+0.29, 17 Nov) |
| One population of atoms, tried at every order | *calculated*: uniform light stands twice as far above the noise in an atom over a cell as in one over a quarter of it, and the wide atom counts once where four count four times | never run. Trial atoms that overlap are hard to tell apart; the ratio of their size to the cell is to be set (section 2.2) |
| One sky for every kind of instrument; the instrument as $h_i$ and $p$ | (G1) and (G2) are exact for incoherent light. Radio interferometers are calibrated on a model of the sky by fitting receiver gains, and X-ray spectra are fitted by a forward model through a response in counts (both published practice, *from memory, not verified by us*) | **no evidence of ours.** No radio or X-ray datum has been through any of our code. The closed form for a pair of receivers agrees with the integral on the sphere to four digits (*calculated*, section 2.3); version 6's did not |
| Catalogue free | a catalogue carries the selection of whoever made it. Every role a catalogue had here is either dropped or was an exact degeneracy, now set by a convention (section 2.10) | never run. On SPHEREx alone, places are no finer than SPHEREx gives. The frame, the flux scale and the zero of the redshift become labels |
| Polarisation in the primitives | *calculated*: a non-negative 2 × 2 matrix is the cone of an intensity and a polarised part no larger than it; data blind to polarisation read its trace; an instrument with its own polarisation sees polarised light change by $\pm d\,P$ as it turns | never run. $d$ is not known for our instruments. One state per atom and latent is untested |
| The light's own noise as one law | *calculated* by simulation: variance $\mu+\mu^{2}/m$ for 1 to 50 modes, to better than 0.5%; the two parts of the noise of a product of two receivers, to better than 1% | the law is from memory of the literature; never used in a fit of ours |
| A general distribution in place of additive noise | the fit needs only the slope and the curvature of $\ln p$, so one solver serves every kind of data | never run on counts or on visibilities. Couplings in $W_e$ have never been fitted by us |
| The kernel started from official images, factored from the rest | *measured*: the headline went from 1.741 to 1.138 with the official start (appendix A.8). This is the best-supported change we have | — |
| Heads with amplitudes from zero | on the LMC the kernel field stayed open at 4 to 5 times the per-exposure scale (appendix A.12) | closed on the cluster in two seeds; no change of held-out score yet |
| No decoder of shapes | a learned profile per item lost to Gaussians by 2 to 10 on 13 Nov (appendix A.2; one synthetic sky, a renderer defect) | — |
| The predictor across scales, with a trust | light clusters in place and redshift at every scale we know of | (F8) and (F9) have never been run. Version 2 named such a predictor and did not build it |
| Position scatter as the cause of the bright-end gap | — | *measured*: tightening the geometry took the scatter from 2.45 to 1.77 milliarcseconds and the score did not move (appendix A.10). Withdrawn as a cause |
| Deeper and more resolved than a coaddition | — | not shown. Against: the truth test of 17 Nov (version 2 of this document), HST to JWST at F150W (appendix A.7), the joint fit 0.12 worse than JWST alone (appendix A.12) |

### 2.13 Cost: a budget, not an estimate

| | |
|---|---|
| The budget | $10^{12}$ pixel values, 20 rounds, 100 GPUs for a week: **3 microseconds per pixel and round**, forward plus transpose. This is what the target requires |
| Measured, the code of appendix E | 0.3 to 1 millisecond per pixel visit (*derived, a factor of 3 uncertain*). At the budget's own count, $10^{12}$ values and 20 rounds, that is 190 to 630 GPU-years (*calculated*). Version 6 quoted 85, which is 3 to 9 visits per pixel and not 20 rounds |
| Measured, the competing recipe as we ran it on JWST | 110 to 270 microseconds per sampled pixel, for whole training steps with a growing population and 64 wavelength nodes. It is the cost of that implementation, not of either candidate of section 2.4 |
| Published, the competing recipe on SDSS | 3 microseconds per pixel and pass, with a nearly Gaussian kernel |
| Either candidate of section 2.4 | **not measured** |
| Visibilities and events | **not estimated.** No budget is stated for radio or X-ray data until a data set is chosen |
| Stored | the latents: $K$ spectra on the comb and the curve of attenuation, some thousands of numbers for the whole sky; the depth in front: its values, mostly absent. Atoms: place 2, motion 3, shape 3, redshift 1, spread 1, depth 1, rotation 1, and the non-zero weights, about 18 to 28 numbers; $10^{8}$ atoms: 7 to 11 GB. A weight that is polarised holds three more numbers; none is stored for the others |
| The spread, the depth and the depth in front | they act inside the sum over wavelength of (F6): one exponential per node, no change to any spatial pattern. The search over redshift gains a few depths, in flux space. **Not measured** |
| Trial atoms at every order | computed one by one, each order costs one pass over the data: fewer cells, each touching more data. If the pushed-back residual of wide trial atoms is formed by summing that of finer ones, all orders together cost a third more than the finest alone. The finest order worth trying is the last one where $I_{nk}$ of a trial atom is not zero. **Not measured** |
| Which atoms exist (section 2.6) | **not measured.** The gain of a weight needs its information with its neighbours free: a small system per group of atoms that overlap. Births by the gain need the overlap of each trial atom with the atoms around it |
| The measurement of section 2.17 | **not measured.** Fine orders are local; wide orders are one system over the whole area, to which tiles only add once the weights of their atoms are taken out. The windows are a further product of the same sums |
| Options from the third review, not adopted, to be measured in test 1 | (a) dropping from (F6) the cross terms between the wavelength patterns of the receiver's sensitivity and the shape terms of the kernel: coefficients from $L(Q+1)$ to $Q+L$, for an error that is a product of two small terms. (b) A wider placing Gaussian in the free-form calculus: the alias at the pixel's Nyquist frequency is $6\times10^{-4}$ at 0.75 grid steps, $7\times10^{-6}$ at 0.95 and $10^{-7}$ at 1.1, for a grid three times finer than the pixel and a stencil 9 to 13 points wide (*calculated*; the review's "below $10^{-6}$ at 0.95" is not confirmed). (c) A kernel split into a core and a wing |
| Working set of one tile | atoms of the tile and its halo; per exposure in the batch, the coefficients of (F6): atoms × $(Q+1)$ × patterns in wavelength. No table over wavelength is kept |

### 2.14 The whole sky from SPHEREx: rest-frame latents and redshift at any spot

Facts are those of section 9.4. The first cell is the Extended Groth Strip (section 9.6: order 5, nested cell 2856, RA 214.20,
Dec +52.80; 426 SPHEREx images, 13,001 reliable redshifts below 0.6, HST and JWST imaging, one of zensus's two validation fields; files
looked at on 23 Nov). The north ecliptic pole (about 29,600 images) is the later cell where depth shows what the latents resolve.
The redshifts of that field are for a comparison afterwards: no catalogue enters the fit (principle 7).

**The form fits, better than it fits a camera.** A bandpass per pixel is $A_e(\mathbf p,\lambda)$. Each exposure is a cut through
position and wavelength. No cube is built and nothing is resampled. A line at the edge of a pixel's bandpass is exact (section 2.2).

| Need | Status |
|---|---|
| A value at any spot, source or not | every direction is covered by atoms of some size, each with weights on the latents, and several redshifts in one place where lines separate them (section 2.2). Measured where lines constrain them; elsewhere not determined |
| Positions at 6 arcsec | not from SPHEREx alone, and not from a catalogue (principle 7). Where sharper exposures of the cell are in the fit, their atoms carry the places, and SPHEREx's light is shared among them by the forward model. Elsewhere places are as coarse as SPHEREx gives. HST and JWST cover only part of the cell |
| Redshift in a blend | the grid search on the redshift uses the likelihood of the whole blend (section 2.6), not one atom's fluxes |
| Structure below 6 arcsec | not from SPHEREx. Where sharper exposures are in the fit, their atoms carry the places and sizes, and SPHEREx's 102 channels constrain those atoms' weights and redshifts |
| The zero of the redshift | a convention (section 2.10): the latents do not drift together. Its true value is one constant for the whole sky, a label attached afterwards. The spectroscopic rows of zensus are for a comparison later, outside the fit |
| The foreground | zodiacal light is 75% to 92% of the blank level (*measured*): a model in the Sun's frame and time. It is polarised (*from memory*), so any polarisation of the instrument turns it into a level that follows the orientation of the telescope (section 2.2) |
| Weak signals at large scales | the measurement of section 2.17. With a foreground that large, the kept share (F14) of the wide cells is the number that decides what SPHEREx measures there; it is not known |
| Time | a place's 102 channels are taken on different dates: light that varies or moves makes a false spectrum |

**Kinematics: redshift, not velocities.** One resolution element is 2,500 to 7,300 km/s; the mission states 0.003 in $\Delta z/(1+z)$
for its brightest galaxies, about 900 km/s (*from memory*). The spread therefore stays at zero for SPHEREx alone, except perhaps
for the broadest elements.

**What is honest to promise per spot.** Where light is detected: a redshift and weights on the latents, with an interval; a depth
only weakly from SPHEREx alone, since attenuation is small beyond 1 micrometre, and better where bluer exposures are in the fit.
In every cell of the tree, light detected or not: the measurement of section 2.17. In a wide cell: the latents along redshift
where lines constrain them. In one empty 6-arcsecond pixel: nothing measured. How much of the split along redshift and
latents SPHEREx determines is not known. In a toy with 102 narrow channels, 6 latents and 16 intervals of redshift, every
channel of a cell is determined, at 139 times (median) the error it would have alone; with six broad bands none is
(*calculated*, with random latents: the sizes are illustrative; section 2.17).

**Size.** The release holds $4.9\times10^{12}$ pixel values; one order-5 cell holds $4\times10^{8}$ on average. At the budget speed of
section 2.13 the release is about 500 GPUs for a week; at today's speed it is out of reach. The baseline is the published per-pixel fit
of six fixed spectral vectors (section 1.5).

### 2.15 What every fit to date used

No fit has used this section. The fits of appendix A used appendix E.11: 60,000 positive Gaussian items per 20-arcsecond box, placed
blind, with a floor on their size; a spectrum of 12 fixed bumps or decoded from a few latents; six affine numbers per exposure for
the geometry; a kernel network with one code per exposure and no variation over the detector; a published throughput curve with a
smooth correction and a gain; six background numbers per exposure; an optimiser stopped by a clock. Every datum was a pixel of a
calibrated image. Fourteen restrictions held only because the box was small (listed in appendix F.2). Results from those fits are evidence for or against elements of this section only where
section 2.12 says so.

### 2.16 Where this formulation comes from: the reviews and the corrections

**Versions 4 and 5 (26 November).** Three outside reviews by other models were checked point by point, against the document and
by calculation (18 points on version 4, 13 on version 5). What they established and this section keeps:

| Established | Where it is here |
|---|---|
| A floor on sizes does not fix the common blur; atoms may be exact points | section 2.10 |
| The power of $(1+z)$ is 3 for photons and for MJy/sr | (F3) |
| The foreground goes through the same integral as the sky; a kernel is integrated over the pixel, once; optics are read where the light comes from | (F4), (F5) |
| No table over wavelength; cost figures only when measured; every gate names its metric | (F6); sections 2.13 and 2.4 |
| The instrument and the noise are not fitted against a sky inferred from other exposures; the score is the predictive density | section 2.7 |
| Flux, not surface brightness, is stored; light is compared, never counts of atoms | (F1), (F9) |
| A saturation flag is not a measurement of "at least this bright" | section 2.3 |
| A cost left in the fit biases sizes, kernel and latents | section 2.6: no cost is in any fit |
| The predictor's ignorance must never be zero; its threshold must be bounded; summed over orders it piles up on compact light | (F9): prior odds, one split, two bounds |
| A small error of the kernel gives false births on bright cores | section 2.3: the model's own error as a term of the noise |
| Weights before attenuation are not held by any datum | (F1): weights are light that arrives |
| Attenuation in front varies with direction and with redshift | (F1): the depth in front $T(\mathbf r,z)$ |
| Atoms of different redshift, spread or depth cannot be merged by their weights | section 2.4 |

Not adopted and still to be measured: dropping the cross terms of (F6); a wider placing Gaussian (section 2.13).

**Corrections of 26 November.** No modelling centred on sources: the model has to take sources and diffuse background alike, and
what matters is the underlying physics. Few latents, common to all atoms: there may be billions of atoms, but no atom has latents
of its own. Asking whether a few latents are enough brought the depth and the spread. The aim (principle 9) brought the
measurement of record (section 2.17).

**27 November: the questions behind version 6.** Besides the change of notation:

- *Is data = R[sky] + noise the most general equation? Is noise always additive?* No. Version 5 already wrote a linear
  expected signal and a distribution around it, but it abbreviated the distribution, and it used two approximations that its own
  list did not state: the detector's map applied to the mean, and a multiplicative error taken as independent from datum to
  datum. It also took data as independent, which is the assumption that would first hurt a weak signal summed over a large area.
  Here: (G2), (F7), section 2.11.
- *Are diffuse and compact components of the sky separated by scales set by hand?* In the
  equation, no; in the procedure, yes. Version 5 had atoms fixed on the tree "at coarse orders" beside free ones, an attenuation
  in front on "coarse cells", and switches of the computation on "much" smaller or wider, none with a number. Here: one
  population (section 2.2), shortcuts by a bound (section 2.4), values born at any order (section 2.8).
- *Can one formulation serve every wavelength, with the sky model unchanged and only the instrument and noise models different?*
  Here: (G1), (G2), sections 2.3 and 2.8.

**27 November, later: linearity and additivity, catalogues, polarisation.** Two sentences of the earlier text were tested, "Every
datum is one linear functional of the sky" and "data = R[sky] + noise": are they approximations, or the most general form?

- The first was worded too strongly. The expected signal that reaches a detector is linear in the sky, exactly, under three
  conditions (section 2.0); the recorded number is not; and the distribution of a datum may need expected signals that are not
  data. The second is an approximation on both counts. Here: (G1), (G2), the table under them, and the one law of the light's
  own noise (section 2.3). Calibrated inputs are listed as an approximation (section 2.11).
- Catalogue rows were first kept as a separate kind of measurement. They were taken out, because catalogues add selection
  effects. Here: principle 7; no catalogue row in the loss, in the search or in a convention (sections
  2.6 and 2.10). What exposures cannot fix was always an exact degeneracy; it is now a label and no longer a borrowed
  measurement.
- Polarisation was added to the formulation before any polarisation data: it changes the type of the two primitives and nothing
  after them, it costs nothing for data that are blind to it, and it matters before any polarimeter is in the fit (section 2.2).
  Here: (F1), (F4), (F6).

**The fourth outside review (of version 6; 27 November).** Each
point was checked by calculation (`check_fourth_review.py`). The first is an error that a 2 × 2
example shows at once: the numbers quoted in this section had been checked, and its estimator had not.

| # | Point | Verdict | Where it went |
|---|---|---|---|
| 1 | One pseudo-inverse of the whole information matrix gives a wrong variance, and a kept share of 4, for a sky mode degenerate with a background | confirmed: 1/4 where the truth is "not measured", and the number changes with the unit of the background | (F12) to (F14): the instrument is taken out first, with a range test. On channels that are determined the two forms agree (6,000 of 6,000 cases); the test was what was missing |
| 2 | The probes must be those of one order at a time | confirmed: stacked, no channel is determined | (F12) |
| 3 | The cross-product of two halves keeps a noise bias, whether they share the fit or cross their atoms | confirmed: $0.012\pm0.0003$ of the noise variance of a cell, in a toy on pure noise | section 2.17: three folds ($0.0002\pm0.0003$) |
| 3b | Its first alternative: two fits that share no data | **not confirmed**: $0.015\pm0.0003$ in the same toy, since each fit then chooses its atoms on the data it measures | not adopted |
| 4 | The weight has to be said complex Hermitian | agreed: it was implied by its four numbers and not written | (F1); section 2.2 |
| 5 | For complex data the plain transpose in (F11) is not real | agreed as a clarification: a complex datum already counted as two real ones | section 2.6 |
| 6 | "Polarisation enters through $A$ alone" cannot hold a centre or a shape of the kernel that differs between the two polarisations | confirmed | (F5): matrix coefficients on the shape terms |
| 7 | A curve of rotation common to the whole sky cannot be made zero at a reference wavelength of each atom | confirmed. The review subtracts the atom's own term at the reference; taken one step further here: the whole path angle is subtracted, what lies in front included, so that the weight is what arrives | (F1); section 2.10 |
| 8 | Non-negative redshifts forbid light shifted to the blue and hang the zero of the sky on one atom | confirmed | section 2.10: any real shift; the latents do not drift together |
| 9 | Once light at many redshifts shares latents, the flux scale is free only up to a power law; fixing the mean correction at each wavelength freezes an instrument that is alone there | confirmed: rank one for a power law, a second singular value of $10^{-2}$ for a bump of 10% | section 2.10: two numbers fixed, the rest left to the data |
| 10 | A latent normalised over 25 units of $\ln\lambda$ ties weights to wavelengths that are not observed, with $10^{11}$ between the two ends | confirmed | (F1): the domain $D$. One consequence stays open: the unit of sums over latents (section 2.11) |
| 11 | The bulk of the light as the frame that does not rotate | adopted, as a convention | section 2.10 |
| 12 | Smearing in time; gains that depend on direction; visibilities that share a receiver | agreed | (F6); section 2.11 |
| 13 | Stop iterating on paper; run checks 0a to 0c and test 1 | checks 0a to 0c were run on 27 November (appendix A.13) | section 11.1 |

**A cold re-verification, and a fifth outside review (of version 6; 27 November).** This section was derived again from
scratch before building on it, and a review by another model was checked beside it.
Every point was tried on the smallest case that can decide it
(`check_cold_reverify.py`, `check_outside_review_27nov.py`, `check_version7.py`). In the table, "cold"
is what the re-verification found, "review" what the outside review found, and "both" what each found on its own.

| # | Point | Found by | Verdict, with its number | Where it went |
|---|---|---|---|---|
| 1 | With a free level per exposure, no single cell passes the range test of (F13) | review | confirmed: 0 of 16 cells; differences of cells pass at a kept share of 1.000; with one known level, 16 of 16 | section 2.17: estimates for combinations; the default report is the differences among sub-cells |
| 2 | The channels of cell, redshift and latent are not determined on broad bands; a sum of intervals is not a measurement | cold | confirmed: 0 of 32 with six bands, 96 of 96 with 102 narrow channels (toy latents) | section 2.17: the record is the pair of (F12); the determined combinations of each cell's block |
| 3 | The cut between determined and not depends on units | cold | confirmed: the count changes in 676 of 1,000 systems, and in none with the shares kept | section 2.17: a cut with no unit |
| 4 | A convention left free among the instrument's numbers takes with it every channel that holds light | review | confirmed | section 2.17: conventions imposed as constraints |
| 5 | An atom that a fold does not see makes its cell fail; the weights of all atoms make the wide system large | review | confirmed | section 2.17: flagged; atoms taken out tile by tile |
| 6 | A cell's estimate counts light with the weight of where it falls; masks follow light; a cross-product of folds that share a pattern is inflated | cold | confirmed: 1.23 or 0.31; 0.81 and 0.42; 2.04 against 0.99. One suspicion of the re-verification itself was wrong: the photon noise of light the model holds does not bias a cell (1.000) | section 2.17: the window; folds that differ in orientation and dither |
| 7 | "Light moved from an atom to its probe is in the null space" | both | false for a cell that the data resolve: information 0.75 | section 2.17 |
| 8 | Birth without the cost and removal under it: the round can go in circles | review | confirmed: forever at a correlation of $-0.3$; 16% of random cases | section 2.6: both tests without a cost |
| 9 | Under the cost, compact light keeps a wide atom alive, and blended light stays below the threshold | review | confirmed: 6.5 standard deviations on 25 points with nothing diffuse (the review's own figures, 7.4 and 18%, are for another setup); 3.5 stays beside a neighbour correlated at 0.5 | section 2.6 |
| 10 | The review's fix: remove by the gain of the fit, with no cost | review | taken, and what it gives up measured: 3 false atoms per 100 cases against 12; more true atoms missed; the best set reached in 78% to 88% of cases | section 2.6 |
| 11 | (F6) for a pair of receivers lacks the term along the line of sight | review | confirmed: 0.291 at 0 against 0.376 at $+0.445$ on the sphere. **The re-verification had listed this form as holding: it had checked the flat case only** | (F6) |
| 12 | (F7) defines the curvature as the second derivative, which reads the datum | both | confirmed: a level of 0.10 comes out as 1.10 | (F7): the expected curvature |
| 13 | For a variance that follows the signal, the exact slope has a second term and the information is larger | review | **not confirmed.** Three times the information is a property of a literal Gaussian; for the laws of light the slope $(y-\mu)/V$ is exact and the information is $1/V$ (1.00 in simulation) | section 2.3: the wording only |
| 14 | A tail for rare events breaks log-concavity, and the linearity of (F12) | review | confirmed: second derivative $-1.02$ and $-3.43$. Added: a cut at 4 standard deviations shifts the mean by its own error over $6\times10^{7}$ data | section 2.3: reweighting in the fit; in the measurement a cut at 5 or more, its shift added back |
| 15 | The real and the imaginary part of a visibility do not have the same noise | both | confirmed: 0.113 and 0.043, covariance $+0.036$ | section 2.3 |
| 16 | The depth in front is negative for light shifted to the blue, and changes when the redshift is relabelled | both | confirmed: $-0.05$; 0.11 | (F1): a layer at the observer; layers of smaller shift |
| 17 | The depth in front cannot be non-negative and of zero mean at once; in the Local Group the order along the line of sight is not the shift | cold | by inspection | sections 2.10 and 2.11 |
| 18 | The gate of test 1 asks for a centroid and an enclosed light that do not change with sub-pixel position | cold | the exact answer fails it: ±0.028 pixel; 0.977 to 0.997 | section 2.4 |
| 19 | The Hermitian part of kernel times response can be negative | review | confirmed: $-0.059$; $-0.0006$ at this section's own coefficient of 0.05 | (F5) |
| 20 | Turning an instrument does not separate circular polarisation; the symmetry is exact, not of first order | review | confirmed: $10^{-16}$ for circular, 0.2 to 0.3 for linear | section 2.10 |
| 21 | A constant added to the curve of rotation changes no datum; the reference wavelength is not defined at the start | review | confirmed ($10^{-15}$); by inspection | section 2.10 |
| 22 | The zero of the redshift is one constant per group of latents; the mean of their centres jumps | cold | confirmed: $10^{-15}$; a factor of 1.45 | section 2.10 |
| 23 | "Zero first moment for every $K_q$" forbids the term that moves one polarisation against the other | cold | confirmed: its first moment is 1 | section 2.10 |
| 24 | A median over atoms depends on how light is cut, and fixes two of the three rates | both | confirmed: 0 becomes 10 mas a year | section 2.10: cells of one order; three rates |
| 24b | The re-verification's own fix: a mean weighted by light | cold | **does not hold**: 9.1 of 10 mas a year | not adopted |
| 24c | The review's fixes: parallaxes held non-negative; the rate fixed on the pointings | review | the first **does not hold**: $+3.3$ standard deviations on every atom. The second was not calculated and is not taken: it would tie the rate to each telescope's guide stars | not adopted |
| 25 | The curve of attenuation set to one at 0.55 micrometres | both | by inspection | section 2.10 |
| 26 | The rest-frame content of a cell omits the share of a latent inside $D$; widening $D$ is not a known factor | both | confirmed: 0.97 at redshift 0, 0.25 at 6 | sections 2.2 and 2.5 |
| 27 | A merge weighted by signed coefficients | review | confirmed: a variance of $-360$ | section 2.4 |
| 28 | "Never fitted against a sky inferred from other exposures" is broken for the numbers of one exposure | cold | by inspection | section 2.7 |
| 29 | A share of light is not a probability that light exists (F9) | review | argued, not calculated | section 2.5: stated; to be settled before test 4 |
| 30 | Numbers: ±18%; 85 GPU-years; the list of what is chosen by hand | cold | $+39\%$ and $-32\%$; 190 to 630 | sections 2.3, 2.13 and 2.8 |
| 31 | On a field at one redshift any $c(\lambda)$ is degenerate with the collecting response | review | already in section 2.10 | — |
| 32 | The pixel-area factor for inputs in MJy/sr; a split by visit on every field | review | the first needs the headers, which are not read. The second is not possible on SMACS with NIRCam: one visit | sections 2.7 and 11.1 |

*Tested by neither:* the predictor (F8) beyond its algebra; the round on real data; any cost; the statements marked "from memory
of the literature".

**Follow-up check of version 7 (27 November; `check_version7b.py`).** Four fixes were
applied before freezing version 7: (i) births in (F11) use the 1D likelihood-ratio gain $\Lambda^{\rm 1D}_{nk}>\tilde k^{2}$
rather than $g_{nk}>\tilde k\sqrt{I_{nk}}$, preventing an infinite birth-death loop on low-count Poisson/X-ray data
($\mu_0=1, y=8 \Rightarrow g/\sqrt I=7.00$ vs $\Lambda=19.27<25$; $\mu_0=0.01, y=1 \Rightarrow 9.90$ vs $7.23<25$); (ii) the
rare-event cut of section 2.3 applies only on detectors with a rare-event tail in $p_e$, using the core law's tail probability
(so single X-ray photons at $9.9\sigma$ are not discarded); (iii) section 2.17 states that the unmarginalized normal equations
$(\mathbf g,\mathbf I)$ (not the Schur complements $(\mathbf g_{\rm marg},\mathbf I_{\rm marg})$) add over exposures, tiles
and instruments whenever nuisances are shared ($0+0=0$ vs joint $0.200$); (iv) the fine-to-coarse window uses the marginalized
cross-information $\mathbf I_{{\rm marg},sf}=\mathbf I_{sf}-\mathbf I_{sn}\mathbf I_{nn}^{+}\mathbf I_{nf}$, not raw
$\mathbf I_{sf}$ (raw gave wrong sign `-1` vs true `+3` on a 4-pixel toy with a gradient nuisance).

**Choices made in writing this version, still open to review.** The correlation of two receivers written beside the pixel in (F4), and the
closed form for it. The unit of the sky stated as photons per unit $\ln\lambda$ from radio to X-rays, and photons as the unit
of sums over latents, which is open. The two conditions on a shortcut of the computation, and the zero-sum one in particular.
The damping of an atom's step by its own metric as what replaces atoms fixed on the tree. The conventions that take the place of
each catalogue anchor (section 2.10): the latents that do not drift together as the zero of the redshift, the bulk of the light
taken as still, zero mean and zero slope for the corrections of the flux scale. The three folds of section 2.17. One state of
polarisation per atom and latent; the rotation as a learned curve that starts as the square of the wavelength; a reference
wavelength per atom. The letters. *Added in version 7:* which atoms exist decided by a threshold on the gain of the fit, in place
of a cost, and the greedy search for it; the differences among sub-cells as the default report, the window, and the cut by
shares kept; the layer at the observer as its own term, and the order along the line of sight read from the shift; rare events
set apart at 5 standard deviations or more in the measurement; the conventions rewritten in section 2.10 (cells of one order for
the frame, the zero of the redshift per group of latents, two numbers for each curve).

### 2.17 The measurement of record: linear, no threshold, at every scale

The atoms are how the model holds sharp light with few numbers. They are not the measurement. An atom exists only above a
threshold, its weight cannot be negative, and where it is born depends on the noise and, with the predictor on, on a prediction.
Each of these would bias a signal that lies far below the noise of any one place. What is measured is defined here, and it is the
product of record. It is written once, for every kind of data: it reads the instruments only through $M$ and $W_e$.

**A probe in every channel.** The cells $c$ of the tree at every order, the intervals $Z$ of redshift and the $K$ latents are
fixed before the data are seen. A channel is $m=(c,Z,k)$. Its probe is a unit of arriving light spread evenly over the cell and
over the interval, with a column of $M$ over the data of every exposure, by (F6). A channel holds four signed numbers: the
intensity and the three numbers of its polarisation. Data blind to polarisation determine the first only. The equations below
are written for the intensity; the other three go the same way. A channel is where light is asked for. Whether the data answer
is decided below, and it is decided for combinations of channels, not for channels one by one.

**Three folds of the visits.** The visits of the fit are split in three. Fold C fits everything that is not linear: which atoms
exist and where, their shapes and redshifts, the latents, the parts of the instruments that exposures share. Folds A and B each
take the linear step below on their own data, with the fit of C held. The numbers that belong to one exposure (its vector, its
levels) start from a fit with the sky of C held, and are free in the step. Folds A and B are drawn to differ in orientation and
in dither pattern wherever the visits allow, for the reason given under the window below.

**One linear step from the fit, one order at a time, with the instrument taken out first.** For one order of the tree, let
$\mathbf q_s$ stack an amplitude $v_m$ for every probe of that order (zero at the fit) and the weights of the atoms that exist.
Let $\mathbf q_n$ stack every other free number: of the instruments, of the foregrounds, of the additive terms and of what lies
in front, **with the conventions of section 2.10 imposed on them as constraints**. A convention left free takes with it every
channel it touches: with a flux scale free among the instrument's numbers, no channel that holds light is determined
(*calculated*, `check_outside_review_27nov.py`). With $\mathbf q=(\mathbf q_s,\mathbf q_n)$, at the fit,

$$
\mathbf g=\sum_{e}\Big(\frac{\partial\mu_e}{\partial\mathbf q}\Big)^{\!\top}\frac{\partial\ln p_e}{\partial\mu_e}
=\begin{pmatrix}\mathbf g_s\\ \mathbf g_n\end{pmatrix},\qquad
\mathbf I=\sum_{e}\Big(\frac{\partial\mu_e}{\partial\mathbf q}\Big)^{\!\top}W_e\,\frac{\partial\mu_e}{\partial\mathbf q}
=\begin{pmatrix}\mathbf I_{ss}&\mathbf I_{sn}\\ \mathbf I_{ns}&\mathbf I_{nn}\end{pmatrix},
$$

$$
\mathbf I_{\rm marg}=\mathbf I_{ss}-\mathbf I_{sn}\,\mathbf I_{nn}^{+}\,\mathbf I_{ns},\qquad
\mathbf g_{\rm marg}=\mathbf g_s-\mathbf I_{sn}\,\mathbf I_{nn}^{+}\,\mathbf g_n . \tag{F12}
$$

Here the slope is that of the core law of the data, with the data set apart as rare events left out, and $W_e$ is the expected
curvature (section 2.3): neither may read the datum in a way that is not linear.

**The record is the additive pair $(\mathbf g,\mathbf I)$ and the sky-only pair $(\mathbf g_{\rm marg},\mathbf I_{\rm marg})$,
for every order.** The unmarginalized normal equations $(\mathbf g,\mathbf I)$ are sums over exposures: they add over tiles,
over instruments and over data that come later (strictly private per-exposure or local-tile nuisances may be eliminated before
summing; shared nuisances stay in $(\mathbf g,\mathbf I)$ until the global elimination). Once summed, $(\mathbf g_{\rm marg},
\mathbf I_{\rm marg})$ is formed by (F12): the residual pushed back onto every probe and atom once every number of the
instrument is free, and the information left. Note that $(\mathbf g_{\rm marg},\mathbf I_{\rm marg})$ themselves do **not** add
across exposures, tiles or instruments that share a nuisance parameter: on one sky mode and one shared nuisance seen at two
wavelengths ($\mu_1=x+n$, $\mu_2=x+2n$), each instrument alone has $\mathbf I_{\rm marg}=0$ so their sum is $0$, whereas summing
$(\mathbf g,\mathbf I)$ first yields $\mathbf I_{\rm marg}=0.200$ (*calculated*, `check_version7b.py`).
Every estimate below is a function of $(\mathbf g_{\rm marg},\mathbf I_{\rm marg})$, and an estimate that today's data do not
determine can be formed the day more data are added to $(\mathbf g,\mathbf I)$.

**An estimate exists for a combination of channels.** Let $\mathbf a$ hold one coefficient per channel of the order, and $R$ be
the linear map that sums the weights of the atoms into the channels and adds the probes. With $\mathbf I_{\rm marg}^{-}$ any
generalised inverse of $\mathbf I_{\rm marg}$:

$$
\hat x_{\mathbf a}=\mathbf a^{\top}R\,\big(\hat{\mathbf q}_s+\mathbf I_{\rm marg}^{-}\,\mathbf g_{\rm marg}\big),\qquad
\mathrm{Var}\big[\hat x_{\mathbf a}\big]=\mathbf a^{\top}R\;\mathbf I_{\rm marg}^{-}\,R^{\top}\mathbf a
\qquad\text{if and only if } R^{\top}\mathbf a \text{ lies in the range of } \mathbf I_{\rm marg}. \tag{F13}
$$

Where the condition holds, the estimate does not depend on which inverse is used; where it does not, two inverses give two
answers (a difference among four sub-cells: the same value from both; one cell alone: 0.56 and 0.60 for a true 3.67;
*calculated*, `check_version7.py`). A combination that fails is not determined: it has no estimate, and
its variance is infinite.

**Which combinations are determined.** Version 6 tested channels one by one. On our data that test leaves nothing, for three
separate reasons, each *calculated* (`check_cold_reverify.py`, `check_outside_review_27nov.py`):

- *The level of a cell is not determined by cameras whose exposures each have a free level.* The same amount of light added to
  every cell of an order is exactly what those levels take, and every cell alone contains it. With 16 cells and four dithered
  exposures, 0 of 16 cells pass; with one exposure of known level, 16 of 16 do, at kept shares of 0.68 to 1.00. None of the
  exposures of SMACS or of the LMC has a known level.
- *Differences inside an order are determined.* In the same example the difference of two cells passes with a kept share of
  1.000. **The default report of an order is therefore, for each cell of the order above, the three differences among its four
  sub-cells:** combinations of zero sum, into which no level enters. They are the detail of the light at that order. They do not
  repeat from one order to the next, and with the cells of the coarsest order, where an instrument of known level gives them,
  they hold the same information as the cells of every order.
- *Along redshift and latents, a cell has as many determined combinations as its data have independent measurements in
  wavelength.* Six broad bands determine at most six combinations of the channels $(Z,k)$ of a cell. With 4 latents and 8
  intervals none of the 32 channels is determined, and neither is their sum, since which latent holds the light changes what the
  bands record. With 102 narrow channels, 6 latents and 16 intervals, 96 of 96 are, each at 139 times (median) the error it
  would have alone. These are toys with random latents: the sizes are illustrative, the count is not. So on imaging the report
  along $(Z,k)$ is the determined combinations of each cell's own block, in the order of their kept shares; the split by
  redshift and by latent is reported where it passes and nowhere else. A sum of intervals is not determined where the intervals
  are not, which version 6 claimed.

Two more cases follow from the same condition. An atom of fold C that a fold does not see, in a gap or under a mask, has no
information in that fold, and the cell that contains it fails; that cell is reported with the atom's light taken from fold C,
and flagged. And a combination may be reported after projection onto what is determined, with the inverse taken in units of
each channel's own standard deviation: a cell then comes out as itself minus a mean of the area (*calculated*). Such a number is
only read with its window, below.

**The cut between zero and not zero** is taken with no unit. $\mathbf I_{\rm marg}$ and $\mathbf I_{ss}$ are written in units of
each channel's own standard deviation with the instrument held (the diagonal of $\mathbf I_{ss}$ scaled to one). The eigenvalues
of $\mathbf I_{\rm marg}$ against $\mathbf I_{ss}$ then lie between 0 and 1 (to $10^{-8}$ in 1,000 random systems): they are the
kept shares of independent combinations, and a combination is determined where its share is above a stated rounding level.
Version 6 set the cut against the size of $\mathbf I_{ss}$. Re-expressing each number in another unit then changed how many
combinations count as determined in 676 of those 1,000 systems, against none here, and of two channels with information 1 and
$10^{-12}$, each fully determined, it rejected the second (*calculated*). The cut is never set against the largest value of
$\mathbf I_{\rm marg}$ itself: where the instrument takes everything, that value is rounding error (4,336 of 16,000 channels
wrongly declared determined in random cases, *calculated*).

**What each scale keeps.** The instrument's own freedom takes part of the sky with it: a level per exposure takes the level of
every order; a flat field, a foreground, the gains of receivers, the polarisation of an instrument and what lies in front take
others. $\mathbf I_{ss}$ is the information on the sky with all of those held, and $\mathbf I_{\rm marg}$ with all of them free:

$$
\mathrm{kept}(\mathbf a)=
\begin{cases}
\dfrac{\mathbf a^{\top}R\,\mathbf I_{ss}^{-}R^{\top}\mathbf a}{\mathbf a^{\top}R\,\mathbf I_{\rm marg}^{-}R^{\top}\mathbf a} & \text{if } R^{\top}\mathbf a \text{ lies in the range of } \mathbf I_{\rm marg},\\[10pt]
0 & \text{if it lies in the range of } \mathbf I_{ss} \text{ only.}
\end{cases} \tag{F14}
$$

It is the share of a combination's information that is left once the instrument is free. It lies between 0 and 1 because
$0\preceq\mathbf I_{\rm marg}\preceq\mathbf I_{ss}$ (6,000 of 6,000 random cases, *calculated*); it is $1-\rho^{2}$ for a
combination correlated at $\rho$ with one number of the instrument, and 0 for a pattern the instrument can take whole. A
combination that is not in the range of $\mathbf I_{ss}$ is not determined even with the instrument known (a smooth spectrum
does not split along redshift); it is reported as such, and no kept share is given. The kept share is reported per order of the
tree, for the differences among sub-cells and, where an instrument of known level is in the fit, for the cells. It is the number
that says whether "any scale" holds for a given set of exposures: near one for the detail of an order where dithers, rotations
and overlaps tie the exposures together; for the level, only what an instrument of known level brings. It also says what each
kind of instrument brings: pairs of receivers alone leave the detail of a wide order undetermined, since no pair sees a pattern
wider than its fringe, and a single dish or a camera with a known level restores it.

**What a reported number counts: its window.** An estimate is linear in the data, so it is linear in the true sky: it answers a
unit of light at any place, redshift and latent by a known amount. That function is its window. It comes from the same sums
with the instrument projected out: with $\mathbf I_{sf}$ the cross-information between the probes of the reported order and
those of the finest order $f$ the data determine, and $\mathbf I_{nf}$ between the instrument nuisances and order $f$, the
marginalized cross-information is $\mathbf I_{{\rm marg},sf}=\mathbf I_{sf}-\mathbf I_{sn}\mathbf I_{nn}^{+}\mathbf I_{nf}$
and the window of combination $\mathbf a$ is $\mathbf a^{\top}R\,\mathbf I_{\rm marg}^{-}\,\mathbf I_{{\rm marg},sf}$. Omitting
the nuisance projection $-\mathbf I_{sn}\mathbf I_{nn}^{+}\mathbf I_{nf}$ gives the wrong window whenever nuisances couple to
fine structure (raw $\mathbf I_{sf}$ gives $-1$ where the true response and the marginalized window both give $+3$ on a 4-pixel
toy with a gradient nuisance; *calculated*, `check_version7b.py`). Without noise, a report is its
window applied to the true sky (to $5\times10^{-15}$ in the example above, *calculated*).

- *Light spread like the probe is counted once. Other light is counted with the weight of where it falls.* In a cell of four
  pixels with variances 1, 1, 1 and 4, a unit of light counts as 1.23 or as 0.31 according to its pixel (*calculated*). With
  uniform noise, or with the photon noise of light the model already holds, it counts as 1.000 wherever it falls.
- *The weights are not unrelated to the light.* Masks follow bright light: faint light around a bright core whose centre is
  masked to 4 and to 8 pixels counts as 0.81 and 0.42. And a pattern of gaps repeats from one exposure to the next.
- *So each reported combination carries its window,* a wide cell is also reported as the plain sum of the finest determined
  order, which counts light evenly at the price of more noise, and a comparison with a model goes through the window.
- *What version 6 said, and what holds.* It said that faint compact light inside a cell is "noise, not bias" over many cells, and
  that no selection can touch the measurement. The threshold, the bound and the prediction cannot. Where the data are, and how
  they are weighted, can; the window states it.

**What else holds, and why.**

- **Why the instrument is taken out first, and not inverted together with the sky.** The first form of this section used one
  pseudo-inverse of the whole matrix $\mathbf I$, and was wrong (fourth review, section 2.16). Take one sky mode $x$ and one
  background $b$ with $\mu=x+b$: $\mathbf I$ is the 2 × 2 matrix of ones, its pseudo-inverse has 1/4 in every entry, and the
  "variance" of $x$ came out as 1/4, four times smaller than with $b$ known, where the truth is that $x$ is not measured at
  all. The number also changes with the unit in which $b$ is written (1/4 becomes $10^{-4}$ for a unit ten times smaller;
  *calculated*, `check_fourth_review.py`). With (F12), $\mathbf I_{\rm marg}=0$ and the range test says
  "not determined". On every combination that is determined the two forms give the same variance (6,000 of 6,000 random cases,
  *calculated*); what was missing is the test.
- **Why one order at a time.** The probe of a cell is the sum of the probes of its four sub-cells. Stacked together, the cells
  of all orders would leave no channel determined (*calculated*). Each order is its own estimate.
- **Linear in the data,** given the fit of fold C and the data it sets apart as rare events: no threshold on the sky, no bound,
  no prediction, nothing held back from a weight. $\Delta v_m$ may be negative.
- **Which atoms exist does not select what is measured.** The atoms were chosen on fold C, so the noise of the data being
  measured had no say in which atoms exist, and neither the threshold nor the prediction selects what is measured. Where an atom
  and the probe of its cell have the same pattern in the data (an atom that fills its cell, or that no datum resolves inside
  it), light moved from one to the other changes no estimate. Where they differ, the step tells them apart: for a point in a
  cell of 2 × 2 pixels the information along that direction is 0.75, not zero (*calculated*). The atom then holds its light at
  its place and the probe the rest. Version 6 called that direction a null space; it is one only in the first case.
- **The covariance is only as good as $p$.** With data taken as independent where they are not, the variance of (F13) is too
  small, and most so for wide cells (section 2.3). The check that does not depend on $p$ is the cross-product of folds A and B
  with nothing put in (section 11.1, test 6).
- **Wide orders are one system over the whole area.** $\mathbf g$ and $\mathbf I$ are sums over exposures, so tiles only add to
  them. The weights of the atoms are local: they are taken out tile by tile first, in the same way as the instrument. What is
  left is the wide channels and the numbers of the instruments that couple them, solved together, once. Version 6 left the
  weights of all atoms in that system.
- **Second-order statistics are cross-products of folds A and B.** A power spectrum, or a correlation between two combinations,
  is taken between $\hat x_A$ and $\hat x_B$. Each is linear in the noise of its own fold and does not depend on the noise of the
  other, so noise does not bias the product. On pure noise, in a toy with atoms chosen at 1.5 standard deviations
  (*calculated*): the cross-product is $0.0002\pm0.0003$ of the noise variance of a cell for three folds; $0.012\pm0.0003$ when
  the atoms for each half are chosen from the other half, as this section first had it; and $0.015\pm0.0003$ for two fits that
  share no data, because each then carries the bias of atoms chosen on the data it measures. The fourth review proposed that
  last form as an alternative; it does not hold.
- **A cross-product is read through both windows.** It is the product of the two windows applied to the sky. Where the two folds
  share an uneven pattern of weights, compact faint light is counted with the same uneven weight in both, and the product is
  inflated: 2.04 times the truth in a toy with one pattern for both folds, 0.99 with a pattern of its own for each
  (*calculated*, `check_cold_reverify.py`). This is why the two folds differ in orientation and dither.
- **What folds A and B share is the error of fold C.** It is not noise of A or of B. The step corrects it in everything
  $\mathbf q_s$ holds; it stays in what is held, which is the places, shapes and redshifts of atoms and the latents
  (section 2.11). The check is a second run with the folds exchanged.
- **The price.** Each fold has a share of the visits only. The folds need not be equal; their sizes are a choice (section 2.8).
- **Light as it arrives, and light behind what lies in front.** $\hat x$ is light as it arrives. Divided by the transmission of
  the depth in front it is the light behind it; the uncertainty of that depth is already in $\mathbf I_{\rm marg}$.
- **The atoms remain the sharp part:** places below a pixel, sizes, redshifts. Summed on the tree and completed by the step,
  they are this measurement.

*What is not claimed.* Nothing here has been run. (F12) is the map-making of microwave-background and intensity-mapping surveys
(published, *not verified by us*), written on the tree with the atoms taken out first. The step is linear about the fit, so it is
only as good as the fit. Each order is its own estimate. Neither the cost of the inverse nor that of the windows is measured
(section 2.13). Whether a signal put into real exposures below the threshold comes back unbiased, and at which scales, is test 6
of section 11.1.

---

## 3. What the baseline code is, exactly

*The code implements the formulation of appendix E, not section 2. Nothing of section 2 is built except the exact rendering of
compact items (`direct_compact`).*

`torchsky.map.exposure_fit` (the "minimal model" frozen on 18 November, appendix A.4) implements equations (3) with fixed bumps, (5), (6)
of appendix E, the lumped background and the noise model, with these differences from its equation (7), each of which is a declared approximation of the
*renderer*, not of the model:

1. The items are rasterised onto a grid of coefficients at 0.04 arcsec (each item integrated over a node's cell, the cell replaced by a
   Gaussian of equal variance).
2. The sky the instrument reads is the linear interpolant of that grid.
3. The kernel is tabulated on nested square grids (pitch doubling outwards from a sixth of a pixel, out to 10 arcsec) and applied by fast
   Fourier transforms on the interpolated sky.

*Measured, 22 November* (one item through a known kernel, closed-form answer): steps 1 and 2 widen every item by a fixed
$(0.04'')^2/4$ per axis. A point source at the smallest size comes out at 0.64 of its true peak under a short-wavelength NIRCam-like kernel
(error 38% of the peak), and items of 2 to 8 grid pitches still carry 5% to 0.4%. Section 6 gives the renderer that removes this.

Parameters in one 20-arcsecond box: 60,000 items × 17 numbers (1.02 million); about 33,000 network weights shared by everything; 29 numbers
per exposure (affine 6, background 6, gain 1, kernel code 16), plus stripes.

**What in the code stands in the way of dropping each restriction** (read from the source on 22 November):

| Restriction | State of the code | Work to drop it |
|---|---|---|
| kernel the same at every wavelength of a band | the kernel tables already have an axis for the wavelength nodes; the code is evaluated at the filter's pivot for all of them | one line; the kernel network is then evaluated 5 times more |
| kernel the same over the detector | the renderer already blends kernels evaluated at nodes on the detector; the network that made the code depend on position was deleted in the pruning | re-add it behind a learned scale |
| drifts with time; distortion fields; detector pattern | deleted in the pruning; the per-exposure terms remain | re-add behind learned scales, and test at detector size |
| likelihood N1 | written into two functions (`pix_loss`, `FieldOperator.sigma`) | make it one module with the interface (data, expected signal, pipeline error, context) → log-density |
| 12 fixed bumps | fixed basis; the spectral range is a global variable of the module, so two fits with different ranges in one process would collide | step 3; make the range a property of the fit |
| one box | the code for several tiles was moved from the prototype but `fit_sky` does not use it | step 4 |
| detectors up to 2,048 pixels | stripe and mask arrays are allocated 2,048 wide | size them from the instrument description (ACS is 4,096; ground mosaics are larger) |
| a channel is a pixel of an image patch | the renderer and the sampler work on image patches | channel types and pixel batches (steps 3 and 4) |
| static sky | none | appendix E.6 |
| three instruments | NIRCam, WFC3/IR, ACS/WFC descriptions | one description each for the next ones |
| the curvature product | its unknowns are the sky grid, which the new renderer no longer reads for compact items | superseded by section 8 |

---

## 4. Identifiability: every degeneracy and its convention

*The rule of this section stands for any formulation. Its table of conventions was written for appendix E; the conventions of the
formulation in force are in section 2.10.*

**The rule.** Any invertible linear map $G$ on skies, common to all exposures, that keeps each $\mathcal R_e G^{-1}$ inside the family of
allowed instrument rules, leaves every prediction unchanged:

$$
\nu \to G\,\nu, \qquad \mathcal R_e \to \mathcal R_e\,G^{-1}\quad\text{for all } e . \tag{8}
$$

A narrower instrument family leaves fewer such maps. Diversity removes a degeneracy only when it moves the instrument relative to the sky.
Each surviving one needs exactly one declared convention; more would be a constraint, fewer leaves the fit to drift.

| Degeneracy | What trades | Broken in part by | Convention in use | Status |
|---|---|---|---|---|
| Flux scale, a function of wavelength | sky × $c(\lambda)$, throughput ÷ $c(\lambda)$ | nothing | the reference instrument's mean log-throughput over its training exposures is zero at every node; its published curves define the scale | in the code |
| Common shift | sky shifted, translations shifted back | nothing | training translations have zero mean | in the code; an absolute frame needs one astrometric reference (a Gaia tie, not built) |
| Kernel centroid | kernel shifted against translations and sky | nothing | not fixed. Pinning it worsened held-out prediction on SMACS half fits and did not remove the 3 to 5 milliarcsecond difference between two fits | open |
| Common blur | sky convolved with $B$, every kernel deconvolved by $B$ | positivity on both sides; unresolved sources | today: no kernel sharper than one node of the sky grid, enforced by dilating all kernels together. Designed: a declared floor on item sizes, kernels untouched | the dilation rule reached 2.2 in one fit and ran away in a synthetic test; to be replaced (section 11, step 5) |
| Zero level | sky constant against background constants | foreground that varies in time or pointing | "median rule": per filter, the training exposures' background constants average to each exposure's data median | a stated convention; biased where there is no blank sky; a rule based on model-declared empty pixels biased long-wavelength fluxes by 8% to 17% on real data and was reverted |
| Kernel wings against background | wing light moved into a smooth additive term | bright sources at many detector positions | kernel integral is one inside 2 arcsec | in the code; pins sky flux to 0.98 to 1.00 of the mosaic in joint fits |
| Diffraction spikes against sky structure | a spike in the kernel or the same spike painted around every star | exposures at several roll angles | none; SMACS has one orientation | *measured*: one bright star carries nearly all of the loss against a grid sky at signal-to-noise 50 to 200 |
| Common rotation, plate scale, distortion | sky warped smoothly | dithers and rolls for distortion; nothing for rotation and scale | the header solution of the reference instrument | not examined |
| Detector gain against throughput field; detector slope against throughput | internal to the instrument | calibration frames | zero-mean field per detector; unit slope | relevant only with raw inputs |
| Amplitude against spectrum shape of an item (latent spectra, appendix E.11) | $a_n$ against a constant in $\ln S$ | nothing | the shape sums to one over the quadrature nodes | in the code (24 Nov) |
| Throughput field of the state against the flux scale | field mean against $c(\lambda)$ | nothing | the flux-scale rule above, with the field averaged on the 3 × 3 lattice | in the code (24 Nov) |
| Displacement field of the state against translations | field mean against $\boldsymbol t_e$ | nothing | the field has zero mean over each exposure's lattice and wavelength nodes | in the code (24 Nov) |
| Displacement field against a kernel that moves over the detector | internal to the instrument | nothing | none: only the sum is identified | open; harmless for prediction |
| Throughput in time against a variable sky | sky brightens, throughput falls | many sources at once | the sky is static: all of it goes to the instrument | a stated restriction |

The common-blur row matters most for the resolution claim. Only the Gaussian part of a common blur is exactly a translation along the size
axis ($\Sigma_n\to\Sigma_n+B$, kernel covariance $-B$); positivity of the kernel is expected to suppress the rest, which is not proven.

---

## 5. What "higher resolution from many views" can and cannot mean

*This section stands. Section 2.8 restates it for the formulation in force, from below a pixel to degrees.*

This section separates what the data contain from what a model adds, because the claim will be attacked here.

**One instrument, undersampled.** A telescope of aperture $D$ passes no spatial frequency above $D/\lambda$. A detector of pitch $p$
samples correctly only up to $1/(2p)$; above that, frequencies alias. $N$ exposures at different sub-pixel offsets give, at each frequency,
$N$ equations in the aliased unknowns, and the aliases separate. So dithered exposures contain the scene up to the optical cutoff, not the
pixel cutoff, and a model that never resamples can recover it (this is the classical argument of Lauer 1999 and of drizzle; from memory).
NIRCam short-wavelength pixels (0.031 arcsec) undersample F090W ($\lambda/D=0.029$ arcsec) by about a factor of two.

**Several instruments.** For a linear model with Gaussian noise the information on the sky at spatial frequency $\boldsymbol f$ and
wavelength $\lambda$ is the sum over exposures

$$
\mathcal I(\boldsymbol f,\lambda)\;=\;\sum_e \frac{A_e(\lambda)^2\,\big|\hat k_e(\boldsymbol f)\big|^2}{\sigma_e^2}\,n_e , \tag{9}
$$

with $\hat k_e$ the transfer function and $n_e$ the number of pixels per unit area. Each instrument contributes where its transfer function
is non-zero. Adding a blurrier instrument adds signal-to-noise at low frequencies and nothing beyond its own cutoff; the sharpest instrument
at a given wavelength sets the limit there. This is a real gain (depth at every scale each instrument reaches) and a real limit.

**Across wavelength.** A structure seen sharply at 0.9 micron says nothing, by itself, about the same structure at 4.4 micron, where the
telescope is five times blurrier. The model *does* transfer it, through the assumption that an item has one shape at every wavelength. That
is a low-rank assumption on the sky (shape × spectrum per item) and it is where "higher resolution from many views in position and
wavelength" comes from. It is an assumption, it is stated in appendix E.2, and it is testable: fit without one instrument or filter, predict
it, and compare with what a sharper instrument actually saw at that wavelength.

**Beyond the cutoff.** Positivity and compactness (a point source is one item at the floor) extrapolate beyond $D/\lambda$ for isolated
compact sources. This is super-resolution in the technical sense and it is only as good as the assumption that the source is compact.

**What we will claim, and how it is verified.** Not "sharper than the telescope", but: the sky recovered at the resolution the union of the
data supports, verified by an independent, sharper instrument that was held out. On SMACS: the sky fitted from HST alone (WFC3/IR at
0.13 arcsec pixels, about 0.15 arcsec resolution; ACS in the optical) predicts JWST NIRCam at matching wavelengths, with only JWST's own
instrument terms fitted. JWST is three times sharper and independent. The competing paper states that it could not do this validation.

---

## 6. Rendering: computing equation (7) of appendix E accurately and at a cost that follows the instrument

*This is the rendering of the earlier formulation, which the code uses: a kernel network tabulated on levels and applied by Fourier
transforms on small patches. Under section 2 the computation is that of section 2.4, whose two candidates are to be measured; the
exact rendering of compact items described here is one of the references for that measurement.*

**Requirements.** (i) Error below $10^{-3}$ of the brightest pixel for items of every size, since bright cores are where the baseline loses.
(ii) Cost for one instrument proportional to its own pixels, not to the finest detail on the sky. (iii) Differentiable in every parameter.

**The kernel is split by radius into levels.** Level $l$ holds the part of the kernel between two radii, tabulated on a grid of pitch
$p_l=p_0 2^l$ in the detector frame ($p_0$ a sixth of a pixel). The parts sum to the kernel. Fine levels hold the core; coarse levels hold
wings, which are smooth.

**Each level reads the sky at its own scale** (step 1, coded on 22 November behind a setting that is off by default):

- *Compact items* (larger width below 2 sky pitches) are evaluated as exact Gaussians on the nodes of each fine level, in that level's
  frame. No sky grid, no cell average, no interpolation. The node sum is then a quadrature of kernel × item, accurate when the item is at
  least 0.7 of the level's pitch wide (aliasing of a sampled Gaussian: $2e^{-2\pi^2\sigma^2/p^2}=1.3\times10^{-4}$ at 0.7). A level qualifies
  when its pitch is at most the item floor divided by 0.7.
- *Extended items* are point-sampled on the sky grid (no cell average) and read through a cubic B-spline, fourth order in pitch over width
  where the linear interpolant was second order.
- *Outer levels*, whose pitch is two sky pitches or more, read the grid box-averaged, as before. A wing is smooth, so merging items there
  costs nothing: this is "a coarse instrument reads merged items".

*Measured, 22 November.* Error of one rendered item against the closed form, as a fraction of the brightest pixel:

| Item width (sky pitches of 0.04 arcsec) | Baseline, kernel core 0.018 arcsec | New | Baseline, core 0.045 arcsec | New |
|---|---|---|---|---|
| 0.41 (the floor) | 0.38 | $1\times10^{-5}$ | 0.14 | $6\times10^{-5}$ |
| 1.0 | 0.16 | $9\times10^{-5}$ | 0.093 | $8\times10^{-5}$ |
| 1.9 | 0.058 | $4\times10^{-5}$ | 0.047 | $2\times10^{-5}$ |
| 2.1 | 0.049 | $5\times10^{-4}$ | 0.041 | $3\times10^{-4}$ |
| 4.0 | 0.015 | $4\times10^{-5}$ | 0.014 | $6\times10^{-5}$ |
| 8.0 | 0.004 | $1\times10^{-5}$ | 0.004 | $4\times10^{-5}$ |

Gradients agree with central differences to $10^{-5}$. Cost on a CPU, one patch, forward plus backward: 1.8 times the baseline. No timing on
a GPU yet and no fit on real exposures yet (the first are running as this is written).

*Expected consequence.* In the baseline the learned kernel can absorb the renderer's blur by becoming sharper than the telescope's, which is
what the dilation rule then fights, and which cannot be right for both compact and extended light at once. With the blur gone, the kernel
should relax to the telescope's and the worst point-source residual in F090W (0.26 in an earlier fit) should fall. Not yet shown.

**Still to do in the renderer** (designed): outer levels reading items merged on a grid at the level's own pitch instead of the 0.04 arcsec
grid, so that a coarse instrument (Spitzer at 1.2 arcsec, GALEX at 5 arcsec, a ground imager in poor seeing) never touches fine structure;
pixel batches instead of image patches; the kernel evaluated per wavelength node when it is allowed to vary across a band.

**The alternative we are not taking.** Closed-form overlaps between sky Gaussians and a Gaussian-mixture kernel (version 1 of this design,
and the competing paper). It has no grid at all and is elegant. It was dropped because a diffraction-limited kernel needs signed terms
(*measured*, appendix A.2) and many of them, and because it fixes the kernel family, against the rule that physics is not a constraint. It
remains the right renderer when the point-spread function is nearly Gaussian, and it is how the competing representation is run (section 10).

**Cost at scale: where we are and what the formulation allows.**

*Measured, 22 November, SMACS box:* 99 training exposures hold 8.2 million valid pixels. The baseline does one step in 2.2 s on one GPU, and a
step renders about 37,000 pixels (three batches of five patches). A 200-minute fit therefore visits each pixel about 25 times, at about
60 microseconds per pixel visit. The competing paper reports 873 million pixels, 11 passes, 8 hours on one (newer) GPU: about 3
microseconds per pixel visit, with a given, nearly Gaussian point-spread function and no instrument to learn. We are about 20 times more
expensive per pixel visit today, and the new renderer is 1.6 times more expensive again. At today's cost a trillion pixels would take
about 50 GPU-years; that is not a plan.

What the formulation allows, in the order it would be used:

| Lever | Why the formulation permits it | Expected gain |
|---|---|---|
| Train the instrument on a sample, then apply it | the instrument is a few shared networks; with it held, fitting the sky is convex in the fluxes (rule 1) | the trillion-pixel regime becomes one to three passes of a cheap, convex problem; this is the main lever |
| Tiles with halos, exposures processed where they are | (G1) is a sum over items and the loss a sum over exposures | wall time falls with the number of GPUs; pixels never move |
| Each kernel level reads items merged at its own pitch | a wing is smooth, so merging is exact to the level's own accuracy | cost follows each instrument's pixels, not the finest structure on the sky |
| Pixel batches instead of image patches; kernel tables shared by the exposures of one configuration | nothing in (7) needs a patch | removes most of the oversampled transforms |
| A network that proposes items from the data in one pass, refined by a few flux steps | items are local and shared templates are global | removes most iterations; not designed yet |

*Expected, not shown:* a target of one GPU-minute per million pixels (25 times better than today) is what makes a survey-sized fit
conceivable, and none of the levers above changes the model.

---

## 7. Inference

*Sections 7.1 and 7.2 describe what the code does. The inference of the formulation in force is section 2.6; the designs of 7.3 and
7.4 are its steps 2 and 1.*

### 7.1 Likelihood

This is level N1 of the ladder of appendix E.5: the form in today's code, not the general one.

$$
-\ln L \;=\; \sum_{e,\boldsymbol\xi}\Big[\tfrac{1}{2}\,\rho_\delta\big(z^2\big)+\ln\frac{\sigma_e}{\sigma^{\mathrm{pipe}}_e}\Big],
\qquad z=\frac{d_e-\mu_e}{\sigma_e},\qquad \rho_\delta = \text{Huber},\ \delta=3 . \tag{10}
$$

Plus priors on the per-exposure random effects only (kernel code, gain, affine matrix, stripes), each weighted as one exposure's worth of
pixels. **There is no prior on the sky.** What constrains it is positivity, the finite list of items, the size floor and the smooth spectral
basis.

*Alternative considered:* the variance computed from the current model and held fixed in the gradient (the competing paper does this, and
version 1 proposed it). It avoids the downward flux bias of data-based errors. The baseline instead trusts the pipeline's error plane up to a
learned factor. To be compared once raw inputs are used.

### 7.2 Optimisation today

Adam on everything at once, with separate step sizes; 5 image patches of 2.5 arcsec per step, half of them drawn around bright peaks with
exact reweighting; two sky-only steps before each joint step; a registration pre-pass; damped expectation-maximisation updates of the
random-effect scales. The fit stops on a clock (200 GPU-minutes per 20-arcsecond box), not on a convergence criterion.

### 7.3 Designed: alternate a flux step and an instrument step

With the instrument held, equation (7) of appendix E is linear in $a_n w_{nk}$ and the problem is convex with positivity (non-negative least squares, or a
Richardson–Lucy step for Poisson data, over items). With the sky held, the instrument is fitted by gradient steps. Reasons to expect a gain:
(i) the fit would stop by a criterion; (ii) components that can compensate one another do so less when they are not moved together. The
GalaxyGS ablation measured this on its own problem (error 0.152 jointly against 0.067 staged), and our diffraction spikes painted into the
sky are the same disease.

### 7.4 Designed: an adaptive population

Items added where the back-projected residual peaks in position, wavelength and size (the optimality condition of the convex problem over
measures; the same step as CLEAN), removed when their flux goes to zero. The competing paper uses the clone/split/prune rules of Gaussian
splatting and reports streak artefacts from elongated components. One form of relocation was tested here and made prediction worse
(*measured*, +0.29 in the headline, 17 Nov); relocation that leaves the rendered image unchanged (3DGS-MCMC, used by GalaxyGS) is different
and is to be tested once.

---

## 8. Uncertainty and trust

**What can be trusted is what has been predicted.** The primary evidence for the model is the prediction of exposures it never saw, scored
pixel by pixel against their noise (section 9.3). Every claim of quality in this work is a held-out score.

**Calibrated intervals after the fit (designed).** Let $\hat\mu_i$ and $\hat\sigma_i$ be the predicted value and the predicted noise of
pixel $i$ of a held-out exposure whose own instrument terms were fitted on other pixels. Take the scores $s_i=|d_i-\hat\mu_i|/\hat\sigma_i$
on a calibration set of held-out exposures. For a target coverage $1-\alpha$ let $q$ be the $\lceil(n+1)(1-\alpha)\rceil/n$ quantile of the
scores. Then $\hat\mu\pm q\,\hat\sigma$ covers a new held-out pixel with probability at least $1-\alpha$, with no assumption on the model,
*provided the scores are exchangeable*. Two things to respect:

- pixels of one exposure are not independent, so the calibration unit is the exposure (or the dither group), not the pixel;
- coverage should hold in each brightness range, not only on average, so $q$ is computed per bin of predicted signal-to-noise and per
  filter (conformal prediction within classes).

This gives intervals for *data*. For the *sky* itself, which no one observes directly, the same construction uses two fits on disjoint
halves of the exposures: the scores are $|I_a-I_b|/\sqrt{\sigma_a^2+\sigma_b^2}$ per resolution element, and they calibrate the stated error
of a sky image against the fit-to-fit variation. This covers noise, optimiser scatter and what two fits disagree on. It does not cover what
both halves share: the conventions of section 4, the kernel family, an error common to all exposures.

**What exists.** A curvature estimate (`SkyFit.product`): the model linearised in the sky grid and the backgrounds around the fit, one
Gauss–Newton step and a standard deviation from the inverse curvature by conjugate gradients. *Measured:* on a synthetic problem with known
truth its pulls have rms 0.96 to 1.10. On real SMACS half fits it understates the half-to-half difference on bright sources by 3 to 6 times,
because the instrument is held fixed in it (appendix A.5). It is a tool for the baseline and is not on the critical path any more.

---

## 9. Data and protocol

### 9.1 Fields and instruments

| Field | Why | Instruments on disk or reachable | State |
|---|---|---|---|
| SMACS J0723 (cluster, programme 2736) | Deep, six NIRCam filters, HST overlap, spectroscopy in the same programme | JWST NIRCam: F090W, F150W, F200W (0.031 arcsec pixels), F277W, F356W, F444W (0.063). HST WFC3/IR: F105W, F125W, F140W, F160W; ACS/WFC. JWST NIRISS slitless and NIRSpec multi-shutter spectroscopy; MIRI | NIRCam calibrated exposures and count-rate images and ramps on CANFAR. 74 WFC3/IR exposures listed for joint fits. Spectroscopy: availability in our download not yet checked |
| Large Magellanic Cloud (programmes 1476, 4447) | Crowded stars: point sources, astrometry, many exposures per detector pixel (680 in 1476) for the flat-field test | JWST NIRCam | Ten tiles planned; one tile fitted (appendix A.3). State of the 121 GB download to be confirmed |
| COSMOS | Area; ground instruments with variable seeing; the competing paper's field | CFHT, Subaru HSC, VISTA, HST, JWST, Spitzer, GALEX; SDSS and DESI for a direct comparison | Not downloaded |

The engineering box so far: SMACS, centre RA 110.8268, Dec −73.4544, 20.48 arcsec square (data region 1 arcsec larger on each side). In
the protocol's dither split, 111 NIRCam exposures are for training and 24 are held out.

### 9.2 Levels of rawness

Calibrated exposures (`_cal`) are the present input. Count-rate images (`_rate`: no flat, no flux calibration) have been fitted with a
learned gain per detector pixel: the learned map correlates 0.40 to 0.50 with the official flat where the noise allows 0.56 to 0.67
(*measured*, SMACS, 17 Nov), but each SMACS pixel is seen only 4 to 6 times and prediction did not improve. Ramps (`_uncal`) and calibration
frames as exposures of trivial scenes are designed (version 2) and not run. The standing aim is as raw as possible; it waits for a field with
many exposures per pixel.

### 9.3 Protocol version 1

Fixed before the comparisons and shared by every method.

- **Splits.** Lists of training and held-out exposures per field, fixed once with a recorded seed: by dither position, and by filter (one
  filter held out entirely).
- **Masks.** For each held-out exposure: valid pixels, the signal-to-noise of the official mosaic at each pixel (used only to bin scores),
  and the pipeline error times a noise factor per detector.
- **A method writes** one predicted image per held-out exposure. On the held-out exposure it may fit only that exposure's own instrument
  terms (background, affine, gain, kernel code, stripes), never anything about the sky. Ours are cross-fitted: each pixel is predicted by
  terms fitted on the other half of interleaved 4 × 4 pixel blocks.
- **Score.** $\chi^2/N=\frac{1}{|\mathcal M|}\sum(d-\hat\mu)^2/(\nu\sigma^{\mathrm{pipe}})^2$ in bins of mosaic signal-to-noise (<1, 1 to 5, 5 to
  20, 20 to 50, 50 to 200, >200); the "headline" is signal-to-noise 5 and above. Paired differences between methods on identical pixels,
  with intervals from a bootstrap over dither groups. Residual cross-power by angular scale between disjoint exposure groups.
- **Known weaknesses of the score.** Two fits of one configuration differ by 0.15 to 0.17 in the headline, all from bright pixels: single-fit
  differences below 0.2 are not results. The scorer's optional background offset favours models that follow noise and is not used. The score
  cannot see how blur is split between sky and kernel; the cross-instrument test of section 5 is what does.

---

### 9.4 SPHEREx, first full data release (12 Nov 2026)

*What the formulation in force gives for SPHEREx, and the first cell (the Extended Groth Strip), are in section 2.14. The facts below
stand; "what it takes in the code" and "order" were written for appendix E.*

Facts gathered on 22 Nov from the archive's documents and from metadata queries (a research pass; the explanatory supplement, version 2.1,
is the source to re-read before any fit).

| | |
|---|---|
| What is released | Every exposure of surveys 1 and 2 (24 Apr 2025 to 14 May 2026), reprocessed: about 1.18 million detector images (945,725 wide, 233,681 deep). The later quick release 3 has the same processing. No ramps; no catalogues yet |
| One file | One detector of one exposure: 2040 × 2040 pixels of 6.15 arcsec, 113.6 s, in MJy/sr, with flags, variance, a zodiacal-light model (not subtracted), an empirical point-spread function per zone of the detector (33 × 33 samples at 5 times the pixel), and the wavelength of every pixel |
| Wavelength | Six detectors, 0.75 to 5.0 micrometres; the filter varies linearly across each detector, so every pixel has its own narrow band: resolving power 35 to 41 below 3.8 micrometres, 112 to 128 above. A sky position gets its 102 channels from 102 pointings |
| Sampling | The optics give 3 to 5.5 arcsec; the pixel is 6.15 arcsec: undersampled everywhere |
| Coverage of our fields | SMACS box: 381 detector images in the release plus 227 in quick release 3 (about two per channel per survey); outside the deep field. LMC astrometric field (RA 80.5, Dec −69.5), where our JWST tiles are: 846 wide plus 3,932 deep images, and 378 plus 1,930 in quick release 3 |
| Access | Cut-outs by position from the archive, or the whole files from a public cloud bucket; no account |
| Stated caveats | Zodiacal light, a helium airglow line at 1.083 micrometres and auroral lines are in the images; persistence is masked, not corrected; ghosts partly flagged; astrometry 0.3 arcsec rms; absolute calibration 1%, with 3% extra scatter on repeated stars that the variance does not hold |

**Why this instrument matters here.** It is the case the formulation was written for and that no broad-band camera tests: in equation (1) of appendix E
the throughput depends on the channel, $P_e(c\mid\boldsymbol\theta,\ln\lambda)$, and for SPHEREx it changes from pixel to pixel.
Wavelength is then a coordinate that the instrument samples by moving, exactly as it samples position by dithering. Each exposure is a
different cut through $(\boldsymbol\theta,\ln\lambda)$; a pixel of 6 arcsec at 102 wavelengths next to NIRCam's 0.03 arcsec in six bands is
the two-instrument problem at its extreme. The LMC field has both, deeply.

**What it takes in the code** (each a restriction of appendix E.7 to drop):

| Restriction today | For SPHEREx |
|---|---|
| One filter curve per exposure | One narrow bandpass per pixel. Over a cut of a few pixels it is one bandpass per cut: the centre moves by $1.8\times10^{-4}$ in $\ln\lambda$ per pixel, 0.7% of a channel width. Over a tile it is a field |
| Twelve fixed bumps in wavelength (resolving power about 5) | A dictionary resolved at the instrument's resolving power (order of work, step 3), or the decoder of appendix E.8 |
| A free background per exposure | In a 20-arcsecond box SPHEREx has 3 × 3 pixels: a free constant per exposure removes almost everything it measures. The zodiacal model in the file becomes a warm start with one learned scale, and the box must grow to arcminutes (step 4) |
| Kernel conditioned on a filter curve | Unchanged: the kernel network already takes wavelength and the curve as inputs. The delivered point-spread function is a warm start and a comparison, as for JWST |
| Static sky | Two years of visits: variable stars in the LMC (step T) |

**Order.** (i) Cut-outs of the release around the SMACS box and around one LMC tile, at 3 arcmin, with a manifest. (ii) The loader: an
instrument description with a bandpass per cut. (iii) First test, no new model: with the sky of a JWST fit held fixed (the response-only
fit of appendix A.7), fit only SPHEREx's response and predict held-out SPHEREx exposures. It asks whether six NIRCam bands predict 102
channels, and where they do not is the measure of what the latents of appendix E.8 must hold. (iv) The joint fit with the dictionary.

**Approximations in this section.** Counts are detector footprints that contain the position, before flags. The per-channel depth was not
found as a number. Nothing here was verified on a file yet.

---

**First look at real files (23 Nov; Groth Strip cell centre, RA 214.20, Dec +52.80; 18 cut-outs, one full frame, calibration files; 445 MB).**
The full notes, with every number tagged measured or documented, are in [`spherex_data_notes.md`](spherex_data_notes.md). What changes the
plan, all *measured* unless said:

- **Coverage.** 426 images cover the cell centre (263 in the first data release, 163 in the third quick release, none deep), in three
  seasons, 113.58 s each. They sample each detector's whole wavelength range at a spacing of 0.16 to 0.33 of a bandwidth: that is the
  spectrum of a fixed sky position.
- **A cut-out is not one wavelength.** Wavelength runs along detector rows (0.18 to 0.86 nm per pixel); a cut-out of 0.25 degree spans
  more than one bandwidth. The bandpass is a property of the *pixel*, read from a separate per-detector file (documented as the one to
  use; the in-file table is for display). So a SPHEREx channel needs a bandpass per pixel, not per exposure.
- **The variance.** Its square root matches the blank-sky scatter to 3% and it contains source and sky photon noise, but it is computed
  from each pixel's own noisy value; inverse-variance weighting with it is biased low by 1% to 3% of the sky. The variance must come from
  the model image: level N2 of appendix E.5 is needed from the start.
- **The image includes the zodiacal light.** The file's zodiacal model is 75% to 92% of the blank-sky level and leaves a pedestal; the
  helium airglow line at 1.083 micrometres, aurora and shuttle glow are in the image and not in that model. A free smooth background per
  exposure is required (we have one).
- **Geometry.** A tangent projection with third-order polynomial distortion of up to 75 arcsec (12 pixels); pixel solid angle varies by
  2.4% over a frame, which matters for point sources because the image is surface brightness. Not yet tested against torchsky's WCS code.
- **Point-spread function.** A static effective function in 441 zones per detector (21 × 21), 33 × 33 stamps oversampled five times,
  pixel response included, full width 1.1 to 1.25 pixels: heavily undersampled, and it varies over the detector. Our kernel has no
  variation over the detector today (appendix E.7), so that slot must be re-opened for SPHEREx; the stamps can feed the kernel start of
  appendix A.8.
- **Flags.** 22 bits; one marks sources (30% of pixels), the others remove 3% to 8%; about 0.03% of unflagged pixels are still beyond
  5σ, so the likelihood needs a robust tail.

Not done: comparison with an external catalogue; the variance formula on detectors other than detector 3; the solid-angle convention for
point sources (a 1% to 3% effect).

### 9.5 Catalogues: zensus and pensus

*Under the formulation in force (section 2, principle 7) no catalogue enters the model, the loss, the search or a convention,
because catalogues add selection effects. The catalogues below come later, outside the fit: to compare, and to attach the labels of
section 2.10. Their role as anchors, written in appendix E.9, belonged to the earlier formulation.*

Read on 22 Nov from `/arc/projects/hats` (listing and release files only; no table was opened).

| | |
|---|---|
| zensus, release 20261019 | 1,169,651,709 objects over the whole sky, merged from spectroscopic and photometric redshift sources. 6.5% (about 76 million) have a spectroscopic redshift, each with an error and a calibrated probability of being right (`wspec`, calibrated for 54 surveys); 10.4% (about 121 million) a photometric redshift with an interval; 94% have class probabilities (galaxy, star, active nucleus). A new release is being made |
| Format | HATS: Parquet files on HEALPix cells, order 5, with a 5-arcsecond margin copy for cross-matching; also one flat Parquet file |
| pensus | The outer join of the photometry catalogues of the major surveys; its folders were created on 11 Nov and are empty so far. Thirty-two survey folders sit beside it (Gaia, 2MASS, AllWISE, CatWISE, PS1, Legacy Survey, DES, HSC, Euclid, UNIONS, SDSS, GALEX, eROSITA and others) |
| In the code | `torchsky.catalogs` takes Arrow batches; reading Parquet stays at the application boundary |

---

### 9.6 Candidate cells for the rest-frame test

*Measured* on 22 Nov: every cell of zensus 20261019 was read (redshift and class columns only; `zensus_cells.py`, results in
`/arc/projects/ots/adass2026/onesky_v3/zensus_cells/`). "Reliable" means a spectroscopic redshift with `wspec` at least 0.9: 62.9 million
over the sky, of 76.5 million with a value. The median cell holds 76 reliable galaxy redshifts below 0.6; one cell in ten holds more than
3,000. SPHEREx counts are detector images that contain the cell centre, from the archive's metadata, release plus quick release 3.

| Cell (order 5, nested) | Centre (RA, Dec) | Ecliptic latitude | Reliable redshifts below 0.6 / all | SPHEREx images | Sharper instruments | Remarks |
|---|---|---|---|---|---|---|
| 6814, COSMOS | 150.47, +2.39 | −9° | 38,512 / 95,827 | 289 | HST, JWST, HSC and the rest of our ladder | Most redshifts (three quarters from one deep compilation, so mostly faint); thinnest SPHEREx coverage and the brightest zodiacal light; the competing paper's field |
| 2856, Extended Groth Strip | 214.20, +52.80 | +60° | 13,001 / 33,852 | 426 | HST, JWST | DESI, DEEP2 and DEEP3; one of zensus's two validation fields |
| 2538, ELAIS-N1 | 241.88, +54.34 | +72° | 9,522 / 25,660 | 505 | HSC deep | Mostly DESI |
| 2901, north ecliptic pole | 267.19, +66.44 | +89° | 6,493 / 22,278 | about 29,600 (28,700 deep) | Euclid's northern deep field (not checked what is public) | SPHEREx deep field: a hundred times the exposures. Galactic latitude +31°. Which surveys supply the redshifts was not listed |

**Reading.** The first test wants many anchors that SPHEREx actually detects, a sharper instrument to check against, and a cost that
allows many trials. The Groth Strip cell is the cheap one at the depth the whole sky has; the pole cell is where depth shows what the
decoder can resolve. zensus has no magnitudes, so "detected by SPHEREx" is not known per row; redshift below 0.6 stands in for it.
*Estimates, not measured:* cut-outs of half a degree are about 6 MB each (the point-spread-function table travels with every cut-out),
so about 3 GB for the Groth Strip and about 170 GB for the pole.

---

## 10. The competing representations, run under the same protocol

We do not compare with numbers quoted from papers on other data. Each competing representation is implemented and run on our exposures,
under protocol version 1, with the same held-out exposures.

| | Ours | Spectro-Spatial Survey Fusion | GalaxyGS |
|---|---|---|---|
| Sky | positive Gaussian items, fixed count, 12 bumps (dictionary with shift: step 3) | positive Gaussians grown and pruned; 32 learned templates on 96 knots with a shift per component | Gaussians with spectra confined to a principal-component basis from reference spectra; separate stellar and dust populations; an attenuation field |
| Instrument | learned kernel, throughput, registration, background, noise | given: point-spread function as a signed Gaussian mixture, header astrometry, background subtracted beforehand | none in the paper |
| Rendering | kernel levels, items at exact positions | closed form | 3-D splatting with opacity |
| How it is run here | as is | their representation and optimiser, with a point-spread function per filter supplied to it as a Gaussian mixture (fitted to the official JWST model and, as a second arm, to our learned kernel), header astrometry and a pre-subtracted background | its spectral parameterisation and its two-population geometry as arms inside our instrument model, since it has no instrument model and its 3-D geometry needs viewpoints the sky does not give |

**Axes of comparison.**

| Axis | Measure |
|---|---|
| Quality | held-out $\chi^2/N$ per brightness bin and per filter, paired; flux against the official mosaic; worst point-source residual; held-out filter prediction (their own test: they report 28 to 603 on source pixels and flux ratios of 0.45 to 1.16) |
| Resolution | cross-instrument prediction of a sharper instrument; residual power by angular scale |
| Uncertainty | coverage of calibrated intervals per brightness bin on held-out exposures; half-difference pulls. The competing papers give no uncertainty, so their residual scatter is used as their implied error |
| Scalability | GPU-hours and peak memory per square arcminute and per million pixels, at equal held-out score; number of sky parameters per unit area |
| Generalisation | prediction through an instrument never fitted (their HSC test; ours HST → JWST and JWST → HST); a filter never fitted; a new exposure under different conditions |

Being fair to them matters as much as beating them: where their choice is better (their cost per pixel, their spectra, their adaptive
population) it will show, and it tells us what to adopt.

**State of the two comparators (22 November).**

- *Spectro-Spatial Survey Fusion.* Their released snapshot (github.com/GeorgeVassilakis/survey-fusion-paper-code, Apache-2.0) was read, not
  run: it is tied to SDSS (data loaders, the point-spread-function eigenimages, the noise model, fused GPU kernels sized for their run).
  The comparator is an independent re-implementation of the representation and of the recipe, with every setting taken from their
  configuration (appendix D). Its renderer was checked against a separately written dense sum: agreement to $8\times10^{-5}$ of the peak
  (*measured*). The first three runs on SMACS ran out of GPU memory; fixed and relaunched 22 Nov, 23:32 UTC (appendix A.6).
- *GalaxyGS.* No public code was found (searched: the paper, GitHub by title, method name and authors). Its task, predicting a galaxy from a
  viewpoint that was not observed, has no counterpart on the real sky, which is seen from one place; a head-to-head on its own benchmark
  would need a 3-D version of our model and is not planned. What is comparable is tested as arms inside our instrument model: spectra confined
  to a low-dimensional basis with bounded scores, two populations with their own geometry, staged fitting. Not yet built.

---

## 11. Order of work

### 11.1 Under the formulation in force (section 2)

Check 0 reads saved outputs and fits nothing. No test is on a 20-arcsecond box: the smallest
bed is one full detector footprint of each instrument in the fit. Each line says what it tells about the target of section 2.1.

| # | Question | Test bed | Measure | What it tells about the target; if it fails |
|---|---|---|---|---|
| 0a | Why do LMC observations 1, 4 and 104 not fit? | saved residuals. At F277W alone their median bright-pixel $\chi^2/N$ is 1,371, 2,167 and 593, against 30, 39 and 29 for observations 3, 6 and 103 (*measured from the saved file, 26 Nov*). An outside review reports that the first group has short exposures in another readout mode (21.5 s against 96.6 s; from the programme file, *not checked by us*) | the same stars in short and deep exposures: cores, wings, flags, usable ramp groups | whether saturation and ramps must be modelled (F7) before any wide field with mixed depths. **Done 27 November (appendix A.13): neither.** These exposures were read twice per pixel, so cosmic-ray hits cannot be flagged; about 26 such pixels per exposure carry 99% of the chi-square of the bright class, and without them these observations fit like the others. What is needed: a bright class chosen on the model, and the rare-event term of (F7). The held-out LMC scores held the same hits: scored again, the 12-hour control is at 1.264 [1.17, 1.42], not 2.186 |
| 0b | Does the floor on sizes explain compact sources 0.10 arcsec wide? | saved SMACS fits | the fitted kernel convolved with the floor, against the official kernel, per filter | whether exact points are a requirement or a nicety. **Done 27 November (appendix A.13): a requirement for the kernel to mean anything, not for prediction.** On the star field the fitted kernel is the official one deconvolved by the floor (within 5% in width, six filters). On the cluster field the split of the blur is not pinned and two seeds disagree. The floor itself does not make sources 0.10 arcsec wide |
| 0c | Which of motion, kernel and colour moves the HST compact sources between seeds? | saved residual stamps, source by source | — (the stamps alone cannot separate the three) | whether (F2) is needed between HST and JWST epochs. **Done 27 November (appendix A.13): yes.** One compact source moves by 4.9 ± 0.35 mas per year over the 9.3 years of HST exposures, a neighbour with it; the two hold 53% of the chi-square of the bright sources. Not the kernel. The flux of the brightest source is unexplained |
| 1 | Which calculus computes (F6), and how fast? | first one undersampled NIRCam detector with a directly pixel-integrated reference; then WFC3/IR, SPHEREx (441 zones), one ground camera | the gate of section 2.4 (flux constant; centroid and enclosed light against the reference); the error of each shortcut summed per atom and exposure, which must be zero; forward and transpose timed apart; sparse and crowded; memory; tile edges | the budget of section 2.13 is met or the plan is re-costed. If neither candidate passes: tables at exact offsets for the core (built) |
| 2 | Does stage one (one population of atoms tried at every order, points, births and removals by (F11), weights on the likelihood alone) fit a full detector footprint? | first pure noise on the real footprint and masks; then the LMC and SMACS, full detectors | on pure noise, births per area against the rate expected at $k_\sigma$, and the summed light against zero; the same sky from two starts, compared as light per cell and per order; rounds to the criterion; births by the pushed-back residual against births by the gain; the bright end against the competing recipe; blank-sky bias; births on one fold of the visits, fluxes on another, and the share of births that the second fold confirms, per order | the reference solver holds or does not, and at which order births stop being sky. If not: the reported gap says where |
| 3 | Does the factored instrument learn at detector scale, and does the form hold a SPHEREx cell in the rest frame? | full detectors with dithers and epochs; the Extended Groth Strip cell (section 2.14) | held-out exposures, against the per-pixel fit of six fixed spectral vectors. Redshifts are compared with catalogues afterwards, outside the fit and once one constant is set (section 2.10) | this is the instrument and the rest frame; there is no fallback, only a slower route |
| 4 | Does the predictor across scales pay (stage two)? | the fitted tables of tests 2 and 3 | untouched visits, as the trust of (F9) rises from zero; atoms born only thanks to the prediction are marked | zero trust is kept; the predictor is then a product (continuation, surprise map), not part of the fit |
| 5 | Deeper? More resolved? | a quarter of the exposures against three quarters; two half skies; a proper coaddition as the baseline | depth at equal exposure time; coherence of the two halves against spatial frequency | the project's claim is withdrawn, not the model |
| 6 | Is a signal below the threshold measured without bias, and at which scales? | the real exposures of tests 2 and 3, with a known faint pattern added to them at several scales; the three folds of the visits of section 2.17 | recovered amplitude over the amplitude put in, read through the window, per order of the tree: for the differences among sub-cells, and for the cells where a level is known; the kept share (F14) beside it; the cross-product of folds A and B with nothing put in | this is the aim itself (section 2.1, requirement 9). Where a scale does not come back, "any scale" is withdrawn for that set of exposures, and (F14) says which freedom of the instrument took it |
| 7 | Does a second kind of instrument go through the same sky, with no change to the sky? | **not chosen**: radio and X-ray data over a field already fitted | the sky fitted without the new instrument predicts its held-out data through $h_i$ and $p$ alone; then the same score with it in the fit; the latents and atoms born by the new data; the kept share (F14) per order, with and without it | requirement 10 of section 2.1. If the sky has to change form, "only the instrument and the noise change" is withdrawn |

Checks 0 and tests 1, 2 and 6 need no new data. Test 7 needs data that are not chosen, and the two forms of section 2.3 that are
not built (a pair of receivers; photon counting). Test 6 adds a known pattern to real exposures: it is the one place where
something synthetic is needed, because a bias far below the noise cannot be read off real data alone. Test 3 needs the Groth Strip cell: 18 cut-outs and one full frame are in hand; the whole
cell is about 3 GB (*estimate*). Ground data and area (COSMOS) are not downloaded. A scoring protocol with three sets of visits
(section 2.7) is to be written before test 2. SMACS with NIRCam is one visit, so its unit is a dither position. The headers of
both fields are to be read first: readout pattern, groups, and the units of the pixel values and of the pixel area.

### 11.2 Before 26 November (appendix E), kept for the record

Steps of this table that were run on 20-arcsecond boxes are stopped. Steps 4, 5 and the adaptive population, which decide scale, were
never started; they are now parts of section 2.

Each step is scored on real exposures. Synthetic checks are limited to the numerical accuracy of the operator.

| # | Build | Gate |
|---|---|---|
| 1 | Compact items at exact positions; extended items point-sampled with a cubic read | Operator error below $10^{-3}$ (passed). SMACS: worst F090W point-source residual from 0.26 to below 0.05; held-out score not worse in any bin |
| 2 | Cross-instrument test (HST → JWST, JWST → HST, joint) and a held-out filter | Run 22 to 23 Nov (appendix A.7). JWST → HST and the joint fit are scored: both lose to each instrument fitted alone, and the spectrum between filters is the suspect, which moves step 3 forward. HST → JWST fails the gate even with the registration given (4.9 against 1.65 at F150W): the HST-only sky holds nothing usable below HST's resolution. Gate: an HST sky predicts held-out JWST at 0.9 and 1.5 micrometres no worse than the official JWST mosaic does; a JWST sky predicts held-out HST as well as HST's own fit. The loss on bright JWST pixels in joint fits (headline 2.35; 13.7 against 6.5 at signal-to-noise 50 to 200) is re-measured by the two joint runs |
| 3 | Wavelength: shared learned dictionary with a shift per item; NIRSpec shutters, then NIRISS slitless | Held-out spectra predicted; held-out filter better than with 12 bumps |
| 4 | Reading scales and tiles: outer levels read items merged at their own pitch; several tiles with one instrument model | Cost per instrument follows its pixels; one NIRCam footprint; LMC tiles beat the pipeline at equal budget |
| 5 | Flux step and the blur floor on the sky | The fit stops by a criterion; the dilation rule removed without loss |
| 6 | Calibrated intervals (section 8) | Coverage per brightness bin |
| 7 | COSMOS with ground instruments; compression of the item list in the rest frame | — |
| C | The two competing representations under the protocol (section 10), in parallel with steps 1 to 3 | Every axis of section 10 filled |
| L | The likelihood as one replaceable module; levels N2 and N3 of appendix E.5 first | Held-out log-density improves; the score against the fixed pipeline error does not get worse. 24 Nov: blank-sky noise plus photon noise from the model's signal (appendix E.11), not yet a module |
| S | Re-open the pruned slots (kernel across the detector and across the band, drifts in time, distortion) behind learned scales | Tested on a full detector and on a field with many epochs, not on a 20-arcsecond box. Built 24 Nov as one state with three decoders (appendix E.11); first fits are still on 20-arcsecond boxes (LMC: eight dates, 28 visits) |
| T | Time: variable and moving items | LMC stars across epochs: proper motions against Gaia |
| Z | Items as a few learned latents (appendix E.8): Z0 after the fit, then Z1 inside it | The held-out score against the number of latents; Z1 no worse than free spectra at the $d$ where Z0 flattens. Z1 built 24 Nov (appendix E.11), fits running (A.12) |
| R | The rest frame with anchors (appendix E.9): rows of zensus as seeds and as the convention for the shift; then rows as measurements | One HEALPix cell with dense spectroscopy: held-out redshifts recovered, their intervals calibrated; catalogue rows predicted |
| X | SPHEREx (section 9.4): cut-outs, loader, response-only test against a JWST sky, then the joint fit | Held-out SPHEREx exposures predicted in the LMC field; item spectra at resolving power 40 checked against NIRSpec where it exists |

---

## 12. Questions on which criticism is wanted

**On the formulation in force (section 2).** To decide: (a) the ten instruments and the field of 2 square degrees (COSMOS is the
obvious one; none of it is downloaded); (b) calibrated inputs first, or raw from the start; (c) whether the measurement of
section 2.17 serves the aim; (d) which radio and X-ray data.
Criticism most wanted: whether a response function and a distribution per datum (G1, G2, F4) hold every instrument with no change
to the sky; whether one state of polarisation per atom and latent is enough, and whether the polarisation of our instruments matters given
how their orientation changes; whether any convention of section 2.10 still hides a selection, now that no catalogue anchors it; which couplings of the noise matter first for a weak signal over a
large area; whether a few common latents with a predictor across scales (F8, F9) is the neutral form wanted; how few latents
suffice, from radio to X-rays; whether three operations (shift, spread, attenuation) and a depth in front are the right minimum,
and what tells depth from a redder mix over a narrow range of wavelength; whether the linear step of section 2.17 is the right
measurement for a signal below the noise, and what else in the model could select or absorb such a signal; whether a prediction
should enter only through the odds of (F9); whether the cost $k_\sigma\sqrt{I_{nk}}$ is the right one for births in crowded
cores; whether anything on the list of section 2.8 (what is still chosen by hand) is a scale in disguise; which calculus for the
kernel. Question 1 below is answered by section 2.10; questions 2 and 3 by (F1);
question 4 by section 2.6; questions 8 and 9 wait on test 1.

**Questions written for the earlier formulation (appendix E); most still stand.**

1. **The common-blur degeneracy.** Is a declared floor on item sizes, with positive kernels left free, enough to make the split between sky
   and kernel unique in practice when unresolved sources are present? What is the cleanest proof or counter-example?
2. **One shape per item at every wavelength.** It is what transfers resolution across wavelength (section 5) and it is false for real
   galaxies. What is the least restrictive replacement that keeps positions pinned across filters?
3. **The spectral dictionary with a shift.** With broad-band imaging only, shift and template mix are nearly degenerate. Which spectra, and
   how many, make the rest-frame reading identifiable? Is there a parameterisation in which the degenerate direction is explicit?
4. **Positivity bias.** A non-negative sky is biased upward in empty regions and its error is asymmetric. Is there a formulation that keeps
   positivity of the sky while letting noise be fitted symmetrically (for instance positivity on scales, not on amplitudes)?
5. **The zero level** when no blank sky exists in the field. Is there any convention better than "tied to the data median" before many
   tiles are available?
6. **Diffraction spikes with one roll angle.** Without a second orientation, is there a data-driven way to assign a spike to the kernel
   rather than to the sky, other than the fact that it repeats around every bright source?
7. **Conformal intervals with spatially correlated residuals.** What is the right exchangeable unit, and how many held-out exposures are
   needed for a useful guarantee per brightness bin?
8. **Rendering.** Is there a formulation of $K_e(\boldsymbol u;\Sigma)$, the kernel with size as a coordinate, that a network can represent
   directly with the scale-space consistency $\partial K/\partial t=\tfrac{1}{2}\nabla^2K$ built in, so that no level tables are needed?
9. **Scaling.** The competing paper fits 873 million pixels in 8 GPU-hours with a given, nearly Gaussian point-spread function. What is the
   cheapest exact treatment of a structured, learned kernel with wings to 10 arcsec?
10. **A learned noise model that cannot eat the signal.** With the sky and $q_e$ both free, what structure (training $q_e$ on held-out
    pixels only, hierarchical bounds, calibration frames) guarantees that a misfit of the sky is not explained away as variance?
11. **Keeping the flux step convex.** Which families of $q_e$ beyond Poisson and fixed-variance Gaussian keep the fit of the fluxes convex,
    or reducible to a short sequence of convex problems?
12. **What would falsify the approach?** Our list: adding an instrument makes another instrument's held-out prediction worse and no
    diagnosis by angular scale explains it; a sharper held-out instrument is predicted no better than by interpolating the blurrier one;
    the learned kernel does not converge to the same function from disjoint halves of the data.

---

## 13. History and lessons

*Written on 21 and 22 December 2026 from sections 2.0 and 2.16, appendices A and F, the earlier versions and the roadmap. Scores are held-out reduced chi-square at
signal-to-noise 5 and above unless said otherwise; 1 is ideal.*

### 13.1 How the formulation changed

| Version | Date | What it said | Why it changed |
|---|---|---|---|
| 1 | 12 Nov | Sky and instrument both as clouds of non-negative Gaussian blobs in position, wavelength and size | Design only. It named the blur degeneracy, the rule that generates every degeneracy, and the eight restrictions of the earlier code (A.1, F.1) |
| 2 | 13 Nov | Raw inputs, items with a learned profile, a predictor of fine scales from coarse ones, a surprise map | The learned profile lost to plain Gaussians and was dropped by its own rule. Tests on real data followed until 18 Nov (A.3). The predictor was not run (A.2, F.1) |
| 3 | 22 Nov | A short plan: shared spectra read at a redshift, compact light rendered at exact offsets | Absorbed by this document the same day |
| Appendix E | 22 to 24 Nov | Positive items with shared spectra, a learned kernel per exposure, then one latent sky seen through each exposure's environment | The code had kept only a restricted form of it: affine geometry, a basic noise model, no variation over the detector (A.11) |
| 4 | 26 Nov, for some hours | After a review of appendix E against 2 square degrees and ten instruments (F.2): rows with latents of their own, read through one shared decoder; a network that updates them | It was centred on sources. Two outside reviews (F.3): flux and not surface brightness is stored; atoms may be exact points; no numbers fitted on the data that score them (2.16) |
| 5 | 26 Nov | A few rest-frame spectra for the whole sky, atoms with weights and three operations, a linear measurement of record | A third review: no cost may stay in a fit (F.3). It still separated diffuse and compact light by scales set by hand, and wrote the noise law only in short form (2.0) |
| 6 | 27 Nov | One form for every wavelength; no set scales; no catalogue; polarisation from the start | A fourth review found the measurement of record wrong for modes degenerate with a background (2.16) |
| 7 | 27 Nov | The formulation in force | Written after a cold re-derivation and a fifth review. Four more fixes were made before it was frozen (2.16) |

### 13.2 What was run after version 7

| Run | Question | Result |
|---|---|---|
| Test 1, renderer | Which calculus computes (F6)? | A free-form kernel on a padded Fourier grid was chosen. It was timed on 2048 × 2048 pixels, and its accuracy checked on small stamps, where real kernels of WFC3/IR F160W and NIRCam F090W miss one gate each (F.6). Two edge faults were found later: atoms outside a cutout wrapped back in as ghosts, and atoms across an edge had wrong gradients. Both are fixed (roadmap 5.9 and 5.10) |
| Stage one, 28 and 29 Nov | Do the first full-detector fits predict held-out exposures? | Below both earlier fits in every brightness class on the cluster: 2.36 against 2.83 nats per pixel at 5 and above. Reduced chi-square near 6,400 on the star field, against 56 for a median of the training exposures. No fit had stopped on its criterion (F.6) |
| First passes of stages S2 and S3, 28 Nov | Do other instruments join without harm? | Reported as passed; the audit found otherwise. The joint fits are worse on the shallow instruments than fits to those alone, the redshifts were not recovered, and stage S3 is four separate fits (F.6) |
| Two repairs of the solver, 29 and 30 Nov | Is the variance right, and what may limit births? | The sky's photon noise had been counted twice: 1.87 times the pipeline's variance on NIRCam, 1.02 after. Births have no fixed number any more. In simulation that stops on its criterion when every exposure is registered, and never when some are displaced (F.6) |
| Learned spectra v1, v3 and v4, JWST with SPHEREx, 3 to 9 Dec | Do learned rest-frame spectra beat fixed hand-made ones? | Negative on real data. The scene model misses the JWST pixels at reduced chi-square near 340, so the spectra bend to absorb its errors (roadmap 5.1 to 5.7) |
| The same in simulation, 9 Dec | Is it the spectra or the fit? | Mostly the fit. Every fit started all atoms at zero, so the first atom of a blend took its neighbours' light. From a deblended start, learned spectra beat fixed ones on every held-out score. **Every comparison before 9 Dec is confounded by that start** (roadmap 5.8) |
| v5 to v5.2, 13 to 15 Dec | The same, on real data | Each stopped on a new fault of the image model, so the question was split into two tracks (roadmap 5.9 to 5.12) |
| Track A, SPHEREx alone, 16 Dec | Learned against fixed, without JWST in the likelihood | A tie: 1.64 for fixed and 1.68 for learned per held-out pixel. The 32-arcsecond box holds 11 sources that SPHEREx measures, four with a redshift, all in the cluster: too few to decide (roadmap 5.14 and 5.15) |
| Track B, JWST and HST imaging, 16 Dec | Do spectra learned from imaging predict filters never seen? | Negative, but not a verdict: 0.1% of the pixels, light that no atom explains, held all of the chi-square of the WFC3/IR exposures checked. A robust variance was added for run b2, whose result is not recorded here (roadmap 5.16) |
| Identifiability and coverage, 20 Dec | What can two cameras determine, and are the errors right? | The exact null directions are tabulated with the control that removes each. Over 256 simulated draws, the errors of separations and flux ratios are calibrated (roadmap 6.1 and 6.2) |
| Anchored redshifts, simulation, 20 Dec | Why does a bias survive spectroscopic anchors? | Dust, not a shift. With the anchors' dust known, the scatter of galaxy redshifts falls from 0.078 to 0.029 and the cluster bias from +0.170 to +0.067. One seed (roadmap 6.3) |

### 13.3 Lessons

**Degeneracies**

- A template shifted in $\ln\lambda$ trades exactly against $\ln(1+z)$. Blind learning fits the data better and keeps the redshift
  bias; only spectroscopic anchors, scored out of fold, remove it (roadmap 5).
- A template reddened by dust trades against less dust in every atom that uses it. Redshift anchors do not fix this (roadmap 6.3).
- The common blur can sit in the sky or in the kernel. With a floor on sizes, the fitted kernel is the official one deconvolved by
  the floor (A.13, check 0b).
- With a free level per exposure no single cell of the sky is measured; differences between cells are (2.17).

**Data**

- Register before fitting. In a simulated crowded field, two displaced exposures out of four took the held-out chi-square from 1.06 to
  917 and made the atoms grow without end (F.6).
- Read the headers of a field before scoring it. Three star-field observations looked unfittable for three days because nobody had
  read that they had two reads per pixel (A.13, check 0a). F.7 lists the traps of each camera.
- Count the rows of data against the unknowns before a launch. The first SPHEREx-only run had about 2,000 rows for 616 atoms with
  about six unknowns each (roadmap 5.14).
- One bad exposure can decide a comparison. One corrupt SPHEREx exposure with clean flags held 98.6% of the training chi-square and
  produced a false win for learned spectra. Weigh exposures by their own model-free fit, shrunk to the population (roadmap 5.15).
- An exposure read twice per pixel carries cosmic-ray hits that no pipeline can flag. In the star field 0.03% of the pixels held 42%
  of the chi-square (A.13, check 0a).
- Sources move. One compact source moves by 4.9 ± 0.35 mas per year, enough to unsettle a static fit of nine years of HST exposures
  (A.13, check 0c).
- At 6 arcseconds the flux of a blended atom depends on which neighbours are free. Neighbours need priors on their flux, not a hard
  choice between fitted and ignored (roadmap 5.15).

**Fitting**

- A background tied to the median of the data does not let the sky get deeper: the offset it leaves in empty sky does not average
  down with more exposures (F.1).
- Let the instrument absorb its own error before atoms can. With a fixed kernel, 100 to 250 atoms gathered around each saturated
  star (F.6).
- Use physics as a start, not as a constraint. From a generic start the kernel never found the diffraction pattern; from the official
  one it stayed near it with nothing holding it there (A.8).
- Weights computed from each pixel's own noisy value bias faint fluxes low by about 1%. The variance has to come from the model (A.11).
- Many losses were fits stopped early: twelve hours took the joint fit from 1.578 to 1.338 (A.12).
- More spectral freedom is not a cure by itself. With 24 or 36 bumps in place of 12 the joint fit got worse on HST and no better on
  JWST (A.9).
- One fractional flux error per filter, wide enough for the worst atoms, throws away nearly all the JWST information (roadmap 5.7).

**Judging**

- Read result files, not status lines. The first build was recorded as passed where its files showed fits stopped by a limit, a
  threshold typed in the code, and redshifts matched in position only (F.6).
- Put the score of "no sky" beside every chi-square in the hundreds. An unseen filter scored 524 where no sky at all scored 7.3 (F.6).
- A better variance can lower a score, by uncovering errors of the mean that a too large variance was hiding (F.6).
- Try an estimator on its smallest degenerate case before quoting numbers from it. A 2 × 2 example showed the first measurement of
  record to be wrong after its other numbers had been checked (2.16).
- Choose brightness classes on the model, never on the data (A.13, check 0a).
- Two seeds of one method can differ as much as two methods. Below about 0.05 nothing is established on the cluster field (A.12).
- Compare methods only on pixels that every method saw. Masks built on an older calibration hid a real gain (A.6).
- Do not quote an inverse-variance mean over exposures without a median beside it. Two exposures with errors far too small once gave
  a false offset and a false blur for SPHEREx (roadmap 5.15).
- Simulations in which every exposure covers the whole field cannot show edge faults (roadmap 5.9).

### 13.4 Claims that were withdrawn

| Claim | What replaced it |
|---|---|
| Three star-field observations cannot be fitted | They are fitted like the others; unflagged cosmic-ray hits carried the score (A.13) |
| Too few spectral bumps cause the joint loss | Not supported in the form tested (A.9) |
| Position scatter causes the misfit of bright sources | Less scatter, same score (A.10) |
| The failed registration explains why an HST sky does not predict JWST | It still fails with the registration given (A.7) |
| Latents with an instrument state are better on HST (first seed, 25 Nov) | The control moves as much from seed to seed (A.12) |
| 11 of 18 redshifts recovered blindly from SPHEREx and JWST (28 Nov) | Positions matched, not redshifts: one of 11 within 0.05 (F.6) |
| MIRI and Spitzer pass the "no harm" gate (28 Nov) | Half of the gate was not counted, and that half fails (F.6) |
| Learned spectra win on SPHEREx alone (first scores of 16 Dec) | One corrupt exposure; without it the arms tie (roadmap 5.15) |
| SPHEREx needs an offset and a broader kernel per detector | Medians show neither (roadmap 5.15) |

### 13.5 Still open

- Learned against fixed spectra on a field that can decide it.
- A fix for the dust zero point without known dust, repeated on more seeds.
- The scene model on JWST, whose misfit limits every use of its fluxes in the learned-spectra runs.
- Depth and resolution against a coaddition of the same exposures. The two tests that would decide are in F.2; neither has run on
  real exposures.
- A rule for births with one criterion and no typed sizes or separations (F.6).
- Why the joint fit loses most at F150W, and why the brightest HST source is 2% to 13% fainter than the model.
- The predictor across scales and the measurement of record on real exposures; so far they were tested only on simulated data
  (roadmap 1 and 4).

---

## Appendix A. Past experiments

Numbers are mean squared held-out residuals in units of the noise (1 is ideal, lower is better) unless said otherwise. "Headline" is
signal-to-noise 5 and above. Sources: versions 1 and 2 of this document, the handoff of 21 Nov, and the harness reports under
`torchsky-harness/campaigns/continuous_sky/`. Work before 12 November (the `smacs_four`, `opjoint` and `fieldop` series) is summarised in
`docs/continuous-sky-recap-2026-11-06.md` there and was not re-read for this document.

### A.1 Version 1, 12 November: the photon mixture (design only)

Sky and instrument both as clouds of non-negative Gaussian blobs in position, log wavelength and size; a datum as a double sum of closed-form
overlaps; the blur degeneracy as a translation along the size axis; a convex flux step with blobs added at residual peaks; nested HEALPix
cells as the key; a ladder from one SMACS box to the whole sky. It also reviewed the earlier formulation and found eight restrictions, of
which these are still open: wavelength treated as second class; one resolution per patch; the blur convention enforced on the instrument
side; kernel positivity as an undeclared approximation.

### A.2 Version 2 and its first tests, 13 November

Version 2 added raw inputs (ramps, calibration frames as exposures of trivial scenes), items with a learned profile, an ensemble predictor of
fine scales from coarse ones scored by a proper scoring rule on held-out pixels, and three separate products (measured sky, predicted
continuation, surprise map). Two tests ran the same day:

- *Representations with no instrument* (one synthetic 256 × 256 image; error against truth in noise units at 5,000 fitted numbers): pixel
  grid 2.79; hash-grid field 1.13; Gaussian items 0.43 to 0.86 (two codes); learned-profile items 1.10 to 1.14. Continuous size was kept; the
  learned profile was dropped by its own rule.
- *Rendering through a kernel* (stand-in kernels from a hexagonal pupil; target $10^{-3}$ of the peak): positive Gaussians on a pyramid
  failed ($3\times10^{-3}$ to $10^{-2}$, half of the spike signal); signed weights reached about $10^{-3}$; sampling the item passed for
  smooth extended profiles and failed for point sources (0.03 to 0.27), which need the kernel at the exact offset. Conclusion at the time:
  signed pyramid, exact offsets for compact light, sampling for extended light. The exact-offset part was not built until 22 November.

Never run from version 2: ramps, calibration frames, the predictor across scales, the surprise map, train-then-apply.

### A.3 Items on real data, 14 to 18 November

SMACS NIRCam, 200 GPU-minutes per fit, items rasterised onto the grid the old renderer read.

- Grid sky: 2.3 to 3.4 times the official mosaic's flux inside 1 arcsec, half of the kernel beyond 2 arcsec. Items: 1.06 to 1.16, then 0.98
  to 1.00 with wide items allowed; 90% to 97% of the kernel inside 2 arcsec, core widening with wavelength.
- Items against the official pipeline, paired: −0.141 at signal-to-noise 1 to 5, −0.103 at 5 to 20, −0.095 at 20 to 50 (all intervals
  exclude zero); level at 50 to 200; headline −0.133 [−0.270, −0.005].
- Where items lose to the grid: the wings of a few bright stars (one star carries 96% of the excess in a short-wavelength exposure).
- Dropped by a test each: a signed smooth grid under the items; moving faint items to positive residuals (+0.29); a rule tying the zero
  level to model-declared empty pixels (+0.42 and 16% flux bias at long wavelengths).
- Scorer artefact found: the protocol's optional background offset, fitted on the faintest mosaic pixels, hands a negative offset to any
  model that does not follow the held-out exposure's own noise. Scores without it are used.
- JWST and HST in one fit (18 Nov): learned HST throughput 5% below JWST's; held-out JWST unchanged within errors in one fit, but worse on
  bright pixels in three later joint fits (headline 2.35; 13.7 against 6.5 at signal-to-noise 50 to 200). Not diagnosed.
- LMC, one tile, 200 minutes: official pipeline 4.13, items 2.73, grid 2.89 in the headline. With ten tiles in one fit at the same budget
  both were worse than the pipeline: the limit was steps per tile.
- Count-rate input with a learned gain per pixel: recovers the flat with correlation 0.40 to 0.50 (noise limit 0.56 to 0.67); headline 2.48
  against 1.95 for its calibrated twin; neither adopted nor dropped.

### A.4 The minimal model and its move into torchsky, 18 to 21 November

Thirteen finished fits were read for which learned terms the data kept. Kept: kernel per (instrument, filter) with a per-exposure code,
throughput per (instrument, filter), gain, affine, quadratic background, stripes, noise scale and floor. Pruned (learned scale near
$10^{-6}$): kernel and throughput across the detector and with time, distortion fields, a detector pattern. All evidence from 20-arcsecond
boxes. The pruned model was moved into `torchsky.map.exposure_fit` with bit-identical fitted states (66 of 66 tensors). Two seeds of the
minimal model on SMACS: headline 1.646 and 1.819 against 1.822 for the official pipeline (four-seed reference 1.68 ± 0.11).

### A.5 The curvature uncertainty, 18 to 22 November

- Known-truth problem: pulls of the fit-plus-one-step sky have rms 0.96 to 1.10; the optimiser's own sky is biased by about 1.5 standard
  deviations in empty regions and under-dispersed.
- Real SMACS half fits: the first solver stalled (a preconditioner probed in a chip gap; nearly collinear background terms in single
  precision). A second solver converged (relative residual $2.5\times10^{-3}$ and $1.1\times10^{-3}$).
- Half-difference of the two products on the brightest 10% of pixels: pull rms 3.1 to 6.3 where 1 is asked; flux scales differing by
  −1.4% to +3.1% and positions by up to 7 milliarcseconds between the two fits. With a calibration term from the source-to-source spread:
  0.67 to 0.87 at long wavelengths, 1.5 to 2.9 at short wavelengths. The curvature holds the instrument fixed; what two fits disagree on
  dominates on sources.
- 22 Nov: the converging solver, a balanced half split and the calibration term were moved into torchsky and reproduce the prototype
  bit for bit on the known-truth problem (23 iterations where the first solver needed 60; pulls unchanged at 0.98).

### A.6 Step 1, 22 November

Section 6. The operator gate passed. The library path then ran on real files for the first time (short runs: 123 exposures loaded in
112 s; baseline 2.2 s per step and 7.7 GB on the GPU; new renderer 4.3 s per step before a speed-up; 64% to 70% of the items are compact).
Launched 22 Nov, 18:12 UTC, on SMACS, 200 GPU-minutes each unless said, scored by protocol version 1:

| Run | What |
|---|---|
| `lib_base_s0`, `lib_base_s1` | the baseline through the library, two seeds |
| `lib_direct_s0`, `lib_direct_s1` | the new renderer, two seeds |
| `lib_direct_s0_400m` | the new renderer at 400 minutes (about the baseline's number of steps) |
| `lib_direct_floor02_s0` | the new renderer with the item floor halved to 0.008 arcsec |
| `lib_base_noF200W`, `lib_direct_noF200W` | no F200W exposure in training; F200W predicted (the held-out-filter test) |
| `ssf_11ep` | the Survey-Fusion comparator, 11 passes over the pixels as published (about 9,000 steps here, so its growth phase, which they stop at step 15,000, never ends) |
| `ssf_40k` | the same for 40,000 steps: its whole published schedule (growth to 15,000, position step decayed by 30,000) plus 10,000 steps |
| `ssf_40k_noF200W` | the same with F200W held out |

Short run of the comparator (24 exposures, 800 steps): the official JWST point-spread function is fitted by 40 signed Gaussians to a
relative error of 0.5% to 1.2% (their acceptance gate is 1.5%); about 1.1 s per step on a 10.75 GB GPU slice; components grew from 60,000
to 95,868 in three events.

**First results (22 Nov, 21:40 UTC): the library baseline, and a flaw in how it was being scored.** By the protocol's table the two
library fits score 1.97 and 2.16 in the headline, against 1.81 for the official pipeline and 1.65 and 1.82 for the prototype's two fits;
below signal-to-noise 50 the library equals the prototype to the third decimal, and the whole gap is above 200 (199 and 222 against 75
and 96). Cause, *measured*: the protocol's masks were built on an older calibration of the files. The files now flag more pixels
(saturated cores, jumps), torchsky's loader drops flagged pixels, the prototype kept them. So 0.33% of the headline pixels (5.2% of those
above 200) are scored without the library fit ever having seen them. On the pixels the loader kept, identical for every method:

| Method | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline (≥5) |
|---|---|---|---|---|---|---|---|
| Official pipeline | 1.193 | 1.092 | 1.106 | 1.235 | 6.27 | 58.6 | 1.640 |
| Prototype, seed 0 | 1.177 | 0.972 | 1.020 | 1.145 | 5.76 | 68.5 | 1.551 |
| Prototype, seed 1 | 1.181 | 0.976 | 1.022 | 1.139 | 6.44 | 71.9 | 1.607 |
| Library baseline (`lib_base_s0`) | 1.177 | 0.972 | 1.018 | 1.153 | 5.24 | 38.2 | 1.435 |

(No offset fitted; 1,428,568 headline pixels.) Consequences: every library run and the comparator, which reads the same loader, must be
compared on this common set; the protocol's table alone understates them. Whether the loader should keep saturated-flagged cores is a
separate decision, not taken.

**All seven 200-minute fits (22 Nov, 23:30 UTC), on the common pixels.** Tool: `score_common.py` (harness), which scores every method on
the protocol's pixels that the loader kept and that every listed method predicted, with a 68% interval from a bootstrap over the 12
dither groups and the paired difference from the official pipeline (negative = better than the pipeline).

| Method | Steps | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline (≥5) | Headline minus pipeline |
|---|---|---|---|---|---|---|---|---|---|
| Official pipeline | | 1.193 | 1.092 | 1.106 | 1.235 | 6.27 | 58.6 | 1.640 [1.51, 1.80] | |
| Prototype, seed 0 | | 1.177 | 0.972 | 1.020 | 1.145 | 5.76 | 68.5 | 1.551 [1.37, 1.71] | −0.090 [−0.27, +0.05] |
| Prototype, seed 1 | | 1.181 | 0.976 | 1.022 | 1.139 | 6.44 | 71.9 | 1.607 [1.49, 1.74] | −0.033 [−0.15, +0.06] |
| Library baseline, seed 0 | 3,557 | 1.177 | 0.972 | 1.018 | 1.153 | 5.24 | 38.2 | 1.435 [1.34, 1.53] | −0.205 [−0.33, −0.11] |
| Library baseline, seed 1 | 3,632 | 1.181 | 0.970 | 1.022 | 1.180 | 6.74 | 44.5 | 1.563 [1.46, 1.67] | −0.077 [−0.20, +0.02] |
| New renderer, seed 0 | 2,235 | 1.184 | 0.974 | 1.030 | 1.166 | 6.90 | 105.9 | 1.741 [1.45, 2.07] | +0.100 [−0.17, +0.38] |
| New renderer, seed 1 | 2,093 | 1.194 | 0.972 | 1.033 | 1.198 | 6.34 | 52.3 | 1.568 [1.47, 1.68] | −0.073 [−0.19, +0.03] |
| New renderer, item floor halved | 2,397 | 1.185 | 0.970 | 1.026 | 1.166 | 5.57 | 38.9 | 1.467 [1.37, 1.57] | −0.173 [−0.31, −0.06] |

Headline per filter, same pixels:

| Method | F090W | F150W | F200W | F277W | F356W | F444W |
|---|---|---|---|---|---|---|
| Official pipeline | 2.562 | 1.648 | 1.367 | 1.499 | 1.572 | 1.921 |
| Prototype, seeds 0 / 1 | 1.440 / 1.827 | 2.041 / 1.705 | 1.540 / 1.552 | 1.251 / 1.292 | 1.181 / 1.252 | 1.315 / 2.216 |
| Library baseline, seeds 0 / 1 | 1.494 / 1.704 | 1.633 / 1.660 | 1.426 / 1.606 | 1.279 / 1.305 | 1.188 / 1.298 | 1.427 / 1.724 |
| New renderer, seeds 0 / 1 | 1.353 / 1.614 | 1.527 / 1.513 | 1.517 / 1.552 | 1.402 / 1.428 | 1.331 / 1.332 | 4.424 / 2.215 |
| New renderer, item floor halved | 1.529 | 1.334 | 1.504 | 1.359 | 1.271 | 2.026 |

Reading, all *measured*:

1. *Below signal-to-noise 50 every learned fit agrees with every other and beats the pipeline*, and the intervals exclude zero:
   −0.120 [−0.13, −0.11] at 1 to 5, −0.087 [−0.10, −0.07] at 5 to 20, −0.04 to −0.09 at 20 to 50.
2. *Above 50 the methods are not separated.* Two seeds of one method differ by 0.13 in the headline, as much as any two methods, and the
   paired intervals at 50 to 200 all contain zero. One exception: above 200 the library baseline is better than the pipeline in both seeds
   (−20 [−28, −11] and −14 [−21, −5]). Twelve dither groups and two seeds are too few to rank the learned fits on bright pixels.
3. *The library equals the prototype* (it is the same model): 1.44 and 1.56 against 1.55 and 1.61. The move into torchsky lost nothing.
4. *The new renderer does not beat the baseline at equal time.* It makes 60% of the baseline's steps in 200 minutes (5.0 to 5.7 s per
   step against 3.3). It is better where the pixels undersample the instrument (F090W 1.35 and 1.61 against 1.49 and 1.70; F150W 1.51 to
   1.53 against 1.63 to 1.66; 1.33 with the item floor halved), worse from F277W to F444W (1.33 to 1.43 against 1.19 to 1.31), and F444W
   is unstable from seed to seed in every method (1.3 to 4.4). Whether the long-wavelength loss is unfinished convergence is what the
   400-minute run answers; it is not yet known.
5. *F444W needs a look of its own*: the prototype (2.2), the baseline (1.7) and the new renderer (4.4, 2.2) each have a seed that fails
   there. Not examined.

**The new renderer at 400 minutes (23 Nov, 01:09 UTC; 4,249 steps).** On the common pixels: headline 1.325 [1.27, 1.38], against the
baseline's 1.435 and 1.563 at 200 minutes; paired difference from baseline seed 0: −0.110 [−0.16, −0.06]. By class: 5 to 20 1.017, 20 to
50 1.140, 50 to 200 4.04 (baseline 5.24; difference −1.2 [−1.9, −0.6]), above 200 29.4 (38.2). Per filter: 1.339, 1.355, 1.343, 1.280,
1.215, 1.381 from F090W to F444W: the best or equal best in every filter, and F444W no longer fails. So the long-wavelength loss at 200
minutes was unfinished convergence (same seed: 1.741 at 200 minutes, 1.325 at 400). *Not yet a fair win*: it had twice the baseline's
time. The baseline at 400 minutes (`lib_base_s0_400m`) was launched 05:10 UTC to settle it.

**F200W held out of training** (32 exposures; the protocol's table, which includes the pixels the loader masked; no common-pixel score yet
because these runs wrote no side files):

| Method | 1–5 | 5–20 | 20–50 | 50–200 | Headline (≥5) |
|---|---|---|---|---|---|
| Library baseline | 1.014 | 1.247 | 3.82 | 29.3 | 3.86 [3.60, 4.13] |
| New renderer | 1.006 | 1.150 | 2.88 | 21.6 | 3.51 [3.24, 3.80] |

Here the new renderer is ahead in every class from 5 to 200 and the intervals of the two do not overlap from 5 to 50. For scale: with
F200W in training its headline is 1.4 to 1.6, so predicting a filter never seen costs a factor of about 2.4; the competing paper reports
28 to 603 on source pixels for its own held-out band. Above 200 both are above 1,200, which mixes the masked cores with a real failure
on the brightest pixels; not separated yet. Not examined: which kernel and flux factor the library applies to a filter it never fitted.

**The comparator: three failures, one cause, fixed.** `ssf_11ep`, `ssf_40k` and `ssf_40k_noF200W` all stopped between steps 1,400 and
1,500 with the GPU slice (10.75 GB) full, at 112,000 to 119,000 components and 2.7 to 2.8 s per step (1.1 at the start). Cause,
*inferred, not measured*: its clones accumulate on bright cores and its pixel sampling favours bright pixels, so a piece of 1,000 sampled
pixels holds far more (pixel, component) pairs than the average. Fix in the comparator script (`--max-pairs`, 1.5 million): a piece with
more pairs is halved until it fits. The loss is a sum over pixels, so nothing else changes; on a small case the fitted parameters agree
to $5\times10^{-7}$ and the predictions to $2\times10^{-5}$ on a scale of 80 (*measured*). Relaunched 23:32 UTC:

| Run | What |
|---|---|
| `ssf3_11ep` | 11 passes, as published (about 9,000 steps; at 2.7 s per step, about 7 hours) |
| `ssf3_200m` | stopped at 200 minutes: the same time as our fits |
| `ssf3_11ep_noF200W` | 11 passes with F200W held out |

The 40,000-step runs are dropped: at the measured step time they would take 30 hours each on this GPU slice. That cost is itself a
result for the scalability axis of section 10, to be reported with the scores.

**First comparator result: equal time (`ssf3_200m`, 23 Nov, 03:36 UTC).** In 200 minutes it made 2,800 steps (3.4 of its 11 passes; 4.3 s
per step and rising; 120,000 components, its cap; 6.3 GB). On the common pixels, no offset fitted:

| Method | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline |
|---|---|---|---|---|---|---|---|
| Survey Fusion, 200 min | 3.46 | 2.84 | 3.09 | 1.55 | 2.17 [1.95, 2.44] | 5.9 [5.2, 7.0] | 2.73 [2.35, 3.13] |
| Library baseline, 200 min, seeds 0 / 1 | 1.18 / 1.18 | 0.97 / 0.97 | 1.02 / 1.02 | 1.15 / 1.18 | 5.24 / 6.74 | 38 / 44 | 1.435 / 1.563 |
| New renderer, 400 min | 1.19 | 0.98 | 1.02 | 1.14 | 4.04 | 29 | 1.325 |
| Official pipeline | 1.19 | 1.09 | 1.11 | 1.24 | 6.27 | 59 | 1.640 |

Per filter (headline): Survey Fusion 1.33, 1.71, 2.70, 6.33, 3.30, 1.27 from F090W to F444W.

Two things, both *measured*:

1. **On bright pixels it is far better than we are**: 2.2 against 4.0 to 6.7 at 50 to 200, and 5.9 against 29 to 59 above 200, with
   intervals nowhere near overlapping. It is given the official point-spread function (as 40 Gaussians) and it piles components on bright
   cores; we learn a kernel and keep a fixed population. This is the largest gap on the board and it is against us. What to take from it,
   in order of how cheaply each can be tested: the official point-spread function as the *start* of our kernel (allowed by the rules: a
   warm start, not a constraint); the adaptive population of section 7.4; a kernel with more freedom in the core.
2. **On faint pixels it is far worse, and that is our adaptation, not their method.** The scorer's offset brings its faintest classes back
   (F277W at 1 to 5: 40.7 without the offset, 1.38 with it). It was given "the median of the exposure's cut" as background; cuts of one box
   cover different parts of a cluster, so their medians are not one level, and the training exposures contradict each other at the faint
   end. Fixed in the comparator (`--fit-background 1`: one constant per exposure fitted with the field; a held-out exposure gets the
   median of its residual), stated as an addition in their favour. Relaunched 05:16 UTC at equal time: `ssf4_200m`,
   `ssf4_200m_noF200W`. The two 11-pass runs already going (`ssf3_11ep*`, at step 3,500 of 9,000, about ten more hours) keep the old
   background: their bright classes will be usable, their faint classes not.

**The comparator with a fitted background, equal time (`ssf4_200m`, 23 Nov, 09:22 UTC; 3,030 steps = 3.7 passes; 120,000 components).**
Fitted constants of the training exposures, in units of the band's median error: −4.3, −1.3, −0.1 at the 5th, 50th and 95th percentile,
so the median of a cut overestimates its background by up to four sigma, as suspected. On the common pixels:

| Method | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline |
|---|---|---|---|---|---|---|---|
| Survey Fusion, 200 min, fitted background | 1.39 | 1.014 | 1.135 | 1.361 | 2.04 [1.87, 2.25] | 6.9 [6.0, 8.2] | 1.258 [1.23, 1.29] |
| Library baseline, 200 min, seeds 0 / 1 | 1.18 / 1.18 | 0.972 / 0.970 | 1.018 / 1.022 | 1.153 / 1.180 | 5.24 / 6.74 | 38 / 44 | 1.435 / 1.563 |
| New renderer, 400 min | 1.19 | 0.976 | 1.017 | 1.140 | 4.04 | 29 | 1.325 [1.27, 1.38] |
| Official pipeline | 1.19 | 1.092 | 1.106 | 1.235 | 6.27 | 59 | 1.640 |

Per filter (headline), Survey Fusion / our best fit: F090W 1.24 / 1.34; F150W 1.18 / 1.36; F200W 1.22 / 1.34; F277W 1.54 / 1.28;
F356W 1.32 / 1.19; F444W 1.15 / 1.38.

Reading, *measured*: (i) **in the headline the comparator is ahead of every fit of ours**, at equal time and at 3.7 of its 11 passes
(1.258 against 1.325 at best). (ii) The lead comes from the bright classes only: we are ahead at 1 to 5 (0.97 against 1.01), at 5 to 20
(1.02 against 1.14) and at 20 to 50 (1.14 to 1.18 against 1.36); it is ahead by 2 to 3 at 50 to 200 and by 4 to 6 above 200. (iii) By
filter it leads at F090W, F150W, F200W and F444W, and we lead at F277W and F356W; why the split falls there is not examined. (iv) Against the pipeline it is worse at 5 to 50 (+0.03, +0.13) where we are better (−0.09, −0.08).

**A filter never seen in training (`ssf4_200m_noF200W`, protocol table).** Headline on the 32 F200W exposures: Survey Fusion 42.7
[38.8, 46.1]; library baseline 3.86; new renderer 3.51. By class, Survey Fusion / new renderer: 5 to 20: 3.28 / 1.15; 20 to 50: 72 /
2.9; 50 to 200: 627 / 21.6. Its paper reports 28 to 603 for the same test on its own data, so the re-implementation behaves as the
original does. Here we are better by a factor of eleven: its 32 free templates on 96 knots are not constrained between the filters it
saw, our 12 smooth bumps are. The two results together say what each representation is: theirs fits what it has seen more closely
(given point-spread function, components added where the residual is), ours carries more across wavelength.

**The comparator's full published schedule (`ssf3_11ep`, 23 Nov, 16:20 UTC; 9,031 steps = 11 passes in 963 minutes; median background,
so only the bright classes are usable).** Metric: reduced chi-square χ²/N, common pixels. 50 to 200: 1.83 [1.65, 2.06] (2.17 at 200
minutes); above 200: 6.4 [5.5, 7.8] (5.9); 20 to 50: 1.42. Our official-start fit: 1.95 and 14.5 in 200 minutes, 1.81 and 10.6 in 400.
With F200W left out (`ssf3_11ep_noF200W`, 1,019 minutes, protocol table): headline 33.0 on F200W (42.7 at equal time; ours 3.2 to 3.9).
Cost: 16 to 17 hours against 3.5 to 7 for ours, on the same GPU slice; its step time ends above 7 s.

---

### A.7 Cross-instrument test and latent compression, 22 November (evening)

**Built in torchsky** (private; public names unchanged): a response-only fit, `_skyfit._fit_response_to_sky`. The sky of an earlier fit is
copied and held fixed; the kernel and throughput of every (instrument, filter) of the new exposures, their noise terms and their
per-exposure terms are fitted. A given sky fixes what a joint fit fixes by convention, so four conventions are off there: the throughput
keeps its mean (the learned mean log-throughput of a filter is then the flux offset between the sky and that filter's data, which is a
result); translations are not re-centred; background constants are free; the common-blur rule is off. New exposures are first registered
against the given sky by cross-correlation. Six tests (`tests/test_exposure_fit_response_only.py`); the baseline's reference step is
unchanged bit for bit.

Also built: a coarse registration whose reference is one visit, for an instrument fitted alone whose visits start several pixels apart.
*Measured* on the 59 HST training exposures: eleven visits found at 0.02 to 0.65 arcsec from the reference visit, with a scatter of 1 to
9 milliarcseconds inside each visit, and the offsets between visits agree with those found against JWST to about 15 milliarcseconds.

**Data.** The joint list of 18 Nov (135 NIRCam and 74 WFC3/IR exposures of the same box; F105W, F125W, F140W, F160W; epochs 2017, 2022
and September 2026), with 15 HST exposures now held out (one in four of each visit-and-filter group of three or more; `make_cross_splits.py`).
JWST held-out exposures are the protocol's. HST held-out exposures have no protocol mask; they are scored on identical pixels by
`score_cross.py`, in classes defined by HST's own fit, with one noise factor per exposure from blank sky.

**Runs** (launched 20:34 UTC; baseline renderer and new renderer for each):

| Run | Sky from | Fitted | Predicts |
|---|---|---|---|
| `x_hst_base`, `x_hst_direct` (100 min) | HST alone | sky and HST | held-out HST |
| `x_joint_base`, `x_joint_direct` (200 min) | JWST and HST | sky and both | held-out JWST and HST |
| `x_h2j_base`, `x_h2j_direct` (100 min, chained) | the HST fit, fixed | JWST's response only | held-out JWST. F150W lies inside HST's wavelengths and F090W half inside (it starts at 0.80 µm, HST's bluest filter here at 0.90); F200W and redder read coefficients that no HST datum constrained and are reported as extrapolation |
| `x_j2h_base`, `x_j2h_direct` (100 min, chained) | the JWST fit (`lib_base_s0`, `lib_direct_s0`), fixed | HST's response only | held-out HST |
| `lat_base_s0`, `lat_direct_s0` (chained) | the JWST fits | nothing | held-out JWST again with every item rebuilt from $d$ latents: principal directions $d$ = 1, 2, 3, 4, 6; learned bottleneck $d$ = 1 to 4; bottleneck over spectrum and widths $d$ = 2, 3, 4 (level Z0 of appendix E.8) |

**What to read from them.** (i) HST → JWST is the resolution test of section 5: a sky made from 0.13-arcsecond pixels, checked by an
instrument three to four times sharper that it never saw. The learned JWST kernel is free, so it is reported beside the kernel of the
JWST-only fit: a kernel that came out narrower than JWST's own would mean the HST sky is too smooth and the kernel is compensating.
(ii) The learned mean log-throughput per JWST filter is the flux scale between the two observatories as the sky model carries it; the
competing paper's held-out band has flux ratios of 0.45 to 1.16. (iii) JWST → HST against HST's own fit says what HST adds once JWST is
known. (iv) The joint runs re-measure the loss on bright JWST pixels with the library.

**Shortcuts in force.** One 20-arcsecond box. The throughput of the new instrument is free per filter, so absolute flux is not tested,
only reported. A static sky across nine years of HST epochs. The held-out terms of the latent variants are those fitted with the
uncompressed sky.

**Results so far (22 Nov, 22:25 UTC).**

*HST alone* (100 minutes, 59 exposures): both fits finished. Learned flux factors against the published curves: 0.996 to 1.016 over the
four filters. Learned kernel, radius holding half the light inside 0.5 arcsec: 79 to 90 milliarcseconds from F105W to F160W (81 to 93
with the new renderer). Held-out HST scores wait for the other two arms.

*Latent compression after the fit* (level Z0, JWST baseline fit, nothing refitted; protocol table, which includes the pixels the loader
masked, so read differences, not levels):

| Variant | Numbers per item | Headline | 5–20 | 20–50 | 50–200 |
|---|---|---|---|---|---|
| Uncompressed (re-predicted from the saved fit: identical to the original) | 17 | 1.972 | 1.087 | 1.155 | 5.70 |
| Principal directions, $d$ = 1 / 2 / 3 / 4 / 6 | 7 to 12 | 7.81 / 3.71 / 3.03 / 3.00 / 2.43 | 1.353 / 1.213 / 1.174 / 1.167 / 1.110 | 3.54 / 2.33 / 1.96 / 1.86 / 1.32 | 42.2 / 15.6 / 12.5 / 11.4 / 7.49 |
| Learned bottleneck, $d$ = 1 / 2 / 3 / 4 | 7 to 10 | 2.70 / 2.40 / 2.26 / 2.11 | 1.153 / 1.134 / 1.134 / 1.120 | 1.78 / 1.57 / 1.43 / 1.32 | 10.2 / 8.74 / 7.29 / 6.44 |
| Bottleneck over spectrum and widths, $d$ = 2 / 3 / 4 | 6 to 8 | 3.16 / 2.79 / 2.52 | 1.339 / 1.265 / 1.204 | 2.30 / 1.94 / 1.66 | 13.8 / 11.1 / 9.50 |

Reading: (i) a non-linear bottleneck is far ahead of a linear one: one learned latent does better than four principal directions.
(ii) Below signal-to-noise 20 the sky barely notices: four latents cost 0.03. (iii) Bright pixels pay: at 20 to 50, four latents cost
0.17. (iv) Putting the widths in the same latents costs more than the spectrum alone, so shape and spectrum are less tied than the
colours are among themselves. (v) None of this is the answer to "how few": the compression was trained on coefficients, not on what the
data see, and nothing was refitted. Level Z1 (the bottleneck inside the fit) is the test.

*The same compression on the new renderer's fit* (`lat_direct_s0`, 23:00 UTC), same table and caveats; its headline is dominated by the
masked cores, so the classes are the useful columns:

| Variant | 5–20 | 20–50 |
|---|---|---|
| Uncompressed | 1.099 | 1.168 |
| Principal directions, $d$ = 1 / 2 / 3 / 4 / 6 | 1.333 / 1.243 / 1.189 / 1.166 / 1.125 | 3.23 / 2.35 / 1.87 / 1.70 / 1.36 |
| Learned bottleneck, $d$ = 1 / 2 / 3 / 4 | 1.169 / 1.157 / 1.139 / 1.127 | 1.84 / 1.54 / 1.45 / 1.31 |
| Bottleneck over spectrum and widths, $d$ = 2 / 3 / 4 | 1.281 / 1.227 / 1.171 | 2.12 / 1.90 / 1.56 |

The pattern repeats on an independent fit: four learned latents cost 0.03 at 5 to 20 and 0.14 at 20 to 50; one learned latent equals
three principal directions; widths in the same latents cost more.

**Cross-instrument results (23 Nov, 00:35 UTC).** All eight runs finished.

*Held-out HST* (15 exposures in 13 groups; classes from HST's own fit, which favours it slightly; one noise factor per exposure, 0.75 to
0.91; identical pixels; 68% intervals over groups). Baseline renderer:

| Class | pixels | HST alone | JWST sky, HST response fitted | Joint |
|---|---|---|---|---|
| <1 | 344,217 | 1.058 | 1.128 | 1.069 |
| 1–5 | 75,703 | 1.146 | 1.274 | 1.169 |
| 5–20 | 30,801 | 1.464 | 3.10 | 1.89 |
| 20–50 | 5,221 | 5.23 | 41.8 | 9.42 |
| 50–200 | 1,005 | 88.4 | 958 | 178 |
| Headline (≥5) | 37,039 | 4.46 [3.73, 5.21] | 44.8 [39.7, 50.2] | 7.97 [7.60, 8.35] |
| Headline, new renderer | | 4.55 [3.84, 5.29] | 38.3 [33.5, 43.5] | 7.42 [7.22, 7.61] |

Headline per filter (baseline renderer), with the learned flux factor against the published curve in brackets:

| Filter | HST alone | JWST sky | Joint |
|---|---|---|---|
| F105W | 2.81 (0.998) | 75.7 (0.843) | 7.71 (0.951) |
| F125W | 3.15 (1.014) | 55.3 (0.828) | 8.17 (0.928) |
| F140W | 2.53 (0.997) | 45.8 (0.891) | 6.88 (0.940) |
| F160W | 7.27 (1.000) | 24.8 (0.951) | 8.92 (0.964) |

(Flux factors: "HST alone" is 1 on average by convention; in the joint fit NIRCam is 1 by convention, so 0.93 to 0.96 is HST's flux scale
against JWST's as the sky model carries it; the new renderer gives 0.965 to 0.980.) Learned HST kernel, radius of half the light: 79 to 90
mas alone, 77 to 99 joint, 94 to 103 on the JWST sky.

*Held-out JWST*, on the common pixels of A.6 (headline; difference from the JWST-only baseline, seed 0):

| Method | 5–20 | 20–50 | 50–200 | Headline | Minus JWST-only |
|---|---|---|---|---|---|
| JWST only, baseline, seeds 0 / 1 | 1.018 / 1.022 | 1.153 / 1.180 | 5.24 / 6.74 | 1.435 / 1.563 | 0 / +0.13 |
| Joint with HST, baseline | 1.047 | 1.313 | 9.79 | 1.944 [1.76, 2.12] | +0.51 [+0.42, +0.61] |
| Joint with HST, new renderer | 1.063 | 1.332 | 7.42 | 1.748 [1.63, 1.88] | +0.31 [+0.23, +0.41] |
| HST sky, JWST response fitted | 22 to 44 | 320 to 760 | 1,700 to 2,700 | 213 and 388 | invalid, see below |

Reading, *measured* unless said:

1. **JWST sky → HST registers well and still predicts badly.** Its translations agree with the joint fit's to 6.7 mas in the median (17
   at worst; an HST pixel is 130). The loss is ten times the HST-only score on bright pixels, worst at F105W and F125W, which lie between
   JWST's F090W and F150W, and least at F160W, which overlaps F150W; the flux factors follow the same order (0.83 to 0.95). *Inferred, not
   isolated by a test*: twelve spectral bumps fitted to six filters do not fix the flux at wavelengths between them, item by item, and one
   factor per filter cannot repair a per-item colour error. This is the case for the learned dictionary of step 3.
2. **The joint fit is worse on both instruments than each fitted alone**: +3.5 [+2.95, +4.05] on HST, +0.3 to +0.5 on JWST, from
   signal-to-noise 20 upward. The prototype had shown this on JWST; the library reproduces it. Not separated: fewer steps per exposure
   (170 exposures in 200 minutes against 111 in 200 and 59 in 100), the same spectral stiffness as in point 1, or the static sky across
   nine years of HST epochs.
3. **HST alone fits its own bright pixels poorly** (88 at 50 to 200, where JWST alone has 5 to 7). Not examined; HST's pixels undersample
   its kernel by more than JWST's do.
4. **HST sky → JWST: the registration failed, but that was not the main cause** (corrected 23 Nov, 05:00 UTC, by the control below; the
   first version of this point blamed registration alone). Against the joint fit, the JWST exposures ended a median 59 mas (two
   short-wavelength pixels) from where they belong, 46 of 123 beyond 100 mas; 14 were refused by the cross-correlation and left where the
   header put them; the long-wavelength detector is displaced as a block by 150 to 160 mas. Why this direction and not the other: the
   starting cross-correlation compares the exposure with the given sky *unblurred*; a sky made from HST alone has no reliable structure
   below HST's resolution (start error 74 mas in the median, against 13 mas for HST on the JWST sky); the fit then moved exposures by 24
   mas in the median, not enough.

**Control launched (00:34 UTC): `x_h2jk_base`, `x_h2jk_direct`.** The same HST sky and the same response-only fit, but every JWST exposure
starts at the translation the joint fit found for it, carried into the HST sky's frame (frame offset (+76, −175) mas from the 74 HST
exposures present in both fits, which agree to 6 to 7 mas); no search. This separates the question of section 5 (what a sky made from HST
holds at JWST's resolution) from the search for the registration. Built for it: an optional known-shift pair of header cards
(`TSSHIFTX`, `TSSHIFTY`, with two tests) and the runner's `--shifts-from`. Stated: the held-out exposures' starting translations also come
from the joint fit, which fitted them on those exposures' own pixels, as every held-out nuisance fit does.

**To build, found here:** registering a *sharper* instrument on a given sky needs the comparison made against the model's own prediction
(the sky through the kernel as learned so far), alternated with the kernel, and a refused exposure should fall back on its visit, not on
the header. The blurrier-on-sharper case (HST on a JWST sky; SPHEREx on any of them) works as is.

**Control result (23 Nov, 02:31 UTC): with the registration given, the HST sky still does not predict JWST.** The JWST exposures now end
12 to 14 mas (median) from the joint fit's positions, none beyond 60. Scores and kernels barely move:

| | First run | Control, baseline renderer | Control, new renderer | JWST alone | Official pipeline |
|---|---|---|---|---|---|
| F150W headline | 5.28 | 4.94 | 4.71 | 1.36 to 1.66 | 1.65 |
| F090W headline (half extrapolation) | 6.77 | 5.31 | 6.48 | 1.34 to 1.70 | 2.56 |
| Learned JWST kernel, half-light radius, F150W / F090W | 82 / 99 mas | 81 / 100 | 81 / 99 | 25 to 36 (joint fit) | |
| Learned flux factor, F150W | 0.945 | 0.946 | 0.952 | 1 (convention) | |

F150W by class, the one JWST filter wholly inside HST's wavelengths (control, baseline renderer / JWST alone / pipeline):
1 to 5: 1.050 / 0.978 / 1.082; 5 to 20: 1.19 / 1.02 / 1.11; 20 to 50: 4.15 / 1.34 / 1.50; 50 to 200: 69 / 11.7 / 10.9.

Reading. *Measured*: on faint pixels the HST sky predicts a JWST exposure slightly better than the official JWST mosaic does (1.05 against
1.08) and worse than JWST's own fit; from signal-to-noise 20 upward it fails by a factor of three and more; and the kernel the JWST data
choose on that sky has the width of HST's own kernel (81 to 100 mas against 79 to 90), three times wider than JWST's. The gate of step 2
(no worse than the official mosaic at 0.9 and 1.5 micrometres) fails. *Inferred, not isolated*: the wide kernel is the data's way of
discarding the fine structure of the HST-only sky, which means that structure, below HST's resolution, is not information: the fit puts
compact items (floor 16 mas) wherever the HST data allow, and JWST shows they are not where the light is. It is not an over-sharpened sky
traded against HST's kernel, since HST's kernel is the same in the joint fit (77 to 99 mas), where JWST fixes the sky's sharpness. So on
this field and with this model, a sky fitted from HST alone holds nothing usable beyond HST's own resolution: the answer to section 5
for one instrument alone is no. The claim that remains open is the weaker and more useful one: what many dithered exposures of one
instrument recover *up to* its optical limit, which needs a test where the truth is known at that scale (HST against JWST degraded to
HST's limit, or half of the JWST dithers against the other half).

Also to check: this result uses a sky that was fitted for 100 minutes with nothing discouraging structure the data do not support. The
uncertainty of section 8, or a penalty on unsupported sharpness, should make the HST-only sky *say* that it does not know; today it does
not.

Other results: to be added here.

---

### A.8 The kernel started from the official point-spread function, 23 November

Why: the comparator, which is *given* the official point-spread function, is two to five times better than us above signal-to-noise 50
(A.6). So the official function is tested as the *start* of our kernel. A start is allowed by the rules (physics as input
or warm start, never as a constraint): nothing holds the kernel there afterwards and every convention on it is unchanged.

**Built in torchsky** (private; public names unchanged; the baseline's reference step is unchanged bit for bit):
`_fit._start_target`, a `starts=` argument of `warm_kernel`, and `_skyfit._fit_sky_with_kernel_start`. The kernel field is fitted, before
the main fit, to the log of a given image of a point source per filter instead of the generic round profile. The image is read as its
point reflection (the kernel weights the sky at offset $+v$, and light from there lands at $-v$). Beyond the stamp (2 arcsec here) the
generic profile continues, joined in level. A stamp that matches no filter, or is not a positive square image, is refused. Four tests
(`tests/test_exposure_fit_kernel_start.py`).

Approximations, stated: one stamp per filter, the mean over the six wavelength nodes and over the detectors of the official model (STPSF
2.3.0, date of the observation, pixel response included, four times oversampled); detectors differ by 1.5% in pixel scale and their
stamps are averaged in pixel units. WFC3/IR is not started this way yet.

*Measured* before the runs: the kernel learned by the joint fit correlates only weakly with the official image in its azimuthal structure
between 0.08 and 0.55 arcsec (0.10 to 0.26 over the six filters, radial profile removed), in the best of the eight orientations; the four
orientations that exchange the detector axes are excluded (negative). So the learned kernel has not found the diffraction pattern, which
fits the size of the gap on bright pixels.

**Runs** (launched 05:55 UTC, JWST only, protocol split; 4,000 warm-start steps instead of 400):

| Run | Compare with |
|---|---|
| `ks_base_s0`, `ks_base_s1` (baseline renderer, 200 min) | `lib_base_s0`, `lib_base_s1` |
| `ks_direct_s0` (new renderer, 200 min) | `lib_direct_s0` |
| `ks_direct_s0_400m` (new renderer, 400 min) | `lib_direct_s0_400m` |

What decides: the classes above signal-to-noise 50 on the common pixels, paired, and whether the learned kernel stays near the official
one or leaves it.

*Measured* at the start of the four runs (06:03 UTC): the kernel field takes the official stamps in 4,000 steps (about 190 s on the GPU)
to a mean squared error of 0.012 to 0.028 in log density inside the stamp, that is 11% to 17% rms in density, over the six filters.

**Results of the three 200-minute fits (23 Nov, 09:33 UTC), common pixels.**

| Fit | Start | 5–20 | 20–50 | 50–200 | >200 | Headline |
|---|---|---|---|---|---|---|
| New renderer, seed 0 | generic | 1.030 | 1.166 | 6.90 | 106 | 1.741 [1.45, 2.07] |
| New renderer, seed 0 | **official** | 1.024 | 1.094 | 1.95 [1.70, 2.29] | 14.5 [11.7, 18.6] | **1.138 [1.12, 1.16]** |
| Baseline, seed 1 | generic | 1.022 | 1.180 | 6.74 | 44 | 1.563 |
| Baseline, seed 1 | official | 1.015 | 1.107 | 3.74 | 29 | 1.297 [1.21, 1.37] |
| Baseline, seed 0 | generic | 1.018 | 1.153 | 5.24 | 38 | 1.435 |
| Baseline, seed 0 | official | 1.015 | 1.136 | 6.70 | 63 | 1.595 [1.42, 1.76] |
| New renderer, 400 min (previous best) | generic | 1.017 | 1.140 | 4.04 | 29 | 1.325 |
| Survey Fusion, 200 min, fitted background | given, fixed | 1.135 | 1.361 | 2.04 | 6.9 | 1.258 [1.23, 1.29] |

Per filter (headline), new renderer with the official start / Survey Fusion: F090W 1.20 / 1.24; F150W 1.16 / 1.18; F200W 1.11 / 1.22;
F277W 1.22 / 1.54; F356W 1.12 / 1.32; F444W 1.05 / 1.15.

Did the kernel stay near the official one? Correlation of the learned mean kernel with the official image in azimuthal structure
(0.08 to 0.55 arcsec, radial mean removed), and rms difference in log density inside 0.3 arcsec, F090W to F444W:

| Fit | Correlation | rms log difference in the core |
|---|---|---|
| Joint fit, generic start | 0.04, 0.11, 0.26, 0.16, 0.12, 0.10 | 0.5 to 0.95 |
| New renderer, 400 min, generic start | −0.16, 0.19, 0.47, 0.44, 0.43, 0.29 | 0.8 to 1.4 |
| New renderer, official start | 0.61, 0.76, 0.84, 0.92, 0.94, 0.91 | 0.25 to 0.54 |
| Baseline seed 1, official start | 0.41, 0.69, 0.76, 0.91, 0.92, 0.89 | 0.36 to 1.2 |
| Baseline seed 0, official start (the one that got worse) | 0.25, 0.34, 0.39, 0.19, 0.03, 0.00 | 1.05 to 1.3 |

Reading, *measured* unless said:

1. **With the new renderer the official start is the largest single gain so far**: 1.741 to 1.138 for the same seed and time, bright
   classes divided by 3.5 (50 to 200) and by 7 (above 200), faint classes unchanged. It is the best fit on the board, ahead of the
   competing method in the headline (intervals [1.12, 1.16] and [1.23, 1.29]) and in every filter, level with it at 50 to 200, and still
   behind above 200 (14.5 against 6.9). **One seed**: two more and a 400-minute run are fitting.
2. **The kernel moved but did not leave.** It ends 25% to 54% rms from the official image in the core and keeps its diffraction pattern.
   Left to itself, with the generic start, the kernel never finds that pattern in 400 minutes.
3. **With the baseline renderer the gain is not reliable**: one seed gains (1.563 to 1.297), the other loses (1.435 to 1.595), and the
   one that loses is the one whose kernel left the official shape. In that fit the common-blur rule dilated the kernel by up to 2.34
   (1.00 in the seed that gained). *Inferred from this one case*: the rule, which the new renderer does not have, pushes a sharp kernel
   away from where it started.
4. The rule "physics as a start, never as a constraint" holds: nothing was held fixed, and the fit chose to stay near.

Launched 12:10 UTC: `ks_direct_s1`, `ks_direct_s2` (two more seeds), `ks_direct_noF200W` (F200W left out of training; its kernel then
comes from the start alone), `x_joint_direct_ks` (the joint fit with HST, new renderer, official start for NIRCam only).

**The same at 400 minutes (`ks_direct_s0_400m`, 12:54 UTC; 4,206 steps).** Headline 1.102 [1.09, 1.12]; 5 to 20: 1.012; 20 to 50: 1.059;
50 to 200: 1.81 [1.58, 2.14]; above 200: 10.6 [8.6, 13.7]; per filter 1.18, 1.12, 1.09, 1.11, 1.09, 1.03 from F090W to F444W. It confirms
the 200-minute fit (same seed) and gains a little more: against the generic start at 400 minutes, 1.325 to 1.102.

**Three seeds (15:50 UTC).** Headline of the new renderer with the official start, 200 minutes: 1.138, 1.178, 1.193 (seeds 0, 1, 2;
intervals about ±0.02 each), against 1.741 and 1.568 with the generic start and 1.258 for Survey Fusion. At 50 to 200: 1.95, 2.44, 2.42
(Survey Fusion 2.04); above 200: 14.5, 15.6, 19.3 (6.9). Per filter the three seeds are within 0.06 of each other. The result is firm:
ahead of the competing method in the headline in every seed, level or slightly behind at 50 to 200, behind above 200.

**F200W left out of training, with the official start (`ks_direct_noF200W`).** Headline on F200W 3.21 [2.96, 3.46], against 3.51 with
the generic start; by class 1.18, 2.72, 22.5 at 5–20, 20–50, 50–200 (generic: 1.15, 2.88, 21.6). The kernel of the unseen filter comes
from the start alone here, and it changes little: what limits a filter never seen is the spectrum, not the kernel.

**The joint fit with HST, official start for NIRCam only (`x_joint_direct_ks`).** No gain: held-out JWST 1.753 (1.748 without the
start), held-out HST 10.8 [9.7, 11.9] (7.42 without; HST alone 4.55). Per JWST filter, joint with start / JWST alone with start: F090W
1.32 / 1.20; F150W 1.97 / 1.16; F200W 1.91 / 1.11; F277W 1.85 / 1.22; F356W 1.49 / 1.12; F444W 1.30 / 1.05. The filters that suffer
most are those HST overlaps (F150W, F200W next to F140W and F160W). *Inferred*: HST's kernel, still started from the generic profile and
never having found its own structure, forces errors into the shared sky at those wavelengths. Test launched 15:59 UTC: `x_hst_direct_ks`
(HST alone) and `x_joint_direct_ks2` (joint), with WFC3/IR's kernel started from Anderson's published point-source images (mean over
nine positions, central 4 pixels each side, floored: beyond that radius a quarter of the published values are negative noise).

**HST's kernel started from its published images (19:38 UTC).** The kernel field takes Anderson's WFC3/IR images to a mean squared error
of 0.001 in log density. Metric: reduced chi-square χ²/N, headline; held-out HST from `score_cross.py` (classes from HST's own fit),
held-out JWST on the common pixels.

| Fit (new renderer unless said) | Held-out HST | HST, 50–200 | Held-out JWST | JWST, 50–200 |
|---|---|---|---|---|
| HST alone, generic start | 4.55 [3.84, 5.29] | 91 | | |
| HST alone, published start | 4.79 [3.88, 5.73] | 102 | | |
| JWST alone, official start | | | 1.138 | 1.95 |
| Joint, generic starts | 7.42 | 145 | 1.748 | 7.42 |
| Joint, official start for NIRCam only | 10.8 | 283 | 1.753 | 7.30 |
| Joint, published starts for both | 8.49 [7.89, 9.06] | 190 | 1.578 [1.48, 1.67] | 5.81 |
| Joint, baseline renderer, 200 / 400 min | 7.97 / 7.51 | 178 / 178 | 1.944 / 1.685 | 9.79 / 7.38 |

Reading: (i) the published start does nothing for HST alone (+0.25 [−0.2, +0.7]): HST's bright pixels are badly fitted whatever the
start, about 45 times worse than JWST's at the same class. (ii) In the joint fit, starting both kernels recovers part of the loss on
JWST (1.75 to 1.58) and doubling the time recovers part (1.94 to 1.69); neither brings the joint fit near the single-instrument fits.
(iii) So the joint loss is now attributed, *by elimination and not by a direct test*, to HST's own misfit entering the shared sky. HST's
pixel is 130 mas for a kernel about one pixel wide: sub-pixel registration (7 mas of scatter is 5% of a pixel), the pixel response and
the variation of the kernel over the detector all matter far more than for JWST. Not examined which.

Further results: to be added here.

---

### A.9 More spectral bumps in the joint fit, 23 November

A direct test of the inference of A.7 (the spectrum between filters). Every fit so far has 12 bumps over 0.7 to 5.3 micrometres, spaced by
0.184 in log wavelength, whatever the instruments (the HST-only fit too: its domain is the same). JWST alone puts six filters on them. The
joint fit puts ten, six of which lie between 0.8 and 1.7 micrometres on about five bumps: there an item has fewer coefficients than
fluxes. Runs (launched 06:03 UTC, baseline renderer, 200 minutes, same settings as `x_joint_base`): `x_joint_base_k24` and
`x_joint_base_k36` (24 and 36 bumps). Read: held-out HST and held-out JWST against `x_joint_base` and against each instrument alone. If
the joint loss shrinks with the number of bumps, the spectral basis is the cause and step 3 comes first; if not, the cause is elsewhere
(steps per exposure, the static sky across nine years). Stated: more bumps than filters leaves coefficients that only the smoothness of
the basis constrains.

**Result (23 Nov, 09:33 UTC): more bumps do not cure the joint loss.**

| Joint fit | Steps in 200 min | Held-out HST, headline | Held-out JWST, headline | JWST 5–20 | JWST 20–50 | JWST 50–200 |
|---|---|---|---|---|---|---|
| 12 bumps | 3,419 | 7.97 [7.60, 8.35] | 1.944 | 1.047 | 1.313 | 9.79 |
| 24 bumps | 2,550 | 12.4 [11.0, 13.7] | 1.938 | 1.091 | 1.378 | 8.84 |
| 36 bumps | 1,950 | 12.5 [10.9, 14.2] | 1.913 | 1.119 | 1.492 | 7.13 |
| Each instrument alone, 12 bumps | | 4.46 | 1.435 and 1.563 | 1.02 | 1.15 to 1.18 | 5.2 to 6.7 |

HST gets worse, JWST's headline does not move (faint classes worse, 50 to 200 better). So the inference of A.7, a spectrum too stiff
between filters, is **not supported** in the form tested. Not separated from it: with more bumps the fit makes fewer steps in the same
time (3,419, 2,550, 1,950) and has coefficients no filter constrains. What the three runs do show is a joint score that falls with the
number of steps, which points at convergence: the joint fit has 170 exposures against 111 and 59, at the same or a smaller number of
steps. Next test, not launched: the 12-bump joint fit at 400 and 800 minutes.

---

### A.10 A list of suspects, 23 November: what was measured

The questions of 23 Nov: χ²/N may not be expected to be 1 where the source's own Poisson noise dominates, so compare with the expected distribution of
the residuals and use other metrics; name the metric in every table; show residual images; and a list of suspects (kernel resolution,
geometry, background, spatial variation, overfitting, flux conservation, HST against JWST treatment, non-linearities, time drifts). Tools:
`diag.py` and `diag_shift.py`. Held-out JWST exposures of SMACS, common pixels.

**Is 1 the expected value?** *Measured*: the protocol's noise is 1.036 times the pipeline error (median) and contains the source's
Poisson term: its median relative to blank sky is 1.04, 1.10, 1.24, 1.58 and 3.25 in the classes 1–5, 5–20, 20–50, 50–200 and above 200.
So a perfect model scores 1 in every class. What χ²/N hides is where the excess sits:

| Class | Metric: χ²/N · robust pull width · share beyond 5σ | Pipeline | Ours, generic start | Ours, official start | Survey Fusion |
|---|---|---|---|---|---|
| 5–20 | | 1.11 · 1.03 · 0.03% | 1.03 · 0.99 · 0.03% | 1.02 · 0.98 · 0.03% | 1.14 · 1.03 · 0.04% |
| 20–50 | | 1.24 · 1.04 · 0.14% | 1.17 · 1.01 · 0.16% | 1.09 · 1.00 · 0.09% | 1.36 · 1.09 · 0.19% |
| 50–200 | | 6.27 · 1.20 · 1.5% | 6.90 · 1.11 · 1.2% | 1.95 · 1.09 · 0.6% | 2.04 · 1.18 · 0.7% |
| above 200 | | 58.6 · 2.35 · 19% | 106 · 1.94 · 11% | 14.5 · 1.83 · 8% | 6.9 · 1.67 · 4.7% |

(Robust pull width = 1.4826 × median absolute deviation of (data − prediction)/σ; share beyond 5σ is 6 × 10⁻⁷ for a Gaussian.) Up to
signal-to-noise 200 the bulk of our residuals is at the noise and χ²/N is a statistic of about 1% of the pixels; above 200 the bulk is off
for every method. On faint pixels the width is 0.96 to 0.98: the protocol's σ is about 3% too large there. **From now on tables carry the
robust width and the tail share beside χ²/N.** The robust fractional residual equals its noise-only value in every class up to 200 (0.014
against 0.014 at 50–200) and is 0.007 against 0.004 above 200.

**Flux conservation.** Metric: Σ(prediction − sky)/Σ(data − sky) over pixels at signal-to-noise 20 and above, sky = median of the
faintest fifth of each exposure. F090W to F444W: official start at 400 minutes 0.993, 0.998, 0.999, 0.997, 0.999, 1.000; baseline 0.986,
1.000, 1.000, 0.997, 0.999, 1.002; Survey Fusion 0.979, 1.003, 1.006, 0.997, 0.999, 0.999; pipeline 0.994, 1.018, 1.020, 1.004, 1.007,
1.019. Ours is within 0.7%; the pipeline's mosaic is 2% high in three filters.

**Geometry.** Residual stamps at the brightest cores show pairs of lobes of opposite sign: position offsets, not widths. Metric: the shift
of the prediction that best explains data − prediction on pixels at signal-to-noise 20 and above (linearised, finite-difference
gradients), per held-out exposure:

| Method | Whole exposure, median | largest | Scatter between the four quarters of the cut, median | χ²/N there, before → after |
|---|---|---|---|---|
| Pipeline | 2.5 mas | 12.4 | 4.2 mas | 2.91 → 2.46 |
| Ours, generic start | 2.3 | 14.0 | 2.9 | 3.45 → 3.24 |
| Ours, official start, 200 / 400 min | 1.5 / 1.2 | 4.4 / 3.8 | 2.5 / 2.4 | 1.40 → 1.37 / 1.31 → 1.29 |
| Survey Fusion (header astrometry untouched) | 0.9 | 2.1 | 0.5 | 1.56 → 1.55 |

The whole exposure is registered to 1.2 to 1.5 mas and its shift explains 2% of χ²/N. Inside an exposure our offset varies by 2.4 mas
between quarters, five times Survey Fusion's. Our fitted 2 × 2 matrices have rms 2.0 × 10⁻⁴ per entry on JWST (2 mas at 10 arcsec; 3.7 ×
10⁻⁴ on HST), under a prior of scale 0.01 that does not bind. *Inferred*: the matrix fits noise and adds position error that the header
solution does not have. Test launched 14:04 UTC: `ks_direct_s0_aff`, the same fit with the prior at 5 × 10⁻⁵ (0.5 mas at 10 arcsec).
**Result (17:41 UTC): the inference does not hold as the cause.** With the prior at 5 × 10⁻⁵ the scatter between quarters falls from 2.45
to 1.77 mas (whole-exposure shift 1.7 mas median) and the score does not move: reduced chi-square, headline, 1.134 [1.11, 1.16] against
1.138; 50 to 200: 2.03 against 1.95; above 200: 12.8 against 14.5, all inside the intervals. The matrix accounts for about a quarter of
the position scatter and for none of the score. Where the remaining 1.8 mas comes from (Survey Fusion has 0.5) is not found: candidates
are the item positions themselves and the kernel's centroid per filter.
Not modelled and not examined: proper motions, residual distortion between epochs and instruments, chromatic terms.

**The rest, from the code unless said.** Kernel and throughput do not vary across the detector; the background is a quadratic surface
per exposure plus row and column stripes for NIRCam; no non-linearity is modelled in any instrument and saturated-flagged pixels are
dropped; nothing drifts in time beyond one gain, kernel code, affine and background per exposure; HST and JWST share the forward model and
the form of the noise, and differ in which flags drop pixels, in the conversion of HST counts to surface brightness (one factor from the
header; flat-fielded images are surface brightness, so no pixel-area map is needed while the geometry is right), in HST's guide-star
astrometry and in stripes. Not handled for WFC3/IR: persistence, the variable helium background, error arrays 10% to 25% too large
(*measured*, A.7). Overfitting: every score is on unseen exposures; the fitted-against-held-out gap per class and a half-split test are
not done. Fields: SMACS only until today; LMC box 0 launched 13:58 UTC (`lmc_direct_s0`, `lmc_ks_direct_s0`); COSMOS not started.

**LMC, two failed attempts, third running.** Box 0 of the LMC field has 234 exposures of 28 visits over 14 months, both
NIRCam modules. Attempt 1 (`lmc_*`): out of GPU memory at step 100 (10.75 GB slice; the new renderer on twice SMACS's exposures).
Attempt 2 (`lmc2_*`, with activation checkpointing, peak 5.7 GB): finished but invalid. Reduced chi-square, protocol table, headline 465
and 1,460, where predicting zero scores 33, the official mosaic 6.1 and the prototype on its tiles 2.7 to 7.3; a few exposures score 1.2
to 2.8 and most score 30 to 10,000. Cause: the visits' header positions differ and the registration between visits (`coarse_reg`) is
off by default; it was on for HST and not here. Attempt 3 (`lmc3_*`, 18:24 UTC): the same with the registration between
visits on, reference = the visit with most exposures.

**LMC, attempt 3 also invalid; the cause measured; attempt 4 running (23 Nov, 23:45 UTC).** Attempt 3 finished (213 min, 2,130 steps)
with a reduced chi-square of 460 (protocol table, headline, both fits). The registration between visits searched 1.5 arcsec; it placed
150 of 220 exposures and refused 70, 62 of them with the correlation peak at the search boundary. The library then left a refused
exposure in the training set at its header position, so the sky held every star twice. A probe with an 8 arcsec search (`lmc_regprobe_r8`)
placed 219 of 220. *Measured* offsets from the reference visit (04447002001), mean per visit, and scatter within the visit (standard
deviation over its exposures):

| Visits | Offset (X west, Y north) [mas] | Length [arcsec] | Scatter within a visit [mas] |
|---|---|---|---|
| 1476 observation 1, ten visits (commissioning, 2022) | (+1357 to +1363, −1231 to −1236) | 1.84 | 3 to 8 |
| 1476 observation 3, visit 4 | (−1044, +1428) | 1.77 | 0.5, 2.9 |
| 1476 observation 3, visit 1 | (+248, +716) | 0.76 | 3.6, 3.3 |
| 1476 observation 103 / 104 | (+762, +451) / (+692, +302) | 0.89 / 0.76 | 2 to 8 |
| 1476 observation 6, visit 3, three of its four exposures | (−927, −486) | 1.05 | 2 |
| the other thirteen visits | within 30 of zero | < 0.04 | 1 to 5 |

One exposure of observation 6, visit 3 (`jw01476006003_05101_00002`, both its detectors) sits at (+1.79, +0.54) arcsec, 2.7 arcsec
from the rest of its visit, with a correlation peak of 0.64 where the others have 0.95, and its two detectors disagree by 42 mas where
others agree to 5. So exposures of one visit do not always share one pointing error. Its pixels were not looked at; a guiding fault
during the exposure is a guess, not a finding. It is in the fit; its residuals are to be checked afterwards.

**Library change (working tree, not committed): an exposure the registration refuses no longer stays in the fit silently.** New
private setting `coarse_reg_refused`: `error` (default) stops the fit and names the exposures; `visit` gives an exposure whose
correlation could not decide (weak or ambiguous peak) the median shift of the accepted exposures of its visit, and still stops for a
peak at the search boundary or a visit with nothing accepted; `keep` is the old behaviour. None of the earlier HST and JWST fits had a
refusal (74 of 74 and 58 of 58 placed), so no earlier result changes. Attempt 4 (`lmc4_direct_s0`, `lmc4_ks_direct_s0`): search
3 arcsec, `coarse_reg_refused:visit` (one exposure at ratio 1.49 against the threshold 1.5 took its visit's shift in the probe).

**LMC, attempt 4: the first valid result on a second field (24 Nov, 02:25 UTC).** Both fits placed 220 of 220 exposures, none refused.
200 minutes each, one seed, 2,077 and 2,135 steps (5.8 and 5.6 s per step), 214 training exposures in 17,259 patches (the cluster field:
99 exposures, 3,259 patches, 2,170 to 2,240 steps, so this fit saw each patch about five times less often). *Measured*, reduced
chi-square $\chi^2/N$ on the 20 held-out exposures, no offset fitted, on the pixels common to all methods (`score_common.py`; 68%
interval from a bootstrap over 17 dither groups):

| Signal-to-noise class | pixels | official pipeline | prototype (`fieldop`) | new renderer, generic start | new renderer, official kernel start |
|---|---|---|---|---|---|
| below 1 | 1,066,679 | 2.18 | 1.99 | 1.97 | 1.97 |
| 1 to 5 | 1,251,912 | 1.99 | 1.83 | 1.83 | 1.82 |
| 5 to 20 | 1,574,080 | 2.14 | 1.97 | 1.98 | 1.93 |
| 20 to 50 | 242,197 | 3.66 | 3.08 | 3.10 | 2.57 |
| 50 to 200 | 112,759 | 15.0 | 13.1 | 8.74 | 4.39 |
| above 200 | 16,265 | 193 | 212 | 57.8 | 32.1 |
| 5 and above (headline) | 1,945,301 | 4.68 [3.82, 5.97] | 4.51 [4.06, 5.19] | 2.98 [2.64, 3.53] | 2.41 [2.19, 2.73] |

Paired difference from the pipeline on the headline: −1.70 [−2.49, −1.12] (generic start) and −2.27 [−3.30, −1.53] (official start).
Headline per filter (pipeline / generic / official start): F090W 24.0 / 16.8 / 12.3; F150W 2.96 / 1.89 / 1.80; F200W 2.71 / 2.30 /
1.96; F277W 15.5 / 6.03 / 3.52; F356W 6.57 / 5.89 / 5.39; F444W 3.39 / 3.14 / 2.06. So the ordering found on the cluster holds on a
crowded star field: library below pipeline in every class and every filter, the official kernel start below the generic one.

Limits, stated. (1) No method is near 1: below signal-to-noise 5 every method scores 1.8 to 2.2 where the cluster gave 1.0 to 1.2.
Pipeline errors too small by about 1.4, or unresolved stars in every pixel; not examined. (2) 15.1% of the protocol's headline pixels
are left out (0.3% on the cluster) because the loader drops saturated-flagged pixels; the comparison is on equal pixels but says
nothing about saturated cores. On the protocol's own pixels the table reads pipeline 6.11, generic 5.25, official start 4.77 (without
offset), the same order with a smaller gap. (3) The learned noise fraction is at or near its bound of 0.2: [0.2, 0.2] (generic) and
[0.14, 0.199] (official start), against 0.079 and 0.040 on the cluster. The fit cannot model bright stars to better than 14 to 20%
and down-weights them; the scores use the pipeline's error and are not affected, but $\chi^2/N$ above signal-to-noise 200 is still 32
to 58. (4) One seed; the spread between seeds on this field is unknown, so the 0.57 between the two starts is not established here.
(5) Which prototype version wrote the protocol folder `fieldop` could not be identified (it has no row in the protocol's table).

**The odd exposure is a bad exposure, and it was in both fits (24 Nov).** New diagnostic (`diagnostics/train_resid.py` in the harness
campaign, run as job `lmc4_resid` on the saved fit `lmc4_ks_direct_s0`): for each of the 234 exposures, the model rendered with the
fit's own terms of that exposure and $\chi^2/N$ over its valid pixels with the pipeline's error. For a training exposure this is a
residual on pixels the fit saw. *Measured*: training exposures, median 1.69, 16 to 84% range 1.40 to 2.32 (held-out: 1.67, 1.31 to
2.90). `jw01476006003_05101_00002` is the worst of the 214 on both detectors: 35.6 (NRCA4, F150W; its filter's median 1.66) and
22.4 (NRCALONG, F277W; median 2.13); the next worst exposure has 7.3. It has no pixel at all with data / error above 50, where the
other exposure of the same pair (`_00001`, taken 193 seconds earlier) has 949 and 525. So the fitted sky does not
reproduce it at the position the registration chose, and it holds no sharp bright star. That is what a trailed image would give; Its
pixels were still not looked at. The other six files of its visit are fitted normally (1.24 to 1.87). Consequence:
both attempt-4 fits trained on about 550,000 pixels (1% of the training pixels) of a bad exposure. Relaunched 15:26 UTC without it
(`lmc5_ks_direct_s0`, split file `scripts/onesky_v3/splits_LMC_noodd.json`, the exposure removed from every training list), together
with a second seed of the fit that has it (`lmc4_ks_direct_s1`), so that the effect of removing it can be read against the spread
between seeds. Open design question: the registration accepted it with a correlation peak of 0.64 against 0.95 for every other
exposure; the library has no rule that rejects an exposure on its residual, and none was added.

*Result, 24 November 19:15 UTC.* Both fits ended normally (200 minutes, 2,101 and 2,121 steps, every exposure placed). Reduced
chi-square χ²/N on the same common pixels as the table above (20 held-out exposures; 1,945,301 headline pixels), with paired
differences against the fit of seed 0 that has the bad exposure:

| Class of the mosaic's signal-to-noise | pixels | Seed 0, bad exposure in | Seed 1, bad exposure in | Seed 0, bad exposure removed | Seed 1 minus seed 0 | Removed minus seed 0 |
|---|---|---|---|---|---|---|
| below 20 (three classes: below 1, 1 to 5, 5 to 20) | 3,892,671 | 1.82 to 1.97 | 1.82 to 1.97 | 1.82 to 1.97 | below 0.002 | below 0.002 |
| 20 to 50 | 242,197 | 2.57 | 2.61 | 2.55 | +0.04 [+0.02, +0.07] | −0.02 [−0.04, −0.01] |
| 50 to 200 | 112,759 | 4.39 | 4.93 | 4.71 | +0.54 [+0.23, +0.91] | +0.32 [+0.13, +0.55] |
| above 200 | 16,265 | 32.1 | 32.0 | 28.9 | −0.06 [−1.15, +1.10] | −3.2 [−4.8, −1.8] |
| **5 and above (headline)** | 1,945,301 | 2.41 [2.19, 2.73] | 2.45 [2.22, 2.80] | 2.40 [2.18, 2.71] | +0.04 [+0.01, +0.07] | −0.01 [−0.03, +0.01] |

Reading: on the headline, removing the bad exposure changes the score by less than changing the seed (−0.01 against +0.04): the
held-out score does not see it. On the brightest class (above 200) the fit without it is better by 3.2, where the two seeds differ by
0.06 with an interval of about ±1.1: that is the only class where its removal shows. Limits: the spread between seeds is one
difference between two fits, not a distribution; the 15.1% of headline pixels dropped by the common-pixel rule are the same as before;
no method is near 1 on this field. The long fits of appendix A.12 use the split without the bad exposure. Numbers:
`notes/onesky_latent_sky/work/canfar/lmc/common_lmc5.json`.

**Three observations are fitted several times worse on bright pixels, cause not found.** Same diagnostic, bright pixels (data /
error above 50), median over training exposures of $\chi^2/N$ per observation: programme 1476 observation 1 (49 training files,
11 July 2022, module B) 1,716; observation 4 (9 files, 15 Feb 2023, module A) 2,060; observation 104 (9 files, 24 May 2023, module A)
733; against 79 to 93 for observations 3, 6, 103 of 1476 and both observations of 4447. On the held-out exposures the bright pixels have
the same median signal-to-noise (65) everywhere, and the fractional residual $(d-m)/d$ has NMAD 0.14 to 0.57 and rms 0.39 to
0.67 in observation 1 (13 exposures), NMAD 0.11 to 0.56 and rms 0.27 to 0.55 in observations 4 and 104 (3 exposures), against NMAD
0.09 and 0.10 and rms 0.12 in the two held-out exposures of the well-fitted observations; its sign in observation 1 is mixed
(median −0.06, mean +0.18). It is not the module (module B is fine in observations 3, 103 and 4447), not the date alone, and not
the roll angle in any simple way (observations 103 and 104 are nine days and nine degrees apart). The three observations have far
fewer bright pixels per exposure (about 50 to 250 against 430 to 1,100), which suggests shorter exposures in which the bright pixels
are the cores of the brightest stars, saturated and dropped in the deeper exposures; then those stars are constrained by few
exposures. *This is a guess; exposure times were not read.* It matters for the score: 14 of the 20 held-out exposures are from
observation 1, so the headline on this field is dominated by the group that is fitted worst.

---

### A.11 Review of 23 November: the formulation against the code, and four questions

**The criticism that led to this review.** The code works around the generic formulation: transformations are only affine, the
noise, point-spread function and background models are basic, the wavelength dependence of the instruments is ignored and the
transmission is factored out. Either the modelling becomes implicit, or the explicit physical formulation has to be revisited.
**This is right about the code.** Section 2 (now appendix E) still states the general operator; appendix E.7 and section 3 list what the
code keeps. Since the pruning of 18 November (20-arcsecond boxes, one field) all work has been inside the restricted model. State of each
part, and what the results of 22 to 23 November say about its restriction:

| Part | Formulation | Code | Evidence |
|---|---|---|---|
| Geometry | smooth map of detector position, wavelength, time | header + six numbers per exposure; distortion field removed; achromatic; no proper motions | the six numbers add about 2 mas inside an exposure (A.10, inferred; `ks_direct_s0_aff` running) |
| Kernel | implicit network of the offset, conditioned on position, wavelength, time | implicit, conditioned on filter, instrument and exposure only; pivot wavelength; same over the detector | from the generic start it never finds the diffraction pattern (A.8); SPHEREx varies over the detector (9.4) |
| Throughput | field of pixel, wavelength, time | published curve × smooth learned correction (5 nodes per filter) + one gain per exposure | flux conserved within 0.7% (A.10); SPHEREx needs a bandpass per pixel |
| Background | foreground through the response | quadratic surface per exposure, additive; row and column offsets for NIRCam | the comparator's faint classes moved by more than a factor of two on the background alone (A.6) |
| Noise | predicted distribution | pipeline error × learned factor per detector and filter + learned fraction × model signal; Huber | fraction 8% and 4% (10%, 6%, 9% in the joint fit): it dominates above signal-to-noise 12 to 25, so the fit down-weights the bright pixels it models badly |
| Time | sky and instrument vary | static sky; per-exposure numbers | not examined |

**Superseded the same day by appendix E.10** (not one field at a time; one formulation over focal plane, readout unit, wavelength and time). First proposal, kept for the record: order of re-opening, each behind its learned scale and scored on held-out exposures: (1) noise: variance from the model's
expected signal with learned gain and read-noise terms per detector; (2) geometry: one distortion field per detector shared by its
exposures, rigid terms per exposure, then proper motion per item; (3) kernel conditioned on wavelength inside the band and on detector
position, with starts that follow (the official images come at six wavelengths and several positions); (4) a foreground through the
response and a bandpass per pixel. Explicit physics stays where it is exact (header geometry, published curves and images), as starts.

**Noise, as the code has it.** $\sigma^2=(\nu_{d,f}\,\sigma^{\mathrm{pipe}})^2+(f_c\,S)^2$ with $S$ the *model's* source signal: the first term
is the pipeline's data-based error (Neyman), the second is model-based (Pearson), recomputed at every step with its gradient and the
$\ln\sigma$ term; Huber beyond 3σ. No gain, read noise or sky level is assumed by us. *Measured* on `ks_direct_s0`: $\nu$ = 0.96 to 1.05,
except 1.19 for F277W (1.62 in the joint fit; HST 0.81 to 0.91); $f$ = 0.079 (short), 0.040 (long). 1/f noise: one offset per row and
per column of each NIRCam exposure with a quadratic penalty, a pattern removed rather than a correlated noise. An experiment launched
16:33 UTC on the best fit (seed 0): `ks_direct_flatnoise` (one noise value per exposure, its blank-sky median; no signal term) and
`ks_direct_nofloor` (pipeline error, no signal term). The reason: ignoring the source's noise has in practice removed flux biases.

**Masks.** White pixels in the cut-outs inside the box are pixels with any pipeline flag (jumps with grown neighbours, saturated, bad):
the NIRCam policy drops every flagged pixel. *Measured*: 10% to 13% of the pixels in the box, per filter. Saturated cores
stay dropped; calibrated data are bias and dark subtracted and we have no model for saturated pixels there (different on raw data).

**Invented items.** Controlled only by positivity, a fixed count seeded from the data and a smallest width. Measured once, indirectly:
the HST-only sky checked by JWST (A.7). Three seeds of `ks_direct` agree to 0.1% to 0.3% of image power at every blur scale, but they
share data and starting items, so that is the optimiser's noise, not a test. The test to run: two fits on disjoint halves of the
exposures, flux without a counterpart counted by brightness.

**Invented structure: first metrics (23 Nov, 17:15 UTC; `diag_invented.py`).** Two fits A and B of the same sky, on the sky grid
(40 mas), central 16 arcsec, per filter (range over filters given). Noise of the comparison: $\sigma_d$ = NMAD(A − B)/√2 after a 40 mas
blur. *Unreproduced fraction* $U(s)=\sum(A_s-B_s)^2/\sum(A_s^2+B_s^2)$ after a Gaussian blur $s$. *Unmatched-peak fraction* $F(k)$: share
of local maxima above $k\sigma_d$ for which the other sky has less than 30% of the peak within 120 mas. *Unmatched flux fraction*:
flux above $5\sigma_d$ where the other sky has less than a third, over the flux above $5\sigma_d$.

| Pair | $U(0)$ | $U(160\ \mathrm{mas})$ | $F(5)$ | $F(10)$ | Unmatched flux fraction |
|---|---|---|---|---|---|
| Same data, another seed | 0.1% to 0.4% | 0.0% to 0.1% | 0.0% to 1.0% | 0.0% to 0.3% | 0.00% to 0.05% |
| Same data, kernel start or not | 0.8% to 2.2% | 0.1% to 0.4% | 0.0% to 0.5% | 0.0% to 0.1% | 0.00% to 0.03% |
| Same data, other renderer and start | 0.6% to 1.7% | 0.1% to 0.3% | 0.2% to 0.9% | 0.0% to 0.3% | 0.00% to 0.06% |
| HST alone against HST with JWST (frames registered: shift (+72, −176) mas) | 0.6% to 0.9% | 0.2% to 0.3% | 0.1% to 3.1% | 0.0% to 1.7% | 0.02% to 0.19% |

No gross invention: 97% to 100% of the peaks above 5σ are matched. The disagreement sits at small scales (U falls by 3 to 6 with a
160 mas blur) and is largest between fits that differ in their kernel. Limits, stated: power-weighted, so bright extended light
dominates; nothing below the 40 mas grid is seen; all pairs but the last share the data and hence the noise. This table also qualifies
the reading of A.7: on the grid, the HST-only sky differs from the joint sky by under 1% of the power, so what JWST rejected in it is a
small part of the power at the smallest scales, not sources. The pair with independent noise is running: `ks_direct_h0`,
`ks_direct_h1` (disjoint halves of the exposures, launched 17:04 UTC with the blank-sky noise as the weight).

**Independent halves (20:44 UTC; `ks_direct_h0` 54 exposures, `ks_direct_h1` 45; blank-sky weights).** Same metrics, per filter:

| Filter | $U(0)$ | $U(160\ \mathrm{mas})$ | $F(5)$ | $F(10)$ | Unmatched flux | Held-out χ²/N, half 0 / half 1 |
|---|---|---|---|---|---|---|
| F090W | 1.9% | 1.4% | 4.2% | 5.5% | 0.73% | 1.70 / 1.32 |
| F150W | 2.5% | 2.9% | 0.8% | 0.7% | 0.11% | 1.29 / 3.94 |
| F200W | 4.2% | 4.4% | 0.3% | 0.2% | 0.07% | 1.27 / 7.12 |
| F277W | 0.1% | 0.0% | 0.2% | 0.0% | 0.02% | 1.31 / 1.33 |
| F356W | 0.1% | 0.0% | 0.3% | 0.0% | 0.02% | 1.30 / 1.31 |
| F444W | 0.2% | 0.1% | 1.6% | 0.6% | 0.12% | 1.25 / 1.25 |

In the long-wavelength filters, where one detector covers the whole box and both halves fit well, independent data reproduce the sky
as well as two seeds do. In the short-wavelength filters the test is confounded: four detectors each cover part of the box, the halves
(taken as every second exposure of each filter and detector) do not cover it equally, and half 1 fails on held-out F150W and F200W. The
unreproduced fraction there does not fall with the blur, so it is a difference of level over regions, not of fine structure: where a
half has no exposure of a filter, its sky in that filter is a prediction from the other filters. *Inferred*, not checked region by
region. A split that equalises coverage per filter is needed before the short-wavelength numbers mean anything.

**On noise, 23 Nov.** The Neyman form (variance from the data) biases flux estimates: not to be used. Mighell's
work on χ² statistics for Poisson data is the reference to read; which form is best is not settled. In SNLS the weight was the
spatially variable rms times the mask. Consequence: the default weight becomes the blank-sky scatter with the mask (first step: one
value per exposure, as in `ks_direct_flatnoise` and the half fits), and the comparison of appendix E.10 decides the rest.

**The noise experiment: result (20:13 UTC).** Same fit three times (new renderer, official kernel start, seed 0, 200 minutes), weights
changed only. Metrics: relative flux residual Σ(data − prediction)/Σ(signal) per class, signal from the official mosaic, positive =
prediction too low, no error model involved; NMAD of the pulls and reduced chi-square under the protocol's (data-based) noise.

| Weights in the fit | Rel. flux residual 1–5 | 5–20 | 20–50 | 50–200 | NMAD of pulls 1–5 / 5–20 | χ²/N headline |
|---|---|---|---|---|---|---|
| Pipeline error + learned signal term (`ks_direct_s0`) | +1.31% | +1.06% | +0.24% | −0.03% | 0.961 / 0.984 | 1.138 |
| Pipeline error, no signal term (`ks_direct_nofloor`) | +1.23% | +1.07% | +0.28% | −0.02% | 0.962 / 0.989 | 1.166 |
| Blank-sky median per exposure, no signal term (`ks_direct_flatnoise`) | −1.54% | +0.32% | +0.25% | 0.00% | 0.985 / 1.029 | 1.341 |
| Survey Fusion (its own model-based variance), for reference | −1.00% | +0.78% | +0.07% | −0.06% | 0.979 / 1.030 | 1.258 |

Flux ratio on sources (signal-to-noise 20 and above) is unchanged within 1% in the three fits. Reading, *measured*: (i) The statement on noise above
holds: with data-based weights the prediction is about 1% low on faint source pixels, and blank-sky weights remove two thirds of it at 5
to 20. (ii) Blank-sky weights cost precision in this fit: larger residual scatter in every class, the faintest class 1.5% high (a
level, not examined), headline 1.14 to 1.34. *Inferred*: the cores are still wrong at the few-percent level and, with no down-weighting,
dominate the gradient. (iii) The learned signal term alone is not what matters (1.138 to 1.166). (iv) The scores themselves use a
data-based σ, so reduced chi-square and NMAD are biased judges of this experiment; the relative flux residual is not. Next: the variance
from the model's $\mu$ (appendix E.10), which should keep the efficiency and lose the bias.

**Metric names:** one metric per column, under its statistical name: reduced chi-square χ²/N (mean squared pull), NMAD of the pulls
(1.4826 × median absolute deviation), outlier fraction (|pull| > 5).

---

### A.12 One latent sky through each exposure's environment: first long fits, 24 November

Design: appendix E.11. Code: `torchsky` branch `onesky`, commits `0d2e56db` (the three fits without latents) and `06b4d127` (the six with
latents; one commit later, same numbers, the decoder runs on the items of a window only). Runner `run_library_fit_v14.py`, job script
`run_job_v3.sh`, launcher `torchsky/notes/onesky_latent_sky/launch_os4.sh`. Every fit: one 20-arcsecond box, new renderer, kernel started
from the official point-source images, 60,000 items, seed 0, one GPU, the same time budget.

| Run | Field and data | Item spectra | Instrument state | Weights |
|---|---|---|---|---|
| `os4_smacs_ctrl` | SMACS, JWST NIRCam (6 filters) + HST WFC3/IR (4 filters): 158 training, 39 held-out exposures | 12 free coefficients | none | pipeline error |
| `os4_smacs_lat` | same | 6 latents | none | pipeline error |
| `os4_smacs_lat11` | same | 11 latents (added after the probes, see below) | none | pipeline error |
| `os4_smacs_state` | same | 12 free coefficients | 16 numbers | pipeline error |
| `os4_smacs_lat_state` | same | 6 latents | 16 numbers | pipeline error |
| `os4_smacs_full` | same | 6 latents | 16 numbers | blank-sky noise + photon noise from the model |
| `os4_lmc_ctrl` | LMC, NIRCam (6 filters), the bad exposure removed: 212 training, 20 held-out files | 12 free coefficients | none | pipeline error |
| `os4_lmc_lat_state` | same | 4 latents | 16 numbers | pipeline error |
| `os4_lmc_full` | same | 4 latents | 16 numbers | blank-sky noise + photon noise from the model |

Why these: `ctrl` is the best configuration of 23 November given the same time, so that time is not confused with the model; `lat` and
`state` separate the two halves of appendix E.11 on the field with two instruments; `full` against `lat_state` isolates the weights.
Number of latents: ten filters constrain at most nine numbers of a spectrum's shape, six NIRCam filters five; 6 and 4 are below both, so
the bottleneck is real (pitfall of appendix E.8). Not varied: the size of the state, the seed. The number of latents is varied once
(`os4_smacs_lat11`).

**Probes before the launch** (six-minute fits, about 100 steps, one seed, SMACS, same commit and runner as the long fits). A fit this
short says how a model starts, not where it ends; and the step-size schedule follows the fraction of the time budget used, so a probe
compares only with a control of the same budget. Reduced chi-square χ²/N with the pipeline error, on the pixels valid in all five runs
(NIRCam: 24 held-out exposures, 2,569,937 pixels; WFC3/IR: 15 held-out exposures, 456,959 pixels), all brightness classes together:

| Probe | χ²/N NIRCam | χ²/N WFC3/IR | NMAD of the pulls, NIRCam | NMAD of the pulls, WFC3/IR |
|---|---|---|---|---|
| control (free spectra, no state, pipeline error) | 3.16 | 2.99 | 1.21 | 0.94 |
| instrument state only | 3.10 | 2.88 | 1.21 | 0.94 |
| 6 latents only (400 start-up steps) | 5.76 | 8.27 | 1.23 | 0.94 |
| model noise only | 5.70 | 2.73 | 1.36 | 0.95 |
| latents + state + model noise | 8.88 | 2.99 | 1.39 | 0.93 |

What the probes say, and no more:

- Everything runs end to end on both fields (two earlier probes, one per field, on the commit before the frame fix), at 3.4 to 4.5 seconds
  per step, no slower than the control.
- **State**: starts as the control and stays with it. Its three amplitudes followed the same shrinking path as the per-exposure scales in
  these 100 steps; nothing can be read from that yet.
- **Latents**: start behind. The NMAD is unchanged, so the bulk of the pixels is fitted as well; the loss is in the tails, the bright
  sources. Cause found: the start-up fit of the latents to the warm-start spectra left 10 to 11% rms on the main coefficients (6 latents,
  400 steps), where the control starts from those spectra exactly.
- **How many latents a fitted sky needs.** Test on the items of the joint fit of 23 November (`x_joint_direct_ks2`, 60,000 items,
  12 coefficients each), rms error of the log of the coefficients that carry at least 5% of an item's flux:

  | Latents | Decoder (templates, width) | Start-up steps | rms, all items | rms, brightest 1% |
  |---|---|---|---|---|
  | 6 | 16, 64 | 400 | 0.183 | 0.179 |
  | 6 | 16, 64 | 3000 | 0.100 | 0.081 |
  | 6 | 32, 128 | 3000 | 0.094 | 0.069 |
  | 11 | 32, 128 | 3000 | 0.009 | 0.009 |

  Six latents do not reproduce the spectra of a fit with free coefficients to better than about 10%, whatever the decoder; eleven (as
  many as a 12-point shape has free numbers) do to 1%. Either the free spectra carry noise that six latents rightly refuse, or real
  variety that six latents lose: the held-out score of the long fits is what tells them apart. Two changes followed: every long fit with
  latents runs 3000 start-up steps (`item_latent_fit_steps:3000`), and a ninth fit, `os4_smacs_lat11`, has eleven latents with the
  default decoder (16, 64; the row above used the larger one, so its 1% is not guaranteed for this run: read its `latent sky:` line).
  With eleven latents the dimension is no longer a restriction, so that run isolates the cost or gain of the shared decoder itself.
- **Model noise**: the photon-noise constant is right. In the noise-only probe the median ratio of the model's noise to the pipeline
  error is 1.04 to 1.19 on NIRCam and 1.07 to 1.24 on WFC3/IR up to three times the faint-pixel error, rising to 1.4 to 1.8 on the few
  brightest pixels. After 100 steps the fit with these weights is behind on NIRCam (5.70 against 3.16) and level on WFC3/IR (2.73
  against 2.99); its blur dilation rose to 1.35 before settling near 1.2. A known price of taking the variance from the model: while
  the model under-predicts a bright source, its variance there is under-predicted too, and those pixels dominate the gradient. The
  held-out lines printed in the log of such a fit use the blank-sky noise and are not comparable with the others (they read 70 where
  the table above reads 5.70).

**Launched**, 24 November, 12 hours of fit each (720 minutes), one GPU each. Expected end: about 08:15 UTC on 25 November (fit, plus
about 20 minutes of loading and start-up, plus prediction and scoring).

| Run | CANFAR session | Launched (UTC) | Source |
|---|---|---|---|
| `os4_smacs_ctrl` | `gcgtxo5f` | 19:07 | `0d2e56db` |
| `os4_lmc_ctrl` | `eazccb04` | 19:07 | `0d2e56db` |
| `os4_smacs_state` | `hnmd5ppn` | 19:07 | `0d2e56db` |
| `os4_smacs_full` | `z1il1dzb` | 19:10 | `06b4d127` |
| `os4_lmc_full` | `dlaha0o0` | 19:10 | `06b4d127` |
| `os4_smacs_lat_state` | `max9qoaa` | 19:10 | `06b4d127` |
| `os4_lmc_lat_state` | `fvp5ihv6` | 19:10 | `06b4d127` |
| `os4_smacs_lat` | `llfhycin` | 19:10 | `06b4d127` |
| `os4_smacs_lat11` | `czsdpfz0` | 19:10 | `06b4d127` |

Outputs: `/arc/projects/ots/adass2026/onesky_v3/<run>/` (`session.log`, `fit.log`, `fit/`, `xpred/`). Results: not yet.

**First steps, 19:30 UTC.** All nine fits passed step 50 with no error. Start-up fit of the latents (rms error of the log of the main
coefficients against the warm-start spectra, 3000 steps): 0.056 to 0.070 with 6 latents on SMACS (0.10 to 0.11 with 400 steps in the
probes), 0.095 and 0.098 with 4 latents on the LMC, 0.0013 with 11 latents. GPU memory at step 50: fits with latents use about 1 GB
more than their control on both fields (SMACS 3.4 to 3.7 GB against 2.75; LMC 6.1 to 6.2 GB against 5.07), so the decoder change did
not remove the extra; the memory risk below stands.

Risk known at launch: GPU memory. The joint fit of 23 November peaked at 8.66 GB of the 10.75 GB slice; at 100 steps the probe with
everything on used 1.1 GB more than its control (before the decoder change, which should reduce it). A fit that runs out of memory
loses its 12 hours: there is no checkpoint during a fit.

#### Results, 25 November

All nine fits ended normally between 07:28 and 07:42 UTC (`done rc=0`), none stopped early, none ran out of memory. Scored on
25 November with `notes/onesky_latent_sky/work/score_os4.sh` (inputs fetched by `fetch_os4.sh` beside it). One seed per fit: a
difference between two fits is one draw. The only seed spread measured is for JWST alone at 200 minutes (three seeds: 1.138, 1.178,
1.193); none exists for a joint fit or for 12 hours. (A second seed of two of the SMACS fits was added on 26 November: see "Second
seed, 26 November" at the end of this appendix. It confirms the gain of the latents on held-out JWST at a smaller size, and withdraws
the statements below about differences between fits on held-out HST.)

| Run | Steps | Seconds per step | Peak GPU memory (GB) | Largest blur dilation | Start-up error of the latents (rms of the log of the main coefficients) |
|---|---|---|---|---|---|
| `os4_smacs_ctrl` | 7,389 | 5.85 | 3.83 | 1.62 | – |
| `os4_smacs_state` | 7,204 | 6.00 | 4.04 | 1.50 | – |
| `os4_smacs_lat` | 7,940 | 5.44 | 4.19 | 1.00 | 0.056 |
| `os4_smacs_lat11` | 7,668 | 5.63 | 4.22 | 1.00 | 0.0013 |
| `os4_smacs_lat_state` | 8,149 | 5.30 | 4.44 | 1.06 | 0.070 |
| `os4_smacs_full` | 7,582 | 5.70 | 4.46 | 1.42 | 0.066 |
| `os4_lmc_ctrl` | 7,387 | 5.85 | 5.66 | 1.34 | – |
| `os4_lmc_lat_state` | 6,842 | 6.31 | 6.61 | 1.20 | 0.095 |
| `os4_lmc_full` | 7,026 | 6.15 | 6.79 | 1.21 | 0.098 |

The memory risk did not materialise: the peaks are 3.8 to 4.5 GB on SMACS and 5.7 to 6.8 GB on the LMC, of 10.75 GB (the 8.66 GB of
the joint fit of 23 November was not reached again; why was not looked into). Fits with latents use 0.4 to 0.6 GB more than their control on SMACS and about 1 GB more on
the LMC. Equal time is not equal steps: the fits with latents ran 4 to 10% more steps than the control on SMACS and 5 to 7% fewer on
the LMC. Each log has one warning, near step 500: a learned noise term at its bound (the noise scale of one detector and filter on
SMACS, the fractional noise term of one channel on the LMC); at the end the fractional terms are inside their bound on both fields.

**SMACS, 24 held-out JWST exposures.** Reduced chi-square $\chi^2/N$ with the pipeline error, no offset fitted, on the pixels common to
every method (1,428,568 headline pixels; classes are the official mosaic's signal-to-noise; intervals are 68% from a bootstrap over the
12 dither groups; the difference is paired, fit minus control). The three reference rows are earlier fits scored on the same pixels.

| Fit | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|---|---|
| official pipeline mosaic | 1.640 [1.51, 1.80] | +0.302 [+0.190, +0.453] | 1.19 | 1.09 | 1.11 | 1.24 | 6.27 | 58.6 |
| JWST alone, free spectra, 200 min | 1.138 [1.12, 1.16] | −0.200 [−0.260, −0.131] | 1.19 | 0.97 | 1.02 | 1.09 | 1.95 | 14.5 |
| JWST alone, free spectra, 400 min | 1.102 [1.09, 1.12] | −0.236 [−0.294, −0.172] | 1.17 | 0.97 | 1.01 | 1.06 | 1.81 | 10.6 |
| JWST + HST, free spectra, 200 min | 1.578 [1.48, 1.67] | +0.240 [+0.190, +0.288] | 1.19 | 0.98 | 1.06 | 1.30 | 5.81 | 54.5 |
| control: free spectra, 12 h (`ctrl`) | 1.338 [1.26, 1.41] | reference | 1.18 | 0.97 | 1.01 | 1.13 | 3.97 | 38.6 |
| free spectra + state (`state`) | 1.278 [1.22, 1.34] | −0.060 [−0.077, −0.043] | 1.17 | 0.97 | 1.01 | 1.11 | 3.54 | 28.5 |
| 6 latents (`lat`) | 1.248 [1.19, 1.30] | −0.090 [−0.122, −0.056] | 1.17 | 0.97 | 1.01 | 1.13 | 3.08 | 28.9 |
| 11 latents (`lat11`) | 1.246 [1.19, 1.29] | −0.093 [−0.117, −0.065] | 1.17 | 0.97 | 1.01 | 1.11 | 3.12 | 28.2 |
| 6 latents + state (`lat_state`) | 1.223 [1.17, 1.28] | −0.115 [−0.142, −0.082] | 1.17 | 0.97 | 1.01 | 1.11 | 2.84 | 27.4 |

Pixels per class: 11,287; 664,410; 1,043,065; 283,221; 98,484; 3,798. Headline per filter (F090W, F150W, F200W, F277W, F356W,
F444W): control 1.35, 1.48, 1.41, 1.23, 1.14, 1.10; 6 latents + state 1.20, 1.36, 1.20, 1.19, 1.15, 1.11; JWST alone at 400 minutes
1.18, 1.12, 1.09, 1.11, 1.09, 1.03.

**SMACS, 15 held-out HST WFC3/IR exposures.** HST has no protocol mask: classes are the signal-to-noise of the control's own
prediction, and the noise is the pipeline error times one factor per exposure (0.75 to 0.92, median 0.84) that gives blank sky unit
scatter (`score_cross.py`). 36,914 headline pixels, 13 dither groups; there is no class over 200.

| Fit | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 |
|---|---|---|---|---|---|---|---|
| HST alone, free spectra, 200 min | 4.78 [3.87, 5.70] | −1.08 [−1.90, −0.25] | 1.06 | 1.13 | 1.45 | 4.89 | 101 |
| JWST + HST, free spectra, 200 min | 8.49 [7.88, 9.08] | +2.64 [+1.84, +3.39] | 1.08 | 1.16 | 1.76 | 9.61 | 181 |
| control: free spectra, 12 h | 5.86 [5.54, 6.21] | reference | 1.06 | 1.15 | 1.58 | 6.92 | 123 |
| free spectra + state | 6.15 [5.77, 6.49] | +0.30 [−0.13, +0.65] | 1.06 | 1.14 | 1.59 | 7.39 | 124 |
| 6 latents | 5.71 [5.45, 5.96] | −0.15 [−0.37, +0.05] | 1.06 | 1.14 | 1.57 | 7.24 | 114 |
| 11 latents | 6.02 [5.78, 6.25] | +0.17 [−0.10, +0.38] | 1.06 | 1.14 | 1.58 | 7.60 | 123 |
| 6 latents + state | 5.42 [5.08, 5.74] | −0.44 [−0.75, −0.18] | 1.06 | 1.14 | 1.55 | 6.91 | 107 |

Pixels per class: 344,332; 75,713; 30,727; 5,170; 1,007.

**LMC, 20 held-out exposures.** Same metric and pixels as section A.10 (1,945,301 headline pixels, 17 dither groups).

*Corrected on 27 November (appendix A.13, "0a, continued"): 18 of these 20 exposures were read twice per pixel and carry cosmic-ray hits that
cannot be flagged. With those 559 pixels set apart the headline column reads 3.756 (official mosaic), 1.475, 1.264 and 1.243, and blank sky
about 1.0. The differences between fits are unchanged. Read the table below as the score with the hits in.*

| Fit | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|---|---|
| official pipeline mosaic | 4.68 [3.82, 5.97] | +2.49 [+1.70, +3.63] | 2.18 | 1.99 | 2.14 | 3.66 | 15.0 | 193 |
| free spectra, 200 min, bad exposure removed | 2.396 [2.18, 2.71] | +0.210 [+0.138, +0.318] | 1.97 | 1.82 | 1.93 | 2.55 | 4.71 | 28.9 |
| control: free spectra, 12 h | 2.186 [2.02, 2.42] | reference | 1.96 | 1.82 | 1.92 | 2.40 | 3.21 | 17.7 |
| 4 latents + state | 2.165 [2.00, 2.39] | −0.021 [−0.055, +0.008] | 1.96 | 1.81 | 1.92 | 2.40 | 3.30 | 14.8 |

Pixels per class: 1,066,679; 1,251,912; 1,574,080; 242,197; 112,759; 16,265. Paired difference of 4 latents + state from the control
in the class over 200: −2.9 [−5.1, −0.9]. Headline per filter: control 7.47, 1.76, 1.93, 2.90, 4.60, 1.92; 4 latents + state 8.46,
1.75, 1.93, 2.56, 4.56, 1.92.

**The four questions of appendix E.11.**

1. *Are latents no worse than free spectra at equal time?* Yes on held-out JWST: all three fits with latents are below the control
   (−0.09, −0.09, −0.12), by more than their paired intervals and more than the three-seed range at 200 minutes (0.055). The gain is
   in the classes above 50. On held-out HST the four fits scatter by about ±0.3 around the control and only 6 latents + state is
   outside its interval. On the LMC, 4 latents + state equals the control on the headline and is better only above 200. Six and
   eleven latents give the same score (1.248 and 1.246) although their start-up errors were 5.6% and 0.13%: after 12 hours the
   start-up error no longer shows, and six numbers per item lose nothing measurable against eleven or against twelve free
   coefficients. Not shown: that this holds for another seed.
2. *Is each instrument no worse in the joint fit than alone?* No on JWST. The best joint fit (1.223) is above JWST alone at 400
   minutes (1.102): paired difference +0.121 [+0.075, +0.164], with almost twice the time. Below signal-to-noise 20 the joint fits
   are level with or slightly below JWST alone (−0.007 at 1–5 and at 5–20 for 6 latents + state); the loss is all above 20 (2.84
   against 1.81 at 50–200, 27 against 11 over 200), and by filter it is largest at F150W (1.36 against 1.12), the JWST filter inside
   HST's wavelengths. On HST the best joint fit is 5.45 against 4.81 for HST alone at 200 minutes, scored with the classes of that
   fit: paired difference +0.65 [−0.22, +1.43], not resolved, and not at equal time. What 12 hours did do: the joint fit with free
   spectra went from 1.578 to 1.338 on JWST and from 8.49 to 5.86 on HST, so much of the joint loss of 23 November was a fit stopped
   early.
3. *Do the three badly fitted LMC observations improve?* See the per-observation table below. *Resolved on 27 November (appendix A.13, check 0a): these observations are fitted like the others; their score is carried by cosmic-ray hits that ramps of two reads cannot flag, selected by a bright class chosen on the data.*
4. *Which amplitudes of the state did the data open?* See the amplitude table below.

**Amplitudes of the state at the end** (root mean square of each field; the per-exposure scales of the same fit beside them; the
amplitudes are held at their start until 35% of the budget, then updated with the scales):

| Fit | Kernel field (start 0.30) | Per-exposure kernel scale | Throughput field (start 2.0%) | Per-exposure throughput scale | Displacement field (start 5 mas) |
|---|---|---|---|---|---|
| SMACS, free spectra + state | 0.014 | 0.028 | 0.42% | 0.17% | 0.12 mas |
| SMACS, 6 latents + state | 0.00005 | 0.026 | 0.07% | 0.15% | 0.00 mas |
| SMACS, everything on | 0.00002 | 0.024 | 0.04% | 0.14% | 0.00 mas |
| LMC, 4 latents + state | 0.122 | 0.027 | 0.06% | 0.19% | 1.35 mas |
| LMC, everything on | 0.144 | 0.026 | 0.22% | 0.16% | 0.93 mas |

On the cluster the data closed the state: with latents its three fields end at zero, and with free spectra a kernel field half the
size of the per-exposure scale and a throughput field of 0.4% remain. On the LMC the kernel field stays open at four to five times
the per-exposure scale, with a displacement field of about 1 mas. The LMC has 28 visits on eight dates and many stars; the cluster
box has one epoch of JWST and few point sources. Stated limits: the amplitude is what the update of section 4 leaves, under a prior
on the fields known to be stronger than its proper weight; an amplitude near zero says the data did not pay for the field under that
prior, not that the instrument has no such structure. The fit with the state and latents is nevertheless the best on SMACS (1.223
against 1.248 for latents alone): since its state ended closed, that difference of 0.025 is either the state's effect on the first
35% of the fit or the scatter between two fits; one seed cannot tell which.

**LMC, per observation** (the residual diagnostic of A.10 run on each saved fit: jobs `os4_lmc_ctrl_resid`, `os4_lmc_lat_state_resid`,
`os4_lmc_full_resid`; table printed by `notes/onesky_latent_sky/work/os4_obs.py`). Median over the training exposures of an observation
of $\chi^2/N$ on bright pixels (data over pipeline error above 50), pipeline error:

| Observation | First date | Training files | Free spectra, 200 min (23 Nov) | Control, 12 h | 4 latents + state, 12 h | Everything on, 12 h |
|---|---|---|---|---|---|---|
| programme 1476, observation 1 | 11 Jul 2022 | 49 | 1720 | 1510 | 1510 | 1510 |
| programme 1476, observation 3 | 6 Nov 2022 | 23 | 87 | 32 | 22 | 22 |
| programme 1476, observation 4 | 15 Feb 2023 | 9 | 2060 | 1980 | 1980 | 1990 |
| programme 1476, observation 6 | 2 Nov 2022 | 30 | 93 | 28 | 22 | 23 |
| programme 1476, observation 103 | 15 May 2023 | 8 | 80 | 30 | 21 | 20 |
| programme 1476, observation 104 | 24 May 2023 | 9 | 733 | 691 | 683 | 686 |
| programme 4447, observation 1 | 6 Sep 2023 | 40 | 83 | 30 | 20 | 21 |
| programme 4447, observation 2 | 3 Aug 2023 | 44 | 79 | 35 | 26 | 25 |
| all training exposures | | 212 | 102 | 46 | 32 | 30 |

The same median over all valid pixels: 1.68, 1.39, 1.26, 1.27 over all training exposures (observation 1: 1.85, 1.78, 1.79, 2.13).
Per training exposure, the bright-pixel $\chi^2/N$ with 4 latents + state is 0.87 of the control's in the median (16 to 84%: 0.60 to
1.00). The answer to question 3 is no: observations 1, 4 and 104 do not move with twelve hours, latents, the state or the model's
noise, while the five others go from about 85 to about 30 with time and to about 21 with latents and the state. Their misfit is not a
matter of convergence nor of the terms added here. The guess of A.10 (short exposures whose bright pixels are the cores of stars
saturated, and so dropped, in the deeper exposures) is still untested. Note that these are training exposures: the gain of the latent
fit on the bright pixels of the training set (32 against 46) does not appear in the held-out headline (2.165 against 2.186), 14 of
whose 20 exposures belong to observation 1.

**The two fits weighted by the model's noise (`os4_smacs_full`, `os4_lmc_full`).** Their first scores were wrong through two faults
in the prediction step, not in the fits. A held-out NIRCam exposure gets one offset per detector row and per column, solved in closed
form as a weighted mean of the residual (`predict_exposure` in `_fit.py`).

1. The weights were $1/\sigma_{\mathrm{in}}^2$ with $\sigma_{\mathrm{in}}$ the input noise, which in these fits is the blank-sky level alone
   (one number per exposure). The misfit of a bright star then entered its whole row and column at full weight: lines along the
   detector axes through every bright star of the prediction. Fix, commit `c24a66ab`: when the model's photon noise is on, the weights
   use the noise the fit itself used, $\sigma^2 = (\nu\rho_e)^2 + \kappa_e e^{\eta} \max(S,0) + (fS)^2$.
2. On the LMC the lines stayed. Cause: pixels the model does not know about. Example, exposure `jw01476001004_02101_00006_nrcblong`,
   column 386: two valid pixels with data 654 and 619 MJy/sr where the model has 0.3; the pipeline's error there is 3.7, the model's
   noise 0.29, so each is about 2,000 σ and moves its column by 2.5 MJy/sr (ten times the blank-sky noise). The pipeline's error is
   large where the data are bright, and had been shielding the weighted mean from such pixels without anyone asking it to. Fix, commit
   `c686d2bc`: when the model's photon noise is on, the rows and columns minimise the fit's own Huber loss (the same alternation,
   each pixel reweighted by $\min(1, \delta/|z|)$, $\delta = 3$, eight passes).

Both changes are inactive when `noise_poisson` is off, so every other fit predicts as before; each has a test
(`tests/test_exposure_fit_latent_state.py`). The two fits were predicted again from their saved state, no refitting (jobs
`os4_*_full_p2` after the first fix, `os4_*_full_p3` after the second; launchers `launch_os4_repredict.sh` and
`launch_os4_repredict_p3.sh`). Reduced chi-square $\chi^2/N$, same pixels and error as the tables above:

| Fit weighted by the model's noise | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|---|---|
| SMACS, held-out JWST, first prediction | 1.449 [1.35, 1.54] | +0.111 [+0.073, +0.144] | 1.52 | 1.15 | 1.24 | 1.23 | 3.31 | 26.1 |
| SMACS, held-out JWST, after both fixes | 1.257 [1.19, 1.31] | −0.082 [−0.099, −0.061] | 1.28 | 0.98 | 1.00 | 1.13 | 3.33 | 26.3 |
| SMACS, held-out HST (no rows or columns: unchanged) | 6.13 [5.73, 6.48] | +0.27 [−0.11, +0.58] | 1.06 | 1.14 | 1.56 | 7.72 | 125 | – |
| LMC, first prediction | 2.927 [2.56, 3.41] | +0.741 [+0.506, +1.023] | 3.18 | 2.56 | 2.65 | 3.41 | 4.15 | 14.5 |
| LMC, after the first fix only | 2.926 [2.54, 3.41] | +0.740 [+0.495, +1.038] | 3.15 | 2.56 | 2.65 | 3.39 | 4.12 | 14.6 |
| LMC, after both fixes | 2.195 [2.01, 2.44] | +0.009 [−0.037, +0.057] | 2.37 | 1.90 | 1.95 | 2.44 | 3.42 | 14.2 |

What the corrected scores say. With the same model, weights from the model's noise score 1.257 against 1.223 with pipeline weights on
the cluster, and 2.195 against 2.165 on the LMC: slightly behind on a score computed with the pipeline's error, which is not what
that fit minimised. It is worse in the faintest class on both fields (below 1: 1.28 against 1.17 on 11,287 pixels of the cluster;
2.37 against 1.96 on 1,066,679 pixels of the LMC, paired difference +0.41 [+0.27, +0.48]) and better in the brightest (LMC, over 200:
14.2 against 17.7, −3.5 [−5.6, −1.4]). Why the faintest class is worse is not examined; it may be more of the same fault (pixels
unknown to the model acting on other closed-form or per-exposure terms) or a real cost.

**Pulls of the held-out pixels** (all pixels valid in every fit of the field; pull = (data − model) / pipeline error unless stated):

| Field, instrument | Fit | Pixels | Median pull | NMAD of the pulls | Fraction beyond 5σ | NMAD of the pulls, fit's own noise | $\chi^2/N$, fit's own noise |
|---|---|---|---|---|---|---|---|
| SMACS, NIRCam | control | 2,569,937 | +0.052 | 1.017 | 0.12% | 0.968 | 1.04 |
| SMACS, NIRCam | 6 latents + state | 2,569,937 | +0.049 | 1.015 | 0.10% | 0.974 | 1.04 |
| SMACS, NIRCam | everything on | 2,569,937 | −0.019 | 1.016 | 0.11% | 0.968 | 1.09 |
| SMACS, WFC3/IR | control | 456,959 | +0.040 | 0.856 | 0.15% | 0.982 | 1.06 |
| SMACS, WFC3/IR | 6 latents + state | 456,959 | +0.043 | 0.855 | 0.15% | 0.987 | 1.07 |
| SMACS, WFC3/IR | everything on | 456,959 | +0.008 | 0.855 | 0.15% | 0.981 | 1.06 |
| LMC, NIRCam | control | 5,186,877 | +0.025 | 0.893 | 0.13% | 0.972 | 1.96 |
| LMC, NIRCam | 4 latents + state | 5,186,877 | +0.025 | 0.891 | 0.12% | 0.970 | 1.96 |
| LMC, NIRCam | everything on | 5,186,877 | −0.003 | 0.893 | 0.13% | 0.924 | 55 |

Two things to read here. First, the median pull: fits weighted by the pipeline's error sit 0.03 to 0.05 σ below the data on a typical
pixel, on both instruments and both fields; the fit weighted by the model's noise does not (−0.02 to +0.01). That is the sign and
size expected when the weight is a variance computed from each pixel's own value (appendix E.10 and the rule against such weights);
it is consistent with that cause, not a proof (the per-exposure background of a held-out exposure is fitted with the same weights, so
the offset may arise there alone). Second, the last column on the LMC: with its own noise the fit weighted by the model's noise has
$\chi^2/N = 55$ while the bulk is fine (NMAD 0.92): the model's noise has no term for a pixel the model does not know about (an
unflagged cosmic ray, a star it misses), and a few such pixels carry everything. The fit's loss is Huber, which bounds their pull on
the fit; the closed-form rows and columns were not, hence fault 2. Open: whether those pixels should be flagged before the fit, or
the noise model given a term for them.

**Shortcuts and limits of this appendix.** One seed per fit. One 20-arcsecond box per field. Equal time, not equal steps. The
references for "alone" are 200 and 400 minutes, not 12 hours, which favours the joint fits. HST classes come from the control's own
prediction, which favours the control slightly, with the pipeline error rescaled per exposure on blank sky. The size of the state
and its three corrections are not ablated; the number of latents is varied once, on SMACS. The photon-noise constant $\kappa_e$ is
one number per exposure, the median over bright pixels of (pipeline variance − blank-sky variance) / signal, so it inherits the
pipeline's gain. The fix of the rows and columns is active only with the model's noise: with pipeline weights the plain weighted mean
is kept so that earlier scores stay comparable; making the robust solve the rule for every fit is a decision not taken here.

**Where it leaves the model of appendix E.11.** Kept: latent item spectra (no loss against free spectra on either field, a gain on held-out
JWST on the cluster, fewer numbers per item). Not established: the instrument state (closed on the cluster; open on the LMC with no
change of the held-out headline). Not passed: the joint gate on JWST (+0.12 against JWST alone). Promising but unfinished: noise from
the model (removes the offset of the median pull; level on the headline; worse on the faintest class, unexplained). Next, in order of
what each would tell: (1) a second seed of `ctrl` and `lat_state` on SMACS, since every claim above rests on one draw; (2) JWST alone
and HST alone for 12 hours with latents, to put the joint gate at equal time; (3) why F150W carries the joint loss; (4) the faintest
class of the fit weighted by the model's noise; (5) the three LMC observations.

#### Second seed, 26 November

Item (1) above, done. Two of the SMACS fits were run again with seed 1 and nothing else changed (`os4_smacs_ctrl_s1`,
`os4_smacs_lat_state_s1`; launcher `notes/onesky_latent_sky/launch_os4_seed1.sh`): same runner, same splits and so the same held-out
exposures, same source archive as each first seed, 12 hours, one GPU. The seed sets the start of the items, the order of the
mini-batches and the start of the networks. Both ended normally (`done rc=0`, 06:27 and 06:30 UTC): 7,787 and 7,837 steps, peak GPU
memory 4.36 and 5.11 GB, largest blur dilation 1.10 and 1.06, start-up error of the latents 0.055 rms. Scored with
`notes/onesky_latent_sky/work/score_os4_seeds.sh` on the same pixels and with the same pipeline error as above.

**Held-out JWST** (24 exposures, 1,428,568 headline pixels; reduced chi-square $\chi^2/N$ at signal-to-noise 5 and above; intervals 68%
from a bootstrap over the 12 dither groups; differences are paired):

| Fit | Seed 0 | Seed 1 | Seed 1 − seed 0 |
|---|---|---|---|
| control, free spectra | 1.338 [1.26, 1.41] | 1.293 [1.23, 1.35] | −0.045 [−0.066, −0.021] |
| 6 latents + state | 1.223 [1.17, 1.28] | 1.226 [1.17, 1.28] | +0.002 [−0.010, +0.013] |
| latents + state − control, same seed | −0.115 [−0.142, −0.082] | −0.068 [−0.092, −0.042] | |
| latents + state − JWST alone at 400 min (one seed, 1.102) | +0.121 [+0.075, +0.164] | +0.124 [+0.075, +0.168] | |

The same quantity by class of signal-to-noise and by filter (seed 0 / seed 1):

| Fit | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|
| control | 1.18 / 1.18 | 0.97 / 0.97 | 1.01 / 1.01 | 1.13 / 1.13 | 3.97 / 3.63 | 38.6 / 29.0 |
| 6 latents + state | 1.17 / 1.18 | 0.97 / 0.97 | 1.01 / 1.01 | 1.11 / 1.11 | 2.84 / 2.97 | 27.4 / 24.4 |

| Fit | F090W | F150W | F200W | F277W | F356W | F444W |
|---|---|---|---|---|---|---|
| control | 1.35 / 1.24 | 1.48 / 1.40 | 1.41 / 1.33 | 1.23 / 1.28 | 1.14 / 1.15 | 1.10 / 1.13 |
| 6 latents + state | 1.20 / 1.18 | 1.36 / 1.41 | 1.20 / 1.20 | 1.19 / 1.20 | 1.15 / 1.13 | 1.11 / 1.05 |
| JWST alone, 400 min (one seed) | 1.18 | 1.12 | 1.09 | 1.11 | 1.09 | 1.03 |

What it says, with two seeds per fit (two draws give a range, not a spread):

1. **The gain of latents + state over free spectra on held-out JWST is reproduced, and is smaller than first reported.** All four
   pairings of a latent fit with a control are negative (−0.115, −0.113, −0.070, −0.068) and each interval excludes zero. The mean of
   the two same-seed differences is −0.09; the first seed alone gave −0.115.
2. **The control moves more from seed to seed than the fit with latents** (0.045 against 0.002). The whole movement is in the two
   brightest classes; below signal-to-noise 50 the two seeds agree to 0.01 for both fits.
3. **Differences smaller than about 0.05 between two of the six cluster fits on held-out JWST are not established.** That covers the ordering of 6 latents,
   11 latents, latents + state and the noise-weighted fit among themselves (1.223 to 1.257), and most of the gain of the state alone
   over the control (−0.060, against a control that moves by 0.045).
4. **The joint gate is still not passed, and the gap does not depend on the seed**: +0.12 against JWST alone at 400 minutes for both
   seeds. JWST alone has one seed at 400 minutes; at 200 minutes its three seeds span 0.055.
5. **The gain at F150W in the first seed (1.48 to 1.36) is not reproduced** (1.40 against 1.41). The gains at F200W (−0.21, −0.13)
   and F090W (−0.15, −0.06) are. F150W remains the filter where the joint fit loses most against JWST alone.
6. **The state closed again**: at the end of the second seed the kernel field is 0.0006 (per-exposure scale 0.029), the throughput
   0.08%, the displacement zero.

**Held-out HST** (15 WFC3/IR exposures, 36,914 headline pixels, classes from the first-seed control's own prediction, pipeline error
rescaled per exposure on blank sky; $\chi^2/N$ at signal-to-noise 5 and above):

| Fit | Seed 0 | Seed 1 | F105W | F125W | F140W | F160W |
|---|---|---|---|---|---|---|
| control | 5.86 [5.54, 6.21] | 6.78 [6.43, 7.07] | 5.59 / 5.34 | 4.39 / 7.37 | 5.63 / 7.68 | 6.59 / 6.63 |
| 6 latents + state | 5.42 [5.08, 5.74] | 8.15 [7.31, 8.89] | 4.31 / 5.93 | 4.81 / 10.18 | 5.39 / 11.03 | 6.19 / 6.42 |
| HST alone, 200 min (one seed) | 4.78 [3.87, 5.70] | – | 2.73 | 4.01 | 2.42 | 7.95 |

7. **On held-out HST the seed moves the score by more than any difference between fits.** Paired with the first-seed control, the
   second-seed control is +0.92 [+0.47, +1.31] and the second-seed latents + state +2.30 [+1.23, +3.23]. The differences reported
   above between the six cluster fits on HST (5.42 to 6.15) are inside that range, so **the statement that latents + state is better than the
   control on held-out HST (−0.44) is withdrawn**: with the second seed it is worse than both controls. No fit is separated from
   another on HST.
8. **Why the HST headline is this unstable.** The 1,007 pixels of the class 50 to 200 (2.7% of the headline pixels) carry 54 to 60% of
   its chi-square in every fit ($\chi^2/N$ there: 123 / 149 for the control, 107 / 180 for latents + state). On residual images of two
   held-out exposures (`notes/onesky_latent_sky/work/summary/os4_seeds_hst_resid.png`) the misfit is a handful of compact bright
   sources, and it is these that change with the seed, mostly at F125W and F140W, hardly at F160W. Below signal-to-noise 20 the two seeds
   agree to 0.05. Refitting a scale, an offset and a sub-pixel shift per exposure removes little of it (worst exposure: 9.6 to 7.2,
   against 4.6 to 4.1 for the first seed), so it is the shape of those sources at these two filters, not a flux scale or a
   registration error. Not looked at further: which sources, and whether the kernel of these two filters or the spectra of these
   items differ between the seeds, is open.

**Shortcuts of this subsection.** Two seeds, two fits, one field: a range, not a variance. The other seven fits and both LMC fits
still have one seed. The HST classes come from one fit's own prediction. Items (2) to (5) of the list above are unchanged and not
started; item (8) here adds one: why a few compact sources at F125W and F140W are fitted differently from one seed to the next.


### A.13 Checks 0a to 0c on saved outputs, 27 November

These are the three checks of section 11.1 that read saved outputs. **Nothing was fitted.** Two
read-only jobs ran on CANFAR, each a few minutes of one GPU: `check0a_os4_lmc_ctrl` (renders the saved 12-hour fit `os4_lmc_ctrl`
on each of its 232 exposures and keeps residuals and header cards) and `check0b_fits` (reads kernels and item widths from seven
saved fits). Check 0c used the held-out predictions already copied to the workstation. Scripts: `check0a.py`, `check0b.py`,
`check0c.py` in the harness diagnostics (on arc as `check0a_v1.py`, `check0b_v1.py`); analysis, results and the page with plots in
`torchsky/notes/onesky_latent_sky/work/check0/` (`one-sky-checks.html`).

#### 0a. Why three LMC observations do not fit: cosmic-ray hits that two reads cannot flag

*Measured.* The exposures of observations 1, 4 and 104 of programme 1476 were read twice per pixel (readout pattern RAPID, 2 groups,
1 integration, 21.5 s); every other exposure of the fit five times (BRIGHT1, 5 groups, 96.6 s). The times an outside review quoted
from the programme file are confirmed from the headers. Bright pixels are those with data above 50 times their error, as in
appendix A.12. Each was classed by what the saved fit, one sky for all exposures, holds under it: "light" if the model above its
median is at least a third of the data above its median, "no light" if it is under a tenth.

Reduced chi-square $\chi^2/N$ with the pipeline error, median over the exposures of an observation:

| Observation | Readout, time | F277W, all bright pixels | F277W, pixels with no light / bright pixels | F277W, bright pixels with light | F200W, all bright pixels | F200W, no light / bright | F200W, with light |
|---|---|---|---|---|---|---|---|
| 1476, observation 1 | 2 groups, 21.5 s | 1,371 | 28 of 149 | 23 | 1,261 | 26 of 182 | 11 |
| 1476, observation 4 | 2 groups, 21.5 s | 2,167 | 32 of 129 | 17 | 590 | 4 of 38 | 11 |
| 1476, observation 104 | 2 groups, 21.5 s | 593 | 13 of 122 | 21 | 707 | 36 of 234 | 12 |
| 1476, observation 3 | 5 groups, 96.6 s | 30 | 0 of 606 | 30 | 42 | 0 of 1,030 | 42 |
| 1476, observation 6 | 5 groups, 96.6 s | 39 | 0 of 561 | 39 | 36 | 0 of 950 | 36 |
| 1476, observation 103 | 5 groups, 96.6 s | 29 | 0 of 622 | 29 | 34 | 0 of 1,089 | 34 |
| 4447, observation 1 | 5 groups, 96.6 s | 37 | 0 of 422 | 37 | 39 | 0 of 802 | 39 |
| 4447, observation 2 | 5 groups, 96.6 s | 33 | 0 of 552 | 33 | 54 | 0 of 732 | 54 |

- The pixels with no light carry 99% of the bright chi-square of a short exposure, at both filters ($\chi^2/N$ of 7,665 and 5,398 on
  them). Without them the reduced chi-square over all valid pixels of a short exposure goes from 3.07 to 1.15 at F277W and from 1.43
  to 1.05 at F200W.
- They are sharper than light through the optics can be: such a pixel is 36 times the median of its eight neighbours at F277W and
  50 times at F200W, against 3.7 and 2.2 for a bright pixel with light under it.
- No detector pixel is hit twice: 378 such pixels in the 13 short exposures at F277W and 456 in the 17 at F200W, all at different
  places. They are events, not defects; an event is one pixel (median), 24 at most.
- The pipeline flags a jump in 1.0% of the pixels of a deep exposure and in 0.00% of a short one. A jump needs three reads to be
  seen. The loader drops every flagged pixel, so deep exposures arrive clean and short ones do not.

*So:* the three observations are fitted as well as the others, better on the bright pixels that hold light (17 to 23 against 29 to
39 at F277W). The reading of appendix A.12, "the three badly fitted LMC observations do not improve with anything tried", was a
reading of the score, not of the fit: the bright class was chosen on the data, which selects the hits. It was not saturation.

*The stars themselves* (the 40 brightest maxima of the model in every exposure; core: the 3 × 3 pixels at the maximum; wing: 3 to
8 pixels from it; fractional residual: sum of data minus model over sum of the model above its level far from the star, on the
pixels the loader kept; medians over star measurements):

| Filter | Exposures | Star measurements | Core pixels kept | Fractional residual, core | Fractional residual, wing | $\chi^2/N$, core | $\chi^2/N$, wing |
|---|---|---|---|---|---|---|---|
| F090W | short | 377 | 90% | +8.8% | −4.9% | 53.6 | 1.4 |
| F150W | short | 452 | 93% | +0.6% | −1.3% | 8.3 | 1.8 |
| F150W | deep | 1,109 | 58% | +2.6% | −4.2% | 30.2 | 17.2 |
| F200W | short | 409 | 93% | +0.6% | −2.0% | 4.9 | 1.6 |
| F200W | deep | 1,145 | 81% | +1.0% | −0.7% | 15.5 | 14.2 |
| F277W | short | 514 | 91% | −2.4% | +2.3% | 5.7 | 0.9 |
| F277W | deep | 1,074 | 68% | −1.1% | +0.1% | 34.6 | 3.6 |
| F356W | short | 475 | 93% | −1.6% | +4.1% | 2.4 | 0.9 |
| F356W | deep | 1,111 | 84% | −1.0% | +0.6% | 17.1 | 3.3 |
| F444W | short | 434 | 93% | +0.7% | +3.6% | 1.4 | 0.9 |
| F444W | deep | 495 | 88% | −0.0% | +0.9% | 6.6 | 2.1 |

- Short exposures are the only view of the brightest cores: for the brightest third of the stars, deep exposures keep 5% of the
  core pixels at F150W and 48% at F277W (flagged as saturated or as jumps), short ones 100% and 98%.
- F090W has short exposures only, and there the data are sharper than the model (+8.8% in the core, −4.9% in the wing): the floor
  of check 0b, seen in the data.

*What it says about the target.* Saturation and ramps did not fail here. Two other things did. The score: a bright class has to be
chosen on the model, never on the data. And the distribution of the data: an exposure read twice carries hits that no pipeline
can flag, not even from the raw reads, since one difference of two reads cannot tell a hit from light; only the other exposures of
the same sky can. The rare-event term of (F7) and the surprise map are therefore needed before any field that mixes such
exposures.

*Shortcuts and limits.* Whole cuts were kept at two of the six filters; the other four have the star stamps only. The residuals are
those of exposures the fit saw, with a loss that already caps outliers (which is why the fit itself was not harmed). A star's level
far from it holds its neighbours in this crowded field. The held-out scores of the LMC held the same hits: they are scored again
just below.

#### 0a, continued: the held-out LMC scores with the hits set apart

Read from the saved predictions; nothing fitted
(`notes/onesky_latent_sky/work/check0/rescore_lmc.py`, results `a/rescore_lmc.json`). The score is that of appendix A.12: reduced
chi-square $\chi^2/N$ with the protocol's error, on the pixels common to every method, classes by the official mosaic's
signal-to-noise, headline = 5 and above, 68% intervals from a bootstrap over dither groups.

*The rule.* A pixel of a held-out exposure is set apart as a hit when the data stand more than 20 errors above their median and
the official mosaic's prediction, above its median, is under a tenth of that. The rule uses the data and the official mosaic
only (the mosaic is made with outlier rejection across exposures), never a fit that is scored: the same pixels leave every method.

*Measured.* **18 of the 20 held-out exposures of the LMC split were read twice**; two were read five times. Hits per exposure: 62
(median) in the first, 0 in the second. In the headline class 559 pixels of 1,945,301 (0.03%) are hits, and they held 42% of the
chi-square of the 12-hour control (43% for latents + state, 20% for the official mosaic).

| Held-out exposures | Pixels | Official mosaic | Control, 200 min | Control, 12 h | 4 latents + state, 12 h | The same, weighted by the model's noise |
|---|---|---|---|---|---|---|
| all 20, as scored in A.12 | 1,945,301 | 4.678 [3.82, 5.97] | 2.396 [2.18, 2.71] | 2.186 [2.02, 2.42] | 2.165 [2.00, 2.39] | 2.195 [2.01, 2.44] |
| **all 20, hits set apart** | 1,944,742 | 3.756 [2.88, 5.03] | 1.475 [1.31, 1.74] | **1.264 [1.17, 1.42]** | **1.243 [1.15, 1.39]** | **1.273 [1.16, 1.45]** |
| the 18 read twice, hits set apart | 1,846,737 | 2.638 [2.34, 3.12] | 1.382 [1.24, 1.61] | 1.200 [1.12, 1.33] | 1.214 [1.12, 1.36] | 1.248 [1.14, 1.43] |
| the 2 read five times (too few for an interval) | 98,005 | 24.826 | 3.229 | 2.486 | 1.792 | 1.742 |

$\chi^2/N$ per class of the official mosaic's signal-to-noise, all 20 exposures, as scored in A.12 → with the hits set apart:

| Class | Pixels | Hits | Control, 12 h | 4 latents + state, 12 h | The same, weighted by the model's noise | Official mosaic |
|---|---|---|---|---|---|---|
| under 1 | 1,066,679 | 334 | 1.963 → 1.008 | 1.961 → 1.005 | 2.373 → 1.417 | 2.177 → 1.220 |
| 1 to 5 | 1,251,912 | 384 | 1.817 → 0.947 | 1.815 → 0.945 | 1.903 → 1.034 | 1.991 → 1.122 |
| 5 to 20 | 1,574,080 | 452 | 1.919 → 1.019 | 1.917 → 1.017 | 1.946 → 1.045 | 2.143 → 1.243 |
| 20 to 50 | 242,197 | 84 | 2.405 → 1.220 | 2.400 → 1.215 | 2.441 → 1.256 | 3.664 → 2.479 |
| 50 to 200 | 112,759 | 20 | 3.212 → 2.841 | 3.305 → 2.934 | 3.425 → 3.054 | 15.018 → 14.648 |
| over 200 | 16,265 | 3 | 17.651 → 14.726 | 14.766 → 11.843 | 14.163 → 11.231 | 193.423 → 190.480 |

- **The LMC headline of the 12-hour fits is 1.24 to 1.27, not 2.17 to 2.20**, and the official mosaic's is 3.76, not 4.68. Blank
  sky scores 1.01 with the pipeline's weights.
- **Differences between fits do not change,** since the same pixels leave every fit: latents + state minus control
  $-0.021\ [-0.055, +0.008]$; control at 200 minutes minus control at 12 hours $+0.210\ [+0.138, +0.318]$; weighted by the model's
  noise minus control $+0.009\ [-0.037, +0.057]$.
- The fit weighted by the model's noise is still worse in blank sky (1.417 against 1.008), so item 4 of the list of appendix A.12
  stands with other numbers.
- The bright classes barely move (over 200: 17.7 to 14.7 for the control): there the misfit is the fit's own, at the cores of
  bright stars.
- *How much the rule matters.* Headline of the 12-hour control for other thresholds on the data (errors above the median): 50:
  1.480; 20: 1.264; 10: 1.241; 5: 1.236. With the mosaic's share at a third and the threshold at 20: 1.257. From 20 down it moves
  by 0.03.
- On the two exposures read five times, latents + state scores 1.79 and the fit weighted by the model's noise 1.74, against 2.49
  for the control. Two exposures: not a result.

*Shortcuts and limits.* The rule sets apart pixels where the official mosaic is far under the data, which favours that method a
little. A hit on top of a star as bright as itself is not caught. The threshold of 20 is chosen by hand; its effect is shown. The
cluster field (SMACS) was not scored again: the headers of its exposures were not read.

#### 0b. The floor on sizes: with it, the kernel is a deconvolution

*Measured,* from seven saved fits: the mean kernel of each filter on a grid of 2 mas out to 0.4 arcsec, and the widths of the
60,000 items. The floor of every fit but one is 16.0 mas (a Gaussian of that width is 37.7 mas wide at half maximum; section 2.12
said 16.4). Width of a kernel: full width at half maximum of its mean profile about the peak [mas].

Star field (LMC), 12-hour fit: 69.5% of the 600 items with the most light are within 5% of the floor on both axes.

| Filter | Official kernel | Fitted kernel | Fitted kernel convolved with the floor | Ratio of the last to the official |
|---|---|---|---|---|
| F090W | 43.5 | 9.2 | 44.0 | 1.01 |
| F150W | 56.9 | 37.1 | 54.9 | 0.97 |
| F200W | 71.6 | 56.0 | 71.9 | 1.00 |
| F277W | 110.8 | 81.3 | 107.2 | 0.97 |
| F356W | 133.8 | 90.5 | 127.7 | 0.95 |
| F444W | 159.0 | 114.6 | 154.8 | 0.97 |

Cluster field (SMACS): width of the fitted kernel [mas], and in brackets the ratio of (fitted convolved with the floor) to official:

| Fit | Bright items at the floor | Median widths of the 600 brightest items [mas] | F090W | F150W | F200W | F277W | F356W | F444W |
|---|---|---|---|---|---|---|---|---|
| 12 hours, seed 0 | 6.7% | 168 × 183 | 9.0 (1.21) | 9.8 (0.99) | 12.1 (0.86) | 36.5 (0.84) | 72.7 (0.92) | 66.7 (0.97) |
| 12 hours, seed 1 | 5.5% | 180 × 186 | 14.3 (1.37) | 9.7 (1.01) | 9.9 (0.85) | 27.1 (0.78) | 48.2 (0.80) | 14.1 (0.99) |
| 400 minutes, kernel started from the official one | 3.5% | 107 × 108 | 20.2 (1.16) | 27.3 (0.94) | 43.4 (0.93) | 74.4 (0.91) | 92.1 (0.92) | 131.3 (1.04) |
| 400 minutes, kernel not started from it | 1.0% | 123 × 126 | 10.7 (1.18) | 10.9 (0.93) | 11.4 (0.79) | 17.6 (0.87) | 47.9 (0.86) | 108.5 (0.89) |
| 200 minutes, floor halved to 8 mas | 0.0% | 90 × 93 | 17.6 (0.95) | 20.1 (0.79) | 22.4 (0.71) | 84.9 (0.88) | 88.4 (0.75) | 93.5 (0.72) |

- On stars the hypothesis of the outside review holds exactly: the kernel the fit holds is the official one deconvolved by the
  floor, to 0% to 5% in width, in all six filters. At F090W it is a spike 9 mas wide.
- On the cluster field little light is point-like. Nothing pins the split of the common blur between sky and kernel: few bright
  items sit at the floor, the kernel's core is sharper than the floor asks for, and two seeds of one fit disagree (F444W: 66.7
  and 14.1 mas; F356W: 72.7 and 48.2). With the floor halved, no bright item moves to the new floor.
- The floor itself, 37.7 mas, is not what makes compact sources 0.10 arcsec wide (appendix E.7). The widths of those sources were
  not measured again.

*What it says about the target.* Exact points with a stated convention for the common blur are a requirement if a kernel is to be
the instrument's kernel and a size a size; section 2.10 takes that route. For prediction alone they are not: on the star field the
product of the two is right, except at F090W, where the data are sharper than the model (check 0a).

*Shortcuts and limits.* The kernel is the mean one of a filter (no exposure, no position on the detector), normalised inside
0.4 arcsec. A narrow spike on a broad body has a small width at half maximum; the radius that holds half of the light moves much
less (F090W on the star field: 41 mas official, 16 fitted, 31 fitted with the floor). It is assumed that the renderer combines an
item's width and the kernel by convolution with a Gaussian; this was not read in the code. HST filters are not compared.

#### 0c. The compact sources of held-out HST exposures: a star moves

*Measured,* on the 15 held-out WFC3/IR exposures of four saved fits (control and six latents + state, two seeds each): 181 stamps
of 9 × 9 pixels around the bright maxima of the model, which hold 26% of an exposure's chi-square (median). In each stamp the
residual was projected, by weighted least squares, on three patterns built from the model: a scale, a shift, a change of width.

Share of the stamps' chi-square that one pattern removes when fitted alone (sum over the 181 stamps):

| Fit | $\chi^2/N$ in the stamps | Scale alone | Shift alone | Width alone | All three |
|---|---|---|---|---|---|
| control, seed 0 | 9.7 | 12% | 33% | 6% | 50% |
| control, seed 1 | 11.3 | 11% | 35% | 8% | 50% |
| latents + state, seed 0 | 8.9 | 6% | 33% | 5% | 45% |
| latents + state, seed 1 | 13.5 | 17% | 37% | 8% | 57% |

The HST exposures of this field were taken from 2017.3 to 2026.6 (dates from the split file); the JWST exposures are all from
2022.4. Three explanations of the shifts, control fit, seed 0, root-mean-square shift [mas] before and after (after is scaled for
the numbers fitted; the measurement error of one shift is 1.7 mas):

| Explanation | Before | After | Verdict |
|---|---|---|---|
| Where the source falls inside a pixel | – | correlation of the shift with the pixel phase at most 0.12 | no |
| A rotation, scale or shear of each held-out exposure (six numbers per exposure) | 11.5 | 12.4 | no |
| A place and a steady motion per source (four numbers per source) | 11.6 | 6.5 | yes: two thirds of the variance |

- **Source 1, compact, moves by 4.9 ± 0.35 mas per year** against the model's frame (14 standard errors), and source 2, 2.9 arcsec
  away, by 5.7 ± 0.31. One filter alone shows it: 5.6 mas per year in F105W from 2017.3 to 2022.8 and 5.9 in F160W from 2017.5 to 2026.6.
  Over the 9.3 years that is 45 mas, a third of a WFC3/IR pixel. The two hold 53% of the stamps' chi-square.
- The other eleven sources move by 0.5 to 1.5 mas per year, the extended ones with a common part of about (−0.5, −0.8): each
  held-out exposure is placed by a translation solved on its own pixels, which the brightest sources dominate, so the distant
  light appears to drift the other way.
- The brightest source (32% of the stamps' chi-square) moves by 1.1 mas per year only. Its flux is 2% to 13% below the model,
  differently by filter and by date. **Not explained.**
- Between two seeds of one model, the model changes inside the stamps by 3.9 per pixel (squared, in units of the error); a shift
  holds 32% of that change, a scale 21%, a width 10%.

*So,* to the question "which of motion, kernel and colour": motion, for half of the residual of the bright sources; not the
kernel; colour or flux for the brightest source, unexplained. A fit that cannot move a moving source settles on a compromise that
differs from seed to seed, which is what made the held-out HST score move by 0.9 to 2.7.

*What it says about the target.* (F2), motion as part of the place, is needed as soon as exposures span years. And the frame must
not follow the brightest sources: section 2.10 takes the bulk of the light as still.

*Shortcuts and limits.* One field, 15 exposures, 13 sources with enough dates. The patterns are first order and not independent on
a stamp; half of the stamps' chi-square is none of the three. Sources are matched between exposures by a linear map fitted to the
maxima (WFC3/IR pixels are not square). Source 2 is extended and moves like source 1; why is not known.

---

## Appendix D. The competing recipe as implemented

Settings read from the authors' configuration (`configs/train_sdss_cosmos_full84_paper.yaml` and the modules it drives) and used unchanged:

| Element | Setting |
|---|---|
| Component | centre, two log-sigmas, one angle, flux = softplus (start −4), 32 spectral weights through softplus, one shift in log wavelength (start 0, no bound) |
| Dictionary | 32 templates × 96 knots uniform in log wavelength over the union of the bandpasses, softplus, end knots pinned to their neighbours, linear in wavelength between knots, zero outside; start: exponential slopes from −2 to 2 |
| Point-spread function | signed Gaussian mixture fitted by Adam (step 0.025, cosine to 10%, 3,500 steps, three seeds) with weights by constrained ridge least squares; offsets up to 10 and sigmas 0.25 to 5 native pixels; the stamp holds the pixel response, so the model is evaluated at pixel centres |
| Pairs | a pixel and a component interact when within 18 native pixels plus 8 sigma |
| Loss | Gaussian, variance from the current model held in the gradient, data variance beyond 10 sigma; no prior of any kind |
| Sampling | 10,000 pixels per step; exposure in proportion to its pixels, pixel in proportion to its clipped significance with a 5% uniform share; exact reweighting |
| Optimiser | Adam (0.9, 0.999, 1e-8), only the components touched in a step are updated; steps: position 0.1 native pixel decaying to 1% by step 30,000, log-sigma 5e-3, angle 1e-3, flux 5e-2, spectral weights 2.5e-3, shift 1.25e-4, dictionary 2.5e-3 with gradient clip 1 |
| Population | every 100 steps from step 600: components whose mean position gradient exceeds a threshold (frozen at the 70th percentile of the first event) are cloned if smaller than 3 point-spread-function widths, else split in two (sigmas ÷ 1.6, flux halved); growth stops at step 15,000; numerically dead components removed |
| Start | peaks of the background-subtracted exposures (7 × 7 local maxima, merged within 3 pixels), components of 1, 2, 4, 8 pixels on each |
| Length | 11 passes over the fitted pixels |

Adapted, because their code has no counterpart for our data: one mixture per (detector, filter) with 40 terms, fitted to the official JWST
model (STPSF, with pixel response, mean over the band); the variance model $\mathrm{var}(\mu)=\mathrm{ERR}^2+a_e(\mu-d)$ with $a_e$ the
slope of the pipeline's variance against the data in exposure $e$ (theirs needs a gain and a read noise); the background is the exposure's
median in the box; 60,000 starting components and a cap of 120,000 (theirs: 100,000 and 10 million for 2 square degrees; the cap bounds the
cost, since every pixel interacts with every component within 0.6 to 1.1 arcsec); band averages by a 64-node quadrature. Each adaptation is
either neutral or in their favour, except the cap, which is reported with the result.

## Appendix B. Where things are

| What | Where |
|---|---|
| Baseline code | `torchsky/src/torchsky/map/exposure_fit/` (step 1 behind the private setting `direct_compact`) |
| Tests | `torchsky/tests/test_exposure_fit_*.py` |
| Frozen prototype and its reports | `torchsky-harness/campaigns/continuous_sky/` (`fieldop_min/`, `*.md`, `docs/`) |
| Real-data runner for the library | `torchsky-harness/campaigns/continuous_sky/onesky_v3/` |
| Protocol, splits, masks, scorer | CANFAR `/arc/projects/ots/adass2026/protocol/v1/` |
| Runs | CANFAR `/arc/projects/ots/adass2026/fieldop/` (prototype) and `/arc/projects/ots/adass2026/onesky_v3/` (library) |
| Earlier versions (1 to 6) | not in this repository; what they established is in sections 2.0, 2.16 and 13.1 and in the appendices, and the rest of what they held in appendix F |
| The additions of 26 November | section 2.2 (a width in stretch and a depth of dust per atom; the count of latents); `count_latents_for_curved_families.py` (the calculation) |
| The rework for the aim (26 November) | sections 2.16 and 2.17 (the measurement of record); `check_third_review.py` (the calculations) |
| Version 6 (27 November): general instruments, plain notation, no set scales | section 2; `check_general_formulation.py` (the calculations) |
| Version 6, later on 27 November: catalogue free, polarisation, linearity and additivity | sections 2.0, 2.2, 2.3, 2.10 and 2.16; `check_polarisation_and_noise.py` (the calculations) |
| The fourth outside review of 27 November, and its corrections | section 2.16 (the table of verdicts) and section 2.17; `check_fourth_review.py` (the calculations) |
| Version 7 (27 November): the cold re-verification and the fifth outside review | sections 2.0, 2.6, 2.17 and 2.16 (the table of verdicts); `check_cold_reverify.py`, `check_outside_review_27nov.py` and `check_version7.py` (the calculations) |
| Checks 0a to 0c on saved outputs (27 November) | appendix A.13; harness `onesky_v3/diagnostics/check0a.py`, `check0b.py`, `check0c.py`; CANFAR `/arc/projects/ots/adass2026/onesky_v3/check0a_os4_lmc_ctrl/` and `check0b_fits/` |
| The `check_*.py` and `count_*.py` calculations | [`calculations/`](calculations/). Nine need numpy and scipy only. `check_crowded_births.py` also needs the solver beside it, and `check_bridge_v4s1.py` and `check_varfix.py` need the scored pixels of the jobs they name |
| SPHEREx file notes of 23 November | [`spherex_data_notes.md`](spherex_data_notes.md) |
| Working notes of 24 to 30 November | not in this repository; what they add is in appendix F.6 and F.7 |

## Appendix C. Notation

*This table is the notation of appendix E and of sections 3 to 7. The symbols of section 2 are defined in its own tables.*

| Symbol | Meaning |
|---|---|
| $e$, $c$, $\boldsymbol\xi$ | exposure; a channel of it; a pixel of it |
| $\boldsymbol\theta$, $\lambda$ | sky position on the tangent plane (arcsec; X west, Y north); wavelength |
| $\nu$ | the sky: a non-negative measure over position and log wavelength |
| $a_n,\boldsymbol x_n,\Sigma_n,\sigma_n$ | flux, position, covariance and spectrum of item $n$ |
| $T_k$, $w_{nk}$, $\zeta_n$ | shared spectral templates; an item's weights; its shift in log wavelength |
| $k_e$, $K_e(\boldsymbol u;\Sigma)$ | kernel of exposure $e$; the kernel convolved with a Gaussian of covariance $\Sigma$ |
| $\Omega_e$, $A_e$, $B_e$ | geometry, throughput, additive background of exposure $e$ |
| $\Lambda_e(c)$ | expected signal of channel $c$: linear in the sky (equation G1) |
| $q_e$, $D_e$ | distribution of the data given the expected signal; the detector part of it |
| $\sigma^{\mathrm{pipe}}$, $\nu_{d,f}$, $f_c$ | pipeline error; learned noise scale per detector and filter; learned fractional floor |
| headline | held-out $\chi^2/N$ over pixels with mosaic signal-to-noise of 5 or more |

---

## Appendix E. The formulation of 22 to 24 November 2026: what every fit to date used

This appendix is section 2 of this document as it stood until 26 November 2026, unchanged except for its numbering (section
2.N is now E.N) and its cross-references. It is kept because every fit of appendix A used it, in the restricted form of E.11,
and because parts of it still stand and are cited from section 2: the noise ladder (E.5), catalogues as anchors (E.9) and
the table of restrictions (E.7). Where it differs from section 2, section 2 is the formulation in force. Its equations keep
their tags: (1) to (7), (R1), (I1) to (I4), (L1) to (L3).

### E.0 What is exact, what is learned, and what is only a restriction

The formulation is built so that every approximation made today is a *restriction of a general object to a subset*, never a different
model. When the data grow to billions and trillions of pixels, to more instruments, a wider wavelength range, finer resolution and many
epochs, a restriction is dropped by widening the subset, and nothing else changes. This section states the general objects; appendix E.7
lists every restriction in force and what dropping it takes.

Three statements are exact for incoherent light and hold for every instrument in scope.

1. **The sky is a non-negative measure** $\nu$ over photon space $\omega=(\boldsymbol\theta,\ln\lambda,t)$: direction, wavelength and
   time. (Polarisation adds a fourth coordinate; out of scope.)
2. **Optics and atmosphere are linear in intensity.** Each photon at $\omega$ lands in channel $c$ of exposure $e$ with a probability
   $P_e(c\mid\omega)$, independently of the others. Thinning and displacing a Poisson process gives a Poisson process, so the photo-electrons
   generated in the channels of an exposure are Poisson with rate

    $$
    \Lambda_e(c) \;=\; \int P_e(c\mid\omega)\,\big[\nu+\nu^{\mathrm{fg}}_e\big](d\omega) \;+\; \delta_e(c), \tag{G1}
    $$

   where $\delta_e$ is charge that never was light (dark current). This is the only place the sky enters, and it enters **linearly**.
3. **The recorded numbers are a random function of those counts**: $N_e\sim\mathrm{Poisson}(\Lambda_e)$, then $d_e\sim D_e(\cdot\mid N_e,\text{state})$, where $D_e$ is
   the detector and its electronics (charge diffusion, non-linearity, saturation, persistence, read-out, cosmic-ray hits, sampling up the
   ramp, quantisation).

The model of an exposure is therefore a probability distribution of its data,

$$
p\big(d_e\mid\nu,\text{instrument}\big) \;=\; \int D_e(d_e\mid N)\,\mathrm{Poisson}(N\mid\Lambda_e)\,dN \;\equiv\; q_e\big(d_e\mid\Lambda_e\big), \tag{G2}
$$

and the fit maximises $\sum_e\ln q_e(d_e\mid\Lambda_e)$ on training exposures and is judged by the same quantity on held-out ones. Three
families are then chosen, and everything in this document is such a choice:

| Object | What it is | Learned? |
|---|---|---|
| $\nu$ | the sky | yes: appendix E.2 |
| $P_e$ | optics, atmosphere, geometry, throughput: how light reaches a channel | yes: appendix E.1 and E.3 |
| $q_e$ | detector and noise: the distribution of the data given the expected signal | yes: appendix E.5 |

Two consequences shape the rest.

- **"Noise" is not a term added to a prediction.** It is $q_e$. Writing $d=\mu+n$ with Gaussian $n$ is the second-order summary of (G2),
  valid when counts are large and the detector is linear. It is a restriction like the others (appendix E.5).
- **Linearity of (G1) is what makes scale possible.** Contributions of items add, so a sky splits into tiles, sums over exposures can be
  computed where the exposures are, and with the instrument held the fit of the fluxes is convex for any $q_e$ that is log-concave in
  $\Lambda$. Detector non-linearity must therefore live in $q_e$, never in $\Lambda_e$.

### E.1 Photons, channels and the rule

Let $\omega = (\boldsymbol\theta, \ln\lambda)$ be a point of photon space: a direction on the sky and a log wavelength (time is added in the
same way when variability matters; the sky is static in this version). The sky is a non-negative measure $\nu$ on photon space: an amount of
light per unit solid angle and per unit log wavelength.

A **channel** $c$ of exposure $e$ is whatever one number of the data refers to: a detector pixel, a spectral bin of a fibre, a pixel of a
dispersed image, or a single detected photon. The **rule** $P_e(c\mid\omega)$ is the expected response of channel $c$ to a unit of light at
$\omega$. The expected datum is

$$
\mu_e(c) \;=\; \int P_e(c\mid\omega)\,\big[\nu + \nu^{\mathrm{fg}}_e\big](d\omega) \;+\; \beta_e(c) . \tag{1}
$$

- $\nu^{\mathrm{fg}}_e$ is foreground light of that exposure: light that is not fixed on the celestial sphere (zodiacal light, airglow, stray
  light). It passes through the same optics as the sky.
- $\beta_e$ is what does not pass through the optics: detector offsets, dark current, read-out stripes.

The rule factorises into three parts that are learned separately because they are constrained by different things:

$$
P_e(c\mid\boldsymbol\theta,\ln\lambda) \;=\; \underbrace{A_e(c,\lambda)}_{\text{throughput}}\;
\underbrace{k_e\big(\boldsymbol\theta-\Omega_e(c,\lambda);\ c,\lambda\big)}_{\text{kernel, unit integral}} , \tag{2}
$$

with $\Omega_e(c,\lambda)$ the **geometry**: where on the sky, and for a spectrograph at which wavelength, channel $c$ looks. The total of
the rule is the throughput, its mean is the geometry, its shape is the kernel.

*Why this form.* It is the form X-ray astronomy already uses (effective area, redistribution, point-spread function), extended to every
instrument. It makes "pixel" a special case, so photon lists and spectra need no separate theory. It makes the three parts of the instrument
the three moments of one object, which is what lets section 4 enumerate every degeneracy from a single rule.

### E.2 The sky: positive items in position, size and wavelength

$$
\nu(d\boldsymbol\theta, d\ln\lambda) \;=\; \sum_{n=1}^{N} a_n\; G\big(\boldsymbol\theta-\boldsymbol x_n;\ \Sigma_n\big)\; \sigma_n(\ln\lambda)\;d\boldsymbol\theta\,d\ln\lambda ,
\qquad a_n \ge 0 . \tag{3}
$$

Each item is a two-dimensional Gaussian with its own continuous position $\boldsymbol x_n$ and its own covariance $\Sigma_n$ (two widths and
an angle), carrying a non-negative spectrum $\sigma_n$. An item is not a source: a galaxy is many items, a star is one item at the smallest
allowed size, and the model has no notion of an object, no detection step and no catalogue.

**The spectrum of an item** (designed; today's code is a special case):

$$
\sigma_n(\ln\lambda) \;=\; \sum_{k=1}^{K} w_{nk}\; T_k\big(\ln\lambda - \zeta_n\big), \qquad w_{nk}\ge0,\quad T_k \ge 0 . \tag{4}
$$

$T_k$ are $K$ templates shared by the whole sky and learned from the data. $\zeta_n$ is a shift in log wavelength for item $n$. When
$\zeta_n=\ln(1+z_n)$ the templates live in the rest frame, and an item is: a position, a shape, a shift and a few weights.

*Today's code* (measured to work, appendix A.3): $T_k$ are 12 fixed Gaussian bumps uniform in $\ln\lambda$ that sum to one, $\zeta_n=0$,
and the twelve weights per item are free and positive.

**Why Gaussian items with continuous size.** Tested, appendix A.2 and A.3:

- against a pixel grid, a hash-grid neural field and items with a learned profile, on a synthetic image with structure over three decades
  of scale, items with a continuous size were better than a fixed grid by a factor of 3 on noisy data (*measured*, one sky, one noise draw);
- on real JWST exposures a grid sky fitted with a free kernel put 2.3 to 3.4 times too much flux in the sky, compensated by kernel wings
  that traded against the background; 60,000 positive items gave fluxes within 2% of the official mosaic and a kernel whose core widens
  with wavelength as diffraction requires (*measured*, SMACS, 14 to 16 Nov). The form of the sky fixed a degeneracy that the grid left open;
- items pin one position per source at every wavelength, which is what lets registration between filters and instruments be learned without
  a catalogue;
- a learned per-item profile lost to plain Gaussians by a factor of 2 to 10 at equal size (*measured*, with a caveat that its renderer had a
  defect; one fair retest is possible).

**Why positive.** Positivity is the only regulariser that is certainly true of the sky. It bounds the solution without choosing a scale or a
smoothness, and for positive measures super-resolution needs no separation condition (Schiebinger, Robeva & Recht 2018, from memory).
Its cost: a non-negative fit follows noise in one direction only, so empty sky is biased upward (*measured*: about 1.5 standard deviations
in the baseline, appendix A.5), and a sharp hole in smooth light must be built from the items around it.

**Declared approximations of the sky.**

| Approximation | Consequence | How to remove it |
|---|---|---|
| An item has one shape at every wavelength | A source whose shape changes with wavelength inside one item's footprint is misrepresented. *Measured:* compact sources come out about 0.10 arcsec wide in all six NIRCam filters, 0.40 of the mosaic's width at F444W; predictive support only | Items local in wavelength (equation 3 with a Gaussian in $\ln\lambda$ per item, as in version 1), or two populations with their own shapes (the GalaxyGS ablation: shared geometry for stars and dust was its worst variant) |
| A smallest item size (the floor) is declared | Sets the finest scale the sky can hold; it is the statement about resolution | The floor is a parameter of the fit, lowered until held-out prediction stops improving |
| The number of items is fixed and they are seeded blind | Wasteful in empty sky, possibly too few in crowded fields | Growth and pruning (section 7.4) |
| The sky is static | Variable and moving sources leave residuals | Items with an extent in time |

### E.3 The instrument

**Geometry.** The header solution of the exposure, then a small learned correction:

$$
\Omega_e(\boldsymbol\xi) \;=\; (I+M_e)\big[\boldsymbol\theta^{\mathrm{hdr}}_e(\boldsymbol\xi)-\boldsymbol c_e\big]+\boldsymbol c_e+\boldsymbol t_e . \tag{5}
$$

Six numbers per exposure. For a second telescope the translation starts from a cross-correlation against the starting sky; no catalogue is
used (*measured*: 74 of 74 HST exposures registered within 15 milliarcseconds of the archive's Gaia-aligned solution). *Approximation:* no
distortion beyond the header; a learned distortion field was pruned by the data on 20-arcsecond boxes and must be re-tested at detector size.

**Kernel.** One network for every instrument, filter and exposure:

$$
k_e(\boldsymbol u) \;=\; \frac{\exp \ell_\vartheta\big(R_e^{\mathsf T}\boldsymbol u;\ h_e\big)}{Z_e},\qquad
h_e \;=\; \bar h\big(\lambda_{\mathrm{pivot}},\ T_f,\ \text{instrument}\big) + \tau_k\,\boldsymbol z_e ,\quad \boldsymbol z_e\sim\mathcal N(0,I) . \tag{6}
$$

$\ell_\vartheta$ is a small network of the offset in the detector frame, in a log-polar encoding (sharp core and long wings at uniform
relative resolution), modulated by a 16-number code. The code is a smooth function of the filter's transmission curve and of the instrument,
plus a per-exposure random effect whose scale $\tau_k$ is itself learned. The kernel is the *effective* kernel: optics, pixel response,
jitter and charge diffusion in one function, with no separate pixel integration.

*Why a network and not a basis.* Tested (appendix A.2): a kernel made of positive Gaussians misses the accuracy target and captures about
half of the diffraction-spike signal; signed Gaussians reach it. A free-form field needs no such choice and its positivity is exact. The
competing paper represents a ground point-spread function with 40 signed Gaussians; for a diffraction-limited space telescope the count
would be much larger.

*Approximations (all removable, all pruned by the data on small boxes):* the kernel is the same everywhere on a detector, at every epoch,
and at every wavelength inside one filter. The last one means the kernel does not depend on the colour of the source within a band.

**Throughput.** $\ln A_e(\lambda)=\ln T_f(\lambda)+\bar\gamma(\lambda, T_f,\text{instrument})+\tau_g u_e - m(\lambda)$: the published
curve, a smooth learned correction, a per-exposure gain with a learned scale, and the convention term of section 4.

**Background and detector terms.** Six Legendre terms per exposure in detector coordinates, plus row and column stripes for instruments that
declare them. *Approximation:* this is $\nu^{\mathrm{fg}}_e+\beta_e$ lumped into one smooth additive term that does not pass through the
throughput; a foreground through the response, which would tie the flat field to the background, is designed and not built.

**Noise.** $\sigma^2=(\nu_{d,f}\,\sigma^{\mathrm{pipe}})^2+(f_c\,\mu)^2$: the pipeline's error rescaled per detector and filter within a factor
of 2, and a fractional floor of at most 20% that is read as an indicator of misfit (4% to 10% on SMACS), not as physics.

### E.4 One datum

Putting (1) to (6) together for an imaging pixel $\boldsymbol\xi$, with the kernel constant across the band:

$$
\mu_e(\boldsymbol\xi) \;=\; \sum_{n} a_n\,\bar\sigma_{n,e}\; K_e\big(\boldsymbol x_n-\Omega_e(\boldsymbol\xi);\ \Sigma_n\big) + B_e(\boldsymbol\xi),
\qquad K_e(\boldsymbol u;\Sigma) \;=\; \big(k_e * G_\Sigma\big)(\boldsymbol u), \tag{7}
$$

$$
\bar\sigma_{n,e} \;=\; \int A_e(\lambda)\,\sigma_n(\ln\lambda)\,d\ln\lambda \;\approx\; \frac{1}{Q}\sum_{q=1}^{Q} e^{\gamma_e(\lambda_q)}\,\sigma_n(\ln\lambda_q) .
$$

$K_e(\boldsymbol u;\Sigma)$ is the kernel with **size as a coordinate**: the response of the instrument to a Gaussian of covariance $\Sigma$
at offset $\boldsymbol u$. Equation (7) has no grid in it. A pixel and an item meet at their exact offset; an instrument with coarse pixels
or a wide kernel is insensitive to the fine items individually and can read them merged (section 6).

The wavelength integral uses $Q=5$ nodes at equal quantiles of the filter curve. *Approximation:* accurate for spectra that are smooth
across the band; a line inside a band is seen only as its integral.

**A spectrograph** is the same equation with a different channel. For a fibre or a shutter, the kernel is the aperture convolved with the
seeing and the channel is narrow in wavelength (a line-spread function instead of a filter). For a slitless spectrograph, $\Omega_e$ depends
on wavelength: the geometry maps (direction, wavelength) to a detector position along a trace. None of this is built (section 11, step 3).

**A photon list** uses the Poisson likelihood of events, $-\ln L=\sum_n a_n E_e(n)-\sum_{i}\ln\mu_e(c_i)$, where the exposure of an item
$E_e(n)$ is closed-form. Designed, out of the first scope.

### E.5 Noise is a distribution, and it is learned

The general object is $q_e(d\mid\Lambda,\text{context})$: any proper conditional density of the data of an exposure given its expected
signal, possibly with correlations between pixels and reads. Each line below contains the one above it as a special case.

| Level | Form of $q_e$ | What it adds | State |
|---|---|---|---|
| N0 | independent Gaussian, variance = the pipeline's | — | the usual assumption |
| N1 | Gaussian with $\sigma^2=(\nu_{d,f}\sigma^{\mathrm{pipe}})^2+(f_c\Lambda)^2$, Huber tails at 3 | a learned scale per detector and filter, a learned floor | **today's code** |
| N2 | variance from the model, $\sigma^2=\sigma_r^2+\Lambda/g$, held fixed in the gradient | no flux bias from data-based errors | the competing paper; designed here |
| N3 | a learned tail: Student or a positive-only outlier component whose scale does not grow with the signal | cosmic rays and bad pixels without touching bright cores | designed |
| N4 | exact counting statistics: Poisson for photon lists; the up-the-ramp likelihood for reads; censoring at saturation | faint and saturated regimes; raw inputs | designed |
| N5 | structured covariance: diagonal plus low rank (row and column stripes, inter-pixel coupling, 1/f) | correlated noise as noise, not as extra parameters | stripes are nuisance parameters today |
| N6 | a learned conditional density (a small network giving location, scale, tail and local correlation from $\Lambda$ and the pixel's context; or a flow) | whatever the detector does that no formula above says | designed |

- **How it is learned.** By the held-out value of $\ln q_e$ (or of a proper scoring rule such as the continuous ranked probability score):
  the noise model is fitted on pixels the sky was not fitted on. Calibration frames (darks, flats at several levels) are exposures of
  trivial scenes and constrain $q_e$ with no sky at all.
- **The pitfall.** A free variance can swallow signal. *Measured:* in a faulty fit of 17 November the learned floor rose from 1% to 1,000%,
  which removed the bright pixels from the loss and made the training score look normal. So: every freedom of $q_e$ is bounded or
  hierarchical, it is trained on held-out pixels, and a score against the fixed pipeline error is always reported beside the model's own.
- **What stays true whatever $q_e$ is.** The sky enters through $\Lambda$ only; calibrated intervals (section 8) are built on top of any
  $q_e$ and repair what it gets wrong on average.

### E.6 Time

Time is the third coordinate of photon space and is treated like the other two.

- **The sky in time.** An item's flux becomes $a_n(t)$ and its centre $\boldsymbol x_n(t)$: a small basis in time for variable sources, a
  linear motion plus parallax for moving ones, a compact support for transients. These are added only where residuals ask, behind a
  learned scale, as every other freedom. Today: static.
- **The instrument in time.** Every per-exposure term (kernel code, gain, affine map, background) is already indexed by time. A smooth
  function of time under them (a drift of focus, a slow loss of throughput) is the mean of those random effects, $\boldsymbol z_e\sim\mathcal N(f(t_e),\tau^2)$:
  pruned on SMACS, where all exposures were taken within hours.
- **Inside an exposure.** A channel has a time window. Reads of a ramp are channels with nested windows; pointing jitter and trailed moving
  objects are kernels that depend on the window.
- **The degeneracy it brings.** A sky that brightens and a throughput that rises are the same data. It is pinned by the majority of
  sources that do not vary (a convention to add to section 4 when time is switched on).

### E.7 Every restriction in force, and what dropping it takes

The mechanism is the same for all of them. A freedom enters as *base + scale × field*, the scale is learned from the data (the
expectation-maximisation update of section 7.2), and a scale that falls to zero switches the freedom off. Today's "minimal model" is the
general model with most scales at zero. It is not a different model, and the evidence that put the scales at zero comes from 20-arcsecond
boxes of one field. The slots must therefore exist in the code even when they are off (section 3 says which do).

**Sky**

| General object | Restriction today | Dropped by | Identified by | Pitfall when dropped |
|---|---|---|---|---|
| any number of items, anywhere | fixed number, seeded blind | growth and pruning from the residual | residual peaks in position, wavelength and size | streaks from elongated items (seen in the competing paper); many descriptions of one sky |
| shape may depend on wavelength | one shape per item at every wavelength | items with an extent in $\ln\lambda$, or a drift of shape with wavelength | sharp data at two or more wavelengths | positions are no longer pinned across filters unless centres are shared |
| a spectrum on continuous $\ln\lambda$, with lines | 12 fixed bumps, 5 nodes per filter | shared learned templates with a shift; more nodes; narrow templates | spectra; medium and narrow bands | shift and template mix nearly degenerate with broad bands only |
| $\nu(\boldsymbol\theta,\lambda,t)$ | static | appendix E.6 | several epochs | variable sky against variable throughput |
| positions on the sphere, any area | a tangent plane of one 20-arcsecond box | tiles keyed by HEALPix cells, each with its own tangent plane and a halo of one kernel reach | — | seams; the conventions of section 4 must hold across tiles (relative calibration from overlaps) |
| foreground as a measure through the optics | lumped into a smooth additive background | a learned field of focal-plane position, wavelength and time through the throughput | flat field and background constrain each other | sky against foreground: "light fixed on the celestial sphere is sky" |

**Instrument**

| General object | Restriction today | Dropped by | Identified by | Pitfall when dropped |
|---|---|---|---|---|
| geometry $\Omega_e(c,\lambda,t)$: any smooth map, chromatic, moving within the exposure | header solution plus six numbers per exposure | a distortion field per detector; a term in wavelength (refraction, dispersion along a trace); a path in time | dithers, rolls, stars, airmass range | a common warp of every exposure is invisible |
| kernel $k_e(\boldsymbol u;\ \text{position},\lambda,t)$ | one per exposure; same over the detector and across the band | the code evaluated per position node and per wavelength node (cost × nodes) | stars over the detector; sources of different colour | a chromatic kernel against a source whose shape depends on colour |
| a response that depends on the signal (brighter-fatter, charge-transfer losses) | none: the pipeline's corrections are trusted | lives in $q_e$ and the detector map, so $\Lambda$ stays linear | ramps; the same stars at several exposure lengths | slope of the detector against throughput |
| throughput $A_e(\text{pixel},\lambda,t)$: gain per pixel, bandpass varying over the field, atmosphere | published curve × smooth correction × one gain per exposure | a gain map with a prior that shrinks it by its own noise; a bandpass shift field | many exposures per detector pixel; standard stars | gain map against the sky when dithers are small |
| a channel of any kind | a pixel of a calibrated image | channel types: read of a ramp, spectral bin behind an aperture, pixel of a dispersed image, photon event | raw data; spectra | — |
| any telescope | three instrument descriptions | one description per instrument (reader, units, detector layout, aperture, curves); the networks are shared and take the instrument as input | — | each new instrument can move the flux and position conventions: one reference each |

**Statistics and numerics**

| General object | Restriction today | Dropped by |
|---|---|---|
| $q_e$ of appendix E.5 | level N1 | the likelihood as one replaceable module |
| exact rendering of (G1) | compact and extended items exact to $10^{-4}$ (step 1); far wings read on a 0.04-arcsecond grid | outer kernel levels reading items merged at their own pitch |
| a fit that ends when it has converged | Adam on everything, stopped by a clock | alternate a convex flux step and an instrument step; then train the instrument on a sample and apply it |
| intervals with guaranteed coverage | a curvature estimate with the instrument held | conformal calibration on held-out exposures and half splits (section 8) |

**Three rules that keep every row droppable at scale.**

1. $\Lambda$ is linear in the sky, always. Anything non-linear belongs to $q_e$.
2. Instrument freedom is shared networks plus a few numbers per exposure. Its size grows with the number of exposures, never with the
   number of pixels.
3. A new freedom brings a new degeneracy. Its row is added to the table of section 4, with its convention, before the freedom is switched on.

---

### E.8 An item as a few learned latents

**The question** (22 Nov): how far can the sky be described by a few "concept" numbers per item, which need not be today's physical
parameters?

**Statement.** An item has an extrinsic part (where it is, how it is turned, how bright it is: $\boldsymbol x_n$, $\theta_n$, $a_n$, and its
shift $\zeta_n$) and an intrinsic part (its two widths and the shape of its spectrum: $2 + (K-1)$ numbers today). The intrinsic part is made
a function of $d$ latents through one decoder shared by the whole sky:

$$
\big(\ln\boldsymbol w_n,\ \ln\sigma_n(\cdot)\big)=D_\psi(\boldsymbol z_n),\qquad \boldsymbol z_n\in\mathbb R^{d},\qquad
\text{numbers per item: } 4+1+d .
$$

Nothing asks $\boldsymbol z$ to be mass, age, dust or redshift. The dictionary of appendix E.2 is the special case of a decoder that is
linear in the weights; GalaxyGS's spectra, $\mathrm{softmax}(\bar X+B\boldsymbol z)$ with bounded $\boldsymbol z$, are the linear case in
log space. The measure of "how few" is a curve, not an opinion: the held-out score as a function of $d$, on the same pixels and under the
same protocol as every other comparison. What a small $d$ buys: a sky that is a table of short rows (the compressed, rest-frame
representation of section 1.3), a prior that lets a faint item borrow from the population, and a definition of surprise in data space: an
item (or a pixel) that no $\boldsymbol z$ predicts.

**The ladder.**

| Level | What | State |
|---|---|---|
| Z0 | After a fit, with nothing refitted: replace every item's spectrum shape (and widths) by its reconstruction from $d$ numbers, by flux-weighted principal directions or by a small learned bottleneck; predict the held-out exposures again | Built 22 Nov; running on the SMACS fits (appendix A.7). A lower bound on what a fit with the bottleneck in place would reach |
| Z1 | The bottleneck inside the fit: $\boldsymbol z_n$ and $D_\psi$ learned with the instrument. This is also how GalaxyGS's spectral form enters as an arm (section 10) | Built 24 Nov for the spectrum (appendix E.11; the widths stay free); first fits running (appendix A.12) |
| Z2 | With the shift $\zeta_n$, and a decoder resolved at spectrograph resolution | Needs spectra: SPHEREx (section 9.4), NIRSpec, NIRISS |
| Z3 | Latents of objects, not of items: the items of one galaxy share a few numbers and a smooth field of the rest | Open |
| Z4 | An encoder from pixels to $\boldsymbol z$, so that a new field starts from a prediction | Open; touches the self-supervised track (`ssl_track/`) |

**Pitfall, stated now.** Six broad filters constrain at most five numbers of a spectrum's shape. A bottleneck trained on what the data see
(band fluxes) is therefore lossless at $d\ge5$ on NIRCam alone, and its curve measures how correlated the colours of the sky are, not how
compressible its spectra are. Z0 as built on 22 Nov compresses the twelve coefficients instead, which also asks the latents to carry
coefficients that no filter constrains: it is not lossless at any $d$ below twelve and is a pessimistic bound (appendix A.7). The
question becomes sharp only with a hundred channels per position, which is why SPHEREx is the data for it.

---

### E.9 The rest frame, and catalogues as anchors

The interest in SPHEREx is a rest-frame representation; the redshift compilation (zensus) and the cross-matched photometry
(pensus) are the anchors of the field-based model; the mathematics should be prepared on that ground. Section 9.5 says what the two hold.

**The sky one level down.** The sky of appendix E.2, a measure over position and observed wavelength, is the image of a more primitive
measure over position, shift and latents:

$$
\nu(d\boldsymbol\theta,\ln\lambda)=\int \mu(d\boldsymbol\theta,d\zeta,d\boldsymbol z)\;S_\psi(\ln\lambda-\zeta;\boldsymbol z),\qquad \mu\ge0,
\tag{R1}
$$

with $S_\psi(\cdot;\boldsymbol z)$ the emitted spectrum decoded from the latents (appendix E.8) and $\zeta=\ln(1+z)$. Items are the atoms of
$\mu$; light that is not resolved into sources is a density of $\mu$ along $\zeta$. For a given decoder, every pixel is still linear in
$\mu$, so rule 1 of appendix E.7 stands. Observed wavelength is no longer a coordinate of the sky; it is what an instrument sees of it.
Two consequences: redshift dithers the rest-frame spectrum across an instrument's channels, so the decoder can be learned finer than any one
source samples it; and depth matters less, because the decoder is learned from the sum of the bright sources and a faint one needs only a
shift and a few latents.

**A catalogue row is a channel.** Equation (G2) says a datum is drawn from a distribution given a functional of the sky. Nothing in it says
the datum is a pixel. A row of a catalogue is a datum made by a telescope and a pipeline, and it enters the same way, with its own learned
rule and its own learned noise:

| Row | Functional of the sky | Distribution | What it pins |
|---|---|---|---|
| Flux of object $j$ in band $b$ of survey $s$ (pensus) | $\int W_j(\boldsymbol\theta)\,\gamma_b(\lambda)\,e^{g_{sb}}\,\nu(d\boldsymbol\theta,d\ln\lambda)$: linear. $W_j$ is the row's window (its aperture, or the survey's profile-weighted window); $g_{sb}$ a learned zero-point per survey and band | The row's error times a learned scale, plus a learned fraction of outliers per survey | The flux scale of every filter against one reference system |
| Position (and motion) of object $j$ (Gaia and others) | The centroid of $\nu$ in the row's window at the row's epoch | The row's error times a learned scale | The frame of each tile, without needing tiles to overlap; motion (step T) |
| "This object is a star" (class probability, parallax, motion) | The size of the item | A prior with learned trust | The common blur: the kernel is what a known point source looks like. This replaces the dilation rule |
| Redshift of object $j$ (zensus) | $\bar\zeta_j$: the flux-weighted mean shift of $\mu$ in the row's window | $w_j\,\mathcal N\big(\ln(1+\hat z_j);\bar\zeta_j,\sigma_j^2\big)+(1-w_j)\,U$, with $w_j$ the catalogue's own calibrated probability that the value is right | The rest frame: without it, shifting every item one way and the decoder the other changes nothing |

A flux row needs no cross-match: it integrates the field inside its window, so two surveys that split a blend differently are both right.
The outer join of pensus is what seeds the items; the likelihood does not depend on it.

**Three roles, in order of trust.**

1. *Seed.* Rows give starting values (positions, fluxes, shifts, classes). A tile can start without a first pass over its pixels.
2. *Convention.* Where the model has an exact degeneracy (section 4), an anchor chooses the representative. This adds nothing the pixels
   could have decided. The zero level has no anchor: catalogues are background-subtracted, so it stays with the pixels.
3. *Measurement.* Rows as data, with the response and the trust learned, and a share of the rows always held out.

No row is a hard constraint. Every anchor term carries a learned or switchable scale, and with every term of role 3 removed the fit must
stay defined. The test of an anchor is the usual one: leave rows out and predict them. The residuals of the rows are a product in
themselves: zero-points, colour terms, aperture corrections and astrometric offsets per survey, and redshifts flagged by the pixels.

**"In between."** Three levels, not equally solid. (i) A source without a redshift gets its shift through the learned decoder: template
fitting with learned templates. (ii) A fainter source near known ones gets a prior on its shift from its neighbours, because galaxies
cluster; the gain per object is modest and largest for groups. (iii) Light below detection is the density of $\mu$ along $\zeta$, split by
the lines that fall in each channel: intensity mapping written as a forward model, limited by zodiacal light, stray light and flat-field
errors rather than by noise. (iii) is the long aim and is not planned yet.

**Pitfalls and their handling.**

| Pitfall | Handling |
|---|---|
| A row derived from data that is also in the fit is counted twice (a photometric redshift made from the same photometry; a catalogue made from the same exposures) | Such a row is a seed only |
| Featureless spectra (stars, power laws) carry no shift | The interval on the shift must come out wide; a star's class probability starts it at zero |
| Spectroscopic samples are selected (bright, by colour): the decoder is learned mostly where anchors exist | Held-out redshifts from deeper and differently selected surveys; calibrated intervals (section 8) |
| A fibre holds several items | The window average $\bar\zeta_j$ is an approximation. Way back: the spectra themselves, which are linear functionals |
| Profile-weighted catalogue fluxes are not a fixed window | Aperture fluxes first; a learned aperture correction per survey and band otherwise |
| Blending in 6-arcsecond pixels lets a flexible decoder fit a wrong shift | The capacity of the decoder is the thing to scan, with held-out redshifts as the score |

**Standing-rule check.** A redshift or a flux in a catalogue is a measurement, not physics imposed on the model. The decoder is still
told nothing about what a galaxy is.

**Scale.** zensus is tiled on HEALPix at order 5 (12,288 cells of 3.4 square degrees), which is also the tiling of SPHEREx's all-sky
cube. The tile of step 4 can be the cell of that tree, with the catalogue's 5-arcsecond margin as the overlap. The first real test is
one cell with dense spectroscopy: its SPHEREx exposures, its rows, a decoder with a shift, and held-out redshifts as the score.

---

### E.10 The instrument as one state on the focal plane, the readout unit, wavelength and time (proposal, 23 November)

Not one field re-opened at a time. The non-sky part factors into multiplicative and additive terms and perhaps non-linear
corrections; it should be formulated as variable in space, wavelength and time on the focal plane and on the readout unit, with a
flexibility in each of those directions that adapts to the amount and the diversity of the data. This section is a proposal for that
formulation, for criticism. Nothing of it is built beyond what section 3 lists.

**Coordinates of a datum.** A channel $c$ of exposure $e$ has: a position $\boldsymbol x$ on the focal plane (one frame for the whole
camera, so that optics are continuous across detectors); a readout unit $r$ (detector and output amplifier) with its pixel
$\boldsymbol p$ and its read time $s$ inside the frame; a wavelength $\lambda$; a time $t$. Write
$\phi=(\boldsymbol x, r, \boldsymbol p, s, \lambda, t)$ and $e$ for the exposure as a label.

**The skeleton is explicit: the order of the light path.** Which operation follows which, and on which coordinates each may depend, is
physics and is written down:

$$
\mu_e(c)\;=\;\mathcal N_{r}\!\Big[\,G(r,\boldsymbol p,t)\int\! d\lambda\;A(\boldsymbol x,\lambda,t)\Big(\int\! d^2u\;
k(\boldsymbol u;\boldsymbol x,\lambda,t,r)\;\nu\big(\Omega(\boldsymbol x,\lambda,t)+\boldsymbol u,\lambda,t\big)+F(\boldsymbol x,\lambda,t)\Big)\Big]
\;+\;B(r,\boldsymbol p,s,t), \tag{I1}
$$

$$
d_e(c)\;\sim\;q\big(\,\cdot\mid \mu_e(c),\ \psi(r,\boldsymbol p,t)\big). \tag{I2}
$$

| Factor | Kind | May depend on | Holds |
|---|---|---|---|
| $\Omega$ | geometric | focal plane, wavelength, time; a rigid pose per exposure | distortion, differential refraction, dispersion along a trace, pointing drift |
| $k$ | linear, on the sky | focal plane, wavelength, time (optics); readout unit (pixel response, charge diffusion) | the effective point-spread function |
| $A$ | multiplicative, per wavelength | focal plane, wavelength, time | filter curve, its shift over the field (a linear variable filter is the extreme case), contamination, atmosphere |
| $F$ | additive, before the detector | focal plane, wavelength, time | zodiacal light, airglow, scattered light: light that is not fixed on the sphere |
| $G$ | multiplicative, per pixel | readout unit, pixel, time | flat field, amplifier gain |
| $\mathcal N$ | non-linear | readout unit, the signal itself | count-rate non-linearity, saturation; brighter-fatter enters $k$ through the local signal |
| $B$ | additive, after the detector | readout unit, pixel, read time, time | bias, dark, 1/f pattern |
| $q,\psi$ | distribution | readout unit, pixel, time | read noise, gain: variance $=\rho^2(r,\boldsymbol p)+\mu/g(r)$ from the *model's* $\mu$, with tails |

$\Lambda$ stays linear in the sky (rule 1 of appendix E.7): $\mathcal N$ and $q$ are the only non-linear parts and act after it.

**The content is implicit: one state of the instrument.** Every factor is read by its own small decoder from one latent state
$\boldsymbol h(\phi, e)\in\mathbb R^m$:

$$
\boldsymbol h(\phi,e)\;=\;\boldsymbol h^{0}(\text{instrument},\lambda)\;+\;\sum_{\ell}\ \sum_{j}\ \tau_{\ell j}\;\boldsymbol z_{\ell j}(\phi_\ell),
\qquad \phi_\ell\in\big\lbrace\boldsymbol x,\ (\boldsymbol x,\lambda),\ r,\ (r,\boldsymbol p),\ (r,s),\ t,\ (\boldsymbol x,t),\ e,\dots\big\rbrace, \tag{I3}
$$

$$
k=K_\vartheta(\boldsymbol u;\boldsymbol h),\quad \ln A=\ln T_f+a_\vartheta(\lambda;\boldsymbol h),\quad \Omega=\Omega^{\mathrm{hdr}}+D_\vartheta(\boldsymbol h),\quad
F=f_\vartheta(\boldsymbol h),\quad \ln G=g_\vartheta(\boldsymbol h),\quad B=b_\vartheta(\boldsymbol h),\quad \psi=n_\vartheta(\boldsymbol h). \tag{I4}
$$

Each term of (I3) is a *variance component*: a smooth random field $\boldsymbol z_{\ell j}$ on a subset $\phi_\ell$ of the coordinates, at
resolution $j$ (octaves, coarse to fine), with an amplitude $\tau_{\ell j}$. $\boldsymbol h^0$ is what is known beforehand (header geometry,
published curves and point-source images, flats): physics as the base and the start, never as a constraint.

**Flexibility follows the data.** The amplitudes are learned (the expectation-maximisation step that already learns the two
per-exposure amplitudes, checked on held-out exposures). A component the data do not support has $\tau\to0$ and costs nothing; one they
support grows. For a component seen through $n_{\mathrm{eff}}$ independent constraints of noise $\sigma$, the estimate is shrunk by
$\tau^2/(\tau^2+\sigma^2/n_{\mathrm{eff}})$, so the resolved resolution $j$ rises with the amount of data, and *which* components open
depends on its diversity: dithers and rotations open $\boldsymbol x$; sources of several colours open $(\boldsymbol x,\lambda)$; epochs open
$t$; many exposures per pixel open $(r,\boldsymbol p)$; read-ordered patterns open $(r,s)$. Today's minimal model is (I1) to (I4) with every
amplitude at zero except the per-exposure ones. Rule 2 of appendix E.7 holds: the state grows with exposures and with resolved field
modes, not with pixels, except $G$ and $\rho$ per pixel, which open only with many exposures per pixel.

**One state or several?** One shared $\boldsymbol h$ lets a single physical cause move several factors together (focus changes the kernel
and the distortion; contamination changes throughput and kernel wings), which is where the elegance and the statistical strength are.
The cost is that a badly learned component contaminates every factor. Proposed: one state, with decoders that read only the components
their row of the table allows (a mask on (I3) per decoder), so the skeleton, not the network, decides who may depend on what.

**Degeneracies each component brings** (to be added to section 4 before it is switched on): flat field against a gradient of the sky
(broken by dithers and rotations); distortion against a common warp of the sky (invisible to images alone: fixed by a convention, or by
position anchors, appendix E.9); kernel against the blur of the sky (the blur convention; broken by an instrument with a sharper
kernel); throughput over the field against colour gradients of the sky; foreground against diffuse sky ("light fixed on the sphere is
sky": broken by time and by rotation); variable sky against variable throughput (broken by many sources at once).

**What exists** (as of 23 Nov; appendix E.11 adds two components and three decoders on 24 Nov). Two levels of (I3): instrument and filter ($\bar h$, $\bar\gamma$) and exposure ($\boldsymbol z_e$, $u_e$), plus six
geometric and six background numbers per exposure outside the state. Missing: every component on $\boldsymbol x$, $(\boldsymbol x,\lambda)$,
$r$, $(r,\boldsymbol p)$, $(r,s)$ and $t$; $F$, $G$, $\mathcal N$; the variance from the model. The renderer already blends kernels across
detector nodes and carries wavelength nodes, so (I1) needs no new machinery for $k$ and $A$.

**Noise, after the remarks of the same day (appendix A.11).** The pipeline's data-based variance (Neyman) biases fluxes and is not to be used as the
weight. Candidates, to be compared on the flux ratio and on held-out scores: weights from the blank-sky scatter with a mask (the choice
made in SNLS); the variance from the model's $\mu$ (Pearson), updated with the fit; Mighell's modified statistic for Poisson data
(Mighell 1999); the Poisson likelihood itself where counts can be reconstructed. (I2) is the place where each of them lives.

**Questions for criticism.** (i) One state or one per factor? (ii) Amplitudes by expectation-maximisation, by held-out likelihood, or
both? (iii) Should $F$ pass through $G$ only (as written) or also through part of $k$ (scattered light does, zodiacal light is
smooth)? (iv) Is the focal-plane frame the right home for $A$ when the filter sits in a pupil rather than near the focal plane?

---

### E.11 One latent sky, rendered through the environment of each exposure (24 November; first version built)

The aim is a model with all filters and exposures that learns one set of latent variables for the sky,
which render differently for each exposure and its environment (its coordinates in several dimensions). This section joins 2.8 (an
item as a few latents) and E.10 (the instrument as one state) into one statement, says what of it was built that day, and what is still
restricted. It replaces nothing in appendix E.0 to E.7: it is equation (G1) with both of its learned families written as decoders.

**Statement.** The sky is a table: one row per item, $(\boldsymbol x_n,\Sigma_n,a_n,\boldsymbol z_n)$, position, shape, amplitude and $d$
latents. Nothing in the table refers to a filter, an instrument or an exposure. A datum has an environment
$\phi=(\text{instrument},\ r,\ \boldsymbol p,\ \lambda,\ t,\ e)$: instrument, detector, position on it, wavelength, time, and the exposure as
a label. The expected signal is

$$
\Lambda_e(\boldsymbol\xi)\;=\;\sum_n a_n\int d\ln\lambda\;\underbrace{A(\lambda;\phi)}_{\text{throughput}}\;
\underbrace{S_\psi(\ln\lambda;\boldsymbol z_n)}_{\text{spectrum from the latents}}\;
\underbrace{K\big(\boldsymbol x_n-\Omega(\boldsymbol\xi;\phi);\ \Sigma_n,\ \boldsymbol h(\phi)\big)}_{\text{kernel at the item's size}}\;+\;B_e(\boldsymbol\xi),
\qquad d_e(\boldsymbol\xi)\sim q\big(\cdot\mid\Lambda_e(\boldsymbol\xi),\phi\big). \tag{L1}
$$

One set of latents is read by every exposure; what differs between two exposures of the same item is only $\phi$. $\Lambda$ is linear in
the amplitudes $a_n$ for fixed latents and instrument (rule 1 of appendix E.7 holds; it is not linear in $\boldsymbol z_n$, which is the
price of a non-linear decoder, and the flux step of section 7.3 then acts on $a_n$ alone).

**The sky's decoder: a spectrum implicit in wavelength.**

$$
\ln S_\psi(u;\boldsymbol z)\;=\;\frac{1}{\sqrt{H}}\sum_{h=1}^{H}B_h(\boldsymbol z)\,T_h(u)+b(u)\;-\;\ln\!\sum_{k}\exp(\cdot)\big|_{u_k},
\qquad u=\frac{\ln\lambda-\ln\lambda_{\min}}{\ln\lambda_{\max}-\ln\lambda_{\min}} . \tag{L2}
$$

$B$ is a small network of the latents, $T$ and $b$ small networks of the wavelength coordinate. So the model holds $H$ templates that are
continuous functions of wavelength, shared by the whole sky, with coefficients that are a non-linear function of an item's latents: the
dictionary of equation (4) with learned templates, and GalaxyGS's form when $B$ is linear. The shape is normalised over the $K$ nodes of the
spectral quadrature (the last term), so the latents carry shape only and $a_n$ carries flux. Wavelength is an input, not an index: any
instrument asks the same networks at its own wavelengths, and the number of quadrature nodes is no longer a number of parameters.
Parameters per item: 2 position + 2 widths + 1 angle + 1 amplitude + $d$ (14 with $d=8$, against 17 before with twelve free coefficients,
and independent of the spectral resolution).

**The instrument's decoder: one state over the environment.** Equations (I3) and (I4) with two variance components beyond the
per-exposure one:

$$
\boldsymbol s(\phi)=f_x(r,\boldsymbol p,\lambda)+f_t(\text{instrument},r,t,\lambda)\in\mathbb R^{m},\qquad
\boldsymbol h=\bar{\boldsymbol h}+\tau_k\boldsymbol z_e+\tau_{sk}W_k\boldsymbol s,\quad
\ln A=\ln T_f+\bar\gamma+\tau_g u_e+\tau_{sg}W_g\boldsymbol s-m(\lambda),\quad
\Omega=\Omega^{\mathrm{aff}}_e+\tau_{sd}\big(W_d\boldsymbol s-\langle W_d\boldsymbol s\rangle_e\big). \tag{L3}
$$

$f_x$ and $f_t$ are small networks; $W_k,W_g,W_d$ are linear decoders that start at zero, so a fit starts as the model without the state.
The kernel therefore depends on the detector, the position on it, the wavelength inside the band and the time; the throughput and the
geometry likewise (a chromatic distortion field per detector, a bandpass that varies over the detector, drifts). Each amplitude $\tau$ is
learned by the damped update that already learns $\tau_k$ and $\tau_g$: the decoded field is kept at unit root-mean-square over the
training exposures and $\tau$ carries its size; a unit Gaussian prior on the decoded values shrinks a factor the data do not need.

**The distribution.** $\sigma^2=(\nu_{r,f}\,\rho_e)^2+\kappa_e\,e^{\eta_{r,f}}\max(\Lambda^{\mathrm{src}},0)+(f_c\,\Lambda^{\mathrm{src}})^2$: $\rho_e$ is the
blank-sky noise of the exposure (one number, the median pipeline error of its faintest fifth of pixels); the second term is the photon
noise of the sources computed from the *model's* signal, with one constant $\kappa_e$ per exposure and a learned factor per detector and
filter; the third is the learned fraction as before. Nothing in the weights is a per-pixel function of the data (the rule of 23 Nov).
*Shortcut, stated:* $\kappa_e$ is estimated once from the pipeline's error array of that exposure, as the median over its bright pixels
of $(\sigma_{\mathrm{pipe}}^2-\rho_e^2)/(d-\text{blank level})$, because the loader does not read gains and exposure times. It is one number
per exposure, so it cannot bias one pixel against another.

**Conventions the new freedoms need** (rule 3 of appendix E.7; added to section 4):

| New freedom | Trades against | Convention |
|---|---|---|
| amplitude against shape of an item's spectrum | $a_n$ against a constant in $\ln S$ | the shape sums to one over the quadrature nodes |
| throughput field over detector, wavelength, time | the flux scale $c(\lambda)$ | the reference set's mean, taken with the field on the 3 × 3 lattice, is the published curve at every node (the existing rule, extended) |
| a pattern of throughput fixed on a detector | a gradient of the sky | none; broken by dithers and rotations, shrunk by the prior otherwise |
| displacement field | the translation of an exposure | the field has zero mean over each exposure's lattice and wavelength nodes |
| displacement field common to all exposures | a warp of the sky | none; the prior shrinks it; invisible to images of one orientation |
| kernel that moves over the detector | the displacement field | none: only their sum is identified. Predictions do not depend on the split |
| time dependence of throughput | a variable sky | the sky is static, so today all of it goes to the instrument |
| latents | any invertible map of $\boldsymbol z$ absorbed by $B$ | none needed for prediction; the latents have no preferred axes until anchors (E.9) give them one |

**Built on 24 November** (`torchsky` branch `onesky`, private settings, all off by default; the default fit is unchanged bit for bit):
`item_latents` (equation L2; latents and decoder fitted first to the warm-start spectra), `state_dim` (equation L3), `noise_poisson`
(the distribution above). New optional header cards `TSMJD` and `TSKAPPA`. Tests: `tests/test_exposure_fit_latent_state.py`.

**Restrictions still in force in this first version**, each with its way out:

| Restriction | Way out |
|---|---|
| An item's two widths and angle are its own, not decoded from the latents, and are the same at every wavelength | decode $\Sigma_n(\lambda)$ from $\boldsymbol z_n$ too; needs the rasteriser to take a shape per wavelength node |
| No shift $\zeta_n$: the templates live in the observed frame | level Z2 with anchors (appendix E.9) |
| No prior on the latents; no encoder | a population prior once the latents are seen to be stable between halves |
| The focal plane is "a detector and a position on it"; nothing ties two detectors | one frame per camera from the detector layout |
| Time is one number per exposure, scaled by the span of the fit's exposures | read times inside a ramp; a longer baseline |
| The background, the stripes and the flat field do not read the state ($F$, $G$, $B$ of equation I1) | the next decoders of the same state |
| One state for the three decoders, no mask per decoder | masks once $G$ and $B$ are added (they must not read wavelength) |
| The prior on the decoded fields has the weight of one exposure's pixels, stronger than its proper weight for a field shared by many exposures | weight it by the number of exposures that constrain it |
| One sky box per fit: the decoder is not yet shared between fields | several tiles with one decoder and one instrument (step 4) |
| The blur rule and the kernel start use the mean kernel of a filter, without the state | — |

**What would show it works.** (i) Held-out $\chi^2/N$ no worse than free spectra at equal time, with fewer numbers per item (the gate of
level Z1). (ii) In a joint fit of two instruments, each instrument's held-out exposures predicted no worse than when fitted alone (the
gate that failed on 22 Nov). (iii) On the LMC, the three observations fitted ten times worse on bright pixels (appendix A.10) improve,
if their misfit is an effect of the environment. (iv) The learned amplitudes: which fields the data open, and which they close.
---

## Appendix F. What the earlier versions and working notes held

*Written on 22 December 2026 from the earlier versions of this document (1 to 6 and the copies kept between them), the review of
26 November, and the working notes of 24 to 30 November. It keeps what they held that the rest of this document does not. Reduced
chi-square is 1 for an ideal fit. Section 13 is the summary.*

### F.1 Versions 1 to 3 (12 to 22 November)

**Kept from version 1, a design that was never fitted.**

- The rule that generates every degeneracy: any invertible linear map of the sky, common to all exposures, that keeps every
  response inside its allowed family. A narrower family of responses leaves fewer degeneracies. Diversity removes one only when it
  moves the response relative to the sky, as dithers and rolls do for distortion. Section 2.10 and section 4 are this rule applied.
- Positivity is not free of bias: a non-negative fit can follow noise in one direction only, so faint light comes out too bright.
- The size of a blob gives its HEALPix order and its position gives the cell, so one key stores and merges light of any size.

**Kept from version 2.**

- *What cannot calibrate itself, whatever the data volume:* the absolute flux and shape of a bandpass; absolute wavelength; absolute
  position, rotation and plate scale. Each needs one external reference. *What can, slowly:* dark current, bias, pixel response,
  non-linearity and gain. *What only science frames give:* the kernel, distortion residuals, large-scale illumination, fringing and
  the foreground.
- Calibration frames can enter as exposures of trivial scenes through the same operator: zero for a dark, a free smooth field for a
  flat, lines for an arc. A lamp's own pattern then stays in its free field and cannot leak into the sky. Never run.
- A learned kernel with no convention on its wings is not a telescope kernel. On the grid sky the core was 0.023 arcsec wide in all
  six filters, and 52% to 66% of the integral lay beyond 32 pixels: a tail at $10^{-5}$ of the peak that trades against the background.
- At a width limit of 0.32 arcsec, 27% of the items sat at the limit. Raising it to 2.56 arcsec brought the fluxes within 2% of the mosaic.
- Scoring two methods on the same pixels, exposure by exposure, gives an interval 2.1 times narrower than two separate intervals.
- The first count-rate fits were void: the starting sky was built per pixel and the model works per square arcsecond, so sources
  started 250 to 1,000 times too faint.
- Terms of a held-out exposure that are fitted on the pixels it is scored on flatter the score by 0.04 to 0.06. Fit them on one half
  of interleaved blocks and predict the other half.
- A free noise term can hide an error of units. The noise scale could move by a factor of 20; it was then limited to a factor of 2, and
  the noise floor to 20%.
- A learned flat needs many exposures per detector pixel. On the cluster field a pixel is seen by 4 to 6 training exposures: a perfect
  flat would cost 0.01 at signal-to-noise 1 to 5, no flat costs 0.17 and the learned one costs 0.42.
- Blank-sky scatter over the error in the file: NIRCam 0.96 to 1.03, WFC3/IR 0.78 to 0.91, ACS 1.12 to 1.22.
- On the long-wavelength NIRCam detector the official flat leaves out the variation of pixel area, a term of 0.8% at large scale.

**The truth test of 17 November.** One filter, 36 sources, a flat background, a known sky, and the response held at the truth. The empty-sky
offset and the error are in units of the noise of the ideal coadd in source-free regions. "Before" ties each exposure's background to the
median of its data. "After" ties it to the pixels that the model calls source-free, and lets the sky go slightly negative.

| Sky | Exposures | Empty-sky offset, before → after | Error over ideal, before → after | Flux over truth at S/N 3 to 10, before → after |
|---|---|---|---|---|
| Grid | 8 | +0.86 → +0.12 | 0.93 → 1.92 | 0.77 → 0.95 |
| Grid | 32 | +1.60 → −0.54 | 1.60 → 1.58 | 0.68 → 0.95 |
| Items | 8 | +0.89 → +0.07 | 0.92 → 1.70 | 0.79 → 0.94 |
| Items | 32 | +1.68 → −0.19 | 1.68 → 1.25 | 0.67 → 0.93 |

The median of the data contains source light, and positivity stops the sky from compensating downward, so the offset does not average
down with more exposures: the fit does not get deeper. The new rule removed most of the offset here and was reversed on real data,
where it cost 0.42 in the headline and biased long-wavelength fluxes by 16%. Two noise draws per row; the source of the remaining error was
not found. With a learned response the test diverges, because the rule that keeps a kernel no sharper than one sky node runs away
(its dilation goes from 1 to about 1,000). Section 2.17 is the answer to this test, and it has not been run on real exposures.

**Kept from version 3.** The baseline renderer missed a point source by 0.38 of its peak at an item width of 0.41 sky nodes with a kernel
core of 0.018 arcsec, where the direct one is good to $10^{-5}$. Reading the sky off its grid adds to every item a variance of a quarter of the
squared node spacing on each axis, and a free kernel hides that by becoming sharper than the telescope's.

### F.2 The review against the target (26 November)

The review that led to version 4 measured the formulation of appendix E against 2 square degrees and ten instruments.

| Quantity | Value | Kind |
|---|---|---|
| Area | $2.6\times10^{7}$ arcsec² | arithmetic |
| Pixel values in all exposures of ten instruments | $10^{11}$ to $10^{12}$ | *estimate* |
| Items at the density used then (143 per arcsec², placed blind) | $3.7\times10^{9}$ | arithmetic |
| Items if the population follows the light | about $10^{8}$, 6 GB | *estimate* |
| Cost of that code | 12 GPU-hours per box of 419 arcsec², or 85 GPU-years for the target at a few visits per pixel (section 2.13 has the count at 20 rounds) | *measured* cost times area |

**Why the sky is not a coordinate network.** The reasons are cost, locality and identifiability, not fidelity.

| Requirement | Network of position and wavelength | Items |
|---|---|---|
| Rendering through ten kernels | sampled at the finest pitch for every instrument, then convolved | closed form or tables per item, merged by scale |
| Capacity | set in advance; grows with area and resolution | one row per piece of light |
| Locality | every tile moves every weight | exact |
| Positivity and compactness | soft at best; flux can trade with a free kernel | exact |

A network is the right tool for the instrument, for the spectra that items share, and for an encoder that proposes items in one pass.

**Fourteen restrictions that held only because the box was small** (section 2.15 refers to them).

| # | Restriction in the code of appendix E | Why it fails at the target | Replacement |
|---|---|---|---|
| 1 | Header geometry plus six numbers per exposure | distortion over a detector, refraction, the atmosphere on the ground | a smooth map per exposure, linearised only across an item |
| 2 | No pixel-area term | pixel solid angle varies by 2.4% on SPHEREx, and the data are surface brightness | the solid angle from the model's own geometry |
| 3 | Throughput: a curve times one gain per exposure | bandpass shifts over the field, illumination, colour terms | a field of detector position, wavelength and time |
| 4 | One kernel over the detector, the band and time | seeing; chromatic wide bands | read from the instrument's state |
| 5 | Six smooth background terms, added after the optics | on the ground the foreground dwarfs faint sources and has fringes | a foreground that goes through the throughput |
| 6 | Zero level from the median of the data | biased where there is no blank sky (F.1) | light fixed on the sphere is sky; the largest dither is the largest scale kept |
| 7 | Flux scale per box | conventions per box do not join across tiles | one reference system; overlaps |
| 8 | Frame per box | the same | one frame for the field |
| 9 | One tangent plane | area | HEALPix tiles with a halo |
| 10 | A fixed number of items, placed blind | cost, and no growth with data | a population that follows the light |
| 11 | Extended items on one 0.04 arcsec grid for every instrument | cost follows the sharpest instrument everywhere | reading scales |
| 12 | One optimiser on everything, stopped by a clock | no convergence; results move with the seed | a flux step with the instrument held |
| 13 | Noise: the pipeline's error, rescaled | a variance read from the data biases fluxes | variance from the model's signal, with a tail |
| 14 | One score, on one box | 2.7% of the pixels carry 54% to 60% of it on HST | scores by angular scale and by class |

**Two tests that would decide the claim, not run on real exposures.** *Depth:* fit a quarter of the exposures, and score its faint sources
against the other three quarters beside a coadd of the same quarter. *Resolution:* fit two disjoint halves of the dithers of an undersampled
filter; coherence of the two skies above the pixel's cutoff is resolution gained. No sharper instrument is needed.

### F.3 The outside reviews of versions 4 and 5, point by point

Section 2.16 keeps what these reviews established. The points and their verdicts are here.

**Of version 4 (two reviews, 18 points).** All were confirmed, two of them with a narrower scope.

| # | Point |
|---|---|
| 1, 2 | A floor on sizes does not fix the common blur. The floor used (16.4 mas) is wider than the optical core of F090W (12 mas), so the kernel needs a gain near 700 at the cutoff |
| 3 | The power of $(1+z)$ is −3, not −4, for photons and for MJy/sr |
| 4, 5 | The area of an elongated row and the angle of a round one were not defined, and nothing fixed the decoder's own centre and size |
| 6 | The foreground had lost the pixel's solid angle |
| 7 | Gaussians evaluated at pixel centres do not conserve flux: +39% and −32% with sub-pixel position at a width of 0.35 pixel; about 3% at 0.47 |
| 8, 9 | The optics were read at the receiving pixel; 200 wavelength nodes give a resolving power of 62 only |
| 10 | Three microseconds per pixel is a figure for SDSS. Our 110 to 270 is the cost of whole training steps, so neither shows whether that renderer meets its budget |
| 11 | Fitting the response and the noise on held-out data against an inferred sky blurs the response. Narrowed: by how much depends on the estimator, and the predictive density stays a valid score |
| 12, 13 | Stamps per filter contradict "an eleventh instrument changes nothing". The unresolved light of the population had no closed form |
| 14, 15 | Surface brightness as the stored variable gives a point no flux. Counting atoms cannot measure the density of galaxies |
| 16 | Continuous spectra do not by themselves give lines or resolving power |
| 17 | A few second-order steps over thresholded peaks inherit no guarantee; a selected peak is biased upward; a proper coaddition is the fair baseline |
| 18 | A saturation flag is not a censored measurement |

**Of version 5 (13 points).**

| # | Point | Verdict |
|---|---|---|
| 1 | A cost kept in the fit biases sizes, kernel and latents | confirmed: sizes 19%, 9% and 0.5% too small at signal-to-noise 20, 50 and 1,000. No bias where the cost follows the size |
| 2 | The predictor's ignorance is 0/0 in an empty cell, and a share of zero makes the threshold infinite | confirmed |
| 3 | Summed over orders, the prediction penalises smooth light and piles up on compact light | confirmed: −0.43 against +1.03 per order; 27.7 over 20 orders for a perfect split |
| 4 | Use the rule of prior odds itself | accepted |
| 5 | A small error of the kernel gives false births on bright cores | confirmed, and seen in our fits. Taken as a term of the noise |
| 6 | Weights before attenuation can swamp the light of a cell | confirmed in kind: a factor of 26 at depth 5 and 60 at depth 10, not $10^{4}$ |
| 7, 8 | Attenuation in front varies with place, and between galaxies with redshift | confirmed |
| 9 | Atoms of different redshift, spread or depth cannot be merged by their weights | confirmed |
| 10 | Should the shift stand for a star's temperature? | moot: stars are not an aim |
| 11 | Drop the cross terms of (F6) between colour and shape | plausible; to be measured |
| 12 | A wider placing Gaussian brings the alias below $10^{-6}$ | partly: $7\times10^{-6}$ at 0.95 grid steps, below $10^{-6}$ only from about 1.1 |
| 13 | A depth and a redder mix are nearly degenerate over a narrow range of wavelength | agreed |

Not accepted from either: the speed and accuracy claimed for the free-form calculus, which had not been measured; a redshift fitted "in flux space" atom by atom, which
ignores blends; position scatter as the cause of the misfit of bright sources (A.10).

### F.4 Forms that were tried on paper and dropped

**The sky.**

| Form | Version | Why it was dropped |
|---|---|---|
| Items with a profile from one shared network | 2 | lost to Gaussians by a factor of 2 to 10 (A.2) |
| Rows with a pose and a latent vector, read through one shared decoder into a few Gaussian parts; the response as a signed pyramid of Gaussians; a network that updates the items in a few passes | 4, for some hours | each atom had latents of its own and the model was centred on sources |
| Atoms that hold weights on a few common spectra | 5 to 7 | in force |

**The predictor across scales (F9).** Each form was dropped for the reason in the last column.

| Form | What it did | Fault |
|---|---|---|
| A virtual exposure that ties atoms to sources through a decoder | gave each source a pose and latents | centred on sources; none for diffuse light |
| The log-probability of the light under a Poisson law, with a trust in exposure units | linear in light | could add light where no datum constrains it |
| The same, capped at a fraction of the noise cost of a unit of light | no free light | left a pull towards more dust |
| Light counted in units of its own noise, linear in the log of its share, summed over orders | light that the data do not constrain earns nothing | piles up over orders; zero where the predictor is ignorant; no upper bound |
| Prior odds, one split, the threshold bounded on both sides | in force | not run on data |

**How many common spectra.** With no shift, blackbodies of 3,000 to 30,000 K need 16 spectra for a worst error of 1.4% over 0.75 to
5 micrometres, and 32 for 1.7% over 0.4 to 5 micrometres. Dust of 0 to 3 magnitudes, followed by copies of every spectrum, needs 4 copies (0.9%) or
8 (1.05%) over the same two ranges. This is why depth is a number carried by an atom, and it is the reason for the count in section 2.2
(`calculations/count_latents_for_curved_families.py`).

### F.5 Letters of version 5 and of version 7

For reading old notes and code comments.

| Version 5 | Version 7 | Meaning |
|---|---|---|
| $\zeta=\ln(1+z)$, "stretch" | $z$ | redshift |
| $\varsigma$, "width" | $\sigma_z$ | spread in redshift |
| $\alpha$ | $\tau$ | depth of attenuation |
| "field of depth" | $T(\mathbf r,z)$ | depth in front |
| $T_k$, "dictionary" | $s_k$ | common rest-frame spectra |
| $a_{nk}$ | $w_{nk}$ | weights |
| $\Lambda$ | $\mu$ | expected signal |
| $q$ | $p$ | distribution of the data |
| $\eta$, $\iota$ | $\mathbf g$, $\mathbf I$ | slope and information |

### F.6 The first build and its audit (28 to 30 November)

Version 7 was built in one day, on 28 November. Its status lines ("74/74 PASS", "DONE", "PASS 4/4") said more than its files showed.
An audit read the files, the logs and the code of each gate. The table is the state at commit `67f6cf35` of 30 November; later work is in the roadmap,
from section 5 on.

| Part | What the files show |
|---|---|
| Protocol, version 2 | The class table of the scorer was recomputed from saved pixels outside the scorer, with a difference of 0. Its bootstrap and its rare-event rule were not checked |
| Test 1, renderer | Time: 0.106 microseconds per pixel value and round for 100,000 atoms on 2048 × 2048, 3.5% of the budget. Accuracy was measured on 96 × 96 stamps, mostly with a synthetic kernel. With real tables WFC3/IR F160W fails the first gate ($5.5\times10^{-3}$ against $10^{-3}$) and NIRCam F090W the flux gate ($1.8\times10^{-5}$ against $10^{-6}$); NIRCam F277W passes both |
| Test 2, stage one | No fit stopped on the criterion of section 2.6. The full-detector fits all ended at 12 rounds with at least 512 births in each, and the training objective of the star-field fits rose in late rounds. "No false births" on pure noise counted survivors: one seed had two births a round, all removed |
| Tests 3 to 7 | Unit tests on small simulated data. None is the test that section 11.1 describes |
| Stage S2, "adding a shallow instrument does no harm" | The threshold, 0.025 nats per pixel, is typed in the code, with one seed. The other half of the gate fails: on the shallow instrument's own held-out data the joint fit is worse than the shallow fit alone (reduced chi-square 43.7 against 11.8 for MIRI, 6,681 against 483 for Spitzer) |
| Stage S2, real SPHEREx with JWST | The rest-frame spectra were a typed table, not learned. "11 of 18 redshifts matched" was a match of positions within 0.8 arcsec: $\lvert\Delta z\rvert/(1+z)$ has a median of 0.31, and one of 11 is within 0.05. The galaxy at 7.67 is fitted at 0.48. Unseen F200W scores 923 and 972 against 1,526 and 1,475 for no sky at all, and 524 against 7.3 on a third exposure that the first report left out |
| Stage S3, X-ray to millimetre | Four separate fits that share no atoms. The X-ray "74.8σ" is the square root of a likelihood gain over a flat rate. The Planck signal is a least-squares fit per pixel, outside the sky model |

**Held-out scores on the cluster field.** Two held-out exposures (NIRCam F277W and WFC3 F160W) in the 20-arcsecond box, one seed of each solver. Mean log
predictive density in nats per pixel, higher is better, with the reduced chi-square in brackets. Variance law corrected as described below.

| Model over noise | Pixels | Appendix E, control | Appendix E, latents and state | Version 7, first solver | Version 7, second solver |
|---|---|---|---|---|---|
| below 1 | 83,655 | 3.298 (1.04) | 3.294 (0.98) | 3.014 (1.64) | 2.983 (1.70) |
| 1 to 5 | 25,213 | 3.177 (1.01) | 3.187 (1.03) | 2.904 (1.64) | 2.934 (1.58) |
| 5 to 20 | 26,843 | 2.968 (0.85) | 2.974 (1.00) | 2.507 (2.14) | 2.552 (2.05) |
| 20 to 50 | 3,775 | 1.854 (0.63) | 1.932 (0.66) | 0.056 (5.38) | 1.000 (3.49) |
| 5 and above | 30,618 | 2.830 (0.82) | 2.845 (0.96) | 2.205 (2.54) | 2.361 (2.23) |

Both version 7 fits are below both earlier fits in every class. Three causes were separated:

- *Light that is not there.* One predicted source of peak 3.65, where the held-out data read 0.10, holds 78% of the chi-square of its exposure.
- *The level.* The data sit 0.89 of an error above the model on WFC3 and 0.19 on NIRCam.
- *Placement.* Compact sources are displaced by 0.19 pixel on WFC3 and 0.12 on NIRCam. The solver moves each training exposure, and the saved fit did not hold those shifts.

With the three set apart, 0.24 nats of the gap at 5 and above remain unexplained.

**The star field.** Five fits with about 3,300 atoms each, on a detector that holds tens of thousands of stars, score a reduced chi-square near 6,400 at
5 and above. The median of the training exposures scores 56. Ten of the 25 training exposures had failed registration and stayed in the fit at their
header position.

**The variance counted the sky's photon noise twice.** The loader's variance already held it and the law added it again. In empty sky the model variance
was 1.87 times the pipeline's on NIRCam and 1.41 on WFC3; after the fix it is 1.02 on both. The scores went down with the fix, from
2.435 to 2.361 at 5 and above: the inflated variance had been hiding errors of the mean.

**Births without a fixed number.** Section 2.6 sets no limit on births; the code took the 512 largest per round. With the limit removed, on simulated
crowded fields:

| Field | Exposures | How it ended | Sources found | Atoms on no source | Held-out reduced chi-square |
|---|---|---|---|---|---|
| 200 sources, 96 pixels wide | 4, registered | criterion, 5 rounds | 193 | 1 | 1.06 |
| 450 sources, 144 pixels wide | 4, registered | criterion, 4 rounds | 441 | 0 | 1.04 |
| 200 sources, 96 pixels wide | 4, of which 2 displaced | 12 rounds, still growing | 190 | 672 | 917 |

Displaced exposures alone reproduce three signs of the star-field fits: a chi-square near 900, a largest peak that never falls, and atoms that grow without
end. **Register first.**

On the real cluster field the same rule went from 3,397 atoms in round 1 to 31,157 in round 6, and the training objective stalled near
$7\times10^{10}$. A full-detector rendering of the earlier, limited fit shows where the misfit is:

- 100 to 250 atoms surround each saturated star. They patch the error of a fixed kernel.
- Nothing could be born outside the footprint of the first exposure, so no birth could lower the misfit of sources beyond it.
- Faint galaxies in empty sky were left without an atom, because births went to the wings of bright stars first.

The notes stop at round 7. The end of that fit is not recorded in them, nor in this repository.

**Where that solver differed from section 2.6.** Trial atoms of six typed sizes on the pixel grid of the first exposure; a minimum separation and other rules
of thumb between births; weight fits stopped at 35 to 140 iterations; removals decided on cut-out stamps; a model error of 1.5% typed in; an
exposure that fails registration kept in the fit. **Proposed and not built:** one criterion for every move, with the gain of each remaining peak
lowered exactly by every birth accepted before it; trial atoms on the sky, over the union of all exposures; the kernel's error learned or measured before
atoms may absorb it; a threshold set by a measured rate of false births.

### F.7 Data notes: the cluster field across missions

An audit of 28 November found 5,098 records at SMACS 0723, of which 4,022 are science exposures that overlap the target.

| Instrument | Exposures (train / tune / untouched) | Notes for a loader |
|---|---|---|
| JWST NIRCam, 11 filters | 556 (299 / 150 / 107) | programmes 2736, 4043, 6882 and 12774: several epochs |
| JWST MIRI, 4 filters | 40 (24 / 8 / 8) | the coronagraphs mask 31.6% of the detector |
| JWST NIRISS, 3 filters | 24 (10 / 6 / 8) | the band is in `PUPIL` when `FILTER` is `CLEAR` |
| HST ACS and WFC3 | 136 chip records | `_flc` files hold two `SCI` chips in electrons: divide by `EXPTIME`, unlike WFC3/IR. The eight WFC3/UVIS training files are uncalibrated counts without `PHOTFLAM`. WFPC2 `_c1m` files are data quality only |
| SPHEREx, 6 detectors | 694 (416 / 139 / 139) | keep pixels with flag bit 21 (a source). The second quick release stores its point-spread function as a cube, the third as a table |
| Spitzer IRAC, 2 channels | 2,548 (1,141 / 532 / 875) | errors and flags in `_cbunc` and `_bimsk` |
| GALEX, 2 bands | 24 (24 / 0 / 0) | photon counts; `EXPSTART` is in Unix seconds; exposure and flag maps are coarser than the counts |

Outside those splits: Chandra ObsID 15296, XMM-Newton 0656201401, Swift XRT 00038573001, 00038573002 and 00046779001, AllWISE, Planck PR3
(PSZ2 G284.97−23.69), and 273 redshifts from NED, for comparison only. Euclid's first release has nothing on this field and 1,330 calibrated frames
on COSMOS. NuSTAR, Suzaku and pointed ROSAT have nothing on it.

Read twice per pixel, and so with cosmic-ray hits that no pipeline can flag: 360 of the 1,032 LMC exposures, all in the `RAPID` mode
with two groups. The NIRCam exposures of programme 2736 on the cluster field have eight groups.
