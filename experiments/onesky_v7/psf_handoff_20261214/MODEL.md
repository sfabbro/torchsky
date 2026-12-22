# What to model, fit and identify

Private working synthesis. Read [OneSky v7, `2](../onesky.md) for the full assumptions, gauges, error budget and derivations. Read the [integration roadmap](../TORCHSKY_MERGE_ROADMAP.md) for code ownership. The equations below describe the intended contract. Implementation coverage is listed explicitly below.

## Why separate sky from instrument

One underlying sky should explain all native measurements of the same field, even if the footprints, masks, bands, times and pixel scales differ. Transfer between *unrelated* fields can test a learned response law, never the consistency of that sky. Keep four distinct objects.

- \(X(d\mathbf r,d\ln\lambda,dt)\) is incident celestial light. In v7 it is a nonnegative Hermitian \(2\times2\) coherency measure. Trace gives intensity. The unpolarized special case is \(I\mathbf 1_2/2\). Use physical photons per area, time and log wavelength with the integration measure declared. Position, spectrum, variability, motion, morphology and diffuse structure belong here. Sky features cannot read chip, camera or exposure ID.
- \(F_e\) is light entering through the aperture in the appropriate physical frame. Examples include airglow, zodiacal light, scattered moonlight and telescope stray light. An emitting layer inside an optical train enters at that layer.
- \(H_e(\theta)\) maps incident light to expected detector signals. Use physical pointing and state, bandpass and detector coordinates. Do not give a learned instrument residual celestial coordinates, source identity or a freely learned sky image. Time and pointing can leak field identity. Test new fields, repeats, rolls and crossed camera assignments.
- \(b_e\) represents non-aperture contributions at the appropriate stage. Dark charge can enter the count mean. A downstream readout offset belongs in the readout law. Preserve ordering and native count or surface-brightness units.

V7 G1 and G2, with \(h_{ei}\) the response of datum \(i\) and \(s_e\) the detector state, can be written

\[
 \mu_{ei}=\int \mathrm{tr}\{h_{ei}(\mathbf r,\lambda,t;\theta)\,d(X+F_e)\}+b_{ei},
 \qquad Y_e\sim p_e(\cdot\mid\mu_e,s_e,\theta).
\]

For incoherent intensity and fixed response the illumination is linear. Shift invariance is unnecessary. The data law can be nonlinear, correlated, stateful and non-Gaussian. Correlated receivers use a complex response and require the individual receiver powers for the noise. An event channel may integrate an energy redistribution law. A single image kernel cannot describe all these data.

### A practical realization

1. V7 F1–F3 approximate the sky by positive point or extended atoms with spectral mixtures, motion, parallax and, where necessary, extinction, redshift, polarization and time dependence. A scalar example is \(X=\sum_n \phi_n(\mathbf r-\mathbf r_n(t))\sum_k a_{nk}(t) S_{nk}(\ln\lambda)+X_{\rm diffuse}\). Permit zero size and constrain physical intensity. Signed temporal coefficients are possible if the resulting light is physical. Also test a flexible continuous field and unresolved structure. A basis is a computational choice, not the definition of the sky.
2. For geometry start from the header WCS including distortion. Compose apparent direction, attitude, field-angle and wavelength dependent refraction and optics, chip placement, and intra-detector displacement. Schematically \(u_e=D_{d,t}\circ D_{\rm focal,\lambda,state}\circ R_e\circ D_{\rm apparent,t}(\mathbf r)\). Recompute at each relevant time and wavelength. Motion lives in the sky. A roll rotates an instrument-fixed pattern. Keep pixel area and surface-brightness conventions consistent. Never resample the observed pixels just to make them agree.
3. For an imaging datum a useful scalar form is \(h_{ei}=A_e(\mathbf r,\lambda,t)\int_{\Omega_i}Q_e(v,\lambda,t)\,K_e(v-u_e;u_e,\lambda,t)\,dv\). Evaluate the PSF at the **origin** and pixel sensitivity at the **landing position**. Include telescope, atmosphere, throughput, filter, QE, flat convention, shutter and exposure time once each. For calibrated data, include what the pipeline divided out. V7 F4–F6 also allow polarization and non-imaging responses. Integrate extended sources, SEDs and paths against the response. Converge spectral lines, intra-pixel sampling, wings, field curvature and shutter nodes. A pre-integrated ePSF already contains a pixel integral.
4. Sum all sources, wings, diffuse light and upstream backgrounds, including off-tile flux and masked pixels that can transfer charge. A simple photon case has \(p_e(y|\mu,s)=\sum_N p_{\rm det}(y|N,s)\,\mathrm{Pois}(N|\mu)\). For history-dependent transport use sequential increments, charge redistribution and state evolution. Model brighter–fatter, IPC, persistence, nonlinearity, saturation, CTE/CTI, read timing, gains and correlated read noise where supported. Mask the measurement after physical coupling. Evaluating a curved detector law on a mean image is an approximation. Calibrated products can hide raw nonlinearities.
5. Define the **measured point response** operationally. For a unit incident source \(q\) with declared spectrum and time law and fixed initial state,

\[
 P_e(q,f;X,s)=\frac{m_e(X+fq,s)-m_e(X,s)}{f},\qquad
 m_e(X,s)=\mathbb E[Y_e|X,s].
\]

As \(f\to0\) this gives a Jacobian action where differentiable. Use the full forward model for a finite blend. This explains how local background or another star can change an apparent PSF. A normalized optical PSF is useful before charge and cropping. Renormalizing a clipped stamp silently changes flux and wing attribution.

## Build and apply the response

Keep three arms with the same inputs, sky solver, likelihood, data splits and resource accounting.

| Arm | Parameterization | Failure test |
|---|---|---|
| Physical | Pupil propagation or calibrated field response, atmospheric or AO state and detector layers. Use a locally invariant approximation only after checking its residual. | Independent integrator, high angles, temporal sampling, off-axis stars, masks and edge losses. |
| Hybrid | Physical base plus conditional residual basis \(K=K_0+\sum_j c_j(u,\lambda,t,z_e)K_j\), or a constrained positive mixture. Distinct displacement, throughput, shape, wing and charge terms. | Inject unknown modes, refit sky and backgrounds, then measure leakage, positivity and extrapolation. |
| Empirical | Learn a nonnegative continuous pre-pixel density or a native phase-dependent ePSF from in-field stars or pixels. Condition a shared network on detector coordinates, wavelength, exposure state and sparse calibration context. Compare pretraining, frozen, few-shot and local fits. No prescribed optical PSF. | Hold out entire cameras, fields, nights and bands. Separate template cost from correction cost. Test missing contextual information and performance in rare regimes. |

Use a normalized base and zero-integral shape perturbations over the full response. Separate gain, geometry and unpolarized pre-pixel first moments. Sampled sum and moment projection in the transfer study is a limited convention. It cannot enforce every continuous-wavelength constraint. Do not remove real pixel-phase shifts or polarization-dependent displacements by construction. Check nonnegativity for signed mode combinations and report support losses. Empirical learning still requires a scale, a coordinate convention, a sampling model and a loss.

### Fitting with and without a catalogue

Minimize the masked data negative log likelihood over scene parameters, calibration and foregrounds. Use explicit constraints and validated regularization where needed. The requested primary route is scalable frequentist fitting. Bayesian methods can be comparison arms. Avoid learning from evaluation data.

- Estimate a preliminary sky and variance, detect candidate peaks in native or appropriately combined significance maps and map them into a common coordinate frame. For a fixed candidate response \(p\), residual \(r\) and inverse covariance \(W\), a linear flux proposal is \(\hat f=(p^TWr)/(p^TWp)\) after projecting out fitted nuisance columns. Search subpixel shifts with response derivatives. Propose residual births, splits, merges and removals. Refit neighbours and compare held-pixel improvement and blank-field false alarms. This is a proposal mechanism, not complete inference for unresolved sources.
- Learn from crowded groups by fitting all contributing sources and local sky jointly, including halo sources. Reserve independent calibration and score stars or patches with exclusion margins. Robustly weight bad pixels and nonstellar objects. Compare selected isolated stars as a control. Do not require an input position catalogue, isolated stars or fixed source counts for the blind arm.
- For fixed nonlinear parameters \(\eta\), solve the weighted linear subproblem \(\hat a(\eta)=\arg\min_a\|W^{1/2}(y-A(\eta)a)\|^2\) when applicable. Include fluxes, spectral or temporal modes and backgrounds. Profile the linear columns with QR. Update positions, relative WCS and response parameters with damped steps and recompute the exact objective. Use the actual count likelihood at low counts. Signed linear estimates and a physical nonnegative search answer different questions.
- Fit bright sources first. Compare delayed background refresh after several neighbour updates with joint profile fits, residual-only updates, cross-fitted templates and a fixed sky. Separate celestial diffuse light from detector-fixed residuals through dithers and independent visits. Treat unresolved stars as shared light or correlated fluctuations. Measure injection throughput for persistent and transient signals and empty-sky tails. Never select on smooth appearance alone.

## Identifiability is a test

Gauges choose coordinates. To test information after nuisance freedom, whiten the Jacobian and form \(I_{s|n}=J_s^T(I-J_nJ_n^+)J_s\). Examine its spectrum and null directions in declared units. A reported linear contrast must lie in its range. Compare profiled likelihoods or independent repeats for weak modes. Local curvature cannot cover discrete selection, residual misspecification or an unmeasured absolute scale. See v7 ``2.10–2.11 and F12–F14.

| Ambiguity | Control and observable |
|---|---|
| Frame, drift, scale, warp and source position | Anchor a reference frame or constrain the common modes, including drift when fitting motion. Use repeat geometry, colour diversity and external astrometry for an absolute check. A mean-zero displacement still overlaps affine terms. |
| Throughput, source flux, SED, pixel gain | Fix a relative normalization, retain unknown colour modes, use overlaps and external standards for absolute calibration. With few bands, report supported spectral combinations. |
| PSF shift and WCS, common blur and intrinsic size | Put the unpolarized optical centroid in geometry. Use a point-source or sharpness convention and independent size checks. Do not mistake the convention for resolution information. |
| Broad wings, diffuse light, sky zero and unresolved neighbours | Dithers, rotation, foreground-frame templates, off-chip sources and multiscale injections. Report unconstrained offsets or scales explicitly. |
| Flux dependence, readout, history and variability | Cross brightness, sky level, readout direction, cadence and varied illumination. Test independent variable and constant nulls. |

## What currently exists

- [Public exposure model](../../../../torchsky/src/torchsky/map/exposure_fit/_response.py) and [fit](../../../../torchsky/src/torchsky/map/exposure_fit/_fit.py) have per-exposure affine corrections and a translation registration prepass. The [lab counterpart](../../../src/torchsky/map/exposure_fit/_response.py) includes optional detector-aligned state displacement rotated to the sky and mean-subtracted on a lattice and wavelength nodes. That feature alone does not identify every affine, chromatic or time mode.
- [Lab bridge](../test2_solver/torchsky_bridge.py) binds a shared sky to native visits. [Calibration solver](../test2_solver/fit_response.py) fits PSF widths, wing parameters, scene weights and pedestals on simulated instruments with fixed geometry. [Tiled support regression](../test1_f6/test_tiled_support.py) covers an external broad source.
- Torchsky has [shared-response fitting](../../../../torchsky/src/torchsky/map/operators/stellar_photometry.py), [background estimators](../../../../torchsky/src/torchsky/map/operators/background.py) and [crowded discovery](../../../../torchsky/src/torchsky/catalogs/crowded.py). The linearized shared fit conditions on geometry, templates and variances. Its inverse information includes fitted calibration cross-terms.
- WIRCam uses relative chip registration and quadratic and phase corrections. DECam uses existing WCS and stellar offsets. The latest M92 camera test uses the header WCS and independent local position fits. These are partial controls. No real three-camera common-sky geometric solve has been established by these tests.
