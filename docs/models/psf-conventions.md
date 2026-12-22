# PSF conventions

!!! warning "Experimental surface"
    The PSF specifications and learned PSF operators used by
    [fields](fields.md) and [scenes](scenes.md) are experimental. The
    orientation and flux conventions on this page are tested contracts; the
    learned kernel classes, their parameters, and their checkpoint layout may
    change between minor releases.

The **point-spread function (PSF)** is the image of a point source: how the
light of a single sky position spreads over detector pixels. In torchsky a
discrete PSF is given as a small odd-sized array, a **kernel**, and this page
fixes two things that otherwise cause silent errors: which way round the kernel
is read, and what "normalized" does and does not guarantee near detector edges
and for diffuse light.

Read it before you import a PSF model from another package, train a learned
PSF, or interpret photometry from a forward model near the edge of a detector.
It applies to `PSFSpec.kernel(...)`, `ConstrainedKernelPSF`,
`ConditionedKernelPSF`, and `ExtendedResidualKernelPSF`.

## How It Works

**Orientation.** A kernel is an **impulse response stamp**: the entry at
`[cy + dy, cx + dx]` is the response at detector offset \((dx, dy)\) from a
unit source at the kernel centre `[cy, cx]`. It looks exactly like the image of
an isolated star, cut out around the star, which is also what calibration star
stamps look like. Rendering a sky \(x\) through it is a convolution:

\[
y[p] = \sum_q K[p - q]\, x[q] .
\]

PyTorch's `conv2d` computes a cross-correlation, \(\sum_q K[q - p]\,x[q]\), so
the renderer rotates every kernel by 180° at the `conv2d` call. Symmetric
kernels are unaffected; asymmetric ones (coma, trailing, diffraction spikes at
an angle) render in their measured orientation. Adjoints and variance
propagation use the same transport: the adjoint is the transpose including the
zero padding and cropping at the image boundary.

**Source flux versus uniform sky.** For a spatially varying PSF built from
basis kernels \(K_b\) with source-dependent weights \(a_b(q)\),

\[
y[p] = \sum_q \sum_b a_b(q)\, K_b[p - q]\, x[q] .
\]

| Probe | Sums | Equals one when |
|---|---|---|
| A point source \(x = \delta_q\) (flux) | Column sum over \(p\) | Kernels are non-negative and unit-sum, weights are convex, and the whole stamp lies on the detector |
| A uniform sky \(x = 1\) (flat field) | Row sum over \(q\) | The weights do not vary across the stamp; not guaranteed otherwise |

So a unit-sum kernel conserves the flux of an interior source. At a detector
edge, the part of the stamp that falls off the detector is lost and is not
renormalized back. Unit sum also does not make the response to a flat sky
uniform when the PSF varies with position; flat-fielding, pixel area, and
vignetting are separate calibrations.

## Assumptions and Validation

- The kernel's finite support is the whole PSF. Wings beyond it are not
  modelled, so "unit sum" means unit sum of the represented stamp, not total
  throughput or encircled energy at large radius.
- `PSFSpec.kernel` normalizes the kernel to unit sum; odd dimensions are
  required.
- [`tests/test_psf_transport_invariants.py`](https://github.com/astroai/torchsky/blob/main/tests/test_psf_transport_invariants.py)
  checks orientation, calibration/render agreement, boundary loss, interior
  flux, variance, adjoints, and gradients against an independent dense
  transport matrix. It does not certify continuous optics, sub-pixel sampling,
  or omitted wings.

## Orientation and Edge Loss

A kernel with 30 per cent of the light one pixel to the right of the centre
puts it to the right of the star in the rendered image; a star at the right
edge loses that 30 per cent; a flat sky darkens by the same amount in the edge
column.

<!-- docs: run -->
```python
import torch

from torchsky.field import PSFSpec
from torchsky.map.operators import apply_psf_spec

kernel = torch.zeros(3, 3, dtype=torch.float64)
kernel[1, 1] = 0.7
kernel[1, 2] = 0.3                                # response at dx = +1, dy = 0
psf = PSFSpec.kernel(kernel)

star = torch.zeros(9, 9, dtype=torch.float64)
star[4, 4] = 1.0
image = apply_psf_spec(star, psf)
assert float(image[4, 5]) == 0.3                  # the stamp's orientation is kept
torch.testing.assert_close(image.sum(), torch.tensor(1.0, dtype=torch.float64))

edge_star = torch.zeros(9, 9, dtype=torch.float64)
edge_star[4, 8] = 1.0
torch.testing.assert_close(apply_psf_spec(edge_star, psf).sum(), torch.tensor(0.7, dtype=torch.float64))

flat = apply_psf_spec(torch.ones(9, 9, dtype=torch.float64), psf)
assert float(flat[4, 0]) == 0.7 and float(flat[4, 4]) == 1.0
```

## Recipes

### Import a Kernel From Another Package

- **A measured star stamp** or a PSF model image (PSFEx, WebbPSF/STPSF,
  photutils ePSF evaluated on the pixel grid) is already an impulse response:
  pass it to `PSFSpec.kernel` unchanged.
- **A cross-correlation weight**, such as a filter stored for direct use with
  `conv2d` or `scipy.ndimage.correlate`, must be rotated first:

```python
# fragment: weights is a 2-D cross-correlation array from another pipeline
from torchsky.field import PSFSpec

psf = PSFSpec.kernel(weights.flip(-2, -1))
```

Record which convention an imported calibration used alongside the model.

### Estimate the Local Sky Around a Calibration Star

Extract a cutout that extends beyond the pixels used to fit the star. Use
[`fit_local_background_planes`](../reference/map-operators-background.md#torchsky.map.operators.background.fit_local_background_planes)
with a mask that selects the outer sky pixels. Exclude the target's wings,
neighboring sources, and bad detector pixels. The fit uses each selected
pixel's inverse variance and clips residual outliers. Use `valid` to screen
out cutouts with insufficient or degenerate sky support.

The fit returns a sky level at the cutout center and slopes along detector
columns and rows. Evaluate this plane on the source footprint using offsets
from the same center. To carry the sky uncertainty into photometry, use the
full three-coefficient covariance as a prior on the residual sky plane.
Uncertainty in these coefficients correlates the predicted sky between
pixels. The covariance assumes independent noise on the sky pixels and
conditions on the final clipping mask.

### Measure Stellar Flux with a Sky Constraint

Use [`fit_stellar_fluxes`](../reference/map-operators-stellar-photometry.md#torchsky.map.operators.stellar_photometry.fit_stellar_fluxes)
on a batch of centered inner cutouts after subtracting the measured planes.
Pass the matching sky covariance in the same pixel coordinate system.
The fit solves for a signed flux and a correction to the plane on each
footprint. The full covariance constrains these corrections. For a profile
normalized within the stamp the amplitude refers to the stamp. To infer
total flux, supply a profile with the appropriate encircled-energy fraction.

Zero weights exclude defects. For Gaussian errors the returned flux
variance includes uncertainty from the independent plane measurement,
conditional on the supplied templates and pixel weights. Set `huber_delta`
to downweight large standardized residuals. This applies a fixed number
of reweighting steps and leaves the sky constraint unchanged. Inspect the
final pixel weights and check stability against more steps. The robust fit
does not report a Gaussian variance. Treat blended neighbors explicitly
when their signal overlaps the PSF core.

For small position or shape errors, pass
`profile_modes=stellar_shape_modes(profile)`. The fit then models the
sky-subtracted pixels as \(f p + \sum_k a_k m_k + B b\), with free mode
amplitudes \(a_k\) and the same Gaussian sky constraint on \(b\). The
reported Gaussian flux variance includes the uncertainty from fitting
these amplitudes. The first two modes describe translations toward
increasing column and row. The next three describe changes in width
and anisotropy. Use only the first two with `modes[:, :2]` to fit shifts
alone. To supply empirical residual templates, use shape
`(batch, modes, height, width)` and remove each template's integrated
response to keep the same flux convention.

The built-in modes are centered differences on the native pixel grid
with zero padding. Each difference (d) becomes
\(d - p \sum d / \sum p\) before any masking. This keeps the model's
stamp integral fixed as the amplitudes change. Use a stamp that contains
the relevant wings. This linear approximation is local. Large offsets,
strong blends and undersampling can require refitting the scene or
evaluating the original continuous PSF at a new position.

### Estimate Background from Scene Residuals

Use [`fit_iterative_stellar_scene`](../reference/map-operators-stellar-photometry.md#torchsky.map.operators.stellar_photometry.fit_iterative_stellar_scene)
when the list of neighbours is uncertain. Start with a mesh or independent
sky already subtracted. Supply the target profiles as signed columns and
trial neighbours as a bank of native responses. For blind subtraction use
an empty signed design with shape `(B, N, 0)`. Each iteration adjusts one
neighbour per patch while refitting all signed coefficients. A previously
selected neighbour can lose flux. A threshold calibrated on independent
null searches controls the admission of new sources.

With `iterations=9` and `background_updates=(3, 6, 9)`, hold the sky
fixed for three source passes at a time. Estimate the correction from
residual pixels with all provisional stars removed. Pass
`background_mask` to limit sky information to the periphery or other
trusted pixels. Optional Cauchy weights limit the influence of large
residuals on the sky. A final update refits the signed amplitudes but
leaves the neighbour bank frozen until the next source pass. Compare
with `background_updates=()` on the identical pixels. The schedule is an
experiment setting. Validate it for the actual sampling and crowding.

To recalibrate sky templates, reshape `stellar_residual` from independent
calibration patches back into complete stacks for `learn_background_templates`.
It retains the sky signal. Exclude incomplete stacks from learning because
masked entries in this output are zero. Re-estimating a basis from the
science sample would compromise a held-out comparison.

Use [`profile_scene_background`](../reference/map-operators-stellar-photometry.md#torchsky.map.operators.stellar_photometry.profile_scene_background)
when the data constrain a common background across several patches.
Give each native pixel to one patch. Include the responses of all stars
contributing to it, even if their centers lie outside the patch. Subtract
independently calibrated additive terms once, in the delivered pixel units.
At fixed geometry and variance, each patch has a local scene design and a
background design. The former can include local gradients or neighbor
profiles. The latter can encode focal-plane coordinates or exposure labels.

The fit whitens and projects **both** the data and the shared templates
off each patch's scene design. It solves for the background from the
projected residuals and refits the scene at that solution. This preserves
the joint weighted least-squares solution even where sky and star
templates overlap. A shared constant and a free constant in every patch
would be degenerate. Remove that redundancy or supply an independent
measurement before fitting.

To link a source across visits, concatenate the visits along the pixel
axis and give its column the appropriate response in each visit. Include
separate flux columns for variable sources. To test repeatability, keep
the two evaluated fluxes independent. The returned covariance assumes
known independent pixel variances and fixed templates. It excludes source
selection, missing neighbors and PSF error. Use an appropriate likelihood
for correlated pixels, count data or nonlinear detector responses.

### Calibrate a response across repeated observations

Use [`fit_shared_response`](../reference/map-operators-stellar-photometry.md#torchsky.map.operators.stellar_photometry.fit_shared_response)
when the shape correction is shared but the stars, their neighbours and
the local sky terms differ by patch. Stack each patch's visits along its
pixel axis. With source fluxes $f_b$, local sky coefficients $s_b$ and
common calibration $c$, the model in patch $b$ is

$$
\mu_b = \left(P_b + \sum_k c_k D_{bk}\right) f_b + T_b s_b.
$$

Pass the nominal source and sky columns together as `scene_design`.
The shape of `response_modes` is `(patches, pixels, sources, modes)`.
Supply the derivative of each source column in the same pixel units as
the nominal response. Fixed columns such as sky levels and gradients come
last. A shared source flux has one column spanning all visits. A variable
source can have multiple columns with different exposure selectors or
time functions. Include those same functions in its response modes.

For a PSF correction, fix the flux scale and origin before constructing
the modes. A multiplicative change in every exposure is degenerate with
free fluxes. Anchor one visit when fitting a relative scale. Construct
flux-conserving shape modes on the complete response before masking
pixels. Normalizing on a cropped stamp defines a stamp flux and cannot
recover light outside that aperture.

The fit solves for the local coefficients, projects the calibration
derivatives off those local columns, and refits the full scene at each
trial calibration. Inspect `loss_history` for progress. The returned
covariance uses the final joint Jacobian. Residual curvature and errors
in the assumed PSF family can matter even when the fit has full rank.
To test transfer, freeze the calibration and measure independent fluxes
on separate stars. Compare the paired fluxes and held pixels, including
the tails of each distribution.

### Learned Kernels and Checkpoints

`ConditionedKernelPSF` learns non-negative unit-sum basis kernels mixed with
convex weights that depend on detector position, wavelength, and time, so it
conserves interior flux by construction. Its `effective_kernels` are returned
in stamp orientation, the same as the normalized star stamps used by
`PSFCalibrationTerm`. A checkpoint trained against images rendered under a
cross-correlation convention needs `raw_kernels` (and, for
`ExtendedResidualKernelPSF`, `baseline_kernel`) rotated by 180° over the last
two dimensions; one calibrated directly on star stamps does not.

### Low-Rank Chromatic PSFs Are Different

`PSFSpec.learned_lowrank` and `LowRankChromaticPSF.filter_image` blend
stationary filtered images by **output** position. Their row response
(uniform sky) is one in the interior, but their column sums (point-source flux)
are not one in general. Do not use them where a source-flux claim is needed;
use a source-conditioned kernel PSF instead.

### Wide Kernels at Constant Cost

A dense stamp that reaches 200 pixels costs `conv2d` work proportional to its area, which is out of reach
for an image of a few thousand pixels. `NestedKernelPSF` takes the PSF as a **kernel field**, a function of
the offset `(dx, dy)` in pixels, and splits it into concentric shells. Shell `l` is sampled on a grid of
pitch `2**l` pixels with a fixed number of nodes, so the core is kept at full resolution and each wing is
carried at a pitch matched to its radius; the cost grows with the number of shells (the logarithm of the
extent), not with the area. It obeys the contract above: the stamp is an impulse response, rendering is the
convolution `y[p] = sum_q K[p - q] x[q]`, the image is zero outside the detector, flux falling off it is
lost, the adjoint is the exact transpose, and the unit-sum kernel conserves the flux of an interior source.

Three things are different from `apply_kernel2d`, and are tested:

- The result matches a dense stamp to an interpolation error, not to round-off: about 4e-5 of the peak
  for a point source or a smooth source and 2e-4 for white noise (the worst case, because its power lies at
  the pixel scale, which coarse shells cannot carry) for a 2-pixel core with a power-law wing to 200 pixels.
  The only sharp structure of the kernel must lie inside half of `core_half_width` pixels.
- The operator is not exactly shift-invariant: the response of a source depends, at the 3e-5 level of the
  peak, on its position modulo the coarsest pitch. `effective_kernels` returns the stamp for each source
  position; the rendered image is exactly the scatter of those stamps.
- Kernels must be non-negative (the field is normalised to unit sum for every region node), and coordinates
  must be a unit-pitch detector grid, because the pooling lattices are anchored to detector coordinates. That
  anchoring makes tiled rendering with the halo `kernel_size // 2` reproduce the untiled image to round-off.

<!-- docs: run -->
```python
import torch

from torchsky.map.operators import NestedKernelPSF


def field(offsets, condition):
    """Density per pixel^2 at offsets [P, 2] = (dx, dy); one row per region node."""
    r2 = (offsets**2).sum(-1)
    core = torch.exp(-r2 / 3.0)  # FWHM about 2 pixels
    wing = 0.02 * (1.0 + r2 / 9.0) ** -1.5  # power-law wing
    return (core + wing)[None]


psf = NestedKernelPSF(field, core_half_width=16, extent=100.0)  # 4 levels: pitch 1, 2, 4, 8
y, x = torch.meshgrid(torch.arange(256.0), torch.arange(256.0), indexing="ij")
kwargs = {"spatial_x": x, "spatial_y": y, "wavelength": 0.5}

star = torch.zeros(256, 256, dtype=torch.float64)
star[128, 128] = 1.0
image = psf(star, **kwargs)
assert psf.num_levels == 4
assert abs(float(image.sum()) - 1.0) < 1e-9  # unit flux, wings included
assert float(image[128, 128]) > float(image[128, 132]) > float(image[128, 178])

edge = torch.zeros(256, 256, dtype=torch.float64)
edge[128, 255] = 1.0
assert 0.5 < float(psf(edge, **kwargs).sum()) < 0.9  # flux off the detector is lost, not renormalized

other = torch.rand(256, 256, dtype=torch.float64)
lhs = (psf(star, **kwargs) * other).sum()
rhs = (star * psf.adjoint(other, **kwargs)).sum()
assert abs(float(lhs - rhs)) < 1e-10 * abs(float(lhs))  # adjoint is the exact transpose
```

### Render Items Through a Tabulated PSF (Experimental)

`torchsky.experimental.render` renders many Gaussian and point items through a tabulated PSF with shape
modes, at a cost set by the image size rather than the number of items. Each item is placed on an
oversampled grid as a small Gaussian. One FFT per PSF mode then convolves all items with a kernel
deconvolved by that placement. The flux of an item does not depend on its sub-pixel position, and items
outside the image leave no periodic ghost. The backward pass is the exact transpose, with closed-form
gradients for centres and covariances. The module is experimental: its names may change without notice.

<!-- docs: run -->
```python
import torch
from torchsky.experimental.render import PSFModes, Renderer

psf = PSFModes.gaussian(1.2, oversample=4, half_width=8, shape_modes=True)
renderer = Renderer(psf, (64, 64))

centers = torch.tensor([[20.3, 31.7], [40.0, 12.5]], dtype=torch.float64, requires_grad=True)
shape = torch.tensor([[[0.0, 0.0], [0.0, 0.0]], [[9.0, 2.0], [2.0, 4.0]]], dtype=torch.float64)
flux = torch.tensor([[100.0, 0.0, 0.0], [250.0, 3.0, -2.0]], dtype=torch.float64)

image = renderer(centers, shape, flux)
assert abs(float(image.sum()) - 350.0) < 1e-3
image.square().sum().backward()
assert centers.grad is not None and centers.grad.shape == (2, 2)
```

`TiledRenderer` takes the same arguments plus a tile size, and renders a large image tile by tile with only
the items that reach each tile. `kernel_gradient` and `set_kernel` learn the compact kernels from data while
keeping each sub-pixel phase at unit flux and the PSF centroid at zero.

### Learn a Native ePSF From Blends

`fit_crowded_field` discovers point sources from native pixels with a supplied
effective PSF and a geometric grid of trial positions. It refines the
positions and fits the fluxes jointly across exposures. Use
`fit_crowded_epsf` to also learn the shape of a shared `SplinePixelResponse`
after that discovery step. Its spline masses represent a continuous density
before pixel integration. The model integrates each native pixel analytically.
Its mass sum and continuous photocentre fix the throughput and translation
conventions. Sources can overlap throughout the calibration fields.

Supply calibrated native stamps with diagonal Gaussian variances and a
mapping from shared reference coordinates to each detector. Use a common
photometric convention and passband. Choose disjoint patches where the
calibration is valid. The source count is discovered with the starting PSF
and held fixed by default. Set `rediscovery_rounds` to rerun the search
with the learned PSF and accept changes that improve chi-square plus the
declared per-source penalty. Use independent fields to set the
discovery threshold and measure completeness, false detections and aperture
energy. Choose the spline support large enough for the wings you intend to
measure.

### Confirming a companion on independent pixels

Use `fit_crowded_companions` with a primary position and candidate companion
positions from a discovery exposure. The function profiles the weighted
native-pixel residuals over shared stellar fluxes and sky terms. It fits a
one-star scene first, then tries each fixed companion position separately.
The primary can move within the same coordinate bounds under either model.

The result keeps the primary fit and the best improving pair as separate
profiles. Unidentifiable and numerically failed trials are recorded by input
index. Candidates with nonpositive flux at the starting centroid have their
own diagnostic. A failed companion leaves the primary and any other viable
trials available. The reported chi-square gains compare the primary with the
sky-only fit and the selected pair with the primary. Choose both detection
thresholds using independent null scenes matched to the search procedure.

### Measuring a variable star in a blend

Once positions are fixed, `profile_crowded_field` can fit a variable
source without freeing every neighbour on every visit. For E exposures
and N sources, pass `flux_modes` of shape `(E, N, K)`. The incident flux
on visit e is `fit.flux + flux_modes[e] @ fit.flux_mode_coefficients`.
The fit solves for the N baseline fluxes and K extra amplitudes together
with the backgrounds. Set `return_flux_covariance=True` for their joint
covariance in that order. It conditions on the positions and responses.

For example, let star 0 vary freely on three visits. Use two columns
with values `[0, 1, 0]` and `[0, 0, 1]` across visits for that star,
and zeros for every neighbour. Its baseline is the first visit's flux.
The fitted amplitudes are changes relative to that visit. A specified
light curve needs only one column. Keep the constant component out of
the mode span or the flux design will be singular. Mode values must
follow the exposure and source ordering, including when permuting visits.

This small-patch solve fits signed amplitudes, including negative changes.
Use an independent detection sample when measuring selected sources.
The default discovery step uses shared fluxes and can miss transients.
To search for variability during discovery, supply `temporal_basis` to
`fit_crowded_field`. Each column gives a function of visit, for example
the sine or cosine of phase for a specified period. The search fits all
columns independently at every candidate position and refits them as
centroids move. For a nonempty result, reshape `flux_mode_coefficients`
to `(N, K)` and multiply by the transpose of the basis to get changes
relative to each baseline. Discovery requires a positive baseline and
by default rejects fits with negative flux at any observed visit. This
can discard a real source in a faint state. Use
`allow_negative_visits=True` to test that selection effect. Either way,
the fixed-position profile still returns signed estimates.
Before limiting the number of trial positions, discovery checks the
updated fluxes of every existing source as well as the new candidate.
For example, if a proposed companion would force the primary negative
in one exposure, the next feasible candidate can still be refined.
Recalibrate the threshold on independent null images for each search,
including any trials over periods.

Predicting an unseen visit requires a specified time model or separate
data for estimating that visit's amplitude.

### Discovering stars above an unresolved population

Use `unresolved_xy` and `unresolved_variance` in both
`fit_crowded_field` and `profile_crowded_field` when faint emitters
contribute fluctuations shared by the visits. The first array is a
quadrature grid in reference coordinates. Its rows need no detected
counterparts. The second gives the variance of the total incident flux
in each cell, in squared flux units. For independent Poisson populations
with differential number density \(n_j(f)\) per unit area and flux, use

\[
V_j = \Delta A_j \int_{\rm unresolved} f^2 n_j(f)\,df .
\]

Model the corresponding mean separately, either by subtracting a
rendered prediction or using the fitted sky columns. Include measurement
noise from those photons in the stamp variance. Exclude the population
fluctuations from that variance to avoid counting them twice. Extend the
grid beyond the footprint, check convergence with cell spacing and halo
extent, and calibrate the second moment on independent fields with the
same resolved-source selection.

For stacked native responses \(H\) and measurement variance \(N\), the
fitter uses \(C=N+H\,\mathrm{diag}(V)H^T\). A source too faint to resolve
can influence many pixels and exposures. The off-diagonal blocks describe
that shared signal. Source search, refinement and the fitted offsets and
diffuse modes all use the same covariance. Use
`return_flux_covariance=True` on a fixed-position profile for the
conditional flux covariance, including the cost of fitting the sky.
Selection and response calibration introduce additional uncertainty.

For additional correlated residuals, pass `covariance_factors` as a
sequence of native arrays with shape `(H, W, K)`, one per exposure.
Column \(k\) must represent the same fluctuation across visits. Stack kept
rows into a matrix \(F\). Its covariance contribution is \(F F^T\).
The factors allow negative pixel values and dependent columns. They
represent random variation around the mean. Use `background_templates`
for deterministic components with free amplitudes.

For example, to mix physical and empirical covariances with empirical
weight \(0 \leq a < 1\), collect \(K>1\) independently calibrated
residual stacks on matched native grids. Subtract their sample mean at
each pixel. Multiply these columns by \(\sqrt{a/(K-1)}\). If the stacks
already contain the same measurement noise and population fluctuations,
multiply both the stamp variances and `unresolved_variance` by \(1-a\)
to avoid counting either twice. Choose the weight on independent data.
Check that stellar light and unmodelled PSF errors in the calibration set
do not dominate the inferred variance.

The population model uses second moments. Sparse bright interlopers,
variable stars and correlations between sky cells can invalidate the
Gaussian approximation. Calibrate search thresholds on independent null
patches with the relevant fluctuations. Hold covariance fixed when
comparing chi-square. For variance calibration, the
[fluctuation likelihood](#fit-surface-brightness-fluctuations-across-dithers)
also accounts for the determinant. Use bounded patches. Cell rendering
is chunked, but a dense pixel covariance still limits patch size.

### Searching against structured emission

Use [`split_background_gain`](../reference/map-operators-background.md#torchsky.map.operators.background.split_background_gain)
to measure how well two independent samples of a sky residual predict
each other. For each visit subtract the shared scene and a preliminary
sky fit. Pass matched residual pairs and calibration weights along the
last axis. The gain minimizes the sum of squared prediction errors in
both directions. Apply it to one split to predict the other. For the
mean of equally noisy independent splits use `averaged=True`. Freeze
the gain before applying it at science positions. Residual starlight,
registration errors and detector correlations can all inflate the gain.
Check flux transfer and repeatability on independent data.

Use [`learn_background_templates`](../reference/map-operators-background.md#torchsky.map.operators.background.learn_background_templates)
to calibrate modes on patches held apart from the science targets. Each
training row stacks the same visits on their native grids. Group patches
by response and dither geometry. A single row of the source bank predicts
one star at a trial sky position through every visit. Include offsets,
pixel integration and relative throughput. Pass a bank and a peak budget
to remove bright stars greedily, or supply residuals from a previous
scene fit and omit the bank. A positive projection threshold can stop
subtraction before the budget is reached. Calibrate it against empty
and structured fields with the same noise and search grid.

The learner removes one spatial constant per visit and fits the principal
directions of the centered residuals across patches. It accepts a single
tensor or a stream of batches, retaining a dense scatter matrix for one
patch stack. Use complete calibration patches in comparable noise units.
Masking a training pixel by zero filling would introduce a false feature.
Evaluation stamps can use the fitter's normal masks. Choose the rank
on separate validation fields using flux errors and false companions.
Check for stellar light in the learned modes. An incomplete foreground
fit can teach the background estimator to remove faint stars.

Set `CrowdedFieldExposure.background_templates` to a tensor of shape
`[H, W, K]` in each visit. Column $k$ predicts the change in native pixels
for one unit of the same coefficient in every visit. For example, project a
diffuse sky map through each visit's geometry, spectral response, optics
and pixel integration. A fringe template instead lives on the detector.
Supply zeros in visits where a mode is absent. Each exposure already has
its own fitted constant. The fitted map in visit $e$ is
`fit.background[e] + templates[e] @ fit.background_coefficients`.
Use fixed templates for a single response per exposure. When optimizing
the response, regenerate the sky templates at every trial. The separate
surface brightness fluctuation likelihood supports constants only.

For a linear response $H$, $H(s+b)=Hs+Hb$ exactly. Replacing $Hb$ with
a plane or using the unblurred sky can bias even noiseless fluxes. If the
detector response $D$ is nonlinear, apply it to the combined incident light.
The interaction $D(s+b)-D(s)-D(b)+D(0)$ generally survives perfect
knowledge of $b$. Use a scene-conditioned response or evaluate the full
measurement model in that case. Fixed linear templates alone cannot describe
the interaction.

For a fixed candidate, fixed Gaussian variances and one response per visit,
let $r$ be the whitened residual under the current fit. Project the whitened
candidate off the other source columns, offsets and shared templates to
obtain $v$. The one-sided profile likelihood ratio statistic for a new
nonnegative flux is $q_0=\max(0,v^T r)^2/(v^T v)$ when $v$ is identifiable
and existing fluxes are unconstrained. The search checks joint positivity
and can subsequently move centroids. Calibrate the entire search, including
these steps, on independent null fields. Measure sensitivity with injections
made **before** background estimation. A free mode identical to a stellar
response makes the corresponding source unidentifiable.

Use `CrowdedFieldExposure.response_alternatives` when independent calibration
supplies several plausible effective PSFs. All alternatives and the nominal
response must share one aperture or total-flux convention. The search and
refinement minimize the mean profiled chi-square across responses with one
catalogue and one flux per source. For whitened, background-projected
templates $A_k$ and data $y$, the mean square is
$\Vert y-\bar A f\Vert^2 + \operatorname{mean}_k\Vert(A_k-\bar A)f\Vert^2$.
The second term penalizes large fluxes whose predicted wings disagree on the
kept pixels. Any source that is equally poorly measured across all responses
still needs more data or external flux information. Measure completeness
and false detections on independent injections before setting a threshold.

For close blends, `max_topology_steps` enables joint split, merge, and
removal proposals after the greedy source search. The fit records accepted
moves. Proposals must reduce the profiled chi-square plus the per-source
penalty. Tune the penalty on independent development fields.

Use `BilinearSplinePixelResponse` to learn four shapes across a declared
rectangle in absolute detector coordinates. Pass it to the same
`fit_crowded_epsf` entry point. Each source mixes corner responses at
its own detector position after registration. Mass and photocentre are
fixed separately at each corner. Train on patches spanning the detector
and check coverage on reserved patches before interpreting variation.
The represented mass is a flux convention. Independent calibration is
needed to measure absolute throughput and wings beyond the support.

For a nested comparison, pass the stationary result as `stationary_fit`
to the bilinear fit on the same fields in the same order. The fitter copies
the stationary mass to all four corners and re-solves the linear fluxes and
backgrounds at its fitted centroids. This makes the stationary prediction an
eligible solution even when the spatial optimizer stops early. Set
`spatial_regularization` to penalize differences among corner masses. For a
corner $c$ and spline basis element $k$, let $m_{ck}$ be its mass and
$\bar m_k$ the mean over corners. The optimized objective is
$\chi^2 + \lambda \sum_{c,k}(m_{ck}-\bar m_k)^2$, where $\lambda$ is
`spatial_regularization`. Select the weight on development exposures with a
fixed spline grid and flux convention. The fit reports the data chi-square.

### Fit an Extended Power-Law Halo

`CauchyPixelResponse` in `torchsky.map.operators.epsf` integrates a circular
Moffat profile with exponent 3/2 over each native square pixel. For scale
\(a>0\) in pixels, the density is \(a/[2\pi(a^2+r^2)^{3/2}]\). It falls
as \(r^{-3}\). Combine its pixel fractions with a calibrated core using
nonnegative mixture weights. The profile has unit total flux, and a finite
aperture misses light even when its radius is many times the scale. Report
encircled energy or moments at a stated aperture since the unweighted
second moment on the infinite plane diverges.

### Fit Surface-Brightness Fluctuations Across Dithers

Use `torchsky.catalogs.surface_brightness_fluctuation_nll` for small
patches of an unresolved population observed repeatedly in one passband.
Subtract the predicted smooth galaxy and resolved sources in each native
exposure. Put the residuals, measurement variances and masks in
`CrowdedFieldExposure` objects. Include photon and read noise in those
variances. The unresolved population contributes a separate covariance.

For independent sky cells of expected incident flux \(g_j\) and common
fluctuation flux \(\bar f\), let \(H_e\) map those cells into kept native
pixels of exposure \(e\). The covariance blocks are

\[
C_{ef} = \delta_{ef} N_e + \bar f H_e\,\mathrm{diag}(g)\,H_f^T .
\]

Each exposure uses its own pixel-integrated PSF and reference-to-detector
mapping. Dithers see the same unresolved stars. The off-diagonal blocks
retain that shared variance. Supply cell centres in reference coordinates
and multiply the intrinsic surface brightness by each cell's area to get
`mean_flux`. Include cells outside the observed footprint and check
convergence in both cell pitch and halo extent.

The returned negative log likelihood includes the log determinant and
removes one constant sky level per exposure. Evaluate it on a vector of
trial fluctuation fluxes or differentiate a scalar trial with respect to
flux and PSF parameters. The Gaussian likelihood is conditional on a
fixed smooth model, masks and measurement noise. Calibrate the PSF and
its flux convention independently since the fluctuation signal depends
on the square of the response. The dense solve scales cubically in total
kept pixels. Use bounded patches and account for shared stars when
combining adjacent patches.

### Adapt an Empirical ePSF to a New Exposure

`fit_visit_epsf` uses fixed source scenes on disjoint native calibration
stamps to estimate a shared detector translation and multiplicative flux
scale. It profiles the flux scale and per-stamp constant backgrounds for each
trial. With `fit_shape=True` it also adapts the shared spline masses, keeping
the throughput, photocentre and available support of the initial calibration.
The photocentre convention lets the detector translation carry the mean
pointing change. `shape_regularization` shrinks mass changes toward the
initial calibration. The reference fluxes and centroids must be on a common
passband and astrometric frame across the stamps.

To predict other native pixels of the same exposure, add the returned
`shift_xy` after mapping celestial positions to the detector and multiply
source fluxes by `gain` when rendering with the returned `response`. The
returned background values belong to the calibration stamps. Use independent
patches to check predictive improvement and the limits of a shared exposure
correction.

### Deform a Shared Template

`AffineGaussianMixtureResponse` takes a shared template of weighted
Gaussian components and a differentiable mapping from source position to
a two-dimensional transformation. A single component gives a rotated
elliptical Gaussian. With a learned multi-component template the field
transformation can change width and ellipticity while the template carries
asymmetric structure. Fit parameters on training pixels and reserve
independent phases and field positions. A fitted template and a freely
fitted warp require a reference convention for template centre and scale.

The renderer transforms each component's mean and covariance before
integrating over native square pixels. Its one-dimensional quadrature
uses analytic conditional-normal probabilities. Increase the integration
order to check convergence for narrow, strongly elongated profiles.
`CrowdedFieldExposure` accepts this response for native scene fitting
through `SourceConditionedPixelResponse`.
[Affine response reference](../reference/map-operators-affine-psf.md)

### Learn a Neural ePSF from Pixels

`EmpiricalNeuralPSF` predicts positive spline masses using a small MLP.
It learns the response from native pixel samples through an analytic pixel
integral. The core starts with uniform knot weights by default. Use
`initial_core_sigma` to start with Gaussian knot weights at a scale in
native pixels estimated from calibration stars. The model can receive
absolute detector position and extra metadata, such as a normalized
wavelength or an embedding learned from other visits. Conditioning stays
in the computation graph. Learned shapes have a fixed represented mass
and centred spline basis; widths and asymmetries come from training
images. Certify the response against withheld positions, conditions, and
subpixel phases. Test transfer on independent datasets with the same
target calibration sample and update budget as a fit from scratch.

For a single grid you can supply `reference_mass_yx` with positive relative
spline masses on the chosen knot grid. At initialization the response has
these masses normalized to unit sum. For reference masses $q_i$ and network
outputs $r_i$, the learned masses are
$\operatorname{softmax}_i(\log q_i + r_i\sqrt{\max_j q_j/q_i})$.
This scaling lets the optimizer move faint wings with smaller parameter
changes. Choose the minimum positive reference mass using calibration
noise and validate the enclosed flux and photocentre on independent stars.
A stack of observed pixels can seed the reference after resampling onto
the knot grid. It already contains the pixel response, so refit the
pre-pixel spline masses to the native observations before scientific use.
This option replaces `initial_core_sigma` and requires a single grid.

For a mosaic, pass focal-plane coordinates in `condition` and keep the
pixel and source coordinates in the native detector frame. Set
`detector_count` to the number of detectors in the calibration roster and
pass their integer indices through `detector_index`. Each detector learns
an offset in shape modes shared by the full camera. The offsets start at
zero and have zero mean across the roster. Add a weighted
`detector_deviation_penalty()` to the pixel loss to shrink those offsets
toward the shared response. Select the weight on calibration or development
stars and reserve independent stars across the mosaic for evaluation.

For example, stack normalized chip coordinates $u,v$ and the terms
$u^2, uv, v^2$ in the first five columns of `condition`. Set
`detector_feature_indices=(0, 1, 2, 3, 4)` to let those five terms have
different coefficients on each chip. The detector offsets and each set
of slopes have zero mean over the roster. They act in the shared hidden
space before the output projection and mass normalization. This keeps
the number of additional coefficients proportional to the hidden width
per detector and feature. Use a detector index per exposure and chip
when the same detector needs different spatial gradients on each visit.
Such indices cannot predict a new visit without calibration.

For a rectangular stamp, `model.pixel_grid(x, y, source_xy, ...)` accepts
one-dimensional arrays of pixel centres and a batch of source positions
with shape $(N,2)$. It returns $(N,H,W)$ when the axes have lengths $W$
and $H$. Each axis and the metadata can also carry batch dimensions.
The operation is $W_y M W_x^T$ for the full two-dimensional knot mass
matrix $M$ and the per-axis spline integrals $W_x,W_y$. Only the pixel
integrals separate. The response can include rotation, asymmetry and
spatial variation. Use `pixel_fractions` for sparse samples.

Set `wing_knot_shape` and `wing_knot_spacing` to fit a wide, coarse grid
alongside the finely sampled core. The same conditions control both grids.
A softmax over all core and wing knots conserves their combined mass, and
the joint centre of mass anchors the response. Each grid integrates into
the native pixels at its own spacing. Use wide bright-star stamps and
crowded scenes to constrain wing mass. A finite stamp retains its missing
flux, and the fitted PSF has finite support set by the grids.
[Neural ePSF reference](../reference/map-operators-empirical-psf.md)

### Integrate Wavelength and Exposure Time

`IntegratedPixelResponse` combines native responses at explicit wavelengths
or times. Supply photon weights that include the bandpass and integration
measure. For a trail, supply the native detector displacement and shutter
weight at each time node. For a spatially varying ePSF, use absolute detector
and reference source coordinates through `pixel_fractions`. At each node the
source moves through the PSF field while the detector pixels stay fixed.
An exposure object can bind one of these responses
per detector stamp. Detector effects that depend on total illumination act
on the combined scene.

`InterpolatedSpectralPixelResponse` interpolates individually calibrated
monochromatic responses, including their throughput, before native band
integration. Pass it to `NativeQuadratureResponseOp` with explicit spectral
weights and wavelength measures. It requires wavelengths inside the
calibrated knots. A broadband fitted ePSF is one response for its band and
calibration spectra. [Native response reference](../reference/map-operators-continuous-response.md)

`local_gaussian_query_uncertainty` reports local uncertainty in flux ratios,
aperture energy or other scalar measurements from a whitened joint Jacobian.
Include derivatives for fitted centroids, backgrounds, and response
parameters. Append rows for independent calibration evidence. An infinite
standard error indicates that the linearized data leave a relevant direction
unconstrained. Coverage after source selection needs independent injections
or repeated measurements.

### Coherent Pupil Propagation

`fraunhofer_image` propagates a sampled pupil amplitude and an optical path
map in metres. Batch the path maps to represent AO residual wavefronts.
For coronagraphy, supply the focal-plane amplitude mask, Lyot stop, and
incident source direction. The function returns the complex field and its
direction-cosine axes. Image energy is the squared modulus. Propagate each
wavelength and wavefront state on its own grid, then integrate intensity over
common detector footprints with the source spectrum and shutter weights.
Pad and refine the pupil grid until the result resolves the structure in
the optics and the science statistic. [Wave-optics reference](../reference/map-operators-waveoptics.md)

`FocalPlanePSF` integrates optical bin energies over axis-aligned physical
pixel footprints. The ideal conversion from a Fraunhofer grid uses declared
focal length and incident reference energy. For a measured focal map,
supply physical bin edges. Integration assumes uniform intensity per optical
bin and uniform sensitivity per query rectangle. Refine the optical sampling
to test that approximation. Use `hybrid_psf_mass` to tilt the core or move a
bounded portion of its energy into a positive wing template on the same grid.
These operations preserve the represented energy before detector cropping.
[Optical pixel integration](../reference/map-operators-psf-optical.md)

Use `propagate_angular_spectrum` for scalar free-space propagation between
parallel planes with the same sample pitch. It keeps the square-root
longitudinal wavevector and the decay of evanescent modes. This preserves
high-angle phase shifts that the quadratic Fresnel approximation drops.
The returned field uses a phase reference with the common carrier factored
out. Restore the carrier before combining different path lengths in a
coherent sum. Refine the pitch and pad the grid until the science result
converges for the aperture or beam. [Wave-optics reference](../reference/map-operators-waveoptics.md)

### Include Readout in a Source Response

`ccd_brighter_fatter` routes the combined scene's newly generated
electrons over shared boundaries using the charge accumulated before each
time step. The bounded reference uses calibrated row and column couplings,
nonnegative rates and closed outer boundaries. Refine the time grid and
verify the response under known illumination. This deterministic model
predicts a conditional charge mean. Stochastic flat covariance needs a
separate model. [Brighter-fatter reference](../reference/map-operators-brighter-fatter.md)

`ccd_charge_transfer` applies one axis of a clocked CCD readout to collected
electrons. It uses supplied trap capacities, release times and initial
occupancy. It returns the image in its original orientation, overscan in
clock order, and a ledger for trapped and unshifted charge. For the second
axis, supply its own calibrated clock and state. This is a bounded
conditional model for unsaturated charge with one effective dwell per
clock. A device calibration and stochastic detector likelihood are separate
inputs. [Charge-transfer reference](../reference/map-operators-charge-transfer.md)

Use `finite_source_pixel_response` with a deterministic mean predictor for
the combined scene. It evaluates the same detector state with and without a
test source and divides the difference by the incident flux. Negative
responses can arise in pixels that lose charge when the source is added.
Run both predictions from the same initial readout state.
[Detector response reference](../reference/map-operators-detector-response.md)

For example, evaluate the variation caused by a source in a two-pixel
CCD reference. The toy calibration is in electron units and is chosen
to show that a nonlinear readout requires the scene background.

<!-- docs: run -->
```python
import torch
from torchsky.map.operators import (
    BrighterFatterCalibration,
    ChargeTrapCalibration,
    ccd_brighter_fatter,
    ccd_charge_transfer,
    finite_source_pixel_response,
)

scene = torch.tensor([[0.0, 60.0]], dtype=torch.float64)
unit_source = torch.tensor([[1.0, 0.0]], dtype=scene.dtype)
collection = BrighterFatterCalibration(0.0, 0.001)
traps = ChargeTrapCalibration(
    capacity_electrons=scene.new_tensor([0.2]),
    capture_scale_electrons=scene.new_tensor([5.0]),
    release_time_s=scene.new_tensor([1.0]),
    dwell_time_s=0.2,
)

def predict(rates):
    steps = rates[None].expand(8, *rates.shape)
    accumulated = ccd_brighter_fatter(steps, 0.125, collection)
    return ccd_charge_transfer(accumulated.collected_electrons, traps).image_electrons

response = finite_source_pixel_response(predict, scene, unit_source, 2.0)
empty_response = finite_source_pixel_response(
    predict, torch.zeros_like(scene), unit_source, 2.0
)
assert not torch.allclose(response, empty_response)
```

For an empirical readout correction, set `history_frames` on the standalone
`GatedResidualOperator` and supply preceding detector frames on every call,
oldest first. Train the linear response on the native measurements before
enabling the residual. Fit and validate on disjoint chronological blocks
when histories overlap. Initialise the residual gate at zero.

## Pitfalls

- **Flipping twice.** Applying `flip(-2, -1)` to a stamp that was already an
  impulse response mirrors the PSF.
- **Edge photometry.** A source within half a kernel width of the edge loses
  flux; mask or model those pixels rather than rescaling them.
- **Kernel support.** A 21-pixel kernel truncates the wings of a bright star;
  the missing light is not in the model.

## See Also

- [Fields](fields.md#learn-the-psf-and-background-in-stages): staged fitting of
  learned PSF and background operators.
- [Likelihoods](likelihoods.md): pixel-integrated PSF responses for native
  star stamps.
- [Formulation](formulation.md#the-observation-model): where the spatial
  response sits in the forward model.
- Reference: [`torchsky.field`](../reference/field.md#torchsky.field.PSFSpec),
  [`torchsky.map.operators.epsf`](../reference/map-operators-epsf.md).
