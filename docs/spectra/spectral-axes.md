# Spectral axes

A **spectral axis** says where each sample of a spectrum sits along the
electromagnetic spectrum. The same axis can be written as wavelength
\(\lambda\), frequency \(\nu = c/\lambda\), photon energy \(E = h\nu\),
wavenumber \(1/\lambda\), or, relative to a rest frequency, as a velocity.
[`SpectralAxis`](../reference/spectral.md#torchsky.spectral.SpectralAxis) holds
the sample values as a tensor together with a FITS spectral type and unit.
It handles `WAVE`, `AWAV` for air wavelength, `FREQ`, `ENER`, `WAVN`,
`VRAD`, `VOPT`, `VELO`, `ZOPT`, and `BETA`. The axis retains the declared
rest coordinate and spectral reference system.

Use this page to hold spectra and cubes in memory, convert axis types, and move
a spectrum onto another grid without losing flux. Shifting a spectrum by a
velocity or redshift is on the [Kinematics](kinematics.md) page.

## How It Works

A spectrograph pixel does not measure the flux density at one wavelength; it
integrates over a **bin** between two **edges**. The sample value is the mean
flux density \(f_i\) in that bin, and the axis value is a representative
**centre**. Moving to new bins must preserve the integral

\[
\int_{e_0}^{e_N} f(\lambda)\,\mathrm d\lambda
= \sum_i f_i\,(e_{i+1} - e_i),
\]

so [`flux_conserving_rebin`](../reference/spectral.md#torchsky.spectral.flux_conserving_rebin)
treats the input as piecewise constant within its bins and computes each output
value as the overlap-weighted mean of the input bins it covers. Inverse
variances are propagated with the same weights. An output bin that reaches
beyond the input range, or overlaps a masked input bin, is marked invalid in the
returned `mask` instead of being renormalized from the part that is covered.

```mermaid
flowchart LR
    C["centres<br/>(axis values)"] -->|"edges(): midpoints,<br/>or explicit bin_edges"| E["input edges"]
    E --> R["flux_conserving_rebin"]
    N["output edges"] --> R
    R --> O["flux, ivar, mask<br/>on the new bins"]
```

Without explicit edges, `SpectralAxis.edges()` places interior edges at the
arithmetic midpoints of adjacent centres and extends the outer bins by half the
neighbouring spacing. Grids that are uniform in \(\ln\lambda\) or
\(\log_{10}\lambda\) (SDSS, MaNGA, many echelle products) have geometric edges
instead, so pass `bin_edges` for them.

## Assumptions and Accuracy

- `flux_conserving_rebin` takes densities per unit of the integration coordinate.
  Use `input_kind="integral"` with a [spectral response plan](responses.md) for
  per-channel counts or other bin-integrated quantities.
- Within a bin the density is assumed constant. Rebinning to coarser bins is
  exact under that assumption; rebinning to finer bins cannot recover structure
  that the input bins averaged away.
- Unit conversions follow the FITS spectral conventions (Greisen et al. 2006,
  FITS-WCS Paper III). `AWAV` air wavelengths are converted to vacuum with the
  Edlén-form refractive index that WCSLIB uses, so values match `astropy.wcs`.
  The flux-conservation identity above is checked in the test suite.

## A Real Spectrum

The SDSS DR16 spectrum of a low-redshift quasar (plate 0751, MJD 52251,
fibre 160) is sampled uniformly in \(\log_{10}\lambda\) with a step of
\(10^{-4}\). Read it with torchfits, give the axis geometric edges, and rebin it
to a linear 5 Å grid:

```python
# fragment: needs spec-0751-52251-0160.fits from
# https://data.sdss.org/sas/dr16/sdss/spectro/redux/26/spectra/0751/spec-0751-52251-0160.fits
import torch
import torchfits

from torchsky.spectral import SpectralAxis, Spectrum1D, flux_conserving_rebin

coadd = torchfits.read("spec-0751-52251-0160.fits", hdu=1)   # SDSS coadd table
loglam = coadd["loglam"].to(torch.float64)                   # log10(wavelength / Angstrom)
flux = coadd["flux"].to(torch.float64)                       # 1e-17 erg/s/cm2/Angstrom
ivar = coadd["ivar"].to(torch.float64)

step = (loglam[-1] - loglam[0]) / (loglam.numel() - 1)
edges = 10.0 ** torch.cat([loglam - 0.5 * step, loglam[-1:] + 0.5 * step])
axis = SpectralAxis(values=10.0 ** loglam, unit="Angstrom", type="WAVE", bin_edges=edges)
spectrum = Spectrum1D(flux=flux, spectral_axis=axis, ivar=ivar, mask=ivar > 0)
assert not axis.is_regular()          # uniform in log(lambda), not in lambda

linear = torch.arange(4000.0, 9005.0, 5.0, dtype=torch.float64)
rebinned = flux_conserving_rebin(flux, edges, linear, ivar=ivar, mask=ivar > 0)
print(rebinned.flux.shape, int(rebinned.mask.sum()))   # (1000,) 1000
```

The same file is used end to end, through the rest frame, dust correction, and
ugriz photometry, in
[`examples/sdss_spectrum_photometry.py`](https://github.com/astroai/torchsky/blob/main/examples/sdss_spectrum_photometry.py).

## Recipes

### Convert Between Wavelength, Frequency, and Energy

Every conversion passes through frequency in Hz. `to_wavelength()` always
returns vacuum Angstrom, so an `AWAV` axis is refracted to vacuum on the way.

<!-- docs: run -->
```python
import torch

from torchsky.spectral import SpectralAxis

axis = SpectralAxis(torch.tensor([3000.0, 5000.0, 10000.0], dtype=torch.float64), "Angstrom", "WAVE")
torch.testing.assert_close(axis.to_energy("eV")[1], torch.tensor(2.4797, dtype=torch.float64), atol=1e-3, rtol=0.0)
print(axis.to_frequency(), axis.to_wavenumber("1/cm"))

h_alpha_air = SpectralAxis(torch.tensor([6562.80], dtype=torch.float64), "Angstrom", "AWAV")
vacuum = h_alpha_air.to_wavelength()
assert 6564.5 < float(vacuum) < 6564.7      # vacuum H-alpha is 6564.6 Angstrom
```

### Rebin Conserving Flux

<!-- docs: run -->
```python
import torch

from torchsky.spectral import flux_conserving_rebin

edges = torch.tensor([5000.0, 5001.0, 5003.0, 5006.0])
flux = torch.tensor([1.0, 2.0, 1.0])
new_edges = torch.tensor([5000.0, 5002.0, 5006.0])

rebinned = flux_conserving_rebin(flux, edges, new_edges)
# Mean density in each new bin: (1*1 + 2*1)/2 and (2*1 + 1*3)/4.
torch.testing.assert_close(rebinned.flux, torch.tensor([1.5, 1.25]))
integral_in = (flux * (edges[1:] - edges[:-1])).sum()
integral_out = (rebinned.flux * (new_edges[1:] - new_edges[:-1])).sum()
torch.testing.assert_close(integral_in, integral_out)

partial = flux_conserving_rebin(flux, edges, torch.tensor([5004.0, 5008.0]))
assert not bool(partial.mask[0])           # extends past 5006: flagged, not rescaled
```

Leading dimensions of `flux` are batches, so a stack of spectra on one grid
rebins in a single call.

### Read an Axis From a FITS Header

[`spectral_axis_from_header`](../reference/spectral.md#torchsky.spectral.spectral_axis_from_header)
finds the spectral `CTYPEn` and returns the axis with the tensor dimension it
belongs to. [`spectral_bin_edges_from_header`](../reference/spectral.md#torchsky.spectral.spectral_bin_edges_from_header)
evaluates the calibrated WCS at channel boundaries. Sampled coordinates
without an explicit edge transform use midpoint estimates. Select an
alternate header with `key` or disambiguate a one-based FITS `fits_axis`.

<!-- docs: run -->
```python
import torch

from torchsky.spectral import spectral_axis_from_header, spectral_bin_edges_from_header

header = {"NAXIS": 1, "NAXIS1": 5, "CTYPE1": "WAVE", "CUNIT1": "Angstrom",
          "CRPIX1": 1.0, "CRVAL1": 5000.0, "CDELT1": 2.0}
axis, dim = spectral_axis_from_header(header)
edges, _ = spectral_bin_edges_from_header(header)
assert axis.values.tolist() == [5000.0, 5002.0, 5004.0, 5006.0, 5008.0] and dim == 0
assert edges[0].item() == 4999.0 and edges[-1].item() == 5009.0
```

Tabular (`-TAB`) and non-linear spectral axes are decoded by the
[WCS](../coordinates/index.md#spectral-and-temporal-axes); pass the decoded
`tables` through the same functions.

Use the full WCS for coupled spatial and spectral coordinates. With
FITS vector-image or pixel-list WCS keywords, `WCS.from_table_header` accepts
the selected column numbers and already-decoded coordinate cells. A vector
image can supply its row-varying Greenbank values with the same named row
mapping. WCS cross-reference labels resolve within that table and row.
Read the header and table with TorchFITS. Axis frame conversions use explicit
FITS metadata or a supplied observer/source velocity and line of sight.

`SpectralReader.read_spectrum_1d` accepts scalar sample rows or a single
vector-valued spectrum row. Specify the coordinate and flux column names.
For a standard-deviation column use `error_col` to produce inverse variance.

### Spectra and Cubes in Memory

[`Spectrum1D`](../reference/spectral.md#torchsky.spectral.Spectrum1D) holds
flux, inverse variance, and a mask (`True` is good);
[`DataCube`](../reference/spectral.md#torchsky.spectral.DataCube) holds an
`(L, H, W)` cube with its spectral axis.

<!-- docs: run -->
```python
import torch

from torchsky.spectral import DataCube, SpectralAxis

axis = SpectralAxis(torch.linspace(5000.0, 5100.0, 101, dtype=torch.float64), "Angstrom", "WAVE")
cube = DataCube(data=torch.rand(101, 8, 8, dtype=torch.float64), spectral_axis=axis)
one = cube.extract_spectrum(y=3, x=4)
line = cube.extract_slice(wavelength=5050.0, width=5)
assert one.flux.shape == (101,) and line.shape == (8, 8)
```

[`write_cube_fits`](../reference/spectral.md#torchsky.spectral.write_cube_fits)
writes an `(L, H, W)` tensor with a three-axis WCS through torchfits.

### Match a Resolving Power on a Log-Wavelength Grid

On a grid uniform in \(\ln\lambda\), a Gaussian line-spread function of fixed
resolving power \(R = \lambda/\Delta\lambda_\mathrm{FWHM}\) has a constant
width in velocity, \(\sigma = c/(\sqrt{8\ln 2}\,R)\).
[`convolve_log_lambda`](../reference/log-lambda.md#torchsky.log_lambda.convolve_log_lambda)
applies it with a unit-sum kernel, so flux is conserved away from the ends. The width and
the shift (`mean_kms`) are exact for a spectrum that the grid samples well, also when they
are small against a pixel.

<!-- docs: run -->
```python
import math

import torch

from torchsky.log_lambda import convolve_log_lambda, sigma_R_kms

line = torch.zeros(201, dtype=torch.float64)
line[100] = 1.0
dln_lambda = 1e-4 * math.log(10.0)                  # SDSS: 1e-4 in log10(lambda)
broadened = convolve_log_lambda(line, dln_lambda=dln_lambda, sigma_kms=sigma_R_kms(2000.0))
torch.testing.assert_close(broadened.sum(), torch.tensor(1.0, dtype=torch.float64))
```

### Model Native Pixels From a Rest-Frame Spline

[`torchsky.spectral_operator`](../reference/spectral-operator.md) (experimental)
predicts each observed pixel directly from a rest-frame B-spline
\(S(u)\) in \(u = \ln(\lambda/\mathrm{\AA})\), without resampling:

\[
m_p = \frac{1}{\Delta_p}\int_{a_p}^{b_p} (G_{\sigma_p} \circledast S)(u' - \zeta)\,du'
    = \int K_p(u)\, S(u - \zeta)\, du .
\]

[`knot_vector`](../reference/spectral-operator.md#torchsky.spectral_operator.knot_vector)
builds one graded knot vector from wavelength windows with target spacings in
km/s; neighbouring intervals never differ by more than `max_ratio`.
[`pixel_response`](../reference/spectral-operator.md#torchsky.spectral_operator.pixel_response)
describes each pixel's edges and Gaussian LSF width (with an optional mask for
padded pixels). The kernel is truncated at `n_sigma = 6` and renormalised,
which costs at most \(3\times10^{-10}\,\sigma/\Delta\) of the input's range.
[`native_operator`](../reference/spectral-operator.md#torchsky.spectral_operator.native_operator)
integrates the kernel against every B-spline under each pixel's support,
shifted by the rapidity \(\zeta\), and returns the sparse matrix
\(W\) with \(m = W c\). On spans at least \(\sigma/4\) long the integral
is closed-form (erf and exp terms); shorter spans, where the kernel is smooth,
use six-node Gauss–Legendre. Both agree with dense quadrature to about
\(10^{-11}\) of the coefficient scale, for any \(\sigma \ge 0\). Knots finer
than the pixels therefore do not alias, and each pixel costs one entry per
basis function under its support, so a finely knotted window only costs the
pixels that see it.
[`native_model`](../reference/spectral-operator.md#torchsky.spectral_operator.native_model)
builds the operator and applies it. Coordinates and rapidities are float64;
values keep the coefficient dtype. Gradients reach the coefficients,
\(\zeta\) and \(\sigma\).

<!-- docs: run -->
```python
import math

import torch

from torchsky.spectral_operator import (
    knot_vector,
    native_model,
    native_operator,
    pixel_response,
    sigma_u_from_wdisp,
)

knots = knot_vector([(4980.0, 5130.0, 20.0)], u_min=math.log(4980.0), u_max=math.log(5130.0))
coefficients = torch.ones(knots.numel() - 4, dtype=torch.float64)    # S(u) = 1

dloglam = 1e-4                                                      # SDSS coadd pixel
edges = math.log(5000.0) + torch.arange(41, dtype=torch.float64) * dloglam * math.log(10.0)
sigma_u = sigma_u_from_wdisp(torch.full((40,), 1.1, dtype=torch.float64))
response = pixel_response(edges, sigma_u)

model = native_model(coefficients, knots, response, zeta_total=1.0e-4)
torch.testing.assert_close(model, torch.ones(40, dtype=torch.float64))

# At fixed zeta, build W once and reuse it and its transpose.
W = native_operator(knots, response, zeta_total=1.0e-4)
residual = torch.zeros(40, dtype=torch.float64)
assert W.adjoint(residual).shape == coefficients.shape
```

A pixel whose support leaves the knot domain raises by default. With
`outside="zero"` the spline is zero beyond the domain, such pixels are
attenuated, and `W.covered` marks the pixels whose support lies inside; mask
the others. For inputs other than a spline on the knot vector, such as an
analytic line profile,
[`kernel_quadrature`](../reference/spectral-operator.md#torchsky.spectral_operator.kernel_quadrature)
returns Gauss–Legendre nodes on panels at most one σ wide and
[`apply_response`](../reference/spectral-operator.md#torchsky.spectral_operator.apply_response)
contracts values at them. A spline with knots finer than those panels aliases
there, so splines go through `native_operator`.

Every row of `W` is one contiguous run of columns, so
`native_operator(..., layout="band")` stores it as a
[`BandOperator`](../reference/spectral-operator.md#torchsky.spectral_operator.BandOperator):
`values [R, w]` plus an int32 `start` and `width` per row, where `w` is the
widest row of the call. In float32 that is `4w + 8` bytes per pixel, and the
adjoint runs on the band without a stored transpose. It is deterministic on
every device (`method="auto"`), and `to_csr()` returns the CSR of the default
layout. `max_width` refuses a call that needs wider rows instead of clipping
the LSF, and
[`band_width_bound`](../reference/spectral-operator.md#torchsky.spectral_operator.band_width_bound)
counts the entries each row gets at a given `ζ` before building, or, without
`ζ`, bounds them for every `ζ` (`⌊(Δ + 2nσ)/h⌋ + p + 2` for simple knots;
repeated interior knots add their multiplicity).

<!-- docs: run -->
```python
import math

import torch

from torchsky.spectral_operator import (
    band_width_bound,
    knot_vector,
    native_operator,
    pixel_response,
    sigma_u_from_wdisp,
)

knots = knot_vector([(4980.0, 5130.0, 20.0)], u_min=math.log(4980.0), u_max=math.log(5130.0))
edges = math.log(5000.0) + torch.arange(41, dtype=torch.float64) * 1e-4 * math.log(10.0)
response = pixel_response(edges, sigma_u_from_wdisp(torch.full((40,), 1.96, dtype=torch.float64)))

bound = int(band_width_bound(knots, response, zeta_total=1.0e-4).max())
band = native_operator(knots, response, 1.0e-4, layout="band", max_width=bound)
coo = native_operator(knots, response, 1.0e-4)
c = torch.randn(knots.numel() - 4, dtype=torch.float64)
torch.testing.assert_close(band.apply(c), coo.apply(c))
y = torch.randn(40, dtype=torch.float64)
torch.testing.assert_close(band.adjoint(y), coo.adjoint(y))
assert band.band_width <= bound
```

On four CPU threads, one BOSS-like spectrum (4600 pixels, `WDISP = 1`) on
the 63k-coefficient v2 knot vector (20 km/s, 7 km/s in the Ca II triplet
window) has about 51 entries per pixel; building takes about 0.08 s and
applying it about 2 ms. Eight such spectra take about 0.5 s to build, and
about 1.5 s for a forward and backward pass through `native_model`. The
backward pass rebuilds each chunk instead of storing its graph, so peak
memory stays below 1 GB for eight spectra.

## Pitfalls

- **Rebin densities, not counts.** Feeding counts per pixel makes wide output
  bins too faint.
- **Log grids need explicit edges.** Midpoint edges on a log grid are close but
  not equal to the true geometric edges.
- **Air or vacuum.** Many optical spectra and line lists use air wavelengths.
  Declare `AWAV` and convert once, before any redshift is applied.
- **The mask is information.** A `False` output bin after rebinning means
  incomplete coverage; do not fill it with the partially covered value.

## See Also

- [Kinematics](kinematics.md): redshift, Doppler shifts, velocity conventions.
- [Synthetic photometry](photometry.md): integrate a spectrum through a filter.
- [Cubes and IFU](../maps/cubes.md): build spectral cubes from images and IFU
  frames.
- Reference: [`torchsky.spectral`](../reference/spectral.md),
  [`torchsky.log_lambda`](../reference/log-lambda.md),
  [`torchsky.spectral_operator`](../reference/spectral-operator.md), and the spectral
  conversions in [`torchsky.wcs`](../reference/wcs.md#torchsky.wcs.convert_spectral).
