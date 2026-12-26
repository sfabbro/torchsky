# torchsky {version}: one-page guide

`import torchsky as ts`. The root is light: each namespace (`ts.wcs`, `ts.catalogs`, `ts.sphere`, `ts.psf`, ...) loads on first use. Print this page for the installed version with `python -m torchsky.guide`.

## Rules that hold everywhere

- torchsky takes tensors, not files. Read FITS with torchfits: `data, header = torchfits.read(path, return_header=True)`; tables with `torchfits.table.scan(path, columns=[...])`. A header is a plain dict. Never import `astropy.io.fits`. `ts.experimental.telescopes.open_exposures` does this for whole exposures of JWST NIRCam, Hubble ACS and WFC3, Euclid and WISE.
- Units are in the argument names: `_deg`, `_arcsec`, `_pix`, `wavelength_angstrom`. An argument without a unit keeps the convention of the library it mirrors (HEALPix follows healpy: radians unless `lonlat=True`).
- Tensors in, tensors out; results follow the input's device; sky positions are float64.
- Pixel coordinates are zero-based pixel centres `(x, y)`, images are `[height, width]`; `origin=1` gives FITS 1-based pixels.
- `mask=True` keeps a pixel in the PSF and native-stamp code.

## WCS

```python
import torch
import torchsky as ts

header = {"NAXIS": 2, "NAXIS1": 500, "NAXIS2": 500,
          "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
          "CRVAL1": 53.1, "CRVAL2": -27.8, "CRPIX1": 250.5, "CRPIX2": 250.5,
          "CD1_1": -0.2 / 3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 0.2 / 3600}
wcs = ts.WCS(header)
x = torch.tensor([0.0, 249.5, 499.0], dtype=torch.float64)
y = torch.tensor([0.0, 249.5, 499.0], dtype=torch.float64)
ra_deg, dec_deg = wcs.pixel_to_world(x, y)
x_back, y_back = wcs.world_to_pixel(ra_deg, dec_deg)
scale_x_deg, scale_y_deg = wcs.pixel_scales()
corners_deg = wcs.footprint((500, 500))      # (4, 2): (lon_deg, lat_deg)
```

## Catalogue matching

```python
import torch
import torchsky as ts

g = torch.Generator().manual_seed(0)
ra1_deg = 150.0 + 0.1 * torch.rand(1000, dtype=torch.float64, generator=g)
dec1_deg = 2.0 + 0.1 * torch.rand(1000, dtype=torch.float64, generator=g)
ra2_deg = ra1_deg + 0.3 / 3600 * torch.randn(1000, dtype=torch.float64, generator=g)
dec2_deg = dec1_deg + 0.3 / 3600 * torch.randn(1000, dtype=torch.float64, generator=g)

best = ts.catalogs.match_nearest(ra1_deg, dec1_deg, ra2_deg, dec2_deg, max_radius_arcsec=1.0)
# best.index[i, 0]: nearest catalogue-2 row (-1 if none), best.separation_arcsec[i, 0]

pairs = ts.catalogs.match_within(ra1_deg, dec1_deg, ra2_deg, dec2_deg, radius_arcsec=5.0)
# every pair within 5 arcsec: pairs.left_index, pairs.right_index, pairs.separation_arcsec
```

`k=` returns the k nearest neighbours; `ts.catalogs.SkyIndex` reuses one index for repeated queries; `ts.catalogs.crossmatch_many` and `ts.catalogs.associate` handle many catalogues and probabilistic association. For catalogue-level work prefer the xmatcher package, built on this index.

## HEALPix

```python
import torch
import torchsky as ts

theta_rad = torch.tensor(0.8, dtype=torch.float64)   # colatitude
phi_rad = torch.tensor(0.3, dtype=torch.float64)
pix_ring = ts.sphere.ang2pix(4, theta_rad, phi_rad)               # healpy default: radians -> 24

lon_deg = torch.tensor(150.0, dtype=torch.float64)
lat_deg = torch.tensor(2.0, dtype=torch.float64)
pix_nest = ts.sphere.ang2pix(1024, lon_deg, lat_deg, nest=True, lonlat=True)  # degrees
area_deg2 = ts.sphere.nside2pixarea(1024, degrees=True)
```

## PSF fitting

The simple path fits one isolated star with a pixel-integrated Gaussian, profiling flux and a constant background:

```python
import math
import torch
import torchsky as ts

height = width = 41
yy, xx = torch.meshgrid(torch.arange(height, dtype=torch.float64),
                        torch.arange(width, dtype=torch.float64), indexing="ij")
pixel_xy = torch.stack((xx, yy), dim=-1)
truth = ts.psf.GaussianPixelResponse(torch.tensor(1.7, dtype=torch.float64))
mean = 5000.0 * truth(pixel_xy - torch.tensor([20.3, 19.6], dtype=torch.float64)) + 10.0
variance = mean + 4.0
image = mean + variance.sqrt() * torch.randn(height, width, dtype=torch.float64,
                                             generator=torch.Generator().manual_seed(3))

fit = ts.psf.fit_star(image, variance, 20.0, 20.0, sigma_pix=1.5, fit_sigma=True)
# fit.flux, fit.flux_err, fit.x_pix, fit.y_pix, fit.sigma_pix, fit.background, fit.reduced_chi2
```

`fit.flux_err` and the other errors are marginal over every fitted parameter, from the chi-square Hessian, assuming the variances are right; check `fit.reduced_chi2`. Fluxes are in data units summed over the whole plane; backgrounds in data units per pixel.

The full observation model lives one level down and keeps its own explicit units: `ts.psf.native_pixel_stamp` and `ts.psf.profile_native_star` take any pixel-integrated response (an `nn.Module` or callable of pixel offsets), and `torchsky.map.operators.continuous_response.NativeQuadratureResponseOp` adds detector position, sub-pixel phase, `wavelength_angstrom`, source spectra and throughput. Source discovery and joint fits in crowded fields are not in this simple path.
