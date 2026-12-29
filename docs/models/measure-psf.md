# Measure a PSF

!!! warning "Experimental surface"
    `torchsky.experimental.psf` is under test. Names, signatures and behaviour
    may change or disappear without a deprecation period, and no stable
    namespace re-exports it.

The **point-spread function (PSF)**, the blur of an instrument, decides what a fit
of the sky can say. Some observatories publish tables of it. From the ground it
changes with every exposure, and only the stars on that exposure tell it.

`measure_psf` takes one or more exposures and a list of where their sources are. It
returns a PSF that may change over the detector, finer than the pixels, as a
[`Response`](../reference/experimental-record.md#torchsky.experimental.record.Response)
that goes straight into a [record](records.md). It also says how wrong that PSF is at
a star it never saw.

## How It Works

Pixel \(p\) near star \(i\), which lies at the detector position \(X_i\), holds

\[
d_p = g_i + \sum_j f_j \sum_m b_m(X_i)\, T_m(p - x_j) + n_p ,
\]

with a level \(g_i\) and the fluxes \(f_j\) and places \(x_j\) of the star and of
every listed source beside it. The tables \(T_m\) already contain the pixel. \(T_0\) is
the blur averaged over the detector, and the others change its shape along Legendre
polynomials \(b_m\) of the position.

The tables are splines on cells smaller than a pixel. Each star samples them at its own
place within a pixel, so many stars, or a few stars on several dithered exposures, show
detail that one star cannot.

The fit starts from a round Moffat profile, from the optics of a telescope in space, or
from a table of yours. It then goes back
and forth: the places, fluxes and levels of the stars given the tables, and the tables
given the stars. Stars unlike the others, such as close pairs, drop out on the way.

Two choices are left, and the stars make both: how far the tables may leave the start,
and the order of the polynomials. A part of the stars is left out in turn, and the
choice that predicts them best is taken. An order is only raised where the lower one is
clearly worse.

## A First PSF

Thirty stars on one detector, a little wider along one axis than along the other.

<!-- docs: run -->
```python
import torch

from torchsky.experimental.psf import StarField, measure_psf

SIDE, LEVEL = 200, 40.0
r = torch.Generator().manual_seed(1)
x, y = (torch.rand(30, generator=r, dtype=torch.float64) * SIDE for _ in range(2))
flux = 10 ** (4 + torch.rand(30, generator=r, dtype=torch.float64))


def profile(center, sigma):
    """A Gaussian integrated over the pixels, for every star."""
    edges = torch.arange(SIDE + 1, dtype=torch.float64) - 0.5
    return torch.erf((edges - center[:, None]) / (sigma * 2**0.5)).diff() / 2


light = torch.einsum("s,sy,sx->yx", flux, profile(y, 1.3), profile(x, 1.6))
data = torch.poisson(light + LEVEL, generator=r) - LEVEL

# the variance is that of the background; `photon` adds that of the stars (one electron per unit)
field = StarField(data, torch.full_like(data, LEVEL), x, y, photon=1.0)
psf = measure_psf(field, radius=8, max_order=1)

assert psf.order == 0  # the same shape everywhere
assert psf.error < 0.02
measured = psf.stars.flux / flux[psf.stars.source]
assert abs(float(measured.median()) - 1) < 0.01
```

`psf.at(x, y)` is the table at one detector pixel, and `psf.stars` lists every star with
its place, flux and misfit, and whether it was used.

## Recipes

### Use It in a Record

```python
# fragment: `data`, `variance` and `header` are those of the measured exposure
from torchsky.experimental.record import Exposure, gather

exposure = Exposure(data, variance, header, psf.response, "r")
record = gather([exposure], target)
```

The response [states its error](records.md#state-the-error-of-a-blur): how far it may put a
flux off, by the stars that a fit without them foretells.

### Exposures From the Ground

[`open_exposures`](records.md#open-real-exposures) takes a function that returns the blur of
an exposure. It gets the whole detector, also where a target keeps only a part of it. With a
list of stars, such as Gaia's at the date of the exposures, that function is one line:

```python
# fragment: `files` are exposures of one camera; `ra` and `dec` are the places of stars
from torchsky.experimental.psf import StarField, measure_psf
from torchsky.experimental.telescopes import open_exposures


def blur(exposure):
    return measure_psf(StarField.of(exposure, ra, dec), radius=12, max_order=1).response


exposures = open_exposures(files, blur, target=target)
```

A hundred stars are enough where the blur changes slowly over the detector, and take about a
minute on a CPU. On four exposures of ZTF, the blur from 120 stars leaves 3 to 4% of a star
unexplained. The picture of the blur that the archive puts beside each exposure leaves 9 to
12%.

This helps in space too, where the public tables do not fit. The stars of WISE at 3.4 micron
are 4% narrower than any of the 81 tables of its blur. In three frames a blur from their own
stars leaves 5% of a star. The tables leave 11%, and every frame seems to stand 0.1
arcseconds off its own sky.

### Undersampled Exposures From Space

Where the blur holds from one exposure to the next, measure it on all of them together.
Each needs its own positions.

```python
# fragment: lists with one entry per dithered exposure of the same detector
from torchsky.experimental.psf import StarField, measure_psf

fields = [
    StarField(d, v, x, y, mask=m, photon=1 / gain)
    for d, v, x, y, m in zip(images, variances, xs, ys, masks)
]
psf = measure_psf(fields, radius=16)
```

### Few Stars, From Space

In space the mirror makes most of the blur. Say what the mirror looks like, and the stars
only have to tell its small errors, the jitter, and what the optics do not explain:

```python
# fragment: `field` is an exposure of Euclid's infrared camera in H, and its stars
from torchsky.experimental.optics import Optics
from torchsky.experimental.psf import measure_psf

euclid = Optics.round(
    1.2,  # diameter, metres
    0.3,  # pixel, arcsec
    (1.765, 0.456),  # middle and width of the filter, micron
    hole=0.36,
    struts=(60, 180, 300),
)
psf = measure_psf(field, radius=10, start=euclid)
```

A mirror of another shape is an image: `Optics(pupil, diameter, pixel, passband)`.

Diffraction also says how much light lies in the faint wings. A round profile leaves that to
the stars, and the level under each star takes a part of it. On eight detectors of an exposure
of Euclid in H, against the light in apertures with the sky of a far ring:

| Start | Stars | What it leaves of a star's core, mean | Flux of stars |
|---|---|---|---|
| Round profile | 10 | 3.0% | 1.7 to 3.3% low |
| Optics | 10 | 2.0% | within 0.7% |
| Round profile | 60 | 1.1% | 1.2 to 2.6% low |
| Optics | 60 | 0.9% | within 0.5% |

The aperture fluxes are known to about 0.5% on each detector. The fit takes about twice
as long. The model has no air in it, so it is not for telescopes on the ground.

### Stars and Galaxies of Different Colour

A mirror blurs red light more than blue light, and air does the opposite. The stars that
measure a PSF are not of the colour of the galaxies whose shapes it has to correct. Give the
mean wavelength of the light of each star, from its colour, and ask for the PSF at the
wavelength of a galaxy:

```python
# fragment: `wavelengths` has one value per source, micron, and NaN where it is not known
field = StarField(data, variance, x, y, photon=1 / gain, wavelength=wavelengths)
psf = measure_psf(field, radius=10, start=optics)

red = psf.response_of(0.78)  # `psf.response` is that of the mean star, `psf.wavelength`
```

It is the mean over the spectrum times the passband, counted in photons. The change with
wavelength is one more table, the same over the whole detector. With `Optics` it starts from
what diffraction says. With another start it is that of a blur whose width goes with a power
of the wavelength, about 1 behind a mirror in space and −0.2 in air. The stars give the power,
and what the change has beyond it.

In a simulated wide filter the size of the PSF for a source of a mean wavelength about 12% below the
middle, at the middle and 12% above it is wrong by

| Exposure | Stars | Without wavelengths | With them |
|---|---|---|---|
| From space, start from the optics | 20 | 13%, 2%, −6% | 1.2%, 0.2%, −0.2% |
| From the ground, round start | 80 | −4.5%, −1.3%, 1.6% | −0.3%, −0.2%, −0.2% |

On 260 images of stars in the visible camera of Euclid that the fits did not use, with
wavelengths from Gaia's colours and about 15 stars per fit, a PSF without colour was too
wide for blue stars and too narrow for red ones. With wavelengths and the optics that trend
went away. With wavelengths and a round start a half of it was left.

What this means for weak lensing was simulated with a mirror of 1.2 m, a filter from 0.53 to
0.92 micron, real spectra of stars and galaxies, and galaxies with a half-light radius of 0.25
arcsec. The error of the measured shear, as a share of it, without noise in the galaxies (root
mean square over three places in each of three fields where stars gave the PSF):

| PSF | For a red galaxy (elliptical at redshift 0.8) | For galaxies of the stars' colour |
|---|---|---|
| Known, that of the mean star | 2.2% | up to 0.2% |
| Known, for the wavelength of the galaxy | 0.01% | 0.01% |
| From 60 stars, without wavelengths | 2.5% | 0.5% |
| From 60 stars, with them, round start | 0.25% | 0.13% |
| From 60 stars, with them, start from the optics | 0.19% | 0.09% |

The mean wavelength is enough as long as a galaxy has one colour. Where a red centre and a blue
disc share one PSF, 0.2 to 1.6% of the shear is lost. Fit the centre and the disc with a PSF
each, `psf.response_of` of their own wavelengths, and less than 0.1% is left.

### Crowded Fields

Where stars overlap, a list of the bright ones is not enough: the faint ones among them end
up in the PSF. [`measure_crowded`](../reference/experimental-crowded.md) finds the stars that
the list lacks, fits all of them together, and measures the PSF again without the light of
the faint ones, a few times in turn:

```python
# fragment: `field` is a crowded exposure and a list of its bright stars
from torchsky.experimental.crowded import measure_crowded

psf, (stars,) = measure_crowded(field, radius=12)
stars.x, stars.y, stars.flux, stars.flux_error
```

`stars.listed` tells which of them were in the list, and `stars.residual` is what nothing
explains: look at it. Errors, median over the detector, on simulated fields of 300 by 300
pixels with about 900 or 3700 stars:

| Exposure | Stars per 100 pixels | `measure_psf` with all peaks listed | `measure_crowded` |
|---|---|---|---|
| From the ground | 1 | 1.3% | 0.8% |
| From the ground | 4 | 2.3% | 1.0% |
| From space | 4 | 1.8% | 1.0% |

A list of the true places gave 0.9% and 1.0% for the two from the ground. In the globular
cluster M92 with NIRCam in F277W, each of two exposures was measured with the PSF of the
other one. The fluxes of its 50 brightest stars, in a field of 400 by 400 pixels, then
differed by 2.6% from one exposure to the other, and by 4.7% with that of
`measure_psf`.

`psf.error` comes out too small here, because false stars can take up what a wrong PSF leaves.
Keep `max_order` at 2 or more unless you know that the PSF does not change, and compare
`stars.residual` around the brightest stars with the noise.

It is not for few stars with wide, uneven halos, as behind adaptive optics. On two exposures
of the center of M92 with NIRC2 at Keck it listed four to six times the known stars, most of
them in halos, and left more of a known star than `measure_psf` with the 60 brightest: 4.0 and
5.8%, against 2.9 and 4.9%, with the two saturated stars masked.

### Behind Adaptive Optics

The PSF changes from one exposure to the next, and it grows longer with the distance from
the guide star, about with the square of it. So measure it on each exposure, with `order=2`
or with the default, which tries it. On single 48 s exposures of the globular cluster M92
with NIRC2 at Keck, with 10 to 15 stars in a field of 10 arcseconds, the PSF leaves 4 to 6%
of a star that it did not see. The start from `Optics` has no air in it and does not fit here.

### A Planet Beside a Star

There the star is the PSF, and it changes from frame to frame. The usual way learns these
changes from the frames themselves and takes them off, and a part of the planet with them.
[`fit_sequence`](../reference/experimental-sequence.md) fits both at once:

```python
# fragment: `frames` (K, H, W) hold the star at one place; the field turns around it
from torchsky.experimental.sequence import fit_sequence

# planet[k] is the PSF at the place of the planet on frame k, for a unit of light
fit = fit_sequence(frames, planet[None], rank=20, weight=weight)
fit.flux, fit.error
```

`rank` is the number of images whose mixtures make the star. Take the one for which the
fluxes at places without a planet scatter least. That scatter is also the error to believe:
close to the star it is several times `fit.error`, because speckles are no independent noise.
Keep the known planets in the fit while you do so.

On 173 frames of HR 8799 with NIRC2 at Keck in L′, planted planets kept their light to 4% in
the mean at 0.38 to 1.7 arcseconds, with no correction. Principal components of the same
frames kept 4 to 61% of it, which then has to be calibrated with planted planets. After that
both ways find the planets b, c and d with nearly the same signal-to-noise ratio, 19 to 39
and 20 to 32. Neither finds e, at 0.38 arcseconds, in this sequence.

### Start From an Observatory's Table

```python
# fragment: `table` has four samples per pixel and contains the pixel
from torchsky.experimental.render import PSFModes

start = PSFModes(table[None], oversample=4, pixel_integrated=True)
psf = measure_psf(field, radius=16, start=start)
```

The result keeps to the table where the stars say nothing, for example far out.

## Accuracy

On simulated exposures with a known blur, the root of the summed squares of its error
over that of the blur, in the median over the detector:

| Exposures | Stars | Error |
|---|---|---|
| From the ground: Moffat, 3.6 pixels wide, its shape and width changing over the detector | 123 | 0.7% |
| From space: four dithers, 1.3 pixels wide, changing likewise | 201 | 0.4% |
| Diffraction by a pupil with an obstruction and struts, four dithers, 1.3 pixels per λ/D | 222 | 0.1% |
| Very dense: one listed star per 700 pixels | 398 | 0.5% |
| A quarter of the stars are unlisted pairs, with cosmic rays and dead columns | 70 | 0.7% |

On two public exposures of CFHT's MegaCam, one of them crowded, the blur predicted the
bright stars that were left out better than PSFEx and Piff did, at the best of the settings
tried for each. The lead over PSFEx is small, and PSFEx is about ten times as fast on a
CPU, or more in a crowded field. The numbers are in
`campaigns/measured_psf` of [torchsky-harness](https://github.com/astroai/torchsky-harness).

## Pitfalls

- **List the neighbours.** A listed neighbour is fitted along with the star. One that is
  not listed makes the star look odd, and in crowded places too few normal ones remain.
  There, take [`measure_crowded`](#crowded-fields).
- **Choose `radius` for the wings.** Light beyond it is not counted, so fluxes are those
  within it. With a free level under every star, a faint flat wing cannot be told from
  background. Give `background=False` if the background was subtracted well.
- **Leave saturated values out** with `mask`, and list galaxies with `star=False`.
- **Do not take the variance from the values.** Give that of the background, and
  `photon`. A variance from the values makes every flux too low.
- **Positions follow a convention.** Under a round Gaussian window of the width of the
  blur, its centroid is at zero everywhere. Other software may place an asymmetric star
  elsewhere, by the same amount for every star at that place.
- **Wings and background look alike.** From a round start, fluxes come out a few percent low
  where the wings are faint. Compare them with apertures, or start from the
  [optics](#few-stars-from-space).
- **Without `wavelength` there is no colour.** The blur is then that of the measured stars'
  mean colour.
- **The corners need stars.** Polynomials are weakly held beyond the outermost stars.

## See Also

- [Records](records.md): what the measured blur is for.
- [PSF conventions](psf-conventions.md): how tables are oriented and normalised.
- Reference: [`torchsky.experimental.psf`](../reference/experimental-psf.md) and
  [`torchsky.experimental.optics`](../reference/experimental-optics.md).
