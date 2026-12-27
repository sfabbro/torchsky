# The Learned Prior

!!! warning "Experimental surface"
    `torchsky.experimental.learned` is under test. Names, signatures and
    behaviour may change or disappear without a deprecation period, and no
    stable namespace re-exports it.

One line turns the exposures of any telescopes into a sky, in all their filters at
once, with an error in every cell:

```python
# fragment: `exposures` and `target` as in the guide to records
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import gather, infer

sky = infer(gather(exposures, target), Learned())
```

[`Learned`](../reference/experimental-learned.md#torchsky.experimental.learned.Learned) is a
prior for a [record](records.md). Three small networks hold what public exposures have
taught them about skies: how light is spread over scales and filters, how far to trust a
value, and how far neighbouring cells share their errors. The weights are the same for
every place, scale, filter and telescope. No catalogue, no simulation and no finished image
went into them.

## Choose a Prior

| You want | Prior |
|---|---|
| The least error from the exposures that you have, and to know that error | [`Learned`](../reference/experimental-learned.md#torchsky.experimental.learned.Learned) |
| A filter that nobody has observed yet, from the others | [`Learned`](../reference/experimental-learned.md#torchsky.experimental.learned.Learned) |
| An image that depends on your exposures and nothing else | [`Positive`](../reference/experimental-record.md#torchsky.experimental.record.Positive) |
| To start from a sky of your own, such as a fitted model or last year's | [`Around`](../reference/experimental-record.md#torchsky.experimental.record.Around) |

## How It Works

1. **A tree of scales.** The maps of the record are summed four by four, again and again,
   until one cell covers the whole map. From this level to the finest, the first network
   says how far the light of a cell may be from what the coarser cells say. The data then
   decide, with the exact rule for two Gaussians. A cell that the exposures cover only in
   part counts for less, the more so the brighter it is. The coarse levels are read from
   four sides and averaged, because the sky has no preferred direction.
2. **All filters together.** After each level, every filter hears what the others say of
   it, through a prior of spectra that is learned too. It keeps its own colour from level
   to level, so a line or a star among dust can differ from what the others tell.
3. **One exact solve.** The result is compared with the data through the blur of every
   exposure, with the photon noise of the light found. It may move by the error that the
   first network states, and a source as a whole by about a third of its light.
   The second network says how much of this step to take in every cell.
4. **The error.** The third network says how wrong every cell is, and the mean light of
   squares of 2, 4, 8 and more cells. It hears how much the exposures tell of a square, how
   bright it is, and how far the last solve went there. The errors of all sizes together
   give the error of [any other sum](#measure-an-aperture-or-a-shape).

The error had two teachers. One is the sky itself: what noise leaves in a sum of its light
is how much this sum grows if the data get a little more of it. The other is exposures that
the sky has not seen. They show what a wrong blur and shared noise add.

Bands are told apart by a short description of the instrument alone: wavelength, width of
the filter, blur and noise. So the networks also take filters and telescopes that they
have not seen. An instrument that is further out than any of the training is described to
them as the nearest that they know.

## A First Sky

Three exposures in each of two filters see a few stars and a galaxy. The sky has a smaller
error than the best image without a prior, and says how large it is.

<!-- docs: run -->
```python
import math

import torch

from torchsky.experimental.learned import Learned
from torchsky.experimental.record import Exposure, Positive, Response, gather, infer
from torchsky.map import Target
from torchsky.wcs import WCS

CELL, PIXEL, NOISE = 0.03, 0.06, 0.05  # arcsec; arcsec; MJy/sr, of one value
WIDTH = {"F277W": 0.046, "F444W": 0.062}  # arcsec, standard deviation of the blur
# of each source: place in arcsec, light in F277W and in F444W, and its own width in arcsec
SOURCES = ((-1.2, 0.8, 0.02, 0.01, 0.0), (0.9, -0.5, 0.01, 0.02, 0.0), (0.3, 1.1, 0.06, 0.09, 0.3))


def header(pitch, size, turn=0.0):
    c, s = (pitch / 3600 * f(math.radians(turn)) for f in (math.cos, math.sin))
    return {
        "NAXIS": 2, "NAXIS1": size, "NAXIS2": size,
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
        "CRPIX1": (size + 1) / 2, "CRPIX2": (size + 1) / 2, "CRVAL1": 150.0, "CRVAL2": 2.0,
        "CD1_1": -c, "CD1_2": s, "CD2_1": s, "CD2_2": c,
    }


target = Target(header(CELL, 192))


def light(band, x, y):
    """The blurred sky at the cells (x, y) of the target, in MJy/sr."""
    total = torch.zeros_like(x)
    for at_x, at_y, *flux, width in SOURCES:
        square = WIDTH[band] ** 2 + width**2
        away = ((x - 95.5) * CELL - at_x) ** 2 + ((y - 95.5) * CELL - at_y) ** 2
        peak = flux[list(WIDTH).index(band)] / (2 * math.pi * square)
        total += peak * torch.exp(-away / 2 / square)
    return total


def expose(band, i):
    """One exposure, turned by its own angle. The pixels are read as points of the blurred sky."""
    wcs = WCS(header(PIXEL, 110, 25.0 * i))
    v, u = torch.meshgrid(*[torch.arange(110, dtype=torch.float64)] * 2, indexing="ij")
    x, y = target.wcs.world_to_pixel(*wcs.pixel_to_world(u, v))
    data = light(band, x, y).float()
    photon = NOISE**2  # the variance that a unit of light adds
    variance = torch.full_like(data, NOISE**2)
    noise = torch.randn(data.shape, generator=torch.Generator().manual_seed(i))
    data = data + (variance + photon * data).sqrt() * noise
    r = torch.arange(-9, 10) * CELL / WIDTH[band]
    blur = torch.exp(-(r**2) / 2)[:, None] * torch.exp(-(r**2) / 2)  # on the cells of the target
    return Exposure(data, variance, wcs, Response(blur[None] / blur.sum()), band, photon=photon)


exposures = [expose(band, i) for band in WIDTH for i in range(3)]
record = gather(exposures, target)
sky = infer(record, Learned())

y, x = torch.meshgrid(*[torch.arange(192, dtype=torch.float64)] * 2, indexing="ij")
inner = (slice(24, -24), slice(24, -24))
for band in WIDTH:
    truth = light(band, x, y)[inner]
    mean, variance = (m[inner] for m in sky.image(band))
    error = (mean - truth).square().mean()
    best = min(
        (infer(record, Positive(n)).image(band)[0][inner] - truth).square().mean()
        for n in (10, 40, 160)
    )
    assert error < 0.5 * best  # the best of three images that are never negative
    assert error < 1.5 * variance.mean()  # and no larger than it says

# the light of the galaxy within 0.6 arcsec of its middle, in MJy/sr times arcsec^2
at_x, at_y, *flux, width = SOURCES[2]
ra, dec = target.wcs.pixel_to_world(*(torch.tensor([95.5 + p / CELL]) for p in (at_x, at_y)))
for band, whole in zip(WIDTH, flux):
    got, error = sky.sum(band, ra, dec, lambda e, n: (torch.hypot(e, n) < 0.6).double(), 0.6)
    want = whole * (1 - math.exp(-0.6**2 / 2 / (width**2 + WIDTH[band] ** 2)))
    assert abs(got - want) < 3 * error < 0.2 * want
```

## On Real Exposures

[An example](../published-examples/jwst_learned_sky.py) makes one sky of the galaxy
cluster SMACS 0723 from nine JWST exposures, three in each of F277W, F356W and F444W. The
first sky corrects the pointing and the background of every exposure and finds its cosmic
rays. The second one is made about the first, because the galaxies here are bright.

```python
# fragment: `given` holds the exposures that `open_exposures` opened
sky = infer(gather(given, target), Learned())
given, moved = calibrate(given, sky, reject=8.0)
sky = infer(gather(given, target, sky=sky), Learned())
```

![One exposure per filter, the sky from three exposures per filter, and its error in per cent of the light](../assets/gallery/examples/jwst_learned_sky.png)

JWST's long-wave exposures also share noise that stays on the pixels of the detector. If you
have whole arrays instead of cutouts,
[`whiten`](records.md#take-out-noise-that-stays-on-the-detector) takes it out before the second
sky.

A fourth exposure of each filter, which no step has read, tells how good the sky is. The
mean square of what the sky leaves in it is 1.14 to 1.37 times that of the noise, where the
light is more than five times the noise. The best of three images that know only that
nothing is negative leaves 1.43 to 1.98 times.

## How Well It Does

The table compares it with classical skies on 45 public fields that no training has read:
blank sky, galaxies, clusters, nebulae and stars, from 0.27 to 22 micron. The network that
finds the light has never read an exposure of Euclid. The two that weigh the last step and
state the errors have, at 68 other places. An entry is the squared error of the sky over that of the best classical
one, in the median of the filters of all fields, by the signal-to-noise ratio that the given
exposures show over one blur. Below 1 the learned prior is better.

| Telescope | Fields | Exposures | Below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | Above 200 |
|---|---|---|---|---|---|---|---|---|
| JWST | 18 | 1 | 0.49 | 0.37 | 0.50 | 0.53 | 0.63 | 0.89 |
| JWST | 18 | 3 | 0.57 | 0.56 | 0.51 | 0.54 | 0.73 | 0.48 |
| Hubble, beside JWST | 6 | 1 | 0.88 | 0.75 | 0.63 | 0.74 | 0.89 | 1.10 |
| Hubble, beside JWST | 2 | 3 | 1.44 | 1.23 | 0.98 | 0.80 | 1.01 | 2.08 |
| CFHT MegaCam | 6 | 1 | 0.14 | 0.68 | 0.62 | 0.78 | 0.66 | 0.84 |
| CFHT MegaCam | 4 | 3 |  |  |  | 0.67 | 0.63 | 0.81 |
| WISE | 10 | 1 | 0.59 | 0.42 | 0.59 | 1.03 | 1.27 | 1.03 |
| WISE | 10 | 3 | 0.75 | 0.60 | 0.63 | 0.94 | 1.07 | 0.98 |
| Euclid | 11 | 1 | 0.35 | 0.29 | 0.41 | 0.68 | 0.66 |  |
| Euclid | 11 | 2 or 3 | 0.42 | 0.36 | 0.43 | 0.72 | 0.92 |  |

- **How the error is measured.** Two halves of the other exposures check each sky. The
  product of what it leaves in the one and in the other holds no noise on average.
- **What it is compared with.** The best classical sky is picked afterwards for each entry of
  each filter, from eight coadds with different smoothing and from up to 60 fits by
  `Positive` of 5 to 2,560 steps, some on cells half as wide. No user could pick so well. The
  learned prior had the two passes that [bright sources](#bright-sources) need, and always
  the same settings.
- **Where a classical fit does as well.** Bright stars in WISE's images gain nothing, and
  neither do Hubble's filters from three exposures, though only three filters tell. In the
  Galactic centre, where the stars crowd, the median ratio of all entries is 1.04. In F090W
  the pixels of JWST are wide for the blur. There, from one exposure of a star field,
  `Positive` with 1,280 steps on cells half as wide had 0.6 to 0.7 times the squared error of
  the learned prior above a signal-to-noise ratio of 10.
- **Its stated error.** From a signal-to-noise ratio of 1 to 50, the stated variance is in the
  median 0.9 to 1.2 times the squared error of a filter at one brightness for JWST and
  Hubble, 0.9 to 1.3 times for MegaCam, 0.7 to 0.9 times for WISE and 0.8 to 1.6 times for
  Euclid. Brighter cells err more than stated, because a few places are much worse than the
  usual one: the ratio is 0.3 to 0.9 at 50 to 200 for all but MegaCam, and 0.4 to 0.7 above.
  In 70% of all cases it is within a factor of two.
- **Its cost.** A target of 1,068 by 1,068 cells in five filters takes 32 seconds on four
  CPU cores, after its record is gathered. One core needs 14 seconds for a million cells of
  one filter.

## Recipes

### Bright Sources

The sums of a record hold a value to about 1% of the light there. For sources with a
signal-to-noise ratio above about fifty, repeat the line about its own result. The error
then acts only on what the first sky has missed.

```python
# fragment: as above
sky = infer(gather(exposures, target), Learned())
sky = infer(gather(exposures, target, sky=sky), Learned())
```

### Measure an Aperture or a Shape

[`Sky.sum`](../reference/experimental-record.md#torchsky.experimental.record.Sky.sum) adds up
the light around a list of positions, with any weight, and gives the error of the sum. Its
error counts what neighbouring cells share.

```python
# fragment: `sky` as above; `ra` and `dec` are positions in degrees
import torch


def aperture(east, north):  # arcsec from the position
    return (torch.hypot(east, north) < 0.5).double()


def long_to_the_north(east, north):
    return (north**2 - east**2) * torch.exp(-(east**2 + north**2) / 0.3)


flux, error = sky.sum("F277W", ra, dec, aperture, 0.5)  # MJy/sr times arcsec^2
shape, error = sky.sum("F277W", ra, dec, long_to_the_north, 1.5)
```

A difference, such as an aperture less the ring around it, is one sum with one weight. So
its error knows what both parts have in common. The error of a function of several sums is
that of one more sum, whose weight is the derivative of the function.

How good are these errors? On eleven fields that no training read, exposures left out told
how wrong such sums are. For JWST, Hubble and MegaCam the stated variance was right within a
factor of two. It was half of the real one in W1 and W2 of WISE. In a field crowded with
stars, it was a third of it for shapes, and for apertures less their ring, in Hubble's
infrared filters.

The prior takes a part of faint light for noise, and the mean of many faint sources shows it.
In a map from Euclid, sources at a signal-to-noise ratio of 3 to 5 had 17 to 23% less light in
J and H than a much deeper survey gives them. Add what the exposures show beyond the sky, and
the loss is gone:

```python
# fragment: `record` is the one that `sky` came from; `share` is how much of the light of a
# point the aperture holds
beyond = record.residual(sky).measure("F277W", ra, dec, background="own")
flux, error = flux + share * beyond.flux, torch.hypot(error, share * beyond.error)
```

For anything that is not a sum, look at other skies that are as likely.
[`Sky.draw`](../reference/experimental-record.md#torchsky.experimental.record.Sky.draw) gives
a new one with every call, and the scatter of your number over them is its error.

### Predict a Filter Without Exposures

Give one exposure of the filter, with its blur and its noise, and mask all its values.

```python
# fragment: `exposures` as above; `planned` is an exposure in another filter, with any values
from dataclasses import replace

import torch

blank = replace(planned, mask=torch.zeros_like(planned.data, dtype=torch.bool))
sky = infer(gather([*exposures, blank], target), Learned())
mean, variance = sky.image(planned.band)
```

Such a guess is as good as the colours of the sources are usual. On the test fields
[above](#how-well-it-does), the light of a filter without exposures was off by this much, as a
root mean square over the pixels of one brightness, in the median:

| Filter of | This prior | A power law through the two nearest filters |
|---|---|---|
| JWST | 45% | 49% |
| Hubble | 59% | 117% |
| CFHT MegaCam | 20% | 21% |
| WISE | 58% | 55% |
| Euclid | 53% | 36% |

The stated variance was 1.2 to 3.1 times the real squared error in the median.

### A Filter That It Does Not Know

The prior reads the pivot wavelength and the width of a filter, in micron, from the
exposures. `open_exposures` writes them there. For exposures of your own, say them yourself,
unless `FILTERS` holds the band by its name.

```python
# fragment: `data`, `variance`, `header` and `blur` are those of an exposure
from torchsky.experimental.record import Exposure

exposure = Exposure(data, variance, header, blur, "HSC-G", passband=(0.477, 0.139))
```

### A Large Sky

The coarse levels of the tree always cover the whole record. The fine ones, and the last
solve, go through squares of about `tile` cells along a side, 1,024 if you do not say
otherwise. The squares overlap, and the sky is the same as in one piece, to about 1% of its
error. This bounds the memory that the prior needs to about 1 kB per cell and band of one
square. The record itself holds the maps of its whole target, so cut a survey into targets
that fit.

### Take a Gradient

Gradients pass through the whole line, from the sky and its variance to the values, the
variances and `photon` of the exposures. This tells how much every value counts in a flux:

```python
# fragment: `exposures` and `target` as above
from dataclasses import replace

import torch

values = exposures[0].data.clone().requires_grad_()
first = replace(exposures[0], data=values)
sky = infer(gather([first, *exposures[1:]], target), Learned())
flux = sky.image("F277W")[0][90:100, 90:100].sum()
counts = torch.autograd.grad(flux, values)[0]
```

A gradient takes about 4 kB of memory per cell and band, and doubles the time. The gradient
for a blur is not complete, because a record keeps only the ways in which the blurs of its
exposures differ.

## What It Needs

- **One unit for all filters.** Values are in MJy/sr, because the prior compares filters.
- **Wavelengths from 0.3 to 22 micron.** The networks were taught on these. The prior takes
  a band beyond them for the nearest one that it knows, so hold its sky against an exposure
  that it has not seen before you trust its errors.
- **A background of about zero.** Take it out before you gather.
- **The photon noise.** Set `photon`, the variance that a unit of light adds, and give the
  variance without the light of the sources.
- **Cells of about 0.3 times the sharpest blur.** That is the full width at half maximum of
  the blur of the sharpest filter. All networks were taught on such cells.

## Pitfalls

- **The variance is that of one cell.** Neighbouring cells share a part of their errors, so
  the error of a sum over many cells is far larger than that of independent ones. Let
  [`Sky.sum`](#measure-an-aperture-or-a-shape) state it.
- **The mean of a sample is another matter.** A prior takes light from sources that are too
  faint to see. The error of each counts that, but it does not average out over many of
  them. Take their fluxes with
  [`Record.measure`](../reference/experimental-record.md#torchsky.experimental.record.Record.measure),
  which knows no prior, or add to an aperture
  [what the exposures show beyond the sky](#measure-an-aperture-or-a-shape).
- **Noise is taken as white.** The level of a near-infrared detector drifts while it is
  read. In F115W exposures of one JWST field, the mean over 64 by 64 pixels had 29 times the
  variance that white noise would give it. The stated error knows nothing of this, so check
  faint light that is wide against other exposures.
- **A far wider blur needs a target of its own.** Filters whose blurs differ by up to about
  five times share a target well. The blur of CFHT's MegaCam is often more than ten times as
  wide as that of JWST. On cells made for JWST, the variances stated for its filters were
  about five times too large, and the final sky was no better than a classical one.
- **A guess is not a measurement.** Where the exposures say little, the sky is what usually
  is there. A faint source of a rare kind comes out too low or too smooth until the data
  outweigh the prior. Look at `Record.residual` before you claim something new, and at
  `Record.detect`, which knows no prior.

## See Also

- [Records](records.md): exposures, sums, fits, fluxes and changes.
- Reference: [`torchsky.experimental.learned`](../reference/experimental-learned.md).
