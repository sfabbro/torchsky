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
every place, scale, filter and telescope. No simulation and no finished image went into them,
and catalogues only into the [first form of the spectra](#kinds-of-spectra).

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
   four sides and averaged, because the sky has no preferred direction. A blurry filter has
   no use for the finest cells: it enters where at least four still lie across its blur.
2. **All filters together.** After each level, every filter hears what the others say of
   it, through [kinds of spectra](#kinds-of-spectra) that are learned too. A blurry filter
   tells how much light there is, and the sharper ones say where in it. A filter that sees
   next to nothing at a place says only that there is not more light than its noise. Every
   filter keeps its own colour from level to level, so a line or a star among dust can differ
   from what the others tell. Where a filter has no data, it follows the others.
3. **One exact solve.** The result is compared with the data through the blur of every
   exposure, with the photon noise of the light found. It may move by the error that the
   first network states, and a source as a whole by about a third of its light.
   The second network says how much of this step to take in every cell.
   A filter that is far blurrier than others goes another way, by a
   [solve across blurs](#a-solve-across-blurs).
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

### Kinds of Spectra

What does the light of a place in some filters say about its light in another one? The prior
answers with a mixture of kinds of spectra. Write \(x = \ln\lambda\) for a wavelength and
\(\delta = \ln(1 + z)\) for a redshift. The log of the light of a place is then

\[
\ln s(x) = \mu_k(x - \delta) + \sum_j c_j\, \phi_{kj}(x - \delta) - \tau(x, \delta) + r(x),
\qquad c_j \sim \mathcal N(0, 1),
\]

with a mean \(\mu_k\) and five shapes \(\phi_{kj}\) for each kind \(k\). The first shape is flat:
it is how bright the place is. The hydrogen between the galaxies takes the share
\(1 - e^{-\tau}\), and \(r\) is a small rest that every filter has for itself.

- **Four kinds shift.** They are the spectra of galaxies. A redshift moves all filters by the
  same \(\delta\), so it is one number for the X-rays, the infrared and the radio.
- **Three kinds stay in place.** They are those of stars, dust and nebulae.
- **One plain kind,** a slope with a bend, takes whatever no other explains.

The prior tries every kind of galaxy at 34 redshifts from 0 to 13. For given \(k\) and \(\delta\) all is
normal, so both the probability and the guess of a filter are exact. The guess is the mean of
the light over all kinds and redshifts, and its variance counts how much they differ.

The spectra began with the light of sources in two public catalogues, some with a measured
redshift, and then went on learning from exposures with the rest of the networks.

### A Solve across Blurs

A telescope on the ground beside one in space, or WISE beside Euclid, blurs many sources of the
sharp one into one. The sharp filters then know best where its light is, and roughly how much
there is. So they first tell the light \(g\) of the blurry filter on their own scale, without
its exposures. The sky of the blurry filter \(b\) is this light with three errors, all seen
through the filter's own blur \(B_b\):

\[
B_b \ast \left( g_b + \sigma_b\, a_b + s_b\, c_b \right) + z_b .
\]

- **An error of each cell,** \(\sigma_b a_b\), independent of its neighbours.
- **An error of the colour,** \(s_b c_b\). A source that is redder than usual is so in all of
  its cells, and in neighbouring filters. So \(c_b\) is smooth over ten times the sharpest blur,
  counts in proportion to the light, and is alike in filters of similar wavelength.
- **A free zero,** \(z_b\), of each filter.

All three are Gaussian, so one linear system with the blurs of all exposures gives the sky and
its error. This way serves the filters that `gather` puts on
[wider cells](records.md#join-sharp-and-blurry-telescopes).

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
mean square of what the sky leaves in it is 1.12 to 1.34 times that of the noise, where the
light is more than five times the noise. The best of three images that know only that
nothing is negative leaves 1.40 to 1.94 times.

## How Well It Does

The table compares it with classical skies on 45 public fields that no training has read:
blank sky, galaxies, clusters, nebulae and stars, from 0.27 to 22 micron. An entry is the
squared error of the sky over that of the best classical one, in the median of the filters
of all fields, by the signal-to-noise ratio that the given exposures show over one blur.
Below 1 the learned prior is better.

A look at 28 of the 51 sets of scores came before the last training. It showed Euclid
behind, so other fields of Euclid joined that training. The first scores also showed that the
stated errors were too small, so the third network was taught in another way. Nothing else was
chosen on these fields.

| Telescope | Fields | Exposures | Below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | Above 200 |
|---|---|---|---|---|---|---|---|---|
| JWST | 18 | 1 | 0.50 | 0.37 | 0.51 | 0.56 | 0.65 | 0.87 |
| JWST | 18 | 3 | 0.56 | 0.53 | 0.52 | 0.55 | 0.72 | 0.47 |
| Hubble, beside JWST | 6 | 1 | 0.92 | 0.82 | 0.64 | 0.61 | 0.78 | 0.45 |
| Hubble, beside JWST | 2 | 3 | 1.43 | 1.20 | 0.96 | 0.84 | 1.06 | 2.13 |
| CFHT MegaCam | 6 | 1 | 0.03 | 0.67 | 0.59 | 0.69 | 0.63 | 0.76 |
| CFHT MegaCam | 4 | 3 |  |  |  | 0.63 | 0.58 | 0.79 |
| WISE | 10 | 1 | 0.61 | 0.38 | 0.58 | 1.07 | 1.31 | 1.27 |
| WISE | 10 | 3 | 0.76 | 0.57 | 0.62 | 0.97 | 1.09 | 0.99 |
| Euclid | 11 | 1 | 0.39 | 0.35 | 0.47 | 0.66 | 0.73 |  |
| Euclid | 11 | 2 or 3 | 0.35 | 0.35 | 0.43 | 0.76 | 0.82 |  |

- **How the error is measured.** Two halves of the other exposures check each sky. The
  product of what it leaves in the one and in the other holds no noise on average.
- **What it is compared with.** The best classical sky is picked afterwards for each entry of
  each filter, from eight coadds with different smoothing and from up to 60 fits by
  `Positive` of 5 to 2,560 steps, some on cells half as wide. No user could pick so well. The
  learned prior had the two passes that [bright sources](#bright-sources) need, and always
  the same settings.
- **Where a classical fit does as well.** Bright stars in WISE's images gain nothing, and
  neither do Hubble's filters from three exposures, though only three filters tell. In the
  Galactic centre, where the stars crowd, the median ratio of all entries is 1.05. In F090W
  the pixels of JWST are wide for the blur. There, from one exposure of a star field,
  `Positive` with 1,280 steps on cells half as wide had 0.6 to 0.7 times the squared error of
  the learned prior above a signal-to-noise ratio of 10.
- **Its stated error.** Below a signal-to-noise ratio of 50, the stated variance is in the
  median 0.8 to 1.2 times the squared error of a filter at one brightness for JWST and
  Hubble, 0.7 to 1.6 times for MegaCam, 0.5 to 1.0 times for WISE and 0.9 to 1.6 times for
  Euclid. Above 50 it is mostly 0.5 to 0.7 times, because a few places are much worse than the
  usual one. In 65% of all cases it is within a factor of two. Where an error matters, check
  it against an exposure that the sky was not given.
- **Its cost.** A target of 1,068 by 1,068 cells in five filters takes about 40 seconds on four
  CPU cores, after its record is gathered. A million cells of one filter take
  4 seconds there.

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

How good are these errors? On ten fields that no training read, exposures left out told how
wrong such sums are, for apertures of one to eight blurs in radius. In the median the stated
variance is this many times the real one:

| Exposures of | Stated over real variance |
|---|---|
| JWST | 0.5 to 1.0 |
| CFHT MegaCam | 0.7 to 1.2 |
| Euclid | 0.8 to 4 |
| WISE | 0.5 to 0.7 |
| Hubble | 0.4 to 0.8 |

For JWST and Hubble the low ends are the widest apertures, and for JWST an aperture less its
ring or a shape comes out better than an aperture alone. In a field crowded with stars
Hubble's errors are the least sure: the stated variance is 0.2 to 0.5 times the real one.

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

Name the filters that you want. They need no exposure, because one sky answers for all of them.

```python
# fragment: `record` as above
sky = infer(record, Learned(), bands=["F150W", "ACS F814W"])
mean, variance = sky.image("F150W")
```

Each of them comes with the blur of the filter next to it in wavelength. For a filter that
torchsky does not know, say its pivot wavelength and its width in micron:
`bands={"my filter": (1.02, 0.05)}`. To see the sky as an instrument with its own blur would,
give one exposure of it and mask all its values:

```python
# fragment: `exposures` as above; `planned` is an exposure in another filter, with any values
from dataclasses import replace

import torch

blank = replace(planned, mask=torch.zeros_like(planned.data, dtype=torch.bool))
sky = infer(gather([*exposures, blank], target), Learned())
```

Such a guess is as good as the colours of the sources are usual. On the test fields
[above](#how-well-it-does), the light of a filter without exposures was off by this much, as a
root mean square over the pixels of one brightness, in the median:

| Filter of | This prior | A power law through the two nearest filters |
|---|---|---|
| JWST | 47% | 44% |
| Hubble | 62% | 112% |
| CFHT MegaCam | 16% | 29% |
| WISE | 63% | 54% |
| Euclid | 52% | 36% |

So the prior is ahead for Hubble and CFHT, and a power law for WISE and Euclid. For light near
the noise, the prior misses by more than for bright light. The stated variance was 1.7 to 5.4
times the real squared error in the median, so it is on the safe side.

### Say What Is Known of Redshifts

A redshift tells which part of its spectrum a galaxy shows in each filter. Two filters often
leave it open. If you know it from elsewhere, say so:

```python
# fragment: `record` as above; `ra`, `dec` and `z` are those of sources with a redshift
from torchsky.experimental.learned import Redshifts

known = Redshifts(ra, dec, z, error=0.01, sure=0.95, radius=0.3)
sky = infer(record, Learned(redshifts=known), bands=["F150W"])
```

`sure` is the chance that a redshift is right, and `still` marks a row that says instead that a
source does not shift, as a star. A source may have several rows. What is left of the chance,
and every place without a row, the prior decides by itself. Do not give a redshift that comes
from the light in the record, because its noise would count twice.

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
- **A background of about zero.** Take it out before you gather. What is left of it, up to
  about ten times the noise of a value, the prior finds from the light of all filters
  together.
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
- **A guess is not a measurement.** Where the exposures say little, the sky is what usually
  is there. A faint source of a rare kind comes out too low or too smooth until the data
  outweigh the prior. Look at `Record.residual` before you claim something new, and at
  `Record.detect`, which knows no prior.

## See Also

- [Records](records.md): exposures, sums, fits, fluxes and changes.
- Reference: [`torchsky.experimental.learned`](../reference/experimental-learned.md).
