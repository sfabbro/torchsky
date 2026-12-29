# Records

!!! warning "Experimental surface"
    `torchsky.experimental.record` is under test. Names, signatures and
    behaviour may change or disappear without a deprecation period, and no
    stable namespace re-exports it.

A **record** is everything that a set of exposures says about the sky, kept as a
few maps. You gather it once. After that a fit, a coadd, a search for sources or
a joint flux no longer opens the exposures, and costs the same for ten of them
and for ten thousand.

A coadd loses information: it averages sharp exposures with poor ones, and its noise
is correlated between pixels. A record loses nothing that matters to a fit. Its
chi-square is that of the original pixels for any sky you try, to the
[accuracy below](#accuracy).

## How It Works

Value \(i\) of an exposure is the sky \(s\) seen through the instrument, plus
noise: \(d_i = (K * s)(x_i) + n_i\). Here \(K\) is the blur with the pixel
included, \(x_i\) is where the value points, and \(w_i\) is its inverse variance.
Up to a constant, the chi-square of all exposures is then

\[
\chi^2(s) = \langle W, (K * s)^2 \rangle - 2\,\langle D, K * s \rangle,
\qquad D = \sum_i w_i d_i\, \delta_{x_i}, \quad W = \sum_i w_i\, \delta_{x_i} .
\]

The sums \(D\) and \(W\) are the record. A telescope passes no detail finer than
\(\lambda / D_{\rm tel}\), so only the smooth part of both sums can matter, and it
fits on a regular grid. This holds for any dither, rotation, distortion, mask,
weight and undersampling.

A blur that changes over the detector, or from one exposure to the next, is
written as a few fixed kernels with coefficients that change. The record then
keeps one pair of sums per kernel and pair of kernels.

```mermaid
flowchart LR
    E["Exposure<br/>values, variance, WCS, Response"] -->|gather| R["Record<br/>a few maps"]
    R -->|"infer(prior)"| S["Sky<br/>mean, variance"]
    S -->|predict| E
    S -->|"calibrate, whiten"| E
    R --> Q["coadd · detect · measure<br/>residual · change"]
```

## The Names

| Name | What it is |
|---|---|
| [`Exposure`](../reference/experimental-record.md#torchsky.experimental.record.Exposure) | Calibrated values, their variance, where they point, the band (a filter, or a range of energy or frequency), and the blur |
| [`Response`](../reference/experimental-record.md#torchsky.experimental.record.Response) | The blur, in the instrument's own pixels |
| [`Record`](../reference/experimental-record.md#torchsky.experimental.record.Record) | The sums of many exposures, per filter |
| [`Sky`](../reference/experimental-record.md#torchsky.experimental.record.Sky) | An estimate of the sky as the telescope passes it, with its variance, and with [sums over it](learned-prior.md#measure-an-aperture-or-a-shape) |
| [`gather`](../reference/experimental-record.md#torchsky.experimental.record.gather) | From exposures to a record |
| [`infer`](../reference/experimental-record.md#torchsky.experimental.record.infer) | From a record and a prior to a sky |
| [`predict`](../reference/experimental-record.md#torchsky.experimental.record.predict) | From a sky to the pixels of any exposure |
| [`calibrate`](../reference/experimental-record.md#torchsky.experimental.record.calibrate) | From exposures and a sky to better pointings, gains and backgrounds |
| [`whiten`](../reference/experimental-record.md#torchsky.experimental.record.whiten) | From exposures and a sky to exposures without the noise that they share |

Records add and subtract. `record + gather(tonight, target)` is the record of all
nights, and `record - gather([bad], target)` takes one exposure out again.

## A First Record

Six exposures of two blended stars, each moved and turned, go into one record.
The record then finds the stars, solves their fluxes together, makes an image,
and predicts an exposure that it has not seen.

<!-- docs: run -->
```python
import math

import torch

from torchsky.experimental.record import Exposure, Positive, Response, gather, infer, predict
from torchsky.experimental.render import PSFModes
from torchsky.map import plan
from torchsky.wcs import WCS

PIXEL, SIGMA, NOISE = 0.06, 0.9, 0.4  # arcsec; width of the blur in pixels; noise of a value
ra = torch.tensor([150.0, 150.0 + 0.15 / 3600], dtype=torch.float64)
dec = torch.tensor([2.0, 2.0], dtype=torch.float64)
flux = torch.tensor([0.40, 0.15], dtype=torch.float64)  # in MJy/sr times arcsec^2


def expose(i):
    """A detector of 48 x 48 pixels, moved and turned for every exposure."""
    c, s = (PIXEL / 3600 * f(math.radians(15.0 * i)) for f in (math.cos, math.sin))
    header = {
        "NAXIS": 2, "NAXIS1": 48, "NAXIS2": 48,
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
        "CRPIX1": 24.5, "CRPIX2": 24.5,
        "CRVAL1": 150.0 + 7e-6 * i, "CRVAL2": 2.0 - 5e-6 * i,
        "CD1_1": -c, "CD1_2": s, "CD2_1": s, "CD2_2": c,
    }
    noise = torch.randn(48, 48, generator=torch.Generator().manual_seed(i))
    data = NOISE * noise.double()
    x, y = WCS(header).world_to_pixel(ra, dec)
    edges = torch.arange(49, dtype=torch.float64) - 0.5
    for f, u, v in zip(flux, x, y, strict=True):  # each star, integrated over every pixel
        a, b = (torch.special.ndtr((edges - p) / SIGMA).diff() for p in (v, u))
        data += f / PIXEL**2 * a[:, None] * b
    blur = Response(PSFModes.gaussian(SIGMA, oversample=4))
    return Exposure(data, torch.full_like(data, NOISE**2), header, blur, "F277W")


exposures = [expose(i) for i in range(6)]
target = plan(exposures, pixel_scale_arcsec=0.03)
record = gather(exposures, target)
assert record.read_error("F277W") < 1e-3  # the cells are small enough for this blur

found = record.detect("F277W", snr=10)  # the matched filter over all exposures together
assert found["snr"].numel() == 1  # the stars are too close to be two peaks
stars = record.measure("F277W", ra, dec)  # but solved together, both fluxes are right
assert torch.all((stars.flux - flux).abs() < 4 * stars.error)

sky = infer(record, Positive())  # an image of the sky that is never negative
new = expose(7)
left = (new.data - predict(sky, new)) / NOISE  # an exposure that the record has not seen
assert 0.9 < float(left.std()) < 1.1

longer = record + gather([new], target)  # the old exposures are not opened again
assert longer.count == (7,)
```

`gather` reads the exposures one at a time. A generator that opens files keeps
one exposure in memory, however many there are.

## Open Real Exposures

[`open_exposures`](../reference/experimental-telescopes.md#torchsky.experimental.telescopes.open_exposures)
opens the calibrated exposures of every camera in torchsky's table of instruments: JWST's
NIRCam, Hubble's ACS and WFC3, Euclid, WISE, GALEX in the ultraviolet, XMM-Newton in X-rays,
and ZTF on the ground. You can [add others](#add-an-instrument). Every archive has its own
units, flags, noise and frame, and here they all come out alike. The blur comes from the
public tables of each telescope, which
[`blur_files`](../reference/experimental-telescopes.md#torchsky.experimental.telescopes.blur_files)
finds for you.

```python
# fragment: needs the files of an archive; `files` lists *_cal.fits, *_flc.fits and others
from urllib.request import urlretrieve

from torchsky.experimental.record import gather
from torchsky.experimental.telescopes import blur_files, open_exposures
from torchsky.map import plan

for name, url in blur_files(files).items():
    urlretrieve(url, f"blurs/{name}")

exposures = open_exposures(files, "blurs")
target = plan(exposures, pixel_scale_arcsec=0.032)
record = gather(exposures, target)
```

- **A small part of the sky:** with `target=target` only the part of each detector that
  shows it is kept.
- **More exposures than fit in memory:** open one file at a time with
  `gather((e for f in files for e in open_exposures(f, "blurs", target=target)), target)`.
- **Shapes, or exposures from different places of a detector:** with `modes=3` the blur of
  JWST, Hubble and WISE [changes over the detector](#a-blur-that-changes-over-the-detector).
- **The classical way too:** [`coadd`](../maps/coadds.md) and the other functions of
  `torchsky.map` take these exposures as they are. `coadd(exposures, target,
  kernel="drizzle_square")` drizzles what `gather(exposures, target)` gathers.
- **A blur of your own:** give a `Response` in place of the folder, or a function that
  returns one for each exposure. From the ground, let this function
  [measure the blur from the stars](measure-psf.md#exposures-from-the-ground). Do the same
  for bright stars in Euclid's visible camera, and plan cells of 0.06 arcseconds. Its public
  table has one value per pixel, and puts 5% too much of a star's light within 0.3
  arcseconds.

[An example](../published-examples/jwst_learned_sky.py) fetches nine exposures of SMACS 0723
in three filters, and turns them into one sky.

### Add an Instrument

Another camera needs a few lines in a table, and no code. They say in the words of its files
what a value is:

\[
\text{value} = \text{light} + \text{background} + \text{noise}, \qquad
\text{variance} = \text{that of a blank sky} + \frac{\text{light}}{\text{electrons per unit}} .
\]

| What the lines tell | Their names |
|---|---|
| Which files are its own, and the images in them | `match`, `images`, `absent`, `none` |
| What one unit of a value is worth, and the background in it | `data`, `unit`, `jansky`, `area`, `background` |
| The noise of a blank sky, and that of the light itself | `variance` or `blank`, `electrons` |
| Values that count, that do not, and that are in doubt | `spoil`, `fine`, `doubt`, `grow`, `linear` |
| The band, its wavelength and its width | `filter`, `filters`, `band` |
| Where and when it looked, and how far off the place and the scale may be | `frame`, `corner`, `time`, `pointing_error`, `gain_error` |
| The blur, as public tables or as a formula | `blur` |

What you leave out is found from the image where it can be. Without a background, the darkest
parts of the detector tell it, and without a variance their scatter does. Here is a camera on
the ground that sees a star of magnitude 20:

<!-- docs: run -->
```python
import math
import tempfile
from pathlib import Path

import torch
import torchfits

from torchsky.experimental.record import gather
from torchsky.experimental.telescopes import open_exposures
from torchsky.map import plan

ENTRY = """
["My camera"]
match = {INSTRUME = "MYCAM"}          # words of the header that tell its files
images = {data = "", flags = ["sci", "msk"]}  # the file itself, and the one beside it
jansky = "3631 * 10**(-0.4 * MAGZP)"  # what one unit of the data is worth
electrons = "GAIN"                    # that one unit stands for
linear = "0.8 * SATURATE"             # values above it do not count
band = "my r"
filters.r = [0.64, 0.14]              # pivot wavelength and width, in micron
time = "MJD_OBS"
pointing_error = 0.1                  # in arcsec
gain_error = 0.02
blur = {profile = "(1 + (r / 1.1)**2)**-3", radius = 8, error = 0.02}  # r in arcsec
"""

N, PIXEL, GAIN = 200, 0.5, 4.0  # pixels, arcsec, electrons per count
header = {
    "INSTRUME": "MYCAM", "MAGZP": 27.0, "GAIN": GAIN, "SATURATE": 6e4, "MJD-OBS": 61400.0,
    "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 150.0, "CRVAL2": 2.0,
    "CRPIX1": (N + 1) / 2, "CRPIX2": (N + 1) / 2,
    "CD1_1": -PIXEL / 3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": PIXEL / 3600,
}
fine = (torch.arange(5 * N) - (5 * N - 1) / 2) * PIXEL / 5  # five places along a pixel
star = (1 + (fine[:, None] ** 2 + fine**2) / 1.1**2) ** -3.0
star = torch.nn.functional.avg_pool2d(star[None], 5)[0]
light = 100.0 + star / star.sum() * 10 ** (0.4 * (27.0 - 20.0))  # counts, on a bright night
data = torch.poisson(light * GAIN, generator=torch.Generator().manual_seed(0)) / GAIN

with tempfile.TemporaryDirectory() as folder:
    (Path(folder) / "mine.toml").write_text(ENTRY)
    torchfits.write(f"{folder}/a_sci.fits", data, header=header)
    torchfits.write(f"{folder}/a_msk.fits", torch.zeros(N, N, dtype=torch.int16))
    [e] = open_exposures(f"{folder}/a_sci.fits", instruments=f"{folder}/mine.toml")

found = gather([e], plan([e], pixel_scale_arcsec=0.4)).measure("my r", [150.0], [2.0])
microjansky = 1e12 * math.radians(1 / 3600) ** 2  # in one MJy/sr times arcsec^2
flux, error = (float(m[0]) * microjansky for m in (found.flux, found.error))
want = 3631e6 * 10 ** (-0.4 * 20.0)  # 36 microjansky
assert abs(flux - want) < 3 * error < 0.2 * want
```

- **The table explains itself.** Every line is described at the top of
  `torchsky/_data/instruments.toml` in the installed package, and the entries below it are
  examples. A line that no reader knows is an error.
- **Try an entry on real files before you trust it.** Every camera so far had something that
  its documents do not say. Look whether the light at empty places scatters as much as its
  error says, whether stars lie where Gaia has them, and whether their light is that of a
  catalogue.

Without a file, make the `Exposure` yourself, from tensors and a header. Its variance is that
of a pixel without a source, and `photon` is what each unit of light adds to it. A record
about a sky, and `calibrate`, count this photon noise from the sky. Never take it from the
value itself: one that happens to be low would get a small variance, and faint fluxes would
come out too low.

### Radio Images

The blur of an image from an interferometer is its beam, and its values are in jansky per
beam. [`GaussianBeam.from_header`](../reference/spectral-measure.md#torchsky.spectral_measure.GaussianBeam)
reads the beam. The noise of neighbouring pixels is alike, as far as the beam reaches, and
a record takes it for new in every pixel. With two thirds of the beam's area in pixels as a
factor on the variance, the light of a point scatters as its error says:

```python
# fragment: `image` and `rms` are tensors in jansky per beam, `header` is that of the image
import math

from torchsky.experimental.record import Exposure, Response, gather
from torchsky.spectral_measure import GaussianBeam

beam = GaussianBeam.from_header(header)
area = float(beam.solid_angle())  # in steradian
unit = 1e-6 / area  # MJy/sr in one jansky per beam
pixels = area / math.radians(header["CDELT2"]) ** 2  # in the area of the beam
variance = (rms * unit) ** 2 * 2 / 3 * pixels
exposure = Exposure(image * unit, variance, header, Response(beam), "3 GHz")
record = gather([exposure], target)
```

With two or more epochs, leave the factor out and call
[`whiten`](#noise-that-rows-columns-and-neighbours-share), which finds what neighbours share.
One image alone has nothing to compare itself with, and `whiten` would take this noise for
light. One field of the VLA Sky Survey, 13 arcmin wide at 3 GHz, shows what this is worth:

| Images | Sources above five sigma | Negative ones |
|---|---|---|
| One epoch, each pixel taken by itself | 1,317 to 1,883 | 1,328 to 1,856 |
| One epoch, with the factor | 3 or 4 | 0 or 1 |
| Three epochs, each pixel taken by itself | 1,826 | 1,867 |
| Three epochs after `whiten` | 7 | 1 |

An image that was not cleaned has a beam with lobes that sums to nothing. Give it as a tensor
on the cells of the target, and search it with `detect(..., beside=True)`.

### Few Photons

In X-rays and in the far ultraviolet, the background may put less than one photon into the
area of the blur. The entry of such a camera gives each value the noise of the background
alone, and what one photon adds to it. A record then holds all that the counts say.

- **Search.** The ratio of `detect` tells how rarely a sky without the source shows as much:
  as rarely as normal noise reaches it. So an empty field gives as many false sources
  with 0.2 photons in a blur as with 2,000, and a faint source needs more light than `snr`
  times its error.
- **Fluxes.** Measure on a record that was gathered without a sky. `measure` counts the
  photons of the sources in your list, and gives the fluxes of the exact fit to the counts. A
  sky that was fitted to the same few photons takes a part of each source for noise, and up to
  half an error of its light is lost.

## Recipes

### Choose a Prior

A prior is any callable that takes a record and returns a mean and a variance. It may also
return how far cells share their errors, as `Sky.shared` holds it.

| Prior | Use it when |
|---|---|
| [`Learned`](learned-prior.md) | You want the least error, in all filters at once, with its size, also for the light in an aperture. Three small networks know what skies look like. |
| [`Positive`](../reference/experimental-record.md#torchsky.experimental.record.Positive) | You want the data alone to speak. The sky is never negative; it has no variance. |
| [`Around`](../reference/experimental-record.md#torchsky.experimental.record.Around) | You have a sky with a variance: a fitted model, last year's, or a smooth guess. The data correct it where they know better. |
| Your own | You have another model or network that turns the sums into a sky. |

The steps that `Positive` needs grow with the light. Its default of 40 is for light up to
about ten times the noise over one blur. Take `Positive(320)` up to a ratio of 50, and 640
to 2,560 steps for brighter stars. More steps change nothing at faint light.

A second pass removes most of what the first one approximated. Use it when
sources are brighter than about a hundred times their noise. The record knows the sky
that it was gathered about, so the prior stays the same.

```python
# fragment: `exposures` and `target` as above; `old` is a Sky with a variance
from torchsky.experimental.record import Around, gather, infer

new = infer(gather(exposures, target, sky=old), Around(old))
new = infer(gather(exposures, target, sky=new), Around(old))
```

### Measure Fluxes Under a Model

`measure` solves all blends together. Pass a sky that describes everything that is
not in your list, such as the galaxy under your stars. The fluxes are then measured
on what this sky leaves, and the data correct its errors to first order.

```python
# fragment: `record` as above; `model` is a Sky without the listed sources
stars = record.measure("F277W", ra, dec, sky=model)
print(stars.flux, stars.error)  # an infinite error: the data cannot tell this source apart
```

The sources lie on a level that is solved with them. By default, all of them within a square
of ten radii of the blur share one, which is best in a crowd of stars. But a galaxy has more
light than a point can take. The rest of it lifts the common level, and the other sources
come out too faint. With `background="own"`, every source has a level of its own over the
cells that it is nearest to. In a tile of Euclid, the errors are then 1 to 4% larger.

A galaxy is no point, and how much of its light a point takes depends on the pixels that see
it. So the same galaxy has another flux in other exposures. Give a sky that has the sources
too, and this goes away: the points are fitted to its image, where all cells count alike, and
the data correct this to first order.

```python
# fragment: `record` as above; `sky` is its Sky, with the sources
sources = record.measure("F277W", ra, dec, about=sky, background="own")
```

| Euclid's near infrared, one filter and dither at a time | Scatter over the stated error |
| --- | --- |
| Sources of 20 to 50 times the noise, as points | 2.2 to 3.3 |
| The same, about a sky | 0.9 to 1.1 |

The errors count the photon noise of the light that the record knows, and what [a wrong
blur](#state-the-error-of-a-blur) moves of it. Gather the record about a sky that has your
sources, `gather(exposures, target, sky=sky)`, so that their own light counts.

### Fit Galaxies

`measure` takes all light of a galaxy if you say how it is spread. `Shapes.sersic` makes the
usual profiles, with a radius of zero for stars. Neighbours are solved together as before.

```python
# fragment: `record` as above; all others are one number for each source of a list
from torchsky.experimental.shapes import Shapes

shape = Shapes.sersic(radius, index, ratio, angle)  # arcsec; degrees from north to east
light = record.measure("F277W", ra, dec, shape=shape)
```

`fit_galaxies` finds the places and the shapes too. It needs a list of places that are right
to about the width of the blur. Each source gets one shape for all bands, and a flux in each.

```python
# fragment: `record`, `ra` and `dec` as above; `later` is the record of another date
from torchsky.experimental.galaxies import fit_galaxies

found = fit_galaxies(record, ["F200W", "F277W"], ra, dec)
print(found.flux, found.error)  # (N, 2); the errors count what is not known of the shapes
again = later.measure("F277W", found.ra_deg, found.dec_deg, shape=found.shape)
```

Stars need no mark, since their radius comes out near zero. How large and how concentrated
galaxies are is learned from the list itself, and it decides for faint sources.

List each galaxy once. On a sharp and deep map, `detect` finds the knots of a bright galaxy
too, and the fit then shares its light among them.

| Total light in Euclid's VIS, against JADES | 20 to 22 mag | 22 to 23 | 23 to 24 | 24 to 25 | 25 to 26 | 26 to 27 |
| --- | --- | --- | --- | --- | --- | --- |
| `fit_galaxies` in VIS, Y, J and H together | +7 ± 9% | 0 ± 7% | +1 ± 6% | −1 ± 8% | 0 ± 9% | +6 ± 16% |
| `fit_galaxies` in VIS alone | +9 ± 12% | +2 ± 11% | +1 ± 8% | −3 ± 9% | −1 ± 13% | +8 ± 16% |
| Sersic fits of Euclid's catalogue | +8 ± 11% | −1 ± 7% | 0 ± 9% | −1 ± 10% | −3 ± 12% | +3 ± 25% |

These are medians and half-widths that hold 68%, for galaxies without bright neighbours on
3.7 square arcmin. All three use the same eight visits and the same places. In Y, J and H the
light scatters as much as that of Euclid's template fits, except for galaxies brighter than
23 mag. For these it scatters by 8 to 11%, and theirs by 4 to 11%.

### Fix Pointing, Gain and Background

`calibrate` compares each exposure with a sky and corrects four numbers: the shift
along both axes, the gain, and the background. It can also leave out wrong values.

```python
# fragment: `exposures`, `target`, `sky` and its `prior` as above
from torchsky.experimental.record import calibrate, gather, infer

exposures, table = calibrate(exposures, sky, reject=5)
print(table["dx_arcsec"], table["dx_arcsec_error"], table["rejected"])
sky = infer(gather(exposures, target), prior)
record = gather(exposures, target, sky=sky)
```

- **Say what you know.** `pointing_error`, `gain_error` and `background_error` are the
  standard deviations of what an exposure states, and zero keeps it. `open_exposures` writes
  the first two on every exposure: Euclid's are right to about 0.01 arcseconds, XMM's to one.
  For exposures of your own, give them to `Exposure` or to the call. The pointing has no
  default.
- **Only clear light has a vote.** A sky holds a part of the noise of its own exposures, more
  of it with `Positive` than with `Learned`. This noise would hold each exposure where it
  stands, and one with more noise than it states would look brighter in every round. So light
  says where an exposure points and how bright it is only where it stands out of the noise of
  this exposure. Where none does, the pointing and the gain stay as they are, and the errors
  in the table say how little is known.
- **The mean gain of a band stays at one.** A sky follows a part of the noise of its own
  exposures, so all of them look a little too bright beside it. Say `reference=True` if the
  sky was made without them and has the right brightness.
- **Stars move, and sources change.** With `motion_error=0.01` single stars may have moved by
  about 0.01 arcseconds. The pointing is then what most patches of the sky agree on, and one
  bright star does not take it along. The same holds for the gain once the blur [states its
  error](#state-the-error-of-a-blur), as with `open_exposures`.
- **Cosmic rays and trails.** `reject=5` leaves out values further than five standard
  deviations from what the sky and the other exposures of the call say about them. It judges
  the means over small squares of the sky too, and so finds light that is too faint in every
  single value, such as the wings of a satellite's trail or a bad column. Make a new sky
  afterwards, as above. The one before still holds a part of every ray, and a record about it
  would keep about 2% of that. This is enough for a false source where a ray was bright.
- **A second look.** A long, bright trail in the first sky hides smaller hits of the other
  exposures beside it. Another call about the new sky finds them. Zero for the errors of
  pointing, gain and background keeps these as they are.
- **One call for each date.** A source that the sky does not know yet stays, because the
  other exposures show it too. So the exposures of a call must see the same sky, and those of
  [another date](#find-what-changed) may not. Where they do not agree, the majority decides,
  and a source that only a few of them show goes out with the cosmic rays. For light that
  changes within days, make one call for each day.
- **Values in doubt.** Some archives mark what may be a cosmic ray, in `Exposure.doubt`. These
  values are left out until the sky or the other exposures explain them.

### Take Out Noise That Stays on the Detector

A part of the noise can stay on the pixels of a detector from one exposure to the next,
such as the noise of the dark frame that was subtracted from all of them. A record takes
it for new noise each time. Exposures that look at one place with the same pixels then
agree on light that is not there.

`whiten` finds this part where the same pixels look at different places, and takes from
each exposure what the others tell about it. It also deals with the noise that the values
of one exposure share, [see below](#noise-that-rows-columns-and-neighbours-share).

<!-- docs: run -->
```python
from dataclasses import replace

import torch

from torchsky.experimental.record import Exposure, Positive, Response, gather, infer, whiten
from torchsky.experimental.render import PSFModes
from torchsky.map import plan

NEW, KEPT = 0.4, 0.3  # noise that is new in every exposure, and noise that stays on the pixels
blur = Response(PSFModes.gaussian(0.9, oversample=4))
chance = torch.Generator().manual_seed(0)
pattern = KEPT * torch.randn(128, 128, generator=chance)


def expose(i):
    """A blank sky, half an arcsecond further on in every exposure."""
    header = {
        "NAXIS": 2, "NAXIS1": 128, "NAXIS2": 128,
        "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
        "CRPIX1": 64.5, "CRPIX2": 64.5, "CRVAL1": 150.0, "CRVAL2": 2.0 + 0.5 / 3600 * i,
        "CD1_1": -0.06 / 3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 0.06 / 3600,
    }
    data = pattern + NEW * torch.randn(128, 128, generator=chance)
    return Exposure(data, torch.full_like(data, NEW**2), header, blur, "F277W")


exposures = [expose(i) for i in range(6)]
target = plan(exposures, pixel_scale_arcsec=0.03)
sky = infer(gather(exposures, target), Positive())
better, share = whiten(exposures, sky)

part = KEPT**2 / (NEW**2 + KEPT**2)  # 0.36 of the variance is not new
assert abs(float(share.diagonal().mean()) - part) < 0.05
before, after = (torch.stack([e.data for e in es]).std() for es in (exposures, better))
assert float(after) < 0.9 * float(before)
```

How much it is depends on the filter and the exposure time. JWST saw each of two star
fields seven or eight times per filter. All these exposures tell the pattern, three of them
make the sky, and others check it:

| Exposures | Share of the variance that is not new | Squared error of the sky, with `whiten` over without it |
|---|---|---|
| Long, F277W | 36 to 37% | 0.64 to 0.97 |
| Long, F444W | 24 to 25% | 0.75 to 1.03 |
| Shorter, F300M and F360M | 13 to 14% | 0.91 to 0.99 |
| Shorter, F444W | 6 to 7% | 0.98 to 1.02 |
| Below 2.4 micrometres | 1 to 4% | Not measured |

The last column runs over six classes of brightness. The gain is largest at a signal-to-noise
ratio between 3 and 10. It fades at bright sources, whose own photons make most of the noise.

- **Give all exposures of a detector**, of every filter and field that one sky covers. What
  they do not share stays as it is, so filters and detectors can be mixed.
- **Every array must begin at the same pixel of the detector.** For cutouts, fill the rest
  with values that the mask leaves out.
- **Give the exposures as they came.** The second time, `whiten` would find only what the
  first call could not tell.
- **Dither.** What exposures of one filter share at one place looks like light, so
  `whiten` leaves it in. It raises their variance instead, so that their sum does not claim
  more than it knows. How much they share shows at the highest frequencies of the pixels,
  where the blur lets almost no light through. Two such exposures alone give 37% for F277W
  and 24% for F444W in the first star field, as all eight do in the table.

#### Noise That Rows, Columns and Neighbours Share

The electronics drift while they read a detector. So the values of a row share a level, the
values of each half of it share one more, and so on. `whiten` takes from each value what the
rest of its row and of its column tells about these levels. Values so close that they can
hold the same source do not tell of each other, so a source that the sky lacks keeps its
light.

Neighbours can share noise that no other value tells. Then the light of a point scatters more
than its values say, and `whiten` raises the variances of the filter by as much. It compares
the exposures of one place with each other for this, so it does not matter how closely the
sky follows them. At one place that Euclid saw in 24 exposures, the light of a point had 1.21
times its stated variance in H and 1.14 times in J before, and 1.02 and 1.01 times after.

### Find What Changed

Two epochs rarely sample the sky at the same places, so subtracting their images
leaves artefacts at every bright source. `change` compares what one sky leaves
in both records instead, even through two different blurs. The noise of both adds up,
with the photon noise of the light of this sky.

```python
# fragment: `before` and `after` are lists of exposures; `sky` was fitted to both together
from torchsky.experimental.record import gather

early, late = (gather(e, target, sky=sky) for e in (before, after))
change = late.change(early, sky)
appeared = change.detect("F277W", snr=6)
vanished = change.detect("F277W", snr=6, negative=True)
```

The sky need not be exact. What it misses in both records is solved for, up to about 30
times the noise in the area of one blur, and what this freedom costs is part of the error.
Use a sky from [`Around`](#choose-a-prior) or [`Learned`](learned-prior.md), though. In ten
made-up fields with two blurs and sources up to 3,000 times the noise, `Around` left one false
change above six sigma, and the cruder sky of `Positive` alone about ten in each field.

[An example](../published-examples/jwst_supernova.py) finds a supernova of 30 nJy this way, in
twelve JWST exposures of four dates that come from four detectors at four roll angles. It
follows the source as it fades over ten weeks.

![The place before and after, what is new, and the flux of the new source on three dates](../assets/gallery/examples/jwst_supernova.png)

For the fluxes of known sources on both dates, measure each date about this sky. The
shape of a galaxy then does not matter, because the flux is what a date shows beyond it.

```python
# fragment: `early`, `late` and `sky` as above; `ra` and `dec` are positions of sources
import torch

then, now = (r.measure("F277W", ra, dec, sky=sky) for r in (early, late))
sigmas = (now.flux - then.flux) / torch.hypot(now.error, then.error)
```

Beside a bright source, a wrong blur or pointing passes for a change. So run
[`calibrate`](#fix-pointing-gain-and-background) first, with one call for each date if it
looks for cosmic rays, and [state the error of the blur](#state-the-error-of-a-blur), as
`open_exposures` does.

### A Blur That Changes Over the Detector

Give the blur as several tables and a function that returns their coefficients at
any pixel. Table 0 is the blur itself, the others change its shape.

```python
# fragment: `tables` has shape (3, M, M), four samples per pixel
import torch

from torchsky.experimental.record import Response
from torchsky.experimental.render import PSFModes


def coefficients(x, y):
    return torch.stack([torch.ones_like(x), x / 1024 - 1, y / 1024 - 1], -1)


blur = Response(PSFModes(tables, oversample=4, pixel_integrated=True), coefficients)
```

Exposures of one filter may each bring their own blur, for example because the
telescope rolled between visits. The record writes them all with as few kernels as
reproduce every blur to 0.1%.

A sky can only predict an exposure whose blur went into its record. To compare a new
visit with the sky of an older one, gather its exposures too and mask all their values:

```python
# fragment: `old` and `new` are the exposures of two visits
from dataclasses import replace

import torch

from torchsky.experimental.record import Positive, calibrate, gather, infer

blurs = [replace(e, mask=torch.zeros_like(e.data, dtype=torch.bool)) for e in new]
sky = infer(gather([*old, *blurs], target), Positive())
new, table = calibrate(new, sky, reference=True)
```

### Measure How Stars Move

[`Record.motion`](../reference/experimental-record.md#torchsky.experimental.record.Record.motion)
says how far a source lies from where a sky has it, and how much brighter it is. Take one
sky for all dates, and one record for each. The difference between two dates is the motion,
whatever the sky has wrong.

```python
# fragment: `before`, `after` and `sky` as above; `ra` and `dec` are positions of stars
from torchsky.experimental.record import gather

old, new = (
    gather(e, target, sky=sky).motion("VIS", ra, dec, sky) for e in (before, after)
)
east = new.east_arcsec - old.east_arcsec
error = (new.covariance + old.covariance)[:, 0, 0].sqrt()
```

The exposures need the same pointing to that accuracy, so
[calibrate them](#fix-pointing-gain-and-background) against the same sky, with a
`motion_error`. For more than two dates, fit a line and the parallax to the shifts of all of
them. The errors count the noise and [what a wrong blur does](#state-the-error-of-a-blur).
They grow where the middle of a star is missing, for example because it was saturated.

An exposure still follows the brightest star in its field a little, by 4 to 5% of the star's
motion where the field is an arcminute wide. The galaxies around it then seem to go the other
way. Their mean motion should be zero, so take it off all motions.

Where the blur of a date is not quite what its table says, all sources of a small field seem
to change their light by the same share. Compare a source with the many around it before you
call it variable.

### State the Error of a Blur

No blur is exact. Beside a bright source, the light that it gets wrong can stand far above
the noise. `Response(modes, error=0.01)` says that it gets 1% of the light of a point source
wrong. Fluxes, motions, changes and detections then count it, and so does `calibrate`.

The error counts once a record knows the light, so gather about a sky. It is largest on the
source and falls with the distance \(r\) from it, as \(r^{-1.5}\). A source \(w\) times as wide
as the blur has less of it, by \(w^{-2.5}\). Real blurs follow this law, over all the
telescopes below.

Sources that did not change between two dates tell how large the error is. `open_exposures`
states these numbers:

| Blur | Share of a source that one date gets wrong | Pairs of dates |
|---|---|---|
| JWST NIRCam | 1.9% | 107 |
| JWST NIRCam, a filter without a table of its own | 4.0% | 31 |
| Hubble ACS | 2.3% | 29 |
| Hubble WFC3 UVIS | 2.5% | 8 |
| Hubble WFC3 IR | 1.3% | 49 |
| Euclid VIS | 1.1% | 100 |
| Euclid NISP | 0.8% | 300 |
| WISE | 0.5% | 88 |

It adds how much the blur changes over the detector, if one blur stands for all of it. The
public tables tell this themselves: their mean gets the light of a star wrong by 0.8 to 3.4%,
depending on the camera and the filter, and with `modes=5` only 0.1 to 0.3% are left. A blur
that [`measure_psf`](measure-psf.md) finds states its error as well.

Exposures with small offsets do not show this error. Each source falls on nearly the same part
of the detector every time, so it gets the same wrong light. In three such exposures of
Hubble's infrared camera, the light of the 70 brightest sources agrees to 0.5%, where 2.1% are
stated.

An error that is new in every exposure is not in these numbers. In single exposures of
Euclid's infrared camera the light of bright sources is off by 2 to 3%. Over the exposures of
a date this averages out.

The exposures of one record count as sharing their error, because they often share their
blur. Those of the two dates in `change` do not. The variance of a `Sky` leaves it out.

### Join Sharp and Blurry Telescopes

One record and one sky serve telescopes whose blurs differ by a large factor. Choose the
target for the sharpest one, and give `gather` all exposures:

```python
# fragment: `euclid` and `wise` are lists of exposures; `target` has cells for Euclid's blur
record = gather(euclid + wise, target)
sky = infer(record, prior)
flux = record.measure("WISE W1", ra, dec)
image, variance = sky.image("WISE W1")  # on the cells of `target`, as for every band
```

A band whose blur covers many cells of the target gets wider ones, 2, 4, 8 ... times as wide
and at least eight across its blur. Its sums and solves then cost as many times less: for
WISE on Euclid's cells, 64 times. All reads mean the same and take places on the sky, or
answer on the cells of the target.

- **Where the maps are.** `record.bands` names all bands. The tensors `record.data`,
  `record.weight` and `record.kernel` hold those of `record.own`, and `record.wider` is the
  record of the others. A [`Sky`](../reference/experimental-record.md#torchsky.experimental.record.Sky)
  is built alike.
- **Records that you add.** The first exposure of a band sets its cells. So records of the
  same telescopes on one target add up, as before.
- **One size for all.** `gather(..., wider=False)` keeps every band on the cells of the
  target. `fit_galaxies` needs that, since it fits one shape to all bands.

### Map a Survey in Tiles

A target is flat, and the sky on it is made in one go. So a survey is made in parts.
[`Tiles`](../reference/experimental-tiles.md#torchsky.experimental.tiles.Tiles) takes the
pixels of a HEALPix grid for these parts, and gives each of them a target. Every position
belongs to one tile, so a source that lies in the overlap of two targets counts once.

The files of a survey do not fit into memory. `open_exposures` on the device `"meta"` reads
only their headers, which is enough to find the tiles of each file. Then every tile opens its
own files, in any order and on any number of machines:

```python
# fragment: files is a list of exposures of one or several telescopes
from collections import defaultdict

import torch
import torchfits

from torchsky.experimental.learned import Learned
from torchsky.experimental.record import gather, infer
from torchsky.experimental.telescopes import open_exposures
from torchsky.experimental.tiles import Tiles

tiles = Tiles(order=12, pixel_scale_arcsec=0.05)
where = defaultdict(list)
for file in files:
    for tile in tiles.seen_by(open_exposures(file, "blurs", device="meta")):
        where[tile].append(file)

for tile, some in where.items():
    target = tiles.target(tile)
    exposures = open_exposures(some, "blurs", target=target)
    record = gather(exposures, target)
    sky = infer(record, Learned())
    found = record.detect("Euclid VIS", snr=5, beside=True, background="own")
    mine = tiles.at(found["ra_deg"], found["dec_deg"]) == tile
    image, variance = sky.image("Euclid VIS")
    image = image.where(tiles.owned(tile), torch.nan)
    torchfits.write(f"sky_{tile}.fits", image, header=target.header)
```

- **The size.** Four tiles make one of the next lower order. Take an order whose targets fit
  into memory: order 12 with cells of 0.05 arcsec has 1,200 by 1,400 cells with its margin.
- **The margin.** A sky is less certain near the border of its target. In four filters of
  NIRCam it differs from that of a wider target by 0.3 of its error at 10 cells from the
  border, and by 0.2 at 100 cells, the default.
- **The list.** With `beside=True`, a source stays only if the light needs it beside its
  neighbours, each on [a level of its own](#measure-fluxes-under-a-model). Otherwise the wings
  of a star count as sources beyond a gap between detectors.

## Accuracy

| Step | Error | What to do |
|---|---|---|
| Reading a sky between cells | 0.05% with three cells across the blur; [`read_error`](../reference/experimental-record.md#torchsky.experimental.record.Record.read_error) gives it for yours | Plan smaller cells |
| Sharing values between cells, which blurs the light a little | A sky lacks 2% of the light in the middle of a star with 2.2 cells across the blur, 0.8% with 3 | Gather a second time with `sky=`; the error then acts only on the difference from this sky. `detect`, `measure` and `motion` allow for it |
| The same, for a single exposure whose blur is under two pixels wide | The light of a star changes with its place in a pixel: by 3% (root mean square) for a blur of 1.2 pixels on cells of half a pixel, 0.5% for 1.6 pixels, less than 0.1% for 2 | Gather a second time with `sky=`, or dither |
| Adding variances that hold the photon noise of a bright source, which change fast from pixel to pixel | The stated error of its flux is up to 7% too small with 3.2 cells across the blur, 2% with 4.5 | Tell this noise as `photon`, or plan smaller cells |
| Writing blurs with shared kernels | At most 0.1% (root sum of squares) | None |
| Turning and scaling the blur at one point of the detector | The change of pixel scale over the detector, often below 1% | Add tables with coefficients |

## Tests on Real Exposures

Nine JWST NIRCam exposures of the galaxy cluster SMACS 0723 in F277W went into a
record with cells of 0.032 arcsec, gathered about its own first sky for the three
chi-square tests. The scripts are in campaign `sky_record` of
[torchsky-harness](https://github.com/astroai/torchsky-harness).

| Test | Result |
|---|---|
| Change of chi-square when 200 sources of signal-to-noise near 40 are added, record against pixels | 334,722 against 334,738: 0.005% apart |
| The same from moving the whole sky by 0.6 milliarcsec | 12,393 against 12,794: 3% apart |
| The same from a ripple of 1% in the light of every source | 684 against 696: 2% apart |
| Fluxes of 18 sources, against [`profile_crowded_field`](../reference/catalogs.md#torchsky.catalogs.profile_crowded_field) on the pixels | 0.05 standard deviations apart in the median, with a scatter of 0.23 |
| The same for 137 sources in the crowded middle of the cluster | 0.08 standard deviations apart in the median, with a scatter of 0.22 |

Euclid saw GOODS-South in August 2024 and in January 2025. The fluxes on both dates were
measured in 100 fields of 2.3 arcmin, about the sky that `Learned` made of all exposures. The
table gives the scatter of the difference over its stated error, where 1 is right.

| Filter | Sources of 3 to 10 times the noise | 10 to 30 | 30 to 100 | 100 to 300 |
|---|---|---|---|---|
| VIS | 1.02 | 1.05 | 1.22 | 2.13 |
| Y | 1.02 | 1.03 | 0.97 | 1.32 |
| J | 1.03 | 1.05 | 1.02 | 1.14 |
| H | 1.06 | 1.06 | 0.97 | 0.81 |

The error of the blur counts here. Without it the last column would be 3.47, 2.52, 2.08 and
1.38. In VIS some sources did change: stars [moved](#measure-how-stars-move) by up to 25
milliarcseconds, and active nuclei became brighter or fainter.

The entries for the ultraviolet, the ground and X-rays were tried on one field each:

| Camera | Files | Scatter of the empty sky over its stated error | Places | Light |
|---|---|---|---|---|
| GALEX | The sum of 73 visits, far and near ultraviolet | 1.00 | Within 0.5 arcsec of Gaia's | 0.98 and 1.04 times that of the archive's catalogue, for lone stars |
| ZTF | Four exposures of one field in r | 0.98 to 1.02 | Within 0.06 arcsec of Gaia's | The same in all four, to 1% |
| XMM-Newton | 134 kiloseconds, three cameras, three bands of energy | 0.98 to 1.08 | Within 0.8 arcsec of ESA's catalogue | With pn 0.98, 0.90 and 1.00 times that with MOS |

From 1 to 2 keV, `detect` with `beside=True` finds 58 sources above five sigma with XMM's two
MOS cameras, and 61 with pn. ESA's catalogue of all observations of the field, which is
deeper, has 56 and 60 of them. `measure` at the places of the whole catalogue gives fluxes
that differ from one camera to the next by 0.86 to 0.95 of what their errors say. In the far
ultraviolet, two single visits of GALEX show 1,108 and 1,223 sources. All but 14 and 13 are
in the sum of the 73 visits.

## Pitfalls

- **Raw values only.** The noise must be independent between values. Gather
  calibrated exposures, not images that were resampled before. For noise that stays on the
  pixels of the detector there is [`whiten`](#take-out-noise-that-stays-on-the-detector), and
  [radio images](#radio-images) need a factor.
- **Leave room.** Values near the border of the target are left out. Plan a target
  that reaches beyond your area by half the width of the blur.
- **A coadd is for looking.** [`Record.coadd`](../reference/experimental-record.md#torchsky.experimental.record.Record.coadd)
  gives an image, but its neighbouring cells have correlated noise. Fit the record.
- **A fit is only as good as its blur.** A table that ends too early leaves the
  light of its wings to the neighbours. In crowded places this can matter more than
  the noise.

## See Also

- [Scenes](scenes.md): operators between a sky and its exposures.
- [PSF conventions](psf-conventions.md): how blur tables are oriented and normalised.
- [Coadds](../maps/coadds.md): weighted images from resampled exposures.
- Reference: [`torchsky.experimental.record`](../reference/experimental-record.md).
