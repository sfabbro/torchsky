# Find Defects and Trails

!!! warning "Experimental surface"
    `torchsky.experimental.defects` is under test. Names, signatures and behaviour
    may change or disappear without a deprecation period, and no stable
    namespace re-exports it.

Some light on an exposure did not come from the sky that a fit describes: cosmic rays,
satellites and aircraft, bad columns, the bleed of a full well. `find_defects` finds it on
a **single** exposure, on the CPU or a GPU, and says for every pixel what is wrong with it
and how sure that is.

It never changes the image. A pixel that is filled in pretends to be a measurement, and
light that was subtracted by mistake is gone for good. What to do about a defect is left to
the fit that uses the image, which has three choices:

| Choice | How | When |
|---|---|---|
| Leave the pixel out | `found.ivar()` is zero there | The default: photometry, coadds, a [record](records.md) |
| Let it count less | `found.ivar(soft=True)` | Robust fits, and cosmic rays at the limit of what can be told |
| Keep it, and model the light | `found.mean()` and its error in `found.variance()`, or [`trail_light`](../reference/experimental-defects.md#torchsky.experimental.defects.trail_light) with gradients | A trail over a source of interest |

## How It Works

What can be told by arithmetic is told by arithmetic, and learning is kept for the rest.

1. **Sky and noise.** The level of the sky and its noise are measured on cells of 128
   pixels for every amplifier, from the data alone. All that follows is in units of that
   noise, so the unit of the image does not matter.
2. **Wells, columns, rows, dead pixels.** Rules find them. A column that stands off its
   neighbours by a small part of the noise is not thrown away: its offset is measured, and
   becomes part of `mean()`.
3. **Cosmic rays.** A small network, taught by the cosmic rays of real dark frames, gives
   each pixel its log odds. Each hit must also be sharper than the stars of the same
   image. This is what keeps the cores of stars safe on a camera that the network never
   saw.
4. **Trails.** Every value is cut to a few times the noise, so that no star outvotes a
   faint line. A fast Radon transform sums these votes along all lines. The best lines are
   fitted on the pixels: their centre, with the shake that the air gives them, their width
   and their light along the way. A trail must carry light over at least half of the chord
   that it cuts from the detector, evenly. The spikes of stars, rows of stars, galaxies,
   the edges of amplifiers and wide bands are told apart by that, and are kept with their
   name in `found.lines`, without a flag.
5. **The camera.** On a mosaic, [`link_trails`](../reference/experimental-defects.md#torchsky.experimental.defects.link_trails)
   puts all pieces of a trail on one line on the sky. Where that line crosses another
   detector, the width and brightness of the trail are known, so a piece that is too
   faint for a search is still found.

The limits of the search rise with the level that random chords reach on the same image,
so a structured sky does not fill with false trails.

## A First Exposure

A simulated exposure with a satellite, a cosmic ray and a bad column.

<!-- docs: run -->
```python
import torch

from torchsky.experimental.defects import Detector, find_defects
from torchsky.quality import QualityBit

SIDE, SKY, GAIN = 384, 400.0, 1.5
r = torch.Generator().manual_seed(1)
y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
noise = (SKY / GAIN) ** 0.5

away = (0.5 * x - y + 90) / 1.25**0.5  # distance from a line
trail = 2 * noise * torch.exp(-((away / 2.5) ** 2))
electrons = torch.poisson((SKY + trail) * GAIN, generator=r)
image = electrons / GAIN
image[200:206, 60] += 900  # a cosmic ray
image[:, 300] -= 3 * noise  # a bad column

found = find_defects(image, Detector(gain=GAIN, saturation=60000))

(line,) = found.trails
assert abs(line.peak / 2 - 1) < 0.1  # in units of the noise of the sky
assert (found.bits[:, 300] & QualityBit.BAD_PIXEL > 0).all()
assert (found.bits[200:206, 60] & QualityBit.COSMIC_RAY > 0).all()

weight = found.ivar()  # zero under the trail, the hit and the column
assert ((weight == 0) == (found.bits > 0)).all()
light = found.mean()  # what the trail adds, for a fit that keeps its pixels
assert abs(float(light.sum() / trail.sum()) - 1) < 0.05
```

`found.bits` are [`QualityBit`](../reference/quality.md#torchsky.quality.QualityBit)
values, so the rest of torchsky reads them as they are, for example
[`build_weight_product`](../reference/quality.md#torchsky.quality.build_weight_product).

## Recipes

### Put an Exposure Into a Record

A record counts the photon noise from its own sky, so it wants the variance without that
of the sources.

```python
# fragment: `image`, `sky`, `header` and `response` are those of one detector
from torchsky.experimental.defects import Detector, find_defects
from torchsky.experimental.record import Exposure, gather

found = find_defects(image, Detector(gain, saturation))
exposure = Exposure(
    image - sky - found.mean(),
    found.variance(),
    header,
    response,
    "r",
    mask=found.ivar() > 0,
    photon=1 / gain,
)
record = gather([exposure], target)
```

### Keep the Pixels Under a Trail

Under a faint trail a source is still measured, with a little more noise. The variance
knows how well the light of the trail is known.

```python
# fragment: continues the one above
from torchsky.quality import DEFAULT_ZERO_WEIGHT_BITS, QualityBit

usable = found.ivar(ignore=DEFAULT_ZERO_WEIGHT_BITS & ~QualityBit.STREAK) > 0
```

### Fit a Trail With the Sky

`trail_light` draws the trail with a gradient in its place, its brightness along the way
and its profile. Start from what was found, and let the fit that knows the sources
improve it.

```python
# fragment: `model` is the light of your sources on the same pixels, with gradients
import torch

from torchsky.experimental.defects import trail_light

line = found.trails[0]
curve = torch.tensor(line.path.curve, requires_grad=True)
along = line.light.along.clone().requires_grad_()
noise = found.background.noise()
trail = noise * trail_light(line, image.shape, curve=curve, along=along)
misfit = (usable * (image - sky - model - trail) ** 2 / found.variance()).sum()
misfit.backward()
```

### Follow Trails Across a Mosaic

```python
# fragment: lists with one entry per detector of an exposure
from torchsky.experimental.defects import find_defects, link_trails

found = [find_defects(i, d) for i, d in zip(images, detectors)]
found = link_trails(images, found, headers)
```

The headers need an astrometric solution good to a few pixels. A trail with fewer than
three pieces is dropped when it leads to the spike of a bright star on a neighbour.

### Work Through Many Exposures

Give each core its own process with one thread: trails and rules do not gain from more.
Compile the network once. Every process then loads the same file.

```python
# fragment: `shape` is that of your detectors; needs a C++ compiler the first time
import torch

from torchsky.experimental.defects import DefectNetwork, find_defects

torch.set_num_threads(1)
network = DefectNetwork.load().compiled(shape, "defects-4612x2048.pt2")
found = find_defects(image, detector, network=network)
```

On a GPU, leave the network out: `find_defects` puts it where the image is, in half
precision.

## Accuracy

On public exposures of MegaCam at CFHT, with 40 detectors of 4612 × 2048 pixels each:

| Question | Data | Answer |
|---|---|---|
| Are known trails found? | 61 pieces on 7 exposures, listed by two other searches and by eye | all 61 |
| Are there false trails? | 250 detectors drawn at random after all limits were set | 30 trails, each of them real to the eye; 2 real ones were seen and refused |
| Is a trail followed to the next detector? | 118 known pieces on 12 exposures, each left out in turn | 117 found from the others |
| Does that make up pieces? | 3339 empty chords beside real trails | 3 taken |
| Are cosmic rays found? | 19 detectors of a field exposed five times: a hit is what the other four do not show | 97% of their pixels; 98% of what is flagged is a hit |
| Are stars safe? | 343 000 pixels of stars on the same detectors | 1 flagged |

What `mean()` leaves of the light of a trail, as a share of it: nothing within 0.4% for
trails brighter than 4 times the noise of the sky, 1% between 1 and 4 times, 7% down to a
third of the noise, and 9% below that. It leaves a little rather than taking too much.

One exposure takes 30 to 43 seconds on four CPU cores, from the file to the linked trails.

## Pitfalls

- **Do not subtract the sky first.** Its level is measured here, and the noise law needs
  it. `found.background` is there to find defects, not to subtract a sky: light that is as
  smooth as its cells is in it.
- **Mask what is known to be bad.** Give `mask` for the pixels that calibration has
  condemned. Those that hold a constant, such as zero, spoil the noise of their cell.
- **`ivar(image)` takes the photon noise from noisy values**, which draws a fit to low
  fluxes. Fits that add the photon noise of their own model want `ivar()`.
- **A trail in the direction of a column or a row** is taken for a fault of the detector,
  and one that runs through a bright star along its spike for the spike.
- **Short pieces are not trails.** A line that is lit over less than half of its chord is
  kept in `found.lines` as `"partial"`, without a flag, unless `link_trails` finds that it
  belongs to a trail on another detector.
- **Rows are measured, not flagged.** Where an amplifier hums, `found.rows` has the
  offsets and `found.mean(rows=True)` adds them.
- **The network knows one camera.** It learned from the dark frames of MegaCam at CFHT.
  The test against the width of the stars protects sources elsewhere, but how many faint
  hits it finds there has not been measured against labels.

## See Also

- [Records](records.md): what the masks and variances are for.
- [Measure a PSF](measure-psf.md): the stars, once the hits are out of the way.
- Reference: [`torchsky.experimental.defects`](../reference/experimental-defects.md) and
  [`torchsky.quality`](../reference/quality.md).
