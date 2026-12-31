# Find Defects and Trails

!!! warning "Experimental surface"
    `torchsky.experimental.defects` is under test. Names, signatures and behaviour
    may change or disappear without a deprecation period, and no stable
    namespace re-exports it.

Some light on an exposure did not come from the sky that a fit describes: cosmic rays,
satellites and aircraft, bad columns, the bleed of a full well, the copy that a bright star
leaves on another amplifier, the ghosts that the camera reflects around it. `find_defects` finds it on a **single** exposure, on the CPU or
a GPU, and says for every pixel what is wrong with it and how sure that is.

It never changes the image. A pixel that is filled in pretends to be a measurement, and
light that was subtracted by mistake is gone for good. What to do about a defect is left to
the fit that uses the image, which has three choices:

| Choice | How | When |
|---|---|---|
| Leave the pixel out | `found.ivar()` is zero there | The default: photometry, coadds, a [record](records.md) |
| Let it count less | `found.ivar(soft=True)` | Robust fits, and cosmic rays at the limit of what can be told |
| Keep it, and model the light | `found.mean()` and its error in `found.variance()`, or [`trail_light`](../reference/experimental-defects.md#torchsky.experimental.defects.trail_light) with gradients | A trail, a ghost or a copy of a star over a source of interest |

Tools that take no mask, such as a detection filter, a neural network or a display, can ask
for `found.restored(image)`: the image with the best guess in place of each hit and bad
pixel, and a variance that says how good the guess is. No fit should use it, because the
pixels around a hole would count twice.

## How It Works

What can be told by arithmetic is told by arithmetic, and learning is kept for the rest.

1. **Sky and noise.** The level of the sky and its noise are measured on cells of 128
   pixels for every amplifier, from the data alone. All that follows is in units of that
   noise, so the unit of the image does not matter. The light may fall off within less than
   a cell, as at the rim of a vignetted field or in the halo of a very bright star. Tiles of
   16 pixels show where, for they lie below the sky of their cell there, and no source does
   that: it only adds light. There the sky follows the tiles, and what lies in a shadow has a
   sky of its own. Full wells are left out of the sky. The limit that a header gives for them
   is often too high, so the image is asked as well: where the wells of an amplifier are full,
   its values pile up, with next to nothing above them. No sky is without noise, so a block
   of 16 by 16 pixels or more that holds one value was not read, or was filled in, and is
   bad. So is an amplifier that shows no sky at all.
2. **Wells, columns, rows, dead pixels.** Rules find them. A column is bad if it stands off
   its neighbours over some 450 rows, or over 200 if it is sharper than the stars, as no
   light can be. One that does so by a small part of the noise is not thrown away: its
   offset is measured, and becomes part of `mean()`.
3. **Cosmic rays.** A small network gives each pixel its log odds. Real hits
   [taught it](#what-the-network-learned-from), on thin detectors and on thick ones, where
   their charge spreads. Two things differ from camera to camera, and are read from the
   image. Some detectors have pixels that are noisier than others, and then five times the
   noise is nothing rare. A hit that stays on one pixel is as likely to leave fifteen times
   the noise as five, while noise gets rare within a few steps. So the values of all lone
   bright pixels show how far up the noise of the image goes, and within its reach a lone
   pixel counts for less. How many pixels are hit depends on the exposure time, the altitude
   and the detector. The share is found that agrees with the answers on the whole image, and
   the odds are set to it. Each hit must also be sharper than the stars of the same image.
   This is what keeps the cores of stars safe on a camera that the network never saw. A star
   that is cut by the border of the detector or by bad pixels looks sharp there, so only
   directions with known pixels on both sides count. The width of the stars is the narrowest
   one on which the peaks of the image agree, so it stays right where galaxies or hits
   outnumber them.
4. **Trails.** Every value is cut to a few times the noise, so that no star outvotes a faint
   line. A fast Radon transform sums these votes along all lines. The best lines are fitted
   on the pixels: their centre, with the shake that the air gives them, their width and
   their light along the way. A trail must carry light over at least half of the chord that
   it cuts from the detector, evenly. A shorter one must be a bright streak of more than 300
   pixels that is even, that stops at once, or that is fifty times longer than wide, as no
   galaxy is. A satellite that flashes shows at least three flashes, and faint light between
   them. A spike goes through the full wells of a star, nearly always through their middle,
   and fades away from it or is lost within fifty times their width. The spikes of stars,
   rows of stars, galaxies, the edges of amplifiers and of shadows, and wide bands are told
   apart by that, and are kept with their name in `found.lines`, without a flag. When
   nothing more is found, the pixels of all stars and galaxies are left out, and the rest
   votes once more: their light is what hides a trail far below the noise.

   Three kinds of trails are looked for first, because another rule would take their light.
   One that fills the wells looks like many bleeds. A geostationary satellite stands still
   while the sky turns, so its trail follows the rows of a camera with north up, and looks
   like an offset of these rows. The trail of a satellite on a polar orbit may follow the
   columns, and looks like bad ones. But it has the soft sides of a star, and bad columns
   have sharp ones. If it begins or ends on the detector, as on a short exposure, its light
   also stops at once, which that of bleeds and of the spikes of stars does not.
5. **The camera.** On a mosaic, [`link_trails`](../reference/experimental-defects.md#torchsky.experimental.defects.link_trails)
   puts all pieces of a trail on one line on the sky. Where that line crosses another
   detector, the width and brightness of the trail are known, so a piece that is too
   faint for a search is still found. Where it does not show at first, the pixels of stars
   and galaxies are left out here as well.

The limits of the search rise with the level that random chords reach on the same image,
so a structured sky does not fill with false trails.

**Crosstalk** needs the whole camera, so it is measured before all that, by
[`measure_crosstalk`](../reference/experimental-defects.md#torchsky.experimental.defects.measure_crosstalk).
The amplifiers of a camera are read in step. What leaks from one to another therefore lands
at the same place of the readout, perhaps on a detector far away. Where one amplifier has
its brightest pixels, all others are looked at, with their rows and columns both ways round.
A star may lie there by chance, so each place has one vote of bounded size, and many must
agree: more than at wrong places of the same exposure, and not only along a line, which may
be a trail that crosses both detectors. What is found is then fitted. A copy is a share of
the light, which may change with the light, and a constant for full wells, because their
light is more than the scale of the data shows. The errors come from leaving out strips of
the detector, so one very bright star cannot pass for certainty. Some copies are bright enough
to pass for stars themselves. What they seem to leave lies where the star leaves something, and
there only the brightest source counts.

**Ghosts** need the whole camera as well. Light that is reflected twice, at a filter, a lens
or the detector, lands out of focus: as a wide disc, the picture of the mirror, with the shadows
of the camera in front of it and of the arms that hold it. Every star throws the same discs, and
their centres move towards the axis of the camera, or away from it, by a fixed share of the
star's distance. So a few numbers describe a filter, and one map of the mirror describes the
shadows in all filters of a telescope.
[`measure_ghosts`](../reference/experimental-defects.md#torchsky.experimental.defects.measure_ghosts)
finds both, and needs no drawing of the telescope. It looks for sharp steps of light that lie at
the same radius and shift around many stars, with one vote of bounded size for each, because
nothing else around a star ends sharply at that distance. Whatever is smooth is left to the star:
its own wide halo may have any round shape, and may be brighter on one side. Then the ghosts of
the brightest stars are laid on each other. What is dark in all of them is a shadow, and of all
maps that explain the light, the one with the shortest edges is taken. The camera stands far in
front of the mirror, so the shadows move a little with the place of the star. How far comes out
of the same fit. The angle that a pixel covers on the sky changes a little over the field, so the
WCS of all detectors is used to measure on the detectors themselves, where a ghost has one size.
[`ghost_light`](../reference/experimental-defects.md#torchsky.experimental.defects.ghost_light)
measures how bright the ghosts of each star are on an exposure. With them it finds where the axis
is on that night, and how far the detectors are turned against the arms, as they are on most
large telescopes to follow the sky. The errors come from sectors around the star that each give
an answer of their own, and what is not clear is left out.

`restored` learns nothing either. The air blurs the sky, so nothing on the image is sharper
than a star, and pixels next to each other share most of their light. How much follows from
the width of the stars, and with the known noise that gives the best linear prediction of a
hidden pixel and its error. Good stars of the same image are then predicted as if they were
hidden, which shows how much their real shape adds to the error. Further than half the width
of a star inside a hole nothing is known, and the variance is infinite there.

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

### Give the Master Flat

An image has to be divided by its flat field before it comes here. If you have the flat, give it
as well. It is not applied again:

```python
# fragment: `raw` is without its bias, `flat` is the master flat it is divided by
found = find_defects(raw / flat, detector, flat=flat)
```

The scale of the flat does not matter. It tells three things that the image shows less well:

- **Bad pixels.** One that records less than half of the light that those around it do, or more
  than twice as much, is bad. So is one where the flat has no value, or less than a twentieth
  of what is typical.
- **Noise.** Where the field is shaded, less light is recorded, and the division raises the noise.
  `variance()` and `ivar()` count that in every pixel, and hits are judged by it.
- **Full wells.** They fill with what was recorded, and not with the value after the division.

You need not look for the file. The header of most calibrated exposures names it, and
[`calibration_files`](../reference/experimental-defects.md#torchsky.experimental.defects.calibration_files)
reads the name there, for CFHT, Hubble, JWST and Las Cumbres:

<!-- docs: run -->
```python
from torchsky.experimental.defects import calibration_files

header = {  # two cards of an exposure of MegaCam at CFHT
    "IMRED_FF": "17Am02.flat.r3.40.01.fits[ccd18]",
    "IMRED_MK": "test.mask.0.40.00.fits[ccd18]",
}
flat, mask = calibration_files(header)
assert (flat.kind, flat.extension) == ("flat", "ccd18")
assert flat.url.endswith("/cadc:CFHT/17Am02.flat.r3.40.01.fits.fz")  # needs no login
```

It opens nothing and fetches nothing. An image of Hubble was divided by the product of all the
flats that its header names. The flats of CFHT are zero where its list of bad pixels has one, so
with them you can leave the mask out.

### Keep the Pixels Under a Trail

Under a faint trail a source is still measured, with a little more noise. The variance
knows how well the light of the trail is known.

```python
# fragment: continues the one above
from torchsky.quality import DEFAULT_ZERO_WEIGHT_BITS, QualityBit

usable = found.ivar(ignore=DEFAULT_ZERO_WEIGHT_BITS & ~QualityBit.STREAK) > 0
```

### Take Crosstalk Into Account

A bright star can leave a faint copy, lighter or darker than the sky, on another detector.
Measure who leaks into whom on a few exposures, and tell `find_defects` what that adds. Here
the stars of one simulated detector leave one per cent of their light on a second one.

<!-- docs: run -->
```python
import torch

from torchsky.experimental.defects import (
    Detector,
    crosstalk_light,
    find_defects,
    measure_crosstalk,
)
from torchsky.quality import QualityBit

SIDE, SKY, GAIN = 512, 400.0, 1.5
r = torch.Generator().manual_seed(2)
y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")


def stars() -> torch.Tensor:
    across, down, bright = torch.rand(3, 80, 1, 1, generator=r)
    away = (x - SIDE * across) ** 2 + (y - SIDE * down) ** 2
    light = 1000 * 300**bright * (1 + away / 15) ** -3
    return light.sum(0).clamp(max=70000)  # the charge that a well holds


first, second = stars(), stars()
leak = 0.01 * first
images = [
    (torch.poisson((light + SKY) * GAIN, generator=r) / GAIN + added).clamp(max=60000)
    for light, added in ((first, 0), (second, leak))
]
detectors = [Detector(gain=GAIN, saturation=60000)] * 2

(pair,) = measure_crosstalk(images, detectors)
assert pair.source == (0, 0) and pair.target == (1, 0)  # detector and amplifier
assert abs(pair.slope / 0.01 - 1) < 0.05
assert abs(pair.full / 700 - 1) < 0.05  # what a full well leaves

nothing, light = crosstalk_light(images, detectors, [pair])
assert nothing is None  # the first detector shows no light of the second
found = find_defects(images[1], detectors[1], crosstalk=light)
copies = found.bits & QualityBit.CROSSTALK > 0
assert copies[leak > 20].all()  # that is a little more than the noise of the sky
assert (found.mean() - leak)[leak > 20].abs().median() < 2
```

On real data, measure on images without their bias but before the flat field, because what
leaks is the signal as it was read. Give all detectors that are read together: two copies of a
star that is not given may pass for a pair. Crosstalk stays the same until somebody works on the
electronics. So one table, made of a few exposures with bright stars, serves all exposures of
that period, also those that show too little of it to be measured:

```python
# fragment: `exposures` holds a list of images per exposure, one per detector
table = ()
for images in exposures:
    table = measure_crosstalk(images, detectors, known=table)  # adds to what is known

lights = crosstalk_light(images, detectors, table)
for image, flat, detector, light in zip(images, flats, detectors, lights):
    if light is not None:
        light = light.divided_by(flat)
    found = find_defects(image / flat, detector, crosstalk=light)
```

Both functions take an `executor`, which runs the detectors side by side. An entry of the
table is a [`Crosstalk`](../reference/experimental-defects.md#torchsky.experimental.defects.Crosstalk):
the two amplifiers and a few plain numbers. If you know from the wiring where to look, ask
for a pair by an entry with infinite errors in `known`. It is then measured however faint it
is, and gains with every exposure.

### Take Ghosts Into Account

Light of a bright star that is reflected twice inside the camera lands around the star as wide
discs, out of focus. They are far fainter than the noise of a pixel, but they cover thousands
of them, and they spoil the light of all galaxies there. Where the discs are, and which parts of
them are dark, is the same for every star of a filter. Once it is known, `ghost_light` measures
on each exposure how bright they are. Here the table is written down by hand, a disc with a round
hole:

<!-- docs: run -->
```python
import torch

from torchsky.experimental.defects import (
    Detector,
    GhostCircle,
    Ghosts,
    find_defects,
    ghost_field,
    ghost_light,
)
from torchsky.quality import QualityBit

SIDE, SKY, NOISE = 1024, 500.0, 10.0
r = torch.Generator().manual_seed(5)
y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
away = torch.hypot(x - 600.0, y - 450.0)

# a star whose halo falls with the distance, and a ring of light: a disc with a hole
image = SKY + 3e6 / (away + 3) ** 2.5 + NOISE * torch.randn(SIDE, SIDE, generator=r)
ring = 6.0 * ((away < 350).float() - (away < 150).float())
image = torch.where(away < 12, 60000.0, image + ring)

table = Ghosts((GhostCircle(350.0, 0.0, 1.0), GhostCircle(150.0, 0.0, -1.0)))  # pixels
header = {
    "NAXIS": 2, "NAXIS1": SIDE, "NAXIS2": SIDE,
    "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 30.0, "CRVAL2": 0.0,
    "CRPIX1": 512.0, "CRPIX2": 512.0, "CDELT1": -5e-5, "CDELT2": 5e-5,
}  # fmt: skip
detector = Detector(gain=1.5, saturation=50000)

field = ghost_field([image], [detector], [header])
(light,) = ghost_light(field, table)
found = find_defects(image, detector, ghosts=light)

inside = (away > 160) & (away < 340)
assert abs(found.mean()[inside].median() / 6 - 1) < 0.1
assert (found.bits[inside] & QualityBit.GHOST > 0).all()
assert (found.ivar()[inside] > 0).float().mean() > 0.99  # these pixels are still good
```

The pixels of a ghost have the bit `GHOST` and keep their weight. What the ghost adds is in
`found.mean()`, and its error in `found.variance()`, so that a fit can take it into account. A
tool that rather leaves these pixels out finds them by their bit.

Measure a filter on whole exposures with bright stars, each divided by its flat field. No guess is
needed. Start with the filter that has the brightest ghosts, and take the exposures with the most
bright stars. The shadows of the telescope are the same in all filters, so the others start from
the map of the first one, and need fewer stars:

```python
# fragment: lists with one entry per detector of an exposure; `exposures` holds some with one filter
fields = [ghost_field(images, detectors, headers) for images, headers in exposures]
table = measure_ghosts(fields)
for circle in table.circles:
    print(circle.radius, circle.shift, circle.share)  # pixels, share of the way to the axis

# `others` holds exposures with another filter
fields = [ghost_field(images, detectors, headers) for images, headers in others]
mirror = Ghosts((), pupil=table.pupil, drift=table.drift)
another = measure_ghosts(fields, known=mirror)
```

`table.pupil` is a picture of the mirror as the detectors see it. Look at it: the camera in the
middle and the arms that hold it must be there, dark and with sharp edges. Keep the tables. They
belong to the filter and the camera, and are good for years.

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

### Fill the Holes for a Tool That Takes No Mask

```python
# fragment: `found` is what `find_defects` returned for `image`
clean, variance = found.restored(image)
measured = found.bits == 0  # keep this next to the image
```

The light of trails, crosstalk and faint columns is taken off, and hits and bad pixels get
the best guess. Full wells keep their value. It needs the width of the stars, which
`find_defects` measures if it finds enough of them; give it `fwhm` otherwise.

### Mask a Line That Is Only Listed

Lines that are not trails for sure are in `found.lines` with the reason, and have no flag. If
yours is one, for example an aircraft far out of focus, flag what lies near it:

```python
# fragment: `found` is what `find_defects` returned for `image`
from torchsky.quality import QualityBit

for line in found.lines:
    if line.kind == "band":
        rows, columns, _, _ = line.path.pixels(image.shape, 1.5 * line.fwhm, image.device)
        found.bits[rows, columns] |= int(QualityBit.STREAK)
```

### Follow Trails Across a Mosaic

```python
# fragment: lists with one entry per detector of an exposure
from torchsky.experimental.defects import find_defects_many, link_trails

found = find_defects_many(images, detectors)
found = link_trails(images, found, headers)
```

`find_defects_many` finds on each image what `find_defects` finds there, and is faster on a
GPU. The headers need an astrometric solution good to a few pixels. Those of raw or roughly
calibrated images may be off by 15 to 60 pixels, and then pieces are missed. A trail with
fewer than three pieces is dropped when it leads to the spike of a bright star on a
neighbour.

### Search an Image From JWST

Detectors that are read many times without a reset show a cosmic ray as a sudden step, so look
for it there, with [`find_jumps`](find-jumps.md). `find_defects` then finds the bad columns, the
dead pixels and the full wells of the image that comes out. No satellite crosses the view of a
telescope so far from the Earth, so leave the search for trails out:

```python
# fragment: a rate image times its exposure time, in electrons
found = find_defects(image, Detector(gain=1.0), mask=good, flat=flat, trails=False)
```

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

On Linux, start these processes with `MALLOC_MMAP_MAX_=0` and
`MALLOC_TRIM_THRESHOLD_=8589934592` in their environment. They then keep the memory of one
image for the next one instead of giving it back, which saves about 15% of the time.

If PyTorch comes from conda-forge, run the process that compiles with `LD_PRELOAD` set to
`$CONDA_PREFIX/lib/libsleef.so`. Without it the compiler finds no vector instructions, and the
file does the same in 2.0 s for such a detector instead of 0.8 s. The processes that load the
file do not need this.

On a GPU, leave the network out: it is put where the images are, in half precision. Give
`find_defects_many` all detectors of an exposure at once. The search for trails consists of
many small steps, and to hand such a step to a GPU takes longer than to do it. So eight
images are searched side by side, and one that is done makes room for the next. If there is
memory for more, set `together` to a larger number. This is what it takes for an exposure of
40 detectors of 4612 × 2048 pixels, on three sevenths of an H100:

| Images searched side by side | Time to find | Memory beside the images |
|---|---|---|
| 1 | 10.7 s | 2.0 GB |
| 4 | 7.8 s | 3.5 GB |
| 8, the default | 6.7 s | 5.5 GB |
| 16 | 6.1 s | 9.6 GB |
| 40 | 5.8 s | 19 GB |

With reading and linking, a process with one CPU thread takes 10.8 s for the exposure. Two
processes on the same GPU take 5.9 s for each exposure, and more of them gain little.

## Accuracy

On public exposures of MegaCam at CFHT, with 40 detectors of 4612 × 2048 pixels each:

| Question | Data | Answer |
|---|---|---|
| Are known trails found? | 61 pieces on 7 exposures, listed by two other searches and by eye | 60 on their own detector, and the last one from the detectors next to it |
| Are there false trails? | 1 905 detectors drawn at random from 1 327 exposures, and the 824 of 21 whole exposures | Ten when these rules first ran on them, one on 270 detectors. Nine of them have their own rule since, and one is left, a wide ridge at a twelfth of the noise. On the random ones 183 lines are real trails, 63 are streaks of stars on four exposures whose telescope moved, five are stray light or a bright row of the readout, and three may be either. On the whole exposures 148 are real, and 19 are stray light of very bright stars, 15 of these on one exposure |
| What is missed? | 59 detectors drawn at random, looked at by eye and on the detectors next to them, with 16 pieces of trails | One, that runs along the rows |
| How faint may a trail be? | 280 narrow trails, 4 to 8 pixels wide, and 320 wide ones, 20 or 35 pixels, added to real detectors | Of 40 narrow ones, 30 are found at 0.18 of the noise of the sky and 39 at 0.27. Of 80 wide ones, 60 are found at a tenth of the noise and 73 at 0.15 |
| Is a trail followed to the next detector? | 156 pieces on 16 exposures, each left out in turn | 154 found from the others |
| Does that make up pieces? | 3 714 empty chords beside real trails | 8 taken |
| Is the light of a trail right? | Trails of known light added to real detectors | Right to 2% in the median. 9% too high for the hardest case, 30 pixels wide at a fifth of the noise |
| What does `mean()` leave of a trail? | 328 pieces of real trails | 0 ± 3% of those brighter than the noise of the sky, 1 ± 7% down to a third of it, −2 ± 15% down to a seventh |
| Are cosmic rays found? | 19 detectors of a field exposed five times: a hit is what the other four do not show | 97% of their pixels; 99.6% of what is flagged is a hit |
| Are stars safe? | 343 000 pixels of stars on the same detectors | None flagged |
| Are hidden pixels guessed well? | Real hits laid on good pixels of 60 detectors | A star with a hit on its core keeps its light to −0.1 ± 0.6%, and its photon noise is 0.6%; 98.4% of the guesses lie within three of their errors |

Other cameras, with the same network and the same limits. What other exposures of the same field
show stands in for labels:

| Camera | Hits | Sources that the other exposures show too |
|---|---|---|
| OmegaCAM, raw frames of a field exposed five times | 96% of the hits above 5 times the noise, and 94% of their pixels, are flagged; 98.7% of what is flagged is a hit, and most of the rest is one bright column | 4 of 559 000 pixels flagged |
| Las Cumbres, telescopes of 0.4, 1 and 2 m, [labels of others](https://zenodo.org/records/5034763) | 96, 99.8 and 99% of their pixels are flagged; 97, 99 and 99% of what is flagged is a hit | 172 of 1.55 million pixels flagged |
| Hubble ACS | 97 to 98% of the pixels of hits above 6 times the noise are flagged | 40 of 4 056 flagged |
| ZTF, a crowded field with stars 1.7 pixels wide | 26 of 35 peaks that only one exposure shows are flagged | None of 107 000 flagged |

On ten more exposures of OmegaCAM, drawn at random and divided by the flat field, the
finder has 15 pieces of three trails, one of these at a tenth of the noise of the sky. The
only lines there that are no trail are two bright rows of a broken detector.

Crosstalk, on six raw exposures of OmegaCAM from 2014 to 2023 and on the 21 exposures of
MegaCam:

| Question | Data | Answer |
|---|---|---|
| Is it found? | Detectors 31 and 32 of OmegaCAM, which are known to show each other's stars | Both ways on all six exposures. In January 2014 a full well left −520 and +215 units, within 3% of what [KiDS](https://arxiv.org/abs/1507.00742) took off in the months before |
| Are pairs made up? | A million pairs and orientations on both cameras | None that the readout rules out. Six more pairs were found among detectors 27 to 32 of OmegaCAM and 13 on MegaCam, and all 19 are turned as the readout demands |
| What is left of a copy? | Copies of up to 40 times the noise on OmegaCAM | At most 0.4 of the noise in the median, at any brightness of the star |
| What does it change? | Nine detectors of OmegaCAM on four nights, with and without it | 27 527 pixels of copies were flagged as bad and 59 still are, 611 as cosmic rays and 58 still are. Of 56 columns that stood off, 22 were copies of bleeds |
| Does a table hold for other exposures? | Neighbours in the readout of MegaCam, measured on nine exposures from 2005 to 2024 | On a tenth, in a narrow band, 0.82 of the noise is expected at the brighter copies, and 0.92 ± 0.03 is seen |

A full well of MegaCam leaves only two to six units on its neighbours. That is a tenth of
the noise in a broad band, but more than the noise in a narrow one.

Ghosts, on whole exposures of MegaCam and OmegaCAM with their full wells left in:

| Question | Data | Answer |
|---|---|---|
| Are the circles right? | The two exposures in i with the most bright stars, taken 1.5 years apart, each measured alone with the mirror from g | The widest circle has a radius of 874.9 ± 0.7 pixels on one and 876.5 ± 1.6 on the other. The two smaller ones agree to 4 and 0.2 pixels |
| Is the mirror right? | Four filters of MegaCam, each without the others | All show the same oval of the camera and the same four arms. The two with the brightest ghosts also show a cross-piece at the end of one of them |
| What does the model leave? | 15 stars on an exposure in r and 24 on one in i that had no part in the table. Where the arms and the hole are is taken from the map of g | In r 21% of the depth of the arms and 1% of that of the hole, in i 10% and 15%. At the edge of the main disc nothing on average, and 7% of its light at a single place in r |
| Does it work on another telescope? | OmegaCAM in r: 156 stars on five exposures that had no part in the table. Where the arms and the hole are is taken from a map of two of these | At most 3% of the depth of the arms, and 2% of that of the hole. At the edge of the main disc 0 to 5% of its light |
| Does it find how the detectors are turned? | The same exposures. The headers have the angle | Within 0.7 degrees on all five, 31 to 69 degrees from the first one of the table |
| Are ghosts made up? | The 40 brightest stars of six exposures, with radii of 0.7 and 1.4 times the right ones, after the real ghosts were taken off | 6 of 480, all fainter than the noise of a cell. With the right radii 114 of 240 stars have a clear ghost |
| How bright are they? | The detectors with the brightest stars | Up to four times the noise of a pixel in i, and ten times in r |

These are the circles, the clearest one first: the radius in pixels, the shift as a share of the
distance of the star from the axis, and the brightness relative to the first one.

| Filter | Circles |
|---|---|
| MegaCam u.MP9302 | 268, 0.7%, 1 · 552, 1.4%, 0.09 |
| MegaCam g.MP9401 | 268, 0.7%, 1 · 954, 2.3%, 0.28 · 1012, 2.5%, 0.10 · 686, 1.7%, 0.13 · 743, 1.8%, 0.06 |
| MegaCam r.MP9601 | 953, 2.2%, 1 · 264, 0.6%, 1.8 · 1017, 2.4%, 0.23 |
| MegaCam r.MP9602 | 267, 0.6%, 1 · 559, 1.2%, 0.11 · 881, 2.0%, 0.08 · 1036, 2.3%, 0.07 |
| MegaCam i.MP9703 | 875, 2.0%, 1 · 265, 0.6%, 2.0 · 556, 1.3%, 0.66 |
| MegaCam gri.MP9605 | 267, 0.6%, 1 · 558, 1.3%, 0.12 · 1030, 2.5%, 0.09 |
| OmegaCAM r_SDSS | 776, −8.8%, 1 · 129, −7.5%, 0.78 · 351, 1.8%, 0.47 · 113, −7.2%, 0.98 · 597, −2.5%, 0.11 |

[Erben and others](https://arxiv.org/abs/0811.2239) give a shift of 2.2% for the wide halos of
this camera.

One exposure of MegaCam takes 32 to 47 seconds on four CPU cores, from the file to the linked
trails. The median of five exposures is 40 seconds. Crosstalk adds 2.5 seconds to that if a
table is at hand, and nine more on an exposure where it is measured, or 18 if all 236
neighbours in the readout are asked for. Ghosts add 14 to 20 seconds if their table is known, and
half a minute on OmegaCAM, where the angle of the detectors is searched as well. The fit itself
stays on the CPU, whatever the images are on. An H100 gathers the light of 36 detectors in 0.3
seconds instead of 4.5, and draws their ghosts in less than 0.1. To measure the table takes 5 to 20
minutes on one core, once for each filter.

### Against Other Tools

[torchsky-harness](https://github.com/astroai/torchsky-harness) compares this finder with the
public ones on 652 public frames with labels (`docs/defect-benchmarks.md` there). Every tool
gets the same pixels and runs with its defaults on one CPU thread. In December 2026, for cosmic
rays, the share of the flags that are right where 95% of the pixels of hits are found:

| Tool | MegaCam | OmegaCAM | Las Cumbres 0.4 m | 1 m | 2 m | Hubble ACS | Hubble WFC3 |
|---|---|---|---|---|---|---|---|
| This finder | 99.8% | 80% | 97.3% | 99.8% | 99.7% | 95.2% | 98.9% |
| [Cosmic-CoNN](https://github.com/cy-xu/cosmic-conn), made on Las Cumbres | 98.9% | 37% | 99.4% | 99.9% | 99.8% | 68% | 98.5% |
| [deepCR](https://github.com/profjsb/deepCR), its model for Hubble ACS | 99.8% | 57% | 0.6% | 99.9% | 71% | 99.2% | 99.8% |
| [MaxiMask](https://github.com/mpaillassa/MaxiMask) | 62% | 0.4% | 7% | 99.0% | 90% | 90.8% | 98.2% |

On Hubble, whose images the network never saw, the networks that deepCR made for its cameras are
better. Hits of dark frames, laid on exposures of FORS2, VIMOS and WFI, are found to 96 to 99.7%
here where 95% of the flags are right. Cosmic-CoNN finds 93 to 99.5% there, but has no such
threshold on the thin detectors of FORS2, and deepCR finds 49 to 99%.

[weightmask](https://github.com/astroai/weightmask) 0.4.1 and
[L.A.Cosmic](https://github.com/astropy/astroscrappy) have no threshold to follow. On MegaCam
weightmask finds 88% of the pixels and 99.9% of its flags are right. L.A.Cosmic finds 81%, and
69% of its flags are right.

Trails: labelled pieces found, and after the plus sign the lines that match no label. The number
of pieces is in the head of the column.

| Tool | MegaCam and OmegaCAM (180) | MegaCam, from orbits (127) | MeerLICHT (68) | Hubble (75) |
|---|---|---|---|---|
| This finder | 169 + 8 | 123 + 4 | 64 + 8 | 75 + 10 |
| [odle](https://github.com/elisabethrachith/odle) | 133 + 2 | 105 + 1 | 61 + 3 | 52 + 0 |
| `findsat_mrt` of [acstools](https://github.com/spacetelescope/acstools) | 121 + 29 | 105 + 26 | 43 + 15 | 68 + 15 |
| [ASTA](https://github.com/FiorenSt/ASTA), its network | 123 + 91 | 95 + 43 | 54 + 19 | 69 + 9 |
| [weightmask](https://github.com/astroai/weightmask) 0.4.1 | 115 + 10 | 84 + 6 | 55 + 5 | 65 + 6 |
| [MaxiMask](https://github.com/mpaillassa/MaxiMask) | 68 + 0 | 67 + 1 | 31 + 0 | 47 + 1 |

[pyradon](https://github.com/guynir42/pyradon) finds as many of the 450 pieces as this finder,
431, but at the threshold of its demonstration it draws 15 000 lines beside them.

The labels of MeerLICHT and of a part of OmegaCAM were drawn by others. The pieces of the second
column were found from the orbits of satellites, by no finder. On MeerLICHT, spikes of very bright
stars pass for trails, because those pictures have 8 bits and show no full well. Four of the ten
lines on Hubble are spikes as well. Four others are faint light that crosses the detectors
straight, and that no other tool shows.

For one detector of MegaCam, this finder takes five to seven seconds on one core,
`findsat_mrt` two minutes, MaxiMask four, and L.A.Cosmic (astroscrappy), deepCR,
Cosmic-CoNN and weightmask 15 to 25 seconds.

## Pitfalls

- **Do not subtract the sky first.** Its level is measured here, and the noise law needs
  it. `found.background` is there to find defects, not to subtract a sky: light that is as
  smooth as its cells is in it.
- **Mask what is known to be bad.** Give `mask` for the pixels that calibration has
  condemned, or [the master flat](#give-the-master-flat), which shows most of them. Blocks
  of zeros are found without it, but many single columns of zeros spoil the noise of their
  cell, and a dead amplifier that still has read noise passes for a dark sky.
- **Flat-field the image first**, above all in the blue and in the infrared. In the blue a
  thinned detector has a pattern like bricks, whose joints cross it in straight lines, and
  infrared detectors may have fine parallel grooves. On a raw frame some of these lines pass
  for trails. Take strong fringes out as well: a line through them passed for a trail on an
  image of OmegaCAM.
- **`ivar(image)` takes the photon noise from noisy values**, which draws a fit to low
  fluxes. Fits that add the photon noise of their own model want `ivar()`.
- **A trail along a column** is found if it is at least half as bright as the noise, at most
  15 pixels wide and not much narrower than the stars, whose width must be known. Any other
  one that drifts by less than its width is taken for bad columns, so its pixels are left out
  and its light is not measured. None is found through a saturated star. One along a row is
  found if it is at most 12 pixels wide and brighter than half of the noise. A wide one that
  is fainter than the noise has to climb by twice its width, because some detectors glow
  along their borders.
- **Trails in a dense train** are all found, but where more than two of them lie within 50
  pixels of each other, `mean()` leaves up to a sixth of their light. Two that cross at less
  than two degrees are found as one, and a part of the fainter one stays without a flag.
- **A flare that fills the wells** for a part of its way is masked as a whole, but `mean()`
  is off by up to a third in its wings. Under a trail that fills them all along, it is good
  to 3% outside the full wells.
- **A trail far above full well** that runs within half a degree of the columns looks like
  the bleed of a star. At five times full well or more, its full wells are flagged and its
  wings are not.
- **Short pieces need more light.** A trail that cuts off a corner of the detector is masked
  if it crosses at least 128 rows or columns and has the same light from border to border.
  A streak that begins or ends on the detector is masked if it is longer than 300 pixels,
  narrower than 12, bright and even. If its light changes along the way, it must stop at
  full brightness, as the trail of a high satellite does when the shutter closes, or be
  longer than any galaxy is for its width, as the flash of a satellite that tumbles, or the
  trail of one that gets into the shadow of the Earth. The second does not count within five
  degrees of the rows and columns, because the spikes of stars lie there. Three flashes or
  more count anywhere, if the light between them never goes out. Any other line that is lit
  over less than half of its chord is kept in `found.lines` as `"partial"`, `"peaked"` or
  `"fading"`, without a flag, because a galaxy or an asteroid may look like it. It becomes a
  trail if `link_trails` finds that it belongs to one on another detector.
- **Stray light of a very bright star** near the border of the field can cross the whole
  camera in lines along the rows, or in long arcs. A narrow and even line is masked like a
  trail. What is wide, uneven or bent is not flagged.
- **What is far out of focus is listed only.** An aircraft or a meteor close to the
  telescope makes a band. One wider than 66 pixels is kept as a `"band"`, because the sky
  itself has such ridges.
- **Crowded fields hide faint trails.** 150 trails of 0.3 to 1.5 times the noise, 5 to 30
  pixels wide, were added to the five most crowded of 20 detectors, and 133 were found. Of
  those that were missed, all eleven above 0.4 of the noise lie on one detector, where
  sources cover 54% of the pixels. They cover 8% of an ordinary one.
- **If the telescope moved** while the shutter was open, every star leaves a trail, and each
  of them is masked.
- **The light of a faint trail** is uncertain by more than `variance()` says, two to three
  times for its sum, because the level of the sky under it is not in there.
- **Crosstalk is found only where there is light for it.** `find_defects` flags what
  `crosstalk_light` tells it, and looks for no copies of its own. To find a pair, some thirty
  places of an amplifier must be bright, so one bleeding star is not enough. Leave full wells
  in `masks`, because they show the most. If a detector is read towards its top and its
  bottom, give each half as a detector: all amplifiers must have the same rows and columns. A
  copy that comes late by a part of a pixel is modelled as if it came in time.
- **Ghosts are found only around stars with full wells**, on the detectors that are given. A star
  outside of the field may throw one as well, and one that lands on the other side of the camera
  is not looked for. The map of the mirror has points of a sixtieth of a radius, and is measured on
  cells of 16 pixels. The arms are two or three of these wide, so their edges are not perfect. Nor
  are the fine rings that polishing and diffraction leave in the ghosts of the very brightest
  stars. `found.variance()` counts 8% of the light for that.
- **Offsets of rows are measured, not flagged.** Where an amplifier hums, `found.rows` has
  them and `found.mean(rows=True)` adds them. A row that stands off alone is flagged.
- **Few stars.** Where there are too few to tell their width, `found.fwhm` is `None`.
  Sources are then protected as if the stars were two pixels wide, and `restored` refuses.
  Give `fwhm` if you know it, for example from the other detectors of the exposure.
- **Hits on bright light are found less often.** The network sees little of a hit that adds a
  small part to the light of a galaxy or of the halo of a star, even where it stands out above
  the noise there. Hits were laid on 12 detectors of MegaCam with large galaxies and bright
  stars. Of those above five times the noise at their place, 98% were found on light of 3 to
  10 times the noise of the sky, 87% on 10 to 30 times, and 76% on 30 to 100 times.
- **The network knows some cameras better than others.** It learned from hits on thin
  detectors, on thick ones and on some that are lit from the front. A camera that differs from
  all of them, or whose pixels see the hits as wide as the stars, needs hits of its own. Those
  of its dark frames will do.

## What the Network Learned From

Its weights are the mean of two networks, which keeps what the first one knew of other cameras
while the second one learned
([Wortsman and others](https://arxiv.org/abs/2109.01903) describe why).

The hits of the first one come from 115 dark frames of MegaCam and 15 of GMOS, both from the
archive of the Canadian Astronomy Data Centre, and from 210 images of Las Cumbres Observatory
out of the [labelled set](https://zenodo.org/records/5034763) that Xu and others published with
their network Cosmic-CoNN (CC BY 2.0). They were laid on 232 real skies of MegaCam and on
simulated ones.

The second one went on from there with 1 139 windows of 512 × 512 pixels from real exposures:
257 detectors of MegaCam, 107 of OmegaCAM, 105 images out of the 210 of Las Cumbres, 16 of
ZTF, and 12 of FORS2 and VIMOS. The first network said what is a hit beyond doubt, and what is
in doubt did not count. Then these hits were dimmed, or got up to four times the noise, and
hits of the first one's dark frames were laid on as well. So it learned from hits that are hard
to see, but whose truth is known. The dark frames of FORS2 and VIMOS were used for tests alone.

No exposure that is used under [Accuracy](#accuracy) for cosmic rays is among all these.

## See Also

- [Records](records.md): what the masks and variances are for.
- [Measure a PSF](measure-psf.md): the stars, once the hits are out of the way.
- Reference: [`torchsky.experimental.defects`](../reference/experimental-defects.md) and
  [`torchsky.quality`](../reference/quality.md).
