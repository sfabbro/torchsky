# Find Jumps in Ramps

!!! warning "Experimental surface"
    `torchsky.experimental.ramps` is under test. Names, signatures and behaviour
    may change or disappear without a deprecation period, and no stable
    namespace re-exports it.

The infrared detectors of JWST, Roman and Hubble's WFC3 are read many times while they collect
light. The charge of a pixel climbs steadily, and a cosmic ray is a sudden step in it. If you have these
reads, look for hits there and not on the finished image: a pixel that was hit keeps its rate
from the time before and after the hit, and only its error grows.

`find_jumps` takes the groups of one or more integrations and gives, for each pixel, the steps
between groups that are clean, how likely each step is to hold a hit, and the rate from the
clean steps with its variance. For a single image, or for one whose ramps are gone, see
[Find Defects and Trails](find-defects.md).

## A First Ramp

Two simulated integrations of ten groups, with one hit that spreads over three pixels.

<!-- docs: run -->
```python
import torch

from torchsky.experimental.ramps import Readout, find_jumps

SIDE, RATE, NOISE = 256, 0.8, 9.0  # electrons per second, and per read
r = torch.Generator().manual_seed(1)
readout = Readout.regular(groups=10, read_time=21.5, reads=4, skipped=1)

groups = []
for _ in range(2):
    total, integration = torch.zeros(SIDE, SIDE), []
    for reads in range(10):
        average = torch.zeros(SIDE, SIDE)
        for _ in range(4):
            total = total + torch.poisson(torch.full((SIDE, SIDE), RATE * 21.5), generator=r)
            average += (total + NOISE * torch.randn(SIDE, SIDE, generator=r)) / 4
        total = total + torch.poisson(torch.full((SIDE, SIDE), RATE * 21.5), generator=r)
        integration.append(average)
    groups.append(torch.stack(integration))
groups = torch.stack(groups)
groups[1, 6:, 100, 80:83] += torch.tensor([90.0, 2500.0, 60.0])  # the hit

found = find_jumps(groups, readout, NOISE)

assert found.hit[1, 100, 80:83].all()
assert not found.good[1, 5, 100, 80:83].any()  # the step from group 5 to group 6
assert found.good[1, :, 100, 80:83].sum() == 24  # the other eight steps are used
assert (found.rate[1, 100, 80:83] / RATE - 1).abs().max() < 0.2  # a hit of 29 times its light
assert found.hit.float().mean() < 1e-3
```

## How It Works

1. **The best fit.** The steps between groups are fitted with a steady rate and all of their
   noise: that of the light, which adds up, and that of the reads, which two neighbouring steps
   share. This has an exact solution in linear time
   ([Brandt 2024](https://arxiv.org/abs/2404.01326)), which also says what each step would be if
   it alone held a jump.
2. **Which steps agree.** The step that is furthest off is left out, or two neighbours if a hit
   came while the reads of a group were averaged, until all others agree to five standard
   deviations. In a short ramp most steps may be hit. So where a step is far below the others, a
   second solution starts from the lowest step, and the one that explains all steps with the
   fewest hits is kept.
3. **What is chance.** Noise falls as often as it rises, and a hit only rises. So the falls of the
   same exposure say how many of its rises are chance, for each strength, for each strength of
   the pixels around, and for each strength of the hits that the pixel had before. The table that
   comes out is different for each detector, and nobody has to set it. Beside a strong hit, a rise
   of two standard deviations is nearly always charge that spread from it, and after one it is
   its afterglow, as on MIRI. Both are left out. Alone on the sky, a rise of four is nearly always
   noise, and is kept. A step that is off by more than five is of no use either way.
4. **What the readout adds.** All pixels of a row that one amplifier reads are off together, by a
   different amount in each group. That is taken off step by step. The sky is the same in all
   steps, so nothing of it goes with that. Steps may be short or long, as on Hubble and Roman, and
   each counts by what it tells about the rate.
5. **Bright stars.** A telescope is never quite still, so the sides of a star get brighter and
   fainter from step to step by much more than their noise. By how much is measured on the steep
   places of the exposure: a hundredth to a fortieth of the contrast between neighbours in our
   trials, and much more in an integration that began while JWST still moved. A slow drift of that
   size is no hit. Without this, up to 40% of the pixels in bright stars lose good steps.
6. **Wide light.** The halo of a snowball, and the showers on MIRI, are too faint to see in one
   pixel. Boxes of 6 to 30 pixels show them: light that is there in one step, and not in those
   before and after it.

The fit has no other settings. `log_odds()` says how sure each step is, if you want to be
stricter than even odds.

## Recipes

`Readout` holds the times of all reads, group by group. The rest is the same for any telescope: groups
in electrons that grow in a straight line, the noise of one read, and a mask of the groups to use.

### From the Files of JWST

The groups must be corrected for the bias, the reference pixels, the saturation and the
linearity. The pipeline of JWST does all that, and writes them to a `_ramp.fits` if you run
its first stage with `save_calibrated_ramp=True`. The gain and the read noise are the reference
files that the header names.

```python
# fragment: `gain` and `noise` hold the reference files for the same pixels
import torchfits

from torchsky.experimental.ramps import Readout, find_jumps

name = "jw01464003001_02101_00006_nrca1_ramp.fits"
header = torchfits.read_header(name)
groups = torchfits.read(name, hdu="SCI").float() * gain
flags = torchfits.read(name, hdu="GROUPDQ")
bad = torchfits.read(name, hdu="PIXELDQ").long() & 1 > 0

found = find_jumps(
    groups,
    Readout.from_header(header),
    noise * gain / 2**0.5,  # the file has the noise of the difference of two reads
    mask=(flags & 3 == 0) & ~bad,  # neither saturated nor marked as not to be used
    amplifiers=[(a, a + 512) for a in range(0, 2048, 512)],
)
rate = found.rate / gain  # as in the pipeline's `_rateints.fits`
```

NIRISS, NIRSpec and the guiders are read along the columns: give `rows="y"`. On MIRI the first
and the last group, and the first four after a reset, do not follow a steady rate. The pipeline
marks them as not to be used, and so the mask above leaves them out.

### From the Files of Hubble

The `_ima.fits` files of WFC3's infrared detector hold all reads, already linear. They have the light since
the first read, per second and divided by the flat field, and the last read comes first.

```python
# fragment: `flat` holds the flat field that the header names (PFLTFILE)
import torch
import torchfits

from torchsky.experimental.ramps import Readout, find_jumps

name = "ibaq03juq_ima.fits"
times, groups, flags = [], [], []
for hdu in range(5 * torchfits.read_header(name)["NSAMP"] - 4, 0, -5):
    seconds = torchfits.read_header(name, hdu=hdu)["SAMPTIME"]
    times.append((seconds,))
    groups.append(torchfits.read(name, hdu=hdu)[5:-5, 5:-5] * seconds * flat)
    flags.append(torchfits.read(name, hdu=hdu + 2)[5:-5, 5:-5].int())

found = find_jumps(
    torch.stack(groups),
    Readout(tuple(times)),
    20.0 / 2**0.5,  # the pipeline has the noise of the difference of two reads
    mask=torch.stack(flags) & (4 | 32 | 256) == 0,  # bad, unstable, full
    amplifiers=[(0, 507), (507, 1014)],
)
rate = found.rate / flat  # electrons per second, as in the `_flt.fits`
```

If the header says `BUNIT = 'COUNTS/S'`, no flat field was taken off, and the gain takes its place.

### From the Files of Roman

Each group is the average of the reads that `read_pattern` lists, one read every `frame_time` seconds.

```python
# fragment: `groups`, `noise` and `full` follow from the raw file and its reference files
readout = Readout(tuple(tuple(n * frame_time for n in reads) for reads in read_pattern))
usable = ~full
usable[:-1] &= ~full[1:]  # it may have filled up half way through this average

found = find_jumps(
    groups,
    readout,
    noise,
    mask=usable,
    amplifiers=[(a, a + 128) for a in range(0, 4096, 128)],
)
```

An average in which a pixel fills up half way is too low and still below the limit of the reference file. So
the group before a full one is left out as well.

### Many Integrations

Give all integrations of an exposure at once. Each is judged on its own, but they are counted
together, so that rare chances are better known. The inputs, the steps and the results of all of
them are in memory at the same time, so split a time series of hundreds of integrations.

### Fit the Rate Yourself

`fit_ramps` does the fit alone and keeps gradients, for a model of the sky or of the detector that
is fitted to the ramps.

```python
# fragment: continues the one above
from torchsky.experimental.ramps import fit_ramps

fit = fit_ramps(groups, readout, noise, good=found.good, level=model_rate)
misfit = ((fit.rate - model_rate) ** 2 / fit.variance)[fit.count > 0].sum()
```

Set `level` to the rate that your model expects. The noise of the light then follows from the
model and not from the data, and faint pixels are not biased low.

## Accuracy

In each comparison all methods got the same groups, and the steps that they keep were fitted in the same
way. All numbers are in [torchsky-harness](https://github.com/astroai/torchsky-harness)
(`docs/ramp-benchmarks.md` there).

### Hubble and Roman, Blind

The module was asked once about exposures that it had never seen, after which it was not changed.

**Hubble.** Seven fields of WFC3's infrared detector, three equal exposures of each. The rate that one
exposure gives a pixel is judged by the two others. The pipelines are Hubble's own (`calwf3`) and the
likelihood fit of [stcal](https://github.com/spacetelescope/stcal).

| Of a million pixels of the sky | `find_jumps` | Hubble's pipeline | Likelihood | No search |
|---|---|---|---|---|
| Rates more than 5σ too high | 97 | 393 | 225 | 3 282 |
| Rates more than 5σ too low | 113 | 114 | 115 | 119 |
| Variance that the search costs | 0.9% | 2.2% | 0.4% | |

`find_jumps` leaves the fewest high rates on all seven. On two more fields the telescope moved between the
exposures, and nothing can be said about any method.

**Roman.** Ten exposures that the
[Roman team simulated](https://spacetelescope.github.io/roman_notebooks/notebooks/ccs_simulations/ccs_simulations.html),
with 5 to 15 averages of 1 to 16 reads. Their files say where the hits are. So the rate from the steps that a
method keeps is compared with the one from all steps without a hit. The likelihood fit is the method of Roman's
pipeline, and `cas22` the one that it had before.

| Of a million pixels, rates that are too high / too low by more than | `find_jumps` | Likelihood | `cas22` | No search |
|---|---|---|---|---|
| 1σ | 46 / 23 | 59 / 122 | 168 / 170 | 4 047 / 0 |
| 3σ | 15 / 10 | 19 / 34 | 41 / 39 | 4 043 / 0 |
| 5σ | 4 / 8 | 11 / 10 | 22 / 23 | 4 032 / 0 |

`find_jumps` has the fewest rates off by 1σ on all ten. On the five with 15 averages `cas22` has fewer that are
off by 3σ and more, by 1 to 11 of a million.

An earlier test, on 16 other fields of Hubble and six other exposures of Roman, showed that the module took all
steps for equally long. That is repaired, and those exposures now give the same picture.

### JWST

On 16 public exposures with three to five integrations of the same sky, the rate that each integration gives a
pixel is judged by the others. These exposures guided how the module works, so this is no blind test. This is
the mean of the eleven exposures of NIRCam and NIRISS on which the telescope stood still, with the two methods
of the pipeline of JWST (stcal):

| Of a million pixels of the sky | `find_jumps` | Pipeline, two-point | Pipeline, likelihood | No search |
|---|---|---|---|---|
| Rates more than 5σ too high | 22 | 44 | 328 | 14 293 |
| Rates more than 5σ too low | 24 | 17 | 21 | 27 |
| Pixels without a rate | 2 | 700 | 582 | 0 |
| Variance that the search costs | 2.3% | 8.3% | 9.4% | |

On seven of the eleven the two-point method leaves fewer high rates, by up to 21 of a million, and has a
larger variance on all of them. On four exposures of MIRI the integrations differ by more than their noise
whatever is done, and no method is better than the others on all of them.

### Time

Seconds for one integration, on one core:

| | `find_jumps` | Likelihood | The other one of the pipeline |
|---|---|---|---|
| JWST, 512 × 2048 pixels, mean of eleven exposures | 4.4 | 9.0 | 8.3 (two-point) |
| Hubble, 1014 × 1014 pixels, 16 reads | 12.3 | 4.0 | 4.2 (`calwf3`) |
| Roman, 1024 × 4096 pixels, 15 averages | 55.7 | 12.5 | 3.0 (`cas22`) |

So a whole detector of Roman takes four minutes on one core. On MIRI's long ramps `find_jumps` takes three to
nine times as long as the pipeline.

A GPU is 30 to 50 times as fast as four cores, with the same answer: of made-up ramps like these no pixel had
another quality bit, and no rate or variance differed by a thousandth.

| | An H100 at CANFAR | Four CPU cores | Memory of the GPU |
|---|---|---|---|
| 2048 × 2048 pixels, 5 groups, as JWST | 0.16 s | 7.5 s | 2.6 GB |
| 2048 × 2048 pixels, 8 groups, as JWST | 0.30 s | 10.5 s | 4.5 GB |
| 1024 × 2048 pixels, 15 groups, as Roman | 0.42 s | 12.2 s | 4.5 GB |

## Limits

- **Where it was tried.** NIRCam, NIRISS and MIRI's imager on JWST, WFC3 on Hubble, and simulated ramps of
  Roman. NIRSpec, the real Roman and cameras on the ground are still to come. Euclid
  [fits its ramps on board](https://euclid.esac.esa.int/dr/q1/dpdd/le1dpd/dpcards/le1_nisprawframe.html), so
  nobody on the ground has them.
- **Pixels with much more noise than `read_noise` says.** Most of their steps look like hits, and the few that are
  left can give any rate. No method treats them well. Mask them.
- **Detectors that drift.** A rate that changes slowly over a ramp is taken off if it is the same share of the
  light in all pixels. On MIRI some of it is left, above all after a reset.
- **What was there before the exposure.** The glow that a bright source leaves for the next exposures is no
  jump. It is not looked for.
- **Three groups or fewer.** With two steps, one of them off, the lower one is taken for the right one. With
  one step nothing can be told, and nothing is flagged: look for hits
  [on the image](find-defects.md) instead.
- **Stars beside full wells** keep some light that spreads from them, step by step.
