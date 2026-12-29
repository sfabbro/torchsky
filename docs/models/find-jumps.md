# Find Jumps in Ramps

!!! warning "Experimental surface"
    `torchsky.experimental.ramps` is under test. Names, signatures and behaviour
    may change or disappear without a deprecation period, and no stable
    namespace re-exports it.

The detectors of JWST, Euclid and Roman are read many times while they collect light. The
charge of a pixel climbs steadily, and a cosmic ray is a sudden step in it. If you have these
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
   steps, so nothing of it goes with that.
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

On 16 public exposures of JWST with three to five integrations of the same sky, the rate that each
integration gives a pixel is judged by the others. These exposures also guided how the module works, so this
is no blind test. The two methods of the pipeline of JWST
([stcal](https://github.com/spacetelescope/stcal)) got the same groups. This is the mean of the eleven
exposures of NIRCam and NIRISS on which the telescope stood still:

| Of a million pixels of the sky | `find_jumps` | Pipeline, two-point | Pipeline, likelihood | No search |
|---|---|---|---|---|
| Rates more than 5σ too high | 22 | 44 | 328 | 14 294 |
| Rates more than 5σ too low | 24 | 17 | 21 | 27 |
| Pixels without a rate | 1 | 700 | 582 | 0 |
| Variance that the search costs | 2.3% | 8.3% | 9.4% | |
| Seconds for an integration of 512 × 2048 pixels, one core | 4.4 | 8.3 | 9.0 | |

On seven of the eleven the two-point method leaves fewer high rates, by up to 21 of a million, and has a
larger variance on all of them. On four exposures of MIRI the integrations differ by more than their noise
whatever is done, and no method is better than the others on all of them. `find_jumps` takes three to nine
times as long there. All numbers are in
[torchsky-harness](https://github.com/astroai/torchsky-harness) (`docs/ramp-benchmarks.md` there).

## Limits

- **JWST only.** The method uses nothing that belongs to one detector, but it has not been tried on ramps
  of Euclid, of Roman or of cameras on the ground.
- **Detectors that drift.** A rate that changes slowly over a ramp is taken off if it is the same share of the
  light in all pixels. On MIRI some of it is left, above all after a reset.
- **What was there before the exposure.** The glow that a bright source leaves for the next exposures is no
  jump. It is not looked for.
- **Three groups or fewer.** With two steps, one of them off, the lower one is taken for the right one. With
  one step nothing can be told, and nothing is flagged: look for hits
  [on the image](find-defects.md) instead.
- **Stars beside full wells** keep some light that spreads from them, step by step.
