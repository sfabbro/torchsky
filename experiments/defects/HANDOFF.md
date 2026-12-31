# Defects: Handoff, 31 December 2026

State of [`torchsky.experimental.defects`](../../docs/models/find-defects.md) and
[`torchsky.experimental.ramps`](../../docs/models/find-jumps.md), and the work that is half done.

## Merged

Pull requests 35, 39 (crosstalk), 41 (GPU), 43 (better finder), 49 (master flat), 51 (ramps) and 55 (ghosts with the
shadows of the telescope) of this repository. The comparison with public tools is in `torchsky-harness`,
`campaigns/defects/` and `docs/defect-benchmarks.md` (pull requests 11, 12 and 13).

This branch adds one correction to the guide: the dark frames of FORS2 and VIMOS were never used to train the network.

## In Work: Better Labels for Cosmic Rays

The network learned from hits cut out of dark frames of MegaCam (115 CCDs, `megacam_darks/crlib.py`) and Gemini GMOS
(15 exposures), from the training part of the
[Las Cumbres set](https://zenodo.org/records/5034763), and from real exposures with hits that are beyond doubt. The
hits of the MegaCam and GMOS darks were cut without a master dark: columns and rows are taken off with medians of the
same frame, and columns with many hits are left out. An isolated hot pixel can pass. The question is how many did.

- The table of the Canadian Astronomy Data Centre lists 68 master darks of MegaCam, all of 2003 and 2004. The 115 CCDs
  are of 2015 to 2026, so none matches.
- Instead, the master of each CCD is the median of the eight nearest raw darks of the same exposure time (median
  distance 5 days, `megacam_darks/plan.json`).
- Counted on all 144 435 hits of the 115 CCDs: 0.5% have their brightest pixel on one that holds more than half of that
  charge in the master as well (at most 4% on any CCD). The master holds 0.9% of the charge of all hits.
- Another 18% are single or double pixels with a peak below 10 times the noise, about 35 electrons, that do not come
  back. The noisier amplifiers have more of them: at least 8% of all hits are more than the other half of the same CCD
  has. So these are partly noise or pixels that flicker, not cosmic rays. They hold 0.3% of the charge.
- Neither makes a wrong label: in the training this charge is added to an image, so the pixel is contaminated by what
  the label says. Single bright pixels are added on purpose as well. **No new training for this reason.** At the next
  training, leave out both groups.

The scripts: `get.sh ID CCD` fetches a raw dark (1 003 files of 5 MB, public), `python hot.py k/115` compares the hits
of one CCD with its master (one CCD per process, or the memory fills up), `plan.py` chooses the darks out of tables that
`tap.sh` asks for, and needs `crlib.npz`, which `crlib.py` makes.

## In Work: Training on Hubble

Decided on 31 December 2026: the network learns from deepCR's Hubble ACS images too, on a CANFAR GPU, and is compared
with the present one on all frames of `torchsky-harness` before a pull request.

- The training archive holds 120 exposures of 38 visits (F435W, F606W, F814W), each cut into 15 by 14 stamps, seven
  rows of stamps to a chip. The exposures of a visit are shifted against each other, so the charge of a hit is the image
  minus the level next to the hit, not minus another exposure.
- Left out: visit 1 of programme 14164, because one `acs` frame of `torchsky-harness` is of that programme; three visits
  whose hits are nearly all among the pixels to ignore (9490 a2 and a3, 10190 13); two visits where light of the sky is
  labelled as a hit (9583 99, a satellite trail; 9450 14, a bright star).
- 440 windows of 512 pixels, spread evenly over the other 32 visits, and 112 921 hits that stand alone in dark places.
  Not judged: deepCR's pixels to ignore, the rim of a hit, light along a column from a full well, and sharp peaks above
  4 times the noise without a label. Of these there are up to 13 000 on a chip, warm pixels or hits that deepCR missed.
- The library of hits from the darks of MegaCam is now without the hot pixels and the faint noise peaks above (18%).
- The version is chosen on 81 frames of ground cameras and on 24 chips of deepCR's test archive (12 visits), none of
  them in `torchsky-harness`. There, the present network finds 76%, 50% and 72% of the pixels that deepCR marks in
  F435W, F606W and F814W, and 99.4%, 99.7% and 98.7% of what it marks is right. Many of deepCR's pixels are faint edges.
- After this training, the Hubble frames of `torchsky-harness` count as "asked again after training".

## Labelled Cosmic Rays of Others

| Set | Labels | Licence | Use |
| --- | --- | --- | --- |
| [deepCR, Hubble ACS](https://zenodo.org/records/4295902), 51 sets of 2 to 8 exposures in F435W, F606W and F814W; stamps of 256 pixels with image, mask and pixels to ignore, in folders by programme and visit | astrodrizzle against the median of the exposures, 5 and 1.5 times the noise | CC BY 4.0 | In the training that runs now, see above |
| [Las Cumbres](https://zenodo.org/records/5034763), over 4 500 images | repeated exposures, looked through by the authors | CC BY 2.0 | In use: 70 of its training files. The rest of its training part is free, its test part is in `torchsky-harness` |
| [deepCR, Hubble WFC3](https://doi.org/10.17909/xpmc-7m26), 15 darks of 900 s and 140 exposures | darks above 3 times the noise | public at MAST | Darks of a space telescope: tracks are longer and more frequent |
| [Gaia](https://www.cosmos.esa.int/web/gaia/cosmic-ray-detections-on-gaia-ccds), 152 frames without sky | none, only tracks | asks for an acknowledgement | Tracks to lay on images |

Not published, as far as their papers say: the Gemini and spectrograph images of Cosmic-CoNN, the dark frames of
MaxiMask, the tracks of [Rubin and PFS](https://arxiv.org/abs/2306.11235). The raw darks of most cameras are public.

## Open Decisions

- Whether to train on JWST images too.

## Good to Know

- On Hubble, deepCR's own networks are better than ours: 99.2% against 95.2% of the marked pixels are right on ACS
  where 95% of the hits are found.
- The repaired test `test_cuda_reads_the_same_from_a_flat` has not run on a GPU yet.
- Frames that guided the work are not blind any more. The guides and the harness name them.
