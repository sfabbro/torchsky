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

### Next Step

Train on the Hubble set of deepCR below, if that is wanted: each folder holds the same stamps of all exposures of a
field, so an exposure minus the median of the others gives the charge of real hits on real skies. Then compare on the
frames of `torchsky-harness` before a pull request.

## Labelled Cosmic Rays of Others

| Set | Labels | Licence | Use |
| --- | --- | --- | --- |
| [deepCR, Hubble ACS](https://zenodo.org/records/4295902), 51 sets of 2 to 8 exposures in F435W, F606W and F814W; stamps of 256 pixels with image, mask and pixels to ignore, in folders by programme and visit | astrodrizzle against the median of the exposures, 5 and 1.5 times the noise | CC BY 4.0 | The best one that is not used yet. The programmes seen so far (10190, 10260, 13671, and 10420, 10584, 10775, 12213 in the paper) hold none of the 12 ACS frames of `torchsky-harness`; the list for F435W and F814W is still to be read |
| [Las Cumbres](https://zenodo.org/records/5034763), over 4 500 images | repeated exposures, looked through by the authors | CC BY 2.0 | In use: 70 of its training files. The rest of its training part is free, its test part is in `torchsky-harness` |
| [deepCR, Hubble WFC3](https://doi.org/10.17909/xpmc-7m26), 15 darks of 900 s and 140 exposures | darks above 3 times the noise | public at MAST | Darks of a space telescope: tracks are longer and more frequent |
| [Gaia](https://www.cosmos.esa.int/web/gaia/cosmic-ray-detections-on-gaia-ccds), 152 frames without sky | none, only tracks | asks for an acknowledgement | Tracks to lay on images |

Not published, as far as their papers say: the Gemini and spectrograph images of Cosmic-CoNN, the dark frames of
MaxiMask, the tracks of [Rubin and PFS](https://arxiv.org/abs/2306.11235). The raw darks of most cameras are public.

## Open Decisions

- Whether to train on Hubble and JWST images too. If so, the Hubble frames of `torchsky-harness` count as "asked again
  after training" from then on.

## Good to Know

- On Hubble, deepCR's own networks are better than ours: 99.2% against 95.2% of the marked pixels are right on ACS
  where 95% of the hits are found.
- The repaired test `test_cuda_reads_the_same_from_a_flat` has not run on a GPU yet.
- Frames that guided the work are not blind any more. The guides and the harness name them.
