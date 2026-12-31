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
- On the first four CCDs, 0.2 to 2.6% of the hits have their brightest pixel on one that is bright in the master as
  well. So hot pixels look rare. The count on all 115 CCDs is not done yet.

### Next Steps

1. Fetch the raw darks (1 019 files of 5 MB, public): lines `ID CCD` out of `plan.json` to `get.sh`, which puts them in
   `/dev/shm/md`.
2. `python hot.py k/n` in the folder of `plan.json` compares each hit with the master at the same pixels. It needs the
   library `crlib.npz`, which `crlib.py` makes, only for `plan.py`. Tables of raw darks for `plan.py` come from
   `tap.sh`.
3. If one to three in a hundred hits are hot pixels, a new training for this reason alone is not worth it. If it is
   far more, clean the library, train again, and test on the frames of `torchsky-harness` before a pull request.

## Labelled Cosmic Rays of Others

| Set | Labels | Licence | Use |
| --- | --- | --- | --- |
| [deepCR, Hubble ACS](https://zenodo.org/records/4295902), 51 sets of 2 to 8 exposures in F435W, F606W and F814W; stamps of 256 pixels with image, mask and pixels to ignore, in folders by programme and visit | astrodrizzle against the median of the exposures, 5 and 1.5 times the noise | CC BY 4.0 | The best one that is not used yet. First check that none of the ACS frames of `torchsky-harness` is in it |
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
