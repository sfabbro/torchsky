"""A supernova that fades over ten weeks, found in twelve public JWST exposures.

Science question: what is new at one place of GOODS-South, and how fast does it fade?
Three exposures through F200W show the place in October 2023. Nine more come from October,
November and December 2025. The four visits belong to three programmes. Each has another
detector, with another blur, and another roll angle, and their pointings differ by up to
40 mas.

``open_exposures`` opens them all. ``infer`` makes one sky that fits them best, and
``calibrate`` brings the exposures to one pointing with it. ``Record.change`` then tells
what each date of 2025 has beyond the common sky of that date and of 2023. No image is
subtracted from another, and no blur is matched to another.

``detect`` finds one new source above seven times the noise on each of these dates, always
within 0.01 arcsec of the same place. It stands 1.3 arcsec from the middle of a bright
galaxy. The tables of the blur are not exact, and what they get wrong of the light of this
galaxy looks like more sources around it. But each blur states its error, and ``detect``
counts it. ``measure`` tells the flux of the source on every date. Euclid saw it in January
2025, but not yet in August 2024 (``campaigns/sky_record/many_fields`` of torchsky-harness),
so a supernova is by far the likeliest explanation.

The cutouts come from MAST by HTTP range reads (``examples/_mast_cutout.py``): about 60 MB
are transferred once and 4.5 MB are cached. The blur of each detector is a public table of
STScI, 1 MB each. Runtime about 10 s on CPU once they are cached.

Data: JWST programmes 1180, 7336 and 8060, NIRCam products from MAST (STScI), public;
acknowledge MAST and STScI. Blur tables: public STDPSF library of STScI (J. Anderson).

    pixi run -e test -- python examples/jwst_supernova.py [--device cuda] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from _mast_cutout import SUPERNOVA, SUPERNOVA_VISITS, fetch_blurs, fetch_cutout
from _sample_data import skip_if_unavailable

from torchsky.experimental.learned import Learned
from torchsky.experimental.record import calibrate, gather, infer
from torchsky.experimental.telescopes import open_exposures
from torchsky.map import Target

BAND, EACH = "F200W", 3  # exposures of a visit
CELL, SIZE = 0.02, 161  # arcsec; cells along a side
NJY = 23504.43  # of one MJy/sr over one square arcsecond


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    with skip_if_unavailable():
        files = [
            fetch_cutout(f"supernova_f200w_{month}_{n + 1}")
            for month in SUPERNOVA_VISITS
            for n in range(EACH)
        ]
        blurs = fetch_blurs(files)

    target = Target(
        {
            "NAXIS": 2, "NAXIS1": SIZE, "NAXIS2": SIZE,
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRPIX1": (SIZE + 1) / 2, "CRPIX2": (SIZE + 1) / 2,
            "CRVAL1": SUPERNOVA[0], "CRVAL2": SUPERNOVA[1],
            "CDELT1": -CELL / 3600, "CDELT2": CELL / 3600,
        }
    )  # fmt: skip

    # One sky of all dates, the exposures brought to one pointing, and that sky once more.
    exposures = open_exposures(files, blurs, target=target, device=args.device)
    sky = infer(gather(exposures, target), Learned())
    exposures, moved = calibrate(
        exposures, sky, reach_arcsec=0.15, pointing_error=0.1, gain_error=0.03, reject=8
    )
    sky = infer(gather(exposures, target, sky=sky), Learned())
    shift = 1e3 * torch.hypot(moved["dx_arcsec"], moved["dy_arcsec"])
    print(
        f"{len(exposures)} exposures on {SIZE} x {SIZE} cells of {CELL} arcsec: moved by "
        f"{float(shift.min()):.0f} to {float(shift.max()):.0f} mas"
    )

    # What each later date has beyond the sky that it shares with the first one.
    before, *later = (
        gather(exposures[k : k + EACH], target, sky=sky)
        for k in range(0, len(exposures), EACH)
    )
    changes = [after.change(before, sky) for after in later]
    found = [c.detect(BAND, 7) for c in changes]
    assert all(len(f["snr"]) == 1 for f in found), "one source is new on every date"
    ra, dec = found[0]["ra_deg"], found[0]["dec_deg"]
    ratios = ", ".join(f"{float(f['snr']):.0f}" for f in found)
    print(f"one change on every date, at {ratios} times the noise,")
    print(f"at RA {float(ra):.6f}, Dec {float(dec):.6f}:")

    days, fluxes, errors = [], [], []
    records = zip(SUPERNOVA_VISITS, [before, *changes], strict=True)
    for k, (month, record) in enumerate(records):
        got = record.measure(BAND, ra, dec)
        fluxes.append(float(got.flux) * NJY)
        errors.append(float(got.error) * NJY)
        times = [e.time_mjd for e in exposures[k * EACH : (k + 1) * EACH]]
        days.append(sum(times) / EACH)
        more = "" if k else " (all that was there before)"
        print(
            f"  {month} (MJD {days[-1]:.1f}): {fluxes[-1]:5.1f} +- {errors[-1]:.1f} nJy{more}"
        )
    assert all(f > 10 * e for f, e in zip(fluxes[1:], errors[1:], strict=True))
    assert fluxes[1] > fluxes[2] > fluxes[3]

    out = args.out or Path(tempfile.mkdtemp(prefix="torchsky-jwst-supernova-"))
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), constrained_layout=True)
    shown = (before, later[0], changes[0])
    titles = "October 2023", "October 2025", "What is new in October 2025"
    for ax, record, title in zip(axes, shown, titles, strict=False):
        image = record.coadd(BAND, 0.08)[0].cpu() * NJY / 1e3
        image = image - image.nanmedian()
        ax.imshow(image, origin="lower", cmap="gray", vmin=-0.4, vmax=2.5)
        x, y = (float(p) for p in target.wcs.world_to_pixel(ra.cpu(), dec.cpu()))
        ax.plot(x, y, "o", ms=16, mfc="none", mec="tab:orange", mew=1.5)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_axis_off()
    since = [d - days[1] for d in days[1:]]
    axes[3].errorbar(since, fluxes[1:], errors[1:], fmt="o", color="tab:orange")
    axes[3].set(
        xlabel="Days since 17 October 2025",
        ylabel="Flux in F200W (nJy)",
        ylim=(0, 1.2 * max(fluxes)),
    )
    axes[3].spines[["top", "right"]].set_visible(False)
    axes[3].set_title("The new source fades", fontsize=10, loc="left")
    fig.savefig(out / "jwst_supernova.png", dpi=100)
    print(f"figure: {out / 'jwst_supernova.png'}; device={args.device}")


if __name__ == "__main__":
    main()
