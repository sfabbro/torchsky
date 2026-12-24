"""One sky of SMACS 0723 from nine JWST exposures in three filters, judged by three more.

Science question: what does the sky look like behind a few exposures, in every filter
at once, and how wrong can each cell be? Three dithered exposures in each of F277W,
F356W and F444W of the galaxy cluster SMACS J0723.3-7327 (Early Release Observations,
programme 2736, NRCBLONG detector, 837 s each) are cut down to 256 x 256 px around the
same place. ``gather`` sums them into one record, ``infer`` with the prior ``Learned``
turns the record into a sky with an error in every cell, and ``calibrate`` finds what is
left of the pointing, the background and the cosmic rays of each exposure. The second
sky is made about the first one, because the brightest galaxies here have a
signal-to-noise ratio far above fifty.

The fourth exposure of each filter tells how good the sky is, because no step has read
it. ``predict`` says what it should show. The mean square of what is left, over the
noise, would be one for a perfect sky and a perfect blur. The same is asked of three
images from the same record that know nothing of skies but that they are never negative.
The learned sky must leave less than the best of them in every filter.

The cutouts come from MAST by HTTP range reads (``examples/_mast_cutout.py``): about
90 MB are transferred once and 9.5 MB are cached. The blur of each filter is a public
table of STScI, 1 MB each. Runtime about 25 s on CPU once they are cached.

Data: JWST ERO programme 2736 (Pontoppidan et al. 2022, ApJL 936, L14), NIRCam
products from MAST (STScI), public; acknowledge MAST and STScI. Blur tables: public
STDPSF library of STScI (J. Anderson).

    pixi run -e test -- python examples/jwst_learned_sky.py [--device cuda] [--out DIR]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from _mast_cutout import SMACS_CENTRE, fetch_cutout
from _sample_data import fetch_sample, skip_if_unavailable

import torchfits
from torchsky.experimental.learned import Learned
from torchsky.experimental.record import (
    Exposure,
    Positive,
    Response,
    Sky,
    calibrate,
    gather,
    infer,
    predict,
)
from torchsky.experimental.render import PSFModes
from torchsky.map import Target

FILTERS = ("F277W", "F356W", "F444W")
GIVEN, KEPT = (1, 2, 3), 4  # exposures of each filter
CELL, SIZE = 0.03, 540  # arcsec; cells along a side
MIDDLE = 12  # of the 5 x 5 blur tables, the one for the middle of the detector
STEPS = (40, 160, 640)  # of three fits that know only that the sky is not negative
RAY = 8.0  # noises: what is further from every sky is a cosmic ray


def open_exposure(band: str, k: int, blur: Response, device: str) -> Exposure:
    """One cutout: its values without the background, and the noise of a blank pixel."""
    path = str(fetch_cutout(f"smacs0723_{band.lower()}_cal_{k}"))
    data, error, read = (
        torchfits.read(path, name).float().to(device)
        for name in ("SCI", "ERR", "VAR_RNOISE")
    )
    good = torch.isfinite(data) & torch.isfinite(error) & (read > 0)
    level = data[good].quantile(0.2)
    light = (error.square() - read)[good].median() / data[good].median()
    return Exposure(
        torch.where(good, data - level, 0.0),
        read + light * level,
        dict(torchfits.read_header(path, "SCI")),
        blur,
        band,
        good,
        photon=light,
    )


def leftover(skies: dict[str, Sky], exposure: Exposure) -> dict[str, float]:
    """Mean square of what each sky leaves in an exposure over the noise, where the learned
    sky shows five times the noise. Every sky first gets its own pointing, gain and
    background. The same values count for all: only what none explains is a cosmic ray."""
    bright = predict(skies["learned"], exposure)
    shown = bright / (exposure.variance + exposure.photon * bright.clamp(min=0)).sqrt()
    squares = []
    for sky in skies.values():
        [e], _ = calibrate([exposure], sky, gain_error=0.01)
        model = predict(sky, e)
        squares.append(
            (e.data - model).square() / (e.variance + e.photon * model.clamp(min=0))
        )
    all_ = torch.stack(squares)
    ray = (all_ > RAY**2).all(0)
    some = exposure.keep & (shown > 5) & torch.isfinite(all_).all(0) & ~ray
    return dict(zip(skies, all_[:, some].mean(1).tolist(), strict=True))


def colours(
    maps: Sequence[torch.Tensor], scale: Sequence[torch.Tensor]
) -> torch.Tensor:
    """Three filters as blue, green and red: one stretch for the total light, colours kept."""
    white = torch.stack([m.quantile(0.995) for m in scale])[:, None, None]
    x = (torch.stack(maps).nan_to_num() / white).clamp(min=0)
    total = x.mean(0).clamp(min=1e-6)
    x = x * torch.asinh(30 * total) / torch.asinh(torch.tensor(30.0)) / total
    return (x / x.amax(0).clamp(min=1)).flip(0).permute(1, 2, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    given, kept = [], []
    with skip_if_unavailable():
        for band in FILTERS:
            table = torchfits.read(str(fetch_sample(f"jwst_blur_nrcbl_{band.lower()}")))
            blur = Response(
                PSFModes(
                    table[MIDDLE : MIDDLE + 1].float(),
                    oversample=4,
                    pixel_integrated=True,
                )
            )
            given += [open_exposure(band, k, blur, args.device) for k in GIVEN]
            kept.append(open_exposure(band, KEPT, blur, args.device))

    target = Target(
        {
            "NAXIS": 2, "NAXIS1": SIZE, "NAXIS2": SIZE,
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRPIX1": (SIZE + 1) / 2, "CRPIX2": (SIZE + 1) / 2,
            "CRVAL1": SMACS_CENTRE[0], "CRVAL2": SMACS_CENTRE[1],
            "CDELT1": -CELL / 3600, "CDELT2": CELL / 3600,
        }
    )  # fmt: skip

    # The whole analysis: a first sky, the exposures corrected with it, and the final sky.
    sky = infer(gather(given, target), Learned())
    given, moved = calibrate(given, sky, gain_error=0.01, reject=RAY)
    record = gather(given, target, sky=sky)
    sky = infer(record, Learned())

    shift = 1e3 * torch.hypot(moved["dx_arcsec"], moved["dy_arcsec"])
    print(
        f"{len(given)} exposures on {SIZE} x {SIZE} cells of {CELL} arcsec: moved by "
        f"{float(shift.min()):.1f} to {float(shift.max()):.1f} mas, "
        f"{int(moved['rejected'].sum())} values left out"
    )
    skies = {"learned": sky}
    skies |= {f"never negative, {n} steps": infer(record, Positive(n)) for n in STEPS}
    print("mean square of what is left in the exposure kept aside, over the noise:")
    for e in kept:
        left = leftover(skies, e)
        ours, best = left.pop("learned"), min(left, key=left.get)
        print(f"  {e.band}: learned sky {ours:.2f}, {best} {left[best]:.2f}")
        assert ours < left[best]

    out = args.out or Path(tempfile.mkdtemp(prefix="torchsky-jwst-learned-"))
    out.mkdir(parents=True, exist_ok=True)
    one = gather([given[i * len(GIVEN)] for i in range(len(FILTERS))], target)
    first = [one.coadd(b, 0.06)[0].cpu() for b in FILTERS]
    final, error = zip(*((m.cpu() for m in sky.image(b)) for b in FILTERS), strict=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    titles = (
        "One exposure per filter",
        "The sky from three exposures per filter",
        "Its error in F277W, in % of the light",
    )
    for ax, maps, title in zip(axes, (first, final), titles, strict=False):
        ax.imshow(colours(maps, final), origin="lower")
        ax.set_title(title, fontsize=10, loc="left")
    share = 100 * error[0].sqrt() / final[0].clamp(min=0.003)
    im = axes[2].imshow(share.clamp(1, 100).log10(), origin="lower", cmap="magma")
    axes[2].set_title(titles[2], fontsize=10, loc="left")
    fig.colorbar(
        im, ax=axes[2], shrink=0.8, ticks=[0, 1, 2], format=lambda v, _: f"{10**v:g}"
    )
    for ax in axes:
        ax.set_axis_off()
    fig.savefig(out / "jwst_learned_sky.png", dpi=100)
    print(f"figure: {out / 'jwst_learned_sky.png'}; device={args.device}")


if __name__ == "__main__":
    main()
