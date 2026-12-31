"""Real cosmic rays cut from public MegaCam dark frames: exact charge, no sky. Saved as flat arrays (offsets, electrons)."""

import glob
import time
import torch
import torchfits
import numpy as np
from scipy import ndimage as ndi

torch.set_num_threads(1)


def med(x, dim):
    return x.median(dim=dim, keepdim=True).values


def hits(path):
    h = torchfits.read_header(path, hdu=1)
    d = torchfits.read(path, hdu=1).float()
    g = [float(h.get("GAINA", 1.6)), float(h.get("GAINB", 1.6))]
    out = []
    exp = float(h.get("EXPTIME", 0))
    for a, (x0, x1) in enumerate(((32, 1056), (1056, 2080))):
        x = d[0:4612, x0:x1].clone()
        x = x - med(x, 0)  # fixed column pattern and bias level
        x = x - med(x, 1)  # row drift
        x = x * g[a]
        s = 1.4826 * x.abs().median().item()
        core = (x > 6 * s).numpy()
        grow = (x > 2.5 * s).numpy()
        # hot columns: many hits in one column are not cosmic rays
        colbad = core.sum(0) > 12
        colbad = ndi.binary_dilation(colbad, iterations=1)
        lab, n = ndi.label(grow, structure=np.ones((3, 3)))
        keep = np.unique(lab[core & ~colbad[None, :]])
        keep = keep[keep > 0]
        sl = ndi.find_objects(lab)
        X = x.numpy()
        for k in keep:
            r, c = sl[k - 1]
            if colbad[c].any():
                continue
            r0, r1, c0, c1 = (
                max(r.start - 2, 0),
                min(r.stop + 2, 4612),
                max(c.start - 2, 0),
                min(c.stop + 2, x1 - x0),
            )
            if r1 - r0 > 200 or c1 - c0 > 200:
                continue
            m = ndi.binary_dilation(
                lab[r0:r1, c0:c1] == k, iterations=1, structure=np.ones((3, 3))
            )
            st = np.where(m, X[r0:r1, c0:c1], 0).astype(np.float32)
            out.append((st, s, exp))
    return out


if __name__ == "__main__":
    from multiprocessing import Pool

    fs = sorted(glob.glob("darks/*.fits.fz"))
    t = time.time()
    with Pool(2) as p:
        res = p.map(hits, fs, chunksize=4)
    allh = []
    stat = []
    for f, r in zip(fs, res):
        allh += [(q[0], f.split("/")[-1]) for q in r]
        stat.append(
            (f.split("/")[-1], len(r), r[0][2] if r else 0, r[0][1] if r else 0)
        )
    print(len(allh), "hits", time.time() - t, "s")
    for s in stat[:20]:
        print(s)
    sizes = np.array([(a[0] > 0).sum() for a in allh])
    flux = np.array([a[0].sum() for a in allh])
    print("npix pct", np.percentile(sizes, [5, 25, 50, 75, 95, 99]))
    print("e- pct", np.percentile(flux, [5, 25, 50, 75, 95, 99]))
    np.savez(
        "crlib.npz",
        flat=np.concatenate([a[0].ravel() for a in allh]),
        shape=np.array([a[0].shape for a in allh]),
        src=np.array([a[1] for a in allh]),
    )
