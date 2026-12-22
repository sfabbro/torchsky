"""Checkpoints of a running sky fit: the fit saves its state every few minutes and a new run of the same fit resumes from it.

A fit of many exposures runs for hours, and a lost node loses everything since its start. With a checkpoint file, ``fit`` writes the whole
state of the main fit (operator, per-exposure terms, every box's sky, the optimisers, the random streams, the box schedule, the bright-patch
strata, the step counter and the time spent) every ``checkpoint_every_min`` minutes and once more at its end. A run that finds the file
(and whose exposures, settings and kernel starts are the same, see ``identity``) skips the registration and continues the main fit from the saved step; if the
saved fit had ended, it goes straight to the held-out stage. On the CPU the resumed fit equals the uninterrupted one bit for bit.

The file holds tensors, strings and numbers only (the reports and random-stream states as JSON text), so ``torch.load`` reads it with
``weights_only=True``. It is replaced atomically (written beside it, then renamed): a crash while saving leaves the previous checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import torch

VERSION = 1


def _plain(x: Any) -> Any:
    """JSON-safe copy (numpy and torch scalars to Python numbers, tuples to lists, keys to strings)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if hasattr(x, "tolist"):  # numpy arrays and scalars
        return x.tolist()
    return x


# Relative tolerance of the pixel summaries and kernel starts: far above the round-off between two processors, far below a recalibration.
INPUT_RTOL = 1e-5


def _pixel_summary(e) -> list[float]:
    """What the pixels of a cut hold, in a few numbers over its valid pixels: mean and rms of the data, mean sigma, mean and rms of data /
    sigma, the mean position [arcsec], and the integral and mean wavelength of the filter curve."""
    v = e.hostv("valid").cpu()
    d, sig, x, y = (e.hostv(k).cpu()[v].double() for k in ("d", "sig", "X", "Y"))
    n = max(int(d.numel()), 1)
    s = d / sig
    out = [
        d.sum() / n,
        (d * d).sum() / n,
        sig.sum() / n,
        s.sum() / n,
        (s * s).sum() / n,
    ]
    out = [float(t) for t in out]
    out[1], out[4] = out[1] ** 0.5, out[4] ** 0.5
    out += [float(x.sum() / n), float(y.sum() / n)]
    if e.bandpass is None:
        return out + [0.0, 0.0]
    lam = torch.as_tensor(e.bandpass.lam_um, dtype=torch.float64).cpu()
    thr = torch.as_tensor(e.bandpass.T, dtype=torch.float64).cpu()
    area = float(torch.trapezoid(thr, lam))
    return out + [area, float(torch.trapezoid(thr * lam, lam)) / (area or 1.0)]


def identity(exps, cfg, kernel_start=None) -> dict:
    """What makes a run the same fit as the one that wrote a checkpoint, as the two entries of the file that :func:`load` compares.

    ``fingerprint`` is a hash of what must match exactly: the cuts (exposure id, box, split, filter, name, valid pixels), every setting
    except the checkpoint's own and the device, and which filters have a given kernel start. ``inputs`` holds numbers that must match to
    ``INPUT_RTOL``: a summary of every cut's pixels and the kernel starts themselves. They are not hashed, because another processor can
    change their last bits and a fit must resume on another node."""
    cuts = [
        [
            int(e.eid),
            int(e.tile),
            str(e.split),
            int(e.filt),
            str(getattr(e, "name", "")),
            int(e.hostv("valid").sum()),
        ]
        for e in exps
    ]
    skip = {"checkpoint_every_min", "device"}
    settings = {k: _plain(v) for k, v in sorted(vars(cfg).items()) if k not in skip}
    inputs = {
        "pixels": torch.tensor([_pixel_summary(e) for e in exps], dtype=torch.float64)
    }
    starts = []
    for key, (stamp, pitch) in sorted((kernel_start or {}).items()):
        st = torch.as_tensor(stamp).detach().cpu().double()
        starts.append([[str(k) for k in key], list(st.shape), float(pitch)])
        inputs[f"kernel_start/{'/'.join(map(str, key))}"] = st
    blob = json.dumps(
        {"cuts": cuts, "settings": settings, "kernel_start": starts},
        sort_keys=True,
        default=str,
    )
    return {"fingerprint": hashlib.sha256(blob.encode()).hexdigest(), "inputs": inputs}


def _same_inputs(a: dict, b: dict) -> bool:
    """Whether two ``inputs`` agree to INPUT_RTOL. A pixel summary is compared on the scale of its own cut: the mean of the data against
    their rms (it can be near zero), positions against 1 arcsec; a kernel start on the scale of its peak."""
    if a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        return False
    for k in a:
        x, y = a[k], b[k]
        scale = y.abs()
        if k == "pixels":
            scale = scale.clone()
            scale[:, 0], scale[:, 3] = scale[:, 1], scale[:, 4]
            scale[:, 5:7] = 1.0
        else:
            scale = scale.max()
        if not bool(((x - y).abs() <= INPUT_RTOL * scale).all()):
            return False
    return True


def save(path: str | os.PathLike, state: dict) -> None:
    """Atomic write: ``path`` is replaced only once the new file is complete."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load(path: str | os.PathLike, ident: dict) -> dict | None:
    """The checkpoint at ``path``, or None when there is none. Raises ValueError when it is of another fit (``ident``: this run's
    :func:`identity`) or another format."""
    path = os.fspath(path)
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("version") != VERSION:
        raise ValueError(
            f"checkpoint {path} has format {ck.get('version')!r}, this torchsky reads {VERSION}"
        )
    if ck.get("fingerprint") != ident["fingerprint"] or not _same_inputs(
        ck.get("inputs", {}), ident["inputs"]
    ):
        raise ValueError(
            f"checkpoint {path} belongs to another fit (different exposures, pixel values, settings or kernel starts); remove it or give "
            f"another path"
        )
    return ck


def dumps(x: Any) -> str:
    return json.dumps(_plain(x))


def loads(s: str) -> Any:
    return json.loads(s)
