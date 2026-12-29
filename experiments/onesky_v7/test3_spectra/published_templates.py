"""Rest-frame starting spectra taken from published libraries, in place of the hand-typed `smacs_templates`.

A blind fit (no spec-z) takes its redshift zero point from the templates it starts from
(`learned_rest_frame.ShiftGauge`), so their features have to sit at true rest wavelengths. The hand-typed ones do
not: their old-population bump peaks near 1.49 um instead of 1.6-1.7 um, and as a set they miss real galaxy spectra
by tens of percent. Here K non-negative shapes are learned from

  * the 129 observed galaxy spectra (UV to mid-infrared) of Brown et al. 2014, ApJS 212, 18;
  * the solar-metallicity Castelli & Kurucz 2004 stellar atmospheres from 3500 to 8000 K (dwarfs, log g = 4.5),

both as distributed by STScI (archive.stsci.edu/hlsps/reference-atlases/cdbs/grid: brown, ck04models). The shapes
are found by non-negative matrix factorisation on the learnable basis of `LearnedRestFrameSpectra` itself (smooth
continuum kernels, pinned lines and PAH features), so the result is a start for the learned arm and, held fixed, a
frozen baseline of published spectra. Two sets are shipped beside this file, loaded by `published_start()`:

  * `published_templates_k4.json`: stars and galaxies share four shapes, every source may mix all of them;
  * `published_templates_split.json`: some shapes learned from the galaxies alone, some from the stars alone
    (`shape_kinds()` says which), so that a fit can hold each source to its own kind.

To remake them:

    python published_templates.py --brown DIR --ck04 DIR --k 4 --out published_templates_k4.json
    python published_templates.py --brown DIR --ck04 DIR --k 4 --k-star 3 --out published_templates_split.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from learned_rest_frame import LearnedRestFrameSpectra

SHIPPED = Path(__file__).resolve().parent / "published_templates_k4.json"
SPLIT = SHIPPED.with_name("published_templates_split.json")
GRID_LN = 0.002  # step of the fit grid in ln(lambda)
SMOOTH_LN = (
    0.004  # the libraries are smoothed to the narrow components' width before the fit
)
FLOOR = 0.03  # of a spectrum's mean: the errors are relative down to this level
FIT_UM = (0.2, 6.0)  # full weight (SPHEREx, z < 2.5); a tenth of it outside


def fit_grid(model: LearnedRestFrameSpectra) -> np.ndarray:
    """ln(lambda [um]) from the first to the last continuum kernel."""
    c = model.comb_centers[: model.n_cont]
    return np.arange(float(c.min()), float(c.max()), GRID_LN)


def on_grid(lam_um: np.ndarray, f_lam: np.ndarray, u: np.ndarray) -> np.ndarray:
    """f_nu (up to a constant) of a spectrum F_lambda on the grid u, smoothed by SMOOTH_LN, with unit mean over
    0.4-5 um. SPHEREx images are surface brightness per frequency, so the templates are f_nu densities in u."""
    fine = np.arange(u[0] - 0.03, u[-1] + 0.03, 0.0005)
    y = np.interp(fine, np.log(lam_um), np.clip(f_lam, 0.0, None) * lam_um**2)
    k = np.arange(-40, 41) * 0.0005
    g = np.exp(-0.5 * (k / SMOOTH_LN) ** 2)
    out = np.interp(u, fine, np.convolve(y, g / g.sum(), "same"))
    return out / out[(u > math.log(0.4)) & (u < math.log(5.0))].mean()


def read_library(brown: str, ck04: str, u: np.ndarray, *, t_max: float = 8000.0) -> tuple[np.ndarray, np.ndarray, list[str]]:  # fmt: skip
    """(X (n, U), is_star (n,), names): the galaxies, then the stars up to `t_max` kelvin."""
    import torchfits

    def table(p: Path) -> dict[str, np.ndarray]:
        t = torchfits.read(str(p), hdu=1)
        t = t[0] if isinstance(t, tuple) else t
        return {k: np.asarray(v, np.float64) for k, v in t.items()}

    rows, star, names = [], [], []
    for p in sorted(Path(brown).glob("*.fits")):
        t = table(p)
        rows.append(on_grid(t["WAVELENGTH"] / 1e4, t["FLUX"], u))
        star.append(False)
        names.append(p.stem.removesuffix("_spec"))
    for p in sorted(Path(ck04).glob("ckp00_*.fits")):
        if float(p.stem.split("_")[1]) > t_max:
            continue
        t = table(p)
        if not t["g45"].max() > 0:  # the grid holds zeros where no model exists
            continue
        rows.append(on_grid(t["WAVELENGTH"] / 1e4, t["g45"], u))
        star.append(True)
        names.append(p.stem)
    if not rows:
        raise SystemExit(f"no spectra in {brown} or {ck04}")
    return np.array(rows), np.array(star), names


def basis(model: LearnedRestFrameSpectra, u: np.ndarray) -> np.ndarray:
    """(J, U): every component's unit-mass Gaussian on the grid."""
    c, w = model.comb_centers.cpu().numpy(), model.comb_widths.cpu().numpy()
    return np.exp(-0.5 * ((u[None] - c[:, None]) / w[:, None]) ** 2) / (w[:, None] * math.sqrt(2 * math.pi))  # fmt: skip


def factorise(X: np.ndarray, B: np.ndarray, u: np.ndarray, K: int, *, start: np.ndarray, weight: np.ndarray, iters: int = 800) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """X ~ A W B with A (n, K) >= 0 and W (K, J) >= 0: multiplicative updates of the relative squared error
    ((x - fit) / (x + FLOOR))^2, each spectrum weighted by `weight`. Deterministic: the shapes start from K library
    spectra far apart from each other (greedy farthest points in ln f_nu), `start` maps a spectrum to weights."""
    x, b = torch.as_tensor(X), torch.as_tensor(B)
    inside = (u > math.log(FIT_UM[0])) & (u < math.log(FIT_UM[1]))
    v = torch.as_tensor(np.where(inside, 1.0, 0.1) * weight[:, None]) / (x + FLOOR) ** 2
    lx = torch.log(x + FLOOR)
    pick = [int(((lx - lx.mean(0)) ** 2).sum(1).argmax())]
    while len(pick) < K:
        d = torch.stack([((lx - lx[i]) ** 2).sum(1) for i in pick]).amin(0)
        pick.append(int(d.argmax()))
    W = torch.as_tensor(np.maximum(X[pick] @ start, 1e-8))
    A = torch.full((x.shape[0], K), 1.0 / K, dtype=torch.float64)
    vx, tiny = v * x, 1e-300
    for _ in range(iters):
        S = W @ b
        A = A * (vx @ S.T) / ((v * (A @ S)) @ S.T + tiny)
        W = W * ((A.T @ vx) @ b.T) / ((A.T @ (v * (A @ S))) @ b.T + tiny)
    return A.numpy(), W.numpy()


def relative_error(S: np.ndarray, X: np.ndarray, u: np.ndarray, lo_um: float, hi_um: float) -> np.ndarray:  # fmt: skip
    """Per spectrum, the rms relative error of its best non-negative mix of the shapes S (K, U) over a rest range."""
    from scipy.optimize import nnls

    s = np.flatnonzero((u > math.log(lo_um)) & (u < math.log(hi_um)))[::5]
    out = []
    for x in X:
        a, _ = nnls((S[:, s] / x[s]).T, np.ones(s.size))
        out.append(math.sqrt(np.mean((a @ S[:, s] / x[s] - 1.0) ** 2)))
    return np.array(out)


def learn_shapes(X: np.ndarray, star: np.ndarray, model: LearnedRestFrameSpectra, u: np.ndarray, K: int, iters: int = 800) -> np.ndarray:  # fmt: skip
    """(K, J) component weights (each row sums to one); where both are given, stars and galaxies
    carry comparable total weight."""
    B = basis(model, u)
    c = model.comb_centers.cpu().numpy()
    at = np.zeros(
        (u.size, c.size)
    )  # a spectrum's value at each component's centre x the component's share
    at[np.clip(np.searchsorted(u, c), 0, u.size - 1), np.arange(c.size)] = np.r_[
        np.full(model.n_cont, model.spacing_ln), np.full(c.size - model.n_cont, 1e-3)]  # fmt: skip
    weight = np.ones(star.size)
    if star.any() and not star.all():
        weight[star] = 0.5 * (~star).sum() / star.sum()
    _, W = factorise(X, B, u, K, start=at, weight=weight, iters=iters)
    W = np.maximum(W, 1e-4 * W.max(1, keepdims=True))
    return W / W.sum(1, keepdims=True)


def published_start(path: str | Path = SHIPPED, *, dtype: torch.dtype = torch.float64, device: str = "cpu",
                    attenuation_of: Any = None) -> LearnedRestFrameSpectra:  # fmt: skip
    """The shipped shapes as a `LearnedRestFrameSpectra`. Its roughness prior is centred on them (real spectra have
    breaks and bands; what the prior keeps smooth is the change). `attenuation_of`: a model whose attenuation curve
    to take, so that arms differ in their templates alone."""
    d = json.loads(Path(path).read_text())
    W = torch.tensor(d["weights"], dtype=dtype, device=device)
    model = LearnedRestFrameSpectra(W.shape[0], dtype=dtype, device=device)
    if d["components"] != model.component_names:
        raise ValueError(f"{path}: made for another basis")
    with torch.no_grad():
        model.latent_logits.copy_(torch.log(W / W.sum(1, keepdim=True)))
        if attenuation_of is not None:
            model.atten_knots = attenuation_of.atten_knots.detach().clone()
            model.atten_raw = torch.nn.Parameter(attenuation_of.atten_raw.detach().clone(), requires_grad=False)  # fmt: skip
    model.centre_roughness()
    return model


def shape_kinds(path: str | Path = SPLIT) -> np.ndarray:
    """(K,) "galaxy", "star" or "any": the library spectra each shape of the set was learned from."""
    d = json.loads(Path(path).read_text())
    return np.array(d.get("kinds", ["any"] * len(d["weights"])))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--brown", required=True)
    ap.add_argument("--ck04", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--k-star", type=int, default=0,
                    help="this many more shapes for the stars alone; the --k are then the galaxies' alone")  # fmt: skip
    ap.add_argument("--folds", type=int, default=5, help="0: no cross-validation")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    model = LearnedRestFrameSpectra(a.k + a.k_star)
    u = fit_grid(model)
    X, star, _ = read_library(a.brown, a.ck04, u)
    B = basis(model, u)

    def summary(e: np.ndarray) -> dict[str, float]:
        return {"median": round(float(np.median(e)), 4), "p90": round(float(np.percentile(e, 90)), 4)}  # fmt: skip

    def cross_validated(use: np.ndarray, test: np.ndarray, K: int, lo_um: float) -> dict[str, float]:  # fmt: skip
        """Each spectrum of `test` described by K shapes learned from those of `use` without its fold."""
        fold = np.random.default_rng(0).permutation(test.size) % a.folds
        e = np.zeros(test.size)
        for f in range(a.folds):
            keep = np.setdiff1d(use, test[fold == f])
            Wf = learn_shapes(X[keep], star[keep], model, u, K)
            e[fold == f] = relative_error(Wf @ B, X[test[fold == f]], u, lo_um, 5.0)
        return summary(e)

    # (kind, spectra to learn from, number of shapes); a set of one kind only counts for its own spectra
    every = np.arange(star.size)
    sets = [("galaxy", every[~star], a.k), ("star", every[star], a.k_star)] if a.k_star else [("any", every, a.k)]  # fmt: skip
    W, kinds, fit = [], [], {}
    for kind, use, K in sets:
        w = learn_shapes(X[use], star[use], model, u, K)
        W.append(w)
        kinds += [kind] * K
        for name, test, lo in (("galaxies_0.35", every[~star], 0.35), ("stars_0.75", every[star], 0.75)):  # fmt: skip
            if test.size == 0 or not np.isin(test, use).all():
                continue
            fit[f"{name}_5um"] = summary(relative_error(w @ B, X[test], u, lo, 5.0))
            if a.folds > 1:
                fit[f"{name}_5um_cross_validated"] = cross_validated(use, test, K, lo)
    W = np.concatenate(W)
    Path(a.out).write_text(json.dumps({
        "source": "Brown et al. 2014 (ApJS 212, 18) galaxies and Castelli & Kurucz 2004 stars (STScI copies)",
        "made_by": "published_templates.py", "n_galaxies": int((~star).sum()), "n_stars": int(star.sum()),
        "relative_rms_error": fit, "kinds": kinds, "components": model.component_names,
        "weights": [[float(f"{v:.6g}") for v in row] for row in W],
    }) + "\n")  # fmt: skip
    print(json.dumps(fit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
