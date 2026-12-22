"""Recompute the held-out comparison of job uu6nkal6 from its saved pixels, outside the scorer.

Job: `os3-bridge-v4s1` (29 November 2026), output folder on arc
`onesky/v7/bridge_v3_vs_v7_smacs_static_seed1_v4/`. The job ran the scoring
script of the first build unchanged and saved the arrays it scored (`pixels_both.npz`).

This script
1. rebuilds the common mask and the brightness classes from the arrays and recomputes, per class
   and per method, the mean log predictive density, the reduced chi-square and the pull NMAD,
   in both variance modes, and compares them with the job's JSON (a check of the scorer);
2. gives the same numbers per exposure;
3. asks where the chi-square of each method comes from: the share held by the worst 0.1% of
   pixels, and a linear fit of the residual on the model's gradient (a placement error of the
   exposure), on the model itself (a flux scale) and on a constant (a level);
4. writes one figure of residual maps.

Run (Pixi, test environment):
    python -I check_bridge_v4s1.py PIXELS.npz REPORT.json OUT_DIR
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

SEP = "--"
BINS = (
    ("<1", -math.inf, 1.0),
    ("1-5", 1.0, 5.0),
    ("5-20", 5.0, 20.0),
    ("20-50", 20.0, 50.0),
    ("50-200", 50.0, 200.0),
    (">200", 200.0, math.inf),
    ("headline >=5", 5.0, math.inf),
)
REF = "v3_ctrl"


def load(npz_path: str) -> tuple[dict, dict]:
    z = np.load(npz_path, allow_pickle=False)
    v3: dict = {}
    v7: dict = {}
    for key in z.files:
        kind, label, root, field = key.split(SEP)
        tgt = v3 if kind == "v3" else v7
        tgt.setdefault(label, {}).setdefault(root, {})[field] = z[key]
    return v3, v7


def predictions(v3: dict, v7: dict, root: str) -> dict[str, dict[str, np.ndarray]]:
    """Per method: mean, native variance, valid mask."""
    out = {}
    for label, by_root in v3.items():
        r = by_root[root]
        out[label] = {
            "mean": r["model"].astype(float),
            "var": r["sigma"].astype(float) ** 2,
            "valid": r["valid"].astype(bool),
        }
    for label, by_root in v7.items():
        r = by_root[root]
        out[label] = {
            "mean": r["mean"].astype(float),
            "var": r["var"].astype(float),
            "valid": r["valid"].astype(bool)
            if "valid" in r
            else np.ones(r["mean"].shape, bool),
        }
    return out


def common_mask(ref: dict, preds: dict) -> np.ndarray:
    ok = (
        ref["valid"].astype(bool)
        & np.isfinite(ref["data"])
        & np.isfinite(ref["model"])
        & np.isfinite(ref["sigma"])
        & (ref["sigma"] > 0)
    )
    for p in preds.values():
        ok &= np.isfinite(p["mean"]) & p["valid"] & np.isfinite(p["var"])
    return ok


def stats(y: np.ndarray, mu: np.ndarray, var: np.ndarray) -> tuple[float, float, float]:
    """Sum of log predictive density, sum of squared pulls, and the pulls (for the NMAD)."""
    v = np.maximum(var, 1e-30)
    zz = (y - mu) / np.sqrt(v)
    lpd = -0.5 * (np.log(2.0 * math.pi * v) + zz * zz)
    return float(lpd.sum()), float((zz * zz).sum()), zz


def nmad(zz: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(zz - np.median(zz))))


def main() -> None:
    npz_path, json_path, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    v3, v7 = load(npz_path)
    report = json.loads(Path(json_path).read_text())
    roots = sorted(v3[REF].keys())
    methods = list(v3.keys()) + list(v7.keys())
    print("exposures:", roots)
    print("methods:", methods)

    per_root = {}
    for root in roots:
        ref = v3[REF][root]
        preds = predictions(v3, v7, root)
        ok = common_mask(ref, preds)
        snr_full = (ref["model"] - np.median(ref["model"][ok])) / np.where(
            ref["sigma"] > 0, ref["sigma"], np.inf
        )
        per_root[root] = {"ref": ref, "preds": preds, "ok": ok, "snr": snr_full}
        inst, band, group = (str(s) for s in ref["meta"])
        print(
            f"  {root}: {inst} {band} window {ref['data'].shape} at y0,x0={ref['y0x0'].tolist()}"
            f" common pixels {int(ok.sum())} of {ok.size}; unit '{group}'"
        )

    # ---- 1. the table, recomputed, against the job's JSON --------------------------------
    result: dict = {"table": {}, "per_exposure": {}, "where": {}}
    worst = 0.0
    for mode, key in (
        ("native", "overall_native_var"),
        ("common", "overall_common_var"),
    ):
        print(f"\n== {mode} variance: recomputed here | (job's JSON)")
        print(
            f"{'class':14s} {'method':18s} {'N':>7s} {'mean lpd':>20s} {'red chi2':>18s} {'NMAD':>14s}"
        )
        for label, lo, hi in BINS:
            for m in methods:
                s_l = s_c = 0.0
                n = 0
                zs = []
                for root in roots:
                    d = per_root[root]
                    sel = d["ok"] & (d["snr"] >= lo) & (d["snr"] < hi)
                    if not sel.any():
                        continue
                    p = d["preds"][m]
                    var = (
                        p["var"]
                        if mode == "native"
                        else d["ref"]["err"].astype(float) ** 2
                    )
                    a, b, zz = stats(
                        d["ref"]["data"][sel].astype(float), p["mean"][sel], var[sel]
                    )
                    s_l += a
                    s_c += b
                    n += int(sel.sum())
                    zs.append(zz)
                if n == 0:
                    continue
                mine = (s_l / n, s_c / n, nmad(np.concatenate(zs)))
                job = report[key]["classes_unquarantined"].get(label, {})
                jm = job.get("methods", {}).get(m)
                if jm is not None:
                    theirs = (
                        jm["mean_lpd_nats_per_datum"]["value"],
                        jm["reduced_chi2_per_dof"]["value"],
                        jm["pull_nmad"],
                    )
                    worst = max(worst, *(abs(x - t) for x, t in zip(mine, theirs)))
                    if job.get("n_data") != n:
                        print(
                            f"   !! pixel count differs: here {n}, job {job.get('n_data')}"
                        )
                    cmp = "  ".join(
                        f"{x:9.4f} ({t:9.4f})" for x, t in zip(mine, theirs)
                    )
                else:
                    cmp = "  ".join(f"{x:9.4f} (   none  )" for x in mine)
                print(f"{label:14s} {m:18s} {n:7d} {cmp}")
                result["table"].setdefault(mode, {}).setdefault(label, {})[m] = {
                    "n": n,
                    "mean_lpd": mine[0],
                    "red_chi2": mine[1],
                    "pull_nmad": mine[2],
                }
    print(f"\nlargest |recomputed - job| over every cell of both tables: {worst:.3e}")
    result["largest_abs_difference_from_job"] = worst
    quar = report["overall_native_var"]["classes_rare_quarantined"]
    unq = report["overall_native_var"]["classes_unquarantined"]
    same = all(quar[c].get("n_data") == unq[c].get("n_data") for c in quar)
    print("rare-event rule removed no pixel:", same)

    # ---- 2. per exposure ------------------------------------------------------------------
    print("\n== per exposure, native variance: mean lpd (red chi2) [NMAD]")
    for root in roots:
        d = per_root[root]
        inst, band, _ = (str(s) for s in d["ref"]["meta"])
        print(f"-- {root} ({inst} {band})")
        result["per_exposure"][root] = {}
        for label, lo, hi in BINS:
            sel = d["ok"] & (d["snr"] >= lo) & (d["snr"] < hi)
            n = int(sel.sum())
            if n == 0:
                continue
            cells = []
            for m in methods:
                p = d["preds"][m]
                a, b, zz = stats(
                    d["ref"]["data"][sel].astype(float), p["mean"][sel], p["var"][sel]
                )
                cells.append(f"{m} {a / n:7.3f} ({b / n:7.2f}) [{nmad(zz):.2f}]")
                result["per_exposure"][root].setdefault(label, {})[m] = {
                    "n": n,
                    "mean_lpd": a / n,
                    "red_chi2": b / n,
                    "pull_nmad": nmad(zz),
                }
            print(f"   {label:13s} N={n:6d} | " + " | ".join(cells))

    # ---- 3. where the chi-square comes from (common variance, so only the mean matters) ----
    print(
        "\n== where the chi-square comes from (common variance = pipeline error squared)"
    )
    print(
        "   'top' = share of the chi-square in the worst 0.1% of pixels; shift, scale and level"
        " from one weighted linear fit of the residual on the model's gradient, the model and 1;"
        " 'after' = reduced chi-square once that fit is removed"
    )
    for root in roots:
        d = per_root[root]
        ok = d["ok"]
        y = d["ref"]["data"].astype(float)
        w = 1.0 / d["ref"]["err"].astype(float) ** 2
        result["where"][root] = {}
        for m in methods:
            p = d["preds"][m]
            mu = p["mean"]
            r = y - mu
            z2 = (r * r * w)[ok]
            n = z2.size
            k = max(1, int(round(0.001 * n)))
            top = float(np.sort(z2)[-k:].sum() / z2.sum())
            gy, gx = np.gradient(mu)
            cols = np.stack(
                [gx[ok], gy[ok], (mu - np.median(mu[ok]))[ok], np.ones(n)], axis=1
            )
            sw = np.sqrt(w[ok])
            coef, *_ = np.linalg.lstsq(cols * sw[:, None], r[ok] * sw, rcond=None)
            r2 = r[ok] - cols @ coef
            after = float((r2 * r2 * w[ok]).sum() / n)
            shift_only = (
                cols[:, :2]
                @ np.linalg.lstsq(cols[:, :2] * sw[:, None], r[ok] * sw, rcond=None)[0]
            )
            after_shift = float((((r[ok] - shift_only) ** 2) * w[ok]).sum() / n)
            rec = {
                "red_chi2": float(z2.sum() / n),
                "top_0p1pct_share": top,
                "shift_pix_x": float(-coef[0]),
                "shift_pix_y": float(-coef[1]),
                "shift_pix_norm": float(math.hypot(coef[0], coef[1])),
                "flux_scale_offset": float(coef[2]),
                "level": float(coef[3]),
                "red_chi2_after_shift_only": after_shift,
                "red_chi2_after_shift_scale_level": after,
                "median_abs_pull": float(np.median(np.sqrt(z2))),
            }
            result["where"][root][m] = rec
            print(
                f"   {root[:28]:28s} {m:18s} chi2/N {rec['red_chi2']:8.2f}  top {100 * top:5.1f}%"
                f"  shift {rec['shift_pix_norm']:.3f} px ({rec['shift_pix_x']:+.3f}, {rec['shift_pix_y']:+.3f})"
                f"  scale {rec['flux_scale_offset']:+.4f}  after shift {after_shift:7.2f}  after all {after:7.2f}"
            )

    # ---- 3b. the effects set apart, one after the other, the same way for every method -------
    # A: as scored. B: without the pixels where the reference holds no light (class value < 1)
    # and the present-solver model exceeds the data by more than 20 pipeline errors (grown by 3
    # pixels): light the fit predicts that the held-out exposure does not have. C: B, with one
    # level per exposure and method refitted inside the window. D: C, with a displacement and a
    # flux scale per exposure and method fitted too. C and D use the held-out data for 1 and 4
    # numbers per exposure: they are diagnostics, not scores.
    from scipy import ndimage

    new_label = "v7_v4_s1" if "v7_v4_s1" in methods else methods[-1]
    stages = ("A as scored", "B no spurious", "C + level", "D + shift, scale")
    acc = {
        var_mode: {
            st: {m: {b[0]: [0.0, 0.0, 0] for b in BINS} for m in methods}
            for st in stages
        }
        for var_mode in ("common", "native")
    }
    result["spurious"] = {}
    for root in roots:
        d = per_root[root]
        ok = d["ok"]
        y = d["ref"]["data"].astype(float)
        err = d["ref"]["err"].astype(float)
        w = 1.0 / err**2
        excess = (d["preds"][new_label]["mean"] - y) / err
        seed = ok & (d["snr"] < 1.0) & (excess > 20.0)
        spur = ndimage.binary_dilation(seed, iterations=3) & ok
        lab, n_groups = ndimage.label(seed)
        groups = []
        for g in range(1, n_groups + 1):
            gy_, gx_ = np.nonzero(lab == g)
            j = int(np.argmax(excess[lab == g]))
            groups.append(
                {
                    "n_pix": int((lab == g).sum()),
                    "y": int(gy_[j]),
                    "x": int(gx_[j]),
                    "data": float(y[gy_[j], gx_[j]]),
                    "new_model": float(d["preds"][new_label]["mean"][gy_[j], gx_[j]]),
                    "control_model": float(d["preds"][REF]["mean"][gy_[j], gx_[j]]),
                    "pipeline_err": float(err[gy_[j], gx_[j]]),
                }
            )
        result["spurious"][root] = {
            "n_seed_pixels": int(seed.sum()),
            "n_excluded": int(spur.sum()),
            "groups": groups,
        }
        print(
            f"\n   {root}: predicted light absent from the data: {int(seed.sum())} pixels in {n_groups} groups; {int(spur.sum())} pixels set apart"
        )
        for g in groups:
            print(
                f"      at (y,x)=({g['y']},{g['x']}): {g['n_pix']} px, data {g['data']:.3f}, present-solver model {g['new_model']:.3f}, control model {g['control_model']:.3f}, pipeline error {g['pipeline_err']:.4f}"
            )
        keep = ok & ~spur
        for m in methods:
            mu = d["preds"][m]["mean"]
            r = y - mu
            lvl = float(np.sum((w * r)[keep]) / np.sum(w[keep]))
            gy, gx = np.gradient(mu)
            cols = np.stack(
                [
                    gx[keep],
                    gy[keep],
                    (mu - np.median(mu[keep]))[keep],
                    np.ones(int(keep.sum())),
                ],
                axis=1,
            )
            sw = np.sqrt(w[keep])
            coef, *_ = np.linalg.lstsq(cols * sw[:, None], r[keep] * sw, rcond=None)
            corr_d = (
                gx * coef[0]
                + gy * coef[1]
                + (mu - np.median(mu[keep])) * coef[2]
                + coef[3]
            )
            result["where"][root][m].update(
                {
                    "no_spurious_level": lvl,
                    "no_spurious_level_in_median_errors": lvl
                    / float(np.median(err[keep])),
                    "no_spurious_shift_pix": [float(-coef[0]), float(-coef[1])],
                    "no_spurious_shift_pix_norm": float(math.hypot(coef[0], coef[1])),
                    "no_spurious_flux_scale_offset": float(coef[2]),
                }
            )
            print(
                f"      {m:18s} without them: level {lvl / np.median(err[keep]):+.3f} median errors;"
                f" displacement {math.hypot(coef[0], coef[1]):.3f} px ({-coef[0]:+.3f}, {-coef[1]:+.3f}); flux scale {coef[2]:+.4f}"
            )
            mus = {
                stages[0]: (mu, ok),
                stages[1]: (mu, keep),
                stages[2]: (mu + lvl, keep),
                stages[3]: (mu + corr_d, keep),
            }
            for st, (mu_s, base) in mus.items():
                for label, lo, hi in BINS:
                    sel = base & (d["snr"] >= lo) & (d["snr"] < hi)
                    if not sel.any():
                        continue
                    for var_mode in ("common", "native"):
                        var = err**2 if var_mode == "common" else d["preds"][m]["var"]
                        a, b, _ = stats(y[sel], mu_s[sel], var[sel])
                        cell = acc[var_mode][st][m][label]
                        cell[0] += a
                        cell[1] += b
                        cell[2] += int(sel.sum())
    result["stages"] = {}
    shown = ("<1", "1-5", "5-20", "20-50", "headline >=5")
    for var_mode, what in (
        ("common", "reduced chi-square, common variance (1.00 expected)"),
        ("native", "mean log predictive density, own variance (nats per pixel)"),
    ):
        print(f"\n== effects set apart, both exposures pooled: {what}")
        print(f"{'stage':18s} {'method':18s} " + " ".join(f"{c:>13s}" for c in shown))
        for st in stages:
            for m in methods:
                vals = []
                for c in shown:
                    a, b, n = acc[var_mode][st][m][c]
                    v = (
                        (b / n if var_mode == "common" else a / n)
                        if n
                        else float("nan")
                    )
                    vals.append(v)
                    result["stages"].setdefault(var_mode, {}).setdefault(
                        st, {}
                    ).setdefault(m, {})[c] = {"value": v, "n": n}
                print(f"{st:18s} {m:18s} " + " ".join(f"{v:13.3f}" for v in vals))

    (out_dir / "check_bridge_v4s1.json").write_text(json.dumps(result, indent=1))

    # ---- 4. residual maps -----------------------------------------------------------------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # no matplotlib: the numbers above stand
        print("no figure:", repr(exc))
        return
    ncol = len(methods) + 1
    fig, axes = plt.subplots(
        len(roots), ncol, figsize=(3.3 * ncol, 3.4 * len(roots)), squeeze=False
    )
    for i, root in enumerate(roots):
        d = per_root[root]
        y = d["ref"]["data"].astype(float)
        err = d["ref"]["err"].astype(float)
        ok = d["ok"]
        inst, band, _ = (str(s) for s in d["ref"]["meta"])
        med = np.median(y[ok])
        ax = axes[i][0]
        img = np.where(ok, np.arcsinh((y - med) / (3.0 * np.median(err[ok]))), np.nan)
        ax.imshow(img, origin="lower", cmap="gray_r", interpolation="nearest")
        ax.set_title(f"{inst} {band}\ndata (asinh), held out", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for j, m in enumerate(methods, start=1):
            ax = axes[i][j]
            pull = np.where(ok, (y - d["preds"][m]["mean"]) / err, np.nan)
            im = ax.imshow(
                pull,
                origin="lower",
                cmap="RdBu_r",
                vmin=-6,
                vmax=6,
                interpolation="nearest",
            )
            c2 = result["where"][root][m]["red_chi2"]
            ax.set_title(
                f"{m}\n(data - model) / pipeline error; chi2/N {c2:.2f}", fontsize=8
            )
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(
            im,
            ax=axes[i].tolist(),
            fraction=0.012,
            pad=0.01,
            label="pull (common variance)",
        )
    fig.suptitle(
        "Held-out SMACS exposures (tune set), 20-arcsecond box: residual over pipeline error, same pixels for every fit",
        fontsize=10,
    )
    fig.savefig(out_dir / "bridge_v4s1_residual_maps.png", dpi=130, bbox_inches="tight")
    print("figure:", out_dir / "bridge_v4s1_residual_maps.png")

    # zoom on each group of predicted light that the held-out exposure does not have
    zooms = [
        (root, g)
        for root in roots
        for g in result["spurious"][root]["groups"]
        if g["n_pix"] >= 5
    ]
    if zooms:
        fig, axes = plt.subplots(
            len(zooms), 3, figsize=(8.4, 2.9 * len(zooms)), squeeze=False
        )
        for i, (root, g) in enumerate(zooms):
            d = per_root[root]
            sl = (
                slice(max(g["y"] - 14, 0), g["y"] + 15),
                slice(max(g["x"] - 14, 0), g["x"] + 15),
            )
            panels = (
                ("held-out data", d["ref"]["data"].astype(float)),
                ("earlier control fit", d["preds"][REF]["mean"]),
                ("present solver", d["preds"][new_label]["mean"]),
            )
            vmax = max(float(np.nanmax(p[sl])) for _, p in panels)
            vmin = float(np.nanmedian(panels[0][1][sl]))
            for j, (name, img) in enumerate(panels):
                ax = axes[i][j]
                im = ax.imshow(
                    np.where(d["ok"][sl], img[sl], np.nan),
                    origin="lower",
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    interpolation="nearest",
                )
                ax.set_title(
                    f"{name}\n(y,x)=({g['y']},{g['x']}) of the window", fontsize=8
                )
                ax.set_xticks([])
                ax.set_yticks([])
            fig.colorbar(
                im,
                ax=axes[i].tolist(),
                fraction=0.03,
                pad=0.02,
                label="surface brightness, same scale",
            )
        fig.suptitle(
            "Light the present-solver fit predicts that the held-out exposure does not have",
            fontsize=10,
        )
        fig.savefig(
            out_dir / "bridge_v4s1_spurious_zoom.png", dpi=130, bbox_inches="tight"
        )
        print("figure:", out_dir / "bridge_v4s1_spurious_zoom.png")


if __name__ == "__main__":
    main()
