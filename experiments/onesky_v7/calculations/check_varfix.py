"""The fix of the variance law, checked on real held-out pixels (job fdbfbkcg, 29 November 2026).

The job rendered and scored the two saved SMACS fits twice on the same held-out pixels: with the
committed code ("head") and with the fixed code ("fix"). This script compares the two sets of
saved pixels, and the "head" set with the job of the same day that used the scripts the fits ran
with (uu6nkal6).

What must hold if the fix does what it says and nothing else:
1. the predicted means are identical in "head" and "fix" (only the variance changes);
2. "head" reproduces uu6nkal6 (the later commits change nothing in this path);
3. in empty sky the model variance is close to the pipeline variance (it was 1.87 and 1.41 times);
4. the pulls in empty sky have unit spread.

Run (Pixi, test environment):
    python -I check_varfix.py HEAD.npz FIX.npz UU6NKAL6.npz OUT.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_bridge_v4s1 as C  # noqa: E402

NEW = ("v7_oldsolver_s1", "v7_v4_s1")
NAMES = {
    "v3_ctrl": "earlier control",
    "v3_full_p3": "earlier full",
    "v7_oldsolver_s1": "earlier solver",
    "v7_v4_s1": "present solver",
}


def per_root(npz: str) -> dict:
    v3, v7 = C.load(npz)
    out = {}
    for root in sorted(v3[C.REF]):
        ref = v3[C.REF][root]
        preds = C.predictions(v3, v7, root)
        ok = C.common_mask(ref, preds)
        snr = (ref["model"] - np.median(ref["model"][ok])) / np.where(
            ref["sigma"] > 0, ref["sigma"], np.inf
        )
        out[root] = {"ref": ref, "preds": preds, "ok": ok, "snr": snr}
    return out


def main() -> None:
    head, fix, first = (per_root(p) for p in sys.argv[1:4])
    result: dict = {"means": {}, "empty_sky": {}, "table": {}}

    print("== 1 and 2: means")
    for root in head:
        for m in NEW:
            d_fix = float(
                np.nanmax(
                    np.abs(
                        head[root]["preds"][m]["mean"] - fix[root]["preds"][m]["mean"]
                    )
                )
            )
            d_first = float(
                np.nanmax(
                    np.abs(
                        head[root]["preds"][m]["mean"] - first[root]["preds"][m]["mean"]
                    )
                )
            )
            d_var = float(
                np.nanmax(
                    np.abs(
                        head[root]["preds"][m]["var"] / first[root]["preds"][m]["var"]
                        - 1.0
                    )
                )
            )
            same_mask = bool(np.array_equal(head[root]["ok"], fix[root]["ok"]))
            print(
                f"   {root[:26]:26s} {m:16s} max |mean head - fix| {d_fix:.2e};"
                f" max |mean head - uu6nkal6| {d_first:.2e}; max |var head / uu6nkal6 - 1| {d_var:.2e};"
                f" same pixels {same_mask}"
            )
            result["means"][f"{root}|{m}"] = {
                "max_abs_mean_head_minus_fix": d_fix,
                "max_abs_mean_head_minus_first": d_first,
                "max_rel_var_head_vs_first": d_var,
                "same_pixels": same_mask,
            }

    print("\n== 3 and 4: empty sky (class value below 1)")
    print(
        "   median of model variance over pipeline variance | pull NMAD with the model variance"
    )
    for root in head:
        inst, band, _ = (str(s) for s in head[root]["ref"]["meta"])
        for m in ("v3_ctrl", "v3_full_p3") + NEW:
            row = {}
            for tag, run in (("head", head), ("fix", fix)):
                d = run[root]
                sel = d["ok"] & (d["snr"] < 1.0)
                y = d["ref"]["data"].astype(float)[sel]
                err2 = d["ref"]["err"].astype(float)[sel] ** 2
                p = d["preds"][m]
                z = (y - p["mean"][sel]) / np.sqrt(p["var"][sel])
                row[tag] = (
                    float(np.median(p["var"][sel] / err2)),
                    C.nmad(z),
                    int(sel.sum()),
                )
            print(
                f"   {inst} {band:6s} {NAMES[m]:16s} variance ratio {row['head'][0]:.3f} -> {row['fix'][0]:.3f}"
                f"   pull NMAD {row['head'][1]:.3f} -> {row['fix'][1]:.3f}   ({row['fix'][2]} pixels)"
            )
            result["empty_sky"][f"{root}|{m}"] = {
                "variance_ratio_head": row["head"][0],
                "variance_ratio_fix": row["fix"][0],
                "pull_nmad_head": row["head"][1],
                "pull_nmad_fix": row["fix"][1],
                "n": row["fix"][2],
            }

    print("\n== the protocol's table, both exposures pooled, own variance: head -> fix")
    print(
        "   mean log predictive density, nats per pixel (reduced chi-square, 1.00 expected)"
    )
    methods = ("v3_ctrl", "v3_full_p3") + NEW
    for label, lo, hi in C.BINS:
        cells = []
        n_tot = 0
        for m in methods:
            vals = {}
            for tag, run in (("head", head), ("fix", fix)):
                s_l = s_c = 0.0
                n = 0
                for root in run:
                    d = run[root]
                    sel = d["ok"] & (d["snr"] >= lo) & (d["snr"] < hi)
                    if not sel.any():
                        continue
                    p = d["preds"][m]
                    a, b, _ = C.stats(
                        d["ref"]["data"][sel].astype(float),
                        p["mean"][sel],
                        p["var"][sel],
                    )
                    s_l += a
                    s_c += b
                    n += int(sel.sum())
                vals[tag] = (s_l / n, s_c / n) if n else (math.nan, math.nan)
                n_tot = n
            if not n_tot:
                continue
            result["table"].setdefault(label, {})[m] = {
                "n": n_tot,
                "mean_lpd_head": vals["head"][0],
                "red_chi2_head": vals["head"][1],
                "mean_lpd_fix": vals["fix"][0],
                "red_chi2_fix": vals["fix"][1],
            }
            if m in NEW:
                cells.append(
                    f"{NAMES[m]}: {vals['head'][0]:.3f} ({vals['head'][1]:.2f}) -> {vals['fix'][0]:.3f} ({vals['fix'][1]:.2f})"
                )
            else:
                cells.append(f"{NAMES[m]}: {vals['fix'][0]:.3f} ({vals['fix'][1]:.2f})")
        if n_tot:
            print(f"   {label:13s} N={n_tot:6d} | " + " | ".join(cells))

    Path(sys.argv[4]).write_text(json.dumps(result, indent=1))
    print("\nwrote", sys.argv[4])


if __name__ == "__main__":
    main()
