"""The unexplained-light diagnostic on synthetic frames: a hit pixel in one held-out frame is found as a cell that
disagrees with the same source in other frames, and removing it restores the arms' held-out error."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audit_headers_s2  # noqa: E402
import diag_unexplained_light as D  # noqa: E402
import torchfits  # noqa: E402
import track_a_nep as T  # noqa: E402
from test_track_a_nep import PIX, H, W, _frames, _name, _scene, _truth  # noqa: E402


def test_hit_pixel_is_traced_to_its_frame(tmp_path, monkeypatch):
    flux = _truth()
    scene, z, w = _scene(flux)
    scene_path = tmp_path / "scene.npz"
    scene.save(str(scene_path))
    (tmp_path / "frames").mkdir()
    # fourteen visits of four wavelengths, so that every held-out cell has others at its wavelength
    names = [_name(k) for k in range(56)]
    for nm in names:
        (tmp_path / "frames" / nm).touch()
    frames = {}
    for v in range(14):
        frames.update(_frames(names[4 * v : 4 * v + 4], scene, flux, z, w, seed=10 + v))
    monkeypatch.setattr(T, "load_frame", lambda p, ra0, dec0: frames[Path(p).name])
    out = tmp_path / "out"
    base = ["--scene", str(scene_path), "--out", str(out), "--device", "cpu"]
    T.main(["select", *base, "--frames-dir", str(tmp_path / "frames"), "--heldout-frac", "0.25",
            "--region-deg", "0.04", "--n-eff", "1", "--snr-min", "5", "--promote-frames", "3"])  # fmt: skip
    sel = T._selection(out)
    hit = next(n for n in names if T.is_heldout(n, 0.25))
    xy = scene.xy_arcsec[sel["kept"]] / PIX + np.array([W / 2, H / 2])
    inside = np.flatnonzero(((xy > 6) & (xy < W - 7)).all(1))
    target = int(inside[0])
    px, py = (int(round(v)) for v in xy[target])
    frames[hit].y[py, px + 1] += 400.0  # 20,000 sigma, one pixel from the source
    T.main(["units", *base, "--worker", "0/1", "--threads", "1"])
    T.main(["fit", *base, "--arms", "frozen", "learned", "--rounds", "1", "--steps", "2"])  # fmt: skip

    # the FLAGS layer: PERSIST (not masked by the loader) on the hit pixel
    flags = {n: np.zeros((H, W), np.int32) for n in names}
    flags[hit][py, px + 1] = 1 << 17
    monkeypatch.setattr(torchfits, "read_tensor", lambda p, hdu: torch.as_tensor(flags[Path(p).name]))  # fmt: skip
    monkeypatch.setattr(audit_headers_s2, "read_header_upper", lambda p, hdu: {"MP_PERSIST": 17, "MP_SOURCE": 21})  # fmt: skip
    D.main(["--scene", str(scene_path), "--out", str(out), "--fit-dir", str(out), "--report",
            str(tmp_path / "light.json"), "--worst", "5", "--workers", "2"])  # fmt: skip
    r = json.loads((tmp_path / "light.json").read_text())
    worst = r["worst"][0]
    assert worst["frame"] == T.frame_stem(hit) and worst["atom"] == target
    assert worst["share"] > 0.3 and worst["seen_in"] >= 8
    b = worst["pixels"]
    assert b["peak_flags"] == ["PERSIST"] and b["flags"]["PERSIST"] == 1
    assert b["peak_share"] > 0.9 and b["peak_dist_px"] < 2.0
    assert r["control_flags"].get("PERSIST", 0.0) < 0.2
    all_, clean = r["scores"]["all"], r["scores"]["|pull|<30"]
    for arm in ("frozen", "learned"):
        assert clean[arm] < 0.05 * all_[arm]
        assert r["scores"]["repeat weights"][arm] < 1.5 * clean[arm]
    assert clean["cells"] >= 0.95 * all_["cells"]
    assert abs(sum(v["share"] for v in r["by_dof"].values()) - 1.0) < 1e-9

    # the weights as the fit makes them: the hit cell loses its weight as a held-out cell and as a training one
    tr = T._unit_files(out, [f for f in sel["frames"] if not T.is_heldout(f, 0.25)])
    ho = T._unit_files(out, [f for f in sel["frames"] if T.is_heldout(f, 0.25)])
    sc_tr, prior = T.unit_scales(T._unit_stats(tr))
    sc_ho, _ = T.unit_scales(T._unit_stats(ho), prior)
    w_tr, w_ho, info = T.repeat_weights(tr, sc_tr, ho, sc_ho, 1)
    assert [a.size for a in w_tr + w_ho] == [a.size for a in sc_tr + sc_ho]
    assert info["held-out"]["with_consensus"] > 0.5
    k = [p.stem for p in ho].index(T.frame_stem(hit))
    ratio = np.concatenate(w_ho) / np.concatenate(sc_ho)
    assert (w_ho[k] / sc_ho[k]).max() == ratio.max() > 1e4 * np.median(ratio)
    everything, none, _ = T.repeat_weights(tr + ho, sc_tr + sc_ho, [], [], 2)
    assert none == [] and (everything[len(tr) + k] / sc_ho[k]).max() > 1e4
