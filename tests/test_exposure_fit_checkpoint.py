"""Checkpoints of fit_sky: a fit that dies after a checkpoint and is run again with the same file ends where an uninterrupted fit ends.

The crash is simulated right after the checkpoint of a chosen step (the save at that step raises once the file is written). The second run
finds the file, skips the registration, restores operator, per-exposure terms, every box's sky, the optimisers, the random streams, the box
schedule and the bright-patch strata, and continues; on the CPU every parameter and the prediction of a held-out exposure then equal those
of the uninterrupted fit bit for bit. A checkpoint of another fit is refused, and a checkpoint written at the end of the main fit sends a
new run straight to the held-out stage.
"""

import dataclasses
import itertools
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from _exposure_fit_common import TINY_INTERNAL, tiny_config, tiny_field, to_observation
from test_exposure_fit_sky_boxes import two_box_observations
from torchsky.map.exposure_fit import predict_exposure

STEPS = 14


class Crash(RuntimeError):
    pass


def _fit(
    obs,
    steps,
    checkpoint=None,
    crash_at=None,
    logs=None,
    kernel_start=None,
    **internal,
):
    """fit_sky (or, with ``kernel_start``, the experimental variant) with the small private settings, a checkpoint after every step, and
    optionally a crash after the checkpoint of step ``crash_at`` (the number of steps done)."""
    from torchsky.experimental.exposure_fit import fit_sky_with_kernel_start
    from torchsky.map.exposure_fit import _checkpoint, fit_sky
    from torchsky.map.exposure_fit import _config as cfgmod
    from torchsky.map.exposure_fit import _skyfit as skymod

    torch.set_num_threads(1)
    mp = pytest.MonkeyPatch()
    small = MappingProxyType(
        {
            **cfgmod._INTERNAL_SETTINGS,
            **TINY_INTERNAL,
            "checkpoint_every_min": 0.0,
            **internal,
        }
    )
    mp.setattr(cfgmod, "_INTERNAL_SETTINGS", small)
    mp.setattr(skymod, "_INTERNAL_SETTINGS", small)
    if crash_at is not None:
        save = _checkpoint.save

        def save_then_crash(path, state):
            save(path, state)
            if state["step"] == crash_at and not state["done"]:
                raise Crash(f"simulated crash after step {crash_at}")

        mp.setattr(_checkpoint, "save", save_then_crash)
    kw = dict(checkpoint=checkpoint, log=None if logs is None else logs.append)
    try:
        if kernel_start is not None:
            return fit_sky_with_kernel_start(
                obs, tiny_config(steps), kernel_start, **kw
            )
        return fit_sky(obs, tiny_config(steps), **kw)
    finally:
        mp.undo()


def _same_fit(a, b):
    skies_a = a.skies if hasattr(a, "skies") else (a.sky,)
    skies_b = b.skies if hasattr(b, "skies") else (b.sky,)
    for s, t in zip(skies_a, skies_b):
        for (n, x), (m, y) in zip(s.state_dict().items(), t.state_dict().items()):
            assert n == m and torch.equal(x.cpu(), y.cpu()), n
    for (n, x), (m, y) in zip(
        a.operator.state_dict().items(), b.operator.state_dict().items()
    ):
        if n.startswith("sky."):
            continue
        assert n == m and torch.equal(x.cpu(), y.cpu()), n


def _held(obs):
    return max(
        (o for o in obs if o.header["TSSPLIT"] == "held"),
        key=lambda o: int(o.mask.sum()),
    )


@pytest.mark.parametrize("boxes", [1, 2])
def test_a_resumed_fit_equals_an_uninterrupted_one(tmp_path, boxes):
    obs = (
        [to_observation(e) for e in tiny_field()]
        if boxes == 1
        else two_box_observations()
    )
    ref = _fit(obs, STEPS)
    ck = tmp_path / "fit.pt"
    with pytest.raises(Crash):
        _fit(obs, STEPS, checkpoint=ck, crash_at=6)
    assert ck.exists()
    logs = []
    got = _fit(obs, STEPS, checkpoint=ck, logs=logs)
    assert any("resumed from the checkpoint at step 6" in s for s in logs)
    assert not any("registration pre-pass" in s for s in logs)
    assert got.report["n_steps"] == ref.report["n_steps"] == STEPS
    _same_fit(ref, got)
    o = _held(obs)
    assert torch.equal(
        torch.nan_to_num(predict_exposure(got, o).model),
        torch.nan_to_num(predict_exposure(ref, o).model),
    )


def test_a_slow_clock_does_not_change_a_fit_limited_by_its_steps(monkeypatch):
    """The time a machine takes to reach the first step must not set its learning rate."""
    from torchsky.map.exposure_fit import _fit as fitmod

    obs = [to_observation(e) for e in tiny_field()]
    ref = _fit(obs, 4)
    calls = itertools.count()
    # every look at the clock is half a second after the one before
    clock = SimpleNamespace(perf_counter=lambda: 0.5 * next(calls))
    monkeypatch.setattr(fitmod, "time", clock)
    _same_fit(ref, _fit(obs, 4))


def test_a_finished_checkpoint_goes_straight_to_the_held_out_stage(tmp_path):
    obs = [to_observation(e) for e in tiny_field()]
    ck = tmp_path / "fit.pt"
    first = _fit(obs, 8, checkpoint=ck)
    logs = []
    again = _fit(obs, 8, checkpoint=ck, logs=logs)
    assert any("the fit had ended" in s for s in logs)
    assert not any(s.startswith("step ") for s in logs)
    _same_fit(first, again)


def test_a_checkpoint_of_another_fit_is_refused(tmp_path):
    obs = [to_observation(e) for e in tiny_field()]
    ck = tmp_path / "fit.pt"
    with pytest.raises(Crash):
        _fit(obs, 8, checkpoint=ck, crash_at=3)
    with pytest.raises(ValueError, match="another fit"):
        _fit(obs, 9, checkpoint=ck)
    with pytest.raises(ValueError, match="another fit"):
        _fit(obs[:-1], 8, checkpoint=ck)


def _with_image(o, image):
    return dataclasses.replace(o, image=image)


def test_a_checkpoint_of_changed_pixel_values_is_refused(tmp_path):
    """Recalibrated exposures (same masks, one image 1% brighter) are another fit; a change at round-off (another CPU) is not."""
    obs = [to_observation(e) for e in tiny_field()]
    ck = tmp_path / "fit.pt"
    with pytest.raises(Crash):
        _fit(obs, 8, checkpoint=ck, crash_at=3)
    with pytest.raises(ValueError, match="another fit"):
        _fit([_with_image(obs[0], obs[0].image * 1.01), *obs[1:]], 8, checkpoint=ck)
    rounded = [
        _with_image(o, torch.nextafter(o.image, torch.full_like(o.image, torch.inf)))
        for o in obs
    ]
    logs = []
    _fit(rounded, 8, checkpoint=ck, logs=logs)
    assert any("resumed from the checkpoint at step 3" in s for s in logs)


def test_a_checkpoint_of_another_kernel_start_is_refused(tmp_path):
    obs = [to_observation(e) for e in tiny_field()]
    x = torch.arange(33, dtype=torch.float32) - 16
    r2 = x[:, None] ** 2 + x[None] ** 2

    def start(sigma):
        return {("NIRCAM", "A1"): (torch.exp(-0.5 * r2 / sigma**2) + 1e-6, 0.25)}

    ck = tmp_path / "fit.pt"
    with pytest.raises(Crash):
        _fit(obs, 8, checkpoint=ck, crash_at=3, kernel_start=start(4.0))
    for other in (start(5.0), None):
        with pytest.raises(ValueError, match="another fit"):
            _fit(obs, 8, checkpoint=ck, kernel_start=other)
    logs = []
    _fit(obs, 8, checkpoint=ck, kernel_start=start(4.0), logs=logs)
    assert any("resumed from the checkpoint at step 3" in s for s in logs)


def test_the_kernel_centroid_record_covers_the_whole_fit_after_a_resume(tmp_path):
    obs = [to_observation(e) for e in tiny_field()]
    ref = _fit(obs, 8, kernel_centroid_gauge=1)
    ck = tmp_path / "fit.pt"
    with pytest.raises(Crash):
        _fit(obs, 8, checkpoint=ck, crash_at=4, kernel_centroid_gauge=1)
    got = _fit(obs, 8, checkpoint=ck, kernel_centroid_gauge=1)
    _same_fit(ref, got)
    assert got.report["kernel_centroid_gauge"] == ref.report["kernel_centroid_gauge"]


def test_the_checkpoint_file_reads_without_pickled_objects(tmp_path):
    obs = [to_observation(e) for e in tiny_field()]
    ck = tmp_path / "fit.pt"
    with pytest.raises(Crash):
        _fit(obs, 8, checkpoint=ck, crash_at=2)
    state = torch.load(ck, weights_only=True)
    assert state["step"] == 2 and not state["done"]
    assert not (tmp_path / "fit.pt.tmp").exists()
