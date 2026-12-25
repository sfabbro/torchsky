"""The response-only fit: the sky of an earlier fit is copied and held fixed, and only the response of other exposures is fitted.

This is the cross-instrument test's machinery (fit the sky with one instrument, then ask how well it predicts another one whose own
response is the only thing fitted). The tests check the contract, not a score: the sky does not move, the conventions that a given sky
makes unnecessary are off, exposures that start far from the sky are found, and a mismatched sky is refused.
"""

import dataclasses
import math

import pytest
import torch

from torchsky.map.exposure_fit import predict_exposure
from torchsky.map.exposure_fit._config import _INTERNAL_SETTINGS
from torchsky.map.exposure_fit._observations import observations_to_exposures
from torchsky.map.exposure_fit._skyfit import (
    SkyFit,
    _fit_exposures,
    _fit_response_to_sky,
)

from _exposure_fit_common import (
    DEC0,
    RA0,
    TINY_INTERNAL,
    tiny_config,
    tiny_field,
    to_observation,
)


def _observations(inst_name):
    return [to_observation(e) for e in tiny_field() if e.inst_name == inst_name]


def _fit_observations(obs, steps, internal):
    settings = {**_INTERNAL_SETTINGS, **internal}
    exps, box_half = observations_to_exposures(obs, n_lambda=settings["n_lambda"])
    half = box_half - settings["data_margin"] + settings["sky_margin"]
    return _fit_exposures(
        exps,
        tiny_config(steps),
        internal=internal,
        sky_half_extent=half,
        box_centre=(RA0, DEC0),
    )


@pytest.fixture(scope="module")
def sky_and_response():
    torch.set_num_threads(1)
    first = _fit_observations(_observations("A"), 10, TINY_INTERNAL)
    obs_b = _observations("B")
    second = _fit_response_to_sky(obs_b, tiny_config(10), first, internal=TINY_INTERNAL)
    return first, obs_b, second


def test_the_given_sky_does_not_move(sky_and_response):
    first, _, second = sky_and_response
    a, b = first.operator.sky, second.operator.sky
    for name in ("pos", "lw", "ang", "lc"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    cfg = second.operator.cfg
    assert (cfg.freeze_sky, cfg.pedestal_gauge, cfg.blur_floor) == (1, 0, 0.0)
    assert second.instruments == ("WFC3_IR",) and first.instruments == ("NIRCAM",)
    losses = [row[2] for row in second.report["loss_log"]]
    assert losses and all(math.isfinite(v) for v in losses)


def test_the_response_is_fitted_and_keeps_its_own_flux_scale(sky_and_response):
    _, _, second = sky_and_response
    op = second.operator
    with torch.no_grad():
        P = op.prepare()
    assert (
        "dil" not in P
    )  # the common-blur rule is off: the kernel is identified by the sky
    assert float(P["m"].abs().max()) == 0.0  # no mean is removed from the throughput
    assert float(op.bkg[op.ref_eids].abs().detach().sum()) > 0
    assert (
        float(op.affine[op.ref_eids, 4:6].abs().detach().sum()) > 0
    )  # translations moved and were not re-centred to zero mean


def test_a_response_only_fit_saves_loads_and_predicts(sky_and_response, tmp_path):
    _, obs_b, second = sky_and_response
    held = next(o for o in obs_b if o.header["TSSPLIT"] == "held")
    p0 = predict_exposure(second, held)
    again = SkyFit.load(second.save(tmp_path / "fit"))
    p1 = predict_exposure(again, held)
    assert torch.isfinite(p0.model).any()
    assert torch.allclose(p0.model, p1.model, equal_nan=True, rtol=1e-5, atol=1e-6)
    with pytest.raises(NotImplementedError, match="response-only"):
        again.product("all", observations=obs_b, resolution=0.3)


def test_a_sky_on_another_grid_is_refused(sky_and_response):
    first, obs_b, _ = sky_and_response
    cfg = dataclasses.replace(tiny_config(4), item_count=200)
    with pytest.raises(ValueError, match="items"):
        _fit_response_to_sky(obs_b, cfg, first, internal=TINY_INTERNAL)


def test_exposures_far_from_the_given_sky_are_found(sky_and_response):
    """Every exposure of the second instrument starts 0.24 arcsec off in X and -0.12 in Y: the cross-correlation with the given sky finds it."""
    first, _, _ = sky_and_response
    settings = {**_INTERNAL_SETTINGS, **TINY_INTERNAL}
    exps, box_half = observations_to_exposures(
        _observations("B"), n_lambda=settings["n_lambda"]
    )
    moved = [dataclasses.replace(e, X=e.X + 0.24, Y=e.Y - 0.12) for e in exps]
    logs = []
    fit = _fit_exposures(
        moved,
        tiny_config(2),
        internal={**TINY_INTERNAL, "coarse_reg": "xcorr", "coarse_reg_radius": 0.6},
        sky_half_extent=box_half - settings["data_margin"] + settings["sky_margin"],
        box_centre=(RA0, DEC0),
        log=logs.append,
        sky_from=first,
    )
    rec = fit.report["registration_prepass"]["coarse"]
    assert rec["to_given_sky"]
    found = [r for r in rec["exposures"].values() if r["ok"]]
    assert len(found) >= len(moved) - 1, "\n".join(logs[-12:])
    # true position = header position + t. Within one detector pixel (0.12 arcsec) is what the step is for: each exposure also has
    # its own offset of 0.03 arcsec rms, and the gradient pre-pass refines from there.
    for r in found:
        assert abs(r["tX"] + 0.24) < 0.1 and abs(r["tY"] - 0.12) < 0.1, r


def test_a_known_shift_replaces_the_search(sky_and_response):
    """Exposures whose header is 0.24 and -0.12 arcsec off, given that offset as a known shift and no search: the response-only fit lands
    where it lands for exposures that were never moved."""
    first, _, second = sky_and_response
    settings = {**_INTERNAL_SETTINGS, **TINY_INTERNAL}
    exps, box_half = observations_to_exposures(
        _observations("B"), n_lambda=settings["n_lambda"]
    )
    moved = [
        dataclasses.replace(e, X=e.X + 0.24, Y=e.Y - 0.12, shift0=(-0.24, 0.12))
        for e in exps
    ]
    fit = _fit_exposures(
        moved,
        tiny_config(10),
        internal=TINY_INTERNAL,
        sky_half_extent=box_half - settings["data_margin"] + settings["sky_margin"],
        box_centre=(RA0, DEC0),
        sky_from=first,
    )
    for name, t in second.exposure_terms.items():
        a, b = t["affine"], fit.exposure_terms[name]["affine"]
        assert max(abs(x - y) for x, y in zip(a[4:6], b[4:6])) < 2e-3, (name, a, b)
