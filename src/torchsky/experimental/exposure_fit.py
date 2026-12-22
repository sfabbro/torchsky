"""Experiments on the exposure fit, under test on real data (not public API).

Everything here is an experiment. Names, signatures and behaviour may change or disappear without a deprecation period, and nothing in this
module is re-exported from :mod:`torchsky.map.exposure_fit`. A function is promoted to the public API only after the tests named in its
docstring have been run on real data and their outcome has been recorded in ``docs/models/exposure_fit.md``.

Contents:

* :func:`fit_response_to_sky`: fit only the response of some exposures against the sky of an earlier fit (cross-instrument test).
* :func:`fit_sky_with_kernel_start`: :func:`fit_sky` with the kernel of some filters started from images of a point source.
* :func:`compress_items`: replace the description of every item by its reconstruction from a few latent numbers.
* :func:`response_summary`: read the learned response of a fit as plain numbers.
* :func:`internal_settings`: change the private settings of the fit for the current process.

No function here opens a file.
"""

from __future__ import annotations

import contextlib
import math
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

import torch

from ..map.exposure_fit import _config, _skyfit
from ..map.exposure_fit._skyfit import (
    SkyFit,
    _fit_response_to_sky,
    _fit_sky_with_kernel_start,
)

if TYPE_CHECKING:
    from ..map.field.types import FieldObservation
    from ..map.exposure_fit._config import SkyFitConfig

__all__ = [
    "compress_items",
    "fit_response_to_sky",
    "fit_sky_with_kernel_start",
    "internal_settings",
    "response_summary",
]


def fit_response_to_sky(
    observations: "Sequence[FieldObservation]",
    config: "SkyFitConfig",
    sky_fit: SkyFit,
    *,
    internal: Mapping | None = None,
    log: Callable[[str], None] | None = None,
) -> SkyFit:
    """Fit only the response to exposures, against the sky of an earlier fit, which is copied and held fixed (the cross-instrument test).

    What is fitted: the kernel and the throughput of every (instrument, filter) of ``observations``, the noise terms, and each exposure's own
    terms (affine, background, gain, kernel code, stripes). What is not: the items of ``sky_fit`` (positions, shapes, spectra).

    A given sky fixes what a joint fit fixes by convention, so those conventions are switched off here: the throughput keeps its mean (the
    learned mean log-throughput of a filter is then the flux-scale offset between the sky and that filter's data), translations are not
    re-centred, the background constants are free, and the common-blur rule is off (the kernel is identified by the sky).

    This calls the private ``_skyfit._fit_response_to_sky``; the result is the same.

    Args:
        observations: as for :func:`fit_sky`, cut for the same sky box as the earlier fit.
        config: the earlier fit's configuration with the budget, the seed and the device changed as wanted; the sky geometry must be unchanged.
        sky_fit: the fit whose sky is used.
        internal: overrides of private settings (for example ``{"coarse_reg": "xcorr"}`` when the exposures start far from the sky).
        log: receives one line of text at a time.

    Returns:
        A :class:`SkyFit` that holds a copy of the given sky and the fitted response. It cannot give a sky product.

    Raises:
        ValueError: the sky box, the sky geometry or the spectral domain differ from the earlier fit's.

    Approximation, stated: wavelengths that the earlier fit's exposures did not cover are read from spectral coefficients that no data
    constrained; a filter there is an extrapolation, and nothing here detects it.

    Promotion to the public API waits for ``tests/test_exposure_fit_response_only.py`` and a cross-instrument run on real exposures of
    two instruments.
    """
    return _fit_response_to_sky(
        observations, config, sky_fit, internal=internal, log=log
    )


def fit_sky_with_kernel_start(
    observations: "Sequence[FieldObservation]",
    config: "SkyFitConfig",
    kernel_start: Mapping,
    *,
    internal: Mapping | None = None,
    log: Callable[[str], None] | None = None,
    checkpoint: "str | os.PathLike | None" = None,
) -> SkyFit:
    """:func:`fit_sky` with the kernel of some filters started from given images of a point source.

    The stamp is a start only: the kernel is as free afterwards as in :func:`fit_sky`, and every convention on it is unchanged.

    This calls the private ``_skyfit._fit_sky_with_kernel_start``; the result is the same.

    Args:
        observations, config, log, checkpoint: as for :func:`fit_sky`.
        kernel_start: ``{(instrument name, filter name): (stamp, pitch)}``. ``stamp`` is a positive square image of a point source in the
            detector frame (first axis along detector rows), centred on the array and including the pixel response; ``pitch`` is its
            sampling in detector pixels (0.25 for an image oversampled four times). Filters without an entry start from the generic
            profile.
        internal: overrides of private settings; the stamp is fitted by the kernel field in ``warm_kernel_steps`` steps, and a detailed
            stamp needs more of them than the generic profile does.

    Returns:
        The fitted :class:`SkyFit`.

    Raises:
        ValueError: no exposure has an instrument and filter named in ``kernel_start``, or a stamp is not positive or not usable.

    Approximations, stated: one stamp per filter (no dependence on the detector, on the position or on the wavelength inside the filter);
    beyond the stamp the generic profile is used, joined in level on the circle where the stamp ends.

    Promotion to the public API waits for ``tests/test_exposure_fit_kernel_start.py`` and a fit on real exposures with published point-source
    images, compared with the same fit started from the generic profile.
    """
    return _fit_sky_with_kernel_start(
        observations,
        config,
        kernel_start,
        internal=internal,
        log=log,
        checkpoint=checkpoint,
    )


@torch.no_grad()
def compress_items(
    sky: Any,
    Phi_band: torch.Tensor,
    kind: str,
    d: int,
    seed: int,
    log: Callable[[str], None] | None = None,
) -> tuple[dict, torch.Tensor]:
    """Replace every item's intrinsic description by its reconstruction from ``d`` latent numbers, in place.

    The description of an item is its spectrum shape (its ``K`` log coefficients minus their mean) and, for ``"aeshape"``, its two log widths.
    The item's total coefficient sum (the log of the sum is its amplitude) is kept exactly. Items are weighted by their coefficient sums, so
    bright items count more. The sky is changed in place and its caches are cleared; copy ``sky.lc`` and ``sky.lw`` first to restore them.

    Args:
        sky: the item sky of a fit (``SkyFit.operator.sky``), with ``lc`` and ``lw`` parameters of shape ``(1, n, K)`` and ``(1, n, 2)``.
        Phi_band: spectral response of every band to the ``K`` coefficients, shape ``(n_bands, K)`` (``SkyFit.operator.Phi_band``).
        kind: ``"pca"``, the shape projected on the ``d`` flux-weighted principal directions (the widths are kept); ``"ae"``, the same vector
            through a learned non-linear bottleneck of ``d`` numbers (two small networks trained here on the items; the widths are kept);
            ``"aeshape"``, the shape and the two log widths together through such a bottleneck.
        d: number of latent numbers per item.
        seed: seed of the bottleneck networks' start and of their training samples (``seed + 77``); with a fixed seed on the same device
            the result is reproducible. It also sets the global generator of torch through ``torch.manual_seed``, for ``"ae"`` and
            ``"aeshape"`` only.
        log: receives one line of text.

    Returns:
        ``(record, latents)``. ``record`` is a JSON-safe dict: ``kind``, ``d``, ``dims_compressed``, ``unexplained_weighted_variance``
        (flux-weighted variance left, as a fraction of the total), ``rms_log_band_flux_error`` (flux-weighted rms error of the items' log band
        fluxes, one per band) and ``numbers_per_item``. ``latents`` is a float32 CPU tensor of shape ``(n, d)``.

    Raises:
        ValueError: ``kind`` is not one of the three above, or ``d`` is not between 1 and the number of numbers described per item.

    Approximations, stated: nothing is refitted after the compression, so what a prediction from the compressed sky gives is a lower bound on
    what a fit made with the bottleneck in place would reach; the networks are trained for a fixed 4000 steps without validation.

    Promotion to the public API waits for a comparison on real held-out exposures of ``"pca"`` at several ``d`` against the uncompressed
    sky, and for a decision on whether the networks belong in the library at all.
    """
    if kind not in ("pca", "ae", "aeshape"):
        raise ValueError(f"kind must be 'pca', 'ae' or 'aeshape', not {kind!r}")
    if getattr(sky, "latent_d", 0):
        raise ValueError(
            "this sky already decodes its spectra from latents (item_latents): there are no free coefficients to compress"
        )
    lc = sky.lc.data[0].double()
    n, K = lc.shape
    amp = torch.logsumexp(lc, 1)  # log of the coefficient sum: kept exactly
    x_spec = lc - lc.mean(1, keepdim=True)
    lw = sky.lw.data[0].double()
    wid = 0.5 * torch.log(
        sky.floor**2 + torch.exp(2 * lw.clamp(max=float(math.log(sky.max_width))))
    )  # log widths (n, 2)
    x = torch.cat([x_spec, wid], 1) if kind == "aeshape" else x_spec
    if not 1 <= d <= x.shape[1]:
        raise ValueError(f"d must be between 1 and {x.shape[1]}, not {d}")
    w = torch.exp(amp - amp.max())
    w = w / w.sum()
    mean = (w[:, None] * x).sum(0)
    xc = x - mean
    var = (w[:, None] * xc**2).sum(0)
    if kind == "pca":
        C = (w[:, None] * xc).T @ xc
        ev, V = torch.linalg.eigh(C)
        V = V[:, -d:]
        z = xc @ V
        rec = mean + z @ V.T
    else:
        g = torch.Generator(device="cpu").manual_seed(seed + 77)
        sd = var.sqrt().clamp(min=1e-6)
        xs = (xc / sd).float()
        D = x.shape[1]

        def net(i, o):
            return torch.nn.Sequential(
                torch.nn.Linear(i, 64),
                torch.nn.SiLU(),
                torch.nn.Linear(64, 64),
                torch.nn.SiLU(),
                torch.nn.Linear(64, o),
            )

        torch.manual_seed(seed + 77)
        enc, dec = net(D, d).to(xs.device), net(d, D).to(xs.device)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
        wf = (w * n).float()
        with torch.enable_grad():
            for it in range(4000):
                idx = torch.randint(0, n, (8192,), generator=g).to(xs.device)
                loss = (wf[idx, None] * (dec(enc(xs[idx])) - xs[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        with torch.no_grad():
            z = enc(xs).double()
            rec = mean + dec(enc(xs)).double() * sd
    err = rec - x
    resid = float((w[:, None] * err**2).sum() / var.sum())
    spec = rec[:, :K]
    new_lc = spec - torch.logsumexp(spec, 1, keepdim=True) + amp[:, None]
    f0, f1 = (
        torch.exp(lc) @ Phi_band.double().T,
        torch.exp(new_lc) @ Phi_band.double().T,
    )  # band fluxes of every item, before and after
    band_err = torch.sqrt((w[:, None] * (torch.log(f1 / f0)) ** 2).sum(0)).tolist()
    sky.lc.data[0] = new_lc.to(sky.lc.dtype)
    if kind == "aeshape":
        wnew = torch.exp(rec[:, K:]).clamp(
            min=sky.floor * (1 + 1e-4), max=sky.max_width
        )
        sky.lw.data[0] = (0.5 * torch.log(wnew**2 - sky.floor**2)).to(sky.lw.dtype)
    sky._mut += 1
    sky._cache = None
    if hasattr(sky, "_cache_split"):
        sky._cache_split = None
    r = {
        "kind": kind,
        "d": d,
        "dims_compressed": int(x.shape[1]),
        "unexplained_weighted_variance": resid,
        "rms_log_band_flux_error": [round(v, 5) for v in band_err],
        "numbers_per_item": 4 + d + (0 if kind == "aeshape" else 2),
    }
    if log is not None:
        log(
            f"latents {kind}:{d}: {x.shape[1]} numbers per item replaced by {d}; unexplained flux-weighted variance {resid:.4f}; flux-weighted rms error of "
            f"the items' log band fluxes {['%.3f' % v for v in band_err]}; an item now costs {r['numbers_per_item']} numbers instead of {5 + K}"
        )
    return r, z.float().cpu()


def response_summary(fit: SkyFit) -> dict[str, dict[str, float]]:
    """Read the learned response of a fit as plain numbers, one entry per ``"INSTRUMENT/FILTER"`` that has exposures.

    Each entry holds:

    * ``mean_log_throughput``: the mean of the log of the learned throughput over the published curve, weighted by the reference
      transmission of the filter (zero when the learned curve equals the published one);
    * ``flux_factor``: ``exp(mean_log_throughput)``;
    * ``kernel_r50_arcsec``: the radius that holds half of the light of the learned kernel inside 0.5 arcsec;
    * ``kernel_core_rms_arcsec``: the rms radius per axis of the kernel inside 0.15 arcsec.

    Args:
        fit: a fitted or loaded :class:`SkyFit`.

    Returns:
        ``{"INSTRUMENT/FILTER": {...}}``. A pair of an instrument and a filter without exposure is left out.

    Approximation, stated: the widths are read from the filter's kernel averaged over its band (the stamp the response gives at a pitch of
    5 mas), not from the per-exposure kernel codes.

    Promotion to the public API waits for a decision on whether the numbers belong to ``SkyFit`` itself.
    """
    out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        op = fit.operator
        Q = op.fset.Q
        for ins in fit.instruments:
            for f, band in enumerate(op.fset.names):
                try:
                    lam, curve = fit.response.throughput(ins, band)
                    st = fit.response.kernel(
                        ins, band, pitch_arcsec=0.005, half_size_arcsec=0.5
                    )
                except ValueError:
                    continue  # this instrument has no exposure of this band
                T = op.T_ref[f, f * Q : (f + 1) * Q].float().cpu()
                ok = T > 0
                mlg = float((T[ok] * torch.log(curve[ok] / T[ok])).sum() / T[ok].sum())
                k = st.stamp.double().clamp(min=0)
                n = k.shape[0]
                g = (torch.arange(n, dtype=torch.float64) - n // 2) * st.pitch_arcsec
                rr = torch.sqrt(g[:, None] ** 2 + g[None] ** 2)
                order = torch.argsort(rr.flatten())
                cum = torch.cumsum(k.flatten()[order], 0)
                inside = cum[rr.flatten()[order] <= 0.5][-1]
                r50 = float(rr.flatten()[order][torch.searchsorted(cum, 0.5 * inside)])
                core = rr <= 0.15
                rms = float(
                    torch.sqrt((k[core] * rr[core] ** 2).sum() / k[core].sum() / 2)
                )
                out[f"{ins}/{band}"] = {
                    "mean_log_throughput": mlg,
                    "flux_factor": math.exp(mlg),
                    "kernel_r50_arcsec": r50,
                    "kernel_core_rms_arcsec": rms,
                }
    return out


@contextlib.contextmanager
def internal_settings(overrides: Mapping[str, Any] | None) -> Iterator[None]:
    """Replace single entries of the private settings of the fit for the current process, and restore them on exit.

    The private settings (``_config._INTERNAL_SETTINGS``) are read by the fit through two modules, which this changes together. It is a
    process-wide change, not a per-call one: do not use it while another thread runs a fit. ``internal=`` of the functions above overrides
    single entries for one call only.

    Args:
        overrides: ``{name: value}``; ``None`` or empty changes nothing.

    Raises:
        ValueError: a name is not a private setting. Nothing is changed in that case.

    Promotion to the public API is not planned: the private settings are meant to become public options or disappear.
    """
    overrides = dict(overrides or {})
    previous = _config._INTERNAL_SETTINGS
    for key in overrides:
        if key not in previous:
            raise ValueError(f"unknown private setting {key!r}")
    patched = MappingProxyType({**previous, **overrides})
    previous_in_fit_module = _skyfit._INTERNAL_SETTINGS
    _config._INTERNAL_SETTINGS = patched
    _skyfit._INTERNAL_SETTINGS = patched
    try:
        yield
    finally:
        _config._INTERNAL_SETTINGS = previous
        _skyfit._INTERNAL_SETTINGS = previous_in_fit_module
