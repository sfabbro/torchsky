"""The population fit of `learned_rest_frame` (grid sweep, polish, redshift profiles, cross-fitted anchors) on
per-atom spectral normal equations (`spectral_normal_eq`), so it runs on a whole field (One Sky v7 track A at
the NEP deep field; ROADMAP_AND_HANDOFF.md 5.15).

Same likelihood, same moves, same priors as the dense code; what changes is the bookkeeping:

  * an atom's spectrum enters only through x_n = sum_k w_nk s_nk (on the grid slice the data see), and the
    likelihood through the banded quadratic form chi2(x);
  * a grid sweep updates a whole colour of atoms (atoms sharing no blend block) at once: their conditional
    problems are independent, so this is Gauss-Seidel by colour (one colour, every atom at once, when no
    fitted atoms are blended);
  * the spectra of all atoms are evaluated in chunks under activation checkpointing in the polish, so memory
    is O(N K L) whatever the template model's intermediate size.

Every function needs `ref_rest` (the rest grid of the attenuation-curve normalisation): without it
`normalized_observed_spectra` takes its range from the batch's redshifts, and an atom's spectrum would depend
on which atoms share its chunk.
"""

from __future__ import annotations

import copy
import itertools
import math
from typing import Any

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from learned_rest_frame import (
    LearnedRestFrameSpectra,
    PopulationFitConfig,
    ShiftGauge,
    _grid_bandpass,
    batched_nnls_quadratic,
)
from pair_system import PairSystem, pair_responses
from spectral_normal_eq import SpectralNormalEq


def _need_ref(ref_rest: torch.Tensor | None) -> torch.Tensor:
    if ref_rest is None:
        raise ValueError(
            "give ref_rest: without it an atom's spectrum depends on the other atoms of its batch"
        )
    return ref_rest


def spectra(
    model: Any,
    z: torch.Tensor,
    tau: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    l0: int = 0,
    L: int | None = None,
    chunk: int = 256,
    ckpt: bool = False,
) -> torch.Tensor:
    """(N, K, L) unit-normalised observed spectra s_nk on the grid slice [l0, l0 + L), atom chunk by chunk
    (`ckpt`: recompute each chunk in the backward pass instead of keeping its intermediates)."""
    ref = _need_ref(ref_rest)
    bp = _grid_bandpass(ln_lam, d_ln_lam)
    L = int(ln_lam.numel()) - l0 if L is None else L

    def one(zc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        s, _ = model.normalized_observed_spectra(
            bp, zc, tau_atom=tc, ref_rest_ln_grid=ref
        )
        return s[..., l0 : l0 + L]

    out = []
    for i in range(0, int(z.numel()), chunk):
        zc, tc = z[i : i + chunk], tau[i : i + chunk]
        if ckpt and torch.is_grad_enabled():
            out.append(checkpoint(one, zc, tc, use_reentrant=False))
        else:
            out.append(one(zc, tc))
    if not out:
        return torch.zeros((0, model.K, L), dtype=ln_lam.dtype, device=ln_lam.device)
    return torch.cat(out)


def _grid_points(
    z_grid: np.ndarray, tau_grid: np.ndarray, dt: torch.dtype, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    zz, tt = np.meshgrid(
        np.asarray(z_grid, np.float64), np.asarray(tau_grid, np.float64), indexing="ij"
    )
    return (
        torch.as_tensor(zz.ravel(), dtype=dt, device=dev),
        torch.as_tensor(tt.ravel(), dtype=dt, device=dev),
    )


def _cond_quadratic(
    sne: SpectralNormalEq,
    atoms: torch.Tensor,
    h: torch.Tensor,
    cand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact conditional optimum of each atom over its candidate spectra x (G) x (w >= 0) of
    q(x) = x^T M_nn x + 2 x . h_n: returns (w (n, G, K), q (n, G)). `cand` (G, K, L) shared, or (n, G, K, L)."""
    Md = sne.dense_blocks(atoms)  # (n, L, L)
    if cand.dim() == 3:
        T = torch.einsum("gkl,nlm->ngkm", cand, Md)
        Q = torch.einsum("ngkm,gjm->ngkj", T, cand)
        b = -torch.einsum("gkl,nl->ngk", cand, h)
    else:
        T = torch.einsum("ngkl,nlm->ngkm", cand, Md)
        Q = torch.einsum("ngkm,ngjm->ngkj", T, cand)
        b = -torch.einsum("ngkl,nl->ngk", cand, h)
    n, G, K = b.shape
    w, q = batched_nnls_quadratic(Q.reshape(n * G, K, K), b.reshape(n * G, K))
    return w.reshape(n, G, K), q.reshape(n, G)


def _latent_groups(use: torch.Tensor | None, n: int, K: int, dev: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:  # fmt: skip
    """[(atoms as an (N,) mask, the latents they may use)] from `use` (N, K) bool; None: every atom, every latent."""
    if use is None:
        return [(torch.ones(n, dtype=torch.bool, device=dev), torch.arange(K, device=dev))]  # fmt: skip
    use = use.to(dev)
    if use.shape != (n, K) or use.dtype != torch.bool or not bool(use.any(1).all()):
        raise ValueError("use must be (atoms, latents) bool with a latent for every atom")  # fmt: skip
    rows, which = torch.unique(use, dim=0, return_inverse=True)
    return [(which == i, torch.nonzero(r).flatten()) for i, r in enumerate(rows)]


def _batch_size(G: int, K: int, L: int, budget: int) -> int:
    return max(1, budget // max(G * K * L + L * L, 1))


def _anchored_candidates(
    model: Any, za: torch.Tensor, tu: torch.Tensor, kw: dict[str, Any], l0: int, L: int
) -> torch.Tensor:
    """(n, T, K, L): each anchored atom's spectra at its own redshift and every tau of the grid."""
    n, T = za.numel(), tu.numel()
    s = spectra(model, za.repeat_interleave(T), tu.repeat(n), l0=l0, L=L, **kw)
    return s.reshape(n, T, s.shape[1], L)


def sweep(
    model: Any,
    sne: SpectralNormalEq,
    z: torch.Tensor,
    tau: torch.Tensor,
    w: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    anchors: dict[int, float] | None = None,
    rng: np.random.Generator | None = None,
    colours: list[np.ndarray] | None = None,
    use: torch.Tensor | None = None,
    budget: int = 1 << 26,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """One Gauss-Seidel pass by colour: every atom moves to the exact conditional optimum over the (z, tau)
    grid x (w >= 0) when that strictly lowers chi2 (`learned_rest_frame.grid_sweep`). Anchored atoms keep
    their redshift and search tau. `use` (N, K) bool: the latents each atom may use (None: all). Returns (z, tau,
    w, number of atoms that moved)."""
    anchors = anchors or {}
    dev, dt = sne.v.device, sne.v.dtype
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest)
    l0, L, K = sne.l0, sne.L, model.K
    z, tau, w = z.clone(), tau.clone(), w.clone()
    zg, tg = _grid_points(z_grid, tau_grid, dt, dev)
    tu = torch.as_tensor(np.asarray(tau_grid, np.float64), dtype=dt, device=dev)
    is_anchor = torch.zeros(sne.n_atoms, dtype=torch.bool, device=dev)
    za_all = torch.zeros(sne.n_atoms, dtype=dt, device=dev)
    for n, v in anchors.items():
        is_anchor[int(n)] = True
        za_all[int(n)] = float(v)
    cols = colours if colours is not None else sne.colours()
    if rng is not None:
        cols = [cols[i] for i in rng.permutation(len(cols))]
    groups = _latent_groups(use, sne.n_atoms, K, dev)
    moved = 0
    with torch.no_grad():
        s_grid = spectra(model, zg, tg, l0=l0, L=L, **kw)  # (G, K, L)
        s = spectra(model, z, tau, l0=l0, L=L, **kw)
        x = torch.einsum("nk,nkl->nl", w, s)
        for col in cols:
            col_t = torch.as_tensor(col, dtype=torch.int64, device=dev)
            Mx, Dx = sne.matvec(x), sne.diag_matvec(x)
            h_all = Mx - Dx - sne.v
            for anchored, (mine, ks) in itertools.product((False, True), groups):
                sel = col_t[(is_anchor[col_t] == anchored) & mine[col_t]]
                if sel.numel() == 0:
                    continue
                G = tu.numel() if anchored else zg.numel()
                nb = _batch_size(G, K, L, budget)
                for i in range(0, sel.numel(), nb):
                    a = sel[i : i + nb]
                    h = h_all[a]
                    if anchored:
                        cand = _anchored_candidates(model, za_all[a], tu, kw, l0, L)
                    else:
                        cand = s_grid
                    wg, qg = _cond_quadratic(sne, a, h, cand[..., ks, :])
                    qc = (x[a] * (Dx[a] + 2.0 * h)).sum(1)
                    gi = qg.argmin(1)
                    ar = torch.arange(a.numel(), device=dev)
                    qb = qg[ar, gi]
                    better = qb < qc - 1e-9 * torch.clamp(qc.abs(), min=1.0)
                    if not bool(better.any()):
                        continue
                    ab, gb = a[better], gi[better]
                    if anchored:
                        z[ab] = za_all[ab]
                        tau[ab] = tu[gb]
                        s[ab] = cand[ar[better], gb]
                    else:
                        z[ab] = zg[gb]
                        tau[ab] = tg[gb]
                        s[ab] = s_grid[gb]
                    w[ab] = torch.zeros_like(w[ab]).index_copy(1, ks, wg[ar[better], gb])  # fmt: skip
                    x[ab] = torch.einsum("nk,nkl->nl", w[ab], s[ab])
                    moved += int(better.sum())
    return z, tau, w, moved


def flux_scale(sne: SpectralNormalEq, s: torch.Tensor, use: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    """sigma_n of `learned_rest_frame.flux_scale`: sum over the atom's pairs of G_pp (t_p . sbar_n)^2 =
    sbar_n^T M_nn sbar_n, sbar_n the mean of its K spectra (of those in `use`)."""
    if use is None:
        sbar = s.mean(1)
    else:
        u = use.to(s.device, s.dtype)
        sbar = torch.einsum("nk,nkl->nl", u / u.sum(1, keepdim=True), s)
    info = (sbar * sne.diag_matvec(sbar)).sum(1)
    return info.clamp(min=1e-300).rsqrt()


def polish(
    model: Any,
    sne: SpectralNormalEq,
    z: torch.Tensor,
    tau: torch.Tensor,
    w: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    cfg: PopulationFitConfig,
    learn_templates: bool,
    gauge: ShiftGauge | None,
    anchors: dict[int, float] | None = None,
    anchors_only: bool = False,
    use: torch.Tensor | None = None,
    chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """`learned_rest_frame.polish` on the spectral normal equations: projected Adam on (templates, z, tau, w)
    of chi2 / n_rows + roughness + gauge penalty, cosine-decayed rates, best state kept. `use` as in `sweep`."""
    anchors = anchors or {}
    dev = z.device
    kw = dict(
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        ref_rest=ref_rest,
        l0=sne.l0,
        L=sne.L,
        chunk=chunk,
    )
    lo, hi = cfg.z_bounds
    fixed = torch.zeros_like(z, dtype=torch.bool)
    for n in anchors:
        fixed[int(n)] = True
    z0 = z.clone()
    if bool(fixed.any()):
        idx = torch.nonzero(fixed).flatten()
        z0[idx] = torch.as_tensor(
            [float(anchors[int(n)]) for n in idx.tolist()], dtype=z.dtype, device=dev
        )
    with torch.no_grad():
        s0 = spectra(model, z0, tau, **kw)
        scale = torch.maximum(w.sum(1), flux_scale(sne, s0, use))[:, None]
    zp = torch.nn.Parameter(z0.clamp(lo, hi))
    tp = torch.nn.Parameter(tau.clone().clamp(min=0.0, max=cfg.tau_max))
    wp = torch.nn.Parameter((w / scale).clamp(min=0.0))
    barred = None if use is None else ~use.to(dev)
    if barred is not None and bool((wp[barred] != 0).any()):
        raise ValueError("an atom starts with weight on a latent it may not use")
    groups: list[dict[str, Any]] = [{"params": [zp, tp, wp], "lr": cfg.lr_atoms}]
    learn = learn_templates and isinstance(model, LearnedRestFrameSpectra)
    if learn:
        groups.append({"params": model.template_parameters(), "lr": cfg.lr_template})
    opt = torch.optim.Adam(groups)
    split = learn and anchors_only and bool(fixed.any()) and not bool(fixed.all())
    if split:
        idx_a = torch.nonzero(fixed).flatten()
        idx_f = torch.nonzero(~fixed).flatten()
        inv = torch.argsort(torch.cat([idx_a, idx_f]))
        frozen = copy.deepcopy(model).requires_grad_(False)
    n_rows = float(sne.n_rows)
    rec: dict[str, float] = {}
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda k: 0.1 + 0.45 * (1.0 + math.cos(math.pi * k / max(cfg.polish_steps, 1))),
    )

    def observed() -> torch.Tensor:
        if not split:
            s = spectra(model, zp, tp, ckpt=True, **kw)
        else:
            with torch.no_grad():
                for pf, pm in zip(frozen.parameters(), model.parameters()):
                    pf.copy_(pm)
            s_a = spectra(model, zp[idx_a], tp[idx_a], ckpt=True, **kw)
            s_f = spectra(frozen, zp[idx_f], tp[idx_f], ckpt=True, **kw)
            s = torch.cat([s_a, s_f])[inv]
        return torch.einsum("nk,nkl->nl", wp * scale, s)

    def objective() -> tuple[torch.Tensor, torch.Tensor]:
        chi2 = sne.chi2(observed())
        loss = chi2 / n_rows
        if learn:
            loss = loss + cfg.roughness * model.roughness()
            if gauge is not None and cfg.gauge > 0:
                loss = loss + cfg.gauge * gauge.penalty(model)
        return loss, chi2

    best: dict[str, Any] = {"loss": math.inf}

    def snapshot(loss: float) -> None:
        if loss < best["loss"]:
            best["loss"] = loss
            best["atoms"] = (
                zp.detach().clone(),
                tp.detach().clone(),
                wp.detach().clone(),
            )
            best["model"] = (
                {k: v.detach().clone() for k, v in model.state_dict().items()}
                if learn
                else None
            )

    for step in range(cfg.polish_steps):
        opt.zero_grad()
        loss, chi2 = objective()
        snapshot(float(loss.detach()))
        loss.backward()
        if bool(fixed.any()):
            zp.grad[fixed] = 0.0
        if barred is not None:
            wp.grad[barred] = 0.0
        opt.step()
        sched.step()
        with torch.no_grad():
            zp.clamp_(lo, hi)
            zp[fixed] = z0[fixed]
            tp.clamp_(min=0.0, max=cfg.tau_max)
            wp.clamp_(min=0.0)
        if step == 0:
            rec["chi2_start"] = float(chi2.detach())
            rec["objective_start"] = float(loss.detach())
    with torch.no_grad():
        snapshot(float(objective()[0]))
        zb, tb, wb = best["atoms"]
        zp.copy_(zb)
        tp.copy_(tb)
        wp.copy_(wb)
        if best["model"] is not None:
            model.load_state_dict(best["model"])
        loss_end, chi2_end = objective()
        rec["objective_end"] = float(loss_end)
        rec["chi2_end"] = float(chi2_end)
        rec["objective_best"] = best["loss"]
    return zp.detach().clone(), tp.detach().clone(), (wp * scale).detach().clone(), rec


def chi2_total(
    model: Any,
    sne: SpectralNormalEq,
    z: torch.Tensor,
    tau: torch.Tensor,
    w: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> float:
    """The whitened chi2 summed over the system's rows."""
    with torch.no_grad():
        s = spectra(
            model,
            z,
            tau,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
            l0=sne.l0,
            L=sne.L,
        )
        return float(sne.chi2(torch.einsum("nk,nkl->nl", w, s)))


def pair_chi2(
    model: Any,
    system: PairSystem,
    z: torch.Tensor,
    tau: torch.Tensor,
    w: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> torch.Tensor:
    """(E,) per-exposure ||L f - y||^2 of a fit on a pair system (held-out scoring keeps the exposures apart;
    add `system.chi2_free` for the whitened chi2 of each exposure)."""
    with torch.no_grad():
        s = spectra(model, z, tau, ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest)
        S = pair_responses(s, ln_lam, d_ln_lam, system.atom, system.c, system.sig)
        return system.per_exposure_loss(system.fluxes(S, w))


def redshift_profiles(
    model: Any,
    sne: SpectralNormalEq,
    fit: dict[str, Any],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    levels: tuple[float, ...] = (0.025, 0.16, 0.5, 0.84, 0.975),
    include_fit_tau: bool = True,
    use: torch.Tensor | None = None,
    budget: int = 1 << 26,
) -> dict[str, np.ndarray]:
    """`learned_rest_frame.redshift_profiles`: each atom's chi2 over `z_grid` with its own (tau, w >= 0)
    profiled exactly and every other atom held at the fit; the fitted tau joins the tau grid when
    `include_fit_tau`; `use` as in `sweep`. Returns z_grid, dchi2 (N, Z), quantiles (N, levels) of the
    flat-prior posterior, and each atom's chi2 at the profile's best point and as fitted (chi2_best, chi2_fit), up to
    a constant of its own that no choice of `z_grid` or `use` changes."""
    dev, dt = sne.v.device, sne.v.dtype
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest)
    l0, L, K, N = sne.l0, sne.L, model.K, sne.n_atoms
    z_grid = np.asarray(z_grid, np.float64)
    tau_grid = np.asarray(tau_grid, np.float64)
    Z, T = z_grid.size, tau_grid.size
    zg, tg = _grid_points(z_grid, tau_grid, dt, dev)
    zt = torch.as_tensor(z_grid, dtype=dt, device=dev)
    dchi2, chi2_best = np.zeros((N, Z)), np.zeros(N)
    with torch.no_grad():
        s_grid = spectra(model, zg, tg, l0=l0, L=L, **kw)  # (Z*T, K, L), z-major
        s = spectra(model, fit["z"], fit["tau"], l0=l0, L=L, **kw)
        x = torch.einsum("nk,nkl->nl", fit["w"], s)
        Dx = sne.diag_matvec(x)
        h_all = sne.matvec(x) - Dx - sne.v
        chi2_fit = (x * (Dx + 2.0 * h_all)).sum(1).cpu().numpy()
        nb = _batch_size(Z * (T + 1), K, L, budget)
        for a, ks in (
            (part, ks)
            for mine, ks in _latent_groups(use, N, K, dev)
            for part in torch.nonzero(mine).flatten().split(nb)
        ):
            _, q = _cond_quadratic(sne, a, h_all[a], s_grid[:, ks])
            q = q.reshape(a.numel(), Z, T)
            if include_fit_tau:
                t_own = fit["tau"][a]
                s_own = spectra(
                    model,
                    zt.repeat(a.numel()),
                    t_own.repeat_interleave(Z),
                    l0=l0,
                    L=L,
                    **kw,
                )
                _, qo = _cond_quadratic(
                    sne, a, h_all[a], s_own.reshape(a.numel(), Z, K, L)[:, :, ks]
                )
                q = torch.cat([q, qo[:, :, None]], 2)
            qm = q.amin(2).cpu().numpy()
            dchi2[a.cpu().numpy()] = qm - qm.min(1, keepdims=True)
            chi2_best[a.cpu().numpy()] = qm.min(1)
    p = np.exp(-0.5 * dchi2)
    cdf = (np.cumsum(p, 1) - 0.5 * p) / p.sum(1, keepdims=True)
    quant = np.stack(
        [np.array([np.interp(lv, cdf[n], z_grid) for n in range(N)]) for lv in levels],
        1,
    )
    return {
        "z_grid": z_grid,
        "dchi2": dchi2,
        "quantiles": quant,
        "levels": np.array(levels),
        "chi2_best": chi2_best,
        "chi2_fit": chi2_fit,
    }


def conditional_cells(
    model: Any,
    sne: SpectralNormalEq,
    fit: dict[str, torch.Tensor],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    use: torch.Tensor | None = None,
    budget: int = 1 << 26,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every atom's chi2 (N, Z, T), up to a constant of its own, and best weights (N, Z, T, K) at each grid point of
    (z, tau) with every other atom held at the fit; the input of `population_prior`. `use` as in `sweep`."""
    dev, dt = sne.v.device, sne.v.dtype
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest, l0=sne.l0, L=sne.L)
    N, K = sne.n_atoms, model.K
    zg, tg = _grid_points(np.asarray(z_grid), np.asarray(tau_grid), dt, dev)
    shape = (len(z_grid), len(tau_grid))
    chi2 = torch.empty((N, zg.numel()), dtype=dt, device=dev)
    weights = torch.zeros((N, zg.numel(), K), dtype=torch.float32, device=dev)
    with torch.no_grad():
        s_grid = torch.cat([spectra(model, z, t, **kw) for z, t in zip(zg.split(256), tg.split(256))])  # fmt: skip
        x = torch.einsum("nk,nkl->nl", fit["w"], spectra(model, fit["z"], fit["tau"], **kw))  # fmt: skip
        h = sne.matvec(x) - sne.diag_matvec(x) - sne.v
        nb = _batch_size(zg.numel(), K, sne.L, budget)
        for mine, ks in _latent_groups(use, N, K, dev):
            for a in torch.nonzero(mine).flatten().split(nb):
                w, q = _cond_quadratic(sne, a, h[a], s_grid[:, ks])
                chi2[a] = q
                weights[a[:, None], :, ks[None]] = w.permute(0, 2, 1).to(weights.dtype)
    return chi2.reshape(N, *shape), weights.reshape(N, *shape, K)


def fit_population(
    model: Any,
    sne: SpectralNormalEq,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    cfg: PopulationFitConfig | None = None,
    anchors: dict[int, float] | None = None,
    init: dict[str, torch.Tensor] | None = None,
    start_sne: SpectralNormalEq | None = None,
    gauge_ref: Any = None,
    use: torch.Tensor | None = None,
    log=print,
) -> dict[str, Any]:
    """`learned_rest_frame.fit_population` on spectral normal equations: rounds of grid sweep + polish (the
    templates learn when `cfg.learn_templates` and the model is learnable), then a sweep + polish with the
    templates frozen. `cfg.start == 'deblended'` needs `start_sne` (`spectral_normal_eq.deblended_normal_eq`):
    every atom starts at its optimum with every neighbour free. The shift gauge is registered on
    `gauge_ref` (default: `model` as it starts), so a fit started from perturbed templates keeps the reference
    of the unperturbed ones. `use` (N, K) bool: the latents each atom may use, e.g. stars and galaxies apart."""
    cfg = cfg or PopulationFitConfig()
    dev, dt = sne.v.device, sne.v.dtype
    N, K = sne.n_atoms, model.K
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest)
    grid = dict(z_grid=cfg.z_grid, tau_grid=cfg.tau_grid, anchors=anchors, use=use)
    zero = (
        torch.zeros(N, dtype=dt, device=dev),
        torch.zeros(N, dtype=dt, device=dev),
        torch.zeros((N, K), dtype=dt, device=dev),
    )
    if init is not None:
        z, tau, w = (init[k].to(dev, dt).clone() for k in ("z", "tau", "w"))
    elif cfg.start == "deblended":
        if start_sne is None:
            raise ValueError(
                "start='deblended' needs start_sne (spectral_normal_eq.deblended_normal_eq)"
            )
        z, tau, w, _ = sweep(
            model, start_sne, *zero, colours=[np.arange(N)], **kw, **grid
        )
        if cfg.verbose:
            log(
                f"[population] deblended start: chi2 {chi2_total(model, sne, z, tau, w, **kw):.6g}"
            )
    elif cfg.start == "zero":
        z, tau, w = zero
    else:
        raise ValueError(f"start must be 'zero' or 'deblended', not {cfg.start!r}")
    learn = cfg.learn_templates and isinstance(model, LearnedRestFrameSpectra)
    gauge = (
        ShiftGauge.from_model(model if gauge_ref is None else gauge_ref)
        if (learn and cfg.gauge > 0)
        else None
    )
    rng = np.random.default_rng(cfg.seed)
    cols = sne.colours()
    hist: list[dict[str, Any]] = []
    for rd in range(cfg.rounds):
        z, tau, w, moved = sweep(
            model, sne, z, tau, w, rng=rng, colours=cols, **kw, **grid
        )
        chi_sweep = chi2_total(model, sne, z, tau, w, **kw)
        z, tau, w, prec = polish(
            model,
            sne,
            z,
            tau,
            w,
            cfg=cfg,
            learn_templates=learn,
            gauge=gauge,
            anchors=anchors,
            anchors_only=bool(anchors) and rd < cfg.anchor_warmup,
            use=use,
            **kw,
        )
        h = {"round": rd, "moved": moved, "chi2_after_sweep": chi_sweep, **prec}
        if learn:
            with torch.no_grad():
                h["roughness"] = float(model.roughness())
            if gauge is not None:
                h["shift_equivalent_ln"] = [
                    float(v) for v in gauge.shift_equivalent(model)
                ]
        hist.append(h)
        if cfg.verbose:
            log(
                f"[population] round {rd}: moved {moved}/{N}, chi2 sweep {chi_sweep:.6g} -> polish "
                f"{prec['chi2_end']:.6g}"
            )
    if cfg.final_sweep:
        z, tau, w, moved = sweep(
            model, sne, z, tau, w, rng=rng, colours=cols, **kw, **grid
        )
        z, tau, w, prec = polish(
            model,
            sne,
            z,
            tau,
            w,
            cfg=cfg,
            learn_templates=False,
            gauge=None,
            anchors=anchors,
            use=use,
            **kw,
        )
        hist.append({"round": "final", "moved": moved, **prec})
    return {
        "z": z,
        "tau": tau,
        "w": w,
        "chi2_train_total": chi2_total(model, sne, z, tau, w, **kw),
        "history": hist,
        "learned": learn,
    }


def cross_fit_anchored(
    make_model,
    sne: SpectralNormalEq,
    known_z: dict[int, float],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    cfg: PopulationFitConfig | None = None,
    n_folds: int = 2,
    seed: int = 0,
    start_sne: SpectralNormalEq | None = None,
    fixed_z: dict[int, float] | None = None,
    use: torch.Tensor | None = None,
    log=print,
) -> dict[str, Any]:
    """`learned_rest_frame.cross_fit_anchored`: fold f learns the templates with the spec-z of the other
    folds as anchors and reports the redshifts of fold f, which it never saw; atoms without a spec-z take the
    median over the fits. `fixed_z`: atoms held at a redshift in every fold and never scored (stars at 0)."""
    cfg = cfg or PopulationFitConfig()
    idx = np.array(sorted(known_z), dtype=np.int64)
    rng = np.random.default_rng(seed)
    fold_of = {
        int(i): int(f)
        for i, f in zip(rng.permutation(idx), itertools.cycle(range(n_folds)))
    }
    N = sne.n_atoms
    z_out = torch.full((N,), float("nan"), dtype=sne.v.dtype, device=sne.v.device)
    fits = []
    for f in range(n_folds):
        anchors = {
            int(i): float(known_z[int(i)]) for i in idx.tolist() if fold_of[int(i)] != f
        }
        anchors |= {int(i): float(v) for i, v in (fixed_z or {}).items()}
        model = make_model()
        log(
            f"[cross-fit] fold {f}: {len(anchors)} anchors, {sum(v == f for v in fold_of.values())} scored"
        )
        fit = fit_population(
            model,
            sne,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
            cfg=cfg,
            anchors=anchors,
            start_sne=start_sne,
            use=use,
            log=log,
        )
        fit["model"] = model
        fit["anchors"] = anchors
        fits.append(fit)
        for i, ff in fold_of.items():
            if ff == f:
                z_out[i] = fit["z"][i]
    unknown = torch.ones(N, dtype=torch.bool, device=z_out.device)
    unknown[torch.as_tensor(idx, device=z_out.device, dtype=torch.long)] = False
    if bool(unknown.any()):
        z_out[unknown] = torch.stack([ft["z"] for ft in fits]).median(0).values[unknown]
    return {"z": z_out, "fold_of": fold_of, "fits": fits}
