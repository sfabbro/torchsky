"""The per-atom spectral normal equations (spectral_normal_eq.py) and the population fit on them
(spectral_fit.py) against the dense code they replace at scale (learned_rest_frame.py)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import learned_rest_frame as lrf  # noqa: E402
import pair_system as ps  # noqa: E402
import spectral_fit as sf  # noqa: E402
import spectral_normal_eq as sn  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402
from spherex_joint_operator import ExposureNormalEq, make_shared_ln_lambda_grid  # noqa: E402

DT = torch.float64


def _dense_trans(ln_lam, d_ln, lam_um, bw_um):
    """`build_spherex_atom_lvf_trans`'s formula."""
    ln_c = torch.as_tensor(np.log(lam_um), dtype=DT)
    sig = torch.as_tensor((bw_um / lam_um) / 2.354820045, dtype=DT).clamp(min=1e-4)
    raw = torch.exp(-0.5 * ((ln_lam[None, :] - ln_c[:, None]) / sig[:, None]) ** 2)
    return raw / (raw * d_ln[None, :]).sum(-1, keepdim=True)


def _whiten_block(G, b):
    ev, U = np.linalg.eigh(0.5 * (G + G.T))
    ok = ev > 1e-12 * max(float(ev.max()), 1e-300)
    sq = np.sqrt(ev[ok])
    return sq[:, None] * U[:, ok].T, (U[:, ok].T @ b) / sq


def _field(seed, groups, E, *, snr=1.0, z_true=None):
    """Atoms in blend `groups` (lists of atom indices) seen by E SPHEREx exposures, fluxes from the frozen
    four-latent templates at known (z, w). Returns the dense eqs (one per exposure, every atom), the units of
    a pair system (one per group and exposure, whitened on their own: the same chi2) and the truth."""
    rng = np.random.default_rng(seed)
    ln_lam, d_ln = make_shared_ln_lambda_grid(
        lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=DT
    )
    ref = torch.linspace(math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=DT)
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref)
    model = make_smacs_four_latent_spectral_model()
    N = sum(len(g) for g in groups)
    z = torch.as_tensor(
        rng.uniform(0.05, 1.8, N) if z_true is None else z_true, dtype=DT
    )
    w = torch.as_tensor(
        rng.uniform(0.0, 1.0, (N, 4)) * (rng.uniform(size=(N, 4)) < 0.6) + 1e-3,
        dtype=DT,
    )
    w = w * torch.as_tensor(rng.uniform(300, 3000, N), dtype=DT)[:, None]
    with torch.no_grad():
        s = sf.spectra(model, z, torch.zeros(N, dtype=DT), **kw)
    eqs, lvf, units = [], [], []
    for e in range(E):
        lam = np.empty(N)
        # a blend sits at one place on the detector: nearly one LVF centre
        for g in groups:
            lam[g] = rng.uniform(0.75, 4.9) * (1.0 + 2e-3 * rng.normal(size=len(g)))
        R = np.where(lam > 3.8, rng.uniform(110, 130, N), rng.uniform(35, 42, N))
        bw = lam / R
        T = _dense_trans(ln_lam, d_ln, lam, bw)
        f = torch.einsum("nk,nkl,nl->n", w, s, T * d_ln).numpy()
        G = np.zeros((N, N))
        b = np.zeros(N)
        for g in groups:
            A = rng.uniform(0.0, 1.0, (25, len(g))) ** 3 / snr
            y = A @ f[g] + rng.normal(size=25)
            Gg, bg = A.T @ A, A.T @ y
            G[np.ix_(g, g)] += Gg
            b[g] += bg
            Lu, yu = _whiten_block(Gg, bg)
            units.append(
                {
                    "exp": e,
                    "atoms": np.asarray(g),
                    "L": Lu,
                    "y": yu,
                    "lam_um": lam[g],
                    "bw_um": bw[g],
                }
            )
        eq = ExposureNormalEq(
            name=f"e{e}",
            kind="spherex_lvf",
            G=G,
            b=b,
            trans_nl=T,
            L_factor=np.zeros((0, N)),
            y_target=np.zeros(0),
            chi2_free=1.0,
            dof_free=1,
            group="spherex_lvf",
            n_pix=25 * len(groups),
        )
        eqs.append(lrf._whiten(eq, G, b))
        lvf.append((lam, bw))
    pair = ps.build_pair_system(units, [eq.name for eq in eqs], N)
    dense = lrf.WhitenedSystem.from_normal_eqs(eqs, d_ln)
    return dict(
        dense=dense, pair=pair, eqs=eqs, lvf=lvf, model=model, kw=kw, z=z, w=w, N=N
    )


GROUPS = [[0], [1, 2], [3], [4, 5, 6], [7]]


@pytest.fixture(scope="module")
def blended():
    f = _field(3, GROUPS, 30)
    f["sne"] = sn.from_pairs(f["pair"], f["kw"]["ln_lam"], f["kw"]["d_ln_lam"])
    return f


def test_normal_eq_is_the_same_chi2_and_gradient(blended):
    f = blended
    sne, pair, dense, kw = f["sne"], f["pair"], f["dense"], f["kw"]
    rng = np.random.default_rng(0)
    N = f["N"]
    assert (
        sne.n_atoms == N and sne.n_rows == pair.n_rows and sne.n_pairs == pair.n_pairs
    )
    _, W = ps._window(kw["ln_lam"], pair.c, pair.sig)
    assert (
        sne.H > W - 1
    )  # blended atoms sit at slightly different LVF centres: a wider band
    # blend blocks in both orientations, none between groups
    off = {(int(a), int(b)) for a, b in zip(sne.bi, sne.bj) if a != b}
    assert off == {(a, b) for g in GROUPS for a in g for b in g if a != b}
    z = torch.as_tensor(rng.uniform(0.0, 2.0, N), dtype=DT)
    tau = torch.as_tensor(rng.uniform(0.0, 1.0, N), dtype=DT)
    w = torch.as_tensor(rng.uniform(0.0, 2000.0, (N, 4)), dtype=DT)
    with torch.no_grad():
        s_full = sf.spectra(f["model"], z, tau, **kw)
    loss_dense = float(
        dense.per_exposure_loss(
            dense.fluxes(torch.einsum("nkl,enl->nke", s_full, dense.wtrans), w)
        ).sum()
    )
    S_p = ps.pair_responses(
        s_full, kw["ln_lam"], kw["d_ln_lam"], pair.atom, pair.c, pair.sig
    )
    loss_pair = float(pair.per_exposure_loss(pair.fluxes(S_p, w)).sum())
    x = torch.einsum("nk,nkl->nl", w, sne.cut(s_full))
    loss_sne = float(sne.chi2(x))
    assert loss_pair == pytest.approx(loss_dense, rel=1e-10)
    assert loss_sne == pytest.approx(loss_pair, rel=1e-10)
    assert float(sne.chi2(torch.zeros_like(x))) == pytest.approx(
        float((pair.y**2).sum()), rel=1e-12
    )
    # gradients in the spectra and the weights
    s1, w1 = s_full.clone().requires_grad_(), w.clone().requires_grad_()
    (
        pair.residual(
            pair.fluxes(
                ps.pair_responses(
                    s1, kw["ln_lam"], kw["d_ln_lam"], pair.atom, pair.c, pair.sig
                ),
                w1,
            )
        )
        ** 2
    ).sum().backward()
    s2, w2 = s_full.clone().requires_grad_(), w.clone().requires_grad_()
    sne.chi2(torch.einsum("nk,nkl->nl", w2, sne.cut(s2))).backward()
    assert torch.allclose(w2.grad, w1.grad, rtol=1e-8)
    tol = 1e-11 * float(s1.grad.abs().max())
    assert torch.allclose(s2.grad, s1.grad, rtol=1e-8, atol=tol)
    # dense blocks and products agree
    Mb = sne.dense_blocks(torch.arange(sne.band.shape[0]))
    Mx = torch.zeros_like(x).index_add_(
        0, sne.bi, torch.einsum("blm,bm->bl", Mb, x[sne.bj])
    )
    assert torch.allclose(Mx, sne.matvec(x), rtol=1e-12)
    assert torch.allclose(Mb[:N].transpose(1, 2), Mb[:N])


def test_normal_eq_sums_shard_by_shard(blended):
    """Planned per exposure shard, merged and summed shard by shard, the equations are the whole field's: the
    same chi2 and products. A shard outside the plan fails closed."""
    f = blended
    pair, kw, N = f["pair"], f["kw"], f["N"]
    shards = [
        pair.subset_exposures(np.arange(e, min(e + 7, 30))) for e in range(0, 30, 7)
    ]
    plan = sn.plan_normal_eq(shards[0], kw["ln_lam"])
    for sh in shards[1:]:
        plan = plan.merge(sn.plan_normal_eq(sh, kw["ln_lam"]))
    sne = sn.empty_normal_eq(plan)
    for sh in shards:
        sn.add_pairs(sne, sh, kw["ln_lam"], kw["d_ln_lam"])
    ref = f["sne"]
    assert (sne.n_rows, sne.n_pairs) == (ref.n_rows, ref.n_pairs)
    assert sne.const == pytest.approx(ref.const, rel=1e-13)
    key = lambda e: sorted(zip(e.bi.tolist(), e.bj.tolist()))  # noqa: E731
    assert key(sne) == key(ref)
    rng = np.random.default_rng(2)
    full = torch.as_tensor(rng.normal(size=(N, 1024)), dtype=DT)
    x, xr = sne.cut(full), ref.cut(full)
    assert float(sne.chi2(x)) == pytest.approx(float(ref.chi2(xr)), rel=1e-12)
    pad = torch.zeros((N, 1024), dtype=DT)
    pad[:, sne.l0 : sne.l0 + sne.L] = sne.matvec(x)
    padr = torch.zeros((N, 1024), dtype=DT)
    padr[:, ref.l0 : ref.l0 + ref.L] = ref.matvec(xr)
    assert torch.allclose(pad, padr, rtol=1e-12, atol=1e-12 * float(padr.abs().max()))
    # a blend the plan does not hold
    lone = sn.empty_normal_eq(
        sn.plan_normal_eq(shards[0].subset_exposures([]), kw["ln_lam"])
    )
    with pytest.raises(ValueError):
        sn.add_pairs(lone, shards[0], kw["ln_lam"], kw["d_ln_lam"])


def test_unit_marginal_fluxes_are_the_dense_profiles():
    rng = np.random.default_rng(5)
    N, E = 4, 3
    blocks = []
    for e in range(E):
        L = rng.normal(size=(6, N))
        if e == 1:
            L[:, 1] = L[:, 0]  # atoms 0 and 1 cannot be told apart
            L[:, 3] = 0.0  # atom 3 unseen
        blocks.append((L, rng.normal(size=6)))
    units = [
        {
            "exp": e,
            "atoms": np.arange(N),
            "L": L,
            "y": y,
            "lam_um": np.full(N, 2.0),
            "bw_um": np.full(N, 0.05),
        }
        for e, (L, y) in enumerate(blocks)
    ]
    pair = ps.build_pair_system(units, ["a", "b", "c"], N)
    fh, pr = sn.unit_marginal_fluxes(pair)
    from test_learned_rest_frame import _toy_system  # the dense reference's own fixture

    fd, pd = lrf.marginal_free_fluxes(_toy_system(blocks))
    assert torch.allclose(pr.reshape(E, N), pd.T, rtol=1e-9, atol=1e-12)
    seen = pd.T > 0
    assert torch.allclose(fh.reshape(E, N)[seen], fd.T[seen], rtol=1e-8)
    assert float(pr.reshape(E, N)[1, 3]) == 0.0 and float(pr.reshape(E, N)[1, 0]) == 0.0


def test_sweep_is_the_dense_gauss_seidel_by_colour(blended):
    """Atoms of one colour share no unit, so updating them together is the dense sweep visiting them in a row:
    the two agree exactly when the dense order lists the colours in turn (anchors included)."""
    f = blended
    sne, dense, kw, model = f["sne"], f["dense"], f["kw"], f["model"]
    N = f["N"]
    cols = sne.colours()
    colour_of = {int(a): k for k, c in enumerate(cols) for a in c}
    assert len(cols) == 3 and all(
        len({colour_of[a] for a in g}) == len(g) for g in GROUPS
    )
    grid = dict(z_grid=np.linspace(0.0, 2.0, 41), tau_grid=np.array([0.0, 0.5]))
    anchors = {2: float(f["z"][2]), 5: float(f["z"][5])}
    z0 = torch.zeros(N, dtype=DT)
    t0 = torch.zeros(N, dtype=DT)
    w0 = torch.zeros((N, 4), dtype=DT)
    order = np.concatenate(cols)
    zd, td, wd, md = lrf.grid_sweep(
        model,
        dense,
        z0.clone(),
        t0.clone(),
        w0.clone(),
        order=order,
        anchors=anchors,
        **grid,
        **kw,
    )
    zs, ts, ws, ms = sf.sweep(
        model, sne, z0, t0, w0, colours=cols, anchors=anchors, **grid, **kw
    )
    assert md == ms == N
    assert (
        torch.equal(zd, zs)
        and torch.equal(td, ts)
        and torch.allclose(wd, ws, rtol=1e-7, atol=1e-6)
    )
    zd2, td2, wd2, _ = lrf.grid_sweep(
        model, dense, zd, td, wd, order=order, anchors=anchors, **grid, **kw
    )
    zs2, ts2, ws2, _ = sf.sweep(
        model, sne, zs, ts, ws, colours=cols, anchors=anchors, **grid, **kw
    )
    assert (
        torch.equal(zd2, zs2)
        and torch.equal(td2, ts2)
        and torch.allclose(wd2, ws2, rtol=1e-7, atol=1e-6)
    )
    # redshift profiles at this state, every other atom held
    fit = {"z": zs2, "tau": ts2, "w": ws2}
    pd = lrf.redshift_profiles(model, dense, fit, **grid, **kw)
    pp = sf.redshift_profiles(model, sne, fit, **grid, **kw)
    assert np.allclose(pp["dchi2"], pd["dchi2"], rtol=1e-7, atol=1e-6)
    assert np.allclose(pp["quantiles"], pd["quantiles"], atol=1e-9)
    # the chi2 never rises
    c0 = sf.chi2_total(model, sne, z0, t0, w0, **kw)
    c1 = sf.chi2_total(model, sne, zs, ts, ws, **kw)
    c2 = sf.chi2_total(model, sne, zs2, ts2, ws2, **kw)
    assert c2 <= c1 <= c0


def test_deblended_start_is_the_dense_start(blended):
    f = blended
    pair, dense, kw, model = f["pair"], f["dense"], f["kw"], f["model"]
    N = f["N"]
    grid = dict(z_grid=np.linspace(0.0, 2.0, 41), tau_grid=np.array([0.0, 0.5]))
    zd, td, wd = lrf.deblended_start(model, dense, **grid, **kw)
    start = sn.deblended_normal_eq(pair, kw["ln_lam"], kw["d_ln_lam"])
    assert int((start.bi != start.bj).sum()) == 0
    zero = (
        torch.zeros(N, dtype=DT),
        torch.zeros(N, dtype=DT),
        torch.zeros((N, 4), dtype=DT),
    )
    zs, ts, ws, _ = sf.sweep(model, start, *zero, colours=[np.arange(N)], **grid, **kw)
    assert (
        torch.equal(zd, zs)
        and torch.equal(td, ts)
        and torch.allclose(wd, ws, rtol=1e-7, atol=1e-6)
    )


@pytest.mark.parametrize("learn", [False, True])
def test_polish_is_the_dense_polish(blended, learn):
    f = blended
    sne, dense, kw = f["sne"], f["dense"], f["kw"]
    N = f["N"]
    rng = np.random.default_rng(2)
    z = f["z"] + torch.as_tensor(rng.normal(0, 0.03, N), dtype=DT)
    tau = torch.as_tensor(rng.uniform(0, 0.3, N), dtype=DT)
    w = f["w"] * torch.as_tensor(rng.uniform(0.8, 1.2, (N, 4)), dtype=DT)
    base = (
        f["model"]
        if not learn
        else lrf.LearnedRestFrameSpectra.from_templates(f["model"])
    )
    cfg = lrf.PopulationFitConfig(polish_steps=15, tau_max=1.2, verbose=False)
    out = []
    for fn, system in ((lrf.polish, dense), (sf.polish, sne)):
        m = copy.deepcopy(base)
        gauge = lrf.ShiftGauge.from_model(m) if learn else None
        anchors = {1: float(f["z"][1])}
        zz, tt, ww, rec = fn(
            m,
            system,
            z.clone(),
            tau.clone(),
            w.clone(),
            cfg=cfg,
            learn_templates=learn,
            gauge=gauge,
            anchors=anchors,
            anchors_only=learn,
            **kw,
        )
        out.append((zz, tt, ww, rec, [p.detach().clone() for p in m.parameters()]))
    (zd, td, wd, rd, pd), (zs, ts, ws, rs, pp) = out
    assert rs["chi2_start"] == pytest.approx(rd["chi2_start"], rel=1e-10)
    assert rs["chi2_end"] == pytest.approx(rd["chi2_end"], rel=1e-7)
    assert rs["chi2_end"] < rs["chi2_start"]
    assert torch.allclose(zs, zd, rtol=1e-7, atol=1e-9) and torch.allclose(
        ts, td, rtol=1e-7, atol=1e-9
    )
    assert torch.allclose(ws, wd, rtol=1e-6)
    for a, b in zip(pp, pd):
        assert torch.allclose(a, b, rtol=1e-6, atol=1e-9)


def test_population_fit_is_the_dense_fit_without_blends():
    """No fitted atoms blended: one colour, so the whole fit (sweeps, polish, final pass) is the dense one."""
    f = _field(7, [[i] for i in range(6)], 40)
    sne = sn.from_pairs(f["pair"], f["kw"]["ln_lam"], f["kw"]["d_ln_lam"])
    assert len(sne.colours()) == 1
    cfg = lrf.PopulationFitConfig(
        learn_templates=False,
        rounds=2,
        polish_steps=20,
        z_grid=np.linspace(0.0, 2.0, 41),
        tau_grid=np.array([0.0, 0.5]),
        tau_max=0.5,
        verbose=False,
    )
    fd = lrf.fit_population(f["model"], f["dense"], cfg=cfg, **f["kw"])
    fs = sf.fit_population(f["model"], sne, cfg=cfg, **f["kw"])
    # The normal-equation form evaluates chi2 as x^T M x - 2 v^T x + const, whose terms are ~SNR^2 larger
    # than chi2 itself: the gradient differs from the residual form's in the last digits, and 60 Adam steps
    # (sign-like on near-flat directions) carry that to ~1e-6 of chi2 (seed 7: 733334.93 vs 733333.43).
    assert fs["chi2_train_total"] == pytest.approx(fd["chi2_train_total"], rel=1e-5)
    assert torch.allclose(fs["z"], fd["z"], atol=1e-3) and torch.allclose(
        fs["w"], fd["w"], rtol=1e-2, atol=1.0
    )
    # bright atoms from the true templates: the redshifts come back
    assert float((fs["z"] - f["z"]).abs().max()) < 0.03


def test_deblended_start_needs_its_system_and_a_rest_grid(blended):
    f = blended
    with pytest.raises(ValueError, match="start_sne"):
        sf.fit_population(
            f["model"],
            f["sne"],
            cfg=lrf.PopulationFitConfig(start="deblended", verbose=False),
            **f["kw"],
        )
    kw = dict(f["kw"], ref_rest=None)
    with pytest.raises(ValueError, match="ref_rest"):
        sf.spectra(f["model"], f["z"], f["z"] * 0, **kw)


def test_batched_eigh_matches_eigh_in_chunks():
    import spectral_normal_eq as sn

    g = torch.Generator().manual_seed(0)
    for m in (1, 2, 5):
        X = torch.randn(37, m, m + 3, generator=g, dtype=torch.float64)
        A = X @ X.transpose(1, 2)
        ev, Q = sn.batched_eigh(A, chunk=8)
        assert ev.shape == (37, m) and Q.shape == (37, m, m)
        rec = Q @ torch.diag_embed(ev) @ Q.transpose(1, 2)
        assert torch.allclose(rec, A, rtol=1e-10, atol=1e-10)
        assert torch.allclose(ev, torch.linalg.eigvalsh(A), rtol=1e-10, atol=1e-10)
    e0, q0 = sn.batched_eigh(torch.zeros((0, 3, 3), dtype=torch.float64))
    assert e0.shape == (0, 3) and q0.shape == (0, 3, 3)


def test_each_atom_keeps_to_its_own_latents(blended):
    f = blended
    sne, model, kw, N, K = f["sne"], f["model"], f["kw"], f["N"], f["model"].K
    cfg = lrf.PopulationFitConfig(rounds=2, learn_templates=False, polish_steps=20, start="zero",
                                  z_grid=np.linspace(0.0, 1.9, 39), verbose=False)  # fmt: skip
    ref = sf.fit_population(model, sne, cfg=cfg, **kw)
    same = sf.fit_population(model, sne, cfg=cfg, use=torch.ones(N, K, dtype=torch.bool), **kw)  # fmt: skip
    for k in ("z", "tau", "w"):
        assert torch.equal(ref[k], same[k])

    # atoms 1 and 6 may use latents 1 and 3 only, the others 0 and 2; two kinds share blends
    use = torch.zeros(N, K, dtype=torch.bool)
    use[:, [0, 2]] = True
    use[[1, 6]] = torch.tensor([False, True, False, True])
    fit = sf.fit_population(model, sne, cfg=cfg, use=use, anchors={1: 0.4}, **kw)
    assert bool((fit["w"][~use] == 0).all()) and bool((fit["w"].sum(1) > 0).all())
    assert float(fit["z"][1]) == 0.4
    assert fit["chi2_train_total"] >= ref["chi2_train_total"] * (1 - 1e-9)
    # nothing is left for an unrestricted-by-mistake or a badly restricted solve to gain
    z, tau, w, moved = sf.sweep(model, sne, fit["z"], fit["tau"], fit["w"], z_grid=np.linspace(0.0, 1.9, 39),
                                tau_grid=cfg.tau_grid, anchors={1: 0.4}, use=use, **kw)  # fmt: skip
    assert bool((w[~use] == 0).all())
    prof = sf.redshift_profiles(model, sne, fit, z_grid=np.linspace(0.0, 1.9, 39), tau_grid=cfg.tau_grid, use=use, **kw)  # fmt: skip
    one = sf.redshift_profiles(model, sne, fit, z_grid=np.linspace(0.0, 1.9, 39), tau_grid=cfg.tau_grid,
                               use=use[1].expand(N, K), **kw)  # fmt: skip
    assert np.allclose(prof["dchi2"][[1, 6]], one["dchi2"][[1, 6]], atol=1e-6)
    assert not np.allclose(prof["dchi2"][0], one["dchi2"][0], atol=1e-3)
    # the profile's own zero is the same whatever the latents: barring some can only cost chi2
    free = sf.redshift_profiles(model, sne, fit, z_grid=np.linspace(0.0, 1.9, 39), tau_grid=cfg.tau_grid, **kw)  # fmt: skip
    assert (free["chi2_best"] <= one["chi2_best"] + 1e-6).all()
    assert np.allclose(prof["chi2_fit"], free["chi2_fit"])
    # atom 1 sits at a grid redshift, and its fitted dust is tried there too
    assert prof["chi2_best"][1] <= prof["chi2_fit"][1] * (1 - 1e-9)
    # the cells hold the same chi2, and the weights that reach it
    zg = np.linspace(0.0, 1.9, 39)
    q, wc = sf.conditional_cells(model, sne, fit, z_grid=zg, tau_grid=cfg.tau_grid, use=use, **kw)  # fmt: skip
    p0 = sf.redshift_profiles(model, sne, fit, z_grid=zg, tau_grid=cfg.tau_grid, use=use, include_fit_tau=False, **kw)  # fmt: skip
    assert np.allclose(q.amin((1, 2)), p0["chi2_best"], rtol=1e-9)
    assert not wc[~use[:, None, None].expand(wc.shape)].any()
    n, gz, gt = 6, 8, 1
    with torch.no_grad():
        s1 = sf.spectra(model, torch.tensor([zg[gz]]), torch.tensor([cfg.tau_grid[gt]]), l0=sne.l0, L=sne.L, **kw)  # fmt: skip
        x = torch.einsum("nk,nkl->nl", fit["w"], sf.spectra(model, fit["z"], fit["tau"], l0=sne.l0, L=sne.L, **kw))  # fmt: skip
        h = (sne.matvec(x) - sne.diag_matvec(x) - sne.v)[n]
        x[n] = wc[n, gz, gt].double() @ s1[0]
        direct = x[n] @ (sne.diag_matvec(x)[n] + 2.0 * h)
    assert abs(float(direct) / float(q[n, gz, gt]) - 1) < 1e-5
    with pytest.raises(ValueError):
        sf.fit_population(model, sne, cfg=cfg, use=torch.zeros(N, K, dtype=torch.bool), **kw)  # fmt: skip
