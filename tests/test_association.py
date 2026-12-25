"""Probabilistic association: gate soundness, calibration, posteriors, assignment."""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.catalogs import (
    Astrometry,
    Catalog,
    HistogramRatio,
    assign_one_to_one,
    associate,
)
from torchsky.catalogs._zones import unit_vectors
from torchsky.sphere import MOC
from torchsky.catalogs.association import gate_k2, mahalanobis2, pair_frame

D = torch.float64
MAS = math.radians(1.0 / 3.6e6)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _offset(lon, lat, de_mas, dn_mas):
    """Exact tangent offsets (pole-safe) of unit vectors, returned in degrees."""
    v = unit_vectors(lon, lat)
    lam, phi = torch.deg2rad(lon), torch.deg2rad(lat)
    e = torch.stack((-torch.sin(lam), torch.cos(lam), torch.zeros_like(lam)), -1)
    n = torch.stack(
        (
            -torch.sin(phi) * torch.cos(lam),
            -torch.sin(phi) * torch.sin(lam),
            torch.cos(phi),
        ),
        -1,
    )
    w = v + MAS * (de_mas[:, None] * e + dn_mas[:, None] * n)
    w = w / w.norm(dim=-1, keepdim=True)
    return torch.rad2deg(torch.atan2(w[:, 1], w[:, 0])) % 360.0, torch.rad2deg(
        torch.asin(w[:, 2].clamp(-1, 1))
    )


def _random_cov(n: int, g: torch.Generator, lo: float, hi: float) -> torch.Tensor:
    a = lo * (hi / lo) ** torch.rand(n, generator=g, dtype=D)
    b = a * (0.2 + 0.8 * torch.rand(n, generator=g, dtype=D))
    pa = torch.rand(n, generator=g, dtype=D) * 180.0
    return Astrometry.from_ellipse(a, b, pa).cov


def test_pair_frame_arc_length_and_eigenvalues() -> None:
    g = _gen(1)
    lon = torch.tensor([10.0, 359.9999, 45.0, 120.0, 0.0], dtype=D)
    lat = torch.tensor([0.0, 0.0, 89.99999, -89.9999, 90.0], dtype=D)
    lon2, lat2 = _offset(
        lon,
        lat,
        torch.randn(5, generator=g, dtype=D) * 500,
        torch.randn(5, generator=g, dtype=D) * 500,
    )
    lx, rx = unit_vectors(lon, lat), unit_vectors(lon2, lat2)
    delta, tl, tr, psi = pair_frame(lx, rx)
    torch.testing.assert_close(delta.norm(dim=-1), psi / MAS, rtol=1e-10, atol=1e-9)
    # Transports are rotations: orthogonal 2x2 matrices.
    eye = torch.eye(2, dtype=D).expand(5, 2, 2)
    torch.testing.assert_close(tl @ tl.mT, eye, atol=1e-12, rtol=0)
    torch.testing.assert_close(tr @ tr.mT, eye, atol=1e-12, rtol=0)
    # Coincident points: identity transports and zero offset.
    d0, t0, _, p0 = pair_frame(lx, lx)
    assert float(p0.max()) < 1e-15 and float(d0.abs().max()) < 1e-6  # mas
    assert torch.allclose(t0[:4], eye[:4], atol=1e-12)


def test_mahalanobis_in_small_offsets_matches_local_tangent_plane() -> None:
    # For tiny separations the midpoint metric equals the left tangent-plane metric.
    g = _gen(2)
    n = 200
    lon = torch.rand(n, generator=g, dtype=D) * 360
    lat = torch.rand(n, generator=g, dtype=D) * 170 - 85
    de, dn = (
        torch.randn(n, generator=g, dtype=D) * 50,
        torch.randn(n, generator=g, dtype=D) * 50,
    )
    lon2, lat2 = _offset(lon, lat, de, dn)
    cov = _random_cov(n, g, 10.0, 100.0)[:, :2, :2]
    delta, tl, tr, _ = pair_frame(unit_vectors(lon, lat), unit_vectors(lon2, lat2))
    d2, _ = mahalanobis2(delta, tl @ cov @ tl.mT + tr @ cov @ tr.mT)
    ref, _ = mahalanobis2(torch.stack((de, dn), -1), 2 * cov)
    # The reference treats the right covariance in the left basis; the bases differ
    # by a rotation of ~psi tan(dec), hence a 1e-5 tolerance up to |dec| = 85 deg.
    torch.testing.assert_close(d2, ref, rtol=1e-5, atol=1e-9)


def _scene(
    seed: int, n_true: int, n_bg: int, *, region: str = "field", sigma=(20.0, 400.0)
):
    g = _gen(seed)
    if region == "pole":
        lon = torch.rand(n_true, generator=g, dtype=D) * 360
        lat = 90 - torch.rand(n_true, generator=g, dtype=D) * 0.05
    elif region == "wrap":
        lon = (torch.rand(n_true, generator=g, dtype=D) - 0.5) * 0.1 % 360
        lat = (torch.rand(n_true, generator=g, dtype=D) - 0.5) * 0.1
    else:
        lon = 150 + torch.rand(n_true, generator=g, dtype=D) * 0.1
        lat = 2 + torch.rand(n_true, generator=g, dtype=D) * 0.1
    cl = _random_cov(n_true, g, *sigma)
    cr = _random_cov(n_true + n_bg, g, *sigma)

    # Draw observed positions from the true ones with each side's covariance.
    def draw(lon0, lat0, cov):
        z = torch.randn(len(lon0), 2, generator=g, dtype=D)
        off = (torch.linalg.cholesky(cov[:, :2, :2]) @ z[:, :, None])[:, :, 0]
        return _offset(lon0, lat0, off[:, 0], off[:, 1])

    llon, llat = draw(lon, lat, cl)
    bg_lon = (
        lon.min() + (lon.max() - lon.min()) * torch.rand(n_bg, generator=g, dtype=D)
        if region != "pole"
        else torch.rand(n_bg, generator=g, dtype=D) * 360
    )
    bg_lat = lat.min() + (lat.max() - lat.min()) * torch.rand(
        n_bg, generator=g, dtype=D
    )
    rlon0 = torch.cat((lon, bg_lon % 360))
    rlat0 = torch.cat((lat, bg_lat))
    rlon, rlat = draw(rlon0, rlat0, cr)
    left = Catalog(lon=llon, lat=llat, epoch=2016.0, astrometry=Astrometry(cl))
    right = Catalog(lon=rlon, lat=rlat, epoch=2016.0, astrometry=Astrometry(cr))
    return left, right


@pytest.mark.parametrize("region", ["field", "pole", "wrap"])
def test_gate_is_sound_against_brute_force(region: str) -> None:
    left, right = _scene(3, 300, 300, region=region)
    res = associate(
        left,
        right,
        gate_pvalue=1e-3,
        max_radius_arcsec=30.0,
        completeness=0.9,
        assign="none",
    )
    lx, rx = unit_vectors(left.lon, left.lat), unit_vectors(right.lon, right.lat)
    n, m = len(left), len(right)
    li = torch.arange(n).repeat_interleave(m)
    rj = torch.arange(m).repeat(n)
    delta, tl, tr, psi = pair_frame(lx[li], rx[rj])
    cl, cr = left.astrometry.cov[:, :2, :2], right.astrometry.cov[:, :2, :2]  # type: ignore[union-attr]
    d2, _ = mahalanobis2(delta, tl @ cl[li] @ tl.mT + tr @ cr[rj] @ tr.mT)
    inside = (d2 <= gate_k2(1e-3)) & (psi * 206264.80624709636 <= 30.0)
    want = set(zip(li[inside].tolist(), rj[inside].tolist()))
    got = set(zip(res.left_index.tolist(), res.right_index.tolist()))
    assert want == got
    assert len(want) > 100


def test_true_pairs_follow_chi2_and_gate_loss_equals_pvalue() -> None:
    left, right = _scene(5, 6000, 0)
    res = associate(
        left,
        right,
        gate_pvalue=0.05,
        max_radius_arcsec=60.0,
        completeness=1.0,
        assign="none",
    )
    true = res.left_index == res.right_index
    found = int(true.sum())
    # Fraction of true pairs lost by the gate ~ 5% (binomial 4-sigma band).
    lost = 1.0 - found / 6000
    assert abs(lost - 0.05) < 4 * math.sqrt(0.05 * 0.95 / 6000)
    # Gated true d^2 follows chi^2_2 truncated at k^2: P(d^2 <= x) = (1 - e^{-x/2}) / 0.95.
    d2 = res.d2[true].sort().values
    cdf = (1 - torch.exp(-d2 / 2)) / 0.95
    emp = torch.arange(1, found + 1, dtype=D) / found
    assert float((cdf - emp).abs().max()) < 1.63 / math.sqrt(found)  # KS 99%


def test_posteriors_are_calibrated_and_em_recovers_completeness() -> None:
    # 70% of left rows have a counterpart; background is dense enough to confuse.
    g = _gen(7)
    left, right = _scene(7, 4000, 12000, sigma=(150.0, 600.0))
    keep = torch.rand(4000, generator=g) < 0.7
    drop = torch.nonzero(~keep, as_tuple=True)[0]
    mask = torch.ones(len(right), dtype=torch.bool)
    mask[drop] = False
    right_rows = torch.nonzero(mask, as_tuple=True)[0]
    right = right.take(right_rows)
    # The survey footprint (the box the background was drawn in) sets the density.
    box = MOC.from_polygon(
        [150.0, 150.1, 150.1, 150.0], [2.0, 2.0, 2.1, 2.1], max_order=16
    )
    res = associate(
        left,
        right,
        gate_pvalue=1e-4,
        max_radius_arcsec=30.0,
        completeness="em",
        assign="none",
        right_footprint=box,
    )
    assert abs(res.completeness - 0.7) < 0.03
    truth = right_rows[res.right_index] == res.left_index
    # Reliability: in posterior bins, the fraction of true pairs equals the mean posterior.
    p = res.posterior.detach()
    bins = torch.clamp((p * 10).long(), max=9)
    ece = 0.0
    for b in range(10):
        sel = bins == b
        if int(sel.sum()) >= 30:
            ece += float(sel.float().mean()) * abs(
                float(p[sel].mean()) - float(truth[sel].float().mean())
            )
    assert ece < 0.03
    # Every left row's probabilities sum to one.
    total = torch.zeros(len(left), dtype=D).index_add(0, res.left_index, p) + res.p_none
    torch.testing.assert_close(total, torch.ones(len(left), dtype=D))


def test_magnitude_prior_improves_purity() -> None:
    g = _gen(9)
    left, right = _scene(9, 3000, 9000, sigma=(300.0, 900.0))
    n_true = 3000
    mag = torch.cat(
        (
            16 + torch.randn(n_true, generator=g, dtype=D) * 0.5,
            20 + torch.randn(9000, generator=g, dtype=D) * 1.0,
        )
    )
    edges = [torch.linspace(12, 26, 29, dtype=D)]
    plain = associate(
        left, right, gate_pvalue=1e-4, max_radius_arcsec=30.0, assign="optimal"
    )
    photo = associate(
        left,
        right,
        gate_pvalue=1e-4,
        max_radius_arcsec=30.0,
        assign="optimal",
        terms=(HistogramRatio(mag, edges),),
    )

    def purity(res):
        m = res.match
        return float((res.left_index[m] == res.right_index[m]).float().mean()), int(
            m.sum()
        )

    p0, n0 = purity(plain)
    p1, n1 = purity(photo)
    assert p1 > p0 + 0.02 and n1 >= 0.9 * n0


def test_optimal_assignment_matches_scipy() -> None:
    scipy_opt = pytest.importorskip("scipy.optimize")
    g = _gen(11)
    for trial in range(20):
        nl, nr = 7, 6
        dense = (
            torch.rand(nl, nr, generator=g, dtype=D) * 4 - 1
        )  # some negative weights
        present = torch.rand(nl, nr, generator=g) < 0.6
        li, rj = torch.nonzero(present, as_tuple=True)
        w = dense[li, rj]
        sel = assign_one_to_one(li, rj, w, n_left=nl, n_right=nr)
        got = float(w[sel].sum())
        # scipy: absent and non-positive edges cost 0 (stay unmatched).
        cost = -torch.where(
            present & (dense > 0), dense, torch.zeros_like(dense)
        ).numpy()
        r, c = scipy_opt.linear_sum_assignment(cost)
        assert abs(got + float(cost[r, c].sum())) < 1e-9
        # One-to-one.
        assert (
            len(set(li[sel].tolist())) == int(sel.sum()) == len(set(rj[sel].tolist()))
        )


def test_assignment_star_components_take_best_edge() -> None:
    li = torch.tensor([0, 0, 0, 1, 2, 3])
    rj = torch.tensor([0, 1, 2, 3, 3, 4])
    w = torch.tensor([0.5, 2.0, 1.0, 0.3, 0.9, -1.0], dtype=D)
    sel = assign_one_to_one(li, rj, w)
    assert sel.tolist() == [False, True, False, False, True, False]


def test_associate_requires_astrometry() -> None:
    cat = Catalog(lon=torch.tensor([1.0]), lat=torch.tensor([0.0]))
    with pytest.raises(ValueError, match="astrometry"):
        associate(cat, cat)


# ------------------------------------------------------------------- N-way


def _triple_scene(seed: int, n: int, n_bg: int, keep=(0.8, 0.6)):
    g = _gen(seed)
    lon = 150 + torch.rand(n, generator=g, dtype=D) * 0.1
    lat = 2 + torch.rand(n, generator=g, dtype=D) * 0.1
    cats, truth = [], []
    for c, frac in enumerate((1.0,) + tuple(keep)):
        cov = _random_cov(n + n_bg, g, 80.0, 500.0)
        has = torch.rand(n, generator=g) < frac
        src = torch.nonzero(has, as_tuple=True)[0]
        bg_lon = 150 + torch.rand(n_bg if c else 0, generator=g, dtype=D) * 0.1
        bg_lat = 2 + torch.rand(n_bg if c else 0, generator=g, dtype=D) * 0.1
        lon0 = torch.cat((lon[src], bg_lon))
        lat0 = torch.cat((lat[src], bg_lat))
        cov = cov[: len(lon0)]
        z = torch.randn(len(lon0), 2, generator=g, dtype=D)
        off = (torch.linalg.cholesky(cov[:, :2, :2]) @ z[:, :, None])[:, :, 0]
        olon, olat = _offset(lon0, lat0, off[:, 0], off[:, 1])
        cats.append(
            Catalog(lon=olon, lat=olat, epoch=2016.0, astrometry=Astrometry(cov))
        )
        t = torch.full((n,), -1, dtype=torch.int64)
        t[src] = torch.arange(len(src))
        truth.append(t)
    box = MOC.from_polygon(
        [150.0, 150.1, 150.1, 150.0], [2.0, 2.0, 2.1, 2.1], max_order=16
    )
    return cats, truth, box


def test_nway_with_two_catalogues_equals_pairwise() -> None:
    from torchsky.catalogs import associate_many

    cats, _, box = _triple_scene(21, 800, 2000, keep=(0.7,))
    pair = associate(
        cats[0],
        cats[1],
        completeness=0.7,
        assign="none",
        right_footprint=box,
        max_radius_arcsec=30,
    )
    many = associate_many(
        cats, completeness=[0.7], footprints=[box, box], max_radius_arcsec=30
    )
    present = many.members[:, 1] >= 0
    key_many = many.members[present, 0] * 10**7 + many.members[present, 1]
    key_pair = pair.left_index * 10**7 + pair.right_index
    order_m, order_p = torch.argsort(key_many), torch.argsort(key_pair)
    assert torch.equal(key_many[order_m], key_pair[order_p])
    torch.testing.assert_close(
        many.posterior[present][order_m], pair.posterior[order_p], rtol=1e-9, atol=1e-12
    )
    torch.testing.assert_close(1 - many.p_any, pair.p_none, rtol=1e-9, atol=1e-12)


def test_nway_marginal_matches_numerical_integration() -> None:
    from torchsky.catalogs.association import _hypothesis_log_weight

    g = _gen(23)
    covs = [_random_cov(1, g, 50.0, 200.0)[0, :2, :2] for _ in range(3)]
    xs = [
        torch.zeros(2, dtype=D),
        torch.tensor([60.0, -40.0], dtype=D),
        torch.tensor([-30.0, 90.0], dtype=D),
    ]
    members = torch.tensor([[0, 0, 0]])
    lw = _hypothesis_log_weight(
        members,
        [x[None] for x in xs],
        [torch.linalg.inv(c)[None] for c in covs],
        [torch.logdet(c)[None] for c in covs],
        torch.zeros(3, dtype=D),
        torch.zeros(3, dtype=D),
        [torch.zeros(1, dtype=D)] * 3,
    )
    # M = integral over y of prod_k N(x_k; y, C_k) dy / N(x_0; y, C_0) normalisation: the primary
    # density integrates the flat prior, so M = int prod_k N(x_k; y, C_k) dy.
    grid = torch.linspace(-600, 600, 1201, dtype=D)
    yy = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2)
    dens = torch.ones(yy.shape[0], dtype=D)
    for x, c in zip(xs, covs):
        d = x - yy
        ci = torch.linalg.inv(c)
        dens = (
            dens
            * torch.exp(-0.5 * (d @ ci * d).sum(-1))
            / (2 * math.pi * torch.sqrt(torch.det(c)))
        )
    integral = float(dens.sum()) * float(grid[1] - grid[0]) ** 2
    assert abs(float(lw[0]) - math.log(integral)) < 1e-4


def test_nway_best_first_matches_exact_within_certified_residual() -> None:
    from torchsky.catalogs import associate_many

    cats, _, box = _triple_scene(25, 200, 4000)
    exact = associate_many(
        cats, completeness=[0.8, 0.6], footprints=[box] * 3, max_radius_arcsec=30
    )
    approx = associate_many(
        cats,
        completeness=[0.8, 0.6],
        footprints=[box] * 3,
        max_radius_arcsec=30,
        budget=2,
        mass_tol=1e-8,
    )
    assert float(exact.residual_mass.max()) == 0.0
    assert float(approx.residual_mass.max()) <= 1e-6
    # The MAP hypothesis is the same and its posterior agrees within the residual.
    for i in range(200):
        a = exact.members[exact.best[i]]
        b = approx.members[approx.best[i]]
        assert torch.equal(a, b)
        diff = abs(
            float(exact.posterior[exact.best[i]])
            - float(approx.posterior[approx.best[i]])
        )
        assert diff <= float(approx.residual_mass[i]) + 1e-9


def test_nway_recovers_injected_triples() -> None:
    from torchsky.catalogs import associate_many

    cats, truth, box = _triple_scene(27, 1500, 3000)
    res = associate_many(cats, footprints=[box] * 3, max_radius_arcsec=30)
    assert (
        abs(res.completeness[1] - 0.8) < 0.05 and abs(res.completeness[2] - 0.6) < 0.05
    )
    best = res.members[res.best]
    correct = (best[:, 1] == truth[1]) & (best[:, 2] == truth[2])
    assert float(correct.float().mean()) > 0.9
    # p_any is calibrated: the mean p_any matches the true fraction with any counterpart.
    has_any = (truth[1] >= 0) | (truth[2] >= 0)
    assert abs(float(res.p_any.mean()) - float(has_any.float().mean())) < 0.03


def _scene_magnitudes(seed: int, cats, truth):
    """Primary G; per secondary a right magnitude (true ~16, background ~20)
    and the true counterparts' colour against the primary (~ -1 +- 0.2)."""
    g = _gen(seed)
    n = len(cats[0])
    gmag = 14 + 4 * torch.rand(n, generator=g, dtype=D)
    mags = [gmag]
    for c in range(1, len(cats)):
        m = 18 + 4 * torch.rand(len(cats[c]), generator=g, dtype=D)
        has = truth[c] >= 0
        m[truth[c][has]] = (
            gmag[has] - 1.0 + 0.2 * torch.randn(int(has.sum()), generator=g, dtype=D)
        )
        mags.append(m)
    return mags


def _terms_for(mags, colour: bool):
    edges = [torch.linspace(10, 24, 29, dtype=D)]
    cedges = [torch.linspace(-6, 10, 33, dtype=D)]
    out = []
    for c in range(1, len(mags)):
        if colour and c == 2:
            out.append((HistogramRatio(mags[c], cedges, left_values=mags[0]),))
        else:
            out.append((HistogramRatio(mags[c], edges),))
    return out


@pytest.mark.parametrize("exclusive", [False, True])
def test_nway_terms_with_two_catalogues_equal_pairwise(exclusive: bool) -> None:
    from torchsky.catalogs import associate_many

    cats, truth, box = _triple_scene(21, 800, 2000, keep=(0.7,))
    mags = _scene_magnitudes(22, cats, truth)
    kw = dict(max_radius_arcsec=30, exclusive=exclusive, max_iter=500, tol=1e-12)
    pair = associate(
        cats[0],
        cats[1],
        completeness=0.7,
        assign="none",
        right_footprint=box,
        terms=_terms_for(mags, False)[0],
        **kw,
    )
    many = associate_many(
        cats,
        completeness=[0.7],
        footprints=[box, box],
        terms=_terms_for(mags, False),
        **kw,
    )
    present = many.members[:, 1] >= 0
    key_many = many.members[present, 0] * 10**7 + many.members[present, 1]
    key_pair = pair.left_index * 10**7 + pair.right_index
    order_m, order_p = torch.argsort(key_many), torch.argsort(key_pair)
    assert torch.equal(key_many[order_m], key_pair[order_p])
    torch.testing.assert_close(
        many.posterior[present][order_m], pair.posterior[order_p], rtol=1e-9, atol=1e-10
    )
    torch.testing.assert_close(1 - many.p_any, pair.p_none, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("exclusive", [False, True])
def test_nway_terms_best_first_matches_exact_enumeration(exclusive: bool) -> None:
    from torchsky.catalogs import associate_many

    cats, truth, box = _triple_scene(25, 200, 4000)
    mags = _scene_magnitudes(26, cats, truth)
    kw = dict(
        completeness=[0.8, 0.6],
        footprints=[box] * 3,
        max_radius_arcsec=30,
        exclusive=exclusive,
    )
    exact_terms = _terms_for(mags, True)
    exact = associate_many(cats, terms=exact_terms, **kw)
    approx = associate_many(
        cats, terms=_terms_for(mags, True), budget=2, mass_tol=1e-8, **kw
    )
    assert float(exact.residual_mass.max()) == 0.0
    assert float(approx.residual_mass.max()) <= 1e-6
    for i in range(200):
        a = exact.members[exact.best[i]]
        b = approx.members[approx.best[i]]
        assert torch.equal(a, b)
        diff = abs(
            float(exact.posterior[exact.best[i]])
            - float(approx.posterior[approx.best[i]])
        )
        assert diff <= float(approx.residual_mass[i]) + 1e-6
    if exclusive:
        return
    # Independent model, fixed completeness: the total density does not depend on
    # the terms, so every enumerated hypothesis weight is the positional one
    # times the learnt ratios of its present members.
    plain = associate_many(cats, **kw)
    assert torch.equal(plain.members, exact.members)
    want = plain.log_weight.clone()
    mem = plain.members
    for c in (1, 2):
        on = mem[:, c] >= 0
        (term,) = exact_terms[c - 1]
        want[on] += term.log_rho(mem[on, 0], mem[on, c])
    torch.testing.assert_close(exact.log_weight, want, rtol=0.0, atol=1e-10)


def test_nway_photometric_terms_raise_map_accuracy() -> None:
    from torchsky.catalogs import associate_many

    cats, truth, box = _triple_scene(29, 1500, 12000)
    mags = _scene_magnitudes(30, cats, truth)
    kw = dict(footprints=[box] * 3, max_radius_arcsec=30)
    acc = {}
    for name, terms in (
        ("plain", None),
        ("mag", _terms_for(mags, False)),
        ("colour", _terms_for(mags, True)),
    ):
        res = associate_many(cats, terms=terms, **kw)
        best = res.members[res.best]
        acc[name] = float(
            ((best[:, 1] == truth[1]) & (best[:, 2] == truth[2])).double().mean()
        )
    # Position alone: ~0.87 of the MAP triples are right; with terms ~0.98.
    assert acc["mag"] > acc["plain"] + 0.08
    assert acc["colour"] > acc["plain"] + 0.08
    assert min(acc["mag"], acc["colour"]) > 0.95


# ------------------------------------------------- pair epochs, calibration


def test_pair_epochs_are_sound_and_recover_fast_movers() -> None:
    from torchsky.catalogs import propagate_astrometry
    from torchsky.wcs.catalog_state import CatalogState

    g = _gen(31)
    n = 300
    lon = 150 + torch.rand(n, generator=g, dtype=D) * 0.05
    lat = 2 + torch.rand(n, generator=g, dtype=D) * 0.05
    pm_e = torch.randn(n, generator=g, dtype=D) * 50
    pm_n = torch.randn(n, generator=g, dtype=D) * 50
    pm_e[0], pm_n[0] = -798.6, 10328.1  # Barnard-like
    cov = Astrometry.from_errors(
        torch.full((n,), 0.1, dtype=D), torch.full((n,), 0.1, dtype=D)
    ).cov
    cov[:, 2, 2] = cov[:, 3, 3] = 0.05**2
    cov[:, 2:4, :2] = cov[:, :2, 2:4] = 0.0
    cov[:, 2, 3] = cov[:, 3, 2] = 0.0
    left = Catalog(
        lon=lon,
        lat=lat,
        epoch=2016.0,
        pm_lon_coslat_mas_yr=pm_e,
        pm_lat_mas_yr=pm_n,
        astrometry=Astrometry(cov),
    )
    t_r = 1997.0 + 4.0 * torch.rand(n, generator=g, dtype=D)
    state = CatalogState(
        lon=lon, lat=lat, epoch=2016.0, pm_lon_coslat_mas_yr=pm_e, pm_lat_mas_yr=pm_n
    )
    true_pos = state.propagate(t_r)
    err = torch.randn(n, 2, generator=g, dtype=D) * 70.0
    rlon, rlat = _offset(true_pos.lon, true_pos.lat, err[:, 0], err[:, 1])
    right = Catalog(
        lon=rlon,
        lat=rlat,
        epoch=t_r,
        astrometry=Astrometry.from_errors(
            torch.full((n,), 80.0, dtype=D), torch.full((n,), 80.0, dtype=D)
        ),
    )
    res = associate(
        left,
        right,
        gate_pvalue=1e-3,
        max_radius_arcsec=120.0,
        completeness=0.9,
        assign="optimal",
    )
    assert bool(res.match[(res.left_index == 0) & (res.right_index == 0)].any())
    # Brute force at pair epochs: every left row propagated to every right epoch.
    li = torch.arange(n).repeat_interleave(n)
    rj = torch.arange(n).repeat(n)
    gathered = CatalogState(
        lon=lon[li],
        lat=lat[li],
        epoch=2016.0,
        pm_lon_coslat_mas_yr=pm_e[li],
        pm_lat_mas_yr=pm_n[li],
    )
    moved, lc = propagate_astrometry(gathered, Astrometry(cov[li]), t_r[rj])
    delta, tl, tr, psi = pair_frame(
        unit_vectors(moved.lon, moved.lat), unit_vectors(rlon[rj], rlat[rj])
    )
    d2, _ = mahalanobis2(
        delta, tl @ lc @ tl.mT + tr @ right.astrometry.cov[rj, :2, :2] @ tr.mT
    )  # type: ignore[union-attr]
    inside = (d2 <= gate_k2(1e-3)) & (psi * 206264.80624709636 <= 120.0)
    assert set(zip(li[inside].tolist(), rj[inside].tolist())) == set(
        zip(res.left_index.tolist(), res.right_index.tolist())
    )


def test_pair_epoch_window_caps_the_gate_before_adding_the_drift() -> None:
    from torchsky.wcs.catalog_state import CatalogState

    # A 2"/yr star seen 5 yr before and after the median right epoch: there it
    # is 10" from both detections, beyond max_radius_arcsec = 3. The pairs are
    # exact at their own epochs; a window capped after adding the drift (3")
    # would miss them.
    lon = torch.tensor([150.0, 150.05], dtype=D)
    lat = torch.tensor([2.0, 2.05], dtype=D)
    pm_e = torch.tensor([2000.0, 0.0], dtype=D)
    pm_n = torch.zeros(2, dtype=D)
    cov = torch.full((2, 6, 6), math.nan, dtype=D)
    cov[:, :4, :4] = torch.eye(4, dtype=D)
    left = Catalog(
        lon=lon,
        lat=lat,
        epoch=2015.0,
        pm_lon_coslat_mas_yr=pm_e,
        pm_lat_mas_yr=pm_n,
        astrometry=Astrometry(cov),
    )
    t_r = torch.tensor([2010.0, 2015.0, 2020.0], dtype=D)
    rows = torch.tensor([0, 1, 0])
    truth = CatalogState(
        lon=lon[rows],
        lat=lat[rows],
        epoch=2015.0,
        pm_lon_coslat_mas_yr=pm_e[rows],
        pm_lat_mas_yr=pm_n[rows],
    ).propagate(t_r)
    right = Catalog(
        lon=truth.lon,
        lat=truth.lat,
        epoch=t_r,
        astrometry=Astrometry.from_errors(
            torch.full((3,), 100.0, dtype=D), torch.full((3,), 100.0, dtype=D)
        ),
    )
    res = associate(
        left,
        right,
        gate_pvalue=1e-3,
        max_radius_arcsec=3.0,
        completeness=0.9,
        assign="none",
    )
    got = set(zip(res.left_index.tolist(), res.right_index.tolist()))
    assert got == {(0, 0), (1, 1), (0, 2)}
    assert res.n_capped == 0  # no error gate reaches the cap; drift is not capped


def test_calibration_recovers_error_scale_and_floor() -> None:
    g = _gen(33)
    n = 6000
    lon = 150 + torch.rand(n, generator=g, dtype=D) * 0.2
    lat = 2 + torch.rand(n, generator=g, dtype=D) * 0.2
    left_cov = Astrometry.from_errors(
        torch.full((n,), 20.0, dtype=D), torch.full((n,), 20.0, dtype=D)
    )
    pub = 100.0 + 100.0 * torch.rand(n, generator=g, dtype=D)  # published right errors
    true_sigma = 2.0 * pub  # truth: errors underestimated 2x ...
    # ... plus a systematic floor. It must be large enough to be identifiable
    # next to 200-400 mas errors: the statistical error on floor^2 from 6000
    # pairs is about 2e3 mas^2.
    floor = 150.0
    z = torch.randn(n, 2, generator=g, dtype=D)
    off = z * torch.sqrt(true_sigma**2 + floor**2 + 20.0**2)[:, None]
    rlon, rlat = _offset(lon, lat, off[:, 0], off[:, 1])
    left = Catalog(lon=lon, lat=lat, epoch=2016.0, astrometry=left_cov)
    right = Catalog(
        lon=rlon, lat=rlat, epoch=2016.0, astrometry=Astrometry.from_errors(pub, pub)
    )
    raw = associate(
        left,
        right,
        gate_pvalue=1e-4,
        max_radius_arcsec=30.0,
        completeness=1.0,
        assign="none",
    )
    cal = associate(
        left,
        right,
        gate_pvalue=1e-4,
        max_radius_arcsec=30.0,
        completeness=1.0,
        assign="none",
        calibrate="scale_floor",
    )
    assert abs(cal.right_scale - 2.0) < 0.1
    assert (
        cal.floor_mas2 is not None
        and abs(float(cal.floor_mas2.diagonal().mean()) ** 0.5 - floor) < 25.0
    )
    true_raw = raw.left_index == raw.right_index
    true_cal = cal.left_index == cal.right_index
    assert int(true_cal.sum()) > int(true_raw.sum())  # the raw gate rejects true pairs
    assert abs(float(cal.d2[true_cal].mean()) - 2.0) < 0.15


def test_binned_calibration_recovers_per_population_scales() -> None:
    g = _gen(35)
    n = 8000
    lon = 150 + torch.rand(n, generator=g, dtype=D) * 0.3
    lat = 2 + torch.rand(n, generator=g, dtype=D) * 0.3
    pub = 100.0 + 100.0 * torch.rand(n, generator=g, dtype=D)
    blended = torch.rand(n, generator=g) < 0.4
    true_scale = torch.where(blended, 3.0, 1.0).to(D)
    z = torch.randn(n, 2, generator=g, dtype=D)
    off = z * torch.sqrt((true_scale * pub) ** 2 + 20.0**2)[:, None]
    rlon, rlat = _offset(lon, lat, off[:, 0], off[:, 1])
    left = Catalog(
        lon=lon,
        lat=lat,
        epoch=2016.0,
        astrometry=Astrometry.from_errors(
            torch.full((n,), 20.0, dtype=D), torch.full((n,), 20.0, dtype=D)
        ),
    )
    right = Catalog(
        lon=rlon, lat=rlat, epoch=2016.0, astrometry=Astrometry.from_errors(pub, pub)
    )
    res = associate(
        left,
        right,
        gate_pvalue=1e-4,
        max_radius_arcsec=30.0,
        completeness=1.0,
        assign="none",
        calibrate="scale_floor",
        calibrate_by=blended.to(D),
        calibrate_edges=torch.tensor([0.0, 0.5, 1.5]),
    )
    scale = res.right_scale
    assert isinstance(scale, torch.Tensor)
    assert abs(float(scale[0]) - 1.0) < 0.1 and abs(float(scale[1]) - 3.0) < 0.2
    true = res.left_index == res.right_index
    assert abs(float(res.d2[true].mean()) - 2.0) < 0.15


def test_pair_colour_term_resolves_blends() -> None:
    g = _gen(37)
    n = 3000
    lon = 150 + torch.rand(n, generator=g, dtype=D) * 0.3
    lat = 2 + torch.rand(n, generator=g, dtype=D) * 0.3
    gmag_true = 14 + 4 * torch.rand(n, generator=g, dtype=D)
    # A faint Gaia neighbour ~1.5" from every true counterpart (a blend).
    ang = torch.rand(n, generator=g, dtype=D) * 2 * math.pi
    nlon, nlat = _offset(lon, lat, 1500 * torch.cos(ang), 1500 * torch.sin(ang))
    gaia_lon = torch.cat((lon, nlon))
    gaia_lat = torch.cat((lat, nlat))
    gaia_g = torch.cat(
        (gmag_true, gmag_true + 2 + 2 * torch.rand(n, generator=g, dtype=D))
    )
    w1 = (
        gmag_true - 1.0 + 0.2 * torch.randn(n, generator=g, dtype=D)
    )  # W1 - G ~ -1 for the true star
    off = torch.randn(n, 2, generator=g, dtype=D) * 800.0  # large WISE errors
    wlon, wlat = _offset(lon, lat, off[:, 0], off[:, 1])
    gaia = Catalog(
        lon=gaia_lon,
        lat=gaia_lat,
        epoch=2016.0,
        astrometry=Astrometry.from_errors(
            torch.full((2 * n,), 30.0, dtype=D), torch.full((2 * n,), 30.0, dtype=D)
        ),
    )
    wise = Catalog(
        lon=wlon,
        lat=wlat,
        epoch=2016.0,
        astrometry=Astrometry.from_errors(
            torch.full((n,), 800.0, dtype=D), torch.full((n,), 800.0, dtype=D)
        ),
    )
    box = MOC.from_polygon(
        [150.0, 150.3, 150.3, 150.0], [2.0, 2.0, 2.3, 2.3], max_order=16
    )
    common = dict(
        gate_pvalue=1e-4, max_radius_arcsec=30.0, right_footprint=box, assign="optimal"
    )
    plain = associate(gaia, wise, **common)
    colour = associate(
        gaia,
        wise,
        terms=(
            HistogramRatio(
                w1, [torch.linspace(-6, 4, 41, dtype=D)], left_values=gaia_g
            ),
        ),
        **common,
    )

    def purity(res):
        m = res.match
        return float((res.left_index[m] == res.right_index[m]).float().mean())

    assert purity(colour) > purity(plain) + 0.1
    assert purity(colour) > 0.9


@pytest.mark.parametrize("unit", [1e-20, 1.0, 1e18])
def test_histogram_ratio_from_values_bins_in_any_unit(unit: float) -> None:
    flux = torch.linspace(1.0, 3.0, 100, dtype=torch.float64)
    ratio = HistogramRatio.from_values(unit * flux, bins=10)
    counts = torch.histogram(unit * flux, ratio.edges[0]).hist
    assert counts.sum() == 100 and counts.min() >= 9
    # A feature that takes one value has one occupied bin.
    constant = torch.full((5,), unit, dtype=torch.float64)
    edges = HistogramRatio.from_values(constant).edges[0]
    assert torch.histogram(constant, edges).hist[0] == 5


def test_histogram_ratio_from_values_bins_every_finite_value() -> None:
    g = _gen(12)
    right = torch.cat(
        (18.0 + 4.0 * torch.rand(900, dtype=D, generator=g), torch.tensor([torch.nan]))
    )
    left = 15.0 + torch.rand(400, dtype=D, generator=g)
    magnitude = HistogramRatio.from_values(right)
    assert magnitude.edges[0].numel() == 31  # sqrt(900) bins
    assert (
        magnitude._bin(right)[:-1].min() == 0 and magnitude._bin(right)[:-1].max() == 29
    )
    assert magnitude._bin(right)[-1] == -1
    colour = HistogramRatio.from_values(right, left_values=left, bins=10)
    pairs = (right[:-1, None] - left[None, :]).reshape(-1)
    assert colour.edges[0].numel() == 11 and bool((colour._bin(pairs) >= 0).all())
    for bins in (0, 2.5, True):
        with pytest.raises(ValueError, match="bins must be a positive int"):
            HistogramRatio.from_values(right, bins=bins)  # type: ignore[arg-type]
    both = HistogramRatio.from_values(torch.stack((right, 2.0 * right), 1), bins=4)
    assert both._bin(torch.stack((right, 2.0 * right), 1)).max() == 15
    constant = HistogramRatio.from_values(torch.full((30,), 20.0, dtype=D))
    assert bool((constant._bin(torch.tensor([20.0], dtype=D)) >= 0).all())
    with pytest.raises(ValueError, match="without finite values"):
        HistogramRatio.from_values(torch.tensor([torch.nan]))
    with pytest.raises(ValueError, match="same dimensions"):
        HistogramRatio.from_values(right, left_values=torch.stack((left, left), 1))


@pytest.mark.parametrize("with_terms", [False, True])
def test_nway_per_row_epoch_catalogue_recovers_fast_mover(with_terms: bool) -> None:
    from torchsky.catalogs import associate_many
    from torchsky.wcs.catalog_state import CatalogState

    g = _gen(41)
    n = 400
    lon = 150 + torch.rand(n, generator=g, dtype=D) * 0.05
    lat = 2 + torch.rand(n, generator=g, dtype=D) * 0.05
    pm_e = torch.randn(n, generator=g, dtype=D) * 30
    pm_n = torch.randn(n, generator=g, dtype=D) * 30
    pm_e[0], pm_n[0] = -798.6, 10328.1
    cov = Astrometry.from_errors(
        torch.full((n,), 0.1, dtype=D), torch.full((n,), 0.1, dtype=D)
    ).cov
    cov[:, 2, 2] = cov[:, 3, 3] = 0.05**2
    cov[:, 2:4, :2] = cov[:, :2, 2:4] = 0.0
    cov[:, 2, 3] = cov[:, 3, 2] = 0.0
    primary = Catalog(
        lon=lon,
        lat=lat,
        epoch=2016.0,
        pm_lon_coslat_mas_yr=pm_e,
        pm_lat_mas_yr=pm_n,
        astrometry=Astrometry(cov),
    )
    state = CatalogState(
        lon=lon, lat=lat, epoch=2016.0, pm_lon_coslat_mas_yr=pm_e, pm_lat_mas_yr=pm_n
    )
    cats = [primary]
    for seed, (t_lo, t_hi) in ((43, (1997.0, 2001.0)), (44, (2010.0, 2011.0))):
        gg = _gen(seed)
        t = t_lo + (t_hi - t_lo) * torch.rand(n, generator=gg, dtype=D)
        true_pos = state.propagate(t)
        err = torch.randn(n, 2, generator=gg, dtype=D) * 80.0
        rlon, rlat = _offset(true_pos.lon, true_pos.lat, err[:, 0], err[:, 1])
        cats.append(
            Catalog(
                lon=rlon,
                lat=rlat,
                epoch=t,
                astrometry=Astrometry.from_errors(
                    torch.full((n,), 80.0, dtype=D), torch.full((n,), 80.0, dtype=D)
                ),
            )
        )
    terms = None
    if with_terms:
        # Colours against the primary: ~ -1 for the true pairs.
        gmag = 14 + 4 * torch.rand(n, generator=g, dtype=D)
        edges = [torch.linspace(-6, 6, 25, dtype=D)]
        terms = [
            (
                HistogramRatio(
                    gmag - 1 + 0.2 * torch.randn(n, generator=g, dtype=D),
                    edges,
                    left_values=gmag,
                ),
            )
            for _ in range(2)
        ]
    res = associate_many(
        cats, completeness=[0.95, 0.95], max_radius_arcsec=120.0, terms=terms
    )
    if terms is not None:
        # The learnt colour ratio favours the true colour.
        for (term,) in terms:
            lr = term.log_rho(torch.arange(n), torch.arange(n))
            assert float(lr.mean()) > 0.5
    best = res.members[res.best]
    assert best[0, 1] == 0 and best[0, 2] == 0  # Barnard-like star found in both
    assert float((best[:, 1] == torch.arange(n)).float().mean()) > 0.97
    assert float((best[:, 2] == torch.arange(n)).float().mean()) > 0.97


# ------------------------------------------------------------ exclusivity


def _exact_matching_marginals(li, rj, log_w, log_a):
    """Brute-force marginals of the partial one-to-one matching model."""
    import itertools

    n = int(log_a.numel())
    edges = list(zip(li.tolist(), rj.tolist()))
    options = [
        [None] + [e for e, (i, _) in enumerate(edges) if i == r] for r in range(n)
    ]
    z = 0.0
    marg = [0.0] * len(edges)
    none = [0.0] * n
    for combo in itertools.product(*options):
        used = [edges[e][1] for e in combo if e is not None]
        if len(used) != len(set(used)):
            continue
        w = math.exp(
            sum(
                float(log_w[e]) if e is not None else float(log_a[i])
                for i, e in enumerate(combo)
            )
        )
        z += w
        for i, e in enumerate(combo):
            if e is None:
                none[i] += w
            else:
                marg[e] += w
    return torch.tensor(marg, dtype=D) / z, torch.tensor(none, dtype=D) / z


def _random_graph(g: torch.Generator, n_left: int, n_right: int, tree: bool):
    if tree:  # forest: each left joins at most one existing right
        li, rj, r = [], [], 0
        for i in range(n_left):
            if r and float(torch.rand(1, generator=g)) < 0.7:
                li.append(i)
                rj.append(int(torch.randint(0, r, (1,), generator=g)))
            for _ in range(int(torch.randint(0, 3, (1,), generator=g))):
                li.append(i)
                rj.append(r)
                r += 1
    else:
        m = torch.rand(n_left, n_right, generator=g) < 0.5
        li, rj = (x.tolist() for x in torch.nonzero(m, as_tuple=True))
    li_t, rj_t = (
        torch.tensor(li, dtype=torch.int64),
        torch.tensor(rj, dtype=torch.int64),
    )
    order = torch.argsort(li_t * 1000 + rj_t)
    return li_t[order], rj_t[order]


def test_exclusive_marginals_exact_on_trees_and_bounded_on_loops() -> None:
    from torchsky.catalogs._exclusive import pairwise_exclusive

    g = _gen(41)
    worst_loop = 0.0
    for trial in range(120):
        tree = trial % 2 == 0
        li, rj = _random_graph(g, 5, 4, tree)
        if li.numel() == 0:
            continue
        log_w = torch.randn(li.numel(), generator=g, dtype=D) * 2.0
        log_a = torch.log(torch.rand(5, generator=g, dtype=D))
        post, p_none, _ = pairwise_exclusive(li, rj, log_w, log_a)
        ref, ref_none = _exact_matching_marginals(li, rj, log_w, log_a)
        err = max(
            float((post - ref).abs().max()), float((p_none - ref_none).abs().max())
        )
        if tree:
            assert err < 1e-12  # Bethe is exact on cycle-free graphs
        else:
            worst_loop = max(worst_loop, err)
        # Both sides are normalised: rows sum to one, columns to at most one.
        rows = torch.zeros(5, dtype=D).index_add(0, li, post) + p_none
        torch.testing.assert_close(rows, torch.ones(5, dtype=D))
        cols = torch.zeros(int(rj.max()) + 1, dtype=D).index_add(0, rj, post)
        assert float(cols.max()) <= 1.0 + 1e-12
    # Dense 5x4 random graphs are the hard case for the Bethe approximation.
    assert worst_loop < 0.15


def _brute_force_choices(owner, log_weight, source, n_owner):
    """Marginals over every joint choice in which no source is used twice."""
    import itertools

    hyps = [torch.nonzero(owner == i).flatten().tolist() for i in range(n_owner)]
    used = [{int(s) for s in row if s >= 0} for row in source]
    mass = [0.0] * int(owner.numel())
    total = 0.0
    for combo in itertools.product(*hyps):
        if sum(len(used[h]) for h in combo) != len(
            set().union(*(used[h] for h in combo))
        ):
            continue
        w = math.exp(sum(float(log_weight[h]) for h in combo))
        total += w
        for h in combo:
            mass[h] += w
    return torch.tensor(mass, dtype=D) / total


def _random_choices(g: torch.Generator, n_owner: int, n_cat: int, n_src: int):
    """Every combination of ``n_src`` sources per catalogue, or none, shuffled."""
    import itertools

    combos = list(itertools.product(range(-1, n_src), repeat=n_cat))
    source = torch.tensor(combos * n_owner, dtype=torch.int64)
    source = torch.where(source >= 0, source + n_src * torch.arange(n_cat), -1)
    owner = torch.repeat_interleave(torch.arange(n_owner), len(combos))
    log_weight = 4.0 * torch.randn(len(owner), generator=g, dtype=D)
    perm = torch.randperm(len(owner), generator=g)
    return owner[perm], log_weight[perm], source[perm]


def _choice_posterior(owner, log_weight, log_rho, n_owner):
    w = torch.exp(log_weight + log_rho)
    return w / torch.zeros(n_owner, dtype=D).index_add(0, owner, w)[owner]


@pytest.mark.parametrize(
    ("n_owner", "n_cat", "n_src"), [(2, 1, 2), (4, 1, 3), (3, 2, 2), (2, 3, 2)]
)
def test_exact_exclusive_marginals_match_brute_force(n_owner, n_cat, n_src) -> None:
    """Loops are exact too: several owners compete for the same sources."""
    from torchsky.catalogs._exclusive_exact import exact_log_rho

    g = _gen(101 + n_owner * n_cat)
    for _ in range(6):
        owner, logw, source = _random_choices(g, n_owner, n_cat, n_src)
        rho, solved = exact_log_rho(owner, logw, source, n_owner)
        assert bool(solved.all()) and float(rho.max()) <= 0.0
        torch.testing.assert_close(
            _choice_posterior(owner, logw, rho, n_owner),
            _brute_force_choices(owner, logw, source, n_owner),
            rtol=0,
            atol=1e-12,
        )


def test_exact_exclusive_marginals_leave_out_only_the_groups_too_large() -> None:
    from torchsky.catalogs._exclusive_exact import exact_log_rho

    g = _gen(102)
    big = _random_choices(g, 4, 1, 3)
    # A second group of two owners, one owner on its own, and one without rows.
    owner = torch.cat((big[0], torch.tensor([4, 4, 5, 5, 6, 6])))
    source = torch.cat((big[2], torch.tensor([[-1], [7], [-1], [7], [-1], [9]])))
    logw = torch.cat((big[1], torch.randn(6, generator=g, dtype=D)))
    full, solved = exact_log_rho(owner, logw, source, 8)
    assert bool(solved.all())
    part, solved = exact_log_rho(owner, logw, source, 8, max_edges=4)
    assert solved.tolist() == [False] * 4 + [True] * 4
    torch.testing.assert_close(part[-6:], full[-6:])
    assert float(part[:-6].abs().max()) == 0.0
    # Not one group can be started.
    none, solved = exact_log_rho(owner, logw, source, 8, max_edges=1)
    assert solved.tolist() == [False] * 6 + [True] * 2
    assert float(none.abs().max()) == 0.0
    # An owner that must take a contested source has no reference weight.
    _, solved = exact_log_rho(owner[-6:-2] - 4, logw[-6:-2], source[-6:-2].abs(), 2)
    assert solved.tolist() == [False, False]


def test_exact_exclusive_gradient_matches_finite_differences() -> None:
    from torchsky.catalogs._exclusive_exact import exact_log_rho

    owner, logw, source = _random_choices(_gen(103), 3, 2, 2)

    def f(log_weight):
        rho, _ = exact_log_rho(owner, log_weight, source, 3)
        return _choice_posterior(owner, log_weight, rho, 3)

    x = (0.5 * logw).requires_grad_(True)
    assert torch.autograd.gradcheck(f, (x,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_associate_posteriors_are_exact_where_rows_compete() -> None:
    """Two rows that share two candidates already make belief propagation
    inexact; the reported posteriors are the sums over all matchings."""
    asec = 1.0 / 3600.0
    left_x = torch.tensor([0.0, 0.7, 0.3, 60.0, 60.5], dtype=D) * asec
    right_x = torch.tensor([0.2, 0.6, 0.9, 60.1, 60.4], dtype=D) * asec

    def cat(x, mas):
        err = torch.full((len(x),), mas, dtype=D)
        return Catalog(
            lon=10.0 + x,
            lat=torch.zeros(len(x), dtype=D),
            epoch=2016.0,
            astrometry=Astrometry.from_errors(err, err, torch.zeros(len(x), dtype=D)),
        )

    out = associate(
        cat(left_x, 300.0),
        cat(right_x, 100.0),
        completeness=0.8,
        epoch=None,
        assign="none",
        max_radius_arcsec=5.0,
    )
    li, rj = out.left_index, out.right_index
    assert int(torch.bincount(rj).max()) >= 3
    log_w = torch.log(out.prior)[li] + out.log_lr
    ref, ref_none = _exact_matching_marginals(li, rj, log_w, torch.log1p(-out.prior))
    torch.testing.assert_close(out.posterior, ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(out.p_none, ref_none, rtol=0, atol=1e-12)


def test_exclusive_without_shared_rows_is_the_independent_posterior() -> None:
    from torchsky.catalogs._exclusive import pairwise_exclusive

    g = _gen(42)
    li = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.int64)
    rj = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
    log_w = torch.randn(6, generator=g, dtype=D)
    log_a = torch.log(torch.rand(3, generator=g, dtype=D))
    post, p_none, rho = pairwise_exclusive(li, rj, log_w, log_a)
    z = torch.exp(log_a).index_add(0, li, torch.exp(log_w))
    torch.testing.assert_close(post, torch.exp(log_w) / z[li])
    torch.testing.assert_close(p_none, torch.exp(log_a) / z)
    assert float(rho.abs().max()) == 0.0


def test_exclusive_gradient_matches_finite_differences() -> None:
    from torchsky.catalogs._exclusive import pairwise_exclusive

    g = _gen(43)
    li, rj = _random_graph(g, 5, 4, tree=False)
    log_a = torch.log(torch.rand(5, generator=g, dtype=D))

    def f(log_w):
        post, p_none, _ = pairwise_exclusive(li, rj, log_w, log_a)
        return torch.cat((post, p_none))

    log_w = (torch.randn(li.numel(), generator=g, dtype=D) * 2.0).requires_grad_(True)
    assert torch.autograd.gradcheck(f, (log_w,), eps=1e-6, atol=1e-6, rtol=1e-4)


def _crowded_scene(seed: int, n_left: int, frac: float, side: float = 0.05):
    """Dense precise left catalogue; shallow right one whose published errors
    are 2x too small (CatWISE-like in a bulge field)."""
    g = _gen(seed)
    lon = 150 + torch.rand(n_left, generator=g, dtype=D) * side
    lat = 2 + torch.rand(n_left, generator=g, dtype=D) * side
    src = torch.nonzero(torch.rand(n_left, generator=g) < frac, as_tuple=True)[0]
    n_bg = 300
    pub = 150.0 + 250.0 * torch.rand(len(src) + n_bg, generator=g, dtype=D)
    lon0 = torch.cat((lon[src], 150 + torch.rand(n_bg, generator=g, dtype=D) * side))
    lat0 = torch.cat((lat[src], 2 + torch.rand(n_bg, generator=g, dtype=D) * side))
    z = torch.randn(len(lon0), 2, generator=g, dtype=D) * (2.0 * pub)[:, None]
    rlon, rlat = _offset(lon0, lat0, z[:, 0], z[:, 1])
    truth = torch.full((len(lon0),), -1, dtype=torch.int64)
    truth[: len(src)] = src
    lerr = torch.full((n_left,), 3.0, dtype=D)
    left = Catalog(
        lon=lon, lat=lat, epoch=2016.0, astrometry=Astrometry.from_errors(lerr, lerr)
    )
    right = Catalog(
        lon=rlon, lat=rlat, epoch=2016.0, astrometry=Astrometry.from_errors(pub, pub)
    )
    box = MOC.from_polygon(
        [150, 150 + side, 150 + side, 150], [2, 2, 2 + side, 2 + side], max_order=18
    )
    return left, right, truth, box, len(src) / n_left


def test_exclusive_model_beats_independent_in_a_crowded_field() -> None:
    left, right, truth, box, frac = _crowded_scene(4, 5000, 0.3)
    out = {}
    for exclusive in (False, True):
        res = associate(
            left,
            right,
            gate_pvalue=1e-4,
            max_radius_arcsec=15.0,
            right_footprint=box,
            completeness="em",
            assign="none",
            calibrate="scale_floor",
            exclusive=exclusive,
        )
        ok = truth[res.right_index] == res.left_index
        p = res.posterior
        bins = torch.clamp((p * 10).long(), max=9)
        ece = sum(
            float((bins == b).double().mean())
            * abs(float(p[bins == b].mean()) - float(ok[bins == b].double().mean()))
            for b in range(10)
            if bool((bins == b).any())
        )
        out[exclusive] = (res.completeness, res.right_scale, ece, float(p[ok].sum()))
    comp, scale, ece, true_mass = out[True]
    assert abs(comp - frac) < 0.02
    assert abs(scale - 2.0) < 0.15
    assert ece < 0.015
    # Independent posteriors hand shared right rows to several left rows:
    # calibration is worse and less mass goes to the true pairs.
    assert abs(out[False][1] - 2.0) < 0.15  # both fit the error scale
    assert ece < out[False][2]
    assert true_mass > out[False][3]


def test_nway_exclusive_shares_no_source_mass() -> None:
    from torchsky.catalogs import associate_many

    cats, _, box = _triple_scene(27, 1500, 3000)
    res = associate_many(
        cats, footprints=[box] * 3, max_radius_arcsec=30, completeness=[0.8, 0.6]
    )
    for c in (1, 2):
        rows = res.members[:, c]
        on = rows >= 0
        mass = torch.zeros(len(cats[c]), dtype=D).index_add(
            0, rows[on], res.posterior[on]
        )
        assert float(mass.max()) <= 1.0 + 1e-9
    prim = torch.repeat_interleave(
        torch.arange(len(cats[0])), res.offsets[1:] - res.offsets[:-1]
    )
    total = torch.zeros(len(cats[0]), dtype=D).index_add(0, prim, res.posterior)
    torch.testing.assert_close(total, torch.ones(len(cats[0]), dtype=D))


def _four_catalogues(seed: int, n: int = 240, per_circle: float = 1.0):
    """One field in four catalogues, ``per_circle`` sources per 3 arcsec circle."""
    g = _gen(seed)
    side = math.sqrt(n * math.pi * 9.0 / per_circle) / 3600.0
    x, y = torch.rand(2, n, generator=g, dtype=D) * side
    cats = []
    for sigma in (1000.0, 300.0, 300.0, 300.0):  # mas
        seen = torch.rand(n, generator=g) < 0.9
        noise = torch.randn(2, n, generator=g, dtype=D) * sigma / 3.6e6 / 2**0.5
        err = torch.full((int(seen.sum()),), sigma / 2**0.5, dtype=D)
        astrometry = Astrometry.from_errors(err, err, torch.zeros_like(err))
        lon, lat = 10.0 + (x + noise[0])[seen], (y + noise[1])[seen]
        cats.append(Catalog(lon=lon, lat=lat, epoch=2016.0, astrometry=astrometry))
    return cats


def test_nway_belief_propagation_settles_in_crowded_fields(monkeypatch) -> None:
    """Anderson acceleration alone cycles forever on this field."""
    from torchsky.catalogs import associate_many, association

    def no_group(owner, log_weight, hyp_source, n_owner):
        return torch.zeros_like(log_weight), torch.zeros(n_owner, dtype=torch.bool)

    cats = _four_catalogues(8)
    kw = dict(max_radius_arcsec=3.0, completeness=[0.9] * 3)
    exact = associate_many(cats, **kw)
    monkeypatch.setattr(association, "exact_log_rho", no_group)
    approximate = associate_many(cats, **kw)
    for res in (exact, approximate):
        for c in (1, 2, 3):
            on = res.members[:, c] >= 0
            mass = torch.zeros(len(cats[c]), dtype=D).index_add(
                0, res.members[on, c], res.posterior[on]
            )
            assert float(mass.max()) <= 1.0 + 1e-9
    # Close to the exact sums, but not equal: the candidate graph has loops.
    err = (exact.posterior - approximate.posterior).abs()
    assert 1e-3 < float(err.max()) and float(err.mean()) < 0.02


def test_native_segment_lse_matches_torch_reference() -> None:
    from torchsky.catalogs._exclusive import _Segments, lse_excluding_self

    seg_obj = _Segments(torch.zeros(1, dtype=torch.int64), 1)
    if seg_obj.ext is None:
        pytest.skip("native extension not built")
    g = _gen(44)
    n_seg = 500
    seg = torch.randint(0, n_seg, (5000,), generator=g)
    x = torch.randn(5000, generator=g, dtype=D) * 30.0
    x[::17] = -math.inf  # absent weights
    x[1::23] = x[0]  # ties
    slack = torch.randn(n_seg, generator=g, dtype=D)
    segs = _Segments(seg, n_seg)
    for sl in (None, slack):
        ref = lse_excluding_self(x, seg, n_seg, sl)
        got = segs.lse_excl(x, sl)
        torch.testing.assert_close(got, ref, rtol=1e-13, atol=0.0, equal_nan=True)


def _crowded_pairwise_graph(seed: int, n_left: int, n_right: int, per_left: int):
    """Random pairwise candidate graph with shared right rows, sorted by left."""
    g = _gen(seed)
    li = torch.arange(n_left).repeat_interleave(per_left)
    rj = torch.randint(0, n_right, (li.numel(),), generator=g)
    key = torch.unique(li * n_right + rj)
    li, rj = key // n_right, key % n_right
    log_w = torch.randn(li.numel(), generator=g, dtype=D) * 3.0
    log_w[::29] = -math.inf  # zero-weight candidates
    log_a = torch.log(torch.rand(n_left, generator=g, dtype=D))
    return li, rj, log_w, log_a


def test_native_bp_sweep_matches_torch_reference() -> None:
    from torchsky.catalogs._exclusive import _prepare

    li, rj, log_w, log_a = _crowded_pairwise_graph(46, 3000, 2500, 4)
    n_left, k = 3000, int(li.numel())
    owner = torch.cat((li, torch.arange(n_left)))
    source = torch.cat((rj, torch.full((n_left,), -1, dtype=torch.int64)))
    graph = _prepare(owner, torch.arange(k + n_left)[:, None], owner, owner, source)
    if graph.native is None:
        pytest.skip("native extension not built")
    g = _gen(47)
    logw = torch.cat((log_w, log_a))[graph.hyp]
    n_msg = int(graph.msg_idx.numel())
    xs = (
        torch.zeros(n_msg, dtype=D),
        -torch.rand(n_msg, generator=g, dtype=D) * 5.0,
        -torch.rand(n_msg, generator=g, dtype=D) * 1e-3,
    )
    got = [graph.sweep(x, logw) for x in xs]
    # Results do not depend on the thread count (sweep and whole solve).
    solved = []
    for threads in (1, 3, 8):
        graph.threads = threads
        assert torch.equal(graph.sweep(xs[1], logw), got[1])
        solved.append(graph.solve(xs[0], logw, 1e-9, 2000, True))
    assert all(torch.equal(s, solved[0]) for s in solved)
    # Pure torch reference (without the native segment helper either).
    graph.groups.ext = graph.sources.ext = None
    for x, out in zip(xs, got):
        assert bool(torch.isfinite(out).all())
        ref = graph.sweep(x, logw, native=False)
        torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
    ref_solve = graph.solve(xs[0], logw, 1e-9, 2000, True, native=False)
    torch.testing.assert_close(solved[0], ref_solve, rtol=0.0, atol=1e-8)
    # The full fixed-point solve agrees too, within its tolerance.
    from torchsky.catalogs._exclusive import pairwise_exclusive

    post_n, none_n, rho_n = pairwise_exclusive(li, rj, log_w, log_a)
    cache: dict = {}
    pairwise_exclusive(li, rj, log_w, log_a, cache=cache)
    cache["prep"].native = None
    post_t, none_t, rho_t = pairwise_exclusive(li, rj, log_w, log_a, cache=cache)
    torch.testing.assert_close(rho_n, rho_t, rtol=0.0, atol=1e-8)
    torch.testing.assert_close(post_n, post_t, rtol=0.0, atol=1e-9)
    torch.testing.assert_close(none_n, none_t, rtol=0.0, atol=1e-9)


def test_fixed_calibration_transfers_from_a_fit() -> None:
    g = _gen(45)
    n = 3000
    lon = 150 + torch.rand(n, generator=g, dtype=D) * 0.2
    lat = 2 + torch.rand(n, generator=g, dtype=D) * 0.2
    pub = 100.0 + 100.0 * torch.rand(n, generator=g, dtype=D)
    z = torch.randn(n, 2, generator=g, dtype=D) * (2.0 * pub)[:, None]
    rlon, rlat = _offset(lon, lat, z[:, 0], z[:, 1])
    lerr = torch.full((n,), 20.0, dtype=D)
    left = Catalog(
        lon=lon, lat=lat, epoch=2016.0, astrometry=Astrometry.from_errors(lerr, lerr)
    )
    right = Catalog(
        lon=rlon, lat=rlat, epoch=2016.0, astrometry=Astrometry.from_errors(pub, pub)
    )
    kw = dict(gate_pvalue=1e-4, max_radius_arcsec=30.0, completeness=1.0, assign="none")
    fit = associate(left, right, calibrate="scale_floor", **kw)
    fixed = associate(
        left, right, right_scale=fit.right_scale, floor_mas2=fit.floor_mas2, **kw
    )
    assert fixed.right_scale == pytest.approx(fit.right_scale)
    torch.testing.assert_close(fixed.posterior, fit.posterior, rtol=1e-6, atol=1e-8)
    with pytest.raises(ValueError):
        associate(left, right, right_scale=-1.0, **kw)


@pytest.mark.parametrize("completeness", [[0.7, 0.6], "em"])
def test_nway_secondary_without_candidates_is_simply_absent(completeness) -> None:
    from torchsky.catalogs import associate_many

    cats, _, box = _triple_scene(31, 300, 600)
    far = cats[2]
    cats[2] = Catalog(
        lon=far.lon + 5.0, lat=far.lat, epoch=far.epoch, astrometry=far.astrometry
    )
    many = associate_many(cats, completeness=completeness, max_radius_arcsec=30)
    # No member of catalogue 2 can be gated, so no hypothesis uses it; the
    # remaining two-catalogue association is unaffected.
    assert bool((many.members[:, 2] < 0).all())
    pair = associate_many(
        cats[:2],
        completeness=[0.7] if completeness != "em" else "em",
        max_radius_arcsec=30,
    )
    present = many.members[:, 1] >= 0
    assert int(present.sum()) == int((pair.members[:, 1] >= 0).sum())


def test_nway_with_no_candidates_anywhere_gives_the_null_hypothesis() -> None:
    from torchsky.catalogs import associate_many

    cats, _, _ = _triple_scene(33, 200, 400)
    moved = [cats[0]] + [
        Catalog(lon=c.lon + 5.0, lat=c.lat, epoch=c.epoch, astrometry=c.astrometry)
        for c in cats[1:]
    ]
    many = associate_many(moved, completeness=[0.7, 0.6], max_radius_arcsec=30)
    n0 = int(cats[0].lon.numel())
    assert many.members.shape == (n0, 3)
    assert bool((many.members[:, 1:] < 0).all())
    torch.testing.assert_close(many.posterior, torch.ones(n0, dtype=torch.float64))
    assert float(many.p_any.abs().max()) == 0.0
    assert torch.equal(many.best, torch.arange(n0))


def test_nway_budget_handles_hypothesis_count_overflow() -> None:
    from torchsky.catalogs import associate_many

    cat = Catalog(
        lon=torch.tensor([42.0], dtype=D),
        lat=torch.tensor([0.0], dtype=D),
        astrometry=Astrometry.from_ellipse(
            torch.tensor([100.0], dtype=D),
            torch.tensor([100.0], dtype=D),
            torch.zeros(1, dtype=D),
        ),
    )
    result = associate_many(
        [cat] * 65, completeness=[0.5] * 64, budget=1, exclusive=False
    )
    assert result.offsets[1] > 0
    assert torch.isfinite(result.posterior).all()
    assert result.posterior.sum().item() == pytest.approx(1.0)
    assert 0 <= result.residual_mass.item() <= 1


def test_nway_zero_completeness_keeps_null_hypothesis() -> None:
    from torchsky.catalogs import associate_many

    cats, _, box = _triple_scene(35, 20, 40, keep=(1.0,))
    result = associate_many(cats, completeness=[0.0], footprints=[box, box])
    assert (result.members[:, 1] == -1).all()
    assert (result.posterior == 1).all()


def test_nway_completeness_follows_input_order_with_nonfirst_primary() -> None:
    from torchsky.catalogs import associate_many

    cats, _, box = _triple_scene(36, 20, 40, keep=(1.0,))
    result = associate_many(cats, primary=1, completeness=[0.6], footprints=[box, box])
    assert result.completeness == pytest.approx([0.6, 1.0])
    assert (result.members[:, 1] >= 0).all()


def _pure_torch_pairwise_graph(seed: int, device: str, dtype: torch.dtype):
    from torchsky.catalogs._exclusive import _prepare

    li, rj, log_w, log_a = _crowded_pairwise_graph(seed, 1500, 1200, 4)
    n_left, k = int(log_a.numel()), int(li.numel())
    owner = torch.cat((li, torch.arange(n_left))).to(device)
    source = torch.cat((rj, torch.full((n_left,), -1, dtype=torch.int64))).to(device)
    slot = torch.arange(k + n_left, device=device)[:, None]
    graph = _prepare(owner, slot, owner, owner, source)
    assert graph is not None
    graph.native = None
    graph.groups.ext = graph.sources.ext = None
    logw = torch.cat((log_w, log_a)).to(device=device, dtype=dtype)[graph.hyp]
    x0 = torch.zeros(int(graph.msg_idx.numel()), dtype=dtype, device=device)
    return graph, logw, x0


def test_anderson_step_traces_fullgraph() -> None:
    import torch._dynamo

    from torchsky.catalogs._exclusive import _anderson_start, _anderson_step

    graph, logw, x0 = _pure_torch_pairwise_graph(48, "cpu", D)

    def sweep(v):
        return graph.torch_sweep(v, logw)

    def step(state):
        return _anderson_step(sweep, state, tol=1e-9, memory=10, freeze=True)

    torch._dynamo.reset()
    compiled = torch.compile(step, backend="aot_eager", fullgraph=True)
    eager_state = _anderson_start(sweep, x0, 10)
    compiled_state = _anderson_start(sweep, x0, 10)
    for _ in range(4):
        eager_state = step(eager_state)
        compiled_state = compiled(compiled_state)
    for got, want in zip(compiled_state, eager_state):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    torch._dynamo.reset()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
def test_compiled_torch_bp_solve_matches_eager(device, monkeypatch) -> None:
    """Fixed-shape Anderson steps: compiled == eager, any host-check interval."""
    import torch._dynamo
    from torch._dynamo.testing import CompileCounterWithBackend

    from torchsky.catalogs import _exclusive

    dtype = D if device == "cpu" else torch.float32
    tol = 1e-9 if device == "cpu" else 1e-5
    # float32 on MPS is not a supported solve; it only exercises the device path.
    monkeypatch.setattr(_exclusive, "_F64", dtype)
    graph, logw, x0 = _pure_torch_pairwise_graph(49, device, dtype)
    ref = graph.solve(x0, logw, tol, 2000, True, native=False)
    sweeps = graph.last_sweeps
    assert sweeps > 3
    # MPS float scatters use atomics: run-to-run rounding differences.
    atol = 0.0 if device == "cpu" else 1e-5
    # Converged steps freeze: the host-check interval does not change the result.
    for every in (3, 7):
        got, n = _exclusive._anderson(
            lambda v: graph.sweep(v, logw, native=False),
            x0, tol, 2000, True, check_every=every,
        )  # fmt: skip
        assert n == sweeps or device != "cpu"
        torch.testing.assert_close(got, ref, rtol=0.0, atol=atol)
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("aot_eager")
    solve = torch.compile(
        lambda x, w: graph.solve(x, w, tol, 2000, True, native=False), backend=counter
    )
    got = solve(x0, logw)
    first = counter.frame_count
    got = solve(x0, logw)
    assert counter.frame_count == first  # no recompilation per step or call
    assert graph.last_sweeps == sweeps or device != "cpu"
    torch.testing.assert_close(got, ref, rtol=0.0, atol=max(atol, 1e-12))
    torch._dynamo.reset()
