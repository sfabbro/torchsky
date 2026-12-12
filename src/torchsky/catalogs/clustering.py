"""Angular pair counts, two-point correlations and clustering redshifts.

Weighted pair counts in angular annuli come from the exact zone index of
:class:`~torchsky.catalogs.SkyIndex`: great-circle separations in float64, no
approximate step, memory bounded by chunking the left sample. Counts are linear
in the weights and keep the autograd graph, so a weighted sample (pixel centres
weighted by a model's mass in a redshift bin, for example) can be differentiated
through.

Region labels (``region_of``) give exact leave-one-region-out jackknife
estimates: counts are kept per (left region, right region) pair and every pair
that touches the left-out region is removed.

Estimators: Davis & Peebles (1983) for cross-correlations with randoms of the
second sample, Landy & Szalay (1993) for autocorrelations, and the clustering
redshift ratio of Newman (2008), Menard et al. (2013) and Schmidt et al. (2013).
Equivalents: TreeCorr ``NNCorrelation`` (weighted counts, ``calculateXi``) and
Corrfunc ``DDtheta_mocks``. Only angular scales enter, so no fiducial cosmology
is assumed anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..device import _to
from .sky_index import SkyIndex, _coords

RegionOf = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class AngularCorrelation:
    """An angular two-point correlation in annuli, with jackknife errors.

    ``w`` ``[n_bins]``; with regions, ``jackknife`` ``[n_regions, n_bins]`` holds
    the leave-one-region-out estimates and ``covariance`` ``[n_bins, n_bins]``
    their jackknife covariance ``(R - 1) / R * sum_k (w_k - mean)(w_k - mean)^T``.
    """

    edges_arcsec: Tensor
    w: Tensor
    jackknife: Tensor | None = None
    covariance: Tensor | None = None


@dataclass(frozen=True)
class ClusteringRedshift:
    """Clustering redshift of an unknown sample on reference redshift slices.

    ``w_ur`` and ``w_rr`` ``[n_z]`` are the annulus-averaged cross- and reference
    autocorrelations; ``amplitude`` is ``w_ur / sqrt(dz * w_rr)`` (``w_ur`` when no
    reference randoms were given), proportional to ``n_u(z) b_u(z)`` times a smooth
    factor set by matter clustering in the annulus (see
    :func:`clustering_redshift`). ``jackknife`` and ``covariance`` refer to
    ``amplitude``.
    """

    z_edges: Tensor
    w_ur: Tensor
    w_rr: Tensor | None
    amplitude: Tensor
    jackknife: Tensor | None = None
    covariance: Tensor | None = None


def _edges(edges_arcsec, device: torch.device) -> Tensor:
    e = torch.as_tensor(edges_arcsec, dtype=torch.float64).reshape(-1).to(device)
    if e.numel() < 2 or not bool(torch.isfinite(e).all()) or bool((e[0] < 0).item()):
        raise ValueError("edges_arcsec must hold at least two finite values >= 0")
    if not bool((e[1:] > e[:-1]).all()):
        raise ValueError("edges_arcsec must be strictly increasing")
    return e


def _weights(w, n: int, device: torch.device, name: str) -> Tensor:
    if w is None:
        return torch.ones(n, dtype=torch.float64, device=device)
    t = torch.as_tensor(w).reshape(-1)
    if int(t.numel()) != n:
        raise ValueError(f"{name} must have one entry per row")
    t = _to(t, device=device, dtype=torch.float64)
    if n and not bool(torch.isfinite(t.detach()).all()):
        raise ValueError(f"{name} must be finite")
    return t


def _labels(
    region_of: RegionOf | None,
    n_regions: int | None,
    lon: Tensor,
    lat: Tensor,
) -> Tensor | None:
    if region_of is None:
        if n_regions is not None:
            raise ValueError("n_regions needs region_of")
        return None
    if n_regions is None or int(n_regions) < 2:
        raise ValueError("region_of needs n_regions >= 2")
    r = torch.as_tensor(region_of(lon, lat)).reshape(-1).to(lon.device)
    if r.numel() != lon.numel() or r.is_floating_point():
        raise ValueError("region_of must return one integer label per row")
    r = r.long()
    if r.numel() and bool(((r < 0) | (r >= int(n_regions))).any()):
        raise ValueError("region labels must lie in [0, n_regions)")
    return r


def _classes(label, n, rows: int, device: torch.device, name: str) -> Tensor | None:
    """Integer class per row in ``[0, n)``, or ``None`` when no label is given."""
    if label is None:
        if n is not None:
            raise ValueError(f"n_{name}s needs {name}")
        return None
    if n is None or int(n) < 1:
        raise ValueError(f"{name} needs n_{name}s >= 1")
    t = torch.as_tensor(label).reshape(-1)
    if int(t.numel()) != rows or t.is_floating_point() or t.dtype == torch.bool:
        raise ValueError(f"{name} must hold one integer per row")
    t = _to(t, device=device, dtype=torch.long)
    if rows and bool(((t < 0) | (t >= int(n))).any()):
        raise ValueError(f"{name} values must lie in [0, n_{name}s)")
    return t


def angular_pair_counts(
    left_lon_deg: Tensor,
    left_lat_deg: Tensor,
    right_lon_deg: Tensor,
    right_lat_deg: Tensor,
    edges_arcsec,
    *,
    left_weight: Tensor | None = None,
    right_weight: Tensor | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    left_label: Tensor | None = None,
    n_left_labels: int | None = None,
    right_label: Tensor | None = None,
    n_right_labels: int | None = None,
    same: bool = False,
    separation_power: float = 0.0,
    index: SkyIndex | None = None,
    chunk_size: int = 16384,
) -> Tensor:
    """Weighted pair counts ``sum w_left[i] w_right[j] (theta_ij / e_0)^-p`` in annuli.

    Bin ``k`` holds pairs with ``edges[k] <= theta < edges[k + 1]``. Returns float64
    ``[n_bins]``, or ``[n_regions, n_regions, n_bins]`` (left region, right region)
    with ``region_of``. ``left_label`` and ``right_label`` (integers in
    ``[0, n_left_labels)`` and ``[0, n_right_labels)``) split the counts by sample
    in one pass over the pairs, adding leading axes ``[n_left_labels,
    n_right_labels, ...]`` (each only when given): reference redshift slices
    against tomographic bins share every pair search and every random.
    ``same=True`` declares the right sample to be the left one:
    ``i == j`` is dropped and each unordered pair counts twice (ordered pairs).
    ``separation_power`` ``p`` weights pairs by ``(theta / edges[0])^-p`` (Menard
    et al. 2013 use ``p ~ 1`` to raise the signal to noise); it needs
    ``edges[0] > 0``. ``index`` is a prebuilt :class:`SkyIndex` of the right
    sample. Weights may require gradients; counts stay on their graph.
    MPS inputs are counted on the CPU in float64.
    """
    lon, lat = _coords(left_lon_deg, left_lat_deg, None)
    rlon, rlat = _coords(right_lon_deg, right_lat_deg, lon.device)
    dev = lon.device
    e = _edges(edges_arcsec, dev)
    p = float(separation_power)
    if not math.isfinite(p) or (p != 0.0 and float(e[0]) <= 0.0):
        raise ValueError("separation_power needs finite p and edges[0] > 0")
    if int(chunk_size) < 1:
        raise ValueError("chunk_size must be >= 1")
    if same and not (
        lon.shape == rlon.shape and torch.equal(lon, rlon) and torch.equal(lat, rlat)
    ):
        raise ValueError("same=True needs identical left and right positions")
    n, m = int(lon.numel()), int(rlon.numel())
    wl = _weights(left_weight, n, dev, "left_weight")
    wr = _weights(right_weight, m, dev, "right_weight")
    rl = _labels(region_of, n_regions, lon, lat)
    rr = None if rl is None else _labels(region_of, n_regions, rlon, rlat)
    cl = _classes(left_label, n_left_labels, n, dev, "left_label")
    cr = _classes(right_label, n_right_labels, m, dev, "right_label")
    nb = int(e.numel()) - 1
    # _labels and _classes reject a count without its labels and labels without a count.
    nr = 1 if n_regions is None else int(n_regions)
    n_ll = 1 if n_left_labels is None else int(n_left_labels)
    n_rl = 1 if n_right_labels is None else int(n_right_labels)
    shape = (
        *(() if cl is None else (n_ll,)),
        *(() if cr is None else (n_rl,)),
        *(() if rl is None else (nr, nr)),
        nb,
    )
    out = torch.zeros(math.prod(shape), dtype=torch.float64, device=dev)
    if n == 0 or m == 0:
        return out.reshape(shape)
    if index is None:
        index = SkyIndex.build(rlon, rlat, zone_height_deg=float(e[-1]) / 3600.0)
    elif len(index) != m:
        raise ValueError("index was built for a different right sample")
    top = float(e[-1])
    for s in range(0, n, int(chunk_size)):
        res = index.query_within(lon[s : s + chunk_size], lat[s : s + chunk_size], top)
        li = res.left_index.to(dev) + s
        rj = res.right_index.to(dev)
        sep = _to(res.separation_arcsec, device=dev, dtype=torch.float64)
        keep = (sep >= e[0]) & (sep < e[-1])
        if same:
            keep &= li != rj
        li, rj, sep = li[keep], rj[keep], sep[keep]
        if li.numel() == 0:
            continue
        b = torch.bucketize(sep, e, right=True) - 1
        pw = wl[li] * wr[rj]
        if p != 0.0:
            pw = pw * (sep / e[0]).pow(-p)
        stride = nb
        if rl is not None and rr is not None:
            b = (rl[li] * nr + rr[rj]) * nb + b
            stride *= nr * nr
        if cr is not None:
            b = cr[rj] * stride + b
            stride *= n_rl
        if cl is not None:
            b = cl[li] * stride + b
        out = out.index_add(0, b, pw)
    return out.reshape(shape)


def _leave_one_out(counts: Tensor) -> Tensor:
    """``[..., R, R, B]`` region-pair counts -> ``[R, ..., B]`` totals without region ``k``."""
    total = counts.sum((-3, -2)).unsqueeze(-2)
    row, col = counts.sum(-2), counts.sum(-3)
    diag = torch.diagonal(counts, dim1=-3, dim2=-2).transpose(-1, -2)
    return (total - row - col + diag).movedim(-2, 0)


def _sums(w: Tensor, r: Tensor | None, n_regions: int | None):
    """Total weight and weight squared, and their leave-one-region-out values."""
    tot, sq = w.sum(), (w * w).sum()
    if r is None:
        return tot, sq, None, None
    if n_regions is None:
        raise ValueError("region labels need n_regions")
    per = torch.zeros(int(n_regions), dtype=w.dtype, device=w.device)
    per_sq = torch.zeros_like(per)
    per = per.index_add(0, r, w)
    per_sq = per_sq.index_add(0, r, w * w)
    return tot, sq, tot - per, sq - per_sq


def _jackknife(est: Tensor | None) -> Tensor | None:
    if est is None:
        return None
    r = est.shape[0]
    d = est - est.mean(0, keepdim=True)
    return (r - 1) / r * d.transpose(0, 1) @ d


def _sample(lon, lat, weight, region_of, n_regions, device, name):
    lo, la = _coords(lon, lat, device)
    w = _weights(weight, int(lo.numel()), lo.device, f"{name} weight")
    return lo, la, w, _labels(region_of, n_regions, lo, la)


def angular_cross_correlation(
    data_lon_deg: Tensor,
    data_lat_deg: Tensor,
    other_lon_deg: Tensor,
    other_lat_deg: Tensor,
    randoms_lon_deg: Tensor,
    randoms_lat_deg: Tensor,
    edges_arcsec,
    *,
    data_weight: Tensor | None = None,
    other_weight: Tensor | None = None,
    randoms_weight: Tensor | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    separation_power: float = 0.0,
    other_index: SkyIndex | None = None,
    randoms_index: SkyIndex | None = None,
) -> AngularCorrelation:
    """Davis-Peebles cross-correlation ``w = (D1 D2 / W1 W2) / (D1 R2 / W1 W_R) - 1``.

    The randoms sample the footprint and selection of the *other* sample, so the
    data sample's own selection never needs randoms (useful when it is a
    spectroscopic reference with a complex selection). Weights and regions as in
    :func:`angular_pair_counts`; with ``region_of`` the jackknife removes the
    region from all three samples. ``other_index`` and ``randoms_index`` are
    prebuilt :class:`SkyIndex` objects of the other sample and its randoms, for
    repeated calls against many data samples.
    """
    dev = _coords(data_lon_deg, data_lat_deg, None)[0].device
    d1 = _sample(
        data_lon_deg, data_lat_deg, data_weight, region_of, n_regions, dev, "data"
    )
    d2 = _sample(
        other_lon_deg, other_lat_deg, other_weight, region_of, n_regions, dev, "other"
    )
    r2 = _sample(
        randoms_lon_deg,
        randoms_lat_deg,
        randoms_weight,
        region_of,
        n_regions,
        dev,
        "randoms",
    )
    kw = {
        "region_of": region_of,
        "n_regions": n_regions,
        "separation_power": separation_power,
    }
    dd = angular_pair_counts(d1[0], d1[1], d2[0], d2[1], edges_arcsec, left_weight=d1[2],
                             right_weight=d2[2], index=other_index, **kw)  # fmt: skip
    dr = angular_pair_counts(d1[0], d1[1], r2[0], r2[1], edges_arcsec, left_weight=d1[2],
                             right_weight=r2[2], index=randoms_index, **kw)  # fmt: skip
    w2, _, w2_k, _ = _sums(d2[2], d2[3], n_regions)
    wr, _, wr_k, _ = _sums(r2[2], r2[3], n_regions)
    e = _edges(edges_arcsec, dev)
    if wr_k is None or w2_k is None:  # no region_of
        return AngularCorrelation(e, dd * wr / (dr * w2) - 1.0)
    w = dd.sum((0, 1)) * wr / (dr.sum((0, 1)) * w2) - 1.0
    jk = _leave_one_out(dd) * wr_k[:, None] / (_leave_one_out(dr) * w2_k[:, None]) - 1.0
    return AngularCorrelation(e, w, jk, _jackknife(jk))


def _landy_szalay(dd, dr, rr, d, r, n_regions, edges) -> AngularCorrelation:
    """Landy-Szalay from counts (``[B]`` or ``[R, R, B]``) and samples ``d``, ``r``."""
    wd, sd, wd_k, sd_k = _sums(d[2], d[3], n_regions)
    wr, sr, wr_k, sr_k = _sums(r[2], r[3], n_regions)

    def ls(dd_, dr_, rr_, wd_, sd_, wr_, sr_):
        rrn = rr_ / (wr_ * wr_ - sr_)
        return (dd_ / (wd_ * wd_ - sd_) - 2.0 * dr_ / (wd_ * wr_) + rrn) / rrn

    if wd_k is None or sd_k is None or wr_k is None or sr_k is None:  # no regions
        return AngularCorrelation(edges, ls(dd, dr, rr, wd, sd, wr, sr))
    w = ls(dd.sum((0, 1)), dr.sum((0, 1)), rr.sum((0, 1)), wd, sd, wr, sr)
    jk = ls(_leave_one_out(dd), _leave_one_out(dr), _leave_one_out(rr),
            wd_k[:, None], sd_k[:, None], wr_k[:, None], sr_k[:, None])  # fmt: skip
    return AngularCorrelation(edges, w, jk, _jackknife(jk))


def angular_auto_correlation(
    data_lon_deg: Tensor,
    data_lat_deg: Tensor,
    randoms_lon_deg: Tensor,
    randoms_lat_deg: Tensor,
    edges_arcsec,
    *,
    data_weight: Tensor | None = None,
    randoms_weight: Tensor | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    separation_power: float = 0.0,
) -> AngularCorrelation:
    """Landy-Szalay autocorrelation ``w = (DD - 2 DR + RR) / RR`` (normalised counts).

    ``DD`` and ``RR`` are ordered pairs without self pairs, normalised by
    ``W^2 - sum w^2``; ``DR`` by ``W W_R``. Weights and regions as in
    :func:`angular_pair_counts`.
    """
    dev = _coords(data_lon_deg, data_lat_deg, None)[0].device
    d = _sample(
        data_lon_deg, data_lat_deg, data_weight, region_of, n_regions, dev, "data"
    )
    r = _sample(randoms_lon_deg, randoms_lat_deg, randoms_weight, region_of, n_regions,
                dev, "randoms")  # fmt: skip
    kw = {"region_of": region_of, "n_regions": n_regions,
          "separation_power": separation_power}  # fmt: skip
    dd = angular_pair_counts(d[0], d[1], d[0], d[1], edges_arcsec, left_weight=d[2],
                             right_weight=d[2], same=True, **kw)  # fmt: skip
    dr = angular_pair_counts(d[0], d[1], r[0], r[1], edges_arcsec, left_weight=d[2],
                             right_weight=r[2], **kw)  # fmt: skip
    rr = angular_pair_counts(r[0], r[1], r[0], r[1], edges_arcsec, left_weight=r[2],
                             right_weight=r[2], same=True, **kw)  # fmt: skip
    return _landy_szalay(dd, dr, rr, d, r, n_regions, _edges(edges_arcsec, dev))


def _ratio(w_ur: Tensor, w_rr: Tensor, dz: Tensor) -> Tensor:
    """``w_ur / sqrt(dz w_rr)``, NaN where ``w_rr <= 0``."""
    safe = (dz * w_rr).clamp_min(1e-300)
    return torch.where(w_rr > 0, w_ur / torch.sqrt(safe), torch.nan)


def _label_sums(
    w: Tensor,
    label: Tensor | None,
    n_labels: int,
    region: Tensor | None,
    n_regions: int | None,
):
    """Weight per label ``[S]`` and, with regions, without each region ``[R, S]``."""
    lab = torch.zeros_like(w, dtype=torch.long) if label is None else label
    tot = torch.zeros(n_labels, dtype=w.dtype, device=w.device).index_add(0, lab, w)
    if region is None:
        return tot, None
    if n_regions is None:
        raise ValueError("region labels need n_regions")
    nr = int(n_regions)
    per = torch.zeros(n_labels * nr, dtype=w.dtype, device=w.device)
    per = per.index_add(0, lab * nr + region, w).reshape(n_labels, nr)
    return tot, (tot[:, None] - per).transpose(0, 1)


def clustering_redshift(
    unknown_lon_deg: Tensor,
    unknown_lat_deg: Tensor,
    unknown_randoms_lon_deg: Tensor,
    unknown_randoms_lat_deg: Tensor,
    reference_lon_deg: Tensor,
    reference_lat_deg: Tensor,
    reference_z: Tensor,
    z_edges,
    theta_arcsec: tuple[float, float] = (30.0, 180.0),
    *,
    reference_randoms_lon_deg: Tensor | None = None,
    reference_randoms_lat_deg: Tensor | None = None,
    unknown_weight: Tensor | None = None,
    unknown_randoms_weight: Tensor | None = None,
    reference_weight: Tensor | None = None,
    reference_randoms_weight: Tensor | None = None,
    unknown_label: Tensor | None = None,
    n_unknown_labels: int | None = None,
    region_of: RegionOf | None = None,
    n_regions: int | None = None,
    separation_power: float = 1.0,
    chunk_size: int = 16384,
) -> ClusteringRedshift:
    """Redshift distribution of an unknown sample from its clustering with a reference.

    For every reference slice ``z_edges[k] <= z < z_edges[k + 1]``: ``w_ur`` is the
    Davis-Peebles cross-correlation of the slice with the unknown sample (randoms
    of the unknown sample), averaged over one annulus ``theta_arcsec`` with pair
    weights ``theta^-separation_power``; ``w_rr`` is the slice's Landy-Szalay
    autocorrelation over the same annulus (needs reference randoms, which sample
    the reference footprint and selection). Reference rows outside ``z_edges``
    are ignored.

    In the Limber approximation, for top-hat slices of width ``dz``,
    ``w_ur = n_u(z) b_u b_r A(z)`` and ``w_rr = b_r^2 A(z) / dz``, where ``A(z)`` is
    the matter clustering projected onto the annulus. So
    ``amplitude = w_ur / sqrt(dz w_rr) = n_u(z) b_u(z) sqrt(A(z))``: the reference
    bias cancels and slice widths may differ. ``b_u(z) sqrt(A(z))`` is smooth and
    is left to a nuisance (e.g. a power law in ``1 + z``); no fiducial cosmology is
    assumed because only angular scales enter. A slice with ``w_rr <= 0`` gets NaN.
    Without reference randoms ``amplitude`` is ``w_ur`` (reference bias and
    ``A(z)`` left in). The unknown sample's weights may carry gradients.

    ``unknown_label`` (integers in ``[0, n_unknown_labels)``) splits the unknown
    sample into tomographic bins that share the randoms and one pass over the
    pairs; ``w_ur`` and ``amplitude`` are then ``[n_unknown_labels, n_z]``,
    ``jackknife`` ``[n_regions, n_unknown_labels, n_z]`` and ``covariance`` that
    of ``amplitude.reshape(-1)``. Every bin needs a nonzero total weight.
    ``chunk_size`` bounds the reference rows searched at once (pairs held in
    memory scale with it times the neighbours within ``theta_arcsec[1]``).
    """
    lo, hi = (float(t) for t in theta_arcsec)
    if not 0.0 < lo < hi:
        raise ValueError("theta_arcsec must be (min, max) with 0 < min < max")
    edges = (lo, hi)
    ze = torch.as_tensor(z_edges, dtype=torch.float64).reshape(-1)
    if ze.numel() < 2 or not bool((ze[1:] > ze[:-1]).all()):
        raise ValueError("z_edges must be strictly increasing with at least two values")
    has_rr = reference_randoms_lon_deg is not None
    if has_rr != (reference_randoms_lat_deg is not None):
        raise ValueError("pass both reference randoms coordinates or neither")
    rlon, rlat = _coords(reference_lon_deg, reference_lat_deg, None)
    dev = rlon.device
    z = _to(torch.as_tensor(reference_z).reshape(-1), device=dev, dtype=torch.float64)
    if z.numel() != rlon.numel():
        raise ValueError("reference_z must have one entry per reference row")
    wref = _weights(reference_weight, int(rlon.numel()), dev, "reference_weight")
    ze = ze.to(dev)
    nz = int(ze.numel()) - 1
    inside = (z >= ze[0]) & (z < ze[-1])
    rlon, rlat, z, wref = rlon[inside], rlat[inside], z[inside], wref[inside]
    zk = torch.bucketize(z, ze, right=True) - 1
    per_slice = torch.bincount(zk, minlength=nz)
    for k in range(nz):
        if int(per_slice[k]) == 0:
            raise ValueError(
                f"reference slice {k} ({float(ze[k]):g}-{float(ze[k + 1]):g}) is empty"
            )
    kw = {"region_of": region_of, "n_regions": n_regions,
          "separation_power": separation_power, "chunk_size": chunk_size}  # fmt: skip
    u = _sample(unknown_lon_deg, unknown_lat_deg, unknown_weight, region_of,
                n_regions, dev, "unknown")  # fmt: skip
    ra = _sample(unknown_randoms_lon_deg, unknown_randoms_lat_deg,
                 unknown_randoms_weight, region_of, n_regions, dev, "unknown randoms")  # fmt: skip
    if u[0].numel() == 0 or ra[0].numel() == 0:
        raise ValueError("the unknown sample and its randoms must not be empty")
    labelled = unknown_label is not None
    ul = _classes(unknown_label, n_unknown_labels, int(u[0].numel()), dev,
                  "unknown_label")  # fmt: skip
    ns = 1 if n_unknown_labels is None else int(n_unknown_labels)
    w_u, w_u_k = _label_sums(u[2], ul, ns, u[3], n_regions)
    if bool((w_u.detach() == 0).any()):
        raise ValueError("every unknown bin needs a nonzero total weight")
    w_r, w_r_k = _label_sums(ra[2], None, 1, ra[3], n_regions)
    # one pass over the pairs for every (slice, bin); DR does not depend on the bin
    du = angular_pair_counts(rlon, rlat, u[0], u[1], edges, left_weight=wref,
                             right_weight=u[2], left_label=zk, n_left_labels=nz,
                             right_label=ul, n_right_labels=n_unknown_labels, **kw)  # fmt: skip
    dr = angular_pair_counts(rlon, rlat, ra[0], ra[1], edges, left_weight=wref,
                             right_weight=ra[2], left_label=zk, n_left_labels=nz, **kw)  # fmt: skip
    if not labelled:
        du = du.unsqueeze(1)
    # Davis-Peebles: the reference weights cancel; w_ur [S, K]
    regions = region_of is not None
    du_t = du.sum((-3, -2)) if regions else du
    dr_t = dr.sum((-3, -2)) if regions else dr
    w_ur = (du_t[..., 0] * w_r[0] / (dr_t[:, None, 0] * w_u[None, :]) - 1.0).T
    jk_ur = None
    if w_r_k is not None and w_u_k is not None:  # regions: [R, K, S] -> [R, S, K]
        jk_ur = (
            _leave_one_out(du)[..., 0] * w_r_k[:, None, :1]
            / (_leave_one_out(dr)[..., 0][:, :, None] * w_u_k[:, None, :])
            - 1.0
        ).transpose(1, 2)  # fmt: skip
    w_rr = amp = jk = None
    if has_rr:
        rr_s = _sample(reference_randoms_lon_deg, reference_randoms_lat_deg,
                       reference_randoms_weight, region_of, n_regions, dev, "randoms")  # fmt: skip
        if rr_s[0].numel() == 0:
            raise ValueError("reference randoms must not be empty")
        kw_rr = {
            **kw,
            "index": SkyIndex.build(rr_s[0], rr_s[1], zone_height_deg=hi / 3600.0),
        }
        rr_counts = angular_pair_counts(rr_s[0], rr_s[1], rr_s[0], rr_s[1], edges,
                                        left_weight=rr_s[2], right_weight=rr_s[2],
                                        same=True, **kw_rr)  # fmt: skip
        dr_ref = angular_pair_counts(rlon, rlat, rr_s[0], rr_s[1], edges, left_weight=wref,
                                     right_weight=rr_s[2], left_label=zk,
                                     n_left_labels=nz, **kw_rr)  # fmt: skip
        e = _edges(edges, dev)
        reg = None if not regions else _labels(region_of, n_regions, rlon, rlat)
        rr_w, rr_jk = [], []
        for k in range(nz):
            sel = zk == k
            ds = (rlon[sel], rlat[sel], wref[sel], None if reg is None else reg[sel])
            dd = angular_pair_counts(ds[0], ds[1], ds[0], ds[1], edges, left_weight=ds[2],
                                     right_weight=ds[2], same=True, **kw)  # fmt: skip
            ls = _landy_szalay(dd, dr_ref[k], rr_counts, ds, rr_s, n_regions, e)
            rr_w.append(ls.w[0])
            rr_jk.append(None if ls.jackknife is None else ls.jackknife[:, 0])
        w_rr = torch.stack(rr_w)
        dz = ze[1:] - ze[:-1]
        amp = _ratio(w_ur, w_rr, dz)
        if jk_ur is not None:
            jk = _ratio(jk_ur, torch.stack(rr_jk, 1)[:, None, :], dz)
    else:
        amp, jk = w_ur, jk_ur
    if not labelled:
        w_ur, amp = w_ur[0], amp[0]
        jk = None if jk is None else jk[:, 0]
    return ClusteringRedshift(
        z_edges=ze,
        w_ur=w_ur,
        w_rr=w_rr,
        amplitude=amp,
        jackknife=jk,
        covariance=None if jk is None else _jackknife(jk.reshape(jk.shape[0], -1)),
    )


__all__ = [
    "AngularCorrelation",
    "ClusteringRedshift",
    "angular_auto_correlation",
    "angular_cross_correlation",
    "angular_pair_counts",
    "clustering_redshift",
]
