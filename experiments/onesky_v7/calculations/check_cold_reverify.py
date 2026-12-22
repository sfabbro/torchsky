"""Cold re-verification of onesky.md section 2 (version 6), 27 November 2026.

The five earlier scripts in this folder were re-run first and reproduce the numbers the document quotes.
Each block below tests a statement of section 2 that those scripts did NOT test, on the smallest case that can break it.
Nothing here fits data. Run: PYTHONNOUSERSITE=1 pixi run -e test -- python experiments/onesky_v7/calculations/check_cold_reverify.py
"""

from math import erf

import numpy as np

rng = np.random.default_rng(7)
pinv = np.linalg.pinv


def eig_range(mat, rows, scale, rel=1e-9):
    """The document's range test (section 2.17): eigenvalues at or below rel*scale are zero; a row is determined
    when it has no component on those eigenvectors. Returns one flag per row, and the pseudo-inverse."""
    val, vec = np.linalg.eigh((mat + mat.T) / 2)
    keep = val > rel * scale
    flags = np.linalg.norm(rows @ vec[:, ~keep], axis=1) < 1e-6 * np.maximum(
        1.0, np.linalg.norm(rows, axis=1)
    )
    return flags, (vec[:, keep] / val[keep]) @ vec[:, keep].T


def gauss(u, c, s):
    return np.exp(-0.5 * ((u - c) / s) ** 2) / (s * np.sqrt(2 * np.pi))


# ---------------------------------------------------------------------------------------------------------------------
print("A. The measurement of record, (F12) to (F14)")

# A1. A channel is (cell, interval of redshift, latent). One cell, unit noise, no instrument freedom at all.
#     Columns: band fluxes of latent k spread over redshift interval Z, each with unit integral over the covered domain D.
u = np.linspace(np.log(0.55), np.log(5.3), 2400)
du = u[1] - u[0]


def latents(K):
    out = []
    for _ in range(K):
        s = np.zeros_like(u_rest)
        for c in rng.uniform(np.log(0.08), np.log(5.0), 14):  # broad elements
            s += rng.uniform(0.2, 1.0) * gauss(u_rest, c, rng.uniform(0.08, 0.3))
        for c in rng.uniform(np.log(0.1), np.log(3.0), 6):  # narrow elements
            s += rng.uniform(0.05, 0.3) * gauss(u_rest, c, 0.004)
        out.append(s)
    return np.array(out)


u_rest = np.linspace(np.log(0.05), np.log(5.3), 6000)


def design(bands, K, n_z, z_max=3.0):
    """bands: (n_band, len(u)) responses. Returns (n_band, K*n_z) and the mask of D."""
    in_d = bands.sum(axis=0) > 1e-3 * bands.max()
    lat = latents(K)
    edges = np.linspace(0.0, z_max, n_z + 1)
    cols = []
    for k in range(K):
        for a, b in zip(edges[:-1], edges[1:]):
            spec = np.mean(
                [
                    np.interp(u - np.log1p(z), u_rest, lat[k], left=0.0, right=0.0)
                    for z in np.linspace(a, b, 9)
                ],
                axis=0,
            )
            spec = spec / (
                spec[in_d].sum() * du
            )  # unit integral over D: "light that arrives"
            cols.append(bands @ spec * du)
    return np.array(cols).T


nircam = np.array(
    [
        gauss(u, np.log(c), w)
        for c, w in (
            (0.90, 0.09),
            (1.50, 0.09),
            (2.00, 0.10),
            (2.77, 0.10),
            (3.56, 0.10),
            (4.44, 0.10),
        )
    ]
)
spherex = np.array(
    [gauss(u, c, 0.012) for c in np.linspace(np.log(0.75), np.log(5.0), 102)]
)
for name, bands, K, n_z in (
    ("6 broad bands, K=2, 3 intervals of redshift (6 channels)", nircam, 2, 3),
    ("6 broad bands, K=4, 8 intervals (32 channels)", nircam, 4, 8),
    ("6 broad bands, K=16, 8 intervals (128 channels)", nircam, 16, 8),
    ("102 narrow channels, K=4, 8 intervals (32 channels)", spherex, 4, 8),
    ("102 narrow channels, K=6, 16 intervals (96 channels)", spherex, 6, 16),
    ("102 narrow channels, K=16, 16 intervals (256 channels)", spherex, 16, 16),
):
    m = design(bands, K, n_z)
    norm = np.linalg.norm(m, axis=0)
    m = m / norm  # equilibrated, so the cut is not a matter of units
    info = m.T @ m
    n = info.shape[0]
    flags, inv = eig_range(info, np.eye(n), 1.0)
    total_ok, _ = eig_range(
        info, (1 / norm)[None, :], 1.0
    )  # the cell's light summed over intervals and latents
    infl = np.sqrt(np.median(np.diag(inv)[flags])) if flags.any() else np.nan
    print(
        f"   A1 {name}: rank {np.linalg.matrix_rank(info, tol=1e-9)}, channels determined {flags.sum()} of {n};"
        f" total over channels determined: {bool(total_ok[0])}; median error inflation of a determined channel {infl:.3g}"
    )

# A2. The estimate of a coarse cell assumes light spread like the probe. With unequal noise it is a weighted mean.
#     Exception, exact: when the variance is a sum of the model's own columns (photon noise of modelled light on a flat
#     level), weighted residuals at right angles to those columns have zero plain sum, so the cell's light is conserved.
#     Masks and uneven coverage are not of that form.
var = np.array([1.0, 1.0, 1.0, 4.0])
share = 4 * (1 / var) / (1 / var).sum()
print(
    f"   A2 a 2 x 2 cell with noise variances {var.tolist()}: a unit of light in each pixel is counted as {np.round(share, 3).tolist()}"
)
n_pix = 64
yy, xx = np.mgrid[:n_pix, :n_pix] - (n_pix - 1) / 2
atom = np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
atom /= atom.sum()
halo = np.exp(-(xx**2 + yy**2) / (2 * 6.0**2))
halo /= (
    halo.sum()
)  # faint light that is not in the model, one unit, clustered on the bright atom
cols = np.stack(
    [atom.ravel(), np.full(n_pix * n_pix, 1.0 / n_pix**2)], axis=1
)  # the atom that exists, and the cell's probe
for label, v in (
    ("uniform noise", np.ones_like(atom)),
    ("photon noise of the atom, peak 10 x the level", 1 + 10 * atom / atom.max()),
    ("photon noise of the atom, peak 1,000 x the level", 1 + 1000 * atom / atom.max()),
    ("core masked out to 4 pixels", np.where(xx**2 + yy**2 < 16, np.inf, 1.0)),
    ("core masked out to 8 pixels", np.where(xx**2 + yy**2 < 64, np.inf, 1.0)),
):
    w = 1 / v.ravel()
    if np.isinf(v).any():  # the atom is not seen at all: only the probe is left
        sol = np.array(
            [0.0, (cols[:, 1] * w * halo.ravel()).sum() / (cols[:, 1] ** 2 * w).sum()]
        )
    else:
        sol = np.linalg.solve(cols.T @ (cols * w[:, None]), cols.T @ (w * halo.ravel()))
    print(
        f"   A2 one unit of unmodelled faint light around a bright atom, {label}: cell estimate {sol.sum():.3f}"
    )

# A3. The cut between zero and not zero, set against the norm of I_ss, depends on the units of the channels.
info = np.diag(
    [1.0, 1e-12]
)  # two channels, fully determined, no instrument freedom; the second is weak or in other units
flags, _ = eig_range(info, np.eye(2), np.linalg.norm(info, 2))
print(
    f"   A3 two determined channels with information 1 and 1e-12: the document's cut says determined = {flags.tolist()}"
)
flips_doc = flips_eq = checked = 0
for _ in range(1500):
    d = rng.normal(size=(rng.integers(6, 14), 9))
    d[:, rng.integers(0, 4)] = d[:, 4 + rng.integers(0, 5)] * rng.normal()
    unit = 10.0 ** rng.uniform(
        -5, 5, size=9
    )  # a change of unit of every number, sky and instrument
    verdict = []
    for dd in (d, d * unit):
        i = dd.T @ dd
        i_ss, i_sn, i_nn = i[:4, :4], i[:4, 4:], i[4:, 4:]
        sc = np.sqrt(np.diag(i_nn))
        marg = (
            i_ss
            - (i_sn / sc) @ pinv(i_nn / np.outer(sc, sc), rcond=1e-10) @ (i_sn / sc).T
        )
        doc, _ = eig_range(marg, np.eye(4), np.linalg.norm(i_ss, 2))
        s = np.sqrt(np.diag(i_ss))
        eq, _ = eig_range(
            marg / np.outer(s, s), np.eye(4), 1.0
        )  # eigenvalues of I_ss^-1/2 I_marg I_ss^-1/2 lie in [0, 1]
        verdict.append((doc, eq))
    checked += 4
    flips_doc += (verdict[0][0] != verdict[1][0]).sum()
    flips_eq += (verdict[0][1] != verdict[1][1]).sum()
print(
    f"   A3 {checked} channels, every number re-expressed in another unit (10^-5 to 10^5): verdict changes in {flips_doc} with the"
    f" document's cut, in {flips_eq} with the cut on the scaled matrix"
)

# A4. "Light moved from an atom to the probe of its cell is in the null space of I_marg": only if the two columns are equal.
point, probe = np.array([1.0, 0, 0, 0]), np.full(4, 0.25)
print(
    f"   A4 2 x 2 cell, a point atom and the cell's probe: information along (atom -1, probe +1) = {((probe - point) ** 2).sum():.3f} (not 0)"
)

# A5. Cross-product of folds A and B when a signal IS present (the earlier toy had pure noise). Cells of 4 pixels, one
#     unit of faint compact light in one random pixel of each cell, no atoms: each fold's estimate is 4 x its weighted mean.
cells = 400_000
where = rng.integers(0, 4, size=cells)
sig_a, sig_b = (np.exp(rng.normal(scale=0.8, size=(cells, 4))) for _ in range(2))


def counted(sig):
    return (4 / sig**2 / (1 / sig**2).sum(axis=1, keepdims=True))[
        np.arange(cells), where
    ]


print(
    f"   A5 expected cross-product over the true one, compact faint light: uniform noise 1.000; uneven noise, independent between"
    f" the folds {np.mean(counted(sig_a) * counted(sig_b)):.3f}; uneven noise with the same pattern in both folds"
    f" {np.mean(counted(sig_a) ** 2):.3f} (mean of one estimate {np.mean(counted(sig_a)):.3f})"
)

# ---------------------------------------------------------------------------------------------------------------------
print("B. The conventions of section 2.10")

# B1. Flux scale: sky times c0 lambda^alpha is absorbed by latents and weights; is that still exact with a spread?
uu = np.linspace(-3, 3, 60001)
s_rest = 0.7 * gauss(uu, -0.4, 0.3) + 0.3 * gauss(uu, 0.5, 0.01)
alpha, sig, zz = -0.7, 0.02, 0.4
ker = gauss(uu, 0.0, sig)


def conv(f):
    return np.convolve(f, ker, mode="same") * (uu[1] - uu[0])


lhs = np.exp(alpha * uu) * np.interp(uu - zz, uu, conv(s_rest))
for shift in (0.0, alpha * sig**2):
    rhs = np.interp(uu - zz - shift, uu, conv(np.exp(alpha * uu) * s_rest))
    rhs *= lhs.sum() / rhs.sum()
    print(
        f"   B1 power law with a spread of {sig}: largest difference / peak = {np.abs(lhs - rhs).max() / lhs.max():.1e}"
        f" with the atom's shift moved by {shift:+.1e}"
    )

# B2. Zero of the redshift: one constant, or one per group of latents that no atom mixes?
lat4 = np.array(
    [
        gauss(uu, c, 0.05) + 0.5 * gauss(uu, c + 0.6, 0.02)
        for c in (-1.5, -0.7, 0.1, 0.9)
    ]
)
atoms = [
    (0.30, [1.0, 0.5, 0, 0]),
    (0.55, [0.2, 1.0, 0, 0]),
    (0.10, [0, 0, 1.0, 0.3]),
    (0.80, [0, 0, 0.4, 1.0]),
]


def sky(lat, zs):
    return np.array(
        [
            sum(w * np.interp(uu - z, uu, lat[k]) for k, w in enumerate(ws))
            for z, (_, ws) in zip(zs, atoms)
        ]
    )


z0 = [z for z, _ in atoms]
c1, c2 = 0.07, -0.11  # two different constants, one per group
lat_shift = np.array(
    [np.interp(uu + c, uu, lat4[k]) for k, c in enumerate((c1, c1, c2, c2))]
)
z_shift = [z0[0] + c1, z0[1] + c1, z0[2] + c2, z0[3] + c2]
print(
    f"   B2 two groups of latents that no atom mixes, shifted by two different constants: largest change of any spectrum ="
    f" {np.abs(sky(lat4, z0) - sky(lat_shift, z_shift)).max() / sky(lat4, z0).max():.1e}"
)

# B3. "The mean of the centres of the latents keeps its value": what a new element of one latent does to every label.
K, far, frac = 16, 12.0, 0.5
print(
    f"   B3 one of {K} latents gains an element {far:g} units of ln(wavelength) away holding {frac:.0%} of its light: its centre moves by"
    f" {far * frac:g}, the mean by {far * frac / K:g}, and every (1+z) label is multiplied by {np.exp(far * frac / K):.2f}"
)

# B4. Kernel total and centre. A kernel integrated over the pixel: total, first moment and light in 3 x 3 pixels of a
#     point, against where the point falls inside a pixel. Exact rendering, one dimension then squared.

for width in (0.35, 0.5, 0.7):
    tot, cen, core = [], [], []
    for p in np.linspace(-0.5, 0.5, 41):
        i = np.arange(-12, 13)
        k = np.array(
            [
                0.5
                * (
                    erf((j + 0.5 - p) / (width * np.sqrt(2)))
                    - erf((j - 0.5 - p) / (width * np.sqrt(2)))
                )
                for j in i
            ]
        )
        tot.append(k.sum())
        cen.append((i * k).sum() - p)
        core.append(k[11:14].sum())
    print(
        f"   B4 pixel-integrated Gaussian of width {width} pixel: total {min(tot):.6f} to {max(tot):.6f}; first moment minus true place"
        f" +-{np.ptp(cen) / 2:.4f} pixel; light in the central 3 pixels {min(core):.3f} to {max(core):.3f}"
    )
dd = np.linspace(-8, 8, 16001)
k0 = gauss(dd, 0, 1)
print(
    f"   B4 the shape term used for a centre that differs between polarisations, -dK0/dd: sum {np.trapezoid(-np.gradient(k0, dd), dd):+.3f},"
    f" first moment {np.trapezoid(dd * -np.gradient(k0, dd), dd):+.3f} (the convention asks for 0)"
)

# B5. The rate of rotation of the frame, fixed by "the median motion over the atoms is zero", on a small field.
pos = rng.uniform(-0.05, 0.05, size=(4000, 2))  # degrees, around the field centre
spin = 1.0  # a common rate of rotation about the line of sight
vel = spin * np.stack([-pos[:, 1], pos[:, 0]], axis=1)
print(
    f"   B5 a common spin of the field about its centre: median motion ({np.median(vel[:, 0]):+.4f}, {np.median(vel[:, 1]):+.4f}),"
    f" median speed {np.median(np.hypot(*vel.T)):.4f}: the median is zero while every atom moves"
)

# B6. The depth in front for light shifted to the blue, as (F1) writes it: an integral from 0 to z_n.
zgrid = np.linspace(0.0, -0.001, 101)
layer = np.full_like(zgrid, 50.0)  # a non-negative depth per unit redshift
print(
    f"   B6 an atom at z = -0.001 behind a non-negative layer: depth from the formula = {np.trapezoid(layer, zgrid):+.3f}"
    f" (negative: the light is amplified by {np.exp(-np.trapezoid(layer, zgrid)):.3f})"
)

# ---------------------------------------------------------------------------------------------------------------------
print("C. The detector and the noise, section 2.3")


# C1. A Gaussian of width 0.35 pixel evaluated at pixel centres: the figures quoted for (F5).
def lattice_sum(offset, width=0.35):
    j = np.arange(-20, 21)
    return (
        np.exp(-((j - offset) ** 2) / (2 * width**2)) / (width * np.sqrt(2 * np.pi))
    ).sum()


print(
    f"   C1 sum over pixels, one dimension: {lattice_sum(0.0):.3f} at a centre, {lattice_sum(0.5):.3f} at an edge (+-18%);"
    f" two dimensions: {lattice_sum(0.0) ** 2:.3f} at a centre, {lattice_sum(0.5) ** 2:.3f} at a corner"
    f" ({lattice_sum(0.0) ** 2 - 1:+.0%} and {lattice_sum(0.5) ** 2 - 1:+.0%})"
)

# C2. The noise of one visibility: two receivers that see a common signal of power S, each with its own power N.
modes, trials = 40, 200_000


def cg(p, shape):
    return np.sqrt(p / 2) * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


for s_pow, n_pow in ((0.01, 1.0), (1.0, 1.0), (10.0, 1.0)):
    s = cg(s_pow, (trials, modes))
    vis = (
        (s + cg(n_pow, (trials, modes))) * np.conj(s + cg(n_pow, (trials, modes)))
    ).mean(axis=1)
    p1p2 = (s_pow + n_pow) ** 2
    print(
        f"   C2 signal {s_pow:g}, receivers {n_pow:g}: variance of the real part x modes = {vis.real.var() * modes:.3f}"
        f" (law {(p1p2 + s_pow**2) / 2:.3f}), of the imaginary part = {vis.imag.var() * modes:.3f} (law {(p1p2 - s_pow**2) / 2:.3f});"
        f" 'product of the two powers', split evenly: {p1p2 / 2:.3f}"
    )

# C3. (F7) defines W as minus the second derivative of ln p; the text then uses 1/mu for counts. For a Poisson datum the
#     second derivative is y/mu^2, which reads the datum. A level estimated with each of the two as the weight.
for mu in (0.1, 1.0, 20.0):
    y = rng.poisson(mu, size=(20000, 400)).astype(float)
    hess = (y * y).sum(axis=1) / np.maximum(
        y.sum(axis=1), 1e-30
    )  # weights y/mu0^2: the mu0 cancels
    print(
        f"   C3 counts of mean {mu:g}: level from the expected curvature 1/mu = {y.mean():.3f}; from the second derivative y/mu^2 ="
        f" {hess.mean():.3f}"
    )

# ---------------------------------------------------------------------------------------------------------------------
print("D. Arithmetic of section 2.13")
year = 365.25 * 86400
print(
    f"   D1 budget: 1e12 values x 20 rounds / (100 GPUs x 1 week) = {100 * 7 * 86400 / 2e13 * 1e6:.2f} microseconds per value and round"
)
print(
    f"   D1 'measured' row: 1e12 x 20 x (0.3 to 1 ms) = {2e13 * 0.3e-3 / year:.0f} to {2e13 * 1e-3 / year:.0f} GPU-years (the row says 85);"
    f" 85 GPU-years is {85 * year / 1e12 / 1e-3:.1f} pixel visits at 1 ms or {85 * year / 1e12 / 0.3e-3:.1f} at 0.3 ms"
)
