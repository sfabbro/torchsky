"""Checks of the outside review of 27 November 2026 against onesky.md section 2, version 6.

Each block takes one claim of that review and tries it on the smallest case that can decide it.
Run: PYTHONNOUSERSITE=1 pixi run -e test -- python experiments/onesky_v7/calculations/check_outside_review_27nov.py
Nothing here fits real data.
"""

from __future__ import annotations

from math import erf, exp, pi, sqrt

import numpy as np

rng = np.random.default_rng(20261127)


def pinv_sym(mat: np.ndarray, rel: float = 1e-9) -> np.ndarray:
    val, vec = np.linalg.eigh(mat)
    keep = val > rel * max(val.max(), 1e-300)
    return (vec[:, keep] / val[keep]) @ vec[:, keep].T


def in_range(
    i_marg: np.ndarray, i_ss: np.ndarray, row: np.ndarray, rel: float = 1e-9
) -> bool:
    """Is `row` in the range of i_marg, with the cut on i_marg scaled by diag(i_ss) (unit free)."""
    s = 1.0 / np.sqrt(np.maximum(np.diag(i_ss), 1e-300))
    a = i_marg * s[:, None] * s[None, :]
    val, vec = np.linalg.eigh(a)
    null = vec[:, val <= rel]
    r = row * s
    return bool(np.linalg.norm(null.T @ r) <= 1e-7 * np.linalg.norm(r))


def schur(m_s: np.ndarray, m_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i_ss = m_s.T @ m_s
    if m_n.shape[1] == 0:
        return i_ss, i_ss
    i_sn = m_s.T @ m_n
    return i_ss, i_ss - i_sn @ pinv_sym(m_n.T @ m_n) @ i_sn.T


# ----------------------------------------------------------------------------------------------------------------------
print(
    "R1a. Cells with a free level per exposure (4 x 4 cells, four dithered exposures of 3 x 3, unit noise)"
)
cells = [(i, j) for i in range(4) for j in range(4)]
rows_s, rows_n = [], []
for e, (oi, oj) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
    for i in range(oi, oi + 3):
        for j in range(oj, oj + 3):
            rs = np.zeros(16)
            rs[cells.index((i, j))] = 1.0
            rn = np.zeros(4)
            rn[e] = 1.0
            rows_s.append(rs)
            rows_n.append(rn)
m_s, m_n = np.array(rows_s), np.array(rows_n)
i_ss, i_marg = schur(m_s, m_n)
single = sum(in_range(i_marg, i_ss, np.eye(16)[m]) for m in range(16))
contrast = np.eye(16)[5] - np.eye(16)[6]
minus_mean = np.eye(16)[5] - np.full(16, 1 / 16)
kept_c = (contrast @ pinv_sym(i_ss) @ contrast) / (
    contrast @ pinv_sym(i_marg) @ contrast
)
kept_m = (minus_mean @ pinv_sym(i_ss) @ minus_mean) / (
    minus_mean @ pinv_sym(i_marg) @ minus_mean
)
print(f"  every level free: single cells that pass the range test {single} of 16")
print(
    f"  difference of two neighbouring cells: passes {in_range(i_marg, i_ss, contrast)}, kept share {kept_c:.3f}"
)
print(
    f"  a cell minus the mean of the area:   passes {in_range(i_marg, i_ss, minus_mean)}, kept share {kept_m:.3f}"
)
i_ss1, i_marg1 = schur(m_s, m_n[:, 1:])
single1 = sum(in_range(i_marg1, i_ss1, np.eye(16)[m]) for m in range(16))
kept1 = [
    (np.eye(16)[m] @ pinv_sym(i_ss1) @ np.eye(16)[m])
    / (np.eye(16)[m] @ pinv_sym(i_marg1) @ np.eye(16)[m])
    for m in range(16)
]
print(
    f"  one exposure with a known level: single cells that pass {single1} of 16, kept share {min(kept1):.2f} to {max(kept1):.2f}"
)

print(
    "R1b. A flux scale left free among the instrument's numbers (5 channels, light 10, 5, 2, 0, 0)"
)
m5 = rng.normal(size=(60, 5))
light = np.array([10.0, 5.0, 2.0, 0.0, 0.0])
i_ss, i_marg = schur(m5, (m5 @ light)[:, None])
print(
    "  passes the range test:", [in_range(i_marg, i_ss, np.eye(5)[m]) for m in range(5)]
)

print(
    "R1c. One compact atom of fold C that fold A does not see (100 pixels, one masked, the atom on it)"
)
probe = np.full((100, 1), 0.01)
atom = np.zeros((100, 1))
atom[37] = 1.0
seen = np.ones(100, bool)
seen[37] = False
m_a = np.hstack([probe, atom])[seen]
i_ss, i_marg = schur(m_a, np.zeros((99, 0)))
print(
    "  the cell's channel (probe plus atom) passes:",
    in_range(i_marg, i_ss, np.array([1.0, 1.0])),
    "; the probe alone passes:",
    in_range(i_marg, i_ss, np.array([1.0, 0.0])),
)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "R2b. Is 1/V the Fisher information when the variance follows the signal? (mean 5)"
)
mu = 5.0
for m in (1, 10):
    var = mu**2 / m
    y = rng.gamma(shape=m, scale=mu / m, size=2_000_000)
    exact_score = (
        m * (y - mu) / mu**2
    )  # d ln p / d mu of the gamma law of a power averaged over m modes
    print(
        f"  power over {m:>2} modes (gamma law): variance of its exact score x V = {exact_score.var() * var:.3f}"
        f" (1 means the information is 1/V); a Gaussian of the same variance would claim {(m + 2) / m:.1f}"
    )
    v_nb = mu + mu**2 / m
    y = rng.negative_binomial(m, m / (m + mu), size=2_000_000)
    exact_score = y / mu - (y + m) / (mu + m)
    quasi = (y - mu) / v_nb
    print(
        f"  counts over {m:>2} modes (negative binomial): exact score equals (y - mu)/V to {np.abs(exact_score - quasi).max():.1e};"
        f" its variance x V = {exact_score.var() * v_nb:.3f}"
    )

print("R2c. A rare-event tail in p (99% unit Gaussian, 1% Gaussian of width 20)")


def neg_log_p(r: np.ndarray) -> np.ndarray:
    return -np.log(
        0.99 * np.exp(-0.5 * r**2) / np.sqrt(2 * np.pi)
        + 0.01 * np.exp(-0.5 * (r / 20) ** 2) / (20 * np.sqrt(2 * np.pi))
    )


h = 1e-3
for r0 in (0.0, 3.0, 3.5, 4.0, 6.0):
    curv = (
        neg_log_p(np.array(r0 + h))
        - 2 * neg_log_p(np.array(r0))
        + neg_log_p(np.array(r0 - h))
    ) / h**2
    print(
        f"  residual {r0:.1f} standard deviations: second derivative of -ln p = {curv:+.2f}"
    )
print(
    "  if data above t standard deviations are set apart instead, the mean of what is left moves by:"
)

for t in (3.0, 4.0, 5.0):
    phi = exp(-0.5 * t * t) / sqrt(2 * pi)
    cdf = 0.5 * (1 + erf(t / sqrt(2)))
    bias = -phi / cdf
    print(
        f"    t = {t:.0f}: {bias:+.1e} standard deviations per datum; equal to its own error over {1 / bias**2:.1e} data"
    )

# ----------------------------------------------------------------------------------------------------------------------
print(
    "R3d. The share of one latent that arrives inside D = 0.4 to 5 micrometres, by redshift"
)
lam = np.exp(np.linspace(np.log(0.01), np.log(100.0), 40001))
dln = np.log(lam[1] / lam[0])
for centre, width in ((1.0, 0.5), (0.3, 0.5)):
    out = []
    for z in (0.0, 2.0, 6.0):
        s = np.exp(-0.5 * ((np.log(lam) - np.log(centre * (1 + z))) / width) ** 2)
        inside = (lam >= 0.4) & (lam <= 5.0)
        out.append(s[inside].sum() / s.sum())
    print(
        f"  latent centred at {centre} micrometre (rest), width {width} in ln: share inside D at z = 0, 2, 6:"
        f" {out[0]:.2f}, {out[1]:.2f}, {out[2]:.2f}"
    )

# ----------------------------------------------------------------------------------------------------------------------
print(
    "R4a. The Hermitian part of kernel times collecting response, for an analyser A = diag(1, 0)"
)
a_e = np.diag([1.0, 0.0])
for off in (0.5, 0.05):
    k_e = np.array([[1.0, off], [off, 1.0]])
    herm = 0.5 * (k_e @ a_e + a_e @ k_e)
    root = np.diag([1.0, 0.0])
    print(
        f"  coefficient {off}: least eigenvalue of Herm(K A) = {np.linalg.eigvalsh(herm).min():+.4f};"
        f" of A^1/2 K A^1/2 = {np.linalg.eigvalsh(root @ k_e @ root).min():+.4f}"
    )

print(
    "R4c. Does turning the instrument tell its own polarisation from the sky's? (5 rolls, 20 atoms, rotation on)"
)
sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]], complex)
sz = np.array([[1, 0], [0, -1]], complex)


def expm_h(mat: np.ndarray) -> np.ndarray:
    val, vec = np.linalg.eigh(mat)
    return (vec * np.exp(val)) @ vec.conj().T


def rot(theta: float) -> np.ndarray:
    return np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], complex
    )


def rand_psd() -> np.ndarray:
    j = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    return j @ j.conj().T


h_inst = rand_psd()
atoms = [rand_psd() for _ in range(20)]
far = rng.normal(size=20)
rolls = rng.uniform(0, np.pi, 5)
lams2 = np.array([0.5, 1.0, 2.0])


def data(h: np.ndarray, sky: list[np.ndarray], per_roll: bool = False) -> np.ndarray:
    out = []
    for th in rolls:
        h_sky = rot(th).T @ (h[th] if per_roll else h) @ rot(th)
        out.append(
            [
                sum(
                    np.trace(h_sky @ rot(f * l2) @ w @ rot(f * l2).T).real
                    for w, f in zip(sky, far)
                )
                for l2 in lams2
            ]
        )
    return np.array(out)


base = data(h_inst, atoms)
for name, gen in (("circular (V)", sy), ("linear (Q)", sz), ("linear (U)", sx)):
    boost = expm_h(0.15 * gen)
    inv = np.linalg.inv(boost)
    new_sky = [boost @ w @ boost.conj().T for w in atoms]
    new_h = (
        inv.conj().T @ h_inst @ inv
    )  # one response, fixed in the instrument's own axes
    print(
        f"  the same {name} polarisation given to all light and taken out of one fixed response:"
        f" largest change of a datum {np.abs(data(new_h, new_sky) - base).max() / np.abs(base).max():.1e} (relative)"
    )

print("R4d. A constant added to the curve of rotation")
ln_l = np.linspace(-1, 1, 7)
a_rot = np.exp(2 * ln_l)
phi_n, ref = 0.7, 3
turn = phi_n * (a_rot - a_rot[ref])
c = 0.9
a2 = a_rot + c
scale = np.sqrt((a_rot**2).mean() / (a2**2).mean())
turn2 = (phi_n / scale) * (a2 * scale - a2[ref] * scale)
print(
    f"  curve + {c}, rescaled to the same mean square, rotation divided by the scale: largest change of the turn {np.abs(turn2 - turn).max():.1e}"
)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "R5a. 25 exact points and nothing else, one wide trial atom (64 x 64 pixels, kernel width 1 pixel, unit noise, k = 5)"
)
side, k_sig, n_star, flux = 64, 5.0, 25, 100.0
yy, xx = np.mgrid[0:side, 0:side]
pos = rng.uniform(6, side - 6, size=(n_star, 2))
cols = [
    np.exp(-0.5 * ((xx - px) ** 2 + (yy - py) ** 2)) / (2 * np.pi) for px, py in pos
]
wide = np.exp(-0.5 * ((xx - 31.5) ** 2 + (yy - 31.5) ** 2) / 16.0**2)
wide /= wide.sum()
m_all = np.array([c.ravel() for c in cols] + [wide.ravel()]).T
info = (m_all**2).sum(0)
cost = k_sig * np.sqrt(info)
print(
    f"  signal-to-noise ratio of each point {flux * np.sqrt(info[0]):.1f}; count above which the wide atom should enter,"
    f" sqrt(A / (4 pi width^2)) = {np.sqrt(side * side / (4 * np.pi)):.1f}"
)


def nn_solve(gram: np.ndarray, rhs: np.ndarray, sweeps: int = 400) -> np.ndarray:
    w = np.zeros(len(rhs))
    for _ in range(sweeps):
        for j in range(len(rhs)):
            w[j] = max(0.0, (rhs[j] - gram[j] @ w + gram[j, j] * w[j]) / gram[j, j])
    return w


truth = np.r_[np.full(n_star, flux), 0.0]
gram = m_all.T @ m_all
st = slice(0, n_star)
clean = m_all @ truth
w_stars = nn_solve(gram[st, st], (m_all.T @ clean - cost)[st])
resid = clean - m_all[:, st] @ w_stars
print(
    f"  under the cost, points only: each point short by {100 * (1 - w_stars.mean() / flux):.1f}% ;"
    f" the wide atom's pushed-back residual is {(wide.ravel() @ resid) / np.sqrt(info[-1]):.2f} standard deviations (threshold {k_sig:.0f})"
)
w_pen = nn_solve(gram, m_all.T @ clean - cost)
print(
    f"  under the cost, with the wide atom: it takes {w_pen[-1]:.0f} units, {100 * w_pen[-1] / (n_star * flux):.1f}% of the points' light"
)
wide_free, wald = [], []
sig_wide = np.sqrt(np.linalg.inv(gram)[-1, -1])
for _ in range(300):
    y = clean + rng.normal(size=clean.shape)
    w_free = nn_solve(gram, m_all.T @ y, sweeps=150)
    wide_free.append(w_free[-1])
    wald.append(w_free[-1] / sig_wide)
wide_free, wald = np.array(wide_free), np.array(wald)
print(
    f"  refitted without the cost (300 draws of noise): wide atom {wide_free.mean():+.1f} units on average"
    f" ({wide_free.mean() / sig_wide:+.2f} of its standard deviation; 0.40 is the mean of a noise value cut at zero);"
    f" above {k_sig:.0f} standard deviations in {100 * (wald > k_sig).mean():.1f}% of draws"
)

print(
    "R5b. Two atoms whose columns are correlated at rho; atom 1 bright and present, atom 2 the newcomer (no noise, k = 5)"
)


def one_case(rho: float, w2: float, k: float = 5.0, w1: float = 100.0) -> None:
    gram2 = np.array([[1.0, rho], [rho, 1.0]])
    rhs = gram2 @ np.array([w1, w2])
    exists, history = False, []
    for _ in range(6):
        w_free = np.array([rhs[0], 0.0]) if not exists else np.linalg.solve(gram2, rhs)
        born = (
            exists or (rhs[1] - gram2[1] @ w_free) > k
        )  # step 1, on the weights refitted without the cost
        w_cost = (
            nn_solve(gram2, rhs - k) if born else np.array([rhs[0] - k, 0.0])
        )  # step 2
        exists = bool(born and w_cost[1] > 0)
        history.append(
            "in" if exists else ("born, then removed" if born else "not born")
        )
    score = w2 * (1 - rho**2)
    wald = w2 * np.sqrt(1 - rho**2)
    kkt_pen = rhs[1] - rho * (
        rhs[0] - k
    )  # pushed-back residual of atom 2 at the optimum under the cost of atom 1 alone
    print(
        f"  rho {rho:+.1f}, true weight {w2:.1f}: its own significance with atom 1 fitted {wald:.2f};"
        f" pushed-back residual at birth {score:.2f}"
    )
    print(f"     the round as written, six rounds: {history}")
    print(
        f"     tested under the cost throughout: residual {kkt_pen:.2f} -> {'exists' if kkt_pen > k else 'does not exist'};"
        f" tested without the cost throughout: {wald:.2f} -> {'exists' if wald > k else 'does not exist'}"
    )
    if rho > 0:
        w_both = nn_solve(gram2, rhs - k)
        print(
            f"     if it is already present, it stays under the cost with weight {w_both[1]:.2f}"
        )


one_case(-0.3, 6.0)
one_case(+0.5, 4.0)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "R6. A pair of receivers and a wide atom: (F6) against the integral on the sphere"
)


def vis_exact(
    sigma: float,
    b_perp: float,
    w_term: float,
    npix: int = 1601,
    proj: str = "orthographic",
) -> complex:
    half = 7 * sigma
    d = np.linspace(-half, half, npix)
    dx, dy = np.meshgrid(d, d)
    r2 = dx**2 + dy**2
    if (
        proj == "orthographic"
    ):  # direction = offset in the tangent plane + sqrt(1 - offset^2) along the atom's own direction
        sx_, sz_ = dx, np.sqrt(1 - r2)
    else:  # gnomonic
        norm = np.sqrt(1 + r2)
        sx_, sz_ = dx / norm, 1 / norm
    dens = np.exp(-0.5 * r2 / sigma**2)
    phase = -2 * np.pi * (b_perp * sx_ + w_term * (sz_ - 1.0))
    return complex((dens * np.exp(1j * phase)).sum() / dens.sum())


for sigma_arcmin, b_perp, w_term in (
    (17.2, 50.0, 1e4),
    (1.0, 50.0, 1e4),
    (60.0, 5.0, 1.5e3),
    (0.1, 1e3, 1e5),
):
    sigma = np.deg2rad(sigma_arcmin / 60)
    flat = np.exp(-2 * np.pi**2 * b_perp**2 * sigma**2)
    q = 1 - 2j * np.pi * w_term * sigma**2
    fres = np.exp(-2 * np.pi**2 * b_perp**2 * sigma**2 / q) / q
    ex = vis_exact(sigma, b_perp, w_term)
    ex_g = vis_exact(sigma, b_perp, w_term, proj="gnomonic")
    print(
        f"  atom of {sigma_arcmin:>5.1f} arcmin (standard deviation), separation across {b_perp:g} and along {w_term:g} wavelengths:"
    )
    print(
        f"     sphere: {abs(ex):.4f} at {np.angle(ex):+.4f} rad (other projection {abs(ex_g):.4f}, {np.angle(ex_g):+.4f});"
        f" (F6): {flat:.4f} at +0.0000; with the quadratic term: {abs(fres):.4f} at {np.angle(fres):+.4f}"
    )

# ----------------------------------------------------------------------------------------------------------------------
print("R7a. Conventions for the frame and for the zero of parallax")
motion = np.r_[
    np.zeros(10), np.full(11, 10.0)
]  # ten still atoms, one moving light cut into 11 atoms
cells_motion = np.r_[
    np.zeros(10), 10.0
]  # the same light, one value per cell of a fixed order
print(
    f"  median over atoms {np.median(motion):.1f} mas/yr (0.0 before the moving light was cut in 11);"
    f" median over cells of one order {np.median(cells_motion):.1f}; mean weighted by light, the mover 100 times brighter:"
    f" {np.average(cells_motion, weights=np.r_[np.ones(10), 100.0]):.1f}"
)
est = rng.normal(
    size=(2000, 1000)
)  # 1,000 atoms of true parallax zero, unit error each, one free common zero
print(
    f"  zero of parallax from the median: common error {np.median(est, axis=1).std():.3f} standard deviations;"
    f" from 'no parallax below zero, least total': {(-est.min(axis=1)).mean():+.2f}, added to every atom"
)

print(
    "R7b. A mean place and a covariance weighted by signed coefficients (1 and -0.9 at -1 and +1)"
)
f, x = np.array([1.0, -0.9]), np.array([-1.0, 1.0])
centre = (f * x).sum() / f.sum()
print(
    f"  mean place {centre:.1f}, variance {(f * (x - centre) ** 2).sum() / f.sum():.1f}"
)
