"""Checks of the fourth outside review (of version 6 of onesky.md section 2), 27 November 2026.

Each block tests one claim of the review, or one fix written into the document, by direct calculation."""

import numpy as np

rng = np.random.default_rng(1)
pinv = np.linalg.pinv


def in_range(mat, vec, tol=1e-8):
    """Is vec in the range of the symmetric matrix mat?"""
    return np.linalg.norm(vec - mat @ pinv(mat, rcond=1e-10) @ vec) < tol * max(
        1.0, np.linalg.norm(vec)
    )


# 1. The review's 2 x 2 example: one sky mode fully degenerate with one background.
info = np.array([[1.0, 1.0], [1.0, 1.0]])
r = np.array([1.0, 0.0])
print(
    "1. joint pseudo-inverse:",
    pinv(info).tolist(),
    "-> 'variance' of x:",
    r @ pinv(info) @ r,
    "; old kept share:",
    1.0 / (r @ pinv(info) @ r),
)
print(
    "   row (1,0) in the range of the joint matrix?",
    in_range(info, r),
    "; marginal information:",
    info[0, 0] - info[0, 1] / info[1, 1] * info[1, 0],
)
for rho in (0.5, 0.9):
    marg = 1 - rho**2
    print(
        f"   partial degeneracy rho={rho}: kept = (1/1)/(1/{marg:.2f}) = {marg:.2f} = 1 - rho^2"
    )


# 2. Random rank-deficient cases: range test on the joint matrix == range test on the marginal one;
#    where determined, joint pseudo-inverse and marginal one give the same variance; kept share in [0, 1].
#    The cut that separates zero from non-zero is set against the scale of the sky block, never against the marginal
#    matrix's own largest value: when the instrument takes everything, that value is rounding error.
def pinv_abs(mat, scale, rel=1e-9):
    val, vec = np.linalg.eigh((mat + mat.T) / 2)
    keep = val > rel * scale
    return (vec[:, keep] / val[keep]) @ vec[:, keep].T


def in_range_abs(mat, vec, scale, rel=1e-9):
    val, vec_e = np.linalg.eigh((mat + mat.T) / 2)
    null = vec_e[:, val <= rel * scale]
    return np.linalg.norm(null.T @ vec) < 1e-6


n_s, n_n, checked, same_test, same_var, kept_ok, undetermined, naive_wrong = (
    4,
    5,
    0,
    0,
    0,
    0,
    0,
    0,
)
for _ in range(4000):
    design = rng.normal(size=(rng.integers(3, 12), n_s + n_n))
    design[:, rng.integers(0, n_s)] = (
        design[:, n_s + rng.integers(0, n_n)] * rng.normal()
    )  # one sky column copied from a nuisance
    if rng.random() < 0.5:
        design[:, n_s + 1] = design[:, n_s + 2]  # a degeneracy among nuisances only
    info = design.T @ design
    i_ss, i_sn, i_nn = info[:n_s, :n_s], info[:n_s, n_s:], info[n_s:, n_s:]
    scale = np.linalg.norm(i_ss, 2)
    marg = i_ss - i_sn @ pinv_abs(i_nn, np.linalg.norm(i_nn, 2)) @ i_sn.T
    for m in range(n_s):
        row_s = np.eye(n_s)[m]
        row = np.concatenate([row_s, np.zeros(n_n)])
        joint_ok = in_range_abs(info, row, np.linalg.norm(info, 2))
        marg_ok = in_range_abs(marg, row_s, scale)
        naive_wrong += in_range(marg, row_s) != marg_ok
        checked += 1
        same_test += joint_ok == marg_ok
        if marg_ok:
            v_joint = row @ pinv_abs(info, np.linalg.norm(info, 2)) @ row
            v_marg = row_s @ pinv_abs(marg, scale) @ row_s
            same_var += abs(v_joint - v_marg) < 1e-5 * v_marg
            kept = (row_s @ pinv_abs(i_ss, scale) @ row_s) / v_marg
            kept_ok += -1e-7 <= kept <= 1 + 1e-7
        else:
            undetermined += 1
print(
    f"2. {checked} channels: range tests agree in {same_test}; determined {checked - undetermined}, of which variances agree in {same_var} and kept in [0,1] in {kept_ok}; not determined {undetermined}"
)
print(
    f"   a cut relative to the marginal matrix's own largest value gives the wrong answer in {naive_wrong} channels"
)

# 3. The joint pseudo-inverse depends on the unit of the nuisance where the channel is not determined.
for unit in (1.0, 10.0):
    info = np.array([[1.0, unit], [unit, unit**2]])
    print(
        f"3. nuisance in units of 1/{unit:g}: joint pseudo-inverse gives 'variance' {np.array([1.0, 0.0]) @ pinv(info) @ np.array([1.0, 0.0]):.4f}"
    )

# 4. Probes of two orders stacked together: a parent probe is the sum of its children's, so no channel is determined.
children = np.eye(4)
parent = np.full((4, 1), 0.25)
info_one = children.T @ children
both = np.hstack([children, parent])
info_both = both.T @ both
print(
    "4. one order: child channel determined?",
    in_range(info_one, np.eye(4)[0]),
    "; two orders stacked:",
    in_range(info_both, np.eye(5)[0]),
)


# 5. Noise bias of the cross-product of two estimates, on pure noise. Cells of 4 pixels with unequal noise; an atom is put
#    at every pixel above 1.5 sigma in the data used to choose atoms; the estimate of a cell's light is the least-squares
#    total of a uniform probe plus those atoms.
def weights(noise, sig, k=1.5):
    sel = noise / sig > k
    w = np.where(sel, 1.0, 0.0)
    inv = np.where(sel, 0.0, 1.0 / sig**2)
    tot = inv.sum(axis=1, keepdims=True)
    share = np.divide(inv, tot, out=np.zeros_like(inv), where=tot > 0)
    return w + (4 - sel.sum(axis=1, keepdims=True)) * share


cells = 4_000_000
sig = np.exp(rng.normal(scale=0.8, size=(cells, 4)))
na, nb, nc = (rng.normal(size=(cells, 4)) * sig for _ in range(3))
var_cell = (sig**2).sum(axis=1).mean()
for name, xa, xb in (
    (
        "crossed halves (atoms for A from B, for B from A)",
        (weights(nb, sig) * na).sum(1),
        (weights(na, sig) * nb).sum(1),
    ),
    (
        "three folds (atoms for A and B from C)",
        (weights(nc, sig) * na).sum(1),
        (weights(nc, sig) * nb).sum(1),
    ),
    (
        "two fits sharing no data (atoms for A from A, for B from B)",
        (weights(na, sig) * na).sum(1),
        (weights(nb, sig) * nb).sum(1),
    ),
):
    prod = xa * xb
    print(
        f"5. {name}: mean cross-product {prod.mean() / var_cell:+.5f} +- {prod.std() / np.sqrt(cells) / var_cell:.5f} of the noise variance of a cell; mean of one estimate {xa.mean():+.4f}"
    )

# 6. A real symmetric 2 x 2 matrix has 3 numbers, a Hermitian one 4; for a complex column M, M^T W M is complex,
#    Re[M^H W M] is real and positive.
m = rng.normal(size=6) + 1j * rng.normal(size=6)
print(
    "6. M^T M =", np.round(m @ m, 3), "; Re[M^H M] =", np.round((m.conj() @ m).real, 3)
)

# 7. A kernel that is one number at each offset cannot move one polarisation against the other; a matrix coefficient
#    on a zero-sum shape term can.
d = np.linspace(-6, 6, 2401)
k0 = np.exp(-(d**2) / 2) / np.sqrt(2 * np.pi)
k1 = -np.gradient(k0, d)
for label, c1 in (
    ("scalar kernel, matrix A", 0.0),
    ("matrix coefficient 0.05 on the shape term", 0.05),
):
    cen = [
        np.trapezoid(d * (k0 * a + s * c1 * k1), d)
        / np.trapezoid(k0 * a + s * c1 * k1, d)
        for a, s in ((1.03, 1), (0.97, -1))
    ]
    print(
        f"7. {label}: centres of the two polarisations {cen[0]:+.4f}, {cen[1]:+.4f}; totals differ by {(1.03 - 0.97) / 2:.2f} in both cases"
    )

# 8. Sky times c(lambda): absorbed by rest-frame latents and weights only if c(lambda0 (1+z)) = f(lambda0) g(z),
#    that is, only if the matrix below has rank one.
lam0 = np.exp(np.linspace(np.log(0.1), np.log(1.0), 200))
z = np.linspace(0.0, 2.0, 150)
obs = lam0[:, None] * (1 + z[None, :])
for label, c in (
    ("power law lambda^-0.7", obs**-0.7),
    ("10% bump at 0.8", 1 + 0.1 * np.exp(-((np.log(obs / 0.8)) ** 2) / (2 * 0.1**2))),
    ("step of 5% at 1.2", 1 + 0.05 * (obs > 1.2)),
):
    s = np.linalg.svd(c, compute_uv=False)
    print(f"8. {label}: second singular value over the first = {s[1] / s[0]:.2e}")

# 9. Photons per unit ln(lambda) at equal energy per unit ln(lambda) go as lambda. Weight of light of flat energy,
#    counted over 0.4 to 5 micrometres and over 0.1 nm to 10 m.
narrow, wide = 5e-6 - 0.4e-6, 10.0 - 1e-10
print(
    f"9. photons at 10 m over photons at 0.1 nm: {10 / 1e-10:.0e}; weight over the wide domain / over the optical one: {wide / narrow:.1e}"
)
