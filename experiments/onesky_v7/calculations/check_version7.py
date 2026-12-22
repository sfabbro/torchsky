"""Small cases for the forms that version 7 of onesky.md section 2 writes in place of version 6's.

Each block tries one new form on the smallest case that can show it wrong, and prints what the document quotes.
Run: PYTHONNOUSERSITE=1 pixi run -e test -- python experiments/onesky_v7/calculations/check_version7.py
Nothing here fits real data. The checks of what version 6 got wrong are in check_cold_reverify.py and
check_outside_review_27nov.py.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import nnls

rng = np.random.default_rng(7)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "V1. Which atoms exist: the round of version 6 against the rule of version 7 (8 trial atoms, 12 data, unit noise, k = 5)"
)
K_SIG = 5.0


def chi2_of(
    cols: np.ndarray, y: np.ndarray, members: tuple[int, ...]
) -> tuple[float, np.ndarray]:
    if not members:
        return float(y @ y), np.zeros(0)
    w, rnorm = nnls(cols[:, members], y)
    return float(rnorm**2), w


def cost_support(
    cols: np.ndarray, y: np.ndarray, members: tuple[int, ...]
) -> tuple[int, ...]:
    """Atoms of `members` with a positive weight at the optimum of 0.5 |y - M w|^2 + k sum sqrt(I) w, w >= 0."""
    if not members:
        return ()
    m = cols[:, members]
    cost = K_SIG * np.sqrt((m**2).sum(0))
    w_cost = _polish(m, y, cost, np.zeros(len(members)))
    return tuple(b for b, wv in zip(members, w_cost) if wv > 1e-9)


def round_v6(
    cols: np.ndarray, y: np.ndarray, rounds: int = 40
) -> tuple[str, tuple[int, ...]]:
    """Birth on the residual of the weights refitted without the cost; removal at the optimum under the cost.

    The round stops when no trial atom is above the threshold. It never stops when a round gives birth and
    ends with the population it started from: the next round is then the same round.
    """
    info = (cols**2).sum(0)
    exist: tuple[int, ...] = ()
    seen = [exist]
    for _ in range(rounds):
        _, w = chi2_of(cols, y, exist)
        resid = y - (cols[:, exist] @ w if exist else 0.0)
        stat = cols.T @ resid / np.sqrt(info)
        births = {j for j in range(cols.shape[1]) if j not in exist and stat[j] > K_SIG}
        after = cost_support(cols, y, tuple(sorted(set(exist) | births)))
        if not births and after == exist:
            return "stops", exist
        if births and after in seen:
            return "never stops", after
        exist = after
        seen.append(exist)
    return "never stops", exist


def _polish(
    m: np.ndarray, y: np.ndarray, cost: np.ndarray, w: np.ndarray, sweeps: int = 600
) -> np.ndarray:
    gram, rhs = m.T @ m, m.T @ y - cost
    w = w.copy()
    for _ in range(sweeps):
        for j in range(len(w)):
            w[j] = max(0.0, (rhs[j] - gram[j] @ w + gram[j, j] * w[j]) / gram[j, j])
    return w


def round_v7(
    cols: np.ndarray, y: np.ndarray, birth: str = "score"
) -> tuple[tuple[int, ...], float, float]:
    """Birth where the pushed-back residual exceeds k standard deviations; removal where the gain is below k^2.

    Both are read at the weights fitted on the likelihood alone. Returns the atoms, the final value of
    chi2 + k^2 x (number of atoms), and its largest increase over the accepted moves (zero if it only falls).
    """
    info = (cols**2).sum(0)
    exist: tuple[int, ...] = ()
    value = float(y @ y)
    worst = 0.0
    for _ in range(200):
        c2, w = chi2_of(cols, y, exist)
        resid = y - (cols[:, exist] @ w if exist else 0.0)
        stat = cols.T @ resid / np.sqrt(info)
        if (
            birth == "gain"
        ):  # the gain of the fit itself, with the atoms that exist refitted, as a number of standard deviations
            stat = np.array(
                [
                    np.sqrt(
                        max(c2 - chi2_of(cols, y, tuple(sorted(exist + (j,))))[0], 0.0)
                    )
                    if j not in exist
                    else 0.0
                    for j in range(cols.shape[1])
                ]
            )
        stat[list(exist)] = -np.inf
        moved = False
        if stat.max() > K_SIG:
            exist = tuple(sorted(exist + (int(stat.argmax()),)))
            moved = True
        else:
            gains = [
                chi2_of(cols, y, tuple(a for a in exist if a != j))[0] - c2
                for j in exist
            ]
            if gains and min(gains) < K_SIG**2:
                exist = tuple(a for a in exist if a != exist[int(np.argmin(gains))])
                moved = True
        if not moved:
            break
        new_value = chi2_of(cols, y, exist)[0] + K_SIG**2 * len(exist)
        worst = max(worst, new_value - value)
        value = new_value
    return exist, value, worst


def best_subset_set(cols: np.ndarray, y: np.ndarray) -> tuple[tuple[int, ...], float]:
    n = cols.shape[1]
    return min(
        (
            (sub, chi2_of(cols, y, sub)[0] + K_SIG**2 * len(sub))
            for size in range(n + 1)
            for sub in combinations(range(n), size)
        ),
        key=lambda t: t[1],
    )


n_trials, v6_loops, v7_worst = 400, 0, 0.0
tally = {
    name: [0, 0, 0]
    for name in (
        "version 6, where it stops",
        "under the cost throughout",
        "version 7, birth by pushed-back residual",
        "version 7, birth by the gain of the fit",
        "the best of all 256 sets",
    )
}
best_hits = {
    "version 7, birth by pushed-back residual": 0,
    "version 7, birth by the gain of the fit": 0,
}
strong = 0
for _ in range(n_trials):
    cols = rng.normal(size=(12, 8))
    cols /= np.linalg.norm(cols, axis=0)
    truth = np.zeros(8)
    truth[rng.choice(8, 3, replace=False)] = rng.uniform(5, 10, 3)
    y = cols @ truth + rng.normal(size=12)
    real = set(np.flatnonzero(truth))
    status, pop6 = round_v6(cols, y)
    v6_loops += status == "never stops"
    opt_set, opt = best_subset_set(cols, y)
    results = {
        "under the cost throughout": cost_support(cols, y, tuple(range(8))),
        "the best of all 256 sets": opt_set,
    }
    if status == "stops":
        results["version 6, where it stops"] = pop6
    for name, birth in (
        ("version 7, birth by pushed-back residual", "score"),
        ("version 7, birth by the gain of the fit", "gain"),
    ):
        pop, value, worst = round_v7(cols, y, birth)
        v7_worst = max(v7_worst, worst)
        best_hits[name] += value <= opt + 1e-7
        results[name] = pop
    for name, pop in results.items():
        tally[name][0] += 1
        tally[name][1] += len(real - set(pop))
        tally[name][2] += len(set(pop) - real)
print(
    f"  version 6 (born without the cost, removed under it): never stops in {100 * v6_loops / n_trials:.1f}% of {n_trials} cases"
)
print(
    f"  version 7: stops in 100%; largest rise of its criterion (chi2 + k^2 x number of atoms) over all moves {v7_worst:+.1e}"
)
print(
    "  3 true atoms per case; per 100 cases, true atoms missing and atoms that are not true:"
)
for name, (count, missed, false_atoms) in tally.items():
    extra = (
        f"; reaches the best set in {100 * best_hits[name] / n_trials:.0f}% of cases"
        if name in best_hits
        else ""
    )
    print(
        f"     {name:<42} missing {100 * missed / count:5.1f}   not true {100 * false_atoms / count:5.1f}   ({count} cases){extra}"
    )
false = 0
for _ in range(4000):
    cols = rng.normal(size=(12, 8))
    cols /= np.linalg.norm(cols, axis=0)
    false += len(round_v7(cols, rng.normal(size=12))[0])
print(
    f"  pure noise, 4,000 cases of 8 trial atoms at k = 5: {false} atoms exist (expected {4000 * 8 * 2.87e-7:.3f})"
)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "V2. The depth in front: a layer at the observer, and layers at smaller shift (shift u = ln(1+z))"
)
ln_lam = np.linspace(-1.0, 1.5, 400)


def curve_feature(x: np.ndarray) -> np.ndarray:
    return np.exp(-1.3 * x) + 0.6 * np.exp(-0.5 * ((x + 0.3) / 0.08) ** 2)


def curve_power(x: np.ndarray) -> np.ndarray:
    return np.exp(-1.3 * x)


def depth_v7(curve, u_atom, tau_atom, t_obs, layers, shift=0.0):
    """Path depth of one atom. `shift` applies the relabelling: every shift + shift, every rest wavelength - shift."""

    def moved(x):
        return curve(
            x + shift
        )  # the curve re-expressed in the relabelled rest wavelength  # noqa: E731

    out = tau_atom * moved(ln_lam - (u_atom + shift)) + t_obs * moved(ln_lam)
    for u_layer, t_layer in layers:
        if u_layer < u_atom:
            out = out + t_layer * moved(ln_lam - (u_layer + shift))
    return out


def depth_v6(curve, u_atom, tau_atom, layers, shift=0.0):
    """Version 6: the layers between shift zero and the atom's, signed by the direction of the integral."""
    moved = lambda x: curve(x + shift)  # noqa: E731
    out = tau_atom * moved(ln_lam - (u_atom + shift))
    lo, hi = sorted((0.0, u_atom + shift))
    sign = 1.0 if u_atom + shift >= 0 else -1.0
    for u_layer, t_layer in layers:
        if lo <= u_layer + shift < hi:
            out = out + sign * t_layer * moved(ln_lam - (u_layer + shift))
    return out


layers = [(-0.002, 0.03), (0.0, 0.05), (0.3, 0.2), (0.8, 0.1)]
blue = depth_v6(curve_power, -0.001, 0.0, [(-0.0005, 0.05)])
print(
    f"  an atom at z = -0.001 behind a layer of depth 0.05 between it and shift zero: version 6 gives {blue[200] / curve_power(ln_lam)[200]:+.3f},"
    f" version 7 (the layer at the observer) {depth_v7(curve_power, -0.001, 0.0, 0.05, [])[200] / curve_power(ln_lam)[200]:+.3f}"
)
for name, curve in (
    ("a curve with a feature", curve_feature),
    ("a power law", curve_power),
):
    base6 = np.array([depth_v6(curve, u, 0.1, layers) for u in (-0.001, 0.2, 0.5, 1.0)])
    new6 = np.array(
        [depth_v6(curve, u, 0.1, layers, shift=0.05) for u in (-0.001, 0.2, 0.5, 1.0)]
    )
    base7 = np.array(
        [depth_v7(curve, u, 0.1, 0.0, layers) for u in (-0.001, 0.2, 0.5, 1.0)]
    )
    new7 = np.array(
        [
            depth_v7(curve, u, 0.1, 0.0, layers, shift=0.05)
            for u in (-0.001, 0.2, 0.5, 1.0)
        ]
    )
    obs7 = np.array(
        [depth_v7(curve, u, 0.1, 0.05, layers) for u in (-0.001, 0.2, 0.5, 1.0)]
    )
    obs7s = np.array(
        [
            depth_v7(curve, u, 0.1, 0.05, layers, shift=0.05)
            for u in (-0.001, 0.2, 0.5, 1.0)
        ]
    )
    # with a power law a relabelled layer at the observer is the same layer with another depth
    scale = (
        (obs7s - new7).ravel()
        @ (obs7 - base7).ravel()
        / ((obs7s - new7).ravel() @ (obs7s - new7).ravel())
    )
    resid = np.abs((obs7 - base7) - scale * (obs7s - new7)).max()
    print(
        f"  {name}: all shifts moved by 0.05 and taken out of the rest wavelengths: largest change of a path depth"
        f" {np.abs(new6 - base6).max():.3f} in version 6, {np.abs(new7 - base7).max():.1e} in version 7 with no layer at the observer;"
    )
    print(
        f"     with a layer of 0.05 at the observer the change is {np.abs(obs7s - obs7).max():.3f},"
        f" and {resid:.1e} once that layer's depth is rescaled"
    )

# ----------------------------------------------------------------------------------------------------------------------
print(
    "V3. Noise of one averaged product of two receivers whose expected product has a phase (10 modes, 400,000 draws)"
)
n_modes, p_sig, p_rx, psi, draws = 10, 1.0, 0.25, 0.4, 400_000


def cgauss(power: float, shape: tuple[int, ...]) -> np.ndarray:
    return np.sqrt(power / 2) * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


s = cgauss(p_sig, (draws, n_modes))
v1 = s + cgauss(p_rx, (draws, n_modes))
v2 = s * np.exp(-1j * psi) + cgauss(p_rx, (draws, n_modes))
prod = (v1 * v2.conj()).mean(axis=1)
mu_v = p_sig * np.exp(1j * psi)
p1 = p2 = p_sig + p_rx
print(
    f"  simulated: variance of the real part {prod.real.var():.4f}, of the imaginary part {prod.imag.var():.4f},"
    f" covariance {np.cov(prod.real, prod.imag)[0, 1]:+.4f}"
)
print(
    f"  the law:   {(p1 * p2 + (mu_v**2).real) / (2 * n_modes):.4f}, {(p1 * p2 - (mu_v**2).real) / (2 * n_modes):.4f},"
    f" {(mu_v**2).imag / (2 * n_modes):+.4f};  version 6 (product of the two powers, split evenly): {p1 * p2 / (2 * n_modes):.4f} each, 0"
)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "V4. A pair of receivers and an elongated atom: the closed form with the term along the line of sight"
)


def vis_sphere(
    cov: np.ndarray, b_perp: np.ndarray, w_term: float, npix: int = 1401
) -> complex:
    half = 7 * np.sqrt(np.linalg.eigvalsh(cov).max())
    d = np.linspace(-half, half, npix)
    dx, dy = np.meshgrid(d, d)
    prec = np.linalg.inv(cov)
    dens = np.exp(
        -0.5 * (prec[0, 0] * dx**2 + 2 * prec[0, 1] * dx * dy + prec[1, 1] * dy**2)
    )
    phase = (
        -2
        * np.pi
        * (
            b_perp[0] * dx
            + b_perp[1] * dy
            + w_term * (np.sqrt(1 - dx**2 - dy**2) - 1.0)
        )
    )
    return complex((dens * np.exp(1j * phase)).sum() / dens.sum())


def vis_closed(cov: np.ndarray, b_perp: np.ndarray, w_term: float) -> complex:
    q = np.eye(2) - 2j * np.pi * w_term * cov
    return complex(
        np.exp(-2 * np.pi**2 * b_perp @ cov @ np.linalg.solve(q, b_perp))
        / np.sqrt(np.linalg.det(q))
    )


s1, s2, rho_c = np.deg2rad(20 / 60), np.deg2rad(8 / 60), 0.5
cov = np.array([[s1**2, rho_c * s1 * s2], [rho_c * s1 * s2, s2**2]])
for b_perp, w_term in (
    (np.array([30.0, -45.0]), 8e3),
    (np.array([120.0, 60.0]), 0.0),
    (np.array([0.0, 0.0]), 2e4),
):
    ex, cl = vis_sphere(cov, b_perp, w_term), vis_closed(cov, b_perp, w_term)
    flat = np.exp(-2 * np.pi**2 * b_perp @ cov @ b_perp)
    print(
        f"  across {b_perp}, along {w_term:g} wavelengths: sphere {abs(ex):.4f} at {np.angle(ex):+.4f} rad;"
        f" closed form {abs(cl):.4f} at {np.angle(cl):+.4f}; version 6 {flat:.4f} at +0.0000"
    )
print(
    f"  a point (zero size): closed form {abs(vis_closed(np.zeros((2, 2)), np.array([1e5, 0.0]), 1e6)):.4f} (must be 1)"
)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "V5. The linear step: what does and does not depend on the inverse, and a cut that has no unit"
)


def schur(
    m_s: np.ndarray, m_n: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i_ss, i_sn, i_nn = m_s.T @ m_s, m_s.T @ m_n, m_n.T @ m_n
    proj = np.linalg.pinv(i_nn, hermitian=True)
    return i_ss, i_ss - i_sn @ proj @ i_sn.T, proj


# the 2 x 2 case of the fourth review: one sky mode and one background, mu = x + b
i_ss, i_marg, _ = schur(np.ones((1, 1)), np.ones((1, 1)))
print(
    f"  one sky mode and one level: information left {i_marg[0, 0]:.1e}; the estimate and its window are zero: nothing is measured"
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
i_ss, i_marg, proj_n = schur(m_s, m_n)
x_true, b_true = rng.uniform(0, 5, 16), rng.uniform(10, 20, 4)
y = (
    m_s @ x_true + m_n @ b_true
)  # no noise: what differs below is the estimator, not a draw
g_marg = m_s.T @ y - (m_s.T @ m_n) @ proj_n @ (m_n.T @ y)
scale = 1.0 / np.sqrt(np.diag(i_ss))
inv_plain = np.linalg.pinv(i_marg, hermitian=True)
inv_scaled = (
    scale[:, None]
    * np.linalg.pinv(i_marg * scale[:, None] * scale[None, :], hermitian=True)
    * scale[None, :]
)
est_plain, est_scaled = inv_plain @ g_marg, inv_scaled @ g_marg
detail = np.zeros(
    16
)  # a difference among the four sub-cells of one parent: cells (0,0), (0,1), (1,0), (1,1)
detail[
    [cells.index((0, 0)), cells.index((0, 1)), cells.index((1, 0)), cells.index((1, 1))]
] = [1, -1, 1, -1]
one_cell = np.eye(16)[5]
print(
    f"  two generalised inverses of the same matrix: a difference among four sub-cells {detail @ est_plain:+.4f} and"
    f" {detail @ est_scaled:+.4f} (true {detail @ x_true:+.4f}); one cell alone {one_cell @ est_plain:+.3f} and {one_cell @ est_scaled:+.3f}"
    f" (true {x_true[5]:.3f})"
)
window = inv_scaled @ i_marg
print(
    f"  window of the reported cell (inverse taken in units of each channel's own standard deviation): its rows sum to"
    f" {np.abs(window.sum(1)).max():.1e}, and on the cell itself it is {window[5, 5]:.3f}: the cell minus a mean of the area"
)
noise_free = inv_scaled @ (
    m_s.T @ (m_s @ x_true + m_n @ b_true)
    - (m_s.T @ m_n) @ proj_n @ (m_n.T @ (m_s @ x_true + m_n @ b_true))
)
print(
    f"  without noise the report equals the window applied to the true sky to {np.abs(noise_free - window @ x_true).max():.1e}"
)

changed_v6 = changed_v7 = 0
excursion = 0.0
for _ in range(1000):
    m_s = rng.normal(size=(40, 6))
    m_s[:, 5] = m_s[
        :, 4
    ]  # two channels the data cannot tell apart, even with the instrument known
    m_n = np.hstack(
        [m_s[:, :2] @ rng.normal(size=(2, 2)), rng.normal(size=(40, 2))]
    )  # the instrument takes two modes whole
    i_ss, i_marg, _ = schur(m_s, m_n)

    def verdicts(i_ss: np.ndarray, i_marg: np.ndarray) -> tuple[int, int, float, float]:
        cut6 = int((np.linalg.eigvalsh(i_marg) > 1e-9 * np.linalg.norm(i_ss, 2)).sum())
        unit_free = 1.0 / np.sqrt(
            np.diag(i_ss)
        )  # each channel in units of its own standard deviation
        a_ss = i_ss * unit_free[:, None] * unit_free[None, :]
        a_marg = i_marg * unit_free[:, None] * unit_free[None, :]
        val_ss, vec_ss = np.linalg.eigh(a_ss)
        keep = val_ss > 1e-10 * val_ss.max()
        basis = vec_ss[:, keep] / np.sqrt(val_ss[keep])  # whitens the range of I_ss
        kappa = np.linalg.eigvalsh(basis.T @ a_marg @ basis)
        return cut6, int((kappa > 1e-8).sum()), float(kappa.min()), float(kappa.max())

    c6, c7, lo, hi = verdicts(i_ss, i_marg)
    excursion = max(excursion, -lo, hi - 1.0)
    unit = np.diag(10.0 ** rng.uniform(-5, 5, 6))
    d6, d7, _, _ = verdicts(unit @ i_ss @ unit, unit @ i_marg @ unit)
    changed_v6 += c6 != d6
    changed_v7 += c7 != d7
print(
    f"  1,000 systems of 6 channels, each number re-expressed in another unit (10^-5 to 10^5): the count of determined"
    f" combinations changes in {changed_v6} with version 6's cut and in {changed_v7} with the shares kept (eigenvalues of"
    f" I_marg against I_ss); the shares lie between 0 and 1 to within {excursion:.0e}"
)

# ----------------------------------------------------------------------------------------------------------------------
print(
    "V6. Uniform light over a cell: one atom over the cell against four over its quarters (64 x 64 pixels, unit noise)"
)
flat = np.full((64, 64), 0.01)
whole = np.full(64 * 64, 1.0 / 64**2)
quarter = np.zeros((64, 64))
quarter[:32, :32] = 1.0 / 32**2
sig_whole = (whole @ flat.ravel()) / np.sqrt(whole @ whole) * 1.0
flux_whole = flat.sum()
print(
    f"  the whole: {flux_whole * np.sqrt(whole @ whole):.2f} standard deviations; one quarter:"
    f" {flux_whole / 4 * np.sqrt((quarter**2).sum()):.2f}: light between k and 2k is seen by the wide atom only,"
    f" and one atom counts once where four count four times"
)
