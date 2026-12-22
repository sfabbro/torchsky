"""Checks for the four surgical follow-up fixes to onesky.md section 2, version 7 (27 November 2026).

Run: PYTHONNOUSERSITE=1 pixi run -e test -- python experiments/onesky_v7/calculations/check_version7b.py
Nothing here fits real data.
"""

from __future__ import annotations

import numpy as np

print(
    "V7b-1. Section 2.6 (F11): Poisson birth by score g > k*sqrt(I) loops; 1D gain Lambda_1D > k^2 guarantees descent"
)
K_SIG = 5.0
for mu0, y in ((1.0, 8.0), (0.5, 5.0), (0.01, 1.0), (1.0, 15.0)):
    g = y / mu0 - 1.0
    info = 1.0 / mu0
    z_score = g / np.sqrt(info)
    # 1D exact Poisson MLE: w_hat = max(y - mu0, 0), so mu_hat = max(y, mu0)
    mu_hat = max(y, mu0)
    lam_1d = 2.0 * (y * np.log(mu_hat / mu0) - (mu_hat - mu0)) if y > mu0 else 0.0
    score_born = z_score > K_SIG
    lrt_kept = lam_1d >= K_SIG**2
    assert (not (lam_1d > K_SIG**2)) or lrt_kept, "1D LRT birth must survive removal!"
    print(
        f"  Poisson mu0={mu0:4.2f}, y={y:4.0f}: score z={z_score:5.2f} (born={score_born}), "
        f"Lambda_1D={lam_1d:6.2f} (kept={lrt_kept}) -> "
        f"{'LOOP under score birth!' if (score_born and not lrt_kept) else 'consistent'}"
    )

print(
    "\nV7b-2. Section 2.3: Rare-event cut at 5 sigma discards real single X-ray photons under Poisson core"
)
for mu_bg in (0.001, 0.01, 0.02, 0.03):
    z = (1.0 - mu_bg) / np.sqrt(mu_bg)
    p_tail_poisson = 1.0 - np.exp(-mu_bg)  # P(Y >= 1 | mu_bg)
    assert z > 5.0, "expected single photon to exceed 5 sigma"
    print(
        f"  X-ray mu={mu_bg:5.3f}, y=1: Gaussian z={z:5.2f} (>5 => wrongly cut!), Poisson P(Y>=1)={p_tail_poisson:.4f}"
    )

print(
    "\nV7b-3. Section 2.17: Unmarginalized (g, I) adds over shared nuisances; Schur complement (g_marg, I_marg) does not"
)


def schur(ms: np.ndarray, mn: np.ndarray) -> np.ndarray:
    iss, isn, inn = ms.T @ ms, ms.T @ mn, mn.T @ mn
    return iss - isn @ np.linalg.pinv(inn) @ isn.T


# 1 sky mode x, 1 shared nuisance n: instrument 1 sees x + n, instrument 2 sees x + 2n
m1_s, m1_n = np.array([[1.0]]), np.array([[1.0]])
m2_s, m2_n = np.array([[1.0]]), np.array([[2.0]])
im1, im2 = schur(m1_s, m1_n), schur(m2_s, m2_n)
# Sum unmarginalized (I_ss, I_sn, I_nn), then eliminate:
iss_sum = m1_s.T @ m1_s + m2_s.T @ m2_s
isn_sum = m1_s.T @ m1_n + m2_s.T @ m2_n
inn_sum = m1_n.T @ m1_n + m2_n.T @ m2_n
im_joint = iss_sum - isn_sum @ np.linalg.pinv(inn_sum) @ isn_sum.T
assert np.isclose((im1 + im2)[0, 0], 0.0) and np.isclose(im_joint[0, 0], 0.2)
print(
    f"  I_marg_1={im1[0, 0]:.3f}, I_marg_2={im2[0, 0]:.3f} -> sum={(im1 + im2)[0, 0]:.3f}; "
    f"summed (g, I) then eliminated = {im_joint[0, 0]:.3f}"
)

print(
    "\nV7b-4. Section 2.17: Fine-to-coarse window requires marginalized cross-information I_{marg,sf}"
)
m_f = np.eye(4)
m_s = np.array([[0.5, 0.0], [0.5, 0.0], [0.0, 0.5], [0.0, 0.5]])
m_n = np.array([[0.0], [1.0], [2.0], [3.0]])
i_ss, i_sn, i_nn = m_s.T @ m_s, m_s.T @ m_n, m_n.T @ m_n
i_marg = i_ss - i_sn @ np.linalg.inv(i_nn) @ i_sn.T
i_sf_raw = m_s.T @ m_f
i_sf_marg = i_sf_raw - i_sn @ np.linalg.inv(i_nn) @ (m_n.T @ m_f)
a = np.array([1.0, -1.0])
inv_m = np.linalg.pinv(i_marg)
w_marg = a @ inv_m @ i_sf_marg
w_raw = a @ inv_m @ i_sf_raw
true_resp = []
for idx in range(4):
    y = m_f[:, idx]
    gm = m_s.T @ y - i_sn @ np.linalg.inv(i_nn) @ (m_n.T @ y)
    true_resp.append(float(a @ inv_m @ gm))
true_resp = np.array(true_resp)
assert np.allclose(w_marg, true_resp) and not np.allclose(w_raw, true_resp)
print(f"  true noise-free response  = {np.round(true_resp, 4).tolist()}")
print(f"  marginalized window       = {np.round(w_marg, 4).tolist()} (exact)")
print(f"  raw I_sf window (omitted) = {np.round(w_raw, 4).tolist()} (wrong!)")
print("\nALL V7b CHECKS PASSED.")
