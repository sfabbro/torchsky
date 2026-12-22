"""Checks of the third outside review of onesky.md section 2 (26 Nov 2026). Noise-free expectations; unit variance."""

import numpy as np
from scipy.optimize import minimize

# --- 1A: does a linear cost on the weight bias the size of an atom?
n = 61
y, x = np.mgrid[:n, :n] - n // 2


def prof(s):
    return np.exp(-(x**2 + y**2) / (2 * s * s)) / (2 * np.pi * s * s)


s_true, k = 2.0, 5.0
print("1A  size of one Gaussian atom (true 2.000 px), cost k = 5 standard deviations")
for snr in (20.0, 50.0, 1000.0):
    iota_t = (prof(s_true) ** 2).sum()
    a_true = snr / np.sqrt(iota_t)
    d = a_true * prof(s_true)

    def fit(mode):
        def J(p):
            a, s = p[0] * a_true, p[1]
            P = prof(s)
            iota = (P**2).sum()
            c = {
                "frozen": k * np.sqrt(iota_t),
                "through": k * np.sqrt(iota),
                "none": 0.0,
            }[mode]
            return 0.5 * ((d - a * P) ** 2).sum() + c * a

        r = minimize(
            J,
            [0.9, s_true],
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-14, maxiter=20000),
        )
        return r.x

    out = {m: fit(m) for m in ("frozen", "through", "none")}
    print(
        f"    S/N {snr:6.0f}: cost held fixed  size {out['frozen'][1]:.4f} ({100 * (out['frozen'][1] / s_true - 1):+.2f}%, "
        f"predicted {-100 * k / (2 * snr):+.2f}%), weight {100 * (out['frozen'][0] - 1):+.2f}%;  "
        f"cost following the size  size {out['through'][1]:.4f};  refit with no cost  size {out['none'][1]:.4f}, weight {100 * (out['none'][0] - 1):+.3f}%"
    )

# --- 1B: sum over orders in the predictor's worth
Pi = np.array([0.7, 0.1, 0.1, 0.1])
smooth = np.mean(np.log(Pi / 0.25))
point = np.log(Pi[0] / 0.25)
print(
    f"\n1B  predicted split (0.7, 0.1, 0.1, 0.1): smooth light {smooth:+.3f} per order, compact light {point:+.3f} per order;"
    f" over 20 orders {20 * smooth:+.1f} and {20 * point:+.1f}; a perfect split gives ln 4 = {np.log(4):.3f} per order, {20 * np.log(4):.1f} over 20"
)
for r in (10, 1000, 1e-3):
    L = np.log(r)
    print(
        f"    exact rule, k=5, full trust, expected {r:g} times ignorance: threshold {np.sqrt(max(25 - 2 * L, 0)):.2f} standard deviations"
    )

# --- 2.1: weight before attenuation against light that arrives
lam = np.geomspace(0.1, 5.0, 4000)
u = np.log(lam)
E = (lam / 0.55) ** -1.3
E = E - E.min()
T = lam**-3 / np.expm1(
    14387.77 / (lam * 20000.0)
)  # one blue spectrum, photons per ln(wavelength)
T /= np.trapezoid(T, u)
print(
    "\n2.1 one blue spectrum (thermal, 20,000 K) behind a depth alpha on a curve ~ wavelength^-1.3"
)
for alpha in (1, 3, 5, 10):
    Z = np.trapezoid(np.exp(-alpha * E) * T, u)
    red = lam > 0.75
    Zred = np.trapezoid((np.exp(-alpha * E) * T)[red], u[red]) / np.trapezoid(
        T[red], u[red]
    )
    print(
        f"    alpha {alpha:2d}: share that arrives Z = {Z:.2e} (weight before attenuation is {1 / Z:.1e} times the arriving light);"
        f" share arriving beyond 0.75 um of what was emitted there {Zred:.2e}"
    )

# --- section 3: alias of Gaussian placing on a grid 3 times finer than the pixel
print(
    "\n3   placing Gaussian of width sg (in grid steps h = pixel/3): first alias at the pixel's Nyquist frequency"
)
for sg in (0.75, 0.95, 1.10):
    kq, k1 = 1 / 6, 5 / 6
    print(
        f"    sg = {sg:.2f} h: {np.exp(-2 * np.pi**2 * sg**2 * (k1**2 - kq**2)):.1e};"
        f" stencil half-width for a truncation of 1e-6: {sg * np.sqrt(2 * np.log(1e6)):.1f} h"
    )
