"""How many fixed spectra does a non-negative mix need to follow a curved one-parameter family?

Two families, each fitted on a log-wavelength grid with weights 1/true (relative error):
  (a) blackbodies of temperature 3,000 to 30,000 K, photons per unit ln(wavelength);
  (b) one spectrum behind dust of depth A_V = 0 to 3, attenuation A(lam)/A_V = (lam/0.55 um)^-1.3 (illustrative power law).
The score is the largest relative error over wavelengths where the true spectrum exceeds 1% of its peak,
over 300 test members of the family.
"""

import numpy as np
from scipy.optimize import nnls

C2 = 14387.77  # um K


def bb(lam, temp):
    x = C2 / (lam * temp)
    return lam**-3 / np.expm1(x)


def worst(templates, tests):
    out = 0.0
    for y in tests:
        keep = y > 0.01 * y.max()
        a = (templates[:, keep] / y[keep]).T
        w, _ = nnls(a, np.ones(keep.sum()))
        out = max(out, np.abs(a @ w - 1).max())
    return out


for lo, hi, name in [
    (0.75, 5.0, "0.75 to 5 um (SPHEREx)"),
    (0.4, 5.0, "0.4 to 5 um (HST optical to JWST)"),
]:
    lam = np.geomspace(lo, hi, 240)
    print(f"\nwavelengths {name}")
    tt = np.geomspace(3000, 30000, 300)
    tests = np.array([bb(lam, t) for t in tt])
    print("  (a) blackbodies 3,000 to 30,000 K, stretch held at zero")
    for k in (2, 3, 4, 6, 8, 12, 16, 24, 32):
        nodes = np.geomspace(3000, 30000, k)
        tem = np.array([bb(lam, t) for t in nodes])
        print(
            f"      {k:3d} spectra: worst relative error {100 * worst(tem, tests):7.2f} %"
        )
    kap = (lam / 0.55) ** -1.3 / 1.086
    av = np.linspace(0, 3, 300)
    tests = np.array([np.exp(-a * kap) for a in av])
    print("  (b) dust depth A_V 0 to 3 in front of one spectrum")
    for k in (2, 3, 4, 6, 8, 12):
        nodes = np.linspace(0, 3, k)
        tem = np.array([np.exp(-a * kap) for a in nodes])
        print(
            f"      {k:3d} copies:  worst relative error {100 * worst(tem, tests):7.2f} %"
        )
