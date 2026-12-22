"""Numbers quoted in onesky.md section 2 (version 6, 27 November 2026).

Each block prints one number that the document states as *calculated*.
"""

import numpy as np

# 1. One jansky in photons per square metre, second and unit ln(wavelength).
#    Photons per unit frequency: F_nu / (h nu); per unit ln(nu): F_nu / h.
h_planck = 6.62607015e-34
print("1 Jy =", 1e-26 / h_planck, "photons m^-2 s^-1 per unit ln(lambda)")
print("AB 0 =", 3631e-26 / h_planck, "photons m^-2 s^-1 per unit ln(lambda)")

# 2. Span of ln(wavelength) from 0.1 nm to 10 m.
print("ln(10 m / 0.1 nm) =", np.log(10.0 / 1e-10))

# 3. Cost of uniform light F over an area A of uniform noise variance V per pixel:
#    one top-hat atom against four top-hat atoms of a quarter of the area.
#    Information of a unit of light spread over a pixels: a * (1/a)^2 / V = 1/(a V).
A, V, F, k = 4096.0, 1.0, 1.0, 5.0
one = k * np.sqrt(1.0 / (A * V)) * F
four = 4 * k * np.sqrt(1.0 / (A / 4 * V)) * (F / 4)
print("cost of four quarter atoms over cost of one:", four / one)

# 4. Ripple of equal Gaussians on a square lattice of unit spacing, against their width.
xs = np.linspace(0.0, 1.0, 201)
gx, gy = np.meshgrid(xs, xs)
for width in (0.5, 0.75, 1.0):
    total = np.zeros_like(gx)
    for ix in range(-12, 14):
        for iy in range(-12, 14):
            total += np.exp(-((gx - ix) ** 2 + (gy - iy) ** 2) / (2 * width**2))
    print(
        f"lattice of Gaussians, width {width} spacing: (max-min)/mean = {np.ptp(total) / total.mean():.2e}"
    )

# 5. A round Gaussian atom seen by one pair of receivers: amplitude exp(-2 pi^2 B^T C B / lambda^2).
fwhm_arcsec = 1.0
sigma = fwhm_arcsec / 2.3548200450309493 / 206264.80624709636  # radians
for b_over_lambda in (1e4, 1e5, 1e6):
    print(
        f"1 arcsec atom at {b_over_lambda:.0e} wavelengths: amplitude {np.exp(-2 * np.pi**2 * (b_over_lambda * sigma) ** 2):.3f}"
    )
# direct check of the closed form at 1e5 wavelengths, by quadrature in one dimension
r = np.linspace(-12 * sigma, 12 * sigma, 200001)
gauss = np.exp(-(r**2) / (2 * sigma**2)) / np.sqrt(2 * np.pi * sigma**2)
print("  by quadrature:", abs(np.trapezoid(gauss * np.exp(-2j * np.pi * 1e5 * r), r)))

# 6. An error of a fraction eps of the noise in every datum, of one sign, summed over N data:
#    bias of the sum in units of the noise of the sum.
eps, N = 0.1, 1e6
print(
    "coherent error of 0.1 sigma over 1e6 data:",
    eps * np.sqrt(N),
    "standard deviations of the sum",
)
