"""Numbers and identities quoted in onesky.md section 2 for polarisation and for the noise of light
(27 November 2026). Each block prints what the document states as *calculated*."""

import numpy as np

rng = np.random.default_rng(0)


def coherency(i, q, u, v):
    """2 x 2 matrix of the light: half of [[I+Q, U+iV], [U-iV, I-Q]]."""
    return 0.5 * np.array([[i + q, u + 1j * v], [u - 1j * v, i - q]])


def stokes(x):
    return np.real(
        np.array(
            [x[0, 0] + x[1, 1], x[0, 0] - x[1, 1], 2 * x[0, 1].real, 2 * x[0, 1].imag]
        )
    )


# 1. A 2 x 2 matrix is non-negative exactly when I >= sqrt(Q^2 + U^2 + V^2).
agree = 0
for _ in range(20000):
    i, q, u, v = rng.normal(size=4)
    psd = np.linalg.eigvalsh(coherency(i, q, u, v)).min() >= 0
    agree += psd == (i >= np.sqrt(q * q + u * u + v * v))
print("non-negative matrix <=> I >= |(Q,U,V)|: agree in", agree, "of 20000 draws")

# 2. An instrument blind to polarisation reads the trace; one receiver of one polarisation reads half of unpolarised light;
#    the correlation of two receivers is trace(h x) with h = a2^H a1.
x = coherency(3.0, 0.4, -0.7, 0.2)
print("blind instrument, trace(1 x):", np.trace(np.eye(2) @ x).real, "= I = 3")
a1 = np.array([[1.0, 0.0]])
print(
    "one polarisation on unpolarised light of I=3:",
    (a1 @ coherency(3, 0, 0, 0) @ a1.conj().T).real.item(),
)
a1 = rng.normal(size=(1, 2)) + 1j * rng.normal(size=(1, 2))
a2 = rng.normal(size=(1, 2)) + 1j * rng.normal(size=(1, 2))
print(
    "a1 x a2^H - trace(a2^H a1 x):",
    abs((a1 @ x @ a2.conj().T).item() - np.trace(a2.conj().T @ a1 @ x)),
)

# 3. A rotation of the polarisation by phi keeps I and V and turns (Q, U) by 2 phi.
phi = 0.3
rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
s0, s1 = stokes(x), stokes(rot @ x @ rot.T)
turned = np.array(
    [
        s0[1] * np.cos(2 * phi) - s0[2] * np.sin(2 * phi),
        s0[1] * np.sin(2 * phi) + s0[2] * np.cos(2 * phi),
    ]
)
print(
    "rotation: I, V unchanged:",
    np.allclose([s0[0], s0[3]], [s1[0], s1[3]]),
    "; (Q,U) turned by 2 phi:",
    np.allclose(turned, s1[1:3]),
)

# 4. An instrument whose throughput differs by a fraction d between two polarisations, on light polarised at a fraction P:
#    the recorded level changes by +- d P as the instrument turns.
for d in (0.01, 0.05):
    for pol in (0.1, 0.2):
        h = np.diag([1 + d, 1 - d])
        levels = []
        for ang in np.linspace(0, np.pi, 181):
            r = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            levels.append(np.trace(h @ r @ coherency(1.0, pol, 0, 0) @ r.T).real)
        print(
            f"d={d}, P={pol}: level changes by +-{(max(levels) - min(levels)) / 2:.4f} of the light (d P = {d * pol:.4f})"
        )

# 5. Noise of thermal light counted over m independent modes: variance = mean + mean^2 / m.
for mean, m in ((5.0, 1), (5.0, 20), (2000.0, 50), (0.3, 4)):
    intensity = rng.gamma(shape=m, scale=mean / m, size=2_000_000)
    counts = rng.poisson(intensity)
    print(
        f"mean {mean}, m {m}: simulated variance {counts.var():.4g}, mean + mean^2/m = {mean + mean**2 / m:.4g}"
    )

# 6. Photons per mode: a receiver at 30 K and 1.4 GHz; zodiacal light at 1 micrometre (300 nW m^-2 sr^-1, from memory).
h_p, k_b, c = 6.62607015e-34, 1.380649e-23, 2.99792458e8
nu = 1.4e9
print("photons per mode, 30 K at 1.4 GHz:", 1 / np.expm1(h_p * nu / (k_b * 30.0)))
lam = 1e-6
i_nu = 300e-9 / (c / lam)
print(
    "photons per mode, zodiacal light at 1 micrometre:",
    i_nu * lam**2 / (2 * h_p * c / lam),
)

# 7. Angle of polarisation at a reference wavelength and the rotation: uncorrelated when the reference is the
#    weighted mean of the curve (here lambda^2) over the data.
lam2 = np.linspace(0.03, 0.06, 40) ** 2
for ref in (0.0, lam2.mean()):
    design = np.stack([np.ones_like(lam2), lam2 - ref], axis=1)
    cov = np.linalg.inv(design.T @ design)
    print(
        f"reference lambda^2 = {ref:.5f}: correlation of angle and rotation = {cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]):+.3f}"
    )
