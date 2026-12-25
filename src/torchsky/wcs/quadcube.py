"""Quadrilateralized spherical cube WCS projections (TSC, CSC, QSC).

Paper II Sec.5.6 / WCSLIB face layout: six faces in a +-shaped cross,
each 90° on a side, origin at the centre of face 1.
  Face 0: +Z (north) at (0, 90)
  Faces 1..4: equatorial at (0,0), (90,0), (180,0), (270,0)
  Face 5: -Z (south) at (0, -90)

Native reference: (phi_0, theta_0) = (0, 0).
"""

from __future__ import annotations

import torch
from torch import Tensor
from typing import Tuple

from ._math import _hypot

D2R = 0.017453292519943295
R2D = 57.29577951308232
_INV_SQRT2 = 0.7071067811865476

# Face centres (cx, cy) in degrees — Paper II / WCSLIB.
_FACE_CENTRES = (
    (0.0, 90.0),
    (0.0, 0.0),
    (90.0, 0.0),
    (180.0, 0.0),
    (270.0, 0.0),
    (0.0, -90.0),
)

# Chan & O'Neill (1975) CSC forward polynomial coefficients.
_CSC_GSTAR = 1.37484847732
_CSC_M = 0.004869491981
_CSC_GAMMA = -0.13161671474
_CSC_OMEGA1 = -0.159596235474
_CSC_D0 = 0.0759196200467
_CSC_D1 = -0.0217762490699
_CSC_C00 = 0.141189631152
_CSC_C10 = 0.0809701286525
_CSC_C01 = -0.281528535557
_CSC_C11 = 0.15384112876
_CSC_C20 = -0.178251207466
_CSC_C02 = 0.106959469314

# CSC inverse polynomial coefficients.
_CSC_P00 = -0.27292696
_CSC_P10 = -0.07629969
_CSC_P20 = -0.22797056
_CSC_P30 = 0.54852384
_CSC_P40 = -0.62930065
_CSC_P50 = 0.25795794
_CSC_P60 = 0.02584375
_CSC_P01 = -0.02819452
_CSC_P11 = -0.01471565
_CSC_P21 = 0.48051509
_CSC_P31 = -1.74114454
_CSC_P41 = 1.71547508
_CSC_P51 = -0.53022337
_CSC_P02 = 0.27058160
_CSC_P12 = -0.56800938
_CSC_P22 = 0.30803317
_CSC_P32 = 0.98938102
_CSC_P42 = -0.83180469
_CSC_P03 = -0.60441560
_CSC_P13 = 1.50880086
_CSC_P23 = -0.93678576
_CSC_P33 = 0.08693841
_CSC_P04 = 0.93412077
_CSC_P14 = -1.41601920
_CSC_P24 = 0.33887446
_CSC_P05 = -0.63915306
_CSC_P15 = 0.52032238
_CSC_P06 = 0.14381585

# Inverse Horner terms, innermost coefficient last (WCSLIB cscx2s).
_CSC_INV_Z0 = (_CSC_P00, _CSC_P10, _CSC_P20, _CSC_P30, _CSC_P40, _CSC_P50, _CSC_P60)
_CSC_INV_Z1 = (_CSC_P01, _CSC_P11, _CSC_P21, _CSC_P31, _CSC_P41, _CSC_P51)
_CSC_INV_Z2 = (_CSC_P02, _CSC_P12, _CSC_P22, _CSC_P32, _CSC_P42)
_CSC_INV_Z3 = (_CSC_P03, _CSC_P13, _CSC_P23, _CSC_P33)
_CSC_INV_Z4 = (_CSC_P04, _CSC_P14, _CSC_P24)
_CSC_INV_Z5 = (_CSC_P05, _CSC_P15)


# WCSLIB evaluates the CSC polynomials in float32 C. ``a*b + c`` is always two
# separately rounded float32 operations here, on every device and platform, so
# results are identical everywhere. An FMA-contracting WCSLIB build (AArch64,
# e.g. macOS arm64 astropy wheels) can differ by one float32 ulp in those steps;
# baseline x86-64 builds match exactly.


def _madd(acc: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """``acc + a * b`` as two separately rounded float32 ops (never fused)."""
    return acc + a * b


def _msub(acc: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """``acc - a * b`` with the same fusing rule as :func:`_madd`."""
    return _madd(acc, -a, b)


def _horner_addcmul(x: Tensor, coeffs: tuple[float, ...]) -> Tensor:
    """Float32 Horner, ``a + x*b`` per step, rounded like WCSLIB/C."""
    acc = x.new_tensor(coeffs[-1])
    for coeff in reversed(coeffs[:-1]):
        acc = _madd(x.new_tensor(coeff), x, acc)
    return acc


def _horner_addcmul_terms(x: Tensor, terms: tuple[Tensor, ...]) -> Tensor:
    acc = terms[-1]
    for term in reversed(terms[:-1]):
        acc = _madd(term, x, acc)
    return acc


def project_quadcube(
    xi: Tensor,
    eta: Tensor,
    projection_code: str,
) -> Tuple[Tensor, Tensor]:
    """Inverse quad-cube: plane (xi, eta) -> native (phi, theta)."""
    code = projection_code.upper()
    if code == "TSC":
        return _tsc_x2s(xi, eta)
    if code == "CSC":
        return _csc_x2s(xi, eta)
    if code == "QSC":
        return _qsc_x2s(xi, eta)
    raise NotImplementedError(f"Quad-cube code {projection_code} not implemented.")


def deproject_quadcube(
    phi: Tensor,
    theta: Tensor,
    projection_code: str,
) -> Tuple[Tensor, Tensor]:
    """Forward quad-cube: native (phi, theta) -> plane (xi, eta)."""
    code = projection_code.upper()
    if code == "TSC":
        return _tsc_s2x(phi, theta)
    if code == "CSC":
        return _csc_s2x(phi, theta)
    if code == "QSC":
        return _qsc_s2x(phi, theta)
    raise NotImplementedError(
        f"Quad-cube forward projection {projection_code} not implemented."
    )


def _direction_cosines(phi: Tensor, theta: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    p = phi * D2R
    t = theta * D2R
    ct = torch.cos(t)
    return ct * torch.cos(p), ct * torch.sin(p), torch.sin(t)


def _face_from_lmn(
    lx: Tensor, m: Tensor, n: Tensor
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pick dominating face; return face, xi, eta, zeta (face-local)."""
    face = torch.zeros_like(lx, dtype=torch.long)
    zeta = n.clone()
    # Face 1: +lx
    better = lx > zeta
    face = torch.where(better, torch.ones_like(face), face)
    zeta = torch.where(better, lx, zeta)
    # Face 2: +m
    better = m > zeta
    face = torch.where(better, torch.full_like(face, 2), face)
    zeta = torch.where(better, m, zeta)
    # Face 3: -lx
    better = -lx > zeta
    face = torch.where(better, torch.full_like(face, 3), face)
    zeta = torch.where(better, -lx, zeta)
    # Face 4: -m
    better = -m > zeta
    face = torch.where(better, torch.full_like(face, 4), face)
    zeta = torch.where(better, -m, zeta)
    # Face 5: -n
    better = -n > zeta
    face = torch.where(better, torch.full_like(face, 5), face)
    zeta = torch.where(better, -n, zeta)

    xi = torch.where(
        face == 0,
        m,
        torch.where(
            face == 1,
            m,
            torch.where(
                face == 2,
                -lx,
                torch.where(
                    face == 3,
                    -m,
                    torch.where(face == 4, lx, m),
                ),
            ),
        ),
    )
    eta = torch.where(
        face == 0,
        -lx,
        torch.where(
            face == 1,
            n,
            torch.where(
                face == 2,
                n,
                torch.where(
                    face == 3,
                    n,
                    torch.where(face == 4, n, lx),
                ),
            ),
        ),
    )
    return face, xi / zeta, eta / zeta, zeta


def _face_to_xy(face: Tensor, xf: Tensor, yf: Tensor) -> Tuple[Tensor, Tensor]:
    cx = torch.zeros_like(xf)
    cy = torch.zeros_like(yf)
    for f, (fcx, fcy) in enumerate(_FACE_CENTRES):
        m = face == f
        cx = torch.where(m, torch.full_like(cx, fcx), cx)
        cy = torch.where(m, torch.full_like(cy, fcy), cy)
    return cx + 45.0 * xf, cy + 45.0 * yf


def _face_to_xy_f32(face: Tensor, xf: Tensor, yf: Tensor) -> Tuple[Tensor, Tensor]:
    """``45 * float32(face_offset + xf)`` as WCSLIB ``cscs2x`` (offsets in face units)."""
    cx = torch.zeros_like(xf)
    cy = torch.zeros_like(yf)
    for f, (fcx, fcy) in enumerate(_FACE_CENTRES):
        m = face == f
        cx = torch.where(m, torch.full_like(cx, fcx / 45.0), cx)
        cy = torch.where(m, torch.full_like(cy, fcy / 45.0), cy)
    x32 = (cx.to(torch.float32) + xf.to(torch.float32)).to(xf.dtype)
    y32 = (cy.to(torch.float32) + yf.to(torch.float32)).to(yf.dtype)
    return 45.0 * x32, 45.0 * y32


def _xy_to_face_f32(x: Tensor, y: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """CSC plane -> face and face-local ``(xf, yf)`` following WCSLIB ``cscx2s``.

    WCSLIB keeps ``xf = x / 45`` in a float32, applies the ``xf < -1`` wrap and
    classifies the face on those float32 values, then subtracts the face offset
    (rounded to float32 again). Faces away from the base face therefore carry the
    float32 rounding of the whole cross-layout coordinate (up to 2.4e-7 face units,
    1e-5 deg).
    """
    _, _, _, valid = _xy_to_face(x, y)
    w1 = 1.0 / 45.0
    dt = x.dtype
    xs = (x * w1).to(torch.float32)
    ys = (y * w1).to(torch.float32)
    xs = torch.where(xs < -1.0, xs + 8.0, xs)
    x64 = xs.to(dt)
    y64 = ys.to(dt)
    face = torch.ones_like(xs, dtype=torch.long)
    xoff = torch.zeros_like(x64)
    yoff = torch.zeros_like(y64)
    f4, f3, f2 = x64 > 5.0, x64 > 3.0, x64 > 1.0
    f0, f5 = y64 > 1.0, y64 < -1.0
    face = torch.where(f5, torch.full_like(face, 5), face)
    face = torch.where(f0, torch.zeros_like(face), face)
    face = torch.where(f2, torch.full_like(face, 2), face)
    face = torch.where(f3, torch.full_like(face, 3), face)
    face = torch.where(f4, torch.full_like(face, 4), face)
    xoff = torch.where(f2, torch.full_like(xoff, 2.0), xoff)
    xoff = torch.where(f3, torch.full_like(xoff, 4.0), xoff)
    xoff = torch.where(f4, torch.full_like(xoff, 6.0), xoff)
    yoff = torch.where(f5 & ~f2, torch.full_like(yoff, -2.0), yoff)
    yoff = torch.where(f0 & ~f2, torch.full_like(yoff, 2.0), yoff)
    xf = (x64 - xoff).to(torch.float32).to(dt)
    yf = (y64 - yoff).to(torch.float32).to(dt)
    return face, torch.clamp(xf, -1.0, 1.0), torch.clamp(yf, -1.0, 1.0), valid


def _xy_to_face(x: Tensor, y: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return face, xf, yf, valid for plane points on the cross layout."""
    # Cross layout spans x in [-45, 315]; WCSLIB wraps x < -45 by +360 (tscx2s etc.).
    x = torch.where(x < -45.0, x + 360.0, x)
    face = torch.full_like(x, -1, dtype=torch.long)
    xf = torch.zeros_like(x)
    yf = torch.zeros_like(y)
    valid = torch.zeros_like(x, dtype=torch.bool)
    for f, (cx, cy) in enumerate(_FACE_CENTRES):
        fx = (x - cx) / 45.0
        fy = (y - cy) / 45.0
        inside = (fx.abs() <= 1.0 + 1e-9) & (fy.abs() <= 1.0 + 1e-9) & (~valid)
        face = torch.where(inside, torch.full_like(face, f), face)
        xf = torch.where(inside, torch.clamp(fx, -1.0, 1.0), xf)
        yf = torch.where(inside, torch.clamp(fy, -1.0, 1.0), yf)
        valid = valid | inside
    return face, xf, yf, valid


def _lmn_to_native(lx: Tensor, m: Tensor, n: Tensor) -> Tuple[Tensor, Tensor]:
    # atan2 keeps theta accurate next to the poles (|n| -> 1), where asin(n)
    # loses half the digits (2e-3 deg in float32).
    theta = torch.atan2(n, _hypot(lx, m)) * R2D
    pole = (lx == 0.0) & (m == 0.0)
    phi = torch.where(pole, torch.zeros_like(lx), torch.atan2(m, lx) * R2D)
    return phi, theta


# ---------------------------------------------------------------------------
# TSC
# ---------------------------------------------------------------------------


def _tsc_s2x(phi: Tensor, theta: Tensor) -> Tuple[Tensor, Tensor]:
    lx, m, n = _direction_cosines(phi, theta)
    # Face selection matching fitsy/WCSLIB (dominating absolute component).
    abs_l, abs_m, abs_n = lx.abs(), m.abs(), n.abs()
    face = torch.zeros_like(lx, dtype=torch.long)
    # Prefer polar when |n| dominates
    north = (n >= abs_l) & (n >= abs_m)
    south = (~north) & (-n >= abs_l) & (-n >= abs_m)
    face = torch.where(south, torch.full_like(face, 5), face)
    eq = ~(north | south)
    f1 = eq & (lx >= abs_m) & (lx >= abs_n)
    f2 = eq & (~f1) & (m >= abs_l) & (m >= abs_n)
    f3 = eq & (~f1) & (~f2) & (-lx >= abs_m) & (-lx >= abs_n)
    f4 = eq & (~f1) & (~f2) & (~f3)
    face = torch.where(f1, torch.ones_like(face), face)
    face = torch.where(f2, torch.full_like(face, 2), face)
    face = torch.where(f3, torch.full_like(face, 3), face)
    face = torch.where(f4, torch.full_like(face, 4), face)
    # Keep face 0 where north
    face = torch.where(north, torch.zeros_like(face), face)

    xi = torch.where(
        face == 0,
        m / n,
        torch.where(
            face == 5,
            m / (-n),
            torch.where(
                face == 1,
                m / lx,
                torch.where(
                    face == 2,
                    -lx / m,
                    torch.where(face == 3, -m / (-lx), lx / (-m)),
                ),
            ),
        ),
    )
    eta = torch.where(
        face == 0,
        -lx / n,
        torch.where(
            face == 5,
            lx / (-n),
            torch.where(
                face == 1,
                n / lx,
                torch.where(
                    face == 2,
                    n / m,
                    torch.where(face == 3, n / (-lx), n / (-m)),
                ),
            ),
        ),
    )
    return _face_to_xy(face, xi, eta)


def _tsc_x2s(xi: Tensor, eta: Tensor) -> Tuple[Tensor, Tensor]:
    face, xf, yf, valid = _xy_to_face(xi, eta)
    norm = torch.sqrt(1.0 + xf * xf + yf * yf)
    lx = torch.where(
        face == 0,
        -yf / norm,
        torch.where(
            face == 1,
            1.0 / norm,
            torch.where(
                face == 2,
                -xf / norm,
                torch.where(
                    face == 3,
                    -1.0 / norm,
                    torch.where(face == 4, xf / norm, yf / norm),
                ),
            ),
        ),
    )
    m = torch.where(
        face == 0,
        xf / norm,
        torch.where(
            face == 1,
            xf / norm,
            torch.where(
                face == 2,
                1.0 / norm,
                torch.where(
                    face == 3,
                    -xf / norm,
                    torch.where(face == 4, -1.0 / norm, xf / norm),
                ),
            ),
        ),
    )
    n = torch.where(
        face == 0,
        1.0 / norm,
        torch.where(
            face == 5,
            -1.0 / norm,
            yf / norm,
        ),
    )
    phi, theta = _lmn_to_native(lx, m, n)
    nan = torch.full_like(phi, float("nan"))
    return torch.where(valid, phi, nan), torch.where(valid, theta, nan)


# ---------------------------------------------------------------------------
# CSC
# ---------------------------------------------------------------------------


def _csc_forward_poly(chi: Tensor, psi: Tensor) -> Tensor:
    # WCSLIB cscs2x evaluates this polynomial in float32 (uncontracted Horner).
    chi_f = chi.to(dtype=torch.float32)
    psi_f = psi.to(dtype=torch.float32)
    chi2 = chi_f * chi_f
    psi2 = psi_f * psi_f
    one = chi2.new_tensor(1.0)
    chi2co = one - chi2
    psi2co = one - psi2
    chi4 = torch.where(chi2 > 1.0e-16, chi2 * chi2, torch.zeros_like(chi2))
    psi4 = torch.where(psi2 > 1.0e-16, psi2 * psi2, torch.zeros_like(psi2))
    chipsi = (chi_f * psi_f).abs()
    chi2psi2 = torch.where(chipsi > 1.0e-16, chi2 * psi2, torch.zeros_like(chi2))
    inner = _madd(
        _madd(chi2.new_tensor(_CSC_C00), chi2.new_tensor(_CSC_C10), chi2),
        chi2.new_tensor(_CSC_C01),
        psi2,
    )
    inner = _madd(inner, chi2.new_tensor(_CSC_C11), chi2psi2)
    inner = _madd(inner, chi2.new_tensor(_CSC_C20), chi4)
    inner = _madd(inner, chi2.new_tensor(_CSC_C02), psi4)
    mid = _madd(
        _madd(chi2.new_tensor(_CSC_M) * chi2, chi2.new_tensor(_CSC_GAMMA), chi2co),
        psi2co,
        inner,
    )
    omega = _msub(
        chi2.new_tensor(_CSC_OMEGA1),
        chi2co,
        _madd(chi2.new_tensor(_CSC_D0), chi2.new_tensor(_CSC_D1), chi2),
    )
    gterm = _madd(
        _madd(chi2.new_tensor(_CSC_GSTAR), psi2, mid),
        chi2,
        omega,
    )
    out = chi_f * _madd(chi2, chi2co, gterm)
    return out.to(dtype=chi.dtype)


def _csc_inverse_poly(xf: Tensor, yf: Tensor) -> Tensor:
    xf_f = xf.to(dtype=torch.float32)
    yf_f = yf.to(dtype=torch.float32)
    xx = xf_f * xf_f
    yy = yf_f * yf_f
    z0 = _horner_addcmul(xx, _CSC_INV_Z0)
    z1 = _horner_addcmul(xx, _CSC_INV_Z1)
    z2 = _horner_addcmul(xx, _CSC_INV_Z2)
    z3 = _horner_addcmul(xx, _CSC_INV_Z3)
    z4 = _horner_addcmul(xx, _CSC_INV_Z4)
    z5 = _horner_addcmul(xx, _CSC_INV_Z5)
    chi = _horner_addcmul_terms(yy, (z0, z1, z2, z3, z4, z5, xx.new_tensor(_CSC_P06)))
    one_minus_xx = xx.new_tensor(1.0) - xx
    return _madd(xf_f, xf_f * one_minus_xx, chi)


def _csc_s2x(phi: Tensor, theta: Tensor) -> Tuple[Tensor, Tensor]:
    lx, m, n = _direction_cosines(phi, theta)
    face, chi, psi, _ = _face_from_lmn(lx, m, n)
    xf = torch.clamp(_csc_forward_poly(chi, psi), -1.0, 1.0)
    yf = torch.clamp(_csc_forward_poly(psi, chi), -1.0, 1.0)
    # WCSLIB keeps x0 + xf in a float32 variable (face offsets reach 6), so the
    # plane coordinate is quantised to float32 ulps at |x0 + xf| (up to 4.8e-7).
    return _face_to_xy_f32(face, xf, yf)


def _csc_x2s(xi: Tensor, eta: Tensor) -> Tuple[Tensor, Tensor]:
    face, xf, yf, valid = _xy_to_face_f32(xi, eta)
    chi = _csc_inverse_poly(xf, yf)
    psi = _csc_inverse_poly(yf, xf)
    # WCSLIB: float32 χ²+ψ², then double sqrt. Promoting first is the 8 mas gap.
    sumsq = _madd(psi * psi, chi, chi).to(dtype=xi.dtype)
    t = 1.0 / torch.sqrt(sumsq + 1.0)
    chi = chi.to(dtype=xi.dtype)
    psi = psi.to(dtype=xi.dtype)
    lx = torch.where(
        face == 0,
        -psi * t,
        torch.where(
            face == 1,
            t,
            torch.where(
                face == 2,
                -chi * t,
                torch.where(
                    face == 3,
                    -t,
                    torch.where(face == 4, chi * t, psi * t),
                ),
            ),
        ),
    )
    m = torch.where(
        face == 0,
        chi * t,
        torch.where(
            face == 1,
            chi * t,
            torch.where(
                face == 2,
                t,
                torch.where(
                    face == 3,
                    -chi * t,
                    torch.where(face == 4, -t, chi * t),
                ),
            ),
        ),
    )
    n = torch.where(
        face == 0,
        t,
        torch.where(face == 5, -t, psi * t),
    )
    phi, theta = _lmn_to_native(lx, m, n)
    if n.dtype == torch.float64:
        # The float32 sum leaves (l, m, n) a little off unit length, which atan2
        # removes; WCSLIB takes asin(n), 0.03 mas away.
        theta = torch.asin(n) * R2D
    nan = torch.full_like(phi, float("nan"))
    return torch.where(valid, phi, nan), torch.where(valid, theta, nan)


# ---------------------------------------------------------------------------
# QSC
# ---------------------------------------------------------------------------


def _qsc_s2x(phi: Tensor, theta: Tensor) -> Tuple[Tensor, Tensor]:
    north_pole = (theta - 90.0).abs() < 1e-12
    south_pole = (theta + 90.0).abs() < 1e-12
    lx, m, n = _direction_cosines(phi, theta)
    face, _, _, _ = _face_from_lmn(lx, m, n)

    # Remap (xi, eta, zeta) per face
    xi = torch.where(
        face == 1,
        m,
        torch.where(
            face == 2,
            -lx,
            torch.where(
                face == 3,
                -m,
                torch.where(face == 4, lx, torch.where(face == 5, m, m)),
            ),
        ),
    )
    eta = torch.where(
        face == 1,
        n,
        torch.where(
            face == 2,
            n,
            torch.where(
                face == 3,
                n,
                torch.where(face == 4, n, torch.where(face == 5, lx, -lx)),
            ),
        ),
    )
    zeta = torch.where(
        face == 1,
        lx,
        torch.where(
            face == 2,
            m,
            torch.where(
                face == 3,
                -lx,
                torch.where(face == 4, -m, torch.where(face == 5, -n, n)),
            ),
        ),
    )
    # 1 - zeta = (xi^2 + eta^2) / (1 + zeta) for unit direction cosines: no
    # cancellation next to the face centre (zeta -> 1), where 1 - zeta lost
    # most float32 digits (WCSLIB switches to a small-angle form there).
    zeco = (xi * xi + eta * eta) / (1.0 + zeta)
    origin = (xi == 0.0) & (eta == 0.0)
    direct = xi.abs() >= eta.abs()

    omega_d = torch.where(xi == 0.0, torch.zeros_like(xi), eta / xi)
    tau_d = 1.0 + omega_d * omega_d
    mag_d = torch.sqrt(
        torch.clamp(zeco / (1.0 - 1.0 / torch.sqrt(1.0 + tau_d)), min=0.0)
    )
    xf_d = torch.sign(xi) * mag_d
    # Avoid sign(0)=0 leaving xf=0 incorrectly for torch.sign
    xf_d = torch.where(xi == 0.0, torch.zeros_like(xf_d), xf_d)
    inner_d = (
        torch.atan(omega_d) - torch.asin(omega_d / torch.sqrt(tau_d + tau_d))
    ) * R2D
    yf_d = (xf_d / 15.0) * inner_d

    omega_i = torch.where(eta == 0.0, torch.zeros_like(eta), xi / eta)
    tau_i = 1.0 + omega_i * omega_i
    mag_i = torch.sqrt(
        torch.clamp(zeco / (1.0 - 1.0 / torch.sqrt(1.0 + tau_i)), min=0.0)
    )
    yf_i = torch.sign(eta) * mag_i
    yf_i = torch.where(eta == 0.0, torch.zeros_like(yf_i), yf_i)
    inner_i = (
        torch.atan(omega_i) - torch.asin(omega_i / torch.sqrt(tau_i + tau_i))
    ) * R2D
    xf_i = (yf_i / 15.0) * inner_i

    xf = torch.where(origin, torch.zeros_like(xi), torch.where(direct, xf_d, xf_i))
    yf = torch.where(origin, torch.zeros_like(eta), torch.where(direct, yf_d, yf_i))
    xf = torch.clamp(xf, -1.0, 1.0)
    yf = torch.clamp(yf, -1.0, 1.0)
    x, y = _face_to_xy(face, xf, yf)
    x = torch.where(north_pole, torch.zeros_like(x), x)
    y = torch.where(north_pole, torch.full_like(y, 90.0), y)
    x = torch.where(south_pole, torch.zeros_like(x), x)
    y = torch.where(south_pole, torch.full_like(y, -90.0), y)
    return x, y


def _qsc_x2s(xi: Tensor, eta: Tensor) -> Tuple[Tensor, Tensor]:
    face, xf, yf, valid = _xy_to_face(xi, eta)
    direct = xf.abs() > yf.abs()

    def _omega_tau_zeta(u: Tensor, v: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        # u is the dominating face coord, v the other
        w = (15.0 * v / torch.where(u == 0.0, torch.ones_like(u), u)) * D2R
        sw = torch.sin(w)
        cw = torch.cos(w)
        o = sw / (cw - _INV_SQRT2)
        t = 1.0 + o * o
        # 1 - zeta directly (t >= 1, so no cancellation): recovering it as
        # 1 - zeta lost the float32 digits next to the face centre.
        zc = u * u * (1.0 - 1.0 / torch.sqrt(1.0 + t))
        return o, t, zc

    omega_d, tau_d, zeco_d = _omega_tau_zeta(xf, yf)
    omega_i, tau_i, zeco_i = _omega_tau_zeta(yf, xf)
    zero = (xf == 0.0) & (yf == 0.0)
    omega = torch.where(
        zero,
        torch.zeros_like(xf),
        torch.where(
            direct & (xf != 0.0),
            omega_d,
            torch.where((~direct) & (yf != 0.0), omega_i, torch.zeros_like(xf)),
        ),
    )
    tau = torch.where(
        zero,
        torch.ones_like(xf),
        torch.where(
            direct & (xf != 0.0),
            tau_d,
            torch.where((~direct) & (yf != 0.0), tau_i, torch.ones_like(xf)),
        ),
    )
    zeco = torch.where(
        zero,
        torch.zeros_like(xf),
        torch.where(
            direct & (xf != 0.0),
            zeco_d,
            torch.where((~direct) & (yf != 0.0), zeco_i, torch.zeros_like(xf)),
        ),
    )
    zeco = torch.clamp(zeco, 0.0, 2.0)
    zeta = 1.0 - zeco
    w = torch.sqrt(torch.clamp(zeco * (2.0 - zeco) / tau, min=0.0))

    # Reconstruct (lx, m, n) per face — matches fitsy/WCSLIB qscx2s.
    # Face 0 (default): n=zeta; direct => m=±w, lx=-m*omega; else lx=±w, m=-lx*omega
    m_d = torch.where(xf < 0.0, -w, w)
    lx_d = -m_d * omega
    lx_i = torch.where(yf > 0.0, -w, w)
    m_i = -lx_i * omega
    lx = torch.where(direct, lx_d, lx_i)
    m = torch.where(direct, m_d, m_i)
    n = zeta

    # Face 1
    lx1 = zeta
    m1 = torch.where(
        direct, torch.where(xf < 0.0, -w, w), torch.where(yf < 0.0, -w, w) * omega
    )
    n1 = torch.where(
        direct, torch.where(xf < 0.0, -w, w) * omega, torch.where(yf < 0.0, -w, w)
    )

    # Face 2
    m2 = zeta
    lx2 = torch.where(
        direct, torch.where(xf > 0.0, -w, w), -torch.where(yf < 0.0, -w, w) * omega
    )
    n2 = torch.where(
        direct, -torch.where(xf > 0.0, -w, w) * omega, torch.where(yf < 0.0, -w, w)
    )

    # Face 3
    lx3 = -zeta
    m3 = torch.where(
        direct, torch.where(xf > 0.0, -w, w), -torch.where(yf < 0.0, -w, w) * omega
    )
    n3 = torch.where(
        direct, -torch.where(xf > 0.0, -w, w) * omega, torch.where(yf < 0.0, -w, w)
    )

    # Face 4
    m4 = -zeta
    lx4 = torch.where(
        direct, torch.where(xf < 0.0, -w, w), torch.where(yf < 0.0, -w, w) * omega
    )
    n4 = torch.where(
        direct, torch.where(xf < 0.0, -w, w) * omega, torch.where(yf < 0.0, -w, w)
    )

    # Face 5
    n5 = -zeta
    m5 = torch.where(
        direct, torch.where(xf < 0.0, -w, w), torch.where(yf < 0.0, -w, w) * omega
    )
    lx5 = torch.where(
        direct, torch.where(xf < 0.0, -w, w) * omega, torch.where(yf < 0.0, -w, w)
    )

    lx = torch.where(
        face == 1,
        lx1,
        torch.where(
            face == 2,
            lx2,
            torch.where(
                face == 3,
                lx3,
                torch.where(face == 4, lx4, torch.where(face == 5, lx5, lx)),
            ),
        ),
    )
    m = torch.where(
        face == 1,
        m1,
        torch.where(
            face == 2,
            m2,
            torch.where(
                face == 3,
                m3,
                torch.where(face == 4, m4, torch.where(face == 5, m5, m)),
            ),
        ),
    )
    n = torch.where(
        face == 1,
        n1,
        torch.where(
            face == 2,
            n2,
            torch.where(
                face == 3,
                n3,
                torch.where(face == 4, n4, torch.where(face == 5, n5, n)),
            ),
        ),
    )
    phi, theta = _lmn_to_native(lx, m, n)
    nan = torch.full_like(phi, float("nan"))
    return torch.where(valid, phi, nan), torch.where(valid, theta, nan)
