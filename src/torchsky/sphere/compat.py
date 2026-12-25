"""
**HEALPix / healpy compatibility layer** (one slice of torchsky’s broader ecosystem
compatibility story). torchsky also documents call mappings from **Astropy**,
**spherical_geometry**, and other common packages at their respective API layers; see
``docs/introduction/coming-from.md``.

This module implements healpy’s NumPy-oriented HEALPix API with
:class:`torch.Tensor` inputs/outputs and **torchsky-native** kernels (no optional
``hpgeom`` dispatch).

**Scope**

* **Pixel / geometry** — indexing, neighbors, disc/box/polygon queries, reordering,
  and related helpers are delegated to :mod:`torchsky.sphere.healpix` (re-exported
  here under familiar healpy names).
* **Harmonic / map** — ``map2alm``, ``alm2map``, ``synfast``, ``pixwin``, spin
  transforms, smoothing, etc. delegate to :mod:`torchsky.sphere.spectral` (torch +
  torchsky C++ only).

**Relationship to** :mod:`torchsky.sphere`

Top-level :mod:`torchsky.sphere` exposes the same spectral helpers as the *native*
API. This module is the *healpy-shaped compatibility* surface: names and signatures
aligned with healpy for porting and tests. Use
``import torchsky.sphere.compat as hp`` when porting healpy code. Other ecosystem
mirrors (WCS, FITS tables, polygon semantics, etc.) live in their own subpackages.

**Completeness**

The goal is to cover healpy’s public HEALPix/spherical-harmonic surface over time.
Missing routines should be added here (thin wrappers) rather than scattered across
the package. Parity tests may compare against optional **healpy** where installed;
geometry kernels remain torchsky-native.
"""

import math
import os
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from . import healpix as _healpix
from .core import fit_monopole_dipole as _fit_monopole_dipole
from .geom import query_ellipse as _query_ellipse
from .spectral import (
    _alm_ell_array,
    _alm_m_array,
    _gal_cut_keep_mask,
    _infer_lmax_mmax_from_nalm,
)
from .spectral import alm_index as _alm_index
from .spectral import alm_size as _alm_size
from .spectral import alm2map as _alm2map
from .spectral import alm2cl as _alm2cl
from .spectral import alm2map_spin as _alm2map_spin
from .spectral import alm2map_der1 as _alm2map_der1
from .spectral import almxfl as _almxfl
from .spectral import anafast as _anafast
from .spectral import beam2bl as _beam2bl
from .spectral import bl2beam as _bl2beam
from .spectral import gaussian_beam as _gaussian_beam
from .spectral import map2alm as _map2alm
from .spectral import map2alm_lsq as _map2alm_lsq
from .spectral import map2alm_spin as _map2alm_spin
from .spectral import pixwin as _pixwin
from .spectral import rotate_alm as _rotate_alm
from .spectral import smoothalm as _smoothalm
from .spectral import smoothmap as _smoothmap
from .spectral import synalm as _synalm
from .spectral import synfast as _synfast
from ..device import _as_tensor, _to


def _axis_rotation(axis: int, angle: float) -> Tensor:
    """The matrix of a turn by ``angle`` radians about the axis x, y or z."""
    turn = torch.eye(3, dtype=torch.float64)
    a, b = (axis + 1) % 3, (axis + 2) % 3
    turn[a, a] = turn[b, b] = math.cos(angle)
    turn[b, a] = math.sin(angle)
    turn[a, b] = -turn[b, a]
    return turn


def _from_equatorial(coord: str) -> Tensor:
    """The matrix from equatorial J2000 directions to those of a system of healpy."""
    from ..wcs import frames

    letter = coord[:1].upper()
    if letter == "C":
        return torch.eye(3, dtype=torch.float64)
    if letter == "G":
        return frames._ICRS_TO_GAL.cpu() @ frames._ICRS_TO_FK5_J2000.cpu()
    if letter == "E":
        return frames._ICRS_TO_ECLIPTIC_J2000.cpu()
    raise ValueError("coord must name G (Galactic), E (ecliptic) or C (equatorial)")


class Rotator:
    """A rotation of the sky with the conventions of healpy.

    ``rot`` holds up to three angles, ``(longitude, latitude, psi)``. The direction at this
    longitude and latitude goes to the origin of both, and ``psi`` turns the sky about it.
    ``eulertype`` names the axes of the three turns, as in healpy. ``coord`` holds two of
    the letters ``G`` (Galactic), ``E`` (ecliptic) and ``C`` (equatorial), such as
    ``"GC"``, for a change of system that comes before ``rot``. ``inv`` inverts the whole.

    ``mat`` is the matrix that takes a unit vector to its new place.
    """

    def __init__(
        self,
        rot: float | Sequence[float] | None = None,
        coord: str | Sequence[str] | None = None,
        inv: bool = False,
        deg: bool = True,
        eulertype: str = "ZYX",
    ) -> None:
        angles = [] if rot is None else [rot] if isinstance(rot, int | float) else rot
        angles = [math.radians(a) if deg else float(a) for a in angles]
        if len(angles) > 3:
            raise ValueError("rot must hold at most three angles")
        if eulertype not in ("ZYX", "X", "Y"):
            raise ValueError("eulertype must be 'ZYX', 'X' or 'Y'")
        first, second, third = angles + [0.0] * (3 - len(angles))
        turns = (
            _axis_rotation(2, first)
            @ _axis_rotation(0 if eulertype == "X" else 1, -second)
            @ _axis_rotation(0 if eulertype == "ZYX" else 2, third)
        )
        self.mat = turns.T
        if coord is not None:
            if len(coord) not in (1, 2):
                raise ValueError("coord must name one or two systems")
            old, new = _from_equatorial(coord[0]), _from_equatorial(coord[-1])
            self.mat = self.mat @ new @ old.T
        if inv:
            self.mat = self.mat.T

    def get_inverse(self) -> "Rotator":
        inverse = Rotator()
        inverse.mat = self.mat.T
        return inverse

    def __call__(
        self, theta: Tensor | float, phi: Tensor | float, lonlat: bool = False
    ) -> tuple[Tensor, Tensor]:
        """The new place of ``(theta, phi)``, or with ``lonlat`` of ``(lon, lat)``."""
        vector = ang2vec(theta, phi, lonlat=lonlat)
        matrix = _to(self.mat, device=vector.device, dtype=vector.dtype)
        return vec2ang(vector @ matrix.T, lonlat=lonlat)

    def rotate_alm(
        self,
        alm: Tensor,
        *,
        lmax: int | None = None,
        mmax: int | None = None,
    ) -> Tensor:
        """Rotate the coefficients of one map or of T, E and B."""
        # The matrix as a turn about z, one about y and another about z.
        phi = math.atan2(float(self.mat[1, 2]), float(self.mat[0, 2]))
        rest = _axis_rotation(2, -phi) @ self.mat
        theta = math.atan2(float(rest[0, 2]), float(rest[2, 2]))
        psi = math.atan2(float(rest[1, 0]), float(rest[1, 1]))
        return _rotate_alm(alm, psi, theta, phi, lmax=lmax, mmax=mmax)

    def rotate_map_alms(
        self,
        m: Tensor,
        *,
        use_pixel_weights: bool = False,
        lmax: int | None = None,
        mmax: int | None = None,
        datapath: str | os.PathLike[str] | None = None,
        nest: bool = False,
    ) -> Tensor:
        """Rotate a map, or I, Q and U, through its coefficients up to ``lmax``."""
        nside = _healpix.get_nside(torch.as_tensor(m))
        alm = map2alm(
            m,
            lmax=lmax,
            mmax=mmax,
            nest=nest,
            use_pixel_weights=use_pixel_weights,
            datapath=datapath,
        )
        alm = self.rotate_alm(alm, lmax=lmax, mmax=mmax)
        return alm2map(alm, nside, lmax=lmax, mmax=mmax, nest=nest)


class Alm:
    """The packing of the coefficients ``(l, m)``, with the functions of healpy.

    Whole numbers give whole numbers, and tensors give tensors.
    """

    @staticmethod
    def getsize(lmax: int, mmax: int | None = None) -> int:
        """Return the number of coefficients."""
        return _alm_size(lmax, mmax)

    @staticmethod
    def getlmax(s: int, mmax: int | None = None) -> int:
        """Return the ``lmax`` of ``s`` coefficients, or -1 if there is none."""
        try:
            return _infer_lmax_mmax_from_nalm(int(s), None, mmax)[0]
        except ValueError:
            return -1

    @staticmethod
    def getidx(lmax: int, l: Any, m: Any, mmax: int | None = None) -> Any:  # noqa: E741
        """Return the index of the coefficient ``(l, m)``."""
        if isinstance(l, Tensor) or isinstance(m, Tensor):
            return m * (2 * lmax + 1 - m) // 2 + l
        return _alm_index(l, m, lmax, mmax)

    @staticmethod
    def getlm(lmax: int, i: Any = None) -> tuple[Any, Any]:
        """Return ``(l, m)`` of the index ``i``, or of all coefficients."""
        ell, m = _alm_ell_array(lmax, lmax), _alm_m_array(lmax, lmax)
        if i is None:
            return ell.clone(), m.clone()
        if isinstance(i, Tensor):
            place = i.to(ell.device)
            return _to(ell[place], i.device), _to(m[place], i.device)
        if not 0 <= int(i) < len(ell):
            raise ValueError("alm index outside lmax bounds")
        return int(ell[int(i)]), int(m[int(i)])


def ang2pix(
    nside: int, theta: Tensor, phi: Tensor, nest: bool = False, lonlat: bool = False
) -> Tensor:
    return _healpix.ang2pix(nside, theta, phi, nest=nest, lonlat=lonlat)


def pix2ang(
    nside: int, ipix: Tensor, nest: bool = False, lonlat: bool = False
) -> tuple[Tensor, Tensor]:
    return _healpix.pix2ang(nside, ipix, nest=nest, lonlat=lonlat)


def read_map(filename: str | os.PathLike[str]) -> Tensor:
    """Read the first image HDU as a flat HEALPix map tensor."""
    from torchfits import read_tensor as _read_image

    data = torch.as_tensor(_read_image(str(filename), hdu=0, mmap=False))
    values = data.reshape(-1)
    _healpix.npix2nside(int(values.numel()))
    return values


def write_map(
    filename: str | os.PathLike[str],
    m: Tensor,
    *,
    overwrite: bool = False,
) -> None:
    """Write a one-dimensional RING-ordered HEALPix image through torchfits."""
    values = torch.as_tensor(m)
    if values.ndim != 1:
        raise ValueError("m must be a 1D HEALPix map")
    nside = _healpix.npix2nside(int(values.numel()))
    from torchfits import write as _write

    _write(
        str(filename),
        values.detach().cpu(),
        header={"PIXTYPE": "HEALPIX", "ORDERING": "RING", "NSIDE": nside},
        overwrite=overwrite,
    )


def new_map(nside: int, dtype: torch.dtype = torch.float64) -> Tensor:
    """Return a zero-valued RING-ordered HEALPix map."""
    return torch.zeros(_healpix.nside2npix(nside), dtype=dtype)


def get_all_neighbors(
    nside: int,
    theta: Tensor | float | int,
    phi: Tensor | float | None = None,
    nest: bool = False,
    lonlat: bool = False,
) -> Tensor:
    return _healpix.get_all_neighbours(nside, theta, phi=phi, nest=nest, lonlat=lonlat)


def get_all_neighbours(
    nside: int,
    theta: Tensor | float | int,
    phi: Tensor | float | None = None,
    nest: bool = False,
    lonlat: bool = False,
) -> Tensor:
    return _healpix.get_all_neighbours(nside, theta, phi=phi, nest=nest, lonlat=lonlat)


def query_circle(
    nside: int,
    lon: Tensor | float,
    lat: Tensor | float,
    radius: float,
    *,
    degrees: bool = True,
    inclusive: bool = False,
    nest: bool = False,
    chunk_size: int = 1_000_000,
    fact: int = 4,
    return_pixel_ranges: bool = False,
) -> Tensor:
    if return_pixel_ranges and not nest:
        raise ValueError("return_pixel_ranges is only supported with nest=True")
    if return_pixel_ranges:
        lon_t = _healpix._as_float64(lon)
        lat_t = _healpix._as_float64(lat)
        if lon_t.ndim != 0 or lat_t.ndim != 0:
            raise ValueError("lon and lat must be scalar center coordinates")
        x, y, z = _healpix.lonlat_to_xyz(lon_t, lat_t)
        ranges = _healpix._query_disc_nest_ranges(
            nside,
            torch.stack((x, y, z)),
            math.radians(radius) if degrees else radius,
            inclusive=inclusive,
            fact=fact,
        )
        if ranges is not None:
            return ranges
    pix = _healpix.query_circle(
        nside,
        lon,
        lat,
        radius,
        degrees=degrees,
        inclusive=inclusive,
        fact=fact,
        nest=nest,
        chunk_size=chunk_size,
    )
    return _healpix.pixels_to_pixel_ranges(pix) if return_pixel_ranges else pix


def query_circle_vec(
    nside: int,
    vec: Tensor,
    radius: float,
    *,
    inclusive: bool = False,
    fact: int = 4,
    nest: bool = False,
    chunk_size: int = 1_000_000,
    return_pixel_ranges: bool = False,
) -> Tensor:
    if return_pixel_ranges and not nest:
        raise ValueError("return_pixel_ranges is only supported with nest=True")
    if return_pixel_ranges:
        ranges = _healpix._query_disc_nest_ranges(
            nside, vec, radius, inclusive=inclusive, fact=fact
        )
        if ranges is not None:
            return ranges
    pix = _healpix.query_circle_vec(
        nside,
        vec,
        radius,
        inclusive=inclusive,
        fact=fact,
        nest=nest,
        chunk_size=chunk_size,
    )
    return _healpix.pixels_to_pixel_ranges(pix) if return_pixel_ranges else pix


def query_ellipse(
    nside: int,
    a: float | Tensor,
    b: float | Tensor,
    semi_major: float,
    semi_minor: float,
    alpha: float | None = None,
    *,
    pa_deg: float | None = None,
    nest: bool = False,
    inclusive: bool = False,
    fact: int = 4,
    lonlat: bool = True,
    degrees: bool = True,
    return_pixel_ranges: bool = False,
) -> Tensor:
    fact_i = int(fact)
    if fact_i < 1:
        raise ValueError("fact must be >= 1")
    if return_pixel_ranges and not nest:
        raise ValueError("return_pixel_ranges is only supported with nest=True")

    if pa_deg is not None and alpha is not None:
        raise ValueError("set only one of alpha/pa_deg")
    if alpha is None:
        alpha_in = 0.0 if pa_deg is None else float(pa_deg)
        alpha_units = (
            math.radians(alpha_in) if (not lonlat or not degrees) else alpha_in
        )
        pa_deg_eff = alpha_in
    else:
        alpha_units = float(alpha)
        pa_deg_eff = alpha_units if (lonlat and degrees) else math.degrees(alpha_units)

    if lonlat:
        if degrees:
            lon_deg = float(torch.as_tensor(a).item())
            lat_deg = float(torch.as_tensor(b).item())
            semi_major_deg = float(semi_major)
            semi_minor_deg = float(semi_minor)
        else:
            lon_deg = math.degrees(float(torch.as_tensor(a).item()))
            lat_deg = math.degrees(float(torch.as_tensor(b).item()))
            semi_major_deg = math.degrees(float(semi_major))
            semi_minor_deg = math.degrees(float(semi_minor))
    else:
        theta = float(torch.as_tensor(a).item())
        phi = float(torch.as_tensor(b).item())
        lon_deg = math.degrees(phi)
        lat_deg = 90.0 - math.degrees(theta)
        semi_major_deg = math.degrees(float(semi_major))
        semi_minor_deg = math.degrees(float(semi_minor))

    if inclusive and fact_i > 1:
        # Approximate overlap semantics by supersampling at fact*nside then
        # projecting matched child pixels back to parent pixels.
        if nest and (fact_i & (fact_i - 1)) != 0:
            raise ValueError("for nest ordering, fact must be a power of two")
        nside_hi = int(nside) * fact_i
        if _healpix.isnsideok(nside_hi):
            pix_hi = _query_ellipse(
                nside_hi,
                lon_deg,
                lat_deg,
                semi_major_deg,
                semi_minor_deg,
                pa_deg=pa_deg_eff,
                nest=True,
                inclusive=True,
            )
            if pix_hi.numel() == 0:
                return (
                    _healpix.pixels_to_pixel_ranges(pix_hi)
                    if return_pixel_ranges
                    else pix_hi
                )
            parent_nest = torch.unique(
                torch.div(pix_hi, fact_i * fact_i, rounding_mode="floor")
            )
            parent_nest = torch.sort(parent_nest).values
            pix = (
                parent_nest
                if nest
                else torch.sort(_healpix.nest2ring(nside, parent_nest)).values
            )
            return _healpix.pixels_to_pixel_ranges(pix) if return_pixel_ranges else pix
    pix = _query_ellipse(
        nside,
        lon_deg,
        lat_deg,
        semi_major_deg,
        semi_minor_deg,
        pa_deg=pa_deg_eff,
        nest=nest,
        inclusive=inclusive,
    )
    return _healpix.pixels_to_pixel_ranges(pix) if return_pixel_ranges else pix


def fit_monopole(
    map_values: Tensor,
    *,
    nest: bool = False,
    bad: float = _healpix.UNSEEN,
    gal_cut: float = 0.0,
) -> Tensor:
    """Fit monopole term with healpy-like masking semantics."""
    vals = torch.as_tensor(map_values)
    if vals.ndim != 1:
        raise ValueError("map_values must be 1D with shape (npix,)")
    nside = _healpix.npix2nside(int(vals.numel()))
    valid = torch.isfinite(vals) & (vals != bad)
    if gal_cut > 0.0:
        valid &= _gal_cut_keep_mask(nside, gal_cut, nest=nest, device=vals.device)
    if int(valid.sum().item()) == 0:
        raise ValueError("no valid pixels left after masking")
    return vals[valid].to(torch.float64).mean()


def remove_monopole(
    map_values: Tensor,
    *,
    nest: bool = False,
    bad: float = _healpix.UNSEEN,
    gal_cut: float = 0.0,
    fitval: bool = False,
    copy: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Remove fitted monopole with healpy-like masking semantics."""
    vals = torch.as_tensor(map_values)
    if vals.ndim != 1:
        raise ValueError("map_values must be 1D with shape (npix,)")
    mono = fit_monopole(vals, nest=nest, bad=bad, gal_cut=gal_cut)
    out = vals.clone() if copy else vals

    valid = torch.isfinite(out) & (out != bad)
    out[valid] = out[valid] - mono.to(dtype=out.dtype)

    if fitval:
        return out, mono
    return out


def fit_dipole(
    map_values: Tensor,
    *,
    nest: bool = False,
    bad: float = _healpix.UNSEEN,
    gal_cut: float = 0.0,
    nside: int | None = None,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Fit monopole and dipole to a HEALPix map.

    Returns `(monopole, dipole_xyz)`.
    """
    vals = torch.as_tensor(map_values)
    if nside is None:
        nside = _healpix.npix2nside(int(vals.numel()))
    valid = torch.isfinite(vals) & (vals != bad)
    if gal_cut > 0.0:
        valid &= _gal_cut_keep_mask(nside, gal_cut, nest=nest, device=vals.device)
    if valid_mask is not None:
        mask_t = _as_tensor(valid_mask, dtype=torch.bool, device=vals.device)
        if mask_t.shape != vals.shape:
            raise ValueError("valid_mask must have shape (npix,)")
        valid = valid & mask_t
    return _fit_monopole_dipole(vals, nside, nest=nest, valid_mask=valid)


def remove_dipole(
    map_values: Tensor,
    *,
    nest: bool = False,
    bad: float = _healpix.UNSEEN,
    gal_cut: float = 0.0,
    fitval: bool = False,
    copy: bool = True,
    nside: int | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    """Remove fitted monopole+dipole from a HEALPix map."""
    vals = torch.as_tensor(map_values)
    if nside is None:
        nside = _healpix.npix2nside(int(vals.numel()))
    mono, dip = fit_dipole(
        vals,
        nside=nside,
        nest=nest,
        bad=bad,
        gal_cut=gal_cut,
        valid_mask=valid_mask,
    )

    out = vals.clone() if copy else vals
    pix = torch.arange(out.numel(), dtype=torch.int64, device=out.device)
    x, y, z = _healpix.pix2vec(nside, pix, nest=nest)
    model = mono + (dip[0] * x) + (dip[1] * y) + (dip[2] * z)
    writable = torch.isfinite(out) & (out != bad)
    out[writable] = out[writable] - model[writable].to(dtype=out.dtype)

    if fitval:
        return out, mono, dip
    return out


def _is_polarized(rows: Tensor, pol: bool) -> bool:
    """Whether healpy would take ``rows`` as (T, Q, U) or (T, E, B)."""
    if not pol or rows.ndim < 2:
        return False
    if rows.shape[0] not in (1, 3):
        raise ValueError("pol=True needs one or three rows; use pol=False for others")
    return rows.shape[0] == 3


def map2alm(
    map_values: Tensor,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    mmax: int | None = None,
    nest: bool = False,
    iter: int = 3,
    pol: bool = True,
    use_weights: bool = False,
    use_pixel_weights: bool = False,
    gal_cut: float = 0.0,
    datapath: str | os.PathLike[str] | None = None,
) -> Tensor:
    """Analyze as ``healpy.map2alm`` does, with three iterations unless told otherwise."""
    map_values = torch.as_tensor(map_values)
    return _map2alm(
        map_values,
        nside=nside,
        lmax=lmax,
        mmax=mmax,
        nest=nest,
        iter=iter,
        pol=_is_polarized(map_values, pol),
        use_weights=use_weights,
        use_pixel_weights=use_pixel_weights,
        gal_cut=gal_cut,
        datapath=datapath,
    )


def map2alm_lsq(
    maps: Tensor,
    lmax: int,
    mmax: int | None = None,
    pol: bool = True,
    tol: float = 1e-10,
    maxiter: int = 20,
    *,
    nside: int | None = None,
    nest: bool = False,
    use_pixel_weights: bool = False,
    gal_cut: float = 0.0,
    datapath: str | os.PathLike[str] | None = None,
) -> tuple[Tensor, float, int]:
    return _map2alm_lsq(
        maps,
        lmax=lmax,
        mmax=mmax,
        nside=nside,
        pol=pol,
        tol=tol,
        maxiter=maxiter,
        nest=nest,
        use_pixel_weights=use_pixel_weights,
        gal_cut=gal_cut,
        datapath=datapath,
    )


def almxfl(
    alm: Tensor,
    fl: Tensor,
    mmax: int | None = None,
    inplace: bool = False,
) -> Tensor:
    return _almxfl(alm, fl, mmax=mmax, inplace=inplace)


def rotate_alm(
    alm: Tensor,
    psi: float,
    theta: float,
    phi: float,
    lmax: int | None = None,
    mmax: int | None = None,
) -> Tensor:
    return _rotate_alm(alm, psi, theta, phi, lmax=lmax, mmax=mmax)


def alm2cl(
    alms1: Tensor,
    alms2: Tensor | None = None,
    *,
    lmax: int | None = None,
    mmax: int | None = None,
    lmax_out: int | None = None,
    nspec: int | None = None,
) -> Tensor:
    return _alm2cl(
        alms1, alms2=alms2, lmax=lmax, mmax=mmax, lmax_out=lmax_out, nspec=nspec
    )


def alm2map(
    alm_values: Tensor,
    nside: int,
    *,
    lmax: int | None = None,
    mmax: int | None = None,
    nest: bool = False,
    pol: bool = True,
    pixwin: bool = False,
    fwhm: float = 0.0,
    sigma: float | None = None,
) -> Tensor:
    if fwhm or sigma is not None:
        alm_values = smoothalm(
            alm_values, lmax=lmax, mmax=mmax, fwhm=fwhm, sigma=sigma, pol=pol
        )
    return _alm2map(
        alm_values,
        nside=nside,
        lmax=lmax,
        mmax=mmax,
        nest=nest,
        pol=_is_polarized(torch.as_tensor(alm_values), pol),
        pixwin=pixwin,
    )


def anafast(
    map1: Tensor,
    map2: Tensor | None = None,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    mmax: int | None = None,
    nest: bool = False,
    nspec: int | None = None,
    iter: int = 3,
    alm: bool = False,
    pol: bool = True,
    use_weights: bool = False,
    use_pixel_weights: bool = False,
    gal_cut: float = 0.0,
    datapath: str | os.PathLike[str] | None = None,
) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    return _anafast(
        map1,
        map2=map2,
        nside=nside,
        lmax=lmax,
        mmax=mmax,
        nest=nest,
        nspec=nspec,
        iter=iter,
        alm=alm,
        pol=pol,
        use_weights=use_weights,
        use_pixel_weights=use_pixel_weights,
        gal_cut=gal_cut,
        datapath=datapath,
    )


def gaussian_beam(fwhm_rad: float, lmax: int, *, pol: bool = False) -> Tensor:
    return _gaussian_beam(fwhm_rad, lmax, pol=pol)


def gauss_beam(fwhm: float, lmax: int = 512, pol: bool = False) -> Tensor:
    return _gaussian_beam(fwhm, lmax, pol=pol)


def pixwin(
    nside: int, pol: bool = False, lmax: int | None = None
) -> Tensor | tuple[Tensor, Tensor]:
    return _pixwin(nside, pol=pol, lmax=lmax)


def bl2beam(bl: Tensor, theta: Tensor) -> Tensor:
    return _bl2beam(bl, theta)


def beam2bl(beam: Tensor, theta: Tensor, lmax: int) -> Tensor:
    return _beam2bl(beam, theta, lmax)


def synalm(
    cls: Tensor
    | list[Tensor | list[float] | None]
    | tuple[Tensor | list[float] | None, ...],
    lmax: int | None = None,
    mmax: int | None = None,
    *,
    new: bool = False,
) -> Tensor:
    return _synalm(cls, lmax=lmax, mmax=mmax, new=new)


def synfast(
    cls: Tensor
    | list[Tensor | list[float] | None]
    | tuple[Tensor | list[float] | None, ...],
    nside: int,
    lmax: int | None = None,
    mmax: int | None = None,
    *,
    alm: bool = False,
    pol: bool = True,
    pixwin: bool = False,
    fwhm: float = 0.0,
    sigma: float | None = None,
    new: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    return _synfast(
        cls,
        nside=nside,
        lmax=lmax,
        mmax=mmax,
        alm=alm,
        pol=pol,
        pixwin=pixwin,
        fwhm=fwhm,
        sigma=sigma,
        new=new,
    )


def smoothalm(
    alm_values: Tensor,
    *,
    lmax: int | None = None,
    mmax: int | None = None,
    fwhm_rad: float | None = None,
    beam: Tensor | None = None,
    pol: bool = True,
    fwhm: float = 0.0,
    sigma: float | None = None,
    beam_window: Tensor | None = None,
) -> Tensor:
    """Smooth with a Gaussian (``fwhm`` or ``sigma``, radians) or with ``beam_window``.

    ``fwhm_rad`` and ``beam`` are the names of the native function.
    """
    if sigma is not None:
        fwhm = float(sigma) * math.sqrt(8.0 * math.log(2.0))
    return _smoothalm(
        alm_values,
        lmax=lmax,
        mmax=mmax,
        fwhm_rad=fwhm if fwhm_rad is None else fwhm_rad,
        beam=beam if beam_window is None else beam_window,
        pol=_is_polarized(torch.as_tensor(alm_values), pol),
    )


def smoothmap(
    map_values: Tensor,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    mmax: int | None = None,
    nest: bool = False,
    fwhm_rad: float | None = None,
    sigma: float | None = None,
    beam: Tensor | None = None,
    beam_window: Tensor | None = None,
    pol: bool = False,
    iter: int = 0,
    use_weights: bool = False,
    use_pixel_weights: bool = False,
    gal_cut: float = 0.0,
    datapath: str | os.PathLike[str] | None = None,
) -> Tensor:
    return _smoothmap(
        map_values,
        nside=nside,
        lmax=lmax,
        mmax=mmax,
        nest=nest,
        fwhm_rad=fwhm_rad,
        sigma=sigma,
        beam=beam,
        beam_window=beam_window,
        pol=pol,
        iter=iter,
        use_weights=use_weights,
        use_pixel_weights=use_pixel_weights,
        gal_cut=gal_cut,
        datapath=datapath,
    )


def smoothing(
    map_in: Tensor,
    fwhm: float = 0.0,
    sigma: float | None = None,
    beam_window: Tensor | None = None,
    pol: bool = True,
    iter: int = 3,
    lmax: int | None = None,
    mmax: int | None = None,
    use_weights: bool = False,
    use_pixel_weights: bool = False,
    nest: bool = False,
    datapath: str | os.PathLike[str] | None = None,
) -> Tensor:
    map_t = torch.as_tensor(map_in)
    pol_eff = bool(pol) and (map_t.ndim == 2 and map_t.shape[0] == 3)
    return _smoothmap(
        map_in,
        nside=None,
        lmax=lmax,
        mmax=mmax,
        nest=nest,
        fwhm_rad=fwhm,
        sigma=sigma,
        beam_window=beam_window,
        pol=pol_eff,
        iter=iter,
        use_weights=use_weights,
        use_pixel_weights=use_pixel_weights,
        datapath=datapath,
    )


def map2alm_spin(
    maps: Tensor,
    spin: int,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    mmax: int | None = None,
    nest: bool = False,
    iter: int = 0,
    use_weights: bool = False,
    use_pixel_weights: bool = False,
    gal_cut: float = 0.0,
    datapath: str | os.PathLike[str] | None = None,
) -> tuple[Tensor, Tensor]:
    return _map2alm_spin(
        maps,
        spin,
        nside=nside,
        lmax=lmax,
        mmax=mmax,
        nest=nest,
        iter=iter,
        use_weights=use_weights,
        use_pixel_weights=use_pixel_weights,
        gal_cut=gal_cut,
        datapath=datapath,
    )


def alm2map_spin(
    alms: tuple[Tensor, Tensor],
    nside: int,
    spin: int,
    *,
    lmax: int | None = None,
    mmax: int | None = None,
    nest: bool = False,
) -> Tensor:
    return _alm2map_spin(alms, nside, spin, lmax=lmax, mmax=mmax, nest=nest)


def alm2map_der1(
    alm: Tensor,
    nside: int,
    *,
    lmax: int | None = None,
    mmax: int | None = None,
    nest: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    return _alm2map_der1(alm, nside, lmax=lmax, mmax=mmax, nest=nest)


# Re-export common APIs with familiar naming.
UNSEEN = _healpix.UNSEEN
ang2vec = _healpix.ang2vec
boundaries = _healpix.boundaries
get_interp_val = _healpix.get_interp_val
get_interp_weights = _healpix.get_interp_weights
get_map_size = _healpix.get_map_size
get_nside = _healpix.get_nside
isnpixok = _healpix.isnpixok
isnsideok = _healpix.isnsideok
max_pixrad = _healpix.max_pixel_radius
nest2ring = _healpix.nest2ring
npix2nside = _healpix.npix2nside
nside2npix = _healpix.nside2npix
nside2pixarea = _healpix.nside2pixarea
nside2order = _healpix.nside2order
nside2resol = _healpix.nside2resol
order2nside = _healpix.order2nside
pix2vec = _healpix.pix2vec
degrade_pixels = _healpix.degrade_pixels
degrade_pixel_ranges = _healpix.degrade_pixel_ranges
pixel_ranges_to_pixels = _healpix.pixel_ranges_to_pixels
pixels_to_pixel_ranges = _healpix.pixels_to_pixel_ranges
query_box = _healpix.query_box
query_disc = _healpix.query_disc
query_polygon = _healpix.query_polygon
query_polygon_vec = _healpix.query_polygon_vec
query_strip = _healpix.query_strip
reorder = _healpix.reorder
ring2nest = _healpix.ring2nest
ud_grade = _healpix.ud_grade
upgrade_pixels = _healpix.upgrade_pixels
upgrade_pixel_ranges = _healpix.upgrade_pixel_ranges
vec2ang = _healpix.vec2ang
vec2pix = _healpix.vec2pix


__all__ = [
    "UNSEEN",
    "Alm",
    "Rotator",
    "ang2pix",
    "ang2vec",
    "boundaries",
    "map2alm",
    "map2alm_lsq",
    "almxfl",
    "rotate_alm",
    "alm2cl",
    "alm2map",
    "alm2map_der1",
    "anafast",
    "gaussian_beam",
    "gauss_beam",
    "pixwin",
    "bl2beam",
    "beam2bl",
    "synalm",
    "synfast",
    "fit_dipole",
    "fit_monopole",
    "get_all_neighbors",
    "get_all_neighbours",
    "get_interp_val",
    "get_interp_weights",
    "get_map_size",
    "get_nside",
    "isnpixok",
    "isnsideok",
    "max_pixrad",
    "nest2ring",
    "npix2nside",
    "nside2npix",
    "nside2pixarea",
    "nside2order",
    "nside2resol",
    "new_map",
    "order2nside",
    "pix2ang",
    "pix2vec",
    "degrade_pixels",
    "degrade_pixel_ranges",
    "pixel_ranges_to_pixels",
    "pixels_to_pixel_ranges",
    "query_box",
    "query_circle",
    "query_circle_vec",
    "query_disc",
    "query_ellipse",
    "query_polygon",
    "query_polygon_vec",
    "query_strip",
    "reorder",
    "smoothalm",
    "smoothmap",
    "smoothing",
    "map2alm_spin",
    "alm2map_spin",
    "remove_dipole",
    "remove_monopole",
    "read_map",
    "ring2nest",
    "ud_grade",
    "upgrade_pixels",
    "upgrade_pixel_ranges",
    "vec2ang",
    "vec2pix",
    "write_map",
]
