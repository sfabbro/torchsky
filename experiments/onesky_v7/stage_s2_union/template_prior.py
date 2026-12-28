"""Template flux priors: each source's flux at any SPHEREx wavelength predicted by a spectral model's latents
fitted to its catalogue photometry.

The interpolation prior (`catalog_scene.FluxPrior`) is linear in ln(lambda) between seen bands and flat beyond
the last one. At the NEP the scene's reddest band is Euclid H (1.77 um), so past it that prior repeats the H
flux while real spectra fall: SPHEREx measures 0.4 of it at 3-5 um (calibration check b, 25 Dec 2026). Here
instead, for every source and every redshift on a grid uniform in ln(1+z), the model's K unit-normalised
latents are fitted to the photometry by exact non-negative least squares
(`learned_rest_frame.batched_nnls_quadratic`). The redshift posterior (flat in ln(1+z)) weights the fits; its
`top` best redshifts are kept. Gaia stars use z = 0 alone (the latents' old-population continuum stands for a
stellar one in the near-IR). The prior at a SPHEREx wavelength is the posterior mean of the model flux through
a Gaussian of the instrument's resolving power. Its variance adds the redshift posterior's spread, the
weights' covariance on each fit's support, and (delta x mean)^2. delta is the template mismatch fraction,
per class (stars, galaxies), from leave-one-band-out cross-validation on the photometry (Student-t, nu = 4,
as `spherex_sources.interpolation_error_fraction`). The same delta, in quadrature with the band errors,
weights the fits, so no band of a high-S/N source is trusted past the model's own accuracy.

Past a source's reddest seen band the prediction is an extrapolation and its variance is too small: a latent
that is faint at the seen bands is barely constrained there, NNLS puts it at its bound, and the covariance on
the fit's support leaves it out; delta, from bands inside the photometry, does not see it either. From bands
up to 1.6 um, the very templates that made synthetic sources miss their 3-5 um flux by factors of 1.6-3.7
(test_track_a_nep). Where it matters, give the scene measured bands there (CatWISE W1/W2 at 3.4 and 4.6 um).

The broadband passbands are Gaussians of the fractional FWHM in `BAND_FWHM_FRAC`, an approximation whose
error delta absorbs. Any spectral model with `normalized_observed_spectra` serves: the frozen hand templates,
or a run's learned densities through `density_model`. A fitted prior saves to and loads from one .npz, which
holds the model's spectra on the redshift grid, so the units workers need no model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

FWHM_TO_SIGMA = 1.0 / 2.354820045

# Fractional FWHM (FWHM / pivot wavelength) of catalogue passbands, for their Gaussian stand-ins. Euclid VIS
# 550-900 nm, NISP Y 949-1212, J 1167-1567, H 1521-2021 nm; HSC r, i, z, y; VISTA and UKIRT Y J H K(s);
# Spitzer IRAC 3.6 and 4.5 um; WISE W1 and W2. Half-maximum edges from the instruments' published curves.
BAND_FWHM_FRAC = {
    "VIS": 0.49,
    "Y": 0.24,
    "J": 0.29,
    "H": 0.28,
    "R_EXT_HSC": 0.22,
    "R2_EXT_HSC": 0.22,
    "I_EXT_HSC": 0.20,
    "I2_EXT_HSC": 0.20,
    "Z_EXT_HSC": 0.09,
    "Y_EXT_HSC": 0.08,
    "Y_EXT_VISTA": 0.10,
    "J_EXT_VISTA": 0.13,
    "H_EXT_VISTA": 0.18,
    "KS_EXT_VISTA": 0.15,
    "J_EXT_UKIRT": 0.13,
    "H_EXT_UKIRT": 0.18,
    "K_EXT_UKIRT": 0.16,
    "CH1_EXT_IRAC": 0.21,
    "CH2_EXT_IRAC": 0.22,
    "W1": 0.30,
    "W2": 0.26,
}
DEFAULT_FWHM_FRAC = 0.20

# SPHEREx resolving power by detector range (D1-D3, D4, D5, D6)
SPHEREX_R = ((2.42, 41.0), (3.82, 35.0), (4.42, 110.0), (math.inf, 130.0))
REF_REST = (
    math.log(0.72) - math.log(3.6),
    math.log(11.5),
    64,
)  # the runner's normalisation grid


def band_fwhm_frac(name: str) -> float:
    """A band's fractional FWHM: its own entry, else that of a known suffix (a prefixed copy), else the
    default."""
    if name in BAND_FWHM_FRAC:
        return BAND_FWHM_FRAC[name]
    for k, v in BAND_FWHM_FRAC.items():
        if name.endswith("_" + k):
            return v
    return DEFAULT_FWHM_FRAC


def spherex_sigma_ln(lam_um: np.ndarray) -> np.ndarray:
    """Gaussian sigma in ln(lambda) of one SPHEREx channel at `lam_um` (FWHM = lambda / R)."""
    lam = np.asarray(lam_um, np.float64)
    R = np.full(lam.shape, SPHEREX_R[-1][1])
    for hi, r in reversed(SPHEREX_R):
        R = np.where(lam < hi, r, R)
    return FWHM_TO_SIGMA / R


def density_model(u: np.ndarray, rho: np.ndarray, like: Any) -> Any:
    """A `RestFrameSpectralModel` whose K latents are the rest densities `rho` (K, U) sampled on the uniform
    rest ln-wavelength grid `u` (as a run's templates.npz holds them): one Gaussian kernel per grid point, as
    wide as the spacing, weighted by density x spacing, with `like`'s attenuation curve."""
    from rest_frame_spectra import RestFrameSpectralModel

    u_t = torch.as_tensor(np.asarray(u, np.float64))
    du = float(u_t[1] - u_t[0])
    w = np.clip(np.asarray(rho, np.float64), 0.0, None) * du
    w = np.maximum(w, 1e-12 * w.max(1, keepdims=True))
    logits = torch.as_tensor(np.log(w / w.sum(1, keepdims=True)))
    dev = like.comb_centers.device
    m = RestFrameSpectralModel(
        int(logits.shape[0]),
        u_t,
        torch.full_like(u_t, du),
        like.atten_knots.detach().cpu(),
        init_latent_logits=logits,
        init_atten_raw=like.atten_raw.detach().cpu(),
        dtype=torch.float64,
        device=str(dev),
    )
    m.requires_grad_(False)
    return m


def _student_t_delta(
    r: np.ndarray, m: np.ndarray, p: np.ndarray, nu: float = 4.0
) -> float:
    """delta maximising the Student-t likelihood of residuals `r` with variance m + (delta p)^2."""
    from scipy.special import gammaln

    if r.size == 0:
        return 0.0
    grid = np.concatenate([[0.0], np.geomspace(1e-3, 3.0, 120)])
    best, arg = -np.inf, 0.0
    for d in grid:
        v = m + (d * p) ** 2
        ok = v > 0
        z2 = r[ok] ** 2 / v[ok]
        ll = float(np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * v[ok])
                          - (nu + 1) / 2 * np.log1p(z2 / nu)))  # fmt: skip
        if ll > best:
            best, arg = ll, float(d)
    return arg


class TemplatePrior:
    """(mean, var) of any source's flux at any SPHEREx wavelength from the spectral model fitted to its
    photometry (module docstring). Call as `prior(idx, lam_um)`, like `catalog_scene.FluxPrior`; `names`,
    `x`, `F`, `S`, `seen` are the photometry table in the same layout."""

    def __init__(
        self,
        free: dict[str, dict[str, Any]],
        *,
        is_star: np.ndarray,
        model: Any = None,
        state: dict[str, Any] | None = None,
        z_max: float = 4.0,
        n_z: int = 96,
        top: int = 8,
        delta0: float = 0.05,
        loo_sources: int = 20000,
        chunk: int = 1024,
        device: str = "cpu",
        seed: int = 0,
        log: Callable[[str], None] | None = None,
    ) -> None:
        from spherex_sources import _filter_table

        self.names = sorted(free, key=lambda g: free[g]["ln_lam"])
        self.x, self.F, self.S, self.seen = _filter_table(free)
        self.is_star = np.asarray(is_star, bool)
        self.dev = torch.device(device)
        self.chunk = int(chunk)
        self.sig_band = (
            np.array([band_fwhm_frac(b) for b in self.names]) * FWHM_TO_SIGMA
        )
        self.none = ~self.seen.any(1)
        if state is not None:
            self._set_state(state)
            return
        if model is None:
            raise ValueError("give a spectral model, or a saved state")
        self.z = np.expm1(np.linspace(0.0, math.log1p(z_max), n_z))
        self._spectra(model)
        self.top = min(int(top), n_z)
        self.delta = {"star": float(delta0), "galaxy": float(delta0)}
        self.loo = self._leave_one_band_out(loo_sources, seed)
        self.delta = {c: self.loo[c]["delta"] for c in ("star", "galaxy")}
        self._fit_all()
        if log:
            by = {c: {b: (round(v["delta"], 3), v["median_ratio"]) for b, v in self.loo[c]["by_band"].items()}
                  for c in ("star", "galaxy")}  # fmt: skip
            log(f"template prior: delta star {self.delta['star']:.3f} (n {self.loo['star']['n']}), galaxy "
                f"{self.delta['galaxy']:.3f} (n {self.loo['galaxy']['n']}); median posterior mass in the top "
                f"{self.top} redshifts {float(np.median(self.mass)):.3f}")  # fmt: skip
            log(f"template prior: leave-one-band-out (delta, band / prediction) {by}")

    # ------------------------------------------------------------------ model spectra on the redshift grid
    def _spectra(self, model: Any) -> None:
        import spectral_fit as sf
        from spherex_joint_operator import make_shared_ln_lambda_grid

        lo = min(0.4, float(np.exp(self.x.min() - 4.0 * self.sig_band.max())))
        ln_lam, d_ln = make_shared_ln_lambda_grid(lam_min_um=lo, lam_max_um=6.0, n_grid=2048,
                                                  dtype=torch.float64, device=str(self.dev))  # fmt: skip
        ref = torch.linspace(*REF_REST, dtype=torch.float64, device=self.dev)
        z = torch.as_tensor(self.z, dtype=torch.float64, device=self.dev)
        with torch.no_grad():
            s = sf.spectra(
                model,
                z,
                torch.zeros_like(z),
                ln_lam=ln_lam,
                d_ln_lam=d_ln,
                ref_rest=ref,
                chunk=8,
            )
        self.ln_lam, self.d_ln, self.s_z = ln_lam, d_ln, s.detach()
        self.R_band = self._responses(
            np.repeat(np.arange(z.numel()), self.x.size),
            np.tile(self.x, z.numel()),
            np.tile(self.sig_band, z.numel()),
        ).reshape(z.numel(), self.x.size, -1)  # (Z, B, K)

    def _responses(
        self, zi: np.ndarray, c: np.ndarray, sig: np.ndarray
    ) -> torch.Tensor:
        from pair_system import pair_responses

        t = lambda a, d: torch.as_tensor(np.asarray(a), dtype=d, device=self.dev)  # noqa: E731
        return pair_responses(self.s_z, self.ln_lam, self.d_ln, t(zi, torch.long),
                              t(c, torch.float64), t(sig, torch.float64))  # fmt: skip

    # ------------------------------------------------------------------ fits
    def _fit(
        self, rows: np.ndarray, drop: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Top redshifts, posterior weights, NNLS weights and their covariance for sources `rows` (band
        `drop` left out)."""
        from learned_rest_frame import batched_nnls_quadratic

        f64, dev = torch.float64, self.dev
        F = torch.as_tensor(self.F[rows], dtype=f64, device=dev)
        S = torch.as_tensor(self.S[rows], dtype=f64, device=dev)
        seen = torch.as_tensor(self.seen[rows], device=dev)
        if drop is not None:
            seen = seen.clone()
            seen[:, drop] = False
        star = torch.as_tensor(self.is_star[rows], device=dev)
        d = torch.as_tensor(np.where(self.is_star[rows], self.delta["star"], self.delta["galaxy"]),
                            dtype=f64, device=dev)  # fmt: skip
        W = torch.where(
            seen,
            1.0 / (S * S + (d[:, None] * F) ** 2),
            torch.zeros((), dtype=f64, device=dev),
        )
        W = torch.nan_to_num(W, nan=0.0, posinf=0.0)
        R = self.R_band  # (Z, B, K)
        n, Z, K = rows.size, R.shape[0], R.shape[2]
        Q = torch.einsum("nb,zbk,zbl->nzkl", W, R, R)
        b = torch.einsum("nb,zbk->nzk", W * F, R)
        c = (W * F * F).sum(1)
        w, q = batched_nnls_quadratic(Q.reshape(-1, K, K), b.reshape(-1, K))
        w, chi2 = w.reshape(n, Z, K), c[:, None] + q.reshape(n, Z)
        # stars: z = 0 alone
        chi2 = torch.where(
            star[:, None] & (torch.arange(Z, device=dev) > 0)[None], torch.inf, chi2
        )
        logp = -0.5 * (chi2 - chi2.min(1, keepdim=True).values)
        p = torch.exp(logp)
        p = p / p.sum(1, keepdim=True)
        pt, zi = torch.topk(p, self.top, dim=1)
        mass = pt.sum(1)
        pt = pt / mass[:, None]
        ar = torch.arange(n, device=dev)[:, None]
        wt, Qt = w[ar, zi], Q[ar, zi]  # (n, M, K), (n, M, K, K)
        sup = (wt > 0).to(f64)
        eye = torch.eye(K, dtype=f64, device=dev)
        scale = Qt.diagonal(dim1=-2, dim2=-1).abs().amax(-1).clamp(min=1e-300)
        Qs = (
            Qt * sup[..., :, None] * sup[..., None, :]
            + eye * (1.0 - sup)[..., None] * scale[..., None, None]
        )
        C = torch.linalg.inv(Qs) * sup[..., :, None] * sup[..., None, :]
        return {"zi": zi, "p": pt, "w": wt, "C": C, "mass": mass}

    def _fit_all(self) -> None:
        n, M, K = self.F.shape[0], self.top, self.s_z.shape[1]
        self.zi = np.zeros((n, M), np.int32)
        self.p = np.zeros((n, M), np.float32)
        self.w = np.zeros((n, M, K), np.float64)
        self.C = np.zeros((n, M, K, K), np.float32)
        self.mass = np.ones(n, np.float32)
        for i in range(0, n, self.chunk):
            rows = np.arange(i, min(n, i + self.chunk))
            r = self._fit(rows)
            self.zi[rows] = r["zi"].cpu().numpy()
            self.p[rows] = r["p"].cpu().numpy()
            self.w[rows] = r["w"].cpu().numpy()
            self.C[rows] = r["C"].cpu().numpy()
            self.mass[rows] = r["mass"].cpu().numpy()

    def _predict(
        self, r: dict[str, torch.Tensor], resp: Callable[[torch.Tensor], torch.Tensor]
    ):
        """Posterior (mean, model variance) from fits `r`, `resp(zi)` the (P, K) responses at each top
        redshift."""
        mean = torch.zeros(r["zi"].shape[0], dtype=torch.float64, device=self.dev)
        e2 = torch.zeros_like(mean)
        for m in range(r["zi"].shape[1]):
            g = resp(r["zi"][:, m])
            f = (r["w"][:, m] * g).sum(-1)
            pm = r["p"][:, m].to(torch.float64)
            cg = torch.einsum("pk,pkl,pl->p", g, r["C"][:, m].to(torch.float64), g)
            mean += pm * f
            e2 += pm * (f * f + cg)
        return mean, (e2 - mean * mean).clamp(min=0.0)

    def _leave_one_band_out(self, max_sources: int, seed: int) -> dict[str, Any]:
        """delta per class from each held-out band's prediction by the fit to the other bands (sources with
        at least three seen bands, up to `max_sources` per class at random); with delta per held-out band."""
        rng = np.random.default_rng(seed)
        ok3 = self.seen.sum(1) >= 3
        out: dict[str, Any] = {}
        for cls, cm in (("star", self.is_star), ("galaxy", ~self.is_star)):
            pool = np.flatnonzero(ok3 & cm)
            rows = np.sort(rng.permutation(pool)[: min(pool.size, max_sources)])
            r_all, m_all, p_all, by_band = [], [], [], {}
            for j in range(self.x.size):
                sel = rows[self.seen[rows, j]]
                rj, mj, pj = [], [], []
                for i in range(0, sel.size, self.chunk):
                    part = sel[i : i + self.chunk]
                    fit = self._fit(part, drop=j)
                    resp = lambda zi, j=j: self.R_band[zi, j]  # noqa: E731
                    mean, var = self._predict(fit, resp)
                    mean, var = mean.cpu().numpy(), var.cpu().numpy()
                    rj.append(self.F[part, j] - mean)
                    mj.append(self.S[part, j] ** 2 + var)
                    pj.append(mean)
                if rj:
                    rj, mj, pj = (
                        np.concatenate(rj),
                        np.concatenate(mj),
                        np.concatenate(pj),
                    )
                    by_band[self.names[j]] = {"n": int(rj.size), "delta": _student_t_delta(rj, mj, pj),
                                              "median_ratio": round(float(np.median(self.F[sel, j] / np.maximum(pj, 1e-300))), 4)}  # fmt: skip
                    r_all.append(rj)
                    m_all.append(mj)
                    p_all.append(pj)
            if r_all:
                r, m, p = (
                    np.concatenate(r_all),
                    np.concatenate(m_all),
                    np.concatenate(p_all),
                )
                out[cls] = {
                    "delta": _student_t_delta(r, m, p),
                    "n": int(r.size),
                    "by_band": by_band,
                }
            else:
                out[cls] = {"delta": self.delta[cls], "n": 0, "by_band": {}}
        return out

    # ------------------------------------------------------------------ the prior
    def __call__(
        self, idx: np.ndarray, lam_um: np.ndarray, *, chunk: int = 1 << 15
    ) -> tuple[np.ndarray, np.ndarray]:
        """(mean, var) of sources `idx` at wavelengths `lam_um` (one per source) [the fit's flux unit]."""
        idx = np.asarray(idx, np.int64).reshape(-1)
        lam = np.asarray(lam_um, np.float64).reshape(idx.shape)
        mean, var = np.zeros(idx.size), np.full(idx.size, np.inf)
        for i in range(0, idx.size, chunk):
            n, lq = idx[i : i + chunk], lam[i : i + chunk]
            t = lambda a: torch.as_tensor(a, device=self.dev)  # noqa: E731
            r = {
                "zi": t(self.zi[n]).long(),
                "p": t(self.p[n]),
                "w": t(self.w[n]),
                "C": t(self.C[n]),
            }
            c, sg = np.log(lq), spherex_sigma_ln(lq)
            resp = lambda zi, c=c, sg=sg: self._responses(zi.cpu().numpy(), c, sg)  # noqa: E731
            m, v = self._predict(r, resp)
            m, v = m.cpu().numpy(), v.cpu().numpy()
            d = np.where(self.is_star[n], self.delta["star"], self.delta["galaxy"])
            none = self.none[n]
            mean[i : i + chunk] = np.where(none, 0.0, m)
            var[i : i + chunk] = np.where(none, np.inf, v + (d * m) ** 2)
        return mean, var

    # ------------------------------------------------------------------ persistence
    def state(self) -> dict[str, Any]:
        return {"z": self.z, "top": self.top, "zi": self.zi, "p": self.p, "w": self.w, "C": self.C,
                "mass": self.mass, "ln_lam": self.ln_lam.cpu().numpy(), "d_ln": self.d_ln.cpu().numpy(),
                "s_z": self.s_z.cpu().numpy(), "delta_star": self.delta["star"],
                "delta_galaxy": self.delta["galaxy"], "names": np.array(self.names)}  # fmt: skip

    def _set_state(self, st: dict[str, Any]) -> None:
        names = [str(x) for x in np.asarray(st["names"]).tolist()]
        if names != self.names or np.asarray(st["zi"]).shape[0] != self.F.shape[0]:
            raise ValueError(
                "saved template prior is for another scene (bands or source count differ)"
            )
        f64 = torch.float64
        self.z, self.top = np.asarray(st["z"]), int(st["top"])
        self.zi, self.p, self.w, self.C = (
            np.asarray(st[k]) for k in ("zi", "p", "w", "C")
        )
        self.mass = np.asarray(st["mass"])
        self.ln_lam = torch.as_tensor(
            np.asarray(st["ln_lam"]), dtype=f64, device=self.dev
        )
        self.d_ln = torch.as_tensor(np.asarray(st["d_ln"]), dtype=f64, device=self.dev)
        self.s_z = torch.as_tensor(np.asarray(st["s_z"]), dtype=f64, device=self.dev)
        self.delta = {
            "star": float(st["delta_star"]),
            "galaxy": float(st["delta_galaxy"]),
        }
        self.loo = {}

    def save(self, path: str | Path) -> None:
        tmp = str(path) + ".part.npz"
        np.savez_compressed(tmp, **self.state())
        Path(tmp).replace(path)

    @classmethod
    def load(cls, path: str | Path, free: dict[str, dict[str, Any]], *, is_star: np.ndarray,
             device: str = "cpu") -> TemplatePrior:  # fmt: skip
        with np.load(path, allow_pickle=False) as z:
            st = {k: z[k] for k in z.files}
        return cls(free, is_star=is_star, state=st, device=device)
