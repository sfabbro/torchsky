"""Learned continuous rest-frame spectra (F1) fitted jointly with every source's redshift (Test 3 / Stage S2).

The four hand-typed Gaussian-comb templates of `run_stage_s2_spherex_real.py` are a fixed guess: on the real
SMACS + SPHEREx run of 28 Nov the quiescent z = 0.39 cluster galaxies came out +0.25 high in z because the
templates' stellar bump sits near 1.35 um instead of the 1.6 um H- opacity minimum. This module replaces the
guess by a shared rest-frame spectral field learned from the exposures themselves.

Pieces (each usable alone; the model keeps the `RestFrameSpectralModel` interface, so the existing joint
operator, predictor and scorers take it unchanged):

- `LearnedRestFrameSpectra`: K non-negative rest-frame densities rho_k(u), u = ln(lambda_0 / um), continuous in
  u. A dense continuum (Gaussian kernels on a uniform u grid, spacing ~ the kernel width, so the density is a
  smooth function and not a set of bumps) plus narrow components pinned at physical line wavelengths. The
  continuum log-weights are either free per kernel ('direct') or the values of a small neural field
  (Fourier features + MLP) at the kernel centres ('field'). Both share every downstream operation.
- `WhitenedSystem`: the exact background-profiled Gaussian likelihood of a set of exposures, as stacked
  whitened factors (rows L_e, targets y_e) with per-atom transmission curves. Its loss is evaluated for all
  atoms at once; cost is sum_e rank_e x N per evaluation, so it scales to hundreds of blended atoms over
  hundreds of exposures.
- `grid_sweep`: exact coordinate descent over atoms. For atom n and every (z, tau) on a grid the conditional
  problem in w_n >= 0 is a K x K quadratic built from the diagonal G_e[n, n] and the current residual
  projections; it is solved exactly by enumerating active sets (K <= 6), vectorized over the whole grid.
- `fit_population`: alternating rounds of `grid_sweep` (discrete z search, escapes local minima) and a
  continuous joint polish of (templates, z, tau, w) on the exact likelihood, with
  * a log-density roughness prior on the continuum (second differences of log rho: a log-Gaussian-process
    prior, invariant to the overall scale of each template), and
  * a gauge term: a common shift of every template in u and of every ln(1 + z) leaves the continuum
    likelihood unchanged. The term penalises only the component of the template change along that shift
    generator, measured against the starting templates; shape changes are free. Optional anchors (atoms with
    fixed z) fix the gauge from data instead.

Design references (general ML, not astronomy): implicit neural representations with Fourier features for
continuous signals (Tancik et al. 2020 as origin; current neural-field practice), variable projection /
alternating minimisation for bilinear factor models, and gauge fixing by projecting out a continuous
symmetry's generator, as in bundle adjustment and equivariant learning.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rest_frame_spectra import BandpassSet, RestFrameSpectralModel

# Rest wavelengths [um] of the narrow components (vacuum, rounded to 0.1 nm; PAH features are broad and get their own widths)
PHYSICAL_LINES_UM: dict[str, float] = {
    "Lya": 0.1216,
    "[OII]3727": 0.3728,
    "Hb": 0.4863,
    "[OIII]5008": 0.5008,
    "Ha": 0.6565,
    "[SII]6725": 0.6725,
    "[SIII]9533": 0.9533,
    "HeI10833": 1.0833,
    "Pab": 1.2822,
    "Paa": 1.8756,
    "Bra": 4.0523,
}
PAH_FEATURES_UM: dict[str, tuple[float, float]] = {
    # name: (centre um, Gaussian sigma in ln lambda)
    "PAH3.3": (3.29, 0.012),
    "PAH6.2": (6.22, 0.020),
    "PAH7.7": (7.70, 0.045),
    "PAH8.6": (8.60, 0.020),
    "PAH11.3": (11.25, 0.015),
}


class _FourierField(torch.nn.Module):
    """Small neural field u -> R^K: Fourier features of u, two hidden layers, linear head."""

    def __init__(
        self,
        n_out: int,
        u_lo: float,
        u_hi: float,
        *,
        n_freq: int = 24,
        hidden: int = 64,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        span = max(u_hi - u_lo, 1e-6)
        # Octave-spaced frequencies from one period over the domain to the kernel scale
        freqs = (2.0 * math.pi / span) * (2.0 ** torch.linspace(0.0, 6.0, n_freq))
        self.register_buffer("freqs", freqs.to(dtype))
        self.u_mid = 0.5 * (u_lo + u_hi)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 * n_freq + 1, hidden, dtype=dtype),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden, dtype=dtype),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, n_out, dtype=dtype),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x = (u - self.u_mid)[:, None]
        ph = x * self.freqs[None, :]
        feats = torch.cat([x, torch.sin(ph), torch.cos(ph)], dim=-1)
        return self.net(feats).transpose(0, 1)  # (K, U)


class LearnedRestFrameSpectra(RestFrameSpectralModel):
    """Learnable continuous rest-frame densities with the `RestFrameSpectralModel` interface.

    Components j = 0..J_c-1 are the continuum kernels (uniform in u), the rest are narrow lines and PAH
    features at fixed physical wavelengths. `latent_comb_weights()` returns (K, J) non-negative weights that
    sum to one per latent, as in the parent class, so `normalized_observed_spectra` and everything that
    consumes it are unchanged.
    """

    def __init__(
        self,
        n_latents: int,
        *,
        rest_lo_um: float = 0.09,
        rest_hi_um: float = 12.5,
        spacing_ln: float = 0.02,
        line_sigma_ln: float = 0.004,
        lines_um: dict[str, float] | None = None,
        pah_um: dict[str, tuple[float, float]] | None = None,
        parameterization: str = "direct",
        field_hidden: int = 64,
        field_freqs: int = 24,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ) -> None:
        if parameterization not in ("direct", "field"):
            raise ValueError("parameterization must be 'direct' or 'field'")
        lines_um = PHYSICAL_LINES_UM if lines_um is None else lines_um
        pah_um = PAH_FEATURES_UM if pah_um is None else pah_um
        u_lo, u_hi = math.log(rest_lo_um), math.log(rest_hi_um)
        n_cont = 1 + int(round((u_hi - u_lo) / spacing_ln))
        cont_c = torch.linspace(u_lo, u_hi, n_cont, dtype=dtype)
        step = float(cont_c[1] - cont_c[0]) if n_cont > 1 else spacing_ln
        cont_w = torch.full((n_cont,), step, dtype=dtype)
        line_names = [k for k, v in lines_um.items() if rest_lo_um <= v <= rest_hi_um]
        pah_names = [k for k, v in pah_um.items() if rest_lo_um <= v[0] <= rest_hi_um]
        narrow_c = [math.log(lines_um[k]) for k in line_names] + [
            math.log(pah_um[k][0]) for k in pah_names
        ]
        narrow_w = [line_sigma_ln] * len(line_names) + [pah_um[k][1] for k in pah_names]
        centres = torch.cat([cont_c, torch.tensor(narrow_c, dtype=dtype)])
        widths = torch.cat([cont_w, torch.tensor(narrow_w, dtype=dtype)])
        super().__init__(
            n_latents,
            centres,
            widths,
            init_latent_logits=torch.zeros((n_latents, centres.numel()), dtype=dtype),
            dtype=dtype,
            device=device,
        )
        self.n_cont = n_cont
        self.spacing_ln = step
        self.rough_ref: torch.Tensor | None = None  # `centre_roughness`
        self.component_names = (
            [f"cont{j}" for j in range(n_cont)] + line_names + pah_names
        )
        self.parameterization = parameterization
        # Attenuation curve is held fixed by default (its shape and tau trade off against the templates)
        self.atten_raw.requires_grad_(False)
        if parameterization == "field":
            self.field = _FourierField(
                n_latents,
                u_lo,
                u_hi,
                n_freq=field_freqs,
                hidden=field_hidden,
                dtype=dtype,
            ).to(torch.device(device))
            # The continuum logits come from the field; the line logits stay free parameters
            self.line_logits = torch.nn.Parameter(
                torch.full(
                    (n_latents, centres.numel() - n_cont),
                    -8.0,
                    dtype=dtype,
                    device=device,
                )
            )
            self.field_offset = torch.nn.Parameter(
                torch.zeros((n_latents, 1), dtype=dtype, device=device)
            )
            self.latent_logits.requires_grad_(False)

    # ------------------------------------------------------------------ weights
    def all_logits(self) -> torch.Tensor:
        if self.parameterization == "field":
            cont = self.field(self.comb_centers[: self.n_cont]) + self.field_offset
            return torch.cat([cont, self.line_logits], dim=1)
        return self.latent_logits

    def latent_comb_weights(self) -> torch.Tensor:
        return F.softmax(self.all_logits(), dim=-1)

    def template_parameters(self) -> list[torch.nn.Parameter]:
        if self.parameterization == "field":
            return [*self.field.parameters(), self.line_logits, self.field_offset]
        return [self.latent_logits]

    # ------------------------------------------------------------------ densities and priors
    def rest_density(
        self, u: torch.Tensor, *, continuum_only: bool = False
    ) -> torch.Tensor:
        """rho_k(u) >= 0 on rest ln-wavelengths u, (K, U); each integrates to one over the real line
        (`continuum_only`: the continuum part alone, which integrates to its share of the template)."""
        j = self.n_cont if continuum_only else self.comb_centers.numel()
        s = self.latent_comb_weights()[:, :j]
        d = u[None, :] - self.comb_centers[:j, None]
        w = self.comb_widths[:j, None]
        g = torch.exp(-0.5 * (d / w) ** 2) / (w * math.sqrt(2.0 * math.pi))
        return s @ g

    def centre_roughness(self) -> None:
        """Centre the smoothness prior on the templates as they stand: from here on it measures the change from
        them. For a start that has real structure (a 4000 A break, CO bands), which the prior would erase."""
        with torch.no_grad():
            lg = F.log_softmax(self.all_logits(), dim=-1)[:, : self.n_cont]
        self.rough_ref = lg.detach().clone()

    def roughness(self) -> torch.Tensor:
        """Mean squared second difference of the continuum log-weights (a log-GP smoothness prior), taken from
        the reference of `centre_roughness` if one is set."""
        lg = F.log_softmax(self.all_logits(), dim=-1)[:, : self.n_cont]
        if self.rough_ref is not None:
            lg = lg - self.rough_ref
        d2 = lg[:, 2:] - 2.0 * lg[:, 1:-1] + lg[:, :-2]
        return (d2 * d2).mean()

    # ------------------------------------------------------------------ construction from a fixed template set
    @classmethod
    def from_templates(
        cls,
        src: RestFrameSpectralModel,
        *,
        narrow_ln: float = 0.03,
        snap_ln: float = 0.02,
        floor: float = 1e-4,
        **kwargs: Any,
    ) -> LearnedRestFrameSpectra:
        """Map each of `src`'s K rest densities onto the learnable basis, smoothly, so learning starts from the
        hand-typed guess and the log-GP prior starts near zero.

        Components of `src` narrower than `narrow_ln` go to the nearest pinned narrow component within
        `snap_ln` (their mass becomes its weight); the rest, and any narrow one without a partner, make a
        continuum density whose value at each kernel centre times the spacing is that kernel's weight
        (kernels as wide as their spacing reproduce the density, smoothed at that scale). Matched narrow
        components take the source component's width. A floor of
        `floor` times each template's largest weight keeps every log-weight finite."""
        dtype = src.comb_centers.dtype
        model = cls(src.K, dtype=dtype, device=str(src.comb_centers.device), **kwargs)
        dev = src.comb_centers.device
        with torch.no_grad():
            s_src = src.latent_comb_weights()  # (K, J_src)
            c_src, w_src = src.comb_centers, src.comb_widths
            nc = model.n_cont
            narrow_c = model.comb_centers[nc:]
            to_narrow = torch.full((c_src.numel(),), -1, dtype=torch.long, device=dev)
            for j in range(c_src.numel()):
                if float(w_src[j]) < narrow_ln and narrow_c.numel():
                    dj = (narrow_c - c_src[j]).abs()
                    i = int(dj.argmin())
                    if float(dj[i]) <= snap_ln:
                        to_narrow[j] = i
            broad = to_narrow < 0
            u = model.comb_centers[:nc]
            g = torch.exp(
                -0.5 * ((u[None, :] - c_src[broad, None]) / w_src[broad, None]) ** 2
            ) / (w_src[broad, None] * math.sqrt(2.0 * math.pi))
            cont = (s_src[:, broad] @ g) * model.spacing_ln  # (K, nc) mass per kernel
            narrow = torch.zeros((src.K, narrow_c.numel()), dtype=dtype, device=dev)
            for j in torch.nonzero(~broad).flatten().tolist():
                narrow[:, int(to_narrow[j])] += s_src[:, j]
                # the pinned component takes the source's width too, so the start reproduces the source
                model.comb_widths[nc + int(to_narrow[j])] = w_src[j]
            wk = torch.cat([cont, narrow], dim=1)
            wk = wk / wk.sum(1, keepdim=True).clamp(min=1e-300)
            wk = torch.maximum(wk, floor * wk.amax(1, keepdim=True))
            logits = torch.log(wk / wk.sum(1, keepdim=True))
        lt = logits
        # Same attenuation curve as the source, so a comparison isolates the templates
        with torch.no_grad():
            model.atten_knots = src.atten_knots.detach().clone()
            model.atten_raw = torch.nn.Parameter(
                src.atten_raw.detach().clone(), requires_grad=False
            )
        if model.parameterization == "field":
            model.fit_field_to_logits(lt)
        else:
            with torch.no_grad():
                model.latent_logits.copy_(lt)
        return model

    def fit_field_to_logits(self, logits: torch.Tensor, steps: int = 1500) -> float:
        """Regress the neural field (and free line logits) onto given log-weights; returns final MSE."""
        target_c = (
            logits[:, : self.n_cont] - logits[:, : self.n_cont].mean(1, keepdim=True)
        ).detach()
        with torch.no_grad():
            self.line_logits.copy_(
                logits[:, self.n_cont :]
                - logits[:, : self.n_cont].mean(1, keepdim=True)
            )
            self.field_offset.zero_()
        opt = torch.optim.Adam(self.field.parameters(), lr=3e-3)
        u = self.comb_centers[: self.n_cont]
        mse = float("nan")
        for _ in range(steps):
            opt.zero_grad()
            loss = ((self.field(u) - target_c) ** 2).mean()
            loss.backward()
            opt.step()
            mse = float(loss.detach())
        return mse


# ============================================================================== gauge
@dataclass
class ShiftGauge:
    """Penalty on the component of the template change along the shift generator d rho_k / du.

    Measured on the continuum: the narrow components are pinned at physical wavelengths and cannot shift, so
    the near-symmetry (template shifted in u, redshifts shifted back) lives in the continuum alone.

    The penalty holds the continuum features where the starting templates put them, wrong positions included
    (the hand-typed quiescent bump sits near 1.35 um instead of 1.6 um). That is the point: for line-free
    continua the data cannot tell a feature shift from a redshift shift, so a blind fit (no spec-z) must take
    its gauge from somewhere, and its redshifts inherit the starting templates' bias whatever the penalty
    weight (zero weight leaves the shift free to drift instead). Only spec-z anchors (`cross_fit_anchored`)
    or a physical continuum prior (stellar-population spectra) can move the features."""

    u: torch.Tensor  # (U,) rest grid
    rho0: torch.Tensor  # (K, U) starting densities
    gen: torch.Tensor  # (K, U) unit-norm generators

    @classmethod
    def from_model(cls, model: LearnedRestFrameSpectra, n: int = 1024) -> ShiftGauge:
        c = model.comb_centers[: model.n_cont]
        u = torch.linspace(
            float(c.min()), float(c.max()), n, dtype=c.dtype, device=c.device
        )
        with torch.no_grad():
            rho0 = model.rest_density(u, continuum_only=True)
            g = torch.gradient(rho0, spacing=(u,), dim=1)[0]
            g = g / g.norm(dim=1, keepdim=True).clamp(min=1e-30)
        return cls(u=u, rho0=rho0, gen=g)

    def coefficient(self, model: LearnedRestFrameSpectra) -> torch.Tensor:
        """Per-template coefficient of the change along the generator, in units of the density norm."""
        rho = model.rest_density(self.u, continuum_only=True)
        return ((rho - self.rho0) * self.gen).sum(1) / self.rho0.norm(dim=1).clamp(
            min=1e-30
        )

    def shift_equivalent(self, model: LearnedRestFrameSpectra) -> np.ndarray:
        """First-order shift in u each template has taken: <rho - rho0, d rho0/du> / ||d rho0/du||^2."""
        with torch.no_grad():
            rho = model.rest_density(self.u, continuum_only=True)
            g = torch.gradient(self.rho0, spacing=(self.u,), dim=1)[0]
            return (
                (-((rho - self.rho0) * g).sum(1) / (g * g).sum(1).clamp(min=1e-30))
                .cpu()
                .numpy()
            )

    def penalty(self, model: LearnedRestFrameSpectra) -> torch.Tensor:
        c = self.coefficient(model)
        return (c * c).sum()


def dust_colour_change(
    model: RestFrameSpectralModel,
    reference: RestFrameSpectralModel,
    ref_rest: torch.Tensor | None = None,
) -> np.ndarray:
    """Per template, the dust depth delta that best describes the change from `reference` to `model` as
    reddening: the slope of log rho_k(c_j) - log rho_ref,k(c_j) on -a(c_j) over the components c_j, weighted
    by the reference's component masses (the constant, a renormalisation, is removed). > 0: redder.

    This measures the second near-symmetry of learned spectra: attenuation multiplies the whole rest-frame
    spectrum, so a template reddened by exp(-delta a(lambda_rest)) trades against delta less dust in every
    atom that uses it (exactly for single-template atoms). Redshift anchors do not fix it; only atoms of known
    dust or a physical continuum prior do. Both models must share the component centres (`from_templates` on
    the same basis) and the attenuation curve is `model`'s."""
    with torch.no_grad():
        c = model.comb_centers
        a = model.eval_attenuation_curve(c, ref_rest_ln_grid=ref_rest)
        lw = torch.log(model.latent_comb_weights().clamp(min=1e-300))
        lr = torch.log(reference.latent_comb_weights().clamp(min=1e-300))
        m = reference.latent_comb_weights()
        m = m / m.sum(1, keepdim=True)
        d = lw - lr
        am = (m * a).sum(1, keepdim=True)
        dm = (m * d).sum(1, keepdim=True)
        slope = (m * (d - dm) * -(a - am)).sum(1) / (m * (a - am) ** 2).sum(1).clamp(
            min=1e-300
        )
    return slope.cpu().numpy()


# ============================================================================== likelihood
@dataclass
class WhitenedSystem:
    """Stacked whitened normal equations of E exposures: loss = sum_e ||L_e f_e - y_e||^2 (+ const).

    f_e[n] = sum_k w_nk int s_nk(ln lambda) T_en(ln lambda) d ln lambda is atom n's flux in exposure e.
    """

    L: torch.Tensor  # (R, N) stacked whitened factor rows
    y: torch.Tensor  # (R,)
    row_e: torch.Tensor  # (R,) exposure index of each row
    wtrans: torch.Tensor  # (E, N, L) transmission x quadrature weight
    gdiag: torch.Tensor  # (E, N) diag of G_e = L_e^T L_e
    names: list[str]
    kinds: list[str]
    const: torch.Tensor  # (E,) chi2 of the background-only model minus ||y_e||^2 offset, if known (else 0)
    # (E,) variance scale each exposure's rows were divided by (1: pixel noise only)
    var_scale: torch.Tensor | None = None

    @property
    def n_atoms(self) -> int:
        return int(self.L.shape[1])

    @property
    def n_exp(self) -> int:
        return int(self.wtrans.shape[0])

    @classmethod
    def from_normal_eqs(
        cls,
        eqs: list[Any],
        d_ln_lam: torch.Tensor,
        *,
        device: str | torch.device = "cpu",
        discrepancy: bool = False,
        flux_floor: float | dict[str, float] = 0.0,
        flux_sd: dict[str, np.ndarray] | None = None,
        var_scale: np.ndarray | None = None,
    ) -> WhitenedSystem:
        """Build from `ExposureNormalEq`s (spherex_joint_operator), keeping exposures with positive curvature.

        `discrepancy`: weigh each exposure by its actual residual scatter instead of its pixel noise. The
        pixel variances of a group of exposures (`eq.group`: a filter, or an instrument) are scaled by the
        maximum-likelihood factor s_g = sum chi2_free / sum dof_free of the free-flux fits (every atom its own
        flux in every exposure: any spectral model is a restriction of it, so s_g measures the misfit the
        spectra cannot fix: PSF, shapes, calibration), floored at 1. The free-flux fit is the most flexible
        model in flux, so s_g never charges the spectral model for its own misfit. Without it, a group whose
        pixels the scene model misses at reduced chi2 ~350 (SMACS JWST) weighs ~350x too much against the
        others, and learned spectra bend to fit its flux biases (handoff 5.5).

        `flux_floor` eps (one value, or per filter): every atom's flux in every broadband filter carries an
        extra, unknown fractional error delta ~ N(0, (eps f_n)^2), shared by the filter's exposures and
        marginalised exactly (`marginalise_flux_floor`; the exposures of a filter become one equation). A
        scene model with the wrong shapes biases each filter's fluxes by its own few per cent; at JWST depth
        those biases are hundreds of sigma, the whitened chi2 per row is ~1e5 (v3), and the spectral priors
        weigh nothing against it.

        `flux_sd` (filter -> (N,) absolute standard deviations, e.g. `RobustFluxErrors.sd()`): the same
        marginalisation with a per-atom error, so atoms the scene model misses lose their constraint alone.

        `var_scale` (one per entry of `eqs`, >= 1): explicit per-exposure variance scales, e.g. the moderated
        free-flux scales of `spherex_sources.moderated_variance_scales`; not with `discrepancy` or a floor."""
        dev = torch.device(device)
        dt = d_ln_lam.dtype
        if var_scale is not None:
            var_scale = np.asarray(var_scale, np.float64)
            if var_scale.shape != (len(eqs),):
                raise ValueError(
                    f"var_scale has shape {var_scale.shape}, not ({len(eqs)},)"
                )
            if not np.all(np.isfinite(var_scale)) or np.any(var_scale <= 0):
                raise ValueError("var_scale must be finite and positive")
            if discrepancy or flux_floor or flux_sd:
                raise ValueError(
                    "give var_scale alone, without discrepancy, flux_floor or flux_sd"
                )
            var_scale = var_scale[
                [i for i, eq in enumerate(eqs) if eq.L_factor.shape[0] > 0]
            ]
        keep = [eq for eq in eqs if eq.L_factor.shape[0] > 0]
        if not keep:
            raise ValueError("no exposure with positive Fisher curvature")
        use_floor = (isinstance(flux_floor, dict) and bool(flux_floor)) or (
            not isinstance(flux_floor, dict) and flux_floor > 0
        )
        if use_floor and flux_sd:
            raise ValueError("give flux_floor or flux_sd, not both")
        if use_floor:
            keep = marginalise_flux_floor(keep, flux_floor)
        elif flux_sd:
            keep = marginalise_flux_errors(keep, flux_sd)
        scale = np.ones(len(keep)) if var_scale is None else var_scale
        if discrepancy:
            scale = discrepancy_scales(keep)
        L = torch.as_tensor(
            np.concatenate([eq.L_factor for eq in keep], 0), dtype=dt, device=dev
        )
        y = torch.as_tensor(
            np.concatenate([eq.y_target for eq in keep], 0), dtype=dt, device=dev
        )
        row_e = torch.as_tensor(
            np.concatenate(
                [np.full(eq.L_factor.shape[0], i) for i, eq in enumerate(keep)]
            ),
            device=dev,
        )
        wt = torch.stack(
            [
                eq.trans_nl.to(device=dev, dtype=dt) * d_ln_lam.to(dev)[None, :]
                for eq in keep
            ]
        )
        gd = torch.stack(
            [torch.as_tensor(np.diag(eq.G).copy(), dtype=dt, device=dev) for eq in keep]
        )
        sc = torch.as_tensor(scale, dtype=dt, device=dev)
        rs = sc[row_e].rsqrt()
        L = L * rs[:, None]
        y = y * rs
        gd = gd / sc[:, None]
        return cls(
            L=L,
            y=y,
            row_e=row_e,
            wtrans=wt,
            gdiag=gd,
            names=[eq.name for eq in keep],
            kinds=[eq.kind for eq in keep],
            const=torch.zeros(len(keep), dtype=dt, device=dev),
            var_scale=sc,
        )

    def fluxes(self, S_nke: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nk,nke->ne", w, S_nke)

    def residual(self, f_ne: torch.Tensor) -> torch.Tensor:
        # r_row = sum_n L[row, n] f[n, e(row)] - y[row]
        return (self.L * f_ne[:, self.row_e].T).sum(1) - self.y

    def per_exposure_loss(self, f_ne: torch.Tensor) -> torch.Tensor:
        r = self.residual(f_ne)
        out = torch.zeros(self.n_exp, dtype=r.dtype, device=r.device)
        return out.index_add(0, self.row_e, r * r)


def _whiten(eq: Any, G: np.ndarray, b: np.ndarray, **fields: Any) -> Any:
    """`eq` with normal equations (G, b) and the whitened factor rebuilt from them (as in
    `build_exposure_normal_eq`: ||L f - y||^2 = f^T G f - 2 b^T f + const)."""
    import dataclasses

    G = 0.5 * (G + G.T)
    ev, U = np.linalg.eigh(G)
    ok = ev > 1e-12 * max(float(ev.max()), 1e-300)
    sq = np.sqrt(ev[ok])
    return dataclasses.replace(
        eq,
        G=G,
        b=b,
        L_factor=sq[:, None] * U[:, ok].T,
        y_target=(U[:, ok].T @ b) / sq,
        **fields,
    )


def merge_broadband_groups(eqs: list[Any]) -> list[Any]:
    """One normal equation per broadband group (filter): G = sum_e G_e, b = sum_e b_e.

    Exact when every exposure of a group sees the same atom fluxes, i.e. shares `trans_nl` (to 1e-6; fails
    closed otherwise). Other exposures are returned unchanged; a merged group takes the place of its first exposure."""
    groups: dict[str, list[int]] = {}
    for i, eq in enumerate(eqs):
        if eq.kind == "broadband":
            groups.setdefault(getattr(eq, "group", "") or eq.name, []).append(i)
    first = {idx[0]: g for g, idx in groups.items()}
    out = []
    for i, eq in enumerate(eqs):
        if eq.kind != "broadband":
            out.append(eq)
            continue
        if i not in first:
            continue
        g = first[i]
        idx = groups[g]
        for k in idx[1:]:
            if not torch.allclose(eqs[k].trans_nl, eq.trans_nl, rtol=1e-6, atol=0.0):
                raise ValueError(f"group {g}: exposures see different bandpasses")
        out.append(
            _whiten(
                eq,
                sum(eqs[k].G for k in idx),
                sum(eqs[k].b for k in idx),
                name=g,
                chi2_free=float(sum(float(eqs[k].chi2_free) for k in idx)),
                dof_free=int(sum(int(eqs[k].dof_free) for k in idx)),
                group=g,
            )
        )
    return out


@dataclass
class NuisanceBlock:
    """Raw normal equations of an exposure whose model has per-atom nuisance columns D beside the unit-flux
    columns M (all background-projected, metric W): G_ff = M^T W M, b_f = M^T W y, G_fd = M^T W D,
    G_dd = D^T W D, b_d = D^T W y, yWy = y^T W y over `n_pix` pixels with `n_bg` profiled background terms.

    The nuisance columns are shape modes of each atom (derivatives of its unit-flux profile with respect to
    size, position, ...), which integrate to zero flux: profiling their amplitudes absorbs a scene model's
    shape errors while each atom's flux stays the amplitude of its own column. Summing the blocks of a
    group's exposures shares the amplitudes across them (`profile_nuisance`)."""

    G_ff: np.ndarray
    b_f: np.ndarray
    G_fd: np.ndarray
    G_dd: np.ndarray
    b_d: np.ndarray
    yWy: float
    n_pix: int
    n_bg: int

    def __add__(self, other: "NuisanceBlock") -> "NuisanceBlock":
        return NuisanceBlock(
            self.G_ff + other.G_ff,
            self.b_f + other.b_f,
            self.G_fd + other.G_fd,
            self.G_dd + other.G_dd,
            self.b_d + other.b_d,
            self.yWy + other.yWy,
            self.n_pix + other.n_pix,
            self.n_bg + other.n_bg,
        )

    def profile(self) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Exact profile over the nuisance amplitudes (Schur complement, pseudo-inverse of G_dd on its range):
        G = G_ff - G_fd G_dd^+ G_df, b = b_f - G_fd G_dd^+ b_d, and the free-flux fit's residual chi2 and
        degrees of freedom."""
        G_dd = 0.5 * (self.G_dd + self.G_dd.T)
        ev, U = np.linalg.eigh(G_dd)
        ok = ev > 1e-12 * max(float(ev.max()) if ev.size else 0.0, 1e-300)
        Uk = U[:, ok] / np.sqrt(ev[ok])[None, :]  # G_dd^+ = Uk Uk^T
        Fd = self.G_fd @ Uk
        bd = Uk.T @ self.b_d
        G = self.G_ff - Fd @ Fd.T
        G = 0.5 * (G + G.T)
        b = self.b_f - Fd @ bd
        evf, Uf = np.linalg.eigh(G)
        okf = evf > 1e-12 * max(float(evf.max()), 1e-300)
        yf = (Uf[:, okf].T @ b) / np.sqrt(evf[okf])
        chi2 = float(self.yWy - bd @ bd - yf @ yf)
        dof = self.n_pix - self.n_bg - int(ok.sum()) - int(okf.sum())
        return G, b, chi2, dof

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        """Joint free-flux solution: (fluxes, nuisance amplitudes) minimising the chi2 of the summed
        exposures (minimum norm on directions the data do not constrain). The amplitudes over the fluxes are
        the shape corrections a Gauss-Newton step of the scene model applies."""
        n = self.G_ff.shape[0]
        A = np.block([[self.G_ff, self.G_fd], [self.G_fd.T, self.G_dd]])
        A = 0.5 * (A + A.T)
        r = np.concatenate([self.b_f, self.b_d])
        ev, U = np.linalg.eigh(A)
        ok = ev > 1e-12 * max(float(ev.max()), 1e-300)
        x = U[:, ok] @ ((U[:, ok].T @ r) / ev[ok])
        return x[:n], x[n:]


def profile_nuisance(eqs: list[Any]) -> list[Any]:
    """Exposures that carry a `nuisance` block, merged per group with the nuisance amplitudes shared by the
    group's exposures and profiled exactly (`NuisanceBlock.profile`). A filter's shape errors (an atom's
    colour gradient, a band's PSF) are the same in each of its exposures, so sharing them is the exact model;
    each exposure's own `G`, `b` already profile its nuisance alone. Exposures without a block are returned
    unchanged; a merged group takes the place of its first exposure (fails closed on unequal bandpasses)."""
    groups: dict[str, list[int]] = {}
    for i, eq in enumerate(eqs):
        if getattr(eq, "nuisance", None) is not None:
            groups.setdefault(getattr(eq, "group", "") or eq.name, []).append(i)
    first = {idx[0]: g for g, idx in groups.items()}
    out = []
    for i, eq in enumerate(eqs):
        if getattr(eq, "nuisance", None) is None:
            out.append(eq)
            continue
        if i not in first:
            continue
        g = first[i]
        idx = groups[g]
        for k in idx[1:]:
            if not torch.allclose(eqs[k].trans_nl, eq.trans_nl, rtol=1e-6, atol=0.0):
                raise ValueError(f"group {g}: exposures see different bandpasses")
        nb = eqs[idx[0]].nuisance
        for k in idx[1:]:
            nb = nb + eqs[k].nuisance
        G, b, chi2, dof = nb.profile()
        out.append(
            _whiten(
                eq, G, b, name=g, chi2_free=chi2, dof_free=dof, group=g, nuisance=nb
            )
        )
    return out


def flux_floor_reference(eq: Any) -> np.ndarray:
    """|free flux| of each atom in a (merged) exposure: the scale of its fractional flux error."""
    return np.abs(np.linalg.lstsq(eq.L_factor, eq.y_target, rcond=None)[0])


def _floor_update(
    G: np.ndarray, b: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Woodbury marginal of f -> f + delta, delta ~ N(0, diag d^2): (G', b', I + D^1/2 G D^1/2)."""
    GD = G * d[None, :]
    A = np.eye(d.size) + d[:, None] * GD
    return G - GD @ np.linalg.solve(A, GD.T), b - GD @ np.linalg.solve(A, d * b), A


def marginalise_flux_floor(eqs: list[Any], eps: float | dict[str, float]) -> list[Any]:
    """Broadband normal equations with a fractional flux error per atom and filter marginalised exactly.

    Each atom's flux in filter g is off by delta_n ~ N(0, (eps_g f_n)^2), the same in every exposure of g:
    a scene model with the wrong shapes or PSF biases a filter's fluxes coherently, so the error must not
    average down over exposures. The exposures of a filter are merged (`merge_broadband_groups`) and
        G' = G - G D^1/2 (I + D^1/2 G D^1/2)^-1 D^1/2 G,    b' = b - G D^1/2 (I + D^1/2 G D^1/2)^-1 D^1/2 b
    (Woodbury: (G^-1 + D)^-1 without inverting a possibly singular G), D = diag(eps_g f_ref)^2, f_ref the
    atom's |free flux| in the merged filter. `eps` is one value for every filter or a per-filter dict
    (`fit_flux_floor`); SPHEREx-like exposures are returned unchanged."""
    sd = {}
    for eq in merge_broadband_groups(eqs):
        e = eps.get(eq.group, 0.0) if isinstance(eps, dict) else float(eps)
        if eq.kind == "broadband" and e > 0:
            sd[eq.group] = e * flux_floor_reference(eq)
    return marginalise_flux_errors(eqs, sd)


def marginalise_flux_errors(eqs: list[Any], sd: dict[str, np.ndarray]) -> list[Any]:
    """Broadband normal equations with an independent flux error delta_n ~ N(0, sd_n^2) per atom, shared by
    the exposures of each filter, marginalised exactly (Woodbury, as `marginalise_flux_floor`). `sd` maps a
    filter (group) to the (N,) absolute standard deviations; the exposures of every broadband filter are
    merged, filters without an entry keep their information unchanged, other exposures are returned as is."""
    out = []
    for eq in merge_broadband_groups(eqs):
        d = sd.get(eq.group) if eq.kind == "broadband" else None
        if d is None:
            out.append(eq)
            continue
        Gn, bn, _ = _floor_update(eq.G, eq.b, np.asarray(d, dtype=float))
        out.append(_whiten(eq, Gn, bn))
    return out


def flux_error_scale(eq: Any, f_model: np.ndarray) -> np.ndarray:
    """Scale s_n of atom n's fractional flux error in a merged broadband exposure: sqrt(f_n^2 + var_n), the
    model flux with the Fisher marginal variance var_n = (G^+)_nn added, so an atom the model gives no flux
    can still carry an error of the size the data resolve."""
    var = np.clip(np.diag(np.linalg.pinv(eq.G, hermitian=True)), 0.0, None)
    return np.sqrt(np.asarray(f_model, dtype=float) ** 2 + var)


@dataclass
class RobustFluxErrors:
    """Heavy-tailed flux errors per atom and broadband filter: delta_n | u_n ~ N(0, (eps_g s_n)^2 / u_n),
    u_n ~ Gamma(nu/2, rate nu/2), i.e. a Student-t of nu degrees of freedom and scale eps_g s_n
    (`fit_robust_flux_errors`). nu = inf is the Gaussian floor with the model-flux scale."""

    nu: float
    eps: dict[str, float]
    u: dict[
        str, np.ndarray
    ]  # posterior mean precision weight E[u_n] (small: an outlier atom)
    scale: dict[str, np.ndarray]  # s_n

    def sd(self) -> dict[str, np.ndarray]:
        """Plug-in standard deviations eps_g s_n / sqrt(E[u_n]) for `marginalise_flux_errors`."""
        return {g: self.eps[g] * self.scale[g] / np.sqrt(self.u[g]) for g in self.eps}

    def summary(self) -> dict[str, Any]:
        return {
            "nu": self.nu,
            "eps": dict(self.eps),
            "median_u": {g: float(np.median(u)) for g, u in self.u.items()},
            "frac_u_below_0p25": {
                g: float(np.mean(u < 0.25)) for g, u in self.u.items()
            },
        }


def fit_robust_flux_errors(
    eqs: list[Any],
    fluxes: dict[str, np.ndarray],
    *,
    nu: float = 4.0,
    eps0: float = 0.1,
    prev: RobustFluxErrors | None = None,
    iters: int = 200,
    tol: float = 1e-5,
) -> RobustFluxErrors:
    """EM for the Student-t flux errors of each broadband filter given model fluxes f (filter -> (N,)).

    In the whitened coordinates the merged filter's data are b = G (f + delta) + noise, so with the current
    D = diag(eps^2 s^2 / u) the flux errors have the exact Gaussian posterior
        S = D^1/2 (I + D^1/2 G D^1/2)^-1 D^1/2,    m = S (b - G f).
    E-step: E[delta_n^2] = m_n^2 + S_nn and E[u_n] = (nu + 1) / (nu + E[delta_n^2] / (eps s_n)^2);
    M-step: eps^2 = mean_n E[u_n] E[delta_n^2] / s_n^2. Iterated to a fixed point (ECM: every step raises
    the marginal likelihood). Well-modelled atoms keep u ~ 1 and their information; an atom the scene model
    misses by a factor gets u << 1 and loses its constraint, instead of inflating eps for every atom (v4)."""
    out = RobustFluxErrors(nu=float(nu), eps={}, u={}, scale={})
    for eq in merge_broadband_groups(eqs):
        g = eq.group
        if eq.kind != "broadband" or g not in fluxes:
            continue
        f = np.asarray(fluxes[g], dtype=float)
        s = flux_error_scale(eq, f)
        ok = s > 0
        r = eq.b - eq.G @ f
        eps = prev.eps[g] if prev is not None and g in prev.eps else eps0
        u = prev.u[g].copy() if prev is not None and g in prev.u else np.ones(f.size)
        for _ in range(iters):
            d = np.where(ok, eps * s / np.sqrt(u), 0.0)
            A = np.eye(f.size) + d[:, None] * eq.G * d[None, :]
            Ainv = np.linalg.inv(A)
            m = d * (Ainv @ (d * r))
            e2 = m**2 + d**2 * np.diag(Ainv)
            q = np.where(ok, e2 / np.where(ok, (eps * s) ** 2, 1.0), 0.0)
            u_new = (
                np.where(ok, (nu + 1.0) / (nu + q), 1.0)
                if math.isfinite(nu)
                else np.ones(f.size)
            )
            eps_new = math.sqrt(
                float(np.mean(u_new[ok] * e2[ok] / s[ok] ** 2)) if ok.any() else 0.0
            )
            done = abs(eps_new - eps) <= tol * max(eps, 1e-12) and np.allclose(
                u_new, u, rtol=tol, atol=tol
            )
            eps, u = eps_new, u_new
            if done:
                break
        out.eps[g] = float(eps)
        out.u[g] = u
        out.scale[g] = s
    return out


def estimate_robust_flux_errors(
    eqs: list[Any],
    fit_fn: Any,
    model: RestFrameSpectralModel,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    nu: float = 4.0,
    eps0: float = 0.1,
    init: RobustFluxErrors | None = None,
    iters: int = 2,
    device: str | torch.device = "cpu",
    discrepancy: bool = False,
) -> tuple[RobustFluxErrors, list[dict[str, Any]]]:
    """Student-t flux errors alternated with fits of `model` (`fit_fn(system) -> fit`): the first fit uses
    `init` (else a Gaussian floor eps0 on the free-flux scale), then EM on the fit's model fluxes, refit,
    `iters` times. Returns the last errors and a summary per iteration."""
    errs = init
    trace = []
    for _ in range(iters):
        sys_ = WhitenedSystem.from_normal_eqs(
            eqs,
            d_ln_lam,
            device=device,
            discrepancy=discrepancy,
            flux_floor=0.0 if errs is not None else eps0,
            flux_sd=errs.sd() if errs is not None else None,
        )
        fit = fit_fn(sys_)
        fl = group_model_fluxes(
            model,
            sys_,
            eqs,
            fit,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
        )
        errs = fit_robust_flux_errors(eqs, fl, nu=nu, eps0=eps0, prev=errs)
        trace.append(errs.summary())
    assert errs is not None
    return errs, trace


def flux_floor_nll(eq: Any, f: np.ndarray, eps: float) -> float:
    """-2 ln of the marginal likelihood of a merged broadband exposure given model fluxes f, up to a constant
    that does not depend on eps: r^T (I + L D L^T)^-1 r + ln det(I + D^1/2 G D^1/2), r = y - L f, computed in
    the whitened (column-space) coordinates, where the flux error lives."""
    d = eps * flux_floor_reference(eq)
    L, y = eq.L_factor, eq.y_target
    r = y - L @ f
    C = np.eye(L.shape[0]) + (L * d[None, :] ** 2) @ L.T
    _, logdet = np.linalg.slogdet(C)
    return float(r @ np.linalg.solve(C, r) + logdet)


def fit_flux_floor(
    eqs: list[Any], fluxes: dict[str, np.ndarray], *, lo: float = 1e-4, hi: float = 1.0
) -> dict[str, float]:
    """Maximum-likelihood eps per broadband filter given model fluxes (filter -> (N,) fluxes, e.g. from a
    frozen-template fit): a 1-D bounded minimisation of `flux_floor_nll` in ln eps per merged filter."""
    from scipy.optimize import minimize_scalar

    out = {}
    for eq in merge_broadband_groups(eqs):
        if eq.kind != "broadband" or eq.group not in fluxes:
            continue
        f = np.asarray(fluxes[eq.group], dtype=float)
        res = minimize_scalar(
            lambda u: flux_floor_nll(eq, f, math.exp(u)),
            bounds=(math.log(lo), math.log(hi)),
            method="bounded",
            options={"xatol": 1e-3},
        )
        out[eq.group] = float(math.exp(res.x))
    return out


def group_model_fluxes(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    eqs: list[Any],
    fit: dict[str, Any],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> dict[str, np.ndarray]:
    """Each broadband filter's model fluxes (N,) of a fit on `system` (merged or per-exposure equations)."""
    with torch.no_grad():
        S = atom_responses(
            model, system, fit["z"], fit["tau"], ln_lam, d_ln_lam, ref_rest
        )
        F = system.fluxes(S, fit["w"]).cpu().numpy()
    out = {}
    for eq in eqs:
        g = getattr(eq, "group", "") or eq.name
        if eq.kind != "broadband" or g in out:
            continue
        i = system.names.index(g if g in system.names else eq.name)
        out[g] = F[:, i]
    return out


def estimate_flux_floor(
    eqs: list[Any],
    fit_fn: Any,
    model: RestFrameSpectralModel,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    eps0: float | dict[str, float] = 0.1,
    iters: int = 2,
    device: str | torch.device = "cpu",
    discrepancy: bool = False,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Maximum-likelihood flux floor per filter, alternated with a fit of `model` (`fit_fn(system) -> fit`,
    e.g. frozen hand templates): start every filter at eps0, fit, re-estimate eps by `fit_flux_floor` on
    the fit's model fluxes, `iters` times. Returns the last eps and the sequence of estimates."""
    eps: float | dict[str, float] = eps0
    trace = []
    for _ in range(iters):
        sys_ = WhitenedSystem.from_normal_eqs(
            eqs, d_ln_lam, device=device, discrepancy=discrepancy, flux_floor=eps
        )
        fit = fit_fn(sys_)
        fl = group_model_fluxes(
            model,
            sys_,
            eqs,
            fit,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
        )
        eps = fit_flux_floor(eqs, fl)
        trace.append(dict(eps))
    return dict(eps), trace


def heldout_flux_ratios(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    eqs: list[Any],
    fit: dict[str, Any],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    min_snr: float = 20.0,
) -> dict[str, dict[str, float]]:
    """Per held-out broadband filter: ln(model flux / free flux) of the atoms the filter measures at S/N >=
    `min_snr` (free flux of the merged exposures, sigma from the inverse Fisher matrix): median and NMAD.

    A pixel chi2 in a filter the scene model misses at reduced chi2 ~100s (SMACS JWST) mostly scores the
    morphology; the free fluxes carry the same morphology bias for every spectral model, so the flux ratios
    compare the spectra alone."""
    fl = group_model_fluxes(
        model, system, eqs, fit, ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest
    )
    out = {}
    for eq in merge_broadband_groups(eqs):
        if eq.kind != "broadband" or eq.group not in fl:
            continue
        f_free = np.linalg.lstsq(eq.L_factor, eq.y_target, rcond=None)[0]
        sig = np.sqrt(np.clip(np.diag(np.linalg.pinv(eq.G)), 1e-300, None))
        fm = fl[eq.group]
        sel = (f_free > min_snr * sig) & (fm > 0)
        r = np.log(fm[sel] / f_free[sel])
        med = float(np.median(r)) if r.size else float("nan")
        out[eq.group] = {
            "n": int(r.size),
            "median_ln_ratio": med,
            "nmad_ln_ratio": float(1.4826 * np.median(np.abs(r - med)))
            if r.size
            else float("nan"),
        }
    return out


def discrepancy_scales(eqs: list[Any]) -> np.ndarray:
    """Per-exposure variance scale: the pooled free-flux reduced chi2 of the exposure's group (`eq.group`,
    else `eq.kind`), floored at 1; 1 for a group without residual degrees of freedom."""
    groups = [getattr(eq, "group", "") or eq.kind for eq in eqs]
    out = np.ones(len(eqs))
    for g in set(groups):
        idx = [i for i, gi in enumerate(groups) if gi == g]
        chi2 = sum(float(getattr(eqs[i], "chi2_free", float("nan"))) for i in idx)
        dof = sum(int(getattr(eqs[i], "dof_free", 0)) for i in idx)
        if dof > 0 and math.isfinite(chi2):
            out[idx] = max(1.0, chi2 / dof)
    return out


def _grid_bandpass(ln_lam: torch.Tensor, d_ln_lam: torch.Tensor) -> BandpassSet:
    return BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d_ln_lam,
        trans=torch.ones((1, ln_lam.numel()), dtype=ln_lam.dtype, device=ln_lam.device),
        names=["_grid"],
    )


def atom_responses(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    z: torch.Tensor,
    tau: torch.Tensor,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """S[n, k, e]: band-integrated unit-normalised template k of atom n in exposure e (for the atoms `idx`
    only when given; each atom's spectrum depends on its own (z, tau) alone)."""
    wt = system.wtrans
    if idx is not None:
        z, tau, wt = z[idx], tau[idx], wt[:, idx]
    s_nkl, _ = model.normalized_observed_spectra(
        _grid_bandpass(ln_lam, d_ln_lam), z, tau_atom=tau, ref_rest_ln_grid=ref_rest
    )
    return torch.einsum("nkl,enl->nke", s_nkl, wt)


# ============================================================================== exact small NNLS, batched
def _subset_masks(K: int, device: torch.device) -> torch.Tensor:
    rows = [m for m in itertools.product([0, 1], repeat=K)]
    return torch.tensor(rows, dtype=torch.bool, device=device)  # (2^K, K)


def batched_nnls_quadratic(
    Q: torch.Tensor, b: torch.Tensor, ridge: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exactly minimise q(w) = w^T Q w - 2 b^T w over w >= 0 for a batch of small K x K problems.

    The minimiser of a convex QP over the orthant is the unconstrained minimiser on its support; it is the
    best feasible point among the 2^K supports. Returns (w (B, K), q_min (B,)). Q must be PSD.
    """
    B, K = b.shape
    if K > 8:
        raise ValueError("batched_nnls_quadratic enumerates supports: K <= 8")
    masks = _subset_masks(K, Q.device)  # (M, K)
    mf = masks.to(Q.dtype)
    eye = torch.eye(K, dtype=Q.dtype, device=Q.device)
    scale = Q.diagonal(dim1=-2, dim2=-1).abs().amax(-1).clamp(min=1e-300)  # (B,)
    # Restricted system: on the support Q_SS w_S = b_S, off the support w = 0
    Qm = Q[:, None] * (mf[None, :, :, None] * mf[None, :, None, :])  # (B, M, K, K)
    Qm = Qm + eye * ((1.0 - mf)[None, :, :, None] + ridge) * scale[:, None, None, None]
    bm = b[:, None, :] * mf[None]
    w = torch.linalg.solve(Qm, bm.unsqueeze(-1)).squeeze(-1) * mf[None]  # (B, M, K)
    feas = (w >= 0).all(-1)
    q = torch.einsum("bmk,bkj,bmj->bm", w, Q, w) - 2.0 * (b[:, None] * w).sum(-1)
    q = torch.where(feas, q, torch.full_like(q, float("inf")))
    best = q.argmin(1)
    ar = torch.arange(B, device=Q.device)
    return w[ar, best], q[ar, best]


# ============================================================================== coordinate sweep over atoms
def _atom_candidates(
    model: RestFrameSpectralModel,
    gb: BandpassSet,
    n: int,
    anchors: dict[int, float],
    dust: dict[int, float],
    grid: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    z_values: torch.Tensor,
    tau_values: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Atom n's (z, tau) candidates and their normalized spectra (G, K, L): the shared grid `grid` = (spectra,
    z, tau), or with a known redshift (`anchors`) and/or a known dust depth (`dust`) the grid's slice there."""
    za, ta = anchors.get(n), dust.get(n)
    if za is None and ta is None:
        return grid
    dt, dev = z_values.dtype, z_values.device
    zc = z_values if za is None else torch.tensor([float(za)], dtype=dt, device=dev)
    tc = tau_values if ta is None else torch.tensor([float(ta)], dtype=dt, device=dev)
    cz, ct = (v.reshape(-1) for v in torch.meshgrid(zc, tc, indexing="ij"))
    s, _ = model.normalized_observed_spectra(
        gb, cz, tau_atom=ct, ref_rest_ln_grid=ref_rest
    )
    return s, cz, ct


def grid_sweep(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    z: torch.Tensor,
    tau: torch.Tensor,
    w: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    anchors: dict[int, float] | None = None,
    order: np.ndarray | None = None,
    dust: dict[int, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """One Gauss-Seidel pass: each atom moves to the exact conditional optimum over (z, tau) grid x (w >= 0).

    `anchors` and `dust` hold known redshifts and known dust depths: those atoms search only the rest.
    Returns updated (z, tau, w) and the number of atoms that moved.
    """
    anchors = anchors or {}
    dust = dust or {}
    dev, dt = system.L.device, system.L.dtype
    N = w.shape[0]
    zz, tt = np.meshgrid(z_grid, tau_grid, indexing="ij")
    zg = torch.as_tensor(zz.ravel(), dtype=dt, device=dev)
    tg = torch.as_tensor(tt.ravel(), dtype=dt, device=dev)
    tu = torch.as_tensor(np.asarray(tau_grid, np.float64), dtype=dt, device=dev)
    zu = torch.as_tensor(np.asarray(z_grid, np.float64), dtype=dt, device=dev)
    gb = _grid_bandpass(ln_lam, d_ln_lam)
    with torch.no_grad():
        s_gkl, _ = model.normalized_observed_spectra(
            gb, zg, tau_atom=tg, ref_rest_ln_grid=ref_rest
        )
        S = atom_responses(model, system, z, tau, ln_lam, d_ln_lam, ref_rest)
        f = system.fluxes(S, w)
        r = system.residual(f)
        moved = 0
        for n in range(N) if order is None else order:
            n = int(n)
            Ln = system.L[:, n]
            r_minus = r - Ln * f[n, system.row_e]
            # h_e = sum_{rows of e} L[r, n] r_minus[r];  d_e = G_e[n, n]
            h = torch.zeros(system.n_exp, dtype=dt, device=dev).index_add(
                0, system.row_e, Ln * r_minus
            )
            d = system.gdiag[:, n]
            s_n, cand_z, cand_t = _atom_candidates(
                model, gb, n, anchors, dust, (s_gkl, zg, tg), zu, tu, ref_rest
            )
            Sg = torch.einsum("gkl,el->gke", s_n, system.wtrans[:, n])  # (G, K, E)
            Q = torch.einsum("gke,e,gje->gkj", Sg, d, Sg)
            b = -torch.einsum("gke,e->gk", Sg, h)
            wg, qg = batched_nnls_quadratic(Q, b)
            # current value of atom n's conditional objective, for a strict-improvement test
            Sc = S[n]  # (K, E)
            Qc = torch.einsum("ke,e,je->kj", Sc, d, Sc)
            bc = -torch.einsum("ke,e->k", Sc, h)
            qc = w[n] @ Qc @ w[n] - 2.0 * bc @ w[n]
            gi = int(torch.argmin(qg))
            if float(qg[gi]) < float(qc) - 1e-9 * max(1.0, abs(float(qc))):
                z[n] = cand_z[gi]
                tau[n] = cand_t[gi]
                w[n] = wg[gi]
                S[n] = Sg[gi]
                moved += 1
            f[n] = w[n] @ S[n]
            r = r_minus + Ln * f[n, system.row_e]
    return z, tau, w, moved


def marginal_free_fluxes(
    system: WhitenedSystem, rel_tol: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each atom's flux in each exposure with every other atom's flux in that exposure free (profiled).

    Exposure e's chi2 is f^T G_e f - 2 b_e^T f + const with G_e = L_e^T L_e, b_e = L_e^T y_e. Profiling all
    other atoms leaves atom n a quadratic p_ne (f_n - fhat_ne)^2 with fhat_e = G_e^{-1} b_e and profile
    precision p_ne = 1 / [G_e^{-1}]_nn: exactly what the exposure says about atom n alone, however blended.
    Returns (fhat (N, E), p (N, E)). An atom the exposure does not see, or cannot tell from a neighbour, gets
    p = 0. G_e is inverted on its numerical range (eigenvalues above `rel_tol` x the largest): a direction
    outside it is unconstrained, so an atom with weight there has p = 0."""
    N, E = system.n_atoms, system.n_exp
    dt, dev = system.L.dtype, system.L.device
    fhat = torch.zeros((N, E), dtype=dt, device=dev)
    prec = torch.zeros((N, E), dtype=dt, device=dev)
    for e in range(E):
        rows = system.row_e == e
        Le, ye = system.L[rows], system.y[rows]
        G = Le.T @ Le
        b = Le.T @ ye
        ev, U = torch.linalg.eigh(0.5 * (G + G.T))
        top = float(ev.max()) if ev.numel() else 0.0
        if top <= 0.0:
            continue
        ok = ev > rel_tol * top
        Ur, er = U[:, ok], ev[ok]
        fhat[:, e] = Ur @ ((Ur.T @ b) / er)
        var = (Ur * Ur / er).sum(1)  # [G^+]_nn
        null = 1.0 - (Ur * Ur).sum(1)  # weight of e_n outside the range of G
        seen = (null < 1e-6) & (var > 0)
        prec[:, e] = torch.where(
            seen, 1.0 / var.clamp(min=1e-300), torch.zeros_like(var)
        )
    return fhat, prec


def deblended_start(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    anchors: dict[int, float] | None = None,
    dust: dict[int, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Starting (z, tau, w) of every atom from its own deblended fluxes (`marginal_free_fluxes`).

    Each atom takes the exact optimum over the (z, tau) grid x (w >= 0) of sum_e p_ne (f_ne - fhat_ne)^2:
    its likelihood when every neighbour is free in every exposure. No atom depends on the order the others
    were fitted in, so none starts by absorbing a neighbour's light, which a Gauss-Seidel sweep from zero
    does in blends (the first atom of a pair to be visited takes the pair's summed fluxes at the pair's
    blended redshift, and a single-atom move never undoes it)."""
    anchors = anchors or {}
    dust = dust or {}
    dev, dt = system.L.device, system.L.dtype
    N, K = system.n_atoms, model.K
    fhat, prec = marginal_free_fluxes(system)
    zz, tt = np.meshgrid(z_grid, tau_grid, indexing="ij")
    zg = torch.as_tensor(zz.ravel(), dtype=dt, device=dev)
    tg = torch.as_tensor(tt.ravel(), dtype=dt, device=dev)
    tu = torch.as_tensor(np.asarray(tau_grid, np.float64), dtype=dt, device=dev)
    zu = torch.as_tensor(np.asarray(z_grid, np.float64), dtype=dt, device=dev)
    gb = _grid_bandpass(ln_lam, d_ln_lam)
    z = torch.zeros(N, dtype=dt, device=dev)
    tau = torch.zeros(N, dtype=dt, device=dev)
    w = torch.zeros((N, K), dtype=dt, device=dev)
    with torch.no_grad():
        s_gkl, _ = model.normalized_observed_spectra(
            gb, zg, tau_atom=tg, ref_rest_ln_grid=ref_rest
        )
        for n in range(N):
            s_n, cand_z, cand_t = _atom_candidates(
                model, gb, n, anchors, dust, (s_gkl, zg, tg), zu, tu, ref_rest
            )
            Sg = torch.einsum("gkl,el->gke", s_n, system.wtrans[:, n])
            p = prec[n]
            Q = torch.einsum("gke,e,gje->gkj", Sg, p, Sg)
            b = torch.einsum("gke,e->gk", Sg, p * fhat[n])
            wg, qg = batched_nnls_quadratic(Q, b)
            gi = int(torch.argmin(qg))
            z[n], tau[n], w[n] = cand_z[gi], cand_t[gi], wg[gi]
    return z, tau, w


def _fit_state(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    fit: dict[str, Any],
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(f (N, E), r (R,)): every atom's flux in every exposure at `fit`, and the whitened residual."""
    S = atom_responses(model, system, fit["z"], fit["tau"], ln_lam, d_ln_lam, ref_rest)
    f = system.fluxes(S, fit["w"])
    return f, system.residual(f)


def conditional_atom_fit(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    fit: dict[str, Any],
    n: int,
    z_values: np.ndarray,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    tau_grid: np.ndarray,
    include_fit_tau: bool = True,
    spectra: torch.Tensor | None = None,
    state: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, np.ndarray]:
    """Atom n's best (tau, w >= 0) at each redshift of `z_values`, every other atom held at `fit`: the
    change of whitened chi2 against atom n removed, q (Z,), and the (tau (Z,), w (Z, K)) reaching it.

    tau runs over `tau_grid`, plus the atom's fitted tau when `include_fit_tau` (so at the fitted redshift q
    is at most the fit's own). `spectra` ((Z, T, K, L) normalised spectra on `z_values` x `tau_grid`) and
    `state` (`_fit_state`) can be passed when many atoms share them."""
    dev, dt = system.L.device, system.L.dtype
    z_values = np.asarray(z_values, np.float64)
    tau_grid = np.asarray(tau_grid, np.float64)
    Z, T = z_values.size, tau_grid.size
    bp = _grid_bandpass(ln_lam, d_ln_lam)
    zt = torch.as_tensor(z_values, dtype=dt, device=dev)
    with torch.no_grad():
        if spectra is None:
            zz, tt = np.meshgrid(z_values, tau_grid, indexing="ij")
            spectra, _ = model.normalized_observed_spectra(
                bp,
                torch.as_tensor(zz.ravel(), dtype=dt, device=dev),
                tau_atom=torch.as_tensor(tt.ravel(), dtype=dt, device=dev),
                ref_rest_ln_grid=ref_rest,
            )
            spectra = spectra.reshape(Z, T, model.K, -1)
        f, r = (
            state
            if state is not None
            else _fit_state(model, system, fit, ln_lam, d_ln_lam, ref_rest)
        )
        Ln = system.L[:, n]
        r_minus = r - Ln * f[n, system.row_e]
        h = torch.zeros(system.n_exp, dtype=dt, device=dev).index_add(
            0, system.row_e, Ln * r_minus
        )
        Sg = torch.einsum("ztkl,el->ztke", spectra, system.wtrans[:, n])
        taus = np.broadcast_to(tau_grid, (Z, T))
        if include_fit_tau:
            t_own = float(fit["tau"][n])
            s_own, _ = model.normalized_observed_spectra(
                bp, zt, tau_atom=torch.full_like(zt, t_own), ref_rest_ln_grid=ref_rest
            )
            s_own = torch.einsum("zkl,el->zke", s_own, system.wtrans[:, n])
            Sg = torch.cat([Sg, s_own[:, None]], 1)
            taus = np.concatenate([taus, np.full((Z, 1), t_own)], 1)
        Tc = Sg.shape[1]
        Sg = Sg.reshape(Z * Tc, model.K, -1)
        Q = torch.einsum("gke,e,gje->gkj", Sg, system.gdiag[:, n], Sg)
        b = -torch.einsum("gke,e->gk", Sg, h)
        w, qg = batched_nnls_quadratic(Q, b)
        qg = qg.reshape(Z, Tc)
        j = qg.argmin(1)
        ar = torch.arange(Z, device=dev)
        jn = j.cpu().numpy()
        return {
            "q": qg[ar, j].cpu().numpy(),
            "tau": taus[np.arange(Z), jn].copy(),
            "w": w.reshape(Z, Tc, model.K)[ar, j].cpu().numpy(),
        }


def redshift_profiles(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    fit: dict[str, Any],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    z_grid: np.ndarray,
    tau_grid: np.ndarray,
    levels: tuple[float, ...] = (0.025, 0.16, 0.5, 0.84, 0.975),
    include_fit_tau: bool = True,
) -> dict[str, np.ndarray]:
    """Each atom's redshift likelihood given the fit: chi2 over `z_grid` with the atom's own (tau, w >= 0)
    profiled exactly (the grid x NNLS of `grid_sweep`, `conditional_atom_fit`) and every other atom held at
    `fit`.

    `include_fit_tau`: the atom's fitted tau joins `tau_grid` as a candidate, so the profile reaches the fit's
    own chi2 near its redshift (with tau bounded to the grid, `PopulationFitConfig.tau_max`) and the fitted
    redshift lies inside its interval up to the z spacing (A2: 9 of 14 frozen fits fell outside).

    With a flat prior on the grid, p(z) = exp(-dchi2 / 2) / sum. Returns `z_grid`, `dchi2` (N, Z: each row
    minus its minimum) and `quantiles` (N, len(levels)): the points where the posterior CDF (midpoint rule on
    the grid) reaches `levels`. The likelihood is conditional on the neighbours' fluxes, so a blended atom's
    interval is too narrow; the coverage of known redshifts measures how far."""
    dev, dt = system.L.device, system.L.dtype
    z_grid = np.asarray(z_grid, np.float64)
    tau_grid = np.asarray(tau_grid, np.float64)
    Z, T = z_grid.size, tau_grid.size
    zz, tt = np.meshgrid(z_grid, tau_grid, indexing="ij")
    N = system.n_atoms
    dchi2 = np.zeros((N, Z))
    with torch.no_grad():
        spectra, _ = model.normalized_observed_spectra(
            _grid_bandpass(ln_lam, d_ln_lam),
            torch.as_tensor(zz.ravel(), dtype=dt, device=dev),
            tau_atom=torch.as_tensor(tt.ravel(), dtype=dt, device=dev),
            ref_rest_ln_grid=ref_rest,
        )
        spectra = spectra.reshape(Z, T, model.K, -1)
        state = _fit_state(model, system, fit, ln_lam, d_ln_lam, ref_rest)
        for n in range(N):
            q = conditional_atom_fit(
                model,
                system,
                fit,
                n,
                z_grid,
                ln_lam=ln_lam,
                d_ln_lam=d_ln_lam,
                ref_rest=ref_rest,
                tau_grid=tau_grid,
                include_fit_tau=include_fit_tau,
                spectra=spectra,
                state=state,
            )["q"]
            dchi2[n] = q - q.min()
    p = np.exp(-0.5 * dchi2)
    cdf = (np.cumsum(p, 1) - 0.5 * p) / p.sum(1, keepdims=True)
    quant = np.stack(
        [np.array([np.interp(lv, cdf[n], z_grid) for n in range(N)]) for lv in levels],
        1,
    )
    return {
        "z_grid": z_grid,
        "dchi2": dchi2,
        "quantiles": quant,
        "levels": np.array(levels),
    }


# ============================================================================== population fit
@dataclass
class PopulationFitConfig:
    rounds: int = 4
    learn_templates: bool = True
    polish_steps: int = 300
    lr_template: float = 0.02
    lr_atoms: float = 0.01
    roughness: float = (
        1.0  # weight of the log-GP prior, relative to the mean chi2 per whitened row
    )
    gauge: float = 10.0  # weight of the shift-gauge penalty (0 = off)
    z_grid: np.ndarray = field(default_factory=lambda: np.linspace(-0.02, 2.5, 127))
    tau_grid: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.3, 0.7, 1.2]))
    z_bounds: tuple[float, float] = (-0.05, 6.0)
    # upper bound of every atom's attenuation tau in the continuous polish (None: tau >= 0 only). Set it to
    # tau_grid.max() so the polish stays where the grid sweeps and the redshift profiles look: unbounded,
    # tau runs to 3-16 on SPHEREx alone and works as a spare spectral-shape mode (A2, handoff 5.15)
    tau_max: float | None = None
    final_sweep: bool = True
    anchor_warmup: int = (
        2  # with anchors, rounds in which the templates learn from anchored atoms only
    )
    # with anchors and > 0: weight of a shift-gauge penalty registered on the templates as they stand when
    # the warmup ends, i.e. where the anchored atoms put the continuum features. After the warmup every atom
    # shapes the templates; this keeps atoms whose redshift is free from shifting the features again (the
    # template-shift / ln(1+z) near-symmetry of section 5), while the shapes stay free. 0 = off.
    anchor_gauge: float = 0.0
    # where the atoms start when no `init` is given: 'zero' (w = 0, z = tau = 0; the first sweep fits each
    # atom against the others' current fluxes) or 'deblended' (`deblended_start`: every atom from its own
    # deblended fluxes, every neighbour free)
    start: str = "zero"
    seed: int = 0
    verbose: bool = True


def flux_scale(system: WhitenedSystem, S: torch.Tensor) -> torch.Tensor:
    """sigma_n: the change of atom n's total weight (at its current spectral shape, latents mixed equally)
    that moves the whitened chi2 by one, from the diagonal Fisher information sum_e G_e[n, n] S_ne^2."""
    s_ne = S.mean(1)  # (N, E)
    info = (system.gdiag.T * s_ne * s_ne).sum(1)
    return info.clamp(min=1e-300).rsqrt()


def polish(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    z: torch.Tensor,
    tau: torch.Tensor,
    w: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
    cfg: PopulationFitConfig,
    learn_templates: bool,
    gauge: ShiftGauge | None,
    anchors: dict[int, float] | None = None,
    anchors_only: bool = False,
    dust: dict[int, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Joint continuous descent on (templates, z, tau, w) of the exact whitened chi2 plus priors.

    Projected Adam: after every step z is put back in `cfg.z_bounds`, tau in [0, `cfg.tau_max`] and w >= 0,
    so an atom on a bound keeps a useful gradient and an atom at zero weight can come back. Weights move in units of
    max(current total weight, Fisher 1-sigma flux) per atom (`flux_scale`), so steps are relative for bright
    atoms and a fraction of a sigma for faint or empty ones.

    `anchors_only`: the templates take gradient from the anchored atoms only; the other atoms still fit their
    own (z, tau, w) and still enter every blend, but see the templates as constants (a copy synchronised
    with the live templates before each step). This keeps atoms whose redshift is unknown (and possibly
    wrong) from shaping the templates around their wrong redshifts."""
    import copy

    anchors = anchors or {}
    dev = z.device
    lo, hi = cfg.z_bounds
    fixed = torch.zeros_like(z, dtype=torch.bool)
    for n in anchors:
        fixed[n] = True
    z0 = z.clone()
    z0[fixed] = torch.as_tensor(
        [float(anchors[int(n)]) for n in torch.nonzero(fixed).flatten()],
        dtype=z.dtype,
        device=dev,
    )
    # known dust depths, held like the known redshifts
    dust = dust or {}
    fixed_tau = torch.zeros_like(fixed)
    for n in dust:
        fixed_tau[n] = True
    tau = tau.clone()
    for n, t in dust.items():
        tau[n] = float(t)
    with torch.no_grad():
        S0 = atom_responses(model, system, z0, tau, ln_lam, d_ln_lam, ref_rest)
        scale = torch.maximum(w.sum(1), flux_scale(system, S0))[:, None]
    zp = torch.nn.Parameter(z0.clamp(lo, hi))
    tp = torch.nn.Parameter(tau.clone().clamp(min=0.0, max=cfg.tau_max))
    with torch.no_grad():
        tp[fixed_tau] = tau[fixed_tau]  # known dust is held even beyond tau_max
    wp = torch.nn.Parameter((w / scale).clamp(min=0.0))
    groups: list[dict[str, Any]] = [{"params": [zp, tp, wp], "lr": cfg.lr_atoms}]
    learn = learn_templates and isinstance(model, LearnedRestFrameSpectra)
    if learn:
        groups.append({"params": model.template_parameters(), "lr": cfg.lr_template})
    opt = torch.optim.Adam(groups)
    split = learn and anchors_only and bool(fixed.any()) and not bool(fixed.all())
    if split:
        idx_a = torch.nonzero(fixed).flatten()
        idx_f = torch.nonzero(~fixed).flatten()
        inv = torch.argsort(torch.cat([idx_a, idx_f]))
        frozen = copy.deepcopy(model).requires_grad_(False)
    n_rows = float(system.L.shape[0])
    rec: dict[str, float] = {}
    # cosine decay to a tenth of each group's rate: Adam at a fixed rate keeps oscillating about the minimum
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda k: 0.1 + 0.45 * (1.0 + math.cos(math.pi * k / max(cfg.polish_steps, 1))),
    )

    def responses() -> torch.Tensor:
        if not split:
            return atom_responses(model, system, zp, tp, ln_lam, d_ln_lam, ref_rest)
        with torch.no_grad():
            for pf, pm in zip(frozen.parameters(), model.parameters()):
                pf.copy_(pm)
        S_a = atom_responses(model, system, zp, tp, ln_lam, d_ln_lam, ref_rest, idx_a)
        S_f = atom_responses(frozen, system, zp, tp, ln_lam, d_ln_lam, ref_rest, idx_f)
        return torch.cat([S_a, S_f])[inv]

    def objective() -> tuple[torch.Tensor, torch.Tensor]:
        f = system.fluxes(responses(), wp * scale)
        chi2 = (system.residual(f) ** 2).sum()
        loss = chi2 / n_rows
        if learn:
            loss = loss + cfg.roughness * model.roughness()
            if gauge is not None and cfg.gauge > 0:
                loss = loss + cfg.gauge * gauge.penalty(model)
        return loss, chi2

    # keep the best state seen: the descent is not monotone, and returning a worse state than the one it
    # started from would undo the grid sweep before it
    best: dict[str, Any] = {"loss": math.inf}

    def snapshot(loss: float) -> None:
        if loss < best["loss"]:
            best["loss"] = loss
            best["atoms"] = (
                zp.detach().clone(),
                tp.detach().clone(),
                wp.detach().clone(),
            )
            best["model"] = (
                {k: v.detach().clone() for k, v in model.state_dict().items()}
                if learn
                else None
            )

    for step in range(cfg.polish_steps):
        opt.zero_grad()
        loss, chi2 = objective()
        snapshot(float(loss.detach()))
        loss.backward()
        if fixed.any():
            zp.grad[fixed] = 0.0
        if fixed_tau.any():
            tp.grad[fixed_tau] = 0.0
        opt.step()
        sched.step()
        with torch.no_grad():  # projection onto the feasible set
            zp.clamp_(lo, hi)
            zp[fixed] = z0[fixed]
            tp.clamp_(min=0.0, max=cfg.tau_max)
            tp[fixed_tau] = tau[fixed_tau]
            wp.clamp_(min=0.0)
        if step == 0:
            rec["chi2_start"] = float(chi2.detach())
            rec["objective_start"] = float(loss.detach())
    with torch.no_grad():
        snapshot(float(objective()[0]))
        zb, tb, wb = best["atoms"]
        zp.copy_(zb)
        tp.copy_(tb)
        wp.copy_(wb)
        if best["model"] is not None:
            model.load_state_dict(best["model"])
        loss_end, chi2_end = objective()
        rec["objective_end"] = float(loss_end)
        rec["chi2_end"] = float(chi2_end)
        rec["objective_best"] = best["loss"]
    return (
        zp.detach().clone(),
        tp.detach().clone(),
        (wp * scale).detach().clone(),
        rec,
    )


def system_chi2(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    z: torch.Tensor,
    tau: torch.Tensor,
    w: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> torch.Tensor:
    """Per-exposure whitened chi2 (up to each exposure's constant) of the given fit."""
    with torch.no_grad():
        S = atom_responses(model, system, z, tau, ln_lam, d_ln_lam, ref_rest)
        return system.per_exposure_loss(system.fluxes(S, w))


def refit_weights(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    z: torch.Tensor,
    tau: torch.Tensor,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None,
) -> torch.Tensor:
    """Exact joint NNLS of all w_nk >= 0 given (templates, z, tau) (scipy; one call)."""
    from scipy.optimize import nnls

    with torch.no_grad():
        S = atom_responses(
            model, system, z, tau, ln_lam, d_ln_lam, ref_rest
        )  # (N, K, E)
        N, K, _ = S.shape
        A = system.L[:, :, None] * S[:, :, system.row_e].permute(2, 0, 1)  # (R, N, K)
        A_np = A.reshape(A.shape[0], N * K).cpu().numpy()
        wv, _ = nnls(A_np, system.y.cpu().numpy(), maxiter=50 * N * K)
    return torch.as_tensor(wv.reshape(N, K), dtype=z.dtype, device=z.device)


def fit_population(
    model: RestFrameSpectralModel,
    system: WhitenedSystem,
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None = None,
    cfg: PopulationFitConfig | None = None,
    anchors: dict[int, float] | None = None,
    init: dict[str, torch.Tensor] | None = None,
    dust: dict[int, float] | None = None,
    log=print,
) -> dict[str, Any]:
    """Fit (z_n, tau_n, w_nk) of every atom, and the templates when `cfg.learn_templates` and the model is
    learnable, on the exact likelihood of `system`. Same algorithm with frozen templates is the baseline.

    `anchors` hold known redshifts and `dust` known dust depths (`polish`, `grid_sweep`)."""
    cfg = cfg or PopulationFitConfig()
    dev, dt = system.L.device, system.L.dtype
    N, K = system.n_atoms, model.K
    if init is None and cfg.start == "deblended":
        z, tau, w = deblended_start(
            model,
            system,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
            z_grid=cfg.z_grid,
            tau_grid=cfg.tau_grid,
            anchors=anchors,
            dust=dust,
        )
        if cfg.verbose:
            c0 = system_chi2(
                model,
                system,
                z,
                tau,
                w,
                ln_lam=ln_lam,
                d_ln_lam=d_ln_lam,
                ref_rest=ref_rest,
            )
            log(f"[population] deblended start: chi2 {float(c0.sum()):.6g}")
    elif init is None:
        if cfg.start != "zero":
            raise ValueError(f"start must be 'zero' or 'deblended', not {cfg.start!r}")
        z = torch.zeros(N, dtype=dt, device=dev)
        tau = torch.zeros(N, dtype=dt, device=dev)
        w = torch.zeros((N, K), dtype=dt, device=dev)
    else:
        z, tau, w = (init[k].to(dev, dt).clone() for k in ("z", "tau", "w"))
    learn = cfg.learn_templates and isinstance(model, LearnedRestFrameSpectra)
    gauge = ShiftGauge.from_model(model) if (learn and cfg.gauge > 0) else None
    anchor_gauge: ShiftGauge | None = None
    rng = np.random.default_rng(cfg.seed)
    hist: list[dict[str, Any]] = []
    for rd in range(cfg.rounds):
        order = rng.permutation(N)
        z, tau, w, moved = grid_sweep(
            model,
            system,
            z,
            tau,
            w,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
            z_grid=cfg.z_grid,
            tau_grid=cfg.tau_grid,
            anchors=anchors,
            order=order,
            dust=dust,
        )
        chi_sweep = float(
            system_chi2(
                model,
                system,
                z,
                tau,
                w,
                ln_lam=ln_lam,
                d_ln_lam=d_ln_lam,
                ref_rest=ref_rest,
            ).sum()
        )
        warm = bool(anchors) and rd < cfg.anchor_warmup
        if (
            learn
            and anchors
            and not warm
            and cfg.anchor_gauge > 0
            and anchor_gauge is None
        ):
            # the anchors have registered the features: hold them there from now on
            anchor_gauge = ShiftGauge.from_model(model)
        round_gauge, round_cfg = gauge, cfg
        if anchor_gauge is not None:
            round_gauge = anchor_gauge
            round_cfg = dataclasses.replace(cfg, gauge=cfg.anchor_gauge)
        z, tau, w, prec = polish(
            model,
            system,
            z,
            tau,
            w,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
            cfg=round_cfg,
            learn_templates=learn,
            gauge=round_gauge,
            anchors=anchors,
            anchors_only=warm,
            dust=dust,
        )
        h = {"round": rd, "moved": moved, "chi2_after_sweep": chi_sweep, **prec}
        if learn:
            with torch.no_grad():
                h["roughness"] = float(model.roughness())
            if round_gauge is not None:
                h["shift_equivalent_ln"] = [
                    float(v) for v in round_gauge.shift_equivalent(model)
                ]
        hist.append(h)
        if cfg.verbose:
            log(
                f"[population] round {rd}: moved {moved}/{N}, chi2 sweep {chi_sweep:.6g} -> polish {prec['chi2_end']:.6g}"
            )
    if cfg.final_sweep:
        # Templates frozen: settle every atom on them (discrete then continuous) for the record
        z, tau, w, moved = grid_sweep(
            model,
            system,
            z,
            tau,
            w,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
            z_grid=cfg.z_grid,
            tau_grid=cfg.tau_grid,
            anchors=anchors,
            order=rng.permutation(N),
            dust=dust,
        )
        z, tau, w, prec = polish(
            model,
            system,
            z,
            tau,
            w,
            ln_lam=ln_lam,
            d_ln_lam=d_ln_lam,
            ref_rest=ref_rest,
            cfg=cfg,
            learn_templates=False,
            gauge=None,
            anchors=anchors,
            dust=dust,
        )
        hist.append({"round": "final", "moved": moved, **prec})
    chi_e = system_chi2(
        model, system, z, tau, w, ln_lam=ln_lam, d_ln_lam=d_ln_lam, ref_rest=ref_rest
    )
    return {
        "z": z,
        "tau": tau,
        "w": w,
        "chi2_train_total": float(chi_e.sum()),
        "history": hist,
        "learned": learn,
    }


def cross_fit_anchored(
    make_model,
    system: WhitenedSystem,
    known_z: dict[int, float],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None = None,
    cfg: PopulationFitConfig | None = None,
    n_folds: int = 2,
    seed: int = 0,
    folds: Iterable[int] | None = None,
    cache: Any = None,
    known_tau: dict[int, float] | None = None,
    log=print,
) -> dict[str, Any]:
    """Fix the shift gauge with known redshifts, scored honestly by cross-fitting.

    The atoms with a known redshift are split into `n_folds` folds. Fit f learns the templates with the known
    redshifts of every other fold held fixed (anchors) and reports the redshifts of fold f, which it never saw.
    Atoms without a known redshift take the median over the fits. `make_model()` returns a fresh model.

    `folds` limits which fits are run (default all); `cache`, if given, has `load(f, model) -> fit | None`
    (restoring the model in place) and `save(f, model, fit)`, so fits can run in separate processes and be
    combined later. Fits neither run nor cached are left out: their scored atoms stay NaN, `fits` holds the
    others and `folds_done` names them. `known_tau` (optional) holds known dust depths, applied to the same
    anchored atoms as their redshifts.
    """
    cfg = cfg or PopulationFitConfig()
    idx = np.array(sorted(known_z), dtype=np.int64)
    rng = np.random.default_rng(seed)
    fold_of = {
        int(i): int(f)
        for i, f in zip(rng.permutation(idx), itertools.cycle(range(n_folds)))
    }
    N = system.n_atoms
    z_out = torch.full((N,), float("nan"), dtype=system.L.dtype, device=system.L.device)
    run = set(range(n_folds)) if folds is None else {int(f) for f in folds}
    fits, done = [], []
    for f in range(n_folds):
        anchors = {i: float(known_z[i]) for i in idx.tolist() if fold_of[int(i)] != f}
        model = make_model()
        fit = cache.load(f, model) if cache is not None else None
        if fit is not None:
            log(f"[cross-fit] fold {f}: from cache")
        elif f in run:
            log(
                f"[cross-fit] fold {f}: {len(anchors)} anchors, {sum(1 for v in fold_of.values() if v == f)} scored"
            )
            fit = fit_population(
                model,
                system,
                ln_lam=ln_lam,
                d_ln_lam=d_ln_lam,
                ref_rest=ref_rest,
                cfg=cfg,
                anchors=anchors,
                dust={i: float(known_tau[i]) for i in anchors if i in known_tau}
                if known_tau
                else None,
                log=log,
            )
            if cache is not None:
                cache.save(f, model, fit)
        else:
            continue
        fit["model"] = model
        fit["anchors"] = anchors
        fits.append(fit)
        done.append(f)
        for i, ff in fold_of.items():
            if ff == f:
                z_out[i] = fit["z"][i]
    unknown = torch.ones(N, dtype=torch.bool, device=z_out.device)
    unknown[torch.as_tensor(idx, device=z_out.device, dtype=torch.long)] = False
    if unknown.any() and fits:
        z_out[unknown] = torch.stack([ft["z"] for ft in fits]).median(0).values[unknown]
    return {"z": z_out, "fold_of": fold_of, "fits": fits, "folds_done": done}


def sub_system(system: WhitenedSystem, keep: np.ndarray) -> WhitenedSystem:
    """The exposures `keep` ((E,) bool) of a system, rows and exposure indices renumbered."""
    keep_t = torch.as_tensor(np.asarray(keep, dtype=bool), device=system.L.device)
    new_index = torch.cumsum(keep_t.long(), 0) - 1
    rows = keep_t[system.row_e]
    idx = keep_t.nonzero().squeeze(1).tolist()
    return WhitenedSystem(
        L=system.L[rows],
        y=system.y[rows],
        row_e=new_index[system.row_e[rows]],
        wtrans=system.wtrans[keep_t],
        gdiag=system.gdiag[keep_t],
        names=[system.names[i] for i in idx],
        kinds=[system.kinds[i] for i in idx],
        const=system.const[keep_t],
        var_scale=None if system.var_scale is None else system.var_scale[keep_t],
    )


def select_roughness(
    make_model,
    system: WhitenedSystem,
    grid: list[float],
    *,
    ln_lam: torch.Tensor,
    d_ln_lam: torch.Tensor,
    ref_rest: torch.Tensor | None = None,
    cfg: PopulationFitConfig | None = None,
    n_folds: int = 2,
    seed: int = 0,
    log=print,
) -> tuple[float, list[dict[str, Any]]]:
    """Smoothness weight of the learned templates by K-fold cross-validation over the SPHEREx-like exposures.

    The non-broadband exposures of `system` are split into `n_folds` folds; for each weight in `grid` and each
    fold, a fresh model (`make_model()`) learns its templates and every atom's (z, tau, w) on all broadband
    exposures and the other folds, and is scored by the whitened chi2 of the held fold (the same atoms seen
    through new bandpasses: what the held-out SPHEREx score measures). Returns the weight with the lowest
    total held chi2 and the table. The broadband data stay in every fit: a band missing from training is what
    the unseen-F200W score tests, not this."""
    import dataclasses

    cfg = cfg or PopulationFitConfig()
    other = np.array([k != "broadband" for k in system.kinds])
    idx = np.flatnonzero(other)
    rng = np.random.default_rng(seed)
    fold = np.full(system.n_exp, -1)
    fold[rng.permutation(idx)] = np.arange(idx.size) % n_folds
    table = []
    for r in grid:
        held_chi2 = 0.0
        rows = 0
        for k in range(n_folds):
            tr = sub_system(system, fold != k)
            ho = sub_system(system, fold == k)
            model = make_model()
            fit = fit_population(
                model,
                tr,
                ln_lam=ln_lam,
                d_ln_lam=d_ln_lam,
                ref_rest=ref_rest,
                cfg=dataclasses.replace(cfg, roughness=float(r)),
                log=log,
            )
            c = system_chi2(
                model,
                ho,
                fit["z"],
                fit["tau"],
                fit["w"],
                ln_lam=ln_lam,
                d_ln_lam=d_ln_lam,
                ref_rest=ref_rest,
            )
            held_chi2 += float(c.sum())
            rows += int(ho.L.shape[0])
        table.append({"roughness": float(r), "held_chi2": held_chi2, "held_rows": rows})
        log(f"[roughness-cv] {r:g}: held chi2 {held_chi2:.6g} on {rows} rows")
    best = min(table, key=lambda t: t["held_chi2"])["roughness"]
    return best, table
