"""How the light of a source is spread on the sky: a point, a galaxy, or a sum of both.

Experimental: names, signatures and behaviour may change or disappear without a
deprecation period. Nothing here is re-exported from a stable namespace.

A shape is a sum of Gaussians about one place. A blur, a turn or a stretch acts on each
of them exactly, so a galaxy needs no fine pixels at its centre and no cut at its edge.

A Sersic profile of index :math:`n \\ge 1/2` is such a sum, and all its weights are
positive. In the squared radius it is the Laplace transform of a one-sided stable law
(Pollard 1946, doi 10.1090/S0002-9904-1946-08672-3), whose density is one integral over
an angle (Kanter 1975, doi 10.1214/aop/1176996309):

.. math:: e^{-b r^{1/n}} = \\int p_n(\\lambda) \\, e^{-\\lambda r^2} \\, d\\lambda .

Twenty Gaussians hold it to 0.4% of the light at every spatial frequency for indexes from
1/2 to 8, and to 0.05% from 0.85 to 4.

**Promotion needs**: shapes that are fitted and not only given, and the profiles of
:mod:`torchsky.scene` and :mod:`torchsky.catalogs` drawn from the same sums.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..device import _to, _work_device
from ..scene._profiles import _legendre, sersic_b

__all__ = ["Shapes"]

# The grid of sizes: how many Gaussians, how far it goes to both sides in units of the width
# of the stable law, and how fast it widens to the narrow side, where the law has a long
# tail for indexes near 1/2.
_SIZES, _FAR, _STRETCH = 20, 6.0, 0.15
# Nodes of the integral over the angle.
_ANGLES = 64


@dataclass(frozen=True, eq=False)
class Shapes:
    """The shapes of ``N`` sources, each a sum of ``G`` Gaussians about its place.

    Args:
        share: ``(N, G)``, the part of the light in each Gaussian. A row sums to one.
        spread: ``(N, G, 2, 2)``, the covariance of each in arcsec^2, to the east and to
            the north. Zero is a point.
    """

    share: Tensor
    spread: Tensor

    def __post_init__(self) -> None:
        if self.share.ndim != 2 or self.spread.shape != (*self.share.shape, 2, 2):
            raise ValueError("share must have shape (N, G), and spread (N, G, 2, 2)")
        if not all(bool(torch.isfinite(p).all()) for p in (self.share, self.spread)):
            raise ValueError("shapes must be finite")

    def __len__(self) -> int:
        return len(self.share)

    @classmethod
    def sersic(
        cls,
        radius_arcsec: Tensor,
        index: Tensor | float = 1.0,
        ratio: Tensor | float = 1.0,
        angle_deg: Tensor | float = 0.0,
    ) -> Shapes:
        """Galaxies whose light falls as ``exp(-b (r / radius)**(1 / index))``.

        Args:
            radius_arcsec: ``(N,)`` radius that holds half of the light, along the major
                axis. Zero is a point, so one list can have stars and galaxies.
            index: 1/2 is a Gaussian, 1 the disk of a galaxy, 4 the profile of de
                Vaucouleurs. One number for all, or ``(N,)``.
            ratio: the minor axis over the major one, above 0 and up to 1.
            angle_deg: of the major axis, from north to east.
        """
        radius = torch.as_tensor(radius_arcsec).reshape(-1)
        radius = _to(radius, _work_device(radius), torch.float64)
        index, ratio, angle = (
            _to(torch.as_tensor(p), radius.device, torch.float64).expand_as(radius)
            for p in (index, ratio, angle_deg)
        )
        if not bool(((index >= 0.5) & (index <= 8)).all()):
            raise ValueError("the index of a Sersic profile must be from 0.5 to 8")
        if not bool(((ratio > 0) & (ratio <= 1)).all()):
            raise ValueError("the ratio of the axes must be above 0 and up to 1")
        if not bool((radius >= 0).all()):
            raise ValueError("a radius must not be negative")
        share, variance = _gaussians(index)
        turn = torch.deg2rad(angle)
        # the axes, to the east and to the north
        major = torch.stack([turn.sin(), turn.cos()], -1)
        minor = torch.stack([turn.cos(), -turn.sin()], -1) * ratio[:, None]
        axes = torch.stack([major, minor], -1)
        ellipse = axes @ axes.mT
        size = (variance * radius[:, None] ** 2)[..., None, None]
        return cls(share, size * ellipse[:, None])


def _gaussians(index: Tensor) -> tuple[Tensor, Tensor]:
    """The shares ``(N, G)`` of round Gaussians that make up Sersic profiles, and their
    variances along an axis, in units of the squared half-light radius."""
    n = index.clamp(min=0.5 + 1e-4)  # at 1/2 the law is one point
    a = 1 / (2 * n)
    q = a / (1 - a)
    # of the logarithm of a variable of the stable law, where most of the light is
    middle, width = -torch.log(2 * n) / q, 1 / (q * torch.sqrt(2 * n))
    step = torch.linspace(-_FAR, _FAR, _SIZES, dtype=n.dtype, device=n.device)
    away = torch.expm1(-_STRETCH * step) / _STRETCH
    x = middle[:, None] + width[:, None] * away
    nodes, weights = (
        torch.tensor(p, dtype=n.dtype, device=n.device) for p in _legendre(_ANGLES)
    )
    phi, a, q = math.pi * nodes, a[:, None], q[:, None]
    top, side, bottom = (torch.log(torch.sin(k * phi)) for k in (a, 1 - a, 1.0))
    u = ((top - bottom) / (1 - a) + side - top)[:, None] - (q * x)[..., None]
    density = torch.logsumexp(u - torch.exp(u) + torch.log(weights), -1)
    rate = (torch.log(sersic_b(n)) / a[:, 0])[:, None] + x
    # a Gaussian exp(-rate r^2) holds light in proportion to 1 / rate
    share = torch.softmax(density - rate - _STRETCH * step, 1)
    return share, torch.exp(-rate) / 2
