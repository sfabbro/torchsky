"""The banded spectral operator on a BOSS-sized batch.

Eight 4,600-pixel coadds (``dloglam = 1e-4``, WDISP 1.0 → 1.9 px) on a
47,217-coefficient, 20 km/s knot vector. Its wall times are gated in
``test_perf_gate.py``.
Pure torch: this file runs under ``TORCHSKY_DISABLE_CPP=1``.
"""

from __future__ import annotations

import math

import pytest
import torch

from torchsky.redshift import C_KM_S
from torchsky.spectral_operator import (
    BandOperator,
    band_width_bound,
    knot_vector,
    native_operator,
    pixel_response,
)

pytestmark = pytest.mark.needs_float64

F64 = torch.float64
DU_PIX = 1.0e-4 * math.log(10.0)
N_SPECTRA, N_PIXELS, N_COEFFICIENTS = 8, 4600, 47_217


@pytest.fixture(scope="module")
def boss_batch() -> tuple[BandOperator, torch.Tensor]:
    u_min = math.log(1000.0)
    u_max = u_min + (N_COEFFICIENTS - 3) * 20.0 / C_KM_S
    knots = knot_vector([(1000.0, math.exp(u_max), 20.0)], u_min=u_min, u_max=u_max)
    assert knots.numel() - 4 == N_COEFFICIENTS
    edges = math.log(3600.0) + torch.arange(N_PIXELS + 1, dtype=F64) * DU_PIX
    wdisp = torch.linspace(1.0, 1.9, N_PIXELS, dtype=F64)
    response = pixel_response(
        edges.expand(N_SPECTRA, -1), (wdisp * DU_PIX).expand(N_SPECTRA, -1)
    )
    zeta = torch.log1p(torch.linspace(0.0, 2.0, N_SPECTRA, dtype=F64))
    band = native_operator(knots, response, zeta, layout="band")
    bound = band_width_bound(knots, response, zeta_total=zeta)
    assert bool((band.width.long().reshape(bound.shape) <= bound).all())
    return band.to(dtype=torch.float32), bound


def test_band_memory_is_four_bytes_per_column(boss_batch) -> None:
    band, bound = boss_batch
    n_rows, width = band.values.shape
    assert n_rows == N_SPECTRA * N_PIXELS and width == int(bound.max())
    assert band.nbytes <= n_rows * (4 * width + 8)
    assert band.strictly_increasing.all()
