"""The native template learner is independent of the calibration chunking."""

import numpy as np
import pytest
import torch

from torchsky.map.operators.background import (
    learn_background_templates,
    split_background_gain,
)


def _projector(templates):
    basis = templates.flatten(0, -2)
    return basis @ basis.mT


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_streamed_residual_modes_match_independent_subtraction_and_svd(dtype):
    rng = np.random.default_rng(212)
    pixels = rng.normal(size=(37, 2, 4, 5))
    pixels += rng.uniform(20, 300, size=(37, 2, 1, 1))
    sources = rng.random((9, 2, 4, 5))
    pixels += sources[rng.integers(len(sources), size=len(pixels))] * rng.uniform(
        0, 90, size=(37, 1, 1, 1)
    )
    # Make variation between batch means essential to the measured covariance.
    pixels[:7] += 6 * sources[5]
    values = torch.tensor(pixels, dtype=dtype)
    kwargs = dict(
        rank=4,
        source_bank=torch.tensor(sources, dtype=dtype),
        max_peaks=3,
        min_projection=1.7,
    )
    result = learn_background_templates(iter(values.split([1, 6, 18, 1, 11])), **kwargs)
    assert result.shape == (2, 4, 5, 4) and result.dtype == dtype
    torch.testing.assert_close(
        result.mean(dim=(1, 2)), result.new_zeros(2, 4), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        _projector(result),
        _projector(learn_background_templates(values, **kwargs)),
        atol=1e-5,
        rtol=1e-4,
    )

    bank = (sources - sources.mean((2, 3), keepdims=True)).reshape(len(sources), -1)
    residual = (pixels - pixels.mean((2, 3), keepdims=True)).reshape(len(pixels), -1)
    for row in residual:
        for _ in range(3):
            scores = bank @ row / np.linalg.norm(bank, axis=1)
            if scores.max() <= 1.7:
                break
            p = bank[scores.argmax()]
            row -= p * (p @ row) / (p @ p)
    _, _, vt = np.linalg.svd(residual - residual.mean(0), full_matrices=False)
    np.testing.assert_allclose(
        _projector(result),
        vt[:4].T @ vt[:4],
        atol=2e-5 if dtype == torch.float32 else 1e-11,
    )


def test_residual_modes_ignore_visit_offsets_and_propagate_gradient():
    residual = torch.randn(
        (9, 1, 2, 3), generator=torch.Generator().manual_seed(138), dtype=torch.float64
    )
    offsets = torch.arange(9, dtype=torch.float64)[:, None, None, None]

    def estimate(x):
        return _projector(learn_background_templates(x.split(3), rank=2))

    torch.testing.assert_close(estimate(residual), estimate(residual + offsets))
    assert torch.autograd.gradcheck(
        estimate, (residual.requires_grad_(),), fast_mode=True
    )


def test_residual_modes_reject_invalid_calibration_and_unsupported_rank():
    values = torch.ones((10, 2, 3, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="rank-deficient"):
        learn_background_templates(values, rank=2)
    for patches in (
        [],
        values[:1],
        values[0],
        values * torch.nan,
        values.long(),
        [values, values.float()],
        [values, values[:, :1]],
    ):
        with pytest.raises(ValueError):
            learn_background_templates(patches, rank=1)
    for kwargs in (
        dict(rank=0),
        dict(rank=True),
        dict(rank=1, max_peaks=1),
        dict(rank=1, source_bank=values),
        dict(rank=1, min_projection=-1.0),
        dict(rank=1, max_peaks=1, source_bank=values),
        dict(rank=1, max_peaks=1, source_bank=values * torch.nan),
    ):
        with pytest.raises(ValueError):
            learn_background_templates(values, **kwargs)


def test_projection_cut_keeps_a_subthreshold_pattern():
    stack = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)[:, None, None, None]
    bank = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]], dtype=torch.float64)
    x = stack * bank
    result = learn_background_templates(
        x, rank=1, source_bank=bank, max_peaks=2, min_projection=3.0
    )
    torch.testing.assert_close(
        _projector(result), _projector(learn_background_templates(x, rank=1))
    )
    with pytest.raises(ValueError, match="rank-deficient"):
        learn_background_templates(x, rank=1, source_bank=bank, max_peaks=1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_split_gain_matches_bidirectional_least_squares(dtype):
    a = torch.tensor([[1.0, -4, 2, float("nan")]], dtype=dtype)
    b = torch.tensor([[3.0, -1, 1, float("inf")]], dtype=dtype)
    w = torch.tensor([[2.0, 1, 3, 0]], dtype=dtype)
    x = np.array([1, -4, 2, 3, -1, 1])
    y = np.roll(x, 3)
    root = np.sqrt([2, 1, 3, 2, 1, 3])
    expected = np.linalg.lstsq((x * root)[:, None], y * root, rcond=None)[0][0]
    for factor in (1.0, 1e25, 1e-25):
        g = split_background_gain(a * factor, b * factor, w * factor)
        assert g.item() == pytest.approx(expected)
    assert split_background_gain(b, a, w, averaged=True).item() == pytest.approx(
        2 * expected / (1 + expected)
    )


def test_split_gain_support_limits_and_gradients():
    a = torch.tensor(
        [[1.0, 2.0], [2.0, 4.0], [0.0, 0.0], [1.0, 3.0]], dtype=torch.float64
    )
    b = a.clone()
    b[1] *= -1
    w = torch.ones_like(a)
    w[-1] = 0
    torch.testing.assert_close(
        split_background_gain(a, b, w), a.new_tensor([1, 0, 0, 0])
    )
    x = a[0].clone().requires_grad_()
    assert torch.autograd.gradcheck(split_background_gain, (x, b[3], w[0]))
    for invalid in (w - 1, w * torch.nan):
        with pytest.raises(ValueError, match="weights"):
            split_background_gain(a, b, invalid)
    with pytest.raises(ValueError, match="matching"):
        split_background_gain(a, b[0], w)
    with pytest.raises(ValueError, match="nonfinite"):
        split_background_gain(a * torch.nan, b, w)
