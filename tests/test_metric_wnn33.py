import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from alfa_connectome.metric import aggregate_wp, block_wp, weighted_pearson, wp_by_sequence, wp_loss_torch

ROOT = Path(__file__).resolve().parents[1]


def _official():
    spec = importlib.util.spec_from_file_location("utils_wnn33_metric_test", ROOT / "data/reference/utils_wnn33.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _block(seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(20_000, 2)).astype(np.float32)
    p = (y + rng.normal(scale=0.4, size=y.shape)).astype(np.float32)
    mask = np.zeros(20_000, dtype=bool)
    mask[99:] = rng.random(19_901) < 0.2
    mask[100] = mask[101] = True
    y[100, 0], y[101, 0] = 1.0, -1.0
    y[100, 1], y[101, 1] = 1.0, -1.0
    return y, p, mask


def test_weighted_pearson_matches_official_random_and_edges():
    official = _official()
    for seed in range(5):
        y, p, mask = _block(seed)
        np.testing.assert_allclose(weighted_pearson(y[mask, 0], p[mask, 0]), official.weighted_pearson(y[mask, 0], p[mask, 0]), atol=1e-12)
        accumulator = official.BlockAccumulator()
        accumulator.add(y, p, mask)
        np.testing.assert_allclose(block_wp(y, p, mask), accumulator.result()["weighted_pearson"], atol=1e-12)


def test_block_and_aggregation_match_official_accumulator():
    official = _official()
    acc = official.BlockAccumulator()
    ours = []
    for seed in range(5):
        y, p, mask = _block(seed + 10)
        acc.add(y, p, mask)
        ours.append(block_wp(y, p, mask))
    ref = acc.result()
    assert aggregate_wp(ours) == pytest.approx(ref["weighted_pearson"], abs=1e-12)
    P = np.stack([_block(i + 10)[1] for i in range(5)])
    Y = np.stack([_block(i + 10)[0] for i in range(5)])
    M = np.stack([_block(i + 10)[2] for i in range(5)])
    np.testing.assert_allclose(wp_by_sequence(P, Y, M), np.asarray(ours), atol=1e-12)


def test_metric_edge_cases_and_validation():
    y = np.zeros(20_000, dtype=np.float32)
    p = np.ones_like(y)
    assert weighted_pearson(y, p) == 0.0
    by = np.zeros((20_000, 2), dtype=np.float32)
    bp = np.zeros_like(by)
    mask = np.zeros(20_000, dtype=bool); mask[100:] = True
    assert block_wp(by, bp, mask) is None
    y, _, mask = _block(99)
    assert block_wp(y, np.full_like(y, 3.0), mask) == 0.0
    with pytest.raises(ValueError, match="warm-up"):
        bad = mask.copy(); bad[0] = True
        block_wp(y, np.zeros_like(y), bad)
    with pytest.raises(ValueError, match="nonfinite"):
        bad_p = np.zeros_like(y); bad_p[100, 0] = np.nan
        block_wp(y, bad_p, mask)


def test_torch_wp_is_differentiable_and_constant_prediction_scores_zero():
    y, _, mask = _block(7)
    pred = torch.zeros((1, 20_000, 2), dtype=torch.float32, requires_grad=True)
    score = wp_loss_torch(pred, torch.from_numpy(y[None]), torch.from_numpy(mask[None]))
    assert torch.isfinite(score)
    assert float(score) == pytest.approx(0.0, abs=1e-7)
    score.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
