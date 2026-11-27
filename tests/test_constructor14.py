import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from alfa_connectome.metric import (
    GlobalWPAccumulator,
    global_weighted_pearson,
    global_wp,
    global_wp_from_moments,
    sequence_moments,
)


ROOT = Path(__file__).resolve().parents[1]


def _official():
    spec = importlib.util.spec_from_file_location(
        "utils_wnn33_constructor14", ROOT / "data/raw/wnn33/wnn_connectome_starterpack/utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sample(seed=14):
    rng = np.random.default_rng(seed)
    target = rng.normal(size=(4, 20_000, 2)).astype(np.float32)
    pred = (0.7 * target + rng.normal(scale=0.8, size=target.shape)).astype(np.float32)
    mask = np.zeros((4, 20_000), dtype=bool)
    mask[:, 99:] = rng.random((4, 19_901)) < 0.12
    mask[0] = False  # una secuencia vacía debe poder fusionarse sin elegibilidad v1
    mask[1, 99] = mask[1, 100] = True
    mask[2, 101] = True
    target[1, 99, 0] = 0.0
    target[1, 100, 0] = 7.0
    target[2, 101, 1] = -7.0
    pred[3, 150, 0] = 7.0
    pred[3, 151, 1] = -7.0
    return pred, target, mask


def test_global_metric_matches_pack_weighted_pearson_and_accumulator():
    official = _official()
    pred, target, mask = _sample()
    ours = global_wp(pred, target, mask)
    expected = {
        f"t{k}": official.weighted_pearson(target[:, :, k][mask], pred[:, :, k][mask])
        for k in range(2)
    }
    expected["weighted_pearson"] = float(np.mean([expected["t0"], expected["t1"]], dtype=np.float64))
    expected["selected_rows"] = int(mask.sum())
    for key in ("t0", "t1", "weighted_pearson"):
        assert ours[key] == pytest.approx(expected[key], abs=1e-12)
    assert ours["selected_rows"] == expected["selected_rows"]

    ours_acc = GlobalWPAccumulator()
    ref_acc = official.GlobalAccumulator()
    for seq in range(len(target)):
        ours_acc.add(target[seq], pred[seq], mask[seq])
        ref_acc.add(target[seq], pred[seq], mask[seq])
    got, ref = ours_acc.result(), ref_acc.result()
    assert set(got) == set(ref)
    for key in ("t0", "t1", "weighted_pearson", "selected_rows"):
        assert got[key] == pytest.approx(ref[key], abs=1e-12)


def test_moments_route_matches_vectorized_and_accumulator():
    pred, target, mask = _sample(15)
    vectorized = global_wp(pred, target, mask)
    moments = sequence_moments(pred, target, mask)
    assert moments.shape == (4, 2, 6)
    from_moments = global_wp_from_moments(moments, selected_rows=int(mask.sum()))
    for key in ("t0", "t1", "weighted_pearson", "selected_rows"):
        assert from_moments[key] == pytest.approx(vectorized[key], abs=1e-12)


def test_global_metric_empty_mask_and_constant_prediction():
    pred, target, mask = _sample(16)
    empty = np.zeros_like(mask)
    pred[:, :99] = np.nan  # warm-up no es parte del contrato de finitud requerido
    with pytest.raises(ValueError, match="no rows selected"):
        global_wp(pred, target, empty)
    acc = GlobalWPAccumulator()
    for seq in range(len(target)):
        acc.add(target[seq], pred[seq], empty[seq])
    with pytest.raises(ValueError, match="no rows selected"):
        acc.result()

    mask[:] = False
    mask[:, 99:] = True
    constant = np.full_like(pred, 0.5)
    result = global_wp(constant, target, mask)
    assert result["t0"] == 0.0
    assert result["t1"] == 0.0
    assert result["weighted_pearson"] == 0.0


def test_global_weighted_pearson_matches_pack_for_clipping_and_zeros():
    official = _official()
    y = np.asarray([0.0, -7.0, -1.0, 0.5, 4.0, 2.0], dtype=np.float32)
    p = np.asarray([9.0, 1.0, -2.0, 0.5, -8.0, 2.0], dtype=np.float32)
    assert global_weighted_pearson(y, p) == pytest.approx(official.weighted_pearson(y, p), abs=1e-12)
