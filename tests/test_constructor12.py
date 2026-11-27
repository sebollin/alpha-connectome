import numpy as np
import torch

from alfa_connectome.models.gru import WNN33GRUForecaster, load_checkpoint, save_checkpoint
from alfa_connectome.pretext import fit_innovation_scales, future_innovation_labels
from alfa_connectome.train_wnn33 import (
    _PretextRowGroupDataset,
    _is_pretext_checkpoint,
    _load_pretext_encoder,
    _pretext_loss,
    export_onnx,
)


def _stats():
    return {"mean": np.zeros(112, dtype=np.float64), "std": np.ones(112, dtype=np.float64)}


def test_future_innovation_labels_are_exact_and_tail_masked():
    values = np.zeros((1, 8, 112), dtype=np.float32)
    values[0, :, 0] = np.arange(8, dtype=np.float32)
    labels, mask = future_innovation_labels(
        values, [2, 4], _stats(), groups="all", scales=np.ones((2, 112), dtype=np.float32)
    )
    assert labels.shape == (1, 8, 2, 112)
    np.testing.assert_allclose(labels[0, 0, 0, 0], 2.0)
    np.testing.assert_allclose(labels[0, 1, 1, 0], 4.0)
    np.testing.assert_array_equal(mask[0, :, 0], [True] * 6 + [False] * 2)
    np.testing.assert_array_equal(mask[0, :, 1], [True] * 4 + [False] * 4)
    assert np.isnan(labels[0, 6:, 0]).all()
    assert np.isnan(labels[0, 4:, 1]).all()


def test_persistence_control_is_active_on_nonzero_innovations():
    values = np.zeros((1, 6, 112), dtype=np.float32)
    values[0, :, 0] = np.arange(6, dtype=np.float32)
    labels, mask = future_innovation_labels(
        values, [2], _stats(), groups="all", scales=np.ones((1, 112), dtype=np.float32)
    )
    prediction = torch.zeros((1, 6, 1, 112), dtype=torch.float32)
    target = torch.from_numpy(labels)
    loss, _ = _pretext_loss(prediction.reshape(1, 6, 112), target, torch.from_numpy(mask), 1, 112)
    assert float(loss) > 0.0


def test_innovation_scales_are_finite_and_have_floor():
    values = np.zeros((2, 9, 112), dtype=np.float32)
    scales = fit_innovation_scales([values], [2, 4], _stats(), groups="summary16", floor=1e-3)
    assert scales.shape == (2, 16)
    assert np.isfinite(scales).all()
    np.testing.assert_allclose(scales, np.full((2, 16), 1e-3, dtype=np.float32))


def test_pretext_reader_returns_no_targets_or_q(monkeypatch):
    import alfa_connectome.train_wnn33 as trainer
    import pyarrow as pa

    requested = []

    class SpyParquet:
        def __init__(self, path):
            del path

        def read_row_group(self, group, columns, use_threads=False):
            del group, use_threads
            requested.append(list(columns))
            return pa.table({column: np.zeros(20_000, dtype=np.float32) for column in columns})

    monkeypatch.setattr(trainer.pq, "ParquetFile", SpyParquet)
    item = _PretextRowGroupDataset("ignored.parquet", [7])[0]
    assert set(item) == {"X", "row_group"}
    assert item["X"].shape == (20_000, 112)
    assert all(column not in requested[0] for column in ("t0", "t1", "q", "is_scored"))


def test_init_pretext_loads_gru_and_skips_pretext_head(tmp_path):
    torch.manual_seed(1201)
    source = WNN33GRUForecaster(n_features=112, d_model=4, n_layers=2, n_outputs=48)
    checkpoint = tmp_path / "pretext.pt"
    save_checkpoint(
        source,
        checkpoint,
        pretext={"kind": "future_innovation", "groups": "summary16", "horizons": [16, 64, 256]},
    )
    target, loaded, skipped = _load_pretext_encoder(
        {"architecture": "wnn33_direct_gru", "d_model": 4, "n_layers": 2}, checkpoint
    )
    assert target.n_outputs == 2
    assert set(loaded) == set(source.state_dict()).intersection({key for key in source.state_dict() if key.startswith("gru.")})
    assert {"head.weight", "head.bias"}.issubset(skipped)
    for key, value in source.state_dict().items():
        if key.startswith("gru."):
            torch.testing.assert_close(target.state_dict()[key], value)
    assert not torch.equal(target.head.weight, source.head.weight[:2])


def test_without_pretext_stays_on_historical_checkpoint_route(tmp_path):
    model = WNN33GRUForecaster(n_features=112, d_model=4, n_layers=1, n_outputs=2)
    checkpoint = tmp_path / "supervised.pt"
    save_checkpoint(model, checkpoint)
    restored = load_checkpoint(checkpoint)
    assert not _is_pretext_checkpoint(checkpoint, restored)
    assert restored.n_outputs == 2


def test_pretext_loss_ignores_invalid_tail():
    pred = torch.zeros((1, 6, 4), dtype=torch.float32)
    target = torch.zeros((1, 6, 2, 2), dtype=torch.float32)
    target[:, 4:, 0] = float("nan")
    target[:, 2:, 1] = float("nan")
    mask = torch.zeros((1, 6, 2), dtype=torch.bool)
    mask[:, :4, 0] = True
    mask[:, :2, 1] = True
    first, _ = _pretext_loss(pred, target, mask, 2, 2)
    pred[0, 5] = 1000.0
    second, _ = _pretext_loss(pred, target, mask, 2, 2)
    torch.testing.assert_close(first, second)


def test_finetuned_onnx_has_no_pretext_head(tmp_path):
    torch.manual_seed(1202)
    source = WNN33GRUForecaster(n_features=112, d_model=4, n_layers=1, n_outputs=48)
    checkpoint = tmp_path / "pretext.pt"
    save_checkpoint(source, checkpoint, pretext={"kind": "future_innovation"})
    target, _, _ = _load_pretext_encoder(
        {"architecture": "wnn33_direct_gru", "d_model": 4, "n_layers": 1}, checkpoint
    )
    path = tmp_path / "finetuned.onnx"
    export_onnx(target.eval(), path, {"competition": "wnn33"})
    assert b"pretext" not in path.read_bytes().lower()
