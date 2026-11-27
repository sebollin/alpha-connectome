import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
DATA = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet"
FOLDS = ROOT / "configs/folds_wnn33.json"
sys.path.insert(0, str(ROOT / "scripts"))
from predecir_maestro_oof import _normalise_weights  # noqa: E402


@pytest.fixture(scope="module")
def q_xy_smoke(tmp_path_factory):
    work = tmp_path_factory.mktemp("constructor21_qxy")
    q_path = work / "q_xy_train_full.f16"
    out = work / "q_xy_run"
    command = [
        str(PYTHON), "scripts/ajustar_q_xy.py",
        "--out", str(out), "--q-out", str(q_path),
        "--limit", "8", "--rows-per-seq", "500", "--n-jobs", "4",
    ]
    completed = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
    return work, q_path, out, completed.stdout


def test_q_xy_memmap_metadata_and_range(q_xy_smoke):
    _, q_path, out, stdout = q_xy_smoke
    metadata = json.loads(Path(str(q_path) + ".json").read_text())
    assert metadata["shape"] == [10607, 20000]
    assert metadata["dtype"] == "float16"
    assert metadata["uses_targets"] is True
    assert metadata["feature_count"] == 119
    assert len(metadata["a_cal_ids"]) == 300
    assert len(metadata["model_sha256"]) == 64
    assert metadata["model_sha256"] == hashlib.sha256((out / "q_model.txt").read_bytes()).hexdigest()
    assert "decil_q | n_rows | P(M) observada | media q | media q_xy" in stdout

    q = np.memmap(q_path, mode="r", dtype=np.float16, shape=tuple(metadata["shape"]))
    assert q.shape == (10607, 20000)
    assert np.isfinite(q).all()
    assert float(q.min()) >= 0.0
    assert float(q.max()) <= 1.0
    assert np.all(q[8:] == np.float16(1.0))


def test_q_xy_features_include_targets_and_position():
    import pyarrow.parquet as pq

    from scripts.ajustar_q_xy import XY_FEATURE_NAMES, _xy_features
    from alfa_connectome.data import WNN33_FEATURE_COLUMNS

    table = pq.ParquetFile("data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet").read_row_group(
        0, columns=["step_in_seq", *WNN33_FEATURE_COLUMNS, "t0", "t1"], use_threads=False
    )
    values = _xy_features(table)
    assert values.shape == (20000, len(XY_FEATURE_NAMES))
    assert len(XY_FEATURE_NAMES) == 119
    target_offset = len(WNN33_FEATURE_COLUMNS)
    targets = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]).astype(np.float32)
    np.testing.assert_allclose(values[:, target_offset:target_offset + 2], targets)
    np.testing.assert_allclose(values[:, target_offset + 2:target_offset + 4], np.abs(targets))
    np.testing.assert_allclose(values[:, target_offset + 4:target_offset + 6], np.clip(np.abs(targets), 0, 2))
    np.testing.assert_allclose(values[:, target_offset + 6], np.arange(20000, dtype=np.float32) / 20000)


def test_teacher_weights_sum_one_and_count_is_strict():
    assert np.allclose(_normalise_weights([0.6, 0.4], 2), [0.6, 0.4])
    assert np.allclose(_normalise_weights([6.0, 4.0], 2), [0.6, 0.4])
    assert np.allclose(_normalise_weights(None, 2), [0.5, 0.5])
    with pytest.raises(ValueError, match="exactamente 2"):
        _normalise_weights([0.6], 2)
    with pytest.raises(ValueError, match="suma positiva"):
        _normalise_weights([0.0, 0.0], 2)


def test_trainer_cpu_smoke_consumes_q_xy(q_xy_smoke, tmp_path):
    _, q_path, _, _ = q_xy_smoke
    config = {
        "model": {"d_model": 8, "n_layers": 1, "dropout": 0.0, "n_heads": 1, "residual": False},
        "train": {
            "tbptt": 2000, "batch_size": 1, "num_workers": 0, "lr": 0.001,
            "weight_decay": 0.0001, "clip_grad": 1.0, "warmup_frac": 0.1,
            "loss": "wmse", "loss_steps": "all", "sequence_loss": "per_sequence_wmse",
            "epochs": 1, "seed": 42, "q_path": str(q_path), "q_alpha": 0.5,
            "schedule_epochs": 1,
        },
    }
    config_path = tmp_path / "trainer_qxy.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    out = tmp_path / "trainer_qxy_out"
    command = [
        str(PYTHON), "-m", "alfa_connectome.train_wnn33",
        "--data", str(DATA), "--folds", str(FOLDS), "--fold", "0",
        "--config", str(config_path), "--out", str(out),
        "--train-limit", "1", "--val-limit", "1", "--epochs", "1", "--device", "cpu",
    ]
    completed = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
    assert completed.returncode == 0
    assert (out / "model.pt").exists()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["q_path"] == str(q_path)
    assert metrics["q_alpha"] == 0.5
