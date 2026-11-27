"""Regresión del debate de técnicas (2026-09-10): la opción loss_steps del entrenador."""
import json
import numpy as np
import pytest
import yaml

from alfa_connectome import train as T
from alfa_connectome.data import load_sequences, make_folds, save_folds


def _cfg(tmp_path, **train_extra):
    cfg = {"model": {"d_model": 8, "n_layers": 1}, "train": {"epochs": 2, "batch_size": 4, "lr": 1e-3, "weight_decay": 0.0, "seed": 1, **train_extra}}
    p = tmp_path / "cfg.yaml"; p.write_text(yaml.safe_dump(cfg)); return p


def test_loss_steps_all_trains_and_is_recorded(tmp_path, synthetic_parquet):
    data = load_sequences(synthetic_parquet)
    folds = tmp_path / "folds.json"; save_folds(make_folds(data.seq_ids, 2, 0, holdout_frac=0.0), folds)
    for mode in ("scored", "all"):
        out = tmp_path / mode
        T.main(["--data", str(synthetic_parquet), "--folds", str(folds), "--fold", "0", "--config", str(_cfg(tmp_path, loss_steps=mode)), "--out", str(out), "--device", "cpu"])
        m = json.load(open(out / "metrics.json"))
        assert m["config"]["train"]["loss_steps"] == mode
        assert np.isfinite(m["last"]["val_r2"])
    with pytest.raises(SystemExit, match="loss_steps"):
        T.main(["--data", str(synthetic_parquet), "--folds", str(folds), "--fold", "0", "--config", str(_cfg(tmp_path, loss_steps="warmup")), "--out", str(tmp_path / "bad"), "--device", "cpu"])
