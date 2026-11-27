import sys
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from alfa_connectome.train_wnn33 import PearsonAuxState, _batch_loss


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
DATA = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet"
FOLDS = ROOT / "configs/folds_wnn33.json"
Q_PATH = ROOT / "data/processed/wnn33/q_train_full.f16"
TEACHER_PATH = ROOT / "data/processed/wnn33/teacher_oof_grutcn.f16"


def test_constructor36_without_new_keys_is_bitwise_equal():
    torch.manual_seed(3601)
    pred = torch.randn(2, 5, 2)
    target = torch.tensor(
        [[[-3.0, 0.2], [0.7, -0.4], [1.5, 2.5], [0.0, 0.9], [-1.2, 0.3]],
         [[0.4, -0.8], [2.7, -2.2], [0.1, 0.0], [-0.3, 0.6], [1.1, -1.4]]]
    )
    teacher = torch.randn_like(pred)
    mask = torch.tensor([[True, True, False, True, True], [True, False, True, True, True]])
    row_weight = torch.tensor([[0.5, 1.5, 1.0, 0.75, 1.25], [1.0, 0.5, 1.25, 0.8, 1.1]])
    y = target.clamp(-2.0, 2.0)
    weight = y.abs() * mask.to(pred.dtype).unsqueeze(-1) * row_weight.unsqueeze(-1)
    denominator = weight.sum().clamp_min(torch.finfo(pred.dtype).eps)
    expected = (1.0 - 0.35) * ((pred - y).square() * weight).sum() / denominator
    expected = expected + 0.35 * ((pred - teacher).square() * weight).sum() / denominator
    actual = _batch_loss(
        pred, target, mask, "wmse", row_weight=row_weight, teacher=teacher, distill_alpha=0.35
    )
    assert torch.equal(actual, expected)


def test_e85_changes_teacher_alpha_only_on_tail_rows():
    pred = torch.tensor([[[0.0, 0.0], [0.2, -0.2], [0.3, 0.1], [0.4, -0.4]]])
    target = torch.tensor([[[0.1, -0.2], [0.9, -0.1], [0.3, 0.4], [1.2, -0.9]]])
    teacher = torch.tensor([[[0.5, -0.5], [0.8, 0.8], [-0.5, 0.6], [-0.1, 0.2]]])
    mask = torch.ones((1, 4), dtype=torch.bool)
    y = target.clamp(-2.0, 2.0)
    weight = y.abs() * mask.unsqueeze(-1)
    alpha = torch.tensor([[0.8, 0.5, 0.8, 0.5]])
    expected = (
        ((1.0 - alpha.unsqueeze(-1)) * (pred - y).square() * weight)
        + (alpha.unsqueeze(-1) * (pred - teacher).square() * weight)
    ).sum() / weight.sum()
    actual = _batch_loss(
        pred,
        target,
        mask,
        "wmse",
        teacher=teacher,
        distill_alpha=0.8,
        distill_alpha_tail={"alpha": 0.5, "quantile": 0.8, "threshold": 0.8},
    )
    historical = _batch_loss(pred, target, mask, "wmse", teacher=teacher, distill_alpha=0.8)
    torch.testing.assert_close(actual, expected)
    assert not torch.equal(actual, historical)


def test_e83_is_finite_has_gradient_and_survives_small_variance():
    target = torch.tensor(
        [[[1.0e-4, -1.0e-4], [1.1e-4, -0.9e-4], [0.9e-4, -1.1e-4], [1.05e-4, -0.95e-4]]]
    )
    mask = torch.ones((1, 4), dtype=torch.bool)
    state = PearsonAuxState()
    pred = torch.tensor(
        [[[0.8e-4, -0.7e-4], [1.2e-4, -1.0e-4], [0.7e-4, -1.2e-4], [1.0e-4, -0.8e-4]]],
        requires_grad=True,
    )
    config = {"beta": 0.1, "momentum": 0.99}
    loss = _batch_loss(pred, target, mask, "wmse", pearson_aux=config, pearson_aux_state=state)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert torch.any(pred.grad.abs() > 0)

    tiny_pred = torch.tensor(
        [[[0.99e-4, -0.91e-4], [1.01e-4, -0.89e-4], [0.98e-4, -0.92e-4], [1.02e-4, -0.88e-4]]],
        requires_grad=True,
    )
    tiny_loss = _batch_loss(
        tiny_pred, target, mask, "wmse", pearson_aux=config, pearson_aux_state=state
    )
    assert torch.isfinite(tiny_loss)
    tiny_loss.backward()
    assert tiny_pred.grad is not None and torch.isfinite(tiny_pred.grad).all()


def test_constructor36_cpu_smoke_with_both_new_keys(tmp_path):
    config = {
        "model": {"d_model": 8, "n_layers": 2, "dropout": 0.0, "n_heads": 1, "residual": False},
        "train": {
            "tbptt": 2000,
            "batch_size": 1,
            "num_workers": 0,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "clip_grad": 1.0,
            "warmup_frac": 0.0,
            "loss": "wmse",
            "loss_steps": "all",
            "sequence_loss": "per_sequence_wmse",
            "epochs": 1,
            "schedule": "onecycle",
            "schedule_epochs": 1,
            "q_path": str(Q_PATH),
            "q_alpha": 0.5,
            "teacher_path": str(TEACHER_PATH),
            "distill_alpha": 0.8,
            "distill_alpha_tail": {"alpha": 0.5, "quantile": 0.8},
            "pearson_aux": {"beta": 0.1, "momentum": 0.99},
            "seed": 111,
        },
    }
    config_path = tmp_path / "constructor36.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    output = tmp_path / "smoke"
    command = [
        str(PYTHON), "-m", "alfa_connectome.train_wnn33",
        "--data", str(DATA), "--folds", str(FOLDS), "--fold", "0",
        "--config", str(config_path), "--out", str(output), "--train-limit", "1",
        "--val-limit", "1", "--epochs", "1", "--max-batches", "1", "--device", "cpu",
    ]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, check=False, timeout=180)
    elapsed = time.perf_counter() - started
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert elapsed <= 180.0
    metrics = json.loads((output / "metrics.json").read_text())
    tail = metrics["distill_alpha_tail"]
    assert np.isfinite(tail["threshold"])
    assert tail["sample_sequences"] == 1
    assert metrics["pearson_aux"] == {"beta": 0.1, "momentum": 0.99}
    log = json.loads((output / "log.jsonl").read_text().splitlines()[0])
    assert log["distill_alpha_tail"]["threshold"] == tail["threshold"]
    assert log["pearson_aux_steps"] > 0
