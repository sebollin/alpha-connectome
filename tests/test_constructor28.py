import sys
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from alfa_connectome.models.gru import WNN33GRUForecaster, load_checkpoint
from alfa_connectome.train_wnn33 import _batch_loss


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
DATA = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet"
FOLDS = ROOT / "configs/folds_wnn33.json"
Q_PATH = ROOT / "data/processed/wnn33/q_train_full.f16"
TEACHER_PATH = ROOT / "data/processed/wnn33/teacher_oof_grutcn.f16"


def _legacy_loss(pred, target, mask, row_weight, teacher=None, distill_alpha=0.0):
    """Copia mínima del camino histórico WMSE batch para probar igualdad bit a bit."""
    y = torch.clamp(target, -2.0, 2.0)
    base_w = y.abs() * mask.to(dtype=pred.dtype).unsqueeze(-1)
    if row_weight is not None:
        base_w = base_w * row_weight.to(dtype=pred.dtype).unsqueeze(-1)
    denominator = base_w.sum().clamp_min(torch.finfo(pred.dtype).eps)
    label = ((pred - y).square() * base_w).sum() / denominator
    if distill_alpha <= 0.0:
        return label
    teacher_loss = ((pred - teacher).square() * base_w).sum() / denominator
    return (1.0 - distill_alpha) * label + distill_alpha * teacher_loss


def test_defaults_and_explicit_p1_original_are_bitwise_historical():
    torch.manual_seed(2801)
    pred = torch.randn(2, 5, 2)
    target = torch.tensor(
        [[[-3.0, 0.2], [0.7, -0.4], [1.5, 2.5], [0.0, 0.9], [-1.2, 0.3]],
         [[0.4, -0.8], [2.7, -2.2], [0.1, 0.0], [-0.3, 0.6], [1.1, -1.4]]]
    )
    teacher = torch.randn_like(pred)
    mask = torch.tensor([[True, True, False, True, True], [True, False, True, True, True]])
    row_weight = torch.tensor([[0.5, 1.5, 1.0, 0.75, 1.25], [1.0, 0.5, 1.25, 0.8, 1.1]])
    expected = _legacy_loss(pred, target, mask, row_weight, teacher=teacher, distill_alpha=0.35)
    actual_default = _batch_loss(
        pred, target, mask, "wmse", row_weight=row_weight, teacher=teacher,
        distill_alpha=0.35,
    )
    actual_explicit = _batch_loss(
        pred, target, mask, "wmse", row_weight=row_weight, teacher=teacher,
        distill_alpha=0.35, target_weight_power=1.0, loss_basis="original",
        loss_basis_weights="own",
    )
    assert torch.equal(actual_default, expected)
    assert torch.equal(actual_explicit, expected)


def test_sum_diff_shared_p1_matches_closed_formula():
    pred = torch.tensor([[[0.7, -0.2], [0.1, 0.4], [-0.4, 0.6]]])
    target = torch.tensor([[[0.5, -0.8], [1.5, 0.25], [-3.0, 2.5]]])
    mask = torch.tensor([[True, True, False]])
    q = torch.tensor([[0.5, 2.0, 1.0]])
    y = target.clamp(-2.0, 2.0)
    rotated_pred = torch.stack((pred[..., 0] + pred[..., 1], pred[..., 0] - pred[..., 1]), dim=-1)
    rotated_target = torch.stack((y[..., 0] + y[..., 1], y[..., 0] - y[..., 1]), dim=-1)
    shared = ((y.abs().sum(dim=-1, keepdim=True) * 0.5) * mask.unsqueeze(-1) * q.unsqueeze(-1)).expand_as(y)
    expected = ((rotated_pred - rotated_target).square() * shared).sum() / shared.sum()
    actual = _batch_loss(
        pred, target, mask, "wmse", row_weight=q, sequence_loss="per_sequence_wmse",
        target_weight_power=1.0, loss_basis="sum_diff", loss_basis_weights="shared",
    )
    torch.testing.assert_close(actual, expected)


def test_sum_diff_own_uses_component_masses_and_distillation_rotates_teacher():
    pred = torch.tensor([[[0.2, 0.1], [0.8, -0.4], [-0.1, 0.3]]])
    target = torch.tensor([[[0.5, -0.2], [1.5, 0.25], [-0.4, 0.7]]])
    teacher = torch.tensor([[[0.4, -0.1], [0.2, 0.6], [0.0, -0.2]]])
    mask = torch.ones((1, 3), dtype=torch.bool)
    y = target.clamp(-2.0, 2.0)
    rotated_pred = torch.stack((pred[..., 0] + pred[..., 1], pred[..., 0] - pred[..., 1]), dim=-1)
    rotated_target = torch.stack((y[..., 0] + y[..., 1], y[..., 0] - y[..., 1]), dim=-1)
    rotated_teacher = torch.stack((teacher[..., 0] + teacher[..., 1], teacher[..., 0] - teacher[..., 1]), dim=-1)
    own = rotated_target.abs()
    expected_label = ((rotated_pred - rotated_target).square() * own).sum() / own.sum()
    expected_teacher = ((rotated_pred - rotated_teacher).square() * own).sum() / own.sum()
    actual_label = _batch_loss(
        pred, target, mask, "wmse", sequence_loss="per_sequence_wmse",
        target_weight_power=1.0, loss_basis="sum_diff", loss_basis_weights="own",
    )
    actual_distill = _batch_loss(
        pred, target, mask, "wmse", teacher=teacher, distill_alpha=1.0,
        sequence_loss="per_sequence_wmse", target_weight_power=1.0,
        loss_basis="sum_diff", loss_basis_weights="own",
    )
    torch.testing.assert_close(actual_label, expected_label)
    torch.testing.assert_close(actual_distill, expected_teacher)
    assert not torch.equal(actual_label, _batch_loss(
        pred, target, mask, "wmse", sequence_loss="per_sequence_wmse",
        target_weight_power=1.0, loss_basis="sum_diff", loss_basis_weights="shared",
    ))


def test_constructor28_controls_are_active():
    pred = torch.tensor([[[0.0, 0.0], [0.4, -0.1], [0.2, 0.3]]])
    target = torch.tensor([[[0.2, -0.7], [1.1, 0.3], [-0.4, 0.9]]])
    mask = torch.ones((1, 3), dtype=torch.bool)
    historical = _batch_loss(pred, target, mask, "wmse", sequence_loss="per_sequence_wmse")
    exponent = _batch_loss(
        pred, target, mask, "wmse", sequence_loss="per_sequence_wmse", target_weight_power=0.75,
    )
    rotated = _batch_loss(
        pred, target, mask, "wmse", sequence_loss="per_sequence_wmse",
        loss_basis="sum_diff", loss_basis_weights="shared",
    )
    assert not torch.equal(exponent, historical)
    assert not torch.equal(rotated, historical)


@pytest.mark.parametrize("variant", ["e66_p075", "e66_p125", "e67_own", "e67_shared"])
def test_cpu_smoke_each_constructor28_variant_keeps_state_dict_keys(tmp_path, variant):
    power = {"e66_p075": 0.75, "e66_p125": 1.25, "e67_own": 1.0, "e67_shared": 1.0}[variant]
    basis = "sum_diff" if variant.startswith("e67") else "original"
    basis_weights = {"e67_own": "own", "e67_shared": "shared"}.get(variant, "own")
    config = {
        "model": {"d_model": 8, "n_layers": 2, "dropout": 0.0, "n_heads": 1, "residual": False},
        "train": {
            "tbptt": 2000, "batch_size": 1, "num_workers": 0, "lr": 0.001,
            "weight_decay": 0.0001, "clip_grad": 1.0, "warmup_frac": 0.1,
            "loss": "wmse", "loss_steps": "all", "sequence_loss": "per_sequence_wmse",
            "epochs": 1, "seed": 28, "q_path": str(Q_PATH), "q_alpha": 0.5,
            "schedule_epochs": 1, "teacher_path": str(TEACHER_PATH), "distill_alpha": 0.8,
            "target_weight_power": power, "loss_basis": basis,
            "loss_basis_weights": basis_weights,
        },
    }
    config_path = tmp_path / f"{variant}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    out = tmp_path / variant
    command = [
        str(PYTHON), "-m", "alfa_connectome.train_wnn33",
        "--data", str(DATA), "--folds", str(FOLDS), "--fold", "0",
        "--config", str(config_path), "--out", str(out), "--train-limit", "2",
        "--val-limit", "1", "--epochs", "1", "--device", "cpu",
    ]
    started = time.perf_counter()
    smoke_env = dict(os.environ)
    smoke_env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(command, cwd=ROOT, env=smoke_env, check=True, text=True, capture_output=True)
    elapsed = time.perf_counter() - started
    assert completed.returncode == 0
    assert elapsed <= 180.0
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["target_weight_power"] == power
    assert metrics["loss_basis"] == basis
    assert metrics["loss_basis_weights"] == basis_weights
    model = load_checkpoint(out / "model.pt")
    reference = WNN33GRUForecaster(112, 8, 2, 2)
    assert set(model.state_dict()) == set(reference.state_dict())
    assert all(np.isfinite(value.detach().cpu().numpy()).all() for value in model.state_dict().values())
