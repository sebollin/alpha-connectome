import json

import onnx
import numpy as np
import pytest
import torch
import torch.nn as nn

from alfa_connectome.models.gru import WNN33GRUForecaster
from alfa_connectome.train_wnn33 import (
    _apply_feature_projection,
    _apply_teacher_control,
    _calibrate_feature_lambda,
    _dispatch_teacher_batch,
    _teacher_loss_components,
    _validate_oof_folds,
    export_onnx,
)


class _TaggedTeacher(nn.Module):
    def __init__(self, tag: float):
        super().__init__()
        self.tag = float(tag)
        self.feature_dim = 2

    def forward(self, x):
        tag = x.new_full((*x.shape[:2], 1), self.tag)
        return tag.expand(*x.shape[:2], 2), tag.expand(*x.shape[:2], 2)


def _checkpoint(path, fit_row_groups=None):
    payload = {"state_dict": {}, "H": 2, "epoch": 1, "A_dev": 0.0}
    if fit_row_groups is not None:
        payload["fit_row_groups"] = list(fit_row_groups)
    torch.save(payload, path)


def test_oof_dispatch_uses_row_group_and_rejects_contamination(tmp_path):
    fold_json = tmp_path / "folds.json"
    fold_json.write_text(json.dumps({"seed": 20260913, "fold_of_row_group": [0, 1, 2, 0]}))
    checkpoints = []
    for fold in range(3):
        path = tmp_path / f"teacher{fold}.pt"
        _checkpoint(path)
        checkpoints.append(path)
    fold_of = _validate_oof_folds(fold_json, 4, checkpoints)
    x = torch.zeros(4, 3, 112)
    pred, feat, selected = _dispatch_teacher_batch(
        [_TaggedTeacher(10), _TaggedTeacher(11), _TaggedTeacher(12)], x,
        np.asarray([3, 1, 2, 0]), fold_of, teacher_batch_chunks=2,
    )
    assert selected.tolist() == [0, 1, 2, 0]
    assert pred[:, 0, 0].tolist() == [10.0, 11.0, 12.0, 10.0]
    assert torch.equal(pred, feat)

    contaminated = tmp_path / "contaminated.pt"
    _checkpoint(contaminated, fit_row_groups=[0])
    with pytest.raises(ValueError, match="fit∩emit"):
        _validate_oof_folds(fold_json, 4, [contaminated, checkpoints[1], checkpoints[2]])


def test_oof_projection_heads_are_distinct_and_selected_by_fold():
    heads = nn.ModuleList([nn.Linear(2, 1, bias=False) for _ in range(3)])
    with torch.no_grad():
        heads[0].weight.fill_(1.0)
        heads[1].weight.fill_(2.0)
        heads[2].weight.fill_(3.0)
    hidden = torch.ones(3, 2, 2)
    values = _apply_feature_projection(hidden, heads, torch.tensor([0, 1, 2]))
    assert values[:, 0, 0].tolist() == [2.0, 4.0, 6.0]
    assert heads[0] is not heads[1]


def test_auto_lambda_is_reproducible_and_bounded():
    torch.manual_seed(123)
    model = WNN33GRUForecaster(112, d_model=4, n_layers=2)
    heads = nn.ModuleList([nn.Linear(4, 2) for _ in range(3)])
    x = torch.randn(2, 5, 112)
    y = torch.randn(2, 5, 2)
    batch = {"X": x.numpy(), "targets": y.numpy(), "need_pred": np.ones((2, 5), dtype=bool), "row_group": np.asarray([0, 1])}
    loader = [batch]
    teachers = [_TaggedTeacher(0.1), _TaggedTeacher(0.2), _TaggedTeacher(0.3)]
    first = _calibrate_feature_lambda(
        model, loader, teachers, np.asarray([0, 1]), heads,
        teacher_control="none", teacher_batch_chunks=1, tbptt=2,
        loss_kind="wmse", sequence_loss="batch", loss_steps="all", q_alpha=0.0,
        model_device=torch.device("cpu"),
    )
    second = _calibrate_feature_lambda(
        model, loader, teachers, np.asarray([0, 1]), heads,
        teacher_control="none", teacher_batch_chunks=1, tbptt=2,
        loss_kind="wmse", sequence_loss="batch", loss_steps="all", q_alpha=0.0,
        model_device=torch.device("cpu"),
    )
    assert first == second
    assert 1e-3 <= first <= 1.0


def test_permute_sequences_changes_targets_across_masters():
    pred = torch.arange(3 * 2 * 2, dtype=torch.float32).reshape(3, 2, 2)
    feat = pred + 100
    perm_pred, perm_feat = _apply_teacher_control(pred, feat, "permute_sequences")
    assert torch.equal(perm_pred[0], pred[-1])
    assert torch.equal(perm_feat[1], feat[0])
    assert not torch.equal(perm_pred, pred)


def test_zero_features_preserve_loss_and_export_without_auxiliary_names(tmp_path):
    torch.manual_seed(7)
    model = WNN33GRUForecaster(112, d_model=4, n_layers=2).eval()
    x = torch.randn(2, 4, 112)
    pred, _, hidden = model(x, return_hidden=True)
    target = torch.full_like(pred, 0.5)
    mask = torch.ones(2, 4, dtype=torch.bool)
    plain, *_ = _teacher_loss_components(pred, target, mask, "wmse", hidden=hidden)
    zero, *_ = _teacher_loss_components(pred, target, mask, "wmse", hidden=hidden, feature_lambda=0.0, point_alpha=0.0)
    assert torch.equal(plain, zero)
    path = tmp_path / "model.onnx"
    export_onnx(model, path, {"competition": "wnn33", "teacher": {"feature_lambda": "auto"}})
    graph = onnx.load(path)
    serialized = graph.SerializeToString().lower()
    assert b"teacher" not in serialized and b"proj" not in serialized
