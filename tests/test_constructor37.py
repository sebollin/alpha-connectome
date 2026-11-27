import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from alfa_connectome.train_wnn33 import (
    _apply_teacher_control,
    _batch_loss,
    _dispatch_teacher_batch,
    _teacher_loss_components,
    _validate_oof_folds,
)


class _TaggedTeacher(nn.Module):
    def __init__(self, tag: float):
        super().__init__()
        self.tag = float(tag)
        self.feature_dim = 2

    def forward(self, x):
        value = x.new_full((*x.shape[:2], 1), self.tag)
        return value.expand(*x.shape[:2], 2), value.expand(*x.shape[:2], 2)


def _checkpoint(path, *, fit_row_groups=None):
    payload = {"state_dict": {}, "H": 2, "epoch": 1}
    if fit_row_groups is not None:
        payload["fit_row_groups"] = list(fit_row_groups)
    torch.save(payload, path)


def test_e73_main_is_current_output_distillation_and_feature_is_additive():
    pred = torch.tensor(
        [[[0.1, -0.2], [0.3, 0.4], [-0.5, 0.2], [0.7, -0.1]]], requires_grad=True
    )
    target = torch.tensor([[[0.8, -0.6], [0.2, 0.1], [-0.4, 0.5], [0.3, -0.7]]])
    output_teacher = torch.tensor([[[0.5, -0.5], [0.1, 0.2], [-0.2, 0.4], [0.0, -0.3]]])
    mask = torch.ones((1, 4), dtype=torch.bool)

    expected_main = _batch_loss(
        pred,
        target,
        mask,
        "wmse",
        teacher=output_teacher,
        distill_alpha=0.8,
        sequence_loss="per_sequence_wmse",
    )
    total, main, point, feature = _teacher_loss_components(
        pred,
        target,
        mask,
        "wmse",
        output_teacher=output_teacher,
        distill_alpha=0.8,
        sequence_loss="per_sequence_wmse",
    )
    assert torch.equal(main, expected_main)
    assert torch.equal(total, expected_main)
    assert torch.equal(point, pred.sum() * 0.0)
    assert torch.equal(feature, pred.sum() * 0.0)

    tail = {"alpha": 0.5, "quantile": 0.8, "threshold": 0.4}
    expected_tail = _batch_loss(
        pred,
        target,
        mask,
        "wmse",
        teacher=output_teacher,
        distill_alpha=0.8,
        distill_alpha_tail=tail,
        sequence_loss="per_sequence_wmse",
    )
    total_tail, main_tail, _, _ = _teacher_loss_components(
        pred,
        target,
        mask,
        "wmse",
        output_teacher=output_teacher,
        distill_alpha=0.8,
        distill_alpha_tail=tail,
        sequence_loss="per_sequence_wmse",
    )
    assert torch.equal(main_tail, expected_tail)
    assert torch.equal(total_tail, expected_tail)


def test_e73_feature_control_is_a_positive_auxiliary_term():
    pred = torch.zeros((2, 3, 2), requires_grad=True)
    target = torch.full_like(pred, 0.5)
    output_teacher = torch.full_like(pred, -0.25)
    hidden = torch.ones((2, 3, 4), requires_grad=True)
    projection = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        projection.weight.fill_(0.5)
    teacher_feat = torch.zeros((2, 3, 2))
    mask = torch.ones((2, 3), dtype=torch.bool)

    total, main, _, feature = _teacher_loss_components(
        pred,
        target,
        mask,
        "wmse",
        hidden=hidden,
        output_teacher=output_teacher,
        distill_alpha=0.8,
        teacher_feat=teacher_feat,
        feature_proj=projection,
        feature_lambda=1.0,
        sequence_loss="per_sequence_wmse",
    )
    assert feature.item() > 0.0
    torch.testing.assert_close(total, main + feature)
    total.backward()
    assert projection.weight.grad is not None
    assert torch.isfinite(projection.weight.grad).all()


def test_e73_oof_dispatch_uses_teacher_folds_file_and_positive_control(tmp_path):
    folds_path = tmp_path / "teacher_folds.json"
    folds_path.write_text(json.dumps({"fold_of_row_group": [2, 0, 1, 2]}))
    checkpoints = []
    for fold in range(3):
        path = tmp_path / f"teacher{fold}.pt"
        _checkpoint(path)
        checkpoints.append(path)
    fold_of = _validate_oof_folds(folds_path, 4, checkpoints)

    x = torch.zeros(4, 2, 112)
    pred, feat, selected = _dispatch_teacher_batch(
        [_TaggedTeacher(10), _TaggedTeacher(11), _TaggedTeacher(12)],
        x,
        np.asarray([3, 1, 2, 0]),
        fold_of,
    )
    assert selected.tolist() == [2, 0, 1, 2]
    assert pred[:, 0, 0].tolist() == [12.0, 10.0, 11.0, 12.0]
    assert torch.equal(pred, feat)

    permuted, permuted_feat = _apply_teacher_control(pred, feat, "permute_sequences")
    assert not torch.equal(permuted, pred)
    assert torch.equal(permuted, torch.roll(pred, shifts=1, dims=0))
    assert torch.equal(permuted_feat, torch.roll(feat, shifts=1, dims=0))

    contaminated = tmp_path / "contaminated.pt"
    _checkpoint(contaminated, fit_row_groups=[1])
    with pytest.raises(ValueError, match="fit∩emit"):
        _validate_oof_folds(folds_path, 4, [contaminated, checkpoints[1], checkpoints[2]])
