import numpy as np
import onnx
import torch

from alfa_connectome.models.gru import WNN33GRUForecaster
from alfa_connectome.models.teacher import BiGRUTeacher
from alfa_connectome.train_wnn33 import (
    _apply_teacher_control,
    _batch_loss,
    _teacher_loss_components,
    export_onnx,
)


def _random_bigru_checkpoint(path, hidden=4):
    torch.manual_seed(10)
    source = BiGRUTeacher(hidden, proj="random", k=3, seed=77)
    torch.save({"state_dict": source.state_dict(), "H": hidden, "epoch": 1}, path)
    return source


@torch.no_grad()
def test_bigru_teacher_load_shapes_and_original_state_dict_keys(tmp_path):
    path = tmp_path / "teacher.pt"
    source = _random_bigru_checkpoint(path)
    loaded = BiGRUTeacher.load(path, proj="random", k=3, seed=77)
    assert set(loaded.state_dict()) == {"gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0",
                                       "gru.weight_ih_l1", "gru.weight_hh_l1", "gru.bias_ih_l1", "gru.bias_hh_l1",
                                       "gru.weight_ih_l0_reverse", "gru.weight_hh_l0_reverse", "gru.bias_ih_l0_reverse", "gru.bias_hh_l0_reverse",
                                       "gru.weight_ih_l1_reverse", "gru.weight_hh_l1_reverse", "gru.bias_ih_l1_reverse", "gru.bias_hh_l1_reverse",
                                       "head.weight", "head.bias"}
    torch.testing.assert_close(loaded.state_dict()["head.weight"], source.state_dict()["head.weight"])
    pred, feat = loaded(torch.randn(2, 13, 112))
    assert pred.shape == (2, 13, 2)
    assert feat.shape == (2, 13, 3)
    assert not pred.requires_grad and not feat.requires_grad


@torch.no_grad()
def test_pca_projection_is_fixed_and_reproducible(tmp_path):
    path = tmp_path / "teacher.pt"
    _random_bigru_checkpoint(path, hidden=3)
    rng = np.random.default_rng(3)
    mean = rng.normal(size=6).astype(np.float32)
    components = rng.normal(size=(2, 6)).astype(np.float32)
    pca = tmp_path / "pca.npz"
    np.savez(pca, mean=mean, components=components)
    a = BiGRUTeacher.load(path, pca=pca, k=2, seed=1)
    b = BiGRUTeacher.load(path, pca=pca, k=2, seed=999)
    x = torch.randn(2, 9, 112)
    np.testing.assert_array_equal(a._projection.mean, mean)
    np.testing.assert_array_equal(a._projection.components, components)
    torch.testing.assert_close(a(x)[1], b(x)[1], atol=0.0, rtol=0.0)


def test_teacher_controls_none_and_permute_sequences():
    pred = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(2, 4, 2)
    feat = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    same_pred, same_feat = _apply_teacher_control(pred, feat, "none")
    assert torch.equal(same_pred, pred) and torch.equal(same_feat, feat)
    perm_pred, perm_feat = _apply_teacher_control(pred, feat, "permute_sequences")
    assert torch.equal(perm_pred[0], pred[1]) and torch.equal(perm_pred[1], pred[0])
    assert torch.equal(perm_feat[0], feat[1]) and torch.equal(perm_feat[1], feat[0])
    assert not torch.equal(perm_pred, pred)


@torch.no_grad()
def test_return_hidden_does_not_change_prediction():
    torch.manual_seed(12)
    model = WNN33GRUForecaster(112, d_model=8, n_layers=2).eval()
    x = torch.randn(2, 15, 112)
    pred_a, state_a = model(x)
    pred_b, state_b, hidden = model(x, return_hidden=True)
    torch.testing.assert_close(pred_a, pred_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state_a, state_b, atol=0.0, rtol=0.0)
    assert hidden.shape == (2, 15, 8)


def test_zero_teacher_coefficients_match_current_loss_and_export(tmp_path):
    torch.manual_seed(13)
    model = WNN33GRUForecaster(112, d_model=8, n_layers=2).eval()
    pred, _, hidden = model(torch.randn(2, 7, 112), return_hidden=True)
    target = torch.full_like(pred, 0.6)
    mask = torch.ones(2, 7, dtype=torch.bool)
    plain = _batch_loss(pred, target, mask, "wmse", sequence_loss="per_sequence_wmse")
    total, main, point, feature = _teacher_loss_components(
        pred, target, mask, "wmse", hidden=hidden, point_alpha=0.0, feature_lambda=0.0,
        sequence_loss="per_sequence_wmse",
    )
    assert torch.equal(total, plain) and torch.equal(main, plain)
    assert torch.equal(point, pred.sum() * 0.0) and torch.equal(feature, pred.sum() * 0.0)
    a = tmp_path / "plain.onnx"
    b = tmp_path / "teacher_disabled.onnx"
    export_onnx(model, a, {"competition": "wnn33"})
    export_onnx(model, b, {"competition": "wnn33", "teacher": {"point_alpha": 0.0, "feature_lambda": 0.0}})
    graph_a = onnx.load(a).graph
    graph_b = onnx.load(b).graph
    assert [(n.op_type, list(n.input), list(n.output)) for n in graph_a.node] == [
        (n.op_type, list(n.input), list(n.output)) for n in graph_b.node
    ]


def test_feature_term_has_student_and_projector_gradient():
    torch.manual_seed(14)
    model = WNN33GRUForecaster(112, d_model=8, n_layers=2)
    projector = torch.nn.Linear(8, 3)
    x = torch.randn(2, 9, 112)
    pred, _, hidden = model(x, return_hidden=True)
    target = torch.full_like(pred, 0.8)
    mask = torch.ones(2, 9, dtype=torch.bool)
    teacher_feat = torch.randn(2, 9, 3)
    total, _, _, feature = _teacher_loss_components(
        pred, target, mask, "wmse", hidden=hidden, teacher_feat=teacher_feat,
        feature_proj=projector, feature_lambda=1.0, sequence_loss="per_sequence_wmse",
    )
    assert feature.requires_grad
    total.backward()
    assert float(model.gru.weight_ih_l0.grad.abs().sum()) > 0.0
    assert float(projector.weight.grad.abs().sum()) > 0.0


def test_export_does_not_contain_teacher_or_projector(tmp_path):
    model = WNN33GRUForecaster(112, d_model=8, n_layers=2).eval()
    path = tmp_path / "model.onnx"
    export_onnx(model, path, {"competition": "wnn33"})
    graph = onnx.load(path)
    names = " ".join(node.name for node in graph.graph.node).lower()
    serialized = graph.SerializeToString().lower()
    assert "proj" not in names
    assert b"bigru" not in serialized and b"teacher" not in serialized
