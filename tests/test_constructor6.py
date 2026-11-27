import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import BatchedEnsembleGRU, ExplicitWNN33GRUForecaster, WNN33GRUForecaster
from alfa_connectome.train_wnn33 import _batch_loss, export_onnx, quantize_onnx_int8


TAIL = {
    "hidden": 4,
    "gate_bce_weight": 0.10,
    "tail_loss_weight": 0.25,
    "tail_threshold": 2.0,
    "gate_bias_init": "prevalence",
}


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _run(path, values, d_model=8, n_layers=2):
    session = ort.InferenceSession(str(path), sess_options=_options(), providers=["CPUExecutionProvider"])
    hidden = np.zeros((n_layers, 1, d_model), dtype=np.float32)
    out = []
    for row in values:
        prediction, hidden = session.run(None, {"features": row[None], "h0": hidden})
        out.append(prediction)
    return np.concatenate(out, axis=0)


@torch.no_grad()
def test_tail_zero_residual_preserves_base_and_gate_reads_h():
    torch.manual_seed(21)
    base = WNN33GRUForecaster(6, 8, 2, 2).eval()
    torch.manual_seed(21)
    tail = WNN33GRUForecaster(6, 8, 2, 2, tail_head=TAIL).eval()
    x = torch.randn(2, 15, 6)
    base_pred, _ = base(x)
    tail_pred, _, aux = tail(x, return_aux=True)
    torch.testing.assert_close(tail_pred, base_pred, atol=0.0, rtol=0.0)
    assert aux["gate"].shape == (2, 15)
    assert float(aux["gate"].mean()) == pytest.approx(0.038, abs=0.002)
    assert tail.tail_parameter_count == 8 * 4 + 4 + 4 * 1 + 1 + 4 * 2 + 2


@torch.no_grad()
def test_tail_forward_step_native_explicit_onnx_and_int8(tmp_path):
    torch.manual_seed(22)
    model = WNN33GRUForecaster(6, 8, 2, 2, tail_head=TAIL).eval()
    x = torch.from_numpy(np.random.default_rng(22).normal(size=(1, 40, 6)).astype(np.float32))
    expected, _ = model(x)
    hidden = None
    stepped = []
    for index in range(x.shape[1]):
        value, hidden = model.step(x[:, index], hidden)
        stepped.append(value)
    torch.testing.assert_close(expected, torch.stack(stepped, dim=1), atol=1e-5, rtol=1e-5)
    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    hidden = torch.zeros((2, 1, 8))
    explicit_steps = []
    for index in range(x.shape[1]):
        value, hidden = explicit(x[:, index], hidden)
        explicit_steps.append(value)
    torch.testing.assert_close(expected[0], torch.cat(explicit_steps), atol=1e-5, rtol=1e-5)
    native_path = tmp_path / "tail_native.onnx"
    explicit_path = tmp_path / "tail_explicit.onnx"
    native_int8_path = tmp_path / "tail_native_int8.onnx"
    int8_path = tmp_path / "tail_explicit_int8.onnx"
    export_onnx(model, native_path, {"competition": "wnn33"}, cell="native")
    export_onnx(model, explicit_path, {"competition": "wnn33"}, cell="explicit")
    quantize_onnx_int8(native_path, native_int8_path)
    quantize_onnx_int8(explicit_path, int8_path)
    native = _run(native_path, x[0].numpy())
    explicit_onnx = _run(explicit_path, x[0].numpy())
    native_int8 = _run(native_int8_path, x[0].numpy())
    int8 = _run(int8_path, x[0].numpy())
    np.testing.assert_allclose(native, expected[0].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(explicit_onnx, native, atol=1e-5, rtol=1e-5)
    assert np.isfinite(native_int8).all()
    assert np.isfinite(int8).all()
    for path in (native_path, explicit_path, native_int8_path, int8_path):
        onnx.checker.check_model(onnx.load(path))
    graph = onnx.load(explicit_path)
    assert any(node.op_type == "Sigmoid" for node in graph.graph.node)
    assert any(node.op_type == "Mul" for node in graph.graph.node)


def test_tail_bce_and_specialized_loss_have_gradients():
    torch.manual_seed(23)
    model = WNN33GRUForecaster(6, 8, 1, 2, tail_head=TAIL)
    x = torch.randn(2, 12, 6)
    y = torch.randn(2, 12, 2)
    y[0, :3] = torch.tensor([[2.5, -2.3], [-2.5, 2.4], [2.2, -2.2]])
    mask = torch.ones((2, 12), dtype=torch.bool)
    pred, _, aux = model(x, return_aux=True)
    loss = _batch_loss(pred, y, mask, "wmse", gate=aux["gate"], tail_head=model.tail_head_config)
    loss.backward()
    assert model.tail_gate.weight.grad is not None
    assert float(model.tail_gate.weight.grad.abs().sum()) > 0.0
    assert model.tail_residual.weight.grad is not None
    assert float(model.tail_residual.weight.grad.abs().sum()) > 0.0


def test_tail_reweight_zero_is_exact_base_loss():
    torch.manual_seed(24)
    pred = torch.randn(2, 9, 2)
    target = torch.randn(2, 9, 2)
    target[0, 0] = torch.tensor([3.0, -3.0])
    mask = torch.ones((2, 9), dtype=torch.bool)
    base = _batch_loss(pred, target, mask, "wmse", sequence_loss="per_sequence_wmse")
    control = _batch_loss(
        pred,
        target,
        mask,
        "wmse",
        sequence_loss="per_sequence_wmse",
        tail_reweight=0.0,
    )
    assert torch.equal(base, control)


@torch.no_grad()
def test_batched_ensemble_copies_tail_head():
    models = []
    for seed in (31, 32):
        torch.manual_seed(seed)
        models.append(WNN33GRUForecaster(6, 8, 2, 2, tail_head=TAIL).eval())
    ensemble = BatchedEnsembleGRU.from_native(models).eval()
    hidden = torch.zeros((2, 2, 8))
    member_hidden = [torch.zeros((2, 1, 8)) for _ in models]
    for _ in range(15):
        x = torch.randn(1, 6)
        actual, hidden = ensemble(x, hidden)
        expected = []
        for index, model in enumerate(models):
            value, member_hidden[index] = model.step(x, member_hidden[index])
            expected.append(value)
        torch.testing.assert_close(actual, torch.stack(expected).mean(dim=0), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_dropout_between_layers_is_train_only_and_roundtrips(tmp_path):
    """model.dropout se aplica entre capas sólo en train; en eval forward == step y el checkpoint conserva la clave."""
    from alfa_connectome.models.gru import WNN33GRUForecaster, load_checkpoint, save_checkpoint
    torch.manual_seed(0)
    model = WNN33GRUForecaster(6, 8, 2, 2, dropout=0.3)
    assert model.gru.dropout == 0.3 and model.config["dropout"] == 0.3
    x = torch.randn(1, 10, 6)
    model.train()
    a, _ = model(x)[:2]; b, _ = model(x)[:2]
    assert not torch.allclose(a, b), "en train el dropout debe hacer estocástico el forward"
    model.eval()
    a, _ = model(x)[:2]; b, _ = model(x)[:2]
    torch.testing.assert_close(a, b)
    h = None; steps = []
    for t in range(x.shape[1]):
        p, h = model.step(x[:, t], h)[:2]; steps.append(p)
    torch.testing.assert_close(a, torch.stack(steps, dim=1), atol=1e-6, rtol=1e-5)
    path = tmp_path / "m.pt"; save_checkpoint(model, path, competition="wnn33")
    again = load_checkpoint(path).eval()
    assert again.config.get("dropout") == 0.3
    torch.testing.assert_close(again(x)[0], a)
    plain = WNN33GRUForecaster(6, 8, 2, 2)
    assert "dropout" not in plain.config and plain.gru.dropout == 0.0
