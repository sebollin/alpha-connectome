import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import (
    ExplicitWNN33GRUForecaster,
    WNN33GRUForecaster,
    load_checkpoint,
    save_checkpoint,
)
from alfa_connectome.train_wnn33 import _batch_loss, export_onnx, quantize_onnx_int8


def _stats(tmp_path, *, std=None, median=None, mad=None):
    n = 6
    payload = {
        "columns": [f"f{i}" for i in range(n)],
        "mean": [0.1 * i for i in range(n)],
        "std": [1.0] * n if std is None else list(std),
        "median": [0.2 * i for i in range(n)] if median is None else list(median),
        "mad": [0.5] * n if mad is None else list(mad),
    }
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(payload))
    return path


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _onnx_steps(path, x, d_model=8, n_layers=2):
    session = ort.InferenceSession(str(path), sess_options=_options(), providers=["CPUExecutionProvider"])
    hidden = np.zeros((n_layers, 1, d_model), dtype=np.float32)
    outputs = []
    for row in x:
        value, hidden = session.run(None, {"features": row[None], "h0": hidden})
        outputs.append(value)
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def test_active_transform_forward_step_and_native_explicit_onnx(tmp_path):
    torch.manual_seed(5)
    stats = _stats(tmp_path)
    model = WNN33GRUForecaster(
        n_features=6,
        d_model=8,
        n_layers=2,
        n_outputs=2,
        input_transform={"kind": "standardize", "stats": str(stats)},
    ).eval()
    rng = np.random.default_rng(7)
    raw = torch.from_numpy(rng.normal(size=(1, 40, 6)).astype(np.float32))
    batch, _ = model(raw)
    hidden = None
    stepped = []
    for index in range(raw.shape[1]):
        value, hidden = model.step(raw[:, index], hidden)
        stepped.append(value)
    torch.testing.assert_close(batch, torch.stack(stepped, dim=1), atol=1e-5, rtol=1e-5)

    native_path = tmp_path / "native.onnx"
    explicit_path = tmp_path / "explicit.onnx"
    export_onnx(model, native_path, {"competition": "wnn33"}, cell="native")
    export_onnx(model, explicit_path, {"competition": "wnn33"}, cell="explicit")
    native = _onnx_steps(native_path, raw[0].numpy())
    explicit = _onnx_steps(explicit_path, raw[0].numpy())
    np.testing.assert_allclose(native, batch.numpy().reshape(-1, 2), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(explicit, native, atol=1e-5, rtol=1e-5)
    for path in (native_path, explicit_path):
        onnx.checker.check_model(onnx.load(path))
        graph = onnx.load(path)
        assert any(node.op_type == "Sub" for node in graph.graph.node)
        assert any(node.op_type == "Div" for node in graph.graph.node)

    explicit_model = ExplicitWNN33GRUForecaster.from_native(model).eval()
    torch.testing.assert_close(explicit_model.input_center, model.input_center)
    torch.testing.assert_close(explicit_model.input_scale, model.input_scale)
    explicit_pred, _ = explicit_model(raw[:, 0], torch.zeros((2, 1, 8)))
    torch.testing.assert_close(explicit_pred, stepped[0], atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_active_transform_native_and_explicit_int8_are_finite(tmp_path):
    torch.manual_seed(6)
    stats = _stats(tmp_path)
    model = WNN33GRUForecaster(6, 8, 2, 2, input_transform={"kind": "robust_tanh", "stats": str(stats), "soft_clip": 3.0}).eval()
    for cell in ("native", "explicit"):
        fp32 = tmp_path / f"{cell}.onnx"
        int8 = tmp_path / f"{cell}_int8.onnx"
        export_onnx(model, fp32, {"competition": "wnn33"}, cell=cell)
        quantize_onnx_int8(fp32, int8)
        prediction = _onnx_steps(int8, np.random.default_rng(8).normal(size=(12, 6)).astype(np.float32))
        assert np.isfinite(prediction).all()


def test_active_checkpoint_roundtrip_does_not_need_json(tmp_path):
    torch.manual_seed(9)
    stats = _stats(tmp_path)
    model = WNN33GRUForecaster(6, 8, 2, 2, input_transform={"kind": "robust_tanh", "stats": str(stats), "soft_clip": 3.0}).eval()
    path = tmp_path / "model.pt"
    save_checkpoint(model, path)
    stats.unlink()
    loaded = load_checkpoint(path)
    assert loaded.input_transform == model.input_transform
    assert "input_center" in torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    x = torch.randn(1, 5, 6)
    torch.testing.assert_close(model(x)[0], loaded(x)[0], atol=0.0, rtol=0.0)


def test_standardize_floor_and_robust_tanh_control(tmp_path):
    stats = _stats(tmp_path, std=[0.0] * 6, mad=[0.0] * 6)
    standard = WNN33GRUForecaster(6, 8, 1, 2, input_transform={"kind": "standardize", "stats": str(stats)}).eval()
    transformed = standard._transform_inputs(torch.full((2, 3, 6), 1e30))
    assert torch.isfinite(transformed).all()

    robust = WNN33GRUForecaster(
        6,
        8,
        1,
        2,
        input_transform={"kind": "robust_tanh", "center": [0.0] * 6, "scale": [1.0] * 6, "soft_clip": 3.0},
    ).eval()
    values = torch.tensor([[-100.0, -1.0, 0.0, 1.0, 100.0, 0.0]])
    transformed = robust._transform_inputs(values)
    assert torch.all(torch.diff(transformed[0, :5]) >= 0)
    assert float(transformed.abs().max()) <= 3.0


def test_old_q05_checkpoint_still_matches_its_onnx():
    checkpoint = Path("runs/gpu_gru128_wmse_all_q05/model.pt")
    onnx_path = Path("runs/gpu_gru128_wmse_all_q05/model.onnx")
    if not checkpoint.exists() or not onnx_path.exists():
        pytest.skip("corrida GPU q05 no disponible")
    model = load_checkpoint(checkpoint).eval()
    raw = np.random.default_rng(10).normal(size=(16, 112)).astype(np.float32)
    hidden = None
    torch_predictions = []
    for row in raw:
        prediction, hidden = model.step(torch.from_numpy(row[None]), hidden)
        torch_predictions.append(prediction.detach().numpy())
    onnx_predictions = _onnx_steps(onnx_path, raw, d_model=128, n_layers=2)
    np.testing.assert_allclose(onnx_predictions, np.concatenate(torch_predictions), atol=1e-5, rtol=1e-5)


def test_per_sequence_wmse_single_sequence_and_unequal_masses():
    pred = torch.zeros((1, 2, 2))
    target = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    mask = torch.ones((1, 2), dtype=torch.bool)
    batch = _batch_loss(pred, target, mask, "wmse")
    per_sequence = _batch_loss(pred, target, mask, "wmse", sequence_loss="per_sequence_wmse")
    torch.testing.assert_close(batch, per_sequence)

    target = torch.tensor([[[1.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [0.0, 0.0]]])
    pred = torch.zeros_like(target)
    mask = torch.ones((2, 2), dtype=torch.bool)
    batch = _batch_loss(pred, target, mask, "wmse")
    per_sequence = _batch_loss(pred, target, mask, "wmse", sequence_loss="per_sequence_wmse")
    torch.testing.assert_close(per_sequence, torch.tensor(2.5))
    assert not torch.equal(batch, per_sequence)


@torch.no_grad()
def test_standardize_tanh_matches_standardize_inside_and_is_bounded(tmp_path):
    """standardize_tanh usa media/desvío globales (no MAD: 37 columnas del libro tienen MAD = 0) y comprime sólo la cola."""
    stats = _stats(tmp_path, std=[0.5] * 6, mad=[0.0] * 6)
    standard = WNN33GRUForecaster(6, 8, 2, 2, input_transform={"kind": "standardize", "stats": str(stats)}).eval()
    soft = WNN33GRUForecaster(6, 8, 2, 2, input_transform={"kind": "standardize_tanh", "stats": str(stats)}).eval()
    assert soft.input_transform["soft_clip"] == 6.0
    assert torch.equal(soft.input_center, standard.input_center) and torch.equal(soft.input_scale, standard.input_scale)
    x = standard.input_center + torch.randn(2, 5, 6) * 0.01  # |z| ≲ 0,1: la compresión tanh es despreciable
    torch.testing.assert_close(soft._transform_inputs(x), standard._transform_inputs(x), atol=1e-4, rtol=1e-4)
    spikes = torch.tensor([[-1e3, -3.0, 0.0, 3.0, 1e3, 0.0]])
    out = soft._transform_inputs(spikes)
    assert torch.all(torch.diff(out[0, :5]) > 0) and float(out.abs().max()) <= 6.0

    soft.load_state_dict(standard.state_dict())
    explicit = ExplicitWNN33GRUForecaster.from_native(soft).eval()
    seq = torch.randn(1, 12, 6) * 2.0
    pred_forward, _ = soft(seq)
    h = None
    steps = []
    for t in range(seq.shape[1]):
        p, h = soft.step(seq[:, t], h)
        steps.append(p)
    torch.testing.assert_close(pred_forward, torch.stack(steps, dim=1), atol=1e-6, rtol=1e-5)
    h_explicit = torch.zeros((2, 1, 8))
    explicit_steps = []
    for t in range(seq.shape[1]):
        p_explicit, h_explicit = explicit(seq[:, t], h_explicit)
        explicit_steps.append(p_explicit)
    torch.testing.assert_close(pred_forward, torch.stack(explicit_steps, dim=1), atol=1e-5, rtol=1e-5)
    path = tmp_path / "soft.onnx"
    export_onnx(soft, path, {"competition": "wnn33"}, cell="explicit")
    pred_onnx = _onnx_steps(path, seq[0].numpy().astype(np.float32))
    np.testing.assert_allclose(pred_forward[0].numpy(), pred_onnx, atol=1e-5, rtol=1e-5)


def test_per_sequence_target_and_global_mass_reductions():
    """per_sequence_target normaliza por (secuencia, target); global_mass reproduce la wMSE de la secuencia completa al sumar trozos."""
    torch.manual_seed(3)
    B, T, K = 3, 8, 2
    pred = torch.randn(B, T, K)
    target = torch.randn(B, T, K) * 1.5
    target[1, :, 1] *= 4.0  # el target 1 de la secuencia 1 tiene mucha más masa
    mask = torch.ones(B, T, dtype=torch.bool)
    seq = _batch_loss(pred, target, mask, "wmse", sequence_loss="per_sequence_wmse")
    seq_t = _batch_loss(pred, target, mask, "wmse", sequence_loss="per_sequence_target_wmse")
    assert not torch.isclose(seq, seq_t), "con masas distintas por target las dos reducciones deben diferir"
    # con masas iguales por target coinciden
    sym = target.clone(); sym[..., 1] = sym[..., 0]
    a = _batch_loss(pred, sym, mask, "wmse", sequence_loss="per_sequence_wmse")
    b = _batch_loss(pred, sym, mask, "wmse", sequence_loss="per_sequence_target_wmse")
    torch.testing.assert_close(a, b)
    # global_mass: la media de los trozos (escalados por n_chunks) iguala per_sequence_target sobre la secuencia entera
    y = torch.clamp(target, -2.0, 2.0)
    full_mass = (y.abs() * mask.float().unsqueeze(-1)).sum(dim=1)
    n_chunks = 2
    chunks = [
        _batch_loss(pred[:, s:s + 4], target[:, s:s + 4], mask[:, s:s + 4], "wmse", sequence_loss="global_mass_wmse", full_mass=full_mass, n_chunks=n_chunks)
        for s in (0, 4)
    ]
    torch.testing.assert_close(sum(chunks) / n_chunks, seq_t, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        _batch_loss(pred, target, mask, "wmse", sequence_loss="global_mass_wmse")
