import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import CachedTCN, LagMLP, load_checkpoint, save_checkpoint
from alfa_connectome.train_wnn33 import _forward_training_chunk, export_onnx, quantize_onnx_int8


def _ort_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _onnx_steps(path, values, state_shape):
    session = ort.InferenceSession(str(path), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    state = np.zeros(state_shape, dtype=np.float32)
    predictions = []
    for row in values:
        prediction, state = session.run(None, {"features": row[None], "state_in": state})
        predictions.append(prediction)
    return np.concatenate(predictions, axis=0), state


@pytest.mark.parametrize("model_cls,width", [(CachedTCN, 32), (CachedTCN, 64), (LagMLP, 32)])
@torch.no_grad()
def test_cached_window_forward_step_onnx_and_chunk_boundaries(tmp_path, model_cls, width):
    torch.manual_seed(90 + width)
    model = model_cls(width=width).eval()
    values = torch.from_numpy(np.random.default_rng(91 + width).normal(size=(1, 4500, 112)).astype(np.float32))

    expected, expected_state = model(values)
    state = None
    chunks = []
    for start in range(0, values.shape[1], 2000):
        prediction, state = model(values[:, start : start + 2000], state)
        chunks.append(prediction)
        state = state.detach()
    torch.testing.assert_close(expected, torch.cat(chunks, dim=1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(expected_state, state, atol=2e-5, rtol=2e-5)

    state = None
    steps = []
    for index in range(values.shape[1]):
        prediction, state = model.step(values[:, index], state)
        steps.append(prediction)
    torch.testing.assert_close(expected, torch.stack(steps, dim=1), atol=2e-5, rtol=2e-5)

    path = tmp_path / f"{model_cls.__name__}_{width}.onnx"
    export_onnx(model, path, {"competition": "wnn33", "constructor": "9"})
    onnx.checker.check_model(onnx.load(path))
    ort_prediction, ort_state = _onnx_steps(path, values[0].numpy(), (1, *model.state_shape))
    np.testing.assert_allclose(ort_prediction, expected.numpy().reshape(-1, 2), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(ort_state, expected_state.numpy(), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("model_cls,width", [(CachedTCN, 64), (LagMLP, 32)])
@torch.no_grad()
def test_cached_window_is_causal_and_future_leak_control_fails(model_cls, width):
    torch.manual_seed(101 + width)
    model = model_cls(width=width).eval()
    values = torch.randn(1, 4500, 112)
    perturbed = values.clone()
    perturbed[:, 3000:] += 60.0
    baseline = model(values)[0]
    future_changed = model(perturbed)[0]
    torch.testing.assert_close(baseline[:, :3000], future_changed[:, :3000], atol=2e-5, rtol=2e-5)

    # Control positivo: una entrada deliberadamente contaminada con la media futura debe hacer fallar el detector.
    leaked = values.clone()
    leaked[:, :3000] += 0.1 * values[:, 3000:3001].expand(-1, 3000, -1)
    leaked_prediction = model(leaked)[0]
    assert not torch.allclose(baseline[:, :3000], leaked_prediction[:, :3000], atol=2e-5, rtol=2e-5)


@torch.no_grad()
def test_cached_window_controls_reset_and_parameter_state_counts(tmp_path):
    tcn = CachedTCN(width=64).eval()
    tcn_ctrl = CachedTCN(width=64, tcn_taps_delayed_zero=True).eval()
    lag = LagMLP().eval()
    lag_ctrl = LagMLP(lags_of_current_only=True).eval()
    assert sum(parameter.numel() for parameter in CachedTCN(width=32).parameters()) == 16_162
    assert sum(parameter.numel() for parameter in tcn.parameters()) == 56_898
    assert sum(parameter.numel() for parameter in lag.parameters()) == 44_898
    assert tcn.state_shape == (63, 64) and tcn.state_dim == 63 * 64
    assert lag.state_shape == (65, 32) and lag.state_dim == 65 * 32

    values = torch.randn(1, 100, 112)
    tcn_prediction = tcn(values)[0]
    ctrl_prediction = tcn_ctrl(values)[0]
    lag_prediction = lag(values)[0]
    lag_ctrl_prediction = lag_ctrl(values)[0]
    assert not torch.allclose(tcn_prediction, ctrl_prediction)
    assert not torch.allclose(lag_prediction, lag_ctrl_prediction)

    _, state = tcn(values[:, :20])
    reset_prediction, reset_state = tcn(values[:, :20], torch.zeros_like(state))
    fresh_prediction, fresh_state = tcn(values[:, :20])
    torch.testing.assert_close(reset_prediction, fresh_prediction, atol=0.0, rtol=0.0)
    torch.testing.assert_close(reset_state, fresh_state, atol=0.0, rtol=0.0)

    checkpoint = tmp_path / "cached.pt"
    save_checkpoint(lag, checkpoint, constructor=9)
    loaded = load_checkpoint(checkpoint)
    assert loaded.config == lag.config
    torch.testing.assert_close(loaded(values)[0], lag_prediction, atol=0.0, rtol=0.0)


@torch.no_grad()
def test_training_prefix_crops_loss_rows_and_keeps_state_transport():
    model = CachedTCN(width=32).eval()
    values = torch.randn(1, 4500, 112)
    expected, _ = model(values)
    first, state = model(values[:, :2000])
    result = _forward_training_chunk(model, values, 2000, 4000, state.detach(), None, None)
    assert result[0].shape == (1, 2000, 2)
    torch.testing.assert_close(first, expected[:, :2000], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(result[0], expected[:, 2000:4000], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("model", [CachedTCN(width=32), LagMLP()])
@torch.no_grad()
def test_cached_window_optional_int8_export_is_finite(tmp_path, model):
    fp32 = tmp_path / f"{model.config['architecture']}.onnx"
    int8 = tmp_path / f"{model.config['architecture']}_int8.onnx"
    export_onnx(model.eval(), fp32, {"competition": "wnn33"})
    quantize_onnx_int8(fp32, int8)
    prediction, _ = _onnx_steps(int8, np.random.default_rng(13).normal(size=(8, 112)).astype(np.float32), (1, *model.state_shape))
    assert np.isfinite(prediction).all()
