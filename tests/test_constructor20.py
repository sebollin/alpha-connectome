import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster
from alfa_connectome.models.interacciones import CrossLagInteractions
from alfa_connectome.train_wnn33 import quantize_onnx_int8


CFG = {"mode": "retardado", "rank": 4, "lags": [1, 4, 16, 64], "init_scale": 0.02}


class _StepWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, h0, cross_lag_state0):
        prediction, h1, cross_lag_state1 = self.model.step(features, h0, cross_lag_state=cross_lag_state0)
        return prediction, h1, cross_lag_state1


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _export_step(model, path):
    wrapper = _StepWrapper(model).eval()
    features = torch.zeros((1, 112), dtype=torch.float32)
    hidden = torch.zeros((2, 1, 8), dtype=torch.float32)
    cross_state = torch.zeros((1, model.cross_lag_state_dim), dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (features, hidden, cross_state),
        str(path),
        input_names=["features", "h0", "cross_lag_state0"],
        output_names=["prediction", "h1", "cross_lag_state1"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))


def _run_onnx(path, values, state_dim):
    session = ort.InferenceSession(str(path), sess_options=_options(), providers=["CPUExecutionProvider"])
    hidden = np.zeros((2, 1, 8), dtype=np.float32)
    cross_state = np.zeros((1, state_dim), dtype=np.float32)
    predictions = []
    for row in values:
        prediction, hidden, cross_state = session.run(
            None,
            {"features": row[None], "h0": hidden, "cross_lag_state0": cross_state},
        )
        predictions.append(prediction)
    return np.concatenate(predictions, axis=0), cross_state


@torch.no_grad()
def test_cross_lag_formula_forward_step_reset_and_state():
    module = CrossLagInteractions(mode="retardado", rank=1, lags=[1, 4, 16, 64], init_scale=0.02).eval()
    with torch.no_grad():
        module.a.fill_(1.0)
        module.b.fill_(1.0)
    x = torch.zeros((1, 70, 112))
    x[:, :, 0:44] = 2.0
    x[:, :, 52:96] = torch.arange(70, dtype=torch.float32).reshape(1, 70, 1)
    values, final_state = module(x)
    # t=5 uses delta at t=4 for k=1, and at t=1 for k=4; both are one channel-wise step.
    assert values.shape == (1, 70, 4)
    torch.testing.assert_close(values[0, 5], torch.tensor([3872.0, 3872.0, 0.0, 0.0]))
    state = module.initial_state(1, dtype=x.dtype)
    stepped = []
    for row in x[0]:
        value, state = module.step(row[None], state)
        stepped.append(value)
    torch.testing.assert_close(values[0], torch.cat(stepped), atol=0.0, rtol=0.0)
    torch.testing.assert_close(final_state, state, atol=0.0, rtol=0.0)
    reset_values, reset_state = module(x[:, :3])
    again_values, again_state = module(x[:, :3], module.initial_state(1, dtype=x.dtype))
    torch.testing.assert_close(reset_values, again_values, atol=0.0, rtol=0.0)
    torch.testing.assert_close(reset_state, again_state, atol=0.0, rtol=0.0)


@torch.no_grad()
def test_model_forward_step_explicit_and_causality_with_control_positive():
    torch.manual_seed(2001)
    model = WNN33GRUForecaster(112, 8, 2, 2, cross_lag=CFG).eval()
    values = torch.from_numpy(np.random.default_rng(2002).normal(size=(1, 320, 112)).astype(np.float32))
    batch_prediction, _, batch_state = model(values)
    hidden = None
    cross_state = None
    stepped = []
    for row in values[0]:
        prediction, hidden, cross_state = model.step(row[None], hidden, cross_lag_state=cross_state)
        stepped.append(prediction)
    torch.testing.assert_close(batch_prediction, torch.cat(stepped, dim=0).unsqueeze(0), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(batch_state, cross_state, atol=2e-5, rtol=2e-5)

    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    explicit_hidden = torch.zeros((2, 1, 8))
    explicit_state = torch.zeros((1, model.cross_lag_state_dim))
    explicit_values = []
    for row in values[0]:
        prediction, explicit_hidden, explicit_state = explicit.step(row[None], explicit_hidden, cross_lag_state=explicit_state)
        explicit_values.append(prediction)
    torch.testing.assert_close(batch_prediction[0], torch.cat(explicit_values), atol=3e-5, rtol=3e-5)

    future_changed = values.clone()
    future_changed[:, 160:] += 50.0
    changed_prediction = model(future_changed)[0]
    torch.testing.assert_close(batch_prediction[:, :160], changed_prediction[:, :160], atol=2e-5, rtol=2e-5)

    # Control positivo: una rama que mezcla la media futura rompe el prefijo causal.
    leaked = values + 0.01 * values.mean(dim=1, keepdim=True)
    leaked_prediction = model(leaked)[0]
    assert not torch.allclose(batch_prediction[:, :160], leaked_prediction[:, :160], atol=2e-5, rtol=2e-5)


@torch.no_grad()
def test_cross_lag_explicit_onnx_and_int8_finite(tmp_path):
    torch.manual_seed(2003)
    model = WNN33GRUForecaster(112, 8, 2, 2, cross_lag=CFG).eval()
    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    values = np.random.default_rng(2004).normal(size=(300, 112)).astype(np.float32)
    fp32 = tmp_path / "xlag_explicit.onnx"
    int8 = tmp_path / "xlag_explicit_int8.onnx"
    _export_step(explicit, fp32)
    quantize_onnx_int8(fp32, int8)
    expected = []
    hidden = torch.zeros((2, 1, 8))
    state = torch.zeros((1, model.cross_lag_state_dim))
    for row in torch.from_numpy(values):
        prediction, hidden, state = explicit.step(row[None], hidden, cross_lag_state=state)
        expected.append(prediction.numpy())
    expected = np.concatenate(expected, axis=0)
    actual, final_state = _run_onnx(fp32, values, model.cross_lag_state_dim)
    actual_int8, final_state_int8 = _run_onnx(int8, values[:32], model.cross_lag_state_dim)
    np.testing.assert_allclose(actual, expected, atol=4e-5, rtol=4e-5)
    assert np.isfinite(actual_int8).all()
    assert np.isfinite(final_state).all() and np.isfinite(final_state_int8).all()
    np.testing.assert_allclose(final_state, state.numpy(), atol=4e-5, rtol=4e-5)
