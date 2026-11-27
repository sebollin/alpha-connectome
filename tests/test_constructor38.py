import numpy as np
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8


TAPS = {"lags": [8, 64, 256], "columns": [110], "pred_ema": 0.05}
SPLIT = {"tau": 256}


def _step(model, row, hidden, state):
    if model.has_head_taps:
        result = model.step(row, hidden, head_taps_state=state)
    else:
        result = model.step(row, hidden, head_split_state=state)
    return result[0], result[1], result[2]


@pytest.mark.parametrize("key, config", [("head_taps", TAPS), ("head_split", SPLIT)])
def test_constructor38_init_reproduces_historical_head(key, config):
    torch.manual_seed(3801)
    historical = WNN33GRUForecaster(112, 8, 2, 2).eval()
    torch.manual_seed(3801)
    candidate = WNN33GRUForecaster(112, 8, 2, 2, **{key: config}).eval()
    x = torch.randn(1, 80, 112)
    expected = historical(x)[0]
    actual = candidate(x)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("key, config", [("head_taps", TAPS), ("head_split", SPLIT)])
def test_constructor38_forward_equals_step(key, config):
    torch.manual_seed(3802)
    model = WNN33GRUForecaster(112, 8, 2, 2, **{key: config}).eval()
    x = torch.randn(1, 320, 112)
    expected = model(x)
    hidden = torch.zeros(2, 1, 8)
    state = None
    predictions = []
    for index in range(x.shape[1]):
        prediction, hidden, state = _step(model, x[:, index], hidden, state)
        predictions.append(prediction)
    torch.testing.assert_close(torch.stack(predictions, dim=1), expected[0], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(hidden, expected[1], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state, expected[2], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("key, config", [("head_taps", TAPS), ("head_split", SPLIT)])
def test_constructor38_explicit_fp32_matches_native(key, config):
    torch.manual_seed(3803)
    model = WNN33GRUForecaster(112, 8, 2, 2, **{key: config}).eval()
    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    x = torch.randn(1, 96, 112)
    hidden = torch.zeros(2, 1, 8)
    explicit_hidden = hidden.clone()
    state = None
    explicit_state = None
    for index in range(x.shape[1]):
        native_prediction, hidden, state = _step(model, x[:, index], hidden, state)
        if explicit.has_head_taps:
            result = explicit.step(x[:, index], explicit_hidden, head_taps_state=explicit_state)
        else:
            result = explicit.step(x[:, index], explicit_hidden, head_split_state=explicit_state)
        explicit_prediction, explicit_hidden, explicit_state = result[:3]
        torch.testing.assert_close(explicit_prediction, native_prediction, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(explicit_hidden, hidden, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(explicit_state, state, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("key, config", [("head_taps", TAPS), ("head_split", SPLIT)])
def test_constructor38_int8_is_finite(tmp_path, key, config):
    torch.manual_seed(3804)
    model = WNN33GRUForecaster(112, 8, 2, 2, **{key: config}).eval()
    fp32_path = tmp_path / f"{key}.onnx"
    int8_path = tmp_path / f"{key}_int8.onnx"
    export_onnx(model, fp32_path, {"test": "constructor38"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(fp32_path, int8_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(int8_path), sess_options=options, providers=["CPUExecutionProvider"])
    feeds = {
        item.name: np.zeros(tuple(int(value) for value in item.shape), dtype=np.float32)
        for item in session.get_inputs()
    }
    rng = np.random.default_rng(3804)
    for _ in range(64):
        feeds["features"] = rng.normal(size=(1, 112)).astype(np.float32)
        outputs = session.run(None, feeds)
        assert all(np.isfinite(value).all() for value in outputs)
        feeds = dict(zip([item.name for item in session.get_inputs()], outputs))


def test_constructor38_head_taps_buffer_is_fifo_from_zero():
    torch.manual_seed(3805)
    model = WNN33GRUForecaster(112, 8, 1, 2, head_taps=TAPS).eval()
    hidden = torch.zeros(1, 1, 8)
    state = None
    values = []
    for index in range(256):
        row = torch.zeros(1, 112)
        row[0, 110] = float(index + 1)
        _, hidden, state = _step(model, row, hidden, state)
        values.append(float(index + 1))
        expected = np.zeros(256, dtype=np.float32)
        recent = np.asarray(values[-256:], dtype=np.float32)
        expected[-len(recent):] = recent
        np.testing.assert_array_equal(state[0, :256].detach().numpy(), expected)
    assert torch.equal(state[:, :256].detach(), torch.arange(1, 257, dtype=torch.float32).reshape(1, 256))
