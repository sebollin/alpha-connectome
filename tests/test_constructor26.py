from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import (
    ExplicitWNN33GRUForecaster,
    WNN33GRUForecaster,
    load_checkpoint,
    save_checkpoint,
)
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8, wnn33_direct_gru


def _ort_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _run_onnx(path, values: np.ndarray, reset_at: int | None = None):
    session = ort.InferenceSession(str(path), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    feeds = {
        item.name: np.zeros(tuple(int(value) for value in item.shape), dtype=np.float32)
        for item in session.get_inputs()
    }
    predictions = []
    states = []
    for index, row in enumerate(values):
        if reset_at is not None and index == reset_at:
            for item in session.get_inputs()[1:]:
                feeds[item.name].fill(0.0)
        feeds["features"] = row[None]
        outputs = session.run(None, feeds)
        predictions.append(outputs[0])
        states.append(outputs[1:])
        for item, state in zip(session.get_inputs()[1:], outputs[1:]):
            feeds[item.name] = state
    return np.concatenate(predictions, axis=0), states, session


@torch.no_grad()
def test_integer_and_homogeneous_list_are_bitwise_compatible():
    torch.manual_seed(2601)
    historical = WNN33GRUForecaster(112, 8, 2, 2).eval()
    state = historical.state_dict()
    listed = WNN33GRUForecaster(112, [8, 8], 2, 2).eval()
    listed.load_state_dict(state, strict=True)
    values = torch.randn(1, 128, 112)
    old_prediction, old_hidden = historical(values)
    new_prediction, new_hidden = listed(values)
    assert listed.d_model == [8, 8]
    assert list(historical.state_dict()) == list(listed.state_dict())
    torch.testing.assert_close(old_prediction, new_prediction, atol=0.0, rtol=0.0)
    torch.testing.assert_close(old_hidden, new_hidden, atol=0.0, rtol=0.0)


@torch.no_grad()
def test_heterogeneous_forward_step_explicit_onnx_reset_and_int8(tmp_path):
    torch.manual_seed(2602)
    model = WNN33GRUForecaster(112, [16, 9], 2, 2).eval()
    values = np.random.default_rng(2603).normal(size=(2_000, 112)).astype(np.float32)
    tensor_values = torch.from_numpy(values)[None]
    expected, expected_state = model(tensor_values)
    assert [tuple(item.shape) for item in expected_state] == [(1, 16), (1, 9)]

    native_hidden = None
    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    explicit_hidden = None
    native_steps = []
    explicit_steps = []
    for row in tensor_values[0]:
        native_prediction, native_hidden = model.step(row[None], native_hidden)
        explicit_prediction, explicit_hidden = explicit.step(row[None], explicit_hidden)
        native_steps.append(native_prediction)
        explicit_steps.append(explicit_prediction)
    torch.testing.assert_close(expected[0], torch.cat(native_steps), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat(native_steps), torch.cat(explicit_steps), atol=1e-5, rtol=1e-5)
    assert [tuple(item.shape) for item in explicit_hidden] == [(1, 16), (1, 9)]

    fp32 = tmp_path / "heterogeneous.onnx"
    int8 = tmp_path / "heterogeneous_int8.onnx"
    export_onnx(model, fp32, {"test": "constructor26"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(fp32, int8)
    actual, onnx_states, session = _run_onnx(fp32, values)
    np.testing.assert_allclose(actual, torch.cat(explicit_steps).numpy(), atol=1e-5, rtol=1e-5)
    assert [(item.name, item.shape) for item in session.get_inputs()] == [
        ("features", [1, 112]),
        ("h0_0", [1, 16]),
        ("h0_1", [1, 9]),
    ]
    assert [(item.name, item.shape) for item in session.get_outputs()] == [
        ("prediction", [1, 2]),
        ("h1_0", [1, 16]),
        ("h1_1", [1, 9]),
    ]
    reset_actual, _, _ = _run_onnx(fp32, values, reset_at=1_000)
    reset_expected = torch.cat(
        [
            model(tensor_values[:, :1_000])[0],
            model(tensor_values[:, 1_000:], tuple(torch.zeros(1, width) for width in (16, 9)))[0],
        ],
        dim=1,
    )
    np.testing.assert_allclose(reset_actual, reset_expected.numpy()[0], atol=1e-5, rtol=1e-5)

    int8_actual, _, _ = _run_onnx(int8, values[:128])
    assert np.isfinite(int8_actual).all()
    assert all(np.isfinite(value).all() for state in onnx_states for value in state)


def test_heterogeneous_checkpoint_roundtrip_and_factory_validation(tmp_path):
    torch.manual_seed(2604)
    model = wnn33_direct_gru({"d_model": [8, 5], "n_layers": 2})
    checkpoint = tmp_path / "heterogeneous.pt"
    save_checkpoint(model, checkpoint)
    loaded = load_checkpoint(checkpoint)
    assert loaded.config["d_model"] == [8, 5]
    assert loaded.n_layers == 2
    with pytest.raises(ValueError, match=r"len\(model.d_model\)"):
        wnn33_direct_gru({"d_model": [8], "n_layers": 2})
    with pytest.raises(ValueError, match=r"len\(model.d_model\)"):
        wnn33_direct_gru({"d_model": [8, 5], "n_layers": 1})
    with pytest.raises(ValueError, match="positivos"):
        wnn33_direct_gru({"d_model": [8, 0], "n_layers": 2})
