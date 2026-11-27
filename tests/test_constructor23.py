import numpy as np
import onnxruntime as ort
import pytest
import torch
from pathlib import Path

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8, wnn33_direct_gru


POS_CFG = {"pos": True}
EMA_ONLY_CFG = {"ema": {"features": [110], "alphas": [0.02, 0.005]}}
EMA_CFG = {"pos": True, "ema": {"features": [110], "alphas": [0.02, 0.005]}}
LAG_CFG = {"lags": {"features": [110], "steps": [2, 4]}}
EVENT_CFG = {
    "event_clock": {
        "features": [52, 63, 74, 85, 22, 33, 48, 49],
        "ring_size": 8,
        "center": [0.0] * 25,
        "scale": [1.0] * 25,
    }
}


def _ort_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _run_onnx(path, values, reset_at=None):
    session = ort.InferenceSession(str(path), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    feeds = {
        item.name: np.zeros(tuple(int(value) for value in item.shape), dtype=np.float32)
        for item in session.get_inputs()
    }
    predictions = []
    for index, row in enumerate(values):
        if reset_at is not None and index == reset_at:
            for item in session.get_inputs()[1:]:
                feeds[item.name].fill(0.0)
        feeds["features"] = row[None]
        outputs = session.run(None, feeds)
        predictions.append(outputs[0])
        for item, state in zip(session.get_inputs()[1:], outputs[1:]):
            feeds[item.name] = state
    return np.concatenate(predictions, axis=0), session


@torch.no_grad()
def test_extra_inputs_forward_step_tbptt_explicit_and_reset(tmp_path):
    torch.manual_seed(2301)
    model = WNN33GRUForecaster(112, 8, 2, 2, extra_inputs=EMA_CFG).eval()
    values = torch.from_numpy(np.random.default_rng(2302).normal(size=(1, 2_000, 112)).astype(np.float32))
    expected, _, expected_state = model(values)

    hidden = None
    extra_state = None
    stepped = []
    for row in values[0]:
        prediction, hidden, extra_state = model.step(row[None], hidden, extra_state=extra_state)
        stepped.append(prediction)
    torch.testing.assert_close(expected[0], torch.cat(stepped), atol=1e-5, rtol=1e-5)

    chunk_hidden = None
    chunk_state = None
    chunks = []
    for start in range(0, values.shape[1], 257):
        result = model(values[:, start : start + 257], chunk_hidden, extra_state0=chunk_state)
        chunks.append(result[0])
        chunk_hidden, chunk_state = result[1], result[2]
    torch.testing.assert_close(expected, torch.cat(chunks, dim=1), atol=1e-5, rtol=1e-5)

    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    explicit_hidden = torch.zeros((2, 1, 8))
    explicit_state = explicit.initial_extra_state(1, dtype=torch.float32)
    explicit_predictions = []
    for row in values[0]:
        prediction, explicit_hidden, explicit_state = explicit.step(
            row[None], explicit_hidden, extra_state=explicit_state
        )
        explicit_predictions.append(prediction)
    torch.testing.assert_close(expected[0], torch.cat(explicit_predictions), atol=1e-5, rtol=1e-5)

    fp32 = tmp_path / "extra.onnx"
    int8 = tmp_path / "extra_int8.onnx"
    export_onnx(model, fp32, {"test": "constructor23"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(fp32, int8)
    actual, session = _run_onnx(fp32, values[0].numpy())
    np.testing.assert_allclose(actual, torch.cat(explicit_predictions).numpy(), atol=1e-5, rtol=1e-5)
    reset_expected = torch.cat(
        [
            model(values[:, :1_000])[0],
            model(
                values[:, 1_000:],
                torch.zeros((2, 1, 8)),
                extra_state0=model.initial_extra_state(1, dtype=torch.float32),
            )[0],
        ],
        dim=1,
    )
    reset_actual, _ = _run_onnx(fp32, values[0].numpy(), reset_at=1_000)
    np.testing.assert_allclose(reset_actual, reset_expected.numpy()[0], atol=1e-5, rtol=1e-5)
    int8_actual, _ = _run_onnx(int8, values[0, :64].numpy())
    assert np.isfinite(int8_actual).all()
    assert [(item.name, item.shape) for item in session.get_inputs()][-2:] == [
        ("extra_state0_0", [1, 1]),
        ("extra_state0_1", [1, 2]),
    ]

    first, _ = _run_onnx(fp32, values[0, :80].numpy())
    second, _ = _run_onnx(fp32, values[0, :80].numpy())
    np.testing.assert_array_equal(first, second)
    assert [tuple(value.shape) for value in expected_state] == [(1, 1), (1, 2)]


@torch.no_grad()
def test_extra_inputs_causal_control_and_ema_state_shape():
    torch.manual_seed(2303)
    model = WNN33GRUForecaster(
        112,
        8,
        1,
        2,
        extra_inputs=EMA_CFG,
    ).eval()
    values = torch.from_numpy(np.random.default_rng(2304).normal(size=(1, 30, 112)).astype(np.float32))
    prediction, _, state = model(values)
    changed = values.clone()
    changed[:, 15:] += 50.0
    changed_prediction = model(changed)[0]
    torch.testing.assert_close(prediction[:, :15], changed_prediction[:, :15], atol=1e-6, rtol=1e-6)
    assert [tuple(item.shape) for item in state] == [(1, 1), (1, 2)]
    extra, _ = model.extra_inputs(values[:, :2], model.initial_extra_state(1, dtype=torch.float32))
    assert extra[0, 0, 0].item() == 0.0
    assert extra[0, 1, 0].item() == pytest.approx(1.0 / 20_000.0)
    assert not torch.equal(extra[0, 0, 1:], extra[0, 1, 1:])


@torch.no_grad()
def test_extra_inputs_pos_only_is_opt_in_and_has_one_state():
    torch.manual_seed(2307)
    model = WNN33GRUForecaster(112, 8, 1, 2, extra_inputs=POS_CFG).eval()
    values = torch.randn(1, 12, 112)
    prediction, _, state = model(values)
    assert prediction.shape == (1, 12, 2)
    assert [tuple(item.shape) for item in state] == [(1, 1)]
    assert model.extra_inputs.output_dim == 1
    assert model.extra_inputs.state_shapes == ((1,),)
    ema_only = WNN33GRUForecaster(112, 8, 1, 2, extra_inputs=EMA_ONLY_CFG).eval()
    _, _, ema_state = ema_only(values)
    assert [tuple(item.shape) for item in ema_state] == [(1, 2)]


@torch.no_grad()
def test_extra_inputs_lags_remain_supported_but_are_not_default():
    model = WNN33GRUForecaster(112, 8, 1, 2, extra_inputs=LAG_CFG).eval()
    assert model.extra_inputs_config == {"pos": False, "lags": {"features": [110], "steps": [2, 4]}}
    assert model.extra_inputs.state_shapes == ((4, 1),)  # r3: FIFO sólo de las features listadas
    values = torch.zeros(1, 3, 112)
    values[0, 0, 110] = 3.0
    values[0, 1, 110] = 5.0
    extra, state = model.extra_inputs.step(values[:, 0], model.initial_extra_state(1, dtype=torch.float32))
    assert extra.shape == (1, 4)
    torch.testing.assert_close(extra, torch.tensor([[0.0, 3.0, 0.0, 3.0]]))
    extra, state = model.extra_inputs.step(values[:, 1], state)
    torch.testing.assert_close(extra, torch.tensor([[0.0, 5.0, 0.0, 5.0]]))
    extra, _ = model.extra_inputs.step(values[:, 2], state)
    torch.testing.assert_close(extra, torch.tensor([[3.0, -3.0, 0.0, 0.0]]))


@torch.no_grad()
def test_event_clock_is_causal_ring_innovation_and_step_equivalent(tmp_path):
    torch.manual_seed(2310)
    model = WNN33GRUForecaster(112, 8, 1, 2, extra_inputs=EVENT_CFG).eval()
    values = torch.zeros(1, 12, 112)
    values[0, 3:8, 0] = 2.0
    values[0, 5, 52] = 3.0
    values[0, 8:10, 0] = 5.0
    values[0, 9, 22] = -4.0
    expected, _, expected_state = model(values)
    hidden = None
    event_state = None
    stepped = []
    for row in values[0]:
        prediction, hidden, event_state = model.step(row[None], hidden, extra_state=event_state)
        stepped.append(prediction)
    torch.testing.assert_close(expected[0], torch.cat(stepped), atol=1e-6, rtol=1e-6)
    extra, _ = model.extra_inputs(values, model.initial_extra_state(1, dtype=torch.float32))
    assert tuple(extra.shape) == (1, 12, 25)
    assert tuple(expected_state[0].shape) == (1, 27)
    # Control positivo: el cambio de i0_p0 activa el salto y el anillo queda retenido entre eventos.
    assert extra[0, 3, 0].item() == pytest.approx(2.0)
    torch.testing.assert_close(extra[0, 3, :16], extra[0, 7, :16], atol=0.0, rtol=0.0)
    assert extra[0, 5, 16].item() == pytest.approx(3.0)
    assert extra[0, 7, 16].item() == pytest.approx(0.0)
    assert extra[0, 9, 20].item() == pytest.approx(-4.0)
    assert extra[0, 7, 24].item() > extra[0, 3, 24].item()

    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    fp32 = tmp_path / "event_clock_constructor23.onnx"
    export_onnx(model, fp32, {"test": "event_clock"}, cell="explicit", separate_states=True)
    actual, _ = _run_onnx(fp32, values[0].numpy())
    np.testing.assert_allclose(actual, expected[0].numpy(), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_absent_extra_inputs_is_the_historical_model_bit_for_bit():
    torch.manual_seed(2305)
    historical = WNN33GRUForecaster(112, 8, 2, 2).eval()
    torch.manual_seed(2305)
    explicit_none = WNN33GRUForecaster(112, 8, 2, 2, extra_inputs=None).eval()
    values = torch.from_numpy(np.random.default_rng(2306).normal(size=(1, 40, 112)).astype(np.float32))
    old_prediction, old_hidden = historical(values)
    new_prediction, new_hidden = explicit_none(values)
    assert "extra_inputs" not in explicit_none.config
    torch.testing.assert_close(old_prediction, new_prediction, atol=0.0, rtol=0.0)
    torch.testing.assert_close(old_hidden, new_hidden, atol=0.0, rtol=0.0)


def test_direct_gru_factory_rejects_unknown_extra_inputs_keys():
    with pytest.raises(ValueError, match="extra_inputs tiene claves desconocidas"):
        wnn33_direct_gru({"extra_inputs": {"unknown": True}})
    with pytest.raises(ValueError, match="extra_inputs.lags tiene claves desconocidas"):
        wnn33_direct_gru({"extra_inputs": {"lags": {"features": [110], "steps": [8], "oops": 1}}})
    with pytest.raises(ValueError, match="extra_inputs.ema tiene claves desconocidas"):
        wnn33_direct_gru({"extra_inputs": {"ema": {"features": [110], "alphas": [0.02], "oops": 1}}})
