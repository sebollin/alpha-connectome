import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import (
    BatchedEnsembleGRU,
    ExplicitWNN33GRUForecaster,
    WNN33GRUForecaster,
    _event_step_impl,
)
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8


EVENT = {"stats": "configs/input_stats_wnn33.json"}


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _run_onnx(path, values):
    session = ort.InferenceSession(str(path), sess_options=_options(), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    states = {item.name: np.zeros(tuple(int(dim) for dim in item.shape), dtype=np.float32) for item in inputs[1:]}
    outputs = []
    for row in values:
        feed = {"features": row[None], **states}
        result = session.run(None, feed)
        outputs.append(result[0])
        for input_item, state_value in zip(inputs[1:], result[1:]):
            states[input_item.name] = state_value
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def test_event_forward_step_and_chunk_boundary_native_explicit_int8(tmp_path):
    torch.manual_seed(70)
    model = WNN33GRUForecaster(112, 8, 2, 2, event_coordinates=EVENT).eval()
    values = torch.from_numpy(np.random.default_rng(70).normal(size=(1, 4500, 112)).astype(np.float32))
    expected, _, final_event = model(values)

    hidden = None
    event_state = None
    stepped = []
    for index in range(values.shape[1]):
        prediction, hidden, event_state = model.step(values[:, index], hidden, None, event_state)
        stepped.append(prediction)
    torch.testing.assert_close(expected, torch.stack(stepped, dim=1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(final_event, event_state, atol=2e-5, rtol=2e-5)

    hidden = None
    event_state = None
    chunked = []
    for start in range(0, values.shape[1], 2000):
        prediction, hidden, event_state = model(values[:, start : start + 2000], hidden, None, event_state)
        chunked.append(prediction)
        hidden = hidden.detach()
        event_state = event_state.detach()
    torch.testing.assert_close(expected, torch.cat(chunked, dim=1), atol=2e-5, rtol=2e-5)

    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    explicit_hidden = torch.zeros((2, 1, 8))
    explicit_event = torch.zeros((1, model.event_state_dim))
    explicit_steps = []
    for index in range(values.shape[1]):
        prediction, explicit_hidden, explicit_event = explicit(
            values[:, index], explicit_hidden, None, explicit_event
        )
        explicit_steps.append(prediction)
    torch.testing.assert_close(expected[0], torch.cat(explicit_steps), atol=2e-5, rtol=2e-5)

    native_path = tmp_path / "event_native.onnx"
    explicit_path = tmp_path / "event_explicit.onnx"
    native_int8_path = tmp_path / "event_native_int8.onnx"
    explicit_int8_path = tmp_path / "event_explicit_int8.onnx"
    export_onnx(model, native_path, {"competition": "wnn33"}, cell="native")
    export_onnx(model, explicit_path, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(native_path, native_int8_path)
    quantize_onnx_int8(explicit_path, explicit_int8_path)

    native = _run_onnx(native_path, values[0].numpy())
    explicit_onnx = _run_onnx(explicit_path, values[0].numpy())
    np.testing.assert_allclose(native, expected[0].numpy(), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(explicit_onnx, native, atol=2e-5, rtol=2e-5)
    for path in (native_path, explicit_path, native_int8_path, explicit_int8_path):
        onnx.checker.check_model(onnx.load(path))
        assert np.isfinite(_run_onnx(path, values[0, :32].numpy())).all()


@torch.no_grad()
def test_event_prefix_is_causal_and_future_leak_control_fails():
    torch.manual_seed(71)
    model = WNN33GRUForecaster(112, 8, 2, 2, event_coordinates=EVENT).eval()
    values = torch.from_numpy(np.random.default_rng(71).normal(size=(1, 320, 112)).astype(np.float32))
    perturbed = values.clone()
    perturbed[:, 160:] += 60.0
    baseline = model(values)[0]
    future_changed = model(perturbed)[0]
    torch.testing.assert_close(baseline[:, :160], future_changed[:, :160], atol=2e-5, rtol=2e-5)

    # Control positivo: una rama que agrega la media de toda la secuencia al prefijo sí ve el futuro y debe fallar.
    leaked = values + 0.01 * values.mean(dim=1, keepdim=True)
    leaked_prediction = model(leaked)[0]
    assert not torch.allclose(baseline[:, :160], leaked_prediction[:, :160], atol=2e-5, rtol=2e-5)


@torch.no_grad()
def test_event_reset_threshold_and_ages_activate():
    cfg = {"center": [0.0] * 112, "scale": [1.0] * 112}
    model = WNN33GRUForecaster(112, 8, 1, 2, event_coordinates=cfg).eval()
    first = torch.zeros((1, 112))
    below = first.clone()
    below[:, 0] = 0.5
    above = below.clone()
    above[:, 0] = 1.6
    state = None
    values = []
    for row in (first, below, above):
        event, state = _event_step_impl(model, row, state)
        values.append(event)
    assert torch.equal(values[0], torch.zeros_like(values[0]))
    assert float(values[1][0, 32]) == pytest.approx(1.0 / 256.0, abs=1e-8)
    assert float(values[2][0, 32]) == 0.0
    assert float(state[0, -1]) == 1.0

    hidden = None
    event_state = None
    p1, hidden, event_state = model.step(first, hidden, None, event_state)
    p2, hidden, event_state = model.step(below, hidden, None, event_state)
    isolated_hidden = None
    isolated_event = None
    q1, isolated_hidden, isolated_event = model.step(first, isolated_hidden, None, isolated_event)
    q2, isolated_hidden, isolated_event = model.step(below, isolated_hidden, None, isolated_event)
    torch.testing.assert_close(torch.cat((p1, p2)), torch.cat((q1, q2)), atol=0.0, rtol=0.0)


@torch.no_grad()
def test_event_null_arm_matches_plain_initialization_and_real_first_row():
    seed = 72
    values = torch.from_numpy(np.random.default_rng(seed).normal(size=(1, 12, 112)).astype(np.float32))
    torch.manual_seed(seed)
    plain = WNN33GRUForecaster(112, 8, 2, 2).eval()
    torch.manual_seed(seed)
    null = WNN33GRUForecaster(112, 8, 2, 2, event_coordinates={**EVENT, "null_arm": True}).eval()
    torch.manual_seed(seed)
    real = WNN33GRUForecaster(112, 8, 2, 2, event_coordinates=EVENT).eval()
    plain_prediction = plain(values)[0]
    null_prediction = null(values)[0]
    real_first = real(values[:, :1])[0]
    torch.testing.assert_close(null_prediction, plain_prediction, atol=0.0, rtol=0.0)
    torch.testing.assert_close(real_first, plain_prediction[:, :1], atol=2e-5, rtol=2e-5)


@torch.no_grad()
def test_event_small_std_and_sixty_sd_spikes_are_finite():
    cfg = {"center": [0.0] * 112, "scale": [1e-3] * 112}
    model = WNN33GRUForecaster(112, 8, 2, 2, event_coordinates=cfg).eval()
    values = torch.zeros((1, 40, 112))
    values[:, 10, 0] = 0.06
    values[:, 11, 1] = -0.06
    prediction, _, event_state = model(values)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(event_state).all()


@torch.no_grad()
def test_batched_ensemble_copies_event_branch():
    members = []
    for seed in (73, 74):
        torch.manual_seed(seed)
        members.append(WNN33GRUForecaster(112, 8, 2, 2, event_coordinates=EVENT).eval())
    ensemble = BatchedEnsembleGRU.from_native(members).eval()
    ensemble_hidden = torch.zeros((2, 2, 8))
    ensemble_event = torch.zeros((1, members[0].event_state_dim))
    member_hidden = [torch.zeros((2, 1, 8)) for _ in members]
    member_event = [torch.zeros((1, members[0].event_state_dim)) for _ in members]
    rng = np.random.default_rng(73)
    for _ in range(15):
        row = torch.from_numpy(rng.normal(size=(1, 112)).astype(np.float32))
        actual, ensemble_hidden, ensemble_event = ensemble(row, ensemble_hidden, ensemble_event)
        expected = []
        for index, member in enumerate(members):
            value, member_hidden[index], member_event[index] = member.step(
                row, member_hidden[index], None, member_event[index]
            )
            expected.append(value)
        torch.testing.assert_close(actual, torch.stack(expected).mean(dim=0), atol=2e-5, rtol=2e-5)
