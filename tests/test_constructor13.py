import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from alfa_connectome.models.gru import MinGRUForecaster, load_checkpoint, save_checkpoint
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensamblar_onnx import main as assemble_main  # noqa: E402


def _ort_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


@torch.no_grad()
def test_scan_step_chunks_causality_reset_and_parameter_count():
    torch.manual_seed(1301)
    model = MinGRUForecaster(d_model=8, n_layers=2).eval()
    values = torch.randn(1, 4500, 112)
    expected, expected_state = model(values)

    state = None
    chunks = []
    for start, stop in ((0, 733), (733, 2733), (2733, 4500)):
        prediction, state = model(values[:, start:stop], state)
        chunks.append(prediction)
        state = state.detach()
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state, expected_state, atol=2e-5, rtol=2e-5)

    state = torch.zeros(2, 1, 8)
    step_predictions = []
    for index in range(values.shape[1]):
        prediction, state = model.step(values[:, index], state)
        step_predictions.append(prediction)
    torch.testing.assert_close(torch.stack(step_predictions, dim=1), expected, atol=2e-5, rtol=2e-5)

    changed_future = values.clone()
    changed_future[:, 3000:] += 50.0
    future_prediction = model(changed_future)[0]
    torch.testing.assert_close(expected[:, :3000], future_prediction[:, :3000], atol=2e-5, rtol=2e-5)
    leaked_control = values.clone()
    leaked_control[:, :3000] += 0.1 * values[:, 3000:3001]
    assert not torch.allclose(expected[:, :3000], model(leaked_control)[0][:, :3000], atol=2e-5, rtol=2e-5)

    _, used_state = model(values[:, :20])
    reset_prediction, reset_state = model(values[:, :20], torch.zeros_like(used_state))
    fresh_prediction, fresh_state = model(values[:, :20])
    torch.testing.assert_close(reset_prediction, fresh_prediction, atol=0.0, rtol=0.0)
    torch.testing.assert_close(reset_state, fresh_state, atol=0.0, rtol=0.0)
    assert sum(parameter.numel() for parameter in MinGRUForecaster().parameters()) == 189_954


@torch.no_grad()
def test_min_gru_checkpoint_and_fp32_int8_onnx(tmp_path):
    torch.manual_seed(1302)
    model = MinGRUForecaster(d_model=8, n_layers=2).eval()
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(model, checkpoint)
    loaded = load_checkpoint(checkpoint)
    assert loaded.config == model.config

    fp32 = tmp_path / "mingru.onnx"
    int8 = tmp_path / "mingru_int8.onnx"
    export_onnx(model, fp32, {"competition": "wnn33", "constructor": "13"})
    quantize_onnx_int8(fp32, int8)
    onnx.checker.check_model(onnx.load(fp32))
    onnx.checker.check_model(onnx.load(int8))

    values = np.random.default_rng(1303).normal(size=(41, 112)).astype(np.float32)
    state = np.zeros((2, 1, 8), dtype=np.float32)
    fp32_session = ort.InferenceSession(str(fp32), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    int8_session = ort.InferenceSession(str(int8), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    torch_state = torch.zeros(2, 1, 8)
    fp32_predictions, int8_predictions = [], []
    for row in values:
        expected, torch_state = model.step(torch.from_numpy(row[None]), torch_state)
        fp32_output = fp32_session.run(None, {"features": row[None], "h0": state})
        int8_output = int8_session.run(None, {"features": row[None], "h0": state})
        np.testing.assert_allclose(fp32_output[0], expected.numpy(), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(fp32_output[1], torch_state.numpy(), atol=2e-5, rtol=2e-5)
        assert np.isfinite(int8_output[0]).all() and np.isfinite(int8_output[1]).all()
        fp32_predictions.append(fp32_output[0])
        int8_predictions.append(int8_output[0])
        state = fp32_output[1]
    assert np.isfinite(np.concatenate(fp32_predictions)).all()
    assert np.isfinite(np.concatenate(int8_predictions)).all()


@torch.no_grad()
def test_min_gru_onnx_ensemble_matches_member_average(tmp_path):
    runs = []
    models = []
    for index in range(2):
        torch.manual_seed(1310 + index)
        model = MinGRUForecaster(d_model=8, n_layers=2).eval()
        models.append(model)
        run = tmp_path / f"run{index}"
        run.mkdir()
        save_checkpoint(model, run / "model.pt")
        runs.append(str(run))

    output = tmp_path / "ensemble.onnx"
    assemble_main([runs[0], runs[1], "--out", str(output)])
    session = ort.InferenceSession(str(output), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    ensemble_state = np.zeros((4, 1, 8), dtype=np.float32)
    member_states = [np.zeros((2, 1, 8), dtype=np.float32) for _ in models]
    rng = np.random.default_rng(1312)
    for _ in range(30):
        row = rng.normal(size=(1, 112)).astype(np.float32)
        prediction, ensemble_state = session.run(None, {"features": row, "h0": ensemble_state})
        individual = []
        for index, model in enumerate(models):
            value, next_state = model.step(torch.from_numpy(row), torch.from_numpy(member_states[index]))
            individual.append(value.numpy())
            member_states[index] = next_state.numpy()
        np.testing.assert_allclose(prediction, np.mean(individual, axis=0), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(ensemble_state, np.concatenate(member_states, axis=0), atol=2e-5, rtol=2e-5)

    metadata = {item.key: item.value for item in onnx.load(output).metadata_props}
    assert metadata["ensemble_n"] == "2"
    assert json.loads(metadata["ensemble_members"]) == [
        hashlib.sha256(Path(run, "model.pt").read_bytes()).hexdigest() for run in runs
    ]

