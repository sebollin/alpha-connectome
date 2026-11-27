import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensamblar_gru_apilado import SplitGRUEnsemble, build_ensemble  # noqa: E402


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def _transform(delta=0.0):
    return {
        "kind": "standardize",
        "center": (np.linspace(-1.0, 1.0, 112, dtype=np.float32) + delta).tolist(),
        "scale": np.linspace(0.5, 1.5, 112, dtype=np.float32).tolist(),
    }


def _members(tmp_path, transforms):
    runs = []
    explicit = []
    for index, transform in enumerate(transforms):
        torch.manual_seed(3200 + index)
        model = WNN33GRUForecaster(
            n_features=112,
            d_model=8,
            n_layers=2,
            n_outputs=2,
            input_transform=transform,
        ).eval()
        run = tmp_path / f"run{index}"
        run.mkdir(parents=True)
        save_checkpoint(model, run / "model.pt")
        runs.append(run)
        explicit.append(ExplicitWNN33GRUForecaster.from_native(model).eval())
    return runs, explicit


@torch.no_grad()
def test_split_standardize_is_mean_of_explicit_members(tmp_path):
    runs, members = _members(tmp_path, [_transform(), _transform()])
    output = tmp_path / "split_std.onnx"
    result = build_ensemble([str(run) for run in runs], output, layout="split")
    graph = onnx.load(output, load_external_data=False)
    ops = [node.op_type for node in graph.graph.node]
    assert result["inputs"] == [["features", [1, 112]], ["h0", [2, 2, 8]]]
    assert result["outputs"] == [["prediction", [1, 2]], ["h1", [2, 2, 8]]]
    assert "Sub" in ops and "Div" in ops

    session = ort.InferenceSession(str(output), sess_options=_options(), providers=["CPUExecutionProvider"])
    ensemble_state = np.zeros((2, 2, 8), dtype=np.float32)
    member_states = [torch.zeros((2, 1, 8)) for _ in members]
    rng = np.random.default_rng(3201)
    for _ in range(20):
        row = rng.normal(size=(1, 112)).astype(np.float32)
        prediction, ensemble_state = session.run(None, {"features": row, "h0": ensemble_state})
        expected = []
        for index, member in enumerate(members):
            value, member_states[index] = member.step(torch.from_numpy(row), member_states[index])
            expected.append(value.numpy())
        np.testing.assert_allclose(prediction, np.mean(expected, axis=0), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            ensemble_state,
            np.concatenate([state.numpy() for state in member_states], axis=1),
            atol=1e-5,
            rtol=1e-5,
        )


def test_split_rejects_nonidentical_or_missing_transform(tmp_path):
    runs, explicit = _members(tmp_path / "different", [_transform(), _transform(0.25)])
    with pytest.raises(ValueError, match="input_transform.*idéntico"):
        SplitGRUEnsemble(explicit)
    with pytest.raises(ValueError, match="input_transform"):
        build_ensemble([str(run) for run in runs], tmp_path / "different.onnx", layout="split")

    missing_runs, missing_explicit = _members(tmp_path / "missing", [_transform(), None])
    with pytest.raises(ValueError, match="input_transform.*idéntico"):
        SplitGRUEnsemble(missing_explicit)
    with pytest.raises(ValueError, match="input_transform"):
        build_ensemble([str(run) for run in missing_runs], tmp_path / "missing.onnx", layout="split")


@torch.no_grad()
def test_split_without_transform_keeps_legacy_path(tmp_path):
    runs, members = _members(tmp_path, [None, None])
    output = tmp_path / "split_plain.onnx"
    build_ensemble([str(run) for run in runs], output, layout="split")
    graph = onnx.load(output, load_external_data=False)
    assert not any(item.name in {"input_center", "input_scale"} for item in graph.graph.initializer)

    session = ort.InferenceSession(str(output), sess_options=_options(), providers=["CPUExecutionProvider"])
    state = np.zeros((2, 2, 8), dtype=np.float32)
    member_states = [torch.zeros((2, 1, 8)) for _ in members]
    row = np.random.default_rng(3202).normal(size=(1, 112)).astype(np.float32)
    prediction, state = session.run(None, {"features": row, "h0": state})
    expected = []
    for index, member in enumerate(members):
        value, member_states[index] = member.step(torch.from_numpy(row), member_states[index])
        expected.append(value.numpy())
    np.testing.assert_allclose(prediction, np.mean(expected, axis=0), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(state, np.concatenate([item.numpy() for item in member_states], axis=1), atol=2e-5, rtol=2e-5)
