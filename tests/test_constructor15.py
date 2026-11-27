import hashlib
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensamblar_gru_apilado import StackedGRUEnsemble, build_ensemble  # noqa: E402


def _ort_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _runs(tmp_path, count=2, d_model=8, n_layers=2):
    runs = []
    models = []
    for index in range(count):
        torch.manual_seed(1500 + index)
        model = WNN33GRUForecaster(n_features=112, d_model=d_model, n_layers=n_layers, n_outputs=2).eval()
        run = tmp_path / f"run{index}"
        run.mkdir(parents=True)
        save_checkpoint(model, run / "model.pt")
        runs.append(run)
        models.append(model)
    return runs, models


def _shape(value_info):
    return tuple(int(dim.dim_value) for dim in value_info.type.tensor_type.shape.dim)


@torch.no_grad()
def test_stacked_fp32_matches_member_steps_and_fixed_io(tmp_path):
    runs, models = _runs(tmp_path)
    output = tmp_path / "stacked.onnx"
    result = build_ensemble([str(run) for run in runs], output)
    assert result["nodes"] > 0

    graph = onnx.load(output, load_external_data=False)
    assert [_shape(item) for item in graph.graph.input] == [(1, 112), (2, 2, 8)]
    assert [_shape(item) for item in graph.graph.output] == [(1, 2), (2, 2, 8)]
    metadata = {item.key: item.value for item in graph.metadata_props}
    assert metadata["ensemble_layout"] == "stacked_gru"
    assert metadata["metric_specification"] == "global_wp"
    assert metadata["ensemble_n"] == "2"
    assert json.loads(metadata["ensemble_members"]) == [
        hashlib.sha256((run / "model.pt").read_bytes()).hexdigest() for run in runs
    ]

    session = ort.InferenceSession(str(output), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1510)
    ensemble_state = np.zeros((2, 2, 8), dtype=np.float32)
    member_states = [torch.zeros((2, 1, 8)) for _ in models]
    for _ in range(25):
        row = rng.normal(size=(1, 112)).astype(np.float32)
        prediction, ensemble_state = session.run(None, {"features": row, "h0": ensemble_state})
        expected = []
        for index, model in enumerate(models):
            value, member_states[index] = model.step(torch.from_numpy(row), member_states[index])
            expected.append(value.numpy())
        np.testing.assert_allclose(prediction, np.mean(expected, axis=0), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(
            ensemble_state, np.concatenate([state.numpy() for state in member_states], axis=1), atol=2e-5, rtol=2e-5
        )


@torch.no_grad()
def test_int8_quantizes_all_batched_rank3_matmuls_and_is_finite(tmp_path):
    runs, _ = _runs(tmp_path)
    output = tmp_path / "stacked_int8.onnx"
    build_ensemble([str(run) for run in runs], output, quantize="int8")
    graph = onnx.load(output, load_external_data=False)
    initializers = {item.name: item for item in graph.graph.initializer}
    matmul = [node for node in graph.graph.node if node.op_type in {"MatMulInteger", "DynamicQuantizeMatMul"}]
    assert Counter(node.op_type for node in graph.graph.node)["MatMulInteger"] == 5
    assert len(matmul) == 5
    assert all(len(initializers[node.input[1]].dims) == 3 for node in matmul)
    assert sorted(tuple(initializers[node.input[1]].dims) for node in matmul) == sorted([
        (2, 8, 24),
        (2, 8, 24),
        (2, 8, 24),
        (2, 112, 24),
        (2, 8, 2),
    ])

    session = ort.InferenceSession(str(output), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    state = np.zeros((2, 2, 8), dtype=np.float32)
    for row in np.random.default_rng(1511).normal(size=(10, 112)).astype(np.float32):
        prediction, state = session.run(None, {"features": row[None], "h0": state})
        assert np.isfinite(prediction).all() and np.isfinite(state).all()


def test_duplicate_sha_is_rejected_unless_explicitly_allowed(tmp_path):
    runs, _ = _runs(tmp_path, count=1)
    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    shutil.copyfile(runs[0] / "model.pt", duplicate / "model.pt")
    with pytest.raises(ValueError, match="duplicados"):
        build_ensemble([str(runs[0]), str(duplicate)], tmp_path / "rejected.onnx")
    build_ensemble([str(runs[0]), str(duplicate)], tmp_path / "allowed.onnx", permitir_duplicados=True)


def test_different_architecture_is_rejected(tmp_path):
    runs, _ = _runs(tmp_path, count=1, d_model=8, n_layers=2)
    other, _ = _runs(tmp_path / "other", count=1, d_model=8, n_layers=1)
    with pytest.raises(ValueError, match="n_layers"):
        build_ensemble([str(runs[0]), str(other[0])], tmp_path / "rejected.onnx")


def test_python_ensemble_has_fixed_runtime_shapes():
    torch.manual_seed(1512)
    members = [
        ExplicitWNN33GRUForecaster.from_native(WNN33GRUForecaster(112, 8, 2, 2))
        for _ in range(2)
    ]
    model = StackedGRUEnsemble(members).eval()
    with pytest.raises(ValueError, match="features"):
        model(torch.zeros((1, 111)), torch.zeros((2, 2, 8)))
    with pytest.raises(ValueError, match="h0"):
        model(torch.zeros((1, 112)), torch.zeros((2, 1, 8)))


def test_template_loads_one_stacked_graph_and_resets_by_seq_ix(tmp_path):
    runs, _ = _runs(tmp_path, count=2)
    graph_path = tmp_path / "stacked_int8.onnx"
    build_ensemble([str(run) for run in runs], graph_path, quantize="int8")

    solution_dir = tmp_path / "template"
    (solution_dir / "weights").mkdir(parents=True)
    shutil.copyfile(ROOT / "submissions/template/solution.py", solution_dir / "solution.py")
    shutil.copyfile(graph_path, solution_dir / "weights/stacked.onnx")
    spec = importlib.util.spec_from_file_location("solution_constructor15", solution_dir / "solution.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    try:
        model = module.PredictionModel()
        assert model.backend == "ort_ensemble[2]"
        assert model.hidden[0].shape == (2, 2, 8)
        rng = np.random.default_rng(1513)
        for step in range(100):
            result = model.predict(SimpleNamespace(seq_ix=7, step_in_seq=step, state=rng.normal(size=112), need_prediction=step >= 99))
        assert result.shape == (2,)
        first_after_reset = rng.normal(size=112).astype(np.float32)
        model.predict(SimpleNamespace(seq_ix=8, step_in_seq=0, state=first_after_reset, need_prediction=False))
        fresh = module.PredictionModel()
        fresh.predict(SimpleNamespace(seq_ix=8, step_in_seq=0, state=first_after_reset, need_prediction=False))
        np.testing.assert_array_equal(model.hidden[0], fresh.hidden[0])
        next_state = rng.normal(size=112).astype(np.float32)
        got = model.predict(SimpleNamespace(seq_ix=8, step_in_seq=1, state=next_state, need_prediction=True))
        expected = fresh.predict(SimpleNamespace(seq_ix=8, step_in_seq=1, state=next_state, need_prediction=True))
        np.testing.assert_allclose(got, expected, atol=0.0, rtol=0.0)
    finally:
        sys.modules.pop(spec.name, None)
