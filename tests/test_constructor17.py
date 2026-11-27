import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensamblar_gru_apilado import FusedGRUEnsemble, build_ensemble  # noqa: E402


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
        torch.manual_seed(1710 + index)
        model = WNN33GRUForecaster(n_features=112, d_model=d_model, n_layers=n_layers, n_outputs=2).eval()
        run = tmp_path / f"run{index}"
        run.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model, run / "model.pt")
        runs.append(run)
        models.append(ExplicitWNN33GRUForecaster.from_native(model).eval())
    return runs, models


def _shape(value_info):
    return tuple(int(dim.dim_value) for dim in value_info.type.tensor_type.shape.dim)


def _matmul_nodes(graph):
    initializers = {item.name: item for item in graph.graph.initializer}
    nodes = [
        node
        for node in graph.graph.node
        if node.op_type in {"MatMul", "MatMulInteger", "DynamicQuantizeMatMul"}
    ]
    return nodes, [tuple(initializers[node.input[1]].dims) for node in nodes]


@pytest.mark.parametrize("count", [1, 2, 3])
@torch.no_grad()
def test_fused_fp32_equivalence_fixed_io_and_2d_matmuls(tmp_path, count):
    runs, models = _runs(tmp_path, count=count)
    output = tmp_path / f"fused{count}.onnx"
    result = build_ensemble([str(run) for run in runs], output, layout="fused")
    graph = onnx.load(output, load_external_data=False)
    metadata = {item.key: item.value for item in graph.metadata_props}
    nodes, weight_shapes = _matmul_nodes(graph)

    assert [_shape(item) for item in graph.graph.input] == [(1, 112), (2, count, 8)]
    assert [_shape(item) for item in graph.graph.output] == [(1, 2), (2, count, 8)]
    assert metadata["ensemble_layout"] == "fused_gru"
    assert metadata["ensemble_n"] == str(count)
    assert json.loads(metadata["ensemble_members"]) == [
        hashlib.sha256((run / "model.pt").read_bytes()).hexdigest() for run in runs
    ]
    assert Counter(node.op_type for node in graph.graph.node)["MatMul"] == 1 + 2 * count
    assert len(nodes) == 1 + 2 * count
    assert all(len(shape) == 2 for shape in weight_shapes)
    assert result["ops"].get("ReduceMean", 0) == 0

    session = ort.InferenceSession(str(output), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1711 + count)
    ensemble_state = np.zeros((2, count, 8), dtype=np.float32)
    member_states = [torch.zeros((2, 1, 8)) for _ in models]
    for _ in range(20):
        row = rng.normal(size=(1, 112)).astype(np.float32)
        prediction, ensemble_state = session.run(None, {"features": row, "h0": ensemble_state})
        expected = []
        for index, model in enumerate(models):
            value, member_states[index] = model.step(torch.from_numpy(row), member_states[index])
            expected.append(value.numpy())
        np.testing.assert_allclose(prediction, np.mean(expected, axis=0), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(
            ensemble_state,
            np.concatenate([state.numpy() for state in member_states], axis=1),
            atol=2e-5,
            rtol=2e-5,
        )


@pytest.mark.parametrize("count", [1, 2, 3])
def test_fused_int8_all_matmuls_are_2d_and_finite(tmp_path, count):
    runs, _ = _runs(tmp_path, count=count)
    output = tmp_path / f"fused{count}_int8.onnx"
    result = build_ensemble([str(run) for run in runs], output, quantize="int8", layout="fused")
    graph = onnx.load(output, load_external_data=False)
    counts = Counter(node.op_type for node in graph.graph.node)
    nodes, weight_shapes = _matmul_nodes(graph)

    assert counts["MatMul"] == 0
    assert counts["Gemm"] == 0
    assert counts["MatMulInteger"] + counts["DynamicQuantizeMatMul"] == 1 + 2 * count
    assert counts["DynamicQuantizeLinear"] == 1 + 2 * count
    assert all(node.op_type in {"MatMulInteger", "DynamicQuantizeMatMul"} for node in nodes)
    assert all(len(shape) == 2 for shape in weight_shapes)
    assert result["ops"] == dict(sorted(counts.items()))

    session = ort.InferenceSession(str(output), sess_options=_ort_options(), providers=["CPUExecutionProvider"])
    state = np.zeros((2, count, 8), dtype=np.float32)
    for row in np.random.default_rng(1712 + count).normal(size=(8, 112)).astype(np.float32):
        prediction, state = session.run(None, {"features": row[None], "h0": state})
        assert np.isfinite(prediction).all() and np.isfinite(state).all()


def test_fused_python_fixed_shapes_and_formula_blocks(tmp_path):
    runs, models = _runs(tmp_path, count=2)
    members = [model for model in models]
    model = FusedGRUEnsemble(members).eval()
    assert [tuple(parameter.shape) for parameter in model.fused_weights[0]] == [(120, 32), (120, 32)]
    with pytest.raises(ValueError, match="features"):
        model(torch.zeros((1, 111)), torch.zeros((2, 2, 8)))
    with pytest.raises(ValueError, match="h0"):
        model(torch.zeros((1, 112)), torch.zeros((2, 1, 8)))
