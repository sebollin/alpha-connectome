import importlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.models.gru import WNN33GRUForecaster, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
constructor = importlib.import_module("ensamblar_gru_apilado")


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def _runs(tmp_path, count=2, d_model=8):
    runs = []
    for index in range(count):
        torch.manual_seed(1818 + index)
        model = WNN33GRUForecaster(n_features=112, d_model=d_model, n_layers=2, n_outputs=2).eval()
        run = tmp_path / f"run{index}"
        run.mkdir()
        save_checkpoint(model, run / "model.pt")
        runs.append(run)
    return runs


def test_clean_split_replaces_slices_and_preserves_stateful_outputs(tmp_path):
    runs = _runs(tmp_path)
    source = tmp_path / "source.onnx"
    clean = tmp_path / "clean.onnx"
    constructor.build_ensemble([str(run) for run in runs], source, layout="split")
    result = constructor._clean_split_graph(source, clean)
    assert result["nodes_after"] < result["nodes_before"]
    graph = onnx.load(clean, load_external_data=False)
    assert not any(node.op_type == "Slice" for node in graph.graph.node)
    assert sum(node.op_type == "Split" for node in graph.graph.node) == 7

    original = ort.InferenceSession(str(source), sess_options=_options(), providers=["CPUExecutionProvider"])
    optimized = ort.InferenceSession(str(clean), sess_options=_options(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1819)
    state_a = np.zeros((2, 2, 8), dtype=np.float32)
    state_b = state_a.copy()
    for _ in range(40):
        row = rng.normal(size=(1, 112)).astype(np.float32)
        prediction_a, state_a = original.run(None, {"features": row, "h0": state_a})
        prediction_b, state_b = optimized.run(None, {"features": row, "h0": state_b})
        np.testing.assert_allclose(prediction_a, prediction_b, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(state_a, state_b, atol=2e-5, rtol=2e-5)


def test_clean_dynamic_build_has_no_slice_and_finite_outputs(tmp_path):
    runs = _runs(tmp_path)
    output = tmp_path / "clean_dynamic.onnx"
    constructor.build_ensemble(
        [str(run) for run in runs], output, quantize="int8", layout="split", limpiar_grafo=True
    )
    graph = onnx.load(output, load_external_data=False)
    assert not any(node.op_type == "Slice" for node in graph.graph.node)
    assert any(node.op_type in {"MatMulInteger", "DynamicQuantizeMatMul"} for node in graph.graph.node)
    session = ort.InferenceSession(str(output), sess_options=_options(), providers=["CPUExecutionProvider"])
    state = np.zeros((2, 2, 8), dtype=np.float32)
    for row in np.random.default_rng(1820).normal(size=(20, 112)).astype(np.float32):
        prediction, state = session.run(None, {"features": row[None], "h0": state})
        assert np.isfinite(prediction).all() and np.isfinite(state).all()


def test_cli_forwards_static_and_calibration_options(monkeypatch, tmp_path):
    seen = {}

    def fake_build(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return {"ok": True}

    monkeypatch.setattr(constructor, "build_ensemble", fake_build)
    constructor.main([
        "run-a", "run-b", "--out", str(tmp_path / "out.onnx"), "--layout", "split",
        "--quantize", "static_qoperator", "--limpiar-grafo", "--per-channel",
        "--calibration-method", "percentile", "--calibration-groups", "3", "7",
        "--calibration-stride", "20",
    ])
    assert seen["args"][2:] == ("static_qoperator", False, "split", True, [3, 7], 20, "percentile", True)


@pytest.mark.parametrize("quantize", ["bad", "static"])
def test_invalid_quantization_is_rejected(tmp_path, quantize):
    runs = _runs(tmp_path, count=1)
    with pytest.raises(ValueError, match="quantize"):
        constructor.build_ensemble([str(runs[0])], tmp_path / "out.onnx", quantize=quantize)
