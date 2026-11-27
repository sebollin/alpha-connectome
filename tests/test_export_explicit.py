import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.metric import weighted_pearson
from alfa_connectome.models.gru import WNN33GRUForecaster
from alfa_connectome.package import build_zip
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _run(session, features, d_model, n_layers):
    hidden = np.zeros((n_layers, 1, d_model), dtype=np.float32)
    outputs = []
    started = __import__("time").perf_counter()
    for row in features:
        value, hidden = session.run(None, {"features": row[None], "h0": hidden})
        outputs.append(np.asarray(value, dtype=np.float32).reshape(2))
    return np.stack(outputs), __import__("time").perf_counter() - started


def test_explicit_fp32_matches_native_for_2000_steps(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(12)
    model = WNN33GRUForecaster(n_features=6, d_model=8, n_layers=2, n_outputs=2).eval()
    native = tmp_path / "native.onnx"
    explicit = tmp_path / "explicit.onnx"
    metadata = {"competition": "wnn33"}
    export_onnx(model, native, metadata)
    export_onnx(model, explicit, metadata, cell="explicit")
    rng = np.random.default_rng(19)
    features = rng.normal(size=(2000, 6)).astype(np.float32)
    native_pred, _ = _run(_session(native), features, 8, 2)
    explicit_pred, _ = _run(_session(explicit), features, 8, 2)
    np.testing.assert_allclose(explicit_pred, native_pred, atol=1e-5, rtol=1e-5)
    assert not any(node.op_type == "GRU" for node in onnx.load(explicit).graph.node)


def test_explicit_int8_real_validation_row_group_0(tmp_path):
    valid = Path("data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet")
    if not valid.exists():
        pytest.skip("starter pack WNN33 no disponible")
    import pyarrow.parquet as pq

    feature_columns = [
        f"i{i}_{group}{j}"
        for i in range(2)
        for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
        for j in range(count)
    ] + [f"a{i}" for i in range(8)]
    table = pq.ParquetFile(valid).read_row_group(0, columns=[*feature_columns, "t0", "t1", "is_scored"], use_threads=False)
    features = np.column_stack([table[column].to_numpy() for column in feature_columns]).astype(np.float32)
    target = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]).astype(np.float32)
    mask = table["is_scored"].to_numpy().astype(bool)

    torch.manual_seed(8)
    model = WNN33GRUForecaster(112, 128, 2, 2).eval()
    native = tmp_path / "native.onnx"
    explicit = tmp_path / "explicit.onnx"
    int8 = tmp_path / "model_int8.onnx"
    export_onnx(model, native, {"competition": "wnn33"})
    export_onnx(model, explicit, {"competition": "wnn33"}, cell="explicit")
    quantize_onnx_int8(explicit, int8)
    native_pred, native_time = _run(_session(native), features, 128, 2)
    fp32_pred, fp32_time = _run(_session(explicit), features, 128, 2)
    int8_pred, int8_time = _run(_session(int8), features, 128, 2)
    fp32_wp = np.mean([weighted_pearson(target[mask, j], fp32_pred[mask, j]) for j in range(2)])
    int8_wp = np.mean([weighted_pearson(target[mask, j], int8_pred[mask, j]) for j in range(2)])
    assert abs(float(int8_wp - fp32_wp)) <= 0.003
    assert np.corrcoef(fp32_pred.ravel(), int8_pred.ravel())[0, 1] >= 0.999
    print(
        "µs por paso real row_group 0: "
        f"nativa={native_time / len(features) * 1e6:.2f}, "
        f"explícita FP32={fp32_time / len(features) * 1e6:.2f}, "
        f"explícita int8={int8_time / len(features) * 1e6:.2f}"
    )


def test_package_records_int8_source_and_rejects_erased_metadata(tmp_path):
    solution = tmp_path / "solution"
    weights = solution / "weights"
    weights.mkdir(parents=True)
    (solution / "solution.py").write_text("class PredictionModel:\n    def predict(self, point):\n        return None\n")
    torch.manual_seed(2)
    model = WNN33GRUForecaster(3, 4, 1, 2).eval()
    fp32 = weights / "model.onnx"
    int8 = weights / "model_int8.onnx"
    export_onnx(model, fp32, {"competition": "wnn33"})
    quantize_onnx_int8(fp32, int8)
    archive = build_zip(solution, tmp_path / "ok.zip")
    assert archive.exists()
    manifest = __import__("json").loads((solution / "MANIFEST.json").read_text())
    entries = {entry["path"]: entry for entry in manifest["files"]}
    assert entries["weights/model_int8.onnx"]["quantization"] == "int8"
    assert entries["weights/model_int8.onnx"]["fp32_sha256"] == hashlib.sha256(fp32.read_bytes()).hexdigest()
    graph = onnx.load(int8)
    del graph.metadata_props[:]
    onnx.save(graph, int8)
    with pytest.raises(RuntimeError, match="competition=wnn33"):
        build_zip(solution, tmp_path / "rejected.zip")
