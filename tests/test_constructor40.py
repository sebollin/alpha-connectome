"""Constructor 40 (E94): núcleo LSTM opcional (``model.rnn: lstm``) para el alumno WNN33 estándar.

Cubre: config por defecto byte a byte igual, forward nativo por trozos = step = celda explícita, ONNX FP32 explícito
(estado por capa ``cat(h, c)``) a través de la plantilla ``solution.py``, int8 con la misma tolerancia que la GRU,
reset de estado por ``seq_ix``, checkpoints, combinaciones rechazadas y un smoke CPU con destilación + anneal.
"""
import sys
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import yaml

from alfa_connectome.metric import weighted_pearson
from alfa_connectome.models.gru import (
    BatchedEnsembleGRU,
    ExplicitWNN33GRUForecaster,
    WNN33GRUForecaster,
    load_checkpoint,
    save_checkpoint,
)
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8, wnn33_direct_gru

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
DATA = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet"
VALID = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet"
FOLDS = ROOT / "configs/folds_wnn33.json"
Q_PATH = ROOT / "data/processed/wnn33/q_train_full.f16"
TEACHER_PATH = ROOT / "data/processed/wnn33/teacher_oof_grutcn.f16"
STATS = ROOT / "configs/input_stats_wnn33.json"


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _run_separate(session, features):
    """Corre el contrato de exportación del entrenamiento: features + un estado por capa (h0_k → h1_k)."""
    inputs = session.get_inputs()
    states = [np.zeros([int(d) for d in item.shape], dtype=np.float32) for item in inputs[1:]]
    names = [item.name for item in inputs[1:]]
    outputs = []
    for row in features:
        result = session.run(None, {"features": row[None], **dict(zip(names, states))})
        outputs.append(np.asarray(result[0], dtype=np.float32).reshape(2))
        states = list(result[1:])
    return np.stack(outputs), states


def _lstm(n_features=6, d_model=8, n_layers=2, seed=40, **kwargs):
    torch.manual_seed(seed)
    return WNN33GRUForecaster(n_features=n_features, d_model=d_model, n_layers=n_layers, n_outputs=2, rnn="lstm", **kwargs).eval()


def _standardize(n_features=112):
    rng = np.random.default_rng(5)
    return {
        "kind": "standardize",
        "center": rng.normal(size=n_features).round(3).tolist(),
        "scale": (1.0 + rng.random(n_features)).round(3).tolist(),
    }


def test_default_gru_config_and_state_dict_are_unchanged():
    torch.manual_seed(1)
    default = WNN33GRUForecaster(112, 16, 2, 2)
    torch.manual_seed(1)
    explicit_gru = WNN33GRUForecaster(112, 16, 2, 2, rnn="gru")
    assert "rnn" not in default.config and "rnn" not in explicit_gru.config
    assert isinstance(default.gru, torch.nn.GRU)
    for (key_a, value_a), (key_b, value_b) in zip(default.state_dict().items(), explicit_gru.state_dict().items()):
        assert key_a == key_b and torch.equal(value_a, value_b)
    assert default.state_widths == (16, 16)
    assert "rnn" not in ExplicitWNN33GRUForecaster.from_native(default).config
    lstm = _lstm(112, 16)
    assert isinstance(lstm.gru, torch.nn.LSTM)
    assert lstm.config["rnn"] == "lstm" and lstm.state_widths == (32, 32)
    assert wnn33_direct_gru({"d_model": 16, "rnn": "lstm"}).rnn == "lstm"
    assert wnn33_direct_gru({"d_model": 16}).config == WNN33GRUForecaster(112, 16, 2, 2).config


def test_lstm_forward_chunks_step_and_explicit_match():
    torch.set_num_threads(1)
    model = _lstm(input_transform=_standardize(6))
    x = torch.randn(3, 120, 6, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        full, h_full = model(x)
        assert h_full.shape == (2, 3, 16)
        # TBPTT: el estado cat(h, c) arrastrado entre trozos reproduce la corrida completa.
        first, h_mid = model(x[:, :50])
        second, h_end = model(x[:, 50:], h_mid.detach())
        torch.testing.assert_close(torch.cat((first, second), dim=1), full, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(h_end, h_full, atol=1e-6, rtol=1e-6)
        # El estado empaquetado es exactamente (h, c) de nn.LSTM.
        transformed = model._transform_inputs(x)
        _, (h_ref, c_ref) = model.gru(transformed)
        torch.testing.assert_close(h_full, torch.cat((h_ref, c_ref), dim=-1), atol=0.0, rtol=0.0)
        step_h = None
        step_out = []
        for t in range(x.shape[1]):
            out, step_h = model.step(x[:, t], step_h)
            step_out.append(out)
        torch.testing.assert_close(torch.stack(step_out, dim=1), full, atol=1e-6, rtol=1e-6)
        explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
        assert explicit.config["architecture"] == "wnn33_explicit_lstm"
        hidden = torch.zeros((2, 3, 16))
        explicit_out = []
        for t in range(x.shape[1]):
            out, hidden = explicit(x[:, t], hidden)
            explicit_out.append(out)
        torch.testing.assert_close(torch.stack(explicit_out, dim=1), full, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(hidden, h_full, atol=1e-5, rtol=1e-5)


def test_lstm_gradient_flows_and_state_shape_is_checked():
    model = _lstm().train()
    x = torch.randn(2, 30, 6)
    pred, h = model(x)
    pred.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.gru.parameters())
    with pytest.raises(ValueError, match="h y c concatenados"):
        model(x, torch.zeros((2, 2, 8)))


def test_lstm_explicit_onnx_fp32_matches_native_and_has_no_lstm_op(tmp_path):
    torch.set_num_threads(1)
    model = _lstm(input_transform=_standardize(6))
    path = tmp_path / "explicit.onnx"
    export_onnx(model, path, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    graph = onnx.load(str(path))
    assert not any(node.op_type in {"LSTM", "GRU"} for node in graph.graph.node)
    metadata = {item.key: item.value for item in graph.metadata_props}
    assert metadata["rnn"] == "lstm" and metadata["state_layout"] == "per_layer_concat_h_c"
    session = _session(path)
    assert [item.name for item in session.get_inputs()] == ["features", "h0_0", "h0_1"]
    assert [list(item.shape) for item in session.get_inputs()[1:]] == [[1, 16], [1, 16]]
    features = np.random.default_rng(19).normal(size=(2000, 6)).astype(np.float32)
    onnx_pred, onnx_states = _run_separate(session, features)
    with torch.no_grad():
        native, h = model(torch.from_numpy(features[None]))
    np.testing.assert_allclose(onnx_pred, native[0].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.stack([s[0] for s in onnx_states]), h[:, 0].numpy(), atol=1e-5, rtol=1e-5)
    # El camino no separado (un único h0 (L,1,2d)) también exporta y coincide.
    single = tmp_path / "single.onnx"
    export_onnx(model, single, {"competition": "wnn33"}, cell="explicit")
    single_session = _session(single)
    assert list(single_session.get_inputs()[1].shape) == [2, 1, 16]
    single_pred, _ = _run_separate(single_session, features[:300])
    np.testing.assert_allclose(single_pred, native[0, :300].numpy(), atol=1e-5, rtol=1e-5)


def test_gru_export_state_layout_is_unchanged(tmp_path):
    torch.manual_seed(2)
    model = WNN33GRUForecaster(6, 8, 2, 2).eval()
    path = tmp_path / "gru.onnx"
    export_onnx(model, path, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    session = _session(path)
    assert [list(item.shape) for item in session.get_inputs()[1:]] == [[1, 8], [1, 8]]
    metadata = {item.key: item.value for item in onnx.load(str(path)).metadata_props}
    assert "rnn" not in metadata and "state_layout" not in metadata


def _load_template(folder: Path, name: str):
    shutil.copy(ROOT / "submissions/template/solution.py", folder / "solution.py")
    spec = importlib.util.spec_from_file_location(name, folder / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


def test_lstm_int8_runs_in_template_with_reset_and_matches_native(tmp_path):
    torch.set_num_threads(1)
    model = _lstm(112, 32, input_transform=_standardize())
    folder = tmp_path / "submission"
    (folder / "weights").mkdir(parents=True)
    fp32 = tmp_path / "model.onnx"
    export_onnx(model, fp32, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(fp32, folder / "weights" / "model_int8.onnx", {"competition": "wnn33"})
    graph = onnx.load(str(folder / "weights" / "model_int8.onnx"))
    assert any(node.op_type in {"MatMulInteger", "DynamicQuantizeMatMul"} for node in graph.graph.node)
    predictor = _load_template(folder, "c40_solution")
    assert len(predictor.sessions) == 1 and not predictor._fast_single  # dos estados (uno por capa)
    rng = np.random.default_rng(40)
    center = np.asarray(_standardize()["center"], dtype=np.float32)
    values = (center + rng.normal(size=(400, 112))).astype(np.float32)
    outputs = []
    for step, row in enumerate(values):
        out = predictor.predict(SimpleNamespace(seq_ix=0, step_in_seq=step, need_prediction=step >= 99, state=row))
        if step < 99:
            assert out is None
        else:
            assert out.dtype == np.float32 and out.shape == (2,) and np.isfinite(out).all()
            outputs.append(out.copy())
    with torch.no_grad():
        reference = model(torch.from_numpy(values[None]))[0][0, 99:].numpy()
    outputs = np.asarray(outputs)
    assert np.corrcoef(outputs.ravel(), np.clip(reference, -2, 2).ravel())[0, 1] >= 0.999
    assert np.abs(outputs - np.clip(reference, -2, 2)).max() < 0.05
    # Reset: una secuencia nueva arranca desde cero y repite exactamente el arranque limpio.
    first = [predictor.predict(SimpleNamespace(seq_ix=1, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(5)]
    again = [predictor.predict(SimpleNamespace(seq_ix=2, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(5)]
    np.testing.assert_array_equal(np.asarray(first), np.asarray(again))
    for state in predictor._bindings[0]["states"]:
        assert state.shape == (1, 64)


def test_lstm_and_gru_members_ensemble_in_template(tmp_path):
    """GRU + LSTM como dos ONNX separados en weights/: la plantilla promedia ambos con estados de formas distintas."""
    lstm = _lstm(112, 16, seed=7)
    torch.manual_seed(8)
    gru = WNN33GRUForecaster(112, 16, 2, 2).eval()
    folder = tmp_path / "submission"
    (folder / "weights").mkdir(parents=True)
    export_onnx(gru, folder / "weights" / "a_gru.onnx", {"competition": "wnn33"}, cell="explicit", separate_states=True)
    export_onnx(lstm, folder / "weights" / "b_lstm.onnx", {"competition": "wnn33"}, cell="explicit", separate_states=True)
    predictor = _load_template(folder, "c40_solution_pair")
    values = np.random.default_rng(3).normal(size=(120, 112)).astype(np.float32)
    outputs = [predictor.predict(SimpleNamespace(seq_ix=0, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(120)]
    with torch.no_grad():
        x = torch.from_numpy(values[None])
        reference = ((gru(x)[0] + lstm(x)[0]) * 0.5)[0].clamp(-2, 2).numpy()
    np.testing.assert_allclose(np.asarray(outputs), reference, atol=2e-5, rtol=2e-5)


def test_lstm_int8_real_validation_row_group_0(tmp_path):
    """Misma tolerancia que la GRU (test_export_explicit): |ΔWP int8 − FP32| ≤ 0,003 y corr ≥ 0,999."""
    if not VALID.exists():
        pytest.skip("starter pack WNN33 no disponible")
    import pyarrow.parquet as pq

    feature_columns = [
        f"i{i}_{group}{j}"
        for i in range(2)
        for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
        for j in range(count)
    ] + [f"a{i}" for i in range(8)]
    table = pq.ParquetFile(VALID).read_row_group(0, columns=[*feature_columns, "t0", "t1", "is_scored"], use_threads=False)
    features = np.column_stack([table[column].to_numpy() for column in feature_columns]).astype(np.float32)
    target = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]).astype(np.float32)
    mask = table["is_scored"].to_numpy().astype(bool)
    model = _lstm(112, 128, input_transform={"kind": "standardize", "stats": str(STATS)}, seed=8)
    explicit = tmp_path / "explicit.onnx"
    int8 = tmp_path / "model_int8.onnx"
    export_onnx(model, explicit, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(explicit, int8)
    fp32_pred, _ = _run_separate(_session(explicit), features)
    int8_pred, _ = _run_separate(_session(int8), features)
    with torch.no_grad():
        native = model(torch.from_numpy(features[None]))[0][0].numpy()
    np.testing.assert_allclose(fp32_pred, native, atol=1e-4, rtol=1e-4)
    fp32_wp = np.mean([weighted_pearson(target[mask, j], fp32_pred[mask, j]) for j in range(2)])
    int8_wp = np.mean([weighted_pearson(target[mask, j], int8_pred[mask, j]) for j in range(2)])
    assert abs(float(int8_wp - fp32_wp)) <= 0.003
    assert np.corrcoef(fp32_pred.ravel(), int8_pred.ravel())[0, 1] >= 0.999


def test_lstm_checkpoint_roundtrip(tmp_path):
    model = _lstm(input_transform=_standardize(6))
    save_checkpoint(model, tmp_path / "model.pt")
    loaded = load_checkpoint(tmp_path / "model.pt")
    assert loaded.rnn == "lstm" and isinstance(loaded.gru, torch.nn.LSTM)
    x = torch.randn(1, 40, 6)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x)[0], model(x)[0], atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"head_taps": {"columns": [0], "lags": [1], "pred_ema": 0.1}}, "head_taps"),
        ({"head_split": {"tau": 10}}, "head_split"),
        ({"warmup_context": True}, "warmup_context"),
        ({"book_features": True}, "book_features"),
        ({"d_model": [8, 4]}, "heterogeneous_d_model"),
    ],
)
def test_lstm_rejects_unsupported_options(kwargs, match):
    params = {"n_features": 112, "d_model": 8, "n_layers": 2, "n_outputs": 2, "rnn": "lstm"}
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        WNN33GRUForecaster(**params)


def test_lstm_rejects_unknown_rnn_and_fused_ensemblers():
    with pytest.raises(ValueError, match="model.rnn"):
        WNN33GRUForecaster(6, 8, 2, 2, rnn="transformer")
    explicit = ExplicitWNN33GRUForecaster.from_native(_lstm())
    with pytest.raises(ValueError, match="lstm"):
        BatchedEnsembleGRU([explicit, explicit])


def _smoke_config(**train_overrides):
    train = {
        "tbptt": 1000, "batch_size": 1, "num_workers": 0, "lr": 0.001, "weight_decay": 0.0001, "clip_grad": 1.0,
        "warmup_frac": 0.0, "loss": "wmse", "loss_steps": "all", "sequence_loss": "per_sequence_wmse", "epochs": 1,
        "seed": 45, "q_path": str(Q_PATH), "q_alpha": 0.5, "schedule_epochs": 1,
        "teacher_path": str(TEACHER_PATH), "distill_alpha": 0.8,
    }
    train.update(train_overrides)
    return {
        "model": {
            "d_model": 8, "n_layers": 2, "dropout": 0.0, "n_heads": 1, "residual": False, "rnn": "lstm",
            "input_transform": {"kind": "standardize", "stats": str(STATS)},
        },
        "train": train,
    }


def _run_train(tmp_path, name, config, *extra):
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    output = tmp_path / name
    command = [
        str(PYTHON), "-m", "alfa_connectome.train_wnn33",
        "--data", str(DATA), "--folds", str(FOLDS), "--fold", "0",
        "--config", str(config_path), "--out", str(output), "--train-limit", "1",
        "--val-limit", "1", "--epochs", "1", "--max-batches", "1", "--device", "cpu",
        "--export-cell", "explicit", "--quantize", "int8", *extra,
    ]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, check=False, timeout=300)
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    return output


def test_lstm_cpu_smoke_distill_q_export_and_anneal(tmp_path):
    for path in (DATA, FOLDS, Q_PATH, TEACHER_PATH):
        if not path.exists():
            pytest.skip(f"falta {path}")
    base = _run_train(tmp_path, "base", _smoke_config())
    checkpoint = load_checkpoint(base / "model.pt")
    assert checkpoint.rnn == "lstm" and checkpoint.input_transform is not None
    session = _session(base / "model_int8.onnx")
    assert [list(item.shape) for item in session.get_inputs()[1:]] == [[1, 16], [1, 16]]
    metadata = {item.key: item.value for item in onnx.load(str(base / "model_int8.onnx")).metadata_props}
    assert metadata["rnn"] == "lstm" and metadata["quantization"] == "int8"
    anneal = _run_train(
        tmp_path, "anneal", _smoke_config(lr=0.0002, seed=111, schedule="onecycle"),
        "--init-checkpoint", str(base / "model.pt"),
    )
    assert load_checkpoint(anneal / "model.pt").rnn == "lstm"
    # Una config GRU no puede continuar silenciosamente un checkpoint LSTM.
    wrong = _smoke_config(lr=0.0002)
    wrong["model"]["rnn"] = "gru"
    config_path = tmp_path / "wrong.yaml"
    config_path.write_text(yaml.safe_dump(wrong, sort_keys=False))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [str(PYTHON), "-m", "alfa_connectome.train_wnn33", "--data", str(DATA), "--folds", str(FOLDS), "--fold", "0",
         "--config", str(config_path), "--out", str(tmp_path / "wrong"), "--train-limit", "1", "--val-limit", "1",
         "--epochs", "1", "--max-batches", "1", "--device", "cpu", "--init-checkpoint", str(base / "model.pt")],
        cwd=ROOT, env=environment, text=True, capture_output=True, check=False, timeout=300,
    )
    assert completed.returncode != 0 and "model.rnn=lstm" in completed.stderr
