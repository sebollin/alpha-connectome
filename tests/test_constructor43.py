"""Constructor 43 (E101/E103): capas LRU/S4D y apilado híbrido ``model.layers`` en el alumno WNN33.

Cubre: scan por trozos = recurrencia secuencial (float64 exacto), forward completo = TBPTT por trozos = ``step`` =
ONNX FP32 para cada tipo de capa y varias cadenas, int8 sobre un row group real de valid (misma tolerancia que la GRU),
plantilla ``solution.py`` sin cambios (camino rápido de un estado, reset), checkpoints, grupos de lr, combinaciones
rechazadas y un smoke CPU del ``train_wnn33`` real con maestro + q + export int8 + recocido.
"""
import sys
import importlib.util
import json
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
from alfa_connectome.models.gru import WNN33GRUForecaster, load_checkpoint, save_checkpoint
from alfa_connectome.models.hybrid import (
    HybridStackForecaster,
    build_hybrid_stack,
    check_init_checkpoint_compat,
    normalize_layers,
)
from alfa_connectome.models.lru import diagonal_complex_scan, sequential_complex_recurrence
from alfa_connectome.train_wnn33 import _make_scheduler, export_onnx, quantize_onnx_int8, wnn33_direct_gru

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
DATA = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet"
VALID = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet"
FOLDS = ROOT / "configs/folds_wnn33.json"
Q_PATH = ROOT / "data/processed/wnn33/q_train_full.f16"
TEACHER_PATH = ROOT / "data/processed/wnn33/teacher_oof_grutcn.f16"
STATS = ROOT / "configs/input_stats_wnn33.json"

STACKS = {
    "lru_lru": [{"kind": "lru", "d": 16, "state": 12}, {"kind": "lru", "d": 16, "state": 10}],
    "s4d_lin": [{"kind": "s4d", "d": 16, "state": 12, "init": "lin"}, {"kind": "s4d", "d": 16, "state": 12, "init": "lin"}],
    "s4d_inv_mlp": [{"kind": "s4d", "d": 16, "state": 12, "ff": "mlp", "norm": False}, {"kind": "s4d", "d": 12, "state": 8}],
    "gru_gru": [{"kind": "gru", "d": 12}, {"kind": "gru", "d": 12}],
    "lstm_lstm": [{"kind": "lstm", "d": 10}, {"kind": "lstm", "d": 10}],
    "lru_gru": [{"kind": "lru", "d": 16, "state": 12}, {"kind": "gru", "d": 12}],
    "gru_lru": [{"kind": "gru", "d": 12}, {"kind": "lru", "d": 12, "state": 16}],
    "lstm_gru": [{"kind": "lstm", "d": 10}, {"kind": "gru", "d": 12}],
    "s4d_lstm_lru": [{"kind": "s4d", "d": 16, "state": 8}, {"kind": "lstm", "d": 8}, {"kind": "lru", "d": 16, "state": 8}],
}


def _standardize(n_features):
    rng = np.random.default_rng(5)
    return {
        "kind": "standardize",
        "center": rng.normal(size=n_features).round(3).tolist(),
        "scale": (1.0 + rng.random(n_features)).round(3).tolist(),
    }


def _hybrid(layers, n_features=6, seed=43, **kwargs):
    torch.manual_seed(seed)
    return HybridStackForecaster(layers, n_features=n_features, **kwargs).eval()


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _run_onnx(session, features):
    inputs = session.get_inputs()
    assert [item.name for item in inputs] == ["features", "state_in"]
    state = np.zeros([int(d) for d in inputs[1].shape], dtype=np.float32)
    outputs = []
    for row in features:
        prediction, state = session.run(None, {"features": row[None], "state_in": state})
        outputs.append(prediction.reshape(2))
    return np.stack(outputs), state


# --- núcleo del scan --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("length, chunk", [(1, 64), (37, 8), (200, 64), (257, 16), (2000, 64)])
def test_chunked_scan_equals_sequential_recurrence(length, chunk):
    generator = torch.Generator().manual_seed(length)
    n = 7
    magnitude = torch.rand(n, generator=generator, dtype=torch.float64) * 0.999
    phase = torch.rand(n, generator=generator, dtype=torch.float64) * 60.0  # fases grandes (S4D-Lin)
    lam_re, lam_im = magnitude * torch.cos(phase), magnitude * torch.sin(phase)
    u_re = torch.randn(2, length, n, generator=generator, dtype=torch.float64)
    u_im = torch.randn(2, length, n, generator=generator, dtype=torch.float64)
    h_re = torch.randn(2, n, generator=generator, dtype=torch.float64)
    h_im = torch.randn(2, n, generator=generator, dtype=torch.float64)
    scan = diagonal_complex_scan(lam_re, lam_im, u_re, u_im, h_re, h_im, chunk)
    reference = sequential_complex_recurrence(lam_re, lam_im, u_re, u_im, h_re, h_im)
    torch.testing.assert_close(scan[0], reference[0], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(scan[1], reference[1], atol=1e-10, rtol=1e-10)
    # float32: mismo resultado salvo redondeo acumulado.
    scan32 = diagonal_complex_scan(*(t.float() for t in (lam_re, lam_im, u_re, u_im, h_re, h_im)), chunk)
    torch.testing.assert_close(scan32[0], reference[0].float(), atol=2e-4, rtol=2e-4)


# --- equivalencias por tipo y por cadena ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(STACKS))
def test_forward_chunks_step_and_onnx_fp32_match(name, tmp_path):
    torch.set_num_threads(1)
    layers = STACKS[name]
    # float64: la equivalencia algorítmica es exacta.
    model64 = _hybrid(layers, input_transform=_standardize(6)).double()
    x64 = torch.randn(2, 150, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with torch.no_grad():
        full, h_full = model64(x64)
        first, h_mid = model64(x64[:, :61])
        second, h_end = model64(x64[:, 61:], h_mid)
        torch.testing.assert_close(torch.cat((first, second), dim=1), full, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(h_end, h_full, atol=1e-11, rtol=1e-11)
        state, outs = None, []
        for t in range(x64.shape[1]):
            out, state = model64.step(x64[:, t], state)
            outs.append(out)
        torch.testing.assert_close(torch.stack(outs, dim=1), full, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(state, h_full, atol=1e-11, rtol=1e-11)
    # float32 + ONNX FP32 sobre 2000 pasos (un trozo TBPTT completo).
    model = _hybrid(layers, input_transform=_standardize(6))
    assert model.state_dim == sum(model.state_widths)
    features = np.random.default_rng(19).normal(size=(2000, 6)).astype(np.float32)
    with torch.no_grad():
        native, h = model(torch.from_numpy(features[None]))
        chunk_a, h_a = model(torch.from_numpy(features[None, :1000]))
        chunk_b, h_b = model(torch.from_numpy(features[None, 1000:]), h_a)
    torch.testing.assert_close(torch.cat((chunk_a, chunk_b), dim=1), native, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_b, h, atol=1e-5, rtol=1e-5)
    path = tmp_path / "model.onnx"
    export_onnx(model, path, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    graph = onnx.load(str(path))
    assert not any(node.op_type in {"Loop", "Scan", "GRU", "LSTM", "If"} for node in graph.graph.node)
    metadata = {item.key: item.value for item in graph.metadata_props}
    assert metadata["architecture"] == "wnn33_hybrid" and int(metadata["state_dim"]) == model.state_dim
    layout = json.loads(metadata["state_layout"])
    assert [item["kind"] for item in layout] == [spec["kind"] for spec in model.layer_specs]
    assert layout[-1]["offset"] + layout[-1]["width"] == model.state_dim
    session = _session(path)
    assert [list(item.shape) for item in session.get_inputs()] == [[1, 6], [1, model.state_dim]]
    onnx_pred, onnx_state = _run_onnx(session, features)
    np.testing.assert_allclose(onnx_pred, native[0].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(onnx_state[0], h[0].numpy(), atol=1e-5, rtol=1e-5)


def test_gradients_reach_every_parameter_and_state_shape_is_checked():
    model = _hybrid(STACKS["s4d_lstm_lru"]).train()
    pred, state = model(torch.randn(2, 70, 6))
    (pred.square().mean() + state.square().mean()).backward()
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None or not torch.isfinite(parameter.grad).all()]
    assert not missing
    with pytest.raises(ValueError, match="estado híbrido"):
        model(torch.randn(2, 5, 6), torch.zeros(2, model.state_dim + 1))


def test_layer_rules_and_rejections():
    assert normalize_layers([{"kind": "lru", "d": 8}])[0]["state"] == 8
    spec = normalize_layers([{"kind": "s4d", "d": 8, "state": 4}])[0]
    assert spec["init"] == "inv" and spec["lr_mult"] == 0.5 and spec["norm"] is True
    bad = [
        ([], "lista no vacía"),
        ([{"kind": "attn", "d": 8}], "kind"),
        ([{"kind": "gru", "d": 8, "state": 4}], "no admite"),
        ([{"kind": "lru", "d": 8, "r_min": 0.99, "r_max": 0.9}], "r_min"),
        ([{"kind": "s4d", "d": 8, "init": "legs"}], "init"),
        ([{"kind": "lru", "d": 0}], "positivo"),
        ([{"kind": "lru", "d": 8, "ff": "moe"}], "ff"),
    ]
    for layers, match in bad:
        with pytest.raises(ValueError, match=match):
            normalize_layers(layers)
    base = {"layers": [{"kind": "gru", "d": 8}]}
    for extra, match in [
        ({"d_model": 256}, "d_model"),
        ({"rnn": "lstm"}, "rnn"),
        ({"head_taps": {}}, "head_taps"),
        ({"n_heads": 2}, "n_heads"),
    ]:
        with pytest.raises(ValueError, match=match):
            wnn33_direct_gru({**base, **extra})
    with pytest.raises(ValueError, match="aux_targets"):
        build_hybrid_stack(base, aux_targets={"x": 1})
    with pytest.raises(ValueError, match="bank0"):
        _hybrid(base["layers"])(torch.zeros(1, 3, 6), None, torch.zeros(1))


def test_without_layers_the_gru_factory_is_unchanged():
    torch.manual_seed(1)
    reference = WNN33GRUForecaster(112, 16, 2, 2)
    torch.manual_seed(1)
    built = wnn33_direct_gru({"d_model": 16, "n_layers": 2, "dropout": 0.0, "n_heads": 1, "residual": False})
    assert type(built) is WNN33GRUForecaster and built.config == reference.config
    for (key_a, value_a), (key_b, value_b) in zip(reference.state_dict().items(), built.state_dict().items()):
        assert key_a == key_b and torch.equal(value_a, value_b)
    hybrid = wnn33_direct_gru({"layers": [{"kind": "lru", "d": 8}], "n_heads": 1, "residual": False, "dropout": 0.0})
    assert isinstance(hybrid, HybridStackForecaster) and hybrid.config["architecture"] == "wnn33_hybrid"


def test_checkpoint_roundtrip_and_init_compat(tmp_path):
    model = _hybrid(STACKS["lru_gru"], input_transform=_standardize(6))
    save_checkpoint(model, tmp_path / "model.pt")
    loaded = load_checkpoint(tmp_path / "model.pt")
    assert isinstance(loaded, HybridStackForecaster) and loaded.layer_specs == model.layer_specs
    x = torch.randn(1, 40, 6)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x)[0], model(x)[0], atol=0.0, rtol=0.0)
    check_init_checkpoint_compat({"layers": STACKS["lru_gru"]}, loaded)
    with pytest.raises(ValueError, match="model.layers"):
        check_init_checkpoint_compat({"layers": STACKS["gru_lru"]}, loaded)
    with pytest.raises(ValueError, match="no pide model.layers"):
        check_init_checkpoint_compat({"d_model": 16}, loaded)
    with pytest.raises(ValueError, match="no es wnn33_hybrid"):
        check_init_checkpoint_compat({"layers": STACKS["lru_gru"]}, WNN33GRUForecaster(6, 8, 2, 2))
    check_init_checkpoint_compat({"d_model": 16}, WNN33GRUForecaster(6, 8, 2, 2))


def test_optimizer_groups_and_onecycle_respect_lr_mult():
    model = _hybrid([{"kind": "lru", "d": 8, "lr_mult": 0.25}, {"kind": "s4d", "d": 8, "lr_mult": 0.5}, {"kind": "gru", "d": 8}])
    parameters = list(model.parameters())
    groups = model.optimizer_param_groups(parameters, 1e-4)
    assert [group["lr_mult"] for group in groups] == [1.0, 0.25, 0.5]
    assert [group["weight_decay"] for group in groups] == [1e-4, 0.0, 0.0]
    assert sum(len(group["params"]) for group in groups) == len(parameters)
    assert {id(p) for p in groups[1]["params"]} == {id(model.blocks[0].nu_log), id(model.blocks[0].theta_log), id(model.blocks[0].gamma_log)}
    assert {id(p) for p in groups[2]["params"]} == {id(model.blocks[1].log_dt), id(model.blocks[1].log_a_real), id(model.blocks[1].a_imag)}
    for group in groups:
        group["lr"] = 1e-3 * group["lr_mult"]
    optimizer = torch.optim.AdamW(groups, lr=1e-3)
    scheduler = _make_scheduler(optimizer, "onecycle", 1e-3, 2, 10, 1, 0.1)
    peaks = [0.0, 0.0, 0.0]
    for _ in range(20):
        optimizer.step()
        scheduler.step()
        peaks = [max(peak, group["lr"]) for peak, group in zip(peaks, optimizer.param_groups)]
    np.testing.assert_allclose(peaks, [1e-3, 2.5e-4, 5e-4], rtol=0.05)
    # Sin lr_mult (modelos históricos) el scheduler sigue recibiendo el escalar de siempre.
    plain = torch.optim.AdamW(WNN33GRUForecaster(6, 8, 2, 2).parameters(), lr=1e-3)
    _make_scheduler(plain, "onecycle", 1e-3, 2, 10, 1, 0.1)
    assert [group["max_lr"] for group in plain.param_groups] == [1e-3] and "lr_mult" not in plain.param_groups[0]


# --- plantilla y cuantización ----------------------------------------------------------------------------------------
def _load_template(folder: Path, name: str):
    shutil.copy(ROOT / "submissions/template/solution.py", folder / "solution.py")
    spec = importlib.util.spec_from_file_location(name, folder / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


@pytest.mark.parametrize("name", ["lru_gru", "gru_lru", "s4d_lin"])
def test_int8_in_template_fast_path_with_reset(name, tmp_path):
    torch.set_num_threads(1)
    layers = [dict(spec, d=4 * spec["d"]) for spec in STACKS[name]]
    model = _hybrid(layers, n_features=112, input_transform=_standardize(112))
    folder = tmp_path / "submission"
    (folder / "weights").mkdir(parents=True)
    fp32 = tmp_path / "model.onnx"
    export_onnx(model, fp32, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(fp32, folder / "weights" / "model_int8.onnx", {"competition": "wnn33"})
    graph = onnx.load(str(folder / "weights" / "model_int8.onnx"))
    assert any(node.op_type in {"MatMulInteger", "DynamicQuantizeMatMul"} for node in graph.graph.node)
    assert not any(node.op_type in {"Loop", "Scan"} for node in graph.graph.node)
    metadata = {item.key: item.value for item in graph.metadata_props}
    assert metadata["quantization"] == "int8" and metadata["architecture"] == "wnn33_hybrid"
    predictor = _load_template(folder, f"c43_solution_{name}")
    assert len(predictor.sessions) == 1 and predictor._fast_single  # un único estado concatenado
    center = np.asarray(_standardize(112)["center"], dtype=np.float32)
    values = (center + np.random.default_rng(43).normal(size=(400, 112))).astype(np.float32)
    outputs = []
    for step, row in enumerate(values):
        out = predictor.predict(SimpleNamespace(seq_ix=0, step_in_seq=step, need_prediction=step >= 99, state=row))
        if step < 99:
            assert out is None
        else:
            assert out.dtype == np.float32 and out.shape == (2,) and np.isfinite(out).all()
            outputs.append(out.copy())
    with torch.no_grad():
        reference = model(torch.from_numpy(values[None]))[0][0, 99:].clamp(-2, 2).numpy()
    outputs = np.asarray(outputs)
    assert np.corrcoef(outputs.ravel(), reference.ravel())[0, 1] >= 0.999
    assert np.abs(outputs - reference).max() < 0.05
    first = [predictor.predict(SimpleNamespace(seq_ix=1, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(5)]
    again = [predictor.predict(SimpleNamespace(seq_ix=2, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(5)]
    np.testing.assert_array_equal(np.asarray(first), np.asarray(again))
    assert predictor.hidden[0].shape == (1, model.state_dim)


def test_hybrid_and_gru_members_ensemble_in_template(tmp_path):
    hybrid = _hybrid([{"kind": "lru", "d": 16, "state": 8}, {"kind": "gru", "d": 16}], n_features=112, seed=7)
    torch.manual_seed(8)
    gru = WNN33GRUForecaster(112, 16, 2, 2).eval()
    folder = tmp_path / "submission"
    (folder / "weights").mkdir(parents=True)
    export_onnx(gru, folder / "weights" / "a_gru.onnx", {"competition": "wnn33"}, cell="explicit", separate_states=True)
    export_onnx(hybrid, folder / "weights" / "b_hybrid.onnx", {"competition": "wnn33"}, cell="explicit", separate_states=True)
    predictor = _load_template(folder, "c43_solution_pair")
    values = np.random.default_rng(3).normal(size=(120, 112)).astype(np.float32)
    outputs = [predictor.predict(SimpleNamespace(seq_ix=0, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(120)]
    with torch.no_grad():
        x = torch.from_numpy(values[None])
        reference = ((gru(x)[0] + hybrid(x)[0]) * 0.5)[0].clamp(-2, 2).numpy()
    np.testing.assert_allclose(np.asarray(outputs), reference, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "layers",
    [
        [{"kind": "lru", "d": 128, "state": 128}, {"kind": "lru", "d": 128, "state": 128}],
        [{"kind": "s4d", "d": 128, "state": 128}, {"kind": "s4d", "d": 128, "state": 128}],
        [{"kind": "lru", "d": 128, "state": 128}, {"kind": "gru", "d": 128}],
        [{"kind": "gru", "d": 128}, {"kind": "lru", "d": 128, "state": 128}],
    ],
    ids=["lru", "s4d", "lru_gru", "gru_lru"],
)
def test_int8_real_validation_row_group_0(layers, tmp_path):
    """Misma tolerancia que la GRU (test_export_explicit): |ΔWP int8 − FP32| ≤ 0,003 y corr ≥ 0,999."""
    if not VALID.exists():
        pytest.skip("starter pack WNN33 no disponible")
    import pyarrow.parquet as pq

    from alfa_connectome.data import WNN33_FEATURE_COLUMNS

    table = pq.ParquetFile(VALID).read_row_group(0, columns=[*WNN33_FEATURE_COLUMNS, "t0", "t1", "is_scored"], use_threads=False)
    features = np.column_stack([table[column].to_numpy() for column in WNN33_FEATURE_COLUMNS]).astype(np.float32)
    target = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]).astype(np.float32)
    mask = table["is_scored"].to_numpy().astype(bool)
    model = _hybrid(layers, n_features=112, seed=8, input_transform={"kind": "standardize", "stats": str(STATS)})
    fp32, int8 = tmp_path / "model.onnx", tmp_path / "model_int8.onnx"
    export_onnx(model, fp32, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    quantize_onnx_int8(fp32, int8)
    fp32_pred, _ = _run_onnx(_session(fp32), features)
    int8_pred, _ = _run_onnx(_session(int8), features)
    with torch.no_grad():
        native = model(torch.from_numpy(features[None]))[0][0].numpy()
    np.testing.assert_allclose(fp32_pred, native, atol=1e-4, rtol=1e-4)
    fp32_wp = np.mean([weighted_pearson(target[mask, j], fp32_pred[mask, j]) for j in range(2)])
    int8_wp = np.mean([weighted_pearson(target[mask, j], int8_pred[mask, j]) for j in range(2)])
    assert abs(float(int8_wp - fp32_wp)) <= 0.003
    assert np.corrcoef(fp32_pred.ravel(), int8_pred.ravel())[0, 1] >= 0.999


# --- smoke CPU del entrenamiento real -------------------------------------------------------------------------------
def _smoke_config(layers, **train_overrides):
    train = {
        "tbptt": 1000, "batch_size": 1, "num_workers": 0, "lr": 0.001, "weight_decay": 0.0001, "clip_grad": 1.0,
        "warmup_frac": 0.0, "loss": "wmse", "loss_steps": "all", "sequence_loss": "per_sequence_wmse", "epochs": 1,
        "seed": 45, "q_path": str(Q_PATH), "q_alpha": 0.5, "schedule_epochs": 1,
        "teacher_path": str(TEACHER_PATH), "distill_alpha": 0.8,
    }
    train.update(train_overrides)
    return {
        "model": {
            "layers": layers, "dropout": 0.0, "n_heads": 1, "residual": False,
            "input_transform": {"kind": "standardize", "stats": str(STATS)},
        },
        "train": train,
    }


def _run_train(tmp_path, name, config, *extra, check=True):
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
    completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, check=False, timeout=600)
    if check:
        assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    return output, completed


def test_cpu_smoke_distill_q_export_and_anneal(tmp_path):
    for path in (DATA, FOLDS, Q_PATH, TEACHER_PATH):
        if not path.exists():
            pytest.skip(f"falta {path}")
    layers = [{"kind": "lru", "d": 8, "state": 8}, {"kind": "s4d", "d": 8, "state": 4}, {"kind": "gru", "d": 8}]
    base, _ = _run_train(tmp_path, "base", _smoke_config(layers))
    checkpoint = load_checkpoint(base / "model.pt")
    assert isinstance(checkpoint, HybridStackForecaster) and checkpoint.input_transform is not None
    assert (base / "metrics.json").exists() and (base / "val_pred.npz").exists()
    session = _session(base / "model_int8.onnx")
    assert [list(item.shape) for item in session.get_inputs()] == [[1, 112], [1, checkpoint.state_dim]]
    metadata = {item.key: item.value for item in onnx.load(str(base / "model_int8.onnx")).metadata_props}
    assert metadata["quantization"] == "int8" and metadata["architecture"] == "wnn33_hybrid"
    assert "teacher_path" not in metadata
    anneal, _ = _run_train(
        tmp_path, "anneal", _smoke_config(layers, lr=0.0002, seed=111, schedule="onecycle"),
        "--init-checkpoint", str(base / "model.pt"),
    )
    annealed = load_checkpoint(anneal / "model.pt")
    assert annealed.layer_specs == checkpoint.layer_specs
    changed = any(not torch.equal(a, b) for a, b in zip(annealed.state_dict().values(), checkpoint.state_dict().values()))
    assert changed
    # Una config con otro apilado no puede continuar silenciosamente el checkpoint.
    _, completed = _run_train(
        tmp_path, "wrong", _smoke_config([{"kind": "gru", "d": 8}], lr=0.0002),
        "--init-checkpoint", str(base / "model.pt"), check=False,
    )
    assert completed.returncode != 0 and "model.layers" in completed.stderr
