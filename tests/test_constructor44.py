"""Constructor 44 (E102/E103): atención causal de ventana con caché KV, sola y encadenada con una GRU.

Cubre: camino GRU sin cambios, forward completo = TBPTT por trozos = paso a paso = ONNX FP32 para after/before/only
(con estado final incluido), ventana exacta W y causalidad, arranque de secuencia (t < W), grafo sin Loop/Scan con
MatMul int8 y softmax FP32, int8 sobre un row group real de valid, plantilla sin cambios (camino rápido de un estado,
reset por ``seq_ix``), checkpoints, combinaciones rechazadas y smoke CPU de ``train_wnn33`` con maestro + q + export
int8 + recocido.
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
from alfa_connectome.models.attention import (
    CausalWindowAttention,
    WNN33AttentionForecaster,
    build_attention_forecaster,
    check_init_checkpoint_compat,
    uses_attention,
)
from alfa_connectome.models.gru import WNN33GRUForecaster, load_checkpoint, save_checkpoint
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8, wnn33_direct_gru

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
DATA = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet"
VALID = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet"
FOLDS = ROOT / "configs/folds_wnn33.json"
Q_PATH = ROOT / "data/processed/wnn33/q_train_full.f16"
TEACHER_PATH = ROOT / "data/processed/wnn33/teacher_oof_grutcn.f16"
STATS = ROOT / "configs/input_stats_wnn33.json"

VARIANTS = {
    # (a) GRU → attn, (b) attn → GRU, (c) sólo atención (2 bloques, GQA, sesgo ALiBi fijo en el segundo caso).
    "after": {"attention_position": "after", "d_model": 16, "n_layers": 1,
              "attention": {"window": 16, "n_heads": 2, "kv_heads": 1, "mlp_ratio": 2}},
    "before": {"attention_position": "before", "d_model": 12, "n_layers": 2,
               "attention": {"window": 16, "d_model": 16, "n_heads": 4, "kv_heads": 2, "mlp_ratio": 1}},
    "only": {"attention_position": "only",
             "attention": {"window": 16, "d_model": 16, "n_heads": 2, "n_blocks": 2, "mlp_ratio": 2}},
    "only_alibi_mha": {"attention_position": "only",
                       "attention": {"window": 7, "d_model": 12, "n_heads": 3, "mlp_ratio": 0, "position": "alibi"}},
}


def _standardize(n_features=112):
    rng = np.random.default_rng(5)
    return {
        "kind": "standardize",
        "center": rng.normal(size=n_features).round(3).tolist(),
        "scale": (1.0 + rng.random(n_features)).round(3).tolist(),
    }


def _model(name, seed=44, **extra):
    torch.manual_seed(seed)
    kwargs = dict(VARIANTS[name])
    kwargs.update(extra)
    model = WNN33AttentionForecaster(112, 2, **kwargs).eval()
    # Pesos del sesgo relativo lejos de la inicialización para que la rotación del anillo importe.
    with torch.no_grad():
        for block in model.attn.blocks:
            block.rel_bias.copy_(torch.randn_like(block.rel_bias))
    return model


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
        outputs.append(np.asarray(prediction, dtype=np.float32).reshape(2))
    return np.stack(outputs), state


def test_gru_path_is_unchanged_without_attention_keys(tmp_path):
    config = {"d_model": 16, "n_layers": 2, "dropout": 0.0, "n_heads": 1, "residual": False}
    assert not uses_attention(config)
    torch.manual_seed(1)
    built = wnn33_direct_gru(config)
    torch.manual_seed(1)
    reference = WNN33GRUForecaster(112, 16, 2, 2)
    assert built.config == reference.config and "attention" not in built.config
    for (key_a, value_a), (key_b, value_b) in zip(built.state_dict().items(), reference.state_dict().items()):
        assert key_a == key_b and torch.equal(value_a, value_b)
    path = tmp_path / "gru.onnx"
    export_onnx(built.eval(), path, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    metadata = {item.key: item.value for item in onnx.load(str(path)).metadata_props}
    assert "attention" not in metadata and metadata["cell"] == "explicit"
    assert uses_attention({"attention_position": "after"}) and uses_attention({"architecture": "wnn33_attention"})


@pytest.mark.parametrize("name", list(VARIANTS))
def test_full_chunked_step_and_onnx_match(name, tmp_path):
    torch.set_num_threads(1)
    model = _model(name, input_transform=_standardize())
    x = torch.randn(2, 150, 112, generator=torch.Generator().manual_seed(3)) * 2.0
    with torch.no_grad():
        full, state_full = model(x)
        assert state_full.shape == (2, model.state_size)
        # TBPTT: trozos desparejos (más cortos y más largos que W) con el estado arrastrado y desconectado.
        chunks, state = [], None
        for start, stop in ((0, 5), (5, 40), (40, 41), (41, 97), (97, 150)):
            out, state = model(x[:, start:stop], None if state is None else state.detach())
            chunks.append(out)
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(state, state_full, atol=2e-6, rtol=2e-6)
        # Recurrencia fila a fila (lo que se exporta).
        steps, state = [], None
        for t in range(x.shape[1]):
            out, state = model.step(x[:, t], state)
            steps.append(out)
        torch.testing.assert_close(torch.stack(steps, dim=1), full, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(state, state_full, atol=2e-6, rtol=2e-6)
    path = tmp_path / f"{name}.onnx"
    export_onnx(model, path, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    graph = onnx.load(str(path))
    op_types = {node.op_type for node in graph.graph.node}
    assert not op_types & {"Loop", "Scan", "GRU", "LSTM", "If"}
    assert "ScatterElements" in op_types and "Softmax" in op_types
    metadata = {item.key: item.value for item in graph.metadata_props}
    assert metadata["architecture"] == "wnn33_attention" and metadata["attention_position"] == VARIANTS[name]["attention_position"]
    session = _session(path)
    assert [list(item.shape) for item in session.get_inputs()] == [[1, 112], [1, model.state_size]]
    assert [list(item.shape) for item in session.get_outputs()] == [[1, 2], [1, model.state_size]]
    onnx_pred, onnx_state = _run_onnx(session, x[0].numpy())
    np.testing.assert_allclose(onnx_pred, full[0].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(onnx_state[0], state_full[0].numpy(), atol=1e-5, rtol=1e-5)


def test_window_is_exact_and_causal():
    """Sólo atención: la fila t ve exactamente las filas t-W+1..t (sin fugas hacia adelante ni más allá de W)."""
    model = _model("only_alibi_mha")  # W = 7, un bloque
    window = model.attn.window
    x = torch.randn(1, 60, 112, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        base = model(x)[0]
        changed = x.clone()
        changed[0, 20] += 5.0
        moved = model(changed)[0]
    delta = (moved - base).abs().amax(dim=-1)[0]
    assert float(delta[:20].max()) == 0.0  # causal
    assert float(delta[20 : 20 + window].min()) > 0.0  # dentro de la ventana influye
    assert float(delta[20 + window :].max()) == 0.0  # fuera de la ventana no


def test_sequence_start_matches_prefix_runs():
    """t < W: correr la secuencia completa o sólo su prefijo da lo mismo (slots vacíos enmascarados igual)."""
    for name in ("after", "only"):
        model = _model(name)
        x = torch.randn(1, 40, 112, generator=torch.Generator().manual_seed(4))
        with torch.no_grad():
            full = model(x)[0]
            for length in (1, 2, 5, 15, 16, 17):
                torch.testing.assert_close(model(x[:, :length])[0], full[:, :length], atol=2e-6, rtol=2e-6)
            # El estado cero es la secuencia vacía: el primer paso sólo se atiende a sí mismo.
            state = model.initial_state(1)
            out, next_state = model.step(x[:, 0], state)
            torch.testing.assert_close(out, full[:, 0], atol=2e-6, rtol=2e-6)
            assert float(next_state[0, model.gru_state_size]) == 1.0  # contador t


def test_standalone_attention_layer_for_hybrid_stack():
    """``CausalWindowAttention`` sola (futura capa ``attn`` del apilado): sequence = step y estado plano."""
    torch.manual_seed(0)
    layer = CausalWindowAttention(24, 32, window=9, n_heads=4, kv_heads=2, n_blocks=2, mlp_ratio=1).eval()
    x = torch.randn(3, 50, 24)
    with torch.no_grad():
        full, state_full = layer.sequence(x)
        first, mid = layer.sequence(x[:, :13])
        second, end = layer.sequence(x[:, 13:], mid)
        torch.testing.assert_close(torch.cat((first, second), 1), full, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(end, state_full, atol=2e-6, rtol=2e-6)
        state, steps = None, []
        for t in range(50):
            out, state = layer.step(x[:, t], state)
            steps.append(out)
        torch.testing.assert_close(torch.stack(steps, 1), full, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(state, state_full, atol=2e-6, rtol=2e-6)
    assert layer.state_size == 1 + 9 + 2 * (2 * 2 * 8 * 9)
    with pytest.raises(ValueError, match="mismo paso"):
        layer.step(x[:, 0], torch.cat((layer.initial_state(2), layer.initial_state(1) + 1.0)))


def test_gradients_reach_every_parameter():
    for name in ("after", "before", "only"):
        model = _model(name).train()
        x = torch.randn(2, 40, 112)
        _, state = model(x[:, :20])
        pred, _ = model(x[:, 20:], state.detach())
        pred.square().mean().backward()
        missing = [key for key, parameter in model.named_parameters() if parameter.grad is None]
        assert not missing, missing
    with pytest.raises(ValueError, match="estado wnn33_attention"):
        model(x, torch.zeros((2, 3)))


def _load_template(folder: Path, name: str):
    shutil.copy(ROOT / "submissions/template/solution.py", folder / "solution.py")
    spec = importlib.util.spec_from_file_location(name, folder / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


@pytest.mark.parametrize("name", ["after", "before", "only"])
def test_int8_graph_runs_in_template_with_reset(name, tmp_path):
    torch.set_num_threads(1)
    model = _model(name, input_transform=_standardize())
    folder = tmp_path / "submission"
    (folder / "weights").mkdir(parents=True)
    fp32 = tmp_path / "model.onnx"
    export_onnx(model, fp32, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    int8 = folder / "weights" / "model_int8.onnx"
    quantize_onnx_int8(fp32, int8, {"competition": "wnn33"})
    graph = onnx.load(str(int8))
    counts = {}
    for node in graph.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    assert counts.get("MatMulInteger", 0) + counts.get("DynamicQuantizeMatMul", 0) >= 4
    # q·K^T y p·V (dos por bloque) quedan en FP32: sus dos entradas son dinámicas. El sesgo no pasa por int8.
    assert counts.get("MatMul", 0) == 2 * len(model.attn.blocks)
    assert "DequantizeLinear" not in counts and "Loop" not in counts and "Scan" not in counts
    assert {item.key: item.value for item in graph.metadata_props}["quantization"] == "int8"
    predictor = _load_template(folder, f"c44_solution_{name}")
    assert len(predictor.sessions) == 1 and predictor._fast_single  # un único estado → camino rápido
    rng = np.random.default_rng(44)
    center = np.asarray(_standardize()["center"], dtype=np.float32)
    values = (center + rng.normal(size=(300, 112))).astype(np.float32)
    outputs = []
    for step, row in enumerate(values):
        out = predictor.predict(SimpleNamespace(seq_ix=0, step_in_seq=step, need_prediction=step >= 99, state=row))
        if step < 99:
            assert out is None
        else:
            assert out.dtype == np.float32 and out.shape == (2,) and np.isfinite(out).all()
            outputs.append(out.copy())
    with torch.no_grad():
        reference = np.clip(model(torch.from_numpy(values[None]))[0][0, 99:].numpy(), -2, 2)
    outputs = np.asarray(outputs)
    assert np.corrcoef(outputs.ravel(), reference.ravel())[0, 1] >= 0.99
    # Reset: una secuencia nueva arranca desde cero y repite exactamente el arranque limpio.
    first = [predictor.predict(SimpleNamespace(seq_ix=1, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(40)]
    again = [predictor.predict(SimpleNamespace(seq_ix=2, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(40)]
    np.testing.assert_array_equal(np.asarray(first), np.asarray(again))
    assert predictor._bindings[0]["states"][0].shape == (1, model.state_size)


def test_attention_and_gru_members_ensemble_in_template(tmp_path):
    """Atención (un estado) + GRU (dos estados) como ONNX separados: la plantilla promedia los dos."""
    attention = _model("after", seed=7)
    torch.manual_seed(8)
    gru = WNN33GRUForecaster(112, 16, 2, 2).eval()
    folder = tmp_path / "submission"
    (folder / "weights").mkdir(parents=True)
    export_onnx(gru, folder / "weights" / "a_gru.onnx", {"competition": "wnn33"}, cell="explicit", separate_states=True)
    export_onnx(attention, folder / "weights" / "b_attn.onnx", {"competition": "wnn33"}, cell="explicit")
    predictor = _load_template(folder, "c44_solution_pair")
    values = np.random.default_rng(3).normal(size=(80, 112)).astype(np.float32)
    outputs = [predictor.predict(SimpleNamespace(seq_ix=0, step_in_seq=s, need_prediction=True, state=values[s])).copy() for s in range(80)]
    with torch.no_grad():
        x = torch.from_numpy(values[None])
        reference = ((gru(x)[0] + attention(x)[0]) * 0.5)[0].clamp(-2, 2).numpy()
    np.testing.assert_allclose(np.asarray(outputs), reference, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("name", ["after", "before", "only"])
def test_int8_real_validation_row_group_0(name, tmp_path):
    """Misma tolerancia que la GRU (test_export_explicit): |ΔWP int8 − FP32| ≤ 0,003 y corr ≥ 0,999."""
    if not VALID.exists():
        pytest.skip("starter pack WNN33 no disponible")
    import pyarrow.parquet as pq

    from alfa_connectome.data import WNN33_FEATURE_COLUMNS

    table = pq.ParquetFile(VALID).read_row_group(0, columns=[*WNN33_FEATURE_COLUMNS, "t0", "t1", "is_scored"], use_threads=False)
    features = np.column_stack([table[column].to_numpy() for column in WNN33_FEATURE_COLUMNS]).astype(np.float32)
    target = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]).astype(np.float32)
    mask = table["is_scored"].to_numpy().astype(bool)
    sizes = {
        "after": {"d_model": 64, "attention": {"window": 64, "n_heads": 4, "kv_heads": 1, "mlp_ratio": 0}},
        "before": {"d_model": 64, "attention": {"window": 64, "d_model": 32, "n_heads": 2, "kv_heads": 1, "mlp_ratio": 0}},
        "only": {"attention": {"window": 64, "d_model": 64, "n_heads": 4, "kv_heads": 1, "mlp_ratio": 2}},
    }[name]
    torch.manual_seed(8)
    model = WNN33AttentionForecaster(
        112, 2, attention_position=name, input_transform={"kind": "standardize", "stats": str(STATS)}, **sizes
    ).eval()
    fp32 = tmp_path / "model.onnx"
    int8 = tmp_path / "model_int8.onnx"
    export_onnx(model, fp32, {"competition": "wnn33"}, cell="explicit")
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


def test_checkpoint_roundtrip_and_factory(tmp_path):
    model = _model("before", input_transform=_standardize())
    save_checkpoint(model, tmp_path / "model.pt")
    loaded = load_checkpoint(tmp_path / "model.pt")
    assert isinstance(loaded, WNN33AttentionForecaster) and loaded.config == model.config
    x = torch.randn(1, 40, 112)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x)[0], model(x)[0], atol=0.0, rtol=0.0)
    built = build_attention_forecaster(
        {"d_model": 16, "n_layers": 1, "dropout": 0.0, "n_heads": 1, "residual": False,
         "attention_position": "after", "attention": {"window": 32}}
    )
    assert built.config["attention"] == {
        "window": 32, "d_model": 16, "n_heads": 1, "kv_heads": 1, "head_dim": 16, "n_blocks": 1, "mlp_ratio": 2,
        "position": "learned",
    }
    assert not hasattr(_model("only"), "gru") and hasattr(built, "gru")


@pytest.mark.parametrize(
    "config, match",
    [
        ({"d_model": 16, "attention_position": "after", "attention": {}, "ema_bank": {"alphas": [0.1]}}, "no admite todavía"),
        ({"d_model": 16, "attention_position": "after", "attention": {}, "head_taps": {}}, "no admite todavía"),
        ({"d_model": 16, "attention_position": "after", "attention": {}, "dropout": 0.1}, "dropout"),
        ({"d_model": 16, "attention_position": "after", "attention": {}, "rnn": "lstm"}, "rnn=gru"),
        ({"d_model": 16, "attention_position": "only", "attention": {"d_model": 16}}, "no usa GRU"),
        ({"attention_position": "only", "attention": {}}, "obligatorio"),
        ({"attention_position": "sideways", "attention": {"d_model": 16}}, "attention_position"),
        ({"attention_position": "only", "attention": {"d_model": 16, "n_heads": 4, "kv_heads": 3}}, "kv_heads"),
        ({"attention_position": "only", "attention": {"d_model": 16, "rope": True}}, "claves desconocidas"),
        ({"attention_position": "only"}, "requieren model.attention"),
        ({"architecture": "wnn33_cached_tcn", "attention": {"d_model": 16}}, "no se combina"),
    ],
)
def test_rejects_unsupported_combinations(config, match):
    with pytest.raises(ValueError, match=match):
        build_attention_forecaster(config)


def test_init_checkpoint_compatibility_checks():
    attention = _model("after")
    config = {"d_model": 16, "n_layers": 1, **{k: v for k, v in VARIANTS["after"].items() if k not in {"d_model", "n_layers"}}}
    check_init_checkpoint_compat(config, attention)  # igual: no falla
    with pytest.raises(ValueError, match="model.attention"):
        check_init_checkpoint_compat({"d_model": 16}, attention)
    with pytest.raises(ValueError, match="model.attention"):
        check_init_checkpoint_compat(config, WNN33GRUForecaster(112, 16, 1, 2))
    other = dict(config, attention=dict(config["attention"], window=32))
    with pytest.raises(ValueError, match="model.attention="):
        check_init_checkpoint_compat(other, attention)


def _smoke_config(model_cfg, **train_overrides):
    train = {
        "tbptt": 1000, "batch_size": 1, "num_workers": 0, "lr": 0.001, "weight_decay": 0.0001, "clip_grad": 1.0,
        "warmup_frac": 0.0, "loss": "wmse", "loss_steps": "all", "sequence_loss": "per_sequence_wmse", "epochs": 1,
        "seed": 45, "q_path": str(Q_PATH), "q_alpha": 0.5, "schedule_epochs": 1,
        "teacher_path": str(TEACHER_PATH), "distill_alpha": 0.8,
    }
    train.update(train_overrides)
    model = {"dropout": 0.0, "n_heads": 1, "residual": False,
             "input_transform": {"kind": "standardize", "stats": str(STATS)}}
    model.update(model_cfg)
    return {"model": model, "train": train}


SMOKE_MODELS = {
    "after": {"d_model": 8, "n_layers": 1, "attention_position": "after",
              "attention": {"window": 64, "n_heads": 2, "kv_heads": 1, "mlp_ratio": 1}},
    "before": {"d_model": 8, "n_layers": 1, "attention_position": "before",
               "attention": {"window": 64, "d_model": 8, "n_heads": 2, "kv_heads": 1, "mlp_ratio": 0}},
    "only": {"attention_position": "only", "attention": {"window": 64, "d_model": 8, "n_heads": 2, "mlp_ratio": 2}},
}


def _train_command(config_path, output, *extra):
    return [
        str(PYTHON), "-m", "alfa_connectome.train_wnn33",
        "--data", str(DATA), "--folds", str(FOLDS), "--fold", "0",
        "--config", str(config_path), "--out", str(output), "--train-limit", "1",
        "--val-limit", "1", "--epochs", "1", "--max-batches", "1", "--device", "cpu", *extra,
    ]


def _run_train(tmp_path, name, config, *extra, expect_ok=True):
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    output = tmp_path / name
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        _train_command(config_path, output, *extra), cwd=ROOT, env=environment, text=True, capture_output=True,
        check=False, timeout=600,
    )
    if expect_ok:
        assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    return output, completed


@pytest.mark.parametrize("variant", list(SMOKE_MODELS))
def test_cpu_smoke_distill_q_export_int8_and_anneal(variant, tmp_path):
    for path in (DATA, FOLDS, Q_PATH, TEACHER_PATH):
        if not path.exists():
            pytest.skip(f"falta {path}")
    flags = ("--export-cell", "explicit", "--quantize", "int8")
    base, _ = _run_train(tmp_path, "base", _smoke_config(SMOKE_MODELS[variant]), *flags)
    checkpoint = load_checkpoint(base / "model.pt")
    assert isinstance(checkpoint, WNN33AttentionForecaster) and checkpoint.input_transform is not None
    assert checkpoint.attention_position == variant
    session = _session(base / "model_int8.onnx")
    assert [list(item.shape) for item in session.get_inputs()] == [[1, 112], [1, checkpoint.state_size]]
    metadata = {item.key: item.value for item in onnx.load(str(base / "model_int8.onnx")).metadata_props}
    assert metadata["quantization"] == "int8" and metadata["architecture"] == "wnn33_attention"
    assert "teacher_path" not in metadata
    if variant != "after":
        return
    anneal, _ = _run_train(
        tmp_path, "anneal", _smoke_config(SMOKE_MODELS[variant], lr=0.0002, seed=111, schedule="onecycle"),
        "--init-checkpoint", str(base / "model.pt"), *flags,
    )
    annealed = load_checkpoint(anneal / "model.pt")
    assert annealed.config == checkpoint.config
    assert not all(torch.equal(a, b) for a, b in zip(annealed.state_dict().values(), checkpoint.state_dict().values()))
    # Una config con otra ventana (o sin atención) no puede continuar el checkpoint en silencio.
    wrong_model = dict(SMOKE_MODELS[variant], attention=dict(SMOKE_MODELS[variant]["attention"], window=32))
    _, completed = _run_train(
        tmp_path, "wrong", _smoke_config(wrong_model, lr=0.0002), "--init-checkpoint", str(base / "model.pt"),
        expect_ok=False,
    )
    assert completed.returncode != 0 and "model.attention=" in completed.stderr
    _, completed = _run_train(
        tmp_path, "wrong_gru", _smoke_config({"d_model": 8, "n_layers": 1}, lr=0.0002),
        "--init-checkpoint", str(base / "model.pt"), expect_ok=False,
    )
    assert completed.returncode != 0 and "model.attention" in completed.stderr
