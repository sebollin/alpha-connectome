"""Constructor 41 (E95): ensamble split heterogéneo GRU/LSTM en un solo grafo ONNX."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from alfa_connectome.metric import weighted_pearson
from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster, save_checkpoint
from alfa_connectome.train_wnn33 import export_onnx, quantize_onnx_int8

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ensamblar_split_mixto as mixto  # noqa: E402
from ensamblar_gru_apilado import SplitGRUEnsemble  # noqa: E402
from ensamblar_split_mixto import MixedSplitEnsemble, build_mixed_ensemble  # noqa: E402

VALID = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet"
REAL_RUNS = [ROOT / "runs/e50_std_anneal4_s45", ROOT / "runs/e94_lstm224_anneal4_s45"]
FEATURES = [
    f"i{i}_{group}{j}"
    for i in range(2)
    for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
    for j in range(count)
] + [f"a{i}" for i in range(8)]


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def _session(path):
    return ort.InferenceSession(str(path), sess_options=_options(), providers=["CPUExecutionProvider"])


def _transform(delta=0.0, kind="standardize"):
    spec = {
        "kind": kind,
        "center": (np.linspace(-1.0, 1.0, 112, dtype=np.float32) + delta).tolist(),
        "scale": np.linspace(0.5, 1.5, 112, dtype=np.float32).tolist(),
    }
    if kind == "standardize_tanh":
        spec["soft_clip"] = 3.0
    return spec


def _native(specs, transform, seed=4100, n_layers=2):
    models = []
    for index, (rnn, width) in enumerate(specs):
        torch.manual_seed(seed + index)
        models.append(WNN33GRUForecaster(112, width, n_layers, 2, rnn=rnn, input_transform=transform).eval())
    return models


def _save_runs(tmp_path, models):
    runs = []
    for index, model in enumerate(models):
        run = tmp_path / f"run{index}"
        run.mkdir(parents=True)
        save_checkpoint(model, run / "model.pt")
        runs.append(run)
    return runs


def _explicit(models):
    return [ExplicitWNN33GRUForecaster.from_native(model).eval() for model in models]


def _run_graph(path, features):
    """Corre un grafo stateful (uno o varios estados) y devuelve predicciones y el estado final."""
    session = _session(path)
    inputs = session.get_inputs()
    names = [item.name for item in inputs]
    states = [np.zeros(tuple(int(d) for d in item.shape), dtype=np.float32) for item in inputs[1:]]
    out = np.empty((len(features), 2), dtype=np.float32)
    for t, row in enumerate(features):
        feed = {names[0]: row[None].astype(np.float32)}
        feed.update(dict(zip(names[1:], states)))
        result = session.run(None, feed)
        out[t] = result[0].reshape(2)
        states = result[1:]
    return out, states


def _member_graphs(tmp_path, models, int8=False):
    paths = []
    for index, model in enumerate(models):
        fp32 = tmp_path / f"member{index}_fp32.onnx"
        export_onnx(model, fp32, {"competition": "wnn33"}, cell="explicit", separate_states=True)
        if int8:
            q = tmp_path / f"member{index}_int8.onnx"
            quantize_onnx_int8(fp32, q)
            paths.append(q)
        else:
            paths.append(fp32)
    return paths


def _load_template(solution_dir, name):
    spec = importlib.util.spec_from_file_location(name, solution_dir / "solution.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


COMBOS = {
    "gru_lstm": [("gru", 8), ("lstm", 6)],
    "gru_gru_lstm": [("gru", 8), ("gru", 8), ("lstm", 6)],
    "lstm_gru_lstm_d": [("lstm", 6), ("gru", 10), ("lstm", 6)],
    "lstm_lstm": [("lstm", 8), ("lstm", 8)],
}


@torch.no_grad()
@pytest.mark.parametrize("combo", sorted(COMBOS))
def test_fp32_graph_is_mean_of_individual_member_graphs(tmp_path, combo):
    models = _native(COMBOS[combo], _transform())
    runs = _save_runs(tmp_path / "runs", models)
    output = tmp_path / "mixed_fp32.onnx"
    result = build_mixed_ensemble([str(run) for run in runs], output, quantize="none")
    widths = [2 * w if rnn == "lstm" else w for rnn, w in COMBOS[combo]]
    assert result["inputs"] == [["features", [1, 112]], ["h0", [2, 1, sum(widths)]]]
    assert result["outputs"] == [["prediction", [1, 2]], ["h1", [2, 1, sum(widths)]]]
    ops = {node.op_type for node in onnx.load(output).graph.node}
    assert not ops & {"GRU", "LSTM", "Slice", "Gather"}
    metadata = {p.key: p.value for p in onnx.load(output).metadata_props}
    assert metadata["competition"] == "wnn33" and metadata["ensemble_n"] == str(len(models))
    assert json.loads(metadata["ensemble_rnn"]) == [rnn for rnn, _ in COMBOS[combo]]

    features = np.random.default_rng(4101).normal(size=(60, 112)).astype(np.float32)
    ensemble_pred, ensemble_state = _run_graph(output, features)
    member_runs = [_run_graph(path, features) for path in _member_graphs(tmp_path, models)]
    np.testing.assert_allclose(ensemble_pred, np.mean([pred for pred, _ in member_runs], axis=0), atol=1e-5, rtol=1e-5)

    # Estado final empaquetado = estados de los miembros en el orden de state_layout.
    layout = json.loads(metadata["state_layout"])
    for item in layout:
        member_state = np.concatenate([s for s in member_runs[item["member"]][1]], axis=0)  # (L, w)
        packed = ensemble_state[0][:, 0, item["offset"] : item["offset"] + item["width"]]
        np.testing.assert_allclose(packed, member_state, atol=1e-5, rtol=1e-5)

    # También contra la celda explícita de PyTorch paso a paso.
    explicit = _explicit(models)
    ensemble = MixedSplitEnsemble(explicit).eval()
    states = [torch.zeros((2, 1, w)) for w in widths]
    for t, row in enumerate(features[:20]):
        expected = []
        for index, member in enumerate(explicit):
            value, states[index] = member.step(torch.from_numpy(row[None]), states[index])
            expected.append(value.numpy())
        np.testing.assert_allclose(ensemble_pred[t], np.mean(expected, axis=0)[0], atol=1e-5, rtol=1e-5)
    torch_pred, torch_state = ensemble(torch.from_numpy(features[:1]), torch.zeros((2, 1, sum(widths))))
    assert [tuple(s.shape) for s in ensemble.unpack_states(torch_state)] == [(2, 1, w) for w in widths]
    np.testing.assert_allclose(ensemble.pack_states(ensemble.unpack_states(torch_state)).numpy(), torch_state.numpy())


@torch.no_grad()
def test_standardize_tanh_and_weights(tmp_path):
    models = _native([("gru", 8), ("lstm", 6), ("gru", 8)], _transform(kind="standardize_tanh"))
    explicit = _explicit(models)
    weights = [2.0, 1.0, 1.0]
    output = tmp_path / "weighted.onnx"
    result = build_mixed_ensemble([], output, weights=weights, members=explicit)
    assert result["weights"] == [0.5, 0.25, 0.25]
    features = np.random.default_rng(4102).normal(scale=3.0, size=(30, 112)).astype(np.float32)
    pred, _ = _run_graph(output, features)
    states = [torch.zeros((2, 1, w)) for w in (8, 12, 8)]
    for t, row in enumerate(features):
        expected = []
        for index, member in enumerate(explicit):
            value, states[index] = member.step(torch.from_numpy(row[None]), states[index])
            expected.append(value.numpy()[0])
        np.testing.assert_allclose(pred[t], 0.5 * expected[0] + 0.25 * expected[1] + 0.25 * expected[2], atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_gru_only_matches_legacy_split(tmp_path):
    explicit = _explicit(_native([("gru", 8), ("gru", 8)], _transform()))
    legacy = SplitGRUEnsemble(explicit).eval()
    mixed = MixedSplitEnsemble(explicit).eval()
    legacy_state = torch.zeros((2, 2, 8))
    mixed_state = torch.zeros((2, 1, 16))
    for row in torch.randn(30, 1, 112, generator=torch.Generator().manual_seed(4103)):
        legacy_pred, legacy_state = legacy(row, legacy_state)
        mixed_pred, mixed_state = mixed(row, mixed_state)
        torch.testing.assert_close(mixed_pred, legacy_pred, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(mixed_state.reshape(2, 2, 8), legacy_state, atol=1e-5, rtol=1e-5)


def _valid_rows(steps):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(VALID).read_row_group(0, columns=[*FEATURES, "t0", "t1", "is_scored"], use_threads=False)
    features = np.column_stack([table[c].to_numpy() for c in FEATURES]).astype(np.float32)[:steps]
    target = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()]).astype(np.float32)[:steps]
    mask = table["is_scored"].to_numpy().astype(bool)[:steps]
    return features, target, mask


def _wp(target, pred, mask):
    return float(np.mean([weighted_pearson(target[mask, j], np.clip(pred[mask, j], -2, 2)) for j in range(2)]))


def test_int8_graph_matches_mean_of_int8_members_on_real_rows(tmp_path):
    if not VALID.exists():
        pytest.skip("starter pack WNN33 no disponible")
    features, target, mask = _valid_rows(20_000)
    stats_transform = {"kind": "standardize", "center": features.mean(0).tolist(), "scale": (features.std(0) + 1e-3).tolist()}
    models = _native([("gru", 64), ("gru", 64), ("lstm", 48)], stats_transform, seed=4110)
    explicit = _explicit(models)
    fp32 = tmp_path / "mixed_fp32.onnx"
    int8 = tmp_path / "mixed_int8.onnx"
    build_mixed_ensemble([], fp32, quantize="none", members=explicit)
    result = build_mixed_ensemble([], int8, quantize="int8", members=explicit)
    assert result["ops"].get("MatMul", 0) == 0 and result["ops"].get("Gemm", 0) == 0
    ens_fp32, _ = _run_graph(fp32, features)
    ens_int8, _ = _run_graph(int8, features)
    members_int8 = np.mean([_run_graph(p, features)[0] for p in _member_graphs(tmp_path, models, int8=True)], axis=0)
    assert np.isfinite(ens_int8).all()
    # Mismas tolerancias que el split GRU (constructor 32: |ΔWP| < 0,002) y el int8 explícito (corr ≥ 0,999).
    for j in range(2):
        assert np.corrcoef(ens_int8[:, j], members_int8[:, j])[0, 1] >= 0.999
        assert np.corrcoef(ens_int8[:, j], ens_fp32[:, j])[0, 1] >= 0.999
    assert abs(_wp(target, ens_int8, mask) - _wp(target, members_int8, mask)) <= 0.002
    assert abs(_wp(target, ens_int8, mask) - _wp(target, ens_fp32, mask)) <= 0.003


def test_real_checkpoints_pair_int8_matches_members(tmp_path):
    if not VALID.exists() or not all((run / "model.pt").is_file() for run in REAL_RUNS):
        pytest.skip("checkpoints reales o starter pack no disponibles")
    from alfa_connectome.models.gru import load_checkpoint

    features, target, mask = _valid_rows(6_000)
    int8 = tmp_path / "par_int8.onnx"
    result = build_mixed_ensemble([str(run) for run in REAL_RUNS], int8, quantize="int8")
    assert result["inputs"][1] == ["h0", [2, 1, 256 + 448]]
    models = [load_checkpoint(run / "model.pt", map_location="cpu").eval() for run in REAL_RUNS]
    ens, _ = _run_graph(int8, features)
    members = np.mean([_run_graph(p, features)[0] for p in _member_graphs(tmp_path, models, int8=True)], axis=0)
    sel = np.arange(len(features)) >= 99
    for j in range(2):
        assert np.corrcoef(ens[sel, j], members[sel, j])[0, 1] >= 0.999
    assert abs(_wp(target, ens, mask) - _wp(target, members, mask)) <= 0.002


def test_template_runs_mixed_graph_unchanged_and_resets_state(tmp_path):
    models = _native([("gru", 8), ("gru", 8), ("lstm", 6)], _transform())
    runs = _save_runs(tmp_path / "runs", models)
    graph = tmp_path / "mixed_int8.onnx"
    build_mixed_ensemble([str(run) for run in runs], graph, quantize="int8")
    solution_dir = tmp_path / "template"
    (solution_dir / "weights").mkdir(parents=True)
    shutil.copyfile(ROOT / "submissions/template/solution.py", solution_dir / "solution.py")
    shutil.copyfile(graph, solution_dir / "weights/mixed.onnx")
    module = _load_template(solution_dir, "solution_constructor41")
    try:
        model = module.PredictionModel()
        assert model.backend == "ort_ensemble[3]"
        assert model._fast_single  # un solo estado: camino rápido de la plantilla, sin cambios
        assert model.hidden[0].shape == (2, 1, 8 + 8 + 12)
        rng = np.random.default_rng(4104)
        rows = rng.normal(size=(120, 112)).astype(np.float32)
        expected, _ = _run_graph(graph, rows)
        for step, row in enumerate(rows):
            value = model.predict(SimpleNamespace(seq_ix=7, step_in_seq=step, state=row, need_prediction=step >= 99))
            if step < 99:
                assert value is None
            else:
                assert value.shape == (2,) and value.dtype == np.float32 and np.isfinite(value).all()
                np.testing.assert_allclose(value, np.clip(expected[step], -2, 2), atol=1e-6)
        assert np.abs(model.hidden[0]).sum() > 0
        # Reset por seq_ix: la primera fila de la secuencia nueva equivale a un modelo recién creado.
        first = rows[:5]
        fresh = module.PredictionModel()
        for step, row in enumerate(first):
            a = model.predict(SimpleNamespace(seq_ix=8, step_in_seq=step, state=row, need_prediction=True))
            b = fresh.predict(SimpleNamespace(seq_ix=8, step_in_seq=step, state=row, need_prediction=True))
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(model.hidden[0], fresh.hidden[0])
        np.testing.assert_allclose(b, np.clip(expected[4], -2, 2), atol=1e-6)
    finally:
        sys.modules.pop("solution_constructor41", None)


def test_rejections(tmp_path):
    base = _native([("gru", 8)], _transform())[0]
    with pytest.raises(ValueError, match="input_transform"):
        MixedSplitEnsemble(_explicit([base, _native([("lstm", 6)], _transform(0.25))[0]]))
    with pytest.raises(ValueError, match="n_layers"):
        MixedSplitEnsemble(_explicit([base, _native([("lstm", 6)], _transform(), n_layers=1)[0]]))
    torch.manual_seed(0)
    ema = WNN33GRUForecaster(112, 8, 2, 2, rnn="lstm", input_transform=_transform(), output_ema={"init_alpha": 0.7, "per_target": True})
    with pytest.raises(ValueError, match="output_ema"):
        MixedSplitEnsemble(_explicit([base, ema]))
    with pytest.raises(ValueError, match="pesos"):
        MixedSplitEnsemble(_explicit([base, _native([("lstm", 6)], _transform())[0]]), weights=[1.0])
    with pytest.raises(ValueError, match="al menos"):
        MixedSplitEnsemble([])
    runs = _save_runs(tmp_path / "runs", [base])
    duplicate = tmp_path / "dup"
    duplicate.mkdir()
    shutil.copyfile(runs[0] / "model.pt", duplicate / "model.pt")
    with pytest.raises(ValueError, match="duplicados"):
        build_mixed_ensemble([str(runs[0]), str(duplicate)], tmp_path / "x.onnx")
    with pytest.raises(ValueError, match="quantize"):
        build_mixed_ensemble([str(runs[0])], tmp_path / "x.onnx", quantize="static_qdq")


def test_cli_forwards_arguments(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(mixto, "build_mixed_ensemble", lambda *args: seen.setdefault("args", args))
    mixto.main(["a", "b", "--out", str(tmp_path / "o.onnx"), "--quantize", "none", "--pesos", "1", "3"])
    assert seen["args"] == (["a", "b"], str(tmp_path / "o.onnx"), "none", [1.0, 3.0], False)
