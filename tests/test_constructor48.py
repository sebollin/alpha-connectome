"""Constructor 48: corrector rápido (sin ramas) con árboles de profundidad D > 3 en ``corrector_fast`` y ``template_corrector``."""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from alfa_connectome.corrector import CLIP, LGB_PARAMS, N_FEATURES, batch_features, build_tree_onnx, predict_offline
from alfa_connectome.corrector_fast import (LEAF_OF_CODE, build_fast_onnx, fast_predict, table_depth, tables_from_models,
                                            tables_from_tree_onnx)

from test_constructor42 import SOLUTION, WARMUP, _load_solution, _options, _read_sequences, _stream, _student_offline, _toy_student

lgb = pytest.importorskip("lightgbm")

ROOT = Path(__file__).resolve().parents[1]


def _fit(F, S, Y, depth, rounds=(30, 37), min_leaf=20, threads=1):
    """Afín + LightGBM de profundidad ``depth`` por target (distinta cantidad de árboles por target)."""
    models = []
    for k in range(2):
        y = np.clip(Y[:, k].astype(np.float64), -CLIP, CLIP)
        b = float(np.dot(S[:, k], y) / max(np.dot(S[:, k], S[:, k]), 1e-9))
        a = float(np.mean(y - b * S[:, k]))
        ds = lgb.Dataset(F, label=y - (a + b * S[:, k]), params={"verbose": -1, "max_bin": 255})
        p = {**LGB_PARAMS, "max_depth": depth, "num_leaves": 2 ** depth, "min_data_in_leaf": min_leaf, "num_threads": threads}
        models.append((a, b, lgb.train(p, ds, num_boost_round=rounds[k])))
    return models


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    n = 12000
    F = rng.standard_normal((n, N_FEATURES)).astype(np.float32)
    F[:, 30] = np.round(F[:, 30], 1)
    Y = (0.4 * F[:, :2] + 0.5 * (F[:, [30, 31]] > 0.25) * (F[:, [40, 41]] > -0.3) + 0.3 * rng.standard_normal((n, 2)))
    return F, Y.astype(np.float32)


@pytest.mark.parametrize("depth", [4, 5])
def test_deep_tables_numpy_onnx_equal_lightgbm(synthetic, depth):
    """Tablas (T, 2^D), numpy y ONNX rápido (recorrido por niveles) = LightGBM = TreeEnsembleRegressor."""
    F, Y = synthetic
    models = _fit(F, F[:, :2], Y, depth)
    tree = build_tree_onnx(models, 0.7)
    tables = tables_from_tree_onnx(tree)
    assert tables["node_feat"].shape[1] == 2 ** depth and table_depth(tables) == depth
    probe = F[:2500]
    ref = predict_offline(models, probe, 0.7, threads=1)
    assert np.abs(fast_predict(tables, probe) - ref).max() < 2e-6
    fast = build_fast_onnx(tables)
    meta = {p.key: p.value for p in fast.metadata_props}
    assert meta["slots"] == str(2 ** depth) and meta["leaves"] == str(2 ** depth) and meta["depth"] == str(depth)
    sess = ort.InferenceSession(fast.SerializeToString(), _options(), providers=["CPUExecutionProvider"])
    got = np.concatenate([sess.run(["prediction"], {"features": probe[i:i + 1]})[0] for i in range(len(probe))])
    assert np.abs(got - ref).max() < 2e-6
    te = ort.InferenceSession(tree.SerializeToString(), _options(), providers=["CPUExecutionProvider"])
    ref_te = np.concatenate([te.run(None, {"features": probe[i:i + 1]})[0] for i in range(len(probe))])
    assert np.abs(ref_te - ref).max() < 2e-6


def test_depth3_trees_keep_classic_tables_and_forced_depth_is_exact(synthetic):
    """Árboles de profundidad ≤ 3 siguen dando tablas (T, 8) y el ONNX de siempre (sin metadata ``depth``); forzar D mayor no cambia
    la predicción (las ranuras de relleno tienen umbral +inf y las hojas se repiten)."""
    F, Y = synthetic
    models = _fit(F, F[:, :2], Y, 3)
    tree = build_tree_onnx(models, 0.5)
    t3 = tables_from_tree_onnx(tree)
    assert t3["node_feat"].shape[1] == 8
    assert "depth" not in {p.key for p in build_fast_onnx(t3).metadata_props}
    ref = predict_offline(models, F[:2000], 0.5, threads=1)
    for D in (3, 4, 5):
        t = tables_from_tree_onnx(tree, depth=D)
        assert t["node_feat"].shape[1] == 2 ** D
        assert np.abs(fast_predict(t, F[:2000]) - ref).max() < 2e-6
    with pytest.raises(ValueError):
        tables_from_tree_onnx(build_tree_onnx(_fit(F, F[:, :2], Y, 4, rounds=(5, 5)), 0.5), depth=3)
    assert sorted(np.bincount(LEAF_OF_CODE, minlength=8).tolist()) == [16] * 8


def test_deep_thresholds_exact_at_boundaries(synthetic):
    """Features en el umbral y en los float32 vecinos con árboles de profundidad 5: misma rama que LightGBM."""
    F, Y = synthetic
    models = _fit(F, F[:, :2], Y, 5, rounds=(20, 20))
    tables = tables_from_models(models, 1.0)
    probe = []
    for _a, _b, booster in models:
        df = booster.trees_to_dataframe()
        for feat, thr in list(zip(df["split_feature"].dropna(), df["threshold"].dropna()))[:150]:
            idx = int(str(feat).replace("Column_", ""))
            for v in (np.float32(thr), np.nextafter(np.float32(thr), np.float32(np.inf)), np.nextafter(np.float32(thr), np.float32(-np.inf))):
                row = F[len(probe) % len(F)].copy()
                row[idx] = v
                probe.append(row)
    probe = np.asarray(probe, np.float32)
    assert np.abs(fast_predict(tables, probe) - predict_offline(models, probe, 1.0, threads=1)).max() < 2e-6


@pytest.fixture(scope="module")
def deep_case(tmp_path_factory):
    """Alumno de juguete + correctores de profundidad 4 y 5 ajustados en una secuencia real; carpetas de solución rápida."""
    seqs = _read_sequences(3)
    base = tmp_path_factory.mktemp("sol_c48")
    student = base / "toy_student.onnx"
    _toy_student(student)
    _, fit_X, fit_Y = seqs[2]
    S_fit = _student_offline(student, fit_X)
    F_fit = batch_features(fit_X, S_fit)[WARMUP:]
    cases = {}
    for depth in (4, 5):
        models = _fit(F_fit, S_fit[WARMUP:], fit_Y[WARMUP:], depth, rounds=(40, 33), min_leaf=100, threads=2)
        tree = build_tree_onnx(models, 0.5)
        tables = tables_from_tree_onnx(tree)
        folder = base / f"d{depth}"
        (folder / "weights").mkdir(parents=True)
        (folder / "corrector").mkdir()
        shutil.copy(SOLUTION, folder / "solution.py")
        shutil.copy(student, folder / "weights" / student.name)
        (folder / "corrector" / "tree_fast.onnx").write_bytes(build_fast_onnx(tables).SerializeToString())
        slow = base / f"d{depth}_slow"
        (slow / "weights").mkdir(parents=True)
        (slow / "corrector").mkdir()
        shutil.copy(SOLUTION, slow / "solution.py")
        shutil.copy(student, slow / "weights" / student.name)
        (slow / "corrector" / "tree_corrector.onnx").write_bytes(tree.SerializeToString())
        cases[depth] = SimpleNamespace(folder=folder, slow=slow, models=models, tables=tables)
    return SimpleNamespace(student=student, seqs=seqs[:2], cases=cases, gamma=0.5)


@pytest.mark.parametrize("depth", [4, 5])
def test_deep_streaming_equals_lightgbm_batch(deep_case, depth):
    """Solución rápida paso a paso con árboles de profundidad D = alumno offline + features batch + LightGBM, 2 secuencias reales."""
    c = deep_case.cases[depth]
    model = _load_solution(c.folder)
    assert type(model.corrector).__name__ == "_FastTreeCorrector" and model.corrector.depth == depth
    for seq_ix, X, _ in deep_case.seqs:
        got = _stream(model, seq_ix, X)
        S = _student_offline(deep_case.student, X)
        ref = predict_offline(c.models, batch_features(X, S)[WARMUP:], deep_case.gamma, threads=1)
        assert np.abs(got - ref).max() < 2e-5
        affine = np.column_stack([m[0] + m[1] * S[WARMUP:, k] for k, m in enumerate(c.models)])
        assert np.abs(got - np.clip(affine, -CLIP, CLIP)).max() > 1e-3


@pytest.mark.parametrize("depth", [4, 5])
def test_deep_equals_tree_ensemble_path(deep_case, depth):
    c = deep_case.cases[depth]
    seq_ix, X, _ = deep_case.seqs[1]
    X = X[:4000]
    fast = _stream(_load_solution(c.folder), seq_ix, X)
    slow = _stream(_load_solution(c.slow), seq_ix, X)
    assert np.abs(fast - slow).max() < 1e-5


def test_deep_reset_causality_and_warmup(deep_case):
    c = deep_case.cases[5]
    (sa, Xa, _), (sb, Xb, _) = deep_case.seqs
    Xa, Xb = Xa[:1500], Xb[:1500]
    m1 = _load_solution(c.folder)
    _stream(m1, sa, Xa)
    assert np.array_equal(_stream(m1, sb, Xb), _stream(_load_solution(c.folder), sb, Xb))
    base = _stream(_load_solution(c.folder), sa, Xa)
    Xp = Xa.copy()
    Xp[700:] = Xp[700:] * 3.0 + 1.0
    pert = _stream(_load_solution(c.folder), sa, Xp)
    assert np.array_equal(base[:700 - WARMUP], pert[:700 - WARMUP])
    assert not np.allclose(base[700 - WARMUP:], pert[700 - WARMUP:])
    a = _stream(_load_solution(c.folder), sa, Xa[:400])
    b = _stream(_load_solution(c.folder), sa, Xa[:400], warmup=0)[WARMUP:]
    assert np.array_equal(a, b)


def test_deep_rejects_bad_slots(deep_case, tmp_path):
    """Metadata ``slots`` que no es 2^D (D ≥ 3) se rechaza al cargar."""
    c = deep_case.cases[4]
    folder = tmp_path / "bad"
    shutil.copytree(c.folder, folder)
    m = onnx.load(str(folder / "corrector" / "tree_fast.onnx"))
    for p in m.metadata_props:
        if p.key == "slots":
            p.value = "12"
    onnx.save(m, str(folder / "corrector" / "tree_fast.onnx"))
    with pytest.raises(ValueError):
        _load_solution(folder)


C48_PACKAGES = sorted((ROOT / "submissions").glob("*_corr_e107*"))


@pytest.mark.parametrize("folder", [p for p in C48_PACKAGES if p.is_dir()] or [None], ids=lambda p: getattr(p, "name", "ninguno"))
def test_c48_package_streaming_matches_offline(folder):
    """Paquetes E107 reales: solución paso a paso = grafo del alumno (offline) + features batch + ``tree_fast.onnx`` fila a fila."""
    if folder is None or not (folder / "corrector" / "tree_fast.onnx").exists() or not list((folder / "weights").glob("*.onnx")):
        pytest.skip("paquetes E107 (no versionados) ausentes")
    seq_ix, X, _ = _read_sequences(1, n_steps=1500)[0]
    model = _load_solution(folder)
    assert type(model.corrector).__name__ == "_FastTreeCorrector"
    got = _stream(model, seq_ix, X)
    student = ort.InferenceSession(str(sorted((folder / "weights").glob("*.onnx"))[0]), _options(), providers=["CPUExecutionProvider"])
    inputs = student.get_inputs()
    # el grafo del par tiene un estado; el del single explícito, uno por capa (h0_0, h0_1): se alimentan todos, en orden
    states = [np.zeros([int(d) for d in i.shape], np.float32) for i in inputs[1:]]
    S = np.empty((len(X), 2), np.float32)
    for t in range(len(X)):
        feed = {inputs[0].name: X[t:t + 1]}
        feed.update({i.name: s for i, s in zip(inputs[1:], states)})
        out = student.run(None, feed)
        S[t] = out[0][0]
        states = list(out[1:1 + len(states)])
    F = batch_features(X, np.clip(S, -CLIP, CLIP))[WARMUP:]
    trees = ort.InferenceSession(str(folder / "corrector" / "tree_fast.onnx"), _options(), providers=["CPUExecutionProvider"])
    ref = np.concatenate([trees.run(["prediction"], {"features": F[i:i + 1]})[0] for i in range(len(F))])
    assert np.abs(got - ref).max() < 1e-5
