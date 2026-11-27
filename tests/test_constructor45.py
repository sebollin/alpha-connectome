"""Constructor 45: corrector de árboles con evaluación sin ramas (``tree_fast.onnx`` + numpy) en ``template_corrector``."""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from alfa_connectome.corrector import CLIP, N_FEATURES, batch_features, build_tree_onnx, fit_corrector, predict_offline
from alfa_connectome.corrector_fast import LEAF_OF_CODE, build_fast_onnx, fast_predict, tables_from_models, tables_from_tree_onnx

from test_constructor42 import SOLUTION, WARMUP, _load_solution, _options, _read_sequences, _stream, _student_offline, _toy_student

lgb = pytest.importorskip("lightgbm")

ROOT = Path(__file__).resolve().parents[1]
FAST_FINAL = ROOT / "submissions/ens2_final_all_std_s45s42_corrfast"
REF_FINAL = ROOT / "submissions/ens2_final_all_std_s45s42_corr"


@pytest.fixture(scope="module")
def fast_case(tmp_path_factory):
    """Dos secuencias reales para evaluar y una tercera para ajustar; misma carpeta con el corrector lento y con el rápido."""
    seqs = _read_sequences(3)
    base = tmp_path_factory.mktemp("sol_c45")
    student = base / "toy_student.onnx"
    _toy_student(student)
    fit_seq, fit_X, fit_Y = seqs[2]
    S_fit = _student_offline(student, fit_X)
    F_fit = batch_features(fit_X, S_fit)[WARMUP:]
    models = fit_corrector(F_fit, S_fit[WARMUP:], fit_Y[WARMUP:], threads=2, rounds=40)
    gamma = 0.5
    tree = build_tree_onnx(models, gamma)
    folders = {}
    for kind in ("slow", "fast"):
        folder = base / kind
        (folder / "weights").mkdir(parents=True)
        (folder / "corrector").mkdir()
        shutil.copy(SOLUTION, folder / "solution.py")
        shutil.copy(student, folder / "weights" / student.name)
        if kind == "slow":
            (folder / "corrector" / "tree_corrector.onnx").write_bytes(tree.SerializeToString())
        else:
            fast = build_fast_onnx(tables_from_tree_onnx(tree))
            (folder / "corrector" / "tree_fast.onnx").write_bytes(fast.SerializeToString())
        folders[kind] = folder
    return SimpleNamespace(folders=folders, student=student, seqs=seqs[:2], models=models, gamma=gamma, tree=tree)


def test_fast_is_selected(fast_case):
    assert type(_load_solution(fast_case.folders["fast"]).corrector).__name__ == "_FastTreeCorrector"
    assert type(_load_solution(fast_case.folders["slow"]).corrector).__name__ == "_TreeCorrector"


def test_fast_streaming_equals_lightgbm_batch(fast_case):
    """Solución rápida paso a paso = alumno offline + features batch + LightGBM.predict, en 2 secuencias reales completas."""
    model = _load_solution(fast_case.folders["fast"])
    for seq_ix, X, _ in fast_case.seqs:
        got = _stream(model, seq_ix, X)
        S = _student_offline(fast_case.student, X)
        ref = predict_offline(fast_case.models, batch_features(X, S)[WARMUP:], fast_case.gamma, threads=1)
        assert np.abs(got - ref).max() < 2e-5
        affine = np.column_stack([m[0] + m[1] * S[WARMUP:, k] for k, m in enumerate(fast_case.models)])
        assert np.abs(got - np.clip(affine, -CLIP, CLIP)).max() > 1e-3


def test_fast_equals_tree_ensemble_path(fast_case):
    """Mismas salidas que la ruta TreeEnsembleRegressor del constructor 42 (tolerancia float)."""
    seq_ix, X, _ = fast_case.seqs[1]
    fast = _stream(_load_solution(fast_case.folders["fast"]), seq_ix, X)
    slow = _stream(_load_solution(fast_case.folders["slow"]), seq_ix, X)
    assert np.abs(fast - slow).max() < 1e-5


def test_fast_onnx_graph_equals_numpy_and_lightgbm(fast_case):
    """El grafo ONNX sin ramas (salida ``prediction``) = numpy ``fast_predict`` = LightGBM."""
    seq_ix, X, _ = fast_case.seqs[0]
    S = _student_offline(fast_case.student, X[:3000])
    F = batch_features(X[:3000], S)[WARMUP::5]
    tables = tables_from_models(fast_case.models, fast_case.gamma)
    sess = ort.InferenceSession(build_fast_onnx(tables).SerializeToString(), _options(), providers=["CPUExecutionProvider"])
    got = np.concatenate([sess.run(["prediction"], {"features": F[i:i + 1]})[0] for i in range(len(F))])
    ref = predict_offline(fast_case.models, F, fast_case.gamma, threads=1)
    assert np.abs(got - ref).max() < 2e-5
    assert np.abs(fast_predict(tables, F) - ref).max() < 2e-5


def test_fast_thresholds_exact_at_boundaries():
    """Features en el umbral de LightGBM y en los float32 vecinos: la evaluación sin ramas elige la misma rama."""
    rng = np.random.default_rng(0)
    n = 8000
    F = rng.standard_normal((n, N_FEATURES)).astype(np.float32)
    F[:, 20] = np.round(F[:, 20], 1)
    Y = (0.4 * F[:, :2] + 0.5 * (F[:, [20, 20]] > 0.25) + 0.3 * rng.standard_normal((n, 2))).astype(np.float32)
    models = fit_corrector(F, F[:, :2], Y, threads=1, rounds=30)
    tables = tables_from_models(models, 1.0)
    probe = []
    for _a, _b, booster in models:
        df = booster.trees_to_dataframe()
        for feat, thr in list(zip(df["split_feature"].dropna(), df["threshold"].dropna()))[:120]:
            idx = int(str(feat).replace("Column_", ""))
            for v in (np.float32(thr), np.nextafter(np.float32(thr), np.float32(np.inf)), np.nextafter(np.float32(thr), np.float32(-np.inf))):
                row = F[len(probe) % n].copy()
                row[idx] = v
                probe.append(row)
    probe = np.asarray(probe, np.float32)
    assert np.abs(fast_predict(tables, probe) - predict_offline(models, probe, 1.0, threads=1)).max() < 2e-5


def _irregular_tree_onnx():
    """TreeEnsembleRegressor a mano con árboles irregulares: sólo hoja, un nivel, rama izquierda profunda y derecha hoja."""
    nodes = {k: [] for k in ("nodes_treeids", "nodes_nodeids", "nodes_featureids", "nodes_modes", "nodes_values",
                             "nodes_truenodeids", "nodes_falsenodeids", "nodes_missing_value_tracks_true")}
    targets = {k: [] for k in ("target_treeids", "target_nodeids", "target_ids", "target_weights")}

    def add(tree, nid, feat=0, mode="LEAF", thr=0.0, t=0, f=0, value=None, target=0):
        for key, v in zip(nodes, (tree, nid, feat, mode, thr, t, f, 0)):
            nodes[key].append(v)
        if mode == "LEAF":
            for key, v in zip(targets, (tree, nid, target, value)):
                targets[key].append(v)

    add(0, 0, value=0.7, target=0)                                                      # árbol sólo hoja
    add(1, 0, 3, "BRANCH_LEQ", 0.1, 1, 2); add(1, 1, value=-0.2, target=1); add(1, 2, value=0.4, target=1)  # un nivel
    add(2, 0, 5, "BRANCH_LEQ", -0.3, 1, 2)                                              # izquierda profunda, derecha hoja
    add(2, 1, 7, "BRANCH_LEQ", 0.2, 3, 4); add(2, 2, value=0.9, target=0)
    add(2, 3, 11, "BRANCH_LEQ", 1.0, 5, 6); add(2, 4, value=-1.1, target=0)
    add(2, 5, value=0.05, target=0); add(2, 6, value=0.33, target=0)
    add(3, 0, 12, "BRANCH_LEQ", 0.0, 1, 2)                                              # izquierda hoja, derecha dos niveles
    add(3, 1, value=0.12, target=1); add(3, 2, 13, "BRANCH_LEQ", 0.5, 3, 4)
    add(3, 3, value=-0.5, target=1); add(3, 4, 14, "BRANCH_LEQ", -0.5, 5, 6)
    add(3, 5, value=0.6, target=1); add(3, 6, value=-0.8, target=1)
    add(4, 0, 2, "BRANCH_LEQ", 0.3, 1, 2); add(4, 1, value=0.25, target=0); add(4, 2, value=-0.15, target=0)  # 3.º del target 0
    node = helper.make_node("TreeEnsembleRegressor", ["features"], ["r"], domain="ai.onnx.ml", n_targets=2, aggregate_function="SUM",
                            post_transform="NONE", base_values=[0.01, -0.02], **nodes, **targets)
    inits = [helper.make_tensor("s_start", TensorProto.INT64, [1], [0]), helper.make_tensor("s_end", TensorProto.INT64, [1], [2]),
             helper.make_tensor("s_axis", TensorProto.INT64, [1], [1]), helper.make_tensor("b_vec", TensorProto.FLOAT, [1, 2], [1.1, 0.9]),
             helper.make_tensor("clip_lo", TensorProto.FLOAT, [], [-CLIP]), helper.make_tensor("clip_hi", TensorProto.FLOAT, [], [CLIP])]
    graph = helper.make_graph(
        [node, helper.make_node("Slice", ["features", "s_start", "s_end", "s_axis"], ["s"]), helper.make_node("Mul", ["s", "b_vec"], ["bs"]),
         helper.make_node("Add", ["r", "bs"], ["raw"]), helper.make_node("Clip", ["raw", "clip_lo", "clip_hi"], ["prediction"])],
        "irregular", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, N_FEATURES])],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 2])], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 1)])
    model.ir_version = 8
    p = model.metadata_props.add()
    p.key, p.value = "affine_b", "[1.1, 0.9]"
    return model


def test_irregular_trees_and_uneven_targets():
    """Hojas tempranas, ramas asimétricas y distinta cantidad de árboles por target (relleno con árboles nulos)."""
    model = _irregular_tree_onnx()
    tables = tables_from_tree_onnx(model)
    assert tables["node_feat"].shape == (6, 8)  # target 0: 3 árboles; target 1: 2 + 1 nulo de relleno
    sess = ort.InferenceSession(model.SerializeToString(), _options(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(3)
    F = rng.standard_normal((4000, N_FEATURES)).astype(np.float32) * 0.8
    ref = np.concatenate([sess.run(None, {"features": F[i:i + 1]})[0] for i in range(len(F))])
    assert np.abs(fast_predict(tables, F) - ref).max() < 1e-6
    fast = ort.InferenceSession(build_fast_onnx(tables).SerializeToString(), _options(), providers=["CPUExecutionProvider"])
    got = np.concatenate([fast.run(["prediction"], {"features": F[i:i + 1]})[0] for i in range(len(F))])
    assert np.abs(got - ref).max() < 1e-6
    assert np.all(tables["leaves"][5] == 0) and np.all(np.isinf(tables["node_thr"][5]))
    assert sorted(np.bincount(LEAF_OF_CODE, minlength=8).tolist()) == [16] * 8


def test_fast_reset_on_new_sequence(fast_case):
    (sa, Xa, _), (sb, Xb, _) = fast_case.seqs
    Xa, Xb = Xa[:1500], Xb[:1500]
    m1 = _load_solution(fast_case.folders["fast"])
    _stream(m1, sa, Xa)
    after = _stream(m1, sb, Xb)
    fresh = _stream(_load_solution(fast_case.folders["fast"]), sb, Xb)
    assert np.array_equal(after, fresh)
    with pytest.raises(ValueError):
        m1.predict(SimpleNamespace(seq_ix=sa, step_in_seq=5, need_prediction=False, state=Xa[5]))


def test_fast_causality_future_rows_do_not_change_past(fast_case):
    seq_ix, X, _ = fast_case.seqs[0]
    X = X[:1200].copy()
    base = _stream(_load_solution(fast_case.folders["fast"]), seq_ix, X)
    cut = 700
    Xp = X.copy()
    Xp[cut:] = Xp[cut:] * 3.0 + 1.0
    pert = _stream(_load_solution(fast_case.folders["fast"]), seq_ix, Xp)
    k = cut - WARMUP
    assert np.array_equal(base[:k], pert[:k])
    assert not np.allclose(base[k:], pert[k:])


def test_fast_sequence_longer_than_buffer(fast_case):
    seq_ix, X, _ = fast_case.seqs[0]
    X = np.ascontiguousarray(np.concatenate([X, X[:400]]))
    got = _stream(_load_solution(fast_case.folders["fast"]), seq_ix, X)
    S = _student_offline(fast_case.student, X)
    ref = predict_offline(fast_case.models, batch_features(X, S)[WARMUP:], fast_case.gamma, threads=1)
    assert got.shape == (len(X) - WARMUP, 2)
    assert np.abs(got - ref).max() < 2e-5


def test_fast_warmup_rows_return_none_and_update_state(fast_case):
    """need_prediction=False devuelve None pero actualiza historias y EMA (mismas salidas que con predicción en todas las filas)."""
    seq_ix, X, _ = fast_case.seqs[1]
    X = X[:400]
    a = _stream(_load_solution(fast_case.folders["fast"]), seq_ix, X)
    b = _stream(_load_solution(fast_case.folders["fast"]), seq_ix, X, warmup=0)[WARMUP:]
    assert np.array_equal(a, b)


FAST_PACKAGES = [ROOT / f"submissions/{name}" for name in ("ens2_final_all_std_s45s42_corrfast", "ens3_final_all_std_s45s43s42_corr", "ens2_final_all_std_s45s42_corr2")]


@pytest.mark.parametrize("folder", FAST_PACKAGES, ids=lambda p: p.name)
def test_final_fast_package_streaming_matches_offline(folder):
    """Paquete real: solución paso a paso = grafo del alumno (offline) + features batch + grafo ``tree_fast.onnx`` fila a fila."""
    if not (folder / "corrector" / "tree_fast.onnx").exists() or not list((folder / "weights").glob("*.onnx")):
        pytest.skip("paquete final (no versionado) ausente")
    seq_ix, X, _ = _read_sequences(1, n_steps=1500)[0]
    model = _load_solution(folder)
    assert type(model.corrector).__name__ == "_FastTreeCorrector"
    got = _stream(model, seq_ix, X)
    student = ort.InferenceSession(str(sorted((folder / "weights").glob("*.onnx"))[0]), _options(), providers=["CPUExecutionProvider"])
    inputs = student.get_inputs()
    h = np.zeros([int(d) for d in inputs[1].shape], np.float32)
    S = np.empty((len(X), 2), np.float32)
    for t in range(len(X)):
        p, h = student.run(None, {inputs[0].name: X[t:t + 1], inputs[1].name: h})
        S[t] = p[0]
    F = batch_features(X, np.clip(S, -CLIP, CLIP))[WARMUP:]
    trees = ort.InferenceSession(str(folder / "corrector" / "tree_fast.onnx"), _options(), providers=["CPUExecutionProvider"])
    ref = np.concatenate([trees.run(["prediction"], {"features": F[i:i + 1]})[0] for i in range(len(F))])
    assert np.abs(got - ref).max() < 1e-5


@pytest.mark.skipif(not (FAST_FINAL / "corrector" / "tree_fast.onnx").exists() or not (REF_FINAL / "corrector" / "tree_corrector.onnx").exists(),
                    reason="paquetes finales (no versionados) ausentes")
def test_final_fast_package_matches_submitted_corrector():
    """Paquete rápido real = paquete enviado (TreeEnsemble) en una secuencia real (tolerancia float)."""
    seq_ix, X, _ = _read_sequences(1, n_steps=2500)[0]
    fast = _stream(_load_solution(FAST_FINAL), seq_ix, X)
    ref = _stream(_load_solution(REF_FINAL), seq_ix, X)
    assert type(_load_solution(FAST_FINAL).corrector).__name__ == "_FastTreeCorrector"
    assert np.abs(fast - ref).max() < 1e-5
