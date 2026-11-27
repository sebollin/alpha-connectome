"""Constructor 42: corrector de árboles desplegable (features causales en numpy + TreeEnsembleRegressor ONNX)."""
import importlib.util
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from alfa_connectome.corrector import CLIP, N_FEATURES, batch_features, build_tree_onnx, fit_corrector, predict_offline

lgb = pytest.importorskip("lightgbm")

ROOT = Path(__file__).resolve().parents[1]
SOLUTION = ROOT / "submissions/template_corrector/solution.py"
PACK = ROOT / "data/raw/wnn33/wnn_connectome_starterpack"
VALID = PACK / "datasets/valid.parquet"
FINAL = ROOT / "submissions/ens2_final_all_std_s45s42_corr"
FEATURES = [
    f"i{i}_{group}{j}"
    for i in range(2)
    for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
    for j in range(count)
] + [f"a{i}" for i in range(8)]
WARMUP = 99


def _options():
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    return so


def _toy_student(path: Path, seed=42):
    """Alumno stateful mínimo con el contrato del envío: features (1,112) + h0 (1,8) → prediction (1,2) + h1 (1,8)."""
    rng = np.random.default_rng(seed)
    A = (0.4 * rng.standard_normal((8, 8))).astype(np.float32)
    B = (0.05 * rng.standard_normal((112, 8))).astype(np.float32)
    C = (0.8 * rng.standard_normal((8, 2))).astype(np.float32)
    nodes = [
        helper.make_node("MatMul", ["h0", "A"], ["ha"]),
        helper.make_node("MatMul", ["features", "B"], ["xb"]),
        helper.make_node("Add", ["ha", "xb"], ["pre"]),
        helper.make_node("Tanh", ["pre"], ["h1"]),
        helper.make_node("MatMul", ["h1", "C"], ["prediction"]),
    ]
    graph = helper.make_graph(
        nodes, "toy_student",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 112]), helper.make_tensor_value_info("h0", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 2]), helper.make_tensor_value_info("h1", TensorProto.FLOAT, [1, 8])],
        initializer=[helper.make_tensor(n, TensorProto.FLOAT, v.shape, v.ravel().tolist()) for n, v in (("A", A), ("B", B), ("C", C))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    for key, value in {"competition": "wnn33", "metric_specification": "global_wp"}.items():
        p = model.metadata_props.add()
        p.key, p.value = key, value
    onnx.save(model, str(path))


def _student_offline(path: Path, X: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(path), _options(), providers=["CPUExecutionProvider"])
    h = np.zeros((1, 8), np.float32)
    S = np.empty((len(X), 2), np.float32)
    for t in range(len(X)):
        p, h = sess.run(None, {"features": X[t:t + 1], "h0": h})
        S[t] = p[0]
    return np.clip(S, -CLIP, CLIP)


def _load_solution(folder: Path):
    spec = importlib.util.spec_from_file_location(f"sol_c42_{folder.name}", folder / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PredictionModel()


def _stream(model, seq_ix, X, warmup=WARMUP):
    out = []
    for t in range(len(X)):
        dp = SimpleNamespace(seq_ix=seq_ix, step_in_seq=t, need_prediction=t >= warmup, state=np.ascontiguousarray(X[t]))
        p = model.predict(dp)
        if t < warmup:
            assert p is None
        else:
            assert isinstance(p, np.ndarray) and p.dtype == np.float32 and p.shape == (2,) and np.isfinite(p).all()
            out.append(p.copy())
    return np.asarray(out)


def _read_sequences(n_seq, n_steps=None):
    pq = pytest.importorskip("pyarrow.parquet")
    if not VALID.exists():
        pytest.skip("valid.parquet del pack no disponible")
    pf = pq.ParquetFile(VALID)
    seqs = []
    for g in range(n_seq):
        tab = pf.read_row_group(g, columns=["seq_ix", *FEATURES, "t0", "t1"], use_threads=False)
        X = np.column_stack([tab[c].to_numpy() for c in FEATURES]).astype(np.float32)
        Y = np.column_stack([tab[c].to_numpy() for c in ("t0", "t1")]).astype(np.float32)
        if n_steps:
            X, Y = X[:n_steps], Y[:n_steps]
        seqs.append((int(tab["seq_ix"][0].as_py()), np.ascontiguousarray(X), Y))
    return seqs


@pytest.fixture(scope="module")
def real_case(tmp_path_factory):
    """Tres secuencias reales de valid (la última para ajustar), alumno de juguete y corrector ajustado sobre ella."""
    seqs = _read_sequences(3)
    folder = tmp_path_factory.mktemp("sol_c42")
    shutil.copy(SOLUTION, folder / "solution.py")
    (folder / "weights").mkdir()
    (folder / "corrector").mkdir()
    student = folder / "weights" / "toy_student.onnx"
    _toy_student(student)
    fit_seq, fit_X, fit_Y = seqs[2]
    S_fit = _student_offline(student, fit_X)
    F_fit = batch_features(fit_X, S_fit)[WARMUP:]
    models = fit_corrector(F_fit, S_fit[WARMUP:], fit_Y[WARMUP:], threads=2, rounds=40)
    gamma = 0.5
    (folder / "corrector" / "tree_corrector.onnx").write_bytes(build_tree_onnx(models, gamma).SerializeToString())
    return SimpleNamespace(folder=folder, student=student, seqs=seqs[:2], models=models, gamma=gamma)


def test_streaming_equals_offline_batch(real_case):
    """La solución paso a paso = alumno offline + features batch + LightGBM.predict en 2 secuencias reales completas."""
    model = _load_solution(real_case.folder)
    assert model.corrector is not None
    for seq_ix, X, _ in real_case.seqs:
        got = _stream(model, seq_ix, X)
        S = _student_offline(real_case.student, X)
        F = batch_features(X, S)[WARMUP:]
        ref = predict_offline(real_case.models, F, real_case.gamma, threads=1)
        assert np.abs(got - ref).max() < 2e-5
        # el corrector realmente cambia algo respecto de a + b·S
        affine = np.column_stack([m[0] + m[1] * S[WARMUP:, k] for k, m in enumerate(real_case.models)])
        assert np.abs(got - np.clip(affine, -CLIP, CLIP)).max() > 1e-3


def test_streaming_features_bitwise_equal_batch(real_case):
    """La fila de 459 features que arma el corrector en numpy es idéntica bit a bit a la versión batch."""
    model = _load_solution(real_case.folder)
    seq_ix, X, _ = real_case.seqs[0]
    X = X[:600]
    S = _student_offline(real_case.student, X)
    ref = batch_features(X, S)
    corr = model.corrector
    for t in range(len(X)):
        dp = SimpleNamespace(seq_ix=seq_ix, step_in_seq=t, need_prediction=True, state=np.ascontiguousarray(X[t]))
        model.predict(dp)
        assert np.array_equal(corr.features[0], ref[t]), t


def test_onnx_tree_ensemble_equals_lightgbm(real_case):
    seq_ix, X, _ = real_case.seqs[1]
    S = _student_offline(real_case.student, X)
    F = batch_features(X, S)[WARMUP::7]
    sess = ort.InferenceSession(str(real_case.folder / "corrector" / "tree_corrector.onnx"), _options(), providers=["CPUExecutionProvider"])
    got = np.concatenate([sess.run(None, {"features": F[i:i + 1]})[0] for i in range(len(F))])
    ref = predict_offline(real_case.models, F, real_case.gamma, threads=1)
    assert np.abs(got - ref).max() < 2e-5


def test_onnx_thresholds_exact_at_split_boundaries():
    """Features justo en el umbral de LightGBM y en el float32 siguiente: el grafo debe elegir la misma rama (umbral redondeado hacia abajo)."""
    rng = np.random.default_rng(0)
    n = 8000
    F = rng.standard_normal((n, N_FEATURES)).astype(np.float32)
    F[:, 20] = np.round(F[:, 20], 1)
    Y = (0.4 * F[:, :2] + 0.5 * (F[:, [20, 20]] > 0.25) + 0.3 * rng.standard_normal((n, 2))).astype(np.float32)
    models = fit_corrector(F, F[:, :2], Y, threads=1, rounds=30)
    sess = ort.InferenceSession(build_tree_onnx(models, 1.0).SerializeToString(), _options(), providers=["CPUExecutionProvider"])
    thresholds = []
    for _a, _b, booster in models:
        df = booster.trees_to_dataframe()
        thresholds += list(zip(df["split_feature"].dropna(), df["threshold"].dropna()))
    probe = []
    for feat, thr in thresholds[:200]:
        idx = int(str(feat).replace("Column_", ""))
        for v in (np.float32(thr), np.nextafter(np.float32(thr), np.float32(np.inf)), np.nextafter(np.float32(thr), np.float32(-np.inf))):
            row = F[len(probe) % n].copy()
            row[idx] = v
            probe.append(row)
    probe = np.asarray(probe, np.float32)
    got = np.concatenate([sess.run(None, {"features": probe[i:i + 1]})[0] for i in range(len(probe))])
    ref = predict_offline(models, probe, 1.0, threads=1)
    assert np.abs(got - ref).max() < 2e-5


def test_reset_on_new_sequence(real_case):
    """Correr A y luego B = correr B con un modelo nuevo; B arrancando a mitad de camino se rechaza."""
    (sa, Xa, _), (sb, Xb, _) = real_case.seqs
    Xa, Xb = Xa[:1500], Xb[:1500]
    m1 = _load_solution(real_case.folder)
    _stream(m1, sa, Xa)
    after = _stream(m1, sb, Xb)
    fresh = _stream(_load_solution(real_case.folder), sb, Xb)
    assert np.array_equal(after, fresh)
    with pytest.raises(ValueError):
        m1.predict(SimpleNamespace(seq_ix=sa, step_in_seq=5, need_prediction=False, state=Xa[5]))


def test_causality_future_rows_do_not_change_past(real_case):
    seq_ix, X, _ = real_case.seqs[0]
    X = X[:1200].copy()
    base = _stream(_load_solution(real_case.folder), seq_ix, X)
    cut = 700
    Xp = X.copy()
    Xp[cut:] = Xp[cut:] * 3.0 + 1.0
    pert = _stream(_load_solution(real_case.folder), seq_ix, Xp)
    k = cut - WARMUP  # salidas de los pasos < cut
    assert np.array_equal(base[:k], pert[:k])
    assert not np.allclose(base[k:], pert[k:])


def test_sequence_longer_than_buffer(real_case):
    """Una secuencia de más de 20.000 pasos hace crecer las historias sin romper la equivalencia con la versión batch."""
    seq_ix, X, _ = real_case.seqs[0]
    X = np.ascontiguousarray(np.concatenate([X, X[:400]]))
    model = _load_solution(real_case.folder)
    got = _stream(model, seq_ix, X)
    S = _student_offline(real_case.student, X)
    ref = predict_offline(real_case.models, batch_features(X, S)[WARMUP:], real_case.gamma, threads=1)
    assert got.shape == (len(X) - WARMUP, 2)
    assert np.abs(got - ref).max() < 2e-5


def test_without_corrector_matches_student(real_case, tmp_path):
    shutil.copy(SOLUTION, tmp_path / "solution.py")
    (tmp_path / "weights").mkdir()
    shutil.copy(real_case.student, tmp_path / "weights" / real_case.student.name)
    model = _load_solution(tmp_path)
    assert model.corrector is None
    seq_ix, X, _ = real_case.seqs[0]
    X = X[:400]
    got = _stream(model, seq_ix, X)
    assert np.abs(got - _student_offline(real_case.student, X)[WARMUP:]).max() < 1e-6


@pytest.mark.skipif(not (FINAL / "corrector" / "tree_corrector.onnx").exists(), reason="paquete final (no versionado) ausente")
def test_final_package_streaming_matches_offline():
    """Paquete final real: solución paso a paso = grafo del par (offline) + features batch + ONNX de árboles fila a fila."""
    seq_ix, X, _ = _read_sequences(1, n_steps=1500)[0]
    model = _load_solution(FINAL)
    got = _stream(model, seq_ix, X)
    student = ort.InferenceSession(str(sorted((FINAL / "weights").glob("*.onnx"))[0]), _options(), providers=["CPUExecutionProvider"])
    inputs = student.get_inputs()
    h = np.zeros([int(d) for d in inputs[1].shape], np.float32)
    S = np.empty((len(X), 2), np.float32)
    for t in range(len(X)):
        p, h = student.run(None, {inputs[0].name: X[t:t + 1], inputs[1].name: h})
        S[t] = p[0]
    F = batch_features(X, np.clip(S, -CLIP, CLIP))[WARMUP:]
    trees = ort.InferenceSession(str(FINAL / "corrector" / "tree_corrector.onnx"), _options(), providers=["CPUExecutionProvider"])
    ref = np.concatenate([trees.run(None, {"features": F[i:i + 1]})[0] for i in range(len(F))])
    assert np.abs(got - ref).max() < 1e-5
