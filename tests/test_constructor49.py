"""Constructor 49 (E108): columnas extra de contexto largo del corrector (``corrector_extra``) y su versión paso a paso en
``template_corrector`` (opt-in por la metadata ``extra_features`` de ``tree_fast.onnx``)."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from alfa_connectome.corrector import CLIP, LGB_PARAMS, N_FEATURES, batch_features, build_tree_onnx, predict_offline
from alfa_connectome.corrector_extra import (ALL_COLUMNS, BLOCK_ORDER, bank_of, block_columns, columns_for, extra_features,
                                             extra_features_many, gain_of, gain_table, parse_spec, spec_json)
from alfa_connectome.corrector_fast import build_fast_onnx, fast_predict, tables_from_tree_onnx

from test_constructor42 import SOLUTION, WARMUP, _load_solution, _options, _read_sequences, _stream, _student_offline, _toy_student

lgb = pytest.importorskip("lightgbm")

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT


def _package(name):
    for base in (ROOT, MAIN):
        p = base / "submissions" / name
        if p.is_dir() and (p / "corrector" / "tree_fast.onnx").exists() and list((p / "weights").glob("*.onnx")):
            return p
    return None


def _naive(X, S, columns):
    """Referencia paso a paso escalar-vectorial (una fila por vez) de las columnas extra."""
    entries, col_entry, col_dev = bank_of(columns)
    gains = np.asarray([gain_of(h) for _, h in entries], np.float32)
    idx = [j for j, _ in entries]
    L = np.zeros(len(entries), np.float32)
    out = np.empty((len(X), len(columns)), np.float32)
    for t in range(len(X)):
        dx = np.abs(X[t] - X[t - 1]) if t else np.zeros(112, np.float32)
        u = np.concatenate([X[t], S[t], np.abs(S[t]), dx]).astype(np.float32)[idx]
        g = np.maximum(gains, np.float32(1.0 / (t + 1.0)))
        D = u - L
        L = L + g * D
        out[t] = np.where(col_dev, D[col_entry], L[col_entry])
    return out


def test_spec_blocks_and_gains():
    assert [len(block_columns(b)) for b in BLOCK_ORDER] == [32, 224, 224, 224, 224]
    assert len(ALL_COLUMNS) == 928 and len(set(ALL_COLUMNS)) == 928
    assert columns_for(["x_dev", "s_ema"]) == block_columns("s_ema") + block_columns("x_dev")
    assert gain_of(0) == 0.0 and abs(gain_of(2048) - (1 - 2 ** (-1 / 2048))) < 1e-9
    spec = parse_spec(spec_json(ALL_COLUMNS))
    assert [(j, h, k) for j, h, k, _g in spec] == ALL_COLUMNS
    G = gain_table([gain_of(16), 0.0], 5000)
    assert G.dtype == np.float32 and G[0].tolist() == [1.0, 1.0] and G[1, 1] == np.float32(0.5)
    assert G[4999, 0] == np.float32(gain_of(16))
    with pytest.raises(ValueError):
        parse_spec(json.dumps({"version": 2, "columns": []}))
    with pytest.raises(ValueError):
        parse_spec(json.dumps({"version": 1, "columns": [[3, 256, "L", 0.5]]}))  # ganancia que no es la de h


def test_batch_equals_naive_and_expanding_mean():
    rng = np.random.default_rng(0)
    T = 1500
    X = rng.standard_normal((T, 112)).astype(np.float32)
    S = np.clip(rng.normal(0, 0.8, (T, 2)), -CLIP, CLIP).astype(np.float32)
    ref = _naive(X, S, ALL_COLUMNS)
    rows = np.sort(rng.choice(T, 400, replace=False))
    assert np.array_equal(extra_features(X, S, rows), ref[rows])
    # varias secuencias a la vez (filas desordenadas) = de a una
    X2 = rng.standard_normal((T, 112)).astype(np.float32)
    S2 = np.clip(rng.normal(0, 0.8, (T, 2)), -CLIP, CLIP).astype(np.float32)
    r2 = rng.permutation(T)[:300]
    many = extra_features_many(np.stack([X, X2]), np.stack([S, S2]), [rows, r2])
    assert np.array_equal(many[0], ref[rows]) and np.array_equal(many[1], _naive(X2, S2, ALL_COLUMNS)[r2])
    # h = ∞: el nivel es la media expandida; el desvío es u_t − media(u_0..u_{t−1})
    c = ALL_COLUMNS.index((7, 0, "L"))
    d = ALL_COLUMNS.index((7, 0, "D"))
    cm = np.cumsum(X[:, 7].astype(np.float64)) / np.arange(1, T + 1)
    assert np.abs(ref[:, c] - cm).max() < 1e-5
    assert np.abs(ref[1:, d] - (X[1:, 7] - cm[:-1])).max() < 1e-5


def test_batch_features_are_causal():
    rng = np.random.default_rng(1)
    T = 1200
    X = rng.standard_normal((T, 112)).astype(np.float32)
    S = np.clip(rng.normal(0, 0.8, (T, 2)), -CLIP, CLIP).astype(np.float32)
    base = extra_features(X, S)
    Xp, Sp = X.copy(), S.copy()
    Xp[700:] = Xp[700:] * 3 + 1
    Sp[700:] = -Sp[700:]
    pert = extra_features(Xp, Sp)
    assert np.array_equal(base[:700], pert[:700]) and not np.allclose(base[700:], pert[700:])


def _fit(F, S, Y, rounds=(40, 35), min_leaf=100, threads=2):
    models = []
    for k in range(2):
        y = np.clip(Y[:, k].astype(np.float64), -CLIP, CLIP)
        b = float(np.dot(S[:, k], y) / max(np.dot(S[:, k], S[:, k]), 1e-9))
        a = float(np.mean(y - b * S[:, k]))
        ds = lgb.Dataset(F, label=y - (a + b * S[:, k]), params={"verbose": -1, "max_bin": 255})
        p = {**LGB_PARAMS, "min_data_in_leaf": min_leaf, "num_threads": threads, "feature_fraction": 1.0}
        models.append((a, b, lgb.train(p, ds, num_boost_round=rounds[k])))
    return models


# columnas extra que el objetivo sintético usa (para que los árboles las elijan): S-L, |S|-D, x-L (EMA), x-D (EMA), x-L (expandida),
# |Δx|-L (EMA)
KEY_COLS = [ALL_COLUMNS.index(c) for c in ((112, 128, "L"), (115, 1024, "D"), (3, 2048, "L"), (20, 256, "D"), (50, 0, "L"),
                                           (116 + 30, 2048, "L"))]


@pytest.fixture(scope="module")
def extra_case(tmp_path_factory):
    """Alumno de juguete + corrector con las 928 columnas extra ajustado en una secuencia real (objetivo sintético que depende de
    columnas extra de todos los tipos); carpeta de solución rápida con la metadata ``extra_features``."""
    seqs = _read_sequences(3)
    base = tmp_path_factory.mktemp("sol_c49")
    student = base / "toy_student.onnx"
    _toy_student(student)
    _, fit_X, _ = seqs[2]
    S_fit = _student_offline(student, fit_X)
    E_fit = extra_features(fit_X, S_fit)
    F_fit = np.concatenate([batch_features(fit_X, S_fit), E_fit], axis=1)[WARMUP:]
    Ek = E_fit[WARMUP:, KEY_COLS]
    z = (Ek - Ek.mean(0)) / (Ek.std(0) + 1e-9)
    rng = np.random.default_rng(3)
    Y = np.column_stack([0.3 * S_fit[WARMUP:, 0] + 0.4 * (z[:, 0] > 0) + 0.3 * (z[:, 2] > 0.5) - 0.3 * (z[:, 4] < 0),
                         0.3 * S_fit[WARMUP:, 1] + 0.4 * (z[:, 1] > 0) + 0.3 * (z[:, 3] < -0.2) + 0.3 * (z[:, 5] > 0.3)])
    Y = (Y + 0.2 * rng.standard_normal(Y.shape)).astype(np.float32)
    models = _fit(F_fit, S_fit[WARMUP:], Y)
    n_feat = N_FEATURES + len(ALL_COLUMNS)
    meta = {"extra_features": spec_json(ALL_COLUMNS)}
    tree = build_tree_onnx(models, 0.5, meta, n_features=n_feat)
    tables = tables_from_tree_onnx(tree)
    folder = base / "e108"
    (folder / "weights").mkdir(parents=True)
    (folder / "corrector").mkdir()
    shutil.copy(SOLUTION, folder / "solution.py")
    shutil.copy(student, folder / "weights" / student.name)
    (folder / "corrector" / "tree_fast.onnx").write_bytes(build_fast_onnx(tables, meta, n_features=n_feat).SerializeToString())
    used = sorted({int(i) - N_FEATURES for i in tables["node_feat"][np.isfinite(tables["node_thr"])] if i >= N_FEATURES})
    return SimpleNamespace(folder=folder, student=student, seqs=seqs[:2], models=models, tables=tables, gamma=0.5, used=used,
                           n_feat=n_feat, meta=meta)


def _offline_features(student, X):
    S = _student_offline(student, X)
    return S, np.concatenate([batch_features(X, S), extra_features(X, S)], axis=1)


def test_trees_use_extra_columns_of_every_kind(extra_case):
    kinds = {ALL_COLUMNS[c][1:] for c in extra_case.used}
    assert set(KEY_COLS) <= set(extra_case.used)
    assert any(h == 0 for h, _ in kinds) and any(k == "D" for _, k in kinds) and any(k == "L" for _, k in kinds)
    model = _load_solution(extra_case.folder)
    corr = model.corrector
    assert type(corr).__name__ == "_FastTreeCorrector" and not corr.members
    assert corr.e_n == len({ALL_COLUMNS[c][:2] for c in extra_case.used})  # sólo las entradas (j, h) usadas del banco
    assert corr.src.shape[0] == N_FEATURES + 2 * corr.e_n and not corr.e_from_x


def test_streaming_equals_offline_batch_lightgbm(extra_case):
    """Solución paso a paso = alumno offline + features batch (459 + 928 extra) + LightGBM, 2 secuencias reales completas."""
    model = _load_solution(extra_case.folder)
    for seq_ix, X, _ in extra_case.seqs:
        got = _stream(model, seq_ix, X)
        S, F = _offline_features(extra_case.student, X)
        ref = predict_offline(extra_case.models, F[WARMUP:], extra_case.gamma, threads=1)
        assert np.abs(got - ref).max() < 2e-5
        assert np.abs(fast_predict(extra_case.tables, F[WARMUP:]) - ref).max() < 2e-5
        affine = np.column_stack([m[0] + m[1] * S[WARMUP:, k] for k, m in enumerate(extra_case.models)])
        assert np.abs(got - np.clip(affine, -CLIP, CLIP)).max() > 1e-3


def test_streaming_extra_features_bitwise_equal_batch(extra_case):
    """Los L y D del banco que arma la solución son idénticos bit a bit a ``extra_features`` en cada fila (columnas usadas)."""
    model = _load_solution(extra_case.folder)
    corr = model.corrector
    seq_ix, X, _ = extra_case.seqs[0]
    X = X[:3000]
    _, F = _offline_features(extra_case.student, X)
    cols = np.asarray(extra_case.used, np.int64)
    pos = corr.extra_remap[N_FEATURES + cols]
    for t in range(len(X)):
        dp = SimpleNamespace(seq_ix=seq_ix, step_in_seq=t, need_prediction=t >= WARMUP, state=np.ascontiguousarray(X[t]))
        model.predict(dp)
        assert np.array_equal(corr.src[pos], F[t, N_FEATURES + cols]), t


def test_reset_causality_and_warmup(extra_case):
    (sa, Xa, _), (sb, Xb, _) = extra_case.seqs
    Xa, Xb = Xa[:1500], Xb[:1500]
    m1 = _load_solution(extra_case.folder)
    _stream(m1, sa, Xa)
    assert np.array_equal(_stream(m1, sb, Xb), _stream(_load_solution(extra_case.folder), sb, Xb))
    base = _stream(_load_solution(extra_case.folder), sa, Xa)
    Xp = Xa.copy()
    Xp[700:] = Xp[700:] * 3.0 + 1.0
    pert = _stream(_load_solution(extra_case.folder), sa, Xp)
    assert np.array_equal(base[:700 - WARMUP], pert[:700 - WARMUP])
    assert not np.allclose(base[700 - WARMUP:], pert[700 - WARMUP:])
    a = _stream(_load_solution(extra_case.folder), sa, Xa[:400])
    b = _stream(_load_solution(extra_case.folder), sa, Xa[:400], warmup=0)[WARMUP:]
    assert np.array_equal(a, b)


def test_sequence_longer_than_buffer(extra_case):
    """Más de 20.000 pasos: crecen las historias y la tabla de ganancias sin romper la equivalencia con la versión batch."""
    seq_ix, X, _ = extra_case.seqs[0]
    X = np.ascontiguousarray(np.concatenate([X, X[:300]]))
    got = _stream(_load_solution(extra_case.folder), seq_ix, X)
    _, F = _offline_features(extra_case.student, X)
    ref = predict_offline(extra_case.models, F[WARMUP:], extra_case.gamma, threads=1)
    assert got.shape == (len(X) - WARMUP, 2) and np.abs(got - ref).max() < 2e-5


def _rewrite_meta(src_folder, dst_folder, change):
    shutil.copytree(src_folder, dst_folder)
    path = dst_folder / "corrector" / "tree_fast.onnx"
    m = onnx.load(str(path))
    props = {p.key: p.value for p in m.metadata_props}
    change(props)
    del m.metadata_props[:]
    for k, v in props.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(path))


def test_invalid_extra_metadata_is_rejected(extra_case, tmp_path):
    def drop_last_column(props):
        spec = json.loads(props["extra_features"])
        spec["columns"] = spec["columns"][:-1]
        props["extra_features"] = json.dumps(spec)

    def bad_version(props):
        spec = json.loads(props["extra_features"])
        spec["version"] = 7
        props["extra_features"] = json.dumps(spec)

    def dropped(props):
        del props["extra_features"]

    for i, change in enumerate((drop_last_column, bad_version, dropped)):
        folder = tmp_path / f"bad{i}"
        _rewrite_meta(extra_case.folder, folder, change)
        with pytest.raises(ValueError):
            _load_solution(folder)


def test_x_only_extra_columns_take_from_x_directly(tmp_path):
    """Con columnas extra sólo de x (x_dev + x_exp) el banco toma las entradas directamente de la fila x (sin copiarla): misma
    predicción que la versión batch + LightGBM."""
    seqs = _read_sequences(3, n_steps=4000)
    student = tmp_path / "toy_student.onnx"
    _toy_student(student)
    _, X, _ = seqs[2]
    S = _student_offline(student, X)
    cols = columns_for(["x_dev", "x_exp"])
    E = extra_features(X, S, None, cols)
    F = np.concatenate([batch_features(X, S), E], axis=1)[WARMUP:]
    Ek = E[WARMUP:, [cols.index((9, 256, "D")), cols.index((60, 0, "L"))]]
    rng = np.random.default_rng(5)
    Y = np.column_stack([0.3 * S[WARMUP:, 0] + 0.5 * (Ek[:, 0] > np.median(Ek[:, 0])),
                         0.3 * S[WARMUP:, 1] - 0.5 * (Ek[:, 1] > np.median(Ek[:, 1]))]) + 0.2 * rng.standard_normal((len(F), 2))
    models = _fit(F, S[WARMUP:], Y.astype(np.float32), rounds=(25, 25))
    n_feat = N_FEATURES + len(cols)
    meta = {"extra_features": spec_json(cols)}
    tables = tables_from_tree_onnx(build_tree_onnx(models, 0.5, meta, n_features=n_feat))
    f = tmp_path / "xonly"
    (f / "weights").mkdir(parents=True)
    (f / "corrector").mkdir()
    shutil.copy(SOLUTION, f / "solution.py")
    shutil.copy(student, f / "weights" / student.name)
    (f / "corrector" / "tree_fast.onnx").write_bytes(build_fast_onnx(tables, meta, n_features=n_feat).SerializeToString())
    model = _load_solution(f)
    assert model.corrector.e_n > 0 and model.corrector.e_from_x
    seq_ix, Xs, _ = seqs[0]
    got = _stream(model, seq_ix, Xs)
    Ss = _student_offline(student, Xs)
    Fs = np.concatenate([batch_features(Xs, Ss), extra_features(Xs, Ss, None, cols)], axis=1)[WARMUP:]
    assert np.abs(got - predict_offline(models, Fs, 0.5, threads=1)).max() < 2e-5


def test_extra_metadata_without_used_columns_is_the_classic_corrector(tmp_path):
    """Un corrector con metadata ``extra_features`` cuyos árboles no usan columnas extra se comporta como el clásico (459)."""
    seqs = _read_sequences(3, n_steps=3000)
    student = tmp_path / "toy_student.onnx"
    _toy_student(student)
    _, X, Y = seqs[2]
    S = _student_offline(student, X)
    F = batch_features(X, S)[WARMUP:]
    models = _fit(F, S[WARMUP:], Y[WARMUP:], rounds=(20, 20))
    cols = columns_for(["s_ema"])
    n_feat = N_FEATURES + len(cols)
    meta = {"extra_features": spec_json(cols)}
    tables_e = tables_from_tree_onnx(build_tree_onnx(models, 0.5, meta, n_features=n_feat))
    tables_c = tables_from_tree_onnx(build_tree_onnx(models, 0.5))
    folders = {}
    for name, tables, md, nf in (("e", tables_e, meta, n_feat), ("c", tables_c, None, N_FEATURES)):
        f = tmp_path / name
        (f / "weights").mkdir(parents=True)
        (f / "corrector").mkdir()
        shutil.copy(SOLUTION, f / "solution.py")
        shutil.copy(student, f / "weights" / student.name)
        (f / "corrector" / "tree_fast.onnx").write_bytes(build_fast_onnx(tables, md, n_features=nf).SerializeToString())
        folders[name] = f
    me, mc = _load_solution(folders["e"]), _load_solution(folders["c"])
    assert me.corrector.e_n == 0 and me.corrector.src.shape[0] == N_FEATURES
    seq_ix, Xs, _ = seqs[0]
    assert np.array_equal(_stream(me, seq_ix, Xs), _stream(mc, seq_ix, Xs))


OLD_PACKAGE = "ens2_final_all_std_s45s42_corr_e107q1t800"


def test_old_package_behaviour_is_byte_identical(tmp_path):
    """El envío 54 (e107q1t800, sin ``extra_features``) da las mismas salidas, bit a bit, con su ``solution.py`` y con la plantilla
    nueva; la plantilla nueva no activa el banco extra."""
    pkg = _package(OLD_PACKAGE)
    if pkg is None:
        pytest.skip("paquete e107q1t800 (no versionado) ausente")
    new = tmp_path / "new"
    new.mkdir()
    shutil.copytree(pkg / "weights", new / "weights")
    shutil.copytree(pkg / "corrector", new / "corrector")
    shutil.copy(SOLUTION, new / "solution.py")
    seq_ix, X, _ = _read_sequences(1, n_steps=3000)[0]
    m_old, m_new = _load_solution(pkg), _load_solution(new)
    assert m_new.corrector.extra_columns is None and m_new.corrector.e_n == 0
    assert m_new.corrector.step.__func__ is type(m_new.corrector).step
    assert np.array_equal(_stream(m_old, seq_ix, X), _stream(m_new, seq_ix, X))


E108_PACKAGES = ["ens2_final_all_std_s45s42_corr_e108_t800", "ens2_final_all_std_s45s42_corr_e108_t400"]


@pytest.mark.parametrize("name", E108_PACKAGES)
def test_e108_package_streaming_matches_offline(name):
    """Paquetes E108 reales: solución paso a paso = grafo del alumno (offline) + features batch (459 + extra) + ``tree_fast.onnx``."""
    folder = _package(name)
    if folder is None:
        pytest.skip(f"paquete {name} (no versionado) ausente")
    seq_ix, X, _ = _read_sequences(1, n_steps=2000)[0]
    model = _load_solution(folder)
    assert type(model.corrector).__name__ == "_FastTreeCorrector" and model.corrector.e_n > 0
    got = _stream(model, seq_ix, X)
    student = ort.InferenceSession(str(sorted((folder / "weights").glob("*.onnx"))[0]), _options(), providers=["CPUExecutionProvider"])
    inputs = student.get_inputs()
    states = [np.zeros([int(d) for d in i.shape], np.float32) for i in inputs[1:]]
    S = np.empty((len(X), 2), np.float32)
    for t in range(len(X)):
        feed = {inputs[0].name: X[t:t + 1]}
        feed.update({i.name: s for i, s in zip(inputs[1:], states)})
        out = student.run(None, feed)
        S[t] = out[0][0]
        states = list(out[1:1 + len(states)])
    S = np.clip(S, -CLIP, CLIP)
    meta = {p.key: p.value for p in onnx.load(str(folder / "corrector" / "tree_fast.onnx")).metadata_props}
    cols = [c[:3] for c in parse_spec(meta["extra_features"])]
    F = np.concatenate([batch_features(X, S), extra_features(X, S, None, cols)], axis=1)[WARMUP:]
    trees = ort.InferenceSession(str(folder / "corrector" / "tree_fast.onnx"), _options(), providers=["CPUExecutionProvider"])
    ref = np.concatenate([trees.run(["prediction"], {"features": F[i:i + 1]})[0] for i in range(len(F))])
    assert np.abs(got - ref).max() < 1e-5
