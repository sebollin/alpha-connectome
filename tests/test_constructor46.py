"""Constructor 46: fusión genérica de grafos step (``alfa_connectome.fusion``), salidas por miembro en ``template_corrector`` y
corrector "por miembro" (469 features)."""
import importlib.util
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from alfa_connectome.corrector import (
    CLIP, N_FEATURES, N_FEATURES_MEMBERS, batch_features, build_tree_onnx, fit_corrector, member_features, predict_offline,
)
from alfa_connectome.corrector_fast import build_fast_onnx, fast_predict, tables_from_tree_onnx
from alfa_connectome.fusion import (
    MEMBER_PREDICTIONS, add_split_member_heads, fuse_step_models, member_mean, run_fused, run_members, split_state,
)

from test_constructor42 import WARMUP, _read_sequences

ROOT = Path(__file__).resolve().parents[1]
SIMPLE = ROOT / "submissions/template/solution.py"
CORR = ROOT / "submissions/template_corrector/solution.py"
X_RUNS = [ROOT / f"runs/e101_lstm_gru_anneal4_s{s}/model_int8.onnx" for s in (45, 43)]
# el mismo grafo del par enviado (sha256 76b7f4a8…) dentro del paquete corrfast, cuya carpeta sí se versiona
GRU_FINAL_PAIR = ROOT / "submissions/ens2_final_all_std_s45s42_corrfast/weights/ens2_final_all_std_s45s42_int8.onnx"
GRU_FINAL_RUNS = [ROOT / f"runs/e68_std_all_anneal4_s{s}" for s in (45, 42)]
PKG_MEM = ROOT / "submissions/ens2_final_all_std_s45s42_corrmem"


def _meta(model, extra=None):
    for key, value in {"competition": "wnn33", "metric_specification": "global_wp", **(extra or {})}.items():
        p = model.metadata_props.add()
        p.key, p.value = key, value


def _toy(path: Path, state_shapes, seed=0, split_state=False, quantize=False, shared_norm=True):
    """Miembro stateful de juguete: cada estado se aplana, h' = tanh(h·A + x̃·B) y prediction = Σ h'·C (x̃ = (x − c)/s).

    ``split_state``: un único estado (1, Σw) que se parte con Split(eje 1) y se vuelve a armar con Concat(eje 1) (ruta de merge)."""
    rng = np.random.default_rng(seed)
    center = np.linspace(-0.5, 0.5, 112).astype(np.float32) if shared_norm else rng.standard_normal(112).astype(np.float32)
    scale = np.linspace(1.0, 2.0, 112).astype(np.float32)
    nodes = [helper.make_node("Sub", ["features", "center"], ["xc"]), helper.make_node("Div", ["xc", "scale"], ["xn"])]
    inits = [numpy_helper.from_array(center, "center"), numpy_helper.from_array(scale, "scale")]
    widths = [int(np.prod(s)) for s in state_shapes]
    if split_state:
        inputs = [helper.make_tensor_value_info("state_in", TensorProto.FLOAT, [1, sum(widths)])]
        outputs_state = [helper.make_tensor_value_info("state_out", TensorProto.FLOAT, [1, sum(widths)])]
        inits.append(numpy_helper.from_array(np.asarray(widths, np.int64), "sizes"))
        nodes.append(helper.make_node("Split", ["state_in", "sizes"], [f"h{j}" for j in range(len(widths))], axis=1))
        flats = [f"h{j}" for j in range(len(widths))]
    else:
        inputs = [helper.make_tensor_value_info(f"h0_{j}", TensorProto.FLOAT, list(s)) for j, s in enumerate(state_shapes)]
        outputs_state = [helper.make_tensor_value_info(f"h1_{j}", TensorProto.FLOAT, list(s)) for j, s in enumerate(state_shapes)]
        flats = []
        for j, w in enumerate(widths):
            inits.append(numpy_helper.from_array(np.asarray([1, w], np.int64), f"flat{j}"))
            nodes.append(helper.make_node("Reshape", [f"h0_{j}", f"flat{j}"], [f"h{j}"]))
            flats.append(f"h{j}")
    preds = []
    news = []
    for j, w in enumerate(widths):
        A = (0.5 * rng.standard_normal((w, w)) / np.sqrt(w)).astype(np.float32)
        Bm = (0.3 * rng.standard_normal((112, w)) / np.sqrt(112)).astype(np.float32)
        C = rng.standard_normal((w, 2)).astype(np.float32)
        inits += [numpy_helper.from_array(A, f"A{j}"), numpy_helper.from_array(Bm, f"B{j}"), numpy_helper.from_array(C, f"C{j}")]
        nodes += [
            helper.make_node("MatMul", [flats[j], f"A{j}"], [f"ha{j}"]),
            helper.make_node("MatMul", ["xn", f"B{j}"], [f"xb{j}"]),
            helper.make_node("Add", [f"ha{j}", f"xb{j}"], [f"pre{j}"]),
            helper.make_node("Tanh", [f"pre{j}"], [f"new{j}"]),
            helper.make_node("MatMul", [f"new{j}", f"C{j}"], [f"p{j}"]),
        ]
        news.append(f"new{j}")
        preds.append(f"p{j}")
    acc = preds[0]
    for j in range(1, len(preds)):
        nodes.append(helper.make_node("Add", [acc, preds[j]], [f"acc{j}"]))
        acc = f"acc{j}"
    nodes.append(helper.make_node("Identity", [acc], ["prediction"]))
    if split_state:
        nodes.append(helper.make_node("Concat", news, ["state_out"], axis=1))
    else:
        for j, s in enumerate(state_shapes):
            inits.append(numpy_helper.from_array(np.asarray(s, np.int64), f"shape{j}"))
            nodes.append(helper.make_node("Reshape", [news[j], f"shape{j}"], [f"h1_{j}"]))
    graph = helper.make_graph(
        nodes, "toy", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 112])] + inputs,
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 2])] + outputs_state, initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    _meta(model, {"seed": str(seed)})
    onnx.save(model, str(path))
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q = path.with_name(path.stem + "_int8.onnx")
        quantize_dynamic(str(path), str(q), weight_type=QuantType.QInt8)
        m = onnx.load(str(q))
        del m.metadata_props[:]
        _meta(m, {"seed": str(seed), "quantization": "int8"})
        onnx.save(m, str(q))
        return q
    return path


def _rows(n=300, seed=3):
    return np.random.default_rng(seed).standard_normal((n, 112)).astype(np.float32)


def _load(solution: Path, folder: Path, weights: list[Path], extra: dict | None = None):
    (folder / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy(solution, folder / "solution.py")
    for i, w in enumerate(weights):
        shutil.copy(w, folder / "weights" / f"{i:02d}_{w.name}")
    for rel, src in (extra or {}).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, folder / rel)
    spec = importlib.util.spec_from_file_location(f"sol_c46_{folder.name}", folder / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PredictionModel()


def _stream(model, seq, X, warmup=WARMUP, members=False):
    out, mem = [], []
    for t in range(len(X)):
        dp = SimpleNamespace(seq_ix=seq, step_in_seq=t, need_prediction=t >= warmup, state=np.ascontiguousarray(X[t]))
        p = model.predict(dp)
        if t < warmup:
            assert p is None
        else:
            assert isinstance(p, np.ndarray) and p.dtype == np.float32 and p.shape == (2,) and np.isfinite(p).all()
            out.append(p.copy())
        if members:
            mem.append(model.member_predictions.copy())
    return (np.asarray(out), np.asarray(mem)) if members else np.asarray(out)


@pytest.fixture(scope="module")
def toys(tmp_path_factory):
    d = tmp_path_factory.mktemp("toys46")
    return {
        "a": _toy(d / "a.onnx", [(1, 8)], seed=1),
        "b": _toy(d / "b.onnx", [(1, 4), (1, 6)], seed=2),
        "c": _toy(d / "c.onnx", [(2, 1, 5)], seed=3),
        "s": _toy(d / "s.onnx", [(1, 6), (1, 3)], seed=4, split_state=True),
        "t": _toy(d / "t.onnx", [(1, 5), (1, 7)], seed=5, split_state=True),
        "qa": _toy(d / "qa.onnx", [(1, 16)], seed=6, quantize=True),
        "qb": _toy(d / "qb.onnx", [(1, 12), (1, 4)], seed=7, quantize=True),
    }


@pytest.mark.parametrize("names,weights", [(("a", "b"), None), (("a", "b", "c"), None), (("s", "t", "a"), None),
                                           (("qa", "qb"), None), (("a", "c"), (0.7, 0.3)), (("b",), None)])
@pytest.mark.parametrize("merge,dedupe", [(True, True), (False, False)])
def test_fused_equals_members(toys, names, weights, merge, dedupe):
    """Grafo fusionado = media (plantilla) de los miembros sueltos, estados y salidas por miembro, bit a bit."""
    paths = [str(toys[n]) for n in names]
    fused = fuse_step_models(paths, weights=weights, member_outputs=True, merge_state_ops=merge, dedupe=dedupe)
    X = _rows()
    ref, finals = run_members(paths, X)
    got, members, state = run_fused(fused, X)
    assert np.array_equal(members, ref)
    assert np.array_equal(got, member_mean(ref, list(weights) if weights else None))
    for mine, theirs in zip(split_state(fused, state), finals):
        for a, b in zip(mine, theirs):
            assert np.array_equal(a, b.reshape(a.shape))
    meta = {p.key: p.value for p in fused.metadata_props}
    assert meta["ensemble_n"] == str(len(names)) and meta["competition"] == "wnn33" and meta["member_outputs"] == "true"
    assert [o.name for o in fused.graph.output] == ["prediction", "state_out", MEMBER_PREDICTIONS]


def test_merge_and_dedupe_remove_nodes(toys):
    """Los Split/Concat de estado se absorben y la normalización compartida se calcula una vez; sin cambiar valores."""
    paths = [str(toys["s"]), str(toys["t"])]
    plain = fuse_step_models(paths, merge_state_ops=False, dedupe=False)
    opt = fuse_step_models(paths)
    ops = lambda m, op: sum(n.op_type == op for n in m.graph.node)  # noqa: E731
    assert ops(opt, "Split") == 1 and ops(opt, "Concat") == 1 and ops(plain, "Split") == 3 and ops(plain, "Concat") == 3
    assert ops(opt, "Sub") == 1 and ops(opt, "Div") == 2 and ops(plain, "Sub") == 2  # Div: normalización compartida + media
    X = _rows(200)
    assert np.array_equal(run_fused(opt, X)[0], run_fused(plain, X)[0])


def test_int8_stays_int8_and_names_are_prefixed(toys):
    fused = fuse_step_models([str(toys["qa"]), str(toys["qb"])], dedupe=False)
    q_members = sum(sum(n.op_type == "MatMulInteger" for n in onnx.load(str(toys[k])).graph.node) for k in ("qa", "qb"))
    assert sum(n.op_type == "MatMulInteger" for n in fused.graph.node) == q_members > 0
    assert not any(n.op_type == "MatMul" for n in fused.graph.node)
    names = [i.name for i in fused.graph.initializer]
    assert len(names) == len(set(names))
    assert all(v.startswith(("m0_", "m1_", "fusion_")) or v in ("features", "state_in", "state_out", "prediction")
               for n in fused.graph.node for v in list(n.input) + list(n.output) if v)
    meta = {p.key: p.value for p in fused.metadata_props}
    assert meta["quantization"] == "int8"


def test_invalid_members_rejected(tmp_path, toys):
    m = onnx.load(str(toys["a"]))
    m.graph.output[1].type.tensor_type.shape.dim[1].dim_value = 9
    with pytest.raises(ValueError):
        fuse_step_models([m])
    m2 = onnx.load(str(toys["a"]))
    m2.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 111
    with pytest.raises(ValueError):
        fuse_step_models([m2, str(toys["b"])])


def test_template_runs_fused_graph_and_resets(tmp_path, toys):
    """La plantilla simple corre el grafo fusionado sin cambios (ruta rápida de un estado), igual a N sesiones, y resetea."""
    fused_path = tmp_path / "fused.onnx"
    fused_path.write_bytes(fuse_step_models([str(toys["a"]), str(toys["b"]), str(toys["s"])]).SerializeToString())
    fused = _load(SIMPLE, tmp_path / "f", [fused_path])
    sep = _load(SIMPLE, tmp_path / "s", [toys["a"], toys["b"], toys["s"]])
    assert fused._fast_single and len(fused.members) == 3 and not sep._fast_single
    XA, XB = _rows(400, 11), _rows(300, 12)
    a1, b1 = _stream(fused, 1, XA), _stream(fused, 2, XB)
    assert np.array_equal(a1, _stream(sep, 1, XA)) and np.array_equal(b1, _stream(sep, 2, XB))
    fresh = _load(SIMPLE, tmp_path / "f2", [fused_path])
    assert np.array_equal(b1, _stream(fresh, 2, XB))
    with pytest.raises(ValueError):
        fused.predict(SimpleNamespace(seq_ix=3, step_in_seq=5, need_prediction=True, state=XA[0]))


def test_member_output_only_in_corrector_template(tmp_path, toys):
    """La plantilla simple rechaza la salida extra; template_corrector la liga aparte y da la misma S que el grafo sin ella."""
    with_m, without = tmp_path / "m.onnx", tmp_path / "n.onnx"
    with_m.write_bytes(fuse_step_models([str(toys["a"]), str(toys["b"])], member_outputs=True).SerializeToString())
    without.write_bytes(fuse_step_models([str(toys["a"]), str(toys["b"])]).SerializeToString())
    with pytest.raises(ValueError):
        _load(SIMPLE, tmp_path / "x", [with_m])
    corr = _load(CORR, tmp_path / "c", [with_m])
    simple = _load(SIMPLE, tmp_path / "s", [without])
    X = _rows(300, 21)
    got, mem = _stream(corr, 5, X, members=True)
    assert np.array_equal(got, _stream(simple, 5, X))
    ref, _ = run_members([str(toys["a"]), str(toys["b"])], X)
    assert np.array_equal(mem, ref)


@pytest.fixture(scope="module")
def member_case(tmp_path_factory, toys):
    """Par de juguete fusionado con salidas por miembro, corrector por miembro ajustado en una secuencia real y evaluado en otra."""
    seqs = _read_sequences(2, n_steps=4000)
    base = tmp_path_factory.mktemp("c46_members")
    paths = [str(toys["a"]), str(toys["b"])]
    fused = base / "pair_mem.onnx"
    fused.write_bytes(fuse_step_models(paths, member_outputs=True).SerializeToString())
    plain = base / "pair.onnx"
    plain.write_bytes(fuse_step_models(paths).SerializeToString())

    def offline(X):
        ref, _ = run_members(paths, X)
        S = np.clip(member_mean(ref), -CLIP, CLIP)
        rows = np.arange(len(X))
        F = np.concatenate([batch_features(X, S), member_features(ref[:, 0], ref[:, 1], rows)], axis=1)
        return S, F

    _, fit_X, fit_Y = seqs[1]
    S_fit, F_fit = offline(fit_X)
    # Control positivo: el residuo objetivo mezcla el de siempre con D = S_a − S_b y D[t−64], así los árboles usan seguro las
    # columnas por miembro (con alumnos de juguete LightGBM podría ignorarlas y el test no probaría nada).
    y = np.clip(fit_Y[WARMUP:].astype(np.float64), -CLIP, CLIP)
    resid = [y[:, k] - y[:, k].mean() + 0.5 * F_fit[WARMUP:, N_FEATURES + 4 + k] + 0.3 * F_fit[WARMUP:, N_FEATURES + 8 + k]
             for k in range(2)]
    models = fit_corrector(F_fit[WARMUP:], S_fit[WARMUP:], fit_Y[WARMUP:], threads=2, rounds=40, residual=resid)
    gamma = 0.5
    tree = build_tree_onnx(models, gamma, n_features=N_FEATURES_MEMBERS)
    fast = base / "tree_fast.onnx"
    fast.write_bytes(build_fast_onnx(tables_from_tree_onnx(tree), n_features=N_FEATURES_MEMBERS).SerializeToString())
    return SimpleNamespace(base=base, fused=fused, plain=plain, fast=fast, models=models, gamma=gamma, seqs=seqs, offline=offline,
                           tree=tree)


def test_member_corrector_streaming_equals_offline(member_case):
    """Plantilla con corrector por miembro paso a paso = miembros offline + features batch (469) + LightGBM (< 2e-5)."""
    c = member_case
    used = {int(f) for f, t in zip(tables_from_tree_onnx(c.tree)["node_feat"].ravel(), tables_from_tree_onnx(c.tree)["node_thr"].ravel())
            if np.isfinite(t)}
    assert any(u >= N_FEATURES for u in used), "el control no se activa: ningún árbol usa columnas por miembro"
    model = _load(CORR, c.base / "sol", [c.fused], {"corrector/tree_fast.onnx": c.fast})
    assert model.corrector.members
    seq, X, _ = c.seqs[0]
    got = _stream(model, seq, X)
    S, F = c.offline(X)
    ref = predict_offline(c.models, F[WARMUP:], c.gamma, threads=1)
    assert np.abs(got - ref).max() < 2e-5
    assert np.abs(fast_predict(tables_from_tree_onnx(c.tree), F[WARMUP:]) - ref).max() < 2e-5
    # sin las columnas por miembro la salida cambia: el corrector sí las usa
    F0 = F.copy()
    F0[:, N_FEATURES:] = 0.0
    assert np.abs(predict_offline(c.models, F0[WARMUP:], c.gamma, threads=1) - ref).max() > 1e-4


def test_member_corrector_reset_causality_and_contract(member_case):
    c = member_case
    model = _load(CORR, c.base / "sol2", [c.fused], {"corrector/tree_fast.onnx": c.fast})
    (sa, XA, _), (sb, XB, _) = c.seqs
    XA, XB = XA[:1500], XB[:1500]
    _stream(model, sa, XA)
    b_after_a = _stream(model, sb, XB)
    fresh = _load(CORR, c.base / "sol3", [c.fused], {"corrector/tree_fast.onnx": c.fast})
    assert np.array_equal(b_after_a, _stream(fresh, sb, XB))
    # causalidad: perturbar filas futuras no cambia salidas pasadas
    Xp = XB.copy()
    Xp[1000:] += 3.0
    fresh2 = _load(CORR, c.base / "sol4", [c.fused], {"corrector/tree_fast.onnx": c.fast})
    assert np.array_equal(_stream(fresh2, sb, Xp)[:1000 - WARMUP], b_after_a[:1000 - WARMUP])
    # un corrector por miembro sin salidas por miembro en el grafo se rechaza
    with pytest.raises(ValueError):
        _load(CORR, c.base / "sol5", [c.plain], {"corrector/tree_fast.onnx": c.fast})


def test_member_corrector_long_sequence(member_case):
    """Secuencias de más de 20.000 pasos: las historias (x, S, D) crecen."""
    c = member_case
    model = _load(CORR, c.base / "sol6", [c.fused], {"corrector/tree_fast.onnx": c.fast})
    X = np.tile(c.seqs[0][1][:1000], (21, 1))[:20400]
    out = _stream(model, 9, X)
    assert out.shape == (20400 - WARMUP, 2) and model.corrector.hist_d.shape[0] >= 20400


@pytest.mark.skipif(not all(p.exists() for p in X_RUNS), reason="grafos e101 no disponibles")
def test_real_lstm_gru_pair_fused_exact(tmp_path):
    """Par LSTM→GRU int8 real: fusionado = sesiones sueltas (bit a bit) en filas reales; plantilla fusionada = plantilla con 2 sesiones."""
    fused = fuse_step_models([str(p) for p in X_RUNS], member_outputs=True)
    seq, X, _ = _read_sequences(1, n_steps=600)[0]
    ref, _ = run_members([str(p) for p in X_RUNS], X)
    got, mem, _ = run_fused(fused, X)
    assert np.array_equal(mem, ref) and np.array_equal(got, member_mean(ref))
    assert sum(n.op_type == "MatMulInteger" for n in fused.graph.node) == 10
    plain = tmp_path / "pair.onnx"
    plain.write_bytes(fuse_step_models([str(p) for p in X_RUNS]).SerializeToString())
    a = _stream(_load(SIMPLE, tmp_path / "f", [plain]), seq, X)
    b = _stream(_load(SIMPLE, tmp_path / "s", X_RUNS), seq, X)
    assert np.array_equal(a, b)


@pytest.mark.skipif(not (GRU_FINAL_PAIR.exists() and all((r / "model.pt").exists() for r in GRU_FINAL_RUNS)),
                    reason="par final o checkpoints no disponibles")
def test_split_pair_member_heads_keep_prediction():
    """Par split limpio con cabezas por miembro: prediction y estado idénticos; media de miembros ≈ prediction (ruido int8)."""
    torch = pytest.importorskip("torch")  # noqa: F841
    from alfa_connectome.fusion import _session
    from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, load_checkpoint

    hw = [ExplicitWNN33GRUForecaster.from_native(load_checkpoint(r / "model.pt").eval()).head for r in GRU_FINAL_RUNS]
    pair = onnx.load(str(GRU_FINAL_PAIR))
    new = add_split_member_heads(pair, [h.weight.detach().numpy() for h in hw], [h.bias.detach().numpy() for h in hw])
    with pytest.raises(ValueError):  # cabezas cruzadas: la verificación contra el grafo se activa
        add_split_member_heads(pair, [h.weight.detach().numpy() for h in hw[::-1]], [h.bias.detach().numpy() for h in hw[::-1]])
    _, X, _ = _read_sequences(1, n_steps=400)[0]
    s0, s1 = _session(pair), _session(new)
    h0 = h1 = np.zeros((2, 2, 256), np.float32)
    for t in range(len(X)):
        p0, h0 = s0.run(None, {"features": X[t:t + 1], "h0": h0})
        p1, h1, m = s1.run(None, {"features": X[t:t + 1], "h0": h1})
        assert np.array_equal(p0, p1) and np.array_equal(h0, h1)
        assert np.abs(m[0].mean(axis=0) - p1[0]).max() < 0.02


@pytest.mark.skipif(not (PKG_MEM / "weights").exists(), reason="paquete corrmem no disponible (no se versiona)")
def test_corrmem_package_matches_offline():
    """Paquete C.1 real: streaming = grafo del par (salidas por miembro) + features batch (469) + tree_fast offline; la S del par es la
    del envío (grafo split original)."""
    import onnxruntime as ort

    spec = importlib.util.spec_from_file_location("sol_c46_pkg", PKG_MEM / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.PredictionModel()
    assert model.corrector.members and model.member_predictions.shape == (2, 2)
    seq, X, _ = _read_sequences(1, n_steps=1500)[0]
    got = _stream(model, seq, X)
    weights = sorted((PKG_MEM / "weights").glob("*.onnx"))
    sess = ort.InferenceSession(str(weights[0]), providers=["CPUExecutionProvider"])
    h = np.zeros((2, 2, 256), np.float32)
    S, M = np.empty((len(X), 2), np.float32), np.empty((len(X), 2, 2), np.float32)
    for t in range(len(X)):
        p, h, m = sess.run(None, {"features": X[t:t + 1], "h0": h})
        S[t], M[t] = p[0], m[0]
    S = np.clip(S, -CLIP, CLIP)
    F = np.concatenate([batch_features(X, S), member_features(M[:, 0], M[:, 1], np.arange(len(X)))], axis=1)[WARMUP:]
    fast = ort.InferenceSession(str(PKG_MEM / "corrector/tree_fast.onnx"), providers=["CPUExecutionProvider"])
    ref = np.concatenate([fast.run(["prediction"], {"features": F[i:i + 1]})[0] for i in range(len(F))])
    assert np.abs(got - ref).max() < 1e-5
