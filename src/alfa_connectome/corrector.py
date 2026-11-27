"""Corrector de árboles sobre el residuo del alumno (constructor 24 → constructor 42).

Features causales (459 por fila, mismo orden que ``corrector_cv.py`` del 18-sep):

- ``S`` (2), ``S − S[t−1]``, ``S − S[t−8]``, ``S − S[t−64]``, EMA(0,98) de ``S``  → 10
- ``x`` (112), ``x[t−8]``, ``x[t−64]``, ``x[t−256]``                              → 448
- ``t / 20000``                                                                  → 1

Los rezagos se rellenan con la PRIMERA fila de la secuencia (``lag(a, k)[t] = a[max(t − k, 0)]``). La EMA arranca en 0.
Modelo: por target, LightGBM de 200 árboles (profundidad 3) sobre el residuo ``y − (a + b·S)`` con pesos ``|y|`` (y recortado a ±2).
Despliegue: ``a + b·S + γ·r̂``. Este módulo tiene (1) la versión batch de las features, (2) el ajuste y (3) la exportación del par de
boosters a un único ONNX estándar ``ai.onnx.ml.TreeEnsembleRegressor`` que calcula ``clip(a + b·S + γ·r̂, ±2)`` a partir de la fila de
459 features (el runtime del envío sólo necesita onnxruntime).

Constructor 46: variante "por miembro" (469 features) = las 459 anteriores + 10 columnas de las salidas de los dos miembros del par
(``S_a``, ``S_b``, ``D = S_a − S_b``, ``D[t−8]``, ``D[t−64]``; cada salida recortada a ±2 y rezagos con relleno de la primera
fila), en ese orden al final (``member_features``). ``build_tree_onnx`` acepta ``n_features``.
"""
from __future__ import annotations

import json

import numpy as np

N_X = 112
N_FEATURES = 10 + 4 * N_X + 1  # 459
N_MEMBER_FEATURES = 10  # S_a (2), S_b (2), D (2), D[t−8] (2), D[t−64] (2)
N_FEATURES_MEMBERS = N_FEATURES + N_MEMBER_FEATURES  # 469
D_LAGS = (8, 64)
S_LAGS = (1, 8, 64)
X_LAGS = (8, 64, 256)
EMA_DECAY = 0.98
EMA_GAIN = 0.02
POS_SCALE = 20000
CLIP = 2.0
LGB_PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=8, max_depth=3, min_data_in_leaf=500,
    feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, verbose=-1, seed=0,
    deterministic=True, force_col_wise=True,
)
N_ROUNDS = 200


def lag_index(t: np.ndarray, k: int) -> np.ndarray:
    return np.maximum(t - k, 0)


def ema_series(S: np.ndarray) -> np.ndarray:
    """EMA causal de ``S`` (T, 2) en float32, misma aritmética que el paso a paso."""
    out = np.empty_like(S, dtype=np.float32)
    acc = np.zeros(S.shape[1], np.float32)
    for t in range(S.shape[0]):
        acc = EMA_DECAY * acc + EMA_GAIN * S[t]
        out[t] = acc
    return out


def s_features(S: np.ndarray, rows: np.ndarray, ema: np.ndarray | None = None) -> np.ndarray:
    """Las 10 columnas derivadas de ``S`` (T, 2) en las filas ``rows``."""
    S = np.asarray(S, np.float32)
    if ema is None:
        ema = ema_series(S)
    out = np.empty((len(rows), 10), np.float32)
    out[:, 0:2] = S[rows]
    for j, k in enumerate(S_LAGS):
        out[:, 2 + 2 * j:4 + 2 * j] = S[rows] - S[lag_index(rows, k)]
    out[:, 8:10] = ema[rows]
    return out


def x_features(X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Las 449 columnas derivadas de ``x`` (T, 112) y de la posición, en las filas ``rows``."""
    X = np.asarray(X, np.float32)
    out = np.empty((len(rows), N_FEATURES - 10), np.float32)
    out[:, 0:N_X] = X[rows]
    for j, k in enumerate(X_LAGS):
        out[:, N_X * (j + 1):N_X * (j + 2)] = X[lag_index(rows, k)]
    out[:, -1] = (rows / POS_SCALE).astype(np.float32)
    return out


def member_features(Ma: np.ndarray, Mb: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Las 10 columnas por miembro en ``rows``: ``S_a``, ``S_b`` (salidas crudas de cada miembro (T, 2), recortadas a ±2 en float32),
    ``D = S_a − S_b``, ``D[t−8]`` y ``D[t−64]`` (relleno de la primera fila)."""
    Ma = np.clip(np.asarray(Ma, np.float32), -CLIP, CLIP)
    Mb = np.clip(np.asarray(Mb, np.float32), -CLIP, CLIP)
    D = Ma - Mb
    rows = np.asarray(rows, np.int64)
    out = np.empty((len(rows), N_MEMBER_FEATURES), np.float32)
    out[:, 0:2] = Ma[rows]
    out[:, 2:4] = Mb[rows]
    out[:, 4:6] = D[rows]
    for j, k in enumerate(D_LAGS):
        out[:, 6 + 2 * j:8 + 2 * j] = D[lag_index(rows, k)]
    return out


def batch_features(X: np.ndarray, S: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Features (len(rows), 459) de UNA secuencia; ``rows=None`` = todas las filas."""
    if rows is None:
        rows = np.arange(X.shape[0])
    rows = np.asarray(rows, np.int64)
    return np.concatenate([s_features(S, rows), x_features(X, rows)], axis=1)


def fit_affine(S: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mínimos cuadrados ponderados por ``|y|`` (y recortado) de ``y ≈ a + b·S`` para un target."""
    y = np.clip(np.asarray(y, np.float64), -CLIP, CLIP)
    w = np.sqrt(np.abs(y))
    A = np.column_stack([np.ones(len(S)), np.asarray(S, np.float64)])
    a, b = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    return float(a), float(b)


def fit_corrector(F: np.ndarray, S: np.ndarray, Y: np.ndarray, threads: int = 4, rounds: int = N_ROUNDS, residual=None):
    """Ajusta por target (afín + LightGBM sobre el residuo). ``residual`` permite pasar residuos alternativos (control permutado).
    Devuelve ``[(a, b, booster), (a, b, booster)]``."""
    import lightgbm as lgb

    out = []
    ds = None
    for k in range(2):
        y = np.clip(Y[:, k].astype(np.float64), -CLIP, CLIP)
        a, b = fit_affine(S[:, k], y)
        r = y - (a + b * S[:, k].astype(np.float64)) if residual is None else residual[k]
        w = np.abs(y)
        if ds is None:
            ds = lgb.Dataset(F, label=r, weight=w, free_raw_data=False, params={"verbose": -1, "max_bin": 255})
        else:
            ds.set_label(r)
            ds.set_weight(w)
        booster = lgb.train({**LGB_PARAMS, "num_threads": threads}, ds, num_boost_round=rounds)
        out.append((a, b, booster))
    return out


def predict_offline(models, F: np.ndarray, gamma: float, threads: int = 4) -> np.ndarray:
    """Referencia batch del despliegue: ``clip(a + b·S + γ·r̂, ±2)`` con LightGBM (S = columnas 0–1 de F)."""
    out = np.empty((len(F), 2), np.float64)
    for k, (a, b, booster) in enumerate(models):
        out[:, k] = a + b * F[:, k].astype(np.float64) + gamma * booster.predict(F, num_threads=threads)
    return np.clip(out, -CLIP, CLIP)


def _floor_f32(v: float) -> np.float32:
    """Mayor float32 ≤ v: con x float32, ``x <= v`` ⇔ ``x <= floor32(v)`` (LightGBM compara en double)."""
    f = np.float32(v)
    if float(f) > v:
        f = np.nextafter(f, np.float32(-np.inf))
    return f


def _tree_nodes(structure: dict):
    """Recorre un árbol del dump de LightGBM. Devuelve lista de nodos (id, feature, thr, true_id, false_id, leaf_value|None)."""
    nodes = []

    def rec(node):
        i = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[i] = (i, 0, 0.0, 0, 0, float(node["leaf_value"]))
            return i
        if node.get("decision_type", "<=") != "<=":
            raise ValueError(f"decision_type no soportado: {node.get('decision_type')}")
        if node.get("missing_type", "None") not in ("None", None):
            # Sin NaN en las features (x finitas, S finita); igual se exige para que el grafo sea exacto.
            raise ValueError(f"missing_type no soportado: {node.get('missing_type')}")
        left = rec(node["left_child"])
        right = rec(node["right_child"])
        nodes[i] = (i, int(node["split_feature"]), float(node["threshold"]), left, right, None)
        return i

    rec(structure)
    return nodes


def build_tree_onnx(models, gamma: float, metadata: dict | None = None, n_features: int = N_FEATURES):
    """ONNX con entrada ``features`` (1, n_features) y salida ``prediction`` (1, 2) = ``clip(a + b·S + γ·r̂, ±2)``.

    Un único ``TreeEnsembleRegressor`` (n_targets = 2, árboles del target k con ``target_ids = k``, hojas escaladas por γ,
    ``base_values = a``), más ``Slice`` de S, ``Mul`` por b, ``Add`` y ``Clip``. Umbrales redondeados hacia abajo a float32.
    """
    import onnx
    from onnx import TensorProto, helper

    attrs = {k: [] for k in ("nodes_treeids", "nodes_nodeids", "nodes_featureids", "nodes_modes", "nodes_values",
                             "nodes_truenodeids", "nodes_falsenodeids", "nodes_missing_value_tracks_true",
                             "target_treeids", "target_nodeids", "target_ids", "target_weights")}
    tree_id = 0
    for k, (_a, _b, booster) in enumerate(models):
        for tree in booster.dump_model()["tree_info"]:
            for (nid, feat, thr, t_id, f_id, leaf) in _tree_nodes(tree["tree_structure"]):
                attrs["nodes_treeids"].append(tree_id)
                attrs["nodes_nodeids"].append(nid)
                attrs["nodes_missing_value_tracks_true"].append(0)
                if leaf is None:
                    attrs["nodes_featureids"].append(feat)
                    attrs["nodes_modes"].append("BRANCH_LEQ")
                    attrs["nodes_values"].append(float(_floor_f32(thr)))
                    attrs["nodes_truenodeids"].append(t_id)
                    attrs["nodes_falsenodeids"].append(f_id)
                else:
                    attrs["nodes_featureids"].append(0)
                    attrs["nodes_modes"].append("LEAF")
                    attrs["nodes_values"].append(0.0)
                    attrs["nodes_truenodeids"].append(0)
                    attrs["nodes_falsenodeids"].append(0)
                    attrs["target_treeids"].append(tree_id)
                    attrs["target_nodeids"].append(nid)
                    attrs["target_ids"].append(k)
                    attrs["target_weights"].append(float(gamma * leaf))
            tree_id += 1
    a_vec = [float(m[0]) for m in models]
    b_vec = np.asarray([[m[1] for m in models]], np.float32)
    trees = helper.make_node(
        "TreeEnsembleRegressor", ["features"], ["r"], domain="ai.onnx.ml", n_targets=2,
        aggregate_function="SUM", post_transform="NONE", base_values=a_vec, **attrs,
    )
    inits = [
        helper.make_tensor("s_start", TensorProto.INT64, [1], [0]),
        helper.make_tensor("s_end", TensorProto.INT64, [1], [2]),
        helper.make_tensor("s_axis", TensorProto.INT64, [1], [1]),
        helper.make_tensor("b_vec", TensorProto.FLOAT, [1, 2], b_vec.ravel().tolist()),
        helper.make_tensor("clip_lo", TensorProto.FLOAT, [], [-CLIP]),
        helper.make_tensor("clip_hi", TensorProto.FLOAT, [], [CLIP]),
    ]
    nodes = [
        trees,
        helper.make_node("Slice", ["features", "s_start", "s_end", "s_axis"], ["s"]),
        helper.make_node("Mul", ["s", "b_vec"], ["bs"]),
        helper.make_node("Add", ["r", "bs"], ["raw"]),
        helper.make_node("Clip", ["raw", "clip_lo", "clip_hi"], ["prediction"]),
    ]
    graph = helper.make_graph(
        nodes, "tree_corrector",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, n_features])],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 2])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 1)])
    model.ir_version = 8
    meta = {
        "competition": "wnn33", "metric_specification": "global_wp", "architecture": "wnn33_tree_corrector",
        "n_features": str(n_features), "gamma": repr(float(gamma)), "affine_a": json.dumps(a_vec),
        "affine_b": json.dumps([float(v) for v in b_vec.ravel()]), "n_trees": str(tree_id), "development": "false",
    }
    meta.update({k: str(v) for k, v in (metadata or {}).items()})
    for key, value in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = key, value
    onnx.checker.check_model(model)
    return model
