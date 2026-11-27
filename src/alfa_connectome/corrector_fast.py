"""Constructor 45: evaluación SIN RAMAS del corrector de árboles (profundidad ≤ 3).

Cada árbol se completa a un árbol PERFECTO de profundidad 3 en orden de heap (ranuras 0..6; hijos de ``i``: ``2i+1`` a la izquierda,
``2i+2`` a la derecha; hojas 0..7 de izquierda a derecha). Una hoja temprana se reemplaza por nodos ficticios con umbral +inf (el
bit siempre es 0, se va a la izquierda) y su valor se repite en todas las hojas de su subárbol. Por árbol hay 8 comparaciones: una
de relleno (umbral +inf, siempre falsa) seguida de las 7 ranuras. El bit de una ranura es ``x[f] > umbral`` (en LightGBM
``x <= umbral`` va a la izquierda; el umbral ya viene redondeado hacia abajo a float32 desde ``build_tree_onnx``).

Evaluación de una fila: un único Gather de las T·8 features de los nodos + Greater contra los umbrales; ``np.packbits``
(big-endian) convierte los 8 bits de cada árbol en un código 0..127; una tabla GLOBAL ``LEAF_OF_CODE`` (128 entradas, igual para
todos los árboles porque son perfectos) da la hoja 0..7 y ``leaves`` (T, 8), ya multiplicadas por γ, dan el valor. No hay ramas
impredecibles y las tablas son chicas (T·8 floats), lo que importa porque comparten caché con el grafo del alumno.
Los árboles se ordenan por target (T/2 por target, rellenando con árboles nulos si hiciera falta).

El artefacto desplegable es un ONNX estándar (opset 17, sin ``ai.onnx.ml``) que implementa la misma evaluación y expone las tablas
como salidas ``Identity``: el runtime numpy de ``solution.py`` las lee con una sola corrida de ORT al construir el modelo.

Constructor 48: profundidad D > 3. Cada árbol se completa a un árbol perfecto de profundidad D (2^D − 1 ranuras en orden de heap +
1 de relleno = 2^D comparaciones; 2^D hojas). Los 3 primeros niveles se resuelven igual que antes (el primer byte de ``packbits`` de
cada árbol es [relleno, ranuras 0..6] → ``LEAF_OF_CODE`` da el nodo 0..7 del nivel 3) y cada nivel siguiente l con una lectura del bit
de la ranura 2^l − 1 + nodo (nodo ← 2·nodo + bit). El ONNX de referencia recorre los D niveles así (Gather por nivel) y declara
``slots = leaves = 2^D`` y ``depth = D`` en su metadata; con D = 3 el grafo y la metadata son los de siempre.
"""
from __future__ import annotations

import json

import numpy as np

from alfa_connectome.corrector import CLIP, N_FEATURES

FAST_SLOTS = 8  # 1 relleno + 7 ranuras
FAST_LEAVES = 8
TABLE_OUTPUTS = ("node_feat", "node_thr", "leaves", "affine_a", "affine_b")


def leaf_of_code() -> np.ndarray:
    """Hoja (0..7) de un árbol perfecto de profundidad 3 para cada código de 7 bits (bit de la ranura s = bit 6 − s del código)."""
    out = np.empty(128, np.int64)
    for code in range(128):
        slot, leaf = 0, 0
        for _ in range(3):
            bit = (code >> (6 - slot)) & 1
            leaf = 2 * leaf + bit
            slot = 2 * slot + 1 + bit
        out[code] = leaf
    return out


LEAF_OF_CODE = leaf_of_code()


def _ensemble_attrs(model) -> dict:
    from onnx import helper

    node = [n for n in model.graph.node if n.op_type == "TreeEnsembleRegressor"]
    if len(node) != 1:
        raise ValueError("se esperaba un único TreeEnsembleRegressor")
    return {a.name: helper.get_attribute_value(a) for a in node[0].attribute}


def _tree_depths(attrs, modes, index) -> dict:
    """Profundidad (cantidad de niveles de ramas) de cada árbol del ensamble."""
    out = {}
    for tid, idx in index.items():
        def rec(nid):
            i = idx[nid]
            if modes[i] == "LEAF":
                return 0
            return 1 + max(rec(int(attrs["nodes_truenodeids"][i])), rec(int(attrs["nodes_falsenodeids"][i])))

        out[tid] = rec(0)
    return out


def tables_from_tree_onnx(model, depth: int | None = None) -> dict:
    """Convierte el ONNX de ``build_tree_onnx`` (umbrales floor32, hojas × γ, ``base_values`` = a) en tablas sin ramas.

    Devuelve ``node_feat`` (T, 2^D) int64, ``node_thr`` (T, 2^D) float32, ``leaves`` (T, 2^D) float32, ``a`` (2,) y ``b`` (2,); los
    T/2 primeros árboles son del target 0. D = ``depth`` o, por omisión, max(3, profundidad máxima de los árboles) (así los ensambles
    de profundidad ≤ 3 dan las tablas (T, 8) de siempre). Es exacto respecto del grafo original salvo el orden de la suma en float.
    """
    attrs = _ensemble_attrs(model)
    meta = {p.key: p.value for p in model.metadata_props}
    a = np.asarray(attrs["base_values"], np.float64)
    b = np.asarray(json.loads(meta["affine_b"]), np.float64)
    modes = [m.decode() if isinstance(m, bytes) else m for m in attrs["nodes_modes"]]
    index: dict[int, dict[int, int]] = {}
    for i, tid in enumerate(attrs["nodes_treeids"]):
        index.setdefault(int(tid), {})[int(attrs["nodes_nodeids"][i])] = i
    leaf_value: dict[tuple[int, int], float] = {}
    tree_target: dict[int, int] = {}
    for tid, nid, tgt, w in zip(attrs["target_treeids"], attrs["target_nodeids"], attrs["target_ids"], attrs["target_weights"]):
        key = (int(tid), int(nid))
        leaf_value[key] = leaf_value.get(key, 0.0) + float(w)
        if tree_target.setdefault(int(tid), int(tgt)) != int(tgt):
            raise ValueError("un árbol con hojas de dos targets no está soportado")
    max_depth = max(_tree_depths(attrs, modes, index).values(), default=0)
    D = max(3, max_depth) if depth is None else int(depth)
    if D < max_depth or D < 3:
        raise ValueError(f"depth = {D} no alcanza para árboles de profundidad {max_depth} (mínimo 3)")
    n_slots = 2 ** D
    inner = n_slots - 1
    per_target: list[list] = [[], []]
    for tid in sorted(index):
        idx = index[tid]
        feat = np.zeros(n_slots, np.int64)
        thr = np.full(n_slots, np.inf, np.float32)
        leaves = np.zeros(n_slots, np.float64)

        def place(nid, slot, depth):
            i = idx[nid]
            if modes[i] == "LEAF":
                # hoja a profundidad d: ocupa las 2^(D−d) hojas de su subárbol (las ranuras debajo quedan con umbral +inf)
                first = slot
                for _ in range(D - depth):
                    first = 2 * first + 1
                leaf0 = first - inner
                leaves[leaf0:leaf0 + 2 ** (D - depth)] = leaf_value.get((tid, nid), 0.0)
                return
            if modes[i] != "BRANCH_LEQ":
                raise ValueError(f"modo no soportado: {modes[i]}")
            if depth >= D:
                raise ValueError(f"profundidad > {D}")
            feat[1 + slot] = int(attrs["nodes_featureids"][i])
            thr[1 + slot] = np.float32(attrs["nodes_values"][i])
            place(int(attrs["nodes_truenodeids"][i]), 2 * slot + 1, depth + 1)  # x <= thr → izquierda (bit 0)
            place(int(attrs["nodes_falsenodeids"][i]), 2 * slot + 2, depth + 1)  # x > thr → derecha (bit 1)

        place(0, 0, 0)
        per_target[tree_target.get(tid, 0)].append((feat, thr, leaves))
    n = max(len(per_target[0]), len(per_target[1]))
    null = (np.zeros(n_slots, np.int64), np.full(n_slots, np.inf, np.float32), np.zeros(n_slots))
    rows = [t for k in range(2) for t in per_target[k] + [null] * (n - len(per_target[k]))]
    return {
        "node_feat": np.stack([r[0] for r in rows]),
        "node_thr": np.stack([r[1] for r in rows]).astype(np.float32),
        "leaves": np.stack([r[2] for r in rows]).astype(np.float32),
        "a": a,
        "b": b,
    }


def tables_from_models(models, gamma: float, n_features: int = N_FEATURES, depth: int | None = None) -> dict:
    """Tablas a partir de ``[(a, b, booster)]``, pasando por ``build_tree_onnx`` (mismos umbrales floor32 que el grafo de referencia)."""
    from alfa_connectome.corrector import build_tree_onnx

    return tables_from_tree_onnx(build_tree_onnx(models, gamma, n_features=n_features), depth=depth)


def table_depth(tables: dict) -> int:
    """D de unas tablas (``node_feat`` (T, 2^D))."""
    n_slots = int(tables["node_feat"].shape[1])
    D = n_slots.bit_length() - 1
    if n_slots != 2 ** D or D < 3:
        raise ValueError(f"tablas con {n_slots} ranuras por árbol (se esperaba 2^D, D ≥ 3)")
    return D


def fast_predict(tables: dict, F: np.ndarray) -> np.ndarray:
    """Evaluación batch sin ramas: ``clip(a + b·S + Σ hojas, ±2)`` para ``F`` (n, 459) float32."""
    F = np.asarray(F, np.float32)
    T = tables["node_feat"].shape[0]
    D = table_depth(tables)
    n_slots = 2 ** D
    bits = (F[:, tables["node_feat"].ravel()] > tables["node_thr"].ravel()).reshape(len(F), T, n_slots)
    codes = np.packbits(bits[..., :FAST_SLOTS], axis=2)[..., 0]
    node = LEAF_OF_CODE[codes]  # nodo del nivel 3 (= hoja si D = 3)
    for level in range(3, D):
        node = 2 * node + np.take_along_axis(bits, (2 ** level + node)[..., None], axis=2)[..., 0]
    leaf = tables["leaves"][np.arange(T), node]
    r = leaf.reshape(len(F), 2, T // 2).sum(axis=2, dtype=np.float32)
    out = r + tables["a"].astype(np.float32) + tables["b"].astype(np.float32) * F[:, 0:2]
    return np.clip(out, -CLIP, CLIP)


def build_fast_onnx(tables: dict, metadata: dict | None = None, expose_tables: bool = True, n_features: int = N_FEATURES):
    """ONNX estándar con la evaluación sin ramas: entrada ``features`` (1, n_features) → ``prediction`` (1, 2) (459 o 469 con las
    columnas por miembro del constructor 46).

    Con ``expose_tables`` agrega como salidas (``Identity`` de sus initializers) ``node_feat`` (T·8,) int64, ``node_thr`` (T·8,),
    ``leaves`` (T·8,), ``affine_a`` (1, 2) y ``affine_b`` (1, 2).
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    T = int(tables["node_feat"].shape[0])
    D = table_depth(tables)
    n_slots = 2 ** D
    nf = tables["node_feat"].reshape(-1).astype(np.int64)
    thr = tables["node_thr"].reshape(-1).astype(np.float32)
    leaves = tables["leaves"].reshape(-1).astype(np.float32)
    a = np.asarray(tables["a"], np.float32).reshape(1, 2)
    b = np.asarray(tables["b"], np.float32).reshape(1, 2)
    pow2 = (2.0 ** np.arange(FAST_SLOTS - 1, -1, -1)).astype(np.float32).reshape(FAST_SLOTS, 1)  # sólo D = 3
    inits = [
        numpy_helper.from_array(nf, "node_feat_init"),
        numpy_helper.from_array(thr, "node_thr_init"),
        numpy_helper.from_array(leaves, "leaves_init"),
        numpy_helper.from_array(a, "a_init"),
        numpy_helper.from_array(b, "b_init"),
        numpy_helper.from_array(pow2, "pow2"),
        numpy_helper.from_array(LEAF_OF_CODE.astype(np.int64), "leaf_of_code"),
        numpy_helper.from_array((np.arange(T) * n_slots).astype(np.int64), "offsets"),
        numpy_helper.from_array(np.asarray([-1], np.int64), "flat_shape"),
        numpy_helper.from_array(np.asarray([T, FAST_SLOTS], np.int64), "tree_shape"),
        numpy_helper.from_array(np.asarray([1, 2, T // 2], np.int64), "sum_shape"),
        numpy_helper.from_array(np.asarray([2], np.int64), "sum_axis"),
        numpy_helper.from_array(np.asarray([0], np.int64), "s_start"),
        numpy_helper.from_array(np.asarray([2], np.int64), "s_end"),
        numpy_helper.from_array(np.asarray([1], np.int64), "s_axis"),
        numpy_helper.from_array(np.asarray(-CLIP, np.float32), "clip_lo"),
        numpy_helper.from_array(np.asarray(CLIP, np.float32), "clip_hi"),
    ]
    if D == 3:
        tree_nodes = [
            helper.make_node("Reshape", ["features", "flat_shape"], ["fflat"]),
            helper.make_node("Gather", ["fflat", "node_feat_init"], ["vals"], axis=0),
            helper.make_node("Greater", ["vals", "node_thr_init"], ["bits_b"]),
            helper.make_node("Cast", ["bits_b"], ["bits_f"], to=TensorProto.FLOAT),
            helper.make_node("Reshape", ["bits_f", "tree_shape"], ["bits_t"]),
            helper.make_node("MatMul", ["bits_t", "pow2"], ["code_f"]),
            helper.make_node("Cast", ["code_f"], ["code_i"], to=TensorProto.INT64),
            helper.make_node("Reshape", ["code_i", "flat_shape"], ["code_flat"]),
            helper.make_node("Gather", ["leaf_of_code", "code_flat"], ["leaf_i"], axis=0),
            helper.make_node("Add", ["leaf_i", "offsets"], ["lidx"]),
        ]
    else:
        # Recorrido por niveles: el bit de la ranura 2^l − 1 + nodo del árbol t está en la posición t·2^D + 2^l + nodo.
        inits = [i for i in inits if i.name not in ("pow2", "leaf_of_code", "tree_shape")]
        inits.append(numpy_helper.from_array(np.zeros(T, np.int64), "node_0"))
        inits.append(numpy_helper.from_array(np.asarray(2, np.int64), "two"))
        tree_nodes = [
            helper.make_node("Reshape", ["features", "flat_shape"], ["fflat"]),
            helper.make_node("Gather", ["fflat", "node_feat_init"], ["vals"], axis=0),
            helper.make_node("Greater", ["vals", "node_thr_init"], ["bits_b"]),
            helper.make_node("Cast", ["bits_b"], ["bits_i"], to=TensorProto.INT64),
        ]
        for level in range(D):
            inits.append(numpy_helper.from_array((np.arange(T) * n_slots + 2 ** level).astype(np.int64), f"bit_base_{level}"))
            tree_nodes += [
                helper.make_node("Add", [f"bit_base_{level}", f"node_{level}"], [f"bidx_{level}"]),
                helper.make_node("Gather", ["bits_i", f"bidx_{level}"], [f"bit_{level}"], axis=0),
                helper.make_node("Mul", [f"node_{level}", "two"], [f"node2_{level}"]),
                helper.make_node("Add", [f"node2_{level}", f"bit_{level}"], [f"node_{level + 1}"]),
            ]
        tree_nodes.append(helper.make_node("Add", [f"node_{D}", "offsets"], ["lidx"]))
    nodes = tree_nodes + [
        helper.make_node("Gather", ["leaves_init", "lidx"], ["leaf"], axis=0),
        helper.make_node("Reshape", ["leaf", "sum_shape"], ["leaf3"]),
        helper.make_node("ReduceSum", ["leaf3", "sum_axis"], ["r"], keepdims=0),
        helper.make_node("Slice", ["features", "s_start", "s_end", "s_axis"], ["s"]),
        helper.make_node("Mul", ["s", "b_init"], ["bs"]),
        helper.make_node("Add", ["r", "a_init"], ["ra"]),
        helper.make_node("Add", ["ra", "bs"], ["raw"]),
        helper.make_node("Clip", ["raw", "clip_lo", "clip_hi"], ["prediction"]),
    ]
    outputs = [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 2])]
    if expose_tables:
        for name, init, dtype, size in (("node_feat", "node_feat_init", TensorProto.INT64, [T * n_slots]),
                                        ("node_thr", "node_thr_init", TensorProto.FLOAT, [T * n_slots]),
                                        ("leaves", "leaves_init", TensorProto.FLOAT, [T * n_slots]),
                                        ("affine_a", "a_init", TensorProto.FLOAT, [1, 2]),
                                        ("affine_b", "b_init", TensorProto.FLOAT, [1, 2])):
            nodes.append(helper.make_node("Identity", [init], [name]))
            outputs.append(helper.make_tensor_value_info(name, dtype, size))
    graph = helper.make_graph(
        nodes, "tree_corrector_fast",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, n_features])], outputs, initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    meta = {
        "competition": "wnn33", "metric_specification": "global_wp", "architecture": "wnn33_tree_corrector_fast",
        "n_features": str(n_features), "n_trees": str(T), "slots": str(n_slots), "leaves": str(n_slots),
        "affine_a": json.dumps([float(v) for v in a.ravel()]), "affine_b": json.dumps([float(v) for v in b.ravel()]),
        "development": "false",
    }
    if D != 3:
        meta["depth"] = str(D)
    meta.update({k: str(v) for k, v in (metadata or {}).items()})
    for key, value in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = key, value
    onnx.checker.check_model(model)
    return model
