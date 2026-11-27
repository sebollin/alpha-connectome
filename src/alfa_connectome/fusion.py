"""Constructor 46: fusión genérica de N grafos ONNX *step* con estado en UN solo grafo.

Contrato de cada miembro (el de despliegue WNN33): primera entrada ``features`` (1, 112) float32, una o más entradas de estado
de forma fija, primera salida ``prediction`` (1, 2) y, a continuación, las salidas de estado pareadas en orden con las entradas.
Sirve para cualquier arquitectura (GRU explícita con ``h0_0``/``h0_1``, híbrido ``wnn33_hybrid`` con ``state_in`` (1, S), split, …).

Grafo fusionado:

- entradas ``features`` (1, 112), compartida, y ``state_in`` (1, ΣS): la concatenación de TODOS los estados de todos los miembros,
  aplanados, en orden de miembro y de entrada (el layout exacto queda en la metadata ``fusion_state_layout``);
- salidas ``prediction`` (1, 2) = media (o media ponderada) de las predicciones de los miembros, ``state_out`` (1, ΣS) con el mismo
  layout y, opcionalmente, ``member_predictions`` (1, N, 2) como ÚLTIMA salida (sólo para la variante con corrector por miembro:
  la plantilla simple exige estados pareados y no la tolera).

La media sin pesos es ``(((p_0 + p_1) + …) + p_{N−1}) / N`` en float32: la misma aritmética que la plantilla con N sesiones
(``accumulated += p_i``; ``accumulated /= N``). Con pesos es ``Σ w_i·p_i`` (Mul + Add, en orden).

Cada nodo, valor e initializer de un miembro recibe el prefijo ``m{i}_``, así que no hay colisiones; los nodos y los initializers
se copian tal cual, por lo que un grafo int8 (DynamicQuantizeLinear + MatMulInteger) sigue siendo int8 y cada miembro calcula
exactamente las mismas operaciones que su grafo suelto. Optimizaciones exactas (no cambian ningún valor):

- ``merge_state_ops``: si el estado de un miembro sólo alimenta un ``Split`` en el eje 1, ese Split se absorbe en el Split global
  de ``state_in``; si su estado de salida sale de un ``Concat`` en el eje 1 que nadie más consume, sus partes van directo al
  Concat global de ``state_out``. Ahorra dos nodos por miembro.
- ``dedupe``: initializers idénticos (mismo tipo, forma y bytes) se unifican y los nodos puros idénticos (mismo op, mismas entradas y
  atributos) se eliminan (CSE). Por ejemplo, la normalización de ``features`` y su cuantización dinámica se calculan una sola vez
  si los miembros comparten ``input_center``/``input_scale``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FEATURES = "features"
STATE_IN = "state_in"
STATE_OUT = "state_out"
PREDICTION = "prediction"
MEMBER_PREDICTIONS = "member_predictions"
N_FEATURES = 112
N_OUTPUTS = 2
ARCHITECTURE = "wnn33_fused_step_ensemble"
_IMPURE_PREFIXES = ("Random", "Multinomial", "Bernoulli", "Dropout")


@dataclass
class _Member:
    index: int
    model: object
    feature_name: str
    prediction_name: str
    state_inputs: list = field(default_factory=list)  # [(name, shape)]
    state_outputs: list = field(default_factory=list)  # [(name, shape)]
    label: str = ""
    sha256: str = ""


def _shape(value_info) -> list[int]:
    dims = []
    for d in value_info.type.tensor_type.shape.dim:
        if not d.HasField("dim_value") or d.dim_value <= 0:
            raise ValueError(f"'{value_info.name}' necesita forma fija (encontrada {value_info.type.tensor_type.shape})")
        dims.append(int(d.dim_value))
    return dims


def _describe(model, index: int, label: str = "", sha256: str = "") -> _Member:
    from onnx import TensorProto

    g = model.graph
    inits = {i.name for i in g.initializer}
    inputs = [v for v in g.input if v.name not in inits]
    outputs = list(g.output)
    if len(inputs) < 2 or len(outputs) < 2 or len(inputs) != len(outputs):
        raise ValueError(f"miembro {index}: se esperaba features + K estados → prediction + K estados; hay "
                         f"{[v.name for v in inputs]} → {[v.name for v in outputs]}")
    for v in list(inputs) + list(outputs):
        if v.type.tensor_type.elem_type != TensorProto.FLOAT:
            raise ValueError(f"miembro {index}: '{v.name}' no es float32")
    if _shape(inputs[0]) != [1, N_FEATURES]:
        raise ValueError(f"miembro {index}: la primera entrada debe ser features (1, {N_FEATURES}), es {_shape(inputs[0])}")
    if _shape(outputs[0]) != [1, N_OUTPUTS]:
        raise ValueError(f"miembro {index}: la primera salida debe ser prediction (1, {N_OUTPUTS}), es {_shape(outputs[0])}")
    for node in g.node:
        for a in node.attribute:
            if a.g.ByteSize() or len(a.graphs):
                raise NotImplementedError(f"miembro {index}: nodos con subgrafos ({node.op_type}) no están soportados")
    st_in = [(v.name, _shape(v)) for v in inputs[1:]]
    st_out = [(v.name, _shape(v)) for v in outputs[1:]]
    for (ni, si), (no, so) in zip(st_in, st_out):
        if si != so:
            raise ValueError(f"miembro {index}: estado '{ni}' {si} no coincide con '{no}' {so}")
    return _Member(index, model, inputs[0].name, outputs[0].name, st_in, st_out, label, sha256)


def _const_ints(name: str, inits: dict, consts: dict):
    from onnx import numpy_helper

    if name in inits:
        return [int(v) for v in numpy_helper.to_array(inits[name]).ravel()]
    if name in consts:
        return [int(v) for v in consts[name].ravel()]
    return None


def _attr(node, name, default=None):
    from onnx import helper

    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def _member_constants(g) -> dict:
    from onnx import numpy_helper

    out = {}
    for node in g.node:
        if node.op_type == "Constant" and node.domain in ("", "ai.onnx"):
            value = _attr(node, "value")
            if value is not None:
                out[node.output[0]] = numpy_helper.to_array(value)
    return out


def _mergeable_split(g, name: str, width: int, consumers: dict, graph_outputs: set):
    """Split en el eje 1 que es el ÚNICO consumidor de ``name`` (1, width); devuelve (nodo, tamaños) o None."""
    users = consumers.get(name, [])
    if len(users) != 1 or name in graph_outputs:
        return None
    node = users[0]
    if node.op_type != "Split" or node.domain not in ("", "ai.onnx") or node.input[0] != name:
        return None
    if _attr(node, "axis", 0) not in (1, -1):
        return None
    inits = {i.name: i for i in g.initializer}
    sizes = None
    if len(node.input) > 1 and node.input[1]:
        sizes = _const_ints(node.input[1], inits, _member_constants(g))
    elif _attr(node, "split") is not None:
        sizes = [int(v) for v in _attr(node, "split")]
    if sizes is None or sum(sizes) != width or len(sizes) != len(node.output):
        return None
    return node, sizes


def _mergeable_concat(g, name: str, consumers: dict):
    """Concat en el eje 1 que produce ``name`` y que nadie más dentro del grafo consume; devuelve el nodo o None."""
    if consumers.get(name):
        return None
    node = next((n for n in g.node if name in n.output), None)
    if node is None or node.op_type != "Concat" or node.domain not in ("", "ai.onnx"):
        return None
    if _attr(node, "axis") not in (1, -1):
        return None
    return node


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cse(nodes: list, protected: set) -> list:
    """Elimina nodos puros duplicados (mismo dominio, op, entradas y atributos); ``protected`` son salidas del grafo."""
    seen: dict = {}
    rename: dict = {}
    kept = []
    for node in nodes:
        for i, v in enumerate(node.input):
            if v in rename:
                node.input[i] = rename[v]
        if node.op_type.startswith(_IMPURE_PREFIXES) or any(o in protected for o in node.output):
            kept.append(node)
            continue
        key = (node.domain, node.op_type, tuple(node.input), tuple(a.SerializeToString() for a in node.attribute), len(node.output))
        if key in seen:
            for o_new, o_old in zip(node.output, seen[key].output):
                if o_new:
                    rename[o_new] = o_old
            continue
        seen[key] = node
        kept.append(node)
    return kept


def fuse_step_models(
    models: list,
    weights: list[float] | None = None,
    member_outputs: bool = False,
    merge_state_ops: bool = True,
    dedupe: bool = True,
    labels: list[str] | None = None,
    extra_metadata: dict | None = None,
):
    """Fusiona ``models`` (``onnx.ModelProto`` o rutas) en un único grafo step (ver el docstring del módulo)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    loaded, shas = [], []
    for m in models:
        if isinstance(m, (str, Path)):
            data = Path(m).read_bytes()
            loaded.append(onnx.load_from_string(data))
            shas.append(_sha256_bytes(data))
        else:
            loaded.append(m)
            shas.append(_sha256_bytes(m.SerializeToString()))
    if not loaded:
        raise ValueError("hace falta al menos un miembro")
    n = len(loaded)
    labels = list(labels) if labels is not None else [str(m) if isinstance(m, (str, Path)) else f"member{i}" for i, m in enumerate(models)]
    if weights is not None:
        weights = [float(w) for w in weights]
        if len(weights) != n:
            raise ValueError("un peso por miembro")
    members = [_describe(m, i, labels[i], shas[i]) for i, m in enumerate(loaded)]

    # opsets: mismo número de versión por dominio en todos los miembros
    opsets: dict[str, int] = {}
    for mem in members:
        for o in mem.model.opset_import:
            dom = o.domain if o.domain != "ai.onnx" else ""
            if dom in opsets and opsets[dom] != o.version:
                raise ValueError(f"opset distinto en el dominio '{dom}': {opsets[dom]} contra {o.version}")
            opsets[dom] = o.version
    opsets.setdefault("", 17)

    nodes, inits, value_infos = [], [], []
    split_sizes, split_outputs, split_reshapes = [], [], []
    concat_inputs, concat_reshapes = [], []
    layout = []
    offset = 0
    member_preds = []
    for mem in members:
        g = mem.model.graph
        p = f"m{mem.index}_"
        init_names = {i.name for i in g.initializer}

        def rn(v, _p=p, _mem=mem):
            if not v:
                return v
            if v == _mem.feature_name:
                return FEATURES
            return _p + v

        consumers: dict = {}
        for node in g.node:
            for v in node.input:
                consumers.setdefault(v, []).append(node)
        graph_outputs = {o.name for o in g.output}
        dropped = set()
        # entradas de estado → piezas del Split global
        for (name, shape) in mem.state_inputs:
            width = int(np.prod(shape))
            merged = _mergeable_split(g, name, width, consumers, graph_outputs) if merge_state_ops and shape == [1, width] else None
            if merged is not None:
                node, sizes = merged
                split_sizes.extend(sizes)
                split_outputs.extend(rn(o) for o in node.output)
                dropped.add(id(node))
            elif shape == [1, width]:
                split_sizes.append(width)
                split_outputs.append(rn(name))
            else:
                flat = rn(name) + "__flat"
                split_sizes.append(width)
                split_outputs.append(flat)
                split_reshapes.append((flat, rn(name), shape))
        # salidas de estado → entradas del Concat global
        for (name, shape), (in_name, _) in zip(mem.state_outputs, mem.state_inputs):
            width = int(np.prod(shape))
            merged = _mergeable_concat(g, name, consumers) if merge_state_ops and shape == [1, width] else None
            if merged is not None and name not in (i.name for i in g.input):
                concat_inputs.extend(rn(v) for v in merged.input)
                dropped.add(id(merged))
            elif shape == [1, width]:
                concat_inputs.append(rn(name))
            else:
                flat = rn(name) + "__flat"
                concat_inputs.append(flat)
                concat_reshapes.append((rn(name), flat, [1, width]))
            layout.append({"member": mem.index, "input": in_name, "output": name, "shape": shape, "offset": offset, "width": width})
            offset += width
        for node in g.node:
            if id(node) in dropped:
                continue
            new = onnx.NodeProto()
            new.CopyFrom(node)
            new.name = p + (node.name or f"node{len(nodes)}")
            del new.input[:]
            new.input.extend(rn(v) for v in node.input)
            del new.output[:]
            new.output.extend(rn(v) for v in node.output)
            nodes.append(new)
        for init in g.initializer:
            new = onnx.TensorProto()
            new.CopyFrom(init)
            new.name = rn(init.name)
            inits.append(new)
        for vi in g.value_info:
            if vi.name in init_names:
                continue
            new = onnx.ValueInfoProto()
            new.CopyFrom(vi)
            new.name = rn(vi.name)
            value_infos.append(new)
        member_preds.append(rn(mem.prediction_name))
    state_dim = offset

    head, tail = [], []
    if opsets[""] >= 13:
        inits.append(numpy_helper.from_array(np.asarray(split_sizes, np.int64), "fusion_split_sizes"))
        head.append(helper.make_node("Split", [STATE_IN, "fusion_split_sizes"], split_outputs, name="fusion_state_split", axis=1))
    else:
        head.append(helper.make_node("Split", [STATE_IN], split_outputs, name="fusion_state_split", axis=1, split=split_sizes))
    for k, (flat, target, shape) in enumerate(split_reshapes):
        inits.append(numpy_helper.from_array(np.asarray(shape, np.int64), f"fusion_in_shape{k}"))
        head.append(helper.make_node("Reshape", [flat, f"fusion_in_shape{k}"], [target], name=f"fusion_in_reshape{k}"))
    for k, (src, flat, shape) in enumerate(concat_reshapes):
        inits.append(numpy_helper.from_array(np.asarray(shape, np.int64), f"fusion_out_shape{k}"))
        tail.append(helper.make_node("Reshape", [src, f"fusion_out_shape{k}"], [flat], name=f"fusion_out_reshape{k}"))
    tail.append(helper.make_node("Concat", concat_inputs, [STATE_OUT], name="fusion_state_concat", axis=1))
    if n == 1 and weights is None:
        tail.append(helper.make_node("Identity", [member_preds[0]], [PREDICTION], name="fusion_prediction"))
    elif weights is None:
        acc = member_preds[0]
        for k in range(1, n):
            out = f"fusion_sum{k}"
            tail.append(helper.make_node("Add", [acc, member_preds[k]], [out], name=f"fusion_add{k}"))
            acc = out
        inits.append(numpy_helper.from_array(np.asarray(n, np.float32), "fusion_n"))
        tail.append(helper.make_node("Div", [acc, "fusion_n"], [PREDICTION], name="fusion_mean"))
    else:
        terms = []
        for k in range(n):
            inits.append(numpy_helper.from_array(np.asarray(weights[k], np.float32), f"fusion_w{k}"))
            tail.append(helper.make_node("Mul", [member_preds[k], f"fusion_w{k}"], [f"fusion_wp{k}"], name=f"fusion_mul{k}"))
            terms.append(f"fusion_wp{k}")
        acc = terms[0]
        for k in range(1, n):
            out = PREDICTION if k == n - 1 else f"fusion_wsum{k}"
            tail.append(helper.make_node("Add", [acc, terms[k]], [out], name=f"fusion_wadd{k}"))
            acc = out
        if n == 1:
            tail.append(helper.make_node("Identity", [acc], [PREDICTION], name="fusion_prediction"))
    outputs = [
        helper.make_tensor_value_info(PREDICTION, TensorProto.FLOAT, [1, N_OUTPUTS]),
        helper.make_tensor_value_info(STATE_OUT, TensorProto.FLOAT, [1, state_dim]),
    ]
    if member_outputs:
        inits.append(numpy_helper.from_array(np.asarray([1, n, N_OUTPUTS], np.int64), "fusion_members_shape"))
        tail.append(helper.make_node("Concat", member_preds, ["fusion_members_flat"], name="fusion_members_concat", axis=0))
        tail.append(helper.make_node("Reshape", ["fusion_members_flat", "fusion_members_shape"], [MEMBER_PREDICTIONS],
                                     name="fusion_members_reshape"))
        outputs.append(helper.make_tensor_value_info(MEMBER_PREDICTIONS, TensorProto.FLOAT, [1, n, N_OUTPUTS]))
    all_nodes = head + nodes + tail
    protected = {o.name for o in outputs}
    if dedupe:
        canon: dict = {}
        rename: dict = {}
        unique = []
        for init in inits:
            key = (init.data_type, tuple(init.dims), numpy_helper.to_array(init).tobytes())
            if key in canon:
                rename[init.name] = canon[key]
            else:
                canon[key] = init.name
                unique.append(init)
        inits = unique
        for node in all_nodes:
            for i, v in enumerate(node.input):
                if v in rename:
                    node.input[i] = rename[v]
        all_nodes = _cse(all_nodes, protected)
    # poda hacia atrás desde las salidas
    producers = {o: node for node in all_nodes for o in node.output}
    marked, stack = set(), [o.name for o in outputs]
    while stack:
        v = stack.pop()
        node = producers.get(v)
        if node is None or id(node) in marked:
            continue
        marked.add(id(node))
        stack.extend(x for x in node.input if x)
    all_nodes = [node for node in all_nodes if id(node) in marked]
    used = {v for node in all_nodes for v in node.input}
    inits = [i for i in inits if i.name in used]
    live = used | {o for node in all_nodes for o in node.output}
    value_infos = [v for v in value_infos if v.name in live and v.name not in protected]
    graph = helper.make_graph(
        all_nodes, "fused_step_ensemble",
        [helper.make_tensor_value_info(FEATURES, TensorProto.FLOAT, [1, N_FEATURES]),
         helper.make_tensor_value_info(STATE_IN, TensorProto.FLOAT, [1, state_dim])],
        outputs, initializer=inits, value_info=value_infos,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid(d, v) for d, v in sorted(opsets.items())])
    model.ir_version = max(int(m.ir_version) for m in loaded)
    metas = [{p.key: p.value for p in m.metadata_props} for m in loaded]

    def common(key, default=None):
        vals = {mt.get(key) for mt in metas}
        return vals.pop() if len(vals) == 1 and None not in vals else default

    development = any(str(mt.get("development", "")).lower() in {"1", "true", "yes"} for mt in metas)
    quant = {mt.get("quantization", "none") for mt in metas}
    meta = {
        "architecture": ARCHITECTURE,
        "ensemble": "true",
        "ensemble_n": str(n),
        "ensemble_layout": "fused_step",
        "ensemble_members": json.dumps(shas, separators=(",", ":")),
        "state_dim": str(state_dim),
        "fusion_state_layout": json.dumps(layout, separators=(",", ":")),
        "fusion_weights": json.dumps(weights if weights is not None else [1.0 / n] * n),
        "fusion_mean": "weighted_sum" if weights is not None else "sum_then_div",
        "member_outputs": "true" if member_outputs else "false",
        "quantization": quant.pop() if len(quant) == 1 else "mixed",
        "development": "true" if development else "false",
        "fusion_members": json.dumps([
            {"index": mem.index, "label": mem.label, "sha256": mem.sha256,
             "architecture": metas[mem.index].get("architecture", ""), "layers": metas[mem.index].get("layers", ""),
             "seed": metas[mem.index].get("seed", ""), "init_checkpoint": metas[mem.index].get("init_checkpoint", ""),
             "fp32_sha256": metas[mem.index].get("fp32_sha256", ""), "quantization": metas[mem.index].get("quantization", "")}
            for mem in members], separators=(",", ":"), ensure_ascii=False),
    }
    for key in ("competition", "metric_specification", "data_path"):
        value = common(key)
        if value is not None:
            meta[key] = value
    meta.update({k: str(v) for k, v in (extra_metadata or {}).items()})
    for key, value in meta.items():
        prop = model.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.checker.check_model(model)
    return model


def add_split_member_heads(model, head_weights: list, head_biases: list, extra_metadata: dict | None = None):
    """Agrega ``member_predictions`` (1, 2, 2) como ÚLTIMA salida a un par split limpio N=2 (``ensamblar_gru_apilado.py --layout
    split --limpiar-grafo``), sin tocar ``prediction`` ni el estado.

    El grafo limpio arma ``constructor18_head_flat`` = [h_a | h_b] (1, 2H), el estado final de la última capa de cada miembro, y le
    aplica UNA cabeza int8 (media de los dos miembros). Acá se agrega, sobre ese mismo tensor, una MatMul fp32 con la matriz
    diagonal por bloques de las cabezas fp32 de cada miembro (``head_weights[k]`` (2, H) como en ``nn.Linear``) + sus sesgos:
    ``member_predictions[0, k] = h_k @ W_k^T + b_k``. Verifica que las cabezas dadas son las del grafo: la media de los sesgos debe
    ser el sesgo limpio y la cabeza int8 descuantizada debe coincidir con [W_a^T; W_b^T] dentro de media escala de cuantización.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    out = onnx.ModelProto()
    out.CopyFrom(model)
    g = out.graph
    if any(o.name == MEMBER_PREDICTIONS for o in g.output):
        raise ValueError("el grafo ya expone member_predictions")
    if len(head_weights) != 2 or len(head_biases) != 2:
        raise ValueError("sólo pares split N=2")
    flat = "constructor18_head_flat"
    if not any(flat in n.output for n in g.node):
        raise ValueError("no es un par split limpio (falta constructor18_head_flat)")
    Ws = [np.asarray(w, np.float32) for w in head_weights]
    bs = [np.asarray(b, np.float32).reshape(-1) for b in head_biases]
    hidden = Ws[0].shape[1]
    inits = {i.name: i for i in g.initializer}
    bias_clean = numpy_helper.to_array(inits["constructor18_head_bias"]).astype(np.float32).reshape(-1)
    if not np.array_equal(bias_clean, np.mean(np.stack(bs, axis=0), axis=0).astype(np.float32)):
        raise ValueError("los sesgos de las cabezas no coinciden con el sesgo limpio del par")
    w_cat = np.concatenate([w.T for w in Ws], axis=0)  # (2H, 2)
    q_name = "constructor18_head_weight_quantized"
    if q_name in inits:
        q = numpy_helper.to_array(inits[q_name]).astype(np.float64)
        scale = float(numpy_helper.to_array(inits["constructor18_head_weight_scale"]))
        zp = numpy_helper.to_array(inits["constructor18_head_weight_zero_point"]).astype(np.float64)
        err = np.abs((q - zp) * scale - w_cat).max()
        if err > 0.5 * scale * (1 + 1e-4):
            raise ValueError(f"la cabeza int8 del par no coincide con las cabezas dadas (máx {err:.3g} > escala/2 {0.5 * scale:.3g})")
    elif "constructor18_head_weight" in inits:
        if not np.array_equal(numpy_helper.to_array(inits["constructor18_head_weight"]).astype(np.float32), w_cat):
            raise ValueError("la cabeza fp32 del par no coincide con las cabezas dadas")
    else:
        raise ValueError("no se encontró la cabeza limpia del par")
    block = np.zeros((2 * hidden, 2 * N_OUTPUTS), np.float32)
    block[:hidden, 0:N_OUTPUTS] = Ws[0].T
    block[hidden:, N_OUTPUTS:] = Ws[1].T
    g.initializer.extend([
        numpy_helper.from_array(block, "members_head_weight"),
        numpy_helper.from_array(np.concatenate(bs).reshape(1, 2 * N_OUTPUTS).astype(np.float32), "members_head_bias"),
        numpy_helper.from_array(np.asarray([1, 2, N_OUTPUTS], np.int64), "members_head_shape"),
    ])
    g.node.extend([
        helper.make_node("MatMul", [flat, "members_head_weight"], ["members_head_mm"], name="members_head_matmul"),
        helper.make_node("Add", ["members_head_mm", "members_head_bias"], ["members_head_flat"], name="members_head_add"),
        helper.make_node("Reshape", ["members_head_flat", "members_head_shape"], [MEMBER_PREDICTIONS], name="members_head_reshape"),
    ])
    g.output.append(helper.make_tensor_value_info(MEMBER_PREDICTIONS, TensorProto.FLOAT, [1, 2, N_OUTPUTS]))
    meta = {p.key: p.value for p in out.metadata_props}
    meta.update({"member_outputs": "true", "member_heads": "fp32 por miembro sobre constructor18_head_flat (constructor 46)"})
    meta.update({k: str(v) for k, v in (extra_metadata or {}).items()})
    del out.metadata_props[:]
    for key, value in meta.items():
        prop = out.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.checker.check_model(out)
    return out


def state_layout(model) -> list[dict]:
    """Layout del estado fusionado leído de la metadata (``offset``/``width`` de cada estado de cada miembro)."""
    meta = {p.key: p.value for p in model.metadata_props}
    return json.loads(meta["fusion_state_layout"])


def _session(model_or_path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    src = str(model_or_path) if isinstance(model_or_path, (str, Path)) else model_or_path.SerializeToString()
    return ort.InferenceSession(src, sess_options=so, providers=["CPUExecutionProvider"])


def run_members(member_models: list, X: np.ndarray) -> tuple[np.ndarray, list[list[np.ndarray]]]:
    """Corre cada miembro suelto paso a paso sobre ``X`` (T, 112). Devuelve predicciones (T, N, 2) y el estado final de cada uno."""
    preds = np.empty((len(X), len(member_models), N_OUTPUTS), np.float32)
    finals = []
    for k, m in enumerate(member_models):
        sess = _session(m)
        ins, outs = sess.get_inputs(), sess.get_outputs()
        states = [np.zeros([int(d) for d in v.shape], np.float32) for v in ins[1:]]
        for t in range(len(X)):
            res = sess.run(None, {ins[0].name: X[t:t + 1], **{v.name: s for v, s in zip(ins[1:], states)}})
            preds[t, k] = res[0].reshape(N_OUTPUTS)
            states = res[1:1 + len(states)]
        finals.append(states)
    return preds, finals


def run_fused(fused_model, X: np.ndarray, state: np.ndarray | None = None):
    """Corre el grafo fusionado paso a paso. Devuelve (predicciones (T, 2), miembros (T, N, 2) o None, estado final (1, ΣS))."""
    sess = _session(fused_model)
    ins = sess.get_inputs()
    names = [o.name for o in sess.get_outputs()]
    state = np.zeros([int(d) for d in ins[1].shape], np.float32) if state is None else state
    preds = np.empty((len(X), N_OUTPUTS), np.float32)
    members = None
    for t in range(len(X)):
        res = dict(zip(names, sess.run(None, {FEATURES: X[t:t + 1], STATE_IN: state})))
        preds[t] = res[PREDICTION].reshape(N_OUTPUTS)
        state = res[STATE_OUT]
        if MEMBER_PREDICTIONS in res:
            if members is None:
                members = np.empty((len(X), res[MEMBER_PREDICTIONS].shape[1], N_OUTPUTS), np.float32)
            members[t] = res[MEMBER_PREDICTIONS][0]
    return preds, members, state


def member_mean(preds: np.ndarray, weights: list[float] | None = None) -> np.ndarray:
    """Media de referencia en float32 con la aritmética de la plantilla (acumula en orden y divide por N) o Σ w_i·p_i."""
    acc = np.zeros((preds.shape[0], N_OUTPUTS), np.float32)
    if weights is None:
        for k in range(preds.shape[1]):
            acc += preds[:, k]
        return acc / np.float32(preds.shape[1])
    for k, w in enumerate(weights):
        acc += preds[:, k] * np.float32(w)
    return acc


def split_state(model, state: np.ndarray) -> list[list[np.ndarray]]:
    """Separa un ``state_in`` (1, ΣS) fusionado en los estados originales de cada miembro (con su forma)."""
    out: dict[int, list] = {}
    flat = np.asarray(state).reshape(-1)
    for seg in state_layout(model):
        out.setdefault(seg["member"], []).append(flat[seg["offset"]:seg["offset"] + seg["width"]].reshape(seg["shape"]))
    return [out[k] for k in sorted(out)]
