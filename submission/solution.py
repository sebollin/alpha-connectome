"""Plantilla de envío WNN33 con corrector de árboles (constructor 42), usando únicamente numpy + ONNX Runtime.

El alumno es el mismo de ``submissions/template``: ``weights/*.onnx`` en orden lexicográfico, estados actualizados en cada llamada
(también en warm-up) y reiniciados al cambiar ``seq_ix``. Si existe ``corrector/tree_corrector.onnx``, la salida final es
``clip(a + b·S + γ·r̂, ±2)``: ``S`` es la salida (recortada) del alumno y ``r̂`` la suma de un ``ai.onnx.ml.TreeEnsembleRegressor``
evaluado en una segunda sesión de 1 hilo sobre 459 features causales (S, S − S[t−1|8|64], EMA 0,98 de S, x, x[t−8|64|256] con
relleno de la primera fila, t/20000). Las historias de x y de S y la EMA viven en numpy, se actualizan en TODAS las filas y se
reinician con la secuencia; los árboles sólo se evalúan cuando ``need_prediction`` es True. Sin corrector se comporta como la
plantilla. ``gru_model`` se menciona únicamente para que el empaquetador conserve la compatibilidad histórica de los tests.

Constructor 45: si existe ``corrector/tree_fast.onnx`` (tiene prioridad sobre ``tree_corrector.onnx``), los mismos árboles se evalúan
SIN RAMAS en numpy (``_FastTreeCorrector``): cada árbol de profundidad ≤ 3 es un heap de 7 comparaciones + 1 de relleno; todas las
comparaciones salen de un único ``np.take`` + ``np.greater``, ``np.packbits`` da el código de 7 bits de cada árbol y una tabla
(T, 128) da la hoja. Las tablas se leen del ONNX (salidas ``Identity``) con una sola corrida de ORT al construir el modelo, y se
verifica que la evaluación numpy coincide con la del propio grafo. Sólo se arman los grupos de features que los árboles usan.

Constructor 46: el grafo del alumno puede exponer, como ÚLTIMA salida, ``member_predictions`` (1, N, 2) (grafo fusionado de
``scripts/fusionar_grafos.py --member-outputs`` o par split con cabezas por miembro). Esa salida se liga a un buffer propio y no
entra en el pareo de estados. Si ``tree_fast.onnx`` tiene 469 features, es el corrector "por miembro": a las 459 de siempre se
agregan ``S_a``, ``S_b`` (salidas de los dos miembros recortadas a ±2), ``D = S_a − S_b``, ``D[t−8]`` y ``D[t−64]`` (historia de D
actualizada en todas las filas y reiniciada con la secuencia); exige un grafo con ``member_predictions`` de 2 miembros.

Constructor 48: ``tree_fast.onnx`` puede declarar en su metadata ``slots = 2^D`` con D > 3 (árboles perfectos de profundidad D, 2^D
comparaciones y 2^D hojas por árbol). Los 3 primeros niveles salen del primer byte de ``np.packbits`` de cada árbol (misma tabla de
128 códigos) y cada nivel siguiente de una lectura del bit de su ranura (nodo ← 2·nodo + bit). Sin esa metadata (o con 8) todo es
como antes.

Constructor 49 (E108): si ``tree_fast.onnx`` declara en su metadata ``extra_features`` (JSON: versión 1 y, por columna 459 + i,
``[entrada, h, tipo, g]``), el corrector tiene 459 + K features: a las de siempre se agregan niveles ``L`` y desvíos ``D`` de un banco
de EMAs causales sobre ``u = [x (112), S (2), |S| (2), |x_t − x_{t−1}| (112)]`` (``alfa_connectome.corrector_extra``): ``D_t = u_t − L_{t−1}``,
``L_t = L_{t−1} + max(g, 1/(t+1))·D_t`` en float32, con ``L = 0`` al empezar cada secuencia. Sólo se calculan las entradas del banco que
los árboles usan: por fila, un ``take`` junta las entradas usadas y 3 ufuncs contiguas actualizan el banco; al construir el modelo los
índices de features de las tablas se remapean a una fila interna [459 de siempre | L usados | D usados] y el banco se actualiza en
TODAS las filas. Sin esa metadata el corrector es exactamente el de antes (mismo ``step``).

Constructor 50 (E109): si existe ``corrector/level2.onnx``, un segundo nivel SECUENCIAL (GRU chica, ``_Level2``) corre en TODAS las
filas sobre u_t = [x_t (112), S_t (2), S_t − S_{t−1} (2; 0 en el paso 0) (, t/20000)] con su propio estado (reiniciado con la
secuencia) y devuelve la corrección γ·r̂ (γ plegado en el grafo). Sin árboles la salida es ``clip(S + γ·r̂, ±2)``; con
``tree_fast.onnx`` la corrección entra en la misma suma de hojas del corrector rápido (dos posiciones más de la tabla con peso 1):
``clip(a + b·S + γ_t·r̂_árb + γ·r̂, ±2)``. Sin ``level2.onnx`` nada cambia.
"""
from __future__ import annotations

import json
import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import onnxruntime as ort

try:
    import numba as _numba
    _NUMBA_IMPORT_ERROR = None
except Exception as _exc:  # pragma: no cover - depende del contenedor de envío
    _numba = None
    _NUMBA_IMPORT_ERROR = _exc

_NUMBA_FAILURE_REPORTED = False

_C_FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
_C_INT_PTR = ctypes.POINTER(ctypes.c_int)


class _CTreeContext(ctypes.Structure):
    _fields_ = [
        ("history", _C_FLOAT_PTR),
        ("features", _C_FLOAT_PTR),
        ("node_feat", _C_INT_PTR),
        ("node_thr", _C_FLOAT_PTR),
        ("leaves", _C_FLOAT_PTR),
        ("leaf_of_code", _C_INT_PTR),
        ("affine_b", _C_FLOAT_PTR),
        ("out", _C_FLOAT_PTR),
        ("x_addr", ctypes.c_void_p),
        ("s_addr", ctypes.c_void_p),
        ("n_trees", ctypes.c_int),
        ("node_slots", ctypes.c_int),
    ]


_C_TREE_SOURCE = r"""
#include <stdint.h>
#include <math.h>
typedef struct {
    float *history;
    float *features;
    int *node_feat;
    float *node_thr;
    float *leaves;
    int *leaf_of_code;
    float *affine_b;
    float *out;
    uintptr_t x_addr;
    uintptr_t s_addr;
    int n_trees;
    int node_slots;
} TreeContext;

void tree_step(TreeContext *c, int t, int need) {
    const float *x = (const float *)c->x_addr;
    const float *s = (const float *)c->s_addr;
    const int row = t * 114;
    for (int j = 0; j < 112; ++j) c->history[row + j] = x[j];
    const float s0 = s[0];
    const float s1 = s[1];
    c->history[row + 112] = s0;
    c->history[row + 113] = s1;
    c->features[8] = (float)((float)(0.98f * c->features[8]) + (float)(0.02f * s0));
    c->features[9] = (float)((float)(0.98f * c->features[9]) + (float)(0.02f * s1));
    c->features[0] = s0;
    c->features[1] = s1;
    int previous = t - 1; if (previous < 0) previous = 0;
    int previous8 = t - 8; if (previous8 < 0) previous8 = 0;
    int previous64 = t - 64; if (previous64 < 0) previous64 = 0;
    int previous256 = t - 256; if (previous256 < 0) previous256 = 0;
    const int r1 = previous * 114, r8 = previous8 * 114;
    const int r64 = previous64 * 114, r256 = previous256 * 114;
    c->features[2] = (float)(s0 - c->history[r1 + 112]);
    c->features[3] = (float)(s1 - c->history[r1 + 113]);
    c->features[4] = (float)(s0 - c->history[r8 + 112]);
    c->features[5] = (float)(s1 - c->history[r8 + 113]);
    c->features[6] = (float)(s0 - c->history[r64 + 112]);
    c->features[7] = (float)(s1 - c->history[r64 + 113]);
    for (int j = 0; j < 112; ++j) {
        c->features[10 + j] = x[j];
        c->features[122 + j] = c->history[r8 + j];
        c->features[234 + j] = c->history[r64 + j];
        c->features[346 + j] = c->history[r256 + j];
    }
    c->features[458] = (float)((float)t / 20000.0f);
    if (!need) return;
    /* TREE_EVAL_BEGIN */
    const int n = c->n_trees, half = n / 2;
    float total0 = 0.0f, total1 = 0.0f;
    for (int tree = 0; tree < n; ++tree) {
        int code = 0;
        if (c->node_slots == 8) {
            const int base = tree * 8;
            for (int slot = 0; slot < 8; ++slot)
                if (c->features[c->node_feat[base + slot]] > c->node_thr[base + slot]) code |= 1 << (7 - slot);
        } else {
            int bit0 = c->features[c->node_feat[tree]] > c->node_thr[tree];
            const int node1 = n + 2 * tree + bit0;
            int bit1 = c->features[c->node_feat[node1]] > c->node_thr[node1];
            const int node2 = 3 * n + 4 * tree + 2 * bit0 + bit1;
            int bit2 = c->features[c->node_feat[node2]] > c->node_thr[node2];
            code = (bit0 << 6) | (bit1 << (5 - bit0)) | (bit2 << (3 - 2 * bit0 - bit1));
        }
        const int leaf = c->leaf_of_code[code];
        const float value = c->leaves[tree * 8 + leaf];
        if (tree < half) total0 = (float)(total0 + value);
        else total1 = (float)(total1 + value);
    }
    c->out[0] = (float)(total0 + (float)(c->affine_b[0] * s0));
    c->out[1] = (float)(total1 + (float)(c->affine_b[1] * s1));
    /* TREE_EVAL_END */
    if (c->out[0] > 2.0f) c->out[0] = 2.0f;
    else if (c->out[0] < -2.0f) c->out[0] = -2.0f;
    if (c->out[1] > 2.0f) c->out[1] = 2.0f;
    else if (c->out[1] < -2.0f) c->out[1] = -2.0f;
}
"""


def _report_numba_failure(reason):
    """Deja una sola señal diagnóstica y mantiene disponible la ruta numpy."""
    global _NUMBA_FAILURE_REPORTED
    if not _NUMBA_FAILURE_REPORTED:
        print(f"[template_numba] ruta numba desactivada: {reason}", file=sys.stderr)
        _NUMBA_FAILURE_REPORTED = True


if _numba is not None:

    @_numba.njit(cache=False, nogil=True, fastmath=False)
    def _numba_tree_step(t, x, s, need_prediction, history, features, node_feat, node_thr, leaves, leaf_of_code, affine_b, out):
        """Actualiza el estado causal y evalúa 1600 árboles en una sola llamada compilada."""
        # history[:, :112] es x y history[:, 112:] es S. Se escribe en todas las filas,
        # incluso durante el warm-up, igual que la ruta numpy.
        for j in range(112):
            history[t, j] = x[j]
        s0 = s[0]
        s1 = s[1]
        history[t, 112] = s0
        history[t, 113] = s1

        # La EMA se mantiene en la fila de features para que el despacho reciba un único
        # bloque de estado. Los factores son float32 y fastmath está desactivado.
        features[8] = np.float32(np.float32(0.98) * features[8] + np.float32(0.02) * s0)
        features[9] = np.float32(np.float32(0.98) * features[9] + np.float32(0.02) * s1)
        features[0] = s0
        features[1] = s1

        previous = t - 1
        if previous < 0:
            previous = 0
        previous8 = t - 8
        if previous8 < 0:
            previous8 = 0
        previous64 = t - 64
        if previous64 < 0:
            previous64 = 0
        previous256 = t - 256
        if previous256 < 0:
            previous256 = 0

        for j in range(2):
            features[2 + j] = s[j] - history[previous, 112 + j]
            features[4 + j] = s[j] - history[previous8, 112 + j]
            features[6 + j] = s[j] - history[previous64, 112 + j]
        for j in range(112):
            features[10 + j] = x[j]
            features[122 + j] = history[previous8, j]
            features[234 + j] = history[previous64, j]
            features[346 + j] = history[previous256, j]
        features[458] = np.float32(np.float32(t) / np.float32(20000.0))

        if not need_prediction:
            return

        n_trees = node_feat.shape[0] // 7
        half = n_trees // 2
        total0 = np.float32(0.0)
        total1 = np.float32(0.0)
        for tree in range(n_trees):
            # Sólo se visitan los tres nodos del camino elegido. En la tabla exportada
            # la ranura 0 es el relleno (+inf) y las ranuras 1..7 son el heap perfecto;
            # los hermanos no visitados no cambian la hoja ni la suma. El predicado sigue
            # siendo exactamente val > thr, también para umbrales no finitos.
            bit0 = 0
            if features[node_feat[tree]] > node_thr[tree]:
                bit0 = 1
            node1 = n_trees + 2 * tree + bit0
            bit1 = 0
            if features[node_feat[node1]] > node_thr[node1]:
                bit1 = 1
            node2 = 3 * n_trees + 4 * tree + 2 * bit0 + bit1
            bit2 = 0
            if features[node_feat[node2]] > node_thr[node2]:
                bit2 = 1
            code = (bit0 << 6) | (bit1 << (5 - bit0)) | (bit2 << (3 - 2 * bit0 - bit1))
            leaf = leaf_of_code[code]
            base = tree * 8
            if tree < half:
                total0 = np.float32(total0 + leaves[base + leaf])
            else:
                total1 = np.float32(total1 + leaves[base + leaf])

        out[0] = np.float32(total0 + np.float32(affine_b[0] * s0))
        out[1] = np.float32(total1 + np.float32(affine_b[1] * s1))
        if out[0] > np.float32(2.0):
            out[0] = np.float32(2.0)
        elif out[0] < np.float32(-2.0):
            out[0] = np.float32(-2.0)
        if out[1] > np.float32(2.0):
            out[1] = np.float32(2.0)
        elif out[1] < np.float32(-2.0):
            out[1] = np.float32(-2.0)

else:
    _numba_tree_step = None

HERE = Path(__file__).resolve().parent
MEMBER_OUTPUT = "member_predictions"


def _session_options():
    """Replica las SessionOptions del baseline oficial WNN33."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.use_per_session_threads = True
    spin = "1" if os.environ.get("ALFA_ORT_SPIN") == "1" else "0"
    options.add_session_config_entry("session.intra_op.allow_spinning", spin)
    options.add_session_config_entry("session.inter_op.allow_spinning", spin)
    return options


class _TreeCorrector:
    """Estado causal del corrector (historias de x y S, EMA) y sesión ONNX de árboles con IO binding."""

    N_X = 112
    N_FEATURES = 459

    def __init__(self, path: Path):
        self.session = ort.InferenceSession(str(path), sess_options=_session_options(), providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or tuple(inputs[0].shape) != (1, self.N_FEATURES) or tuple(outputs[0].shape) != (1, 2):
            raise ValueError("el corrector debe ser features (1, 459) -> prediction (1, 2)")
        self.features = np.zeros((1, self.N_FEATURES), dtype=np.float32)
        f = self.features[0]
        self.f = f
        self.f_s, self.f_d1, self.f_d8, self.f_d64 = f[0:2], f[2:4], f[4:6], f[6:8]
        n = self.N_X
        self.f_x, self.f_x8, self.f_x64, self.f_x256 = f[10:10 + n], f[10 + n:10 + 2 * n], f[10 + 2 * n:10 + 3 * n], f[10 + 3 * n:10 + 4 * n]
        self.hist_x = np.zeros((20000, n), dtype=np.float32)
        self.hist_s = np.zeros((20000, 2), dtype=np.float32)
        self.position = (np.arange(20000) / 20000).astype(np.float32)
        # La EMA vive directamente en su lugar de la fila de features (se actualiza en todas las filas y nadie más la escribe).
        self.ema = f[8:10]
        self.ema_term = np.zeros(2, dtype=np.float32)
        self.feature_value = ort.OrtValue.ortvalue_from_numpy(self.features)
        self.prediction_value = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 2), dtype=np.float32))
        self.prediction = self.prediction_value.numpy().reshape(2)
        self.binding = self.session.io_binding()
        self.binding.bind_ortvalue_input(inputs[0].name, self.feature_value)
        self.binding.bind_ortvalue_output(outputs[0].name, self.prediction_value)

    def reset(self):
        self.ema.fill(0.0)

    def _grow(self):
        self.hist_x = np.concatenate([self.hist_x, np.zeros_like(self.hist_x)])
        self.hist_s = np.concatenate([self.hist_s, np.zeros_like(self.hist_s)])
        self.position = (np.arange(self.hist_x.shape[0]) / 20000).astype(np.float32)

    def step(self, t, x, s, need_prediction, members=None):
        """Registra la fila ``t`` (x, S) y, si hace falta, devuelve la predicción corregida (vista del buffer de salida)."""
        if t >= self.hist_x.shape[0]:
            self._grow()
        hist_x, hist_s = self.hist_x, self.hist_s
        hist_x[t] = x
        hist_s[t] = s
        ema = self.ema
        # Misma aritmética float32 que la versión batch: 0,98·acc + 0,02·S.
        ema *= 0.98
        np.multiply(s, 0.02, out=self.ema_term)
        ema += self.ema_term
        if not need_prediction:
            return None
        self.f_s[...] = s
        np.subtract(s, hist_s[t - 1 if t >= 1 else 0], out=self.f_d1)
        np.subtract(s, hist_s[t - 8 if t >= 8 else 0], out=self.f_d8)
        np.subtract(s, hist_s[t - 64 if t >= 64 else 0], out=self.f_d64)
        self.f_x[...] = x
        self.f_x8[...] = hist_x[t - 8 if t >= 8 else 0]
        self.f_x64[...] = hist_x[t - 64 if t >= 64 else 0]
        self.f_x256[...] = hist_x[t - 256 if t >= 256 else 0]
        self.f[458] = self.position[t]
        self.session.run_with_iobinding(self.binding)
        return self.prediction


class _FastTreeCorrector:
    """Corrector con evaluación sin ramas en numpy; mismo contrato y mismas features que ``_TreeCorrector``."""

    N_X = 112
    N_FEATURES = 459
    N_FEATURES_MEMBERS = 469
    SLOTS = 8
    LEAVES = 8
    TABLES = ("node_feat", "node_thr", "leaves", "affine_a", "affine_b")

    @staticmethod
    def _leaf_of_code():
        """Hoja 0..7 de un árbol perfecto de profundidad 3 para cada código de 7 bits (ranura s = bit 6 − s)."""
        out = np.empty(128, dtype=np.intp)
        for code in range(128):
            slot, leaf = 0, 0
            for _ in range(3):
                bit = (code >> (6 - slot)) & 1
                leaf = 2 * leaf + bit
                slot = 2 * slot + 1 + bit
            out[code] = leaf
        return out

    def __init__(self, path: Path):
        session = ort.InferenceSession(str(path), sess_options=_session_options(), providers=["CPUExecutionProvider"])
        names = [o.name for o in session.get_outputs()]
        if names[0] != "prediction" or any(name not in names for name in self.TABLES):
            raise ValueError("tree_fast.onnx debe exponer prediction y las tablas node_feat/node_thr/leaves/affine_a/affine_b")
        slots = int(session.get_modelmeta().custom_metadata_map.get("slots", str(self.SLOTS)))
        depth = slots.bit_length() - 1
        if slots != 2 ** depth or depth < 3:
            raise ValueError(f"tree_fast.onnx con {slots} ranuras por árbol (se esperaba 2^D con D >= 3)")
        self.depth = depth
        n_features = int(session.get_inputs()[0].shape[1])
        extra_text = session.get_modelmeta().custom_metadata_map.get("extra_features")
        self.extra_columns = None if extra_text is None else self._parse_extra(extra_text)
        if self.extra_columns is None:
            if n_features not in (self.N_FEATURES, self.N_FEATURES_MEMBERS):
                raise ValueError(f"tree_fast.onnx con {n_features} features (se esperaban 459 o 469)")
        elif n_features != self.N_FEATURES + len(self.extra_columns):
            raise ValueError(f"tree_fast.onnx con {n_features} features y {len(self.extra_columns)} columnas extra (se esperaban 459 + K)")
        self.n_features = n_features
        self.members = self.extra_columns is None and n_features == self.N_FEATURES_MEMBERS
        self._numba_candidate = self.extra_columns is None and n_features == self.N_FEATURES and depth == 3
        self.e_n = 0
        # Sonda determinista (fila "realista" sin aleatoriedad) para verificar que numpy reproduce el grafo.
        probe = np.sin(np.arange(n_features, dtype=np.float32) * np.float32(0.37)).reshape(1, -1).astype(np.float32)
        probe[0, 458] = np.float32(0.5)
        outs = session.run(["prediction", *self.TABLES], {session.get_inputs()[0].name: probe})
        expected, nf, thr, leaves, a, b = outs
        nf = np.ascontiguousarray(nf, dtype=np.intp)
        n_trees = nf.shape[0] // slots
        if nf.shape[0] != n_trees * slots or n_trees % 2 or leaves.shape[0] != n_trees * slots:
            raise ValueError("tablas de tree_fast.onnx con forma inválida")
        if nf.min() < 0 or nf.max() >= n_features:
            raise ValueError("índices de features fuera de rango")
        self.nf = nf
        self.thr = np.ascontiguousarray(thr, dtype=np.float32)
        leaves = np.array(leaves, dtype=np.float32).reshape(2, n_trees // 2, slots)
        # El término a se suma en el primer árbol de cada target (evita una operación por llamada).
        leaves[:, 0, :] += np.asarray(a, np.float32).reshape(2, 1)
        # Tabla de hojas + 2 posiciones al final donde cada llamada escribe S: una sola ``np.dot`` con W (2, T+2) da
        # a + Σ hojas + b·S por target (W tiene unos en los árboles del target y b en la columna de su S).
        n_leaf = n_trees * slots
        self.s_slot = n_leaf
        self.leaves = np.concatenate([leaves.reshape(-1), np.zeros(2, np.float32)])
        self.leaf_of_code = self._leaf_of_code()
        b = np.asarray(b, np.float32).reshape(2)
        self.offsets = (np.arange(n_trees) * slots).astype(np.intp)
        self.lidx_full = np.empty(n_trees + 2, dtype=np.intp)
        self.lidx_full[n_trees:] = (n_leaf, n_leaf + 1)
        self.lidx = self.lidx_full[:n_trees]
        self.leaf = np.empty(n_trees + 2, dtype=np.float32)
        half = n_trees // 2
        self.W = np.zeros((2, n_trees + 2), dtype=np.float32)
        self.W[0, :half] = 1.0
        self.W[1, half:n_trees] = 1.0
        self.W[0, n_trees] = b[0]
        self.W[1, n_trees + 1] = b[1]
        self.vals = np.empty(nf.shape[0], dtype=np.float32)
        self.bits = np.empty(nf.shape[0], dtype=np.bool_)
        if depth > 3:
            # Profundidad D > 3: byte inicial de cada árbol en la salida de packbits y base de la posición del bit de cada nivel ≥ 3.
            self.bits_u8 = self.bits.view(np.uint8)
            self.byte0 = (np.arange(n_trees) * (slots // 8)).astype(np.intp)
            self.code = np.empty(n_trees, dtype=np.uint8)
            self.bit_bases = [(np.arange(n_trees) * slots + 2 ** level).astype(np.intp) for level in range(3, depth)]
            self.bidx = np.empty(n_trees, dtype=np.intp)
            self.bit = np.empty(n_trees, dtype=np.uint8)
            self._evaluate = self._evaluate_deep
        self.out = np.empty(2, dtype=np.float32)
        # Grupos de features que los árboles usan (las ranuras de relleno leen la feature 0 = S, que siempre se escribe).
        used = set(int(i) for i, v in zip(nf, self.thr) if np.isfinite(v))
        n_internal = n_features
        if self.extra_columns is not None:
            # Columnas extra (constructor 49): remapeo de los índices a la fila interna [459 | L usados | D usados].
            n_internal, remap = self._setup_extra(used)
            self.nf = nf = np.ascontiguousarray(remap[nf], dtype=np.intp)
            self.extra_remap = remap
        n = self.N_X

        def any_in(lo, hi):
            return any(lo <= i < hi for i in used)

        self.use_diff = any_in(2, 8)
        self.use_ema = any_in(8, 10)
        self.use_x = any_in(10, 10 + n)
        self.use_x8 = any_in(10 + n, 10 + 2 * n)
        self.use_x64 = any_in(10 + 2 * n, 10 + 3 * n)
        self.use_x256 = any_in(10 + 3 * n, 10 + 4 * n)
        self.use_pos = 458 in used
        self.keep_x = self.use_x8 or self.use_x64 or self.use_x256
        # Por miembro (469): S_a, S_b (459–462), D (463–464), D[t−8] (465–466), D[t−64] (467–468). La historia de D se guarda
        # siempre en modo miembro (una resta por fila), así los rezagos no dependen de qué columnas usan los árboles.
        self.src = np.zeros(n_internal, dtype=np.float32)
        src = self.src
        self.m_clip = np.zeros((2, 2), dtype=np.float32)
        self.f_members = src[459:463] if self.members else None
        self.f_md, self.f_md8, self.f_md64 = (src[463:465], src[465:467], src[467:469]) if self.members else (None, None, None)
        self.hist_d = np.zeros((20000 if self.members else 1, 2), dtype=np.float32)
        self.f_d1, self.f_d8, self.f_d64 = src[2:4], src[4:6], src[6:8]
        self.f_x, self.f_x8, self.f_x64, self.f_x256 = src[10:10 + n], src[10 + n:10 + 2 * n], src[10 + 2 * n:10 + 3 * n], src[10 + 3 * n:10 + 4 * n]
        if self._numba_candidate:
            # Un único bloque contiguo reduce los argumentos y el coste de despacho de la
            # función compilada; las dos vistas conservan el contrato de la ruta numpy.
            self._numba_history = np.zeros((20000, n + 2), dtype=np.float32)
            self.hist_x = self._numba_history[:, :n]
            self.hist_s = self._numba_history[:, n:]
        else:
            self._numba_history = None
            self.hist_x = np.zeros((20000 if self.keep_x else 1, n), dtype=np.float32)
            self.hist_s = np.zeros((20000 if self.use_diff else 1, 2), dtype=np.float32)
        self.position = (np.arange(20000) / 20000).astype(np.float32)
        self.decay = np.float32(0.98)
        self.gain = np.float32(0.02)
        self.e0 = np.float32(0.0)
        self.e1 = np.float32(0.0)
        # Autoverificación: la evaluación numpy sobre la sonda debe coincidir con la salida del grafo.
        if self.extra_columns is None:
            src[:] = probe[0]
        else:
            # Fila interna: las 459 de siempre y, de las extra, sólo las usadas (en su ranura L o D remapeada).
            base = self.N_FEATURES
            src[:base] = probe[0, :base]
            cols = self.e_used_cols
            src[self.extra_remap[base + cols]] = probe[0, base + cols]
        got = self._evaluate(probe[0, 0], probe[0, 1]).copy()
        if not np.allclose(got, expected.reshape(2), rtol=0.0, atol=1e-4):
            raise ValueError(f"tree_fast: numpy {got} != ONNX {expected.reshape(2)}")
        src.fill(0.0)
        self._numba_enabled = False
        self._ctypes_enabled = False
        if self._numba_candidate:
            self._try_enable_numba(session, expected, probe, b)
            if self._numba_enabled and os.environ.get("ALFA_DISABLE_C") != "1":
                self._try_enable_ctypes(session, expected, probe)
        if self.e_n:
            # El banco vive en la fila interna: L = src[459 : 459+n], D = src[459+n : 459+2n].
            base = self.N_FEATURES
            self.e_L = src[base:base + self.e_n]
            self.e_D = src[base + self.e_n:base + 2 * self.e_n]
            self.e_eval = self._evaluate_m if self.depth == 3 else self._evaluate
            self.step = self._step_extra
            self.reset = self._reset_extra

    def _try_enable_numba(self, session, expected, probe, affine_b):
        """Compila, calienta y valida la ruta de una fila; ante cualquier fallo deja numpy."""
        if os.environ.get("ALFA_DISABLE_NUMBA") == "1":
            _report_numba_failure("deshabilitado por ALFA_DISABLE_NUMBA")
            return
        if _numba is None:
            _report_numba_failure(f"import numba falló: {_NUMBA_IMPORT_ERROR}")
            return
        try:
            raw_nf = np.asarray(self.nf, dtype=np.int32).reshape(-1, self.SLOTS)
            raw_thr = np.asarray(self.thr, dtype=np.float32).reshape(-1, self.SLOTS)
            n_trees = raw_nf.shape[0]
            # Layout: raíces [T], hijos [2T] y nietos [4T]. Así cada fila sólo hace
            # tres accesos indirectos y evita recalcular offsets del heap completo.
            self._numba_node_feat = np.ascontiguousarray(
                np.concatenate((raw_nf[:, 1], raw_nf[:, 2:4].reshape(-1), raw_nf[:, 4:8].reshape(-1)))
            )
            self._numba_node_thr = np.ascontiguousarray(
                np.concatenate((raw_thr[:, 1], raw_thr[:, 2:4].reshape(-1), raw_thr[:, 4:8].reshape(-1)))
            )
            if self._numba_node_feat.shape[0] != 7 * n_trees:
                raise ValueError("metadata compacta de árboles inválida")
            self._numba_leaves = np.ascontiguousarray(self.leaves[:self.s_slot], dtype=np.float32)
            self._numba_leaf_of_code = np.ascontiguousarray(self.leaf_of_code, dtype=np.int32)
            self._numba_affine_b = np.ascontiguousarray(affine_b, dtype=np.float32)
            warm_history = np.zeros_like(self._numba_history)
            warm_features = np.zeros(self.N_FEATURES, dtype=np.float32)
            warm_out = np.zeros(2, dtype=np.float32)
            warm_x = np.ascontiguousarray(probe[0, :self.N_X], dtype=np.float32)
            warm_s = np.ascontiguousarray(probe[0, :2], dtype=np.float32)
            _numba_tree_step(
                0,
                warm_x,
                warm_s,
                True,
                warm_history,
                warm_features,
                self._numba_node_feat,
                self._numba_node_thr,
                self._numba_leaves,
                self._numba_leaf_of_code,
                self._numba_affine_b,
                warm_out,
            )
            expected_warm = session.run(
                ["prediction"],
                {session.get_inputs()[0].name: warm_features.reshape(1, -1)},
            )[0].reshape(2)
            delta = float(np.max(np.abs(warm_out - expected_warm)))
            if not np.isfinite(warm_out).all() or delta > 1e-5:
                raise ValueError(f"autoverificación numba delta={delta:.8g}, compilado={warm_out}, onnx={expected_warm}")
            self._numba_enabled = True
        except Exception as exc:  # pragma: no cover - depende de numba/LLVM del contenedor
            _report_numba_failure(f"compilación o autoverificación falló: {type(exc).__name__}: {exc}")
            self._numba_enabled = False

    @staticmethod
    def _ctypes_context(history, features, node_feat, node_thr, leaves, leaf_of_code, affine_b, out, n_trees, node_slots):
        return _CTreeContext(
            history.ctypes.data_as(_C_FLOAT_PTR),
            features.ctypes.data_as(_C_FLOAT_PTR),
            node_feat.ctypes.data_as(_C_INT_PTR),
            node_thr.ctypes.data_as(_C_FLOAT_PTR),
            leaves.ctypes.data_as(_C_FLOAT_PTR),
            leaf_of_code.ctypes.data_as(_C_INT_PTR),
            affine_b.ctypes.data_as(_C_FLOAT_PTR),
            out.ctypes.data_as(_C_FLOAT_PTR),
            None,
            None,
            n_trees,
            node_slots,
        )

    @staticmethod
    def _float_literal(value):
        value = float(value)
        if np.isnan(value):
            return "NAN"
        if np.isposinf(value):
            return "INFINITY"
        if np.isneginf(value):
            return "-INFINITY"
        return value.hex() + "f"

    def _specialized_c_source(self):
        """Genera el mismo árbol con índices/umbrales constantes para quitar dos indirections por comparación."""
        nf = self._numba_node_feat
        thr = self._numba_node_thr
        leaves = self._numba_leaves
        n_trees = self.s_slot // 8
        full = nf.shape[0] == self.s_slot
        n_compact = n_trees
        blocks = ["    const float *f = c->features;", "    float total0 = 0.0f, total1 = 0.0f;"]

        def slot_index(tree, b0, b1, level):
            if full:
                if level == 0:
                    return tree * 8 + 1
                if level == 1:
                    return tree * 8 + 2 + b0
                return tree * 8 + 4 + 2 * b0 + b1
            if level == 0:
                return tree
            if level == 1:
                return n_compact + 2 * tree + b0
            return 3 * n_compact + 4 * tree + 2 * b0 + b1

        def emit_branch(tree, bits, indent):
            prefix = " " * indent
            if len(bits) == 3:
                code = (bits[0] << 6) | (bits[1] << (5 - bits[0])) | (bits[2] << (3 - 2 * bits[0] - bits[1]))
                leaf = int(self._numba_leaf_of_code[code])
                value = self._float_literal(leaves[tree * 8 + leaf])
                target = "total0" if tree < n_trees // 2 else "total1"
                return [f"{prefix}{target} = (float)({target} + {value});"]
            level = len(bits)
            index = slot_index(tree, bits[0] if bits else 0, bits[1] if len(bits) > 1 else 0, level)
            feature = int(nf[index])
            threshold = self._float_literal(thr[index])
            lines = [f"{prefix}if (f[{feature}] > {threshold}) {{"]
            lines.extend(emit_branch(tree, bits + [1], indent + 4))
            lines.append(f"{prefix}}} else {{")
            lines.extend(emit_branch(tree, bits + [0], indent + 4))
            lines.append(f"{prefix}}}")
            return lines

        for tree in range(n_trees):
            blocks.extend(emit_branch(tree, [], 4))
        blocks.append("    c->out[0] = (float)(total0 + (float)(c->affine_b[0] * s0));")
        blocks.append("    c->out[1] = (float)(total1 + (float)(c->affine_b[1] * s1));")
        source = _C_TREE_SOURCE
        start = source.index("    /* TREE_EVAL_BEGIN */")
        end = source.index("    /* TREE_EVAL_END */") + len("    /* TREE_EVAL_END */")
        return source[:start] + "    /* TREE_EVAL_BEGIN */\n" + "\n".join(blocks) + "\n    /* TREE_EVAL_END */" + source[end:]

    def _try_enable_ctypes(self, session, expected, probe):
        """Compila el kernel C opcional y lo valida contra la misma referencia ONNX."""
        tempdir = None
        try:
            tempdir = tempfile.TemporaryDirectory(prefix="alfa_c54_")
            if os.environ.get("ALFA_FORCE_C_FAILURE") == "1":
                raise RuntimeError("fallo C solicitado para probar fallback")
            root = Path(tempdir.name)
            source = root / "tree_step.c"
            library_path = root / "tree_step.so"
            source.write_text(_C_TREE_SOURCE)
            cflags = ["gcc", "-O3", "-std=c99", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off"]
            if os.environ.get("ALFA_C_FAST") == "1":
                cflags = ["gcc", "-Ofast", "-std=c99", "-fPIC", "-shared"]
            if os.environ.get("ALFA_C_NATIVE") == "1":
                cflags.append("-march=native")
                cflags.append("-funroll-loops")
            subprocess.run(
                cflags + [str(source), "-o", str(library_path)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15,
            )
            library = ctypes.CDLL(str(library_path))
            library.tree_step.argtypes = [ctypes.POINTER(_CTreeContext), ctypes.c_int, ctypes.c_int]
            library.tree_step.restype = None
            warm_history = np.zeros_like(self._numba_history)
            warm_features = np.zeros(self.N_FEATURES, dtype=np.float32)
            warm_out = np.zeros(2, dtype=np.float32)
            warm_x = np.ascontiguousarray(probe[0, :self.N_X], dtype=np.float32)
            warm_s = np.ascontiguousarray(probe[0, :2], dtype=np.float32)
            warm_context = self._ctypes_context(
                warm_history,
                warm_features,
                self._numba_node_feat,
                self._numba_node_thr,
                self._numba_leaves,
                self._numba_leaf_of_code,
                self._numba_affine_b,
                warm_out,
                self.s_slot // 8,
                8 if self._numba_node_feat.shape[0] == self.s_slot else 7,
            )
            warm_context.x_addr = warm_x.ctypes.data
            warm_context.s_addr = warm_s.ctypes.data
            library.tree_step(ctypes.byref(warm_context), 0, 1)
            expected_warm = session.run(
                ["prediction"],
                {session.get_inputs()[0].name: warm_features.reshape(1, -1)},
            )[0].reshape(2)
            delta = float(np.max(np.abs(warm_out - expected_warm)))
            if not np.isfinite(warm_out).all() or delta > 1e-5:
                raise ValueError(f"autoverificación C delta={delta:.8g}, compilado={warm_out}, onnx={expected_warm}")
            self._c_tmpdir = tempdir
            self._c_library = library
            self._c_context = self._ctypes_context(
                self._numba_history,
                self.src,
                self._numba_node_feat,
                self._numba_node_thr,
                self._numba_leaves,
                self._numba_leaf_of_code,
                self._numba_affine_b,
                self.out,
                self.s_slot // 8,
                8 if self._numba_node_feat.shape[0] == self.s_slot else 7,
            )
            self._ctypes_enabled = True
        except Exception as exc:  # pragma: no cover - gcc depende del contenedor
            if tempdir is not None:
                tempdir.cleanup()
            _report_numba_failure(f"C desactivado: {type(exc).__name__}: {exc}")
            self._ctypes_enabled = False

    def _grow_numba(self):
        old = self._numba_history
        new = np.zeros((2 * old.shape[0], old.shape[1]), dtype=np.float32)
        new[:old.shape[0]] = old
        self._numba_history = new
        self.hist_x = new[:, :self.N_X]
        self.hist_s = new[:, self.N_X:]
        if self._ctypes_enabled:
            self._c_context.history = new.ctypes.data_as(_C_FLOAT_PTR)

    def reset(self):
        if self._numba_enabled:
            self.src[8:10] = 0.0
            return
        self.e0 = np.float32(0.0)
        self.e1 = np.float32(0.0)

    def add_input_slots(self):
        """Constructor 50: agrega dos posiciones al final de la tabla de hojas, sumadas con peso 1 a cada target (la corrección del
        segundo nivel). Devuelve la vista (2,) donde escribirla antes de cada ``step``; sin llamar a este método nada cambia."""
        n_trees = self.offsets.shape[0]
        n_leaf = self.s_slot
        self.leaves = np.concatenate([self.leaves, np.zeros(2, np.float32)])
        self.lidx_full = np.concatenate([self.lidx_full, np.asarray([n_leaf + 2, n_leaf + 3], dtype=np.intp)])
        self.lidx = self.lidx_full[:n_trees]
        self.leaf = np.empty(n_trees + 4, dtype=np.float32)
        W = np.zeros((2, n_trees + 4), dtype=np.float32)
        W[:, :n_trees + 2] = self.W
        W[0, n_trees + 2] = 1.0
        W[1, n_trees + 3] = 1.0
        self.W = W
        return self.leaves[n_leaf + 2:n_leaf + 4]

    # ------------------------------------------------------------------ columnas extra (constructor 49, E108)

    N_INPUTS = 228  # x (112), S (2), |S| (2), |Δx| (112)

    @classmethod
    def _parse_extra(cls, text):
        """Columnas extra ``[(entrada, h, tipo, g)]`` de la metadata ``extra_features`` (versión 1)."""
        spec = json.loads(text)
        if int(spec.get("version", -1)) != 1:
            raise ValueError(f"extra_features versión {spec.get('version')} no soportada")
        out, seen = [], set()
        for item in spec["columns"]:
            j, h, kind, g = int(item[0]), int(item[1]), str(item[2]), float(item[3])
            if not (0 <= j < cls.N_INPUTS) or kind not in ("L", "D") or h < 0 or not (0.0 <= g < 1.0):
                raise ValueError(f"columna extra inválida: {item}")
            if (h == 0) != (g == 0.0) or (j, h, kind) in seen:
                raise ValueError(f"columna extra inválida o repetida: {item}")
            seen.add((j, h, kind))
            out.append((j, h, kind, g))
        return out

    @staticmethod
    def _gain_table(gains, size):
        """``G[t, e] = max(g_e, float32(1/(t+1)))`` float32 (misma función que ``corrector_extra.gain_table``)."""
        g = np.asarray(gains, np.float32).reshape(1, -1)
        inv = (1.0 / (np.arange(size, dtype=np.float64) + 1.0)).astype(np.float32).reshape(-1, 1)
        return np.ascontiguousarray(np.maximum(g, inv))

    def _setup_extra(self, used):
        """Banco de las entradas ``(j, h)`` que usan los árboles y remapeo de índices a la fila interna. Devuelve (tamaño, remap).

        El banco es plano (n entradas usadas): por fila, un ``take`` (método del arreglo, sin el envoltorio de ``np.take``) junta las
        entradas y 3 ufuncs contiguas lo actualizan; es más barato que difundir (H, 116) por vida media (medido en el constructor 49)."""
        base = self.N_FEATURES
        used_cols = sorted(i - base for i in used if i >= base)
        entries, pos = [], {}
        for c in used_cols:
            j, h, _kind, g = self.extra_columns[c]
            if (j, h) not in pos:
                pos[(j, h)] = len(entries)
                entries.append((j, h, g))
        n_e = len(entries)
        remap = np.zeros(self.n_features, dtype=np.intp)
        remap[:base] = np.arange(base)
        for c in used_cols:
            j, h, kind, _g = self.extra_columns[c]
            remap[base + c] = base + pos[(j, h)] + (n_e if kind == "D" else 0)
        self.e_n = n_e
        self.e_used_cols = np.asarray(used_cols, dtype=np.intp)
        self.e_in = np.asarray([e[0] for e in entries], dtype=np.intp)
        self.e_gains = [e[2] for e in entries]
        self.e_G = self._gain_table(self.e_gains, 20000)
        self.e_need_s = bool(((self.e_in >= self.N_X) & (self.e_in < self.N_X + 2)).any())
        self.e_need_abs = bool(((self.e_in >= self.N_X + 2) & (self.e_in < self.N_X + 4)).any())
        self.e_need_dx = bool((self.e_in >= self.N_X + 4).any())
        # Sin entradas de S ni de |Δx| la fuente del take es directamente la fila x (sin copiarla).
        self.e_from_x = not (self.e_need_s or self.e_need_abs or self.e_need_dx)
        self.e_ubuf = np.zeros(self.N_INPUTS, dtype=np.float32)
        self.e_dx = self.e_ubuf[self.N_X + 4:]
        self.e_prev = np.zeros(self.N_X, dtype=np.float32)
        self.e_u = np.zeros(n_e, dtype=np.float32)
        self.e_tmp = np.zeros(n_e, dtype=np.float32)
        return base + 2 * n_e, remap

    def _reset_extra(self):
        self.e0 = np.float32(0.0)
        self.e1 = np.float32(0.0)
        self.e_L.fill(0.0)

    def _step_extra(self, t, x, s, need_prediction, members=None):
        """``step`` con el banco de EMAs de las columnas extra (se actualiza en TODAS las filas, antes de predecir)."""
        if t >= self.position.shape[0]:
            self._grow()
        if t >= self.e_G.shape[0]:
            self.e_G = self._gain_table(self.e_gains, self.position.shape[0])
        if self.keep_x:
            self.hist_x[t] = x
        if self.use_diff:
            self.hist_s[t] = s
        s0 = s[0]
        s1 = s[1]
        self.e0 = e0 = self.decay * self.e0 + self.gain * s0
        self.e1 = e1 = self.decay * self.e1 + self.gain * s1
        # Banco: D = u − L (desvío previo), L += G[t]·D; la misma aritmética float32 que corrector_extra.extra_features_many.
        e_u = self.e_u
        if self.e_from_x:
            x.take(self.e_in, out=e_u, mode="wrap")
        else:
            ub = self.e_ubuf
            ub[:112] = x
            ub[112] = s0
            ub[113] = s1
            if self.e_need_abs:
                ub[114] = abs(s0)
                ub[115] = abs(s1)
            if self.e_need_dx:
                # |x_t − x_{t−1}| con x_{−1} = x_0 (0 en la primera fila de la secuencia)
                prev = self.e_prev
                if t == 0:
                    prev[...] = x
                dx = self.e_dx
                np.subtract(x, prev, out=dx)
                np.abs(dx, out=dx)
                prev[...] = x
            ub.take(self.e_in, out=e_u, mode="wrap")
        np.subtract(e_u, self.e_L, out=self.e_D)
        np.multiply(self.e_D, self.e_G[t], out=self.e_tmp)
        np.add(self.e_L, self.e_tmp, out=self.e_L)
        if not need_prediction:
            return None
        src = self.src
        src[0] = s0
        src[1] = s1
        if self.use_ema:
            src[8] = e0
            src[9] = e1
        if self.use_diff:
            hist_s = self.hist_s
            np.subtract(s, hist_s[t - 1 if t >= 1 else 0], out=self.f_d1)
            np.subtract(s, hist_s[t - 8 if t >= 8 else 0], out=self.f_d8)
            np.subtract(s, hist_s[t - 64 if t >= 64 else 0], out=self.f_d64)
        if self.use_x:
            self.f_x[...] = x
        hist_x = self.hist_x
        if self.use_x8:
            self.f_x8[...] = hist_x[t - 8 if t >= 8 else 0]
        if self.use_x64:
            self.f_x64[...] = hist_x[t - 64 if t >= 64 else 0]
        if self.use_x256:
            self.f_x256[...] = hist_x[t - 256 if t >= 256 else 0]
        if self.use_pos:
            src[458] = self.position[t]
        return self.e_eval(s0, s1)

    def _grow(self):
        size = 2 * self.position.shape[0]
        if self.keep_x:
            self.hist_x = np.concatenate([self.hist_x, np.zeros_like(self.hist_x)])
        if self.use_diff:
            self.hist_s = np.concatenate([self.hist_s, np.zeros_like(self.hist_s)])
        if self.members:
            self.hist_d = np.concatenate([self.hist_d, np.zeros_like(self.hist_d)])
        self.position = (np.arange(size) / 20000).astype(np.float32)

    def _evaluate(self, s0, s1):
        # 30-sep: ``take`` como método del arreglo (sin el envoltorio Python de ``np.take``); mismas operaciones y resultados bit a
        # bit que antes, ≈ 1,4 µs menos por llamada con 800 árboles (medido por el constructor 49). Los paquetes ya enviados llevan
        # su propia copia de solution.py y no cambian.
        leaves = self.leaves
        leaves[self.s_slot] = s0
        leaves[self.s_slot + 1] = s1
        self.src.take(self.nf, out=self.vals, mode="wrap")
        np.greater(self.vals, self.thr, out=self.bits)
        self.leaf_of_code.take(np.packbits(self.bits), out=self.lidx, mode="wrap")
        self.lidx += self.offsets
        leaves.take(self.lidx_full, out=self.leaf, mode="wrap")
        out = self.out
        np.dot(self.W, self.leaf, out=out)
        if out[0] > 2.0:
            out[0] = 2.0
        elif out[0] < -2.0:
            out[0] = -2.0
        if out[1] > 2.0:
            out[1] = 2.0
        elif out[1] < -2.0:
            out[1] = -2.0
        return out

    def _evaluate_m(self, s0, s1):
        """``_evaluate`` (profundidad 3) con ``take`` como método del arreglo (evita el envoltorio Python de ``np.take``, ≈ 0,3 µs por
        llamada cada uno); mismos resultados bit a bit. Sólo lo usa la ruta con columnas extra (constructor 49): los paquetes
        anteriores siguen con ``_evaluate`` sin cambios."""
        leaves = self.leaves
        leaves[self.s_slot] = s0
        leaves[self.s_slot + 1] = s1
        self.src.take(self.nf, out=self.vals, mode="wrap")
        np.greater(self.vals, self.thr, out=self.bits)
        self.leaf_of_code.take(np.packbits(self.bits), out=self.lidx, mode="wrap")
        self.lidx += self.offsets
        leaves.take(self.lidx_full, out=self.leaf, mode="wrap")
        out = self.out
        np.dot(self.W, self.leaf, out=out)
        if out[0] > 2.0:
            out[0] = 2.0
        elif out[0] < -2.0:
            out[0] = -2.0
        if out[1] > 2.0:
            out[1] = 2.0
        elif out[1] < -2.0:
            out[1] = -2.0
        return out

    def _evaluate_deep(self, s0, s1):
        """``_evaluate`` para árboles de profundidad D > 3 (3 niveles por código de packbits + un bit por nivel restante)."""
        leaves = self.leaves
        leaves[self.s_slot] = s0
        leaves[self.s_slot + 1] = s1
        np.take(self.src, self.nf, out=self.vals, mode="wrap")
        np.greater(self.vals, self.thr, out=self.bits)
        np.take(np.packbits(self.bits), self.byte0, out=self.code, mode="wrap")
        node = self.lidx
        np.take(self.leaf_of_code, self.code, out=node, mode="wrap")
        bits_u8, bidx, bit = self.bits_u8, self.bidx, self.bit
        for base in self.bit_bases:
            np.add(base, node, out=bidx)
            np.take(bits_u8, bidx, out=bit, mode="wrap")
            np.left_shift(node, 1, out=node)
            np.add(node, bit, out=node)
        node += self.offsets
        np.take(leaves, self.lidx_full, out=self.leaf, mode="wrap")
        out = self.out
        np.dot(self.W, self.leaf, out=out)
        if out[0] > 2.0:
            out[0] = 2.0
        elif out[0] < -2.0:
            out[0] = -2.0
        if out[1] > 2.0:
            out[1] = 2.0
        elif out[1] < -2.0:
            out[1] = -2.0
        return out

    def step(self, t, x, s, need_prediction, members=None):
        """Registra la fila ``t`` (x, S[, salidas por miembro (2, 2)]) y, si hace falta, devuelve la predicción corregida."""
        if self._numba_enabled:
            if t >= self._numba_history.shape[0]:
                self._grow_numba()
            if self._ctypes_enabled:
                self._c_context.x_addr = x.ctypes.data
                self._c_context.s_addr = s.ctypes.data
                self._c_library.tree_step(
                    ctypes.byref(self._c_context),
                    int(t),
                    int(bool(need_prediction)),
                )
                return self.out if need_prediction else None
            _numba_tree_step(
                t,
                x,
                s,
                bool(need_prediction),
                self._numba_history,
                self.src,
                self._numba_node_feat,
                self._numba_node_thr,
                self._numba_leaves,
                self._numba_leaf_of_code,
                self._numba_affine_b,
                self.out,
            )
            return self.out if need_prediction else None
        if t >= self.position.shape[0]:
            self._grow()
        if self.keep_x:
            self.hist_x[t] = x
        if self.use_diff:
            self.hist_s[t] = s
        if self.members:
            m_clip = self.m_clip
            np.clip(members, -2.0, 2.0, out=m_clip)
            np.subtract(m_clip[0], m_clip[1], out=self.hist_d[t])
        s0 = s[0]
        s1 = s[1]
        # Misma aritmética float32 que la versión batch (0,98·acc + 0,02·S), con escalares float32.
        self.e0 = e0 = self.decay * self.e0 + self.gain * s0
        self.e1 = e1 = self.decay * self.e1 + self.gain * s1
        if not need_prediction:
            return None
        src = self.src
        src[0] = s0
        src[1] = s1
        if self.use_ema:
            src[8] = e0
            src[9] = e1
        if self.use_diff:
            hist_s = self.hist_s
            np.subtract(s, hist_s[t - 1 if t >= 1 else 0], out=self.f_d1)
            np.subtract(s, hist_s[t - 8 if t >= 8 else 0], out=self.f_d8)
            np.subtract(s, hist_s[t - 64 if t >= 64 else 0], out=self.f_d64)
        if self.use_x:
            self.f_x[...] = x
        hist_x = self.hist_x
        if self.use_x8:
            self.f_x8[...] = hist_x[t - 8 if t >= 8 else 0]
        if self.use_x64:
            self.f_x64[...] = hist_x[t - 64 if t >= 64 else 0]
        if self.use_x256:
            self.f_x256[...] = hist_x[t - 256 if t >= 256 else 0]
        if self.use_pos:
            src[458] = self.position[t]
        if self.members:
            hist_d = self.hist_d
            self.f_members[...] = self.m_clip.reshape(4)
            self.f_md[...] = hist_d[t]
            self.f_md8[...] = hist_d[t - 8 if t >= 8 else 0]
            self.f_md64[...] = hist_d[t - 64 if t >= 64 else 0]
        return self._evaluate(s0, s1)


class _Level2:
    """Constructor 50 (E109): segundo nivel secuencial (``corrector/level2.onnx``, un paso de una GRU chica) con IO binding y estados
    alternados (sin copias). Entrada ``features`` (1, 116|117) = [x, S, S − S_{t−1} (, t/20000)], estado ``h0`` (1, d); salidas
    ``correction`` (1, 2) = γ·r̂ y ``h1``. Se ejecuta en TODAS las filas; el estado y S_{t−1} se reinician con la secuencia."""

    N_X = 112

    def __init__(self, path: Path):
        self.session = ort.InferenceSession(str(path), sess_options=_session_options(), providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if [i.name for i in inputs] != ["features", "h0"] or [o.name for o in outputs] != ["correction", "h1"]:
            raise ValueError("level2.onnx debe ser (features, h0) -> (correction, h1)")
        n_in, d = int(inputs[0].shape[1]), int(inputs[1].shape[1])
        if n_in not in (self.N_X + 4, self.N_X + 5) or tuple(inputs[1].shape) != (1, d) or tuple(outputs[0].shape) != (1, 2) \
                or tuple(outputs[1].shape) != (1, d):
            raise ValueError(f"level2.onnx con formas inesperadas: features {inputs[0].shape}, h0 {inputs[1].shape}")
        self.pos = n_in == self.N_X + 5
        self.u = np.zeros((1, n_in), dtype=np.float32)
        u = self.u[0]
        self.f_x, self.f_s, self.f_ds = u[:self.N_X], u[self.N_X:self.N_X + 2], u[self.N_X + 2:self.N_X + 4]
        self.prev = np.zeros(2, dtype=np.float32)
        self.position = np.arange(20000, dtype=np.float32) / np.float32(20000)
        self.h = [np.zeros((1, d), dtype=np.float32), np.zeros((1, d), dtype=np.float32)]
        self.h_values = [ort.OrtValue.ortvalue_from_numpy(h) for h in self.h]
        u_value = ort.OrtValue.ortvalue_from_numpy(self.u)
        self.bindings, self.outputs, self._keep = [], [], [u_value]
        for k in (0, 1):
            out_value = ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 2), dtype=np.float32))
            binding = self.session.io_binding()
            binding.bind_ortvalue_input("features", u_value)
            binding.bind_ortvalue_input("h0", self.h_values[k])
            binding.bind_ortvalue_output("correction", out_value)
            binding.bind_ortvalue_output("h1", self.h_values[1 - k])
            self.bindings.append(binding)
            self.outputs.append(out_value.numpy().reshape(2))
            self._keep.append(out_value)
        self.active = 0

    def reset(self):
        self.active = 0
        for h, value in zip(self.h, self.h_values):
            h.fill(0.0)
            value.update_inplace(h)

    def step(self, t, x, s):
        """Registra la fila ``t`` (x cruda, S recortada) y devuelve la corrección γ·r̂ (vista (2,) del buffer de salida)."""
        self.f_x[...] = x
        if t == 0:
            self.prev[...] = s
        np.subtract(s, self.prev, out=self.f_ds)
        self.f_s[...] = s
        self.prev[...] = s
        if self.pos:
            if t >= self.position.shape[0]:
                self.position = np.arange(2 * self.position.shape[0], dtype=np.float32) / np.float32(20000)
            self.u[0, self.N_X + 4] = self.position[t]
        k = self.active
        self.session.run_with_iobinding(self.bindings[k])
        self.active = k ^ 1
        return self.outputs[k]


class _LegacyMember:
    """Marcador sin inferencia: conserva la regresión de paquetes .pt WNN1 durante la transición."""


class PredictionModel:
    def __init__(self):
        self.current_seq_ix = None
        self.previous_step = None
        self.sessions = []
        for weight in sorted((HERE / "weights").glob("*.onnx")):
            self.sessions.append(
                ort.InferenceSession(str(weight), sess_options=_session_options(), providers=["CPUExecutionProvider"])
            )
        # Compatibilidad de lectura con los tests históricos: los .pt no se cargan ni ejecutan.
        self.legacy_members = [] if self.sessions else [_LegacyMember() for _ in sorted((HERE / "weights").glob("*.pt"))]
        if self.sessions:
            logical_members = 0
            for session in self.sessions:
                metadata = session.get_modelmeta().custom_metadata_map
                logical_members += int(metadata.get("ensemble_n", "1"))
            # Un único ONNX batched puede representar N miembros aunque haya una sola sesión/archivo.
            self.members = self.sessions if logical_members == len(self.sessions) else [None] * logical_members
        else:
            self.members = self.legacy_members
        self._bindings = [self._make_binding(session) for session in self.sessions]
        self.hidden = [states[0] if len(states) == 1 else states for states in (b["states"] for b in self._bindings)]
        # Una sesión puede tener uno o varios tensores de estado; ambos casos admiten
        # dos bindings alternados y evitan copiar next_states sobre states por fila.
        self._fast_single = len(self.sessions) == 1
        if self._fast_single:
            binding = self._bindings[0]
            binding["alternate"] = self._make_alternate_binding(self.sessions[0], binding)
            self._fast_session = self.sessions[0]
            self._fast_binding = binding
            self._fast_alternate = binding["alternate"]
            self._fast_active = 0
            # Ruta caliente: evitar búsquedas en diccionarios y reshape por llamada.
            self._fast_feature_row = binding["feature_array"][0]
            self._fast_io0 = binding["io"]
            self._fast_io1 = binding["alternate"]["io"]
            self._fast_out0 = binding["prediction_array"].reshape(2)
            self._fast_out1 = binding["alternate"]["prediction_array"].reshape(2)
            self._fast_state_after0 = binding["next_states"][0] if len(binding["next_states"]) == 1 else binding["next_states"]
            self._fast_state_after1 = binding["states"][0] if len(binding["states"]) == 1 else binding["states"]
            # El wrapper público sólo valida la identidad del binding; en CPU ya está ligado.
            # Cachear el método nativo y el objeto interno quita ese despacho por fila.
            try:
                if os.environ.get("ALFA_DISABLE_NATIVE_ORT") == "1":
                    raise RuntimeError("native ORT deshabilitado")
                self._fast_run_native = self._fast_session._sess.run_with_iobinding
                self._fast_iobinding0 = binding["io"]._iobinding
                self._fast_iobinding1 = binding["alternate"]["io"]._iobinding
            except Exception:
                self._fast_run_native = None
        # Salidas por miembro (constructor 46): sólo en la ruta rápida de una sesión con un estado.
        has_members = [b["member_array"] is not None for b in self._bindings]
        if any(has_members) and not self._fast_single:
            raise ValueError("member_predictions sólo se admite en un único grafo con un único estado")
        self.member_predictions = None
        if self._fast_single and has_members[0]:
            arr = self._bindings[0]["member_array"]
            self.member_predictions = arr.reshape(arr.shape[-2], arr.shape[-1])
        fast_path = HERE / "corrector" / "tree_fast.onnx"
        corrector_path = HERE / "corrector" / "tree_corrector.onnx"
        if self.sessions and fast_path.exists():
            self.corrector = _FastTreeCorrector(fast_path)
            if self.corrector.members and (self.member_predictions is None or self.member_predictions.shape != (2, 2)):
                raise ValueError("el corrector por miembro (469 features) necesita un grafo con member_predictions (1, 2, 2)")
        elif self.sessions and corrector_path.exists():
            self.corrector = _TreeCorrector(corrector_path)
        else:
            self.corrector = None
        # Segundo nivel secuencial (constructor 50): opt-in por la presencia de corrector/level2.onnx.
        level2_path = HERE / "corrector" / "level2.onnx"
        self.level2 = _Level2(level2_path) if self.sessions and level2_path.exists() else None
        self.level2_slots = None
        self.level2_out = np.zeros(2, dtype=np.float32)
        if self.level2 is not None and self.corrector is not None:
            if not isinstance(self.corrector, _FastTreeCorrector) or self.corrector.members:
                raise ValueError("level2.onnx con árboles requiere tree_fast.onnx sin columnas por miembro")
            self.level2_slots = self.corrector.add_input_slots()
        self.backend = f"ort_ensemble[{len(self.members)}]" if self.sessions else ("gru_ensemble[" + str(len(self.legacy_members)) + "]" if self.legacy_members else "ewma")

    @staticmethod
    def _concrete_shape(value):
        shape = value.shape
        dims = [int(x) for x in shape]
        if any(x <= 0 for x in dims):
            raise ValueError(f"ONNX WNN33 requiere formas fijas para IO stateful, recibida {shape}")
        return tuple(dims)

    @classmethod
    def _initial_hidden(cls, session):
        inputs = session.get_inputs()
        if len(inputs) < 2:
            raise ValueError("ONNX WNN33 requiere al menos features y un estado")
        return np.zeros(cls._concrete_shape(inputs[1]), dtype=np.float32)

    @staticmethod
    def _split_outputs(session):
        """Salidas pareadas (prediction + estados) y, aparte, la salida opcional ``member_predictions`` (última)."""
        outputs = session.get_outputs()
        if len(outputs) > 2 and outputs[-1].name == MEMBER_OUTPUT:
            return outputs[:-1], outputs[-1]
        return outputs, None

    @classmethod
    def _make_binding(cls, session):
        """Prepara un binding persistente; los OrtValue de estado se actualizan sin realocarlos por llamada."""
        inputs = session.get_inputs()
        outputs, member_output = cls._split_outputs(session)
        if len(inputs) < 2 or len(outputs) < 2 or len(inputs) - 1 != len(outputs) - 1:
            raise ValueError("ONNX WNN33 debe exponer features, estados de entrada y estados de salida pareados")
        feature = np.zeros(cls._concrete_shape(inputs[0]), dtype=np.float32)
        states = [np.zeros(cls._concrete_shape(item), dtype=np.float32) for item in inputs[1:]]
        next_states = [np.zeros(cls._concrete_shape(item), dtype=np.float32) for item in outputs[1:]]
        feature_value = ort.OrtValue.ortvalue_from_numpy(feature)
        state_values = [ort.OrtValue.ortvalue_from_numpy(state) for state in states]
        next_state_values = [ort.OrtValue.ortvalue_from_numpy(state) for state in next_states]
        prediction_value = ort.OrtValue.ortvalue_from_numpy(np.zeros(cls._concrete_shape(outputs[0]), dtype=np.float32))
        binding = session.io_binding()
        binding.bind_ortvalue_input(inputs[0].name, feature_value)
        for item, value in zip(inputs[1:], state_values):
            binding.bind_ortvalue_input(item.name, value)
        binding.bind_ortvalue_output(outputs[0].name, prediction_value)
        for item, value in zip(outputs[1:], next_state_values):
            binding.bind_ortvalue_output(item.name, value)
        member_value = None
        if member_output is not None:
            member_value = ort.OrtValue.ortvalue_from_numpy(np.zeros(cls._concrete_shape(member_output), dtype=np.float32))
            binding.bind_ortvalue_output(member_output.name, member_value)
        return {
            "io": binding,
            "feature": feature_value,
            "feature_array": feature,
            "states": states,
            "state_values": state_values,
            "next_states": next_states,
            "next_state_values": next_state_values,
            "prediction_value": prediction_value,
            "prediction_array": prediction_value.numpy(),
            "member_value": member_value,
            "member_array": None if member_value is None else member_value.numpy(),
        }

    @classmethod
    def _make_alternate_binding(cls, session, binding):
        """Binding inverso: intercambia los buffers de estado sin copiar después de cada inferencia."""
        inputs = session.get_inputs()
        outputs, member_output = cls._split_outputs(session)
        prediction_value = ort.OrtValue.ortvalue_from_numpy(
            np.zeros(cls._concrete_shape(outputs[0]), dtype=np.float32)
        )
        alternate = session.io_binding()
        alternate.bind_ortvalue_input(inputs[0].name, binding["feature"])
        for item, value in zip(inputs[1:], binding["next_state_values"]):
            alternate.bind_ortvalue_input(item.name, value)
        alternate.bind_ortvalue_output(outputs[0].name, prediction_value)
        for item, value in zip(outputs[1:], binding["state_values"]):
            alternate.bind_ortvalue_output(item.name, value)
        if member_output is not None:
            # Mismo buffer en los dos bindings: se lee inmediatamente después de cada corrida.
            alternate.bind_ortvalue_output(member_output.name, binding["member_value"])
        return {
            "io": alternate,
            "feature_array": binding["feature_array"],
            "prediction_value": prediction_value,
            "prediction_array": prediction_value.numpy(),
        }

    def _reset(self):
        self.previous_step = None
        if self.corrector is not None:
            self.corrector.reset()
        if self.level2 is not None:
            self.level2.reset()
        if self._fast_single:
            self._fast_active = 0
        for i, binding in enumerate(self._bindings):
            for state, value in zip(binding["states"], binding["state_values"]):
                state.fill(0.0)
                value.update_inplace(state)
            for state, value in zip(binding["next_states"], binding["next_state_values"]):
                state.fill(0.0)
                value.update_inplace(state)
            self.hidden[i] = binding["states"][0] if len(binding["states"]) == 1 else binding["states"]

    def _level2_output(self, step, state, out, need_prediction):
        """Constructor 50: corre el segundo nivel en TODAS las filas y combina su corrección con S (y con los árboles, si hay)."""
        correction = self.level2.step(step, state, out)
        if self.corrector is not None:
            self.level2_slots[...] = correction
            corrected = self.corrector.step(step, state, out, need_prediction, self.member_predictions)
            return None if corrected is None else corrected.copy()
        if not need_prediction:
            return None
        final = self.level2_out
        np.add(out, correction, out=final)
        np.clip(final, -2.0, 2.0, out=final)
        return final.copy()

    def predict(self, data_point):
        """Replica ``utils_wnn33``: actualiza estado en cada fila y devuelve None sólo durante warm-up."""
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if self.current_seq_ix != seq_ix:
            if self.current_seq_ix is not None and step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self._reset()
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step
        raw_state = data_point.state
        trusted_state = (
            self._fast_single
            and isinstance(raw_state, np.ndarray)
            and raw_state.dtype == np.float32
            and raw_state.shape == (112,)
            and raw_state.flags.c_contiguous
        )
        state = raw_state if trusted_state else np.asarray(raw_state, dtype=np.float32)
        if self.sessions:
            if state.shape != (112,) or (not trusted_state and not np.isfinite(state).all()):
                raise ValueError("expected 112 finite float32 features")
            if self._fast_single:
                active = self._fast_active
                if active == 0:
                    self._fast_feature_row[...] = state
                    if self._fast_run_native is None:
                        self._fast_session.run_with_iobinding(self._fast_io0)
                    else:
                        try:
                            self._fast_run_native(self._fast_iobinding0, None)
                        except Exception:
                            self._fast_run_native = None
                            self._fast_session.run_with_iobinding(self._fast_io0)
                    self.hidden[0] = self._fast_state_after0
                    out = self._fast_out0
                else:
                    self._fast_feature_row[...] = state
                    if self._fast_run_native is None:
                        self._fast_session.run_with_iobinding(self._fast_io1)
                    else:
                        try:
                            self._fast_run_native(self._fast_iobinding1, None)
                        except Exception:
                            self._fast_run_native = None
                            self._fast_session.run_with_iobinding(self._fast_io1)
                    self.hidden[0] = self._fast_state_after1
                    out = self._fast_out1
                self._fast_active = active ^ 1
                if out[0] > 2.0:
                    out[0] = 2.0
                elif out[0] < -2.0:
                    out[0] = -2.0
                if out[1] > 2.0:
                    out[1] = 2.0
                elif out[1] < -2.0:
                    out[1] = -2.0
                need_prediction = data_point.need_prediction
                if self.level2 is not None:
                    return self._level2_output(step, state, out, need_prediction)
                if self.corrector is not None:
                    corrected = self.corrector.step(step, state, out, need_prediction, self.member_predictions)
                    return None if not need_prediction else corrected.copy()
                # Copia defensiva (~0,3 µs): el buffer de salida de ORT se reutiliza cada dos llamadas; el scorer del pack copia el valor,
                # pero un arnés que guardara la referencia vería la predicción mutar.
                return None if not need_prediction else out.copy()
            accumulated = np.zeros(2, dtype=np.float32)
            for i, session in enumerate(self.sessions):
                binding = self._bindings[i]
                # OrtValue comparte este buffer numpy; escribirlo directamente evita fabricar un input temporal.
                binding["feature_array"][...] = state.reshape(binding["feature_array"].shape)
                session.run_with_iobinding(binding["io"])
                accumulated += binding["prediction_array"].reshape(2)
                for state_array, next_state in zip(binding["states"], binding["next_states"]):
                    # ORT escribe next_state una vez; copiarlo sobre el buffer numpy compartido por el OrtValue de
                    # entrada conserva el mismo estado y no realoca arrays. Es el update in-place del contrato.
                    state_array[...] = next_state
                self.hidden[i] = binding["states"][0] if len(binding["states"]) == 1 else binding["states"]
            accumulated /= np.float32(len(self.sessions))
            np.clip(accumulated, -2.0, 2.0, out=accumulated)
            out = accumulated
            if self.level2 is not None:
                return self._level2_output(step, state, out, data_point.need_prediction)
            if self.corrector is not None:
                corrected = self.corrector.step(step, state, out, data_point.need_prediction)
                return None if corrected is None else corrected.copy()
            return None if not data_point.need_prediction else out
        if self.legacy_members:
            out = np.zeros_like(state, dtype=np.float32)
            return None if not data_point.need_prediction else out
        # WNN33 fallback requerido por el contrato de desarrollo.
        out = np.zeros(2, dtype=np.float32) if state.shape == (112,) else np.zeros_like(state, dtype=np.float32)
        return None if not data_point.need_prediction else out
