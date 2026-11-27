"""Constructor 49 (E108): features causales de contexto largo para el corrector de árboles.

Las features nuevas se agregan DESPUÉS de las 459 de siempre (``corrector.batch_features``); su presencia la declara la metadata
``extra_features`` del corrector (opt-in: un corrector sin esa clave es exactamente el de antes).

Entradas ``u`` (228 por fila): ``x`` (112), ``S`` (2, la salida del alumno recortada a ±2, la misma que ven las columnas 0–1),
``|S|`` (2) y ``|Δx| = |x_t − x_{t−1}|`` (112, con ``x_{−1} = x_0``: vale 0 en la primera fila). Banco de EMAs con arranque de media expandida: para una entrada ``j`` y una vida media ``h`` (``h = 0`` = media
expandida desde el comienzo de la secuencia):

- ganancia base ``g_h = float32(1 − 2^(−1/h))`` (0 si ``h = 0``); ganancia en el paso t: ``G_t = max(g_h, float32(1/(t+1)))``;
- ``D_t = u_t − L_{t−1}``, ``L_t = L_{t−1} + G_t·D_t`` (float32; ``L_{−1} = 0``, así ``L_0 = u_0``).

Con ``G_t = 1/(t+1)`` al principio, ``L`` es la media expandida hasta que ``1/(t+1)`` cae debajo de ``g_h`` y de ahí en adelante una
EMA de vida media ``h``: no hay sesgo de arranque en cero. Cada entrada del banco ``(j, h)`` da dos features posibles: el nivel
``L_t`` (``kind = "L"``) y el desvío previo ``D_t = u_t − L_{t−1}`` (``kind = "D"``; proporcional a ``u_t − L_t``). Todo es causal:
la fila t sólo usa las filas 0..t de la misma secuencia. La aritmética es float32 elemento a elemento en el mismo orden en la versión
batch (este módulo) y en el paso a paso (``submissions/template_corrector/solution.py``), así que ambas dan los mismos bits.

Bloques del constructor 49 (orden canónico de las 928 columnas extra = orden de ``BLOCK_ORDER``):

- ``s_ema`` (32): entradas S0, S1, |S0|, |S1| × h ∈ {16, 128, 1024, ∞} × {L, D};
- ``x_ema`` (224): x (112) × h ∈ {256, 2048} × L;
- ``x_dev`` (224): x (112) × h ∈ {256, 2048} × D;
- ``x_exp`` (224): x (112) × h = ∞ (media expandida) × {L, D};
- ``x_vol`` (224): |Δx| (112) × h ∈ {256, 2048} × L (volatilidad de contexto largo de cada entrada).
"""
from __future__ import annotations

import json

import numpy as np

N_X = 112
N_INPUTS = 2 * N_X + 4  # x (112), S (2), |S| (2), |Δx| (112)
IN_S = N_X              # 112, 113
IN_ABS_S = N_X + 2      # 114, 115
IN_ABS_DX = N_X + 4     # 116..227
SPEC_VERSION = 1
BLOCK_ORDER = ("s_ema", "x_ema", "x_dev", "x_exp", "x_vol")


def gain_of(h: float) -> float:
    """Ganancia base float32 (como float de Python, exacto) de la vida media ``h`` (0 = media expandida)."""
    if h == 0:
        return 0.0
    return float(np.float32(1.0 - 2.0 ** (-1.0 / float(h))))


def block_columns(name: str) -> list[tuple[int, int, str]]:
    """Columnas ``(entrada, vida media, tipo)`` de un bloque, en su orden canónico."""
    if name == "s_ema":
        return [(j, h, k) for j in (IN_S, IN_S + 1, IN_ABS_S, IN_ABS_S + 1) for h in (16, 128, 1024, 0) for k in ("L", "D")]
    if name == "x_ema":
        return [(j, h, "L") for h in (256, 2048) for j in range(N_X)]
    if name == "x_dev":
        return [(j, h, "D") for h in (256, 2048) for j in range(N_X)]
    if name == "x_exp":
        return [(j, 0, k) for k in ("L", "D") for j in range(N_X)]
    if name == "x_vol":
        return [(IN_ABS_DX + j, h, "L") for h in (256, 2048) for j in range(N_X)]
    raise KeyError(name)


def columns_for(blocks) -> list[tuple[int, int, str]]:
    """Columnas extra de un conjunto de bloques, en el orden canónico (``BLOCK_ORDER``)."""
    blocks = set(blocks)
    unknown = blocks - set(BLOCK_ORDER)
    if unknown:
        raise KeyError(sorted(unknown))
    return [c for b in BLOCK_ORDER if b in blocks for c in block_columns(b)]


ALL_COLUMNS = columns_for(BLOCK_ORDER)  # 928


def block_slices() -> dict[str, slice]:
    """Posición de cada bloque dentro de las 928 columnas de ``ALL_COLUMNS``."""
    out, off = {}, 0
    for b in BLOCK_ORDER:
        n = len(block_columns(b))
        out[b] = slice(off, off + n)
        off += n
    return out


def spec_json(columns) -> str:
    """Metadata ``extra_features`` del corrector: versión y, por columna extra (índice 459 + i), ``[entrada, h, tipo, g]``."""
    cols = [[int(j), int(h), str(k), gain_of(h)] for j, h, k in columns]
    return json.dumps({"version": SPEC_VERSION, "inputs": "x0..x111,S0,S1,absS0,absS1,absdx0..absdx111", "columns": cols},
                      separators=(",", ":"))


def parse_spec(text: str) -> list[tuple[int, int, str, float]]:
    spec = json.loads(text)
    if int(spec.get("version", -1)) != SPEC_VERSION:
        raise ValueError(f"extra_features versión {spec.get('version')} no soportada")
    out = []
    for j, h, k, g in spec["columns"]:
        if not (0 <= int(j) < N_INPUTS) or k not in ("L", "D") or int(h) < 0:
            raise ValueError(f"columna extra inválida: {(j, h, k, g)}")
        if abs(float(g) - gain_of(int(h))) > 0:
            raise ValueError(f"ganancia {g} no coincide con la vida media {h}")
        out.append((int(j), int(h), str(k), float(g)))
    return out


def bank_of(columns):
    """Entradas únicas ``(j, h)`` del banco (orden de primera aparición) y, por columna, (índice de entrada, es_desvío)."""
    entries, pos = [], {}
    col_entry, col_dev = [], []
    for c in columns:
        j, h, k = c[0], c[1], c[2]
        key = (int(j), int(h))
        if key not in pos:
            pos[key] = len(entries)
            entries.append(key)
        col_entry.append(pos[key])
        col_dev.append(k == "D")
    return entries, np.asarray(col_entry, np.int64), np.asarray(col_dev, bool)


def gain_table(gains, T: int) -> np.ndarray:
    """``G`` (T, n) float32: ``G[t, e] = max(g_e, float32(1/(t+1)))`` (misma función en ``solution.py``)."""
    g = np.asarray(gains, np.float32).reshape(1, -1)
    inv = (1.0 / (np.arange(T, dtype=np.float64) + 1.0)).astype(np.float32).reshape(-1, 1)
    return np.maximum(g, inv)


def inputs_of(X: np.ndarray, S: np.ndarray) -> np.ndarray:
    """``u`` (..., T, 228) float32 a partir de ``x`` (..., T, 112) y ``S`` (..., T, 2) (S ya recortada a ±2)."""
    X = np.asarray(X, np.float32)
    S = np.asarray(S, np.float32)
    U = np.empty(X.shape[:-1] + (N_INPUTS,), np.float32)
    U[..., :N_X] = X
    U[..., IN_S:IN_S + 2] = S
    U[..., IN_ABS_S:IN_ABS_S + 2] = np.abs(S)
    U[..., :1, IN_ABS_DX:] = 0.0
    U[..., 1:, IN_ABS_DX:] = np.abs(X[..., 1:, :] - X[..., :-1, :])
    return U


def extra_features_many(Xs, Ss, rows_list, columns=ALL_COLUMNS) -> list[np.ndarray]:
    """Features extra de B secuencias a la vez.

    ``Xs`` (B, T, 112), ``Ss`` (B, T, 2) (S recortada), ``rows_list`` = B arreglos de pasos (sin repetir, en cualquier orden).
    Devuelve B matrices (len(rows_b), len(columns)) float32 en el orden de ``rows_b``. El recorrido es secuencial en t (el mismo
    que el paso a paso) y vectorizado sobre secuencias y entradas del banco.
    """
    Xs = np.asarray(Xs, np.float32)
    B, T = Xs.shape[0], Xs.shape[1]
    entries, col_entry, col_dev = bank_of(columns)
    n_e = len(entries)
    in_idx = np.asarray([e[0] for e in entries], np.int64)
    G = gain_table([gain_of(e[1]) for e in entries], T)
    U = inputs_of(Xs, Ss)
    mark = np.full((B, T), -1, np.int64)
    outs = []
    t_max = 0
    for b, rows in enumerate(rows_list):
        rows = np.asarray(rows, np.int64)
        if len(np.unique(rows)) != len(rows):
            raise ValueError("filas repetidas")
        mark[b, rows] = np.arange(len(rows))
        outs.append(np.empty((len(rows), len(columns)), np.float32))
        if len(rows):
            t_max = max(t_max, int(rows.max()))
    src_col = col_entry + np.where(col_dev, n_e, 0)
    LD = np.zeros((B, 2 * n_e), np.float32)
    L, D = LD[:, :n_e], LD[:, n_e:]
    tmp = np.empty((B, n_e), np.float32)
    any_t = (mark >= 0).any(axis=0)
    for t in range(t_max + 1):
        np.subtract(U[:, t, in_idx], L, out=D)
        np.multiply(D, G[t], out=tmp)
        np.add(L, tmp, out=L)
        if any_t[t]:
            for b in np.flatnonzero(mark[:, t] >= 0):
                outs[b][mark[b, t]] = LD[b, src_col]
    return outs


def extra_features(X, S, rows=None, columns=ALL_COLUMNS) -> np.ndarray:
    """Features extra (len(rows), len(columns)) de UNA secuencia (``rows=None`` = todas las filas)."""
    X = np.asarray(X, np.float32)
    if rows is None:
        rows = np.arange(X.shape[0])
    return extra_features_many(X[None], np.asarray(S, np.float32)[None], [np.asarray(rows, np.int64)], columns)[0]
