"""Rutas y utilidades del constructor 48 (E107: escalar el corrector ajustado en train OOF).

``cache/`` es un enlace al checkout principal (los cachés sobreviven al worktree); ``MAIN`` se deduce de ahí. Reutiliza los cachés del
constructor 47 (S OOF s45 de train, filas de valid) y del constructor 45 (S train-only del par y del single en valid).

Diseño de filas de train ANIDADO: cada secuencia (row group g) ocupa un bloque de ``R_MAX = 2000`` filas de ``F``; las primeras 320
son exactamente la muestra del constructor 47 (``sample_rows`` con semilla [47, g], ordenadas), las 680 siguientes y las 1.000
siguientes salen de una permutación del complemento (semilla [48, g]), cada tramo ordenado. Con R ∈ {320, 1000, 2000} se usan las
primeras R filas de cada bloque (lista de vistas contiguas del memmap: LightGBM las recibe sin copiarlas), así R = 320 reproduce el
orden de filas del constructor 47 y los conjuntos son anidados (320 ⊂ 1000 ⊂ 2000).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = HERE / "cache"
MAIN = Path(os.path.realpath(CACHE)).parents[3]
C47 = MAIN / "agentes/.trabajo/2026-09-29-constructor47/cache"
C45_PREDS = MAIN / "agentes/.trabajo/2026-09-27-constructor45/cache/preds"
PACK = ROOT / "data/raw/wnn33/wnn_connectome_starterpack"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(PACK))

from alfa_connectome.corrector import CLIP, EMA_DECAY, EMA_GAIN, S_LAGS  # noqa: E402

N_TRAIN, N_VALID, T = 10607, 1873, 20000
R_MAX = 2000
R_BASE = 320
TRAIN_ROWS = CACHE / "train_rows"
EVAL_DIR = CACHE / "evalm"   # matrices de evaluación (A_cal | A_dev) por fuente de S
FITS = CACHE / "fits"
VALID_SOURCES = {
    "pair": "pair_s45s42_pred.npy",      # par GRU std s45+s42 int8 train-only (c45): la S del corrector desplegado
    "single": "single_s45_pred.npy",     # single GRU std s45 int8 train-only (c45): alternativa single + corrector grande
    "trio": "trio_s45s43s42_pred.npy",
}


# ----------------------------------------------------------------------------- filas de train

def sample_rows_c47(g: int, R: int = R_BASE) -> np.ndarray:
    """La muestra del constructor 47 (``preparar_train.sample_rows``)."""
    rng = np.random.default_rng([47, int(g)])
    return np.sort(rng.choice(np.arange(99, T), R, replace=False)).astype(np.int32)


def sample_rows_nested(g: int) -> np.ndarray:
    """Las ``R_MAX`` filas del bloque de la secuencia g: [muestra c47 (320) | 680 extra | 1.000 extra], cada tramo ordenado."""
    base = sample_rows_c47(g)
    comp = np.setdiff1d(np.arange(99, T), base)
    perm = np.random.default_rng([48, int(g)]).permutation(comp)
    e1 = np.sort(perm[:1000 - R_BASE])
    e2 = np.sort(perm[1000 - R_BASE:R_MAX - R_BASE])
    return np.concatenate([base, e1, e2]).astype(np.int32)


def block_index(R: int, n_groups: int = N_TRAIN) -> np.ndarray:
    """Índices (en el diseño de bloques R_MAX) de las primeras R filas de cada bloque."""
    return (np.arange(n_groups)[:, None] * R_MAX + np.arange(R)[None, :]).reshape(-1)


def block_views(F, R: int) -> list:
    """Lista de vistas contiguas F[g·R_MAX : g·R_MAX + R] (una por secuencia)."""
    if R == R_MAX:
        return [F]
    return [F[g * R_MAX:g * R_MAX + R] for g in range(F.shape[0] // R_MAX)]


# ----------------------------------------------------------------------------- S

def ema_all(P: np.ndarray) -> np.ndarray:
    """EMA(0,98) causal de S (n, T, 2) float32, misma aritmética que el paso a paso (``corrector.ema_series``)."""
    ema = np.empty(P.shape, np.float32)
    acc = np.zeros((P.shape[0], P.shape[2]), np.float32)
    for t in range(P.shape[1]):
        acc = EMA_DECAY * acc + EMA_GAIN * P[:, t]
        ema[:, t] = acc
    return ema


def s_columns(P, g, r, ema) -> np.ndarray:
    """Las 10 columnas de S (orden y relleno de ``corrector.s_features``) para las filas (g, r)."""
    out = np.empty((len(g), 10), np.float32)
    out[:, 0:2] = P[g, r]
    for j, k in enumerate(S_LAGS):
        out[:, 2 + 2 * j:4 + 2 * j] = P[g, r] - P[g, np.maximum(r - k, 0)]
    out[:, 8:10] = ema[g, r]
    return out


def train_s_block(source: str, groups: np.ndarray) -> np.ndarray:
    """S de train (len(groups), T, 2) float32 recortada: ``s45`` = OOF de los alumnos por fold s45 (c47); ``s42`` = OOF s42 (este
    constructor); ``2seed`` = clip(media de s45 y s42), que imita al par desplegado."""
    groups = np.asarray(groups)
    order = np.argsort(groups)

    def read(path):
        S = np.load(path, mmap_mode="r")
        out = np.empty((len(groups), T, 2), np.float32)
        out[order] = np.asarray(S[groups[order]], np.float32)
        return out

    if source == "s45":
        return np.clip(read(C47 / "oof/S_train.npy"), -CLIP, CLIP)
    if source == "s42":
        return np.clip(read(CACHE / "oof_s42/S_train.npy"), -CLIP, CLIP)
    if source == "2seed":
        acc = read(C47 / "oof/S_train.npy")
        acc += read(CACHE / "oof_s42/S_train.npy")
        acc *= np.float32(0.5)
        return np.clip(acc, -CLIP, CLIP)
    raise KeyError(source)


def check_train_s_complete(source: str):
    def done(base, prefix):
        m = np.zeros(N_TRAIN, bool)
        for p in Path(base).glob(f"{prefix}_*of*.npy"):
            m |= np.load(p)
        return m

    need = {"s45": [(C47 / "oof", "done_train_f")], "s42": [(CACHE / "oof_s42", "done_train_f")],
            "2seed": [(C47 / "oof", "done_train_f"), (CACHE / "oof_s42", "done_train_f")]}[source]
    for base, pre in need:
        m = np.zeros(N_TRAIN, bool)
        for k in range(4):
            m |= done(base, f"{pre}{k}")
        if not m.all():
            raise SystemExit(f"S OOF {source} incompleta en {base}: {m.sum()}/{N_TRAIN}")


# ----------------------------------------------------------------------------- métrica

def seq_stats(seq, preds, Y, n_seq) -> np.ndarray:
    """Sumas por secuencia (n_seq, 2, 6) para la WP global oficial (clip ±2, pesos |y|)."""
    out = np.zeros((n_seq, 2, 6))
    for k in range(2):
        yy = np.clip(Y[:, k].astype(np.float64), -CLIP, CLIP)
        pp = np.clip(np.asarray(preds[k], np.float64), -CLIP, CLIP)
        w = np.abs(yy)
        for j, v in enumerate([w, w * yy, w * pp, w * yy * yy, w * pp * pp, w * yy * pp]):
            out[:, k, j] = np.bincount(seq, weights=v, minlength=n_seq)
    return out


def wp_vec(t) -> np.ndarray:
    """t (..., 2, 6) sumas → WP media de los dos targets."""
    W, sy, sp, syy, spp, syp = (t[..., k] for k in range(6))
    my, mp = sy / W, sp / W
    vy, vp = syy / W - my * my, spp / W - mp * mp
    cov = syp / W - my * mp
    return (cov / np.sqrt(np.maximum(vy, 1e-30) * np.maximum(vp, 1e-30))).mean(axis=-1)


# ----------------------------------------------------------------------------- ajuste

def fit_affine_w(S: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Mínimos cuadrados ponderados de y ≈ a + b·S (``corrector.fit_affine`` con pesos generales)."""
    sw = np.sqrt(w)
    A = np.column_stack([np.ones(len(S)), np.asarray(S, np.float64)])
    a, b = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    return float(a), float(b)


def train_weights(scheme: str, Y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pesos (N, 2) de las filas de train: ``y`` = |y|; ``q05`` = |y|·q^0,5; ``q1`` = |y|·q (q normalizada a media 1 en esas filas)."""
    yc = np.abs(np.clip(Y.astype(np.float64), -CLIP, CLIP))
    if scheme == "y":
        f = np.ones(len(q))
    elif scheme in ("q05", "q1"):
        f = np.power(np.maximum(q.astype(np.float64), 0.0), 0.5 if scheme == "q05" else 1.0)
        f /= f.mean()
    else:
        raise KeyError(scheme)
    return yc * f[:, None]
