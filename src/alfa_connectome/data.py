"""Carga del parquet de la competencia, particiones por secuencia y arrays de entrenamiento.

Convenciones (WNN1, a confirmar para WNN33):
- Columnas de metadatos: ``seq_ix``, ``step_in_seq``, ``need_prediction``.
- Cada secuencia tiene la misma longitud (1000 pasos) y es independiente de las demás.
- Tarea "next_state": la predicción hecha en el paso *t* (cuando ``need_prediction`` es True) se compara
  con el estado del paso *t+1*.
- Tarea "targets": el parquet trae columnas de target aparte (Predictorium: ``t0``, ``t1``) y la
  predicción del paso *t* se compara con el target del mismo paso.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Importar torch aquí agrega cientos de MB al proceso sólo para cargar datos; en el entrenamiento ya está cargado
# antes de importar este módulo. La base duck-typed mantiene la medición de RSS de carga pura por debajo del límite.
if "torch" in sys.modules:
    from torch.utils.data import Dataset as _TorchDataset
else:  # DataLoader acepta este protocolo por __len__/__getitem__ sin importar torch.
    class _TorchDataset:
        pass

META_COLS = ("seq_ix", "step_in_seq", "need_prediction")
TARGET_PATTERN = re.compile(r"^t\d+$")
WNN33_SEQUENCE_LENGTH = 20_000
WNN33_WARMUP = 99
WNN33_FEATURE_COLUMNS = [
    f"i{i}_{group}{j}"
    for i in range(2)
    for group, n in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
    for j in range(n)
]
WNN33_FEATURE_COLUMNS += [f"a{i}" for i in range(8)]
WNN33_TARGET_COLUMNS = ("t0", "t1")


@dataclass
class SequenceData:
    """Datos en forma tensorial: ``X[s, t, :]`` es el estado de la secuencia ``s`` en el paso ``t``."""

    seq_ids: np.ndarray  # (S,)
    X: np.ndarray  # (S, T, D) float32
    need_pred: np.ndarray  # (S, T) bool
    feature_names: list[str]
    steps: np.ndarray | None = None  # (S, T) valores reales de step_in_seq (el oficial los pasa tal cual)
    targets: np.ndarray | None = None  # (S, T, K) si hay columnas de target aparte
    target_names: list[str] = field(default_factory=list)
    # Cómo entrega el scorer oficial los metadatos de cada fila: con un parquet todo numérico, ``DataFrame.values``
    # es float64 y ``seq_ix``/``step_in_seq``/``need_prediction`` llegan como ``np.float64``; con columnas bool u
    # object llegan como objetos de Python. Se guarda para que ``StepwiseScorer`` imite exactamente al oficial.
    official_field_dtype: str = "float64"
    is_scored: np.ndarray | None = None  # (S, T) máscara oficial, si está disponible

    @property
    def n_seq(self) -> int:
        return int(self.X.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[2])

    @property
    def task(self) -> str:
        return "targets" if self.targets is not None else "next_state"

    @property
    def n_outputs(self) -> int:
        return int(self.targets.shape[2]) if self.targets is not None else self.n_features

    def subset(self, idx: np.ndarray) -> "SequenceData":
        idx = np.asarray(idx)
        return SequenceData(
            seq_ids=self.seq_ids[idx],
            X=self.X[idx],
            need_pred=self.need_pred[idx],
            feature_names=list(self.feature_names),
            steps=None if self.steps is None else self.steps[idx],
            targets=None if self.targets is None else self.targets[idx],
            target_names=list(self.target_names),
            official_field_dtype=self.official_field_dtype,
            is_scored=None if self.is_scored is None else self.is_scored[idx],
        )

    def summary(self) -> str:
        pred_steps = np.where(self.need_pred.any(axis=0))[0]
        rng = f"{pred_steps.min()}..{pred_steps.max()}" if len(pred_steps) else "ninguno"
        return (
            f"{self.n_seq} secuencias × {self.seq_len} pasos × {self.n_features} features; "
            f"tarea={self.task}; need_prediction en pasos {rng} "
            f"({int(self.need_pred.sum()) / max(self.n_seq, 1):.0f} por secuencia)"
        )


def load_sequences(
    path: str | Path,
    target_cols: list[str] | str | None = "auto",
    dtype=np.float32,
) -> SequenceData:
    """Lee el parquet y lo reorganiza en (S, T, D).

    ``target_cols="auto"`` detecta columnas ``t0, t1, ...`` como targets sólo si además hay otras
    columnas de features (en WNN1 las features se llaman "0".."31" y no hay targets aparte).
    """
    df = pd.read_parquet(path)
    missing = [c for c in META_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas de metadatos en {path}: {missing}")

    # El scorer oficial NO ordena: recorre el archivo tal cual. Si las filas no vienen agrupadas por secuencia y
    # ordenadas por paso, la evaluación local (que sí ordena) no describe lo que haría el oficial.
    if list(df.columns[:3]) != list(META_COLS):
        # el oficial toma las tres primeras columnas como metadatos POR POSICIÓN (`columns[3:]` son features)
        warnings.warn(
            f"{path}: las tres primeras columnas son {list(df.columns[:3])}, no {list(META_COLS)}. El scorer oficial"
            " asume ese orden por posición y trataría otra columna como metadato.",
            stacklevel=2,
        )
    seq = df["seq_ix"].to_numpy()
    step = df["step_in_seq"].to_numpy()
    n_blocks = int(np.count_nonzero(seq[1:] != seq[:-1]) + 1)
    if n_blocks > len(np.unique(seq)):
        # un mismo seq_ix en bloques separados: el oficial los recorre como secuencias distintas (resetea en cada
        # cambio de valor); ordenarlos y fusionarlos mediría otra tarea (revisión, ronda 1)
        raise ValueError(
            f"{path}: hay seq_ix repetidos en bloques no contiguos ({n_blocks} bloques para {len(np.unique(seq))} ids). "
            "El scorer oficial los trata como secuencias distintas; renumerarlos antes de cargar."
        )
    grouped = n_blocks == len(np.unique(seq))
    ordered = bool(np.all((step[1:] > step[:-1]) | (seq[1:] != seq[:-1])))
    if not (grouped and ordered):
        warnings.warn(
            f"{path}: las filas no vienen agrupadas por seq_ix y ordenadas por step_in_seq (agrupadas={grouped}, "
            "ordenadas={ordered}). El scorer oficial las recorre en el orden del archivo; la evaluación local ordena.",
            stacklevel=2,
        )
    numeric = all(np.issubdtype(dt, np.number) for dt in df.dtypes)
    official_field_dtype = "float64" if numeric else "python"
    df = df.sort_values(["seq_ix", "step_in_seq"], kind="stable").reset_index(drop=True)
    cols = [c for c in df.columns if c not in META_COLS]

    if target_cols == "auto":
        tc = [c for c in cols if TARGET_PATTERN.match(str(c))]
        target_cols = tc if (tc and len(tc) < len(cols)) else None
    target_cols = list(target_cols) if target_cols else []
    feats = [c for c in cols if c not in target_cols]

    sizes = df.groupby("seq_ix", sort=False).size()
    if sizes.nunique() != 1:
        raise ValueError(f"Secuencias de longitud distinta: {sizes.min()}..{sizes.max()}")
    S, T = len(sizes), int(sizes.iloc[0])

    X = np.ascontiguousarray(df[feats].to_numpy(dtype).reshape(S, T, len(feats)))
    need = df["need_prediction"].to_numpy(bool).reshape(S, T)
    steps = df["step_in_seq"].to_numpy().reshape(S, T).copy()
    seq_ids = df["seq_ix"].to_numpy()[::T].copy()
    targets = None
    if target_cols:
        targets = np.ascontiguousarray(df[target_cols].to_numpy(dtype).reshape(S, T, len(target_cols)))
    return SequenceData(seq_ids, X, need, [str(c) for c in feats], steps, targets, [str(c) for c in target_cols], official_field_dtype)


def training_arrays(data: SequenceData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve ``(inputs, targets, mask)`` alineados para entrenamiento paso a paso.

    - next_state: inputs ``X[:, :-1]``, targets ``X[:, 1:]``, mask ``need_pred[:, :-1]``.
      El estado recurrente igual se construye desde el paso 0 porque el modelo recorre todos los inputs.
    - targets: inputs ``X``, targets ``data.targets``, mask ``need_pred``.
    """
    if data.task == "next_state":
        return data.X[:, :-1], data.X[:, 1:], data.need_pred[:, :-1]
    return data.X, data.targets, data.need_pred


# ----------------------------------------------------------------------------- folds


HOLDOUT = -1  # valor de fold para la evaluación externa: nunca entrena ni selecciona nada


def make_folds(seq_ids: np.ndarray, n_folds: int = 4, seed: int = 42, holdout_frac: float = 0.2) -> dict:
    """Reserva ``holdout_frac`` de las secuencias como evaluación externa (fold ``-1``) y reparte el resto en
    ``n_folds`` folds internos de desarrollo. Reproducible e independiente del orden de ``seq_ids``.

    Por qué existe el holdout externo: en un k-fold ordinario cada fold entrena con todos los demás, así que
    elegir hiperparámetros con los folds 0..k-2 usa los targets del "holdout" k-1 (revisión externa, 2026-09-10).
    """
    seq_ids = np.sort(np.asarray(seq_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(seq_ids))
    n_hold = int(round(float(holdout_frac) * len(seq_ids)))
    fold_of = np.empty(len(seq_ids), dtype=int)
    fold_of[perm[:n_hold]] = HOLDOUT
    dev = perm[n_hold:]
    fold_of[dev] = np.arange(len(dev)) % n_folds
    return {
        "seed": int(seed),
        "n_folds": int(n_folds),
        "holdout_frac": float(holdout_frac),
        "fold_of_seq": {int(s): int(f) for s, f in zip(seq_ids, fold_of)},
    }


def save_folds(folds: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(folds, indent=1))


def make_folds33(seq_ids: np.ndarray, row_groups: np.ndarray, n_folds: int = 4, seed: int = 42, source_path: str | Path | None = None) -> dict:
    """Genera los cuatro folds de desarrollo WNN33 y el mapa ``seq_ix -> row group``, sin holdout interno."""
    seq_ids = np.asarray(seq_ids, dtype=np.int64)
    row_groups = np.asarray(row_groups, dtype=np.int64)
    if seq_ids.ndim != 1 or row_groups.shape != seq_ids.shape:
        raise ValueError("seq_ids y row_groups deben ser arreglos unidimensionales del mismo tamaño")
    if n_folds < 2 or len(np.unique(seq_ids)) != len(seq_ids):
        raise ValueError("WNN33 requiere ids únicos y al menos dos folds")
    order = np.argsort(seq_ids, kind="stable")
    ordered_ids = seq_ids[order]
    ordered_groups = row_groups[order]
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(ordered_ids))
    fold_values = np.empty(len(ordered_ids), dtype=np.int64)
    fold_values[perm] = np.arange(len(ordered_ids), dtype=np.int64) % int(n_folds)
    return {
        "competition": "wnn33",
        "seed": int(seed),
        "n_folds": int(n_folds),
        "holdout_frac": 0.0,
        "source_path": None if source_path is None else str(source_path),
        "generated_by": "alfa_connectome.data folds33",
        "seq_ids": [int(x) for x in ordered_ids],
        "fold_of_seq": {str(int(s)): int(f) for s, f in zip(ordered_ids, fold_values)},
        "row_group_of_seq": {str(int(s)): int(g) for s, g in zip(ordered_ids, ordered_groups)},
    }


def load_folds(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    d["fold_of_seq"] = {int(k): int(v) for k, v in d["fold_of_seq"].items()}
    return d


def _fold_array(data: SequenceData, folds: dict) -> np.ndarray:
    return np.array([folds["fold_of_seq"][int(s)] for s in data.seq_ids])


def fold_indices(data: SequenceData, folds: dict, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Índices (posicionales) de train y validación para un fold interno. El holdout externo nunca entra en train."""
    f = _fold_array(data, folds)
    val = np.where(f == fold)[0]
    train = np.where((f != fold) & (f != HOLDOUT))[0]
    return train, val


def dev_indices(data: SequenceData, folds: dict) -> np.ndarray:
    """Todas las secuencias de desarrollo (fuera del holdout externo)."""
    return np.where(_fold_array(data, folds) != HOLDOUT)[0]


def holdout_indices(data: SequenceData, folds: dict) -> np.ndarray:
    return np.where(_fold_array(data, folds) == HOLDOUT)[0]


def split_by_fold(data: SequenceData, folds: dict | None, fold: int | None, include_holdout: bool = False):
    """``fold=None`` → (todo el desarrollo, None); con ``include_holdout`` (sólo para el reentreno final) → (todo, None).
    Si no, (train, val) del fold interno."""
    if folds is None:
        return data, None
    if fold is None:
        return (data if include_holdout else data.subset(dev_indices(data, folds))), None
    tr, va = fold_indices(data, folds, fold)
    return data.subset(tr), data.subset(va)


# ----------------------------------------------------------------------------- WNN33, carga por row groups


def _wnn33_expected_columns(has_is_scored: bool) -> list[str]:
    """Devuelve el esquema de datos etiquetados WNN33 esperado por el starter pack."""
    return [
        "seq_ix",
        "step_in_seq",
        "need_prediction",
        *(["is_scored"] if has_is_scored else []),
        *WNN33_FEATURE_COLUMNS,
        *WNN33_TARGET_COLUMNS,
    ]


def _validate_wnn33_table(table, *, source: str = "parquet") -> tuple[int, np.ndarray]:
    """Replica el contrato de ``utils_wnn33.validate_sequence`` para un row group."""
    if table.num_rows != WNN33_SEQUENCE_LENGTH:
        raise ValueError(f"{source}: cada row group debe tener exactamente 20.000 filas")
    ids = table["seq_ix"].to_numpy()
    if not np.all(ids == ids[0]):
        raise ValueError(f"{source}: múltiples seq_ix en un row group")
    steps = table["step_in_seq"].to_numpy()
    if not np.array_equal(steps, np.arange(WNN33_SEQUENCE_LENGTH)):
        raise ValueError(f"{source}: orden incorrecto de step_in_seq")
    need = table["need_prediction"].to_numpy().astype(bool)
    expected = np.arange(WNN33_SEQUENCE_LENGTH) >= WNN33_WARMUP
    if not np.array_equal(need, expected):
        raise ValueError(f"{source}: need_prediction no respeta el warm-up de 99 filas")
    return int(ids[0]), need


def list_sequences(path: str | Path) -> np.ndarray:
    """Devuelve un ``seq_ix`` por row group leyendo sólo esa columna.

    Replica el contrato oficial WNN33 de un row group = una secuencia. En los archivos reales de train y valid
    los ids son monótonos; la función lo comprueba indirectamente sólo para unicidad y no depende del orden.
    """
    parquet = pq.ParquetFile(path)
    out = np.empty(parquet.num_row_groups, dtype=np.int64)
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=["seq_ix"], use_threads=False)
        if table.num_rows != WNN33_SEQUENCE_LENGTH:
            raise ValueError(f"{path}: row group {group} no tiene 20.000 filas")
        ids = table["seq_ix"].to_numpy()
        if ids.size == 0 or not np.all(ids == ids[0]):
            raise ValueError(f"{path}: row group {group} contiene múltiples seq_ix")
        out[group] = int(ids[0])
    if len(np.unique(out)) != len(out):
        raise ValueError(f"{path}: seq_ix duplicado entre row groups")
    return out


def _mask_for_group(mask_parquet, group: int, seq: int) -> np.ndarray:
    """Lee y valida la máscara oficial del mismo row group."""
    expected = ["seq_ix", "step_in_seq", "is_scored"]
    if mask_parquet.schema_arrow.names != expected:
        raise ValueError(f"máscara WNN33 con esquema inesperado: {mask_parquet.schema_arrow.names}")
    table = mask_parquet.read_row_group(group, use_threads=False)
    mask_seq = table["seq_ix"].to_numpy()
    if table.num_rows != WNN33_SEQUENCE_LENGTH or not np.all(mask_seq == seq):
        raise ValueError(f"máscara WNN33 desalineada para seq_ix={seq}, row group={group}")
    if not np.array_equal(table["step_in_seq"].to_numpy(), np.arange(WNN33_SEQUENCE_LENGTH)):
        raise ValueError("máscara WNN33 con orden incorrecto")
    mask = table["is_scored"].to_numpy().astype(bool)
    if mask[:WNN33_WARMUP].any():
        raise ValueError("is_scored no puede seleccionar filas de warm-up")
    return np.ascontiguousarray(mask)


_PARQUET_CACHE: dict = {}
_Q_CACHE: dict = {}
_TEACHER_CACHE: dict = {}


def _open_parquet(path) -> "pq.ParquetFile":
    """Abre un parquet una sola vez por proceso.

    Parsear el footer de ``train.parquet`` (10.607 row groups × 117 columnas) cuesta ~0,5 s; abrirlo en cada
    ``__getitem__`` del dataset dejaba la GPU ociosa el 60 % del tiempo (medido el 2026-09-11: 431 s por época de
    2.000 secuencias). La clave incluye el pid para que cada worker del DataLoader tenga su propio handle tras el fork.
    """
    import os

    key = (os.getpid(), str(path))
    parquet = _PARQUET_CACHE.get(key)
    if parquet is None:
        parquet = pq.ParquetFile(str(path))
        _PARQUET_CACHE[key] = parquet
    return parquet


def _open_q_memmap(path: str | Path, n_groups: int, sequence_length: int = WNN33_SEQUENCE_LENGTH):
    """Abre el memmap de q sin cargarlo; admite el raw ``.f16`` del pipeline y ``.npy`` de tests chicos."""
    import os

    path = Path(path)
    key = (os.getpid(), str(path.resolve()), int(n_groups), int(sequence_length))
    if key in _Q_CACHE:
        return _Q_CACHE[key]
    if path.suffix == ".npy":
        q = np.load(path, mmap_mode="r")
    else:
        meta_candidates = [path.with_name(path.name + ".json"), path.with_suffix(path.suffix + ".json"), path.with_suffix(".json")]
        shape = None
        for candidate in meta_candidates:
            if candidate.exists():
                try:
                    meta = json.loads(candidate.read_text())
                    shape = tuple(int(x) for x in meta.get("shape", ()))
                except (OSError, ValueError, TypeError):
                    shape = None
                if shape:
                    break
        if shape is None:
            itemsize = np.dtype(np.float16).itemsize
            if path.stat().st_size % (sequence_length * itemsize) != 0:
                raise ValueError(f"q_path {path} no tiene tamaño compatible con float16 × {sequence_length}")
            shape = (path.stat().st_size // (sequence_length * itemsize), sequence_length)
        q = np.memmap(path, mode="r", dtype=np.float16, shape=shape)
    if len(q.shape) != 2 or q.shape[1] != sequence_length or q.shape[0] < n_groups:
        raise ValueError(f"q_path {path} debe tener forma ({n_groups}, {sequence_length}) o mayor; tiene {q.shape}")
    _Q_CACHE[key] = q
    return q


def _teacher_metadata(path: str | Path) -> dict:
    """Lee el JSON lateral de un maestro float16 sin abrir el binario completo."""
    path = Path(path)
    candidates = [path.with_name(path.name + ".json"), path.with_suffix(path.suffix + ".json"), path.with_suffix(".json")]
    for candidate in candidates:
        if candidate.exists():
            try:
                metadata = json.loads(candidate.read_text())
            except (OSError, ValueError) as exc:
                raise ValueError(f"metadata de teacher_path ilegible: {candidate}") from exc
            if not isinstance(metadata, dict):
                raise ValueError(f"metadata de teacher_path no es un objeto JSON: {candidate}")
            return metadata
    raise ValueError(f"teacher_path requiere metadata JSON lateral: {path}.json")


def teacher_row_group_count(path: str | Path) -> int:
    """Devuelve cuántos row groups están presentes en el artefacto maestro."""
    metadata = _teacher_metadata(path)
    shape = tuple(int(x) for x in metadata.get("shape", ()))
    if len(shape) != 3 or shape[1:] != (WNN33_SEQUENCE_LENGTH, 2) or shape[0] <= 0:
        raise ValueError(f"teacher_path debe declarar shape=(N, {WNN33_SEQUENCE_LENGTH}, 2), tiene {shape}")
    if str(metadata.get("dtype", "float16")) not in {"float16", "<f2", "|V2"}:
        raise ValueError(f"teacher_path debe ser float16, tiene dtype={metadata.get('dtype')!r}")
    return shape[0]


def _open_teacher_memmap(path: str | Path):
    """Abre predicciones de maestro como memmap y valida forma, dtype y tamaño."""
    import os

    path = Path(path)
    n_groups = teacher_row_group_count(path)
    metadata = _teacher_metadata(path)
    shape = tuple(int(x) for x in metadata["shape"])
    key = (os.getpid(), str(path.resolve()), shape)
    if key not in _TEACHER_CACHE:
        expected_bytes = int(np.prod(shape)) * np.dtype(np.float16).itemsize
        if path.stat().st_size != expected_bytes:
            raise ValueError(f"teacher_path {path} tiene {path.stat().st_size} bytes; se esperaban {expected_bytes}")
        _TEACHER_CACHE[key] = np.memmap(path, mode="r", dtype=np.float16, shape=shape)
    return _TEACHER_CACHE[key]


def load_row_groups(
    path: str | Path,
    groups,
    mask_path: str | Path | None = None,
    q_path: str | Path | None = None,
) -> SequenceData:
    """Carga sólo los row groups solicitados en el formato oficial WNN33.

    Cada grupo se valida como ``utils_wnn33.validate_sequence`` y produce una secuencia completa con X
    ``(S, 20000, 112)``, targets ``(S, 20000, 2)``, ``need_pred`` y, si existe en el parquet o se proporciona
    ``mask_path``, ``is_scored``. Nunca lee otro row group ni el archivo entero.
    """
    path = Path(path)
    parquet = _open_parquet(path)
    groups = np.asarray(list(groups), dtype=np.int64)
    if groups.ndim != 1:
        raise ValueError("groups debe ser un arreglo unidimensional de índices de row group")
    if np.any(groups < 0) or np.any(groups >= parquet.num_row_groups):
        raise IndexError(f"row group fuera de rango para {path}")
    has_is_scored = "is_scored" in parquet.schema_arrow.names
    required = _wnn33_expected_columns(has_is_scored)
    missing = [c for c in required if c not in parquet.schema_arrow.names]
    if missing:
        raise ValueError(f"{path}: faltan columnas WNN33: {missing}")
    mask_parquet = _open_parquet(mask_path) if mask_path is not None else None
    if mask_parquet is not None and mask_parquet.num_row_groups < parquet.num_row_groups:
        raise ValueError("valid_mask.parquet no tiene los row groups necesarios")

    n_groups = len(groups)
    seq_ids = np.empty(n_groups, dtype=np.int64)
    X = np.empty((n_groups, WNN33_SEQUENCE_LENGTH, len(WNN33_FEATURE_COLUMNS)), dtype=np.float32)
    Y = np.empty((n_groups, WNN33_SEQUENCE_LENGTH, len(WNN33_TARGET_COLUMNS)), dtype=np.float32)
    N = np.empty((n_groups, WNN33_SEQUENCE_LENGTH), dtype=bool)
    steps = np.empty((n_groups, WNN33_SEQUENCE_LENGTH), dtype=np.int64)
    scored = np.empty((n_groups, WNN33_SEQUENCE_LENGTH), dtype=bool) if (has_is_scored or mask_parquet is not None) else None
    columns = ["seq_ix", "step_in_seq", "need_prediction", *WNN33_FEATURE_COLUMNS, *WNN33_TARGET_COLUMNS]
    if has_is_scored:
        columns.insert(3, "is_scored")
    for position, group in enumerate(groups.tolist()):
        table = parquet.read_row_group(int(group), columns=columns, use_threads=False)
        seq, need = _validate_wnn33_table(table, source=f"{path} row group {group}")
        seq_ids[position] = seq
        steps[position] = table["step_in_seq"].to_numpy()
        N[position] = need
        X[position] = np.column_stack([table[c].to_numpy() for c in WNN33_FEATURE_COLUMNS])
        Y[position] = np.column_stack([table[c].to_numpy() for c in WNN33_TARGET_COLUMNS])
        if has_is_scored:
            mask = table["is_scored"].to_numpy().astype(bool)
            if mask[:WNN33_WARMUP].any():
                raise ValueError(f"{path} row group {group}: is_scored selecciona warm-up")
            if mask_parquet is not None:
                external_mask = _mask_for_group(mask_parquet, int(group), seq)
                if not np.array_equal(mask, external_mask):
                    raise ValueError(f"{path} y mask_path difieren para seq_ix={seq}")
            scored[position] = mask
        elif mask_parquet is not None:
            scored[position] = _mask_for_group(mask_parquet, int(group), seq)
    return SequenceData(
        seq_ids=seq_ids,
        X=X,
        need_pred=N,
        feature_names=list(WNN33_FEATURE_COLUMNS),
        steps=steps,
        targets=Y,
        target_names=list(WNN33_TARGET_COLUMNS),
        official_field_dtype="python",
        is_scored=scored,
    )


class RowGroupDataset(_TorchDataset):
    """Dataset WNN33 que lee un row group bajo demanda, compatible con workers de DataLoader.

    Los ítems son diccionarios de una secuencia; PyTorch puede collatearlos por defecto. ``seed`` y ``epoch``
    determinan el orden cuando ``shuffle=True`` sin depender del estado aleatorio de los workers.
    """

    def __init__(
        self,
        path: str | Path,
        groups,
        mask_path: str | Path | None = None,
        seed: int = 0,
        shuffle: bool = False,
        q_path: str | Path | None = None,
        teacher_path: str | Path | None = None,
    ):
        self.path = str(path)
        self.mask_path = None if mask_path is None else str(mask_path)
        self.q_path = None if q_path is None else str(q_path)
        self.teacher_path = None if teacher_path is None else str(teacher_path)
        self.base_groups = np.asarray(list(groups), dtype=np.int64)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        self._order = np.arange(len(self.base_groups), dtype=np.int64)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self.shuffle:
            self._order = np.random.default_rng(self.seed + self.epoch).permutation(len(self.base_groups))
        else:
            self._order = np.arange(len(self.base_groups), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.base_groups)

    def __getitem__(self, index: int) -> dict:
        """Lee exactamente un row group al momento de pedirlo y devuelve una secuencia collatable."""
        group = int(self.base_groups[int(self._order[index])])
        data = load_row_groups(self.path, [group], mask_path=self.mask_path)
        item = {
            "seq_ix": np.int64(data.seq_ids[0]),
            "row_group": np.int64(group),
            "X": data.X[0],
            "targets": data.targets[0],
            "need_pred": data.need_pred[0],
        }
        if data.is_scored is not None:
            item["is_scored"] = data.is_scored[0]
        if self.q_path is not None:
            q = _open_q_memmap(self.q_path, _open_parquet(self.path).num_row_groups)[group]
            q = np.asarray(q, dtype=np.float32)
            if q.shape != (WNN33_SEQUENCE_LENGTH,) or not np.isfinite(q).all():
                raise ValueError(f"q_path {self.q_path}: q no finita o con forma incorrecta en row group {group}")
            item["q"] = q
        if self.teacher_path is not None:
            teacher = _open_teacher_memmap(self.teacher_path)
            if group >= teacher.shape[0]:
                raise ValueError(
                    f"teacher_path {self.teacher_path} sólo contiene {teacher.shape[0]} row groups; falta group={group}"
                )
            item["teacher"] = np.asarray(teacher[group])
        return item


def collate_row_groups(batch: list[dict]) -> dict:
    """Agrupa secuencias WNN33 como NumPy para que workers no creen tensores compartidos enormes."""
    if not batch:
        return {}
    keys = batch[0].keys()
    return {key: np.stack([item[key] for item in batch], axis=0) if key not in {"seq_ix", "row_group"} else np.asarray([item[key] for item in batch], dtype=np.int64)
            for key in keys}


def row_groups_for_sequences(folds: dict, seq_ids: np.ndarray) -> np.ndarray:
    """Resuelve el mapa oficial ``seq_ix -> row group`` guardado por ``folds33``."""
    mapping = folds.get("row_group_of_seq")
    if mapping is None:
        raise ValueError("el archivo de folds WNN33 no contiene row_group_of_seq")
    out = []
    for seq in np.asarray(seq_ids).tolist():
        key = str(int(seq))
        if key in mapping:
            out.append(mapping[key])
        elif int(seq) in mapping:
            out.append(mapping[int(seq)])
        else:
            raise ValueError(f"falta seq_ix={key} en row_group_of_seq")
    return np.asarray(out, dtype=np.int64)


# ----------------------------------------------------------------------------- CLI


def _cli() -> None:
    p = argparse.ArgumentParser(description="Utilidades de datos")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("info", help="resumen del parquet")
    pi.add_argument("--data", required=True)
    pf = sub.add_parser("folds", help="genera folds por seq_ix")
    pf.add_argument("--data", required=True)
    pf.add_argument("--out", required=True)
    pf.add_argument("--n-folds", type=int, default=4)
    pf.add_argument("--seed", type=int, default=42)
    pf.add_argument("--holdout-frac", type=float, default=0.2, help="fracción reservada como evaluación externa (fold -1)")
    pf33 = sub.add_parser("folds33", help="genera folds WNN33 leyendo sólo seq_ix por row group")
    pf33.add_argument("--data", required=True)
    pf33.add_argument("--out", required=True)
    pf33.add_argument("--n-folds", type=int, default=4)
    pf33.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.cmd == "folds33":
        seq_ids = list_sequences(a.data)
        folds = make_folds33(seq_ids, np.arange(len(seq_ids)), a.n_folds, a.seed, a.data)
        folds["generated_by"] = f"python -m alfa_connectome.data folds33 --data {a.data} --out {a.out} --n-folds {a.n_folds} --seed {a.seed}"
        save_folds(folds, a.out)
        counts = np.bincount(np.asarray(list(folds["fold_of_seq"].values())), minlength=a.n_folds)
        print(f"{a.out}: {a.n_folds} folds WNN33 de tamaños {counts.tolist()}, sin holdout, semilla {a.seed}; row groups={len(seq_ids)}")
        return
    data = load_sequences(a.data)
    if a.cmd == "info":
        print(data.summary())
        print("features:", data.feature_names[:10], "..." if data.n_features > 10 else "")
        if data.target_names:
            print("targets:", data.target_names)
    else:
        folds = make_folds(data.seq_ids, a.n_folds, a.seed, a.holdout_frac)
        save_folds(folds, a.out)
        vals = np.array(list(folds["fold_of_seq"].values()))
        counts = np.bincount(vals[vals >= 0], minlength=a.n_folds)
        print(f"{a.out}: {a.n_folds} folds internos de tamaños {counts.tolist()} + holdout externo de {int((vals == HOLDOUT).sum())} secuencias, semilla {a.seed}")


if __name__ == "__main__":
    _cli()
