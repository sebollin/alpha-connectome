"""Entrenamiento WNN33 por row groups con TBPTT y exportación ONNX.

Uso típico::

    python -m alfa_connectome.train_wnn33 --data .../train.parquet --folds configs/folds_wnn33.json \
      --fold 0 --config configs/gru_wnn33.yaml --out runs/wnn33_f0

El archivo nunca carga train completo: el ``RowGroupDataset`` lee secuencias bajo demanda y cada secuencia se
recorre en trozos de ``tbptt`` con estado oculto arrastrado y desconectado entre trozos.

Las claves ``val_wp`` y ``official_wp``/``official_wp_raw``/``official_wp_ema`` son la nueva métrica global. Las
claves ``official_wp_*_t0``, ``official_wp_*_t1``, ``official_wp_*_v1`` y ``official_wp_*_all_rows`` documentan,
respectivamente, los targets, la media histórica por secuencia v1 y la máscara de todas las filas desde el paso 99.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import onnx
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data import (
    RowGroupDataset,
    WNN33_FEATURE_COLUMNS,
    WNN33_TARGET_COLUMNS,
    collate_row_groups,
    list_sequences,
    load_folds,
    row_groups_for_sequences,
    teacher_row_group_count,
)
from .metric import (
    WARMUP,
    aggregate_wp,
    global_wp,
    pearson_block_loss_and_grad,
    sequence_moments,
    wp_by_sequence,
    wp_loss_torch,
)
from .models.gru import (
    CachedTCN,
    ExplicitWNN33GRUForecaster,
    LagMLP,
    MinGRUForecaster,
    Stride4GRUForecaster,
    WNN33GRUForecaster,
    load_checkpoint,
    save_checkpoint,
)
from .models.hybrid import build_hybrid_stack, check_init_checkpoint_compat as check_hybrid_init_compat, export_hybrid_step_onnx  # constructor 43
from .models.teacher import load_teacher
# Constructor 44 (E102/E103): atención causal con caché KV (``model.attention``); ver models/attention.py.
from .models.attention import (
    attention_state_layout,
    build_attention_forecaster,
    check_init_checkpoint_compat as check_attention_init_compat,
    export_attention_step,
    uses_attention,
)
from .pretext import (
    SUMMARY16_DIM,
    fit_innovation_scales,
    future_innovation_labels,
    load_input_stats,
    load_innovation_scales,
    representation,
    save_innovation_scales,
)


def set_seed(seed: int) -> None:
    """Fija las fuentes aleatorias usadas por el entrenamiento WNN33."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _select_ids(ids: np.ndarray, limit: int | None, seed: int, salt: int) -> np.ndarray:
    """Selecciona secuencias de forma reproducible sin alterar el contrato de row group WNN33."""
    ids = np.asarray(ids, dtype=np.int64)
    if limit is None or limit <= 0 or len(ids) <= limit:
        return ids
    rng = np.random.default_rng(int(seed) + int(salt))
    return np.sort(rng.choice(ids, size=int(limit), replace=False))


def _shift_input_features(x: torch.Tensor, k: int) -> torch.Tensor:
    """E78: desplaza sólo la observación de entrada; las últimas k filas quedan sin target."""
    k = int(k)
    if k <= 0:
        return x
    if k >= x.shape[1]:
        return torch.zeros_like(x)
    shifted = torch.zeros_like(x)
    shifted[:, :-k] = x[:, k:]
    return shifted


class _PretextRowGroupDataset:
    """Dataset WNN33 que sólo lee las 112 features; nunca solicita t0/t1, is_scored ni q."""

    def __init__(self, path: str | Path, groups, seed: int = 0, shuffle: bool = False):
        self.path = str(path)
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
        group = int(self.base_groups[int(self._order[index])])
        parquet = pq.ParquetFile(self.path)
        table = parquet.read_row_group(group, columns=WNN33_FEATURE_COLUMNS, use_threads=False)
        values = np.column_stack([table[column].to_numpy() for column in WNN33_FEATURE_COLUMNS]).astype(np.float32)
        if values.shape != (20_000, 112):
            raise ValueError(f"row group {group} no tiene forma WNN33 (20_000, 112): {values.shape}")
        return {"X": values, "row_group": np.int64(group)}


def _collate_pretext(batch: list[dict]) -> dict:
    if not batch:
        return {}
    return {
        "X": np.stack([item["X"] for item in batch], axis=0),
        "row_group": np.asarray([item["row_group"] for item in batch], dtype=np.int64),
    }


def _pretext_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    n_horizons: int,
    feature_dim: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """MSE por (secuencia, horizonte), dando igual peso a cada secuencia y horizonte."""
    if pred.ndim != 3 or pred.shape[-1] != int(n_horizons) * int(feature_dim):
        raise ValueError("la cabeza de pretexto no coincide con horizons × features")
    if target.shape != (pred.shape[0], pred.shape[1], n_horizons, feature_dim) or mask.shape != target.shape[:3]:
        raise ValueError("target/mask de pretexto tienen forma incorrecta")
    pred = pred.reshape(pred.shape[0], pred.shape[1], n_horizons, feature_dim)
    terms: list[torch.Tensor] = []
    for horizon in range(n_horizons):
        valid = mask[:, :, horizon]
        safe_target = torch.where(valid.unsqueeze(-1), target[:, :, horizon], torch.zeros_like(target[:, :, horizon]))
        error = torch.where(
            valid.unsqueeze(-1),
            (pred[:, :, horizon] - safe_target).square(),
            torch.zeros_like(pred[:, :, horizon]),
        )
        denominator = valid.sum(dim=1).to(dtype=pred.dtype) * float(feature_dim)
        per_sequence = error.sum(dim=(1, 2)) / denominator.clamp_min(torch.finfo(pred.dtype).eps)
        eligible = denominator > torch.finfo(pred.dtype).eps
        if bool(eligible.any()):
            terms.append(per_sequence[eligible].mean())
        else:
            terms.append(pred.sum() * 0.0)
    return torch.stack(terms).mean(), terms


def _adaptation_mask(need: torch.Tensor, is_scored: torch.Tensor | None, mode: str) -> torch.Tensor:
    """Construye la máscara del término adaptativo sin tocar la máscara de entrada/state transport."""
    mode = str(mode).lower()
    if mode == "need":
        return need
    if mode == "scored":
        if is_scored is None:
            raise ValueError("adapt.mask=scored requiere is_scored/valid_mask.parquet")
        return need & is_scored
    raise ValueError("train.adapt.mask debe ser 'need' o 'scored'")


def _make_scheduler(
    optimizer,
    schedule: str,
    lr: float,
    schedule_epochs: int,
    steps_per_epoch: int,
    chunks_per_seq: int,
    warmup_frac: float,
):
    """Crea el scheduler vigente o uno constante, manteniendo ``lr`` exacto en el segundo caso."""
    schedule = str(schedule).lower()
    if schedule == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    if schedule != "onecycle":
        raise ValueError("train.schedule debe ser 'onecycle' o 'constant'")
    total_steps = max(1, int(schedule_epochs) * max(1, int(steps_per_epoch)) * int(chunks_per_seq))
    schedule_steps = max(4, total_steps)
    pct_start = float(warmup_frac)
    if schedule_steps * pct_start < 2:
        pct_start = min(0.5, 2.0 / schedule_steps)
    max_lr = float(lr)
    if any("lr_mult" in group for group in optimizer.param_groups):
        # Constructor 43: grupos con multiplicador de lr (recurrencias LRU/S4D); sin ``lr_mult`` queda el escalar histórico.
        max_lr = [float(lr) * float(group.get("lr_mult", 1.0)) for group in optimizer.param_groups]
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=schedule_steps, pct_start=pct_start
    )


def _valid_adaptation_pool(valid_path: str | Path, mask_path: str | Path, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Selecciona A_cal elegible usando sólo targets y la máscara oficial, un row group por vez.

    Una secuencia entra si, para cada target, hay al menos un valor estrictamente positivo y uno estrictamente
    negativo entre ``need_prediction & is_scored``. No carga features ni más de un row group completo.
    """
    valid_pf = pq.ParquetFile(str(valid_path))
    mask_pf = pq.ParquetFile(str(mask_path))
    positions = {int(seq): index for index, seq in enumerate(list_sequences(valid_path))}
    requested = np.asarray(ids, dtype=np.int64)
    missing = [int(seq) for seq in requested if int(seq) not in positions]
    if missing:
        raise ValueError(f"ids de adaptación ausentes en valid: {missing[:5]}")
    eligible, excluded = [], []
    columns = ["seq_ix", "step_in_seq", "need_prediction", "t0", "t1"]
    for seq in requested.tolist():
        group = positions[int(seq)]
        table = valid_pf.read_row_group(group, columns=columns, use_threads=False)
        mask_table = mask_pf.read_row_group(group, columns=["seq_ix", "step_in_seq", "is_scored"], use_threads=False)
        if table.num_rows != 20_000 or mask_table.num_rows != 20_000:
            raise ValueError(f"valid/mask con longitud incorrecta para seq_ix={seq}")
        if not np.array_equal(table["seq_ix"].to_numpy(), mask_table["seq_ix"].to_numpy()):
            raise ValueError(f"valid_mask desalineada para seq_ix={seq}")
        need = table["need_prediction"].to_numpy().astype(bool)
        scored = mask_table["is_scored"].to_numpy().astype(bool) & need
        targets = np.column_stack([table["t0"].to_numpy(), table["t1"].to_numpy()])
        ok = all(bool((targets[scored, target] > 0).any() and (targets[scored, target] < 0).any()) for target in range(2))
        (eligible if ok else excluded).append(int(seq))
    return np.asarray(eligible, dtype=np.int64), np.asarray(excluded, dtype=np.int64), positions


def _sealed_valid_ids(split_path: str | Path, ids_spec, allow_b: bool = False) -> np.ndarray:
    """Resuelve ids de validación sin permitir exposición de B (salvo ``allow_b``, sólo tras la apertura única de B del 21-sep).

    ``A_calAdev``/``A_cal+A_dev`` son alias deliberadamente explícitos para la
    expansión final. También se acepta una lista de nombres o de ids, pero el
    resultado debe ser un subconjunto de A_cal ∪ A_dev y no puede repetir ids.
    """
    split = json.loads(Path(split_path).read_text())
    a_cal = np.asarray(split["A_cal"], dtype=np.int64)
    a_dev = np.asarray(split["A_dev"], dtype=np.int64)
    b = np.asarray(split["B"], dtype=np.int64)
    b_set = set(int(value) for value in b.tolist())
    named = {"a_cal": a_cal, "a_dev": a_dev, "a_caladev": np.concatenate([a_cal, a_dev])}
    named.update({"a_cal+a_dev": named["a_caladev"], "a_cal_a_dev": named["a_caladev"], "all_a": named["a_caladev"]})
    if allow_b:
        named.update({"b": b, "all": np.concatenate([a_cal, a_dev, b]), "valid": np.concatenate([a_cal, a_dev, b]), "a_cal+a_dev+b": np.concatenate([a_cal, a_dev, b])})

    def resolve_one(value):
        if not isinstance(value, str):
            raise ValueError("ids de valid debe ser A_cal, A_dev, A_calAdev o una lista de enteros")
        key = value.strip().lower().replace(" ", "")
        if key in {"b", "all", "valid", "a_cal+a_dev+b"} and not allow_b:
            raise ValueError("B está sellada y no puede entrar en entrenamiento")
        if key in named:
            return named[key]
        raise ValueError(f"ids de valid desconocidos o no sellados: {value!r}")

    if isinstance(ids_spec, str):
        values = np.asarray(resolve_one(ids_spec), dtype=np.int64)
    elif isinstance(ids_spec, list):
        if not ids_spec:
            raise ValueError("ids de valid no puede ser una lista vacía")
        if all(isinstance(value, str) for value in ids_spec):
            values = np.concatenate([np.asarray(resolve_one(value), dtype=np.int64) for value in ids_spec])
        else:
            try:
                values = np.asarray(ids_spec, dtype=np.int64)
            except (TypeError, ValueError) as exc:
                raise ValueError("ids de valid debe contener enteros o nombres de split") from exc
    else:
        raise ValueError("ids de valid debe ser una cadena o una lista")
    if values.ndim != 1 or len(np.unique(values)) != len(values):
        raise ValueError("ids de valid contiene duplicados o no es un vector")
    if any(int(value) in b_set for value in values.tolist()) and not allow_b:
        raise ValueError("B está sellada y no puede entrar en entrenamiento")
    allowed = set(int(value) for value in (np.concatenate([a_cal, a_dev, b]) if allow_b else np.concatenate([a_cal, a_dev])).tolist())
    outside = [int(value) for value in values.tolist() if int(value) not in allowed]
    if outside:
        raise ValueError(f"ids de valid fuera de A_cal/A_dev: {outside[:5]}")
    return values


def _assert_teacher_seq_ids_aligned(teacher_seq_ids, valid_seq_ids, label: str = "teacher valid") -> None:
    """Comprueba que el índice del memmap maestro es el row group de valid correspondiente."""
    teacher_ids = np.asarray(teacher_seq_ids, dtype=np.int64)
    expected = np.asarray(valid_seq_ids, dtype=np.int64)
    if teacher_ids.ndim != 1 or len(teacher_ids) > len(expected) or not np.array_equal(teacher_ids, expected[: len(teacher_ids)]):
        raise ValueError(f"{label} desalineado: seq_ix del memmap no coincide con valid.parquet por row group")


def _stream_mask_and_weight(
    batch: dict,
    *,
    source: str,
    mask_mode: str,
    q_mode: str,
    loss_steps: str,
    q_alpha: float,
    device: torch.device,
    q_floor: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Construye máscara/peso de un lote, separando explícitamente train y valid."""
    need = _tensor(batch["need_pred"], device, torch.bool)
    source = str(source).lower()
    if source == "train":
        mask = torch.ones_like(need) if loss_steps == "all" else need
    elif source == "valid" and str(mask_mode).lower() == "like_train":
        # Constructor 51 (E110, opt-in): misma regla de filas que train (todas si loss_steps=all, si no need); la máscara real
        # no entra y el peso sale de q̂ (``q: path``), así la pérdida en valid se define igual que en train.
        mask = torch.ones_like(need) if loss_steps == "all" else need
    elif source == "valid":
        scored = batch.get("is_scored")
        scored = None if scored is None else _tensor(scored, device, torch.bool)
        mask = _adaptation_mask(need, scored, mask_mode)
    else:
        raise ValueError(f"origen de entrenamiento desconocido: {source}")
    if q_mode == "none":
        return mask, None
    if q_alpha <= 0.0:
        raise ValueError(f"adapt.q={q_mode} requiere train.q_alpha > 0")
    q = batch.get("q")
    if q is None:
        raise ValueError(f"adapt.q={q_mode} requiere q_path en el dataset")
    return mask, _row_weights(_tensor(q, device, torch.float32), mask, q_alpha, q_floor=q_floor)


def _validate_teacher_metadata_alignment(teacher_path: Path, valid_path: Path) -> None:
    """Valida ``seq_ids`` opcional del JSON lateral del maestro de valid."""
    metadata_path = Path(str(teacher_path) + ".json")
    if not metadata_path.exists():
        return
    metadata = json.loads(metadata_path.read_text())
    if "seq_ids" not in metadata:
        return
    valid_ids = list_sequences(valid_path)
    _assert_teacher_seq_ids_aligned(metadata["seq_ids"], valid_ids, str(teacher_path))


class _CyclingLoader:
    """Iterador determinista que reshuffla un dataset al agotarse sin cambiar su pool de ids."""

    def __init__(self, dataset, loader, seed: int):
        self.dataset = dataset
        self.loader = loader
        self.seed = int(seed)
        self.epoch = 0
        self.cycle = 0
        self.iterator = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.cycle = 0
        self._reset()

    def _reset(self) -> None:
        self.dataset.set_epoch(self.epoch * 1_000_003 + self.cycle)
        self.iterator = iter(self.loader)

    def next_batch(self) -> dict:
        if self.iterator is None:
            self._reset()
        try:
            return next(self.iterator)
        except StopIteration:
            self.cycle += 1
            self._reset()
            return next(self.iterator)


# --- Constructor 51 (E110/E111): opciones opt-in del cargador; sin declararlas, el camino histórico no cambia. ---
EXTRA_INTERLEAVE_MODES = {"round_robin", "uniform"}


def _uniform_interleave_schedule(counts: list[int]) -> list[int]:
    """Reparte los lotes de cada origen uniformemente en la época (``train.extra_interleave: uniform``).

    El lote ``i`` del origen ``s`` (con ``n_s`` lotes) cae en la fracción ``(i + 1/2) / n_s`` de la época; se ordena por esa
    fracción (aritmética exacta) y, a igualdad, por índice de origen (train primero). Determinista y sin aleatoriedad.
    """
    from fractions import Fraction

    keyed = []
    for source, count in enumerate(int(value) for value in counts):
        if count < 0:
            raise ValueError("los conteos de lotes deben ser no negativos")
        for index in range(count):
            keyed.append((Fraction(2 * index + 1, 2 * count), source))
    keyed.sort()
    return [source for _, source in keyed]


def _load_id_list(path: str | Path, label: str) -> np.ndarray:
    """Lee una lista de seq_ix desde JSON (lista) o ``.npy``; rechaza duplicados."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{label} no existe: {path}")
    if path.suffix == ".npy":
        values = np.load(path)
    else:
        raw = json.loads(path.read_text())
        if isinstance(raw, dict) and "ids" in raw:
            raw = raw["ids"]
        if not isinstance(raw, list):
            raise ValueError(f"{label} debe ser una lista JSON de seq_ix (o un mapa con 'ids')")
        values = np.asarray(raw, dtype=np.int64)
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    if len(np.unique(values)) != len(values):
        raise ValueError(f"{label} contiene seq_ix duplicados")
    return values


def _restrict_train_ids(train_ids: np.ndarray, requested: np.ndarray) -> np.ndarray:
    """``train.train_ids``: restringe el pool de train a una lista explícita (debe ser subconjunto del pool del fold)."""
    pool = set(int(value) for value in np.asarray(train_ids).tolist())
    outside = [int(value) for value in requested.tolist() if int(value) not in pool]
    if outside:
        raise ValueError(f"train.train_ids contiene seq_ix fuera del pool de train de este fold: {outside[:5]}")
    return np.sort(np.asarray(requested, dtype=np.int64))


def _load_sequence_sampling_weights(path: str | Path, train_ids: np.ndarray, train_groups: np.ndarray, n_row_groups: int) -> np.ndarray:
    """Pesos de muestreo por secuencia de train, normalizados a probabilidad y alineados con ``train_groups``.

    Acepta ``.npz`` con ``seq_ids`` y ``weights`` (cada seq_ix de train debe estar) o ``.npy`` 1-D alineado con los row groups
    de ``train.parquet``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"train.sequence_sampling_weights no existe: {path}")
    if path.suffix == ".npz":
        payload = np.load(path)
        if "seq_ids" not in payload or "weights" not in payload:
            raise ValueError("train.sequence_sampling_weights .npz requiere 'seq_ids' y 'weights'")
        seq_ids = np.asarray(payload["seq_ids"], dtype=np.int64).reshape(-1)
        weights_all = np.asarray(payload["weights"], dtype=np.float64).reshape(-1)
        if len(seq_ids) != len(weights_all):
            raise ValueError("seq_ids y weights deben tener la misma longitud")
        mapping = {int(seq): float(weight) for seq, weight in zip(seq_ids.tolist(), weights_all.tolist())}
        missing = [int(seq) for seq in np.asarray(train_ids).tolist() if int(seq) not in mapping]
        if missing:
            raise ValueError(f"train.sequence_sampling_weights no cubre seq_ix de train: {missing[:5]}")
        weights = np.asarray([mapping[int(seq)] for seq in np.asarray(train_ids).tolist()], dtype=np.float64)
    else:
        weights_all = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
        if len(weights_all) != int(n_row_groups):
            raise ValueError(f"train.sequence_sampling_weights .npy debe tener un peso por row group de train ({n_row_groups})")
        weights = weights_all[np.asarray(train_groups, dtype=np.int64)]
    if not np.isfinite(weights).all() or (weights < 0.0).any() or float(weights.sum()) <= 0.0:
        raise ValueError("train.sequence_sampling_weights debe ser finito, no negativo y con suma positiva")
    return weights / weights.sum()


class _WeightedRowGroupDataset(RowGroupDataset):
    """``RowGroupDataset`` que, en cada época, sortea ``len(groups)`` secuencias CON reposición según ``weights``.

    El sorteo depende sólo de ``(seed, epoch)``: es determinista y no consume el generador global.
    """

    def __init__(self, path, groups, weights, seed: int = 0, **kwargs):
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(weights) != len(np.asarray(list(groups))):
            raise ValueError("weights debe tener un valor por grupo")
        self.sampling_weights = weights / weights.sum()
        super().__init__(path, groups, seed=seed, shuffle=True, **kwargs)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = np.random.default_rng([int(self.seed), int(self.epoch), 51])
        self._order = rng.choice(len(self.base_groups), size=len(self.base_groups), replace=True, p=self.sampling_weights)


class _MixedBatchLoader:
    """Intercala lotes homogéneos de varios orígenes en una sola época.

    Se usa sólo con ``train.extra_sources``. El camino histórico sigue iterando el
    ``DataLoader`` de train directamente, para no alterar su orden ni su consumo de
    aleatoriedad cuando no se declara ninguna fuente adicional.
    """

    def __init__(self, streams: list[dict], seed: int, interleave: str = "round_robin"):
        if not streams:
            raise ValueError("_MixedBatchLoader requiere al menos una fuente")
        interleave = str(interleave).lower()
        if interleave not in EXTRA_INTERLEAVE_MODES:
            raise ValueError(f"train.extra_interleave debe ser uno de {sorted(EXTRA_INTERLEAVE_MODES)}")
        self.streams = streams
        self.seed = int(seed)
        self.interleave = interleave
        self.epoch = 0
        self._schedule: list[int] = []
        self.set_epoch(0)

    def __len__(self) -> int:
        return int(sum(len(stream["loader"]) for stream in self.streams))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        for index, stream in enumerate(self.streams):
            stream["dataset"].set_epoch(self.epoch * 1_000_003 + index)
        remaining = [len(stream["loader"]) for stream in self.streams]
        if self.interleave == "uniform":
            self._schedule = _uniform_interleave_schedule(remaining)
            return
        schedule: list[int] = []
        # Round-robin determinista: los orígenes aparecen desde el inicio de la
        # época, pero nunca se mezclan secuencias de parquets distintos dentro de
        # un lote. No es una fase separada.
        while any(remaining):
            for index, count in enumerate(remaining):
                if count:
                    schedule.append(index)
                    remaining[index] -= 1
        self._schedule = schedule

    def __iter__(self):
        iterators = [iter(stream["loader"]) for stream in self.streams]
        for index in self._schedule:
            yield next(iterators[index]), self.streams[index]


class EMAState:
    """Copia EMA de parámetros actualizada sólo después de cada paso del optimizador."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        if not 0.0 <= self.decay < 1.0:
            raise ValueError("train.ema_decay debe estar en [0, 1)")
        self.shadow = {name: value.detach().clone() for name, value in model.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, value in model.state_dict().items():
                self.shadow[name].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def clone(self) -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.shadow.items()}


def _row_weights(
    q: torch.Tensor | None,
    mask: torch.Tensor,
    alpha: float,
    *,
    q_floor: float = 0.25,
) -> torch.Tensor | None:
    """Normaliza el peso q dentro de cada secuencia; alpha=0 no toca el camino histórico."""
    if alpha <= 0.0:
        return None
    if q is None:
        raise ValueError("train.q_alpha > 0 requiere train.q_path")
    q = q.to(dtype=torch.float32)
    if q.shape != mask.shape or not torch.isfinite(q).all():
        raise ValueError("q debe ser finita y tener forma (B, T)")
    selected = mask.to(dtype=q.dtype)
    count = selected.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_q = (q * selected).sum(dim=1, keepdim=True) / count
    if not np.isfinite(q_floor) or q_floor < 0.0 or q_floor > 4.0:
        raise ValueError("q_floor debe estar entre 0 y 4")
    raw = ((1.0 - float(alpha)) + float(alpha) * q / mean_q.clamp_min(1e-8)).clamp(float(q_floor), 4.0)
    mean_r = (raw * selected).sum(dim=1, keepdim=True) / count
    return raw / mean_r.clamp_min(1e-8)


class PearsonAuxState:
    """Estado EMA de E83, compartido por los trozos TBPTT y por todas las épocas."""

    def __init__(self):
        self.mean_y: torch.Tensor | None = None
        self.mean_pred: torch.Tensor | None = None
        self.var_y: torch.Tensor | None = None
        self.var_pred: torch.Tensor | None = None
        self.last_loss: torch.Tensor | None = None
        self.steps = 0


def _validate_pearson_aux_config(value) -> dict | None:
    """Valida la configuración de E83 sin activar nada cuando la clave no existe."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("train.pearson_aux debe ser null o un mapa")
    unknown = sorted(set(value) - {"beta", "momentum"})
    if unknown:
        raise ValueError(f"train.pearson_aux tiene claves desconocidas: {unknown}")
    beta = float(value.get("beta", 0.0))
    momentum = float(value.get("momentum", 0.99))
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError("train.pearson_aux.beta debe ser finito y no negativo")
    if not np.isfinite(momentum) or momentum < 0.0 or momentum >= 1.0:
        raise ValueError("train.pearson_aux.momentum debe estar en [0, 1)")
    return {"beta": beta, "momentum": momentum}


def _validate_distill_alpha_tail_config(value) -> dict | None:
    """Valida la configuración de E85; ``threshold`` se agrega sólo después del muestreo de train."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("train.distill_alpha_tail debe ser null o un mapa")
    unknown = sorted(set(value) - {"alpha", "quantile", "threshold", "sample_sequences", "sample_rows"})
    if unknown:
        raise ValueError(f"train.distill_alpha_tail tiene claves desconocidas: {unknown}")
    alpha = float(value.get("alpha", 0.0))
    quantile = float(value.get("quantile", 0.8))
    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError("train.distill_alpha_tail.alpha debe estar en [0, 1]")
    if not np.isfinite(quantile) or quantile < 0.0 or quantile > 1.0:
        raise ValueError("train.distill_alpha_tail.quantile debe estar en [0, 1]")
    result = {"alpha": alpha, "quantile": quantile}
    if "threshold" in value:
        threshold = float(value["threshold"])
        if not np.isfinite(threshold) or threshold < 0.0:
            raise ValueError("train.distill_alpha_tail.threshold debe ser finito y no negativo")
        result["threshold"] = threshold
    for key in ("sample_sequences", "sample_rows"):
        if key in value:
            result[key] = int(value[key])
            if result[key] <= 0:
                raise ValueError(f"train.distill_alpha_tail.{key} debe ser positivo")
    return result


def _sample_distill_alpha_tail_threshold(
    data_path: Path,
    train_groups: np.ndarray,
    quantile: float,
    seed: int,
    max_sequences: int = 64,
) -> tuple[float, int, int]:
    """Calcula una vez el umbral de E85 leyendo como máximo 64 row groups de train."""
    groups = np.asarray(train_groups, dtype=np.int64)
    if groups.ndim != 1 or len(groups) == 0:
        raise ValueError("E85 requiere por lo menos una secuencia de train para estimar el umbral")
    sample_size = min(len(groups), int(max_sequences))
    if len(groups) > sample_size:
        rng = np.random.default_rng(int(seed) + 85_036)
        groups = np.sort(rng.choice(groups, size=sample_size, replace=False))
    parquet = pq.ParquetFile(str(data_path))
    values = []
    for group in groups.tolist():
        table = parquet.read_row_group(int(group), columns=list(WNN33_TARGET_COLUMNS), use_threads=False)
        targets = np.column_stack([table[column].to_numpy() for column in WNN33_TARGET_COLUMNS]).astype(np.float32)
        if targets.ndim != 2 or targets.shape[1] != 2 or not np.isfinite(targets).all():
            raise ValueError(f"row group {group}: targets inválidos para E85")
        values.append(np.abs(np.clip(targets, -2.0, 2.0)).reshape(-1))
    absolute_targets = np.concatenate(values)
    threshold = float(np.quantile(absolute_targets, float(quantile)))
    return threshold, int(len(groups)), int(absolute_targets.size)


def _pearson_aux_term(
    pred: torch.Tensor,
    target: torch.Tensor,
    base_w: torch.Tensor,
    config: dict,
    state: PearsonAuxState,
) -> torch.Tensor:
    """E83: beta por el promedio de ``1-rho`` entre los dos targets.

    ``base_w`` es exactamente la masa de la pérdida principal. La EMA no recibe gradiente; el promedio y la
    varianza del pred del lote actual sí conservan gradiente al construir el estimador usado por este paso.
    """
    beta = float(config["beta"])
    if beta <= 0.0:
        return pred.sum() * 0.0
    momentum = float(config["momentum"])
    y = torch.clamp(target, -2.0, 2.0).detach()
    weights = base_w.detach()
    total = weights.sum(dim=(0, 1))
    eps = torch.finfo(pred.dtype).eps
    safe_total = total.clamp_min(eps)
    mean_y_batch = (weights * y).sum(dim=(0, 1)) / safe_total
    mean_pred_batch = (weights * pred).sum(dim=(0, 1)) / safe_total
    var_y_batch = (weights * (y - mean_y_batch).square()).sum(dim=(0, 1)) / safe_total
    var_pred_batch = (weights * (pred - mean_pred_batch.unsqueeze(0).unsqueeze(0)).square()).sum(dim=(0, 1)) / safe_total

    first = state.mean_y is None
    if first:
        mean_y = mean_y_batch
        mean_pred = mean_pred_batch
        var_y = var_y_batch
        var_pred = var_pred_batch
    else:
        old_mean_y = state.mean_y.to(device=pred.device, dtype=pred.dtype)
        old_mean_pred = state.mean_pred.to(device=pred.device, dtype=pred.dtype)
        old_var_y = state.var_y.to(device=pred.device, dtype=pred.dtype)
        old_var_pred = state.var_pred.to(device=pred.device, dtype=pred.dtype)
        mean_y = momentum * old_mean_y + (1.0 - momentum) * mean_y_batch
        mean_pred = momentum * old_mean_pred + (1.0 - momentum) * mean_pred_batch
        var_y = momentum * old_var_y + (1.0 - momentum) * var_y_batch
        var_pred = momentum * old_var_pred + (1.0 - momentum) * var_pred_batch

    centered_y = y - mean_y.unsqueeze(0).unsqueeze(0)
    centered_pred = pred - mean_pred.unsqueeze(0).unsqueeze(0)
    covariance = (weights * centered_y * centered_pred).sum(dim=(0, 1)) / safe_total
    variance_floor = float(1e-8) ** 2
    valid = (total > 1e-8) & (var_y > variance_floor) & (var_pred > variance_floor)
    rho = covariance / torch.sqrt(var_y.clamp_min(variance_floor) * var_pred.clamp_min(variance_floor))
    rho = torch.where(valid, rho.clamp(-1.0, 1.0), torch.zeros_like(rho))
    result = beta * (1.0 - rho).mean()

    with torch.no_grad():
        state.mean_y = mean_y.detach().clone()
        state.mean_pred = mean_pred.detach().clone()
        state.var_y = var_y.detach().clone()
        state.var_pred = var_pred.detach().clone()
        state.last_loss = result.detach().clone()
        state.steps += 1
    return result


def _validate_aux_targets_config(value) -> dict | None:
    """Valida la interfaz YAML de C5 antes de leer datos o crear módulos."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("train.aux_targets debe ser null o un mapa")
    unknown = sorted(set(value) - {"shifts", "future_delta", "weight", "loss"})
    if unknown:
        raise ValueError(f"train.aux_targets tiene claves desconocidas: {unknown}")
    shifts = value.get("shifts", [])
    if not isinstance(shifts, list):
        raise ValueError("train.aux_targets.shifts debe ser una lista")
    try:
        shifts = [int(item) for item in shifts]
    except (TypeError, ValueError) as exc:
        raise ValueError("train.aux_targets.shifts debe contener enteros") from exc
    if len(set(shifts)) != len(shifts) or any(item >= 0 for item in shifts):
        raise ValueError("train.aux_targets.shifts debe contener desplazamientos negativos sin repetir")
    future_delta = value.get("future_delta")
    if future_delta is not None:
        try:
            future_delta = int(future_delta)
        except (TypeError, ValueError) as exc:
            raise ValueError("train.aux_targets.future_delta debe ser entero o null") from exc
        if future_delta <= 0:
            raise ValueError("train.aux_targets.future_delta debe ser positivo o null")
    if not shifts and future_delta is None:
        raise ValueError("train.aux_targets debe activar shifts o future_delta")
    weight = float(value.get("weight", 0.1))
    loss = str(value.get("loss", "wmse")).lower()
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("train.aux_targets.weight debe ser no negativo y finito")
    if loss != "wmse":
        raise ValueError("train.aux_targets.loss debe ser 'wmse'")
    return {"shifts": shifts, "future_delta": future_delta, "weight": weight, "loss": loss}


def _validate_aux_future_config(value) -> dict | None:
    """Valida la interfaz YAML de G1; ``scale_path`` sólo identifica las escalas congeladas."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("train.aux_future debe ser null o un mapa")
    unknown = sorted(set(value) - {"horizons", "weight", "scale_path"})
    if unknown:
        raise ValueError(f"train.aux_future tiene claves desconocidas: {unknown}")
    horizons = value.get("horizons", [])
    if not isinstance(horizons, list):
        raise ValueError("train.aux_future.horizons debe ser una lista")
    try:
        horizons = [int(item) for item in horizons]
    except (TypeError, ValueError) as exc:
        raise ValueError("train.aux_future.horizons debe contener enteros") from exc
    if not horizons or len(set(horizons)) != len(horizons) or any(item <= 0 for item in horizons):
        raise ValueError("train.aux_future.horizons debe contener enteros positivos sin repetir")
    weight = float(value.get("weight", 0.1))
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("train.aux_future.weight debe ser no negativo y finito")
    scale_path = value.get("scale_path")
    if scale_path is not None and not isinstance(scale_path, str):
        raise ValueError("train.aux_future.scale_path debe ser texto")
    return {"horizons": horizons, "weight": weight, "scale_path": scale_path}


def _read_target_values(data_path: Path, row_group: int) -> np.ndarray:
    table = pq.ParquetFile(str(data_path)).read_row_group(int(row_group), columns=WNN33_TARGET_COLUMNS, use_threads=False)
    values = np.column_stack([table[column].to_numpy() for column in WNN33_TARGET_COLUMNS]).astype(np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError(f"row group {row_group} tiene targets inválidos")
    return values


def _fit_aux_target_scales(data_path: Path, train_groups: np.ndarray, spec: dict) -> np.ndarray:
    """Ajusta sd fija por target sobre hasta 30 row groups del train seleccionado."""
    terms = [("shift", value) for value in spec["shifts"]]
    if spec["future_delta"] is not None:
        terms.append(("future_delta", spec["future_delta"]))
    sums = np.zeros((len(terms), 2), dtype=np.float64)
    squares = np.zeros_like(sums)
    counts = np.zeros(len(terms), dtype=np.int64)
    for group in np.asarray(train_groups, dtype=np.int64)[:30].tolist():
        y = _read_target_values(data_path, int(group))
        for index, (kind, amount) in enumerate(terms):
            if kind == "shift":
                source = np.arange(y.shape[0])
                destination = source + int(amount)
                valid = (destination >= 0) & (destination < y.shape[0])
                values = y[destination[valid]]
            else:
                source = np.arange(y.shape[0] - int(amount))
                values = y[source + int(amount)] - y[source]
            if len(values):
                sums[index] += values.sum(axis=0)
                squares[index] += np.square(values).sum(axis=0)
                counts[index] += len(values)
    if not np.all(counts > 0):
        raise ValueError("train.aux_targets no pudo ajustar sd para todos los desplazamientos")
    variance = np.maximum(squares / counts[:, None] - np.square(sums / counts[:, None]), 0.0)
    scales = np.maximum(np.sqrt(variance), 1e-3).astype(np.float32)
    if not np.isfinite(scales).all():
        raise ValueError("train.aux_targets produjo escalas no finitas")
    return scales


def _prepare_auxiliary_specs(data_path: Path, train_groups: np.ndarray, train_cfg: dict) -> tuple[dict | None, dict | None, dict]:
    """Devuelve especificaciones estructurales con escalas congeladas y procedencia auditable."""
    raw_targets = _validate_aux_targets_config(train_cfg.get("aux_targets"))
    raw_future = _validate_aux_future_config(train_cfg.get("aux_future"))
    if raw_targets is None and raw_future is None:
        return None, None, {"targets": None, "future": None}
    target_spec = None
    if raw_targets is not None:
        scales = _fit_aux_target_scales(data_path, train_groups, raw_targets)
        target_spec = dict(raw_targets, scales=scales.tolist())
    future_spec = None
    if raw_future is not None:
        pretext_cfg = train_cfg.get("pretext")
        pretext_cfg = pretext_cfg if isinstance(pretext_cfg, dict) else {}
        scale_path = raw_future["scale_path"] or pretext_cfg.get("scale_path")
        if not scale_path:
            raise ValueError("train.aux_future requiere scale_path con escalas de summary16")
        scale_path = Path(scale_path)
        if not scale_path.exists():
            raise FileNotFoundError(f"train.aux_future.scale_path no existe: {scale_path}")
        stats_path = Path(pretext_cfg.get("stats", "configs/input_stats_wnn33.json"))
        if not stats_path.exists():
            raise FileNotFoundError(f"train.aux_future necesita estadísticas: {stats_path}")
        scales, fit_groups = load_innovation_scales(scale_path, raw_future["horizons"], "summary16", SUMMARY16_DIM)
        future_spec = {"horizons": raw_future["horizons"], "weight": raw_future["weight"], "scales": scales.tolist()}
        future_spec["scale_path"] = str(scale_path)
        future_spec["stats_path"] = str(stats_path)
        provenance = {"fit_row_groups": [int(value) for value in fit_groups.tolist()], "scale_path": str(scale_path), "stats_path": str(stats_path)}
    else:
        provenance = {}
    if target_spec is not None:
        provenance["target_scale_row_groups"] = [int(value) for value in np.asarray(train_groups, dtype=np.int64)[:30].tolist()]
    return target_spec, future_spec, {"targets": target_spec, "future": future_spec, **provenance}


def _aux_target_terms(y: torch.Tensor, q: torch.Tensor | None, spec: dict) -> list[dict]:
    """Construye C5 sobre la secuencia completa; las máscaras sólo permiten índices de esa secuencia."""
    if y.ndim != 3 or y.shape[-1] != 2:
        raise ValueError("y debe tener forma (B,T,2) para aux_targets")
    batch, length, _ = y.shape
    if q is not None and q.shape != (batch, length):
        raise ValueError("q debe tener forma (B,T) para aux_targets")
    terms = []
    scales = torch.as_tensor(spec["scales"], device=y.device, dtype=y.dtype)
    index = 0
    source_all = torch.arange(length, device=y.device)
    for shift in spec["shifts"]:
        destination = source_all + int(shift)
        valid = (destination >= 0) & (destination < length)
        source = source_all[valid]
        dest = destination[valid]
        target = y.new_zeros((batch, length, 2))
        target[:, source] = y.index_select(1, dest)
        q_dest = y.new_ones((batch, length)) if q is None else q.new_ones((batch, length))
        if q is not None:
            q_dest[:, source] = q.index_select(1, dest)
        terms.append({"key": f"targets:shift_{str(shift).replace('-', 'm')}", "target": target / scales[index], "mask": valid.unsqueeze(0).expand(batch, -1), "weight": torch.clamp(target, -2.0, 2.0).abs() * q_dest.unsqueeze(-1)})
        index += 1
    if spec["future_delta"] is not None:
        horizon = int(spec["future_delta"])
        valid = source_all + horizon < length
        source = source_all[valid]
        dest = source + horizon
        target = y.new_zeros((batch, length, 2))
        target[:, source] = y.index_select(1, dest) - y.index_select(1, source)
        q_dest = y.new_ones((batch, length)) if q is None else q.new_ones((batch, length))
        if q is not None:
            q_dest[:, source] = q.index_select(1, dest)
        terms.append({"key": f"targets:future_delta_{horizon}", "target": target / scales[index], "mask": valid.unsqueeze(0).expand(batch, -1), "weight": torch.clamp(y.new_zeros((batch, length, 2)).index_copy(1, source, y.index_select(1, dest)), -2.0, 2.0).abs() * q_dest.unsqueeze(-1)})
    return terms


def _aux_wmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor, sequence_loss: str) -> torch.Tensor:
    if weight.shape != pred.shape:
        raise ValueError("peso auxiliar debe tener la misma forma que predicción/target")
    selected = mask.unsqueeze(-1).to(dtype=pred.dtype)
    err = (pred - target).square() * weight * selected
    denominator = weight * selected
    eps = torch.finfo(pred.dtype).eps
    if sequence_loss in {"per_sequence_wmse", "per_sequence_target_wmse", "global_mass_wmse"}:
        if sequence_loss == "per_sequence_target_wmse":
            mass = denominator.sum(dim=1)
            values = err.sum(dim=1) / mass.clamp_min(eps)
            valid = mass > eps
            return values[valid].mean() if bool(valid.any()) else pred.sum() * 0.0
        mass = denominator.sum(dim=(1, 2))
        values = err.sum(dim=(1, 2)) / mass.clamp_min(eps)
        valid = mass > eps
        return values[valid].mean() if bool(valid.any()) else pred.sum() * 0.0
    return err.sum() / denominator.sum().clamp_min(eps)


def _aux_targets_loss(predictions: dict[str, torch.Tensor], terms: list[dict], start: int, stop: int, sequence_loss: str) -> torch.Tensor:
    values = []
    for term in terms:
        prediction = predictions.get(term["key"])
        if prediction is None:
            raise ValueError(f"falta la cabeza auxiliar {term['key']}")
        values.append(_aux_wmse(prediction, term["target"][:, start:stop], term["mask"][:, start:stop], term["weight"][:, start:stop], sequence_loss))
    return torch.stack(values).mean() if values else next(iter(predictions.values())).sum() * 0.0


def _aux_future_loss(predictions: dict[str, torch.Tensor], labels: torch.Tensor, masks: torch.Tensor, horizons: list[int], start: int, stop: int, sequence_loss: str) -> torch.Tensor:
    values = []
    for index, horizon in enumerate(horizons):
        key = f"future:horizon_{horizon}"
        prediction = predictions.get(key)
        if prediction is None:
            raise ValueError(f"falta la cabeza auxiliar {key}")
        valid = masks[:, start:stop, index]
        target = labels[:, start:stop, index]
        safe_target = torch.where(valid.unsqueeze(-1), target, torch.zeros_like(target))
        error = torch.where(valid.unsqueeze(-1), (prediction - safe_target).square(), torch.zeros_like(prediction))
        denominator = valid.sum(dim=1).to(dtype=error.dtype) * error.shape[-1]
        per_sequence = error.sum(dim=(1, 2)) / denominator.clamp_min(torch.finfo(error.dtype).eps)
        eligible = denominator > torch.finfo(error.dtype).eps
        values.append(per_sequence[eligible].mean() if bool(eligible.any()) else prediction.sum() * 0.0)
    return torch.stack(values).mean() if values else labels.sum() * 0.0


def _reduce_weighted(
    err: torch.Tensor,
    w: torch.Tensor,
    sequence_loss: str,
    full_mass,
    n_chunks: int,
    pred: torch.Tensor,
    denominator_w: torch.Tensor | None = None,
):
    """Reduce ``err`` (ya multiplicado por ``w``) según ``sequence_loss``.

    - ``batch``: una sola masa para todo el lote/trozo (camino histórico).
    - ``per_sequence_wmse``: masa por secuencia (targets sumados) dentro del trozo; cada secuencia pesa igual.
    - ``per_sequence_target_wmse``: masa por (secuencia, target) dentro del trozo, como la métrica (WP por target y secuencia).
    - ``global_mass_wmse``: masa por (secuencia, target) de la secuencia COMPLETA (``full_mass``), escalada por ``n_chunks``: la suma de
      los trozos reproduce la wMSE por secuencia y target de los 20.000 pasos (control propuesto en la estrategia 2).
    """
    eps = torch.finfo(pred.dtype).eps
    denominator_w = w if denominator_w is None else denominator_w
    if sequence_loss == "per_sequence_wmse":
        mass = denominator_w.sum(dim=(1, 2))
        valid = mass > eps
        if not bool(valid.any()):
            return pred.sum() * 0.0
        return (err.sum(dim=(1, 2))[valid] / mass[valid]).mean()
    if sequence_loss == "per_sequence_target_wmse":
        mass = denominator_w.sum(dim=1)
        valid = mass > eps
        if not bool(valid.any()):
            return pred.sum() * 0.0
        return (err.sum(dim=1)[valid] / mass[valid]).mean()
    if sequence_loss == "global_mass_wmse":
        mass = full_mass.to(dtype=pred.dtype)
        if mass.shape != w.shape[::2]:
            raise ValueError("full_mass debe tener forma (B, K)")
        valid = mass > eps
        if not bool(valid.any()):
            return pred.sum() * 0.0
        return float(n_chunks) * (err.sum(dim=1)[valid] / mass[valid]).mean()
    return err.sum() / denominator_w.sum().clamp_min(eps)


def _validate_loss_basis_options(
    target_weight_power: float,
    loss_basis: str,
    loss_basis_weights: str,
) -> tuple[float, str, str]:
    """Valida y normaliza las opciones E66/E67 de la pérdida WMSE."""
    power = float(target_weight_power)
    basis = str(loss_basis).lower()
    basis_weights = str(loss_basis_weights).lower()
    if not np.isfinite(power) or power < 0.0:
        raise ValueError("train.target_weight_power debe ser finito y no negativo")
    if basis not in {"original", "sum_diff"}:
        raise ValueError("train.loss_basis debe ser 'original' o 'sum_diff'")
    if basis_weights not in {"own", "shared"}:
        raise ValueError("train.loss_basis_weights debe ser 'own' o 'shared'")
    return power, basis, basis_weights


def _rotate_loss_basis(values: torch.Tensor) -> torch.Tensor:
    """Rota las dos salidas a (S, D), preservando el orden exacto de las sumas."""
    return torch.stack((values[..., 0] + values[..., 1], values[..., 0] - values[..., 1]), dim=-1)


def _loss_basis_tensors(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    row_weight: torch.Tensor | None,
    target_weight_power: float,
    loss_basis: str,
    loss_basis_weights: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Devuelve predicción, target y pesos ya expresados en la base de pérdida elegida."""
    power, basis, basis_weights = _validate_loss_basis_options(
        target_weight_power, loss_basis, loss_basis_weights
    )
    y = torch.clamp(target, -2.0, 2.0)
    if basis == "original":
        loss_pred = pred
        loss_target = y
        # La rama explícita p=1 conserva literalmente la operación histórica y su redondeo.
        component_weight = y.abs() if power == 1.0 else y.abs().pow(power)
    else:
        loss_pred = _rotate_loss_basis(pred)
        loss_target = _rotate_loss_basis(y)
        if basis_weights == "own":
            component_weight = loss_target.abs() if power == 1.0 else loss_target.abs().pow(power)
        else:
            shared = y.abs().sum(dim=-1, keepdim=True) * 0.5
            shared = shared if power == 1.0 else shared.pow(power)
            component_weight = shared.expand_as(loss_target)
    base_w = component_weight * mask.to(dtype=pred.dtype).unsqueeze(-1)
    if row_weight is not None:
        base_w = base_w * row_weight.to(dtype=pred.dtype).unsqueeze(-1)
    return loss_pred, loss_target, base_w


def _batch_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    kind: str,
    row_weight: torch.Tensor | None = None,
    teacher: torch.Tensor | None = None,
    distill_alpha: float = 0.0,
    sequence_loss: str = "batch",
    full_mass: torch.Tensor | None = None,
    n_chunks: int = 1,
    gate: torch.Tensor | None = None,
    tail_head: dict | None = None,
    tail_reweight: float = 0.0,
    tail_threshold: float = 2.0,
    distill_weight: str = "base",
    target_weight_power: float = 1.0,
    loss_basis: str = "original",
    loss_basis_weights: str = "own",
    sign_logits: torch.Tensor | None = None,
    sign_bce_weight: float = 0.0,
    distill_alpha_tail: dict | None = None,
    pearson_aux: dict | None = None,
    pearson_aux_state: PearsonAuxState | None = None,
) -> torch.Tensor:
    """Calcula WMSE o el complemento de WP por secuencia y trozo, según el contrato métrico WNN33.

    ``pearson_block`` no se calcula aquí: sus estadísticos viven en los 20.000 pasos y el entrenador lo resuelve
    con ``_pearson_block_two_pass``.
    """
    distill_alpha = float(distill_alpha)
    sequence_loss = str(sequence_loss)
    distill_alpha_tail = _validate_distill_alpha_tail_config(distill_alpha_tail)
    pearson_aux = _validate_pearson_aux_config(pearson_aux)
    target_weight_power, loss_basis, loss_basis_weights = _validate_loss_basis_options(
        target_weight_power, loss_basis, loss_basis_weights
    )
    if sequence_loss not in {"batch", "per_sequence_wmse", "per_sequence_target_wmse", "global_mass_wmse"}:
        raise ValueError("train.sequence_loss debe ser 'batch', 'per_sequence_wmse', 'per_sequence_target_wmse' o 'global_mass_wmse'")
    if sequence_loss != "batch" and kind != "wmse":
        raise ValueError("train.sequence_loss distinto de 'batch' requiere train.loss=wmse")
    if sequence_loss == "global_mass_wmse" and full_mass is None:
        raise ValueError("global_mass_wmse requiere full_mass (masa de pesos de la secuencia completa por target)")
    if distill_alpha < 0.0 or distill_alpha > 1.0:
        raise ValueError("distill_alpha debe estar en [0, 1]")
    if distill_weight not in {"base", "uniform"}:
        raise ValueError("train.distill_weight debe ser 'base' (|y|·q^α, histórico) o 'uniform' (todas las filas válidas pesan 1)")
    if distill_weight == "uniform" and sequence_loss == "global_mass_wmse":
        raise ValueError("train.distill_weight=uniform no es compatible con global_mass_wmse")
    tail_alpha = 0.0 if distill_alpha_tail is None else float(distill_alpha_tail["alpha"])
    distill_enabled = distill_alpha > 0.0 or tail_alpha > 0.0
    if tail_alpha > 0.0 and "threshold" not in distill_alpha_tail:
        raise ValueError("E85 requiere distill_alpha_tail.threshold ya calculado")
    if kind == "pearson":
        if target_weight_power != 1.0 or loss_basis != "original":
            raise ValueError("train.target_weight_power/loss_basis requieren train.loss=wmse")
        if distill_enabled or distill_alpha_tail is not None or pearson_aux is not None and pearson_aux["beta"] > 0.0 or tail_head is not None or tail_reweight > 0.0:
            raise ValueError("las cabezas/ponderaciones de cola requieren train.loss=wmse")
        return 1.0 - wp_loss_torch(pred, target, mask, row_weight=row_weight)
    if kind == "pearson_block":
        raise ValueError("pearson_block requiere el camino de dos pasadas sobre la secuencia completa")
    if kind != "wmse":
        raise ValueError("train.loss debe ser 'wmse', 'pearson' o 'pearson_block'")
    if loss_basis != "original" and pred.shape[-1] != 2:
        raise ValueError("train.loss_basis='sum_diff' requiere dos targets")
    if distill_enabled:
        if teacher is None:
            raise ValueError("la destilación requiere predicciones teacher")
        if teacher.shape != pred.shape or not torch.isfinite(teacher).all():
            raise ValueError("teacher debe ser finito y tener la misma forma que pred")
    if tail_reweight < 0.0:
        raise ValueError("tail_reweight debe ser no negativo")
    sign_bce_weight = float(sign_bce_weight)
    if sign_bce_weight < 0.0 or not np.isfinite(sign_bce_weight):
        raise ValueError("train.sign_bce_weight debe ser no negativo y finito")
    if sign_bce_weight > 0.0:
        if sign_logits is None or sign_logits.shape != pred.shape:
            raise ValueError("sign_bce_weight > 0 requiere sign_logits con la forma de pred")
    if tail_head is not None and not isinstance(tail_head, dict):
        raise ValueError("tail_head debe ser un mapa normalizado")
    loss_pred, y, base_w = _loss_basis_tensors(
        pred, target, mask, row_weight, target_weight_power, loss_basis, loss_basis_weights
    )
    tail_label = None
    if tail_head is not None or tail_reweight > 0.0:
        threshold = float(tail_head.get("tail_threshold", tail_threshold)) if tail_head is not None else float(tail_threshold)
        tail_label = (target.abs().amax(dim=-1) > threshold).to(dtype=pred.dtype)
    main_err = (loss_pred - y).square() * base_w
    if tail_reweight > 0.0:
        # El factor cambia el numerador, pero no el denominador: control isomórfico sin renormalizar.
        main_err = main_err * (1.0 + float(tail_reweight) * tail_label.unsqueeze(-1))
    label_loss = _reduce_weighted(
        main_err, base_w, sequence_loss, full_mass, n_chunks, pred, denominator_w=base_w
    )
    if distill_enabled:
        # E29/T4 (18-sep): con 'uniform' el término del maestro pesa 1 en toda fila válida del trozo (el maestro tiene señal en el 100 % de
        # las filas; con 'base' el 91 % no puntuado casi no recibe gradiente). El término de etiqueta no cambia.
        teacher_w = base_w if distill_weight == "base" else mask.to(dtype=pred.dtype).unsqueeze(-1).expand_as(base_w)
        teacher_err = (
            loss_pred - (teacher if loss_basis == "original" else _rotate_loss_basis(teacher))
        ).square() * teacher_w
        if distill_alpha_tail is None:
            teacher_loss = _reduce_weighted(
                teacher_err, teacher_w, sequence_loss, full_mass, n_chunks, pred
            )
            total = (1.0 - distill_alpha) * label_loss + distill_alpha * teacher_loss
        else:
            threshold = float(distill_alpha_tail["threshold"])
            tail_rows = y.abs().amax(dim=-1) > threshold
            alpha_rows = torch.full_like(tail_rows, distill_alpha, dtype=pred.dtype)
            alpha_rows = torch.where(tail_rows, torch.full_like(alpha_rows, tail_alpha), alpha_rows)
            label_tail_loss = _reduce_weighted(
                main_err * (1.0 - alpha_rows.unsqueeze(-1)),
                base_w, sequence_loss, full_mass, n_chunks, pred,
                denominator_w=base_w,
            )
            teacher_tail_loss = _reduce_weighted(
                teacher_err * alpha_rows.unsqueeze(-1),
                teacher_w, sequence_loss, full_mass, n_chunks, pred,
            )
            total = label_tail_loss + teacher_tail_loss
    else:
        total = label_loss
    if sign_bce_weight > 0.0:
        sign_target = (y > 0.0).to(dtype=pred.dtype)
        sign_weight = y.abs() * mask.to(dtype=pred.dtype).unsqueeze(-1)
        if row_weight is not None:
            sign_weight = sign_weight * row_weight.to(dtype=pred.dtype).unsqueeze(-1)
        sign_loss = F.binary_cross_entropy_with_logits(
            sign_logits, sign_target, weight=sign_weight, reduction="sum"
        ) / sign_weight.sum().clamp_min(torch.finfo(pred.dtype).eps)
        total = total + sign_bce_weight * sign_loss
    if tail_head is not None:
        if tail_label is None:
            raise AssertionError("tail_label debe existir con tail_head")
        gate_bce_weight = float(tail_head.get("gate_bce_weight", 0.0))
        tail_loss_weight = float(tail_head.get("tail_loss_weight", 0.0))
        if gate_bce_weight > 0.0:
            if gate is None:
                raise ValueError("tail_head con gate_bce_weight > 0 requiere gate")
            gate = gate.squeeze(-1) if gate.ndim == tail_label.ndim + 1 else gate
            if gate.shape != tail_label.shape:
                raise ValueError("gate debe tener forma (B, T) o (B, T, 1)")
            row_r = torch.ones_like(tail_label) if row_weight is None else row_weight.to(dtype=pred.dtype)
            bce_w = row_r * mask.to(dtype=pred.dtype)
            bce_denom = bce_w.sum().clamp_min(torch.finfo(pred.dtype).eps)
            bce = F.binary_cross_entropy(gate, tail_label, weight=bce_w, reduction="sum") / bce_denom
            total = total + gate_bce_weight * bce
        if tail_loss_weight > 0.0:
            tail_err = (loss_pred - y).square() * base_w * tail_label.unsqueeze(-1)
            total = total + tail_loss_weight * _reduce_weighted(
                tail_err, base_w, sequence_loss, full_mass, n_chunks, pred
            )
    if pearson_aux is not None and pearson_aux["beta"] > 0.0:
        if pearson_aux_state is None:
            pearson_aux_state = PearsonAuxState()
        total = total + _pearson_aux_term(pred, target, base_w, pearson_aux, pearson_aux_state)
    return total


def _target_batch_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    kind: str,
    target_index: int,
    *,
    row_weight: torch.Tensor | None = None,
    teacher: torch.Tensor | None = None,
    distill_alpha: float = 0.0,
    sequence_loss: str = "batch",
    full_mass: torch.Tensor | None = None,
    n_chunks: int = 1,
    gate: torch.Tensor | None = None,
    tail_head: dict | None = None,
    tail_reweight: float = 0.0,
    tail_threshold: float = 2.0,
    distill_weight: str = "base",
    target_weight_power: float = 1.0,
    loss_basis: str = "original",
    loss_basis_weights: str = "own",
    sign_logits: torch.Tensor | None = None,
    sign_bce_weight: float = 0.0,
    distill_alpha_tail: dict | None = None,
    pearson_aux: dict | None = None,
    pearson_aux_state: PearsonAuxState | None = None,
) -> torch.Tensor:
    """Calcula el término completo de un target para PCGrad.

    La selección de una sola columna conserva exactamente la máscara, q, la reducción por secuencia y el
    término de destilación de ``_batch_loss``. PCGrad se activa sólo cuando el entrenador opta por esta ruta;
    el camino histórico nunca llama a esta función.
    """
    if target_index not in (0, 1):
        raise ValueError("target_index debe ser 0 o 1")
    column = slice(target_index, target_index + 1)
    selected_mass = None if full_mass is None else full_mass[:, target_index:target_index + 1]
    return _batch_loss(
        pred[..., column],
        target[..., column],
        mask,
        kind,
        row_weight=row_weight,
        teacher=None if teacher is None else teacher[..., column],
        distill_alpha=distill_alpha,
        sequence_loss=sequence_loss,
        full_mass=selected_mass,
        n_chunks=n_chunks,
        gate=None if gate is None else gate[..., column],
        tail_head=tail_head,
        tail_reweight=tail_reweight,
        tail_threshold=tail_threshold,
        distill_weight=distill_weight,
        target_weight_power=target_weight_power,
        loss_basis=loss_basis,
        loss_basis_weights=loss_basis_weights,
        sign_logits=None if sign_logits is None else sign_logits[..., column],
        sign_bce_weight=sign_bce_weight,
        distill_alpha_tail=distill_alpha_tail,
        pearson_aux=pearson_aux,
        pearson_aux_state=pearson_aux_state,
    )


def _pcgrad_combine(
    gradients0: list[torch.Tensor | None],
    gradients1: list[torch.Tensor | None],
    *,
    order: tuple[int, int] = (0, 1),
) -> list[torch.Tensor | None]:
    """Proyecta dos gradientes en conflicto y devuelve su media.

    ``order`` se sortea una vez por paso en el entrenador con un ``random.Random`` sembrado. Los gradientes
    ausentes se tratan como ceros para no descartar parámetros que sólo reciban una de las dos pérdidas.
    """
    if len(gradients0) != len(gradients1):
        raise ValueError("PCGrad requiere listas de gradientes de igual longitud")
    projected = []
    for left, right in zip(gradients0, gradients1):
        if left is None and right is None:
            projected.append(None)
            continue
        reference = left if left is not None else right
        assert reference is not None
        zero = torch.zeros_like(reference)
        projected.append([
            zero if left is None else left.detach().clone(),
            zero if right is None else right.detach().clone(),
        ])
    # Cada tarea se proyecta contra el gradiente original de la otra. La iteración en ``order`` conserva la
    # aleatoriedad determinista pedida por PCGrad sin que la primera proyección cambie el vector de referencia
    # de la segunda; así ambas componentes conflictivas quedan eliminadas en el control positivo.
    original = [None if pair is None else [pair[0].clone(), pair[1].clone()] for pair in projected]
    for item, other in ((order[0], order[1]), (order[1], order[0])):
        for pair, base in zip(projected, original):
            if pair is None or base is None:
                continue
            current, other_gradient = pair[item], base[other]
            denominator = other_gradient.detach().square().sum()
            dot = torch.dot(current.reshape(-1), other_gradient.reshape(-1))
            if bool(dot < 0) and bool(denominator > torch.finfo(current.dtype).eps):
                pair[item] = current - dot / denominator * other_gradient
    result = []
    for pair in projected:
        if pair is None:
            result.append(None)
        else:
            result.append((pair[0] + pair[1]) * 0.5)
    return result


def _pcgrad_backward(
    full_loss: torch.Tensor,
    target_losses: tuple[torch.Tensor, torch.Tensor],
    trunk_parameters: list[torch.nn.Parameter],
    *,
    order: tuple[int, int] = (0, 1),
) -> None:
    """Hace backward completo y reemplaza sólo el gradiente del tronco por PCGrad."""
    gradients0 = torch.autograd.grad(
        target_losses[0], trunk_parameters, retain_graph=True, allow_unused=True
    )
    gradients1 = torch.autograd.grad(
        target_losses[1], trunk_parameters, retain_graph=True, allow_unused=True
    )
    full_loss.backward()
    combined = _pcgrad_combine(list(gradients0), list(gradients1), order=order)
    for parameter, gradient in zip(trunk_parameters, combined):
        if gradient is None:
            continue
        if parameter.grad is None:
            parameter.grad = gradient
        else:
            parameter.grad.copy_(gradient)


def _feature_reduce_weighted(
    err: torch.Tensor,
    row_weight: torch.Tensor,
    sequence_loss: str,
    full_mass: torch.Tensor | None,
    n_chunks: int,
    pred: torch.Tensor,
) -> torch.Tensor:
    """Reduce un escalar de error por fila con la masa de las etiquetas WNN33."""
    eps = torch.finfo(pred.dtype).eps
    mass = row_weight.sum(dim=1)
    if sequence_loss in {"per_sequence_wmse", "per_sequence_target_wmse"}:
        valid = mass > eps
        if not bool(valid.any()):
            return pred.sum() * 0.0
        return (err.sum(dim=1)[valid] / mass[valid]).mean()
    if sequence_loss == "global_mass_wmse":
        if full_mass is None or full_mass.ndim != 2 or full_mass.shape[0] != row_weight.shape[0]:
            raise ValueError("global_mass_wmse requiere full_mass=(B,2) para feature loss")
        full_row_mass = full_mass.to(dtype=pred.dtype).mean(dim=1)
        valid = full_row_mass > eps
        if not bool(valid.any()):
            return pred.sum() * 0.0
        return float(n_chunks) * (err.sum(dim=1)[valid] / full_row_mass[valid]).mean()
    return err.sum() / mass.sum().clamp_min(eps)


def _teacher_loss_components(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    kind: str,
    *,
    hidden: torch.Tensor | None = None,
    row_weight: torch.Tensor | None = None,
    output_teacher: torch.Tensor | None = None,
    distill_alpha: float = 0.0,
    distill_weight: str = "base",
    distill_alpha_tail: dict | None = None,
    teacher_pred: torch.Tensor | None = None,
    teacher_feat: torch.Tensor | None = None,
    feature_proj: nn.Module | None = None,
    teacher_fold_ids: torch.Tensor | None = None,
    point_alpha: float = 0.0,
    feature_lambda: float = 0.0,
    feature_loss: str = "mse",
    sequence_loss: str = "batch",
    full_mass: torch.Tensor | None = None,
    n_chunks: int = 1,
    gate: torch.Tensor | None = None,
    tail_head: dict | None = None,
    tail_reweight: float = 0.0,
    tail_threshold: float = 2.0,
    target_weight_power: float = 1.0,
    loss_basis: str = "original",
    loss_basis_weights: str = "own",
    pearson_aux: dict | None = None,
    pearson_aux_state: PearsonAuxState | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combina la pérdida principal vigente con punto y representación privilegiada.

    ``main`` conserva la pérdida de etiquetas más la destilación de salidas del memmap cuando está activa;
    el término de representación se suma después. Así ``feature_lambda=auto`` puede calibrarse contra la receta
    completa que efectivamente se entrenará.
    """
    point_alpha = float(point_alpha)
    feature_lambda = float(feature_lambda)
    main = _batch_loss(
        pred, target, mask, kind, row_weight=row_weight, sequence_loss=sequence_loss,
        full_mass=full_mass, n_chunks=n_chunks, gate=gate, tail_head=tail_head,
        tail_reweight=tail_reweight, tail_threshold=tail_threshold,
        teacher=output_teacher, distill_alpha=distill_alpha, distill_weight=distill_weight,
        distill_alpha_tail=distill_alpha_tail,
        target_weight_power=target_weight_power, loss_basis=loss_basis,
        loss_basis_weights=loss_basis_weights,
        pearson_aux=pearson_aux, pearson_aux_state=pearson_aux_state,
    )
    zero = pred.sum() * 0.0
    point = zero
    feature = zero
    loss_pred, _, base_w = _loss_basis_tensors(
        pred, target, mask, row_weight, target_weight_power, loss_basis, loss_basis_weights
    )
    if point_alpha > 0.0:
        if teacher_pred is None or teacher_pred.shape != pred.shape or not torch.isfinite(teacher_pred).all():
            raise ValueError("teacher_pred debe ser finito y tener la misma forma que pred")
        point = _reduce_weighted(
            (
                loss_pred
                - (
                    teacher_pred.clamp(-2.0, 2.0)
                    if loss_basis == "original"
                    else _rotate_loss_basis(teacher_pred.clamp(-2.0, 2.0))
                )
            ).square() * base_w,
            base_w, sequence_loss, full_mass, n_chunks, pred,
        )
    if feature_lambda > 0.0:
        if hidden is None or feature_proj is None or teacher_feat is None:
            raise ValueError("feature_lambda > 0 requiere hidden, teacher_feat y feature_proj")
        if hidden.ndim != 3 or hidden.shape[:2] != pred.shape[:2]:
            raise ValueError("hidden debe tener forma (B,T,d_model)")
        if teacher_feat.ndim != 3 or teacher_feat.shape[:2] != pred.shape[:2]:
            raise ValueError("teacher_feat debe tener forma (B,T,k)")
        if not torch.isfinite(teacher_feat).all():
            raise ValueError("teacher_feat debe ser finito")
        student_feat = _apply_feature_projection(hidden, feature_proj, teacher_fold_ids)
        if feature_loss == "mse":
            per_row = (student_feat - teacher_feat).square().mean(dim=-1)
        elif feature_loss == "cosine":
            per_row = 1.0 - F.cosine_similarity(student_feat, teacher_feat, dim=-1, eps=1e-8)
        else:
            raise ValueError("teacher.feature_loss debe ser 'mse' o 'cosine'")
        # La masa por fila es la media de los dos pesos de etiqueta; no se usa la magnitud del teacher.
        row_mass = base_w.mean(dim=-1)
        feature = _feature_reduce_weighted(
            per_row * row_mass, row_mass, sequence_loss, full_mass, n_chunks, pred
        )
    return main + point_alpha * point + feature_lambda * feature, main, point, feature


def _bin_cross_entropy(
    logits: torch.Tensor | None,
    target: torch.Tensor,
    mask: torch.Tensor,
    edges: torch.Tensor,
    row_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """CE suave entre los dos centros de bin más cercanos, sin alterar la salida de regresión."""
    if logits is None:
        return torch.zeros((), dtype=target.dtype, device=target.device)
    clipped = target.clamp(-2.0, 2.0)
    centers = (edges[:-1] + edges[1:]) * 0.5
    width = (centers[1] - centers[0]).clamp_min(torch.finfo(target.dtype).eps)
    position = ((clipped - centers[0]) / width).clamp(0.0, float(len(centers) - 1))
    lower = position.floor().long()
    upper = (lower + 1).clamp_max(len(centers) - 1)
    upper_weight = position - lower.to(position.dtype)
    lower_weight = 1.0 - upper_weight
    log_prob = F.log_softmax(logits, dim=-1)
    nll = -(
        lower_weight * log_prob.gather(-1, lower.unsqueeze(-1)).squeeze(-1)
        + upper_weight * log_prob.gather(-1, upper.unsqueeze(-1)).squeeze(-1)
    )
    weights = mask.to(dtype=nll.dtype)
    if row_weight is not None:
        weights = weights * row_weight.to(dtype=nll.dtype)
    weights = weights.unsqueeze(-1).expand_as(nll)
    denom = weights.sum().clamp_min(torch.finfo(nll.dtype).eps)
    return (nll * weights).sum() / denom


def _tensor(value, device, dtype):
    """Convierte tanto el collate NumPy como el collate tensorial de PyTorch al dispositivo pedido."""
    return value.to(device=device, dtype=dtype) if torch.is_tensor(value) else torch.as_tensor(value, device=device, dtype=dtype)


@torch.no_grad()
def _teacher_forward_batch(teacher: nn.Module, x: torch.Tensor, teacher_batch_chunks: int = 1):
    """Ejecuta el maestro sobre secuencias completas, con chunking opcional sólo en el eje B."""
    n_chunks = max(1, int(teacher_batch_chunks))
    if x.shape[0] == 0:
        raise ValueError("el lote del maestro no puede estar vacío")
    outputs = []
    for x_part in torch.chunk(x, min(n_chunks, x.shape[0]), dim=0):
        outputs.append(teacher(x_part))
    return tuple(torch.cat(parts, dim=0).detach() for parts in zip(*outputs))


def _validate_oof_folds(
    folds_path: str | Path,
    n_row_groups: int,
    checkpoints: list[str | Path],
    *,
    allow_partial_teacher: bool = False,
) -> np.ndarray:
    """Valida el contrato OOF antes de cargar pesos o comenzar el entrenamiento.

    ``fold_of_row_group[r] == k`` significa que el emisor k quedó fuera de la
    secuencia r. Por construcción, su fit es ``fold != k`` y por lo tanto
    ``fit ∩ emit`` es vacío. Si un checkpoint trae una lista explícita de fit
    row groups, también se comprueba contra esa lista para detectar manifiestos
    contaminados de pruebas o de ejecuciones antiguas.
    """
    try:
        payload = json.loads(Path(folds_path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"train.teacher.folds ilegible: {folds_path}") from exc
    values = payload.get("fold_of_row_group") if isinstance(payload, dict) else None
    if not isinstance(values, list) or len(values) != int(n_row_groups):
        raise ValueError(
            f"folds OOF debe tener fold_of_row_group como lista de longitud {n_row_groups}; "
            f"recibió {None if values is None else len(values)}"
        )
    try:
        fold_of = np.asarray(values, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError("fold_of_row_group contiene valores no enteros") from exc
    if np.any(fold_of < 0):
        raise ValueError("fold_of_row_group no puede contener folds negativos")
    n_folds = max(1, int(fold_of.max()) + 1)
    if len(checkpoints) < n_folds and not allow_partial_teacher:
        raise FileNotFoundError(f"faltan checkpoints OOF: se requieren {n_folds}, hay {len(checkpoints)}")
    if len(checkpoints) > n_folds:
        raise ValueError(f"hay {len(checkpoints)} checkpoints pero folds.json sólo usa {n_folds} folds")
    if len(np.unique(fold_of)) != n_folds:
        raise ValueError("fold_of_row_group no cubre todos los folds desde 0")
    missing = [int(k) for k, path in enumerate(checkpoints) if not Path(path).exists()]
    if missing and not allow_partial_teacher:
        raise FileNotFoundError(f"faltan checkpoints OOF para folds {missing}")
    # No se puede aceptar un emisor parcial: cada row group que se va a emitir
    # debe tener maestro, incluso cuando allow_partial_teacher sólo se usa en humo.
    if missing:
        unavailable = np.isin(fold_of, np.asarray(missing, dtype=np.int64))
        if unavailable.any():
            raise FileNotFoundError(f"faltan maestros para {int(unavailable.sum())} row groups emitidos")
    for k, checkpoint in enumerate(checkpoints):
        emit = np.flatnonzero(fold_of == k)
        if emit.size == 0:
            raise ValueError(f"el fold {k} no tiene secuencias emitidas")
        if not Path(checkpoint).exists():
            if allow_partial_teacher:
                continue
            raise FileNotFoundError(f"falta checkpoint OOF: {checkpoint}")
        try:
            raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except Exception:
            raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            fit = raw.get("fit_row_groups", raw.get("fit_groups"))
            if fit is not None:
                fit_set = set(int(x) for x in fit)
                overlap = sorted(set(int(x) for x in emit) & fit_set)
                if overlap:
                    raise ValueError(f"checkpoint OOF contaminado en fold {k}: fit∩emit={overlap[:5]}")
            excluded = raw.get("excluded_fold", raw.get("fit_excluded_fold"))
            if excluded is not None and int(excluded) != k:
                raise ValueError(f"checkpoint OOF {checkpoint} declara excluded_fold={excluded}, se esperaba {k}")
    # Ésta es la prueba estructural del contrato: las secuencias emitidas por k
    # pertenecen al complemento exacto del fit definido para k.
    for k in range(n_folds):
        emit = np.flatnonzero(fold_of == k)
        fit = np.flatnonzero(fold_of != k)
        if np.intersect1d(emit, fit).size:
            raise AssertionError(f"invariante fit∩emit rota para fold {k}")
    if np.unique(np.arange(n_row_groups)).size != n_row_groups or np.unique(fold_of).size != n_folds:
        raise ValueError("la cobertura OOF no es total")
    return fold_of


@torch.inference_mode()
def _dispatch_teacher_batch(
    teachers: list[nn.Module],
    x: torch.Tensor,
    row_groups: torch.Tensor | np.ndarray,
    fold_of_row_group: np.ndarray | None,
    teacher_batch_chunks: int = 1,
):
    """Ejecuta el maestro correcto por grupo y recompone el orden original del lote."""
    if not teachers:
        raise ValueError("se requiere al menos un maestro")
    rows = row_groups.detach().cpu().numpy() if torch.is_tensor(row_groups) else np.asarray(row_groups)
    if rows.ndim != 1 or rows.shape[0] != x.shape[0] or np.any(rows < 0):
        raise ValueError("row_groups debe tener una entrada válida por secuencia del lote")
    if fold_of_row_group is None:
        fold_ids = np.zeros(rows.shape[0], dtype=np.int64)
    else:
        fold_map = np.asarray(fold_of_row_group, dtype=np.int64)
        if np.any(rows >= len(fold_map)):
            raise ValueError("row_group fuera de cobertura de fold_of_row_group")
        fold_ids = fold_map[rows]
    if np.any(fold_ids < 0) or np.any(fold_ids >= len(teachers)):
        raise ValueError("el lote contiene un fold sin maestro")
    pred = [None] * x.shape[0]
    feat = [None] * x.shape[0]
    for fold in np.unique(fold_ids).tolist():
        positions = np.flatnonzero(fold_ids == int(fold))
        index = torch.as_tensor(positions, device=x.device, dtype=torch.long)
        teacher_pred, teacher_feat = _teacher_forward_batch(
            teachers[int(fold)], x.index_select(0, index), teacher_batch_chunks
        )
        for local, position in enumerate(positions.tolist()):
            pred[position] = teacher_pred[local]
            feat[position] = teacher_feat[local]
    return torch.stack(pred, dim=0), torch.stack(feat, dim=0), torch.as_tensor(fold_ids, device=x.device, dtype=torch.long)


def _apply_feature_projection(hidden: torch.Tensor, feature_proj: nn.Module, fold_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Aplica un Linear único o el Linear correspondiente a cada maestro OOF."""
    if isinstance(feature_proj, nn.ModuleList):
        if fold_ids is None or fold_ids.shape != (hidden.shape[0],):
            raise ValueError("feature_proj ModuleList requiere fold_ids=(B,)")
        result = hidden.new_empty((*hidden.shape[:2], feature_proj[0].out_features))
        for fold in torch.unique(fold_ids).tolist():
            positions = torch.nonzero(fold_ids == int(fold), as_tuple=False).flatten()
            result.index_copy_(0, positions, feature_proj[int(fold)](hidden.index_select(0, positions)))
        return result
    return feature_proj(hidden)


def _apply_teacher_control(
    teacher_pred: torch.Tensor,
    teacher_feat: torch.Tensor,
    control: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aplica un control negativo sin cambiar la posición temporal del lote."""
    control = str(control).lower()
    if control == "none":
        return teacher_pred, teacher_feat
    if control == "permute_sequences":
        if teacher_pred.shape[0] < 2:
            raise ValueError("teacher.control=permute_sequences requiere batch_size >= 2")
        order = torch.roll(torch.arange(teacher_pred.shape[0], device=teacher_pred.device), shifts=1)
        return teacher_pred.index_select(0, order), teacher_feat.index_select(0, order)
    if control == "shuffle_time":
        if teacher_pred.shape[:2] != teacher_feat.shape[:2]:
            raise ValueError("teacher_pred y teacher_feat deben compartir B,T")
        indices = torch.stack(
            [torch.randperm(teacher_pred.shape[1], device=teacher_pred.device) for _ in range(teacher_pred.shape[0])],
            dim=0,
        )
        pred = torch.gather(teacher_pred, 1, indices.unsqueeze(-1).expand_as(teacher_pred))
        feat = torch.gather(teacher_feat, 1, indices.unsqueeze(-1).expand_as(teacher_feat))
        return pred, feat
    raise ValueError("teacher.control debe ser 'none', 'permute_sequences' o 'shuffle_time'")


def _gradient_norm(loss: torch.Tensor, parameters) -> float:
    """Norma L2 de gradiente de una componente, sin acumularla en ``.grad``."""
    if not loss.requires_grad:
        return 0.0
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    total = torch.zeros((), dtype=loss.dtype, device=loss.device)
    for gradient in gradients:
        if gradient is not None:
            total = total + gradient.detach().square().sum()
    return float(total.sqrt().detach().cpu())


def _unpack_model_output(
    model, result, return_aux: bool = False, return_hidden: bool = False, return_sign: bool = False
):
    def split_aux(aux):
        if isinstance(aux, dict):
            return aux.get("bin_logits"), aux.get("gate"), aux.get("sign_logits")
        return aux, None, None

    if not isinstance(result, tuple):
        raise ValueError("la salida del modelo WNN33 debe ser una tupla")
    out, h = result[:2]
    offset = 2
    y_prev = result[offset] if getattr(model, "has_output_ema", False) else None
    offset += int(getattr(model, "has_output_ema", False))
    bank = result[offset] if model.has_ema_bank else None
    offset += int(model.has_ema_bank)
    event_state = result[offset] if model.has_event_coordinates else None
    offset += int(model.has_event_coordinates)
    extra_state = result[offset] if getattr(model, "has_extra_inputs", False) else None
    offset += int(getattr(model, "has_extra_inputs", False))
    warmup_state = result[offset] if getattr(model, "has_warmup_context", False) else None
    offset += int(getattr(model, "has_warmup_context", False))
    head_taps_state = result[offset] if getattr(model, "has_head_taps", False) else None
    offset += int(getattr(model, "has_head_taps", False))
    head_split_state = result[offset] if getattr(model, "has_head_split", False) else None
    offset += int(getattr(model, "has_head_split", False))
    if return_aux:
        aux = result[offset]
        bin_logits, gate, sign_logits = split_aux(aux)
        offset += 1
    else:
        bin_logits, gate, sign_logits = None, None, None
    hidden = result[offset] if return_hidden else None
    values = (out, h, y_prev, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, bin_logits, gate)
    if return_sign:
        values = (*values, sign_logits)
    if return_hidden:
        return (*values, hidden)
    return values


def _detach_state(state, *, clone: bool = False):
    if state is None:
        return None
    if isinstance(state, (tuple, list)):
        values = [_detach_state(item, clone=clone) for item in state]
        return tuple(values) if isinstance(state, tuple) else values
    value = state.detach()
    return value.clone() if clone else value


def _forward_training_chunk(
    model,
    sequence_x: torch.Tensor,
    start: int,
    stop: int,
    h: torch.Tensor | None,
    bank: torch.Tensor | None,
    event_state: torch.Tensor | None,
    extra_state=None,
    warmup_state=None,
    head_taps_state=None,
    head_split_state=None,
    return_aux: bool = False,
    return_hidden: bool = False,
    y_prev: torch.Tensor | None = None,
):
    """Forward de un trozo con prefijo causal fresco para modelos de ventana.

    La TCN/MLP conserva el estado exportable para inferencia. En entrenamiento, el prefijo de ``context_prefix`` filas
    (63/64 en constructor 9; 255 con campo receptivo 256, constructor 39) se
    recalcula antes de las filas nuevas: arranca desde el estado transportado, purga cualquier activación calculada
    antes del update dentro del campo causal y deja que sólo el tramo nuevo llegue al loss. El estado de salida
    corresponde al final del tramo completo y se desconecta por el bucle TBPTT.
    """
    if not getattr(model, "is_cached_window", False):
        kwargs = {"return_aux": return_aux, "return_hidden": return_hidden}
        if getattr(model, "has_output_ema", False):
            kwargs["y_prev"] = y_prev
        if getattr(model, "has_extra_inputs", False):
            kwargs["extra_state0"] = extra_state
        if getattr(model, "has_warmup_context", False):
            kwargs["warmup_state0"] = warmup_state
        if getattr(model, "has_head_taps", False):
            kwargs["head_taps_state0"] = head_taps_state
        if getattr(model, "has_head_split", False):
            kwargs["head_split_state0"] = head_split_state
        return model(sequence_x[:, start:stop], h, bank, event_state, **kwargs)
    if return_hidden:
        raise ValueError("teacher.feature_lambda > 0 requiere model.architecture=wnn33_direct_gru")
    context_start = max(0, int(start) - int(model.context_prefix))
    context_state = h
    if context_state is None:
        context_state = model.initial_state(sequence_x.shape[0], device=sequence_x.device, dtype=sequence_x.dtype)
    result = model(sequence_x[:, context_start:stop], context_state, None, None, return_aux=False)
    prefix_rows = int(start - context_start)
    if prefix_rows:
        result = (result[0][:, prefix_rows:], *result[1:])
    return result


def _forward_chunks(
    model,
    x: torch.Tensor,
    h: torch.Tensor | None,
    tbptt: int,
    detach: bool,
    bank: torch.Tensor | None = None,
    event_state: torch.Tensor | None = None,
    extra_state=None,
    warmup_state=None,
    head_taps_state=None,
    head_split_state=None,
    return_aux: bool = False,
    y_prev: torch.Tensor | None = None,
):
    """Recorre una secuencia completa por trozos TBPTT, arrastrando el estado oficial y desconectándolo al entrenar."""
    outputs, auxiliaries, gates = [], [], []
    current_bank = bank
    current_event_state = event_state
    current_extra_state = extra_state
    current_warmup_state = warmup_state
    current_head_taps_state = head_taps_state
    current_head_split_state = head_split_state
    current_y_prev = y_prev
    for start in range(0, x.shape[1], tbptt):
        kwargs = {"return_aux": return_aux}
        if getattr(model, "has_output_ema", False):
            kwargs["y_prev"] = current_y_prev
        if getattr(model, "has_extra_inputs", False):
            kwargs["extra_state0"] = current_extra_state
        if getattr(model, "has_warmup_context", False):
            kwargs["warmup_state0"] = current_warmup_state
        if getattr(model, "has_head_taps", False):
            kwargs["head_taps_state0"] = current_head_taps_state
        if getattr(model, "has_head_split", False):
            kwargs["head_split_state0"] = current_head_split_state
        result = model(x[:, start : start + tbptt], h, current_bank, current_event_state, **kwargs)
        out, h, current_y_prev, current_bank, current_event_state, current_extra_state, current_warmup_state, current_head_taps_state, current_head_split_state, bin_logits, gate = _unpack_model_output(
            model, result, return_aux=return_aux
        )
        outputs.append(out)
        if bin_logits is not None:
            auxiliaries.append(bin_logits)
        if gate is not None:
            gates.append(gate)
        if detach:
            h = _detach_state(h)
            if current_bank is not None:
                current_bank = current_bank.detach()
            if current_event_state is not None:
                current_event_state = current_event_state.detach()
            if current_extra_state is not None:
                current_extra_state = tuple(state.detach() for state in current_extra_state)
            if current_warmup_state is not None:
                current_warmup_state = current_warmup_state.detach()
            if current_head_taps_state is not None:
                current_head_taps_state = current_head_taps_state.detach()
            if current_head_split_state is not None:
                current_head_split_state = current_head_split_state.detach()
            if current_y_prev is not None:
                current_y_prev = current_y_prev.detach()
    out = torch.cat(outputs, dim=1)
    if model.has_ema_bank or model.has_event_coordinates or getattr(model, "has_extra_inputs", False) or getattr(model, "has_output_ema", False) or getattr(model, "has_head_taps", False) or getattr(model, "has_head_split", False) or return_aux:
        aux = torch.cat(auxiliaries, dim=1) if auxiliaries else None
        gate = torch.cat(gates, dim=1) if gates else None
        if return_aux:
            aux = {"bin_logits": aux, "gate": gate}
        return out, h, current_y_prev, current_bank, current_event_state, current_extra_state, current_warmup_state, current_head_taps_state, current_head_split_state, aux
    return out, h


def _pearson_block_two_pass(
    model,
    x: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    tbptt: int,
    loss_mix_lambda: float = 0.0,
    row_weight: torch.Tensor | None = None,
) -> tuple[float, dict]:
    """Retropropaga WP de bloque completo usando dos pasadas y fronteras TBPTT desacopladas.

    La primera pasada arrastra el estado por toda la secuencia bajo ``no_grad`` y guarda sólo predicciones y estados
    de frontera. La segunda vuelve a recorrer cada trozo con esos estados fijos y hace backward del producto escalar
    salida·gradiente analítico. El llamador acumula esta llamada junto al resto del minibatch y hace un único update.
    """
    if tbptt <= 0:
        raise ValueError("tbptt debe ser positivo")
    boundaries = []
    predictions = []
    h = None
    bank = None
    event_state = None
    extra_state = None
    warmup_state = None
    head_taps_state = None
    head_split_state = None
    y_prev = None
    # WNN33GRUForecaster no tiene dropout. Mantener el modo actual permite que futuros modelos con máscaras sean
    # detectados por sus propios tests en vez de cambiar silenciosamente el contrato del entrenador.
    with torch.no_grad():
        for start in range(0, x.shape[1], tbptt):
            stop = min(start + tbptt, x.shape[1])
            boundaries.append(
                (
                    _detach_state(h, clone=True),
                    None if bank is None else bank.detach().clone(),
                    None if event_state is None else event_state.detach().clone(),
                    None if extra_state is None else tuple(state.detach().clone() for state in extra_state),
                    None if warmup_state is None else warmup_state.detach().clone(),
                    None if head_taps_state is None else head_taps_state.detach().clone(),
                    None if head_split_state is None else head_split_state.detach().clone(),
                    None if y_prev is None else y_prev.detach().clone(),
                )
            )
            kwargs = {"return_aux": False}
            if getattr(model, "has_output_ema", False):
                kwargs["y_prev"] = y_prev
            if getattr(model, "has_extra_inputs", False):
                kwargs["extra_state0"] = extra_state
            if getattr(model, "has_warmup_context", False):
                kwargs["warmup_state0"] = warmup_state
            if getattr(model, "has_head_taps", False):
                kwargs["head_taps_state0"] = head_taps_state
            if getattr(model, "has_head_split", False):
                kwargs["head_split_state0"] = head_split_state
            result = model(x[:, start:stop], h, bank, event_state, **kwargs)
            out, h, y_prev, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, _, _ = _unpack_model_output(model, result, return_aux=False)
            predictions.append(out.detach())
            h = _detach_state(h)
            if y_prev is not None:
                y_prev = y_prev.detach()
            if bank is not None:
                bank = bank.detach()
            if event_state is not None:
                event_state = event_state.detach()
            if extra_state is not None:
                extra_state = tuple(state.detach() for state in extra_state)
            if warmup_state is not None:
                warmup_state = warmup_state.detach()
            if head_taps_state is not None:
                head_taps_state = head_taps_state.detach()
            if head_split_state is not None:
                head_split_state = head_split_state.detach()
    first_pass = torch.cat(predictions, dim=1)
    _, analytic_grad, info = pearson_block_loss_and_grad(
        first_pass, target, mask, loss_mix_lambda=loss_mix_lambda, row_weight=row_weight
    )

    for chunk_index, start in enumerate(range(0, x.shape[1], tbptt)):
        stop = min(start + tbptt, x.shape[1])
        boundary_h, boundary_bank, boundary_event, boundary_extra, boundary_warmup, boundary_taps, boundary_split, boundary_y = boundaries[chunk_index]
        kwargs = {"return_aux": False}
        if getattr(model, "has_output_ema", False):
            kwargs["y_prev"] = boundary_y
        if getattr(model, "has_extra_inputs", False):
            kwargs["extra_state0"] = boundary_extra
        if getattr(model, "has_warmup_context", False):
            kwargs["warmup_state0"] = boundary_warmup
        if getattr(model, "has_head_taps", False):
            kwargs["head_taps_state0"] = boundary_taps
        if getattr(model, "has_head_split", False):
            kwargs["head_split_state0"] = boundary_split
        result = model(x[:, start:stop], boundary_h, boundary_bank, boundary_event, **kwargs)
        out, _, _, _, _, _, _, _, _, _, _ = _unpack_model_output(model, result, return_aux=False)
        # No se acumula el grafo de otros trozos: cada backward libera sus activaciones antes del siguiente.
        (out * analytic_grad[:, start:stop]).sum().backward()
    return float(info["wp_loss"] + float(loss_mix_lambda) * info["wmse"]), info


def _calibrate_feature_lambda(
    model: nn.Module,
    train_loader,
    teachers: list[nn.Module],
    fold_of_row_group: np.ndarray | None,
    feature_proj: nn.Module,
    *,
    teacher_control: str,
    teacher_batch_chunks: int,
    tbptt: int,
    loss_kind: str,
    sequence_loss: str,
    loss_steps: str,
    q_alpha: float,
    q_floor: float = 0.25,
    model_device: torch.device,
    target_weight_power: float = 1.0,
    loss_basis: str = "original",
    loss_basis_weights: str = "own",
    n_batches: int = 8,
    distill_alpha: float = 0.0,
    distill_weight: str = "base",
    distill_alpha_tail: dict | None = None,
) -> float:
    """Calibra λ con ocho lotes fijos sin modificar pesos, buffers, RNG ni proyectores."""
    if not isinstance(model, WNN33GRUForecaster):
        raise ValueError("train.teacher.feature_lambda=auto requiere model.architecture=wnn33_direct_gru")
    model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    projection_state = {name: value.detach().clone() for name, value in feature_proj.state_dict().items()}
    was_training = model.training
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    model.train()
    ratios = []
    # En corridas grandes se procesa cada lote inmediatamente; el smoke con
    # menos de ocho lotes conserva sólo esos lotes para repetirlos.
    cached_ratios = [] if len(train_loader) < n_batches else None

    def batch_ratio(batch: dict) -> float:
        x = _tensor(batch["X"], model_device, torch.float32)
        y = _tensor(batch["targets"], model_device, torch.float32)
        mask = _tensor(batch["need_pred"], model_device, torch.bool)
        if loss_steps == "all":
            mask = torch.ones_like(mask)
        q = _tensor(batch["q"], model_device, torch.float32) if q_alpha > 0.0 else None
        row_weight = _row_weights(q, mask, q_alpha, q_floor=q_floor)
        teacher_pred, teacher_feat, fold_ids = _dispatch_teacher_batch(
            teachers, x, batch["row_group"], fold_of_row_group, teacher_batch_chunks
        )
        teacher_pred, teacher_feat = _apply_teacher_control(teacher_pred, teacher_feat, teacher_control)
        output_teacher = None
        if float(distill_alpha) > 0.0 or (
            distill_alpha_tail is not None and float(distill_alpha_tail.get("alpha", 0.0)) > 0.0
        ):
            if "teacher" not in batch:
                raise ValueError("la calibración de feature_lambda requiere teacher_path con destilación activa")
            output_teacher = _tensor(batch["teacher"], model_device, torch.float32)
        full_mass = None
        n_chunks_local = int(np.ceil(x.shape[1] / tbptt))
        if sequence_loss == "global_mass_wmse":
            with torch.no_grad():
                _, _, weights = _loss_basis_tensors(
                    y, y, mask, row_weight, target_weight_power, loss_basis, loss_basis_weights
                )
                full_mass = weights.sum(dim=1)
        encoder = list(model.gru.parameters())
        main_sq = torch.zeros((), device=model_device, dtype=torch.float64)
        feat_sq = torch.zeros((), device=model_device, dtype=torch.float64)
        h = bank = event_state = y_prev = extra_state = warmup_state = head_taps_state = head_split_state = None
        for start in range(0, x.shape[1], tbptt):
            stop = min(start + tbptt, x.shape[1])
            result = _forward_training_chunk(
                model, x, start, stop, h, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, return_hidden=True, y_prev=y_prev
            )
            pred, h, y_prev, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, _, _, hidden = _unpack_model_output(
                model, result, return_hidden=True
            )
            _, main, _, feature = _teacher_loss_components(
                pred, y[:, start:stop], mask[:, start:stop], loss_kind,
                row_weight=None if row_weight is None else row_weight[:, start:stop],
                output_teacher=None if output_teacher is None else output_teacher[:, start:stop],
                distill_alpha=distill_alpha, distill_weight=distill_weight,
                distill_alpha_tail=distill_alpha_tail,
                teacher_feat=teacher_feat[:, start:stop], feature_proj=feature_proj,
                teacher_fold_ids=fold_ids, feature_lambda=1.0,
                teacher_pred=teacher_pred[:, start:stop], point_alpha=0.0,
                target_weight_power=target_weight_power, loss_basis=loss_basis,
                loss_basis_weights=loss_basis_weights,
                sequence_loss=sequence_loss, full_mass=full_mass,
                n_chunks=n_chunks_local, hidden=hidden,
            )
            main_grad = torch.autograd.grad(main, encoder, retain_graph=True, allow_unused=True)
            feat_grad = torch.autograd.grad(feature, encoder, retain_graph=False, allow_unused=True)
            for gradient in main_grad:
                if gradient is not None:
                    main_sq = main_sq + gradient.detach().double().square().sum()
            for gradient in feat_grad:
                if gradient is not None:
                    feat_sq = feat_sq + gradient.detach().double().square().sum()
            h = _detach_state(h)
            if y_prev is not None:
                y_prev = y_prev.detach()
            if bank is not None:
                bank = bank.detach()
            if event_state is not None:
                event_state = event_state.detach()
            if extra_state is not None:
                extra_state = tuple(state.detach() for state in extra_state)
            if warmup_state is not None:
                warmup_state = warmup_state.detach()
            if head_taps_state is not None:
                head_taps_state = head_taps_state.detach()
            if head_split_state is not None:
                head_split_state = head_split_state.detach()
        denominator = float(feat_sq.sqrt().detach().cpu())
        numerator = float(main_sq.sqrt().detach().cpu())
        ratio = float(0.10 * numerator / (denominator + 1e-12))
        return ratio if np.isfinite(ratio) else 1.0

    try:
        iterator = iter(train_loader)
        for index in range(int(n_batches)):
            try:
                batch = next(iterator)
            except StopIteration:
                if not cached_ratios:
                    raise ValueError("train_loader no produjo lotes para calibrar feature_lambda")
                ratios.append(cached_ratios[index % len(cached_ratios)])
                continue
            ratio = batch_ratio(batch)
            ratios.append(ratio)
            if cached_ratios is not None:
                cached_ratios.append(ratio)
    finally:
        model.load_state_dict(model_state, strict=True)
        feature_proj.load_state_dict(projection_state, strict=True)
        model.train(was_training)
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    median = float(np.median(np.nan_to_num(np.asarray(ratios, dtype=np.float64), nan=1.0, posinf=1.0, neginf=1e-3)))
    return float(np.clip(median, 1e-3, 1.0))


@torch.no_grad()
def _predict_dataset(
    model,
    loader,
    device: torch.device,
    tbptt: int,
    use_official_mask: bool = False,
    return_gate: bool = False,
    input_shift_k: int = 0,
):
    """Hace forward completo por trozos y devuelve la WP global con la máscara solicitada."""
    model.eval()
    pred, target, masks, seq_ids, gates = [], [], [], [], []
    for batch in loader:
        x = _tensor(batch["X"], device, torch.float32)
        x = _shift_input_features(x, input_shift_k)
        y = _tensor(batch["targets"], device, torch.float32)
        need = _tensor(batch["need_pred"], device, torch.bool)
        mask = batch.get("is_scored") if use_official_mask else None
        if mask is None:
            mask = need
        else:
            mask = _tensor(mask, device, torch.bool) & need
        if int(input_shift_k) > 0:
            mask[:, -int(input_shift_k):] = False
        chunked = _forward_chunks(model, x, None, tbptt, detach=False, return_aux=return_gate)
        out = chunked[0]
        if return_gate:
            aux = chunked[-1]
            gate = None if aux is None else aux.get("gate")
            if gate is None:
                raise ValueError("se solicitó gate de validación pero el modelo no devolvió gate")
            gates.append(gate.cpu().numpy().astype(np.float32))
        pred.append(out.cpu().numpy().astype(np.float32))
        target.append(y.cpu().numpy().astype(np.float32))
        masks.append(mask.cpu().numpy().astype(bool))
        seq_ids.append((batch["seq_ix"].cpu().numpy() if torch.is_tensor(batch["seq_ix"]) else np.asarray(batch["seq_ix"])).astype(np.int64))
    if not pred:
        empty = (np.empty((0, 20_000, 2), dtype=np.float32), np.empty((0, 20_000, 2), dtype=np.float32),
                 np.empty((0, 20_000), dtype=bool), np.empty(0, dtype=np.int64))
        return (*empty, np.empty((0, 20_000), dtype=np.float32), np.nan) if return_gate else (*empty, np.nan)
    P, Y, M, S = np.concatenate(pred), np.concatenate(target), np.concatenate(masks), np.concatenate(seq_ids)
    global_result = global_wp(P, Y, M)
    if return_gate:
        return P, Y, M, S, np.concatenate(gates), global_result["weighted_pearson"]
    return P, Y, M, S, global_result["weighted_pearson"]


def _safe_v1_mean(scores: np.ndarray) -> float:
    """Media histórica v1 de las secuencias elegibles, o NaN si no hay ninguna."""
    scores = np.asarray(scores, dtype=np.float64)
    valid = scores[np.isfinite(scores)]
    return float(np.mean(valid, dtype=np.float64)) if len(valid) else float("nan")


def _official_metric_views(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    """Calcula las vistas global, v1 y todas-las-filas para una validación oficial."""
    global_result = global_wp(pred, target, mask)
    wp_v1_by_sequence = wp_by_sequence(pred, target, mask)
    all_rows = np.zeros_like(mask, dtype=bool)
    all_rows[:, WARMUP:] = True
    all_rows_result = global_wp(pred, target, all_rows)
    return {
        "global": global_result,
        "v1": _safe_v1_mean(wp_v1_by_sequence),
        "wp_by_sequence": wp_v1_by_sequence,
        "moments": sequence_moments(pred, target, mask),
        "all_rows": all_rows_result,
    }


class OneStepWrapper(nn.Module):
    """Wrapper de exportación cuyo contrato coincide con la llamada stateful del envío WNN33."""

    def __init__(self, model: WNN33GRUForecaster):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor, h0: torch.Tensor, *states):
        offset = 0
        y_prev = states[offset] if getattr(self.model, "has_output_ema", False) else None
        offset += int(getattr(self.model, "has_output_ema", False))
        bank_count = self.model.bank_count if self.model.has_ema_bank else 0
        bank0 = torch.stack(states[offset : offset + bank_count], dim=1) if bank_count else None
        offset += bank_count
        event_state0 = states[offset] if self.model.has_event_coordinates else None
        offset += int(self.model.has_event_coordinates)
        cross_lag_state0 = states[offset] if getattr(self.model, "has_cross_lag", False) else None
        offset += int(getattr(self.model, "has_cross_lag", False))
        extra_state = None
        if getattr(self.model, "has_extra_inputs", False):
            count = len(self.model.extra_state_shapes)
            extra_state = tuple(states[offset : offset + count])
            offset += count
        warmup_state = states[offset] if getattr(self.model, "has_warmup_context", False) else None
        offset += int(getattr(self.model, "has_warmup_context", False))
        head_taps_state = states[offset] if getattr(self.model, "has_head_taps", False) else None
        offset += int(getattr(self.model, "has_head_taps", False))
        head_split_state = states[offset] if getattr(self.model, "has_head_split", False) else None
        if getattr(self.model, "has_head_taps", False) or getattr(self.model, "has_head_split", False):
            result = self.model.step(
                features, h0, bank0, event_state0, cross_lag_state0,
                y_prev=y_prev, extra_state=extra_state, warmup_state=warmup_state,
                head_taps_state=head_taps_state, head_split_state=head_split_state,
            )
        elif getattr(self.model, "has_warmup_context", False):
            result = self.model.step(
                features, h0, bank0, event_state0, cross_lag_state0,
                y_prev=y_prev, extra_state=extra_state, warmup_state=warmup_state
            )
        elif getattr(self.model, "has_output_ema", False):
            if getattr(self.model, "has_cross_lag", False) or getattr(self.model, "has_extra_inputs", False):
                result = self.model.step(
                    features, h0, bank0, event_state0, cross_lag_state0, y_prev=y_prev, extra_state=extra_state
                )
            else:
                result = self.model.step(features, h0, bank0, event_state0, y_prev=y_prev)
        else:
            if getattr(self.model, "has_cross_lag", False) or getattr(self.model, "has_extra_inputs", False):
                result = self.model.step(features, h0, bank0, event_state0, cross_lag_state0, extra_state=extra_state)
            else:
                result = self.model.step(features, h0, bank0, event_state0)
        prediction, next_hidden = result[:2]
        output = [prediction, next_hidden]
        offset = 2
        if getattr(self.model, "has_output_ema", False):
            output.append(result[offset])
            offset += 1
        if self.model.has_ema_bank:
            next_bank = result[offset]
            offset += 1
            output.extend(next_bank[:, index] for index in range(next_bank.shape[1]))
        if self.model.has_event_coordinates:
            output.append(result[offset])
            offset += 1
        if getattr(self.model, "has_cross_lag", False):
            output.append(result[offset])
            offset += 1
        if getattr(self.model, "has_extra_inputs", False):
            output.extend(result[offset])
            offset += len(self.model.extra_state_shapes)
        if getattr(self.model, "has_warmup_context", False):
            output.append(result[offset])
            offset += 1
        if getattr(self.model, "has_head_taps", False):
            output.append(result[offset])
            offset += 1
        if getattr(self.model, "has_head_split", False):
            output.append(result[offset])
        return tuple(output)


class ExplicitOneStepWrapper(nn.Module):
    """Wrapper explícito con un input/output de estado por capa para reducir el overhead de ``stack`` de salida."""

    def __init__(self, model: ExplicitWNN33GRUForecaster):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor, *hidden):
        result = self.model.forward_separate(features, *hidden)
        prediction, next_hidden = result[:2]
        output = [prediction, *next_hidden]
        offset = 2
        if self.model.has_output_ema:
            output.append(result[offset])
            offset += 1
        if self.model.has_ema_bank:
            next_bank = result[offset]
            offset += 1
            output.extend(next_bank)
        if self.model.has_event_coordinates:
            output.append(result[offset])
            offset += 1
        if self.model.has_cross_lag:
            output.append(result[offset])
            offset += 1
        if getattr(self.model, "has_extra_inputs", False):
            output.extend(result[offset])
            offset += len(self.model.extra_state_shapes)
        if getattr(self.model, "has_warmup_context", False):
            output.append(result[offset])
            offset += 1
        if getattr(self.model, "has_head_taps", False):
            output.append(result[offset])
            offset += 1
        if getattr(self.model, "has_head_split", False):
            output.append(result[offset])
        return tuple(output)


def _set_onnx_metadata(path: Path, metadata: dict) -> None:
    """Reescribe metadata de un ONNX y verifica que el artefacto siga siendo válido."""
    graph = onnx.load(str(path), load_external_data=False)
    del graph.metadata_props[:]
    # La configuración del trainer puede contener rutas y nombres de maestros;
    # esos artefactos son estrictamente de entrenamiento y no deben acabar en
    # el modelo desplegable, ni siquiera como metadata textual.
    forbidden = {"teacher", "teacher_path", "teacher_checkpoint", "teacher_checkpoints", "pca", "pcas", "proj", "projection"}
    for key, value in metadata.items():
        if str(key).lower() in forbidden:
            continue
        prop = graph.metadata_props.add()
        prop.key, prop.value = str(key), str(value)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


def build_cached_tcn(model_cfg: dict) -> CachedTCN:
    """Construye ``wnn33_cached_tcn`` desde la sección ``model`` (constructor 9; kernel e input_transform: constructor 39)."""
    allowed = {
        "architecture", "n_features", "width", "n_outputs", "dilations", "kernel_size", "tcn_taps_delayed_zero",
        "input_transform",
    }
    unknown = sorted(set(model_cfg) - allowed)
    if unknown:
        raise ValueError(f"claves desconocidas para wnn33_cached_tcn: {unknown}")
    return CachedTCN(
        n_features=int(model_cfg.get("n_features", 112)),
        width=int(model_cfg.get("width", 64)),
        n_outputs=int(model_cfg.get("n_outputs", 2)),
        dilations=model_cfg.get("dilations", [1, 2, 4, 8, 16, 32]),
        kernel_size=int(model_cfg.get("kernel_size", 2)),
        tcn_taps_delayed_zero=bool(model_cfg.get("tcn_taps_delayed_zero", False)),
        input_transform=model_cfg.get("input_transform"),
    )


def export_onnx(
    model: nn.Module,
    path: Path,
    metadata: dict,
    cell: str = "native",
    separate_states: bool = False,
) -> None:
    """Exporta un paso WNN33 a ONNX opset 17 como ``native`` o GRU explícita.

    La variante explícita no usa el operador ``GRU``: despliega cada gate en ``Linear``/MatMul, conserva el orden
    de gates de PyTorch al copiar los pesos y deja metadata de procedencia para que el empaquetador pueda auditarla.
    """
    if cell not in {"native", "explicit"}:
        raise ValueError("cell debe ser 'native' o 'explicit'")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    if getattr(model, "is_stride4", False):
        # C58: el artefacto desplegable recibe un vector de bloque ya agregado y
        # ejecuta la misma GRU interna que se entrenó sobre los 5.000 bloques.
        # La expansión a filas originales vive en el scorer, no en el grafo.
        stride_metadata = dict(metadata)
        stride_metadata["architecture"] = "wnn33_stride4"
        stride_metadata["stride"] = "4"
        stride_metadata["block_features_dim"] = str(model.block_features_dim)
        export_onnx(
            model.inner,
            path,
            stride_metadata,
            cell=cell,
            separate_states=separate_states,
        )
        return
    if getattr(model, "is_hybrid_stack", False):
        # --- constructor 43: el paso híbrido siempre es explícito (MatMul + elementwise) y tiene UN estado (1, S). ---
        export_hybrid_step_onnx(model, path)
        props = dict(metadata)
        props.setdefault("cell", cell)
        props.setdefault("quantization", "none")
        props.update(model.onnx_metadata())
        _set_onnx_metadata(path, props)
        return
    if getattr(model, "has_heterogeneous_d_model", False):
        if cell != "explicit":
            raise ValueError("export_onnx requiere cell='explicit' para model.d_model heterogéneo")
        separate_states = True
    has_output_ema = bool(getattr(model, "has_output_ema", False))
    if getattr(model, "is_attention", False):
        # Constructor 44: la celda GRU (si hay) y la atención ya se exportan desplegadas en Linear/MatMul (sin nodos
        # GRU, Loop ni Scan) con un único estado (1, S); ``cell``/``separate_states`` no cambian el grafo.
        export_attention_step(model, path)
        props = dict(metadata)
        props.setdefault("cell", "attention_kv_cache")
        props.setdefault("quantization", "none")
        props.setdefault("architecture", model.config["architecture"])
        props.setdefault("attention_position", model.attention_position)
        props.setdefault("attention", json.dumps(model.attention_config, sort_keys=True))
        props.setdefault("state_layout", json.dumps(attention_state_layout(model), sort_keys=True))
        _set_onnx_metadata(path, props)
        return
    if getattr(model, "is_cached_window", False):
        if cell != "native" or separate_states:
            raise ValueError("--export-cell no aplica a wnn33_cached_tcn/wnn33_lag_mlp; se exporta un único grafo fp32")
        features = torch.zeros((1, model.n_features), dtype=torch.float32)
        state = model.initial_state(1, device="cpu", dtype=torch.float32)
        # Constructor 39: la TCN se exporta con su módulo de paso de pocos nodos (mismo contrato y estado); el control
        # tcn_taps_delayed_zero y LagMLP conservan el grafo histórico del paso de PyTorch.
        use_step_module = hasattr(model, "export_step_module") and not getattr(model, "tcn_taps_delayed_zero", False)
        export_module = model.export_step_module().eval() if use_step_module else model
        torch.onnx.export(
            export_module,
            (features, state),
            str(path),
            input_names=["features", "state_in"],
            output_names=["prediction", "state_out"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        props = dict(metadata)
        props.setdefault("cell", "stateful_window")
        props.setdefault("quantization", "none")
        props.setdefault("state_shape", json.dumps(list(state.shape)))
        props.setdefault("architecture", model.config["architecture"])
        _set_onnx_metadata(path, props)
        return
    export_model: nn.Module = model if cell == "native" else ExplicitWNN33GRUForecaster.from_native(model)
    if cell == "explicit" and separate_states:
        wrapper = ExplicitOneStepWrapper(export_model).eval()
        features = torch.zeros((1, model.n_features), dtype=torch.float32)
        # LSTM (E94): cada estado de capa es cat(h, c) de ancho 2d; ``state_widths`` lo resuelve para ambos RNN.
        state_widths = getattr(model, "state_widths", model.d_models)
        hidden_inputs = tuple(
            torch.zeros((1, state_widths[layer]), dtype=torch.float32) for layer in range(model.n_layers)
        )
        output_ema_inputs = (torch.zeros((1, 2), dtype=torch.float32),) if has_output_ema else ()
        bank_count = 0 if not model.has_ema_bank else model.bank_count
        bank_inputs = tuple(torch.zeros((1, model.ema_bank["proj"]), dtype=torch.float32) for _ in range(bank_count))
        event_inputs = (torch.zeros((1, model.event_state_dim), dtype=torch.float32),) if model.has_event_coordinates else ()
        cross_inputs = (
            (torch.zeros((1, model.cross_lag_state_dim), dtype=torch.float32),)
            if getattr(model, "has_cross_lag", False) else ()
        )
        extra_inputs = tuple(
            torch.zeros((1, *shape), dtype=torch.float32) for shape in getattr(model, "extra_state_shapes", ())
        )
        warmup_inputs = (torch.zeros((1, model.warmup_state_dim), dtype=torch.float32),) if getattr(model, "has_warmup_context", False) else ()
        head_taps_inputs = (torch.zeros((1, model.head_taps_state_dim), dtype=torch.float32),) if getattr(model, "has_head_taps", False) else ()
        head_split_inputs = (torch.zeros((1, model.head_split_state_dim), dtype=torch.float32),) if getattr(model, "has_head_split", False) else ()
        example_inputs = (features, *hidden_inputs, *output_ema_inputs, *bank_inputs, *event_inputs, *cross_inputs, *extra_inputs, *warmup_inputs, *head_taps_inputs, *head_split_inputs)
        input_names = ["features", *[f"h0_{layer}" for layer in range(model.n_layers)], *[f"bank0_{index}" for index in range(bank_count)]]
        if has_output_ema:
            input_names.insert(1 + model.n_layers, "y_prev")
        if model.has_event_coordinates:
            input_names.append("event_state0")
        if getattr(model, "has_cross_lag", False):
            input_names.append("cross_lag_state0")
        if getattr(model, "has_extra_inputs", False):
            input_names.extend(f"extra_state0_{index}" for index in range(len(extra_inputs)))
        if getattr(model, "has_warmup_context", False):
            input_names.append("warmup_state0")
        if getattr(model, "has_head_taps", False):
            input_names.append("head_taps_state0")
        if getattr(model, "has_head_split", False):
            input_names.append("head_split_state0")
        output_names = ["prediction", *[f"h1_{layer}" for layer in range(model.n_layers)] ]
        if has_output_ema:
            output_names.append("y_next")
        output_names.extend(f"bank1_{index}" for index in range(bank_count))
        if model.has_event_coordinates:
            output_names.append("event_state1")
        if getattr(model, "has_cross_lag", False):
            output_names.append("cross_lag_state1")
        if getattr(model, "has_extra_inputs", False):
            output_names.extend(f"extra_state1_{index}" for index in range(len(extra_inputs)))
        if getattr(model, "has_warmup_context", False):
            output_names.append("warmup_state1")
        if getattr(model, "has_head_taps", False):
            output_names.append("head_taps_state1")
        if getattr(model, "has_head_split", False):
            output_names.append("head_split_state1")
    else:
        wrapper = OneStepWrapper(export_model).eval()
        features = torch.zeros((1, model.n_features), dtype=torch.float32)
        if getattr(model, "has_heterogeneous_d_model", False):
            raise ValueError("export_onnx requiere cell='explicit' para model.d_model heterogéneo")
        if hasattr(model, "state_widths"):
            hidden_width = model.state_widths[-1]
        else:
            hidden_width = model.d_models[-1] if hasattr(model, "d_models") else int(model.d_model)
        hidden = torch.zeros((model.n_layers, 1, hidden_width), dtype=torch.float32)
        output_ema_inputs = (torch.zeros((1, 2), dtype=torch.float32),) if has_output_ema else ()
        bank_count = 0 if not model.has_ema_bank else model.bank_count
        bank_inputs = tuple(torch.zeros((1, model.ema_bank["proj"]), dtype=torch.float32) for _ in range(bank_count))
        event_inputs = (torch.zeros((1, model.event_state_dim), dtype=torch.float32),) if model.has_event_coordinates else ()
        cross_inputs = (
            (torch.zeros((1, model.cross_lag_state_dim), dtype=torch.float32),)
            if getattr(model, "has_cross_lag", False) else ()
        )
        extra_inputs = tuple(
            torch.zeros((1, *shape), dtype=torch.float32) for shape in getattr(model, "extra_state_shapes", ())
        )
        warmup_inputs = (torch.zeros((1, model.warmup_state_dim), dtype=torch.float32),) if getattr(model, "has_warmup_context", False) else ()
        head_taps_inputs = (torch.zeros((1, model.head_taps_state_dim), dtype=torch.float32),) if getattr(model, "has_head_taps", False) else ()
        head_split_inputs = (torch.zeros((1, model.head_split_state_dim), dtype=torch.float32),) if getattr(model, "has_head_split", False) else ()
        example_inputs = (features, hidden, *output_ema_inputs, *bank_inputs, *event_inputs, *cross_inputs, *extra_inputs, *warmup_inputs, *head_taps_inputs, *head_split_inputs)
        input_names = ["features", "h0"]
        if has_output_ema:
            input_names.append("y_prev")
        input_names.extend(f"bank0_{index}" for index in range(bank_count))
        if model.has_event_coordinates:
            input_names.append("event_state0")
        if getattr(model, "has_cross_lag", False):
            input_names.append("cross_lag_state0")
        if getattr(model, "has_extra_inputs", False):
            input_names.extend(f"extra_state0_{index}" for index in range(len(extra_inputs)))
        if getattr(model, "has_warmup_context", False):
            input_names.append("warmup_state0")
        if getattr(model, "has_head_taps", False):
            input_names.append("head_taps_state0")
        if getattr(model, "has_head_split", False):
            input_names.append("head_split_state0")
        output_names = ["prediction", "h1"]
        if has_output_ema:
            output_names.append("y_next")
        output_names.extend(f"bank1_{index}" for index in range(bank_count))
        if model.has_event_coordinates:
            output_names.append("event_state1")
        if getattr(model, "has_cross_lag", False):
            output_names.append("cross_lag_state1")
        if getattr(model, "has_extra_inputs", False):
            output_names.extend(f"extra_state1_{index}" for index in range(len(extra_inputs)))
        if getattr(model, "has_warmup_context", False):
            output_names.append("warmup_state1")
        if getattr(model, "has_head_taps", False):
            output_names.append("head_taps_state1")
        if getattr(model, "has_head_split", False):
            output_names.append("head_split_state1")
    torch.onnx.export(
        wrapper,
        example_inputs,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    props = dict(metadata)
    props.setdefault("cell", cell)
    props.setdefault("quantization", "none")
    if getattr(model, "rnn", "gru") != "gru":
        # Sólo LSTM: la metadata de los grafos GRU no cambia. solution.py lee formas y nombres del grafo.
        props.setdefault("rnn", model.rnn)
        props.setdefault("state_layout", "per_layer_concat_h_c")
    _set_onnx_metadata(path, props)


def quantize_onnx_int8(fp32_path: Path, int8_path: Path, metadata: dict | None = None) -> None:
    """Cuantiza dinámicamente pesos MatMul/Gemm a QInt8 y repone metadata perdida por ORT."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_path, int8_path = Path(fp32_path), Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    fp32_sha256 = hashlib.sha256(fp32_path.read_bytes()).hexdigest()
    props = dict(metadata or {})
    # quantize_dynamic no garantiza conservar metadata_props; la fuente FP32 es la autoridad.
    source_graph = onnx.load(str(fp32_path), load_external_data=False)
    props.update({item.key: item.value for item in source_graph.metadata_props})
    props.update({"quantization": "int8", "fp32_sha256": fp32_sha256})
    _set_onnx_metadata(int8_path, props)


def _valid_path(cfg: dict, data_path: Path, name: str) -> Path:
    """Resuelve las rutas valid/valid_mask del starter pack WNN33 desde config o junto al train parquet."""
    value = cfg.get("data", {}).get(name)
    if value:
        return Path(value)
    return data_path.with_name("valid.parquet" if name == "valid_path" else "valid_mask.parquet")


def _read_pretext_features(data_path: str | Path, row_group: int) -> np.ndarray:
    """Lee un row group con features solamente; no abre columnas de target ni q."""
    table = pq.ParquetFile(str(data_path)).read_row_group(
        int(row_group), columns=WNN33_FEATURE_COLUMNS, use_threads=False
    )
    values = np.column_stack([table[column].to_numpy() for column in WNN33_FEATURE_COLUMNS]).astype(np.float32)
    if values.shape != (20_000, 112):
        raise ValueError(f"row group {row_group} no tiene forma WNN33 (20_000, 112): {values.shape}")
    return values


def _pretext_spec(pretext_cfg: dict) -> tuple[list[int], str, Path]:
    if not isinstance(pretext_cfg, dict):
        raise ValueError("train.pretext debe ser un mapa")
    if str(pretext_cfg.get("kind", "")).lower() != "future_innovation":
        raise ValueError("train.pretext.kind debe ser 'future_innovation'")
    try:
        horizons = [int(value) for value in pretext_cfg.get("horizons", [16, 64, 256])]
    except (TypeError, ValueError) as exc:
        raise ValueError("train.pretext.horizons debe ser una lista de enteros") from exc
    if not horizons or any(value <= 0 for value in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("train.pretext.horizons debe contener enteros positivos sin repetir")
    groups = str(pretext_cfg.get("groups", "summary16")).lower()
    if groups not in {"all", "summary16"}:
        raise ValueError("train.pretext.groups debe ser 'all' o 'summary16'")
    stats_value = pretext_cfg.get("stats", "configs/input_stats_wnn33.json")
    stats_path = Path(stats_value)
    if not stats_path.exists():
        raise FileNotFoundError(f"train.pretext.stats no existe: {stats_path}")
    return horizons, groups, stats_path


def _pretext_scales(
    data_path: Path,
    out_dir: Path,
    pretext_cfg: dict,
    horizons: list[int],
    groups: str,
    stats: dict,
    n_row_groups: int,
) -> tuple[np.ndarray, np.ndarray, Path]:
    feature_dim = 112 if groups == "all" else SUMMARY16_DIM
    scale_value = pretext_cfg.get("scale_path", pretext_cfg.get("scales"))
    scale_path = Path(scale_value) if scale_value else out_dir / f"pretext_scales_{groups}.npz"
    if scale_path.exists():
        scales, fit_groups = load_innovation_scales(scale_path, horizons, groups, feature_dim)
        return scales, fit_groups, scale_path
    n_fit = min(30, int(n_row_groups))
    if n_fit < 30:
        raise ValueError("el ajuste de escalas de pretexto requiere al menos 30 row groups")
    fit_groups = np.arange(n_fit, dtype=np.int64)
    scales = fit_innovation_scales(
        (_read_pretext_features(data_path, group) for group in fit_groups.tolist()),
        horizons,
        stats,
        groups,
    )
    save_innovation_scales(scale_path, scales, horizons, groups, fit_groups)
    return scales, fit_groups, scale_path


def _fit_pretext_linear(
    data_path: Path,
    fit_groups: np.ndarray,
    horizons: list[int],
    stats: dict,
    groups: str,
    scales: np.ndarray,
) -> np.ndarray:
    """Ajusta una regresión lineal ridge de z_t a la innovación escalada."""
    dim = int(scales.shape[1])
    xtx = np.zeros((len(horizons), 113, 113), dtype=np.float64)
    xty = np.zeros((len(horizons), 113, dim), dtype=np.float64)
    for group in np.asarray(fit_groups, dtype=np.int64).tolist():
        features = _read_pretext_features(data_path, int(group))
        z = representation(features, stats, "all")
        labels, _ = future_innovation_labels(features, horizons, stats, groups, scales=scales)
        for index, horizon in enumerate(horizons):
            if horizon >= features.shape[0]:
                continue
            design = np.concatenate((z[:-horizon], np.ones((features.shape[0] - horizon, 1))), axis=-1)
            target = labels[:-horizon, index].astype(np.float64, copy=False)
            xtx[index] += design.T @ design
            xty[index] += design.T @ target
    ridge = 1e-6 * np.eye(113, dtype=np.float64)
    beta = np.empty_like(xty)
    for index in range(len(horizons)):
        beta[index] = np.linalg.solve(xtx[index] + ridge, xty[index])
    if not np.isfinite(beta).all():
        raise ValueError("la regresión lineal del pretexto produjo coeficientes no finitos")
    return beta


def _pretext_mse_by_horizon(
    data_path: Path,
    row_groups: np.ndarray,
    horizons: list[int],
    stats: dict,
    groups: str,
    scales: np.ndarray,
    beta: np.ndarray | None,
) -> list[float]:
    values: list[list[float]] = [[] for _ in horizons]
    for group in np.asarray(row_groups, dtype=np.int64).tolist():
        features = _read_pretext_features(data_path, int(group))
        labels, mask = future_innovation_labels(features, horizons, stats, groups, scales=scales)
        z = representation(features, stats, "all")
        for index, horizon in enumerate(horizons):
            if beta is None:
                prediction = np.zeros_like(labels[:, index])
                expected = labels[:, index]
                valid = mask[:, index]
            else:
                design = np.concatenate((z[:-horizon], np.ones((features.shape[0] - horizon, 1))), axis=-1)
                prediction = design @ beta[index]
                expected = labels[:-horizon, index]
                valid = mask[:-horizon, index]
            error = np.square(prediction[valid] - expected[valid])
            values[index].append(float(error.mean()))
    return [float(np.mean(item, dtype=np.float64)) for item in values]


def _pretext_reference_metrics(
    data_path: Path,
    reference_groups: np.ndarray,
    fit_groups: np.ndarray,
    horizons: list[int],
    stats: dict,
    groups: str,
    scales: np.ndarray,
) -> dict:
    beta = _fit_pretext_linear(data_path, fit_groups, horizons, stats, groups, scales)
    persistence = _pretext_mse_by_horizon(
        data_path, reference_groups, horizons, stats, groups, scales, beta=None
    )
    linear = _pretext_mse_by_horizon(
        data_path, reference_groups, horizons, stats, groups, scales, beta=beta
    )
    return {
        "n_sequences": int(len(reference_groups)),
        "persistence": {
            "description": "predecir 0 para toda innovación",
            "mse_by_horizon": persistence,
            "mse": float(np.mean(persistence, dtype=np.float64)),
        },
        "linear_from_z": {
            "description": "regresión ridge desde z_t ajustada en los row groups de escalas",
            "mse_by_horizon": linear,
            "mse": float(np.mean(linear, dtype=np.float64)),
        },
        "linear_fit_row_groups": [int(value) for value in fit_groups.tolist()],
    }


def _train_pretext(
    args,
    cfg: dict,
    model_cfg: dict,
    train_cfg: dict,
    data_path: Path,
    folds: dict,
    fold: int | None,
    all_ids: np.ndarray,
    train_ids: np.ndarray,
    n_data_row_groups: int,
    out_dir: Path,
    seed: int,
    epochs: int,
) -> dict:
    """Entrena sólo encoder+cabeza de innovaciones, sin targets, q ni pérdida supervisada."""
    pretext_cfg = dict(train_cfg["pretext"])
    horizons, groups, stats_path = _pretext_spec(pretext_cfg)
    stats = load_input_stats(stats_path)
    feature_dim = 112 if groups == "all" else SUMMARY16_DIM
    output_dim = feature_dim * len(horizons)
    scales, fit_groups, scale_path = _pretext_scales(
        data_path, out_dir, pretext_cfg, horizons, groups, stats, n_data_row_groups
    )
    if str(model_cfg.get("architecture", "wnn33_direct_gru")) != "wnn33_direct_gru":
        raise ValueError("train.pretext requiere model.architecture=wnn33_direct_gru")
    if model_cfg.get("layers") is not None:  # constructor 43
        raise ValueError("train.pretext no admite model.layers (apilado híbrido)")
    model = WNN33GRUForecaster(
        n_features=112,
        d_model=model_cfg.get("d_model", 128),
        n_layers=int(model_cfg.get("n_layers", 2)),
        n_outputs=output_dim,
        ema_bank=model_cfg.get("ema_bank"),
        bin_head=None,
        input_transform=model_cfg.get("input_transform"),
        input_embedding=model_cfg.get("input_embedding"),
        tail_head=None,
        dropout=float(model_cfg.get("dropout", 0.0) or 0.0),
        event_coordinates=model_cfg.get("event_coordinates"),
        extra_inputs=model_cfg.get("extra_inputs"),
        output_ema=model_cfg.get("output_ema"),
    )
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    tbptt = int(train_cfg.get("tbptt", 2000))
    if tbptt <= 0:
        raise ValueError("train.tbptt debe ser positivo")
    train_groups = row_groups_for_sequences(folds, train_ids)
    train_ds = _PretextRowGroupDataset(data_path, train_groups, seed=seed, shuffle=True)
    batch_size = int(train_cfg.get("batch_size", 16))
    if batch_size <= 0:
        raise ValueError("train.batch_size debe ser positivo")
    workers = int(train_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=False,
        shuffle=False,
        collate_fn=_collate_pretext,
        persistent_workers=False,
    )
    max_batches_value = getattr(args, "max_batches", None)
    max_batches_value = train_cfg.get("max_batches") if max_batches_value is None else max_batches_value
    max_batches = None if max_batches_value is None else int(max_batches_value)
    if max_batches is not None and max_batches < 0:
        raise ValueError("--max-batches/train.max_batches debe ser no negativo")
    update_mode = str(train_cfg.get("tbptt_update", "chunk"))
    if update_mode not in {"chunk", "sequence"}:
        raise ValueError("train.tbptt_update debe ser 'chunk' o 'sequence'")
    chunks_per_seq = int(np.ceil(20_000 / tbptt)) if update_mode == "chunk" else 1
    lr = float(train_cfg.get("lr", 1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    schedule_epochs = int(train_cfg.get("schedule_epochs", epochs) or epochs)
    if schedule_epochs < epochs:
        raise ValueError("train.schedule_epochs debe ser >= las épocas entrenadas")
    scheduled_batches = len(train_loader) if max_batches is None or max_batches <= 0 else min(len(train_loader), max_batches)
    schedule = str(train_cfg.get("schedule", "onecycle")).lower()
    scheduler = _make_scheduler(
        optimizer,
        schedule,
        lr,
        schedule_epochs,
        scheduled_batches,
        chunks_per_seq,
        float(train_cfg.get("warmup_frac", 0.1)),
    )
    clip_grad = float(train_cfg.get("clip_grad", 1.0))
    started = time.perf_counter()
    log_rows = []
    for epoch in range(epochs):
        train_ds.set_epoch(epoch)
        model.train()
        chunk_terms: list[list[float]] = []
        optimizer_steps = 0
        for batch_index, batch in enumerate(train_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            x = _tensor(batch["X"], device, torch.float32)
            labels_np, mask_np = future_innovation_labels(batch["X"], horizons, stats, groups, scales=scales)
            labels = _tensor(labels_np, device, torch.float32)
            mask = _tensor(mask_np, device, torch.bool)
            h = bank = event_state = y_prev = extra_state = warmup_state = head_taps_state = head_split_state = None
            n_chunks = int(np.ceil(x.shape[1] / tbptt))
            if update_mode == "sequence":
                optimizer.zero_grad(set_to_none=True)
            batch_terms: list[list[float]] = []
            for start in range(0, x.shape[1], tbptt):
                stop = min(start + tbptt, x.shape[1])
                result = _forward_training_chunk(model, x, start, stop, h, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, y_prev=y_prev)
                pred, h, y_prev, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, _, _ = _unpack_model_output(model, result)
                loss, horizon_terms = _pretext_loss(
                    pred,
                    labels[:, start:stop],
                    mask[:, start:stop],
                    len(horizons),
                    feature_dim,
                )
                if update_mode == "chunk":
                    loss.backward()
                    if clip_grad > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1
                else:
                    (loss / n_chunks).backward()
                batch_terms.append([float(term.detach().cpu()) for term in horizon_terms])
                h = _detach_state(h)
                y_prev = None if y_prev is None else y_prev.detach()
                bank = None if bank is None else bank.detach()
                event_state = None if event_state is None else event_state.detach()
                extra_state = None if extra_state is None else tuple(state.detach() for state in extra_state)
                warmup_state = None if warmup_state is None else warmup_state.detach()
                head_taps_state = None if head_taps_state is None else head_taps_state.detach()
                head_split_state = None if head_split_state is None else head_split_state.detach()
            if update_mode == "sequence":
                if clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            chunk_terms.extend(batch_terms)
        if chunk_terms:
            loss_by_horizon = np.asarray(chunk_terms, dtype=np.float64).mean(axis=0).tolist()
            loss_value = float(np.mean(loss_by_horizon))
        else:
            loss_by_horizon = [0.0] * len(horizons)
            loss_value = 0.0
        row = {
            "epoch": int(epoch + 1),
            "loss": loss_value,
            "loss_by_horizon": [float(value) for value in loss_by_horizon],
            "train_batches": int(len(chunk_terms) // max(1, chunks_per_seq)),
            "optimizer_steps": int(optimizer_steps),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_s": float(time.perf_counter() - started),
        }
        log_rows.append(row)
        print(json.dumps(row))

    sequence_ids_by_group = list_sequences(data_path)
    scale_seq_ids = set(int(sequence_ids_by_group[int(group)]) for group in fit_groups.tolist())
    train_seq_ids_set = set(int(value) for value in train_ids.tolist())
    reference_candidates = np.asarray(
        [value for value in all_ids.tolist() if int(value) not in train_seq_ids_set and int(value) not in scale_seq_ids],
        dtype=np.int64,
    )
    if len(reference_candidates) < 100:
        raise ValueError("el pretexto requiere 100 secuencias de referencia no usadas en el ajuste")
    reference_ids = _select_ids(reference_candidates, 100, seed, 109)
    reference_groups = row_groups_for_sequences(folds, reference_ids)
    references = _pretext_reference_metrics(
        data_path, reference_groups, fit_groups, horizons, stats, groups, scales
    )
    config_hash = hashlib.sha256(Path(args.folds).read_bytes()).hexdigest()
    pretext_summary = {
        "kind": "future_innovation",
        "horizons": [int(value) for value in horizons],
        "groups": groups,
        "stats": str(stats_path),
        "scale_path": str(scale_path),
        "scale_fit_row_groups": [int(value) for value in fit_groups.tolist()],
        "feature_dim": int(feature_dim),
        "output_dim": int(output_dim),
        "reference_seq_ids": [int(value) for value in reference_ids.tolist()],
        "reference_row_groups": [int(value) for value in reference_groups.tolist()],
    }
    save_checkpoint(
        model,
        out_dir / "model.pt",
        competition="wnn33",
        data_path=str(data_path),
        folds_file=str(args.folds),
        train_seq_ids=[int(value) for value in train_ids.tolist()],
        fold=fold,
        seed=seed,
        config=cfg,
        train_config=cfg,
        config_path=str(args.config),
        folds_sha256=config_hash,
        pretext=pretext_summary,
    )
    metrics = {
        "competition": "wnn33",
        "pretext": pretext_summary,
        "pretext_loss_by_horizon": [float(value) for value in log_rows[-1]["loss_by_horizon"]] if log_rows else [],
        "pretext_epoch_losses": log_rows,
        "references": references,
        "epochs": int(epochs),
        "schedule_epochs": int(schedule_epochs),
        "train_seq_ids": [int(value) for value in train_ids.tolist()],
        "val_seq_ids": [],
        "fold": fold,
        "seed": int(seed),
        "config": cfg,
        "data_path": str(data_path),
        "folds_file": str(args.folds),
        "folds_sha256": config_hash,
        "n_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "elapsed_s": float(time.perf_counter() - started),
        "model_config": model.config,
        "init_checkpoint": None,
        "init_loaded_keys": [],
        "init_skipped_keys": [],
        "q_path": None,
        "q_alpha": 0.0,
        "export_cell": None,
        "quantization": None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (out_dir / "log.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in log_rows))
    return metrics


def _load_checkpoint_payload(path: str | Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _is_pretext_checkpoint(path: str | Path, model) -> bool:
    payload = _load_checkpoint_payload(path)
    train_config = payload.get("train_config", payload.get("config", {}))
    configured_pretext = isinstance(train_config, dict) and isinstance(train_config.get("train"), dict) and bool(
        train_config["train"].get("pretext")
    )
    return bool(payload.get("pretext")) or configured_pretext or (
        isinstance(model, WNN33GRUForecaster) and int(model.n_outputs) != 2
    )


def _load_pretext_encoder(
    model_cfg: dict,
    init_checkpoint: Path,
    load_input_transform: bool = True,
) -> tuple[nn.Module, list[str], list[str]]:
    """Crea el alumno y copia sólo ``gru.*`` (y buffers de input_transform opcionales)."""
    source = load_checkpoint(init_checkpoint, map_location="cpu")
    if not isinstance(source, WNN33GRUForecaster):
        raise ValueError("el checkpoint de pretexto debe ser model.wnn33_direct_gru")
    target_cfg = dict(model_cfg)
    architecture = str(target_cfg.pop("architecture", "wnn33_direct_gru"))
    if architecture != "wnn33_direct_gru":
        raise ValueError("--init-checkpoint de pretexto requiere un alumno wnn33_direct_gru")
    target_cfg.pop("n_features", None)
    target_cfg.pop("n_outputs", None)
    # Estas claves forman parte de la receta histórica compartida con CausalGRUForecaster, pero la variante
    # directa WNN33 no las consume (la construcción supervisada vigente también las ignora).
    target_cfg.pop("n_heads", None)
    target_cfg.pop("residual", None)
    explicit_input_transform = target_cfg.get("input_transform") not in (None, False)
    if load_input_transform and not explicit_input_transform and source.input_transform is not None:
        target_cfg["input_transform"] = dict(source.input_transform)
    model = WNN33GRUForecaster(n_features=112, n_outputs=2, **target_cfg)
    source_state = source.state_dict()
    target_state = model.state_dict()
    loaded: list[str] = []
    skipped: list[str] = []
    can_load_input = bool(load_input_transform and not explicit_input_transform)
    for key in sorted(source_state):
        allowed = key.startswith("gru.") or (
            can_load_input and key in {"input_center", "input_scale"}
        )
        if allowed and key in target_state and target_state[key].shape == source_state[key].shape:
            target_state[key] = source_state[key].detach().clone()
            loaded.append(key)
        else:
            skipped.append(key)
    model.load_state_dict(target_state, strict=True)
    return model, loaded, skipped


def _apply_parameter_freeze(model: nn.Module, prefixes: list[str], init_freeze_epochs: int, epoch: int) -> None:
    """Actualiza ``requires_grad`` respetando congelados permanentes y warm-up histórico de la GRU."""
    for name, parameter in model.named_parameters():
        explicit_freeze = any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)
        epoch_freeze = init_freeze_epochs > 0 and epoch < init_freeze_epochs and name.startswith("gru.")
        parameter.requires_grad_(not explicit_freeze and not epoch_freeze)


def wnn33_direct_gru(
    model_cfg: dict,
    *,
    aux_targets: dict | None = None,
    aux_future: dict | None = None,
) -> WNN33GRUForecaster:
    """Fábrica estricta de la variante directa, incluida ``model.extra_inputs``."""
    # --- constructor 43 (E101/E103): ``model.layers`` → apilado híbrido; sin ``layers`` nada cambia. ---
    if model_cfg.get("layers") is not None:
        return build_hybrid_stack(model_cfg, aux_targets=aux_targets, aux_future=aux_future)
    # --- fin constructor 43 ---
    _known_direct = {
        "architecture", "d_model", "n_layers", "dropout", "ema_bank", "bin_head", "input_transform", "input_embedding", "tail_head", "head",
        "event_coordinates", "cross_lag", "extra_inputs", "head_taps", "head_split", "aux_targets", "aux_future", "output_ema", "n_heads", "residual",
        "book_features", "warmup_context", "rnn",
    }
    unknown = sorted(set(model_cfg) - _known_direct)
    if unknown:
        raise ValueError(f"claves desconocidas en model para wnn33_direct_gru (se ignorarían en silencio): {unknown}")
    d_model = model_cfg.get("d_model", 128)
    configured_layers = model_cfg.get("n_layers")
    if isinstance(d_model, (list, tuple)) and configured_layers is None:
        configured_layers = len(d_model)
    return WNN33GRUForecaster(
        n_features=112,
        d_model=d_model,
        n_layers=int(2 if configured_layers is None else configured_layers),
        n_outputs=2,
        ema_bank=model_cfg.get("ema_bank"),
        bin_head=model_cfg.get("bin_head"),
        input_transform=model_cfg.get("input_transform"),
        input_embedding=model_cfg.get("input_embedding"),
        tail_head=model_cfg.get("tail_head"),
        dropout=float(model_cfg.get("dropout", 0.0) or 0.0),
        event_coordinates=model_cfg.get("event_coordinates"),
        cross_lag=model_cfg.get("cross_lag"),
        extra_inputs=model_cfg.get("extra_inputs"),
        head_taps=model_cfg.get("head_taps"),
        head_split=model_cfg.get("head_split"),
        output_ema=model_cfg.get("output_ema"),
        head=model_cfg.get("head"),
        book_features=model_cfg.get("book_features"),
        warmup_context=model_cfg.get("warmup_context"),
        aux_targets=aux_targets,
        aux_future=aux_future,
        rnn=model_cfg.get("rnn"),
    )


def train(args) -> dict:
    """Ejecuta entrenamiento, validación por secuencia, checkpoint y exportación ONNX WNN33."""
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_cfg = dict(cfg.get("model", {}))
    train_cfg = dict(cfg.get("train", {}))
    input_shift_k = int(train_cfg.get("input_shift_k", 0) or 0)
    if input_shift_k < 0:
        raise ValueError("train.input_shift_k debe ser no negativo")
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 5))
    set_seed(seed)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "model.onnx", "model_int8.onnx", "model_explicit.onnx", "metrics.json", "log.jsonl", "val_pred.npz", "official_pred.npz"):
        (out_dir / name).unlink(missing_ok=True)
    for old_official in out_dir.glob("official_pred_epoch*.npz"):
        old_official.unlink(missing_ok=True)
    for old_official in out_dir.glob("official_pred_ema_epoch*.npz"):
        old_official.unlink(missing_ok=True)

    data_path = Path(args.data)
    n_data_row_groups = pq.ParquetFile(str(data_path)).num_row_groups
    folds = load_folds(args.folds)
    fold_map = {int(k): int(v) for k, v in folds["fold_of_seq"].items()}
    all_ids = np.asarray(sorted(fold_map), dtype=np.int64)
    fold = None if str(args.fold).lower() == "all" else int(args.fold)
    train_ids = all_ids if fold is None else all_ids[np.asarray([fold_map[int(s)] != fold for s in all_ids])]
    val_ids = np.empty(0, dtype=np.int64) if fold is None else all_ids[np.asarray([fold_map[int(s)] == fold for s in all_ids])]
    # Constructor 51 (E110, opt-in): ``train.train_ids`` fija el pool de train a una lista explícita (sonda de dominio). Una lista
    # vacía sólo se admite con ``train.extra_sources`` (entrenar sólo con valid); se valida más abajo.
    train_ids_path_value = train_cfg.get("train_ids")
    train_ids_provenance = None
    if train_ids_path_value not in (None, False, ""):
        requested_train_ids = _load_id_list(train_ids_path_value, "train.train_ids")
        train_ids = _restrict_train_ids(train_ids, requested_train_ids)
        train_ids_provenance = {
            "path": str(train_ids_path_value),
            "n_sequences": int(len(train_ids)),
            "sha256": hashlib.sha256(np.asarray(train_ids, dtype=np.int64).tobytes()).hexdigest(),
        }
    distill_alpha = float(train_cfg.get("distill_alpha", 0.0))
    if distill_alpha < 0.0 or distill_alpha > 1.0:
        raise ValueError("train.distill_alpha debe estar en [0, 1]")
    distill_alpha_tail = _validate_distill_alpha_tail_config(train_cfg.get("distill_alpha_tail"))
    distill_tail_alpha = 0.0 if distill_alpha_tail is None else float(distill_alpha_tail["alpha"])
    distill_enabled = distill_alpha > 0.0 or distill_tail_alpha > 0.0
    pearson_aux = _validate_pearson_aux_config(train_cfg.get("pearson_aux"))
    distill_weight = str(train_cfg.get("distill_weight", "base"))
    if distill_weight not in {"base", "uniform"}:
        raise ValueError("train.distill_weight debe ser 'base' o 'uniform'")
    # Ronda 4 (18-sep): agenda lineal de α durante el entrenamiento: α(u) = α0 + (α_final − α0)·min(u / ramp, 1), u = progreso en [0, 1].
    distill_alpha_final_value = train_cfg.get("distill_alpha_final")
    distill_alpha_final = None if distill_alpha_final_value is None else float(distill_alpha_final_value)
    distill_alpha_ramp = float(train_cfg.get("distill_alpha_ramp", 0.5))
    if distill_alpha_final is not None and (distill_alpha_final < 0.0 or distill_alpha_final > 1.0):
        raise ValueError("train.distill_alpha_final debe estar en [0, 1]")
    if distill_alpha_ramp <= 0.0 or distill_alpha_ramp > 1.0:
        raise ValueError("train.distill_alpha_ramp debe estar en (0, 1]")
    if distill_alpha_final is not None and distill_alpha <= 0.0:
        raise ValueError("train.distill_alpha_final requiere train.distill_alpha > 0")
    teacher_path_value = train_cfg.get("teacher_path")
    teacher_path = None if not teacher_path_value else Path(teacher_path_value)
    if distill_enabled and teacher_path is None:
        raise ValueError("train.distill_alpha/distill_alpha_tail requieren train.teacher_path")
    teacher_n_groups = None
    if distill_enabled:
        teacher_n_groups = teacher_row_group_count(teacher_path)
        full_train_groups = row_groups_for_sequences(folds, train_ids)
        missing = full_train_groups >= teacher_n_groups
        if missing.any():
            if not bool(train_cfg.get("allow_partial_teacher", False)):
                raise ValueError(
                    f"teacher_path sólo contiene {teacher_n_groups} row groups; faltan {int(missing.sum())} secuencias de train"
                )
            # El modo parcial existe sólo para humo: conserva la alineación grupo→fila y restringe el train a lo
            # realmente materializado por `predecir_maestro --limit`, sin hacer pasar ceros como predicciones.
            train_ids = train_ids[~missing]

    online_teacher_cfg = train_cfg.get("teacher")
    if online_teacher_cfg is not None and not isinstance(online_teacher_cfg, dict):
        raise ValueError("train.teacher debe ser un mapa")
    online_teacher_cfg = {} if online_teacher_cfg is None else dict(online_teacher_cfg)
    teacher_kind = str(online_teacher_cfg.get("kind", "bigru")).lower()
    teacher_point_alpha = float(online_teacher_cfg.get("point_alpha", 0.0))
    raw_feature_lambda = online_teacher_cfg.get("feature_lambda", 0.0)
    feature_lambda_auto = isinstance(raw_feature_lambda, str) and raw_feature_lambda.lower() == "auto"
    try:
        teacher_feature_lambda = None if feature_lambda_auto else float(raw_feature_lambda)
    except (TypeError, ValueError) as exc:
        raise ValueError("train.teacher.feature_lambda debe ser un número o 'auto'") from exc
    teacher_feature_loss = str(online_teacher_cfg.get("feature_loss", "mse")).lower()
    teacher_control = str(online_teacher_cfg.get("control", "none")).lower()
    teacher_batch_chunks = int(online_teacher_cfg.get("teacher_batch_chunks", 1) or 1)
    teacher_k = int(online_teacher_cfg.get("k", 32))
    if teacher_point_alpha < 0.0 or not np.isfinite(teacher_point_alpha):
        raise ValueError("train.teacher.point_alpha debe ser no negativo y finito")
    if teacher_feature_lambda is not None and (teacher_feature_lambda < 0.0 or not np.isfinite(teacher_feature_lambda)):
        raise ValueError("train.teacher.feature_lambda debe ser no negativo y finito")
    if teacher_feature_loss not in {"mse", "cosine"}:
        raise ValueError("train.teacher.feature_loss debe ser 'mse' o 'cosine'")
    if teacher_control not in {"none", "permute_sequences", "shuffle_time"}:
        raise ValueError("train.teacher.control inválido")
    if teacher_batch_chunks <= 0:
        raise ValueError("train.teacher.teacher_batch_chunks debe ser positivo")
    if teacher_k <= 0:
        raise ValueError("train.teacher.k debe ser positivo")
    online_teacher_enabled = bool(online_teacher_cfg) and (
        teacher_point_alpha > 0.0 or feature_lambda_auto or (teacher_feature_lambda is not None and teacher_feature_lambda > 0.0)
    )
    # E73: el maestro privilegiado puede convivir con la destilación de salidas materializada.
    online_teacher_checkpoint = None
    online_teacher_checkpoints: list[Path] = []
    online_teacher_folds_path = None
    fold_of_row_group = None
    online_teacher_pca = online_teacher_cfg.get("pca")
    online_teacher_pcas: list[Path | None] = []
    if online_teacher_enabled:
        checkpoints_value = online_teacher_cfg.get("checkpoints")
        if checkpoints_value is not None:
            if not isinstance(checkpoints_value, list) or not checkpoints_value:
                raise ValueError("train.teacher.checkpoints debe ser una lista no vacía")
            online_teacher_checkpoints = [Path(value) for value in checkpoints_value]
            folds_value = online_teacher_cfg.get("folds")
            if not folds_value:
                raise ValueError("train.teacher.checkpoints requiere train.teacher.folds")
            online_teacher_folds_path = Path(folds_value)
            fold_of_row_group = _validate_oof_folds(
                online_teacher_folds_path, n_data_row_groups, online_teacher_checkpoints,
                allow_partial_teacher=bool(online_teacher_cfg.get("allow_partial_teacher", False)),
            )
            online_teacher_checkpoint = online_teacher_checkpoints[0]
        else:
            checkpoint_value = online_teacher_cfg.get("checkpoint")
            if not checkpoint_value:
                raise ValueError("train.teacher activo requiere checkpoint o checkpoints")
            online_teacher_checkpoint = Path(checkpoint_value)
            online_teacher_checkpoints = [online_teacher_checkpoint]
            if not online_teacher_checkpoint.exists():
                raise FileNotFoundError(f"train.teacher.checkpoint no existe: {online_teacher_checkpoint}")
        if online_teacher_checkpoints and not bool(online_teacher_cfg.get("allow_partial_teacher", False)):
            missing = [str(path) for path in online_teacher_checkpoints if not path.exists()]
            if missing:
                raise FileNotFoundError(f"faltan checkpoints de train.teacher: {missing}")
        if isinstance(online_teacher_pca, list):
            online_teacher_pcas = [None if value is None else Path(value) for value in online_teacher_pca]
        elif online_teacher_pca is not None:
            online_teacher_pcas = [Path(online_teacher_pca)]
        if fold_of_row_group is not None and online_teacher_pcas and len(online_teacher_pcas) not in {1, len(online_teacher_checkpoints)}:
            raise ValueError("train.teacher.pca debe tener una ruta por maestro OOF")
        if fold_of_row_group is not None and len(online_teacher_pcas) == 1:
            online_teacher_pcas = online_teacher_pcas * len(online_teacher_checkpoints)
        if any(path is not None and not path.exists() for path in online_teacher_pcas):
            missing = [str(path) for path in online_teacher_pcas if path is not None and not path.exists()]
            raise FileNotFoundError(f"faltan PCA de train.teacher: {missing}")
    train_ids = _select_ids(train_ids, args.train_limit, seed, 101)
    val_ids = _select_ids(val_ids, args.val_limit, seed, 103)
    train_groups = row_groups_for_sequences(folds, train_ids)
    if distill_alpha_tail is not None:
        threshold, sample_sequences, sample_rows = _sample_distill_alpha_tail_threshold(
            data_path,
            train_groups,
            distill_alpha_tail["quantile"],
            seed,
            max_sequences=64,
        )
        distill_alpha_tail["threshold"] = threshold
        distill_alpha_tail["sample_sequences"] = sample_sequences
        distill_alpha_tail["sample_rows"] = sample_rows
        # El YAML de origen permanece intacto; el config serializado en logs/checkpoint contiene el umbral
        # derivado para que la cadena sea reproducible y auditable.
        cfg.setdefault("train", {})["distill_alpha_tail"] = dict(distill_alpha_tail)
        train_cfg["distill_alpha_tail"] = dict(distill_alpha_tail)
    aux_targets_spec, aux_future_spec, aux_provenance = _prepare_auxiliary_specs(data_path, train_groups, train_cfg)
    aux_future_model_spec = None if aux_future_spec is None else {
        key: value for key, value in aux_future_spec.items() if key not in {"scale_path", "stats_path"}
    }
    if train_cfg.get("pretext") not in (None, False):
        if aux_targets_spec is not None or aux_future_spec is not None:
            raise ValueError("train.aux_targets/aux_future no se combinan con train.pretext; son pérdidas del ajuste principal")
        return _train_pretext(
            args,
            cfg,
            model_cfg,
            train_cfg,
            data_path,
            folds,
            fold,
            all_ids,
            train_ids,
            n_data_row_groups,
            out_dir,
            seed,
            epochs,
        )
    val_groups = row_groups_for_sequences(folds, val_ids)
    init_checkpoint_value = getattr(args, "init_checkpoint", None) or train_cfg.get("init_checkpoint") or cfg.get("init_checkpoint")
    init_checkpoint = None if not init_checkpoint_value else Path(init_checkpoint_value)
    if init_checkpoint is not None and not init_checkpoint.exists():
        raise FileNotFoundError(f"--init-checkpoint no existe: {init_checkpoint}")
    q_alpha = float(train_cfg.get("q_alpha", 0.0))
    q_floor = float(train_cfg.get("q_floor", 0.25))
    if not np.isfinite(q_floor) or q_floor < 0.0 or q_floor > 4.0:
        raise ValueError("train.q_floor debe estar entre 0 y 4")
    q_path_value = train_cfg.get("q_path")
    q_path = None if not q_path_value else Path(q_path_value)
    if q_alpha < 0.0 or q_alpha > 1.0:
        raise ValueError("train.q_alpha debe estar en [0, 1]")
    if q_alpha > 0.0 and q_path is None:
        raise ValueError("train.q_alpha > 0 requiere train.q_path")
    sampling_weights_value = train_cfg.get("sequence_sampling_weights")
    sampling_weights_provenance = None
    if sampling_weights_value not in (None, False, ""):
        # Constructor 51 (E111, opt-in): muestreo de secuencias de train con reposición según pesos dados, por época.
        sampling_probabilities = _load_sequence_sampling_weights(
            sampling_weights_value, train_ids, train_groups, n_data_row_groups
        )
        train_ds = _WeightedRowGroupDataset(
            data_path,
            train_groups,
            sampling_probabilities,
            q_path=q_path if q_alpha > 0.0 else None,
            teacher_path=teacher_path if distill_enabled else None,
            seed=seed,
        )
        sampling_weights_provenance = {
            "path": str(sampling_weights_value),
            "sha256": hashlib.sha256(Path(sampling_weights_value).read_bytes()).hexdigest(),
            "effective_sample_size": float(1.0 / np.sum(np.square(sampling_probabilities))),
        }
    else:
        train_ds = RowGroupDataset(
            data_path,
            train_groups,
            q_path=q_path if q_alpha > 0.0 else None,
            teacher_path=teacher_path if distill_enabled else None,
            seed=seed,
            shuffle=True,
        )
    val_ds = RowGroupDataset(data_path, val_groups, seed=seed, shuffle=False)
    workers = int(train_cfg.get("num_workers", 0))
    batch_size_override = getattr(args, "batch_size", None)
    loader_batch_size = train_cfg.get("batch_size", 16) if batch_size_override is None else batch_size_override
    if int(loader_batch_size) <= 0:
        raise ValueError("--batch-size/train.batch_size debe ser positivo")
    loader_kw = dict(batch_size=int(loader_batch_size), num_workers=workers, pin_memory=False)
    train_loader = DataLoader(train_ds, shuffle=False, collate_fn=collate_row_groups, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=loader_kw["batch_size"], num_workers=workers, pin_memory=False,
                            collate_fn=collate_row_groups,
                            persistent_workers=False)

    adapt_cfg = train_cfg.get("adapt")
    if adapt_cfg is not None and not isinstance(adapt_cfg, dict):
        raise ValueError("train.adapt debe ser un mapa")
    adapt_cfg = {} if adapt_cfg is None else dict(adapt_cfg)
    adapt_enabled = bool(adapt_cfg)
    adapt_source = str(adapt_cfg.get("source", "")).lower() if adapt_enabled else None
    adapt_ids_spec = adapt_cfg.get("ids")
    adapt_mask_mode = str(adapt_cfg.get("mask", "need")).lower() if adapt_enabled else None
    adapt_q_mode = str(adapt_cfg.get("q", "none")).lower() if adapt_enabled else None
    adapt_coefficient = float(adapt_cfg.get("loss_coefficient", 0.5)) if adapt_enabled else 0.0
    adapt_batch_size = int(adapt_cfg.get("batch_size", 4)) if adapt_enabled else 0
    if adapt_enabled:
        if online_teacher_enabled:
            raise ValueError("train.teacher online no se combina con train.adapt en este constructor")
        if adapt_source not in {"train", "valid"}:
            raise ValueError("train.adapt.source debe ser 'train' o 'valid'")
        if adapt_batch_size <= 0:
            raise ValueError("train.adapt.batch_size debe ser positivo")
        if adapt_coefficient < 0.0 or not np.isfinite(adapt_coefficient):
            raise ValueError("train.adapt.loss_coefficient debe ser no negativo y finito")
        if adapt_mask_mode not in {"need", "scored"}:
            raise ValueError("train.adapt.mask debe ser 'need' o 'scored'")
        if adapt_q_mode not in {"none", "oof", "train"}:
            raise ValueError("train.adapt.q debe ser 'none', 'oof' o 'train'")
        if adapt_source == "valid" and adapt_q_mode == "train":
            raise ValueError("train.adapt.q=train sólo es válido con source=train")
        if adapt_source == "valid" and not isinstance(adapt_ids_spec, (str, list)):
            raise ValueError("source=valid requiere ids=A_cal, A_dev, A_calAdev o una lista sellada")
        if adapt_source == "train" and not (adapt_ids_spec is None or (isinstance(adapt_ids_spec, str) and adapt_ids_spec.lower() in {"train", "all"})):
            raise ValueError("source=train admite ids=train/all (el mismo pool del entrenamiento)")
        if str(train_cfg.get("sequence_loss", "batch")) != "per_sequence_wmse":
            raise ValueError("train.adapt requiere train.sequence_loss=per_sequence_wmse")
        if str(train_cfg.get("loss", "wmse")) != "wmse":
            raise ValueError("train.adapt requiere train.loss=wmse")

    adapt_pool_ids = np.empty(0, dtype=np.int64)
    adapt_excluded_ids = np.empty(0, dtype=np.int64)
    adapt_positions = None
    adapt_dataset = None
    adapt_loader = None
    adapt_cycler = None
    adapt_q_path = None
    adapt_teacher_path = None
    adapt_valid_path = adapt_valid_mask_path = None
    if adapt_enabled:
        if adapt_source == "train":
            # A es un control isomórfico: el lote auxiliar sale del mismo pool ya seleccionado para train.
            adapt_pool_ids = np.asarray(train_ids, dtype=np.int64).copy()
            adapt_groups = row_groups_for_sequences(folds, adapt_pool_ids)
            adapt_q_path = q_path if adapt_q_mode == "train" else None
            adapt_dataset = RowGroupDataset(
                data_path,
                adapt_groups,
                q_path=adapt_q_path,
                seed=seed + 20_021,
                shuffle=True,
            )
        else:
            valid_adapt_path = _valid_path(cfg, data_path, "valid_path")
            valid_adapt_mask_path = _valid_path(cfg, data_path, "valid_mask_path")
            adapt_valid_path = valid_adapt_path
            adapt_valid_mask_path = valid_adapt_mask_path
            split_path = Path(cfg.get("data", {}).get("split_path", "configs/valid_split_wnn33.json"))
            requested_valid_ids = _sealed_valid_ids(split_path, adapt_ids_spec)
            adapt_positions = {int(seq): index for index, seq in enumerate(list_sequences(valid_adapt_path))}
            missing = [int(seq) for seq in requested_valid_ids if int(seq) not in adapt_positions]
            if missing:
                raise ValueError(f"ids de adaptación ausentes en valid: {missing[:5]}")
            # Conserva el filtro histórico sólo para el caso histórico A_cal; la expansión
            # A_cal+A_dev debe recorrer los 936 ids sellados, incluido el único bloque sin
            # ambos signos que antes se excluía por motivos de diagnóstico.
            if isinstance(adapt_ids_spec, str) and adapt_ids_spec.strip().lower() == "a_cal":
                adapt_pool_ids, adapt_excluded_ids, adapt_positions = _valid_adaptation_pool(
                    valid_adapt_path, valid_adapt_mask_path, requested_valid_ids
                )
            else:
                adapt_pool_ids = requested_valid_ids.copy()
                adapt_excluded_ids = np.empty(0, dtype=np.int64)
            if len(adapt_pool_ids) < adapt_batch_size:
                raise ValueError("el pool de validación no alcanza para un lote de adaptación")
            adapt_groups = np.asarray([adapt_positions[int(seq)] for seq in adapt_pool_ids], dtype=np.int64)
            if adapt_q_mode == "oof":
                adapt_q_path_value = adapt_cfg.get("q_path", "data/processed/wnn33/q_Acal_oof.f16")
                adapt_q_path = Path(adapt_q_path_value)
                if not adapt_q_path.exists():
                    raise FileNotFoundError(f"train.adapt.q=oof requiere el memmap: {adapt_q_path}")
            adapt_teacher_value = adapt_cfg.get("teacher_path")
            if adapt_teacher_value:
                adapt_teacher_path = Path(adapt_teacher_value)
                if not adapt_teacher_path.exists():
                    raise FileNotFoundError(f"train.adapt.teacher_path no existe: {adapt_teacher_path}")
                _validate_teacher_metadata_alignment(adapt_teacher_path, valid_adapt_path)
            adapt_dataset = RowGroupDataset(
                valid_adapt_path,
                adapt_groups,
                mask_path=valid_adapt_mask_path,
                q_path=adapt_q_path,
                teacher_path=adapt_teacher_path,
                seed=seed + 20_021,
                shuffle=True,
            )
        adapt_loader = DataLoader(
            adapt_dataset,
            batch_size=adapt_batch_size,
            num_workers=workers,
            pin_memory=False,
            drop_last=True,
            shuffle=False,
            collate_fn=collate_row_groups,
            persistent_workers=False,
        )
        adapt_cycler = _CyclingLoader(adapt_dataset, adapt_loader, seed + 20_021)

    # La expansión final usa un flujo mixto: train y cada fuente adicional se
    # recorren una vez por época y sus lotes se intercalan. Se mantiene separado
    # de ``train.adapt`` para que el camino histórico conserve exactamente su
    # semántica (incluido su coeficiente 0,5 y sus ciclos auxiliares).
    extra_sources_cfg = train_cfg.get("extra_sources")
    extra_sources_enabled = extra_sources_cfg not in (None, False, [])
    if extra_sources_enabled and adapt_enabled:
        raise ValueError("train.extra_sources y train.adapt no se pueden activar juntos")
    extra_streams: list[dict] = []
    mixed_loader = None
    train_stream_spec = {
        "name": "train",
        "source": "train",
        "mask": "need",
        "q": "train" if q_alpha > 0.0 else "none",
        "loss_coefficient": 1.0,
        "dataset": train_ds,
        "loader": train_loader,
    }
    extra_interleave = str(train_cfg.get("extra_interleave", "round_robin")).lower()
    if extra_interleave not in EXTRA_INTERLEAVE_MODES:
        raise ValueError(f"train.extra_interleave debe ser uno de {sorted(EXTRA_INTERLEAVE_MODES)}")
    extra_oversample_value = train_cfg.get("extra_oversample", 1)
    if isinstance(extra_oversample_value, bool) or int(extra_oversample_value) != float(extra_oversample_value) or int(extra_oversample_value) < 1:
        raise ValueError("train.extra_oversample debe ser un entero >= 1")
    extra_oversample = int(extra_oversample_value)
    if not extra_sources_enabled and (extra_interleave != "round_robin" or extra_oversample != 1):
        raise ValueError("train.extra_interleave/extra_oversample requieren train.extra_sources")
    if len(train_ids) == 0 and not extra_sources_enabled:
        raise ValueError("train.train_ids vacío sólo se admite con train.extra_sources (entrenamiento sólo con valid)")
    if extra_sources_enabled:
        if not isinstance(extra_sources_cfg, list) or not extra_sources_cfg:
            raise ValueError("train.extra_sources debe ser una lista no vacía")
        split_path = Path(cfg.get("data", {}).get("split_path", "configs/valid_split_wnn33.json"))
        valid_extra_path = _valid_path(cfg, data_path, "valid_path")
        valid_extra_mask_path = _valid_path(cfg, data_path, "valid_mask_path")
        valid_seq_ids = list_sequences(valid_extra_path)
        valid_positions = {int(seq): index for index, seq in enumerate(valid_seq_ids)}
        for index, raw_source in enumerate(extra_sources_cfg):
            if not isinstance(raw_source, dict):
                raise ValueError("cada train.extra_sources debe ser un mapa")
            source_cfg = dict(raw_source)
            source = str(source_cfg.get("source", "")).lower()
            if source != "valid":
                raise ValueError("train.extra_sources sólo admite source=valid")
            allow_sealed_b = bool(source_cfg.get("allow_sealed_B", False))
            if allow_sealed_b:
                print("AVISO: train.extra_sources usa B (allow_sealed_B): B deja de ser validación; sólo tras la apertura única del 21-sep", flush=True)
            ids = _sealed_valid_ids(split_path, source_cfg.get("ids"), allow_b=allow_sealed_b)
            missing = [int(seq) for seq in ids.tolist() if int(seq) not in valid_positions]
            if missing:
                raise ValueError(f"extra_sources contiene ids ausentes de valid: {missing[:5]}")
            mask_mode = str(source_cfg.get("mask", "scored")).lower()
            if mask_mode not in {"need", "scored", "like_train"}:
                raise ValueError("train.extra_sources.mask debe ser 'need', 'scored' o 'like_train'")
            q_mode = str(source_cfg.get("q", "none")).lower()
            extra_q_path = None
            if q_mode == "path":
                # Constructor 51 (E110, opt-in): q̂ de valid desde un memmap alineado con los row groups de valid, con el
                # mismo modelo que el q de train; exige la máscara 'like_train' para que la pérdida sea idéntica a la de train.
                if mask_mode != "like_train":
                    raise ValueError("train.extra_sources con q=path requiere mask=like_train")
                if q_alpha <= 0.0:
                    raise ValueError("train.extra_sources con q=path requiere train.q_alpha > 0")
                q_path_extra_value = source_cfg.get("q_path")
                if not q_path_extra_value:
                    raise ValueError("train.extra_sources con q=path requiere q_path")
                extra_q_path = Path(q_path_extra_value)
                if not extra_q_path.exists():
                    raise FileNotFoundError(f"train.extra_sources.q_path no existe: {extra_q_path}")
            elif q_mode != "none":
                raise ValueError("train.extra_sources de valid requiere q=none (máscara real) o q=path (q̂ con mask=like_train)")
            elif mask_mode == "like_train":
                raise ValueError("train.extra_sources con mask=like_train requiere q=path")
            coefficient = float(source_cfg.get("loss_coefficient", 1.0))
            if coefficient < 0.0 or not np.isfinite(coefficient):
                raise ValueError("train.extra_sources.loss_coefficient debe ser no negativo y finito")
            batch_size = int(source_cfg.get("batch_size", loader_kw["batch_size"]))
            if batch_size <= 0:
                raise ValueError("train.extra_sources.batch_size debe ser positivo")
            teacher_value = source_cfg.get("teacher_path")
            if distill_enabled and not teacher_value:
                raise ValueError("train.extra_sources de valid requiere teacher_path con destilación activa")
            teacher_extra_path = None if not teacher_value else Path(teacher_value)
            if teacher_extra_path is not None:
                if not teacher_extra_path.exists():
                    raise FileNotFoundError(f"train.extra_sources.teacher_path no existe: {teacher_extra_path}")
                _validate_teacher_metadata_alignment(teacher_extra_path, valid_extra_path)
                teacher_count = teacher_row_group_count(teacher_extra_path)
                required_group = max(valid_positions[int(seq)] for seq in ids.tolist())
                if required_group >= teacher_count:
                    raise ValueError(
                        f"teacher_path de valid sólo contiene {teacher_count} row groups; falta group={required_group}"
                    )
            groups = np.asarray([valid_positions[int(seq)] for seq in ids.tolist()], dtype=np.int64)
            # Constructor 51 (E110): con extra_oversample=k cada secuencia aparece exactamente k veces por época, barajadas.
            epoch_groups = groups if extra_oversample == 1 else np.tile(groups, extra_oversample)
            dataset_kwargs = {} if extra_q_path is None else {"q_path": extra_q_path}
            dataset = RowGroupDataset(
                valid_extra_path,
                epoch_groups,
                mask_path=valid_extra_mask_path,
                teacher_path=teacher_extra_path,
                seed=seed + 30_017 + index,
                shuffle=True,
                **dataset_kwargs,
            )
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                num_workers=workers,
                pin_memory=False,
                drop_last=False,
                shuffle=False,
                collate_fn=collate_row_groups,
                persistent_workers=False,
            )
            extra_streams.append({
                "name": str(source_cfg.get("name", f"valid_{index}")),
                "source": source,
                "ids": ids,
                "groups": groups,
                "mask": mask_mode,
                "q": q_mode,
                "loss_coefficient": coefficient,
                "teacher_path": teacher_extra_path,
                "q_path": extra_q_path,
                "oversample": extra_oversample,
                "dataset": dataset,
                "loader": loader,
            })
        mixed_loader = _MixedBatchLoader([train_stream_spec, *extra_streams], seed + 30_001, interleave=extra_interleave)

    def _extra_source_summary(stream: dict) -> dict:
        summary = {
            "name": str(stream["name"]),
            "source": str(stream["source"]),
            "ids": [int(value) for value in stream["ids"].tolist()],
            "n_sequences": int(len(stream["ids"])),
            "batch_size": int(stream["loader"].batch_size),
            "mask": str(stream["mask"]),
            "q": str(stream["q"]),
            "loss_coefficient": float(stream["loss_coefficient"]),
            "teacher_path": None if stream.get("teacher_path") is None else str(stream["teacher_path"]),
        }
        # Constructor 51: claves nuevas sólo cuando se usan, para que la metadata histórica no cambie byte a byte.
        if stream.get("q_path") is not None:
            summary["q_path"] = str(stream["q_path"])
        if int(stream.get("oversample", 1)) != 1:
            summary["oversample"] = int(stream["oversample"])
        return summary

    extra_sources_summary = [_extra_source_summary(stream) for stream in extra_streams]
    # Constructor 51: procedencia de las opciones opt-in del cargador (sólo las activas: sin ellas, metrics/checkpoint no cambian).
    loader_options_c51: dict = {}
    if train_ids_provenance is not None:
        loader_options_c51["train_ids"] = train_ids_provenance
    if sampling_weights_provenance is not None:
        loader_options_c51["sequence_sampling_weights"] = sampling_weights_provenance
    if extra_interleave != "round_robin":
        loader_options_c51["extra_interleave"] = extra_interleave
    if extra_oversample != 1:
        loader_options_c51["extra_oversample"] = extra_oversample

    init_loaded_keys: list[str] = []
    init_skipped_keys: list[str] = []
    init_from_pretext = False
    if init_checkpoint is None:
        architecture = str(model_cfg.get("architecture", "wnn33_direct_gru"))
        if uses_attention(model_cfg):  # constructor 44
            model = build_attention_forecaster(model_cfg)
        elif architecture == "wnn33_cached_tcn":
            model = build_cached_tcn(model_cfg)
        elif architecture == "wnn33_lag_mlp":
            allowed = {"architecture", "n_features", "width", "n_outputs", "lags", "lags_of_current_only"}
            unknown = sorted(set(model_cfg) - allowed)
            if unknown:
                raise ValueError(f"claves desconocidas para {architecture}: {unknown}")
            model = LagMLP(
                n_features=int(model_cfg.get("n_features", 112)),
                width=int(model_cfg.get("width", 32)),
                n_outputs=int(model_cfg.get("n_outputs", 2)),
                lags=model_cfg.get("lags", [0, 1, 2, 4, 8, 16, 32, 64]),
                lags_of_current_only=bool(model_cfg.get("lags_of_current_only", False)),
            )
        elif architecture == "wnn33_min_gru":
            allowed = {"architecture", "n_features", "d_model", "n_layers", "n_outputs", "dropout"}
            unknown = sorted(set(model_cfg) - allowed)
            if unknown:
                raise ValueError(f"claves desconocidas para {architecture}: {unknown}")
            model = MinGRUForecaster(
                n_features=int(model_cfg.get("n_features", 112)),
                d_model=int(model_cfg.get("d_model", 256)),
                n_layers=int(model_cfg.get("n_layers", 2)),
                n_outputs=int(model_cfg.get("n_outputs", 2)),
                dropout=float(model_cfg.get("dropout", 0.0) or 0.0),
            )
        elif architecture == "wnn33_stride4":
            allowed = {
                "architecture", "n_features", "block_size", "block_features_dim", "d_model", "n_layers",
                "n_outputs", "dropout", "input_transform",
            }
            unknown = sorted(set(model_cfg) - allowed)
            if unknown:
                raise ValueError(f"claves desconocidas para {architecture}: {unknown}")
            model = Stride4GRUForecaster(
                n_features=int(model_cfg.get("n_features", 112)),
                block_size=int(model_cfg.get("block_size", 4)),
                d_model=int(model_cfg.get("d_model", 256)),
                n_layers=int(model_cfg.get("n_layers", 2)),
                n_outputs=int(model_cfg.get("n_outputs", 2)),
                dropout=float(model_cfg.get("dropout", 0.0) or 0.0),
                input_transform=model_cfg.get("input_transform"),
            )
        elif architecture == "wnn33_hybrid":  # constructor 43
            model = build_hybrid_stack(model_cfg, aux_targets=aux_targets_spec, aux_future=aux_future_model_spec)
        elif architecture == "wnn33_direct_gru":
            model = wnn33_direct_gru(
                model_cfg, aux_targets=aux_targets_spec, aux_future=aux_future_model_spec
            )
        else:
            raise ValueError(f"model.architecture desconocida: {architecture}")
    else:
        # Sólo se cargan pesos/config estructural; optimizer y scheduler se crean abajo desde cero.
        source_model = load_checkpoint(init_checkpoint, map_location="cpu")
        if uses_attention(model_cfg) or getattr(source_model, "is_attention", False):  # constructor 44
            check_attention_init_compat(model_cfg, source_model)
        if _is_pretext_checkpoint(init_checkpoint, source_model):
            init_from_pretext = True
            model, init_loaded_keys, init_skipped_keys = _load_pretext_encoder(
                dict(model_cfg, aux_targets=aux_targets_spec, aux_future=aux_future_model_spec),
                init_checkpoint,
                load_input_transform=bool(train_cfg.get("init_load_input_transform", True)),
            )
        else:
            # Camino histórico de constructor 8: conserva la carga estricta completa y, por tanto, la ruta sin
            # pretexto no cambia. Se registra la procedencia para hacer auditable cualquier init checkpoint.
            requested_embedding = model_cfg.get("input_embedding") not in (None, False)
            requested_factorized = str(model_cfg.get("head", "linear")).lower() == "factorized"
            source_is_plain_head = isinstance(source_model, WNN33GRUForecaster) and not source_model.has_factorized_head
            needs_rebuild = requested_embedding and isinstance(source_model, WNN33GRUForecaster) and source_model.input_embedding is None
            needs_rebuild = needs_rebuild or (requested_factorized and source_is_plain_head)
            if needs_rebuild and isinstance(source_model, WNN33GRUForecaster):
                # Reconstruye sólo los módulos solicitados por la configuración nueva y copia todos los pesos
                # compatibles. La cabeza factorized recibe además una inicialización signo×magnitud desde la
                # Linear histórica para que el primer forward sea una aproximación acotada de la predicción vieja.
                target_cfg = dict(source_model.config)
                target_cfg.update(model_cfg)
                target_cfg.pop("architecture", None)
                target_cfg.pop("n_features", None)
                target_cfg.pop("n_outputs", None)
                model = wnn33_direct_gru(
                    target_cfg, aux_targets=aux_targets_spec, aux_future=aux_future_model_spec
                )
                source_state = source_model.state_dict()
                target_state = model.state_dict()
                init_loaded_keys = []
                init_skipped_keys = []
                for key, value in source_state.items():
                    if key in target_state and target_state[key].shape == value.shape:
                        target_state[key] = value.detach().clone()
                        init_loaded_keys.append(key)
                    else:
                        init_skipped_keys.append(key)
                model.load_state_dict(target_state, strict=True)
                if requested_factorized and source_is_plain_head:
                    model.initialize_factorized_from_linear(source_model.head)
            else:
                check_hybrid_init_compat(model_cfg, source_model)  # constructor 43: model.layers debe coincidir
                requested_rnn = model_cfg.get("rnn")
                source_rnn = getattr(source_model, "rnn", "gru")
                if requested_rnn not in (None, False, "") and str(requested_rnn).lower() != source_rnn:
                    raise ValueError(
                        f"--init-checkpoint es model.rnn={source_rnn} pero la config pide model.rnn={requested_rnn}"
                    )
                model = source_model
                init_loaded_keys = sorted(model.state_dict())
    model = model.to(device)
    online_teachers: list[nn.Module] = []
    feature_proj = None
    if online_teacher_enabled:
        if teacher_kind == "causal_gru" and len(online_teacher_checkpoints) != 1:
            raise ValueError("train.teacher.kind=causal_gru requiere un único checkpoint")
        for index, checkpoint in enumerate(online_teacher_checkpoints):
            pca_path = online_teacher_pcas[index] if index < len(online_teacher_pcas) else None
            online_teachers.append(
                load_teacher(
                    checkpoint,
                    teacher_kind,
                    pca=pca_path,
                    proj=str(online_teacher_cfg.get("proj", "random")),
                    k=teacher_k,
                    seed=int(online_teacher_cfg.get("seed", seed)) + index,
                    map_location="cpu",
                ).to(device).eval()
            )
        if teacher_feature_lambda is None or teacher_feature_lambda > 0.0:
            if not isinstance(model, WNN33GRUForecaster):
                raise ValueError("train.teacher.feature_lambda > 0 requiere model.architecture=wnn33_direct_gru")
            feature_dims = {teacher.feature_dim for teacher in online_teachers}
            if len(feature_dims) != 1:
                raise ValueError("todos los maestros OOF deben tener la misma dimensión de features")
            feature_proj = nn.ModuleList(
                [nn.Linear(model.d_models[-1], next(iter(feature_dims))) for _ in online_teachers]
            ).to(device)
    tbptt = int(train_cfg.get("tbptt", 2000))
    if tbptt <= 0:
        raise ValueError("train.tbptt debe ser positivo")
    loss_kind = str(train_cfg.get("loss", "wmse"))
    if loss_kind not in {"wmse", "pearson", "pearson_block"}:
        raise ValueError("train.loss debe ser 'wmse', 'pearson' o 'pearson_block'")
    if (aux_targets_spec is not None or aux_future_spec is not None) and loss_kind != "wmse":
        raise ValueError("train.aux_targets/aux_future requieren train.loss=wmse")
    sequence_loss = str(train_cfg.get("sequence_loss", "batch"))
    if sequence_loss not in {"batch", "per_sequence_wmse", "per_sequence_target_wmse", "global_mass_wmse"}:
        raise ValueError("train.sequence_loss debe ser 'batch', 'per_sequence_wmse', 'per_sequence_target_wmse' o 'global_mass_wmse'")
    if sequence_loss != "batch" and loss_kind != "wmse":
        raise ValueError("train.sequence_loss distinto de 'batch' requiere train.loss=wmse")
    if distill_enabled and loss_kind != "wmse":
        raise ValueError("la destilación causal requiere train.loss=wmse")
    if pearson_aux is not None and pearson_aux["beta"] > 0.0 and loss_kind != "wmse":
        raise ValueError("train.pearson_aux requiere train.loss=wmse")
    if online_teacher_enabled and loss_kind != "wmse":
        raise ValueError("train.teacher requiere train.loss=wmse")
    target_weight_power, loss_basis, loss_basis_weights = _validate_loss_basis_options(
        train_cfg.get("target_weight_power", 1.0),
        train_cfg.get("loss_basis", "original"),
        train_cfg.get("loss_basis_weights", "own"),
    )
    if (target_weight_power != 1.0 or loss_basis != "original") and loss_kind != "wmse":
        raise ValueError("train.target_weight_power/loss_basis requieren train.loss=wmse")
    loss_steps = str(train_cfg.get("loss_steps", "scored"))
    if loss_steps not in {"all", "scored"}:
        raise ValueError("train.loss_steps debe ser 'all' o 'scored'")
    teacher_feature_lambda_effective = 0.0 if teacher_feature_lambda is None else float(teacher_feature_lambda)
    if feature_lambda_auto:
        if feature_proj is None:
            raise ValueError("feature_lambda=auto requiere una cabeza de features")
        teacher_feature_lambda_effective = _calibrate_feature_lambda(
            model, train_loader, online_teachers, fold_of_row_group, feature_proj,
            teacher_control=teacher_control, teacher_batch_chunks=teacher_batch_chunks,
            tbptt=int(train_cfg.get("tbptt", 2000)), loss_kind=loss_kind,
            sequence_loss=sequence_loss, loss_steps=loss_steps, q_alpha=q_alpha, q_floor=q_floor,
            target_weight_power=target_weight_power, loss_basis=loss_basis,
            loss_basis_weights=loss_basis_weights,
            model_device=device,
            distill_alpha=distill_alpha,
            distill_weight=distill_weight,
            distill_alpha_tail=distill_alpha_tail,
        )
    tail_reweight = float(train_cfg.get("tail_reweight", 0.0))
    tail_threshold = float(train_cfg.get("tail_threshold", 2.0))
    if tail_reweight < 0.0 or not np.isfinite(tail_reweight):
        raise ValueError("train.tail_reweight debe ser no negativo y finito")
    if tail_threshold <= 0.0 or not np.isfinite(tail_threshold):
        raise ValueError("train.tail_threshold debe ser positivo y finito")
    sign_bce_weight = float(train_cfg.get("sign_bce_weight", 0.0))
    if sign_bce_weight < 0.0 or not np.isfinite(sign_bce_weight):
        raise ValueError("train.sign_bce_weight debe ser no negativo y finito")
    if sign_bce_weight > 0.0 and not getattr(model, "has_factorized_head", False):
        raise ValueError("train.sign_bce_weight > 0 requiere model.head=factorized")
    if sign_bce_weight > 0.0 and online_teacher_enabled:
        raise ValueError("train.sign_bce_weight no se combina con train.teacher online")
    lr = float(train_cfg.get("lr", 1e-3))
    tbptt_update = str(train_cfg.get("tbptt_update", "chunk"))
    if tbptt_update not in {"chunk", "sequence"}:
        raise ValueError("train.tbptt_update debe ser 'chunk' o 'sequence'")
    if bool(train_cfg.get("pcgrad", False)) and tbptt_update != "chunk":
        raise ValueError("train.pcgrad requiere train.tbptt_update=chunk")
    if loss_kind == "pearson_block" and tbptt_update != "sequence":
        # Los estadísticos de la primera pasada sólo son compatibles con θ fijo hasta terminar el minibatch.
        tbptt_update = "sequence"
    loss_mix_lambda = float(train_cfg.get("loss_mix_lambda", 0.0))
    if loss_mix_lambda < 0:
        raise ValueError("train.loss_mix_lambda debe ser no negativo")
    chunks_per_seq = int(np.ceil(20_000 / tbptt)) if tbptt_update == "chunk" else 1
    init_freeze_epochs = int(train_cfg.get("init_freeze_epochs", 0) or 0)
    if init_freeze_epochs < 0:
        raise ValueError("train.init_freeze_epochs debe ser no negativo")
    if init_freeze_epochs > 0 and not hasattr(model, "gru"):
        raise ValueError("train.init_freeze_epochs requiere un modelo con GRU")
    freeze_value = train_cfg.get("freeze", [])
    if freeze_value in (None, False):
        freeze_prefixes: list[str] = []
    elif isinstance(freeze_value, list) and all(isinstance(item, str) and item for item in freeze_value):
        freeze_prefixes = [item.rstrip(".") for item in freeze_value]
    else:
        raise ValueError("train.freeze debe ser una lista de prefijos de parámetros")

    pcgrad_enabled = bool(train_cfg.get("pcgrad", False))
    if pcgrad_enabled and (
        loss_kind != "wmse"
        or loss_basis != "original"
        or aux_targets_spec is not None
        or aux_future_spec is not None
        or online_teacher_enabled
        or adapt_enabled
        or model.has_tail_head
        or model.has_bin_head
        or sign_bce_weight > 0.0
        or distill_alpha_tail is not None
        or (pearson_aux is not None and pearson_aux["beta"] > 0.0)
    ):
        raise ValueError(
            "train.pcgrad requiere la pérdida wmse original sin cabezas/pérdidas auxiliares, adaptación ni maestro online"
        )

    _apply_parameter_freeze(model, freeze_prefixes, init_freeze_epochs, 0)
    trainable_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not any(name == prefix or name.startswith(prefix + ".") for prefix in freeze_prefixes)
    ]
    if not trainable_parameters:
        raise ValueError("train.freeze dejó el modelo sin parámetros entrenables")
    pcgrad_rng = random.Random(seed + 33)
    trunk_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and not (name == "head" or name.startswith("head."))
    ]
    if pcgrad_enabled and not trunk_parameters:
        raise ValueError("train.pcgrad requiere por lo menos un parámetro entrenable de tronco")
    if feature_proj is not None:
        trainable_parameters.extend(feature_proj.parameters())
    if callable(getattr(model, "optimizer_param_groups", None)):
        # --- constructor 43: recurrencias LRU/S4D con lr × lr_mult y sin weight decay; el resto, la receta. ---
        param_groups = model.optimizer_param_groups(trainable_parameters, float(train_cfg.get("weight_decay", 1e-4)))
        for group in param_groups:
            group["lr"] = lr * float(group["lr_mult"])
        optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    else:
        optimizer = torch.optim.AdamW(trainable_parameters, lr=lr, weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    aux_future_stats = None
    if aux_future_spec is not None:
        aux_future_stats = load_input_stats(aux_future_spec["stats_path"])
    max_batches_value = getattr(args, "max_batches", None)
    max_batches_value = train_cfg.get("max_batches") if max_batches_value is None else max_batches_value
    max_batches = None if max_batches_value is None else int(max_batches_value)
    if max_batches is not None and max_batches < 0:
        raise ValueError("--max-batches/train.max_batches debe ser no negativo")
    # ``train.schedule_epochs`` desacopla la longitud del OneCycle de las épocas entrenadas: con schedule_epochs=6 y --epochs 4 se
    # reproduce exactamente el checkpoint de la época 4 de un ciclo de 6 (el pico observado), sin pagar la cola de LR bajo.
    schedule_epochs = int(train_cfg.get("schedule_epochs", epochs) or epochs)
    if schedule_epochs < epochs:
        raise ValueError("train.schedule_epochs debe ser >= las épocas entrenadas")
    epoch_loader = mixed_loader if extra_sources_enabled else train_loader
    scheduled_batches = len(epoch_loader) if max_batches is None or max_batches <= 0 else min(len(epoch_loader), max_batches)
    schedule = str(train_cfg.get("schedule", "onecycle")).lower()
    scheduler = _make_scheduler(
        optimizer,
        schedule,
        lr,
        schedule_epochs,
        scheduled_batches,
        chunks_per_seq,
        float(train_cfg.get("warmup_frac", 0.1)),
    )
    clip_grad = float(train_cfg.get("clip_grad", 1.0))
    ema_decay = float(train_cfg.get("ema_decay", 0.0))
    ema_state = EMAState(model, ema_decay)
    pearson_aux_state = PearsonAuxState() if pearson_aux is not None and pearson_aux["beta"] > 0.0 else None
    select_mode = str(train_cfg.get("select", "last"))
    if select_mode not in {"last", "best_official"}:
        raise ValueError("train.select debe ser 'last' o 'best_official'")
    official_requested = bool(
        (getattr(args, "valid_official", 0) and int(args.valid_official) > 0)
        or getattr(args, "valid_official_ids", None)
    )
    official_valid_path = official_mask_path = None
    official_ids_all = official_fixed_ids = official_fixed_groups = None
    if official_requested:
        official_valid_path = _valid_path(cfg, data_path, "valid_path")
        official_mask_path = _valid_path(cfg, data_path, "valid_mask_path")
        official_ids_all = list_sequences(official_valid_path)
        ids_file = getattr(args, "valid_official_ids", None)
        if ids_file:
            raw_ids = json.loads(Path(ids_file).read_text())
            if not isinstance(raw_ids, list) or not raw_ids:
                raise ValueError("--valid-official-ids debe apuntar a una lista JSON no vacía")
            official_fixed_ids = np.asarray(raw_ids, dtype=np.int64)
            if len(np.unique(official_fixed_ids)) != len(official_fixed_ids):
                raise ValueError("--valid-official-ids contiene seq_ix duplicados")
            positions = {int(seq): i for i, seq in enumerate(official_ids_all)}
            missing = [int(seq) for seq in official_fixed_ids if int(seq) not in positions]
            if missing:
                raise ValueError(f"--valid-official-ids contiene seq_ix ausentes de valid: {missing[:5]}")
            official_fixed_groups = np.asarray([positions[int(seq)] for seq in official_fixed_ids], dtype=np.int64)
    if select_mode == "best_official" and not official_requested:
        raise ValueError("train.select=best_official requiere --valid-official o --valid-official-ids")
    log_rows = []
    best_official_value = -np.inf
    best_official_epoch = None
    best_official_variant = None
    best_official_state = None
    best_official_payload = None
    last_official_raw_payload = None
    last_official_ema_payload = None
    started = time.perf_counter()
    for epoch in range(epochs):
        if extra_sources_enabled:
            epoch_loader.set_epoch(epoch)
        else:
            train_ds.set_epoch(epoch)
        model.train()
        _apply_parameter_freeze(model, freeze_prefixes, init_freeze_epochs, epoch)
        losses = []
        epoch_loss_trace = []
        epoch_block_counts = {
            "blocks_seen": 0, "eligible_blocks": 0, "excluded_blocks": 0, "degenerate_blocks": 0,
            "degenerate_sides": 0, "selected_rows": 0,
        }
        if adapt_enabled:
            adapt_cycler.set_epoch(epoch)
        epoch_train_term_losses = []
        epoch_adapt_term_losses = []
        epoch_teacher_main_losses = []
        epoch_teacher_point_losses = []
        epoch_teacher_feature_losses = []
        epoch_teacher_grad_main = []
        epoch_teacher_grad_feat = []
        epoch_aux_targets_losses = []
        epoch_aux_future_losses = []
        epoch_aux_grad_main = []
        epoch_aux_grad_aux = []
        epoch_adapt_zero_mass_chunks = 0
        epoch_adapt_batches = 0
        epoch_optimizer_steps = 0
        epoch_stream_batches: dict[str, int] = {}
        for batch_index, batch_item in enumerate(epoch_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            if extra_sources_enabled:
                batch, stream_spec = batch_item
            else:
                batch, stream_spec = batch_item, train_stream_spec
            stream_name = str(stream_spec.get("name", stream_spec["source"]))
            epoch_stream_batches[stream_name] = epoch_stream_batches.get(stream_name, 0) + 1
            if distill_alpha_final is None:
                distill_alpha_eff = distill_alpha
            else:
                progress = (epoch + (batch_index + 1) / max(1, scheduled_batches)) / max(1, epochs)
                distill_alpha_eff = distill_alpha + (distill_alpha_final - distill_alpha) * min(progress / distill_alpha_ramp, 1.0)
            if adapt_enabled:
                adapt_batch = adapt_cycler.next_batch()

                def prepare_mda_stream(stream_batch, *, source: str, mask_mode: str, q_mode: str):
                    stream_x = _tensor(stream_batch["X"], device, torch.float32)
                    stream_y = _tensor(stream_batch["targets"], device, torch.float32)
                    stream_mask, stream_row_weight = _stream_mask_and_weight(
                        stream_batch,
                        source=source,
                        mask_mode=mask_mode,
                        q_mode=q_mode,
                        loss_steps=loss_steps,
                        q_alpha=q_alpha,
                        device=device,
                        q_floor=q_floor,
                    )
                    stream_teacher = None
                    if distill_enabled and "teacher" in stream_batch:
                        stream_teacher = _tensor(stream_batch["teacher"], device, torch.float32)
                    return stream_x, stream_y, stream_mask, stream_row_weight, stream_teacher

                train_stream = prepare_mda_stream(batch, source="train", mask_mode="need", q_mode="train")
                adapt_stream = prepare_mda_stream(
                    adapt_batch, source=adapt_source, mask_mode=adapt_mask_mode, q_mode=adapt_q_mode
                )
                use_bin_aux = bool(model.has_bin_head and model.bin_head_config["weight"] > 0.0)
                use_model_aux = bool(use_bin_aux or model.has_tail_head or sign_bce_weight > 0.0)
                train_x, train_y, train_mask, train_row_weight, train_teacher = train_stream
                adapt_x, adapt_y, adapt_mask, adapt_row_weight, _ = adapt_stream
                if train_x.shape[1] != adapt_x.shape[1]:
                    raise ValueError("train y adapt deben tener la misma longitud para compartir TBPTT")
                n_chunks = int(np.ceil(train_x.shape[1] / tbptt))
                h_train = bank_train = event_train = y_train = extra_train = warmup_train = taps_train = split_train = None
                h_adapt = bank_adapt = event_adapt = y_adapt = extra_adapt = warmup_adapt = taps_adapt = split_adapt = None
                optimizer.zero_grad(set_to_none=True)
                chunk_train_losses, chunk_adapt_losses = [], []
                for start in range(0, train_x.shape[1], tbptt):
                    stop = min(start + tbptt, train_x.shape[1])

                    def forward_mda_chunk(stream_x, stream_y, stream_mask, stream_row_weight, stream_teacher, h, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, y_prev):
                        result = _forward_training_chunk(
                            model,
                            stream_x,
                            start,
                            stop,
                            h,
                            bank,
                            event_state,
                            extra_state,
                            warmup_state,
                            head_taps_state,
                            head_split_state,
                            return_aux=use_model_aux,
                            y_prev=y_prev,
                        )
                        pred, next_h, next_y, next_bank, next_event, next_extra, next_warmup, next_taps, next_split, bin_logits, gate, sign_logits = _unpack_model_output(
                            model, result, return_aux=use_model_aux, return_sign=True
                        )
                        chunk_mask = stream_mask[:, start:stop]
                        chunk_weight = None if stream_row_weight is None else stream_row_weight[:, start:stop]
                        chunk_loss = _batch_loss(
                            pred,
                            stream_y[:, start:stop],
                            chunk_mask,
                            loss_kind,
                            row_weight=chunk_weight,
                            teacher=None if stream_teacher is None else stream_teacher[:, start:stop],
                            distill_alpha=distill_alpha_eff if stream_teacher is not None else 0.0,
                            distill_weight=distill_weight,
                            target_weight_power=target_weight_power,
                            loss_basis=loss_basis,
                            loss_basis_weights=loss_basis_weights,
                            sequence_loss=sequence_loss,
                            gate=gate,
                            tail_head=model.tail_head_config,
                            tail_reweight=tail_reweight,
                            tail_threshold=tail_threshold,
                            sign_logits=sign_logits,
                            sign_bce_weight=sign_bce_weight,
                            distill_alpha_tail=distill_alpha_tail if stream_teacher is not None else None,
                            pearson_aux=pearson_aux,
                            pearson_aux_state=pearson_aux_state,
                        )
                        if use_bin_aux:
                            chunk_loss = chunk_loss + float(model.bin_head_config["weight"]) * _bin_cross_entropy(
                                bin_logits,
                                stream_y[:, start:stop],
                                chunk_mask,
                                model.bin_edges,
                                row_weight=chunk_weight,
                            )
                        return chunk_loss, next_h, next_y, next_bank, next_event, next_extra, next_warmup, next_taps, next_split, chunk_mask, stream_y[:, start:stop], chunk_weight

                    train_loss, h_train, y_train, bank_train, event_train, extra_train, warmup_train, taps_train, split_train, _, _, _, = forward_mda_chunk(
                        train_x, train_y, train_mask, train_row_weight, train_teacher,
                        h_train, bank_train, event_train, extra_train, warmup_train, taps_train, split_train, y_train,
                    )
                    adapt_loss, h_adapt, y_adapt, bank_adapt, event_adapt, extra_adapt, warmup_adapt, taps_adapt, split_adapt, adapt_chunk_mask, adapt_chunk_y, adapt_chunk_weight = forward_mda_chunk(
                        adapt_x, adapt_y, adapt_mask, adapt_row_weight, None,
                        h_adapt, bank_adapt, event_adapt, extra_adapt, warmup_adapt, taps_adapt, split_adapt, y_adapt,
                    )
                    with torch.no_grad():
                        adapt_mass = torch.clamp(adapt_chunk_y, -2.0, 2.0).abs() * adapt_chunk_mask.float().unsqueeze(-1)
                        if adapt_chunk_weight is not None:
                            adapt_mass = adapt_mass * adapt_chunk_weight.float().unsqueeze(-1)
                        if not bool(adapt_mass.sum() > torch.finfo(torch.float32).eps):
                            epoch_adapt_zero_mass_chunks += 1
                    combined_loss = train_loss + adapt_coefficient * adapt_loss
                    chunk_train_losses.append(float(train_loss.detach().cpu()))
                    chunk_adapt_losses.append(float(adapt_loss.detach().cpu()))
                    epoch_train_term_losses.append(chunk_train_losses[-1])
                    epoch_adapt_term_losses.append(chunk_adapt_losses[-1])
                    if tbptt_update == "chunk":
                        combined_loss.backward()
                        if clip_grad > 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                        optimizer.step()
                        scheduler.step()
                        ema_state.update(model)
                        optimizer.zero_grad(set_to_none=True)
                        epoch_optimizer_steps += 1
                    else:
                        (combined_loss / n_chunks).backward()
                    h_train = h_train.detach()
                    h_adapt = h_adapt.detach()
                    if y_train is not None:
                        y_train = y_train.detach()
                    if y_adapt is not None:
                        y_adapt = y_adapt.detach()
                    if bank_train is not None:
                        bank_train = bank_train.detach()
                    if bank_adapt is not None:
                        bank_adapt = bank_adapt.detach()
                    if event_train is not None:
                        event_train = event_train.detach()
                    if event_adapt is not None:
                        event_adapt = event_adapt.detach()
                    if warmup_train is not None:
                        warmup_train = warmup_train.detach()
                    if warmup_adapt is not None:
                        warmup_adapt = warmup_adapt.detach()
                    if taps_train is not None:
                        taps_train = taps_train.detach()
                    if taps_adapt is not None:
                        taps_adapt = taps_adapt.detach()
                    if split_train is not None:
                        split_train = split_train.detach()
                    if split_adapt is not None:
                        split_adapt = split_adapt.detach()
                    if extra_train is not None:
                        extra_train = tuple(state.detach() for state in extra_train)
                    if extra_adapt is not None:
                        extra_adapt = tuple(state.detach() for state in extra_adapt)
                if tbptt_update != "chunk":
                    if clip_grad > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                    optimizer.step()
                    scheduler.step()
                    ema_state.update(model)
                    epoch_optimizer_steps += 1
                epoch_adapt_batches += 1
                losses.append(float(np.mean(np.asarray(chunk_train_losses) + adapt_coefficient * np.asarray(chunk_adapt_losses))))
                continue
            x = _tensor(batch["X"], device, torch.float32)
            y = _tensor(batch["targets"], device, torch.float32)
            x = _shift_input_features(x, input_shift_k)
            stream_source = str(stream_spec["source"])
            stream_q_mode = str(stream_spec.get("q", "none"))
            mask, row_weight = _stream_mask_and_weight(
                batch,
                source=stream_source,
                mask_mode=str(stream_spec.get("mask", "need")),
                q_mode=stream_q_mode,
                loss_steps=loss_steps,
                q_alpha=q_alpha,
                device=device,
                q_floor=q_floor,
            )
            if input_shift_k > 0:
                mask[:, -input_shift_k:] = False
            q = _tensor(batch["q"], device, torch.float32) if stream_q_mode != "none" else None
            if distill_enabled and "teacher" not in batch:
                raise ValueError(f"distill_alpha/distill_alpha_tail requiere teacher_path para el origen {stream_source}")
            teacher = _tensor(batch["teacher"], device, torch.float32) if distill_enabled else None
            block_coefficient = float(stream_spec.get("loss_coefficient", 1.0))
            aux_target_terms = _aux_target_terms(y, q, aux_targets_spec) if aux_targets_spec is not None else []
            aux_future_labels = aux_future_masks = None
            if aux_future_spec is not None:
                aux_future_labels_np, aux_future_masks_np = future_innovation_labels(
                    batch["X"], aux_future_spec["horizons"], aux_future_stats, "summary16",
                    scales=np.asarray(aux_future_spec["scales"], dtype=np.float32),
                )
                aux_future_labels = _tensor(aux_future_labels_np, device, torch.float32)
                aux_future_masks = _tensor(aux_future_masks_np, device, torch.bool)
            teacher_pred_full = teacher_feat_full = None
            teacher_fold_ids_full = None
            if online_teacher_enabled:
                teacher_pred_full, teacher_feat_full, teacher_fold_ids_full = _dispatch_teacher_batch(
                    online_teachers, x, batch["row_group"], fold_of_row_group, teacher_batch_chunks
                )
                teacher_pred_full, teacher_feat_full = _apply_teacher_control(
                    teacher_pred_full, teacher_feat_full, teacher_control
                )
            use_bin_aux = bool(model.has_bin_head and model.bin_head_config["weight"] > 0.0)
            use_model_aux = bool(use_bin_aux or model.has_tail_head or sign_bce_weight > 0.0)
            use_auxiliary_heads = bool(aux_targets_spec is not None or aux_future_spec is not None)
            need_hidden = bool(use_auxiliary_heads or (online_teacher_enabled and teacher_feature_lambda_effective > 0.0))
            # TBPTT de verdad: el backward se hace TROZO A TROZO. Acumular las pérdidas de los 10 trozos y retropropagar al
            # final retenía el grafo de los 20.000 pasos (memoria de BPTT completo: 5,9 GB con lote 32 → OOM en la RTX 4070).
            # `tbptt_update: chunk` (por omisión) da un paso del optimizador por trozo; `sequence` acumula gradientes y da uno
            # por lote de secuencias.
            h = None
            bank = None
            event_state = None
            extra_state = None
            warmup_state = None
            head_taps_state = None
            head_split_state = None
            y_prev = None
            n_chunks = int(np.ceil(x.shape[1] / tbptt))
            optimizer.zero_grad(set_to_none=True)
            chunk_losses = []
            block_info = {
                "blocks_seen": 0, "eligible_blocks": 0, "excluded_blocks": 0, "degenerate_blocks": 0,
                "degenerate_sides": 0, "selected_rows": 0,
            }
            if loss_kind == "pearson_block":
                loss_value, info = _pearson_block_two_pass(
                    model, x, y, mask, tbptt, loss_mix_lambda=loss_mix_lambda, row_weight=row_weight
                )
                chunk_losses.append(loss_value)
                for key in block_info:
                    block_info[key] += int(info.get(key, 0))
            else:
                full_mass = None
                if sequence_loss == "global_mass_wmse":
                    with torch.no_grad():
                        _, _, w_full = _loss_basis_tensors(
                            y,
                            y,
                            mask,
                            row_weight,
                            target_weight_power,
                            loss_basis,
                            loss_basis_weights,
                        )
                        full_mass = w_full.sum(dim=1)  # (B, 2): sólo etiquetas/pesos de train, nunca entra como feature
                for start in range(0, x.shape[1], tbptt):
                    stop = min(start + tbptt, x.shape[1])
                    result = _forward_training_chunk(
                        model,
                        x,
                        start,
                        stop,
                        h,
                        bank,
                        event_state,
                        extra_state,
                        warmup_state,
                        head_taps_state,
                        head_split_state,
                        return_aux=use_model_aux,
                        return_hidden=need_hidden,
                        y_prev=y_prev,
                    )
                    if need_hidden:
                        pred, h, y_prev, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, bin_logits, gate, sign_logits, student_hidden = _unpack_model_output(
                            model, result, return_aux=use_model_aux, return_hidden=True, return_sign=True
                        )
                    else:
                        pred, h, y_prev, bank, event_state, extra_state, warmup_state, head_taps_state, head_split_state, bin_logits, gate, sign_logits = _unpack_model_output(
                            model, result, return_aux=use_model_aux, return_sign=True
                        )
                        student_hidden = None
                    chunk_mask = mask[:, start:stop]
                    chunk_weight = None if row_weight is None else row_weight[:, start:stop]
                    if online_teacher_enabled:
                        chunk_loss, main_loss, point_loss, feature_loss = _teacher_loss_components(
                            pred,
                            y[:, start:stop],
                            chunk_mask,
                            loss_kind,
                            row_weight=chunk_weight,
                            output_teacher=None if teacher is None else teacher[:, start:stop],
                            distill_alpha=distill_alpha_eff if teacher is not None else 0.0,
                            distill_weight=distill_weight,
                            distill_alpha_tail=distill_alpha_tail if teacher is not None else None,
                            teacher_pred=teacher_pred_full[:, start:stop],
                            teacher_feat=teacher_feat_full[:, start:stop],
                            hidden=student_hidden,
                            feature_proj=feature_proj,
                            teacher_fold_ids=teacher_fold_ids_full,
                            point_alpha=teacher_point_alpha,
                            feature_lambda=teacher_feature_lambda_effective,
                            feature_loss=teacher_feature_loss,
                            target_weight_power=target_weight_power,
                            loss_basis=loss_basis,
                            loss_basis_weights=loss_basis_weights,
                            sequence_loss=sequence_loss,
                            full_mass=full_mass,
                            n_chunks=n_chunks,
                            gate=gate,
                            tail_head=model.tail_head_config,
                            tail_reweight=tail_reweight,
                            tail_threshold=tail_threshold,
                            pearson_aux=pearson_aux,
                            pearson_aux_state=pearson_aux_state,
                        )
                    else:
                        chunk_loss = _batch_loss(
                            pred,
                            y[:, start:stop],
                            chunk_mask,
                            loss_kind,
                            row_weight=chunk_weight,
                            teacher=None if teacher is None else teacher[:, start:stop],
                            distill_alpha=distill_alpha_eff,
                            distill_weight=distill_weight,
                            target_weight_power=target_weight_power,
                            loss_basis=loss_basis,
                            loss_basis_weights=loss_basis_weights,
                            sequence_loss=sequence_loss,
                            full_mass=full_mass,
                            n_chunks=n_chunks,
                            gate=gate,
                            tail_head=model.tail_head_config,
                            tail_reweight=tail_reweight,
                            tail_threshold=tail_threshold,
                            sign_logits=sign_logits,
                            sign_bce_weight=sign_bce_weight,
                            distill_alpha_tail=distill_alpha_tail,
                            pearson_aux=pearson_aux,
                            pearson_aux_state=pearson_aux_state,
                        )
                        main_loss = chunk_loss
                        point_loss = pred.sum() * 0.0
                        feature_loss = pred.sum() * 0.0
                    aux_targets_loss = pred.sum() * 0.0 if aux_targets_spec is None else _aux_targets_loss(
                        model.auxiliary_predictions(student_hidden), aux_target_terms, start, stop, sequence_loss
                    )
                    aux_future_loss = pred.sum() * 0.0 if aux_future_spec is None else _aux_future_loss(
                        model.auxiliary_predictions(student_hidden), aux_future_labels, aux_future_masks,
                        aux_future_spec["horizons"], start, stop, sequence_loss
                    )
                    if aux_targets_spec is not None:
                        epoch_aux_targets_losses.append(float(aux_targets_loss.detach().cpu()))
                    if aux_future_spec is not None:
                        epoch_aux_future_losses.append(float(aux_future_loss.detach().cpu()))
                    if epoch == 0 and use_auxiliary_heads:
                        encoder_parameters = list(model.gru.parameters()) if hasattr(model, "gru") else list(model.parameters())
                        principal_for_ratio = main_loss
                        auxiliary_for_ratio = aux_targets_loss + aux_future_loss
                        epoch_aux_grad_main.append(_gradient_norm(principal_for_ratio, encoder_parameters))
                        epoch_aux_grad_aux.append(_gradient_norm(auxiliary_for_ratio, encoder_parameters))
                    if aux_targets_spec is not None:
                        chunk_loss = chunk_loss + float(aux_targets_spec["weight"]) * aux_targets_loss
                    if aux_future_spec is not None:
                        chunk_loss = chunk_loss + float(aux_future_spec["weight"]) * aux_future_loss
                    if use_bin_aux:
                        chunk_loss = chunk_loss + float(model.bin_head_config["weight"]) * _bin_cross_entropy(
                            bin_logits,
                            y[:, start:stop],
                            chunk_mask,
                            model.bin_edges,
                            row_weight=chunk_weight,
                        )
                    chunk_loss = block_coefficient * chunk_loss
                    epoch_teacher_main_losses.append(float(main_loss.detach().cpu()))
                    epoch_teacher_point_losses.append(float(point_loss.detach().cpu()))
                    epoch_teacher_feature_losses.append(float(feature_loss.detach().cpu()))
                    if online_teacher_enabled and teacher_feature_lambda_effective > 0.0:
                        encoder_parameters = list(model.gru.parameters()) if hasattr(model, "gru") else list(model.parameters())
                        epoch_teacher_grad_main.append(_gradient_norm(main_loss, encoder_parameters))
                        epoch_teacher_grad_feat.append(_gradient_norm(feature_loss, encoder_parameters))
                    if tbptt_update == "chunk":
                        if pcgrad_enabled:
                            target_losses = tuple(
                                block_coefficient
                                * _target_batch_loss(
                                    pred,
                                    y[:, start:stop],
                                    chunk_mask,
                                    loss_kind,
                                    target_index,
                                    row_weight=chunk_weight,
                                    teacher=None if teacher is None else teacher[:, start:stop],
                                    distill_alpha=distill_alpha_eff,
                                    distill_weight=distill_weight,
                                    target_weight_power=target_weight_power,
                                    loss_basis=loss_basis,
                                    loss_basis_weights=loss_basis_weights,
                                    sequence_loss=sequence_loss,
                                    full_mass=full_mass,
                                    n_chunks=n_chunks,
                                    distill_alpha_tail=distill_alpha_tail,
                                    pearson_aux=pearson_aux,
                                    pearson_aux_state=pearson_aux_state,
                                )
                                for target_index in (0, 1)
                            )
                            order = (1, 0) if pcgrad_rng.randrange(2) else (0, 1)
                            _pcgrad_backward(chunk_loss, target_losses, trunk_parameters, order=order)
                        else:
                            chunk_loss.backward()
                        if clip_grad > 0:
                            torch.nn.utils.clip_grad_norm_(trainable_parameters, clip_grad)
                        optimizer.step()
                        scheduler.step()
                        ema_state.update(model)
                        optimizer.zero_grad(set_to_none=True)
                        epoch_optimizer_steps += 1
                    else:
                        (chunk_loss / n_chunks).backward()
                    chunk_losses.append(float(chunk_loss.detach().cpu()))
                    epoch_loss_trace.append(chunk_losses[-1])
                    h = _detach_state(h)
                    if y_prev is not None:
                        y_prev = y_prev.detach()
                    if bank is not None:
                        bank = bank.detach()
                    if event_state is not None:
                        event_state = event_state.detach()
                    if extra_state is not None:
                        extra_state = tuple(state.detach() for state in extra_state)
                    if warmup_state is not None:
                        warmup_state = warmup_state.detach()
                    if head_taps_state is not None:
                        head_taps_state = head_taps_state.detach()
                    if head_split_state is not None:
                        head_split_state = head_split_state.detach()
            if tbptt_update != "chunk":
                if clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_parameters, clip_grad)
                optimizer.step()
                scheduler.step()
                ema_state.update(model)
                epoch_optimizer_steps += 1
            losses.append(float(np.mean(chunk_losses)))
            for key in epoch_block_counts:
                epoch_block_counts[key] += block_info[key]
        _, _, _, _, val_wp = _predict_dataset(model, val_loader, device, tbptt, input_shift_k=input_shift_k) if len(val_ds) else (None, None, None, None, np.nan)

        official_wp = np.nan
        official_wp_ema = np.nan
        official_wp_raw = np.nan
        official_wp_raw_t0 = official_wp_raw_t1 = official_wp_raw_v1 = official_wp_raw_all_rows = np.nan
        official_wp_ema_t0 = official_wp_ema_t1 = official_wp_ema_v1 = official_wp_ema_all_rows = np.nan
        official_pred = official_target = official_mask = official_seq = None
        if official_requested:
            if official_fixed_ids is not None:
                valid_ids = official_fixed_ids
                valid_groups = official_fixed_groups
            else:
                valid_ids = _select_ids(official_ids_all, int(args.valid_official), seed, 107)
                positions = {int(seq): i for i, seq in enumerate(official_ids_all)}
                valid_groups = np.asarray([positions[int(seq)] for seq in valid_ids], dtype=np.int64)
            valid_ds = RowGroupDataset(official_valid_path, valid_groups, mask_path=official_mask_path, seed=seed, shuffle=False)
            valid_loader = DataLoader(valid_ds, batch_size=loader_kw["batch_size"], num_workers=workers, pin_memory=False,
                                      collate_fn=collate_row_groups,
                                      persistent_workers=False)
            official_result = _predict_dataset(
                model,
                valid_loader,
                device,
                tbptt,
                use_official_mask=True,
                return_gate=model.has_tail_head,
                input_shift_k=input_shift_k,
            )
            if model.has_tail_head:
                official_pred, official_target, official_mask, official_seq, official_gate, official_wp = official_result
            else:
                official_pred, official_target, official_mask, official_seq, official_wp = official_result
                official_gate = None
            raw_views = _official_metric_views(official_pred, official_target, official_mask)
            official_wp_raw = float(raw_views["global"]["weighted_pearson"])
            official_wp_raw_t0 = float(raw_views["global"]["t0"])
            official_wp_raw_t1 = float(raw_views["global"]["t1"])
            official_wp_raw_v1 = float(raw_views["v1"])
            official_wp_raw_all_rows = float(raw_views["all_rows"]["weighted_pearson"])
            raw_payload = {
                "pred": official_pred.astype(np.float32),
                "seq_ids": official_seq.astype(np.int64),
                "mask": official_mask.astype(bool),
                "wp": raw_views["wp_by_sequence"].astype(np.float64),
                "global_wp": np.float64(official_wp_raw),
                "global_wp_t0": np.float64(official_wp_raw_t0),
                "global_wp_t1": np.float64(official_wp_raw_t1),
                "global_wp_v1": np.float64(official_wp_raw_v1),
                "global_wp_all_rows": np.float64(official_wp_raw_all_rows),
                "moments": raw_views["moments"].astype(np.float64),
            }
            if official_gate is not None:
                raw_payload["gate"] = official_gate.astype(np.float16)
            raw_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            ema_state.copy_to(model)
            ema_result = _predict_dataset(
                model,
                valid_loader,
                device,
                tbptt,
                use_official_mask=True,
                return_gate=model.has_tail_head,
                input_shift_k=input_shift_k,
            )
            if model.has_tail_head:
                ema_pred, ema_target, ema_mask, ema_seq, ema_gate, official_wp_ema = ema_result
            else:
                ema_pred, ema_target, ema_mask, ema_seq, official_wp_ema = ema_result
                ema_gate = None
            ema_views = _official_metric_views(ema_pred, ema_target, ema_mask)
            official_wp_ema = float(ema_views["global"]["weighted_pearson"])
            official_wp_ema_t0 = float(ema_views["global"]["t0"])
            official_wp_ema_t1 = float(ema_views["global"]["t1"])
            official_wp_ema_v1 = float(ema_views["v1"])
            official_wp_ema_all_rows = float(ema_views["all_rows"]["weighted_pearson"])
            ema_payload = {
                "pred": ema_pred.astype(np.float32),
                "seq_ids": ema_seq.astype(np.int64),
                "mask": ema_mask.astype(bool),
                "wp": ema_views["wp_by_sequence"].astype(np.float64),
                "global_wp": np.float64(official_wp_ema),
                "global_wp_t0": np.float64(official_wp_ema_t0),
                "global_wp_t1": np.float64(official_wp_ema_t1),
                "global_wp_v1": np.float64(official_wp_ema_v1),
                "global_wp_all_rows": np.float64(official_wp_ema_all_rows),
                "moments": ema_views["moments"].astype(np.float64),
            }
            if ema_gate is not None:
                ema_payload["gate"] = ema_gate.astype(np.float16)
            model.load_state_dict(raw_state, strict=True)
            np.savez_compressed(out_dir / f"official_pred_epoch{epoch + 1}.npz", **raw_payload)
            np.savez_compressed(out_dir / f"official_pred_ema_epoch{epoch + 1}.npz", **ema_payload)
            last_official_raw_payload = raw_payload
            last_official_ema_payload = ema_payload
            candidates = [(official_wp_raw, "raw", raw_state, raw_payload), (float(official_wp_ema), "ema", ema_state.clone(), ema_payload)]
            for candidate_value, candidate_variant, candidate_state, candidate_payload in candidates:
                if np.isfinite(candidate_value) and candidate_value > best_official_value:
                    best_official_value = candidate_value
                    best_official_epoch = epoch + 1
                    best_official_variant = candidate_variant
                    best_official_state = candidate_state
                    best_official_payload = candidate_payload
            official_wp = max(official_wp_raw, float(official_wp_ema))
        reported_views = (
            (official_wp_raw_t0, official_wp_raw_t1, official_wp_raw_v1, official_wp_raw_all_rows)
            if official_wp_raw >= official_wp_ema
            else (official_wp_ema_t0, official_wp_ema_t1, official_wp_ema_v1, official_wp_ema_all_rows)
        )
        row = {
            "epoch": epoch + 1,
            "distill_alpha_eff": float(distill_alpha_eff) if distill_alpha_final is not None else None,
            "distill_alpha_tail": None if distill_alpha_tail is None else dict(distill_alpha_tail),
            "pearson_aux": None if pearson_aux is None else dict(pearson_aux),
            "pearson_aux_steps": 0 if pearson_aux_state is None else int(pearson_aux_state.steps),
            "loss": None if not losses else float(np.mean(losses, dtype=np.float64)),
            "loss_first": None if not losses else float(losses[0]),
            "loss_last": None if not losses else float(losses[-1]),
            "loss_decreased_within_epoch": bool(len(losses) >= 2 and losses[-1] < losses[0]),
            "train_loss_mean": None if not epoch_train_term_losses else float(np.mean(epoch_train_term_losses, dtype=np.float64)),
            "train_loss_first": None if not epoch_train_term_losses else float(epoch_train_term_losses[0]),
            "train_loss_last": None if not epoch_train_term_losses else float(epoch_train_term_losses[-1]),
            "train_loss_decreased_within_epoch": bool(
                len(epoch_train_term_losses) >= 2 and epoch_train_term_losses[-1] < epoch_train_term_losses[0]
            ),
            "loss_trace_first": None if not epoch_loss_trace else float(epoch_loss_trace[0]),
            "loss_trace_last": None if not epoch_loss_trace else float(epoch_loss_trace[-1]),
            "loss_trace_decreased": bool(len(epoch_loss_trace) >= 2 and epoch_loss_trace[-1] < epoch_loss_trace[0]),
            "adapt_loss_mean": None if not epoch_adapt_term_losses else float(np.mean(epoch_adapt_term_losses, dtype=np.float64)),
            "adapt_loss_coefficient": adapt_coefficient if adapt_enabled else None,
            "train_batches": int(len(losses)),
            "adapt_batches": int(epoch_adapt_batches),
            "adapt_zero_mass_chunks": int(epoch_adapt_zero_mass_chunks),
            "optimizer_steps": int(epoch_optimizer_steps),
            "stream_batches": epoch_stream_batches,
            "teacher_main_loss": None if not epoch_teacher_main_losses else float(np.mean(epoch_teacher_main_losses, dtype=np.float64)),
            "teacher_point_loss": None if not epoch_teacher_point_losses else float(np.mean(epoch_teacher_point_losses, dtype=np.float64)),
            "teacher_feature_loss": None if not epoch_teacher_feature_losses else float(np.mean(epoch_teacher_feature_losses, dtype=np.float64)),
            "aux_targets_loss": None if not epoch_aux_targets_losses else float(np.mean(epoch_aux_targets_losses, dtype=np.float64)),
            "aux_future_loss": None if not epoch_aux_future_losses else float(np.mean(epoch_aux_future_losses, dtype=np.float64)),
            "aux_grad_main": None if not epoch_aux_grad_main else float(np.sum(epoch_aux_grad_main, dtype=np.float64)),
            "aux_grad_aux": None if not epoch_aux_grad_aux else float(np.sum(epoch_aux_grad_aux, dtype=np.float64)),
            "aux_grad_aux_main_ratio": (
                None if not epoch_aux_grad_main else float(
                    np.sum(epoch_aux_grad_aux, dtype=np.float64)
                    / max(np.sum(epoch_aux_grad_main, dtype=np.float64), 1e-12)
                )
            ),
            "aux_grad_ratio": (
                None if not epoch_aux_grad_main else float(
                    np.sum(epoch_aux_grad_aux, dtype=np.float64)
                    / max(np.sum(epoch_aux_grad_main, dtype=np.float64), 1e-12)
                )
            ),
            "grad_main": None if not epoch_teacher_grad_main else float(np.sum(epoch_teacher_grad_main, dtype=np.float64)),
            "grad_feat": None if not epoch_teacher_grad_feat else float(np.sum(epoch_teacher_grad_feat, dtype=np.float64)),
            "grad_feat_main_ratio": (
                None if not epoch_teacher_grad_main else float(
                    np.sum(epoch_teacher_grad_feat, dtype=np.float64)
                    / max(np.sum(epoch_teacher_grad_main, dtype=np.float64), 1e-12)
                )
            ),
            "val_wp": None if not np.isfinite(val_wp) else float(val_wp),
            "official_wp": None if not np.isfinite(official_wp) else float(official_wp),
            "official_wp_raw": None if not np.isfinite(official_wp_raw) else float(official_wp_raw),
            "official_wp_ema": None if not np.isfinite(official_wp_ema) else float(official_wp_ema),
            "official_wp_t0": None if not np.isfinite(reported_views[0]) else float(reported_views[0]),
            "official_wp_t1": None if not np.isfinite(reported_views[1]) else float(reported_views[1]),
            "official_wp_v1": None if not np.isfinite(reported_views[2]) else float(reported_views[2]),
            "official_wp_all_rows": None if not np.isfinite(reported_views[3]) else float(reported_views[3]),
            "official_wp_raw_t0": None if not np.isfinite(official_wp_raw_t0) else float(official_wp_raw_t0),
            "official_wp_raw_t1": None if not np.isfinite(official_wp_raw_t1) else float(official_wp_raw_t1),
            "official_wp_raw_v1": None if not np.isfinite(official_wp_raw_v1) else float(official_wp_raw_v1),
            "official_wp_raw_all_rows": None if not np.isfinite(official_wp_raw_all_rows) else float(official_wp_raw_all_rows),
            "official_wp_ema_t0": None if not np.isfinite(official_wp_ema_t0) else float(official_wp_ema_t0),
            "official_wp_ema_t1": None if not np.isfinite(official_wp_ema_t1) else float(official_wp_ema_t1),
            "official_wp_ema_v1": None if not np.isfinite(official_wp_ema_v1) else float(official_wp_ema_v1),
            "official_wp_ema_all_rows": None if not np.isfinite(official_wp_ema_all_rows) else float(official_wp_ema_all_rows),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_s": float(time.perf_counter() - started),
        }
        alpha = getattr(model, "output_ema_alpha", None)
        row["alpha"] = None if alpha is None else [float(value) for value in alpha.detach().cpu().tolist()]
        row["output_ema_alpha"] = row["alpha"]
        if loss_kind == "pearson_block":
            row.update({f"pearson_block_{key}": int(value) for key, value in epoch_block_counts.items()})
        log_rows.append(row)
        print(json.dumps(row))

    _apply_parameter_freeze(model, freeze_prefixes, init_freeze_epochs, epochs)
    raw_last_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if select_mode == "best_official":
        if best_official_state is None or best_official_payload is None:
            raise ValueError("best_official no encontró una época oficial elegible")
        selected_state = best_official_state
        selected_epoch = int(best_official_epoch)
        selected_variant = str(best_official_variant)
        selected_official_payload = best_official_payload
        selected_official_wp = float(best_official_value)
    else:
        selected_state = raw_last_state
        selected_epoch = int(epochs)
        selected_variant = "raw"
        selected_official_payload = last_official_raw_payload
        selected_official_wp = (
            None if selected_official_payload is None else float(np.asarray(selected_official_payload["global_wp"]).item())
        )
    model.load_state_dict(selected_state, strict=True)
    if selected_official_payload is not None:
        np.savez_compressed(out_dir / "official_pred.npz", **selected_official_payload)

    config_hash = hashlib.sha256(Path(args.folds).read_bytes()).hexdigest()
    online_teacher_summary = {
        "enabled": online_teacher_enabled,
        "kind": teacher_kind if online_teacher_cfg else None,
        "checkpoint": None if online_teacher_checkpoint is None else str(online_teacher_checkpoint),
        "checkpoints": [str(path) for path in online_teacher_checkpoints] if online_teacher_enabled else [],
        "folds": None if online_teacher_folds_path is None else str(online_teacher_folds_path),
        "pca": None if online_teacher_pca is None else str(online_teacher_pca),
        "pcas": [None if path is None else str(path) for path in online_teacher_pcas] if online_teacher_enabled else [],
        "point_alpha": teacher_point_alpha,
        "feature_lambda": raw_feature_lambda,
        "feature_lambda_effective": teacher_feature_lambda_effective,
        "feature_loss": teacher_feature_loss,
        "control": teacher_control,
        "teacher_batch_chunks": teacher_batch_chunks,
        "k": teacher_k,
        "feature_lambda_reference": "main_loss=label_loss+output_distillation",
    }
    checkpoint_extra = {
        "competition": "wnn33",
        "data_path": str(data_path),
        "folds_file": str(args.folds),
        "train_seq_ids": [int(x) for x in train_ids],
        "fold": fold,
        "seed": seed,
        "config": cfg,
        "train_config": cfg,
        "config_path": str(args.config),
        "folds_sha256": config_hash,
        "development": bool(cfg.get("development", False)),
        "selected_epoch": selected_epoch,
        "selected_variant": selected_variant,
        "selection": select_mode,
        "teacher_path": None if teacher_path is None else str(teacher_path),
        "distill_alpha": distill_alpha,
        "distill_alpha_tail": None if distill_alpha_tail is None else dict(distill_alpha_tail),
        "pearson_aux": None if pearson_aux is None else dict(pearson_aux),
        "distill_weight": distill_weight,
        "target_weight_power": target_weight_power,
        "loss_basis": loss_basis,
        "loss_basis_weights": loss_basis_weights,
        "distill_alpha_final": distill_alpha_final,
        "distill_alpha_ramp": distill_alpha_ramp,
        "pcgrad": pcgrad_enabled,
        "teacher_row_groups": teacher_n_groups,
        "teacher": online_teacher_summary,
        "feature_lambda_effective": teacher_feature_lambda_effective,
        "init_checkpoint": None if init_checkpoint is None else str(init_checkpoint),
        "init_loaded_keys": list(init_loaded_keys),
        "init_skipped_keys": list(init_skipped_keys),
        "init_from_pretext": init_from_pretext,
        "init_freeze_epochs": init_freeze_epochs,
        "schedule": schedule,
        "max_batches": max_batches,
        "adaptation": {
            "source": adapt_source,
            "ids": [int(x) for x in adapt_pool_ids],
            "mask": adapt_mask_mode,
            "q": adapt_q_mode,
            "loss_coefficient": adapt_coefficient,
        },
        "extra_sources": extra_sources_summary,
    }
    checkpoint_extra.update(loader_options_c51)
    save_checkpoint(model, out_dir / "model.pt", **checkpoint_extra)
    if len(val_ds):
        P, Y, M, S, _ = _predict_dataset(model, val_loader, device, tbptt, input_shift_k=input_shift_k)
    else:
        P = np.empty((0, 20_000, 2), dtype=np.float32); M = np.empty((0, 20_000), dtype=bool); S = np.empty(0, dtype=np.int64)
    np.savez_compressed(out_dir / "val_pred.npz", pred=P, seq_ids=S, mask=M, fold=np.int64(-1 if fold is None else fold))
    export_cell = str(getattr(args, "export_cell", "native"))
    quantize = str(getattr(args, "quantize", "none"))
    if export_cell not in {"native", "explicit"}:
        raise ValueError("--export-cell debe ser 'native' o 'explicit'")
    if quantize not in {"none", "int8"}:
        raise ValueError("--quantize debe ser 'none' o 'int8'")
    if input_shift_k > 0:
        # E78 es un diagnóstico de techo informacional y no produce un artefacto desplegable.
        export_cell = "none"
        quantize = "none"
    export_metadata = {
        "competition": "wnn33",
        "metric_specification": "global_wp",
        "data_path": data_path,
        "fold": fold,
        "seed": seed,
        "folds_sha256": config_hash,
        "sha256": config_hash,
        "development": bool(cfg.get("development", False)),
        "cell": export_cell,
        "quantization": "none",
        "selected_epoch": selected_epoch,
        "selected_variant": selected_variant,
        "selection": select_mode,
        "ema_bank": json.dumps(model.ema_bank, sort_keys=True) if model.ema_bank is not None else "none",
        "output_ema": json.dumps(model.output_ema, sort_keys=True) if getattr(model, "has_output_ema", False) else "none",
        "bin_head": "retired_from_onnx" if model.has_bin_head else "none",
        # La procedencia completa queda en metrics.json/checkpoint; no serializar la ruta SSL evita que el
        # artefacto desplegable conserve nombres de la cabeza pretexto en su metadata.
        "init_checkpoint": None if init_checkpoint is None or init_from_pretext else str(init_checkpoint),
        "adaptation": json.dumps({
            "enabled": adapt_enabled,
            "source": adapt_source,
            "mask": adapt_mask_mode,
            "q": adapt_q_mode,
            "loss_coefficient": adapt_coefficient,
        }, sort_keys=True),
        "extra_sources": json.dumps(extra_sources_summary, sort_keys=True),
    }
    # En el artefacto desplegable explícito se separa el estado por capa: preserva el contrato stateful y elimina
    # el ``stack`` de estado de salida del camino caliente. La API directa mantiene ``separate_states=False`` para
    # que la comparación nativa/explícita simple siga teniendo dos salidas (prediction, h1).
    if input_shift_k == 0:
        export_onnx(
            model,
            out_dir / "model.onnx",
            export_metadata,
            cell=export_cell,
            separate_states=(export_cell == "explicit"),
        )
        if quantize == "int8":
            quantize_onnx_int8(out_dir / "model.onnx", out_dir / "model_int8.onnx", export_metadata)
    metrics = {
        "competition": "wnn33",
        "val_wp": None if not log_rows or log_rows[-1]["val_wp"] is None else log_rows[-1]["val_wp"],
        "official_wp": selected_official_wp,
        "official_wp_t0": None if selected_official_payload is None else float(np.asarray(selected_official_payload["global_wp_t0"]).item()),
        "official_wp_t1": None if selected_official_payload is None else float(np.asarray(selected_official_payload["global_wp_t1"]).item()),
        "official_wp_v1": None if selected_official_payload is None else float(np.asarray(selected_official_payload["global_wp_v1"]).item()),
        "official_wp_all_rows": None if selected_official_payload is None else float(np.asarray(selected_official_payload["global_wp_all_rows"]).item()),
        "official_wp_raw": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp"]).item()),
        "official_wp_ema": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp"]).item()),
        "official_wp_raw_t0": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_t0"]).item()),
        "official_wp_raw_t1": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_t1"]).item()),
        "official_wp_raw_v1": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_v1"]).item()),
        "official_wp_raw_all_rows": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_all_rows"]).item()),
        "official_wp_ema_t0": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_t0"]).item()),
        "official_wp_ema_t1": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_t1"]).item()),
        "official_wp_ema_v1": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_v1"]).item()),
        "official_wp_ema_all_rows": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_all_rows"]).item()),
        "official_wp_raw_last": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp"]).item()),
        "official_wp_ema_last": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp"]).item()),
        "official_wp_raw_t0_last": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_t0"]).item()),
        "official_wp_raw_t1_last": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_t1"]).item()),
        "official_wp_raw_v1_last": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_v1"]).item()),
        "official_wp_raw_all_rows_last": None if last_official_raw_payload is None else float(np.asarray(last_official_raw_payload["global_wp_all_rows"]).item()),
        "official_wp_ema_t0_last": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_t0"]).item()),
        "official_wp_ema_t1_last": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_t1"]).item()),
        "official_wp_ema_v1_last": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_v1"]).item()),
        "official_wp_ema_all_rows_last": None if last_official_ema_payload is None else float(np.asarray(last_official_ema_payload["global_wp_all_rows"]).item()),
        "metric_specification": "global_wp",
        "epochs": epochs,
        "schedule_epochs": schedule_epochs,
        "train_seq_ids": [int(x) for x in train_ids],
        "val_seq_ids": [int(x) for x in val_ids],
        "fold": fold,
        "seed": seed,
        "config": cfg,
        "data_path": str(data_path),
        "folds_file": str(args.folds),
        "folds_sha256": config_hash,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "elapsed_s": float(time.perf_counter() - started),
        "export_cell": export_cell,
        "quantization": quantize,
        "ema_decay": ema_decay,
        "selection": select_mode,
        "selected_epoch": selected_epoch,
        "selected_variant": selected_variant,
        "model_config": model.config,
        "output_ema_alpha": None if getattr(model, "output_ema_alpha", None) is None else [
            float(value) for value in model.output_ema_alpha.detach().cpu().tolist()
        ],
        "q_path": None if q_path is None else str(q_path),
        "q_alpha": q_alpha,
        "q_floor": q_floor,
        "target_weight_power": target_weight_power,
        "loss_basis": loss_basis,
        "loss_basis_weights": loss_basis_weights,
        "schedule": schedule,
        "max_batches": max_batches,
        "input_shift_k": input_shift_k,
        "init_checkpoint": None if init_checkpoint is None else str(init_checkpoint),
        "init_checkpoint_sha256": None if init_checkpoint is None else hashlib.sha256(init_checkpoint.read_bytes()).hexdigest(),
        "init_loaded_keys": list(init_loaded_keys),
        "init_skipped_keys": list(init_skipped_keys),
        "init_from_pretext": init_from_pretext,
        "init_freeze_epochs": init_freeze_epochs,
        "teacher_path": None if teacher_path is None else str(teacher_path),
        "distill_alpha": distill_alpha,
        "distill_alpha_tail": None if distill_alpha_tail is None else dict(distill_alpha_tail),
        "pearson_aux": None if pearson_aux is None else dict(pearson_aux),
        "auxiliary": aux_provenance,
        "teacher_row_groups": teacher_n_groups,
        "teacher": online_teacher_summary,
        "feature_lambda_effective": teacher_feature_lambda_effective,
        "teacher_epoch_terms": [
            {
                "epoch": int(row["epoch"]),
                "main_loss": row.get("teacher_main_loss"),
                "point_loss": row.get("teacher_point_loss"),
                "feature_loss": row.get("teacher_feature_loss"),
                "grad_main": row.get("grad_main"),
                "grad_feat": row.get("grad_feat"),
                "grad_feat_main_ratio": row.get("grad_feat_main_ratio"),
            }
            for row in log_rows
        ],
        "auxiliary": aux_provenance,
        "auxiliary_epoch_terms": [
            {
                "epoch": int(row["epoch"]),
                "aux_targets_loss": row.get("aux_targets_loss"),
                "aux_future_loss": row.get("aux_future_loss"),
                "aux_grad_main": row.get("aux_grad_main"),
                "aux_grad_aux": row.get("aux_grad_aux"),
                "aux_grad_aux_main_ratio": row.get("aux_grad_aux_main_ratio"),
                "aux_grad_ratio": row.get("aux_grad_ratio"),
            }
            for row in log_rows
        ],
        "official_seq_ids": None if not official_requested else [int(x) for x in (official_fixed_ids if official_fixed_ids is not None else valid_ids)],
        "adaptation": {
            "enabled": adapt_enabled,
            "source": adapt_source,
            "ids_spec": adapt_ids_spec,
            "ids": [int(x) for x in adapt_pool_ids],
            "excluded_ids": [int(x) for x in adapt_excluded_ids],
            "n_eligible": int(len(adapt_pool_ids)),
            "n_excluded": int(len(adapt_excluded_ids)),
            "batch_size": adapt_batch_size if adapt_enabled else None,
            "loss_coefficient": adapt_coefficient if adapt_enabled else None,
            "mask": adapt_mask_mode,
            "q": adapt_q_mode,
            "q_path": None if adapt_q_path is None else str(adapt_q_path),
            "valid_path": None if adapt_valid_path is None else str(adapt_valid_path),
            "valid_mask_path": None if adapt_valid_mask_path is None else str(adapt_valid_mask_path),
            "zero_mass_chunks": int(sum(int(row.get("adapt_zero_mass_chunks", 0)) for row in log_rows)),
            "epoch_terms": [
                {
                    "epoch": int(row["epoch"]),
                    "train_loss_mean": row.get("train_loss_mean"),
                    "adapt_loss_mean": row.get("adapt_loss_mean"),
                    "adapt_batches": int(row.get("adapt_batches", 0)),
                    "adapt_zero_mass_chunks": int(row.get("adapt_zero_mass_chunks", 0)),
                }
                for row in log_rows
            ],
        },
        "extra_sources": extra_sources_summary,
    }
    metrics.update(loader_options_c51)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (out_dir / "log.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in log_rows))
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Entrenamiento streaming WNN33 con TBPTT y ONNX")
    parser.add_argument("--data", required=True)
    parser.add_argument("--folds", required=True)
    parser.add_argument("--fold", required=True, help="índice de fold o all")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--valid-official", type=int, default=0)
    parser.add_argument("--valid-official-ids", default=None, help="JSON con una lista fija de seq_ix de valid oficial")
    parser.add_argument("--export-cell", choices=["native", "explicit"], default="native")
    parser.add_argument("--quantize", choices=["none", "int8"], default="none")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--init-checkpoint", default=None, help="checkpoint model.pt; carga pesos, pero crea optimizer nuevo")
    parser.add_argument("--max-batches", type=int, default=None, help="máximo de lotes train por época; 0 no hace updates")
    args = parser.parse_args(argv)
    result = train(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
