"""Objetivos y escalas del pretexto causal de innovaciones WNN33.

El módulo no conoce targets de la competencia. Trabaja únicamente con las 112 features públicas y con las
estadísticas congeladas de train.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


SUMMARY16_GROUPS = ((0, 22), (22, 44), (44, 48), (48, 52), (52, 74), (74, 96), (96, 100), (100, 104))
SUMMARY16_ADDITIONAL = (104, 107, 109, 111)
SUMMARY16_DIM = 16
N_FEATURES = 112
SCALE_FLOOR = 1e-3


def load_input_stats(path: str | Path) -> dict[str, np.ndarray]:
    """Carga y valida media/desvío de las 112 features de train."""
    raw = json.loads(Path(path).read_text())
    try:
        center = np.asarray(raw["mean"], dtype=np.float64)
        std = np.asarray(raw["std"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"estadísticas de pretexto incompletas: {path}") from exc
    if center.shape != (N_FEATURES,) or std.shape != (N_FEATURES,):
        raise ValueError("las estadísticas de pretexto deben tener 112 valores de mean y std")
    if not np.isfinite(center).all() or not np.isfinite(std).all() or (std < 0.0).any():
        raise ValueError("las estadísticas de pretexto deben ser finitas y std no negativo")
    return {"mean": center, "std": std}


def _stats_arrays(stats: Mapping[str, object] | str | Path) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(stats, (str, Path)):
        loaded = load_input_stats(stats)
    else:
        try:
            center = np.asarray(stats["mean"], dtype=np.float64)
            std = np.asarray(stats["std"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("stats debe contener mean y std") from exc
        loaded = {"mean": center, "std": std}
    if loaded["mean"].shape != (N_FEATURES,) or loaded["std"].shape != (N_FEATURES,):
        raise ValueError("stats debe contener exactamente 112 features")
    return loaded["mean"], np.maximum(loaded["std"], SCALE_FLOOR)


def standardize_features(features: np.ndarray, stats: Mapping[str, object] | str | Path) -> np.ndarray:
    """Devuelve ``z=(x-mean)/max(std, 1e-3)`` sin tocar targets."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim < 2 or values.shape[-1] != N_FEATURES:
        raise ValueError("features debe terminar en 112")
    center, scale = _stats_arrays(stats)
    z = (values - center) / scale
    if not np.isfinite(z).all():
        raise ValueError("features producen z no finito")
    return z


def summary16(z: np.ndarray) -> np.ndarray:
    """Resume z con los 8 grupos del libro, a0/a3/a5/a7 y 4 actividades."""
    values = np.asarray(z)
    if values.ndim < 2 or values.shape[-1] != N_FEATURES:
        raise ValueError("z debe terminar en 112")
    means = [values[..., start:stop].mean(axis=-1) for start, stop in SUMMARY16_GROUPS]
    additional = values[..., list(SUMMARY16_ADDITIONAL)]
    activities = np.stack(
        (
            np.concatenate((values[..., 0:11], values[..., 22:33]), axis=-1).astype(np.float64).mean(axis=-1),
            np.concatenate((values[..., 11:22], values[..., 33:44]), axis=-1).astype(np.float64).mean(axis=-1),
            np.concatenate((values[..., 52:63], values[..., 74:85]), axis=-1).astype(np.float64).mean(axis=-1),
            np.concatenate((values[..., 63:74], values[..., 85:96]), axis=-1).astype(np.float64).mean(axis=-1),
        ),
        axis=-1,
    )
    return np.concatenate((*[value[..., None] for value in means], additional, activities), axis=-1)


def representation(features: np.ndarray, stats: Mapping[str, object] | str | Path, groups: str) -> np.ndarray:
    """Construye la representación z completa o ``summary16``."""
    groups = str(groups).lower()
    if groups not in {"all", "summary16"}:
        raise ValueError("pretext.groups debe ser 'all' o 'summary16'")
    z = standardize_features(features, stats)
    return z if groups == "all" else summary16(z)


def _validate_horizons(horizons: Iterable[int]) -> list[int]:
    values = [int(value) for value in horizons]
    if not values or any(value <= 0 for value in values) or len(set(values)) != len(values):
        raise ValueError("pretext.horizons debe contener enteros positivos sin repetir")
    return values


def future_innovation_deltas(
    features: np.ndarray,
    horizons: Iterable[int],
    stats: Mapping[str, object] | str | Path,
    groups: str = "summary16",
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve deltas crudos y máscara ``t+H<L``.

    La salida tiene forma ``(B, L, n_horizons, D)``. Las posiciones inválidas quedan en NaN a propósito: sólo
    la máscara permite consumirlas, evitando convertir la cola en una etiqueta cero.
    """
    values = np.asarray(features)
    squeeze = values.ndim == 2
    if squeeze:
        values = values[None, ...]
    if values.ndim != 3:
        raise ValueError("features debe tener forma (B, L, 112) o (L, 112)")
    hs = _validate_horizons(horizons)
    rep = representation(values, stats, groups)
    labels = np.full((values.shape[0], values.shape[1], len(hs), rep.shape[-1]), np.nan, dtype=np.float64)
    mask = np.zeros((values.shape[0], values.shape[1], len(hs)), dtype=bool)
    for index, horizon in enumerate(hs):
        if horizon >= values.shape[1]:
            continue
        labels[:, :-horizon, index] = rep[:, horizon:] - rep[:, :-horizon]
        mask[:, :-horizon, index] = True
    if squeeze:
        return labels[0].astype(np.float32), mask[0]
    return labels.astype(np.float32), mask


def future_innovation_labels(
    features: np.ndarray,
    horizons: Iterable[int],
    stats: Mapping[str, object] | str | Path,
    groups: str = "summary16",
    scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construye ``(z[t+H]-z[t])/scale[H,feature]`` y la máscara causal."""
    labels, mask = future_innovation_deltas(features, horizons, stats, groups)
    hs = _validate_horizons(horizons)
    dim = labels.shape[-1]
    if scales is None:
        scale_values = np.ones((len(hs), dim), dtype=np.float64)
    else:
        scale_values = np.asarray(scales, dtype=np.float64)
        if scale_values.shape != (len(hs), dim):
            raise ValueError(f"scales debe tener forma {(len(hs), dim)}")
        if not np.isfinite(scale_values).all() or (scale_values <= 0.0).any():
            raise ValueError("scales debe ser finito y estrictamente positivo")
    result = labels.astype(np.float64, copy=True)
    for index in range(len(hs)):
        valid = mask[..., index]
        current = result[..., index, :]
        np.divide(current, scale_values[index], out=current, where=valid[..., None])
    return result.astype(np.float32), mask


def fit_innovation_scales(
    sequences: Iterable[np.ndarray],
    horizons: Iterable[int],
    stats: Mapping[str, object] | str | Path,
    groups: str = "summary16",
    floor: float = SCALE_FLOOR,
) -> np.ndarray:
    """Ajusta el desvío de cada innovación de forma streaming y aplica un piso finito."""
    hs = _validate_horizons(horizons)
    if not np.isfinite(floor) or float(floor) <= 0.0:
        raise ValueError("floor debe ser positivo y finito")
    sums = None
    squares = None
    counts = np.zeros(len(hs), dtype=np.int64)
    for sequence in sequences:
        values = np.asarray(sequence)
        squeeze = values.ndim == 2
        if squeeze:
            values = values[None, ...]
        if values.ndim != 3:
            raise ValueError("cada secuencia debe tener forma (B, L, 112) o (L, 112)")
        rep = representation(values, stats, groups).astype(np.float64, copy=False)
        if sums is None:
            sums = np.zeros((len(hs), rep.shape[-1]), dtype=np.float64)
            squares = np.zeros_like(sums)
        for index, horizon in enumerate(hs):
            if horizon >= rep.shape[1]:
                continue
            delta = (rep[:, horizon:] - rep[:, :-horizon]).reshape(-1, rep.shape[-1])
            sums[index] += delta.sum(axis=0)
            squares[index] += np.square(delta).sum(axis=0)
            counts[index] += delta.shape[0]
    if sums is None or squares is None or not np.all(counts > 0):
        raise ValueError("no hay suficientes filas para ajustar las escalas de pretexto")
    variance = np.maximum(squares / counts[:, None] - np.square(sums / counts[:, None]), 0.0)
    scales = np.maximum(np.sqrt(variance), float(floor))
    if not np.isfinite(scales).all():
        raise ValueError("el ajuste de escalas produjo valores no finitos")
    return scales.astype(np.float32)


def save_innovation_scales(
    path: str | Path,
    scales: np.ndarray,
    horizons: Iterable[int],
    groups: str,
    row_groups: Iterable[int],
    floor: float = SCALE_FLOOR,
) -> None:
    """Guarda escalas y procedencia suficiente para reproducir las referencias."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        scales=np.asarray(scales, dtype=np.float32),
        horizons=np.asarray(_validate_horizons(horizons), dtype=np.int64),
        groups=np.asarray(str(groups)),
        row_groups=np.asarray(list(row_groups), dtype=np.int64),
        floor=np.asarray(float(floor), dtype=np.float32),
    )


def load_innovation_scales(path: str | Path, horizons: Iterable[int], groups: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Carga escalas y comprueba que no se mezclen horizontes/grupos."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as raw:
        saved_horizons = raw["horizons"].astype(np.int64).tolist()
        saved_groups = str(raw["groups"].item() if raw["groups"].ndim == 0 else raw["groups"])
        scales = np.asarray(raw["scales"], dtype=np.float32)
        row_groups = np.asarray(raw["row_groups"], dtype=np.int64)
    expected = _validate_horizons(horizons)
    if saved_horizons != expected or saved_groups != str(groups):
        raise ValueError("las escalas de pretexto no coinciden con horizons/groups")
    if scales.shape != (len(expected), int(dim)) or not np.isfinite(scales).all() or (scales <= 0.0).any():
        raise ValueError("el archivo de escalas tiene forma o valores inválidos")
    if row_groups.ndim != 1 or len(row_groups) == 0:
        raise ValueError("el archivo de escalas no declara row groups de ajuste")
    return scales, row_groups
