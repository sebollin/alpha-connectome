"""GRU causal con dos modos numéricamente idénticos: ``forward`` (lote, entrenamiento) y ``step`` (online).

Arquitectura (msrishav + cabezas múltiples de Klishev):
    x_t → Linear(D→d) → LayerNorm → GRU(d, L capas) → [LayerNorm → Linear → GELU → Dropout → Linear(→K)] × H
    salida = promedio de las H cabezas (+ x_t si ``residual``).

Este archivo se copia tal cual dentro del zip de envío como ``gru_model.py`` (no depende del paquete).
"""
from __future__ import annotations

import json
from pathlib import Path

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .interacciones import (
    CausalExtraInputs,
    CrossLagInteractions,
    normalize_cross_lag_config,
    normalize_extra_inputs_config,
)


_INPUT_SCALE_FLOOR = 1e-3
# Fallback reproducible de train: prevalencia medida en 12 row groups de train (3,8 %), nunca en valid/A_dev.
_TAIL_TRAIN_PREVALENCE = 0.038


def _causal_ema_sequence(values: torch.Tensor, initial: torch.Tensor, alpha) -> tuple[torch.Tensor, torch.Tensor]:
    """EMA causal por bloques vectorizados, conservando el gradiente del tramo completo.

    La recurrencia se resuelve con la fórmula cerrada dentro de bloques cortos. Así no hay un bucle Python por
    paso de TBPTT (el bucle exterior tiene como máximo ``ceil(T/64)`` iteraciones) y se evita el overflow de la
    fórmula cerrada sobre los 2.000 pasos completos.
    """
    if values.ndim != 3 or initial.ndim != 2 or values.shape[0] != initial.shape[0] or values.shape[2] != initial.shape[1]:
        raise ValueError("EMA requiere values=(B,T,D) e initial=(B,D)")
    if values.shape[1] == 0:
        return values, initial
    alpha = torch.as_tensor(alpha, dtype=values.dtype, device=values.device)
    if alpha.ndim == 0:
        alpha = alpha.expand(values.shape[2])
    if tuple(alpha.shape) != (values.shape[2],):
        raise ValueError("alpha de EMA debe ser escalar o tener una entrada por dimensión")
    if bool((alpha <= 0).any()) or bool((alpha > 1).any()):
        raise ValueError("alpha de EMA debe estar en (0, 1]")
    decay = 1.0 - alpha
    # 64 mantiene las potencias inversas acotadas incluso para alpha=0.05 y dtype=float32.
    block_size = 64
    outputs = []
    carry = initial
    for start in range(0, values.shape[1], block_size):
        block = values[:, start : start + block_size]
        length = block.shape[1]
        powers = decay.clamp_min(torch.finfo(values.dtype).tiny).pow(
            torch.arange(length, device=values.device, dtype=values.dtype).view(1, length, 1)
        )
        formula = powers * decay.view(1, 1, -1) * carry.unsqueeze(1)
        formula = formula + powers * torch.cumsum(alpha.view(1, 1, -1) * block / powers, dim=1)
        # alpha=1 es un caso válido de output_ema: su resultado exacto es el valor actual.
        next_block = torch.where(alpha.view(1, 1, -1) == 1.0, block, formula)
        outputs.append(next_block)
        carry = next_block[:, -1]
    return torch.cat(outputs, dim=1), carry


def _affine_scan_sequence(
    matrix: torch.Tensor, bias: torch.Tensor, initial: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scan inclusivo paralelo de ``z_t = A_t z_(t-1) + b_t``.

    La composición de transformaciones afines es asociativa. Hillis--Steele reduce un tramo de T pasos a
    ``log2(T)`` rondas de matmuls batched, útil para el EMA de predicción de E77b sin iterar la GRU paso a paso.
    """
    if matrix.ndim != 4 or bias.ndim != 3 or initial.ndim != 2:
        raise ValueError("scan afín requiere matrix=(B,T,K,K), bias=(B,T,K), initial=(B,K)")
    if matrix.shape[:2] != bias.shape[:2] or matrix.shape[2] != matrix.shape[3] or matrix.shape[0] != initial.shape[0] or matrix.shape[2] != initial.shape[1]:
        raise ValueError("dimensiones incompatibles en scan afín")
    if matrix.shape[1] == 0:
        return bias, initial
    prefix_matrix = matrix.clone()
    prefix_bias = bias.clone()
    offset = 1
    while offset < matrix.shape[1]:
        left_matrix = prefix_matrix[:, :-offset]
        left_bias = prefix_bias[:, :-offset]
        right_matrix = prefix_matrix[:, offset:]
        right_bias = prefix_bias[:, offset:]
        combined_matrix = torch.matmul(right_matrix, left_matrix)
        combined_bias = right_bias + torch.matmul(right_matrix, left_bias.unsqueeze(-1)).squeeze(-1)
        next_matrix = prefix_matrix.clone()
        next_bias = prefix_bias.clone()
        next_matrix[:, offset:] = combined_matrix
        next_bias[:, offset:] = combined_bias
        prefix_matrix, prefix_bias = next_matrix, next_bias
        offset <<= 1
    states = prefix_bias + torch.matmul(prefix_matrix, initial.unsqueeze(1).unsqueeze(-1)).squeeze(-1)
    return states, states[:, -1]

_EVENT_FEATURES = 48
_EVENT_GROUPS = ((0, 22), (22, 44), (44, 48), (48, 52), (52, 74), (74, 96), (96, 100), (100, 104))
_EVENT_STATE_DIM = 112 + 16 + 16 + 16 + 8 + 6 + 1
_EVENT_STATE_Z = slice(0, 112)
_EVENT_STATE_SUMMARY = slice(112, 128)
_EVENT_STATE_MEAN = slice(128, 144)
_EVENT_STATE_VAR = slice(144, 160)
_EVENT_STATE_AGE = slice(160, 168)
_EVENT_STATE_VOL = slice(168, 174)
_EVENT_STATE_FIRST = 174


def _normalize_d_model(d_model: int | list[int] | tuple[int, ...], n_layers: int) -> tuple[int | list[int], tuple[int, ...], bool]:
    """Normaliza el ancho recurrente conservando la representación pública solicitada."""
    if isinstance(d_model, (list, tuple)):
        if not d_model:
            raise ValueError("model.d_model como lista no puede estar vacía")
        try:
            widths = tuple(int(value) for value in d_model)
        except (TypeError, ValueError) as exc:
            raise ValueError("model.d_model como lista debe contener enteros") from exc
        if any(value <= 0 for value in widths):
            raise ValueError("model.d_model requiere anchos positivos")
        if int(n_layers) != len(widths):
            raise ValueError("model.n_layers debe coincidir con len(model.d_model)")
        return list(widths), widths, len(set(widths)) > 1
    try:
        width = int(d_model)
    except (TypeError, ValueError) as exc:
        raise ValueError("model.d_model debe ser un entero o una lista de enteros") from exc
    if width <= 0 or int(n_layers) <= 0:
        raise ValueError("model.d_model y model.n_layers deben ser positivos")
    return width, (width,) * int(n_layers), False


def _normalize_rnn(value) -> str:
    """``model.rnn``: ``gru`` (histórico, por defecto) o ``lstm`` (E94, constructor 40)."""
    if value in (None, False, ""):
        return "gru"
    rnn = str(value).lower()
    if rnn not in {"gru", "lstm"}:
        raise ValueError(f"model.rnn debe ser 'gru' o 'lstm', recibido {value!r}")
    return rnn


def _validate_lstm_options(**options) -> None:
    """E94: la LSTM sólo cubre el alumno estándar; las variantes con estado o init especial de la GRU se rechazan."""
    active = sorted(name for name, value in options.items() if value)
    if active:
        raise ValueError(f"model.rnn=lstm no admite todavía: {active}")


def _event_coordinates_spec(value: dict | None, n_features: int) -> dict | None:
    """Resuelve la especificación congelada de ``event_coordinates``.

    La rama usa siempre la media y el desvío de train. Se conserva una copia de las constantes en el checkpoint,
    igual que para ``input_transform``, para que el exportador y el envío no dependan del JSON original.
    """
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("model.event_coordinates debe ser null o un mapa")
    if n_features != 112:
        raise ValueError("model.event_coordinates requiere exactamente 112 features públicos")
    if "center" in value and "scale" in value:
        center = np.asarray(value["center"], dtype=np.float64)
        scale = np.asarray(value["scale"], dtype=np.float64)
        source = value.get("stats")
    else:
        stats_path = value.get("stats", "configs/input_stats_wnn33.json")
        try:
            stats = json.loads(Path(stats_path).read_text())
            center = np.asarray(stats["mean"], dtype=np.float64)
            scale = np.maximum(np.asarray(stats["std"], dtype=np.float64), 1e-3)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"no se pudo leer model.event_coordinates.stats={stats_path}") from exc
        source = str(stats_path)
    if center.shape != (n_features,) or scale.shape != (n_features,):
        raise ValueError("model.event_coordinates requiere 112 constantes center/scale")
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0.0).any():
        raise ValueError("model.event_coordinates produce constantes no finitas o escalas no positivas")
    threshold_z = float(value.get("threshold_z", 1.0))
    if not np.isfinite(threshold_z) or threshold_z <= 0.0:
        raise ValueError("model.event_coordinates.threshold_z debe ser positivo y finito")
    summary_half_life = int(value.get("summary_half_life", 64))
    variance_half_life = int(value.get("variance_half_life", 256))
    vol_half_lives = [int(item) for item in value.get("vol_half_lives", [64, 16, 256])]
    if summary_half_life <= 0 or variance_half_life <= 0 or len(vol_half_lives) != 3 or any(item <= 0 for item in vol_half_lives):
        raise ValueError("model.event_coordinates requiere half-lives positivos y tres half-lives de volatilidad")
    spec = {
        "stats": None if source is None else str(source),
        "center": center.astype(np.float32).tolist(),
        "scale": scale.astype(np.float32).tolist(),
        "threshold_z": threshold_z,
        "summary_half_life": summary_half_life,
        "variance_half_life": variance_half_life,
        "vol_half_lives": vol_half_lives,
        "null_arm": bool(value.get("null_arm", False)),
    }
    return spec


def _event_signed_log1p(value: torch.Tensor) -> torch.Tensor:
    return torch.sign(value) * torch.log1p(torch.abs(value))


def _event_summary(z: torch.Tensor) -> torch.Tensor:
    """Resume un paso ya estandarizado sin interpretar índices como niveles espaciales."""
    means = [z[..., start:stop].mean(dim=-1) for start, stop in _EVENT_GROUPS]
    additional = torch.stack((z[..., 104], z[..., 107], z[..., 109], z[..., 111]), dim=-1)
    activities = torch.stack(
        (
            torch.cat((z[..., 0:11], z[..., 22:33]), dim=-1).abs().mean(dim=-1),
            torch.cat((z[..., 11:22], z[..., 33:44]), dim=-1).abs().mean(dim=-1),
            torch.cat((z[..., 52:63], z[..., 74:85]), dim=-1).abs().mean(dim=-1),
            torch.cat((z[..., 63:74], z[..., 85:96]), dim=-1).abs().mean(dim=-1),
        ),
        dim=-1,
    )
    return torch.cat((*[value.unsqueeze(-1) for value in means], additional, activities), dim=-1)


def _event_step_impl(module, features: torch.Tensor, event_state: torch.Tensor | None):
    """Una transición causal de la rama y su estado empaquetado.

    El estado contiene ``z_prev`` además de los resúmenes: el umbral de evento se define sobre cualquier coordenada
    de cada grupo, por lo que no puede reconstruirse exactamente sólo a partir de medias.
    """
    if not module.has_event_coordinates:
        return features.new_zeros((features.shape[0], _EVENT_FEATURES)), None
    if event_state is None:
        event_state = features.new_zeros((features.shape[0], _EVENT_STATE_DIM))
    if module.event_coordinates["null_arm"]:
        return features.new_zeros((features.shape[0], _EVENT_FEATURES)), features.new_zeros(event_state.shape)

    center = module.event_center.to(dtype=features.dtype, device=features.device)
    scale = module.event_scale.to(dtype=features.dtype, device=features.device)
    z = (features - center) / scale
    z_prev = event_state[:, _EVENT_STATE_Z]
    summary_prev = event_state[:, _EVENT_STATE_SUMMARY]
    mean_prev = event_state[:, _EVENT_STATE_MEAN]
    var_prev = event_state[:, _EVENT_STATE_VAR]
    age_prev = event_state[:, _EVENT_STATE_AGE]
    vol_prev = event_state[:, _EVENT_STATE_VOL].reshape(features.shape[0], 2, 3)
    is_first = event_state[:, _EVENT_STATE_FIRST:_EVENT_STATE_FIRST + 1] < 0.5

    summary = _event_summary(z)
    delta = summary - summary_prev
    compressed_delta = _event_signed_log1p(delta)
    innovation = _event_signed_log1p((summary - mean_prev) / torch.sqrt(var_prev + 0.01))
    residual = summary - mean_prev

    changed = []
    for start, stop in _EVENT_GROUPS:
        changed.append((z[:, start:stop] - z_prev[:, start:stop]).abs().amax(dim=-1) > module.event_threshold_z)
    changed = torch.stack(changed, dim=-1)
    age_next = torch.where(changed, torch.zeros_like(age_prev), torch.clamp(age_prev + 1.0, max=256.0))

    price_proxy = torch.stack((z[:, 0:22].mean(dim=-1), z[:, 52:74].mean(dim=-1)), dim=-1)
    previous_price_proxy = torch.stack((z_prev[:, 0:22].mean(dim=-1), z_prev[:, 52:74].mean(dim=-1)), dim=-1)
    price_delta = price_proxy - previous_price_proxy
    bid_volume = torch.stack((z[:, 22:33].mean(dim=-1), z[:, 74:85].mean(dim=-1)), dim=-1)
    ask_volume = torch.stack((z[:, 33:44].mean(dim=-1), z[:, 85:96].mean(dim=-1)), dim=-1)
    volume_contrast = (bid_volume - ask_volume) / (bid_volume.abs() + ask_volume.abs() + 1.0)

    vol_decay = module.event_vol_decays.to(dtype=features.dtype, device=features.device).reshape(1, 1, 3)
    vol_next = vol_decay * vol_prev + (1.0 - vol_decay) * price_delta.square().unsqueeze(-1)
    interactions = torch.stack(
        (
            price_delta[:, 0] - price_delta[:, 1],
            price_delta[:, 0] * price_delta[:, 1],
            volume_contrast[:, 0] - volume_contrast[:, 1],
            volume_contrast[:, 0] * volume_contrast[:, 1],
            torch.sqrt(vol_next[:, 0, 0] + 1e-4),
            torch.sqrt(vol_next[:, 1, 0] + 1e-4),
            torch.sqrt((vol_next[:, 0, 1] + 1e-4) / (vol_next[:, 0, 2] + 1e-4)),
            torch.sqrt((vol_next[:, 1, 1] + 1e-4) / (vol_next[:, 1, 2] + 1e-4)),
        ),
        dim=-1,
    )
    event_features = torch.cat((compressed_delta, innovation, age_next / 256.0, interactions), dim=-1)

    summary_decay = module.event_summary_decay.to(dtype=features.dtype, device=features.device)
    variance_decay = module.event_variance_decay.to(dtype=features.dtype, device=features.device)
    mean_next = summary_decay * mean_prev + (1.0 - summary_decay) * summary
    winsorized = torch.clamp(residual, min=-5.0, max=5.0)
    var_next = variance_decay * var_prev + (1.0 - variance_decay) * winsorized.square()
    next_state = torch.cat((z, summary, mean_next, var_next, age_next, vol_next.reshape(features.shape[0], 6), torch.ones_like(event_state[:, _EVENT_STATE_FIRST:_EVENT_STATE_FIRST + 1])), dim=-1)

    first_state = torch.cat((z, summary, summary, torch.zeros_like(var_prev), torch.zeros_like(age_prev), torch.zeros_like(vol_prev.reshape(features.shape[0], 6)), torch.ones_like(event_state[:, _EVENT_STATE_FIRST:_EVENT_STATE_FIRST + 1])), dim=-1)
    first_features = features.new_zeros((features.shape[0], _EVENT_FEATURES))
    return torch.where(is_first, first_features, event_features), torch.where(is_first, first_state, next_state)


def _event_sequence_impl(module, features: torch.Tensor, event_state: torch.Tensor | None):
    states = []
    current = event_state
    for step in range(features.shape[1]):
        values, current = _event_step_impl(module, features[:, step], current)
        states.append(values)
    return torch.stack(states, dim=1), current


def _input_transform_spec(value: dict | None, n_features: int) -> dict | None:
    """Resuelve una transformación de inputs y devuelve sus constantes congeladas.

    El camino ``None`` no registra buffers persistentes: así los checkpoints WNN33 anteriores siguen cargando con
    ``strict=True`` y el grafo sin transformación conserva la misma operación de entrada.
    """
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("model.input_transform debe ser null o un mapa")
    kind = str(value.get("kind", "")).lower()
    if kind not in {"standardize", "robust_tanh", "standardize_tanh"}:
        raise ValueError("model.input_transform.kind debe ser 'standardize', 'standardize_tanh' o 'robust_tanh'")

    # Los checkpoints activos llevan las constantes embebidas en model_config. Sólo se lee el JSON cuando se
    # construye el modelo desde YAML, por lo que el artefacto puede reconstruirse sin el archivo de estadísticas.
    if "center" in value and "scale" in value:
        center = np.asarray(value["center"], dtype=np.float64)
        scale = np.asarray(value["scale"], dtype=np.float64)
        source = None if "stats" not in value else str(value["stats"])
    else:
        stats_path = value.get("stats")
        if not stats_path:
            raise ValueError("model.input_transform requiere stats o center/scale embebidos")
        try:
            stats = json.loads(Path(stats_path).read_text())
        except OSError as exc:
            raise ValueError(f"no se pudo leer model.input_transform.stats={stats_path}") from exc
        source = str(stats_path)
        center_key = "median" if kind == "robust_tanh" else "mean"
        try:
            center = np.asarray(stats[center_key], dtype=np.float64)
            std = np.asarray(stats["std"], dtype=np.float64)
            mad = np.asarray(stats["mad"], dtype=np.float64) if kind == "robust_tanh" else None
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"estadísticas incompletas para model.input_transform.stats={stats_path}") from exc
        floor = float(value.get("floor", _INPUT_SCALE_FLOOR))
        if not np.isfinite(floor) or floor <= 0.0:
            raise ValueError("model.input_transform.floor debe ser positivo y finito")
        if kind == "robust_tanh":
            scale = np.maximum.reduce((1.4826 * mad, 0.1 * std, np.full_like(std, floor)))
        else:
            # standardize y standardize_tanh: escala = desvío global (37 columnas del libro tienen MAD = 0).
            scale = np.maximum(std, floor)
    if center.shape != (n_features,) or scale.shape != (n_features,):
        raise ValueError(f"model.input_transform debe tener exactamente {n_features} constantes por vector")
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0.0).any():
        raise ValueError("model.input_transform produce center/scale no finitos o escalas no positivas")
    spec = {
        "kind": kind,
        "center": center.astype(np.float32).tolist(),
        "scale": scale.astype(np.float32).tolist(),
    }
    if source is not None:
        spec["stats"] = source
    if kind in {"robust_tanh", "standardize_tanh"}:
        soft_clip = float(value.get("soft_clip", 3.0 if kind == "robust_tanh" else 6.0))
        if not np.isfinite(soft_clip) or soft_clip <= 0.0:
            raise ValueError("model.input_transform.soft_clip debe ser positivo y finito")
        spec["soft_clip"] = soft_clip
    elif "floor" in value:
        spec["floor"] = float(value["floor"])
    return spec


def _input_embedding_spec(value: dict | None, n_features: int) -> dict | None:
    """Resuelve las constantes congeladas del embedding numérico por columna."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("model.input_embedding debe ser null o un mapa")
    try:
        n_knots = int(value.get("n_knots", value.get("K", 3)))
    except (TypeError, ValueError) as exc:
        raise ValueError("model.input_embedding.n_knots debe ser entero") from exc
    if n_knots <= 0:
        raise ValueError("model.input_embedding.n_knots debe ser positivo")
    if "modal" in value and "knots" in value:
        modal = np.asarray(value["modal"], dtype=np.float64)
        knots = np.asarray(value["knots"], dtype=np.float64)
        source = value.get("stats")
    else:
        stats_path = value.get("stats")
        if not stats_path:
            raise ValueError("model.input_embedding requiere stats o modal/knots embebidos")
        try:
            stats = json.loads(Path(stats_path).read_text())
            modal = np.asarray(stats["modal"], dtype=np.float64)
            knots = np.asarray(stats["knots"], dtype=np.float64)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"no se pudo leer model.input_embedding.stats={stats_path}") from exc
        source = str(stats_path)
    if modal.shape != (n_features,) or knots.shape != (n_features, n_knots):
        raise ValueError(
            f"model.input_embedding requiere modal=({n_features},) y knots=({n_features}, {n_knots})"
        )
    if not np.isfinite(modal).all() or not np.isfinite(knots).all():
        raise ValueError("model.input_embedding produce constantes no finitas")
    spec = {
        "n_knots": n_knots,
        "modal": modal.astype(np.float32).tolist(),
        "knots": knots.astype(np.float32).tolist(),
    }
    if source is not None:
        spec["stats"] = str(source)
    return spec


_BOOK_FEATURE_DIM = 4
_WARMUP_STATE_DIM = 32
_WARMUP_STAT_NAMES = (
    "spread_mean_i0", "spread_sd_i0", "spread_mean_i1", "spread_sd_i1",
    "midrange_delta_sd_lag1", "midrange_delta_sd_lag16", "midrange_zero_frac",
    "trade_volume_mean_i0", "midrange_min_abs_delta_i0",
)


def _book_features_spec(value, n_features: int) -> dict | None:
    """Normaliza E74; las 18 escalas quedan congeladas en el checkpoint."""
    if value is None or value is False:
        return None
    if n_features != 112:
        raise ValueError("model.book_features requiere exactamente 112 features públicos")
    if value is True:
        center = np.zeros(_BOOK_FEATURE_DIM, dtype=np.float64)
        scale = np.ones(_BOOK_FEATURE_DIM, dtype=np.float64)
        source = None
    elif isinstance(value, dict):
        if "center" in value and "scale" in value:
            center = np.asarray(value["center"], dtype=np.float64)
            scale = np.asarray(value["scale"], dtype=np.float64)
            source = value.get("stats")
        else:
            stats_path = value.get("stats")
            if not stats_path:
                raise ValueError("model.book_features requiere stats o center/scale embebidos")
            try:
                stats = json.loads(Path(stats_path).read_text())
                center = np.asarray(stats.get("mean", stats.get("center")), dtype=np.float64)
                scale = np.asarray(stats.get("std", stats.get("scale")), dtype=np.float64)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"no se pudo leer model.book_features.stats={stats_path}") from exc
            source = str(stats_path)
    else:
        raise ValueError("model.book_features debe ser false, true o un mapa")
    if center.shape != (_BOOK_FEATURE_DIM,) or scale.shape != (_BOOK_FEATURE_DIM,):
        raise ValueError(f"model.book_features requiere exactamente {_BOOK_FEATURE_DIM} constantes por vector")
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0.0).any():
        raise ValueError("model.book_features produce center/scale no finitos o escalas no positivas")
    spec = {"center": center.astype(np.float32).tolist(), "scale": scale.astype(np.float32).tolist()}
    if source is not None:
        spec["stats"] = str(source)
    return spec


def _warmup_context_spec(value) -> dict | None:
    """Normaliza E76 y conserva el orden semántico de los acumuladores."""
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("model.warmup_context debe ser false, true o un mapa")
    aliases = {
        "spread_i0_mean": "spread_mean_i0", "spread_i0_sd": "spread_sd_i0",
        "spread_i1_mean": "spread_mean_i1", "spread_i1_sd": "spread_sd_i1",
        "midrange_delta_sd_1": "midrange_delta_sd_lag1",
        "midrange_delta_sd_16": "midrange_delta_sd_lag16",
        "midrange_zero_fraction": "midrange_zero_frac", "trade_volume_mean": "trade_volume_mean_i0",
        "tick_proxy": "midrange_min_abs_delta_i0",
    }
    raw_stats = value.get("stats", list(_WARMUP_STAT_NAMES))
    if not isinstance(raw_stats, list) or not raw_stats:
        raise ValueError("model.warmup_context.stats debe ser una lista no vacía")
    stats = [aliases.get(str(item), str(item)) for item in raw_stats]
    if len(set(stats)) != len(stats) or any(item not in _WARMUP_STAT_NAMES for item in stats):
        raise ValueError(f"model.warmup_context.stats usa nombres desconocidos: {stats}")
    inject = str(value.get("inject", "both")).lower()
    if inject not in {"h0", "film", "both"}:
        raise ValueError("model.warmup_context.inject debe ser h0, film o both")
    return {"stats": stats, "inject": inject}


def _book_features_step(features: torch.Tensor) -> torch.Tensor:
    """E74: fallback barato; calcula max/min sin asumir que el índice sea profundidad.

    El intento con segundos mejores y resúmenes de volumen superó el presupuesto, por eso se conservan
    deliberadamente sólo los dos extremos por instrumento.
    """
    values = []
    for base in (0, 52):
        bid = features[..., base : base + 11]
        ask = features[..., base + 11 : base + 22]
        best_bid, best_ask = bid.amax(dim=-1), ask.amin(dim=-1)
        values.extend((best_bid, best_ask))
    return torch.stack(values, dim=-1)


def _warmup_context_vector(state: torch.Tensor, stats: list[str]) -> torch.Tensor:
    eps = torch.finfo(state.dtype).eps
    d1_n, d16_n = state[:, 5], state[:, 8]
    spread0_sd = torch.sqrt(state[:, 2] / torch.clamp(state[:, 0] - 1.0, min=1.0))
    spread1_sd = torch.sqrt(state[:, 4] / torch.clamp(state[:, 0] - 1.0, min=1.0))
    d1_sd = torch.sqrt(state[:, 7] / torch.clamp(d1_n - 1.0, min=1.0))
    d16_sd = torch.sqrt(state[:, 10] / torch.clamp(d16_n - 1.0, min=1.0))
    table = {
        "spread_mean_i0": state[:, 1], "spread_sd_i0": spread0_sd,
        "spread_mean_i1": state[:, 3], "spread_sd_i1": spread1_sd,
        "midrange_delta_sd_lag1": d1_sd, "midrange_delta_sd_lag16": d16_sd,
        "midrange_zero_frac": state[:, 11] / torch.clamp(d1_n, min=1.0),
        "trade_volume_mean_i0": state[:, 13],
        "midrange_min_abs_delta_i0": state[:, 14],
    }
    # The tiny clamp only protects malformed user tensors; valid warm-up states never use it.
    return torch.stack([table[name] + state[:, 0] * 0.0 + eps * 0.0 for name in stats], dim=-1)


def _warmup_step_impl(module, features: torch.Tensor, warmup_state: torch.Tensor | None):
    if not module.has_warmup_context:
        empty = torch.zeros(features.shape[0], dtype=torch.bool, device=features.device)
        return features.new_zeros((features.shape[0], 0)), None, empty, empty
    if warmup_state is None:
        warmup_state = features.new_zeros((features.shape[0], _WARMUP_STATE_DIM))
    if tuple(warmup_state.shape) != (features.shape[0], _WARMUP_STATE_DIM):
        raise ValueError(f"warmup_context state debe tener forma {(features.shape[0], _WARMUP_STATE_DIM)}")
    count = warmup_state[:, 0]
    active = count >= 99.0
    inject = count == 99.0
    prices = []
    for base in (0, 52):
        bid = features[:, base : base + 11].amax(dim=-1)
        ask = features[:, base + 11 : base + 22].amin(dim=-1)
        prices.append((ask - bid, (ask + bid) * 0.5))
    spread0, mid0 = prices[0]
    spread1, _ = prices[1]
    trade_mean = features[:, 48:52].mean(dim=-1)
    next_state = warmup_state.clone()
    updating = count < 99.0
    next_count = torch.where(count < 99.0, count + 1.0, torch.where(count == 99.0, count + 1.0, count))
    next_state[:, 0] = next_count

    def update_mean_m2(mean_i, m2_i, n_i, value, valid):
        new_n = n_i + valid.to(dtype=value.dtype)
        delta = value - mean_i
        mean_new = mean_i + torch.where(valid, delta / torch.clamp(new_n, min=1.0), torch.zeros_like(delta))
        m2_new = m2_i + torch.where(valid, delta * (value - mean_new), torch.zeros_like(delta))
        return mean_new, m2_new, new_n

    mean, m2, _ = update_mean_m2(next_state[:, 1], next_state[:, 2], count, spread0, updating)
    next_state[:, 1], next_state[:, 2] = mean, m2
    mean, m2, _ = update_mean_m2(next_state[:, 3], next_state[:, 4], count, spread1, updating)
    next_state[:, 3], next_state[:, 4] = mean, m2
    hist = warmup_state[:, 16:32]
    has_prev = count >= 1.0
    delta1 = mid0 - hist[:, 0]
    valid1 = updating & has_prev
    mean, m2, n1 = update_mean_m2(next_state[:, 6], next_state[:, 7], next_state[:, 5], delta1, valid1)
    next_state[:, 5], next_state[:, 6], next_state[:, 7] = n1, mean, m2
    next_state[:, 11] = next_state[:, 11] + (valid1 & (delta1 == 0.0)).to(dtype=features.dtype)
    nonzero = valid1 & (delta1 != 0.0)
    abs_delta = delta1.abs()
    next_state[:, 14] = torch.where(
        nonzero & ((next_state[:, 14] == 0.0) | (abs_delta < next_state[:, 14])), abs_delta, next_state[:, 14]
    )
    delta16 = mid0 - hist[:, 15]
    valid16 = updating & (count >= 16.0)
    mean, m2, n16 = update_mean_m2(next_state[:, 9], next_state[:, 10], next_state[:, 8], delta16, valid16)
    next_state[:, 8], next_state[:, 9], next_state[:, 10] = n16, mean, m2
    trade_mean_value, _, _ = update_mean_m2(next_state[:, 13], torch.zeros_like(next_state[:, 13]), count, trade_mean, updating)
    next_state[:, 12], next_state[:, 13] = torch.where(updating, count + 1.0, next_state[:, 12]), trade_mean_value
    next_state[:, 16:32] = torch.where(
        updating.unsqueeze(1), torch.cat((mid0.unsqueeze(1), hist[:, :15]), dim=1), hist
    )
    context = _warmup_context_vector(warmup_state, module.warmup_context["stats"])
    return torch.where(active.unsqueeze(-1), context, torch.zeros_like(context)), next_state, active, inject


def _warmup_sequence_impl(module, features: torch.Tensor, warmup_state: torch.Tensor | None):
    contexts, active_rows, injections = [], [], []
    current = warmup_state
    for index in range(features.shape[1]):
        context, current, active, inject = _warmup_step_impl(module, features[:, index], current)
        contexts.append(context)
        active_rows.append(active)
        injections.append(inject)
    if not contexts:
        empty = features.new_empty((features.shape[0], 0), dtype=torch.bool)
        return features.new_empty((features.shape[0], 0, module.warmup_context_dim)), current, empty, empty
    return torch.stack(contexts, dim=1), current, torch.stack(active_rows, dim=1), torch.stack(injections, dim=1)


class NumericInputEmbedding(nn.Module):
    """Embedding escalar por columna, inicializado como la identidad."""

    def __init__(self, spec: dict):
        super().__init__()
        self.n_features = len(spec["modal"])
        self.n_knots = int(spec["n_knots"])
        self.register_buffer("modal", torch.tensor(spec["modal"], dtype=torch.float32), persistent=True)
        self.register_buffer("knots", torch.tensor(spec["knots"], dtype=torch.float32), persistent=True)
        self.a = nn.Parameter(torch.ones(self.n_features, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(self.n_features, dtype=torch.float32))
        self.d = nn.Parameter(torch.zeros((self.n_features, self.n_knots), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        modal = self.modal.to(dtype=x.dtype, device=x.device)
        knots = self.knots.to(dtype=x.dtype, device=x.device)
        present = (x != modal).to(dtype=x.dtype)
        magnitude = torch.relu(x.unsqueeze(-1) - knots)
        return x * self.a.to(dtype=x.dtype, device=x.device) + present * self.b.to(
            dtype=x.dtype, device=x.device
        ) + (magnitude * self.d.to(dtype=x.dtype, device=x.device)).sum(dim=-1)


class FactorizedOutputHead(nn.Module):
    """Cabeza signo × magnitud con una única proyección cuantizable.

    Para cada target produce ``(pi, mu_plus, mu_minus)``. La transformación no
    tiene estado y sólo usa Linear, sigmoid y softplus, por lo que queda en el
    grafo explícito y ``quantize_dynamic`` puede cuantizar su proyección.
    """

    def __init__(self, input_dim: int, n_outputs: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_outputs = int(n_outputs)
        self.projection = nn.Linear(self.input_dim, 3 * self.n_outputs)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.projection(x).reshape(*x.shape[:-1], self.n_outputs, 3)
        sign_logits = raw[..., 0]
        positive = F.softplus(raw[..., 1])
        negative = F.softplus(raw[..., 2])
        probability = torch.sigmoid(sign_logits)
        return probability * positive - torch.sigmoid(-sign_logits) * negative, sign_logits

    @property
    def parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))


class CausalGRUForecaster(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int = 256,
        n_layers: int = 2,
        dropout: float = 0.0,
        n_heads: int = 1,
        residual: bool = False,
        n_outputs: int | None = None,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.n_outputs = int(n_outputs or n_features)
        self.d_model, self.n_layers, self.dropout = int(d_model), int(n_layers), float(dropout)
        self.n_heads, self.residual = int(n_heads), bool(residual)
        if self.residual and self.n_outputs != self.n_features:
            raise ValueError("residual=True requiere n_outputs == n_features")

        self.in_proj = nn.Linear(self.n_features, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.gru = nn.GRU(
            self.d_model,
            self.d_model,
            num_layers=self.n_layers,
            batch_first=True,
            dropout=self.dropout if self.n_layers > 1 else 0.0,
        )
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.d_model),
                    nn.Linear(self.d_model, self.d_model),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.d_model, self.n_outputs),
                )
                for _ in range(self.n_heads)
            ]
        )

    @property
    def config(self) -> dict:
        return dict(
            n_features=self.n_features,
            d_model=self.d_model,
            n_layers=self.n_layers,
            dropout=self.dropout,
            n_heads=self.n_heads,
            residual=self.residual,
            n_outputs=self.n_outputs,
        )

    def _heads(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Salida de cada cabeza: (H, ..., K). Con ``residual`` cada cabeza predice ``x + delta``."""
        y = torch.stack([head(h) for head in self.heads], dim=0)
        return x.unsqueeze(0) + y if self.residual else y

    def _head(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self._heads(h, x).mean(dim=0)

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None, return_heads: bool = False):
        """``x``: (B, T, D) → predicciones (B, T, K) y estado (L, B, d).

        Con ``return_heads=True`` devuelve (H, B, T, K): una predicción por cabeza, para entrenar cada cabeza con su
        propia pérdida (la media de las cabezas es lo que ``step`` produce en inferencia).
        """
        z = self.in_norm(self.in_proj(x))
        out, h = self.gru(z, h0)
        if return_heads:
            return self._heads(out, x), h
        return self._head(out, x), h

    def step(self, x: torch.Tensor, h: torch.Tensor | None = None):
        """``x``: (B, D) → predicción (B, K) y nuevo estado. Un paso de la misma recurrencia."""
        z = self.in_norm(self.in_proj(x)).unsqueeze(1)
        out, h = self.gru(z, h)
        return self._head(out[:, 0], x), h


class WNN33GRUForecaster(nn.Module):
    """GRU WNN33 compacta: entrada directa 112 → GRU de ``d_model`` × ``n_layers`` → salida de dos targets.

    Su ``forward`` por trozos y ``step`` implementan la misma recurrencia causal y están diseñados para el contrato
    ONNX de un paso del starter pack. La arquitectura mantiene el presupuesto de bytes de inferencia del baseline.
    """

    def __init__(
        self,
        n_features: int = 112,
        d_model: int = 128,
        n_layers: int = 2,
        n_outputs: int = 2,
        ema_bank: dict | None = None,
        bin_head: dict | None = None,
        input_transform: dict | None = None,
        input_embedding: dict | None = None,
        tail_head: dict | None = None,
        dropout: float = 0.0,
        event_coordinates: dict | None = None,
        cross_lag: dict | None = None,
        aux_targets: dict | None = None,
        aux_future: dict | None = None,
        output_ema: dict | None = None,
        extra_inputs: dict | None = None,
        head_taps: dict | None = None,
        head_split: dict | None = None,
        head: str | None = None,
        book_features: dict | bool | None = None,
        warmup_context: dict | bool | None = None,
        rnn: str | None = None,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.n_layers = int(n_layers)
        self.d_model, self.d_models, self.has_heterogeneous_d_model = _normalize_d_model(d_model, self.n_layers)
        self.hidden_size = self.d_models[-1]
        self.n_outputs = int(n_outputs)
        self.rnn = _normalize_rnn(rnn)
        if self.rnn == "lstm":
            _validate_lstm_options(
                heterogeneous_d_model=self.has_heterogeneous_d_model,
                head_taps=head_taps not in (None, False),
                head_split=head_split not in (None, False),
                warmup_context=warmup_context not in (None, False),
                event_coordinates=event_coordinates not in (None, False),
                cross_lag=cross_lag not in (None, False),
                extra_inputs=extra_inputs not in (None, False),
                book_features=book_features not in (None, False),
            )
        self.head_config = self._normalize_head(head)
        self.head_taps = self._normalize_head_taps(head_taps, self.n_features, self.n_outputs)
        self.head_split = self._normalize_head_split(head_split)
        if self.head_taps is not None and self.head_split is not None:
            raise ValueError("model.head_taps y model.head_split no se pueden combinar")
        if self.head_split is not None and self.head_config is not None:
            raise ValueError("model.head_split requiere la cabeza lineal histórica")
        # Dropout ENTRE capas de la GRU (nn.GRU lo aplica sólo en train y sólo si n_layers > 1); no cambia el grafo exportado.
        self.dropout = float(dropout or 0.0)
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("model.dropout debe estar en [0, 1)")
        self.input_transform = _input_transform_spec(input_transform, self.n_features)
        if self.input_transform is None:
            # No persistentes: los checkpoints WNN33 anteriores siguen cargando con strict=True.
            self.register_buffer("input_center", torch.empty(0), persistent=False)
            self.register_buffer("input_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer(
                "input_center", torch.tensor(self.input_transform["center"], dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "input_scale", torch.tensor(self.input_transform["scale"], dtype=torch.float32), persistent=True
            )
        self.input_embedding_config = _input_embedding_spec(input_embedding, self.n_features)
        self.input_embedding = (
            None if self.input_embedding_config is None else NumericInputEmbedding(self.input_embedding_config)
        )
        self.book_features = _book_features_spec(book_features, self.n_features)
        if self.book_features is None:
            self.register_buffer("book_feature_center", torch.empty(0), persistent=False)
            self.register_buffer("book_feature_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer("book_feature_center", torch.tensor(self.book_features["center"], dtype=torch.float32), persistent=True)
            self.register_buffer("book_feature_scale", torch.tensor(self.book_features["scale"], dtype=torch.float32), persistent=True)
        self.warmup_context = _warmup_context_spec(warmup_context)
        self.warmup_context_dim = 0 if self.warmup_context is None else len(self.warmup_context["stats"])
        self.warmup_h0 = None
        self.warmup_film = None
        self.event_coordinates = _event_coordinates_spec(event_coordinates, self.n_features)
        if self.event_coordinates is None:
            self.register_buffer("event_center", torch.empty(0), persistent=False)
            self.register_buffer("event_scale", torch.empty(0), persistent=False)
            self.register_buffer("event_summary_decay", torch.empty(0), persistent=False)
            self.register_buffer("event_variance_decay", torch.empty(0), persistent=False)
            self.register_buffer("event_vol_decays", torch.empty(0), persistent=False)
        else:
            self.register_buffer("event_center", torch.tensor(self.event_coordinates["center"], dtype=torch.float32), persistent=True)
            self.register_buffer("event_scale", torch.tensor(self.event_coordinates["scale"], dtype=torch.float32), persistent=True)
            self.register_buffer(
                "event_summary_decay",
                torch.tensor(np.exp(-np.log(2.0) / self.event_coordinates["summary_half_life"]), dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "event_variance_decay",
                torch.tensor(np.exp(-np.log(2.0) / self.event_coordinates["variance_half_life"]), dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "event_vol_decays",
                torch.tensor(
                    [np.exp(-np.log(2.0) / half_life) for half_life in self.event_coordinates["vol_half_lives"]],
                    dtype=torch.float32,
                ),
                persistent=True,
            )
        self.event_threshold_z = 1.0 if self.event_coordinates is None else float(self.event_coordinates["threshold_z"])
        self.cross_lag_config = normalize_cross_lag_config(cross_lag)
        self.cross_lag = None
        self.extra_inputs_config = normalize_extra_inputs_config(extra_inputs, self.n_features)
        self.extra_inputs = None if self.extra_inputs_config is None else CausalExtraInputs(
            n_features=self.n_features, config=self.extra_inputs_config
        )
        self.ema_bank = self._normalize_ema_bank(ema_bank)
        self.output_ema = self._normalize_output_ema(output_ema, self.n_outputs)
        if self.output_ema is None:
            self.output_ema_a = None
        else:
            init_alpha = float(self.output_ema["init_alpha"])
            # 50 se representa como sigmoid(a)=1 en float32 y permite el control
            # de latencia alpha=1 sin introducir una operación especial en el grafo.
            init_logit = 50.0 if init_alpha == 1.0 else math.log(init_alpha / (1.0 - init_alpha))
            n_alpha = self.n_outputs if self.output_ema["per_target"] else 1
            self.output_ema_a = nn.Parameter(torch.full((n_alpha,), init_logit, dtype=torch.float32))
        self.bin_head_config = self._normalize_bin_head(bin_head)
        self.tail_head_config = self._normalize_tail_head(tail_head)
        self.bank_count = 0 if self.ema_bank is None else len(self.ema_bank["halflives"])
        self.bank_proj = None
        self.bank_dim = 0
        if self.ema_bank is not None:
            self.bank_dim = int(self.ema_bank["proj"] * self.bank_count)
            self.bank_proj = nn.Linear(self.n_features, int(self.ema_bank["proj"]))
            decays = [float(np.exp(-np.log(2.0) / half)) for half in self.ema_bank["halflives"]]
            self.register_buffer("ema_decays", torch.tensor(decays, dtype=torch.float32), persistent=True)
        self.book_dim = 0 if self.book_features is None else _BOOK_FEATURE_DIM
        base_gru_input = self.n_features + self.bank_dim if self.ema_bank and self.ema_bank["where"] == "input" else self.n_features
        self.event_dim = _EVENT_FEATURES if self.event_coordinates is not None else 0
        self.cross_lag_dim = 0 if self.cross_lag_config is None else int(
            self.cross_lag_config["rank"]
            * len(self.cross_lag_config["lags"])
            * (2 if self.cross_lag_config["mode"] == "simetrico" else 1)
        )
        self.extra_inputs_dim = 0 if self.extra_inputs is None else self.extra_inputs.output_dim
        gru_input = base_gru_input + self.book_dim + self.event_dim + self.cross_lag_dim + self.extra_inputs_dim
        extra_dim = self.book_dim + self.event_dim + self.cross_lag_dim + self.extra_inputs_dim
        head_input = self.hidden_size + self.bank_dim if self.ema_bank and self.ema_bank["where"] == "head" else self.hidden_size
        gru_dropout = self.dropout if self.n_layers > 1 else 0.0
        if self.has_heterogeneous_d_model:
            self.gru = nn.ModuleList()
            layer_input = gru_input
            for layer_width in self.d_models:
                self.gru.append(nn.GRU(layer_input, layer_width, num_layers=1, batch_first=True))
                layer_input = layer_width
        elif extra_dim:
            # Consume exactly the same random stream as the 112(+bank) baseline, then append zero columns. This
            # makes the null arm a true initialization control and makes the first real prediction identical.
            rng_after_reference = None
            reference_gru = nn.GRU(
                base_gru_input, self.hidden_size, num_layers=self.n_layers, batch_first=True, dropout=gru_dropout
            )
            rng_after_reference = torch.get_rng_state()
            if self.cross_lag_config is not None:
                self.cross_lag = CrossLagInteractions(n_features=self.n_features, **self.cross_lag_config)
            expanded_gru = nn.GRU(
                gru_input, self.hidden_size, num_layers=self.n_layers, batch_first=True, dropout=gru_dropout
            )
            with torch.no_grad():
                for layer in range(self.n_layers):
                    base_layer_input = base_gru_input if layer == 0 else self.hidden_size
                    getattr(expanded_gru, f"weight_ih_l{layer}")[:, :base_layer_input].copy_(getattr(reference_gru, f"weight_ih_l{layer}"))
                    if layer == 0:
                        getattr(expanded_gru, f"weight_ih_l{layer}")[:, base_layer_input:].zero_()
                    getattr(expanded_gru, f"weight_hh_l{layer}").copy_(getattr(reference_gru, f"weight_hh_l{layer}"))
                    getattr(expanded_gru, f"bias_ih_l{layer}").copy_(getattr(reference_gru, f"bias_ih_l{layer}"))
                    getattr(expanded_gru, f"bias_hh_l{layer}").copy_(getattr(reference_gru, f"bias_hh_l{layer}"))
            torch.set_rng_state(rng_after_reference)
            self.gru = expanded_gru
        elif self.rnn == "lstm":
            # E94: el atributo conserva el nombre ``gru`` para que freeze (``gru.*``), grupos de parámetros y
            # checkpoints sigan la misma convención. El estado transportado es ``cat(h, c)`` (ver _run_gru_sequence).
            self.gru = nn.LSTM(
                gru_input, self.hidden_size, num_layers=self.n_layers, batch_first=True, dropout=gru_dropout
            )
        else:
            self.gru = nn.GRU(
                gru_input, self.hidden_size, num_layers=self.n_layers, batch_first=True, dropout=gru_dropout
            )
        if self.has_warmup_context:
            rng_after_gru = torch.get_rng_state()
            self.warmup_h0 = nn.Sequential(
                nn.Linear(self.warmup_context_dim, 32), nn.Tanh(), nn.Linear(32, sum(self.d_models))
            )
            self.warmup_film = nn.Sequential(
                nn.Linear(self.warmup_context_dim, 32), nn.Tanh(), nn.Linear(32, 2 * gru_input)
            )
            nn.init.zeros_(self.warmup_h0[-1].weight)
            nn.init.zeros_(self.warmup_h0[-1].bias)
            nn.init.zeros_(self.warmup_film[-1].weight)
            nn.init.zeros_(self.warmup_film[-1].bias)
            torch.set_rng_state(rng_after_gru)
        self.head_taps_dim = 0 if self.head_taps is None else len(self.head_taps["lags"]) * len(self.head_taps["columns"])
        self.head_taps_state_dim = 0 if self.head_taps is None else int(
            max(self.head_taps["lags"]) * len(self.head_taps["columns"]) + self.n_outputs
        )
        full_head_input = head_input + self.head_taps_dim + (self.n_outputs if self.head_taps is not None else 0)
        self.head_d = None
        self.head_s = None
        if self.head_split is not None:
            # Se consume primero la misma Linear histórica. Sus pesos son la referencia exacta para S/D.
            reference_head = nn.Linear(full_head_input, self.n_outputs)
            self.head_d = nn.Linear(full_head_input, 1)
            self.head_s = nn.Linear(full_head_input + self.hidden_size, 1)
            with torch.no_grad():
                self.head_d.weight.copy_(reference_head.weight[0:1] - reference_head.weight[1:2])
                self.head_d.bias.copy_(reference_head.bias[0:1] - reference_head.bias[1:2])
                self.head_s.weight.zero_()
                self.head_s.weight[:, :full_head_input].copy_(reference_head.weight[0:1] + reference_head.weight[1:2])
                self.head_s.bias.copy_(reference_head.bias[0:1] + reference_head.bias[1:2])
            self.head = None
        elif self.head_taps is not None:
            # La parte histórica se copia y los taps nuevos nacen en cero: salida inicial bit a bit idéntica.
            reference_head = nn.Linear(head_input, self.n_outputs)
            self.head = nn.Linear(full_head_input, self.n_outputs)
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.weight[:, :head_input].copy_(reference_head.weight)
                self.head.bias.copy_(reference_head.bias)
        else:
            self.head = (
                FactorizedOutputHead(head_input, self.n_outputs)
                if self.head_config == "factorized"
                else nn.Linear(head_input, self.n_outputs)
            )
        self.tail_z = None
        self.tail_gate = None
        self.tail_residual = None
        if self.tail_head_config is not None:
            tail_hidden = self.tail_head_config["hidden"]
            self.tail_z = nn.Linear(self.hidden_size, tail_hidden)
            self.tail_gate = nn.Linear(tail_hidden, 1)
            self.tail_residual = nn.Linear(tail_hidden, self.n_outputs)
            nn.init.zeros_(self.tail_residual.weight)
            nn.init.zeros_(self.tail_residual.bias)
            gate_init = self.tail_head_config["gate_bias_init"]
            if gate_init == "prevalence":
                p = _TAIL_TRAIN_PREVALENCE
                gate_bias = float(np.log(p / (1.0 - p)))
            else:
                gate_bias = float(gate_init)
            nn.init.constant_(self.tail_gate.bias, gate_bias)
        self.aux_targets_config = self._normalize_aux_targets(aux_targets)
        self.aux_future_config = self._normalize_aux_future(aux_future)
        self.aux_targets_heads = nn.ModuleDict()
        if self.aux_targets_config is not None:
            for shift in self.aux_targets_config["shifts"]:
                key = f"shift_{str(shift).replace('-', 'm')}"
                self.aux_targets_heads[key] = nn.Linear(self.hidden_size, self.n_outputs)
            future_delta = self.aux_targets_config["future_delta"]
            if future_delta is not None:
                self.aux_targets_heads[f"future_delta_{future_delta}"] = nn.Linear(self.hidden_size, self.n_outputs)
        self.aux_future_heads = nn.ModuleDict()
        if self.aux_future_config is not None:
            for horizon in self.aux_future_config["horizons"]:
                self.aux_future_heads[f"horizon_{horizon}"] = nn.Linear(self.hidden_size, 16)
        self.bin_head = None
        if self.bin_head_config is not None:
            self.register_buffer("bin_edges", torch.tensor(self.bin_head_config["edges"], dtype=torch.float32), persistent=True)
            self.bin_head = nn.Linear(head_input, self.n_outputs * (len(self.bin_head_config["edges"]) - 1))

    @staticmethod
    def _normalize_ema_bank(value: dict | None) -> dict | None:
        if value in (None, False):
            return None
        if not isinstance(value, dict):
            raise ValueError("model.ema_bank debe ser un mapa con proj, halflives y where")
        proj = int(value.get("proj", 0))
        halflives = [int(x) for x in value.get("halflives", [])]
        where = str(value.get("where", "input"))
        if proj <= 0 or not halflives or any(x <= 0 for x in halflives):
            raise ValueError("model.ema_bank requiere proj y halflives positivos")
        if where not in {"input", "head"}:
            raise ValueError("model.ema_bank.where debe ser 'input' o 'head'")
        return {"proj": proj, "halflives": halflives, "where": where}

    @staticmethod
    def _normalize_head(value: str | None) -> str | None:
        if value in (None, False):
            return None
        kind = str(value).lower()
        if kind == "linear":
            return None
        if kind != "factorized":
            raise ValueError("model.head debe ser 'factorized' o null")
        return "factorized"

    @staticmethod
    def _normalize_head_taps(value: dict | None, n_features: int, n_outputs: int) -> dict | None:
        if value in (None, False):
            return None
        if not isinstance(value, dict):
            raise ValueError("model.head_taps debe ser un mapa con lags, columns y pred_ema")
        unknown = sorted(set(value) - {"lags", "columns", "pred_ema"})
        if unknown:
            raise ValueError(f"model.head_taps tiene claves desconocidas: {unknown}")
        try:
            lags = [int(item) for item in value.get("lags", [])]
            columns = [int(item) for item in value.get("columns", [])]
            pred_ema = float(value.get("pred_ema", 0.05))
        except (TypeError, ValueError) as exc:
            raise ValueError("model.head_taps requiere lags/columns enteros y pred_ema numérico") from exc
        if not lags or any(item <= 0 for item in lags) or len(set(lags)) != len(lags):
            raise ValueError("model.head_taps.lags debe ser una lista de retardos positivos sin repetir")
        if not columns or any(item < 0 or item >= int(n_features) for item in columns) or len(set(columns)) != len(columns):
            raise ValueError("model.head_taps.columns contiene índices inválidos o repetidos")
        if not np.isfinite(pred_ema) or not 0.0 < pred_ema <= 1.0:
            raise ValueError("model.head_taps.pred_ema debe estar en (0, 1]")
        if int(n_outputs) != 2:
            raise ValueError("model.head_taps requiere exactamente 2 targets WNN33")
        return {"lags": lags, "columns": columns, "pred_ema": pred_ema}

    @staticmethod
    def _normalize_head_split(value: dict | None) -> dict | None:
        if value in (None, False):
            return None
        if not isinstance(value, dict):
            raise ValueError("model.head_split debe ser un mapa con tau")
        unknown = sorted(set(value) - {"tau"})
        if unknown:
            raise ValueError(f"model.head_split tiene claves desconocidas: {unknown}")
        try:
            tau = int(value.get("tau", 256))
        except (TypeError, ValueError) as exc:
            raise ValueError("model.head_split.tau debe ser entero") from exc
        if tau <= 0:
            raise ValueError("model.head_split.tau debe ser positivo")
        return {"tau": tau}

    @staticmethod
    def _normalize_output_ema(value: dict | None, n_outputs: int) -> dict | None:
        if value in (None, False):
            return None
        if not isinstance(value, dict):
            raise ValueError("model.output_ema debe ser null o un mapa con init_alpha y per_target")
        unknown = sorted(set(value) - {"init_alpha", "per_target"})
        if unknown:
            raise ValueError(f"model.output_ema tiene claves desconocidas: {unknown}")
        try:
            init_alpha = float(value.get("init_alpha", 0.7))
        except (TypeError, ValueError) as exc:
            raise ValueError("model.output_ema.init_alpha debe ser numérico") from exc
        per_target = value.get("per_target", True)
        if not isinstance(per_target, (bool, np.bool_)):
            raise ValueError("model.output_ema.per_target debe ser booleano")
        if not np.isfinite(init_alpha) or not 0.0 < init_alpha <= 1.0:
            raise ValueError("model.output_ema.init_alpha debe estar entre 0 (exclusivo) y 1")
        if int(n_outputs) != 2:
            raise ValueError("model.output_ema requiere exactamente 2 targets WNN33")
        return {"init_alpha": init_alpha, "per_target": bool(per_target)}

    @staticmethod
    def _normalize_bin_head(value: dict | None) -> dict | None:
        if value in (None, False):
            return None
        if not isinstance(value, dict):
            raise ValueError("model.bin_head debe ser un mapa con edges y weight")
        edges = value.get("edges", 33)
        if isinstance(edges, str) and edges.lower() == "uniform":
            edges = 33
        if isinstance(edges, (int, np.integer)):
            if int(edges) != 33:
                raise ValueError("model.bin_head usa exactamente 33 bordes fijos")
            edges = np.linspace(-2.0, 2.0, 33, dtype=np.float32).tolist()
        edges = [float(x) for x in edges]
        if len(edges) != 33 or not np.allclose(edges, np.linspace(-2.0, 2.0, 33), atol=1e-7):
            raise ValueError("model.bin_head.edges debe contener 33 bordes uniformes en [-2, 2]")
        weight = float(value.get("weight", 0.0))
        if weight < 0:
            raise ValueError("model.bin_head.weight debe ser no negativo")
        return {"edges": edges, "weight": weight}

    @staticmethod
    def _normalize_tail_head(value: dict | None) -> dict | None:
        if value in (None, False):
            return None
        if not isinstance(value, dict):
            raise ValueError("model.tail_head debe ser un mapa con hidden y pesos")
        hidden = int(value.get("hidden", 32))
        gate_bce_weight = float(value.get("gate_bce_weight", 0.10))
        tail_loss_weight = float(value.get("tail_loss_weight", 0.25))
        tail_threshold = float(value.get("tail_threshold", 2.0))
        gate_bias_init = value.get("gate_bias_init", "prevalence")
        if hidden <= 0:
            raise ValueError("model.tail_head.hidden debe ser positivo")
        if gate_bce_weight < 0.0 or tail_loss_weight < 0.0:
            raise ValueError("los pesos de model.tail_head no pueden ser negativos")
        if not np.isfinite(tail_threshold) or tail_threshold <= 0.0:
            raise ValueError("model.tail_head.tail_threshold debe ser positivo y finito")
        if isinstance(gate_bias_init, str):
            if gate_bias_init != "prevalence":
                raise ValueError("model.tail_head.gate_bias_init debe ser 'prevalence' o un bias numérico")
        else:
            gate_bias_init = float(gate_bias_init)
            if not np.isfinite(gate_bias_init):
                raise ValueError("model.tail_head.gate_bias_init debe ser finito")
        return {
            "hidden": hidden,
            "gate_bce_weight": gate_bce_weight,
            "tail_loss_weight": tail_loss_weight,
            "tail_threshold": tail_threshold,
            "gate_bias_init": gate_bias_init,
        }

    @staticmethod
    def _normalize_aux_targets(value: dict | None) -> dict | None:
        """Normaliza las cabezas C5, exclusivas del entrenamiento."""
        if value is None or value is False:
            return None
        if not isinstance(value, dict):
            raise ValueError("train.aux_targets debe ser null o un mapa")
        allowed = {"shifts", "future_delta", "weight", "loss", "scales"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"aux_targets tiene claves desconocidas: {unknown}")
        raw_shifts = value.get("shifts", [])
        if not isinstance(raw_shifts, list):
            raise ValueError("aux_targets.shifts debe ser una lista")
        shifts = [int(item) for item in raw_shifts]
        if len(set(shifts)) != len(shifts) or any(item >= 0 for item in shifts):
            raise ValueError("aux_targets.shifts debe contener desplazamientos negativos sin repetir")
        future_delta = value.get("future_delta")
        if future_delta is not None:
            future_delta = int(future_delta)
            if future_delta <= 0:
                raise ValueError("aux_targets.future_delta debe ser positivo o null")
        n_terms = len(shifts) + int(future_delta is not None)
        if n_terms == 0:
            raise ValueError("aux_targets debe activar shifts o future_delta")
        weight = float(value.get("weight", 0.1))
        loss = str(value.get("loss", "wmse")).lower()
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError("aux_targets.weight debe ser no negativo y finito")
        if loss != "wmse":
            raise ValueError("aux_targets.loss debe ser 'wmse'")
        raw_scales = value.get("scales")
        if raw_scales is None:
            scales = np.ones((n_terms, 2), dtype=np.float32)
        else:
            scales = np.asarray(raw_scales, dtype=np.float64)
            if scales.shape != (n_terms, 2):
                raise ValueError(f"aux_targets.scales debe tener forma {(n_terms, 2)}")
            if not np.isfinite(scales).all() or (scales <= 0.0).any():
                raise ValueError("aux_targets.scales debe ser finito y positivo")
            scales = scales.astype(np.float32)
        return {
            "shifts": shifts,
            "future_delta": future_delta,
            "weight": weight,
            "loss": loss,
            "scales": scales.tolist(),
        }

    @staticmethod
    def _normalize_aux_future(value: dict | None) -> dict | None:
        """Normaliza las cabezas G1 de innovaciones futuras de ``summary16``."""
        if value is None or value is False:
            return None
        if not isinstance(value, dict):
            raise ValueError("train.aux_future debe ser null o un mapa")
        allowed = {"horizons", "weight", "scales"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"aux_future tiene claves desconocidas: {unknown}")
        raw_horizons = value.get("horizons", [])
        if not isinstance(raw_horizons, list):
            raise ValueError("aux_future.horizons debe ser una lista")
        horizons = [int(item) for item in raw_horizons]
        if not horizons or len(set(horizons)) != len(horizons) or any(item <= 0 for item in horizons):
            raise ValueError("aux_future.horizons debe contener enteros positivos sin repetir")
        weight = float(value.get("weight", 0.1))
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError("aux_future.weight debe ser no negativo y finito")
        raw_scales = value.get("scales")
        if raw_scales is None:
            scales = np.ones((len(horizons), 16), dtype=np.float32)
        else:
            scales = np.asarray(raw_scales, dtype=np.float64)
            if scales.shape != (len(horizons), 16):
                raise ValueError(f"aux_future.scales debe tener forma {(len(horizons), 16)}")
            if not np.isfinite(scales).all() or (scales <= 0.0).any():
                raise ValueError("aux_future.scales debe ser finito y positivo")
            scales = scales.astype(np.float32)
        return {"horizons": horizons, "weight": weight, "scales": scales.tolist()}

    @property
    def has_ema_bank(self) -> bool:
        return self.ema_bank is not None

    @property
    def has_output_ema(self) -> bool:
        return self.output_ema is not None

    @property
    def output_ema_alpha(self) -> torch.Tensor | None:
        if self.output_ema_a is None:
            return None
        alpha = torch.sigmoid(self.output_ema_a)
        return alpha if self.output_ema["per_target"] else alpha.expand(self.n_outputs)

    def _output_ema_state(self, y_prev: torch.Tensor | None, batch: int, reference: torch.Tensor) -> torch.Tensor:
        if not self.has_output_ema:
            raise ValueError("se solicitó y_prev para un modelo sin model.output_ema")
        if y_prev is None:
            return reference.new_zeros((batch, self.n_outputs))
        expected = (batch, self.n_outputs)
        if tuple(y_prev.shape) != expected:
            raise ValueError(f"y_prev debe tener forma {expected}, recibido {tuple(y_prev.shape)}")
        return y_prev

    def _apply_output_ema(self, base: torch.Tensor, y_prev: torch.Tensor | None):
        if not self.has_output_ema:
            return base, None
        previous = self._output_ema_state(y_prev, base.shape[0], base)
        alpha = self.output_ema_alpha.to(dtype=base.dtype, device=base.device)
        values = []
        for index in range(base.shape[1]):
            previous = alpha * base[:, index] + (1.0 - alpha) * previous
            values.append(previous)
        if not values:
            return base, previous
        return torch.stack(values, dim=1), previous

    @property
    def has_event_coordinates(self) -> bool:
        return self.event_coordinates is not None

    @property
    def event_state_dim(self) -> int:
        return _EVENT_STATE_DIM if self.has_event_coordinates else 0

    @property
    def has_cross_lag(self) -> bool:
        return self.cross_lag is not None

    @property
    def cross_lag_state_dim(self) -> int:
        return 0 if self.cross_lag is None else self.cross_lag.state_dim

    def initial_cross_lag_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor | None:
        if self.cross_lag is None:
            return None
        return self.cross_lag.initial_state(batch_size, device=device, dtype=dtype)

    @property
    def has_extra_inputs(self) -> bool:
        return self.extra_inputs is not None

    @property
    def extra_state_shapes(self) -> tuple[tuple[int, ...], ...]:
        return () if self.extra_inputs is None else self.extra_inputs.state_shapes

    def initial_extra_state(self, batch_size: int, *, device=None, dtype=None):
        if self.extra_inputs is None:
            return None
        return self.extra_inputs.initial_state(batch_size, device=device, dtype=dtype)

    @property
    def has_book_features(self) -> bool:
        return self.book_features is not None

    @property
    def has_warmup_context(self) -> bool:
        return self.warmup_context is not None

    @property
    def warmup_state_dim(self) -> int:
        return _WARMUP_STATE_DIM if self.has_warmup_context else 0

    @property
    def has_bin_head(self) -> bool:
        return self.bin_head is not None

    @property
    def has_tail_head(self) -> bool:
        return self.tail_head_config is not None

    @property
    def tail_parameter_count(self) -> int:
        return 0 if self.tail_head_config is None else int(
            sum(p.numel() for module in (self.tail_z, self.tail_gate, self.tail_residual) for p in module.parameters())
        )

    @property
    def tail_bytes_fp32(self) -> int:
        return self.tail_parameter_count * 4

    def _transform_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Aplica las constantes congeladas; con ``null`` devuelve ``x`` sin operaciones."""
        if self.input_transform is None:
            return x
        center = self.input_center.to(dtype=x.dtype, device=x.device)
        scale = self.input_scale.to(dtype=x.dtype, device=x.device)
        normalized = (x - center) / scale
        if self.input_transform["kind"] in {"robust_tanh", "standardize_tanh"}:
            soft_clip = float(self.input_transform["soft_clip"])
            return soft_clip * torch.tanh(normalized / soft_clip)
        return normalized

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_embedding is None:
            return x
        return self.input_embedding(x)

    def _book_step(self, x: torch.Tensor) -> torch.Tensor | None:
        if not self.has_book_features:
            return None
        derived = _book_features_step(x)
        center = self.book_feature_center.to(dtype=x.dtype, device=x.device)
        scale = self.book_feature_scale.to(dtype=x.dtype, device=x.device)
        return (derived - center) / scale

    def _film_sequence(self, values: torch.Tensor, context: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        if not self.has_warmup_context or self.warmup_context["inject"] not in {"film", "both"}:
            return values
        gamma, beta = self.warmup_film(context).chunk(2, dim=-1)
        modulated = values * (1.0 + gamma) + beta
        return torch.where(active.unsqueeze(-1), modulated, values)

    def _h0_with_context(self, h, context: torch.Tensor, inject: torch.Tensor):
        if not self.has_warmup_context or self.warmup_context["inject"] not in {"h0", "both"} or not bool(inject.any()):
            return h
        if h is None:
            h = context.new_zeros((self.n_layers, context.shape[0], self.hidden_size))
        pieces = torch.split(self.warmup_h0(context), self.d_models, dim=-1)
        delta = torch.stack(list(pieces), dim=0)
        mask = inject.to(dtype=delta.dtype).view(1, -1, 1)
        return h + delta * mask

    def _run_gru_context_sequence(self, values, h0, contexts, active, inject):
        if not self.has_warmup_context or self.warmup_context["inject"] not in {"h0", "both"} or not bool(inject.any()):
            return self._run_gru_sequence(values, h0)
        # Training batches start at the same sequence offset. This split keeps the hot path vectorized;
        # the fallback supports a partially consumed batch without changing causal semantics.
        first_by_row = torch.argmax(inject.to(dtype=torch.int64), dim=1)
        same_first = bool(torch.all(first_by_row == first_by_row[0]))
        if bool(inject.any()) and same_first:
            index = int(first_by_row[0].item())
            if not bool(self.warmup_h0(contexts[:, index]).abs().any()):
                return self._run_gru_sequence(values, h0)
            prefix, state = self._run_gru_sequence(values[:, :index], h0) if index else (values[:, :0], h0)
            state = self._h0_with_context(state, contexts[:, index], inject[:, index])
            suffix, state = self._run_gru_sequence(values[:, index:], state)
            return torch.cat((prefix, suffix), dim=1), state
        outputs = []
        state = h0
        for index in range(values.shape[1]):
            state = self._h0_with_context(state, contexts[:, index], inject[:, index]) if inject.ndim == 2 else state
            out, state = self._run_gru_step(values[:, index], state)
            outputs.append(out)
        return torch.cat(outputs, dim=1), state

    @property
    def config(self) -> dict:  # type: ignore[override]
        out = {
            "architecture": "wnn33_direct_gru",
            "n_features": self.n_features,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_outputs": self.n_outputs,
        }
        if self.rnn != "gru":
            # Sólo se escribe para LSTM: la config (y los checkpoints) de la GRU quedan byte a byte iguales.
            out["rnn"] = self.rnn
        if self.dropout > 0.0:
            out["dropout"] = self.dropout
        if self.input_transform is not None:
            out["input_transform"] = dict(self.input_transform)
        if self.input_embedding_config is not None:
            out["input_embedding"] = dict(self.input_embedding_config)
        if self.book_features is not None:
            out["book_features"] = dict(self.book_features)
        if self.warmup_context is not None:
            out["warmup_context"] = dict(self.warmup_context)
        if self.ema_bank is not None:
            out["ema_bank"] = dict(self.ema_bank)
        if self.output_ema is not None:
            out["output_ema"] = dict(self.output_ema)
        if self.bin_head_config is not None:
            out["bin_head"] = dict(self.bin_head_config)
        if self.tail_head_config is not None:
            out["tail_head"] = dict(self.tail_head_config)
        if self.aux_targets_config is not None:
            out["aux_targets"] = dict(self.aux_targets_config)
        if self.aux_future_config is not None:
            out["aux_future"] = dict(self.aux_future_config)
        if self.event_coordinates is not None:
            out["event_coordinates"] = dict(self.event_coordinates)
        if self.cross_lag_config is not None:
            out["cross_lag"] = dict(self.cross_lag_config)
        if self.extra_inputs_config is not None:
            out["extra_inputs"] = dict(self.extra_inputs_config)
        if self.head_taps is not None:
            out["head_taps"] = dict(self.head_taps)
        if self.head_split is not None:
            out["head_split"] = dict(self.head_split)
        if self.head_config is not None:
            out["head"] = self.head_config
        return out

    @property
    def has_factorized_head(self) -> bool:
        return self.head_config == "factorized"

    @property
    def has_head_taps(self) -> bool:
        return self.head_taps is not None

    @property
    def has_head_split(self) -> bool:
        return self.head_split is not None

    @property
    def head_split_state_dim(self) -> int:
        return 0 if self.head_split is None else self.hidden_size

    def initial_head_taps_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor | None:
        if self.head_taps is None:
            return None
        return torch.zeros((int(batch_size), self.head_taps_state_dim), device=device, dtype=dtype or torch.float32)

    def initial_head_split_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor | None:
        if self.head_split is None:
            return None
        return torch.zeros((int(batch_size), self.hidden_size), device=device, dtype=dtype or torch.float32)

    @property
    def head_parameter_count(self) -> int:
        modules = [self.head] if self.head is not None else [self.head_d, self.head_s]
        return int(sum(parameter.numel() for module in modules if module is not None for parameter in module.parameters()))

    @property
    def head_bytes_fp32(self) -> int:
        return self.head_parameter_count * 4

    @torch.no_grad()
    def initialize_factorized_from_linear(self, source_head: nn.Linear) -> None:
        """Inicializa una cabeza nueva para aproximar la salida de una cabeza Linear vieja.

        Se conserva el logit lineal como signo y se fija una magnitud simétrica de
        2; por tanto la salida inicial es ``2*tanh(old/2)``, una aproximación
        acotada y causal de la salida anterior.
        """
        if not self.has_factorized_head or not isinstance(self.head, FactorizedOutputHead):
            raise ValueError("initialize_factorized_from_linear requiere model.head=factorized")
        if not isinstance(source_head, nn.Linear) or source_head.out_features != self.n_outputs:
            raise ValueError("la cabeza fuente debe ser Linear con el mismo número de targets")
        projection = self.head.projection
        projection.weight.zero_()
        projection.bias.zero_()
        inverse_softplus_two = math.log(math.expm1(2.0))
        for target in range(self.n_outputs):
            sign_index = 3 * target
            positive_index = sign_index + 1
            negative_index = sign_index + 2
            projection.weight[sign_index].copy_(source_head.weight[target])
            projection.bias[sign_index].copy_(source_head.bias[target])
            projection.bias[positive_index] = inverse_softplus_two
            projection.bias[negative_index] = inverse_softplus_two

    def auxiliary_predictions(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        """Calcula cabezas C5/G1 desde ``h_t`` sin alterar el contrato causal."""
        result: dict[str, torch.Tensor] = {}
        for name, head in self.aux_targets_heads.items():
            result[f"targets:{name}"] = head(hidden)
        for name, head in self.aux_future_heads.items():
            result[f"future:{name}"] = head(hidden)
        return result

    def _bank_step(self, features: torch.Tensor, bank: torch.Tensor | None):
        if self.ema_bank is None:
            return None
        batch = features.shape[0]
        proj = self.bank_proj(features)
        if bank is None:
            bank = torch.zeros(
                (batch, self.bank_count, self.ema_bank["proj"]), dtype=features.dtype, device=features.device
            )
        next_bank = self.ema_decays.to(dtype=features.dtype, device=features.device).view(1, -1, 1) * bank
        next_bank = next_bank + (1.0 - self.ema_decays.to(dtype=features.dtype, device=features.device)).view(1, -1, 1) * proj.unsqueeze(1)
        return next_bank

    def _bank_sequence(self, features: torch.Tensor, bank: torch.Tensor | None):
        if self.ema_bank is None:
            return None, bank
        states = []
        current = bank
        for step in range(features.shape[1]):
            current = self._bank_step(features[:, step], current)
            states.append(current)
        return torch.stack(states, dim=1), current

    def _context(self, hidden: torch.Tensor, bank: torch.Tensor | None):
        if self.ema_bank is not None and self.ema_bank["where"] == "head":
            if bank is None:
                raise ValueError("el banco EMA no puede ser None en where=head")
            if hidden.ndim == 3:
                bank = bank.reshape(bank.shape[0], bank.shape[1], -1)
            else:
                bank = bank.reshape(bank.shape[0], -1)
            return torch.cat([hidden, bank], dim=-1)
        return hidden

    def _split_head_taps_state(self, state: torch.Tensor | None, batch: int, reference: torch.Tensor):
        if self.head_taps is None:
            return None, None
        if state is None:
            state = self.initial_head_taps_state(batch, device=reference.device, dtype=reference.dtype)
        expected = (batch, self.head_taps_state_dim)
        if tuple(state.shape) != expected:
            raise ValueError(f"head_taps_state debe tener forma {expected}, recibido {tuple(state.shape)}")
        max_lag = max(self.head_taps["lags"])
        n_columns = len(self.head_taps["columns"])
        buffer_dim = max_lag * n_columns
        return state[:, :buffer_dim].reshape(batch, max_lag, n_columns), state[:, buffer_dim:]

    def _head_taps_sequence(self, features: torch.Tensor, state: torch.Tensor | None):
        if self.head_taps is None:
            return None, None, None
        buffer, ema0 = self._split_head_taps_state(state, features.shape[0], features)
        columns = torch.as_tensor(self.head_taps["columns"], device=features.device, dtype=torch.long)
        values = features.index_select(-1, columns)
        max_lag = max(self.head_taps["lags"])
        history = torch.cat((buffer, values), dim=1)
        time = torch.arange(features.shape[1], device=features.device, dtype=torch.long)
        lags = torch.as_tensor(self.head_taps["lags"], device=features.device, dtype=torch.long)
        indices = max_lag + time[:, None] - lags[None, :]
        taps = history[:, indices].reshape(features.shape[0], features.shape[1], -1)
        next_buffer = history[:, -max_lag:]
        return taps, next_buffer.reshape(features.shape[0], -1), ema0

    def _head_taps_step(self, features: torch.Tensor, state: torch.Tensor | None):
        if self.head_taps is None:
            return None, None, None
        buffer, ema0 = self._split_head_taps_state(state, features.shape[0], features)
        columns = torch.as_tensor(self.head_taps["columns"], device=features.device, dtype=torch.long)
        lags = torch.as_tensor(self.head_taps["lags"], device=features.device, dtype=torch.long)
        max_lag = max(self.head_taps["lags"])
        taps = buffer[:, max_lag - lags].reshape(features.shape[0], -1)
        next_buffer = torch.cat((buffer[:, 1:], features.index_select(-1, columns).unsqueeze(1)), dim=1)
        return taps, next_buffer.reshape(features.shape[0], -1), ema0

    def _bin_logits(self, context: torch.Tensor):
        if self.bin_head is None:
            return None
        n_bins = len(self.bin_head_config["edges"]) - 1
        return self.bin_head(context).reshape(*context.shape[:-1], self.n_outputs, n_bins)

    def _head_prediction(
        self, context: torch.Tensor, extra: torch.Tensor | None = None, slow_hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        full_context = context if extra is None else torch.cat((context, extra), dim=-1)
        if self.head_split is not None:
            if slow_hidden is None:
                raise ValueError("head_split requiere la EMA lenta de h")
            difference = self.head_d(full_context)
            sum_value = self.head_s(torch.cat((full_context, slow_hidden), dim=-1))
            return torch.cat(((sum_value + difference) * 0.5, (sum_value - difference) * 0.5), dim=-1), None
        if self.has_factorized_head:
            return self.head(full_context)
        return self.head(full_context), None

    def _tail_prediction(self, hidden: torch.Tensor, base: torch.Tensor):
        if self.tail_head_config is None:
            return base, None
        z = torch.nn.functional.silu(self.tail_z(hidden))
        gate = torch.sigmoid(self.tail_gate(z))
        residual = self.tail_residual(z)
        return base + gate * residual, gate.squeeze(-1)

    def _heterogeneous_states(self, h0, batch: int, reference: torch.Tensor):
        if h0 is None:
            return [None] * self.n_layers
        if not isinstance(h0, (tuple, list)) or len(h0) != self.n_layers:
            raise ValueError("el estado de una GRU heterogénea debe ser una tupla con un tensor por capa")
        states = []
        for layer, (state, width) in enumerate(zip(h0, self.d_models)):
            expected = (batch, width)
            if tuple(state.shape) != expected:
                raise ValueError(f"h0_{layer} debe tener forma {expected}, recibido {tuple(state.shape)}")
            states.append(state)
        return states

    @property
    def is_lstm(self) -> bool:
        return self.rnn == "lstm"

    @property
    def state_widths(self) -> tuple[int, ...]:
        """Ancho del estado transportado por capa: ``d`` en la GRU, ``2d`` (``h`` y ``c`` concatenados) en la LSTM."""
        factor = 2 if self.is_lstm else 1
        return tuple(factor * width for width in self.d_models)

    def initial_hidden(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros((self.n_layers, batch_size, self.state_widths[-1]), device=device, dtype=dtype)

    def _run_lstm_sequence(self, values: torch.Tensor, h0):
        """LSTM nativa con el estado empaquetado ``(L, B, 2d) = cat(h, c)``: un solo tensor que el entrenamiento
        transporta y desacopla igual que el de la GRU y que el ONNX expone con la forma que ya lee ``solution.py``."""
        if h0 is None:
            out, (h, c) = self.gru(values)
        else:
            expected = (self.n_layers, values.shape[0], 2 * self.hidden_size)
            if tuple(h0.shape) != expected:
                raise ValueError(f"el estado LSTM debe tener forma {expected} (h y c concatenados), recibido {tuple(h0.shape)}")
            h_prev, c_prev = h0.split(self.hidden_size, dim=-1)
            out, (h, c) = self.gru(values, (h_prev.contiguous(), c_prev.contiguous()))
        return out, torch.cat((h, c), dim=-1)

    def _run_gru_sequence(self, values: torch.Tensor, h0):
        if self.rnn == "lstm":
            return self._run_lstm_sequence(values, h0)
        if not self.has_heterogeneous_d_model:
            return self.gru(values, h0)
        states = self._heterogeneous_states(h0, values.shape[0], values)
        next_states = []
        current = values
        for layer, module in enumerate(self.gru):
            previous = states[layer]
            output, hidden = module(current) if previous is None else module(current, previous.unsqueeze(0))
            current = output
            next_states.append(hidden[0])
            if layer + 1 < self.n_layers and self.dropout > 0.0:
                current = F.dropout(current, p=self.dropout, training=self.training)
        return current, tuple(next_states)

    def _run_gru_step(self, values: torch.Tensor, h0):
        output, hidden = self._run_gru_sequence(values.unsqueeze(1), h0)
        return output, hidden

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        cross_lag_state0: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
        y_prev: torch.Tensor | None = None,
        extra_state0=None,
        warmup_state0=None,
        head_taps_state0: torch.Tensor | None = None,
        head_split_state0: torch.Tensor | None = None,
    ):
        """``x``: (B, T, 112) → predicción, estados y opcionalmente auxiliares/hidden por paso.

        ``return_hidden`` sólo agrega la secuencia de estados de salida de la GRU
        ``(B, T, d_model)``; no altera ``pred`` ni el estado final transportado.
        """
        # Abreviatura nueva ``forward(x, h0, y_prev)``. En modelos históricos el
        # tercer argumento sigue siendo bank0, por eso sólo se reinterpreta una
        # matriz con exactamente la forma del estado de salida.
        if self.has_output_ema and y_prev is None and bank0 is not None and bank0.ndim == 2:
            if tuple(bank0.shape) == (x.shape[0], self.n_outputs) and event_state0 is None and cross_lag_state0 is None:
                y_prev, bank0 = bank0, None
        if self.has_event_coordinates:
            event_seq, event_state = _event_sequence_impl(self, x, event_state0)
        else:
            event_seq, event_state = None, None
        if self.has_cross_lag:
            cross_seq, cross_lag_state = self.cross_lag(x, cross_lag_state0)
        else:
            cross_seq, cross_lag_state = None, None
        if self.has_extra_inputs:
            extra_seq, extra_state = self.extra_inputs(x, extra_state0)
        else:
            extra_seq, extra_state = None, None
        if self.has_warmup_context:
            warmup_context_seq, warmup_state, warmup_active, warmup_inject = _warmup_sequence_impl(self, x, warmup_state0)
        else:
            warmup_context_seq, warmup_state, warmup_active, warmup_inject = None, None, None, None
        raw_inputs = x
        tap_features = self._transform_inputs(raw_inputs) if self.has_head_taps else None
        x = self._transform_inputs(self._embed_inputs(raw_inputs))
        bank_seq, bank = self._bank_sequence(x, bank0)
        gru_x = x
        if self.ema_bank is not None and self.ema_bank["where"] == "input":
            gru_x = torch.cat([x, bank_seq.reshape(x.shape[0], x.shape[1], -1)], dim=-1)
        if self.has_event_coordinates:
            gru_x = torch.cat([gru_x, event_seq], dim=-1)
        if self.has_cross_lag:
            gru_x = torch.cat([gru_x, cross_seq], dim=-1)
        if self.has_extra_inputs:
            gru_x = torch.cat([gru_x, extra_seq], dim=-1)
        if self.has_book_features:
            gru_x = torch.cat([gru_x, self._book_step(x)], dim=-1)
        if self.has_warmup_context:
            gru_x = self._film_sequence(gru_x, warmup_context_seq, warmup_active)
            out, h = self._run_gru_context_sequence(
                gru_x, h0, warmup_context_seq, warmup_active, warmup_inject
            )
        else:
            out, h = self._run_gru_sequence(gru_x, h0)
        context = self._context(out, bank_seq)
        tap_values, next_tap_buffer, tap_ema0 = self._head_taps_sequence(tap_features, head_taps_state0) if self.has_head_taps else (None, None, None)
        slow_hidden, next_split_state = (None, None)
        if self.has_head_split:
            if head_split_state0 is None:
                head_split_state0 = self.initial_head_split_state(out.shape[0], device=out.device, dtype=out.dtype)
            slow_hidden, next_split_state = _causal_ema_sequence(
                out, head_split_state0, 1.0 / float(self.head_split["tau"])
            )
        tap_ema_next = None
        if self.has_head_taps:
            # E77b es lineal en el estado EMA. Se resuelve como un scan afín paralelo, no como 2.000 llamadas step.
            zero_ema = torch.zeros_like(tap_ema0).unsqueeze(1).expand(-1, out.shape[1], -1)
            base_context = torch.cat((context, tap_values, zero_ema), dim=-1)
            base, sign_logits = self._head_prediction(base_context)
            base, gate = self._tail_prediction(out, base)
            weight_ema = self.head.weight[:, -self.n_outputs:]
            tap_alpha = torch.as_tensor(self.head_taps["pred_ema"], dtype=out.dtype, device=out.device)
            if self.has_output_ema:
                output_alpha = self.output_ema_alpha.to(dtype=out.dtype, device=out.device)
                y0 = self._output_ema_state(y_prev, out.shape[0], out[:, 0])
                matrix = out.new_zeros((out.shape[0], out.shape[1], 2 * self.n_outputs, 2 * self.n_outputs))
                matrix[..., 2:, :2] = output_alpha.view(1, 1, -1, 1) * weight_ema
                matrix[..., 2:, 2:] = torch.diag(1.0 - output_alpha).view(1, 1, 2, 2)
                matrix[..., :2, :2] = (1.0 - tap_alpha) * torch.eye(2, dtype=out.dtype, device=out.device).view(1, 1, 2, 2)
                matrix[..., :2, :2] += tap_alpha * output_alpha.view(1, 1, -1, 1) * weight_ema
                matrix[..., :2, 2:] = tap_alpha * torch.diag(1.0 - output_alpha).view(1, 1, 2, 2)
                bias = out.new_zeros((out.shape[0], out.shape[1], 2 * self.n_outputs))
                bias[..., 2:] = output_alpha.view(1, 1, -1) * base
                bias[..., :2] = tap_alpha * output_alpha.view(1, 1, -1) * base
                states, final_state = _affine_scan_sequence(matrix, bias, torch.cat((tap_ema0, y0), dim=-1))
                previous = torch.cat((torch.cat((tap_ema0.unsqueeze(1), states[:, :-1, :2]), dim=1),
                                      torch.cat((y0.unsqueeze(1), states[:, :-1, 2:]), dim=1)), dim=-1)
                previous_ema = previous[:, :, :2]
                previous_y = previous[:, :, 2:]
                pred = output_alpha.view(1, 1, -1) * (base + torch.matmul(previous_ema, weight_ema.t())) + (1.0 - output_alpha.view(1, 1, -1)) * previous_y
                y_next = final_state[:, 2:]
                tap_ema_next = final_state[:, :2]
            else:
                matrix = out.new_zeros((out.shape[0], out.shape[1], 2, 2))
                matrix[...] = (1.0 - tap_alpha) * torch.eye(2, dtype=out.dtype, device=out.device).view(1, 1, 2, 2)
                matrix += tap_alpha * weight_ema.view(1, 1, 2, 2)
                bias = tap_alpha * base
                states, tap_ema_next = _affine_scan_sequence(matrix, bias, tap_ema0)
                previous_ema = torch.cat((tap_ema0.unsqueeze(1), states[:, :-1]), dim=1)
                pred = base + torch.matmul(previous_ema, weight_ema.t())
                y_next = None
        else:
            base, sign_logits = self._head_prediction(context, slow_hidden=slow_hidden)
            pred, gate = self._tail_prediction(out, base)
            pred, y_next = self._apply_output_ema(pred, y_prev)
        if self.has_head_taps:
            head_taps_state = torch.cat((next_tap_buffer, tap_ema_next), dim=-1)
        else:
            head_taps_state = None
        if self.ema_bank is None and not self.has_event_coordinates and not self.has_cross_lag and not self.has_extra_inputs and not self.has_output_ema and not self.has_book_features and not self.has_warmup_context and not self.has_head_taps and not self.has_head_split and not return_aux:
            if return_hidden:
                return pred, h, out
            return pred, h
        if not return_aux:
            result = [pred, h]
            if self.has_output_ema:
                result.append(y_next)
            if self.ema_bank is not None:
                result.append(bank)
            if self.has_event_coordinates:
                result.append(event_state)
            if self.has_cross_lag:
                result.append(cross_lag_state)
            if self.has_extra_inputs:
                result.append(extra_state)
            if self.has_warmup_context:
                result.append(warmup_state)
            if self.has_head_taps:
                result.append(head_taps_state)
            if self.has_head_split:
                result.append(next_split_state)
            if return_hidden:
                result.append(out)
            return tuple(result)
        if self.ema_bank is None and not self.has_event_coordinates and not self.has_cross_lag and not self.has_extra_inputs and not self.has_book_features and not self.has_warmup_context and not self.has_head_taps and not self.has_head_split:
            bin_logits = self._bin_logits(context)
            if bin_logits is None and gate is None and sign_logits is None:
                result = [pred, h]
                if self.has_output_ema:
                    result.append(y_next)
                result.append(None)
                if return_hidden:
                    result.append(out)
                return tuple(result)
            if gate is None and sign_logits is None:
                result = [pred, h]
                if self.has_output_ema:
                    result.append(y_next)
                result.append(bin_logits)
                if return_hidden:
                    result.append(out)
                return tuple(result)
            result = [pred, h]
            if self.has_output_ema:
                result.append(y_next)
            result.append({"bin_logits": bin_logits, "gate": gate, "sign_logits": sign_logits})
            if return_hidden:
                result.append(out)
            return tuple(result)
        result = [pred, h]
        if self.has_output_ema:
            result.append(y_next)
        if self.ema_bank is not None:
            result.append(bank)
        if self.has_event_coordinates:
            result.append(event_state)
        if self.has_cross_lag:
            result.append(cross_lag_state)
        if self.has_extra_inputs:
            result.append(extra_state)
        if self.has_warmup_context:
            result.append(warmup_state)
        if self.has_head_taps:
            result.append(head_taps_state)
        if self.has_head_split:
            result.append(next_split_state)
        result.append({"bin_logits": self._bin_logits(context), "gate": gate})
        if return_hidden:
            result.append(out)
        return tuple(result)

    def step(
        self,
        x: torch.Tensor,
        h: torch.Tensor | None = None,
        bank: torch.Tensor | None = None,
        event_state: torch.Tensor | None = None,
        cross_lag_state: torch.Tensor | None = None,
        return_aux: bool = False,
        y_prev: torch.Tensor | None = None,
        extra_state=None,
        warmup_state=None,
        head_taps_state: torch.Tensor | None = None,
        head_split_state: torch.Tensor | None = None,
    ):
        """``x``: (B, 112) → predicción y estados actualizados."""
        # Mantiene la forma abreviada ``step(x, h, y_prev)`` para la variante nueva,
        # sin romper la API histórica ``step(x, h, bank, event_state, cross_lag_state)``.
        if self.has_output_ema and y_prev is None and bank is not None and bank.ndim == 2:
            if tuple(bank.shape) == (x.shape[0], self.n_outputs) and event_state is None and cross_lag_state is None:
                y_prev, bank = bank, None
        event_features, next_event_state = _event_step_impl(self, x, event_state)
        if self.has_cross_lag:
            cross_features, next_cross_lag_state = self.cross_lag.step(x, cross_lag_state)
        else:
            cross_features, next_cross_lag_state = None, None
        if self.has_extra_inputs:
            extra_features, next_extra_state = self.extra_inputs.step(x, extra_state)
        else:
            extra_features, next_extra_state = None, None
        if self.has_warmup_context:
            warmup_context, next_warmup_state, warmup_active, warmup_inject = _warmup_step_impl(self, x, warmup_state)
        else:
            warmup_context, next_warmup_state, warmup_active, warmup_inject = None, None, None, None
        raw_inputs = x
        tap_features = self._transform_inputs(raw_inputs) if self.has_head_taps else None
        x = self._transform_inputs(self._embed_inputs(raw_inputs))
        next_bank = self._bank_step(x, bank)
        gru_x = x
        if self.ema_bank is not None and self.ema_bank["where"] == "input":
            gru_x = torch.cat([x, next_bank.reshape(x.shape[0], -1)], dim=-1)
        if self.has_event_coordinates:
            gru_x = torch.cat([gru_x, event_features], dim=-1)
        if self.has_cross_lag:
            gru_x = torch.cat([gru_x, cross_features], dim=-1)
        if self.has_extra_inputs:
            gru_x = torch.cat([gru_x, extra_features], dim=-1)
        if self.has_book_features:
            gru_x = torch.cat([gru_x, self._book_step(x)], dim=-1)
        if self.has_warmup_context:
            if self.warmup_context["inject"] in {"film", "both"}:
                gamma, beta = self.warmup_film(warmup_context).chunk(2, dim=-1)
                modulated = gru_x * (1.0 + gamma) + beta
                gru_x = torch.where(warmup_active.unsqueeze(-1), modulated, gru_x)
            h = self._h0_with_context(h, warmup_context, warmup_inject)
        out, h = self._run_gru_step(gru_x, h)
        context = self._context(out[:, 0], next_bank)
        tap_values, next_tap_buffer, tap_ema0 = self._head_taps_step(tap_features, head_taps_state) if self.has_head_taps else (None, None, None)
        if self.has_head_split:
            if head_split_state is None:
                head_split_state = self.initial_head_split_state(out.shape[0], device=out.device, dtype=out.dtype)
            slow_hidden = (1.0 - 1.0 / float(self.head_split["tau"])) * head_split_state + (1.0 / float(self.head_split["tau"])) * out[:, 0]
            next_split_state = slow_hidden
        else:
            slow_hidden = None
            next_split_state = None
        if self.has_head_taps:
            head_extra = torch.cat((tap_values, tap_ema0), dim=-1)
            base, sign_logits = self._head_prediction(context, extra=head_extra)
            pred, gate = self._tail_prediction(out[:, 0], base)
            pred, y_next = self._apply_output_ema(pred.unsqueeze(1), y_prev)
            pred, y_next = pred[:, 0], y_next
            tap_ema_next = torch.as_tensor(self.head_taps["pred_ema"], dtype=pred.dtype, device=pred.device) * pred + (1.0 - float(self.head_taps["pred_ema"])) * tap_ema0
            head_taps_next = torch.cat((next_tap_buffer, tap_ema_next), dim=-1)
        else:
            base, sign_logits = self._head_prediction(context, slow_hidden=slow_hidden)
            pred, gate = self._tail_prediction(out[:, 0], base)
            pred, y_next = self._apply_output_ema(pred.unsqueeze(1), y_prev)
            pred, y_next = pred[:, 0], y_next
            head_taps_next = None
        if self.ema_bank is None and not self.has_event_coordinates and not self.has_cross_lag and not self.has_extra_inputs and not self.has_output_ema and not self.has_book_features and not self.has_warmup_context and not self.has_head_taps and not self.has_head_split and not return_aux:
            return pred, h
        logits = self._bin_logits(context)
        if not return_aux:
            result = [pred, h]
            if self.has_output_ema:
                result.append(y_next)
            if self.ema_bank is not None:
                result.append(next_bank)
            if self.has_event_coordinates:
                result.append(next_event_state)
            if self.has_cross_lag:
                result.append(next_cross_lag_state)
            if self.has_extra_inputs:
                result.append(next_extra_state)
            if self.has_warmup_context:
                result.append(next_warmup_state)
            if self.has_head_taps:
                result.append(head_taps_next)
            if self.has_head_split:
                result.append(next_split_state)
            return tuple(result)
        if self.ema_bank is None and not self.has_event_coordinates and not self.has_cross_lag and not self.has_extra_inputs and not self.has_book_features and not self.has_warmup_context and not self.has_head_taps and not self.has_head_split:
            if logits is None and gate is None and sign_logits is None:
                result = [pred, h]
                if self.has_output_ema:
                    result.append(y_next)
                result.append(None)
                return tuple(result)
            if gate is None and sign_logits is None:
                result = [pred, h]
                if self.has_output_ema:
                    result.append(y_next)
                result.append(logits)
                return tuple(result)
            result = [pred, h]
            if self.has_output_ema:
                result.append(y_next)
            result.append({"bin_logits": logits, "gate": gate, "sign_logits": sign_logits})
            return tuple(result)
        result = [pred, h]
        if self.has_output_ema:
            result.append(y_next)
        if self.ema_bank is not None:
            result.append(next_bank)
        if self.has_event_coordinates:
            result.append(next_event_state)
        if self.has_cross_lag:
            result.append(next_cross_lag_state)
        if self.has_extra_inputs:
            result.append(next_extra_state)
        if self.has_warmup_context:
            result.append(next_warmup_state)
        if self.has_head_taps:
            result.append(head_taps_next)
        if self.has_head_split:
            result.append(next_split_state)
        result.append({"bin_logits": logits, "gate": gate})
        return tuple(result)


def _parallel_affine_scan(
    decay: torch.Tensor,
    injection: torch.Tensor,
    initial: torch.Tensor,
    chunk: int | None = None,
) -> torch.Tensor:
    """Scan afín exacto en dos niveles para ``h[t] = decay[t] * h[t-1] + injection[t]``.

    La forma anterior (log-space con masas positivas y negativas separadas) tenía forward finito pero
    backward NaN: las entradas del signo "equivocado" quedan en ``-inf`` y ``logcumsumexp`` sobre todo
    ``-inf`` deriva ``0 * inf``. Esta versión no usa logaritmos con signo:

    1. la secuencia se parte en ``n_chunks`` trozos de largo ``chunk`` (≈ sqrt(T)); dentro de cada trozo la
       recurrencia se recorre secuencialmente desde cero, en paralelo sobre lote × trozos;
    2. el estado al inicio de cada trozo se acarrea secuencialmente entre trozos con el producto total de
       decaimientos del trozo (``exp(sum(log(decay)))``, que se va a cero de forma estable);
    3. por linealidad, ``h[t] = local[t] + prefix[t] * h_inicio_del_trozo`` con ``prefix`` el producto
       acumulado de decaimientos dentro del trozo.

    Coste secuencial ``chunk + n_chunks`` pasos elementales (≈ 2·sqrt(T)) en vez de ``T``; sin divisiones ni
    restas de masas, por lo que es estable en float32 para cualquier ``T`` y gradientes finitos.
    """
    if decay.ndim != 3 or injection.shape != decay.shape or initial.ndim != 2:
        raise ValueError("el scan afín requiere decay/injection=(B,T,H) e initial=(B,H)")
    if initial.shape != (decay.shape[0], decay.shape[2]):
        raise ValueError("initial no coincide con el lote/ancho del scan afín")
    batch, length, width = decay.shape
    if length == 0:
        return decay.new_empty(decay.shape)
    if chunk is None:
        chunk = max(1, int(math.ceil(math.sqrt(length))))
    chunk = max(1, min(int(chunk), length))
    n_chunks = -(-length // chunk)
    pad = n_chunks * chunk - length
    if pad:
        decay = F.pad(decay, (0, 0, 0, pad), value=1.0)
        injection = F.pad(injection, (0, 0, 0, pad), value=0.0)
    decay = decay.reshape(batch, n_chunks, chunk, width)
    injection = injection.reshape(batch, n_chunks, chunk, width)

    local = []
    hidden = torch.zeros((batch, n_chunks, width), dtype=decay.dtype, device=decay.device)
    for offset in range(chunk):
        hidden = torch.addcmul(injection[:, :, offset], decay[:, :, offset], hidden)
        local.append(hidden)
    local = torch.stack(local, dim=2)
    tiny = torch.finfo(decay.dtype).tiny
    prefix = torch.exp(torch.cumsum(torch.log(decay.clamp_min(tiny)), dim=2))

    chunk_decay = prefix[:, :, -1]
    chunk_end = local[:, :, -1]
    starts = []
    carry = initial.to(dtype=decay.dtype)
    for index in range(n_chunks):
        starts.append(carry)
        carry = torch.addcmul(chunk_end[:, index], chunk_decay[:, index], carry)
    starts = torch.stack(starts, dim=1)
    result = local + prefix * starts.unsqueeze(2)
    return result.reshape(batch, n_chunks * chunk, width)[:, :length]


class MinGRUForecaster(nn.Module):
    """minGRU WNN33 con scan afín paralelo en entrenamiento y ``step`` stateful para inferencia.

    Cada capa calcula dos proyecciones empaquetadas ``[candidate, gate_raw]`` y usa la recurrencia
    ``h_t = (1 - sigmoid(gate_raw)) * h_(t-1) + sigmoid(gate_raw) * candidate``. El estado público conserva
    la misma forma que la GRU nativa: ``(n_layers, B, d_model)``.
    """

    is_cached_window = False
    has_ema_bank = False
    has_event_coordinates = False
    has_tail_head = False
    has_bin_head = False
    ema_bank = None
    tail_head_config = None
    bin_head_config = None
    bank_count = 0
    event_state_dim = 0

    def __init__(
        self,
        n_features: int = 112,
        d_model: int = 256,
        n_layers: int = 2,
        n_outputs: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_outputs = int(n_outputs)
        self.dropout = float(dropout or 0.0)
        if self.n_features <= 0 or self.d_model <= 0 or self.n_layers <= 0 or self.n_outputs <= 0:
            raise ValueError("wnn33_min_gru requiere dimensiones positivas")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("model.dropout debe estar en [0, 1)")
        self.layers = nn.ModuleList(
            nn.Linear(self.n_features if index == 0 else self.d_model, 2 * self.d_model)
            for index in range(self.n_layers)
        )
        self.head = nn.Linear(self.d_model, self.n_outputs)

    @property
    def config(self) -> dict:
        result = {
            "architecture": "wnn33_min_gru",
            "n_features": self.n_features,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_outputs": self.n_outputs,
        }
        if self.dropout > 0.0:
            result["dropout"] = self.dropout
        return result

    @staticmethod
    def _validate_states(features: torch.Tensor, state: torch.Tensor | None, n_layers: int, d_model: int):
        batch = features.shape[0]
        if state is None:
            return torch.zeros((n_layers, batch, d_model), dtype=features.dtype, device=features.device)
        expected = (n_layers, batch, d_model)
        if tuple(state.shape) != expected:
            raise ValueError(f"estado minGRU debe tener forma {expected}, recibido {tuple(state.shape)}")
        return state

    def _layer_sequence(self, value: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        candidate, gate_raw = value.chunk(2, dim=-1)
        gate = torch.sigmoid(gate_raw)
        decay = torch.sigmoid(-gate_raw)
        hidden = _parallel_affine_scan(decay, gate * candidate, state)
        return hidden, hidden[:, -1]

    def _layer_step(self, value: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        candidate, gate_raw = value.chunk(2, dim=-1)
        gate = torch.sigmoid(gate_raw)
        decay = torch.sigmoid(-gate_raw)
        hidden = decay * state + gate * candidate
        return hidden, hidden

    def _between_layers(self, value: torch.Tensor, layer: int) -> torch.Tensor:
        if layer < self.n_layers - 1 and self.training and self.dropout > 0.0:
            return F.dropout(value, p=self.dropout, training=True)
        return value

    def forward(
        self,
        features: torch.Tensor,
        h0: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
    ):
        """``features``: ``(B,T,n_features)`` → prediction, ``(L,B,H)`` y hidden opcional."""
        if bank0 is not None or event_state0 is not None:
            raise ValueError("wnn33_min_gru no admite bank0 ni event_state0")
        if features.ndim != 3 or features.shape[-1] != self.n_features:
            raise ValueError(f"MinGRU.forward requiere features=(B,T,{self.n_features})")
        states = self._validate_states(features, h0, self.n_layers, self.d_model)
        value = features
        next_states = []
        for layer, module in enumerate(self.layers):
            hidden, final = self._layer_sequence(module(value), states[layer])
            next_states.append(final)
            value = self._between_layers(hidden, layer)
        prediction = self.head(value)
        result = [prediction, torch.stack(next_states, dim=0)]
        if return_aux:
            result.append(None)
        if return_hidden:
            result.append(value)
        return tuple(result)

    def step(
        self,
        features: torch.Tensor,
        h0: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        """``features``: ``(B,n_features)`` → prediction y estado actualizado."""
        if bank0 is not None or event_state0 is not None:
            raise ValueError("wnn33_min_gru no admite bank0 ni event_state0")
        if features.ndim != 2 or features.shape[-1] != self.n_features:
            raise ValueError(f"MinGRU.step requiere features=(B,{self.n_features})")
        states = self._validate_states(features, h0, self.n_layers, self.d_model)
        value = features
        next_states = []
        for layer, module in enumerate(self.layers):
            value, final = self._layer_step(module(value), states[layer])
            next_states.append(final)
            value = self._between_layers(value, layer)
        result = [self.head(value), torch.stack(next_states, dim=0)]
        if return_aux:
            result.append(None)
        return tuple(result)


class _CachedWindowModel(nn.Module):
    """Interfaz común de los modelos de ventana causal con estado exportable."""

    is_cached_window = True
    has_ema_bank = False
    has_event_coordinates = False
    has_tail_head = False
    has_bin_head = False
    ema_bank = None
    tail_head_config = None
    bin_head_config = None
    bank_count = 0
    event_state_dim = 0

    @property
    def tail_parameter_count(self) -> int:
        return 0

    @property
    def tail_bytes_fp32(self) -> int:
        return 0

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros((int(batch_size), *self.state_shape), device=device, dtype=dtype or torch.float32)

    def _state_or_zeros(self, state: torch.Tensor | None, batch: int, reference: torch.Tensor) -> torch.Tensor:
        if state is None:
            return self.initial_state(batch, device=reference.device, dtype=reference.dtype)
        expected = (batch, *self.state_shape)
        if tuple(state.shape) != expected:
            raise ValueError(f"estado {self.__class__.__name__} debe tener forma {expected}, recibido {tuple(state.shape)}")
        return state


class CachedTCN(_CachedWindowModel):
    """TCN causal con el caché exacto del prototipo de benchmark_inference.py.

    Cada bloque conserva las entradas pasadas de su propia capa. La primera dimensión del estado concatena, capa por
    capa y de la más vieja a la más nueva, los buffers de longitud ``(kernel_size - 1) * dilation``; con los valores por
    defecto (kernel 2, ``[1, 2, 4, 8, 16, 32]``) contiene exactamente 63 * width floats.

    Constructor 39: ``kernel_size`` k ≥ 2 con ``dilations = [1, k, k², ...]`` (por ejemplo k = 2 y ``[1, ..., 128]`` o
    k = 4 y ``[1, 4, 16, 64]``: campo receptivo 256, estado ``255 * width``) e ``input_transform`` opcional con la misma
    semántica congelada que la GRU. La entrada de cada capa es ``[v_t, v_{t-d}, v_{t-2d}, ...]``. Con los valores por
    defecto el ``state_dict``, el estado y las predicciones no cambian respecto de constructor 9.
    """

    def __init__(
        self,
        n_features: int = 112,
        width: int = 64,
        n_outputs: int = 2,
        dilations: tuple[int, ...] | list[int] = (1, 2, 4, 8, 16, 32),
        kernel_size: int = 2,
        tcn_taps_delayed_zero: bool = False,
        input_transform: dict | None = None,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.width = int(width)
        self.n_outputs = int(n_outputs)
        self.dilations = tuple(int(value) for value in dilations)
        self.kernel_size = int(kernel_size)
        self.tcn_taps_delayed_zero = bool(tcn_taps_delayed_zero)
        if self.n_features != 112 or self.n_outputs != 2:
            raise ValueError("wnn33_cached_tcn requiere 112 features y 2 salidas")
        if self.width < 8 or self.width > 1024 or self.width % 8:
            raise ValueError("wnn33_cached_tcn.width debe ser un múltiplo de 8 entre 8 y 1024")
        if self.kernel_size < 2 or self.kernel_size > 8:
            raise ValueError("wnn33_cached_tcn.kernel_size debe estar entre 2 y 8")
        expected_dilations = tuple(self.kernel_size**index for index in range(len(self.dilations)))
        if not 1 <= len(self.dilations) <= 12 or self.dilations != expected_dilations:
            raise ValueError("wnn33_cached_tcn.dilations debe ser [1, k, k², ...] (k = kernel_size) con 1 a 12 capas")
        self.input_transform = _input_transform_spec(input_transform, self.n_features)
        if self.input_transform is None:
            # No persistentes: los checkpoints de constructor 9 siguen cargando con strict=True.
            self.register_buffer("input_center", torch.empty(0), persistent=False)
            self.register_buffer("input_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer(
                "input_center", torch.tensor(self.input_transform["center"], dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "input_scale", torch.tensor(self.input_transform["scale"], dtype=torch.float32), persistent=True
            )
        self.proj = nn.Linear(self.n_features, self.width)
        self.layers = nn.ModuleList(nn.Linear(self.kernel_size * self.width, self.width) for _ in self.dilations)
        self.head = nn.Linear(self.width, self.n_outputs)
        self.segment_lengths = tuple((self.kernel_size - 1) * dilation for dilation in self.dilations)
        self.state_shape = (sum(self.segment_lengths), self.width)
        self.context_prefix = sum(self.segment_lengths)

    @property
    def state_dim(self) -> int:
        return int(np.prod(self.state_shape))

    @property
    def receptive_field(self) -> int:
        return 1 + self.context_prefix

    @property
    def config(self) -> dict:
        out = {
            "architecture": "wnn33_cached_tcn",
            "n_features": self.n_features,
            "width": self.width,
            "n_outputs": self.n_outputs,
            "dilations": list(self.dilations),
            "kernel_size": self.kernel_size,
            "tcn_taps_delayed_zero": self.tcn_taps_delayed_zero,
        }
        if self.input_transform is not None:
            out["input_transform"] = dict(self.input_transform)
        return out

    def _transform_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Misma transformación congelada que ``WNN33GRUForecaster``; ``None`` no agrega operaciones."""
        if self.input_transform is None:
            return x
        normalized = (x - self.input_center.to(dtype=x.dtype, device=x.device)) / self.input_scale.to(
            dtype=x.dtype, device=x.device
        )
        if self.input_transform["kind"] in {"robust_tanh", "standardize_tanh"}:
            soft_clip = float(self.input_transform["soft_clip"])
            return soft_clip * torch.tanh(normalized / soft_clip)
        return normalized

    def _sequence(self, features: torch.Tensor, state: torch.Tensor | None):
        if features.ndim != 3 or features.shape[-1] != self.n_features:
            raise ValueError("CachedTCN.forward requiere features=(B,T,112)")
        previous_state = self._state_or_zeros(state, features.shape[0], features)
        steps = features.shape[1]
        value = torch.relu(self.proj(self._transform_inputs(features)))
        next_cache = []
        offset = 0
        for dilation, length, layer in zip(self.dilations, self.segment_lengths, self.layers):
            padded = torch.cat((previous_state[:, offset : offset + length], value), dim=1)
            delayed = [
                padded[:, length - lag * dilation : length - lag * dilation + steps]
                for lag in range(1, self.kernel_size)
            ]
            if self.tcn_taps_delayed_zero:
                delayed = [torch.zeros_like(item) for item in delayed]
            next_cache.append(padded[:, -length:])
            value = (value + torch.relu(layer(torch.cat((value, *delayed), dim=-1)))) * 0.7071067811865476
            offset += length
        return self.head(value), torch.cat(next_cache, dim=1)

    def forward(
        self,
        features: torch.Tensor,
        state: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        del bank0, event_state0, return_aux
        if features.ndim == 2:
            return self.step(features, state)
        return self._sequence(features, state)

    def step(self, features: torch.Tensor, state: torch.Tensor | None = None):
        if features.ndim != 2 or features.shape[-1] != self.n_features:
            raise ValueError("CachedTCN.step requiere features=(B,112)")
        previous_state = self._state_or_zeros(state, features.shape[0], features)
        value = torch.relu(self.proj(self._transform_inputs(features)))
        next_cache = []
        offset = 0
        for dilation, length, layer in zip(self.dilations, self.segment_lengths, self.layers):
            previous = previous_state[:, offset : offset + length]
            delayed = [previous[:, length - lag * dilation] for lag in range(1, self.kernel_size)]
            if self.tcn_taps_delayed_zero:
                delayed = [torch.zeros_like(item) for item in delayed]
            next_cache.append(torch.cat((previous[:, 1:], value.unsqueeze(1)), dim=1))
            value = (value + torch.relu(layer(torch.cat((value, *delayed), dim=-1)))) * 0.7071067811865476
            offset += length
        return self.head(value), torch.cat(next_cache, dim=1)

    def full_sequence(self, features: torch.Tensor):
        return self._sequence(features, None)[0]

    def export_step_module(self) -> "CachedTCNStepExport":
        """Módulo de un paso con el mismo contrato ``(features, state) -> (prediction, state)`` y menos nodos ONNX."""
        return CachedTCNStepExport(self)


class CachedTCNStepExport(nn.Module):
    """Paso de ``CachedTCN`` reescrito para ONNX Runtime a un hilo (constructor 39).

    Mismo estado público ``(1, P, W)`` y misma aritmética que ``CachedTCN.step``, pero con pocos nodos: todas las
    entradas retardadas salen de un único ``Gather`` + ``Split`` y el estado nuevo de un único ``Concat`` + ``Gather``
    con índices constantes (desplazamiento de cada segmento e inserción del valor nuevo al final). Los valores viajan
    como ``(1, 1, W)`` para evitar ``Squeeze``/``Unsqueeze`` por capa. ``quantize_dynamic`` cuantiza las MatMul 2-D.
    """

    def __init__(self, model: CachedTCN):
        super().__init__()
        if model.tcn_taps_delayed_zero:
            raise ValueError("CachedTCNStepExport no exporta el control tcn_taps_delayed_zero")
        self.model = model
        n_layers, taps_per_layer = len(model.dilations), model.kernel_size - 1
        tap_index = []
        update_index = []
        offset = 0
        for layer, (dilation, length) in enumerate(zip(model.dilations, model.segment_lengths)):
            tap_index.append([offset + length - lag * dilation for lag in range(1, model.kernel_size)])
            update_index.extend(range(offset + 1, offset + length))
            update_index.append(model.state_shape[0] + layer)
            offset += length
        self.register_buffer("tap_index", torch.tensor(tap_index, dtype=torch.int64).reshape(-1), persistent=False)
        self.register_buffer("update_index", torch.tensor(update_index, dtype=torch.int64), persistent=False)
        self.n_layers = n_layers
        self.tap_width = taps_per_layer * model.width

    def run_layers(self, features: torch.Tensor, taps: torch.Tensor):
        """``taps=(1, n_layers, (k-1)*W)`` → ``(prediction (1,2), [entrada de cada capa (1,1,W)])``."""
        model = self.model
        value = torch.relu(model.proj(model._transform_inputs(features.reshape(1, 1, model.n_features))))
        inputs = []
        for layer, tap in zip(model.layers, torch.split(taps, 1, dim=1)):
            inputs.append(value)
            value = (value + torch.relu(layer(torch.cat((value, tap), dim=-1)))) * 0.7071067811865476
        return model.head(value).reshape(1, model.n_outputs), inputs

    def forward(self, features: torch.Tensor, state: torch.Tensor):
        taps = torch.index_select(state, 1, self.tap_index).reshape(1, self.n_layers, self.tap_width)
        prediction, inputs = self.run_layers(features, taps)
        next_state = torch.index_select(torch.cat((state, *inputs), dim=1), 1, self.update_index)
        return prediction, next_state


class LagMLP(_CachedWindowModel):
    """MLP causal con proyección cacheada y retardos geométricos de hasta 64 filas."""

    def __init__(
        self,
        n_features: int = 112,
        width: int = 32,
        n_outputs: int = 2,
        lags: tuple[int, ...] | list[int] = (0, 1, 2, 4, 8, 16, 32, 64),
        lags_of_current_only: bool = False,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.width = int(width)
        self.n_outputs = int(n_outputs)
        self.lags = tuple(int(value) for value in lags)
        self.lags_of_current_only = bool(lags_of_current_only)
        if self.n_features != 112 or self.n_outputs != 2 or self.width != 32:
            raise ValueError("wnn33_lag_mlp requiere 112 features, width=32 y 2 salidas")
        if self.lags != (0, 1, 2, 4, 8, 16, 32, 64):
            raise ValueError("wnn33_lag_mlp.lags debe ser [0,1,2,4,8,16,32,64]")
        self.proj = nn.Linear(self.n_features, self.width)
        self.mlp = nn.Sequential(
            nn.Linear(self.width * len(self.lags), 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, self.n_outputs),
        )
        self.state_shape = (max(self.lags) + 1, self.width)
        self.context_prefix = max(self.lags)

    @property
    def state_dim(self) -> int:
        return int(np.prod(self.state_shape))

    @property
    def config(self) -> dict:
        return {
            "architecture": "wnn33_lag_mlp",
            "n_features": self.n_features,
            "width": self.width,
            "n_outputs": self.n_outputs,
            "lags": list(self.lags),
            "lags_of_current_only": self.lags_of_current_only,
        }

    def _sequence(self, features: torch.Tensor, state: torch.Tensor | None):
        if features.ndim != 3 or features.shape[-1] != self.n_features:
            raise ValueError("LagMLP.forward requiere features=(B,T,112)")
        previous_state = self._state_or_zeros(state, features.shape[0], features)
        projected = self.proj(features)
        # state[0] es la proyección más reciente; se invierte para armar un prefijo cronológico.
        history = torch.cat((torch.flip(previous_state[:, : self.context_prefix], dims=(1,)), projected), dim=1)
        positions = torch.arange(features.shape[1], device=features.device) + self.context_prefix
        values = []
        for lag in self.lags:
            if self.lags_of_current_only or lag == 0:
                values.append(projected)
            else:
                values.append(history[:, positions - lag])
        joined = torch.cat(values, dim=-1)
        next_state = torch.flip(history[:, -self.state_shape[0] :], dims=(1,))
        return self.mlp(joined), next_state

    def forward(
        self,
        features: torch.Tensor,
        state: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        del bank0, event_state0, return_aux
        if features.ndim == 2:
            return self.step(features, state)
        return self._sequence(features, state)

    def step(self, features: torch.Tensor, state: torch.Tensor | None = None):
        if features.ndim != 2 or features.shape[-1] != self.n_features:
            raise ValueError("LagMLP.step requiere features=(B,112)")
        previous_state = self._state_or_zeros(state, features.shape[0], features)
        projected = self.proj(features)
        values = []
        for lag in self.lags:
            if self.lags_of_current_only or lag == 0:
                values.append(projected)
            else:
                values.append(previous_state[:, lag - 1])
        prediction = self.mlp(torch.cat(values, dim=-1))
        next_state = torch.cat((projected.unsqueeze(1), previous_state[:, : self.context_prefix]), dim=1)
        return prediction, next_state

    def full_sequence(self, features: torch.Tensor):
        return self._sequence(features, None)[0]


# Alias explícito para el nombre usado en los informes de constructores.
WNN33CachedTCN = CachedTCN
WNN33LagMLP = LagMLP


def stride4_block_features(features: torch.Tensor, block_size: int = 4) -> torch.Tensor:
    """Resume bloques causales de cuatro filas para el segundo flujo WNN33.

    La salida conserva la última fila completa y agrega actividad de volumen/trades
    por instrumento. Sólo se consume desde ``Stride4GRUForecaster.forward`` y desde
    las herramientas de evaluación; la ruta histórica de 112 features no cambia.
    """
    if features.ndim != 3 or features.shape[-1] != 112:
        raise ValueError("stride4_block_features requiere features=(B,T,112)")
    block_size = int(block_size)
    if block_size != 4:
        raise ValueError("C58 fija block_size=4")
    if features.shape[1] == 0 or features.shape[1] % block_size:
        raise ValueError("la longitud de la secuencia debe ser positiva y múltiplo de 4")
    batch, length, width = features.shape
    blocks = features.reshape(batch, length // block_size, block_size, width)
    latest = blocks[:, :, -1, :]
    summaries = []
    for base in (0, 52):
        volume = blocks[..., base + 22 : base + 44]
        trades = blocks[..., base + 48 : base + 52]
        summaries.extend(
            (
                volume.mean(dim=(2, 3), keepdim=False).unsqueeze(-1),
                volume.sum(dim=(2, 3), keepdim=False).unsqueeze(-1),
                trades.abs().mean(dim=(2, 3), keepdim=False).unsqueeze(-1),
                trades.sum(dim=(2, 3), keepdim=False).unsqueeze(-1),
            )
        )
    return torch.cat((latest, *summaries), dim=-1)


class Stride4GRUForecaster(nn.Module):
    """GRU 256×2 que ejecuta una recurrencia por bloque de cuatro filas.

    Durante entrenamiento recibe la secuencia original para que la pérdida, q y
    el maestro sigan alineados con las filas oficiales. Internamente transforma
    ``(B, 20000, 112)`` a ``(B, 5000, 120)`` y devuelve las ocho salidas de cada
    bloque desplazadas una cuaterna. El paso exportable es ``self.inner.step`` y
    consume directamente un vector de bloque de 120 componentes.
    """

    is_cached_window = False
    is_stride4 = True
    has_ema_bank = False
    has_event_coordinates = False
    has_cross_lag = False
    has_extra_inputs = False
    has_output_ema = False
    has_book_features = False
    has_warmup_context = False
    has_head_taps = False
    has_head_split = False
    has_tail_head = False
    has_bin_head = False
    has_factorized_head = False
    ema_bank = None
    tail_head_config = None
    bin_head_config = None
    output_ema_alpha = None
    event_state_dim = 0
    bank_count = 0

    def __init__(
        self,
        n_features: int = 112,
        block_size: int = 4,
        d_model: int = 256,
        n_layers: int = 2,
        n_outputs: int = 2,
        dropout: float = 0.0,
        input_transform: dict | None = None,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.block_size = int(block_size)
        self.n_outputs = int(n_outputs)
        if self.n_features != 112 or self.block_size != 4 or self.n_outputs != 2:
            raise ValueError("wnn33_stride4 fija 112 features, block_size=4 y 2 targets")
        self.block_features_dim = self.n_features + 8
        self.inner = WNN33GRUForecaster(
            n_features=self.block_features_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_outputs=self.block_size * self.n_outputs,
            dropout=dropout,
            input_transform=input_transform,
        )
        self.d_model = self.inner.d_model
        self.d_models = self.inner.d_models
        self.n_layers = self.inner.n_layers
        self.hidden_size = self.inner.hidden_size
        self.rnn = self.inner.rnn

    @property
    def config(self) -> dict:
        inner_config = dict(self.inner.config)
        inner_config.pop("architecture", None)
        inner_config.pop("n_features", None)
        inner_config.pop("n_outputs", None)
        return {
            "architecture": "wnn33_stride4",
            "n_features": self.n_features,
            "block_size": self.block_size,
            "block_features_dim": self.block_features_dim,
            "n_outputs": self.n_outputs,
            **inner_config,
        }

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros(
            (self.n_layers, int(batch_size), self.hidden_size),
            device=device,
            dtype=dtype or torch.float32,
        )

    def forward(
        self,
        features: torch.Tensor,
        h0: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
        **kwargs,
    ):
        del bank0, event_state0, kwargs
        blocks = stride4_block_features(features, self.block_size)
        if return_hidden:
            block_pred, hidden, block_hidden = self.inner(blocks, h0, return_hidden=True)
        else:
            block_pred, hidden = self.inner(blocks, h0)
            block_hidden = None
        batch, n_blocks = block_pred.shape[:2]
        block_pred = block_pred.reshape(batch, n_blocks, self.block_size, self.n_outputs)
        prefix = block_pred.new_zeros((batch, self.block_size, self.n_outputs))
        if n_blocks == 1:
            prediction = prefix
        else:
            prediction = torch.cat((prefix, block_pred[:, :-1].reshape(batch, -1, self.n_outputs)), dim=1)
        result = [prediction, hidden]
        if return_aux:
            result.append(None)
        if return_hidden:
            hidden_prefix = block_hidden.new_zeros((batch, self.block_size, block_hidden.shape[-1]))
            if n_blocks == 1:
                expanded_hidden = hidden_prefix
            else:
                expanded_hidden = torch.cat(
                    (hidden_prefix, block_hidden[:, :-1].repeat_interleave(self.block_size, dim=1)), dim=1
                )
            result.append(expanded_hidden)
        return tuple(result)

    def step(self, block_features: torch.Tensor, h: torch.Tensor | None = None):
        if block_features.ndim != 2 or block_features.shape[-1] != self.block_features_dim:
            raise ValueError(f"Stride4GRUForecaster.step requiere features=(B,{self.block_features_dim})")
        return self.inner.step(block_features, h)


class ExplicitWNN33GRUForecaster(nn.Module):
    """La misma GRU WNN33 desplegada en operaciones elementales.

    ``nn.GRU`` almacena sus gates en orden ``(r, z, n)``. El nodo ONNX GRU los expresa como ``(z, r, h)``;
    aquí se reordena al hacer los ``chunk`` y se conserva la matemática ``linear_before_reset``:
    ``n = tanh(W_in x + b_in + r * (W_hn h + b_hn))``. Esto deja sólo Linear/MatMul, Sigmoid y Tanh en el
    grafo exportado, que es la forma que ``quantize_dynamic`` puede cuantizar de verdad.
    """

    def __init__(
        self,
        n_features: int = 112,
        d_model: int = 128,
        n_layers: int = 2,
        n_outputs: int = 2,
        ema_bank: dict | None = None,
        input_transform: dict | None = None,
        input_embedding: dict | None = None,
        tail_head: dict | None = None,
        event_coordinates: dict | None = None,
        cross_lag: dict | None = None,
        output_ema: dict | None = None,
        extra_inputs: dict | None = None,
        head_taps: dict | None = None,
        head_split: dict | None = None,
        head: str | None = None,
        book_features: dict | bool | None = None,
        warmup_context: dict | bool | None = None,
        rnn: str | None = None,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.n_layers = int(n_layers)
        self.d_model, self.d_models, self.has_heterogeneous_d_model = _normalize_d_model(d_model, self.n_layers)
        self.hidden_size = self.d_models[-1]
        self.n_outputs = int(n_outputs)
        self.rnn = _normalize_rnn(rnn)
        if self.rnn == "lstm":
            _validate_lstm_options(
                heterogeneous_d_model=self.has_heterogeneous_d_model,
                head_taps=head_taps not in (None, False),
                head_split=head_split not in (None, False),
                warmup_context=warmup_context not in (None, False),
                event_coordinates=event_coordinates not in (None, False),
                cross_lag=cross_lag not in (None, False),
                extra_inputs=extra_inputs not in (None, False),
                book_features=book_features not in (None, False),
            )
        self.head_config = WNN33GRUForecaster._normalize_head(head)
        self.head_taps = WNN33GRUForecaster._normalize_head_taps(head_taps, self.n_features, self.n_outputs)
        self.head_split = WNN33GRUForecaster._normalize_head_split(head_split)
        if self.head_taps is not None and self.head_split is not None:
            raise ValueError("model.head_taps y model.head_split no se pueden combinar")
        if self.head_split is not None and self.head_config is not None:
            raise ValueError("model.head_split requiere la cabeza lineal histórica")
        self.input_transform = _input_transform_spec(input_transform, self.n_features)
        if self.input_transform is None:
            self.register_buffer("input_center", torch.empty(0), persistent=False)
            self.register_buffer("input_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer(
                "input_center", torch.tensor(self.input_transform["center"], dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "input_scale", torch.tensor(self.input_transform["scale"], dtype=torch.float32), persistent=True
            )
        self.input_embedding_config = _input_embedding_spec(input_embedding, self.n_features)
        self.input_embedding = (
            None if self.input_embedding_config is None else NumericInputEmbedding(self.input_embedding_config)
        )
        self.book_features = _book_features_spec(book_features, self.n_features)
        if self.book_features is None:
            self.register_buffer("book_feature_center", torch.empty(0), persistent=False)
            self.register_buffer("book_feature_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer("book_feature_center", torch.tensor(self.book_features["center"], dtype=torch.float32), persistent=True)
            self.register_buffer("book_feature_scale", torch.tensor(self.book_features["scale"], dtype=torch.float32), persistent=True)
        self.warmup_context = _warmup_context_spec(warmup_context)
        self.warmup_context_dim = 0 if self.warmup_context is None else len(self.warmup_context["stats"])
        self.warmup_h0 = None
        self.warmup_film = None
        self.event_coordinates = _event_coordinates_spec(event_coordinates, self.n_features)
        if self.event_coordinates is None:
            self.register_buffer("event_center", torch.empty(0), persistent=False)
            self.register_buffer("event_scale", torch.empty(0), persistent=False)
            self.register_buffer("event_summary_decay", torch.empty(0), persistent=False)
            self.register_buffer("event_variance_decay", torch.empty(0), persistent=False)
            self.register_buffer("event_vol_decays", torch.empty(0), persistent=False)
        else:
            self.register_buffer("event_center", torch.tensor(self.event_coordinates["center"], dtype=torch.float32), persistent=True)
            self.register_buffer("event_scale", torch.tensor(self.event_coordinates["scale"], dtype=torch.float32), persistent=True)
            self.register_buffer(
                "event_summary_decay",
                torch.tensor(np.exp(-np.log(2.0) / self.event_coordinates["summary_half_life"]), dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "event_variance_decay",
                torch.tensor(np.exp(-np.log(2.0) / self.event_coordinates["variance_half_life"]), dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "event_vol_decays",
                torch.tensor(
                    [np.exp(-np.log(2.0) / half_life) for half_life in self.event_coordinates["vol_half_lives"]],
                    dtype=torch.float32,
                ),
                persistent=True,
            )
        self.event_threshold_z = 1.0 if self.event_coordinates is None else float(self.event_coordinates["threshold_z"])
        self.cross_lag_config = normalize_cross_lag_config(cross_lag)
        self.cross_lag = None if self.cross_lag_config is None else CrossLagInteractions(
            n_features=self.n_features, **self.cross_lag_config
        )
        self.extra_inputs_config = normalize_extra_inputs_config(extra_inputs, self.n_features)
        self.extra_inputs = None if self.extra_inputs_config is None else CausalExtraInputs(
            n_features=self.n_features, config=self.extra_inputs_config
        )
        self.ema_bank = WNN33GRUForecaster._normalize_ema_bank(ema_bank)
        self.output_ema = WNN33GRUForecaster._normalize_output_ema(output_ema, self.n_outputs)
        if self.output_ema is None:
            self.output_ema_a = None
        else:
            init_alpha = float(self.output_ema["init_alpha"])
            init_logit = 50.0 if init_alpha == 1.0 else math.log(init_alpha / (1.0 - init_alpha))
            n_alpha = self.n_outputs if self.output_ema["per_target"] else 1
            self.output_ema_a = nn.Parameter(torch.full((n_alpha,), init_logit, dtype=torch.float32))
        self.tail_head_config = WNN33GRUForecaster._normalize_tail_head(tail_head)
        self.bank_count = 0 if self.ema_bank is None else len(self.ema_bank["halflives"])
        self.bank_dim = 0 if self.ema_bank is None else int(self.ema_bank["proj"] * self.bank_count)
        self.bank_proj = None
        if self.ema_bank is not None:
            self.bank_proj = nn.Linear(self.n_features, int(self.ema_bank["proj"]))
            decays = [float(np.exp(-np.log(2.0) / half)) for half in self.ema_bank["halflives"]]
            self.register_buffer("ema_decays", torch.tensor(decays, dtype=torch.float32), persistent=True)
        self.input_linears = nn.ModuleList()
        self.hidden_linears = nn.ModuleList()
        self.event_dim = _EVENT_FEATURES if self.event_coordinates is not None else 0
        self.cross_lag_dim = 0 if self.cross_lag is None else self.cross_lag.output_dim
        self.extra_inputs_dim = 0 if self.extra_inputs is None else self.extra_inputs.output_dim
        self.book_dim = 0 if self.book_features is None else _BOOK_FEATURE_DIM
        gru_input = self.n_features + self.book_dim + self.event_dim + self.cross_lag_dim + self.extra_inputs_dim
        if self.ema_bank is not None and self.ema_bank["where"] == "input":
            gru_input += self.bank_dim
        for layer in range(self.n_layers):
            if layer == 0:
                input_size = gru_input
            else:
                input_size = self.d_models[layer - 1]
            n_gates = 4 if self.rnn == "lstm" else 3
            self.input_linears.append(nn.Linear(input_size, n_gates * self.d_models[layer]))
            self.hidden_linears.append(nn.Linear(self.d_models[layer], n_gates * self.d_models[layer]))
        if self.has_warmup_context:
            rng_before_warmup = torch.get_rng_state()
            self.warmup_h0 = nn.Sequential(
                nn.Linear(self.warmup_context_dim, 32), nn.Tanh(), nn.Linear(32, sum(self.d_models))
            )
            self.warmup_film = nn.Sequential(
                nn.Linear(self.warmup_context_dim, 32), nn.Tanh(), nn.Linear(32, 2 * gru_input)
            )
            nn.init.zeros_(self.warmup_h0[-1].weight)
            nn.init.zeros_(self.warmup_h0[-1].bias)
            nn.init.zeros_(self.warmup_film[-1].weight)
            nn.init.zeros_(self.warmup_film[-1].bias)
            torch.set_rng_state(rng_before_warmup)
        head_input = self.hidden_size + self.bank_dim if self.ema_bank and self.ema_bank["where"] == "head" else self.hidden_size
        self.head_taps_dim = 0 if self.head_taps is None else len(self.head_taps["lags"]) * len(self.head_taps["columns"])
        self.head_taps_state_dim = 0 if self.head_taps is None else int(
            max(self.head_taps["lags"]) * len(self.head_taps["columns"]) + self.n_outputs
        )
        full_head_input = head_input + self.head_taps_dim + (self.n_outputs if self.head_taps is not None else 0)
        self.head_d = None
        self.head_s = None
        if self.head_split is not None:
            reference_head = nn.Linear(full_head_input, self.n_outputs)
            self.head_d = nn.Linear(full_head_input, 1)
            self.head_s = nn.Linear(full_head_input + self.hidden_size, 1)
            with torch.no_grad():
                self.head_d.weight.copy_(reference_head.weight[0:1] - reference_head.weight[1:2])
                self.head_d.bias.copy_(reference_head.bias[0:1] - reference_head.bias[1:2])
                self.head_s.weight.zero_()
                self.head_s.weight[:, :full_head_input].copy_(reference_head.weight[0:1] + reference_head.weight[1:2])
                self.head_s.bias.copy_(reference_head.bias[0:1] + reference_head.bias[1:2])
            self.head = None
        elif self.head_taps is not None:
            reference_head = nn.Linear(head_input, self.n_outputs)
            self.head = nn.Linear(full_head_input, self.n_outputs)
            with torch.no_grad():
                self.head.weight.zero_()
                self.head.weight[:, :head_input].copy_(reference_head.weight)
                self.head.bias.copy_(reference_head.bias)
        else:
            self.head = (
                FactorizedOutputHead(head_input, self.n_outputs)
                if self.head_config == "factorized"
                else nn.Linear(head_input, self.n_outputs)
            )
        self.tail_z = None
        self.tail_gate = None
        self.tail_residual = None
        if self.tail_head_config is not None:
            tail_hidden = self.tail_head_config["hidden"]
            self.tail_z = nn.Linear(self.hidden_size, tail_hidden)
            self.tail_gate = nn.Linear(tail_hidden, 1)
            self.tail_residual = nn.Linear(tail_hidden, self.n_outputs)
            nn.init.zeros_(self.tail_residual.weight)
            nn.init.zeros_(self.tail_residual.bias)
            gate_init = self.tail_head_config["gate_bias_init"]
            if gate_init == "prevalence":
                p = _TAIL_TRAIN_PREVALENCE
                gate_bias = float(np.log(p / (1.0 - p)))
            else:
                gate_bias = float(gate_init)
            nn.init.constant_(self.tail_gate.bias, gate_bias)

    @property
    def config(self) -> dict:
        out = {
            "architecture": "wnn33_explicit_gru",
            "n_features": self.n_features,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_outputs": self.n_outputs,
            "linear_before_reset": True,
        }
        if self.rnn != "gru":
            out["architecture"] = "wnn33_explicit_lstm"
            out["rnn"] = self.rnn
            out.pop("linear_before_reset")
        if self.input_transform is not None:
            out["input_transform"] = dict(self.input_transform)
        if self.input_embedding_config is not None:
            out["input_embedding"] = dict(self.input_embedding_config)
        if self.book_features is not None:
            out["book_features"] = dict(self.book_features)
        if self.warmup_context is not None:
            out["warmup_context"] = dict(self.warmup_context)
        if self.ema_bank is not None:
            out["ema_bank"] = dict(self.ema_bank)
        if self.output_ema is not None:
            out["output_ema"] = dict(self.output_ema)
        if self.tail_head_config is not None:
            out["tail_head"] = dict(self.tail_head_config)
        if self.event_coordinates is not None:
            out["event_coordinates"] = dict(self.event_coordinates)
        if self.cross_lag_config is not None:
            out["cross_lag"] = dict(self.cross_lag_config)
        if self.extra_inputs_config is not None:
            out["extra_inputs"] = dict(self.extra_inputs_config)
        if self.head_taps is not None:
            out["head_taps"] = dict(self.head_taps)
        if self.head_split is not None:
            out["head_split"] = dict(self.head_split)
        if self.head_config is not None:
            out["head"] = self.head_config
        return out

    @property
    def has_ema_bank(self) -> bool:
        return self.ema_bank is not None

    @property
    def has_output_ema(self) -> bool:
        return self.output_ema is not None

    @property
    def has_factorized_head(self) -> bool:
        return self.head_config == "factorized"

    @property
    def has_head_taps(self) -> bool:
        return self.head_taps is not None

    @property
    def has_head_split(self) -> bool:
        return self.head_split is not None

    @property
    def head_split_state_dim(self) -> int:
        return 0 if self.head_split is None else self.hidden_size

    def initial_head_taps_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor | None:
        if self.head_taps is None:
            return None
        return torch.zeros((int(batch_size), self.head_taps_state_dim), device=device, dtype=dtype or torch.float32)

    def initial_head_split_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor | None:
        if self.head_split is None:
            return None
        return torch.zeros((int(batch_size), self.hidden_size), device=device, dtype=dtype or torch.float32)

    @property
    def head_parameter_count(self) -> int:
        modules = [self.head] if self.head is not None else [self.head_d, self.head_s]
        return int(sum(parameter.numel() for module in modules if module is not None for parameter in module.parameters()))

    @property
    def output_ema_alpha(self) -> torch.Tensor | None:
        if self.output_ema_a is None:
            return None
        alpha = torch.sigmoid(self.output_ema_a)
        return alpha if self.output_ema["per_target"] else alpha.expand(self.n_outputs)

    def _output_ema_state(self, y_prev: torch.Tensor | None, batch: int, reference: torch.Tensor) -> torch.Tensor:
        if not self.has_output_ema:
            raise ValueError("se solicitó y_prev para un modelo sin model.output_ema")
        if y_prev is None:
            return reference.new_zeros((batch, self.n_outputs))
        expected = (batch, self.n_outputs)
        if tuple(y_prev.shape) != expected:
            raise ValueError(f"y_prev debe tener forma {expected}, recibido {tuple(y_prev.shape)}")
        return y_prev

    def _apply_output_ema(self, base: torch.Tensor, y_prev: torch.Tensor | None):
        if not self.has_output_ema:
            return base, None
        previous = self._output_ema_state(y_prev, base.shape[0], base)
        alpha = self.output_ema_alpha.to(dtype=base.dtype, device=base.device)
        prediction = alpha * base + (1.0 - alpha) * previous
        return prediction, prediction

    @property
    def has_event_coordinates(self) -> bool:
        return self.event_coordinates is not None

    @property
    def has_cross_lag(self) -> bool:
        return self.cross_lag is not None

    @property
    def cross_lag_state_dim(self) -> int:
        return 0 if self.cross_lag is None else self.cross_lag.state_dim

    def initial_cross_lag_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor | None:
        if self.cross_lag is None:
            return None
        return self.cross_lag.initial_state(batch_size, device=device, dtype=dtype)

    @property
    def has_extra_inputs(self) -> bool:
        return self.extra_inputs is not None

    @property
    def has_book_features(self) -> bool:
        return self.book_features is not None

    @property
    def has_warmup_context(self) -> bool:
        return self.warmup_context is not None

    @property
    def warmup_state_dim(self) -> int:
        return _WARMUP_STATE_DIM if self.has_warmup_context else 0

    @property
    def extra_state_shapes(self) -> tuple[tuple[int, ...], ...]:
        return () if self.extra_inputs is None else self.extra_inputs.state_shapes

    def initial_extra_state(self, batch_size: int, *, device=None, dtype=None):
        if self.extra_inputs is None:
            return None
        return self.extra_inputs.initial_state(batch_size, device=device, dtype=dtype)

    @property
    def event_state_dim(self) -> int:
        return _EVENT_STATE_DIM if self.has_event_coordinates else 0

    @property
    def has_tail_head(self) -> bool:
        return self.tail_head_config is not None

    @property
    def tail_parameter_count(self) -> int:
        return 0 if self.tail_head_config is None else int(
            sum(p.numel() for module in (self.tail_z, self.tail_gate, self.tail_residual) for p in module.parameters())
        )

    @property
    def tail_bytes_fp32(self) -> int:
        return self.tail_parameter_count * 4

    def _transform_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_transform is None:
            return x
        center = self.input_center.to(dtype=x.dtype, device=x.device)
        scale = self.input_scale.to(dtype=x.dtype, device=x.device)
        normalized = (x - center) / scale
        if self.input_transform["kind"] in {"robust_tanh", "standardize_tanh"}:
            soft_clip = float(self.input_transform["soft_clip"])
            return soft_clip * torch.tanh(normalized / soft_clip)
        return normalized

    def _embed_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_embedding is None:
            return x
        return self.input_embedding(x)

    def _book_step(self, x: torch.Tensor) -> torch.Tensor | None:
        if not self.has_book_features:
            return None
        derived = _book_features_step(x)
        center = self.book_feature_center.to(dtype=x.dtype, device=x.device)
        scale = self.book_feature_scale.to(dtype=x.dtype, device=x.device)
        return (derived - center) / scale

    def _film(self, values: torch.Tensor, context: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        if not self.has_warmup_context or self.warmup_context["inject"] not in {"film", "both"}:
            return values
        modulation = self.warmup_film(context)
        gamma, beta = modulation.chunk(2, dim=-1)
        result = values * (1.0 + gamma) + beta
        return torch.where(active.unsqueeze(-1), result, values)

    def _h0_with_context(self, h, context: torch.Tensor, inject: torch.Tensor):
        if not self.has_warmup_context or self.warmup_context["inject"] not in {"h0", "both"} or not bool(inject.any()):
            return h
        if h is None:
            h = context.new_zeros((self.n_layers, context.shape[0], self.hidden_size))
        pieces = torch.split(self.warmup_h0(context), self.d_models, dim=-1)
        delta = torch.stack([piece for piece in pieces], dim=0)
        mask = inject.to(dtype=delta.dtype).view(1, -1, 1)
        return h + delta * mask

    @property
    def is_lstm(self) -> bool:
        return self.rnn == "lstm"

    @property
    def state_widths(self) -> tuple[int, ...]:
        factor = 2 if self.is_lstm else 1
        return tuple(factor * width for width in self.d_models)

    @classmethod
    def from_native(cls, model: WNN33GRUForecaster) -> "ExplicitWNN33GRUForecaster":
        """Copia un ``WNN33GRUForecaster`` sin cambiar sus pesos ni su estado inicial."""
        explicit = cls(
            model.n_features,
            model.d_model,
            model.n_layers,
            model.n_outputs,
            model.ema_bank,
            model.input_transform,
            model.input_embedding_config,
            model.tail_head_config,
            model.event_coordinates,
            model.cross_lag_config,
            model.output_ema,
            model.extra_inputs_config,
            model.head_taps,
            model.head_split,
            model.head_config,
            model.book_features,
            model.warmup_context,
            getattr(model, "rnn", "gru"),
        )
        with torch.no_grad():
            for layer in range(model.n_layers):
                # PyTorch: r,z,n (GRU) o i,f,g,o (LSTM). Se copian las filas completas; el forward las reordena semánticamente.
                native_layer = model.gru[layer] if model.has_heterogeneous_d_model else model.gru
                suffix = "0" if model.has_heterogeneous_d_model else str(layer)
                explicit.input_linears[layer].weight.copy_(getattr(native_layer, f"weight_ih_l{suffix}"))
                explicit.input_linears[layer].bias.copy_(getattr(native_layer, f"bias_ih_l{suffix}"))
                explicit.hidden_linears[layer].weight.copy_(getattr(native_layer, f"weight_hh_l{suffix}"))
                explicit.hidden_linears[layer].bias.copy_(getattr(native_layer, f"bias_hh_l{suffix}"))
            if model.head is not None:
                explicit.head.load_state_dict(model.head.state_dict())
            else:
                explicit.head_d.load_state_dict(model.head_d.state_dict())
                explicit.head_s.load_state_dict(model.head_s.state_dict())
            if model.tail_head_config is not None:
                explicit.tail_z.load_state_dict(model.tail_z.state_dict())
                explicit.tail_gate.load_state_dict(model.tail_gate.state_dict())
                explicit.tail_residual.load_state_dict(model.tail_residual.state_dict())
            if model.ema_bank is not None:
                explicit.bank_proj.load_state_dict(model.bank_proj.state_dict())
                explicit.ema_decays.copy_(model.ema_decays)
            if model.output_ema is not None:
                explicit.output_ema_a.copy_(model.output_ema_a)
            if model.input_transform is not None:
                explicit.input_center.copy_(model.input_center)
                explicit.input_scale.copy_(model.input_scale)
            if model.input_embedding is not None:
                explicit.input_embedding.load_state_dict(model.input_embedding.state_dict())
            if model.book_features is not None:
                explicit.book_feature_center.copy_(model.book_feature_center)
                explicit.book_feature_scale.copy_(model.book_feature_scale)
            if model.warmup_context is not None:
                explicit.warmup_h0.load_state_dict(model.warmup_h0.state_dict())
                explicit.warmup_film.load_state_dict(model.warmup_film.state_dict())
            if model.event_coordinates is not None:
                explicit.event_center.copy_(model.event_center)
                explicit.event_scale.copy_(model.event_scale)
                explicit.event_summary_decay.copy_(model.event_summary_decay)
                explicit.event_variance_decay.copy_(model.event_variance_decay)
                explicit.event_vol_decays.copy_(model.event_vol_decays)
            if model.cross_lag is not None:
                explicit.cross_lag.load_state_dict(model.cross_lag.state_dict())
        return explicit

    def _bank_step(self, features: torch.Tensor, bank: torch.Tensor | None):
        if self.ema_bank is None:
            return None
        proj = self.bank_proj(features)
        if bank is None:
            bank = torch.zeros((features.shape[0], self.bank_count, self.ema_bank["proj"]), dtype=features.dtype, device=features.device)
        decay = self.ema_decays.to(dtype=features.dtype, device=features.device).view(1, -1, 1)
        return decay * bank + (1.0 - decay) * proj.unsqueeze(1)

    def _context(self, hidden: torch.Tensor, bank: torch.Tensor | None):
        if self.ema_bank is not None and self.ema_bank["where"] == "head":
            return torch.cat([hidden, bank.reshape(bank.shape[0], -1)], dim=-1)
        return hidden

    def _split_head_taps_state(self, state: torch.Tensor | None, batch: int, reference: torch.Tensor):
        if self.head_taps is None:
            return None, None
        if state is None:
            state = self.initial_head_taps_state(batch, device=reference.device, dtype=reference.dtype)
        expected = (batch, self.head_taps_state_dim)
        if tuple(state.shape) != expected:
            raise ValueError(f"head_taps_state debe tener forma {expected}, recibido {tuple(state.shape)}")
        max_lag = max(self.head_taps["lags"])
        n_columns = len(self.head_taps["columns"])
        buffer_dim = max_lag * n_columns
        return state[:, :buffer_dim].reshape(batch, max_lag, n_columns), state[:, buffer_dim:]

    def _head_taps_step(self, features: torch.Tensor, state: torch.Tensor | None):
        if self.head_taps is None:
            return None, None, None
        buffer, ema0 = self._split_head_taps_state(state, features.shape[0], features)
        columns = torch.as_tensor(self.head_taps["columns"], device=features.device, dtype=torch.long)
        lags = torch.as_tensor(self.head_taps["lags"], device=features.device, dtype=torch.long)
        max_lag = max(self.head_taps["lags"])
        taps = buffer[:, max_lag - lags].reshape(features.shape[0], -1)
        next_buffer = torch.cat((buffer[:, 1:], features.index_select(-1, columns).unsqueeze(1)), dim=1)
        return taps, next_buffer.reshape(features.shape[0], -1), ema0

    def _head_prediction(self, context: torch.Tensor, slow_hidden: torch.Tensor | None = None) -> torch.Tensor:
        if self.head_split is not None:
            if slow_hidden is None:
                raise ValueError("head_split requiere la EMA lenta de h")
            difference = self.head_d(context)
            sum_value = self.head_s(torch.cat((context, slow_hidden), dim=-1))
            return torch.cat(((sum_value + difference) * 0.5, (sum_value - difference) * 0.5), dim=-1)
        if self.has_factorized_head:
            return self.head(context)[0]
        return self.head(context)

    def _tail_prediction(self, hidden: torch.Tensor, base: torch.Tensor):
        if self.tail_head_config is None:
            return base
        z = torch.nn.functional.silu(self.tail_z(hidden))
        gate = torch.sigmoid(self.tail_gate(z))
        return base + gate * self.tail_residual(z)

    def _state_list(self, h0, batch: int, reference: torch.Tensor):
        if h0 is None:
            return [torch.zeros((batch, width), dtype=reference.dtype, device=reference.device) for width in self.d_models]
        if not isinstance(h0, (tuple, list)) or len(h0) != self.n_layers:
            raise ValueError("el estado de una GRU heterogénea debe ser una tupla con un tensor por capa")
        states = []
        for layer, (state, width) in enumerate(zip(h0, self.d_models)):
            expected = (batch, width)
            if tuple(state.shape) != expected:
                raise ValueError(f"h0_{layer} debe tener forma {expected}, recibido {tuple(state.shape)}")
            states.append(state)
        return states

    def _forward_states(
        self,
        features: torch.Tensor,
        states,
        bank: torch.Tensor | None = None,
        event_state: torch.Tensor | None = None,
        cross_lag_state: torch.Tensor | None = None,
        extra_state=None,
        y_prev: torch.Tensor | None = None,
        warmup_state=None,
        head_taps_state: torch.Tensor | None = None,
        head_split_state: torch.Tensor | None = None,
    ):
        event_features, next_event_state = _event_step_impl(self, features, event_state)
        if self.has_cross_lag:
            cross_features, next_cross_lag_state = self.cross_lag.step(features, cross_lag_state)
        else:
            cross_features, next_cross_lag_state = None, None
        if self.has_extra_inputs:
            extra_features, next_extra_state = self.extra_inputs.step(features, extra_state)
        else:
            extra_features, next_extra_state = None, None
        if self.has_warmup_context:
            warmup_context, next_warmup_state, warmup_active, warmup_inject = _warmup_step_impl(self, features, warmup_state)
        else:
            warmup_context, next_warmup_state, warmup_active, warmup_inject = None, None, None, None
        raw_features = features
        tap_features = self._transform_inputs(raw_features) if self.has_head_taps else None
        features = self._transform_inputs(self._embed_inputs(raw_features))
        next_bank = self._bank_step(features, bank)
        x = features
        if self.ema_bank is not None and self.ema_bank["where"] == "input":
            x = torch.cat([x, next_bank.reshape(features.shape[0], -1)], dim=-1)
        if self.has_event_coordinates:
            x = torch.cat([x, event_features], dim=-1)
        if self.has_cross_lag:
            x = torch.cat([x, cross_features], dim=-1)
        if self.has_extra_inputs:
            x = torch.cat([x, extra_features], dim=-1)
        if self.has_book_features:
            x = torch.cat([x, self._book_step(features)], dim=-1)
        if self.has_warmup_context:
            x = self._film(x, warmup_context, warmup_active)
            if self.warmup_context["inject"] in {"h0", "both"}:
                pieces = torch.split(self.warmup_h0(warmup_context), self.d_models, dim=-1)
                mask = warmup_inject.to(dtype=features.dtype).unsqueeze(-1)
                states = [state + piece * mask for state, piece in zip(states, pieces)]
        next_hidden = []
        for layer, (input_linear, hidden_linear) in enumerate(zip(self.input_linears, self.hidden_linears)):
            if self.rnn == "lstm":
                # nn.LSTM: gates i,f,g,o; estado por capa = cat(h, c) de ancho 2d.
                width = self.d_models[layer]
                h_prev = states[layer][..., :width]
                c_prev = states[layer][..., width:]
                gates = input_linear(x) + hidden_linear(h_prev)
                gate_i, gate_f, gate_g, gate_o = gates.chunk(4, dim=-1)
                c_next = torch.sigmoid(gate_f) * c_prev + torch.sigmoid(gate_i) * torch.tanh(gate_g)
                x = torch.sigmoid(gate_o) * torch.tanh(c_next)
                next_hidden.append(torch.cat((x, c_next), dim=-1))
                continue
            h_prev = states[layer]
            input_gates = input_linear(x)
            hidden_gates = hidden_linear(h_prev)
            # nn.GRU usa r,z,n; ONNX GRU documenta z,r,h. Los nombres dejan visible el reordenamiento.
            input_r, input_z, input_n = input_gates.chunk(3, dim=-1)
            hidden_r, hidden_z, hidden_n = hidden_gates.chunk(3, dim=-1)
            reset = torch.sigmoid(input_r + hidden_r)
            update = torch.sigmoid(input_z + hidden_z)
            candidate = torch.tanh(input_n + reset * hidden_n)
            x = (1.0 - update) * candidate + update * h_prev
            next_hidden.append(x)
        context = self._context(x, next_bank)
        tap_values, next_tap_buffer, tap_ema0 = self._head_taps_step(tap_features, head_taps_state) if self.has_head_taps else (None, None, None)
        if self.has_head_split:
            if head_split_state is None:
                head_split_state = self.initial_head_split_state(x.shape[0], device=x.device, dtype=x.dtype)
            slow_hidden = (1.0 - 1.0 / float(self.head_split["tau"])) * head_split_state + (1.0 / float(self.head_split["tau"])) * x
            next_split_state = slow_hidden
        else:
            slow_hidden = None
            next_split_state = None
        if self.has_head_taps:
            base = self._head_prediction(torch.cat((context, tap_values, tap_ema0), dim=-1))
            next_tap_ema = torch.as_tensor(self.head_taps["pred_ema"], dtype=base.dtype, device=base.device) * base + (1.0 - float(self.head_taps["pred_ema"])) * tap_ema0
            next_tap_state = torch.cat((next_tap_buffer, next_tap_ema), dim=-1)
        else:
            base = self._head_prediction(context, slow_hidden=slow_hidden)
            next_tap_state = None
        prediction = self._tail_prediction(x, base)
        prediction, y_next = self._apply_output_ema(prediction, y_prev)
        return prediction, next_hidden, y_next, next_bank, next_event_state, next_cross_lag_state, next_extra_state, next_warmup_state, next_tap_state, next_split_state

    def forward(
        self,
        features: torch.Tensor,
        h0: torch.Tensor,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        cross_lag_state0: torch.Tensor | None = None,
        y_prev: torch.Tensor | None = None,
        extra_state0=None,
        warmup_state0=None,
        head_taps_state0: torch.Tensor | None = None,
        head_split_state0: torch.Tensor | None = None,
    ):
        """Ejecuta un paso con ``features=(B,D)`` y ``h0=(L,B,H)``."""
        if self.has_output_ema and y_prev is None and bank0 is not None and bank0.ndim == 2:
            if tuple(bank0.shape) == (features.shape[0], self.n_outputs) and event_state0 is None and cross_lag_state0 is None:
                y_prev, bank0 = bank0, None
        hidden_states = (
            self._state_list(h0, features.shape[0], features)
            if self.has_heterogeneous_d_model
            else [h0[layer] for layer in range(self.n_layers)]
        )
        prediction, next_hidden, y_next, next_bank, next_event_state, next_cross_lag_state, next_extra_state, next_warmup_state, next_tap_state, next_split_state = self._forward_states(
            features, hidden_states, bank0, event_state0, cross_lag_state0, extra_state0, y_prev, warmup_state0, head_taps_state0, head_split_state0
        )
        result = [prediction, tuple(next_hidden) if self.has_heterogeneous_d_model else torch.stack(next_hidden, dim=0)]
        if self.has_output_ema:
            result.append(y_next)
        if self.ema_bank is not None:
            result.append(next_bank)
        if self.has_event_coordinates:
            result.append(next_event_state)
        if self.has_cross_lag:
            result.append(next_cross_lag_state)
        if self.has_extra_inputs:
            result.append(next_extra_state)
        if self.has_warmup_context:
            result.append(next_warmup_state)
        if self.has_head_taps:
            result.append(next_tap_state)
        if self.has_head_split:
            result.append(next_split_state)
        return tuple(result)

    def forward_separate(self, features: torch.Tensor, *hidden: torch.Tensor):
        """Versión de exportación con un estado de entrada/salida independiente por capa."""
        extra_count = len(self.extra_state_shapes)
        expected = self.n_layers + int(self.has_output_ema) + self.bank_count + (1 if self.has_event_coordinates else 0) + (1 if self.has_cross_lag else 0) + extra_count + int(self.has_warmup_context) + int(self.has_head_taps) + int(self.has_head_split)
        if len(hidden) != expected:
            raise ValueError(f"se esperaban {expected} estados, recibidos {len(hidden)}")
        hidden_states = hidden[: self.n_layers]
        y_offset = self.n_layers
        y_prev = hidden[y_offset] if self.has_output_ema else None
        y_offset += int(self.has_output_ema)
        bank = (
            torch.stack(hidden[y_offset : y_offset + self.bank_count], dim=1)
            if self.ema_bank is not None
            else None
        )
        event_offset = y_offset + self.bank_count
        event_state = hidden[event_offset] if self.has_event_coordinates else None
        cross_offset = event_offset + (1 if self.has_event_coordinates else 0)
        cross_lag_state = hidden[cross_offset] if self.has_cross_lag else None
        extra_offset = cross_offset + (1 if self.has_cross_lag else 0)
        extra_state = tuple(hidden[extra_offset : extra_offset + extra_count]) if self.has_extra_inputs else None
        warmup_offset = extra_offset + extra_count
        warmup_state = hidden[warmup_offset] if self.has_warmup_context else None
        tap_offset = warmup_offset + int(self.has_warmup_context)
        head_taps_state = hidden[tap_offset] if self.has_head_taps else None
        split_offset = tap_offset + int(self.has_head_taps)
        head_split_state = hidden[split_offset] if self.has_head_split else None
        prediction, next_hidden, y_next, next_bank, next_event_state, next_cross_lag_state, next_extra_state, next_warmup_state, next_tap_state, next_split_state = self._forward_states(
            features, hidden_states, bank, event_state, cross_lag_state, extra_state, y_prev, warmup_state, head_taps_state, head_split_state
        )
        result = [prediction, tuple(next_hidden)]
        if self.has_output_ema:
            result.append(y_next)
        if self.ema_bank is not None:
            result.append(tuple(next_bank[:, index] for index in range(self.bank_count)))
        if self.has_event_coordinates:
            result.append(next_event_state)
        if self.has_cross_lag:
            result.append(next_cross_lag_state)
        if self.has_extra_inputs:
            result.append(next_extra_state)
        if self.has_warmup_context:
            result.append(next_warmup_state)
        if self.has_head_taps:
            result.append(next_tap_state)
        if self.has_head_split:
            result.append(next_split_state)
        return tuple(result)

    def step(
        self,
        features: torch.Tensor,
        h0: torch.Tensor,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        cross_lag_state: torch.Tensor | None = None,
        y_prev: torch.Tensor | None = None,
        extra_state=None,
        warmup_state=None,
        head_taps_state: torch.Tensor | None = None,
        head_split_state: torch.Tensor | None = None,
    ):
        if self.has_output_ema and y_prev is None and bank0 is not None and bank0.ndim == 2:
            if tuple(bank0.shape) == (features.shape[0], self.n_outputs) and event_state0 is None and cross_lag_state is None:
                y_prev, bank0 = bank0, None
        return self.forward(features, h0, bank0, event_state0, cross_lag_state, y_prev, extra_state, warmup_state, head_taps_state, head_split_state)


class BatchedEnsembleGRU(nn.Module):
    """Celda explícita que ejecuta varios miembros en un solo paso vectorizado.

    El estado público es ``(L, N, H)``: el primer eje es la capa y el segundo el miembro. Para cada capa se
    mantienen las matrices de entrada y recurrentes como ``(N, 3H, I)`` y ``(N, 3H, H)``. El camino ``folded``
    aplana el eje de miembros a ``(N * 3H, I)``/``(N * 3H, H)`` para que ONNX Runtime vea un único MatMul 2-D.

    La forma stateful de WNN33 tiene lote 1 por diseño. Mantener el estado como ``(L, N, H)`` evita agregar un
    eje de batch artificial al contrato online y hace que el grafo exportado sea directamente consumible por la
    plantilla de envío.
    """

    def __init__(self, members: list[ExplicitWNN33GRUForecaster], folded: bool = False):
        super().__init__()
        if not members:
            raise ValueError("BatchedEnsembleGRU requiere al menos un miembro")
        if any(member.has_ema_bank for member in members):
            raise ValueError("BatchedEnsembleGRU todavía no admite bancos EMA")
        first = members[0]
        if any(getattr(member, "rnn", "gru") != "gru" for member in members):
            raise ValueError("BatchedEnsembleGRU no admite model.rnn=lstm")
        if any(member.has_heterogeneous_d_model for member in members):
            raise ValueError("BatchedEnsembleGRU no admite d_model heterogéneo")
        if any(member.has_factorized_head for member in members):
            raise ValueError("BatchedEnsembleGRU no admite model.head=factorized")
        if any(
            (member.n_features, member.d_models, member.n_layers, member.n_outputs)
            != (first.n_features, first.d_models, first.n_layers, first.n_outputs)
            for member in members[1:]
        ):
            raise ValueError("todos los miembros deben compartir n_features, d_model, n_layers y n_outputs")
        self.n_members = len(members)
        self.n_features = first.n_features
        self.d_model = first.d_models[-1]
        self.n_layers = first.n_layers
        self.n_outputs = first.n_outputs
        self.input_transform = first.input_transform
        self.tail_head_config = first.tail_head_config
        self.event_coordinates = first.event_coordinates
        if any(member.tail_head_config != self.tail_head_config for member in members[1:]):
            raise ValueError("todos los miembros deben compartir tail_head")
        if any(member.input_transform != self.input_transform for member in members[1:]):
            raise ValueError("todos los miembros deben compartir input_transform")
        if any(member.event_coordinates != self.event_coordinates for member in members[1:]):
            raise ValueError("todos los miembros deben compartir event_coordinates")
        if self.input_transform is None:
            self.register_buffer("input_center", torch.empty(0), persistent=False)
            self.register_buffer("input_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer("input_center", first.input_center.detach().clone(), persistent=True)
            self.register_buffer("input_scale", first.input_scale.detach().clone(), persistent=True)
        self.event_dim = _EVENT_FEATURES if self.event_coordinates is not None else 0
        self.event_threshold_z = 1.0 if self.event_coordinates is None else float(self.event_coordinates["threshold_z"])
        if self.event_coordinates is None:
            self.register_buffer("event_center", torch.empty(0), persistent=False)
            self.register_buffer("event_scale", torch.empty(0), persistent=False)
            self.register_buffer("event_summary_decay", torch.empty(0), persistent=False)
            self.register_buffer("event_variance_decay", torch.empty(0), persistent=False)
            self.register_buffer("event_vol_decays", torch.empty(0), persistent=False)
        else:
            self.register_buffer("event_center", first.event_center.detach().clone(), persistent=True)
            self.register_buffer("event_scale", first.event_scale.detach().clone(), persistent=True)
            self.register_buffer("event_summary_decay", first.event_summary_decay.detach().clone(), persistent=True)
            self.register_buffer("event_variance_decay", first.event_variance_decay.detach().clone(), persistent=True)
            self.register_buffer("event_vol_decays", first.event_vol_decays.detach().clone(), persistent=True)
        self.folded = bool(folded)
        self.input_weights = nn.ParameterList()
        self.input_biases = nn.ParameterList()
        self.hidden_weights = nn.ParameterList()
        self.hidden_biases = nn.ParameterList()
        with torch.no_grad():
            for layer in range(self.n_layers):
                input_weight = torch.stack([member.input_linears[layer].weight for member in members], dim=0).clone()
                input_bias = torch.stack([member.input_linears[layer].bias for member in members], dim=0).clone()
                hidden_weight = torch.stack([member.hidden_linears[layer].weight for member in members], dim=0).clone()
                hidden_bias = torch.stack([member.hidden_linears[layer].bias for member in members], dim=0).clone()
                if self.folded:
                    input_weight = input_weight.reshape(self.n_members * 3 * self.d_model, -1)
                    input_bias = input_bias.reshape(self.n_members * 3 * self.d_model)
                    hidden_weight = hidden_weight.reshape(self.n_members * 3 * self.d_model, self.d_model)
                    hidden_bias = hidden_bias.reshape(self.n_members * 3 * self.d_model)
                self.input_weights.append(nn.Parameter(input_weight))
                self.input_biases.append(nn.Parameter(input_bias))
                self.hidden_weights.append(nn.Parameter(hidden_weight))
                self.hidden_biases.append(nn.Parameter(hidden_bias))
            head_weight = torch.stack([member.head.weight for member in members], dim=0).clone()
            head_bias = torch.stack([member.head.bias for member in members], dim=0).clone()
            if self.folded:
                head_weight = head_weight.reshape(self.n_members * self.n_outputs, self.d_model)
                head_bias = head_bias.reshape(self.n_members * self.n_outputs)
            self.head_weight = nn.Parameter(head_weight)
            self.head_bias = nn.Parameter(head_bias)
            self.tail_z = nn.ModuleList()
            self.tail_gate = nn.ModuleList()
            self.tail_residual = nn.ModuleList()
            if self.tail_head_config is not None:
                for member in members:
                    z = nn.Linear(self.d_model, self.tail_head_config["hidden"])
                    gate = nn.Linear(self.tail_head_config["hidden"], 1)
                    residual = nn.Linear(self.tail_head_config["hidden"], self.n_outputs)
                    z.load_state_dict(member.tail_z.state_dict())
                    gate.load_state_dict(member.tail_gate.state_dict())
                    residual.load_state_dict(member.tail_residual.state_dict())
                    self.tail_z.append(z)
                    self.tail_gate.append(gate)
                    self.tail_residual.append(residual)

    @classmethod
    def from_native(cls, models: list[WNN33GRUForecaster], folded: bool = False) -> "BatchedEnsembleGRU":
        """Construye la celda desde checkpoints nativos sin conservar submódulos por miembro."""
        return cls([ExplicitWNN33GRUForecaster.from_native(model).eval() for model in models], folded=folded).eval()

    @property
    def config(self) -> dict:
        out = {
            "architecture": "wnn33_batched_ensemble_gru",
            "n_features": self.n_features,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_outputs": self.n_outputs,
            "ensemble_n": self.n_members,
            "ensemble_layout": "folded" if self.folded else "batched",
            "linear_before_reset": True,
        }
        if self.input_transform is not None:
            out["input_transform"] = dict(self.input_transform)
        if self.tail_head_config is not None:
            out["tail_head"] = dict(self.tail_head_config)
        if self.event_coordinates is not None:
            out["event_coordinates"] = dict(self.event_coordinates)
        return out

    def _transform_inputs(self, features: torch.Tensor) -> torch.Tensor:
        if self.input_transform is None:
            return features
        center = self.input_center.to(dtype=features.dtype, device=features.device)
        scale = self.input_scale.to(dtype=features.dtype, device=features.device)
        normalized = (features - center) / scale
        if self.input_transform["kind"] in {"robust_tanh", "standardize_tanh"}:
            soft_clip = float(self.input_transform["soft_clip"])
            return soft_clip * torch.tanh(normalized / soft_clip)
        return normalized

    @property
    def has_event_coordinates(self) -> bool:
        return self.event_coordinates is not None

    @property
    def event_state_dim(self) -> int:
        return _EVENT_STATE_DIM if self.has_event_coordinates else 0

    def _gates(self, x: torch.Tensor, h_prev: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcula las dos proyecciones de una capa, preservando un único operador por matriz."""
        if self.folded:
            input_weight = self.input_weights[layer]
            hidden_weight = self.hidden_weights[layer]
            input_bias = self.input_biases[layer].reshape(self.n_members, 1, -1)
            hidden_bias = self.hidden_biases[layer].reshape(self.n_members, 1, -1)
            # En la primera capa todos los miembros reciben el mismo x: aquí el plegado sí reduce la
            # proyección a un único MatMul 2-D. En capas posteriores x ya es miembro-específico y se
            # reinterpreta la misma matriz plegada como un peso batched para no fabricar productos cruzados.
            if layer == 0:
                input_gates = torch.matmul(x[0], input_weight.transpose(0, 1)).reshape(self.n_members, 1, -1)
            else:
                input_gates = torch.matmul(x, input_weight.reshape(self.n_members, 3 * self.d_model, -1).transpose(1, 2))
            hidden_gates = torch.matmul(
                h_prev, hidden_weight.reshape(self.n_members, 3 * self.d_model, self.d_model).transpose(1, 2)
            )
            return input_gates + input_bias, hidden_gates + hidden_bias
        input_gates = torch.matmul(x, self.input_weights[layer].transpose(1, 2))
        hidden_gates = torch.matmul(h_prev, self.hidden_weights[layer].transpose(1, 2))
        return input_gates + self.input_biases[layer].unsqueeze(1), hidden_gates + self.hidden_biases[layer].unsqueeze(1)

    @property
    def has_tail_head(self) -> bool:
        return self.tail_head_config is not None

    @property
    def tail_parameter_count(self) -> int:
        return 0 if self.tail_head_config is None else int(sum(p.numel() for module in self.tail_z for p in module.parameters())
            + sum(p.numel() for module in self.tail_gate for p in module.parameters())
            + sum(p.numel() for module in self.tail_residual for p in module.parameters()))

    @property
    def tail_bytes_fp32(self) -> int:
        return self.tail_parameter_count * 4

    def forward(self, features: torch.Tensor, h0: torch.Tensor, event_state0: torch.Tensor | None = None):
        """Ejecuta un paso con ``features=(1,D)`` y ``h0=(L,N,H)``."""
        if features.ndim != 2 or h0.ndim != 3:
            raise ValueError("BatchedEnsembleGRU requiere features=(1,D) y h0=(L,N,H)")
        event_features, next_event_state = _event_step_impl(self, features, event_state0)
        x = self._transform_inputs(features)
        if self.has_event_coordinates:
            x = torch.cat([x, event_features], dim=-1)
        x = x.unsqueeze(0).expand(self.n_members, -1, -1)
        next_hidden = []
        for layer in range(self.n_layers):
            h_prev = h0[layer].unsqueeze(1)
            input_gates, hidden_gates = self._gates(x, h_prev, layer)
            input_r, input_z, input_n = input_gates.chunk(3, dim=-1)
            hidden_r, hidden_z, hidden_n = hidden_gates.chunk(3, dim=-1)
            reset = torch.sigmoid(input_r + hidden_r)
            update = torch.sigmoid(input_z + hidden_z)
            candidate = torch.tanh(input_n + reset * hidden_n)
            x = (1.0 - update) * candidate + update * h_prev
            next_hidden.append(x[:, 0])
        if self.folded:
            head = torch.matmul(
                x, self.head_weight.reshape(self.n_members, self.n_outputs, self.d_model).transpose(1, 2)
            ) + self.head_bias.reshape(self.n_members, 1, self.n_outputs)
        else:
            head = torch.matmul(x, self.head_weight.transpose(1, 2)) + self.head_bias.unsqueeze(1)
        if self.tail_head_config is not None:
            tail_predictions = []
            for member in range(self.n_members):
                z = torch.nn.functional.silu(self.tail_z[member](x[member]))
                gate = torch.sigmoid(self.tail_gate[member](z))
                tail_predictions.append(head[member] + gate * self.tail_residual[member](z))
            head = torch.stack(tail_predictions, dim=0)
        prediction = head.mean(dim=0)
        if self.has_event_coordinates:
            return prediction, torch.stack(next_hidden, dim=0), next_event_state
        return prediction, torch.stack(next_hidden, dim=0)

    def step(self, features: torch.Tensor, h0: torch.Tensor, event_state0: torch.Tensor | None = None):
        return self.forward(features, h0, event_state0)


def save_checkpoint(model: nn.Module, path: str | Path, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": model.config, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    # WNN33 puede guardar además la configuración completa de entrenamiento bajo ``config`` sin perder la
    # configuración estructural necesaria para reconstruir el modelo.
    if "config" in extra:
        payload["model_config"] = payload["config"]
    payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> nn.Module:
    # El payload propio sólo tiene tensores, dicts, listas, str y números: entra con weights_only=True (sin pickle
    # arbitrario). Se cae a False sólo si un checkpoint viejo lo exige.
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    model_cfg = dict(payload.get("model_config", payload["config"]))
    architecture = model_cfg.pop("architecture", None)
    if architecture == "wnn33_direct_gru":
        model_class = WNN33GRUForecaster
    elif architecture == "wnn33_stride4":
        model_class = Stride4GRUForecaster
    elif architecture == "wnn33_min_gru":
        model_class = MinGRUForecaster
    elif architecture == "wnn33_cached_tcn":
        model_class = CachedTCN
    elif architecture == "wnn33_lag_mlp":
        model_class = LagMLP
    elif architecture == "wnn33_hybrid":
        # Constructor 43 (E101/E103): apilado híbrido; import diferido (hybrid.py importa de este módulo).
        from .hybrid import HybridStackForecaster as model_class
    elif architecture == "wnn33_attention":  # constructor 44 (E102/E103)
        from .attention import WNN33AttentionForecaster as model_class
    else:
        model_class = CausalGRUForecaster
    model = model_class(**model_cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
