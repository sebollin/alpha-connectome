"""Interacciones bilineales entre instrumentos con retardos causales.

El módulo mantiene una línea de retardos explícita en un segundo tensor de estado.
La representación es deliberadamente simple: ``prev_source`` permite formar la
diferencia del paso actual y una FIFO de 64 diferencias conserva exactamente los
retardos 1, 4, 16 y 64. Así, ``forward`` y ``step`` comparten la misma transición
y el estado se puede transportar en un grafo ONNX.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


N_INSTRUMENT_CHANNELS = 44
MAX_LAG = 64
DEFAULT_LAGS = (1, 4, 16, 64)
_DIRECTION_STATE_DIM = N_INSTRUMENT_CHANNELS + MAX_LAG * N_INSTRUMENT_CHANNELS + 1


def normalize_extra_inputs_config(value: dict | None, n_features: int = 112) -> dict | None:
    """Valida las entradas causales auxiliares del alumno WNN33."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("model.extra_inputs debe ser null o un mapa")
    allowed = {"pos", "lags", "ema", "event_clock"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"extra_inputs tiene claves desconocidas: {unknown}")

    def feature_list(raw, name: str) -> list[int]:
        if not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError(f"extra_inputs.{name}.features debe ser una lista no vacía")
        features = [int(item) for item in raw]
        if len(features) != len(set(features)) or any(item < 0 or item >= int(n_features) for item in features):
            raise ValueError(f"extra_inputs.{name}.features contiene índices inválidos o repetidos")
        return features

    result: dict = {"pos": bool(value.get("pos", False))}
    raw_lags = value.get("lags")
    if raw_lags is not None:
        if not isinstance(raw_lags, dict):
            raise ValueError("extra_inputs.lags debe ser un mapa")
        unknown_lags = sorted(set(raw_lags) - {"features", "steps"})
        if unknown_lags:
            raise ValueError(f"extra_inputs.lags tiene claves desconocidas: {unknown_lags}")
        features = feature_list(raw_lags.get("features"), "lags")
        raw_steps = raw_lags.get("steps")
        if not isinstance(raw_steps, (list, tuple)) or not raw_steps:
            raise ValueError("extra_inputs.lags.steps debe ser una lista no vacía")
        steps = [int(item) for item in raw_steps]
        if steps != sorted(set(steps)) or any(item <= 0 for item in steps):
            raise ValueError("extra_inputs.lags.steps debe ser una lista ordenada de retardos positivos")
        result["lags"] = {"features": features, "steps": steps}
    raw_ema = value.get("ema")
    if raw_ema is not None:
        if not isinstance(raw_ema, dict):
            raise ValueError("extra_inputs.ema debe ser un mapa")
        unknown_ema = sorted(set(raw_ema) - {"features", "alphas"})
        if unknown_ema:
            raise ValueError(f"extra_inputs.ema tiene claves desconocidas: {unknown_ema}")
        features = feature_list(raw_ema.get("features"), "ema")
        raw_alphas = raw_ema.get("alphas")
        if not isinstance(raw_alphas, (list, tuple)) or not raw_alphas:
            raise ValueError("extra_inputs.ema.alphas debe ser una lista no vacía")
        alphas = [float(item) for item in raw_alphas]
        if any(not math.isfinite(item) or item <= 0.0 or item > 1.0 for item in alphas):
            raise ValueError("extra_inputs.ema.alphas debe estar en (0,1]")
        result["ema"] = {"features": features, "alphas": alphas}

    raw_event = value.get("event_clock")
    if raw_event is not None:
        if not isinstance(raw_event, dict):
            raise ValueError("extra_inputs.event_clock debe ser un mapa")
        unknown_event = sorted(set(raw_event) - {"features", "ring_size", "center", "scale", "stats"})
        if unknown_event:
            raise ValueError(f"extra_inputs.event_clock tiene claves desconocidas: {unknown_event}")
        event_features = feature_list(raw_event.get("features"), "event_clock")
        ring_size = int(raw_event.get("ring_size", 8))
        if ring_size <= 0 or ring_size > 64:
            raise ValueError("extra_inputs.event_clock.ring_size debe estar en 1..64")
        center_value = raw_event.get("center")
        scale_value = raw_event.get("scale")
        source = raw_event.get("stats")
        if center_value is None or scale_value is None:
            if not source:
                raise ValueError("extra_inputs.event_clock requiere center/scale o stats")
            try:
                stats = json.loads(Path(source).read_text())
                center_value = stats["center"]
                scale_value = stats["scale"]
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"no se pudo leer extra_inputs.event_clock.stats={source}") from exc
        center = np.asarray(center_value, dtype=np.float64)
        scale = np.asarray(scale_value, dtype=np.float64)
        expected = 2 * ring_size + len(event_features) + 1
        if center.shape != (expected,) or scale.shape != (expected,):
            raise ValueError(
                f"extra_inputs.event_clock center/scale deben tener forma ({expected},), "
                f"recibido {center.shape}/{scale.shape}"
            )
        if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0.0).any():
            raise ValueError("extra_inputs.event_clock center/scale deben ser finitos y scale positiva")
        event_spec = {
            "features": event_features,
            "ring_size": ring_size,
            "center": center.astype(np.float32).tolist(),
            "scale": scale.astype(np.float32).tolist(),
        }
        if source is not None:
            event_spec["stats"] = str(source)
        result["event_clock"] = event_spec
    if not result["pos"] and "lags" not in result and "ema" not in result and "event_clock" not in result:
        return None
    return result


class CausalExtraInputs(nn.Module):
    """Construye posición, retardos, EMA y reloj de eventos con estados exportables."""

    def __init__(self, n_features: int = 112, config: dict | None = None):
        super().__init__()
        normalized = normalize_extra_inputs_config(config, n_features)
        if normalized is None:
            raise ValueError("CausalExtraInputs requiere una configuración activa")
        self.n_features = int(n_features)
        self.config = normalized
        self.pos = bool(normalized.get("pos", False))
        lag_config = normalized.get("lags")
        ema_config = normalized.get("ema")
        self.lag_features = tuple(lag_config["features"]) if lag_config is not None else ()
        self.lag_steps = tuple(lag_config["steps"]) if lag_config is not None else ()
        self.max_lag = max(self.lag_steps, default=0)
        self.ema_features = tuple(ema_config["features"]) if ema_config is not None else ()
        self.ema_alphas = tuple(ema_config["alphas"]) if ema_config is not None else ()
        event_config = normalized.get("event_clock")
        self.event_clock_features = tuple(event_config["features"]) if event_config is not None else ()
        self.event_clock_ring_size = int(event_config["ring_size"]) if event_config is not None else 0
        self.event_clock_dim = (
            2 * self.event_clock_ring_size + len(self.event_clock_features) + 1
            if event_config is not None else 0
        )
        self.output_dim = (
            int(self.pos)
            + 2 * len(self.lag_features) * len(self.lag_steps)
            + len(self.ema_features) * len(self.ema_alphas)
            + self.event_clock_dim
        )
        self.register_buffer(
            "ema_alpha_values", torch.tensor(self.ema_alphas, dtype=torch.float32), persistent=True
        )
        if event_config is None:
            self.register_buffer("event_clock_center", torch.empty(0), persistent=False)
            self.register_buffer("event_clock_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer(
                "event_clock_center", torch.tensor(event_config["center"], dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "event_clock_scale", torch.tensor(event_config["scale"], dtype=torch.float32), persistent=True
            )

    @property
    def state_shapes(self) -> tuple[tuple[int, ...], ...]:
        shapes = []
        if self.pos:
            shapes.append((1,))
        if self.lag_steps:
            shapes.append((self.max_lag, len(self.lag_features)))  # r3: sólo las features listadas (antes 112 → 1,6× de costo)
        if self.ema_features:
            shapes.append((len(self.ema_features) * len(self.ema_alphas),))
        if self.event_clock_features:
            # [prev i0_p0, age, initialized, jumps[M], logdurations[M], anchor[K]].
            shapes.append((3 + 2 * self.event_clock_ring_size + len(self.event_clock_features),))
        return tuple(shapes)

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> tuple[torch.Tensor, ...]:
        return tuple(torch.zeros((int(batch_size), *shape), device=device, dtype=dtype) for shape in self.state_shapes)

    def step(
        self, features: torch.Tensor, state: tuple[torch.Tensor, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if not torch.jit.is_tracing() and (features.ndim != 2 or features.shape[-1] != self.n_features):
            raise ValueError(f"CausalExtraInputs.step requiere features=(B,{self.n_features})")
        if state is None:
            state = self.initial_state(features.shape[0], device=features.device, dtype=features.dtype)
        if not torch.jit.is_tracing() and len(state) != len(self.state_shapes):
            raise ValueError(f"extra_inputs requiere {len(self.state_shapes)} estados")
        extra = []
        next_state = []
        offset = 0
        if self.pos:
            pos_state = state[offset]
            extra.append(pos_state / 20_000.0)
            next_state.append(pos_state + 1.0)
            offset += 1
        if self.lag_steps:
            history = state[offset]
            current_all = features[:, list(self.lag_features)]
            for column, _feature in enumerate(self.lag_features):
                current = current_all[:, column : column + 1]
                for lag in self.lag_steps:
                    previous = history[:, lag - 1, column : column + 1]
                    extra.extend((previous, current - previous))
            next_history = torch.cat((current_all.unsqueeze(1), history[:, :-1, :]), dim=1)
            next_state.append(next_history)
            offset += 1
        if self.ema_features:
            ema_state = state[offset]
            current = features[:, list(self.ema_features)]
            alpha = self.ema_alpha_values.to(dtype=features.dtype, device=features.device)
            previous = ema_state.reshape(features.shape[0], len(self.ema_features), len(self.ema_alphas))
            next_ema = alpha.reshape(1, 1, -1) * current.unsqueeze(-1) + (1.0 - alpha.reshape(1, 1, -1)) * previous
            extra.append(next_ema.reshape(features.shape[0], -1))
            next_state.append(next_ema.reshape(features.shape[0], -1))
            offset += 1
        if self.event_clock_features:
            event_state = state[offset]
            ring = self.event_clock_ring_size
            feature_count = len(self.event_clock_features)
            previous_x0 = event_state[:, 0:1]
            age = event_state[:, 1:2]
            initialized = event_state[:, 2:3] > 0.5
            jumps = event_state[:, 3 : 3 + ring]
            durations = event_state[:, 3 + ring : 3 + 2 * ring]
            anchor_start = 3 + 2 * ring
            anchor = event_state[:, anchor_start : anchor_start + feature_count]
            current_x0 = features[:, 0:1]
            current = features[:, list(self.event_clock_features)]
            changed = initialized & (current_x0 != previous_x0)
            first = ~initialized
            delta = current_x0 - previous_x0
            duration = torch.log1p(age + 1.0)
            shifted_jumps = torch.cat(
                (torch.where(changed, delta, jumps[:, :1]), jumps[:, :-1]), dim=1
            )
            shifted_durations = torch.cat(
                (torch.where(changed, duration, durations[:, :1]), durations[:, :-1]), dim=1
            )
            next_jumps = torch.where(changed, shifted_jumps, jumps)
            next_durations = torch.where(changed, shifted_durations, durations)
            next_jumps = torch.where(first, torch.zeros_like(next_jumps), next_jumps)
            next_durations = torch.where(first, torch.zeros_like(next_durations), next_durations)
            next_age = torch.where(changed, torch.zeros_like(age), age + 1.0)
            next_age = torch.where(first, torch.zeros_like(next_age), next_age)
            next_anchor = torch.where(changed, current, anchor)
            next_anchor = torch.where(first, current, next_anchor)
            innovation = current - next_anchor
            innovation = torch.where(first, torch.zeros_like(innovation), innovation)
            raw_event = torch.cat((next_jumps, next_durations, innovation, torch.log1p(next_age)), dim=-1)
            center = self.event_clock_center.to(dtype=features.dtype, device=features.device)
            scale = self.event_clock_scale.to(dtype=features.dtype, device=features.device)
            extra.append((raw_event - center) / scale)
            next_state.append(
                torch.cat(
                    (
                        current_x0,
                        next_age,
                        torch.ones_like(initialized, dtype=features.dtype),
                        next_jumps,
                        next_durations,
                        next_anchor,
                    ),
                    dim=-1,
                )
            )
        extra_features = extra[0] if len(extra) == 1 else torch.cat(extra, dim=-1)
        return extra_features, tuple(next_state)

    def forward(
        self, features: torch.Tensor, state: tuple[torch.Tensor, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if features.ndim != 3 or features.shape[-1] != self.n_features:
            raise ValueError(f"CausalExtraInputs.forward requiere features=(B,T,{self.n_features})")
        current = state
        values = []
        for index in range(features.shape[1]):
            value, current = self.step(features[:, index], current)
            values.append(value)
        return torch.stack(values, dim=1), current


def _canonical_mode(value: str) -> str:
    aliases = {
        "retardado": "retardado",
        "delayed": "retardado",
        "lagged": "retardado",
        "contemporaneo": "contemporaneo",
        "contemporaneous": "contemporaneo",
        "current": "contemporaneo",
        "simetrico": "simetrico",
        "symmetric": "simetrico",
    }
    key = str(value).strip().lower()
    try:
        return aliases[key]
    except KeyError as exc:
        raise ValueError("cross_lag.mode debe ser 'retardado', 'contemporaneo' o 'simetrico'") from exc


def normalize_cross_lag_config(value: dict | None) -> dict | None:
    """Valida y congela la configuración serializable del módulo."""
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise ValueError("model.cross_lag debe ser null o un mapa")
    allowed = {"mode", "rank", "lags", "init_scale"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"cross_lag tiene claves desconocidas: {unknown}")
    mode = _canonical_mode(value.get("mode", "retardado"))
    rank = int(value.get("rank", 4))
    if rank <= 0:
        raise ValueError("cross_lag.rank debe ser positivo")
    raw_lags = value.get("lags", list(DEFAULT_LAGS))
    if not isinstance(raw_lags, (list, tuple)):
        raise ValueError("cross_lag.lags debe ser una lista")
    lags = [int(item) for item in raw_lags]
    if lags != sorted(set(lags)) or not lags or any(item <= 0 or item > MAX_LAG for item in lags):
        raise ValueError(f"cross_lag.lags debe ser una lista ordenada de retardos en 1..{MAX_LAG}")
    init_scale = float(value.get("init_scale", 0.02))
    if not math.isfinite(init_scale) or init_scale <= 0.0:
        raise ValueError("cross_lag.init_scale debe ser positivo y finito")
    return {"mode": mode, "rank": rank, "lags": lags, "init_scale": init_scale}


class CrossLagInteractions(nn.Module):
    """Calcula productos de proyecciones entre dos instrumentos.

    Para el brazo principal, ``source=i1`` y ``target=i0``. Para ``simetrico``
    se agrega el brazo inverso con sus propios parámetros y su propia FIFO. La
    salida se ordena como ``[r=0, k=0..K-1, r=1, ...]`` por brazo.

    ``state`` tiene forma ``(B, state_dim)`` y cada dirección contiene:
    ``[source_anterior(44), diferencias_recientes(64,44), inicializado(1)]``.
    La diferencia del primer paso se define como cero; el paso se conserva en la
    FIFO para que el índice temporal no dependa de valores de padding.
    """

    def __init__(
        self,
        n_features: int = 112,
        mode: str = "retardado",
        rank: int = 4,
        lags: list[int] | tuple[int, ...] = DEFAULT_LAGS,
        init_scale: float = 0.02,
    ):
        super().__init__()
        if int(n_features) != 112:
            raise ValueError("cross_lag requiere exactamente 112 features WNN33")
        config = normalize_cross_lag_config(
            {"mode": mode, "rank": rank, "lags": list(lags), "init_scale": init_scale}
        )
        assert config is not None
        self.n_features = 112
        self.mode = config["mode"]
        self.rank = config["rank"]
        self.lags = tuple(config["lags"])
        self.init_scale = config["init_scale"]
        self.n_directions = 2 if self.mode == "simetrico" else 1
        self.output_dim = self.rank * len(self.lags) * self.n_directions
        self.state_dim = _DIRECTION_STATE_DIM * self.n_directions

        self.a = nn.Parameter(torch.empty(self.rank, N_INSTRUMENT_CHANNELS))
        self.b = nn.Parameter(torch.empty(self.rank, N_INSTRUMENT_CHANNELS))
        nn.init.normal_(self.a, mean=0.0, std=self.init_scale)
        nn.init.normal_(self.b, mean=0.0, std=self.init_scale)
        if self.n_directions == 2:
            self.a_reverse = nn.Parameter(torch.empty(self.rank, N_INSTRUMENT_CHANNELS))
            self.b_reverse = nn.Parameter(torch.empty(self.rank, N_INSTRUMENT_CHANNELS))
            nn.init.normal_(self.a_reverse, mean=0.0, std=self.init_scale)
            nn.init.normal_(self.b_reverse, mean=0.0, std=self.init_scale)

    @property
    def config(self) -> dict:
        return {
            "mode": self.mode,
            "rank": self.rank,
            "lags": list(self.lags),
            "init_scale": self.init_scale,
        }

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        """Devuelve el estado reseteado para una o varias secuencias."""
        return torch.zeros((int(batch_size), self.state_dim), device=device, dtype=dtype)

    def _direction_step(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        state: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        previous = state[:, :N_INSTRUMENT_CHANNELS]
        history_start = N_INSTRUMENT_CHANNELS
        history_stop = history_start + MAX_LAG * N_INSTRUMENT_CHANNELS
        history = state[:, history_start:history_stop].reshape(-1, MAX_LAG, N_INSTRUMENT_CHANNELS)
        initialized = state[:, history_stop : history_stop + 1] > 0.5

        delta = source - previous
        delta = torch.where(initialized, delta, torch.zeros_like(delta))
        if self.mode == "contemporaneo":
            lagged = delta.unsqueeze(1).expand(-1, len(self.lags), -1)
        else:
            lagged = torch.stack([history[:, lag - 1, :] for lag in self.lags], dim=1)

        # (B,K,44) @ (44,R) -> (B,K,R); target projection -> (B,R).
        source_projection = torch.matmul(lagged, a.transpose(0, 1))
        target_projection = torch.matmul(target, b.transpose(0, 1))
        values = (source_projection * target_projection.unsqueeze(1)).transpose(1, 2).reshape(source.shape[0], -1)

        next_history = torch.cat((delta.unsqueeze(1), history[:, :-1, :]), dim=1)
        next_state = torch.cat(
            (
                source,
                next_history.reshape(source.shape[0], -1),
                torch.ones_like(initialized),
            ),
            dim=1,
        )
        return values, next_state

    def step(self, features: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Una transición causal; ``features`` tiene forma ``(B,112)``."""
        if not torch.jit.is_tracing() and (features.ndim != 2 or features.shape[-1] != self.n_features):
            raise ValueError(f"CrossLagInteractions.step requiere features=(B,{self.n_features})")
        if state is None:
            state = self.initial_state(features.shape[0], device=features.device, dtype=features.dtype)
        if not torch.jit.is_tracing() and (
            state.ndim != 2 or state.shape[0] != features.shape[0] or state.shape[-1] != self.state_dim
        ):
            raise ValueError(f"cross_lag state debe tener forma (B,{self.state_dim})")

        source = features[:, 52:96]
        target = features[:, 0:44]
        values, next_state = self._direction_step(source, target, state[:, :_DIRECTION_STATE_DIM], self.a, self.b)
        if self.n_directions == 1:
            return values, next_state

        reverse_values, reverse_state = self._direction_step(
            target,
            source,
            state[:, _DIRECTION_STATE_DIM :],
            self.a_reverse,
            self.b_reverse,
        )
        return torch.cat((values, reverse_values), dim=-1), torch.cat((next_state, reverse_state), dim=-1)

    def forward(self, features: torch.Tensor, state: torch.Tensor | None = None):
        """Aplica ``step`` a una secuencia ``(B,T,112)`` y devuelve su estado final."""
        if features.ndim != 3 or features.shape[-1] != self.n_features:
            raise ValueError(f"CrossLagInteractions.forward requiere features=(B,T,{self.n_features})")
        current = state
        values = []
        for index in range(features.shape[1]):
            value, current = self.step(features[:, index], current)
            values.append(value)
        return torch.stack(values, dim=1), current


__all__ = [
    "CausalExtraInputs",
    "CrossLagInteractions",
    "DEFAULT_LAGS",
    "MAX_LAG",
    "N_INSTRUMENT_CHANNELS",
    "normalize_extra_inputs_config",
    "normalize_cross_lag_config",
]
