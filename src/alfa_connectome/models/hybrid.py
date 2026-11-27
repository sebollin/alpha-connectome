"""Alumno WNN33 híbrido: capas de familias distintas encadenadas en profundidad (constructor 43, E101/E103).

``model.layers: [{kind: lru, d: 256, state: 256}, {kind: gru, d: 256}]`` → 112 → ``input_transform`` (opcional) →
capa 1 → capa 2 → … → ``Linear(d_última, 2)``. Tipos de capa: ``gru``, ``lstm`` (celdas nativas cuDNN en
entrenamiento, celda explícita en ``step``) y ``lru``, ``s4d`` (ver ``lru.py``).

Estado: UN solo tensor ``(B, S)`` con los estados de cada capa concatenados en orden (``gru``: ``h`` de ancho ``d``;
``lstm``: ``[h | c]`` de ``2d``; ``lru``/``s4d``: ``[re | im]`` de ``2·state``). El ONNX expone
``features (1,112), state_in (1,S) → prediction (1,2), state_out (1,S)``: la plantilla ``solution.py`` lo toma sin
cambios y entra en su camino rápido de un estado. La disposición queda en la metadata ``state_layout`` (JSON).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gru import _input_transform_spec
from .lru import LINEAR_KINDS, DiagonalLinearBlock

ARCHITECTURE = "wnn33_hybrid"
LAYER_KINDS = ("gru", "lstm", *LINEAR_KINDS)
_RNN_KEYS = {"kind", "d"}
_LINEAR_DEFAULTS = {
    "lru": {"r_min": 0.5, "r_max": 0.999, "max_phase": 2.0 * math.pi},
    "s4d": {"init": "inv", "dt_min": 0.001, "dt_max": 0.1},
}
_LINEAR_COMMON = {"ff": "glu", "ff_mult": 2, "norm": True, "lr_mult": 0.5, "scan_chunk": 50}
# Claves de ``model`` aceptadas junto a ``layers``: las de la receta base que no cambian la arquitectura.
_HYBRID_MODEL_KEYS = {"architecture", "layers", "input_transform", "dropout", "n_heads", "residual", "n_features", "n_outputs"}


def normalize_layers(value) -> list[dict]:
    """Valida ``model.layers`` y completa los valores por defecto (la config normalizada se guarda completa)."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("model.layers debe ser una lista no vacía de capas {kind, d, ...}")
    layers = []
    for index, raw in enumerate(value):
        if not isinstance(raw, dict):
            raise ValueError(f"model.layers[{index}] debe ser un mapa")
        kind = str(raw.get("kind", "")).lower()
        if kind not in LAYER_KINDS:
            raise ValueError(f"model.layers[{index}].kind debe ser uno de {list(LAYER_KINDS)}, recibido {raw.get('kind')!r}")
        try:
            d = int(raw["d"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"model.layers[{index}] requiere d entero") from exc
        if d <= 0:
            raise ValueError(f"model.layers[{index}].d debe ser positivo")
        if kind in {"gru", "lstm"}:
            unknown = sorted(set(raw) - _RNN_KEYS)
            if unknown:
                raise ValueError(f"model.layers[{index}] ({kind}) no admite: {unknown}")
            layers.append({"kind": kind, "d": d})
            continue
        defaults = {**_LINEAR_COMMON, **_LINEAR_DEFAULTS[kind]}
        unknown = sorted(set(raw) - {"kind", "d", "state", *defaults})
        if unknown:
            raise ValueError(f"model.layers[{index}] ({kind}) no admite: {unknown}")
        spec = {"kind": kind, "d": d, "state": int(raw.get("state", d))}
        for key, default in defaults.items():
            spec[key] = type(default)(raw.get(key, default)) if not isinstance(default, bool) else bool(raw.get(key, default))
        if spec["state"] <= 0:
            raise ValueError(f"model.layers[{index}].state debe ser positivo")
        if spec["ff"] not in {"glu", "mlp"}:
            raise ValueError(f"model.layers[{index}].ff debe ser 'glu' o 'mlp'")
        if spec["ff_mult"] <= 0 or spec["scan_chunk"] <= 0:
            raise ValueError(f"model.layers[{index}]: ff_mult y scan_chunk deben ser positivos")
        if not (spec["lr_mult"] > 0.0 and math.isfinite(spec["lr_mult"])):
            raise ValueError(f"model.layers[{index}].lr_mult debe ser positivo")
        if kind == "lru":
            if not (0.0 <= spec["r_min"] < spec["r_max"] < 1.0):
                raise ValueError(f"model.layers[{index}]: LRU requiere 0 <= r_min < r_max < 1")
            if spec["max_phase"] <= 0.0:
                raise ValueError(f"model.layers[{index}].max_phase debe ser positivo")
        else:
            if spec["init"] not in {"lin", "inv"}:
                raise ValueError(f"model.layers[{index}].init debe ser 'lin' (S4D-Lin) o 'inv' (S4D-Inv)")
            if not (0.0 < spec["dt_min"] < spec["dt_max"]):
                raise ValueError(f"model.layers[{index}]: S4D requiere 0 < dt_min < dt_max")
        layers.append(spec)
    return layers


class _RecurrentCellLayer(nn.Module):
    """GRU/LSTM de una capa: ``nn.GRU``/``nn.LSTM`` (cuDNN) en secuencia y la celda explícita en ``step``."""

    def __init__(self, kind: str, d_in: int, d: int):
        super().__init__()
        self.kind = kind
        self.d_in = int(d_in)
        self.d = int(d)
        self.cell = (nn.GRU if kind == "gru" else nn.LSTM)(self.d_in, self.d, num_layers=1, batch_first=True)

    @property
    def state_width(self) -> int:
        return self.d if self.kind == "gru" else 2 * self.d

    def forward_sequence(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kind == "gru":
            out, h = self.cell(x, state.unsqueeze(0).contiguous())
            return out, h[0]
        h_prev, c_prev = state.split(self.d, dim=-1)
        out, (h, c) = self.cell(x, (h_prev.unsqueeze(0).contiguous(), c_prev.unsqueeze(0).contiguous()))
        return out, torch.cat((h[0], c[0]), dim=-1)

    def step(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cell = self.cell
        if self.kind == "gru":
            # nn.GRU: filas r, z, n (mismo despliegue que ExplicitWNN33GRUForecaster).
            input_r, input_z, input_n = F.linear(x, cell.weight_ih_l0, cell.bias_ih_l0).chunk(3, dim=-1)
            hidden_r, hidden_z, hidden_n = F.linear(state, cell.weight_hh_l0, cell.bias_hh_l0).chunk(3, dim=-1)
            reset = torch.sigmoid(input_r + hidden_r)
            update = torch.sigmoid(input_z + hidden_z)
            candidate = torch.tanh(input_n + reset * hidden_n)
            h = (1.0 - update) * candidate + update * state
            return h, h
        h_prev, c_prev = state.split(self.d, dim=-1)
        gates = F.linear(x, cell.weight_ih_l0, cell.bias_ih_l0) + F.linear(h_prev, cell.weight_hh_l0, cell.bias_hh_l0)
        gate_i, gate_f, gate_g, gate_o = gates.chunk(4, dim=-1)
        c = torch.sigmoid(gate_f) * c_prev + torch.sigmoid(gate_i) * torch.tanh(gate_g)
        h = torch.sigmoid(gate_o) * torch.tanh(c)
        return h, torch.cat((h, c), dim=-1)


class HybridStackForecaster(nn.Module):
    """Apilado híbrido WNN33 con estado concatenado único; ``forward`` por trozos y ``step`` son la misma recurrencia."""

    is_hybrid_stack = True
    is_cached_window = False
    has_ema_bank = False
    has_event_coordinates = False
    has_output_ema = False
    has_tail_head = False
    has_bin_head = False
    has_factorized_head = False
    ema_bank = None
    output_ema = None
    tail_head_config = None
    bin_head_config = None
    bank_count = 0
    event_state_dim = 0
    rnn = "hybrid"

    def __init__(
        self,
        layers,
        n_features: int = 112,
        n_outputs: int = 2,
        input_transform: dict | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.layer_specs = normalize_layers(layers)
        self.n_features = int(n_features)
        self.n_outputs = int(n_outputs)
        self.dropout = float(dropout or 0.0)
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("model.dropout debe estar en [0, 1)")
        self.input_transform = _input_transform_spec(input_transform, self.n_features)
        if self.input_transform is None:
            self.register_buffer("input_center", torch.empty(0), persistent=False)
            self.register_buffer("input_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer("input_center", torch.tensor(self.input_transform["center"], dtype=torch.float32))
            self.register_buffer("input_scale", torch.tensor(self.input_transform["scale"], dtype=torch.float32))
        blocks = []
        d_in = self.n_features
        for spec in self.layer_specs:
            if spec["kind"] in LINEAR_KINDS:
                blocks.append(DiagonalLinearBlock(spec, d_in))
            else:
                blocks.append(_RecurrentCellLayer(spec["kind"], d_in, spec["d"]))
            d_in = spec["d"]
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(d_in, self.n_outputs)
        self.state_widths = tuple(block.state_width for block in self.blocks)
        self.state_dim = int(sum(self.state_widths))
        self.n_layers = len(self.blocks)
        self.d_models = tuple(spec["d"] for spec in self.layer_specs)

    # --- configuración / metadata -------------------------------------------------------------------------------
    @property
    def config(self) -> dict:
        out = {
            "architecture": ARCHITECTURE,
            "layers": [dict(spec) for spec in self.layer_specs],
            "n_features": self.n_features,
            "n_outputs": self.n_outputs,
        }
        if self.dropout > 0.0:
            out["dropout"] = self.dropout
        if self.input_transform is not None:
            out["input_transform"] = dict(self.input_transform)
        return out

    @property
    def state_layout(self) -> list[dict]:
        layout, offset = [], 0
        for spec, width in zip(self.layer_specs, self.state_widths):
            parts = {"gru": ["h"], "lstm": ["h", "c"]}.get(spec["kind"], ["re", "im"])
            layout.append({"kind": spec["kind"], "offset": offset, "width": width, "parts": parts})
            offset += width
        return layout

    def onnx_metadata(self) -> dict:
        return {
            "architecture": ARCHITECTURE,
            "layers": json.dumps(self.layer_specs, sort_keys=True),
            "state_layout": json.dumps(self.state_layout, sort_keys=True),
            "state_dim": str(self.state_dim),
            "hybrid_step": "explicit",
        }

    def optimizer_param_groups(self, parameters, weight_decay: float) -> list[dict]:
        """Grupo 0: todo lo demás (lr base, weight decay de la receta). Un grupo por ``lr_mult`` distinto con los
        parámetros de recurrencia de LRU/S4D (ν, θ, γ / Δ, A), sin weight decay (Orvieto et al.; Gu et al.)."""
        wanted = {id(parameter) for parameter in parameters}
        special: dict[float, list] = {}
        special_ids = set()
        for block in self.blocks:
            if isinstance(block, DiagonalLinearBlock):
                for name in block.recurrence_parameter_names:
                    parameter = getattr(block, name)
                    if id(parameter) in wanted:
                        special.setdefault(float(block.spec["lr_mult"]), []).append(parameter)
                        special_ids.add(id(parameter))
        base = [parameter for parameter in parameters if id(parameter) not in special_ids]
        groups = [{"params": base, "lr_mult": 1.0, "weight_decay": float(weight_decay)}]
        for multiplier, params in sorted(special.items()):
            groups.append({"params": params, "lr_mult": multiplier, "weight_decay": 0.0})
        return groups

    # --- cómputo --------------------------------------------------------------------------------------------------
    def initial_hidden(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros((batch_size, self.state_dim), device=device, dtype=dtype)

    def _transform_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_transform is None:
            return x
        normalized = (x - self.input_center.to(dtype=x.dtype)) / self.input_scale.to(dtype=x.dtype)
        if self.input_transform["kind"] in {"robust_tanh", "standardize_tanh"}:
            soft_clip = float(self.input_transform["soft_clip"])
            return soft_clip * torch.tanh(normalized / soft_clip)
        return normalized

    def _split_state(self, state: torch.Tensor | None, batch: int, reference: torch.Tensor) -> list[torch.Tensor]:
        if state is None:
            state = torch.zeros((batch, self.state_dim), dtype=reference.dtype, device=reference.device)
        if tuple(state.shape) != (batch, self.state_dim):
            raise ValueError(f"el estado híbrido debe tener forma {(batch, self.state_dim)}, recibido {tuple(state.shape)}")
        return list(state.split(self.state_widths, dim=-1))

    def forward(
        self,
        features: torch.Tensor,
        h0: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
    ):
        """``features`` ``(B, T, n_features)`` → ``(pred (B,T,2), estado (B,S)[, None][, hidden])``."""
        if bank0 is not None or event_state0 is not None:
            raise ValueError("wnn33_hybrid no admite bank0 ni event_state0")
        if features.ndim != 3 or features.shape[-1] != self.n_features:
            raise ValueError(f"HybridStackForecaster.forward requiere features=(B,T,{self.n_features})")
        states = self._split_state(h0, features.shape[0], features)
        value = self._transform_inputs(features)
        next_states = []
        for index, block in enumerate(self.blocks):
            value, final = block.forward_sequence(value, states[index])
            next_states.append(final)
            if index + 1 < self.n_layers and self.training and self.dropout > 0.0:
                value = F.dropout(value, p=self.dropout, training=True)
        result = [self.head(value), torch.cat(next_states, dim=-1)]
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
        """``features`` ``(B, n_features)`` → ``(pred (B,2), estado (B,S))``; sólo MatMul + elementwise."""
        if bank0 is not None or event_state0 is not None:
            raise ValueError("wnn33_hybrid no admite bank0 ni event_state0")
        if features.ndim != 2 or features.shape[-1] != self.n_features:
            raise ValueError(f"HybridStackForecaster.step requiere features=(B,{self.n_features})")
        states = self._split_state(h0, features.shape[0], features)
        value = self._transform_inputs(features)
        next_states = []
        for index, block in enumerate(self.blocks):
            value, final = block.step(value, states[index])
            next_states.append(final)
        result = [self.head(value), torch.cat(next_states, dim=-1)]
        if return_aux:
            result.append(None)
        return tuple(result)


def _frozen_linear(weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    with torch.no_grad():
        layer.weight.copy_(weight)
        if bias is not None:
            layer.bias.copy_(bias)
    return layer.requires_grad_(False)


class _CellStepExport(nn.Module):
    """Celda GRU/LSTM explícita con ``split`` de tamaños fijos (grafo sin Shape/Gather dinámicos)."""

    def __init__(self, layer: _RecurrentCellLayer):
        super().__init__()
        self.kind, self.d = layer.kind, layer.d
        cell = layer.cell
        self.input_linear = _frozen_linear(cell.weight_ih_l0.detach(), cell.bias_ih_l0.detach())
        self.hidden_linear = _frozen_linear(cell.weight_hh_l0.detach(), cell.bias_hh_l0.detach())

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        d = self.d
        if self.kind == "gru":
            input_r, input_z, input_n = torch.split(self.input_linear(x), [d, d, d], dim=-1)
            hidden_r, hidden_z, hidden_n = torch.split(self.hidden_linear(state), [d, d, d], dim=-1)
            reset = torch.sigmoid(input_r + hidden_r)
            update = torch.sigmoid(input_z + hidden_z)
            candidate = torch.tanh(input_n + reset * hidden_n)
            h = (1.0 - update) * candidate + update * state
            return h, h
        h_prev, c_prev = torch.split(state, [d, d], dim=-1)
        gates = self.input_linear(x) + self.hidden_linear(h_prev)
        gate_i, gate_f, gate_g, gate_o = torch.split(gates, [d, d, d, d], dim=-1)
        c = torch.sigmoid(gate_f) * c_prev + torch.sigmoid(gate_i) * torch.tanh(gate_g)
        h = torch.sigmoid(gate_o) * torch.tanh(c)
        return h, torch.cat((h, c), dim=-1)


class _LinearStepExport(nn.Module):
    """Paso LRU/S4D con λ, B̃ y C precalculados como constantes: MatMul (cuantizables) + elementwise."""

    def __init__(self, block: DiagonalLinearBlock):
        super().__init__()
        self.d, self.n_state, self.ff = block.d, block.n_state, block.ff
        with torch.no_grad():
            lam_re, lam_im = block.eigenvalues()
            self.register_buffer("lam_same", torch.cat((lam_re, lam_re)).detach().clone())
            self.register_buffer("lam_cross", torch.cat((-lam_im, lam_im)).detach().clone())
            self.register_buffer("skip", block.skip.detach().clone())
            self.drive = _frozen_linear(block.input_weight(lam_re, lam_im).detach(), None)
            self.readout = _frozen_linear(block.output_weight().detach(), None)
        self.in_proj = None if block.in_proj is None else _frozen_linear(block.in_proj.weight.detach(), block.in_proj.bias.detach())
        self.norm = None
        if block.norm is not None:
            self.norm = nn.LayerNorm(block.d, eps=block.norm.eps).requires_grad_(False)
            self.norm.load_state_dict(block.norm.state_dict())
        self.ff_in = _frozen_linear(block.ff_in.weight.detach(), block.ff_in.bias.detach())
        self.ff_out = None if block.ff_out is None else _frozen_linear(block.ff_out.weight.detach(), block.ff_out.bias.detach())

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        u = x if self.in_proj is None else self.in_proj(x)
        z = u if self.norm is None else self.norm(u)
        state_re, state_im = torch.split(state, [self.n_state, self.n_state], dim=-1)
        hidden = state * self.lam_same + torch.cat((state_im, state_re), dim=-1) * self.lam_cross + self.drive(z)
        y = F.gelu(self.readout(hidden) + self.skip * z)
        if self.ff == "glu":
            value, gate = torch.split(self.ff_in(y), [self.d, self.d], dim=-1)
            f = value * torch.sigmoid(gate)
        else:
            f = self.ff_out(F.gelu(self.ff_in(y)))
        return u + f, hidden


class HybridStepExport(nn.Module):
    """Contrato ONNX de un paso: ``(features, state_in) → (prediction, state_out)``, con constantes congeladas.

    Numéricamente es ``HybridStackForecaster.step`` (mismas operaciones fp32, con λ/B̃/C evaluados una vez).
    """

    def __init__(self, model: HybridStackForecaster):
        super().__init__()
        self.state_widths = list(model.state_widths)
        self.input_transform = None if model.input_transform is None else dict(model.input_transform)
        self.register_buffer("input_center", model.input_center.detach().clone())
        self.register_buffer("input_scale", model.input_scale.detach().clone())
        self.blocks = nn.ModuleList(
            _LinearStepExport(block) if isinstance(block, DiagonalLinearBlock) else _CellStepExport(block)
            for block in model.blocks
        )
        self.head = _frozen_linear(model.head.weight.detach(), model.head.bias.detach())

    def forward(self, features: torch.Tensor, state: torch.Tensor):
        value = features
        if self.input_transform is not None:
            value = (value - self.input_center) / self.input_scale
            if self.input_transform["kind"] in {"robust_tanh", "standardize_tanh"}:
                soft_clip = float(self.input_transform["soft_clip"])
                value = soft_clip * torch.tanh(value / soft_clip)
        states = torch.split(state, self.state_widths, dim=-1) if len(self.state_widths) > 1 else (state,)
        next_states = []
        for block, block_state in zip(self.blocks, states):
            value, final = block(value, block_state)
            next_states.append(final)
        return self.head(value), torch.cat(next_states, dim=-1)


def build_hybrid_stack(model_cfg: dict, *, aux_targets=None, aux_future=None) -> HybridStackForecaster:
    """Fábrica desde la sección ``model`` con ``layers``; rechaza con ValueError lo que el híbrido no implementa."""
    if aux_targets is not None or aux_future is not None:
        raise ValueError("model.layers no admite train.aux_targets/aux_future")
    unknown = sorted(set(model_cfg) - _HYBRID_MODEL_KEYS)
    if unknown:
        raise ValueError(f"model.layers no admite estas claves de model (se ignorarían o chocan con layers): {unknown}")
    architecture = str(model_cfg.get("architecture", ARCHITECTURE))
    if architecture not in {ARCHITECTURE, "wnn33_direct_gru"}:
        raise ValueError(f"model.layers requiere architecture wnn33_hybrid (o la por defecto), recibido {architecture}")
    if int(model_cfg.get("n_heads", 1) or 1) != 1 or bool(model_cfg.get("residual", False)):
        raise ValueError("model.layers requiere n_heads=1 y residual=false")
    return HybridStackForecaster(
        model_cfg["layers"],
        n_features=int(model_cfg.get("n_features", 112)),
        n_outputs=int(model_cfg.get("n_outputs", 2)),
        input_transform=model_cfg.get("input_transform"),
        dropout=float(model_cfg.get("dropout", 0.0) or 0.0),
    )


def check_init_checkpoint_compat(model_cfg: dict, source_model) -> None:
    """``--init-checkpoint``: el apilado pedido por la config debe coincidir con el del checkpoint."""
    requested = model_cfg.get("layers")
    source_is_hybrid = bool(getattr(source_model, "is_hybrid_stack", False))
    if requested is None and not source_is_hybrid:
        return
    if requested is None:
        raise ValueError("--init-checkpoint es wnn33_hybrid (model.layers) pero la config no pide model.layers")
    if not source_is_hybrid:
        raise ValueError("la config pide model.layers pero --init-checkpoint no es wnn33_hybrid")
    if normalize_layers(requested) != source_model.layer_specs:
        raise ValueError(
            f"--init-checkpoint tiene model.layers={source_model.layer_specs} pero la config pide {normalize_layers(requested)}"
        )


def export_hybrid_step_onnx(model: HybridStackForecaster, path: str | Path) -> None:
    """Exporta el paso (opset 17, sin Loop/Scan). La metadata la escribe el llamador (``export_onnx``)."""
    model.eval().cpu()
    features = torch.zeros((1, model.n_features), dtype=torch.float32)
    state = model.initial_hidden(1, dtype=torch.float32)
    torch.onnx.export(
        HybridStepExport(model).eval(),
        (features, state),
        str(path),
        input_names=["features", "state_in"],
        output_names=["prediction", "state_out"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
