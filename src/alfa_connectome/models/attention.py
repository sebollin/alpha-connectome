"""Atención causal de ventana deslizante con caché KV para el alumno WNN33 (constructor 44, E102/E103).

Piezas:

* ``CausalWindowAttention``: capa autónoma ``d_in → d_model`` con ``n_blocks`` bloques transformer pre-norm
  (atención multi-cabeza + MLP, residuales) y una ``LayerNorm`` final. Cada fila atiende a las últimas ``window`` = W
  filas de la secuencia **incluida ella misma**.

  Estado: parte de UN tensor plano ``(B, S)`` con un anillo de W filas por bloque::

      [t (1)] [valid (W)] + por bloque [K^T (kv_heads, head_dim, W)] [V (kv_heads, W, head_dim)]

  ``t`` cuenta las filas ya procesadas (float exacto hasta 2^24; la plantilla lo pone en 0 al cambiar ``seq_ix``). La
  fila r vive en el slot ``r mod W``; ``valid`` vale 1 en los slots escritos. Cada paso escribe t+1, valid y k/v de la
  fila actual con UN ``ScatterElements`` sobre el estado de entrada (que ya es el estado de salida: una sola copia
  del caché), lo parte con UN ``Split`` y atiende sobre el anillo completo. Los slots no escritos (t < W: principio de
  secuencia) se enmascaran con ``log(valid)`` en inferencia y con la misma regla (fila < 0) en entrenamiento.

  Posición: sesgo relativo por cabeza y por antigüedad (``age = 0..W-1``) sumado a los logits. ``position: learned``
  lo entrena (inicializado con las pendientes ALiBi); ``position: alibi`` lo deja fijo. En el paso, el sesgo rotado
  del anillo es una ventana contigua de una tabla de 2W columnas (un ``Slice``: un ``Gather`` sobre un inicializador lo
  cuantizaría ``quantize_dynamic``). ``kv_heads < n_heads`` es atención de consultas agrupadas (GQA; ``kv_heads: 1`` =
  multi-query): achica el caché.

  ``sequence`` procesa un trozo TBPTT completo con atención en bandas (bloques de W consultas contra 2W claves),
  arrancando desde el anillo del trozo anterior; ``step`` es la recurrencia fila a fila. Ambos dan lo mismo (tests de
  constructor 44). Para registrarla como ``kind: attn`` en el apilado híbrido de constructor 43 alcanza con
  ``state_size``, ``sequence(x, state)`` y ``step(x, state)``; ``step_in`` permite además que el apilado escriba su propio
  estado en el mismo ``ScatterElements``.

* ``WNN33AttentionForecaster`` (``architecture: wnn33_attention``): alumno 112 → ``input_transform`` opcional →
  núcleo → ``Linear(2)``, con ``attention_position``:

  - ``after``  (E103a, GRU → attn): GRU ``d_model × n_layers`` y luego la atención sobre los estados de la GRU;
  - ``before`` (E103b, attn → GRU): atención sobre una proyección lineal de x y luego la GRU;
  - ``only``   (E102/E103c): sólo atención sobre una proyección lineal de x.

  El estado exportado es un único tensor ``(1, S)``: ``[h de la GRU por capa (n_layers·d_model)] + [atención]``.

Config YAML (sección ``model``)::

    attention_position: after        # after | before | only
    d_model: 256                     # ancho de la GRU (after/before); prohibido con only
    n_layers: 1                      # capas de la GRU (after/before); prohibido con only
    input_transform: {...}           # igual que la GRU
    attention:
      window: 128                    # W: filas atendidas, incluida la actual
      d_model: 128                   # ancho del flujo residual (after: por defecto el de la GRU)
      n_heads: 4                     # cabezas de consulta
      kv_heads: 1                    # cabezas de clave/valor (divide a n_heads; por defecto = n_heads)
      head_dim: 32                   # por defecto d_model / n_heads
      n_blocks: 1
      mlp_ratio: 2                   # 0 = bloque sin MLP
      position: learned              # learned | alibi

Sin las claves ``attention``/``attention_position`` el entrenamiento construye ``wnn33_direct_gru`` como antes.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gru import _input_transform_spec

_MASK_NEGATIVE = 1.0e9
ATTENTION_POSITIONS = ("after", "before", "only")
_ATTENTION_KEYS = {"window", "d_model", "n_heads", "kv_heads", "head_dim", "n_blocks", "mlp_ratio", "position"}


def _alibi_slopes(n_heads: int) -> list[float]:
    return [2.0 ** (-8.0 * (index + 1) / n_heads) for index in range(n_heads)]


def normalize_attention_config(value, default_d_model: int | None = None) -> dict:
    """Valida ``model.attention`` y devuelve la forma canónica guardada en el checkpoint."""
    if not isinstance(value, dict):
        raise ValueError("model.attention debe ser un mapa")
    unknown = sorted(set(value) - _ATTENTION_KEYS)
    if unknown:
        raise ValueError(f"claves desconocidas en model.attention: {unknown}")
    window = int(value.get("window", 128))
    if not 2 <= window <= 1024:
        raise ValueError("model.attention.window debe estar entre 2 y 1024")
    d_model = value.get("d_model", default_d_model)
    if d_model is None:
        raise ValueError("model.attention.d_model es obligatorio con attention_position before/only")
    d_model = int(d_model)
    if not 8 <= d_model <= 1024:
        raise ValueError("model.attention.d_model debe estar entre 8 y 1024")
    n_heads = int(value.get("n_heads", 1))
    if not 1 <= n_heads <= 8:
        raise ValueError("model.attention.n_heads debe estar entre 1 y 8")
    kv_heads = int(value.get("kv_heads", n_heads))
    if kv_heads < 1 or n_heads % kv_heads:
        raise ValueError("model.attention.kv_heads debe dividir a n_heads")
    if "head_dim" in value:
        head_dim = int(value["head_dim"])
    else:
        if d_model % n_heads:
            raise ValueError("model.attention.d_model debe ser múltiplo de n_heads (o fijá head_dim)")
        head_dim = d_model // n_heads
    if not 4 <= head_dim <= 256:
        raise ValueError("model.attention.head_dim debe estar entre 4 y 256")
    n_blocks = int(value.get("n_blocks", 1))
    if not 1 <= n_blocks <= 4:
        raise ValueError("model.attention.n_blocks debe estar entre 1 y 4")
    mlp_ratio = float(value.get("mlp_ratio", 2))
    if mlp_ratio < 0.0 or mlp_ratio > 8.0 or int(round(mlp_ratio * d_model)) != mlp_ratio * d_model:
        raise ValueError("model.attention.mlp_ratio debe estar en [0, 8] y dar un ancho entero")
    position = str(value.get("position", "learned")).lower()
    if position not in {"learned", "alibi"}:
        raise ValueError("model.attention.position debe ser 'learned' o 'alibi'")
    return {
        "window": window,
        "d_model": d_model,
        "n_heads": n_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "n_blocks": n_blocks,
        "mlp_ratio": int(mlp_ratio) if float(mlp_ratio).is_integer() else mlp_ratio,
        "position": position,
    }


def _batch_rows(index: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Índices constantes ``(1,n)`` → ``(B,n)``; con B = 1 (export) no agrega nodos ``Expand``."""
    return index if reference.shape[0] == 1 else index.expand(reference.shape[0], -1)


def _ring_order(t: torch.Tensor, window: int) -> torch.Tensor:
    """``(B,)`` filas procesadas → ``(B, W)``: slot que ocupa cada una de las últimas W filas, de la más vieja a la nueva."""
    return (t.long().reshape(-1, 1) + torch.arange(window, device=t.device)) % window


class _AttentionBlock(nn.Module):
    """Bloque pre-norm: ``x + Attn(LN(x))`` y luego ``x + MLP(LN(x))``; caché en anillo de W filas."""

    def __init__(
        self, d_model: int, n_heads: int, kv_heads: int, head_dim: int, window: int, mlp_ratio: float, position: str
    ):
        super().__init__()
        self.d_model, self.n_heads, self.kv_heads = int(d_model), int(n_heads), int(kv_heads)
        self.head_dim, self.window = int(head_dim), int(window)
        self.groups = self.n_heads // self.kv_heads
        self.q_size = self.n_heads * self.head_dim
        self.kv_size = self.kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, self.q_size + 2 * self.kv_size)
        self.out = nn.Linear(self.q_size, self.d_model)
        hidden = int(round(mlp_ratio * self.d_model))
        self.has_mlp = hidden > 0
        if self.has_mlp:
            self.norm2 = nn.LayerNorm(self.d_model)
            self.fc1 = nn.Linear(self.d_model, hidden)
            self.fc2 = nn.Linear(hidden, self.d_model)
        slopes = torch.tensor(_alibi_slopes(self.n_heads), dtype=torch.float32)
        bias = -slopes[:, None] * torch.arange(self.window, dtype=torch.float32)[None, :]  # (H, W) por antigüedad
        if position == "learned":
            self.rel_bias = nn.Parameter(bias)
        else:
            self.register_buffer("rel_bias", bias, persistent=True)
        # Banda causal de ``sequence``: consulta i del bloque contra 2W claves, antigüedad W + i - j.
        age = self.window + torch.arange(self.window)[:, None] - torch.arange(2 * self.window)[None, :]
        self.register_buffer("band_age", age.clamp(0, self.window - 1), persistent=False)
        self.register_buffer("band_allowed", (age >= 0) & (age < self.window), persistent=False)
        # Paso: con la fila actual en el slot ``pos``, el slot s tiene antigüedad (pos - s) mod W, que es la ventana
        # [W-1-pos, 2W-1-pos) de esta tabla invertida de 2W columnas.
        self.register_buffer(
            "ring_age_index", (2 * self.window - 1 - torch.arange(2 * self.window)) % self.window, persistent=False
        )

    @property
    def cache_size(self) -> int:
        return 2 * self.kv_size * self.window

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        if not self.has_mlp:
            return x
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))

    # --- trozo TBPTT ----------------------------------------------------------------------------------------------
    def sequence(self, x: torch.Tensor, cache: torch.Tensor, t0: torch.Tensor, mask_add: torch.Tensor):
        """``x=(B,T,d)``, anillo ``(B, cache_size)``, ``t0=(B,)`` filas previas, ``mask_add=(B, W+T_pad)``."""
        batch, steps, _ = x.shape
        heads, kv_heads, head_dim, window = self.n_heads, self.kv_heads, self.head_dim, self.window
        n_blocks = -(-steps // window)
        pad = n_blocks * window - steps
        split = self.kv_size * window
        kt_ring = cache[:, :split].reshape(batch, kv_heads, head_dim, window)
        v_ring = cache[:, split:].reshape(batch, kv_heads, window, head_dim)
        order = _ring_order(t0, window)  # anillo → cronológico
        k_old = torch.gather(kt_ring, 3, order[:, None, None, :].expand(-1, kv_heads, head_dim, -1)).transpose(-1, -2)
        v_old = torch.gather(v_ring, 2, order[:, None, :, None].expand(-1, kv_heads, -1, head_dim))
        qkv = self.qkv(self.norm1(x))
        q = qkv[..., : self.q_size].reshape(batch, steps, heads, head_dim).transpose(1, 2)  # (B,H,T,dh)
        k = qkv[..., self.q_size : self.q_size + self.kv_size].reshape(batch, steps, kv_heads, head_dim).transpose(1, 2)
        v = qkv[..., self.q_size + self.kv_size :].reshape(batch, steps, kv_heads, head_dim).transpose(1, 2)
        keys = torch.cat((k_old, k), dim=2)  # (B,kvH,W+T,dh)
        values = torch.cat((v_old, v), dim=2)
        # Últimas W filas de vuelta al anillo: el slot s guarda la fila r ≡ s (mod W).
        back = (torch.arange(window, device=x.device) - (t0.long() + steps).reshape(-1, 1)) % window
        kt_next = torch.gather(keys[:, :, -window:], 2, back[:, None, :, None].expand(-1, kv_heads, -1, head_dim))
        v_next = torch.gather(values[:, :, -window:], 2, back[:, None, :, None].expand(-1, kv_heads, -1, head_dim))
        next_cache = torch.cat((kt_next.transpose(-1, -2).reshape(batch, -1), v_next.reshape(batch, -1)), dim=1)
        if self.groups > 1:
            keys = keys.repeat_interleave(self.groups, dim=1)
            values = values.repeat_interleave(self.groups, dim=1)
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            keys = F.pad(keys, (0, 0, 0, pad))
            values = F.pad(values, (0, 0, 0, pad))
        key_blocks = keys.reshape(batch, heads, n_blocks + 1, window, head_dim)
        value_blocks = values.reshape(batch, heads, n_blocks + 1, window, head_dim)
        keys2 = torch.cat((key_blocks[:, :, :-1], key_blocks[:, :, 1:]), dim=3)  # (B,H,nb,2W,dh)
        values2 = torch.cat((value_blocks[:, :, :-1], value_blocks[:, :, 1:]), dim=3)
        mask_blocks = mask_add.reshape(batch, n_blocks + 1, window)
        mask2 = torch.cat((mask_blocks[:, :-1], mask_blocks[:, 1:]), dim=2)  # (B,nb,2W)
        band = torch.where(
            self.band_allowed, self.rel_bias[:, self.band_age], torch.full_like(self.rel_bias[:, :1, None], -_MASK_NEGATIVE)
        )  # (H,W,2W)
        queries = q.reshape(batch, heads, n_blocks, window, head_dim) * self.scale
        scores = torch.matmul(queries, keys2.transpose(-1, -2))  # (B,H,nb,W,2W)
        scores = scores + band[None, :, None] + mask2[:, None, :, None, :]
        attended = torch.matmul(torch.softmax(scores, dim=-1), values2)
        attended = attended.reshape(batch, heads, n_blocks * window, head_dim)[:, :, :steps]
        attended = attended.transpose(1, 2).reshape(batch, steps, self.q_size)
        y = self._mlp(x + self.out(attended))
        return y, next_cache

    # --- paso -----------------------------------------------------------------------------------------------------
    def project(self, x: torch.Tensor):
        """Una fila ``(B,d)`` → ``q`` ya escalado ``(B,kvH,G,dh)``, ``k (B,kv)``, ``v (B,kv)``."""
        qkv = self.qkv(self.norm1(x))
        q = (qkv[:, : self.q_size] * self.scale).reshape(-1, self.kv_heads, self.groups, self.head_dim)
        return q, qkv[:, self.q_size : self.q_size + self.kv_size], qkv[:, self.q_size + self.kv_size :]

    def attend(
        self, x: torch.Tensor, q: torch.Tensor, kt_flat: torch.Tensor, v_flat: torch.Tensor, start, mask_add: torch.Tensor
    ) -> torch.Tensor:
        """Atiende sobre el anillo ya escrito (incluye la fila actual); ``start = W-1-pos`` (0-d)."""
        kt_ring = kt_flat.reshape(-1, self.kv_heads, self.head_dim, self.window)
        v_ring = v_flat.reshape(-1, self.kv_heads, self.window, self.head_dim)
        table = self.rel_bias[:, self.ring_age_index].reshape(self.kv_heads, self.groups, 2 * self.window)  # constante
        scores = torch.matmul(q, kt_ring) + (torch.narrow(table, 2, start, self.window) + mask_add)
        attended = torch.matmul(torch.softmax(scores, dim=-1), v_ring).reshape(-1, self.q_size)
        return self._mlp(x + self.out(attended))

    def write_offsets(self, base: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Constantes ``(C, M)``: k/v de la fila actual van a ``base + C + pos·M`` del estado plano."""
        window, head_dim = self.window, self.head_dim
        channel = torch.arange(self.kv_size)
        k_const = base + channel * window  # K^T (kvH, dh, W): canal c, slot pos → c·W + pos
        head, dim = channel // head_dim, channel % head_dim
        v_const = base + self.kv_size * window + head * window * head_dim + dim  # V (kvH, W, dh) → h·W·dh + pos·dh + i
        mult = torch.cat((torch.ones(self.kv_size, dtype=torch.long), torch.full((self.kv_size,), head_dim)))
        return torch.cat((k_const, v_const)), mult


class CausalWindowAttention(nn.Module):
    """Capa de atención causal de ventana W con caché KV en un estado plano (ver docstring del módulo)."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        window: int = 128,
        n_heads: int = 1,
        n_blocks: int = 1,
        mlp_ratio: float = 2,
        position: str = "learned",
        kv_heads: int | None = None,
        head_dim: int | None = None,
    ):
        super().__init__()
        self.d_in, self.d_model, self.window = int(d_in), int(d_model), int(window)
        self.n_heads, self.n_blocks = int(n_heads), int(n_blocks)
        self.kv_heads = self.n_heads if kv_heads is None else int(kv_heads)
        self.head_dim = self.d_model // self.n_heads if head_dim is None else int(head_dim)
        self.in_proj = nn.Identity() if self.d_in == self.d_model else nn.Linear(self.d_in, self.d_model)
        self.blocks = nn.ModuleList(
            _AttentionBlock(self.d_model, self.n_heads, self.kv_heads, self.head_dim, self.window, mlp_ratio, position)
            for _ in range(self.n_blocks)
        )
        self.norm = nn.LayerNorm(self.d_model)

    @property
    def state_size(self) -> int:
        return 1 + self.window + sum(block.cache_size for block in self.blocks)

    @property
    def output_size(self) -> int:
        return self.d_model

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros((int(batch_size), self.state_size), device=device, dtype=dtype or torch.float32)

    def _check_state(self, state: torch.Tensor | None, batch: int, reference: torch.Tensor) -> torch.Tensor:
        if state is None:
            return self.initial_state(batch, device=reference.device, dtype=reference.dtype)
        if tuple(state.shape) != (batch, self.state_size):
            raise ValueError(f"estado de atención debe tener forma {(batch, self.state_size)}, recibido {tuple(state.shape)}")
        return state

    def sequence(self, x: torch.Tensor, state: torch.Tensor | None = None):
        """``x=(B,T,d_in)`` → ``(y=(B,T,d_model), estado (B, state_size))``; arranca desde el anillo recibido."""
        batch, steps = x.shape[0], x.shape[1]
        state = self._check_state(state, batch, x)
        window = self.window
        t0 = state[:, 0]
        n_blocks = -(-steps // window)
        # Caché cronológico = filas t0-W .. t0-1 (válidas si ≥ 0), luego las filas nuevas (+ relleno).
        rows = t0[:, None] - window + torch.arange(window, device=x.device, dtype=x.dtype)[None, :]
        valid = torch.cat(
            ((rows >= 0).to(x.dtype), torch.ones((batch, n_blocks * window), dtype=x.dtype, device=x.device)), dim=1
        )
        mask_add = (valid - 1.0) * _MASK_NEGATIVE
        value = self.in_proj(x)
        caches = []
        offset = 1 + window
        for block in self.blocks:
            value, cache = block.sequence(value, state[:, offset : offset + block.cache_size], t0, mask_add)
            caches.append(cache)
            offset += block.cache_size
        t1 = t0 + steps
        valid_ring = (torch.arange(window, device=x.device, dtype=x.dtype)[None, :] < t1[:, None]).to(x.dtype)
        return self.norm(value), torch.cat((t1[:, None], valid_ring, *caches), dim=1)

    def step(self, x: torch.Tensor, state: torch.Tensor | None = None):
        """``x=(B,d_in)`` → ``(y=(B,d_model), estado)``: una fila; exportable a ONNX sin Loop/Scan."""
        return self.step_in(x, self._check_state(state, x.shape[0], x))

    def step_in(self, x: torch.Tensor, state: torch.Tensor, offset: int = 0, extra_index=None, extra_updates=None):
        """Paso sobre un estado plano mayor donde la capa vive en ``[offset, offset + state_size)``.

        ``extra_index``/``extra_updates`` (índices constantes y valores ``(B,n)``) se escriben en el mismo
        ``ScatterElements`` que t, valid y k/v del primer bloque (así el apilado copia su estado una sola vez).
        Devuelve ``(y, estado nuevo completo)``.
        """
        window = self.window
        t = state[:, offset : offset + 1]
        if t.shape[0] > 1 and not torch.jit.is_tracing() and not bool((t == t[:1]).all()):
            raise ValueError("CausalWindowAttention.step requiere que todas las filas del lote estén en el mismo paso t")
        pos = torch.fmod(t, float(window)).long()  # (B,1): slot de la fila actual (t ≥ 0)
        pos_scalar = pos.reshape(()) if pos.shape[0] == 1 else pos[0, 0]
        start = (window - 1) - pos_scalar
        sizes = [offset, 1, window]
        for block in self.blocks:
            sizes.extend((block.cache_size // 2, block.cache_size // 2))
        sizes.append(state.shape[1] - sum(sizes))
        value = self.in_proj(x)
        mask_add = None
        base = offset + 1 + window
        for index, block in enumerate(self.blocks):
            q, k, v = block.project(value)
            const, mult = block.write_offsets(base)
            base += block.cache_size
            write_index = (const.to(pos.device) + pos * mult.to(pos.device),)  # (B, 2kv)
            updates = (k, v)
            if index == 0:
                head = torch.tensor([[offset, offset + 1]], device=pos.device)
                write_index = (_batch_rows(head[:, :1], pos), head[:, 1:] + pos, *write_index)
                updates = (t + 1.0, torch.ones_like(t), *updates)
                if extra_index is not None:
                    write_index = (_batch_rows(extra_index.to(pos.device), pos), *write_index)
                    updates = (extra_updates, *updates)
            state = torch.scatter(state, 1, torch.cat(write_index, dim=1), torch.cat(updates, dim=1))
            parts = torch.split(state, [size for size in sizes if size > 0], dim=1)
            parts = parts if offset > 0 else (None, *parts)
            if mask_add is None:
                mask_add = torch.log(parts[2]).reshape(-1, 1, 1, window)  # valid ∈ {0,1} → {-inf, 0}
            value = block.attend(value, q, parts[3 + 2 * index], parts[4 + 2 * index], start, mask_add)
        return self.norm(value), state


def _gru_cell_step(gru: nn.GRU, layer: int, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Celda GRU explícita con los pesos de ``nn.GRU`` (orden r, z, n): sólo Linear/Sigmoid/Tanh en ONNX."""
    gi = F.linear(x, getattr(gru, f"weight_ih_l{layer}"), getattr(gru, f"bias_ih_l{layer}"))
    gh = F.linear(h, getattr(gru, f"weight_hh_l{layer}"), getattr(gru, f"bias_hh_l{layer}"))
    d = h.shape[-1]
    rz = torch.sigmoid(gi[:, : 2 * d] + gh[:, : 2 * d])
    r, z = rz[:, :d], rz[:, d:]
    n = torch.tanh(gi[:, 2 * d :] + r * gh[:, 2 * d :])
    return n + z * (h - n)


class WNN33AttentionForecaster(nn.Module):
    """Alumno WNN33 con atención causal con caché KV sola o encadenada con una GRU (constructor 44)."""

    is_attention = True
    is_cached_window = False
    has_ema_bank = False
    has_event_coordinates = False
    has_tail_head = False
    has_bin_head = False
    has_factorized_head = False
    ema_bank = None
    tail_head_config = None
    bin_head_config = None
    bank_count = 0
    event_state_dim = 0

    def __init__(
        self,
        n_features: int = 112,
        n_outputs: int = 2,
        attention: dict | None = None,
        attention_position: str = "only",
        d_model: int | None = None,
        n_layers: int | None = None,
        input_transform: dict | None = None,
    ):
        super().__init__()
        self.n_features, self.n_outputs = int(n_features), int(n_outputs)
        self.attention_position = str(attention_position).lower()
        if self.attention_position not in ATTENTION_POSITIONS:
            raise ValueError(f"model.attention_position debe ser uno de {list(ATTENTION_POSITIONS)}")
        if attention is None:
            raise ValueError("wnn33_attention requiere model.attention")
        if self.attention_position == "only":
            if d_model is not None or n_layers is not None:
                raise ValueError(
                    "model.attention_position=only no usa GRU: quitá model.d_model/model.n_layers "
                    "(el ancho va en model.attention.d_model)"
                )
            self.gru_d_model, self.gru_layers = 0, 0
        else:
            if d_model is None or isinstance(d_model, (list, tuple)):
                raise ValueError("model.attention_position after/before requiere model.d_model entero (ancho de la GRU)")
            self.gru_d_model = int(d_model)
            self.gru_layers = int(1 if n_layers is None else n_layers)
            if self.gru_d_model <= 0 or not 1 <= self.gru_layers <= 4:
                raise ValueError("la GRU de wnn33_attention requiere d_model > 0 y 1 a 4 capas")
        default_attention_width = self.gru_d_model if self.attention_position == "after" else None
        self.attention_config = normalize_attention_config(attention, default_attention_width)
        spec = self.attention_config
        self.input_transform = _input_transform_spec(input_transform, self.n_features)
        if self.input_transform is None:
            self.register_buffer("input_center", torch.empty(0), persistent=False)
            self.register_buffer("input_scale", torch.empty(0), persistent=False)
        else:
            self.register_buffer("input_center", torch.tensor(self.input_transform["center"], dtype=torch.float32))
            self.register_buffer("input_scale", torch.tensor(self.input_transform["scale"], dtype=torch.float32))
        attention_input = self.gru_d_model if self.attention_position == "after" else self.n_features
        if self.attention_position == "after":
            self.gru = nn.GRU(self.n_features, self.gru_d_model, self.gru_layers, batch_first=True)
        self.attn = CausalWindowAttention(
            attention_input,
            spec["d_model"],
            window=spec["window"],
            n_heads=spec["n_heads"],
            n_blocks=spec["n_blocks"],
            mlp_ratio=spec["mlp_ratio"],
            position=spec["position"],
            kv_heads=spec["kv_heads"],
            head_dim=spec["head_dim"],
        )
        if self.attention_position == "before":
            self.gru = nn.GRU(spec["d_model"], self.gru_d_model, self.gru_layers, batch_first=True)
        # Con ``only`` no existe ``self.gru``: ``hasattr(model, "gru")`` sigue significando "tiene GRU" en train_wnn33.
        head_input = self.gru_d_model if self.attention_position == "before" else spec["d_model"]
        self.head = nn.Linear(head_input, self.n_outputs)
        self.register_buffer("gru_write_index", torch.arange(self.gru_state_size)[None, :], persistent=False)

    # --- contrato de configuración/estado -------------------------------------------------------------------------
    @property
    def config(self) -> dict:
        out = {
            "architecture": "wnn33_attention",
            "n_features": self.n_features,
            "n_outputs": self.n_outputs,
            "attention_position": self.attention_position,
            "attention": dict(self.attention_config),
        }
        if self.attention_position != "only":
            out["d_model"] = self.gru_d_model
            out["n_layers"] = self.gru_layers
        if self.input_transform is not None:
            out["input_transform"] = dict(self.input_transform)
        return out

    @property
    def gru_state_size(self) -> int:
        return self.gru_d_model * self.gru_layers

    @property
    def state_size(self) -> int:
        return self.gru_state_size + self.attn.state_size

    @property
    def state_shape(self) -> tuple[int]:
        return (self.state_size,)

    @property
    def tail_parameter_count(self) -> int:
        return 0

    @property
    def tail_bytes_fp32(self) -> int:
        return 0

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros((int(batch_size), self.state_size), device=device, dtype=dtype or torch.float32)

    def _check_state(self, state: torch.Tensor | None, batch: int, reference: torch.Tensor) -> torch.Tensor:
        if state is None:
            return self.initial_state(batch, device=reference.device, dtype=reference.dtype)
        if tuple(state.shape) != (batch, self.state_size):
            raise ValueError(
                f"estado wnn33_attention debe tener forma {(batch, self.state_size)}, recibido {tuple(state.shape)}"
            )
        return state

    def _transform_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Misma transformación congelada que ``WNN33GRUForecaster``."""
        if self.input_transform is None:
            return x
        normalized = (x - self.input_center.to(dtype=x.dtype, device=x.device)) / self.input_scale.to(
            dtype=x.dtype, device=x.device
        )
        if self.input_transform["kind"] in {"robust_tanh", "standardize_tanh"}:
            soft_clip = float(self.input_transform["soft_clip"])
            return soft_clip * torch.tanh(normalized / soft_clip)
        return normalized

    # --- GRU ------------------------------------------------------------------------------------------------------
    def _gru_sequence(self, value: torch.Tensor, flat: torch.Tensor):
        batch = value.shape[0]
        h0 = flat.reshape(batch, self.gru_layers, self.gru_d_model).transpose(0, 1).contiguous()
        output, h_n = self.gru(value, h0)
        return output, h_n.transpose(0, 1).reshape(batch, self.gru_state_size)

    def _gru_step(self, value: torch.Tensor, state: torch.Tensor):
        """GRU explícita sobre ``state[:, :gru_state_size]`` → ``(salida, h nuevo plano (B, L·d))``."""
        if self.gru_layers == 1:
            hidden = (state[:, : self.gru_d_model],)
        else:
            hidden = torch.split(state[:, : self.gru_state_size], self.gru_d_model, dim=1)
        states = []
        for layer, h in enumerate(hidden):
            value = _gru_cell_step(self.gru, layer, value, h)
            states.append(value)
        return value, torch.cat(states, dim=1) if len(states) > 1 else states[0]

    # --- forward/step ---------------------------------------------------------------------------------------------
    def forward(
        self,
        features: torch.Tensor,
        h0: torch.Tensor | None = None,
        bank0: torch.Tensor | None = None,
        event_state0: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
    ):
        """``features=(B,T,112)`` y estado plano ``(B,S)`` → ``(prediction (B,T,2), estado)`` [+ aux None, hidden]."""
        if bank0 is not None or event_state0 is not None:
            raise ValueError("wnn33_attention no admite bank0 ni event_state0")
        if features.ndim == 2:
            return self.step(features, h0, return_aux=return_aux)
        if features.ndim != 3 or features.shape[-1] != self.n_features:
            raise ValueError(f"WNN33AttentionForecaster.forward requiere features=(B,T,{self.n_features})")
        state = self._check_state(h0, features.shape[0], features)
        gru_flat, attn_flat = state[:, : self.gru_state_size], state[:, self.gru_state_size :]
        value = self._transform_inputs(features)
        next_gru = None
        if self.attention_position == "after":
            value, next_gru = self._gru_sequence(value, gru_flat)
        value, next_attn = self.attn.sequence(value, attn_flat)
        if self.attention_position == "before":
            value, next_gru = self._gru_sequence(value, gru_flat)
        next_state = next_attn if next_gru is None else torch.cat((next_gru, next_attn), dim=1)
        result = [self.head(value), next_state]
        if return_aux:
            result.append(None)
        if return_hidden:
            result.append(value)
        return tuple(result)

    def step(self, features: torch.Tensor, state: torch.Tensor | None = None, return_aux: bool = False):
        """``features=(B,112)`` → ``(prediction (B,2), estado (B,S))``; es el grafo que se exporta a ONNX.

        after/only: un ``ScatterElements`` (h de la GRU, t, valid, k/v) + un ``Split`` por bloque; before: más un
        ``ScatterElements`` final para el h de la GRU, que depende de la salida de la atención.
        """
        if features.ndim != 2 or features.shape[-1] != self.n_features:
            raise ValueError(f"WNN33AttentionForecaster.step requiere features=(B,{self.n_features})")
        state = self._check_state(state, features.shape[0], features)
        value = self._transform_inputs(features)
        extra_index = extra_updates = None
        if self.attention_position == "after":
            value, extra_updates = self._gru_step(value, state)
            extra_index = self.gru_write_index
        value, state = self.attn.step_in(value, state, self.gru_state_size, extra_index, extra_updates)
        if self.attention_position == "before":
            value, h_new = self._gru_step(value, state)
            state = torch.scatter(state, 1, _batch_rows(self.gru_write_index, state), h_new)
        result = (self.head(value), state)
        return (*result, None) if return_aux else result


class AttentionStepExport(nn.Module):
    """Contrato ONNX del envío: ``(features (1,112), state_in (1,S)) → (prediction (1,2), state_out (1,S))``."""

    def __init__(self, model: WNN33AttentionForecaster):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor, state: torch.Tensor):
        return self.model.step(features, state)


_ALLOWED_MODEL_KEYS = {
    "architecture", "attention", "attention_position", "d_model", "n_layers", "input_transform", "n_features",
    "n_outputs", "dropout", "rnn", "n_heads", "residual",
}


def build_attention_forecaster(model_cfg: dict) -> WNN33AttentionForecaster:
    """Fábrica estricta desde la sección ``model`` del YAML; combinaciones no soportadas → ValueError claro.

    ``n_heads``/``residual`` de primer nivel son claves históricas que ``wnn33_direct_gru`` también ignora (las
    cabezas de la atención van en ``model.attention.n_heads``).
    """
    architecture = str(model_cfg.get("architecture", "wnn33_direct_gru"))
    if architecture not in {"wnn33_direct_gru", "wnn33_attention"}:
        raise ValueError(f"model.attention no se combina con model.architecture={architecture}")
    unsupported = sorted(set(model_cfg) - _ALLOWED_MODEL_KEYS)
    if unsupported:
        raise ValueError(f"model.attention no admite todavía: {unsupported}")
    if float(model_cfg.get("dropout", 0.0) or 0.0) != 0.0:
        raise ValueError("model.attention no admite dropout > 0")
    if str(model_cfg.get("rnn", "gru") or "gru").lower() != "gru":
        raise ValueError("model.attention sólo se encadena con model.rnn=gru")
    if "attention" not in model_cfg:
        raise ValueError("model.attention_position/wnn33_attention requieren model.attention")
    if int(model_cfg.get("n_features", 112)) != 112 or int(model_cfg.get("n_outputs", 2)) != 2:
        raise ValueError("wnn33_attention requiere 112 features y 2 salidas")
    position = str(model_cfg.get("attention_position", "only")).lower()
    return WNN33AttentionForecaster(
        n_features=112,
        n_outputs=2,
        attention=model_cfg["attention"],
        attention_position=position,
        d_model=model_cfg.get("d_model"),
        n_layers=model_cfg.get("n_layers"),
        input_transform=model_cfg.get("input_transform"),
    )


def uses_attention(model_cfg: dict) -> bool:
    """True si la sección ``model`` pide el alumno con atención (``attention``/``attention_position`` o la arquitectura)."""
    return (
        "attention" in model_cfg
        or "attention_position" in model_cfg
        or str(model_cfg.get("architecture", "")) == "wnn33_attention"
    )


def check_init_checkpoint_compat(model_cfg: dict, source_model: nn.Module) -> None:
    """``--init-checkpoint``: la config y el checkpoint deben pedir la misma atención (o ninguna)."""
    requested = uses_attention(model_cfg)
    source_is_attention = bool(getattr(source_model, "is_attention", False))
    if requested != source_is_attention:
        raise ValueError(
            "--init-checkpoint y la config no coinciden en model.attention "
            f"(checkpoint: {'con' if source_is_attention else 'sin'} atención; config: {'con' if requested else 'sin'})"
        )
    if not requested:
        return
    target = build_attention_forecaster(model_cfg).config
    source = source_model.config
    for key in ("attention_position", "attention", "d_model", "n_layers"):
        if target.get(key) != source.get(key):
            raise ValueError(
                f"--init-checkpoint es model.{key}={source.get(key)} pero la config pide model.{key}={target.get(key)}"
            )
    if (target.get("input_transform") is None) != (source.get("input_transform") is None):
        raise ValueError("--init-checkpoint y la config no coinciden en model.input_transform")


def export_attention_step(model: WNN33AttentionForecaster, path) -> None:
    """Exporta el paso a ONNX opset 17: sin Loop/Scan, estado único ``(1,S)``, softmax fp32.

    La escala ``1/sqrt(head_dim)`` se pliega en las filas de q de ``qkv`` (copia del modelo; el original no cambia).
    """
    export_model = copy.deepcopy(model).eval().cpu()
    with torch.no_grad():
        for block in export_model.attn.blocks:
            block.qkv.weight[: block.q_size] *= block.scale
            block.qkv.bias[: block.q_size] *= block.scale
            block.scale = 1.0
    features = torch.zeros((1, export_model.n_features), dtype=torch.float32)
    state = export_model.initial_state(1)
    torch.onnx.export(
        AttentionStepExport(export_model).eval(),
        (features, state),
        str(path),
        input_names=["features", "state_in"],
        output_names=["prediction", "state_out"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def attention_state_layout(model: WNN33AttentionForecaster) -> dict:
    """Descripción del estado plano para la metadata ONNX."""
    blocks = [
        {"kt": [block.kv_heads, block.head_dim, block.window], "v": [block.kv_heads, block.window, block.head_dim]}
        for block in model.attn.blocks
    ]
    return {
        "order": "gru_h_per_layer, t, valid[W], then per block kt, v (ring: row r at slot r mod W)",
        "gru": [model.gru_layers, model.gru_d_model],
        "window": model.attn.window,
        "blocks": blocks,
        "size": int(model.state_size),
    }


__all__ = [
    "ATTENTION_POSITIONS",
    "AttentionStepExport",
    "CausalWindowAttention",
    "WNN33AttentionForecaster",
    "attention_state_layout",
    "build_attention_forecaster",
    "check_init_checkpoint_compat",
    "export_attention_step",
    "normalize_attention_config",
    "uses_attention",
]
