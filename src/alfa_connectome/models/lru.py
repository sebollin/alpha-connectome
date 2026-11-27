"""Recurrencias lineales diagonales complejas para el alumno WNN33 (constructor 43, E101).

Dos familias comparten el mismo núcleo ``h_t = λ ⊙ h_(t-1) + B̃ z_t`` con ``λ`` complejo diagonal, representado con
pares reales ``[re | im]``:

* ``lru``: Linear Recurrent Unit (Orvieto et al. 2023). ``λ = exp(-exp(ν) + i·exp(θ))`` con inicialización en anillo
  (``r_min ≤ |λ| ≤ r_max``, fase en ``[0, max_phase]``) y normalización ``γ = sqrt(1 - |λ|²)`` (parámetro ``γ_log``).
* ``s4d``: espacio de estados diagonal (S4D-Lin o S4D-Inv) discretizado con ZOH, ``λ = exp(Δ·A)`` y
  ``B̃ = (λ - 1)/A · B``. Se usa la forma MIMO (estilo S5): un estado complejo de ``state`` modos compartido por los
  ``d`` canales, con un ``Δ`` aprendible por modo. La forma SISO original (``d × N`` estados) no entra en el
  presupuesto de inferencia paso a paso.

El bloque (igual para ambas): ``u = in_proj(x)`` (sólo si cambia el ancho) → ``z = LayerNorm(u)`` (opcional) →
recurrencia → ``y = Re(C h) + D ⊙ z`` → GELU → GLU o MLP → ``u + f``.

Entrenamiento: scan por trozos (Toeplitz de potencias ``λ^m`` dentro de cada trozo de ``scan_chunk`` pasos, con el
estado acarreado entre trozos), exacto respecto de la recurrencia secuencial salvo redondeo. Inferencia: ``step`` es
sólo elementwise + MatMul (sin Loop/Scan), y las MatMul se cuantizan a int8 con ``quantize_dynamic``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LINEAR_KINDS = ("lru", "s4d")


def _complex_mul(a_re, a_im, b_re, b_im):
    return a_re * b_re - a_im * b_im, a_re * b_im + a_im * b_re


def _complex_powers(lam_re: torch.Tensor, lam_im: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``λ^m`` para ``m = 0..length`` (inclusive) por duplicación: productos complejos, sin ``exp(m·log λ)``.

    Duplicar en vez de exponenciar mantiene la fase exacta para modos rápidos (S4D-Lin llega a fases de decenas de
    radianes por paso) y replica la aritmética de la recurrencia secuencial con error de pocos ulp.
    """
    pow_re = torch.ones((1, lam_re.shape[0]), dtype=lam_re.dtype, device=lam_re.device)
    pow_im = torch.zeros_like(pow_re)
    base_re, base_im = lam_re.unsqueeze(0), lam_im.unsqueeze(0)
    while pow_re.shape[0] < length + 1:
        # base = λ^(count); nuevas potencias = potencias actuales × λ^(count)
        new_re, new_im = _complex_mul(pow_re, pow_im, base_re, base_im)
        pow_re = torch.cat((pow_re, new_re), dim=0)
        pow_im = torch.cat((pow_im, new_im), dim=0)
        base_re, base_im = _complex_mul(base_re, base_im, base_re, base_im)
    return pow_re[: length + 1], pow_im[: length + 1]


def _complex_block(values_re: torch.Tensor, values_im: torch.Tensor) -> torch.Tensor:
    """``(R, K, N)`` complejo → ``(N, 2R, 2K)`` real con el bloque ``[[re, -im], [im, re]]`` (multiplicación compleja)."""
    top = torch.cat((values_re, -values_im), dim=1)
    bottom = torch.cat((values_im, values_re), dim=1)
    return torch.cat((top, bottom), dim=0).permute(2, 0, 1)


def _toeplitz(pow_re: torch.Tensor, pow_im: torch.Tensor, rows: int, cols: int, shift: int):
    """``T[r, c] = p[r - c + shift]`` si ``r - c + shift ≥ 0``, si no 0; ``p`` de forma ``(M, N)``."""
    lag = torch.arange(rows, device=pow_re.device).view(-1, 1) - torch.arange(cols, device=pow_re.device).view(1, -1) + shift
    causal = (lag >= 0).to(dtype=pow_re.dtype).unsqueeze(-1)
    lag = lag.clamp_min(0)
    return pow_re[lag] * causal, pow_im[lag] * causal


def diagonal_scan_stacked(
    lam_re: torch.Tensor,
    lam_im: torch.Tensor,
    drive: torch.Tensor,
    state: torch.Tensor,
    chunk: int = 50,
) -> torch.Tensor:
    """Scan exacto de ``h_t = λ ⊙ h_(t-1) + u_t`` (complejo diagonal, invariante en el tiempo).

    ``drive`` ``(B, T, 2N)`` y ``state`` ``(B, 2N)`` en la disposición ``[re | im]``; devuelve ``h`` ``(B, T, 2N)``.
    Todo ocurre en disposición "canal primero" ``(N, 2·filas, B·C)`` con tres ``bmm`` por canal:

    * dentro de cada trozo de largo ``L``: ``local[j] = Σ_(k≤j) λ^(j-k) u[k]`` (Toeplitz ``L × L`` con el bloque real
      2×2 de la multiplicación compleja);
    * estados de arranque de cada trozo: con ``μ = λ^L`` y el estado inicial como final virtual del trozo ``-1``,
      ``start[c] = Σ_(c' ≤ c) μ^(c-c') ⊙ end[c'-1]`` (otra Toeplitz ``C × (C+1)``, sin bucle Python);
    * ``h[j] = local[j] + λ^(j+1) ⊙ start[c]``.

    Trabajo O(B·T·L·N) en matmuls, dos permutaciones del tensor grande y ningún slice sobre él (el backward de un
    slice materializa ceros del tamaño completo).
    """
    if drive.ndim != 3:
        raise ValueError("el scan diagonal requiere drive de forma (B, T, 2N)")
    batch, length, double = drive.shape
    width = double // 2
    if double != 2 * width or lam_re.shape != (width,) or state.shape != (batch, double):
        raise ValueError("el scan diagonal requiere drive (B, T, 2N), λ (N,) y estado (B, 2N)")
    if length == 0:
        return drive
    chunk = max(1, min(int(chunk), length))
    n_chunks = -(-length // chunk)
    pad = n_chunks * chunk - length
    if pad:
        drive = F.pad(drive, (0, 0, 0, pad))
    pow_re, pow_im = _complex_powers(lam_re, lam_im, chunk)  # λ^0..λ^L, (L+1, N)
    inner = _complex_block(*_toeplitz(pow_re, pow_im, chunk, chunk, 0))  # (N, 2L, 2L)
    # (B, C·L, 2, N) → (N, 2, L, B, C) → (N, 2L, B·C): columnas ordenadas b·C + c.
    stacked = drive.view(batch, n_chunks, chunk, 2, width).permute(4, 3, 2, 0, 1).reshape(width, 2 * chunk, batch * n_chunks)
    last_rows = torch.stack((inner[:, chunk - 1], inner[:, 2 * chunk - 1]), dim=1)  # (N, 2, 2L): fila final re/im
    ends = torch.bmm(last_rows, stacked).view(width, 2, batch, n_chunks)  # finales locales de cada trozo
    initial = state.view(batch, 2, width).permute(2, 1, 0).unsqueeze(-1)  # (N, 2, B, 1)
    ends = torch.cat((initial, ends[..., :-1]), dim=-1)  # finales "virtuales" c' = -1..C-2 → (N, 2, B, C)
    mu_re, mu_im = _complex_powers(pow_re[chunk], pow_im[chunk], n_chunks)  # μ^0..μ^C
    carry = _complex_block(*_toeplitz(mu_re, mu_im, n_chunks, n_chunks, 0))  # (N, 2C, 2C)
    starts = torch.bmm(carry, ends.permute(0, 1, 3, 2).reshape(width, 2 * n_chunks, batch))  # (N, 2C, B)
    starts = starts.view(width, 2, n_chunks, batch).permute(0, 1, 3, 2).reshape(width, 2, batch * n_chunks)
    lead = _complex_block(pow_re[1:].unsqueeze(1), pow_im[1:].unsqueeze(1))  # (N, 2L, 2): λ^(j+1)
    hidden = torch.baddbmm(torch.bmm(lead, starts), inner, stacked)  # (N, 2L, B·C)
    hidden = hidden.view(width, 2, chunk, batch, n_chunks).permute(3, 4, 2, 1, 0).reshape(batch, n_chunks * chunk, double)
    return hidden[:, :length] if pad else hidden


def diagonal_complex_scan(lam_re, lam_im, u_re, u_im, h_re, h_im, chunk: int = 50):
    """Versión con partes separadas (tests/uso directo): ``(u_re, u_im)`` ``(B, T, N)`` → ``(h_re, h_im)``."""
    hidden = diagonal_scan_stacked(
        lam_re, lam_im, torch.cat((u_re, u_im), dim=-1), torch.cat((h_re, h_im), dim=-1), chunk
    )
    return hidden.split(u_re.shape[-1], dim=-1)


def sequential_complex_recurrence(lam_re, lam_im, u_re, u_im, h_re, h_im):
    """Referencia paso a paso (sólo tests): la misma aritmética que ``DiagonalLinearBlock.step``."""
    outs_re, outs_im = [], []
    for t in range(u_re.shape[1]):
        prod_re, prod_im = _complex_mul(lam_re, lam_im, h_re, h_im)
        h_re = prod_re + u_re[:, t]
        h_im = prod_im + u_im[:, t]
        outs_re.append(h_re)
        outs_im.append(h_im)
    return torch.stack(outs_re, dim=1), torch.stack(outs_im, dim=1)


class DiagonalLinearBlock(nn.Module):
    """Bloque LRU/S4D con estado ``(B, 2·state) = [re | im]``.

    Parámetros de la recurrencia (grupo de lr aparte, ver ``recurrence_parameter_names``):
    LRU: ``nu_log``, ``theta_log``, ``gamma_log``. S4D: ``log_dt``, ``log_a_real``, ``a_imag``.
    """

    def __init__(self, spec: dict, d_in: int):
        super().__init__()
        self.kind = str(spec["kind"])
        if self.kind not in LINEAR_KINDS:
            raise ValueError(f"DiagonalLinearBlock no admite kind={self.kind!r}")
        self.spec = dict(spec)
        self.d_in = int(d_in)
        self.d = int(spec["d"])
        self.n_state = int(spec["state"])
        self.scan_chunk = int(spec.get("scan_chunk", 50))
        self.in_proj = nn.Linear(self.d_in, self.d) if self.d_in != self.d else None
        self.norm = nn.LayerNorm(self.d) if bool(spec["norm"]) else None
        n, d = self.n_state, self.d
        if self.kind == "lru":
            r_min, r_max, max_phase = float(spec["r_min"]), float(spec["r_max"]), float(spec["max_phase"])
            u1, u2 = torch.rand(n), torch.rand(n)
            nu_log = torch.log(-0.5 * torch.log(u1 * (r_max**2 - r_min**2) + r_min**2))
            theta_log = torch.log(max_phase * u2.clamp_min(1e-4))
            self.nu_log = nn.Parameter(nu_log)
            self.theta_log = nn.Parameter(theta_log)
            magnitude = torch.exp(-torch.exp(nu_log))
            self.gamma_log = nn.Parameter(torch.log(torch.sqrt((1.0 - magnitude.square()).clamp_min(1e-12))))
        else:
            dt_min, dt_max = float(spec["dt_min"]), float(spec["dt_max"])
            log_dt = math.log(dt_min) + torch.rand(n) * (math.log(dt_max) - math.log(dt_min))
            index = torch.arange(n, dtype=torch.float32)
            if spec["init"] == "lin":
                a_imag = math.pi * index
            else:  # S4D-Inv
                a_imag = (n / math.pi) * (n / (2.0 * index + 1.0) - 1.0)
            self.log_dt = nn.Parameter(log_dt)
            self.log_a_real = nn.Parameter(torch.full((n,), math.log(0.5)))
            self.a_imag = nn.Parameter(a_imag.clone())
        # B complejo (N × d), C complejo (d × N), D real (d). Escalas de Orvieto et al.
        self.b_re = nn.Parameter(torch.randn(n, d) / math.sqrt(2.0 * d))
        self.b_im = nn.Parameter(torch.randn(n, d) / math.sqrt(2.0 * d))
        self.c_re = nn.Parameter(torch.randn(d, n) / math.sqrt(n))
        self.c_im = nn.Parameter(torch.randn(d, n) / math.sqrt(n))
        self.skip = nn.Parameter(torch.randn(d))
        ff = str(spec["ff"])
        if ff == "glu":
            self.ff_in = nn.Linear(d, 2 * d)
            self.ff_out = None
        else:  # mlp
            hidden = int(spec["ff_mult"]) * d
            self.ff_in = nn.Linear(d, hidden)
            self.ff_out = nn.Linear(hidden, d)
        self.ff = ff

    @property
    def state_width(self) -> int:
        return 2 * self.n_state

    @property
    def recurrence_parameter_names(self) -> tuple[str, ...]:
        return ("nu_log", "theta_log", "gamma_log") if self.kind == "lru" else ("log_dt", "log_a_real", "a_imag")

    def eigenvalues(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(λ_re, λ_im)`` de forma ``(N,)``; en el export ONNX quedan como constantes plegadas."""
        if self.kind == "lru":
            log_mag = -torch.exp(self.nu_log)
            phase = torch.exp(self.theta_log)
        else:
            dt = torch.exp(self.log_dt)
            log_mag = -torch.exp(self.log_a_real) * dt
            phase = self.a_imag * dt
        magnitude = torch.exp(log_mag)
        return magnitude * torch.cos(phase), magnitude * torch.sin(phase)

    def input_weight(self, lam_re: torch.Tensor, lam_im: torch.Tensor) -> torch.Tensor:
        """``[B̃_re; B̃_im]`` de forma ``(2N, d)``: γ·B (LRU) o ((λ-1)/A)·B (S4D, ZOH)."""
        if self.kind == "lru":
            gamma = torch.exp(self.gamma_log).unsqueeze(-1)
            return torch.cat((gamma * self.b_re, gamma * self.b_im), dim=0)
        a_re = -torch.exp(self.log_a_real)
        a_im = self.a_imag
        num_re, num_im = lam_re - 1.0, lam_im
        denominator = a_re.square() + a_im.square()
        scale_re = ((num_re * a_re + num_im * a_im) / denominator).unsqueeze(-1)
        scale_im = ((num_im * a_re - num_re * a_im) / denominator).unsqueeze(-1)
        weight_re, weight_im = _complex_mul(scale_re, scale_im, self.b_re, self.b_im)
        return torch.cat((weight_re, weight_im), dim=0)

    def output_weight(self) -> torch.Tensor:
        """``[C_re, -C_im]`` de forma ``(d, 2N)``: ``Re(C h) = C_re h_re - C_im h_im``."""
        return torch.cat((self.c_re, -self.c_im), dim=1)

    def _pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = x if self.in_proj is None else self.in_proj(x)
        z = u if self.norm is None else self.norm(u)
        return u, z

    def _post(self, u: torch.Tensor, z: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        y = F.linear(hidden, self.output_weight()) + self.skip * z
        y = F.gelu(y)
        if self.ff == "glu":
            value, gate = self.ff_in(y).chunk(2, dim=-1)
            f = value * torch.sigmoid(gate)
        else:
            f = self.ff_out(F.gelu(self.ff_in(y)))
        return u + f

    def forward_sequence(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` ``(B, T, d_in)``, ``state`` ``(B, 2N)`` → salida ``(B, T, d)`` y estado final ``(B, 2N)``."""
        u, z = self._pre(x)
        lam_re, lam_im = self.eigenvalues()
        drive = F.linear(z, self.input_weight(lam_re, lam_im))
        hidden = diagonal_scan_stacked(lam_re, lam_im, drive, state, self.scan_chunk)
        return self._post(u, z, hidden), hidden[:, -1]

    def step(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Un paso ``(B, d_in)``: sólo MatMul y elementwise (exportable sin Loop/Scan)."""
        u, z = self._pre(x)
        lam_re, lam_im = self.eigenvalues()
        drive = F.linear(z, self.input_weight(lam_re, lam_im))
        state_re, state_im = state.split(self.n_state, dim=-1)
        # h' = λ ⊙ h + drive con λ complejo: [re|im] * [λre|λre] + [im|re] * [-λim|λim]
        lam_same = torch.cat((lam_re, lam_re), dim=0)
        lam_cross = torch.cat((-lam_im, lam_im), dim=0)
        hidden = state * lam_same + torch.cat((state_im, state_re), dim=-1) * lam_cross + drive
        return self._post(u, z, hidden), hidden
