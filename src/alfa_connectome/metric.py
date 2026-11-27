"""Métrica oficial WNN33 y pérdida diferenciable para entrenamiento.

Desde el 2026-09-15 la métrica oficial es una Pearson ponderada GLOBAL por target, sobre todas las filas
seleccionadas del dataset, promediada entre ``t0`` y ``t1``. ``block_wp``, ``wp_by_sequence`` y ``aggregate_wp``
son la métrica histórica v1 (vigente hasta el 2026-09-15) y se conservan sólo para reproducibilidad.
"""
from __future__ import annotations

import numpy as np
import torch

METRIC_CLIP = 2.0
SEQUENCE_LENGTH = 20_000
WARMUP = 99
VAR_EPS = 1e-8


def global_weighted_pearson(y, p) -> float:
    """Replica exactamente ``utils.weighted_pearson`` del starter pack nuevo."""
    y = np.asarray(y, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    if y.ndim != 1 or p.shape != y.shape:
        raise ValueError("expected equal one-dimensional arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("nonfinite target or prediction")
    y = np.clip(y, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    p = np.clip(p, -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
    w = np.abs(y)
    total = w.sum()
    if total < 1e-8:
        return 0.0
    mean_y = np.sum(w * y) / total
    mean_p = np.sum(w * p) / total
    yc, pc = y - mean_y, p - mean_p
    cov = np.sum(w * yc * pc) / total
    sy = np.sqrt(np.sum(w * yc * yc) / total)
    sp = np.sqrt(np.sum(w * pc * pc) / total)
    if sy <= VAR_EPS or sp <= VAR_EPS:
        return 0.0
    return float(np.clip(cov / (sy * sp), -1.0, 1.0))


def weighted_pearson(y, p) -> float:
    """Alias histórico de :func:`global_weighted_pearson`.

    El nombre se conserva porque también era parte de la API de la métrica v1; la correlación elemental es la
    misma en ambas versiones.
    """
    return global_weighted_pearson(y, p)


def _validate_global_arrays(pred, target, mask):
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if pred.ndim != 3 or pred.shape[1:] != (SEQUENCE_LENGTH, 2) or target.shape != pred.shape:
        raise ValueError("pred y target deben tener forma (S, 20000, 2)")
    if mask.shape != pred.shape[:2]:
        raise ValueError("mask debe tener forma (S, 20000)")
    if np.any(mask[:, :WARMUP]):
        raise ValueError("warm-up rows cannot be scored")
    if not np.isfinite(target).all() or not np.isfinite(pred[:, WARMUP:]).all():
        raise ValueError("nonfinite labels or required predictions")
    return pred, target, mask


def sequence_moments(pred, target, mask) -> np.ndarray:
    """Devuelve momentos suficientes por secuencia y target, con forma ``(S, 2, 6)``.

    Las seis columnas son ``[W, Σwy, Σwp, Σwy², Σwp², Σwyp]``. Los inputs se convierten a float32 antes del clip,
    y las sumas se hacen en float64, igual que el scorer oficial. Una secuencia con máscara vacía aporta ceros.
    """
    pred, target, mask = _validate_global_arrays(pred, target, mask)
    selected = mask[..., None]
    y = np.where(selected, np.clip(target, -METRIC_CLIP, METRIC_CLIP), 0.0).astype(np.float64)
    p = np.where(selected, np.clip(pred, -METRIC_CLIP, METRIC_CLIP), 0.0).astype(np.float64)
    w = np.abs(y)
    return np.stack(
        [
            w.sum(axis=1, dtype=np.float64),
            (w * y).sum(axis=1, dtype=np.float64),
            (w * p).sum(axis=1, dtype=np.float64),
            (w * y * y).sum(axis=1, dtype=np.float64),
            (w * p * p).sum(axis=1, dtype=np.float64),
            (w * y * p).sum(axis=1, dtype=np.float64),
        ],
        axis=-1,
    )


def global_wp_from_moments(moments, selected_rows: int | None = None) -> dict:
    """Calcula la métrica global a partir de ``sequence_moments``.

    ``selected_rows`` no está contenido en los seis momentos; puede pasarse para completar el campo del contrato.
    Sin ese argumento se devuelve ``None`` en dicho campo, sin inventar un conteo a partir del peso ``W``.
    """
    moments = np.asarray(moments, dtype=np.float64)
    if moments.ndim == 2 and moments.shape == (2, 6):
        moments = moments[None, ...]
    if moments.ndim != 3 or moments.shape[1:] != (2, 6):
        raise ValueError("moments debe tener forma (S, 2, 6) o (2, 6)")
    if not np.isfinite(moments).all() or np.any(moments[..., (0, 3, 4)] < 0.0):
        raise ValueError("moments debe contener valores finitos y W/Σwy²/Σwp² no negativos")
    total = moments.sum(axis=0, dtype=np.float64)
    per_side = np.zeros(2, dtype=np.float64)
    for side in range(2):
        W, sum_y, sum_p, sum_y2, sum_p2, sum_yp = total[side]
        if W < 1e-8:
            continue
        mean_y = sum_y / W
        mean_p = sum_p / W
        var_y = sum_y2 / W - mean_y * mean_y
        var_p = sum_p2 / W - mean_p * mean_p
        cov = sum_yp / W - mean_y * mean_p
        sy = np.sqrt(max(0.0, var_y))
        sp = np.sqrt(max(0.0, var_p))
        if sy > VAR_EPS and sp > VAR_EPS:
            per_side[side] = np.clip(cov / (sy * sp), -1.0, 1.0)
    return {
        "t0": float(per_side[0]),
        "t1": float(per_side[1]),
        "weighted_pearson": float(per_side.mean()),
        "selected_rows": None if selected_rows is None else int(selected_rows),
    }


def global_wp(pred, target, mask) -> dict:
    """Calcula WP global vectorizada para ``pred``/``target`` de forma ``(S, 20000, 2)``.

    No aplica elegibilidad por secuencia: las fronteras de secuencia sólo sirven para acumular momentos. La única
    excepción es el contrato oficial de dataset vacío, que produce ``ValueError``.
    """
    pred, target, mask = _validate_global_arrays(pred, target, mask)
    selected_rows = int(mask.sum())
    if selected_rows == 0:
        raise ValueError("no rows selected by the scoring mask")
    return global_wp_from_moments(sequence_moments(pred, target, mask), selected_rows=selected_rows)


class GlobalWPAccumulator:
    """Acumulador global con la misma fusión de momentos que ``utils.GlobalAccumulator``."""

    def __init__(self):
        self.blocks_seen = 0
        self.selected_rows = 0
        self.nonempty_blocks = 0
        self.weight = np.zeros(2, dtype=np.float64)
        self.mean_y = np.zeros(2, dtype=np.float64)
        self.mean_p = np.zeros(2, dtype=np.float64)
        self.m2_y = np.zeros(2, dtype=np.float64)
        self.m2_p = np.zeros(2, dtype=np.float64)
        self.cross = np.zeros(2, dtype=np.float64)

    def add(self, targets, predictions, mask):
        targets = np.asarray(targets, dtype=np.float32)
        predictions = np.asarray(predictions, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        if targets.shape != (SEQUENCE_LENGTH, 2) or predictions.shape != targets.shape or mask.shape != (SEQUENCE_LENGTH,):
            raise ValueError("one accumulator call must contain exactly one complete 20k block")
        if np.any(mask[:WARMUP]):
            raise ValueError("warm-up rows cannot be scored")
        if not np.isfinite(targets).all() or not np.isfinite(predictions[WARMUP:]).all():
            raise ValueError("nonfinite labels or required predictions")
        self.blocks_seen += 1
        self.selected_rows += int(mask.sum())
        if not mask.any():
            return
        self.nonempty_blocks += 1
        y = np.clip(targets[mask], -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
        p = np.clip(predictions[mask], -METRIC_CLIP, METRIC_CLIP).astype(np.float64)
        for side in range(2):
            w = np.abs(y[:, side])
            weight = w.sum()
            if weight == 0:
                continue
            mean_y = np.sum(w * y[:, side]) / weight
            mean_p = np.sum(w * p[:, side]) / weight
            yc, pc = y[:, side] - mean_y, p[:, side] - mean_p
            total = self.weight[side] + weight
            delta_y = mean_y - self.mean_y[side]
            delta_p = mean_p - self.mean_p[side]
            correction = self.weight[side] * weight / total
            self.m2_y[side] += np.sum(w * yc * yc) + delta_y**2 * correction
            self.m2_p[side] += np.sum(w * pc * pc) + delta_p**2 * correction
            self.cross[side] += np.sum(w * yc * pc) + delta_y * delta_p * correction
            self.mean_y[side] += delta_y * weight / total
            self.mean_p[side] += delta_p * weight / total
            self.weight[side] = total

    def result(self):
        if not self.selected_rows:
            raise ValueError("no rows selected by the scoring mask")
        per_side = np.zeros(2, dtype=np.float64)
        for side in range(2):
            total = self.weight[side]
            if total < 1e-8:
                continue
            sy = np.sqrt(max(0.0, self.m2_y[side] / total))
            sp = np.sqrt(max(0.0, self.m2_p[side] / total))
            if sy > VAR_EPS and sp > VAR_EPS:
                per_side[side] = np.clip(self.cross[side] / total / (sy * sp), -1.0, 1.0)
        return {
            "t0": float(per_side[0]),
            "t1": float(per_side[1]),
            "weighted_pearson": float(per_side.mean()),
            "blocks": self.blocks_seen,
            "blocks_with_scored_rows": self.nonempty_blocks,
            "selected_rows": self.selected_rows,
            "effective_scored_rows": self.selected_rows,
            "metric_clip": [-METRIC_CLIP, METRIC_CLIP],
            "metric_specification": "global_wp",
            "aggregation": "mean of two target-wise global clipped Weighted Pearson correlations over all masked rows",
        }


def _block_wp_any_length(y, p, mask):
    """Núcleo de WP por bloque; acepta longitudes sintéticas para pruebas sin alterar el contrato oficial."""
    y = np.asarray(y, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if y.ndim != 2 or y.shape[1] != 2 or p.shape != y.shape:
        raise ValueError("expected targets and predictions of shape (T, 2)")
    if mask.shape != (y.shape[0],):
        raise ValueError("invalid mask or selected warm-up rows")
    if not np.isfinite(y).all() or not np.isfinite(p[WARMUP:]).all():
        raise ValueError("nonfinite target or required prediction")
    selected = y[mask]
    if not all(np.any(selected[:, j] > 0) and np.any(selected[:, j] < 0) for j in range(2)):
        return None
    return float(np.mean([weighted_pearson(selected[:, j], p[mask, j]) for j in range(2)], dtype=np.float64))


def block_wp(y, p, mask):
    """Métrica histórica v1 (hasta 2026-09-15): WP por bloque; devuelve ``None`` si no es elegible."""
    y = np.asarray(y, dtype=np.float32)
    if y.shape != (SEQUENCE_LENGTH, 2):
        raise ValueError("expected targets and predictions of shape (20000, 2)")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (SEQUENCE_LENGTH,) or mask[:WARMUP].any():
        raise ValueError("invalid mask or selected warm-up rows")
    return _block_wp_any_length(y, p, mask)


def wp_by_sequence(pred, target, mask) -> np.ndarray:
    """Métrica histórica v1 (hasta 2026-09-15): WP por secuencia; devuelve NaN en bloques no elegibles."""
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if pred.ndim != 3 or pred.shape[2] != 2 or target.shape != pred.shape:
        raise ValueError("pred y target deben tener forma (S, 20000, 2)")
    if mask.shape != pred.shape[:2]:
        raise ValueError("mask debe tener forma (S, T)")
    out = np.full(pred.shape[0], np.nan, dtype=np.float64)
    for s in range(pred.shape[0]):
        score = block_wp(target[s], pred[s], mask[s]) if pred.shape[1] == SEQUENCE_LENGTH else _block_wp_any_length(target[s], pred[s], mask[s])
        if score is not None:
            out[s] = score
    return out


def aggregate_wp(block_scores) -> float:
    """Métrica histórica v1 (hasta 2026-09-15): media float64 de los bloques elegibles, con igual peso."""
    scores = [s for s in block_scores if s is not None and not np.isnan(s)]
    if not scores:
        raise ValueError("no eligible blocks")
    values = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite block score")
    return float(np.mean(values, dtype=np.float64))


def wp_loss_torch(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    row_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Devuelve el WP medio diferenciable del tensor que recibe, normalmente un trozo TBPTT.

    Replica clip [-2, 2] y pesos ``abs(target_clip)``. No concatena ni acumula estadísticos entre llamadas:
    si se le pasa un trozo, calcula una correlación por ese trozo (por secuencia y target). Por eso no es la
    pérdida del bloque WNN33 completo; ``train.loss: pearson_block`` implementa esa variante en dos pasadas.
    Usa ``1e-8`` como umbral de desviación estándar y ``torch.finfo(dtype).eps`` sólo como protección de la
    raíz/división; las secuencias no elegibles aportan WP 0.
    """
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
        mask = mask.unsqueeze(0)
    if pred.ndim != 3 or pred.shape != target.shape or mask.shape != pred.shape[:2]:
        raise ValueError("pred/target deben ser (B, T, K) y mask (B, T)")
    if pred.shape[-1] != 2:
        raise ValueError("WNN33 requiere dos targets")
    y = torch.clamp(target, -METRIC_CLIP, METRIC_CLIP)
    q = torch.clamp(pred, -METRIC_CLIP, METRIC_CLIP)
    m = mask.to(dtype=pred.dtype).unsqueeze(-1)
    if row_weight is None:
        w = y.abs() * m
    else:
        if row_weight.shape != pred.shape[:2]:
            raise ValueError("row_weight debe tener forma (B, T)")
        w = y.abs() * m * row_weight.to(dtype=pred.dtype).unsqueeze(-1)
    total = w.sum(dim=1)
    safe_total = total.clamp_min(torch.finfo(pred.dtype).eps)
    mean_y = (w * y).sum(dim=1) / safe_total
    mean_q = (w * q).sum(dim=1) / safe_total
    yc, qc = y - mean_y.unsqueeze(1), q - mean_q.unsqueeze(1)
    cov = (w * yc * qc).sum(dim=1) / safe_total
    var_y = (w * yc.square()).sum(dim=1) / safe_total
    var_q = (w * qc.square()).sum(dim=1) / safe_total
    std_y = torch.sqrt(var_y.clamp_min(torch.finfo(pred.dtype).eps))
    std_q = torch.sqrt(var_q.clamp_min(torch.finfo(pred.dtype).eps))
    valid_side = (total >= 1e-8) & (std_y > VAR_EPS) & (std_q > VAR_EPS)
    side = torch.where(valid_side, cov / (std_y * std_q), torch.zeros_like(cov))
    positive = ((y > 0) & (m > 0)).any(dim=1)
    negative = ((y < 0) & (m > 0)).any(dim=1)
    eligible = positive.all(dim=-1) & negative.all(dim=-1)
    per_sequence = side.mean(dim=-1)
    numerator = torch.where(eligible, per_sequence, torch.zeros_like(per_sequence)).sum()
    denominator = eligible.to(pred.dtype).sum().clamp_min(1.0)
    return numerator / denominator


def pearson_block_score_torch(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """WP por bloque completo, diferenciable, con forma ``(B,)``.

    El tiempo ``T`` puede ser menor que 20.000 para controles sintéticos; en producción representa una secuencia
    WNN33 completa. La elegibilidad sigue a ``utils_wnn33.BlockAccumulator``: ambos targets deben tener al menos
    un valor positivo y uno negativo en las filas seleccionadas. El clip se aplica a labels y predicciones antes
    de calcular pesos y estadísticos.
    """
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
        mask = mask.unsqueeze(0)
    if pred.ndim != 3 or pred.shape != target.shape or mask.shape != pred.shape[:2]:
        raise ValueError("pred/target deben ser (B, T, K) y mask (B, T)")
    if pred.shape[-1] != 2:
        raise ValueError("WNN33 requiere dos targets")
    y = torch.clamp(target, -METRIC_CLIP, METRIC_CLIP)
    q = torch.clamp(pred, -METRIC_CLIP, METRIC_CLIP)
    m = mask.to(dtype=pred.dtype).unsqueeze(-1)
    w = y.abs() * m
    total = w.sum(dim=1)
    safe_total = total.clamp_min(torch.finfo(pred.dtype).eps)
    mean_y = (w * y).sum(dim=1) / safe_total
    mean_q = (w * q).sum(dim=1) / safe_total
    yc, qc = y - mean_y.unsqueeze(1), q - mean_q.unsqueeze(1)
    cov = (w * yc * qc).sum(dim=1) / safe_total
    var_y = (w * yc.square()).sum(dim=1) / safe_total
    var_q = (w * qc.square()).sum(dim=1) / safe_total
    std_y = torch.sqrt(var_y.clamp_min(torch.finfo(pred.dtype).eps))
    std_q = torch.sqrt(var_q.clamp_min(torch.finfo(pred.dtype).eps))
    positive = ((y > 0) & (m > 0)).any(dim=1)
    negative = ((y < 0) & (m > 0)).any(dim=1)
    eligible = positive.all(dim=-1) & negative.all(dim=-1)
    valid_side = (total >= 1e-8) & (std_y > VAR_EPS) & (std_q > VAR_EPS)
    rho = torch.where(valid_side, cov / (std_y * std_q), torch.zeros_like(cov))
    return torch.where(eligible, rho.mean(dim=-1), torch.zeros_like(eligible, dtype=pred.dtype))


def pearson_block_loss_and_grad(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    loss_mix_lambda: float = 0.0,
    row_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Calcula ``1 - WP`` del bloque y su gradiente analítico respecto de la salida cruda.

    ``pred`` no necesita gradiente: esta función está destinada a la primera pasada sin grafo del entrenador. La
    derivada usa la fórmula cerrada de Pearson ponderada y multiplica por la derivada del clip duro. El gradiente
    queda normalizado por bloques elegibles y por los dos targets. ``loss_mix_lambda`` añade el wMSE recortado
    sobre las mismas filas; con el valor por omisión cero el objetivo es exactamente el WP oficial.

    Devuelve ``(loss, grad, info)``. ``grad`` tiene la misma forma que ``pred`` y puede usarse en la segunda pasada
    con ``(pred_chunk * grad_chunk).sum().backward()``. Los bloques no elegibles tienen WP y gradiente cero y se
    contabilizan en ``info``.
    """
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
        mask = mask.unsqueeze(0)
        if row_weight is not None:
            row_weight = row_weight.unsqueeze(0)
    if pred.ndim != 3 or pred.shape != target.shape or mask.shape != pred.shape[:2]:
        raise ValueError("pred/target deben ser (B, T, K) y mask (B, T)")
    if pred.shape[-1] != 2:
        raise ValueError("WNN33 requiere dos targets")
    if loss_mix_lambda < 0:
        raise ValueError("loss_mix_lambda debe ser no negativo")

    # La primera pasada se mantiene fuera del grafo incluso si el llamador olvidó envolverla en no_grad.
    with torch.no_grad():
        y = torch.clamp(target, -METRIC_CLIP, METRIC_CLIP)
        q = torch.clamp(pred, -METRIC_CLIP, METRIC_CLIP)
        m = mask.to(dtype=pred.dtype).unsqueeze(-1)
        if row_weight is None:
            w = y.abs() * m
        else:
            if row_weight.shape != pred.shape[:2]:
                raise ValueError("row_weight debe tener forma (B, T)")
            w = y.abs() * m * row_weight.to(dtype=pred.dtype).unsqueeze(-1)
        total = w.sum(dim=1)
        safe_total = total.clamp_min(torch.finfo(pred.dtype).eps)
        mean_y = (w * y).sum(dim=1) / safe_total
        mean_q = (w * q).sum(dim=1) / safe_total
        yc, qc = y - mean_y.unsqueeze(1), q - mean_q.unsqueeze(1)
        cov = (w * yc * qc).sum(dim=1) / safe_total
        var_y = (w * yc.square()).sum(dim=1) / safe_total
        var_q = (w * qc.square()).sum(dim=1) / safe_total
        std_y = torch.sqrt(var_y.clamp_min(torch.finfo(pred.dtype).eps))
        std_q = torch.sqrt(var_q.clamp_min(torch.finfo(pred.dtype).eps))
        positive = ((y > 0) & (m > 0)).any(dim=1)
        negative = ((y < 0) & (m > 0)).any(dim=1)
        eligible = positive.all(dim=-1) & negative.all(dim=-1)
        valid_side = (total >= 1e-8) & (std_y > VAR_EPS) & (std_q > VAR_EPS)
        rho_raw = cov / (std_y * std_q)
        rho = torch.where(valid_side, rho_raw, torch.zeros_like(rho_raw))
        block_wp = torch.where(eligible, rho.mean(dim=-1), torch.zeros_like(eligible, dtype=pred.dtype))
        n_eligible = eligible.to(pred.dtype).sum()
        safe_n_eligible = n_eligible.clamp_min(1.0)
        grad = torch.zeros_like(pred)
        # d rho / d q_i = (w_i/W) * ((y_i-mu_y)/(sy*sp) - rho*(q_i-mu_q)/sp^2).
        d_rho = (w / safe_total.unsqueeze(1)) * (
            yc / (std_y.unsqueeze(1) * std_q.unsqueeze(1))
            - rho.unsqueeze(1) * qc / std_q.square().unsqueeze(1)
        )
        active = eligible.unsqueeze(-1) & valid_side
        grad_q = -d_rho * active.unsqueeze(1).to(pred.dtype) / (2.0 * safe_n_eligible)
        clip_grad = ((pred > -METRIC_CLIP) & (pred < METRIC_CLIP)).to(pred.dtype)
        grad = grad_q * clip_grad
        wp_loss = 1.0 - block_wp.sum() / safe_n_eligible

        if loss_mix_lambda:
            wmse_denominator = w.sum().clamp_min(torch.finfo(pred.dtype).eps)
            wmse = (w * (q - y).square()).sum() / wmse_denominator
            grad += float(loss_mix_lambda) * (2.0 * w * (q - y) / wmse_denominator) * clip_grad
            loss = wp_loss + float(loss_mix_lambda) * wmse
        else:
            wmse = torch.zeros((), dtype=pred.dtype, device=pred.device)
            loss = wp_loss
        degenerate = (~valid_side).any(dim=-1)
        info = {
            "blocks_seen": int(pred.shape[0]),
            "eligible_blocks": int(eligible.sum().item()),
            "excluded_blocks": int((~eligible).sum().item()),
            "degenerate_blocks": int(degenerate.sum().item()),
            "degenerate_sides": int((~valid_side).sum().item()),
            "selected_rows": int(mask.sum().item()),
            "wp": float(block_wp.sum().item() / safe_n_eligible.item()),
            "wp_loss": float(wp_loss.item()),
            "wmse": float(wmse.item()),
        }
    return loss.detach(), grad.detach(), info
