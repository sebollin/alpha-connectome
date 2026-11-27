"""Métrica y scorer paso a paso, réplica exacta del ``ScorerStepByStep`` oficial de WNN1.

Semántica oficial (``data/reference/utils_wnn1.py``):
1. Se recorren las filas en orden. La predicción devuelta en la fila *t* se empareja con el ``state`` de la
   fila *t+1* (si en *t* se devolvió algo distinto de ``None``).
2. ``predict`` debe devolver ``None`` cuando ``need_prediction`` es False y un ndarray de forma ``(D,)``
   cuando es True; otra cosa lanza ``ValueError``.
3. Al final, ``sklearn.metrics.r2_score`` por feature sobre todas las parejas concatenadas, y promedio.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import SequenceData, load_sequences


@dataclass
class DataPoint:
    """Espejo de ``utils.DataPoint`` para no depender del archivo oficial en desarrollo."""

    seq_ix: int
    step_in_seq: int
    need_prediction: bool
    state: np.ndarray


def r2_per_feature(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """R² por columna, idéntico a ``sklearn.metrics.r2_score`` con ``force_finite=True``."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape[0] == 0:
        # sin filas no hay R²: devolver 1.0 ("perfecto") sería una validación que miente (revisión, ronda 1)
        warnings.warn("r2_per_feature sobre 0 filas: se devuelve NaN", stacklevel=2)
        return np.full(y_true.shape[1] if y_true.ndim == 2 else 1, np.nan)
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    out = np.empty(y_true.shape[1], dtype=np.float64)
    ok = ss_tot > 0
    out[ok] = 1.0 - ss_res[ok] / ss_tot[ok]
    out[~ok] = np.where(ss_res[~ok] == 0, 1.0, 0.0)
    return out


def mean_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_per_feature(y_true, y_pred).mean())


def masked_r2(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """R² por feature usando sólo las posiciones con ``mask`` True. ``pred/target``: (S, T, K); ``mask``: (S, T)."""
    m = mask.astype(bool)
    return r2_per_feature(target[m], pred[m])


class StepwiseScorer:
    """Recorre el dataset fila por fila llamando a ``model.predict(DataPoint)`` como el scorer oficial."""

    def __init__(
        self,
        data: SequenceData | str | Path,
        seq_positions: np.ndarray | None = None,
        max_sequences: int | None = None,
    ):
        self.data = load_sequences(data, dtype=np.float64) if isinstance(data, (str, Path)) else data
        pos = np.arange(self.data.n_seq) if seq_positions is None else np.asarray(seq_positions)
        if max_sequences is not None:
            pos = pos[:max_sequences]
        self.positions = pos
        self.dim = self.data.n_outputs
        self.features = list(self.data.target_names or self.data.feature_names)

    @property
    def n_sequences(self) -> int:
        return int(len(self.positions))

    def check_prediction(self, dp: DataPoint, prediction) -> None:
        if not dp.need_prediction:
            if prediction is not None:
                raise ValueError(f"Prediction is not needed for seq {dp.seq_ix} step {dp.step_in_seq}")
            return
        if prediction is None:
            raise ValueError(f"Prediction is required for seq {dp.seq_ix} step {dp.step_in_seq}")
        if not isinstance(prediction, np.ndarray):
            # el oficial hace `prediction.shape[0]` y crashea con listas o escalares
            raise ValueError(f"Prediction must be a numpy ndarray, got {type(prediction).__name__}")
        if prediction.ndim != 1 or prediction.shape[0] != self.dim:
            raise ValueError(f"Prediction has wrong shape: {prediction.shape} != ({self.dim},)")
        if not np.all(np.isfinite(prediction)):
            raise ValueError(f"Prediction has non-finite values at seq {dp.seq_ix} step {dp.step_in_seq}")

    def iter_datapoints(self):
        """Entrega los ``DataPoint`` como el oficial: metadatos ``np.float64`` si el parquet era todo numérico, y el
        estado como vista de sólo lectura (el oficial da una vista escribible del buffer: mutarla corrompe los targets)."""
        X, need, ids = self.data.X, self.data.need_pred, self.data.seq_ids
        steps = self.data.steps
        as_float = self.data.official_field_dtype == "float64"
        for s in self.positions:
            for t in range(self.data.seq_len):
                state = X[s, t]
                state.flags.writeable = False
                step_value = t if steps is None else steps[s, t]  # el valor real de la columna, como el oficial
                if as_float:
                    dp = DataPoint(np.float64(ids[s]), np.float64(step_value), np.float64(need[s, t]), state)
                else:
                    dp = DataPoint(int(ids[s]), int(step_value), bool(need[s, t]), state)
                yield dp, (s, t)

    def score(self, model, progress: bool = False) -> dict:
        preds: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        next_prediction = None
        prev_key = None
        n_calls = 0
        prev_obj = None
        guard_refs: list[np.ndarray] = []  # las referencias, tal cual las acumula el oficial
        guard_copies: list[np.ndarray] = []  # copia al devolverse: si al final difiere, la solución mutó una salida anterior
        t0 = time.perf_counter()
        iterator = self.iter_datapoints()
        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, total=self.n_sequences * self.data.seq_len, mininterval=1.0)
        for dp, (s, t) in iterator:
            if next_prediction is not None:
                preds.append(np.asarray(next_prediction))
                if self.data.task == "next_state":
                    targets.append(dp.state.astype(np.float64))
                else:
                    targets.append(self.data.targets[prev_key].astype(np.float64))
            next_prediction = model.predict(dp)
            n_calls += 1
            self.check_prediction(dp, next_prediction)
            if next_prediction is not None:
                # El oficial acumula REFERENCIAS: si la solución reutiliza el mismo array de salida, las predicciones
                # anteriores cambian y el R² se destruye sin ningún error (revisión externa, E4: R² 1,0 → −3,86).
                if next_prediction is prev_obj:
                    raise ValueError("La solución devolvió el mismo objeto ndarray en dos llamadas: el scorer oficial guarda referencias")
                prev_obj = next_prediction
                guard_refs.append(next_prediction)
                guard_copies.append(np.array(next_prediction, copy=True))
            prev_key = (s, t)
        # tarea "targets": la última predicción de la última secuencia también cuenta
        if next_prediction is not None and self.data.task == "targets":
            preds.append(np.asarray(next_prediction))
            targets.append(self.data.targets[prev_key].astype(np.float64))
        elapsed = time.perf_counter() - t0
        # Revisión, ronda 2: se verifican TODAS las predicciones, no las primeras ocho: una solución que devuelve un array
        # nuevo por llamada y después sobreescribe el anterior con el estado observado inflaba el R² sin ser detectada.
        if guard_refs and not np.array_equal(np.asarray(guard_refs, dtype=np.float64), np.asarray(guard_copies, dtype=np.float64)):
            raise ValueError("Una predicción ya devuelta cambió después: la solución reutiliza o muta su buffer de salida")

        # Igual que el oficial: np.array de lo que devolvió el modelo (sin recast) y sklearn.r2_score.
        P, Y = np.asarray(preds), np.asarray(targets, dtype=np.float64)
        if len(P):
            from sklearn.metrics import r2_score

            scores = r2_score(Y, P, multioutput="raw_values")
        else:
            scores = np.full(self.dim, np.nan)
        out = {f: float(v) for f, v in zip(self.features, scores)}
        out["mean_r2"] = float(np.mean(scores))
        out["n_predictions"] = int(len(P))
        out["n_calls"] = int(n_calls)
        out["elapsed_s"] = float(elapsed)
        out["ms_per_prediction"] = float(1000 * elapsed / max(len(P), 1))
        out["ms_per_call"] = float(1000 * elapsed / max(n_calls, 1))
        out["predictions"] = P
        out["targets"] = Y
        return out


def project_minutes(ms_per_call: float, n_sequences: int, seq_len: int = 1000) -> float:
    """Minutos proyectados para un test de ``n_sequences`` secuencias dado el costo por llamada."""
    return ms_per_call * n_sequences * seq_len / 1000 / 60
