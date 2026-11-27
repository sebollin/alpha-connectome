"""Baselines causales con la interfaz ``predict(DataPoint)`` del scorer.

Todos resetean su estado cuando cambia ``seq_ix`` y actualizan el estado en todos los pasos (incluido el
warm-up), devolviendo ``None`` cuando ``need_prediction`` es False.
"""
from __future__ import annotations

import numpy as np

from ..features import FeatureSpec, OnlineFeatureState, build_causal_features


class _Stateful:
    def __init__(self):
        self._seq = None

    def _maybe_reset(self, dp) -> None:
        if self._seq != dp.seq_ix:
            self._seq = dp.seq_ix
            self.reset()

    def reset(self) -> None:  # pragma: no cover - overridden
        pass

    def update(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    def predict(self, dp):
        self._maybe_reset(dp)
        out = self.update(np.asarray(dp.state, dtype=np.float32))
        if not dp.need_prediction:
            return None
        return np.asarray(out, dtype=np.float32)


class PersistenceModel(_Stateful):
    """Predice el estado actual (en WNN1 da R² ≈ −0,39: la serie es anti-persistente)."""

    def update(self, x):
        return x.copy()


class ZeroModel(_Stateful):
    """Predice cero (≈ media global de datos blanqueados)."""

    def update(self, x):
        return np.zeros_like(x)


class ExpandingMeanModel(_Stateful):
    """Media de todos los estados vistos en la secuencia (el ejemplo oficial de WNN1)."""

    def reset(self):
        self.sum = None
        self.n = 0

    def update(self, x):
        self.sum = x.copy() if self.sum is None else self.sum + x
        self.n += 1
        return self.sum / self.n


class EWMAModel(_Stateful):
    """Media móvil exponencial. En WNN1, α = 0,05 da R² ≈ 0,258."""

    def __init__(self, alpha: float = 0.05):
        super().__init__()
        self.alpha = float(alpha)

    def reset(self):
        self.e = None

    def update(self, x):
        self.e = x.copy() if self.e is None else self.alpha * x + (1 - self.alpha) * self.e
        return self.e.copy()


class RidgeLagModel(_Stateful):
    """Ridge multi-salida sobre features causales (EWMAs, lags, volatilidad). Techo lineal ≈ 0,32 en WNN1."""

    def __init__(self, alpha: float = 10.0, spec: FeatureSpec | None = None):
        super().__init__()
        self.alpha = alpha
        self.spec = spec or FeatureSpec()
        self.coef_ = None
        self.intercept_ = None
        self.state = None

    def fit(self, inputs: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> "RidgeLagModel":
        from sklearn.linear_model import Ridge

        F = build_causal_features(inputs, self.spec)
        m = mask.astype(bool)
        reg = Ridge(alpha=self.alpha).fit(F[m], targets[m])
        self.coef_ = reg.coef_.T.astype(np.float32)
        self.intercept_ = reg.intercept_.astype(np.float32)
        self.n_features = inputs.shape[2]
        return self

    def reset(self):
        self.state = OnlineFeatureState(self.n_features, self.spec)

    def update(self, x):
        f = self.state.update(x)
        return f @ self.coef_ + self.intercept_
