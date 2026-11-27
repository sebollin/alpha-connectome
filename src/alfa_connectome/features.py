"""Features causales, con versión online (O(1) por paso) y versión vectorizada (para entrenar).

Ambas producen exactamente el mismo vector; ``tests/test_features.py`` lo verifica.
Orden del vector: [estado, ewma_α..., estado−ewma_α..., lag_k..., ewm_std] .
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_ALPHAS = (0.02, 0.05, 0.1, 0.2)
DEFAULT_LAGS = (1, 2, 3, 5, 10)
DEFAULT_VAR_ALPHA = 0.05


@dataclass
class FeatureSpec:
    ewma_alphas: tuple[float, ...] = DEFAULT_ALPHAS
    lags: tuple[int, ...] = DEFAULT_LAGS
    var_alpha: float = DEFAULT_VAR_ALPHA

    def width(self, n_features: int) -> int:
        return n_features * (1 + 2 * len(self.ewma_alphas) + len(self.lags) + 1)


class OnlineFeatureState:
    """Mantiene EWMAs, lags y varianza EWM de una secuencia; ``update`` devuelve el vector de features."""

    def __init__(self, n_features: int, spec: FeatureSpec | None = None):
        self.n = n_features
        self.spec = spec or FeatureSpec()
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.ewmas = [None] * len(self.spec.ewma_alphas)
        self.history: list[np.ndarray] = []
        self.ewm_mean = None
        self.ewm_var = None

    def update(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32)
        parts = [x]
        for i, a in enumerate(self.spec.ewma_alphas):
            self.ewmas[i] = x.copy() if self.ewmas[i] is None else a * x + (1 - a) * self.ewmas[i]
        parts += self.ewmas
        parts += [x - e for e in self.ewmas]
        self.history.append(x)
        maxlag = max(self.spec.lags) if self.spec.lags else 0
        if len(self.history) > maxlag + 1:
            self.history.pop(0)
        for k in self.spec.lags:
            parts.append(self.history[-1 - k] if len(self.history) > k else self.history[0])
        a = self.spec.var_alpha
        if self.ewm_mean is None:
            self.ewm_mean, self.ewm_var = x.copy(), np.zeros_like(x)
        else:
            delta = x - self.ewm_mean
            self.ewm_mean = self.ewm_mean + a * delta
            self.ewm_var = (1 - a) * (self.ewm_var + a * delta * delta)
        parts.append(np.sqrt(self.ewm_var))
        self.t += 1
        return np.concatenate(parts).astype(np.float32)


def build_causal_features(X: np.ndarray, spec: FeatureSpec | None = None) -> np.ndarray:
    """Versión vectorizada sobre (S, T, D) → (S, T, F); mismo resultado que ``OnlineFeatureState``."""
    spec = spec or FeatureSpec()
    X = np.asarray(X, dtype=np.float32)
    S, T, D = X.shape
    parts = [X]
    ewmas = []
    for a in spec.ewma_alphas:
        e = np.empty_like(X)
        e[:, 0] = X[:, 0]
        for t in range(1, T):
            e[:, t] = a * X[:, t] + (1 - a) * e[:, t - 1]
        ewmas.append(e)
    parts += ewmas
    parts += [X - e for e in ewmas]
    for k in spec.lags:
        lag = np.empty_like(X)
        lag[:, :k] = X[:, :1]
        lag[:, k:] = X[:, :-k] if k > 0 else X
        parts.append(lag)
    a = spec.var_alpha
    m = np.empty_like(X)
    v = np.empty_like(X)
    m[:, 0] = X[:, 0]
    v[:, 0] = 0.0
    for t in range(1, T):
        delta = X[:, t] - m[:, t - 1]
        m[:, t] = m[:, t - 1] + a * delta
        v[:, t] = (1 - a) * (v[:, t - 1] + a * delta * delta)
    parts.append(np.sqrt(v))
    return np.concatenate(parts, axis=2).astype(np.float32)
