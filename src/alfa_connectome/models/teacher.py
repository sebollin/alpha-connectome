"""Maestros para destilación durante el entrenamiento WNN33.

El maestro no forma parte del grafo exportable.  ``BiGRUTeacher`` conserva las
claves ``gru.*``/``head.*`` del script de entrenamiento privilegiado y la
proyección de features vive fuera de ``state_dict``: es fija y se carga desde
un ``.npz`` (o se genera determinísticamente para tests).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .gru import WNN33GRUForecaster, load_checkpoint


def _autocast_context(device: torch.device):
    """Devuelve autocast bf16 sólo en dispositivos donde está soportado por el trainer."""
    enabled = device.type in {"cpu", "cuda"}
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def _checkpoint_payload(path: str | Path, map_location: str = "cpu") -> dict:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"checkpoint de maestro ilegible: {path}")
    return payload


def _infer_bigru_hidden(payload: dict) -> int:
    if payload.get("H") is not None:
        return int(payload["H"])
    state = payload["state_dict"]
    weight = state.get("gru.weight_hh_l0")
    if weight is None or weight.ndim != 2 or weight.shape[0] % 3:
        raise ValueError("checkpoint BiGRU requiere H o gru.weight_hh_l0 con forma válida")
    return int(weight.shape[0] // 3)


def _load_projection(
    projection: str | Path | None,
    *,
    input_dim: int,
    k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carga ``mean``/``components``/``scale`` o crea una proyección random fija.

    ``scale`` es opcional para conservar los artefactos de Constructor 10. Los
    artefactos nuevos lo usan para que cada coordenada de la PCA tenga varianza
    comparable antes de entrar a la pérdida de features.
    """
    if projection is not None and str(projection).lower() not in {"random", "none"}:
        path = Path(projection)
        try:
            data = np.load(path)
            mean = np.asarray(data["mean"], dtype=np.float32)
            components = np.asarray(data["components"], dtype=np.float32)
            scale = np.asarray(data["scale"], dtype=np.float32) if "scale" in data else np.ones(components.shape[0], dtype=np.float32)
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f"PCA de maestro ilegible: {path}") from exc
        if mean.shape != (input_dim,) or components.ndim != 2 or components.shape[1] != input_dim:
            raise ValueError(
                f"PCA de maestro debe tener mean=({input_dim},), components=(k,{input_dim}); "
                f"recibió {mean.shape} y {components.shape}"
            )
        if scale.shape != (components.shape[0],) or not np.isfinite(scale).all() or (scale <= 0.0).any():
            raise ValueError("PCA de maestro debe tener scale=(k,) finita y positiva")
        if k != components.shape[0]:
            k = components.shape[0]
        if not np.isfinite(mean).all() or not np.isfinite(components).all():
            raise ValueError("PCA de maestro contiene valores no finitos")
        return mean, components, scale
    if k <= 0:
        raise ValueError("k de la proyección random debe ser positivo")
    rng = np.random.default_rng(int(seed))
    matrix = rng.standard_normal((input_dim, int(k))).astype(np.float32)
    # Normalización por columna evita que la escala de la pérdida dependa de k.
    matrix /= np.linalg.norm(matrix, axis=0, keepdims=True).clip(min=1e-8)
    return np.zeros(input_dim, dtype=np.float32), matrix.T.copy(), np.ones(int(k), dtype=np.float32)


class _FixedProjection:
    """Proyección fija que deliberadamente no entra al state_dict del maestro."""

    def __init__(self, mean: np.ndarray, components: np.ndarray, scale: np.ndarray | None = None):
        self.mean = np.asarray(mean, dtype=np.float32).copy()
        self.components = np.asarray(components, dtype=np.float32).copy()
        self.scale = np.ones(self.components.shape[0], dtype=np.float32) if scale is None else np.asarray(scale, dtype=np.float32).copy()
        if self.scale.shape != (self.components.shape[0],) or not np.isfinite(self.scale).all() or (self.scale <= 0.0).any():
            raise ValueError("la escala de proyección debe ser positiva y tener una entrada por componente")

    @property
    def k(self) -> int:
        return int(self.components.shape[0])

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        mean = torch.from_numpy(self.mean).to(device=hidden.device, dtype=torch.float32)
        components = torch.from_numpy(self.components).to(device=hidden.device, dtype=torch.float32)
        scale = torch.from_numpy(self.scale).to(device=hidden.device, dtype=torch.float32)
        return ((hidden.float() - mean) @ components.t()) / scale


class BiGRUTeacher(nn.Module):
    """BiGRU de dos capas con la arquitectura exacta del maestro privilegiado."""

    def __init__(
        self,
        H: int = 256,
        *,
        pca: str | Path | None = None,
        proj: str = "random",
        k: int = 32,
        seed: int = 0,
    ):
        super().__init__()
        self.H = int(H)
        self.gru = nn.GRU(112, self.H, num_layers=2, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * self.H, 2)
        projection = pca if pca is not None else proj
        mean, components, scale = _load_projection(projection, input_dim=2 * self.H, k=int(k), seed=int(seed))
        self._projection = _FixedProjection(mean, components, scale)
        self.proj_kind = "pca" if pca is not None else str(proj)

    @property
    def feature_dim(self) -> int:
        return self._projection.k

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        pca: str | Path | None = None,
        proj: str = "random",
        k: int = 32,
        seed: int = 0,
        map_location: str = "cpu",
    ) -> "BiGRUTeacher":
        payload = _checkpoint_payload(path, map_location=map_location)
        model = cls(_infer_bigru_hidden(payload), pca=pca, proj=proj, k=k, seed=seed)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
        return model

    def _forward_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, _ = self.gru(x)
        return self.head(hidden), hidden

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        with _autocast_context(x.device):
            pred, hidden = self._forward_hidden(x)
            feat = self._projection(hidden)
        return pred.float(), feat.float()

    @torch.no_grad()
    def forward_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Devuelve predicción y embedding crudo para ajustar PCA."""
        self.eval()
        with _autocast_context(x.device):
            pred, hidden = self._forward_hidden(x)
        return pred.float(), hidden.float()


class CausalGRUTeacher(nn.Module):
    """Adaptador del checkpoint causal para el control ``kind: causal_gru``."""

    def __init__(self, model: WNN33GRUForecaster, *, pca: str | Path | None = None, proj: str = "random", k: int = 32, seed: int = 0):
        super().__init__()
        self.model = model
        self.d_model = int(model.d_models[-1])
        projection = pca if pca is not None else proj
        mean, components, scale = _load_projection(projection, input_dim=self.d_model, k=int(k), seed=int(seed))
        self._projection = _FixedProjection(mean, components, scale)
        self.proj_kind = "pca" if pca is not None else str(proj)

    @property
    def feature_dim(self) -> int:
        return self._projection.k

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        pca: str | Path | None = None,
        proj: str = "random",
        k: int = 32,
        seed: int = 0,
        map_location: str = "cpu",
    ) -> "CausalGRUTeacher":
        model = load_checkpoint(path, map_location=map_location)
        if not isinstance(model, WNN33GRUForecaster):
            raise ValueError(f"checkpoint causal_gru no contiene WNN33GRUForecaster: {path}")
        return cls(model, pca=pca, proj=proj, k=k, seed=seed)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        with _autocast_context(x.device):
            pred, _, hidden = self.model(x, return_hidden=True)
            feat = self._projection(hidden)
        return pred.float(), feat.float()

    @torch.no_grad()
    def forward_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        with _autocast_context(x.device):
            pred, _, hidden = self.model(x, return_hidden=True)
        return pred.float(), hidden.float()


def load_teacher(
    path: str | Path,
    kind: str,
    *,
    pca: str | Path | None = None,
    proj: str = "random",
    k: int = 32,
    seed: int = 0,
    map_location: str = "cpu",
) -> nn.Module:
    """Carga el adaptador pedido por ``train.teacher.kind``."""
    kind = str(kind).lower()
    if kind == "bigru":
        return BiGRUTeacher.load(path, pca=pca, proj=proj, k=k, seed=seed, map_location=map_location)
    if kind == "causal_gru":
        return CausalGRUTeacher.load(path, pca=pca, proj=proj, k=k, seed=seed, map_location=map_location)
    raise ValueError("train.teacher.kind debe ser 'bigru' o 'causal_gru'")
