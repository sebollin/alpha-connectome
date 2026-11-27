from __future__ import annotations

import importlib.util

import numpy as np


def _module():
    spec = importlib.util.spec_from_file_location("escala_por_secuencia", "scripts/escala_por_secuencia.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_estimate_scale_identifies_all_grid_points():
    module = _module()
    for index, scale in enumerate(module.GRID_SCALES):
        y = np.asarray([[0.0, scale], [-2.0 * scale, 3.0 * scale], [4.0 * scale, -scale]])
        label, residual, margin, step_hat = module.estimate_scale(y)
        assert label == index
        assert residual < 1e-6
        assert margin > 1e-3
        assert abs(step_hat - scale) < 1e-6
