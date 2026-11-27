"""Evalúa una solución (carpeta o zip con ``solution.py``) con el scorer paso a paso y mide tiempos.

    python -m alfa_connectome.evaluate submissions/template --data <parquet> --folds configs/folds.json --fold 0
    python -m alfa_connectome.evaluate submissions/template.zip --data <parquet> --max-seq 20 --threads 1
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def _pushd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def load_solution(path: str | Path, threads: int | None = 1, hermetic: bool = False):
    """Importa ``solution.py`` de una carpeta o un zip y devuelve una instancia de ``PredictionModel``.

    Con ``hermetic=True`` falla si la solución importó módulos del paquete ``alfa_connectome`` (que no viaja en el
    zip): el contenedor oficial no los tiene y el fallback engañaría a la evaluación local.
    """
    if threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        try:
            import torch

            torch.set_num_threads(threads)
        except Exception:
            pass
    path = Path(path).resolve()
    if path.suffix == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="wnn_sub_"))
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp)
        path = tmp
    sol = path / "solution.py"
    if not sol.exists():
        raise FileNotFoundError(f"No hay solution.py en {path}")
    sys.path.insert(0, str(path))
    for name in ("solution", "gru_model"):
        sys.modules.pop(name, None)
    pkg_mods = [m for m in list(sys.modules) if m.startswith("alfa_connectome.") and m.split(".")[1] not in ("data", "scoring", "evaluate", "oof")]
    for m in pkg_mods:
        sys.modules.pop(m, None)
    with _pushd(path):
        spec = importlib.util.spec_from_file_location("solution", sol)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.PredictionModel()
    # Cualquier módulo del paquete que la solución haya traído (models, features, baselines, package, train...) es
    # una dependencia que el contenedor oficial no tiene. `scoring`/`data`/`evaluate`/`oof` ya estaban cargados por el
    # propio evaluador, así que no se pueden atribuir; el gate definitivo es scripts/replay_oficial.py (subproceso).
    leaked = [m for m in sys.modules if m.startswith("alfa_connectome.") and m.split(".")[1] not in ("data", "scoring", "evaluate", "oof")]
    if hermetic and leaked:
        raise RuntimeError(f"La solución importó {leaked} del paquete de desarrollo: el zip no es autosuficiente")
    return model, path


def main(argv=None):
    from .data import fold_indices, load_folds, load_sequences
    from .scoring import StepwiseScorer, project_minutes

    p = argparse.ArgumentParser(description="Evalúa solution.py con el scorer paso a paso")
    p.add_argument("solution", help="carpeta o zip con solution.py")
    p.add_argument("--data", required=True)
    p.add_argument("--folds", default=None)
    p.add_argument("--fold", type=int, default=None, help="evalúa sólo las secuencias de validación del fold")
    p.add_argument("--max-seq", type=int, default=None)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--progress", action="store_true")
    a = p.parse_args(argv)

    data = load_sequences(a.data)
    pos = None
    if a.folds and a.fold is not None:
        _, pos = fold_indices(data, load_folds(a.folds), a.fold)
    scorer = StepwiseScorer(data, seq_positions=pos, max_sequences=a.max_seq)
    model, sol_dir = load_solution(a.solution, threads=a.threads, hermetic=True)
    with _pushd(sol_dir):
        res = scorer.score(model, progress=a.progress)
    feats = [f for f in scorer.features]
    per = np.array([res[f] for f in feats])
    order = np.argsort(per)
    print(f"solución: {a.solution}")
    print(f"secuencias: {scorer.n_sequences} | predicciones: {res['n_predictions']}")
    print(f"R² medio: {res['mean_r2']:.5f} | peor: {feats[order[0]]}={per[order[0]]:.4f} | mejor: {feats[order[-1]]}={per[order[-1]]:.4f}")
    print(f"tiempo: {res['elapsed_s']:.1f} s | {res['ms_per_call']:.3f} ms/llamada | {res['ms_per_prediction']:.3f} ms/predicción")
    print(f"proyección con 1 hilo: {project_minutes(res['ms_per_call'], 517):.1f} min para 517 secuencias | {project_minutes(res['ms_per_call'], 1500):.1f} min para 1500")
    return res


if __name__ == "__main__":
    main()
