import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from alfa_connectome.data import load_sequences
from alfa_connectome.evaluate import _pushd, load_solution
from alfa_connectome.models.gru import CausalGRUForecaster, save_checkpoint
from alfa_connectome.package import build_zip
from alfa_connectome.scoring import StepwiseScorer

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "submissions" / "template"


def _copy_template(tmp_path, with_weights: bool, n_features: int):
    d = tmp_path / "sol"
    shutil.copytree(TEMPLATE, d, ignore=shutil.ignore_patterns("weights", "__pycache__"))
    (d / "weights").mkdir()
    if with_weights:
        torch.manual_seed(0)
        for i in range(2):
            m = CausalGRUForecaster(n_features=n_features, d_model=8, n_layers=1, n_heads=2)
            save_checkpoint(m, d / "weights" / f"m{i}.pt", data_path="data/raw/wnn33/train.parquet")  # procedencia
    return d


def test_template_fallback_runs_with_official_scorer_semantics(synthetic_parquet, tmp_path):
    d = _copy_template(tmp_path, with_weights=False, n_features=4)
    zip_path = build_zip(d, tmp_path / "sol.zip")
    model, sol_dir = load_solution(zip_path)
    assert model.backend == "ewma"
    with _pushd(sol_dir):
        res = StepwiseScorer(synthetic_parquet).score(model)
    assert np.isfinite(res["mean_r2"])
    sys.modules.pop("solution", None)


def test_template_gru_ensemble_resets_and_is_deterministic(synthetic_parquet, tmp_path):
    d = _copy_template(tmp_path, with_weights=True, n_features=4)
    zip_path = build_zip(d, tmp_path / "sol.zip")
    assert (d / "gru_model.py").exists()  # copiado por el empaquetador
    data = load_sequences(synthetic_parquet)
    sc = StepwiseScorer(data, max_sequences=2)
    m1, sol_dir = load_solution(zip_path)
    assert m1.backend.startswith("gru_ensemble[2]")
    with _pushd(sol_dir):
        r1 = sc.score(m1)
        m2, _ = load_solution(zip_path)
        r2 = sc.score(m2)
    assert np.abs(r1["predictions"] - r2["predictions"]).max() == 0.0
    # reset: la primera predicción de la secuencia 2 no depende de la secuencia 1
    with _pushd(sol_dir):
        m3, _ = load_solution(zip_path)
        r3 = StepwiseScorer(data, seq_positions=[1]).score(m3)
    n_per_seq = int(data.need_pred[0].sum())
    np.testing.assert_allclose(r1["predictions"][n_per_seq:], r3["predictions"], atol=1e-6)
    sys.modules.pop("solution", None)
