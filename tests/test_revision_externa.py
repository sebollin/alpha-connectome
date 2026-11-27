"""Regresiones de la revisión externa (2026-09-10): buffer reutilizado, procedencia, gru_model sincronizado,
hermeticidad y R² OOF concatenado."""
from pathlib import Path

import numpy as np
import pytest
import torch

from alfa_connectome.data import load_sequences, make_folds, fold_indices, training_arrays
from alfa_connectome.models.baselines import PersistenceModel
from alfa_connectome.models.gru import CausalGRUForecaster, save_checkpoint
from alfa_connectome.oof import load_oof, paired_delta, r2_concat, sequence_stats
from alfa_connectome.package import build_zip, ensure_gru_module
from alfa_connectome.scoring import StepwiseScorer, masked_r2

ROOT = Path(__file__).resolve().parents[1]


def test_reused_output_buffer_is_detected(synthetic_parquet):
    class Reuser(PersistenceModel):
        def __init__(self):
            super().__init__()
            self.buf = np.zeros(4, dtype=np.float32)

        def predict(self, dp):
            out = super().predict(dp)
            if out is None:
                return None
            self.buf[:] = out  # misma memoria en cada llamada
            return self.buf

    with pytest.raises(ValueError, match="mismo objeto"):
        StepwiseScorer(synthetic_parquet).score(Reuser())


def test_package_requires_provenance(tmp_path):
    d = tmp_path / "sol"
    d.mkdir()
    (d / "solution.py").write_text("class PredictionModel:\n    def predict(self, dp):\n        return None\n")
    (d / "weights").mkdir()
    m = CausalGRUForecaster(n_features=3, d_model=4, n_layers=1)
    save_checkpoint(m, d / "weights" / "m.pt")  # sin data_path
    with pytest.raises(RuntimeError, match="sin procedencia"):
        build_zip(d, tmp_path / "a.zip")


def test_stale_gru_module_is_resynced(tmp_path):
    d = tmp_path / "sol"
    d.mkdir()
    (d / "solution.py").write_text("from gru_model import load_checkpoint\nclass PredictionModel:\n    def predict(self, dp):\n        return None\n")
    (d / "gru_model.py").write_text("# copia vieja\n")
    ensure_gru_module(d)
    assert (d / "gru_model.py").read_bytes() == (ROOT / "src/alfa_connectome/models/gru.py").read_bytes()


def test_hermetic_load_rejects_package_fallback(tmp_path):
    from alfa_connectome.evaluate import load_solution

    d = tmp_path / "sol"
    d.mkdir()
    (d / "solution.py").write_text("from alfa_connectome.models.gru import load_checkpoint\nclass PredictionModel:\n    backend = 'x'\n    def predict(self, dp):\n        return None\n")
    with pytest.raises(RuntimeError, match="autosuficiente"):
        load_solution(d, hermetic=True)


def test_oof_concat_matches_direct_and_mean_of_folds_differs(synthetic_parquet, tmp_path):
    data = load_sequences(synthetic_parquet, dtype=np.float64)
    folds = make_folds(data.seq_ids, 2, 1, holdout_frac=0.0)
    X, Y, M = training_arrays(data)
    rng = np.random.default_rng(0)
    runs = []
    for f in (0, 1):
        _, va = fold_indices(data, folds, f)
        pred = (Y[va] + rng.normal(scale=0.5 + f, size=Y[va].shape)).astype(np.float32)
        d = tmp_path / f"run_f{f}"
        d.mkdir()
        np.savez_compressed(d / "oof.npz", seq_ids=data.seq_ids[va], pred=pred, mask=M[va], fold=np.array(f), feature_names=np.array(data.feature_names), train_seq_ids=np.array([]))
        runs.append(d)
    oof, _ = load_oof(runs)
    stats = sequence_stats(data, oof)
    concat = r2_concat(stats).mean()
    # directo: concatenar todas las OOF y aplicar masked_r2 sobre el conjunto completo
    P = np.zeros_like(Y, dtype=np.float32)
    for s, (pred, mask, fold) in oof.items():
        P[list(data.seq_ids).index(s)] = pred
    direct = masked_r2(P, Y, M).mean()
    assert abs(concat - direct) < 1e-9
    per_fold = [r2_concat(stats, [s for s, v in stats.items() if v["fold"] == f]).mean() for f in (0, 1)]
    assert abs(np.mean(per_fold) - concat) > 1e-6  # promediar folds no es concatenar
    d = paired_delta(stats, stats, n_boot=50)
    assert d["delta"] == 0.0 and d["ci95"] == (0.0, 0.0)
