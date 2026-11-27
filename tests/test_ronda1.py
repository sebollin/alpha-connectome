"""Regresiones de la ronda 1 de refutación (2026-09-09): contrato oficial, estado de sólo lectura, orden de filas,
folds independientes del orden y rechazo de pesos de desarrollo."""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from alfa_connectome.data import load_sequences, make_folds
from alfa_connectome.models.baselines import PersistenceModel
from alfa_connectome.models.gru import CausalGRUForecaster, save_checkpoint
from alfa_connectome.package import build_zip
from alfa_connectome.scoring import StepwiseScorer

ROOT = Path(__file__).resolve().parents[1]


def _official():
    spec = importlib.util.spec_from_file_location("utils_wnn1", ROOT / "data/reference/utils_wnn1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Spy(PersistenceModel):
    def __init__(self):
        super().__init__()
        self.types = set()

    def predict(self, dp):
        self.types.add((type(dp.seq_ix).__name__, type(dp.step_in_seq).__name__, type(dp.need_prediction).__name__))
        return super().predict(dp)


def test_datapoint_field_types_match_official(synthetic_parquet):
    """Parquet todo numérico: el oficial entrega np.float64 en los tres metadatos; la réplica también."""
    utils = _official()
    a, b = Spy(), Spy()
    utils.ScorerStepByStep(str(synthetic_parquet)).score(a)
    StepwiseScorer(synthetic_parquet).score(b)
    assert a.types == b.types == {("float64", "float64", "float64")}


def test_list_prediction_rejected_like_official(synthetic_parquet):
    class ListModel(PersistenceModel):
        def predict(self, dp):
            out = super().predict(dp)
            return None if out is None else list(out)

    utils = _official()
    with pytest.raises(AttributeError):  # el oficial crashea
        utils.ScorerStepByStep(str(synthetic_parquet)).score(ListModel())
    with pytest.raises(ValueError):  # la réplica rechaza con mensaje
        StepwiseScorer(synthetic_parquet).score(ListModel())


def test_state_is_read_only(synthetic_parquet):
    class Mutator(PersistenceModel):
        def predict(self, dp):
            dp.state[0] = 999.0
            return super().predict(dp)

    with pytest.raises(ValueError, match="read-only"):
        StepwiseScorer(synthetic_parquet).score(Mutator())


def test_interleaved_rows_are_rejected_and_unsorted_steps_warn(tmp_path):
    # intercalado (0,1,2,0,1,2,...): el oficial vería un cambio de seq_ix en cada fila → bloques no contiguos → error
    rows = []
    for t in range(6):
        for s in range(3):
            rows.append([s, t, int(2 <= t <= 4), float(s), float(t)])
    df = pd.DataFrame(rows, columns=["seq_ix", "step_in_seq", "need_prediction", "0", "1"])
    p = tmp_path / "inter.parquet"
    df.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="bloques no contiguos"):
        load_sequences(p)
    # agrupado pero con pasos desordenados dentro del bloque → aviso (el oficial no ordena)
    df2 = df.sort_values(["seq_ix", "step_in_seq"]).copy()
    df2 = pd.concat([df2.iloc[[1, 0, 2, 3, 4, 5]], df2.iloc[6:]])
    df2.to_parquet(p, index=False)
    with pytest.warns(UserWarning, match="agrupadas"):
        load_sequences(p)
    df.sort_values(["seq_ix", "step_in_seq"]).to_parquet(p, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_sequences(p)  # ordenado: sin aviso


def test_make_folds_order_independent():
    ids = np.arange(20)
    f1 = make_folds(ids, 4, 3)
    f2 = make_folds(ids[::-1], 4, 3)
    assert f1 == f2


def test_package_refuses_dev_weights(tmp_path):
    d = tmp_path / "sol"
    d.mkdir()
    (d / "solution.py").write_text("class PredictionModel:\n    def predict(self, dp):\n        return None\n")
    (d / "weights").mkdir()
    m = CausalGRUForecaster(n_features=3, d_model=4, n_layers=1)
    save_checkpoint(m, d / "weights" / "m.pt", data_path="data/raw/wnn1/competition_package/datasets/train.parquet")
    with pytest.raises(RuntimeError, match="DESARROLLO"):
        build_zip(d, tmp_path / "a.zip")
    build_zip(d, tmp_path / "b.zip", allow_dev_weights=True)
    save_checkpoint(m, d / "weights" / "m.pt", data_path="data/raw/wnn33/train.parquet")
    build_zip(d, tmp_path / "c.zip")


@torch.no_grad()
def test_return_heads_mean_equals_step():
    torch.manual_seed(0)
    m = CausalGRUForecaster(n_features=5, d_model=8, n_layers=1, n_heads=3, residual=True).eval()
    x = torch.randn(2, 12, 5)
    heads, _ = m(x, return_heads=True)
    assert heads.shape == (3, 2, 12, 5)
    avg, _ = m(x)
    assert torch.allclose(heads.mean(0), avg, atol=1e-6)
    h = None
    ys = []
    for t in range(12):
        y, h = m.step(x[:, t], h)
        ys.append(y)
    assert torch.allclose(torch.stack(ys, 1), avg, atol=1e-5)


def test_r2_on_empty_is_nan_not_one():
    from alfa_connectome.scoring import masked_r2, r2_per_feature
    with pytest.warns(UserWarning):
        out = r2_per_feature(np.zeros((0, 3)), np.zeros((0, 3)))
    assert np.isnan(out).all()
    pred = np.zeros((2, 5, 3)); tgt = np.ones((2, 5, 3)); mask = np.zeros((2, 5), dtype=bool)
    with pytest.warns(UserWarning):
        assert np.isnan(masked_r2(pred, tgt, mask)).all()


def test_repeated_seq_blocks_are_rejected(tmp_path):
    rows = []
    for block in (0, 1, 0):
        for t in range(5):
            rows.append([block, t, int(t >= 2), float(t)])
    df = pd.DataFrame(rows, columns=["seq_ix", "step_in_seq", "need_prediction", "0"])
    p = tmp_path / "blocks.parquet"
    df.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="bloques no contiguos"):
        load_sequences(p)


def test_scorer_passes_real_step_values(tmp_path):
    rows = [[0, t, int(t >= 12), float(t)] for t in range(10, 20)]
    df = pd.DataFrame(rows, columns=["seq_ix", "step_in_seq", "need_prediction", "0"])
    p = tmp_path / "steps.parquet"
    df.to_parquet(p, index=False)

    class StepSpy(PersistenceModel):
        seen = []

        def predict(self, dp):
            StepSpy.seen.append(float(dp.step_in_seq))
            return super().predict(dp)

    StepwiseScorer(p).score(StepSpy())
    assert StepSpy.seen[:3] == [10.0, 11.0, 12.0]


def test_meta_columns_position_warning(tmp_path):
    df = pd.DataFrame({"seq_ix": [0] * 4, "step_in_seq": range(4), "0": np.arange(4.0), "need_prediction": [0, 1, 1, 0]})
    p = tmp_path / "cols.parquet"
    df.to_parquet(p, index=False)
    with pytest.warns(UserWarning, match="tres primeras columnas"):
        load_sequences(p)
