import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

from alfa_connectome.data import load_sequences, training_arrays
from alfa_connectome.models.baselines import EWMAModel, ExpandingMeanModel, PersistenceModel
from alfa_connectome.scoring import StepwiseScorer, masked_r2, r2_per_feature

ROOT = Path(__file__).resolve().parents[1]


def _official_utils():
    spec = importlib.util.spec_from_file_location("utils_wnn1", ROOT / "data/reference/utils_wnn1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_r2_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(500, 5))
    p = y + rng.normal(scale=0.7, size=y.shape)
    ours = r2_per_feature(y, p)
    ref = r2_score(y, p, multioutput="raw_values")
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-12)


def test_stepwise_scorer_equals_official(synthetic_parquet):
    utils = _official_utils()
    for factory in (PersistenceModel, ExpandingMeanModel, lambda: EWMAModel(0.1)):
        official = utils.ScorerStepByStep(str(synthetic_parquet)).score(factory())
        ours = StepwiseScorer(synthetic_parquet).score(factory())
        assert abs(official["mean_r2"] - ours["mean_r2"]) < 1e-9
        for f in [c for c in official if c != "mean_r2"]:
            assert abs(official[f] - ours[f]) < 1e-9


def test_masked_r2_equals_stepwise_for_persistence(synthetic_parquet):
    data = load_sequences(synthetic_parquet)
    inp, tgt, mask = training_arrays(data)
    batched = masked_r2(inp, tgt, mask).mean()
    stepwise = StepwiseScorer(data).score(PersistenceModel())["mean_r2"]
    assert abs(batched - stepwise) < 1e-9


def test_scorer_rejects_bad_contract(synthetic_parquet):
    class Bad:
        def predict(self, dp):
            return np.zeros(4)  # devuelve algo en warm-up

    import pytest

    with pytest.raises(ValueError):
        StepwiseScorer(synthetic_parquet).score(Bad())
