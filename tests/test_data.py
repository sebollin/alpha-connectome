import numpy as np

from alfa_connectome.data import load_sequences, make_folds, fold_indices, training_arrays


def test_load_shapes_and_alignment(synthetic_parquet):
    d = load_sequences(synthetic_parquet)
    assert d.X.shape == (6, 60, 4) and d.need_pred.shape == (6, 60)
    assert d.task == "next_state" and d.n_outputs == 4
    inp, tgt, mask = training_arrays(d)
    assert inp.shape == tgt.shape == (6, 59, 4)
    np.testing.assert_array_equal(tgt[:, 0], d.X[:, 1])  # el target del paso t es el estado en t+1
    assert mask[:, 9].sum() == 0 and mask[:, 10].sum() == 6  # warm-up hasta 9


def test_folds_deterministic_disjoint_and_holdout_never_trains(synthetic_parquet):
    from alfa_connectome.data import HOLDOUT, dev_indices, holdout_indices, split_by_fold

    d = load_sequences(synthetic_parquet)
    f1, f2 = make_folds(d.seq_ids, 3, 7, holdout_frac=1 / 3), make_folds(d.seq_ids, 3, 7, holdout_frac=1 / 3)
    assert f1 == f2
    hold = holdout_indices(d, f1)
    assert len(hold) == 2 and len(dev_indices(d, f1)) == 4
    for k in range(3):
        tr, va = fold_indices(d, f1, k)
        assert set(tr).isdisjoint(va)
        assert set(tr).isdisjoint(hold) and set(va).isdisjoint(hold)  # la evaluación externa no entrena ni valida
        assert len(tr) + len(va) == 4
    dev, none = split_by_fold(d, f1, None)
    assert none is None and dev.n_seq == 4
    todo, _ = split_by_fold(d, f1, None, include_holdout=True)
    assert todo.n_seq == 6
    assert all(v == HOLDOUT for s, v in f1["fold_of_seq"].items() if s in set(d.seq_ids[hold]))


def test_target_columns_detected(tmp_path):
    import pandas as pd

    df = pd.DataFrame({"seq_ix": [0] * 5, "step_in_seq": range(5), "need_prediction": [False, True, True, True, True], "p0": np.arange(5.0), "v0": np.ones(5), "t0": np.zeros(5), "t1": np.ones(5)})
    p = tmp_path / "x.parquet"
    df.to_parquet(p, index=False)
    d = load_sequences(p)
    assert d.task == "targets" and d.target_names == ["t0", "t1"] and d.feature_names == ["p0", "v0"]
    inp, tgt, mask = training_arrays(d)
    assert inp.shape == (1, 5, 2) and tgt.shape == (1, 5, 2)
