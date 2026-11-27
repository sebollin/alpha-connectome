import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from alfa_connectome.models.gru import WNN33GRUForecaster, load_checkpoint, save_checkpoint
from alfa_connectome.train_wnn33 import (
    _adaptation_mask,
    _batch_loss,
    _make_scheduler,
    _valid_adaptation_pool,
)


def test_real_mask_moves_tabular_wmse_optimum_but_deterministic_q_does_not():
    """Control positivo: m depende de Y|X, y q(X) no puede convertir all en scored."""
    rng = np.random.default_rng(801)
    x = rng.integers(0, 2, size=60_000)
    y = rng.normal(loc=np.where(x == 0, -0.25, 0.35), scale=0.9, size=len(x))
    z = np.clip(y, -2.0, 2.0)
    w = np.abs(z)
    # Ruido Bernoulli conserva selección dependiente de Y dado X.
    p_scored = 0.08 + 0.84 * (np.abs(y) > 0.7)
    m = rng.random(len(x)) < p_scored
    q_x = np.where(x == 0, 0.35, 1.75)  # determinista sólo de X

    def optimum(row_weight):
        out = []
        for value in (0, 1):
            selected = x == value
            weights = w[selected] if row_weight is None else w[selected] * row_weight[selected]
            values = z[selected]
            out.append(float((weights * values).sum() / weights.sum()))
        return np.asarray(out)

    all_opt = optimum(None)
    q_opt = optimum(q_x)
    mask_opt = optimum(m.astype(np.float64))
    expected_mask_opt = np.asarray([
        float((m[x == value] * w[x == value] * z[x == value]).sum() / (m[x == value] * w[x == value]).sum())
        for value in (0, 1)
    ])
    np.testing.assert_allclose(q_opt, all_opt, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(mask_opt, expected_mask_opt, atol=1e-12, rtol=1e-12)
    assert np.max(np.abs(mask_opt - all_opt)) > 0.08

    # Mínimos de la pérdida tabular simple (una constante por cada valor de X).
    candidates = np.linspace(-1.5, 1.5, 1201)
    for value in (0, 1):
        selected = x == value
        loss_all = np.asarray([(w[selected] * (z[selected] - c) ** 2).sum() for c in candidates])
        loss_q = np.asarray([(w[selected] * q_x[selected] * (z[selected] - c) ** 2).sum() for c in candidates])
        loss_mask = np.asarray([(w[selected] * m[selected] * (z[selected] - c) ** 2).sum() for c in candidates])
        assert candidates[loss_all.argmin()] == candidates[loss_q.argmin()]
        assert abs(candidates[loss_mask.argmin()] - candidates[loss_all.argmin()]) > 0.05


def test_adaptation_mask_scored_ignores_unscored_rows():
    need = torch.tensor([[False, True, True, True]])
    scored = torch.tensor([[True, False, True, False]])
    actual = _adaptation_mask(need, scored, "scored")
    expected = torch.tensor([[False, False, True, False]])
    assert torch.equal(actual, expected)
    pred = torch.zeros((1, 4, 2))
    target = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, -2.0], [1.0, 1.0]]])
    actual_loss = _batch_loss(pred, target, actual, "wmse", sequence_loss="per_sequence_wmse")
    expected_loss = _batch_loss(pred, target, expected, "wmse", sequence_loss="per_sequence_wmse")
    torch.testing.assert_close(actual_loss, expected_loss)


def test_adaptation_pool_reads_only_requested_acal_ids(tmp_path):
    n = 20_000
    seqs = np.repeat(np.asarray([111, 222], dtype=np.int64), n)
    steps = np.tile(np.arange(n, dtype=np.int64), 2)
    need = steps >= 99
    t0 = np.concatenate([np.where(steps[:n] % 2, 1.0, -1.0), np.ones(n)])
    t1 = np.concatenate([np.where(steps[:n] % 3, 1.0, -1.0), np.ones(n)])
    valid = pa.table({"seq_ix": seqs, "step_in_seq": steps, "need_prediction": need, "t0": t0, "t1": t1})
    scored = np.tile(np.asarray([False] * 99 + [True] * (n - 99)), 2)
    mask = pa.table({"seq_ix": seqs, "step_in_seq": steps, "is_scored": scored})
    valid_path, mask_path = tmp_path / "valid.parquet", tmp_path / "valid_mask.parquet"
    pq.write_table(valid, valid_path, row_group_size=n)
    pq.write_table(mask, mask_path, row_group_size=n)
    eligible, excluded, positions = _valid_adaptation_pool(valid_path, mask_path, np.asarray([111]))
    np.testing.assert_array_equal(eligible, np.asarray([111]))
    assert len(excluded) == 0 and positions == {111: 0, 222: 1}
    # El id no pedido no se abre para decidir el pool; pedirlo explícitamente sí lo excluye por sus signos.
    eligible2, excluded2, _ = _valid_adaptation_pool(valid_path, mask_path, np.asarray([222]))
    assert len(eligible2) == 0 and excluded2.tolist() == [222]


def test_q_oof_models_never_fit_their_own_sequence_fold():
    from scripts.ajustar_q import _oof_predictions

    samples = []
    for sequence in range(15):
        features = np.column_stack([np.full(8, sequence), np.arange(8)])
        labels = np.asarray([0, 1] * 4, dtype=np.float32)
        samples.append((features, labels))

    fitted = []

    class RecordingClassifier:
        def fit(self, features, labels):
            self.train_sequences = set(np.unique(features[:, 0]).astype(int).tolist())
            fitted.append(self.train_sequences)
            return self

        def predict_proba(self, features):
            return np.column_stack([np.full(len(features), 0.4), np.full(len(features), 0.6)])

    predictions, models, fold_of = _oof_predictions(RecordingClassifier, samples, seed=8, n_folds=5)
    assert len(predictions) == len(samples) and len(models) == 5
    for sequence, fold in enumerate(fold_of):
        fold_sequences = set(np.where(fold_of == fold)[0].tolist())
        assert fold_sequences.isdisjoint(models[int(fold)].train_sequences)
    assert len(fitted) == 5


def test_init_checkpoint_reproduces_prediction_before_first_step(tmp_path):
    torch.manual_seed(802)
    original = WNN33GRUForecaster(112, 8, 2, 2).eval()
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(original, checkpoint)
    restored = load_checkpoint(checkpoint).eval()
    values = torch.randn(1, 13, 112)
    torch.testing.assert_close(original(values)[0], restored(values)[0], atol=0.0, rtol=0.0)
    # También confirma la predicción stateful que usaría el primer paso del entrenador.
    p_original, h_original = original.step(values[:, 0])
    p_restored, h_restored = restored.step(values[:, 0])
    torch.testing.assert_close(p_original, p_restored, atol=0.0, rtol=0.0)
    torch.testing.assert_close(h_original, h_restored, atol=0.0, rtol=0.0)


def test_constant_schedule_keeps_learning_rate():
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([parameter], lr=1e-4, weight_decay=1e-4)
    scheduler = _make_scheduler(optimizer, "constant", 1e-4, 1, 2, 10, 0.1)
    rates = []
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    np.testing.assert_allclose(rates, np.full(4, 1e-4), atol=0.0, rtol=0.0)
