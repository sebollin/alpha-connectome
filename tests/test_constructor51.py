"""Constructor 51 (E110/E111): opciones opt-in del cargador y sonda de dominio.

- ``train.extra_interleave: uniform`` reparte los lotes de valid en toda la época; el valor por omisión (round-robin) no cambia.
- ``train.extra_oversample: k`` repite cada secuencia de las fuentes extra k veces por época, barajadas.
- ``train.sequence_sampling_weights`` sortea las secuencias de train con reposición según pesos, determinista con la semilla.
- ``train.train_ids`` restringe el pool de train (vacío = sólo valid) y ``extra_sources`` admite ``mask: like_train`` + ``q: path``
  para que la pérdida en valid se defina igual que en train.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from alfa_connectome.data import RowGroupDataset
from alfa_connectome.train_wnn33 import (
    _MixedBatchLoader,
    _WeightedRowGroupDataset,
    _load_id_list,
    _load_sequence_sampling_weights,
    _restrict_train_ids,
    _stream_mask_and_weight,
    _uniform_interleave_schedule,
    main,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet"
VALID = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet"
Q_TRAIN = ROOT / "data/processed/wnn33/q_train_full.f16"
HAS_DATA = TRAIN.exists() and VALID.exists() and Q_TRAIN.exists()


class _Dataset:
    def __init__(self):
        self.epochs = []

    def set_epoch(self, value):
        self.epochs.append(value)


def _streams(counts):
    return [{"dataset": _Dataset(), "loader": [{"source": index}] * count} for index, count in enumerate(counts)]


def _historical_round_robin(counts):
    """Copia literal del algoritmo previo a C51, como referencia del camino por omisión."""
    remaining = list(counts)
    schedule = []
    while any(remaining):
        for index, count in enumerate(remaining):
            if count:
                schedule.append(index)
                remaining[index] -= 1
    return schedule


@pytest.mark.parametrize("counts", [[2, 1], [332, 59], [390, 59, 30], [5, 0, 3], [0, 59]])
def test_default_interleave_is_the_historical_round_robin(counts):
    loader = _MixedBatchLoader(_streams(counts), seed=51)
    assert loader._schedule == _historical_round_robin(counts)
    explicit = _MixedBatchLoader(_streams(counts), seed=51, interleave="round_robin")
    assert explicit._schedule == loader._schedule
    assert [batch["source"] for batch, _ in loader] == loader._schedule


def test_round_robin_puts_all_valid_in_the_first_third():
    schedule = _historical_round_robin([332, 59])
    valid_positions = [i for i, source in enumerate(schedule) if source == 1]
    assert valid_positions[-1] < 0.31 * len(schedule)


def test_uniform_interleave_positions():
    assert _uniform_interleave_schedule([4, 2]) == [0, 1, 0, 0, 1, 0]
    assert _uniform_interleave_schedule([3, 1]) == [0, 0, 1, 0]
    counts = [332, 59]
    schedule = _uniform_interleave_schedule(counts)
    assert np.bincount(schedule).tolist() == counts
    total = len(schedule)
    valid_positions = np.flatnonzero(np.asarray(schedule) == 1)
    # Cada lote de valid cae a menos de un lote de su fracción ideal (i + 1/2) / n de la época.
    ideal = (np.arange(59) + 0.5) / 59 * total
    assert np.max(np.abs(valid_positions - ideal)) <= 1.0
    assert valid_positions[-1] > 0.95 * total
    gaps = np.diff(valid_positions)
    assert gaps.min() >= 5 and gaps.max() <= 7
    loader = _MixedBatchLoader(_streams(counts), seed=51, interleave="uniform")
    assert loader._schedule == schedule
    assert [batch["source"] for batch, _ in loader] == schedule
    loader.set_epoch(3)
    assert loader._schedule == schedule  # sin aleatoriedad: el orden interno lo dan los datasets


def test_uniform_interleave_three_sources_and_empty_train():
    schedule = _uniform_interleave_schedule([10, 0, 5])
    assert np.bincount(schedule, minlength=3).tolist() == [10, 0, 5]
    assert _uniform_interleave_schedule([0, 59]) == [1] * 59
    with pytest.raises(ValueError, match="extra_interleave"):
        _MixedBatchLoader(_streams([1, 1]), seed=1, interleave="random")


def test_oversample_counts_and_shuffle(tmp_path):
    groups = np.array([3, 7, 11, 19, 23], dtype=np.int64)
    k = 3
    dataset = RowGroupDataset(tmp_path / "unused.parquet", np.tile(groups, k), seed=30_017, shuffle=True)
    seen = []
    for epoch in range(3):
        dataset.set_epoch(epoch)
        order = dataset.base_groups[dataset._order]
        assert len(order) == k * len(groups)
        values, counts = np.unique(order, return_counts=True)
        assert values.tolist() == groups.tolist() and counts.tolist() == [k] * len(groups)
        seen.append(order.tolist())
    assert seen[0] != seen[1]
    again = RowGroupDataset(tmp_path / "unused.parquet", np.tile(groups, k), seed=30_017, shuffle=True)
    again.set_epoch(1)
    assert again.base_groups[again._order].tolist() == seen[1]


def test_weighted_sampling_is_deterministic_and_follows_weights(tmp_path):
    groups = np.arange(10, dtype=np.int64) * 2
    weights = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 11.0])
    first = _WeightedRowGroupDataset(tmp_path / "unused.parquet", groups, weights, seed=45)
    second = _WeightedRowGroupDataset(tmp_path / "unused.parquet", groups, weights, seed=45)
    orders = []
    for epoch in range(200):
        first.set_epoch(epoch)
        second.set_epoch(epoch)
        assert np.array_equal(first._order, second._order)
        assert len(first) == len(groups)
        orders.append(first._order.copy())
    assert not np.array_equal(orders[0], orders[1])
    counts = np.bincount(np.concatenate(orders), minlength=len(groups))
    assert counts[0] == 0
    assert counts[9] / counts.sum() == pytest.approx(11.0 / 19.0, abs=0.03)
    other_seed = _WeightedRowGroupDataset(tmp_path / "unused.parquet", groups, weights, seed=46)
    other_seed.set_epoch(0)
    assert not np.array_equal(other_seed._order, orders[0])
    # No consume el generador global de NumPy.
    np.random.seed(0)
    expected = np.random.random()
    np.random.seed(0)
    first.set_epoch(7)
    assert np.random.random() == expected


def test_sampling_weights_loader_npz_and_npy(tmp_path):
    train_ids = np.array([100, 200, 300], dtype=np.int64)
    train_groups = np.array([0, 2, 4], dtype=np.int64)
    npz = tmp_path / "w.npz"
    np.savez(npz, seq_ids=np.array([300, 100, 200, 999]), weights=np.array([3.0, 1.0, 0.0, 5.0]))
    assert _load_sequence_sampling_weights(npz, train_ids, train_groups, 5).tolist() == [0.25, 0.0, 0.75]
    npy = tmp_path / "w.npy"
    np.save(npy, np.array([1.0, 9.0, 1.0, 9.0, 2.0]))
    assert _load_sequence_sampling_weights(npy, train_ids, train_groups, 5).tolist() == [0.25, 0.25, 0.5]
    with pytest.raises(ValueError, match="no cubre"):
        np.savez(tmp_path / "bad.npz", seq_ids=np.array([100]), weights=np.array([1.0]))
        _load_sequence_sampling_weights(tmp_path / "bad.npz", train_ids, train_groups, 5)
    with pytest.raises(ValueError, match="un peso por row group"):
        _load_sequence_sampling_weights(npy, train_ids, train_groups, 6)
    np.save(tmp_path / "neg.npy", np.array([1.0, 1.0, -1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="no negativo"):
        _load_sequence_sampling_weights(tmp_path / "neg.npy", train_ids, train_groups, 5)


def test_train_ids_list_and_restriction(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps([30, 10]))
    assert _restrict_train_ids(np.array([10, 20, 30]), _load_id_list(path, "x")).tolist() == [10, 30]
    (tmp_path / "empty.json").write_text("[]")
    assert _restrict_train_ids(np.array([10, 20]), _load_id_list(tmp_path / "empty.json", "x")).tolist() == []
    with pytest.raises(ValueError, match="fuera del pool"):
        _restrict_train_ids(np.array([10, 20]), np.array([10, 40]))
    (tmp_path / "dup.json").write_text("[1, 1]")
    with pytest.raises(ValueError, match="duplicados"):
        _load_id_list(tmp_path / "dup.json", "x")


def test_like_train_mask_and_q_match_the_train_definition():
    rng = np.random.default_rng(0)
    q = rng.uniform(0.01, 0.9, size=(2, 8)).astype(np.float32)
    need = np.zeros((2, 8), dtype=bool)
    need[:, 3:] = True
    batch = {"need_pred": need, "q": q, "is_scored": np.zeros((2, 8), dtype=bool)}
    for loss_steps in ("all", "scored"):
        train_mask, train_weight = _stream_mask_and_weight(
            batch, source="train", mask_mode="need", q_mode="train", loss_steps=loss_steps, q_alpha=0.5, device=torch.device("cpu")
        )
        valid_mask, valid_weight = _stream_mask_and_weight(
            batch, source="valid", mask_mode="like_train", q_mode="path", loss_steps=loss_steps, q_alpha=0.5, device=torch.device("cpu")
        )
        assert torch.equal(train_mask, valid_mask)
        assert torch.equal(train_weight, valid_weight)
    # La máscara real (is_scored todo falso) no interviene con like_train.
    scored_mask, _ = _stream_mask_and_weight(
        batch, source="valid", mask_mode="scored", q_mode="none", loss_steps="all", q_alpha=0.5, device=torch.device("cpu")
    )
    assert not bool(scored_mask.any())


def _tiny_config(tmp_path: Path, train_extra: dict) -> Path:
    config = {
        "model": {"d_model": 8, "n_layers": 1, "dropout": 0.0, "n_heads": 1, "residual": False},
        "train": {
            "tbptt": 2000, "batch_size": 1, "num_workers": 0, "lr": 0.001, "weight_decay": 0.0001, "clip_grad": 1.0,
            "warmup_frac": 0.1, "loss": "wmse", "loss_steps": "all", "sequence_loss": "per_sequence_wmse", "epochs": 1,
            "seed": 45, "q_path": str(Q_TRAIN), "q_alpha": 0.5, "schedule": "onecycle", **train_extra,
        },
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _run(tmp_path: Path, config: Path, name: str, extra_args=()):
    out = tmp_path / name
    main([
        "--data", str(TRAIN), "--folds", str(ROOT / "configs/folds_wnn33.json"), "--fold", "0", "--val-limit", "1",
        "--config", str(config), "--out", str(out), "--device", "cpu", "--max-batches", "2", *extra_args,
    ])
    return json.loads((out / "metrics.json").read_text()), [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]


def _fold_pool():
    folds = json.loads((ROOT / "configs/folds_wnn33.json").read_text())
    return sorted(int(k) for k, v in folds["fold_of_seq"].items() if int(v) != 0)


@pytest.mark.skipif(not HAS_DATA, reason="requiere el pack WNN33 y q_train_full")
def test_valid_only_arm_with_qhat_end_to_end(tmp_path):
    (tmp_path / "empty.json").write_text("[]")
    split = json.loads((ROOT / "configs/valid_split_wnn33.json").read_text())
    q_valid = tmp_path / "q_valid.npy"
    memmap = np.lib.format.open_memmap(q_valid, mode="w+", dtype=np.float16, shape=(1873, 20_000))
    memmap[:] = np.float16(0.5)
    memmap.flush()
    del memmap
    config = _tiny_config(tmp_path, {
        "train_ids": str(tmp_path / "empty.json"),
        "extra_interleave": "uniform",
        "extra_oversample": 2,
        "extra_sources": [{
            "name": "valid_q", "source": "valid", "ids": split["A_cal"][:2], "mask": "like_train", "q": "path", "q_path": str(q_valid),
        }],
    })
    metrics, log = _run(tmp_path, config, "valid_only")
    assert metrics["train_ids"]["n_sequences"] == 0
    assert metrics["extra_interleave"] == "uniform" and metrics["extra_oversample"] == 2
    source = metrics["extra_sources"][0]
    assert source["q"] == "path" and source["mask"] == "like_train" and source["q_path"] == str(q_valid)
    assert source["oversample"] == 2 and source["n_sequences"] == 2
    assert log[0]["stream_batches"] == {"valid_q": 2}
    assert np.isfinite(log[0]["loss"])


@pytest.mark.skipif(not HAS_DATA, reason="requiere el pack WNN33 y q_train_full")
def test_train_subset_and_default_metadata_unchanged(tmp_path):
    ids = _fold_pool()[:3]
    (tmp_path / "ids.json").write_text(json.dumps(ids))
    split = json.loads((ROOT / "configs/valid_split_wnn33.json").read_text())
    config = _tiny_config(tmp_path, {
        "train_ids": str(tmp_path / "ids.json"),
        "extra_sources": [{"name": "valid_mask", "source": "valid", "ids": split["A_cal"][:1], "mask": "scored", "q": "none"}],
    })
    metrics, log = _run(tmp_path, config, "subset")
    assert metrics["train_ids"]["n_sequences"] == 3
    # Opciones nuevas no declaradas → sin claves nuevas: la metadata histórica queda igual.
    assert "extra_interleave" not in metrics and "extra_oversample" not in metrics and "sequence_sampling_weights" not in metrics
    assert set(metrics["extra_sources"][0]) == {
        "name", "source", "ids", "n_sequences", "batch_size", "mask", "q", "loss_coefficient", "teacher_path",
    }
    assert log[0]["stream_batches"] == {"train": 1, "valid_mask": 1}  # round-robin: train, valid


@pytest.mark.skipif(not HAS_DATA, reason="requiere el pack WNN33 y q_train_full")
def test_invalid_combinations_are_rejected(tmp_path):
    (tmp_path / "empty.json").write_text("[]")
    with pytest.raises(ValueError, match="requieren train.extra_sources"):
        _run(tmp_path, _tiny_config(tmp_path, {"extra_interleave": "uniform"}), "bad1")
    with pytest.raises(ValueError, match="vacío sólo se admite"):
        _run(tmp_path, _tiny_config(tmp_path, {"train_ids": str(tmp_path / "empty.json")}), "bad2")
    with pytest.raises(ValueError, match="extra_oversample"):
        _run(tmp_path, _tiny_config(tmp_path, {"extra_oversample": 0}), "bad3")
    split = json.loads((ROOT / "configs/valid_split_wnn33.json").read_text())
    with pytest.raises(ValueError, match="like_train requiere q=path"):
        _run(tmp_path, _tiny_config(tmp_path, {
            "extra_sources": [{"source": "valid", "ids": split["A_cal"][:1], "mask": "like_train", "q": "none"}],
        }), "bad4")
    with pytest.raises(ValueError, match="q=path requiere mask=like_train"):
        _run(tmp_path, _tiny_config(tmp_path, {
            "extra_sources": [{"source": "valid", "ids": split["A_cal"][:1], "mask": "scored", "q": "path", "q_path": str(Q_TRAIN)}],
        }), "bad5")


@pytest.mark.skipif(not HAS_DATA, reason="requiere el pack WNN33 y q_train_full")
def test_sequence_sampling_weights_end_to_end(tmp_path):
    ids = _fold_pool()[:4]
    (tmp_path / "ids.json").write_text(json.dumps(ids))
    np.savez(tmp_path / "w.npz", seq_ids=np.asarray(ids), weights=np.array([1.0, 0.0, 0.0, 3.0]))
    config = _tiny_config(tmp_path, {"train_ids": str(tmp_path / "ids.json"), "sequence_sampling_weights": str(tmp_path / "w.npz")})
    metrics, log = _run(tmp_path, config, "weighted")
    assert metrics["sequence_sampling_weights"]["path"] == str(tmp_path / "w.npz")
    assert metrics["sequence_sampling_weights"]["effective_sample_size"] == pytest.approx(1.0 / (0.25 ** 2 + 0.75 ** 2))
    assert log[0]["stream_batches"] == {"train": 2}
