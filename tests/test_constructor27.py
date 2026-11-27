import json
from pathlib import Path

import numpy as np
import pytest
import torch

from alfa_connectome.train_wnn33 import (
    _MixedBatchLoader,
    _assert_teacher_seq_ids_aligned,
    _sealed_valid_ids,
    _stream_mask_and_weight,
)


ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "configs/valid_split_wnn33.json"


def test_default_config_does_not_enable_new_mixed_stream():
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/gru_wnn33.yaml").read_text())
    assert "extra_sources" not in cfg["train"]
    assert "adapt" not in cfg["train"]


def test_real_mask_is_applied_and_q_is_not_applied_to_valid():
    batch = {
        "need_pred": np.array([[False, True, True, False]]),
        "is_scored": np.array([[False, False, True, True]]),
        "q": np.array([[9.0, 9.0, 0.1, 0.1]], dtype=np.float32),
    }
    mask, row_weight = _stream_mask_and_weight(
        batch,
        source="valid",
        mask_mode="scored",
        q_mode="none",
        loss_steps="all",
        q_alpha=0.5,
        device=torch.device("cpu"),
    )
    assert mask.tolist() == [[False, False, True, False]]
    assert row_weight is None


def test_sealed_ids_have_expected_sizes_and_reject_b():
    assert len(_sealed_valid_ids(SPLIT, "A_cal")) == 300
    assert len(_sealed_valid_ids(SPLIT, "A_calAdev")) == 936
    with pytest.raises(ValueError, match="B está sellada"):
        _sealed_valid_ids(SPLIT, "B")
    with pytest.raises(ValueError, match="B está sellada"):
        _sealed_valid_ids(SPLIT, [json.loads(SPLIT.read_text())["B"][0]])


def test_teacher_valid_is_aligned_by_seq_ix():
    expected = np.array([11, 22, 33], dtype=np.int64)
    _assert_teacher_seq_ids_aligned([11, 22], expected)
    with pytest.raises(ValueError, match="desalineado"):
        _assert_teacher_seq_ids_aligned([22, 11], expected)


class _Dataset:
    def __init__(self):
        self.epochs = []

    def set_epoch(self, value):
        self.epochs.append(value)


def test_mixed_loader_interleaves_sources_and_counts_all_batches():
    a, b = _Dataset(), _Dataset()
    streams = [
        {"dataset": a, "loader": [{"source": "train"}] * 2},
        {"dataset": b, "loader": [{"source": "valid"}] * 1},
    ]
    loader = _MixedBatchLoader(streams, seed=27)
    values = [(batch["source"], stream["dataset"]) for batch, stream in loader]
    assert [value[0] for value in values] == ["train", "valid", "train"]
    assert len(loader) == 3
    loader.set_epoch(1)
    assert a.epochs and b.epochs
