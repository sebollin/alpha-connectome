import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def make_synthetic_df(n_seq=6, seq_len=60, n_feat=4, warmup=10, seed=0):
    """Parquet sintético con la misma estructura que WNN1: need_prediction True en warmup..seq_len-2."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_seq):
        level = rng.normal(0, 0.5, n_feat)
        x = level + rng.normal(0, 1, (seq_len, n_feat))
        # algo de estructura AR(1) leve
        for t in range(1, seq_len):
            x[t] = 0.3 * x[t - 1] + 0.7 * x[t]
        for t in range(seq_len):
            rows.append([s, t, int(warmup <= t <= seq_len - 2), *x[t]])  # int64 como en el parquet real de WNN1
    cols = ["seq_ix", "step_in_seq", "need_prediction"] + [str(i) for i in range(n_feat)]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def synthetic_parquet(tmp_path):
    df = make_synthetic_df()
    p = tmp_path / "train.parquet"
    df.to_parquet(p, index=False)
    return p
