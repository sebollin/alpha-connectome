"""(Copia del constructor 45.) Filas del corrector en TODO valid (máscara oficial ∧ paso ≥ 99), en orden [A_cal | B | A_dev] como el constructor 42.

Escribe en ``cache/rows/``: ``Xf.npy`` (N, 449) float32 = x, x[t−8], x[t−64], x[t−256], t/20000 (``corrector.x_features``) y
``meta.npz`` con Y (N, 2), seq (índice de secuencia en el orden), groups (row group), rows (paso), split (0 A_cal, 1 B, 2 A_dev).
Lee valid por row group (una secuencia por vez).
    python preparar_filas.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from alfa_connectome.corrector import x_features  # noqa: E402

PACK = ROOT / "data/raw/wnn33/wnn_connectome_starterpack"
sys.path.insert(0, str(PACK))
from utils import FEATURE_COLUMNS, TARGET_COLUMNS  # noqa: E402

OUT = HERE / "cache/rows"
SPLITS = ("A_cal", "B", "A_dev")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "configs/valid_split_wnn33.json").read_text())
    vpf = pq.ParquetFile(PACK / "datasets/valid.parquet")
    mpf = pq.ParquetFile(PACK / "datasets/valid_mask.parquet")
    group_of = {}
    for g in range(vpf.num_row_groups):
        group_of[int(mpf.read_row_group(g, columns=["seq_ix"])["seq_ix"][0].as_py())] = g
    order = [(k, int(s), group_of[int(s)]) for k, name in enumerate(SPLITS) for s in split[name]]
    masks = []
    for _, seq, g in order:
        mt = mpf.read_row_group(g, columns=["seq_ix", "is_scored"], use_threads=False)
        assert int(mt["seq_ix"][0].as_py()) == seq
        masks.append(np.flatnonzero(mt["is_scored"].to_numpy().astype(bool) & (np.arange(20000) >= 99)))
    n = sum(len(m) for m in masks)
    Xf = np.lib.format.open_memmap(OUT / "Xf.npy", mode="w+", dtype=np.float32, shape=(n, 449))
    Y = np.empty((n, 2), np.float32)
    seq_idx = np.empty(n, np.int32)
    groups = np.empty(n, np.int32)
    rows = np.empty(n, np.int32)
    split_of = np.empty(n, np.int8)
    off, t0 = 0, time.perf_counter()
    for i, ((k, seq, g), m) in enumerate(zip(order, masks)):
        tab = vpf.read_row_group(g, columns=["seq_ix", *FEATURE_COLUMNS, *TARGET_COLUMNS], use_threads=False)
        assert int(tab["seq_ix"][0].as_py()) == seq
        X = np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        yy = np.column_stack([tab[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        c = len(m)
        Xf[off:off + c] = x_features(X, m)
        Y[off:off + c] = yy[m]
        seq_idx[off:off + c] = i
        groups[off:off + c] = g
        rows[off:off + c] = m
        split_of[off:off + c] = k
        off += c
        if i % 200 == 0:
            print(f"{i}/{len(order)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    Xf.flush()
    np.savez(OUT / "meta.npz", Y=Y, seq=seq_idx, groups=groups, rows=rows, split=split_of,
             order=np.asarray([(k, s, g) for k, s, g in order], np.int64))
    print(f"filas {n}: " + ", ".join(f"{name} {(split_of == k).sum()}" for k, name in enumerate(SPLITS)) + f" ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
