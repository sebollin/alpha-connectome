#!/usr/bin/env python
"""Mide el baseline oficial de WNN33 sobre un subconjunto de valid.

Usa el `utils.py` y el `baseline/solution.py` del starter pack sin modificarlos:
mismo GlobalAccumulator, misma validación de secuencia, mismo bucle paso a paso.
Reporta t0, t1, WP global, filas seleccionadas, microsegundos por llamada y la
proyección para el test anunciado (1970 secuencias, 39,4 M llamadas).

Uso:
  python scripts/medir_baseline_wnn33.py --max-seq 20
  python scripts/medir_baseline_wnn33.py --max-seq 20 --solution submissions/x/solution.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/raw/wnn33/wnn_connectome_starterpack"


def load_solution(path: Path):
    spec = importlib.util.spec_from_file_location("solution_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod.PredictionModel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", default=str(PACK / "datasets/valid.parquet"))
    ap.add_argument("--solution", default=str(PACK / "baseline/solution.py"))
    ap.add_argument("--max-seq", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0, help="primer row group a usar")
    ap.add_argument("--json", default=None, help="ruta donde volcar el resultado")
    args = ap.parse_args()

    sys.path.insert(0, str(PACK))
    import utils  # el oficial del pack
    import pyarrow.parquet as pq

    Model = load_solution(Path(args.solution))
    t_init = time.perf_counter()
    model = Model()
    init_s = time.perf_counter() - t_init

    parquet = pq.ParquetFile(args.valid)
    n_groups = min(args.max_seq, parquet.num_row_groups - args.offset)
    acc = utils.GlobalAccumulator()
    calls = 0
    t_pred = 0.0
    t_total0 = time.perf_counter()
    per_seq_ms = []
    for g in range(args.offset, args.offset + n_groups):
        table = parquet.read_row_group(g, use_threads=False)
        seq, need = utils.validate_sequence(table)
        features = np.column_stack([table[c].to_numpy() for c in utils.FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([table[c].to_numpy() for c in utils.TARGET_COLUMNS]).astype(np.float32)
        predictions = np.full((utils.SEQUENCE_LENGTH, 2), np.nan, dtype=np.float32)
        t0 = time.perf_counter()
        for step in range(utils.SEQUENCE_LENGTH):
            point = utils.DataPoint(seq, step, bool(need[step]), features[step])
            value = model.predict(point)
            if need[step]:
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError("return two finite scores on every required row")
                predictions[step] = value
            elif value is not None:
                raise ValueError("return None during warm-up AFTER updating state")
        dt = time.perf_counter() - t0
        t_pred += dt
        calls += utils.SEQUENCE_LENGTH
        per_seq_ms.append(dt * 1e3)
        acc.add(targets, predictions, table["is_scored"].to_numpy().astype(bool) & need)
    t_total = time.perf_counter() - t_total0
    res = acc.result()
    us_call = t_pred / calls * 1e6
    out = {
        "solution": args.solution,
        "sequences": n_groups,
        "offset": args.offset,
        "weighted_pearson": res["weighted_pearson"],
        "wp": res["weighted_pearson"],
        "t0": res["t0"],
        "t1": res["t1"],
        "wp_t0": res["t0"],
        "wp_t1": res["t1"],
        "blocks_with_scored_rows": res["blocks_with_scored_rows"],
        "selected_rows": res["selected_rows"],
        "init_s": round(init_s, 3),
        "us_per_call": round(us_call, 2),
        "us_per_call_incl_io": round(t_total / calls * 1e6, 2),
        "ms_per_seq_median": round(float(np.median(per_seq_ms)), 1),
        "test_sequences": 1970,
        "test_calls": 1970 * utils.SEQUENCE_LENGTH,
        "test_budget_us_per_call": round(3_600 * 1e6 / (1970 * utils.SEQUENCE_LENGTH), 2),
        "min_test_full_1970": round(t_total / calls * 1970 * utils.SEQUENCE_LENGTH / 60, 1),
        "calls_in_60min_at_this_speed": int(3600 / (t_total / calls)),
    }
    print(json.dumps(out, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
