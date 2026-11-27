"""Estima estadísticas fijas de las 112 entradas WNN33 sin cargar train completo.

Por defecto lee los row groups 0, 400, 800, ... del parquet de train. La media y el desvío usan todas las filas
de esos grupos; mediana y MAD usan una fila de cada ``--median-stride``. Las constantes se escriben en JSON para
ser congeladas dentro de los modelos y no se recalculan durante entrenamiento o inferencia.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from alfa_connectome.data import WNN33_FEATURE_COLUMNS


def estimate(data_path: str | Path, *, step: int = 400, start: int = 0, median_stride: int = 10,
             max_row_groups: int | None = None) -> dict:
    """Recorre una selección fija de row groups y devuelve el payload serializable de estadísticas."""
    if step <= 0:
        raise ValueError("step debe ser positivo")
    if start < 0:
        raise ValueError("start no puede ser negativo")
    if median_stride <= 0:
        raise ValueError("median_stride debe ser positivo")
    if max_row_groups is not None and max_row_groups <= 0:
        raise ValueError("max_row_groups debe ser positivo")

    parquet = pq.ParquetFile(data_path)
    groups = list(range(start, parquet.num_row_groups, step))
    if max_row_groups is not None:
        groups = groups[:max_row_groups]
    if not groups:
        raise ValueError("la selección no contiene row groups")

    n_features = len(WNN33_FEATURE_COLUMNS)
    total_rows = 0
    total_sum = np.zeros(n_features, dtype=np.float64)
    total_sumsq = np.zeros(n_features, dtype=np.float64)
    samples = []
    for group in groups:
        table = parquet.read_row_group(group, columns=WNN33_FEATURE_COLUMNS, use_threads=False)
        values = np.column_stack([table[column].to_numpy(zero_copy_only=False) for column in WNN33_FEATURE_COLUMNS])
        if values.ndim != 2 or values.shape[1] != n_features:
            raise ValueError(f"row group {group}: se esperaban {n_features} features")
        if not np.isfinite(values).all():
            raise ValueError(f"row group {group}: hay valores no finitos")
        values = values.astype(np.float64, copy=False)
        total_rows += int(values.shape[0])
        total_sum += values.sum(axis=0, dtype=np.float64)
        total_sumsq += np.square(values, dtype=np.float64).sum(axis=0, dtype=np.float64)
        samples.append(values[::median_stride])

    mean = total_sum / float(total_rows)
    variance = np.maximum(total_sumsq / float(total_rows) - np.square(mean), 0.0)
    sample = np.concatenate(samples, axis=0)
    median = np.median(sample, axis=0)
    mad = np.median(np.abs(sample - median), axis=0)
    return {
        "columns": list(WNN33_FEATURE_COLUMNS),
        "mean": mean.tolist(),
        "std": np.sqrt(variance).tolist(),
        "median": median.tolist(),
        "mad": mad.tolist(),
        "n_row_groups": len(groups),
        "n_rows": total_rows,
        "n_stat_rows": int(sample.shape[0]),
        "median_mad_row_stride": median_stride,
        "row_group_indices": groups,
        "data_sha_or_path": str(data_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet")
    parser.add_argument("--out", default="configs/input_stats_wnn33.json")
    parser.add_argument("--step", type=int, default=400, help="paso entre row groups; por defecto 400")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--median-stride", type=int, default=10, help="toma una fila de cada N para mediana/MAD")
    parser.add_argument("--max-row-groups", type=int, default=None)
    args = parser.parse_args(argv)
    payload = estimate(
        args.data,
        step=args.step,
        start=args.start,
        median_stride=args.median_stride,
        max_row_groups=args.max_row_groups,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: payload[key] for key in ("n_row_groups", "n_rows", "n_stat_rows", "data_sha_or_path")}))
    return payload


if __name__ == "__main__":
    main()
