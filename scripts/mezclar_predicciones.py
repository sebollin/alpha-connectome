#!/usr/bin/env python
"""Promedia predicciones oficiales de varias corridas (A_dev) y calcula la métrica global (y la v1 por secuencia) de la mezcla.

    python scripts/mezclar_predicciones.py runs/a runs/b [--weights 0.5 0.5] --out mezcla.npz

Cada entrada es un ``official_pred.npz`` (o su directorio) con ``pred (S,20000,2)``, ``seq_ids`` y ``mask``. Los targets
salen de ``data/processed/wnn33/A_dev_targets.npz``. La salida tiene el mismo formato (``pred``, ``seq_ids``, ``mask``,
``wp``) para poder pasarla a ``scripts/comparar_pareado.py``. La mezcla se hace en float32, igual que el promedio del grafo
ONNX de ``scripts/ensamblar_onnx.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alfa_connectome.metric import aggregate_wp, global_wp, wp_by_sequence  # noqa: E402

TARGETS = ROOT / "data/processed/wnn33/A_dev_targets.npz"


def _npz_path(value: str) -> Path:
    path = Path(value)
    return path / "official_pred.npz" if path.is_dir() else path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="official_pred.npz o directorios de corrida")
    parser.add_argument("--weights", nargs="*", type=float, default=None, help="pesos (por defecto, promedio simple)")
    parser.add_argument("--targets", default=str(TARGETS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    weights = args.weights or [1.0] * len(args.runs)
    if len(weights) != len(args.runs):
        raise SystemExit("--weights debe tener un peso por corrida")
    weights = np.asarray(weights, dtype=np.float64) / float(np.sum(weights))

    with np.load(args.targets, allow_pickle=False) as data:
        target_ids = np.asarray(data["seq_ids"], dtype=np.int64)
        y = np.asarray(data["y"], dtype=np.float32)
        target_mask = np.asarray(data["mask"], dtype=bool)
    order = {int(s): i for i, s in enumerate(target_ids)}

    blend = np.zeros_like(y)
    mask = None
    for path, weight in zip(args.runs, weights):
        with np.load(_npz_path(path), allow_pickle=False) as data:
            pred = np.asarray(data["pred"], dtype=np.float32)
            ids = np.asarray(data["seq_ids"], dtype=np.int64)
            run_mask = np.asarray(data["mask"], dtype=bool)
        if pred.shape != y.shape or set(ids.tolist()) != set(order):
            raise SystemExit(f"{path}: forma {pred.shape} o secuencias no coinciden con los targets")
        idx = np.asarray([order[int(s)] for s in ids])
        aligned = np.empty_like(pred)
        aligned[idx] = pred
        aligned_mask = np.empty_like(run_mask)
        aligned_mask[idx] = run_mask
        if mask is None:
            mask = aligned_mask
        elif not np.array_equal(mask, aligned_mask):
            raise SystemExit(f"{path}: la máscara difiere de la primera corrida")
        blend += (weight * aligned).astype(np.float32)
        wp_member = wp_by_sequence(aligned, y, target_mask)
        print(f"{path}: global WP {global_wp(aligned, y, target_mask)['weighted_pearson']:.4f} · v1 {aggregate_wp(wp_member):.4f} (peso {weight:.3f})")
    if not np.array_equal(mask, target_mask):
        raise SystemExit("la máscara de las corridas difiere de la de los targets")
    wp = wp_by_sequence(blend, y, target_mask)
    g = global_wp(blend, y, target_mask)
    print(f"mezcla de {len(args.runs)}: global WP {g['weighted_pearson']:.4f} (t0 {g['t0']:.4f} · t1 {g['t1']:.4f}) · v1 {aggregate_wp(wp):.4f} sobre {int(np.isfinite(wp).sum())} secuencias")
    np.savez(args.out, pred=blend, seq_ids=target_ids, mask=target_mask, wp=wp, global_wp=g["weighted_pearson"], weights=weights, members=np.asarray([str(r) for r in args.runs]))
    print(f"escrito {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
