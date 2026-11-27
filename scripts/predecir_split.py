#!/usr/bin/env python
"""Predice con checkpoints entrenados sobre un subconjunto de valid (por ejemplo A_cal) y guarda ``<run>/<nombre>.npz``.

    python scripts/predecir_split.py --ids A_cal --out acal_pred runs/a runs/b ...

``--ids`` puede ser una clave de ``configs/valid_split_wnn33.json`` (A_cal, A_dev, B) o un JSON con una lista de seq_ix. Guarda ``pred``,
``y``, ``mask`` (máscara oficial ∧ need), ``seq_ids`` y ``wp`` (métrica histórica v1 por secuencia). B está sellada: el script se niega a
predecir B salvo con ``--confirmo-apertura-B``. Usa el mismo camino de forward por trozos que la validación oficial del entrenador.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alfa_connectome.data import RowGroupDataset, collate_row_groups, list_sequences  # noqa: E402
from alfa_connectome.models.gru import load_checkpoint  # noqa: E402
from alfa_connectome.train_wnn33 import _predict_dataset  # noqa: E402

PACK = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", default="acal_pred")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tbptt", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--confirmo-apertura-B", action="store_true")
    args = ap.parse_args(argv)
    if args.ids in {"A_cal", "A_dev", "B"}:
        if args.ids == "B" and not args.confirmo_apertura_B:
            raise SystemExit("B está sellada hasta el 25-sep; requiere --confirmo-apertura-B y decisión escrita")
        ids = np.asarray(json.loads((ROOT / "configs/valid_split_wnn33.json").read_text())[args.ids], dtype=np.int64)
    else:
        ids = np.asarray(json.loads(Path(args.ids).read_text()), dtype=np.int64)
    valid_path, mask_path = PACK / "valid.parquet", PACK / "valid_mask.parquet"
    all_ids = list_sequences(valid_path)
    positions = {int(s): i for i, s in enumerate(all_ids)}
    groups = np.asarray([positions[int(s)] for s in ids], dtype=np.int64)
    ds = RowGroupDataset(valid_path, groups, mask_path=mask_path, seed=0, shuffle=False)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=2, pin_memory=False, collate_fn=collate_row_groups)
    device = torch.device(args.device)
    for run in args.runs:
        run = Path(run)
        model = load_checkpoint(run / "model.pt").to(device).eval()
        with torch.no_grad():
            P, Y, M, S, wp = _predict_dataset(model, loader, device, args.tbptt, use_official_mask=True)
        from alfa_connectome.metric import wp_by_sequence
        np.savez(run / f"{args.out}.npz", pred=P.astype(np.float32), y=Y.astype(np.float32), mask=M.astype(bool), seq_ids=S.astype(np.int64),
                 wp=wp_by_sequence(P, Y, M))
        print(f"{run.name}: {len(S)} secuencias, WP v1 {wp:.4f} → {run / (args.out + '.npz')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
