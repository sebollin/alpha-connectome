#!/usr/bin/env python
"""Predicción OOF del maestro sobre train: cada secuencia la predice(n) el/los modelo(s) del fold que NO la vio.

    python scripts/predecir_maestro_oof.py --folds configs/folds_wnn33.json \
        --miembro runs/oof_gru256_e4of6_f{k} [--miembro runs/oof_tcn256_ep6_f{k}] \
        [--pesos 0.6 0.4] --out data/processed/wnn33/teacher_oof_gru.f16 [--permutar]

``{k}`` se sustituye por el fold de cada secuencia (0..n_folds−1). Con varios ``--miembro`` se combinan con ``--pesos`` (normalizados; iguales por omisión). Salida: memmap float16
``(n_row_groups, 20000, 2)`` indexado por row group (el formato que consume ``train.distill_alpha`` + ``teacher_path``) y JSON lateral con procedencia
(sha256 de cada checkpoint, folds, secuencias por fold). ``--permutar`` escribe además una copia con las secuencias barajadas (control nulo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alfa_connectome.data import load_row_groups  # noqa: E402
from alfa_connectome.models.gru import load_checkpoint  # noqa: E402
from alfa_connectome.train_wnn33 import _forward_chunks  # noqa: E402

SEQ, TBPTT = 20_000, 2000
DEFAULT_DATA = str(ROOT / "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet")


def _normalise_weights(weights, n_members: int) -> list[float]:
    """Valida una proporción por miembro y la normaliza a suma uno."""
    if weights is None:
        values = np.ones(int(n_members), dtype=np.float64)
    else:
        if len(weights) != int(n_members):
            raise ValueError(f"--pesos requiere exactamente {n_members} valores, recibió {len(weights)}")
        values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or len(values) != int(n_members) or not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("--pesos debe contener valores finitos no negativos, uno por --miembro")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("--pesos debe tener suma positiva")
    return (values / total).tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default=str(ROOT / "configs/folds_wnn33.json"))
    ap.add_argument("--miembro", action="append", required=True, help="patrón de run con {k} por fold; repetible")
    ap.add_argument("--pesos", nargs="+", type=float, default=None, help="un peso por --miembro; se normalizan")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--permutar", action="store_true")
    a = ap.parse_args()
    weights = _normalise_weights(a.pesos, len(a.miembro))
    device = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    folds = json.loads(Path(a.folds).read_text())
    fold_of_seq = {int(k): int(v) for k, v in folds["fold_of_seq"].items()}
    rg_of_seq = {int(k): int(v) for k, v in folds["row_group_of_seq"].items()}
    n_folds = int(folds["n_folds"])
    fold_of_rg = {rg: fold_of_seq[seq] for seq, rg in rg_of_seq.items()}
    pf = pq.ParquetFile(a.data)
    n_groups = pf.num_row_groups
    processed = n_groups if a.limit <= 0 else min(a.limit, n_groups)
    if len(fold_of_rg) != n_groups:
        raise SystemExit(f"folds ({len(fold_of_rg)}) no cubren los {n_groups} row groups")
    models, sha = {}, {}
    for k in range(n_folds):
        models[k] = []
        for pat in a.miembro:
            p = Path(pat.format(k=k)) / "model.pt"
            models[k].append(load_checkpoint(p).to(device).eval())
            sha[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    teacher = np.memmap(out, mode="w+", dtype=np.float16, shape=(processed, SEQ, 2))
    done = 0
    with torch.no_grad():
        for k in range(n_folds):
            groups_k = [rg for rg in range(processed) if fold_of_rg[rg] == k]
            for start in range(0, len(groups_k), a.batch):
                groups = groups_k[start : start + a.batch]
                data = load_row_groups(a.data, groups)
                x = torch.from_numpy(np.ascontiguousarray(data.X, dtype=np.float32)).to(device)
                acc = None
                for member_weight, m in zip(weights, models[k]):
                    y = _forward_chunks(m, x, None, TBPTT, detach=False, return_aux=False)[0]
                    weighted = y * float(member_weight)
                    acc = weighted if acc is None else acc + weighted
                vals = acc.float().cpu().numpy()
                if not np.isfinite(vals).all():
                    raise SystemExit(f"predicción no finita en los row groups {groups}")
                teacher[groups] = vals.astype(np.float16)
                done += len(groups)
                if (done // a.batch) % 50 == 0 or done == processed:
                    print(f"teacher OOF: {done}/{processed} row groups (fold {k})", flush=True)
    teacher.flush()
    meta = {"kind": "wnn33_causal_teacher_oof", "data_path": str(a.data), "shape": [processed, SEQ, 2], "dtype": "float16",
            "processed_row_groups": processed, "source_row_groups": n_groups, "complete": processed == n_groups, "folds": str(a.folds),
            "n_folds": n_folds, "member_patterns": a.miembro, "member_sha256": sha,
            "weights": weights, "member_weights": weights,
            "row_groups_per_fold": {k: int(sum(1 for rg in range(processed) if fold_of_rg[rg] == k)) for k in range(n_folds)},
            "device": str(device), "method": "forward por trozos (tbptt 2000) con el/los modelo(s) del fold que no vio la secuencia; promedio ponderado de miembros"}
    out.with_name(out.name + ".json").write_text(json.dumps(meta, indent=2))
    if a.permutar:
        rng = np.random.default_rng(20260917)
        perm = rng.permutation(processed)
        pout = out.with_name(out.stem + "_permutado" + out.suffix)
        permuted = np.memmap(pout, mode="w+", dtype=np.float16, shape=(processed, SEQ, 2))
        for i in range(0, processed, 64):
            permuted[i : i + 64] = teacher[perm[i : i + 64]]
        permuted.flush()
        pout.with_name(pout.name + ".json").write_text(json.dumps({**meta, "control": "secuencias permutadas (semilla 20260917)", "source": str(out)}, indent=2))
        print(f"control permutado escrito en {pout}")
    del teacher
    print(json.dumps({k: v for k, v in meta.items() if k != "member_sha256"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
