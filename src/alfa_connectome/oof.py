"""Informe OOF: la métrica de desarrollo que imita al scorer oficial, con las verificaciones del protocolo.

El oficial calcula un R² por feature sobre TODAS las filas concatenadas. Promediar R² de folds no es lo mismo (cada
fold tiene su propio denominador): con EWMA en WNN1 la diferencia fue 0,0018. Acá se calcula el R² sobre todas las
filas OOF de desarrollo concatenadas, se reporta cada fold como diagnóstico, y para comparar dos sistemas se usa el Δ
pareado por secuencia con bootstrap por secuencia.

Verificaciones (ronda 2 de refutación, 2026-09-10): el orden de features de cada ``oof.npz`` debe ser el del parquet;
con ``--folds`` se exige cobertura exacta del desarrollo (ni secuencias faltantes ni del holdout), que el fold declarado
coincida con el sello, y que ningún ``train_seq_ids`` contenga el holdout ni su propia validación. La SST se calcula
alrededor de un centro global para evitar la cancelación catastrófica de ``sum2 − sum²/n`` con medias grandes.

    python -m alfa_connectome.oof --data <parquet> --folds configs/folds.json --runs runs/dev_f0 runs/dev_f1 runs/dev_f2 runs/dev_f3
    python -m alfa_connectome.oof --data <parquet> --folds ... --runs runs/B_f* --ref runs/A_f*   # Δ(B − A) con IC 95 %
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import HOLDOUT, SequenceData, load_folds, load_sequences, training_arrays


def load_oof(run_dirs) -> tuple[dict, list[dict]]:
    """Devuelve ({seq_id: (pred, mask, fold)}, [meta por corrida]) y falla si una secuencia aparece dos veces."""
    out, metas = {}, []
    for d in run_dirs:
        z = np.load(Path(d) / "oof.npz", allow_pickle=False)
        meta = {
            "run": str(d),
            "fold": int(z["fold"]),
            "feature_names": [str(f) for f in z["feature_names"]],
            "train_seq_ids": [int(s) for s in z["train_seq_ids"]] if "train_seq_ids" in z.files else None,
            "seq_ids": [int(s) for s in z["seq_ids"]],
        }
        metas.append(meta)
        for i, s in enumerate(z["seq_ids"]):
            if int(s) in out:
                raise ValueError(f"la secuencia {int(s)} aparece en dos corridas: OOF inválida")
            out[int(s)] = (z["pred"][i], z["mask"][i], int(z["fold"]))
    return out, metas


def validate_oof(data: SequenceData, oof: dict, metas: list[dict], folds: dict | None) -> None:
    """Lanza si las OOF no son comparables con el scorer oficial o violan el sello de folds."""
    for m in metas:
        if m["feature_names"] != list(data.feature_names):
            raise ValueError(f"{m['run']}: orden de features {m['feature_names'][:4]}… distinto del parquet {list(data.feature_names)[:4]}…: el R² sería basura silenciosa")
    if folds is None:
        return
    fmap = folds["fold_of_seq"]
    ids = [int(s) for s in data.seq_ids]
    dev = {s for s in ids if fmap.get(s, HOLDOUT) != HOLDOUT}
    hold = {s for s in ids if fmap.get(s, HOLDOUT) == HOLDOUT}
    got = set(oof)
    if got & hold:
        raise ValueError(f"{len(got & hold)} secuencias del holdout externo dentro de la OOF (por ejemplo {sorted(got & hold)[:5]}): el headline mentiría")
    if got != dev:
        missing, extra = sorted(dev - got), sorted(got - dev)
        raise ValueError(f"cobertura OOF incompleta: faltan {len(missing)} secuencias de desarrollo {missing[:5]}…; sobran {len(extra)} {extra[:5]}…")
    for m in metas:
        for s in m["seq_ids"]:
            if fmap[s] != m["fold"]:
                raise ValueError(f"{m['run']}: la secuencia {s} está en el fold {fmap[s]} del sello pero la corrida dice fold {m['fold']}")
        if m["train_seq_ids"] is not None:
            tr = set(m["train_seq_ids"])
            if tr & hold:
                raise ValueError(f"{m['run']}: entrenó con {len(tr & hold)} secuencias del holdout externo")
            if tr & set(m["seq_ids"]):
                raise ValueError(f"{m['run']}: entrenó con secuencias de su propia validación")


def sequence_stats(data: SequenceData, oof: dict) -> dict:
    """Por secuencia: SSE (K,), sumas del target centradas en un centro global (K,) y n filas puntuadas."""
    pos = {int(s): i for i, s in enumerate(data.seq_ids)}
    _, Y, M = training_arrays(data)
    # centro global de los targets puntuados de estas secuencias: hace estable la SST (sum2 − sum²/n) con medias grandes
    tot, n = 0.0, 0
    for s, (_, mask, _) in oof.items():
        y = Y[pos[s]][mask.astype(bool)].astype(np.float64)
        tot = tot + y.sum(0); n += len(y)
    center = tot / max(n, 1)
    stats = {}
    for s, (pred, mask, fold) in oof.items():
        i = pos[s]
        m = mask.astype(bool)
        if not np.array_equal(m, M[i]):
            raise ValueError(f"la máscara OOF de la secuencia {s} no coincide con la del parquet")
        y = Y[i][m].astype(np.float64) - center
        p = pred[m].astype(np.float64) - center
        stats[s] = {"sse": ((y - p) ** 2).sum(0), "sum": y.sum(0), "sum2": (y ** 2).sum(0), "n": len(y), "fold": fold}
    return stats


def _agg(stats: dict, seqs, counts=None) -> np.ndarray:
    counts = [1] * len(seqs) if counts is None else counts
    sse = sum(stats[s]["sse"] * c for s, c in zip(seqs, counts))
    tot = sum(stats[s]["sum"] * c for s, c in zip(seqs, counts))
    tot2 = sum(stats[s]["sum2"] * c for s, c in zip(seqs, counts))
    n = sum(stats[s]["n"] * c for s, c in zip(seqs, counts))
    return 1.0 - sse / (tot2 - tot ** 2 / n)


def r2_concat(stats: dict, seqs=None) -> np.ndarray:
    """R² por feature sobre las filas concatenadas de las secuencias dadas (todas por defecto)."""
    return _agg(stats, list(stats) if seqs is None else list(seqs))


def paired_delta(stats_b: dict, stats_a: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Δ = R²(B) − R²(A) sobre las mismas secuencias, con IC 95 % por bootstrap de secuencias (denominador recalculado)."""
    seqs = sorted(set(stats_b) & set(stats_a))
    if len(seqs) != len(stats_b) or len(seqs) != len(stats_a):
        raise ValueError("los dos sistemas no cubren las mismas secuencias OOF")
    delta = float((r2_concat(stats_b, seqs) - r2_concat(stats_a, seqs)).mean())
    rng = np.random.default_rng(seed)
    arr = np.array(seqs)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        uniq, cnt = np.unique(arr[rng.integers(0, len(arr), len(arr))], return_counts=True)
        boots[b] = float((_agg(stats_b, uniq, cnt) - _agg(stats_a, uniq, cnt)).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": delta, "ci95": (float(lo), float(hi)), "n_seq": len(seqs), "n_boot": n_boot}


def report(data: SequenceData, runs, ref=None, folds: dict | None = None, n_boot: int = 2000) -> dict:
    oof, metas = load_oof(runs)
    validate_oof(data, oof, metas, folds)
    stats = sequence_stats(data, oof)
    fold_ids = sorted({v["fold"] for v in stats.values()})
    lines = ["| fold | secuencias | R² concatenado del fold |", "|---|---|---|"]
    per_fold = []
    for f in fold_ids:
        seqs = [s for s, v in stats.items() if v["fold"] == f]
        r = float(r2_concat(stats, seqs).mean()); per_fold.append(r)
        lines.append(f"| {f} | {len(seqs)} | {r:.4f} |")
    concat = float(r2_concat(stats).mean())
    lines.append(f"| **media de folds** | | {np.mean(per_fold):.4f} |")
    lines.append(f"| **R² OOF concatenado (headline)** | {len(stats)} | **{concat:.4f}** |")
    out = {"concat": concat, "per_fold": per_fold, "n_seq": len(stats), "sello_verificado": folds is not None}
    if ref:
        oof_ref, metas_ref = load_oof(ref)
        validate_oof(data, oof_ref, metas_ref, folds)
        d = paired_delta(stats, sequence_stats(data, oof_ref), n_boot=n_boot)
        out["delta"] = d
        lines.append(f"\nΔ pareado (runs − ref) = **{d['delta']:+.5f}**, IC 95 % bootstrap por secuencia [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] sobre {d['n_seq']} secuencias")
    if folds is None:
        lines.append("\nADVERTENCIA: sin --folds no se verifica el sello (cobertura, holdout, train ids); este número no es el headline oficial del proyecto.")
    print("\n".join(lines))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="R² OOF concatenado, por fold y Δ pareado con bootstrap por secuencia")
    p.add_argument("--data", required=True)
    p.add_argument("--folds", required=True, help="sello de folds: se verifica cobertura, holdout y procedencia de cada corrida")
    p.add_argument("--runs", nargs="+", required=True, help="carpetas de corridas con oof.npz (una por fold)")
    p.add_argument("--ref", nargs="*", default=None, help="corridas de referencia para el Δ pareado")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args(argv)
    report(load_sequences(a.data, dtype=np.float64), a.runs, a.ref or None, load_folds(a.folds), a.n_boot)


if __name__ == "__main__":
    main()
