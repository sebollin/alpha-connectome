#!/usr/bin/env python
"""Rescorea corridas guardadas (``runs/*/official_pred.npz``, A_dev) con la métrica nueva: Pearson ponderada GLOBAL.

    python scripts/rescorear_global.py                       # tabla de todas las corridas (caché de momentos por corrida)
    python scripts/rescorear_global.py --pareado runs/a runs/b   # bootstrap pareado por secuencia de la diferencia global

Métrica (METRIC.md del pack del 2026-09-15): clip de y y p a ±2, pesos |y|, una correlación ponderada por target sobre TODAS las filas
seleccionadas del dataset, promedio de los dos targets. Se calcula (a) sobre la máscara oficial de valid y (b) sobre todas las filas
con ``need_prediction`` (paso ≥ 99), como recomienda la FAQ nueva. Se guarda por secuencia la estadística suficiente (sumas
ponderadas) para hacer bootstrap por secuencia de la métrica global. Contrasta con ``utils.weighted_pearson`` del pack.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data/raw/wnn33/wnn_connectome_starterpack"
TARGETS = ROOT / "data/processed/wnn33/A_dev_targets.npz"
CACHE = ROOT / "data/processed/wnn33/rescoreo_global"
CLIP = 2.0
WARMUP = 99


def sufficient_stats(pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Por secuencia y target: [W, Σwy, Σwp, Σwy², Σwp², Σwyp] sobre las filas de ``mask``. Forma (S, 2, 6), float64."""
    S = pred.shape[0]
    out = np.zeros((S, 2, 6), dtype=np.float64)
    for s in range(S):
        m = mask[s]
        if not m.any():
            continue
        yy = np.clip(y[s][m].astype(np.float64), -CLIP, CLIP)
        pp = np.clip(pred[s][m].astype(np.float64), -CLIP, CLIP)
        w = np.abs(yy)
        out[s, :, 0] = w.sum(0)
        out[s, :, 1] = (w * yy).sum(0)
        out[s, :, 2] = (w * pp).sum(0)
        out[s, :, 3] = (w * yy * yy).sum(0)
        out[s, :, 4] = (w * pp * pp).sum(0)
        out[s, :, 5] = (w * yy * pp).sum(0)
    return out


def global_wp_from_stats(stats: np.ndarray) -> tuple[float, float, float]:
    """Suma las estadísticas de las secuencias (o de un remuestreo) y devuelve (t0, t1, media)."""
    t = stats.sum(axis=0) if stats.ndim == 3 else stats
    out = []
    for k in range(2):
        W, sy, sp, syy, spp, syp = t[k]
        if W < 1e-8:
            out.append(0.0)
            continue
        my, mp = sy / W, sp / W
        vy = syy / W - my * my
        vp = spp / W - mp * mp
        cov = syp / W - my * mp
        sdy, sdp = np.sqrt(max(vy, 0.0)), np.sqrt(max(vp, 0.0))
        out.append(0.0 if sdy <= 1e-8 or sdp <= 1e-8 else float(np.clip(cov / (sdy * sdp), -1.0, 1.0)))
    return out[0], out[1], float(np.mean(out))


def load_targets():
    with np.load(TARGETS, allow_pickle=False) as d:
        return np.asarray(d["seq_ids"], dtype=np.int64), np.asarray(d["y"], dtype=np.float32), np.asarray(d["mask"], dtype=bool)


def stats_for_run(run: Path, ids, y, mask, verify: bool = False) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    npz = run / "official_pred.npz"
    cache = CACHE / (run.name + ".npz")
    if cache.exists() and cache.stat().st_mtime >= npz.stat().st_mtime:
        with np.load(cache, allow_pickle=False) as c:
            return {k: c[k] for k in c.files}
    with np.load(npz, allow_pickle=False) as d:
        pred = np.asarray(d["pred"], dtype=np.float32)
        run_ids = np.asarray(d["seq_ids"], dtype=np.int64)
        wp_seq = np.asarray(d["wp"], dtype=np.float64) if "wp" in d.files else np.full(len(run_ids), np.nan)
    order = {int(s): i for i, s in enumerate(ids)}
    idx = np.asarray([order[int(s)] for s in run_ids])
    aligned = np.empty_like(pred)
    aligned[idx] = pred
    wp_aligned = np.empty_like(wp_seq)
    wp_aligned[idx] = wp_seq
    all_rows = np.zeros_like(mask)
    all_rows[:, WARMUP:] = True
    stats_mask = sufficient_stats(aligned, y, mask)
    stats_all = sufficient_stats(aligned, y, all_rows)
    if verify:
        sys.path.insert(0, str(PACK))
        from utils import weighted_pearson  # noqa: E402

        ref = np.mean([weighted_pearson(y[:, :, k][mask], aligned[:, :, k][mask]) for k in range(2)])
        mine = global_wp_from_stats(stats_mask)[2]
        assert abs(ref - mine) < 1e-9, (ref, mine)
        print(f"verificación contra utils.weighted_pearson del pack: {ref:.10f} vs {mine:.10f} OK")
    result = {"stats_mask": stats_mask, "stats_all": stats_all, "wp_seq": wp_aligned}
    np.savez(cache, **result)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="directorio con corridas")
    ap.add_argument("--pareado", nargs=2, metavar=("A", "B"), help="bootstrap pareado por secuencia de A − B (métrica global, máscara oficial)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", default=None, help="markdown de salida para la tabla")
    args = ap.parse_args(argv)
    ids, y, mask = load_targets()

    if args.pareado:
        a, b = (Path(p) for p in args.pareado)
        sa, sb = stats_for_run(a, ids, y, mask), stats_for_run(b, ids, y, mask)
        rng = np.random.default_rng(0)
        S = len(ids)
        base = global_wp_from_stats(sa["stats_mask"])[2] - global_wp_from_stats(sb["stats_mask"])[2]
        deltas = np.empty(args.bootstrap)
        for r in range(args.bootstrap):
            take = rng.integers(0, S, S)
            deltas[r] = global_wp_from_stats(sa["stats_mask"][take])[2] - global_wp_from_stats(sb["stats_mask"][take])[2]
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        base_all = global_wp_from_stats(sa["stats_all"])[2] - global_wp_from_stats(sb["stats_all"])[2]
        print(json.dumps({"a": str(a), "b": str(b), "global_wp_a": global_wp_from_stats(sa["stats_mask"])[2], "global_wp_b": global_wp_from_stats(sb["stats_mask"])[2],
                          "delta": base, "ic95_bootstrap_secuencias": [lo, hi], "delta_todas_las_filas": base_all, "n_secuencias": S}, indent=1))
        return 0

    rows = []
    first = True
    for run in sorted(Path(args.runs).iterdir()):
        if not (run / "official_pred.npz").exists():
            continue
        try:
            st = stats_for_run(run, ids, y, mask, verify=first)
        except Exception as exc:  # noqa: BLE001
            print(f"{run.name}: omitida ({exc})")
            continue
        first = False
        t0, t1, g = global_wp_from_stats(st["stats_mask"])
        a0, a1, ga = global_wp_from_stats(st["stats_all"])
        rows.append((run.name, g, t0, t1, ga, float(np.nanmean(st["wp_seq"]))))
    rows.sort(key=lambda r: -r[1])
    lines = ["| Corrida | Global WP (máscara) | t0 | t1 | Global WP (todas las filas) | Métrica vieja (media por secuencia) |", "|---|---|---|---|---|---|"]
    lines += [f"| `{n}` | **{g:.4f}** | {t0:.4f} | {t1:.4f} | {ga:.4f} | {old:.4f} |" for n, g, t0, t1, ga, old in rows]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
