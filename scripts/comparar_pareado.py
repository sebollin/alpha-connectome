#!/usr/bin/env python
"""Compara ``official_pred.npz`` con bootstrap pareado por secuencia.

La métrica por omisión es ``global``: suma los momentos ``(S, 2, 6)`` de cada artefacto y remuestrea secuencias,
igual que ``scripts/rescorear_global.py``. ``--metrica v1`` conserva la media histórica por secuencia.
Los artefactos nuevos ya contienen ``moments``; los antiguos se recalculan desde ``pred``/``mask`` y
``data/processed/wnn33/A_dev_targets.npz``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "data/processed/wnn33/A_dev_targets.npz"
sys.path.insert(0, str(ROOT / "src"))
from alfa_connectome.metric import global_wp_from_moments, sequence_moments, wp_by_sequence  # noqa: E402


def _npz_path(value: str | Path) -> Path:
    path = Path(value)
    return path / "official_pred.npz" if path.is_dir() else path


def _load_targets(path: str | Path) -> tuple[dict[int, int], np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if not {"seq_ids", "y"}.issubset(data.files):
            raise ValueError(f"{path}: se requieren seq_ids e y para recalcular moments")
        ids = np.asarray(data["seq_ids"], dtype=np.int64)
        y = np.asarray(data["y"], dtype=np.float32)
    if ids.ndim != 1 or y.ndim != 3 or y.shape[0] != len(ids) or y.shape[2] != 2:
        raise ValueError(f"{path}: targets con forma incompatible")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{path}: seq_ids duplicados")
    return {int(seq): index for index, seq in enumerate(ids)}, y


def _load_npz(value: str | Path, targets_path: str | Path = TARGETS) -> dict:
    path = _npz_path(value)
    with np.load(path, allow_pickle=False) as data:
        if "seq_ids" not in data:
            raise ValueError(f"{path}: se requiere seq_ids")
        seq_ids = np.asarray(data["seq_ids"], dtype=np.int64)
        if seq_ids.ndim != 1 or len(np.unique(seq_ids)) != len(seq_ids):
            raise ValueError(f"{path}: seq_ids debe ser vector sin duplicados")
        result = {"path": path, "seq_ids": seq_ids}
        if "wp" in data:
            scores = np.asarray(data["wp"], dtype=np.float64)
        elif "wp_by_sequence" in data:
            scores = np.asarray(data["wp_by_sequence"], dtype=np.float64)
        else:
            scores = None
        if scores is not None:
            if scores.shape != seq_ids.shape:
                raise ValueError(f"{path}: wp y seq_ids deben ser vectores de igual longitud")
            result["wp"] = scores
        if "moments" in data:
            moments = np.asarray(data["moments"], dtype=np.float64)
            if moments.shape != (len(seq_ids), 2, 6):
                raise ValueError(f"{path}: moments debe tener forma (S, 2, 6)")
            result["moments"] = moments
        if "pred" in data and "mask" in data:
            result["pred"] = np.asarray(data["pred"], dtype=np.float32)
            result["mask"] = np.asarray(data["mask"], dtype=bool)

    if "moments" not in result or "wp" not in result:
        if "pred" not in result or "mask" not in result:
            missing = "moments" if "moments" not in result else "wp"
            raise ValueError(f"{path}: falta {missing} y no hay pred/mask para recalcularlo")
        target_order, targets = _load_targets(targets_path)
        missing_ids = [int(seq) for seq in seq_ids if int(seq) not in target_order]
        if missing_ids:
            raise ValueError(f"{path}: seq_ix ausentes en {targets_path}: {missing_ids[:5]}")
        target_index = np.asarray([target_order[int(seq)] for seq in seq_ids], dtype=np.int64)
        pred, mask = result["pred"], result["mask"]
        if pred.ndim != 3 or pred.shape[0] != len(seq_ids) or pred.shape[2] != 2 or mask.shape != pred.shape[:2]:
            raise ValueError(f"{path}: pred/mask con formas incompatibles")
        y = targets[target_index]
        result["moments"] = sequence_moments(pred, y, mask)
        if "wp" not in result:
            result["wp"] = wp_by_sequence(pred, y, mask)
    return result


def _load_legacy_npz(value: str | Path) -> dict[int, float]:
    """Carga sólo el formato histórico mínimo, para compatibilidad con comparaciones previas."""
    path = _npz_path(value)
    with np.load(path, allow_pickle=False) as data:
        if "seq_ids" not in data or not ("wp" in data or "wp_by_sequence" in data):
            raise ValueError(f"{path}: se requieren seq_ids y wp/wp_by_sequence")
        seq_ids = np.asarray(data["seq_ids"], dtype=np.int64)
        scores = np.asarray(data["wp" if "wp" in data else "wp_by_sequence"], dtype=np.float64)
    if seq_ids.ndim != 1 or scores.shape != seq_ids.shape or len(np.unique(seq_ids)) != len(seq_ids):
        raise ValueError(f"{path}: seq_ids y wp deben ser vectores compatibles sin duplicados")
    return {int(seq): float(score) for seq, score in zip(seq_ids, scores) if np.isfinite(score)}


def _summary_v1(left: dict[int, float], right: dict[int, float], label_left: str, label_right: str, reps: int, seed: int) -> dict:
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError(f"no hay secuencias elegibles pareadas entre {label_left} y {label_right}")
    a = np.asarray([left[s] for s in common], dtype=np.float64)
    b = np.asarray([right[s] for s in common], dtype=np.float64)
    delta = b - a
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(0, len(delta), size=(reps, len(delta)))].mean(axis=1)
    improved = delta > 0.0
    return {
        "metrica": "v1",
        "a": label_left,
        "b": label_right,
        "n_pareadas": int(len(delta)),
        "delta_medio": float(delta.mean()),
        "sd_delta": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
        "ic95_bootstrap": [float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))],
        "fraccion_secuencias_mejora": float(improved.mean()),
        "frac_secuencias_mejora": float(improved.mean()),
        "bootstrap_reps": int(reps),
        "bootstrap_seed": int(seed),
        "wp_a": float(a.mean()),
        "wp_b": float(b.mean()),
    }


def _summary_global(left: dict, right: dict, label_left: str, label_right: str, reps: int, seed: int) -> dict:
    left_m = {int(seq): moments for seq, moments in zip(left["seq_ids"], left["moments"])}
    right_m = {int(seq): moments for seq, moments in zip(right["seq_ids"], right["moments"])}
    common = sorted(set(left_m) & set(right_m))
    if not common:
        raise ValueError(f"no hay secuencias pareadas entre {label_left} y {label_right}")
    a_m = np.stack([left_m[seq] for seq in common])
    b_m = np.stack([right_m[seq] for seq in common])
    score_a = global_wp_from_moments(a_m)["weighted_pearson"]
    score_b = global_wp_from_moments(b_m)["weighted_pearson"]
    delta = float(score_b - score_a)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(reps, dtype=np.float64)
    for rep in range(reps):
        take = rng.integers(0, len(common), size=len(common))
        bootstrap[rep] = (
            global_wp_from_moments(b_m[take])["weighted_pearson"]
            - global_wp_from_moments(a_m[take])["weighted_pearson"]
        )
    return {
        "metrica": "global",
        "a": label_left,
        "b": label_right,
        "n_pareadas": int(len(common)),
        "delta_global": delta,
        "delta_medio": delta,
        "ic95_bootstrap": [float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))],
        "bootstrap_reps": int(reps),
        "bootstrap_seed": int(seed),
        "global_wp_a": float(score_a),
        "global_wp_b": float(score_b),
        "fraccion_secuencias_mejora": None,
        "frac_secuencias_mejora": None,
    }


def _load_baseline(path: str | Path) -> dict[int, float]:
    payload = json.loads(Path(path).read_text())
    values = payload.get("per_seq", payload.get("por_secuencia"))
    if isinstance(values, dict):
        return {int(seq): float(score) for seq, score in values.items() if score is not None and np.isfinite(float(score))}
    if isinstance(values, list):
        out = {}
        for item in values:
            if isinstance(item, dict):
                seq = item.get("seq_ix", item.get("seq_id"))
                score = item.get("wp", item.get("weighted_pearson"))
                if seq is not None and score is not None and np.isfinite(float(score)):
                    out[int(seq)] = float(score)
        return out
    raise ValueError(f"{path}: no contiene un mapa/lista per_seq por secuencia")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Comparación pareada de WP global o histórica v1")
    parser.add_argument("a", help="official_pred.npz o directorio de corrida A")
    parser.add_argument("b", help="official_pred.npz o directorio de corrida B")
    parser.add_argument("--metrica", choices=("global", "v1"), default=None, help="global por defecto; v1 para la métrica histórica")
    parser.add_argument("--baseline", default=None, help="JSON histórico con per_seq")
    parser.add_argument("--targets", default=str(TARGETS), help="targets A_dev para recalcular moments")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap debe ser positivo")

    metric = args.metrica or "global"
    try:
        if metric == "v1":
            a, b = _load_legacy_npz(args.a), _load_legacy_npz(args.b)
            report = {"comparacion": _summary_v1(a, b, str(args.a), str(args.b), args.bootstrap, args.seed)}
        else:
            a, b = _load_npz(args.a, args.targets), _load_npz(args.b, args.targets)
            report = {"comparacion": _summary_global(a, b, str(args.a), str(args.b), args.bootstrap, args.seed)}
    except ValueError:
        # Los artefactos v1 que sólo tienen seq_ids/wp siguen siendo legibles si el usuario no explicitó la métrica.
        if args.metrica is not None:
            raise
        a, b = _load_legacy_npz(args.a), _load_legacy_npz(args.b)
        report = {"comparacion": _summary_v1(a, b, str(args.a), str(args.b), args.bootstrap, args.seed)}
        report["comparacion"]["metrica"] = "v1_legacy_fallback"

    if args.baseline:
        baseline = _load_baseline(args.baseline)
        baseline_report = {
            "a": _summary_v1(baseline, _load_legacy_npz(args.a), "baseline", str(args.a), args.bootstrap, args.seed),
            "b": _summary_v1(baseline, _load_legacy_npz(args.b), "baseline", str(args.b), args.bootstrap, args.seed),
        }
        report["contra_baseline_v1" if report["comparacion"]["metrica"] == "global" else "contra_baseline"] = baseline_report
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
