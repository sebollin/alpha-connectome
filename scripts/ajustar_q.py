"""Ajusta q=P(is_scored|fila) en A_cal y la materializa por row group en float16.

Ejemplo de humo (no lee el train entero):
    python scripts/ajustar_q.py --out runs/q --limit 64 --rows-per-seq 1000

El archivo raw ``q_train.f16`` siempre conserva una fila por row group del train. Con ``--limit`` los grupos no
calculados quedan en 1.0 y el JSON declara ``computed_groups``; así un smoke con alpha=0/una selección parcial no
confunde un artefacto incompleto con una predicción válida.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import brier_score_loss, roc_auc_score

from alfa_connectome.data import WNN33_FEATURE_COLUMNS, list_sequences


def _sha_ids(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps([int(x) for x in sorted(ids)], separators=(",", ":")).encode()).hexdigest()


def _sample_group(table, rows_per_seq: int, seed: int):
    X = np.column_stack([table[name].to_numpy() for name in WNN33_FEATURE_COLUMNS]).astype(np.float32, copy=False)
    mask = table["is_scored"].to_numpy().astype(np.float32)
    X, mask = X[99:], mask[99:]
    if rows_per_seq > 0 and len(mask) > rows_per_seq:
        idx = np.random.default_rng(int(seed)).choice(len(mask), int(rows_per_seq), replace=False)
        idx.sort()
        X, mask = X[idx], mask[idx]
    return X, mask


def _oof_fold_assignments(n_sequences: int, seed: int, n_folds: int = 5) -> np.ndarray:
    """Asigna folds por secuencia; ninguna fila de la secuencia de test participa en su modelo OOF."""
    if n_sequences < n_folds:
        raise ValueError("se necesitan al menos tantos grupos como folds OOF")
    order = np.random.default_rng(int(seed)).permutation(int(n_sequences))
    fold_of = np.empty(int(n_sequences), dtype=np.int64)
    for fold, test_idx in enumerate(np.array_split(order, int(n_folds))):
        fold_of[test_idx] = int(fold)
    return fold_of


def _oof_predictions(clf_factory, samples, seed: int, n_folds: int = 5):
    """Devuelve predicciones OOF, modelos y fold por secuencia para auditar la exclusión del fold propio."""
    fold_of = _oof_fold_assignments(len(samples), seed, n_folds=n_folds)
    models = []
    for fold in range(int(n_folds)):
        train_idx = np.where(fold_of != fold)[0]
        X_train = np.vstack([samples[i][0] for i in train_idx])
        y_train = np.concatenate([samples[i][1] for i in train_idx])
        print(f"ajustando OOF fold {fold + 1}/{n_folds}: {len(train_idx)} secuencias", flush=True)
        clf = clf_factory().fit(X_train, y_train)
        models.append(clf)
    predictions = [models[int(fold_of[i])].predict_proba(samples[i][0])[:, 1].astype(np.float32) for i in range(len(samples))]
    return predictions, models, fold_of


def _metrics_from_oof(samples, predictions, fold_of) -> dict:
    aucs, briers, brier_rel = [], [], []
    oof_y, oof_p = [], []
    for i, ((_, y_test), p) in enumerate(zip(samples, predictions)):
        if y_test.min() == y_test.max():
            continue
        train_idx = np.where(fold_of != fold_of[i])[0]
        y_train = np.concatenate([samples[j][1] for j in train_idx])
        prevalence = float(y_train.mean())
        aucs.append(float(roc_auc_score(y_test, p)))
        brier = float(brier_score_loss(y_test, p))
        base = float(brier_score_loss(y_test, np.full_like(y_test, prevalence)))
        briers.append(brier)
        brier_rel.append(1.0 - brier / max(base, 1e-12))
        oof_y.append(y_test)
        oof_p.append(p)
    y_all = np.concatenate(oof_y) if oof_y else np.empty(0, dtype=np.float32)
    p_all = np.concatenate(oof_p) if oof_p else np.empty(0, dtype=np.float32)
    return {
        "folds": 5,
        "n_sequences": len(aucs),
        "n_rows_oof": int(len(y_all)),
        "auc_mean_per_sequence": float(np.mean(aucs)) if aucs else None,
        "auc_p10_per_sequence": float(np.percentile(aucs, 10)) if aucs else None,
        "brier_oof": float(brier_score_loss(y_all, p_all)) if len(y_all) else None,
        "brier_mean_per_sequence": float(np.mean(briers)) if briers else None,
        "brier_improvement_relative_mean": float(np.mean(brier_rel)) if brier_rel else None,
    }


def _fold_metrics(clf_factory, samples, seed: int) -> dict:
    predictions, _, fold_of = _oof_predictions(clf_factory, samples, seed, n_folds=5)
    return _metrics_from_oof(samples, predictions, fold_of)


def _build_classifier(args):
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        n_estimators=int(args.n_estimators),
        learning_rate=float(args.learning_rate),
        num_leaves=int(args.num_leaves),
        subsample=0.5,
        subsample_freq=1,
        colsample_bytree=0.5,
        verbose=-1,
        n_jobs=int(args.n_jobs),
        random_state=int(args.seed),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valid", default="data/raw/wnn33/wnn_connectome_starterpack/datasets/valid.parquet")
    parser.add_argument("--train", default="data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet")
    parser.add_argument("--split", default="configs/valid_split_wnn33.json")
    parser.add_argument("--out", default="runs/q")
    parser.add_argument("--q-out", default="data/processed/wnn33/q_train.f16")
    parser.add_argument("--valid-q-out", default=None, help="memmap q OOF alineado con todos los row groups de valid")
    parser.add_argument("--skip-train-q", action="store_true", help="no materializa q para train; útil para producir sólo q OOF de A_cal")
    parser.add_argument("--limit", type=int, default=0, help="sólo materializa los primeros N row groups de train; 0=todo")
    parser.add_argument("--rows-per-seq", type=int, default=4000)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fit-sets", default="A_cal", help="conjuntos de valid para ajustar q, separados por coma (A_cal, A_dev, B); B sólo tras su apertura")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import lightgbm  # noqa: F401
    except ImportError as exc:
        raise SystemExit("ajustar_q.py requiere lightgbm; no se pudo ajustar q") from exc

    split = json.loads(Path(args.split).read_text())
    a_cal = [int(x) for name in str(args.fit_sets).split(",") for x in split[name.strip()]]
    valid_ids = list_sequences(args.valid)
    positions = {int(seq): i for i, seq in enumerate(valid_ids)}
    missing = [seq for seq in a_cal if seq not in positions]
    if missing:
        raise ValueError(f"A_cal contiene ids ausentes en valid: {missing[:5]}")
    valid_pf = pq.ParquetFile(args.valid)
    samples = []
    started = time.perf_counter()
    for index, seq in enumerate(a_cal):
        table = valid_pf.read_row_group(positions[seq], columns=[*WNN33_FEATURE_COLUMNS, "is_scored"], use_threads=False)
        samples.append(_sample_group(table, int(args.rows_per_seq), int(args.seed) + seq % 2**32))
    oof_predictions, oof_models, oof_fold_of = _oof_predictions(
        lambda: _build_classifier(args), samples, int(args.seed), n_folds=5
    )
    metrics = _metrics_from_oof(samples, oof_predictions, oof_fold_of)
    model_path = out / "q_model.txt"
    model_sha = None
    q_path = None
    n_compute = 0
    if not args.skip_train_q:
        X_all = np.vstack([x for x, _ in samples])
        y_all = np.concatenate([y for _, y in samples])
        model = _build_classifier(args).fit(X_all, y_all)
        model.booster_.save_model(str(model_path))
        model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

        train_pf = pq.ParquetFile(args.train)
        q_path = Path(args.q_out)
        q_path.parent.mkdir(parents=True, exist_ok=True)
        q_shape = (int(train_pf.num_row_groups), 20_000)
        q_memmap = np.memmap(q_path, mode="w+", dtype=np.float16, shape=q_shape)
        q_memmap[:] = np.float16(1.0)
        n_compute = train_pf.num_row_groups if args.limit <= 0 else min(int(args.limit), train_pf.num_row_groups)
        for group in range(n_compute):
            table = train_pf.read_row_group(group, columns=WNN33_FEATURE_COLUMNS, use_threads=False)
            X = np.column_stack([table[name].to_numpy() for name in WNN33_FEATURE_COLUMNS]).astype(np.float32, copy=False)
            q_memmap[group] = model.predict_proba(X)[:, 1].astype(np.float16)
        q_memmap.flush()
        q_meta = {
            "shape": list(q_shape),
            "dtype": "float16",
            "source_train": str(args.train),
            "model_sha256": model_sha,
            "computed_groups": int(n_compute),
            "limit": None if args.limit <= 0 else int(args.limit),
        }
        q_meta_path = Path(str(q_path) + ".json")
        q_meta_path.write_text(json.dumps(q_meta, indent=2))

    valid_q_path = None
    valid_q_shape = None
    valid_q_computed = 0
    if args.valid_q_out:
        valid_q_path = Path(args.valid_q_out)
        valid_q_path.parent.mkdir(parents=True, exist_ok=True)
        valid_q_shape = (int(valid_pf.num_row_groups), 20_000)
        valid_q = np.memmap(valid_q_path, mode="w+", dtype=np.float16, shape=valid_q_shape)
        valid_q[:] = np.float16(1.0)
        for i, seq in enumerate(a_cal):
            group = positions[int(seq)]
            table = valid_pf.read_row_group(group, columns=WNN33_FEATURE_COLUMNS, use_threads=False)
            X = np.column_stack([table[name].to_numpy() for name in WNN33_FEATURE_COLUMNS]).astype(np.float32, copy=False)
            valid_q[group] = oof_models[int(oof_fold_of[i])].predict_proba(X)[:, 1].astype(np.float16)
            valid_q_computed += 1
        valid_q.flush()
        valid_q_meta = {
            "shape": list(valid_q_shape),
            "dtype": "float16",
            "source_valid": str(args.valid),
            "source_split": str(args.split),
            "a_cal_ids": sorted(a_cal),
            "a_cal_ids_sha256": _sha_ids(a_cal),
            "computed_groups": int(valid_q_computed),
            "outside_a_cal_value": 1.0,
            "oof_folds": 5,
            "fold_by_sequence": {str(int(seq)): int(oof_fold_of[i]) for i, seq in enumerate(a_cal)},
        }
        Path(str(valid_q_path) + ".json").write_text(json.dumps(valid_q_meta, indent=2))
    provenance = {
        "model": None if model_sha is None else str(model_path),
        "model_sha256": model_sha,
        "a_cal_ids": sorted(a_cal),
        "a_cal_ids_sha256": _sha_ids(a_cal),
        "split": str(args.split),
        "split_sha256": hashlib.sha256(Path(args.split).read_bytes()).hexdigest(),
        "valid": str(args.valid),
        "train": str(args.train),
        "rows_per_sequence": int(args.rows_per_seq),
        "computed_groups": int(n_compute),
        "valid_q_path": None if valid_q_path is None else str(valid_q_path),
        "valid_q_shape": None if valid_q_shape is None else list(valid_q_shape),
        "valid_q_computed_groups": int(valid_q_computed),
        "oof_fold_by_sequence": {str(int(seq)): int(oof_fold_of[i]) for i, seq in enumerate(a_cal)},
        "elapsed_s": float(time.perf_counter() - started),
    }
    (out / "q_provenance.json").write_text(json.dumps(provenance, indent=2))
    metrics.update({
        "model_sha256": model_sha,
        "a_cal_ids_sha256": provenance["a_cal_ids_sha256"],
        "q_path": None if q_path is None else str(q_path),
        "q_shape": None if q_path is None else list(q_shape),
        "computed_groups": int(n_compute),
        "valid_q_path": None if valid_q_path is None else str(valid_q_path),
        "valid_q_shape": None if valid_q_shape is None else list(valid_q_shape),
        "valid_q_computed_groups": int(valid_q_computed),
        "oof_fold_by_sequence": provenance["oof_fold_by_sequence"],
    })
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"metrics": metrics, "q_path": None if q_path is None else str(q_path), "model_sha256": model_sha}, indent=2))
    return metrics


if __name__ == "__main__":
    main()
