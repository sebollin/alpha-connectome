"""Entrenamiento de la GRU causal con BPTT sobre la secuencia completa y pérdida enmascarada.

Uso:
    python -m alfa_connectome.train --data <parquet> --folds configs/folds.json --fold 0 \
        --config configs/gru_base.yaml --out runs/gru_f0
    python -m alfa_connectome.train --data <parquet> --config configs/gru_base.yaml --fold all --epochs 60 --out runs/gru_all

Guarda ``model.pt`` (mejor época por R² de validación, o última si no hay validación), ``metrics.json`` y
``log.jsonl``. La validación por lotes es idéntica al scorer paso a paso porque la GRU es una recurrencia
pura (ver ``tests/test_gru_step_equivalence.py``).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import load_folds, load_sequences, split_by_fold, training_arrays
from .models.gru import CausalGRUForecaster, save_checkpoint
from .scoring import masked_r2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_weighted_mse(pred, target, mask, feat_w=None):
    err = (pred - target) ** 2
    if feat_w is not None:
        err = err * feat_w
    m = mask.unsqueeze(-1).to(err.dtype)
    return (err * m).sum() / (m.sum() * err.shape[-1])


@torch.no_grad()
def evaluate_batched(model, inputs, targets, mask, device, batch_size=64):
    model.eval()
    preds = []
    for i in range(0, len(inputs), batch_size):
        x = torch.from_numpy(inputs[i : i + batch_size]).to(device)
        y, _ = model(x)
        preds.append(y.float().cpu().numpy())
    P = np.concatenate(preds)
    return masked_r2(P, targets, mask), P


def train(args) -> dict:
    cfg = yaml.safe_load(Path(args.config).read_text())
    mcfg, tcfg = cfg["model"], cfg["train"]
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    if args.seed is not None:
        tcfg["seed"] = args.seed
    set_seed(int(tcfg["seed"]))
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("oof.npz", "metrics.json", "model.pt"):
        (out / stale).unlink(missing_ok=True)  # un oof.npz viejo junto a un model.pt nuevo mentiría (revisión, ronda 2)
    fold_arg = None if (args.fold in (None, "all")) else int(args.fold)
    if args.include_holdout and fold_arg is not None:
        raise SystemExit("--include-holdout sólo tiene sentido con --fold all (reentreno final); con un fold se ignoraría en silencio")

    # Se carga en float64 para que la métrica de validación use los mismos targets que el scorer oficial
    # (con features de varianza ínfima, float32 colapsa el target y el R² cambia); el modelo entrena en float32.
    data = load_sequences(args.data, dtype=np.float64)
    folds = load_folds(args.folds) if args.folds else None
    fold = None if (args.fold in (None, "all")) else int(args.fold)
    tr, va = split_by_fold(data, folds, fold, include_holdout=args.include_holdout)
    Xtr, Ytr, Mtr = training_arrays(tr)
    Xtr, Ytr = Xtr.astype(np.float32), Ytr.astype(np.float32)
    # loss_steps: "scored" supervisa sólo los pasos puntuados (100..998); "all" también los del warm-up, cuyo target
    # (el estado siguiente) es válido aunque no se puntúe. Medido en WNN1 (2026-09-10): +0,0020 y +0,0026 de R² OOF
    # concatenado en dos semillas, IC positivo, 4/4 folds. La validación conserva siempre la máscara oficial.
    loss_steps = str(tcfg.get("loss_steps", "scored"))
    if loss_steps == "all":
        Mtr = np.ones_like(Mtr, dtype=bool)
    elif loss_steps != "scored":
        raise SystemExit(f"train.loss_steps debe ser 'scored' o 'all', no {loss_steps!r}")
    print(f"[train] {tr.summary()} | device={device} | fold={fold}")
    if va is not None:
        Xva, Yva, Mva = training_arrays(va)
        Xva = Xva.astype(np.float32)  # Yva queda en float64 para la métrica
        print(f"[val]   {va.summary()}")

    feat_w = None
    if tcfg.get("loss_feature_weights") == "inv_var":
        var = Ytr[Mtr.astype(bool)].var(axis=0) + 1e-6
        w = (1.0 / var) / (1.0 / var).mean()
        feat_w = torch.tensor(w, dtype=torch.float32, device=device)

    model = CausalGRUForecaster(
        n_features=data.n_features,
        d_model=mcfg["d_model"],
        n_layers=mcfg["n_layers"],
        dropout=mcfg.get("dropout", 0.0),
        n_heads=mcfg.get("n_heads", 1),
        residual=mcfg.get("residual", False),
        n_outputs=data.n_outputs,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {model.config} | {n_params/1e6:.2f} M parámetros")

    bs = int(tcfg["batch_size"])
    steps_per_epoch = int(np.ceil(len(Xtr) / bs))
    epochs = int(tcfg["epochs"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    total_steps = epochs * steps_per_epoch
    pct_start = float(tcfg.get("warmup_frac", 0.1))
    if total_steps * pct_start < 2:  # corridas chicas: OneCycle (three_phase) divide por cero si el warmup dura < 2 pasos
        pct_start = min(0.5, 2.0 / max(total_steps, 4))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(tcfg["lr"]), total_steps=max(total_steps, 4), pct_start=pct_start)
    Xtr_t = torch.from_numpy(Xtr)
    Ytr_t = torch.from_numpy(Ytr)
    Mtr_t = torch.from_numpy(Mtr)
    g = torch.Generator().manual_seed(int(tcfg["seed"]))

    best = {"val_r2": -np.inf, "epoch": -1}
    last = {}
    # patience: null → no hay early stopping, el schedule se completa (revisión externa: el corte dejaba el LR a medio
    # annealing). select: "last" guarda la última época (el número reportable como CV); "best" la mejor época
    # (selección sobre validación: optimista si hay plateau).
    patience_cfg = tcfg.get("patience")
    # None → sin early stopping. Un entero k → parar tras k épocas seguidas sin mejora (k = 0 equivale a 1: parar en la
    # primera). Antes `0` era falsy y se convertía en "sin early stopping" (revisión, ronda 2).
    if patience_cfg is not None and (isinstance(patience_cfg, bool) or not isinstance(patience_cfg, int)):
        raise SystemExit(f"train.patience debe ser null o un entero, no {patience_cfg!r}")
    patience, bad = (max(int(patience_cfg), 1) if patience_cfg is not None else 10**9), 0
    select = str(tcfg.get("select", "last"))
    log = open(out / "log.jsonl", "w")
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            x, y, m = Xtr_t[idx].to(device), Ytr_t[idx].to(device), Mtr_t[idx].to(device)
            if tcfg.get("per_head_loss", False) and model.n_heads > 1:
                heads, _ = model(x, return_heads=True)
                loss = torch.stack([masked_weighted_mse(heads[k], y, m, feat_w) for k in range(heads.shape[0])]).mean()
            else:
                pred, _ = model(x)
                loss = masked_weighted_mse(pred, y, m, feat_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.get("clip_grad"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["clip_grad"]))
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        rec = {"epoch": epoch, "train_loss": tot / n, "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t_start}
        if va is not None:
            r2s, _ = evaluate_batched(model, Xva, Yva, Mva, device)
            if not np.isfinite(r2s).all():
                raise SystemExit(f"R² de validación no finito en la época {epoch} ({r2s}): ¿máscara vacía, NaN en los datos o divergencia? Se corta ahora, no al final del schedule")
            rec["val_r2"] = float(r2s.mean())
            rec["val_r2_min"], rec["val_r2_max"] = float(r2s.min()), float(r2s.max())
            last = {"val_r2": rec["val_r2"], "epoch": epoch, "per_feature": r2s.tolist()}
            improved = rec["val_r2"] > best["val_r2"]
            if improved:
                best = {"val_r2": rec["val_r2"], "epoch": epoch, "per_feature": r2s.tolist()}
                bad = 0
                if select == "best":
                    save_checkpoint(model, out / "model.pt", feature_names=data.feature_names, fold=fold, epoch=epoch, val_r2=rec["val_r2"], config_file=str(args.config), data_path=str(args.data), train_config=cfg, train_seq_ids=tr.seq_ids.tolist(), folds_file=str(args.folds), includes_holdout=bool(args.include_holdout))
            else:
                bad += 1
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if va is not None and bad >= patience:
            print(f"[early stop] sin mejora en {patience} épocas; mejor época {best['epoch']} ({best['val_r2']:.5f})")
            break
    log.close()
    if va is None:
        save_checkpoint(model, out / "model.pt", feature_names=data.feature_names, fold=None, epoch=epochs, config_file=str(args.config), data_path=str(args.data), train_config=cfg, train_seq_ids=tr.seq_ids.tolist(), folds_file=str(args.folds), includes_holdout=bool(args.include_holdout))
        best = {"epoch": epochs, "val_r2": None}
    elif select != "best":
        save_checkpoint(model, out / "model.pt", feature_names=data.feature_names, fold=fold, epoch=last.get("epoch"), val_r2=last.get("val_r2"), config_file=str(args.config), data_path=str(args.data), train_config=cfg, train_seq_ids=tr.seq_ids.tolist(), folds_file=str(args.folds), includes_holdout=bool(args.include_holdout))

    if va is not None:
        # Predicciones OOF con el modelo guardado, con procedencia: qué fold, qué secuencias, qué features.
        if select == "best":
            from .models.gru import load_checkpoint

            model = load_checkpoint(out / "model.pt").to(device)
        _, P = evaluate_batched(model, Xva, Yva, Mva, device)
        np.savez_compressed(out / "oof.npz", seq_ids=va.seq_ids, pred=P.astype(np.float32), mask=Mva, fold=np.array(fold), feature_names=np.array(data.feature_names), train_seq_ids=tr.seq_ids)

    # `best` es selección sobre el fold de validación (optimista si hay plateau); `last` es la última época del
    # schedule y es el número que se reporta como CV. Ver docs/04_estrategia/validacion_y_metricas.md.
    metrics = {"best": best, "last": last, "n_params": n_params, "device": device, "fold": fold, "config": cfg, "data": str(args.data), "train_seconds": time.time() - t_start}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"[done] mejor val_r2={best.get('val_r2')} en época {best.get('epoch')} | última época val_r2={last.get('val_r2')} → {out/'model.pt'}")
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description="Entrena la GRU causal")
    p.add_argument("--data", required=True)
    p.add_argument("--folds", required=True, help="archivo de folds con evaluación externa; obligatorio para que nada entrene con el holdout sin declararlo")
    p.add_argument("--fold", default=None, help="número de fold o 'all'")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--include-holdout", action="store_true", help="sólo para el reentreno final: entrena también con la evaluación externa")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
