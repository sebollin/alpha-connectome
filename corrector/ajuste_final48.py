"""Ajuste final de un corrector E107 para empaquetar, exactamente como el envío 50: filas de train (diseño anidado, primeras R por
secuencia, S OOF ``--train-s``, pesos ``--scheme``) + TODAS las filas de valid con máscara oficial y paso ≥ 99 (A_cal + A_dev + B) con
la S train-only del alumno que se despliega (``--valid-source``: ``pair`` o ``single``) y pesos |y|. Receta del corrector con
``--trees`` árboles, profundidad ``--depth`` (num_leaves = 2^d), ``--min-data`` y semilla 0; el Dataset se construye con los parámetros
del constructor 47 (semilla 0, min_data_in_leaf 500, max_bin 255).

Escribe en ``--out``: ``lgb_t*.txt``, ``ab.json``, ``tree_corrector.onnx`` (TreeEnsembleRegressor, referencia) y ``tree_fast.onnx``
(sin ramas, el que se despliega con ``submissions/template_corrector``), y verifica ambos contra LightGBM en filas de train y de valid.

    python ajuste_final48.py --R 1000 --trees 400 --depth 3 --min-data 1560 --scheme q05 --gamma 0.5 --train-s s45 \
        --valid-source pair --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from comun48 import (C45_PREDS, C47, CACHE, CLIP, N_TRAIN, R_MAX, TRAIN_ROWS, VALID_SOURCES, block_index, block_views, ema_all,
                     fit_affine_w, s_columns, train_weights)
from alfa_connectome.corrector import LGB_PARAMS, N_FEATURES, build_tree_onnx, predict_offline
from alfa_connectome.corrector_fast import build_fast_onnx, fast_predict, tables_from_tree_onnx

THREADS = int(os.environ.get("C48_THREADS", "8"))
VALID_DESC = {
    "pair": "par GRU std train-only e50_std_anneal4 s45+s42 int8 (split limpio)",
    "single": "single GRU std train-only e50_std_anneal4 s45 int8 (split limpio)",
}
TRAIN_DESC = {
    "s45": "GRU std e106_std_anneal4_f{k}_s45 int8 (OOF por fold)",
    "2seed": "media de GRU std e106_std_anneal4_f{k}_s45 y _s42 int8 (OOF por fold)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--trees", type=int, required=True)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--min-data", type=int, default=500)
    ap.add_argument("--scheme", required=True, choices=("y", "q05", "q1"))
    ap.add_argument("--gamma", type=float, required=True)
    ap.add_argument("--train-s", default="s45", choices=("s45", "2seed"))
    ap.add_argument("--valid-source", required=True, choices=tuple(VALID_DESC))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--valid-weight", type=float, default=1.0, help="multiplicador del peso de las filas de valid (1-oct, E112; 1 = como antes)")
    a = ap.parse_args()
    import lightgbm as lgb

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = block_index(a.R)
    if a.train_s == "s45":
        assert json.load(open(TRAIN_ROWS / "s_source.json"))["source"] == "s45"
        Ftr = block_views(np.load(TRAIN_ROWS / "F.npy", mmap_mode="r"), a.R)
        Str = np.asarray(np.load(TRAIN_ROWS / "S_s45.npy", mmap_mode="r")[idx])
    else:
        Ftr = [np.load(TRAIN_ROWS / f"F_2seed_R{a.R}.npy", mmap_mode="r")]
        Str = np.asarray(np.load(TRAIN_ROWS / f"S_2seed_R{a.R}.npy", mmap_mode="r"))
    Ytr = np.asarray(np.load(TRAIN_ROWS / "Y.npy", mmap_mode="r")[idx])
    qtr = np.asarray(np.load(TRAIN_ROWS / "q.npy", mmap_mode="r")[idx])
    Wtr = train_weights(a.scheme, Ytr, qtr)
    m = np.load(CACHE / "rows/meta.npz")
    g, r, Yv = m["groups"], m["rows"], m["Y"]
    P = np.asarray(np.load(C45_PREDS / VALID_SOURCES[a.valid_source], mmap_mode="r"))
    ema = ema_all(P)
    Xf = np.load(CACHE / "rows/Xf.npy", mmap_mode="r")
    tmp = CACHE / f"F_final_valid_{a.valid_source}_tmp.npy"
    Fv = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(Yv), N_FEATURES))
    for c0 in range(0, len(Yv), 250_000):
        sl = slice(c0, min(c0 + 250_000, len(Yv)))
        Fv[sl, :10] = s_columns(P, g[sl], r[sl], ema)
        Fv[sl, 10:] = Xf[sl]
    Fv.flush()
    del P, ema
    Y = np.concatenate([Ytr, Yv])
    W = np.concatenate([Wtr, a.valid_weight * np.abs(np.clip(Yv.astype(np.float64), -CLIP, CLIP))])
    S = np.concatenate([Str, np.asarray(Fv[:, :2])])
    t0 = time.perf_counter()
    params_ds = {**LGB_PARAMS, "seed": 0, "num_threads": THREADS, "verbose": -1, "max_bin": 255}
    ds = lgb.Dataset(list(Ftr) + [Fv], free_raw_data=False, params=params_ds)
    ds.construct()
    params = {**LGB_PARAMS, "max_depth": a.depth, "num_leaves": 2 ** a.depth, "min_data_in_leaf": a.min_data, "seed": a.seed,
              "num_threads": THREADS}
    models = []
    for k in range(2):
        y = np.clip(Y[:, k].astype(np.float64), -CLIP, CLIP)
        a_k, b_k = fit_affine_w(S[:, k], y, W[:, k])
        ds.set_label(y - (a_k + b_k * S[:, k].astype(np.float64)))
        ds.set_weight(W[:, k])
        models.append((a_k, b_k, lgb.train(params, ds, num_boost_round=a.trees)))
    n = len(Y)
    print(f"ajuste en {n} filas ({len(Ytr)} de train + {len(Yv)} de valid) × {N_FEATURES}, {a.trees} árboles, prof. {a.depth}, "
          f"min_data {a.min_data} ({time.perf_counter() - t0:.0f} s); ab = {[(m_[0], m_[1]) for m_ in models]}", flush=True)
    for k, m_ in enumerate(models):
        m_[2].save_model(str(out / f"lgb_t{k}.txt"))
    fit_set = (f"train (submuestra anidada de {a.R} pasos por secuencia de las 10.607, S OOF, pesos {a.scheme}) + valid A_cal+A_dev+B "
               f"(mascara oficial, paso>=99, pesos |y|)")
    info = {"fit_rows": n, "fit_set": fit_set,
            "student_for_fit": f"train: {TRAIN_DESC[a.train_s]}; valid: {VALID_DESC[a.valid_source]}",
            "lgb_rounds": a.trees, "lgb_learning_rate": LGB_PARAMS["learning_rate"], "lgb_max_depth": a.depth,
            "lgb_min_data_in_leaf": a.min_data, "gamma": a.gamma, "weights": a.scheme, "constructor": "48 (E107)"}
    json.dump({"ab": [[m_[0], m_[1]] for m_ in models], "gamma": a.gamma, "rows": int(n), "R": a.R, "trees": a.trees,
               "depth": a.depth, "min_data": a.min_data, "scheme": a.scheme, "train_s": a.train_s, "valid_source": a.valid_source},
              open(out / "ab.json", "w"), indent=1)
    tree = build_tree_onnx(models, a.gamma, info)
    (out / "tree_corrector.onnx").write_bytes(tree.SerializeToString())
    tables = tables_from_tree_onnx(tree)
    fast = build_fast_onnx(tables, info)
    (out / "tree_fast.onnx").write_bytes(fast.SerializeToString())
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    s1 = ort.InferenceSession(str(out / "tree_corrector.onnx"), so, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(out / "tree_fast.onnx"), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    for name, part in (("train", Ftr[len(Ftr) // 2]), ("valid", Fv)):
        ii = np.sort(rng.choice(len(part), min(2000, len(part)), replace=False))
        Fs = np.asarray(part[ii])
        ref = predict_offline(models, Fs, a.gamma, threads=THREADS)
        g1 = np.concatenate([s1.run(None, {"features": Fs[i:i + 1]})[0] for i in range(len(Fs))])
        g2 = np.concatenate([s2.run(["prediction"], {"features": Fs[i:i + 1]})[0] for i in range(len(Fs))])
        print(f"[{name}] max |TreeEnsemble − LightGBM| {np.abs(g1 - ref).max():.2e}; max |rápido ONNX − LightGBM| "
              f"{np.abs(g2 - ref).max():.2e}; max |rápido numpy − LightGBM| {np.abs(fast_predict(tables, Fs) - ref).max():.2e}")
    del ds
    tmp.unlink()


if __name__ == "__main__":
    main()
