"""Predicciones S de los modelos por fold (E106) con la plantilla REAL de despliegue, int8, 1 hilo por proceso.

- ``train``: el modelo del fold k predice SÓLO las secuencias de train del fold k (las que no vio) → S OOF.
- ``valid``: el modelo del fold k predice A_cal ∪ A_dev (y B con ``--with-b``) → S por fold en valid (el promedio de los 4 es el
  "ensamble de folds").

Usa ``PredictionModel`` de ``submissions/template/solution.py`` con ``need_prediction=True`` en todas las filas (para tener S también en
los pasos 0–98; el estado se actualiza igual) y guarda la salida tal cual la devuelve la plantilla (float32, recortada a ±2).

    python predecir_oof.py create --out cache/oof                                 # memmaps (una vez)
    python predecir_oof.py train --fold k --model M.onnx --out cache/oof --shard i/n   # reanudable
    python predecir_oof.py valid --fold k --model M.onnx --out cache/oof --shard i/n
    python predecir_oof.py check --model M.onnx --split train|valid --groups 5,17    # plantilla == bucle ORT directo

Escribe ``S_train.npy`` (10607, 20000, 2) float32 indexado por row group de train, ``S_valid_f{k}.npy`` (1873, 20000, 2) indexado por
row group de valid, banderas ``done_*`` por shard y ``model_f{k}.json`` (ruta y sha256 del modelo; si cambia, se rechaza mezclar).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACK = ROOT / "data/raw/wnn33/wnn_connectome_starterpack"
sys.path.insert(0, str(PACK))
from utils import FEATURE_COLUMNS  # noqa: E402

TEMPLATE = ROOT / "submissions/template/solution.py"
TRAIN = PACK / "datasets/train.parquet"
VALID = PACK / "datasets/valid.parquet"
FOLDS = ROOT / "configs/folds_wnn33.json"
SPLIT = ROOT / "configs/valid_split_wnn33.json"
N_TRAIN, N_VALID, T = 10607, 1873, 20000


class DP:
    __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_template_model(onnx_path: Path, template: Path = TEMPLATE):
    """``PredictionModel`` de la plantilla con ``weights/`` = sólo este ONNX (enlace simbólico en un directorio temporal)."""
    spec = importlib.util.spec_from_file_location(f"sol_c47_{abs(hash(str(onnx_path)))}", template)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tmp = Path(tempfile.mkdtemp(prefix="c47_"))
    (tmp / "weights").mkdir()
    (tmp / "weights" / Path(onnx_path).name).symlink_to(Path(onnx_path).resolve())
    mod.HERE = tmp
    return mod.PredictionModel()


def read_x(pf, g: int, with_targets: bool = False):
    cols = ["seq_ix", *FEATURE_COLUMNS] + (["t0", "t1"] if with_targets else [])
    tab = pf.read_row_group(g, columns=cols, use_threads=False)
    seq = int(tab["seq_ix"][0].as_py())
    X = np.ascontiguousarray(np.column_stack([tab[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32))
    if with_targets:
        Y = np.column_stack([tab["t0"].to_numpy(), tab["t1"].to_numpy()]).astype(np.float32)
        return seq, X, Y
    return seq, X


def run_template(model, seq: int, X: np.ndarray) -> np.ndarray:
    dp = DP()
    dp.need_prediction = True
    dp.seq_ix = seq
    out = np.empty((X.shape[0], 2), np.float32)
    predict = model.predict
    for t in range(X.shape[0]):
        dp.step_in_seq = t
        dp.state = X[t]
        out[t] = predict(dp)
    return out


def run_direct(onnx_path: Path, X: np.ndarray) -> np.ndarray:
    """Bucle ORT directo (sin plantilla): session.run con los estados como entradas, clip ±2. Mismas SessionOptions que la plantilla."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    ins, outs = sess.get_inputs(), sess.get_outputs()
    states = [np.zeros([int(d) for d in i.shape], np.float32) for i in ins[1:]]
    names_out = [o.name for o in outs]
    out = np.empty((X.shape[0], 2), np.float32)
    for t in range(X.shape[0]):
        feed = {ins[0].name: X[t:t + 1]}
        feed.update({i.name: s for i, s in zip(ins[1:], states)})
        res = sess.run(names_out, feed)
        out[t] = np.clip(res[0].reshape(2), -2.0, 2.0)
        states = [np.asarray(r, np.float32) for r in res[1:]]
    return out


def train_groups_of_fold(k: int) -> np.ndarray:
    d = json.loads(FOLDS.read_text())
    groups = sorted(int(d["row_group_of_seq"][s]) for s, f in d["fold_of_seq"].items() if int(f) == k)
    return np.asarray(groups, np.int64)


def train_seq_of_group() -> dict[int, int]:
    d = json.loads(FOLDS.read_text())
    return {int(g): int(s) for s, g in d["row_group_of_seq"].items()}


def valid_groups(with_b: bool = False) -> tuple[np.ndarray, dict[int, int]]:
    """Row groups de valid de A_cal ∪ A_dev (∪ B) y el seq_ix esperado de cada uno."""
    split = json.loads(SPLIT.read_text())
    wanted = {int(s) for name in (("A_cal", "A_dev", "B") if with_b else ("A_cal", "A_dev")) for s in split[name]}
    pf = pq.ParquetFile(VALID)
    seq_of = {}
    for g in range(pf.num_row_groups):
        s = int(pf.read_row_group(g, columns=["seq_ix"])["seq_ix"][0].as_py())
        if s in wanted:
            seq_of[g] = s
    assert len(seq_of) == len(wanted)
    return np.asarray(sorted(seq_of), np.int64), seq_of


def check_model_record(out: Path, tag: str, model: Path):
    rec = out / f"model_{tag}.json"
    info = {"path": str(Path(model).resolve()), "sha256": sha256(model)}
    if rec.exists():
        old = json.loads(rec.read_text())
        if old["sha256"] != info["sha256"]:
            raise SystemExit(f"{rec}: el modelo cambió ({old['sha256'][:12]} → {info['sha256'][:12]}); no se mezclan predicciones")
    else:
        rec.write_text(json.dumps(info, indent=1))
    return info


def cmd_create(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "S_train.npy"
    if not p.exists():
        np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=(N_TRAIN, T, 2)).flush()
    for k in range(4):
        p = out / f"S_valid_f{k}.npy"
        if not p.exists():
            np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=(N_VALID, T, 2)).flush()
    print(f"memmaps en {out}")


def _run_shard(a, split: str):
    out = Path(a.out)
    k = int(a.fold)
    i, n = (int(v) for v in a.shard.split("/"))
    check_model_record(out, f"f{k}", Path(a.model))
    if split == "train":
        pf = pq.ParquetFile(TRAIN)
        groups = train_groups_of_fold(k)
        seq_expected = train_seq_of_group()
        S = np.load(out / "S_train.npy", mmap_mode="r+")
        done_path = out / f"done_train_f{k}_{i}of{n}.npy"
        n_total = N_TRAIN
    else:
        pf = pq.ParquetFile(VALID)
        groups, seq_expected = valid_groups(a.with_b)
        S = np.load(out / f"S_valid_f{k}.npy", mmap_mode="r+")
        done_path = out / f"done_valid_f{k}_{i}of{n}.npy"
        n_total = N_VALID
    if a.limit:
        groups = groups[: a.limit]
    groups = groups[i::n]
    done = np.load(done_path) if done_path.exists() else np.zeros(n_total, bool)
    model = load_template_model(Path(a.model))
    t0, cnt = time.perf_counter(), 0
    for g in groups:
        if done[g]:
            continue
        seq, X = read_x(pf, int(g))
        assert seq == seq_expected[int(g)], (g, seq, seq_expected[int(g)])
        S[g] = run_template(model, seq, X)
        done[g] = True
        cnt += 1
        if cnt % 25 == 0:
            S.flush()
            np.save(done_path, done)
            print(f"[{split} f{k} {i}/{n}] {cnt}/{len(groups)} ({(time.perf_counter() - t0) / cnt:.2f} s/seq)", flush=True)
    S.flush()
    np.save(done_path, done)
    print(f"[{split} f{k} {i}/{n}] listo: {cnt} secuencias nuevas ({time.perf_counter() - t0:.0f} s)", flush=True)


def cmd_check(a):
    """Plantilla contra bucle ORT directo en algunos row groups (igualdad bit a bit esperada)."""
    pf = pq.ParquetFile(TRAIN if a.split == "train" else VALID)
    model = load_template_model(Path(a.model))
    for g in (int(v) for v in a.groups.split(",")):
        seq, X = read_x(pf, g)
        n = a.steps or X.shape[0]
        t0 = time.perf_counter()
        s_t = run_template(model, seq, X[:n])
        dt = time.perf_counter() - t0
        s_d = run_direct(Path(a.model), X[:n])
        d = np.abs(s_t - s_d)
        print(f"{a.split} g={g} seq={seq} pasos={n}: max|plantilla − ORT directo| = {d.max():.3e} (iguales bit a bit: "
              f"{bool(np.array_equal(s_t, s_d))}); plantilla {dt / n * 1e6:.1f} µs/llamada; std S {s_t[99:].std(0)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--out", required=True)
    for name in ("train", "valid"):
        p = sub.add_parser(name)
        p.add_argument("--fold", type=int, required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--shard", default="0/1")
        p.add_argument("--limit", type=int, default=0, help="sólo los primeros N row groups del fold/split (humo)")
        p.add_argument("--with-b", action="store_true")
    ch = sub.add_parser("check")
    ch.add_argument("--model", required=True)
    ch.add_argument("--split", choices=("train", "valid"), default="train")
    ch.add_argument("--groups", default="0,1")
    ch.add_argument("--steps", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "create":
        cmd_create(a)
    elif a.cmd == "check":
        cmd_check(a)
    else:
        _run_shard(a, a.cmd)


if __name__ == "__main__":
    main()
