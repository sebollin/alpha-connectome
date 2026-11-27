#!/usr/bin/env python
"""Replay hermético con el scorer oficial WNN33 en un subproceso aislado.

Recorta los primeros ``--max-seq`` row groups sin leer el parquet completo, bloquea imports de ``alfa_connectome``
y carga ``data/raw/wnn33/wnn_connectome_starterpack/utils.py`` como ``utils``. Para conservar la regresión WNN1, si el parquet no tiene
``is_scored`` y no se indicó ``--utils`` explícitamente, elige el scorer WNN1 automáticamente.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UTILS = ROOT / "data/raw/wnn33/wnn_connectome_starterpack/utils.py"
WNN1_UTILS = ROOT / "data/reference/utils_wnn1.py"

BOOT = r'''
import glob, importlib.abc, importlib.util, json, os, sys, time
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "alfa_connectome" or name.startswith("alfa_connectome."):
            raise ImportError(f"import bloqueado: {name} no existe en el contenedor oficial")
        return None
sys.meta_path.insert(0, _Block())
zipdir, utils_path, parquet = sys.argv[1], sys.argv[2], sys.argv[3]
os.chdir(zipdir); sys.path.insert(0, zipdir)
spec = importlib.util.spec_from_file_location("utils", utils_path)
utils = importlib.util.module_from_spec(spec); sys.modules["utils"] = utils; spec.loader.exec_module(utils)
t0 = time.perf_counter()
spec = importlib.util.spec_from_file_location("solution", os.path.join(zipdir, "solution.py"))
sol = importlib.util.module_from_spec(spec); sys.modules["solution"] = sol; spec.loader.exec_module(sol)
model = sol.PredictionModel(); t_load = time.perf_counter() - t0
scorer = utils.ScorerStepByStep(parquet)
t1 = time.perf_counter(); res = scorer.score(model); t_score = time.perf_counter() - t1
members = getattr(model, "members", None)
n_members = len(members) if isinstance(members, (list, tuple)) else None
n_onnx = len(glob.glob(os.path.join(zipdir, "**", "*.onnx"), recursive=True))
n_pt = len(glob.glob(os.path.join(zipdir, "**", "*.pt"), recursive=True))
parquet_obj = getattr(scorer, "parquet", None)
n_rows = int(sum(parquet_obj.metadata.row_group(i).num_rows for i in range(parquet_obj.num_row_groups))) if parquet_obj is not None else int(len(scorer.dataset))
score = float(res.get("weighted_pearson", res.get("mean_r2")))
out = {"score": score, "wp": res.get("weighted_pearson"), "t0": res.get("t0"), "t1": res.get("t1"),
       "selected_rows": res.get("selected_rows"), "mean_r2": res.get("mean_r2"), "result": res,
       "n_rows": n_rows, "load_s": t_load, "score_s": t_score, "us_per_call": t_score / max(n_rows, 1) * 1e6,
       "members": n_members, "onnx_files": n_onnx, "pt_files": n_pt, "backend_reported": str(getattr(model, "backend", "?"))}
print("REPLAY_JSON " + json.dumps(out, default=float))
'''


def _is_wnn33(data_path: Path) -> bool:
    """Detecta el esquema WNN33 leyendo sólo metadata del parquet."""
    return "is_scored" in pq.ParquetFile(data_path).schema_arrow.names


def _make_slice(data_path: Path, out_dir: Path, max_seq: int) -> Path:
    """Escribe sólo los primeros row groups y conserva el esquema original."""
    source = pq.ParquetFile(data_path)
    out = out_dir / "slice.parquet"
    writer = pq.ParquetWriter(out, source.schema_arrow)
    try:
        for group in range(min(max_seq, source.num_row_groups)):
            writer.write_table(source.read_row_group(group, use_threads=False))
    finally:
        writer.close()
    return out


def main():
    """Ejecuta el scorer oficial en un proceso hermético sobre los row groups solicitados."""
    parser = argparse.ArgumentParser()
    parser.add_argument("zip")
    parser.add_argument("--data", required=True)
    parser.add_argument("--max-seq", type=int, default=20)
    parser.add_argument("--utils", default=None, help="utils.py oficial; por defecto WNN33")
    parser.add_argument("--expect-members", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=54.0)
    parser.add_argument("--assume-test-seq", type=int, default=1970)
    args = parser.parse_args()
    zip_path, data_path = Path(args.zip).resolve(), Path(args.data).resolve()
    utils_path = Path(args.utils).resolve() if args.utils else (DEFAULT_UTILS if _is_wnn33(data_path) else WNN1_UTILS)
    tmp = Path(tempfile.mkdtemp(prefix="wnn_replay_"))
    zipdir = tmp / "zip"; zipdir.mkdir()
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(zipdir)
    sliced = _make_slice(data_path, tmp, args.max_seq)
    boot = tmp / "boot.py"; boot.write_text(BOOT)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    command = [sys.executable, "-I", str(boot), str(zipdir), str(utils_path), str(sliced)]
    result = subprocess.run(command, capture_output=True, text=True, env=env, cwd=str(zipdir))
    tail = "\n".join((result.stdout + "\n" + result.stderr).strip().splitlines()[-25:])
    line = next((line for line in result.stdout.splitlines() if line.startswith("REPLAY_JSON ")), None)
    if result.returncode != 0 or line is None:
        print("REPLAY FALLÓ (así fallaría en el contenedor oficial). Cola de salida:\n" + tail)
        return 1
    output = json.loads(line[len("REPLAY_JSON "):])
    ok = True
    projected_calls = args.assume_test_seq * 20_000
    budget_us = 3_600 * 1e6 / projected_calls
    projected = output["us_per_call"] * projected_calls / 1e6 / 60
    print(f"[hermético] solution aislada | utils={utils_path.name} | backend={output['backend_reported']}")
    print(f"[miembros] {output['members']} en model.members | {output['onnx_files']} ONNX | {output['pt_files']} PT")
    if args.expect_members is not None and output["members"] != args.expect_members:
        print(f"FALLA: se esperaban {args.expect_members} miembros y hay {output['members']}"); ok = False
    score_name = "WP global" if output["wp"] is not None else "R²"
    print(f"[oficial] {score_name}: {output['score']:.5f} ({output['n_rows']} filas; selected_rows={output['selected_rows']})")
    print(f"[metric] t0={output['t0']} | t1={output['t1']} | weighted_pearson={output['wp']} | selected_rows={output['selected_rows']}")
    print(f"[tiempo] carga {output['load_s']:.2f} s | {output['us_per_call']:.2f} µs/llamada | {projected_calls/1e6:.1f} M llamadas | presupuesto {budget_us:.1f} µs | proyección {projected:.1f} min")
    if projected > args.max_minutes:
        print("FALLA: proyección por encima del límite"); ok = False
    print("RESULTADO:", "OK" if ok else "FALLA")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
