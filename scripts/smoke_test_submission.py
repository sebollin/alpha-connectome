#!/usr/bin/env python
"""Prueba de humo de un zip de envío: contrato, determinismo, R² parcial y presupuesto de tiempo.

    python scripts/smoke_test_submission.py submissions/template.zip --data <parquet> --max-seq 10 --threads 1

Sale con código 1 si falla el contrato, si dos corridas difieren o si la proyección supera --max-minutes.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alfa_connectome.data import load_sequences  # noqa: E402
from alfa_connectome.evaluate import _pushd, load_solution  # noqa: E402
from alfa_connectome.scoring import StepwiseScorer, project_minutes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _is_wnn33(path: str | Path) -> bool:
    """Detecta si el parquet tiene la máscara ``is_scored`` del contrato WNN33."""
    return "is_scored" in pq.ParquetFile(path).schema_arrow.names


def _smoke_wnn33(args) -> int:
    """Ejecuta dos replays oficiales aislados y comprueba score, determinismo y estructura ONNX."""
    command = [sys.executable, str(ROOT / "scripts/replay_oficial.py"), str(Path(args.zip).resolve()),
               "--data", str(Path(args.data).resolve()), "--max-seq", str(args.max_seq),
               "--utils", str(ROOT / "data/raw/wnn33/wnn_connectome_starterpack/utils.py"),
               "--max-minutes", str(args.max_minutes), "--assume-test-seq", str(args.assume_test_seq)]
    if args.expect_members is not None:
        command += ["--expect-members", str(args.expect_members)]
    runs = []
    for _ in range(2):
        result = subprocess.run(command, capture_output=True, text=True)
        print(result.stdout, end="")
        if result.returncode != 0:
            print(result.stderr, end="")
            print("RESULTADO: FALLA")
            return 1
        runs.append(next((line for line in result.stdout.splitlines() if line.startswith("[oficial]")), ""))
    if runs[0] != runs[1]:
        print("FALLA: el score oficial cambió entre dos subprocesos")
        return 1
    print("[determinismo] score oficial idéntico en dos subprocesos herméticos")
    print("RESULTADO: OK")
    return 0


def main():
    """Ejecuta el smoke hermético WNN33 o conserva la regresión del scorer WNN1 para parquets antiguos."""
    p = argparse.ArgumentParser()
    p.add_argument("zip")
    p.add_argument("--data", required=True)
    p.add_argument("--max-seq", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-minutes", type=float, default=54.0)
    p.add_argument("--assume-test-seq", type=int, default=1970)
    p.add_argument("--expect-backend", default=None, help="string auto-reportado por la solución (informativo)")
    p.add_argument("--expect-members", type=int, default=None, help="conteo ESTRUCTURAL: len(model.members) y archivos .pt del zip")
    a = p.parse_args()

    if _is_wnn33(a.data):
        return _smoke_wnn33(a)

    a.zip = str(Path(a.zip).resolve())
    a.data = str(Path(a.data).resolve())
    data = load_sequences(a.data)
    model, sol_dir = load_solution(a.zip, threads=a.threads, hermetic=True)
    backend = getattr(model, "backend", "?")
    print(f"backend: {backend} (hermético: no importó el paquete de desarrollo)")
    ok = True
    if a.expect_backend and backend != a.expect_backend:
        print(f"FALLA: backend esperado {a.expect_backend}, cargado {backend}")
        ok = False
    members = getattr(model, "members", None)
    n_members = len(members) if isinstance(members, (list, tuple)) else None
    n_pt = len(list(Path(sol_dir).rglob("*.pt")))
    print(f"[miembros] {n_members} en model.members | {n_pt} archivos .pt en el zip")
    if a.expect_members is not None and (n_members != a.expect_members or n_pt != a.expect_members):
        print(f"FALLA: se esperaban {a.expect_members} miembros/.pt")
        ok = False
    print("nota: la hermeticidad en proceso se esquiva con imports perezosos; el gate definitivo es scripts/replay_oficial.py")
    gm = Path(sol_dir) / "gru_model.py"
    if gm.exists():
        canon = Path(__file__).resolve().parents[1] / "src/alfa_connectome/models/gru.py"
        if gm.read_bytes() != canon.read_bytes():
            print("FALLA: gru_model.py del zip difiere de src/alfa_connectome/models/gru.py (zip reempaquetado a mano o copia vieja)")
            ok = False
        else:
            print("[gru_model.py] idéntico a la copia canónica")

    scorer = StepwiseScorer(data, max_sequences=a.max_seq)
    with _pushd(sol_dir):
        r1 = scorer.score(model)
    print(f"[contrato] OK: {r1['n_predictions']} predicciones válidas en {scorer.n_sequences} secuencias")
    print(f"[R²] medio sobre esas secuencias: {r1['mean_r2']:.4f}")

    # determinismo: nueva instancia, 2 secuencias
    model2, _ = load_solution(a.zip, threads=a.threads, hermetic=True)
    sc2 = StepwiseScorer(data, max_sequences=min(2, a.max_seq))
    with _pushd(sol_dir):
        ra = sc2.score(model2)
        model3, _ = load_solution(a.zip, threads=a.threads, hermetic=True)
        rb = sc2.score(model3)
    diff = float(np.abs(ra["predictions"] - rb["predictions"]).max())
    print(f"[determinismo] máx |Δ| entre dos corridas: {diff:.2e} {'OK' if diff == 0 else 'FALLA'}")
    ok &= diff == 0

    mins = project_minutes(r1["ms_per_call"], a.assume_test_seq, data.seq_len)
    mins1500 = project_minutes(r1["ms_per_call"], 1500, data.seq_len)
    print(f"[tiempo] {r1['ms_per_call']:.3f} ms/llamada → {mins:.1f} min para {a.assume_test_seq} secuencias ({mins1500:.1f} min para 1500) | límite {a.max_minutes:.0f}")
    if mins > a.max_minutes:
        print("FALLA: proyección por encima del límite")
        ok = False
    print("RESULTADO:", "OK" if ok else "FALLA")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
