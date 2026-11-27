"""Empaqueta una carpeta de solución en un zip válido y verifica el contrato mínimo.

    python -m alfa_connectome.package submissions/mi_solucion --out submissions/mi_solucion.zip

Chequeos: ``solution.py`` en la raíz, clase ``PredictionModel`` con método ``predict``, sin ``__pycache__``
ni archivos ocultos, copia automática de ``gru_model.py`` si ``solution.py`` lo importa y falta, y **rechazo de pesos
entrenados con datos de desarrollo** (checkpoints cuyo ``data_path`` contiene ``wnn1`` o que se llaman ``smoke*``):
las reglas prohíben datos externos y ese es el error más caro posible. ``--allow-dev-weights`` lo permite para pruebas.
"""
from __future__ import annotations

import argparse
import ast
import shutil
import zipfile
from pathlib import Path

EXCLUDE_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", ".pytest_cache"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".DS_Store"}


def check_solution_file(sol: Path) -> None:
    tree = ast.parse(sol.read_text())
    classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    if "PredictionModel" not in classes:
        raise ValueError("solution.py no define la clase PredictionModel")
    methods = {n.name for n in classes["PredictionModel"].body if isinstance(n, ast.FunctionDef)}
    if "predict" not in methods:
        raise ValueError("PredictionModel no tiene método predict")


def ensure_gru_module(sol_dir: Path) -> None:
    """Copia ``models/gru.py`` como ``gru_model.py`` si falta O si difiere: una copia vieja dentro del zip es un
    modelo distinto del que se validó (revisión externa)."""
    text = (sol_dir / "solution.py").read_text()
    # La plantilla WNN33 es ONNX-only; la copia legacy sólo se activa cuando hay checkpoints .pt históricos.
    dst = sol_dir / "gru_model.py"
    if "gru_model" not in text or (not dst.exists() and not any(sol_dir.rglob("*.pt"))):
        return
    src = Path(__file__).parent / "models" / "gru.py"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copy(src, dst)
        print(f"sincronizado {src.name} → {dst}")


DEV_DATA_MARKERS = ("wnn1", "predictorium", "wnn-lob", "synthetic", "noise")
COMPETITION_MARKER = "wnn33"  # sólo pasan checkpoints entrenados con data/raw/wnn33/...
ACCEPTED_METRIC_MARKERS = {"global_wp", "weighted_pearson", "wp"}
ALLOWED_SUFFIXES = {".py", ".pt", ".onnx", ".md", ".txt", ".gitkeep"}
ALLOWED_NAMES = {"MANIFEST.json", ".gitkeep"}  # .gitkeep no tiene sufijo para pathlib


def check_dev_weights(sol_dir: Path, allow: bool = False, marker: str = COMPETITION_MARKER) -> list[str]:
    """Lista blanca POSITIVA: cada ``.pt`` debe declarar un ``data_path`` que contenga ``marker``. Cualquier otra cosa
    (sin procedencia, ruta neutra, marcadores de desarrollo, nombre ``smoke*``) se rechaza salvo ``allow``.
    La ronda 2 mostró que una lista negra por strings se esquiva con ``data/raw/custom/``."""
    suspicious = []
    for w in sorted(sol_dir.rglob("*.pt")):
        reason = None
        if w.stem.lower().startswith("smoke"):
            reason = "nombre smoke*"
        else:
            try:
                import torch

                payload = torch.load(w, map_location="cpu", weights_only=False)
                dp = str(payload.get("data_path", "")).lower() if isinstance(payload, dict) else ""
                if not dp:
                    reason = "sin procedencia (checkpoint sin data_path): no se puede probar que no use datos externos"
                else:
                    hit = next((m for m in DEV_DATA_MARKERS if m in dp), None)
                    if hit:
                        reason = f"data_path contiene '{hit}' ({payload.get('data_path')})"
                    elif marker.lower() not in dp:
                        reason = f"procedencia no reconocida: data_path='{payload.get('data_path')}' no contiene '{marker}'"
            except Exception as e:  # pragma: no cover - checkpoint ilegible
                reason = f"checkpoint ilegible ({e})"
        if reason:
            suspicious.append(f"{w.relative_to(sol_dir)}: {reason}")
    if suspicious and not allow:
        raise RuntimeError(
            "Pesos sin procedencia verificable o entrenados con datos de DESARROLLO dentro de la solución (las reglas prohíben datos externos):\n  "
            + "\n  ".join(suspicious)
            + "\nQuitarlos, o pasar --allow-dev-weights sólo para pruebas locales."
        )
    for s_ in suspicious:
        print(f"ADVERTENCIA (permitido por --allow-dev-weights): {s_}")
    return suspicious


def check_onnx_weights(sol_dir: Path, allow: bool = False) -> list[str]:
    """Exige ``metadata_props['competition'] == 'wnn33'`` y rechaza pesos marcados como desarrollo."""
    suspicious = []
    hard_fail = []
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - el entorno de envío sí incluye ONNX
        if list(sol_dir.rglob("*.onnx")):
            raise RuntimeError("no se puede verificar ONNX sin el paquete onnx") from exc
        return suspicious
    for weight in sorted(sol_dir.rglob("*.onnx")):
        reason = None
        try:
            model = onnx.load(str(weight), load_external_data=False)
            metadata = {item.key: item.value for item in model.metadata_props}
            if metadata.get("competition") != COMPETITION_MARKER:
                reason = "sin marcador metadata_props competition=wnn33"
                hard_fail.append(f"{weight.relative_to(sol_dir)}: {reason}")
            metric = metadata.get("metric_specification", metadata.get("metric"))
            if metric and metric not in ACCEPTED_METRIC_MARKERS:
                reason = f"marcador de métrica no reconocido: {metric}"
            elif metadata.get("development", "").lower() in {"1", "true", "yes"} or weight.stem.lower().startswith("smoke"):
                reason = "peso de desarrollo"
        except Exception as exc:  # pragma: no cover - control de zip corrupto
            reason = f"ONNX ilegible ({exc})"
            hard_fail.append(f"{weight.relative_to(sol_dir)}: {reason}")
        if reason:
            suspicious.append(f"{weight.relative_to(sol_dir)}: {reason}")
    if hard_fail:
        raise RuntimeError(
            "Pesos ONNX sin metadata de procedencia obligatoria o ilegibles:\n  " + "\n  ".join(hard_fail)
        )
    if suspicious and not allow:
        raise RuntimeError(
            "Pesos ONNX sin procedencia WNN33 o marcados como DESARROLLO:\n  "
            + "\n  ".join(suspicious)
            + "\nQuitarlos, o pasar --allow-dev-weights sólo para pruebas locales."
        )
    for item in suspicious:
        print(f"ADVERTENCIA (permitido por --allow-dev-weights): {item}")
    return suspicious


def check_artifacts(sol_dir: Path, allow_artifacts: list[str] | None = None) -> None:
    """Sólo viajan artefactos declarados: código, checkpoints ``.pt`` (con procedencia), textos y el manifiesto. Un
    ``.npz``/``.pkl``/``.onnx``/``.json`` con pesos de desarrollo pasaría el gate anterior; ahora hay que nombrarlo
    explícitamente con ``--allow-artifact`` y queda registrado en el manifiesto como no verificado."""
    allow_artifacts = set(allow_artifacts or [])
    bad = []
    for f in iter_files(sol_dir):
        rel = f.relative_to(sol_dir).as_posix()
        if rel in allow_artifacts:
            print(f"ADVERTENCIA: artefacto sin procedencia verificable permitido explícitamente: {rel}")
            continue
        if f.suffix in ALLOWED_SUFFIXES or f.name in ALLOWED_NAMES:
            if f.suffix == ".py" and f.stat().st_size > 200_000:
                bad.append(f"{rel}: módulo Python de {f.stat().st_size/1e6:.1f} MB (¿pesos embebidos?)")
            continue
        bad.append(f"{rel}: tipo de archivo no permitido sin --allow-artifact")
    if bad:
        raise RuntimeError("Artefactos no verificables en la solución:\n  " + "\n  ".join(bad))


def write_manifest(sol_dir: Path, allow_artifacts: list[str] | None = None) -> Path:
    """Escribe MANIFEST.json: sha256 y tamaño de cada archivo, y procedencia/config de cada checkpoint."""
    import hashlib
    import json

    entries = []
    for f in iter_files(sol_dir):
        if f.name == "MANIFEST.json":
            continue
        rel = f.relative_to(sol_dir).as_posix()
        e = {"path": rel, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        if f.suffix == ".pt":
            try:
                import torch

                payload = torch.load(f, map_location="cpu", weights_only=False)
                e["data_path"] = payload.get("data_path")
                e["config"] = payload.get("config")
                e["fold"] = payload.get("fold")
                e["epoch"] = payload.get("epoch")
                e["folds_file"] = payload.get("folds_file")
                e["includes_holdout"] = bool(payload.get("includes_holdout", False))
                e["n_train_seq"] = len(payload.get("train_seq_ids") or [])
            except Exception:  # pragma: no cover
                e["data_path"] = None
        elif f.suffix == ".onnx":
            try:
                import onnx

                model = onnx.load(str(f), load_external_data=False)
                e["metadata_props"] = {item.key: item.value for item in model.metadata_props}
                e["competition"] = e["metadata_props"].get("competition")
                e["development"] = e["metadata_props"].get("development", "false").lower() == "true"
                e["quantization"] = e["metadata_props"].get("quantization", "none")
                # El int8 debe poder auditarse contra el artefacto FP32 que lo originó. Para una fuente FP32,
                # su propio hash es una referencia útil y hace que todos los ONNX tengan el mismo contrato.
                e["fp32_sha256"] = e["metadata_props"].get("fp32_sha256")
                if e["quantization"] == "none" and not e["fp32_sha256"]:
                    e["fp32_sha256"] = e["sha256"]
                e["fp32_source_sha256"] = e["fp32_sha256"]
            except Exception:  # pragma: no cover
                e["metadata_props"] = None
                e["quantization"] = None
                e["fp32_sha256"] = None
                e["fp32_source_sha256"] = None
        if rel in set(allow_artifacts or []):
            e["provenance"] = "NO VERIFICADA (permitida con --allow-artifact)"
        entries.append(e)
    out = sol_dir / "MANIFEST.json"
    out.write_text(json.dumps({"files": entries}, indent=1))
    return out


def check_members(sol_dir: Path) -> None:
    """Todos los checkpoints deben compartir n_features y n_outputs; imprime el resumen de miembros."""
    weights = sorted(sol_dir.rglob("*.pt"))
    if not weights:
        onnx_weights = sorted(sol_dir.rglob("*.onnx"))
        print(f"miembros ONNX: {len(onnx_weights)}" if onnx_weights else "miembros: 0 (la plantilla devolverá ceros)")
        return
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    shapes = {}
    for w in weights:
        try:
            payload = torch.load(w, map_location="cpu", weights_only=True)
        except Exception:
            try:
                payload = torch.load(w, map_location="cpu", weights_only=False)
            except Exception as e:
                raise RuntimeError(f"checkpoint ilegible o corrupto: {w.name} ({type(e).__name__}: {e})") from e
        cfg = payload.get("model_config", payload.get("config", {})) if isinstance(payload, dict) else {}
        shapes[w.name] = (cfg.get("n_features"), cfg.get("n_outputs"), cfg.get("d_model"), cfg.get("n_layers"), cfg.get("n_heads"))
    io = {(v[0], v[1]) for v in shapes.values()}
    if len(io) > 1:
        raise RuntimeError(f"Checkpoints con dimensiones incompatibles: {shapes}")
    print(f"miembros: {len(weights)} | n_features/n_outputs {next(iter(io))} | (d_model, n_layers, n_heads): {sorted({v[2:] for v in shapes.values()})}")


def iter_files(sol_dir: Path):
    for p in sorted(sol_dir.rglob("*")):
        if p.is_dir():
            continue
        if any(part in EXCLUDE_DIRS for part in p.relative_to(sol_dir).parts):
            continue
        if p.suffix in EXCLUDE_SUFFIX or p.name.startswith("._"):
            continue
        yield p


def build_zip(sol_dir: str | Path, out: str | Path, max_mb: float = 200.0, allow_dev_weights: bool = False, marker: str = COMPETITION_MARKER, allow_artifacts: list[str] | None = None) -> Path:
    sol_dir, out = Path(sol_dir), Path(out)
    sol = sol_dir / "solution.py"
    if not sol.exists():
        raise FileNotFoundError(f"No existe {sol}")
    check_solution_file(sol)
    ensure_gru_module(sol_dir)
    check_dev_weights(sol_dir, allow=allow_dev_weights, marker=marker)
    check_onnx_weights(sol_dir, allow=allow_dev_weights)
    check_artifacts(sol_dir, allow_artifacts)
    check_members(sol_dir)
    write_manifest(sol_dir, allow_artifacts)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in iter_files(sol_dir):
            z.write(p, p.relative_to(sol_dir).as_posix())
    size_mb = out.stat().st_size / 1e6
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    if "solution.py" not in names:
        raise RuntimeError("solution.py no quedó en la raíz del zip")
    print(f"{out} ({size_mb:.1f} MB, {len(names)} archivos)")
    for n in names:
        print("  ", n)
    if size_mb > 20.0:
        raise RuntimeError(f"el zip pesa {size_mb:.2f} MB y supera el límite oficial de 20 MB")
    if size_mb > max_mb:
        raise RuntimeError(f"el zip pesa {size_mb:.2f} MB y supera el límite solicitado de {max_mb:.2f} MB")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Arma el zip de envío")
    p.add_argument("solution_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--allow-dev-weights", action="store_true", help="permite pesos entrenados con datos de desarrollo o sin procedencia (sólo pruebas)")
    p.add_argument("--marker", default=COMPETITION_MARKER, help="marcador de procedencia de checkpoints legacy (por defecto wnn33)")
    p.add_argument("--allow-artifact", action="append", default=[], help="ruta relativa de un artefacto no-.pt que se permite explícitamente (queda en el manifiesto como no verificado)")
    a = p.parse_args(argv)
    build_zip(a.solution_dir, a.out, allow_dev_weights=a.allow_dev_weights, marker=a.marker, allow_artifacts=a.allow_artifact)


if __name__ == "__main__":
    main()
