"""Arma la carpeta de un paquete alumno + corrector de árboles (``submissions/<nombre>/``) a partir de un grafo ya construido.

    python armar_paquete.py --name NOMBRE --graph GRAFO.onnx --corrector TREE_FAST.onnx [--descripcion TEXTO] [--root RAIZ]

Copia ``submissions/template_corrector/solution.py``, deja el grafo en ``weights/`` (si no está ya ahí) y el corrector en
``corrector/tree_fast.onnx``, y escribe ``MODEL.md`` con la procedencia (sha256 y metadata del grafo y del corrector). Verifica que el
grafo cumpla lo que el corrector necesita: salida ``member_predictions`` (1, 2, 2) sii el corrector tiene 469 features. Después
correr ``make package`` y el smoke (lo hace ``empaquetar_final_lstmgru.sh``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import onnx


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--corrector", required=True)
    ap.add_argument("--descripcion", default="")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
    a = ap.parse_args()
    root = Path(a.root)
    pkg = root / "submissions" / a.name
    (pkg / "weights").mkdir(parents=True, exist_ok=True)
    (pkg / "corrector").mkdir(exist_ok=True)
    graph = Path(a.graph)
    dst_graph = pkg / "weights" / graph.name
    if graph.resolve() != dst_graph.resolve():
        shutil.copy(graph, dst_graph)
    others = [p for p in (pkg / "weights").glob("*.onnx") if p.resolve() != dst_graph.resolve()]
    if others:
        raise SystemExit(f"weights/ tiene otros ONNX: {others}")
    shutil.copy(root / "submissions/template_corrector/solution.py", pkg / "solution.py")
    shutil.copy(a.corrector, pkg / "corrector" / "tree_fast.onnx")
    g = onnx.load(str(dst_graph))
    c = onnx.load(str(pkg / "corrector" / "tree_fast.onnx"))
    gmeta = {p.key: p.value for p in g.metadata_props}
    cmeta = {p.key: p.value for p in c.metadata_props}
    n_features = int(c.graph.input[0].type.tensor_type.shape.dim[1].dim_value)
    outs = [o.name for o in g.graph.output]
    has_members = outs[-1] == "member_predictions"
    if (n_features == 469) != has_members:
        raise SystemExit(f"corrector de {n_features} features con un grafo que {'sí' if has_members else 'no'} expone member_predictions")
    if "member_predictions" in outs:
        text = (pkg / "solution.py").read_text()
        if "MEMBER_OUTPUT" not in text:
            raise SystemExit("la plantilla template_corrector de este checkout no soporta member_predictions (falta el constructor 46)")
    members = json.loads(gmeta.get("fusion_members", "[]"))
    lines = [f"# {a.name}", ""]
    if a.descripcion:
        lines += [a.descripcion, ""]
    lines += [
        "## Alumno",
        f"- `weights/{dst_graph.name}` ({dst_graph.stat().st_size} bytes, sha256 `{sha(dst_graph)}`), arquitectura "
        f"`{gmeta.get('architecture')}`, cuantización `{gmeta.get('quantization')}`, miembros `{gmeta.get('ensemble_n')}`, salidas {outs}.",
    ]
    for m in members:
        lines.append(f"  - miembro {m['index']}: `{m['label']}` (sha256 `{m['sha256'][:16]}…`, {m.get('architecture')}, "
                     f"seed {m.get('seed')}, init `{m.get('init_checkpoint')}`)")
    if "ensemble_members" in gmeta and not members:
        lines.append(f"  - miembros (sha256 de model.pt): {gmeta['ensemble_members']}")
    lines += [
        "",
        "## Corrector",
        f"- `corrector/tree_fast.onnx` (sha256 `{sha(pkg / 'corrector' / 'tree_fast.onnx')}`): {n_features} features, "
        f"{int(cmeta.get('n_trees', 0)) // 2} árboles por target (tablas sin ramas), γ = {cmeta.get('gamma', '?')}, a = {cmeta.get('affine_a')}, b = {cmeta.get('affine_b')}.",
        f"- Ajuste: {cmeta.get('fit_set')} ({cmeta.get('fit_rows')} filas), S = {cmeta.get('student_for_fit')}, "
        f"{cmeta.get('lgb_rounds')} rondas, lr {cmeta.get('lgb_learning_rate')}.",
    ]
    if n_features == 469:
        lines.append(f"- Columnas por miembro: {cmeta.get('member_features')}; miembros en el ajuste: {cmeta.get('members_for_fit')}.")
    lines += ["", "Solución: `submissions/template_corrector` (numpy + onnxruntime). Marcador: wnn33.", ""]
    (pkg / "MODEL.md").write_text("\n".join(lines))
    print(f"paquete armado en {pkg}")


if __name__ == "__main__":
    main()
