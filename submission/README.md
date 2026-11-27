# Final submission / Envío final

**English.** This folder is the exact package that was scored. It was submission 81, final (private) score **0.670513**, public
0.661932.

| File | What it is |
|---|---|
| `solution.py` | `PredictionModel` used by the official scorer. It runs the student GRU in ONNX Runtime, one thread, step by step with state. It then applies the tree corrector, which is compiled to C at start-up with `gcc` and `ctypes`, falls back to numba and then to numpy, and is self-checked against the reference evaluation. |
| `weights/kd1_final_all_vemph_s50_explicit_int8.onnx` | Student GRU 256×2, int8 (sha256 `d8a82022…63fa`) |
| `corrector/tree_fast.onnx` | 800 depth-3 trees per target over 459 causal features, stored as branch-free tables (sha256 `c2e96848…ba6d`). Output: `clip(a + b·S + γ·r̂, ±2)` with γ = 0.5 |

To run it, zip the folder contents and use the official scorer from the competition starter pack (`utils.py`, not included).

**Español.** Esta carpeta es el paquete exacto que se evaluó. Fue el envío 81, con puntaje final (privado) **0,670513** y público
0,661932.

- **`solution.py`:** la GRU corre en ONNX Runtime, paso a paso y con estado.
- **El corrector:** se compila en C al iniciar, cae a numba y a numpy si hace falta, y se autoverifica contra la evaluación de
  referencia.
- **Cómo correrlo:** hay que comprimir el contenido de la carpeta y usar el evaluador oficial del *starter pack* (`utils.py`, no
  incluido).
