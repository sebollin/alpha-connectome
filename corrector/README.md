# Tree corrector / Corrector de árboles

**English.** These are the reference scripts used to build the LightGBM corrector that sits on top of the GRU (see README § 4.2).
They are included as written during the competition. Paths such as the `C47` and `C45_PREDS` caches in `comun48.py` point to the
original working folders and must be adapted before running.

1. `predecir_oof.py`: out-of-fold predictions of the student on train, one model per fold, plus predictions on valid.
2. `preparar_filas.py`: builds the training rows (459 causal features: the student output S, its differences at lags 1/8/64, its EMA,
   current x, x at lags 8/64/256, and the position in the sequence) with metric-aligned weights.
3. `ajuste_final48.py`: fits 800 depth-3 trees per target on train OOF + all scored valid rows. It exports a branch-free
   `tree_fast.onnx` and checks it against LightGBM.
4. `armar_paquete.py`: assembles the submission (GRU graph + corrector + `solution.py`).

**Español.** Estos son los scripts de referencia con los que se armó el corrector LightGBM que va encima de la GRU (README § 4.2).
Están tal como quedaron durante la competencia. Las rutas de caché de `comun48.py` apuntan a las carpetas de trabajo originales y hay
que adaptarlas antes de correrlos. El orden es `predecir_oof.py` → `preparar_filas.py` → `ajuste_final48.py` → `armar_paquete.py`.
