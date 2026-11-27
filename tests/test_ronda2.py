"""Regresiones de la ronda 2 (refutación del protocolo, 2026-09-10)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from alfa_connectome.data import fold_indices, load_sequences, make_folds, training_arrays
from alfa_connectome.models.baselines import PersistenceModel
from alfa_connectome.models.gru import CausalGRUForecaster, save_checkpoint
from alfa_connectome.oof import load_oof, r2_concat, sequence_stats, validate_oof
from alfa_connectome.package import build_zip
from alfa_connectome.scoring import StepwiseScorer

ROOT = Path(__file__).resolve().parents[1]


def _write_oof(d, data, folds, f, Y, M, feature_names=None, extra_seq=None, train_ids=None):
    _, va = fold_indices(data, folds, f)
    ids = list(data.seq_ids[va]) + ([extra_seq] if extra_seq is not None else [])
    rows = [list(data.seq_ids).index(s) for s in ids]
    d.mkdir(parents=True, exist_ok=True)
    tr = np.array(train_ids if train_ids is not None else [s for s in data.seq_ids if s not in ids and folds["fold_of_seq"][int(s)] != -1])
    np.savez_compressed(d / "oof.npz", seq_ids=np.array(ids), pred=Y[rows].astype(np.float32), mask=M[rows], fold=np.array(f),
                        feature_names=np.array(feature_names or data.feature_names), train_seq_ids=tr)


def test_oof_rejects_feature_order_missing_fold_and_holdout(synthetic_parquet, tmp_path):
    data = load_sequences(synthetic_parquet, dtype=np.float64)
    folds = make_folds(data.seq_ids, 2, 1, holdout_frac=1 / 3)  # 4 dev, 2 holdout
    X, Y, M = training_arrays(data)
    # orden de features distinto → error
    _write_oof(tmp_path / "a0", data, folds, 0, Y, M, feature_names=list(reversed(data.feature_names)))
    oof, metas = load_oof([tmp_path / "a0"])
    with pytest.raises(ValueError, match="orden de features"):
        validate_oof(data, oof, metas, folds)
    # falta un fold → cobertura incompleta
    _write_oof(tmp_path / "b0", data, folds, 0, Y, M)
    oof, metas = load_oof([tmp_path / "b0"])
    with pytest.raises(ValueError, match="cobertura OOF incompleta"):
        validate_oof(data, oof, metas, folds)
    # secuencia del holdout dentro de la OOF → error
    hold = [s for s, v in folds["fold_of_seq"].items() if v == -1][0]
    _write_oof(tmp_path / "c0", data, folds, 0, Y, M, extra_seq=hold)
    _write_oof(tmp_path / "c1", data, folds, 1, Y, M)
    oof, metas = load_oof([tmp_path / "c0", tmp_path / "c1"])
    with pytest.raises(ValueError, match="holdout externo dentro de la OOF"):
        validate_oof(data, oof, metas, folds)
    # entrenó con el holdout → error
    _write_oof(tmp_path / "d0", data, folds, 0, Y, M, train_ids=[hold])
    _write_oof(tmp_path / "d1", data, folds, 1, Y, M)
    oof, metas = load_oof([tmp_path / "d0", tmp_path / "d1"])
    with pytest.raises(ValueError, match="entrenó con .* holdout"):
        validate_oof(data, oof, metas, folds)
    # todo bien → pasa
    _write_oof(tmp_path / "e0", data, folds, 0, Y, M)
    _write_oof(tmp_path / "e1", data, folds, 1, Y, M)
    oof, metas = load_oof([tmp_path / "e0", tmp_path / "e1"])
    validate_oof(data, oof, metas, folds)


def test_r2_concat_is_stable_with_large_offsets(synthetic_parquet, tmp_path):
    from sklearn.metrics import r2_score

    data = load_sequences(synthetic_parquet, dtype=np.float64)
    data.X += 1e8  # medias enormes: la forma sum2 − sum²/n colapsa sin centrado
    folds = make_folds(data.seq_ids, 2, 1, holdout_frac=0.0)
    X, Y, M = training_arrays(data)
    rng = np.random.default_rng(0)
    ys, ps = [], []
    for f in (0, 1):
        _, va = fold_indices(data, folds, f)
        pred = Y[va] + rng.normal(scale=1.0, size=Y[va].shape)
        d = tmp_path / f"r{f}"; d.mkdir()
        np.savez_compressed(d / "oof.npz", seq_ids=data.seq_ids[va], pred=pred.astype(np.float64), mask=M[va], fold=np.array(f),
                            feature_names=np.array(data.feature_names), train_seq_ids=np.array([]))
        ys.append(Y[va][M[va]]); ps.append(pred[M[va]])
    oof, _ = load_oof([tmp_path / "r0", tmp_path / "r1"])
    ours = r2_concat(sequence_stats(data, oof))
    ref = r2_score(np.concatenate(ys), np.concatenate(ps), multioutput="raw_values")
    np.testing.assert_allclose(ours, ref, atol=1e-6)


def test_delayed_output_mutation_is_detected(synthetic_parquet):
    class DelayedMutator(PersistenceModel):
        def __init__(self):
            super().__init__(); self.last = None

        def predict(self, dp):
            out = super().predict(dp)
            if self.last is not None:
                self.last[:] = np.asarray(dp.state, dtype=np.float32)  # escribe el target real en la salida anterior
            if out is not None:
                out = np.array(out, copy=True); self.last = out
            return out

    with pytest.raises(ValueError, match="cambió después"):
        StepwiseScorer(synthetic_parquet).score(DelayedMutator())


def test_package_positive_whitelist_and_artifacts(tmp_path):
    d = tmp_path / "sol"; d.mkdir(); (d / "weights").mkdir()
    (d / "solution.py").write_text("class PredictionModel:\n    def predict(self, dp):\n        return None\n")
    m = CausalGRUForecaster(n_features=3, d_model=4, n_layers=1)
    save_checkpoint(m, d / "weights" / "m.pt", data_path="data/raw/custom/train.parquet")  # ruta neutra
    with pytest.raises(RuntimeError, match="procedencia no reconocida"):
        build_zip(d, tmp_path / "a.zip")
    save_checkpoint(m, d / "weights" / "m.pt", data_path="data/raw/wnn33/train.parquet")
    build_zip(d, tmp_path / "b.zip")
    np.savez(d / "weights" / "extra.npz", w=np.zeros(3))  # pesos fuera de .pt
    with pytest.raises(RuntimeError, match="no permitido sin --allow-artifact"):
        build_zip(d, tmp_path / "c.zip")
    build_zip(d, tmp_path / "d.zip", allow_artifacts=["weights/extra.npz"])
    manifest = json.loads((d / "MANIFEST.json").read_text())
    paths = {e["path"]: e for e in manifest["files"]}
    assert paths["weights/extra.npz"]["provenance"].startswith("NO VERIFICADA")
    assert paths["weights/m.pt"]["data_path"].endswith("wnn33/train.parquet")


def test_replay_oficial_blocks_lazy_package_import(tmp_path, synthetic_parquet):
    import zipfile

    d = tmp_path / "sol"; d.mkdir()
    (d / "solution.py").write_text(
        "import numpy as np\nclass PredictionModel:\n    backend = 'gru_ensemble[5]'\n    members = [1, 2, 3, 4, 5]\n"
        "    def predict(self, dp):\n        from alfa_connectome.models.gru import load_checkpoint  # import perezoso\n"
        "        return None if not dp.need_prediction else np.zeros(4, dtype=np.float32)\n")
    z = tmp_path / "lazy.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(d / "solution.py", "solution.py")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/replay_oficial.py"), str(z), "--data", str(synthetic_parquet), "--max-seq", "2"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "import bloqueado" in r.stdout
    # solución honesta (EWMA) pasa, y el conteo estructural desmiente un backend auto-reportado
    (d / "solution.py").write_text(
        "import numpy as np\nclass PredictionModel:\n    backend = 'gru_ensemble[5]'\n    members = []\n"
        "    def predict(self, dp):\n        return None if not dp.need_prediction else np.zeros(4, dtype=np.float32)\n")
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(d / "solution.py", "solution.py")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/replay_oficial.py"), str(z), "--data", str(synthetic_parquet), "--max-seq", "2", "--expect-members", "5"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "se esperaban 5 miembros" in r.stdout
    r = subprocess.run([sys.executable, str(ROOT / "scripts/replay_oficial.py"), str(z), "--data", str(synthetic_parquet), "--max-seq", "2"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "RESULTADO: OK" in r.stdout


def test_patience_zero_stops_at_first_non_improvement(tmp_path, synthetic_parquet):
    import yaml
    from alfa_connectome import train as T

    folds = tmp_path / "folds.json"
    from alfa_connectome.data import make_folds, save_folds
    data = load_sequences(synthetic_parquet)
    save_folds(make_folds(data.seq_ids, 2, 0, holdout_frac=0.0), folds)
    cfg = {"model": {"d_model": 8, "n_layers": 1, "dropout": 0.0, "n_heads": 1, "residual": False},
           "train": {"epochs": 6, "batch_size": 4, "lr": 0.0, "weight_decay": 0.0, "clip_grad": 1.0, "warmup_frac": 0.1, "patience": 0, "select": "last", "seed": 1}}
    cfgp = tmp_path / "cfg.yaml"; cfgp.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    T.main(["--data", str(synthetic_parquet), "--folds", str(folds), "--fold", "0", "--config", str(cfgp), "--out", str(out), "--device", "cpu"])
    n_epochs = sum(1 for _ in open(out / "log.jsonl"))
    assert n_epochs == 2  # época 1 mejora desde -inf; época 2 no mejora (lr=0) → para


def test_include_holdout_with_fold_is_an_error(tmp_path, synthetic_parquet):
    import yaml
    from alfa_connectome import train as T
    from alfa_connectome.data import make_folds, save_folds

    data = load_sequences(synthetic_parquet)
    folds = tmp_path / "folds.json"; save_folds(make_folds(data.seq_ids, 2, 0, holdout_frac=1 / 3), folds)
    cfg = {"model": {"d_model": 8, "n_layers": 1}, "train": {"epochs": 1, "batch_size": 4, "lr": 1e-3, "weight_decay": 0.0, "seed": 1}}
    cfgp = tmp_path / "cfg.yaml"; cfgp.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="include-holdout"):
        T.main(["--data", str(synthetic_parquet), "--folds", str(folds), "--fold", "0", "--include-holdout", "--config", str(cfgp), "--out", str(tmp_path / "r"), "--device", "cpu"])
    # reentreno final: deja rastro en el checkpoint y borra artefactos viejos
    out = tmp_path / "final"; out.mkdir(); (out / "oof.npz").write_bytes(b"viejo")
    T.main(["--data", str(synthetic_parquet), "--folds", str(folds), "--fold", "all", "--include-holdout", "--config", str(cfgp), "--out", str(out), "--device", "cpu"])
    assert not (out / "oof.npz").exists()
    ck = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    assert ck["includes_holdout"] is True and len(ck["train_seq_ids"]) == data.n_seq
    with pytest.raises(SystemExit, match="patience debe ser"):
        cfg["train"]["patience"] = 0.5; cfgp.write_text(yaml.safe_dump(cfg))
        T.main(["--data", str(synthetic_parquet), "--folds", str(folds), "--fold", "0", "--config", str(cfgp), "--out", str(tmp_path / "r2"), "--device", "cpu"])
