import json
import subprocess
import sys

import numpy as np
import pytest


def test_comparacion_pareada_sintetica(tmp_path):
    np.savez(tmp_path / "a.npz", seq_ids=np.array([1, 2, 3, 4]), wp=np.array([0.1, 0.2, np.nan, 0.4]))
    np.savez(tmp_path / "b.npz", seq_ids=np.array([1, 2, 3, 4]), wp=np.array([0.2, 0.1, 0.5, 0.5]))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"per_seq": {"1": 0.0, "2": 0.2, "3": 0.4, "4": None}}))
    result = subprocess.run(
        [sys.executable, "scripts/comparar_pareado.py", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--baseline", str(baseline)],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    comparison = report["comparacion"]
    assert comparison["n_pareadas"] == 3
    assert comparison["delta_medio"] == pytest.approx(1 / 30)
    assert comparison["fraccion_secuencias_mejora"] == 2 / 3
    assert report["contra_baseline"]["b"]["n_pareadas"] == 3
