import json
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch
import yaml

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster
from alfa_connectome.train_wnn33 import _apply_parameter_freeze, _batch_loss, export_onnx, quantize_onnx_int8


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _run(session, features):
    hidden = np.zeros((2, 1, 8), dtype=np.float32)
    predictions = []
    for row in features:
        value, hidden = session.run(None, {"features": row[None], "h0": hidden})
        predictions.append(np.asarray(value, dtype=np.float32).reshape(2))
    return np.stack(predictions)


@torch.no_grad()
def test_without_head_key_is_bitwise_equal():
    torch.manual_seed(3101)
    plain = WNN33GRUForecaster(n_features=6, d_model=8, n_layers=2, n_outputs=2).eval()
    torch.manual_seed(3101)
    explicit_default = WNN33GRUForecaster(
        n_features=6, d_model=8, n_layers=2, n_outputs=2, head=None
    ).eval()
    x = torch.randn(1, 17, 6)
    p0, h0 = plain(x)
    p1, h1 = explicit_default(x)
    assert torch.equal(p0, p1)
    assert torch.equal(h0, h1)
    assert plain.config == explicit_default.config
    assert list(plain.state_dict()) == list(explicit_default.state_dict())
    state0 = state1 = None
    for row in x[0]:
        q0, state0 = plain.step(row[None], state0)
        q1, state1 = explicit_default.step(row[None], state1)
        assert torch.equal(q0, q1)
        assert torch.equal(state0, state1)


@torch.no_grad()
def test_factorized_forward_step_explicit_onnx_and_int8(tmp_path):
    torch.manual_seed(3102)
    model = WNN33GRUForecaster(n_features=6, d_model=8, n_layers=2, n_outputs=2, head="factorized").eval()
    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    x = torch.randn(1, 31, 6)
    native_pred, native_h = model(x)
    h = None
    steps = []
    for row in x[0]:
        value, h = model.step(row[None], h)
        steps.append(value[0])
    torch.testing.assert_close(native_pred[0], torch.stack(steps), atol=1e-6, rtol=1e-6)
    explicit_h = torch.zeros((2, 1, 8))
    explicit_steps = []
    for row in x[0]:
        value, explicit_h = explicit.step(row[None], explicit_h)
        explicit_steps.append(value[0])
    torch.testing.assert_close(torch.stack(explicit_steps), torch.stack(steps), atol=1e-6, rtol=1e-6)
    assert model.config["head"] == "factorized"
    assert model.head_parameter_count == 3 * (8 * 2 + 2)

    native_path = tmp_path / "factorized_native.onnx"
    fp32_path = tmp_path / "factorized_explicit.onnx"
    int8_path = tmp_path / "factorized_explicit_int8.onnx"
    export_onnx(model, native_path, {"competition": "wnn33"}, cell="native")
    export_onnx(model, fp32_path, {"competition": "wnn33"}, cell="explicit")
    quantize_onnx_int8(fp32_path, int8_path)
    ort_native = _run(_session(native_path), x[0].numpy())
    ort_fp32 = _run(_session(fp32_path), x[0].numpy())
    ort_int8 = _run(_session(int8_path), x[0].numpy())
    np.testing.assert_allclose(ort_native, native_pred[0].numpy(), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(ort_fp32, native_pred[0].numpy(), atol=2e-5, rtol=2e-5)
    assert np.isfinite(ort_int8).all()
    np.testing.assert_allclose(ort_int8, ort_fp32, atol=0.03, rtol=0.03)


def test_factorized_head_initializes_from_old_linear():
    torch.manual_seed(3103)
    source = WNN33GRUForecaster(n_features=6, d_model=8, n_layers=2, n_outputs=2).eval()
    target = WNN33GRUForecaster(n_features=6, d_model=8, n_layers=2, n_outputs=2, head="factorized").eval()
    target_state = target.state_dict()
    for name, value in source.state_dict().items():
        if name in target_state and target_state[name].shape == value.shape:
            target_state[name] = value.detach().clone()
    target.load_state_dict(target_state)
    target.initialize_factorized_from_linear(source.head)
    x = torch.randn(1, 4, 6)
    with torch.no_grad():
        old, _ = source(x)
        new, _ = target(x)
    assert torch.isfinite(new).all()
    assert torch.equal(torch.sign(old), torch.sign(new))


def test_train_freeze_prefix_is_respected():
    model = WNN33GRUForecaster(n_features=6, d_model=8, n_layers=2, n_outputs=2, head="factorized")
    _apply_parameter_freeze(model, ["gru"], 0, 0)
    assert all(not parameter.requires_grad for name, parameter in model.named_parameters() if name.startswith("gru."))
    assert all(parameter.requires_grad for name, parameter in model.named_parameters() if name.startswith("head."))
    _apply_parameter_freeze(model, ["gru"], 1, 0)
    assert all(not parameter.requires_grad for name, parameter in model.named_parameters() if name.startswith("gru."))
    _apply_parameter_freeze(model, ["gru"], 1, 1)
    assert all(not parameter.requires_grad for name, parameter in model.named_parameters() if name.startswith("gru."))


def test_sign_bce_is_optional_and_weighted():
    pred = torch.zeros((1, 4, 2), requires_grad=True)
    target = torch.tensor([[[1.0, -1.0], [2.0, -2.0], [0.0, 1.0], [-1.0, 1.0]]])
    mask = torch.ones((1, 4), dtype=torch.bool)
    sign_logits = torch.zeros_like(pred, requires_grad=True)
    loss = _batch_loss(
        pred, target, mask, "wmse", sign_logits=sign_logits, sign_bce_weight=0.25
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert sign_logits.grad is not None and torch.isfinite(sign_logits.grad).all()


def test_factorized_cpu_smoke(tmp_path):
    config = {
        "model": {
            "architecture": "wnn33_direct_gru",
            "d_model": 8,
            "n_layers": 2,
            "dropout": 0.0,
            "n_heads": 1,
            "residual": False,
            "head": "factorized",
        },
        "train": {
            "tbptt": 2000,
            "batch_size": 1,
            "num_workers": 0,
            "lr": 0.0002,
            "weight_decay": 0.0001,
            "clip_grad": 1.0,
            "warmup_frac": 0.0,
            "loss": "wmse",
            "loss_steps": "all",
            "sequence_loss": "per_sequence_wmse",
            "epochs": 1,
            "seed": 111,
            "schedule": "onecycle",
            "schedule_epochs": 1,
            "max_batches": 0,
            "freeze": ["gru"],
        },
    }
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    output = tmp_path / "smoke"
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    command = [
        sys.executable,
        "-m",
        "alfa_connectome.train_wnn33",
        "--data",
        "data/raw/wnn33/wnn_connectome_starterpack/datasets/train.parquet",
        "--folds",
        "configs/folds_wnn33.json",
        "--fold",
        "all",
        "--config",
        str(config_path),
        "--out",
        str(output),
        "--train-limit",
        "1",
        "--device",
        "cpu",
        "--max-batches",
        "0",
    ]
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["model_config"]["head"] == "factorized"
    assert (output / "model.onnx").exists()
