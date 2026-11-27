from pathlib import Path

import numpy as np
import torch

from alfa_connectome.models.gru import ExplicitWNN33GRUForecaster, WNN33GRUForecaster
from alfa_connectome.train_wnn33 import _shift_input_features, export_onnx, quantize_onnx_int8


STATS = [
    "spread_mean_i0", "spread_sd_i0", "spread_mean_i1", "spread_sd_i1",
    "midrange_delta_sd_lag1", "midrange_delta_sd_lag16", "midrange_zero_frac",
    "trade_volume_mean_i0", "midrange_min_abs_delta_i0",
]


def _context(inject="both"):
    return {"stats": STATS, "inject": inject}


def test_no_new_keys_is_bitwise_equal_and_zero_warmup_is_identity():
    x = torch.randn(2, 120, 112)
    torch.manual_seed(34)
    baseline = WNN33GRUForecaster(d_model=16).eval()(x)[0]
    torch.manual_seed(34)
    warmup = WNN33GRUForecaster(d_model=16, warmup_context=_context()).eval()(x)[0]
    assert torch.equal(baseline, warmup)


def test_book_features_native_explicit_and_forward_step():
    torch.manual_seed(34)
    x = torch.randn(2, 120, 112)
    model = WNN33GRUForecaster(d_model=16, book_features=True).eval()
    full = model(x)[0]
    hidden = None
    pieces = []
    for index in range(x.shape[1]):
        prediction, hidden = model.step(x[:, index], hidden)
        pieces.append(prediction)
    assert torch.allclose(full, torch.stack(pieces, dim=1), atol=2e-6, rtol=2e-6)
    explicit = ExplicitWNN33GRUForecaster.from_native(model).eval()
    prediction, _ = explicit.step(x[:, 0], torch.zeros(2, 2, 16))
    reference, _ = model.step(x[:, 0])
    assert torch.allclose(prediction, reference, atol=2e-6, rtol=2e-6)


def test_warmup_context_state_forward_step_and_positive_control():
    torch.manual_seed(34)
    x = torch.randn(2, 120, 112)
    model = WNN33GRUForecaster(d_model=16, warmup_context=_context()).eval()
    full = model(x)[0]
    hidden = None
    warmup_state = None
    pieces = []
    for index in range(x.shape[1]):
        prediction, hidden, warmup_state = model.step(x[:, index], hidden, warmup_state=warmup_state)[:3]
        pieces.append(prediction)
    assert warmup_state.shape == (2, 32)
    assert torch.allclose(full, torch.stack(pieces, dim=1), atol=2e-6, rtol=2e-6)
    with torch.no_grad():
        model.warmup_h0[-1].bias.fill_(0.02)
    changed = model(x)[0]
    assert torch.isfinite(changed).all()
    assert torch.any((changed[:, 99:] - full[:, 99:]).abs() > 1e-6)


def test_explicit_fp32_and_int8_are_finite(tmp_path):
    torch.manual_seed(34)
    model = WNN33GRUForecaster(d_model=8, warmup_context=_context("film")).eval()
    fp32 = Path(tmp_path) / "model.onnx"
    int8 = Path(tmp_path) / "model_int8.onnx"
    export_onnx(model, fp32, {}, cell="explicit", separate_states=True)
    quantize_onnx_int8(fp32, int8, {})
    assert fp32.exists() and int8.exists()
    import onnxruntime as ort

    session = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    inputs = {item.name: np.zeros(item.shape, dtype=np.float32) for item in session.get_inputs()}
    outputs = session.run(None, inputs)
    assert all(np.isfinite(value).all() for value in outputs)


def test_input_shift_drops_last_k_targets():
    x = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
    shifted = _shift_input_features(x, 2)
    assert torch.equal(shifted[:, :-2], x[:, 2:])
    assert torch.equal(shifted[:, -2:], torch.zeros(2, 2, 3))
