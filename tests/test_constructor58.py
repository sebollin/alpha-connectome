from __future__ import annotations

import numpy as np
import torch

from alfa_connectome.models.gru import Stride4GRUForecaster, stride4_block_features
from alfa_connectome.train_wnn33 import export_onnx


def test_stride4_block_features_uses_last_row_and_train_defined_aggregates():
    values = torch.zeros((1, 8, 112), dtype=torch.float32)
    values[:, 3, :] = 7.0
    values[:, 4:8, 22:44] = 2.0
    values[:, 4:8, 48:52] = torch.tensor([[[1.0, -2.0, 3.0, -4.0]]]).expand(1, 4, 4)
    result = stride4_block_features(values)
    assert result.shape == (1, 2, 120)
    assert torch.equal(result[0, 0, :112], values[0, 3])
    assert torch.equal(result[0, 1, :112], values[0, 7])
    # i0: volume mean=2, volume sum=176, |dv| mean=2.5, signed dv sum=-8.
    assert torch.allclose(result[0, 1, 112:116], torch.tensor([2.0, 176.0, 2.5, -8.0]))


def test_stride4_future_perturbation_is_causal_and_control_activates():
    torch.manual_seed(5801)
    model = Stride4GRUForecaster(d_model=8, n_layers=2).eval()
    features = torch.randn((1, 16, 112))
    before, _ = model(features)
    perturbed = features.clone()
    perturbed[:, 8:] += 100.0
    after, _ = model(perturbed)
    # Rows 0..7 depend on no row >= 8; rows 8 onward include the positive control.
    assert torch.allclose(before[:, :8], after[:, :8], atol=1e-6, rtol=1e-6)
    assert float((before[:, 8:] - after[:, 8:]).abs().max()) > 1e-5


def test_stride4_block_step_exports_and_matches_pytorch(tmp_path):
    torch.manual_seed(5802)
    model = Stride4GRUForecaster(d_model=8, n_layers=2).eval()
    path = tmp_path / "stride4.onnx"
    export_onnx(
        model,
        path,
        {"competition": "wnn33", "architecture": "wnn33_stride4"},
        cell="explicit",
        separate_states=True,
    )
    import onnxruntime as ort

    raw = torch.randn((1, 4, 112))
    block = stride4_block_features(raw)
    h0 = torch.zeros((2, 1, 8), dtype=torch.float32)
    expected, expected_h = model.step(block[:, 0], h0)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outputs = session.run(
        None,
        {
            "features": block[:, 0].numpy(),
            "h0_0": h0[0].numpy(),
            "h0_1": h0[1].numpy(),
        },
    )
    actual = outputs[0]
    actual_h = np.stack(outputs[1:], axis=0)
    np.testing.assert_allclose(actual, expected.detach().numpy(), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(actual_h, expected_h.detach().numpy(), atol=2e-5, rtol=2e-5)
