import numpy as np
import torch

from alfa_connectome.models.gru import CausalGRUForecaster, load_checkpoint, save_checkpoint


def _model(**kw):
    torch.manual_seed(0)
    m = CausalGRUForecaster(n_features=6, d_model=16, n_layers=2, **kw)
    m.eval()
    return m


@torch.no_grad()
def test_forward_equals_step():
    for kw in ({}, {"n_heads": 3}, {"residual": True}):
        m = _model(**kw)
        x = torch.randn(2, 25, 6)
        y_batch, _ = m(x)
        h = None
        ys = []
        for t in range(25):
            y, h = m.step(x[:, t], h)
            ys.append(y)
        y_step = torch.stack(ys, dim=1)
        assert torch.allclose(y_batch, y_step, atol=1e-5), kw


@torch.no_grad()
def test_causality_future_perturbation():
    m = _model()
    x = torch.randn(1, 30, 6)
    y1, _ = m(x)
    x2 = x.clone()
    x2[:, 15:] += 3.0
    y2, _ = m(x2)
    assert torch.allclose(y1[:, :15], y2[:, :15], atol=1e-6)
    assert not torch.allclose(y1[:, 15:], y2[:, 15:])


@torch.no_grad()
def test_checkpoint_roundtrip(tmp_path):
    m = _model(n_heads=2)
    save_checkpoint(m, tmp_path / "m.pt", feature_names=[str(i) for i in range(6)])
    m2 = load_checkpoint(tmp_path / "m.pt")
    assert m2.config == m.config
    x = torch.randn(1, 10, 6)
    assert torch.allclose(m(x)[0], m2(x)[0])
