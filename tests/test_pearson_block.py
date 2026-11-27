import numpy as np
import torch

from alfa_connectome.metric import pearson_block_score_torch, wp_by_sequence
from alfa_connectome.models.gru import WNN33GRUForecaster
from alfa_connectome.train_wnn33 import _pearson_block_two_pass


def _truncated_forward(model, x, chunk):
    h = None
    outputs = []
    for start in range(0, x.shape[1], chunk):
        out, h = model(x[:, start : start + chunk], h)
        outputs.append(out)
        h = h.detach()
    return torch.cat(outputs, dim=1)


def test_two_pass_gradient_and_loss_match_global_truncated_graph():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    model = WNN33GRUForecaster(n_features=3, d_model=5, n_layers=1, n_outputs=2).double()
    x = torch.randn(3, 400, 3, dtype=torch.float64)
    target = torch.randn(3, 400, 2, dtype=torch.float64).clamp(-2, 2)
    mask = torch.ones(3, 400, dtype=torch.bool)
    mask[:, :7] = False

    pred = _truncated_forward(model, x, 100)
    direct_loss = 1.0 - pearson_block_score_torch(pred, target, mask).mean()
    direct_grads = torch.autograd.grad(direct_loss, tuple(model.parameters()))
    expected_wp = wp_by_sequence(pred.detach().numpy(), target.numpy(), mask.numpy())

    for parameter in model.parameters():
        parameter.grad = None
    two_pass_loss, info = _pearson_block_two_pass(model, x, target, mask, 100)
    actual_grads = [parameter.grad.detach().clone() for parameter in model.parameters()]

    np.testing.assert_allclose(two_pass_loss, np.mean(1.0 - expected_wp), atol=1e-6, rtol=1e-6)
    assert info["eligible_blocks"] == 3
    for expected, actual in zip(direct_grads, actual_grads):
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-6, atol=1e-9)


def test_block_wp_is_not_mean_of_offset_chunks():
    y = np.tile(np.asarray([-1.0, 1.0], dtype=np.float32), 200)
    offsets = np.repeat(np.asarray([-0.5, 0.5, -0.25, 0.25], dtype=np.float32), 100)
    target = np.stack([y, -y], axis=1)[None]
    pred = np.stack([y + offsets, -y + offsets], axis=1)[None]
    mask = np.ones((1, len(y)), dtype=bool)
    block = wp_by_sequence(pred, target, mask)[0]
    chunks = [wp_by_sequence(pred[:, start : start + 100], target[:, start : start + 100], mask[:, start : start + 100])[0] for start in range(0, len(y), 100)]
    assert np.isfinite(block)
    assert abs(block - float(np.mean(chunks))) > 1e-4
