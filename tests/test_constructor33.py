import torch

from alfa_connectome.train_wnn33 import _batch_loss, _pcgrad_combine, _target_batch_loss


def test_pcgrad_synthetic_negative_cosine_removes_conflict():
    left = [torch.tensor([1.0, 0.0])]
    right = [torch.tensor([-1.0, 0.0])]
    for order in ((0, 1), (1, 0)):
        combined = _pcgrad_combine(left, right, order=order)[0]
        assert torch.equal(combined, torch.zeros(2))


def test_pcgrad_target_loss_includes_distillation():
    pred = torch.zeros((1, 4, 2), requires_grad=True)
    target = torch.ones((1, 4, 2))
    teacher = torch.full((1, 4, 2), 2.0)
    mask = torch.ones((1, 4), dtype=torch.bool)
    t0 = _target_batch_loss(
        pred, target, mask, "wmse", 0, teacher=teacher, distill_alpha=0.8,
        sequence_loss="per_sequence_wmse",
    )
    expected = _batch_loss(
        pred[..., :1], target[..., :1], mask, "wmse", teacher=teacher[..., :1],
        distill_alpha=0.8, sequence_loss="per_sequence_wmse",
    )
    assert torch.equal(t0, expected)
