import numpy as np
import onnx
import torch

from alfa_connectome.models.gru import BatchedEnsembleGRU, ExplicitWNN33GRUForecaster, WNN33GRUForecaster
from alfa_connectome.train_wnn33 import _batch_loss, quantize_onnx_int8


@torch.no_grad()
def test_batched_and_folded_ensemble_match_members_for_2000_steps():
    models = []
    for seed in (11, 12, 13):
        torch.manual_seed(seed)
        models.append(WNN33GRUForecaster(6, 8, 2, 2).eval())
    explicit = [ExplicitWNN33GRUForecaster.from_native(model).eval() for model in models]
    rng = np.random.default_rng(19)
    for folded in (False, True):
        ensemble = BatchedEnsembleGRU(explicit, folded=folded).eval()
        hidden = torch.zeros((2, 3, 8))
        member_hidden = [torch.zeros((2, 1, 8)) for _ in models]
        max_error = 0.0
        for _ in range(2000):
            features = torch.from_numpy(rng.normal(size=(1, 6)).astype(np.float32))
            prediction, hidden = ensemble(features, hidden)
            individual = []
            for index, model in enumerate(models):
                value, member_hidden[index] = model.step(features, member_hidden[index])
                individual.append(value)
            expected = torch.stack(individual).mean(dim=0)
            max_error = max(max_error, float((prediction - expected).abs().max()))
        assert max_error <= 1e-5


@torch.no_grad()
def test_batched_matmuls_are_quantized(tmp_path):
    models = []
    for seed in (21, 22):
        torch.manual_seed(seed)
        models.append(WNN33GRUForecaster(6, 8, 2, 2).eval())
    ensemble = BatchedEnsembleGRU(
        [ExplicitWNN33GRUForecaster.from_native(model).eval() for model in models]
    ).eval()
    fp32 = tmp_path / "batched.onnx"
    int8 = tmp_path / "batched_int8.onnx"
    torch.onnx.export(
        ensemble,
        (torch.zeros((1, 6)), torch.zeros((2, 2, 8))),
        str(fp32),
        input_names=["features", "h0"],
        output_names=["prediction", "h1"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    quantize_onnx_int8(fp32, int8)
    graph = onnx.load(int8)
    assert sum(node.op_type == "MatMulInteger" for node in graph.graph.node) == 5
    assert sum(node.op_type == "DynamicQuantizeLinear" for node in graph.graph.node) == 5


def test_distillation_loss_controls_and_alpha_zero():
    pred = torch.tensor([[[0.2, -0.4], [0.7, 0.1], [-0.3, 0.5]]])
    target = torch.tensor([[[0.5, -0.2], [0.8, 0.2], [-0.1, 0.4]]])
    teacher_same = target.clone()
    teacher_constant = torch.full_like(target, 1.25)
    mask = torch.tensor([[True, True, False]])
    plain = _batch_loss(pred, target, mask, "wmse")
    assert torch.equal(plain, _batch_loss(pred, target, mask, "wmse", teacher=teacher_constant, distill_alpha=0.0))
    torch.testing.assert_close(
        plain,
        _batch_loss(pred, target, mask, "wmse", teacher=teacher_same, distill_alpha=1.0),
    )
    changed = _batch_loss(pred, target, mask, "wmse", teacher=teacher_constant, distill_alpha=1.0)
    assert not torch.equal(plain, changed)
