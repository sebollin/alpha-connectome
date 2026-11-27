import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from alfa_connectome.models.gru import WNN33GRUForecaster, save_checkpoint
from alfa_connectome.train_wnn33 import EMAState, _batch_loss, _bin_cross_entropy, _row_weights, export_onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensamblar_onnx import main as assemble_main  # noqa: E402


def _ort(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def test_ema_decay_zero_is_raw_and_nonzero_moves_weights():
    torch.manual_seed(1)
    model = WNN33GRUForecaster(6, 8, 2, 2)
    ema_zero = EMAState(model, 0.0)
    ema_slow = EMAState(model, 0.9)
    with torch.no_grad():
        for value in model.parameters():
            value.add_(1.0)
    ema_zero.update(model)
    ema_slow.update(model)
    assert all(torch.equal(ema_zero.shadow[name], value) for name, value in model.state_dict().items())
    assert any(not torch.equal(ema_slow.shadow[name], value) for name, value in model.state_dict().items() if value.is_floating_point())
    x = torch.randn(1, 7, 6)
    raw_prediction = model(x)[0].detach().clone()
    ema_zero.copy_to(model)
    torch.testing.assert_close(raw_prediction, model(x)[0], atol=0.0, rtol=0.0)


@torch.no_grad()
def test_ema_bank_forward_step_and_onnx_2000_steps(tmp_path):
    torch.manual_seed(2)
    model = WNN33GRUForecaster(6, 8, 2, 2, ema_bank={"proj": 3, "halflives": [4, 16], "where": "head"}).eval()
    x = torch.randn(1, 2000, 6)
    batch, _, _ = model(x)
    hidden, bank, steps = None, None, []
    for index in range(x.shape[1]):
        value, hidden, bank = model.step(x[:, index], hidden, bank)
        steps.append(value)
    torch.testing.assert_close(batch, torch.stack(steps, dim=1), atol=1e-4, rtol=1e-4)
    path = tmp_path / "bank.onnx"
    export_onnx(model, path, {"competition": "wnn33"}, cell="explicit", separate_states=True)
    session = _ort(path)
    states = [np.zeros((1, 8), np.float32), np.zeros((1, 8), np.float32)]
    banks = [np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32)]
    ort_pred = []
    for index in range(2000):
        values = session.run(None, {"features": x[:, index].numpy(), "h0_0": states[0], "h0_1": states[1], "bank0_0": banks[0], "bank0_1": banks[1]})
        ort_pred.append(values[0])
        states, banks = values[1:3], values[3:]
    np.testing.assert_allclose(np.concatenate(ort_pred), batch.numpy().reshape(2000, 2), atol=1e-4, rtol=1e-4)


def test_q_weight_alpha_zero_and_positive_control():
    mask = torch.ones((1, 4), dtype=torch.bool)
    q = torch.tensor([[0.1, 0.1, 0.1, 10.0]])
    assert _row_weights(q, mask, 0.0) is None
    pred = torch.randn(1, 4, 2)
    target = torch.randn(1, 4, 2)
    torch.testing.assert_close(_batch_loss(pred, target, mask, "wmse"), _batch_loss(pred, target, mask, "wmse", _row_weights(q, mask, 0.0)))
    weights = _row_weights(q, mask, 1.0)
    assert weights[0, 3] > weights[0, :3].max()
    torch.testing.assert_close(weights.mean(), torch.ones(()))
    weights_low_floor = _row_weights(q, mask, 1.0, q_floor=0.05)
    assert weights_low_floor[0, :3].max() < weights[0, :3].min()
    torch.testing.assert_close(weights_low_floor.mean(), torch.ones(()))


def test_bin_head_receives_gradient_and_is_retired_from_onnx(tmp_path):
    torch.manual_seed(3)
    model = WNN33GRUForecaster(6, 8, 2, 2, bin_head={"edges": 33, "weight": 0.1})
    x = torch.randn(1, 20, 6)
    y = torch.randn(1, 20, 2)
    pred, _, logits = model(x, return_aux=True)
    loss = _bin_cross_entropy(logits, y, torch.ones((1, 20), dtype=torch.bool), model.bin_edges)
    loss.backward()
    assert model.bin_head.weight.grad is not None and float(model.bin_head.weight.grad.abs().sum()) > 0.0
    path = tmp_path / "bins.onnx"
    export_onnx(model.eval(), path, {"competition": "wnn33"}, cell="explicit")
    graph = onnx.load(path)
    assert not any("bin_head" in node.name.lower() for node in graph.graph.node)
    assert pred.shape[-1] == 2


def test_single_graph_ensemble_matches_individual_average(tmp_path):
    runs = []
    models = []
    for index in range(3):
        torch.manual_seed(index + 10)
        model = WNN33GRUForecaster(112, 8, 2, 2).eval()
        models.append(model)
        run = tmp_path / f"run{index}"
        run.mkdir()
        save_checkpoint(model, run / "model.pt", data_path="data/raw/wnn33/train.parquet")
        runs.append(str(run))
    out = tmp_path / "ensemble.onnx"
    assemble_main([runs[0], runs[1], "--out", str(out)])
    session = _ort(out)
    rng = np.random.default_rng(4)
    h_ens = np.zeros((4, 1, 8), np.float32)
    h_members = [np.zeros((2, 1, 8), np.float32) for _ in range(2)]
    for _ in range(50):
        x = rng.normal(size=(1, 112)).astype(np.float32)
        pred_ens, h_ens = session.run(None, {"features": x, "h0": h_ens})
        individual = []
        for index, member in enumerate(models[:2]):
            value, hidden = member.step(torch.from_numpy(x), torch.from_numpy(h_members[index]))
            individual.append(value.detach().numpy())
            h_members[index] = hidden.detach().numpy()
        np.testing.assert_allclose(pred_ens, np.mean(individual, axis=0), atol=1e-5, rtol=1e-5)
    metadata = {item.key: item.value for item in onnx.load(out).metadata_props}
    assert metadata["ensemble_n"] == "2"
    assert json.loads(metadata["ensemble_members"]) == [hashlib.sha256(Path(runs[i], "model.pt").read_bytes()).hexdigest() for i in range(2)]
    same = tmp_path / "ensemble_same.onnx"
    assemble_main([runs[0], runs[0], "--out", str(same)])
    same_session = _ort(same)
    x = rng.normal(size=(1, 112)).astype(np.float32)
    value_same, _ = same_session.run(None, {"features": x, "h0": np.zeros((4, 1, 8), np.float32)})
    value_one, _ = models[0].step(torch.from_numpy(x), torch.zeros((2, 1, 8)))
    np.testing.assert_allclose(value_same, value_one.detach().numpy(), atol=1e-5, rtol=1e-5)
