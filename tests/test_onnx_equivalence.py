import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from alfa_connectome.models.gru import WNN33GRUForecaster


class _Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model

    def forward(self, features, h0):
        return self.model.step(features, h0)


def _options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.use_per_session_threads = True
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


@torch.no_grad()
def test_forward_step_onnx_equivalence_300_steps(tmp_path):
    torch.manual_seed(4)
    model = WNN33GRUForecaster(n_features=6, d_model=8, n_layers=2, n_outputs=2).eval()
    rng = np.random.default_rng(8)
    x = torch.from_numpy(rng.normal(size=(1, 300, 6)).astype(np.float32))
    batch_pred, _ = model(x)
    h = None; step_pred = []
    for t in range(300):
        value, h = model.step(x[:, t], h)
        step_pred.append(value)
    step_pred = torch.stack(step_pred, dim=1)
    torch.testing.assert_close(batch_pred, step_pred, atol=1e-4, rtol=1e-4)
    path = tmp_path / "model.onnx"
    torch.onnx.export(_Wrapper(model), (x[:, 0], torch.zeros((2, 1, 8))), str(path), input_names=["features", "h0"],
                      output_names=["prediction", "h1"], opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), sess_options=_options(), providers=["CPUExecutionProvider"])
    h_np = np.zeros((2, 1, 8), dtype=np.float32)
    ort_pred = []
    for t in range(300):
        value, h_np = session.run(None, {"features": x[:, t].numpy(), "h0": h_np})
        ort_pred.append(value)
    ort_pred = np.concatenate(ort_pred, axis=0)
    np.testing.assert_allclose(ort_pred, step_pred.numpy().reshape(300, 2), atol=1e-4, rtol=1e-4)
