"""
realtime/backends.py

Model backends for the live detector: `predict(log_mel, low_freq_ratio)
-> footstep probability`. ONNX Runtime is what the Pi uses; the PyTorch
backend is for laptop testing with a .pt checkpoint. Each imports its
runtime lazily, so the Pi never needs torch.
"""

import os
from typing import Optional, Tuple

import numpy as np


def _softmax_footstep(logits: np.ndarray) -> float:
    z = logits - np.max(logits)
    e = np.exp(z)
    return float(e[1] / e.sum())


class OnnxPredictor:
    """One reused InferenceSession with preallocated inputs. A 430k-parameter
    CNN per 300 ms needs few threads; more only adds scheduling overhead."""

    def __init__(self, onnx_path: str, use_aux: bool, threads: Optional[int] = None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = threads if threads else min(2, os.cpu_count() or 1)
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        self.input_names = [i.name for i in inputs]
        self.output_name = self.session.get_outputs()[0].name
        self.use_aux = use_aux and len(inputs) > 1
        self._x: Optional[np.ndarray] = None
        self._aux = np.zeros((1, 1), dtype=np.float32)

    def __call__(self, log_mel: np.ndarray, low_freq_ratio: float) -> float:
        if self._x is None or self._x.shape[2:] != log_mel.shape:
            self._x = np.empty((1, 1) + log_mel.shape, dtype=np.float32)
        self._x[0, 0] = log_mel
        feed = {self.input_names[0]: self._x}
        if self.use_aux:
            self._aux[0, 0] = low_freq_ratio
            feed[self.input_names[1]] = self._aux
        return _softmax_footstep(self.session.run([self.output_name], feed)[0][0])


class TorchPredictor:
    """PyTorch checkpoint backend (laptop only)."""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        import torch
        from models.cnn import load_checkpoint
        self.torch = torch
        self.device = torch.device(device)
        self.model, self.ckpt = load_checkpoint(checkpoint_path, self.device)

    def config(self) -> dict:
        """The checkpoint's preprocessing parameters in model_config.json layout."""
        c = self.ckpt
        return {"sample_rate": c["sample_rate"], "duration_sec": c["duration_sec"],
                "mel_params": c["mel_params"], "dc_removal": c.get("dc_removal", False),
                "use_aux_features": c["model_arch"].get("use_aux_features", False),
                "decision": c.get("decision")}

    def __call__(self, log_mel: np.ndarray, low_freq_ratio: float) -> float:
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(log_mel)[None, None].to(self.device)
            aux = torch.tensor([[low_freq_ratio]], dtype=torch.float32, device=self.device)
            logits = self.model(x, aux if self.model.use_aux_features else None)
            return float(torch.softmax(logits, dim=1)[0, 1])


def load_onnx_with_config(onnx_path: str, config_path: Optional[str],
                          threads: Optional[int] = None) -> Tuple[OnnxPredictor, dict]:
    """ONNX model + its model_config.json (default: <model>_config.json, then
    model_config.json in the same folder)."""
    import json
    candidates = [config_path] if config_path else [
        os.path.splitext(onnx_path)[0] + "_config.json",
        os.path.join(os.path.dirname(onnx_path) or ".", "model_config.json")]
    for path in candidates:
        if path and os.path.exists(path):
            with open(path) as f:
                cfg = json.load(f)
            break
    else:
        raise SystemExit(f"Model config not found (tried {candidates}); pass --config.")
    return OnnxPredictor(onnx_path, cfg.get("use_aux_features", False), threads), cfg
