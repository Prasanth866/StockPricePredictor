"""
ONNX Runtime Inference Engine
==============================

Production inference engine using quantized ONNX model.
Optimized for CPU with configurable thread counts.
Target latency: <100ms per inference.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from loguru import logger


class OnnxInferenceEngine:
    """
    High-performance inference engine for TimeXer ONNX models.

    Loads a quantized ONNX model and provides fast CPU inference
    with session-level optimizations.

    Usage:
        engine = OnnxInferenceEngine("model.onnx")
        forecast = engine.predict(x_endo, x_exo)
    """

    def __init__(
        self,
        model_path: str | Path,
        intra_op_threads: int = 4,
        inter_op_threads: int = 2,
    ):
        """
        Initialize the inference engine.

        Args:
            model_path: Path to ONNX model file
            intra_op_threads: Threads for parallelism within operators
            inter_op_threads: Threads for parallelism between operators
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        # Configure session for CPU performance
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_op_threads
        sess_options.inter_op_num_threads = inter_op_threads
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.enable_cpu_mem_arena = True
        sess_options.enable_mem_pattern = True

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        # Cache input/output names
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        logger.info(
            f"Loaded ONNX model from {self.model_path} "
            f"(inputs: {self.input_names}, outputs: {self.output_names})"
        )

    def predict(
        self,
        x_endo: np.ndarray,
        x_exo: np.ndarray,
    ) -> np.ndarray:
        """
        Run inference on input data.

        Args:
            x_endo: Endogenous input [B, seq_len, n_endo_vars], float32
            x_exo:  Exogenous input [B, seq_len, n_exo_vars], float32

        Returns:
            forecast: [B, pred_len, n_endo_vars], predicted returns
        """
        # Ensure float32
        x_endo = x_endo.astype(np.float32)
        x_exo = x_exo.astype(np.float32)

        t0 = time.perf_counter()

        outputs = self.session.run(
            self.output_names,
            {
                self.input_names[0]: x_endo,
                self.input_names[1]: x_exo,
            },
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        if latency_ms > 100:
            logger.warning(f"Inference latency {latency_ms:.1f}ms exceeds 100ms target")
        else:
            logger.debug(f"Inference latency: {latency_ms:.1f}ms")

        return outputs[0]

    def predict_single(
        self,
        x_endo: np.ndarray,
        x_exo: np.ndarray,
    ) -> np.ndarray:
        """
        Convenience method for single-sample inference.

        Args:
            x_endo: [seq_len, n_endo_vars]
            x_exo:  [seq_len, n_exo_vars]

        Returns:
            forecast: [pred_len, n_endo_vars]
        """
        return self.predict(
            x_endo[np.newaxis, ...],
            x_exo[np.newaxis, ...],
        )[0]

    def warmup(self, n_warmup: int = 3) -> float:
        """
        Warm up the inference engine and return average latency.

        Args:
            n_warmup: Number of warmup iterations

        Returns:
            Average latency in milliseconds
        """
        # Get input shapes from model metadata
        input_shapes = {}
        for inp in self.session.get_inputs():
            shape = [s if isinstance(s, int) else 1 for s in inp.shape]
            input_shapes[inp.name] = np.random.randn(*shape).astype(np.float32)

        latencies = []
        for _ in range(n_warmup):
            t0 = time.perf_counter()
            self.session.run(self.output_names, input_shapes)
            latencies.append((time.perf_counter() - t0) * 1000)

        avg_latency = sum(latencies) / len(latencies)
        logger.info(f"Warmup complete. Average latency: {avg_latency:.1f}ms")
        return avg_latency

    @property
    def model_metadata(self) -> dict:
        """Return model metadata from ONNX session."""
        meta = self.session.get_modelmeta()
        return {
            "description": meta.description,
            "domain": meta.domain,
            "graph_name": meta.graph_name,
            "producer_name": meta.producer_name,
            "version": meta.version,
        }


# ── Singleton pattern for API usage ──────────────────────────────────

_engine: Optional[OnnxInferenceEngine] = None


def get_inference_engine(model_path: Optional[str | Path] = None) -> OnnxInferenceEngine:
    """
    Get or create the singleton inference engine.

    Args:
        model_path: Path to ONNX model (required on first call)

    Returns:
        The inference engine instance
    """
    global _engine
    if _engine is None:
        if model_path is None:
            raise ValueError("model_path required for first initialization")
        _engine = OnnxInferenceEngine(model_path)
    return _engine
