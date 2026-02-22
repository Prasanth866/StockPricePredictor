"""
ONNX Export & Quantization for TimeXer
=======================================

Exports the trained PyTorch model to ONNX format with dynamic axes,
then applies INT8 quantization for CPU inference optimization.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from backend.model.timexer import TimeXer, TimeXerConfig


def export_to_onnx(
    model: TimeXer,
    config: TimeXerConfig,
    output_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """
    Export a trained TimeXer model to ONNX format.

    Args:
        model: Trained TimeXer model
        config: Model configuration
        output_path: Path to save the .onnx file
        opset_version: ONNX opset version

    Returns:
        Path to the saved ONNX model
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()

    # Create dummy inputs matching expected shapes
    batch_size = 1
    dummy_endo = torch.randn(batch_size, config.seq_len, config.n_endo_vars)
    dummy_exo = torch.randn(batch_size, config.seq_len, config.n_exo_vars)

    # Define dynamic axes for variable batch size
    dynamic_axes = {
        "x_endo": {0: "batch_size"},
        "x_exo": {0: "batch_size"},
        "forecast": {0: "batch_size"},
    }

    torch.onnx.export(
        model,
        (dummy_endo, dummy_exo),
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["x_endo", "x_exo"],
        output_names=["forecast"],
        dynamic_axes=dynamic_axes,
    )

    return output_path


def quantize_onnx(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
) -> Path:
    """
    Apply dynamic INT8 quantization to an ONNX model.

    Uses dynamic quantization which is best for models where
    activations vary significantly (time series data).

    Args:
        input_path: Path to the full-precision ONNX model
        output_path: Path for the quantized model (default: adds _quantized suffix)

    Returns:
        Path to the quantized ONNX model
    """
    from onnxruntime.quantization import quantize_dynamic, QuantType

    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.with_stem(input_path.stem + "_quantized")
    output_path = Path(output_path)

    quantize_dynamic(
        model_input=str(input_path),
        model_output=str(output_path),
        weight_type=QuantType.QInt8,
    )

    return output_path


def validate_onnx_export(
    pytorch_model: TimeXer,
    onnx_path: str | Path,
    config: TimeXerConfig,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> bool:
    """
    Validate ONNX export by comparing outputs with PyTorch model.

    Args:
        pytorch_model: Original PyTorch model
        onnx_path: Path to exported ONNX model
        config: Model configuration
        atol: Absolute tolerance for comparison
        rtol: Relative tolerance for comparison

    Returns:
        True if outputs match within tolerance
    """
    import onnxruntime as ort

    pytorch_model.eval()

    # Create test inputs
    x_endo = torch.randn(2, config.seq_len, config.n_endo_vars)
    x_exo = torch.randn(2, config.seq_len, config.n_exo_vars)

    # PyTorch inference
    with torch.no_grad():
        pytorch_out = pytorch_model(x_endo, x_exo).numpy()

    # ONNX inference
    session = ort.InferenceSession(str(onnx_path))
    onnx_out = session.run(
        None,
        {
            "x_endo": x_endo.numpy(),
            "x_exo": x_exo.numpy(),
        },
    )[0]

    # Compare
    return bool(np.allclose(pytorch_out, onnx_out, atol=atol, rtol=rtol))


def compute_model_hash(model: TimeXer) -> str:
    """
    Compute a SHA-256 hash of model parameters for version tracking.

    This hash uniquely identifies a trained model checkpoint and is
    stored alongside predictions for full reproducibility.
    """
    hasher = hashlib.sha256()
    for param in model.parameters():
        hasher.update(param.data.cpu().numpy().tobytes())
    return hasher.hexdigest()[:16]
