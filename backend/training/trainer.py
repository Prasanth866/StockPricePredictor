"""
Rolling-Window Re-training Pipeline
=====================================

Implements walk-forward training with configurable:
  - Training window size (W)
  - Validation window size (V)
  - Step size (S)

Each window produces a new model checkpoint evaluated on
the subsequent out-of-sample period.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import pytorch_lightning as pl
import torch
from loguru import logger
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from backend.data.dataset import TimeXerDataset
from backend.model.lightning_module import TimeXerLightningModule
from backend.model.timexer import TimeXerConfig
from backend.model.onnx_export import compute_model_hash


@dataclass
class TrainingWindow:
    """Spec for a single training window."""
    window_id: int
    train_start: int    # Index into data
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


@dataclass
class TrainingResult:
    """Result from a single training window."""
    window_id: int
    model_hash: str
    best_val_loss: float
    checkpoint_path: str
    train_epochs: int


def generate_rolling_windows(
    data_length: int,
    train_size: int = 756,    # ~3 years of trading days
    val_size: int = 126,      # ~6 months
    test_size: int = 63,      # ~3 months
    step_size: int = 63,      # Roll forward by ~3 months
) -> list[TrainingWindow]:
    """
    Generate rolling window specifications.

    Args:
        data_length: Total number of data points
        train_size: Training window size (in data points)
        val_size: Validation window size
        test_size: Test window size
        step_size: Step size for rolling forward

    Returns:
        List of TrainingWindow objects
    """
    windows = []
    window_id = 0
    start = 0

    while start + train_size + val_size + test_size <= data_length:
        window = TrainingWindow(
            window_id=window_id,
            train_start=start,
            train_end=start + train_size,
            val_start=start + train_size,
            val_end=start + train_size + val_size,
            test_start=start + train_size + val_size,
            test_end=min(start + train_size + val_size + test_size, data_length),
        )
        windows.append(window)
        window_id += 1
        start += step_size

    logger.info(f"Generated {len(windows)} rolling windows from {data_length} data points")
    return windows


def train_single_window(
    window: TrainingWindow,
    data: pd.DataFrame,
    endo_cols: list[str],
    exo_cols: list[str],
    model_config: TimeXerConfig,
    target_col: str = "log_return_1d",
    max_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    output_dir: str = "artifacts/models",
    seed: int = 42,
) -> TrainingResult:
    """
    Train the model on a single rolling window.

    Args:
        window: Training window spec
        data: Full feature matrix
        endo_cols: Endogenous feature columns
        exo_cols: Exogenous feature columns
        model_config: TimeXer configuration
        target_col: Target column name
        max_epochs: Maximum training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        output_dir: Directory for checkpoints
        seed: Random seed for reproducibility

    Returns:
        TrainingResult with model hash and metrics
    """
    # Set seed for reproducibility
    pl.seed_everything(seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        f"Training window {window.window_id}: "
        f"train=[{window.train_start}:{window.train_end}], "
        f"val=[{window.val_start}:{window.val_end}]"
    )

    # Create datasets for this window
    train_data = data.iloc[window.train_start: window.train_end].reset_index(drop=True)
    val_data = data.iloc[window.val_start: window.val_end].reset_index(drop=True)

    train_ds = TimeXerDataset(
        train_data, endo_cols, exo_cols, target_col,
        model_config.seq_len, model_config.pred_len,
    )
    val_ds = TimeXerDataset(
        val_data, endo_cols, exo_cols, target_col,
        model_config.seq_len, model_config.pred_len,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
    )

    # Create Lightning module
    module = TimeXerLightningModule(
        config=model_config,
        learning_rate=learning_rate,
        max_steps=max_epochs * len(train_loader),
    )

    # Callbacks
    checkpoint_name = f"timexer_w{window.window_id}"
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(output_path),
        filename=checkpoint_name,
        monitor="val/loss",
        mode="min",
        save_top_k=1,
    )
    early_stop_cb = EarlyStopping(
        monitor="val/loss",
        patience=5,
        mode="min",
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint_cb, early_stop_cb],
        enable_progress_bar=True,
        log_every_n_steps=10,
        deterministic=True,
    )

    # Train
    trainer.fit(module, train_loader, val_loader)

    # Compute model hash
    model_hash = compute_model_hash(module.model)

    return TrainingResult(
        window_id=window.window_id,
        model_hash=model_hash,
        best_val_loss=float(checkpoint_cb.best_model_score or 0.0),
        checkpoint_path=str(checkpoint_cb.best_model_path or ""),
        train_epochs=trainer.current_epoch,
    )


def train_rolling(
    data: pd.DataFrame,
    endo_cols: list[str],
    exo_cols: list[str],
    model_config: TimeXerConfig,
    target_col: str = "log_return_1d",
    train_size: int = 756,
    val_size: int = 126,
    test_size: int = 63,
    step_size: int = 63,
    max_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    output_dir: str = "artifacts/models",
    seed: int = 42,
) -> list[TrainingResult]:
    """
    Run full rolling-window training pipeline.

    Returns:
        List of TrainingResult objects, one per window
    """
    windows = generate_rolling_windows(
        len(data), train_size, val_size, test_size, step_size,
    )

    results = []
    for window in windows:
        result = train_single_window(
            window, data, endo_cols, exo_cols, model_config,
            target_col, max_epochs, batch_size, learning_rate,
            output_dir, seed,
        )
        results.append(result)
        logger.info(
            f"Window {window.window_id}: val_loss={result.best_val_loss:.6f}, "
            f"hash={result.model_hash}"
        )

    return results
