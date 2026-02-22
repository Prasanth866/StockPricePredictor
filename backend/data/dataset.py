"""
PyTorch Dataset for TimeXer
=============================

Creates sliding-window samples from the feature matrix,
producing (x_endo, x_exo, y_true) triples for training.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from loguru import logger


class TimeXerDataset(Dataset):
    """
    Sliding-window dataset for TimeXer training.

    Creates samples of:
      x_endo: [seq_len, n_endo_vars]  — endogenous features over lookback
      x_exo:  [seq_len, n_exo_vars]   — exogenous features over lookback
      y_true: [pred_len, 1]            — target log-returns to predict

    The target is the log-return for the next pred_len days
    AFTER the input window.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        endo_cols: list[str],
        exo_cols: list[str],
        target_col: str = "log_return_1d",
        seq_len: int = 96,
        pred_len: int = 5,
    ):
        """
        Args:
            data: Feature matrix DataFrame (sorted by date)
            endo_cols: Endogenous feature column names
            exo_cols: Exogenous feature column names
            target_col: Target column name (must be in endo_cols or data)
            seq_len: Input sequence length (lookback)
            pred_len: Prediction horizon length
        """
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.target_col = target_col

        # Validate columns exist
        missing_endo = [c for c in endo_cols if c not in data.columns]
        missing_exo = [c for c in exo_cols if c not in data.columns]
        if missing_endo:
            logger.warning(f"Missing endogenous columns (will zero-fill): {missing_endo}")
            for col in missing_endo:
                data[col] = 0.0
        if missing_exo:
            logger.warning(f"Missing exogenous columns (will zero-fill): {missing_exo}")
            for col in missing_exo:
                data[col] = 0.0

        # Extract numpy arrays for fast indexing
        self.endo_data = data[endo_cols].values.astype(np.float32)
        self.exo_data = data[exo_cols].values.astype(np.float32)

        # Target: log-return for next pred_len days
        target_idx = data.columns.get_loc(target_col)
        self.target_data = data.iloc[:, target_idx].values.astype(np.float32)

        # Valid sample count
        self.n_samples = len(data) - seq_len - pred_len + 1

        if self.n_samples <= 0:
            raise ValueError(
                f"Not enough data: {len(data)} rows for "
                f"seq_len={seq_len} + pred_len={pred_len}"
            )

        # Replace NaN with 0 (shouldn't exist after feature pipeline)
        self.endo_data = np.nan_to_num(self.endo_data, nan=0.0)
        self.exo_data = np.nan_to_num(self.exo_data, nan=0.0)
        self.target_data = np.nan_to_num(self.target_data, nan=0.0)

        logger.info(
            f"Created dataset: {self.n_samples} samples, "
            f"endo={self.endo_data.shape[1]} features, "
            f"exo={self.exo_data.shape[1]} features"
        )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Get a single sample.

        Returns dict with:
          x_endo: [seq_len, n_endo_vars]
          x_exo:  [seq_len, n_exo_vars]
          y_true: [pred_len, 1]
        """
        # Input window: [idx, idx + seq_len)
        x_endo = self.endo_data[idx: idx + self.seq_len]
        x_exo = self.exo_data[idx: idx + self.seq_len]

        # Target window: [idx + seq_len, idx + seq_len + pred_len)
        y_start = idx + self.seq_len
        y_end = y_start + self.pred_len
        y_true = self.target_data[y_start: y_end]

        return {
            "x_endo": torch.from_numpy(x_endo),
            "x_exo": torch.from_numpy(x_exo),
            "y_true": torch.from_numpy(y_true).unsqueeze(-1),  # [pred_len, 1]
        }


def create_dataloaders(
    data: pd.DataFrame,
    endo_cols: list[str],
    exo_cols: list[str],
    target_col: str = "log_return_1d",
    seq_len: int = 96,
    pred_len: int = 5,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders with chronological split.

    IMPORTANT: No shuffling of time series data. Train/val/test
    are contiguous periods to prevent data leakage.

    Args:
        data: Feature matrix DataFrame
        endo_cols: Endogenous feature columns
        exo_cols: Exogenous feature columns
        target_col: Target column
        seq_len: Input sequence length
        pred_len: Prediction horizon
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        batch_size: Batch size
        num_workers: DataLoader workers

    Returns:
        (train_loader, val_loader, test_loader)
    """
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_data = data.iloc[:train_end].reset_index(drop=True)
    val_data = data.iloc[train_end:val_end].reset_index(drop=True)
    test_data = data.iloc[val_end:].reset_index(drop=True)

    logger.info(
        f"Data split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}"
    )

    train_ds = TimeXerDataset(train_data, endo_cols, exo_cols, target_col, seq_len, pred_len)
    val_ds = TimeXerDataset(val_data, endo_cols, exo_cols, target_col, seq_len, pred_len)
    test_ds = TimeXerDataset(test_data, endo_cols, exo_cols, target_col, seq_len, pred_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,  # Chronological order preserved
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
