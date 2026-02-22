"""
PyTorch Lightning Module for TimeXer Training
===============================================

Wraps the core TimeXer model with training, validation, and test logic.
Uses MSE/Huber loss on log-return targets with AdamW + cosine annealing.
"""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn as nn

from backend.model.timexer import TimeXer, TimeXerConfig


class TimeXerLightningModule(pl.LightningModule):
    """
    Lightning module wrapping TimeXer for training and evaluation.

    Features:
        - Configurable loss (MSE or Huber)
        - AdamW optimizer with cosine annealing LR
        - Automatic metric logging
        - Support for rolling-window retraining
    """

    def __init__(
        self,
        config: TimeXerConfig,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-2,
        loss_fn: str = "mse",
        warmup_steps: int = 100,
        max_steps: int = 10000,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["config"])
        self.config = config

        # Core model
        self.model = TimeXer(config)

        # Loss function
        if loss_fn == "mse":
            self.criterion = nn.MSELoss()
        elif loss_fn == "huber":
            self.criterion = nn.HuberLoss(delta=1.0)
        elif loss_fn == "mae":
            self.criterion = nn.L1Loss()
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

    def forward(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(x_endo, x_exo)

    def _shared_step(
        self, batch: dict[str, torch.Tensor], stage: str
    ) -> torch.Tensor:
        """Common logic for training, validation, and test steps."""
        x_endo = batch["x_endo"]      # [B, seq_len, n_endo_vars]
        x_exo = batch["x_exo"]        # [B, seq_len, n_exo_vars]
        y_true = batch["y_true"]       # [B, pred_len, n_endo_vars]

        y_pred = self(x_endo, x_exo)   # [B, pred_len, n_endo_vars]

        loss = self.criterion(y_pred, y_true)

        # Log metrics
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=(stage == "train"), on_epoch=True)

        # Directional accuracy (sign of predicted vs actual returns)
        if y_true.numel() > 0:
            dir_acc = (torch.sign(y_pred) == torch.sign(y_true)).float().mean()
            self.log(f"{stage}/dir_accuracy", dir_acc, prog_bar=True, on_epoch=True)

        return loss

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "val")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "test")

    def configure_optimizers(self) -> dict[str, Any]:
        """AdamW optimizer with cosine annealing + linear warmup."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.max_steps,
            eta_min=self.learning_rate * 0.01,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def on_train_epoch_end(self) -> None:
        """Log learning rate at end of each epoch."""
        lr = self.optimizers().param_groups[0]["lr"]  # type: ignore[union-attr]
        self.log("train/lr", lr, prog_bar=False)
