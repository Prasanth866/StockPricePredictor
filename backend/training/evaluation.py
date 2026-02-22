"""
Walk-Forward Evaluation & Strategy Backtesting
================================================

Computes all required metrics:
  - Directional accuracy
  - RMSE / MAE on log-returns
  - Sharpe ratio (annualized, from strategy)
  - Max drawdown
  - Forecast decay vs horizon
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class EvaluationMetrics:
    """Complete set of evaluation metrics."""
    directional_accuracy: float = 0.0
    rmse: float = 0.0
    mae: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    forecast_decay: dict[int, float] = field(default_factory=dict)
    total_predictions: int = 0


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of correctly predicted return directions.

    Args:
        y_true: Actual log-returns [N]
        y_pred: Predicted log-returns [N]

    Returns:
        Accuracy in [0, 1]
    """
    correct = np.sign(y_true) == np.sign(y_pred)
    return float(np.mean(correct))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error on log-returns."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error on log-returns."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_sharpe_ratio(
    returns: np.ndarray,
    annualization_factor: float = 252,
    risk_free_rate: float = 0.0,
) -> float:
    """
    Annualized Sharpe ratio from strategy returns.

    Args:
        returns: Daily strategy returns [N]
        annualization_factor: Trading days per year
        risk_free_rate: Annual risk-free rate

    Returns:
        Annualized Sharpe ratio
    """
    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0

    daily_rf = risk_free_rate / annualization_factor
    excess_returns = returns - daily_rf
    return float(
        np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(annualization_factor)
    )


def compute_max_drawdown(equity_curve: np.ndarray) -> float:
    """
    Maximum drawdown from peak in equity curve.

    Args:
        equity_curve: Cumulative equity curve [N]

    Returns:
        Max drawdown as positive fraction (e.g., 0.15 = 15% drawdown)
    """
    if len(equity_curve) == 0:
        return 0.0

    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / (peak + 1e-10)
    return float(np.max(drawdown))


def compute_forecast_decay(
    y_true_multi: np.ndarray,
    y_pred_multi: np.ndarray,
) -> dict[int, float]:
    """
    Compute directional accuracy at each forecast horizon.

    Args:
        y_true_multi: [N, pred_len] — actual returns at each horizon
        y_pred_multi: [N, pred_len] — predicted returns at each horizon

    Returns:
        Dict mapping horizon → directional accuracy
    """
    decay = {}
    pred_len = y_true_multi.shape[1]
    for h in range(pred_len):
        acc = directional_accuracy(y_true_multi[:, h], y_pred_multi[:, h])
        decay[h + 1] = acc
    return decay


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_multi: np.ndarray | None = None,
    y_pred_multi: np.ndarray | None = None,
) -> EvaluationMetrics:
    """
    Compute all evaluation metrics.

    Args:
        y_true: Actual 1-step log-returns [N]
        y_pred: Predicted 1-step log-returns [N]
        y_true_multi: Multi-horizon actuals [N, pred_len] (optional)
        y_pred_multi: Multi-horizon predictions [N, pred_len] (optional)

    Returns:
        EvaluationMetrics dataclass
    """
    # ── Point metrics ─────────────────────────────────────────────────
    dir_acc = directional_accuracy(y_true, y_pred)
    rmse = compute_rmse(y_true, y_pred)
    mae = compute_mae(y_true, y_pred)

    # ── Strategy metrics ──────────────────────────────────────────────
    # Simple sign-based strategy: go long if predicted return > 0, else short
    strategy_returns = np.sign(y_pred) * y_true
    sharpe = compute_sharpe_ratio(strategy_returns)

    # Equity curve from strategy returns
    equity_curve = np.cumprod(1 + strategy_returns)
    max_dd = compute_max_drawdown(equity_curve)

    # ── Forecast decay ────────────────────────────────────────────────
    decay = {}
    if y_true_multi is not None and y_pred_multi is not None:
        decay = compute_forecast_decay(y_true_multi, y_pred_multi)

    metrics = EvaluationMetrics(
        directional_accuracy=dir_acc,
        rmse=rmse,
        mae=mae,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        forecast_decay=decay,
        total_predictions=len(y_true),
    )

    logger.info(
        f"Evaluation: dir_acc={dir_acc:.3f}, RMSE={rmse:.6f}, "
        f"Sharpe={sharpe:.2f}, MaxDD={max_dd:.3f}"
    )

    return metrics


def run_backtest(
    predictions: pd.DataFrame,
    actual_col: str = "actual_return",
    predicted_col: str = "predicted_return",
    initial_capital: float = 100000.0,
) -> pd.DataFrame:
    """
    Run a simple backtesting simulation.

    Strategy: Long if predicted_return > 0, flat otherwise.
    Position size: 100% of capital.

    Args:
        predictions: DataFrame with actual and predicted return columns
        actual_col: Column name for actual returns
        predicted_col: Column name for predicted returns
        initial_capital: Starting capital

    Returns:
        DataFrame with equity curve and strategy metrics
    """
    df = predictions.copy()

    # Signal: 1 (long) if predicted_return > 0, -1 (short) otherwise
    df["signal"] = np.where(df[predicted_col] > 0, 1.0, -1.0)

    # Strategy return = signal × actual return
    df["strategy_return"] = df["signal"] * df[actual_col]

    # Equity curve
    df["equity"] = initial_capital * (1 + df["strategy_return"]).cumprod()

    # Buy-and-hold benchmark
    df["benchmark_equity"] = initial_capital * (1 + df[actual_col]).cumprod()

    # Running drawdown
    peak = df["equity"].cummax()
    df["drawdown"] = (peak - df["equity"]) / peak

    # Running Sharpe (expanding window)
    df["rolling_sharpe"] = (
        df["strategy_return"]
        .expanding(min_periods=20)
        .apply(lambda x: compute_sharpe_ratio(x.values) if len(x) >= 20 else 0.0)
    )

    logger.info(
        f"Backtest: final equity=${df['equity'].iloc[-1]:,.2f}, "
        f"benchmark=${df['benchmark_equity'].iloc[-1]:,.2f}, "
        f"max_dd={df['drawdown'].max():.3f}"
    )

    return df
