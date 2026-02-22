"""
Celery Async Tasks
====================

Background tasks for:
  - Backtesting (walk-forward simulation)
  - Batch inference (multi-ticker predictions)
"""

from __future__ import annotations

from loguru import logger

from backend.workers.celery_app import celery_app


@celery_app.task(bind=True, name="run_backtest")
def run_backtest_task(self, backtest_id: str, params: dict) -> dict:
    """
    Execute a full backtesting simulation.

    Args:
        backtest_id: Unique backtest identifier
        params: Backtest parameters (ticker, dates, strategy, etc.)

    Returns:
        Dictionary with backtest results
    """
    logger.info(f"Starting backtest {backtest_id}: {params}")

    try:
        self.update_state(state="RUNNING")

        ticker = params.get("ticker", "SPY")
        start_date = params.get("start_date", "2020-01-01")
        end_date = params.get("end_date", "2024-01-01")
        initial_capital = params.get("initial_capital", 100000.0)

        # 1. Fetch historical data
        from backend.data.ohlcv import fetch_ohlcv
        prices = fetch_ohlcv(ticker, start=start_date, end=end_date)

        # 2. Compute features
        from backend.data.features import compute_endogenous_features, FeatureConfig
        config = FeatureConfig()
        featured = compute_endogenous_features(prices, config)
        featured = featured.dropna()

        # 3. Generate simple momentum-based predictions for backtest
        import numpy as np
        featured["predicted_return"] = featured["momentum_5d"].shift(1)  # Lagged momentum
        featured["actual_return"] = featured["log_return_1d"]
        featured = featured.dropna()

        # 4. Run backtest
        from backend.training.evaluation import run_backtest, evaluate_predictions
        results_df = run_backtest(
            featured,
            actual_col="actual_return",
            predicted_col="predicted_return",
            initial_capital=initial_capital,
        )

        # 5. Compute metrics
        metrics = evaluate_predictions(
            featured["actual_return"].values,
            featured["predicted_return"].values,
        )

        result = {
            "backtest_id": backtest_id,
            "status": "completed",
            "ticker": ticker,
            "metrics": {
                "directional_accuracy": metrics.directional_accuracy,
                "rmse": metrics.rmse,
                "mae": metrics.mae,
                "sharpe_ratio": metrics.sharpe_ratio,
                "max_drawdown": metrics.max_drawdown,
            },
            "final_equity": float(results_df["equity"].iloc[-1]),
            "benchmark_equity": float(results_df["benchmark_equity"].iloc[-1]),
            "total_trades": len(results_df),
        }

        logger.info(f"Backtest {backtest_id} completed: {result['metrics']}")
        return result

    except Exception as e:
        logger.error(f"Backtest {backtest_id} failed: {e}")
        return {
            "backtest_id": backtest_id,
            "status": "failed",
            "error": str(e),
        }


@celery_app.task(bind=True, name="batch_inference")
def batch_inference_task(self, tickers: list[str], horizon: int = 5) -> dict:
    """
    Run batch inference for multiple tickers.

    Args:
        tickers: List of ticker symbols
        horizon: Forecast horizon

    Returns:
        Dictionary mapping tickers to predictions
    """
    logger.info(f"Batch inference for {len(tickers)} tickers, horizon={horizon}")

    results = {}
    for ticker in tickers:
        try:
            # Placeholder: in production, use ONNX inference engine
            results[ticker] = {
                "status": "completed",
                "horizon": horizon,
                "predictions": [0.001 * i for i in range(horizon)],
            }
        except Exception as e:
            results[ticker] = {"status": "failed", "error": str(e)}

    return results
