"""
OHLCV Data Ingestion via yfinance
==================================

Fetches historical price data with disk caching (parquet)
and explicit observation_date tracking.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
from loguru import logger


def fetch_ohlcv(
    ticker: str,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    cache_dir: str = "artifacts/data_cache",
) -> pd.DataFrame:
    """
    Fetch OHLCV data for a ticker with disk caching.

    Args:
        ticker: Stock ticker symbol (e.g., "SPY", "AAPL")
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD), defaults to today
        cache_dir: Directory for cached parquet files

    Returns:
        DataFrame with columns: observation_date, open, high, low, close,
        adj_close, volume
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    # Cache key based on ticker + date range
    cache_key = hashlib.md5(f"{ticker}_{start}_{end}".encode()).hexdigest()[:12]
    cache_file = cache_path / f"ohlcv_{ticker}_{cache_key}.parquet"

    if cache_file.exists():
        logger.info(f"Loading cached OHLCV for {ticker} from {cache_file}")
        return pd.read_parquet(cache_file)

    logger.info(f"Fetching OHLCV for {ticker} from yfinance ({start} to {end or 'latest'})")

    # Download via yfinance
    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'")

    # Flatten multi-level columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Normalize column names
    data = data.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    })

    # Explicit observation_date column (the trading day)
    data = data.reset_index()
    data = data.rename(columns={"Date": "observation_date"})
    data["observation_date"] = pd.to_datetime(data["observation_date"]).dt.tz_localize(None)

    # Sort chronologically
    data = data.sort_values("observation_date").reset_index(drop=True)

    # Ensure numeric types
    numeric_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # Drop rows with missing critical data
    data = data.dropna(subset=["close"])

    # Cache to disk
    data.to_parquet(cache_file, index=False)
    logger.info(f"Cached {len(data)} rows for {ticker} → {cache_file}")

    return data


def fetch_multiple_tickers(
    tickers: list[str],
    start: str = "2010-01-01",
    end: Optional[str] = None,
    cache_dir: str = "artifacts/data_cache",
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV data for multiple tickers."""
    results = {}
    for ticker in tickers:
        try:
            results[ticker] = fetch_ohlcv(ticker, start, end, cache_dir)
        except Exception as e:
            logger.error(f"Failed to fetch {ticker}: {e}")
    return results
