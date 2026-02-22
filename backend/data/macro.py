"""
FRED API Macro-Economic Data Ingestion
========================================

Fetches macro indicators from FRED with explicit observation_date
and release_date tracking to prevent data leakage.

Critical: Macro data has publication lag. GDP reported in March
describes Q4 of the prior year. We must track WHEN data became
publicly available (release_date), not WHEN it describes (observation_date).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger


# ── Supported FRED Series ─────────────────────────────────────────────

MACRO_SERIES = {
    "GDP": {
        "series_id": "GDP",
        "description": "Gross Domestic Product (quarterly)",
        "frequency": "quarterly",
        "release_lag_days": 30,  # ~30 days after quarter end
    },
    "CPI": {
        "series_id": "CPIAUCSL",
        "description": "Consumer Price Index for All Urban Consumers",
        "frequency": "monthly",
        "release_lag_days": 14,
    },
    "FEDFUNDS": {
        "series_id": "FEDFUNDS",
        "description": "Effective Federal Funds Rate",
        "frequency": "monthly",
        "release_lag_days": 1,
    },
    "UNRATE": {
        "series_id": "UNRATE",
        "description": "Unemployment Rate",
        "frequency": "monthly",
        "release_lag_days": 7,
    },
    "T10Y2Y": {
        "series_id": "T10Y2Y",
        "description": "10-Year Treasury minus 2-Year Treasury (yield curve)",
        "frequency": "daily",
        "release_lag_days": 0,
    },
    "VIXCLS": {
        "series_id": "VIXCLS",
        "description": "CBOE Volatility Index (VIX)",
        "frequency": "daily",
        "release_lag_days": 0,
    },
}


def fetch_fred_series(
    series_id: str,
    api_key: str,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    cache_dir: str = "artifacts/data_cache",
) -> pd.DataFrame:
    """
    Fetch a single FRED series with release_date approximation.

    Args:
        series_id: FRED series ID (e.g., "GDP", "CPIAUCSL")
        api_key: FRED API key
        start: Start date
        end: End date (defaults to today)
        cache_dir: Cache directory

    Returns:
        DataFrame with columns: observation_date, release_date, value, series_id
    """
    from fredapi import Fred

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / f"fred_{series_id}.parquet"

    if cache_file.exists():
        logger.info(f"Loading cached FRED series {series_id}")
        return pd.read_parquet(cache_file)

    logger.info(f"Fetching FRED series {series_id}")
    fred = Fred(api_key=api_key)

    data = fred.get_series(series_id, observation_start=start, observation_end=end)

    if data is None or data.empty:
        raise ValueError(f"No data returned for FRED series '{series_id}'")

    df = pd.DataFrame({
        "observation_date": data.index,
        "value": data.values,
    })
    df["observation_date"] = pd.to_datetime(df["observation_date"]).dt.tz_localize(None)
    df["series_id"] = series_id

    # Approximate release_date based on known publication lags
    # This is conservative — in production, use FRED's release calendar API
    meta = _get_series_meta(series_id)
    lag_days = meta.get("release_lag_days", 30)
    df["release_date"] = df["observation_date"] + pd.Timedelta(days=lag_days)

    df = df.sort_values("observation_date").reset_index(drop=True)
    df = df.dropna(subset=["value"])

    # Cache
    df.to_parquet(cache_file, index=False)
    logger.info(f"Cached {len(df)} rows for {series_id}")

    return df


def _get_series_meta(series_id: str) -> dict:
    """Get metadata for a FRED series."""
    for _, meta in MACRO_SERIES.items():
        if meta["series_id"] == series_id:
            return meta
    return {"release_lag_days": 30}  # Conservative default


def fetch_all_macro(
    api_key: str,
    start: str = "2010-01-01",
    end: Optional[str] = None,
    cache_dir: str = "artifacts/data_cache",
    series_ids: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Fetch all configured macro indicators and combine into wide format.

    Returns:
        DataFrame with columns: observation_date, release_date,
        GDP, CPI, FEDFUNDS, UNRATE, T10Y2Y, VIXCLS
    """
    if series_ids is None:
        series_ids = [meta["series_id"] for meta in MACRO_SERIES.values()]

    all_series = []
    for sid in series_ids:
        try:
            df = fetch_fred_series(sid, api_key, start, end, cache_dir)
            all_series.append(df)
        except Exception as e:
            logger.error(f"Failed to fetch {sid}: {e}")

    if not all_series:
        raise ValueError("No macro series fetched successfully")

    # Combine: pivot each series into a column
    combined = all_series[0][["observation_date", "release_date"]].copy()
    combined = combined.rename(columns={
        "release_date": f"release_date_{all_series[0]['series_id'].iloc[0]}"
    })
    combined[all_series[0]["series_id"].iloc[0]] = all_series[0]["value"]

    for df in all_series[1:]:
        sid = df["series_id"].iloc[0]
        temp = df[["observation_date", "release_date", "value"]].copy()
        temp = temp.rename(columns={
            "value": sid,
            "release_date": f"release_date_{sid}",
        })
        combined = pd.merge(combined, temp, on="observation_date", how="outer")

    combined = combined.sort_values("observation_date").reset_index(drop=True)

    # Forward-fill macro indicators (they persist until next release)
    macro_cols = [c for c in combined.columns if c not in ["observation_date"] and not c.startswith("release_date_")]
    combined[macro_cols] = combined[macro_cols].ffill()

    return combined
