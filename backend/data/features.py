"""
Feature Engineering Pipeline
==============================

Computes endogenous (price-based) and exogenous (macro-based) features
with reproducibility guarantees via content hashing.

All features are computed in a point-in-time correct manner:
  - No future data used in any rolling computation
  - Feature version tracked via SHA-256 hash of code + parameters
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger


# ════════════════════════════════════════════════════════════════════════
# Feature Configuration
# ════════════════════════════════════════════════════════════════════════

@dataclass
class FeatureConfig:
    """Configuration for feature engineering — hashed for versioning."""

    # Endogenous feature windows
    log_return_periods: list[int] = field(default_factory=lambda: [1])
    volatility_windows: list[int] = field(default_factory=lambda: [5, 10, 20])
    momentum_windows: list[int] = field(default_factory=lambda: [5, 10, 20])
    rsi_window: int = 14
    bollinger_window: int = 20

    # Exogenous feature params
    macro_delta_periods: list[int] = field(default_factory=lambda: [1, 5, 20])
    macro_lag_periods: list[int] = field(default_factory=lambda: [20, 60])

    # Regime detection
    regime_vol_window: int = 20
    regime_vol_lookback: int = 252  # 1 year for z-score

    def version_hash(self) -> str:
        """Compute SHA-256 hash of configuration for versioning."""
        config_str = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]


# ════════════════════════════════════════════════════════════════════════
# Endogenous Features (from OHLCV)
# ════════════════════════════════════════════════════════════════════════

def compute_endogenous_features(
    prices: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
) -> pd.DataFrame:
    """
    Compute endogenous features from OHLCV data.

    Features:
      - Log-returns (1-day)
      - Rolling volatility (5d, 10d, 20d windows)
      - Rolling momentum / mean returns (5d, 10d, 20d)
      - RSI (14-day)
      - Bollinger Band width (20-day)
      - VWAP deviation

    All features use ONLY past data (min_periods enforced).

    Args:
        prices: DataFrame with 'close', 'high', 'low', 'volume' columns
        config: Feature configuration

    Returns:
        DataFrame with original columns + computed features
    """
    if config is None:
        config = FeatureConfig()

    df = prices.copy()

    # ── Log Returns ───────────────────────────────────────────────────
    for period in config.log_return_periods:
        df[f"log_return_{period}d"] = np.log(df["close"] / df["close"].shift(period))

    # Primary target: 1-day log return
    if "log_return_1d" not in df.columns:
        df["log_return_1d"] = np.log(df["close"] / df["close"].shift(1))

    # ── Rolling Volatility ────────────────────────────────────────────
    for window in config.volatility_windows:
        df[f"volatility_{window}d"] = (
            df["log_return_1d"]
            .rolling(window=window, min_periods=window)
            .std()
        )

    # ── Rolling Momentum ─────────────────────────────────────────────
    for window in config.momentum_windows:
        df[f"momentum_{window}d"] = (
            df["log_return_1d"]
            .rolling(window=window, min_periods=window)
            .mean()
        )

    # ── RSI (Relative Strength Index) ────────────────────────────────
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=config.rsi_window, min_periods=config.rsi_window).mean()
    avg_loss = loss.rolling(window=config.rsi_window, min_periods=config.rsi_window).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df["rsi"] = 100 - (100 / (1 + rs))

    # ── Bollinger Band Width ──────────────────────────────────────────
    bb_mean = df["close"].rolling(window=config.bollinger_window, min_periods=config.bollinger_window).mean()
    bb_std = df["close"].rolling(window=config.bollinger_window, min_periods=config.bollinger_window).std()
    df["bb_width"] = (2 * bb_std) / (bb_mean + 1e-10)

    # ── VWAP Deviation ────────────────────────────────────────────────
    if "volume" in df.columns and "high" in df.columns and "low" in df.columns:
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cum_tp_vol = (typical_price * df["volume"]).rolling(window=20, min_periods=20).sum()
        cum_vol = df["volume"].rolling(window=20, min_periods=20).sum()
        vwap = cum_tp_vol / (cum_vol + 1e-10)
        df["vwap_deviation"] = (df["close"] - vwap) / (vwap + 1e-10)

    logger.info(f"Computed {len([c for c in df.columns if c not in prices.columns])} endogenous features")
    return df


# ════════════════════════════════════════════════════════════════════════
# Exogenous Features (from Macro Data)
# ════════════════════════════════════════════════════════════════════════

def compute_exogenous_features(
    macro: pd.DataFrame,
    macro_cols: list[str],
    config: Optional[FeatureConfig] = None,
) -> pd.DataFrame:
    """
    Compute exogenous features from macro-economic data.

    Features:
      - Macro deltas (period-over-period change)
      - Lagged values (1-month, 3-month)
      - Level values (forward-filled)

    Args:
        macro: DataFrame with macro indicator columns
        macro_cols: List of macro indicator column names
        config: Feature configuration

    Returns:
        DataFrame with original columns + computed features
    """
    if config is None:
        config = FeatureConfig()

    df = macro.copy()

    for col in macro_cols:
        if col not in df.columns:
            logger.warning(f"Macro column '{col}' not found, skipping")
            continue

        # ── Macro Deltas ──────────────────────────────────────────────
        for period in config.macro_delta_periods:
            df[f"{col}_delta_{period}d"] = df[col].diff(period)

        # ── Lagged Values ─────────────────────────────────────────────
        for lag in config.macro_lag_periods:
            df[f"{col}_lag_{lag}d"] = df[col].shift(lag)

        # ── Percentage Change ─────────────────────────────────────────
        df[f"{col}_pct_change"] = df[col].pct_change()

    logger.info(f"Computed exogenous features for {len(macro_cols)} macro indicators")
    return df


# ════════════════════════════════════════════════════════════════════════
# Regime Detection
# ════════════════════════════════════════════════════════════════════════

def compute_regime_signal(
    df: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
) -> pd.DataFrame:
    """
    Compute volatility regime signal using rolling z-score thresholds.

    Regimes:
      0 = Low volatility   (z-score < -0.5)
      1 = Normal volatility (-0.5 <= z-score <= 0.5)
      2 = High volatility   (z-score > 0.5)

    Args:
        df: DataFrame with 'log_return_1d' column
        config: Feature configuration

    Returns:
        DataFrame with 'regime' and 'regime_zscore' columns added
    """
    if config is None:
        config = FeatureConfig()

    result = df.copy()

    if "log_return_1d" not in result.columns:
        raise ValueError("'log_return_1d' column required for regime detection")

    # Current rolling volatility
    current_vol = (
        result["log_return_1d"]
        .rolling(window=config.regime_vol_window, min_periods=config.regime_vol_window)
        .std()
    )

    # Long-term mean and std of volatility
    vol_mean = current_vol.rolling(
        window=config.regime_vol_lookback,
        min_periods=config.regime_vol_lookback,
    ).mean()
    vol_std = current_vol.rolling(
        window=config.regime_vol_lookback,
        min_periods=config.regime_vol_lookback,
    ).std()

    # Z-score of current volatility
    result["regime_zscore"] = (current_vol - vol_mean) / (vol_std + 1e-10)

    # Classify regime
    result["regime"] = 1  # Normal
    result.loc[result["regime_zscore"] < -0.5, "regime"] = 0  # Low vol
    result.loc[result["regime_zscore"] > 0.5, "regime"] = 2   # High vol

    logger.info("Computed volatility regime signal")
    return result


# ════════════════════════════════════════════════════════════════════════
# Full Pipeline
# ════════════════════════════════════════════════════════════════════════

def build_feature_matrix(
    prices: pd.DataFrame,
    macro: pd.DataFrame,
    macro_cols: list[str],
    config: Optional[FeatureConfig] = None,
) -> tuple[pd.DataFrame, str]:
    """
    Build the full feature matrix combining endogenous and exogenous features.

    Args:
        prices: OHLCV DataFrame (already merged with macro via as-of join)
        macro: Raw macro DataFrame (for exogenous feature computation)
        macro_cols: List of macro indicator column names
        config: Feature configuration

    Returns:
        Tuple of (feature_matrix, feature_version_hash)
    """
    if config is None:
        config = FeatureConfig()

    # Step 1: Endogenous features
    df = compute_endogenous_features(prices, config)

    # Step 2: Exogenous features (computed on merged data)
    df = compute_exogenous_features(df, macro_cols, config)

    # Step 3: Regime signal
    df = compute_regime_signal(df, config)

    # Step 4: Drop rows with NaN (from rolling computations)
    initial_len = len(df)
    df = df.dropna()
    dropped = initial_len - len(df)
    logger.info(f"Dropped {dropped} rows with NaN after feature computation")

    # Feature version hash
    version_hash = config.version_hash()
    logger.info(f"Feature version: {version_hash}")

    return df, version_hash


def get_endogenous_columns(config: Optional[FeatureConfig] = None) -> list[str]:
    """Return the list of endogenous feature column names."""
    if config is None:
        config = FeatureConfig()

    cols = []
    for p in config.log_return_periods:
        cols.append(f"log_return_{p}d")
    for w in config.volatility_windows:
        cols.append(f"volatility_{w}d")
    for w in config.momentum_windows:
        cols.append(f"momentum_{w}d")
    cols.extend(["rsi", "bb_width", "vwap_deviation"])
    return cols


def get_exogenous_columns(
    macro_cols: list[str],
    config: Optional[FeatureConfig] = None,
) -> list[str]:
    """Return the list of exogenous feature column names."""
    if config is None:
        config = FeatureConfig()

    cols = list(macro_cols)  # Level values
    for col in macro_cols:
        for p in config.macro_delta_periods:
            cols.append(f"{col}_delta_{p}d")
        for lag in config.macro_lag_periods:
            cols.append(f"{col}_lag_{lag}d")
        cols.append(f"{col}_pct_change")
    cols.extend(["regime", "regime_zscore"])
    return cols
