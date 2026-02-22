"""
Unit Tests for Feature Engineering & Data Leakage Prevention
==============================================================
"""

import pytest
import numpy as np
import pandas as pd

from backend.data.features import (
    FeatureConfig,
    compute_endogenous_features,
    compute_regime_signal,
)
from backend.data.as_of_join import as_of_join, validate_no_leakage


# ── Feature Engineering Tests ─────────────────────────────────────────

class TestEndogenousFeatures:
    """Tests for endogenous feature computation."""

    @pytest.fixture
    def sample_prices(self):
        """Generate sample OHLCV data."""
        np.random.seed(42)
        n = 300
        dates = pd.bdate_range("2023-01-01", periods=n)
        close = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.01))
        return pd.DataFrame({
            "observation_date": dates,
            "open": close * (1 + np.random.randn(n) * 0.005),
            "high": close * (1 + abs(np.random.randn(n) * 0.01)),
            "low": close * (1 - abs(np.random.randn(n) * 0.01)),
            "close": close,
            "adj_close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, n).astype(float),
        })

    def test_log_return_correctness(self, sample_prices):
        """Log returns should match manual computation."""
        result = compute_endogenous_features(sample_prices)
        expected = np.log(
            sample_prices["close"].values[1:]
            / sample_prices["close"].values[:-1]
        )
        actual = result["log_return_1d"].dropna().values
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_rolling_vol_positive(self, sample_prices):
        """Rolling volatility should always be positive."""
        result = compute_endogenous_features(sample_prices)
        vol = result["volatility_20d"].dropna()
        assert (vol >= 0).all(), "Negative volatility detected"

    def test_rsi_bounded(self, sample_prices):
        """RSI should be between 0 and 100."""
        result = compute_endogenous_features(sample_prices)
        rsi = result["rsi"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all(), "RSI out of [0, 100] range"

    def test_no_future_data_in_features(self, sample_prices):
        """Features at time t should only depend on data at time <= t."""
        config = FeatureConfig()
        result = compute_endogenous_features(sample_prices, config)

        # Check that feature at index i doesn't depend on index i+1
        # by verifying that changing future data doesn't affect current features
        prices_modified = sample_prices.copy()
        mid = len(prices_modified) // 2
        prices_modified.loc[mid:, "close"] = 999999  # Corrupt future

        result_modified = compute_endogenous_features(prices_modified, config)

        # Features before midpoint should be identical
        check_idx = mid - 25  # Enough margin for rolling windows
        for col in ["log_return_1d", "volatility_20d", "momentum_5d"]:
            if col in result.columns:
                np.testing.assert_allclose(
                    result[col].iloc[:check_idx].dropna().values,
                    result_modified[col].iloc[:check_idx].dropna().values,
                    atol=1e-10,
                    err_msg=f"Future data leaked into {col}",
                )

    def test_feature_version_deterministic(self):
        """Same config should produce same version hash."""
        config1 = FeatureConfig()
        config2 = FeatureConfig()
        assert config1.version_hash() == config2.version_hash()

    def test_feature_version_changes(self):
        """Different config should produce different hash."""
        config1 = FeatureConfig(rsi_window=14)
        config2 = FeatureConfig(rsi_window=20)
        assert config1.version_hash() != config2.version_hash()


class TestRegimeDetection:
    """Tests for volatility regime signal."""

    def test_regime_values(self):
        """Regime should be 0, 1, or 2."""
        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            "log_return_1d": np.random.randn(n) * 0.01,
        })
        result = compute_regime_signal(df)
        valid_regimes = result["regime"].dropna().unique()
        for v in valid_regimes:
            assert v in [0, 1, 2], f"Invalid regime value: {v}"


# ── Data Leakage Tests ───────────────────────────────────────────────

class TestAsOfJoin:
    """Tests for as-of join and data leakage prevention."""

    @pytest.fixture
    def prices_and_macro(self):
        """Create sample price and macro data."""
        prices = pd.DataFrame({
            "observation_date": pd.to_datetime([
                "2023-01-10", "2023-01-11", "2023-01-12",
                "2023-02-01", "2023-02-02",
            ]),
            "close": [100, 101, 102, 105, 106],
        })

        macro = pd.DataFrame({
            "observation_date": pd.to_datetime([
                "2023-01-01", "2023-02-01",
            ]),
            "release_date": pd.to_datetime([
                "2023-01-15", "2023-02-15",  # Released 15 days after observation
            ]),
            "GDP": [25000, 25500],
        })

        return prices, macro

    def test_as_of_prevents_future_data(self, prices_and_macro):
        """On Jan 10, GDP from Jan 1 (released Jan 15) should NOT be available."""
        prices, macro = prices_and_macro

        merged = as_of_join(
            prices, macro,
            macro_value_cols=["GDP"],
            release_date_col="release_date",
        )

        # Jan 10: GDP released Jan 15 → NOT available
        jan_10 = merged[merged["observation_date"] == pd.Timestamp("2023-01-10")]
        assert jan_10["GDP"].isna().all(), (
            "Data leakage: GDP data used before release date"
        )

    def test_as_of_uses_available_data(self, prices_and_macro):
        """On Feb 2, GDP from Jan 1 (released Jan 15) SHOULD be available."""
        prices, macro = prices_and_macro

        merged = as_of_join(
            prices, macro,
            macro_value_cols=["GDP"],
            release_date_col="release_date",
        )

        # Feb 2: GDP released Jan 15 → available
        feb_2 = merged[merged["observation_date"] == pd.Timestamp("2023-02-02")]
        assert feb_2["GDP"].notna().all(), (
            "GDP data should be available on Feb 2 (released Jan 15)"
        )
        assert float(feb_2["GDP"].iloc[0]) == 25000

    def test_validate_no_leakage(self):
        """Validation should pass for correctly joined data."""
        merged = pd.DataFrame({
            "observation_date": pd.to_datetime(["2023-03-01", "2023-03-02"]),
            "release_date_GDP": pd.to_datetime(["2023-02-15", "2023-02-15"]),
        })
        assert validate_no_leakage(merged) is True

    def test_validate_detects_leakage(self):
        """Validation should fail for data-leaked joins."""
        merged = pd.DataFrame({
            "observation_date": pd.to_datetime(["2023-01-01"]),
            "release_date_GDP": pd.to_datetime(["2023-02-01"]),  # Released AFTER obs date
        })
        with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
            validate_no_leakage(merged)
