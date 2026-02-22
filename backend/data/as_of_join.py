"""
As-Of Join — Temporal Data Alignment
======================================

Implements strict as-of merge for combining OHLCV and macro data
without data leakage. For each price observation, only macro data
with release_date <= observation_date is joined.

This is the PRIMARY data leakage prevention mechanism.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger


def as_of_join(
    prices: pd.DataFrame,
    macro: pd.DataFrame,
    macro_value_cols: list[str],
    release_date_col: str = "release_date",
    price_date_col: str = "observation_date",
    macro_date_col: str = "observation_date",
) -> pd.DataFrame:
    """
    Perform a strict as-of (point-in-time) join.

    For each price observation date, joins the LATEST macro data
    that was publicly available (release_date <= price observation_date).
    This prevents look-ahead bias by ensuring we only use information
    that was actually available at each point in time.

    Args:
        prices: OHLCV DataFrame with observation_date
        macro: Macro DataFrame with observation_date and release_date
        macro_value_cols: Columns from macro to include
        release_date_col: Name of the release_date column in macro
        price_date_col: Name of the date column in prices
        macro_date_col: Name of the date column in macro

    Returns:
        Merged DataFrame aligned by as-of date
    """
    # Ensure datetime types
    prices = prices.copy()
    macro = macro.copy()
    prices[price_date_col] = pd.to_datetime(prices[price_date_col])

    # Determine the effective release_date column(s)
    # If macro has per-series release dates, use the latest one
    release_cols = [c for c in macro.columns if c.startswith("release_date_")]

    if release_cols:
        # Take the MAX release_date across all series for each row
        # (most conservative: ensures ALL data in that row was available)
        macro["_release_date"] = macro[release_cols].max(axis=1)
    elif release_date_col in macro.columns:
        macro["_release_date"] = pd.to_datetime(macro[release_date_col])
    else:
        raise ValueError(
            f"Macro DataFrame must have '{release_date_col}' column "
            f"or columns starting with 'release_date_'"
        )

    macro["_release_date"] = pd.to_datetime(macro["_release_date"])

    # Select only the columns we need
    cols_to_join = ["_release_date"] + [
        c for c in macro_value_cols if c in macro.columns
    ]
    macro_subset = macro[cols_to_join].dropna(subset=["_release_date"])

    # Sort both DataFrames by their respective date columns
    prices = prices.sort_values(price_date_col).reset_index(drop=True)
    macro_subset = macro_subset.sort_values("_release_date").reset_index(drop=True)

    # As-of merge: for each price date, find the last macro release <= that date
    merged = pd.merge_asof(
        prices,
        macro_subset,
        left_on=price_date_col,
        right_on="_release_date",
        direction="backward",  # Only look backwards (no future data)
    )

    # Drop the helper column
    merged = merged.drop(columns=["_release_date"], errors="ignore")

    # Log coverage
    total_rows = len(merged)
    rows_with_macro = merged[macro_value_cols[0]].notna().sum() if macro_value_cols else 0
    logger.info(
        f"As-of join: {rows_with_macro}/{total_rows} rows "
        f"({100*rows_with_macro/max(total_rows, 1):.1f}%) have macro data"
    )

    return merged


def validate_no_leakage(
    merged: pd.DataFrame,
    price_date_col: str = "observation_date",
    macro_release_cols: list[str] | None = None,
) -> bool:
    """
    Validate that no data leakage occurred in the merge.

    Checks that for every row, all macro release dates are
    strictly <= the price observation date.

    Args:
        merged: The merged DataFrame
        price_date_col: Name of the price date column
        macro_release_cols: Optional list of release date columns to check

    Returns:
        True if no leakage detected

    Raises:
        ValueError: If leakage is detected
    """
    if macro_release_cols is None:
        macro_release_cols = [c for c in merged.columns if c.startswith("release_date_")]

    for col in macro_release_cols:
        if col not in merged.columns:
            continue
        leaks = merged[
            pd.to_datetime(merged[col]) > pd.to_datetime(merged[price_date_col])
        ]
        if not leaks.empty:
            raise ValueError(
                f"DATA LEAKAGE DETECTED in column '{col}': "
                f"{len(leaks)} rows have release_date > observation_date"
            )

    logger.info("✓ No data leakage detected")
    return True
