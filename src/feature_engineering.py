"""
src/feature_engineering.py
Builds time-series features for LightGBM, which has no native notion of
"time" — so we hand-craft lag, rolling-window, and calendar features.
"""
import numpy as np
import pandas as pd

LAG_DAYS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 30]

CATEGORICAL_COLS = ["store_id", "day_of_week", "state_holiday", "store_type", "assortment"]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["sale_date"].dt.month
    df["day_of_month"] = df["sale_date"].dt.day
    df["week_of_year"] = df["sale_date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["day_of_week"].isin([6, 7]).astype(int)
    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Must be computed per-store, sorted by date, to avoid leaking
    one store's history into another's lag features."""
    df = df.sort_values(["store_id", "sale_date"]).copy()
    grouped = df.groupby("store_id")["sales"]

    for lag in LAG_DAYS:
        df[f"sales_lag_{lag}"] = grouped.shift(lag)

    for window in ROLLING_WINDOWS:
        # shift(1) first so the rolling window never includes the current day
        df[f"sales_rolling_mean_{window}"] = (
            grouped.shift(1).rolling(window).mean().reset_index(level=0, drop=True)
        )
        df[f"sales_rolling_std_{window}"] = (
            grouped.shift(1).rolling(window).std().reset_index(level=0, drop=True)
        )

    return df


def build_feature_matrix(df: pd.DataFrame, for_training: bool = True):
    """
    Returns (X, y, feature_columns).
    For training: drops rows with NaN lag features (the first `max(LAG_DAYS)`
    days per store, which can't have full lag history).
    For inference: caller is responsible for supplying valid lag values.
    """
    df = add_calendar_features(df)
    df = add_lag_and_rolling_features(df)

    feature_cols = (
        ["day_of_week", "month", "day_of_month", "week_of_year", "is_weekend",
         "promo", "school_holiday", "competition_distance", "store_id",
         "state_holiday", "store_type", "assortment"]
        + [f"sales_lag_{lag}" for lag in LAG_DAYS]
        + [f"sales_rolling_mean_{w}" for w in ROLLING_WINDOWS]
        + [f"sales_rolling_std_{w}" for w in ROLLING_WINDOWS]
    )
    feature_cols = [c for c in feature_cols if c in df.columns]

    if for_training:
        df = df.dropna(subset=[c for c in feature_cols if "lag" in c or "rolling" in c])

    X = df[feature_cols].copy()
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            X[col] = X[col].astype("category")

    y = np.log1p(df["sales"]) if "sales" in df.columns and for_training else None

    return X, y, feature_cols
