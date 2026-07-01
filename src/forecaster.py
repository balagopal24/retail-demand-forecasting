"""
src/forecaster.py
Generates N-day-ahead forecasts for a given store using recursive prediction:
each day's predicted sales feeds into the next day's lag features, since we
don't have real future data to compute lags from.
"""
import numpy as np
import pandas as pd

from feature_engineering import add_calendar_features, LAG_DAYS, ROLLING_WINDOWS, CATEGORICAL_COLS


def forecast_store(history_df: pd.DataFrame, model, feature_cols, store_id: int, days: int = 14):
    """
    history_df: cleaned sales history for ALL stores (needs enough rows for
                this store to cover the longest lag window).
    Returns a DataFrame with columns [sale_date, predicted_sales].
    """
    store_hist = history_df[history_df["store_id"] == store_id].sort_values("sale_date").copy()
    if store_hist.empty:
        raise ValueError(f"No history found for store_id={store_id}")

    last_date = store_hist["sale_date"].max()
    results = []

    # Work on a rolling copy of recent sales we can append synthetic future rows to
    working = store_hist[["store_id", "sale_date", "sales", "promo", "school_holiday",
                           "state_holiday", "store_type", "assortment",
                           "competition_distance", "day_of_week"]].copy()

    for i in range(1, days + 1):
        next_date = last_date + pd.Timedelta(days=i)
        next_dow = next_date.dayofweek + 1  # 1=Mon .. 7=Sun, matching Rossmann convention

        # Use the most recent known values for store-level static features
        latest = working.iloc[-1]
        new_row = {
            "store_id": store_id,
            "sale_date": next_date,
            "sales": np.nan,  # unknown — to be predicted
            "promo": 0,        # assume no promo unless caller overrides
            "school_holiday": 0,
            "state_holiday": "none",
            "store_type": latest["store_type"],
            "assortment": latest["assortment"],
            "competition_distance": latest["competition_distance"],
            "day_of_week": next_dow,
        }
        working = pd.concat([working, pd.DataFrame([new_row])], ignore_index=True)

        # Rebuild calendar + lag/rolling features on the working set
        feat_df = add_calendar_features(working)
        grouped = feat_df.groupby("store_id")["sales"]
        for lag in LAG_DAYS:
            feat_df[f"sales_lag_{lag}"] = grouped.shift(lag)
        for w in ROLLING_WINDOWS:
            feat_df[f"sales_rolling_mean_{w}"] = (
                grouped.shift(1).rolling(w).mean().reset_index(level=0, drop=True)
            )
            feat_df[f"sales_rolling_std_{w}"] = (
                grouped.shift(1).rolling(w).std().reset_index(level=0, drop=True)
            )

        row = feat_df.iloc[[-1]]
        X = row[feature_cols].copy()
        for col in CATEGORICAL_COLS:
            if col in X.columns:
                X[col] = X[col].astype("category")

        pred_log = model.predict(X, num_iteration=getattr(model, "best_iteration_", None))[0]
        pred_sales = float(np.expm1(pred_log))

        working.loc[working.index[-1], "sales"] = pred_sales
        results.append({"sale_date": next_date.date().isoformat(), "predicted_sales": round(pred_sales, 2)})

    return pd.DataFrame(results)
