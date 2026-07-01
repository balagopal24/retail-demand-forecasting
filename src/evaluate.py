"""
src/evaluate.py
Feature importance plot + forecast-vs-actual visualization for a sample store.
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from feature_engineering import build_feature_matrix


def plot_feature_importance(model, feature_cols, out_path="models/feature_importance.png"):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:20]

    plt.figure(figsize=(8, 6))
    plt.barh([feature_cols[i] for i in order][::-1], importances[order][::-1])
    plt.xlabel("Importance (split count)")
    plt.title("LightGBM Feature Importance (Top 20)")
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved feature importance plot to {out_path}")


def plot_forecast_vs_actual(df, model, feature_cols, store_id, out_path="models/forecast_vs_actual.png"):
    store_df = df[df["store_id"] == store_id].sort_values("sale_date")
    X, y, _ = build_feature_matrix(store_df, for_training=True)
    dates = store_df.loc[X.index, "sale_date"]

    preds = np.expm1(model.predict(X, num_iteration=model.best_iteration_))
    actual = np.expm1(y)

    plt.figure(figsize=(12, 5))
    plt.plot(dates, actual, label="Actual", alpha=0.8)
    plt.plot(dates, preds, label="Predicted", alpha=0.8)
    plt.title(f"Forecast vs Actual — Store {store_id}")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved forecast plot to {out_path}")


if __name__ == "__main__":
    bundle = joblib.load("models/lightgbm_forecast_model.pkl")
    df = pd.read_csv("data/processed/cleaned_sales.csv", parse_dates=["sale_date"])

    plot_feature_importance(bundle["model"], bundle["feature_columns"])

    sample_store = df["store_id"].iloc[0]
    plot_forecast_vs_actual(df, bundle["model"], bundle["feature_columns"], sample_store)
