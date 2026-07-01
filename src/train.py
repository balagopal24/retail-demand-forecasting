"""
src/train.py
Trains a LightGBM regressor for daily sales forecasting.

Uses a strict time-based train/validation split (no random shuffling) —
the model is validated only on dates AFTER the training cutoff, which is
the only honest way to evaluate a forecasting model.
"""
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:
    root_mean_squared_error = None

from feature_engineering import build_feature_matrix, CATEGORICAL_COLS

VALIDATION_DAYS = 42  # last 6 weeks held out for validation


def mean_absolute_percentage_error(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def main():
    df = pd.read_csv("data/processed/cleaned_sales.csv", parse_dates=["sale_date"])

    cutoff_date = df["sale_date"].max() - pd.Timedelta(days=VALIDATION_DAYS)
    train_df = df[df["sale_date"] <= cutoff_date]
    val_df = df[df["sale_date"] > cutoff_date]
    print(f"Train: {train_df.shape}, Validation: {val_df.shape}, cutoff: {cutoff_date.date()}")

    # Build features on the FULL dataset first so lag features for validation
    # rows correctly see training-period history, then split after.
    X_full, y_full, feature_cols = build_feature_matrix(df, for_training=True)
    full_dates = df.loc[X_full.index, "sale_date"]

    train_mask = full_dates <= cutoff_date
    X_train, y_train = X_full[train_mask], y_full[train_mask]
    X_val, y_val = X_full[~train_mask], y_full[~train_mask]

    cat_features = [c for c in CATEGORICAL_COLS if c in feature_cols]

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        categorical_feature=cat_features,
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(100)],
    )

    val_pred_log = model.predict(X_val, num_iteration=model.best_iteration_)
    val_pred = np.expm1(val_pred_log)
    val_actual = np.expm1(y_val)

    if root_mean_squared_error is not None:
        rmse = root_mean_squared_error(val_actual, val_pred)
    else:
        rmse = mean_squared_error(val_actual, val_pred) ** 0.5
    mae = mean_absolute_error(val_actual, val_pred)
    mape = mean_absolute_percentage_error(val_actual.values, val_pred)

    print(f"\nValidation metrics:")
    print(f"  RMSE: {rmse:,.2f}")
    print(f"  MAE:  {mae:,.2f}")
    print(f"  MAPE: {mape:.2f}%")

    joblib.dump(
        {"model": model, "feature_columns": feature_cols, "categorical_features": cat_features},
        "models/lightgbm_forecast_model.pkl",
    )
    print("Saved model to models/lightgbm_forecast_model.pkl")


if __name__ == "__main__":
    main()
