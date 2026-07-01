"""
src/data_preprocessing.py
Cleans and merges the Rossmann Store Sales dataset (train.csv + store.csv).

Expected raw columns:
train.csv: Store, DayOfWeek, Date, Sales, Customers, Open, Promo,
           StateHoliday, SchoolHoliday
store.csv: Store, StoreType, Assortment, CompetitionDistance,
           CompetitionOpenSinceMonth, CompetitionOpenSinceYear,
           Promo2, Promo2SinceWeek, Promo2SinceYear, PromoInterval
"""
import pandas as pd


def load_raw(train_path: str, store_path: str) -> pd.DataFrame:
    train = pd.read_csv(train_path, low_memory=False)
    store = pd.read_csv(store_path)
    df = train.merge(store, on="Store", how="left")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.rename(columns={
        "Store": "store_id",
        "DayOfWeek": "day_of_week",
        "Date": "sale_date",
        "Sales": "sales",
        "Customers": "customers",
        "Open": "open",
        "Promo": "promo",
        "StateHoliday": "state_holiday",
        "SchoolHoliday": "school_holiday",
        "StoreType": "store_type",
        "Assortment": "assortment",
        "CompetitionDistance": "competition_distance",
    })

    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df["state_holiday"] = df["state_holiday"].astype(str).replace("0", "none")

    # Only keep days the store was actually open (closed days have sales=0
    # by definition and would distort the model)
    df = df[df["open"] == 1]

    # Drop rows with missing target
    df = df.dropna(subset=["sales"])
    df = df[df["sales"] > 0]

    # Fill missing competition distance with a large value (effectively "no nearby competition")
    df["competition_distance"] = df["competition_distance"].fillna(
        df["competition_distance"].median()
    )

    keep_cols = [
        "store_id", "sale_date", "day_of_week", "sales", "customers",
        "open", "promo", "state_holiday", "school_holiday",
        "store_type", "assortment", "competition_distance",
    ]
    df = df[keep_cols].sort_values(["store_id", "sale_date"])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    raw = load_raw("data/raw/train.csv", "data/raw/store.csv")
    cleaned = clean(raw)
    cleaned.to_csv("data/processed/cleaned_sales.csv", index=False)
    print(f"Cleaned dataset shape: {cleaned.shape}")
    print(cleaned.head())
