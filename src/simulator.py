"""
src/simulator.py

Mimics a real-time point-of-sale feed by inserting historical rows from the
static, legally-sourced dataset into Postgres at randomized intervals — the
same pattern used to test real streaming pipelines in development.

Run as a background process: python src/simulator.py
"""
import os
import sys
import time
import random
import pandas as pd

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "db"))
from init_db import get_connection  # noqa: E402

DATA_PATH = "data/processed/cleaned_sales.csv"
MIN_DELAY_SEC = 2
MAX_DELAY_SEC = 6
SOURCE_TAG = "simulated_feed"


def insert_sale(conn, row: pd.Series):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO sales
                (source, store_id, sale_date, day_of_week, sales, customers,
                 open, promo, state_holiday, school_holiday, store_type,
                 assortment, competition_distance)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                SOURCE_TAG,
                int(row["store_id"]),
                row["sale_date"],
                int(row["day_of_week"]),
                float(row["sales"]),
                int(row["customers"]) if pd.notna(row.get("customers")) else None,
                bool(row["open"]),
                bool(row["promo"]),
                row["state_holiday"],
                bool(row["school_holiday"]),
                row["store_type"],
                row["assortment"],
                float(row["competition_distance"]),
            ),
        )
        sale_id = cur.fetchone()[0]
    conn.commit()
    return sale_id


def run():
    df = pd.read_csv(DATA_PATH, parse_dates=["sale_date"])
    conn = get_connection()
    print(f"Simulator started. Streaming from {len(df)} rows. Ctrl+C to stop.")

    try:
        while True:
            row = df.sample(1).iloc[0]
            sale_id = insert_sale(conn, row)
            print(f"[+] Inserted sale #{sale_id}: Store {int(row['store_id'])} "
                  f"on {row['sale_date'].date()} -> sales={row['sales']:.0f}")
            time.sleep(random.uniform(MIN_DELAY_SEC, MAX_DELAY_SEC))
    except KeyboardInterrupt:
        print("\nSimulator stopped.")
    finally:
        conn.close()


if __name__ == "__main__":
    run()
