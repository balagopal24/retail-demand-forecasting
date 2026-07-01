"""
app/main.py
FastAPI service: multi-day forecasts + live sales feed + agent Q&A.

Run with: uvicorn app.main:app --reload
"""
import sys
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "db"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "agent"))

from forecaster import forecast_store  # noqa: E402
from init_db import get_connection  # noqa: E402
from .schemas import ForecastRequest, ForecastResponse, ForecastPoint, SaleOut  # noqa: E402

app = FastAPI(title="Retail Demand Forecasting API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "models/lightgbm_forecast_model.pkl"
HISTORY_PATH = "data/processed/cleaned_sales.csv"
_bundle = None
_history = None


def get_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def get_history():
    global _history
    if _history is None:
        _history = pd.read_csv(HISTORY_PATH, parse_dates=["sale_date"])
    return _history


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    bundle = get_bundle()
    history = get_history()
    try:
        result_df = forecast_store(
            history, bundle["model"], bundle["feature_columns"], req.store_id, req.days
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    points = [ForecastPoint(**row) for row in result_df.to_dict(orient="records")]
    return ForecastResponse(store_id=req.store_id, forecast=points)


@app.get("/sales/recent", response_model=list[SaleOut])
def recent_sales(limit: int = 20):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, store_id, sale_date, sales, customers, promo, ingested_at
                FROM sales
                ORDER BY ingested_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        return [
            dict(zip(cols, [str(v) if i in (2, len(cols) - 1) else v for i, v in enumerate(r)]))
            for r in rows
        ]
    finally:
        conn.close()


@app.get("/stores/{store_id}/stats")
def store_stats(store_id: int):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS n, AVG(sales) AS avg_sales,
                       MAX(sales) AS max_sales, MIN(sales) AS min_sales
                FROM sales WHERE store_id = %s
                """,
                (store_id,),
            )
            row = cur.fetchone()
            cols = [desc[0] for desc in cur.description]
        return dict(zip(cols, row))
    finally:
        conn.close()


@app.post("/ask")
def ask(question: str):
    """Natural-language Q&A over the sales DB, powered by the agent."""
    try:
        from forecast_agent import answer_question
    except ImportError:
        raise HTTPException(status_code=501, detail="Agent module not configured.")
    return {"answer": answer_question(question)}
