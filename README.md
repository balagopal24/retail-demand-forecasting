# 📈 Retail Demand Forecasting — LightGBM Time Series Pipeline

An end-to-end time-series forecasting system that predicts daily store-level
sales using LightGBM, with hand-engineered lag/rolling/calendar features,
served through FastAPI, with a simulated real-time POS feed, a Gemini-powered
natural-language query agent, and a live Streamlit dashboard.

## Why LightGBM for time series?

LightGBM has no built-in notion of "time" — unlike ARIMA/Prophet, it just
sees rows of features. So this project does the feature engineering that
makes a gradient-boosted tree model competitive with classical time-series
methods: lag features (sales 1/7/14/28 days ago), rolling mean/std windows,
and calendar features (day-of-week, month, holiday flags). This is the
standard approach used in most real-world retail forecasting systems and in
winning Kaggle solutions for this exact dataset.

## Why "simulated" real-time

Same reasoning as in prior projects in this series: a true real-time POS
feed isn't something a portfolio project can legitimately access. Instead,
`src/simulator.py` drips historical rows into PostgreSQL at randomized
intervals — the same pattern used to test real streaming pipelines (Kafka
producers do this in dev/test routinely). The API, agent, and dashboard read
from the database with no knowledge of how it was populated.

## Architecture

```
 [simulator.py] --inserts--> [PostgreSQL] <--reads-- [FastAPI] <--queries-- [Streamlit UI]
                                                          |
                                                          v
                                              [forecaster.py: recursive
                                               multi-day-ahead prediction]
                                                          |
                                              [forecast_agent.py: Gemini NL->SQL]
```

## Project Structure

```
retail-demand-forecasting/
├── db/                  # schema.sql, connection helper
├── data/                # raw + processed Rossmann dataset
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py   # lags, rolling stats, calendar features
│   ├── train.py                  # LightGBM, time-series-correct split
│   ├── evaluate.py               # feature importance, forecast vs actual
│   ├── forecaster.py             # recursive N-day-ahead prediction
│   └── simulator.py              # simulated live POS feed
├── agent/                # Gemini NL->SQL agent
├── app/                   # FastAPI service
├── frontend/              # Streamlit dashboard
├── models/                # saved model + diagnostics
├── tests/
├── docker-compose.yml
└── Dockerfile
```

## What this project demonstrates

1. **Time-series-correct evaluation** — validation split is strictly by
   date (last 6 weeks held out), never randomly shuffled, since shuffling
   would leak future information into training
2. **Lag & rolling-window feature engineering** — the core skill that makes
   tree-based models work on sequential data
3. **LightGBM specifics** — native categorical feature handling, early
   stopping on a validation set, feature importance analysis
4. **Recursive multi-step forecasting** — each predicted day feeds into the
   next day's lag features, since real future sales aren't available
5. **Production-style serving** — FastAPI with per-store forecast endpoint
6. **Simulated streaming ingestion** — standard dev/test pattern for
   pipelines that will later connect to a true real-time source
7. **LLM agent integration** — natural-language Q&A over the sales DB

## Setup

### 1. Get the dataset
Download the **Rossmann Store Sales** dataset from Kaggle (`train.csv` and
`store.csv`) and place them at:
```
data/raw/train.csv
data/raw/store.csv
```

### 2. Install dependencies
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in your GEMINI_API_KEY
```

### 3. Start Postgres
```bash
docker compose up -d postgres
python db/init_db.py
```
Note: Postgres is mapped to port **5433** by default to avoid colliding with
any local Postgres install. Adjust `DB_PORT` in `.env` if you change it.

### 4. Run the ML pipeline
```bash
python src/data_preprocessing.py
python src/train.py
python src/evaluate.py
```

### 5. Start the simulator, API, and dashboard (3 terminals)
```bash
python src/simulator.py
uvicorn app.main:app --reload
streamlit run frontend/streamlit_app.py
```

Visit `http://localhost:8501` for the dashboard, `http://localhost:8000/docs`
for the API.

### 6. Run tests
```bash
pytest tests/
```

## Results

| Metric | Value |
|--------|-------|
| RMSE   | _fill in after running train.py_ |
| MAE    | _fill in_ |
| MAPE   | _fill in_ |

## Future improvements
- Add Optuna hyperparameter tuning
- Compare against a baseline (naive last-value or seasonal-naive forecast)
- Add per-store backtesting to `forecasts` table for tracking drift over time
- Swap the simulator for a licensed real-time POS/inventory API

## License
MIT. Dataset license follows its original Kaggle source (Rossmann Store Sales).
