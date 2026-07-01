-- Retail Demand Forecasting: Database Schema

CREATE TABLE IF NOT EXISTS sales (
    id SERIAL PRIMARY KEY,
    source VARCHAR(50) NOT NULL DEFAULT 'simulated_feed',
    store_id INT NOT NULL,
    sale_date DATE NOT NULL,
    day_of_week INT,
    sales NUMERIC(12, 2),
    customers INT,
    open BOOLEAN,
    promo BOOLEAN,
    state_holiday VARCHAR(5),
    school_holiday BOOLEAN,
    store_type VARCHAR(5),
    assortment VARCHAR(5),
    competition_distance NUMERIC(10, 2),
    ingested_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sales_store_date ON sales (store_id, sale_date);
CREATE INDEX IF NOT EXISTS idx_sales_ingested_at ON sales (ingested_at DESC);

CREATE TABLE IF NOT EXISTS forecasts (
    id SERIAL PRIMARY KEY,
    store_id INT NOT NULL,
    forecast_date DATE NOT NULL,
    predicted_sales NUMERIC(12, 2),
    actual_sales NUMERIC(12, 2),       -- filled in once the real date passes (backtesting)
    model_version VARCHAR(50),
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_forecasts_store_date ON forecasts (store_id, forecast_date);
