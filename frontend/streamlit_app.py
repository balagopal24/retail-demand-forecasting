"""
frontend/streamlit_app.py
Live dashboard: simulated real-time sales feed + multi-day forecast chart
+ natural-language Q&A.

Run with: streamlit run frontend/streamlit_app.py
"""
import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Retail Demand Forecasting", layout="wide")
st.title("📈 Retail Demand Forecasting — LightGBM")

tab1, tab2, tab3 = st.tabs(["Live Feed", "Forecast", "Ask the Agent"])

with tab1:
    st.subheader("Recent sales (simulated live feed)")
    try:
        resp = requests.get(f"{API_URL}/sales/recent", params={"limit": 20})
        df = pd.DataFrame(resp.json())
        if not df.empty:
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No sales yet — start the simulator: `python src/simulator.py`")
    except requests.exceptions.ConnectionError:
        st.error("API not reachable. Start it with: `uvicorn app.main:app --reload`")

    if st.button("Refresh now"):
        st.rerun()

with tab2:
    st.subheader("Forecast future sales")
    col1, col2 = st.columns(2)
    with col1:
        store_id = st.number_input("Store ID", min_value=1, value=1, step=1)
    with col2:
        days = st.slider("Days to forecast", min_value=3, max_value=30, value=14)

    if st.button("Generate Forecast"):
        try:
            r = requests.post(f"{API_URL}/forecast", json={"store_id": int(store_id), "days": int(days)})
            r.raise_for_status()
            data = r.json()
            forecast_df = pd.DataFrame(data["forecast"])
            forecast_df["sale_date"] = pd.to_datetime(forecast_df["sale_date"])
            st.line_chart(forecast_df.set_index("sale_date")["predicted_sales"])
            st.dataframe(forecast_df, use_container_width=True)
        except Exception as e:
            st.error(f"Forecast failed: {e}")

with tab3:
    st.subheader("Ask a question about the sales data")
    question = st.text_input("e.g. What is the average sales for store 1 during promo days?")
    if st.button("Ask"):
        try:
            r = requests.post(f"{API_URL}/ask", params={"question": question})
            r.raise_for_status()
            st.write(r.json()["answer"])
        except Exception as e:
            st.error(f"Agent query failed: {e}")
