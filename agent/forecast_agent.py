"""
agent/forecast_agent.py

A lightweight Gemini-powered agent that answers natural-language questions
about the sales database by translating them into SQL and summarizing results.

Requires: GEMINI_API_KEY in environment.
Get a free key at: https://aistudio.google.com/apikey
"""
import os
import sys
import json
from google import genai
from google.genai import types

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "db"))
from init_db import get_connection  # noqa: E402

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_NAME = "gemini-2.5-flash"

SCHEMA_DESCRIPTION = """
Table: sales
Columns: id, source, store_id, sale_date, day_of_week, sales, customers,
         open, promo, state_holiday, school_holiday, store_type, assortment,
         competition_distance, ingested_at

Table: forecasts
Columns: id, store_id, forecast_date, predicted_sales, actual_sales,
         model_version, created_at
"""

SQL_SYSTEM_PROMPT = f"""You translate natural-language questions about a retail
sales database into a single read-only PostgreSQL SELECT query.

{SCHEMA_DESCRIPTION}

Rules:
- Output ONLY the SQL query, no explanation, no markdown fences.
- Never write INSERT/UPDATE/DELETE/DROP statements.
- Always include a LIMIT clause (max 50) unless the question asks for an aggregate.
"""


def _generate_sql(question: str) -> str:
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SQL_SYSTEM_PROMPT,
            temperature=0,
            max_output_tokens=300,
        ),
    )
    sql = response.text.strip().strip("`").strip()
    if sql.lower().startswith("sql"):
        sql = sql[3:].strip()
    if not sql.lower().startswith("select"):
        raise ValueError(f"Refused unsafe or invalid query: {sql}")
    return sql


def _run_query(sql: str):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
        return [dict(zip(cols, r)) for r in rows]
    finally:
        conn.close()


def answer_question(question: str) -> str:
    sql = _generate_sql(question)
    results = _run_query(sql)

    summary_prompt = (
        f"Question: {question}\n"
        f"SQL used: {sql}\n"
        f"Query results (JSON): {json.dumps(results, default=str)[:4000]}\n\n"
        "Summarize the answer in 2-3 plain-English sentences."
    )
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=summary_prompt,
        config=types.GenerateContentConfig(max_output_tokens=300),
    )
    return response.text.strip()


if __name__ == "__main__":
    print(answer_question("What is the average sales for store 1 on promo days?"))
