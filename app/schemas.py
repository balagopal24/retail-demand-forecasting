from pydantic import BaseModel
from typing import Optional, List


class ForecastRequest(BaseModel):
    store_id: int
    days: Optional[int] = 14


class ForecastPoint(BaseModel):
    sale_date: str
    predicted_sales: float


class ForecastResponse(BaseModel):
    store_id: int
    model_version: str = "v1-lightgbm"
    forecast: List[ForecastPoint]


class SaleOut(BaseModel):
    id: int
    store_id: int
    sale_date: str
    sales: Optional[float]
    customers: Optional[int]
    promo: Optional[bool]
    ingested_at: str
