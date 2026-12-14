import datetime as dt

from pydantic import BaseModel


class TrendPoint(BaseModel):
    date: dt.date
    count: float


class TrendResponse(BaseModel):
    granularity: str
    geography_id: str | None
    last_actual_date: dt.date | None
    actual: list[TrendPoint]
    predicted: list[TrendPoint]
