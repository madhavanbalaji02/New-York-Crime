import datetime as dt

from pydantic import BaseModel


class TrendPoint(BaseModel):
    date: dt.date
    count: float
    # 80% likely range, on forecast days past the real data (see ml/intervals.py).
    low: float | None = None
    high: float | None = None


class ForecastRange(BaseModel):
    coverage: float  # share of replayed days that landed inside the range
    horizon_days: int  # how far ahead the replay measured; later days reuse that spread
    origin_date: dt.date


class TrendResponse(BaseModel):
    granularity: str
    geography_id: str | None
    last_actual_date: dt.date | None
    actual: list[TrendPoint]
    predicted: list[TrendPoint]
    forecast_range: ForecastRange | None = None
