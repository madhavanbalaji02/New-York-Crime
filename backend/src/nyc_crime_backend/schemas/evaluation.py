import datetime as dt

from pydantic import BaseModel


class EvaluationRow(BaseModel):
    model: str  # seasonal_naive | poisson_glm | lightgbm
    series_scope: str  # all (every crime type and rollup) | total (all complaints)
    horizon: str  # all | 1-7 | 8-28 | 29+ days after the last data
    n: int
    mae: float
    wape: float | None
    coverage: float | None  # share of actual counts inside the 80% interval


class AreaEvaluation(BaseModel):
    area_type: str
    process_date: dt.date
    holdout_start: dt.date
    holdout_end: dt.date
    evaluated_at: dt.datetime | None
    rows: list[EvaluationRow]


class EvaluationReport(BaseModel):
    areas: list[AreaEvaluation]  # empty until the forecast pipeline has run once
