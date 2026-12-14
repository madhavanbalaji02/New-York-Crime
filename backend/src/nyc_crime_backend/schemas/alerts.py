from pydantic import BaseModel


class Alert(BaseModel):
    precinct: int
    precinct_name: str
    borough: str | None
    crime_type: str
    observed: int  # complaints in the latest window
    expected: float  # mean of the same window in the baseline years
    ratio: float | None  # observed / expected; None when the baseline was zero
    p_value: float
    history: list[int]  # the same window 1, 2, 3 years before


class AlertsResponse(BaseModel):
    window_start: str
    window_end: str
    baseline_years: int
    scope: str  # "reported" (crimes with victims) or "all"
    tested: int  # precinct x crime type combinations checked
    skipped_precincts: list[int]  # new or redrawn precincts with no comparable baseline
    alerts: list[Alert]
