import datetime as dt

from pydantic import BaseModel


class QualityCheck(BaseModel):
    name: str
    label: str
    status: str  # pass | warn | fail
    value: float | None
    detail: str


class QualityReport(BaseModel):
    run_at: dt.datetime | None  # None until the pipeline has run the checks once
    checks: list[QualityCheck]
