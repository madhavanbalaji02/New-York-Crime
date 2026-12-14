import datetime as dt

from pydantic import BaseModel


class CompstatRow(BaseModel):
    category: str
    is_major: bool  # one of the seven major felonies
    week: int | None
    week_prev: int | None  # the same week a year earlier
    d28: int | None
    d28_prev: int | None
    ytd: int | None
    ytd_prev: int | None
    chg_2yr: float | None  # % change in the year to date against two years earlier


class CompstatReport(BaseModel):
    area_type: str  # city | precinct
    area_id: str
    area_name: str
    week_start: dt.date
    week_end: dt.date
    year: int
    rows: list[CompstatRow]
    source_url: str


class CompstatResponse(BaseModel):
    report: CompstatReport | None  # None until the pipeline has loaded a week
