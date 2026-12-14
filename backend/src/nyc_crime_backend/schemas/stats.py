from datetime import datetime

from pydantic import BaseModel


class OffenseTypeCount(BaseModel):
    offense_type: str
    count: int


class StatsSummary(BaseModel):
    total_crimes: int
    top_offense_types: list[OffenseTypeCount]
    date_range_start: datetime | None
    date_range_end: datetime | None
