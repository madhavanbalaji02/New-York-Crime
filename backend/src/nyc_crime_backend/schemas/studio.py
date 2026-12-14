from datetime import date, datetime

from pydantic import BaseModel


class StudioAreaSnapshotItem(BaseModel):
    area_type: str
    area_id: str | None
    area_name: str | None
    crime_type: str | None
    crime_type_kind: str | None
    predicted_count: float | None
    predicted_count_low: float | None
    predicted_count_high: float | None
    safety_score: float | None
    top_crime_1: str | None
    top_crime_2: str | None
    top_crime_3: str | None
    top_specific_crime_1: str | None
    top_specific_crime_2: str | None
    top_specific_crime_3: str | None
    count_7d: int | None
    violent_count_7d: int | None
    prediction_date: date | None
    target_date: date | None
    process_date: date | None
    model_name: str | None
    model_version: str | None
    run_id: str | None
    source_prediction_ts: datetime | None
    # How many days ahead this prediction looked: target_date - process_date.
    horizon: int | None


class StudioSnapshotResponse(BaseModel):
    area_type: str
    target_date: date | None
    crime_type: str | None
    count: int
    items: list[StudioAreaSnapshotItem]
