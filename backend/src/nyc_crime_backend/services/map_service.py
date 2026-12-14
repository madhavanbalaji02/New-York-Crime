"""Aggregates crime counts by geography and merges them onto boundary GeoJSON, from one of
two sources:

- Predictions (predictions table, written daily by predict_daily.py): used when the caller
  asks for a specific date and a prediction exists for it — every day from the last real
  crime data through forecast_days_ahead days past today (plus the backtested past days).
- Historical (crime_incidents, all-time aggregate): the fallback whenever no date is given
  or no prediction exists for the requested date.

IDs are strings everywhere: neighborhoods are NTA codes ("BK0101"), and precincts / council
districts are their numbers as text ("14"), which is what the boundary files' normalised
`area_id` property holds and what predictions.geography_id stores.

Features are built from the boundary file, not from the count/prediction query, so areas
with no data in range still appear on the map at 0 instead of being silently absent from
the FeatureCollection.

Rates: the boundary files carry each area's 2020 Census population (the pipeline's
population.py), so every feature also gets `rate_per_100k` — crimes per 100,000 residents,
per day for a forecast, and for the historical view per year over the LATEST 12 MONTHS of data
(`rate_period` says which). Not the all-time count averaged over twenty years: precincts were
created and redrawn (the 116th opened in 2023; late reports leave it stray records back to
2006), and the 2020 population describes today's city better than 2006's.
Areas with fewer than MIN_RATE_POPULATION residents (parks, airports, cemeteries) get no rate:
a park with a dozen residents would otherwise top the city. Non-residential neighborhoods get
none either, whatever their census count: Rikers Island's 3,772 "residents" are inmates.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import Integer, String, Table, cast, false, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.models import Prediction
from nyc_crime_backend.models.existing import (
    council_district_names,
    crime_incidents,
    neighborhood_names,
    precinct_names,
)
from nyc_crime_backend.schemas.geojson import Feature, FeatureCollection
from nyc_crime_backend.services import boundary_service

BOUNDARY_ID_FIELD = "area_id"
MIN_RATE_POPULATION = 1_000  # same threshold as airflow/nyc_crime_scripts/population.py


def rate_per_100k(count: float, population: Any, nta_type: str | None = None) -> float | None:
    """Crimes per 100,000 residents, or None when the area has too few residents for a rate
    to mean anything, or isn't a residential neighborhood (nta_type: neighborhoods only)."""
    if not isinstance(population, int | float) or population < MIN_RATE_POPULATION:
        return None
    if nta_type is not None and nta_type != "residential":
        return None
    return round(count / population * 100_000, 2)


@dataclass(frozen=True)
class GranularityConfig:
    column: str  # crime_incidents column to group by
    name_table: Table
    name_id_col: str
    name_col: str


GRANULARITY_CONFIG: dict[str, GranularityConfig] = {
    "precinct": GranularityConfig("PRECINCT", precinct_names, "precinct_id", "precinct_name"),
    "council_district": GranularityConfig(
        "COUNCIL_DISTRICT",
        council_district_names,
        "council_district_id",
        "council_district_name",
    ),
    "neighborhood": GranularityConfig("NTA_CODE", neighborhood_names, "nta_code", "nta_name"),
}


def area_id_expr(granularity: str):
    """The granularity's crime_incidents column as text, matching boundary/prediction IDs."""
    return cast(crime_incidents.c[GRANULARITY_CONFIG[granularity].column], String)


def area_filter(granularity: str, geography_id: str):
    """`column == id` with the id in the column's own type, so the (area, date) index is
    used — comparing area_id_expr() would cast every row and scan the table."""
    col = crime_incidents.c[GRANULARITY_CONFIG[granularity].column]
    if isinstance(col.type, Integer):
        try:
            return col == int(geography_id)
        except ValueError:
            return false()
    return col == geography_id


async def get_names_by_id(session: AsyncSession, granularity: str) -> dict[str, str]:
    config = GRANULARITY_CONFIG[granularity]
    rows = await session.execute(
        select(config.name_table.c[config.name_id_col], config.name_table.c[config.name_col])
    )
    return {str(raw_id): name for raw_id, name in rows if raw_id is not None}


def _build_feature_collection(
    granularity: str,
    counts_by_id: dict[str, float],
    names_by_id: dict[str, str],
    source: str,
    yearly_counts: dict[str, float] | None = None,
) -> FeatureCollection:
    """`yearly_counts`: each area's crimes over the latest 12 months, for the historical view's
    per-year rate; None for a forecast day, whose rate is per day from its own count."""
    features: list[Feature] = []
    for boundary_feature in boundary_service.get_boundary_features(granularity):
        props = boundary_feature.get("properties", {})
        raw_id: Any = props.get(BOUNDARY_ID_FIELD)
        if raw_id is None:
            continue
        geo_id = str(raw_id)
        count = counts_by_id.get(geo_id, 0)
        population = props.get("population")
        features.append(
            Feature(
                geometry=boundary_feature["geometry"],
                properties={
                    "geography_id": geo_id,
                    "geography_type": granularity,
                    "name": names_by_id.get(geo_id) or props.get("name"),
                    "borough": props.get("borough"),
                    "crime_count": count,
                    "population": population,
                    "rate_per_100k": rate_per_100k(
                        count if yearly_counts is None else yearly_counts.get(geo_id, 0),
                        population,
                        props.get("nta_type"),
                    ),
                    "rate_period": "day" if yearly_counts is None else "year",
                    "source": source,
                },
            )
        )
    return FeatureCollection(features=features)


async def get_crime_counts_geojson(session: AsyncSession, granularity: str) -> FeatureCollection:
    """All-time historical aggregate — the fallback when no prediction is available for the
    requested date."""
    id_expr = area_id_expr(granularity)
    area_col = crime_incidents.c[GRANULARITY_CONFIG[granularity].column]
    date_col = crime_incidents.c.INCIDENT_DATE
    counts_rows = await session.execute(
        select(id_expr.label("geo_id"), func.count().label("count"))
        .where(area_col.is_not(None))
        .group_by(id_expr)
    )
    counts_by_id: dict[str, float] = {str(row.geo_id): row.count for row in counts_rows}
    names_by_id = await get_names_by_id(session, granularity)

    yearly_counts: dict[str, float] = {}
    last = (await session.execute(select(func.max(date_col)))).scalar()
    if last is not None:
        start = _as_date(last) - timedelta(days=365)
        yearly_rows = await session.execute(
            select(id_expr.label("geo_id"), func.count().label("count"))
            .where(area_col.is_not(None), date_col > start)
            .group_by(id_expr)
        )
        yearly_counts = {str(row.geo_id): row.count for row in yearly_rows}
    return _build_feature_collection(
        granularity, counts_by_id, names_by_id, source="historical", yearly_counts=yearly_counts
    )


def _as_date(value: Any) -> date:
    """SQLite (tests) returns timestamps as strings; Postgres returns datetimes."""
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    return value.date() if hasattr(value, "date") else value


async def get_predictions_geojson(
    session: AsyncSession, granularity: str, target_date: date
) -> FeatureCollection | None:
    """Returns None (not an empty FeatureCollection) when no prediction row exists for this
    date/granularity, so the caller can distinguish "no prediction yet, fall back" from
    "predicted zero everywhere"."""
    rows = await session.execute(
        select(Prediction.geography_id, Prediction.predicted_count).where(
            Prediction.geography_type == granularity, Prediction.date == target_date
        )
    )
    counts_by_id = {str(geo_id): predicted for geo_id, predicted in rows}
    if not counts_by_id:
        return None
    names_by_id = await get_names_by_id(session, granularity)
    return _build_feature_collection(granularity, counts_by_id, names_by_id, source="prediction")


async def get_map_geojson(
    session: AsyncSession, granularity: str, target_date: date | None
) -> FeatureCollection:
    """Reads from the predictions table when a prediction exists for the requested date;
    falls back to all-time historical counts otherwise."""
    if target_date is not None:
        predicted = await get_predictions_geojson(session, granularity, target_date)
        if predicted is not None:
            return predicted
    return await get_crime_counts_geojson(session, granularity)
