from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.schemas.geojson import FeatureCollection
from nyc_crime_backend.services import map_service

router = APIRouter(prefix="/api/map", tags=["map"])

# The three NYC area layers. The same names are used by the predictions table, the
# per-crime-type forecasts (/api/studio) and the pipeline, so there is no mapping layer.
Granularity = Literal["precinct", "council_district", "neighborhood"]


@router.get("/{granularity}", response_model=FeatureCollection)
async def get_map(
    granularity: Granularity,
    date: date | None = Query(
        default=None,
        description=(
            "If given and a prediction exists for this date, returns predicted "
            "counts (properties.source='prediction'). Otherwise falls back to "
            "all-time historical counts (properties.source='historical')."
        ),
    ),
    session: AsyncSession = Depends(get_async_db),
) -> FeatureCollection:
    return await map_service.get_map_geojson(session, granularity, date)
