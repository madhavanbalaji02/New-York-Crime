from datetime import date as date_type
from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.analytics_session import get_analytics_db
from nyc_crime_backend.schemas.studio import StudioSnapshotResponse
from nyc_crime_backend.services import studio_service

router = APIRouter(prefix="/api/studio", tags=["studio"])

# The area_type values written into studio_area_snapshot by the pipeline — the same three
# names /api/map uses.
AreaType = Literal["precinct", "council_district", "neighborhood"]


@router.get("/{area_type}", response_model=StudioSnapshotResponse)
async def get_studio(
    area_type: AreaType,
    date: date_type | None = Query(
        default=None,
        description=(
            "Target date being predicted. Defaults to the most recent target "
            "date available for this area_type."
        ),
    ),
    crime_type: str | None = Query(
        default=None,
        description=(
            "A specific crime type (e.g. Robbery, Petit Larceny), or a rollup name "
            "(violent_count, property_count, drug_count, weapon_count, "
            "total_count). Omit to return every crime type."
        ),
    ),
    crime_type_kind: Literal["specific", "broad_rollup", "total"] | None = Query(
        default=None,
        description="Filter to one kind of row: specific, broad_rollup, or total.",
    ),
    area_id: str | None = Query(
        default=None, max_length=10, description="Restrict to a single area."
    ),
    session: AsyncSession = Depends(get_analytics_db),
) -> StudioSnapshotResponse:
    return await studio_service.get_studio_snapshot(
        session,
        area_type=area_type,
        target_date=date,
        crime_type=crime_type,
        crime_type_kind=crime_type_kind,
        area_id=area_id,
    )
