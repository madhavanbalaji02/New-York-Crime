from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.routers.analytics import Borough
from nyc_crime_backend.schemas.analytics import ShootingsResponse
from nyc_crime_backend.services import shootings_service

router = APIRouter(prefix="/api/shootings", tags=["shootings"])


@router.get("", response_model=ShootingsResponse)
async def get_shootings(
    start_year: int = Query(default=2006, description="First year included, inclusive."),
    end_year: int = Query(default=2100, description="Last year included, inclusive."),
    borough: Borough | None = Query(default=None),
    points_year: int | None = Query(
        default=None, description="Year of the map points; defaults to the latest year."
    ),
    session: AsyncSession = Depends(get_async_db),
) -> ShootingsResponse:
    """NYPD shooting incidents: yearly trend, hour of day, hardest-hit neighborhoods and map
    points for one year."""
    return await shootings_service.get_shootings(
        session, start_year, end_year, borough, points_year
    )
