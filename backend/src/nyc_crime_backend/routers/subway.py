from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.routers.analytics import Borough
from nyc_crime_backend.schemas.analytics import SubwayResponse
from nyc_crime_backend.services import subway_service

router = APIRouter(prefix="/api/subway", tags=["subway"])


@router.get("", response_model=SubwayResponse)
async def get_subway(
    year: int | None = Query(default=None, description="Defaults to the latest year."),
    borough: Borough | None = Query(default=None),
    min_ridership: int = Query(
        default=1_000_000, ge=0, description="Stations with fewer riders that year get no rate."
    ),
    session: AsyncSession = Depends(get_async_db),
) -> SubwayResponse:
    """Crime per subway rider: yearly totals and every station complex for one year."""
    return await subway_service.get_subway(session, year, borough, min_ridership)
