from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.routers.map import Granularity
from nyc_crime_backend.schemas.trend import TrendResponse
from nyc_crime_backend.services import trend_service

router = APIRouter(prefix="/api/trend", tags=["trend"])


@router.get("/{granularity}", response_model=TrendResponse)
async def get_trend(
    granularity: Granularity,
    days: int = Query(
        default=90,
        ge=7,
        le=730,
        description="Days of real data to return, ending at the last date with data.",
    ),
    geography_id: str | None = Query(
        default=None,
        max_length=10,
        description='Restrict to one area ("14", "BK0101"). Omit for the whole city.',
    ),
    session: AsyncSession = Depends(get_async_db),
) -> TrendResponse:
    return await trend_service.get_trend(session, granularity, days, geography_id)
