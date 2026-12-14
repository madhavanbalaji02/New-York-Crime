from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.schemas.stats import StatsSummary
from nyc_crime_backend.services import stats_service

router = APIRouter(prefix="/api/stats", tags=["stats"])


@router.get("/summary", response_model=StatsSummary)
async def get_stats_summary(session: AsyncSession = Depends(get_async_db)) -> StatsSummary:
    return await stats_service.get_summary_stats(session)
