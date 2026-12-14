from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.schemas.compstat import CompstatResponse
from nyc_crime_backend.services import compstat_service

router = APIRouter(prefix="/api/compstat", tags=["compstat"])


@router.get("", response_model=CompstatResponse)
async def get_compstat(
    precinct: int | None = Query(default=None, ge=1, le=123, description="Omit for the city."),
    session: AsyncSession = Depends(get_async_db),
) -> CompstatResponse:
    """NYPD's latest weekly CompStat numbers (preliminary), citywide or for one precinct."""
    return await compstat_service.get_compstat(session, precinct)
