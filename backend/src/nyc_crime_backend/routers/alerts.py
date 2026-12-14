from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.schemas.alerts import AlertsResponse
from nyc_crime_backend.services import alerts_service

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


@router.get("", response_model=AlertsResponse)
async def get_alerts(
    scope: alerts_service.Scope = "reported",
    session: AsyncSession = Depends(get_async_db),
) -> AlertsResponse:
    """Precinct x crime type combinations with an unusual increase in the latest 90 days."""
    return await alerts_service.get_alerts(session, scope)
