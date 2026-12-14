from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.async_session import get_async_db
from nyc_crime_backend.schemas.quality import QualityReport
from nyc_crime_backend.services import quality_service

router = APIRouter(prefix="/api/quality", tags=["quality"])


@router.get("", response_model=QualityReport)
async def get_quality(session: AsyncSession = Depends(get_async_db)) -> QualityReport:
    """The latest data-quality check results from the pipeline."""
    return await quality_service.latest_report(session)
