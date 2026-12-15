from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.analytics_session import get_analytics_db
from nyc_crime_backend.schemas.evaluation import EvaluationReport
from nyc_crime_backend.services import evaluation_service

router = APIRouter(prefix="/api/model-evaluation", tags=["evaluation"])


@router.get("", response_model=EvaluationReport)
async def get_model_evaluation(
    session: AsyncSession = Depends(get_analytics_db),
) -> EvaluationReport:
    """How the per-crime-type forecast compares with a seasonal naive baseline and a Poisson
    regression on held-out days: MAE, WAPE and 80% interval coverage, per area type and
    horizon. The latest evaluation per area type."""
    return await evaluation_service.latest_report(session)
