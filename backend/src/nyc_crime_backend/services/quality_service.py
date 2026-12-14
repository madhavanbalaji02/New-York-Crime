"""The latest run of the data-quality checks (nyc_crime_backend.quality writes them)."""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.models import DataQualityCheck as DQ
from nyc_crime_backend.schemas.quality import QualityCheck, QualityReport


async def latest_report(session: AsyncSession) -> QualityReport:
    run_at = (await session.execute(select(func.max(DQ.run_at)))).scalar()
    if run_at is None:
        return QualityReport(run_at=None, checks=[])
    rows = (await session.execute(select(DQ).where(DQ.run_at == run_at).order_by(DQ.id))).scalars()
    return QualityReport(
        run_at=run_at,
        checks=[
            QualityCheck(
                name=r.name, label=r.label, status=r.status, value=r.value, detail=r.detail
            )
            for r in rows
        ],
    )
