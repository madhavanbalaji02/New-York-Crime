"""The latest model evaluation per area type (written by the gold_ml pipeline)."""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.evaluation import model_evaluation as t
from nyc_crime_backend.schemas.evaluation import AreaEvaluation, EvaluationReport, EvaluationRow

AREA_ORDER = ("precinct", "council_district", "neighborhood")
MODEL_ORDER = ("seasonal_naive", "poisson_glm", "lightgbm")
HORIZON_ORDER = ("all", "1-7", "8-28", "29+")


async def latest_report(session: AsyncSession) -> EvaluationReport:
    latest = (
        select(t.c.area_type, func.max(t.c.process_date).label("process_date"))
        .group_by(t.c.area_type)
        .subquery()
    )
    rows = (
        await session.execute(
            select(t).join(
                latest,
                (t.c.area_type == latest.c.area_type) & (t.c.process_date == latest.c.process_date),
            )
        )
    ).all()
    by_area: dict[str, list] = {}
    for r in rows:
        by_area.setdefault(r.area_type, []).append(r)

    def rank(value: str, order: tuple[str, ...]) -> int:
        return order.index(value) if value in order else len(order)

    areas = []
    for area_type in sorted(by_area, key=lambda a: rank(a, AREA_ORDER)):
        group = sorted(
            by_area[area_type],
            key=lambda r: (
                r.series_scope,
                rank(r.horizon, HORIZON_ORDER),
                rank(r.model, MODEL_ORDER),
            ),
        )
        first = group[0]
        areas.append(
            AreaEvaluation(
                area_type=area_type,
                process_date=first.process_date,
                holdout_start=first.holdout_start,
                holdout_end=first.holdout_end,
                evaluated_at=max((r.evaluated_at for r in group if r.evaluated_at), default=None),
                rows=[
                    EvaluationRow(
                        model=r.model,
                        series_scope=r.series_scope,
                        horizon=r.horizon,
                        n=r.n,
                        mae=r.mae,
                        wape=r.wape,
                        coverage=r.coverage,
                    )
                    for r in group
                ],
            )
        )
    return EvaluationReport(areas=areas)
