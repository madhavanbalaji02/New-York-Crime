"""Query layer for the gold_ml per-crime-type predictions.

The one non-obvious thing here is picking the freshest row. Scoring batches
overlap: a batch scored on process_date P writes predictions for target
dates P+1..P+MAX_HORIZON, and the next day's batch covers an overlapping
span. So a single (area, crime_type, target_date) can legitimately have
several rows, differing in how far ahead they were looking. The newest
process_date is the best available answer for that target date (it saw the
most recent data and predicted at the shortest horizon), so every query
collapses to one row per (area_id, crime_type) via DISTINCT ON ordered by
process_date DESC — not a naive filter, which would return duplicates.
"""

from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.studio import studio_area_snapshot as t
from nyc_crime_backend.schemas.studio import (
    StudioAreaSnapshotItem,
    StudioSnapshotResponse,
)


async def _latest_target_date(session: AsyncSession, area_type: str) -> date | None:
    result = await session.execute(
        select(t.c.target_date)
        .where(t.c.area_type == area_type)
        .order_by(t.c.target_date.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def get_studio_snapshot(
    session: AsyncSession,
    area_type: str,
    target_date: date | None = None,
    crime_type: str | None = None,
    crime_type_kind: str | None = None,
    area_id: str | None = None,
) -> StudioSnapshotResponse:
    if target_date is None:
        target_date = await _latest_target_date(session, area_type)

    if target_date is None:
        return StudioSnapshotResponse(
            area_type=area_type,
            target_date=None,
            crime_type=crime_type,
            count=0,
            items=[],
        )

    stmt = (
        select(t)
        .where(t.c.area_type == area_type, t.c.target_date == target_date)
        # DISTINCT ON's expressions must be the leading ORDER BY terms, hence
        # the (area_id, crime_type) prefix before process_date DESC.
        .distinct(t.c.area_id, t.c.crime_type)
        .order_by(t.c.area_id, t.c.crime_type, t.c.process_date.desc())
    )
    if crime_type is not None:
        stmt = stmt.where(t.c.crime_type == crime_type)
    if crime_type_kind is not None:
        stmt = stmt.where(t.c.crime_type_kind == crime_type_kind)
    if area_id is not None:
        stmt = stmt.where(t.c.area_id == area_id)

    rows = (await session.execute(stmt)).mappings().all()

    items = [
        StudioAreaSnapshotItem(
            **row,
            horizon=(
                (row["target_date"] - row["process_date"]).days
                if row["target_date"] is not None and row["process_date"] is not None
                else None
            ),
        )
        for row in rows
    ]

    return StudioSnapshotResponse(
        area_type=area_type,
        target_date=target_date,
        crime_type=crime_type,
        count=len(items),
        items=items,
    )
