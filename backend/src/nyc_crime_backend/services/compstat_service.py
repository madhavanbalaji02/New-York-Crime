"""NYPD's weekly CompStat numbers for the city or one precinct: the newest week loaded."""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.existing import compstat_weekly as cw
from nyc_crime_backend.schemas.compstat import CompstatReport, CompstatResponse, CompstatRow

PDF_URL = "https://www.nyc.gov/assets/nypd/downloads/pdf/crime_statistics/cs-en-us-{code}.pdf"


async def get_compstat(session: AsyncSession, precinct: int | None = None) -> CompstatResponse:
    area_type, area_id = ("precinct", str(precinct)) if precinct is not None else ("city", "city")
    where = (cw.c.area_type == area_type, cw.c.area_id == area_id)
    week_end = (await session.execute(select(func.max(cw.c.week_end)).where(*where))).scalar()
    if week_end is None:
        return CompstatResponse(report=None)
    rows = (
        await session.execute(
            select(cw).where(*where, cw.c.week_end == week_end).order_by(cw.c.sort_order)
        )
    ).all()
    first = rows[0]
    code = "city" if area_type == "city" else f"{int(area_id):03d}pct"
    return CompstatResponse(
        report=CompstatReport(
            area_type=area_type,
            area_id=area_id,
            area_name=first.area_name,
            week_start=first.week_start,
            week_end=first.week_end,
            year=first.year,
            rows=[
                CompstatRow(
                    category=r.category,
                    is_major=r.is_major,
                    week=r.week,
                    week_prev=r.week_prev,
                    d28=r.d28,
                    d28_prev=r.d28_prev,
                    ytd=r.ytd,
                    ytd_prev=r.ytd_prev,
                    chg_2yr=r.chg_2yr,
                )
                for r in rows
            ],
            source_url=PDF_URL.format(code=code),
        )
    )
