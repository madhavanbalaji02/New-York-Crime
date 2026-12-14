from datetime import date

from nyc_crime_backend.models.existing import compstat_weekly as cw
from nyc_crime_backend.services.compstat_service import get_compstat


def _row(week_end, area_type, area_id, name, category, order, week, ytd):
    return {
        "week_start": date.fromordinal(week_end.toordinal() - 6),
        "week_end": week_end,
        "year": week_end.year,
        "area_type": area_type,
        "area_id": area_id,
        "area_name": name,
        "category": category,
        "sort_order": order,
        "is_major": category == "Robbery",
        "week": week,
        "week_prev": week + 1,
        "d28": week * 4,
        "d28_prev": week * 4,
        "ytd": ytd,
        "ytd_prev": ytd + 10,
        "chg_2yr": -5.0,
    }


async def test_latest_week_city_and_precinct(sqlite_session):
    old, new = date(2026, 11, 29), date(2026, 12, 6)
    await sqlite_session.execute(
        cw.insert(),
        [
            _row(old, "city", "city", "Citywide", "Robbery", 2, 200, 12_000),
            _row(new, "city", "city", "Citywide", "Total major felonies", 7, 2174, 107_645),
            _row(new, "city", "city", "Citywide", "Robbery", 2, 217, 12_536),
            _row(new, "precinct", "75", "75th Precinct", "Robbery", 2, 9, 385),
        ],
    )
    await sqlite_session.commit()

    city = (await get_compstat(sqlite_session)).report
    assert city.week_end == new
    assert [r.category for r in city.rows] == ["Robbery", "Total major felonies"]  # sort order
    assert city.source_url.endswith("cs-en-us-city.pdf")

    pct = (await get_compstat(sqlite_session, 75)).report
    assert (pct.area_name, pct.rows[0].week, pct.rows[0].ytd) == ("75th Precinct", 9, 385)
    assert pct.source_url.endswith("cs-en-us-075pct.pdf")


async def test_nothing_loaded_yet(sqlite_session):
    assert (await get_compstat(sqlite_session, 75)).report is None
