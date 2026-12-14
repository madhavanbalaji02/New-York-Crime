from datetime import date

from nyc_crime_backend.models.existing import neighborhood_names
from nyc_crime_backend.models.existing import shooting_incidents as si
from nyc_crime_backend.services.shootings_service import get_shootings


def _shot(key, day, nta="MN0502", borough="Manhattan", victims=None, murders=None, hour=22):
    return {
        "incident_key": key,
        "occur_date": day,
        "year": day.year,
        "hour": hour,
        "borough": borough,
        "precinct": 14,
        "nta_code": nta,
        "council_district": 3,
        "location_type": "STREET",
        "inside": "OUTSIDE",
        "victims": victims,
        "murders": murders,
        "latitude": 40.75612345,
        "longitude": -73.98654321,
    }


async def _seed(session):
    await session.execute(
        neighborhood_names.update()
        .where(neighborhood_names.c.nta_code == "MN0502")
        .values(population=20_000)
    )
    await session.execute(
        si.insert(),
        [
            _shot("1", date(2024, 3, 1), victims=2, murders=1),
            _shot("2", date(2024, 7, 4), victims=1, murders=0, hour=1),
            _shot("3", date(2025, 1, 9)),  # after the archive: victims unknown
            _shot("4", date(2025, 2, 9), nta="BK0101", borough="Brooklyn"),
        ],
    )
    await session.commit()


async def test_yearly_trend_keeps_unknown_victims_null(sqlite_session):
    await _seed(sqlite_session)

    r = await get_shootings(sqlite_session, 2024, 2025, None, None)

    assert r.incidents == 4
    assert r.data_through == "2025-02-09"
    by_year = {y.year: y for y in r.by_year}
    assert (by_year[2024].incidents, by_year[2024].victims, by_year[2024].murders) == (2, 3, 1)
    assert by_year[2025].victims is None and by_year[2025].murders is None
    assert r.by_hour[22] == 3 and r.by_hour[1] == 1


async def test_top_areas_rate_per_year_and_rounded_points(sqlite_session):
    await _seed(sqlite_session)

    r = await get_shootings(sqlite_session, 2024, 2025, "Manhattan", 2024)

    top = r.top_areas[0]
    assert top.name == "Midtown-Times Square" and top.incidents == 3
    # 3 incidents / 20,000 residents / 2 years = 7.5 per 100k a year
    assert top.per_100k == 7.5
    assert r.points_year == 2024 and len(r.points) == 2
    assert r.points[0].lat == 40.756 and r.points[0].lon == -73.987
