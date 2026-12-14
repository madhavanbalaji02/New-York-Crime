from nyc_crime_backend.models.existing import subway_station_stats as ss
from nyc_crime_backend.services.subway_service import get_subway


def _row(year, sid, riders, n, borough="Manhattan", months=12):
    return {
        "year": year,
        "station_complex_id": sid,
        "station_complex": f"Station {sid}",
        "borough": borough,
        "latitude": 40.7,
        "longitude": -73.9,
        "months": months,
        "ridership": riders,
        "complaints": n,
        "felonies": n // 2,
        "per_million_riders": round(n / riders * 1e6, 2),
    }


async def test_latest_year_by_default_and_ridership_floor(sqlite_session):
    await sqlite_session.execute(
        ss.insert(),
        [
            _row(2025, "1", 4_000_000, 40),
            _row(2025, "2", 200_000, 6, borough="Bronx"),
            _row(2026, "1", 3_000_000, 30, months=9),
        ],
    )
    await sqlite_session.commit()

    r = await get_subway(sqlite_session, None, None, 1_000_000)
    assert r.year == 2026 and r.years == [2025, 2026]
    assert r.by_year[1].months == 9 and r.by_year[1].per_million_riders == 10.0

    r = await get_subway(sqlite_session, 2025, None, 1_000_000)
    rates = {s.station_complex_id: s.per_million_riders for s in r.stations}
    assert rates == {"1": 10.0, "2": None}  # station 2 is below the floor
    assert r.by_year[0].complaints == 46

    bronx = await get_subway(sqlite_session, 2025, "Bronx", 0)
    assert [s.station_complex_id for s in bronx.stations] == ["2"]
    assert bronx.stations[0].per_million_riders == 30.0
