import math
from datetime import date, datetime, timedelta

from nyc_crime_backend.models.existing import crime_incidents as ci
from nyc_crime_backend.services import alerts_service as al


def test_poisson_sf_matches_known_values():
    assert al.poisson_sf(0, 3.0) == 1.0
    # P(X >= 1) = 1 - e^-3
    assert math.isclose(al.poisson_sf(1, 3.0), 1 - math.exp(-3), rel_tol=1e-9)
    # Far in the tail, still finite and tiny.
    assert 0 < al.poisson_sf(300, 100.0) < 1e-40


def test_windows_are_seasonally_matched():
    (start, end), past = al.windows(date(2026, 9, 30))
    assert (start, end) == (date(2026, 7, 3), date(2026, 10, 1))
    assert past[0] == (date(2025, 7, 3), date(2025, 10, 1))
    assert len(past) == al.BASELINE_YEARS


def test_score_flags_a_tripling_not_noise():
    _, p, ratio = al.score(60, [20, 18, 22])
    assert p < al.P_THRESHOLD and ratio == 3.0
    _, p, _ = al.score(24, [20, 18, 22])
    assert p > al.P_THRESHOLD


CATEGORY = {"Burglary": "Property", "Robbery": "Violent", "Dangerous Drugs": "Drug"}


def rows(n, day, crime="Burglary", precinct=75):
    t = datetime.combine(day, datetime.min.time()) + timedelta(hours=12)
    row = {
        "INCIDENT_DATE": t,
        "CRIME_TYPE_CLEAN": crime,
        "CRIME_CATEGORY": CATEGORY[crime],
        "PRECINCT": precinct,
        "COUNCIL_DISTRICT": 42,
        "NTA_CODE": "BK0503",
        "BOROUGH": "Brooklyn",
    }
    return [row] * n


def same_window(last, years_back, n, **kw):
    return rows(n, last.replace(year=last.year - years_back) - timedelta(days=10), **kw)


async def test_alerts_end_to_end(sqlite_session):
    al._cache.clear()
    last = date(2026, 9, 30)
    data = rows(60, last - timedelta(days=10))  # burglary tripled
    data += rows(21, last, crime="Robbery")  # ordinary
    data += rows(60, last - timedelta(days=3), crime="Dangerous Drugs")  # enforcement
    # Precinct 116 is new: nothing in its baseline at all.
    data += rows(80, last - timedelta(days=4), precinct=116)
    for back in (1, 2, 3):
        data += same_window(last, back, 20)
        data += same_window(last, back, 20, crime="Robbery")
        data += same_window(last, back, 10, crime="Dangerous Drugs")
    await sqlite_session.execute(ci.insert(), data)
    await sqlite_session.commit()

    r = await al.get_alerts(sqlite_session)
    assert r.window_end == "2026-09-30"
    assert r.skipped_precincts == [116]
    assert [(a.precinct, a.crime_type, a.observed, a.expected) for a in r.alerts] == [
        (75, "Burglary", 60, 20.0)
    ]
    assert r.alerts[0].history == [20, 20, 20]

    r_all = await al.get_alerts(sqlite_session, "all")
    assert {a.crime_type for a in r_all.alerts} == {"Burglary", "Dangerous Drugs"}
