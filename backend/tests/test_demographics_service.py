from nyc_crime_backend.models.existing import complaint_demographics as cd
from nyc_crime_backend.services.demographics_service import get_demographics


def _row(role, age, sex, race, n, year=2024, crime="Robbery", borough="Brooklyn"):
    return {
        "year": year,
        "crime_type_clean": crime,
        "crime_category": "Violent",
        "precinct": 75,
        "borough": borough,
        "role": role,
        "age_group": age,
        "sex": sex,
        "race": race,
        "complaints": n,
    }


async def _seed(session):
    await session.execute(
        cd.insert(),
        [
            _row("victim", "25-44", "Female", "Black", 6),
            _row("victim", "Unknown", "Male", "Unknown", 4),
            _row("suspect", "18-24", "Male", "Black", 3),
            _row("suspect", "Unknown", "Other or not recorded", "Unknown", 7),
            _row("victim", "65+", "Female", "White", 50, crime="Burglary"),
            _row("suspect", "Unknown", "Male", "Unknown", 50, crime="Burglary"),
            _row("victim", "<18", "Male", "White", 9, year=2019),
            _row("suspect", "<18", "Male", "White", 9, year=2019),
        ],
    )
    await session.commit()


async def test_shares_per_role_keep_unknowns_and_age_order(sqlite_session):
    await _seed(sqlite_session)

    r = await get_demographics(sqlite_session, 2024, 2024, "Robbery", None)

    assert r.complaints == 10
    assert [s.label for s in r.victim.age_group] == ["25-44", "Unknown"]
    assert {s.label: s.share for s in r.victim.sex} == {"Female": 60.0, "Male": 40.0}
    # Unknown groups are kept, and listed last whatever their size.
    assert [s.label for s in r.suspect.sex] == ["Male", "Other or not recorded"]
    assert r.suspect.race[-1].label == "Unknown" and r.suspect.race[-1].share == 70.0


async def test_filters_years_type_and_borough(sqlite_session):
    await _seed(sqlite_session)

    every_type = await get_demographics(sqlite_session, 2024, 2024, None, None)
    assert every_type.complaints == 60
    with_2019 = await get_demographics(sqlite_session, 2019, 2024, None, "Brooklyn")
    assert with_2019.complaints == 69
    elsewhere = await get_demographics(sqlite_session, 2024, 2024, None, "Queens")
    assert elsewhere.complaints == 0 and elsewhere.victim.sex == []


async def test_demographics_route(client, monkeypatch):
    from nyc_crime_backend.services import demographics_service

    async def fake(session, start_year, end_year, crime_type, borough):
        return {
            "start_year": start_year,
            "end_year": end_year,
            "crime_type": crime_type,
            "borough": borough,
            "complaints": 0,
            "victim": {"age_group": [], "sex": [], "race": []},
            "suspect": {"age_group": [], "sex": [], "race": []},
        }

    monkeypatch.setattr(demographics_service, "get_demographics", fake)
    ok = await client.get("/api/analytics/demographics?start_year=2023&borough=Bronx")
    assert ok.status_code == 200 and ok.json()["borough"] == "Bronx"
    bad = await client.get("/api/analytics/demographics?borough=Narnia")
    assert bad.status_code == 422
