"""Buildings and addresses -> areas, and the hourly-pattern route (offline: backend and DB
faked; tests/test_safety_time.py covers personal-safety questions end to end)."""

import asyncio
import datetime as dt
from types import SimpleNamespace

import pytest

from nyc_crime_rag import agent
from nyc_crime_rag.tools import places


@pytest.mark.parametrize("typed,label,ok", [
    ("One Trade Center", "ONE WORLD TRADE CENTER, New York, NY, USA", True),
    ("Empire State Building", "EMPIRE STATE BUILDING, New York, NY, USA", True),
    ("350 5th Ave", "350 5 AVENUE, New York, NY, USA", True),
    ("Barclays Center", "BARCLAY'S CENTER, Brooklyn, NY, USA", True),
    # GeoSearch's best guess for an area or a foreign place is some random venue
    ("Harlem", "HARLEM PREP MIDDLE SCHOOL, New York, NY, USA", False),
    ("Bed-Stuy", "UNCOMMON BED STUY EAST MS, Brooklyn, NY, USA", False),
    ("Kingston, Jamaica", "8510 KINGSTON PLACE, Jamaica Estates, NY, USA", False),
])
def test_geocoder_match_must_contain_what_was_typed(typed, label, ok):
    assert places.plausible(typed, label) is ok


def test_window_is_the_latest_whole_years():
    assert places.window(dt.date(2026, 9, 30)) == (dt.date(2023, 10, 1), dt.date(2026, 10, 1))


def test_pattern_query_is_for_the_area_and_fills_in_values_and_weekday():
    area = {"area_type": "neighborhood", "id": "MN0101", "name": "Financial District"}
    sql, p = places.pattern_query(area, 6, dt.date(2023, 10, 1), dt.date(2026, 10, 1))
    assert p == {"area": "MN0101", "start": dt.date(2023, 10, 1), "end": dt.date(2026, 10, 1),
                 "dow": 0}  # Sunday: Python weekday 6, Postgres DOW 0
    text = places.shown_query(sql, p)
    assert '"NTA_CODE" = \'MN0101\'' in text and "'2023-10-01'" in text and "%(" not in text
    assert "DOW" in text and "LATITUDE" not in text and "crimes_all_days" not in text
    sql_all, p_all = places.pattern_query(area, None, dt.date(2023, 10, 1), dt.date(2026, 10, 1))
    assert "DOW" not in sql_all and "dow" not in p_all
    precinct = {"area_type": "precinct", "id": "1", "name": "1st Precinct"}
    assert places.pattern_query(precinct, None, dt.date(2023, 10, 1),
                                dt.date(2026, 10, 1))[1]["area"] == 1


def _fake_backend(monkeypatch):
    async def get(path, params):
        if path == "/api/place/search":
            return [{"label": "ONE WORLD TRADE CENTER, New York, NY, USA", "lat": 40.713011,
                     "lon": -74.013175, "borough": "Manhattan"}]
        return {"neighborhood": {"id": "MN0101", "name": "Financial District-Battery Park City"},
                "precinct": {"id": "1", "name": "1st Precinct"}}
    monkeypatch.setattr(places, "_get", get)


def test_building_resolves_to_its_neighborhood_with_the_point(monkeypatch):
    _fake_backend(monkeypatch)
    hit = asyncio.run(agent._locate_building("One Trade Center"))
    assert hit["primary"]["id"] == "MN0101" and hit["point"]["label"] == "One World Trade Center"
    assert [c["area_type"] for c in hit["candidates"]] == ["neighborhood", "precinct"]


def test_building_label_keeps_apostrophes(monkeypatch):
    async def get(path, params):
        if path == "/api/place/search":
            return [{"label": "BARCLAY'S CENTER, Brooklyn, NY, USA", "lat": 40.682579,
                     "lon": -73.975263, "borough": "Brooklyn"}]
        return {"neighborhood": {"id": "BK0602", "name": "Park Slope"}, "precinct": None}
    monkeypatch.setattr(places, "_get", get)
    assert asyncio.run(agent._locate_building("Barclays Center"))["point"]["label"] == \
        "Barclay's Center"


def test_pattern_analyst_counts_the_neighborhood_not_the_building(monkeypatch):
    _fake_backend(monkeypatch)
    seen = {}

    async def counts(area, weekday, start, end):
        seen.update(area=area, weekday=weekday, start=start, end=end)
        return {h: h % 5 for h in range(24)}, "SELECT ..."

    monkeypatch.setattr(places, "hourly_counts", counts)
    monkeypatch.setattr(agent, "emit", lambda *a: None)
    monkeypatch.setattr(agent.resolve, "today_nyc", lambda: dt.date(2026, 12, 19))
    hit = asyncio.run(agent._locate_building("One Trade Center"))
    state = {"plan": {}, "context": {"data_through": "2026-09-30"}, "places": [hit],
             "message": "Show the historical hourly complaint pattern near One World Trade "
                        "Center on Sundays."}
    out = asyncio.run(agent.pattern_analyst(state))
    assert out["outcome"] == "answered" and len(out["rows"]) == 24
    assert seen["area"]["id"] == "MN0101" and seen["weekday"] == 6
    assert (seen["start"], seen["end"]) == (dt.date(2023, 10, 1), dt.date(2026, 10, 1))
    p = out["pattern"]
    assert p["landmark"] == "One World Trade Center" and p["area_kind"] == "neighborhood"
    assert (p["start"], p["end"], p["n_days"]) == ("2023-10-01", "2026-09-30", 157)
    assert out["columns"] == ["hour", "hour_of_day", "reported_complaints_total",
                              "average_reported_complaints_per_sunday"]
    assert out["rows"][4]["average_reported_complaints_per_sunday"] == round(4 / 157, 2)


def test_pattern_without_a_place_asks_for_one(monkeypatch):
    monkeypatch.setattr(agent, "emit", lambda *a: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace())
    out = asyncio.run(agent.pattern_analyst({"plan": {}, "context": {}, "places": []}))
    assert out["outcome"] == "no_valid_query"


def test_pattern_chart_says_what_was_measured():
    from nyc_crime_rag import safety
    from nyc_crime_rag.charts import build_chart
    columns, rows = safety.pattern_rows({h: h % 7 for h in range(24)}, 157, 6)
    chart = safety.pattern_chart(build_chart(
        {"mark": "bar", "x": "hour", "y": columns[-1], "x_type": "ordinal"}, columns, rows),
        {"weekday": 6, "n_days": 157, "start": "2023-10-01", "end": "2026-09-30"})
    assert chart["title"] == ("Average reported complaints per Sunday, by hour (157 Sundays, "
                              "2023-10-01 to 2026-09-30)")
    assert chart["encoding"]["y"]["title"] == "Average reported complaints per comparable day"
    assert chart["encoding"]["x"]["title"] == "Hour of day"


def test_unresolved_place_is_tried_as_a_building(monkeypatch):
    """The planner put "one trade center" in places, not buildings (gpt-oss-20b did)."""
    _fake_backend(monkeypatch)

    async def no_area(run, name):
        return {"primary": None, "candidates": []}

    monkeypatch.setattr(agent, "aresolve_place", no_area)
    state = {"plan": {"intent": "visit", "places": ["one trade center"], "buildings": []},
             "context": {"window_start": "2022-01-01"},
             "message": "hourly pattern of reported complaints near one trade center"}
    out = asyncio.run(agent.route_node(state))
    assert out["route"] == "pattern" and out["unresolved_places"] == []
    assert out["places"][0]["point"]["label"] == "One World Trade Center"
    # The same place, asked as "when should I go": the fixed limitation, not the data.
    out = asyncio.run(agent.route_node({**state, "message": "when should I go to one trade "
                                                            "center"}))
    assert out["route"] == "safety"
