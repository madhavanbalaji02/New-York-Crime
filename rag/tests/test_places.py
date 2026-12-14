"""Buildings and addresses -> areas, and the visit route (offline: backend and DB faked)."""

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


def test_shown_query_fills_in_values_and_weekday():
    day = dt.date(2026, 12, 15)  # a Tuesday: Postgres DOW 2
    p = places.params_for(40.713011, -74.013175, day, dt.date(2023, 10, 1), dt.date(2026, 10, 1))
    assert p["dow"] == 2 and p["lat_lo"] < 40.713011 < p["lat_hi"]
    text = places.shown_query(places.HOURLY_SQL.format(day=places.day_column(day)), p)
    assert "crimes_on_tuesdays" in text and "'2023-10-01'" in text and "%(" not in text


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


def test_visit_analyst_counts_around_the_building_and_reads_the_days_forecast(monkeypatch):
    _fake_backend(monkeypatch)
    seen = {}

    async def by_hour(day, start, end, *, lat=None, lon=None, area=None):
        seen.update(day=day, lat=lat, area=area)
        rows = [{"hour": h, "crimes_on_tuesdays": h % 5, "crimes_all_days": h} for h in range(24)]
        return ["hour", "crimes_on_tuesdays", "crimes_all_days"], rows, [], "SELECT ..."

    async def coverage():
        return dt.date(2026, 10, 1), dt.date(2026, 12, 21)

    async def total(area, start, end):
        return ["date", "predicted_crimes"], [{"date": "2026-12-15", "predicted_crimes": 10.2}], False

    monkeypatch.setattr(places, "crime_by_hour", by_hour)
    monkeypatch.setattr(agent.forecast, "forecast_coverage", coverage)
    monkeypatch.setattr(agent.forecast, "total_forecast", total)
    monkeypatch.setattr(agent, "emit", lambda *a: None)
    monkeypatch.setattr(agent, "today_ny", lambda: dt.date(2026, 12, 14))
    hit = asyncio.run(agent._locate_building("One Trade Center"))
    state = {"plan": {"time_start": "2026-12-15"}, "context": {"data_through": "2026-09-30"},
             "places": [hit]}
    out = asyncio.run(agent.visit_analyst(state))
    assert out["outcome"] == "answered" and len(out["rows"]) == 24
    assert seen["lat"] == 40.713011 and seen["area"] is None and seen["day"].isoweekday() == 2
    assert out["visit"]["area_forecast_for_day"]["predicted_crimes"] == 10.2
    assert "300 m" in out["visit"]["scope"]


def test_visit_without_a_place_asks_for_one(monkeypatch):
    monkeypatch.setattr(agent, "emit", lambda *a: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace())
    out = asyncio.run(agent.visit_analyst({"plan": {}, "context": {}, "places": []}))
    assert out["outcome"] == "no_valid_query"


def test_day_comparison_is_computed_not_guessed():
    week = [{"date": d, "predicted_crimes": v} for d, v in [
        ("2026-12-12", 9.0), ("2026-12-13", 7.8), ("2026-12-14", 9.6), ("2026-12-15", 10.2),
        ("2026-12-16", 10.3), ("2026-12-17", 10.4), ("2026-12-18", 10.4)]]
    text = agent._compare_day(week[3], week)
    assert "above the 6 nearby days' average of 9.6" in text
    assert "3 of those 6 days are predicted higher" in text
    assert agent._compare_day(None, week) is None


def test_visit_chart_is_hourly_bars():
    from nyc_crime_rag.charts import build_chart
    rows = [{"hour": h, "crimes_on_tuesdays": h % 7, "crimes_all_days": h} for h in range(24)]
    spec = {"mark": "bar", "x": "hour", "y": "crimes_on_tuesdays", "x_type": "ordinal"}
    assert build_chart(spec, ["hour", "crimes_on_tuesdays", "crimes_all_days"], rows)


def test_unresolved_place_is_tried_as_a_building(monkeypatch):
    """The planner put "one trade center" in places, not buildings (gpt-oss-20b did)."""
    _fake_backend(monkeypatch)

    async def no_area(run, name):
        return {"primary": None, "candidates": []}

    monkeypatch.setattr(agent, "aresolve_place", no_area)
    state = {"plan": {"intent": "visit", "places": ["one trade center"], "buildings": []},
             "context": {"window_start": "2022-01-01"}}
    out = asyncio.run(agent.route_node(state))
    assert out["route"] == "visit" and out["unresolved_places"] == []
    assert out["places"][0]["point"]["label"] == "One World Trade Center"
