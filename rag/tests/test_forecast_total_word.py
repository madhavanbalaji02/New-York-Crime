"""The crime type the user names survives the word "total" (production turn of 2026-12-23).

"forecast daily robbery complaints ... Calculate the seven-day total" was answered with all
reported complaints: "total" read as "all crimes" kept the request from being planned by code,
the planner left the crime type out, and nothing noticed that the message named one.

Fakes only: synthetic rows, no network, no model."""

from __future__ import annotations

import datetime as dt
import math

import pytest
from test_explicit_forecast import (  # noqa: F401 (chat is a fixture)
    CUTOFF,
    DATES,
    EXACT,
    TODAY,
    bullet_rows,
    chat,
    lookup,
    turn,
)

from nyc_crime_rag import forecast_slots, quant

# The production question, on this suite's dates.
PRODUCTION = (
    "Using the currently deployed model, forecast daily robbery complaints for the 75th Precinct "
    "from December 20 through December 26, 2026. Show each date’s point forecast and 80% likely "
    "range. Calculate the seven-day total and daily mean using only the point forecasts. Do not "
    "add the daily interval bounds to create a weekly interval. Include the training-data cutoff, "
    "forecast horizon, model name, version, and issue time.")
ROBBERY_ROWS = ("by_type", "75th Precinct", ("Robbery",), DATES[0], DATES[-1])
AREA = {"intent": "forecast", "places": ["75th Precinct"]}


def types_queried(chat):  # noqa: F811
    return [(q[0], q[2]) for q in chat.queried]


# ── the production question ──


@pytest.mark.asyncio
async def test_the_production_question_is_a_robbery_forecast(chat):  # noqa: F811
    out, text, tm = await turn(chat, PRODUCTION)
    assert out["outcome"] == "answered" and out["validation"]["status"] == "code_built"
    assert chat.planned == 0 and chat.answered == 0 and tm.llm_calls == 0
    assert chat.queried == [ROBBERY_ROWS]
    assert out["plan"]["crime_types"] == ["Robbery"]
    assert "all reported complaints" not in text.lower()
    assert [r["date"] for r in out["rows"]] == [d.isoformat() for d in DATES]
    assert len(bullet_rows(text)) == 7 and all("likely range" in ln for ln in bullet_rows(text))
    # the period is the user's own, not a default
    assert out["forecast_slots"]["period_source"] == forecast_slots.PERIOD_USER
    # typed lineage, cutoff and horizon from the fixture rows
    assert out["parts"]["lineage"] == "recorded"
    assert "Model name: studio_precinct_lightgbm" in text
    assert f"Training-data cutoff: {CUTOFF}" in text and "Forecast horizon: 81 to 87 days" in text


@pytest.mark.asyncio
async def test_arithmetic_uses_unrounded_points_and_never_the_bounds(chat):  # noqa: F811
    out, text, _ = await turn(chat, PRODUCTION)
    d = {x["operation"]: x for x in out["derived"]}
    assert set(d) == {"total", "mean"}
    assert d["total"]["value"] == math.fsum(EXACT) and d["total"]["source_values"] == EXACT
    assert d["mean"]["value"] == math.fsum(EXACT) / 7
    assert {x["source_field"] for x in out["derived"]} == {"predicted"}
    assert f"{math.fsum(EXACT):.2f}" in text
    for shift in (-1.0, 1.5):  # the sums of the lower and of the upper bounds
        total = math.fsum(v + shift for v in EXACT)
        assert f"{total:.1f}" not in text and f"{total:.2f}" not in text
    assert out["parts"]["weekly_interval"] == "unavailable_by_design"


@pytest.mark.asyncio
async def test_an_evaluation_question_with_a_total_stays_robbery(chat):  # noqa: F811
    out, _, _ = await turn(chat, PRODUCTION + " Report the finalized MAE and sample size.")
    assert out["plan"]["crime_types"] == ["Robbery"] and chat.queried == [ROBBERY_ROWS]
    assert out["parts"]["evaluation"] and out["evaluation"]


@pytest.mark.parametrize("wording", [
    "Forecast total robbery complaints for", "Give the total of the robbery forecasts for",
    "Overall robbery forecast for", "Forecast total complaints of robbery for"])
@pytest.mark.asyncio
async def test_aggregation_words_never_replace_a_named_type(chat, wording):  # noqa: F811
    out, _, _ = await turn(chat, f"{wording} the 75th Precinct from December 20 to December 26")
    assert chat.planned == 0 and chat.queried == [ROBBERY_ROWS]
    assert out["plan"]["crime_types"] == ["Robbery"]


# ── the planner's output against the user's words ("next week" goes to the planner) ──


@pytest.mark.parametrize("planned", [
    [], ["Robbery"], ["Burglary"], ["all reported complaints"], ["Robbery", "Burglary"]])
@pytest.mark.asyncio
async def test_the_one_named_type_wins_over_the_planner(chat, planned):  # noqa: F811
    out, _, _ = await turn(
        chat, "Forecast robbery for the 75th Precinct next week and give the seven-day total. "
              "Do not add the bounds.", {**AREA, "crime_types": planned})
    assert chat.planned == 1 and out["outcome"] == "answered"
    assert types_queried(chat) == [("by_type", ("Robbery",))]


@pytest.mark.asyncio
async def test_an_unsupported_type_is_said_not_replaced(chat):  # noqa: F811
    out, text, _ = await turn(chat, "Forecast murders in the 75th Precinct next week, with the "
                                    "total", AREA)
    assert out["outcome"] == "clarify" and chat.queried == [] and "Murder" in text
    assert out["forecast_slots"]["reason"] == forecast_slots.UNSUPPORTED_CRIME_TYPE


@pytest.mark.asyncio
async def test_several_named_types_are_asked_about_not_guessed(chat):  # noqa: F811
    message = "Forecast robbery and burglary for the 75th Precinct next week"
    out, text, _ = await turn(chat, message, AREA)
    assert out["outcome"] == "clarify" and chat.queried == []
    assert "Robbery" in text and "Burglary" in text
    out, _, _ = await turn(chat, message, {**AREA, "crime_types": ["Robbery", "Burglary"]},
                           thread="t-2")
    assert types_queried(chat) == [("by_type", ("Robbery", "Burglary"))]  # as planned


@pytest.mark.parametrize("message", [
    "Forecast total complaints for the 75th Precinct next week",
    "Forecast all crimes for the 75th Precinct next week",
    "Forecast all reported complaints for the 75th Precinct next week",
    "Forecast the total for the 75th Precinct next week"])
@pytest.mark.asyncio
async def test_all_complaints_when_the_user_asks_for_them(chat, message):  # noqa: F811
    out, _, _ = await turn(chat, message, AREA)
    assert out["turn_slots"]["all_crimes"] is True
    assert types_queried(chat) == [("total", ())]


UNTOUCHED = [
    ("Compare the robbery forecast with burglary next week", []),
    ("Is the robbery forecast higher than usual next week?", []),
    ("Forecast complaints excluding robbery next week", []),
    ("Forecast all crimes, including robbery, next week", []),
    ("Robbery forecast for November 2026 in total", []),           # past
    ("How many robberies in total next week?", []),                # not a forecast request
    ("Forecast complaints near a property I own next week", []),
    ("Forecast drug complaints next week", ["Drug"]),              # the planner's reading
]


@pytest.mark.parametrize("message,planned", UNTOUCHED)
def test_what_is_never_repaired(message, planned):
    plan = {"intent": "forecast", "crime_types": planned, "places": []}
    assert forecast_slots.keep_named_type(plan, message, TODAY) == (plan, None)


def test_only_a_planned_forecast_is_repaired():
    for plan in ({"intent": "data", "crime_types": []}, {"intent": "visit", "crime_types": []},
                 {"intent": "forecast", "other_dataset": True, "crime_types": []}):
        assert forecast_slots.keep_named_type(plan, "Forecast robbery", TODAY) == (plan, None)


def test_a_place_name_is_not_a_crime_type():
    plan = {"intent": "forecast", "crime_types": [], "places": ["Arson Alley"]}
    assert forecast_slots.keep_named_type(plan, "Forecast for Arson Alley", TODAY) == (plan, None)


# ── follow-ups ──


@pytest.mark.parametrize("message", [
    "What is the total?", "Calculate their total and mean", "What's the average?", "total",
    "And the seven-day total?", "What is the total of the point forecasts?"])
@pytest.mark.asyncio
async def test_arithmetic_after_a_robbery_forecast_keeps_robbery(chat, message):  # noqa: F811
    await turn(chat, PRODUCTION)
    out, _, _ = await turn(chat, message)
    assert chat.planned == 0 and out["outcome"] == "answered"
    assert chat.queried == [ROBBERY_ROWS]
    assert out["derived"] and all(d["source_values"] == EXACT for d in out["derived"])


@pytest.mark.parametrize("message", ["total complaints", "all crimes", "all reported complaints"])
@pytest.mark.asyncio
async def test_all_crimes_after_a_robbery_forecast_changes_the_type(chat, message):  # noqa: F811
    await turn(chat, PRODUCTION)
    await turn(chat, message)
    assert chat.planned == 0 and types_queried(chat) == [("total", ())]


@pytest.mark.asyncio
async def test_total_on_an_all_complaints_forecast_stays_all_complaints(chat):  # noqa: F811
    await turn(chat, "Forecast all crimes for the 75th Precinct next week", AREA)
    for message in ("total", "What is the total?"):
        await turn(chat, message)
        assert chat.planned == 0 and types_queried(chat) == [("total", ())]


@pytest.mark.asyncio
async def test_a_pending_robbery_request_survives_a_total(chat):  # noqa: F811
    await turn(chat, "Forecast robbery", {"intent": "forecast", "crime_types": ["Robbery"]})
    await turn(chat, "Use the 75th Precinct for next week and also give me the seven-day total "
                     "please", AREA)
    assert types_queried(chat) == [("by_type", ("Robbery",))]


@pytest.mark.asyncio
async def test_a_total_after_a_historical_answer_is_not_forecast_arithmetic(chat):  # noqa: F811
    q = "How many robberies were there in total last month?"
    out, _, _ = await turn(chat, q, {"intent": "data", "crime_types": ["Robbery"]})
    assert chat.planned == 1 and out["plan"]["intent"] == "data" and chat.queried == []
    out, _, _ = await turn(chat, "What is the total?", {"intent": "data"})
    assert chat.planned == 1 and chat.queried == []


@pytest.mark.parametrize("message,expected", [
    ("What is the total?", True), ("Calculate their total and mean", True),
    ("What is the total for burglary?", False), ("What is the total in Queens?", False),
    ("What was the total last month?", False), ("What is the total complaints?", False),
    ("total", False)])
def test_bare_arithmetic(message, expected):
    assert quant.is_bare_arithmetic(message, quant.read(message)) is expected


# ── the readers ──


@pytest.mark.parametrize("message,expected", [
    ("total", True), ("overall", True), ("all crimes", True), ("total complaints", True),
    ("all reported complaints", True), ("todos los delitos", True),
    ("robbery, seven-day total", False), ("total robbery complaints", False),
    ("total complaints of robbery", False), ("robbery, not all crimes", False),
    ("robbery", False)])
def test_all_crimes_words(message, expected):
    assert forecast_slots.asks_all_crimes(message) is expected


@pytest.mark.asyncio
async def test_a_list_of_a_type_and_the_total_goes_to_the_planner():
    assert await forecast_slots.explicit_request(
        "Forecast robbery and total for the 75th Precinct from Dec 20 to Dec 26",
        TODAY, lookup) is None
    assert await forecast_slots.read_reply("robbery and total", TODAY, lookup) is None


@pytest.mark.asyncio
async def test_slot_replies():
    reply = await forecast_slots.read_reply("robbery total", TODAY, lookup)
    assert reply.crime_types == ["Robbery"] and not reply.all_crimes
    reply = await forecast_slots.read_reply("total for tomorrow", TODAY, lookup)
    assert reply.all_crimes and reply.bare_total
    assert reply.window.start == TODAY + dt.timedelta(days=1)
