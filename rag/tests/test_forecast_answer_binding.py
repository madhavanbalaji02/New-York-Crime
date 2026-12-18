"""Forecast answers: correctly structured summaries pass, altered ones are rejected.

Production (2026-12-18, Queens / Violent, 8 daily rows summed from neighborhoods): both answer
attempts were rejected (invalid_claim + unbound_number, then contract + unbound_number) and the
data-only answer was shown. Reproduced here with synthetic rows of the same shape; the causes
were (1) borough/citywide rows labelled with the studio code "violent_count", so a claim saying
"Violent" (the packet's own crime type) failed; (2) dates written in words ("December 17", the
training cutoff "September 30, 2026") made their day numbers unbound figures; (3) count units
with a qualifier ("violent complaints", "complaints per day") were unknown; (4) "over the 8
days" was an unbound number. A figure written beside another row's date used to pass; it is now
rejected."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import pytest
from plans import area

from nyc_crime_rag import agent
from nyc_crime_rag import claims as claim_rules
from nyc_crime_rag.agent import FORECAST_SEMANTICS, build_evidence, parse_contract, validate_answer
from nyc_crime_rag.observability import problem_kinds
from nyc_crime_rag.tools import forecast as forecast_tool

QUEENS = area("borough", "Queens", "Queens")
P75 = area("precinct", 75, "75th Precinct")
VALUES = [51.9, 53.8, 57.9, 61.1, 51.7, 50.2, 49.8, 0.0]
DATES = [(dt.date(2026, 12, 17) + dt.timedelta(days=i)).isoformat() for i in range(8)]


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics"))


def borough_state(label: str = "Violent") -> dict:
    """What the forecast analyst hands the answer node for Queens / Violent (no range)."""
    rows = [{"area": "Queens", "date": d, "crime_type": label, "predicted": v}
            for d, v in zip(DATES, VALUES, strict=True)]
    return _state(rows, ["area", "date", "crime_type", "predicted"], QUEENS)


def precinct_state() -> dict:
    """One precinct, per crime type, with the 10th-90th percentile range."""
    rows = [{"area": "75th Precinct", "date": DATES[0], "crime_type": "Robbery",
             "predicted": 4.2, "low": 2.0, "high": 7.0},
            {"area": "75th Precinct", "date": DATES[1], "crime_type": "Robbery",
             "predicted": 0.0, "low": 0.0, "high": 1.0}]
    return _state(rows, ["area", "date", "crime_type", "predicted", "low", "high"], P75)


def _state(rows, columns, place) -> dict:
    return {"plan": {"intent": "forecast", "standalone_question": "Forecast",
                     "crime_types": [rows[0]["crime_type"]], "time_start": DATES[0],
                     "time_end": DATES[-1], "dataset": "forecast"},
            "context": {"data_through": "2026-09-30", "dataset_version": "pg:test"},
            "columns": columns, "rows": rows, "semantics": FORECAST_SEMANTICS.as_dict(),
            "language": "forecast", "query": "forecast source=studio", "places": [place],
            "outcome": "answered", "route": "forecast",
            "caveats": [("These are model forecasts of reported complaints (expected daily "
                         "counts), not observed crimes and not a measure of anyone's personal "
                         "risk."),
                        ("The newest per-crime-type batch was trained on data through "
                         "2026-09-30.")],
            "description": {"dataset": "forecast", "period": f"{DATES[0]} to {DATES[-1]}",
                            "period_source": "user_explicit"}}


def claim(ev, i, value, dims, column="predicted", bound=None, unit="complaints",
          ctype="forecast"):
    c = {"claim_type": ctype, "metric": column, "value": value, "unit": unit,
         "dimensions": dims,
         "evidence": {"query_id": claim_rules.query_id(ev.query, ev.params), "row_id": f"r{i}",
                      "column": column}}
    if ctype == "forecast":
        c["bound"] = bound or claim_rules.forecast_role(column)
    return c


def summary_claim(ev, stat="total", unit="complaints"):
    return {"claim_type": "forecast", "bound": "prediction", "metric": "predicted",
            "value": ev.summary["predicted"][stat], "unit": unit,
            "dimensions": {"area": "Queens"},
            "evidence": {"query_id": "summary", "row_id": "predicted", "column": stat}}


def check(state, text, claims_fn) -> list[str]:
    """Problem kinds of one written answer, through the real contract parser and validator."""
    ev = build_evidence(state)
    raw = text + "\n<<<META>>>" + json.dumps({"claims": claims_fn(ev), "chart": None})
    t, meta, contract = parse_contract(raw)
    problems, _ = validate_answer(t, ev, meta.get("claims"))
    return problem_kinds(contract + problems)


def Q(**dims):
    return {"area": "Queens", **dims}


# ── correctly structured forecast summaries are accepted ──

ACCEPTED = [
    ("the packet's crime type name",
     "Queens is forecast to have 51.9 reported violent complaints on 2026-12-17.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0], crime_type="Violent"))]),
    ("borough dimension", "Queens is forecast to have 51.9 complaints on 2026-12-17.",
     lambda ev: [claim(ev, 0, 51.9, {"borough": "Queens", "date": DATES[0]})]),
    ("a date written in words", "Queens is forecast to have 51.9 complaints on December 17.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]))]),
    ("a date dimension in words", "Queens: 51.9 expected complaints on 2026-12-17.",
     lambda ev: [claim(ev, 0, 51.9, Q(date="December 17"))]),
    ("a date dimension in words with its year", "Queens: 51.9 complaints on Dec 17, 2026.",
     lambda ev: [claim(ev, 0, 51.9, Q(date="Dec 17, 2026"))]),
    ("abbreviated dates", "Queens: 51.9 on Dec 17 and 53.8 on Dec 18.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0])), claim(ev, 1, 53.8, Q(date=DATES[1]))]),
    ("Spanish dates", "Queens: 51.9 el 17 de diciembre y 53.8 el 18 de diciembre.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0])), claim(ev, 1, 53.8, Q(date=DATES[1]))]),
    ("a range of daily values",
     "Daily forecasts for Queens range from 49.8 (2026-12-23) to 61.1 (2026-12-20).",
     lambda ev: [claim(ev, 6, 49.8, Q(date=DATES[6])), claim(ev, 3, 61.1, Q(date=DATES[3]))]),
    ("the period, then a row date",
     "From 2026-12-17 to 2026-12-24, Queens peaks at 61.1 on 2026-12-20.",
     lambda ev: [claim(ev, 3, 61.1, Q(date=DATES[3], crime_type="Violent"))]),
    ("between the period dates",
     "Between 2026-12-17 and 2026-12-24, Queens peaks at 61.1 on December 20.",
     lambda ev: [claim(ev, 3, 61.1, Q(date=DATES[3]))]),
    ("a period range in the figure's clause (dash)",
     "Over 2026-12-17–2026-12-24 Queens peaks at 61.1.",
     lambda ev: [claim(ev, 3, 61.1, Q(date=DATES[3]))]),
    ("a period range in the figure's clause (through)",
     "For Dec 17 through Dec 24 the Queens peak is 61.1 expected complaints.",
     lambda ev: [claim(ev, 3, 61.1, Q(date=DATES[3]))]),
    ("the period's day count and total",
     "Over the 8 days, Queens totals {total} expected complaints.",
     lambda ev: [summary_claim(ev)]),
    ("the training cutoff in words",
     "Queens: 51.9 on 2026-12-17; the model was trained on data through September 30, 2026.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]))]),
    ("a crime-type qualified unit", "Queens: 51.9 on 2026-12-17.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]), unit="violent complaints")]),
    ("per day on a daily row", "Queens: 51.9 on 2026-12-17.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]), unit="expected complaints per day")]),
    ("a metric_value claim on the prediction", "Queens: 51.9 on 2026-12-17.",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]), ctype="metric_value")]),
    ("a numbered list", "Daily forecast for Queens:\n1. 2026-12-17: 51.9\n2. 2026-12-18: 53.8",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0])), claim(ev, 1, 53.8, Q(date=DATES[1]))]),
    ("a zero forecast with its claim", "Queens is forecast to have 0.0 on 2026-12-24.",
     lambda ev: [claim(ev, 7, 0.0, Q(date=DATES[7]))]),
]


@pytest.mark.parametrize("name,text,claims_fn", ACCEPTED, ids=[a[0] for a in ACCEPTED])
def test_correct_forecast_summaries_pass(name, text, claims_fn):
    state = borough_state()
    if "{total}" in text:
        ev = build_evidence(state)
        text = text.format(total=ev.summary["predicted"]["total"])
    assert check(state, text, claims_fn) == []


def test_interval_bounds_bind_to_their_own_cells():
    text = ("In the 75th Precinct, 4.2 robbery complaints are expected on 2026-12-17, likely "
            "between 2.0 and 7.0.")
    good = lambda ev: [claim(ev, 0, 4.2, {"area": "75th Precinct", "date": DATES[0]}),
                       claim(ev, 0, 2.0, {"date": DATES[0]}, column="low"),
                       claim(ev, 0, 7.0, {"date": DATES[0]}, column="high")]
    assert check(precinct_state(), text, good) == []


# ── altered claims and prose are rejected ──

REJECTED = [
    ("the row's old studio code", lambda ev: [claim(ev, 0, 51.9, Q(crime_type="violent_count"))],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("another crime type", lambda ev: [claim(ev, 0, 51.9, Q(crime_type="Property"))],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("an altered value", lambda ev: [claim(ev, 0, 52.9, Q(date=DATES[0]))],
     "Queens: 52.9 on 2026-12-17.", "invalid_claim"),
    ("an altered date dimension", lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[2]))],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("a date dimension in words for another day",
     lambda ev: [claim(ev, 0, 51.9, Q(date="December 19"))],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("a date dimension in words with the wrong year",
     lambda ev: [claim(ev, 0, 51.9, Q(date="Dec 17, 2025"))],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("another date in the prose (ISO)", lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]))],
     "Queens is forecast to have 51.9 complaints on 2026-12-19.", "wrong_row"),
    ("another date in the prose (words)", lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]))],
     "Queens is forecast to have 51.9 complaints on December 19.", "wrong_row"),
    ("dates swapped between two figures",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0])), claim(ev, 1, 53.8, Q(date=DATES[1]))],
     "Queens: 51.9 on Dec 18, and 53.8 on Dec 17.", "wrong_row"),
    ("another area in the prose", lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]))],
     "Brooklyn is forecast to have 51.9 complaints on 2026-12-17.", "wrong_area"),
    ("a unit of another crime type",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]), unit="robbery complaints")],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("an unknown qualifier",
     lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]), unit="dangerous complaints")],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("per day on a total", lambda ev: [summary_claim(ev, unit="complaints per day")],
     "Queens totals {total} complaints.", "invalid_claim"),
    ("a rate unit on a count", lambda ev: [claim(ev, 0, 51.9, Q(date=DATES[0]), unit="percent")],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
    ("a day count that is not the period's", lambda ev: [],
     "Over the next 7 days the forecast is in the table.", "unbound_number"),
    ("an unclaimed figure", lambda ev: [], "Queens: 51.9 on 2026-12-17.", "unbound_number"),
    ("a zero written without a claim", lambda ev: [],
     "Queens has zero expected complaints on 2026-12-24.", "unbound_number"),
    ("a malformed reference", lambda ev: [{**claim(ev, 0, 51.9, Q()),
                                           "evidence": {"row_id": "r0"}}],
     "Queens: 51.9 on 2026-12-17.", "invalid_claim"),
]


@pytest.mark.parametrize("name,claims_fn,text,kind", REJECTED, ids=[r[0] for r in REJECTED])
def test_altered_forecast_answers_are_rejected(name, claims_fn, text, kind):
    state = borough_state()
    if "{total}" in text:
        text = text.format(total=build_evidence(state).summary["predicted"]["total"])
    assert kind in check(state, text, claims_fn)


@pytest.mark.parametrize("name,claims_fn,text,kind", [
    ("the lower bound as the prediction",
     lambda ev: [claim(ev, 0, 2.0, {"date": DATES[0]}, column="low", bound="prediction")],
     "Expected: 2.0 on 2026-12-17.", "invalid_claim"),
    ("the upper bound as the lower",
     lambda ev: [claim(ev, 0, 7.0, {"date": DATES[0]}, column="high", bound="lower")],
     "At least 7.0 on 2026-12-17.", "invalid_claim"),
    ("a bound value from the other bound",
     lambda ev: [claim(ev, 0, 7.0, {"date": DATES[0]}, column="low")],
     "At least 7.0 on 2026-12-17.", "invalid_claim"),
    ("a bound claimed as a metric_value",
     lambda ev: [claim(ev, 0, 2.0, {"date": DATES[0]}, column="low", ctype="metric_value")],
     "At least 2.0 on 2026-12-17.", "invalid_claim"),
    ("a bound of another day",
     lambda ev: [claim(ev, 1, 1.0, {"date": DATES[1]}, column="high")],
     "At most 1.0 on 2026-12-17.", "wrong_row"),
])
def test_altered_interval_bounds_are_rejected(name, claims_fn, text, kind):
    assert kind in check(precinct_state(), text, claims_fn)


def test_malformed_contracts_stay_rejected():
    for raw in ('text\n<<<META>>>\n```json\n{"claims": []}\n```', "text only",
                'text\n<<<META>>>{"claims": [}'):
        assert parse_contract(raw)[2]


# ── the forecast tool labels rows with the catalog names ──


def test_studio_codes_become_catalog_names():
    for name, code in forecast_tool.STUDIO_ROLLUPS.items():
        assert forecast_tool.display_crime_type(code) == name
        assert forecast_tool.studio_crime_type(name) == code
    assert forecast_tool.display_crime_type("Robbery") == "Robbery"
    assert forecast_tool.display_crime_type("total_count") == "All reported complaints"


@pytest.mark.asyncio
async def test_borough_rows_carry_the_catalog_name(monkeypatch):
    class Conn:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    async def fetch(_conn, _sql, params):
        assert params["types"] == ["violent_count"]  # still queried by studio code
        return (["date", "crime_type", "predicted"],
                [{"date": DATES[0], "crime_type": "violent_count", "predicted": 51.9}], False)

    monkeypatch.setattr(forecast_tool, "connection", lambda *a, **k: Conn())
    monkeypatch.setattr(forecast_tool, "fetch", fetch)
    monkeypatch.setattr(forecast_tool, "settings",
                        lambda: SimpleNamespace(pg_analytics_db="analytics"))
    _, rows, _ = await forecast_tool.crime_type_forecast(
        QUEENS["primary"], ["Violent"], dt.date(2026, 12, 17), dt.date(2026, 12, 17))
    assert rows[0]["crime_type"] == "Violent"


# ── the answer loop: one retry, then data-only; no extra model calls ──


@pytest.mark.asyncio
@pytest.mark.parametrize("attempts,status,calls", [
    (["good"], "passed", 1),
    (["bad", "good"], "regenerated", 2),
    (["bad", "bad"], "data_only", 2),
])
async def test_one_retry_then_data_only(monkeypatch, attempts, status, calls):
    state = borough_state()
    ev = build_evidence(state)
    replies = {
        "good": "Queens: 51.9 expected complaints on December 17.\n<<<META>>>" + json.dumps(
            {"claims": [claim(ev, 0, 51.9, Q(date=DATES[0], crime_type="Violent"))],
             "chart": None}),
        "bad": "Queens: 51.9 on December 19.\n<<<META>>>" + json.dumps(
            {"claims": [claim(ev, 0, 51.9, Q(date=DATES[0]))], "chart": None}),
    }
    made = []

    async def write(_system, _user):
        made.append(1)
        return parse_contract(replies[attempts[len(made) - 1]])

    monkeypatch.setattr(agent, "_write", write)
    text, _, validation = await agent.validated_answer(state, ev)
    assert validation["status"] == status and len(made) == calls
    if status == "data_only":
        assert "Queens, 2026-12-17, Violent" in text and "violent_count" not in text
