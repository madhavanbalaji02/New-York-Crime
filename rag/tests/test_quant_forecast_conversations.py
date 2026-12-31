"""Quantitative forecast conversations through the whole graph (fakes only: planner, place
lookup, forecast tables, forecast ledger and answer model; synthetic data; no model calls).

Reproduces the production conversation of 2026-12-18:
  1. a compound question (7-day forecast + total/mean + lineage + evaluation) failed with the
     generic error;
  2. a simple explicit forecast in the same thread failed too;
  3. the same simple forecast in a new thread worked;
  4. "Using those seven point forecasts, calculate their total and daily mean" failed.

What the tests pin (DESIGN.md "Quantitative forecast follow-ups"):
- a turn that fails (any stage), is rate limited or is cancelled commits nothing: the stored
  slots, previous plan and history are exactly what they were;
- arithmetic runs in code over the full-precision point forecasts only, re-running the stored
  typed forecast request, never reading prose; bounds are never added up;
- lineage and evaluation come only from ledger rows; missing is "not recorded" or "not
  available", never zero, never inferred; n < 30 is insufficient evidence.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import math
import re

import pytest
from test_forecast_conversation import Chat

from nyc_crime_rag import agent, answer_cache, api, evidence, llm, quant
from nyc_crime_rag import claims as claim_rules

pytestmark = pytest.mark.asyncio

COMPOUND = (
    "Using the currently deployed model, forecast daily robbery complaints for the 75th "
    "Precinct for the next seven days. For every date, show the point forecast and its 80% "
    "likely interval. Calculate the seven-day total and daily mean from the point forecasts. "
    "Do not add the daily lower and upper bounds to create a weekly interval; if a "
    "statistically valid weekly interval is unavailable, say so. Include the model name and "
    "version, forecast issue time, training-data cutoff, forecast horizon and whether the "
    "period was explicitly requested or defaulted. Then report the latest finalized "
    "out-of-sample MAE, WAPE, bias, interval coverage and sample size for the closest "
    "available matching evaluation slice. If no finalized evaluation exists or the sample "
    "contains fewer than 30 observations, report insufficient evidence rather than estimating "
    "accuracy. Do not describe the result as a probability of crime, personal risk, safe or "
    "dangerous.")
SIMPLE = ("Forecast robbery complaints for the 75th Precinct from December 19 through December "
          "25, 2026. Show each date’s point forecast and 80% likely range.")
FOLLOW_UP = ("Using those seven point forecasts, calculate their total and daily mean. Do not "
             "add the lower or upper bounds.")
ROBBERY_75 = {"intent": "forecast", "crime_types": ["Robbery"], "places": ["75th Precinct"]}

DATES = [dt.date(2026, 12, 19) + dt.timedelta(days=i) for i in range(7)]
NEXT_7 = [dt.date(2026, 12, 18) + dt.timedelta(days=i) for i in range(7)]
CUTOFF = "2026-09-30"
# Full precision: every displayed value (1 decimal) and every 2-decimal rounding differs.
EXACT = [3.0449, 2.5449, 4.0449, 1.9449, 3.4449, 2.2449, 5.1449]
TOTAL = math.fsum(EXACT)              # 22.4143 -> "22.41"
MEAN = TOTAL / 7                      # 3.20204... -> "3.20"
SUM_SHOWN = sum(round(v, 1) for v in EXACT)       # 22.1: the rounded display values
SUM_2DP = sum(round(v, 2) for v in EXACT)         # 22.38: values rounded to 2 decimals
LOW = [v - 1.0 for v in EXACT]
HIGH = [v + 1.5 for v in EXACT]
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def model_rows(start, end):
    days = (end - start).days + 1
    out = []
    for i in range(days):
        d = start + dt.timedelta(days=i)
        v = EXACT[i % 7]
        out.append({"date": d.isoformat(), "crime_type": "Robbery", "predicted": round(v, 1),
                    "low": round(v - 1.0, 1), "high": round(v + 1.5, 1),
                    "predicted_exact": v, "issued_cutoff": dt.date(2026, 9, 30)})
    return out


def ledger_rows(dates, commit=COMMIT, version="7"):
    return [{"target_date": d, "training_data_cutoff": dt.date(2026, 9, 30),
             "forecast_created_at": "2026-12-17T23:05:00+00:00",
             "horizon_days": (d - dt.date(2026, 9, 30)).days,
             "predicted_mean": EXACT[i % 7], "interval_level": 0.8,
             "model_run_id": "precinct-run-42", "model_name": "studio_precinct_lightgbm",
             "model_version": version, "code_commit": commit} for i, d in enumerate(dates)]


def evaluation_rows(n=120, interval_n=120):
    base = {"horizon_bucket": "all", "n": n, "mae": 1.234, "wape": 0.412, "bias": -0.118,
            "interval_coverage": 0.79, "interval_n": interval_n, "interval_level": 0.8,
            "period_start": "2026-04-01", "period_end": "2026-06-30",
            "evaluated_at": "2026-12-15T04:00:00+00:00", "model_run_id": "precinct-run-30",
            "outcome_data_version": "nypd-2026q3", "finalized_through": "2026-08-31",
            "model_version": "5"}
    return [{**base, "crime_target": "Robbery", "geography_id": "75"},
            {**base, "crime_target": "Robbery", "geography_id": "all", "n": 5000}]


class QuantChat(Chat):
    """Chat with full-precision forecast rows and a fake forecast ledger."""

    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        self.last_day = dt.date(2026, 12, 31)
        self.ledger = "full"   # full | empty | missing_fields | error
        self.evals = "full"    # full | empty | small | error
        self.ledger_reads = 0
        self.gate: asyncio.Event | None = None  # set: the forecast query waits on it
        self.query_waiting = asyncio.Event()    # the forecast query began and waits on the gate

        async def by_type(area_, types, start, end):
            self.queries.append(("by_type", area_ and area_["name"], tuple(types), start, end))
            if self.gate is not None:
                self.query_waiting.set()
                await self.gate.wait()
            cols = ["date", "crime_type", "predicted", "low", "high", "predicted_exact",
                    "issued_cutoff"]
            return cols, model_rows(start, end), False

        async def lineage(area_, crime_type, dates, cutoffs):
            self.ledger_reads += 1
            assert crime_type == "Robbery" and cutoffs == [dt.date(2026, 9, 30)]
            if self.ledger == "error":
                raise RuntimeError("relation forecast_issued does not exist")
            if self.ledger == "empty":
                return []
            if self.ledger == "missing_fields":
                return ledger_rows(dates, commit=None, version="7")
            return ledger_rows(dates)

        async def evaluations(area_, crime_type, bucket):
            self.ledger_reads += 1
            if self.evals == "error":
                raise RuntimeError("permission denied")
            if self.evals == "empty":
                return []
            if self.evals == "small":
                return [r | {"n": 12, "interval_n": 12} for r in evaluation_rows()]
            return evaluation_rows()

        monkeypatch.setattr(agent.forecast, "crime_type_forecast", by_type)
        monkeypatch.setattr(agent.forecast, "lineage", lineage)
        monkeypatch.setattr(agent.forecast, "evaluations", evaluations)

    async def state(self, thread="t-1") -> dict:
        return (await self.graph.aget_state({"configurable": {"thread_id": thread}})).values

    async def committed(self, thread="t-1") -> dict:
        v = await self.state(thread)
        return {k: json.loads(json.dumps(v.get(k), default=str))
                for k in ("forecast_slots", "last", "turns")}


@pytest.fixture
def chat(monkeypatch):
    return QuantChat(monkeypatch)


def derived(chat) -> dict:
    return {d["operation"]: d for d in chat.out.get("derived") or []}


# ── 1-7: the forecast and arithmetic on it ──


@pytest.mark.usefixtures("model_writes")
async def test_01_seven_day_forecast(chat, monkeypatch):
    # The answer model's packet: the written-answer path (the code-built answer keeps the full
    # precision out too: tests/test_explicit_forecast.py).
    monkeypatch.setattr(agent.forecast_answer, "compose", lambda *a, **k: None)
    out = await chat.say(SIMPLE, ROBBERY_75)
    assert out["outcome"] == "answered" and len(out["rows"]) == 7
    assert [r["date"] for r in out["rows"]] == [d.isoformat() for d in DATES]
    # the full-precision values stay out of the table and out of the answer model's packet
    assert out["columns"] == ["area", "date", "crime_type", "predicted", "low", "high"]
    assert all("predicted_exact" not in r and "issued_cutoff" not in r for r in out["rows"])
    assert "3.0449" not in chat.packets[-1] and "predicted_exact" not in chat.packets[-1]
    assert out["forecast_exact"][0] == {"predicted": 3.0449, "cutoff": CUTOFF}


async def test_02_follow_up_total_and_mean(chat):
    """Reproduces test 4: on main the follow-up gave no total or mean (and in production a
    generic error); the arithmetic stage did not exist."""
    await chat.say(SIMPLE, ROBBERY_75)
    out = await chat.say(FOLLOW_UP)  # no planner output queued: it must not be called
    assert chat.planned == 0
    assert out["outcome"] == "answered"
    # the stored typed request re-run exactly: same area, crime type and dates
    assert chat.queried == [("by_type", "75th Precinct", ("Robbery",), DATES[0], DATES[-1])]
    assert set(derived(chat)) == {"total", "mean"}
    assert "22.41" in out["answer"] and "3.20" in out["answer"]
    assert out["parts"] == {"forecast": "answered", "aggregations": "answered"}


async def test_03_sum_and_mean_use_point_values_only(chat):
    await chat.say(SIMPLE, ROBBERY_75)
    await chat.say(FOLLOW_UP)
    d = derived(chat)
    assert {x["source_field"] for x in d.values()} == {"predicted"}
    assert d["total"]["source_values"] == EXACT and d["total"]["n"] == 7
    assert d["total"]["source_dates"] == [x.isoformat() for x in DATES]
    assert d["total"]["source_rows"] == [f"r{i}" for i in range(7)]


async def test_04_daily_bounds_are_not_aggregated(chat):
    await chat.say(SIMPLE, ROBBERY_75)
    out = await chat.say(FOLLOW_UP)
    for bound in (LOW, HIGH):
        assert f"{math.fsum(bound):.2f}" not in out["answer"]
        assert f"{sum(round(v, 1) for v in bound):.1f}" not in out["answer"]
    with pytest.raises(quant.AggregationError):
        quant.compute(out["columns"], out["rows"], out["forecast_exact"], ["total"], "low")
    with pytest.raises(quant.AggregationError):
        quant.compute(out["columns"], out["rows"], out["forecast_exact"], ["mean"], "high")


async def test_05_weekly_interval_request_is_unavailable(chat):
    out = await chat.say(COMPOUND, ROBBERY_75)
    assert quant.WEEKLY_INTERVAL_TEXT in out["answer"]
    assert out["parts"]["weekly_interval"] == "unavailable_by_design"
    assert quant.read("What is the weekly interval for that total?").weekly_interval
    assert not quant.read(FOLLOW_UP).weekly_interval  # "do not add the bounds" is no request


async def test_06_calculations_use_unrounded_values(chat):
    await chat.say(SIMPLE, ROBBERY_75)
    out = await chat.say(FOLLOW_UP)
    d = derived(chat)
    assert d["total"]["value"] == TOTAL and d["mean"]["value"] == MEAN
    assert d["total"]["display"] == "22.41" and d["mean"]["display"] == "3.20"
    # neither the 1-decimal display values nor 2-decimal roundings were added up
    assert f"{SUM_SHOWN:.2f}" not in out["answer"] and f"{SUM_2DP:.2f}" not in out["answer"]
    assert f"{SUM_SHOWN / 7:.2f}" not in out["answer"]


async def test_07_no_previous_forecast_is_a_clarification(chat):
    out = await chat.say(FOLLOW_UP)
    assert out["outcome"] == "clarify" and out["answer"] == quant.NO_FORECAST_TEXT
    assert chat.planned == 0 and chat.queried == [] and chat.answered == 0
    assert (await chat.committed())["last"] in (None, {})


# ── 8-13: failed turns are transactionally isolated ──


class Boom(RuntimeError):
    pass


def fail_at(monkeypatch, chat, stage):
    """Make the next turn fail at one stage; returns a restore function."""
    saved = {}

    def patch(obj, name, value):
        saved[(obj, name)] = getattr(obj, name)
        monkeypatch.setattr(obj, name, value)

    if stage == "planner":
        chat.plans.append(Boom("structured output refused"))
    elif stage == "planner_schema":
        chat.plans.append({"standalone_question": "x", **ROBBERY_75, "metric": "rate"})
    else:
        chat.plans.append({"standalone_question": COMPOUND, **ROBBERY_75})
    if stage == "forecast_query":
        async def bad(*a, **k):
            raise Boom("canceling statement due to statement timeout")
        patch(agent.forecast, "crime_type_forecast", bad)
    if stage in ("writer", "rate_limit"):
        # A forecast answer is written by code; the answer model writes it only when that is
        # unavailable (a Spanish answer, or a code-built text that failed its own check).
        patch(agent.forecast_answer, "compose", lambda *a, **k: None)
    if stage == "writer":
        async def bad(*a, **k):
            raise Boom("model output")
        patch(agent, "_write", bad)
    if stage == "rate_limit":
        async def bad(*a, **k):
            raise llm.RateLimited("429", 30.0)
        patch(agent, "_write", bad)
    if stage == "validation":
        def bad(*a, **k):
            raise TypeError("unhashable type")
        patch(agent, "validate_answer", bad)
    if stage == "unexpected":
        def bad(*a, **k):
            raise KeyError("primary")
        patch(agent, "build_evidence", bad)

    def restore():
        for (obj, name), value in saved.items():
            monkeypatch.setattr(obj, name, value)
    return restore


STAGES = ["planner", "planner_schema", "forecast_query", "writer", "validation", "rate_limit",
          "unexpected"]


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.usefixtures("model_writes")
async def test_08_failed_compound_then_simple_forecast_in_the_same_thread(monkeypatch, chat,
                                                                           stage):
    """Reproduces tests 1-3: a failed compound turn left its slots, plan and places in the
    checkpoint (LangGraph saves after every node). Now nothing of it is committed, and the
    next forecast is exactly the one a new conversation gets."""
    before = await chat.committed()
    restore = fail_at(monkeypatch, chat, stage)
    with pytest.raises(Exception):  # noqa: B017 - any failure, by design
        await chat.say(COMPOUND)
    restore()
    assert await chat.committed() == before  # nothing committed by the failed turn
    same = await chat.say(SIMPLE, ROBBERY_75)
    same_q = chat.queried
    fresh = await chat.say(SIMPLE, ROBBERY_75, thread="fresh")
    assert same["outcome"] == fresh["outcome"] == "answered"
    assert same_q == chat.queried
    for k in ("plan", "rows", "columns", "places", "forecast_slots", "answer", "derived"):
        assert same.get(k) == fresh.get(k), k
    s, f = await chat.committed(), await chat.committed("fresh")
    assert s["forecast_slots"] == f["forecast_slots"] and s["last"] == f["last"]


@pytest.mark.parametrize("stage", ["forecast_query", "writer", "validation", "rate_limit"])
@pytest.mark.usefixtures("model_writes")
async def test_08b_short_reply_after_a_failed_turn_is_read_like_a_new_conversation(
        monkeypatch, chat, stage):
    """On main a failed compound turn's complete slots were read by the next short reply
    ("Brooklyn"), re-running the failed request without the planner."""
    restore = fail_at(monkeypatch, chat, stage)
    with pytest.raises(Exception):  # noqa: B017
        await chat.say(COMPOUND)
    restore()
    chat.plans.append({"standalone_question": "Brooklyn", "intent": "data",
                       "places": ["Brooklyn"]})
    await chat.say("Brooklyn")
    assert chat.planned == 1  # a new question for the planner, as in a fresh thread


async def _prior_success(chat):
    out = await chat.say(SIMPLE, ROBBERY_75)
    assert out["outcome"] == "answered"
    return await chat.committed()


@pytest.mark.parametrize("stage", ["planner", "forecast_query", "validation", "rate_limit",
                                   "writer", "unexpected"])
@pytest.mark.usefixtures("model_writes")
async def test_09_to_13_failure_preserves_the_prior_successful_plan(monkeypatch, chat, stage):
    prior = await _prior_success(chat)
    restore = fail_at(monkeypatch, chat, stage)
    with pytest.raises(Exception):  # noqa: B017
        await chat.say(COMPOUND)
    restore()
    assert await chat.committed() == prior
    # the previous plan is still usable: arithmetic on the forecast that was shown
    out = await chat.say(FOLLOW_UP)
    assert chat.planned == 0 and out["outcome"] == "answered"
    assert chat.queried == [("by_type", "75th Precinct", ("Robbery",), DATES[0], DATES[-1])]
    assert derived(chat)["total"]["value"] == TOTAL


async def test_11_contract_failure_commits_nothing(chat):
    """A result rejected by the query contract (outcome query_error) keeps the prior state."""
    state = {"message": "x", "plan": {"intent": "data", "standalone_question": "x"},
             "context": {"dataset_version": "v", "data_through": "2026-09-30"},
             "contract_violation": True, "turn_slots": {"status": "complete", "plan": {}},
             "turns": [], "last": {"semantic": {"intent": "forecast"}}}
    out = await agent.answer(state)
    assert out["outcome"] == "query_error"
    assert "forecast_slots" not in out and "last" not in out


@pytest.mark.usefixtures("model_writes")
async def test_13_rate_limit_then_retry_has_no_stale_fields(monkeypatch, chat):
    restore = fail_at(monkeypatch, chat, "rate_limit")
    with pytest.raises(llm.RateLimited):
        await chat.say(COMPOUND)
    restore()
    chat.plans.append({"standalone_question": COMPOUND, **ROBBERY_75})
    retry = await chat.say(COMPOUND)
    chat.plans.append({"standalone_question": COMPOUND, **ROBBERY_75})
    fresh = await chat.say(COMPOUND, thread="fresh")
    for k in ("plan", "rows", "answer", "derived", "lineage", "evaluation", "parts",
              "forecast_slots"):
        assert retry.get(k) == fresh.get(k), k


async def test_initial_failed_turn_leaves_no_analytical_state(monkeypatch, chat):
    restore = fail_at(monkeypatch, chat, "forecast_query")
    with pytest.raises(Boom):
        await chat.say(COMPOUND)
    restore()
    c = await chat.committed()
    assert c == {"forecast_slots": None, "last": None, "turns": None}


async def test_unrelated_question_clears_a_pending_forecast_clarification(chat):
    await chat.say("Forecast robberies", {"intent": "forecast", "crime_types": ["Robbery"]})
    assert (await chat.committed())["forecast_slots"]["status"] == "pending"
    await chat.say("What does felony assault mean?", {"intent": "definition"})
    assert (await chat.committed())["forecast_slots"] == {}


# ── 14-17: compound questions, lineage and evaluation ──


async def test_14_compound_with_complete_evidence(chat):
    out = await chat.say(COMPOUND, ROBBERY_75)
    assert out["outcome"] == "answered" and len(out["rows"]) == 7
    assert chat.queried == [("by_type", "75th Precinct", ("Robbery",), NEXT_7[0], NEXT_7[-1])]
    text = out["answer"]
    d = derived(chat)
    assert d["total"]["value"] == math.fsum(EXACT[i % 7] for i in range(7))
    assert d["total"]["display"] in text and d["mean"]["display"] in text
    assert quant.WEEKLY_INTERVAL_TEXT in text
    for expected in ("Model name: studio_precinct_lightgbm", "Model version: 7",
                     "Forecast issued at: 2026-12-17T23:05:00+00:00",
                     "Training-data cutoff: 2026-09-30", "Forecast horizon: 79 to 85 days",
                     f"Code commit: {COMMIT}",
                     "Period: explicitly requested."):
        assert expected in text, expected
    for expected in ("Slice: Robbery, 75th Precinct, all horizons", "n: 120",
                     "MAE: 1.234", "WAPE: 41.2%",
                     "Bias (mean of predicted minus actual): -0.118",
                     "Interval coverage: 79.0% of 120 days fell inside the 80% likely",
                     "evaluated 2026-12-15", "not a training holdout",
                     quant.ONE_METRIC_TEXT, "not necessarily the run"):
        assert expected in text, expected
    claims_free = text.replace(quant.ONE_METRIC_TEXT, "").lower()  # the fixed disclaimer
    assert "accurate" not in claims_free and "reliable" not in claims_free
    assert out["parts"] == {"forecast": "answered", "aggregations": "answered",
                            "weekly_interval": "unavailable_by_design", "lineage": "recorded",
                            "evaluation": "available"}


async def test_15_compound_without_evaluation_is_a_partial_checked_answer(chat):
    chat.evals = "empty"
    out = await chat.say(COMPOUND, ROBBERY_75)
    assert out["outcome"] == "answered" and len(out["rows"]) == 7
    text = out["answer"]
    assert quant.NO_EVALUATION_TEXT in text
    assert derived(chat)["total"]["display"] in text and "Model name:" in text
    assert "MAE" not in text and "0.0%" not in text  # missing is never zero
    assert out["parts"]["evaluation"] == "unavailable"
    chat.evals = "error"
    chat.plans.append({"standalone_question": COMPOUND, **ROBBERY_75})
    out = await chat.say(COMPOUND, thread="t-2")
    assert out["outcome"] == "answered" and quant.NO_EVALUATION_TEXT in out["answer"]


async def test_16_small_sample_is_insufficient_evidence(chat):
    chat.evals = "small"
    out = await chat.say(COMPOUND, ROBBERY_75)
    text = out["answer"]
    assert "Insufficient evidence: only 12 matched forecasts" in text
    assert "MAE:" not in text and "WAPE:" not in text and "Interval coverage:" not in text
    assert out["parts"]["evaluation"] == "insufficient_evidence"


async def test_16b_closest_slice_is_named_not_substituted():
    rows = [r for r in evaluation_rows() if r["geography_id"] == "all"]
    ev = quant.pick_evaluation(rows, "Robbery", "75", "75th Precinct", "precinct", "57-91",
                               ["precinct-run-42"])
    assert ev["exact_slice"] is False and ev["slice"] == "Robbery, all precincts, all horizons"
    assert "closest stored slice" in "\n".join(quant.evaluation_lines(ev))


@pytest.mark.parametrize("ledger,expect", [
    ("missing_fields", "Code commit: not recorded"),
    ("empty", "no exact ledger record matches the forecasts shown"),
    ("error", "Model lineage is temporarily unavailable."),
])
async def test_17_missing_lineage_is_not_recorded(chat, ledger, expect):
    chat.ledger = ledger
    out = await chat.say(COMPOUND, ROBBERY_75)
    assert out["outcome"] == "answered" and expect in out["answer"]
    if ledger != "missing_fields":
        assert "Model name: studio" not in out["answer"]
        assert out["parts"]["lineage"] == "not_recorded"


UNAVAILABLE, NO_MATCH = "temporarily unavailable", "no exact ledger record matches"


async def test_17c_exact_lineage_is_shown_in_full(chat):
    out = await chat.say(COMPOUND, ROBBERY_75)
    text = out["answer"]
    assert out["parts"]["lineage"] == "recorded"
    for shown in ("Model name: studio_precinct_lightgbm", "Model version: 7",
                  "Forecast issued at: 2026-12-17T23:05:00+00:00",
                  "Training-data cutoff: 2026-09-30", f"Code commit: {COMMIT}"):
        assert shown in text, shown
    assert re.search(r"horizon: \d+", text, re.IGNORECASE)
    assert UNAVAILABLE not in text and NO_MATCH not in text


async def test_17d_no_match_and_a_failed_read_are_told_apart(chat):
    chat.ledger = "empty"
    text = (await chat.say(COMPOUND, ROBBERY_75))["answer"]
    assert NO_MATCH in text and UNAVAILABLE not in text and "could not be read" not in text
    chat.ledger = "error"
    text = (await chat.say(COMPOUND, ROBBERY_75, thread="t-2"))["answer"]
    assert UNAVAILABLE in text and NO_MATCH not in text and "Model name" not in text


async def test_17e_a_failed_read_shows_nothing_internal(chat, monkeypatch):
    async def broken(*_a, **_k):
        raise RuntimeError("SELECT secret_col FROM forecast_issued; "
                           "connection to 10.1.2.3 port 5432 failed: password=hunter2")
    monkeypatch.setattr(agent.forecast, "lineage", broken)
    out = await chat.say(COMPOUND, ROBBERY_75)
    seen = json.dumps([out["answer"], out["parts"], out["lineage"], chat.events], default=str)
    assert UNAVAILABLE in out["answer"]
    for leak in ("secret_col", "forecast_issued", "10.1.2.3", "5432", "hunter2", "RuntimeError"):
        assert leak not in seen, leak


def test_17f_a_summed_forecast_is_not_a_failed_read():
    """Borough, citywide and total forecasts: the ledger is not read, so nothing failed."""
    lin = quant.lineage_summary([{"date": "2026-12-19"}], [{}], None, None, "summed")
    text = "\n".join(quant.lineage_lines(lin))
    assert "not recorded per row" in text and UNAVAILABLE not in text


async def test_17b_lineage_never_matches_a_different_issued_value():
    rows = [{"date": "2026-12-19", "predicted": 3.0}]
    exact = [{"predicted": 3.0449, "cutoff": CUTOFF}]
    ledger = ledger_rows([dt.date(2026, 12, 19)])
    ledger[0]["predicted_mean"] = 2.9  # issued earlier from the same cutoff: not what's shown
    lin = quant.lineage_summary(rows, exact, ledger, "user_explicit", "per_area")
    assert lin["status"] == "not_recorded" and lin["matched"] == 0


# ── 18-23: logging, privacy, prose, isolation, cache, cancellation ──


async def test_18_logs_carry_no_text_values_sql_or_output(monkeypatch, chat, caplog):
    caplog.set_level(logging.DEBUG)
    await chat.say(COMPOUND, ROBBERY_75)
    await chat.say(FOLLOW_UP)
    restore = fail_at(monkeypatch, chat, "forecast_query")
    with pytest.raises(Boom):
        await chat.say(COMPOUND)
    restore()
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("75th", "Robbery", "robbery", "22.41", "3.20", "3.0449", "SELECT",
                   "statement timeout", "seven point", "studio_precinct", COMMIT):
        assert secret not in logged, secret


async def test_18b_api_failure_log_has_type_and_place_only(monkeypatch, caplog):
    class Graph:
        async def aget_state(self, config):
            return type("S", (), {"values": {"turns": [{}]}})()

        async def astream(self, *a, **k):
            raise ValueError("Forecast robbery in the 75th Precinct: 3.0449 SELECT * FROM x")
            yield  # pragma: no cover

    async def ctx():
        return {"dataset_version": "v", "data_through": "2026-09-30"}

    monkeypatch.setattr(api, "app_state", {"graph": Graph()})
    monkeypatch.setattr(api.agent, "data_context", ctx)
    sent = []

    class Channel:
        async def send(self, item):
            sent.append(item)

    caplog.set_level(logging.DEBUG)
    req = api.ChatRequest(message="Forecast robbery in the 75th Precinct", thread_id="t" * 12)
    _final, outcome = await api._answer(req, req.message, Channel(), [])
    assert outcome == "error" and sent[-1]["event"] == "error"
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "internal_error (ValueError at" in logged
    assert all(s not in logged for s in ("75th", "3.0449", "SELECT", "robbery"))
    assert not any(r.exc_info for r in caplog.records)  # no traceback with locals or messages


def test_18c_failure_kinds():
    import groq
    from pydantic import BaseModel, ValidationError

    class M(BaseModel):
        x: int

    try:
        M(x="no")
    except ValidationError as e:
        assert api.failure_kind(e) == "model_error"
    assert api.failure_kind(groq.APIConnectionError(request=None)) == "model_error"
    assert api.failure_kind(KeyError("x")) == "internal_error"


async def test_20_follow_up_does_not_read_the_previous_prose(chat):
    await chat.say(SIMPLE, ROBBERY_75)
    cfg = {"configurable": {"thread_id": "t-1"}}
    turns = (await chat.state())["turns"]
    turns[-1] = {**turns[-1], "answer": "The seven forecasts are 9, 9, 9, 9, 9, 9 and 9 "
                 "robberies in Brooklyn for 2031."}
    await chat.graph.aupdate_state(cfg, {"turns": turns}, as_node="answer")
    out = await chat.say(FOLLOW_UP)
    assert chat.planned == 0  # the prose never reaches a model either
    assert derived(chat)["total"]["value"] == TOTAL and "63" not in out["answer"]
    assert chat.queried[0][1] == "75th Precinct"


async def test_21_thread_isolation(chat):
    await chat.say(SIMPLE, ROBBERY_75, thread="a")
    out = await chat.say(FOLLOW_UP, thread="b")
    assert out["outcome"] == "clarify" and chat.queried == []
    out = await chat.say(FOLLOW_UP, thread="a")
    assert out["outcome"] == "answered" and derived(chat)["total"]["value"] == TOTAL


def test_22_cache_stores_only_validated_complete_answers():
    tokens = [{"event": "token", "data": "x"}]
    ok = {"status": "passed"}
    assert answer_cache.cacheable("answered", ok, tokens, {"q": 1})
    assert answer_cache.cacheable("answered", ok, tokens, {"q": 1},
                                  {"forecast": "answered", "aggregations": "answered",
                                   "weekly_interval": "unavailable_by_design"})
    for parts in ({"forecast": "answered", "aggregations": "unavailable"},
                  {"forecast": "answered", "lineage": "recorded"},
                  {"forecast": "answered", "evaluation": "unavailable"}):
        assert not answer_cache.cacheable("answered", ok, tokens, {"q": 1}, parts)
    assert not answer_cache.cacheable("answered", {"status": "data_only"}, tokens, {"q": 1})


async def test_23_cancellation_commits_nothing(chat):
    prior = await _prior_success(chat)
    chat.gate = asyncio.Event()  # the forecast query never returns
    chat.plans.append({"standalone_question": COMPOUND, **ROBBERY_75})
    task = asyncio.create_task(chat.graph.ainvoke(
        {"message": COMPOUND}, {"configurable": {"thread_id": "t-1"}}))
    try:
        # A graph step runs on a worker thread, so the wait is on the clock, not on a number of
        # event-loop steps.
        try:
            await asyncio.wait_for(chat.query_waiting.wait(), 5)
        except TimeoutError:
            pytest.fail("the turn did not start its forecast query within 5 seconds")
        assert len(chat.queries) == 2  # the turn is inside the forecast query
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    chat.gate = None
    assert await chat.committed() == prior


# ── the derived-claim validator ──


def _evidence(chat_out) -> evidence.Evidence:
    state = {**chat_out}
    return agent.build_evidence(state)


async def test_derived_claims_are_recomputed_from_their_source_cells(chat):
    await chat.say(SIMPLE, ROBBERY_75)
    out = await chat.say(FOLLOW_UP)
    ev = _evidence(out)
    total = next(d for d in ev.derived if d["operation"] == "total")

    def claim(value, **ref):
        return {"claim_type": "derived", "metric": "predicted", "value": value,
                "unit": "complaints", "evidence": {"query_id": "derived", "row_id": total["id"],
                                                   "column": "predicted", **ref}}

    text = "Together the seven daily point forecasts add up to 22.41 robberies."
    assert evidence.validate(text, ev, [claim(22.41)]) == []
    # the rounded display values added up, or 2-decimal roundings: rejected
    assert evidence.validate("They add up to 22.1.", ev, [claim(22.1)])
    assert evidence.validate("They add up to 22.38.", ev, [claim(22.38)])
    # a total of a bound column: rejected
    assert evidence.validate(text, ev, [claim(22.41, column="low")])
    # a figure with no claim: rejected
    assert evidence.validate(text, ev, [])
    # the summary no longer offers a second (rounded) total of the point column
    assert "total" not in ev.summary["predicted"]
    # a tampered source cell fails the recomputation
    bad = {**total, "source_values": [*EXACT[:-1], 9.0]}
    table = claim_rules.Table.from_evidence(ev)
    assert quant.verify(bad, table.rows)
    bad = {**total, "source_field": "high"}
    assert quant.verify(bad, table.rows)


def test_validator_never_crashes_on_a_malformed_claim():
    """Found by fuzzing: a comparison whose relation is a list raised TypeError, which ended
    the turn with the generic error. Any malformed claim is now a rejection."""
    ev = evidence.Evidence(question="q", intent="forecast", dataset="forecast",
                           query="forecast:x", columns=["date", "predicted"],
                           rows=[{"date": "2026-12-19", "predicted": 3.0}], row_count=1,
                           semantics={"columns": {"date": {"kind": "dimension"},
                                                  "predicted": {"kind": "additive"}}})
    ref = {"query_id": claim_rules.query_id("forecast:x", {}), "row_id": "r0",
           "column": "predicted"}
    bad = {"claim_type": "comparison", "relation": [1, 2], "left": {"evidence": ref},
           "right": {"evidence": ref}}
    problems = evidence.validate("3.0", ev, [bad])
    assert problems and "relation" in problems[0]


def test_reading_the_quantitative_parts():
    r = quant.read(COMPOUND)
    assert r.aggregations == ["total", "mean"] and r.weekly_interval and r.lineage
    assert r.evaluation
    r = quant.read(FOLLOW_UP)
    assert r.aggregations == ["total", "mean"] and r.refers_back
    assert not (r.weekly_interval or r.lineage or r.evaluation)
    assert quant.read("Forecast robbery in Brooklyn next week").aggregations == []
    assert quant.read("what is the highest and lowest of those forecasts").aggregations == [
        "min", "max"]
    assert quant.horizon_bucket([79, 85]) == "57-91"
    assert quant.horizon_bucket([88, 94]) == "all"  # spans two stored buckets


# ── review fixes: arithmetic detection must not capture ordinary questions ──

HISTORICAL = [
    ("How many robberies were there in total last month?",
     {"intent": "data", "crime_types": ["Robbery"]}),
    ("What was the total number of robberies in Brooklyn last year?",
     {"intent": "data", "crime_types": ["Robbery"], "places": ["Brooklyn"]}),
    ("What is the average of these neighborhoods?", {"intent": "data"}),
    ("What was the total of those robberies in 2024?",
     {"intent": "data", "crime_types": ["Robbery"]}),
]


@pytest.mark.parametrize("message,planner", HISTORICAL)
async def test_historical_totals_go_to_the_planner_in_a_new_thread(chat, message, planner):
    out = await chat.say(message, planner)
    assert chat.planned == 1 and out.get("answer") != quant.NO_FORECAST_TEXT
    assert not out.get("derived")


@pytest.mark.parametrize("message,planner", HISTORICAL)
async def test_historical_totals_after_a_forecast_are_new_questions(chat, message, planner):
    await chat.say(SIMPLE, ROBBERY_75)
    out = await chat.say(message, planner)
    assert chat.planned == 1 and not out.get("derived")
    assert chat.queried == []  # the stored forecast is not re-run


async def test_arithmetic_clarification_keeps_a_pending_forecast_request(chat):
    await chat.say("Forecast robberies", {"intent": "forecast", "crime_types": ["Robbery"]})
    pending = (await chat.committed())["forecast_slots"]
    assert pending["status"] == "pending"
    out = await chat.say(FOLLOW_UP)
    assert out["outcome"] == "clarify" and out["answer"] == quant.NO_FORECAST_TEXT
    assert (await chat.committed())["forecast_slots"] == pending


@pytest.mark.parametrize("message", ["What is the total of those?", "Add up these values.",
                                     "And the mean of them?"])
async def test_bare_references_after_a_forecast_are_arithmetic(chat, message):
    await chat.say(SIMPLE, ROBBERY_75)
    out = await chat.say(message)
    assert chat.planned == 0 and out["outcome"] == "answered" and out["derived"]
