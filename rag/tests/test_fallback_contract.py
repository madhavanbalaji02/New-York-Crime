"""The plan/result contract also holds the guarded LLM SQL fallback to the plan.

Plans the compiler declines (share, ratio and area count changes) go to the LLM SQL writer.
Its result is checked against the same semantic plan before any answer: a citywide total for
a "which neighborhoods" plan is rejected, only the violations go back to the writer, and when
every attempt fails the turn ends in a fixed, code-written query error with no model answer.
"""

import contextlib
from types import SimpleNamespace

import pytest
from plans import CTX

from nyc_crime_rag import agent, contract, semantic
from nyc_crime_rag.compiler import compile_plan

RATE_Q = ("Which five NYC neighborhoods had the lowest overall crime complaint rate per 100,000 "
          "residents in 2024, with the percentage change between 2023 and 2024?")
SHARE_Q = "How did the share of complaints that were robberies change from 2023 to 2024?"
RATIO_Q = "How did the arrest rate per 100 complaints change from 2023 to 2024?"
AREA_COUNT_Q = "Which precincts had the largest percent change in complaints from 2023 to 2024?"
# Distinctive words of each question: none may reach a log line or the retry feedback.
QUESTION_WORDS = ("Which five", "lowest overall", "robberies change", "arrest rate per 100",
                  "largest percent")
SECRET_VALUE = 987654  # a result value: it must never be echoed back to the writer
SQL = "SELECT 1 AS zz_sql_marker FROM crime_incidents"  # never in logs or feedback

CITYWIDE = (["earlier_period", "earlier_complaints", "later_period", "later_complaints",
             "percent_change"],
            [{"earlier_period": "2023", "earlier_complaints": SECRET_VALUE,
              "later_period": "2024", "later_complaints": 1, "percent_change": -99.9}])


def plan(message: str, **kw) -> dict:
    raw = semantic.SemanticFields().model_dump() | {
        "intent": "data", "standalone_question": message, "places": [], "crime_types": [],
        "time_start": "2023-01-01", "time_end": "2024-12-31"} | kw
    return semantic.normalize(raw, message)


def rows_for(columns: list[str], **values) -> tuple[list[str], list[dict]]:
    return columns, [{c: values.get(c, 1) for c in columns}]


def long_rows(columns: list[str], period: str, *labels) -> tuple[list[str], list[dict]]:
    """One row per period (long format), the period column holding `labels`."""
    return columns, [{c: (label if c == period else 1) for c in columns} for label in labels]


PLANS = {
    "rate_neighborhoods": (plan(RATE_Q, dimensions=["neighborhood"], top_n=5),
                           rows_for(["nta_name", "population", "complaints_2023",
                                     "rate_2023_per_100k", "complaints_2024",
                                     "rate_2024_per_100k", "rate_pct_change"],
                                    nta_name="Greenpoint")),
    "share": (plan(SHARE_Q, metric="share", crime_types=["Robbery"]),
              long_rows(["year", "robberies", "complaints", "robbery_share_pct",
                         "share_change_points"], "year", 2023, 2024)),
    "ratio": (plan(RATIO_Q),
              long_rows(["year", "arrests", "complaints", "arrests_per_100_complaints",
                         "ratio_change"], "year", 2023, 2024)),
    "area_count_change": (plan(AREA_COUNT_Q, dimensions=["precinct"]),
                          rows_for(["precinct", "complaints_2023", "complaints_2024",
                                    "percent_change"])),
}


def test_these_plans_reach_the_fallback():
    assert PLANS["rate_neighborhoods"][0]["metric"] == "rate_per_100k"
    assert PLANS["share"][0]["metric"] == "share"
    assert PLANS["ratio"][0]["metric"] == "arrests_per_100_complaints"
    assert PLANS["area_count_change"][0]["metric"] == "percent_change"
    for key in ("share", "ratio", "area_count_change"):
        assert compile_plan(PLANS[key][0], [], CTX) is None, key  # declined to the fallback


@pytest.fixture
def fallback(monkeypatch):
    """Runs sql_analyst with scripted model replies and scripted result shapes."""
    state = SimpleNamespace(prompts=[], results=[], answers=0)

    async def invoke(_model, messages):
        state.prompts.append(messages[-1].content)
        return SimpleNamespace(content=SQL)

    async def fetch(_conn, _sql, _params=None):
        columns, rows = state.results.pop(0)
        return columns, rows, False

    @contextlib.asynccontextmanager
    async def connection(_db=None):
        yield object()

    async def no_retrieval(*a, **k):
        return {}

    async def schema():
        return "crime_incidents(...)"

    async def explain(_sql):
        return None

    async def must_not_write(*a, **k):
        state.answers += 1
        raise AssertionError("no answer may be written from a rejected result")

    monkeypatch.setattr(agent, "emit", lambda *a, **k: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        max_query_attempts=3, history_turns=5, llm_rows=50))
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: None)
    monkeypatch.setattr(agent.llm, "invoke", invoke)
    monkeypatch.setattr(agent, "_retrieve", no_retrieval)
    monkeypatch.setattr(agent.postgres, "fetch_schema", schema)
    monkeypatch.setattr(agent.postgres, "explain", explain)
    monkeypatch.setattr(agent.postgres, "connection", connection)
    monkeypatch.setattr(agent.postgres, "fetch", fetch)
    monkeypatch.setattr(agent, "_write", must_not_write)
    return state


def _feedback(prompt: str) -> str:
    """The part of a retry prompt that reports the previous attempt."""
    marker = "Previous query failed validation with this error:"
    assert marker in prompt
    return prompt.split(marker, 1)[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", list(PLANS))
async def test_citywide_totals_are_rejected_then_grouped_result_accepted(fallback, caplog, key):
    p, good = PLANS[key]
    fallback.results = [CITYWIDE, good]
    with caplog.at_level("DEBUG"):
        out = await agent.sql_analyst({"plan": p, "context": CTX, "places": [], "turns": []})
    assert out["outcome"] == "answered" and out["attempts"] == 2
    assert out["columns"] == good[0] and not out.get("contract_violation")
    assert contract.fallback_violations(p, good[0], good[1], CTX) == []
    # The first attempt's result was rejected for the plan's own reasons ...
    assert contract.fallback_violations(p, CITYWIDE[0])
    feedback = _feedback(fallback.prompts[1])
    assert "does not have the shape this question needs" in feedback
    # ... and only the violations went back: no question text, no result data.
    for words in QUESTION_WORDS:
        assert words not in feedback and words not in caplog.text
    assert str(SECRET_VALUE) not in feedback and str(SECRET_VALUE) not in caplog.text
    assert "earlier_complaints" not in feedback  # not even the rejected result's columns
    assert "zz_sql_marker" not in feedback and "zz_sql_marker" not in caplog.text
    assert "failed the plan contract" in caplog.text


@pytest.mark.asyncio
async def test_neighborhood_plan_feedback_names_what_is_missing(fallback):
    p, good = PLANS["rate_neighborhoods"]
    fallback.results = [CITYWIDE, good]
    await agent.sql_analyst({"plan": p, "context": CTX, "places": [], "turns": []})
    feedback = _feedback(fallback.prompts[1])
    assert "one row per neighborhood is required" in feedback
    assert "population" in feedback and "rate per 100,000" in feedback


@pytest.mark.asyncio
@pytest.mark.parametrize("key", list(PLANS))
async def test_every_attempt_failing_ends_in_a_controlled_error_and_no_answer(
        fallback, caplog, key):
    p, _good = PLANS[key]
    fallback.results = [CITYWIDE, CITYWIDE, CITYWIDE]
    with caplog.at_level("DEBUG"):
        out = await agent.sql_analyst({"plan": p, "context": CTX, "places": [], "turns": []})
    assert out["outcome"] == "query_error" and out["contract_violation"] is True
    assert out["error"] == agent.CONTRACT_FAILURE and out["attempts"] == 3
    assert out["rows"] == [] and out["columns"] == [] and out["query"] is None
    assert len(fallback.prompts) == 3
    for words in QUESTION_WORDS:
        assert words not in caplog.text
    # The answer node writes a fixed reply: no model call, nothing from the rejected rows.
    answered = await agent.answer({**out, "plan": p, "context": CTX, "message": p[
        "standalone_question"], "turns": [], "route": "sql"})
    assert answered["answer"] == agent.CONTRACT_FAILURE_REPLY
    assert answered["outcome"] == "query_error" and answered["chart"] is None
    assert answered["validation"]["status"] == "contract_violation"
    assert fallback.answers == 0 and str(SECRET_VALUE) not in answered["answer"]


def test_fallback_contract_matches_by_meaning_not_exact_names():
    p = PLANS["rate_neighborhoods"][0]
    # "percentage_change" is not a neighborhood column, though it contains "nta"
    assert contract.fallback_violations(p, ["population", "rate_2023", "rate_2024",
                                            "percentage_change"])
    assert contract.fallback_violations(p, ["neighborhood", "population", "per_100k_2023",
                                            "per_100k_2024", "pct_change"]) == []
    # a share plan answered with a count change is rejected, a rate without population too
    assert contract.fallback_violations(PLANS["share"][0], CITYWIDE[0])
    assert contract.fallback_violations(p, ["neighborhood", "rate_2023", "rate_2024",
                                            "pct_change"])
    # model-written column names never appear in the messages
    msgs = contract.fallback_violations(p, ["Greenpoint_total", "Greenpoint_total"])
    assert msgs and not any("Greenpoint" in m for m in msgs)


# ── both compared periods' figures (wide or long format) ────────────────────────────────

RATE_PLAN = PLANS["rate_neighborhoods"][0]
COUNT_PLAN = PLANS["area_count_change"][0]


def test_rate_comparison_with_only_the_later_rate_is_rejected():
    problems = contract.fallback_violations(
        RATE_PLAN, ["neighborhood", "population", "rate_2024", "pct_change"],
        [{"neighborhood": "Greenpoint", "population": 1, "rate_2024": 1, "pct_change": 1}], CTX)
    assert problems == [("a comparison needs a rate per 100,000 residents for 2023 and 2024: "
                         "one column per period, or one row per period with a year column")]


def test_count_comparison_with_only_the_later_count_is_rejected():
    problems = contract.fallback_violations(
        COUNT_PLAN, ["precinct", "complaints_2024", "percent_change"], [], CTX)
    assert any("the count for 2023 and 2024" in p for p in problems)


@pytest.mark.parametrize("plan_key, columns", [
    ("rate_neighborhoods", ["neighborhood", "population", "rate_2023", "rate_2024", "pct_change"]),
    ("rate_neighborhoods", ["nta_name", "population", "earlier_rate_per_100k",
                            "later_rate_per_100k", "rate_pct_change"]),
    ("rate_neighborhoods", ["neighborhood", "population", "previous_rate", "current_rate",
                            "pct_change"]),
    ("area_count_change", ["precinct", "complaints_2023", "complaints_2024", "percent_change"]),
    ("area_count_change", ["precinct", "prior_year_complaints", "this_year_complaints",
                           "pct_change"]),
    ("share", ["robbery_share_2023", "robbery_share_2024", "share_change_points"]),
    ("ratio", ["arrests_per_100_complaints_2023", "arrests_per_100_complaints_2024",
               "ratio_change"]),
])
def test_wide_results_with_both_periods_are_accepted(plan_key, columns):
    assert contract.fallback_violations(PLANS[plan_key][0], columns, [], CTX) == []


@pytest.mark.parametrize("plan_key, columns", [
    ("rate_neighborhoods", ["neighborhood", "year", "population", "per_100k_residents",
                            "pct_change"]),
    ("area_count_change", ["precinct", "year", "complaints", "percent_change"]),
    ("share", ["year", "robbery_share_pct", "share_change_points"]),
    ("ratio", ["year", "arrests_per_100_complaints", "ratio_change"]),
])
def test_long_results_need_rows_for_both_periods(plan_key, columns):
    p = PLANS[plan_key][0]
    only_later = long_rows(columns, "year", 2024, 2024)[1]
    both = long_rows(columns, "year", 2023, 2024)[1]
    as_labels = long_rows(columns, "year", "2023-01-01 to 2023-12-31",
                          "2024-01-01 to 2024-12-31")[1]
    assert any("2023 and 2024" in m for m in contract.fallback_violations(p, columns,
                                                                          only_later, CTX))
    assert contract.fallback_violations(p, columns, [], CTX)  # no rows: nothing proves 2023
    assert contract.fallback_violations(p, columns, both, CTX) == []
    assert contract.fallback_violations(p, columns, as_labels, CTX) == []


@pytest.mark.parametrize("plan_key, measure", [
    ("share", "robbery_share"), ("ratio", "arrests_per_100_complaints")])
def test_share_and_ratio_comparisons_need_both_periods_figures(plan_key, measure):
    p = PLANS[plan_key][0]
    for columns in ([f"{measure}_2024", "pct_change"],
                    ["year", f"{measure}_2024", "pct_change"],
                    # both years present, but only as counts: not the share or ratio itself
                    ["complaints_2023", "complaints_2024", f"{measure}_2024", "pct_change"]):
        rows = long_rows(columns, "year", 2024)[1]
        assert any("2023 and 2024" in m for m in contract.fallback_violations(
            p, columns, rows, CTX)), columns


def test_same_period_last_year_uses_the_context_years():
    q = "Is the arrest rate per 100 complaints up or down this year?"
    p = plan(q, time_start=None, time_end=None)
    assert p["comparison"] == "same_period_last_year"
    assert contract.compared_years(p, CTX) == (2025, 2026)
    assert contract.fallback_violations(p, ["year", "arrests_per_100_complaints"],
                                        long_rows(["year"], "year", 2025, 2026)[1], CTX) == []


@pytest.mark.asyncio
async def test_only_the_later_period_is_retried_then_controlled_error(fallback, caplog):
    """End to end: a result with only 2024 rates is never answered."""
    model_columns = ["zz_model_hood", "population", "zz_model_rate_2024", "zz_model_pct_change"]
    row = {"zz_model_hood": "Greenpoint", "population": SECRET_VALUE,
           "zz_model_rate_2024": 4321.5, "zz_model_pct_change": -7.7}
    fallback.results = [(model_columns, [row])] * 3
    with caplog.at_level("DEBUG"):
        out = await agent.sql_analyst({"plan": RATE_PLAN, "context": CTX, "places": [],
                                       "turns": []})
    assert out["outcome"] == "query_error" and out["contract_violation"] is True
    assert (out["rows"], out["columns"], out["query"]) == ([], [], None)
    feedback = "".join(_feedback(p) for p in fallback.prompts[1:])
    assert "a rate per 100,000 residents for 2023 and 2024" in feedback
    for text in (*QUESTION_WORDS, "Greenpoint", str(SECRET_VALUE), "4321.5", "-7.7", "zz_model",
                 "zz_sql_marker", SQL):
        assert text not in feedback, text
        assert text not in caplog.text, text
    answered = await agent.answer({**out, "plan": RATE_PLAN, "context": CTX, "turns": [],
                                   "message": RATE_PLAN["standalone_question"], "route": "sql"})
    assert answered["answer"] == agent.CONTRACT_FAILURE_REPLY and fallback.answers == 0
