"""Measure, comparison and ranking compose; the plan/result contract rejects dimension loss.

The production question below once compiled to two citywide totals: the percent-change rule
replaced the rate with a count-change metric, the compiler gave the comparison precedence over
the rate, and nothing noticed that the "which five neighborhoods" plan came back without a
neighborhood column.
"""

import contextlib
import re
from types import SimpleNamespace

import pytest
from plans import BROOKLYN, CTX, GREENPOINT

from nyc_crime_rag import agent, contract, resolve, semantic
from nyc_crime_rag.compiler import (
    CITY,
    COMPLAINTS,
    Compiled,
    Unsupported,
    _Builder,
    _change,
    _output_columns,
    comparison_windows,
    compile_plan,
    period,
)
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics
from nyc_crime_rag.tools.guards import check_sql

QUESTION = (
    "Which five NYC neighborhoods had the lowest overall crime complaint rate per 100,000 "
    "residents in 2024? Exclude parks, cemeteries, airports, Rikers Island, and areas with fewer "
    "than 1,000 residents. For every neighborhood, show the 2024 complaint count, population, "
    "calculated rate, its 2023 rate, and the percentage change between 2023 and 2024. Rank them "
    "by the 2024 rate from lowest to highest. Do not describe any neighborhood as safe, do not "
    "add or average rates, and clearly identify missing data instead of treating it as zero. "
    "Show the supporting data and query.")
COMPARISON_COLUMNS = ["neighborhood", "population", "earlier_period", "earlier_complaints",
                      "earlier_per_100k_residents", "later_period", "later_complaints",
                      "later_per_100k_residents", "rate_percent_change"]


def planner(**kw) -> dict:
    """What the LLM planner returns (before the deterministic rules)."""
    return semantic.SemanticFields().model_dump() | {
        "intent": "data", "standalone_question": QUESTION, "places": [], "crime_types": [],
        "dimensions": ["neighborhood"], "top_n": 5, "time_start": "2023-01-01",
        "time_end": "2024-12-31"} | kw


def normalized(message: str = QUESTION, **kw) -> dict:
    plan = semantic.normalize(planner(**kw), message)
    return resolve.check_plan(plan, message, CTX).plan


def bound(comp: Compiled, pattern: str):
    m = re.search(pattern, comp.sql)
    assert m, pattern
    return comp.params[m.group(1)]


# ── 1. semantic normalization ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("planner_metric", ["rate_per_100k", "percent_change", "count"])
def test_rate_language_with_percent_change_keeps_the_rate_as_the_measure(planner_metric):
    plan = normalized(metric=planner_metric)
    assert plan["dataset"] == "complaints"
    assert plan["metric"] == "rate_per_100k"  # the comparison did not replace the measure
    assert plan["dimensions"] == ["neighborhood"]
    assert (plan["time_start"], plan["time_end"]) == ("2023-01-01", "2024-12-31")
    assert plan["comparison"] == "between_periods"
    assert plan["include_percent_change"] is True
    assert plan["ranking_period"] == 2024
    assert (plan["top_n"], plan["sort"]) == (5, "asc")
    assert plan["min_population"] == 1000 and plan["residential_only"] is True


def test_planner_without_the_area_dimension_still_asks_for_neighborhood_rows():
    plan = normalized(dimensions=[])
    assert plan["dimensions"] == ["neighborhood"]


def test_one_year_with_percent_change_compares_with_the_year_before():
    plan = normalized(time_start="2024-01-01", time_end="2024-12-31")
    earlier, later = comparison_windows(plan, *period(plan, CTX), CTX)
    assert (earlier.label, later.label) == ("2023-01-01 to 2023-12-31", "2024-01-01 to 2024-12-31")
    assert plan["ranking_period"] == 2024


def test_ranking_by_the_earlier_year_is_recorded():
    q = ("Neighborhoods with the lowest crime rate, with the percent change from 2023 to 2024, "
         "ranked by the 2023 rate")
    plan = normalized(q, standalone_question=q)
    assert plan["ranking_period"] == 2023
    comp = compile_plan(plan, [], CTX)
    assert comp.semantics.order_by == "earlier_per_100k_residents"
    assert "ORDER BY r.e_rate ASC" in comp.sql


def test_a_higher_population_floor_is_kept_a_lower_one_is_not():
    q = "Lowest crime rate neighborhoods in 2024, excluding areas with fewer than 5,000 residents"
    assert normalized(q, standalone_question=q)["min_population"] == 5000
    q = "Lowest crime rate neighborhoods in 2024, excluding areas with fewer than 10 residents"
    assert normalized(q, standalone_question=q)["min_population"] == 1000


def test_count_percent_change_is_unchanged():
    q = "By what percent did robberies change from 2023 to 2024?"
    plan = semantic.normalize(planner(standalone_question=q, dimensions=[], top_n=None,
                                      crime_types=["Robbery"]), q)
    assert plan["metric"] == "percent_change" and plan["comparison"] == "between_periods"
    assert plan["include_percent_change"] is True and plan["ranking_period"] is None
    assert plan["min_population"] is None and plan["residential_only"] is False
    comp = compile_plan(plan, [], CTX)
    assert _output_columns(comp.sql) == ["earlier_period", "earlier_complaints", "later_period",
                                         "later_complaints", "percent_change"]


# ── 2. the compiler ──────────────────────────────────────────────────────────────────────


def test_production_question_compiles_to_neighborhood_rate_comparison():
    plan = normalized()
    comp = compile_plan(plan, [], CTX)
    assert isinstance(comp, Compiled)
    check_sql(comp.sql)  # the same read-only guard as LLM-written SQL
    assert _output_columns(comp.sql) == COMPARISON_COLUMNS
    # residential areas with at least 1,000 residents (a bound parameter)
    assert "pop.kind = 'residential'" in comp.sql
    assert bound(comp, r"pop\.population >= %\((\w+)\)s") == 1000
    # both periods, from the shared comparison windows, as bound labels and dates
    assert "2023-01-01 to 2023-12-31" in comp.params.values()
    assert "2024-01-01 to 2024-12-31" in comp.params.values()
    # ranked by the later (2024) rate, lowest first, ties by name, LIMIT 5 after both periods
    assert re.search(r"ORDER BY r\.l_rate ASC NULLS LAST, r\.name LIMIT %\(\w+\)s$", comp.sql)
    assert bound(comp, r"LIMIT %\((\w+)\)s$") == 5
    assert comp.semantics.order_by == "later_per_100k_residents"
    # every value is a bound parameter; no user text in the SQL
    assert set(re.findall(r"%\((\w+)\)s", comp.sql)) == set(comp.params)
    assert "Rikers" not in comp.sql and "cemeter" not in comp.sql.lower()
    # zero only for covered periods; no percent change from a zero or unknown earlier rate
    assert "coalesce(e.n, 0)" in comp.sql and "NULLIF(r.e_rate, 0)" in comp.sql
    # rates are never summed: no overall rate over the listed areas
    cols = comp.semantics.columns
    assert cols["later_per_100k_residents"].numerator is None
    assert cols["rate_percent_change"].kind == "non_additive"
    assert not re.search(r"\b(sum|avg)\s*\(\s*r\.", comp.sql)
    d = comp.description
    assert (d["earlier_period"], d["later_period"]) == ("2023-01-01 to 2023-12-31",
                                                        "2024-01-01 to 2024-12-31")
    assert d["filters"]["min_population"] == 1000 and d["filters"]["residential_only"] is True
    assert (d["top_n"], d["sort"], d["ranking_period"]) == (5, "asc", 2024)


def test_single_period_area_rate_ranking_keeps_its_columns():
    q = "Which five neighborhoods had the lowest crime rate per resident in 2024?"
    plan = normalized(q, standalone_question=q, time_start="2024-01-01")
    assert plan["include_percent_change"] is False
    comp = compile_plan(plan, [], CTX)
    assert _output_columns(comp.sql) == ["neighborhood", "complaints", "population",
                                         "per_100k_residents"]
    assert comp.semantics.order_by == "per_100k_residents"
    assert bound(comp, r"LIMIT %\((\w+)\)s$") == 5


def test_single_area_rate_comparison():
    q = "How did Brooklyn's crime rate per 100,000 residents change from 2023 to 2024?"
    plan = normalized(q, standalone_question=q, dimensions=[], top_n=None, places=["Brooklyn"])
    assert plan["metric"] == "rate_per_100k" and plan["include_percent_change"]
    comp = compile_plan(plan, [BROOKLYN], CTX)
    check_sql(comp.sql)
    assert _output_columns(comp.sql) == COMPARISON_COLUMNS[1:]
    assert "Brooklyn" in comp.params.values() and "Brooklyn" not in comp.sql
    # one area: the rate is its own count over its own population (claims can check it)
    assert comp.semantics.columns["later_per_100k_residents"].denominator == "population"


def test_multi_area_rate_comparison_labels_each_area():
    q = "Compare the crime rate change from 2023 to 2024 in Brooklyn and Greenpoint"
    plan = normalized(q, standalone_question=q, dimensions=[], top_n=None,
                      places=["Brooklyn", "Greenpoint"])
    comp = compile_plan(plan, [BROOKLYN, GREENPOINT], CTX)
    check_sql(comp.sql)
    assert _output_columns(comp.sql) == ["area", *COMPARISON_COLUMNS[1:]]


def test_neighborhoods_within_a_borough_are_scoped_by_bound_borough():
    q = "Which neighborhoods in Brooklyn had the lowest crime rate, and the percent change from 2023 to 2024?"
    plan = normalized(q, standalone_question=q, places=["Brooklyn"])
    comp = compile_plan(plan, [BROOKLYN], CTX)
    assert re.search(r"FROM neighborhood_names\) z WHERE z\.borough = %\(\w+\)s", comp.sql)
    assert _output_columns(comp.sql) == COMPARISON_COLUMNS


def test_period_before_the_data_starts_is_null_not_zero():
    q = "How did the crime rate change in 2006 compared with the previous year?"
    plan = normalized(q, standalone_question=q, dimensions=[], top_n=None,
                      time_start="2006-01-01", time_end="2006-12-31", comparison="previous_year")
    comp = compile_plan(plan, [], CTX)
    assert "NULL::bigint AS earlier_complaints" in comp.sql
    count = semantic.normalize(planner(standalone_question="percent change of robberies 2006",
                                       dimensions=[], top_n=None, time_start="2006-01-01",
                                       time_end="2006-12-31"), "percent change of robberies 2006")
    comp = compile_plan(count, [], CTX)
    assert "NULL::bigint AS complaints" in comp.sql  # the count change, too


def test_share_change_declines_instead_of_answering_counts():
    q = "How did the share of complaints that were robberies change from 2023 to 2024?"
    plan = semantic.normalize(planner(standalone_question=q, metric="share", dimensions=[],
                                      top_n=None, crime_types=["Robbery"]), q)
    assert plan["metric"] == "share"
    assert isinstance(compile_plan(plan, [], CTX), Unsupported)  # not a count change


# ── 3. regression: the old shape can no longer be answered ─────────────────────────────


def test_old_compilation_returned_only_citywide_totals_and_is_now_rejected():
    # What the old rules produced: the rate overwritten by the count-change metric.
    old_plan = {**normalized(), "metric": "percent_change"}
    start, end = period(old_plan, CTX)
    sql, sem = _change(COMPLAINTS, {**old_plan, "dimensions": []}, _Builder(), start, end, CITY, CTX)
    old_columns = _output_columns(sql)
    assert old_columns == ["earlier_period", "earlier_complaints", "later_period",
                           "later_complaints", "percent_change"]
    assert "neighborhood" not in old_columns and "LIMIT" not in sql  # citywide totals
    # The contract rejects that result for the plan that was asked ...
    problems = contract.violations(normalized(), old_columns, sem, {"period": "2023-01-01 to "
                                                                    "2024-12-31"})
    assert any("neighborhood" in p for p in problems)
    assert any("population" in p for p in problems)
    # ... and even the old plan shape no longer compiles to citywide totals.
    assert "neighborhood" in _output_columns(compile_plan(old_plan, [], CTX).sql)
    # The new compilation has one row per neighborhood.
    assert "neighborhood" in _output_columns(compile_plan(normalized(), [], CTX).sql)


# ── 5. the plan/result contract ──────────────────────────────────────────────────────────


def _sem(order_by=None, **kinds) -> ResultSemantics:
    return ResultSemantics({c: ColumnSemantics(c, k) for c, k in kinds.items()},
                           order_by=order_by)


FULL_SEM = _sem("later_per_100k_residents", neighborhood="dimension", population="non_additive",
                earlier_period="dimension", earlier_complaints="non_additive",
                earlier_per_100k_residents="ratio", later_period="dimension",
                later_complaints="non_additive", later_per_100k_residents="ratio",
                rate_percent_change="non_additive")
DESCRIPTION = {"period": "2023-01-01 to 2024-12-31", "earlier_period": "2023-01-01 to 2023-12-31",
               "later_period": "2024-01-01 to 2024-12-31"}


def test_contract_accepts_the_full_comparison():
    assert contract.violations(normalized(), COMPARISON_COLUMNS, FULL_SEM, DESCRIPTION) == []


@pytest.mark.parametrize("drop, expect", [
    ("neighborhood", "dimension 'neighborhood'"),
    ("population", "population"),
    ("earlier_per_100k_residents", "earlier_per_100k_residents"),
    ("later_per_100k_residents", "later_per_100k_residents"),
    ("rate_percent_change", "rate_percent_change"),
    ("earlier_period", "earlier_period"),
])
def test_contract_rejects_missing_columns(drop, expect):
    cols = [c for c in COMPARISON_COLUMNS if c != drop]
    problems = contract.violations(normalized(), cols, FULL_SEM, DESCRIPTION)
    assert any(expect in p for p in problems), problems


def test_contract_rejects_a_citywide_rate_for_a_neighborhood_plan():
    cols = ["complaints", "population", "per_100k_residents"]
    problems = contract.violations(normalized(time_start="2024-01-01", include_percent_change=False,
                                              comparison="none"), cols,
                                   _sem(complaints="additive", population="non_additive",
                                        per_100k_residents="ratio"))
    assert any("neighborhood" in p for p in problems)


def test_contract_rejects_ambiguous_comparison_columns_and_a_missing_order():
    cols = [*COMPARISON_COLUMNS, "complaints"]
    sem = _sem(None, **{c: FULL_SEM.columns[c].kind for c in COMPARISON_COLUMNS},
               complaints="additive")
    problems = contract.violations(normalized(), cols, sem, DESCRIPTION)
    assert any("'complaints' does not say which period" in p for p in problems)
    assert any("must declare the column it is ordered by" in p for p in problems)


def test_contract_rejects_ranking_by_the_wrong_period():
    sem = _sem("earlier_per_100k_residents",
               **{c: FULL_SEM.columns[c].kind for c in COMPARISON_COLUMNS})
    problems = contract.violations(normalized(), COMPARISON_COLUMNS, sem, DESCRIPTION)
    assert any("not the 2024 rate" in p for p in problems)


def test_contract_rejects_duplicate_names():
    assert contract.violations(normalized(), [*COMPARISON_COLUMNS, "population"], FULL_SEM,
                               DESCRIPTION)


def test_compiler_declines_when_the_result_would_lose_a_dimension(monkeypatch, caplog):
    from nyc_crime_rag import compiler

    def citywide(src, plan, b, start, end, area, ctx, listed=None):
        b.use("by neighborhood", "sort", "top_n", "ranking_period", "min_population")  # it lies
        return _change(src, {**plan, "dimensions": []}, b, start, end, area, ctx)

    monkeypatch.setattr(compiler, "_rate_change", citywide)
    with caplog.at_level("DEBUG"):
        assert isinstance(compile_plan(normalized(), [], CTX), Unsupported)
    logged = caplog.text
    assert "requested dimension 'neighborhood' is missing" in logged
    # Plan fields and column names only: never the question or any part of it.
    assert "Which five" not in logged and "Rikers" not in logged and "safe" not in logged


@pytest.mark.asyncio
async def test_a_result_that_fails_the_contract_is_never_answered(monkeypatch, caplog):
    """Defence in depth: even if executed rows lost the plan's shape, no answer is written."""
    comp = compile_plan(normalized(), [], CTX)
    monkeypatch.setattr(agent, "compile_plan", lambda *a, **k: comp)
    monkeypatch.setattr(agent, "emit", lambda *a, **k: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(pg_analytics_db="x"))

    async def no_cache(*a, **k):
        return None

    @contextlib.asynccontextmanager
    async def connection(_db=None):
        yield object()

    async def fetch(_conn, _sql, _params=None):  # citywide totals, whatever the SQL says
        return (["earlier_complaints", "later_complaints"],
                [{"earlier_complaints": 1, "later_complaints": 2}], False)

    async def must_not_retrieve(*a, **k):
        raise AssertionError("answer preparation must not start")

    monkeypatch.setattr(agent.answer_cache, "get_result", no_cache)
    monkeypatch.setattr(agent.answer_cache, "put_result", no_cache)
    monkeypatch.setattr(agent.postgres, "connection", connection)
    monkeypatch.setattr(agent.postgres, "fetch", fetch)
    monkeypatch.setattr(agent, "_retrieve", must_not_retrieve)
    out = await agent.compiled_analyst({"plan": normalized(), "context": CTX, "places": []})
    assert out["outcome"] == "query_error" and out["rows"] == [] and out["query"] is None
    assert out["error"] == agent.CONTRACT_FAILURE and out["contract_violation"] is True
    assert "Which five" not in caplog.text and "Rikers" not in caplog.text


def test_comparison_caveat_says_missing_is_not_zero():
    caveats = " ".join(agent._dataset_caveats(normalized(), CTX))
    assert "not zero" in caveats and "2020 Census" in caveats


# ── 6. follow-ups keep the composition ───────────────────────────────────────────────────


def test_follow_up_year_moves_the_comparison_and_the_ranking_period():
    previous = normalized()
    follow = semantic.normalize(planner(standalone_question="what about 2022?", dimensions=[],
                                        top_n=None, time_start="2022-01-01",
                                        time_end="2022-12-31"), "what about 2022?")
    merged, changed = semantic.merge_follow_up(previous, follow, "what about 2022?")
    merged = semantic.normalize(merged, "what about 2022?")
    assert "period" in changed
    assert merged["metric"] == "rate_per_100k" and merged["include_percent_change"]
    assert merged["dimensions"] == ["neighborhood"] and merged["top_n"] == 5
    assert merged["ranking_period"] == 2022
    comp = compile_plan(merged, [], CTX)
    assert comp.description["earlier_period"] == "2021-01-01 to 2021-12-31"
    assert _output_columns(comp.sql) == COMPARISON_COLUMNS
