"""Two-period comparison answers: claims bound to their own period, and the data-only header.

ALL FIGURES HERE ARE SYNTHETIC test values (made-up neighbourhood counts, rates and populations
shaped like a compiled two-period rate comparison); they are not production data.

Regression: a correct summary of a 2023-vs-2024 rate comparison was rejected (invalid_claim +
unbound_number) because the evidence period was only the plan's later year and a claim's
"year": 2023 on an earlier_* column was checked against it. The fix binds every earlier_* /
later_* figure to its own row's period instead, and is stricter than before: the other period's
year or label on a figure, or a figure written next to only the other period's year, is
rejected.
"""

import json
from types import SimpleNamespace

import pytest
from plans import CTX

from nyc_crime_rag import agent, resolve, semantic
from nyc_crime_rag.claims import query_id
from nyc_crime_rag.compiler import compile_plan
from nyc_crime_rag.evidence import cell_claim, data_only_answer, validate_answer

QUESTION = ("Which five NYC neighborhoods had the lowest complaint rate per 100,000 residents in "
            "2024? Show the 2024 count, population, rate, the 2023 rate and the percentage change "
            "between 2023 and 2024. Rank them by the 2024 rate from lowest to highest.")
COLUMNS = ["neighborhood", "population", "earlier_period", "earlier_complaints",
           "earlier_per_100k_residents", "later_period", "later_complaints",
           "later_per_100k_residents", "rate_percent_change"]
# SYNTHETIC: (neighborhood, population, 2023 count, 2023 rate, 2024 count, 2024 rate, change %)
SYNTHETIC_ROWS = [
    ("Borough Park", 93905, 1581, 1683.6, 1624, 1729.4, 2.7),
    ("Windsor Terrace-South Slope", 23622, 535, 2264.8, 481, 2036.2, -10.1),
    ("Bay Terrace-Clearview", 23287, 480, 2061.2, 485, 2082.7, 1.0),
    ("East Flushing", 34704, 855, 2463.7, 764, 2201.5, -10.6),
    ("Arden Heights-Rossville", 30683, 673, 2193.4, 685, 2232.5, 1.8),
]
Y23, Y24 = "2023-01-01 to 2023-12-31", "2024-01-01 to 2024-12-31"


def plan_for(time_start="2024-01-01", time_end="2024-12-31", **extra) -> dict:
    raw = semantic.SemanticFields().model_dump() | {
        "intent": "data", "standalone_question": QUESTION, "places": [], "crime_types": [],
        "dimensions": ["neighborhood"], "top_n": 5, "metric": "rate_per_100k",
        "time_start": time_start, "time_end": time_end} | extra
    # The dates in a question decide: other dates need a question that does not name 2023 and 2024.
    question = QUESTION if time_start == "2024-01-01" else "Which five neighborhoods had the lowest crime rate?"
    return resolve.check_plan(semantic.normalize(raw, question), question, CTX).plan


def state_for(plan: dict | None = None, rows=SYNTHETIC_ROWS, earlier=Y23, later=Y24,
              **over) -> dict:
    plan = plan or plan_for()
    comp = compile_plan(plan, [], CTX)
    out = [dict(zip(COLUMNS, (n, p, earlier, c3, r3, later, c4, r4, ch), strict=True))
           for n, p, c3, r3, c4, r4, ch in rows]
    return {"plan": plan, "context": CTX, "columns": COLUMNS, "rows": out, "truncated": False,
            "semantics": comp.semantics.as_dict(), "description": comp.description,
            "route": "compiled", "language": "sql", "query": comp.sql, "params": comp.params,
            "caveats": [], "places": [], "outcome": "answered"} | over


@pytest.fixture
def ev():
    return agent.build_evidence(state_for())


def claim(ev, row: int, col: str, value, unit: str, kind="metric_value", **dims) -> dict:
    return {"claim_type": kind, "metric": col, "value": value, "unit": unit,
            "dimensions": {"neighborhood": SYNTHETIC_ROWS[row][0]} | dims,
            "evidence": {"query_id": query_id(ev.query, ev.params), "row_id": f"r{row}",
                         "column": col}}


GOOD_TEXT = (
    "Borough Park had the lowest 2024 rate: 1,729.4 reported complaints per 100,000 residents "
    "(1,624 complaints, population 93,905), up 2.7% from 1,683.6 in 2023 (1,581 complaints). "
    "Windsor Terrace-South Slope was next at 2,036.2 per 100,000 in 2024 (481 complaints, "
    "population 23,622), down −10.1% from 2,264.8 in 2023 (535 complaints). "
    "Bay Terrace-Clearview followed at 2,082.7 in 2024, up 1.0% from 2,061.2 in 2023.")


def good_claims(ev) -> list[dict]:
    return [
        claim(ev, 0, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2024),
        claim(ev, 0, "later_complaints", 1624, "complaints", year=2024),
        claim(ev, 0, "population", 93905, "residents"),
        claim(ev, 0, "rate_percent_change", 2.7, "percent", "change"),
        claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", year=2023),
        claim(ev, 0, "earlier_complaints", 1581, "complaints", year=2023),
        claim(ev, 1, "later_per_100k_residents", 2036.2, "per_100k", "rate", later_period=Y24),
        claim(ev, 1, "later_complaints", 481, "complaints", year=2024),
        claim(ev, 1, "population", 23622, "residents"),
        claim(ev, 1, "rate_percent_change", -10.1, "percent", "change"),
        claim(ev, 1, "earlier_per_100k_residents", 2264.8, "per_100k", "rate",
              earlier_period=Y23),
        claim(ev, 1, "earlier_complaints", 535, "complaints", year=2023),
        claim(ev, 2, "later_per_100k_residents", 2082.7, "per_100k", "rate", year=2024),
        claim(ev, 2, "rate_percent_change", 1.0, "percent", "change"),
        claim(ev, 2, "earlier_per_100k_residents", 2061.2, "per_100k", "rate", year=2023),
    ]


# ── the regression: a correct two-period summary is accepted ──


def test_evidence_covers_both_compared_windows(ev):
    assert ev.comparison == {"earlier": Y23, "later": Y24}
    assert ev.period == "2023-01-01 to 2024-12-31"


def test_correct_two_period_summary_is_accepted(ev):
    problems, checked = validate_answer(GOOD_TEXT, ev, good_claims(ev))
    assert problems == []
    assert len(checked) == len(good_claims(ev))


@pytest.mark.parametrize("style", ["year", "own_period_label", "area_only"])
def test_each_claim_dimension_style_is_accepted(ev, style):
    claims = good_claims(ev)
    for c in claims:
        dims = c["dimensions"]
        side = c["metric"].split("_", 1)[0] if c["metric"].startswith(("earlier_", "later_")) \
            else None
        for k in ("year", "earlier_period", "later_period"):
            dims.pop(k, None)
        if side and style == "year":
            dims["year"] = 2023 if side == "earlier" else 2024
        elif side and style == "own_period_label":
            dims[f"{side}_period"] = Y23 if side == "earlier" else Y24
    assert validate_answer(GOOD_TEXT, ev, claims)[0] == []


def test_ordering_and_years_in_prose_are_context_not_claims(ev):
    text = ("Ranked by the 2024 rate from lowest to highest, the five neighborhoods were Borough "
            "Park (1,729.4 in 2024), Windsor Terrace-South Slope (2,036.2 in 2024) and Bay "
            "Terrace-Clearview (2,082.7 in 2024).")
    claims = [claim(ev, i, "later_per_100k_residents", v, "per_100k", "rate", year=2024)
              for i, v in ((0, 1729.4), (1, 2036.2), (2, 2082.7))]
    assert validate_answer(text, ev, claims)[0] == []


# ── mutations: every one must be rejected ──


def _mutated(ev, text: str, claims: list[dict]) -> list[str]:
    return validate_answer(text, ev, claims)[0]


def test_number_assigned_to_the_wrong_neighborhood(ev):
    c = claim(ev, 1, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2024)
    assert _mutated(ev, "Windsor Terrace-South Slope had 1,729.4 per 100,000 in 2024.", [c])


def test_number_bound_to_the_right_row_but_written_under_another_area(ev):
    c = claim(ev, 0, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2024)
    problems = _mutated(ev, "Windsor Terrace-South Slope had 1,729.4 per 100,000 in 2024.", [c])
    assert any("another row" in p for p in problems)


def test_2023_value_claimed_as_2024(ev):
    c = claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", year=2024)
    problems = _mutated(ev, "Borough Park's 2024 rate was 1,683.6 per 100,000.", [c])
    assert any("earlier period's figure" in p for p in problems)


def test_2023_value_with_the_later_period_label(ev):
    c = claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate",
              later_period=Y24)
    problems = _mutated(ev, "Borough Park's rate was 1,683.6 per 100,000.", [c])
    assert any("not the later period" in p for p in problems)


def test_2023_value_written_as_2024_with_a_correct_claim(ev):
    # The claim is right; the prose puts the 2023 figure next to 2024 only.
    c = claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", year=2023)
    problems = _mutated(ev, "Borough Park's rate was 1,683.6 per 100,000 in 2024.", [c])
    assert any("other period's figure" in p for p in problems)


def test_count_described_as_a_rate(ev):
    c = claim(ev, 0, "later_complaints", 1624, "per_100k", "rate", year=2024)
    assert _mutated(ev, "Borough Park's 2024 rate was 1,624 per 100,000.", [c])


def test_rate_change_described_as_a_count_change(ev):
    c = claim(ev, 0, "rate_percent_change", 2.7, "complaints", "change")
    assert _mutated(ev, "Borough Park had 2.7 more complaints.", [c])


def test_percent_change_given_a_single_year(ev):
    c = claim(ev, 0, "rate_percent_change", 2.7, "percent", "change", year=2024)
    problems = _mutated(ev, "Borough Park's rate rose 2.7%.", [c])
    assert any("not one period's figure" in p for p in problems)


def test_population_given_a_period(ev):
    c = claim(ev, 0, "population", 93905, "residents", earlier_period=Y23)
    assert _mutated(ev, "Borough Park has 93,905 residents.", [c])


def test_two_neighborhoods_figures_swapped(ev):
    text = "Borough Park had 2,036.2 per 100,000 in 2024; Windsor Terrace-South Slope had 1,729.4."
    claims = [claim(ev, 0, "later_per_100k_residents", 2036.2, "per_100k", "rate", year=2024),
              claim(ev, 1, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2024)]
    assert _mutated(ev, text, claims)


def test_two_periods_figures_swapped(ev):
    text = "Borough Park went from 1,729.4 in 2023 to 1,683.6 in 2024."
    claims = [claim(ev, 0, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2023),
              claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", year=2024)]
    assert len(_mutated(ev, text, claims)) >= 2
    # Even with honest claims the prose still swaps them.
    honest = [claim(ev, 0, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2024),
              claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", year=2023)]
    assert sum("other period's figure" in p for p in _mutated(ev, text, honest)) == 1


def test_negative_percent_loses_its_sign(ev):
    c = claim(ev, 1, "rate_percent_change", 10.1, "percent", "change")
    assert _mutated(ev, "Windsor Terrace-South Slope's rate changed by 10.1%.", [c])


@pytest.mark.parametrize("minus", ["-", "−"])
def test_negative_percent_with_its_sign_is_accepted(ev, minus):
    c = claim(ev, 1, "rate_percent_change", -10.1, "percent", "change")
    text = f"Windsor Terrace-South Slope's rate changed by {minus}10.1%."
    assert _mutated(ev, text, [c]) == []


def test_decimal_changed_beyond_rounding(ev):
    c = claim(ev, 0, "later_per_100k_residents", 1729.9, "per_100k", "rate", year=2024)
    assert _mutated(ev, "Borough Park had 1,729.9 per 100,000 in 2024.", [c])


def test_rounding_within_written_precision_is_accepted(ev):
    c = claim(ev, 0, "later_per_100k_residents", 1729, "per_100k", "rate", year=2024)
    assert _mutated(ev, "Borough Park had about 1,729 per 100,000 in 2024.", [c]) == []


def test_unsupported_number_added(ev):
    text = GOOD_TEXT + " The citywide rate was 3,412.5."
    problems = _mutated(ev, text, good_claims(ev))
    assert any("3,412.5" in p for p in problems)


def test_rates_summed_or_averaged(ev):
    # 1683.6 + 1729.4 = 3413.0 ; mean = 1706.5 — neither is a stored figure.
    for value in (3413.0, 1706.5):
        c = claim(ev, 0, "later_per_100k_residents", value, "per_100k", "rate", year=2024)
        assert _mutated(ev, f"Borough Park averaged {value:,.1f} per 100,000.", [c])


@pytest.mark.parametrize("text", [
    "Borough Park is the safest neighborhood, with 1,729.4 per 100,000 in 2024.",
    "Borough Park is dangerous: 1,729.4 per 100,000 in 2024.",
    "Because of more policing, Borough Park had 1,729.4 per 100,000 in 2024.",
    "You are unlikely to be a victim in Borough Park (1,729.4 per 100,000 in 2024).",
    "There is a 1.7% chance you will be robbed in Borough Park.",
])
def test_judgement_causal_probability_and_personal_risk_wording(ev, text):
    c = claim(ev, 0, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2024)
    assert _mutated(ev, text, [c])


def test_comparison_missing_one_period_cannot_claim_a_change():
    rows = [r[:3] + (None, None) + r[5:] for r in SYNTHETIC_ROWS]
    ev = agent.build_evidence(state_for(rows=[(n, p, c3, r3, c4, r4, None)
                                              for n, p, c3, r3, c4, r4, _ in rows]))
    c = claim(ev, 0, "rate_percent_change", 2.7, "percent", "change")
    assert _mutated(ev, "Borough Park's rate rose 2.7% from 2023 to 2024.", [c])
    c = claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", year=2023)
    assert _mutated(ev, "In 2023 Borough Park had 1,683.6 per 100,000.", [c])


# ── code-built claims (data-only answers) stay bound to their own period ──


def test_cell_claims_carry_only_their_own_period(ev):
    assert cell_claim(ev, 0, "earlier_complaints")["dimensions"] == {
        "neighborhood": "Borough Park", "earlier_period": Y23}
    assert cell_claim(ev, 0, "later_per_100k_residents")["dimensions"] == {
        "neighborhood": "Borough Park", "later_period": Y24}
    assert cell_claim(ev, 0, "rate_percent_change")["dimensions"] == {
        "neighborhood": "Borough Park"}


# ── the data-only header ──


def test_data_only_header_names_both_full_years(ev):
    out = data_only_answer(ev)
    assert f"Comparison: {Y23} vs. {Y24}." in out
    assert "Period:" not in out
    assert "Borough Park" in out and "1,683.6" in out and "1,729.4" in out


def test_rows_labelled_unlike_the_header_keep_their_labels():
    ev = agent.build_evidence(state_for(earlier="2023-01-01 to 2023-06-30"))
    out = data_only_answer(ev)
    assert f"Comparison: {Y23} vs. {Y24}." in out
    assert "Borough Park, 2023-01-01 to 2023-06-30, 2024-01-01 to 2024-12-31" in out
    plain = data_only_answer(agent.build_evidence(state_for()))
    assert "Borough Park, 2023" not in plain and "- Borough Park" in plain


def test_header_for_same_period_last_year():
    # This year to date against the same dates a year before (CTX data runs to 2026-11-27).
    plan = plan_for("2026-01-01", "2026-11-27", comparison="same_period_last_year")
    ev = agent.build_evidence(state_for(plan, earlier="2025-01-01 to 2025-11-27",
                                        later="2026-01-01 to 2026-11-27"))
    assert "Comparison: 2025-01-01 to 2025-11-27 vs. 2026-01-01 to 2026-11-27." in \
        data_only_answer(ev)


def test_header_for_a_partial_latest_year():
    through = CTX["data_through"]  # the compiler clips the later window to the data
    year = int(str(through)[:4])
    plan = plan_for(f"{year}-01-01", f"{year}-12-31", comparison="previous_year")
    ev = agent.build_evidence(state_for(plan))
    later = ev.comparison["later"]
    assert later == f"{year}-01-01 to {through}"
    assert ev.comparison["earlier"] == f"{year - 1}-01-01 to {year - 1}{str(through)[4:]}"
    assert f"Comparison: {ev.comparison['earlier']} vs. {later}." in data_only_answer(ev)


def test_single_period_answer_keeps_the_period_header():
    plan = {"intent": "data", "standalone_question": "Complaints in Borough Park in 2024",
            "dataset": "complaints", "comparison": "none", "metric": "count",
            "time_start": "2024-01-01", "time_end": "2024-12-31"}
    st = {"plan": plan, "context": CTX, "columns": ["neighborhood", "complaints"],
          "rows": [{"neighborhood": "Borough Park", "complaints": 1624}], "truncated": False,
          "semantics": {}, "description": {"period": Y24}, "route": "compiled",
          "language": "sql", "query": "SELECT 1", "params": [], "caveats": [], "places": []}
    ev = agent.build_evidence(st)
    assert ev.comparison == {}
    out = data_only_answer(ev)
    assert f"Period: {Y24}." in out and "Comparison:" not in out


def test_unknown_windows_get_a_neutral_label(monkeypatch):
    def broken(*_a, **_k):
        raise ValueError("no window")

    monkeypatch.setattr(agent, "comparison_windows", broken)
    ev = agent.build_evidence(state_for())
    out = data_only_answer(ev)
    assert "Comparison: two periods (the windows could not be determined" in out
    assert "2024-01-01 to 2024-12-31 vs." not in out


def test_window_outside_the_data_is_labelled():
    plan = plan_for("2006-01-01", "2006-12-31", comparison="previous_year")
    labels = agent.comparison_periods(plan, CTX)
    assert labels["earlier"].endswith("(no data)")


def test_no_rows_keeps_the_comparison_header():
    ev = agent.build_evidence(state_for(rows=[]))
    assert ev.comparison == {"earlier": Y23, "later": Y24}
    assert f"Comparison: {Y23} vs. {Y24}" in data_only_answer(ev)


def test_follow_up_that_changes_the_period_changes_the_header():
    first = agent.build_evidence(state_for())
    plan = plan_for("2022-01-01", "2022-12-31", comparison="previous_year")
    second = agent.build_evidence(state_for(plan, earlier="2021-01-01 to 2021-12-31",
                                            later="2022-01-01 to 2022-12-31"))
    assert first.comparison["later"] == Y24
    assert second.comparison == {"earlier": "2021-01-01 to 2021-12-31",
                                 "later": "2022-01-01 to 2022-12-31"}


def test_the_prompt_packet_carries_the_windows(ev):
    packet = json.loads(ev.for_prompt(30))
    assert packet["comparison_periods"] == {"earlier": Y23, "later": Y24}


# ── the answer loop: no extra model calls, data-only after two rejections ──


@pytest.fixture
def loop(monkeypatch):
    monkeypatch.setattr(agent, "emit", lambda *a, **k: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
        history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics"))
    calls: list[str] = []
    replies: list[tuple[str, list]] = []

    async def write(_system, user):
        calls.append(user)
        text, claims = replies[len(calls) - 1]
        return text, {"claims": claims, "chart": None}, []

    monkeypatch.setattr(agent, "_write", write)
    return calls, replies


@pytest.mark.asyncio
async def test_correct_first_answer_is_not_regenerated(loop):
    calls, replies = loop
    st = state_for()
    ev = agent.build_evidence(st)
    replies.append((GOOD_TEXT, good_claims(ev)))
    text, _meta, validation = await agent.validated_answer(st, ev)
    assert validation["status"] == "passed" and len(calls) == 1 and text == GOOD_TEXT
    assert "comparison_periods" in calls[0]


@pytest.mark.asyncio
async def test_wrong_period_answer_retries_once_then_is_data_only(loop, caplog):
    calls, replies = loop
    st = state_for()
    ev = agent.build_evidence(st)
    bad = claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", year=2024)
    secret = "Borough Park's 2024 rate was 1,683.6 per 100,000."
    replies.extend([(secret, [bad]), (secret, [bad])])
    with caplog.at_level("DEBUG"):
        text, _meta, validation = await agent.validated_answer(st, ev)
    assert validation["status"] == "data_only" and len(calls) == 2
    assert f"Comparison: {Y23} vs. {Y24}." in text
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "1,683.6" not in logged and "Borough Park" not in logged and "2024 rate" not in logged
