"""Answer-validation fingerprints, and the claim shapes the primary model actually writes.

ALL FIGURES ARE SYNTHETIC (the two-period fixture of test_comparison_claims). One isolated
call to the primary answer model on that fixture returned a structurally valid contract whose
claims failed in three ways, read from its privacy-safe fingerprint:

* every population claim had a unit the validator did not know (unit_unknown): the answer
  prompt never said that a population column takes "residents";
* the two negative percent changes were quoted as magnitudes on "metric_value" claims, which
  the signed-magnitude rule only allowed for "change" claims;
* rank ordinals written beside each neighbourhood (1, 2, 3) were read as figures: at integer
  precision they equal other rows' percent changes (1.0, 1.8, 2.7), so they were flagged as
  figures in the wrong row (wrong_row).

The tests below hold the fixes to those shapes and keep every rejection that matters.
"""

import json
import logging
from types import SimpleNamespace

import pytest
from test_comparison_claims import QUESTION, SYNTHETIC_ROWS, Y23, Y24, claim, state_for

from nyc_crime_rag import agent, answer_cache, diagnostics, prompts
from nyc_crime_rag.evidence import validate_answer
from nyc_crime_rag.observability import problem_kinds


@pytest.fixture
def ev():
    return agent.build_evidence(state_for())


def kinds(ev, text, claims):
    return problem_kinds(validate_answer(text, ev, claims)[0])


# ── the model's shapes, made valid ──


def model_shaped_answer(ev, pop_unit="people", minus=""):
    """A numbered list, population with a non-canonical unit, percent changes as metric_value
    claims, negative changes written as magnitudes with "down" (or with a minus sign)."""
    lines, claims = [], []
    for i, (name, pop, _c3, r3, c4, r4, ch) in enumerate(SYNTHETIC_ROWS[:3]):
        if ch < 0:
            move = f"down {minus}{abs(ch):.1f}%" if not minus else f"a change of {minus}{abs(ch):.1f}%"
        else:
            move = f"up {ch:.1f}%"
        lines.append(f"{i + 1}. {name}: population {pop:,}; {c4:,} complaints and {r4:,.1f} per "
                     f"100,000 residents in 2024, {move} from {r3:,.1f} in 2023.")
        claims += [
            claim(ev, i, "population", pop, pop_unit),
            claim(ev, i, "later_complaints", c4, "complaints", year=2024),
            claim(ev, i, "later_per_100k_residents", r4, "per_100k", "rate", year=2024),
            claim(ev, i, "earlier_per_100k_residents", r3, "per_100k", "rate", year=2023),
            claim(ev, i, "rate_percent_change", ch, "percent"),  # metric_value, as the model did
        ]
    return "\n".join(lines), claims


@pytest.mark.parametrize("pop_unit", ["residents", "people", "persons", "inhabitants"])
def test_production_equivalent_shape_is_accepted(ev, pop_unit):
    text, claims = model_shaped_answer(ev, pop_unit)
    assert validate_answer(text, ev, claims)[0] == []


def test_unicode_minus_is_a_minus_sign(ev):
    text, claims = model_shaped_answer(ev, minus="−")
    assert validate_answer(text, ev, claims)[0] == []
    c = claim(ev, 1, "rate_percent_change", "−10.1", "percent", "change")
    assert kinds(ev, "Windsor Terrace-South Slope: −10.1%.", [c]) == []


def ranked_table(ev, ranks=(1, 2, 3)):
    """A markdown table with a rank column, as the model may write it (SYNTHETIC rows)."""
    lines = ["| # | Neighborhood | 2024 rate |", "|---|---|---|"]
    claims = []
    for rank, i in zip(ranks, range(3), strict=True):
        name, r4 = SYNTHETIC_ROWS[i][0], SYNTHETIC_ROWS[i][5]
        lines.append(f"| {rank} | {name} | {r4:,.1f} |")
        claims.append(claim(ev, i, "later_per_100k_residents", r4, "per_100k", "rate", year=2024))
    return "\n".join(lines), claims


def test_rank_beside_its_row_is_bound_to_that_row(ev):
    # Without the rank rule, "1" and "3" round to other rows' percent changes (1.0, 2.7)
    # and are flagged as figures in the wrong row.
    text, claims = ranked_table(ev)
    claims += [claim(ev, i, "rate_percent_change", SYNTHETIC_ROWS[i][6], "percent", "change")
               for i in range(3)]
    assert validate_answer(text, ev, claims)[0] == []
    assert validate_answer("1) Borough Park: 1,729.4 in 2024.", ev, claims[:1])[0] == []


def test_rank_rule_binds_only_the_named_rows_own_position(ev):
    claims = [claim(ev, i, "rate_percent_change", SYNTHETIC_ROWS[i][6], "percent", "change")
              for i in range(3)]
    # "3" beside Windsor Terrace (position 2) is not its rank: it is Borough Park's 2.7.
    assert "wrong_row" in kinds(ev, "| 3 | Windsor Terrace-South Slope |", claims)
    # A decimal or a percentage is never a rank.
    assert "wrong_row" in kinds(ev, "| 1.0 | Borough Park |", claims)
    assert kinds(ev, "| 1% | Borough Park |", claims)


def test_rank_rule_needs_an_ordered_result(ev):
    ev.query = ev.query.replace("ORDER BY", "GROUP BY")
    claims = [claim(ev, i, "rate_percent_change", SYNTHETIC_ROWS[i][6], "percent", "change")
              for i in range(3)]
    assert "wrong_row" in kinds(ev, "| 1 | Borough Park |", claims)


def test_own_full_period_label_is_accepted(ev):
    c = claim(ev, 0, "later_per_100k_residents", 1729.4, "per_100k", "rate", period=Y24)
    assert kinds(ev, "Borough Park: 1,729.4 in 2024.", [c]) == []


# ── the same shapes stay rejected when they are wrong ──


def test_model_shape_with_a_wrong_period_is_rejected(ev):
    text, claims = model_shaped_answer(ev)
    claims[3]["dimensions"]["year"] = 2024  # the 2023 rate labelled 2024
    assert "invalid_claim" in kinds(ev, text, claims)
    c = claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate", period=Y24)
    assert "invalid_claim" in kinds(ev, "Borough Park: 1,683.6.", [c])
    c = claim(ev, 0, "earlier_per_100k_residents", 1683.6, "per_100k", "rate",
              period="2023-01-01 to 2024-12-31")
    assert "invalid_claim" in kinds(ev, "Borough Park: 1,683.6.", [c])


def test_model_shape_with_a_wrong_neighborhood_is_rejected(ev):
    text, claims = model_shaped_answer(ev)
    claims[2]["dimensions"]["neighborhood"] = "Windsor Terrace-South Slope"
    assert "invalid_claim" in kinds(ev, text, claims)


def test_population_unit_synonyms_only_fit_population(ev):
    c = claim(ev, 0, "later_complaints", 1624, "people", year=2024)
    assert "invalid_claim" in kinds(ev, "Borough Park: 1,624 complaints in 2024.", [c])
    c = claim(ev, 0, "population", 93905, "folks")
    assert "invalid_claim" in kinds(ev, "Borough Park has 93,905 residents.", [c])


@pytest.mark.parametrize("unit", ["people", "residents"])
def test_population_still_cannot_take_a_single_period(ev, unit):
    c = claim(ev, 0, "population", 93905, unit, year=2024)
    assert "invalid_claim" in kinds(ev, "Borough Park has 93,905 residents.", [c])


@pytest.mark.parametrize("ctype", ["metric_value", "change"])
def test_percent_change_still_cannot_take_a_single_period(ev, ctype):
    c = claim(ev, 0, "rate_percent_change", 2.7, "percent", ctype, year=2024)
    assert "invalid_claim" in kinds(ev, "Borough Park: up 2.7%.", [c])


@pytest.mark.parametrize("ctype", ["metric_value", "change"])
@pytest.mark.parametrize("text", [
    "Windsor Terrace-South Slope's rate changed by 10.1%.",      # sign lost, no direction
    "Windsor Terrace-South Slope's rate rose 10.1%.",            # sign contradicted
    "Windsor Terrace-South Slope's rate rose, not fell, 10.1%.",  # both directions
])
def test_negative_change_without_its_sign_is_rejected(ev, ctype, text):
    c = claim(ev, 1, "rate_percent_change", -10.1, "percent", ctype)
    assert kinds(ev, text, [c])


@pytest.mark.parametrize("ctype", ["metric_value", "change"])
def test_negative_change_with_a_decrease_word_is_accepted(ev, ctype):
    c = claim(ev, 1, "rate_percent_change", -10.1, "percent", ctype)
    assert kinds(ev, "Windsor Terrace-South Slope's rate fell 10.1%.", [c]) == []


def test_negative_magnitude_does_not_bind_to_a_non_change_column(ev):
    # A -10.1 change cannot lend its magnitude to some other figure's prose.
    c = claim(ev, 0, "later_per_100k_residents", 1729.4, "per_100k", "rate", year=2024)
    assert "unbound_number" in kinds(ev, "Borough Park fell 10.1% to 1,729.4 in 2024.", [c])


def test_count_rate_confusion_and_unsupported_numbers_stay_rejected(ev):
    c = claim(ev, 0, "later_complaints", 1624, "per_100k", "rate", year=2024)
    assert "invalid_claim" in kinds(ev, "Borough Park's 2024 rate was 1,624.", [c])
    text, claims = model_shaped_answer(ev)
    assert "unbound_number" in kinds(ev, text + " The citywide rate was 3,412.5.", claims)


def test_prompt_names_the_population_unit_and_change_sign():
    s = prompts.ANSWER_SYSTEM
    assert 'a population column takes "residents"' in s
    assert "with its sign: -10.1, not 10.1" in s


# ── fingerprints: rule IDs and structure, never content ──

SECRET = "ZZ-SECRET-MARKER-7731"


def leaky_claims(ev):
    bad = claim(ev, 0, "population", 93905, "folks " + SECRET)
    bad["dimensions"] = {"neighborhood": "Borough Park", "zz_secret_marker": SECRET,
                         "area": "http://203.0.113.9/x"}
    return [bad, claim(ev, 1, "earlier_per_100k_residents", 2264.8, "per_100k", "rate",
                       year=2024),
            claim(ev, 2, "later_complaints", 485, "per_100k", "rate", year=2024)]


def test_fingerprint_holds_structure_only(ev):
    text = (f"{SECRET} Borough Park has 93,905 residents (40.7128, -74.0060); "
            "Windsor Terrace-South Slope had 2,264.8 in 2024 and 9,876.5 at 203.0.113.9.")
    fp = diagnostics.fingerprint(text, ev, leaky_claims(ev), "ok")
    blob = diagnostics.compact(fp)
    forbidden = [SECRET, "Borough Park", "Windsor", "93905", "93,905", "2264.8", "2,264.8",
                 "9876", "40.71", "74.00", "203.0.113.9", "http", "folks", QUESTION[:30],
                 "SELECT", "2023-01-01", "2024-12-31"]
    assert [f for f in forbidden if f in blob] == []
    rules = [c["rule"] for c in fp["claims"]]
    assert rules == ["unit_unknown", "period_wrong_year", "rate_column_not_ratio"]
    assert fp["claims"][0]["dims"] == ["area", "neighborhood", "other"]
    assert fp["claims"][1]["side"] == "earlier" and fp["claims"][1]["col"] == \
        "earlier_per_100k_residents"
    assert {n["number"] for n in fp["numbers"]} <= {"integer", "decimal", "percent", "year"}
    assert all(set(n) == {"problem", "number", "equals"} for n in fp["numbers"])
    assert any(n["equals"] == "cell r1.earlier_per_100k_residents" for n in fp["numbers"])
    assert any(n["equals"] == "none" for n in fp["numbers"])


def test_fingerprint_vocabulary_is_closed(ev):
    fp = diagnostics.fingerprint("x", ev, [{"claim_type": SECRET, "metric": SECRET,
                                            "evidence": {"query_id": SECRET, "row_id": "r0",
                                                         "column": SECRET}}], None)
    assert SECRET not in diagnostics.compact(fp)
    assert fp["contract"] == "not_recorded"
    assert fp["claims"][0]["type"] == "other" and "col" not in fp["claims"][0]


@pytest.mark.parametrize("message, rule", [
    ("year 2023 is outside the evidence period", "period_outside_evidence"),
    ("x is the earlier period's figure (2023-01-01 to 2023-12-31), not 2024",
     "period_wrong_year"),
    ("population is not one period's figure: give it no year or period",
     "period_on_both_period_figure"),
    ("x is a figure of the earlier period, not the later period", "period_other_side_label"),
    ("unknown unit 'folks'", "unit_unknown"),
    ("later_complaints is measured in count, not per_100k", "unit_mismatch"),
    ("later_complaints is not a computed rate or share", "rate_column_not_ratio"),
    ("metric 'rate' is not the referenced column x", "metric_mismatch"),
    ("x is 1729.4, not 1729.9", "value_mismatch"),
    ("neighborhood=A does not match the referenced row (neighborhood=B)",
     "dimension_row_mismatch"),
    ("both sides of the comparison point at the same row", "comparison"),
    ("evidence reference names a row that does not exist (r9)", "ref_unknown_row"),
    ("something new", "other"),
])
def test_rule_ids(message, rule):
    assert diagnostics.rule_id(message) == rule


@pytest.mark.parametrize("raw, stage", [
    ("text", "marker_missing"),
    (f"text\n{prompts.META_MARKER}", "json_missing"),
    (f'text\n{prompts.META_MARKER}\n```json\n{{"claims": []}}\n```', "json_fenced"),
    (f'text\n{prompts.META_MARKER}\n{{"claims": [', "json_malformed"),
    (f'text\n{prompts.META_MARKER}\n{{\n "claims": []\n}}\nThanks!', "json_trailing_text"),
    (f'text\n{prompts.META_MARKER}\n[]', "json_not_object"),
    (f'text\n{prompts.META_MARKER}\n{{"chart": null}}', "claims_missing"),
    (f'text\n{prompts.META_MARKER}\n{{"claims": "[]"}}', "claims_string"),
    (f'text\n{prompts.META_MARKER}\n{{"claims": {{}}}}', "claims_wrong_type"),
    (f'text\n{prompts.META_MARKER}\n{{"claims": [], "chart": null}}', "ok"),
])
def test_contract_stages(raw, stage):
    assert diagnostics.contract_stage(raw) == stage


def test_contract_failures_still_reject():
    for raw in (f'text\n{prompts.META_MARKER}\n```json\n{{"claims": []}}\n```',
                f'text\n{prompts.META_MARKER}\n{{"claims": "[]"}}', "text only"):
        assert agent.parse_contract(raw)[2]


# ── the answer loop: calls, data-only, caching, logs ──


@pytest.fixture
def loop(monkeypatch):
    def setup(diag: bool):
        monkeypatch.setattr(agent, "emit", lambda *a, **k: None)
        monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(
            history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics",
            answer_diagnostics=diag))
        calls: list[str] = []
        replies: list = []

        async def write(_system, user):
            calls.append(user)
            text, claims = replies[len(calls) - 1]
            if diag:
                diagnostics.contract_stage_var.set("ok")
            return text, {"claims": claims, "chart": None}, []

        monkeypatch.setattr(agent, "_write", write)
        return calls, replies
    return setup


@pytest.mark.asyncio
async def test_model_shaped_answer_passes_first_time_and_is_cacheable(loop):
    calls, replies = loop(False)
    st = state_for()
    ev = agent.build_evidence(st)
    replies.append(model_shaped_answer(ev))
    text, _meta, validation = await agent.validated_answer(st, ev)
    assert validation["status"] == "passed" and len(calls) == 1
    turn = {"answer": text}
    assert answer_cache.cacheable("answered", validation, [{"event": "token", "data": text}], turn)


@pytest.mark.asyncio
async def test_one_retry_then_data_only_with_no_third_call(loop):
    calls, replies = loop(False)
    st = state_for()
    ev = agent.build_evidence(st)
    good = model_shaped_answer(ev)
    bad_text, bad_claims = model_shaped_answer(ev)
    bad_claims[3]["dimensions"]["year"] = 2024
    replies.extend([(bad_text, bad_claims), good])
    _t, _m, validation = await agent.validated_answer(st, ev)
    assert validation["status"] == "regenerated" and len(calls) == 2
    calls.clear()
    replies[:] = [(bad_text, bad_claims), (bad_text, bad_claims)]
    text, _m, validation = await agent.validated_answer(st, ev)
    assert validation["status"] == "data_only" and len(calls) == 2
    assert f"Comparison: {Y23} vs. {Y24}." in text
    assert not answer_cache.cacheable("answered", validation,
                                      [{"event": "token", "data": text}], {"answer": text})


@pytest.mark.asyncio
@pytest.mark.parametrize("diag", [False, True])
async def test_logs_carry_kinds_or_fingerprints_never_content(loop, caplog, diag):
    _calls, replies = loop(diag)
    st = state_for()
    ev = agent.build_evidence(st)
    text = f"{SECRET} Borough Park has 93,905 residents; 9,876.5 at 203.0.113.9."
    replies.extend([(text, leaky_claims(ev)), (text, leaky_claims(ev))])
    with caplog.at_level(logging.DEBUG):
        await agent.validated_answer(st, ev)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for f in (SECRET, "Borough Park", "93,905", "93905", "9,876.5", "203.0.113.9", "folks",
              QUESTION[:30]):
        assert f not in logged
    prints = [r.getMessage() for r in caplog.records if "fingerprint" in r.getMessage()]
    assert len(prints) == (2 if diag else 0)
    if diag:
        fp = json.loads(prints[0].split(": ", 1)[1])
        assert fp["contract"] == "ok" and fp["claims"][0]["rule"] == "unit_unknown"


@pytest.mark.asyncio
async def test_a_failing_fingerprint_never_changes_the_answer(loop, caplog, monkeypatch):
    _calls, replies = loop(True)
    def boom(*_a, **_k):
        raise RuntimeError(SECRET)
    monkeypatch.setattr(diagnostics, "fingerprint", boom)
    st = state_for()
    ev = agent.build_evidence(st)
    replies.extend([(SECRET, []), (SECRET, [])])
    with caplog.at_level(logging.DEBUG):
        text, _m, validation = await agent.validated_answer(st, ev)
    assert validation["status"] == "data_only" and SECRET not in text
    assert SECRET not in "\n".join(r.getMessage() for r in caplog.records)
