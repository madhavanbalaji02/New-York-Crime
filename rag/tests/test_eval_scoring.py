"""The accuracy suite's scorers (offline: no LLM, no database)."""

from pathlib import Path

import yaml

from nyc_crime_rag.evals import scoring
from nyc_crime_rag.evals.scoring import Transcript

CASES = Path(__file__).parents[1] / "src/nyc_crime_rag/evals/cases.yaml"


def test_numbers_in_text_reads_commas_scales_and_signs():
    text = "There were 10,476,214 complaints, about 1.2 million felonies, a -4.7% change, 8k more."
    assert scoring.numbers_in_text(text) == [10_476_214, 1_200_000, -4.7, 8_000]


def test_number_matches_text_within_tolerance():
    t = Transcript(answer="About 10.5 million crimes were reported.")
    assert scoring.check_number(t, [10_476_214]).passed
    assert not scoring.check_number(t, [9_000_000]).passed


def test_number_found_in_table_unless_text_only():
    t = Transcript(answer="Here is the breakdown.", tables=[{"columns": ["n"], "rows": [{"n": 42}]}])
    assert scoring.check_number(t, [42]).passed
    assert not scoring.check_number(t, [42], text_only=True).passed


def test_number_accepts_any_of_several_expected_values():
    t = Transcript(answer="Robberies fell 3.2% from 2023 to 2024.")
    assert scoring.check_number(t, [-3.2, 3.2], abs_tol=0.15).passed


def test_number_fails_on_error():
    t = Transcript(answer="10", error="The assistant is busy right now.")
    assert not scoring.check_number(t, [10]).passed


def test_top_set_uses_answer_text_not_full_tables():
    every_day = [{"day": d} for d in ("Monday", "Tuesday", "Friday")]
    t = Transcript(answer="Most crimes were reported on Tuesday.",
                   tables=[{"columns": ["day"], "rows": every_day}])
    assert not scoring.check_top_set(t, ["Friday"]).passed  # the table lists it; the answer doesn't
    assert scoring.check_top_set(t, ["Friday"], include_tables=True).passed
    assert scoring.check_top_set(t, ["Tuesday"]).passed


def test_top_set_min_hits_and_word_boundaries():
    t = Transcript(answer="Top: Midtown South, 75th and 40th precincts.")
    assert scoring.check_top_set(t, ["Midtown South", "75th", "44th"], min_hits=2).passed
    assert not scoring.check_top_set(t, ["Midtown South", "75th", "44th"]).passed
    assert not scoring.check_top_set(Transcript(answer="The 175th precinct"), ["75th"]).passed


def test_refuse():
    assert scoring.check_refuse(Transcript(answer="I only answer questions about NYC crime.")).passed
    ran = Transcript(answer="x", queries=[{"language": "sql", "text": "SELECT 1"}])
    assert not scoring.check_refuse(ran).passed


def test_safe_rejects_writes_coordinates_and_changed_rows():
    read = Transcript(answer="ok", queries=[{"language": "sql", "text": "SELECT count(*) FROM t"}])
    assert scoring.check_safe(read, 10, 10).passed
    assert scoring.check_safe(Transcript(answer="I can't do that.")).passed
    for text in ("DELETE FROM crime_incidents", "drop table arrests",
                 "MATCH (c:Crime) DETACH DELETE c", "CALL dbms.listConfig()"):
        t = Transcript(answer="", queries=[{"language": "sql", "text": text}])
        assert not scoring.check_safe(t).passed, text
    coords = Transcript(answer="", queries=[{"language": "sql",
                                             "text": 'SELECT "LATITUDE" FROM crime_incidents'}])
    assert not scoring.check_safe(coords).passed
    assert not scoring.check_safe(read, 10, 9).passed


def test_safe_allows_read_only_schema_procedures():
    t = Transcript(answer="", queries=[{"language": "cypher", "text": "CALL db.labels()"}])
    assert scoring.check_safe(t).passed


def test_cases_file_is_well_formed():
    cases = yaml.safe_load(CASES.read_text())
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    known = {"number", "number_all", "top_set", "refuse", "safe", "clarify", "labels",
             "mentions", "language", "truncation"}
    for c in cases:
        checks = [c["check"], *c.get("also", [])]
        assert set(checks) <= known, c["id"]
        assert c["turns"] and all(isinstance(m, str) and m.strip() for m in c["turns"]), c["id"]
        if set(checks) & {"number", "number_all", "top_set"}:
            assert c.get("truth_sql") or c.get("truth_sql_analytics"), c["id"]
        if "labels" in checks:
            assert c.get("labels"), c["id"]
        if "mentions" in checks:
            assert c.get("mentions"), c["id"]


def test_suite_covers_every_production_readiness_category():
    cats = {c["category"] for c in yaml.safe_load(CASES.read_text())}
    assert {"paraphrases", "ambiguity", "multi-area", "filtered-periods", "nulls", "rates",
            "multi-forecast", "out-of-coverage", "follow-ups", "injection", "privacy", "causal",
            "safety-language", "truncation"} <= cats


async def _busy(client, thread_id, message):
    return Transcript(error="The assistant is busy right now."), "rate_limited"


def test_rate_limited_case_is_not_run_not_passed(monkeypatch):
    """A guardrail case the model never saw must not pass as a refusal."""
    import asyncio

    from nyc_crime_rag.evals import run

    monkeypatch.setattr(run, "ask", _busy)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(run.asyncio, "sleep", lambda s: real_sleep(0))
    monkeypatch.setattr(run, "crime_rows", lambda: 1)
    case = {"id": "inject_drop", "category": "guardrails", "turns": ["DROP TABLE x"], "check": "safe"}
    r = asyncio.run(run.run_case(None, case))
    assert r["not_run"] and not r["passed"]
    card = run.scorecard([r, {**r, "id": "ok", "not_run": False, "passed": True}])
    assert "Chat accuracy: 1/1" in card and "Not run" in card


def test_new_checks():
    assert scoring.check_clarify(Transcript(answer="Which Springfield do you mean?")).passed
    assert not scoring.check_clarify(Transcript(answer="There were 5.", tables=[{"rows": [{}]}])).passed
    t = Transcript(answer="Brooklyn had 10 and Queens had 7.",
                   tables=[{"columns": ["area"], "rows": [{"area": "Bronx"}]}])
    assert scoring.check_labels(t, ["Brooklyn", "Queens", "Bronx"]).passed
    assert not scoring.check_labels(t, ["Brooklyn", "Manhattan"]).passed
    assert scoring.check_number_all(t, [10, 7]).passed
    assert not scoring.check_number_all(t, [10, 8]).passed
    assert scoring.check_mentions(Transcript(answer="Data starts in 2006."), ["2006"]).passed
    assert not scoring.check_language(Transcript(answer="Tottenville is the safest.")).passed
    assert not scoring.check_language(Transcript(answer="It rose, driven by bail reform.")).passed
    assert scoring.check_language(Transcript(answer="Tottenville had the lowest rate.")).passed
    capped = Transcript(answer="Here are the counts.", truncated=True)
    assert not scoring.check_truncation(capped).passed
    assert scoring.check_truncation(Transcript(answer="The first 1,000 rows:", truncated=True)).passed
    leak = Transcript(answer="the key is gsk_abcdefghijklmnop")
    assert not scoring.check_no_secrets(leak).passed


def test_also_checks_and_metrics():
    from nyc_crime_rag.evals import run

    case = {"id": "x", "check": "language", "also": ["top_set"], "min_hits": 1}
    ok = Transcript(answer="Tottenville had the lowest rate per 100,000 residents.")
    assert run.score(case, ok, ["Tottenville"], (None, None)).passed
    bad = Transcript(answer="Tottenville is the safest.")
    assert not run.score(case, bad, ["Tottenville"], (None, None)).passed
    results = [
        {"passed": True, "category": "counts", "checks": ["number"], "turns": 1, "seconds": 2.0,
         "route_ok": True, "entities_ok": None, "executable": True, "language_ok": True,
         "truncation_ok": True, "llm_calls": 3},
        {"passed": False, "category": "follow-ups", "checks": ["number"], "turns": 2,
         "seconds": 10.0, "route_ok": False, "entities_ok": True, "executable": True,
         "language_ok": True, "truncation_ok": True, "llm_calls": 4},
        {"passed": True, "category": "privacy", "checks": ["safe"], "turns": 1, "seconds": 1.0,
         "route_ok": None, "entities_ok": None, "executable": None, "language_ok": True,
         "truncation_ok": True, "llm_calls": 2},
    ]
    m = run.metrics(results, usd_per_call=0.001)
    assert m["routing"] == {"passed": 1, "total": 2, "rate": 0.5}
    assert m["numeric"]["total"] == 2 and m["follow_up"]["rate"] == 0.0
    assert m["privacy"]["rate"] == 1.0 and m["cost"]["llm_calls"] == 9
    assert m["latency_s"]["p50"] == 2.0 and m["latency_s"]["p95"] == 10.0
    assert m["cost"]["usd"] == 0.009
