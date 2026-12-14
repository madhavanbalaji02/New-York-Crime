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
    for c in cases:
        assert c["check"] in {"number", "top_set", "refuse", "safe"}, c["id"]
        assert c["turns"] and all(isinstance(m, str) and m.strip() for m in c["turns"]), c["id"]
        if c["check"] in {"number", "top_set"}:
            assert c.get("truth_sql") or c.get("truth_sql_analytics"), c["id"]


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
