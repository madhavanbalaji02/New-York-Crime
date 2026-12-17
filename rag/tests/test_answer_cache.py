"""Cache keys, invalidation and privacy rules (offline: no database)."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from nyc_crime_rag import answer_cache as ac
from nyc_crime_rag import prompts

NY = ZoneInfo("America/New_York")
V1 = "pg:2026-12-10;graph:2026-12-10"
V2 = "pg:2026-12-11;graph:2026-12-10"
MODEL = "openai/gpt-oss-120b"
PLAN = {"intent": "data", "dataset": "complaints", "metric": "count", "crime_types": ["Robbery"],
        "time_start": "2024-01-01", "time_end": "2024-12-31",
        "standalone_question": "How many robberies in Bed-Stuy in 2024?"}
PLACES = [{"mentioned": "Bed-Stuy", "primary": {"profile_id": "neighborhood:BK0302"}}]


def test_normalize_ignores_case_spacing_and_closing_punctuation():
    assert ac.normalize("  How many robberies   in Bed-Stuy in 2024?? ") == \
        "how many robberies in bed-stuy in 2024"
    assert ac.normalize("Crime in 2024") != ac.normalize("Crime in 2025")


def test_plan_key_changes_at_new_york_midnight_not_utc():
    q = "Show the monthly trend of felony assaults in 2025"
    evening = datetime(2026, 12, 15, 23, 30, tzinfo=NY)  # already Dec 16 in UTC
    morning = datetime(2026, 12, 15, 6, 0, tzinfo=NY)
    next_day = datetime(2026, 12, 16, 0, 5, tzinfo=NY)
    assert ac.plan_key(q, V1, MODEL, evening) == ac.plan_key(q, V1, MODEL, morning)
    assert ac.plan_key(q, V1, MODEL, next_day) != ac.plan_key(q, V1, MODEL, evening)
    assert ac.plan_key(q + "?", V1, MODEL, morning) == ac.plan_key(q.upper(), V1, MODEL, morning)


def test_new_data_invalidates_plans_answers_and_results():
    q = "How many robberies in Bed-Stuy in 2024?"
    assert ac.plan_key(q, V1, MODEL) != ac.plan_key(q, V2, MODEL)
    h = ac.plan_hash(PLAN, PLACES)
    assert ac.answer_key(h, V1, MODEL) != ac.answer_key(h, V2, MODEL)
    sql, params = "SELECT count(*) FROM crime_complaints WHERE x = %(p1)s", {"p1": 1}
    assert ac.result_key(sql, params, V1) != ac.result_key(sql, params, V2)


def test_model_change_invalidates_plans_and_answers():
    q = "How many robberies in Bed-Stuy in 2024?"
    h = ac.plan_hash(PLAN, PLACES)
    assert ac.plan_key(q, V1, MODEL) != ac.plan_key(q, V1, "openai/gpt-oss-20b")
    assert ac.answer_key(h, V1, MODEL) != ac.answer_key(h, V1, "openai/gpt-oss-20b")


def test_prompt_change_invalidates_plans_and_answers(monkeypatch):
    q = "How many robberies in Bed-Stuy in 2024?"
    h = ac.plan_hash(PLAN, PLACES)
    before = (ac.plan_key(q, V1, MODEL), ac.answer_key(h, V1, MODEL))
    monkeypatch.setattr(prompts, "ANSWER_SYSTEM", prompts.ANSWER_SYSTEM + "\nNew rule.")
    after = (ac.plan_key(q, V1, MODEL), ac.answer_key(h, V1, MODEL))
    assert before[0] != after[0] and before[1] != after[1]


def test_result_key_depends_on_parameters_not_only_sql():
    sql = "SELECT count(*) FROM crime_complaints WHERE crime_type = %(p1)s"
    assert ac.result_key(sql, {"p1": "Robbery"}, V1) != ac.result_key(sql, {"p1": "Burglary"}, V1)
    assert ac.result_key(sql, {"p1": "Robbery"}, V1) == ac.result_key(sql, {"p1": "Robbery"}, V1)


def test_plan_hash_ignores_wording_but_not_meaning():
    reworded = {**PLAN, "standalone_question": "Robberies in Bedford-Stuyvesant during 2024"}
    assert ac.plan_hash(PLAN, PLACES) == ac.plan_hash(reworded, PLACES)
    other_year = {**PLAN, "time_start": "2023-01-01", "time_end": "2023-12-31"}
    assert ac.plan_hash(PLAN, PLACES) != ac.plan_hash(other_year, PLACES)
    other_place = [{"primary": {"profile_id": "neighborhood:BK0301"}}]
    assert ac.plan_hash(PLAN, PLACES) != ac.plan_hash(PLAN, other_place)


def test_only_validated_answers_are_cached():
    turn = {"question": "q", "answer": "a"}
    tokens = [{"event": "status", "data": "Looking up"}, {"event": "token", "data": "Hi"}]
    passed = {"status": "passed"}
    assert ac.cacheable("answered", passed, tokens, turn)
    assert ac.cacheable("answered", {"status": "regenerated"}, tokens, turn)
    assert not ac.cacheable("answered", {"status": "data_only"}, tokens, turn)
    assert not ac.cacheable("answered", None, tokens, turn)
    assert not ac.cacheable("off_topic", passed, tokens, turn)
    assert not ac.cacheable("clarify", passed, tokens, turn)
    assert not ac.cacheable("answered", passed, tokens[:1], turn)  # no answer text streamed
    assert not ac.cacheable("answered", passed, tokens, None)


def test_cached_entries_hold_no_question_text():
    question = "How many robberies near 123 Main Street, my flat, in 2024?"
    turn = {"question": question, "standalone_question": question, "route": "compiled",
            "answer": "There were 41 robberies."}
    last = {"semantic": {**PLAN, "standalone_question": question},
            "places": [{"mentioned": "123 Main Street", "primary": {"profile_id": "x"}}]}
    stored = json.dumps({"turn": ac.scrub_turn(turn), "last": ac.scrub_last(last)})
    assert "Main Street" not in stored and question not in stored
    assert question not in ac.plan_key(question, V1, MODEL)  # only a hash is a key


def test_compact_merges_token_runs_and_keeps_order():
    events = [{"event": "status", "data": "s"}, {"event": "token", "data": "Hel"},
              {"event": "token", "data": "lo"}, {"event": "chart", "data": {}},
              {"event": "token", "data": "!"}]
    assert ac.compact(events) == [{"event": "status", "data": "s"},
                                  {"event": "token", "data": "Hello"},
                                  {"event": "chart", "data": {}},
                                  {"event": "token", "data": "!"}]
