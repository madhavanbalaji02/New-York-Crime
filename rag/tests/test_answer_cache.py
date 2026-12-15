"""Answer cache rules (offline: no database)."""

from datetime import datetime
from zoneinfo import ZoneInfo

from nyc_crime_rag import answer_cache as ac

NY = ZoneInfo("America/New_York")


def test_normalize_ignores_case_spacing_and_closing_punctuation():
    assert ac.normalize("  How many robberies   in Bed-Stuy in 2024?? ") == \
        "how many robberies in bed-stuy in 2024"
    assert ac.normalize("Crime in 2024") != ac.normalize("Crime in 2025")


def test_key_changes_at_new_york_midnight_not_utc():
    q = "Show the monthly trend of felony assaults in 2025"
    evening = datetime(2026, 12, 15, 23, 30, tzinfo=NY)  # already Dec 16 in UTC
    morning = datetime(2026, 12, 15, 6, 0, tzinfo=NY)
    next_day = datetime(2026, 12, 16, 0, 5, tzinfo=NY)
    assert ac.key(q, evening) == ac.key(q, morning)
    assert ac.key(q, next_day) != ac.key(q, evening)
    assert ac.key(q + "?", morning) == ac.key(q.upper(), morning)


def test_only_answered_turns_with_text_are_cached():
    turn = {"question": "q", "answer": "a"}
    tokens = [{"event": "status", "data": "Looking up"}, {"event": "token", "data": "Hi"}]
    assert ac.cacheable("answered", tokens, turn)
    assert not ac.cacheable("off_topic", tokens, turn)
    assert not ac.cacheable("answered", tokens[:1], turn)  # no answer text streamed
    assert not ac.cacheable("answered", tokens, None)


def test_compact_merges_token_runs_and_keeps_order():
    events = [{"event": "status", "data": "s"}, {"event": "token", "data": "Hel"},
              {"event": "token", "data": "lo"}, {"event": "chart", "data": {}},
              {"event": "token", "data": "!"}]
    assert ac.compact(events) == [{"event": "status", "data": "s"},
                                  {"event": "token", "data": "Hello"},
                                  {"event": "chart", "data": {}},
                                  {"event": "token", "data": "!"}]
