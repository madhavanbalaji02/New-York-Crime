"""Reuse answers to repeated opening questions, so the example questions on the chat page (and
any question asked again the same day) answer instantly without spending the free AI quota,
and keep working when it has run out.

Only a conversation's FIRST question is cached: a follow-up depends on what came before. A hit
replays the stored stream (status, query, table, chart, answer tokens) and writes the stored
turn into the new conversation's memory, so follow-ups still have their context. Entries are
keyed on the normalised question and today's New York date: the forecasts and the data change
overnight, so nothing is reused across days. Only answered questions are stored.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
_SPACE = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?.!]+$")

TABLE_DDL = """CREATE TABLE IF NOT EXISTS answer_cache (
    key        text PRIMARY KEY,
    question   text NOT NULL,
    events     jsonb NOT NULL,
    turn       jsonb NOT NULL,
    hits       integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now()
)"""


def normalize(question: str) -> str:
    """Case, spacing and closing punctuation don't change the question."""
    return _TRAILING.sub("", _SPACE.sub(" ", question).strip().lower())


def key(question: str, now: datetime | None = None) -> str:
    day = (now or datetime.now(NY)).astimezone(NY).date().isoformat()
    return hashlib.sha256(f"{day}\n{normalize(question)}".encode()).hexdigest()


def cacheable(outcome: str, events: list[dict], turn: dict | None) -> bool:
    return outcome == "answered" and bool(turn) and any(e["event"] == "token" for e in events)


def compact(events: list[dict]) -> list[dict]:
    """Merge runs of answer tokens into one event: the same text, far fewer rows to store."""
    out: list[dict] = []
    for e in events:
        if e["event"] == "token" and out and out[-1]["event"] == "token":
            out[-1] = {"event": "token", "data": out[-1]["data"] + e["data"]}
        else:
            out.append(e)
    return out


async def get(pool, question: str) -> tuple[list[dict], dict] | None:
    async with pool.connection() as conn:
        cur = await conn.execute(
            "UPDATE answer_cache SET hits = hits + 1 WHERE key = %s RETURNING events, turn",
            (key(question),))
        row = await cur.fetchone()
    return (row["events"], row["turn"]) if row else None


async def put(pool, question: str, events: list[dict], turn: dict) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO answer_cache (key, question, events, turn) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (key) DO NOTHING",
            (key(question), question[:500], json.dumps(compact(events), default=str),
             json.dumps(turn, default=str)))


async def prune(pool) -> None:
    async with pool.connection() as conn:
        await conn.execute("DELETE FROM answer_cache WHERE created_at < now() - interval '2 days'")
