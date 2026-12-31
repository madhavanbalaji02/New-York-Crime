"""Versioned caches: query results, plans and validated answers.

Three kinds of entry in one table (`chat_cache`), each keyed so that a change in the data, the
prompts or the model can never serve a stale answer:

* result  key = hash(SQL, bound parameters, dataset version). Rows of a compiled query, so a
          repeated or re-phrased question that compiles to the same query skips the database.
* plan    key = hash(normalised question, New York date, dataset version, prompt version,
          model). Stores only the semantic plan's hash, never the question text.
* answer  key = hash(plan hash, dataset version, prompt version, model). The replayable stream
          of a turn whose answer PASSED evidence validation. Turns answered with the
          data-only fallback, errors and clarifications are not stored.

Only a conversation's first question is replayed from the answer cache: a follow-up depends on
the conversation. No entry stores the question text or other raw user input; the stored turn
has its question removed and gets the asker's own question on replay. The legacy
`answer_cache` table (keyed by question and day) is no longer written; it is kept (not dropped)
for compatibility and pruned as its rows age out.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from nyc_crime_rag import prompts

NY = ZoneInfo("America/New_York")
_SPACE = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?.!]+$")
TTL = "2 days"

TABLE_DDL = """CREATE TABLE IF NOT EXISTS chat_cache (
    kind       text NOT NULL,
    key        text NOT NULL,
    value      jsonb NOT NULL,
    hits       integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (kind, key)
)"""

# Bump to invalidate every cached plan and answer after a behaviour change outside the prompts.
CACHE_SCHEMA = "14"  # 14: every phrase accounted for by its source words. 10: limits read against the plan. 9: arrested people are arrests; "every borough but X" is the named ones. 8: breakdowns, exclusions and subway shares read by rule. -2: an answer belongs to its question, and is sealed. 7: compiler only; every limit in the words is kept or declined
# The plan hash covers every field except these: free text, and names that are hashed as resolved
# areas instead. A new plan field is therefore part of the key without anyone remembering it.
PLAN_TEXT = frozenset({"standalone_question", "reason", "clarification", "places", "buildings",
                       "cut_places", "refers_to_previous_result"})


def _h(*parts) -> str:
    return hashlib.sha256("\x1f".join(json.dumps(p, sort_keys=True, default=str)
                                      for p in parts).encode()).hexdigest()


def prompt_version() -> str:
    text = f"{CACHE_SCHEMA}{prompts.PLAN_SYSTEM}{prompts.ANSWER_SYSTEM}"
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def normalize(question: str) -> str:
    """Case, spacing and closing punctuation don't change the question."""
    return _TRAILING.sub("", _SPACE.sub(" ", question).strip().lower())


def ny_day(now: datetime | None = None) -> str:
    return (now or datetime.now(NY)).astimezone(NY).date().isoformat()


def plan_hash(plan: dict, places: list[dict]) -> str:
    """The semantic plan without its free text, plus the resolved entities."""
    fields = {k: v for k, v in plan.items() if k not in PLAN_TEXT}
    ents = [((p.get("primary") or {}).get("profile_id"), bool(p.get("cut"))) for p in places]
    points = [(round(p["point"]["lat"], 4), round(p["point"]["lon"], 4))
              for p in places if p.get("point") and "lat" in p["point"]]
    return _h(fields, ents, points)


def plan_key(question: str, dataset_version: str, model: str, now: datetime | None = None) -> str:
    return _h("plan", normalize(question), ny_day(now), dataset_version, prompt_version(), model)


def answer_key(phash: str, dataset_version: str, model: str, question: str = "") -> str:
    """The question is part of the key: two questions with one plan ("more than Queens?", "fewer than
    Queens?") have the same figures and different answers in words."""
    return _h("answer", phash, normalize(question), dataset_version, prompt_version(), model)


def seal(question: str, events: list, turn: dict, last: dict) -> str:
    """A checksum of a stored answer and its question: a row changed or cut short is a miss."""
    return _h("seal", normalize(question), json.loads(json.dumps([events, turn, last], default=str)))


def result_key(sql: str, params: dict, dataset_version: str) -> str:
    return _h("result", sql, params, dataset_version)


def result_ref(columns: list[str], rows: list[dict]) -> str:
    return _h(columns, rows)[:16]


def cacheable(outcome: str, validation: dict | None, events: list[dict],
              turn: dict | None, parts: dict | None = None) -> bool:
    """Only answered turns whose text passed evidence validation (first or second try).

    A quantitative forecast answer is cached only when every part is complete and comes from
    the forecast rows alone: lineage and evaluation read the forecast ledger, which changes
    without a new dataset version, and a part that was unavailable must be asked again."""
    parts = parts or {}
    if any(k in parts for k in ("lineage", "evaluation")) or any(
            v not in ("answered", "unavailable_by_design") for v in parts.values()):
        return False
    return (outcome == "answered" and bool(turn)
            and (validation or {}).get("status") in ("passed", "regenerated", "composed")
            and any(e["event"] == "token" for e in events))


def compact(events: list[dict]) -> list[dict]:
    """Merge runs of answer tokens into one event: the same text, far fewer rows to store."""
    out: list[dict] = []
    for e in events:
        if e["event"] == "token" and out and out[-1]["event"] == "token":
            out[-1] = {"event": "token", "data": out[-1]["data"] + e["data"]}
        else:
            out.append(e)
    return out


def scrub_turn(turn: dict) -> dict:
    """The turn without the asker's words."""
    return {k: v for k, v in turn.items() if k not in ("question", "standalone_question")}


def scrub_last(last: dict) -> dict:
    sem = {k: v for k, v in (last.get("semantic") or {}).items() if k != "standalone_question"}
    # No user wording and no coordinates: a geocoded address keeps only its area entities.
    # The area's own name stands in for the words used, so that a follow-up can build on it.
    places = [{**{k: v for k, v in p.items() if k != "point"}, "mentioned": str((p.get("primary") or {}).get("name") or "")}
              for p in last.get("places", [])]
    return {**last, "semantic": sem, "places": places}


async def _get(pool, kind: str, key: str):
    async with pool.connection() as conn:
        cur = await conn.execute(
            "UPDATE chat_cache SET hits = hits + 1 WHERE kind = %s AND key = %s "
            f"AND created_at > now() - interval '{TTL}' RETURNING value", (kind, key))
        row = await cur.fetchone()
    return row["value"] if row else None


async def _put(pool, kind: str, key: str, value) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO chat_cache (kind, key, value) VALUES (%s, %s, %s) "
            "ON CONFLICT (kind, key) DO UPDATE SET value = EXCLUDED.value, created_at = now()",
            (kind, key, json.dumps(value, default=str)))


# The pool is set by the API at startup; the analysts call through these helpers.
_pool = None


def set_pool(pool) -> None:
    global _pool
    _pool = pool


async def get_result(sql: str, params: dict, dataset_version: str):
    if _pool is None:
        return None
    v = await _get(_pool, "result", result_key(sql, params, dataset_version))
    return (v["columns"], v["rows"], v["truncated"]) if v else None


async def put_result(sql: str, params: dict, dataset_version: str, columns: list[str],
                     rows: list[dict], truncated: bool) -> None:
    if _pool is not None:
        await _put(_pool, "result", result_key(sql, params, dataset_version),
                   {"columns": columns, "rows": rows, "truncated": truncated})


async def get_answer(pool, question: str, dataset_version: str, model: str):
    """(events, turn, last) for a first question answered and validated before, or None."""
    ref = await _get(pool, "plan", plan_key(question, dataset_version, model))
    if not ref:
        return None
    hit = await _get(pool, "answer", answer_key(ref["plan_hash"], dataset_version, model, question))
    if not hit or hit.get("seal") != seal(question, hit["events"], hit["turn"], hit.get("last") or {}):
        return None
    return hit["events"], hit["turn"], hit.get("last") or {}


async def put_answer(pool, question: str, dataset_version: str, model: str, phash: str,
                     events: list[dict], turn: dict, last: dict) -> None:
    value = {"events": compact(events), "turn": scrub_turn(turn), "last": scrub_last(last)}
    await _put(pool, "answer", answer_key(phash, dataset_version, model, question),
               {**value, "seal": seal(question, *value.values())})
    await _put(pool, "plan", plan_key(question, dataset_version, model), {"plan_hash": phash})


async def prune(pool) -> None:
    async with pool.connection() as conn:
        await conn.execute(f"DELETE FROM chat_cache WHERE created_at < now() - interval '{TTL}'")
        # Legacy question-keyed table: nothing writes to it any more; its rows age out.
        cur = await conn.execute("SELECT to_regclass('answer_cache') IS NOT NULL AS present")
        row = await cur.fetchone()
        if row and row["present"]:
            await conn.execute(
                "DELETE FROM answer_cache WHERE created_at < now() - interval '2 days'")
