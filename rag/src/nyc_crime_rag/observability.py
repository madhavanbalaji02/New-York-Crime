"""Per-turn, per-stage latency and outcome records.

The API sets a fresh TurnMetrics per question; agent nodes record stages into it with
`stage("planner")`. Nothing here stores the question, prompts, coordinates, query parameters
or secrets: only stage names, durations, outcomes and small enumerated facts (route, cache
hit, fallback model, dataset version), so the log line is safe to keep.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field

log = logging.getLogger("nyc_crime_rag.metrics")

STAGES = ("planner", "entity_resolution", "retrieval", "query_compilation", "query_execution",
          "answer_generation", "validation")


@dataclass
class TurnMetrics:
    stages: dict[str, dict] = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    llm_calls: int = 0

    def record(self, name: str, ms: float, outcome: str) -> None:
        prev = self.stages.get(name)
        if prev:  # a stage that ran twice (e.g. a regenerated answer) accumulates
            prev["ms"] = round(prev["ms"] + ms, 1)
            prev["runs"] += 1
            prev["outcome"] = outcome
        else:
            self.stages[name] = {"ms": round(ms, 1), "outcome": outcome, "runs": 1}

    def set(self, **facts) -> None:
        self.facts.update({k: v for k, v in facts.items() if v is not None})

    def as_dict(self) -> dict:
        return {"stages": self.stages, "llm_calls": self.llm_calls, **self.facts}


current: ContextVar[TurnMetrics | None] = ContextVar("turn_metrics", default=None)


def metrics() -> TurnMetrics:
    m = current.get()
    if m is None:  # outside a turn (tests, scripts): a throwaway record
        m = TurnMetrics()
        current.set(m)
    return m


class _Stage:
    def __init__(self) -> None:
        self.outcome = "ok"

    def fail(self, outcome: str = "error") -> None:
        self.outcome = outcome


@contextlib.contextmanager
def stage(name: str):
    s = _Stage()
    t0 = time.perf_counter()
    try:
        yield s
    except Exception:
        s.outcome = "error"
        raise
    finally:
        metrics().record(name, (time.perf_counter() - t0) * 1000, s.outcome)


_QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"\\]|\\.)*\"")
_COORD = re.compile(r"-?\d{1,3}\.\d{4,}")
_URL_QUERY = re.compile(r"(https?://[^\s?]+)\?\S*")


def redact(text: object, limit: int = 300) -> str:
    """An error message made safe to log: quoted literals (which can echo user text, such as
    an address), coordinates and URL query strings are removed."""
    s = _URL_QUERY.sub(r"\1?<redacted>", str(text))
    s = _QUOTED.sub("'<redacted>'", s)
    s = _COORD.sub("<num>", s)
    return s[:limit]


def problem_kinds(problems: list[str]) -> list[str]:
    """Validator findings as categories only (the findings quote the answer text)."""
    kinds = []
    for p in problems:
        kind = ("unbound_number" if p.startswith("numbers not bound") else
                "wrong_row" if p.startswith("figures attached") else
                "invalid_claim" if p.startswith(("claim ", "claims ", "too many claims")) else
                "internal_data" if p.startswith("internal data") else
                "contract" if p.startswith(("the reply", "the claims block")) else
                "truncation_unstated" if p.startswith("the result was truncated") else
                "wrong_area" if p.startswith("mentions ") and "crime types" not in p else
                "wrong_crime_type" if "crime types" in p else "unsupported_claim")
        if kind not in kinds:
            kinds.append(kind)
    return kinds


def log_turn(outcome: str, route: str) -> None:
    """One structured line per question: stage timings and outcomes, nothing sensitive."""
    log.info("turn %s", json.dumps({"outcome": outcome, "route": route,
                                    **metrics().as_dict()}, default=str))
