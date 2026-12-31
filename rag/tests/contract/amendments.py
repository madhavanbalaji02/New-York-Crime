"""Corrections to what a frozen question expects, never to the question. Each says why.

2026-12-31, by_year: "per year since 2021" expected 2021 to 2025. The service has always read
"since 2021" through the latest data, so 2026 to date is a row too. Found in the first run; the
2021 to 2025 figures were right in it.

2026-12-31, exclusions: "every borough but Brooklyn" expected the city less Brooklyn, with the
records that have no borough. It now means the four other boroughs, each known by name. "The city
without Brooklyn" still means every record not in Brooklyn. R6_others ("the other four boroughs, not
Manhattan") expected no figure, because nothing could read it. The question is clear, so it is answered.
"""

_YEAR = {"types": ["Robbery"], "time_start": "2025-01-01", "time_end": "2025-12-31"}
_ALL = ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")


def others(*out: str) -> dict:
    """The boroughs that are left, added together."""
    return {"areas": [("borough", b) for b in _ALL if b not in out], "cuts": [], "mode": "together"}


EXPECTED = {"by_year": {"time_end": "2026-11-27"}, "R6_3": others("Queens"), "R6_others": {**_YEAR, **others("Manhattan")}}


def expected(id_: str, e: dict | None) -> dict | None:
    return {**(e or {}), **EXPECTED[id_]} if id_ in EXPECTED else e
