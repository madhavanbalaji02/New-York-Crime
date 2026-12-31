"""Corrections to what a frozen question expects, never to the question. Each says why.

2026-12-31, by_year: "per year since 2021" expected 2021 to 2025. The service has always read
"since 2021" through the latest data, so 2026 to date is a row too. Found in the first run; the
2021 to 2025 figures were right in it.
"""

EXPECTED = {"by_year": {"time_end": "2026-11-27"}}


def expected(id_: str, e: dict) -> dict:
    return {**e, **EXPECTED.get(id_, {})}
