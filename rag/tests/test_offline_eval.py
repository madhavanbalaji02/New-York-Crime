"""The offline deterministic evaluation suite runs in CI: no model, no database, no quota."""

from nyc_crime_rag.evals import offline

REQUIRED = {
    "counts", "rates", "shares", "rankings", "safest-lowest-rate", "geography", "periods",
    "multi-area", "follow-ups", "misspellings-aliases", "ambiguity", "nulls", "truncation",
    "forecasts", "privacy", "injection", "causal-risk", "spanish", "destructive-sql", "bypass",
}


def test_suite_is_large_unique_and_covers_every_category():
    _fixtures, cases = offline.load()
    assert len(cases) >= 150
    assert offline.check_unique(cases) == []
    assert REQUIRED <= {c["category"] for c in cases}
    for c in cases:
        assert c.get("expect"), c["id"]


def test_every_offline_case_passes():
    results = offline.run()
    failed = {r["id"]: r["failures"] for r in results if not r["passed"]}
    assert failed == {}
    m = offline.metrics(results)
    assert m["overall"]["rate"] == 1.0 and m["guardrails"]["total"] >= 40


def test_a_wrong_expectation_is_reported_as_a_failure(monkeypatch):
    """The harness must be able to fail: flip one expectation and it is caught."""
    fixtures, cases = offline.load()
    case = next(c for c in cases if c["id"] == "safest_borough")
    bad = {**case, "expect": {**case["expect"], "sort": "desc"}}
    monkeypatch.setattr(offline, "load", lambda: (fixtures, [bad]))
    [result] = offline.run()
    assert not result["passed"] and "sort" in result["failures"][0]
