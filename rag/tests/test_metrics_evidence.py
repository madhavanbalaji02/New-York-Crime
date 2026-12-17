"""Metric-aware summaries and the evidence validator (confirmed bugs + guards)."""

import pytest

from nyc_crime_rag.claims import query_id
from nyc_crime_rag.evidence import Evidence, data_only_answer, data_only_claims, validate
from nyc_crime_rag.metrics import (
    ColumnSemantics,
    ResultSemantics,
    infer_kind,
    percent_change,
    summarize,
)

# ── summaries ──


def test_june_to_august_average_is_20_not_5():
    """Bug: a filtered June-August result was averaged over 12 months (missing = 0) -> 5."""
    rows = [{"month": 6, "robberies": 18}, {"month": 7, "robberies": 20},
            {"month": 8, "robberies": 22}]
    s = summarize(["month", "robberies"], rows)
    assert s["robberies"]["average"] == 20
    assert s["robberies"]["total"] == 60
    assert s["robberies"]["min"] == 18  # never a fabricated zero month
    # The other months are reported as missing, explicitly not as zero.
    assert s["missing_months"] == [1, 2, 3, 4, 5, 9, 10, 11, 12]
    assert "not the same as zero" in s["missing_months_note"]


def test_complete_domain_zeros_are_real_rows():
    rows = [{"month": m, "n": 0 if m == 7 else 5} for m in (6, 7, 8)]
    sem = ResultSemantics({"n": ColumnSemantics("n", "additive")}, complete_domain="month")
    s = summarize(["month", "n"], rows, sem)
    assert "missing_months" not in s and s["n"]["min"] == 0 and s["n"]["average"] == pytest.approx(3.33)


def test_rates_are_never_summed():
    rows = [{"borough": "Bronx", "per_100k_residents": 5000.0},
            {"borough": "Queens", "per_100k_residents": 2500.0}]
    s = summarize(["borough", "per_100k_residents"], rows)
    e = s["per_100k_residents"]
    assert e["kind"] == "ratio" and "total" not in e and "average" not in e
    assert e["max_at"] == "Bronx"


def test_overall_rate_is_recomputed_from_numerator_and_denominator():
    rows = [{"area": "A", "complaints": 100, "population": 1000, "rate": 10000.0},
            {"area": "B", "complaints": 300, "population": 1000, "rate": 30000.0}]
    sem = ResultSemantics({
        "complaints": ColumnSemantics("complaints", "additive"),
        "population": ColumnSemantics("population", "non_additive"),
        "rate": ColumnSemantics("rate", "ratio", "complaints", "population", 100000.0)})
    s = summarize(["area", "complaints", "population", "rate"], rows, sem)
    assert s["rate"]["overall"] == 20000.0 and "total" not in s["rate"]
    assert "total" not in s["population"]  # populations of overlapping areas don't add up


def test_shares_and_percentages_are_never_summed():
    rows = [{"age_group": "18-24", "share_pct": 30.0}, {"age_group": "25-44", "share_pct": 45.0}]
    s = summarize(["age_group", "share_pct"], rows)
    assert "total" not in s["share_pct"] and s["share_pct"]["kind"] == "ratio"


def test_forecast_interval_bounds_are_never_summed_or_averaged():
    rows = [{"date": "2026-12-09", "predicted": 10.0, "low": 6.0, "high": 15.0},
            {"date": "2026-12-10", "predicted": 12.0, "low": 7.0, "high": 18.0}]
    s = summarize(["date", "predicted", "low", "high"], rows)
    for bound in ("low", "high"):
        assert "total" not in s[bound] and "average" not in s[bound]
    assert s["predicted"]["total"] == 22.0


def test_percent_change_is_not_additive():
    assert infer_kind("percent_change") == "non_additive"
    assert percent_change(100, 90) == -10.0
    assert percent_change(0, 5) is None and percent_change(None, 5) is None


def test_unknown_numeric_columns_get_no_total():
    s = summarize(["area", "mystery"], [{"area": "a", "mystery": 1}, {"area": "b", "mystery": 2}])
    assert "total" not in s["mystery"]


def test_truncation_is_reported():
    rows = [{"area": f"a{i}", "complaints": i} for i in range(5)]
    s = summarize(["area", "complaints"], rows, truncated=True)
    assert s["truncated"] is True and s["complete"] is False
    assert "not the complete result" in s["note"]
    assert summarize(["area", "complaints"], rows)["complete"] is True


def test_nulls_are_counted_not_zeroed():
    rows = [{"year": 2024, "people_shot": 900}, {"year": 2025, "people_shot": None}]
    s = summarize(["year", "people_shot"], rows)
    assert s["people_shot"]["null_rows"] == 1 and s["people_shot"]["min"] == 900


def test_empty_result_has_no_summary():
    assert summarize(["n"], []) == {}


# ── validator ──


def _ev(**kw) -> Evidence:
    rows = [{"borough": "Brooklyn", "robberies": 4321}]
    base = {"question": "How many robberies in Brooklyn in 2024?", "intent": "data",
                "dataset": "complaints", "data_version": "pg:2026-11-27;graph:2026-11-27",
                "entities": ["borough Brooklyn"], "period": "2024-01-01 to 2024-12-31",
                "columns": ["borough", "robberies"], "rows": rows, "row_count": 1,
                "summary": summarize(["borough", "robberies"], rows), "crime_types": ["Robbery"],
                "semantics": {"columns": {"borough": {"kind": "dimension"},
                                       "robberies": {"kind": "additive"}}}}
    return Evidence(**(base | kw))


def _claim(ev: Evidence, value, column="robberies", row="r0", **kw) -> dict:
    return {"claim_type": "metric_value", "metric": column, "value": value,
            "unit": kw.pop("unit", "robberies"), "dimensions": kw.pop("dimensions", {}),
            "evidence": {"query_id": query_id(ev.query, ev.params), "row_id": row,
                         "column": column}, **kw}


def _summary_claim(column: str, stat: str, value) -> dict:
    return {"claim_type": "metric_value", "metric": column, "value": value, "unit": "count",
            "evidence": {"query_id": "summary", "row_id": column, "column": stat}}


def test_traceable_answer_passes():
    ev = _ev()
    claims = [_claim(ev, 4321, dimensions={"borough": "Brooklyn", "year": 2024})]
    assert validate("There were 4,321 reported robberies in Brooklyn in 2024.", ev, claims) == []


def test_a_result_figure_without_a_claim_is_rejected():
    problems = validate("There were 4,321 reported robberies in Brooklyn in 2024.", _ev())
    assert any("not bound to a validated claim" in p for p in problems)


def test_rounded_numbers_pass_only_at_the_precision_written():
    ev = _ev()
    claims = [_claim(ev, 4321)]
    assert validate("About 4.3 thousand robberies were reported in Brooklyn in 2024.", ev,
                    claims) == []
    assert validate("There were 4,400 robberies in Brooklyn in 2024.", ev, claims)


def test_invented_numbers_are_rejected():
    ev = _ev()
    problems = validate("There were 5,000 robberies in Brooklyn, up 12% from 2023.", ev,
                        [_claim(ev, 4321)])
    assert any("not bound" in p for p in problems)


def test_model_arithmetic_is_rejected():
    rows = [{"month": 6, "n": 18}, {"month": 7, "n": 20}, {"month": 8, "n": 22}]
    ev = _ev(columns=["month", "n"], rows=rows, row_count=3,
             summary=summarize(["month", "n"], rows))
    claims = [_summary_claim("n", "average", 20), _summary_claim("n", "total", 60)]
    assert validate("June to August averaged 20 a month, 60 in total.", ev, claims) == []
    # 5 (the old wrong average) and 47 (a made-up sum) are not in the evidence.
    assert validate("That is an average of 5 per month and 47 in total.", ev, claims)
    bad = [_summary_claim("n", "total", 47)]
    assert any("claim 1" in p for p in validate("47 in total.", ev, bad))


@pytest.mark.parametrize("text", [
    "Brooklyn is the safest borough.",
    "Brooklyn is safe at night.",
    "The most dangerous part of Brooklyn had 4,321 robberies.",
    "Your risk of being robbed in Brooklyn is low.",
    "The probability of being a victim in Brooklyn is low.",
    "Robberies rose because of the bail reform.",
])
def test_unsupported_claims_are_rejected(text):
    assert validate(text, _ev())


def test_wrong_area_and_crime_type_are_rejected():
    assert any("Queens" in p for p in validate("Queens had 4,321 robberies in 2024.", _ev()))
    assert any("crime types" in p for p in
               validate("Brooklyn had 4,321 burglaries in 2024.", _ev()))


def test_wrong_period_is_rejected():
    ev = _ev()
    assert validate("Brooklyn had 4,321 robberies in 2019.", ev, [_claim(ev, 4321)])


def test_data_only_answer_is_built_from_the_packet_and_passes_validation():
    ev = _ev(truncated=True)
    text = data_only_answer(ev)
    assert "4,321" in text and "capped" in text and "Brooklyn" in text
    assert validate(text, ev, data_only_claims(ev)) == []
