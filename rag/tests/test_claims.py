"""Typed claim provenance: each claim is checked against one query, row and column."""

import pytest

from nyc_crime_rag.agent import parse_contract
from nyc_crime_rag.claims import MAX_CLAIMS, Table, check_claims, query_id
from nyc_crime_rag.evidence import Evidence, data_only_answer, data_only_claims, validate
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics, summarize

DV = "pg:2026-11-27;graph:2026-11-27; data through 2026-11-27"


def ev_of(columns, rows, sem: dict[str, ColumnSemantics], *, query="SELECT x", params=None,
          period="2024-01-01 to 2025-12-31", entities=("borough Brooklyn", "borough Queens"),
          truncated=False, dataset="complaints", crime_types=()) -> Evidence:
    rs = ResultSemantics(sem)
    return Evidence(question="q", intent="data", dataset=dataset, data_version=DV,
                    entities=list(entities), period=period, query=query, params=params or {},
                    columns=columns, rows=rows, row_count=len(rows), truncated=truncated,
                    semantics=rs.as_dict(), summary=summarize(columns, rows, rs, truncated),
                    crime_types=list(crime_types))


def ref(ev: Evidence, row: str, column: str) -> dict:
    return {"query_id": query_id(ev.query, ev.params), "row_id": row, "column": column}


def mv(ev, row, column, value, unit, dims=None, **kw) -> dict:
    return {"claim_type": "metric_value", "metric": column, "value": value, "unit": unit,
            "dimensions": dims or {}, "evidence": ref(ev, row, column), **kw}


def problems(ev, claims):
    return check_claims(Table.from_evidence(ev), claims)[1]


# ── fixtures ──

D, A = "dimension", "additive"

TWO_BOROUGHS = ev_of(
    ["borough", "complaints"],
    [{"borough": "Brooklyn", "complaints": 1245}, {"borough": "Queens", "complaints": 1245},
     {"borough": "Bronx", "complaints": 990}],
    {"borough": ColumnSemantics("borough", D), "complaints": ColumnSemantics("complaints", A)},
    entities=("borough Brooklyn", "borough Queens", "borough Bronx"))

RATES = ev_of(
    ["borough", "year", "complaints", "population", "per_100k_residents"],
    [{"borough": "Brooklyn", "year": 2024, "complaints": 13250, "population": 2590516,
      "per_100k_residents": 511.48},
     {"borough": "Brooklyn", "year": 2025, "complaints": 12900, "population": 2590516,
      "per_100k_residents": 497.97}],
    {"borough": ColumnSemantics("borough", D), "year": ColumnSemantics("year", D),
     "complaints": ColumnSemantics("complaints", A),
     "population": ColumnSemantics("population", "non_additive"),
     "per_100k_residents": ColumnSemantics("per_100k_residents", "ratio", "complaints",
                                           "population", 100000.0)},
    entities=("borough Brooklyn",))

TOP = ev_of(  # a top-3 list, highest rate first (the query LIMITs)
    ["neighborhood", "per_100k_residents"],
    [{"neighborhood": "Midtown-Times Square", "per_100k_residents": 9100.5},
     {"neighborhood": "SoHo-Little Italy-Hudson Square", "per_100k_residents": 4400.2},
     {"neighborhood": "Financial District-Battery Park City", "per_100k_residents": 4400.2}],
    {"neighborhood": ColumnSemantics("neighborhood", D),
     "per_100k_residents": ColumnSemantics("per_100k_residents", "ratio", None, None, 1e5)},
    query="SELECT ... ORDER BY per_100k_residents DESC LIMIT %(p0)s", entities=())

SHARES = ev_of(
    ["crime_type", "complaints", "share_pct"],
    [{"crime_type": "Robbery", "complaints": 12, "share_pct": 12.5},
     {"crime_type": "Burglary", "complaints": 84, "share_pct": 87.5}],
    {"crime_type": ColumnSemantics("crime_type", D),
     "complaints": ColumnSemantics("complaints", A),
     "share_pct": ColumnSemantics("share_pct", "ratio", None, None, 100.0)})

FORECAST = ev_of(
    ["area", "date", "predicted", "low", "high"],
    [{"area": "Brooklyn", "date": "2026-11-28", "predicted": 310.4, "low": 270.0, "high": 352.0},
     {"area": "Queens", "date": "2026-11-28", "predicted": 250.0, "low": 210.0, "high": 290.0}],
    {"area": ColumnSemantics("area", D), "date": ColumnSemantics("date", D),
     "predicted": ColumnSemantics("predicted", A),
     "low": ColumnSemantics("low", "non_additive"), "high": ColumnSemantics("high", "non_additive")},
    dataset="forecast", period="2026-11-28 to 2026-11-28")

NULLS = ev_of(
    ["year", "victims"], [{"year": 2024, "victims": 900}, {"year": 2025, "victims": None}],
    {"year": ColumnSemantics("year", D), "victims": ColumnSemantics("victims", A)},
    entities=())


# ── the same number in several rows / the right value on the wrong row ──


def test_same_number_in_two_rows_binds_to_the_row_it_names():
    good = mv(TWO_BOROUGHS, "r1", "complaints", 1245, "complaints", {"borough": "Queens"})
    assert problems(TWO_BOROUGHS, [good]) == []
    # Same value, but the claimed borough is not the referenced row's.
    bad = mv(TWO_BOROUGHS, "r0", "complaints", 1245, "complaints", {"borough": "Queens"})
    assert "does not match the referenced row" in problems(TWO_BOROUGHS, [bad])[0]


def test_text_cannot_move_a_validated_figure_to_another_row():
    claim = mv(TWO_BOROUGHS, "r1", "complaints", 1245, "complaints", {"borough": "Queens"})
    assert validate("Queens had 1,245 reported complaints.", TWO_BOROUGHS, [claim]) == []
    found = validate("The Bronx had 1,245 reported complaints.", TWO_BOROUGHS, [claim])
    assert any("wrong row" in p for p in found)


def test_right_value_wrong_borough_is_rejected():
    claim = mv(TWO_BOROUGHS, "r2", "complaints", 990, "complaints", {"borough": "Brooklyn"})
    assert problems(TWO_BOROUGHS, [claim])


def test_borough_outside_the_question_is_rejected_for_a_context_dimension():
    ev = ev_of(["complaints"], [{"complaints": 5}], {"complaints": ColumnSemantics("complaints", A)},
               entities=("borough Brooklyn",))
    assert problems(ev, [mv(ev, "r0", "complaints", 5, "complaints", {"borough": "Brooklyn"})]) == []
    assert problems(ev, [mv(ev, "r0", "complaints", 5, "complaints", {"borough": "Queens"})])


# ── rates ──


def test_right_rate_on_the_wrong_year_is_rejected():
    claim = mv(RATES, "r0", "per_100k_residents", 511.48, "per_100k", {"year": 2025},
               claim_type="rate")
    assert "year" in problems(RATES, [claim])[0]
    claim2 = mv(RATES, "r1", "per_100k_residents", 511.48, "per_100k", {"year": 2025},
                claim_type="rate")
    assert "not 511.48" in problems(RATES, [claim2])[0]


def test_rounded_rates_pass_at_the_precision_written_only():
    for value in (511.48, 511.5, 511, "511.5"):
        c = mv(RATES, "r0", "per_100k_residents", value, "per_100k", {"year": 2024},
               claim_type="rate")
        assert problems(RATES, [c]) == [], value
    for value in (510, 511.4, "about 511"):
        c = mv(RATES, "r0", "per_100k_residents", value, "per_100k", claim_type="rate")
        assert problems(RATES, [c]), value
    c = mv(RATES, "r0", "per_100k_residents", 511.5, "per_100k", claim_type="rate")
    assert validate("Brooklyn had 511.5 reported complaints per 100,000 residents in 2024.",
                    RATES, [c]) == []
    # A figure more precise than its claim is not supported by it.
    assert validate("Brooklyn had 511.53 per 100,000 residents in 2024.", RATES, [c])


def test_rate_binds_to_its_numerator_and_denominator():
    c = mv(RATES, "r0", "per_100k_residents", 511.48, "per_100k", claim_type="rate",
           numerator=ref(RATES, "r0", "complaints"), denominator=ref(RATES, "r0", "population"))
    assert problems(RATES, [c]) == []
    other_row = dict(c, denominator=ref(RATES, "r1", "population"))
    assert "its own row" in problems(RATES, [other_row])[0]
    swapped = dict(c, numerator=ref(RATES, "r0", "population"),
                   denominator=ref(RATES, "r0", "complaints"))
    assert problems(RATES, [swapped])


def test_a_count_is_not_a_rate():
    c = mv(RATES, "r0", "complaints", 13250, "per_100k", claim_type="rate")
    assert problems(RATES, [c])


# ── percentages vs counts ──


def test_percentage_and_raw_count_are_not_interchangeable():
    assert problems(SHARES, [mv(SHARES, "r0", "share_pct", 12.5, "percent",
                                {"crime_type": "Robbery"}, claim_type="share")]) == []
    assert problems(SHARES, [mv(SHARES, "r0", "share_pct", 12.5, "complaints")])
    assert problems(SHARES, [mv(SHARES, "r0", "complaints", 12, "percent")])
    count = mv(SHARES, "r0", "complaints", 12, "complaints", {"crime_type": "Robbery"})
    assert any("percentage" in p for p in validate("Robbery was 12% of the total.", SHARES, [count]))


# ── rankings ──


def test_ranking_checks_entity_and_position():
    first = {"claim_type": "ranking", "entity": "Midtown-Times Square", "position": 1,
             "direction": "highest", "metric": "per_100k_residents",
             "evidence": ref(TOP, "r0", "per_100k_residents")}
    assert problems(TOP, [first]) == []
    assert "not 2" in problems(TOP, [dict(first, position=2)])[0]
    wrong_entity = dict(first, entity="SoHo-Little Italy-Hudson Square")
    assert "is not" in problems(TOP, [wrong_entity])[0]


def test_ties_share_a_position():
    for row, name in (("r1", "SoHo-Little Italy-Hudson Square"),
                      ("r2", "Financial District-Battery Park City")):
        for pos in (2, 3):
            c = {"claim_type": "ranking", "entity": name, "position": pos, "direction": "highest",
                 "metric": "per_100k_residents", "evidence": ref(TOP, row, "per_100k_residents")}
            assert problems(TOP, [c]) == [], (name, pos)


def test_ranking_reversal_on_a_top_n_list_is_rejected():
    reversed_claim = {"claim_type": "ranking", "entity": "Financial District-Battery Park City",
                      "position": 1, "direction": "lowest", "metric": "per_100k_residents",
                      "evidence": ref(TOP, "r2", "per_100k_residents")}
    assert "cannot say which is lowest" in problems(TOP, [reversed_claim])[0]


def test_ranking_over_an_unlimited_result_is_recomputed():
    c = {"claim_type": "ranking", "entity": "Bronx", "position": 1, "direction": "lowest",
         "metric": "complaints", "evidence": ref(TWO_BOROUGHS, "r2", "complaints")}
    assert problems(TWO_BOROUGHS, [c]) == []
    assert problems(TWO_BOROUGHS, [dict(c, direction="highest")])


# ── forecasts ──


def test_forecast_prediction_and_bounds_are_distinct():
    pred = mv(FORECAST, "r0", "predicted", 310.4, "crimes", {"area": "Brooklyn"},
              claim_type="forecast", bound="prediction")
    low = mv(FORECAST, "r0", "low", 270, "crimes", {"area": "Brooklyn"}, claim_type="forecast",
             bound="lower")
    assert problems(FORECAST, [pred, low]) == []
    # The lower bound quoted as the prediction, or as a plain value, is rejected.
    assert problems(FORECAST, [dict(low, bound="prediction")])
    assert "bound" in problems(FORECAST, [mv(FORECAST, "r0", "low", 270, "crimes")])[0]
    assert problems(FORECAST, [dict(low, bound="upper")])


def test_forecast_ranking_of_bounds_is_rejected():
    c = {"claim_type": "ranking", "entity": "Brooklyn", "position": 1, "direction": "highest",
         "metric": "high", "evidence": ref(FORECAST, "r0", "high")}
    assert problems(FORECAST, [c])


# ── comparisons ──


def test_multi_area_comparison_binds_each_side():
    left = mv(TWO_BOROUGHS, "r0", "complaints", 1245, "complaints", {"borough": "Brooklyn"})
    right = mv(TWO_BOROUGHS, "r2", "complaints", 990, "complaints", {"borough": "Bronx"})
    comp = {"claim_type": "comparison", "relation": "higher", "left": left, "right": right}
    assert problems(TWO_BOROUGHS, [comp]) == []
    assert problems(TWO_BOROUGHS, [dict(comp, relation="lower")])
    assert "right side" in problems(TWO_BOROUGHS, [dict(comp, right=dict(
        right, dimensions={"borough": "Queens"}))])[0]
    assert "same row" in problems(TWO_BOROUGHS, [dict(comp, right=left, relation="equal")])[0]
    text = "Brooklyn had 1,245 reported complaints, more than the Bronx (990)."
    assert validate(text, TWO_BOROUGHS, [comp]) == []


def test_comparison_needs_the_same_unit():
    left = mv(SHARES, "r0", "share_pct", 12.5, "percent", claim_type="share")
    right = mv(SHARES, "r0", "complaints", 12, "complaints")
    comp = {"claim_type": "comparison", "relation": "higher", "left": left, "right": right}
    assert problems(SHARES, [comp])


# ── missing and null values, truncation ──


def test_null_value_is_not_zero():
    assert "missing (null)" in problems(NULLS, [mv(NULLS, "r1", "victims", 0, "victims")])[0]
    assert problems(NULLS, [mv(NULLS, "r0", "victims", 900, "victims", {"year": 2024})]) == []
    rank = {"claim_type": "ranking", "entity": "2024", "position": 1, "direction": "highest",
            "metric": "victims", "evidence": ref(NULLS, "r0", "victims")}
    assert "missing values" in problems(NULLS, [rank])[0]


def test_truncated_results():
    ev = ev_of(TWO_BOROUGHS.columns, TWO_BOROUGHS.rows,
               {"borough": ColumnSemantics("borough", D),
                "complaints": ColumnSemantics("complaints", A)}, truncated=True,
               entities=("borough Brooklyn", "borough Queens", "borough Bronx"))
    total = {"claim_type": "metric_value", "metric": "complaints", "value": 3480,
             "unit": "complaints",
             "evidence": {"query_id": "summary", "row_id": "complaints", "column": "total"}}
    assert "truncated" in problems(ev, [total])[0]
    rank = {"claim_type": "ranking", "entity": "Bronx", "position": 1, "direction": "lowest",
            "metric": "complaints", "evidence": ref(ev, "r2", "complaints")}
    assert problems(ev, [rank])
    row = mv(ev, "r0", "complaints", 1245, "complaints", {"borough": "Brooklyn"})
    assert any("does not say so" in p for p in validate("Brooklyn had 1,245.", ev, [row]))
    assert validate("Of the first rows shown, Brooklyn had 1,245.", ev, [row]) == []


# ── malformed or malicious references ──


@pytest.mark.parametrize("bad", [
    {"query_id": "q_'; DROP TABLE x;--", "row_id": "r0", "column": "complaints"},
    {"query_id": query_id("SELECT other", {}), "row_id": "r0", "column": "complaints"},
    {"query_id": "summary", "row_id": "__class__", "column": "total"},
    {"query_id": "summary", "row_id": "complaints", "column": "__dict__"},
    {"row_id": "r0", "column": "complaints"},
    {"query_id": None, "row_id": "r0", "column": "complaints"},
    "r0.complaints",
    ["r0"],
])
def test_malformed_evidence_references_are_rejected(bad):
    claim = {"claim_type": "metric_value", "metric": "complaints", "value": 1245,
             "unit": "complaints", "evidence": bad}
    assert problems(TWO_BOROUGHS, [claim])


@pytest.mark.parametrize("row,column", [
    ("r99999", "complaints"), ("../../etc/passwd", "complaints"), ("r-1", "complaints"),
    ("r0", "password"), ("r0", "borough"), ("r0", "complaints; DROP TABLE"), ("r00000000", "x"),
])
def test_rows_and_columns_must_exist(row, column):
    claim = {"claim_type": "metric_value", "metric": column, "value": 1245, "unit": "complaints",
             "evidence": {"query_id": query_id("SELECT x", {}), "row_id": row, "column": column}}
    assert problems(TWO_BOROUGHS, [claim])


@pytest.mark.parametrize("claim", [
    "Brooklyn had 1,245",
    None,
    42,
    {"claim_type": "metric_value", "metric": "complaints", "value": float("nan"),
     "unit": "complaints", "evidence": ref(TWO_BOROUGHS, "r0", "complaints")},
    {"claim_type": "metric_value", "metric": "complaints", "value": True,
     "unit": "complaints", "evidence": ref(TWO_BOROUGHS, "r0", "complaints")},
    {"claim_type": "metric_value", "metric": "complaints", "value": 1245, "unit": "furlongs",
     "evidence": ref(TWO_BOROUGHS, "r0", "complaints")},
    {"claim_type": "metric_value", "metric": "arrests", "value": 1245, "unit": "complaints",
     "evidence": ref(TWO_BOROUGHS, "r0", "complaints")},
    {"claim_type": "metric_value", "metric": "complaints", "value": 1245, "unit": "complaints",
     "evidence": ref(TWO_BOROUGHS, "r0", "complaints"), "reasoning": "step 1: ..."},
    {"claim_type": "metric_value", "metric": "complaints", "value": 1245, "unit": "complaints",
     "dimensions": {"borough; DROP": "x"}, "evidence": ref(TWO_BOROUGHS, "r0", "complaints")},
    {"claim_type": "metric_value", "metric": "complaints", "value": 1245, "unit": "complaints",
     "dimensions": {"weather": "rainy"}, "evidence": ref(TWO_BOROUGHS, "r0", "complaints")},
    {"claim_type": "metric_value", "metric": "complaints", "value": 1245, "unit": "complaints",
     "dimensions": {"borough": {"$ne": None}}, "evidence": ref(TWO_BOROUGHS, "r0", "complaints")},
])
def test_malformed_claims_are_rejected(claim):
    assert problems(TWO_BOROUGHS, [claim])


def test_claims_must_be_a_bounded_list():
    assert problems(TWO_BOROUGHS, {"claim_type": "metric_value"})
    one = mv(TWO_BOROUGHS, "r0", "complaints", 1245, "complaints")
    assert "too many" in problems(TWO_BOROUGHS, [one] * (MAX_CLAIMS + 1))[0]


# ── unsupported claims ──


@pytest.mark.parametrize("ctype", ["causal", "probability", "personal_risk", "safety", "risk"])
def test_unsupported_claim_types_are_rejected(ctype):
    claim = mv(TWO_BOROUGHS, "r0", "complaints", 1245, "complaints", claim_type=ctype)
    assert "cannot be supported" in problems(TWO_BOROUGHS, [claim])[0]


@pytest.mark.parametrize("text", [
    "Brooklyn had 1,245 complaints, so it is the safest borough.",
    "Brooklyn had 1,245 complaints because of policing changes.",
    "Your chances of being robbed in Brooklyn are low: 1,245 complaints.",
])
def test_unsupported_prose_is_rejected_even_with_valid_claims(text):
    claim = mv(TWO_BOROUGHS, "r0", "complaints", 1245, "complaints", {"borough": "Brooklyn"})
    assert validate(text, TWO_BOROUGHS, [claim])


# ── periods ──


def test_period_claims_are_parsed_and_bounded():
    def period(start, end):
        return problems(RATES, [{"claim_type": "period", "start": start, "end": end}])
    assert period("2024-01-01", "2025-12-31") == []
    assert period(2024, 2024) == []
    assert period("2025-02", "2025-02") == []
    assert period("2023", "2024")  # outside the evidence period
    assert period("2025-02-30", "2025-03-01")  # not a date
    assert period("2026", "2027")  # past the data
    assert period("2005", "2005")  # before coverage
    assert period("2025", "2024")  # backwards


# ── the structured contract and the fallback ──


def test_contract_parsing():
    text, meta, errs = parse_contract('Brooklyn had 1,245.\n<<<META>>> {"claims": [], "chart": null}')
    assert (text, meta["claims"], errs) == ("Brooklyn had 1,245.", [], [])
    text, meta, errs = parse_contract("<think>secret plan</think>Answer.\n<<<META>>>\n"
                                      '{"claims": [],\n "chart": {"mark": "bar"}}')
    assert "secret" not in text and meta["chart"] == {"mark": "bar"} and errs == []
    assert parse_contract("Answer without a block.")[2]
    assert parse_contract("Answer.\n<<<META>>> {not json")[2]
    assert parse_contract('Answer.\n<<<META>>> {"claims": "all of them"}')[2]
    assert "<think>" not in parse_contract("<think>unterminated reasoning")[0]


@pytest.mark.parametrize("ev", [TWO_BOROUGHS, RATES, SHARES, FORECAST, NULLS, TOP])
def test_data_only_fallback_always_validates(ev):
    text = data_only_answer(ev)
    assert validate(text, ev, data_only_claims(ev)) == []
