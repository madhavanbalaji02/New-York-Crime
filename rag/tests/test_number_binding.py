"""Every result figure in an answer needs a claim: no blanket allowance for small numbers
(0-10) or for unit denominators (100, 1,000, 100,000, 1,000,000). Non-result numbers are
allowed only through narrow rules: a correct rank beside its row in an ordered result, a
numbered list marker, a unit expression ("per 100,000 residents"), a row count said as such,
and numbers in the question, period or fixed caveats (synthetic evidence only)."""

import pytest
from test_claims import ev_of, ref

from nyc_crime_rag.evidence import validate_answer
from nyc_crime_rag.metrics import ColumnSemantics

D, A, N = "dimension", "additive", "non_additive"

FORECAST = ev_of(
    ["area", "date", "crime_type", "predicted", "low", "high"],
    [{"area": "Queens", "date": "2026-12-18", "crime_type": "Robbery", "predicted": 4.0,
      "low": 2.0, "high": 6.0},
     {"area": "Queens", "date": "2026-12-18", "crime_type": "Burglary", "predicted": 0.0,
      "low": 0.0, "high": 0.0}],
    {"area": ColumnSemantics("area", D), "date": ColumnSemantics("date", D),
     "crime_type": ColumnSemantics("crime_type", D),
     "predicted": ColumnSemantics("predicted", A), "low": ColumnSemantics("low", N),
     "high": ColumnSemantics("high", N)},
    query="forecast source=studio_area_snapshot; dates=2026-12-18..2026-12-18",
    period="2026-12-18 to 2026-12-18", entities=("borough Queens",), dataset="forecast")

RATES = ev_of(
    ["neighborhood", "complaints", "population", "per_100k_residents"],
    [{"neighborhood": "Greenpoint", "complaints": 1500, "population": 37000,
      "per_100k_residents": 4054.1}],
    {"neighborhood": ColumnSemantics("neighborhood", D),
     "complaints": ColumnSemantics("complaints", A),
     "population": ColumnSemantics("population", N),
     "per_100k_residents": ColumnSemantics("per_100k_residents", "ratio", "complaints",
                                           "population", 100000.0)},
    entities=("neighborhood Greenpoint",), period="2025-01-01 to 2025-12-31")

RIDERS = ev_of(
    ["station", "crimes", "per_million_riders"],
    [{"station": "Fulton St", "crimes": 120, "per_million_riders": 3.7}],
    {"station": ColumnSemantics("station", D), "crimes": ColumnSemantics("crimes", A),
     "per_million_riders": ColumnSemantics("per_million_riders", "ratio", None, None, 1e6)},
    entities=(), period="2025-01-01 to 2025-12-31", dataset="subway")

ARRESTS = ev_of(
    ["borough", "arrests", "complaints", "arrests_per_100_complaints"],
    [{"borough": "Bronx", "arrests": 900, "complaints": 3000,
      "arrests_per_100_complaints": 30.0}],
    {"borough": ColumnSemantics("borough", D), "arrests": ColumnSemantics("arrests", A),
     "complaints": ColumnSemantics("complaints", A),
     "arrests_per_100_complaints": ColumnSemantics("arrests_per_100_complaints", "ratio",
                                                   "arrests", "complaints", 100.0)},
    entities=("borough Bronx",), period="2025-01-01 to 2025-12-31", dataset="arrests")

RANKED = ev_of(  # ordered, highest first
    ["neighborhood", "complaints"],
    [{"neighborhood": "Midtown-Times Square", "complaints": 9100},
     {"neighborhood": "Windsor Terrace-South Slope", "complaints": 4400},
     {"neighborhood": "Borough Park", "complaints": 2700}],
    {"neighborhood": ColumnSemantics("neighborhood", D),
     "complaints": ColumnSemantics("complaints", A)},
    query="SELECT ... ORDER BY complaints DESC", entities=(), period="2025-01-01 to 2025-12-31")


def forecast_claim(row: str, column: str, value: float, bound: str = "prediction",
                   crime: str = "Robbery") -> dict:
    return {"claim_type": "forecast", "bound": bound, "metric": column, "value": value,
            "unit": "crimes", "dimensions": {"area": "Queens", "crime_type": crime},
            "evidence": ref(FORECAST, row, column)}


def unbound(text: str, ev, claims=None) -> bool:
    problems, _ = validate_answer(text, ev, claims or [])
    return any(p.startswith("numbers not bound") for p in problems)


def ok(text: str, ev, claims=None) -> list[str]:
    return validate_answer(text, ev, claims or [])[0]


# ── no blanket allowances ──


@pytest.mark.parametrize("n", ["0", "1", "2", "4", "6", "10"])
def test_unclaimed_small_integers_are_rejected(n):
    assert unbound(f"Queens should see {n} robberies on 2026-12-18.", FORECAST)


@pytest.mark.parametrize("n", ["0.4", "1.8", "6.5"])
def test_unclaimed_small_decimals_are_rejected(n):
    assert unbound(f"Queens should see {n} robberies on 2026-12-18.", FORECAST)


@pytest.mark.parametrize("text", ["There were 100 robberies.", "There were 1,000 complaints.",
                                  "There were 100,000 crimes.",
                                  "There were 1,000,000 incidents."])
def test_unclaimed_unit_sized_figures_are_rejected(text):
    assert unbound(text, RATES)


def test_the_original_forecast_sentence_is_rejected():
    assert unbound("Queens should see 4.0 robberies on 2026-12-18 (2.0 to 6.0).", FORECAST)


def test_a_spelled_zero_is_a_figure():
    assert unbound("Queens should see zero burglaries on 2026-12-18.", FORECAST)


# ── unit expressions ──


def test_per_100000_residents_is_unit_wording():
    claim = {"claim_type": "rate", "metric": "per_100k_residents", "value": 4054.1,
             "unit": "per_100k", "dimensions": {"neighborhood": "Greenpoint"},
             "evidence": ref(RATES, "r0", "per_100k_residents")}
    for text in ("Greenpoint had 4,054.1 complaints per 100,000 residents in 2025.",
                 "Greenpoint had 4,054.1 complaints per 100k residents in 2025.",
                 "Greenpoint tuvo 4,054.1 denuncias por cada 100,000 residentes en 2025."):
        assert ok(text, RATES, [claim]) == [], text


def test_per_million_riders_is_unit_wording():
    claim = {"claim_type": "rate", "metric": "per_million_riders", "value": 3.7,
             "unit": "per_million_riders", "dimensions": {"station": "Fulton St"},
             "evidence": ref(RIDERS, "r0", "per_million_riders")}
    for text in ("Fulton St had 3.7 crimes per million riders in 2025.",
                 "Fulton St had 3.7 crimes per 1 million riders in 2025.",
                 "Fulton St had 3.7 crimes per 1,000,000 riders in 2025."):
        assert ok(text, RIDERS, [claim]) == [], text


def test_arrests_per_100_complaints_is_unit_wording():
    claim = {"claim_type": "rate", "metric": "arrests_per_100_complaints", "value": 30.0,
             "unit": "per_100_complaints", "dimensions": {"borough": "Bronx"},
             "evidence": ref(ARRESTS, "r0", "arrests_per_100_complaints")}
    assert ok("The Bronx had 30.0 arrests per 100 complaints in 2025.", ARRESTS, [claim]) == []


@pytest.mark.parametrize("text", [
    "Greenpoint had 100 complaints per resident.",     # 100 is the figure, not a denominator
    "Greenpoint had 100,000 residents.",               # no "per"
    "Rates are given per 100,000 robberies.",          # not a unit of the rate
])
def test_unit_numbers_outside_a_unit_expression_are_figures(text):
    assert unbound(text, RATES)


# ── forecast zero ──


def test_a_claimed_forecast_of_zero_passes():
    c = forecast_claim("r1", "predicted", 0.0, crime="Burglary")
    assert ok("Queens is forecast to have 0 burglaries on 2026-12-18.", FORECAST, [c]) == []
    assert ok("Queens is forecast to have zero burglaries on 2026-12-18.", FORECAST, [c]) == []


def test_an_unclaimed_forecast_of_zero_fails():
    assert unbound("Queens is forecast to have 0 burglaries on 2026-12-18.", FORECAST)


def test_claimed_small_forecast_values_pass():
    claims = [forecast_claim("r0", "predicted", 4.0),
              forecast_claim("r0", "low", 2.0, "lower"),
              forecast_claim("r0", "high", 6.0, "upper")]
    assert ok("Queens should see 4.0 robberies on 2026-12-18 (likely 2.0 to 6.0).", FORECAST,
              claims) == []


# ── ranks and list markers ──


def _rank_claims() -> list[dict]:
    return [{"claim_type": "metric_value", "metric": "complaints", "value": v,
             "unit": "complaints", "dimensions": {"neighborhood": n},
             "evidence": ref(RANKED, f"r{i}", "complaints")}
            for i, (n, v) in enumerate([("Midtown-Times Square", 9100),
                                        ("Windsor Terrace-South Slope", 4400),
                                        ("Borough Park", 2700)])]


def test_correct_ordered_ranks_pass():
    text = ("1. Midtown-Times Square: 9,100\n2. Windsor Terrace-South Slope: 4,400\n"
            "3. Borough Park: 2,700")
    assert ok(text, RANKED, _rank_claims()) == []
    table = ("| 1 | Midtown-Times Square | 9,100 |\n| 2 | Windsor Terrace-South Slope | 4,400 |")
    assert ok(table, RANKED, _rank_claims()[:2]) == []


def test_a_wrong_rank_fails():
    text = ("1. Midtown-Times Square: 9,100\n2. Borough Park: 2,700\n"
            "3. Windsor Terrace-South Slope: 4,400")
    assert ok(text, RANKED, _rank_claims())  # Borough Park is third, not second


def test_a_number_attached_to_another_row_still_fails():
    claims = _rank_claims()
    problems = ok("Borough Park had 4,400 complaints in 2025.", RANKED, claims)
    assert any("wrong row" in p for p in problems)


def test_numbered_list_markers_are_not_result_claims():
    claims = _rank_claims()[:1]
    text = ("Two things to know:\n1. Midtown-Times Square had 9,100 complaints.\n"
            "2) The list is ordered by complaints.")
    # In an ordered result a marker beside a row is its rank; a marker beside no row is a
    # list marker. Neither needs a claim.
    assert ok(text, RANKED, claims) == []
    unordered = ev_of(RANKED.columns, RANKED.rows,
                      {c: ColumnSemantics(c, D if c == "neighborhood" else A)
                       for c in RANKED.columns}, query="SELECT ...", entities=(),
                      period="2025-01-01 to 2025-12-31")
    claim = dict(claims[0], evidence=ref(unordered, "r0", "complaints"))
    assert ok("1. Midtown-Times Square had 9,100 complaints.\n2. Data runs through 2025.",
              unordered, [claim]) == []


def test_a_line_starting_with_a_figure_is_not_a_list_marker():
    assert unbound("4. Queens should see robberies tomorrow.", FORECAST)  # not 1, 2, 3, ...
    assert unbound("1. Forecasts below.\n3. Queens: robberies.", FORECAST)  # skips 2


def test_a_marker_numbered_list_cannot_hide_an_unclaimed_figure():
    assert unbound("1. Queens should see 4 robberies.\n2. Range 2 to 6.", FORECAST)


# ── context the policy keeps ──


def test_numbers_from_the_question_follow_the_question_policy():
    ev = ev_of(FORECAST.columns, FORECAST.rows,
               {c: ColumnSemantics(c, D if c in ("area", "date", "crime_type") else A)
                for c in FORECAST.columns},
               query=FORECAST.query, period=FORECAST.period, entities=FORECAST.entities)
    ev.question = "Forecast robberies in Queens for the next 7 days"
    assert ok("Here are the next 7 days for Queens.", ev) == []
    assert unbound("Queens should see 8 robberies.", ev)


def test_period_years_and_dates_are_not_figures():
    assert ok("The forecast covers 2026-12-18 in 2026.", FORECAST) == []


def test_row_counts_only_when_said_as_row_counts():
    assert ok("The result has 2 rows.", FORECAST) == []
    assert unbound("Queens should see 2 robberies.", FORECAST)
