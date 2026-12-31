"""The plan/result contract: a compiled result must have the shape its semantic plan asks for.

Evidence validation (evidence.py, claims.py) checks an answer against the rows it was given; it
cannot notice that the rows themselves answer a smaller question. This module does: before a
compiled query is accepted (at compile time, on its output columns, and again on the columns
the database returned), the output schema is checked against the plan:

* every requested grouping dimension is an output column (a "which five neighborhoods"
  plan answered with one citywide row is rejected);
* a rate has its population and rate columns; a share its share column;
* a period comparison has both period labels, both periods' measures (prefixed earlier_ /
  later_, so no column is ambiguous about its period) and the percent change; a rate
  comparison has both periods' rates and the percent change of the rate;
* a ranking over areas declares the column it is ordered by, and that column is in the output;
* output names are unique.

A violation is never answered: the compiler declines the plan with a fixed reply, and a mismatch
after execution becomes a controlled query error. The messages name columns and plan fields only,
never user text.
"""

from __future__ import annotations

import datetime as dt

from nyc_crime_rag.metrics import ResultSemantics
from nyc_crime_rag.semantic import AREA_DIMENSIONS, compares_periods

# Output column for a plan dimension, where the two differ.
DIMENSION_COLUMNS = {"station": "station_complex"}
PERIOD_DIMENSIONS = ("year", "month", "day_of_week", "hour")
# Measures the compiler ranks by (an area ranking of these must declare its order column).
RANKED_METRICS = ("count", "ranking", "rate_per_100k")


def _period_years(description: dict | None) -> tuple[int, int] | None:
    try:
        a, z = str((description or {}).get("period", "")).split(" to ")
        return dt.date.fromisoformat(a).year, dt.date.fromisoformat(z).year
    except ValueError:
        return None


def violations(plan: dict, columns: list[str], semantics: ResultSemantics | None = None,
               description: dict | None = None) -> list[str]:
    """Ways the result's columns fail the plan (empty: the result has the requested shape)."""
    out: list[str] = []
    cols = set(columns)
    if len(cols) != len(columns):
        out.append("output column names are not unique")
    if plan.get("dataset") in ("forecast", "glossary"):
        return out
    if plan.get("dataset") == "compstat":
        need = {"week_end", "area_name", "category", "week", "week_prev"}
        return out + [f"a CompStat result needs '{c}'" for c in sorted(need - cols)]
    metric = plan.get("metric")
    comparing = compares_periods(plan)
    years = _period_years(description)

    for d in plan.get("dimensions") or []:
        if DIMENSION_COLUMNS.get(d, d) in cols:
            continue
        if d == "year" and comparing and {"earlier_period", "later_period"} <= cols:
            continue  # the two compared periods are the yearly breakdown
        if d == "year" and years and years[0] == years[1]:
            continue  # a one-year result: the year is the period itself
        out.append(f"requested dimension '{d}' is missing from the result")

    if metric == "rate_per_100k":
        if "population" not in cols:
            out.append("a rate result needs its population column")
        if not any("per_100k" in c for c in cols):
            out.append("a rate result needs a per-100,000 rate column")
    if metric == "share" and not any("share" in c or "pct" in c for c in cols):
        out.append("a share result needs its share column")

    if comparing:
        need = ["earlier_period", "later_period"]
        if metric == "rate_per_100k":
            need += ["earlier_per_100k_residents", "later_per_100k_residents"]
            if plan.get("include_percent_change"):
                need.append("rate_percent_change")
        else:
            need.append("percent_change")
            if not any(c.startswith("earlier_") and c != "earlier_period" for c in cols) or \
                    not any(c.startswith("later_") and c != "later_period" for c in cols):
                out.append("a comparison needs each period's measure")
        out += [f"a comparison result needs '{c}'" for c in need if c not in cols]
        kinds = semantics.columns if semantics else {}
        for c in columns:
            kind = kinds[c].kind if c in kinds else None
            labelled = c.startswith(("earlier_", "later_")) or c.endswith("_change")
            if kind not in ("dimension", None) and c != "population" and not labelled:
                out.append(f"comparison column '{c}' does not say which period it measures")

    area_dims = [d for d in plan.get("dimensions") or [] if d in AREA_DIMENSIONS]
    ranks = metric == "rate_per_100k" or metric == "ranking" or bool(plan.get("top_n"))
    if area_dims and ranks and metric in RANKED_METRICS:
        order = semantics.order_by if semantics else None
        if not order:
            out.append("an area ranking must declare the column it is ordered by")
        elif order not in cols:
            out.append(f"the ranking column '{order}' is missing from the result")
        elif comparing and metric == "rate_per_100k":
            year = plan.get("ranking_period")
            if year and description and str(year) not in str(
                    description.get(f"{order.split('_', 1)[0]}_period", "")):
                out.append(f"the ranking column '{order}' is not the {year} rate")
    return out
