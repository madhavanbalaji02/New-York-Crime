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

A violation is never answered: the compiler declines the plan (the agent then uses the guarded
LLM SQL writer) and a mismatch after execution becomes a controlled query error. The messages
name columns and plan fields only, never user text.

The LLM SQL fallback is held to the same plan (`fallback_violations`, matching column names by
meaning): a result that fails is never answered; the violations alone go back to the SQL
writer for its next attempt, and when every attempt fails the turn ends in a fixed, code-written
query error.
"""

from __future__ import annotations

import datetime as dt
import re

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
    if plan.get("dataset") in ("forecast", "glossary", "compstat"):
        return out
    metric = plan.get("metric")
    comparing = compares_periods(plan)
    years = _period_years(description)

    for d in plan.get("dimensions") or []:
        if DIMENSION_COLUMNS.get(d, d) in cols:
            continue
        if d in PERIOD_DIMENSIONS and comparing and {"earlier_period", "later_period"} <= cols:
            continue  # the two compared periods are the period breakdown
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
            labelled = c.startswith(("earlier_", "later_")) or "percent_change" in c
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


# ── the LLM SQL fallback ─────────────────────────────────────────────────────────────────
# LLM-written SQL names its columns freely ("nta_name", "rate_2024", "pct_change"), so its
# result is checked by meaning rather than by exact name. The messages are fixed text built
# from the plan's own vocabulary: they never repeat the question, a model-written column name
# or a result value, so they are safe to log and to send back to the SQL writer.

_DIMENSION_WORDS = {
    "borough": ("borough", "boro"), "precinct": ("precinct", "pct_id"),
    "neighborhood": ("neighborhood", "neighbourhood", "nta"),
    "council_district": ("council",), "crime_type": ("crime_type", "offense", "ofns"),
    "crime_category": ("category",), "law_category": ("law",), "age_group": ("age",),
    "sex": ("sex", "gender"), "race": ("race",), "station": ("station",), "year": ("year",),
    "month": ("month",), "day_of_week": ("day_of_week", "weekday", "dow", "day_name"),
    "hour": ("hour",),
}
_RATE = re.compile(r"per_?100_?k|per_?100_?000|per_capita|per_resident|rate", re.IGNORECASE)
_POPULATION = re.compile(r"population|residents", re.IGNORECASE)
_CHANGE = re.compile(r"change|diff|delta|growth|increase|decrease", re.IGNORECASE)
_SHARE = re.compile(r"share|pct|percent|proportion|fraction", re.IGNORECASE)
_ARREST_RATIO = re.compile(r"per_?100|ratio|rate", re.IGNORECASE)
_RIDER_RATE = re.compile(r"per_?million|per_?rider|rate", re.IGNORECASE)
_PERIOD = re.compile(r"year|period|earlier|later|prev|prior|curr|this_|last_|(19|20)\d\d",
                     re.IGNORECASE)


def _names(column: str, word: str) -> bool:
    """`column` names `word` as a word, not inside another ("percentage" is not an "nta")."""
    if "_" in word:
        return word in column
    return any(t.startswith(word) for t in re.split(r"[^a-z0-9]+|_", column) if t)


def _has(columns: list[str], rx: re.Pattern, exclude: re.Pattern | None = None) -> bool:
    return any(rx.search(c) and not (exclude and exclude.search(c)) for c in columns)


_EARLIER = ("earlier", "previous", "prev", "prior", "before", "last_year")
_LATER = ("later", "current", "curr", "after", "latest", "this_year")
_PERIOD_COLUMN = ("year", "period", "yr")
_MEASURE_NAMES = {"rate_per_100k": ("rate", "a rate per 100,000 residents"),
                  "share": ("share", "a share"),
                  "arrests_per_100_complaints": ("ratio", "arrests per 100 complaints"),
                  "per_million_riders": ("rider rate", "crime per million riders")}


def compared_years(plan: dict, ctx: dict | None = None) -> tuple[int, int] | None:
    """The years of the two periods a comparison plan sets side by side (earlier, later)."""
    if ctx:
        from nyc_crime_rag import compiler  # compiler imports this module

        try:
            earlier, later = compiler.comparison_windows(plan, *compiler.period(plan, ctx), ctx)
        except (KeyError, ValueError):
            return None
        return earlier.start.year, later.start.year
    try:
        a, z = int(str(plan["time_start"])[:4]), int(str(plan["time_end"])[:4])
    except (KeyError, ValueError, TypeError):
        return None
    return (a - 1, a) if a == z else (a, z)


def _measure_columns(metric: str | None, low: list[str]) -> list[str]:
    """The columns that carry the plan's measure (never the change, population or a label)."""
    rx = {"rate_per_100k": _RATE, "share": _SHARE, "arrests_per_100_complaints": _ARREST_RATIO,
          "per_million_riders": _RIDER_RATE}.get(metric or "")
    labels = [w for d, words in _DIMENSION_WORDS.items() if d not in PERIOD_DIMENSIONS
              for w in words]
    out = []
    for c in low:
        if _CHANGE.search(c):
            continue
        if rx is not None:
            if rx.search(c):  # "per_100k_residents" is a rate, not the population
                out.append(c)
            continue
        if _POPULATION.search(c) or c in _PERIOD_COLUMN or c.endswith(("_period", "_name", "_id")):
            continue
        if any(_names(c, w) for w in labels):  # a label ("precinct", "nta_code")
            continue
        out.append(c)
    return out


def _both_periods(plan: dict, low: list[str], rows: list[dict] | None,
                  years: tuple[int, int] | None, columns: list[str]) -> bool:
    measures = _measure_columns(plan.get("metric"), low)
    # Wide: one measure column per period ("rate_2023", "rate_2024"; "earlier_x", "later_x").
    if years and all(any(str(y) in c for c in measures) for y in years):
        return True
    if any(any(_names(c, w) for w in _EARLIER) for c in measures) and \
            any(any(_names(c, w) for w in _LATER) for c in measures):
        return True
    # Long: a year/period column whose rows hold both periods (and a measure column).
    if not (years and measures and rows):
        return False
    for i, c in enumerate(low):
        if c in measures or not any(_names(c, w) for w in _PERIOD_COLUMN):
            continue
        values = {str(r.get(columns[i])) for r in rows}
        if all(any(str(y) in v for v in values) for y in years):
            return True
    return False


def fallback_violations(plan: dict, columns: list[str], rows: list[dict] | None = None,
                        ctx: dict | None = None) -> list[str]:
    """Ways an LLM-written result fails the plan (empty: it has the requested shape).

    `rows` are read only to see which periods a long-format result holds; nothing from them
    (nor any column name) ever appears in a message.
    """
    out: list[str] = []
    low = [c.lower() for c in columns]
    if len(set(low)) != len(low):
        out.append("output column names are not unique")
    if plan.get("dataset") in ("forecast", "glossary", "compstat"):
        return out
    comparing = compares_periods(plan)
    years = None
    if plan.get("time_start") and plan.get("time_end"):
        years = (str(plan["time_start"])[:4], str(plan["time_end"])[:4])
    for d in plan.get("dimensions") or []:
        if any(_names(c, w) for c in low for w in _DIMENSION_WORDS.get(d, (d,))):
            continue
        if d in PERIOD_DIMENSIONS and comparing and _has(low, _PERIOD):
            continue
        if d == "year" and years and years[0] == years[1]:
            continue
        out.append(f"one row per {d.replace('_', ' ')} is required: the result has no "
                   f"{d.replace('_', ' ')} column")
    metric = plan.get("metric")
    if metric == "rate_per_100k":
        if not _has(low, _POPULATION):
            out.append("a rate needs the 2020 Census population column")
        if not _has(low, _RATE, _CHANGE):
            out.append("a rate needs a rate per 100,000 residents column")
    elif metric == "share" and not _has(low, _SHARE, _CHANGE):
        out.append("a share needs a share (percent of the total) column")
    elif metric == "arrests_per_100_complaints" and not _has(low, _ARREST_RATIO, _CHANGE):
        out.append("arrests per 100 complaints needs that ratio as a column")
    elif metric == "per_million_riders" and not _has(low, _RIDER_RATE, _CHANGE):
        out.append("crime per million riders needs that rate as a column")
    if comparing:
        years = compared_years(plan, ctx)
        if not _both_periods(plan, low, rows, years, columns):
            what = _MEASURE_NAMES.get(plan.get("metric") or "", ("", "the count"))[1]
            when = f"{years[0]} and {years[1]}" if years else "both periods"
            out.append(f"a comparison needs {what} for {when}: one column per period, or one "
                       "row per period with a year column")
        if plan.get("include_percent_change") and not _has(low, _CHANGE):
            out.append("a comparison needs a percent change column")
    return out
