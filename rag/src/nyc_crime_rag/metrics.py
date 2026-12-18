"""Metric semantics and the exact result summary the answer writer is given.

The answer model never does arithmetic: totals, averages, highs and lows are computed here.
They are only correct if each column is treated according to what it measures, so every
column gets a kind:

    additive      counts (complaints, arrests, shootings, victims, ridership): sum / average
    ratio         rates, percentages, shares, per-capita and per-rider figures: never summed;
                  an overall ratio must be recomputed from its numerator and denominator
    non_additive  forecast bounds, percent changes, ranks, scores: never summed or averaged
    dimension     identifiers and labels (year, month, hour, area, crime type)

Two rules the previous summary broke:

* A period with no row is NOT zero. Filtered queries ("June to August") return only the
  months asked for, and a missing row can mean "no data" (e.g. victims after 2024). Zeros are
  inserted only when the semantic plan explicitly asks for a complete domain (the deterministic
  compiler then generates that domain in SQL, so the zeros are real rows).
* Rates, shares and interval bounds are never added up.

Summaries also say whether the result was truncated: a capped sample is never described as
the complete result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["additive", "ratio", "non_additive", "dimension"]

_DIMENSION = re.compile(
    r"^(year|month|month_name|hour|day|date|week|week_start|week_end|day_of_week|weekday|"
    r"quarter|area|area_id|area_name|area_type|borough|precinct|precinct_name|neighborhood|"
    r"nta_code|nta_name|council_district|council_district_name|crime_type|crime_category|"
    r"law_category|category|premises|age_group|sex|race|role|station_complex|"
    r"station_complex_id|target_date|process_date|period|label|name|id)$",
    re.IGNORECASE,
)
_RATIO = re.compile(
    r"(rate|per_100k|per_100_|per_100000|per_million|per_capita|per_resident|share|pct|"
    r"percent(?!_change)|percentage|ratio|proportion|_avg$|^avg_|average|mean)",
    re.IGNORECASE,
)
_NON_ADDITIVE = re.compile(
    r"(low$|high$|_low|_high|lower|upper|bound|quantile|p\d{2}|percent_change|pct_change|"
    r"change_pct|change_percent|_change$|^change$|rank|score|index|population|residents)",
    re.IGNORECASE,
)
_ADDITIVE = re.compile(
    r"(count|crimes|complaints|arrests|incidents|shootings|victims|murders|robberies|"
    r"burglaries|thefts|homicides|total|predicted|ridership|riders|felonies|n$|^n_|number)",
    re.IGNORECASE,
)

# The complete domain of a period column, for plans that ask for one explicitly.
DOMAINS = {"month": list(range(1, 13)), "hour": list(range(24)),
           "day_of_week": list(range(7))}


@dataclass
class ColumnSemantics:
    name: str
    kind: Kind
    numerator: str | None = None  # ratio columns built from two additive columns
    denominator: str | None = None
    scale: float = 1.0  # e.g. 100000 for per_100k, 100 for percentages


@dataclass
class ResultSemantics:
    columns: dict[str, ColumnSemantics] = field(default_factory=dict)
    # The query deliberately generated every value of this period column (zero rows are real).
    complete_domain: str | None = None
    # The column a ranking is ordered by (compiled rankings declare it).
    order_by: str | None = None

    def kind(self, column: str) -> Kind:
        sem = self.columns.get(column)
        return sem.kind if sem else infer_kind(column)

    @classmethod
    def from_dict(cls, d: dict) -> ResultSemantics:
        cols = {c: ColumnSemantics(c, v.get("kind", "non_additive"), v.get("numerator"),
                                   v.get("denominator"), float(v.get("scale") or 1.0))
                for c, v in (d.get("columns") or {}).items()}
        return cls(cols, d.get("complete_domain"), d.get("order_by"))

    def as_dict(self) -> dict:
        return {"columns": {c: {"kind": s.kind, "numerator": s.numerator,
                                "denominator": s.denominator, "scale": s.scale}
                            for c, s in self.columns.items()},
                "complete_domain": self.complete_domain, "order_by": self.order_by}


def _is_num(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def infer_kind(column: str, values: list | None = None) -> Kind:
    """Best-effort kind from a column name, for LLM-written queries the compiler didn't build.
    When in doubt it chooses the conservative kind (no totals)."""
    if _DIMENSION.match(column):
        return "dimension"
    if values is not None and values and not all(_is_num(v) for v in values if v is not None):
        return "dimension"
    if _RATIO.search(column):
        return "ratio"
    if _NON_ADDITIVE.search(column):
        return "non_additive"
    if _ADDITIVE.search(column):
        return "additive"
    # An unknown numeric column: report extremes but never a total.
    return "non_additive"


def semantics_for(columns: list[str], rows: list[dict],
                  declared: ResultSemantics | None = None) -> ResultSemantics:
    out = ResultSemantics(complete_domain=declared.complete_domain if declared else None)
    for c in columns:
        if declared and c in declared.columns:
            out.columns[c] = declared.columns[c]
        else:
            out.columns[c] = ColumnSemantics(c, infer_kind(c, [r.get(c) for r in rows]))
    return out


def _round(v: float) -> float:
    return round(v, 2)


def summarize(columns: list[str], rows: list[dict], semantics: ResultSemantics | None = None,
              truncated: bool = False) -> dict:
    """Exact, semantics-aware figures over the rows that were returned.

    Returns {} for an empty result. Keys:
      rows, truncated, complete (False when truncated: the figures describe a capped sample),
      per metric column: kind, and
        additive:      total, average (over the rows present), max/min with their labels
        ratio:         max/min with labels; overall (only when numerator and denominator are
                       known columns of the result, recomputed from their totals)
        non_additive:  max/min with labels only
      missing_<period>: periods absent from a period-keyed result (NOT treated as zero),
      zero_filled: true only when the plan asked for a complete domain.
    """
    if not rows:
        return {}
    sem = semantics_for(columns, rows, semantics)
    dims = [c for c in columns if sem.kind(c) == "dimension"]
    # Label highs/lows with a named dimension (area, crime type) before a numeric one (year).
    named = [c for c in dims if any(isinstance(r.get(c), str) for r in rows)]
    label_col = (named or dims or [None])[0]
    out: dict = {"rows": len(rows), "truncated": bool(truncated), "complete": not truncated}
    if truncated:
        out["note"] = (f"Only the first {len(rows)} rows were returned (the result was capped): "
                       "these figures describe those rows, not the complete result.")

    for period, domain in DOMAINS.items():
        if period in columns and all(_is_num(r.get(period)) for r in rows):
            present = {int(r[period]) for r in rows}
            missing = [p for p in domain if p not in present]
            if not missing:
                continue
            if sem.complete_domain == period:
                # The query generated every period: a missing one would be a bug, not a zero.
                out["zero_filled"] = True
            elif len(dims) == 1:
                out[f"missing_{period}s"] = missing
                out[f"missing_{period}s_note"] = (
                    f"no row for these {period}s in the result; that is not the same as zero "
                    "(the query may have filtered them out or there may be no data)")

    for c in columns:
        kind = sem.kind(c)
        if kind == "dimension":
            continue
        vals = [r.get(c) for r in rows if _is_num(r.get(c))]
        nulls = sum(1 for r in rows if r.get(c) is None)
        if not vals:
            continue
        hi = max((r for r in rows if _is_num(r.get(c))), key=lambda r: r[c])
        lo = min((r for r in rows if _is_num(r.get(c))), key=lambda r: r[c])
        entry: dict = {"kind": kind, "max": hi[c], "min": lo[c]}
        if label_col:
            entry["max_at"] = hi.get(label_col)
            entry["min_at"] = lo.get(label_col)
        if nulls:
            entry["null_rows"] = nulls
        if kind == "additive":
            entry["total"] = _round(sum(vals))
            entry["average"] = _round(sum(vals) / len(vals))
            entry["average_over"] = f"{len(vals)} rows present"
        elif kind == "ratio":
            cs = sem.columns.get(c)
            if cs and cs.numerator in columns and cs.denominator in columns:
                num = sum(r[cs.numerator] for r in rows if _is_num(r.get(cs.numerator)))
                den = sum(r[cs.denominator] for r in rows if _is_num(r.get(cs.denominator)))
                if den:
                    entry["overall"] = _round(cs.scale * num / den)
                    entry["overall_from"] = f"{cs.numerator} / {cs.denominator}"
            entry["note"] = "a ratio: never add these values up"
        else:
            entry["note"] = "not additive: never add these values up or average them"
        out[c] = entry
    return out


def percent_change(old: float | None, new: float | None) -> float | None:
    """(new - old) / old * 100, rounded to 1 decimal; None when undefined."""
    if old in (None, 0) or new is None:
        return None
    return round(100.0 * (new - old) / old, 1)
