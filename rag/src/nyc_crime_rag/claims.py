"""Typed, field-level claim provenance for written answers.

The answer model returns its text plus a list of structured claims; every figure in the text
must be bound to one of them, and each claim must point at one specific cell of the evidence:

    {"claim_type": "metric_value", "metric": "complaints", "value": 1245, "unit": "complaints",
     "dimensions": {"borough": "Brooklyn", "year": 2025},
     "evidence": {"query_id": "q_3f2a9c01de", "row_id": "r4", "column": "complaints"}}

A claim is checked field by field against that cell, never against the evidence as a whole:

* the reference must name the current query (or the code-built summary), an existing row and a
  metric column; anything else is rejected as malformed;
* the metric must be the referenced column, the value must equal the cell at the precision the
  claim writes it, and the unit must belong to the column's family (a count is not a percent,
  a percent is not a rate per 100,000 residents);
* every claimed dimension must agree with that row (or, for a dimension the result has no
  column for, with the question's resolved areas and period), so a value from one row can never
  support a claim about another row;
* in a two-period result (`earlier_period` / `later_period` label columns), each `earlier_*` /
  `later_*` figure belongs to its own period only: a "year" or period dimension must be that
  period's, never the other one, and a figure of both periods (the population, the percent
  change) takes no year at all;
* rates must reference a ratio column computed by the query (optionally with its numerator and
  denominator cells, which are then recomputed); forecasts must say whether they quote the
  prediction or the lower or upper bound, and the column must be that one;
* rankings are checked by recomputing the order of the rows (ties allowed), and are refused on
  a truncated or LIMITed result ordered the other way; comparisons check both sides
  independently and then the relation; periods are parsed and must lie inside the evidence
  period and the data coverage.

`bind_text` then checks the prose: each number in it must be a validated claim's value (at the
precision written) or come from the context (question, period, parameters, caveats, row labels),
and a number may not sit in a sentence that names a different area, year or category than the
row its claim points at. A one-period figure of a two-period result must also sit with its own
year: in the clause that names years (or, if the clause names none, the sentence), never with
only the other period's year ("1,683.6 in 2024" for the 2023 rate is rejected).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

MAX_CLAIMS = 40
CLAIM_TYPES = {"metric_value", "rate", "share", "change", "ranking", "comparison", "forecast",
               "period", "derived"}
DERIVED_ID = "derived"  # query_id of a derived figure (forecast arithmetic, quant.py)
# Claim types the data can never support: rejected by name.
UNSUPPORTED_TYPES = {"causal", "cause", "probability", "risk", "personal_risk", "safety",
                     "prediction_of_victimisation", "explanation"}
SUMMARY_ID = "summary"
_ID = re.compile(r"^q_[0-9a-f]{10}$")
_ROW = re.compile(r"^r\d{1,5}$")
_SAFE_KEY = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_SUMMARY_STATS = {"total", "average", "max", "min", "overall"}

# ── units ────────────────────────────────────────────────────────────────────────────────

_COUNT_UNITS = {"count", "complaints", "complaint", "arrests", "arrest", "shootings",
                "shooting", "incidents", "incident", "victims", "victim", "crimes", "crime",
                "records", "reports", "riders", "ridership", "rows", "felonies", "murders",
                "robberies", "burglaries", "homicides"}
_UNIT_ALIASES = {
    "percent": "percent", "%": "percent", "pct": "percent", "percentage": "percent",
    "percentage_points": "percent", "per_100k_residents": "per_100k",
    "per_100k": "per_100k", "per_100000_residents": "per_100k",
    "per 100,000 residents": "per_100k", "per_100000": "per_100k",
    "per_million_riders": "per_million_riders", "per million riders": "per_million_riders",
    "per_100_complaints": "per_100_complaints", "arrests per 100 complaints": "per_100_complaints",
    "residents": "residents", "population": "residents", "people": "residents",
    "persons": "residents", "inhabitants": "residents",
}


def unit_family(unit: Any) -> str | None:
    if not isinstance(unit, str):
        return None
    u = unit.strip().lower()
    if u in _UNIT_ALIASES:
        return _UNIT_ALIASES[u]
    u2 = re.sub(r"[\s-]+", "_", u)
    if u2 in _UNIT_ALIASES:
        return _UNIT_ALIASES[u2]
    if u2 in _COUNT_UNITS or u2.rstrip("s") in _COUNT_UNITS or u2.startswith("predicted"):
        return "count"
    return None


# Words that may qualify a count unit without changing what is counted ("reported complaints",
# "expected complaints"); a crime-type word must be the referenced row's own crime type.
_COUNT_QUALIFIERS = {"reported", "expected", "predicted", "forecast", "forecasted", "estimated",
                     "total", "previstas", "esperadas", "pronosticadas", "reportadas",
                     "estimadas"}
_PER_DAY = re.compile(r"\s*(?:/\s*day|(?:per|a|each)\s+day|daily|por\s+d[ií]a|al\s+d[ií]a|"
                      r"diarias?)$", re.IGNORECASE)
_CRIME_COLS = ("crime_type", "category", "offense", "law_category", "crime_category")


def _stem(w: str) -> str:
    return w[:-3] + "y" if w.endswith("ies") else w.rstrip("s")


def qualified_count_unit(unit: Any, row: dict | None, dims: list[str]) -> bool:
    """A count unit with qualifiers: "violent complaints", "expected complaints per day".
    "Per day" only on one row of a daily result (never on a total); a crime-type word only if
    it is the row's own crime type."""
    if not isinstance(unit, str) or len(unit) > 60:
        return False
    u = unit.strip().lower()
    per_day = _PER_DAY.search(u)
    if per_day:
        if row is None or not any(c in ("date", "target_date") for c in dims):
            return False
        u = u[:per_day.start()]
    words = re.findall(r"[a-záéíóúñ]+", u)
    if not words:
        return False
    spanish = words[0] in ("denuncias", "delitos", "denuncia", "delito")
    head, quals = (words[0], words[1:]) if spanish else (words[-1], words[:-1])
    if not (head in _COUNT_UNITS or _stem(head) in _COUNT_UNITS or spanish):
        return False
    own = set()
    if row is not None:
        for c in dims:
            if c in _CRIME_COLS and row.get(c) is not None:
                own |= {_stem(w) for w in norm(row[c]).split()}
    return all(q in _COUNT_QUALIFIERS or _stem(q) in own for q in quals)


def column_unit(column: str, kind: str) -> str:
    c = column.lower()
    if "per_100k" in c or "per_100000" in c:
        return "per_100k"
    if "per_million_riders" in c:
        return "per_million_riders"
    if "per_100_complaints" in c:
        return "per_100_complaints"
    if "pct" in c or "percent" in c or "share" in c:
        return "percent"
    if c in ("population", "residents"):
        return "residents"
    if kind == "ratio":
        return "ratio"
    return "count"


def forecast_role(column: str) -> str | None:
    c = column.lower()
    if c in ("low", "lower", "lower_bound") or c.endswith(("_low", "_lower")):
        return "lower"
    if c in ("high", "upper", "upper_bound") or c.endswith(("_high", "_upper")):
        return "upper"
    if c.startswith("predicted") or c in ("prediction", "forecast", "yhat"):
        return "prediction"
    return None


# ── numbers ──────────────────────────────────────────────────────────────────────────────

_NUM_TEXT = re.compile(r"^\s*([-\u2212]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-\u2212]?\d+(?:\.\d+)?)\s*"
                       r"(%|percent|million|thousand|k|m)?\s*$", re.IGNORECASE)
_SCALE = {"million": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}


def parse_value(v: Any) -> tuple[float, float] | None:
    """(value, tolerance) of a claimed value: half a unit of the last digit it writes."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return float(v), 0.5
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        s = repr(v)
        decimals = len(s.split(".")[1]) if "." in s and "e" not in s else 0
        return v, 0.5 * 10 ** -decimals + 1e-9
    if isinstance(v, str) and len(v) <= 40:
        m = _NUM_TEXT.match(v)
        if not m:
            return None
        digits = m.group(1).replace(",", "").replace("\u2212", "-")
        suffix = (m.group(2) or "").lower()
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        factor = _SCALE.get(suffix, 1.0)
        return float(digits) * factor, 0.5 * 10 ** -decimals * factor + 1e-9
    return None


def _close(a: float, b: float, tol: float) -> bool:
    return math.isclose(a, b, abs_tol=tol)


# ── dimension values ─────────────────────────────────────────────────────────────────────

_AREA_KEYS = {"area", "borough", "neighborhood", "neighbourhood", "precinct", "council_district",
              "place", "nta_name", "area_name", "precinct_name", "council_district_name",
              "location", "station_complex"}
_DATE_COLS = ("date", "week_end", "week_start", "target_date", "period", "process_date")
SIDES = ("earlier", "later")  # the two periods of a comparison result


def norm(v: Any) -> str:
    s = str(v).strip().lower()
    s = re.sub(r"^the\s+", "", s)
    s = re.sub(r"\bprecinct\s+", "", s)
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s)
    s = re.sub(r"[^\w]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _same(claimed: Any, actual: Any) -> bool:
    if actual is None:
        return False
    a, c = norm(actual), norm(claimed)
    if a == c:
        return True
    # "Bedford-Stuyvesant (West)" may be written without the qualifier, never the reverse.
    return norm(re.sub(r"\s*\(.*?\)\s*", " ", str(actual))) == c


def _year_of(v: Any) -> int | None:
    if isinstance(v, int) and 1900 <= v <= 2100:
        return v
    m = re.match(r"^(\d{4})(-\d{2})?(-\d{2})?", str(v))
    return int(m.group(1)) if m else None


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def period_bounds(text: str | None) -> tuple[dt.date, dt.date] | None:
    if not text:
        return None
    found = _DATE.findall(text)
    if len(found) >= 2:
        try:
            return dt.date.fromisoformat(found[0]), dt.date.fromisoformat(found[-1])
        except ValueError:
            return None
    return None


def parse_period_value(v: Any, end: bool) -> dt.date | None:
    """2025 / "2025" / "2025-06" / "2025-06-30" -> a date (the first or the last day)."""
    s = str(v).strip() if v is not None else ""
    try:
        if re.fullmatch(r"\d{4}", s):
            return dt.date(int(s), 12, 31) if end else dt.date(int(s), 1, 1)
        if re.fullmatch(r"\d{4}-\d{2}", s):
            y, m = map(int, s.split("-"))
            first = dt.date(y, m, 1)
            if not end:
                return first
            nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
            return nxt - dt.timedelta(days=1)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return dt.date.fromisoformat(s)
    except ValueError:
        return None
    return None


# ── the evidence view claims are checked against ────────────────────────────────────────


def query_id(query: str | None, params: dict | None) -> str:
    raw = json.dumps({"q": query or "", "p": params or {}}, sort_keys=True, default=str)
    return "q_" + hashlib.sha256(raw.encode()).hexdigest()[:10]


@dataclass
class Table:
    """The rows of one evidence packet, addressable by stable row ids."""
    qid: str
    columns: list[str]
    rows: list[dict]
    kinds: dict[str, str]
    semantics: dict[str, dict]
    summary: dict
    truncated: bool
    limited: bool  # the query itself LIMITs a ranking (a top-N list)
    entities: list[str] = field(default_factory=list)
    crime_types: list[str] = field(default_factory=list)
    period: tuple[dt.date, dt.date] | None = None
    data_through: dt.date | None = None
    # Two-period results: the period ("earlier"/"later") each one-period column belongs to.
    sides: dict[str, str] = field(default_factory=dict)
    # Derived figures by id (forecast arithmetic computed by code from full-precision values).
    derived: dict[str, dict] = field(default_factory=dict)

    @property
    def comparison(self) -> bool:
        return all(f"{s}_period" in self.columns and self.kinds.get(f"{s}_period") == "dimension"
                   for s in SIDES)

    def side_window(self, row: dict, col: str) -> tuple[str, tuple[dt.date, dt.date] | None] | None:
        """(side, its window in this row) for a one-period column; None for other columns."""
        side = self.sides.get(col)
        if side is None:
            return None
        return side, period_bounds(str(row.get(f"{side}_period") or ""))

    @classmethod
    def from_evidence(cls, ev) -> Table:
        cols = (ev.semantics or {}).get("columns", {}) or {}
        kinds = {c: (cols.get(c) or {}).get("kind", "non_additive") for c in ev.columns}
        through = None
        m = re.search(r"data through (\d{4}-\d{2}-\d{2})", ev.data_version or "")
        if m:
            through = dt.date.fromisoformat(m.group(1))
        table = cls(query_id(ev.query, ev.params), list(ev.columns), list(ev.rows), kinds, cols,
                    dict(ev.summary or {}), bool(ev.truncated),
                    _cut_short(ev),
                    list(ev.entities), [str(t) for t in ev.crime_types],
                    period_bounds(ev.period), through)
        table.derived = {d["id"]: d for d in (getattr(ev, "derived", None) or [])
                         if isinstance(d, dict) and isinstance(d.get("id"), str)}
        if table.comparison:
            table.sides = {c: c.split("_", 1)[0] for c in table.columns
                           if c.startswith(("earlier_", "later_"))
                           and not c.endswith("_period") and kinds.get(c) != "dimension"}
        return table

    def row(self, row_id: str) -> dict | None:
        if not isinstance(row_id, str) or not _ROW.match(row_id):
            return None
        i = int(row_id[1:])
        return self.rows[i] if i < len(self.rows) else None

    def dims(self) -> list[str]:
        return [c for c in self.columns if self.kinds.get(c) == "dimension"]

    def label(self, row: dict) -> Any:
        named = [c for c in self.dims() if isinstance(row.get(c), str)]
        return row.get((named or self.dims() or [None])[0]) if (named or self.dims()) else None


# ── claim validation ─────────────────────────────────────────────────────────────────────


def _cut_short(ev) -> bool:
    """Did the query's own LIMIT leave rows out? Fewer rows than the limit are all there are."""
    limits = re.findall(r"\bLIMIT\b\s*(\d+)?", ev.query or "", re.IGNORECASE)
    return bool(limits) and not (limits[-1] and len(ev.rows) < int(limits[-1]) and (ev.row_count or 0) < int(limits[-1]))


@dataclass
class Checked:
    claim: dict
    values: list[tuple[float, float]]  # values the text may quote for this claim
    rows: list[dict]  # rows it is bound to (for sentence-level binding)
    labels: set[str]  # dimension values bound to it (normalised)
    unit: str = ""
    years: set[int] = field(default_factory=set)  # one-period figures: the years of its period


class ClaimError(ValueError):
    pass


def _str_ok(v: Any, n: int = 120) -> bool:
    return isinstance(v, str) and 0 < len(v) <= n and "\n" not in v


def _ref(table: Table, ev_ref: Any) -> tuple[dict | None, str, str]:
    """-> (row or None for the summary, row_id, column); raises on a malformed reference."""
    if not isinstance(ev_ref, dict) or set(ev_ref) - {"query_id", "row_id", "column"}:
        raise ClaimError("malformed evidence reference")
    q, r, c = ev_ref.get("query_id"), ev_ref.get("row_id"), ev_ref.get("column")
    if not (_str_ok(q, 20) and _str_ok(r, 60) and _str_ok(c, 60)):
        raise ClaimError("malformed evidence reference")
    if q == SUMMARY_ID:
        if r not in table.summary or not isinstance(table.summary.get(r), dict) \
                or c not in _SUMMARY_STATS or c not in table.summary[r]:
            raise ClaimError(f"no summary figure {r}.{c}")
        return None, r, c
    if not _ID.match(q) or q != table.qid:
        raise ClaimError("evidence reference names a query that is not part of this answer")
    row = table.row(r)
    if row is None:
        raise ClaimError(f"evidence reference names a row that does not exist ({r})")
    if c not in table.columns:
        raise ClaimError(f"evidence reference names a column that does not exist ({c})")
    if table.kinds.get(c) == "dimension":
        raise ClaimError(f"{c} is a label, not a figure")
    return row, r, c


def _years(window: tuple[dt.date, dt.date] | None) -> set[int]:
    return set(range(window[0].year, window[1].year + 1)) if window else set()


def _check_period_dimension(table: Table, k: str, val: Any, row: dict, col: str) -> bool:
    """Period dimensions of a claim on a two-period result. True if `k` was one of them.

    A one-period figure (earlier_* / later_*) takes only its own period: its year, its own
    period label, or dates inside its window. A figure of both periods takes none.
    """
    period_keys = ("year", "period", "date", "month", *(f"{s}_period" for s in SIDES))
    if not table.comparison or k not in period_keys:
        return False
    sw = table.side_window(row, col)
    if sw is None:
        raise ClaimError(f"{col} is not one period's figure: give it no year or period")
    side, window = sw
    if k.endswith("_period") and k != "period":
        if k != f"{side}_period":
            raise ClaimError(f"{col} is a figure of the {side} period, not the "
                             f"{k.split('_', 1)[0]} period")
        if not _same(val, row.get(k)):
            raise ClaimError(f"{_key_label(k)}={val} does not match the referenced row")
        return True
    if window is None:
        raise ClaimError(f"the {side} period of that row is unknown")
    if k == "year":
        if _year_of(val) not in _years(window):
            raise ClaimError(f"{col} is the {side} period's figure "
                             f"({window[0].isoformat()} to {window[1].isoformat()}), not {val}")
        return True
    span = period_bounds(str(val)) if " to " in str(val) else None
    d0, d1 = span or (parse_period_value(val, False), parse_period_value(val, True))
    if not (d0 and d1 and window[0] <= d0 and d1 <= window[1]):
        raise ClaimError(f"{k}={val} is not inside the {side} period of {col}")
    return True


def _key_label(k: str) -> str:
    return k.replace("_", " ")


def _check_dimensions(table: Table, dims: Any, row: dict | None, summary_ref: tuple | None,
                      col: str | None = None) -> set[str]:
    """Every claimed dimension must agree with the bound row (or the question's context)."""
    if dims is None:
        dims = {}
    if not isinstance(dims, dict) or len(dims) > 8:
        raise ClaimError("malformed dimensions")
    labels: set[str] = set()
    for key, val in dims.items():
        if not (isinstance(key, str) and _SAFE_KEY.match(key)) or \
                not isinstance(val, str | int | float) or isinstance(val, bool) or \
                (isinstance(val, str) and not _str_ok(val)):
            raise ClaimError("malformed dimensions")
        k = key.lower()
        if row is not None and col is not None and _check_period_dimension(table, k, val, row,
                                                                           col):
            labels.add(norm(val))
            continue
        if row is not None:
            if k in table.columns and table.kinds.get(k) == "dimension":
                if k in _DATE_COLS and _same_written_date(val, row.get(k)):
                    labels.add(norm(row.get(k)))
                    continue
                if not _same(val, row.get(k)):
                    raise ClaimError(f"{key}={val} does not match the referenced row "
                                     f"({key}={row.get(k)})")
                labels.add(norm(val))
                continue
            if k == "year":
                years = {y for c in table.dims() if c in ("year", *_DATE_COLS)
                         for y in [_year_of(row.get(c))] if y}
                if years:
                    if _year_of(val) not in years:
                        raise ClaimError(f"year {val} does not match the referenced row")
                    labels.add(norm(val))
                    continue
            if k in _AREA_KEYS:
                area_cols = [c for c in table.dims() if c in _AREA_KEYS]
                if area_cols:
                    if not any(_same(val, row.get(c)) for c in area_cols):
                        raise ClaimError(f"{key}={val} does not match the referenced row")
                    labels.add(norm(val))
                    continue
        elif summary_ref is not None:
            col, stat = summary_ref
            entry = table.summary.get(col, {})
            if stat in ("max", "min") and (k in _AREA_KEYS or k in table.columns):
                at = entry.get(f"{stat}_at")
                if not _same(val, at):
                    raise ClaimError(f"the {stat} of {col} is at {at}, not {val}")
                labels.add(norm(val))
                continue
        # A dimension the result has no column for: it must be the question's own context.
        if k in _AREA_KEYS:
            if not any(_same(val, e) or norm(val) in norm(e) for e in table.entities):
                raise ClaimError(f"{key}={val} is not an area of this question")
        elif k == "year":
            y = _year_of(val)
            if not (y and table.period and table.period[0].year <= y <= table.period[1].year):
                raise ClaimError(f"year {val} is outside the evidence period")
        elif k in ("crime_type", "offense", "category"):
            if not any(_same(val, t) for t in table.crime_types):
                raise ClaimError(f"crime type {val} is not part of this question")
        elif k in ("period", "date", "month", "week_end"):
            d0, d1 = parse_period_value(val, False), parse_period_value(val, True)
            if not (d0 and d1 and table.period and table.period[0] <= d0
                    and d1 <= table.period[1] + dt.timedelta(days=0)):
                raise ClaimError(f"{key}={val} is outside the evidence period")
        else:
            raise ClaimError(f"unknown dimension {key}")
        labels.add(norm(val))
    return labels


def _check_value(table: Table, claim: dict, row: dict | None, col: str, stat: str | None
                 ) -> tuple[float, float]:
    parsed = parse_value(claim.get("value"))
    if parsed is None:
        raise ClaimError("value is missing or not a number")
    value, tol = parsed
    if row is not None:
        actual = row.get(col)
    else:
        if stat in ("total", "average") and table.truncated:
            raise ClaimError("a total or average over a truncated result is not complete")
        actual = table.summary[col].get(stat)
    if actual is None:
        raise ClaimError(f"{col} is missing (null) for that row; a missing value is not zero")
    if isinstance(actual, bool) or not isinstance(actual, int | float):
        raise ClaimError(f"{col} is not numeric")
    if not _close(value, float(actual), tol):
        raise ClaimError(f"{col} is {actual}, not {claim.get('value')}")
    # The prose is later matched against the cell itself, at the precision the prose writes.
    return float(actual), tol


def _check_unit(claim: dict, col: str, kind: str, expect: set[str] | None = None,
                row: dict | None = None, dims: list[str] | None = None) -> str:
    fam, col_fam = unit_family(claim.get("unit")), column_unit(col, kind)
    if fam is None and qualified_count_unit(claim.get("unit"), row, dims or []):
        fam = "count"
    if fam is None:
        raise ClaimError(f"unknown unit {claim.get('unit')!r}")
    if fam != col_fam and not (col_fam == "ratio" and fam not in ("count", "residents")):
        raise ClaimError(f"{col} is measured in {col_fam}, not {fam}")
    if expect and fam not in expect:
        raise ClaimError(f"a {claim.get('claim_type')} claim cannot be in {fam}")
    return fam


def _metric_ok(claim: dict, col: str) -> None:
    m = claim.get("metric")
    if not _str_ok(m, 60) or (norm(m).replace(" ", "_") != col.lower()
                              and norm(m) != norm(col)):
        raise ClaimError(f"metric {m!r} is not the referenced column {col}")


def _value_claim(table: Table, claim: dict, expect_units: set[str] | None = None) -> Checked:
    row, rid, col = _ref(table, claim.get("evidence"))
    stat = None
    if row is None:
        stat, col = col, rid  # summary refs: row_id names the column, column names the stat
    kind = table.kinds.get(col, "non_additive")
    _metric_ok(claim, col)
    role = forecast_role(col)
    ctype = claim.get("claim_type")
    if role in ("lower", "upper") and ctype != "forecast":
        raise ClaimError(f"{col} is a forecast {role} bound; say so with claim_type forecast")
    if ctype == "forecast":
        bound = claim.get("bound", "prediction")
        if bound not in ("prediction", "lower", "upper"):
            raise ClaimError("forecast bound must be prediction, lower or upper")
        if role != bound:
            raise ClaimError(f"{col} is not the forecast {bound}")
    if ctype in ("rate", "share") and kind != "ratio":
        raise ClaimError(f"{col} is not a computed rate or share")
    unit = _check_unit(claim, col, kind, expect_units, row, table.dims())
    value, tol = _check_value(table, claim, row, col, stat)
    labels = _check_dimensions(table, claim.get("dimensions"), row, (col, stat) if stat else None,
                               col if row is not None else None)
    if ctype == "rate" and (claim.get("numerator") or claim.get("denominator")):
        _check_rate_parts(table, claim, col, value, tol)
    bound_rows = [row] if row is not None else []
    years: set[int] = set()
    if row is not None:
        labels |= {norm(row[c]) for c in table.dims() if row.get(c) is not None}
        sw = table.side_window(row, col)
        if sw is not None:
            years = _years(sw[1])
    elif stat in ("max", "min") and table.summary[col].get(f"{stat}_at") is not None:
        labels.add(norm(table.summary[col][f"{stat}_at"]))
    return Checked(claim, [(value, tol)], bound_rows, labels, unit, years)


def _check_rate_parts(table: Table, claim: dict, col: str, value: float, tol: float) -> None:
    sem = table.semantics.get(col) or {}
    num_ref, den_ref = claim.get("numerator"), claim.get("denominator")
    nrow, _, ncol = _ref(table, num_ref)
    drow, _, dcol = _ref(table, den_ref)
    if nrow is None or drow is None or nrow is not drow:
        raise ClaimError("a rate's numerator and denominator must come from its own row")
    if sem.get("numerator") and (ncol, dcol) != (sem.get("numerator"), sem.get("denominator")):
        raise ClaimError(f"{col} is {sem.get('numerator')} / {sem.get('denominator')}")
    num, den = nrow.get(ncol), drow.get(dcol)
    if not isinstance(num, int | float) or not isinstance(den, int | float) or not den:
        raise ClaimError("the rate's numerator or denominator is missing")
    scale = float(sem.get("scale") or 1.0)
    if not _close(value, scale * num / den, max(tol, 0.05)):
        raise ClaimError(f"{ncol} / {dcol} does not give {value}")


def _ranking(table: Table, claim: dict) -> Checked:
    row, _rid, col = _ref(table, claim.get("evidence"))
    if row is None:
        raise ClaimError("a ranking must reference the ranked row")
    _metric_ok(claim, col)
    direction = claim.get("direction")
    if direction not in ("highest", "lowest"):
        raise ClaimError("ranking direction must be highest or lowest")
    pos = claim.get("position")
    if not isinstance(pos, int) or isinstance(pos, bool) or not 1 <= pos <= len(table.rows):
        raise ClaimError("ranking position must be a row position")
    entity = claim.get("entity")
    if not _str_ok(entity) or not any(_same(entity, row.get(c)) for c in table.dims()):
        raise ClaimError(f"the referenced row is not {entity!r}")
    if forecast_role(col) in ("lower", "upper"):
        raise ClaimError("forecast bounds are not ranked")
    vals = [r.get(col) for r in table.rows]
    if any(not isinstance(v, int | float) or isinstance(v, bool) for v in vals):
        raise ClaimError(f"{col} has missing values; a ranking over them is not reliable")
    desc = direction == "highest"
    in_order = all((a >= b) if desc else (a <= b) for a, b in itertools.pairwise(vals))
    reversed_order = all((a <= b) if desc else (a >= b)
                         for a, b in itertools.pairwise(vals))
    if (table.truncated or table.limited) and not in_order:
        what = "truncated" if table.truncated else "a top-N list ordered the other way"
        raise ClaimError(f"the result is {what}: it cannot say which is {direction} overall")
    if reversed_order and not in_order and table.limited:
        raise ClaimError("ranking reversal: the list is ordered the other way")
    v = row[col]
    better = sum(1 for x in vals if (x > v if desc else x < v))
    ties = sum(1 for x in vals if x == v)
    if not better + 1 <= pos <= better + ties:
        raise ClaimError(f"{entity} is number {better + 1} by {direction} {col}, not {pos}")
    labels = {norm(row[c]) for c in table.dims() if row.get(c) is not None}
    vt = parse_value(claim.get("value")) if "value" in claim else None
    values = []
    if vt:
        if not _close(vt[0], float(v), vt[1]):
            raise ClaimError(f"{col} is {v}, not {claim.get('value')}")
        values.append((float(v), vt[1]))
    return Checked(claim, values, [row], labels)


_RELATION = {"higher": 1, "more": 1, "greater": 1, "lower": -1, "fewer": -1, "less": -1,
             "equal": 0, "same": 0}


def _comparison(table: Table, claim: dict) -> Checked:
    rel = claim.get("relation")
    if not isinstance(rel, str) or rel not in _RELATION:  # a list or object is not a relation
        raise ClaimError("comparison relation must be higher, lower or equal")
    sides = []
    for side in ("left", "right"):
        part = claim.get(side)
        if not isinstance(part, dict):
            raise ClaimError(f"comparison {side} side is missing")
        if part.get("claim_type", "metric_value") not in ("metric_value", "rate", "share",
                                                          "forecast", "change"):
            raise ClaimError(f"comparison {side} side has an unsupported claim type")
        part = {"claim_type": "metric_value", **part}
        _shape(part)
        try:
            sides.append(_value_claim(table, part))
        except ClaimError as e:
            raise ClaimError(f"comparison {side} side: {e}") from None
    (l_val, _), (r_val, _) = sides[0].values[0], sides[1].values[0]
    if sides[0].unit != sides[1].unit:
        raise ClaimError("a comparison must compare figures in the same unit")
    if sides[0].rows and sides[1].rows and sides[0].rows[0] is sides[1].rows[0]:
        raise ClaimError("both sides of the comparison point at the same row")
    sign = (l_val > r_val) - (l_val < r_val)
    if sign != _RELATION[rel]:
        raise ClaimError(f"{l_val:g} is not {rel} than {r_val:g}")
    return Checked(claim, sides[0].values + sides[1].values, sides[0].rows + sides[1].rows,
                   sides[0].labels | sides[1].labels, sides[0].unit,
                   sides[0].years | sides[1].years if sides[0].years and sides[1].years else set())


def _period(table: Table, claim: dict) -> Checked:
    start = parse_period_value(claim.get("start"), False)
    end = parse_period_value(claim.get("end"), True)
    if not start or not end or start > end:
        raise ClaimError("period must have a valid start and end")
    if start < dt.date(2006, 1, 1) or (table.data_through and end > table.data_through):
        raise ClaimError("period is outside the data coverage")
    if table.period and not (table.period[0] <= start and end <= table.period[1]):
        raise ClaimError(f"period {claim.get('start')} to {claim.get('end')} is not the "
                         f"evidence period")
    vals = [(float(d.year), 0.0) for d in (start, end)]
    return Checked(claim, vals, [], set())


def _shape(claim: Any) -> None:
    if not isinstance(claim, dict):
        raise ClaimError("a claim must be an object")
    allowed = {"claim_type", "metric", "value", "unit", "dimensions", "evidence", "numerator",
               "denominator", "bound", "entity", "position", "direction", "relation", "left",
               "right", "start", "end"}
    extra = set(claim) - allowed
    if extra:
        raise ClaimError("unexpected claim fields: " + ", ".join(sorted(map(str, extra))[:4]))


def _derived(table: Table, claim: dict) -> Checked:
    """A figure computed from other cells (a total or mean of daily point forecasts): the
    derived entry is recomputed from its source cells, the source cells are checked against the
    rows shown (point forecasts only, never a low/high bound), and the claimed value must be
    the full-precision result at the precision written."""
    from nyc_crime_rag import quant  # local: quant has no dependency on this module

    ref = claim.get("evidence")
    if not isinstance(ref, dict) or set(ref) - {"query_id", "row_id", "column"} \
            or ref.get("query_id") != DERIVED_ID:
        raise ClaimError("a derived claim must reference a derived figure")
    entry = table.derived.get(ref.get("row_id")) if isinstance(ref.get("row_id"), str) else None
    if entry is None:
        raise ClaimError("the derived figure it names does not exist")
    col = entry.get("source_field")
    if ref.get("column") != col or forecast_role(str(col)) != "prediction":
        raise ClaimError("derived figures come from the point forecast only, never a bound")
    problems = quant.verify(entry, table.rows)
    if problems:
        raise ClaimError("derived figure failed its check: " + problems[0])
    if claim.get("metric") not in (None, col, entry.get("operation")):
        raise ClaimError(f"metric {claim.get('metric')!r} is not the derived {col}")
    parsed = parse_value(claim.get("value"))
    if parsed is None:
        raise ClaimError("value is missing or not a number")
    value, tol = parsed
    actual = float(entry["value"])
    if not _close(value, actual, tol):
        raise ClaimError(f"the {entry.get('operation')} is {entry.get('display')}, not "
                         f"{claim.get('value')}")
    labels = {norm(x) for x in (entry.get("area"), entry.get("crime_type")) if x}
    return Checked(claim, [(actual, tol)], [], labels, str(entry.get("unit") or ""))


def check_claim(table: Table, claim: Any) -> Checked:
    _shape(claim)
    ctype = claim.get("claim_type")
    if isinstance(ctype, str) and ctype.lower() in UNSUPPORTED_TYPES:
        raise ClaimError(f"{ctype} claims cannot be supported by reported-crime data")
    if ctype not in CLAIM_TYPES:
        raise ClaimError(f"unknown claim type {ctype!r}")
    if ctype == "ranking":
        return _ranking(table, claim)
    if ctype == "comparison":
        return _comparison(table, claim)
    if ctype == "period":
        return _period(table, claim)
    if ctype == "derived":
        return _derived(table, claim)
    if ctype == "share":
        return _value_claim(table, claim, {"percent"})
    if ctype == "rate":
        return _value_claim(table, claim, {"per_100k", "per_million_riders",
                                           "per_100_complaints", "percent"})
    if ctype == "change":
        return _value_claim(table, claim, {"percent", "count"})
    return _value_claim(table, claim)


def check_claims(table: Table, claims: Any) -> tuple[list[Checked], list[str]]:
    if claims is None:
        return [], []
    if not isinstance(claims, list):
        return [], ["claims must be a list"]
    if len(claims) > MAX_CLAIMS:
        return [], [f"too many claims ({len(claims)} > {MAX_CLAIMS})"]
    ok, problems = [], []
    for i, c in enumerate(claims):
        try:
            ok.append(check_claim(table, c))
        except ClaimError as e:
            problems.append(f"claim {i + 1}: {e}")
    return ok, problems


# ── binding the prose to the claims ──────────────────────────────────────────────────────

_TEXT_NUMBER = re.compile(
    r"(?<![\w.])([-\u2212]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-\u2212]?\d+(?:\.\d+)?)\s*"
    r"(%|percent|million|thousand)?", re.IGNORECASE)
# Denominators of a rate, allowed only inside a unit expression ("per 100,000 residents",
# "per 1 million riders", "arrests per 100 complaints"): never as figures on their own.
_UNITS = {100.0, 1000.0, 100000.0, 1000000.0}
_PER = re.compile(r"(?:\bper|\bpor(?:\s+cada)?)\s+$", re.IGNORECASE)
_UNIT_TAIL = re.compile(
    r"^(k\b)?\s*(residents?|people|persons|population|inhabitants|riders?|complaints?|"
    r"residentes|habitantes|personas|pasajeros|denuncias)\b", re.IGNORECASE)
# A numbered Markdown list marker ("1. ", "2) " at the start of a line).
_LIST_MARKER = re.compile(r"(?m)^[ \t]*(\d{1,2})[.)][ \t]+(?=\S)")
# A count of result rows, said as such ("6 rows", "12 results").
_ROW_COUNT_TAIL = re.compile(r"^\s*(rows?|results?|records?|filas|resultados|registros)\b",
                             re.IGNORECASE)
# A spelled zero is a figure too ("zero robberies"): it needs a claim like "0".
_ZERO_WORD = re.compile(r"\b(zero|cero)\b", re.IGNORECASE)
_UP = re.compile(r"\b(rose|rise|risen|increase[sd]?|up|grew|grown|higher|more|climbed|jumped|"
                 r"subi[oó]|aument\w*)\b")
_DOWN = re.compile(r"\b(fell|fall|fallen|drop(ped)?|decline[sd]?|decrease[sd]?|down|lower|fewer|"
                   r"less|bajaron|baj[oó]|disminu\w*|cay[oó]|cayeron)\b")


_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_YEAR_WORD = re.compile(r"(?<![\d,.])((?:19|20)\d{2})(?!\d|[,.]\d)")
# Where one period's figure ends and the other's begins in a sentence comparing two periods.
_CLAUSE = re.compile(r";|:|\bfrom\b|\bto\b|\bversus\b|\bvs\b\.?|\bcompared\s+(?:with|to)\b|"
                     r"\bwhile\b|\bwhereas\b|\bagainst\b|\bthan\b|\bdesde\b|\bhasta\b|"
                     r"\bfrente\s+a\b|\bmientras\b", re.IGNORECASE)


def _years_near(text: str, pos: int, span: tuple[int, int]) -> set[int]:
    """Years written in the clause around `pos`, or in its sentence if the clause has none."""
    s0, s1 = span
    cuts = [s0] + [s0 + m.end() for m in _CLAUSE.finditer(text[s0:s1])] + [s1]
    c0 = max(c for c in cuts if c <= pos)
    c1 = min((c for c in cuts if c > pos), default=s1)
    clause = {int(y) for y in _YEAR_WORD.findall(_blank_dates(text[c0:c1]))}
    return clause or {int(y) for y in _YEAR_WORD.findall(_blank_dates(text[s0:s1]))}


_MONTH_NUM = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4,
    "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12, "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5,
    "junio": 6, "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12}
_MON_RX = "|".join(sorted(_MONTH_NUM, key=len, reverse=True))
# "December 17", "Dec. 17th, 2026", "17 December 2026", "17 de diciembre de 2026"
_WRITTEN_DATE = re.compile(
    r"\b(?:(?P<m1>" + _MON_RX + r")\.?\s+(?P<d1>[0-3]?\d)(?:st|nd|rd|th)?\b(?:,?\s+(?P<y1>(?:19|20)\d{2}))?"
    r"|(?P<d2>[0-3]?\d)(?:st|nd|rd|th)?\s+(?:of\s+|de\s+)?(?P<m2>" + _MON_RX
    + r")\b(?:,?\s+(?:de\s+)?(?P<y2>(?:19|20)\d{2}))?)", re.IGNORECASE)
# Two dates joined as a range ("2026-12-17 to 2026-12-24"): a period, not one row's date.
_DATE_TOKEN = r"(?:\d{4}-\d{2}-\d{2}|(?:" + _MON_RX + r")\.?\s+[0-3]?\d(?:st|nd|rd|th)?(?:,?\s+\d{4})?" \
    r"|[0-3]?\d(?:st|nd|rd|th)?\s+(?:of\s+|de\s+)?(?:" + _MON_RX + r")(?:,?\s+(?:de\s+)?\d{4})?)"
_DATE_RANGE = re.compile(r"(?:between\s+|from\s+|del?\s+|entre\s+)?" + _DATE_TOKEN
                         + r"\s*(?:-|–|to|through|until|and|al|a|hasta|y)\s*" + _DATE_TOKEN,
                         re.IGNORECASE)
# Clauses for date binding: the year clauses plus commas and "and" ("51.9 on Dec 17, and 53.8
# on Dec 18").
_DATE_CLAUSE = re.compile(_CLAUSE.pattern + r"|,\s|\band\b|\by\b", re.IGNORECASE)
_DAY_COUNT_TAIL = re.compile(r"^\s*-?\s*(days?|d[ií]as)\b", re.IGNORECASE)


def _written_dates(text: str) -> list[tuple[int, int, int | None, int, int]]:
    """(start, end, year or None, month, day) of every date in the text, ISO or in words.
    A lowercase "may" before a number is the verb, not May."""
    out = []
    for m in _ISO_DATE.finditer(text):
        out.append((m.start(), m.end(), int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in _WRITTEN_DATE.finditer(text):
        mon = m.group("m1") or m.group("m2")
        if mon == "may":
            continue
        day, year = int(m.group("d1") or m.group("d2")), m.group("y1") or m.group("y2")
        if 1 <= day <= 31:
            out.append((m.start(), m.end(), int(year) if year else None,
                        _MONTH_NUM[mon.lower()], day))
    return sorted(out)


def _same_written_date(val: Any, actual: Any) -> bool:
    """A date dimension written in words ("December 17", "Dec 17, 2026") that is exactly the
    row's date (its year, when written, must match too)."""
    try:
        d = actual if isinstance(actual, dt.date) else dt.date.fromisoformat(str(actual)[:10])
    except ValueError:
        return False
    found = _written_dates(str(val))
    if len(found) != 1 or found[0][0] != 0 or found[0][1] < len(str(val).strip()) - 1:
        return False
    _, _, y, mo, day = found[0]
    return (y in (None, d.year)) and (mo, day) == (d.month, d.day)


def _blank_dates(text: str) -> str:
    """Dates are one token: their month and day are not figures ("2024-12-31" or "December
    31, 2024" must not make "12" or "31" look like evidence). Each date keeps only its year."""
    text = _ISO_DATE.sub(lambda m: m.group(1) + " " * (len(m.group(0)) - 4), text)

    def blank(m: re.Match) -> str:
        if (m.group("m1") or m.group("m2")) == "may":
            return m.group(0)
        s = m.group(0)
        year = m.group("y1") or m.group("y2")
        cut = s.rfind(year) if year else -1
        head = re.sub(r"\d", " ", s[:cut] if year else s)
        return head + (s[cut:] if year else "")
    return _WRITTEN_DATE.sub(blank, text)


def _dates_near(text: str, pos: int, span: tuple[int, int],
                dates: list[tuple[int, int, int | None, int, int]]) -> list[tuple]:
    """Single dates (not ranges) written in the clause around `pos`."""
    s0, s1 = span
    masked = _ISO_DATE.sub(lambda m: "D" * len(m.group(0)), text[s0:s1])
    masked = _WRITTEN_DATE.sub(lambda m: "D" * len(m.group(0)), masked)
    cuts = [s0] + [s0 + m.end() for m in _DATE_CLAUSE.finditer(masked)] + [s1]
    c0 = max(c for c in cuts if c <= pos)
    c1 = min((c for c in cuts if c > pos), default=s1)
    ranges = [(s0 + m.start(), s0 + m.end()) for m in _DATE_RANGE.finditer(text[s0:s1])]
    return [d for d in dates if c0 <= d[0] < c1
            and not any(a <= d[0] < b for a, b in ranges)]


def _row_dates(c: Checked) -> set[dt.date]:
    out = set()
    for r in c.rows:
        for k in ("date", "target_date"):
            v = r.get(k)
            if v is None:
                continue
            try:
                out.add(v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v)[:10]))
            except ValueError:
                continue
    return out


def _period_days(ev) -> int | None:
    b = period_bounds(ev.period)
    return (b[1] - b[0]).days + 1 if b else None


def text_numbers(text: str) -> list[tuple[float, float, str, int]]:
    """(value, tolerance, raw, offset) for each number written in the text (dates count as
    their year only)."""
    out = []
    text = _blank_dates(text)
    for m in _TEXT_NUMBER.finditer(text):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        digits = raw.replace(",", "").replace("\u2212", "-")
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        factor = _SCALE.get(suffix, 1.0)
        out.append((float(digits) * factor, 0.5 * 10 ** -decimals * factor + 1e-9,
                    m.group(0).strip(), m.start()))
    out += [(0.0, 1e-9, m.group(0), m.start()) for m in _ZERO_WORD.finditer(text)]
    return sorted(out, key=lambda n: n[3])


def _unit_expression(text: str, raw: str, value: float, pos: int) -> bool:
    """The number is the denominator of a unit ("per 100,000 residents"), not a figure."""
    if not _PER.search(text[max(0, pos - 12):pos]):
        return False
    tail = _UNIT_TAIL.match(text[pos + len(raw):].lstrip())
    if not tail:
        return False
    scale = 1000.0 if tail.group(1) else 1.0
    return value * scale in _UNITS


def _list_markers(text: str) -> dict[int, int]:
    """offset -> n for numbered-list markers, only when the markers count 1, 2, 3, ... in
    order (a list, not a figure that happens to start a line)."""
    found = [(m.start(1), int(m.group(1))) for m in _LIST_MARKER.finditer(text)]
    if not found or [n for _, n in found] != list(range(1, len(found) + 1)):
        return {}
    return dict(found)


def context_numbers(ev, table: Table) -> set[float]:
    """Numbers the prose may use without a claim: the question, period, areas, parameters,
    caveats, row labels and counts. Result figures are NOT in here: they need a claim."""
    blob = " ".join([ev.question, ev.period or "", ev.data_version or "",
                     " ".join(ev.entities), json.dumps(ev.params, default=str),
                     " ".join(ev.caveats), json.dumps(ev.extra, default=str)])
    for k, v in (ev.summary or {}).items():
        if k.startswith("missing_") and isinstance(v, list):
            blob += " " + " ".join(map(str, v))
    for r in table.rows:
        for c in table.dims():
            if r.get(c) is not None:
                blob += f" {r.get(c)}"
    vals = {v for v, _, _, _ in text_numbers(blob)}
    # No blanket allowances: small integers, unit denominators and row counts are figures
    # unless bind_text finds them in a rank, a list marker, a unit expression or a row count.
    return vals | {abs(v) for v in vals}


def _sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?;])\s+(?=[A-Z(*\-])|\n+", text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def _is_change(claim: dict) -> bool:
    """A change figure: a "change" claim, or any claim on a percent-change column."""
    ref = claim.get("evidence") if isinstance(claim.get("evidence"), dict) else {}
    col = str(ref.get("column") if ref.get("query_id") != SUMMARY_ID else ref.get("row_id"))
    return claim.get("claim_type") == "change" or "percent_change" in col.lower()


def bind_text(text: str, checked: list[Checked], ev, table: Table,
              notes: list | None = None) -> list[str]:
    """Problems with the prose: numbers no claim or context supports, or a figure placed in a
    sentence about a different area/year/category than the row its claim points at.

    `notes`, if given, receives (problem kind, raw number, value, tolerance) for each rejected
    number; only diagnostics.fingerprint uses it, and keeps neither the number nor its value.
    """
    def note(kind: str, raw: str, value: float, tol: float) -> None:
        if notes is not None:
            notes.append((kind, raw, value, tol))

    problems: list[str] = []
    ctx = context_numbers(ev, table)
    qctx = {v for v, _, _, _ in text_numbers(" ".join([ev.question, *ev.caveats]))}
    labels_all = {norm(r[c]) for r in table.rows for c in table.dims()
                  if r.get(c) is not None and len(norm(r[c])) >= 3}
    unbound, misplaced = [], []
    spans = _sentences(text)
    ordered = bool(re.search(r"\bORDER\s+BY\b", ev.query or "", re.IGNORECASE))
    positions = {}  # label -> 1-based row position in an ordered result
    for i, r in enumerate(table.rows):
        for c in table.dims():  # the row's own labels (areas, categories), not its periods
            if c in ("year", *_DATE_COLS) or c.endswith("_period"):
                continue
            if r.get(c) is not None and len(norm(r[c])) >= 3:
                positions.setdefault(norm(r[c]), i + 1)
    markers = _list_markers(text)
    starts = {m.start(1) for m in _LIST_MARKER.finditer(text)}  # every line-start "N." / "N)"
    row_counts = {float(len(table.rows)), float(ev.row_count)}
    period_days = _period_days(ev)
    written = _written_dates(text)
    for value, tol, raw, pos in text_numbers(text):
        pct = raw.endswith("%") or raw.lower().endswith("percent")
        s0, s1 = next(((a, b) for a, b in spans if a <= pos <= b), (0, len(text)))
        if pos in starts:
            # "2. Borough Park": the sentence splitter cuts after "2.", so a line-start number
            # is read with its whole line.
            s0 = text.rfind("\n", 0, pos) + 1
            s1 = text.find("\n", pos) if "\n" in text[pos:] else len(text)
        segment = " " + norm(text[s0:s1]) + " "
        names_row = ordered and any(f" {lab} " in segment for lab in positions)
        if pos in markers and not names_row:
            continue  # a list marker; beside a row of an ordered result it is a rank (below)
        if _unit_expression(text, raw, value, pos):
            continue
        if value in row_counts and _ROW_COUNT_TAIL.match(text[pos + len(raw):]):
            continue
        if raw.isdigit() and value == period_days and _DAY_COUNT_TAIL.match(text[pos + len(raw):]):
            continue  # "over the 8 days": the length of the evidence period
        # A rank written beside its row ("| 2 | Windsor Terrace |", "2) Windsor Terrace"):
        # bound to the row the sentence names, and only if that row is in that position.
        if ordered and not pct and raw.isdigit() and value >= 1 and any(
                f" {lab} " in segment and p == value for lab, p in positions.items()):
            continue
        matches = [c for c in checked if any(_close(value, v, tol) for v, _ in c.values)]
        if not matches:
            # "fell by 10%" quotes the magnitude of a -10 change: allowed only if the sentence
            # says it fell (and not that it rose); otherwise the sign is lost.
            signed = [c for c in checked if _is_change(c.claim)
                      and any(v < 0 and _close(value, -v, tol) for v, _ in c.values)]
            s0, s1 = next(((a, b) for a, b in spans if a <= pos <= b), (0, len(text)))
            sentence = text[s0:s1].lower()
            if signed and (_UP.search(sentence) or not _DOWN.search(sentence)):
                misplaced.append(f"{raw} (a decrease written without its minus sign or a word "
                                 "saying it fell)")
                note("sign_lost", raw, value, tol)
                continue
            matches = signed
        if not matches:
            if pct or ("," in raw and 1900 <= abs(value) <= 2100):
                # "12%" or "2,025" is a figure, not a year or a label: only the question and
                # the caveats may supply it without a claim.
                ok = any(_close(value, a, tol) for a in qctx)
            else:
                ok = any(_close(value, a, tol) or _close(abs(value), a, tol) for a in ctx)
            if not ok:
                unbound.append(raw)
                note("unbound", raw, value, tol)
            continue
        if pct and not any(c.claim.get("claim_type") in ("share", "rate", "change", "comparison")
                           or unit_family(c.claim.get("unit")) == "percent" for c in matches):
            unbound.append(raw + " (written as a percentage, but the claim is not one)")
            note("percent_of_non_percent_claim", raw, value, tol)
            continue
        s0, s1 = next(((a, b) for a, b in spans if a <= pos <= b), (0, len(text)))
        sentence = " " + norm(text[s0:s1]) + " "
        named = {lab for lab in labels_all if f" {lab} " in sentence}
        if named and all(c.labels and not (c.labels & named) for c in matches):
            misplaced.append(f"{raw} (the sentence names {', '.join(sorted(named)[:3])}, but "
                             "its evidence is another row)")
            note("other_row", raw, value, tol)
            continue
        dated = [_row_dates(c) for c in matches]
        if matches and all(dated):
            # A row figure written beside a date must be that row's date ("51.9 on December
            # 19" for the December 17 row is rejected).
            near = _dates_near(text, pos, (s0, s1), written)
            if near and not any((y in (None, d.year)) and (mo, day) == (d.month, d.day)
                                for _, _, y, mo, day in near for ds in dated for d in ds):
                misplaced.append(f"{raw} (written beside another date than its row's)")
                note("other_date", raw, value, tol)
                continue
        if matches and all(c.years for c in matches):
            near = _years_near(_blank_dates(text), pos, (s0, s1))
            if near and all(not (c.years & near) for c in matches):
                misplaced.append(f"{raw} (written with {', '.join(map(str, sorted(near)))}, but "
                                 "it is the other period's figure)")
                note("other_period", raw, value, tol)
    if unbound:
        problems.append("numbers not bound to a validated claim: " + ", ".join(unbound[:8]))
    if misplaced:
        problems.append("figures attached to the wrong row: " + "; ".join(misplaced[:4]))
    if table.truncated and table.rows and not re.search(
            r"\b(first|only|capped|truncated|partial|sample|not (the )?complete|limited|top)\b",
            text, re.IGNORECASE):
        problems.append("the result was truncated but the answer does not say so")
    return problems


def evidence_index(ev) -> dict:
    """What the answer model is told about addressing evidence."""
    return {"query_id": query_id(ev.query, ev.params), "summary_id": SUMMARY_ID}
