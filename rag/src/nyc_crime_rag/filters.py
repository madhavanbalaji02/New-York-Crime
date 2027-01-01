"""The filters beside an answer: one set of typed values that is exactly one query.

`State` holds every limit of an answer as a value from a fixed list (or a date), never as text. It
is read from a turn that was answered (`of_turn`), not from what the planner wrote, and only when
turning it back into a query gives the same SQL with the same values. So the filters on the page are
the query that ran, or they are not shown.

A change comes back as a whole `State`. Every field is required and no other is accepted, so a
limit cannot go missing on the way without an error. `problem` compiles it before anything runs: a
combination no query can apply is refused with the compiler's own words. No model is involved.
"""

from __future__ import annotations

import csv
import datetime as dt
import re
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool, StrictInt

from nyc_crime_rag import areas as geo
from nyc_crime_rag import factual, labels, semantic
from nyc_crime_rag.compiler import (
    DATA_START,
    DEFAULT_TOP_N,
    MAX_AREAS,
    SHOT_THROUGH,
    Clarify,
    Compiled,
    Unsupported,
    compile_plan,
    plan_period,
)
from nyc_crime_rag.knowledge.lookup import _match
from nyc_crime_rag.scope import _ordinal

Records = Literal["complaints", "arrests", "victims", "suspects", "shootings", "people_shot"]
Measure = Literal["count", "rate", "share", "arrests_per_100"]
Kind = Literal["borough", "precinct", "council_district", "neighborhood"]
Split = Literal["year", "month", "day_of_week", "hour", "borough", "precinct", "neighborhood", "council_district",
                "crime_type", "crime_category", "law_category", "age_group", "sex", "race"]
CRIMES = (*semantic.CRIME_TYPES, *semantic.CATEGORIES)
MAX_ROWS = 50
EVERY_ROW = 1000  # more than there are areas of any kind
_LABEL = {"borough": "Borough", "precinct": "Precinct", "council_district": "CouncilDistrict", "neighborhood": "Neighborhood"}
_NAMED = {14: "Midtown South Precinct", 18: "Midtown North Precinct", 22: "Central Park Precinct"}


def _day(v: object) -> object:
    if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) or type(v) is dt.date:
        return v
    raise ValueError("a date is written YYYY-MM-DD")  # never a number of seconds or a time


Day = Annotated[dt.date, BeforeValidator(_day)]


class NotPossible(ValueError):
    """These filters cannot be answered together. The text is the reason, from our own words."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Area(_Strict):
    kind: Kind
    id: Annotated[str, Field(min_length=1, max_length=20)]  # "75", "QN0103", "Brooklyn"


class State(_Strict):
    """Every filter of one answer. No field has a default: what is not sent is an error."""

    records: Records
    measure: Measure
    areas: Annotated[list[Area], Field(max_length=MAX_AREAS)]
    together: StrictBool  # several areas: one total, or a figure for each
    left_out: Annotated[list[Area], Field(max_length=MAX_AREAS)]
    crimes: Annotated[list[Annotated[str, Field(max_length=60)]], Field(max_length=len(CRIMES))]
    severity: Literal["Felony", "Misdemeanor", "Violation"] | None
    completed: StrictBool | None
    subway: StrictBool
    start: Day
    end: Day
    sex: Literal["Female", "Male"] | None
    age: Literal["<18", "18-24", "25-44", "45-64", "65+"] | None
    split: Annotated[list[Split], Field(max_length=2)]
    compare_year: StrictInt | None  # the same dates of this year, beside the period
    order: Literal["most", "fewest"] | None
    rows: Annotated[StrictInt, Field(ge=1, le=MAX_ROWS)] | None


# ── areas by our own lists ───────────────────────────────────────────────────────────────


@lru_cache
def catalog() -> dict[str, dict[str, tuple[str, str]]]:
    """kind -> id -> (published name, borough)."""
    with open(labels._KNOWLEDGE / "nta_names.csv", newline="") as f:
        hoods = {r["code"]: (r["name"], r["borough"]) for r in csv.DictReader(f)}
    return {
        "borough": {b: (b, b) for b in geo.BOROUGHS},
        "precinct": {str(n): (_NAMED.get(n, f"{_ordinal(n)} Precinct"), b) for b, ns in geo.PRECINCTS.items() for n in ns},
        "council_district": {str(n): (f"Council District {n}", geo.boroughs_of(("council_district", n))[0])
                             for n in geo.COUNCIL_DISTRICTS},
        "neighborhood": hoods}


def name(a: Area) -> str | None:
    return catalog()[a.kind].get(a.id, (None,))[0]


def _place(a: Area, cut: bool = False) -> dict:
    ident = int(a.id) if a.kind in ("precinct", "council_district") else a.id
    m = _match(_LABEL[a.kind], ident, name(a), 1.0)
    return {"mentioned": m["name"], "primary": m, "candidates": [m], **({"cut": True} if cut else {})}


def places(s: State) -> list[dict]:
    return [_place(a) for a in s.areas] + [_place(a, cut=True) for a in s.left_out]


# ── filters to a plan, and back ──────────────────────────────────────────────────────────

_DATASET = {"complaints": "complaints", "arrests": "arrests", "victims": "demographics", "suspects": "demographics",
            "shootings": "shootings", "people_shot": "shootings"}
_METRIC = {"count": "count", "rate": "rate_per_100k", "share": "share", "arrests_per_100": "arrests_per_100_complaints"}


def start(ctx: dict) -> State:
    """All reported crime in the city in the latest full year: where a conversation with no answer yet begins."""
    y = int(ctx["latest_full_year"])
    return State(records="complaints", measure="count", areas=[], together=False, left_out=[], crimes=[], severity=None,
                 completed=None, subway=False, start=dt.date(y, 1, 1), end=dt.date(y, 12, 31), sex=None, age=None,
                 split=[], compare_year=None, order=None, rows=None)


def _limit(s: State) -> int | None:
    """The rows to return. The compiler cuts a ranked rate to ten unless told otherwise, and a list
    that is cut must say so: without a number in the filters, every row is returned."""
    cut = s.measure == "rate" and bool(s.split) and (s.split[0] in semantic.AREA_DIMENSIONS or s.order is not None)
    return s.rows or (EVERY_ROW if cut else None)


def to_plan(s: State, language: str = "en") -> dict:
    """The semantic plan these filters are. Every field of `State` is used here or in `places`."""
    ds, rate = _DATASET[s.records], s.measure == "rate"
    plan = {**semantic.SemanticFields().model_dump(), **semantic.DerivedFields().model_dump(),
            "intent": "data", "dataset": ds, "metric": _METRIC[s.measure], "dimensions": list(s.split),
            "about_arrests": ds == "arrests", "about_people": ds == "demographics", "other_dataset": ds == "shootings",
            "places": [name(a) for a in s.areas], "buildings": [], "cut_places": [name(a) for a in s.left_out],
            "area_mode": "together" if s.together else "each", "crime_types": list(s.crimes), "law_category": s.severity,
            "completed": s.completed, "subway_premises": s.subway, "sex": s.sex, "age_group": s.age,
            "role": {"victims": "victim", "suspects": "suspect"}.get(s.records),
            "shooting_measure": "victims" if s.records == "people_shot" else "incidents",
            "time_start": s.start.isoformat(), "time_end": s.end.isoformat(),
            "sort": {"most": "desc", "fewest": "asc"}.get(s.order), "top_n": _limit(s),
            "min_population": semantic.MIN_RATE_POPULATION if rate else None, "residential_only": rate,
            "time_grain": next((d for d in s.split if d in semantic.PERIOD_DIMENSIONS), "none"),
            "language": language, "wants_chart": "auto", "refers_to_previous_result": False, "updates": [], "reason": ""}
    if s.compare_year is not None:
        plan["include_percent_change"] = True
        if s.measure == "count":
            plan["metric"] = "percent_change"
        if s.compare_year == s.start.year - 1:
            plan["comparison"] = "previous_year"
        else:
            plan |= {"comparison": "between_periods", "time_start": f"{s.compare_year}-01-01"}
        if rate and s.split:
            plan["ranking_period"] = s.end.year
    return plan


def compiled(s: State, ctx: dict) -> Compiled | Clarify | Unsupported:
    return compile_plan(to_plan(s), places(s), ctx)


def of_turn(plan: dict, where: list[dict], ctx: dict, sql: str, params: dict) -> State | None:
    """The filters of an answered question, or None when no set of filters is exactly its query."""
    try:
        s = _read(plan, where, ctx)
        again = compiled(s, ctx) if s else None
    except (KeyError, TypeError, ValueError):
        return None
    return s if isinstance(again, Compiled) and (again.sql, again.params) == (sql, params) else None


def _read(plan: dict, where: list[dict], ctx: dict) -> State | None:
    """A first reading. Whatever it misses changes the query, and `of_turn` then shows no filters."""
    measure = next((k for k, v in _METRIC.items() if v == plan.get("metric")), "count")
    ds = plan.get("dataset")
    records = {"shootings": "people_shot" if plan.get("shooting_measure") == "victims" else "shootings",
               "demographics": "suspects" if plan.get("role") == "suspect" else "victims"}.get(ds, ds)
    if any(p.get("point") or not p.get("primary") for p in where) or plan.get("average_per"):
        return None
    keyed = [(bool(p.get("cut")), geo.key_of(p["primary"])) for p in where]
    first, last = plan_period(plan, ctx)
    compare = None
    split = list(dict.fromkeys(plan.get("dimensions") or []))
    if semantic.compares_periods(plan):
        if plan.get("comparison") == "same_period_last_year" and not plan.get("time_start"):
            through = dt.date.fromisoformat(str(ctx["data_through"]))
            first, last = dt.date(through.year, 1, 1), through
        compare = first.year - 1 if first.year == last.year or plan.get("comparison") == "previous_year" else first.year
        if compare == first.year:
            first = dt.date(last.year, 1, 1)
        split = [d for d in split if d != "year"]
    lists_areas = measure == "rate" and split and split[0] in semantic.AREA_DIMENSIONS
    ranked = bool(split) and (plan.get("metric") == "ranking" or lists_areas or measure == "rate" and bool(plan.get("sort")))
    order = None if plan.get("metric") == "trend" and not plan.get("top_n") else {"desc": "most", "asc": "fewest"}.get(plan.get("sort"))
    rows = plan.get("top_n") or (DEFAULT_TOP_N if ranked else None)
    rows = None if rows == EVERY_ROW else rows
    return State(
        records=records, measure=measure, areas=[Area(kind=k[0], id=str(k[1])) for cut, k in keyed if not cut],
        together=plan.get("area_mode") == "together" and len([1 for cut, _ in keyed if not cut]) > 1,
        left_out=[Area(kind=k[0], id=str(k[1])) for cut, k in keyed if cut], crimes=list(plan.get("crime_types") or []),
        severity=plan.get("law_category"), completed=plan.get("completed"), subway=bool(plan.get("subway_premises")),
        start=first, end=last, sex=plan.get("sex"), age=plan.get("age_group"), split=split, compare_year=compare,
        order=(order or "most" if ranked and rows else order) if split else None, rows=rows if split else None)


# ── what may run ─────────────────────────────────────────────────────────────────────────


def problem(s: State, ctx: dict) -> str | None:
    """Why these filters cannot be answered together, in plain words; None when they can."""
    through = dt.date.fromisoformat(str(ctx["data_through"]))
    if any(name(a) is None for a in (*s.areas, *s.left_out)) or any(c not in CRIMES for c in s.crimes):
        return "One of these filters is not a place or a crime type in the data."
    for xs in (s.areas, s.left_out, s.crimes, s.split):
        if len(set(map(str, xs))) != len(xs):
            return "The same value is chosen twice."
    if set(map(str, s.areas)) & set(map(str, s.left_out)):
        return "The same place is both included and left out."
    if s.start > s.end:
        return "The start date is after the end date."
    if s.start < DATA_START or s.end > through:
        return f"Records run from {DATA_START.isoformat()} to {through.isoformat()}. Please choose dates in that period."
    if s.together and len(s.areas) < 2:
        return "One total for several places needs at least two places."
    if not s.split and (s.order or s.rows):
        return "An order or a number of rows needs a breakdown."
    if s.measure == "arrests_per_100" and s.records != "arrests":
        return "Arrests per 100 complaints needs the arrest records."
    if s.measure == "share" and not s.split:
        return "A share needs a breakdown, for example by borough."
    if s.compare_year is not None:
        whole = (s.start.month, s.start.day) == (1, 1) and ((s.end.month, s.end.day) == (12, 31) or s.end == through)
        if s.start.year != s.end.year:
            return "A comparison needs a period inside one year."
        if not DATA_START.year <= s.compare_year < s.start.year:
            return "The year to compare with must be earlier than the period, and not before 2006."
        if s.compare_year != s.start.year - 1 and not whole:
            return "Part of a year can only be compared with the same dates one year earlier."
        if "year" in s.split:
            return "A comparison already has a figure for each year."
    got = compiled(s, ctx)
    if isinstance(got, Clarify):
        return got.question
    if isinstance(got, Unsupported):
        reason = factual._join(got.limits)
        return f"{reason[:1].upper()}{reason[1:]}."
    missed = uncovered(s, got.description, got.params)
    return f"These filters can't be applied together: {', '.join(missed)}." if missed else None


def uncovered(s: State, about: dict, params: dict) -> list[str]:
    """Filters that the query's own record does not hold, or holds differently. Written without
    `to_plan`, so a limit lost there is found here. Checked before the query runs and again after."""
    used, lim = set(about.get("applied") or []), about.get("filters") or {}
    values = [v for x in params.values() for v in (x if isinstance(x, list | tuple) else [x])]

    def keys(xs: list[Area]) -> set[tuple]:
        return {(a.kind, int(a.id) if a.kind in ("precinct", "council_district") else a.id) for a in xs}
    out = []
    if {tuple(k) for k in about.get("area_keys") or []} != keys(s.areas):
        out.append("the place")
    if len(s.areas) > 1 and (about.get("area_mode") == "together") != s.together:
        out.append("one total for the places")
    if {tuple(k) for k in about.get("cut_keys") or []} != keys(s.left_out):
        out.append("the place left out")
    if (about.get("crime_types") or ["all"]) != (s.crimes or ["all"]) or not set(s.crimes) <= set(values):
        out.append("the crime type")
    for word, key, want in (("felony or misdemeanor", "law_category", s.severity), ("completed or attempted", "completed", s.completed),
                            ("the sex", "sex", s.sex), ("the age group", "age_group", s.age), ("the subway", "subway_premises", s.subway or None),
                            ("people shot", "shooting_measure", "victims" if s.records == "people_shot" else None),
                            ("victims or suspects", "role", {"victims": "victim", "suspects": "suspect"}.get(s.records))):
        if lim.get(key) != want or (want is not None and key not in used):
            out.append(word)
    if about.get("dataset") != _DATASET[s.records]:
        out.append("the records")
    if about.get("metric") != ("percent_change" if s.compare_year is not None and s.measure == "count" else _METRIC[s.measure]):
        out.append("the measure")
    period = f"{s.start.isoformat()} to {s.end.isoformat()}"
    if (about.get("later_period") if s.compare_year is not None else about.get("period")) != period:
        out.append("the dates")
    if (str(about.get("earlier_period") or "")[:4] or None) != (str(s.compare_year) if s.compare_year is not None else None):
        out.append("the comparison")
    if list(about.get("dimensions") or []) != list(s.split):
        out.append("the breakdown")
    if (about.get("top_n"), about.get("sort")) != (s.rows or (EVERY_ROW if s.measure == "rate" and about.get("top_n") == EVERY_ROW else None), {"most": "desc", "fewest": "asc"}.get(s.order)):
        out.append("the order or number of rows")
    return out


def _with(s: State, **change) -> State:
    return State.model_validate({**s.model_dump(), **change})


SAMPLE = {"borough": "Queens", "precinct": "75", "council_district": "33", "neighborhood": "QN0103"}


def choices(s: State, ctx: dict) -> dict[str, dict[str, str]]:
    """field -> value -> why it cannot be chosen with the other filters as they are. Found by
    compiling each one, so what is offered and what runs can never differ."""
    tries: dict[str, dict[str, dict]] = {
        "records": {v: {"records": v} for v in Records.__args__}, "measure": {v: {"measure": v} for v in Measure.__args__},
        "severity": {v: {"severity": v} for v in ("Felony", "Misdemeanor", "Violation")},
        "completed": {"true": {"completed": True}, "false": {"completed": False}}, "subway": {"true": {"subway": True}},
        "sex": {v: {"sex": v} for v in ("Female", "Male")}, "age": {v: {"age": v} for v in semantic.SemanticFields.model_fields["age_group"].annotation.__args__[0].__args__},
        "split": {v: {"split": [v, *s.split[1:]]} for v in Split.__args__ if v not in s.split[1:]},
        "split2": {v: {"split": [*s.split[:1], v]} for v in Split.__args__ if v not in s.split[:1]} if s.split else {},
        "areas": {k: {"areas": [{"kind": k, "id": SAMPLE[k]}], "together": False, "left_out": []} for k in SAMPLE},
        "left_out": {k: {"left_out": [{"kind": k, "id": SAMPLE[k]}], "areas": []} for k in SAMPLE},
        "crimes": {"any": {"crimes": ["Robbery"]}}, "compare_year": {"any": {"compare_year": s.start.year - 1}}}
    out: dict[str, dict[str, str]] = {}
    for field, values in tries.items():
        for v, change in values.items():
            if why := problem(_with(s, **change), ctx):
                out.setdefault(field, {})[v] = why
    return out


# ── what the page needs to draw them ─────────────────────────────────────────────────────

WORDS = {
    "records": {"complaints": "Reported crimes", "arrests": "Arrests", "victims": "Victims of reported crimes",
                "suspects": "Suspects in reported crimes", "shootings": "Shooting incidents", "people_shot": "People shot"},
    "measure": {"count": "Count", "rate": "Rate per 100,000 residents", "share": "Share of the total",
                "arrests_per_100": "Arrests per 100 complaints"},
    "kind": {"borough": "Borough", "precinct": "Precinct", "council_district": "Council district", "neighborhood": "Neighborhood"},
    "severity": {"Felony": "Felonies", "Misdemeanor": "Misdemeanors", "Violation": "Violations"},
    "sex": {"Female": "Women", "Male": "Men"},
    "age": {"<18": "Under 18", "18-24": "18 to 24", "25-44": "25 to 44", "45-64": "45 to 64", "65+": "65 and over"},
    "split": {"year": "Year", "month": "Month", "day_of_week": "Day of the week", "hour": "Hour of the day", "borough": "Borough",
              "precinct": "Precinct", "neighborhood": "Neighborhood", "council_district": "Council district",
              "crime_type": "Crime type", "crime_category": "Crime category", "law_category": "Felony or misdemeanor",
              "age_group": "Age group", "sex": "Sex", "race": "Race"},
    "order": {"most": "Most first", "fewest": "Fewest first"},
}


def options(ctx: dict) -> dict:
    """Every value a filter can hold, with its name on the page. The same for every visitor."""
    return {"words": WORDS, "crimes": {"types": sorted(semantic.CRIME_TYPES), "categories": list(semantic.CATEGORIES)},
            "areas": {k: [{"id": i, "name": n, "borough": b} for i, (n, b) in v.items()] for k, v in catalog().items()},
            "data_from": DATA_START.isoformat(), "data_through": str(ctx["data_through"]), "shot_through": SHOT_THROUGH.isoformat(),
            "max_areas": MAX_AREAS, "max_rows": MAX_ROWS, "start": start(ctx).model_dump(mode="json")}


def summary(s: State) -> str:
    """The filters in words, kept as what was asked: a later question is read against it."""
    w = WORDS
    bits = [w["records"][s.records], w["measure"][s.measure].lower() if s.measure != "count" else "",
            factual._join(s.crimes) if s.crimes else "", w["severity"].get(s.severity, ""),
            {True: "completed only", False: "attempted only"}.get(s.completed, ""), "in the subway" if s.subway else "",
            (("together: " if s.together else "") + factual._join([name(a) for a in s.areas])) if s.areas else "citywide",
            f"leaving out {factual._join([name(a) for a in s.left_out])}" if s.left_out else "",
            w["sex"].get(s.sex, ""), f"ages {s.age}" if s.age else "", f"{s.start.isoformat()} to {s.end.isoformat()}",
            f"compared with {s.compare_year}" if s.compare_year else "",
            f"by {factual._join([w['split'][d].lower() for d in s.split])}" if s.split else "",
            {"most": "most first", "fewest": "fewest first"}.get(s.order, ""), f"{s.rows} rows" if s.rows else ""]
    return "Filters: " + "; ".join(b for b in bits if b) + "."
