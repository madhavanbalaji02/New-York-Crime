"""Deterministic, parameterised SQL for every analytical figure the chat gives.

The semantic plan (semantic.py) plus the resolved places compile to one SQL statement with bound
parameters. No user text is ever concatenated into SQL: identifiers come from the fixed tables
below, values travel as psycopg parameters (%(name)s). No model writes a query.

**The contract: every constraint in the plan is used by the query, or the plan is declined.**
Each constraint has a name (`_required`). A builder marks it (`_Builder.use`) at the line that
puts it in the SQL, and `compile_plan` compares the two at the end. A new builder that forgets a
filter therefore declines the question instead of answering a wider one, and says which limit it
could not apply (`Unsupported`). What the query covers is described from what was used
(`Compiled.description`), never copied from the plan.

Covered: counts, rankings, trends, rates per 100,000 residents, shares and changes between
periods over complaints, arrests and shootings; arrests per 100 complaints; victim and suspect
profiles; subway crime per million riders; the latest CompStat week. Areas may be listed
separately, combined, overlapped, or left out (`Scope`).

Every compiled query is then checked against the plan (`contract.violations`): a result that lost
a requested dimension or measure is declined, never answered as if it were what was asked.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from dataclasses import dataclass, field

import sqlglot

from nyc_crime_rag import areas as geo
from nyc_crime_rag import contract
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics
from nyc_crime_rag.semantic import (
    AREA_DIMENSIONS,
    CATEGORIES,
    MIN_RATE_POPULATION,
    PERIOD_DIMENSIONS,
    compares_periods,
    shift_year,
)

CITY_POPULATION_SQL = "(SELECT sum(population) FROM neighborhood_names)"
DATA_START = dt.date(2006, 1, 1)
# The number of people shot is not published for later incidents: those rows have no value.
SHOT_THROUGH = dt.date(2024, 12, 31)
SUBWAY = "TRANSIT - NYC SUBWAY"
log = logging.getLogger(__name__)
MAX_AREAS = 6
MAX_LISTED = 80  # one row per area, for a range or the areas bordering another
DEFAULT_TOP_N = 10


@dataclass
class Compiled:
    sql: str
    params: dict
    semantics: ResultSemantics
    dataset: str
    db: str = "crime"  # crime | analytics
    description: dict = field(default_factory=dict)  # what the query covers, for the evidence


@dataclass
class Clarify:
    question: str


@dataclass
class Unsupported:
    """The plan asks for something no query here can apply. Never answered with a wider figure."""

    limits: list[str]  # plain words, fixed text: safe to show and to log
    offer: str = ""

    @property
    def reply(self) -> str:
        names = self.limits[0] if len(self.limits) == 1 else \
            ", ".join(self.limits[:-1]) + " and " + self.limits[-1]
        offer = self.offer or "I can give the figure without that limit if you ask for it."
        return f"I can't answer that exactly: {names}. So I won't give a figure for it. {offer}"

    @property
    def reply_es(self) -> str:
        return ("No puedo responder eso con exactitud: los datos o las consultas disponibles no permiten "
                "aplicar todos los límites de la pregunta, así que no doy una cifra. Puede pedirla con "
                "menos condiciones, por ejemplo un solo lugar, un año y un tipo de delito.")


@dataclass(frozen=True)
class Source:
    table: str
    alias: str
    value_sql: str
    value_name: str
    date: str | None
    year: str
    crime_type: str | None = None
    category: str | None = None
    law: str | None = None
    borough: str | None = None
    precinct: str | None = None
    nta: str | None = None
    council: str | None = None
    hour: str | None = None
    age_group: str | None = None
    sex: str | None = None
    race: str | None = None
    role: str | None = None
    completed: str | None = None
    premises: str | None = None
    noun: str = "those records"
    # How the table stores a value of the plan's vocabulary, where it differs.
    sex_values: tuple[tuple[str, str], ...] = ()


COMPLAINTS = Source(
    "crime_incidents", "ci", "count(*)", "complaints", 'ci."INCIDENT_DATE"', 'ci."YEAR"',
    'ci."CRIME_TYPE_CLEAN"', 'ci."CRIME_CATEGORY"', 'ci."LAW_CATEGORY"', 'ci."BOROUGH"',
    'ci."PRECINCT"', 'ci."NTA_CODE"', 'ci."COUNCIL_DISTRICT"',
    completed='ci."COMPLETED"', premises='ci."PREMISES"', noun="complaint records")
ARRESTS = Source(
    "arrests", "a", "count(*)", "arrests", 'a."ARREST_DATE"', 'a."YEAR"',
    'a."CRIME_TYPE_CLEAN"', 'a."CRIME_CATEGORY"', 'a."LAW_CATEGORY"', 'a."BOROUGH"',
    'a."PRECINCT"', 'a."NTA_CODE"', 'a."COUNCIL_DISTRICT"', age_group='a."AGE_GROUP"',
    sex='a."PERP_SEX"', noun="arrest records", sex_values=(("Female", "F"), ("Male", "M")))
SHOOTINGS = Source(
    "shooting_incidents", "s", "count(*)", "shooting_incidents", "s.occur_date", "s.year",
    borough="s.borough", precinct="s.precinct", nta="s.nta_code",
    council="s.council_district", hour="s.hour", noun="shooting records")
SHOOTING_VICTIMS = Source(
    "shooting_incidents", "s", "coalesce(sum(s.victims), 0)", "people_shot", "s.occur_date", "s.year",
    borough="s.borough", precinct="s.precinct", nta="s.nta_code",
    council="s.council_district", hour="s.hour", noun="shooting records")
DEMOGRAPHICS = Source(
    "complaint_demographics", "d", "coalesce(sum(d.complaints), 0)", "complaints", None, "d.year",
    "d.crime_type_clean", "d.crime_category", None, "d.borough", "d.precinct",
    age_group="d.age_group", sex="d.sex", race="d.race", role="d.role",
    noun="victim and suspect profiles")

# A record without the value a list is split by is counted in a row of its own, so that the rows
# add up to the total. The row comes last and is never named as the highest or the lowest.
NOT_RECORDED, OTHER_SEX, UNKNOWN = "Not recorded", "Other or not recorded", "Unknown"
UNRECORDED = (NOT_RECORDED, OTHER_SEX, UNKNOWN, "UNKNOWN")

POPULATION = {
    "precinct": ("precinct_names", "precinct_id", "precinct_name", None),
    "neighborhood": ("neighborhood_names", "nta_code", "nta_name", "nta_type"),
    "council_district": ("council_district_names", "council_district_id",
                         "council_district_name", None),
}
NAME_JOIN = {
    "precinct": ("precinct_names", "pn", "precinct_id", "precinct_name"),
    "neighborhood": ("neighborhood_names", "nn", "nta_code", "nta_name"),
    "council_district": ("council_district_names", "cdn", "council_district_id",
                         "council_district_name"),
}
COMPSTAT_CATEGORIES = {
    "Murder": "Murder", "Rape": "Rape", "Robbery": "Robbery",
    "Felony Assault": "Felony assault", "Burglary": "Burglary",
    "Grand Larceny": "Grand larceny", "Motor Vehicle Theft": "Grand larceny auto",
    "Petit Larceny": "Petit larceny", "Misdemeanor Assault": "Misdemeanor assault",
}
KIND_NOUN = {"borough": "borough", "precinct": "precinct", "neighborhood": "neighborhood",
             "council_district": "council district"}


class _Unsupported(Exception):
    def __init__(self, limit: str, offer: str = "") -> None:
        super().__init__(limit)
        self.limit, self.offer = limit, offer


class _Ask(Exception):
    pass


class _Builder:
    def __init__(self) -> None:
        self.params: dict = {}
        self.used: set[str] = set()
        self.notes: list[str] = []
        self._n = 0

    def bind(self, value) -> str:
        self._n += 1
        name = f"p{self._n}"
        self.params[name] = value
        return f"%({name})s"

    def use(self, *constraints: str) -> None:
        self.used.update(constraints)

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)


@dataclass(frozen=True)
class Scope:
    """Where one figure is counted: one or more areas joined one way, less any areas left out."""

    areas: tuple[dict, ...] = ()
    cuts: tuple[dict, ...] = ()
    mode: str = "together"  # together: in any of them, each record once; within: in all of them

    @property
    def single(self) -> dict | None:
        """The one whole area, when the scope is exactly that."""
        return self.areas[0] if len(self.areas) == 1 and not self.cuts else None

    @property
    def whole_city(self) -> bool:
        return not self.areas and not self.cuts

    @property
    def cuts_only(self) -> Scope:
        """What is left to apply when a breakdown already limits the rows to the areas (a borough
        left out with no other area is applied through the areas too)."""
        return Scope(cuts=self.cuts) if self.areas else Scope()

    def label(self) -> str:
        if self.mode == "within" and len(self.areas) > 1:
            out = f"{self.areas[0]['name']} (part in {_names(self.areas[1:])})"
        else:
            out = _names(self.areas) if self.areas else "New York City"
        return out + (f" except {_names(self.cuts)}" if self.cuts else "")


CITY = Scope()


def _names(areas) -> str:
    n = [str(a["name"]) for a in areas]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]


def _source(plan: dict) -> Source:
    ds = plan.get("dataset", "complaints")
    if ds == "complaints":
        return COMPLAINTS
    if ds == "arrests":
        return ARRESTS
    if ds == "shootings":
        return SHOOTING_VICTIMS if plan.get("shooting_measure") == "victims" else SHOOTINGS
    if ds == "demographics":
        return DEMOGRAPHICS
    raise _Unsupported(f"there is no table for {ds}")


def period(plan: dict, ctx: dict, default: str = "latest_full_year") -> tuple[dt.date, dt.date]:
    """The exact period the query covers (inclusive), clamped to the data."""
    through = dt.date.fromisoformat(str(ctx["data_through"]))
    first = DATA_START
    try:
        start = dt.date.fromisoformat(plan["time_start"]) if plan.get("time_start") else None
        end = dt.date.fromisoformat(plan["time_end"]) if plan.get("time_end") else None
    except ValueError:
        start = end = None
    if start is None and end is None:
        if default == "history":
            start, end = first, through
        else:
            y = int(ctx.get("latest_full_year", through.year - 1))
            start, end = dt.date(y, 1, 1), dt.date(y, 12, 31)
    start = max(start or first, first)
    end = min(end or through, through)
    return start, end


def plan_period(plan: dict, ctx: dict) -> tuple[dt.date, dt.date]:
    """The period `compile_plan` uses for a plan (yearly breakdowns default to all history)."""
    default = "history" if (plan.get("time_grain") == "year" or "year" in plan.get(
        "dimensions", [])) and not plan.get("time_start") else "latest_full_year"
    return period(plan, ctx, default)


def _whole_years(start: dt.date, end: dt.date, ctx: dict, noun: str) -> None:
    """Yearly tables can't be cut to a month: decline, never answer with the whole year."""
    through = dt.date.fromisoformat(str(ctx["data_through"]))
    if (start.month, start.day) != (1, 1) or not ((end.month, end.day) == (12, 31) or end >= through):
        raise _Unsupported(f"the {noun} are published for whole years, not for part of one",
                           "I can give the whole year.")


# ── where ───────────────────────────────────────────────────────────────────────────────


def _area_column(src: Source, kind: str) -> str:
    col = {"borough": src.borough, "precinct": src.precinct, "neighborhood": src.nta,
           "council_district": src.council}.get(kind)
    if not col:
        raise _Unsupported(f"the {src.noun} are not published by {KIND_NOUN.get(kind, kind)}")
    return col


def _area_value(area: dict):
    kind = area["area_type"]
    return area["name"] if kind == "borough" else str(area["id"]) if kind == "neighborhood" \
        else int(area["id"])


def _area_filter(src: Source, b: _Builder, area: dict) -> str:
    return f"{_area_column(src, area['area_type'])} = {b.bind(_area_value(area))}"


def _scope_filters(src: Source, b: _Builder, scope: Scope) -> list[str]:
    out: list[str] = []
    if scope.areas:
        conds = [_area_filter(src, b, a) for a in scope.areas]
        out += conds if scope.mode == "within" or len(conds) == 1 else [f"({' OR '.join(conds)})"]
        b.use("areas")
    if scope.cuts:
        # A record with no area is not in the area left out, so it stays (IS DISTINCT FROM).
        out += [f"{_area_column(src, c['area_type'])} IS DISTINCT FROM {b.bind(_area_value(c))}"
                for c in scope.cuts]
        b.use("cuts")
    return out


def _condition(src: Source, plan: dict, b: _Builder, key: str) -> str | None:
    """One filter of the plan as SQL (None: the plan does not set it)."""
    v = plan.get(key)
    if key == "crime_types":
        types = [t for t in v or [] if t not in CATEGORIES]
        cats = [t for t in v or [] if t in CATEGORIES]
        if not (types or cats):
            return None
        if not src.crime_type:
            raise _Unsupported(f"the {src.noun} do not record a crime type")
        conds = ([f"{src.crime_type} = ANY({b.bind(types)})"] if types else []) + \
            ([f"{src.category} = ANY({b.bind(cats)})"] if cats else [])
        sql = conds[0] if len(conds) == 1 else f"({' OR '.join(conds)})"
    elif key == "law_category" and v:
        if not src.law:
            raise _Unsupported(f"the {src.noun} are not split into felonies and misdemeanors")
        sql = f"{src.law} = {b.bind(v)}"
    elif key == "completed" and v is not None:
        if not src.completed:
            raise _Unsupported(f"the {src.noun} do not say whether a crime was completed")
        sql = f"{'' if v else 'NOT '}{src.completed}"
    elif key == "subway_premises" and v:
        if not src.premises:
            raise _Unsupported(f"the {src.noun} do not say what happened in the subway",
                               "I can count reported complaints in the subway instead.")
        sql = f"{src.premises} = {b.bind(SUBWAY)}"
    elif key in ("age_group", "sex") and v:
        col = getattr(src, key)
        if not col:
            raise _Unsupported(f"the {src.noun} do not record {'age' if key == 'age_group' else 'sex'}")
        sql = f"{col} = {b.bind(dict(src.sex_values).get(v, v) if key == 'sex' else v)}"
    else:
        return None
    b.use(key)
    return sql


FILTERS = ("crime_types", "law_category", "completed", "subway_premises", "age_group", "sex")


def _filters(src: Source, plan: dict, b: _Builder, start: dt.date, end: dt.date,
             scope: Scope | None, ctx: dict, skip: tuple[str, ...] = ()) -> list[str]:
    """Every WHERE condition of one read of `src`. `skip` names filters the caller applies itself."""
    where: list[str] = []
    if src.date:
        where.append(f"{src.date} >= {b.bind(start)}")
        where.append(f"{src.date} < {b.bind(end + dt.timedelta(days=1))}")
    else:
        _whole_years(start, end, ctx, src.noun)
    if src.value_name == "people_shot" and end > SHOT_THROUGH:
        raise _Unsupported("the number of people shot is published only through 2024",
                           "I can count shooting incidents for later dates.")
    where.append(f"{src.year} BETWEEN {b.bind(start.year)} AND {b.bind(end.year)}")
    b.use("period")
    for key in FILTERS:
        if key not in skip and (cond := _condition(src, plan, b, key)):
            where.append(cond)
    if src.role:
        where.append(f"{src.role} = {b.bind(plan.get('role') or 'victim')}")
        b.use("role")
    if src.value_name == "people_shot":
        b.use("shooting_measure")
    if scope:
        where += _scope_filters(src, b, scope)
        if plan.get("cut_within") and scope.cuts:
            where.append(f"{_area_column(src, plan['cut_within'])} IS NOT NULL")
            b.use("cut_within")
    return where


# ── breakdowns ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Dim:
    """One breakdown of a result: how rows are grouped, named and ordered."""

    name: str
    key: str  # the expression rows are grouped by
    order: str
    where: tuple[str, ...] = ()  # extra conditions on the rows read
    names_sql: str | None = None  # area breakdowns: SELECT key, name [, population, kind] ...
    replaces_scope: bool = False  # the borough is applied through the areas it contains
    partial: bool = False  # rows are parts of areas: only the areas with a record are listed
    open_where: tuple[str, ...] | None = None  # the same as `where`, with the records that have no such area


def _last(key: str, dim: str) -> list[str]:
    """The ORDER BY part that keeps the row of records without a value last."""
    return [] if dim in PERIOD_DIMENSIONS else [f"{key} IN ({', '.join(repr(u) for u in UNRECORDED)})"]


def _no_area(i: str, value: str) -> str:
    """The rest of SELECT: what the query counted for records that belong to no area of the list."""
    return f"coalesce(sum({value}), 0)::bigint AS v FROM r WHERE NOT EXISTS (SELECT 1 FROM n WHERE n.key = {i})"


def _sex_label(src: Source) -> str:
    if not src.sex_values:
        return f"coalesce({src.sex}, '{OTHER_SEX}')"
    cases = " ".join(f"WHEN '{raw}' THEN '{word}'" for word, raw in src.sex_values)
    return f"CASE {src.sex} {cases} ELSE '{OTHER_SEX}' END"  # "U" and empty: a row, never dropped


def _age_label(src: Source) -> str | None:
    """The arrest records have empty ages and a few that are no age group ("895"). Both are a row,
    named as in the victim and suspect records, so that the rows add up to all arrests."""
    if src is not ARRESTS:
        return src.age_group and f"coalesce({src.age_group}, '{UNKNOWN}')"
    known = ", ".join(f"'{a}'" for a in ("<18", "18-24", "25-44", "45-64", "65+"))
    return f"CASE WHEN {src.age_group} IN ({known}) THEN {src.age_group} ELSE '{UNKNOWN}' END"


def _dimension(src: Source, dim: str, scope: Scope, b: _Builder, listed: list[dict] | None = None,
               populated: bool = False) -> _Dim:
    if dim in AREA_DIMENSIONS:
        return _area_dimension(src, dim, scope, b, listed, populated)
    b.use(f"by {dim}")
    if dim == "year":
        return _Dim(dim, src.year, src.year)
    if dim in ("month", "day_of_week", "hour") and not src.date:
        raise _Unsupported(f"the {src.noun} are yearly totals, so there is no breakdown by "
                           f"{dim.replace('_', ' ')}")
    if dim == "month":
        e = f"extract(month FROM {src.date})::int"
        return _Dim(dim, e, e)
    if dim == "day_of_week":
        return _Dim(dim, f"trim(to_char({src.date}, 'Day'))", f"min(extract(isodow FROM {src.date}))")
    if dim == "hour":
        e = src.hour or (f"extract(hour FROM {src.date})::int" if src is COMPLAINTS else None)
        if not e:
            raise _Unsupported(f"the {src.noun} have no time of day")
        return _Dim(dim, e, e)
    def text(c: str | None) -> str | None:
        return c and f"coalesce({c}, '{NOT_RECORDED}')"
    col = {"crime_type": text(src.crime_type), "crime_category": text(src.category), "law_category": text(src.law),
           "age_group": _age_label(src), "sex": src.sex and _sex_label(src), "race": text(src.race)}.get(dim)
    if not col:
        raise _Unsupported(f"the {src.noun} have no breakdown by {dim.replace('_', ' ')}")
    return _Dim(dim, col, col)


def _area_dimension(src: Source, dim: str, scope: Scope, b: _Builder, listed: list[dict] | None,
                    populated: bool) -> _Dim:
    """Rows by area. An area only partly inside what was asked says so in its own name, so a
    partial count never stands under the whole area's name."""
    col = _area_column(src, dim)
    b.use(f"by {dim}")
    where, keep, replaces, partial = [f"{col} IS NOT NULL"], [], False, False
    loose: list[str] | None = []  # None: every record of the list is in one of its areas
    if dim == "borough":
        table = ("(SELECT borough AS key, borough AS name, sum(population) AS population, "
                 "'residential' AS kind, borough FROM neighborhood_names GROUP BY borough)")
    else:
        t, key, name, kind = POPULATION[dim]
        table = (f"(SELECT {key} AS key, {name} AS name, population, "
                 f"{kind or chr(39) + 'residential' + chr(39)} AS kind, borough FROM {t})")
    label = "z.name"
    parent = scope.single
    if listed is not None:
        ids = b.bind([_area_value(a) for a in listed])
        where.append(f"{col} = ANY({ids})")
        loose = None
        keep.append(f"z.key = ANY({ids})")
        b.use("listed")
    if scope.areas:
        kinds = {a["area_type"] for a in scope.areas}
        if parent and parent["area_type"] == "borough" and dim != "borough":
            # "districts in Manhattan": the areas that belong to it, each counted whole, except
            # the few that cross its line, which are cut at the line and labelled.
            boro = b.bind(parent["name"])
            split = geo.split_districts(parent["name"]) if dim == "council_district" else []
            if split:
                ids = b.bind(split)
                where.append(f"({col} <> ALL({ids}) OR {src.borough} = {boro})")
                if populated:  # a rate needs the whole area's residents
                    keep.append(f"z.borough = {boro} AND z.key <> ALL({ids})")
                    b.note(f"Council districts {_numbers(split)} cross a borough line, so they have "
                           f"no rate for {parent['name']} alone and are left out.")
                else:
                    label = (f"CASE WHEN z.key = ANY({ids}) THEN z.name || {b.bind(_inside(scope))} "
                             "ELSE z.name END")
                    keep.append(f"(z.borough = {boro} OR z.key = ANY({ids}))")
                    b.note(f"Council districts {_numbers(split)} cross a borough line: their rows "
                           f"count only the part inside {parent['name']}.")
            else:
                keep.append(f"z.borough = {boro}")
            where.append(f"{col} IN (SELECT z.key FROM {table} z WHERE {keep[-1]})")
            if loose is not None:
                loose += [*where[1:-1], f"({where[-1]} OR {col} IS NULL AND {src.borough} = {boro})"]
                if not populated:
                    b.note(f"Each {KIND_NOUN[dim]} is counted whole. A few records name an area but no borough, so the "
                           f"rows can add up to slightly more than the figure for {parent['name']} itself.")
            replaces = True
            b.use("areas")
        elif kinds == {dim} and scope.mode != "within":
            keep.append(f"z.key = ANY({b.bind([_area_value(a) for a in scope.areas])})")
        else:
            if populated:
                raise _Unsupported(f"there is no population for the part of each {KIND_NOUN[dim]} "
                                   f"inside {scope.label()}", "I can give the counts instead.")
            label, partial = f"z.name || {b.bind(_inside(scope))}", True
    for c in scope.cuts:
        if c["area_type"] == dim:
            keep.append(f"z.key <> {b.bind(_area_value(c))}")
        elif c["area_type"] == "borough" and not scope.areas and len(scope.cuts) == 1:
            # "precincts outside Manhattan": the areas of the other boroughs, each counted whole.
            boro = b.bind(c["name"])
            split = b.bind(geo.split_districts(c["name"]) if dim == "council_district" else [])
            keep.append(f"z.borough <> {boro} AND z.key <> ALL({split}::int[])" if dim != "neighborhood"
                        else f"z.borough <> {boro}")
            where.append(f"{col} IN (SELECT z.key FROM {table} z WHERE {keep[-1]})")
            if loose is not None:
                loose.append(f"({where[-1]} OR {col} IS NULL AND {src.borough} IS DISTINCT FROM {boro})")
            if dim == "council_district" and geo.split_districts(c["name"]):
                b.note(f"Council districts {_numbers(geo.split_districts(c['name']))} lie partly in "
                       f"{c['name']} and are left out of the list.")
            replaces = True
            b.use("cuts")
        else:
            raise _Unsupported(f"I can't break figures down by {KIND_NOUN[dim]} with {c['name']} left out",
                               "I can give the total without it.")
    names = (f"SELECT z.key, {label} AS name, z.population, z.kind FROM {table} z"
             + (f" WHERE {' AND '.join(keep)}" if keep else ""))
    if populated and not scope.areas and listed is None:
        b.note(f"Records with no recorded {KIND_NOUN[dim]} are in no row, because a rate needs an area's residents.")
    return _Dim(dim, col, "name", tuple(where), names, replaces, partial, None if loose is None else tuple(loose))


def _inside(scope: Scope) -> str:
    return f" (inside {scope.label()})"


def _numbers(ns: list[int]) -> str:
    return ", ".join(map(str, ns[:-1])) + f" and {ns[-1]}" if len(ns) > 1 else str(ns[0])


def _dims(plan: dict) -> list[str]:
    return list(dict.fromkeys(d for d in plan.get("dimensions") or [] if d))


def _direction(plan: dict) -> str:
    return "ASC" if plan.get("sort") == "asc" else "DESC"


def _ranked(plan: dict) -> bool:
    return plan.get("metric") == "ranking" or bool(plan.get("top_n"))


def _limit(plan: dict, b: _Builder) -> str:
    b.use("top_n", "sort")
    return f" LIMIT {b.bind(int(plan.get('top_n') or DEFAULT_TOP_N))}"


# ── metrics ─────────────────────────────────────────────────────────────────────────────


def _count(src: Source, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
           listed=None) -> tuple[str, ResultSemantics]:
    v = src.value_name
    sem = ResultSemantics({v: ColumnSemantics(v, "additive")})
    names = _dims(plan)
    if len(names) > 2:
        raise _Unsupported("I can break a figure down by two things at a time, not more", "Please choose one or two of them.")
    dims = [_dimension(src, d, scope, b, listed) for d in names]
    sem.columns |= {d.name: ColumnSemantics(d.name, "dimension") for d in dims}
    replaced = any(d.replaces_scope for d in dims)
    where = _filters(src, plan, b, start, end, scope.cuts_only if replaced else scope, ctx)
    if not dims:
        return (f"SELECT {src.value_sql} AS {v} FROM {src.table} {src.alias} " \
               f"WHERE {' AND '.join(where)}"), sem
    area = next((d for d in dims if d.names_sql), None)
    rest = area is not None and area.open_where is not None  # a row for the records in none of the areas
    for d in dims:
        where += (d.open_where or ()) if d is area and rest else d.where or (f"{d.key} IS NOT NULL",)
    if sum(d.names_sql is not None for d in dims) > 1:
        raise _Unsupported("I can break a figure down by one kind of area at a time")
    keys = ", ".join(f"{d.key} AS k{i}" for i, d in enumerate(dims))
    orders = ", ".join(f"{d.order} AS o{i}" for i, d in enumerate(dims) if d.name == "day_of_week")
    inner = (f"SELECT {keys}{', ' + orders if orders else ''}, {src.value_sql} AS v "
             f"FROM {src.table} {src.alias} WHERE {' AND '.join(where)} "
             f"GROUP BY {', '.join(d.key for d in dims)}")
    ctes = [f"r AS ({inner})"]
    join, value, cols, sort = "FROM r", "r.v", [], []
    for i, d in enumerate(dims):
        if d is area:
            i_area = i
            cols.append(f"n.name AS {d.name}")
            sort.append("n.name")
        else:
            cols.append(f"r.k{i} AS {d.name}")
            sort += [*_last(f"r.k{i}", d.name), f"r.o{i}" if d.name == "day_of_week" else f"r.k{i}"]
    if area:
        ctes.append(f"n AS ({area.names_sql})")
        if len(dims) == 1:
            # Every area in scope gets a row: no row would read as "no data" and would hide the
            # areas with none from a "fewest" ranking.
            join = "FROM n LEFT JOIN r ON r.k0 = n.key"
            value = "coalesce(r.v, 0)"
            if area.partial:
                join, value = "FROM n JOIN r ON r.k0 = n.key", "r.v"
            elif area.name == "neighborhood" and listed is None:
                join += " WHERE n.kind = 'residential' OR r.v > 0" if plan.get("sort") != "asc" \
                    else " WHERE n.kind = 'residential'"
                if plan.get("sort") == "asc":
                    b.note("Parks, cemeteries, airports and Rikers Island are left out of a "
                           "\"fewest\" ranking.")
        else:
            join = f"FROM r JOIN n ON n.key = r.k{i_area}"
    elif len(dims) == 1 and names[0] in PERIOD_DIMENSIONS:
        domain = _domain(names[0], start, end, b)
        if domain:  # the whole period domain, so zeros are real rows
            ctes.append(f"d AS ({domain})")
            join, value = f"FROM d LEFT JOIN r ON r.k0 = d.{names[0]}", "coalesce(r.v, 0)"
            cols, sort = [f"d.{names[0]} AS {names[0]}"], ["d.ord" if names[0] == "day_of_week"
                                                          else f"d.{names[0]}"]
            sem.complete_domain = names[0]
    if rest:
        others = [(f"r.k{i}", d, i) for i, d in enumerate(dims) if d is not area]
        cells = [f"'{NOT_RECORDED}' AS {d.name}" if d is area else f"r.k{i} AS {d.name}" for i, d in enumerate(dims)]
        days = [f"r.o{i} AS o{i}" for _k, d, i in others if d.name == "day_of_week"]
        group = ", ".join([k for k, _d, _i in others] + [d.split(" AS ")[0] for d in days])
        ctes.append(f"j AS (SELECT {', '.join([*cols, *days])}, {value} AS v {join} UNION ALL "
                    f"SELECT {', '.join([*cells, *days])}, {_no_area(f'r.k{i_area}', 'r.v')}"
                    f"{f' GROUP BY {group}' if group else ''} HAVING sum(r.v) > 0)")
        cols, value, join = [f"j.{d.name}" for d in dims], "j.v", "FROM j"
        sort = [x for i, d in enumerate(dims) for x in (*_last(f"j.{d.name}", d.name), f"j.o{i}" if d.name == "day_of_week" else f"j.{d.name}")]
    last = [x for x in sort if " IN (" in x]
    order = ", ".join(sort)
    sql = f"WITH {', '.join(ctes)} SELECT {', '.join(cols)}, {value} AS {v} {join} "
    if _ranked(plan):
        sql += f"ORDER BY {', '.join([*last, f'{v} {_direction(plan)}'])}, {order}{_limit(plan, b)}"
        sem.order_by, sem.complete_domain = v, None
    elif plan.get("sort") and plan.get("metric") != "trend":
        sql += f"ORDER BY {', '.join([*last, f'{v} {_direction(plan)}'])}, {order}"
        sem.order_by = v
        b.use("sort")
    else:
        sql += f"ORDER BY {order}"
    return sql, sem


def _domain(dim: str, start: dt.date, end: dt.date, b: _Builder) -> str | None:
    if dim == "year":
        return f"SELECT generate_series({b.bind(start.year)}::int, {b.bind(end.year)}::int) AS year"
    if dim == "hour":
        return "SELECT generate_series(0, 23) AS hour"
    if dim == "day_of_week":
        return ("SELECT trim(to_char(DATE '2024-01-01' + i, 'Day')) AS day_of_week, i AS ord "
                "FROM generate_series(0, 6) i")
    if dim == "month" and start.year == end.year:
        return (f"SELECT generate_series({b.bind(start.month)}::int, "
                f"{b.bind(end.month)}::int) AS month")
    return None


def _population_scope(scope: Scope, b: _Builder) -> str:
    """SQL for the scope's 2020 Census population: whole areas only."""
    if scope.whole_city:
        return CITY_POPULATION_SQL
    kinds = {a["area_type"] for a in scope.areas}
    if scope.cuts or len(kinds) != 1 or (scope.mode == "within" and len(scope.areas) > 1):
        raise _Unsupported(f"there is no population for {scope.label()}, so there is no rate",
                           "I can give the count instead.")
    t = kinds.pop()
    ids = [_area_value(a) for a in scope.areas]
    if t == "borough":
        return f"(SELECT sum(population) FROM neighborhood_names WHERE borough = ANY({b.bind(ids)}))"
    table, key, _name, _type = POPULATION[t]
    return f"(SELECT sum(population) FROM {table} WHERE {key} = ANY({b.bind(ids)}))"


def _population_floor(plan: dict, b: _Builder) -> str:
    b.use("min_population")
    return b.bind(max(MIN_RATE_POPULATION, int(plan.get("min_population") or 0)))


def _rate(src: Source, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
          listed=None) -> tuple[str, ResultSemantics]:
    if src.table not in ("crime_incidents", "arrests", "shooting_incidents"):
        raise _Unsupported(f"the {src.noun} have no rate per resident")
    dims = _dims(plan)
    if len(dims) > 1:
        raise _Unsupported("I can break a rate down by one thing at a time", "Please choose one of them.")
    if compares_periods(plan):
        return _rate_change(src, plan, b, start, end, scope, ctx, listed)
    v, rate_col = src.value_name, "per_100k_residents"
    sem = ResultSemantics({
        v: ColumnSemantics(v, "additive"),
        "population": ColumnSemantics("population", "non_additive"),
        rate_col: ColumnSemantics(rate_col, "ratio", v, "population", 100000.0),
    })
    if not dims or dims[0] not in AREA_DIMENSIONS:
        pop = _population_scope(scope, b)
        where = _filters(src, plan, b, start, end, scope, ctx)
        if not dims:
            return (f"WITH c AS (SELECT {src.value_sql} AS {v} FROM {src.table} {src.alias} "
                    f"WHERE {' AND '.join(where)}) SELECT c.{v}, {pop} AS population, "
                    f"round(100000.0 * c.{v} / NULLIF({pop}, 0), 1) AS {rate_col} FROM c"), sem
        d = _dimension(src, dims[0], scope, b)
        sem.columns[d.name] = ColumnSemantics(d.name, "dimension")
        sem.columns[rate_col] = ColumnSemantics(rate_col, "ratio", None, None, 100000.0)
        sql = (f"WITH c AS (SELECT {d.key} AS k, {d.order} AS o, {src.value_sql} AS {v} "
               f"FROM {src.table} {src.alias} WHERE {' AND '.join(where)} AND {d.key} IS NOT NULL "
               f"GROUP BY {d.key}) SELECT c.k AS {d.name}, c.{v}, {pop} AS population, "
               f"round(100000.0 * c.{v} / NULLIF({pop}, 0), 1) AS {rate_col} FROM c ORDER BY ")
        if _ranked(plan) or plan.get("sort"):
            sem.order_by = rate_col
            return sql + f"{', '.join([*_last('c.k', d.name), f'{rate_col} {_direction(plan)}'])}, c.o{_limit(plan, b)}", sem
        return sql + ", ".join([*_last("c.k", d.name), "c.o"]), sem
    d = _dimension(src, dims[0], scope, b, listed, populated=True)
    where = _filters(src, plan, b, start, end, scope.cuts_only if d.replaces_scope else scope, ctx)
    # Areas with almost no residents (parks, cemeteries, airports) and Rikers Island (whose
    # census residents are inmates) are excluded: their per-resident rates are meaningless,
    # and a low count there does not mean anything about the people who live elsewhere.
    sql = (f"WITH c AS (SELECT {d.key} AS key, {src.value_sql} AS {v} "
           f"FROM {src.table} {src.alias} WHERE {' AND '.join([*where, *d.where])} "
           f"GROUP BY {d.key}), pop AS ({d.names_sql}) "
           f"SELECT pop.name AS {d.name}, coalesce(c.{v}, 0) AS {v}, pop.population, "
           f"round(100000.0 * coalesce(c.{v}, 0) / pop.population, 1) AS {rate_col} "
           f"FROM pop LEFT JOIN c ON pop.key = c.key "
           f"WHERE pop.population >= {_population_floor(plan, b)} AND pop.kind = 'residential' "
           f"ORDER BY {rate_col} {_direction(plan)}, 1{_limit(plan, b)}")
    # A top-N list of rates: an "overall" rate over the listed areas would be meaningless.
    sem.columns[rate_col] = ColumnSemantics(rate_col, "ratio", None, None, 100000.0)
    sem.columns[d.name] = ColumnSemantics(d.name, "dimension")
    sem.order_by = rate_col
    return sql, sem


def _rate_change(src: Source, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
                 listed=None) -> tuple[str, ResultSemantics]:
    """Both periods' counts and rates per 100,000 residents, and the percent change of the rate.

    Per area (ranked by the ranking period's rate) when the plan has an area dimension,
    otherwise for the one scope. Rates are never added or averaged: each is its own count over
    the same 2020 Census population. A period inside the data's coverage with no rows for an
    area is a real zero; a period outside it has no figures (NULL), and so has the percent
    change whenever the earlier rate is zero or unknown.
    """
    earlier, later = comparison_windows(plan, start, end, ctx)
    b.use("comparison", "period")
    v = src.value_name
    dims = _dims(plan)
    rank = "earlier" if (plan.get("ranking_period") == earlier.start.year
                         and earlier.start.year != later.start.year) else "later"
    b.use("ranking_period")
    order_col = f"{rank}_per_100k_residents"
    cols = {"earlier": earlier, "later": later}
    sem = ResultSemantics({
        "population": ColumnSemantics("population", "non_additive"),
        "earlier_period": ColumnSemantics("earlier_period", "dimension"),
        "later_period": ColumnSemantics("later_period", "dimension"),
        f"earlier_{v}": ColumnSemantics(f"earlier_{v}", "non_additive"),
        f"later_{v}": ColumnSemantics(f"later_{v}", "non_additive"),
        "rate_percent_change": ColumnSemantics("rate_percent_change", "non_additive"),
    })
    if not dims or dims[0] == "year":
        b.use("by year")
        pop = _population_scope(scope, b)
        ctes, counts = [], {}
        for label, w in cols.items():
            if w.known:
                where = _filters(src, plan, b, w.start, w.end, scope, ctx)
                ctes.append(f"{label[0]} AS (SELECT {src.value_sql} AS n FROM {src.table} "
                            f"{src.alias} WHERE {' AND '.join(where)})")
                counts[label] = f"{label[0]}.n"
            else:
                counts[label] = "NULL::bigint"
        ctes.append(f"pop AS (SELECT {pop} AS population)")
        names = ", ".join(c.split(" AS ", 1)[0] for c in ctes)
        rates = {k: f"100000.0 * {c} / NULLIF(pop.population, 0)" for k, c in counts.items()}
        sql = (f"WITH {', '.join(ctes)} SELECT pop.population, "
               f"{b.bind(earlier.label)}::text AS earlier_period, "
               f"{counts['earlier']} AS earlier_{v}, "
               f"round({rates['earlier']}, 1) AS earlier_per_100k_residents, "
               f"{b.bind(later.label)}::text AS later_period, "
               f"{counts['later']} AS later_{v}, "
               f"round({rates['later']}, 1) AS later_per_100k_residents, "
               f"round(100.0 * (({rates['later']}) - ({rates['earlier']})) / "
               f"NULLIF({rates['earlier']}, 0), 1) AS rate_percent_change FROM {names}")
        for k in cols:
            sem.columns[f"{k}_per_100k_residents"] = ColumnSemantics(
                f"{k}_per_100k_residents", "ratio", f"{k}_{v}", "population", 100000.0)
        return sql, sem
    if dims[0] not in AREA_DIMENSIONS:
        raise _Unsupported("I can compare rates between periods by area only")

    d = _dimension(src, dims[0], scope, b, listed, populated=True)
    ctes = [f"pop AS ({d.names_sql})"]
    counts, joins = {}, []
    for label, w in cols.items():
        a = label[0]
        if not w.known:
            counts[label] = "NULL::bigint"
            continue
        where = [*_filters(src, plan, b, w.start, w.end, scope.cuts_only if d.replaces_scope else scope, ctx),
                 *d.where]
        ctes.append(f"{a} AS (SELECT {d.key} AS key, {src.value_sql} AS n "
                    f"FROM {src.table} {src.alias} WHERE {' AND '.join(where)} GROUP BY {d.key})")
        joins.append(f"LEFT JOIN {a} ON {a}.key = pop.key")
        # No row for a residential area in a covered period: it had no complaints (zero).
        counts[label] = f"coalesce({a}.n, 0)"
    ctes.append(
        f"r AS (SELECT pop.name, pop.population, {counts['earlier']} AS e_n, "
        f"{counts['later']} AS l_n, 100000.0 * {counts['earlier']} / pop.population AS e_rate, "
        f"100000.0 * {counts['later']} / pop.population AS l_rate FROM pop {' '.join(joins)} "
        f"WHERE pop.population >= {_population_floor(plan, b)} AND pop.kind = 'residential')")
    rank_expr = "r.e_rate" if rank == "earlier" else "r.l_rate"
    sql = (f"WITH {', '.join(ctes)} SELECT r.name AS {d.name}, r.population, "
           f"{b.bind(earlier.label)}::text AS earlier_period, r.e_n AS earlier_{v}, "
           f"round(r.e_rate, 1) AS earlier_per_100k_residents, "
           f"{b.bind(later.label)}::text AS later_period, r.l_n AS later_{v}, "
           f"round(r.l_rate, 1) AS later_per_100k_residents, "
           f"round(100.0 * (r.l_rate - r.e_rate) / NULLIF(r.e_rate, 0), 1) AS rate_percent_change "
           f"FROM r ORDER BY {rank_expr} {_direction(plan)} NULLS LAST, r.name{_limit(plan, b)}")
    sem.columns[d.name] = ColumnSemantics(d.name, "dimension")
    for k in cols:
        # A list of areas: an "overall" rate over the listed rows would be meaningless.
        sem.columns[f"{k}_per_100k_residents"] = ColumnSemantics(
            f"{k}_per_100k_residents", "ratio", None, None, 100000.0)
    sem.order_by = order_col
    return sql, sem


def _share_part(plan: dict, scope: Scope) -> list[str]:
    """Which limits are the part ("were in the subway") and so must not narrow the whole."""
    named = plan.get("share_part")
    present = [k for k in ("subway_premises", "completed", "age_group", "sex", "law_category",
                           "crime_types")
               if plan.get(k) not in (None, []) and (k == "completed" or plan.get(k) is not False)]
    if named and named != ["both"]:
        part = [k for k in named if k in present or (k == "areas" and scope.areas)]
        if {"areas", "crime_types"} <= set(part):
            raise _Ask("A share of what: of all crime in that area, or of the whole city's crime?")
        if len(part) == len(named):
            return part
        raise _Ask("A share of what? For example: what share of robberies were in the subway.")
    if _dims(plan):
        return []  # the distribution over the breakdown
    if len(present) == 1 and named != ["both"] and not scope.areas:
        return present  # with an area too, either could be the part: ask
    if not present:
        raise _Ask("A share of what? For example: what share of robberies were in the subway.")
    if named == ["both"]:
        raise _Ask("I can't put one crime type inside another in a share. I can give each count "
                   "separately. Would that help?")
    raise _Ask("Which is the whole and which is the part? For example: what share of robberies in "
               "Brooklyn were in the subway.")


def _share_words(src: Source, plan: dict, scope: Scope, part: list[str]) -> str:
    """"Part: in Brooklyn. Whole: all complaint records (Robbery).", so neither is guessed at."""
    def words(keys) -> str:
        out = []
        if "crime_types" in keys and plan.get("crime_types"):
            out.append(_join(list(plan["crime_types"])))
        for key, text in (("law_category", plan.get("law_category")),
                          ("completed", "completed" if plan.get("completed") else "attempted"),
                          ("sex", plan.get("sex")), ("age_group", f"ages {plan.get('age_group')}"),
                          ("subway_premises", "in the subway")):
            if key in keys and plan.get(key) is not None and (plan.get(key) or key == "completed"):
                out.append(str(text))
        if "areas" in keys and (scope.areas or scope.cuts):
            out.append(f"in {scope.label()}")
        return ", ".join(out)

    rest = words([k for k in (*FILTERS, "areas") if k not in part])
    return f"Part: {words(part)}. Whole: all {src.noun}{f' ({rest})' if rest else ' citywide'}."


def _value_where(src: Source, cond: str) -> str:
    """The figure for the records that meet `cond`, 0 when there are none."""
    inner = re.fullmatch(r"coalesce\((sum\(.+?\)), 0\)", src.value_sql)
    return f"coalesce({inner[1] if inner else src.value_sql} FILTER (WHERE {cond}), 0)"


def _share(src: Source, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
           listed=None) -> tuple[str, ResultSemantics]:
    """A part over its whole. The part's own limits apply to the part only; everything else
    applies to both."""
    dims = _dims(plan)
    if len(dims) > 1:
        raise _Unsupported("I can break a share down by one thing at a time", "Please choose one of them.")
    v = src.value_name
    part = _share_part(plan, scope)
    whole_scope = Scope() if "areas" in part else scope
    d = _dimension(src, dims[0], whole_scope, b, listed) if dims else None
    where = _filters(src, plan, b, start, end,
                     whole_scope.cuts_only if d and d.replaces_scope else whole_scope, ctx, skip=tuple(part))
    group = ""
    rest = d is not None and d.names_sql is not None and d.open_where is not None and not part
    if d:
        where += (d.open_where or ()) if rest else d.where or (f"{d.key} IS NOT NULL",)
        group = f" GROUP BY {d.key}"
    if part:
        conds = [c for k in part if k != "areas" and (c := _condition(src, plan, b, k))]
        if "areas" in part:
            conds += _scope_filters(src, b, scope)
        cond = " AND ".join(conds)
        b.use("share_part")
        b.note(_share_words(src, plan, scope, part))
        key = f"{d.key} AS k, " if d else ""
        inner = (f"SELECT {key}{_value_where(src, cond)} AS matching, "
                 f"{src.value_sql} AS whole FROM {src.table} {src.alias} "
                 f"WHERE {' AND '.join(where)}{group}")
        sem = ResultSemantics({
            "matching": ColumnSemantics("matching", "additive"),
            f"all_{v}": ColumnSemantics(f"all_{v}", "additive"),
            "share_pct": ColumnSemantics("share_pct", "ratio", "matching", f"all_{v}", 100.0)})
        value = "round(100.0 * r.matching / NULLIF(r.whole, 0), 1)"
        cols = f"r.matching, r.whole AS all_{v}, {value} AS share_pct"
    else:
        inner = (f"SELECT {d.key} AS k, {src.value_sql} AS whole FROM {src.table} {src.alias} "
                 f"WHERE {' AND '.join(where)}{group}")
        sem = ResultSemantics({
            v: ColumnSemantics(v, "additive"),
            "share_pct": ColumnSemantics("share_pct", "ratio", None, None, 100.0)}, order_by=v)
        cols = (f"r.whole AS {v}, round(100.0 * r.whole / NULLIF(sum(r.whole) OVER (), 0), 1) "
                "AS share_pct")
        b.use("share_part")
    if not d:
        return f"WITH r AS ({inner}) SELECT {cols} FROM r", sem
    sem.columns[d.name] = ColumnSemantics(d.name, "dimension")
    order = "share_pct" if part else v
    sem.order_by = order
    ctes, name, join = f"r AS ({inner})", "r.k", "FROM r"
    if d.names_sql:
        ctes += f", n AS ({d.names_sql})"
        name, join = "n.name", "FROM r JOIN n ON n.key = r.k"
    if rest:
        ctes += (f", j AS (SELECT n.name AS k, r.whole {join} UNION ALL SELECT '{NOT_RECORDED}', {_no_area('r.k', 'r.whole')} "
                 "HAVING sum(r.whole) > 0)")
        name, join = "r.k", "FROM j r"
    sql = (f"WITH {ctes} SELECT {name} AS {d.name}, {cols} {join} "
           f"ORDER BY {', '.join([*_last(name, d.name), f'{order} {_direction(plan)}'])}, 1")
    b.use("sort")
    if plan.get("top_n"):
        sql += _limit(plan, b)
    return sql, sem


@dataclass(frozen=True)
class Window:
    """One side of a period comparison."""

    start: dt.date
    end: dt.date
    known: bool  # inside the data's coverage: no rows there means zero, not "no data"

    @property
    def label(self) -> str:
        return f"{self.start.isoformat()} to {self.end.isoformat()}"


def comparison_windows(plan: dict, start: dt.date, end: dt.date,
                       ctx: dict) -> tuple[Window, Window]:
    """(earlier, later): the two periods a comparison sets side by side.

    same_period_last_year: this year to date against the same dates a year before;
    previous_year, or a period within one year: that period against the same dates a year
    earlier; otherwise the first year of the period against the last. When the last year is
    still running, both sides cover the same dates of their year.
    """
    cmp = plan.get("comparison", "none")
    through = dt.date.fromisoformat(str(ctx["data_through"]))

    def back(d: dt.date, years: int = 1) -> dt.date:
        return dt.date.fromisoformat(shift_year(d.isoformat(), -years))

    if cmp == "same_period_last_year" and not plan.get("time_start"):
        later = (dt.date(through.year, 1, 1), through)
        earlier = (dt.date(through.year - 1, 1, 1), back(through))
    elif cmp in ("previous_year", "same_period_last_year") or start.year == end.year:
        later, earlier = (start, end), (back(start), back(end))
    else:
        stop = min(dt.date(end.year, 12, 31), through)
        later = (dt.date(end.year, 1, 1), stop)
        earlier = (dt.date(start.year, 1, 1), back(stop, end.year - start.year)
                   if stop < dt.date(end.year, 12, 31) else dt.date(start.year, 12, 31))

    def window(a: dt.date, z: dt.date) -> Window:
        return Window(a, z, DATA_START <= a and z <= through)

    return window(*earlier), window(*later)


def _check_windows(plan: dict, start: dt.date, end: dt.date, ctx: dict) -> None:
    """The comparisons the windows above can represent; anything else is declined, because a
    different pair of periods would be shown under the question's name."""
    if plan.get("comparison") == "same_period_last_year":
        return
    through = dt.date.fromisoformat(str(ctx["data_through"]))
    full = (start.month, start.day) == (1, 1) and ((end.month, end.day) == (12, 31) or end >= through)
    offer = "I can compare whole years, or the same dates a year apart."
    if plan.get("comparison") == "previous_year":
        if start.year != end.year:
            raise _Unsupported("a period of several years has no single year before it", offer)
        return
    if start.year == end.year and not full:
        raise _Unsupported("I can't compare two parts of the same year yet", offer)
    if start.year != end.year and not full:
        raise _Unsupported("I can't compare parts of two different years yet", offer)


def _change(src: Source, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
            listed=None) -> tuple[str, ResultSemantics]:
    """Each period's count, side by side, with the percent change: for one scope, or for every
    value of one breakdown (ranked by the change in the count)."""
    dims = [d for d in _dims(plan) if d != "year"]  # the two periods are the yearly breakdown
    b.use("by year", "comparison", "period")
    if len(dims) > 1:
        raise _Unsupported("I can compare two periods by one breakdown at a time")
    earlier, later = comparison_windows(plan, start, end, ctx)
    v = src.value_name
    sem = ResultSemantics({
        "earlier_period": ColumnSemantics("earlier_period", "dimension"),
        "later_period": ColumnSemantics("later_period", "dimension"),
        f"earlier_{v}": ColumnSemantics(f"earlier_{v}", "non_additive"),
        f"later_{v}": ColumnSemantics(f"later_{v}", "non_additive"),
        "percent_change": ColumnSemantics("percent_change", "non_additive"),
    })
    if dims:
        return _change_by(src, plan, b, earlier, later, dims[0], scope, ctx, listed, sem)
    selects = []
    for w in (earlier, later):
        label = f"{b.bind(w.label)}::text AS period"
        if not w.known:  # before the data starts: no figure, not zero
            selects.append(f"SELECT {label}, NULL::bigint AS {v}")
            continue
        where = _filters(src, plan, b, w.start, w.end, scope, ctx)
        selects.append(f"SELECT {label}, "
                       f"{src.value_sql} AS {v} FROM {src.table} {src.alias} "
                       f"WHERE {' AND '.join(where)}")
    sql = (f"WITH e AS ({selects[0]}), l AS ({selects[1]}) "
           f"SELECT e.period AS earlier_period, e.{v} AS earlier_{v}, "
           f"l.period AS later_period, l.{v} AS later_{v}, "
           f"round(100.0 * (l.{v} - e.{v}) / NULLIF(e.{v}, 0), 1) AS percent_change "
           f"FROM e CROSS JOIN l")
    return sql, sem


def _change_by(src: Source, plan: dict, b: _Builder, earlier: Window, later: Window, dim: str,
               scope: Scope, ctx, listed, sem: ResultSemantics) -> tuple[str, ResultSemantics]:
    v = src.value_name
    if not (earlier.known and later.known):
        raise _Unsupported("one of the two periods is outside the data",
                           "Records run from 2006 to the latest published date.")
    d = _dimension(src, dim, scope, b, listed)
    ctes = []
    rest = d.names_sql is not None and d.open_where is not None
    for a, w in (("e", earlier), ("l", later)):
        where = [*_filters(src, plan, b, w.start, w.end, scope.cuts_only if d.replaces_scope else scope, ctx),
                 *((d.open_where or ()) if rest else d.where or (f"{d.key} IS NOT NULL",))]
        ctes.append(f"{a} AS (SELECT {d.key} AS k, {src.value_sql} AS v FROM {src.table} {src.alias} "
                    f"WHERE {' AND '.join(where)} GROUP BY {d.key})")
    if d.names_sql:
        ctes.append(f"n AS ({d.names_sql})")
        name = "n.name"
        join = "FROM n LEFT JOIN e ON e.k = n.key LEFT JOIN l ON l.k = n.key" + (
            " WHERE e.k IS NOT NULL OR l.k IS NOT NULL" if d.partial else "")
    else:
        name, join = "coalesce(e.k, l.k)", "FROM e FULL JOIN l ON l.k = e.k"
    e, n = "coalesce(e.v, 0)", "coalesce(l.v, 0)"
    diff = f"{v}_change"
    lost = [f"(SELECT coalesce(sum(x.v), 0)::bigint FROM {a} x WHERE NOT EXISTS (SELECT 1 FROM n WHERE n.key = x.k))" for a in "el"]
    row = f" UNION ALL SELECT * FROM (SELECT '{NOT_RECORDED}' AS name, {lost[0]} AS e, {lost[1]} AS l) u WHERE u.e + u.l > 0" if rest else ""
    ctes.append(f"r AS (SELECT {name} AS name, {e} AS e, {n} AS l {join}{row})")
    sql = (f"WITH {', '.join(ctes)} SELECT r.name AS {d.name}, "
           f"{b.bind(earlier.label)}::text AS earlier_period, r.e AS earlier_{v}, "
           f"{b.bind(later.label)}::text AS later_period, r.l AS later_{v}, "
           f"r.l - r.e AS {diff}, "
           f"round(100.0 * (r.l - r.e) / NULLIF(r.e, 0), 1) AS percent_change FROM r ")
    sem.columns[d.name] = ColumnSemantics(d.name, "dimension")
    sem.columns[diff] = ColumnSemantics(diff, "non_additive")
    if dim in PERIOD_DIMENSIONS and not _ranked(plan) and not plan.get("sort"):
        order = "r.name" if dim != "day_of_week" else \
            "array_position(ARRAY['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'], r.name)"
        return sql + f"ORDER BY {order}", sem
    by_percent = bool(plan.get("rank_by_percent"))
    b.use("rank_by_percent", "sort")
    sem.order_by = "percent_change" if by_percent else diff
    sql += f"ORDER BY {', '.join([*_last('r.name', dim), f'{sem.order_by} {_direction(plan)}'])} NULLS LAST, r.name"
    # A named list of areas is shown whole unless the question asks for its top few.
    if plan.get("top_n") or (_ranked(plan) and listed is None):
        sql += _limit(plan, b)
    return sql, sem


def _arrest_ratio(src: Source, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
                  listed=None) -> tuple[str, ResultSemantics]:
    dims = _dims(plan)
    if len(dims) > 1 or (dims and dims[0] not in ("year", "crime_type", "borough")):
        raise _Unsupported("arrests per 100 complaints can be broken down by year, crime type or "
                           "borough only")
    for key, word in (("age_group", "age"), ("sex", "sex"), ("completed", "attempted crimes"),
                      ("subway_premises", "the subway")):
        if plan.get(key) not in (None, False):
            raise _Unsupported("arrests per 100 complaints compares two tables, and only one of "
                               f"them records {word}", "I can count the arrests or the complaints alone.")
    parts = []
    for s in (ARRESTS, COMPLAINTS):
        where = _filters(s, plan, b, start, end, scope, ctx)
        if dims:
            d = _dimension(s, dims[0], CITY, b)
            key = d.key if dims[0] == "year" else f"coalesce({d.key}, '{NOT_RECORDED}')"
            parts.append(f"SELECT {key} AS k, count(*) AS n FROM {s.table} {s.alias} "
                         f"WHERE {' AND '.join(where)} GROUP BY {key}")
        else:
            parts.append(f"SELECT count(*) AS n FROM {s.table} {s.alias} "
                         f"WHERE {' AND '.join(where)}")
    ratio = ("round(100.0 * coalesce(a.n, 0) / NULLIF(c.n, 0), 1) "
             "AS arrests_per_100_complaints")
    sem = ResultSemantics({
        "arrests": ColumnSemantics("arrests", "additive"),
        "complaints": ColumnSemantics("complaints", "additive"),
        "arrests_per_100_complaints": ColumnSemantics("arrests_per_100_complaints", "ratio",
                                                      "arrests", "complaints", 100.0),
    })
    if not dims:
        return (f"WITH a AS ({parts[0]}), c AS ({parts[1]}) SELECT a.n AS arrests, "
                f"c.n AS complaints, {ratio} FROM a CROSS JOIN c"), sem
    sem.columns[dims[0]] = ColumnSemantics(dims[0], "dimension")
    last = _last("coalesce(c.k, a.k)", dims[0])
    if last:  # two groups without a borough are not the same cases, so they have counts and no ratio
        ratio = f"CASE WHEN NOT {last[0]} THEN {ratio.split(' AS ')[0]} END AS arrests_per_100_complaints"
    order = [*last, "1"]
    if _ranked(plan) or plan.get("sort"):
        order = [*last, f"arrests_per_100_complaints {_direction(plan)} NULLS LAST", "1"]
        sem.order_by = "arrests_per_100_complaints"
        b.use("sort")
    sql = (f"WITH a AS ({parts[0]}), c AS ({parts[1]}) SELECT coalesce(c.k, a.k) AS {dims[0]}, "
           f"coalesce(a.n, 0) AS arrests, coalesce(c.n, 0) AS complaints, {ratio} "
           f"FROM c FULL JOIN a ON a.k = c.k ORDER BY {', '.join(order)}")
    return sql + (_limit(plan, b) if plan.get("top_n") else ""), sem


def _subway(src, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
            listed=None) -> tuple[str, ResultSemantics]:
    _whole_years(start, end, ctx, "subway ridership figures")
    dims = _dims(plan)
    if [d for d in dims if d not in ("station", "year", "borough")]:
        raise _Unsupported("subway ridership figures can be broken down by station, borough or year only")
    where = [f"year BETWEEN {b.bind(start.year)} AND {b.bind(end.year)}"]
    b.use("period", "subway_premises", "by year")
    if scope.areas or scope.cuts:
        if any(a["area_type"] != "borough" for a in (*scope.areas, *scope.cuts)):
            raise _Unsupported("subway ridership figures are published by station and borough only")
        if scope.areas:
            where.append(f"borough = ANY({b.bind([a['name'] for a in scope.areas])})")
            b.use("areas")
        if scope.cuts:
            where.append(f"borough <> ALL({b.bind([a['name'] for a in scope.cuts])})")
            b.use("cuts")
    sem = ResultSemantics({
        "complaints": ColumnSemantics("complaints", "additive"),
        "ridership": ColumnSemantics("ridership", "additive"),
        "per_million_riders": ColumnSemantics("per_million_riders", "ratio", "complaints",
                                              "ridership", 1e6),
    })
    if "station" in dims or (plan.get("metric") == "ranking" and "borough" not in dims):
        b.use("by station")
        if "borough" in dims:
            raise _Unsupported("I can list stations or boroughs, not both at once")
        if plan.get("metric") != "per_million_riders":  # "the most complaints": the count, not the rate
            sem = ResultSemantics({"complaints": ColumnSemantics("complaints", "additive"),
                                   "station_complex": ColumnSemantics("station_complex", "dimension"),
                                   "year": ColumnSemantics("year", "dimension")}, order_by="complaints")
            return (f"SELECT station_complex, year, complaints FROM subway_station_stats WHERE {' AND '.join(where)} "
                    f"ORDER BY complaints {_direction(plan)}, station_complex{_limit(plan, b)}"), sem
        sql = (f"SELECT station_complex, year, complaints, ridership, per_million_riders "
               f"FROM subway_station_stats WHERE {' AND '.join(where)} AND ridership >= 1000000 "
               f"ORDER BY per_million_riders {_direction(plan)}{_limit(plan, b)}")
        b.note("Stations with under 1,000,000 riders in the year are left out.")
        sem.columns["per_million_riders"] = ColumnSemantics("per_million_riders", "ratio",
                                                            None, None, 1e6)
        sem.order_by = "per_million_riders"
        return sql, sem
    group = ["borough", "year"] if "borough" in dims else ["year"]
    b.use("by borough")
    order = ", ".join(group)
    if "borough" in dims and (_ranked(plan) or plan.get("sort")):
        order = f"per_million_riders {_direction(plan)}"
        sem.order_by = "per_million_riders"
        b.use("sort")
    sql = (f"SELECT {', '.join(group)}, sum(complaints) AS complaints, sum(ridership) AS ridership, "
           f"round(1e6 * sum(complaints) / NULLIF(sum(ridership), 0), 1) AS per_million_riders "
           f"FROM subway_station_stats WHERE {' AND '.join(where)} GROUP BY {', '.join(group)} "
           f"ORDER BY {order}")
    return sql + (_limit(plan, b) if plan.get("top_n") and "borough" in dims else ""), sem


def _compstat(src, plan: dict, b: _Builder, start, end, scope: Scope, ctx,
              listed=None) -> tuple[str, ResultSemantics]:
    """NYPD's latest weekly summary, and nothing older or finer than it publishes."""
    offer = "I can give the latest published week, citywide or for one precinct."
    today = dt.date.fromisoformat(str(ctx["today"]))
    try:
        first = dt.date.fromisoformat(plan["time_start"]) if plan.get("time_start") else None
        last = dt.date.fromisoformat(plan["time_end"]) if plan.get("time_end") else None
    except ValueError:
        first = last = None
    recent = today - dt.timedelta(days=14)
    if (last and last < recent) or (first and first < today - dt.timedelta(days=35)
                                    and first != dt.date(today.year, 1, 1)):
        raise _Unsupported("the CompStat summary here holds only the latest week", offer)
    b.use("period")
    types = plan.get("crime_types") or []
    missing = [t for t in types if t not in COMPSTAT_CATEGORIES]
    if missing:
        raise _Unsupported(f"the CompStat summary has no figure for {_join(missing)}", offer)
    cats = [COMPSTAT_CATEGORIES[t] for t in types]
    b.use("crime_types")
    if plan.get("law_category") == "Felony" and not types:
        b.use("law_category")  # its headline figure: the seven major felonies, named in the row
    where = ["week_end = (SELECT max(week_end) FROM compstat_weekly)"]
    single = scope.single
    if single and single["area_type"] == "precinct":
        where.append(f"area_type = 'precinct' AND area_id = {b.bind(str(single['id']))}")
        b.use("areas")
    elif not scope.whole_city:
        raise _Unsupported("the CompStat summary here is citywide or by precinct", offer)
    else:
        where.append("area_type = 'city'")
    if _dims(plan) == ["crime_type"] and cats:
        b.use("by crime_type")
    where.append(f"category = ANY({b.bind(cats or ['Total major felonies'])})")
    sql = ("SELECT week_end, area_name, category, week, week_prev, d28, d28_prev, ytd, ytd_prev "
           f"FROM compstat_weekly WHERE {' AND '.join(where)} ORDER BY category")
    b.use("comparison")  # each row has the same window a year earlier (the *_prev columns)
    cols = ("week", "week_prev", "d28", "d28_prev", "ytd", "ytd_prev")
    # Different windows of the same counts: adding them up would double count.
    return sql, ResultSemantics({c: ColumnSemantics(c, "non_additive") for c in cols})


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ── entry point ─────────────────────────────────────────────────────────────────────────

# What a limit is called when it could not be applied.
_WORDS = {
    "areas": "the place", "cuts": "the area left out", "cut_within": "the areas that are left", "listed": "the list of areas",
    "crime_types": "the crime type", "law_category": "felony or misdemeanor",
    "completed": "completed or attempted", "subway_premises": "the subway",
    "role": "victims or suspects", "age_group": "the age group", "sex": "the sex",
    "shooting_measure": "people shot", "period": "the dates", "comparison": "the comparison",
    "top_n": "the number of rows", "sort": "the order", "share_part": "the share",
    "rank_by_percent": "ranking by percent", "ranking_period": "the ranking year",
    "min_population": "the smallest population", "average_per": "the average",
}


def _required(plan: dict, scope: Scope, listed: list[dict] | None) -> set[str]:
    """The name of every constraint this plan holds. Each must be used by the query."""
    need = {"period"}
    for key in ("crime_types", "law_category", "subway_premises", "age_group", "sex", "role"):
        if plan.get(key):
            need.add(key)
    if plan.get("completed") is not None:
        need.add("completed")
    if plan.get("shooting_measure") == "victims":
        need.add("shooting_measure")
    if scope.areas:
        need.add("areas")
    if scope.cuts:
        need.add("cuts")
        if plan.get("cut_within"):
            need.add("cut_within")
    if listed is not None:
        need.add("listed")
    dims = _dims(plan)
    need |= {f"by {d}" for d in dims}
    if dims and plan.get("top_n"):
        need.add("top_n")
    if dims and plan.get("sort") and plan.get("metric") != "trend":
        need.add("sort")
    if compares_periods(plan) or (plan.get("comparison") == "between_periods" and "year" not in dims):
        need.add("comparison")  # two periods asked for: one total over both is not an answer
    if plan.get("metric") == "share" and plan.get("share_part"):
        need.add("share_part")
    if plan.get("rank_by_percent"):
        need.add("rank_by_percent")
    if plan.get("average_per"):
        need.add("average_per")
    if plan.get("ranking_period") and dims and plan.get("metric") == "rate_per_100k":
        need.add("ranking_period")
    if plan.get("metric") == "rate_per_100k" and set(dims) & set(AREA_DIMENSIONS) and \
            (plan.get("min_population") or 0) > MIN_RATE_POPULATION:
        need.add("min_population")
    return need


def _average(plan: dict, start: dt.date, end: dt.date, scopes: list[Scope], listed) -> int:
    """How many whole months or years an average is over. The mean itself is worked out from the
    rows, in code (agent.build_evidence)."""
    unit, after = plan["average_per"], end + dt.timedelta(days=1)
    if len(scopes) > 1 or listed is not None or _dims(plan) != [unit]:
        raise _Unsupported("I can only work out an average for one place at a time")
    if unit == "month":
        whole, n = start.day == after.day == 1, (after.year - start.year) * 12 + after.month - start.month
        if whole and start.year != end.year:
            raise _Unsupported("I can only work out a monthly average within one year")
    else:
        whole = (start.month, start.day) == (after.month, after.day) == (1, 1)
        n = after.year - start.year
    if not whole or n < 2:
        raise _Unsupported(f"I can only work out an average over two or more whole {unit}s of data",
                           f"I can give the total, or the figure for each {unit}.")
    return n


def _note_partial(plan: dict, b: _Builder, start: dt.date, end: dt.date, ds: str,
                  ctx: dict) -> None:
    """A row for part of a year or month says so: it is not that year's or month's total."""
    if ds in ("subway", "compstat") or compares_periods(plan):
        return
    dims = _dims(plan)
    if "month" in dims and ((start.year, start.month) != (end.year, end.month)) and start.year == end.year:
        if start.day != 1:
            b.note(f"{start:%B} {start.year} is counted from {start.isoformat()} only, not the whole month.")
        if (end + dt.timedelta(days=1)).day != 1:
            b.note(f"{end:%B} {end.year} is counted up to {end.isoformat()} only, not the whole month.")
    if "year" in dims:
        if (start.month, start.day) != (1, 1):
            b.note(f"{start.year} is counted from {start.isoformat()} only, not the whole year.")
        if (end.month, end.day) != (12, 31) and end.isoformat() != str(ctx["data_through"]):
            b.note(f"{end.year} is counted up to {end.isoformat()} only, not the whole year.")


def _output_columns(sql: str) -> list[str]:
    names = sqlglot.parse_one(sql, read="postgres").named_selects
    if not names or any(not n.isidentifier() for n in names):
        raise _Unsupported("unnamed output columns")
    return names


def _builder(plan: dict):
    metric, ds = plan.get("metric", "count"), plan.get("dataset", "complaints")
    if ds == "subway":
        if metric not in ("per_million_riders", "ranking", "count", "trend"):
            raise _Unsupported("subway ridership figures are complaints per million riders only",
                               "I can give that figure, or count the complaints recorded in the subway.")
        if compares_periods(plan):
            raise _Unsupported("I can't compare subway ridership figures between periods yet",
                               "I can list them by year.")
        return _subway
    if ds == "compstat":
        if metric not in ("count", "percent_change", "trend"):
            raise _Unsupported("the CompStat summary has weekly counts only")
        return _compstat
    if metric == "rate_per_100k":
        return _rate  # one period, or both periods of a comparison (_rate_change)
    if compares_periods(plan):
        if metric not in ("count", "trend", "ranking", "percent_change"):
            # A share or ratio is not a count: never answer its change with counts.
            raise _Unsupported("I can compare counts and rates between periods, not shares or ratios",
                               "I can give the figure for each period separately.")
        return _change
    build = {"arrests_per_100_complaints": _arrest_ratio, "share": _share, "count": _count,
             "trend": _count, "ranking": _count}.get(metric)
    if build is None:
        raise _Unsupported(f"that measure is not available for {ds}")
    return build


def _scopes(areas: list[dict], cuts: list[dict], mode: str, with_city: bool = False) -> list[Scope]:
    if with_city and areas:  # the areas, and the whole city as one more figure
        return [*_scopes(areas, cuts, mode), CITY]
    if not areas or mode in ("together", "within") or len(areas) == 1:
        return [Scope(tuple(areas), tuple(cuts), mode if len(areas) > 1 else "together")]
    return [Scope((a,), tuple(cuts)) for a in areas]


def compile_plan(plan: dict, places: list[dict], ctx: dict,
                 listed: list[dict] | None = None,
                 neighbors_of: dict | None = None) -> Compiled | Clarify | Unsupported:
    """Compile a semantic plan to SQL, ask for clarification, or say which limit can't be applied.

    `places` are resolved places; one with `cut` set is an area to leave out. `listed` asks for
    one row per given area (the areas bordering `neighbors_of`), with zeros."""
    areas = [p["primary"] for p in places if p.get("primary") and not p.get("cut")]
    cuts = [p["primary"] for p in places if p.get("primary") and p.get("cut")]
    mode = plan.get("area_mode") or "each"
    kinds = {a["area_type"] for a in areas}
    with_city = bool(plan.get("with_city")) and bool(areas) and listed is None
    one_kind = len(kinds) == 1 and kinds <= set(NAME_JOIN) and len(areas) <= MAX_LISTED
    if mode == "each" and listed is None and not with_city and one_kind and len(areas) > 1 and \
            _dims(plan) == list(kinds):
        listed, areas = areas, []  # "which two of precincts 14, 25 and 40": one ranked list
    elif mode == "each" and listed is None and len(areas) > MAX_AREAS:
        # "precincts 40 to 52": one row per area instead of one block per area
        if one_kind and not _dims(plan):
            listed, areas = areas, []
        else:
            return Clarify(f"I can compare at most {MAX_AREAS} areas at once; which ones matter most?")
    if listed is not None:
        kind = listed[0]["area_type"]
        extra = [d for d in _dims(plan) if d not in (kind, "year")]
        plan = {**plan, "dimensions": [kind, *extra]}
        areas = []
    metric, ds = plan.get("metric", "count"), plan.get("dataset", "complaints")
    if ds == "demographics" and (kinds | {c["area_type"] for c in cuts}) & {"neighborhood", "council_district"}:
        return Clarify("Victim and suspect profiles are published by precinct and borough, not "
                       "by neighborhood or council district. Should I use the precinct or the "
                       "borough instead?")
    b = _Builder()
    scopes = _scopes(areas, cuts, mode, with_city)
    try:
        start, end = plan_period(plan, ctx)
        if start > end and ds != "compstat":
            return Clarify(f"There is no data for that period: complaint data runs from "
                           f"2006-01-01 to {ctx['data_through']}.")
        build = _builder(plan)
        if compares_periods(plan) and ds != "compstat":
            _check_windows(plan, start, end, ctx)
        src = _source(plan) if ds not in ("subway", "compstat") else None
        if len(scopes) == 1:
            sql, sem = build(src, plan, b, start, end, scopes[0], ctx, listed)
        else:
            # One labelled block per requested area: every area gets its own rows.
            blocks, used = [], None
            for s in scopes:
                b.used = set()
                inner, sem = build(src, plan, b, start, end, s, ctx, listed)
                # The inner columns by name (never q.*, which the read-only guard refuses).
                cols = ", ".join(f"q.{c}" for c in _output_columns(inner))
                blocks.append(f"SELECT {b.bind(s.label())}::text AS area, {cols} FROM ({inner}) q")
                got = b.used | ({"areas", "cuts"} if s is CITY else set())  # the city has no area
                used = got if used is None else used & got  # every block applied it
            b.used = used or set()
            sql = " UNION ALL ".join(blocks)
            sem.columns["area"] = ColumnSemantics("area", "dimension")
            if len(kinds) > 1 or with_city:
                # A neighborhood and its borough share records: a total would count them twice.
                sem.columns = {c: (ColumnSemantics(c, "non_additive") if s.kind == "additive" else s)
                               for c, s in sem.columns.items()}
        if cuts and not areas and plan.get("cut_within"):
            b.note(f"Records with no recorded {KIND_NOUN.get(plan['cut_within'], plan['cut_within'])} are not counted.")
        elif cuts and not areas and "borough" not in _dims(plan):
            b.note("Records with no published location are included, because the data does not say "
                   "they were in the area left out.")
        _note_partial(plan, b, start, end, ds, ctx)
        average_over = _average(plan, start, end, scopes, listed) if plan.get("average_per") else 0
        if average_over:
            b.use("average_per")
        missing = _required(plan, Scope(tuple(areas), tuple(cuts)), listed) - b.used
        if missing:
            raise _Unsupported("I can't apply " + _join(sorted(
                _WORDS.get(m) or "a breakdown " + m.replace("_", " ") for m in missing))
                + " to that measure")
    except _Ask as q:
        return Clarify(str(q))
    except _Unsupported as u:
        return Unsupported([u.limit], u.offer)
    description = _describe(plan, b, scopes, ds, metric, start, end, ctx, listed, sem, neighbors_of)
    if average_over:
        description["average"] = {"per": plan["average_per"], "over": average_over}
    try:
        problems = contract.violations(plan, _output_columns(sql), sem, description)
    except _Unsupported:
        problems = ["unnamed output columns"]
    if problems:
        # Plan fields and column names only: never the question.
        log.warning("compiled query does not have the shape the plan asks for: %s", problems)
        return Unsupported(["I can't produce every part of that in one result"],
                           "Try asking for fewer things at once, for example one measure or one period.")
    return Compiled(sql=sql, params=b.params, semantics=sem, dataset=ds,
                    db="crime", description=description)


def _describe(plan, b: _Builder, scopes: list[Scope], ds, metric, start, end, ctx, listed,
              sem, neighbors_of=None) -> dict:
    """What the query covers. Built from the constraints it used, not from the request."""
    def named(s: Scope) -> str:
        if s.whole_city:
            return "citywide"
        one = s.single
        return f"{one['area_type'].replace('_', ' ')} {one['name']}" if one else s.label()

    used = b.used
    flat = [a for s in scopes for a in s.areas]
    subway = "subway_premises" in used and (bool(plan.get("subway_premises")) or ds == "subway")
    out = {
        "dataset": ds, "metric": metric,
        "period": "the latest published CompStat week" if ds == "compstat" else
        f"{start.isoformat()} to {end.isoformat()}",
        "areas": [f"{KIND_NOUN[a['area_type']]} {a['name']}" for a in listed] if listed is not None
        else [named(s) for s in scopes],
        "area_keys": [list(geo.key_of(a)) for a in (listed if listed is not None else flat)],
        "area_mode": "each" if len(scopes) > 1 or listed is not None else scopes[0].mode,
        "with_city": CITY in scopes and bool(flat),
        **({"neighbors_of": list(geo.key_of(neighbors_of))} if neighbors_of else {}),
        "cut_keys": [list(geo.key_of(a)) for a in scopes[0].cuts],
        "crime_types": plan.get("crime_types") if plan.get("crime_types") and "crime_types" in used
        else ["all"],
        "dimensions": _dims(plan),
        "filters": {k: plan[k] for k in ("law_category", "completed", "age_group", "sex",
                                         "shooting_measure")
                    if k in used and (plan.get(k) not in (None, False, "incidents")
                                      or (k == "completed" and plan.get(k) is False))},
        "comparison": plan.get("comparison", "none"),
        "applied": sorted(used),
    }
    if subway or ds == "subway":
        out["filters"]["subway_premises"] = True
    if ds == "demographics":
        out["filters"]["role"] = plan.get("role") or "victim"
    if ds not in ("subway", "compstat") and compares_periods(plan):
        earlier, later = comparison_windows(plan, start, end, ctx)
        out |= {"earlier_period": earlier.label, "later_period": later.label,
                "include_percent_change": bool(plan.get("include_percent_change"))}
    if metric == "rate_per_100k":
        out["population"] = "2020 Census residents"
        if any(d in AREA_DIMENSIONS for d in _dims(plan)):
            out["filters"] |= {
                "min_population": max(MIN_RATE_POPULATION, int(plan.get("min_population") or 0)),
                "residential_only": True}
    for key in ("top_n", "sort", "ranking_period"):
        if plan.get(key):
            out[key] = plan[key]
    if sem.order_by:
        out["order_by"] = sem.order_by
    asked = plan.get("time_start")
    if asked and asked < DATA_START.isoformat() and ds != "compstat":
        b.note("Records start on 2006-01-01, so earlier dates are not covered.")
    if b.notes:
        out["notes"] = list(b.notes)
    return out
