"""Deterministic, parameterised SQL for the common analytical questions.

The semantic plan (semantic.py) plus the resolved places compile to one SQL statement with
bound parameters. No user text is ever concatenated into SQL: identifiers come from the fixed
tables below, values travel as psycopg parameters (%(name)s).

Covered (the operations of the evaluation set): counts, rankings and trends over complaints,
arrests and shootings; rates per 100,000 residents (2020 Census, with the population filters
that keep parks, airports, cemeteries and Rikers Island out of rate rankings); shares;
arrests per 100 complaints; percent change between periods; victim and suspect profiles;
subway crime per million riders; the latest CompStat week. Anything else returns None and the
agent falls back to the guarded LLM SQL writer.

Measure, comparison and ranking compose: a rate plan with a period comparison compiles to both
periods' counts and rates per area (or for one area), the percent change of the rate, ranked by
the rate of the ranking period. Every compiled query is then checked against the plan
(`contract.violations`): a result that lost a requested dimension or measure is declined, never
answered as if it were what was asked.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field

import sqlglot

from nyc_crime_rag import contract
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics
from nyc_crime_rag.semantic import (
    AREA_DIMENSIONS,
    CATEGORIES,
    MIN_RATE_POPULATION,
    compares_periods,
    shift_year,
)

CITY_POPULATION_SQL = "(SELECT sum(population) FROM neighborhood_names)"
DATA_START = dt.date(2006, 1, 1)
log = logging.getLogger(__name__)
MAX_AREAS = 6
DEFAULT_TOP_N = 10


@dataclass
class Compiled:
    sql: str
    params: dict
    semantics: ResultSemantics
    dataset: str
    db: str = "crime"  # crime | analytics
    description: dict = field(default_factory=dict)  # exact parameters, for the evidence packet


@dataclass
class Clarify:
    question: str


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
    # How the table writes a sex, where that is not the plan's own word.
    sex_values: tuple[tuple[str, str], ...] = ()


COMPLAINTS = Source(
    "crime_incidents", "ci", "count(*)", "complaints", 'ci."INCIDENT_DATE"', 'ci."YEAR"',
    'ci."CRIME_TYPE_CLEAN"', 'ci."CRIME_CATEGORY"', 'ci."LAW_CATEGORY"', 'ci."BOROUGH"',
    'ci."PRECINCT"', 'ci."NTA_CODE"', 'ci."COUNCIL_DISTRICT"',
    completed='ci."COMPLETED"', premises='ci."PREMISES"')
ARRESTS = Source(
    "arrests", "a", "count(*)", "arrests", 'a."ARREST_DATE"', 'a."YEAR"',
    'a."CRIME_TYPE_CLEAN"', 'a."CRIME_CATEGORY"', 'a."LAW_CATEGORY"', 'a."BOROUGH"',
    'a."PRECINCT"', 'a."NTA_CODE"', 'a."COUNCIL_DISTRICT"', age_group='a."AGE_GROUP"',
    sex='a."PERP_SEX"', sex_values=(("Female", "F"), ("Male", "M")))
SHOOTINGS = Source(
    "shooting_incidents", "s", "count(*)", "shooting_incidents", "s.occur_date", "s.year",
    borough="s.borough", precinct="s.precinct", nta="s.nta_code",
    council="s.council_district", hour="s.hour")
SHOOTING_VICTIMS = Source(
    "shooting_incidents", "s", "sum(s.victims)", "people_shot", "s.occur_date", "s.year",
    borough="s.borough", precinct="s.precinct", nta="s.nta_code",
    council="s.council_district", hour="s.hour")
DEMOGRAPHICS = Source(
    "complaint_demographics", "d", "sum(d.complaints)", "complaints", None, "d.year",
    "d.crime_type_clean", "d.crime_category", None, "d.borough", "d.precinct",
    age_group="d.age_group", sex="d.sex", race="d.race", role="d.role")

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


class _Unsupported(Exception):
    pass


class _Builder:
    def __init__(self) -> None:
        self.params: dict = {}
        self._n = 0

    def bind(self, value) -> str:
        self._n += 1
        name = f"p{self._n}"
        self.params[name] = value
        return f"%({name})s"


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
    raise _Unsupported(ds)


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


def _area_filter(src: Source, b: _Builder, area: dict) -> str:
    t, aid = area["area_type"], area["id"]
    if t == "borough" and src.borough:
        return f"{src.borough} = {b.bind(area['name'])}"
    if t == "precinct" and src.precinct:
        return f"{src.precinct} = {b.bind(int(aid))}"
    if t == "neighborhood" and src.nta:
        return f"{src.nta} = {b.bind(str(aid))}"
    if t == "council_district" and src.council:
        return f"{src.council} = {b.bind(int(aid))}"
    raise _Unsupported(f"{t} on {src.table}")


def _filters(src: Source, plan: dict, b: _Builder, start: dt.date, end: dt.date,
             area: dict | None, skip: tuple[str, ...] = ()) -> list[str]:
    where: list[str] = []
    if src.date:
        where.append(f"{src.date} >= {b.bind(start)}")
        where.append(f"{src.date} < {b.bind(end + dt.timedelta(days=1))}")
    where.append(f"{src.year} BETWEEN {b.bind(start.year)} AND {b.bind(end.year)}")
    wanted = [] if "crime_types" in skip else plan.get("crime_types", [])
    types = [t for t in wanted if t not in CATEGORIES]
    cats = [t for t in wanted if t in CATEGORIES]
    if (types or cats) and not src.crime_type:
        raise _Unsupported("crime types on a dataset without them")
    if types and cats:
        where.append(f"({src.crime_type} = ANY({b.bind(types)}) OR "
                     f"{src.category} = ANY({b.bind(cats)}))")
    elif types:
        where.append(f"{src.crime_type} = ANY({b.bind(types)})")
    elif cats:
        where.append(f"{src.category} = ANY({b.bind(cats)})")
    if plan.get("law_category"):
        if not src.law:
            raise _Unsupported("law category")
        where.append(f"{src.law} = {b.bind(plan['law_category'])}")
    if plan.get("completed") is not None:
        if not src.completed:
            raise _Unsupported("completed")
        where.append(f"{'' if plan['completed'] else 'NOT '}{src.completed}")
    if plan.get("subway_premises"):
        if not src.premises:
            raise _Unsupported("premises")
        where.append(f"{src.premises} = {b.bind('TRANSIT - NYC SUBWAY')}")
    for key in ("age_group", "sex"):
        if plan.get(key) and key not in skip:
            col = getattr(src, key)
            if not col:
                raise _Unsupported(key)
            where.append(f"{col} = {b.bind(_stored(src, key, plan[key]))}")
    if src.role:
        where.append(f"{src.role} = {b.bind(plan.get('role') or 'victim')}")
    if area:
        where.append(_area_filter(src, b, area))
    return where


NOT_RECORDED = "Other or not recorded"  # as the victim and suspect profiles write it


def _stored(src: Source, key: str, value):
    """A plan's value as the table writes it ("Female" is "F" in the arrest records)."""
    return dict(src.sex_values).get(value, value) if key == "sex" else value


def _sex_label(src: Source) -> str | None:
    if not src.sex_values:
        return src.sex
    cases = " ".join(f"WHEN '{raw}' THEN '{word}'" for word, raw in src.sex_values)
    return f"CASE {src.sex} {cases} ELSE '{NOT_RECORDED}' END"  # "U" and empty: a row, never dropped


def _dimension(src: Source, dim: str) -> tuple[str, str, str | None, str]:
    """(select expression, output name, join clause or None, order expression)."""
    if dim == "year":
        return src.year, "year", None, src.year
    if dim == "month":
        if not src.date:
            raise _Unsupported("month")
        e = f"extract(month FROM {src.date})::int"
        return e, "month", None, e
    if dim == "day_of_week":
        if not src.date:
            raise _Unsupported("day_of_week")
        return (f"trim(to_char({src.date}, 'Day'))", "day_of_week", None,
                f"min(extract(isodow FROM {src.date}))")
    if dim == "hour":
        e = src.hour or (f"extract(hour FROM {src.date})::int" if src.date and
                         src is COMPLAINTS else None)
        if not e:
            raise _Unsupported("hour")
        return e, "hour", None, e
    if dim == "borough" and src.borough:
        return src.borough, "borough", None, src.borough
    if dim in NAME_JOIN:
        col = {"precinct": src.precinct, "neighborhood": src.nta,
               "council_district": src.council}[dim]
        if not col:
            raise _Unsupported(dim)
        table, alias, key, name = NAME_JOIN[dim]
        return (f"{alias}.{name}", dim, f"JOIN {table} {alias} ON {alias}.{key} = {col}",
                f"{alias}.{name}")
    col = {"crime_type": src.crime_type, "crime_category": src.category,
           "law_category": src.law, "sex": _sex_label(src),
           "age_group": f"coalesce({src.age_group}, 'Unknown')" if src is ARRESTS else src.age_group,
           "race": src.race}.get(dim)
    if not col:
        raise _Unsupported(dim)
    return col, dim, None, col


def _from(src: Source, joins: list[str]) -> str:
    return f"FROM {src.table} {src.alias} " + " ".join(dict.fromkeys(joins))


# ── metrics ─────────────────────────────────────────────────────────────────────────────


def _count(src: Source, plan: dict, b: _Builder, start, end, area, ctx) -> tuple[str, ResultSemantics]:
    dims = [d for d in plan.get("dimensions", []) if d][:2]
    parts = [_dimension(src, d) for d in dims]
    joins = [p[2] for p in parts if p[2]]
    where = _filters(src, plan, b, start, end, area)
    for expr, _name, _j, _o in parts:
        where.append(f"{expr} IS NOT NULL")
    select = [f"{e} AS {n}" for e, n, _, _ in parts] + [f"{src.value_sql} AS {src.value_name}"]
    sql = f"SELECT {', '.join(select)} {_from(src, joins)} WHERE {' AND '.join(where)}"
    sem = ResultSemantics({src.value_name: ColumnSemantics(src.value_name, "additive")})
    if parts:
        sql += " GROUP BY " + ", ".join(e for e, _, _, _ in parts)
    ranking = plan.get("metric") == "ranking" or plan.get("top_n")
    if parts and ranking:
        direction = "ASC" if plan.get("sort") == "asc" else "DESC"
        sql += f" ORDER BY {src.value_name} {direction}, 1"
        sql += f" LIMIT {b.bind(int(plan.get('top_n') or DEFAULT_TOP_N))}"
        sem.order_by = src.value_name
    elif parts:
        sql += " ORDER BY " + ", ".join(o for _, _, _, o in parts)
        # A single period dimension: generate the whole period domain so zeros are real rows.
        if len(parts) == 1 and dims[0] in ("month", "hour", "year", "day_of_week"):
            domain = _domain(dims[0], start, end, b)
            if domain:
                name = parts[0][1]
                order = "d.ord" if dims[0] == "day_of_week" else f"d.{name}"
                sql = (f"WITH r AS ({sql}), d AS ({domain}) "
                       f"SELECT d.{name}, coalesce(r.{src.value_name}, 0) AS {src.value_name} "
                       f"FROM d LEFT JOIN r ON r.{name} = d.{name} ORDER BY {order}")
                sem.complete_domain = name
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


def _population_scope(area: dict | None, b: _Builder) -> str:
    """SQL for one area's 2020 Census population (or the city's)."""
    if not area:
        return CITY_POPULATION_SQL
    t = area["area_type"]
    if t == "borough":
        return f"(SELECT sum(population) FROM neighborhood_names WHERE borough = {b.bind(area['name'])})"
    table, key, _name, _type = POPULATION[t]
    value = str(area["id"]) if t == "neighborhood" else int(area["id"])
    return f"(SELECT population FROM {table} WHERE {key} = {b.bind(value)})"


@dataclass(frozen=True)
class _Areas:
    """The rows of an area-level rate: each area's key, name, 2020 Census population, kind."""

    key_expr: str  # the incident column that holds the area key
    pop_sql: str
    every_area: bool  # pop_sql lists every area in scope, so an area without rows had none


def _rate_areas(src: Source, dim: str, area: dict | None, b: _Builder) -> _Areas:
    if dim == "borough":
        key_expr = src.borough
        table, key, name, kind, group = ("neighborhood_names", "borough", "borough",
                                         "'residential'", " GROUP BY borough")
        population = "sum(population)"
    else:
        table, key, name, kind = POPULATION[dim]
        key_expr = {"precinct": src.precinct, "neighborhood": src.nta,
                    "council_district": src.council}[dim]
        kind, group, population = kind or "'residential'", "", "population"
    if not key_expr:
        raise _Unsupported(dim)
    scope, every = "", area is None
    if area and area["area_type"] == "borough":
        # "neighborhoods in Brooklyn": every area of the borough, not only those with rows.
        scope, every = f" WHERE borough = {b.bind(area['name'])}", True
    pop_sql = (f"SELECT {key} AS key, {name} AS name, {population} AS population, "
               f"{kind} AS kind FROM {table}{scope}{group}")
    return _Areas(key_expr, pop_sql, every)


def _population_floor(plan: dict, b: _Builder) -> str:
    return b.bind(max(MIN_RATE_POPULATION, int(plan.get("min_population") or 0)))


def _rate(src: Source, plan: dict, b: _Builder, start, end, area, ctx) -> tuple[str, ResultSemantics]:
    if src.table not in ("crime_incidents", "arrests", "shooting_incidents"):
        raise _Unsupported("rate on " + src.table)
    if compares_periods(plan):
        return _rate_change(src, plan, b, start, end, area, ctx)
    rate_col = "per_100k_residents"
    area_dims = [d for d in plan.get("dimensions", []) if d in AREA_DIMENSIONS]
    sem = ResultSemantics({
        src.value_name: ColumnSemantics(src.value_name, "additive"),
        "population": ColumnSemantics("population", "non_additive"),
        rate_col: ColumnSemantics(rate_col, "ratio", src.value_name, "population", 100000.0),
    })
    where = _filters(src, plan, b, start, end, area)
    if not area_dims:
        pop = _population_scope(area, b)
        sql = (f"WITH c AS (SELECT {src.value_sql} AS {src.value_name} FROM {src.table} "
               f"{src.alias} WHERE {' AND '.join(where)}) "
               f"SELECT c.{src.value_name}, {pop} AS population, "
               f"round(100000.0 * c.{src.value_name} / NULLIF({pop}, 0), 1) AS {rate_col} FROM c")
        return sql, sem
    dim = area_dims[0]
    areas = _rate_areas(src, dim, area, b)
    where.append(f"{areas.key_expr} IS NOT NULL")
    direction = "ASC" if plan.get("sort") == "asc" else "DESC"
    top_n = int(plan.get("top_n") or DEFAULT_TOP_N)
    # Areas with almost no residents (parks, cemeteries, airports) and Rikers Island (whose
    # census residents are inmates) are excluded: their per-resident rates are meaningless,
    # and a low count there does not mean anything about the people who live elsewhere.
    sql = (f"WITH c AS (SELECT {areas.key_expr} AS key, {src.value_sql} AS {src.value_name} "
           f"FROM {src.table} {src.alias} WHERE {' AND '.join(where)} "
           f"GROUP BY {areas.key_expr}), "
           f"pop AS ({areas.pop_sql}) "
           f"SELECT pop.name AS {dim}, c.{src.value_name}, pop.population, "
           f"round(100000.0 * c.{src.value_name} / pop.population, 1) AS {rate_col} "
           f"FROM c JOIN pop ON pop.key = c.key "
           f"WHERE pop.population >= {_population_floor(plan, b)} AND pop.kind = 'residential' "
           f"ORDER BY {rate_col} {direction}, 1 LIMIT {b.bind(top_n)}")
    # A top-N list of rates: an "overall" rate over the listed areas would be meaningless.
    sem.columns[rate_col] = ColumnSemantics(rate_col, "ratio", None, None, 100000.0)
    sem.order_by = rate_col
    return sql, sem


def _rate_change(src: Source, plan: dict, b: _Builder, start, end, area,
                 ctx) -> tuple[str, ResultSemantics]:
    """Both periods' counts and rates per 100,000 residents, and the percent change of the rate.

    Per area (ranked by the ranking period's rate) when the plan has an area dimension,
    otherwise for the one area (or the city). Rates are never added or averaged: each is its
    own count over the same 2020 Census population. A period inside the data's coverage with no
    rows for an area is a real zero; a period outside it has no figures (NULL), and so has the
    percent change whenever the earlier rate is zero or unknown.
    """
    earlier, later = comparison_windows(plan, start, end, ctx)
    v = src.value_name
    area_dims = [d for d in plan.get("dimensions", []) if d in AREA_DIMENSIONS]
    rank = "earlier" if (plan.get("ranking_period") == earlier.start.year
                         and earlier.start.year != later.start.year) else "later"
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
    if not area_dims:
        pop = _population_scope(area, b)
        ctes, counts = [], {}
        for label, w in cols.items():
            if w.known:
                where = _filters(src, plan, b, w.start, w.end, area)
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

    dim = area_dims[0]
    areas = _rate_areas(src, dim, area, b)
    ctes = [f"pop AS ({areas.pop_sql})"]
    counts, joins, present = {}, [], []
    for label, w in cols.items():
        a = label[0]
        if not w.known:
            counts[label] = "NULL::bigint"
            continue
        where = _filters(src, plan, b, w.start, w.end, area) + [f"{areas.key_expr} IS NOT NULL"]
        ctes.append(f"{a} AS (SELECT {areas.key_expr} AS key, {src.value_sql} AS n "
                    f"FROM {src.table} {src.alias} WHERE {' AND '.join(where)} "
                    f"GROUP BY {areas.key_expr})")
        joins.append(f"LEFT JOIN {a} ON {a}.key = pop.key")
        # No row for a residential area in a covered period: it had no complaints (zero).
        counts[label] = f"coalesce({a}.n, 0)"
        present.append(f"{a}.key IS NOT NULL")
    scope = ["pop.population >= " + _population_floor(plan, b), "pop.kind = 'residential'"]
    if not areas.every_area:
        # The population table can't be narrowed to the requested area: only areas with rows.
        scope.append("(" + " OR ".join(present or ["false"]) + ")")
    ctes.append(
        f"r AS (SELECT pop.name, pop.population, {counts['earlier']} AS e_n, "
        f"{counts['later']} AS l_n, 100000.0 * {counts['earlier']} / pop.population AS e_rate, "
        f"100000.0 * {counts['later']} / pop.population AS l_rate FROM pop {' '.join(joins)} "
        f"WHERE {' AND '.join(scope)})")
    direction = "ASC" if plan.get("sort") == "asc" else "DESC"
    rank_expr = "r.e_rate" if rank == "earlier" else "r.l_rate"
    top_n = int(plan.get("top_n") or DEFAULT_TOP_N)
    sql = (f"WITH {', '.join(ctes)} SELECT r.name AS {dim}, r.population, "
           f"{b.bind(earlier.label)}::text AS earlier_period, r.e_n AS earlier_{v}, "
           f"round(r.e_rate, 1) AS earlier_per_100k_residents, "
           f"{b.bind(later.label)}::text AS later_period, r.l_n AS later_{v}, "
           f"round(r.l_rate, 1) AS later_per_100k_residents, "
           f"round(100.0 * (r.l_rate - r.e_rate) / NULLIF(r.e_rate, 0), 1) AS rate_percent_change "
           f"FROM r ORDER BY {rank_expr} {direction} NULLS LAST, r.name "
           f"LIMIT {b.bind(top_n)}")
    sem.columns[dim] = ColumnSemantics(dim, "dimension")
    for k in cols:
        # A list of areas: an "overall" rate over the listed rows would be meaningless.
        sem.columns[f"{k}_per_100k_residents"] = ColumnSemantics(
            f"{k}_per_100k_residents", "ratio", None, None, 100000.0)
    sem.order_by = order_col
    return sql, sem


def _share(src: Source, plan: dict, b: _Builder, start, end, area, ctx) -> tuple[str, ResultSemantics]:
    target = {k: plan[k] for k in ("age_group", "sex") if plan.get(k)}
    crime_share = (not target and not [d for d in plan.get("dimensions", []) if d]
                   and plan.get("crime_types") and src.crime_type)
    if target or crime_share:
        if target:
            skip = tuple(target)
            cond = " AND ".join(f"{getattr(src, k)} = {b.bind(_stored(src, k, v))}" for k, v in target.items())
        else:
            # "What share of complaints were robberies?": the named types against all types.
            skip = ("crime_types",)
            types = [t for t in plan["crime_types"] if t not in CATEGORIES]
            cats = [t for t in plan["crime_types"] if t in CATEGORIES]
            conds = ([f"{src.crime_type} = ANY({b.bind(types)})"] if types else []) + \
                ([f"{src.category} = ANY({b.bind(cats)})"] if cats else [])
            cond = "(" + " OR ".join(conds) + ")"
        where = _filters(src, plan, b, start, end, area, skip=skip)
        part = "matching"
        sql = (f"SELECT {src.value_sql} FILTER (WHERE {cond}) AS {part}, "
               f"{src.value_sql} AS all_{src.value_name}, "
               f"round(100.0 * {src.value_sql} FILTER (WHERE {cond}) / NULLIF({src.value_sql}, 0), 1)"
               f" AS share_pct FROM {src.table} {src.alias} WHERE {' AND '.join(where)}")
        sem = ResultSemantics({
            part: ColumnSemantics(part, "additive"),
            f"all_{src.value_name}": ColumnSemantics(f"all_{src.value_name}", "additive"),
            "share_pct": ColumnSemantics("share_pct", "ratio", part, f"all_{src.value_name}", 100.0),
        })
        return sql, sem
    dims = [d for d in plan.get("dimensions", []) if d][:1]
    if not dims:
        raise _Unsupported("share without a dimension or target")
    expr, name, join, _order = _dimension(src, dims[0])
    where = _filters(src, plan, b, start, end, area) + [f"{expr} IS NOT NULL"]
    sql = (f"SELECT {expr} AS {name}, {src.value_sql} AS {src.value_name}, "
           f"round(100.0 * {src.value_sql} / NULLIF(sum({src.value_sql}) OVER (), 0), 1) AS share_pct "
           f"{_from(src, [join] if join else [])} WHERE {' AND '.join(where)} "
           f"GROUP BY {expr} ORDER BY {src.value_name} DESC")
    sem = ResultSemantics({
        src.value_name: ColumnSemantics(src.value_name, "additive"),
        "share_pct": ColumnSemantics("share_pct", "ratio", None, None, 100.0),
    }, order_by=src.value_name)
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
    earlier; otherwise the first year of the period against the last (to date).
    """
    cmp = plan.get("comparison", "none")
    through = dt.date.fromisoformat(str(ctx["data_through"]))
    if cmp == "same_period_last_year":
        later = (dt.date(through.year, 1, 1), through)
        earlier = (dt.date(through.year - 1, 1, 1),
                   dt.date.fromisoformat(shift_year(through.isoformat(), -1)))
    elif cmp == "previous_year" or start.year == end.year:
        later = (start, end)
        earlier = (dt.date.fromisoformat(shift_year(start.isoformat(), -1)),
                   dt.date.fromisoformat(shift_year(end.isoformat(), -1)))
    else:
        earlier = (dt.date(start.year, 1, 1), dt.date(start.year, 12, 31))
        later = (dt.date(end.year, 1, 1), min(dt.date(end.year, 12, 31), through))

    def window(a: dt.date, z: dt.date) -> Window:
        return Window(a, z, DATA_START <= a and z <= through)

    return window(*earlier), window(*later)


def _change(src: Source, plan: dict, b: _Builder, start, end, area, ctx) -> tuple[str, ResultSemantics]:
    earlier, later = comparison_windows(plan, start, end, ctx)
    v = src.value_name
    selects = []
    for w in (earlier, later):
        label = f"{b.bind(w.label)}::text AS period"
        if not w.known:  # before the data starts: no figure, not zero
            selects.append(f"SELECT {label}, NULL::bigint AS {v}")
            continue
        where = _filters(src, plan, b, w.start, w.end, area)
        selects.append(f"SELECT {label}, "
                       f"{src.value_sql} AS {v} FROM {src.table} {src.alias} "
                       f"WHERE {' AND '.join(where)}")
    sql = (f"WITH e AS ({selects[0]}), l AS ({selects[1]}) "
           f"SELECT e.period AS earlier_period, e.{v} AS earlier_{v}, "
           f"l.period AS later_period, l.{v} AS later_{v}, "
           f"round(100.0 * (l.{v} - e.{v}) / NULLIF(e.{v}, 0), 1) AS percent_change "
           f"FROM e CROSS JOIN l")
    sem = ResultSemantics({
        "earlier_period": ColumnSemantics("earlier_period", "dimension"),
        "later_period": ColumnSemantics("later_period", "dimension"),
        f"earlier_{v}": ColumnSemantics(f"earlier_{v}", "non_additive"),
        f"later_{v}": ColumnSemantics(f"later_{v}", "non_additive"),
        "percent_change": ColumnSemantics("percent_change", "non_additive"),
    })
    return sql, sem


def _arrest_ratio(plan: dict, b: _Builder, start, end, area, ctx) -> tuple[str, ResultSemantics]:
    dims = [d for d in plan.get("dimensions", []) if d in ("year", "crime_type", "borough")][:1]
    parts = []
    for src in (ARRESTS, COMPLAINTS):
        p = {**plan, "law_category": plan.get("law_category"), "completed": None,
             "subway_premises": False, "age_group": None, "sex": None}
        where = _filters(src, p, b, start, end, area)
        if dims:
            expr, name, _j, _o = _dimension(src, dims[0])
            parts.append(f"SELECT {expr} AS {name}, count(*) AS n FROM {src.table} {src.alias} "
                         f"WHERE {' AND '.join(where)} AND {expr} IS NOT NULL GROUP BY {expr}")
        else:
            parts.append(f"SELECT count(*) AS n FROM {src.table} {src.alias} "
                         f"WHERE {' AND '.join(where)}")
    ratio = ("round(100.0 * coalesce(a.n, 0) / NULLIF(c.n, 0), 1) "
             "AS arrests_per_100_complaints")
    if dims:
        k = dims[0]
        sql = (f"WITH a AS ({parts[0]}), c AS ({parts[1]}) SELECT c.{k}, "
               f"coalesce(a.n, 0) AS arrests, c.n AS complaints, {ratio} "
               f"FROM c LEFT JOIN a ON a.{k} = c.{k} ORDER BY c.{k}")
    else:
        sql = (f"WITH a AS ({parts[0]}), c AS ({parts[1]}) SELECT a.n AS arrests, "
               f"c.n AS complaints, {ratio} FROM a CROSS JOIN c")
    sem = ResultSemantics({
        "arrests": ColumnSemantics("arrests", "additive"),
        "complaints": ColumnSemantics("complaints", "additive"),
        "arrests_per_100_complaints": ColumnSemantics("arrests_per_100_complaints", "ratio",
                                                      "arrests", "complaints", 100.0),
    })
    return sql, sem


def _subway(plan: dict, b: _Builder, start, end, area) -> tuple[str, ResultSemantics]:
    where = [f"year BETWEEN {b.bind(start.year)} AND {b.bind(end.year)}"]
    if area:
        if area["area_type"] != "borough":
            raise _Unsupported("subway by " + area["area_type"])
        where.append(f"borough = {b.bind(area['name'])}")
    sem = ResultSemantics({
        "complaints": ColumnSemantics("complaints", "additive"),
        "ridership": ColumnSemantics("ridership", "additive"),
        "per_million_riders": ColumnSemantics("per_million_riders", "ratio", "complaints",
                                              "ridership", 1e6),
    })
    if "station" in plan.get("dimensions", []) or plan.get("metric") == "ranking":
        direction = "ASC" if plan.get("sort") == "asc" else "DESC"
        sql = (f"SELECT station_complex, year, complaints, ridership, per_million_riders "
               f"FROM subway_station_stats WHERE {' AND '.join(where)} AND ridership >= 1000000 "
               f"ORDER BY per_million_riders {direction} LIMIT "
               f"{b.bind(int(plan.get('top_n') or DEFAULT_TOP_N))}")
        sem.columns["per_million_riders"] = ColumnSemantics("per_million_riders", "ratio",
                                                            None, None, 1e6)
        sem.order_by = "per_million_riders"
        return sql, sem
    sql = (f"SELECT year, sum(complaints) AS complaints, sum(ridership) AS ridership, "
           f"round(1e6 * sum(complaints) / NULLIF(sum(ridership), 0), 1) AS per_million_riders "
           f"FROM subway_station_stats WHERE {' AND '.join(where)} GROUP BY year ORDER BY year")
    return sql, sem


def _compstat(plan: dict, b: _Builder, area) -> tuple[str, ResultSemantics]:
    cats = [COMPSTAT_CATEGORIES[t] for t in plan.get("crime_types", []) if t in COMPSTAT_CATEGORIES]
    where = ["week_end = (SELECT max(week_end) FROM compstat_weekly)"]
    if area and area["area_type"] == "precinct":
        where.append(f"area_type = 'precinct' AND area_id = {b.bind(str(area['id']))}")
    elif area:
        raise _Unsupported("compstat by " + area["area_type"])
    else:
        where.append("area_type = 'city'")
    where.append(f"category = ANY({b.bind(cats or ['Total major felonies'])})")
    sql = ("SELECT week_end, area_name, category, week, week_prev, d28, d28_prev, ytd, ytd_prev "
           f"FROM compstat_weekly WHERE {' AND '.join(where)} ORDER BY category")
    cols = ("week", "week_prev", "d28", "d28_prev", "ytd", "ytd_prev")
    # Different windows of the same counts: adding them up would double count.
    return sql, ResultSemantics({c: ColumnSemantics(c, "non_additive") for c in cols})


# ── entry point ─────────────────────────────────────────────────────────────────────────


def _output_columns(sql: str) -> list[str]:
    names = sqlglot.parse_one(sql, read="postgres").named_selects
    if not names or any(not n.isidentifier() for n in names):
        raise _Unsupported("unnamed output columns")
    return names


def compile_plan(plan: dict, places: list[dict], ctx: dict) -> Compiled | Clarify | None:
    """Compile a semantic plan to SQL, ask for clarification, or decline (None)."""
    areas = [p["primary"] for p in places if p.get("primary")]
    if len(areas) > MAX_AREAS:
        return Clarify(f"I can compare at most {MAX_AREAS} areas at once; which ones matter most?")
    metric = plan.get("metric", "count")
    ds = plan.get("dataset", "complaints")
    if ds == "demographics" and any(a["area_type"] in ("neighborhood", "council_district")
                                    for a in areas):
        return Clarify("Victim and suspect profiles are published by precinct and borough, not "
                       "by neighborhood or council district. Should I use the precinct or the "
                       "borough instead?")
    b = _Builder()
    try:
        start, end = plan_period(plan, ctx)
        if start > end:
            return Clarify(f"There is no data for that period: complaint data runs from "
                           f"2006-01-01 to {ctx['data_through']}.")
        if ds == "subway":
            if len(areas) > 1:
                raise _Unsupported("subway multi-area")
            sql, sem = _subway(plan, b, start, end, areas[0] if areas else None)
        elif ds == "compstat":
            if len(areas) > 1:
                raise _Unsupported("compstat multi-area")
            sql, sem = _compstat(plan, b, areas[0] if areas else None)
        elif metric == "arrests_per_100_complaints":
            if len(areas) > 1:
                raise _Unsupported("arrest ratio multi-area")
            sql, sem = _arrest_ratio(plan, b, start, end, areas[0] if areas else None, ctx)
        else:
            src = _source(plan)
            if metric == "rate_per_100k":
                build = _rate  # one period, or both periods of a comparison (_rate_change)
            elif compares_periods(plan):
                if metric not in ("count", "trend", "ranking", "percent_change"):
                    # A share or ratio is not a count: never answer its change with counts.
                    raise _Unsupported(f"{metric} between periods")
                build = _change
            elif metric == "share":
                build = _share
            elif metric in ("count", "trend", "ranking"):
                build = _count
            else:
                return None
            if len(areas) <= 1:
                sql, sem = build(src, plan, b, start, end, areas[0] if areas else None, ctx)
            else:
                # One labelled block per requested area: every area gets its own rows.
                blocks = []
                for a in areas:
                    inner, sem = build(src, plan, b, start, end, a, ctx)
                    # The inner columns by name (never q.*, which the read-only guard refuses).
                    cols = ", ".join(f"q.{c}" for c in _output_columns(inner))
                    blocks.append(f"SELECT {b.bind(a['name'])}::text AS area, {cols} "
                                  f"FROM ({inner}) q")
                sql = " UNION ALL ".join(blocks)
                sem.columns["area"] = ColumnSemantics("area", "dimension")
    except _Unsupported:
        return None
    description = {
        "dataset": ds, "metric": metric, "period": f"{start.isoformat()} to {end.isoformat()}",
        "areas": [f"{a['area_type'].replace('_', ' ')} {a['name']}" for a in areas] or ["citywide"],
        "crime_types": plan.get("crime_types") or ["all"],
        "dimensions": plan.get("dimensions") or [],
        "filters": {k: plan[k] for k in ("law_category", "completed", "subway_premises", "role",
                                         "age_group", "sex", "shooting_measure")
                    if plan.get(k) not in (None, False, "incidents")},
        "comparison": plan.get("comparison", "none"),
    }
    if ds not in ("subway", "compstat") and compares_periods(plan):
        earlier, later = comparison_windows(plan, start, end, ctx)
        description |= {"earlier_period": earlier.label, "later_period": later.label,
                        "include_percent_change": bool(plan.get("include_percent_change"))}
    if metric == "rate_per_100k":
        description["population"] = "2020 Census residents"
        if any(d in AREA_DIMENSIONS for d in plan.get("dimensions") or []):
            description["filters"] |= {
                "min_population": max(MIN_RATE_POPULATION, int(plan.get("min_population") or 0)),
                "residential_only": True}
    for key in ("top_n", "sort", "ranking_period"):
        if plan.get(key):
            description[key] = plan[key]
    if sem.order_by:
        description["order_by"] = sem.order_by
    try:
        problems = contract.violations(plan, _output_columns(sql), sem, description)
    except _Unsupported:
        problems = ["unnamed output columns"]
    if problems:
        # Plan fields and column names only: never the question.
        log.warning("compiled query does not have the shape the plan asks for: %s", problems)
        return None
    return Compiled(sql=sql, params=b.params, semantics=sem, dataset=ds,
                    db="crime", description=description)
