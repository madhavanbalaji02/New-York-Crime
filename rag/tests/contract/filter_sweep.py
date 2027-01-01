"""Every filter value, and every pair of values, against a count made in plain Python.

`count` shares no code with the compiler or with filters.py: it reads the made-up records (world.py)
and the fields of a State, nothing else."""

from __future__ import annotations

import datetime as dt
import itertools

from contract.reference import SPLIT
from contract.world import BORO_OF, DISTRICT_HOME, HOODS, PREFIX, WORLD, name

ATTR = {"borough": "borough", "precinct": "precinct", "neighborhood": "hood", "council_district": "district"}
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
CATEGORIES = {"Property", "Violent", "Weapons", "Drug", "Sex offense", "Public order", "Other"}
THROUGH = dt.date(2026, 11, 27)

BASE = {"records": "complaints", "measure": "count", "areas": [], "together": False, "left_out": [], "crimes": [], "severity": None,
        "completed": None, "subway": False, "start": "2024-01-01", "end": "2024-12-31", "sex": None, "age": None, "split": [],
        "compare_year": None, "order": None, "rows": None}


def a(*pairs) -> list[dict]:
    return [{"kind": k, "id": str(v)} for k, v in pairs]


# field (or a group of fields that only mean something together) -> its values
VALUES: dict[str, list[dict]] = {
    "records": [{"records": r} for r in ("arrests", "victims", "suspects", "shootings", "people_shot")],
    "measure": [{"measure": m} for m in ("rate", "share", "arrests_per_100")] + [{"measure": "arrests_per_100", "records": "arrests"}],
    "areas": [{"areas": a(x)} for x in (("borough", "Brooklyn"), ("borough", "Bronx"), ("precinct", 75), ("precinct", 14), ("council_district", 33),
                                        ("council_district", 8), ("neighborhood", "QN0103"))]
    + [{"areas": a(("borough", "Queens"), ("borough", "Bronx"))}, {"areas": a(("borough", "Queens"), ("borough", "Bronx")), "together": True},
       {"areas": a(("precinct", 75), ("precinct", 40), ("precinct", 114))}, {"areas": a(("precinct", 75), ("borough", "Queens")), "together": True}],
    "left_out": [{"left_out": a(x)} for x in (("borough", "Manhattan"), ("precinct", 75), ("neighborhood", "QN0103"), ("council_district", 33))]
    + [{"left_out": a(("borough", "Manhattan"), ("borough", "Queens"))}],
    "crimes": [{"crimes": c} for c in (["Robbery"], ["Murder"], ["Petit Larceny", "Grand Larceny"], ["Violent"], ["Robbery", "Property"])],
    "severity": [{"severity": v} for v in ("Felony", "Misdemeanor", "Violation")],
    "completed": [{"completed": True}, {"completed": False}], "subway": [{"subway": True}],
    "period": [{"start": s, "end": e} for s, e in (("2023-01-01", "2023-12-31"), ("2024-06-10", "2024-08-20"), ("2022-01-01", "2024-12-31"),
                                                    ("2026-01-01", "2026-11-27"), ("2025-02-01", "2025-02-28"))],
    "sex": [{"sex": "Female"}, {"sex": "Male"}], "age": [{"age": v} for v in ("<18", "18-24", "25-44", "45-64", "65+")],
    "split": [{"split": [d]} for d in ("year", "month", "day_of_week", "hour", "borough", "precinct", "neighborhood", "council_district",
                                       "crime_type", "crime_category", "law_category", "age_group", "sex")]
    + [{"split": ["borough", "crime_type"]}, {"split": ["month", "sex"]}, {"split": ["borough"], "order": "most"},
       {"split": ["precinct"], "order": "fewest", "rows": 5}, {"split": ["crime_type"], "order": "most", "rows": 3}],
    "compare_year": [{"compare_year": 2023}, {"compare_year": 2022}],
}


def states(depth: int = 2):
    """BASE, BASE with each value, and with every pair of values of two different fields."""
    yield dict(BASE)
    for n in range(1, depth + 1):
        for fields in itertools.combinations(VALUES, n):
            for picked in itertools.product(*(VALUES[f] for f in fields)):
                s = dict(BASE)
                for p in picked:
                    s |= p
                yield s


def _day(r) -> dt.date:
    at = getattr(r, "at", None) or dt.date(r.year, 1, 1)  # victims and suspects have a year only
    return at.date() if isinstance(at, dt.datetime) else at


def _inside(r, area: dict) -> bool:
    return str(getattr(r, ATTR[area["kind"]], None)) == area["id"]


def _key(r, dim: str):
    if dim in ATTR:
        return getattr(r, ATTR[dim])
    if dim == "day_of_week":
        return DAYS[_day(r).weekday()]
    return {"year": lambda: _day(r).year, "month": lambda: _day(r).month, "hour": lambda: r.hour if hasattr(r, "hour") else r.at.hour,
            "crime_type": lambda: r.type, "crime_category": lambda: r.category, "law_category": lambda: r.law, "age_group": lambda: r.age,
            "sex": lambda: {"F": "Female", "M": "Male"}.get(r.sex, r.sex)}[dim]()


def _kept(s: dict, records: str, first: dt.date, last: dt.date) -> list:
    src = {"complaints": "crimes", "arrests": "arrests", "victims": "people", "suspects": "people"}.get(records, "shootings")
    out = []
    for r in WORLD[src]:
        if src == "people":
            if r.role + "s" != records or not first.year <= r.year <= last.year:
                continue
        elif not first <= _day(r) <= last:
            continue
        if s["crimes"] and r.type not in s["crimes"] and r.category not in set(s["crimes"]) & CATEGORIES:
            continue
        if s["severity"] and r.law != s["severity"] or s["completed"] is not None and r.completed is not s["completed"] or s["subway"] and not r.subway:
            continue
        if s["sex"] and r.sex not in (s["sex"], s["sex"][0]) or s["age"] and r.age != s["age"]:
            continue
        out.append(r)
    return out


def _sum(rows, records: str) -> int:
    return sum(r.victims for r in rows) if records == "people_shot" else sum(r.n for r in rows) if records in ("victims", "suspects") else len(rows)


def _people(area: dict | None) -> int:
    pop = WORLD["population"]
    if area is None or area["kind"] == "borough":
        return sum(n for (k, c), n in pop.items() if k == "neighborhood" and (area is None or PREFIX[c[:2]] == area["id"]))
    return pop[area["kind"], area["id"] if area["kind"] == "neighborhood" else int(area["id"])]


def _named(dim: str, v) -> str:
    if v is None:
        return "Not recorded"
    return name(dim, v) if dim in ATTR else v


def _domain(dim: str, boros: set, cut: set) -> list:
    """Areas that get a row even with no record."""
    if dim == "borough":
        return [b for b in dict.fromkeys(BORO_OF.values()) if not boros or b in boros]
    if dim == "precinct":
        return [p for p, b in BORO_OF.items() if (not boros or b in boros) and b not in cut]
    if dim == "neighborhood":
        return [h for h in HOODS if (not boros or PREFIX[h[:2]] in boros) and PREFIX[h[:2]] not in cut]
    at = {d: SPLIT.get(d, set()) | {b} for d, b in DISTRICT_HOME.items()}
    return [d for d, bs in at.items() if (not boros or bs & boros) and not bs & cut]


def table(s: dict, year: int | None = None) -> dict:
    """{row names: count} for the filters, or for the same dates of another year."""
    first, last = dt.date.fromisoformat(s["start"]), dt.date.fromisoformat(s["end"])
    if year:
        gone = first.year - year
        first, last = first.replace(year=first.year - gone), last.replace(year=last.year - gone)
    rows = _kept(s, s["records"], first, last)
    blocks = [[x] for x in s["areas"]] if len(s["areas"]) > 1 and not s["together"] and not s.get("listed") else [s["areas"]]
    out = {}
    for block in blocks:
        here = [r for r in rows if (not block or any(_inside(r, x) for x in block)) and not any(_inside(r, x) for x in s["left_out"])]
        head = (name(block[0]["kind"], block[0]["id"] if block[0]["kind"] in ("borough", "neighborhood") else int(block[0]["id"])),) if len(blocks) > 1 else ()
        if not s["split"]:
            out[head] = _sum(here, s["records"])
            continue
        groups: dict = {}
        for r in here:
            groups.setdefault(tuple(_key(r, d) for d in s["split"]), []).append(r)
        for k, rs in groups.items():
            out[*head, *(_named(d, v) for d, v in zip(s["split"], k, strict=True))] = _sum(rs, s["records"])
    return out


def check(s: dict, cols: list[str], rows: list[dict], notes: tuple = ()) -> str | None:
    """What is wrong with the rows a query returned for these filters, or None."""
    heads = [c for c in ("area", *s["split"]) if c in cols]
    if s["split"] == [x["kind"] for x in s["areas"]][:1] and len({x["kind"] for x in s["areas"]}) == 1 and "area" not in cols:
        s = {**s, "listed": True}  # the named areas as the rows of one list
    got = {tuple(r[h] for h in heads): r for r in rows}
    if len(got) != len(rows):
        return "a row twice"
    got = {tuple(str(v).split(" (inside ")[0].split(" except ")[0] if isinstance(v, str) else v for v in k): r for k, r in got.items()}
    want = table(s)
    unit = {"complaints": "complaints", "arrests": "arrests", "shootings": "shooting_incidents", "people_shot": "people_shot"}.get(s["records"], "complaints")
    if s["measure"] == "arrests_per_100":
        other = table({**s, "records": "complaints"})
        for k, r in got.items():
            if (r["arrests"], r["complaints"]) != (want.get(k, 0), other.get(k, 0)):
                return f"{k}: {r}, not {want.get(k, 0)} and {other.get(k, 0)}"
        return None if set(other) <= set(got) or s["rows"] else "rows missing"
    sides = [("later_" + unit, want), ("earlier_" + unit, table(s, s["compare_year"]))] if s["compare_year"] else [(unit, want)]
    for col, figures in sides:
        for k, r in got.items():
            if (r[col] or 0) != figures.get(k, 0):  # no row at all is an empty sum
                return f"{k} {col}: {r[col]}, not {figures.get(k, 0)}"
        crossing = s["split"] == ["council_district"] and any(x["kind"] == "borough" for x in s["left_out"])
        if crossing and any("lie partly in" in n for n in notes):
            continue  # districts partly in the borough left out are left out too, and the answer says so
        if s["rows"] or s["measure"] == "rate" and s["split"] and s["split"][0] in ATTR:
            continue  # a list cut short, or without the areas too small for a rate: its order is checked below
        lost = {k: v for k, v in figures.items() if v and k not in got}
        if lost:
            return f"rows missing: {sorted(lost, key=str)[:3]}"
    if s["measure"] == "share":
        total = sum(want.values())
        if len(s["areas"]) < 2 or s["together"]:
            for k, r in got.items():
                if abs(float(r["share_pct"]) - 100 * r[unit] / total) > 0.051:
                    return f"{k} share {r['share_pct']}"
    if s["measure"] == "rate":
        for k, r in got.items():
            col = "later_" if s["compare_year"] else ""
            if abs(float(r[col + "per_100k_residents"]) - 1e5 * r[col + unit] / r["population"]) > 0.051:
                return f"{k} rate"
        if not s["split"] and len(rows) == 1 and len(s["areas"]) < 2 and rows[0]["population"] != _people(s["areas"][0] if s["areas"] else None):
            return "population"
    if s["compare_year"] and s["measure"] != "rate":
        for k, r in got.items():
            e, n = r["earlier_" + unit], r["later_" + unit]
            if (r["percent_change"] is None) != (e == 0) or e and abs(float(r["percent_change"]) - 100 * (n - e) / e) > 0.051:
                return f"{k} percent change {r['percent_change']}"
    if s["rows"] and not s["compare_year"] and s["measure"] == "count" and len(heads) == 1:
        d = s["split"][0]
        boros = {x["id"] for x in s["areas"] if x["kind"] == "borough"}
        cut = {x["id"] for x in s["left_out"] if x["kind"] == "borough"}
        full = {k: v for k, v in want.items() if k != ("Not recorded",)}
        rows = [r for r in rows if r[heads[0]] != "Not recorded"]
        boros = boros if not s.get("listed") else set()
        if s.get("listed"):
            d = ""
            full |= {k: 0 for k in got if k not in full}
        if d in ATTR and all(x["kind"] == "borough" for x in s["areas"]):
            left = {(x["kind"], x["id"]) for x in s["left_out"]}
            full = {(name(d, v),): want.get((name(d, v),), 0) for v in _domain(d, boros, cut) if (d, str(v)) not in left}
        if d != "council_district" or not boros:
            best = sorted(full.values(), reverse=s["order"] != "fewest")[:s["rows"]]
            if [r[unit] for r in rows] != best:
                return f"the wrong {s['rows']}: {[r[unit] for r in rows]}, not {best}"
    return None
