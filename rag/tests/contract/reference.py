"""The right answer to a frozen question, counted in plain Python from the made-up records.

Records without the value a list is split by have a row of their own, with None as its value.

Shares no code with the compiler, the planner checks or the graph: only `world.py`. The result is
{row key: figure}; a row key is a tuple of the breakdown values, area rows as (kind, id).
"""

from __future__ import annotations

import datetime as dt

from contract.world import (
    BORDERS,
    BORO_OF,
    COMPSTAT,
    DISTRICT_HOME,
    HOODS,
    PREFIX,
    RESIDENTIAL,
    WEEK,
    WORLD,
)

FIELD = {"precinct": "precinct", "borough": "borough", "neighborhood": "hood", "council_district": "district"}
SPLIT = {}
for _c in WORLD["crimes"]:
    if _c.district and _c.borough:
        SPLIT.setdefault(_c.district, set()).add(_c.borough)
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _is(r, area) -> bool:
    kind, v = area
    return getattr(r, FIELD[kind]) == v


def _rows(e: dict):
    data = e.get("data")
    if data == "victims":
        return [p for p in WORLD["people"] if p.role == "victim"]
    return WORLD["arrests" if data == "arrests" else "shootings" if data in ("shootings", "shot") else "crimes"]


def _date(r) -> dt.date:
    return r.at.date() if isinstance(r.at, dt.datetime) else r.at


def _in(r, p: dict) -> bool:
    a, z = dt.date.fromisoformat(p["time_start"]), dt.date.fromisoformat(p["time_end"])
    if hasattr(r, "n"):
        return a.year <= r.year <= z.year
    return a <= _date(r) <= z


def _keep(r, f: dict) -> bool:
    return not (("types" in f and r.type not in f["types"]) or ("categories" in f and r.category not in f["categories"])
                or ("law" in f and r.law != f["law"]) or ("completed" in f and r.completed is not f["completed"])
                or (f.get("subway") and not r.subway) or ("age" in f and r.age != f["age"])
                or ("sex" in f and r.sex not in (f["sex"], f["sex"][0])))


def _n(rows, e: dict) -> int:
    if e.get("data") == "shot":
        return sum(r.victims or 0 for r in rows)
    return sum(r.n for r in rows) if e.get("data") == "victims" else len(rows)


def _place(r, e: dict) -> bool:
    if any(_is(r, c) for c in e.get("cuts", [])):
        return False
    areas = e.get("areas", [])
    return not areas or (all if e.get("mode") == "within" else any)(_is(r, a) for a in areas)


def _all_areas(kind: str, e: dict) -> list:
    """Every area of the kind that belongs to the question's borough (all of them without one)."""
    boros = {v for k, v in e.get("areas", []) if k == "borough"}
    if kind == "borough":
        return ["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"]
    if kind == "precinct":
        return [p for p, b in BORO_OF.items() if not boros or b in boros]
    if kind == "neighborhood":
        return [c for c in HOODS if c in RESIDENTIAL and (not boros or PREFIX[c[:2]] in boros)]
    return [d for d, b in DISTRICT_HOME.items() if not boros or boros & (SPLIT.get(d, set()) | {b})]


def _key(r, dim: str):
    if dim in FIELD:
        v = getattr(r, FIELD[dim])
        return None if v is None else (dim, v)
    return {"year": lambda: _date(r).year, "month": lambda: _date(r).month, "hour": lambda: r.at.hour,
            "crime_type": lambda: r.type, "law_category": lambda: r.law}[dim]()


def _population(area) -> int:
    pop = WORLD["population"]
    if area[0] == "borough":
        return sum(n for (k, c), n in pop.items() if k == "neighborhood" and PREFIX[c[:2]] == area[1])
    return pop[area]


def _counts(e: dict, period: dict) -> dict:
    """{key: count} for one period."""
    rows = [r for r in _rows(e) if _in(r, period) and _keep(r, e)]
    if e.get("neighbors_of"):
        kind, _ = home = e["neighbors_of"]
        return {((kind, v),): _n([r for r in rows if _is(r, (kind, v))], e) for v in BORDERS[home]}
    by = e.get("by", [])
    if not by:
        areas = e.get("areas", [])
        if len(areas) > 1 and e.get("mode") not in ("together", "within"):
            return {(a,): _n([r for r in rows if _place(r, {**e, "areas": [a]})], e) for a in areas}
        return {(): _n([r for r in rows if _place(r, e)], e)}
    out = {}
    kind = next((d for d in by if d in FIELD), None)
    if kind and len(by) == 1 and all(k == "borough" for k, _ in e.get("areas", [])):
        out = {((kind, v),): 0 for v in _all_areas(kind, e)}
        boros = {v for k, v in e.get("areas", []) if k == "borough"}
        for r in rows:
            k = _key(r, kind)
            if k is None and _place(r, e):
                out[None,] = out.get((None,), 0) + _n([r], e)
            if k is None or (k,) not in out:
                continue
            # an area that lies wholly in the borough is counted whole; a split one, inside it
            whole = not boros or kind != "council_district" or len(SPLIT[k[1]]) == 1
            if whole or r.borough in boros:
                out[k,] += 1 if e.get("data") not in ("shot", "victims") else _n([r], e)
        return out
    for r in rows:
        if _place(r, e):
            k = tuple(_key(r, d) for d in by)
            out[k] = out.get(k, 0) + _n([r], e)
    return out


def answer(e: dict) -> dict:
    """{"rows": {key: figure or (earlier, later)}, "top": n, "low": bool}."""
    top = {"top": e.get("top"), "low": bool(e.get("low"))}
    m = e.get("measure")
    if m == "compstat":
        want = {"precinct": lambda a: ("precinct", str(a[1]))}
        kind, key = want[e["areas"][0][0]](e["areas"][0]) if e.get("areas") else ("city", "city")
        return {"rows": {(): next(n for end, k, i, _l, c, n in COMPSTAT
                                  if (end, k, i, c) == (WEEK[1], kind, key, e["types"][0]))}, **top}
    if m == "riders":
        year = int(e["time_start"][:4])
        st = [s for s in WORLD["stations"] if s[0] == year]
        if e.get("by"):
            return {"rows": {(s[1],): round(1e6 * s[4] / s[3], 1) for s in st}, **top}
        return {"rows": {(): round(1e6 * sum(s[4] for s in st) / sum(s[3] for s in st), 1)}, **top}
    if "periods" in e:
        a, z = (_counts(e, p) for p in e["periods"])
        return {"rows": {k: (a.get(k, 0), z.get(k, 0)) for k in {**a, **z}}, **top}
    c = _counts(e, e)
    if m == "rate":
        if e.get("by"):
            return {"rows": {k: round(100000 * n / _population(k[0]), 1) for k, n in c.items()
                             if k != (None,) and _population(k[0]) >= 1000}, **top}
        return {"rows": {(): round(100000 * c[()] / _population(e["areas"][0]), 1)}, **top}
    if m == "arrest_ratio":
        a = _counts({**e, "data": "arrests"}, e)
        return {"rows": {(): round(100 * a[()] / c[()], 1)}, **top}
    if m == "share":
        if e.get("part"):
            part = _counts({**e, **e["part"]}, e)
            return {"rows": {(): round(100 * part[()] / c[()], 1)}, **top}
        total = sum(c.values())
        return {"rows": {k: round(100 * n / total, 1) for k, n in c.items()}, **top}
    return {"rows": c, **top}
