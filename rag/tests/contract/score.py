"""Does a turn's table hold the reference figures? Reads the table the visitor sees."""

from __future__ import annotations

import re
from dataclasses import dataclass

from contract import world

AREA_COLUMNS = ("precinct", "borough", "neighborhood", "council_district", "area")
NAMES = {world.name(k, v): (k, v) for k, v in
         [*(("borough", b) for b in world.PRECINCTS), *(("precinct", p) for p in world.BORO_OF),
          *(("council_district", d) for d in world.DISTRICT_HOME), *(("neighborhood", c) for c in world.HOODS)]}
MEASURE = {"rate": "per_100k_residents", "share": "share_pct", "arrest_ratio": "arrests_per_100_complaints",
           "riders": "per_million_riders", "compstat": "week"}


@dataclass
class Table:
    """A bare result, where there was no turn."""

    table: dict


def _area(text: str, cuts=None):
    """The area a row names. "Queens except Brooklyn" is Queens only if Brooklyn was cut."""
    text, _, left_out = str(text).partition(" except ")
    if left_out and (not cuts or any(world.name(*c) not in left_out for c in cuts)):
        return None
    return NAMES.get(text) or NAMES.get(re.sub(r"\s\((?:inside|part in) .*\)$", "", str(text)))


def rows_of(turn, e: dict) -> dict | None:
    """The table as {row key: figure}, or None when it has no such figure."""
    t = turn.table
    if not t:
        return None
    if not t["rows"]:
        return {} if e.get("by") else None  # a breakdown with nothing in it
    cols = t["columns"]
    m = MEASURE.get(e.get("measure"))
    if "periods" in e:
        a = next((c for c in cols if c.startswith("earlier_") and c != "earlier_period"), None)
        z = a and a.replace("earlier_", "later_")
    else:
        m = m or next((c for c in ("complaints", "arrests", "people_shot", "shooting_incidents") if c in cols), None)
        a = z = m if m in cols else None
    if not a:
        return None
    by = ["station_complex" if d == "station" else d for d in e.get("by", [])]
    if not by:
        by = [c for c in AREA_COLUMNS if c in cols][:1]
    if any(b not in cols for b in by):
        return None
    out = {}
    for r in t["rows"]:
        key = tuple(None if r[b] == "Not recorded" else _area(r[b], e.get("cuts")) or "?" if b in AREA_COLUMNS else r[b] for b in by)
        if key in out:
            return None  # the same row twice
        out[key] = (r[a], r[z]) if "periods" in e else r[a]
    if e.get("measure") == "compstat":
        out = {(): v} if (v := next(iter(out.values()), None)) is not None and len(out) == 1 else out
    return out


def matches(turn, e: dict, ref: dict) -> str | None:
    """None when every figure agrees with the reference; otherwise what differs."""
    got, want = rows_of(turn, e), ref["rows"]
    if got is None:
        return "no such figure in the table"
    if list(want) == [()] and len(got) == 1:
        got = {(): next(iter(got.values()))}
    if e.get("areas") and all(k != "borough" for k, _ in e["areas"]):
        # rows inside one precinct or district: areas with none of it are not listed
        got = {k: v for k, v in got.items() if k in want or v not in (0, (0, 0))}
    for k, v in got.items():
        if k not in want and v == 0 and e.get("by", [""])[0] in ("hour", "month", "year"):
            continue  # an hour with none is a real row
        if k not in want:
            return f"row {k} is not in the reference"
        a, b = (v, want[k]) if isinstance(v, tuple) else ((v,), (want[k],))
        if any(abs(float(x or 0) - float(y or 0)) > 0.051 for x, y in zip(a, b, strict=True)):
            return f"{k}: {v} instead of {want[k]}"
    ranked = e.get("top") or ref["low"] or len(got) < len(want)
    if ranked:
        def size(v):
            return (v[1] - v[0]) if isinstance(v, tuple) else v
        # "Not recorded" has no place in an order: it comes after all the others, if there is room.
        if any(None in k for k in got) and None not in list(got)[-1]:
            return "the row of unrecorded values is not last"
        got, want = ({k: v for k, v in x.items() if None not in k} for x in (got, want))
        best = sorted(map(size, want.values()), reverse=not ref["low"])
        if len(got) != (e.get("top") or min(len(got), len(want))):
            return f"{len(got)} rows instead of {e['top']}"
        mine = sorted(map(size, got.values()), reverse=not ref["low"])
        if any(abs(x - y) > 0.051 for x, y in zip(mine, best, strict=False)):
            return "not the right ranking"
        if not (e.get("top") or e.get("low") or e.get("by")):
            return f"rows missing: {sorted(map(str, set(want) - set(got)))[:4]}"
    return None
