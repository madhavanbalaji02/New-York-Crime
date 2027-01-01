"""What the published areas are and how they fit together: no database, no model.

A borough contains its precincts and neighborhoods. Council districts are drawn separately, and
seven of them cross a borough line, so "Council District 8 in Manhattan" is a part of the
district, not the district.
"""

from __future__ import annotations

Key = tuple[str, object]  # ("precinct", 14), ("borough", "Queens"), ("neighborhood", "QN0103")
KINDS = ("borough", "precinct", "neighborhood", "council_district")
BOROUGHS = ("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")
NTA_PREFIX = {"MN": "Manhattan", "BX": "Bronx", "BK": "Brooklyn", "QN": "Queens",
              "SI": "Staten Island"}
# Every NYPD precinct with published complaints. Numbers between them do not exist.
PRECINCTS = {
    "Manhattan": (1, 5, 6, 7, 9, 10, 13, 14, 17, 18, 19, 20, 22, 23, 24, 25, 26, 28, 30, 32, 33, 34),
    "Bronx": (40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52),
    "Brooklyn": (60, 61, 62, 63, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78, 79, 81, 83, 84, 88,
                 90, 94),
    "Queens": (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116),
    "Staten Island": (120, 121, 122, 123),
}
COUNCIL_DISTRICTS = range(1, 52)
_COUNCIL = [(1, 10, "Manhattan"), (11, 18, "Bronx"), (19, 32, "Queens"), (33, 48, "Brooklyn"),
            (49, 51, "Staten Island")]
# Districts with at least 1% of a year's complaints in a second borough (checked against the
# complaint records, 2021 to 2025). Anything smaller is a stray record, not a part of the district.
SPLIT_COUNCIL = {5: ("Manhattan", "Queens"), 8: ("Manhattan", "Bronx"), 10: ("Manhattan", "Bronx"),
                 32: ("Queens", "Brooklyn"), 34: ("Brooklyn", "Queens"), 37: ("Brooklyn", "Queens"),
                 50: ("Staten Island", "Brooklyn")}


def boroughs_of(key: Key) -> tuple[str, ...]:
    """The borough(s) an area lies in."""
    kind, v = key
    if kind == "borough":
        return (str(v),)
    if kind == "neighborhood":
        b = NTA_PREFIX.get(str(v)[:2].upper())
        return (b,) if b else ()
    if kind == "precinct":
        return tuple(b for b, nums in PRECINCTS.items() if int(v) in nums)
    if int(v) in SPLIT_COUNCIL:
        return SPLIT_COUNCIL[int(v)]
    return tuple(b for lo, hi, b in _COUNCIL if lo <= int(v) <= hi)


def contains(parent: Key, child: Key) -> bool:
    """The whole child lies in the parent (True only for a borough and an area it does not share)."""
    return parent[0] == "borough" and child != parent and boroughs_of(child) == (parent[1],)


def crosses(parent: Key, child: Key) -> bool:
    """Part of the child lies in the parent and part does not."""
    return parent[0] == "borough" and child != parent and parent[1] in boroughs_of(child) \
        and len(boroughs_of(child)) > 1


def exists(key: Key) -> bool:
    return bool(boroughs_of(key))


def split_districts(borough: str) -> list[int]:
    return sorted(d for d, bs in SPLIT_COUNCIL.items() if borough in bs)


def numbered(kind: str, lo: int, hi: int) -> list[int]:
    """The precincts or council districts a range names ("40 to 44"), existing ones only."""
    known = sorted(n for nums in PRECINCTS.values() for n in nums) if kind == "precinct" \
        else COUNCIL_DISTRICTS
    return [n for n in known if min(lo, hi) <= n <= max(lo, hi)]


def key_of(match: dict | None) -> Key | None:
    """A resolved place's identity."""
    p = match or {}
    kind, v = p.get("area_type"), p.get("id")
    if kind == "borough":
        return kind, p.get("name")
    if kind in ("precinct", "council_district"):
        return kind, int(v)
    return (kind, str(v)) if kind == "neighborhood" else None
