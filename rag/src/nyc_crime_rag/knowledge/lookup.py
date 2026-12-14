"""Resolve a place name a visitor typed to NYC areas: neighborhood (2020 NTA), NYPD precinct,
council district or borough.

Numbered references ("75th precinct", "council district 33") and borough names are matched
exactly by pattern; anything else goes to the full-text index `area_name_lookup` (built by
build.py over area names + neighborhood aliases), not vectors: embeddings were unreliable at
name matching in the Chicago benchmark this design comes from.

A name like "Midtown South" matches both a neighborhood ("Midtown South-Flatiron-Union Square")
and a precinct ("Midtown South Precinct"). Both are true, so the best match of EACH kind is
returned and a primary picked by preference: the neighborhood (the everyday notion of a place)
unless the visitor explicitly named a precinct or district, or no neighborhood matched well.

The query building and ranking are pure functions; `resolve_place` (sync, a neo4j driver: build
and eval scripts) and `aresolve_place` (async, any query runner: the chat service, which reads
Neo4j only through the read-only MCP server) share them.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_PRECINCT = re.compile(
    r"^\s*(?:(?:the\s+)?(\d{1,3})(?:st|nd|rd|th)?\s+(?:precinct|pct)"
    r"|(?:precinct|pct)\s*#?\s*(\d{1,3}))\s*$",
    re.IGNORECASE,
)
_COUNCIL = re.compile(
    r"^\s*(?:(?:city\s+)?council\s+district|council|district)\s*#?\s*(\d{1,2})\s*$",
    re.IGNORECASE,
)
_NTA_CODE = re.compile(r"^\s*((?:MN|BX|BK|QN|SI)\d{4})\s*$", re.IGNORECASE)
BOROUGHS = {
    "manhattan": "Manhattan", "new york county": "Manhattan",
    "bronx": "Bronx", "the bronx": "Bronx", "bronx county": "Bronx",
    "brooklyn": "Brooklyn", "kings county": "Brooklyn",
    "queens": "Queens", "queens county": "Queens",
    "staten island": "Staten Island", "richmond county": "Staten Island",
}
# 2020 NTA codes start with the borough's two-letter code, which lets forecasts be summed
# per borough from the neighborhood rows.
BOROUGH_NTA_PREFIX = {"Manhattan": "MN", "Bronx": "BX", "Brooklyn": "BK", "Queens": "QN",
                      "Staten Island": "SI"}
AREA_TYPE = {"Neighborhood": "neighborhood", "Precinct": "precinct",
             "CouncilDistrict": "council_district", "Borough": "borough"}
PREFERENCE = ("Neighborhood", "Precinct", "CouncilDistrict")
NAME_INDEX = "area_name_lookup"
# A neighborhood match is preferred only if it is not a weak, fuzzy-only hit next to a much
# stronger match of another kind.
MIN_RELATIVE_SCORE = 0.3

FULLTEXT_QUERY = (
    "CALL db.index.fulltext.queryNodes($index, $q) YIELD node, score "
    "RETURN labels(node)[0] AS label, node.id AS id, node.name AS name, score "
    "ORDER BY score DESC LIMIT 20"
)


def lucene_query(place: str) -> str:
    """Exact phrase (boosted) OR all words, each allowing one typo (words of 3+ letters)."""
    terms = [_LUCENE_SPECIAL.sub(r"\\\1", t) for t in place.lower().split() if t]
    if not terms:
        raise ValueError("empty place name")
    phrase = '"' + " ".join(terms) + '"^4'
    fuzzy = " AND ".join(f"{t}~1" if len(t) >= 3 else t for t in terms)
    return f"{phrase} OR ({fuzzy})"


def direct_reference(place: str) -> tuple[str, str, dict] | None:
    """'75th precinct' / 'council district 33' / 'Brooklyn' / 'BK0101' -> (label, query, params)
    for an exact lookup."""
    m = _PRECINCT.match(place)
    if m:
        return ("Precinct", "MATCH (a:Precinct {id: $id}) RETURN a.id AS id, a.name AS name",
                {"id": int(m.group(1) or m.group(2))})
    m = _COUNCIL.match(place)
    if m:
        return ("CouncilDistrict",
                "MATCH (a:CouncilDistrict {id: $id}) RETURN a.id AS id, a.name AS name",
                {"id": int(m.group(1))})
    m = _NTA_CODE.match(place)
    if m:
        return ("Neighborhood",
                "MATCH (a:Neighborhood {id: $id}) RETURN a.id AS id, a.name AS name",
                {"id": m.group(1).upper()})
    borough = BOROUGHS.get(re.sub(r"\s+", " ", place.strip().lower().rstrip(".")))
    if borough:
        return ("Borough", "MATCH (a:Borough {name: $name}) RETURN a.name AS id, a.name AS name",
                {"name": borough})
    return None


def rank(rows: list[dict]) -> dict:
    """Full-text rows (score-ordered) -> {"primary", "candidates"} as described above."""
    best: dict[str, dict] = {}
    for r in rows:  # the first row per label is its best
        best.setdefault(r["label"], _match(r["label"], r["id"], r["name"], r["score"]))
    candidates = sorted(best.values(), key=lambda m: -m["score"])
    if not candidates:
        return {"primary": None, "candidates": []}
    top = candidates[0]["score"]
    primary = next(
        (best[lbl] for lbl in PREFERENCE
         if lbl in best and best[lbl]["score"] >= MIN_RELATIVE_SCORE * top),
        candidates[0],
    )
    return {"primary": primary, "candidates": candidates}


def _direct_result(label: str, rows: list[dict]) -> dict:
    hit = [_match(label, r["id"], r["name"], 1.0) for r in rows]
    return {"primary": hit[0] if hit else None, "candidates": hit}


def resolve_place(driver, place: str) -> dict:
    """Sync version (neo4j driver). Returns {"primary": match | None, "candidates": [...]}."""
    from nyc_crime_rag.knowledge.build import read

    direct = direct_reference(place)
    if direct:
        label, query, params = direct
        return _direct_result(label, read(driver, query, **params))
    return rank(read(driver, FULLTEXT_QUERY, index=NAME_INDEX, q=lucene_query(place)))


async def aresolve_place(
    run: Callable[[str, dict], Awaitable[list[dict]]], place: str
) -> dict:
    """Async version: `run(query, params)` executes a read query (e.g. via the MCP server)."""
    direct = direct_reference(place)
    if direct:
        label, query, params = direct
        return _direct_result(label, await run(query, params))
    return rank(await run(FULLTEXT_QUERY, {"index": NAME_INDEX, "q": lucene_query(place)}))


def _match(label: str, area_id: int | str, name: str, score: float) -> dict:
    area_type = AREA_TYPE[label]
    return {"area_type": area_type, "label": label, "id": area_id, "name": name,
            "score": round(float(score), 3), "profile_id": f"{area_type}:{area_id}"}
