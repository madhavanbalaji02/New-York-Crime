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
# One definition per numbered reference: matched whole by direct_reference() and found inside
# a sentence by direct_references_in().
_PRECINCT_REF = (r"(?:(?:the\s+)?(\d{1,3})(?:st|nd|rd|th)?\s+(?:precinct|pct)"
                 r"|(?:precinct|pct)\s*#?\s*(\d{1,3}))")
_COUNCIL_REF = r"(?:(?:city\s+)?council\s+district|council|district)\s*#?\s*(\d{1,2})"
_NTA_REF = r"((?:MN|BX|BK|QN|SI)\d{4})"
_PRECINCT = re.compile(rf"^\s*{_PRECINCT_REF}\s*$", re.IGNORECASE)
_COUNCIL = re.compile(rf"^\s*{_COUNCIL_REF}\s*$", re.IGNORECASE)
_NTA_CODE = re.compile(rf"^\s*{_NTA_REF}\s*$", re.IGNORECASE)
# Inside a sentence a bare "district 3" or "council 3" is too loose; only "council district N"
# (optionally "city council district N") is taken as a council district there.
_IN_TEXT = re.compile(
    rf"\b(?:{_PRECINCT_REF}|(?:city\s+)?council\s+district\s*#?\s*\d{{1,2}}|{_NTA_REF})\b",
    re.IGNORECASE)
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
    from nyc_crime_rag.resolve import borough as fuzzy_borough

    borough = BOROUGHS.get(re.sub(r"\s+", " ", place.strip().lower().rstrip("."))) or \
        fuzzy_borough(place)
    if borough:
        return ("Borough", "MATCH (a:Borough {name: $name}) RETURN a.name AS id, a.name AS name",
                {"name": borough})
    return None


def direct_references_in(text: str) -> list[re.Match]:
    """Numbered area references inside a sentence ("for the 75th Precinct", "council district
    33", "BK0101"), each one a span that direct_reference() matches whole. Borough and
    neighborhood names are not found here: they need the full-text lookup and can be part of
    other names ("Manhattan Beach", "Queens Village")."""
    return [m for m in _IN_TEXT.finditer(text) if direct_reference(m.group(0))]


# Two neighborhoods whose scores are this close both plausibly match what was typed.
AMBIGUOUS_RATIO = 0.85


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def ambiguous_names(rows: list[dict], place: str | None) -> list[str]:
    """Neighborhoods that match the typed name about equally well, when the name does not
    single one out ("Midtown", "Bed-Stuy": East or West?). Empty when it is unambiguous."""
    if not place:
        return []
    hoods = [r for r in rows if r["label"] == "Neighborhood"]
    if len(hoods) < 2:
        return []
    typed = _norm_name(place)
    if any(_norm_name(r["name"]) == typed for r in hoods):
        return []  # typed exactly: "Jamaica" is the neighborhood called Jamaica
    top = hoods[0]["score"]
    near = list(dict.fromkeys(r["name"] for r in hoods if r["score"] >= AMBIGUOUS_RATIO * top))
    return near[:4] if len(near) >= 2 else []


def rank(rows: list[dict], place: str | None = None) -> dict:
    """Full-text rows (score-ordered) -> {"primary", "candidates", "ambiguous"} as described
    above; "ambiguous" lists near-tied neighborhoods the typed name does not single out."""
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
    out = {"primary": primary, "candidates": candidates}
    near = ambiguous_names(rows, place)
    if near and primary["label"] == "Neighborhood":
        out["ambiguous"] = near
    return out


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
    return rank(read(driver, FULLTEXT_QUERY, index=NAME_INDEX, q=lucene_query(place)), place)


async def aresolve_place(
    run: Callable[[str, dict], Awaitable[list[dict]]], place: str
) -> dict:
    """Async version: `run(query, params)` executes a read query (e.g. via the MCP server)."""
    direct = direct_reference(place)
    if direct:
        label, query, params = direct
        return _direct_result(label, await run(query, params))
    return rank(await run(FULLTEXT_QUERY, {"index": NAME_INDEX, "q": lucene_query(place)}),
                place)


def _match(label: str, area_id: int | str, name: str, score: float) -> dict:
    area_type = AREA_TYPE[label]
    return {"area_type": area_type, "label": label, "id": area_id, "name": name,
            "score": round(float(score), 3), "profile_id": f"{area_type}:{area_id}"}
