"""Code-level checks on LLM-written queries (defence in depth).

These run BEFORE execution. They are not the primary protection: the credentials are
read-only (ai_agent is SELECT-only; the MCP server is read-only and Neo4j enforces READ mode).
The guards turn obvious misuse into a clean "invalid query" with a reason the LLM can act on.
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

# ── Cypher ───────────────────────────────────────────────────────────────────────────────

_STRINGS = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`")
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_CYPHER_FORBIDDEN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|LOAD\s+CSV|USE|GRANT|DENY|REVOKE"
    r"|ALTER|RENAME|START|STOP|TERMINATE|SHOW)\b|\bIN\s+TRANSACTIONS\b",
    re.IGNORECASE,
)
# A CALL is a subquery (`CALL { ... }`, or Neo4j 5's `CALL (vars) { ... }`) or a procedure.
_CALL = re.compile(r"\bCALL\s*(\{|\(|[A-Za-z_][\w.]*)", re.IGNORECASE)
_ALLOWED_PROCS = ("db.index.vector.querynodes", "db.index.fulltext.querynodes")
_HAS_LIMIT = re.compile(r"\bLIMIT\s+\d+", re.IGNORECASE)
_HAS_RETURN = re.compile(r"\bRETURN\b", re.IGNORECASE)


class InvalidQuery(ValueError):
    pass


# ── Locations of individual incidents ────────────────────────────────────────────────────
# The chat gives counts by area and time, never the point where a crime, arrest or shooting
# happened (NYPD publishes them, but a list of exact points next to a question like "every
# robbery in Harlem last month" is not something to hand out). Queries may still filter or
# group by coordinates; they may not return them. Subway stations are places, not incidents,
# so their coordinates are fine. strip_locations() below is the second layer, on the results.

NO_LOCATIONS = ("exact locations of individual crimes, arrests or shootings are not shared: do "
                "not return latitude/longitude or whole crime records; return counts by area "
                "(neighborhood, precinct, borough) or by time instead")
_COORD_REF = re.compile(r"\b(latitude|longitude)\b", re.IGNORECASE)
_COORD_NAME = re.compile(r"^(lat|lon|lng|long|latitude|longitude|[xy]_coord\w*|location|"
                         r"geocoded_column|lat_lon)$", re.IGNORECASE)
INCIDENT_TABLES = re.compile(r"\b(crime_incidents|arrests|shooting_incidents)\b", re.IGNORECASE)
_RETURN_PART = re.compile(r"\bRETURN\b(.*?)(?=\b(?:ORDER\s+BY|SKIP|LIMIT|UNION|MATCH|WITH|"
                          r"OPTIONAL|CALL)\b|\}|$)", re.IGNORECASE | re.DOTALL)
_COUNTED = re.compile(r"\bcount\s*\(\s*(?:DISTINCT\s+)?$", re.IGNORECASE)


def _check_cypher_locations(bare: str) -> None:
    crime_vars = {m.group(1) for m in _NODE.finditer(bare)
                  if m.group(1) and m.group(2) == "Crime"}
    for part in _RETURN_PART.finditer(bare):
        proj = part.group(1)
        if _COORD_REF.search(proj) or re.search(r"\bproperties\s*\(|\{\s*\.\*", proj):
            raise InvalidQuery(NO_LOCATIONS)
        for v in crime_vars:  # a whole Crime node carries its latitude and longitude
            for m in re.finditer(rf"\b{re.escape(v)}\b(?!\s*\.)", proj):
                if not _COUNTED.search(proj[:m.start()]):
                    raise InvalidQuery(NO_LOCATIONS)


def _check_sql_locations(sql: str, stmt) -> None:
    if not INCIDENT_TABLES.search(sql):
        return
    for e in stmt.selects:
        if isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)):
            raise InvalidQuery(NO_LOCATIONS + "; list the columns you need instead of *")
        if any(_COORD_NAME.match(c.name or "") for c in e.find_all(exp.Column)):
            raise InvalidQuery(NO_LOCATIONS)


def _looks_like_nyc_coordinate(values: list) -> bool:
    nums = [v for v in values if isinstance(v, int | float) and not isinstance(v, bool)]
    if not nums or len(nums) < len([v for v in values if v is not None]):
        return False
    precise = any(abs(v - round(v, 2)) > 1e-9 for v in nums)
    return precise and (all(40.4 <= v <= 41.0 for v in nums)
                        or all(-74.3 <= v <= -73.6 for v in nums))


def _drop_location_keys(value):
    if isinstance(value, dict):
        return {k: _drop_location_keys(v) for k, v in value.items() if not _COORD_NAME.match(k)}
    if isinstance(value, list):
        return [_drop_location_keys(v) for v in value]
    return value


def strip_locations(columns: list[str], rows: list[dict]) -> tuple[list[str], list[dict], bool]:
    """Remove coordinate columns (by name, or by values that are NYC latitudes/longitudes) and
    coordinate fields inside returned records. Returns (columns, rows, anything removed?)."""
    drop = {c for c in columns
            if _COORD_NAME.match(c) or _looks_like_nyc_coordinate([r.get(c) for r in rows])}
    out = [{k: _drop_location_keys(v) for k, v in r.items() if k not in drop} for r in rows]
    nested = out != [{k: v for k, v in r.items() if k not in drop} for r in rows]
    return [c for c in columns if c not in drop], out, bool(drop) or nested


# Which labels each relationship joins (prompts.GRAPH_SCHEMA). ADJACENT_TO joins two areas of
# the same kind. A pattern that strings relationships off the wrong node, such as
# (c)-[:IN_NEIGHBORHOOD]->(n)-[:OF_TYPE]->(t), matches nothing and would be reported as "0
# crimes", so it is rejected with the fix instead.
_AREAS = {"Neighborhood", "Precinct", "CouncilDistrict"}
_REL_ENDS = {
    "OF_TYPE": ({"Crime"}, {"CrimeType"}),
    "IN_CATEGORY": ({"CrimeType"}, {"CrimeCategory"}),
    "ON_DATE": ({"Crime"}, {"Date"}),
    "IN_NEIGHBORHOOD": ({"Crime"}, {"Neighborhood"}),
    "IN_PRECINCT": ({"Crime"}, {"Precinct"}),
    "IN_COUNCIL_DISTRICT": ({"Crime"}, {"CouncilDistrict"}),
    "IN_BOROUGH": (_AREAS, {"Borough"}),
}
_NODE = re.compile(r"\(\s*([A-Za-z_]\w*)?\s*(?::\s*([A-Za-z_]\w*))?[^()]*\)")
_REL = re.compile(r"(<)?-\s*\[\s*\w*\s*:\s*([A-Z_]+)[^\]]*\]\s*-(>)?")


def _check_paths(bare: str) -> None:
    nodes = [(m.start(), m.end(), m.group(1), m.group(2)) for m in _NODE.finditer(bare)]
    labels = {var: label for _, _, var, label in nodes if var and label}

    def label_of(node):
        return node[3] or labels.get(node[2])

    for r in _REL.finditer(bare):
        rel = r.group(2)
        if rel not in _REL_ENDS:
            continue
        left = next((n for n in nodes if n[1] <= r.start() and not bare[n[1]:r.start()].strip()), None)
        right = next((n for n in nodes if n[0] >= r.end() and not bare[r.end():n[0]].strip()), None)
        if not left or not right:
            continue
        a, b = label_of(left), label_of(right)
        if r.group(1) and not r.group(3):  # <-[:REL]-  points right to left
            a, b = b, a
        starts, ends = _REL_ENDS[rel]
        if (a and a not in starts) or (b and b not in ends):
            raise InvalidQuery(
                f"({a or '?'})-[:{rel}]->({b or '?'}) does not exist: {rel} goes from "
                f"{'/'.join(sorted(starts))} to {'/'.join(sorted(ends))}. Start each relationship "
                "from the node it belongs to, e.g. MATCH (c:Crime)-[:IN_NEIGHBORHOOD]->(n), "
                "(c)-[:OF_TYPE]->(t)"
            )


def check_cypher(query: str, max_rows: int) -> str:
    """Return the query to run (with a LIMIT added if missing) or raise InvalidQuery."""
    q = query.strip().strip("`").strip()
    q = re.sub(r"^(cypher|sql)\s*\n", "", q, flags=re.IGNORECASE).strip().rstrip(";").strip()
    bare = _COMMENTS.sub(" ", _STRINGS.sub("''", q))
    if ";" in bare:
        raise InvalidQuery("only a single statement is allowed")
    m = _CYPHER_FORBIDDEN.search(bare)
    if m:
        raise InvalidQuery(f"read-only access: '{m.group(0).upper()}' is not allowed")
    for call in _CALL.finditer(bare):
        target = call.group(1)
        if target not in ("{", "(") and target.lower() not in _ALLOWED_PROCS:
            raise InvalidQuery(f"procedure '{target}' is not allowed")
    if not _HAS_RETURN.search(bare):
        raise InvalidQuery("the query must RETURN results")
    _check_paths(bare)
    _check_cypher_locations(bare)
    if not _HAS_LIMIT.search(bare):
        q = f"{q}\nLIMIT {max_rows}"
    return q


# ── SQL ──────────────────────────────────────────────────────────────────────────────────

_SQL_DML = re.compile(r"\b(UPDATE|DELETE|DROP|INSERT|ALTER)\b", re.IGNORECASE)  # sql_chatbot's
_WRITE_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                exp.Command, exp.Merge, exp.TruncateTable, exp.Into)


def clean_sql(text: str) -> str | None:
    """sql_chatbot's post-processing: INVALID_REQUEST -> None, strip ``` fences."""
    sql = text.strip()
    if "INVALID_REQUEST" in sql:
        return None
    sql = re.sub(r"^```(?:sql)?\n?|```\s*$", "", sql, flags=re.IGNORECASE).strip()
    return sql or None


def check_sql(sql: str) -> str:
    """Exactly one read-only SELECT (or WITH ... SELECT) statement, else InvalidQuery."""
    if _SQL_DML.search(sql):  # same first check as sql_chatbot's validateSQL
        raise InvalidQuery("DML statement detected")
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise InvalidQuery(f"could not parse SQL: {str(exc)[:300]}") from exc
    if len(statements) != 1:
        raise InvalidQuery("exactly one SQL statement is allowed")
    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise InvalidQuery("only SELECT queries are allowed")
    if any(stmt.find_all(*_WRITE_NODES)):
        raise InvalidQuery("only read-only SELECT queries are allowed")
    _check_sql_locations(sql, stmt)
    return sql.strip().rstrip(";")
