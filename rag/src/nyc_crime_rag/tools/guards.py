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
    return sql.strip().rstrip(";")
