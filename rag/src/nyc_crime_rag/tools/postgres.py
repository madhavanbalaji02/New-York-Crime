"""Postgres access as the read-only `ai_agent` role: the SQL agent's runner and fixed forecasts.

`ai_agent` is SELECT-only and has statement_timeout=15s (set on the role). Pools are created
once in the app lifespan.
"""

from __future__ import annotations

import datetime as dt
import decimal
import logging
import re
from contextlib import asynccontextmanager

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from nyc_crime_rag.config import settings

log = logging.getLogger(__name__)

_pools: dict[str, AsyncConnectionPool] = {}


def _conninfo(dbname: str) -> str:
    # Keyword form via psycopg's make_conninfo-compatible kwargs (no URL encoding issues with
    # special characters in the password, cf. CLAUDE.md Session 20).
    from psycopg.conninfo import make_conninfo

    s = settings()
    return make_conninfo(host=s.pg_host, port=s.pg_port, dbname=dbname,
                         user=s.agent_pg_user, password=s.agent_pg_password,
                         application_name="nyc_crime_rag")


async def open_pools() -> None:
    s = settings()
    for db in (s.pg_crime_db, s.pg_analytics_db):
        pool = AsyncConnectionPool(_conninfo(db), min_size=1, max_size=4, open=False,
                                   kwargs={"autocommit": True, "row_factory": dict_row})
        await pool.open(wait=True, timeout=15)
        _pools[db] = pool


async def close_pools() -> None:
    for pool in _pools.values():
        await pool.close()
    _pools.clear()


@asynccontextmanager
async def connection(db: str | None = None):
    async with _pools[db or settings().pg_crime_db].connection() as conn:
        yield conn


def jsonable(value):
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, dt.datetime | dt.date):
        return value.isoformat()
    return value


async def fetch(conn: AsyncConnection, sql: str, params=None, max_rows: int | None = None):
    """Run a query; returns (columns, rows as dicts, truncated?)."""
    max_rows = max_rows or settings().max_result_rows
    async with conn.cursor() as cur:
        await cur.execute(sql, params)
        if cur.description is None:
            return [], [], False
        columns = [d.name for d in cur.description]
        rows = await cur.fetchmany(max_rows + 1)
    truncated = len(rows) > max_rows
    rows = [{k: jsonable(v) for k, v in r.items()} for r in rows[:max_rows]]
    return columns, rows, truncated


def render(sql: str, params: dict | None) -> str:
    """The query with its parameters written in, for DISPLAY only (the "query" event and the
    evidence packet). Execution always binds parameters; this text is never run."""
    if not params:
        return sql

    def lit(v) -> str:
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if isinstance(v, int | float):
            return repr(v)
        if isinstance(v, list | tuple):
            return "ARRAY[" + ", ".join(lit(x) for x in v) + "]"
        if isinstance(v, dt.date):
            return f"DATE '{v.isoformat()}'"
        return "'" + str(v).replace("'", "''") + "'"

    return re.sub(r"%\((\w+)\)s", lambda m: lit(params[m.group(1)]) if m.group(1) in params
                  else m.group(0), sql)


# ── SQL agent support (sql_chatbot's fetchSchema + EXPLAIN validation) ──────────────────

_schema_cache: str | None = None


async def fetch_schema() -> str:
    """Same shape as sql_chatbot's fetchSchema(): CREATE TABLE blocks for the public schema."""
    global _schema_cache
    if _schema_cache is None:
        async with connection() as conn:
            _, rows, _ = await fetch(conn, """
                SELECT table_name, column_name, data_type, character_maximum_length
                FROM information_schema.columns
                WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position""", max_rows=5000)
        tables: dict[str, list[str]] = {}
        for r in rows:
            typ = (f"{r['data_type']}({r['character_maximum_length']})"
                   if r["character_maximum_length"] else r["data_type"])
            tables.setdefault(r["table_name"], []).append(f'  "{r["column_name"]}" {typ}')
        _schema_cache = "\n\n".join(
            f"CREATE TABLE {t} (\n" + ",\n".join(cols) + "\n)" for t, cols in tables.items()
        )
    return _schema_cache


async def explain(sql: str) -> str | None:
    """None if Postgres can plan the query, else the error message (sql_chatbot's check)."""
    try:
        async with connection() as conn:
            await conn.execute(f"EXPLAIN {sql}")
        return None
    except Exception as exc:  # noqa: BLE001
        return str(exc).strip()[:1000]


async def latest_data_date() -> dt.date | None:
    """Fallback when the graph is down (indexed: idx_ci_incident_date)."""
    async with connection() as conn:
        _, rows, _ = await fetch(conn, 'SELECT max("INCIDENT_DATE")::date AS d FROM crime_incidents')
    return dt.date.fromisoformat(rows[0]["d"]) if rows and rows[0]["d"] else None
