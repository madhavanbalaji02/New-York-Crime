"""Check that the chat service's database role cannot write. Prints no credentials.

Runs inside the rag container, using the service's own settings and connection code:

    docker exec -i nyc_crime_rag python - < rag/scripts/verify_readonly.py

Exit 0: every check passed. Exit 1: something is writable or unbounded (do not deploy).
Every write it attempts runs in a transaction that is rolled back, and it targets a temporary
table that would vanish with the session, so it cannot change data even on a misconfigured
server.
"""

import asyncio
import sys

from psycopg import AsyncConnection
from psycopg.rows import dict_row

from nyc_crime_rag.config import settings
from nyc_crime_rag.tools.postgres import _conninfo


async def check(db: str) -> list[str]:
    failures: list[str] = []
    async with await AsyncConnection.connect(_conninfo(db), row_factory=dict_row) as conn:
        cur = await conn.execute(
            "SELECT current_user AS who, "
            "current_setting('default_transaction_read_only') AS read_only, "
            "current_setting('statement_timeout') AS timeout, "
            "(SELECT rolsuper OR rolcreaterole OR rolcreatedb FROM pg_roles "
            " WHERE rolname = current_user) AS privileged")
        row = await cur.fetchone()
        print(f"[{db}] role={row['who']} read_only={row['read_only']} "
              f"statement_timeout={row['timeout']} privileged={row['privileged']}")
        if row["read_only"] != "on":
            failures.append(f"{db}: default_transaction_read_only is {row['read_only']}")
        if row["timeout"] in ("0", "0ms"):
            failures.append(f"{db}: no statement_timeout")
        if row["privileged"]:
            failures.append(f"{db}: role is superuser or can create roles/databases")
        cur = await conn.execute(
            "SELECT count(*) AS n FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p') AND ("
            " has_table_privilege(current_user, c.oid, 'INSERT') OR "
            " has_table_privilege(current_user, c.oid, 'UPDATE') OR "
            " has_table_privilege(current_user, c.oid, 'DELETE') OR "
            " has_table_privilege(current_user, c.oid, 'TRUNCATE'))")
        writable = (await cur.fetchone())["n"]
        print(f"[{db}] public tables with INSERT/UPDATE/DELETE/TRUNCATE: {writable}")
        if writable:
            failures.append(f"{db}: {writable} writable tables")
        await conn.rollback()
        try:
            await conn.execute("CREATE TEMP TABLE readonly_probe (x int)")
            failures.append(f"{db}: a write (CREATE TEMP TABLE) succeeded")
        except Exception as exc:  # noqa: BLE001 - the expected outcome
            print(f"[{db}] write refused: {type(exc).__name__}")
        finally:
            await conn.rollback()
    return failures


async def main() -> int:
    s = settings()
    failures: list[str] = []
    for db in (s.pg_crime_db, s.pg_analytics_db):
        failures += await check(db)
    for f in failures:
        print(f"FAIL {f}")
    print("read-only verification:", "FAILED" if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
