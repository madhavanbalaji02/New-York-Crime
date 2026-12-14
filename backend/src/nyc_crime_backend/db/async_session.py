"""Async engine for the FastAPI app (db/session.py's sync engine stays as-is,
used only by Alembic — see that file).

A connection pool, not a new connection per request: opening a connection
means a TCP handshake plus Postgres forking/authenticating a backend
process, on the order of tens of milliseconds. Doing that on every request
means every request pays that cost, and under concurrent load each
in-flight request holds its own Postgres backend process — that exhausts
`max_connections` quickly and independently of how much actual query work
is happening. The pool below keeps a small number of already-authenticated
connections open and hands them out per request (bounded by pool_size +
max_overflow), so the handshake cost is paid once per pooled connection,
not once per request, and the number of concurrent Postgres backends stays
predictable regardless of request volume.
"""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from nyc_crime_backend.core.config import get_settings

# postgresql+psycopg supports both sync and async (psycopg3's native asyncio
# support) off the same URL — create_engine vs create_async_engine decides
# which mode is used, so this reuses the exact same Settings.database_url
# that db/session.py and alembic/env.py already use.
engine = create_async_engine(
    get_settings().database_url,
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
