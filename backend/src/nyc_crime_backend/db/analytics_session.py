"""Async engine for the `nyc_crime_analytics` database.

A second engine rather than a second schema: the per-crime-type forecast table lives
in its own database (same Postgres server), written by the pipeline's gold_ml/studio.py.
SQLAlchemy binds an engine to one database, so
reading it needs its own engine/sessionmaker. Pooling rationale is the same
as db/async_session.py's; the pool here is smaller because this endpoint is
expected to see far less traffic than the map/stats ones.
"""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from nyc_crime_backend.core.config import get_settings

analytics_engine = create_async_engine(
    get_settings().nyc_analytics_database_url,
    pool_size=2,
    max_overflow=5,
    pool_pre_ping=True,
)

AnalyticsSessionLocal = async_sessionmaker(analytics_engine, expire_on_commit=False)


async def get_analytics_db() -> AsyncGenerator[AsyncSession, None]:
    async with AnalyticsSessionLocal() as session:
        yield session
