"""Pipeline settings, from environment variables (infra/.env, passed to every Airflow and
Spark container by infra/docker-compose.yml). Names match what backend/ and rag/ read, so one
.env serves the whole stack."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import quote_plus


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise RuntimeError(f"environment variable {name} is required")
    return value


@dataclass(frozen=True)
class Settings:
    # Postgres (one server, several databases)
    pg_host: str = field(default_factory=lambda: _env("PG_HOST", "postgres"))
    pg_port: int = field(default_factory=lambda: int(_env("PG_PORT", "5432")))
    pg_user: str = field(default_factory=lambda: _env("PG_USER", "admin"))
    pg_password: str = field(default_factory=lambda: _env("PG_PASSWORD", ""))
    pg_db: str = field(default_factory=lambda: _env("PG_DB", "nyc_crime"))
    pg_analytics_db: str = field(
        default_factory=lambda: _env("NYC_ANALYTICS_DB", "nyc_crime_analytics"))
    iceberg_catalog_db: str = field(
        default_factory=lambda: _env("ICEBERG_CATALOG_DB", "iceberg_catalog"))

    # MinIO (S3 API)
    minio_endpoint: str = field(default_factory=lambda: _env("MINIO_ENDPOINT", "http://minio:9000"))
    minio_access_key: str = field(default_factory=lambda: _env("MINIO_ACCESS_KEY", ""))
    minio_secret_key: str = field(default_factory=lambda: _env("MINIO_SECRET_KEY", ""))
    minio_bucket: str = field(default_factory=lambda: _env("MINIO_BUCKET", "nyc-crime-data"))
    lakehouse_bucket: str = field(default_factory=lambda: _env("LAKEHOUSE_BUCKET", "lakehouse"))

    # Spark
    spark_master: str = field(default_factory=lambda: _env("SPARK_MASTER", "local[*]"))

    # NYC Open Data (Socrata). An app token is optional but avoids throttling.
    socrata_domain: str = field(
        default_factory=lambda: _env("SOCRATA_DOMAIN", "data.cityofnewyork.us"))
    socrata_app_token: str = field(default_factory=lambda: _env("SOCRATA_APP_TOKEN", ""))
    socrata_page_size: int = field(
        default_factory=lambda: int(_env("SOCRATA_PAGE_SIZE", "250000")))

    # Neo4j (the pipeline writes; the chat service reads only through the MCP server)
    neo4j_uri: str = field(default_factory=lambda: _env("NEO4J_URI", "bolt://neo4j:7687"))
    neo4j_user: str = field(default_factory=lambda: _env("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: _env("NEO4J_PASSWORD", ""))
    graph_window_years: int = field(
        default_factory=lambda: int(_env("GRAPH_WINDOW_YEARS", "5")))

    mlflow_tracking_uri: str = field(
        default_factory=lambda: _env("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    forecast_days_ahead: int = field(
        default_factory=lambda: int(_env("FORECAST_DAYS_AHEAD", "7")))

    # First complaint date kept. The historic file has records with occurrence dates as old
    # as the year 1015 (typos and very late reports); NYPD's own published series start in 2006.
    first_date: str = field(default_factory=lambda: _env("FIRST_DATE", "2006-01-01"))

    def pg_url(self, db: str | None = None, driver: str = "psycopg") -> str:
        user, password = quote_plus(self.pg_user), quote_plus(self.pg_password)
        host = f"{self.pg_host}:{self.pg_port}"
        return f"postgresql+{driver}://{user}:{password}@{host}/{db or self.pg_db}"

    def pg_conninfo(self, db: str | None = None) -> str:
        from psycopg.conninfo import make_conninfo

        return make_conninfo(host=self.pg_host, port=self.pg_port, dbname=db or self.pg_db,
                             user=self.pg_user, password=self.pg_password)

    def jdbc_url(self, db: str | None = None) -> str:
        return f"jdbc:postgresql://{self.pg_host}:{self.pg_port}/{db or self.pg_db}"

    @property
    def warehouse(self) -> str:
        return f"s3://{self.lakehouse_bucket}/warehouse"


@lru_cache
def settings() -> Settings:
    return Settings()
