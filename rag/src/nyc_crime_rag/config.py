"""Service settings, read from the environment (Vault-rendered rag.env + compose `environment`)."""

from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

NY_TZ = ZoneInfo("America/New_York")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    # LLM
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"
    # Tried in order when the main model is rate limited (each has its own free quota).
    groq_fallback_models: list[str] = ["openai/gpt-oss-20b"]
    llm_timeout_s: float = 60.0
    rate_limit_max_wait_s: float = 20.0  # honour Groq's retry-after up to this, once

    # Neo4j: ONLY through the read-only MCP server (the service holds no Neo4j credentials)
    neo4j_mcp_url: str = "http://neo4j-mcp:8000/mcp/"

    # The backend API: address / building lookup (NYC GeoSearch) and point -> areas.
    backend_url: str = "http://backend:8000"

    # Postgres, read-only role ai_agent (SELECT-only, statement_timeout=15s)
    pg_host: str = "postgres"
    pg_port: int = 5432
    agent_pg_user: str
    agent_pg_password: str
    pg_crime_db: str = "nyc_crime"
    pg_analytics_db: str = "nyc_crime_analytics"

    # LangGraph checkpoints (role chat_checkpointer, DB nyc_crime_chat)
    checkpoint_postgres_uri: str
    thread_ttl_hours: int = 24
    thread_sweep_interval_s: int = 900

    # Years of complaints held in the Neo4j graph before the current one. Same env var as the
    # pipeline's graph sync (airflow/nyc_crime_scripts/graph/neo4j_crime_graph.py) reads.
    graph_window_years: int = Field(default=5, ge=1)

    # Local embeddings (TEI)
    embeddings_url: str = "http://embeddings:80"

    # Limits
    max_message_chars: int = 1000
    max_result_rows: int = 1000  # rows fetched / sent to the browser
    llm_rows: int = 30  # rows the LLM sees
    # Log a privacy-safe fingerprint (rule IDs and structure, never values or text) when a
    # written answer fails validation. Off by default; see diagnostics.py.
    answer_diagnostics: bool = False
    history_turns: int = 5  # earlier turns given to the planner / SQL writer
    max_query_attempts: int = 3

    # Concurrency and backpressure (per process). The free model quota is the real limit:
    # beyond max_active_turns + max_waiting_turns a question is refused with 503 + Retry-After
    # rather than queued behind work the quota could never serve.
    max_active_turns: int = Field(default=4, ge=1)
    max_waiting_turns: int = Field(default=8, ge=0)
    slot_wait_s: float = 45.0  # longest a queued question waits for a slot
    max_pending_per_thread: int = Field(default=2, ge=1)  # one running + one waiting
    retry_after_s: int = 30
    sse_queue_size: int = 256
    sse_heartbeat_s: float = 15.0
    shutdown_grace_s: float = 20.0  # drain running turns before cancelling them
    # Readiness: the graph may lag the complaint records by at most this many days.
    graph_max_lag_days: int = 10

    # Langfuse (SDK reads LANGFUSE_* itself; these only gate behaviour)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_tracing_environment: str = "production"


@lru_cache
def settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


def today_ny() -> date:
    return datetime.now(NY_TZ).date()


def window_start(today: date | None = None, years: int | None = None) -> date:
    """First date held in the graph: Jan 1 of (current New York year - graph_window_years)."""
    today = today or today_ny()
    if years is None:
        years = settings().graph_window_years
    return date(today.year - years, 1, 1)
