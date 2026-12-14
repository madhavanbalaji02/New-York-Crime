"""Read-only access to Neo4j through the Neo4j Cypher MCP server.

All Neo4j access from the chat service, LLM-written Cypher and our own fixed queries alike,
goes through the MCP tool `read_neo4j_cypher`. The server is read-only (write tool hidden,
READ routing patched, see docker/neo4j-mcp/Dockerfile), so the service holds no Neo4j
credentials at all.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from nyc_crime_rag.config import settings

log = logging.getLogger(__name__)


class CypherError(Exception):
    """Neo4j rejected the query (syntax, unknown property, access mode, timeout...)."""


class GraphUnavailable(Exception):
    """The MCP server or Neo4j cannot be reached."""


@asynccontextmanager
async def mcp_session():
    try:
        async with (
            streamable_http_client(settings().neo4j_mcp_url) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session
    except (CypherError, GraphUnavailable):
        raise
    except Exception as exc:  # connection refused, DNS, protocol errors
        if isinstance(exc, BaseExceptionGroup):  # anyio task groups wrap errors
            inner = [e for e in exc.exceptions if isinstance(e, CypherError | GraphUnavailable)]
            if inner:
                raise inner[0] from exc
        raise GraphUnavailable(f"MCP server unavailable: {exc}") from exc


async def read_cypher(query: str, params: dict | None = None) -> list[dict]:
    """Run one read query; returns rows as dicts (dates come back as ISO strings)."""
    async with mcp_session() as session:
        result = await session.call_tool(
            "read_neo4j_cypher", {"query": query, "params": params or {}}
        )
    text = "".join(getattr(c, "text", "") for c in (result.content or []))
    if getattr(result, "isError", False) or getattr(result, "is_error", False):
        raise CypherError(text.strip()[:2000] or "unknown Neo4j error")
    if not text.strip():
        return []
    try:
        rows = json.loads(text)
    except json.JSONDecodeError as exc:
        # The server truncates oversized results to NEO4J_RESPONSE_TOKEN_LIMIT.
        raise CypherError("result too large to return; add a LIMIT or aggregate") from exc
    return rows if isinstance(rows, list) else [rows]


async def graph_healthy() -> bool:
    try:
        await read_cypher("RETURN 1 AS ok")
        return True
    except Exception:  # noqa: BLE001
        return False
