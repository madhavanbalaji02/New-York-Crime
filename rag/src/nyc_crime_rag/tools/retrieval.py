"""Knowledge retrieval: question -> local embedding server (TEI) -> Neo4j vector indexes (via MCP).

Uses the same pinned model and query prefix as the corpus build (knowledge/build.py); the build
refuses to run against a different model, and so does this module at startup.
"""

from __future__ import annotations

import logging

import httpx

from nyc_crime_rag.config import settings
from nyc_crime_rag.knowledge.build import (
    EMBED_MODEL,
    EMBED_REVISION,
    INDEXES,
    QUERY_PREFIX,
)
from nyc_crime_rag.tools.neo4j_mcp import read_cypher

log = logging.getLogger(__name__)

_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(base_url=settings().embeddings_url, timeout=15)
    return _client


async def check_model() -> None:
    info = (await client().get("/info")).raise_for_status().json()
    if (info.get("model_id"), info.get("model_sha")) != (EMBED_MODEL, EMBED_REVISION):
        raise RuntimeError(f"embedding server serves {info.get('model_id')}@{info.get('model_sha')}, "
                           f"corpus was built with {EMBED_MODEL}@{EMBED_REVISION}")


async def embed_question(text: str) -> list[float]:
    resp = await client().post("/embed", json={"inputs": QUERY_PREFIX + text, "normalize": True})
    resp.raise_for_status()
    return resp.json()[0]


_PROPS = {
    "ExampleQuery": "node.question AS question, node.cypher AS cypher, node.notes AS notes",
    "GlossaryEntry": "node.title AS title, node.text AS text",
    "AreaProfile": "node.name AS name, node.area_type AS area_type, node.text AS text",
}


async def search(label: str, vector: list[float], k: int) -> list[dict]:
    return await read_cypher(
        f"CALL db.index.vector.queryNodes($index, $k, $v) YIELD node, score "
        f"RETURN node.id AS id, {_PROPS[label]}, score",
        {"index": INDEXES[label], "k": k, "v": vector},
    )


async def profiles_by_id(profile_ids: list[str]) -> list[dict]:
    if not profile_ids:
        return []
    return await read_cypher(
        "MATCH (p:AreaProfile) WHERE p.id IN $ids RETURN p.id AS id, p.name AS name, p.text AS text",
        {"ids": profile_ids},
    )


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
