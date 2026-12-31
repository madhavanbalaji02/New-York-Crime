"""Which areas share a border with one area: one fixed, parameterised read of the graph.

The only graph query the chat runs besides name lookup and text retrieval. It returns area
numbers and codes, never figures: the compiler counts them from the complaint records.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

_LABEL = {"precinct": "Precinct", "neighborhood": "Neighborhood", "council_district": "CouncilDistrict"}
QUERIES = {kind: (f"MATCH (:{label} {{id: $id}})-[:ADJACENT_TO]-(n:{label}) "
                  "RETURN DISTINCT n.id AS id, n.name AS name ORDER BY id")
           for kind, label in _LABEL.items()}


async def bordering(run: Callable[[str, dict], Awaitable[list[dict]]], area: dict) -> list[dict]:
    """The areas of the same kind that share a border with `area`, as resolved areas."""
    kind = area["area_type"]
    rows = await run(QUERIES[kind], {"id": area["id"]})
    return [{"area_type": kind, "id": r["id"], "name": r["name"], "label": _LABEL[kind],
             "profile_id": f"{kind}:{r['id']}"} for r in rows if str(r["id"]) != str(area["id"])]
