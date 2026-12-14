"""Retrieval regression test for the knowledge corpus, on the real production path.

    python -m nyc_crime_rag.knowledge.eval_retrieval [--min-hit3 0.85]

For each case in retrieval_testset.json:
- vector: question (with QUERY_PREFIX) -> embedding server -> the label's Neo4j vector index;
  scores hit@1 / hit@3 / MRR.
- lookup (cases with a `place`): the place name a visitor typed -> lookup.resolve_place
  (full-text index over names + aliases, typo-tolerant, neighborhood preferred) -> the
  primary match's profile id; scores hit@1.
  Cases marked `lookup_only` (typos) are skipped for the vector score.

Re-run after ANY change to the embedding model/revision, the corpus, aliases.yaml or the
lookup query. Exits non-zero if vector hit@3 drops below --min-hit3.

Env: as build.py (NEO4J_*, EMBEDDINGS_URL).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import httpx

from nyc_crime_rag.knowledge.build import (
    INDEXES,
    QUERY_PREFIX,
    check_embedding_server,
    driver_from_env,
    embeddings_url,
    read,
)
from nyc_crime_rag.knowledge.lookup import resolve_place

log = logging.getLogger("knowledge.eval")
HERE = Path(__file__).parent
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    p = argparse.ArgumentParser()
    p.add_argument("--min-hit3", type=float, default=0.85)
    args = p.parse_args()

    cases = json.loads((HERE / "retrieval_testset.json").read_text())
    driver = driver_from_env()
    try:
        with httpx.Client(timeout=60) as client:
            check_embedding_server(client)
            vec_cases = [c for c in cases if not c.get("lookup_only")]
            vectors = client.post(
                f"{embeddings_url()}/embed",
                json={"inputs": [QUERY_PREFIX + c["q"] for c in vec_cases], "normalize": True},
            ).raise_for_status().json()

        hit1 = hit3 = 0
        rr = 0.0
        for c, v in zip(vec_cases, vectors, strict=True):
            rows = read(
                driver,
                "CALL db.index.vector.queryNodes($index, 10, $v) YIELD node, score "
                "RETURN node.id AS id, score",
                index=INDEXES[c["label"]],
                v=v,
            )
            ranked = [r["id"] for r in rows]
            rank = next((i + 1 for i, rid in enumerate(ranked) if rid in c["expect"]), None)
            hit1 += rank == 1
            hit3 += bool(rank and rank <= 3)
            rr += 1 / rank if rank else 0
            if rank != 1:
                log.info('  vector miss (rank %s): "%s" -> %s, want %s', rank, c["q"],
                         ranked[0] if ranked else None, c["expect"][0])
        n = len(vec_cases)
        log.info("VECTOR  hit@1 %d/%d  hit@3 %d/%d  MRR %.3f", hit1, n, hit3, n, rr / n)

        place_cases = [c for c in cases if c.get("place")]
        lhit = 0
        for c in place_cases:
            res = resolve_place(driver, c["place"])
            ok = bool(res["primary"]) and res["primary"]["profile_id"] in c["expect"]
            lhit += ok
            if not ok:
                log.info('  lookup miss: "%s" -> primary %s; candidates %s; want %s', c["place"],
                         res["primary"] and res["primary"]["name"],
                         [f"{m['name']} ({m['label']}, {m['score']})" for m in res["candidates"]],
                         c["expect"][0])
        log.info("LOOKUP  hit@1 %d/%d", lhit, len(place_cases))
    finally:
        driver.close()
    if hit3 / n < args.min_hit3:
        raise SystemExit(f"vector hit@3 {hit3}/{n} below threshold {args.min_hit3}")


if __name__ == "__main__":
    main()
