"""Build the knowledge corpus and its Neo4j vector indexes.

Three document kinds, each its own label with its own vector index (so the agent can ask for
"top examples" and "top glossary entries" separately instead of one mixed ranking):

    (:ExampleQuery  {id, question, cypher, notes, text, embedding, text_hash})  examples.yaml
    (:GlossaryEntry {id, title, text, embedding, text_hash})                   glossary.yaml
    (:AreaProfile   {id, area_type, area_id, name, text, embedding, text_hash})
        -[:DESCRIBES]->(:Neighborhood|Precinct|CouncilDistrict)                built from the graph

Profiles are generated from the live graph (neighbours, overlapping areas, the latest full
year's totals and top crime types) plus aliases.yaml, and stamped with the data date they were
built from. Numbers in a chatbot answer must still come from live queries; profiles exist to
resolve names ("Bed-Stuy" -> Bedford-Stuyvesant (West)/(East)) and give context.

Embeddings: local Text Embeddings Inference server (the `embeddings` service in
infra/docker-compose.yml) serving BAAI/bge-base-en-v1.5 at a pinned revision, 768 dims. The build
refuses to run if the server reports a different model/revision: documents and queries must be
embedded by the same model or vector search silently degrades. Documents are embedded as-is;
QUERY_PREFIX is for user questions only. Each node stores a hash of (model, revision, text), so a
rebuild only re-embeds documents whose text (or the model) changed.

Name lookup: place names are resolved with the full-text index `area_name_lookup` (names +
aliases, Lucene, typo-tolerant), not with vectors: embeddings are poor at exact name matching.
Boroughs and numbered precincts / council districts are matched by pattern (lookup.py).

    python -m nyc_crime_rag.knowledge.build --verify-examples   # run every example, no writes
    python -m nyc_crime_rag.knowledge.build --dry-run           # build all docs, no API/writes
    python -m nyc_crime_rag.knowledge.build                     # full build

Env: NEO4J_URI (default bolt://neo4j:7687), NEO4J_USER, NEO4J_PASSWORD,
EMBEDDINGS_URL (default http://embeddings:80).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import time
from pathlib import Path

import httpx
import yaml
from neo4j import GraphDatabase, RoutingControl

log = logging.getLogger("knowledge.build")

HERE = Path(__file__).parent
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"  # must match the server's --revision
EMBED_DIMS = 768
EMBED_BATCH = 32  # the server's --max-client-batch-size
# bge v1.5's retrieval instruction, prepended to user questions only (never to documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
NAME_INDEX = "area_name_lookup"

# label -> vector index name
INDEXES = {
    "ExampleQuery": "example_query_embedding",
    "GlossaryEntry": "glossary_entry_embedding",
    "AreaProfile": "area_profile_embedding",
}
AREA_TYPES = {  # label -> (area_type key, crime relationship, human noun)
    "Neighborhood": ("neighborhood", "IN_NEIGHBORHOOD", "neighborhood"),
    "Precinct": ("precinct", "IN_PRECINCT", "NYPD precinct"),
    "CouncilDistrict": ("council_district", "IN_COUNCIL_DISTRICT", "council district"),
}
OVERLAP_MIN_SHARE = 0.10  # list an overlapping area if >=10% of this area's crimes fall in it


def _hash(text: str) -> str:
    return hashlib.sha256(f"{EMBED_MODEL}@{EMBED_REVISION}\n{text}".encode()).hexdigest()


def embeddings_url() -> str:
    return os.environ.get("EMBEDDINGS_URL", "http://embeddings:80").rstrip("/")


def driver_from_env():
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://neo4j:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]),
    )


def read(driver, query: str, **params) -> list[dict]:
    records, _, _ = driver.execute_query(
        query, params, routing_=RoutingControl.READ, database_="neo4j"
    )
    return [r.data() for r in records]


# ── examples ─────────────────────────────────────────────────────────────────────────────


def load_examples() -> list[dict]:
    examples = yaml.safe_load((HERE / "examples.yaml").read_text())
    ids = [e["id"] for e in examples]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate example ids: {sorted(dupes)}")
    return examples


def verify_examples(driver, examples: list[dict]) -> bool:
    """Run every example in a READ transaction (like the agent will). All must succeed."""
    ok = True
    for e in examples:
        t0 = time.time()
        try:
            rows = read(driver, e["cypher"])
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            log.error("example %-34s FAILED: %s", e["id"], str(exc)[:200])
            ok = False
            continue
        ms = (time.time() - t0) * 1000
        if not rows and not e.get("allow_empty"):
            log.error("example %-34s returned no rows", e["id"])
            ok = False
            continue
        log.info("example %-34s %4d rows %6.0f ms  first=%s", e["id"], len(rows), ms,
                 str(rows[0])[:110] if rows else None)
    return ok


def example_docs(examples: list[dict]) -> list[dict]:
    return [
        {
            "label": "ExampleQuery",
            "id": e["id"],
            # Retrieval is by question similarity, so only the question is embedded.
            "text": e["question"],
            "props": {
                "question": e["question"],
                "cypher": e["cypher"].strip(),
                "notes": (e.get("notes") or "").strip() or None,
            },
        }
        for e in examples
    ]


# ── glossary ─────────────────────────────────────────────────────────────────────────────


def graph_facts(driver) -> dict:
    latest = read(driver, "MATCH (d:Date) RETURN min(d.date) AS first, max(d.date) AS latest")[0]
    cats = read(
        driver,
        "MATCH (t:CrimeType)-[:IN_CATEGORY]->(c:CrimeCategory) "
        "WITH c.name AS category, collect(t.name) AS types ORDER BY category "
        "RETURN category, types",
    )
    latest_date = latest["latest"].to_native()
    return {
        "window_start": str(latest["first"].to_native()),
        "latest_date": str(latest_date),
        "latest_full_year": latest_date.year - 1,
        "categories": "; ".join(f"{c['category']} ({', '.join(sorted(c['types']))})" for c in cats),
    }


def glossary_docs(facts: dict) -> list[dict]:
    entries = yaml.safe_load((HERE / "glossary.yaml").read_text())
    docs = []
    for g in entries:
        text = g["text"].format(**facts)
        docs.append(
            {
                "label": "GlossaryEntry",
                "id": g["id"],
                "text": f"{g['title']}. {text}",
                "props": {"title": g["title"]},
            }
        )
    return docs


# ── area profiles ────────────────────────────────────────────────────────────────────────


def _aliases_by_area(area_names: set[str]) -> dict[str, list[str]]:
    aliases = yaml.safe_load((HERE / "aliases.yaml").read_text())
    out: dict[str, list[str]] = {}
    for alias, areas in aliases.items():
        for area in areas:
            if area not in area_names:
                raise ValueError(f"aliases.yaml: {alias!r} -> unknown neighborhood {area!r}")
            note = alias if len(areas) == 1 else f"{alias} (partly)"
            out.setdefault(area, []).append(note)
    return out


def area_profile_docs(driver, facts: dict) -> list[dict]:
    year = facts["latest_full_year"]
    docs = []
    for label, (area_type, rel, noun) in AREA_TYPES.items():
        areas = read(
            driver,
            f"MATCH (a:{label}) RETURN a.id AS id, a.name AS name, a.borough AS borough, "
            "a.nta_type AS nta_type ORDER BY id",
        )
        neighbours = {
            r["id"]: r["names"]
            for r in read(
                driver,
                f"MATCH (a:{label})-[:ADJACENT_TO]-(n:{label}) "
                "RETURN a.id AS id, collect(n.name) AS names",
            )
        }
        totals = read(
            driver,
            f"MATCH (a:{label})<-[:{rel}]-(c:Crime) WHERE c.year = $year "
            "RETURN a.id AS id, count(c) AS crimes, "
            "round(100.0 * count(CASE WHEN c.law_category = 'Felony' THEN 1 END) / count(c), 1)"
            " AS felony_pct ORDER BY crimes DESC",
            year=year,
        )
        rank = {r["id"]: (i + 1, r) for i, r in enumerate(totals)}
        top_types = {
            r["id"]: r["types"]
            for r in read(
                driver,
                f"MATCH (a:{label})<-[:{rel}]-(c:Crime)-[:OF_TYPE]->(t:CrimeType) "
                "WHERE c.year = $year "
                "WITH a.id AS id, t.name AS type, count(c) AS n ORDER BY n DESC "
                "RETURN id, collect(type)[0..3] AS types",
                year=year,
            )
        }
        # Overlap with the other two area kinds, measured by where this area's crimes fall.
        overlaps: dict[int | str, list[str]] = {}
        for other_label, (_, other_rel, other_noun) in AREA_TYPES.items():
            if other_label == label:
                continue
            for r in read(
                driver,
                f"MATCH (a:{label})<-[:{rel}]-(c:Crime)-[:{other_rel}]->(o:{other_label}) "
                "WHERE c.year = $year "
                "WITH a.id AS id, o.name AS other, count(c) AS n "
                "WITH id, collect({other: other, n: n}) AS rows, sum(n) AS total "
                "RETURN id, [r IN rows WHERE 1.0 * r.n / total >= $min_share | r.other] AS names",
                year=year,
                min_share=OVERLAP_MIN_SHARE,
            ):
                if r["names"]:
                    overlaps.setdefault(r["id"], []).append(
                        f"{other_noun}s: {', '.join(sorted(r['names']))}"
                    )
        aliases = (
            _aliases_by_area({a["name"] for a in areas}) if label == "Neighborhood" else {}
        )

        for a in areas:
            where = f"{a['borough']}, New York City" if a.get("borough") else "New York City"
            parts = [f"{a['name']} is {noun} {a['id']} in {where}."]
            if label == "Neighborhood" and a.get("nta_type") not in (None, "residential"):
                parts.append(f"It is a non-residential area ({a['nta_type']}), so its crime "
                             "counts mostly involve visitors and workers.")
            if aliases.get(a["name"]):
                parts.append(
                    "Neighbourhoods and places inside it: " + ", ".join(aliases[a["name"]]) + "."
                )
            if neighbours.get(a["id"]):
                parts.append(
                    f"Neighbouring {noun}s: " + ", ".join(sorted(neighbours[a["id"]])) + "."
                )
            if overlaps.get(a["id"]):
                parts.append("Overlaps with " + "; ".join(overlaps[a["id"]]) + ".")
            if a["id"] in rank:
                pos, r = rank[a["id"]]
                parts.append(
                    f"In {year} it had {r['crimes']:,} reported crimes (rank {pos} of "
                    f"{len(areas)}, 1 = most); {r['felony_pct']}% were felonies."
                )
            if top_types.get(a["id"]):
                parts.append(f"Most common crime types in {year}: {', '.join(top_types[a['id']])}.")
            parts.append(f"Profile built from data through {facts['latest_date']}.")
            docs.append(
                {
                    "label": "AreaProfile",
                    "id": f"{area_type}:{a['id']}",
                    "text": " ".join(parts),
                    "props": {"area_type": area_type, "area_id": a["id"], "name": a["name"]},
                    "describes": (label, a["id"]),
                }
            )
    return docs


# ── embedding + write ────────────────────────────────────────────────────────────────────


def check_embedding_server(client: httpx.Client) -> None:
    """Refuse to embed with anything but the pinned model revision."""
    info = client.get(f"{embeddings_url()}/info").raise_for_status().json()
    if (info.get("model_id"), info.get("model_sha")) != (EMBED_MODEL, EMBED_REVISION):
        raise RuntimeError(
            f"embedding server serves {info.get('model_id')}@{info.get('model_sha')}, "
            f"expected {EMBED_MODEL}@{EMBED_REVISION}"
        )


def embed(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    with httpx.Client(timeout=120) as client:
        check_embedding_server(client)
        for i in range(0, len(texts), EMBED_BATCH):
            resp = client.post(
                f"{embeddings_url()}/embed",
                json={"inputs": texts[i : i + EMBED_BATCH], "normalize": True},
            )
            resp.raise_for_status()
            vectors.extend(resp.json())
    if len(vectors) != len(texts) or any(len(v) != EMBED_DIMS for v in vectors):
        raise ValueError(f"expected {len(texts)} x {EMBED_DIMS}-dim embeddings")
    return vectors


def write_docs(driver, docs: list[dict], aliases: dict[str, list[str]]) -> None:
    # Reuse stored embeddings whose text is unchanged.
    existing = {
        (r["label"], r["id"]): (r["text_hash"], r["embedding"])
        for r in read(
            driver,
            "MATCH (d) WHERE d:ExampleQuery OR d:GlossaryEntry OR d:AreaProfile "
            "RETURN labels(d)[0] AS label, d.id AS id, d.text_hash AS text_hash, "
            "d.embedding AS embedding",
        )
    }
    todo = []
    for d in docs:
        d["text_hash"] = _hash(d["text"])
        prev = existing.get((d["label"], d["id"]))
        if prev and prev[0] == d["text_hash"] and prev[1]:
            d["embedding"] = prev[1]
        else:
            todo.append(d)
    log.info("embedding %d of %d documents (%d unchanged)", len(todo), len(docs),
             len(docs) - len(todo))
    if todo:
        for d, v in zip(todo, embed([d["text"] for d in todo]), strict=True):
            d["embedding"] = v

    with driver.session(database="neo4j") as s:
        for label, index in INDEXES.items():
            s.run(
                f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
            ).consume()
            s.run(
                f"CREATE VECTOR INDEX {index} IF NOT EXISTS FOR (n:{label}) ON (n.embedding) "
                "OPTIONS {indexConfig: {`vector.dimensions`: $dims, "
                "`vector.similarity_function`: 'cosine'}}",
                dims=EMBED_DIMS,
            ).consume()
        for label in INDEXES:
            rows = [
                {"id": d["id"], "text": d["text"], "text_hash": d["text_hash"],
                 "embedding": d["embedding"], "props": d["props"]}
                for d in docs if d["label"] == label
            ]
            # Replace the whole set for this label: removes entries deleted from the YAML.
            s.run(
                f"MATCH (n:{label}) WHERE NOT n.id IN $ids DETACH DELETE n",
                ids=[r["id"] for r in rows],
            ).consume()
            s.run(
                f"""
                UNWIND $rows AS r
                MERGE (n:{label} {{id: r.id}})
                SET n += r.props, n.text = r.text, n.text_hash = r.text_hash
                WITH n, r
                CALL db.create.setNodeVectorProperty(n, 'embedding', r.embedding)
                """,
                rows=rows,
            ).consume()
        s.run("MATCH (p:AreaProfile)-[r:DESCRIBES]->() DELETE r").consume()
        for label in AREA_TYPES:
            s.run(
                f"""
                UNWIND $rows AS r
                MATCH (p:AreaProfile {{id: r.id}}), (a:{label} {{id: r.area_id}})
                CREATE (p)-[:DESCRIBES]->(a)
                """,
                rows=[{"id": d["id"], "area_id": d["describes"][1]}
                      for d in docs if d.get("describes", (None,))[0] == label],
            ).consume()
        # Name lookup: aliases on the neighborhoods + one full-text index over all area names.
        s.run("MATCH (a:Neighborhood) SET a.aliases = []").consume()
        s.run(
            "UNWIND $rows AS r MATCH (a:Neighborhood {name: r.name}) SET a.aliases = r.aliases",
            rows=[{"name": k, "aliases": v} for k, v in aliases.items()],
        ).consume()
        s.run(
            f"CREATE FULLTEXT INDEX {NAME_INDEX} IF NOT EXISTS "
            "FOR (n:Neighborhood|Precinct|CouncilDistrict) ON EACH [n.name, n.aliases]"
        ).consume()
        s.run("CALL db.awaitIndexes(300)").consume()
    counts = read(
        driver,
        "MATCH (d) WHERE d:ExampleQuery OR d:GlossaryEntry OR d:AreaProfile "
        "RETURN labels(d)[0] AS label, count(*) AS n, "
        "count(CASE WHEN d.embedding IS NOT NULL THEN 1 END) AS embedded",
    )
    log.info("written: %s", counts)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verify-examples", action="store_true",
                   help="only run every example query; no writes")
    p.add_argument("--dry-run", action="store_true",
                   help="build every document and print samples; no embedding, no writes")
    args = p.parse_args()

    driver = driver_from_env()
    try:
        examples = load_examples()
        if not verify_examples(driver, examples):
            raise SystemExit("example verification failed")
        if args.verify_examples:
            return
        facts = graph_facts(driver)
        docs = example_docs(examples) + glossary_docs(facts) + area_profile_docs(driver, facts)
        by_label = {lbl: sum(d["label"] == lbl for d in docs) for lbl in INDEXES}
        log.info("built %d documents %s from data through %s", len(docs), by_label,
                 facts["latest_date"])
        if args.dry_run:
            for d in docs:
                if d["id"] in ("data_lag", "crime_categories", "neighborhood:MN0502",
                               "neighborhood:BK0101", "precinct:75", "council_district:33"):
                    log.info("sample %s: %s", d["id"], d["text"])
            return
        raw = yaml.safe_load((HERE / "aliases.yaml").read_text())
        by_area: dict[str, list[str]] = {}
        for alias, areas in raw.items():
            for area in areas:
                by_area.setdefault(area, []).append(alias)
        write_docs(driver, docs, by_area)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
