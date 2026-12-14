"""Build/sync the Neo4j crime graph the chat assistant's graph agent queries.

Window: complaints from Jan 1 of (current New York year - GRAPH_WINDOW_YEARS) onward, i.e. the
last five full years plus the current year to date. Older questions go to SQL (Postgres holds
2006 onward). The chat service's config.WINDOW_YEARS reads the same variable.

    (:Crime {id, datetime, date, year, month (1-12), hour (0-23), day_of_week ('Monday'..),
             law_category ('Felony'|'Misdemeanor'|'Violation'), completed (bool),
             description, premises, location_of_occurrence, jurisdiction, latitude, longitude})
    (Crime)-[:OF_TYPE]->(:CrimeType {name})-[:IN_CATEGORY]->(:CrimeCategory {name})
    (Crime)-[:ON_DATE]->(:Date {date, year, month, day_of_week, is_weekend})
    (Crime)-[:IN_NEIGHBORHOOD]->(:Neighborhood {id 'BK0101', name, borough, nta_type, population})
    (Crime)-[:IN_COUNCIL_DISTRICT]->(:CouncilDistrict {id 1-51, name, borough, population})
    (Crime)-[:IN_PRECINCT]->(:Precinct {id, name, borough, population})
    (Neighborhood|CouncilDistrict|Precinct)-[:IN_BOROUGH]->(:Borough {name})
    (Neighborhood|CouncilDistrict|Precinct)-[:ADJACENT_TO]-(same label)   shared border

Sync, not rebuild: every complaint in the window is upserted (MERGE on id) and stamped with
this run's id; complaints not stamped (left the window, or removed by NYPD in a republish) are
deleted at the end. Re-running is safe; an interrupted run leaves the previous graph plus
some refreshed nodes, never a half-empty one.

    python -m nyc_crime_scripts.graph.neo4j_crime_graph
"""

from __future__ import annotations

import logging
import uuid
from datetime import date, datetime
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

NY_TZ = ZoneInfo("America/New_York")
BATCH = 10_000
AREA_LABELS = {  # area type -> (node label, Crime relationship, Postgres column)
    "neighborhood": ("Neighborhood", "IN_NEIGHBORHOOD", "NTA_CODE"),
    "council_district": ("CouncilDistrict", "IN_COUNCIL_DISTRICT", "COUNCIL_DISTRICT"),
    "precinct": ("Precinct", "IN_PRECINCT", "PRECINCT"),
}

CONSTRAINTS = [
    "CREATE CONSTRAINT crime_id IF NOT EXISTS FOR (n:Crime) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT crime_type_name IF NOT EXISTS FOR (n:CrimeType) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT crime_category_name IF NOT EXISTS "
    "FOR (n:CrimeCategory) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT date_date IF NOT EXISTS FOR (n:Date) REQUIRE n.date IS UNIQUE",
    "CREATE CONSTRAINT neighborhood_id IF NOT EXISTS FOR (n:Neighborhood) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT council_id IF NOT EXISTS FOR (n:CouncilDistrict) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT precinct_id IF NOT EXISTS FOR (n:Precinct) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT borough_name IF NOT EXISTS FOR (n:Borough) REQUIRE n.name IS UNIQUE",
    "CREATE INDEX crime_year IF NOT EXISTS FOR (n:Crime) ON (n.year)",
    "CREATE INDEX crime_date IF NOT EXISTS FOR (n:Crime) ON (n.date)",
    "CREATE INDEX crime_sync IF NOT EXISTS FOR (n:Crime) ON (n.sync_run)",
]

CRIME_QUERY = """
SELECT "CMPLNT_NUM" AS id,
       "INCIDENT_DATE" AS datetime,
       "INCIDENT_DATE"::date AS date,
       "YEAR" AS year,
       EXTRACT(MONTH FROM "INCIDENT_DATE")::int AS month,
       EXTRACT(HOUR FROM "INCIDENT_DATE")::int AS hour,
       to_char("INCIDENT_DATE", 'FMDay') AS day_of_week,
       "CRIME_TYPE_CLEAN" AS crime_type,
       "LAW_CATEGORY" AS law_category,
       "COMPLETED" AS completed,
       "DESCRIPTION" AS description,
       "PREMISES" AS premises,
       "LOCATION_OF_OCCURRENCE" AS location_of_occurrence,
       "JURISDICTION" AS jurisdiction,
       "LATITUDE" AS latitude,
       "LONGITUDE" AS longitude,
       "NTA_CODE" AS neighborhood,
       "COUNCIL_DISTRICT" AS council_district,
       "PRECINCT" AS precinct
FROM crime_incidents
WHERE "INCIDENT_DATE" >= %(start)s
"""

UPSERT_CRIMES = """
UNWIND $rows AS r
MERGE (c:Crime {id: r.id})
SET c.datetime = localdatetime(r.datetime), c.date = date(r.date), c.year = r.year,
    c.month = r.month, c.hour = r.hour, c.day_of_week = r.day_of_week,
    c.law_category = r.law_category, c.completed = r.completed,
    c.description = r.description, c.premises = r.premises,
    c.location_of_occurrence = r.location_of_occurrence, c.jurisdiction = r.jurisdiction,
    c.latitude = r.latitude, c.longitude = r.longitude, c.sync_run = $run
WITH c, r
OPTIONAL MATCH (c)-[old:OF_TYPE|ON_DATE|IN_NEIGHBORHOOD|IN_COUNCIL_DISTRICT|IN_PRECINCT]->()
DELETE old
WITH DISTINCT c, r
MATCH (t:CrimeType {name: r.crime_type})
MATCH (d:Date {date: date(r.date)})
CREATE (c)-[:OF_TYPE]->(t), (c)-[:ON_DATE]->(d)
WITH c, r
OPTIONAL MATCH (n:Neighborhood {id: r.neighborhood})
OPTIONAL MATCH (cd:CouncilDistrict {id: r.council_district})
OPTIONAL MATCH (p:Precinct {id: r.precinct})
FOREACH (_ IN CASE WHEN n IS NULL THEN [] ELSE [1] END | CREATE (c)-[:IN_NEIGHBORHOOD]->(n))
FOREACH (_ IN CASE WHEN cd IS NULL THEN [] ELSE [1] END | CREATE (c)-[:IN_COUNCIL_DISTRICT]->(cd))
FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END | CREATE (c)-[:IN_PRECINCT]->(p))
"""

DELETE_STALE = """
MATCH (c:Crime) WHERE c.sync_run IS NULL OR c.sync_run <> $run
CALL (c) { DETACH DELETE c } IN TRANSACTIONS OF 10000 ROWS
"""


def window_start(today: date | None = None, years: int = 5) -> date:
    today = today or datetime.now(NY_TZ).date()
    return date(today.year - years, 1, 1)


def crime_row(r: dict) -> dict:
    out = dict(r)
    out["datetime"] = r["datetime"].isoformat()
    out["date"] = r["date"].isoformat()
    return out


def sync_reference_nodes(session, collections: dict, start: date, end: date) -> None:
    from nyc_crime_scripts.boundaries import adjacency, area_rows
    from nyc_crime_scripts.taxonomy import CATEGORIES, OFFENSE_TYPES

    session.run("UNWIND $names AS name MERGE (:CrimeCategory {name: name})",
                names=list(CATEGORIES)).consume()
    session.run(
        "UNWIND $rows AS r MERGE (t:CrimeType {name: r.name}) WITH t, r "
        "MATCH (c:CrimeCategory {name: r.category}) MERGE (t)-[:IN_CATEGORY]->(c)",
        rows=[{"name": n, "category": c} for n, c in sorted(set(OFFENSE_TYPES.values()))],
    ).consume()
    session.run(
        "UNWIND range(0, duration.inDays(date($start), date($end)).days) AS i "
        "WITH date($start) + duration({days: i}) AS d "
        "MERGE (n:Date {date: d}) SET n.year = d.year, n.month = d.month, "
        "n.day_of_week = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday',"
        "'Sunday'][d.dayOfWeek - 1], n.is_weekend = d.dayOfWeek >= 6",
        start=start.isoformat(), end=end.isoformat(),
    ).consume()
    rows = area_rows(collections)
    for area_type, (label, _, _) in AREA_LABELS.items():
        numeric = area_type != "neighborhood"
        items = [{**r, "id": int(r["area_id"]) if numeric else r["area_id"]}
                 for r in rows[area_type]]
        session.run(
            f"UNWIND $rows AS r MERGE (a:{label} {{id: r.id}}) "
            "SET a.name = r.name, a.borough = r.borough, a.nta_type = r.nta_type, "
            "a.population = r.population "
            "WITH a, r WHERE r.borough IS NOT NULL "
            "MERGE (b:Borough {name: r.borough}) MERGE (a)-[:IN_BOROUGH]->(b)",
            rows=items,
        ).consume()
        pairs = [{"a": int(a) if numeric else a, "b": int(b) if numeric else b}
                 for a, b in adjacency(collections[area_type])]
        session.run(f"MATCH (:{label})-[r:ADJACENT_TO]-(:{label}) DELETE r").consume()
        session.run(
            f"UNWIND $pairs AS p MATCH (a:{label} {{id: p.a}}), (b:{label} {{id: p.b}}) "
            "MERGE (a)-[:ADJACENT_TO]->(b)",
            pairs=pairs,
        ).consume()
        log.info("%s: %d areas, %d adjacent pairs", label, len(items), len(pairs))


def sync(window_years: int | None = None) -> dict:
    import psycopg
    from neo4j import GraphDatabase
    from psycopg.rows import dict_row

    from nyc_crime_scripts.boundaries import load_boundaries
    from nyc_crime_scripts.config import settings

    s = settings()
    start = window_start(years=window_years or s.graph_window_years)
    run = uuid.uuid4().hex
    driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
    written = 0
    try:
        with driver.session(database="neo4j") as session:
            for stmt in CONSTRAINTS:
                session.run(stmt).consume()
            session.run("CALL db.awaitIndexes(300)").consume()
            with psycopg.connect(s.pg_conninfo(), row_factory=dict_row) as pg:
                latest = pg.execute('SELECT max("INCIDENT_DATE")::date AS d '
                                    "FROM crime_incidents").fetchone()["d"]
                sync_reference_nodes(session, load_boundaries(full=True), start, latest)
                with pg.cursor(name="graph_sync") as cur:  # server-side: streams the rows
                    cur.itersize = BATCH
                    cur.execute(CRIME_QUERY, {"start": start})
                    while rows := cur.fetchmany(BATCH):
                        session.execute_write(
                            lambda tx, rows=rows: tx.run(
                                UPSERT_CRIMES, rows=[crime_row(r) for r in rows], run=run
                            ).consume())
                        written += len(rows)
                        if written % 200_000 < BATCH:
                            log.info("  %d crimes synced", written)
            deleted = session.run(DELETE_STALE, run=run).consume().counters.nodes_deleted
    finally:
        driver.close()
    log.info("graph synced: %d crimes from %s through %s, %d stale removed", written, start,
             latest, deleted)
    return {"crimes": written, "deleted": deleted, "window_start": str(start),
            "data_through": str(latest)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(sync())
