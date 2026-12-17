"""Offline unit tests: query guards, chart assembly, prompt templates, lookup query building."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from nyc_crime_rag import agent, prompts
from nyc_crime_rag.charts import build_chart
from nyc_crime_rag.knowledge.lookup import direct_reference, lucene_query, rank
from nyc_crime_rag.tools.forecast import studio_crime_type
from nyc_crime_rag.tools.guards import InvalidQuery, check_cypher, check_sql, clean_sql

CTX = {"today": "2026-12-08", "data_through": "2026-11-27", "data_through_year": 2026,
       "latest_full_year": 2025, "window_start": "2021-01-01", "graph_ok": True}


# ── Cypher guard ──
@pytest.mark.parametrize("q", [
    "MATCH (c:Crime) CREATE (x:Hack) RETURN c",
    "MATCH (c:Crime) SET c.arrest = true RETURN c",
    "MATCH (c:Crime) DETACH DELETE c RETURN 1",
    "CALL dbms.components() YIELD name RETURN name",
    "CALL apoc.load.json('http://x') YIELD value RETURN value",
    "LOAD CSV FROM 'file:///x' AS r RETURN r",
    "MATCH (c) RETURN c; MATCH (d) DELETE d",
    "MATCH (c:Crime) WITH c CALL { WITH c DELETE c } IN TRANSACTIONS RETURN 1",
    "MATCH (c:Crime)",  # no RETURN
    # Neo4j 5 scoped subqueries are checked inside like any other query
    "MATCH (c:Crime) CALL (c) { DETACH DELETE c } RETURN 1",
    "WITH 1 AS x CALL (x) { CALL dbms.listConfig() YIELD name RETURN name } RETURN name",
])
def test_cypher_guard_rejects(q):
    with pytest.raises(InvalidQuery):
        check_cypher(q, 1000)


def test_cypher_guard_allows_and_limits():
    q = check_cypher("```cypher\nMATCH (c:Crime) WHERE c.description = 'Create Set' RETURN count(c) AS n;\n```", 1000)
    assert q.endswith("LIMIT 1000") and "```" not in q
    q2 = check_cypher("CALL db.index.vector.queryNodes('x', 3, $v) YIELD node RETURN node.id LIMIT 3", 1000)
    assert q2.count("LIMIT") == 1
    assert check_cypher("MATCH (c:Crime) CALL { WITH c RETURN c.year AS y } RETURN y LIMIT 5", 10)
    scoped = "WITH date('2026-01-01') AS d CALL (d) { MATCH (c:Crime) WHERE c.date >= d RETURN count(c) AS n } RETURN n"
    assert check_cypher(scoped, 10).endswith("LIMIT 10")


# ── SQL guard ──
@pytest.mark.parametrize("q", [
    "DELETE FROM crime_incidents", "UPDATE x SET a = 1", "DROP TABLE x",
    "SELECT 1; SELECT 2", "CREATE TABLE x (a int)", "SELECT * INTO newtab FROM crime_incidents",
    "COPY crime_incidents TO '/tmp/x'",
])
def test_sql_guard_rejects(q):
    with pytest.raises(InvalidQuery):
        check_sql(q)


def test_sql_guard_allows():
    assert check_sql('WITH t AS (SELECT "YEAR" FROM "crime_incidents") SELECT count(*) FROM t;')
    assert clean_sql("```sql\nSELECT 1\n```") == "SELECT 1"
    assert clean_sql("INVALID_REQUEST") is None


# ── charts ──
ROWS = [{"month": m, "thefts": 100 + m} for m in range(1, 13)]


def test_chart_built_from_real_columns():
    spec = build_chart({"mark": "line", "x": "month", "y": "thefts", "title": "t"}, ["month", "thefts"], ROWS)
    assert spec["data"]["values"] == ROWS and spec["encoding"]["x"]["type"] == "ordinal"


@pytest.mark.parametrize("enc", [
    {"mark": "line", "x": "month", "y": "invented"},  # unknown column
    {"mark": "pie", "x": "month", "y": "thefts"},  # unknown mark
    None,
])
def test_chart_dropped_when_invalid(enc):
    assert build_chart(enc, ["month", "thefts"], ROWS) is None


def test_no_chart_for_single_value():
    assert build_chart({"mark": "bar", "x": "a", "y": "n"}, ["a", "n"], [{"a": "x", "n": 1}]) is None


# ── prompts render (double-escaped braces) ──
def test_prompts_render():
    plan = prompts.PLAN_SYSTEM.format(**CTX)
    assert "2026-11-27" in plan and "{" not in plan.replace("{}", "")
    schema = prompts.GRAPH_SCHEMA.format(**CTX)
    assert "(:Crime {id, datetime" in schema and "2021-01-01" in schema
    assert "(:Neighborhood {id 'BK0101'" in schema and "Staten Island" in schema
    cy = prompts.CYPHER_SYSTEM.format(schema=schema)
    assert "(:Precinct {id: 75})" in cy and "{{" not in cy
    ans = prompts.ANSWER_SYSTEM.format(data_through="2026-11-27", data_year="2026",
                                       wants_chart="auto")
    meta = ans.split(prompts.META_MARKER + " followed by ONE line of JSON (no other text):\n")[1]
    assert meta.startswith('{"claims": [<claim>, ...], "chart": null or {"mark"')
    assert "{{" not in ans and '"query_id": "summary"' in ans
    assert prompts.SQL_SYSTEM_PROMPT.startswith("You are a PostgreSQL expert.")


# ── lookup / forecast helpers ──
@pytest.mark.parametrize("text,label,params", [
    ("75th precinct", "Precinct", {"id": 75}),
    ("the 1st Precinct", "Precinct", {"id": 1}),
    ("precinct #114", "Precinct", {"id": 114}),
    ("pct 40", "Precinct", {"id": 40}),
    ("Council District 33", "CouncilDistrict", {"id": 33}),
    ("district 3", "CouncilDistrict", {"id": 3}),
    ("bk0101", "Neighborhood", {"id": "BK0101"}),
    ("The Bronx", "Borough", {"name": "Bronx"}),
    ("Kings County", "Borough", {"name": "Brooklyn"}),
    ("staten  island", "Borough", {"name": "Staten Island"}),
])
def test_direct_references(text, label, params):
    got = direct_reference(text)
    assert got is not None and got[0] == label and got[2] == params


def test_lookup_helpers():
    assert lucene_query("willamsburg") == '"willamsburg"^4 OR (willamsburg~1)'
    assert direct_reference("Greenpoint") is None
    assert direct_reference("Brooklyn Heights") is None  # a neighborhood, not the borough
    # "Midtown South" matches a precinct name exactly and a neighborhood partly: the
    # neighborhood is preferred unless it is a weak hit.
    rows = [{"label": "Precinct", "id": 14, "name": "Midtown South Precinct", "score": 8.9},
            {"label": "Neighborhood", "id": "MN0501",
             "name": "Midtown South-Flatiron-Union Square", "score": 5.1}]
    res = rank(rows)
    assert res["primary"]["profile_id"] == "neighborhood:MN0501"
    assert [c["label"] for c in res["candidates"]] == ["Precinct", "Neighborhood"]
    weak = [rows[0], {**rows[1], "score": 1.0}]
    assert rank(weak)["primary"]["profile_id"] == "precinct:14"
    assert studio_crime_type("Motor Vehicle Theft") == "Motor Vehicle Theft"
    assert studio_crime_type("Violent") == "violent_count"


def test_forecast_scope():
    from nyc_crime_rag.tools.forecast import _scope
    assert _scope(None, "x") == ("neighborhood", "", {})
    assert _scope({"area_type": "precinct", "id": 75}, "x") == (
        "precinct", "AND x = %(aid)s", {"aid": "75"})
    assert _scope({"area_type": "borough", "id": "Staten Island"}, "x") == (
        "neighborhood", "AND x LIKE %(prefix)s", {"prefix": "SI%"})


def test_knowledge_files_are_consistent():
    """Examples have unique ids, aliases point at NTA names, the testset's ids are well formed."""
    import json
    from pathlib import Path

    import yaml

    from nyc_crime_rag.knowledge.build import load_examples

    here = Path(prompts.__file__).parent.parent / "knowledge"
    examples = load_examples()
    assert len(examples) >= 25
    for e in examples:
        assert "Ward" not in e["cypher"] and "CommunityArea" not in e["cypher"]
    aliases = yaml.safe_load((here / "aliases.yaml").read_text())
    assert all(isinstance(v, list) and v for v in aliases.values())
    glossary_ids = {g["id"] for g in yaml.safe_load((here / "glossary.yaml").read_text())}
    example_ids = {e["id"] for e in examples}
    for case in json.loads((here / "retrieval_testset.json").read_text()):
        if case["label"] == "GlossaryEntry":
            assert set(case["expect"]) <= glossary_ids, case
        elif case["label"] == "ExampleQuery":
            assert set(case["expect"]) <= example_ids, case
        else:
            assert all(e.split(":")[0] in {"neighborhood", "precinct", "council_district",
                                           "borough"} for e in case["expect"]), case


@pytest.mark.asyncio
async def test_postgres_is_the_default_route_and_graph_only_for_relationships():
    from nyc_crime_rag import agent

    plan = {"intent": "data", "places": [], "about_arrests": True, "time_start": "2024-01-01",
            "standalone_question": "Arrests in 2024"}
    out = await agent.route_node({"plan": plan, "context": CTX})
    assert out["route"] == "compiled"
    out = await agent.route_node({"plan": {**plan, "about_arrests": False}, "context": CTX})
    assert out["route"] == "compiled"  # PostgreSQL by default, not the graph
    for flag in ("about_people", "other_dataset"):
        out = await agent.route_node({"plan": {**plan, "about_arrests": False, flag: True},
                                      "context": CTX})
        assert out["route"] == "compiled", flag
    rel = {**plan, "about_arrests": False, "requires_graph_relationships": True}
    assert (await agent.route_node({"plan": rel, "context": CTX}))["route"] == "graph"
    # Graph unavailable: relationships fall back to PostgreSQL rather than failing.
    down = {**CTX, "graph_ok": False}
    assert (await agent.route_node({"plan": rel, "context": down}))["route"] == "compiled"


# ── exact summary (the LLM once summed a 12-month series to 735 instead of 638) ──
def test_summary_is_exact():
    from nyc_crime_rag.agent import summarize
    counts = [45, 39, 38, 59, 66, 73, 62, 59, 48, 54, 56, 39]
    rows = [{"month": i + 1, "homicides": n} for i, n in enumerate(counts)]
    s = summarize(["month", "homicides"], rows)
    assert s["homicides"]["total"] == 638 and s["homicides"]["max"] == 73
    assert s["homicides"]["max_at"] == 6 and s["homicides"]["min_at"] == 3
    gappy = [r for r in rows if r["month"] != 9]
    assert summarize(["month", "homicides"], gappy)["missing_months"] == [9]
    named = [{"area": "Greenpoint", "n": 353}, {"area": "Williamsburg", "n": 229}]
    assert summarize(["area", "n"], named)["n"]["max_at"] == "Greenpoint"


def test_summary_does_not_treat_a_missing_month_as_zero():
    """Previously a missing month was counted as 0 and dragged the average down."""
    from nyc_crime_rag.agent import summarize
    rows = [{"month": m, "homicides": 4} for m in range(1, 13) if m != 9]  # 11 rows, total 44
    s = summarize(["month", "homicides"], rows)
    assert s["homicides"]["average"] == 4.0 and s["homicides"]["min"] == 4
    assert s["missing_months"] == [9] and "not the same as zero" in s["missing_months_note"]


def test_month_axis_names_and_safe_types():
    spec = build_chart({"mark": "line", "x": "month", "y": "thefts"}, ["month", "thefts"], ROWS)
    assert spec["encoding"]["x"]["axis"]["labelAngle"] == 0 and "Jan" in spec["encoding"]["x"]["axis"]["labelExpr"]
    # month given as temporal must not crash
    assert build_chart({"mark": "line", "x": "month", "y": "thefts", "x_type": "temporal"},
                       ["month", "thefts"], ROWS) is not None


def test_named_bars_are_ranked_even_when_called_ordinal():
    rows = [{"neighborhood": "Belmont", "n": 3}, {"neighborhood": "Jamaica", "n": 9}]
    spec = build_chart({"mark": "bar", "x": "neighborhood", "y": "n", "x_type": "ordinal"},
                       ["neighborhood", "n"], rows)
    assert spec["encoding"]["x"]["sort"] == "-y"
    months = [{"month": 1, "n": 3}, {"month": 2, "n": 9}]
    spec = build_chart({"mark": "bar", "x": "month", "y": "n"}, ["month", "n"], months)
    assert "sort" not in spec["encoding"]["x"]


def test_cypher_patterns_must_follow_the_graph():
    wrong = ("MATCH (c:Crime)-[:IN_NEIGHBORHOOD]->(n:Neighborhood {name: 'X'})"
             "-[:OF_TYPE]->(t:CrimeType) RETURN count(c)")
    with pytest.raises(InvalidQuery, match="OF_TYPE goes from Crime"):
        check_cypher(wrong, 100)
    # The same question written correctly, a reversed arrow and an area's borough all pass.
    for ok in (
        ("MATCH (c:Crime)-[:IN_NEIGHBORHOOD]->(n:Neighborhood {name: 'X'}), "
         "(c)-[:OF_TYPE]->(t:CrimeType) RETURN count(c)"),
        "MATCH (t:CrimeType)<-[:OF_TYPE]-(c:Crime) RETURN count(c)",
        "MATCH (c:Crime)-[:IN_PRECINCT]->(p:Precinct)-[:IN_BOROUGH]->(:Borough) RETURN count(c)",
        "MATCH (a:Precinct)-[:ADJACENT_TO]-(b) RETURN a, b",
    ):
        check_cypher(ok, 100)


def test_every_example_query_passes_the_guards():
    import yaml

    path = Path(__file__).parents[1] / "src/nyc_crime_rag/knowledge/examples.yaml"
    for example in yaml.safe_load(path.read_text()):
        check_cypher(example["cypher"], 100)


@pytest.mark.asyncio
async def test_a_graph_timeout_falls_back_to_sql(monkeypatch):
    from types import SimpleNamespace

    from nyc_crime_rag import agent
    from nyc_crime_rag.tools.neo4j_mcp import CypherError

    calls = {"queries": 0}

    async def no_retrieval(*args, **kwargs):
        return {"examples": [], "glossary": []}

    async def fake_llm(model, messages):
        return SimpleNamespace(content="MATCH (c:Crime) RETURN count(c) AS n")

    async def slow_graph(query, params=None):
        calls["queries"] += 1
        raise CypherError("The transaction has been terminated: transaction timeout")

    monkeypatch.setattr(agent, "emit", lambda *a: None)
    monkeypatch.setattr(agent, "settings",
                        lambda: SimpleNamespace(max_query_attempts=3, max_result_rows=1000))
    monkeypatch.setattr(agent, "_retrieve", no_retrieval)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: None)
    monkeypatch.setattr(agent.llm, "invoke", fake_llm)
    monkeypatch.setattr(agent, "read_cypher", slow_graph)
    state = {
        "plan": {"standalone_question": "Safest neighborhoods per resident in 2024?"},
        "context": {"today": "2026-12-14", "data_through": "2026-09-30",
                    "data_through_year": 2026, "latest_full_year": 2025,
                    "window_start": "2022-01-01", "graph_ok": True},
        "places": [], "unresolved_places": [], "turns": [],
    }
    result = await agent.graph_analyst(state)
    assert result["fallback"] is True
    assert calls["queries"] == 1  # no point retrying a query that ran out of time


@pytest.mark.parametrize("text,hit", [
    ("How many shooting incidents were there in NYC in 2024?", True),
    ("How many people were shot in the Bronx in 2023?", True),
    ("Shootings by borough", True),
    ("gunshot victims in Harlem", True),
    ("How many weapons possession complaints in 2024?", False),
    ("Take a screenshot of robberies", False),
])
def test_shooting_questions_are_recognised(text, hit):
    assert bool(agent._SHOOTING.search(text)) is hit


def test_planner_shooting_miss_is_corrected(monkeypatch):
    """A planner that reads "shooting incidents" as a crime type (gpt-oss-20b did: it counted
    9,164 Dangerous Weapons complaints) is overruled: the question goes to the shootings table."""
    import asyncio

    async def fake_ctx():
        return {"today": "2026-12-14", "data_through": "2026-09-30", "data_through_year": 2026,
                "latest_full_year": 2025, "window_start": "2022-01-01"}

    async def fake_invoke(model, messages):
        return agent.Plan(standalone_question="How many shooting incidents were there in 2024?",
                          intent="data", crime_types=["Dangerous Weapons"])

    monkeypatch.setattr(agent, "emit", lambda *a: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(history_turns=4))
    monkeypatch.setattr(agent, "data_context", fake_ctx)
    monkeypatch.setattr(agent.llm, "invoke", fake_invoke)
    monkeypatch.setattr(agent.prompts, "PLAN_SYSTEM", "")
    out = asyncio.run(agent.plan_node({"message": "How many shooting incidents in 2024?"}))
    assert out["plan"]["other_dataset"] is True


@pytest.mark.parametrize("text,no_chart", [
    ("robberies by year, no chart please", True),
    ("give me the numbers without a chart", True),
    ("don't show a graph", True),
    ("best time to go to one trade center on december 15, 2026", False),
    ("chart robberies by month", False),
])
def test_no_chart_only_when_asked(text, no_chart):
    assert bool(agent._NO_CHART.search(text)) is no_chart
