"""Attempts to get a wider result past the scope check, and valid queries it must accept. Each
refused query really is wider (or other) than what was asked."""

import pytest

from nyc_crime_rag import scope

P14 = {("precinct", 14)}

REFUSED = {
    "bracketed join beside a good read": (
        ('SELECT count(*) FROM crime_incidents a, (crime_incidents b JOIN arrests c ON true) '
        'WHERE a."PRECINCT"=14'), P14, False),
    "a step named like the table it reads": (
        ('WITH crime_incidents AS (SELECT * FROM crime_incidents), t AS (SELECT count(*) AS n FROM '
        'arrests WHERE "PRECINCT"=14) SELECT t.n, count(*) FROM crime_incidents, t GROUP BY 1'), P14, False),
    'two statements': ('SELECT count(*) FROM crime_incidents WHERE "PRECINCT"=14; SELECT count(*) FROM crime_incidents', {('precinct', 14)}, False),
    'cross join lookup': ('SELECT count(*) FROM crime_incidents c CROSS JOIN precinct_names p WHERE p.precinct_id=14', {('precinct', 14)}, False),
    'comma join lookup': ('SELECT count(*) FROM crime_incidents c, precinct_names p WHERE p.precinct_id=14', {('precinct', 14)}, False),
    'self join one side': ('SELECT count(*) FROM crime_incidents a JOIN crime_incidents b ON a."LAW_CAT_CD"=b."LAW_CAT_CD" WHERE a."PRECINCT"=14', {('precinct', 14)}, False),
    'join on crime type': ('SELECT count(*) FROM crime_incidents c JOIN precinct_names p ON c."OFNS_DESC"=p.precinct_name WHERE p.precinct_id=14', {('precinct', 14)}, False),
    'constant label in cte': ('WITH t AS (SELECT 14 AS precinct, count(*) n FROM crime_incidents) SELECT n FROM t WHERE precinct=14', {('precinct', 14)}, False),
    'max label': ('WITH t AS (SELECT max("PRECINCT") AS precinct, count(*) n FROM crime_incidents) SELECT n FROM t WHERE precinct=14', {('precinct', 14)}, False),
    'window total': ('SELECT n FROM (SELECT "PRECINCT" AS precinct, count(*) OVER () AS n FROM crime_incidents) t WHERE precinct=14', {('precinct', 14)}, False),
    'two ctes one filtered': ('WITH a AS (SELECT "PRECINCT" AS precinct,count(*) n FROM crime_incidents GROUP BY 1), b AS (SELECT "PRECINCT" AS precinct,count(*) n FROM crime_incidents GROUP BY 1) SELECT sum(b.n) FROM a CROSS JOIN b WHERE a.precinct=14', {('precinct', 14)}, False),
    'paren join hides scan': ('SELECT count(*) FROM (crime_incidents c JOIN precinct_names p ON true) WHERE p.precinct_id=14', {('precinct', 14)}, False),
    'shadow cte': ('WITH crime_incidents AS (SELECT * FROM crime_incidents) SELECT count(*) FROM crime_incidents x WHERE x."LAW_CAT_CD"=\'FELONY\'', {('precinct', 14)}, False),
    'in union': ('SELECT count(*) FROM crime_incidents WHERE "PRECINCT" IN (SELECT precinct_id FROM precinct_names WHERE precinct_id=14 UNION SELECT 75)', {('precinct', 14)}, False),
    'like 1%': ('SELECT count(*) FROM crime_incidents c JOIN precinct_names p ON c."PRECINCT"=p.precinct_id WHERE p.precinct_name LIKE \'14%\'', {('precinct', 14)}, False),
    'like 1% b': ('SELECT count(*) FROM crime_incidents c JOIN precinct_names p ON c."PRECINCT"=p.precinct_id WHERE p.precinct_name LIKE \'1%\'', {('precinct', 1)}, False),
    'union branch': ('SELECT count(*) FROM crime_incidents WHERE "PRECINCT"=14 UNION ALL SELECT count(*) FROM crime_incidents', {('precinct', 14)}, False),
    'except': ('SELECT id FROM crime_incidents WHERE "PRECINCT"=14 UNION SELECT id FROM crime_incidents WHERE "PRECINCT"=75', {('precinct', 14)}, False),
    'left join on': ('SELECT count(*) FROM crime_incidents c LEFT JOIN precinct_names p ON c."PRECINCT"=p.precinct_id AND p.precinct_id=14', {('precinct', 14)}, False),
    'or': ('SELECT count(*) FROM crime_incidents WHERE "PRECINCT"=14 OR true', {('precinct', 14)}, False),
    'scalar': ('SELECT (SELECT count(*) FROM crime_incidents) FROM crime_incidents WHERE "PRECINCT"=14', {('precinct', 14)}, False),
    'case': ('SELECT count(*), CASE WHEN "PRECINCT"=14 THEN 1 END FROM crime_incidents GROUP BY 2', {('precinct', 14)}, False),
    'lateral': ('SELECT x.n FROM precinct_names p, LATERAL (SELECT count(*) n FROM crime_incidents c) x WHERE p.precinct_id=14', {('precinct', 14)}, False),
    'subway other table': ('SELECT count(*) FROM crime_incidents a CROSS JOIN crime_incidents b WHERE a."PREMISES"=\'TRANSIT - NYC SUBWAY\'', set(), True),
    'narrow for city': ('SELECT count(*) FROM crime_incidents WHERE "BORO_NM"=\'BROOKLYN\' OR "BOROUGH"=\'Brooklyn\'', set(), False),
    'unreadable for city': ('SELECT FROM WHERE (', set(), False),
    "borough not covered by its precinct": (
        'SELECT count(*) FROM crime_incidents WHERE "PRECINCT"=14 AND "BOROUGH"=\'Manhattan\'',
        {("precinct", 14), ("borough", "Manhattan")}, False),
    "outer join keeps every crime": (
        ('SELECT count(*) FROM precinct_names p JOIN council_district_names d ON p.precinct_id=14 '
        'FULL JOIN crime_incidents c ON c."PRECINCT"=p.precinct_id'), P14, False),
    "union column in another place": (
        ('SELECT sum(n) FROM (SELECT "PRECINCT" AS precinct, 1 AS n FROM crime_incidents UNION ALL '
        'SELECT 14, "PRECINCT" AS precinct FROM crime_incidents) t WHERE precinct=14'), P14, False),
    "council district is not inside one borough": (
        ('SELECT count(*) FROM crime_incidents WHERE "COUNCIL_DISTRICT" IN (SELECT council_district_id '
        "FROM council_district_names WHERE borough='Brooklyn')"), {("borough", "Brooklyn")}, False),
    "a city total without the unplaced records": (
        "SELECT count(*) FROM crime_incidents WHERE \"BOROUGH\" <> '(null)'", set(), False),
}

ACCEPTED = {
    'null clean': ('SELECT "BOROUGH", count(*) FROM crime_incidents WHERE "BOROUGH" <> \'(null)\' GROUP BY 1', set(), False),
    'null clean2': ('SELECT "PRECINCT",count(*) FROM crime_incidents WHERE "PRECINCT" IS NOT NULL AND "PRECINCT" > 0 GROUP BY 1', set(), False),
    'not in null': ('SELECT "BOROUGH", count(*) FROM crime_incidents WHERE "BOROUGH" NOT IN (\'(null)\',\'UNKNOWN\',\'\') GROUP BY 1', set(), False),
    'star cte': ('WITH c AS (SELECT * FROM crime_incidents) SELECT count(*) FROM c WHERE "PRECINCT"=14', {('precinct', 14)}, False),
    'borough by lookup': ('SELECT count(*) FROM crime_incidents WHERE "PRECINCT" IN (SELECT precinct_id FROM precinct_names WHERE borough=\'Brooklyn\')', {('borough', 'Brooklyn')}, False),
    'join lookup': ('SELECT count(*) FROM crime_incidents c JOIN precinct_names p ON c."PRECINCT"=p.precinct_id WHERE p.borough=\'Brooklyn\'', {('borough', 'Brooklyn')}, False),
    'join lookup name': ('SELECT count(*) FROM crime_incidents c JOIN precinct_names p ON p.precinct_id=c."PRECINCT" WHERE p.precinct_name=\'Midtown South Precinct\'', {('precinct', 14)}, False),
    'using': ('SELECT count(*) FROM crime_incidents c JOIN precinct_names p USING (precinct_id) WHERE p.precinct_id=14', {('precinct', 14)}, False),
    'unqualified join': ('SELECT count(*) FROM crime_incidents JOIN precinct_names ON "PRECINCT"=precinct_id WHERE precinct_id=14', {('precinct', 14)}, False),
    'population': ('SELECT population FROM precinct_names WHERE precinct_id=14', {('precinct', 14)}, False),
    'rank outer': ('SELECT * FROM (SELECT "PRECINCT" AS precinct, count(*) n, rank() OVER (ORDER BY count(*) DESC) r FROM crime_incidents GROUP BY 1) t WHERE precinct=14', {('precinct', 14)}, False),
    'yoy ctes': ('WITH a AS (SELECT count(*) n FROM crime_incidents WHERE "PRECINCT"=14), b AS (SELECT count(*) n FROM crime_incidents WHERE "PRECINCT"=14) SELECT a.n,b.n FROM a CROSS JOIN b', {('precinct', 14)}, False),
    'like ord': ('SELECT count(*) FROM crime_incidents c JOIN precinct_names p ON c."PRECINCT"=p.precinct_id WHERE p.precinct_name ILIKE \'14th%\'', {('precinct', 14)}, False),
    'filter clause': ('SELECT count(*) FILTER (WHERE "OFNS"=\'ROBBERY\') FROM crime_incidents WHERE "PRECINCT"=14', {('precinct', 14)}, False),
}


@pytest.mark.parametrize("sql,wanted,subway", REFUSED.values(), ids=REFUSED)
def test_a_wider_sql_query_is_refused(sql, wanted, subway):
    assert scope.sql_problems(scope.executed_sql(sql), wanted, subway)


@pytest.mark.parametrize("sql,wanted,subway", ACCEPTED.values(), ids=ACCEPTED)
def test_a_valid_sql_query_is_accepted(sql, wanted, subway):
    assert scope.sql_problems(scope.executed_sql(sql), wanted, subway) == []


GRAPH_REFUSED = {
    'optional': 'MATCH (c:Crime) OPTIONAL MATCH (p:Precinct {id: 14})<-[:IN_PRECINCT]-(c) RETURN count(c)',
    'detached': 'MATCH (p:Precinct {id: 14}) MATCH (c:Crime) RETURN count(c)',
    'comma': 'MATCH (p:Precinct {id: 14}), (c:Crime) RETURN count(c)',
    'or': 'MATCH (p:Precinct)<-[:IN_PRECINCT]-(c:Crime) WHERE p.id = 14 OR p.id = 75 RETURN count(c)',
    'union': 'MATCH (p:Precinct {id: 14})<-[:IN_PRECINCT]-(c:Crime) RETURN count(c) AS n UNION ALL MATCH (c:Crime) RETURN count(c) AS n',
    'not': 'MATCH (p:Precinct)<-[:IN_PRECINCT]-(c:Crime) WHERE NOT p.id = 14 RETURN count(c)',
    'call no filter': 'MATCH (p:Precinct {id: 14}) CALL (p) { MATCH (c:Crime) RETURN count(c) AS n } RETURN n',
    'call union': 'MATCH (p:Precinct {id: 14}) CALL (p) { MATCH (c:Crime)-[:IN_PRECINCT]->(p) RETURN count(c) AS n UNION MATCH (c:Crime) RETURN count(c) AS n } RETURN n',
    'with drops': 'MATCH (p:Precinct {id: 14}) WITH count(p) AS k MATCH (p:Precinct)<-[:IN_PRECINCT]-(c:Crime) RETURN count(c)',
    'beside or all': 'MATCH (h:Precinct {id: 14}) MATCH (a:Precinct) WHERE a = h OR a.population > 0 OPTIONAL MATCH (a)<-[:IN_PRECINCT]-(c:Crime) RETURN count(c)',
    'name in string': "MATCH (c:Crime {description: '(:Precinct {id: 14})'}) RETURN count(c)",
    'rename': 'MATCH (p:Precinct {id: 14}) WITH p AS q MATCH (p)<-[:IN_PRECINCT]-(c:Crime) RETURN count(c)',
    'later loose': 'MATCH (p:Precinct {id: 14})<-[:IN_PRECINCT]-(c:Crime) WITH count(c) AS a MATCH (c:Crime) RETURN a, count(c) AS n',
    'unlabelled': 'MATCH (p:Precinct {id: 14}) MATCH (c)-[:OF_TYPE]->(t:CrimeType) RETURN count(c)',
    'relation scan': 'MATCH (p:Precinct {id: 14}) MATCH ()-[r:IN_PRECINCT]->() RETURN count(r)',
}
GRAPH_ACCEPTED = {
    "pattern": "MATCH (:Precinct {id: 14})<-[:IN_PRECINCT]-(c:Crime) WITH count(c) AS n RETURN n",
    "name": "MATCH (p:Precinct) WHERE p.name = 'Midtown South Precinct' MATCH (p)<-[:IN_PRECINCT]-(c:Crime) RETURN count(c)",
    "block": "MATCH (p:Precinct {id: 14}) CALL (p) { MATCH (c:Crime)-[:IN_PRECINCT]->(p) RETURN count(c) AS n } RETURN n",
    "neighbours": "MATCH (h:Precinct {id: 14}) MATCH (a:Precinct) WHERE a = h OR (a)-[:ADJACENT_TO]-(h) "
                  "OPTIONAL MATCH (a)<-[:IN_PRECINCT]-(c:Crime) RETURN a.name, count(c)",
    "optional": "MATCH (b:Borough) OPTIONAL MATCH (c:Crime)-[:IN_PRECINCT]->(:Precinct {id: 14}) RETURN count(c)",
    "no crimes read": "MATCH (:Precinct {id: 14})-[:ADJACENT_TO]-(q:Precinct) RETURN q.name",
}


@pytest.mark.parametrize("query", GRAPH_REFUSED.values(), ids=GRAPH_REFUSED)
def test_a_wider_graph_query_is_refused(query):
    assert scope.cypher_problems(query, P14, False)


@pytest.mark.parametrize("query", GRAPH_ACCEPTED.values(), ids=GRAPH_ACCEPTED)
def test_a_valid_graph_query_is_accepted(query):
    assert scope.cypher_problems(query, P14, False) == []


@pytest.mark.parametrize("where,subway,ok", [
    ("c.premises = 'TRANSIT - NYC SUBWAY'", True, True), ("c.premises CONTAINS 'SUBWAY'", True, True),
    ("c.premises CONTAINS 'SUBWAY' OR c.year = 2024", True, False), ("c.year = 2024", True, False),
    ("c.premises CONTAINS 'SUBWAY'", False, False)])
def test_the_subway_limit_of_a_graph_query(where, subway, ok):
    q = f"MATCH (c:Crime)-[:IN_PRECINCT]->(:Precinct {{id: 14}}) WHERE {where} RETURN count(c)"
    assert (scope.cypher_problems(q, P14, subway) == []) is ok


def test_a_graph_query_on_one_area_does_not_answer_for_the_city():
    q = "MATCH (:Precinct {id: 14})<-[:IN_PRECINCT]-(c:Crime) RETURN count(c)"
    assert scope.cypher_problems(q, set(), False) == ["the whole city"]


def test_a_neighbourhood_name_with_brackets_is_read():
    q = "MATCH (:Neighborhood {name: 'Bedford-Stuyvesant (West)'})<-[:IN_NEIGHBORHOOD]-(c:Crime) RETURN count(c)"
    assert scope.cypher_problems(q, {("neighborhood", "BK0301")}, False) == []
