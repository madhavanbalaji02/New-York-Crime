"""Questions about arrested people are answered from the arrest records, not from the victim and suspect
profiles of complaints; and a sex is looked up the way each table writes it."""

import os

import pytest
from plans import BROOKLYN, CTX

from nyc_crime_rag import answer_cache, semantic
from nyc_crime_rag.compiler import Compiled, compile_plan

Y = {"time_start": "2023-01-01", "time_end": "2023-12-31"}
PEOPLE = {"about_people": True, **Y}
ARRESTS = [  # (question, planner's fields): each form the planner has used or could use
    ("How many people were arrested for robbery in Brooklyn in 2023?", {"dataset": "arrests", "about_arrests": True}),
    ("How many people were arrested for robbery in 2023?", {"dataset": "complaints", "about_arrests": True}),
    ("How many people were arrested in 2023?", {"dataset": "demographics"}),
    ("How many people were arrested for burglary in 2023?", {"dataset": "demographics", "about_people": False}),
    ("How many women were arrested in 2023?", {"dataset": "arrests", "about_arrests": True, "sex": "Female"}),
    ("What share of arrestees in 2023 were men?", {"dataset": "arrests", "about_arrests": True, "sex": "Male", "metric": "share"}),
    ("Arrests by age group in 2023", {"dataset": "arrests", "about_arrests": True, "dimensions": ["age_group"]}),
    ("How many robbery suspects were arrested in 2023?", {"dataset": "arrests", "about_arrests": True, "role": "suspect"}),
    ("¿Cuántas mujeres fueron arrestadas en 2023?", {"dataset": "arrests", "about_arrests": True, "sex": "Female"}),
    ("¿Cuántos detenidos hubo en 2023?", {"dataset": "arrests", "about_arrests": True}),
]
WOMEN, MEN = ARRESTS[4], ARRESTS[5]
OTHERS = [
    ("How many robbery victims in 2023 were women?", {"dataset": "complaints", "sex": "Female"}, "demographics"),
    ("How old were assault suspects in 2023?", {"dataset": "complaints", "role": "suspect"}, "demographics"),
    ("How many people were shot in 2023?", {"dataset": "shootings"}, "shootings"),
    ("Robberies in 2023", {"dataset": "complaints", "about_people": False}, "complaints"),
    ("Arrests in 2023", {"dataset": "complaints", "about_people": False, "about_arrests": True}, "arrests"),
]


def plan(question, fields, standalone=None):
    raw = semantic.SemanticFields().model_dump() | {"places": [], "crime_types": [], "intent": "data",
                                                    "standalone_question": standalone or question} | PEOPLE | fields
    return semantic.normalize(raw, question)


@pytest.mark.parametrize(("question", "fields"), ARRESTS)
def test_arrested_people_are_counted_in_the_arrest_records(question, fields):
    p = plan(question, fields)
    assert p["dataset"] == "arrests"
    out = compile_plan(p, [], CTX)
    assert isinstance(out, Compiled) and "FROM arrests a" in out.sql and "complaint_demographics" not in out.sql
    assert "Female" not in out.params.values() and "Male" not in out.params.values()


@pytest.mark.parametrize(("question", "fields", "dataset"), OTHERS)
def test_other_records_stay_what_they_were(question, fields, dataset):
    assert plan(question, fields)["dataset"] == dataset


@pytest.mark.parametrize("question", [
    "How many victims were there of crimes that ended in an arrest in 2023?", "How many suspects were arrested or named in 2023?",
    "How many suspects were not arrested in 2023?", "How many suspects were never arrested?", "Compare suspects and arrests in 2023",
    "How many suspects named in complaints were arrested in 2023?", "¿Cuántos sospechosos no fueron arrestados en 2023?",
    "¿Cuántas víctimas vieron a alguien arrestado en 2023?"])
@pytest.mark.parametrize("dataset", ["arrests", "complaints", "demographics"])
def test_what_the_records_do_not_link_is_asked_about(question, dataset):
    p = plan(question, {"dataset": dataset, "about_arrests": True})
    assert p["clarification"] == semantic.ask("link", question)
    assert ("vinculados" in p["clarification"]) == question.startswith("¿")


def test_a_short_follow_up_keeps_counting_arrests():
    asked = "How many men were arrested in 2023?"
    assert plan("And men?", {"dataset": "demographics", "sex": "Male"}, asked)["dataset"] == "arrests"
    assert plan("And victims?", {"dataset": "demographics"}, asked)["dataset"] == "demographics"


def test_the_sex_of_victims_is_not_translated():
    out = compile_plan(plan(OTHERS[0][0], OTHERS[0][1]), [], CTX)
    assert "Female" in out.params.values() and "F" not in out.params.values()


@pytest.mark.skipif(not os.environ.get("RAG_TEST_PG_DSN"), reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
def test_the_figures_match_the_arrest_records():
    import psycopg
    from test_compiled_sql_postgres import _seed
    with psycopg.connect(os.environ["RAG_TEST_PG_DSN"], autocommit=True) as conn, conn.cursor() as cur:
        _seed(cur)
        cur.execute("UPDATE arrests SET \"PERP_SEX\" = CASE left(\"PERP_SEX\", 1) WHEN 'F' THEN 'F' WHEN 'M' THEN 'M' ELSE 'U' END")

        def one(sql, params=None):
            cur.execute(sql, params)
            return cur.fetchall()

        def ask(question, fields, places=()):
            out = compile_plan(plan(question, fields), list(places), CTX)
            return one(out.sql, out.params)

        women = one("SELECT count(*) FROM arrests WHERE \"YEAR\" = 2023 AND \"PERP_SEX\" = 'F'")[0][0]
        assert women > 0 and ask(*WOMEN) == [(women,)]
        total = one("SELECT count(*) FROM arrests WHERE \"YEAR\" = 2023 AND \"BOROUGH\" = 'Brooklyn' AND \"CRIME_TYPE_CLEAN\" = 'Robbery'")[0][0]
        assert ask(ARRESTS[0][0], {**ARRESTS[0][1], "crime_types": ["Robbery"]}, [BROOKLYN]) == [(total,)]
        by_sex = dict(ask("Arrests by sex in 2023", {"dataset": "arrests", "about_arrests": True, "dimensions": ["sex"]}))
        assert by_sex["Female"] == women and "F" not in by_sex and "M" not in by_sex
        men = one("SELECT count(*) FROM arrests WHERE \"YEAR\" = 2023 AND \"PERP_SEX\" = 'M'")[0][0]
        assert men in ask(*MEN)[0]


def test_answers_stored_before_the_fix_are_not_replayed():
    assert answer_cache.CACHE_SCHEMA not in ("3", "4", "5")
