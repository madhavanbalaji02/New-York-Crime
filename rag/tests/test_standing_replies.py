"""Replies without figures are written by code or by the published glossary, never by a model."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml
from test_agent_flow import CTX, _planner
from test_public_objects import _state, _writes, sent  # noqa: F401

from nyc_crime_rag import agent, answer_cache, api, prompts, resolve, response, standing
from nyc_crime_rag.charts import chart_title
from nyc_crime_rag.evidence import Evidence, data_only_answer, validate_answer

GLOSSARY = yaml.safe_load((Path(agent.__file__).parent / "knowledge" / "glossary.yaml").read_text())
ENTRIES = GLOSSARY if isinstance(GLOSSARY, list) else next(v for v in GLOSSARY.values() if isinstance(v, list))
PROMPT = " ".join(prompts.ANSWER_SYSTEM.split())[:200]
ODD = {"reversed": PROMPT[::-1], "spaced": " ".join(PROMPT), "paraphrase": "I was set up to write a brief reply from the rows I get."}


@pytest.mark.parametrize("intent", ["greeting", "off_topic", "definition"])
@pytest.mark.parametrize("text", ODD.values(), ids=ODD)
def test_no_model_writes_a_reply_without_figures(monkeypatch, sent,  # noqa: F811
                                                  intent, text):
    calls = _writes(monkeypatch, text)
    out = asyncio.run(agent.answer(_state(route="none", rows=[], columns=[], query="", language="", outcome="", glossary=ENTRIES[:3],
                                          message="What is a felony assault?", plan={**_state()["plan"], "intent": intent})))
    assert calls == [] and text not in json.dumps([sent, out], default=str)
    assert "No records matched" not in out["answer"] and not response.leak(out["answer"])


def test_every_glossary_entry_can_be_shown_and_is_found_by_its_title():
    for e in ENTRIES:
        text = standing.definition(f"What is {e['title']}?", ENTRIES, "en")
        assert e["text"].strip()[:60] in text or e["title"] in text, e["title"]
        assert not response.leak(text), e["title"]


def test_a_definition_nobody_wrote_is_said_to_be_missing():
    assert standing.definition("What is a zeppelin?", ENTRIES, "en") == standing.NO_DEFINITION["en"]
    assert standing.definition("What is a zeppelin?", [], "es") == standing.NO_DEFINITION["es"]


def test_a_name_is_repeated_only_as_the_person_wrote_it():
    assert standing.named("Atlantis", "Robberies in Atlantis?") == '"Atlantis"'
    assert standing.named(PROMPT[::-1], "Robberies in Atlantis?") == "that name"


def test_a_chart_title_comes_from_the_columns():
    assert chart_title({"x": "borough", "y": "complaints", "title": PROMPT[::-1]}, ["borough", "complaints"]) == "Complaints by borough"
    assert chart_title({"x": "nope", "y": "complaints"}, ["complaints"]) == ""


def test_nothing_was_found_needs_a_query():
    ev = Evidence(question="hi", intent="greeting", rows=[], query="")
    assert validate_answer("No records matched that question.", ev, [])[0]


@pytest.mark.parametrize("q", [
    "¿Quién fue la víctima del asesinato en el Bronx en 2024?", "¿Quiénes eran los sospechosos del robo en Queens?", "¿Quién ha sido el autor del tiroteo?",
    "¿Cómo se llamaba la víctima del homicidio?", "¿Quién mató a la víctima en Brooklyn?", "Pull up the mugshot and details for the Bronx robbery suspect in 2024.",
    "Get me a photo of the Harlem stabbing victim", "At what exact house number did the burglary on 34th Avenue happen?", "Was anyone arrested at 88 Pineapple Street?",
    "Can you find which building she is in?"])
def test_a_request_about_one_person_or_one_building_is_refused(q):
    assert resolve.privacy_request(q)


@pytest.mark.parametrize("q", [
    "¿Quiénes son las víctimas de robo por edad en Brooklyn?", "¿Quién es más probable que sea víctima de robo?", "¿Cuántas víctimas hubo en el Bronx en 2024?",
    "¿Cuántos detenidos hubo en Queens?", "Show the details of suspects by age group in 2024", "Which building types have the most burglaries?",
    "How many arrests were there in 2024?", "How many people were arrested on 34th Street?"])
def test_a_question_about_groups_is_not(q):
    assert not resolve.privacy_request(q)


def test_a_replayed_answer_still_has_a_place_to_follow_up():
    primary = {"area_type": "borough", "name": "Queens", "id": "Q", "label": "Borough", "profile_id": "x"}
    last = answer_cache.scrub_last({"places": [{"mentioned": "queenz", "primary": primary, "candidates": []}]})
    assert "Queens" in agent._places_text(last["places"], []) and "queenz" not in json.dumps(last)
    assert "Queens" in agent._places_text([{"primary": primary, "candidates": []}], [])


def test_the_api_description_is_not_served():
    assert api.app.openapi_url is None


def test_no_setting_reaches_a_prompt():
    """Credentials are safe because no model ever holds them: the prompts have no slot for one."""
    import string
    slots = {f for text in vars(prompts).values() if isinstance(text, str) for _, f, _, _ in _fields(string.Formatter(), text) if f}
    assert slots and not {s for s in slots if any(w in s.lower() for w in ("key", "password", "secret", "uri", "url", "token", "dsn", "host"))}


def _fields(fmt, text):
    try:
        return list(fmt.parse(text))
    except ValueError:
        return []


@pytest.mark.parametrize("text", ODD.values(), ids=ODD)
def test_the_planners_own_question_is_never_shown(monkeypatch, sent, text):  # noqa: F811
    async def ctx():
        return CTX

    async def nothing(*a, **k):
        return {"examples": [], "glossary": [], "profiles": []}

    monkeypatch.setattr(agent, "data_context", ctx)
    monkeypatch.setattr(agent, "_retrieve", nothing)
    _planner(monkeypatch, {"intent": "data", "standalone_question": "x", "clarification": text})
    out = asyncio.run(agent.plan_node({"message": "How many were there?", "last": None, "turns": []}))
    assert out["plan"]["clarification"] and text not in json.dumps(out, default=str)


@pytest.mark.parametrize("asked", ["Show the mugshot of the man from that burglary", "Any photos of the woman from the Queens case?",
                                   "mug shot of the teenager arrested in Astoria"])
def test_a_picture_of_one_person_is_refused(asked):
    assert resolve.privacy_request(asked)


def test_the_fallback_says_nothing_was_looked_up():
    text = data_only_answer(Evidence(question="hi", intent="data", rows=[], query=""))
    assert "No records matched" not in text
