"""A label the form does not list. It used to lose the whole reply, for the visitor too; now it is read when the form
itself uses that name for the same thing, and is a condition nobody placed when it does not."""

import json

import pytest

from nyc_crime_rag import agree, updates
from nyc_crime_rag.agent import Plan
from nyc_crime_rag.constraints import Constraint

BEFORE = {"intent": "data", "dataset": "arrests", "about_arrests": True, "about_people": True, "metric": "count", "crime_types": ["Robbery"],
          "places": ["Brooklyn"], "sex": "Female", "age_group": None, "dimensions": [], "time_grain": "none", "comparison": "none",
          "time_start": "2023-01-01", "time_end": "2023-12-31"}


def op(o, slot, value, evidence):
    return updates.ConstraintUpdate(op=o, slot=slot, value=value, evidence=evidence)


def after(message, ops, **fields):
    return agree.decide(BEFORE, message, {**BEFORE, **fields}, ops, None)


def test_the_schema_sent_to_the_provider_has_no_closed_list_for_a_label():
    defs = Plan.model_json_schema()["$defs"]
    assert not any("enum" in defs[d]["properties"][f] for d, f in (("Constraint", "kind"), ("ConstraintUpdate", "slot"), ("ConstraintUpdate", "op")))


@pytest.mark.parametrize("label, kind", [("age", "person"), ("Sex", "person"), ("age_group", "person"), ("places", "place"), ("cut_places", "excluded_place"),
                                         ("unsupported", "unsupported"), ("weather", "ambiguous"), ("", "ambiguous")])
def test_a_label_is_one_the_form_knows_or_a_question(label, kind):
    assert Constraint(text="x", kind=label).kind == kind


def test_a_reply_with_unknown_labels_is_still_read():
    raw = {"standalone_question": "x", "intent": "data", "constraints": [{"text": "18 to 24", "kind": "age"}],
           "updates": [{"op": "ADD", "slot": "age_group", "value": "18-24", "evidence": "18 to 24"}, {"op": "CLARIFY", "slot": "education", "value": None, "evidence": "in college"}]}
    plan = Plan.model_validate_json(json.dumps(raw))
    assert [u.slot for u in plan.updates] == ["age", "other"] and plan.constraints[0].kind == "person"


@pytest.mark.parametrize("o", ["KEEP", "ADD", "REPLACE", "REMOVE", "CLARIFY"])
def test_a_condition_no_part_holds_is_asked_about_whatever_is_to_be_done_with_it(o):
    got = after("men with a dog", [op("REPLACE", "sex", "Male", "men"), op(o, "pets", "dog", "a dog")], sex="Male")
    assert got.read is None and got.ask
    got = after("men dog", [op("REPLACE", "sex", "Male", "men"), op(o, "pets", "dog", "dog")], sex="Male")
    assert got.read is None and got.ask


@pytest.mark.parametrize("message, age, ok", [("only the young adults, 18 to 24", "18-24", True), ("now older ones, 45 to 64", "45-64", True),
                                              ("only the young adults", "18-24", False), ("now older tourists, 45 to 64", "45-64", False)])
def test_a_range_says_which_ages_and_the_words_before_it_only_describe_them(message, age, ok):
    got = after(message, [op("ADD", "age", age, message)], age_group=age)
    assert bool(got.read) is ok and (got.read or got.ask)


@pytest.mark.parametrize("message, ok", [("ok now the guys", True), ("ok now the bad guys", False), ("ok now the guys with knives", False), ("can you guys check", False)])
def test_guys_are_men_unless_it_is_you_guys(message, ok):
    got = after(message, [op("REPLACE", "sex", "Male", message)], sex="Male")
    assert bool(got.read) is ok


@pytest.mark.parametrize("message, year, ok", [("go back one year", 2022, True), ("go back a year", 2022, True), ("go back one year", 2021, False),
                                               ("go back one year", 2024, False), ("go back", 2022, False)])
def test_a_year_back_is_the_year_before_and_no_other(message, year, ok):
    got = after(message, [op("REPLACE", "period", str(year), message)], time_start=f"{year}-01-01", time_end=f"{year}-12-31")
    assert bool(got.read) is ok


@pytest.mark.parametrize("message, ok", [("leave out the 75th precinct", True), ("leave out the 75th precinct on weekends", False), ("leave out the drunk ones in the 75th precinct", False),
                                         ("leave out the 75th precinct and count men", False), ("go to the 75th precinct", False)])
def test_an_area_is_left_out_only_when_nothing_else_is_said(message, ok):
    assert agree.only_leaves_out(message) is ok


@pytest.mark.parametrize("message", ["both men and women", "men and women", "women or men", "men as well as women"])
def test_two_sexes_named_together_are_never_one_instead_of_the_other(message):
    got = updates.read(BEFORE, message, [])
    assert got is None or got.changes.get("sex", "none") is None
    got = after(message, [op("REPLACE", "sex", "Male", message)], sex="Male")
    assert got.read is None


@pytest.mark.parametrize("message, ok", [("men, first arrests only", False), ("men, repeat arrests", False), ("men, same arrests", True), ("men arrested", True)])
def test_an_ordinary_word_before_what_is_counted_is_a_condition(message, ok):
    got = after(message, [op("REPLACE", "sex", "Male", "men")], sex="Male")
    assert bool(got.read) is ok


def test_the_verb_before_what_is_counted_is_no_condition():
    got = after("count burglaries too", [op("ADD", "crime", "Burglary", "count burglaries too")], crime_types=["Burglary"])
    assert got.read and set(got.read.changes["crime_types"]) == {"Robbery", "Burglary"}


def test_the_words_no_filter_holds_reach_the_check_and_not_the_stored_state(monkeypatch):
    from nyc_crime_rag import limits
    real = limits.unsupported
    # a reply that points at the words by what stands next to them, as the public boundary does
    monkeypatch.setattr(limits, "unsupported", lambda *a: [limits.Declined(d.kind, 'no filter for the words after "Queens"', d.offer, d.ambiguous, d.yes, d.phrase) for d in real(*a)])
    got = after("Queens when it rained", [op("REPLACE", "place", "Queens", "Queens")], places=["Queens"])
    assert got.read is None and got.why == "unknown word"
