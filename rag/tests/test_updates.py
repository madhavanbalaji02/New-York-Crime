"""A follow-up as explicit updates of the question before (updates.py): replace, keep, remove."""

import pytest

from nyc_crime_rag import scope, updates

ARRESTS = {"intent": "data", "metric": "count", "dataset": "arrests", "comparison": "none", "places": ["Brooklyn"], "crime_types": ["Robbery"],
           "time_start": "2023-01-01", "time_end": "2023-12-31", "dimensions": [], "sex": "Female", "age_group": "18-24"}


def vote(slot, action, text, value=None):
    return [updates.Update(slot=slot, action=action, value=value, text=text)]


@pytest.mark.parametrize("message, want", [
    ("Switch to men", {"sex": "Male"}),
    ("Remove the sex filter", {"sex": None}),
    ("Keep the women, change the year to 2022", {"time_start": "2022-01-01", "time_end": "2022-12-31"}),
    ("Remove the age group but keep women", {"age_group": None}),
    ("Swap Brooklyn for Queens", {"places": ["Queens"], "buildings": [], "area_mode": "each"}),
    ("Forget Brooklyn, go citywide", {"places": [], "buildings": [], "area_mode": "each"}),
    ("No sex filter", {"sex": None}),
])
def test_only_the_named_part_changes(message, want):
    assert updates.read(ARRESTS, message, []).changes == want


@pytest.mark.parametrize("message", [
    "Switch to women with knives", "Only armed men", "Drop the age limit for students", "Add Queens", "Add 2022", "Drop the men", "Keep the men",
    "Switch to men, unarmed", "Citywide without Brooklyn", "Drop 2023", "The year?", "Ditch the sex filter", "Married to men"])
def test_a_word_or_part_without_a_place_is_not_read(message):
    assert updates.read(ARRESTS, message, []) is None


def test_an_open_verb_needs_the_planner_and_a_value():
    said = "Flip that to men"
    assert updates.read(ARRESTS, said, []) is None
    assert updates.read(ARRESTS, said, vote("sex", "replace", said, "Male")).changes == {"sex": "Male"}
    assert updates.read(ARRESTS, said, vote("sex", "replace", said, "Female")) is None  # another value than the words
    assert updates.read(ARRESTS, "Armed men", vote("sex", "replace", "Armed men", "Male")) is None  # no place for an operator


def test_the_direction_of_an_unknown_verb_is_asked(monkeypatch):
    said = "Ditch the sex filter"
    assert updates.read(ARRESTS, said, vote("sex", "remove", said)) is None
    monkeypatch.setattr(updates, "TRUST_DIRECTION", True)
    assert updates.read(ARRESTS, said, vote("sex", "remove", said)).changes == {"sex": None}


def test_a_part_of_a_smaller_area_is_never_widened():
    district = {**ARRESTS, "places": ["Council District 8"]}
    assert updates.read(district, "Only the Manhattan part", []) is None
    assert updates.read(district, "Just Manhattan", []) is None
    assert updates.read(district, "Switch to Manhattan", []).changes["places"] == ["Manhattan"]


def test_what_is_told_but_not_read_is_recognized():
    assert updates.instructs("Use 2024 but skip holidays") and updates.instructs("Split it by weapon")
    assert not updates.instructs("And in Queens?")
    assert updates.describes(ARRESTS, "Everyone with a record") and not updates.describes(ARRESTS, "Everyone in Queens")


def test_a_replaced_place_is_not_asked_for():
    state = {"language": "sql", "outcome": "answered", "route": "compiled", "message": "Swap Brooklyn for the Bronx", "plan": {},
             "description": {"area_keys": [["borough", "Bronx"]]}, "places": [{"mentioned": "the Bronx", "primary": {"kind": "borough", "name": "Bronx"}}]}
    assert any("Brooklyn" in g for g in scope.check_turn(state))
    assert not any("Brooklyn" in g for g in scope.check_turn({**state, "let_go": ["Brooklyn"]}))
