"""A follow-up as explicit updates of the question before (updates.py): replace, keep, remove."""

import pytest

from nyc_crime_rag import agent, scope, updates

ARRESTS = {"intent": "data", "metric": "count", "dataset": "arrests", "comparison": "none", "places": ["Brooklyn"], "crime_types": ["Robbery"],
           "time_start": "2023-01-01", "time_end": "2023-12-31", "dimensions": [], "sex": "Female", "age_group": "18-24"}


def vote(slot, op, evidence, value=None):
    return [updates.ConstraintUpdate(slot=slot, op=op.upper(), value=value, evidence=evidence)]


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
    "Switch to women with knives", "Only armed men", "Drop the age limit for students", "Add men", "Add 2022", "Drop the men", "Keep the men",
    "Switch to men, unarmed", "Citywide without Brooklyn", "Drop 2023", "The year?", "Ditch the sex filter", "Married to men"])
def test_a_word_or_part_without_a_place_is_not_read(message):
    assert updates.read(ARRESTS, message, []) is None


def test_an_open_verb_needs_the_planner_and_a_value():
    said = "Flip that to men"
    assert updates.read(ARRESTS, said, []) is None
    assert updates.read(ARRESTS, said, vote("sex", "replace", said, "Male")).changes == {"sex": "Male"}
    assert updates.read(ARRESTS, said, vote("sex", "replace", said, "Female")) is None  # another value than the words
    assert updates.read(ARRESTS, "Armed men", vote("sex", "replace", "Armed men", "Male")) is None  # no place for an operator


def test_an_unknown_verb_on_a_named_part_removes_it_only_when_nothing_else_is_asked():
    said = "Ditch the sex filter"
    assert updates.read(ARRESTS, said, []) is None
    got = updates.read(ARRESTS, said, vote("sex", "remove", said))
    assert got.changes == {"sex": None} and said in got.note
    assert updates.read(ARRESTS, said, vote("sex", "keep", said)) is None
    both = "Maintain the age, switch to Queens"  # keep or remove? the planner's word is not enough
    assert updates.read(ARRESTS, both, vote("age", "remove", both)) is None


@pytest.mark.parametrize("message", ["Students of that age", "Near the borough", "Tourist areas", "Outside the borough", "Students the sex filter missed"])
def test_a_description_is_no_operator_whatever_the_planner_says(message):
    everything = [u for slot in ("sex", "age", "place", "crime", "rows") for u in vote(slot, "remove", message)]
    assert updates.read(ARRESTS, message, everything) is None


def test_contradicting_invented_and_malformed_operations_are_no_votes():
    said = "Ditch the sex filter"
    good = vote("sex", "remove", said)
    assert updates.read(ARRESTS, said, good + vote("sex", "keep", said)) is None
    assert updates.read(ARRESTS, said, vote("sex", "remove", "Ditch the sex filter and the rest")) is None  # words that are not there
    raw = [{"op": "DELETE", "slot": "sex", "evidence": said}, {"op": "REMOVE"}, None, "REMOVE", {"op": "REMOVE", "slot": "sex", "evidence": None}]
    assert updates.parse(raw) == [] and updates.parse("nonsense") == [] and updates.parse(None) == []
    plan = agent.Plan(standalone_question="x", intent="data", updates=[*raw, good[0].model_dump()])
    assert plan.updates == good


MONTHLY = {**ARRESTS, "dimensions": ["month"], "time_grain": "month"}


def test_rows_are_removed_and_added():
    said = "Get rid of the monthly split"
    assert updates.read(MONTHLY, said, vote("rows", "remove", said)).changes["dimensions"] == []
    assert updates.read(MONTHLY, said, []) is None and updates.edits(MONTHLY, said)
    assert updates.read(MONTHLY, "Also split it by sex", []).changes["dimensions"] == ["month", "sex"]
    assert not updates.edits(MONTHLY, "Which month was the worst?")


def test_a_place_or_crime_type_is_added_beside_the_old_one():
    assert updates.read(ARRESTS, "Add Queens", []).changes["places"] == ["Brooklyn", "Queens"]
    assert updates.read(ARRESTS, "Add burglary", []).changes["crime_types"] == ["Robbery", "Burglary"]


def test_comparison_periods():
    year = {**ARRESTS, "comparison": "previous_year"}
    got = updates.read(year, "Drop the comparison", [])
    assert got.changes["comparison"] == "none" and "time_start" not in got.changes
    two = {**ARRESTS, "comparison": "between_periods", "metric": "percent_change", "time_start": "2022-01-01"}
    assert updates.read(two, "Drop the comparison", []) is None  # which year stays?
    assert updates.read(two, "Drop the comparison, switch to Queens", []) is None  # never Queens with the comparison left in
    got = updates.read(two, "Drop 2022", [])
    assert got.changes["comparison"] == "none" and got.changes["time_start"] == "2023-01-01" and got.changes["time_end"] == "2023-12-31"
    assert updates.read(two, "Just 2023, no comparison", []).changes["time_start"] == "2023-01-01"
    assert updates.read(two, "Drop 2021", []) is None
    assert updates.read(two, "Switch to Queens", []).changes["places"] == ["Queens"]  # the comparison stays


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


def test_women_with_children_are_not_girls():
    assert updates.read({**ARRESTS, "sex": "Male"}, "Now women with children", []) is None
    assert updates.describes(ARRESTS, "Now women with children") and not updates.describes(ARRESTS, "Women aged 18 to 24 in Queens")


def test_the_same_rows_are_kept():
    assert updates.read(MONTHLY, "Make it 2022, same months", []).changes["time_start"] == "2022-01-01"
