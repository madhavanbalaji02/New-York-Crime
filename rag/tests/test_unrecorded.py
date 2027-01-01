"""Records that lack the value a list is split by: a row of their own, in every list, so that the rows
add up to the figure without the list. And zero, which is not the same as no figure.

The made-up records are complete, so some values are removed here. The totals are counted with plain SQL."""

import os

import pytest
from contract import filter_sweep as sweep
from contract import pipeline, world

from nyc_crime_rag import agent, evidence, factual, filters
from nyc_crime_rag.compiler import UNRECORDED

DSN = os.environ.get("RAG_TEST_PG_DSN")
CTX = world.CTX
COLUMN = {"complaints": ("crime_incidents", "count(*)", '"YEAR"', "true"), "arrests": ("arrests", "count(*)", '"YEAR"', "true"),
          "victims": ("complaint_demographics", "sum(complaints)", "year", "role = 'victim'"),
          "suspects": ("complaint_demographics", "sum(complaints)", "year", "role = 'suspect'"),
          "shootings": ("shooting_incidents", "count(*)", "year", "true"), "people_shot": ("shooting_incidents", "sum(victims)", "year", "true")}
GAPS = {"crime_incidents": ('"BOROUGH"', '"PRECINCT"', '"NTA_CODE"', '"COUNCIL_DISTRICT"', '"LAW_CATEGORY"', '"CRIME_CATEGORY"', '"CRIME_TYPE_CLEAN"'),
        "arrests": ('"BOROUGH"', '"PRECINCT"', '"NTA_CODE"', '"COUNCIL_DISTRICT"', '"LAW_CATEGORY"', '"PERP_SEX"', '"AGE_GROUP"'),
        "complaint_demographics": ("borough", "precinct", "crime_type_clean", "crime_category", "sex", "age_group", "race"),
        "shooting_incidents": ("borough", "precinct", "nta_code", "council_district")}
LISTS = ("borough", "precinct", "neighborhood", "council_district", "crime_type", "crime_category", "law_category", "sex", "age_group", "race",
         "year", "month", "day_of_week", "hour")


@pytest.fixture(scope="module")
def cur():
    if not DSN:
        pytest.skip("needs PostgreSQL")
    import psycopg
    with psycopg.connect(DSN, autocommit=True) as c, c.cursor() as k:
        world.load(k)
        k.execute("BEGIN")
        for table, cols in GAPS.items():
            for i, col in enumerate(cols):  # a different part of the records for each column
                k.execute(f"UPDATE {table} SET {col} = NULL WHERE abs(hashtext({table}::text)) % 97 = {i}")
        k.execute("UPDATE crime_incidents SET \"PRECINCT\" = 999 WHERE \"PRECINCT\" = 1 AND \"NTA_CODE\" IS NULL")  # a code that names no precinct
        yield k
        k.execute("ROLLBACK")


def state(**k) -> dict:
    return filters.State.model_validate({**sweep.BASE, **k}).model_dump(mode="json")


def ask(cur, **k):
    s = state(**k)
    if filters.problem(filters.State.model_validate(s), CTX):
        return None
    return pipeline.converse(cur, [("", {"filters": s})])[0]


def total(cur, records: str, where: str = "true", year: int = 2024) -> int:
    table, value, y, role = COLUMN[records]
    cur.execute(f"SELECT coalesce({value}, 0) FROM {table} WHERE {y} = {year} AND {role} AND {where}")
    return int(cur.fetchone()[0])


def add_up(t, col: str) -> int:
    return sum(r[col] for r in t.table["rows"])


@pytest.mark.parametrize("records", COLUMN)
def test_the_rows_of_every_list_add_up_to_the_total(cur, records):
    """Counts, shares and comparisons, by one thing and by two."""
    want, before, seen = total(cur, records), total(cur, records, year=2023), set()
    pairs = [[a] for a in LISTS] + [["borough", "crime_type"], ["precinct", "month"], ["neighborhood", "day_of_week"], ["sex", "age_group"],
                                    ["borough", "sex"], ["law_category", "borough"], ["year", "precinct"]]
    for split in pairs:
        for more in ({}, {"order": "most"}, {"order": "fewest"}, {"measure": "share"}, {"compare_year": 2023}):
            t = ask(cur, records=records, split=split, **more)
            if t is None or (split == ["neighborhood"] and more.get("order") == "fewest"):  # parks are left out of "fewest", and that is said
                continue
            assert t.outcome == "answered", (split, more, t.answer)
            cols = [c for c in t.table["rows"][0] if c in ("complaints", "arrests", "shooting_incidents", "people_shot") or c.startswith("later_") and c != "later_period"]
            assert add_up(t, cols[0]) == want, (split, more)
            if more.get("compare_year"):
                assert add_up(t, cols[0].replace("later_", "earlier_")) == before, split
            if "measure" in more:
                assert abs(sum(float(r["share_pct"]) for r in t.table["rows"]) - 100) <= 0.05 * len(t.table["rows"]) + 0.01
            assert all(r[d] is not None for r in t.table["rows"] for d in split), split
            seen.add((split[0], bool({r[split[0]] for r in t.table["rows"]} & set(UNRECORDED))))
    assert ("borough", True) in seen and not any(x in seen for x in (("month", True), ("year", True), ("hour", True)))


@pytest.mark.parametrize("split, column", [("borough", '"BOROUGH"'), ("precinct", '"PRECINCT"'), ("neighborhood", '"NTA_CODE"'), ("law_category", '"LAW_CATEGORY"')])
def test_the_unrecorded_row_holds_exactly_those_records_and_comes_last(cur, split, column):
    extra = " OR \"PRECINCT\" = 999" if split == "precinct" else ""
    for order in (None, "most", "fewest"):
        t = ask(cur, split=[split], order=order)
        rows = t.table["rows"]
        assert rows[-1] == {split: "Not recorded", "complaints": total(cur, "complaints", f"({column} IS NULL{extra})")}
        assert [r[split] for r in rows].count("Not recorded") == 1
        values = [r["complaints"] for r in rows[:-1]]
        if order:
            assert values == sorted(values, reverse=order == "most")


def test_unrecorded_is_never_named_as_the_highest_or_the_lowest(cur):
    for records, split in (("complaints", "borough"), ("complaints", "law_category"), ("arrests", "sex"), ("victims", "race"), ("suspects", "age_group"), ("arrests", "precinct")):
        for more in ({}, {"order": "most"}, {"order": "fewest"}, {"measure": "share"}, {"compare_year": 2023}, {"order": "fewest", "rows": 1}):
            t = ask(cur, records=records, split=[split], **more)
            first = t.answer.split("\n")[0 if "compare_year" not in more else 1]
            named = [r[split] for r in t.table["rows"] if r[split] not in UNRECORDED]
            if not named and "compare_year" in more:
                continue
            if not named:  # the made-up victims have no race at all
                assert "do not hold this breakdown" in first
            elif len(named) > 1 or more.get("rows") == 1:
                assert not any(u in first for u in UNRECORDED), (records, split, more, first)
            assert "None" not in t.answer
            if "rows" not in more and len(t.table["rows"]) < 12:
                assert any(u.lower() in t.answer.lower() for u in UNRECORDED), t.answer  # and it is said


def test_an_area_list_inside_an_area_accounts_for_its_records(cur):
    """A precinct's neighborhoods, a borough's precincts: those of the area without a smaller area too."""
    t = ask(cur, areas=sweep.a(("precinct", 75)), split=["neighborhood"])
    assert add_up(t, "complaints") == total(cur, "complaints", '"PRECINCT" = 75')
    t = ask(cur, areas=sweep.a(("borough", "Queens")), split=["precinct"])
    lost = total(cur, "complaints", '"BOROUGH" = \'Queens\' AND "PRECINCT" IS NULL')
    assert lost and next(r["complaints"] for r in t.table["rows"] if r["precinct"] == "Not recorded") == lost
    inside = total(cur, "complaints", '"PRECINCT" IN (SELECT precinct_id FROM precinct_names WHERE borough = \'Queens\')')
    assert add_up(t, "complaints") == inside + lost
    assert "name an area but no borough" in t.answer  # why it can differ from the borough's own figure


def test_places_left_out_and_named_lists(cur):
    t = ask(cur, left_out=sweep.a(("borough", "Queens")), split=["borough"])
    assert add_up(t, "complaints") == total(cur, "complaints", '"BOROUGH" IS DISTINCT FROM \'Queens\'')
    t = ask(cur, areas=sweep.a(("borough", "Queens"), ("borough", "Bronx")), split=["borough"])
    assert {r["borough"] for r in t.table["rows"]} == {"Queens", "Bronx"}


def test_arrests_per_100_complaints_keeps_every_record_and_gives_no_ratio_without_a_borough(cur):
    for split in ("borough", "crime_type", "year"):
        t = ask(cur, records="arrests", measure="arrests_per_100", split=[split])
        assert (add_up(t, "arrests"), add_up(t, "complaints")) == (total(cur, "arrests"), total(cur, "complaints")), split
        row = next((r for r in t.table["rows"] if r[split] in UNRECORDED), None)
        assert (row is None) == (split == "year") and (row is None or row["arrests_per_100_complaints"] is None)
        assert "None" not in t.answer


def test_a_rate_by_area_says_what_is_in_no_row(cur):
    for more in ({}, {"compare_year": 2023}):
        t = ask(cur, measure="rate", split=["borough"], **more)
        assert "Not recorded" not in {r["borough"] for r in t.table["rows"]} and "no recorded borough are in no row" in t.answer


@pytest.mark.parametrize("records", ["victims", "suspects"])
def test_no_records_is_zero_and_never_none(cur, records):
    """Precincts 75 and 114 have no victims or suspects in the made-up records, precinct 40 has."""
    at = sweep.a(("precinct", 75))
    t = ask(cur, records=records, areas=at)
    assert t.table["rows"] == [{"complaints": 0}] and t.answer.startswith("There were 0 ")
    t = ask(cur, records=records, areas=at, compare_year=2023)
    assert (t.table["rows"][0]["earlier_complaints"], t.table["rows"][0]["later_complaints"], t.table["rows"][0]["percent_change"]) == (0, 0, None)
    assert "stayed the same, at 0" in t.answer
    t = ask(cur, records=records, areas=sweep.a(("precinct", 75), ("precinct", 40), ("precinct", 114)), compare_year=2023)
    assert "None" not in t.answer and "can't be compared" not in t.answer and "no figure" not in t.answer
    assert sorted(r["later_complaints"] for r in t.table["rows"])[:2] == [0, 0] and t.status == "composed"
    assert t.answer.count("stayed the same, at 0") == 2 and "40th Precinct: fell from" in t.answer


def test_a_figure_outside_the_data_is_no_figure_not_zero():
    """A period before or after the records has no figure. It is never shown as 0 or as None."""
    assert evidence._fmt(None) == "no figure" and evidence._fmt(0) == "0"
    ev = evidence.Evidence(question="q", intent="data", dataset="complaints", query="SELECT", query_language="sql", period="2005-01-01 to 2006-12-31",
                           columns=["earlier_period", "earlier_complaints", "later_period", "later_complaints", "percent_change"],
                           rows=[{"earlier_period": "2005-01-01 to 2005-12-31", "earlier_complaints": None, "later_period": "2006-01-01 to 2006-12-31",
                                  "later_complaints": 12, "percent_change": None}], row_count=1, semantics={"columns": {}})
    said = factual._moved(factual._Ctx(ev, {}, False), 0, "earlier_complaints", "later_complaints", "percent_change")
    assert "can't be compared, because there is no figure in 2005" in said and "None" not in said


def test_a_later_question_never_takes_not_recorded_for_a_place():
    rows = [{"borough": "Queens", "complaints": 5}, {"borough": "Not recorded", "complaints": 3}]
    assert agent._shown({"dimensions": ["borough"]}, ["borough", "complaints"], rows)["names"] == ["Queens"]


def test_several_places_compared_are_each_said_in_words(cur):
    t = ask(cur, areas=sweep.a(("precinct", 75), ("precinct", 40)), compare_year=2023)
    assert t.status == "composed" and "Here are the exact figures" not in t.answer
    for r in t.table["rows"]:
        assert f"{r['later_complaints']:,} in 2024" in t.answer


@pytest.fixture
def gone(cur):
    """Records that are missing for one test only."""
    cur.execute("SAVEPOINT missing")
    yield cur
    cur.execute("ROLLBACK TO missing")


def test_a_group_with_arrests_and_no_complaints_keeps_its_arrests(gone):
    gone.execute("DELETE FROM crime_incidents WHERE \"BOROUGH\" = 'Staten Island' AND \"YEAR\" = 2024")
    t = ask(gone, records="arrests", measure="arrests_per_100", split=["borough"])
    row = next(r for r in t.table["rows"] if r["borough"] == "Staten Island")
    assert row["arrests"] == total(gone, "arrests", "\"BOROUGH\" = 'Staten Island'") > 0
    assert (row["complaints"], row["arrests_per_100_complaints"]) == (0, None) and "None" not in t.answer


def test_a_group_with_no_records_in_one_of_the_years_is_zero_there(gone):
    gone.execute("DELETE FROM crime_incidents WHERE \"CRIME_TYPE_CLEAN\" = 'Robbery' AND \"YEAR\" = 2023")
    now = total(gone, "complaints", "\"CRIME_TYPE_CLEAN\" = 'Robbery'")
    for more in ({"split": ["crime_type"]}, {"split": ["law_category"], "crimes": ["Robbery"]}, {"crimes": ["Robbery"]}):
        t = ask(gone, compare_year=2023, **more)
        rows = [r for r in t.table["rows"] if r.get("crime_type", "Robbery") == "Robbery"]
        assert {r["earlier_complaints"] for r in rows} == {0} and sum(r["later_complaints"] for r in rows) == now > 0
        assert all(r["percent_change"] is None for r in rows) and "None" not in t.answer


def test_a_share_with_no_such_records_is_zero_percent(gone):
    """Also where the records are summed, not counted: a sum over nothing is not a number by itself."""
    gone.execute("DELETE FROM crime_incidents WHERE \"CRIME_TYPE_CLEAN\" = 'Robbery' AND \"YEAR\" = 2024 AND \"BOROUGH\" = 'Queens'")
    gone.execute("UPDATE complaint_demographics SET sex = 'Male' WHERE precinct = 40 AND year = 2024")
    year = {"metric": "share", "time_start": "2024-01-01", "time_end": "2024-12-31"}
    for q, plan in (("What percentage of crimes in Queens in 2024 were robberies?", {"crime_types": ["Robbery"], "places": ["Queens"]}),
                    ("What percentage of victims in the 40th Precinct in 2024 were women?", {"dataset": "demographics", "about_people": True, "role": "victim", "sex": "Female", "places": ["40th Precinct"]})):
        t = pipeline.converse(gone, [(q, {**plan, **year})])[0]
        assert t.outcome == "answered" and float(t.table["rows"][0]["share_pct"]) == 0 and "None" not in t.answer, t.answer


def test_the_unrecorded_row_is_said_once_and_without_a_rank(gone):
    cur = gone
    for rows in (3, 2):  # with three the list says it, with two a sentence does
        t = ask(cur, records="arrests", split=["sex"])
        lost = next(r["arrests"] for r in t.table["rows"] if r["sex"] in UNRECORDED)
        assert len(t.table["rows"]) == rows and t.answer.count(f"Other or not recorded: {lost:,}") == 1, t.answer
        cur.execute("DELETE FROM arrests WHERE \"PERP_SEX\" = 'F'")
    t = ask(cur, split=["borough"], order="most")
    last = t.table["rows"][-1]["complaints"]
    assert f"\n- Not recorded: {last:,}" in t.answer and "1. " in t.answer and "6. " not in t.answer


def test_the_plain_list_says_not_defined_for_a_percent_of_nothing():
    ev = evidence.Evidence(question="q", intent="data", dataset="complaints", query="SELECT", query_language="sql", columns=["precinct", "earlier_complaints", "later_complaints", "percent_change"],
                           rows=[{"precinct": "75th Precinct", "earlier_complaints": 0, "later_complaints": None, "percent_change": None}], row_count=1, semantics={"columns": {}})
    said = evidence.data_only_answer(ev)
    assert "percent change: not defined" in said and "later complaints: no figure" in said and "None" not in said


def test_not_recorded_is_never_the_one_place_a_ranking_found():
    plan = {"dimensions": ["borough"], "sort": "desc"}
    for name, want in (("Not recorded", None), ("Queens", {"kind": "borough", "name": "Queens"})):
        assert agent._top({}, plan, ["borough", "complaints"], [{"borough": name, "complaints": 3}]) == want
