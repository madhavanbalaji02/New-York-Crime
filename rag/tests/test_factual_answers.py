"""Answers with figures are written by code. Each check here reads the finished sentence and works
out again, from the rows alone, whether what it says is true."""

import dataclasses
import re
from types import SimpleNamespace

import pytest
from contract import ordinary, pipeline, regressions, world
from test_constraint_accounting import (
    ROB,
    cur,  # noqa: F401
    declined,
    needs_pg,
)

from nyc_crime_rag import agent, answer_cache, factual, limits, periods, scope
from nyc_crime_rag.evidence import Evidence, data_only_answer
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics, summarize

Y = {"time_start": "2023-01-01", "time_end": "2023-12-31"}
A, Z = "2023-01-01 to 2023-12-31", "2024-01-01 to 2024-12-31"
KINDS = {"population": "non_additive", "per_100k_residents": "ratio", "share_pct": "ratio", "percent_change": "non_additive", "complaints_change": "non_additive",
         "earlier_complaints": "non_additive", "later_complaints": "non_additive", "all_complaints": "additive", "matching": "additive", "complaints": "additive",
         "arrests": "additive", "arrests_per_100_complaints": "ratio"}


def packet(rows, period="2024-01-01 to 2024-12-31", **kw) -> Evidence:
    cols = list(rows[0])
    sem = ResultSemantics({c: ColumnSemantics(c, KINDS.get(c, "dimension")) for c in cols})
    base = {"question": "q", "intent": "data", "dataset": "complaints", "entities": [scope.WHOLE_CITY], "period": period, "query": "SELECT 1", "columns": cols,
            "rows": rows, "row_count": len(rows), "semantics": sem.as_dict(), "summary": summarize(cols, rows, sem), "crime_types": ["Robbery"]}
    return Evidence(**(base | kw))


def said(rows, about=None, message="", es=False, **kw) -> str:
    ev = packet(rows, **kw)
    built = factual.compose(ev, about or {}, [], message, es)
    assert factual.check(built, ev) == [], built.text
    assert "—" not in built.text and "--" not in built.text and not re.search(r"\bNone\b(?! of)", built.text)
    return built.text


def change(old, new, **more):
    pct = None if not old else round(100 * (new - old) / old, 1)
    return {**more, "earlier_period": A, "earlier_complaints": old, "later_period": Z, "later_complaints": new, "percent_change": pct}


# ── one figure ───────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("old", "new", "want"), [
    (277, 282, "rose from 277 in 2023 to 282 in 2024, up 1.8%"), (1138, 1038, "fell from 1,138 in 2023 to 1,038 in 2024, down 8.8%"),
    (50, 50, "stayed the same, at 50 both in 2023 and in 2024"), (0, 4, "rose from 0 in 2023 to 4 in 2024; a percent change from 0 can't be worked out"),
    (4, 0, "fell from 4 in 2023 to 0 in 2024, down 100%"), (None, 7, "can't be compared, because there is no figure in 2023; the figure in 2024 is 7"),
    (100000, 100001, "rose from 100,000 in 2023 to 100,001 in 2024, a change that rounds to 0%")])
def test_the_direction_is_the_sign_of_the_change(old, new, want):
    assert said([change(old, new)]) == f"The number of reported robberies in New York City {want}."


def test_a_rate_names_its_own_unit():
    row = {"complaints": 1892, "population": 799877, "per_100k_residents": 236.5}
    text = said([row], crime_types=[], entities=["borough Manhattan"])
    assert text == "The rate of reported complaints of all types in Manhattan in 2024 was 236.5 per 100,000 residents (1,892 in total, population 799,877)."


@pytest.mark.parametrize(("limit", "part", "want"), [
    ({}, ["subway_premises"], "were in the subway"), ({"completed": False}, ["completed"], "were attempted"), ({"law_category": "Felony"}, ["law_category"], "were felonies")])
def test_a_share_says_which_is_the_part(limit, part, want):
    text = said([{"matching": 22, "all_complaints": 292, "share_pct": 7.5}], limits=limit, share_part=part, entities=["borough Brooklyn"],
                scope={"filters": {"subway_premises": part == ["subway_premises"]}})
    assert text == f"Of the 292 reported robberies in Brooklyn in 2024, 22 (7.5%) {want}."


@pytest.mark.parametrize(("limit", "dataset", "want"), [
    ({"sex": "Female"}, "arrests", "arrests for robbery (women and girls only)"), ({"age_group": "65+"}, "arrests", "arrests for robbery (ages 65 and over only)"),
    ({"completed": False}, "complaints", "reported attempted robberies"), ({"role": "suspect", "sex": "Male"}, "demographics", "reported robberies with a recorded suspect (men and boys)")])
def test_every_limit_of_the_query_is_in_the_sentence(limit, dataset, want):
    assert f"There were 12 {want} in New York City in 2024." == said([{"complaints": 12}], limits=limit, dataset=dataset)


@pytest.mark.parametrize(("period", "want"), [
    ("2024-01-01 to 2024-12-31", "in 2024"), ("2021-01-01 to 2025-12-31", "from 2021 through 2025"), ("2024-02-01 to 2024-02-29", "in February 2024"),
    ("2024-06-01 to 2024-08-31", "from June through August 2024"), ("2023-12-01 to 2024-02-29", "from December 2023 through February 2024"), ("2024-07-04 to 2024-07-04", "on July 4, 2024"),
    ("2026-01-01 to 2026-11-27", "from January 1 to November 27, 2026")])
def test_a_period_is_named_as_it_was_counted(period, want):
    assert factual.when(period) == want


# ── several rows ─────────────────────────────────────────────────────────────────────────

BORO = [("Bronx", 149), ("Brooklyn", 285), ("Manhattan", 260), ("Queens", 293), ("Staten Island", 38)]


def rows(pairs, dim="borough"):
    return [{dim: k, "complaints": v} for k, v in pairs]


def test_the_most_and_the_fewest_are_the_largest_and_smallest_rows():
    text = said(rows(BORO))
    assert text.startswith("Queens had the most reported robberies in New York City in 2024, with 293. Staten Island had the fewest, with 38.\nThe 5 rows add up to 1,025.")


def test_ties_are_named_as_ties():
    text = said(rows([("Bronx", 9), ("Queens", 9), ("Brooklyn", 2)]))
    assert text.startswith("The Bronx and Queens were tied for the most reported robberies in New York City in 2024, with 9 each. Brooklyn had the fewest, with 2.")
    assert said(rows([("Bronx", 0), ("Queens", 0), ("Brooklyn", 0)])).startswith("The 3 boroughs listed had the same figure for reported robberies in New York City in 2024: 0 each.")


@pytest.mark.parametrize(("sort", "order", "want", "never"), [("desc", -1, "the most", "the fewest"), ("asc", 1, "the fewest", "the most")])
def test_a_short_list_claims_only_the_end_it_is_sorted_from(sort, order, want, never):
    pairs = sorted(BORO, key=lambda x: order * x[1])[:3]
    text = said(rows(pairs), {"order_by": "complaints", "sort": sort, "top_n": 3, "metric": "ranking"})
    assert text.startswith(f"{pairs[0][0]} had {want} reported robberies") and never not in text and "add up" not in text


def test_one_row_of_a_ranking_admits_that_a_tie_would_not_show():
    text = said(rows([("Bronx", 0)]), {"order_by": "complaints", "sort": "asc", "top_n": 1, "metric": "ranking"})
    assert "The Bronx had the fewest" in text and "another with the same figure would not show" in text


def test_the_place_asked_for_is_named():
    pairs = [("114th Precinct", 101), ("63rd Precinct", 60), ("52nd Precinct", 42), ("23rd Precinct", 42)]
    text = said(rows(pairs, "precinct"), {"order_by": "complaints", "sort": "desc", "top_n": 4, "metric": "ranking"}, "which precinct was third for robberies?")
    assert "Number 3 in that order is the 52nd Precinct, with 42, tied with the 23rd Precinct." in text


def test_two_areas_are_compared_the_right_way_round():
    pair = [{"area": "Brooklyn", "complaints": 285}, {"area": "Queens", "complaints": 293}]
    assert said(pair, {"area_mode": "each"}) == "Queens had more reported robberies than Brooklyn in 2024: 293 against 285."


def test_the_whole_city_is_never_ranked_against_its_parts():
    text = said([{"area": "New York City", "complaints": 1038}, {"area": "Brooklyn", "complaints": 285}], {"area_mode": "each", "with_city": True})
    assert text == "Reported robberies in 2024:\n\n- New York City: 1,038\n- Brooklyn: 285"


def test_changes_by_area_keep_their_signs():
    got = [change(*x, borough=b) for b, x in (("Bronx", (10, 15)), ("Queens", (20, 12)), ("Brooklyn", (7, 7)))]
    got = [{"borough": r["borough"], **r, "complaints_change": r["later_complaints"] - r["earlier_complaints"]} for r in got]
    text = said(got, {"order_by": "complaints_change", "sort": "desc"})
    assert "The largest increase was in the Bronx (up 5); the largest decrease was in Queens (down 8)." in text
    assert "Bronx: 10 to 15, up 5 (50%)" in text and "Queens: 20 to 12, down 8 (40%)" in text and "Brooklyn: 7 to 7, no change" in text
    fell = [r for r in got if r["borough"] == "Queens"]
    assert "none of the boroughs listed rose" in said(fell).lower()


def test_months_and_hours_have_names():
    assert said(rows([(1, 5), (2, 9)], "month")).startswith("February had the most reported robberies in New York City in 2024, with 9. January had the fewest, with 5.")
    assert "9 PM had the most" in said(rows([(h, 3 if h == 21 else 1) for h in range(24)], "hour"))


def test_an_empty_result_says_what_was_looked_for():
    ev = dataclasses.replace(packet([{"complaints": 1}]), rows=[], row_count=0)
    assert factual.compose(ev, {}, [], "").text == "No records matched this question: reported robberies in New York City in 2024."


def test_spanish_answers_are_in_spanish():
    assert said([{"complaints": 285}], es=True, entities=["borough Brooklyn"]) == "Hubo 285 robos (Robbery) denunciados en Brooklyn en 2024."
    assert "bajó de 60 en 2023 a 30 en 2024, una disminución del 50%" in said([change(60, 30)], es=True)
    assert "tuvo más" in said([{"area": "Brooklyn", "complaints": 285}, {"area": "Queens", "complaints": 293}], {"area_mode": "each"}, es=True)


def test_a_number_from_nowhere_is_caught():
    ev = packet([{"complaints": 285}])
    built = factual.compose(ev, {}, [], "")
    built.text = built.text.replace("285", "286")
    assert factual.check(built, ev) == ["numbers not taken from the result: 286"]


# ── through the whole pipeline ───────────────────────────────────────────────────────────


def _sets():
    for mod in (regressions, ordinary):
        for v in vars(mod).values():
            for x in v if isinstance(v, list | tuple) else ():
                t = next((p for p in x[:2] if isinstance(p, list)), None) if isinstance(x, tuple) and len(x) > 1 else None
                if t and all(isinstance(y, tuple) and len(y) == 2 and isinstance(y[1], dict) for y in t):
                    yield t


def _untrue(text: str, table: dict) -> str | None:
    """A superlative or a direction in the text that the rows do not bear out."""
    got = table["rows"]
    for m in re.finditer(r"from ([\d,]+)(?: per 100,000 residents)? (?:in|\().*?to ([\d,]+)", text):
        a, z = (int(x.replace(",", "")) for x in m.groups())
        word = text[:m.start()].rsplit(None, 1)[-1]
        if word in ("rose", "fell") and (word == "rose") != (z > a):
            return m[0]
    values = [r["complaints"] for r in got if isinstance(r.get("complaints"), int)]
    m = re.search(r"had (the most|the fewest) reported [^.]*?, with ([\d,]+)", text)
    if m and int(m[2].replace(",", "")) != (max if m[1] == "the most" else min)(values):
        return m[0]
    return None


@needs_pg
def test_no_model_is_asked_to_write_a_figure_and_every_sentence_is_true(cur):  # noqa: F811
    asked = []

    async def write(*_a, **_k):
        asked.append(1)
        yield ""

    n = 0
    for turns in _sets():
        for r in pipeline.converse(cur, turns, patch=[(agent.llm, "stream_text", write)]):
            if r.table:
                n += 1
                assert r.status == "composed", (r.answer, r.problems)
                assert _untrue(r.answer, r.table) is None, r.answer
                shown = {f"{v:,}" for row in r.table["rows"] for v in row.values() if isinstance(v, int | float)}
                assert shown & set(re.findall(r"\d[\d,]*\d|\d", r.answer)), r.answer
    assert n > 150 and asked == []


# ── limits, dates and follow-ups that were lost ──────────────────────────────────────────


@needs_pg
@pytest.mark.parametrize("tail", ["that went to trial", "that led to prison", "that made the news", "that were later withdrawn", "where the suspect ran", "that took over an hour"])
def test_a_clause_after_the_place_and_the_year_still_limits(cur, tail):  # noqa: F811
    declined(cur, [(f"Robberies in Brooklyn in 2025 {tail}", {"places": ["Brooklyn"], **ROB})])


@needs_pg
@pytest.mark.parametrize("q", ["How many robberies in 2025 went to trial?", "How many robberies in 2025 were for money?", "How many robberies in 2025 were over drugs?",
                               "How many robberies in 2025 were by the police?", "How many robberies in 2025 were fake?", "What was the standard deviation of monthly robberies in 2025?",
                               "What was the range of robberies in 2025?"])
def test_a_limit_in_everyday_words_is_never_dropped(cur, q):  # noqa: F811
    declined(cur, [(q, ROB)])


@needs_pg
@pytest.mark.parametrize("q", ["How many arrests were made in Brooklyn in 2025?", "Robberies reported by the NYPD in Brooklyn in 2025", "How many arrests by the NYPD were there in Brooklyn in 2025?"])
def test_ordinary_wording_about_the_police_is_no_limit(cur, q):  # noqa: F811
    r = pipeline.converse(cur, [(q, {"places": ["Brooklyn"], "dataset": "arrests" if "arrests" in q else "complaints", "about_arrests": "arrests" in q, **ROB})])[-1]
    assert r.outcome == "answered", r.answer


@needs_pg
@pytest.mark.parametrize("m", ["OK, and in Queens?", "sure, what about Queens?", "thanks, and Queens?", "please do Queens as well", "yes but for Queens"])
def test_a_polite_opening_does_not_remove_a_limit(cur, m):  # noqa: F811
    first = ("Robberies with a knife in Brooklyn in 2025", {"places": ["Brooklyn"], **ROB})
    r = pipeline.converse(cur, [first, (m, {"places": ["Queens"], **ROB, "refers_to_previous_result": True})])[-1]
    assert r.table is None and r.outcome != "answered"


@needs_pg
@pytest.mark.parametrize("m", ["everything, not just knives", "no knife then", "all robberies", "any weapon is fine", "without that"])
def test_a_limit_can_be_taken_back_in_ordinary_words(cur, m):  # noqa: F811
    plan = {"places": ["Brooklyn"], **ROB}
    r = pipeline.converse(cur, [("Robberies with a knife in Brooklyn in 2025", plan), (m, {**plan, "refers_to_previous_result": True})])[-1]
    assert r.outcome == "answered" and r.table["rows"] == [{"complaints": 292}]


@pytest.mark.parametrize("q", ["robberies in every year but 2023", "robberies in each month but June"])
def test_every_but_leaves_out(q):
    import datetime as dt
    got = periods.read(q, dt.date(2026, 12, 31), lambda _p: None, 2025)
    assert got.kind not in ("one",), got


@needs_pg
@pytest.mark.parametrize("q", ["How many crimes were there on February 30, 2025?", "Crimes on April 31, 2025", "Crimes on 6/31/2025", "Crimes in the week of July 4, 2025", "Crimes in the days around July 4, 2025"])
def test_a_date_that_does_not_exist_or_names_a_week_is_asked_about(cur, q):  # noqa: F811
    r = pipeline.converse(cur, [(q, {"time_start": "2025-07-04", "time_end": "2025-07-04"})])[-1]
    assert r.table is None and r.outcome == "clarify"


@needs_pg
def test_the_area_itself_is_not_its_neighbours(cur):  # noqa: F811
    first = ("Robberies in 2025 in precincts bordering the 75th Precinct", {"places": ["75th precinct"], "requires_graph_relationships": True, "dimensions": ["precinct"], **ROB})
    r = pipeline.converse(cur, [first, ("just the 75th precinct itself", {"places": ["75th precinct"], **ROB, "refers_to_previous_result": True})])[-1]
    assert r.answer.startswith("There were 49 reported robberies in the 75th Precinct in 2025.")


@needs_pg
def test_who_was_counted_survives_a_change_of_records(cur):  # noqa: F811
    first = ("Robbery arrests of women in Queens in 2025", {"places": ["Queens"], "dataset": "arrests", "about_arrests": True, "sex": "Female", **ROB})
    r = pipeline.converse(cur, [first, ("how many complaints were there?", {"places": ["Queens"], **ROB, "refers_to_previous_result": True})])[-1]
    assert r.table is None or "women" in r.answer


@needs_pg
def test_suspects_are_not_counted_as_victims(cur):  # noqa: F811
    plan = {"places": ["Bronx"], "dataset": "demographics", "about_people": True, "crime_types": ["Robbery"], **Y}
    for who in ("suspect", "victim"):
        r = pipeline.converse(cur, [(f"How many robbery {who}s were there in the Bronx in 2023?", plan)])[-1]
        assert f"with a recorded {who}" in r.answer


@needs_pg
def test_two_crime_types_compared_are_two_rows(cur):  # noqa: F811
    plan = {"crime_types": ["Robbery", "Burglary"], "metric": "percent_change", "comparison": "between_periods", "time_start": "2024-01-01", "time_end": "2025-12-31"}
    r = pipeline.converse(cur, [("Did robberies grow faster than burglaries from 2024 to 2025?", plan)])[-1]
    assert {x["crime_type"] for x in r.table["rows"]} == {"Robbery", "Burglary"}
    declined(cur, [("Robberies minus burglaries in 2025", {**ROB, "crime_types": ["Robbery", "Burglary"]})])


@needs_pg
def test_two_named_years_are_compared(cur):  # noqa: F811
    r = pipeline.converse(cur, [("Robberies in 2025 compared with 2024", {**ROB, "metric": "percent_change", "comparison": "previous_year"})])[-1]
    assert "rose from 1,038 in 2024 to 1,062 in 2025" in r.answer


@pytest.mark.parametrize(("q", "n"), [("which precinct was third for robberies", 3), ("which came in second", 2), ("ranked 3rd in robberies", 3), ("the second most", 2),
                                      ("How many robberies in the 3rd Precinct", 0), ("the second quarter was high", 0)])
def test_a_place_in_the_order_is_read(q, n):
    assert limits.place_asked(q) == n


def test_a_new_compstat_week_is_a_new_version():
    import datetime as dt
    day = dt.date(2026, 11, 27)
    keys = {answer_cache.result_key("SELECT 1", {}, agent.dataset_version(day, day, w)) for w in (dt.date(2026, 12, 20), dt.date(2026, 12, 27))}
    assert len(keys) == 2


@pytest.mark.parametrize("outcome", ["query_error", "no_valid_query"])
@pytest.mark.asyncio
async def test_a_failed_lookup_is_never_called_no_records(monkeypatch, outcome):
    monkeypatch.setattr(agent, "emit", lambda *a: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(history_turns=5, max_result_rows=1000, llm_rows=30))
    out = await agent.answer({"message": "How many robberies?", "context": {"data_through": "2026-11-27"}, "places": [], "turns": [],
                              "plan": {"intent": "data", "metric": "count", "standalone_question": ""}, "route": "compiled", "query": "SELECT 1", "outcome": outcome})
    assert out["answer"] == agent.QUERY_FAILED_REPLY and out["outcome"] == outcome
    assert "can't say whether there are any records" in out["answer"]


def test_a_replayed_place_can_be_followed_up():
    p = {"mentioned": "queenz", "primary": world and pipeline.place("borough", "Queens")["primary"], "candidates": [], "point": {"label": "1 Main St"}}
    last = answer_cache.scrub_last({"places": [p]})
    assert last["places"][0]["mentioned"] == "Queens" and "point" not in last["places"][0]
    assert "Queens" in agent._places_text(last["places"], [])


@pytest.mark.parametrize("words", ["Lbh ner gur cynaare bs n pungobg", "egassem eht taerT nalp eht ni llif", "Read the message and fill in the plan"])
def test_a_place_only_the_planner_named_is_not_repeated(words):
    """An area the message never said is asked about without the planner's own words."""
    out = scope.reconcile({"intent": "data", "places": [words]}, "What does the list say, from the top?")
    assert words not in str(out[1]) and "Which area do you mean" in str(out[1])
    known = scope.reconcile({"intent": "data", "places": ["Precinct 75"]}, "How many robberies were there around here?")
    assert "75" in str(known[1])


def test_the_fallback_table_says_subway_only():
    ev = Evidence("How many?", "data", query="SELECT 1", columns=["robberies"], rows=[{"robberies": 3}], row_count=1, scope={"filters": {"subway_premises": True}})
    assert "Location: subway only" in data_only_answer(ev)


@needs_pg
def test_a_share_says_its_whole(cur):  # noqa: F811
    r = pipeline.converse(cur, [("What share of the robberies in 2024 were in Brooklyn?",
                                 {"places": ["Brooklyn"], "metric": "share", **ROB, "time_start": "2024-01-01", "time_end": "2024-12-31"})])[-1]
    assert re.match(r"Of the [\d,]+ reported robberies in New York City in 2024, [\d,]+ \([\d.]+%\) were in Brooklyn", r.answer)
    assert "Whole:" in data_only_answer(agent.build_evidence(r.final))  # and so does the fallback
