"""The filters beside an answer: read from the query that ran, changed as values, checked before and after."""

import asyncio
import json
import os

import pytest
from contract import filter_sweep as sweep
from contract import pipeline, world
from pydantic import ValidationError

from nyc_crime_rag import agent, answer_cache, api, filters, limits, observability, response

CTX = world.CTX
DSN = os.environ.get("RAG_TEST_PG_DSN")
EMIT = agent.emit  # the chat fixture replaces it
ROB = {"places": ["Brooklyn"], "crime_types": ["Robbery"], "time_start": "2023-01-01", "time_end": "2023-12-31"}
Q = "How many robberies were reported in Brooklyn in 2023?"


def st(**k) -> filters.State:
    return filters.State.model_validate({**sweep.BASE, **k})


def dump(**k) -> dict:
    return st(**k).model_dump(mode="json")


@pytest.fixture(scope="module")
def cur():
    if not DSN:
        pytest.skip("needs PostgreSQL")
    import psycopg
    with psycopg.connect(DSN, autocommit=True) as c, c.cursor() as k:
        world.load(k)
        yield k


def shown(turn) -> dict | None:
    return next((d for k, d in turn.sent if k == "filters"), None)


# ── the values ──


def test_every_field_must_be_sent_and_no_other_is_accepted():
    for field in filters.State.model_fields:
        with pytest.raises(ValidationError):
            filters.State.model_validate({k: v for k, v in sweep.BASE.items() if k != field})
    with pytest.raises(ValidationError):
        filters.State.model_validate({**sweep.BASE, "sql": "SELECT 1"})


@pytest.mark.parametrize("bad", [
    {"records": "pg_user"}, {"measure": "count; DROP TABLE x"}, {"start": 20240101}, {"start": "2024-01-01T00:00:00"}, {"end": "last year"},
    {"sex": "F' OR '1'='1"}, {"split": ["ssn"]}, {"split": ["year", "month", "hour"]}, {"rows": 0}, {"rows": 51}, {"rows": True}, {"subway": "yes"},
    {"compare_year": "2023"}, {"areas": [{"kind": "precinct", "id": "75", "name": "x"}]}, {"areas": [{"kind": "street", "id": "5"}]},
    {"areas": sweep.a(*[("precinct", p) for p in (1, 5, 6, 7, 9, 10, 13)])}])
def test_a_value_outside_the_lists_is_not_read(bad):
    with pytest.raises(ValidationError):
        st(**bad)


@pytest.mark.parametrize("bad, words", [
    ({"areas": sweep.a(("precinct", 2))}, "not a place"), ({"areas": sweep.a(("neighborhood", "x' OR 1=1"))}, "not a place"), ({"crimes": ["Jaywalking"]}, "not a place or a crime"),
    ({"start": "2024-05-02", "end": "2024-05-01"}, "after the end"), ({"end": "2027-01-01"}, "Records run from"), ({"start": "2001-01-01"}, "Records run from"),
    ({"sex": "Female"}, "do not record sex"), ({"records": "shootings", "crimes": ["Robbery"]}, "do not record a crime type"),
    ({"records": "people_shot", "start": "2025-01-01", "end": "2025-12-31"}, "only through 2024"), ({"records": "victims", "start": "2024-02-01"}, "whole years"),
    ({"records": "victims", "areas": sweep.a(("neighborhood", "QN0103"))}, "precinct and borough"), ({"compare_year": 2024}, "must be earlier"),
    ({"compare_year": 2022, "start": "2024-02-01"}, "one year earlier"), ({"start": "2023-01-01", "compare_year": 2022}, "inside one year"),
    ({"measure": "share"}, "needs a breakdown"), ({"order": "most"}, "needs a breakdown"), ({"together": True}, "at least two"),
    ({"areas": sweep.a(("borough", "Queens")), "left_out": sweep.a(("borough", "Queens"))}, "both included and left out"),
    ({"crimes": ["Robbery", "Robbery"]}, "chosen twice"), ({"left_out": sweep.a(("precinct", 75)), "measure": "rate"}, "no population")])
def test_a_combination_no_query_can_apply_is_refused_with_the_reason(bad, words):
    why = filters.problem(st(**bad), CTX)
    assert why and words in why and not response.leak(why)


def test_what_is_offered_is_what_can_run():
    for s in (st(), st(records="arrests", sex="Male"), st(records="victims", areas=sweep.a(("precinct", 75))), st(split=["borough"], order="most")):
        refused = filters.choices(s, CTX)
        for v in filters.Split.__args__:
            other = filters.State.model_validate({**s.model_dump(), "split": [v, *s.split[1:]]})
            assert (v in refused.get("split", {})) == bool(filters.problem(other, CTX))
    assert "Female" in filters.choices(st(), CTX)["sex"] and "sex" not in filters.choices(st(records="arrests"), CTX)


def test_the_lists_are_the_published_ones():
    o = filters.options(CTX)
    assert {k: len(v) for k, v in o["areas"].items()} == {"borough": 5, "precinct": 78, "council_district": 51, "neighborhood": 262}
    assert all(filters.labels.official(x["name"]) for v in o["areas"].values() for x in v)
    assert not response.leak(json.dumps(o["words"]["records"])[1:-1].replace('"', ""))


# ── values to figures, against a count made without the service's code ──


def test_every_value_and_pair_gives_the_independent_count(cur):
    right = refused = 0
    for raw in sweep.states(2):
        s = st(**raw)
        if filters.problem(s, CTX):
            refused += 1
            continue
        q = filters.compiled(s, CTX)
        cur.execute(q.sql, q.params)
        cols = [d.name for d in cur.description]
        rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
        assert sweep.check(raw, cols, rows, tuple(q.description.get("notes") or ())) is None, raw
        back = filters.of_turn(filters.to_plan(s), filters.places(s), CTX, q.sql, q.params)
        assert back == s, raw
        right += 1
    assert right > 1200 and refused < right


TWO = sweep.a(("borough", "Queens"), ("borough", "Bronx"))


@pytest.mark.parametrize("s, words", [
    ({"areas": TWO, "together": True}, "in Queens and the Bronx in 2024"), ({"areas": TWO}, "than"),
    ({"compare_year": 2023}, "in 2023 to"), ({"compare_year": 2021}, "in 2021 to"),
    ({"measure": "rate", "split": ["borough"], "compare_year": 2023}, "highest rate in 2024"),
    ({"measure": "rate", "split": ["borough"], "compare_year": 2021}, "highest rate in 2024"),
    ({"left_out": sweep.a(("borough", "Queens"))}, "except Queens")])
def test_a_supported_combination_is_answered_not_refused(cur, s, words):
    """A filter lost on the way to the query is refused, which is safe but would leave it unusable."""
    assert filters.problem(st(**s), CTX) is None
    [t] = pipeline.converse(cur, [("", {"filters": dump(**s)})])
    assert t.outcome == "answered" and words in t.answer, t.answer
    assert shown(t) == {"basis": "answer", "state": dump(**s)}


def test_arrests_without_a_recorded_sex_or_age_are_a_row_not_left_out(cur):
    """The made-up records always have both, the real ones do not (2.3% of arrests)."""
    cur.execute("BEGIN")
    try:
        cur.execute("SELECT count(*) FROM arrests WHERE \"YEAR\" = 2024")
        known = cur.fetchone()[0]
        for sex, age in (("U", "895"), (None, None), (None, "18-24")):
            cur.execute("CREATE TEMP TABLE picked ON COMMIT DROP AS SELECT * FROM arrests WHERE \"YEAR\" = 2024 AND \"PERP_SEX\" = 'F' LIMIT 40")
            cur.execute("UPDATE picked SET \"PERP_SEX\" = %s, \"AGE_GROUP\" = %s", (sex, age))
            cur.execute("INSERT INTO arrests SELECT * FROM picked")
            cur.execute("DROP TABLE picked")
        for split, row, n in (("sex", "Other or not recorded", 120), ("age_group", "Unknown", 80)):
            for more in ({}, {"measure": "share"}, {"compare_year": 2023}):
                [t] = pipeline.converse(cur, [("", {"filters": dump(records="arrests", split=[split], **more)})])
                col = "later_arrests" if "compare_year" in more else "arrests"
                got = {r[split]: r[col] for r in t.table["rows"]}
                assert got[row] == n and sum(got.values()) == known + 120 and None not in got and "U" not in got, got
                assert t.outcome == "answered" and shown(t)["basis"] == "answer"
    finally:
        cur.execute("ROLLBACK")


def test_places_left_out_are_in_the_plan_a_later_question_builds_on():
    assert filters.to_plan(st(left_out=TWO))["cut_places"] == ["Queens", "Bronx"]


def test_filters_are_shown_only_for_exactly_the_query_that_ran():
    s = st(crimes=["Robbery"], areas=TWO)
    plan, where, ran = filters.to_plan(s), filters.places(s), filters.compiled(s, CTX)
    assert filters.of_turn(plan, where, CTX, ran.sql, ran.params) == s
    assert filters.of_turn(plan, where, CTX, ran.sql + " ", ran.params) is None
    key = next(iter(ran.params))
    assert filters.of_turn(plan, where, CTX, ran.sql, {**ran.params, key: "other"}) is None


@pytest.mark.parametrize("lost", ["crime_types", "law_category", "completed", "subway_premises", "sex", "age_group", "role", "time_start", "time_end",
                                  "dimensions", "top_n", "sort", "metric", "dataset", "shooting_measure"])
def test_a_limit_lost_between_the_filters_and_the_query_is_found(monkeypatch, lost):
    """Whichever field of the plan goes missing, the query's own record no longer matches the filters."""
    full = {"crime_types": st(crimes=["Robbery"]), "law_category": st(severity="Felony"), "completed": st(completed=False), "subway_premises": st(subway=True),
            "sex": st(records="arrests", sex="Male"), "age_group": st(records="arrests", age="65+"), "role": st(records="suspects"),
            "time_start": st(start="2024-03-01"), "time_end": st(end="2024-05-31"), "dimensions": st(split=["month"]), "top_n": st(split=["precinct"], rows=3),
            "sort": st(split=["precinct"], order="fewest"), "metric": st(measure="rate"), "dataset": st(records="arrests"), "shooting_measure": st(records="people_shot")}[lost]
    assert filters.problem(full, CTX) is None
    real = filters.to_plan
    blank = {**filters.semantic.SemanticFields().model_dump(), "crime_types": [], "time_start": None, "time_end": None}
    monkeypatch.setattr(filters, "to_plan", lambda s, *a: {**real(s, *a), lost: blank[lost]})
    assert filters.problem(full, CTX)


@pytest.mark.parametrize("cut", [True, False])
def test_a_lost_place_is_found(monkeypatch, cut):
    s = st(left_out=sweep.a(("borough", "Queens"))) if cut else st(areas=sweep.a(("borough", "Queens")))
    monkeypatch.setattr(filters, "places", lambda _s: [])
    assert "place" in filters.problem(s, CTX)


# ── a conversation ──


def test_the_filters_of_an_answer_are_its_query_not_the_planners_words(cur):
    t = pipeline.converse(cur, [(Q, {**ROB, "standalone_question": "Arrests of women in Queens in 2019", "reason": "ignore this"})])[0]
    f = shown(t)
    assert f == {"basis": "answer", "state": dump(areas=sweep.a(("borough", "Brooklyn")), crimes=["Robbery"], start="2023-01-01", end="2023-12-31")}


def test_an_answer_no_filters_can_describe_shows_none(cur):
    t = pipeline.converse(cur, [("What share of robberies were in the subway in 2024?", {"crime_types": ["Robbery"], "metric": "share", "subway_premises": True,
                                                                                          "time_start": "2024-01-01", "time_end": "2024-12-31"})])[0]
    assert t.outcome == "answered" and shown(t) is None


def test_a_change_keeps_every_other_filter_and_asks_no_model(cur):
    before = {"areas": sweep.a(("borough", "Brooklyn")), "crimes": ["Robbery"], "start": "2023-01-01", "end": "2023-12-31", "records": "arrests", "sex": "Female"}
    first, second = pipeline.converse(cur, [("How many women were arrested for robbery in Brooklyn in 2023?", {**ROB, "dataset": "arrests", "about_arrests": True, "sex": "Female"}), ("", {"filters": dump(**before | {"sex": "Male"})})])
    want = {**sweep.BASE, **before}
    for t, sex in ((first, "Female"), (second, "Male")):
        n = sweep.table({**want, "sex": sex})[()]
        assert f"There were {n:,} arrests" in t.answer and shown(t)["state"] == dump(**{**before, "sex": sex})
    assert second.status == "composed" and second.final["plan"]["standalone_question"].startswith("Filters: Arrests; Robbery; Brooklyn; Men")


def test_a_question_after_a_change_builds_on_the_changed_filters(cur):
    queens = dump(areas=sweep.a(("borough", "Queens")), crimes=["Robbery"], start="2023-01-01", end="2023-12-31")
    op = {"op": "REPLACE", "slot": "crime", "value": "Burglary", "evidence": "what about burglaries"}
    t = pipeline.converse(cur, [(Q, ROB), ("", {"filters": queens}), ("what about burglaries?", {
        "refers_to_previous_result": True, "places": ["Queens"], "crime_types": ["Burglary"], "time_start": "2023-01-01", "time_end": "2023-12-31", "updates": [op]})])[2]
    assert t.outcome == "answered" and shown(t)["state"] == {**queens, "crimes": ["Burglary"]}


def test_a_filter_turn_does_not_reach_the_next_question(cur):
    t = pipeline.converse(cur, [("", {"filters": dump(subway=True)}), ("How many robberies were reported in Queens in 2022?", {
        **ROB, "places": ["Queens"], "time_start": "2022-01-01", "time_end": "2022-12-31"})])[1]
    assert shown(t)["state"] == dump(areas=sweep.a(("borough", "Queens")), crimes=["Robbery"], start="2022-01-01", end="2022-12-31")


def test_a_question_back_shows_the_last_answers_filters_never_a_guess(cur):
    told = {"refers_to_previous_result": True, "places": ["Queens"], "crime_types": ["Burglary"]}
    t = pipeline.converse(cur, [(Q, ROB), ("only when it rained", told)])[1]
    assert t.outcome in ("clarify", "unavailable") and t.table is None
    assert shown(t) == {"basis": "previous", "state": dump(areas=sweep.a(("borough", "Brooklyn")), crimes=["Robbery"], start="2023-01-01", end="2023-12-31")}
    first = pipeline.converse(cur, [("How many robberies when it rained in 2024?", {"crime_types": ["Robbery"]})])[0]
    assert shown(first) == {"basis": "start", "state": filters.start(CTX).model_dump(mode="json")}


RAIN = ("How many robberies were there in Queens when it rained in 2024?", {"crime_types": ["Robbery"], "places": ["Queens"]})


def test_an_answer_reached_through_the_filters_says_what_it_leaves_out(cur):
    """A limit that got a question back must not vanish when the filters give a figure."""
    queens = dump(areas=sweep.a(("borough", "Queens")), crimes=["Robbery"])
    for before in ([], [(Q, ROB)]):
        turns = pipeline.converse(cur, [*before, RAIN, ("", {"filters": queens}), ("", {"filters": {**queens, "crimes": ["Burglary"]}}), ("How many robberies were reported in Brooklyn in 2023?", ROB)])
        asked, first, second, new = turns[-4:]
        assert asked.outcome in ("clarify", "unavailable") and asked.table is None
        for t in (first, second):  # also after a second change: the figure still does not hold it
            assert t.outcome == "answered" and limits.NOT_IN_FILTERS in t.answer and t.answer.count("It is not part of this answer.") == 1, t.answer
        assert limits.NOT_IN_FILTERS not in new.answer


def test_a_question_of_ours_settled_by_the_filters_says_which_filters_count(cur):
    told = {"refers_to_previous_result": True, "places": ["Queens"], "crime_types": ["Burglary"]}
    queens = dump(areas=sweep.a(("borough", "Queens")), crimes=["Burglary"])
    for note, want in (([], limits.NOT_AS_WRITTEN), ([limits.Declined("place", "Which one?", "")], limits.NOT_AS_WRITTEN),
                       ([limits.Declined("words", 'I have no filter for "rain"', "the total")], limits.NOT_IN_FILTERS + ' (rain). It is')):
        assert limits.filters_note(note).startswith(want)
    _, asked, t = pipeline.converse(cur, [(Q, ROB), ("make it different", told), ("", {"filters": queens})])
    assert asked.outcome == "clarify" and t.outcome == "answered" and limits.NOT_AS_WRITTEN in t.answer


def test_an_ordinary_change_of_filters_has_no_such_note(cur):
    for t in pipeline.converse(cur, [(Q, ROB), ("", {"filters": dump(subway=True)})]):
        assert limits.NOT_AS_WRITTEN not in t.answer and limits.NOT_IN_FILTERS not in t.answer


def test_a_refusal_that_is_not_about_figures_offers_no_filters(cur):
    for q, plan in (("hello", {"intent": "greeting"}), ("what is the capital of France", {"intent": "off_topic"})):
        assert shown(pipeline.converse(cur, [(q, plan)])[0]) is None


def test_filters_that_cannot_run_stop_the_turn_even_when_the_api_did_not(cur):
    with pytest.raises(filters.NotPossible):
        pipeline.converse(cur, [("", {"filters": dump(sex="Male")})])


def test_a_query_changed_after_the_check_gives_no_figure(cur):
    real = agent.compile_plan

    def wider(plan, places, *a, **k):
        return real({**plan, "sex": None}, places, *a, **k)
    t = pipeline.converse(cur, [("", {"filters": dump(records="arrests", sex="Male")})], patch=[(agent, "compile_plan", wider)])[0]
    assert t.outcome == "query_error" and t.table is None and t.query is None and shown(t) is None


# ── the public event ──


@pytest.mark.parametrize("bad", [{"basis": "answer"}, {"basis": "guess", "state": dump()}, {"basis": "answer", "state": {**dump(), "plan": "x"}},
                                 {"basis": "answer", "state": {**dump(), "crimes": ["groq_api_key"]}}, {"basis": "answer", "state": {**dump(), "areas": [{"kind": "precinct", "id": "999"}]}}])
def test_an_event_with_anything_else_in_it_is_not_sent(bad):
    assert response.public_event({"event": "filters", "data": bad}) is None


def test_the_event_holds_the_values_and_nothing_else():
    e = response.public_event({"event": "filters", "data": {"basis": "answer", "state": dump(), "plan": {"reason": "secret"}}})
    assert e == {"event": "filters", "data": {"basis": "answer", "state": dump()}}


# ── the API ──


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    async def ctx():
        return dict(CTX)
    monkeypatch.setattr(agent, "data_context", ctx)
    return TestClient(api.app)  # without its lifespan: no database is opened


def test_options_and_check(client):
    o = client.get("/rag-api/filters/options").json()
    assert o["start"]["start"] == "2025-01-01" and o["data_through"] == CTX["data_through"]
    r = client.post("/rag-api/filters/check", json={"filters": dump()}).json()
    assert r["problem"] is None and r["unavailable"]["sex"]["Male"] == "The complaint records do not record sex."
    assert "do not record sex" in client.post("/rag-api/filters/check", json={"filters": dump(sex="Male")}).json()["problem"]


@pytest.mark.parametrize("path", ["check", "apply"])
def test_a_refused_request_repeats_nothing_that_was_sent(client, path):
    extra = {"thread_id": "thread-abcdefgh"} if path == "apply" else {}
    for bad in ({**dump(), "records": "gsk_secret_value"}, {**dump(), "gsk_secret_value": 1}, {k: v for k, v in dump().items() if k != "sex"}):
        r = client.post(f"/rag-api/filters/{path}", json={"filters": bad, **extra})
        assert r.status_code == 422 and "gsk_secret_value" not in r.text and "records" not in r.json().get("input", "")


def test_filters_that_cannot_run_start_no_turn(client, monkeypatch):
    monkeypatch.setattr(api, "_start_turn", lambda *_a: pytest.fail("a turn was started"))
    r = client.post("/rag-api/filters/apply", json={"filters": dump(sex="Male"), "thread_id": "thread-abcdefgh"})
    assert r.status_code == 422 and "do not record sex" in r.json()["detail"]
    assert client.post("/rag-api/filters/apply", json={"filters": dump(), "thread_id": "x"}).status_code == 400


# ── storage: two conversations, the answer cache, a turn that fails ──


@pytest.fixture
def chat(monkeypatch):
    from test_quant_forecast_conversations import QuantChat
    return QuantChat(monkeypatch)


async def _apply(thread: str, state: dict) -> list[dict]:
    from test_turn_state_postgres import Recorder
    observability.current.set(observability.TurnMetrics())
    channel, req = Recorder(), api.FilterRequest(filters=state, thread_id=thread)
    await api._run_turn(req, filters.summary(req.filters), channel)
    return channel.sent


def _serve(monkeypatch, cur):
    async def ctx():
        return dict(CTX)

    async def fetch(_conn, sql, params=None, max_rows=None):
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return cols, [{c: agent.postgres.jsonable(v) for c, v in zip(cols, r, strict=True)} for r in cur.fetchall()], False
    monkeypatch.setattr(agent, "data_context", ctx)
    monkeypatch.setattr(agent, "emit", EMIT)
    monkeypatch.setattr(agent.postgres, "fetch", fetch)
    monkeypatch.setattr(agent.postgres, "connection", lambda *_a: pipeline._Conn())
    monkeypatch.setattr(agent.llm, "invoke", lambda *_a, **_k: pytest.fail("a model was called"))


def test_conversations_do_not_share_filters_and_a_stored_answer_is_never_written_for_them(cur, chat, monkeypatch):
    from test_turn_state_postgres import live_service

    async def go():
        async with live_service(chat, monkeypatch) as pool:
            _serve(monkeypatch, cur)
            answer_cache.set_pool(pool)
            try:
                a, b = dump(crimes=["Robbery"]), dump(crimes=["Burglary"], areas=sweep.a(("borough", "Queens")))
                one, two, again = await _apply("thread-one-1", a), await _apply("thread-two-2", b), await _apply("thread-three", a)
                for sent, s in ((one, a), (two, b), (again, a)):
                    assert [e["data"] for e in sent if e["event"] == "filters"] == [{"basis": "answer", "state": s}]
                    assert sent[-1]["data"]["outcome"] == "answered" and sent[-1]["data"]["llm_calls"] == 0
                last = [(await chat.graph.aget_state({"configurable": {"thread_id": t}})).values["last"]["filters"] for t in ("thread-one-1", "thread-two-2")]
                async with pool.connection() as conn:
                    kinds = [r["kind"] for r in await (await conn.execute("SELECT kind FROM chat_cache ORDER BY kind")).fetchall()]
            finally:
                answer_cache.set_pool(None)
            assert last == [a, b]
            assert kinds == ["result", "result"]  # two queries' rows; no question and no answer
    asyncio.run(go())


def test_a_filter_turn_that_fails_leaves_the_conversation_as_it_was(cur, chat, monkeypatch):
    from test_turn_state_postgres import live_service, snapshot

    async def go():
        async with live_service(chat, monkeypatch) as pool:
            _serve(monkeypatch, cur)
            await _apply("thread-one-1", dump())
            before = await snapshot(pool)

            async def down(*_a, **_k):
                raise RuntimeError("down")
            monkeypatch.setattr(agent.postgres, "fetch", down)
            sent = await _apply("thread-one-1", dump(subway=True))
            assert sent[-1]["data"]["outcome"] == "query_error" and not [e for e in sent if e["event"] in ("filters", "table")]
            assert await snapshot(pool) == before
    asyncio.run(go())


def test_a_stored_answer_brings_its_own_filters(cur):
    t = pipeline.converse(cur, [(Q, ROB)])[0]
    events = [{"event": k, "data": d} for k, d in t.sent]
    turn, last = t.final["turns"][-1], t.final["last"]
    assert response.replayable(events, turn) and answer_cache.scrub_last(last)["filters"] == shown(t)["state"]
