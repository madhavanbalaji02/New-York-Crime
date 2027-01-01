"""Follow-ups that change who is counted ("And men?", "By sex?"), as whole conversations: the real agent
graph, compiler and PostgreSQL, with a scripted planner and no model. Each figure is compared with a
query written by hand here, straight on the raw rows, never with the plan or the SQL that produced it."""

import asyncio
import contextlib
import datetime as dt
import itertools
import os
import random
import re
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver
from plans import BROOKLYN, CTX, QUEENS

from nyc_crime_rag import agent, api, prompts, semantic
from nyc_crime_rag.tools import postgres

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
AGES = ("<18", "18-24", "25-44", "45-64", "65+")
PLACES = {"Brooklyn": BROOKLYN, "Queens": QUEENS}


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    from test_compiled_sql_postgres import SCHEMA
    rnd = random.Random(7)
    arrests, people = [], []
    for year, boro, (kind, cat) in itertools.product((2022, 2023, 2025), PLACES, (("Robbery", "Violent"), ("Burglary", "Property"))):
        for age in (*AGES, None):
            arrests += [(dt.date(year, 6, 1), year, kind, cat, "Felony", boro, 75, "BK0101", 33, age, sex)
                        for sex, k in (("F", 5), ("M", 9), ("U", 2), (None, 2)) for _ in range(rnd.randint(1, k))]
            for role, sex in itertools.product(("victim", "suspect"), ("Female", "Male", "Other or not recorded")):
                people.append((year, kind, cat, 75, boro, role, age or "Unknown", sex, "Unknown", rnd.randint(20, 90)))
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        c.execute(SCHEMA)
        c.executemany("INSERT INTO arrests VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", arrests)
        c.executemany("INSERT INTO complaint_demographics VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", people)
        yield c


_GRAPH, _THREADS = [], itertools.count()


def fakes(mp, cur, now, stored=None):
    """The agent without a model or network: `now` holds the message and the planner's fields. `stored`:
    a dict to use as the store of query results."""

    async def nothing(*_a, **_k):
        return {"examples": [], "glossary": [], "profiles": []}

    async def none(*_a, **_k):
        return None

    async def ctx():
        return dict(CTX)

    async def resolve_place(_run, name):
        return PLACES[name]

    async def fetch(_conn, sql, params=None, max_rows=None):
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return cols, [{c: postgres.jsonable(v) for c, v in zip(cols, r, strict=True)} for r in cur.fetchall()], False

    @contextlib.asynccontextmanager
    async def connection(*_a):
        yield None

    class Model:
        def __init__(self, planner=False):
            self.planner = planner

        def with_structured_output(self, schema, **_k):
            return Model(schema is agent.Plan)

    async def invoke(model, _messages):
        assert model.planner, "a model was asked to write a query"
        return agent.Plan(**({"intent": "data", "standalone_question": now["message"]} | now["plan"]))

    async def stream(*_a):
        yield 'There were 987,654 of them.\n' + prompts.META_MARKER + '\n{"claims": [], "chart": null}'  # rejected: the answer lists the rows

    async def get_result(sql, params, version):
        return (stored or {}).get(agent.answer_cache.result_key(sql, params, version))

    async def put_result(sql, params, version, *result):
        if stored is not None:
            stored[agent.answer_cache.result_key(sql, params, version)] = result

    config = SimpleNamespace(history_turns=5, max_result_rows=1000, llm_rows=30, pg_analytics_db="analytics", answer_diagnostics=False)
    for target, name, value in (
            (agent, "settings", lambda: config), (agent, "data_context", ctx),
            (agent, "_retrieve", nothing), (agent, "aresolve_place", resolve_place), (agent.answer_cache, "get_result", get_result),
            (agent.answer_cache, "put_result", put_result), (agent.postgres, "fetch", fetch), (agent.postgres, "connection", connection),
            (agent.llm, "chat_model", lambda *_a, **_k: Model()), (agent.llm, "invoke", invoke), (agent.llm, "stream_text", stream),
            (agent.resolve, "today_nyc", lambda: dt.date(2026, 12, 8))):
        mp.setattr(target, name, value)


def talk(cur, turns, thread=None, start=None, stored=None):
    """turns: [(message, the planner's fields)]. Any model call but the planner's fails the test."""
    now, sent, out, mp = {}, [], [], pytest.MonkeyPatch()
    fakes(mp, cur, now, stored)
    mp.setattr(agent, "emit", lambda k, d: sent.append((k, d)))

    async def run():
        if not _GRAPH:
            _GRAPH.append(agent.build_graph(MemorySaver()))
        graph = _GRAPH[0]
        config = {"configurable": {"thread_id": thread or f"t{next(_THREADS)}"}, "recursion_limit": 25}
        if start:
            await graph.aupdate_state(config, start, as_node="answer")
        for message, plan in turns:
            now.update(message=message, plan=plan)
            sent.clear()
            f = await graph.ainvoke({"message": message}, config)
            rows = next((d["rows"] for k, d in sent if k == "table"), None)
            out.append(SimpleNamespace(outcome=f["outcome"], answer=f["answer"], rows=rows, last=f.get("last"), plan=f["plan"]))
    try:
        asyncio.run(run())
    finally:
        mp.undo()
    return out


def figures(turn):
    """One number, or {row label(s): number}."""
    assert turn.outcome == "answered" and turn.rows is not None, turn.answer
    rows = [tuple(r.values()) for r in turn.rows]
    return (rows[0][0] or 0) if len(rows) == 1 and len(rows[0]) == 1 else {r[0] if len(r) == 2 else r[:-1]: r[-1] for r in rows}


# ── the reference: plain SQL on the raw rows ──

ARR = 'SELECT {what} FROM arrests WHERE "YEAR" = {year}'
PPL = "SELECT {what} FROM complaint_demographics WHERE role = '{role}' AND year = {year}"


def ref(cur, of, year=2023, where="", by=None):
    if of == "arrests":
        col = {"sex": """CASE "PERP_SEX" WHEN 'F' THEN 'Female' WHEN 'M' THEN 'Male' ELSE 'Other or not recorded' END""",
               "age": """CASE WHEN "AGE_GROUP" IS NULL THEN 'Unknown' ELSE "AGE_GROUP" END"""}
        sql, n = ARR.format(what="{what}", year=year), "count(*)"
        names = {"@boro": '"BOROUGH"', "@type": '"CRIME_TYPE_CLEAN"', "@sex": f"({col['sex']})", "@age": '"AGE_GROUP"'}
    else:
        col = {"sex": "sex", "age": "age_group"}
        sql, n = PPL.format(what="{what}", role=of, year=year), "sum(complaints)"
        names = {"@boro": "borough", "@type": "crime_type_clean", "@sex": "sex", "@age": "age_group"}
    for k, v in names.items():
        where = where.replace(k, v)
    sql += f" AND {where}" if where else ""
    if not by:
        cur.execute(sql.format(what=n))
        return cur.fetchone()[0]
    keys = [col[k] for k in by.split("+")]
    cur.execute(sql.format(what=", ".join([*keys, n])) + " GROUP BY " + ", ".join(keys))
    return {r[0] if len(r) == 2 else r[:-1]: r[-1] for r in cur.fetchall()}


def test_the_reference_tells_every_group_apart(cur):
    seen = [ref(cur, of, y, w) for of in ("arrests", "victim", "suspect") for y in (2022, 2023)
            for w in ("", "@sex = 'Female'", "@sex = 'Male'", "@age = '<18'", "@sex = 'Male' AND @boro = 'Brooklyn'")]
    assert len(set(seen)) == len(seen) and min(seen) > 0


FORMS = [{"dataset": d, "about_arrests": a, "about_people": p} for d, a, p in itertools.product(
    ("arrests", "complaints", "demographics"), (True, False), (True, False)) if d != "complaints" or a or p]
NEITHER = {"dataset": "complaints", "about_arrests": False, "about_people": False}
Y23 = {"time_start": "2023-01-01", "time_end": "2023-12-31"}
F, M = {"sex": "Female"}, {"sex": "Male"}
BASE = "@boro = 'Brooklyn' AND @type = 'Robbery'"
SCOPE = {"places": ["Brooklyn"], "crime_types": ["Robbery"], **Y23}
FIRST = {  # (records, who) -> the opening question and its fields
    ("arrests", "all"): ("How many people were arrested for robbery in Brooklyn in 2023?", SCOPE),
    ("arrests", "women"): ("How many women were arrested for robbery in Brooklyn in 2023?", SCOPE | F),
    ("arrests", "men"): ("How many men were arrested for robbery in Brooklyn in 2023?", SCOPE | M),
    ("arrests", "by sex"): ("People arrested for robbery in Brooklyn in 2023 by sex", SCOPE | {"dimensions": ["sex"]}),
    ("arrests", "young women"): ("How many women under 18 were arrested for robbery in Brooklyn in 2023?", SCOPE | F | {"age_group": "<18"}),
    ("victim", "all"): ("How many robbery victims were there in Brooklyn in 2023?", SCOPE),
    ("victim", "women"): ("How many robbery victims in Brooklyn in 2023 were women?", SCOPE | F),
    ("victim", "men"): ("How many robbery victims in Brooklyn in 2023 were men?", SCOPE | M),
    ("victim", "by sex"): ("Robbery victims in Brooklyn in 2023 by sex", SCOPE | {"dimensions": ["sex"]}),
    ("victim", "young women"): ("How many robbery victims in Brooklyn in 2023 were women under 18?", SCOPE | F | {"age_group": "<18"}),
}
WOMEN, MEN, MINORS = "@sex = 'Female'", "@sex = 'Male'", "@age = '<18'"
FOLLOW = [  # who came first, the follow-ups, and for the last one: extra condition, breakdown, year
    ("women", ["And men?"], MEN, None, 2023), ("men", ["And women?"], WOMEN, None, 2023),
    ("all", ["Only women."], WOMEN, None, 2023), ("men", ["What about women?"], WOMEN, None, 2023),
    ("women", ["And men?", "And women?"], WOMEN, None, 2023),
    ("all", ["By sex?"], "", "sex", 2023), ("women", ["By sex?"], "", "sex", 2023),
    ("women", ["Both men and women."], "", "sex", 2023), ("by sex", ["Only women."], WOMEN, None, 2023),
    ("by sex", ["And men?"], MEN, None, 2023), ("women", ["By sex?", "Only men"], MEN, None, 2023),
    ("all", ["What about people under 18?"], MINORS, None, 2023), ("women", ["What about people under 18?"], MINORS, None, 2023),
    ("women", ["And under 18?"], f"{WOMEN} AND {MINORS}", None, 2023), ("young women", ["And men?"], f"{MEN} AND {MINORS}", None, 2023),
    ("young women", ["By sex?"], MINORS, "sex", 2023), ("women", ["By age group?"], WOMEN, "age", 2023),
    ("by sex", ["By age group?"], "", "age", 2023), ("all", ["By sex and age"], "", "sex+age", 2023),
    ("by sex", ["Under 18?"], MINORS, "sex", 2023), ("women", ["By age group?", "Under 18"], f"{WOMEN} AND {MINORS}", None, 2023),
    ("young women", ["All ages"], WOMEN, None, 2023), ("women", ["All sexes"], "", None, 2023),
    ("women", ["Not just women"], "", None, 2023), ("women", ["Men instead of women"], MEN, None, 2023),
    ("women", ["And men in 2022?"], MEN, None, 2022), ("women", ["By sex in 2022?"], "", "sex", 2022),
    ("all", ["And in 2022?", "Only women"], WOMEN, None, 2022), ("all", ["Women by sex"], WOMEN, "sex", 2023),
    ("women", ["¿Y hombres?"], MEN, None, 2023), ("men", ["Solo mujeres"], WOMEN, None, 2023), ("women", ["¿Por sexo?"], "", "sex", 2023),
    ("all", ["¿Y menores de 18?"], MINORS, None, 2023), ("women", ["¿Y los hombres en 2022?"], MEN, None, 2022),
    ("women", ["Hombres y mujeres"], "", "sex", 2023), ("women", ["And boys?"], f"{MEN} AND {MINORS}", None, 2023),
]


def second(message, wrong):
    """The planner's form for a follow-up. `wrong`: it repeats the old filter and does not say that it
    refers to the previous answer; otherwise it leaves the change to the code."""
    return {"standalone_question": message} | (F | {"refers_to_previous_result": False} if wrong else {"refers_to_previous_result": True})


@needs_pg
@pytest.mark.parametrize("wrong", [False, True], ids=["refers", "slips"])
@pytest.mark.parametrize("form", FORMS, ids=lambda f: "/".join(str(v) for v in f.values()))
@pytest.mark.parametrize("records", ["arrests", "victim"])
def test_the_figure_follows_the_words(cur, records, form, wrong):
    bad = []
    for who, messages, extra, by, year in FOLLOW:
        question, fields = FIRST[records, who]
        out = talk(cur, [(question, fields | form), *((m, second(m, wrong) | form) for m in messages)])
        want = ref(cur, records, year, f"{BASE} AND {extra}" if extra else BASE, by)
        got = figures(out[-1]) if out[-1].outcome == "answered" else out[-1].answer
        if got != want:
            bad.append((question, messages, got, want))
        for t in out:
            assert "987,654" not in t.answer
    assert not bad, bad[:4]


@needs_pg
@pytest.mark.parametrize("form", [*FORMS, NEITHER], ids=lambda f: "/".join(str(v) for v in f.values()))
def test_arrested_suspects_are_arrests_whatever_the_planner_chose(cur, form):
    for q in ("How many robbery suspects were arrested in Brooklyn in 2023?", "How many arrested suspects for robbery were there in Brooklyn in 2023?",
              "¿Cuántos sospechosos fueron arrestados por robo en Brooklyn en 2023?", "Sospechosos detenidos por robo en Brooklyn en 2023"):
        a, b, c = talk(cur, [(q, SCOPE | form | {"role": "suspect"}), ("Only women", second("Only women", False)), ("And male suspects?", second("And male suspects?", False))])
        assert figures(a) == ref(cur, "arrests", where=BASE), q
        assert figures(b) == ref(cur, "arrests", where=f"{BASE} AND {WOMEN}"), q
        assert figures(c) == ref(cur, "arrests", where=f"{BASE} AND {MEN}"), q
    if form == NEITHER:
        return
    for q in ("How many robbery suspects were there in Brooklyn in 2023?", "¿Cuántos sospechosos de robo hubo en Brooklyn en 2023?"):
        a, b = talk(cur, [(q, SCOPE | form), ("And men?", second("And men?", False))])
        assert figures(a) == ref(cur, "suspect", where=BASE), q
        assert figures(b) == ref(cur, "suspect", where=f"{BASE} AND {MEN}"), q


@needs_pg
def test_a_follow_up_can_name_other_records_and_keeps_the_rest(cur):
    q, fields = FIRST["arrests", "women"]
    first = (q, fields | {"dataset": "arrests"})
    out = talk(cur, [first, ("And victims?", second("And victims?", False)), ("And suspects?", second("And suspects?", False)),
                     ("How many were arrested?", second("How many were arrested?", False)), ("And men in Queens?", second("And men in Queens?", False) | {"places": ["Queens"]})])
    assert [figures(t) for t in out] == [
        ref(cur, "arrests", where=f"{BASE} AND {WOMEN}"), ref(cur, "victim", where=f"{BASE} AND {WOMEN}"), ref(cur, "suspect", where=f"{BASE} AND {WOMEN}"),
        ref(cur, "arrests", where=f"{BASE} AND {WOMEN}"), ref(cur, "arrests", where=f"@boro = 'Queens' AND @type = 'Robbery' AND {MEN}")]


@needs_pg
@pytest.mark.parametrize("form", FORMS, ids=lambda f: "/".join(str(v) for v in f.values()))
def test_the_planners_wording_does_not_move_a_conversation_to_other_records(cur, form):
    for records, sentence in (("victim", "How many men were arrested for robbery in Brooklyn in 2023?"), ("arrests", "How many robbery victims in Brooklyn in 2023 were men?")):
        q, fields = FIRST[records, "women"]
        _, t = talk(cur, [(q, fields | form), ("And men?", second("And men?", False) | {"standalone_question": sentence} | form)])
        assert figures(t) == ref(cur, records, where=f"{BASE} AND {MEN}"), records


@needs_pg
def test_unrecorded_sex_and_age_have_a_row_and_nothing_is_lost(cur):
    for records in ("arrests", "victim"):
        q, fields = FIRST[records, "all"]
        form = {"dataset": "arrests" if records == "arrests" else "demographics"}
        total, sexes, ages = (figures(t) for t in talk(cur, [(q, fields | form), ("By sex?", second("By sex?", False)), ("By age group?", second("By age group?", False))]))
        assert sum(sexes.values()) == sum(ages.values()) == total
        assert sexes["Other or not recorded"] > 0 and ages["Unknown"] > 0 and None not in sexes and None not in ages


ASKS = [("arrests", "women", "And not women?", "exclude"), ("arrests", "women", "And people over 40?", "ages"), ("victim", "all", "And teenagers?", "ages"),
        ("arrests", "all", "By race?", "field"), ("victim", "all", "Only Black women", "race"), ("arrests", "all", "And suspects?", "suspects"),
        ("arrests", "all", "And how many victims were arrested?", "link"), ("arrests", "all", "And crimes against women?", "link"),
        ("arrests", "women", "¿Y sin mujeres?", "exclude"), ("victim", "all", "Only women and children", "groups")]


@needs_pg
@pytest.mark.parametrize(("records", "who", "message", "kind"), ASKS)
def test_what_cannot_be_applied_is_asked_and_the_conversation_is_kept(cur, records, who, message, kind):
    q, fields = FIRST[records, who]
    form = {"dataset": "arrests" if records == "arrests" else "demographics"}
    first, asked, after = talk(cur, [(q, fields | form), (message, second(message, False)), ("And men?", second("And men?", False))])
    assert asked.outcome == "clarify" and asked.rows is None and semantic.ask(kind, message) in asked.answer
    assert asked.last == first.last
    assert figures(after) == ref(cur, records, where=f"{BASE} AND {MEN}")


@needs_pg
def test_sex_is_not_guessed_for_records_without_it(cur):
    for fields, kind in (({"dataset": "complaints"}, "who"), ({"dataset": "shootings", "other_dataset": True}, "field")):
        last = {"semantic": semantic.normalize(semantic.SemanticFields().model_dump() | SCOPE | {"intent": "data", "standalone_question": "x"} | fields, "x"), "places": [BROOKLYN]}
        [t] = talk(cur, [("And women?", second("And women?", False))], start={"last": last, "turns": []})
        assert t.outcome == "clarify" and semantic.ask(kind, "And women?") in t.answer


@needs_pg
def test_part_of_a_year_is_not_answered_with_the_whole_year_of_victims(cur):
    half = {"time_start": "2023-01-01", "time_end": "2023-06-30"}
    q = "How many people were arrested for robbery in Brooklyn from January to June 2023?"
    _, t = talk(cur, [(q, SCOPE | half | {"dataset": "arrests"}), ("And victims?", second("And victims?", False))])
    assert t.outcome == "clarify" and semantic.ask("years", "And victims?") in t.answer


@needs_pg
def test_a_conversation_begun_before_the_fix_is_corrected(cur):
    old = {"intent": "data", "dataset": "demographics", "metric": "count", "dimensions": [], "about_people": True, "about_arrests": True, "comparison": "none",
           "time_grain": "none", "standalone_question": FIRST["arrests", "women"][0], **SCOPE, **F}
    [t] = talk(cur, [("And men?", second("And men?", False))], start={"last": {"semantic": old, "places": [BROOKLYN]}, "turns": []})
    assert figures(t) == ref(cur, "arrests", where=f"{BASE} AND {MEN}")


@needs_pg
def test_two_conversations_do_not_share_who_is_counted(cur):
    for thread, who in (("a", "women"), ("b", "men")):
        q, fields = FIRST["arrests", who]
        talk(cur, [(q, fields | {"dataset": "arrests"})], thread)
    [a] = talk(cur, [("And in 2022?", second("And in 2022?", False))], "a")
    [b] = talk(cur, [("And in 2022?", second("And in 2022?", False))], "b")
    assert (figures(a), figures(b)) == tuple(ref(cur, "arrests", 2022, f"{BASE} AND {s}") for s in (WOMEN, MEN))


@needs_pg
def test_stored_query_results_are_not_shared_between_sexes(cur):
    q, fields = FIRST["arrests", "women"]
    turns = [(q, fields | {"dataset": "arrests"}), *((m, second(m, False)) for m in ("And men?", "By sex?", "And women?"))]
    stored = {}
    want = [ref(cur, "arrests", where=f"{BASE} AND {WOMEN}"), ref(cur, "arrests", where=f"{BASE} AND {MEN}"), ref(cur, "arrests", where=BASE, by="sex")]
    for _ in range(2):  # the second time from the store
        assert [figures(t) for t in talk(cur, turns, stored=stored)] == [*want, want[0]]
    assert len(stored) == 3


@needs_pg
@pytest.mark.asyncio
async def test_a_follow_up_to_a_stored_answer_and_after_a_restart(cur, monkeypatch):
    """The real chat service with its own PostgreSQL state and answer cache: the opening answer is
    replayed to a second visitor, whose follow-up is planned and counted anew and is never stored."""
    from test_turn_state_postgres import live_service, run
    now = {}
    fakes(monkeypatch, cur, now)
    monkeypatch.setattr(agent.answer_cache, "ny_day", lambda *_a: "2026-12-08")

    async def write(_system, user):
        qid, n = re.search(r'"query_id": "(q_[0-9a-f]{10})"', user)[1], re.search(r'"arrests": (\d+)', user)[1]
        return f"There were {n} arrests.", {"claims": [{"claim_type": "metric_value", "metric": "arrests", "value": int(n), "unit": "arrests", "dimensions": {},
                                            "evidence": {"query_id": qid, "row_id": "r0", "column": "arrests"}}]}, []

    monkeypatch.setattr(agent, "_write", write)
    q, fields = "How many robbery suspects were arrested in Brooklyn in 2023?", SCOPE | {"dataset": "demographics", "about_people": True, "role": "suspect"}
    everyone, women = ref(cur, "arrests", where=BASE), ref(cur, "arrests", where=f"{BASE} AND {WOMEN}")

    def shown(events):
        return next(e["data"]["rows"][0]["arrests"] for e in events if e["event"] == "table")

    async with live_service(SimpleNamespace(), monkeypatch) as pool:
        async def stored():
            async with pool.connection() as conn:
                return (await (await conn.execute("SELECT count(*) AS n FROM chat_cache WHERE kind = 'answer'")).fetchone())["n"]

        now.update(message=q, plan=fields)
        assert shown(await run(q, "first")) == everyone and await stored() == 1
        now.update(message=None, plan={"intent": "not used"})  # planning now would fail
        assert shown(await run(q, "second")) == everyone
        now.update(message="Only female suspects", plan=second("Only female suspects", False))
        assert shown(await run("Only female suspects", "second")) == women and await stored() == 1
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        api.app_state["graph"] = agent.build_graph(AsyncPostgresSaver(pool))  # a new process on the same state
        now.update(message="And men?", plan=second("And men?", False))
        assert shown(await run("And men?", "second")) == ref(cur, "arrests", where=f"{BASE} AND {MEN}")


def test_a_new_question_is_not_taken_for_a_follow_up():
    previous = {"intent": "data"}
    for q in ("And men?", "By sex?", "¿Y hombres?", "Both men and women.", "Women under 18"):
        assert semantic.is_follow_up(q, {"intent": "data"}, previous), q
    for q in ("How many men were robbed in Queens?", "Robberies by sex in Queens", "How many burglaries in 2022?", "Is it safe for women in Harlem?"):
        assert not semantic.is_follow_up(q, {"intent": "data"}, previous), q
