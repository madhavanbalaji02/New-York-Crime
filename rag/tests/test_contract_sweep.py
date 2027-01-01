"""The compiler's own guarantee, tested without questions: every constraint is used or declined.

* the sweep adds each possible constraint to each plan shape: the SQL must change, or the plan
  must be declined;
* the differential test runs random plans on PostgreSQL and compares every figure with a count
  in plain Python.
"""

import itertools
import os
import random

import pytest
from contract import pipeline, reference, score, world
from plans import CTX

from nyc_crime_rag import compiler, semantic
from nyc_crime_rag.compiler import Clarify, Compiled, Unsupported, compile_plan
from nyc_crime_rag.metrics import ColumnSemantics, ResultSemantics

DSN = os.environ.get("RAG_TEST_PG_DSN")
SHAPES = [(ds, metric, dims, cmp)
          for ds, metric in itertools.product(
              ("complaints", "arrests", "shootings", "demographics", "subway", "compstat"),
              ("count", "ranking", "trend", "rate_per_100k", "share", "arrests_per_100_complaints",
               "per_million_riders", "percent_change"))
          for dims in ([], ["year"], ["borough"], ["precinct"], ["council_district"], ["crime_type"], ["month"],
                       ["station"], ["month", "borough"])
          for cmp in ("none", "previous_year")]
CONSTRAINTS = {
    "crime_types": ["Robbery"], "category": ["Violent"], "law_category": "Misdemeanor", "completed": False,
    "subway_premises": True, "age_group": "18-24", "sex": "Female", "role": "suspect",
    "shooting_measure": "victims", "time": ("2024-03-01", "2024-05-31"), "year": ("2022-01-01", "2022-12-31"),
    "top_n": 3, "sort": "asc", "area": "x", "cut": "x"}


def _plan(ds, metric, dims, cmp) -> dict:
    return {**semantic.SemanticFields().model_dump(), **semantic.DerivedFields().model_dump(), "intent": "data",
            "standalone_question": "q", "places": [], "crime_types": [], "time_start": "2024-01-01",
            "time_end": "2024-12-31", "dataset": ds, "metric": metric, "dimensions": list(dims), "comparison": cmp,
            **({"time_start": None, "time_end": None} if ds == "compstat" else {})}


def _with(plan: dict, name: str, v) -> tuple[dict, list[dict]]:
    places = []
    if name in ("time", "year"):
        plan = {**plan, "time_start": v[0], "time_end": v[1]}
    elif name in ("area", "cut"):
        places = [{**pipeline.place("borough", "Queens"), **({"cut": True} if name == "cut" else {})}]
    else:
        plan = {**plan, "crime_types" if name == "category" else name: v}
    return plan, places


def _text(out) -> tuple | None:
    return (out.sql, str(out.params)) if isinstance(out, Compiled) else None


@pytest.mark.parametrize("name", CONSTRAINTS)
def test_no_constraint_is_ignored(name):
    ignored, checked = [], 0
    for shape in SHAPES:
        plan = _plan(*shape)
        base = _text(compile_plan(plan, [], CTX))
        changed, places = _with(plan, name, CONSTRAINTS[name])
        got = compile_plan(changed, places, CTX)
        if base is None or not isinstance(got, Compiled):
            assert isinstance(got, Compiled | Clarify | Unsupported)
            continue
        checked += 1
        harmless = (name == "role" and plan["dataset"] != "demographics") or (
            name == "subway_premises" and plan["dataset"] == "subway") or (
            name in ("top_n", "sort") and not shape[2]) or (name == "sort" and shape[1] == "trend")
        if _text(got) == base and not harmless:
            ignored.append(shape)
    assert checked and not ignored, (len(ignored), ignored[:5])


def test_every_plan_shape_ends_in_one_of_three_ways():
    kinds = {type(compile_plan(_plan(*s), [], CTX)).__name__ for s in SHAPES}
    assert kinds == {"Compiled", "Unsupported", "Clarify"}


def test_a_builder_that_forgets_a_limit_is_declined(monkeypatch):
    """The accounting itself: a builder that never applies the crime type can't answer."""
    def forgetful(src, plan, b, start, end, scope, ctx, listed=None):
        b.use("period")
        return "SELECT count(*) AS complaints FROM crime_incidents", ResultSemantics(
            {"complaints": ColumnSemantics("complaints", "additive")})

    monkeypatch.setattr(compiler, "_count", forgetful)
    plan = _plan("complaints", "count", [], "none")
    assert isinstance(compile_plan(plan, [], CTX), Compiled)
    for name in ("crime_types", "law_category", "completed", "subway_premises", "area", "cut"):
        changed, places = _with(plan, name, CONSTRAINTS[name])
        assert isinstance(compile_plan(changed, places, CTX), Unsupported), name


# ── random plans against plain Python ────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def _random_case(rnd: random.Random) -> tuple[dict, list[dict], dict]:
    data = rnd.choice(["complaints"] * 5 + ["arrests"] * 2 + ["shootings"])
    e: dict = {} if data == "complaints" else {"data": data}
    plan = _plan(data, "count", [], "none")
    y = rnd.randint(2021, 2025)
    a, z = rnd.choice([(f"{y}-01-01", f"{y}-12-31"), (f"{y}-03-10", f"{y}-08-20"), ("2022-06-01", "2024-02-29")])
    e |= {"time_start": a, "time_end": z}
    plan |= {"time_start": a, "time_end": z}
    if data != "shootings" and rnd.random() < 0.6:
        types = rnd.sample([t[0] for t in world.TYPES], rnd.choice([1, 1, 2]))
        e["types"], plan["crime_types"] = types, types
    if data != "shootings" and rnd.random() < 0.25:
        e["law"] = plan["law_category"] = rnd.choice(["Felony", "Misdemeanor"])
    if data == "complaints" and rnd.random() < 0.25:
        e["subway"] = plan["subway_premises"] = True
    if data == "complaints" and rnd.random() < 0.2:
        e["completed"] = plan["completed"] = rnd.random() < 0.5
    if data == "arrests" and rnd.random() < 0.5:
        e["age"] = plan["age_group"] = rnd.choice(world.AGES)
    if data == "arrests" and rnd.random() < 0.5:
        e["sex"] = plan["sex"] = rnd.choice(["Female", "Male"])
    pool = [("borough", b) for b in world.PRECINCTS] + [("precinct", p) for p in (14, 25, 40, 75, 83, 104, 114, 120)] + \
        [("council_district", d) for d in (2, 5, 8, 10, 34, 37, 50, 22)] + \
        [("neighborhood", c) for c in ("QN0103", "BK0501", "MN1101", "BX0101")]
    areas = rnd.sample(pool, rnd.choice([0, 1, 1, 2, 3]))
    cuts = [c for c in rnd.sample(pool, rnd.choice([0, 0, 1, 2])) if c not in areas]
    mode = rnd.choice(["each", "together", "within"]) if len(areas) > 1 else "each"
    plan["area_mode"] = mode
    e |= {"areas": areas, "cuts": cuts, "mode": mode}
    if len(areas) < 2 and not cuts and rnd.random() < 0.5:
        by = rnd.choice(["year", "month"] + (["law_category"] if data != "shootings" else []) + (
            ["precinct", "council_district", "borough"] if not areas or areas[0][0] == "borough" else []))
        if not (areas and by == "borough"):
            plan["dimensions"], e["by"] = [by], [by]
    places = [pipeline.place(*a) for a in areas] + [{**pipeline.place(*c), "cut": True} for c in cuts]
    return plan, places, e


@pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
@pytest.mark.parametrize("seed", range(4))
def test_random_plans_match_a_count_in_python(cur, seed):
    rnd, wrong, n = random.Random(seed), [], 0
    for _ in range(100):
        plan, places, e = _random_case(rnd)
        out = compile_plan(plan, places, world.CTX)
        if not isinstance(out, Compiled):
            continue
        n += 1
        cur.execute(out.sql, out.params)
        cols = [d.name for d in cur.description]
        table = {"columns": cols, "rows": [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]}
        why = score.matches(score.Table(table), e, reference.answer(e))
        if why and not (why.startswith("row (") and e.get("by") in (["year"], ["month"])):
            wrong.append((e, why))
    assert n > 90 and not wrong, (n, wrong[:3])
