"""The forecast ledger and forecast-versus-actual evaluation (synthetic data only).

Pure tests always run. The database tests need a scratch PostgreSQL:
LEDGER_TEST_PG_DSN=postgresql://postgres:...@127.0.0.1:5432/postgres (CI sets it)."""

from __future__ import annotations

import ast
import os
import sys
import time
import types
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nyc_crime_scripts.gold_ml import forecast_eval as fe
from nyc_crime_scripts.gold_ml import ledger

DSN = os.environ.get("LEDGER_TEST_PG_DSN")
CUTOFF = date(2026, 9, 30)
NOW = datetime(2027, 1, 25, 12, tzinfo=UTC)
# Two deployed commits (gold_ml.ledger.deployed_commit): A issues, B evaluates.
COMMIT_A = "0123456789abcdef0123456789abcdef01234567"
COMMIT_B = "89abcdef0123456789abcdef0123456789abcdef"


# ── metrics ─────────────────────────────────────────────────────────────────────────────


def test_metrics_known_values():
    m = fe.metrics(np.array([2, 4, 0]), np.array([3, 4, 1]), np.array([1, 3, 0]),
                   np.array([4, 3.5, 0.5]))  # the 4 is outside its interval
    assert m["n"] == 3 and m["actual_total"] == 6 and m["predicted_total"] == 8
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["wape"] == pytest.approx(2 / 6)
    assert m["rmse"] == pytest.approx(np.sqrt(2 / 3))
    assert m["bias"] == pytest.approx(2 / 3)  # positive: over-predicted
    assert m["interval_coverage"] == pytest.approx(2 / 3) and m["interval_n"] == 3


def test_zero_actuals_are_handled():
    m = fe.metrics(np.zeros(4), np.array([0.5, 0.0, 1.0, 2.0]))
    assert m["wape"] is None  # undefined at zero volume, never infinite
    assert np.isfinite(m["poisson_deviance"])
    # unit deviance at y = 0 is 2 mu
    assert m["poisson_deviance"] == pytest.approx(np.mean(2 * np.array([0.5, 1e-9, 1.0, 2.0])))
    assert m["mae"] == pytest.approx(0.875) and m["bias"] == pytest.approx(0.875)


def test_poisson_deviance_is_zero_for_a_perfect_forecast():
    assert fe.metrics(np.array([3, 0, 5]), np.array([3, 0, 5]))["poisson_deviance"] == \
        pytest.approx(0, abs=1e-6)


def test_no_interval_means_no_coverage():
    m = fe.metrics(np.array([1, 2]), np.array([1, 2]), np.array([np.nan, np.nan]),
                   np.array([np.nan, np.nan]))
    assert m["interval_coverage"] is None and m["interval_n"] == 0


def test_no_rows_is_an_error_not_a_zero():
    with pytest.raises(ValueError):
        fe.metrics(np.array([]), np.array([]))


def test_mape_is_not_a_metric():
    assert not any("mape" in k for k in fe.metrics(np.array([1]), np.array([1])))


# ── baselines: history up to the cutoff only ──


def _hist(values_by_day: dict[date, float], start: date, end: date) -> fe.History:
    rows = pd.DataFrame([{"area_id": "A", "date": pd.Timestamp(d), "series": "Robbery",
                          "count": v} for d, v in values_by_day.items()])
    return fe.history_from(rows, ["A"], ["Robbery"], start, end)


def test_baselines_use_only_days_up_to_the_cutoff():
    start = CUTOFF - timedelta(days=400)
    days = {start + timedelta(days=i): float((start + timedelta(days=i)).weekday())
            for i in range(420)}
    target = CUTOFF + timedelta(days=10)
    before = fe.baselines(_hist(days, start, CUTOFF + timedelta(days=19)), ("A", "Robbery"),
                          target, CUTOFF)
    # change everything after the cutoff: the baselines must not move
    later = {d: (999.0 if d > CUTOFF else v) for d, v in days.items()}
    after = fe.baselines(_hist(later, start, CUTOFF + timedelta(days=19)), ("A", "Robbery"),
                         target, CUTOFF)
    assert before == after
    naive, average = before
    assert naive == float(target.weekday())  # same weekday, four weeks before the cutoff
    assert average == pytest.approx(np.mean([(CUTOFF - timedelta(days=i)).weekday()
                                             for i in range(364)]))


def test_a_baseline_never_reads_the_target_day():
    start = CUTOFF - timedelta(days=400)
    with pytest.raises(ValueError):
        fe.baselines(_hist({}, start, CUTOFF), ("A", "Robbery"), CUTOFF, CUTOFF)


def test_a_missing_history_gives_no_baseline_not_zero():
    h = fe.history_from(pd.DataFrame(columns=["area_id", "date", "series", "count"]), ["A"],
                        ["Robbery"], CUTOFF - timedelta(days=10), CUTOFF)
    # 11 days of history: not enough for either baseline, so none (never a zero)
    assert fe.baselines(h, ("A", "Robbery"), CUTOFF + timedelta(days=1), CUTOFF) == (None, None)
    assert fe.baselines(h, ("B", "Robbery"), CUTOFF + timedelta(days=1), CUTOFF) == (None, None)


# ── matching, finalization, outcomes ──


def issued_frame(rows: list[dict]) -> pd.DataFrame:
    base = {"model_run_id": "studio_count_precinct/v1", "time_bucket": "day",
            "forecast_created_at": datetime(2026, 12, 17, tzinfo=UTC),
            "predicted_lower": np.nan, "predicted_upper": np.nan, "interval_level": np.nan,
            "training_data_cutoff": CUTOFF, "crime_target": "Robbery"}
    out = pd.DataFrame([base | r for r in rows])
    out["horizon_days"] = [(t - c).days for t, c in zip(out["target_date"],
                                                         out["training_data_cutoff"],
                                                         strict=True)]
    return out


def outcome_frame(rows: list[dict]) -> pd.DataFrame:
    base = {"crime_target": "Robbery", "data_through": date(2026, 12, 31),
            "finalized_at": NOW}
    return pd.DataFrame([base | r for r in rows])


def test_finalization_lag():
    assert fe.finalized_through(date(2026, 12, 31)) == date(2026, 12, 1)


def test_match_scores_only_forecasts_made_before_the_outcome():
    issued = issued_frame([
        {"geography_id": "1", "target_date": date(2026, 10, 5), "predicted_mean": 3.0},
        {"geography_id": "2", "target_date": date(2026, 10, 5), "predicted_mean": 3.0,
         "forecast_created_at": NOW + timedelta(days=1)},  # issued after the outcome
        {"geography_id": "3", "target_date": date(2026, 9, 30), "predicted_mean": 3.0},
    ])
    outcomes = outcome_frame([
        {"geography_id": g, "observation_date": d, "actual_count": 2}
        for g, d in (("1", date(2026, 10, 5)), ("2", date(2026, 10, 5)),
                     ("3", date(2026, 9, 30)))])
    m = fe.match(issued, outcomes)
    assert list(m["geography_id"]) == ["1"]  # no late forecast, no in-sample day


def test_match_uses_the_latest_revision_of_an_outcome():
    issued = issued_frame([{"geography_id": "1", "target_date": date(2026, 10, 5),
                            "predicted_mean": 3.0}])
    outcomes = outcome_frame([
        {"geography_id": "1", "observation_date": date(2026, 10, 5), "actual_count": 2},
        {"geography_id": "1", "observation_date": date(2026, 10, 5), "actual_count": 4,
         "data_through": date(2027, 3, 31)},
    ])
    assert list(fe.match(issued, outcomes)["actual"]) == [4]


def test_unknown_area_is_a_missing_outcome_not_zero():
    issued = issued_frame([
        {"geography_id": "1", "target_date": date(2026, 10, 5), "predicted_mean": 3.0},
        {"geography_id": "999", "target_date": date(2026, 10, 5), "predicted_mean": 3.0},
        {"geography_id": "1", "target_date": date(2026, 12, 20), "predicted_mean": 3.0},
    ])
    hist = fe.history_from(pd.DataFrame(columns=["area_id", "date", "series", "count"]),
                           ["1"], ["Robbery"], CUTOFF - timedelta(days=30), date(2026, 12, 31))
    rows, missing = fe.outcome_rows(issued, hist, {"1"}, date(2026, 12, 1))
    assert rows == [{"geography_id": "1", "crime_target": "Robbery",
                     "observation_date": date(2026, 10, 5), "actual_count": 0}]  # a real zero
    assert missing == 1  # area 999; Dec 20 is not finalized yet, so not counted at all


def test_stale_detection():
    today = NOW.date()
    assert fe.is_stale(None, None, NOW, today)
    assert fe.is_stale(NOW - timedelta(hours=49), today + timedelta(days=7), NOW, today)
    assert fe.is_stale(NOW - timedelta(hours=1), today, NOW, today)
    assert not fe.is_stale(NOW - timedelta(hours=1), today + timedelta(days=7), NOW, today)


def test_horizon_buckets():
    h = np.array([1, 7, 8, 28, 29, 56, 57, 91, 92, 140])
    assert fe.horizon_bucket_mask(h, "1-7").sum() == 2
    assert fe.horizon_bucket_mask(h, "92+").sum() == 2
    assert fe.horizon_bucket_mask(h, "all").sum() == 10


def test_evaluation_rows_cover_model_and_baselines_per_slice():
    start = CUTOFF - timedelta(days=400)
    daily = pd.DataFrame([{"area_id": a, "date": pd.Timestamp(start + timedelta(days=i)),
                           "series": s, "count": 2.0}
                          for a in ("1", "2") for s in ("Robbery", "Burglary")
                          for i in range(400 + 60)])
    hist = fe.history_from(daily, ["1", "2"], ["Robbery", "Burglary"], start,
                           date(2026, 12, 31))
    issued = issued_frame([
        {"geography_id": a, "crime_target": s, "target_date": CUTOFF + timedelta(days=d),
         "predicted_mean": 3.0, "predicted_lower": 1.0, "predicted_upper": 4.0,
         "interval_level": 0.8}
        for a in ("1", "2") for s in ("Robbery", "Burglary") for d in (1, 10, 40)])
    matched = issued.assign(actual=2.0, finalized_at=NOW)
    rows = fe.evaluation_rows(matched, hist)
    keys = {(r["predictor"], r["crime_target"], r["geography_id"], r["horizon_bucket"])
            for r in rows}
    for predictor in fe.PREDICTORS:
        assert (predictor, fe.ALL_SERIES, fe.ALL, "all") in keys
        assert (predictor, "Robbery", fe.ALL, "1-7") in keys
        assert (predictor, fe.ALL_SERIES, "1", "all") in keys
        assert (predictor, "Burglary", "2", "all") in keys
    model_all = next(r for r in rows if r["predictor"] == "model"
                     and r["crime_target"] == fe.ALL_SERIES and r["geography_id"] == fe.ALL
                     and r["horizon_bucket"] == "all")
    assert model_all["n"] == 12 and model_all["bias"] == pytest.approx(1.0)
    assert model_all["interval_coverage"] == 1.0 and model_all["interval_level"] == 0.8
    naive = next(r for r in rows if r["predictor"] == "seasonal_naive"
                 and r["crime_target"] == fe.ALL_SERIES and r["geography_id"] == fe.ALL
                 and r["horizon_bucket"] == "all")
    assert naive["mae"] == pytest.approx(0.0) and naive["interval_coverage"] is None


# ── lineage helpers ──


def test_feature_version_is_stable_and_sensitive():
    a = ledger.feature_version(["x", "y"], {"lr": 0.05})
    assert a == ledger.feature_version(["x", "y"], {"lr": 0.05})
    assert a != ledger.feature_version(["x", "y", "z"], {"lr": 0.05})
    assert a != ledger.feature_version(["x", "y"], {"lr": 0.1})


def test_issued_rows_from_a_snapshot():
    snap = pd.DataFrame([
        {"area_type": "precinct", "area_id": "75", "area_name": "75th Precinct",
         "crime_type": "Robbery", "predicted_count": 4.2, "predicted_count_low": 7.0,
         "predicted_count_high": 2.0, "target_date": date(2026, 10, 3),
         "process_date": CUTOFF},
        {"area_type": "precinct", "area_id": "75", "area_name": "75th Precinct",
         "crime_type": "total_count", "predicted_count": 40.0, "predicted_count_low": np.nan,
         "predicted_count_high": np.nan, "target_date": date(2026, 10, 3),
         "process_date": CUTOFF}])
    rows = list(ledger.issued_rows(snap, "run/v1", NOW))
    assert rows[0][4] == 3 and rows[0][10:13] == (2.0, 7.0, 0.8)  # bounds ordered, 80%
    assert rows[1][10:13] == (None, None, None)


# ── the DAG never trains ──


def test_evaluation_dag_structure(monkeypatch):
    """Parsed with Airflow stubbed (the image has Airflow; the dev environment does not)."""
    tasks: list[dict] = []

    class Op:
        def __init__(self, task_id, python_callable, op_kwargs=None, **kw):
            tasks.append({"id": task_id, "callable": python_callable, "kwargs": op_kwargs})

        def __rshift__(self, other):
            return other

    class Dag:
        def __init__(self, **kw):
            self.kw = kw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    for name, attrs in {"airflow": {}, "airflow.providers": {},
                        "airflow.providers.standard": {},
                        "airflow.providers.standard.operators": {},
                        "airflow.providers.standard.operators.python": {"PythonOperator": Op},
                        "airflow.sdk": {"DAG": Dag},
                        "pendulum": {"datetime": lambda *a, **k: (a, k),
                                     "duration": lambda **k: k}}.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    path = Path(__file__).parents[1] / "dags" / "nyc_crime_forecast_evaluation_dag.py"
    ns: dict = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    assert ns["dag"].kw["dag_id"] == "nyc_crime_forecast_evaluation"
    assert ns["dag"].kw["catchup"] is False and ns["dag"].kw["max_active_runs"] == 1
    assert [t["id"] for t in tasks] == ["evaluate_precinct", "evaluate_council_district",
                                        "evaluate_neighborhood"]
    # nothing in the DAG or the evaluation module trains, registers or promotes a model
    for src in (path, Path(fe.__file__)):
        tree = ast.parse(src.read_text())
        names = {n.attr if isinstance(n, ast.Attribute) else getattr(n, "id", None)
                 for n in ast.walk(tree)}
        assert not names & {"fit", "train", "log_model", "set_registered_model_alias",
                            "set_lifecycle", "record_model_run"}


# ── database: migration, immutability, idempotency, the full evaluation ──

pg = pytest.mark.skipif(not DSN, reason="LEDGER_TEST_PG_DSN not set")


# `conn` (one throwaway schema per test) is in conftest.py, shared with the governance tests.


def tables(c) -> set[str]:
    return {r[0] for r in c.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()").fetchall()}


LEDGER_TABLES = {"forecast_ledger_schema", "forecast_model_run", "forecast_issued",
                 "forecast_outcome", "forecast_evaluation_run", "forecast_evaluation"}


def model_run(run_id="studio_count_precinct/v1", **kw) -> ledger.ModelRun:
    return ledger.ModelRun(
        model_run_id=run_id, model_name="studio_count_precinct", model_version=run_id[-2:],
        area_type="precinct", feature_version="fv_test", train_start=date(2024, 1, 1),
        train_end=date(2026, 8, 4), data_through=CUTOFF, data_version="gold@1",
        **{"code_commit": COMMIT_A, **kw})


def issue(c, run_id="studio_count_precinct/v1", mean=3.0, days=(1, 2, 3), area="75",
          cutoff=CUTOFF, created=datetime(2026, 12, 17, tzinfo=UTC), target="Robbery"):
    rows = [(run_id, created, cutoff + timedelta(days=d), "day", d, "precinct", area,
             "75th Precinct", target, mean, mean - 1, mean + 1, 0.8, cutoff) for d in days]
    with c.transaction():
        return ledger.record_issued(c, rows)


@pg
def test_migration_upgrade_downgrade_upgrade(conn):
    ledger.upgrade(conn)
    ledger.upgrade(conn)  # idempotent
    assert LEDGER_TABLES <= tables(conn)
    assert conn.execute("SELECT version FROM forecast_ledger_schema ORDER BY 1").fetchall() == \
        [(1,), (2,), (3,)]
    ledger.downgrade(conn)
    assert not (LEDGER_TABLES & tables(conn))
    assert conn.execute("SELECT count(*) FROM pg_proc WHERE proname = "
                        "'forecast_ledger_immutable' AND pronamespace = current_schema()::"
                        "regnamespace").fetchone()[0] == 0
    ledger.upgrade(conn)
    assert LEDGER_TABLES <= tables(conn)


@pg
def test_migration_leaves_other_tables_alone(conn):
    conn.execute("CREATE TABLE studio_area_snapshot (x int)")
    ledger.upgrade(conn)
    ledger.downgrade(conn)
    assert "studio_area_snapshot" in tables(conn)


@pg
def test_issued_forecasts_are_immutable(conn):
    psycopg = pytest.importorskip("psycopg")
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    issue(conn)
    for stmt in ("UPDATE forecast_issued SET predicted_mean = 0",
                 "DELETE FROM forecast_issued"):
        with pytest.raises(psycopg.errors.RaiseException, match="immutable"):
            conn.execute(stmt)
    assert conn.execute("SELECT count(*) FROM forecast_issued").fetchone()[0] == 3


@pg
def test_a_reissue_never_overwrites_and_only_adds_new_days(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    ledger.record_model_run(conn, model_run("studio_count_precinct/v2"))
    assert issue(conn) == 3
    # the next night's retrain on the same data: different numbers, one more day
    assert issue(conn, "studio_count_precinct/v2", mean=9.0, days=(1, 2, 3, 4)) == 1
    rows = conn.execute("SELECT target_date, predicted_mean, model_run_id FROM forecast_issued "
                        "ORDER BY target_date").fetchall()
    assert [r[1] for r in rows] == [3.0, 3.0, 3.0, 9.0]
    assert rows[-1][2] == "studio_count_precinct/v2"
    # a new data cutoff is a new forecast of the same day
    assert issue(conn, "studio_count_precinct/v2", cutoff=CUTOFF + timedelta(days=1),
                 days=(1,)) == 1


@pg
def test_schema_refuses_in_sample_and_malformed_forecasts(conn):
    psycopg = pytest.importorskip("psycopg")
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    bad = [("studio_count_precinct/v1", NOW, CUTOFF, "day", 1, "precinct", "75", None,
            "Robbery", 3.0, None, None, None, CUTOFF),  # target on the cutoff: in-sample
           ("studio_count_precinct/v1", NOW, CUTOFF + timedelta(days=1), "day", 1, "precinct",
            "75", None, "Robbery", 3.0, 5.0, 1.0, 0.8, CUTOFF),  # lower above upper
           ("studio_count_precinct/v1", NOW, CUTOFF + timedelta(days=1), "day", 1, "precinct",
            "75", None, "Robbery", -1.0, None, None, None, CUTOFF)]  # negative mean
    for row in bad:
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            ledger.record_issued(conn, [row])


@pg
def test_model_runs_are_recorded_once_and_promotion_retires_the_previous(conn):
    ledger.upgrade(conn)
    assert ledger.record_model_run(conn, model_run(params={"lr": 0.05}))
    assert not ledger.record_model_run(conn, model_run(params={"lr": 0.5}))
    ledger.set_lifecycle(conn, "studio_count_precinct/v1", "champion", "promoted", "test")
    ledger.record_model_run(conn, model_run("studio_count_precinct/v2"))
    other = model_run("studio_count_neighborhood/v1")
    other.area_type, other.model_name = "neighborhood", "studio_count_neighborhood"
    ledger.record_model_run(conn, other)
    ledger.set_lifecycle(conn, "studio_count_neighborhood/v1", "champion", "promoted", "test")
    ledger.set_lifecycle(conn, "studio_count_precinct/v2", "champion", "promoted", "test")
    states = dict(conn.execute(
        "SELECT model_run_id, lifecycle_state FROM forecast_model_run").fetchall())
    assert states == {"studio_count_precinct/v1": "retired",
                      "studio_count_precinct/v2": "champion",
                      "studio_count_neighborhood/v1": "champion"}
    assert conn.execute("SELECT params->>'lr' FROM forecast_model_run WHERE model_run_id = "
                        "'studio_count_precinct/v1'").fetchone()[0] == "0.05"
    with pytest.raises(ValueError):
        ledger.set_lifecycle(conn, "studio_count_precinct/v2", "deployed", "x", "y")


def synthetic_daily(areas, series, start, end, value=2.0) -> pd.DataFrame:
    return pd.DataFrame([{"area_id": a, "date": pd.Timestamp(start + timedelta(days=i)),
                          "series": s, "count": value}
                         for a in areas for s in series
                         for i in range((end - start).days + 1)])


@pg
def test_end_to_end_evaluation_is_idempotent(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    issue(conn, days=range(1, 41), mean=3.0)                  # Oct 1 .. Nov 9
    issue(conn, area="999", days=(1,), mean=3.0)              # an area the data doesn't know
    through = date(2026, 12, 31)
    daily = synthetic_daily(["75", "76"], ["Robbery"], CUTOFF - timedelta(days=420), through)
    daily.loc[daily["date"] == pd.Timestamp(CUTOFF + timedelta(days=5)), "count"] = 0.0
    with conn.transaction():
        out = fe.evaluate(conn, "precinct", daily, {"75", "76"}, "gold@2", through, now=NOW,
                          commit=COMMIT_A)
    assert out["status"] == "evaluated" and out["matched"] == 40
    assert out["missing_outcomes"] == 1
    assert out["unforecast_outcomes"] > 0  # area 76 had complaints nobody forecast
    assert out["stale_forecast"] is True  # nothing issued in the last 48 hours of NOW
    zero = conn.execute("SELECT actual_count FROM forecast_outcome WHERE observation_date = %s",
                        (CUTOFF + timedelta(days=5),)).fetchone()[0]
    assert zero == 0
    model = conn.execute(
        "SELECT n, mae, bias, interval_coverage FROM forecast_evaluation WHERE predictor = "
        "'model' AND crime_target = 'all_series' AND geography_id = 'all' AND "
        "horizon_bucket = 'all'").fetchone()
    assert model[0] == 40 and model[2] > 0  # 3.0 forecast against ~2: over-predicted
    naive = conn.execute(
        "SELECT mae FROM forecast_evaluation WHERE predictor = 'seasonal_naive' AND "
        "crime_target = 'all_series' AND geography_id = 'all' AND horizon_bucket = 'all'"
    ).fetchone()[0]
    assert naive < model[1]  # the flat synthetic series favours the naive baseline
    counts = conn.execute("SELECT (SELECT count(*) FROM forecast_outcome), "
                          "(SELECT count(*) FROM forecast_evaluation)").fetchone()
    with conn.transaction():
        again = fe.evaluate(conn, "precinct", daily, {"75", "76"}, "gold@2", through, now=NOW,
                            commit=COMMIT_A)
    assert again["status"] == "already_evaluated"
    assert conn.execute("SELECT (SELECT count(*) FROM forecast_outcome), "
                        "(SELECT count(*) FROM forecast_evaluation)").fetchone() == counts
    # a new data version that revises one day: a new outcome row, the old one kept
    daily2 = daily.copy()
    daily2.loc[(daily2["date"] == pd.Timestamp(CUTOFF + timedelta(days=5))) &
               (daily2["area_id"] == "75"), "count"] = 7.0
    with conn.transaction():
        third = fe.evaluate(conn, "precinct", daily2, {"75", "76"}, "gold@3", through, now=NOW,
                            commit=COMMIT_A)
    # only the revised day is appended; unchanged days are not re-recorded per release, and
    # forecasts already scored are not scored again (no newly finalized days)
    assert third["outcomes_recorded"] == 1 and third["matched"] == 0
    assert conn.execute("SELECT count(*) FROM forecast_outcome").fetchone()[0] == counts[0] + 1
    revs = conn.execute("SELECT actual_count FROM forecast_outcome WHERE geography_id = '75' "
                        "AND observation_date = %s ORDER BY source_data_version",
                        (CUTOFF + timedelta(days=5),)).fetchall()
    assert [r[0] for r in revs] == [0, 7]


@pg
def test_forecasts_of_unfinalized_days_are_not_scored(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    issue(conn, days=(1, 70))  # Oct 1 (final by Dec 1) and Dec 9 (not yet)
    through = date(2026, 12, 31)
    daily = synthetic_daily(["75"], ["Robbery"], CUTOFF - timedelta(days=420), through)
    with conn.transaction():
        out = fe.evaluate(conn, "precinct", daily, {"75"}, "gold@2", through, now=NOW,
                          commit=COMMIT_A)
    assert out["matched"] == 1 and out["finalized_through"] == "2026-12-01"


@pg
def test_evaluation_queries_use_indexes_at_volume(conn):
    """Load: one quarter of issued forecasts for every precinct and studio series (78 x 17 x
    90 = 119k rows) plus evaluations; the lookups the chat assistant and the DAG make must be
    index scans and fast."""
    ledger.upgrade(conn)
    runs = [f"studio_count_precinct/v{i}" for i in range(1, 9)]  # two years of quarterly runs
    for r in runs:
        ledger.record_model_run(conn, model_run(r))
    series = [f"s{i}" for i in range(17)]
    rows = [("studio_count_precinct/v1", NOW, CUTOFF + timedelta(days=d), "day", d, "precinct",
             str(a), None, s, 2.0, 1.0, 3.0, 0.8, CUTOFF)
            for a in range(78) for s in series for d in range(1, 91)]
    with conn.transaction():
        assert ledger.record_issued(conn, rows) == len(rows)
    run_id = conn.execute(
        "INSERT INTO forecast_evaluation_run (geography_type, outcome_data_version, "
        "data_through, finalized_through, matched, unmatched_forecasts, unforecast_outcomes, "
        "stale_forecast, code_commit) VALUES ('precinct', 'gold@2', '2026-12-31', "
        "'2026-12-01', 0, 0, 0, false, %s) RETURNING evaluation_run_id",
        (COMMIT_A,)).fetchone()[0]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO forecast_evaluation (evaluation_run_id, model_run_id, predictor, "
            "crime_target, geography_type, geography_id, horizon_bucket, period_start, "
            "period_end, n, actual_total, predicted_total, mae, rmse, poisson_deviance, bias) "
            "VALUES (%s, %s, %s, %s, 'precinct', %s, 'all', "
            "'2026-10-01', '2026-12-01', 60, 120, 130, 1, 1, 1, 0.1)",
            [(run_id, r, p, s, str(a)) for r in runs for p in fe.PREDICTORS for s in series
             for a in range(78)])
    conn.execute("ANALYZE")
    queries = {
        "issued for an area": (
            "SELECT target_date, predicted_mean, predicted_lower, predicted_upper "
            "FROM forecast_issued WHERE geography_type = 'precinct' AND crime_target = 's3' "
            "AND target_date BETWEEN '2026-10-01' AND '2026-10-31' AND geography_id = '7'"),
        "latest evaluation of a slice": (
            "SELECT mae, wape, bias, interval_coverage, n FROM forecast_evaluation "
            "WHERE geography_type = 'precinct' AND crime_target = 's3' AND geography_id = '7' "
            "AND horizon_bucket = 'all' ORDER BY evaluated_at DESC LIMIT 3"),
        "a model run against its baselines": (
            "SELECT predictor, mae, wape, bias FROM forecast_evaluation "
            "WHERE model_run_id = 'studio_count_precinct/v1' AND crime_target = 's3' "
            "AND geography_id = '7'"),
    }
    for name, q in queries.items():
        plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + q).fetchall())
        assert "Seq Scan" not in plan, (name, plan)
        t0 = time.perf_counter()
        for _ in range(20):
            conn.execute(q).fetchall()
        assert (time.perf_counter() - t0) / 20 < 0.05, name  # well under the 15 s timeout


@pg
def test_studio_runs_are_recorded_with_lineage(conn):
    from nyc_crime_scripts.gold_ml import studio

    dates = pd.date_range(end=pd.Timestamp(CUTOFF), periods=studio.HOLDOUT_DAYS + 30, freq="D")
    cube = studio.Cube(y=np.zeros((1, len(studio.SERIES), len(dates)), dtype=np.float32),
                       areas=["75"], dates=dates)

    def snapshot(mean: float, days: int) -> pd.DataFrame:
        return pd.DataFrame([{"area_type": "precinct", "area_id": "75",
                              "area_name": "75th Precinct", "crime_type": "Robbery",
                              "predicted_count": mean, "predicted_count_low": mean - 1,
                              "predicted_count_high": mean + 1,
                              "target_date": CUTOFF + timedelta(days=d), "process_date": CUTOFF}
                             for d in range(1, days + 1)])

    first = studio.record_to_ledger(
        conn, snapshot(3.0, 5), "precinct",
        {"name": "studio_count_precinct", "version": "v7", "run_id": "abc"},
        {"mae": 1.2, "note": "skipped"}, cube, "gold@1", commit=COMMIT_A)
    assert first == {"model_run_id": "studio_count_precinct/v7", "new_run": True,
                     "issued_new": 5}
    # the next night: retrained on the same data, one more day
    second = studio.record_to_ledger(
        conn, snapshot(8.0, 6), "precinct",
        {"name": "studio_count_precinct", "version": "v8", "run_id": "def"}, {}, cube, "gold@1",
        commit=COMMIT_A)
    assert second["issued_new"] == 1
    run = conn.execute(
        "SELECT train_end, data_through, data_version, feature_version, evaluation_summary, "
        "lifecycle_state, promotion_decision FROM forecast_model_run "
        "WHERE model_run_id = 'studio_count_precinct/v7'").fetchone()
    assert run[0] < run[1] == CUTOFF and run[2] == "gold@1"
    assert run[3] == ledger.feature_version(studio.FEATURES, studio.PARAMS)
    assert run[4] == {"mae": 1.2} and run[5:] == ("retired", "replaced")
    assert conn.execute("SELECT lifecycle_state, promotion_decision FROM forecast_model_run "
                        "WHERE model_run_id = 'studio_count_precinct/v8'").fetchone() == (
        "champion", "promoted_without_gate")
    means = [r[0] for r in conn.execute(
        "SELECT predicted_mean FROM forecast_issued ORDER BY target_date").fetchall()]
    assert means == [3.0] * 5 + [8.0]


def test_ledger_downgrade_needs_explicit_confirmation():
    with pytest.raises(SystemExit) as e:
        ledger.main(["downgrade"])
    assert e.value.code == 2  # refused by argparse before any connection is made


@pg
def test_each_forecast_is_scored_once_as_days_finalize(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    issue(conn, days=range(1, 61), mean=3.0)                 # Oct 1 .. Nov 29
    daily = synthetic_daily(["75"], ["Robbery"], CUTOFF - timedelta(days=420),
                            date(2027, 1, 31))
    with conn.transaction():  # data through Dec 15: finalized through Nov 15
        first = fe.evaluate(conn, "precinct", daily, {"75"}, "gold@2", date(2026, 12, 15),
                            now=NOW, commit=COMMIT_A)
    with conn.transaction():  # data through Jan 31: finalized through Jan 1
        second = fe.evaluate(conn, "precinct", daily, {"75"}, "gold@3", date(2027, 1, 31),
                             now=NOW, commit=COMMIT_A)
    assert first["matched"] == 46 and second["matched"] == 14  # Nov 16 .. Nov 29
    assert second["scored_after"] == "2026-11-15"
    periods = conn.execute(
        "SELECT period_start, period_end, n FROM forecast_evaluation WHERE predictor = 'model' "
        "AND crime_target = 'all_series' AND geography_id = 'all' AND horizon_bucket = 'all' "
        "ORDER BY period_start").fetchall()
    assert periods == [(date(2026, 10, 1), date(2026, 11, 15), 46),
                       (date(2026, 11, 16), date(2026, 11, 29), 14)]
    per_area = conn.execute(
        "SELECT evaluation_run_id, n FROM forecast_evaluation WHERE geography_id = '75' AND "
        "predictor = 'model' AND crime_target = 'all_series'").fetchall()
    assert per_area == [(first["evaluation_run_id"], 46)]  # 14 < MIN_SAMPLE: not stored


def test_small_per_area_slices_are_not_stored():
    def row(a, d):
        return {"geography_id": a, "target_date": CUTOFF + timedelta(days=d),
                "predicted_mean": 2.0}

    matched = issued_frame([row(a, d) for a in ("75", "76") for d in range(1, 41)]
                           + [row("77", 1)])
    matched["actual"] = 2.0
    hist = fe.history_from(pd.DataFrame(columns=["area_id", "date", "series", "count"]),
                           [], [], CUTOFF, CUTOFF)
    rows = fe.evaluation_rows(matched, hist, area_min_sample=30)
    areas = {r["geography_id"] for r in rows}
    assert areas == {"all", "75", "76"}  # area 77 has one forecast: no per-area row
    overall = [r for r in rows if r["geography_id"] == "all" and r["predictor"] == "model"
               and r["crime_target"] == fe.ALL_SERIES and r["horizon_bucket"] == "all"]
    assert overall[0]["n"] == 81  # 77 still counts in the all-areas slice
