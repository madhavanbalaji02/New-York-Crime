"""The forecast queries' full-precision columns and the ledger reads, executed on PostgreSQL
against the forecast ledger's own DDL (airflow gold_ml/ledger.py), in a scratch schema that is
dropped afterwards. Synthetic rows only.

Run with RAG_TEST_PG_DSN=postgresql://postgres:...@localhost:5432/postgres (CI sets it)."""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib.util
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from nyc_crime_rag import quant
from nyc_crime_rag.tools import forecast as forecast_tool
from nyc_crime_rag.tools import postgres as pg_tool

DSN = os.environ.get("RAG_TEST_PG_DSN")
LEDGER = Path(__file__).resolve().parents[2] / "airflow/nyc_crime_scripts/gold_ml/ledger.py"
pytestmark = [pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)"),
              pytest.mark.skipif(not LEDGER.exists(), reason="airflow code not checked out")]

P75 = {"area_type": "precinct", "id": "75", "name": "75th Precinct"}
DATES = [dt.date(2026, 12, 19) + dt.timedelta(days=i) for i in range(7)]
EXACT = [3.0449, 2.5449, 4.0449, 1.9449, 3.4449, 2.2449, 5.1449]
CUTOFF, OLDER = dt.date(2026, 9, 30), dt.date(2026, 9, 29)
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _ledger_module():
    spec = importlib.util.spec_from_file_location("ledger_ddl", LEDGER)
    mod = importlib.util.module_from_spec(spec)
    # dataclasses look the defining module up in sys.modules (Python 3.14 fails without it)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


@pytest.fixture
def schema():
    import psycopg

    name = f"quant_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {name}")
        conn.execute(f"SET search_path TO {name}")
        _ledger_module().upgrade(conn)
        conn.execute("""CREATE TABLE studio_area_snapshot (
            area_type text, area_id text, area_name text, target_date date, crime_type text,
            predicted_count double precision, predicted_count_low double precision,
            predicted_count_high double precision, process_date date)""")
        for cutoff, shift in ((OLDER, 1.0), (CUTOFF, 0.0)):  # the newest batch wins
            conn.cursor().executemany(
                "INSERT INTO studio_area_snapshot VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                [("precinct", "75", "75th Precinct", d, "Robbery", v + shift, v - 1, v + 1.5,
                  cutoff) for d, v in zip(DATES, EXACT, strict=True)])
        for run, version in (("run-42", "7"), ("run-30", "5")):
            conn.execute(
                "INSERT INTO forecast_model_run (model_run_id, model_name, model_version, "
                "area_type, code_commit, feature_version, train_start, train_end, data_through, "
                "data_version) VALUES (%s, 'studio_precinct_lightgbm', %s, 'precinct', %s, "
                "'f1', '2020-01-01', '2026-09-30', '2026-09-30', 'v')", (run, version, COMMIT))
        # issued from the newest cutoff; the last day was issued earlier with another value
        conn.cursor().executemany(
            "INSERT INTO forecast_issued (model_run_id, forecast_created_at, target_date, "
            "horizon_days, geography_type, geography_id, crime_target, predicted_mean, "
            "predicted_lower, predicted_upper, interval_level, training_data_cutoff) VALUES "
            "('run-42', '2026-12-17 23:05+00', %s, %s, 'precinct', '75', 'Robbery', %s, %s, %s, "
            "0.8, %s)",
            [(d, (d - CUTOFF).days, v if i < 6 else v + 0.3, v - 1, v + 1.5, CUTOFF)
             for i, (d, v) in enumerate(zip(DATES, EXACT, strict=True))])
        rid = conn.execute(
            "INSERT INTO forecast_evaluation_run (geography_type, outcome_data_version, "
            "data_through, finalized_through, matched, unmatched_forecasts, unforecast_outcomes,"
            " stale_forecast, code_commit) VALUES ('precinct', 'nypd-2026q3', '2026-09-30', "
            "'2026-08-31', 400, 0, 0, false, %s) RETURNING evaluation_run_id",
            (COMMIT,)).fetchone()[0]
        for target, area, bucket, n, predictor in (
                ("Robbery", "75", "all", 120, "model"), ("Robbery", "all", "57-91", 4000, "model"),
                ("Robbery", "75", "all", 120, "seasonal_naive"),
                ("Burglary", "75", "all", 300, "model")):
            conn.execute(
                "INSERT INTO forecast_evaluation (evaluation_run_id, model_run_id, predictor, "
                "crime_target, geography_type, geography_id, horizon_bucket, period_start, "
                "period_end, n, actual_total, predicted_total, mae, wape, rmse, "
                "poisson_deviance, bias, interval_coverage, interval_n, interval_level) VALUES "
                "(%s, 'run-30', %s, %s, 'precinct', %s, %s, '2026-04-01', '2026-06-30', %s, "
                "100, 95, 1.234, 0.412, 1.6, 1.1, -0.118, 0.79, %s, 0.8)",
                (rid, predictor, target, area, bucket, n, n))
    yield name
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA {name} CASCADE")


@pytest.fixture
def db(monkeypatch, schema):
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row

    @contextlib.asynccontextmanager
    async def connection(_db=None):
        conn = await AsyncConnection.connect(DSN, autocommit=True, row_factory=dict_row,
                                             options=f"-c search_path={schema}")
        try:
            await conn.execute("SET default_transaction_read_only = on")  # as ai_agent
            yield conn
        finally:
            await conn.close()

    s = SimpleNamespace(pg_analytics_db="analytics", max_result_rows=1000)
    monkeypatch.setattr(forecast_tool, "connection", connection)
    monkeypatch.setattr(forecast_tool, "settings", lambda: s)
    monkeypatch.setattr(pg_tool, "settings", lambda: s)
    return schema


@pytest.mark.asyncio
async def test_forecast_rows_carry_full_precision_and_cutoff(db):
    cols, rows, truncated = await forecast_tool.crime_type_forecast(
        P75, ["Robbery"], DATES[0], DATES[-1])
    assert not truncated and len(rows) == 7
    shown_cols, shown, exact = forecast_tool.split_exact(cols, rows)
    assert shown_cols == ["date", "crime_type", "predicted", "low", "high"]
    assert [r["predicted"] for r in shown] == [round(v, 1) for v in EXACT]  # display unchanged
    assert [e["predicted"] for e in exact] == EXACT  # the newest batch, full precision
    assert {e["cutoff"] for e in exact} == {CUTOFF.isoformat()}
    derived = quant.compute(["area", *shown_cols], [{"area": "P75", **r} for r in shown], exact,
                            ["total", "mean"])
    assert derived[0]["display"] == "22.41" and derived[1]["display"] == "3.20"
    assert all(quant.verify(d, [{"area": "P75", **r} for r in shown]) == [] for d in derived)


@pytest.mark.asyncio
async def test_lineage_matches_only_the_issued_values_shown(db):
    cols, rows, _ = await forecast_tool.crime_type_forecast(P75, ["Robbery"], DATES[0], DATES[-1])
    _, shown, exact = forecast_tool.split_exact(cols, rows)
    ledger = await forecast_tool.lineage(P75, "Robbery", DATES, [CUTOFF])
    assert len(ledger) == 7
    lin = quant.lineage_summary(shown, exact, ledger, "user_explicit", "per_area")
    # the last day was issued earlier with another value: not the forecast shown
    assert lin["status"] == "partial" and lin["matched"] == 6
    assert lin["model_version"] == ["7"] and lin["code_commit"] == [COMMIT]
    assert lin["horizon_days"] == [80, 81, 82, 83, 84, 85]
    assert lin["training_data_cutoff"] == [CUTOFF.isoformat()]


@pytest.mark.asyncio
async def test_evaluations_read_model_slices_only(db):
    rows = await forecast_tool.evaluations(P75, "Robbery", "57-91")
    assert {(r["crime_target"], r["geography_id"], r["horizon_bucket"]) for r in rows} == {
        ("Robbery", "75", "all"), ("Robbery", "all", "57-91")}  # no baselines, no Burglary
    ev = quant.pick_evaluation(rows, "Robbery", "75", "75th Precinct", "precinct", "57-91",
                               ["run-42"])
    assert ev["status"] == "available" and ev["exact_slice"] and ev["n"] == 120
    assert ev["slice"] == "Robbery, 75th Precinct, all horizons"
    assert ev["same_model_run"] is False and ev["model_version"] == "5"
    assert ev["outcome_data_version"] == "nypd-2026q3"


@pytest.mark.asyncio
async def test_total_forecast_keeps_its_display_column(db):
    import psycopg

    with psycopg.connect(DSN, autocommit=True, options=f"-c search_path={db}") as conn:
        conn.execute("CREATE TABLE predictions (geography_type text, geography_id text, "
                     "date date, predicted_count double precision)")
        conn.cursor().executemany("INSERT INTO predictions VALUES ('precinct', '75', %s, %s)",
                                  [(d, 40.04 + i) for i, d in enumerate(DATES)])
    cols, rows, _ = await forecast_tool.total_forecast(P75, DATES[0], DATES[1])
    shown_cols, shown, exact = forecast_tool.split_exact(cols, rows)
    assert shown_cols == ["date", "predicted_crimes"]
    assert [float(r["predicted_crimes"]) for r in shown] == [40.0, 41.0]
    assert [e["predicted"] for e in exact] == [40.04, 41.04]
