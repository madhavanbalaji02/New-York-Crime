"""Rolling-origin backtest of the per-crime-type forecasts (gold_ml/backtest.py) and its
report-only gate report (gold_ml/gate.py). Manual only: it retrains the served models once per
origin, so it never runs on a schedule. It refuses to start while another training or
backtest process holds the training lock, and stops when a memory or disk budget is exceeded
(gold_ml/resources.py). It never changes the MLflow @champion alias.
"""

from __future__ import annotations

import pendulum
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG, Param

from nyc_crime_scripts.task_secrets import mask_environment_secrets

mask_environment_secrets()  # in the log of every task of this DAG


def backtest(params) -> dict:
    from nyc_crime_scripts.gold_ml.backtest import run

    return run(params["area_type"], int(params["origins"]), int(params["max_horizon"]),
               bool(params["include_glm"]))


def gate_report(ti) -> dict:
    import psycopg

    from nyc_crime_scripts.config import settings
    from nyc_crime_scripts.gold_ml import gate, ledger

    commit = ledger.deployed_commit()  # the report's own code; the backtest keeps its commit
    result = ti.xcom_pull(task_ids="backtest")
    s = settings()
    with psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as conn, conn.transaction():
        area_type, model_name = conn.execute(
            "SELECT area_type, model_name FROM forecast_backtest_run "
            "WHERE backtest_run_id = %s", (result["backtest_run_id"],)).fetchone()
        champion = gate.current_champion(conn, model_name)
        forward = gate.forward_evidence(conn, champion) if champion else {}
        decision = gate.decide(gate.backtest_evidence(conn, result["backtest_run_id"]), None,
                               forward, None)
        gate.record(conn, area_type, model_name, result["backtest_run_id"], champion,
                    "backtest", decision, None, commit)
    return decision.as_json() | {"checks": len(decision.checks)}


with DAG(
    dag_id="nyc_crime_forecast_backtest",
    description="Rolling-origin backtest + report-only gate report (manual)",
    schedule=None,
    start_date=pendulum.datetime(2026, 12, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    params={
        "area_type": Param("precinct", enum=["precinct", "council_district", "neighborhood"]),
        "origins": Param(3, type="integer", minimum=1, maximum=12),
        "max_horizon": Param(91, type="integer", minimum=1, maximum=150),
        "include_glm": Param(False, type="boolean"),
    },
    tags=["nyc-crime", "ml"],
) as dag:
    run_backtest = PythonOperator(task_id="backtest", python_callable=backtest,
                                  execution_timeout=pendulum.duration(hours=6))
    report = PythonOperator(task_id="gate_report", python_callable=gate_report)
    run_backtest >> report
