"""Forecast versus actual (gold_ml/forecast_eval.py): issued forecasts scored against finalized
actual counts, into the forecast ledger (nyc_crime_analytics).

Nightly at 05:00 New York time, after the nightly forecasts. Each run checks the lakehouse's
data version: a version already evaluated is a no-op, so real work happens only when the ETL
has loaded new NYPD data (about quarterly). This DAG never trains or promotes a model.
"""

from __future__ import annotations

import pendulum
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

from nyc_crime_scripts.task_secrets import mask_environment_secrets

mask_environment_secrets()  # in the log of every task of this DAG


def evaluate(area_type: str) -> dict:
    from nyc_crime_scripts.gold_ml.forecast_eval import run

    return run(area_type)


with DAG(
    dag_id="nyc_crime_forecast_evaluation",
    description="Issued forecasts vs finalized actuals -> forecast ledger (no training)",
    schedule="0 5 * * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": pendulum.duration(minutes=10)},
    tags=["nyc-crime", "ml", "evaluation"],
) as dag:
    previous = None
    for area_type in ("precinct", "council_district", "neighborhood"):
        task = PythonOperator(task_id=f"evaluate_{area_type}", python_callable=evaluate,
                              op_kwargs={"area_type": area_type},
                              execution_timeout=pendulum.duration(minutes=45))
        if previous:
            previous >> task
        previous = task
