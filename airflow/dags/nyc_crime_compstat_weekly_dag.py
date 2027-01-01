"""NYPD CompStat weekly reports (nyc_crime_scripts/compstat.py) -> compstat_weekly.

NYPD replaces the PDFs once a week; checking every morning picks up a new week within a day.
A run where the city report still shows a loaded week does nothing.
"""

from __future__ import annotations

import pendulum
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

from nyc_crime_scripts.task_secrets import mask_environment_secrets

mask_environment_secrets()  # in the log of every task of this DAG


def compstat() -> dict:
    from nyc_crime_scripts.compstat import refresh

    return refresh()


with DAG(
    dag_id="nyc_crime_compstat_weekly",
    description="NYPD CompStat weekly PDFs -> compstat_weekly",
    schedule="0 9 * * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": pendulum.duration(minutes=30)},
    tags=["nyc-crime", "ingest"],
) as dag:
    PythonOperator(task_id="load_compstat", python_callable=compstat,
                   execution_timeout=pendulum.duration(minutes=30))
