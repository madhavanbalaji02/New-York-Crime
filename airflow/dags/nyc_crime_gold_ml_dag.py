"""Per-crime-type forecasts with likely ranges (gold_ml/studio.py) ->
nyc_crime_analytics.studio_area_snapshot.

Nightly at 23:30 New York time (after predict_daily), and right after the ETL DAG loads new
data. Each area type trains and scores on its own, one after another to bound memory.
"""

from __future__ import annotations

import pendulum
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

from nyc_crime_scripts.task_secrets import mask_environment_secrets

mask_environment_secrets()  # in the log of every task of this DAG


def studio(area_type: str) -> dict:
    from nyc_crime_scripts.gold_ml.studio import run

    return run(area_type)


with DAG(
    dag_id="nyc_crime_gold_ml",
    description="Per-crime-type forecasts per area -> studio_area_snapshot",
    schedule="30 23 * * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": pendulum.duration(minutes=5)},
    tags=["nyc-crime", "ml"],
) as dag:
    previous = None
    for area_type in ("precinct", "council_district", "neighborhood"):
        task = PythonOperator(task_id=f"studio_{area_type}", python_callable=studio,
                              op_kwargs={"area_type": area_type},
                              # a retrain takes ~1 h 40 min (65 min training, 35 writing)
                              execution_timeout=pendulum.duration(hours=3))
        if previous:
            previous >> task
        previous = task
