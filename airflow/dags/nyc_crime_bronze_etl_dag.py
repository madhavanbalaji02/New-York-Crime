"""NYPD data pipeline: NYC Open Data -> Iceberg (bronze, silver, gold) -> Postgres.

Runs every morning, but NYPD republishes its files only about once a quarter (and the historic
file once a year), so on most days `ingest` finds nothing new and the run stops at
`anything_new`. When a file changed:

    ensure_boundaries -> ingest -> anything_new -> silver -> quality -> gold -> load_postgres
        -> demographics (victim/suspect profiles, aggregated by Socrata; demographics.py)
        -> subway (crime per rider by station, with MTA ridership; subway.py)
        -> trigger gold_ml (per-crime-type forecasts)
        -> trigger predict_daily with retrain (total forecasts)
        -> trigger neo4j_sync (chat assistant's graph + knowledge corpus)
    ensure_boundaries -> shootings (separate dataset with its own version check; shootings.py)

Trigger it by hand with {"force": true} to rebuild everything from the current files.
"""

from __future__ import annotations

import pendulum
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from airflow.providers.standard.operators.python import PythonOperator, ShortCircuitOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG, Param

from nyc_crime_scripts.task_secrets import mask_environment_secrets

mask_environment_secrets()  # in the log of every task of this DAG

SCRIPTS = "/opt/airflow/project/nyc_crime_scripts"


def ensure_boundaries(params) -> dict:
    from nyc_crime_scripts import storage
    from nyc_crime_scripts.boundaries import refresh_boundaries
    from nyc_crime_scripts.config import settings

    storage.ensure_buckets(settings().minio_bucket, settings().lakehouse_bucket)
    current = storage.get_json("boundaries/full/neighborhoods.geojson")
    # Files written before populations were added lack properties.population: refresh them.
    present = current is not None and all(
        "population" in f["properties"] for f in current["features"])
    if present and not params["force"]:
        return {"refreshed": False}
    return {"refreshed": True, **refresh_boundaries()}


def demographics() -> dict:
    from nyc_crime_scripts.demographics import refresh

    return refresh()


def subway() -> dict:
    from nyc_crime_scripts.subway import refresh

    return refresh()


def shootings(params) -> dict:
    from nyc_crime_scripts.shootings import refresh

    return refresh(force=bool(params["force"]))


def ingest(params) -> dict:
    from nyc_crime_scripts.bronze.ingest_socrata import ingest as run

    return run(force=bool(params["force"]))


def anything_new(ti, params) -> bool:
    result = ti.xcom_pull(task_ids="ingest") or {}
    return bool(params["force"] or result.get("changed"))


def spark_job(task_id: str, script: str, **kwargs) -> SparkSubmitOperator:
    return SparkSubmitOperator(
        task_id=task_id,
        application=f"{SCRIPTS}/{script}",
        conn_id="spark_default",
        name=f"nyc_crime_{task_id}",
        # Client mode: the driver JVM starts here, so its memory must be set at submit time.
        # Executor memory, the master URL and the catalogs come from lakehouse.spark_session
        # (SPARK_EXECUTOR_MEMORY, SPARK_MASTER in infra/.env).
        driver_memory="2g",
        verbose=False,
        **kwargs,
    )


with DAG(
    dag_id="nyc_crime_bronze_etl",
    description="NYPD complaints + arrests -> Iceberg -> Postgres",
    schedule="0 6 * * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    params={"force": Param(False, type="boolean",
                           description="Download and rebuild even if nothing changed")},
    default_args={"retries": 1, "retry_delay": pendulum.duration(minutes=10)},
    tags=["nyc-crime", "etl"],
) as dag:
    boundaries = PythonOperator(task_id="ensure_boundaries", python_callable=ensure_boundaries)
    # The download resumes from its checkpoints (bronze/ingest_socrata.py), so a retry after a
    # Socrata outage, a timeout or a sleeping laptop loses at most one page: retry generously.
    pull = PythonOperator(task_id="ingest", python_callable=ingest,
                          execution_timeout=pendulum.duration(hours=3), retries=6)
    gate = ShortCircuitOperator(task_id="anything_new", python_callable=anything_new)
    silver = spark_job("silver", "silver/build_silver.py")
    quality = spark_job("quality", "silver/quality.py")
    gold = spark_job("gold", "gold/build_gold.py")
    load = spark_job("load_postgres", "load/load_postgres.py")
    # After the load: it runs when the files changed, and reads the same published versions.
    profiles = PythonOperator(task_id="demographics", python_callable=demographics)
    stations = PythonOperator(task_id="subway", python_callable=subway)
    # Its own branch: shootings have their own file and version, so the complaint gate
    # doesn't apply.
    shooting_task = PythonOperator(task_id="shootings", python_callable=shootings)
    downstream = [
        TriggerDagRunOperator(task_id="trigger_gold_ml", trigger_dag_id="nyc_crime_gold_ml"),
        TriggerDagRunOperator(task_id="trigger_predict_daily",
                              trigger_dag_id="nyc_crime_predict_daily", conf={"retrain": True}),
        TriggerDagRunOperator(task_id="trigger_neo4j_sync", trigger_dag_id="nyc_crime_neo4j_sync"),
    ]
    boundaries >> pull >> gate >> silver >> quality >> gold >> load >> downstream
    load >> [profiles, stations]
    boundaries >> shooting_task
