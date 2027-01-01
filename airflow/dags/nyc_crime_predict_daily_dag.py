"""Total daily crime forecasts per area (backend ml/), written to the `predictions` table.

Runs nightly at 23:00 New York time: "today" moves every day even when the data doesn't, and
the forecast always has to reach forecast_days_ahead days past it. Runs inside the backend's
training image (DockerOperator; the same source as the API plus the ml extra), so the model
code that serves predictions is exactly the code that trains them.

    [retrain?] -> train -> predict           (train when triggered with {"retrain": true},
             \\-> predict                      e.g. by the ETL DAG after new data, or when no
                                               champion model exists yet)
    predict -> record_ledger                   the issued forecast into the forecast ledger
                                               (gold_ml/backend_ledger.py; never trains)
"""

from __future__ import annotations

import os

import pendulum
from airflow.providers.standard.operators.python import BranchPythonOperator, PythonOperator
from airflow.sdk import DAG, Param

from nyc_crime_scripts.docker_task import SecretDockerOperator
from nyc_crime_scripts.task_secrets import mask_environment_secrets

mask_environment_secrets()  # in the log of every task of this DAG

# The training image (backend/Dockerfile, target training): the serving image has no ML packages.
BACKEND_IMAGE = os.environ.get("BACKEND_IMAGE", "nyc-crime-backend-training:latest")
NETWORK = os.environ.get("DOCKER_NETWORK", "nyc-crime-net")
# Passed through from the Airflow container's own environment (infra/.env). Airflow stores these.
ENV_KEYS = ("PG_HOST", "PG_PORT", "PG_USER", "PG_DB", "MLFLOW_TRACKING_URI",
            "FORECAST_DAYS_AHEAD", "MLFLOW_S3_ENDPOINT_URL", "AWS_ACCESS_KEY_ID")
# Read when the task runs, and never stored (nyc_crime_scripts/docker_task.py).
SECRET_KEYS = ("PG_PASSWORD", "AWS_SECRET_ACCESS_KEY")


def backend_task(task_id: str, module: str, args: str = "", **kwargs) -> SecretDockerOperator:
    """Runs `python -m nyc_crime_backend.<module>` in the backend image."""
    return SecretDockerOperator(
        task_id=task_id,
        image=BACKEND_IMAGE,
        command=f"python -m nyc_crime_backend.{module} {args}".strip(),
        environment={k: os.environ[k] for k in ENV_KEYS if k in os.environ},
        secret_env=SECRET_KEYS,
        network_mode=NETWORK,
        docker_url="unix://var/run/docker.sock",
        auto_remove="success",
        mount_tmp_dir=False,  # Docker Desktop cannot bind-mount the Airflow container's /tmp
        **kwargs,
    )


def record_ledger() -> list[dict]:
    from nyc_crime_scripts.gold_ml.backend_ledger import run

    return run()


def needs_training(params) -> str:
    if params.get("retrain"):
        return "train"
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    try:
        MlflowClient(os.environ.get("MLFLOW_TRACKING_URI")).get_model_version_by_alias(
            "crime_count_precinct", "champion")
        return "predict"
    except MlflowException:
        return "train"


with DAG(
    dag_id="nyc_crime_predict_daily",
    description="LightGBM total-crime forecasts per area -> predictions",
    schedule="0 23 * * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    params={"retrain": Param(False, type="boolean", description="Retrain before predicting")},
    default_args={"retries": 1, "retry_delay": pendulum.duration(minutes=5)},
    tags=["nyc-crime", "ml"],
) as dag:
    # Checks the loaded data first: a failed check (rows lost, duplicates, future dates) stops
    # the run so nothing is forecast from a broken load. Warnings are stored and shown.
    quality = backend_task("data_quality", "quality")
    branch = BranchPythonOperator(task_id="needs_training", python_callable=needs_training)
    train = backend_task("train", "ml.train")
    # Past-date predictions next to actuals for the trend chart, scored against reality.
    backtest = backend_task("backtest", "ml.backtest", "--days 730")
    # Replays the new champion's forecast over the days it never saw: the forecast ranges.
    intervals = backend_task("intervals", "ml.intervals")
    predict = backend_task(
        "predict", "ml.predict_daily", trigger_rule="none_failed_min_one_success"
    )
    ledger = PythonOperator(task_id="record_ledger", python_callable=record_ledger,
                            execution_timeout=pendulum.duration(minutes=20))
    quality >> branch >> [train, predict]
    train >> backtest >> intervals >> predict
    predict >> ledger
