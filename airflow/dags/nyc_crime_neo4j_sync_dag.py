"""Chat assistant's knowledge: Postgres -> Neo4j crime graph, then the knowledge corpus.

    sync_graph       upsert the last GRAPH_WINDOW_YEARS of complaints (graph/neo4j_crime_graph.py)
    build_knowledge  example queries, glossary and area profiles with their embeddings, and the
                     place-name index (rag/ knowledge.build, run in the chat service's image so
                     the corpus is built by the same code that queries it)

Triggered by the ETL DAG after new data, and weekly as a safety net (Sunday 02:00).
"""

from __future__ import annotations

import os

import pendulum
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

from nyc_crime_scripts.docker_task import SecretDockerOperator
from nyc_crime_scripts.task_secrets import mask_environment_secrets

mask_environment_secrets()  # in the log of every task of this DAG

RAG_IMAGE = os.environ.get("RAG_IMAGE", "nyc-crime-rag:latest")
NETWORK = os.environ.get("DOCKER_NETWORK", "nyc-crime-net")


def sync_graph() -> dict:
    from nyc_crime_scripts.graph.neo4j_crime_graph import sync

    return sync()


with DAG(
    dag_id="nyc_crime_neo4j_sync",
    description="Crime graph + knowledge corpus for the chat assistant",
    schedule="0 2 * * 0",
    start_date=pendulum.datetime(2026, 12, 1, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": pendulum.duration(minutes=10)},
    tags=["nyc-crime", "graph"],
) as dag:
    graph = PythonOperator(task_id="sync_graph", python_callable=sync_graph,
                           execution_timeout=pendulum.duration(hours=2))
    knowledge = SecretDockerOperator(
        task_id="build_knowledge",
        image=RAG_IMAGE,
        command="python -m nyc_crime_rag.knowledge.build",
        environment={
            "NEO4J_URI": os.environ.get("NEO4J_URI", "bolt://neo4j:7687"),
            "NEO4J_USER": os.environ.get("NEO4J_USER", "neo4j"),
            "EMBEDDINGS_URL": os.environ.get("EMBEDDINGS_URL", "http://embeddings:80"),
        },
        secret_env=("NEO4J_PASSWORD",),  # read when the task runs, and never stored
        network_mode=NETWORK,
        docker_url="unix://var/run/docker.sock",
        auto_remove="success",
        mount_tmp_dir=False,
    )
    graph >> knowledge
