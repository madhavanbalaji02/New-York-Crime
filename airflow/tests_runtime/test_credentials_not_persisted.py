"""The real DAG files on a real Airflow (scheduler, database, log files), with made-up passwords.

Nothing outside a temporary folder is used: Docker, PostgreSQL, MinIO and Neo4j are replaced
(stand_ins.py). After a good and a failed run, no password may be in any file Airflow
wrote. A task written the old way runs beside them: its password must be found, or the search
itself is broken.

Needs Airflow and the Docker provider, which the other tests do not (CI: "Credentials are not
persisted"). Run: pytest tests_runtime
"""

import hashlib
import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote_plus

import pytest

pytest.importorskip("airflow.providers.docker")

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DAGS = {"nyc_crime_predict_daily", "nyc_crime_neo4j_sync", "old_way"}
OLD_WAY = '''
import os
import pendulum
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG
with DAG("old_way", schedule=None, start_date=pendulum.datetime(2026, 1, 1)):
    DockerOperator(task_id="t", image="i", mount_tmp_dir=False,
                   environment={"OLD_WAY": os.environ["OLD_WAY_VALUE"]})
'''


def made_up(name: str) -> str:
    return f"{name}-{secrets.token_hex(8)}@+/ x{secrets.token_hex(4)}"  # differs inside a URL


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Airflow:
    def __init__(self, root: Path):
        self.home, self.dags = root / "home", root / "dags"
        self.seen, self.fail = root / "seen.jsonl", root / "fail"
        (self.home / "config").mkdir(parents=True)
        shutil.copy(HERE / "stand_ins.py", self.home / "config" / "airflow_local_settings.py")
        self.dags.mkdir()
        for name in ("predict_daily", "neo4j_sync"):
            shutil.copy(PROJECT / "dags" / f"nyc_crime_{name}_dag.py", self.dags)
        (self.dags / "old_way.py").write_text(OLD_WAY)
        self.secrets = {k: made_up(k) for k in (
            "PG_PASSWORD", "AWS_SECRET_ACCESS_KEY", "MINIO_SECRET_KEY", "NEO4J_PASSWORD")}
        self.old_way = made_up("OLDWAY")
        port = free_port()
        keep = ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT")
        self.env = {k: os.environ[k] for k in keep if k in os.environ} | self.secrets | {
            "OLD_WAY_VALUE": self.old_way, "PG_USER": "made_up_user", "NEO4J_USER": "neo4j",
            "AWS_ACCESS_KEY_ID": "made_up_key", "PYTHONPATH": str(PROJECT),
            "RUNTIME_TEST_SEEN": str(self.seen), "RUNTIME_TEST_FAIL": str(self.fail),
            "AIRFLOW_HOME": str(self.home), "AIRFLOW__CORE__DAGS_FOLDER": str(self.dags),
            "AIRFLOW__CORE__LOAD_EXAMPLES": "false", "AIRFLOW__API__PORT": str(port),
            "AIRFLOW__CORE__EXECUTION_API_SERVER_URL": f"http://127.0.0.1:{port}/execution/",
            "AIRFLOW__API__HOST": "127.0.0.1", "AIRFLOW__API__WORKERS": "1",
            "AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS": "true",
            "AIRFLOW__CORE__EXECUTOR": "LocalExecutor", "AIRFLOW__CORE__PARALLELISM": "4",
            "AIRFLOW__API_AUTH__JWT_SECRET": secrets.token_hex(32),
            "NO_PROXY": "*", "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES"}
        self.out = (root / "processes.log").open("w")
        self.running: list[subprocess.Popen] = []

    def cli(self, *args: str) -> str:
        done = subprocess.run([sys.executable, "-m", "airflow", *args], env=self.env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout

    def start(self) -> None:
        self.cli("db", "migrate")
        for what in ("api-server", "dag-processor", "scheduler"):
            self.running.append(subprocess.Popen(
                [sys.executable, "-m", "airflow", what], env=self.env, stdout=self.out,
                stderr=subprocess.STDOUT, start_new_session=True))
        self.until(lambda: {r[0] for r in self.sql("SELECT dag_id FROM serialized_dag")} >= DAGS)
        for dag in DAGS:
            self.cli("dags", "unpause", dag)

    def stop(self) -> None:
        for p in self.running:
            p.terminate()
        for p in self.running:
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                p.kill()
        self.out.close()

    def sql(self, query: str) -> list[tuple]:
        try:
            with sqlite3.connect(f"file:{self.home}/airflow.db?mode=ro", uri=True) as c:
                return c.execute(query).fetchall()
        except sqlite3.OperationalError:
            return []

    def until(self, ready, seconds: int = 150) -> None:
        end = time.time() + seconds
        while not ready():
            if time.time() > end or any(p.poll() is not None for p in self.running):
                tail = Path(self.out.name).read_text()[-3000:]
                pytest.fail(f"Airflow did not get there: {tail}")
            time.sleep(1)

    def run(self, run_id: str) -> dict[tuple[str, str], str]:
        for dag in DAGS:
            self.cli("dags", "trigger", dag, "--run-id", run_id)
        where = f"FROM dag_run WHERE run_id = '{run_id}' AND state IN ('success', 'failed')"
        self.until(lambda: self.sql(f"SELECT count(*) {where}") == [(len(DAGS),)])
        return {(d, t): s for d, t, s in self.sql(
            f"SELECT dag_id, task_id, state FROM task_instance WHERE run_id = '{run_id}'")}

    def files_with(self, value: str) -> list[str]:
        forms = [value.encode(), quote_plus(value).encode(), json.dumps(value)[1:-1].encode()]
        return [str(p.relative_to(self.home)) for p in self.home.rglob("*")
                if p.is_file() and any(f in p.read_bytes() for f in forms)]


@pytest.fixture(scope="module")
def airflow(tmp_path_factory):
    a = Airflow(tmp_path_factory.mktemp("airflow"))
    try:
        a.start()
        a.good = a.run("good")
        a.fail.touch()
        a.bad = a.run("bad")
        yield a
    finally:
        a.stop()


def test_the_pipelines_still_run(airflow):
    ours = {k: v for k, v in airflow.good.items() if k[0] != "old_way"}
    assert len(ours) == 9 and set(ours.values()) == {"success"}


def test_every_container_gets_its_password(airflow):
    def hashed(name):
        return hashlib.sha256(airflow.secrets[name].encode()).hexdigest()

    seen = [json.loads(x) for x in airflow.seen.read_text().splitlines()]
    backend = [x["env"] for x in seen if "nyc_crime_backend" in (x["command"] or "")]
    graph = [x["env"] for x in seen if "knowledge.build" in (x["command"] or "")]
    assert len(backend) >= 6 and graph  # 5 good and 1 failed; unpausing may add a scheduled run
    for env in backend:
        assert env["PG_PASSWORD"] == hashed("PG_PASSWORD")
        assert env["AWS_SECRET_ACCESS_KEY"] == hashed("AWS_SECRET_ACCESS_KEY")
        assert "PG_USER" in env and "NEO4J_PASSWORD" not in env  # each gets only its own
    for env in graph:
        assert env["NEO4J_PASSWORD"] == hashed("NEO4J_PASSWORD") and "PG_PASSWORD" not in env


def test_a_failing_container_and_a_failing_callable_fail_their_task(airflow):
    assert airflow.bad["nyc_crime_predict_daily", "data_quality"] == "failed"
    assert airflow.bad["nyc_crime_predict_daily", "predict"] == "upstream_failed"
    assert airflow.bad["nyc_crime_neo4j_sync", "sync_graph"] == "failed"


def test_no_password_is_in_anything_airflow_wrote(airflow):
    """The database (settings, templates, serialized DAGs, results) and every log file."""
    logs = "".join(p.read_text() for p in (airflow.home / "logs").rglob("*.log"))
    assert "finished with" in logs and "could not connect with" in logs  # the lines are there
    found = {name: airflow.files_with(value) for name, value in airflow.secrets.items()}
    assert not any(found.values()), found


def test_the_search_finds_a_password_stored_the_old_way(airflow):
    assert "airflow.db" in airflow.files_with(airflow.old_way)
