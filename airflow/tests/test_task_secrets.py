"""Passwords stay out of what Airflow stores: checks that need no Airflow.
tests_runtime/ runs the DAGs on a real one."""

import ast
import re
from pathlib import Path

import pytest

from nyc_crime_scripts.task_secrets import SECRET_NAME, environment_secrets, scrub

DAGS = sorted((Path(__file__).parents[1] / "dags").glob("*.py"))
ALLOWED = {"secret_env"}  # names only; read when the task runs


def stored_secrets(source: str) -> list[str]:
    """Every operator argument that names a secret, with the file's constants written out."""
    tree = ast.parse(source)
    constants = {t.id: ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 for t in n.targets if isinstance(t, ast.Name)}
    found = []
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        for kw in call.keywords:
            used = {n.id for n in ast.walk(kw.value) if isinstance(n, ast.Name)}
            text = " ".join([ast.unparse(kw.value), *(constants.get(u, "") for u in used)])
            if kw.arg not in ALLOWED and SECRET_NAME.search(text):
                found.append(str(kw.arg))
    return found


@pytest.mark.parametrize("path", DAGS, ids=lambda p: p.stem)
def test_a_dag_stores_no_secret_and_hides_them_in_its_logs(path):
    source = path.read_text()
    assert stored_secrets(source) == []
    assert re.search(r"^mask_environment_secrets\(\)", source, re.M)
    assert "import DockerOperator" not in source, "use SecretDockerOperator"


@pytest.mark.parametrize("old", [
    'KEYS = ("PG_PASSWORD",)\nDockerOperator(environment={k: k for k in KEYS})',
    'DockerOperator(private_environment={"NEO4J_PASSWORD": os.environ["NEO4J_PASSWORD"]})',
    'SparkSubmitOperator(conf={"x": os.environ["MINIO_SECRET_KEY"]})',
    'DockerOperator(command=f"run --password {os.environ[\'PG_PASSWORD\']}")',
    'PythonOperator(op_kwargs={"key": os.environ["SOCRATA_APP_TOKEN"]})',
])
def test_the_check_sees_a_stored_secret(old):
    assert stored_secrets(old)


def test_scrub_hides_a_secret_in_every_written_form():
    secret = "made up/p@ss+word"
    dirty = {"a": [f"x {secret}", ("postgresql://u:made+up%2Fp%40ss%2Bword@h/db", 3)],
             f"k{secret}": "made%20up%2Fp%40ss%2Bword", "n": None}
    assert scrub(dirty, [secret]) == {
        "a": ["x ***", ("postgresql://u:***@h/db", 3)], "k***": "***", "n": None}
    assert scrub("left alone", ["", "other-secret"]) == "left alone"


def test_secrets_are_found_by_name_and_short_placeholders_are_not(monkeypatch):
    monkeypatch.setenv("SOME_PASSWORD", "made-up-long-value")
    monkeypatch.setenv("OTHER_SECRET_KEY", "minio")
    monkeypatch.setenv("PG_USER", "a-long-user-name")
    found = environment_secrets()
    assert "made-up-long-value" in found
    assert "minio" not in found and "a-long-user-name" not in found
