"""Loaded, as airflow_local_settings.py, by every process of the throwaway Airflow in
test_credentials_not_persisted.py.

Docker is replaced by a client whose containers behave as badly as they can: they print every
variable they were given, alone and inside a URL, and end with a password as the last line. The
tasks that need the real services are replaced by one that prints and returns the same.
"""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote_plus

from airflow.providers.docker.hooks.docker import DockerHook

SEEN = Path(os.environ["RUNTIME_TEST_SEEN"])  # outside Airflow's folder; holds hashes only
FAIL = Path(os.environ["RUNTIME_TEST_FAIL"])  # exists: every container and callable fails
SECRETS = ("PG_PASSWORD", "AWS_SECRET_ACCESS_KEY", "NEO4J_PASSWORD")


class Client:
    def __init__(self):
        self.env = {}

    def images(self, name=None):
        return [name]

    def create_host_config(self, **kw):
        return kw

    def create_container(self, command=None, environment=None, **kw):
        self.env = dict(environment or {})
        hashed = {k: hashlib.sha256(str(v).encode()).hexdigest() for k, v in self.env.items()}
        with SEEN.open("a") as f:
            f.write(json.dumps({"command": command, "env": hashed}) + "\n")
        return {"Id": "fake"}

    def attach(self, **kw):
        for k, v in self.env.items():
            yield f"{k}={v}\nurl postgresql://u:{quote_plus(str(v))}@postgres/db\n".encode()
        secret = next((self.env[k] for k in SECRETS if k in self.env), "no secret")
        yield f"finished with {secret}".encode()

    def start(self, *_a):
        pass

    def wait(self, *_a):
        return {"StatusCode": int(FAIL.exists())}

    def remove_container(self, *_a, **_k):
        pass


DockerHook.api_client = property(lambda self: self.__dict__.setdefault("_fake", Client()))


def careless(**_):
    text = " ".join(f"{os.environ[k]} {quote_plus(os.environ[k])}" for k in SECRETS)
    print("connecting with", text)
    if FAIL.exists():
        raise RuntimeError(f"could not connect with {text}")


def task_policy(task):
    if task.task_id in ("sync_graph", "record_ledger"):
        task.python_callable, task.retries = careless, 0
    elif task.task_id == "needs_training":
        task.python_callable = lambda **_: "train"
    task.retries = 0
