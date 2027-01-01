"""DockerOperator for tasks whose container needs a password.

DockerOperator's `environment` is a template field: Airflow writes it to the serialized DAG and to
the rendered templates of every run. Here a DAG names the variables it needs in `secret_env`. Their
values are read from the worker's environment when the task runs, given to the container, and
forgotten again. They are hidden in the log, and removed from the container's last line of output,
which DockerOperator returns and Airflow stores.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from airflow.providers.docker.operators.docker import DockerOperator

from nyc_crime_scripts.task_secrets import SECRET_NAME, environment_secrets, mask, scrub


class SecretDockerOperator(DockerOperator):
    def __init__(self, *, secret_env: Sequence[str] = (), environment: dict | None = None,
                 **kwargs: Any) -> None:
        stored = [k for k in environment or {} if SECRET_NAME.search(k)]
        if stored:
            raise ValueError(f"{', '.join(stored)} would be stored by Airflow: use secret_env")
        if kwargs.get("private_environment"):
            raise ValueError("private_environment is read when the DAG is parsed: use secret_env")
        super().__init__(environment=environment, **kwargs)
        self.secret_env = tuple(secret_env)

    def execute(self, context: Any) -> Any:
        values = {k: os.environ[k] for k in self.secret_env if k in os.environ}
        hidden = [*values.values(), *environment_secrets()]
        mask(hidden)
        self._private_environment = values
        try:
            return scrub(super().execute(context), hidden)
        finally:
            self._private_environment = {}
