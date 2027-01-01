"""Keeps the pipeline's credentials out of what Airflow stores.

Every Airflow container gets the passwords as environment variables (infra/.env). Airflow saves a
task's settings, its rendered templates, its result (XCom) and its log, so a password that reaches
any of them is also in every backup of Airflow's database or log folder.

mask_environment_secrets()  called by every DAG file: Airflow replaces the values by *** in logs.
scrub()                     the same for a value that is returned, because results are not masked.
nyc_crime_scripts/docker_task.py hands passwords to a container without storing them.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, quote_plus

# The names of secrets in the environment, never their values.
SECRET_NAME = re.compile(r"PASSWORD|SECRET|TOKEN|API_KEY|FERNET_KEY|PRIVATE_KEY")
# A shorter value is more likely a placeholder, and hiding it would blank out ordinary words.
MIN_LENGTH = 8
HIDDEN = "***"


def environment_secrets() -> list[str]:
    return [v for k, v in os.environ.items() if SECRET_NAME.search(k) and len(v) >= MIN_LENGTH]


def written_forms(secrets: Iterable[str]) -> list[str]:
    """Each value as it is and as it looks inside a connection URL, longest first."""
    forms = {f for s in secrets if s for f in (s, quote(s, safe=""), quote_plus(s))}
    return sorted(forms, key=len, reverse=True)


def mask(secrets: Iterable[str]) -> None:
    """Hides the values in the logs of this task, in its own process and in its supervisor."""
    try:
        from airflow.sdk.log import mask_secret
    except ImportError:  # the scripts also run, and are tested, without Airflow
        return
    for form in written_forms(secrets):
        mask_secret(form)


def mask_environment_secrets() -> None:
    mask(environment_secrets())


def scrub(value: Any, secrets: Iterable[str]) -> Any:
    """The same value with every secret replaced: for text, and inside lists and dicts."""
    forms = written_forms(secrets)

    def clean(v: Any) -> Any:
        if isinstance(v, str):
            for form in forms:
                v = v.replace(form, HIDDEN)
            return v
        if isinstance(v, dict):
            return {clean(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(clean(x) for x in v)
        return v

    return clean(value)
