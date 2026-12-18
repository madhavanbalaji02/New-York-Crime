"""Resource guards for training and backtests on the shared VM (no GPU; PostgreSQL, Neo4j,
Airflow, the chat service, the API and the website share it).

    one training process   a PostgreSQL advisory lock in nyc_crime_analytics, held by the
                           studio's nightly training and by every backtest; a backtest that
                           cannot take it at once is refused, the nightly run waits a bounded
                           time
    scratch disk           a backtest's temporary files must stay under max_scratch_mb
    free disk              nothing starts with less than min_free_disk_gb free
    memory                 the process's peak RSS is checked between backtest origins
    query time             statement_timeout on the guarded connection
    batch size             ledger inserts are staged in bounded batches (ledger.BATCH_ROWS)
    ledger size            no forecast is written once the ledger's tables (with indexes)
                           exceed max_ledger_gb: the task fails and says so, rather than
                           growing past the VM's budget (e.g. if the data cutoff began to
                           change daily, each night would re-issue a full horizon)

Limits come from the environment so an operator can tighten them without a release. They are
operational budgets (the VM's), not model-quality thresholds.
"""

from __future__ import annotations

import os
import resource
import shutil
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# One key for every training or backtest process (an arbitrary constant: "nyc-ml").
TRAINING_LOCK_KEY = 0x6E79636D6C


class ResourceRefused(RuntimeError):
    """A guard refused to start or continue: the message says which budget."""


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Limits:
    max_rss_mb: float = 5000.0
    max_scratch_mb: float = 2048.0
    min_free_disk_gb: float = 10.0
    statement_timeout_ms: int = 300_000
    lock_wait_seconds: float = 0.0
    max_ledger_gb: float = 10.0

    @classmethod
    def from_env(cls, **overrides) -> Limits:
        values = {
            "max_rss_mb": _env_float("FORECAST_MAX_RSS_MB", cls.max_rss_mb),
            "max_scratch_mb": _env_float("FORECAST_MAX_SCRATCH_MB", cls.max_scratch_mb),
            "min_free_disk_gb": _env_float("FORECAST_MIN_FREE_DISK_GB", cls.min_free_disk_gb),
            "statement_timeout_ms": int(_env_float("FORECAST_STATEMENT_TIMEOUT_MS",
                                                   cls.statement_timeout_ms)),
            "lock_wait_seconds": _env_float("FORECAST_LOCK_WAIT_SECONDS",
                                            cls.lock_wait_seconds),
            "max_ledger_gb": _env_float("FORECAST_MAX_LEDGER_GB", cls.max_ledger_gb),
        }
        return cls(**{**values, **overrides})


def peak_rss_mb() -> float:
    """This process's peak resident memory so far (ru_maxrss: KiB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def check_memory(limits: Limits, where: str) -> float:
    rss = peak_rss_mb()
    if rss > limits.max_rss_mb:
        raise ResourceRefused(f"memory budget exceeded at {where}: peak RSS {rss:.0f} MB > "
                              f"{limits.max_rss_mb:.0f} MB")
    return rss


def check_free_disk(path: str | Path, limits: Limits, need_mb: float = 0.0) -> float:
    """Refuses unless the disk holding `path` keeps min_free_disk_gb free after `need_mb`."""
    free_gb = shutil.disk_usage(path).free / 1024 ** 3
    if free_gb - need_mb / 1024 < limits.min_free_disk_gb:
        raise ResourceRefused(f"free disk {free_gb:.1f} GB would fall below the "
                              f"{limits.min_free_disk_gb:.0f} GB minimum")
    return free_gb


def dir_bytes(path: str | Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def check_scratch(path: str | Path, limits: Limits) -> int:
    used = dir_bytes(path)
    if used > limits.max_scratch_mb * 1024 * 1024:
        raise ResourceRefused(f"scratch disk {used / 1024 ** 2:.0f} MB > "
                              f"{limits.max_scratch_mb:.0f} MB")
    return used


LEDGER_TABLES = ("forecast_model_run", "forecast_issued", "forecast_outcome",
                 "forecast_evaluation_run", "forecast_evaluation", "forecast_backtest_run",
                 "forecast_backtest_metric", "forecast_gate_report")


def ledger_bytes(conn) -> int:
    """Total size of the ledger's tables, indexes and TOAST in the current schema."""
    return int(conn.execute(
        "SELECT coalesce(sum(pg_total_relation_size(c.oid)), 0) FROM pg_class c "
        "WHERE c.relkind = 'r' AND c.relname = ANY(%s) "
        "AND c.relnamespace = current_schema()::regnamespace",
        (list(LEDGER_TABLES),)).fetchone()[0])


def check_ledger_size(conn, limits: Limits) -> int:
    used = ledger_bytes(conn)
    if used > limits.max_ledger_gb * 1024 ** 3:
        raise ResourceRefused(f"forecast ledger is {used / 1024 ** 3:.2f} GB, over its "
                              f"{limits.max_ledger_gb:g} GB budget: nothing was recorded")
    return used


def set_statement_timeout(conn, limits: Limits) -> None:
    conn.execute(f"SET statement_timeout = {int(limits.statement_timeout_ms)}")


@contextmanager
def single_training(conninfo: str, limits: Limits, poll_seconds: float = 5.0
                    ) -> Iterator[None]:
    """Holds the training lock for the block, on a dedicated connection (a session lock is
    released when that connection closes, so a crashed process never leaves it held).
    Waits at most limits.lock_wait_seconds; 0 means refuse at once if another holds it."""
    import psycopg

    with psycopg.connect(conninfo, autocommit=True) as conn:
        deadline = time.monotonic() + limits.lock_wait_seconds
        while not conn.execute("SELECT pg_try_advisory_lock(%s)",
                               (TRAINING_LOCK_KEY,)).fetchone()[0]:
            if time.monotonic() >= deadline:
                raise ResourceRefused("another training or backtest process is running")
            time.sleep(min(poll_seconds, max(deadline - time.monotonic(), 0.01)))
        try:
            yield
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (TRAINING_LOCK_KEY,))
