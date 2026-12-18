"""The forecast ledger: model lineage, immutable issued forecasts, finalized outcomes and
forecast-versus-actual evaluations, in nyc_crime_analytics next to studio_area_snapshot.

Why a ledger: studio_area_snapshot is a serving table. Each run deletes and rewrites its own
batch and only the last KEEP_PROCESS_DATES batches are kept, so a forecast is gone before its
actual count is published (NYPD publishes quarterly). The ledger keeps what was issued:

    forecast_model_run        one row per trained model (MLflow name/version, code commit,
                              feature version, training window, data version, parameters,
                              holdout summary, lifecycle candidate | champion | retired,
                              promotion decision and reason)
    forecast_issued           one row per issued forecast, written once and never changed
                              (a trigger refuses UPDATE and DELETE)
    forecast_outcome          the actual count of a finalized day, per data version, append-only
                              (a later revision of the same day is a new row, not an update)
    forecast_evaluation_run   one row per evaluation of one outcome data version: matched,
                              unmatched and missing counts, stale-forecast flag
    forecast_evaluation       metrics per slice: model run x crime type x area type x area x
                              horizon bucket x time bucket, for the model and two baselines

Issued forecasts are keyed by what they forecast and the data they were made from (area type,
area, crime target, target date, time bucket, training-data cutoff). The studio models retrain
nightly on the same data until NYPD publishes again, so a key that included the model run would
store ~600k near-identical rows a night; this key keeps the first forecast issued from each
data cutoff, and later runs only add target dates not yet issued. Each row still names the
model run that issued it.

The schema is versioned (forecast_ledger_schema) and reversible: `upgrade` is additive and
idempotent, `downgrade` drops only what `upgrade` created. Read by the chat assistant's
read-only role (default privileges in infra/postgres/init grant SELECT on new tables).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

SCHEMA_VERSION = 3
INTERVAL_LEVEL = 0.8  # studio's 10th-90th percentile models
LIFECYCLE = ("candidate", "champion", "retired")

UPGRADE = [
    """CREATE TABLE IF NOT EXISTS forecast_ledger_schema (
        version     integer     PRIMARY KEY,
        applied_at  timestamptz NOT NULL DEFAULT now())""",
    """CREATE TABLE IF NOT EXISTS forecast_model_run (
        model_run_id        text        PRIMARY KEY,
        model_name          text        NOT NULL,
        model_version       text        NOT NULL,
        mlflow_run_id       text,
        area_type           text        NOT NULL,
        code_commit         text,
        feature_version     text        NOT NULL,
        train_start         date        NOT NULL,
        train_end           date        NOT NULL,
        data_through        date        NOT NULL,
        data_version        text        NOT NULL,
        params              jsonb       NOT NULL DEFAULT '{}'::jsonb,
        evaluation_summary  jsonb       NOT NULL DEFAULT '{}'::jsonb,
        lifecycle_state     text        NOT NULL DEFAULT 'candidate'
            CHECK (lifecycle_state IN ('candidate', 'champion', 'retired')),
        promotion_decision  text,
        promotion_reason    text,
        created_at          timestamptz NOT NULL DEFAULT now(),
        CHECK (train_start <= train_end AND train_end <= data_through))""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_model_run_area_state
        ON forecast_model_run (area_type, lifecycle_state, created_at DESC)""",
    """CREATE TABLE IF NOT EXISTS forecast_issued (
        issue_id              bigserial   PRIMARY KEY,
        model_run_id          text        NOT NULL REFERENCES forecast_model_run (model_run_id),
        forecast_created_at   timestamptz NOT NULL,
        target_date           date        NOT NULL,
        time_bucket           text        NOT NULL DEFAULT 'day',
        horizon_days          integer     NOT NULL CHECK (horizon_days >= 1),
        geography_type        text        NOT NULL,
        geography_id          text        NOT NULL,
        geography_name        text,
        crime_target          text        NOT NULL,
        predicted_mean        double precision NOT NULL CHECK (predicted_mean >= 0),
        predicted_lower       double precision,
        predicted_upper       double precision,
        interval_level        double precision,
        training_data_cutoff  date        NOT NULL,
        CHECK (target_date > training_data_cutoff),
        CHECK ((predicted_lower IS NULL) = (predicted_upper IS NULL)),
        CHECK (predicted_lower IS NULL OR predicted_lower <= predicted_upper),
        CHECK ((predicted_lower IS NULL) = (interval_level IS NULL)),
        UNIQUE (geography_type, geography_id, crime_target, target_date, time_bucket,
                training_data_cutoff))""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_issued_target
        ON forecast_issued (geography_type, crime_target, target_date)""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_issued_run
        ON forecast_issued (model_run_id, target_date)""",
    """CREATE TABLE IF NOT EXISTS forecast_outcome (
        outcome_id           bigserial   PRIMARY KEY,
        geography_type       text        NOT NULL,
        geography_id         text        NOT NULL,
        crime_target         text        NOT NULL,
        observation_date     date        NOT NULL,
        time_bucket          text        NOT NULL DEFAULT 'day',
        actual_count         integer     NOT NULL CHECK (actual_count >= 0),
        source_data_version  text        NOT NULL,
        data_through         date        NOT NULL,
        finalized_at         timestamptz NOT NULL,
        CHECK (observation_date <= data_through),
        UNIQUE (geography_type, geography_id, crime_target, observation_date, time_bucket,
                source_data_version))""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_outcome_lookup
        ON forecast_outcome (geography_type, crime_target, observation_date)""",
    """CREATE TABLE IF NOT EXISTS forecast_evaluation_run (
        evaluation_run_id     bigserial   PRIMARY KEY,
        geography_type        text        NOT NULL,
        outcome_data_version  text        NOT NULL,
        data_through          date        NOT NULL,
        finalized_through     date        NOT NULL,
        matched               integer     NOT NULL,
        unmatched_forecasts   integer     NOT NULL,
        unforecast_outcomes   integer     NOT NULL,
        stale_forecast        boolean     NOT NULL,
        latest_issued_at      timestamptz,
        evaluated_at          timestamptz NOT NULL DEFAULT now(),
        UNIQUE (geography_type, outcome_data_version))""",
    """CREATE TABLE IF NOT EXISTS forecast_evaluation (
        evaluation_id       bigserial   PRIMARY KEY,
        evaluation_run_id   bigint      NOT NULL
            REFERENCES forecast_evaluation_run (evaluation_run_id) ON DELETE CASCADE,
        model_run_id        text        NOT NULL REFERENCES forecast_model_run (model_run_id),
        predictor           text        NOT NULL
            CHECK (predictor IN ('model', 'seasonal_naive', 'historical_average')),
        crime_target        text        NOT NULL,
        geography_type      text        NOT NULL,
        geography_id        text        NOT NULL,
        horizon_bucket      text        NOT NULL,
        time_bucket         text        NOT NULL DEFAULT 'day',
        period_start        date        NOT NULL,
        period_end          date        NOT NULL,
        n                   integer     NOT NULL CHECK (n > 0),
        actual_total        double precision NOT NULL,
        predicted_total     double precision NOT NULL,
        mae                 double precision NOT NULL,
        wape                double precision,
        rmse                double precision NOT NULL,
        poisson_deviance    double precision NOT NULL,
        bias                double precision NOT NULL,
        interval_coverage   double precision,
        interval_n          integer     NOT NULL DEFAULT 0,
        interval_level      double precision,
        evaluated_at        timestamptz NOT NULL DEFAULT now(),
        UNIQUE (evaluation_run_id, model_run_id, predictor, crime_target, geography_type,
                geography_id, horizon_bucket, time_bucket))""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_evaluation_slice
        ON forecast_evaluation (geography_type, crime_target, geography_id, horizon_bucket,
                                evaluated_at DESC)""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_evaluation_run_model
        ON forecast_evaluation (model_run_id, predictor)""",
    # Issued forecasts and outcomes are never changed after they are written.
    """CREATE OR REPLACE FUNCTION forecast_ledger_immutable() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION '% rows are immutable (% refused)', TG_TABLE_NAME, TG_OP;
        END $$""",
    """DROP TRIGGER IF EXISTS forecast_issued_immutable ON forecast_issued""",
    """CREATE TRIGGER forecast_issued_immutable BEFORE UPDATE OR DELETE ON forecast_issued
        FOR EACH ROW EXECUTE FUNCTION forecast_ledger_immutable()""",
    """DROP TRIGGER IF EXISTS forecast_outcome_immutable ON forecast_outcome""",
    """CREATE TRIGGER forecast_outcome_immutable BEFORE UPDATE OR DELETE ON forecast_outcome
        FOR EACH ROW EXECUTE FUNCTION forecast_ledger_immutable()""",
    """INSERT INTO forecast_ledger_schema (version) VALUES (1) ON CONFLICT DO NOTHING""",
]

# Version 2: rolling-origin backtests (aggregates here; per-prediction detail is a Parquet
# artifact, never rows) and champion/challenger gate reports. Additive.
UPGRADE_V2 = [
    """CREATE TABLE IF NOT EXISTS forecast_backtest_run (
        backtest_run_id   text        PRIMARY KEY,
        area_type         text        NOT NULL,
        model_name        text        NOT NULL,
        feature_version   text        NOT NULL,
        code_commit       text,
        data_version      text        NOT NULL,
        data_through      date        NOT NULL,
        config            jsonb       NOT NULL,
        origins           date[]      NOT NULL,
        status            text        NOT NULL
            CHECK (status IN ('running', 'completed', 'failed', 'refused')),
        status_reason     text,
        started_at        timestamptz NOT NULL DEFAULT now(),
        finished_at       timestamptz,
        duration_seconds  double precision,
        peak_rss_mb       double precision,
        scratch_bytes     bigint,
        prediction_rows   bigint,
        artifact_uri      text,
        artifact_bytes    bigint,
        artifact_sha256   text)""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_backtest_run_area
        ON forecast_backtest_run (area_type, model_name, started_at DESC)""",
    """CREATE TABLE IF NOT EXISTS forecast_backtest_metric (
        backtest_run_id   text        NOT NULL
            REFERENCES forecast_backtest_run (backtest_run_id) ON DELETE CASCADE,
        predictor         text        NOT NULL
            CHECK (predictor IN ('model', 'seasonal_naive', 'historical_average',
                                 'poisson_glm')),
        crime_target      text        NOT NULL,
        horizon_bucket    text        NOT NULL,
        period            text        NOT NULL,
        n                 integer     NOT NULL CHECK (n >= 0),
        expected_n        integer     NOT NULL CHECK (expected_n >= n),
        missing_rate      double precision NOT NULL,
        actual_total      double precision,
        predicted_total   double precision,
        mae               double precision,
        wape              double precision,
        rmse              double precision,
        poisson_deviance  double precision,
        bias              double precision,
        interval_coverage double precision,
        interval_n        integer     NOT NULL DEFAULT 0,
        interval_level    double precision,
        PRIMARY KEY (backtest_run_id, predictor, crime_target, horizon_bucket, period))""",
    """CREATE TABLE IF NOT EXISTS forecast_gate_report (
        report_id         bigserial   PRIMARY KEY,
        created_at        timestamptz NOT NULL DEFAULT now(),
        area_type         text        NOT NULL,
        model_name        text        NOT NULL,
        candidate         text        NOT NULL,
        champion          text,
        evidence_source   text        NOT NULL,
        mode              text        NOT NULL CHECK (mode IN ('report_only', 'enforced')),
        outcome           text        NOT NULL
            CHECK (outcome IN ('unavailable', 'no_gate_configured', 'pass', 'fail')),
        gate_config       jsonb,
        checks            jsonb       NOT NULL,
        reasons           jsonb       NOT NULL)""",
    """CREATE INDEX IF NOT EXISTS ix_forecast_gate_report_area
        ON forecast_gate_report (area_type, model_name, created_at DESC)""",
    """INSERT INTO forecast_ledger_schema (version) VALUES (2) ON CONFLICT DO NOTHING""",
]

# Version 3: every ledger write carries the deployed code commit (gold_ml.ledger.deployed_commit),
# enforced by the database too: a full 40-character lowercase hexadecimal SHA, never NULL.
_COMMIT_CHECK = "code_commit IS NOT NULL AND code_commit ~ '^[0-9a-f]{40}$'"
_COMMIT_TABLES = ("forecast_model_run", "forecast_backtest_run", "forecast_evaluation_run",
                  "forecast_gate_report")


def _add_commit_check(table: str) -> str:
    name = f"ck_{table}_code_commit"
    return (f"DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = '{name}' "
            f"AND conrelid = '{table}'::regclass) THEN ALTER TABLE {table} ADD CONSTRAINT {name} "
            f"CHECK ({_COMMIT_CHECK}); END IF; END $$")


UPGRADE_V3 = [
    "ALTER TABLE forecast_evaluation_run ADD COLUMN IF NOT EXISTS code_commit text",
    "ALTER TABLE forecast_gate_report ADD COLUMN IF NOT EXISTS code_commit text",
    *[_add_commit_check(t) for t in _COMMIT_TABLES],
    "INSERT INTO forecast_ledger_schema (version) VALUES (3) ON CONFLICT DO NOTHING",
]

DOWNGRADE_V3 = [
    *[f"ALTER TABLE IF EXISTS {t} DROP CONSTRAINT IF EXISTS ck_{t}_code_commit"
      for t in _COMMIT_TABLES],
    "ALTER TABLE IF EXISTS forecast_gate_report DROP COLUMN IF EXISTS code_commit",
    "ALTER TABLE IF EXISTS forecast_evaluation_run DROP COLUMN IF EXISTS code_commit",
    "DELETE FROM forecast_ledger_schema WHERE version = 3",
]

DOWNGRADE_V2 = [
    "DROP TABLE IF EXISTS forecast_gate_report",
    "DROP TABLE IF EXISTS forecast_backtest_metric",
    "DROP TABLE IF EXISTS forecast_backtest_run",
    "DELETE FROM forecast_ledger_schema WHERE version = 2",
]

DOWNGRADE = [
    *DOWNGRADE_V2[:3],
    "DROP TABLE IF EXISTS forecast_evaluation",
    "DROP TABLE IF EXISTS forecast_evaluation_run",
    "DROP TABLE IF EXISTS forecast_outcome",
    "DROP TABLE IF EXISTS forecast_issued",
    "DROP TABLE IF EXISTS forecast_model_run",
    "DROP FUNCTION IF EXISTS forecast_ledger_immutable()",
    "DROP TABLE IF EXISTS forecast_ledger_schema",
]


def upgrade(conn) -> None:
    """Additive and idempotent: safe to run before every write."""
    for stmt in [*UPGRADE, *UPGRADE_V2, *UPGRADE_V3]:
        conn.execute(stmt)


def downgrade(conn, to_version: int = 0) -> None:
    """to_version 2: drops version 3's commit columns and checks. 1: also drops version 2's
    backtest and gate tables (the ledger's forecasts, outcomes and evaluations stay).
    0: drops the whole ledger, destroying its history."""
    steps = {2: DOWNGRADE_V3, 1: [*DOWNGRADE_V3, *DOWNGRADE_V2], 0: DOWNGRADE}
    if to_version not in steps:
        raise ValueError("to_version must be 0, 1 or 2")
    for stmt in steps[to_version]:
        conn.execute(stmt)


# ── model runs ──────────────────────────────────────────────────────────────────────────


@dataclass
class ModelRun:
    model_run_id: str
    model_name: str
    model_version: str
    area_type: str
    feature_version: str
    train_start: date
    train_end: date
    data_through: date
    data_version: str
    mlflow_run_id: str | None = None
    code_commit: str | None = None
    params: dict = field(default_factory=dict)
    evaluation_summary: dict = field(default_factory=dict)
    lifecycle_state: str = "candidate"
    promotion_decision: str | None = None
    promotion_reason: str | None = None


def feature_version(features: list[str], params: dict) -> str:
    """A short, stable hash of the feature list and model parameters."""
    blob = json.dumps({"features": list(features), "params": params}, sort_keys=True,
                      default=str)
    return "fv_" + hashlib.sha256(blob.encode()).hexdigest()[:12]


# ── code lineage ────────────────────────────────────────────────────────────────────────
#
# The deployment writes the checkout's commit next to the code, in the bind-mounted project:
#     git rev-parse HEAD > airflow/DEPLOYED_COMMIT        (VM: /opt/airflow/project/DEPLOYED_COMMIT)
# The file is git-ignored, so it never dirties the worktree, and it is read, never computed:
# there is deliberately no fallback to `git` or to an environment default, which could pick up
# a developer's checkout or a stale image. Each run reads it once, at its start, so a forecast
# carries the commit that produced it even if a deployment happens while it trains.

COMMIT_FILE_ENV = "FORECAST_DEPLOYED_COMMIT_FILE"   # tests point it at a temporary file
DEFAULT_COMMIT_FILE = Path(__file__).resolve().parents[2] / "DEPLOYED_COMMIT"
_SHA = re.compile(r"[0-9a-f]{40}")


class LineageError(RuntimeError):
    """No valid deployed commit: nothing is written to the ledger."""


def commit_file() -> Path:
    return Path(os.environ.get(COMMIT_FILE_ENV) or DEFAULT_COMMIT_FILE)


def valid_commit(value: str | None) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise LineageError("code commit must be a full 40-character lowercase hexadecimal SHA")
    return value


def deployed_commit() -> str:
    """The commit of the deployed checkout, or LineageError (never None or "unknown")."""
    path = commit_file()
    try:
        text = path.read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeDecodeError) as e:
        raise LineageError(f"no deployed commit at {path}: the deployment writes it with "
                           "`git rev-parse HEAD > airflow/DEPLOYED_COMMIT`") from e
    try:
        return valid_commit(text)
    except LineageError as e:
        raise LineageError(f"{path} does not hold a full 40-character commit SHA") from e


_RUN_COLUMNS = ("model_run_id", "model_name", "model_version", "mlflow_run_id", "area_type",
                "code_commit", "feature_version", "train_start", "train_end", "data_through",
                "data_version", "params", "evaluation_summary", "lifecycle_state",
                "promotion_decision", "promotion_reason")


def record_model_run(conn, run: ModelRun) -> bool:
    """Inserts the run once; a run already recorded is left as it was. True if inserted."""
    if run.lifecycle_state not in LIFECYCLE:
        raise ValueError(f"unknown lifecycle state {run.lifecycle_state!r}")
    valid_commit(run.code_commit)
    values = [getattr(run, c) for c in _RUN_COLUMNS]
    values[_RUN_COLUMNS.index("params")] = json.dumps(run.params, default=str)
    values[_RUN_COLUMNS.index("evaluation_summary")] = json.dumps(run.evaluation_summary,
                                                                   default=str)
    cur = conn.execute(
        f"INSERT INTO forecast_model_run ({', '.join(_RUN_COLUMNS)}) "
        f"VALUES ({', '.join(['%s'] * len(_RUN_COLUMNS))}) ON CONFLICT DO NOTHING", values)
    return cur.rowcount == 1


def set_lifecycle(conn, model_run_id: str, state: str, decision: str, reason: str) -> None:
    """Moves one run to a lifecycle state; promoting a champion retires the previous champion
    of the same model name (studio_count_precinct and crime_count_precinct are separate
    models of the same area type, each with its own champion). The decision and reason are
    recorded with it."""
    if state not in LIFECYCLE:
        raise ValueError(f"unknown lifecycle state {state!r}")
    if state == "champion":
        conn.execute(
            "UPDATE forecast_model_run SET lifecycle_state = 'retired', "
            "promotion_decision = 'replaced', promotion_reason = %s "
            "WHERE lifecycle_state = 'champion' AND model_run_id <> %s AND model_name = "
            "(SELECT model_name FROM forecast_model_run WHERE model_run_id = %s)",
            (f"replaced by {model_run_id}", model_run_id, model_run_id))
    conn.execute(
        "UPDATE forecast_model_run SET lifecycle_state = %s, promotion_decision = %s, "
        "promotion_reason = %s WHERE model_run_id = %s", (state, decision, reason, model_run_id))


# ── issued forecasts ────────────────────────────────────────────────────────────────────

ISSUED_COLUMNS = ("model_run_id", "forecast_created_at", "target_date", "time_bucket",
                  "horizon_days", "geography_type", "geography_id", "geography_name",
                  "crime_target", "predicted_mean", "predicted_lower", "predicted_upper",
                  "interval_level", "training_data_cutoff")


def issued_rows(snapshot, model_run_id: str, created_at: datetime) -> Iterable[tuple]:
    """studio_area_snapshot rows -> forecast_issued tuples, one at a time (never a second
    full copy of the forecast in memory). Crime targets keep the studio's series names
    (Robbery, violent_count, total_count); intervals are the 10th-90th percentile models."""
    for r in snapshot.itertuples(index=False):
        lo, hi = getattr(r, "predicted_count_low", None), getattr(r, "predicted_count_high", None)
        has_interval = lo is not None and hi is not None and lo == lo and hi == hi  # not NaN
        target, cutoff = _as_date(r.target_date), _as_date(r.process_date)
        yield (model_run_id, created_at, target, "day", (target - cutoff).days,
               r.area_type, str(r.area_id), getattr(r, "area_name", None), r.crime_type,
               float(r.predicted_count),
               float(min(lo, hi)) if has_interval else None,
               float(max(lo, hi)) if has_interval else None,
               INTERVAL_LEVEL if has_interval else None, cutoff)


BATCH_ROWS = int(os.environ.get("FORECAST_LEDGER_BATCH_ROWS", "50000"))


def record_issued(conn, rows: Iterable[tuple], batch_rows: int | None = None,
                  stats: dict | None = None) -> int:
    """Appends issued forecasts; one already issued for the same key is never replaced.
    `rows` is consumed lazily, at most `batch_rows` at a time (bounded memory and lock time).
    Returns the number of new rows; `stats`, if given, receives rows, batches and inserted."""
    size = batch_rows or BATCH_ROWS
    if size < 1:
        raise ValueError("batch_rows must be positive")
    inserted = seen = batches = 0
    rows = iter(rows)
    batch = list(itertools.islice(rows, size))
    if batch:
        # One transaction (a savepoint inside the caller's): the staging table lives until
        # it ends.
        with conn.transaction():
            conn.execute("CREATE TEMP TABLE IF NOT EXISTS _issued (LIKE forecast_issued "
                         "INCLUDING DEFAULTS) ON COMMIT DROP")
            while batch:
                conn.execute("TRUNCATE _issued")
                with conn.cursor().copy(
                        f"COPY _issued ({', '.join(ISSUED_COLUMNS)}) FROM STDIN") as copy:
                    for row in batch:
                        copy.write_row(row)
                cur = conn.execute(
                    f"INSERT INTO forecast_issued ({', '.join(ISSUED_COLUMNS)}) "
                    f"SELECT {', '.join(ISSUED_COLUMNS)} FROM _issued ON CONFLICT DO NOTHING")
                inserted += cur.rowcount
                seen += len(batch)
                batches += 1
                batch = list(itertools.islice(rows, size))
    if stats is not None:
        stats.update(rows=seen, batches=batches, inserted=inserted)
    return inserted


def _as_date(v) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def main(argv: list[str] | None = None) -> int:
    """python -m nyc_crime_scripts.gold_ml.ledger status|upgrade|downgrade --confirm-drop"""
    import argparse

    import psycopg

    from nyc_crime_scripts.config import settings

    p = argparse.ArgumentParser(prog="ledger")
    p.add_argument("action", choices=("status", "upgrade", "downgrade"))
    p.add_argument("--confirm-drop", action="store_true",
                   help="required by downgrade: it deletes the ledger's history")
    p.add_argument("--to-version", type=int, choices=(0, 1, 2), default=0,
                   help="downgrade target: 2 drops only the commit columns and checks; 1 also "
                        "drops backtests and gate reports (forecasts and evaluations stay); "
                        "0 drops everything")
    args = p.parse_args(argv)
    if args.action == "downgrade" and not args.confirm_drop:
        p.error("downgrade drops every ledger table and its history; add --confirm-drop")
    s = settings()
    with psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as conn, conn.transaction():
        if args.action == "upgrade":
            upgrade(conn)
        elif args.action == "downgrade":
            downgrade(conn, args.to_version)
        exists = conn.execute("SELECT to_regclass('forecast_ledger_schema')").fetchone()[0]
        version = (conn.execute("SELECT max(version) FROM forecast_ledger_schema").fetchone()[0]
                   if exists else None)
    print(f"forecast ledger schema version: {version if version is not None else 'absent'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
