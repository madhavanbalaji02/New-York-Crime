"""Rolling-origin backtest of the studio's direct-horizon forecasts. Manual: it retrains the
served models once per origin, so it is never part of the nightly run.

For each origin B (the last `origins` origins, `spacing_days` apart, the latest ending
`max_horizon` days before the data's last day, so every origin is scored at every horizon):

1. The cube is cut at B: nothing after B exists for steps 2-3.
2. The models are fitted exactly as a nightly run with data through B would fit them
   (studio.fit_models: training targets at least HOLDOUT_DAYS before B).
3. Every (area, series) is forecast at horizons 1..max_horizon from B (studio.features, which
   reads only days <= B), with the served clipping (studio.predict_models).
4. Only then are the actual counts after B read from the full cube.

Baselines from the same feature rows (history up to B only): seasonal_naive = the mean of the
target's weekday over the four weeks before B, historical_average = the mean of the 364 days
up to B; and, if asked, the Poisson GLM gold_ml.evaluation already fits. No random split, no
shuffling: origins and targets are in time order and the test suite checks that changing any
day after B leaves B's forecasts unchanged.

Stored: aggregate metrics per predictor x crime target x horizon bucket x period (each origin,
and all origins) in forecast_backtest_metric, with sample size and missing-prediction rate;
the per-prediction detail as one zstd Parquet artifact (MinIO in production), referenced from
forecast_backtest_run with its size and SHA-256. The run id is a hash of the area type, data
version, configuration, feature version and code commit: the same backtest twice is a no-op.

    python -m nyc_crime_scripts.gold_ml.backtest --area-type precinct [--origins 3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import signal
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from nyc_crime_scripts.gold_ml import forecast_eval as fe
from nyc_crime_scripts.gold_ml import ledger, resources, studio

log = logging.getLogger(__name__)

PREDICTORS = ("model", "seasonal_naive", "historical_average", "poisson_glm")
ALL_PERIODS = "all_origins"


@dataclass(frozen=True)
class BacktestConfig:
    area_type: str
    origins: int = 3
    spacing_days: int = 28
    max_horizon: int = 91
    include_glm: bool = False

    def __post_init__(self):
        if self.area_type not in studio.AREA_TYPES:
            raise ValueError(f"unknown area type {self.area_type!r}")
        if not 1 <= self.origins <= 12:
            raise ValueError("origins must be 1..12")
        if not 1 <= self.max_horizon <= studio.MAX_HORIZON:
            raise ValueError(f"max_horizon must be 1..{studio.MAX_HORIZON}")
        if self.spacing_days < 7:
            raise ValueError("spacing_days must be at least 7")

    def history_days(self) -> int:
        """Days of data needed: the earliest origin's own training history plus the span."""
        return studio.HISTORY_DAYS + self.max_horizon + self.spacing_days * (self.origins - 1)


def origin_indices(cube: studio.Cube, config: BacktestConfig) -> list[int]:
    latest = cube.last - config.max_horizon
    out = [latest - k * config.spacing_days for k in range(config.origins)][::-1]
    # each origin needs a year of lookback plus the studio's own holdout before it
    minimum = 364 + 7 + studio.HOLDOUT_DAYS + 7
    if out[0] < minimum:
        raise ValueError(f"not enough history: the first origin is day {out[0]}, needs "
                         f">= {minimum}")
    return out


def cut(cube: studio.Cube, origin: int) -> studio.Cube:
    """The cube as it was on day `origin`: nothing later exists in it."""
    return studio.Cube(y=cube.y[:, :, :origin + 1].copy(), areas=cube.areas,
                       dates=cube.dates[:origin + 1])


def predict_origin(cube: studio.Cube, origin: int, config: BacktestConfig) -> pd.DataFrame:
    """Forecasts from `origin` at every horizon, from data through `origin` only, with the
    actual counts joined afterwards. One row per (area, series, horizon)."""
    past = cut(cube, origin)
    models, x_train, y_train, train_mask = studio.fit_models(past, studio.MAX_HORIZON)
    n_a, n_s = past.y.shape[:2]
    a, s, h = (g.ravel() for g in np.meshgrid(np.arange(n_a), np.arange(n_s),
                                              np.arange(1, config.max_horizon + 1),
                                              indexing="ij"))
    o = np.full_like(a, past.last)
    x = studio.features(past, a, s, o, h)
    pred, low, high = studio.predict_models(models, x)
    naive = x["same_dow_mean_4w"].to_numpy(dtype=float)
    hist = x["mean_364"].to_numpy(dtype=float)
    if past.last < 363:  # less than a year of history: no 364-day average
        hist = np.full_like(hist, np.nan)
    out = pd.DataFrame({
        "origin_date": cube.dates[origin].date(),
        "target_date": (cube.dates[origin] + pd.to_timedelta(h, unit="D")).date,
        "horizon": h.astype(np.int16),
        "area_id": np.asarray(cube.areas, dtype=object)[a],
        "crime_target": np.asarray(studio.SERIES, dtype=object)[s],
        "model": pred, "model_low": low, "model_high": high,
        "seasonal_naive": naive, "historical_average": hist,
    })
    if config.include_glm:
        from nyc_crime_scripts.gold_ml import evaluation as ev

        glm = ev.fit_glm(x_train[train_mask], y_train[train_mask], studio.MAX_HORIZON)
        out["poisson_glm"] = glm.predict(ev.glm_design(x, studio.MAX_HORIZON))
    # actuals last, from the full cube: the only read after the origin
    out["actual"] = cube.y[a, s, origin + h].astype(float)
    return out


def metric_rows(detail: pd.DataFrame, predictors: tuple[str, ...]) -> list[dict]:
    """Aggregates per predictor x crime target (and all) x horizon bucket x period (each
    origin, and all origins). Every row keeps its sample size and missing-prediction rate."""
    rows: list[dict] = []
    periods = [(str(d), g) for d, g in detail.groupby("origin_date")]
    periods.append((ALL_PERIODS, detail))
    for period, frame in periods:
        targets = [(fe.ALL_SERIES, frame), *frame.groupby("crime_target")]
        for target, tf in targets:
            h = tf["horizon"].to_numpy()
            for bucket in fe.HORIZON_BUCKETS:
                sel = tf[fe.horizon_bucket_mask(h, bucket)]
                if sel.empty:
                    continue
                for predictor in predictors:
                    values = sel[predictor].to_numpy(dtype=float)
                    ok = ~np.isnan(values)
                    row = {"predictor": predictor, "crime_target": target,
                           "horizon_bucket": bucket, "period": period, "n": int(ok.sum()),
                           "expected_n": len(sel),
                           "missing_rate": float(1 - ok.mean()) if len(sel) else 0.0,
                           "interval_level": None}
                    if ok.any():
                        interval = predictor == "model"
                        m = fe.metrics(sel["actual"].to_numpy(dtype=float)[ok], values[ok],
                                       sel["model_low"].to_numpy(dtype=float)[ok]
                                       if interval else None,
                                       sel["model_high"].to_numpy(dtype=float)[ok]
                                       if interval else None)
                        row |= {k: m[k] for k in ("actual_total", "predicted_total", "mae",
                                                  "wape", "rmse", "poisson_deviance", "bias",
                                                  "interval_coverage", "interval_n")}
                        if interval and m["interval_n"]:
                            row["interval_level"] = ledger.INTERVAL_LEVEL
                    else:
                        row |= {k: None for k in ("actual_total", "predicted_total", "mae",
                                                  "wape", "rmse", "poisson_deviance", "bias",
                                                  "interval_coverage")} | {"interval_n": 0}
                    rows.append(row)
    return rows


def run_backtest(cube: studio.Cube, config: BacktestConfig, limits: resources.Limits,
                 scratch: Path) -> tuple[pd.DataFrame, list[dict], dict]:
    """Every origin in turn (one model set in memory at a time). -> (detail, metric rows,
    resource measurements). Raises ResourceRefused when a budget is exceeded."""
    started = time.monotonic()
    parts = []
    for origin in origin_indices(cube, config):
        parts.append(predict_origin(cube, origin, config))
        resources.check_memory(limits, f"origin {cube.dates[origin].date()}")
        resources.check_scratch(scratch, limits)
    detail = pd.concat(parts, ignore_index=True)
    predictors = PREDICTORS if config.include_glm else PREDICTORS[:3]
    rows = metric_rows(detail, predictors)
    return detail, rows, {"duration_seconds": time.monotonic() - started,
                          "peak_rss_mb": resources.peak_rss_mb()}


def backtest_run_id(config: BacktestConfig, data_version: str, feature_version: str,
                    code_commit: str) -> str:
    blob = json.dumps({"config": asdict(config), "data_version": data_version,
                       "feature_version": feature_version, "code_commit": code_commit},
                      sort_keys=True)
    return f"bt_{config.area_type}_{hashlib.sha256(blob.encode()).hexdigest()[:16]}"


# ── artifact ────────────────────────────────────────────────────────────────────────────


def write_artifact(detail: pd.DataFrame, scratch: Path, run_id: str, limits: resources.Limits
                   ) -> tuple[Path, int, str]:
    path = scratch / f"{run_id}.parquet"
    detail.to_parquet(path, compression="zstd", index=False)
    resources.check_scratch(scratch, limits)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, path.stat().st_size, digest


def store_artifact(path: Path, root: str) -> str:
    """Copies the artifact to `root`: s3://bucket/prefix (MinIO) or a local directory."""
    if root.startswith("s3://"):
        import boto3

        from nyc_crime_scripts.config import settings

        s = settings()
        bucket, _, prefix = root[5:].partition("/")
        key = f"{prefix.rstrip('/')}/{path.name}" if prefix else path.name
        boto3.client("s3", endpoint_url=s.minio_endpoint, aws_access_key_id=s.minio_access_key,
                     aws_secret_access_key=s.minio_secret_key).upload_file(str(path), bucket, key)
        return f"s3://{bucket}/{key}"
    dest = Path(root)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / path.name
    target.write_bytes(path.read_bytes())
    return str(target)


# ── persistence ─────────────────────────────────────────────────────────────────────────

_METRIC_COLUMNS = ("predictor", "crime_target", "horizon_bucket", "period", "n", "expected_n",
                   "missing_rate", "actual_total", "predicted_total", "mae", "wape", "rmse",
                   "poisson_deviance", "bias", "interval_coverage", "interval_n",
                   "interval_level")


def existing(conn, run_id: str) -> str | None:
    row = conn.execute("SELECT status FROM forecast_backtest_run WHERE backtest_run_id = %s",
                       (run_id,)).fetchone()
    return row[0] if row else None


def start_run(conn, run_id: str, config: BacktestConfig, data_version: str,
              data_through: date, feature_version: str, origins: list[date],
              commit: str) -> None:
    conn.execute(
        "INSERT INTO forecast_backtest_run (backtest_run_id, area_type, model_name, "
        "feature_version, code_commit, data_version, data_through, config, origins, status) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'running') "
        "ON CONFLICT (backtest_run_id) DO UPDATE SET status = 'running', status_reason = NULL, "
        "started_at = now(), finished_at = NULL",
        (run_id, config.area_type, f"studio_count_{config.area_type}", feature_version,
         commit, data_version, data_through, json.dumps(asdict(config)), origins))
    conn.execute("DELETE FROM forecast_backtest_metric WHERE backtest_run_id = %s", (run_id,))


def finish_run(conn, run_id: str, rows: list[dict], measured: dict) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO forecast_backtest_metric (backtest_run_id, {', '.join(_METRIC_COLUMNS)}) "
            f"VALUES (%s, {', '.join(['%s'] * len(_METRIC_COLUMNS))})",
            [(run_id, *[r[c] for c in _METRIC_COLUMNS]) for r in rows])
    conn.execute(
        "UPDATE forecast_backtest_run SET status = 'completed', finished_at = now(), "
        "duration_seconds = %s, peak_rss_mb = %s, scratch_bytes = %s, prediction_rows = %s, "
        "artifact_uri = %s, artifact_bytes = %s, artifact_sha256 = %s "
        "WHERE backtest_run_id = %s",
        (measured["duration_seconds"], measured["peak_rss_mb"], measured["scratch_bytes"],
         measured["prediction_rows"], measured["artifact_uri"], measured["artifact_bytes"],
         measured["artifact_sha256"], run_id))


def fail_run(conn, run_id: str, status: str, reason: str) -> None:
    conn.execute("UPDATE forecast_backtest_run SET status = %s, status_reason = %s, "
                 "finished_at = now() WHERE backtest_run_id = %s", (status, reason[:500], run_id))


# ── interrupted runs ────────────────────────────────────────────────────────────────────
#
# A backtest is 'running' only while its process holds the training lock (run() takes it
# before start_run and keeps it to the end). The lock is a PostgreSQL session lock, released
# when the process's connection closes, so also on SIGKILL or a container stop. Hence:
#   * SIGTERM (timeout, docker stop, Airflow) raises Terminated and the run is marked failed;
#   * anything harder (SIGKILL, OOM kill) leaves 'running' with no lock held, and the next
#     backtest, or `--mark-abandoned`, marks it failed. Nothing is deleted.

ABANDONED_REASON = "abandoned: its process ended without finishing (training lock was free)"


class Terminated(BaseException):
    """SIGTERM, raised as an exception so the run is marked failed on the way out."""


def _terminate(signum, frame):
    raise Terminated(f"terminated by signal {signum}")


def install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, _terminate)


def mark_abandoned(conn, lock_held: bool = False) -> int:
    """Marks backtests left 'running' by a process that has ended as failed, keeping their
    rows. Only when no training process is alive: with lock_held the caller holds the
    training lock (run()); otherwise it is taken for this transaction, or ResourceRefused."""
    with conn.transaction():
        if not lock_held and not conn.execute(
                "SELECT pg_try_advisory_xact_lock(%s)",
                (resources.TRAINING_LOCK_KEY,)).fetchone()[0]:
            raise resources.ResourceRefused(
                "a training or backtest process is running: nothing was marked")
        return conn.execute(
            "UPDATE forecast_backtest_run SET status = 'failed', status_reason = %s, "
            "finished_at = now() WHERE status = 'running'", (ABANDONED_REASON,)).rowcount


def _mark_failed(conn, run_id: str, reason: str) -> None:
    """Best effort on the way out; if it cannot be written the run stays 'running' without
    a lock, and mark_abandoned finds it."""
    try:
        conn.rollback()
        fail_run(conn, run_id, "failed", reason)
        conn.commit()
    except Exception:  # noqa: BLE001 - never mask the original error
        log.warning("could not mark backtest %s failed; the next run marks it abandoned",
                    run_id)


def backtest(conn, cube: studio.Cube, config: BacktestConfig, data_version: str,
             artifact_root: str, limits: resources.Limits, commit: str,
             scratch_root: str | None = None) -> dict:
    """Runs (or finds) one backtest and records it, with the commit of the code that ran it.
    The caller holds the training lock."""
    commit = ledger.valid_commit(commit)
    ledger.upgrade(conn)
    if abandoned := mark_abandoned(conn, lock_held=True):
        log.warning("marked %d abandoned backtest run(s) failed", abandoned)
    conn.commit()
    resources.set_statement_timeout(conn, limits)
    fv = ledger.feature_version(studio.FEATURES, studio.PARAMS)
    run_id = backtest_run_id(config, data_version, fv, commit)
    if existing(conn, run_id) == "completed":
        return {"backtest_run_id": run_id, "status": "already_completed"}
    origins = [cube.dates[i].date() for i in origin_indices(cube, config)]
    start_run(conn, run_id, config, data_version, cube.dates[-1].date(), fv, origins, commit)
    conn.commit()
    with tempfile.TemporaryDirectory(prefix="nyc-backtest-", dir=scratch_root) as tmp:
        scratch = Path(tmp)
        try:
            resources.check_free_disk(scratch, limits, need_mb=limits.max_scratch_mb)
            detail, rows, measured = run_backtest(cube, config, limits, scratch)
            path, size, digest = write_artifact(detail, scratch, run_id, limits)
            measured |= {"scratch_bytes": resources.dir_bytes(scratch),
                         "prediction_rows": len(detail),
                         "artifact_uri": store_artifact(path, artifact_root),
                         "artifact_bytes": size, "artifact_sha256": digest}
        except resources.ResourceRefused as e:
            fail_run(conn, run_id, "refused", str(e))
            conn.commit()
            raise
        except BaseException as e:  # also SIGTERM (Terminated) and Airflow's task kill
            _mark_failed(conn, run_id, str(e) if isinstance(e, Terminated)
                         else type(e).__name__)
            raise
    finish_run(conn, run_id, rows, measured)
    conn.commit()
    log.info("backtest %s: %d predictions, %d metric rows, %.0f s, peak RSS %.0f MB, "
             "artifact %d bytes", run_id, measured["prediction_rows"], len(rows),
             measured["duration_seconds"], measured["peak_rss_mb"], measured["artifact_bytes"])
    return {"backtest_run_id": run_id, "status": "completed", "metric_rows": len(rows),
            **{k: measured[k] for k in ("duration_seconds", "peak_rss_mb", "scratch_bytes",
                                        "prediction_rows", "artifact_bytes")}}


def run(area_type: str, origins: int = 3, max_horizon: int = 91, include_glm: bool = False
        ) -> dict:
    """Airflow / command-line entry point: lakehouse data, the analytics database, the
    training lock, and the artifact in MinIO (FORECAST_ARTIFACT_ROOT overrides)."""
    import os
    from datetime import timedelta

    import psycopg

    from nyc_crime_scripts.boundaries import area_rows, load_boundaries
    from nyc_crime_scripts.config import settings

    config = BacktestConfig(area_type=area_type, origins=origins, max_horizon=max_horizon,
                            include_glm=include_glm)
    commit = ledger.deployed_commit()  # before any work: no commit, no backtest
    limits = resources.Limits.from_env()
    s = settings()
    root = os.environ.get("FORECAST_ARTIFACT_ROOT", f"s3://{s.minio_bucket}/forecast-backtests")
    conninfo = s.pg_conninfo(s.pg_analytics_db)
    with resources.single_training(conninfo, limits):
        areas = sorted(r["area_id"] for r in area_rows(load_boundaries(full=False))[area_type])
        raw = studio.load_daily(area_type, date.today() - timedelta(days=config.history_days()
                                                                    + 200))
        end = raw["date"].max().date()
        cube = studio.build_cube(raw[raw["date"] >= pd.Timestamp(
            end - timedelta(days=config.history_days()))], areas, end, config.history_days())
        del raw
        with psycopg.connect(conninfo) as conn:
            return backtest(conn, cube, config, studio.data_version(), root, limits, commit)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--area-type", choices=studio.AREA_TYPES, default="precinct")
    p.add_argument("--origins", type=int, default=3)
    p.add_argument("--max-horizon", type=int, default=91)
    p.add_argument("--include-glm", action="store_true")
    p.add_argument("--mark-abandoned", action="store_true",
                   help="only mark runs left 'running' by an ended process as failed (refused "
                        "while any training or backtest process is running)")
    a = p.parse_args()
    if a.mark_abandoned:
        import psycopg

        from nyc_crime_scripts.config import settings

        s = settings()
        with psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as conn:
            print(json.dumps({"marked_failed": mark_abandoned(conn)}))
        return
    install_signal_handlers()
    print(json.dumps(run(a.area_type, a.origins, a.max_horizon, a.include_glm), default=str))


if __name__ == "__main__":
    main()
