"""The backend's daily forecasts (backend ml/predict_daily.py -> nyc_crime.predictions) in the
forecast ledger. Runs in the predict_daily DAG right after `predict`, so it reads exactly what
was just issued; never trains, never writes to nyc_crime.

What is recorded, per area type (precinct, council_district, neighborhood):

    rows      predictions for days after the data cutoff (the last day with complaints in
              crime_incidents for that area type): the forecast the website serves. Earlier
              dates in `predictions` are backtest replays (ml/backtest.py), not forecasts,
              and are never recorded.
    model     the single model label on those rows ("crime_count_precinct/v5"), the champion
              predict_daily loaded. Mixed labels, a gap after the cutoff or a first day that
              is not cutoff + 1 means the table is not one issued forecast: nothing is
              recorded and the task fails.
    target    crime_target 'all_complaints': every complaint in the area that day, the same
              count as the studio's total_count series (both come from silver.complaints by
              INCIDENT_DATE), so forecast_eval scores it against the same actuals. A separate
              name keeps the two models' forecasts apart in the ledger's key.
    interval  the 80% area range the API shows (backend services/forecast_range.area_range,
              reproduced in area_range below), only when forecast_intervals was measured for
              this same model; otherwise no interval rather than another model's.
    citywide  not recorded: the city total is a sum the API computes at request time, and
              its range is not a sum of area ranges. Quantile bounds are never added up.

Re-running is a no-op: the ledger keeps the first forecast issued for each (area, day) from
a data cutoff, and the next night adds only the newly reached day.

    python -m nyc_crime_scripts.gold_ml.backend_ledger
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime

import pandas as pd

from nyc_crime_scripts.gold_ml import ledger

log = logging.getLogger(__name__)

AREA_COLUMNS = {"precinct": "PRECINCT", "council_district": "COUNCIL_DISTRICT",
                "neighborhood": "NTA_CODE"}
CRIME_TARGET = "all_complaints"
ACTUAL_SERIES = "total_count"
MIN_SCALE = 0.5  # backend services/forecast_range.MIN_SCALE


class NotOneForecast(ValueError):
    """The predictions table does not hold one model's forecast from the cutoff."""


def area_range(predicted: float, q_low: float, q_high: float) -> tuple[float, float]:
    """Backend services/forecast_range.area_range, reproduced: the API's 80% range."""
    scale = max(predicted, MIN_SCALE) ** 0.5
    return max(predicted + q_low * scale, 0.0), predicted + q_high * scale


def check_forecast(preds: pd.DataFrame, cutoff: date) -> str:
    """Returns the model label, or raises NotOneForecast."""
    if preds.empty:
        raise NotOneForecast("no predictions after the data cutoff")
    labels = preds["model_name"].unique()
    if len(labels) != 1:
        raise NotOneForecast(f"{len(labels)} model labels after the cutoff")
    days = sorted(pd.to_datetime(preds["date"]).dt.date.unique())
    if (days[0] - cutoff).days != 1:
        raise NotOneForecast("the forecast does not start the day after the cutoff")
    if (days[-1] - days[0]).days + 1 != len(days):
        raise NotOneForecast("the forecast has missing days")
    return str(labels[0])


def issued_rows(preds: pd.DataFrame, area_type: str, cutoff: date, model_run_id: str,
                created_at: datetime, interval: tuple[float, float] | None):
    """forecast_issued tuples, one at a time."""
    for r in preds.itertuples(index=False):
        target = pd.Timestamp(r.date).date()
        mean = float(r.predicted_count)
        lo, hi = area_range(mean, *interval) if interval else (None, None)
        yield (model_run_id, created_at, target, "day", (target - cutoff).days, area_type,
               str(r.geography_id), None, CRIME_TARGET, mean, lo, hi,
               ledger.INTERVAL_LEVEL if interval else None, cutoff)


def model_run(label: str, area_type: str, cutoff: date, first_day: date, mlflow_info: dict,
              commit: str) -> ledger.ModelRun:
    name, _, version = label.partition("/")
    params = mlflow_info.get("params", {})
    train_end = (date.fromisoformat(params["train_end_date"]) if params.get("train_end_date")
                 else cutoff)
    return ledger.ModelRun(
        model_run_id=label, model_name=name, model_version=version, area_type=area_type,
        mlflow_run_id=mlflow_info.get("run_id"), code_commit=commit,
        feature_version=ledger.feature_version(["backend.ml.features.FEATURE_COLUMNS"],
                                               params),
        train_start=min(first_day, train_end), train_end=train_end, data_through=cutoff,
        data_version=f"crime_incidents@{cutoff.isoformat()}", params=params,
        evaluation_summary={k: v for k, v in mlflow_info.get("metrics", {}).items()
                            if isinstance(v, int | float)})


def record(ledger_conn, area_type: str, preds: pd.DataFrame, cutoff: date, first_day: date,
           interval_row: dict | None, mlflow_info: dict, created_at: datetime, commit: str,
           limits=None, stats: dict | None = None) -> dict:
    from nyc_crime_scripts.gold_ml import resources

    commit = ledger.valid_commit(commit)  # refuses before anything is written
    label = check_forecast(preds, cutoff)
    interval = ((interval_row["q_low"], interval_row["q_high"])
                if interval_row and interval_row.get("model_name") == label else None)
    ledger.upgrade(ledger_conn)
    resources.check_ledger_size(ledger_conn, limits or resources.Limits.from_env())
    inserted = ledger.record_model_run(ledger_conn, model_run(label, area_type, cutoff,
                                                              first_day, mlflow_info, commit))
    if inserted:
        ledger.set_lifecycle(ledger_conn, label, "champion", "promoted_without_gate",
                             "train.py moves @champion to every new version; no gate exists")
    new = ledger.record_issued(ledger_conn, issued_rows(preds, area_type, cutoff, label,
                                                        created_at, interval), stats=stats)
    return {"area_type": area_type, "model_run_id": label, "new_run": inserted,
            "issued_new": new, "forecast_days": int(preds["date"].nunique()),
            "interval": interval is not None}


# ── I/O ─────────────────────────────────────────────────────────────────────────────────


def read_inputs(main_conn, area_type: str) -> tuple[pd.DataFrame, date, date, dict | None]:
    """(predictions after the cutoff, cutoff, first data day, area interval row). Each query
    is an index lookup or reads one area type's forecast rows (a few thousand)."""
    col = AREA_COLUMNS[area_type]
    cutoff, first = main_conn.execute(
        f'SELECT max("INCIDENT_DATE")::date, min("INCIDENT_DATE")::date FROM crime_incidents '
        f'WHERE "{col}" IS NOT NULL').fetchone()
    cur = main_conn.execute(
        "SELECT date, geography_id, predicted_count, model_name FROM predictions "
        "WHERE geography_type = %s AND date > %s", (area_type, cutoff))
    preds = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    row = main_conn.execute(
        "SELECT q_low, q_high, model_name FROM forecast_intervals "
        "WHERE granularity = %s AND scope = 'area'", (area_type,)).fetchone()
    interval = {"q_low": row[0], "q_high": row[1], "model_name": row[2]} if row else None
    return preds, cutoff, first, interval


def mlflow_info(label: str) -> dict:
    from mlflow.tracking import MlflowClient

    name, _, version = label.partition("/")
    client = MlflowClient()
    mv = client.get_model_version(name, version.lstrip("v"))
    run = client.get_run(mv.run_id)
    return {"run_id": mv.run_id, "params": dict(run.data.params),
            "metrics": dict(run.data.metrics)}


def run() -> list[dict]:
    import psycopg

    from nyc_crime_scripts.config import settings
    from nyc_crime_scripts.gold_ml import resources

    s = settings()
    commit = ledger.deployed_commit()  # before reading anything: no commit, no ledger write
    limits = resources.Limits.from_env()
    created_at = datetime.now(UTC)
    out = []
    with psycopg.connect(s.pg_conninfo(s.pg_db)) as main_conn, \
            psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as ledger_conn:
        main_conn.read_only = True
        resources.set_statement_timeout(main_conn, limits)
        resources.set_statement_timeout(ledger_conn, limits)
        for area_type in AREA_COLUMNS:
            preds, cutoff, first, interval = read_inputs(main_conn, area_type)
            label = check_forecast(preds, cutoff)
            with ledger_conn.transaction():
                result = record(ledger_conn, area_type, preds, cutoff, first, interval,
                                mlflow_info(label), created_at, commit, limits)
            log.info("backend ledger %s", result)
            out.append(result)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run(), default=str))


if __name__ == "__main__":
    main()
