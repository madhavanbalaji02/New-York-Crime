"""Forecasts daily crime counts for every geography through
`forecast_days_ahead` days (core/config.py) past today, New York time, and
writes them into the `predictions` table. Run daily by the predict_daily_dag
Airflow DAG, after the ETL DAG has landed new data.

NYPD publishes its data quarterly, so the last real day is one to four months
behind today, and the forecast has to start the day after the last real data,
not tomorrow: day 1 is the only day whose lag features are all real counts.
With data through Sep 30, today Dec 10 and 7 days ahead, that is 79 forecast
days (Oct 1 .. Dec 18); the frontend shows the last 7 as the forecast and the
rest as the bridge from the last data.

"Today" is fixed at the moment this script runs, once a day (see
predict_daily_dag, scheduled ~23:00 New York time). A viewer's own "today"
keeps advancing for the ~23 hours until the next run, so without a buffer the
forecast would fall one day short of `forecast_days_ahead` for almost the
entire day. `STALENESS_BUFFER_DAYS` adds one extra day so a full week ahead
is always available no matter when in the day someone looks — see
days_to_forecast().

Days after the first are recursive: each day's prediction is appended to the
history as if it were a real count, so the next day's lag_1/rolling features
can be computed from it. That lets any one-step-ahead model forecast any
number of days without retraining, at the cost of errors compounding with
distance.

Model contract: whatever is registered as `crime_count_{granularity}` with
the `@champion` alias is loaded as an MLflow pyfunc model and called with
features.FEATURE_COLUMNS plus a categorical `geography_id` column. Register
a better model under that name and move the alias to it, and this script
serves it with no code changes.

Run: uv run python -m nyc_crime_backend.ml.predict_daily
Override for one run: FORECAST_DAYS_AHEAD=10 uv run python -m ...
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Protocol
from zoneinfo import ZoneInfo

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sqlalchemy import bindparam, text

from nyc_crime_backend.core.config import get_settings
from nyc_crime_backend.db.session import engine
from nyc_crime_backend.ml.features import (
    FEATURE_COLUMNS,
    add_lag_and_rolling_features,
    add_time_features,
)
from nyc_crime_backend.ml.train import load_daily_counts
from nyc_crime_backend.services.map_service import GRANULARITY_CONFIG

log = logging.getLogger(__name__)

CHAMPION_ALIAS = "champion"

# "Today" is New York's date: the DAG runs at 23:00 New York time, which is already
# the next day in UTC.
NY_TZ = ZoneInfo("America/New_York")
# History carried through the recursion: enough for the longest feature
# (lag_364 / rolling_mean_364) plus slack. Recomputing features over all
# twenty years at every one of ~80 steps would be pure waste.
FORECAST_HISTORY_DAYS = 400

# See module docstring: covers the gap between this run's "today" and a
# viewer's own "today" up to ~23 hours later, before the next run refreshes it.
STALENESS_BUFFER_DAYS = 1


class CountModel(Protocol):
    def predict(self, x: pd.DataFrame) -> np.ndarray | pd.Series: ...


def registered_model_name(granularity: str) -> str:
    return f"crime_count_{granularity}"


def load_champion(granularity: str) -> tuple[CountModel, str]:
    """Returns the champion model plus a "name/vN" label recorded in the
    predictions table, so every row says exactly which model produced it."""
    name = registered_model_name(granularity)
    version = MlflowClient().get_model_version_by_alias(name, CHAMPION_ALIAS).version
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    return model, f"{name}/v{version}"


def predict_counts(model: CountModel, featured_rows: pd.DataFrame) -> np.ndarray:
    """The single place the model is called, shared by forecasting and backtesting."""
    x = featured_rows[[*FEATURE_COLUMNS, "geography_id"]].copy()
    # LightGBM stores the training-time category mapping inside the model,
    # so only the dtype has to match here, not the exact category set.
    x["geography_id"] = x["geography_id"].astype("category")
    return np.clip(np.asarray(model.predict(x), dtype=float), 0, None)


def _predict_next_day(history: pd.DataFrame, model: CountModel) -> pd.DataFrame:
    target = history["date"].max() + pd.Timedelta(1, unit="D")
    geographies = history["geography_id"].unique()
    # A float NaN, not pd.NA: pd.NA would turn `count` and every lag/rolling
    # column derived from it into object dtype, which LightGBM rejects.
    stub = pd.DataFrame({"geography_id": geographies, "date": target, "count": np.nan})

    combined = pd.concat([history, stub], ignore_index=True)
    combined = add_lag_and_rolling_features(add_time_features(combined))
    # Geographies without enough history for every lag/rolling window are
    # skipped rather than fed NaNs.
    rows = combined[combined["date"] == target].dropna(subset=FEATURE_COLUMNS)

    return pd.DataFrame(
        {
            "geography_id": rows["geography_id"].to_numpy(),
            "date": target,
            "count": predict_counts(model, rows),
        }
    )


def forecast(daily_counts: pd.DataFrame, model: CountModel, horizon_days: int) -> pd.DataFrame:
    """daily_counts: real history, one row per (geography_id, date, count)
    with no missing days (train.load_daily_counts guarantees that).

    Returns one row per (geography_id, date) for the `horizon_days` days
    after the last real date, with `count` holding the predicted value.
    """
    history = daily_counts[["geography_id", "date", "count"]].copy()
    history = history[
        history["date"] > history["date"].max() - pd.Timedelta(FORECAST_HISTORY_DAYS, unit="D")
    ]
    history["count"] = history["count"].astype(float)

    predicted_days = []
    for _ in range(horizon_days):
        next_day = _predict_next_day(history, model)
        predicted_days.append(next_day)
        history = pd.concat([history, next_day], ignore_index=True)

    return pd.concat(predicted_days, ignore_index=True)


def days_to_forecast(last_data_date: date, today: date, days_ahead: int) -> int:
    """Forecast steps needed to go from the day after the last real data
    through `days_ahead` days past today, plus STALENESS_BUFFER_DAYS so that
    stays true even just before the next run (see module docstring)."""
    return (today - last_data_date).days + days_ahead + STALENESS_BUFFER_DAYS


def write_predictions(predicted: pd.DataFrame, granularity: str, model_label: str) -> int:
    """Replaces any existing predictions for the same (granularity, date),
    whichever model wrote them, so the table always holds the newest
    forecast for each day. Re-running is safe."""
    if predicted.empty:
        return 0

    rows = pd.DataFrame(
        {
            "date": predicted["date"].dt.date,
            "geography_id": predicted["geography_id"].astype(str),
            "geography_type": granularity,
            "predicted_count": predicted["count"],
            "model_name": model_label,
        }
    )
    delete_stmt = text(
        "DELETE FROM predictions WHERE geography_type = :g AND date IN :dates"
    ).bindparams(bindparam("dates", expanding=True))

    with engine.begin() as conn:
        conn.execute(delete_stmt, {"g": granularity, "dates": sorted(rows["date"].unique())})
        rows.to_sql("predictions", conn, if_exists="append", index=False)

    return len(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    today = datetime.now(NY_TZ).date()

    for granularity in GRANULARITY_CONFIG:
        model, model_label = load_champion(granularity)
        daily_counts = load_daily_counts(granularity)
        last_data_date = daily_counts["date"].max().date()
        steps = days_to_forecast(last_data_date, today, settings.forecast_days_ahead)
        predicted = forecast(daily_counts, model, steps)
        written = write_predictions(predicted, granularity, model_label)
        log.info(
            "%s: %d rows for %s..%s using %s (data through %s, today %s)",
            granularity,
            written,
            predicted["date"].min().date(),
            predicted["date"].max().date(),
            model_label,
            last_data_date,
            today,
        )


if __name__ == "__main__":
    main()
