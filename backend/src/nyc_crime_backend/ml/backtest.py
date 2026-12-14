"""Backfills one-step-ahead predictions for past dates into the `predictions`
table with each granularity's current `@champion` model, and scores them
against what actually happened. No training happens here.

Each past date is predicted from real data through the day before — the same
features predict_daily.py builds for its first forecast day — so the trend
chart can show predicted next to actual, and the scores show how the served
model really performs.

Dates on or before the model's training cutoff are in-sample: the model saw
those exact days while training, so their error flatters it. Only dates after
the cutoff measure real accuracy, and the report keeps the two apart. The
cutoff comes from the `train_end_date` param train.py logs; models trained
before that param existed need --train-end.

Run: uv run python -m nyc_crime_backend.ml.backtest --days 730 [--train-end 2026-07-13]
"""

from __future__ import annotations

import argparse
import logging

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from nyc_crime_backend.core.config import get_settings
from nyc_crime_backend.ml.features import build_features
from nyc_crime_backend.ml.predict_daily import (
    CHAMPION_ALIAS,
    CountModel,
    load_champion,
    predict_counts,
    registered_model_name,
    write_predictions,
)
from nyc_crime_backend.ml.train import load_daily_counts
from nyc_crime_backend.services.map_service import GRANULARITY_CONFIG

log = logging.getLogger(__name__)


def backtest(daily_counts: pd.DataFrame, model: CountModel, start: pd.Timestamp) -> pd.DataFrame:
    """One row per (geography_id, date) from `start` through the last real
    date: `count` is the prediction, `actual` what happened, and `naive` the
    same-weekday-last-week baseline train.py compares against."""
    featured = build_features(daily_counts)
    rows = featured[featured["date"] >= start]
    return pd.DataFrame(
        {
            "geography_id": rows["geography_id"].to_numpy(),
            "date": rows["date"].to_numpy(),
            "count": predict_counts(model, rows),
            "actual": rows["count"].to_numpy(dtype=float),
            "naive": rows["lag_7"].to_numpy(dtype=float),
        }
    )


def score(result: pd.DataFrame) -> dict[str, float]:
    return {
        "rows": len(result),
        "mae": float(np.mean(np.abs(result["count"] - result["actual"]))),
        "naive_mae": float(np.mean(np.abs(result["naive"] - result["actual"]))),
    }


def champion_train_end(granularity: str) -> pd.Timestamp | None:
    client = MlflowClient()
    version = client.get_model_version_by_alias(registered_model_name(granularity), CHAMPION_ALIAS)
    value = client.get_run(version.run_id).data.params.get("train_end_date")
    return pd.Timestamp(value) if value else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=730, help="How many past days to backfill.")
    parser.add_argument(
        "--train-end",
        type=pd.Timestamp,
        help="Training cutoff for models that don't record train_end_date.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)

    for granularity in GRANULARITY_CONFIG:
        model, model_label = load_champion(granularity)
        daily_counts = load_daily_counts(granularity)
        start = daily_counts["date"].max() - pd.Timedelta(args.days - 1, unit="D")
        result = backtest(daily_counts, model, start)
        written = write_predictions(result, granularity, model_label)
        log.info(
            "%s: wrote %d rows for %s..%s using %s",
            granularity,
            written,
            result["date"].min().date(),
            result["date"].max().date(),
            model_label,
        )

        train_end = champion_train_end(granularity) or args.train_end
        if train_end is None:
            log.warning("  no training cutoff known; every score below may be in-sample")
            periods = {"all dates": result}
        else:
            periods = {
                f"in-sample (<= {train_end.date()})": result[result["date"] <= train_end],
                f"unseen (> {train_end.date()})": result[result["date"] > train_end],
            }
        for name, part in periods.items():
            if part.empty:
                continue
            s = score(part)
            log.info(
                "  %-28s MAE %.2f vs naive lag-7 %.2f (%+.1f%%) over %d rows",
                name,
                s["mae"],
                s["naive_mae"],
                100 * (s["naive_mae"] - s["mae"]) / s["naive_mae"],
                s["rows"],
            )


if __name__ == "__main__":
    main()
