"""Likely ranges for the daily forecasts, from how wrong the forecast really was.

The served forecast is recursive: each day is predicted from the days before, predicted ones
included, for up to ~4 months past the last real data. One-day-ahead errors (ml/backtest.py)
would understate that, so this replays the production forecast from the champion model's
training cutoff, over the HOLDOUT days the model never saw, exactly as predict_daily.py runs
it, and compares every day with what happened. Those errors, not a model assumption, set the
range (split-conformal style):

    city total   ratio  r = actual / forecast;           range = forecast * [q10(r), q90(r)]
    one area     z = (actual - forecast) / sqrt(forecast); range = forecast + [q10, q90] * sqrt
                 (pooled over every area: a single area's day is close to Poisson noise, so
                 the spread grows with the square root of its count)

An 80% range: about 4 days in 5 should land inside. `coverage` records how many replayed
days did (by construction close to 0.8; it is there to catch a broken run). Days further out
than the replay reached reuse the same spread, which the frontend says.

Run: uv run python -m nyc_crime_backend.ml.intervals
"""

from __future__ import annotations

import logging

import mlflow
import numpy as np
import pandas as pd
from sqlalchemy import text

from nyc_crime_backend.core.config import get_settings
from nyc_crime_backend.db.session import engine
from nyc_crime_backend.ml.backtest import champion_train_end
from nyc_crime_backend.ml.predict_daily import forecast, load_champion
from nyc_crime_backend.ml.train import load_daily_counts
from nyc_crime_backend.services.forecast_range import MIN_SCALE
from nyc_crime_backend.services.map_service import GRANULARITY_CONFIG

log = logging.getLogger(__name__)

LOW_Q, HIGH_Q = 0.1, 0.9


def city_spread(replayed: pd.DataFrame) -> dict:
    """replayed: one row per (geography_id, date) with `count` (forecast) and `actual`."""
    day = replayed.groupby("date")[["count", "actual"]].sum()
    day = day[day["count"] > 0]
    r = day["actual"] / day["count"]
    lo, hi = float(r.quantile(LOW_Q)), float(r.quantile(HIGH_Q))
    covered = ((day["actual"] >= day["count"] * lo) & (day["actual"] <= day["count"] * hi)).mean()
    return {"q_low": lo, "q_high": hi, "coverage": float(covered), "n": len(day)}


def area_spread(replayed: pd.DataFrame) -> dict:
    scale = np.sqrt(np.maximum(replayed["count"], MIN_SCALE))
    z = (replayed["actual"] - replayed["count"]) / scale
    lo, hi = float(z.quantile(LOW_Q)), float(z.quantile(HIGH_Q))
    low = np.maximum(replayed["count"] + lo * scale, 0)
    high = replayed["count"] + hi * scale
    covered = ((replayed["actual"] >= low) & (replayed["actual"] <= high)).mean()
    return {"q_low": lo, "q_high": hi, "coverage": float(covered), "n": len(replayed)}


def replay(daily_counts: pd.DataFrame, model, origin: pd.Timestamp) -> pd.DataFrame:
    history = daily_counts[daily_counts["date"] <= origin]
    future = daily_counts[daily_counts["date"] > origin]
    horizon = int((future["date"].max() - origin).days)
    predicted = forecast(history, model, horizon)
    return predicted.merge(
        future[["geography_id", "date", "count"]].rename(columns={"count": "actual"}),
        on=["geography_id", "date"],
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)

    for granularity in GRANULARITY_CONFIG:
        model, model_label = load_champion(granularity)
        origin = champion_train_end(granularity)
        if origin is None:
            log.warning("%s: champion has no train_end_date; skipping", granularity)
            continue
        daily_counts = load_daily_counts(granularity)
        replayed = replay(daily_counts, model, origin)
        horizon = int((replayed["date"].max() - origin).days)
        for scope, spread in (("city", city_spread(replayed)), ("area", area_spread(replayed))):
            log.info(
                "%s %s: q10 %.3f q90 %.3f coverage %.2f over %d (origin %s, %d days)",
                granularity,
                scope,
                spread["q_low"],
                spread["q_high"],
                spread["coverage"],
                spread["n"],
                origin.date(),
                horizon,
            )
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO forecast_intervals (granularity, scope, q_low, q_high,
                            coverage, n, origin_date, horizon_days, model_name, created_at)
                        VALUES (:g, :s, :lo, :hi, :cov, :n, :origin, :h, :m, now())
                        ON CONFLICT (granularity, scope) DO UPDATE SET q_low = EXCLUDED.q_low,
                            q_high = EXCLUDED.q_high, coverage = EXCLUDED.coverage,
                            n = EXCLUDED.n, origin_date = EXCLUDED.origin_date,
                            horizon_days = EXCLUDED.horizon_days,
                            model_name = EXCLUDED.model_name, created_at = now()
                        """
                    ),
                    {
                        "g": granularity,
                        "s": scope,
                        "lo": spread["q_low"],
                        "hi": spread["q_high"],
                        "cov": spread["coverage"],
                        "n": spread["n"],
                        "origin": origin.date(),
                        "h": horizon,
                        "m": model_label,
                    },
                )


if __name__ == "__main__":
    main()
