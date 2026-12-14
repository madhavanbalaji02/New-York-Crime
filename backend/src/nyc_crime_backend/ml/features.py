"""Shared feature engineering for both training (ml/train.py) and daily
inference (ml/predict_daily.py). Using the exact same functions for both is
what keeps "features the model was trained on" and "features it sees in
production" consistent — any drift between the two would silently degrade
predictions in a way that's hard to notice from training metrics alone.
"""

from __future__ import annotations

import holidays as holidays_lib
import pandas as pd

_US_HOLIDAYS = holidays_lib.US(subdiv="NY", years=range(2005, 2031))

LAGS = (1, 7, 14, 364)
ROLLING_WINDOWS = (7, 28, 364)

FEATURE_COLUMNS = [
    "day_of_week",
    "is_weekend",
    "month",
    "year",
    "is_holiday",
    *[f"lag_{lag}" for lag in LAGS],
    *[f"rolling_mean_{window}" for window in ROLLING_WINDOWS],
]


def fill_missing_days(daily_counts: pd.DataFrame) -> pd.DataFrame:
    """Adds a count=0 row for every day a geography had no crimes, from its
    first observed day through the latest day in the data.

    A GROUP BY over incidents produces no row at all for a zero-crime day,
    and the lag/rolling features below shift by row position, not by
    calendar date — so without this, a gap would make e.g. lag_1 silently
    read a count from two or more days back.
    """
    end = daily_counts["date"].max()
    starts = daily_counts.groupby("geography_id")["date"].min()
    full_index = pd.MultiIndex.from_tuples(
        [(geo, day) for geo, start in starts.items() for day in pd.date_range(start, end)],
        names=["geography_id", "date"],
    )
    return (
        daily_counts.set_index(["geography_id", "date"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )


def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Calendar-derived features. Each one targets a distinct, explainable
    pattern in daily crime counts:

    - day_of_week: weekday-specific patterns (certain offenses cluster on
      weekend nights, others on weekdays).
    - is_weekend: a coarser version of the same signal. Redundant with
      day_of_week in principle (a tree model could learn "5 or 6" on its
      own), but making a known, strong split explicit means less data is
      needed to discover it, which matters with a modest training set.
    - month: broad seasonality (NYC crime trends up in warmer months).
    - year: lets the model capture a long-run level shift across the
      training period (e.g. a pandemic-era dip) that pure seasonality
      features can't represent.
    - is_holiday: holidays disrupt routine patterns in both directions
      depending on offense type — shopping-related theft can spike, other
      routine daytime offenses can dip. Using the `holidays` package rather
      than a hand-maintained date list keeps this correct across years
      without upkeep.
    """
    out = df.copy()
    dt = pd.to_datetime(out[date_col])
    out["day_of_week"] = dt.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = dt.dt.month
    out["year"] = dt.dt.year
    out["is_holiday"] = dt.dt.date.map(lambda d: d in _US_HOLIDAYS).astype(int)
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame, group_col: str = "geography_id", value_col: str = "count"
) -> pd.DataFrame:
    """Lag and rolling-mean features, computed per-geography (groupby) so
    one area's history never leaks into another's.

    - lag_1: yesterday's count for this geography — short-term
      autocorrelation; today tends to resemble yesterday more than a
      randomly chosen day.
    - lag_7 / lag_14: this same weekday 1-2 weeks back. This is a much
      stronger signal than day_of_week alone once a geography's baseline
      has drifted: day_of_week can only say "it's a Tuesday", it can't say
      whether *this area's* Tuesdays have been trending up or down lately —
      lag_7 anchors directly to that.
    - rolling_mean_7 / rolling_mean_28: a smoothed recent baseline for the
      geography, independent of any single noisy day. Crime levels drift
      over months/years (policy changes, demographics); the rolling mean
      lets the model track "where this area's count has actually been
      lately" rather than only its long-run historical average.
    - lag_364 / rolling_mean_364: the same weekday a year earlier, and the
      past year's average. Added for NYC: NYPD publishes quarterly, so a
      forecast has to run 1-4 months past the last real day, recursively.
      Over that distance lag_1..rolling_mean_28 are fed by earlier
      predictions, while lag_364 is still real data (for any horizon under
      a year), which anchors the recursion to last year's seasonal shape.

    Every rolling/lag window is shifted by at least one day before
    aggregating, so no feature for a given date ever uses that date's own
    count — the count column is the prediction target.
    """
    out = df.sort_values([group_col, "date"]).copy()
    grouped = out.groupby(group_col)[value_col]

    for lag in LAGS:
        out[f"lag_{lag}"] = grouped.shift(lag)

    for window in ROLLING_WINDOWS:
        out[f"rolling_mean_{window}"] = grouped.transform(
            lambda s, w=window: s.shift(1).rolling(w, min_periods=w).mean()
        )

    return out


def build_features(daily_counts: pd.DataFrame) -> pd.DataFrame:
    """daily_counts: one row per (geography_id, date, count).

    Returns the same rows with FEATURE_COLUMNS added. Rows without enough
    history for the longest lag/rolling window (the first year of each
    geography's series) are dropped rather than imputed — imputing e.g. 0
    would tell the model those areas had zero crime during the warm-up
    window, which is false and would bias it. With ~2400 days of history
    per geography, losing the first 28 is a small, worthwhile cost for a
    clean training set.
    """
    out = add_time_features(daily_counts)
    out = add_lag_and_rolling_features(out)
    return out.dropna(subset=FEATURE_COLUMNS)
