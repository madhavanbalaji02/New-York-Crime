from datetime import date, timedelta

import numpy as np
import pandas as pd

from nyc_crime_backend.ml.backtest import backtest
from nyc_crime_backend.ml.features import FEATURE_COLUMNS, fill_missing_days
from nyc_crime_backend.ml.predict_daily import FORECAST_HISTORY_DAYS, days_to_forecast, forecast

LAST_REAL_DATE = pd.Timestamp("2026-02-09")


class LagOnePlusOne:
    def predict(self, x: pd.DataFrame) -> pd.Series:
        return x["lag_1"] + 1


class FeatureSum:
    """Depends on every feature, so any train/serve feature mismatch changes its output."""

    def predict(self, x: pd.DataFrame) -> pd.Series:
        return x[FEATURE_COLUMNS].sum(axis=1)


class AlwaysNegative:
    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), -5.0)


def _history(days: int = 400) -> pd.DataFrame:  # > 364: the yearly lag needs a year
    dates = pd.date_range(end=LAST_REAL_DATE, periods=days)
    return pd.DataFrame(
        {
            "geography_id": ["1"] * days + ["2"] * days,
            "date": list(dates) * 2,
            "count": [10.0] * days + [20.0] * days,
        }
    )


def test_fill_missing_days_adds_zero_rows_through_latest_date():
    daily = pd.DataFrame(
        {
            "geography_id": ["1", "1", "2"],
            "date": pd.to_datetime(["2026-01-01", "2026-01-04", "2026-01-02"]),
            "count": [5, 3, 7],
        }
    )

    filled = fill_missing_days(daily).sort_values(["geography_id", "date"])

    geo1 = filled[filled["geography_id"] == "1"]
    assert geo1["count"].tolist() == [5, 0, 0, 3]
    geo2 = filled[filled["geography_id"] == "2"]
    assert geo2["date"].dt.strftime("%m-%d").tolist() == ["01-02", "01-03", "01-04"]
    assert geo2["count"].tolist() == [7, 0, 0]


def test_forecast_starts_after_last_real_date_and_feeds_predictions_back():
    result = forecast(_history(), LagOnePlusOne(), horizon_days=3)

    expected_dates = [LAST_REAL_DATE + pd.Timedelta(d, unit="D") for d in (1, 2, 3)]
    assert sorted(result["date"].unique()) == expected_dates
    by_geo = result.sort_values("date").groupby("geography_id")["count"].apply(list)
    assert by_geo["1"] == [11, 12, 13]
    assert by_geo["2"] == [21, 22, 23]


def test_forecast_skips_geographies_without_enough_history():
    short = pd.DataFrame(
        {
            "geography_id": "3",
            "date": pd.date_range(end=LAST_REAL_DATE, periods=5),
            "count": 1.0,
        }
    )

    result = forecast(pd.concat([_history(), short]), LagOnePlusOne(), horizon_days=2)

    assert set(result["geography_id"]) == {"1", "2"}


def test_forecast_clips_negative_predictions_to_zero():
    result = forecast(_history(), AlwaysNegative(), horizon_days=1)

    assert (result["count"] == 0).all()


def test_backtest_matches_live_forecast_for_the_same_day():
    rng = np.random.default_rng(0)
    dates = pd.date_range(end=LAST_REAL_DATE, periods=420)
    history = pd.DataFrame(
        {
            "geography_id": ["1"] * 420 + ["2"] * 420,
            "date": list(dates) * 2,
            "count": rng.poisson(15, 840).astype(float),
        }
    )

    backfilled = backtest(history, FeatureSum(), start=LAST_REAL_DATE)
    live = forecast(history[history["date"] < LAST_REAL_DATE], FeatureSum(), horizon_days=1)

    merged = backfilled.merge(live, on=["geography_id", "date"], suffixes=("_backtest", "_live"))
    assert len(merged) == 2
    assert np.allclose(merged["count_backtest"], merged["count_live"])


def test_backtest_keeps_actuals_and_naive_baseline():
    result = backtest(_history(), LagOnePlusOne(), start=LAST_REAL_DATE - pd.Timedelta(2, unit="D"))

    assert sorted(result["date"].unique()) == list(pd.date_range(end=LAST_REAL_DATE, periods=3))
    assert (result.loc[result["geography_id"] == "1", ["actual", "naive"]] == 10).all().all()
    assert (result.loc[result["geography_id"] == "2", "count"] == 21).all()


def test_trimmed_history_gives_the_same_forecast():
    """forecast() carries only the last FORECAST_HISTORY_DAYS through the recursion; every
    feature must still see exactly what it would with the full history."""
    rng = np.random.default_rng(1)
    days = FORECAST_HISTORY_DAYS + 300
    dates = pd.date_range(end=LAST_REAL_DATE, periods=days)
    history = pd.DataFrame(
        {"geography_id": "1", "date": dates, "count": rng.poisson(15, days).astype(float)}
    )

    full = forecast(history, FeatureSum(), horizon_days=30)
    recent = forecast(history.tail(FORECAST_HISTORY_DAYS - 1), FeatureSum(), horizon_days=30)

    assert np.allclose(full["count"], recent["count"])


def test_days_to_forecast_covers_nypds_quarterly_lag():
    # Data through Sep 30, today Dec 10: Oct 1 .. Dec 18 (7 days past today + buffer).
    assert days_to_forecast(date(2026, 9, 30), date(2026, 12, 10), days_ahead=7) == 79


def test_days_to_forecast_includes_a_staleness_buffer_day():
    last_data = date(2026, 9, 14)
    today = date(2026, 9, 25)

    steps = days_to_forecast(last_data, today, days_ahead=7)

    # Without the buffer this would land on Oct 2 (11 + 7); the extra day
    # covers a viewer's "today" having advanced past this run's "today" by
    # the time they load the page — see test below.
    assert steps == 19
    assert last_data + timedelta(days=steps) == date(2026, 10, 3)


def test_days_to_forecast_survives_a_full_day_of_staleness():
    """The forecast this run writes must still cover `days_ahead` full days
    even for a viewer whose own "today" is one calendar day ahead of this
    run's "today" — the state right before the next scheduled run."""
    last_data = date(2026, 9, 14)
    pipeline_today = date(2026, 9, 25)
    viewer_today = pipeline_today + timedelta(days=1)
    days_ahead = 7

    steps = days_to_forecast(last_data, pipeline_today, days_ahead)
    last_forecast_date = last_data + timedelta(days=steps)

    assert (last_forecast_date - viewer_today).days >= days_ahead
