import numpy as np
import pandas as pd
import pytest

from nyc_crime_scripts.gold_ml import evaluation as ev


def test_score_table_metrics_by_hand():
    y = np.array([2.0, 0.0, 4.0, 10.0])
    horizon = np.array([1, 3, 10, 40])
    is_total = np.array([False, False, False, True])
    rows = ev.score_table(y, horizon, is_total, {
        "flat": ev.Prediction(np.array([3.0, 1.0, 4.0, 6.0])),
        "ranged": ev.Prediction(np.array([2.0, 0.0, 4.0, 10.0]),
                                low=np.array([1.0, 0.0, 5.0, 8.0]),
                                high=np.array([3.0, 1.0, 6.0, 12.0])),
    })
    by = {(r["model"], r["series_scope"], r["horizon"]): r for r in rows}
    flat = by["flat", "all", "all"]
    assert flat["n"] == 4
    assert flat["mae"] == pytest.approx((1 + 1 + 0 + 4) / 4)
    assert flat["wape"] == pytest.approx(6 / 16)  # absolute errors over actual volume
    assert flat["coverage"] is None
    assert by["flat", "all", "1-7"]["n"] == 2
    assert by["flat", "total", "29+"]["mae"] == pytest.approx(4)
    assert ("flat", "total", "1-7") not in by  # empty buckets are left out
    # The interval is widened to include the point forecast, as on the site: the third row's
    # [5, 6] becomes [4, 6] around the forecast of 4, so all four actuals are inside.
    assert by["ranged", "all", "all"]["coverage"] == pytest.approx(1.0)


def test_wape_is_none_without_volume():
    rows = ev.score_table(np.zeros(3), np.array([1, 2, 3]), np.zeros(3, bool),
                          {"m": ev.Prediction(np.ones(3))})
    assert rows[0]["wape"] is None


def test_glm_design_shape_and_missing_last_year():
    x = pd.DataFrame({
        "mean_7": [1.0, 2.0], "mean_28": [1.0, 2.0], "mean_91": [1.0, 2.0],
        "mean_364": [1.5, 2.5], "same_dow_mean_4w": [1.0, 2.0], "yoy_mean_7": [np.nan, 3.0],
        "dow": [0, 6], "month": [1, 12], "is_holiday": [0, 1], "horizon": [1, 150],
    })
    d = ev.glm_design(x, 150)
    assert d.shape == (2, 6 + 6 + 11 + 1 + 1)
    assert d[0, 5] == pytest.approx(np.log1p(1.5))  # no year of history: the yearly mean
    assert np.isfinite(d).all()


def test_poisson_interval_brackets_the_mean():
    low, high = ev.poisson_interval(np.array([0.5, 5.0, 50.0]))
    assert (low <= [0.5, 5.0, 50.0]).all() and (high >= [0.5, 5.0, 50.0]).all()
    assert low[2] < 50 < high[2]


def test_headline_flattens_the_overall_row():
    rows = [{"model": "lightgbm", "series_scope": "all", "horizon": "all", "n": 1, "mae": 1.0,
             "wape": 0.5, "coverage": 0.8},
            {"model": "lightgbm", "series_scope": "total", "horizon": "all", "n": 1,
             "mae": 9.0, "wape": 0.1, "coverage": 0.7}]
    assert ev.headline(rows) == {"lightgbm_mae": 1.0, "lightgbm_wape": 0.5,
                                 "lightgbm_coverage": 0.8}
