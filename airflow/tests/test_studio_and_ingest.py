from datetime import date

import numpy as np
import pandas as pd
import pytest

from nyc_crime_scripts.gold_ml import studio


def synthetic_daily(areas=("1", "2", "3"), days=900, end=date(2026, 9, 30), seed=0):
    """Weekly-seasonal Poisson counts per area for a few crime types (gold row shape)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(end), periods=days, freq="D")
    rows = []
    for i, area in enumerate(areas):
        for crime_type, category, base in (("Robbery", "Violent", 2.0),
                                           ("Petit Larceny", "Property", 6.0),
                                           ("Harassment", "Public order", 4.0)):
            lam = base * (1 + i) * (1 + 0.4 * (dates.day_of_week >= 5))
            for d, n in zip(dates, rng.poisson(lam), strict=True):
                if n:
                    rows.append((area, d, crime_type, category, int(n)))
    return pd.DataFrame(rows, columns=["area_id", "date", "crime_type", "crime_category",
                                       "count"])


@pytest.fixture(scope="module")
def cube():
    return studio.build_cube(synthetic_daily(), ["1", "2", "3"], date(2026, 9, 30), 900)


def test_cube_rollups_and_totals(cube):
    s = studio.SERIES
    y = cube.y
    assert y.shape == (3, len(s), 900)
    assert np.array_equal(y[:, s.index("violent_count")], y[:, s.index("Robbery")])
    total = y[:, s.index("Robbery")] + y[:, s.index("Petit Larceny")] + y[:, s.index("Harassment")]
    assert np.array_equal(y[:, s.index("total_count")], total)
    assert y[:, s.index("drug_count")].sum() == 0  # no drug rows: a zero series, still modelled


def test_features_never_read_after_the_origin(cube):
    a, s = np.array([0, 1]), np.array([0, 5])
    o, h = np.array([600, 600]), np.array([30, 140])
    before = studio.features(cube, a, s, o, h)
    changed = studio.Cube(y=cube.y.copy(), areas=cube.areas, dates=cube.dates)
    changed.y[:, :, 601:] = 999  # rewrite everything after the origin
    after = studio.features(changed, a, s, o, h)
    pd.testing.assert_frame_equal(before, after)


def test_feature_values(cube):
    a, s, o, h = (np.array([0]),) * 2 + (np.array([700]), np.array([3]))
    f = studio.features(cube, a, s, o, h).iloc[0]
    y = cube.y[0, 0]
    assert f["mean_7"] == pytest.approx(y[694:701].mean())
    assert f["yoy_count"] == y[703 - 364]
    target_dow = cube.dates[703].day_of_week
    assert f["dow"] == target_dow
    same = [d for d in range(673, 701) if cube.dates[d].day_of_week == target_dow]
    assert f["same_dow_mean_4w"] == pytest.approx(y[same].mean())


def test_train_score_and_snapshot(cube):
    models, metrics, evaluation = studio.train(cube, 30)
    assert metrics["holdout_rows"] > 0
    assert metrics["mae"] < metrics["naive_mae"] * 1.2  # learns at least the naive pattern
    headline = {(r["model"], r["series_scope"], r["horizon"]): r for r in evaluation}
    for model in ("seasonal_naive", "poisson_glm", "lightgbm"):
        assert headline[model, "all", "all"]["n"] == metrics["holdout_rows"]
        assert headline[model, "total", "1-7"]["mae"] >= 0
    assert headline["seasonal_naive", "all", "all"]["coverage"] is None
    # Poisson counts: both interval models land near their nominal 80%.
    for model in ("poisson_glm", "lightgbm"):
        assert 0.65 < headline[model, "all", "all"]["coverage"] < 0.97
    assert metrics["poisson_glm_wape"] == headline["poisson_glm", "all", "all"]["wape"]
    scored = studio.score(cube, models, 10)
    assert len(scored) == 3 * len(studio.SERIES) * 10
    assert (scored["predicted_count_low"] <= scored["predicted_count"]).all()
    assert (scored["predicted_count"] <= scored["predicted_count_high"]).all()
    names = {"1": "One", "2": "Two", "3": "Three"}
    rows = studio.snapshot_rows(scored, cube, "precinct", names,
                                {"name": "m", "version": "v1", "run_id": "r"})
    assert list(rows.columns) == studio.COLUMNS
    first_day = rows[(rows["target_date"] == date(2026, 10, 1))
                     & (rows["crime_type"] == "total_count")].set_index("area_id")
    # Area 3 has three times area 1's rates: most predicted crime, lowest safety score.
    assert first_day.loc["3", "safety_score"] < first_day.loc["1", "safety_score"]
    assert first_day.loc["3", "top_specific_crime_1"] == "Petit Larceny"
    assert first_day.loc["1", "count_7d"] == int(cube.y[0, studio.SERIES.index("total_count"),
                                                        -7:].sum())


def test_forecast_horizon():
    # data through Sep 30, today Dec 10, 7 days ahead: Oct 1 .. Dec 18 = 79 days
    assert studio.forecast_horizon(date(2026, 9, 30), date(2026, 12, 10), 7) == 79
    assert studio.forecast_horizon(date(2026, 12, 9), date(2026, 12, 10), 7) == 9
    assert studio.forecast_horizon(date(2025, 1, 1), date(2026, 12, 10), 7) == studio.MAX_HORIZON


class FakeResponse:
    def __init__(self, content=b"", status=200, payload=None):
        self.content, self.status_code, self._payload = content, status, payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_socrata_pages_until_short_page(monkeypatch):
    from nyc_crime_scripts.bronze.ingest_socrata import Socrata

    pages = [b"a,b\n1,x\n2,y\n", b"a,b\n3,\n", b"a,b\n"]
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params["$offset"])
        return FakeResponse(pages[len(calls) - 1])

    api = Socrata("example.org")
    monkeypatch.setattr(api.session, "get", fake_get)
    frames = list(api.pages("abcd-1234", ("a", "b", "c"), page_size=2))
    assert calls == [0, 2]  # the second page is short: no third request
    assert [len(f) for f in frames] == [2, 1]
    assert list(frames[0].columns) == ["a", "b", "c"]  # missing column added
    assert pd.isna(frames[1].loc[0, "b"])
