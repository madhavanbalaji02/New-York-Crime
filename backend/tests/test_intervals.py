import pandas as pd
import pytest

pytest.importorskip("mlflow")

from nyc_crime_backend.ml.intervals import area_spread, city_spread  # noqa: E402


def _replayed(pairs, areas=("a", "b")):
    rows = []
    days = pd.date_range("2026-01-01", periods=len(pairs), freq="D")
    for day, (pred, actual) in zip(days, pairs, strict=True):
        for g in areas:
            rows.append(
                {
                    "geography_id": g,
                    "date": day,
                    "count": pred,
                    "actual": actual,
                }
            )
    return pd.DataFrame(rows)


def test_city_spread_is_a_ratio_and_covers_about_80_percent():
    # Real days came in at 0.80 .. 1.18 of the forecast, evenly.
    pairs = [(100.0, 80.0 + 2 * i) for i in range(20)]
    s = city_spread(_replayed(pairs))
    assert 0.8 < s["q_low"] < 0.85 and 1.12 < s["q_high"] < 1.18
    assert s["coverage"] == pytest.approx(0.8, abs=0.06)
    assert s["n"] == 20


def test_area_spread_scales_with_sqrt():
    # Forecast 4, real 2..6: z = (actual - 4) / 2.
    pairs = [(4.0, float(a)) for a in (2, 3, 4, 5, 6) * 4]
    s = area_spread(_replayed(pairs, areas=("a",)))
    assert s["q_low"] == pytest.approx(-1.0) and s["q_high"] == pytest.approx(1.0)
