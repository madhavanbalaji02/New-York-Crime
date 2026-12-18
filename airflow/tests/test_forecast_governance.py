"""Forecast governance (synthetic data only): the backend's daily forecasts in the ledger,
rolling-origin backtests, report-only champion/challenger decisions and resource guards.

Database tests need LEDGER_TEST_PG_DSN (a scratch PostgreSQL), like test_forecast_ledger."""

from __future__ import annotations

import ast
import hashlib
import sys
import types
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_forecast_ledger import CUTOFF, DSN, NOW, model_run, pg, synthetic_daily

from nyc_crime_scripts.gold_ml import backend_ledger as bl
from nyc_crime_scripts.gold_ml import backtest as bt
from nyc_crime_scripts.gold_ml import forecast_eval as fe
from nyc_crime_scripts.gold_ml import gate, ledger, resources, studio

ROOT = Path(__file__).parents[1]


# ── synthetic cube for backtests ────────────────────────────────────────────────────────


def gold_daily(areas=("1", "2"), days=560, end=date(2026, 9, 30), seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(end), periods=days, freq="D")
    rows = []
    for i, area in enumerate(areas):
        for crime_type, category, base in (("Robbery", "Violent", 1.5),
                                           ("Petit Larceny", "Property", 5.0)):
            lam = base * (1 + i) * (1 + 0.4 * (dates.day_of_week >= 5))
            for d, n in zip(dates, rng.poisson(lam), strict=True):
                if n:
                    rows.append((area, d, crime_type, category, int(n)))
    return pd.DataFrame(rows, columns=["area_id", "date", "crime_type", "crime_category",
                                       "count"])


@pytest.fixture(scope="module")
def cube():
    return studio.build_cube(gold_daily(), ["1", "2"], date(2026, 9, 30), 560)


@pytest.fixture(autouse=True)
def small_models(monkeypatch):
    """Fewer trees and threads: the same model code, fast and deterministic in tests."""
    monkeypatch.setattr(studio, "PARAMS", {**studio.PARAMS, "n_estimators": 20,
                                           "n_jobs": 1})


CONFIG = bt.BacktestConfig(area_type="precinct", origins=2, spacing_days=28, max_horizon=14)
LOOSE = resources.Limits(max_rss_mb=1e9, max_scratch_mb=512, min_free_disk_gb=0)


# ── C2: rolling-origin backtest ─────────────────────────────────────────────────────────


def test_origins_are_time_ordered_and_fully_scored(cube):
    idx = bt.origin_indices(cube, CONFIG)
    assert idx == sorted(idx) and len(idx) == 2 and idx[1] - idx[0] == 28
    assert idx[-1] + CONFIG.max_horizon == cube.last  # every origin reaches every horizon


def test_too_little_history_is_refused():
    short = studio.build_cube(gold_daily(days=400), ["1", "2"], date(2026, 9, 30), 400)
    with pytest.raises(ValueError, match="not enough history"):
        bt.origin_indices(short, CONFIG)


@pytest.mark.parametrize("bad", [{"origins": 0}, {"origins": 13}, {"max_horizon": 151},
                                 {"spacing_days": 3}, {"area_type": "borough"}])
def test_config_is_validated(bad):
    with pytest.raises(ValueError):
        bt.BacktestConfig(**{"area_type": "precinct", **bad})


def test_changing_any_day_after_the_origin_leaves_its_forecast_unchanged(cube):
    """The leakage test: forecasts and baselines from origin B may depend only on days <= B."""
    origin = bt.origin_indices(cube, CONFIG)[0]
    before = bt.predict_origin(cube, origin, CONFIG)
    future = studio.Cube(y=cube.y.copy(), areas=cube.areas, dates=cube.dates)
    future.y[:, :, origin + 1:] *= 7  # a huge level shift after the origin
    after = bt.predict_origin(future, origin, CONFIG)
    cols = ["model", "model_low", "model_high", "seasonal_naive", "historical_average"]
    pd.testing.assert_frame_equal(before[cols], after[cols])
    assert not np.allclose(before["actual"], after["actual"])  # only the actuals moved


def test_the_leakage_test_catches_a_leak(cube, monkeypatch):
    """Mutation: if the origin cut is removed, the test above must fail."""
    origin = bt.origin_indices(cube, CONFIG)[0]
    monkeypatch.setattr(bt, "cut", lambda c, o: c)  # leak: the whole cube is visible
    before = bt.predict_origin(cube, origin, CONFIG)
    future = studio.Cube(y=cube.y.copy(), areas=cube.areas, dates=cube.dates)
    future.y[:, :, origin + 1:] *= 7
    after = bt.predict_origin(future, origin, CONFIG)
    assert not np.allclose(before["model"], after["model"])


def test_baselines_follow_their_definitions(cube):
    origin = bt.origin_indices(cube, CONFIG)[0]
    out = bt.predict_origin(cube, origin, CONFIG)
    o_date = cube.dates[origin]
    for r in out.sample(25, random_state=1).itertuples():
        a, s = cube.areas.index(r.area_id), studio.SERIES.index(r.crime_target)
        series = cube.y[a, s, :origin + 1]
        same_dow = [series[-1 - k] for k in range(28)
                    if (o_date - pd.Timedelta(days=k)).day_of_week ==
                    pd.Timestamp(r.target_date).day_of_week]
        assert r.seasonal_naive == pytest.approx(np.mean(same_dow))
        assert r.historical_average == pytest.approx(series[-364:].mean())


def test_a_target_without_any_data_is_missing_not_zero(conn):
    if not DSN:
        pytest.skip("LEDGER_TEST_PG_DSN not set")
    bl.record(conn, "precinct", preds(days=5, areas=("75",)), CUTOFF, date(2006, 1, 1), None,
              mlflow_info(), datetime(2026, 12, 17, tzinfo=UTC))
    through = date(2026, 12, 31)
    daily = synthetic_daily(["75"], ["Robbery"], CUTOFF - timedelta(days=420), through)
    with conn.transaction():
        out = fe.evaluate(conn, "precinct", daily, {"75"}, "gold@9", through, now=NOW)
    assert out["matched"] == 0 and out["missing_outcomes"] == 5


def test_training_targets_never_pass_the_origin(cube, monkeypatch):
    seen = []
    real = studio.fit_models

    def spy(c, h):
        out = real(c, h)
        seen.append((c.last, len(c.dates)))
        return out

    monkeypatch.setattr(studio, "fit_models", spy)
    origin = bt.origin_indices(cube, CONFIG)[0]
    bt.predict_origin(cube, origin, CONFIG)
    assert seen == [(origin, origin + 1)]


def test_backtest_is_reproducible(cube, tmp_path):
    a = bt.run_backtest(cube, CONFIG, LOOSE, tmp_path)
    b = bt.run_backtest(cube, CONFIG, LOOSE, tmp_path)
    pd.testing.assert_frame_equal(a[0], b[0])
    assert a[1] == b[1]


def test_metric_rows_cover_slices_with_sample_size(cube, tmp_path):
    detail, rows, measured = bt.run_backtest(cube, CONFIG, LOOSE, tmp_path)
    assert len(detail) == 2 * len(studio.SERIES) * 14 * 2  # areas x series x horizons x origins
    keys = {(r["predictor"], r["crime_target"], r["horizon_bucket"], r["period"]) for r in rows}
    assert len(keys) == len(rows)
    overall = [r for r in rows if r["crime_target"] == fe.ALL_SERIES and r["period"] ==
               bt.ALL_PERIODS and r["horizon_bucket"] == "all"]
    assert {r["predictor"] for r in overall} == {"model", "seasonal_naive",
                                                 "historical_average"}
    for r in overall:
        assert r["n"] == r["expected_n"] == len(detail) and r["missing_rate"] == 0
    model = next(r for r in overall if r["predictor"] == "model")
    assert 0 <= model["interval_coverage"] <= 1 and model["interval_level"] == 0.8
    assert measured["peak_rss_mb"] > 0 and measured["duration_seconds"] > 0
    assert not any("mape" in k for r in rows for k in r)


def test_missing_predictions_and_zero_actuals():
    detail = pd.DataFrame({
        "origin_date": date(2026, 1, 1), "horizon": [1, 2, 3, 4], "crime_target": "Robbery",
        "actual": [0.0, 0.0, 0.0, 0.0], "model": [0.5, 0.2, 0.0, 1.0],
        "model_low": [0.0] * 4, "model_high": [1.0] * 4,
        "seasonal_naive": [0.0, np.nan, np.nan, 0.0],
        "historical_average": [np.nan] * 4})
    rows = bt.metric_rows(detail, ("model", "seasonal_naive", "historical_average"))
    get = {(r["predictor"], r["crime_target"], r["horizon_bucket"], r["period"]): r
           for r in rows}
    m = get[("model", "Robbery", "all", bt.ALL_PERIODS)]
    assert m["wape"] is None and np.isfinite(m["poisson_deviance"])  # zero actual total
    naive = get[("seasonal_naive", "Robbery", "all", bt.ALL_PERIODS)]
    assert naive["n"] == 2 and naive["expected_n"] == 4 and naive["missing_rate"] == 0.5
    hist = get[("historical_average", "Robbery", "all", bt.ALL_PERIODS)]
    assert hist["n"] == 0 and hist["missing_rate"] == 1 and hist["mae"] is None  # not zero


def test_run_id_depends_on_everything_that_changes_the_result():
    base = bt.backtest_run_id(CONFIG, "gold@1", "fv_a", "abc")
    assert base == bt.backtest_run_id(CONFIG, "gold@1", "fv_a", "abc")
    others = {bt.backtest_run_id(CONFIG, "gold@2", "fv_a", "abc"),
              bt.backtest_run_id(CONFIG, "gold@1", "fv_b", "abc"),
              bt.backtest_run_id(CONFIG, "gold@1", "fv_a", "def"),
              bt.backtest_run_id(bt.BacktestConfig("precinct", origins=3), "gold@1", "fv_a",
                                 "abc")}
    assert base not in others and len(others) == 4


# ── C4: resource guards ─────────────────────────────────────────────────────────────────


def test_memory_guard_stops_a_backtest(cube, tmp_path):
    with pytest.raises(resources.ResourceRefused, match="memory budget"):
        bt.run_backtest(cube, CONFIG, resources.Limits(max_rss_mb=1), tmp_path)


def test_scratch_guard(tmp_path):
    (tmp_path / "big").write_bytes(b"x" * 3 * 1024 * 1024)
    with pytest.raises(resources.ResourceRefused, match="scratch disk"):
        resources.check_scratch(tmp_path, resources.Limits(max_scratch_mb=2))
    assert resources.check_scratch(tmp_path, resources.Limits(max_scratch_mb=4)) > 0


def test_free_disk_guard(tmp_path):
    with pytest.raises(resources.ResourceRefused, match="free disk"):
        resources.check_free_disk(tmp_path, resources.Limits(min_free_disk_gb=1e9))
    assert resources.check_free_disk(tmp_path, resources.Limits(min_free_disk_gb=0)) > 0


def test_limits_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("FORECAST_MAX_RSS_MB", "1234")
    monkeypatch.setenv("FORECAST_STATEMENT_TIMEOUT_MS", "5000")
    lim = resources.Limits.from_env(lock_wait_seconds=9)
    assert (lim.max_rss_mb, lim.statement_timeout_ms, lim.lock_wait_seconds) == (1234, 5000, 9)


# ── C3: report-only decisions ───────────────────────────────────────────────────────────


def ev(mae, n=500, bias=0.1, cov=0.8, naive=None, hist=None, slices=()):
    out = {("model", "all_series", "all"): {"n": n, "mae": mae, "bias": bias,
                                            "interval_coverage": cov}}
    if naive is not None:
        out[("seasonal_naive", "all_series", "all")] = {"n": n, "mae": naive}
    if hist is not None:
        out[("historical_average", "all_series", "all")] = {"n": n, "mae": hist}
    for key, m in slices:
        out[("model", *key)] = {"n": n, "mae": m, "bias": 0, "interval_coverage": cov}
    return out


GATE = gate.GateConfig(min_sample=100, max_mae_ratio_vs_champion=1.0,
                       max_mae_ratio_vs_baselines=1.0, max_abs_bias=0.5, coverage_low=0.7,
                       coverage_high=0.9, max_slice_regression=1.1,
                       important_slices=(("Robbery", "1-7"),))


def test_no_finalized_outcomes_means_the_gate_is_unavailable():
    for forward in (None, {}, ev(1.0, n=5)):  # nothing, or too few finalized outcomes
        d = gate.decide(ev(1.0, naive=2, hist=2), ev(1.2), forward, GATE)
        assert d.outcome == "unavailable"
        assert d.reasons == ["promotion gate unavailable — insufficient finalized production "
                             "outcomes"]


def test_without_thresholds_comparisons_are_only_reported():
    d = gate.decide(ev(1.0, naive=2, hist=3), ev(1.2), ev(1.2), None)
    assert d.outcome == "no_gate_configured"
    overall = d.checks[0]
    assert overall["candidate"]["mae"] == 1.0 and overall["champion"]["mae"] == 1.2
    assert overall["seasonal_naive"]["mae"] == 2 and overall["historical_average"]["mae"] == 3


def test_a_configured_gate_passes_or_fails_with_reasons():
    slices = ((("Robbery", "1-7"), 1.0),)
    ok = gate.decide(ev(1.0, naive=2, hist=2, slices=slices), ev(1.2, slices=slices),
                     ev(1.2), GATE)
    assert ok.outcome == "pass"
    bad = gate.decide(ev(1.5, bias=0.9, cov=0.5, naive=1.4, hist=2,
                         slices=((("Robbery", "1-7"), 2.0),)),
                      ev(1.2, slices=slices), ev(1.2), GATE)
    assert bad.outcome == "fail"
    text = " ".join(bad.reasons)
    for part in ("champion", "seasonal_naive", "bias", "coverage", "Robbery/1-7"):
        assert part in text
    small = gate.decide(ev(1.0, n=10, naive=2, hist=2), ev(1.2), ev(1.2), GATE)
    assert small.outcome == "fail" and "sample" in small.reasons[0]


def test_decisions_are_deterministic_and_report_only():
    args = (ev(1.0, naive=2, hist=2), ev(1.2), ev(1.2), GATE)
    assert gate.decide(*args).as_json() == gate.decide(*args).as_json()
    with pytest.raises(NotImplementedError):
        gate.decide(*args, mode="enforced")


def test_there_is_no_default_gate():
    with pytest.raises(TypeError):
        gate.GateConfig()  # every threshold must be given explicitly


def test_nothing_in_governance_moves_the_mlflow_champion():
    for mod in (bt, gate, bl, resources):
        tree = ast.parse(Path(mod.__file__).read_text())
        names = {n.attr if isinstance(n, ast.Attribute) else getattr(n, "id", None)
                 for n in ast.walk(tree)}
        assert "set_registered_model_alias" not in names
    tree = ast.parse(Path(gate.__file__).read_text())
    assert "set_lifecycle" not in {getattr(n, "attr", None) for n in ast.walk(tree)}


# ── C1: the backend's daily forecasts ───────────────────────────────────────────────────


def preds(days=3, label="crime_count_precinct/v5", start=1, areas=("75", "76")):
    return pd.DataFrame([{"date": CUTOFF + timedelta(days=d), "geography_id": a,
                          "predicted_count": 4.0 + d, "model_name": label}
                         for d in range(start, start + days) for a in areas])


def test_area_range_matches_the_backend_formula():
    # backend services/forecast_range.area_range: scale = sqrt(max(p, 0.5))
    assert bl.area_range(4.0, -1.2, 1.5) == pytest.approx((1.6, 7.0))
    assert bl.area_range(0.0, -1.0, 2.0) == pytest.approx((0.0, 2 * 0.5 ** 0.5))


@pytest.mark.parametrize("frame,match", [
    (preds().iloc[0:0], "no predictions"),
    (pd.concat([preds(), preds(label="crime_count_precinct/v6", start=4)]), "2 model labels"),
    (preds(start=2), "day after the cutoff"),
    (pd.concat([preds(days=1), preds(days=1, start=3)]), "missing days"),
])
def test_only_one_models_forecast_from_the_cutoff_is_recorded(frame, match):
    with pytest.raises(bl.NotOneForecast, match=match):
        bl.check_forecast(frame, CUTOFF)


def test_issued_rows_and_intervals():
    rows = bl.issued_rows(preds(days=2), "precinct", CUTOFF, "crime_count_precinct/v5",
                          NOW, (-1.0, 1.0))
    r = dict(zip(ledger.ISSUED_COLUMNS, rows[0], strict=True))
    assert r["crime_target"] == "all_complaints" and r["horizon_days"] == 1
    assert r["training_data_cutoff"] == CUTOFF and r["interval_level"] == 0.8
    assert r["predicted_lower"] <= r["predicted_mean"] <= r["predicted_upper"]
    plain = bl.issued_rows(preds(days=1), "precinct", CUTOFF, "x/v1", NOW, None)
    assert plain[0][10:13] == (None, None, None)
    assert {row[5] for row in rows} == {"precinct"}  # never a citywide row


def mlflow_info():
    return {"run_id": "r1", "params": {"train_end_date": "2026-08-01", "objective": "poisson"},
            "metrics": {"mae": 3.1, "note": "x"}}


@pg
def test_backend_forecasts_are_recorded_once_and_extend_nightly(conn):
    interval = {"q_low": -1.0, "q_high": 1.2, "model_name": "crime_count_precinct/v5"}
    first = bl.record(conn, "precinct", preds(days=3), CUTOFF, date(2006, 1, 1), interval,
                      mlflow_info(), NOW)
    assert first == {"area_type": "precinct", "model_run_id": "crime_count_precinct/v5",
                     "new_run": True, "issued_new": 6, "forecast_days": 3, "interval": True}
    again = bl.record(conn, "precinct", preds(days=3), CUTOFF, date(2006, 1, 1), interval,
                      mlflow_info(), NOW + timedelta(days=1))
    assert again["issued_new"] == 0 and again["new_run"] is False  # nothing duplicated
    nxt = bl.record(conn, "precinct", preds(days=4), CUTOFF, date(2006, 1, 1), interval,
                    mlflow_info(), NOW + timedelta(days=1))
    assert nxt["issued_new"] == 2  # the newly reached day, two areas
    run = conn.execute("SELECT lifecycle_state, promotion_decision, train_end, data_version, "
                       "evaluation_summary FROM forecast_model_run").fetchone()
    assert run == ("champion", "promoted_without_gate", date(2026, 8, 1),
                   "crime_incidents@2026-09-30", {"mae": 3.1})
    created = conn.execute("SELECT DISTINCT forecast_created_at FROM forecast_issued "
                           "WHERE target_date <= %s", (CUTOFF + timedelta(days=3),)).fetchall()
    assert created == [(NOW,)]  # the first issue is kept
    with pytest.raises(Exception, match="immutable"):
        conn.execute("UPDATE forecast_issued SET predicted_mean = 0")


@pg
def test_ledger_size_budget_stops_recording(conn):
    with pytest.raises(resources.ResourceRefused, match="over its"):
        bl.record(conn, "precinct", preds(days=2), CUTOFF, date(2006, 1, 1), None,
                  mlflow_info(), NOW, resources.Limits(max_ledger_gb=1e-9))
    assert conn.execute("SELECT count(*) FROM forecast_issued").fetchone()[0] == 0
    assert resources.ledger_bytes(conn) > 0  # the empty tables and indexes are measured


@pg
def test_another_models_interval_is_not_used(conn):
    other = {"q_low": -1.0, "q_high": 1.2, "model_name": "crime_count_precinct/v4"}
    out = bl.record(conn, "precinct", preds(days=1), CUTOFF, date(2006, 1, 1), other,
                    mlflow_info(), NOW)
    assert out["interval"] is False
    assert conn.execute("SELECT count(*) FROM forecast_issued WHERE predicted_lower IS NOT NULL"
                        ).fetchone()[0] == 0


@pg
def test_backend_and_studio_champions_are_separate(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    ledger.set_lifecycle(conn, "studio_count_precinct/v1", "champion", "promoted_without_gate",
                         "test")
    bl.record(conn, "precinct", preds(days=1), CUTOFF, date(2006, 1, 1), None, mlflow_info(),
              NOW)
    states = dict(conn.execute("SELECT model_run_id, lifecycle_state FROM forecast_model_run"
                               ).fetchall())
    assert states == {"studio_count_precinct/v1": "champion",
                      "crime_count_precinct/v5": "champion"}


@pg
def test_backend_totals_are_scored_against_total_complaints(conn):
    bl.record(conn, "precinct", preds(days=20, areas=("75",)), CUTOFF, date(2006, 1, 1), None,
              mlflow_info(), datetime(2026, 12, 17, tzinfo=UTC))
    through = date(2026, 12, 31)
    daily = synthetic_daily(["75"], ["total_count"], CUTOFF - timedelta(days=420), through)
    with conn.transaction():
        out = fe.evaluate(conn, "precinct", daily, {"75"}, "gold@9", through, now=NOW)
    assert out["matched"] == 20 and out["missing_outcomes"] == 0
    actual = conn.execute("SELECT DISTINCT actual_count FROM forecast_outcome WHERE "
                          "crime_target = 'all_complaints'").fetchall()
    assert actual == [(2,)]  # the total_count series, not a zero-filled stand-in
    row = conn.execute("SELECT n FROM forecast_evaluation WHERE model_run_id = "
                       "'crime_count_precinct/v5' AND predictor = 'model' AND crime_target = "
                       "'all_complaints' AND geography_id = 'all' AND horizon_bucket = 'all'"
                       ).fetchone()
    assert row == (20,)


# ── ledger v2, batching, gate reports and the training lock (database) ──


@pg
def test_v2_downgrade_keeps_the_forecast_history(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    tables = "SELECT count(*) FROM pg_tables WHERE schemaname = current_schema()"
    assert conn.execute(tables).fetchone()[0] == 9
    ledger.downgrade(conn, to_version=1)
    assert conn.execute(tables).fetchone()[0] == 6
    assert conn.execute("SELECT max(version) FROM forecast_ledger_schema").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM forecast_model_run").fetchone()[0] == 1
    ledger.upgrade(conn)
    assert conn.execute("SELECT max(version) FROM forecast_ledger_schema").fetchone()[0] == 2
    ledger.downgrade(conn)
    assert conn.execute(tables).fetchone()[0] == 0
    with pytest.raises(ValueError):
        ledger.downgrade(conn, to_version=2)


@pg
def test_record_issued_in_bounded_batches(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    rows = [("studio_count_precinct/v1", NOW, CUTOFF + timedelta(days=d), "day", d, "precinct",
             "75", None, "Robbery", 1.0, None, None, None, CUTOFF) for d in range(1, 6)]
    with conn.transaction():
        assert ledger.record_issued(conn, rows, batch_rows=2) == 5
    with conn.transaction():
        assert ledger.record_issued(conn, rows, batch_rows=2) == 0


@pg
def test_backtest_is_recorded_idempotently_with_its_artifact(conn, cube, tmp_path):
    root = tmp_path / "artifacts"
    out = bt.backtest(conn, cube, CONFIG, "gold@1", str(root), LOOSE,
                      scratch_root=str(tmp_path))
    assert out["status"] == "completed" and out["metric_rows"] > 0
    run = conn.execute(
        "SELECT status, prediction_rows, artifact_uri, artifact_bytes, artifact_sha256, "
        "array_length(origins, 1), peak_rss_mb FROM forecast_backtest_run").fetchone()
    assert run[0] == "completed" and run[1] == out["prediction_rows"] and run[5] == 2
    artifact = Path(run[2])
    assert artifact.stat().st_size == run[3]
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == run[4]
    assert len(pd.read_parquet(artifact)) == run[1]
    n_metrics = conn.execute("SELECT count(*) FROM forecast_backtest_metric").fetchone()[0]
    assert n_metrics == out["metric_rows"]
    again = bt.backtest(conn, cube, CONFIG, "gold@1", str(root), LOOSE,
                        scratch_root=str(tmp_path))
    assert again["status"] == "already_completed"
    assert conn.execute("SELECT count(*) FROM forecast_backtest_metric").fetchone()[0] == \
        n_metrics
    # temporary files are gone; only the stored artifact remains
    assert [p.name for p in tmp_path.iterdir()] == ["artifacts"]


@pg
def test_a_refused_backtest_is_recorded_as_refused(conn, cube, tmp_path):
    with pytest.raises(resources.ResourceRefused):
        bt.backtest(conn, cube, CONFIG, "gold@1", str(tmp_path / "a"),
                    resources.Limits(max_rss_mb=1, min_free_disk_gb=0),
                    scratch_root=str(tmp_path))
    status, reason = conn.execute("SELECT status, status_reason FROM forecast_backtest_run"
                                  ).fetchone()
    assert status == "refused" and "memory budget" in reason
    assert conn.execute("SELECT count(*) FROM forecast_backtest_metric").fetchone()[0] == 0


@pg
def test_nightly_gate_report_is_honest_and_changes_nothing(conn):
    ledger.upgrade(conn)
    ledger.record_model_run(conn, model_run())
    ledger.set_lifecycle(conn, "studio_count_precinct/v1", "champion", "promoted_without_gate",
                         "t")
    ledger.record_model_run(conn, model_run("studio_count_precinct/v2"))
    before = conn.execute("SELECT model_run_id, lifecycle_state FROM forecast_model_run "
                          "ORDER BY 1").fetchall()
    d = gate.report_for_new_run(conn, "precinct", "studio_count_precinct",
                                "studio_count_precinct/v2", "studio_count_precinct/v1")
    assert d.outcome == "unavailable" and d.reasons == [gate.UNAVAILABLE_REASON]
    after = conn.execute("SELECT model_run_id, lifecycle_state FROM forecast_model_run "
                         "ORDER BY 1").fetchall()
    assert before == after
    row = conn.execute("SELECT mode, outcome, reasons, gate_config FROM forecast_gate_report"
                       ).fetchone()
    assert row == ("report_only", "unavailable", [gate.UNAVAILABLE_REASON], None)


@pg
def test_studio_run_writes_a_gate_report(conn):
    dates = pd.date_range(end=pd.Timestamp(CUTOFF), periods=studio.HOLDOUT_DAYS + 30, freq="D")
    cube = studio.Cube(y=np.zeros((1, len(studio.SERIES), len(dates)), dtype=np.float32),
                       areas=["75"], dates=dates)
    snap = pd.DataFrame([{"area_type": "precinct", "area_id": "75", "area_name": "x",
                          "crime_type": "Robbery", "predicted_count": 1.0,
                          "predicted_count_low": 0.0, "predicted_count_high": 2.0,
                          "target_date": CUTOFF + timedelta(days=1), "process_date": CUTOFF}])
    for v in ("v1", "v2"):
        studio.record_to_ledger(conn, snap, "precinct",
                                {"name": "studio_count_precinct", "version": v, "run_id": v},
                                {}, cube, "gold@1")
    reports = conn.execute("SELECT candidate, champion, outcome FROM forecast_gate_report "
                           "ORDER BY report_id").fetchall()
    assert reports == [("studio_count_precinct/v1", None, "unavailable"),
                       ("studio_count_precinct/v2", "studio_count_precinct/v1", "unavailable")]


@pg
def test_one_training_process_at_a_time():
    held = resources.Limits(lock_wait_seconds=0)
    with resources.single_training(DSN, held):
        with pytest.raises(resources.ResourceRefused, match="another training"):
            with resources.single_training(DSN, held):
                pass
        with pytest.raises(resources.ResourceRefused):  # a bounded wait also gives up
            with resources.single_training(DSN, resources.Limits(lock_wait_seconds=0.3),
                                           poll_seconds=0.1):
                pass
    with resources.single_training(DSN, held):  # released after the block
        pass


# ── DAGs (Airflow stubbed) ──


def _stub_airflow(monkeypatch, tasks):
    class Op:
        def __init__(self, task_id, python_callable=None, **kw):
            self.task_id = task_id
            self.down: list = []
            tasks[task_id] = self

        def __rshift__(self, other):
            for o in other if isinstance(other, list) else [other]:
                self.down.append(o.task_id)
            return other

    class Dag:
        def __init__(self, **kw):
            self.kw = kw

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    for name, attrs in {
            "airflow": {}, "airflow.providers": {}, "airflow.providers.standard": {},
            "airflow.providers.standard.operators": {},
            "airflow.providers.standard.operators.python": {"PythonOperator": Op,
                                                            "BranchPythonOperator": Op},
            "airflow.providers.docker": {}, "airflow.providers.docker.operators": {},
            "airflow.providers.docker.operators.docker": {"DockerOperator": Op},
            "airflow.sdk": {"DAG": Dag, "Param": lambda *a, **k: (a, k)},
            "pendulum": {"datetime": lambda *a, **k: (a, k),
                         "duration": lambda **k: k}}.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))


def _load(path):
    ns: dict = {}
    exec(compile(path.read_text(), str(path), "exec"), ns)
    return ns


def test_predict_daily_records_its_forecast_after_predicting(monkeypatch):
    tasks: dict = {}
    _stub_airflow(monkeypatch, tasks)
    _load(ROOT / "dags" / "nyc_crime_predict_daily_dag.py")
    assert tasks["predict"].down == ["record_ledger"] and tasks["record_ledger"].down == []


def test_backtest_dag_is_manual_and_single(monkeypatch):
    tasks: dict = {}
    _stub_airflow(monkeypatch, tasks)
    ns = _load(ROOT / "dags" / "nyc_crime_forecast_backtest_dag.py")
    assert ns["dag"].kw["schedule"] is None and ns["dag"].kw["max_active_runs"] == 1
    assert tasks["backtest"].down == ["gate_report"]
