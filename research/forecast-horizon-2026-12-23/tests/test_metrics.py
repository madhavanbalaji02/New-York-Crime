"""The original scoring script on made-up forecasts, against the definitions in SPEC.md written
out as plain loops, and the archive check on damaged copies."""

import json
import runpy
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import verify
from conftest import AREAS, CODE, HERE, REPO

H = 150


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """(random forecasts by cutoff, the original script's summary table)."""
    work = tmp_path_factory.mktemp("scoring")
    (work / "out").mkdir()
    (work / "areas.json").write_text(json.dumps(AREAS))
    rng = np.random.default_rng(3)
    kept = {}
    patch = pytest.MonkeyPatch()
    patch.setenv("REPO", str(REPO))
    patch.setenv("WORK", str(work))
    patch.syspath_prepend(str(CODE))
    sys.modules.pop("common", None)
    from common import ORIGINS

    def table(shape, mean=9.0):
        actual = rng.poisson(mean, shape).astype(float)
        pred = mean + rng.normal(0, 2, shape)
        half = np.round(rng.uniform(1, 5, shape))
        base = {k: mean + rng.normal(0, 3, shape) for k in ("naive", "hist", "glm")}
        # Whole-number bounds, so counts often land exactly on them: both ends are inside.
        low, high = np.round(pred) - half, np.round(pred) + half
        return {"actual": actual, "pred": pred, "low": low, "high": high, **base}

    for origin in ORIGINS:
        for t, areas in AREAS.items():
            n = len(areas)
            d = table((n, 17, H))
            np.savez(work / f"out/direct_{t}_{origin}_vintage.npz", **d, rlow=d["low"],
                     rhigh=d["high"], replay_total=np.full((n, 56), 9.0),
                     replay_total_actual=rng.poisson(9, (n, 56)))
            r = {"keep": np.arange(n), "pred": rng.uniform(5, 13, (n, H)),
                 "actual": rng.poisson(9, (n, H)).astype(float), "replay": np.full((n, 60), 9.0),
                 "replay_actual": rng.poisson(9, (n, 60)), "replay_final": rng.poisson(9, (n, 60)),
                 "city_q": np.array([0.8, 1.0, 1.2]), "area_q": np.array([-1.2, 0.0, 1.3])}
            np.savez(work / f"out/recursive_{t}_{origin}_vintage.npz", **r)
            kept[t, origin] = (d, r)
        c = table((6, H), 45.0)
        np.savez(work / f"out/city_{origin}_vintage.npz", **c,
                 **{f"replay_{k}": np.full((6, 60), 45.0) for k in ("glm", "naive", "hist")},
                 replay_actual=rng.poisson(45, (6, 60)))
        kept["city", origin] = c
    patch.setattr(sys, "argv", ["analyze.py", "vintage", str(work)])
    ran = runpy.run_path(str(CODE / "analyze.py"))
    yield ORIGINS, kept, pd.read_csv(work / "summary_vintage.csv").set_index(
        ["forecast", "bin"]), ran
    patch.undo()
    sys.modules.pop("common", None)


@pytest.mark.parametrize("bin_", verify.BINS)
def test_area_metrics_follow_their_definitions(scored, bin_):
    origins, kept, summary, _ = scored
    first, last = verify.BINS[bin_]
    n = inside = below = above = error = signed = total = width = 0
    for origin in origins:
        d, _ = kept["precinct", origin]
        for area in range(2):
            for h in range(first - 1, last):
                a, p = d["actual"][area, 16, h], d["pred"][area, 16, h]
                low, high = d["low"][area, 16, h], d["high"][area, 16, h]
                n += 1
                inside += low <= a <= high
                below += a < low
                above += a > high
                error += abs(p - a)
                signed += p - a
                total += a
                width += high - low
    row = summary.loc[("direct total|precinct", bin_)]
    assert row["n"] == n
    assert inside + below + above == n
    for name, value in {"coverage": inside / n, "below": below / n, "above": above / n,
                        "mae": error / n, "wape": error / total, "bias_rel": signed / total,
                        "width_rel": width / total}.items():
        assert row[name] == pytest.approx(value, rel=1e-9), name


def test_citywide_range_is_the_summed_forecast_times_its_quantiles(scored):
    origins, kept, summary, _ = scored
    held = []
    for origin in origins:
        _, r = kept["neighborhood", origin]
        point, actual = r["pred"].sum(0)[84:91], r["actual"].sum(0)[84:91]
        held.append(((actual >= 0.8 * point) & (actual <= 1.2 * point)).sum())
    row = summary.loc[(verify.CITY, "85-91")]
    assert row["coverage"] == pytest.approx(sum(held) / (16 * 7))
    assert json.loads(row["coverage_ci"]) == pytest.approx(
        verify.ratio_interval(held, [7] * 16), abs=1e-12)


def test_per_crime_results_leave_the_daily_total_out(scored):
    _, _, summary, _ = scored
    per_crime = summary.loc[("direct per-crime|precinct", "85-91")]
    assert per_crime["n"] == 16 * 2 * 16 * 7  # cutoffs, areas, series, days


def test_the_interval_resamples_whole_cutoffs():
    """All 112 days identical within a cutoff: resampling days would give a far narrower one."""
    held, days = [7] * 11 + [0] * 5, [7] * 16
    low, high = verify.ratio_interval(held, days)
    assert (low, high) == (pytest.approx(0.4375), pytest.approx(0.875))
    draws = verify.resamples(16)
    assert draws.shape == (2000, 16)
    assert draws.min() == 0 and draws.max() == 15


@pytest.mark.parametrize(("coverage", "low", "share", "want"), [
    (0.80, 0.75, 0.9, "SUPPORTED"), (0.69, 0.60, 0.9, "NOT DEFENSIBLE"),
    (0.70, 0.60, 0.9, "EXPERIMENTAL"), (0.80, 0.69, 0.9, "EXPERIMENTAL"),
    (0.80, 0.75, 0.7, "EXPERIMENTAL"), (0.88, 0.80, 0.9, "EXPERIMENTAL")])
def test_citywide_range_labels_follow_the_specification(scored, coverage, low, share, want):
    label = scored[3]["label"]
    row = {"origins": 16, "bias_rel": 0.0, "mae_ratio": 0.9, "beats": 0.9, "coverage": coverage,
           "coverage_ci": [low, 0.9], "origins_cov70": share}
    assert label("city served|neighborhood", row)[1] == want
    assert label("city served|neighborhood", row | {"origins": 7})[1] == "NOT VALIDATED"


# ── the archive ─────────────────────────────────────────────────────────────────────────


@pytest.fixture
def copy(tmp_path):
    for part in ("original", "data"):
        shutil.copytree(HERE / part, tmp_path / part, ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def test_archive_and_published_figures_verify(copy, capsys):
    assert verify.main(copy) == 0
    assert "95% interval of that share: 57–79%" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["SPEC.md", "LOCK.sha256", "code/recursive.py",
                                  "results/summary_vintage.csv"])
def test_an_edited_original_is_reported(copy, name, capsys):
    path = copy / "original" / name
    path.write_text(path.read_text().replace("0", "1", 1))
    assert verify.main(copy) == 1
    assert "PROBLEM" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["code/direct.py", "extra.md"])
def test_a_missing_or_added_original_is_reported(copy, name, capsys):
    path = copy / "original" / name
    path.unlink() if path.exists() else path.write_text("not in the archive")
    assert verify.main(copy) == 1
    assert name in capsys.readouterr().err


def test_an_edited_result_is_reported(copy, capsys):
    path = copy / "data" / "citywide_daily.csv"
    daily = pd.read_csv(path)
    rows = daily["horizon"].between(85, 91)
    daily.loc[rows, "high"] = 10_000
    daily.loc[rows, "low"] = 0
    daily.to_csv(path, index=False)
    assert verify.main(copy) == 1
    assert "published 68%, recalculated 100%" in capsys.readouterr().err


def test_the_point_sat_outside_its_own_range_at_four_cutoffs():
    """Why matching the forecast exactly would still have scored 75%: REPORT.md, section 8."""
    daily = pd.read_csv(HERE / "data" / "citywide_daily.csv").groupby("origin").first()
    assert (daily["forecast"] > daily["high"]).sum() == 4


def test_config_matches_the_code(scored):
    config = json.loads((HERE / "config.json").read_text())
    assert config["cutoffs"] == scored[0]
    assert len(config["cutoffs"]) == 16
    assert {k: tuple(v) for k, v in config["horizon_ranges_days"].items()} == verify.BINS
    assert config["bootstrap"]["seed"] == verify.SEED
    assert config["bootstrap"]["resamples"] == verify.RESAMPLES
    assert config["sha256"] == {"SPEC.md": verify.SPEC_SHA, "LOCK.sha256": verify.LOCK_SHA}
    from nyc_crime_scripts.gold_ml import studio
    assert config["series"]["crime_types_and_groups"] == [s for s in studio.SERIES
                                                          if s != "total_count"]
    assert config["models"]["direct"]["lightgbm"] == {
        k: v for k, v in studio.PARAMS.items() if k not in ("num_threads", "verbose", "n_jobs")}
    assert config["models"]["direct"]["features"] == studio.FEATURES
    from nyc_crime_backend.ml import features
    assert config["models"]["recursive"]["features"] == [*features.FEATURE_COLUMNS,
                                                         "geography_id"]
