"""Synthetic complaints and a stand-in model for the original scripts: no NYPD data, no
training, no network."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
CODE = HERE / "original" / "code"
sys.dont_write_bytecode = True  # original/ holds the archived files and nothing else
sys.path[:0] = [str(HERE / "tools"), str(REPO / "airflow"), str(REPO / "backend" / "src")]

AREAS = {"neighborhood": ["BK0101", "BX0101", "MN0101", "QN0101", "SI0101"],
         "precinct": ["1", "75"], "council_district": ["1", "33"]}
EPOCH = pd.Timestamp("2006-01-01")
ORIGIN = "2022-06-30"
CUTOFF = (pd.Timestamp(ORIGIN) - EPOCH).days


class StandIn:
    """Takes the place of LightGBM and the Poisson regression. Its forecasts depend on both the
    rows it was given to fit and the features it is asked about, so leaked data would show."""

    fitted: list[np.ndarray] = []

    def __init__(self, **_):
        pass

    def fit(self, x, y, **_):
        self.level = float(np.mean(y))
        StandIn.fitted.append(np.sort(np.asarray(y, float)))
        return self

    def predict(self, x):
        numbers = np.asarray(x.select_dtypes("number") if hasattr(x, "columns") else x, float)
        return self.level + 0.001 * np.nansum(numbers, axis=1)


def complaints() -> pd.DataFrame:
    """About 13 a day for four years before the cutoff and 150 days after it, each reported up
    to 60 days after it happened."""
    rng = np.random.default_rng(7)
    day = np.repeat(np.arange(CUTOFF - 1400, CUTOFF + 151), rng.poisson(13, 1551))
    n = len(day)
    return pd.DataFrame({
        "day": day, "rpt": day + rng.integers(0, 61, n), "typ": rng.integers(-1, 12, n),
        "cat": rng.integers(-1, 4, n),
        **{t: rng.integers(0, len(a), n) for t, a in AREAS.items()}}).astype("int16")


@pytest.fixture
def original(tmp_path, monkeypatch):
    """run(script, frame, *args) executes an unmodified original script on `frame` and returns
    the arrays it wrote."""
    import lightgbm
    from nyc_crime_scripts.gold_ml import evaluation

    monkeypatch.setattr(lightgbm, "LGBMRegressor", StandIn)
    monkeypatch.setattr(evaluation, "fit_glm", lambda x, y, h: StandIn().fit(x, y))
    monkeypatch.setattr(evaluation, "glm_design", lambda x, h: x)
    monkeypatch.setenv("REPO", str(REPO))
    monkeypatch.setenv("WORK", str(tmp_path))
    monkeypatch.syspath_prepend(str(CODE))
    (tmp_path / "out").mkdir()
    (tmp_path / "areas.json").write_text(json.dumps(AREAS))

    def run(script, frame, *args):
        frame.to_parquet(tmp_path / "counts.parquet", index=False)
        sys.modules.pop("common", None)  # it reads REPO and WORK when imported
        monkeypatch.setattr(sys, "argv", [script, *args])
        StandIn.fitted = []
        for old in (tmp_path / "out").iterdir():
            old.unlink()
        runpy.run_path(str(CODE / script), run_name="__main__")
        (written,) = (tmp_path / "out").iterdir()
        with np.load(written) as z:
            return {k: z[k] for k in z.files}, list(StandIn.fitted)

    yield run
    sys.modules.pop("common", None)
