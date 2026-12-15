"""Does the per-crime-type forecast beat simpler models? Scored on the same held-out days.

studio.train() holds out the last HOLDOUT_DAYS of targets, predicted from origins after the
training cutoff, so nothing in the holdout was seen in training. On exactly those rows this
module scores three models:

    seasonal_naive  the average of the same weekday over the last four weeks of data: what a
                    person would guess from recent weeks. No fitting, no interval.
    poisson_glm     a Poisson regression (log link) on the same history: recent means, the
                    same-weekday mean, last year's level, weekday, month, holiday, horizon.
                    Its 80% interval is the Poisson distribution's 10th-90th percentile.
    lightgbm        the production model: LightGBM with a Poisson objective for the expected
                    count, and two quantile models (10th, 90th) for the 80% interval.

Metrics, overall and by how far ahead the day is (horizon):
    MAE       mean absolute error, complaints per area per day
    WAPE      sum of absolute errors / sum of actual complaints: the error as a share of the
              volume, comparable across crime types of very different size
    coverage  share of actual counts inside the 80% interval (target: about 0.80)

for every modelled series ("all") and for the daily total per area ("total"). Rows go to
model_evaluation in the analytics database, one set per (area_type, process_date), and the
website's Case study page shows the latest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MODELS = ("seasonal_naive", "poisson_glm", "lightgbm")
HORIZONS = {"all": (1, None), "1-7": (1, 7), "8-28": (8, 28), "29+": (29, None)}
INTERVAL = (0.1, 0.9)

TABLE_DDL = """
CREATE TABLE IF NOT EXISTS model_evaluation (
    area_type      varchar(20)      NOT NULL,
    process_date   date             NOT NULL,
    model          varchar(30)      NOT NULL,
    series_scope   varchar(10)      NOT NULL,
    horizon        varchar(10)      NOT NULL,
    n              integer          NOT NULL,
    mae            double precision NOT NULL,
    wape           double precision,
    coverage       double precision,
    holdout_start  date             NOT NULL,
    holdout_end    date             NOT NULL,
    evaluated_at   timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_model_evaluation_latest
    ON model_evaluation (area_type, process_date DESC);
"""
COLUMNS = ["area_type", "process_date", "model", "series_scope", "horizon", "n", "mae", "wape",
           "coverage", "holdout_start", "holdout_end"]


# ── Poisson GLM baseline ────────────────────────────────────────────────────────────────

_LEVELS = ["mean_7", "mean_28", "mean_91", "mean_364", "same_dow_mean_4w", "yoy_mean_7"]


def glm_design(x: pd.DataFrame, max_horizon: int) -> np.ndarray:
    """Numeric design matrix: log levels (a multiplicative model under the log link), weekday
    and month as dummies, holiday, horizon. Last year's level falls back to the yearly mean
    where there is no year of history."""
    levels = x[_LEVELS].copy()
    levels["yoy_mean_7"] = levels["yoy_mean_7"].fillna(levels["mean_364"])
    parts = [np.log1p(levels.to_numpy(np.float64))]
    parts.append(np.eye(7)[x["dow"].to_numpy()][:, 1:])
    parts.append(np.eye(13)[x["month"].to_numpy()][:, 2:])  # months 1..12, January dropped
    parts.append(x[["is_holiday"]].to_numpy(np.float64))
    parts.append(x[["horizon"]].to_numpy(np.float64) / max_horizon)
    return np.hstack(parts)


def fit_glm(x: pd.DataFrame, y: np.ndarray, max_horizon: int):
    from sklearn.linear_model import PoissonRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-4, max_iter=300))
    model.fit(glm_design(x, max_horizon), y)
    return model


def poisson_interval(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.stats import poisson

    return poisson.ppf(INTERVAL[0], mu), poisson.ppf(INTERVAL[1], mu)


# ── metrics ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Prediction:
    mean: np.ndarray
    low: np.ndarray | None = None
    high: np.ndarray | None = None


def score_table(y: np.ndarray, horizon: np.ndarray, is_total: np.ndarray,
                predictions: dict[str, Prediction]) -> list[dict]:
    """One row per (model, series scope, horizon bucket) with n, MAE, WAPE and coverage."""
    rows = []
    for model, p in predictions.items():
        err = np.abs(p.mean - y)
        inside = None
        if p.low is not None and p.high is not None:
            inside = (y >= np.minimum(p.low, p.mean)) & (y <= np.maximum(p.high, p.mean))
        for scope, scope_mask in (("all", np.ones_like(is_total, bool)), ("total", is_total)):
            for name, (lo, hi) in HORIZONS.items():
                mask = scope_mask & (horizon >= lo)
                if hi is not None:
                    mask &= horizon <= hi
                if not mask.any():
                    continue
                volume = float(y[mask].sum())
                rows.append({
                    "model": model, "series_scope": scope, "horizon": name,
                    "n": int(mask.sum()),
                    "mae": float(err[mask].mean()),
                    "wape": float(err[mask].sum() / volume) if volume > 0 else None,
                    "coverage": float(inside[mask].mean()) if inside is not None else None,
                })
    return rows


def headline(rows: list[dict]) -> dict[str, float]:
    """Flat metrics for MLflow: every series, every horizon."""
    out = {}
    for r in rows:
        if r["series_scope"] == "all" and r["horizon"] == "all":
            out[f"{r['model']}_mae"] = r["mae"]
            if r["wape"] is not None:
                out[f"{r['model']}_wape"] = r["wape"]
            if r["coverage"] is not None:
                out[f"{r['model']}_coverage"] = r["coverage"]
    return out


# ── I/O ─────────────────────────────────────────────────────────────────────────────────


def write(rows: list[dict], area_type: str, process_date, holdout_start, holdout_end) -> int:
    """Replaces this (area_type, process_date)'s rows; earlier dates stay as history."""
    import psycopg

    from nyc_crime_scripts.config import settings

    s = settings()
    with psycopg.connect(s.pg_conninfo(s.pg_analytics_db)) as conn, conn.transaction():
        conn.execute(TABLE_DDL)
        conn.execute("DELETE FROM model_evaluation WHERE area_type = %s AND process_date = %s",
                     (area_type, process_date))
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO model_evaluation ({', '.join(COLUMNS)}) "
                f"VALUES ({', '.join(['%s'] * len(COLUMNS))})",
                [(area_type, process_date, r["model"], r["series_scope"], r["horizon"], r["n"],
                  r["mae"], r["wape"], r["coverage"], holdout_start, holdout_end) for r in rows])
    return len(rows)
