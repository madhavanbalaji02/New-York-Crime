"""Trains one LightGBM model per granularity (precinct/council_district/neighborhood)
on daily crime counts aggregated from crime_incidents, logs each run to
MLflow (params, MAE/RMSE against both the model and a naive baseline, model
artifact + registry), and writes reports/evaluation_report.md.

One model per granularity, not one combined model with geography_type as an
extra feature: geography_id values collide across granularities (council
district "33" and precinct "33" are different places that happen to share a
number), so a shared model needs extra engineering just to avoid conflating
them. The granularities also sit at different aggregation scales (262 small
neighborhoods vs. 78 larger precincts) with different count
distributions — separate models let each specialize instead of compromising
across scales. Training three small models on this data size is cheap
enough that there's no real cost argument for combining them.

Run: uv run python -m nyc_crime_backend.ml.train
"""

from __future__ import annotations

import logging

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sqlalchemy import text

from nyc_crime_backend.core.config import get_settings
from nyc_crime_backend.db.session import engine
from nyc_crime_backend.ml.features import FEATURE_COLUMNS, build_features, fill_missing_days
from nyc_crime_backend.ml.report import write_evaluation_report
from nyc_crime_backend.services.map_service import GRANULARITY_CONFIG

log = logging.getLogger(__name__)

EXPERIMENT_NAME = "nyc-crime-count-prediction"
MODEL_NAME = "gbm_v1"

# Last N days held out for validation — see time_based_split() for why this
# has to be a time cutoff rather than a random split.
HOLDOUT_DAYS = 60

LGBM_PARAMS = {
    # Daily counts are non-negative and right-skewed (many low-count days,
    # a long tail of high-count days) — Poisson loss fits that shape
    # directly, unlike plain squared-error regression, which is symmetric
    # around the mean and would happily predict small negative counts.
    "objective": "poisson",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "random_state": 42,
}


def load_daily_counts(granularity: str) -> pd.DataFrame:
    """One row per (geography_id, date) with the actual crime count that
    day, aggregated from the raw incident-level crime_incidents table.
    Zero-crime days are included as count=0 (see fill_missing_days)."""
    column = GRANULARITY_CONFIG[granularity].column
    query = text(f"""
        SELECT
            CAST("{column}" AS TEXT) AS geography_id,
            CAST("INCIDENT_DATE" AS DATE) AS date,
            COUNT(*) AS count
        FROM crime_incidents
        WHERE "{column}" IS NOT NULL
        GROUP BY CAST("{column}" AS TEXT), CAST("INCIDENT_DATE" AS DATE)
        ORDER BY geography_id, date
        """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    df["date"] = pd.to_datetime(df["date"])
    df["geography_id"] = df["geography_id"].astype(str)
    return fill_missing_days(df)


def time_based_split(
    df: pd.DataFrame, holdout_days: int = HOLDOUT_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A random split would leak: lag/rolling features for a "held-out" row
    are computed from its neighboring days, which under a random split
    would routinely land in the training set right next to it in time — the
    model would effectively see that neighborhood's answer at train time.
    It would also just measure the wrong thing: in production this model
    always predicts forward from the most recent known data, so validation
    has to replicate that shape — train on the past, evaluate on a later,
    genuinely unseen block of time, exactly like a real deployment would.
    """
    cutoff = df["date"].max() - pd.Timedelta(holdout_days, unit="D")
    train = df[df["date"] <= cutoff].copy()
    holdout = df[df["date"] > cutoff].copy()
    return train, holdout


def train_one_granularity(granularity: str) -> dict:
    raw = load_daily_counts(granularity)
    featured = build_features(raw)
    train_df, holdout_df = time_based_split(featured)

    # geography_id as a pandas category, not one-hot or a raw integer:
    # one-hot would blow up to dozens of sparse columns, and a raw integer
    # would impose a false ordering (geography 40 is not "between" 39 and
    # 41 in any meaningful sense). LightGBM's native categorical splitting
    # avoids both.
    train_df["geography_id"] = train_df["geography_id"].astype("category")
    holdout_df["geography_id"] = pd.Categorical(
        holdout_df["geography_id"], categories=train_df["geography_id"].cat.categories
    )

    feature_cols = [*FEATURE_COLUMNS, "geography_id"]
    x_train, y_train = train_df[feature_cols], train_df["count"]
    x_holdout, y_holdout = holdout_df[feature_cols], holdout_df["count"]

    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(x_train, y_train, categorical_feature=["geography_id"])

    preds = model.predict(x_holdout).clip(min=0)
    mae = mean_absolute_error(y_holdout, preds)
    rmse = mean_squared_error(y_holdout, preds) ** 0.5

    # Naive baseline: "this weekday will look like it did last week". A
    # count-prediction model that can't beat this simple rule isn't
    # earning its complexity — this is also the number future TimesFM
    # comparisons should be measured against, not just the raw GBM metrics.
    naive_preds = x_holdout["lag_7"]
    naive_mae = mean_absolute_error(y_holdout, naive_preds)
    naive_rmse = mean_squared_error(y_holdout, naive_preds) ** 0.5

    with mlflow.start_run(run_name=f"{MODEL_NAME}_{granularity}"):
        mlflow.log_params(
            {
                **LGBM_PARAMS,
                "granularity": granularity,
                "holdout_days": HOLDOUT_DAYS,
                # ml/backtest.py reads this to tell in-sample dates from unseen ones.
                "train_end_date": train_df["date"].max().date().isoformat(),
            }
        )
        mlflow.log_metrics(
            {
                "mae": mae,
                "rmse": rmse,
                "naive_lag7_mae": naive_mae,
                "naive_lag7_rmse": naive_rmse,
                "train_rows": len(train_df),
                "holdout_rows": len(holdout_df),
            }
        )
        mlflow.lightgbm.log_model(
            model, name="model", registered_model_name=f"crime_count_{granularity}"
        )
        run_id = mlflow.active_run().info.run_id

    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='crime_count_{granularity}'")
    latest_version = max(int(v.version) for v in versions)
    client.set_registered_model_alias(f"crime_count_{granularity}", "champion", str(latest_version))

    return {
        "granularity": granularity,
        "mae": mae,
        "rmse": rmse,
        "naive_mae": naive_mae,
        "naive_rmse": naive_rmse,
        "train_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "train_start": train_df["date"].min().date(),
        "train_end": train_df["date"].max().date(),
        "holdout_start": holdout_df["date"].min().date(),
        "holdout_end": holdout_df["date"].max().date(),
        "run_id": run_id,
        "model_version": latest_version,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    for granularity in GRANULARITY_CONFIG:
        log.info("Training %s ...", granularity)
        result = train_one_granularity(granularity)
        log.info(
            "%s: MAE=%.2f (naive=%.2f) RMSE=%.2f (naive=%.2f) train_rows=%d holdout_rows=%d",
            granularity,
            result["mae"],
            result["naive_mae"],
            result["rmse"],
            result["naive_rmse"],
            result["train_rows"],
            result["holdout_rows"],
        )
        results.append(result)

    report_path = write_evaluation_report(results)
    log.info("Wrote evaluation report to %s", report_path)


if __name__ == "__main__":
    main()
